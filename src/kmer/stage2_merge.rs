use crate::kmer::format::{BucketPartSummary, SampleEntry};
use crate::kmer::jxk::{compute_jxk_stage2_fd_budget, JxkBucketPool, PresenceSubrunWriter};
use crate::kmer::progress::ProgressFn;
use crate::kmer::record::{read_rec_opt, KmerPresenceRec};
use crate::pgen_writer::encode_presence_samples_record;
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;

pub struct Stage2Config<'a> {
    pub tmp_dir: &'a Path,
    pub n_samples: usize,
    pub freq: f64,
    pub bucket_bits: u8,
    pub threads: usize,
    pub progress_callback: Option<ProgressFn>,
    pub progress_total: u64,
}

pub struct Stage2JxkConfig<'a> {
    pub tmp_dir: &'a Path,
    pub samples: &'a [SampleEntry],
    pub min_count: u32,
    pub freq: f64,
    pub bucket_bits: u8,
    pub threads: usize,
    pub memory_mb: usize,
    pub progress_callback: Option<ProgressFn>,
    pub progress_total: u64,
}

pub fn run_stage2(config: &Stage2Config<'_>) -> Result<Vec<BucketPartSummary>> {
    if !(0.0..=0.5).contains(&config.freq) {
        bail!("freq must be within [0, 0.5]");
    }

    let parts_dir = config.tmp_dir.join("parts");
    fs::create_dir_all(&parts_dir)
        .with_context(|| format!("failed to create parts dir: {}", parts_dir.display()))?;

    let n_buckets = 1usize << config.bucket_bits;
    let bucket_ids = (0..n_buckets).collect::<Vec<_>>();
    let pool = ThreadPoolBuilder::new()
        .num_threads(config.threads.max(1))
        .build()
        .context("failed to build stage2 thread pool")?;
    let progress_done = Arc::new(AtomicU64::new(0));

    let mut parts = pool.install(|| {
        bucket_ids
            .into_par_iter()
            .map(|bucket_id| {
                let part = merge_bucket(bucket_id, &parts_dir, config)?;
                if let Some(cb) = &config.progress_callback {
                    let done = progress_done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                    cb(done.min(config.progress_total), config.progress_total)?;
                }
                Ok(part)
            })
            .collect::<Result<Vec<_>>>()
    })?;
    finalize_stage2_parts(config.tmp_dir, &mut parts)?;
    Ok(parts)
}

/// Direct bucket-by-bucket parallel merge from pre-bucketed canonical `.jxk` files,
/// bypassing Stage 1 temporary runs completely for any sample count (including 1,000+ genomes).
pub fn run_stage2_from_jxk(config: &Stage2JxkConfig<'_>) -> Result<Vec<BucketPartSummary>> {
    if !(0.0..=0.5).contains(&config.freq) {
        bail!("freq must be within [0, 0.5]");
    }

    let parts_dir = config.tmp_dir.join("parts");
    fs::create_dir_all(&parts_dir)
        .with_context(|| format!("failed to create parts dir: {}", parts_dir.display()))?;

    let paths: Vec<PathBuf> = config
        .samples
        .iter()
        .map(|s| PathBuf::from(&s.jxk_path))
        .collect();
    // Allocate a unified FD budget across concurrent bucket output writers (4 FDs/bucket)
    // and the input .jxk handle cache so low ulimit -n never triggers EMFILE.
    let (max_concurrent_buckets, input_pool_cap) = compute_jxk_stage2_fd_budget(config.threads, 4);
    let jxk_pool = JxkBucketPool::open_with_fd_cap(&paths, input_pool_cap)?;
    run_stage2_from_jxk_pool(&parts_dir, &jxk_pool, max_concurrent_buckets, config)
}

fn run_stage2_from_jxk_pool(
    parts_dir: &Path,
    jxk_pool: &JxkBucketPool,
    max_concurrent_buckets: usize,
    config: &Stage2JxkConfig<'_>,
) -> Result<Vec<BucketPartSummary>> {
    let n_buckets = 1usize << config.bucket_bits;
    let threads = config.threads.max(1);
    let bucket_threads = threads.min(max_concurrent_buckets.max(1));
    let progress_done = Arc::new(AtomicU64::new(0));

    // Use half of memory_mb for decoded bucket k-mer buffers; leave headroom for Zstd/writers.
    let ram_budget_bytes = (config.memory_mb.max(1) as u64)
        .saturating_mul(1024 * 1024 / 2)
        .max(64 * 1024);
    let max_bucket_bytes = (0..n_buckets)
        .map(|b| jxk_pool.bucket_decode_bytes(b))
        .max()
        .unwrap_or(0);

    let mut parts = if max_bucket_bytes == 0
        || max_bucket_bytes.saturating_mul(bucket_threads as u64) <= ram_budget_bytes
    {
        // Small/medium cohort fast path: cap concurrent bucket workers by FD budget.
        let pool = ThreadPoolBuilder::new()
            .num_threads(bucket_threads)
            .build()
            .context("failed to build stage2 direct-.jxk bucket pool")?;
        let bucket_ids = (0..n_buckets).collect::<Vec<_>>();
        pool.install(|| {
            bucket_ids
                .into_par_iter()
                .map(|bucket_id| {
                    let part =
                        merge_bucket_from_jxk_single_pass(bucket_id, parts_dir, jxk_pool, config)?;
                    if let Some(cb) = &config.progress_callback {
                        let done = progress_done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                        cb(done.min(config.progress_total), config.progress_total)?;
                    }
                    Ok(part)
                })
                .collect::<Result<Vec<_>>>()
        })?
    } else {
        // Large cohort path (e.g. 1,000 maize genomes): process 1 bucket at a time (only 4
        // output FDs open) with all threads decoding samples in parallel. If a single bucket
        // still exceeds ram_budget_bytes, stream sample batches through 1 single temporary
        // sub-run file (1 FD, 1 read per .jxk, immune to key-space skew).
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .context("failed to build stage2 direct-.jxk thread pool")?;
        let mut out = Vec::with_capacity(n_buckets);
        for bucket_id in 0..n_buckets {
            let part = merge_bucket_from_jxk_bounded(
                bucket_id,
                parts_dir,
                jxk_pool,
                ram_budget_bytes,
                config,
                &pool,
            )?;
            out.push(part);
            if let Some(cb) = &config.progress_callback {
                let done = progress_done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                cb(done.min(config.progress_total), config.progress_total)?;
            }
        }
        out
    };
    finalize_stage2_parts(config.tmp_dir, &mut parts)?;
    Ok(parts)
}

fn finalize_stage2_parts(tmp_dir: &Path, parts: &mut Vec<BucketPartSummary>) -> Result<()> {
    parts.retain(|part| part.n_kmers > 0);
    parts.sort_by_key(|part| part.bucket_id);

    let manifest_path = tmp_dir.join("stage2.parts.json");
    let manifest_file = File::create(&manifest_path).with_context(|| {
        format!(
            "failed to create manifest file: {}",
            manifest_path.display()
        )
    })?;
    serde_json::to_writer_pretty(manifest_file, parts)
        .with_context(|| format!("failed to write manifest file: {}", manifest_path.display()))?;
    fs::write(tmp_dir.join("stage2.done"), b"done\n").context("failed to write stage2 marker")?;
    Ok(())
}

pub fn load_stage2_manifest(tmp_dir: &Path) -> Result<Vec<BucketPartSummary>> {
    let manifest_path = tmp_dir.join("stage2.parts.json");
    let file = File::open(&manifest_path).with_context(|| {
        format!(
            "failed to open stage2 manifest: {}",
            manifest_path.display()
        )
    })?;
    let parts = serde_json::from_reader(file).with_context(|| {
        format!(
            "failed to parse stage2 manifest: {}",
            manifest_path.display()
        )
    })?;
    Ok(parts)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct JxkHeapItem {
    kmer: u64,
    sample_idx: u32,
    pos: usize,
}

impl Ord for JxkHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .kmer
            .cmp(&self.kmer)
            .then_with(|| other.sample_idx.cmp(&self.sample_idx))
    }
}

impl PartialOrd for JxkHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct BucketPartWriters {
    bkmer: BufWriter<File>,
    rec: BufWriter<File>,
    rtype: BufWriter<File>,
    rlen: BufWriter<File>,
}

impl BucketPartWriters {
    fn create(
        bkmer_part: &Path,
        pgen_records_part: &Path,
        pgen_types_part: &Path,
        pgen_lengths_part: &Path,
    ) -> Result<Self> {
        Ok(Self {
            bkmer: BufWriter::new(File::create(bkmer_part).with_context(|| {
                format!("failed to create part file: {}", bkmer_part.display())
            })?),
            rec: BufWriter::new(File::create(pgen_records_part).with_context(|| {
                format!(
                    "failed to create part file: {}",
                    pgen_records_part.display()
                )
            })?),
            rtype: BufWriter::new(File::create(pgen_types_part).with_context(|| {
                format!("failed to create part file: {}", pgen_types_part.display())
            })?),
            rlen: BufWriter::new(File::create(pgen_lengths_part).with_context(|| {
                format!(
                    "failed to create part file: {}",
                    pgen_lengths_part.display()
                )
            })?),
        })
    }

    fn flush(&mut self) -> Result<()> {
        self.bkmer.flush()?;
        self.rec.flush()?;
        self.rtype.flush()?;
        self.rlen.flush()?;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn heap_merge_sample_kmers(
    sample_kmers: &mut [Vec<u64>],
    n_samples: usize,
    freq: f64,
    writers_opt: &mut Option<BucketPartWriters>,
    bkmer_part: &Path,
    pgen_records_part: &Path,
    pgen_types_part: &Path,
    pgen_lengths_part: &Path,
    present_samples: &mut Vec<u32>,
    record_buf: &mut Vec<u8>,
    written: &mut u64,
    pgen_max_record_len: &mut u32,
    pgen_max_record_type: &mut u8,
) -> Result<()> {
    let mut heap = BinaryHeap::<JxkHeapItem>::with_capacity(n_samples);
    for (sample_idx, kmers) in sample_kmers.iter().enumerate() {
        if let Some(&first_kmer) = kmers.first() {
            heap.push(JxkHeapItem {
                kmer: first_kmer,
                sample_idx: sample_idx as u32,
                pos: 0,
            });
        }
    }
    if heap.is_empty() {
        return Ok(());
    }
    let writers = match writers_opt.as_mut() {
        Some(w) => w,
        None => writers_opt.insert(BucketPartWriters::create(
            bkmer_part,
            pgen_records_part,
            pgen_types_part,
            pgen_lengths_part,
        )?),
    };

    while let Some(item) = heap.pop() {
        let current_kmer = item.kmer;
        present_samples.clear();
        present_samples.push(item.sample_idx);
        let next_pos = item.pos + 1;
        if let Some(&nk) = sample_kmers[item.sample_idx as usize].get(next_pos) {
            heap.push(JxkHeapItem {
                kmer: nk,
                sample_idx: item.sample_idx,
                pos: next_pos,
            });
        } else {
            sample_kmers[item.sample_idx as usize] = Vec::new();
        }

        while let Some(next) = heap.peek().copied() {
            if next.kmer != current_kmer {
                break;
            }
            let next = heap.pop().unwrap();
            present_samples.push(next.sample_idx);
            let np = next.pos + 1;
            if let Some(&nk) = sample_kmers[next.sample_idx as usize].get(np) {
                heap.push(JxkHeapItem {
                    kmer: nk,
                    sample_idx: next.sample_idx,
                    pos: np,
                });
            } else {
                sample_kmers[next.sample_idx as usize] = Vec::new();
            }
        }

        let presence = present_samples.len() as u32;
        let rate = presence as f64 / n_samples as f64;
        if rate < freq || rate > 1.0 - freq {
            continue;
        }

        writers.bkmer.write_all(&current_kmer.to_le_bytes())?;
        let rtype = encode_presence_samples_record(n_samples, present_samples, record_buf)
            .map_err(anyhow::Error::msg)?;
        let rlen = u32::try_from(record_buf.len())
            .context("PGEN presence record exceeds u32 length limit")?;
        writers.rec.write_all(record_buf)?;
        writers.rtype.write_all(&[rtype])?;
        writers.rlen.write_all(&rlen.to_le_bytes())?;
        *pgen_max_record_len = (*pgen_max_record_len).max(rlen);
        *pgen_max_record_type = (*pgen_max_record_type).max(rtype);
        *written += 1;
    }
    Ok(())
}

fn merge_bucket_from_jxk_single_pass(
    bucket_id: usize,
    parts_dir: &Path,
    jxk_pool: &JxkBucketPool,
    config: &Stage2JxkConfig<'_>,
) -> Result<BucketPartSummary> {
    let bkmer_part = parts_dir.join(format!("bucket_{bucket_id:04}.bkmer.part"));
    let pgen_records_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.records"));
    let pgen_types_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.types"));
    let pgen_lengths_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.lengths"));

    let n_samples = jxk_pool.n_samples();
    let mut sample_kmers: Vec<Vec<u64>> = Vec::with_capacity(n_samples);
    for sample_idx in 0..n_samples {
        let mut kmers = Vec::new();
        jxk_pool.read_bucket_filtered(sample_idx, bucket_id, config.min_count, None, &mut kmers)?;
        sample_kmers.push(kmers);
    }

    let mut writers_opt = None;
    let mut present_samples = Vec::<u32>::with_capacity(n_samples);
    let mut record_buf = Vec::<u8>::new();
    let mut written = 0u64;
    let mut pgen_max_record_len = 0u32;
    let mut pgen_max_record_type = 0u8;

    heap_merge_sample_kmers(
        &mut sample_kmers,
        n_samples,
        config.freq,
        &mut writers_opt,
        &bkmer_part,
        &pgen_records_part,
        &pgen_types_part,
        &pgen_lengths_part,
        &mut present_samples,
        &mut record_buf,
        &mut written,
        &mut pgen_max_record_len,
        &mut pgen_max_record_type,
    )?;
    if let Some(mut writers) = writers_opt {
        writers.flush()?;
    }

    Ok(BucketPartSummary {
        bucket_id,
        n_kmers: written,
        bkmer_part: bkmer_part.to_string_lossy().into_owned(),
        pgen_records_part: pgen_records_part.to_string_lossy().into_owned(),
        pgen_types_part: pgen_types_part.to_string_lossy().into_owned(),
        pgen_lengths_part: pgen_lengths_part.to_string_lossy().into_owned(),
        pgen_max_record_len,
        pgen_max_record_type,
    })
}

fn merge_bucket_from_jxk_bounded(
    bucket_id: usize,
    parts_dir: &Path,
    jxk_pool: &JxkBucketPool,
    ram_budget_bytes: u64,
    config: &Stage2JxkConfig<'_>,
    pool: &rayon::ThreadPool,
) -> Result<BucketPartSummary> {
    let bkmer_part = parts_dir.join(format!("bucket_{bucket_id:04}.bkmer.part"));
    let pgen_records_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.records"));
    let pgen_types_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.types"));
    let pgen_lengths_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.lengths"));

    let n_samples = jxk_pool.n_samples();
    let total_kmers = jxk_pool.bucket_total_kmers(bucket_id);
    if total_kmers == 0 {
        return Ok(BucketPartSummary {
            bucket_id,
            n_kmers: 0,
            bkmer_part: bkmer_part.to_string_lossy().into_owned(),
            pgen_records_part: pgen_records_part.to_string_lossy().into_owned(),
            pgen_types_part: pgen_types_part.to_string_lossy().into_owned(),
            pgen_lengths_part: pgen_lengths_part.to_string_lossy().into_owned(),
            pgen_max_record_len: 0,
            pgen_max_record_type: 0,
        });
    }

    let est_bytes = jxk_pool.bucket_decode_bytes(bucket_id);
    let mut writers_opt = None;
    let mut present_samples = Vec::<u32>::with_capacity(n_samples);
    let mut record_buf = Vec::<u8>::new();
    let mut written = 0u64;
    let mut pgen_max_record_len = 0u32;
    let mut pgen_max_record_type = 0u8;

    if est_bytes <= ram_budget_bytes {
        // Bucket fits in RAM: decode all samples once in parallel, 0 temp disk.
        let mut sample_kmers: Vec<Vec<u64>> = pool.install(|| {
            (0..n_samples)
                .into_par_iter()
                .map(|sample_idx| -> Result<Vec<u64>> {
                    let mut kmers = Vec::new();
                    jxk_pool.read_bucket_filtered(
                        sample_idx,
                        bucket_id,
                        config.min_count,
                        None,
                        &mut kmers,
                    )?;
                    Ok(kmers)
                })
                .collect::<Result<Vec<_>>>()
        })?;

        heap_merge_sample_kmers(
            &mut sample_kmers,
            n_samples,
            config.freq,
            &mut writers_opt,
            &bkmer_part,
            &pgen_records_part,
            &pgen_types_part,
            &pgen_lengths_part,
            &mut present_samples,
            &mut record_buf,
            &mut written,
            &mut pgen_max_record_len,
            &mut pgen_max_record_type,
        )?;
    } else {
        // Bucket exceeds ram_budget_bytes: pack sample batches by actual k-mer count
        // (immune to key-space skew, reading each .jxk bucket exactly once) into 1 temporary
        // sub-run file (1 OS FD, automatically deleted on drop).
        let batch_budget = (ram_budget_bytes / 2).max(16 * 1024);
        let subrun_path = parts_dir.join(format!(".bucket_{bucket_id:04}.subruns.tmp"));
        let mut subrun_writer = PresenceSubrunWriter::create(subrun_path)?;
        let mut s_start = 0usize;
        while s_start < n_samples {
            let first_sample_bytes = jxk_pool.sample_bucket_decode_bytes(s_start, bucket_id);
            if first_sample_bytes > ram_budget_bytes {
                jxk_pool.stream_bucket_into_subrun(
                    s_start,
                    bucket_id,
                    config.min_count,
                    &mut subrun_writer,
                )?;
                s_start += 1;
                continue;
            }
            let mut batch_bytes = first_sample_bytes;
            let mut s_end = s_start + 1;
            while s_end < n_samples {
                let sample_bytes = jxk_pool.sample_bucket_decode_bytes(s_end, bucket_id);
                if batch_bytes.saturating_add(sample_bytes) > batch_budget {
                    break;
                }
                batch_bytes = batch_bytes.saturating_add(sample_bytes);
                s_end += 1;
            }
            let mut batch_kmers: Vec<Vec<u64>> = pool.install(|| {
                (s_start..s_end)
                    .into_par_iter()
                    .map(|sample_idx| -> Result<Vec<u64>> {
                        let mut kmers = Vec::new();
                        jxk_pool.read_bucket_filtered(
                            sample_idx,
                            bucket_id,
                            config.min_count,
                            None,
                            &mut kmers,
                        )?;
                        Ok(kmers)
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            subrun_writer.append_sample_batch(s_start, &mut batch_kmers)?;
            s_start = s_end;
        }
        let subrun_reader = subrun_writer.finish()?;
        subrun_reader.merge_each_kmer(n_samples, |current_kmer, present| {
            let presence = present.len() as u32;
            let rate = presence as f64 / n_samples as f64;
            if rate < config.freq || rate > 1.0 - config.freq {
                return Ok(());
            }
            let writers = match writers_opt.as_mut() {
                Some(w) => w,
                None => writers_opt.insert(BucketPartWriters::create(
                    &bkmer_part,
                    &pgen_records_part,
                    &pgen_types_part,
                    &pgen_lengths_part,
                )?),
            };
            writers.bkmer.write_all(&current_kmer.to_le_bytes())?;
            let rtype = encode_presence_samples_record(n_samples, present, &mut record_buf)
                .map_err(anyhow::Error::msg)?;
            let rlen = u32::try_from(record_buf.len())
                .context("PGEN presence record exceeds u32 length limit")?;
            writers.rec.write_all(&record_buf)?;
            writers.rtype.write_all(&[rtype])?;
            writers.rlen.write_all(&rlen.to_le_bytes())?;
            pgen_max_record_len = pgen_max_record_len.max(rlen);
            pgen_max_record_type = pgen_max_record_type.max(rtype);
            written += 1;
            Ok(())
        })?;
        drop(subrun_reader);
    }

    if let Some(mut writers) = writers_opt {
        writers.flush()?;
    }

    Ok(BucketPartSummary {
        bucket_id,
        n_kmers: written,
        bkmer_part: bkmer_part.to_string_lossy().into_owned(),
        pgen_records_part: pgen_records_part.to_string_lossy().into_owned(),
        pgen_types_part: pgen_types_part.to_string_lossy().into_owned(),
        pgen_lengths_part: pgen_lengths_part.to_string_lossy().into_owned(),
        pgen_max_record_len,
        pgen_max_record_type,
    })
}

#[derive(Debug)]
struct RunReader {
    reader: BufReader<File>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HeapItem {
    rec: KmerPresenceRec,
    run_idx: usize,
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rec
            .cmp(&self.rec)
            .then_with(|| other.run_idx.cmp(&self.run_idx))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn merge_bucket(
    bucket_id: usize,
    parts_dir: &Path,
    config: &Stage2Config<'_>,
) -> Result<BucketPartSummary> {
    let bucket_dir = config.tmp_dir.join(format!("bucket_{bucket_id:04}"));
    let run_paths = list_run_files(&bucket_dir)?;
    let bkmer_part = parts_dir.join(format!("bucket_{bucket_id:04}.bkmer.part"));
    let pgen_records_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.records"));
    let pgen_types_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.types"));
    let pgen_lengths_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.lengths"));

    if run_paths.is_empty() {
        return Ok(BucketPartSummary {
            bucket_id,
            n_kmers: 0,
            bkmer_part: bkmer_part.to_string_lossy().into_owned(),
            pgen_records_part: pgen_records_part.to_string_lossy().into_owned(),
            pgen_types_part: pgen_types_part.to_string_lossy().into_owned(),
            pgen_lengths_part: pgen_lengths_part.to_string_lossy().into_owned(),
            pgen_max_record_len: 0,
            pgen_max_record_type: 0,
        });
    }

    let mut runs = Vec::with_capacity(run_paths.len());
    let mut heap = BinaryHeap::new();
    for (run_idx, path) in run_paths.iter().enumerate() {
        let file = File::open(path)
            .with_context(|| format!("failed to open run file: {}", path.display()))?;
        let mut run = RunReader {
            reader: BufReader::new(file),
        };
        if let Some(rec) = read_rec_opt(&mut run.reader)? {
            heap.push(HeapItem { rec, run_idx });
        }
        runs.push(run);
    }

    let mut bkmer_writer = BufWriter::new(
        File::create(&bkmer_part)
            .with_context(|| format!("failed to create part file: {}", bkmer_part.display()))?,
    );
    let mut rec_writer = BufWriter::new(File::create(&pgen_records_part).with_context(|| {
        format!(
            "failed to create part file: {}",
            pgen_records_part.display()
        )
    })?);
    let mut type_writer =
        BufWriter::new(File::create(&pgen_types_part).with_context(|| {
            format!("failed to create part file: {}", pgen_types_part.display())
        })?);
    let mut len_writer = BufWriter::new(File::create(&pgen_lengths_part).with_context(|| {
        format!(
            "failed to create part file: {}",
            pgen_lengths_part.display()
        )
    })?);

    let mut present_samples = Vec::<u32>::new();
    let mut record_buf = Vec::<u8>::new();
    let mut written = 0u64;
    let mut pgen_max_record_len = 0u32;
    let mut pgen_max_record_type = 0u8;

    while let Some(item) = heap.pop() {
        let current_kmer = item.rec.kmer;
        present_samples.clear();
        let mut last_sample = None::<u32>;
        consume_item(
            item,
            &mut runs,
            &mut heap,
            &mut present_samples,
            &mut last_sample,
        )?;

        while let Some(next) = heap.peek().copied() {
            if next.rec.kmer != current_kmer {
                break;
            }
            let next = heap.pop().expect("heap item should exist");
            consume_item(
                next,
                &mut runs,
                &mut heap,
                &mut present_samples,
                &mut last_sample,
            )?;
        }

        let presence = present_samples.len() as u32;
        let rate = presence as f64 / config.n_samples as f64;
        if rate < config.freq || rate > 1.0 - config.freq {
            continue;
        }

        bkmer_writer.write_all(&current_kmer.to_le_bytes())?;
        let rtype =
            encode_presence_samples_record(config.n_samples, &present_samples, &mut record_buf)
                .map_err(anyhow::Error::msg)?;
        let rlen = u32::try_from(record_buf.len())
            .context("PGEN presence record exceeds u32 length limit")?;
        rec_writer.write_all(&record_buf)?;
        type_writer.write_all(&[rtype])?;
        len_writer.write_all(&rlen.to_le_bytes())?;
        pgen_max_record_len = pgen_max_record_len.max(rlen);
        pgen_max_record_type = pgen_max_record_type.max(rtype);
        written += 1;
    }

    bkmer_writer.flush()?;
    rec_writer.flush()?;
    type_writer.flush()?;
    len_writer.flush()?;

    Ok(BucketPartSummary {
        bucket_id,
        n_kmers: written,
        bkmer_part: bkmer_part.to_string_lossy().into_owned(),
        pgen_records_part: pgen_records_part.to_string_lossy().into_owned(),
        pgen_types_part: pgen_types_part.to_string_lossy().into_owned(),
        pgen_lengths_part: pgen_lengths_part.to_string_lossy().into_owned(),
        pgen_max_record_len,
        pgen_max_record_type,
    })
}

fn consume_item(
    item: HeapItem,
    runs: &mut [RunReader],
    heap: &mut BinaryHeap<HeapItem>,
    present_samples: &mut Vec<u32>,
    last_sample: &mut Option<u32>,
) -> Result<()> {
    if *last_sample != Some(item.rec.sample_id) {
        present_samples.push(item.rec.sample_id);
        *last_sample = Some(item.rec.sample_id);
    }
    if let Some(next_rec) = read_rec_opt(&mut runs[item.run_idx].reader)? {
        heap.push(HeapItem {
            rec: next_rec,
            run_idx: item.run_idx,
        });
    }
    Ok(())
}

fn list_run_files(bucket_dir: &Path) -> Result<Vec<PathBuf>> {
    if !bucket_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut paths = fs::read_dir(bucket_dir)
        .with_context(|| format!("failed to read bucket dir: {}", bucket_dir.display()))?
        .filter_map(|entry| entry.ok().map(|x| x.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("run_") && name.ends_with(".bin"))
        })
        .collect::<Vec<_>>();
    paths.sort();
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kmer::jxk::{encode_jxk_bucket_u16, JxkWriter};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn stage2_jxk_bounded_subranges_and_low_fd_cap_match_single_pass() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmerge_subrange_test_{stamp}"));
        let parts_single = dir.join("single");
        let parts_bounded = dir.join("bounded");
        fs::create_dir_all(&parts_single).unwrap();
        fs::create_dir_all(&parts_bounded).unwrap();

        let mut paths = Vec::new();
        let mut samples = Vec::new();
        // k=8, bucket_bits=2 -> shift=14, bucket 0 covers [0, 16384)
        for s in 0..6u64 {
            let path = dir.join(format!("sample_{s}.jxk"));
            let mut writer = JxkWriter::create(&path, 8, 2, true, 1, 65535).unwrap();
            let mut kmers = vec![100u64, 5000, 12000]; // shared across all 6
            if s < 3 {
                kmers.push(2500);
                kmers.push(14000);
            }
            if s % 2 == 0 {
                kmers.push(8500);
            }
            kmers.push(300 + s * 10); // unique to sample s
            kmers.sort_unstable();
            let counts = vec![2u16; kmers.len()];
            let payload = encode_jxk_bucket_u16(&kmers, &counts).unwrap();
            writer
                .write_compressed_bucket(0, kmers.len() as u64, &payload)
                .unwrap();
            writer
                .finish(kmers.len() as u64, (kmers.len() * 2) as u64)
                .unwrap();
            samples.push(SampleEntry {
                index: s as u32,
                sample_id: format!("S{s}"),
                jxk_path: path.to_string_lossy().into_owned(),
            });
            paths.push(path);
        }

        let jxk_pool_full = JxkBucketPool::open_with_fd_cap(&paths, 8).unwrap();
        let jxk_pool_tight = JxkBucketPool::open_with_fd_cap(&paths, 1).unwrap();
        let cfg = Stage2JxkConfig {
            tmp_dir: &dir,
            samples: &samples,
            min_count: 1,
            freq: 0.2,
            bucket_bits: 2,
            threads: 4,
            memory_mb: 1,
            progress_callback: None,
            progress_total: 4,
        };
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let p_single =
            merge_bucket_from_jxk_single_pass(0, &parts_single, &jxk_pool_full, &cfg).unwrap();
        // Force 4+ sub-ranges by passing ram_budget_bytes = 64 bytes.
        let p_bounded =
            merge_bucket_from_jxk_bounded(0, &parts_bounded, &jxk_pool_tight, 64, &cfg, &pool)
                .unwrap();

        assert_eq!(p_single.n_kmers, 3); // 2500 (3/6), 8500 (3/6), 14000 (3/6)
        assert_eq!(p_bounded.n_kmers, p_single.n_kmers);
        assert_eq!(p_bounded.pgen_max_record_len, p_single.pgen_max_record_len);
        assert_eq!(
            p_bounded.pgen_max_record_type,
            p_single.pgen_max_record_type
        );
        assert_eq!(
            fs::read(&p_single.bkmer_part).unwrap(),
            fs::read(&p_bounded.bkmer_part).unwrap()
        );
        assert_eq!(
            fs::read(&p_single.pgen_records_part).unwrap(),
            fs::read(&p_bounded.pgen_records_part).unwrap()
        );
        assert_eq!(
            fs::read(&p_single.pgen_types_part).unwrap(),
            fs::read(&p_bounded.pgen_types_part).unwrap()
        );
        assert_eq!(
            fs::read(&p_single.pgen_lengths_part).unwrap(),
            fs::read(&p_bounded.pgen_lengths_part).unwrap()
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
