use crate::kmer::format::{BucketPartSummary, SampleEntry};
use crate::kmer::jxk::JxkFile;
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
/// bypassing Stage 1 temporary runs completely.
pub fn run_stage2_from_jxk(config: &Stage2JxkConfig<'_>) -> Result<Vec<BucketPartSummary>> {
    if !(0.0..=0.5).contains(&config.freq) {
        bail!("freq must be within [0, 0.5]");
    }

    let parts_dir = config.tmp_dir.join("parts");
    fs::create_dir_all(&parts_dir)
        .with_context(|| format!("failed to create parts dir: {}", parts_dir.display()))?;

    let files: Vec<JxkFile> = config
        .samples
        .iter()
        .map(|s| {
            JxkFile::open(Path::new(&s.jxk_path))
                .with_context(|| format!("failed to open .jxk for sample {}", s.sample_id))
        })
        .collect::<Result<Vec<_>>>()?;

    let n_buckets = 1usize << config.bucket_bits;
    let bucket_ids = (0..n_buckets).collect::<Vec<_>>();
    let pool = ThreadPoolBuilder::new()
        .num_threads(config.threads.max(1))
        .build()
        .context("failed to build stage2 direct-.jxk thread pool")?;
    let progress_done = Arc::new(AtomicU64::new(0));

    let mut parts = pool.install(|| {
        bucket_ids
            .into_par_iter()
            .map(|bucket_id| {
                let part = merge_bucket_from_jxk(bucket_id, &parts_dir, &files, config)?;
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

fn merge_bucket_from_jxk(
    bucket_id: usize,
    parts_dir: &Path,
    files: &[JxkFile],
    config: &Stage2JxkConfig<'_>,
) -> Result<BucketPartSummary> {
    let bkmer_part = parts_dir.join(format!("bucket_{bucket_id:04}.bkmer.part"));
    let pgen_records_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.records"));
    let pgen_types_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.types"));
    let pgen_lengths_part = parts_dir.join(format!("bucket_{bucket_id:04}.pgen.lengths"));

    let n_samples = files.len();
    let mut sample_kmers: Vec<Vec<u64>> = Vec::with_capacity(n_samples);
    let mut heap = BinaryHeap::<JxkHeapItem>::with_capacity(n_samples);
    let mut tmp_kmers = Vec::new();
    let mut tmp_counts = Vec::new();

    for (sample_idx, jxk) in files.iter().enumerate() {
        let n = jxk.read_bucket(bucket_id, &mut tmp_kmers, &mut tmp_counts)?;
        let mut filtered = Vec::new();
        if n > 0 {
            if config.min_count <= 1 {
                filtered.extend_from_slice(&tmp_kmers);
            } else {
                filtered.reserve(n);
                for (&kmer, &cnt) in tmp_kmers.iter().zip(tmp_counts.iter()) {
                    if cnt >= config.min_count {
                        filtered.push(kmer);
                    }
                }
            }
        }
        if let Some(&first_kmer) = filtered.first() {
            heap.push(JxkHeapItem {
                kmer: first_kmer,
                sample_idx: sample_idx as u32,
                pos: 0,
            });
        }
        sample_kmers.push(filtered);
    }

    if heap.is_empty() {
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

    let mut present_samples = Vec::<u32>::with_capacity(n_samples);
    let mut record_buf = Vec::<u8>::new();
    let mut written = 0u64;
    let mut pgen_max_record_len = 0u32;
    let mut pgen_max_record_type = 0u8;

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
            }
        }

        let presence = present_samples.len() as u32;
        let rate = presence as f64 / n_samples as f64;
        if rate < config.freq || rate > 1.0 - config.freq {
            continue;
        }

        bkmer_writer.write_all(&current_kmer.to_le_bytes())?;
        let rtype = encode_presence_samples_record(n_samples, &present_samples, &mut record_buf)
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
