use crate::kmer::format::SampleEntry;
use crate::kmer::jxk::{compute_jxk_stage2_fd_budget, JxkBucketPool, PresenceSubrunWriter};
use crate::kmer::progress::ProgressFn;
use crate::kmer::record::{read_rec_opt, KmerPresenceRec};
use anyhow::{Context, Result};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

static KSTATS_RUN_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct KstatsTempDirGuard {
    base_dir: PathBuf,
    run_dir: PathBuf,
    created_base: bool,
}

impl KstatsTempDirGuard {
    fn create(base_dir: &Path) -> Result<Self> {
        let created_base = !base_dir.exists();
        if created_base {
            fs::create_dir_all(base_dir).with_context(|| {
                format!("failed to create kstats temp dir: {}", base_dir.display())
            })?;
        }
        let pid = std::process::id();
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..64 {
            let seq = KSTATS_RUN_DIR_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
            let run_dir = base_dir.join(format!(".jx_kstats_run_{pid}_{stamp}_{seq}"));
            match fs::create_dir(&run_dir) {
                Ok(()) => {
                    return Ok(Self {
                        base_dir: base_dir.to_path_buf(),
                        run_dir,
                        created_base,
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "failed to create exclusive kstats temp subdir: {}",
                            run_dir.display()
                        )
                    });
                }
            }
        }
        anyhow::bail!(
            "failed to allocate exclusive kstats temp subdir under {}",
            base_dir.display()
        )
    }

    fn path(&self) -> &Path {
        &self.run_dir
    }
}

impl Drop for KstatsTempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.run_dir);
        if self.created_base {
            let _ = fs::remove_dir(&self.base_dir);
        }
    }
}

pub struct Stage2StatsConfig<'a> {
    pub tmp_dir: &'a Path,
    pub n_samples: usize,
    pub bucket_bits: u8,
    pub threads: usize,
    pub collect_patterns: bool,
    pub progress_callback: Option<ProgressFn>,
    pub progress_total: u64,
}

pub struct Stage2StatsJxkConfig<'a> {
    pub tmp_dir: &'a Path,
    pub samples: &'a [SampleEntry],
    pub min_count: u32,
    pub bucket_bits: u8,
    pub threads: usize,
    pub memory_mb: usize,
    pub collect_patterns: bool,
    pub progress_callback: Option<ProgressFn>,
    pub progress_total: u64,
}

#[derive(Clone, Debug)]
pub struct VennPatternCount {
    pub bit_words: Vec<u64>,
    pub count: u64,
}

#[derive(Clone, Debug)]
pub struct Stage2StatsResult {
    pub pair_counts: Vec<u64>,
    pub venn_patterns: Option<Vec<VennPatternCount>>,
}

pub fn run_stage2_stats(config: &Stage2StatsConfig<'_>) -> Result<Stage2StatsResult> {
    let counts = Arc::new(
        (0..lower_tri_len(config.n_samples)?)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>(),
    );
    let pattern_counts = if config.collect_patterns {
        Some(Arc::new(Mutex::new(HashMap::<Vec<u64>, u64>::new())))
    } else {
        None
    };
    let n_buckets = 1usize << config.bucket_bits;
    let bucket_ids = (0..n_buckets).collect::<Vec<_>>();
    let pool = ThreadPoolBuilder::new()
        .num_threads(config.threads.max(1))
        .build()
        .context("failed to build kstats stage2 thread pool")?;
    let progress_done = Arc::new(AtomicU64::new(0));

    pool.install(|| {
        bucket_ids
            .into_par_iter()
            .map(|bucket_id| {
                let local_patterns = process_bucket(bucket_id, config, counts.as_ref())?;
                if let (Some(global), Some(local)) = (&pattern_counts, local_patterns) {
                    let mut guard = global
                        .lock()
                        .map_err(|_| anyhow::anyhow!("failed to lock venn pattern accumulator"))?;
                    for (bit_words, count) in local {
                        *guard.entry(bit_words).or_insert(0) += count;
                    }
                }
                if let Some(cb) = &config.progress_callback {
                    let done = progress_done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                    cb(done.min(config.progress_total), config.progress_total)?;
                }
                Ok(())
            })
            .collect::<Result<Vec<_>>>()
    })?;

    finalize_stats_result(counts.as_ref(), pattern_counts)
}

/// Direct bucket-by-bucket parallel stats from pre-bucketed canonical `.jxk` files,
/// bypassing Stage 1 temporary runs completely for any sample count.
pub fn run_stage2_stats_from_jxk(config: &Stage2StatsJxkConfig<'_>) -> Result<Stage2StatsResult> {
    let n_samples = config.samples.len();
    let paths: Vec<PathBuf> = config
        .samples
        .iter()
        .map(|s| PathBuf::from(&s.jxk_path))
        .collect();
    let (_max_buckets, input_pool_cap) = compute_jxk_stage2_fd_budget(config.threads, 0);
    let jxk_pool = JxkBucketPool::open_with_fd_cap(&paths, input_pool_cap)?;

    let counts = Arc::new(
        (0..lower_tri_len(n_samples)?)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>(),
    );
    let pattern_counts = if config.collect_patterns {
        Some(Arc::new(Mutex::new(HashMap::<Vec<u64>, u64>::new())))
    } else {
        None
    };
    let n_buckets = 1usize << config.bucket_bits;
    let threads = config.threads.max(1);
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .context("failed to build kstats direct-.jxk thread pool")?;
    let progress_done = Arc::new(AtomicU64::new(0));

    let ram_budget_bytes = (config.memory_mb.max(1) as u64)
        .saturating_mul(1024 * 1024 / 2)
        .max(64 * 1024);
    let max_bucket_bytes = (0..n_buckets)
        .map(|b| jxk_pool.bucket_decode_bytes(b))
        .max()
        .unwrap_or(0);

    if max_bucket_bytes == 0 || max_bucket_bytes.saturating_mul(threads as u64) <= ram_budget_bytes
    {
        let bucket_ids = (0..n_buckets).collect::<Vec<_>>();
        pool.install(|| {
            bucket_ids
                .into_par_iter()
                .map(|bucket_id| {
                    let local_patterns = process_bucket_from_jxk_single_pass(
                        bucket_id,
                        &jxk_pool,
                        config,
                        counts.as_ref(),
                    )?;
                    if let (Some(global), Some(local)) = (&pattern_counts, local_patterns) {
                        let mut guard = global.lock().map_err(|_| {
                            anyhow::anyhow!("failed to lock venn pattern accumulator")
                        })?;
                        for (bit_words, count) in local {
                            *guard.entry(bit_words).or_insert(0) += count;
                        }
                    }
                    if let Some(cb) = &config.progress_callback {
                        let done = progress_done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                        cb(done.min(config.progress_total), config.progress_total)?;
                    }
                    Ok(())
                })
                .collect::<Result<Vec<_>>>()
        })?;
    } else {
        let mut run_tmp_dir: Option<KstatsTempDirGuard> = None;
        for bucket_id in 0..n_buckets {
            let local_patterns = process_bucket_from_jxk_bounded(
                bucket_id,
                &jxk_pool,
                ram_budget_bytes,
                config,
                &mut run_tmp_dir,
                counts.as_ref(),
                &pool,
            )?;
            if let (Some(global), Some(local)) = (&pattern_counts, local_patterns) {
                let mut guard = global
                    .lock()
                    .map_err(|_| anyhow::anyhow!("failed to lock venn pattern accumulator"))?;
                for (bit_words, count) in local {
                    *guard.entry(bit_words).or_insert(0) += count;
                }
            }
            if let Some(cb) = &config.progress_callback {
                let done = progress_done.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                cb(done.min(config.progress_total), config.progress_total)?;
            }
        }
    }

    finalize_stats_result(counts.as_ref(), pattern_counts)
}

fn finalize_stats_result(
    counts: &[AtomicU64],
    pattern_counts: Option<Arc<Mutex<HashMap<Vec<u64>, u64>>>>,
) -> Result<Stage2StatsResult> {
    let pair_counts = counts
        .iter()
        .map(|x| x.load(AtomicOrdering::Relaxed))
        .collect::<Vec<_>>();
    let venn_patterns = if let Some(global) = pattern_counts {
        let guard = global
            .lock()
            .map_err(|_| anyhow::anyhow!("failed to finalize venn pattern accumulator"))?;
        let mut rows = guard
            .iter()
            .map(|(bit_words, count)| VennPatternCount {
                bit_words: bit_words.clone(),
                count: *count,
            })
            .collect::<Vec<_>>();
        rows.sort_by(|a, b| {
            let a_degree = bit_count(&a.bit_words);
            let b_degree = bit_count(&b.bit_words);
            b.count
                .cmp(&a.count)
                .then_with(|| b_degree.cmp(&a_degree))
                .then_with(|| a.bit_words.cmp(&b.bit_words))
        });
        Some(rows)
    } else {
        None
    };
    Ok(Stage2StatsResult {
        pair_counts,
        venn_patterns,
    })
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

fn accumulate_stats_from_sample_kmers(
    sample_kmers: &mut [Vec<u64>],
    n_samples: usize,
    counts: &[AtomicU64],
    pattern_counts: &mut Option<HashMap<Vec<u64>, u64>>,
    present_samples: &mut Vec<u32>,
) {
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

        for &sample_id in present_samples.iter() {
            counts[tri_index(sample_id as usize, sample_id as usize)]
                .fetch_add(1, AtomicOrdering::Relaxed);
        }
        for hi_pos in 1..present_samples.len() {
            let hi = present_samples[hi_pos] as usize;
            for &lo_u32 in &present_samples[..hi_pos] {
                let lo = lo_u32 as usize;
                counts[tri_index(hi, lo)].fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
        if let Some(local) = pattern_counts.as_mut() {
            let bit_words = build_presence_words(n_samples, present_samples);
            *local.entry(bit_words).or_insert(0) += 1;
        }
    }
}

fn process_bucket_from_jxk_single_pass(
    bucket_id: usize,
    jxk_pool: &JxkBucketPool,
    config: &Stage2StatsJxkConfig<'_>,
    counts: &[AtomicU64],
) -> Result<Option<HashMap<Vec<u64>, u64>>> {
    let n_samples = jxk_pool.n_samples();
    let mut sample_kmers: Vec<Vec<u64>> = Vec::with_capacity(n_samples);
    for sample_idx in 0..n_samples {
        let mut kmers = Vec::new();
        jxk_pool.read_bucket_filtered(sample_idx, bucket_id, config.min_count, None, &mut kmers)?;
        sample_kmers.push(kmers);
    }
    let mut pattern_counts = config.collect_patterns.then(HashMap::new);
    let mut present_samples = Vec::<u32>::with_capacity(n_samples);
    accumulate_stats_from_sample_kmers(
        &mut sample_kmers,
        n_samples,
        counts,
        &mut pattern_counts,
        &mut present_samples,
    );
    Ok(pattern_counts)
}

fn process_bucket_from_jxk_bounded(
    bucket_id: usize,
    jxk_pool: &JxkBucketPool,
    ram_budget_bytes: u64,
    config: &Stage2StatsJxkConfig<'_>,
    run_tmp_dir: &mut Option<KstatsTempDirGuard>,
    counts: &[AtomicU64],
    pool: &rayon::ThreadPool,
) -> Result<Option<HashMap<Vec<u64>, u64>>> {
    let n_samples = jxk_pool.n_samples();
    let total_kmers = jxk_pool.bucket_total_kmers(bucket_id);
    let mut pattern_counts = config.collect_patterns.then(HashMap::new);
    if total_kmers == 0 {
        return Ok(pattern_counts);
    }
    let est_bytes = jxk_pool.bucket_decode_bytes(bucket_id);
    let mut present_samples = Vec::<u32>::with_capacity(n_samples);

    if est_bytes <= ram_budget_bytes {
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
        accumulate_stats_from_sample_kmers(
            &mut sample_kmers,
            n_samples,
            counts,
            &mut pattern_counts,
            &mut present_samples,
        );
    } else {
        let batch_budget = (ram_budget_bytes / 2).max(16 * 1024);
        let tmp_guard = match run_tmp_dir.as_ref() {
            Some(g) => g,
            None => run_tmp_dir.insert(KstatsTempDirGuard::create(config.tmp_dir)?),
        };
        let subrun_path = tmp_guard
            .path()
            .join(format!(".kstats_bucket_{bucket_id:04}.subruns.tmp"));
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
        subrun_reader.merge_each_kmer(n_samples, |_kmer, present| {
            for &sample_id in present {
                counts[tri_index(sample_id as usize, sample_id as usize)]
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }
            for hi_pos in 1..present.len() {
                let hi = present[hi_pos] as usize;
                for &lo_u32 in &present[..hi_pos] {
                    let lo = lo_u32 as usize;
                    counts[tri_index(hi, lo)].fetch_add(1, AtomicOrdering::Relaxed);
                }
            }
            if let Some(local) = pattern_counts.as_mut() {
                let bit_words = build_presence_words(n_samples, present);
                *local.entry(bit_words).or_insert(0) += 1;
            }
            Ok(())
        })?;
        drop(subrun_reader);
    }
    Ok(pattern_counts)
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

fn process_bucket(
    bucket_id: usize,
    config: &Stage2StatsConfig<'_>,
    counts: &[AtomicU64],
) -> Result<Option<HashMap<Vec<u64>, u64>>> {
    let bucket_dir = config.tmp_dir.join(format!("bucket_{bucket_id:04}"));
    let run_paths = list_run_files(&bucket_dir)?;
    if run_paths.is_empty() {
        return Ok(config.collect_patterns.then(HashMap::new));
    }

    let mut runs = Vec::with_capacity(run_paths.len());
    let mut heap = BinaryHeap::new();
    let mut pattern_counts = config.collect_patterns.then(HashMap::new);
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

    let mut present_samples = Vec::<u32>::new();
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

        for &sample_id in &present_samples {
            counts[tri_index(sample_id as usize, sample_id as usize)]
                .fetch_add(1, AtomicOrdering::Relaxed);
        }
        for hi_pos in 1..present_samples.len() {
            let hi = present_samples[hi_pos] as usize;
            for &lo_u32 in &present_samples[..hi_pos] {
                let lo = lo_u32 as usize;
                counts[tri_index(hi, lo)].fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
        if let Some(local) = pattern_counts.as_mut() {
            let bit_words = build_presence_words(config.n_samples, &present_samples);
            *local.entry(bit_words).or_insert(0) += 1;
        }
    }
    Ok(pattern_counts)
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

fn lower_tri_len(n: usize) -> Result<usize> {
    n.checked_mul(n + 1)
        .and_then(|x| x.checked_div(2))
        .ok_or_else(|| anyhow::anyhow!("pairwise matrix size overflow"))
}

fn tri_index(i: usize, j: usize) -> usize {
    let (hi, lo) = if i >= j { (i, j) } else { (j, i) };
    hi * (hi + 1) / 2 + lo
}

fn build_presence_words(n_samples: usize, present_samples: &[u32]) -> Vec<u64> {
    let mut words = vec![0u64; n_samples.div_ceil(64)];
    for &sample_id in present_samples {
        let idx = sample_id as usize;
        let word_idx = idx / 64;
        let bit_idx = idx % 64;
        words[word_idx] |= 1u64 << bit_idx;
    }
    words
}

fn bit_count(words: &[u64]) -> u32 {
    words.iter().map(|word| word.count_ones()).sum::<u32>()
}
