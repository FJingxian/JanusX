use crate::kmer::format::SampleEntry;
use crate::kmer::jxk::{
    compute_jxk_stage2_fd_budget, compute_jxk_stage2_ram_budget, JxkBucketPool, LoserTree,
    PresenceSubrunWriter,
};
use crate::kmer::progress::ProgressFn;
use crate::kmer::record::read_rec_opt;
use anyhow::{Context, Result};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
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
    pub memory_mb: usize,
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

const STATS_BATCH_WORDS: usize = 16; // 1,024 k-mers per bit-sliced popcnt flush

enum CountsSink<'a> {
    Local(&'a mut [u64]),
    Atomic(&'a [AtomicU64]),
}

impl CountsSink<'_> {
    #[inline]
    fn add(&mut self, idx: usize, delta: u64) {
        if delta == 0 {
            return;
        }
        match self {
            CountsSink::Local(slice) => slice[idx] += delta,
            CountsSink::Atomic(slice) => {
                slice[idx].fetch_add(delta, AtomicOrdering::Relaxed);
            }
        }
    }
}

/// Hybrid pairwise intersection accumulator:
/// - Sparse k-mers (`m < dense_threshold`) update directly into the lower-triangular sink.
/// - Dense k-mers (`m >= dense_threshold`) are packed into an `N x 16` (`u64`) bit-slice
///   matrix and flushed every 1,024 k-mers via sequential hardware `popcnt`.
struct PairwiseBatchAccumulator {
    n_samples: usize,
    dense_threshold: usize,
    bits: Vec<u64>,
    seen_gen: Vec<u32>,
    active_samples: Vec<usize>,
    batch_gen: u32,
    kmer_pos: usize,
}

impl PairwiseBatchAccumulator {
    fn new(n_samples: usize) -> Self {
        Self::with_dense_threshold(n_samples, (n_samples / 16).max(16))
    }

    fn with_dense_threshold(n_samples: usize, dense_threshold: usize) -> Self {
        Self {
            n_samples,
            dense_threshold: dense_threshold.max(2),
            bits: Vec::new(),
            seen_gen: Vec::new(),
            active_samples: Vec::new(),
            batch_gen: 1,
            kmer_pos: 0,
        }
    }

    #[inline]
    fn add_present(&mut self, present: &[u32], sink: &mut CountsSink<'_>) {
        let m = present.len();
        if m == 0 {
            return;
        }
        if m == 1 {
            let s = present[0] as usize;
            sink.add(tri_index(s, s), 1);
            return;
        }
        if m < self.dense_threshold {
            for &sample_id in present {
                let s = sample_id as usize;
                sink.add(tri_index(s, s), 1);
            }
            for hi_pos in 1..m {
                let hi = present[hi_pos] as usize;
                let row_base = hi * (hi + 1) / 2;
                for &lo_u32 in &present[..hi_pos] {
                    sink.add(row_base + lo_u32 as usize, 1);
                }
            }
            return;
        }
        if self.bits.is_empty() {
            self.bits.resize(self.n_samples * STATS_BATCH_WORDS, 0);
            self.seen_gen.resize(self.n_samples, 0);
            self.active_samples.reserve(self.n_samples);
        }
        let word_idx = self.kmer_pos >> 6;
        let bit_mask = 1u64 << (self.kmer_pos & 63);
        for &sample_id in present {
            let s = sample_id as usize;
            if self.seen_gen[s] != self.batch_gen {
                self.seen_gen[s] = self.batch_gen;
                self.active_samples.push(s);
            }
            self.bits[s * STATS_BATCH_WORDS + word_idx] |= bit_mask;
        }
        self.kmer_pos += 1;
        if self.kmer_pos == STATS_BATCH_WORDS * 64 {
            self.flush(sink);
        }
    }

    fn flush(&mut self, sink: &mut CountsSink<'_>) {
        if self.kmer_pos == 0 {
            return;
        }
        self.active_samples.sort_unstable();
        let n_words = self.kmer_pos.div_ceil(64);
        for (a_idx, &hi) in self.active_samples.iter().enumerate() {
            let hi_off = hi * STATS_BATCH_WORDS;
            let hi_row = &self.bits[hi_off..hi_off + n_words];
            let mut diag = 0u64;
            for &w in hi_row {
                diag += u64::from(w.count_ones());
            }
            sink.add(tri_index(hi, hi), diag);
            let row_base = hi * (hi + 1) / 2;
            for &lo in &self.active_samples[..a_idx] {
                let lo_off = lo * STATS_BATCH_WORDS;
                let lo_row = &self.bits[lo_off..lo_off + n_words];
                let mut shared = 0u64;
                for w in 0..n_words {
                    shared += u64::from((hi_row[w] & lo_row[w]).count_ones());
                }
                sink.add(row_base + lo, shared);
            }
        }
        for s in self.active_samples.drain(..) {
            let off = s * STATS_BATCH_WORDS;
            self.bits[off..off + n_words].fill(0);
        }
        self.kmer_pos = 0;
        self.batch_gen = self.batch_gen.wrapping_add(1);
        if self.batch_gen == 0 {
            self.seen_gen.fill(0);
            self.batch_gen = 1;
        }
    }
}

fn merge_worker_counts(mut worker_counts: Vec<Vec<u64>>, tri_len: usize) -> Vec<u64> {
    let mut iter = worker_counts.drain(..);
    let Some(mut merged) = iter.next() else {
        return vec![0u64; tri_len];
    };
    for other in iter {
        for (dst, src) in merged.iter_mut().zip(other.iter()) {
            *dst += *src;
        }
    }
    merged
}

fn can_use_thread_local_counts(tri_len: usize, n_workers: usize, memory_mb: usize) -> bool {
    let ram_budget_bytes = (memory_mb.max(1) as u64)
        .saturating_mul(1024 * 1024 / 2)
        .max(64 * 1024);
    let local_limit = ram_budget_bytes / 2;
    (tri_len as u64)
        .saturating_mul(8)
        .saturating_mul(n_workers as u64)
        <= local_limit
}

pub fn run_stage2_stats(config: &Stage2StatsConfig<'_>) -> Result<Stage2StatsResult> {
    let tri_len = lower_tri_len(config.n_samples)?;
    let threads = config.threads.max(1);
    let pattern_counts = if config.collect_patterns {
        Some(Arc::new(Mutex::new(HashMap::<Vec<u64>, u64>::new())))
    } else {
        None
    };
    let n_buckets = 1usize << config.bucket_bits;
    let n_workers = threads.min(n_buckets).max(1);
    let pool = ThreadPoolBuilder::new()
        .num_threads(n_workers)
        .build()
        .context("failed to build kstats stage2 thread pool")?;
    let progress_done = Arc::new(AtomicU64::new(0));
    let use_thread_local = can_use_thread_local_counts(tri_len, n_workers, config.memory_mb);

    let pair_counts = if use_thread_local {
        let next_bucket = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let worker_counts = pool.install(|| {
            (0..n_workers)
                .into_par_iter()
                .map(|_| -> Result<Vec<u64>> {
                    let mut local_counts = vec![0u64; tri_len];
                    let mut accum = PairwiseBatchAccumulator::new(config.n_samples);
                    let mut sink = CountsSink::Local(&mut local_counts);
                    while !aborted.load(AtomicOrdering::Relaxed) {
                        let bucket_id = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
                        if bucket_id >= n_buckets {
                            break;
                        }
                        let local_patterns =
                            match process_bucket(bucket_id, config, &mut accum, &mut sink) {
                                Ok(p) => p,
                                Err(err) => {
                                    aborted.store(true, AtomicOrdering::Relaxed);
                                    return Err(err);
                                }
                            };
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
                            if let Err(err) =
                                cb(done.min(config.progress_total), config.progress_total)
                            {
                                aborted.store(true, AtomicOrdering::Relaxed);
                                return Err(err);
                            }
                        }
                    }
                    accum.flush(&mut sink);
                    Ok(local_counts)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        merge_worker_counts(worker_counts, tri_len)
    } else {
        let counts = Arc::new((0..tri_len).map(|_| AtomicU64::new(0)).collect::<Vec<_>>());
        let next_bucket = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        pool.install(|| {
            (0..n_workers)
                .into_par_iter()
                .map(|_| -> Result<()> {
                    let mut accum = PairwiseBatchAccumulator::new(config.n_samples);
                    let mut sink = CountsSink::Atomic(counts.as_ref());
                    while !aborted.load(AtomicOrdering::Relaxed) {
                        let bucket_id = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
                        if bucket_id >= n_buckets {
                            break;
                        }
                        let local_patterns =
                            match process_bucket(bucket_id, config, &mut accum, &mut sink) {
                                Ok(p) => p,
                                Err(err) => {
                                    aborted.store(true, AtomicOrdering::Relaxed);
                                    return Err(err);
                                }
                            };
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
                            if let Err(err) =
                                cb(done.min(config.progress_total), config.progress_total)
                            {
                                aborted.store(true, AtomicOrdering::Relaxed);
                                return Err(err);
                            }
                        }
                    }
                    accum.flush(&mut sink);
                    Ok(())
                })
                .collect::<Result<Vec<_>>>()
        })?;
        counts
            .iter()
            .map(|x| x.load(AtomicOrdering::Relaxed))
            .collect::<Vec<_>>()
    };

    finalize_stats_result(pair_counts, pattern_counts)
}

/// Direct bucket-by-bucket parallel stats from pre-bucketed canonical `.jxk` files,
/// bypassing Stage 1 temporary runs completely for any sample count.
pub fn run_stage2_stats_from_jxk(config: &Stage2StatsJxkConfig<'_>) -> Result<Stage2StatsResult> {
    let n_samples = config.samples.len();
    let tri_len = lower_tri_len(n_samples)?;
    let paths: Vec<PathBuf> = config
        .samples
        .iter()
        .map(|s| PathBuf::from(&s.jxk_path))
        .collect();
    let (_max_buckets, input_pool_cap) = compute_jxk_stage2_fd_budget(config.threads, 0);
    let mut jxk_pool = JxkBucketPool::open_with_fd_cap(&paths, input_pool_cap)?;
    let threads = config.threads.max(1);
    let (ram_budget_bytes, tls_retain_limit) =
        compute_jxk_stage2_ram_budget(config.memory_mb, threads);
    jxk_pool.set_tls_retain_limit(tls_retain_limit);

    let pattern_counts = if config.collect_patterns {
        Some(Arc::new(Mutex::new(HashMap::<Vec<u64>, u64>::new())))
    } else {
        None
    };
    let n_buckets = 1usize << config.bucket_bits;
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .context("failed to build kstats direct-.jxk thread pool")?;
    let progress_done = Arc::new(AtomicU64::new(0));

    let max_bucket_bytes = (0..n_buckets)
        .map(|b| jxk_pool.bucket_decode_bytes(b))
        .max()
        .unwrap_or(0);

    let pair_counts = if max_bucket_bytes == 0
        || max_bucket_bytes.saturating_mul(threads as u64) <= ram_budget_bytes
    {
        let n_workers = threads.min(n_buckets).max(1);
        let use_thread_local = can_use_thread_local_counts(tri_len, n_workers, config.memory_mb);
        let next_bucket = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        if use_thread_local {
            let worker_counts = pool.install(|| {
                (0..n_workers)
                    .into_par_iter()
                    .map(|_| -> Result<Vec<u64>> {
                        let mut local_counts = vec![0u64; tri_len];
                        let mut accum = PairwiseBatchAccumulator::new(n_samples);
                        let mut sink = CountsSink::Local(&mut local_counts);
                        while !aborted.load(AtomicOrdering::Relaxed) {
                            let bucket_id = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
                            if bucket_id >= n_buckets {
                                break;
                            }
                            let res = process_bucket_from_jxk_single_pass(
                                bucket_id, &jxk_pool, config, &mut accum, &mut sink,
                            );
                            let local_patterns = match res {
                                Ok(p) => p,
                                Err(err) => {
                                    aborted.store(true, AtomicOrdering::Relaxed);
                                    return Err(err);
                                }
                            };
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
                                if let Err(err) =
                                    cb(done.min(config.progress_total), config.progress_total)
                                {
                                    aborted.store(true, AtomicOrdering::Relaxed);
                                    return Err(err);
                                }
                            }
                        }
                        accum.flush(&mut sink);
                        Ok(local_counts)
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            merge_worker_counts(worker_counts, tri_len)
        } else {
            let counts = Arc::new((0..tri_len).map(|_| AtomicU64::new(0)).collect::<Vec<_>>());
            pool.install(|| {
                (0..n_workers)
                    .into_par_iter()
                    .map(|_| -> Result<()> {
                        let mut accum = PairwiseBatchAccumulator::new(n_samples);
                        let mut sink = CountsSink::Atomic(counts.as_ref());
                        while !aborted.load(AtomicOrdering::Relaxed) {
                            let bucket_id = next_bucket.fetch_add(1, AtomicOrdering::Relaxed);
                            if bucket_id >= n_buckets {
                                break;
                            }
                            let res = process_bucket_from_jxk_single_pass(
                                bucket_id, &jxk_pool, config, &mut accum, &mut sink,
                            );
                            let local_patterns = match res {
                                Ok(p) => p,
                                Err(err) => {
                                    aborted.store(true, AtomicOrdering::Relaxed);
                                    return Err(err);
                                }
                            };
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
                                if let Err(err) =
                                    cb(done.min(config.progress_total), config.progress_total)
                                {
                                    aborted.store(true, AtomicOrdering::Relaxed);
                                    return Err(err);
                                }
                            }
                        }
                        accum.flush(&mut sink);
                        Ok(())
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            counts
                .iter()
                .map(|x| x.load(AtomicOrdering::Relaxed))
                .collect::<Vec<_>>()
        }
    } else {
        let mut local_counts = vec![0u64; tri_len];
        let mut accum = PairwiseBatchAccumulator::new(n_samples);
        let mut run_tmp_dir: Option<KstatsTempDirGuard> = None;
        for bucket_id in 0..n_buckets {
            let mut sink = CountsSink::Local(&mut local_counts);
            let local_patterns = process_bucket_from_jxk_bounded(
                bucket_id,
                &jxk_pool,
                ram_budget_bytes,
                config,
                &mut run_tmp_dir,
                &mut accum,
                &mut sink,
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
        let mut sink = CountsSink::Local(&mut local_counts);
        accum.flush(&mut sink);
        local_counts
    };

    finalize_stats_result(pair_counts, pattern_counts)
}

fn finalize_stats_result(
    pair_counts: Vec<u64>,
    pattern_counts: Option<Arc<Mutex<HashMap<Vec<u64>, u64>>>>,
) -> Result<Stage2StatsResult> {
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

fn accumulate_stats_from_sample_kmers(
    sample_kmers: &mut [Vec<u64>],
    n_samples: usize,
    accum: &mut PairwiseBatchAccumulator,
    sink: &mut CountsSink<'_>,
    pattern_counts: &mut Option<HashMap<Vec<u64>, u64>>,
    present_samples: &mut Vec<u32>,
) {
    let initial: Vec<Option<u64>> = sample_kmers.iter().map(|v| v.first().copied()).collect();
    let mut tree = LoserTree::new(initial);
    let mut positions = vec![0usize; sample_kmers.len()];
    while let Some((first_idx, current_kmer)) = tree.peek_winner() {
        present_samples.clear();
        present_samples.push(first_idx as u32);
        positions[first_idx] += 1;
        let next_key = sample_kmers[first_idx].get(positions[first_idx]).copied();
        if next_key.is_none() {
            sample_kmers[first_idx] = Vec::new();
        }
        tree.replace_winner(next_key);

        while let Some((sample_idx, nk)) = tree.peek_winner() {
            if nk != current_kmer {
                break;
            }
            present_samples.push(sample_idx as u32);
            positions[sample_idx] += 1;
            let next_key = sample_kmers[sample_idx].get(positions[sample_idx]).copied();
            if next_key.is_none() {
                sample_kmers[sample_idx] = Vec::new();
            }
            tree.replace_winner(next_key);
        }

        accum.add_present(present_samples, sink);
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
    accum: &mut PairwiseBatchAccumulator,
    sink: &mut CountsSink<'_>,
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
        accum,
        sink,
        &mut pattern_counts,
        &mut present_samples,
    );
    Ok(pattern_counts)
}

#[allow(clippy::too_many_arguments)]
fn process_bucket_from_jxk_bounded(
    bucket_id: usize,
    jxk_pool: &JxkBucketPool,
    ram_budget_bytes: u64,
    config: &Stage2StatsJxkConfig<'_>,
    run_tmp_dir: &mut Option<KstatsTempDirGuard>,
    accum: &mut PairwiseBatchAccumulator,
    sink: &mut CountsSink<'_>,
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
            accum,
            sink,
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
            accum.add_present(present, sink);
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

fn process_bucket(
    bucket_id: usize,
    config: &Stage2StatsConfig<'_>,
    accum: &mut PairwiseBatchAccumulator,
    sink: &mut CountsSink<'_>,
) -> Result<Option<HashMap<Vec<u64>, u64>>> {
    let bucket_dir = config.tmp_dir.join(format!("bucket_{bucket_id:04}"));
    let run_paths = list_run_files(&bucket_dir)?;
    if run_paths.is_empty() {
        return Ok(config.collect_patterns.then(HashMap::new));
    }

    let mut runs = Vec::with_capacity(run_paths.len());
    let mut initial = Vec::with_capacity(run_paths.len().next_power_of_two());
    let mut pattern_counts = config.collect_patterns.then(HashMap::new);
    for path in &run_paths {
        let file = File::open(path)
            .with_context(|| format!("failed to open run file: {}", path.display()))?;
        let mut run = RunReader {
            reader: BufReader::new(file),
        };
        initial.push(read_rec_opt(&mut run.reader)?.map(|r| (r.kmer, r.sample_id)));
        runs.push(run);
    }
    let mut tree = LoserTree::new(initial);
    let mut present_samples = Vec::<u32>::with_capacity(config.n_samples);

    while let Some((first_run, (current_kmer, first_sample))) = tree.peek_winner() {
        present_samples.clear();
        present_samples.push(first_sample);
        let mut last_sample = first_sample;
        let next_key = read_rec_opt(&mut runs[first_run].reader)?.map(|r| (r.kmer, r.sample_id));
        tree.replace_winner(next_key);

        while let Some((run_idx, (nk, sample_id))) = tree.peek_winner() {
            if nk != current_kmer {
                break;
            }
            if sample_id != last_sample {
                present_samples.push(sample_id);
                last_sample = sample_id;
            }
            let next_key = read_rec_opt(&mut runs[run_idx].reader)?.map(|r| (r.kmer, r.sample_id));
            tree.replace_winner(next_key);
        }

        accum.add_present(&present_samples, sink);
        if let Some(local) = pattern_counts.as_mut() {
            let bit_words = build_presence_words(config.n_samples, &present_samples);
            *local.entry(bit_words).or_insert(0) += 1;
        }
    }
    Ok(pattern_counts)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_batch_accumulator_matches_scalar_across_multiple_flushes() {
        let n_samples = 40usize;
        let tri_len = lower_tri_len(n_samples).unwrap();
        let mut expected = vec![0u64; tri_len];
        let mut actual = vec![0u64; tri_len];
        // Force dense bit-slice path for m >= 4 while keeping m = 1..3 on the scalar path.
        let mut accum = PairwiseBatchAccumulator::with_dense_threshold(n_samples, 4);
        let mut sink = CountsSink::Local(&mut actual);

        let mut present = Vec::<u32>::new();
        for step in 0..2500usize {
            present.clear();
            match step % 5 {
                0 => present.push((step % n_samples) as u32),
                1 => {
                    let a = (step % (n_samples - 1)) as u32;
                    present.push(a);
                    present.push(a + 1);
                }
                _ => {
                    let stride = 1 + (step % 4);
                    let mut s = step % 3;
                    while s < n_samples {
                        present.push(s as u32);
                        s += stride;
                    }
                }
            }
            for &s in &present {
                expected[tri_index(s as usize, s as usize)] += 1;
            }
            for hi_pos in 1..present.len() {
                let hi = present[hi_pos] as usize;
                for &lo in &present[..hi_pos] {
                    expected[tri_index(hi, lo as usize)] += 1;
                }
            }
            accum.add_present(&present, &mut sink);
        }
        accum.flush(&mut sink);
        assert_eq!(actual, expected);
    }
}
