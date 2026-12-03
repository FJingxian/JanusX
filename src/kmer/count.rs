use crate::kmer::encode::{bucket_id_from_code, encode_base_acgt};
use crate::kmer::jxk::{
    encode_jxk_bucket_u16, resolve_jxk_path, JxkWriter, JXK_DEFAULT_BUCKET_BITS,
};
use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const RUN_REC_BYTES: usize = 12; // kmer: u64 + count: u32
static TEMP_RUN_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempRunDirGuard {
    path: PathBuf,
}

impl TempRunDirGuard {
    fn create_under(parent_tmp_dir: &Path) -> Result<Self> {
        fs::create_dir_all(parent_tmp_dir).with_context(|| {
            format!(
                "failed to create tmp parent dir: {}",
                parent_tmp_dir.display()
            )
        })?;
        let pid = std::process::id();
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..1024 {
            let seq = TEMP_RUN_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
            let candidate = parent_tmp_dir.join(format!(".jx_kmer_run_{pid}_{stamp}_{seq}"));
            match fs::create_dir(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "failed to create isolated kmer count tmp dir: {}",
                            candidate.display()
                        )
                    })
                }
            }
        }
        bail!(
            "failed to allocate unique kmer count tmp subdir under {}",
            parent_tmp_dir.display()
        )
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempRunDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct SharedMemBuckets {
    buckets: Vec<Vec<(u64, u32)>>,
    total_entries: usize,
    spilled: bool,
}

#[derive(Clone, Debug)]
pub struct KmerCountArgs {
    pub input_files: Vec<String>,
    pub output_prefix: String,
    pub tmp_dir: String,
    pub kmer_len: u32,
    pub threads: usize,
    pub max_ram_gb: u32,
    pub cutoff_min: u64,
    pub cutoff_max: u64,
    pub counter_max: u64,
    pub canonical: bool,
    pub input_type: String,
}

#[derive(Clone, Debug, Default)]
pub struct KmerCountStatsResult {
    pub output_path: PathBuf,
    pub stage1_time_s: f64,
    pub stage2_time_s: f64,
    pub n_sequences: u64,
    pub tmp_size_stage1: u64,
    pub n_total_kmers: u64,
    pub n_unique_kmers: u64,
    pub n_below_cutoff_min: u64,
    pub n_above_cutoff_max: u64,
    pub max_disk_usage: u64,
}

#[pyfunction(
    name = "kmer_count_run",
    signature = (
        input_files,
        output_prefix,
        tmp_dir = ".",
        kmer_len = 31,
        threads = 0,
        max_ram_gb = 8,
        cutoff_min = 2,
        cutoff_max = 1_000_000_000,
        counter_max = 65_535,
        canonical = true,
        input_type = "auto"
    )
)]
pub fn kmer_count_run_py(
    py: Python<'_>,
    input_files: Vec<String>,
    output_prefix: &str,
    tmp_dir: &str,
    kmer_len: u32,
    threads: usize,
    max_ram_gb: u32,
    cutoff_min: u64,
    cutoff_max: u64,
    counter_max: u64,
    canonical: bool,
    input_type: &str,
) -> PyResult<Py<PyDict>> {
    let args = KmerCountArgs {
        input_files,
        output_prefix: output_prefix.to_string(),
        tmp_dir: tmp_dir.to_string(),
        kmer_len,
        threads,
        max_ram_gb,
        cutoff_min,
        cutoff_max,
        counter_max,
        canonical,
        input_type: input_type.to_string(),
    };

    let stats = py
        .detach(|| run_kmer_count_checked(args))
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("jxk", stats.output_path.to_string_lossy().as_ref())?;
    out.set_item("stage1_time_s", stats.stage1_time_s)?;
    out.set_item("stage2_time_s", stats.stage2_time_s)?;
    out.set_item("n_sequences", stats.n_sequences)?;
    out.set_item("tmp_size_stage1", stats.tmp_size_stage1)?;
    out.set_item("n_total_kmers", stats.n_total_kmers)?;
    out.set_item("n_unique_kmers", stats.n_unique_kmers)?;
    out.set_item("n_below_cutoff_min", stats.n_below_cutoff_min)?;
    out.set_item("n_above_cutoff_max", stats.n_above_cutoff_max)?;
    out.set_item("max_disk_usage", stats.max_disk_usage)?;
    Ok(out.unbind())
}

pub fn run_kmer_count_checked(args: KmerCountArgs) -> Result<KmerCountStatsResult> {
    if args.input_files.is_empty() {
        bail!("input_files cannot be empty");
    }
    if args.output_prefix.trim().is_empty() {
        bail!("output_prefix cannot be empty");
    }
    if args.kmer_len == 0 {
        bail!("kmer_len must be > 0");
    }
    if args.kmer_len > 31 {
        bail!(
            "JanusX pure-Rust kmer counter supports k <= 31 (got {}); for large k (e.g. k >= 63), consider KFC (https://github.com/lrobidou/KFC)",
            args.kmer_len
        );
    }
    if args.max_ram_gb == 0 {
        bail!("max_ram_gb must be > 0");
    }
    if args.cutoff_min == 0 {
        bail!("cutoff_min must be >= 1");
    }
    if args.cutoff_max < args.cutoff_min {
        bail!(
            "cutoff_max ({}) must be >= cutoff_min ({})",
            args.cutoff_max,
            args.cutoff_min
        );
    }
    if args.counter_max == 0 || args.counter_max > u16::MAX as u64 {
        bail!(
            "counter_max must be within 1..={} (got {})",
            u16::MAX,
            args.counter_max
        );
    }

    let threads = if args.threads == 0 {
        std::thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(1)
            .max(1)
    } else {
        args.threads.max(1)
    };
    let bucket_bits = JXK_DEFAULT_BUCKET_BITS;
    let n_buckets = 1usize << bucket_bits;
    let output_path = resolve_jxk_path(&args.output_prefix);
    let parent_tmp_dir = PathBuf::from(&args.tmp_dir);
    let run_tmp_guard = TempRunDirGuard::create_under(&parent_tmp_dir)?;
    let run_tmp_dir = run_tmp_guard.path();

    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .context("failed to build kmer count thread pool")?;

    // Split RAM budget across active workers and shared aggregated in-memory buckets
    // (accounting for Vec capacity growth overhead).
    let total_ram_bytes = (args.max_ram_gb as usize)
        .saturating_mul(1024 * 1024 * 1024)
        .max(256 * 1024 * 1024);
    let active_workers = threads.min(args.input_files.len().max(1)).max(1);
    let worker_budget_bytes = (total_ram_bytes / 2 / active_workers / 2).max(4 * 1024 * 1024);
    let flush_raw_codes_limit = (worker_budget_bytes / std::mem::size_of::<u64>()).max(262_144);
    let global_mem_entries_limit =
        (total_ram_bytes / 4 / std::mem::size_of::<(u64, u32)>()).max(500_000);

    let run_counters: Vec<AtomicUsize> = (0..n_buckets).map(|_| AtomicUsize::new(0)).collect();
    let spilled_bytes = AtomicU64::new(0);
    let n_sequences = AtomicU64::new(0);
    let t1 = Instant::now();

    // Stage 1: parse FASTA/FASTQ files -> partition into bucketed sorted+aggregated runs.
    let in_memory_buckets: Vec<Vec<(u64, u32)>> = if args.input_files.len() > 1 {
        let shared = Mutex::new(SharedMemBuckets {
            buckets: vec![Vec::new(); n_buckets],
            total_entries: 0,
            spilled: false,
        });
        pool.install(|| {
            args.input_files
                .par_iter()
                .try_for_each(|path| -> Result<()> {
                    let maybe_mem = count_file_into_buckets(
                        Path::new(path),
                        &args.input_type,
                        args.kmer_len,
                        args.canonical,
                        bucket_bits,
                        flush_raw_codes_limit,
                        run_tmp_dir,
                        &run_counters,
                        &spilled_bytes,
                        &n_sequences,
                    )?;
                    let Some(local_buckets) = maybe_mem else {
                        // Worker already spilled this file to disk; mark global state as spilled
                        // and flush any buffered in-memory entries to keep peak RAM bounded.
                        let to_spill = {
                            let mut guard = shared.lock().unwrap();
                            guard.spilled = true;
                            if guard.total_entries > 0 {
                                guard.total_entries = 0;
                                Some(std::mem::replace(
                                    &mut guard.buckets,
                                    vec![Vec::new(); n_buckets],
                                ))
                            } else {
                                None
                            }
                        };
                        if let Some(mut prev_buckets) = to_spill {
                            for (b, entries) in prev_buckets.iter_mut().enumerate() {
                                if !entries.is_empty() {
                                    let merged = collapse_sorted_pairs(entries);
                                    spill_bucket_entries(
                                        run_tmp_dir,
                                        b,
                                        &merged,
                                        &run_counters,
                                        &spilled_bytes,
                                    )?;
                                }
                            }
                        }
                        return Ok(());
                    };

                    let local_entries: usize = local_buckets.iter().map(Vec::len).sum();
                    if local_entries == 0 {
                        return Ok(());
                    }

                    let spill_now: Option<(Vec<Vec<(u64, u32)>>, Option<Vec<Vec<(u64, u32)>>>)> = {
                        let mut guard = shared.lock().unwrap();
                        if guard.spilled
                            || guard.total_entries.saturating_add(local_entries)
                                > global_mem_entries_limit
                        {
                            guard.spilled = true;
                            let prev = if guard.total_entries > 0 {
                                guard.total_entries = 0;
                                Some(std::mem::replace(
                                    &mut guard.buckets,
                                    vec![Vec::new(); n_buckets],
                                ))
                            } else {
                                None
                            };
                            Some((local_buckets, prev))
                        } else {
                            for (b, mut vec) in local_buckets.into_iter().enumerate() {
                                if !vec.is_empty() {
                                    if guard.buckets[b].is_empty() {
                                        guard.buckets[b] = vec;
                                    } else {
                                        guard.buckets[b].append(&mut vec);
                                    }
                                }
                            }
                            guard.total_entries = guard.total_entries.saturating_add(local_entries);
                            None
                        }
                    };

                    if let Some((local_to_spill, prev_to_spill)) = spill_now {
                        for (b, entries) in local_to_spill.iter().enumerate() {
                            if !entries.is_empty() {
                                spill_bucket_entries(
                                    run_tmp_dir,
                                    b,
                                    entries,
                                    &run_counters,
                                    &spilled_bytes,
                                )?;
                            }
                        }
                        if let Some(mut prev_buckets) = prev_to_spill {
                            for (b, entries) in prev_buckets.iter_mut().enumerate() {
                                if !entries.is_empty() {
                                    let merged = collapse_sorted_pairs(entries);
                                    spill_bucket_entries(
                                        run_tmp_dir,
                                        b,
                                        &merged,
                                        &run_counters,
                                        &spilled_bytes,
                                    )?;
                                }
                            }
                        }
                    }
                    Ok(())
                })
        })?;
        shared.into_inner().unwrap().buckets
    } else {
        let single_chunk_bytes = (total_ram_bytes / 64).clamp(4 << 20, 16 << 20);
        count_single_file_parallel(
            Path::new(&args.input_files[0]),
            &args.input_type,
            args.kmer_len,
            args.canonical,
            bucket_bits,
            single_chunk_bytes,
            global_mem_entries_limit,
            run_tmp_dir,
            &run_counters,
            &spilled_bytes,
            &n_sequences,
            &pool,
        )?
    };

    let stage1_time_s = t1.elapsed().as_secs_f64();
    let tmp_size_stage1 = spilled_bytes.load(AtomicOrdering::Relaxed);

    // Stage 2: merge each bucket in parallel (in batches to bound peak RAM) -> write .jxk.
    let t2 = Instant::now();
    let mut writer = JxkWriter::create(
        &output_path,
        args.kmer_len,
        bucket_bits,
        args.canonical,
        u32::try_from(args.cutoff_min).unwrap_or(u32::MAX),
        u32::try_from(args.counter_max).unwrap_or(u16::MAX as u32),
    )?;

    let mut total_unique = 0u64;
    let mut total_kmers = 0u64;
    let mut total_below_min = 0u64;
    let mut total_above_max = 0u64;

    let batch_buckets = (threads * 4).clamp(16, 128);
    let mut mem_buckets = in_memory_buckets;
    let mut start_b = 0usize;
    while start_b < n_buckets {
        let end_b = (start_b + batch_buckets).min(n_buckets);
        let batch_items: Vec<(usize, Vec<(u64, u32)>)> = (start_b..end_b)
            .map(|b| (b, std::mem::take(&mut mem_buckets[b])))
            .collect();

        let encoded_batch: Vec<BucketEncodeResult> = pool.install(|| {
            batch_items
                .into_par_iter()
                .map(|(b, mem_entries)| {
                    finalize_bucket(
                        b,
                        mem_entries,
                        run_tmp_dir,
                        args.cutoff_min,
                        args.cutoff_max,
                        args.counter_max,
                    )
                })
                .collect::<Result<Vec<_>>>()
        })?;

        for res in encoded_batch {
            writer.write_compressed_bucket(res.bucket_id, res.n_unique, &res.payload)?;
            total_unique = total_unique.saturating_add(res.n_unique);
            total_kmers = total_kmers.saturating_add(res.n_total);
            total_below_min = total_below_min.saturating_add(res.n_below_min);
            total_above_max = total_above_max.saturating_add(res.n_above_max);
        }
        start_b = end_b;
    }

    let final_path = writer.finish(total_unique, total_kmers)?;
    let stage2_time_s = t2.elapsed().as_secs_f64();

    // Clean up only the isolated temporary subdirectory created for this run.
    drop(run_tmp_guard);

    Ok(KmerCountStatsResult {
        output_path: final_path,
        stage1_time_s,
        stage2_time_s,
        n_sequences: n_sequences.load(AtomicOrdering::Relaxed),
        tmp_size_stage1,
        n_total_kmers: total_kmers,
        n_unique_kmers: total_unique,
        n_below_cutoff_min: total_below_min,
        n_above_cutoff_max: total_above_max,
        max_disk_usage: tmp_size_stage1,
    })
}

struct BucketEncodeResult {
    bucket_id: usize,
    n_unique: u64,
    n_total: u64,
    n_below_min: u64,
    n_above_max: u64,
    payload: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SeqFormat {
    Fastq,
    Fasta,
}

fn open_sequence_reader(path: &Path) -> Result<Box<dyn BufRead>> {
    let mut probe = File::open(path)
        .with_context(|| format!("failed to open input sequence file: {}", path.display()))?;
    let mut magic = [0u8; 4];
    let n = probe.read(&mut magic)?;
    drop(probe);

    let file = File::open(path)
        .with_context(|| format!("failed to open input sequence file: {}", path.display()))?;
    if n >= 2 && magic[0] == 0x1F && magic[1] == 0x8B {
        let dec = MultiGzDecoder::new(file);
        Ok(Box::new(BufReader::with_capacity(1 << 20, dec)))
    } else if n >= 4 && magic == [0x28, 0xB5, 0x2F, 0xFD] {
        let dec = zstd::stream::read::Decoder::new(file)
            .with_context(|| format!("failed to open zstd stream: {}", path.display()))?;
        Ok(Box::new(BufReader::with_capacity(1 << 20, dec)))
    } else {
        Ok(Box::new(BufReader::with_capacity(1 << 20, file)))
    }
}

fn detect_seq_format(input_type: &str, reader: &mut dyn BufRead, path: &Path) -> Result<SeqFormat> {
    match input_type.trim().to_ascii_lowercase().as_str() {
        "fq" | "fastq" => return Ok(SeqFormat::Fastq),
        "fa" | "fasta" | "multiline-fasta" | "fm" => return Ok(SeqFormat::Fasta),
        _ => {}
    }
    let buf = reader.fill_buf()?;
    for &b in buf {
        if b.is_ascii_whitespace() {
            continue;
        }
        return match b {
            b'@' => Ok(SeqFormat::Fastq),
            b'>' => Ok(SeqFormat::Fasta),
            _ => bail!(
                "cannot infer FASTA/FASTQ format from leading byte 0x{b:02x} in {}",
                path.display()
            ),
        };
    }
    // Empty file: treat as FASTA (0 sequences).
    Ok(SeqFormat::Fasta)
}

#[inline]
fn strip_line_end(buf: &mut Vec<u8>) {
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
}

struct FastaChunkCarry {
    in_record: bool,
    at_line_start: bool,
    in_header_line: bool,
    has_emitted_for_record: bool,
    overlap_tail: Vec<u8>,
}

impl Default for FastaChunkCarry {
    fn default() -> Self {
        Self {
            in_record: false,
            at_line_start: true,
            in_header_line: false,
            has_emitted_for_record: false,
            overlap_tail: Vec::new(),
        }
    }
}

/// Read up to `max_bytes` of sequence bases into `seqs_out`.
/// Long FASTA contigs (including single-line unwrapped chromosomes) are streamed directly from
/// `BufRead::fill_buf()` and split into segments of at most `max_segment_bytes` with `k - 1` base
/// overlap so peak memory is independent of line length.
/// Returns `Ok((has_data, n_new_sequences))`.
fn read_sequence_chunk(
    reader: &mut dyn BufRead,
    fmt: SeqFormat,
    carry: &mut FastaChunkCarry,
    max_bytes: usize,
    max_segment_bytes: usize,
    overlap_len: usize,
    seqs_out: &mut Vec<Vec<u8>>,
) -> Result<(bool, u64)> {
    seqs_out.clear();
    let mut total_bytes = 0usize;
    let mut n_new_sequences = 0u64;

    match fmt {
        SeqFormat::Fastq => {
            let mut line = Vec::with_capacity(256);
            while total_bytes < max_bytes {
                line.clear();
                let n = reader.read_until(b'\n', &mut line)?;
                if n == 0 {
                    break;
                }
                strip_line_end(&mut line);
                if line.is_empty() {
                    continue;
                }
                if line[0] != b'@' {
                    bail!(
                        "malformed FASTQ record: expected '@' header, got {:?}",
                        String::from_utf8_lossy(&line[..line.len().min(32)])
                    );
                }
                let mut seq = Vec::with_capacity(256);
                let n_seq = reader.read_until(b'\n', &mut seq)?;
                if n_seq == 0 {
                    bail!("truncated FASTQ record: missing sequence line");
                }
                strip_line_end(&mut seq);
                // '+' separator line
                line.clear();
                if reader.read_until(b'\n', &mut line)? == 0 {
                    bail!("truncated FASTQ record: missing '+' line");
                }
                strip_line_end(&mut line);
                if line.first() != Some(&b'+') {
                    bail!(
                        "malformed FASTQ record: expected '+' separator line, got {:?}",
                        String::from_utf8_lossy(&line[..line.len().min(32)])
                    );
                }
                // quality line
                line.clear();
                if reader.read_until(b'\n', &mut line)? == 0 {
                    bail!("truncated FASTQ record: missing quality line");
                }
                strip_line_end(&mut line);
                if line.len() != seq.len() {
                    bail!(
                        "malformed FASTQ record: quality length ({}) does not match sequence length ({})",
                        line.len(),
                        seq.len()
                    );
                }
                total_bytes += seq.len();
                n_new_sequences += 1;
                seqs_out.push(seq);
            }
        }
        SeqFormat::Fasta => {
            let seg_limit = max_segment_bytes.max(overlap_len + 1);
            let mut current_seq = std::mem::take(&mut carry.overlap_tail);
            let mut in_record = carry.in_record;
            let mut at_line_start = carry.at_line_start;
            let mut in_header_line = carry.in_header_line;
            let mut has_emitted_for_record = carry.has_emitted_for_record;
            carry.in_record = false;
            carry.at_line_start = true;
            carry.in_header_line = false;
            carry.has_emitted_for_record = false;

            while total_bytes < max_bytes {
                let buf = reader.fill_buf()?;
                if buf.is_empty() {
                    if in_record && (!has_emitted_for_record || current_seq.len() > overlap_len) {
                        seqs_out.push(current_seq);
                    }
                    break;
                }

                if in_header_line {
                    if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                        reader.consume(pos + 1);
                        in_header_line = false;
                        at_line_start = true;
                    } else {
                        let len = buf.len();
                        reader.consume(len);
                    }
                    continue;
                }

                if at_line_start {
                    let first = buf[0];
                    if first == b'\n' || first == b'\r' {
                        reader.consume(1);
                        continue;
                    }
                    if first == b'>' {
                        if in_record && (!has_emitted_for_record || current_seq.len() > overlap_len)
                        {
                            total_bytes += current_seq.len();
                            seqs_out.push(std::mem::take(&mut current_seq));
                        } else {
                            current_seq.clear();
                        }
                        in_record = true;
                        has_emitted_for_record = false;
                        n_new_sequences += 1;
                        reader.consume(1);
                        in_header_line = true;
                        at_line_start = false;
                        if total_bytes >= max_bytes {
                            carry.in_record = true;
                            carry.at_line_start = false;
                            carry.in_header_line = true;
                            carry.has_emitted_for_record = false;
                            break;
                        }
                        continue;
                    }
                    if !in_record {
                        bail!("malformed FASTA: sequence data appeared before '>' header");
                    }
                    at_line_start = false;
                }

                // Consume sequence bytes up to the next line ending or segment limit.
                let line_end = buf
                    .iter()
                    .position(|&b| b == b'\n' || b == b'\r')
                    .unwrap_or(buf.len());
                let space = seg_limit.saturating_sub(current_seq.len());
                let take = space.min(line_end);
                current_seq.extend_from_slice(&buf[..take]);

                if take < line_end {
                    reader.consume(take);
                } else if line_end < buf.len() {
                    reader.consume(line_end + 1);
                    at_line_start = true;
                } else {
                    reader.consume(line_end);
                }

                if current_seq.len() >= seg_limit {
                    let tail_start = current_seq.len().saturating_sub(overlap_len);
                    let next_tail = current_seq[tail_start..].to_vec();
                    total_bytes += current_seq.len();
                    seqs_out.push(std::mem::replace(&mut current_seq, next_tail));
                    has_emitted_for_record = true;
                    if total_bytes >= max_bytes {
                        carry.in_record = in_record;
                        carry.at_line_start = at_line_start;
                        carry.in_header_line = in_header_line;
                        carry.has_emitted_for_record = has_emitted_for_record;
                        carry.overlap_tail = current_seq;
                        break;
                    }
                }
            }
        }
    }

    Ok((!seqs_out.is_empty() || n_new_sequences > 0, n_new_sequences))
}

#[inline]
fn extract_kmers_into_buckets(
    seq: &[u8],
    k: u32,
    canonical: bool,
    bucket_bits: u8,
    raw_buckets: &mut [Vec<u64>],
) -> usize {
    if seq.len() < k as usize {
        return 0;
    }
    let mask = if k >= 32 {
        u64::MAX
    } else {
        (1u64 << (2 * k)) - 1
    };
    let rev_shift = 2 * (k - 1);
    let mut fwd = 0u64;
    let mut rev = 0u64;
    let mut valid_len = 0u32;
    let mut emitted = 0usize;

    for &byte in seq {
        if let Some(base) = encode_base_acgt(byte) {
            let b = u64::from(base);
            fwd = ((fwd << 2) | b) & mask;
            rev = (rev >> 2) | ((3u64 - b) << rev_shift);
            valid_len += 1;
            if valid_len >= k {
                let code = if canonical { fwd.min(rev) } else { fwd };
                let bucket_id = bucket_id_from_code(code, k, bucket_bits);
                raw_buckets[bucket_id].push(code);
                emitted += 1;
            }
        } else {
            valid_len = 0;
            fwd = 0;
            rev = 0;
        }
    }
    emitted
}

fn aggregate_raw_codes(codes: &mut Vec<u64>) -> Vec<(u64, u32)> {
    if codes.is_empty() {
        return Vec::new();
    }
    codes.sort_unstable();
    let mut out = Vec::with_capacity(codes.len() / 2 + 1);
    let mut cur = codes[0];
    let mut cnt = 1u32;
    for &c in &codes[1..] {
        if c == cur {
            cnt = cnt.saturating_add(1);
        } else {
            out.push((cur, cnt));
            cur = c;
            cnt = 1;
        }
    }
    out.push((cur, cnt));
    codes.clear();
    out
}

fn spill_bucket_entries(
    tmp_dir: &Path,
    bucket_id: usize,
    entries: &[(u64, u32)],
    run_counters: &[AtomicUsize],
    spilled_bytes: &AtomicU64,
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let bucket_dir = tmp_dir.join(format!("bucket_{bucket_id:04}"));
    fs::create_dir_all(&bucket_dir)
        .with_context(|| format!("failed to create bucket dir: {}", bucket_dir.display()))?;
    let run_id = run_counters[bucket_id].fetch_add(1, AtomicOrdering::SeqCst);
    let run_path = bucket_dir.join(format!("run_{run_id:06}.bin"));
    let byte_len = entries
        .len()
        .checked_mul(RUN_REC_BYTES)
        .ok_or_else(|| anyhow::anyhow!("count run byte length overflow"))?;
    let mut raw = Vec::with_capacity(byte_len);
    for &(kmer, count) in entries {
        raw.extend_from_slice(&kmer.to_le_bytes());
        raw.extend_from_slice(&count.to_le_bytes());
    }
    let mut file = File::create(&run_path)
        .with_context(|| format!("failed to create count run file: {}", run_path.display()))?;
    file.write_all(&raw)
        .with_context(|| format!("failed to write count run file: {}", run_path.display()))?;
    file.flush()
        .with_context(|| format!("failed to flush count run file: {}", run_path.display()))?;
    spilled_bytes.fetch_add(raw.len() as u64, AtomicOrdering::Relaxed);
    Ok(())
}

fn spill_raw_buckets(
    raw_buckets: &mut [Vec<u64>],
    tmp_dir: &Path,
    run_counters: &[AtomicUsize],
    spilled_bytes: &AtomicU64,
    max_bucket_cap: usize,
) -> Result<()> {
    for (b, codes) in raw_buckets.iter_mut().enumerate() {
        if !codes.is_empty() {
            let agg = aggregate_raw_codes(codes);
            spill_bucket_entries(tmp_dir, b, &agg, run_counters, spilled_bytes)?;
            if codes.capacity() > max_bucket_cap {
                codes.shrink_to(max_bucket_cap);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn count_file_into_buckets(
    path: &Path,
    input_type: &str,
    k: u32,
    canonical: bool,
    bucket_bits: u8,
    flush_raw_codes_limit: usize,
    tmp_dir: &Path,
    run_counters: &[AtomicUsize],
    spilled_bytes: &AtomicU64,
    n_sequences: &AtomicU64,
) -> Result<Option<Vec<Vec<(u64, u32)>>>> {
    let n_buckets = 1usize << bucket_bits;
    let mut reader = open_sequence_reader(path)?;
    let fmt = detect_seq_format(input_type, reader.as_mut(), path)?;
    let mut carry = FastaChunkCarry::default();
    let mut seqs = Vec::new();
    let mut raw_buckets: Vec<Vec<u64>> = (0..n_buckets).map(|_| Vec::new()).collect();
    let mut buffered = 0usize;
    let mut did_spill = false;
    let chunk_bytes = (flush_raw_codes_limit.min(4 << 20)).max(512 << 10);
    let overlap_len = (k as usize).saturating_sub(1);
    let max_bucket_cap = (flush_raw_codes_limit / n_buckets.max(1) * 2).max(256);
    let mask = if k >= 32 {
        u64::MAX
    } else {
        (1u64 << (2 * k)) - 1
    };
    let rev_shift = 2 * (k - 1);

    loop {
        let (has_data, n_new_seqs) = read_sequence_chunk(
            reader.as_mut(),
            fmt,
            &mut carry,
            chunk_bytes,
            chunk_bytes,
            overlap_len,
            &mut seqs,
        )?;
        if !has_data {
            break;
        }
        n_sequences.fetch_add(n_new_seqs, AtomicOrdering::Relaxed);
        for seq in &seqs {
            if seq.len() < k as usize {
                continue;
            }
            let mut fwd = 0u64;
            let mut rev = 0u64;
            let mut valid_len = 0u32;
            for &byte in seq {
                if let Some(base) = encode_base_acgt(byte) {
                    let b = u64::from(base);
                    fwd = ((fwd << 2) | b) & mask;
                    rev = (rev >> 2) | ((3u64 - b) << rev_shift);
                    valid_len += 1;
                    if valid_len >= k {
                        let code = if canonical { fwd.min(rev) } else { fwd };
                        let bucket_id = bucket_id_from_code(code, k, bucket_bits);
                        raw_buckets[bucket_id].push(code);
                        buffered += 1;
                        if buffered >= flush_raw_codes_limit {
                            spill_raw_buckets(
                                &mut raw_buckets,
                                tmp_dir,
                                run_counters,
                                spilled_bytes,
                                max_bucket_cap,
                            )?;
                            buffered = 0;
                            did_spill = true;
                        }
                    }
                } else {
                    valid_len = 0;
                    fwd = 0;
                    rev = 0;
                }
            }
        }
    }

    if did_spill {
        spill_raw_buckets(
            &mut raw_buckets,
            tmp_dir,
            run_counters,
            spilled_bytes,
            max_bucket_cap,
        )?;
        Ok(None)
    } else {
        Ok(Some(
            raw_buckets
                .iter_mut()
                .map(aggregate_raw_codes)
                .collect::<Vec<_>>(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn count_single_file_parallel(
    path: &Path,
    input_type: &str,
    k: u32,
    canonical: bool,
    bucket_bits: u8,
    chunk_bytes: usize,
    mem_entries_limit: usize,
    tmp_dir: &Path,
    run_counters: &[AtomicUsize],
    spilled_bytes: &AtomicU64,
    n_sequences: &AtomicU64,
    pool: &rayon::ThreadPool,
) -> Result<Vec<Vec<(u64, u32)>>> {
    let n_buckets = 1usize << bucket_bits;
    let mut reader = open_sequence_reader(path)?;
    let fmt = detect_seq_format(input_type, reader.as_mut(), path)?;
    let mut carry = FastaChunkCarry::default();
    let mut seqs = Vec::new();
    let mut mem_buckets: Vec<Vec<(u64, u32)>> = (0..n_buckets).map(|_| Vec::new()).collect();
    let mut total_mem_entries = 0usize;
    let mem_entries_limit = mem_entries_limit.max(500_000);
    let overlap_len = (k as usize).saturating_sub(1);
    let n_threads = pool.current_num_threads().max(1);
    let max_segment_bytes = (chunk_bytes / n_threads).clamp(512 << 10, 4 << 20);
    let mut did_spill = false;

    loop {
        let (has_data, n_new_seqs) = read_sequence_chunk(
            reader.as_mut(),
            fmt,
            &mut carry,
            chunk_bytes,
            max_segment_bytes,
            overlap_len,
            &mut seqs,
        )?;
        if !has_data {
            break;
        }
        n_sequences.fetch_add(n_new_seqs, AtomicOrdering::Relaxed);
        if seqs.is_empty() {
            continue;
        }
        let chunk_slices: Vec<&[u8]> = seqs.iter().map(Vec::as_slice).collect();
        let n_parts = n_threads.min(chunk_slices.len().max(1));
        let part_size = chunk_slices.len().div_ceil(n_parts);

        let partial: Vec<Vec<Vec<(u64, u32)>>> = pool.install(|| {
            chunk_slices
                .par_chunks(part_size)
                .map(|sub| {
                    let mut local_raw: Vec<Vec<u64>> = (0..n_buckets).map(|_| Vec::new()).collect();
                    for seq in sub {
                        let _ = extract_kmers_into_buckets(
                            seq,
                            k,
                            canonical,
                            bucket_bits,
                            &mut local_raw,
                        );
                    }
                    local_raw
                        .iter_mut()
                        .map(aggregate_raw_codes)
                        .collect::<Vec<_>>()
                })
                .collect()
        });

        for worker_buckets in partial {
            for (b, mut entries) in worker_buckets.into_iter().enumerate() {
                if !entries.is_empty() {
                    total_mem_entries += entries.len();
                    if mem_buckets[b].is_empty() {
                        mem_buckets[b] = entries;
                    } else {
                        mem_buckets[b].append(&mut entries);
                    }
                }
            }
        }

        if total_mem_entries >= mem_entries_limit {
            pool.install(|| {
                mem_buckets
                    .par_iter_mut()
                    .enumerate()
                    .try_for_each(|(b, entries)| -> Result<()> {
                        if entries.is_empty() {
                            return Ok(());
                        }
                        let merged = collapse_sorted_pairs(entries);
                        entries.shrink_to_fit();
                        spill_bucket_entries(tmp_dir, b, &merged, run_counters, spilled_bytes)
                    })
            })?;
            total_mem_entries = 0;
            did_spill = true;
        }
    }

    if did_spill {
        pool.install(|| {
            mem_buckets
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(b, entries)| -> Result<()> {
                    if entries.is_empty() {
                        return Ok(());
                    }
                    let merged = collapse_sorted_pairs(entries);
                    spill_bucket_entries(tmp_dir, b, &merged, run_counters, spilled_bytes)
                })
        })?;
        Ok(vec![Vec::new(); n_buckets])
    } else {
        Ok(mem_buckets)
    }
}

fn collapse_sorted_pairs(entries: &mut Vec<(u64, u32)>) -> Vec<(u64, u32)> {
    if entries.is_empty() {
        return Vec::new();
    }
    entries.sort_unstable_by_key(|&(k, _)| k);
    let mut out = Vec::with_capacity(entries.len());
    let mut cur_k = entries[0].0;
    let mut cur_c = entries[0].1;
    for &(k, c) in &entries[1..] {
        if k == cur_k {
            cur_c = cur_c.saturating_add(c);
        } else {
            out.push((cur_k, cur_c));
            cur_k = k;
            cur_c = c;
        }
    }
    out.push((cur_k, cur_c));
    entries.clear();
    out
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RunHeapItem {
    kmer: u64,
    count: u32,
    run_idx: usize,
}

impl Ord for RunHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .kmer
            .cmp(&self.kmer)
            .then_with(|| other.run_idx.cmp(&self.run_idx))
    }
}

impl PartialOrd for RunHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn read_count_rec_opt(reader: &mut BufReader<File>, path: &Path) -> Result<Option<(u64, u32)>> {
    let mut buf = [0u8; RUN_REC_BYTES];
    let mut read = 0usize;
    while read < RUN_REC_BYTES {
        match reader.read(&mut buf[read..]) {
            Ok(0) => {
                if read == 0 {
                    return Ok(None);
                }
                bail!(
                    "truncated count run record ({read} bytes) in {}",
                    path.display()
                );
            }
            Ok(n) => read += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read count run file: {}", path.display()))
            }
        }
    }
    let kmer = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    let count = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    Ok(Some((kmer, count)))
}

fn list_count_runs(bucket_dir: &Path) -> Result<Vec<PathBuf>> {
    if !bucket_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut paths = Vec::new();
    for entry in fs::read_dir(bucket_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let run_id = name
            .to_str()
            .and_then(|name| name.strip_prefix("run_"))
            .and_then(|name| name.strip_suffix(".bin"));
        if run_id.is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()))
            && entry.file_type()?.is_file()
        {
            paths.push(entry.path());
        }
    }
    paths.sort();
    Ok(paths)
}

fn finalize_bucket(
    bucket_id: usize,
    mut mem_entries: Vec<(u64, u32)>,
    tmp_dir: &Path,
    cutoff_min: u64,
    cutoff_max: u64,
    counter_max: u64,
) -> Result<BucketEncodeResult> {
    let bucket_dir = tmp_dir.join(format!("bucket_{bucket_id:04}"));
    let run_paths = list_count_runs(&bucket_dir)?;

    let mut kmers_out = Vec::<u64>::new();
    let mut counts_out = Vec::<u16>::new();
    let mut n_total = 0u64;
    let mut n_below_min = 0u64;
    let mut n_above_max = 0u64;
    let max_store = counter_max.min(u16::MAX as u64);

    if run_paths.is_empty() {
        if !mem_entries.is_empty() {
            let collapsed = collapse_sorted_pairs(&mut mem_entries);
            kmers_out.reserve(collapsed.len());
            counts_out.reserve(collapsed.len());
            for (kmer, cnt_u32) in collapsed {
                let cnt = u64::from(cnt_u32);
                n_total = n_total.saturating_add(cnt);
                if cnt < cutoff_min {
                    n_below_min += 1;
                } else if cnt > cutoff_max {
                    n_above_max += 1;
                } else {
                    kmers_out.push(kmer);
                    counts_out.push(cnt.min(max_store) as u16);
                }
            }
        }
    } else {
        let mut readers: Vec<BufReader<File>> = Vec::with_capacity(run_paths.len());
        let mut heap = BinaryHeap::<RunHeapItem>::new();
        for (idx, path) in run_paths.iter().enumerate() {
            let file = File::open(path)
                .with_context(|| format!("failed to open count run file: {}", path.display()))?;
            let file_len = file.metadata()?.len();
            if file_len % (RUN_REC_BYTES as u64) != 0 {
                bail!(
                    "corrupted count run file {} has length {} bytes (not a multiple of {})",
                    path.display(),
                    file_len,
                    RUN_REC_BYTES
                );
            }
            let mut r = BufReader::with_capacity(48 * 1024, file);
            if let Some((kmer, count)) = read_count_rec_opt(&mut r, path)? {
                heap.push(RunHeapItem {
                    kmer,
                    count,
                    run_idx: idx,
                });
            }
            readers.push(r);
        }
        // Any remaining in-memory entries (normally empty when spilled) are also merged.
        let mem_sorted = collapse_sorted_pairs(&mut mem_entries);
        let mut mem_iter = mem_sorted.into_iter().peekable();

        loop {
            let next_kmer = match (heap.peek(), mem_iter.peek()) {
                (Some(h), Some(&(mk, _))) => Some(h.kmer.min(mk)),
                (Some(h), None) => Some(h.kmer),
                (None, Some(&(mk, _))) => Some(mk),
                (None, None) => None,
            };
            let Some(cur_k) = next_kmer else {
                break;
            };
            let mut sum_cnt = 0u64;
            while let Some(h) = heap.peek().copied() {
                if h.kmer != cur_k {
                    break;
                }
                let item = heap.pop().unwrap();
                sum_cnt = sum_cnt.saturating_add(u64::from(item.count));
                if let Some((nk, nc)) =
                    read_count_rec_opt(&mut readers[item.run_idx], &run_paths[item.run_idx])?
                {
                    heap.push(RunHeapItem {
                        kmer: nk,
                        count: nc,
                        run_idx: item.run_idx,
                    });
                }
            }
            while let Some(&(mk, mc)) = mem_iter.peek() {
                if mk != cur_k {
                    break;
                }
                sum_cnt = sum_cnt.saturating_add(u64::from(mc));
                mem_iter.next();
            }

            n_total = n_total.saturating_add(sum_cnt);
            if sum_cnt < cutoff_min {
                n_below_min += 1;
            } else if sum_cnt > cutoff_max {
                n_above_max += 1;
            } else {
                kmers_out.push(cur_k);
                counts_out.push(sum_cnt.min(max_store) as u16);
            }
        }
    }

    let n_unique = kmers_out.len() as u64;
    let payload = encode_jxk_bucket_u16(&kmers_out, &counts_out)?;
    Ok(BucketEncodeResult {
        bucket_id,
        n_unique,
        n_total,
        n_below_min,
        n_above_max,
        payload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kmer::encode::{canonical_code, encode_kmer_u64};
    use crate::kmer::jxk::JxkFile;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::collections::BTreeMap;

    #[test]
    fn pure_rust_count_matches_naive_on_fastq_gz_and_multiline_fasta() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_count_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let fq_path = dir.join("reads.fq.gz");
        let fq_content = "@r1\nACGTACGTNNACGT\n+\nIIIIIIIIIIIIII\n@r2\nACGTACGT\n+\nIIIIIIII\n";
        {
            let mut enc = GzEncoder::new(File::create(&fq_path).unwrap(), Compression::default());
            enc.write_all(fq_content.as_bytes()).unwrap();
            enc.finish().unwrap();
        }

        let out_prefix = dir.join("sample1");
        let tmp_dir = dir.join("tmp1");
        fs::create_dir_all(tmp_dir.join("bucket_0000")).unwrap();
        let sentinel = tmp_dir.join("keep_me.txt");
        fs::write(&sentinel, b"do not delete").unwrap();
        let stale_run = tmp_dir.join("bucket_0000").join("run_000000.bin");
        fs::write(&stale_run, [0u8; RUN_REC_BYTES]).unwrap();

        let stats = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![fq_path.to_string_lossy().into_owned()],
            output_prefix: out_prefix.to_string_lossy().into_owned(),
            tmp_dir: tmp_dir.to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 2,
            max_ram_gb: 2,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
        })
        .unwrap();

        assert_eq!(stats.n_sequences, 2);
        let mut expected = BTreeMap::<u64, u32>::new();
        for seq in ["ACGTACGT", "ACGT", "ACGTACGT"] {
            if seq.len() >= 5 {
                for w in seq.as_bytes().windows(5) {
                    let c = canonical_code(
                        encode_kmer_u64(std::str::from_utf8(w).unwrap()).unwrap(),
                        5,
                    );
                    *expected.entry(c).or_insert(0) += 1;
                }
            }
        }

        let reader = JxkFile::open(&stats.output_path).unwrap();
        assert_eq!(reader.header.n_unique_kmers, expected.len() as u64);
        let mut observed = BTreeMap::<u64, u32>::new();
        let mut kmers = Vec::new();
        let mut counts = Vec::new();
        for b in 0..reader.header.n_buckets() {
            reader.read_bucket(b, &mut kmers, &mut counts).unwrap();
            for (&k, &c) in kmers.iter().zip(counts.iter()) {
                observed.insert(k, c);
            }
        }
        assert_eq!(observed, expected);
        assert!(
            sentinel.is_file(),
            "caller file in tmp_dir must be preserved"
        );
        assert!(
            stale_run.is_file(),
            "stale run outside isolated subdir must not be deleted or read"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn forced_spill_and_merge_across_buffer_boundaries_succeeds() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_spill_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        // Each run exceeds the 48 KiB read buffer.
        let entries_per_run = 5_000u64;
        let run_counters = [AtomicUsize::new(0)];
        let spilled_bytes = AtomicU64::new(0);
        let r0: Vec<(u64, u32)> = (0..entries_per_run).map(|i| (i * 2, 1)).collect();
        let r1: Vec<(u64, u32)> = (0..entries_per_run).map(|i| (i * 2 + 1, 2)).collect();
        let r2: Vec<(u64, u32)> = (0..entries_per_run).map(|i| (i * 2, 3)).collect();
        spill_bucket_entries(&dir, 0, &r0, &run_counters, &spilled_bytes).unwrap();
        spill_bucket_entries(&dir, 0, &r1, &run_counters, &spilled_bytes).unwrap();
        spill_bucket_entries(&dir, 0, &r2, &run_counters, &spilled_bytes).unwrap();
        fs::write(dir.join("bucket_0000/._run_999999.bin"), [0u8; 4096]).unwrap();

        let res = finalize_bucket(0, Vec::new(), &dir, 1, 1_000_000, 65_535).unwrap();
        assert_eq!(res.n_unique, 2 * entries_per_run);
        assert_eq!(res.n_total, 6 * entries_per_run);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn malformed_fastq_is_rejected() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_badfq_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let bad_plus = dir.join("bad_plus.fq");
        fs::write(&bad_plus, "@r1\nACGTACGT\nNOT_PLUS\nIIIIIIII\n").unwrap();
        let err1 = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![bad_plus.to_string_lossy().into_owned()],
            output_prefix: dir.join("out1").to_string_lossy().into_owned(),
            tmp_dir: dir.to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 1,
            max_ram_gb: 1,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
        });
        assert!(err1.is_err(), "FASTQ without '+' line must fail");

        let bad_qual = dir.join("bad_qual.fq");
        fs::write(&bad_qual, "@r1\nACGTACGT\n+\nIII\n").unwrap();
        let err2 = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![bad_qual.to_string_lossy().into_owned()],
            output_prefix: dir.join("out2").to_string_lossy().into_owned(),
            tmp_dir: dir.to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 1,
            max_ram_gb: 1,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
        });
        assert!(
            err2.is_err(),
            "FASTQ with mismatched quality length must fail"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fasta_overlap_split_preserves_exact_kmers_and_seq_count() {
        let fasta = b">chr1\nACGTACGTNN\nTTGGCCAACC\nGATTACA\n>chr2\nACGTACGT\n";
        let mut cursor = std::io::Cursor::new(&fasta[..]);
        let mut carry = FastaChunkCarry::default();
        let mut seqs = Vec::new();
        let mut total_seqs = 0u64;
        let mut raw_buckets: Vec<Vec<u64>> = (0..16).map(|_| Vec::new()).collect();
        let k = 5u32;
        let overlap = (k - 1) as usize;
        loop {
            let (has_data, n_new) = read_sequence_chunk(
                &mut cursor,
                SeqFormat::Fasta,
                &mut carry,
                10,
                8,
                overlap,
                &mut seqs,
            )
            .unwrap();
            if !has_data {
                break;
            }
            total_seqs += n_new;
            for seg in &seqs {
                let _ = extract_kmers_into_buckets(seg, k, true, 4, &mut raw_buckets);
            }
        }
        assert_eq!(total_seqs, 2);

        let mut observed = BTreeMap::<u64, u32>::new();
        for bucket in &mut raw_buckets {
            for (code, cnt) in aggregate_raw_codes(bucket) {
                *observed.entry(code).or_insert(0) += cnt;
            }
        }

        let mut expected = BTreeMap::<u64, u32>::new();
        for seq in ["ACGTACGT", "TTGGCCAACCGATTACA", "ACGTACGT"] {
            for w in seq.as_bytes().windows(5) {
                let c =
                    canonical_code(encode_kmer_u64(std::str::from_utf8(w).unwrap()).unwrap(), 5);
                *expected.entry(c).or_insert(0) += 1;
            }
        }
        assert_eq!(observed, expected);
    }

    #[test]
    fn single_line_unwrapped_fasta_streams_with_bounded_segments() {
        let single_line = b">chr1\nACGTACGTNNTTGGCCAACCGATTACA\n";
        for k in [1u32, 5u32, 31u32] {
            let mut cursor = std::io::Cursor::new(&single_line[..]);
            let mut carry = FastaChunkCarry::default();
            let mut seqs = Vec::new();
            let mut total_seqs = 0u64;
            let mut raw_buckets: Vec<Vec<u64>> = (0..16).map(|_| Vec::new()).collect();
            let overlap = (k - 1) as usize;
            loop {
                let (has_data, n_new) = read_sequence_chunk(
                    &mut cursor,
                    SeqFormat::Fasta,
                    &mut carry,
                    10,
                    8,
                    overlap,
                    &mut seqs,
                )
                .unwrap();
                if !has_data {
                    break;
                }
                total_seqs += n_new;
                for seg in &seqs {
                    assert!(seg.len() <= (8usize).max(overlap + 1));
                    let _ = extract_kmers_into_buckets(seg, k, true, 4, &mut raw_buckets);
                }
            }
            assert_eq!(total_seqs, 1);

            let mut observed = BTreeMap::<u64, u32>::new();
            for bucket in &mut raw_buckets {
                for (code, cnt) in aggregate_raw_codes(bucket) {
                    *observed.entry(code).or_insert(0) += cnt;
                }
            }

            let mut expected = BTreeMap::<u64, u32>::new();
            for seq in ["ACGTACGT", "TTGGCCAACCGATTACA"] {
                if seq.len() >= k as usize {
                    for w in seq.as_bytes().windows(k as usize) {
                        let c = canonical_code(
                            encode_kmer_u64(std::str::from_utf8(w).unwrap()).unwrap(),
                            k,
                        );
                        *expected.entry(c).or_insert(0) += 1;
                    }
                }
            }
            assert_eq!(observed, expected, "mismatch for k={k}");
        }
    }
}
