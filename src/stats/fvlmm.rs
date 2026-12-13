// Fixed-lambda mixed-model scan code:
// FvLMM keeps one null-model lambda for the whole GWAS and evaluates
// beta_hat = (g' P_lambda y) / (g' P_lambda g),
// se(beta_hat) = sqrt((y' P_lambda y / df) / (g' P_lambda g))
// on the rotated / cached scale.
//
// This file also hosts FaST-LMM fixed-lambda routes and the packed decode / rotate helpers
// shared across the fixed-lambda scan implementations.

use matrixmultiply::sgemm;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::Bound;
use pyo3::BoundObject;
use rayon::prelude::*;
use std::borrow::Cow;
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::thread;
use std::time::Instant;

use crate::assoc2tsv::{
    append_assoc_block_from_arrays, resolve_assoc_tsv_metadata, send_text_buf, AssocArraysBlock,
    AssocMissBlock, AssocResultCols, AssocResultLayout,
};
use crate::bed2bit_gpu::{
    build_centered_additive_luts_f32, centered_additive_lut_from_counts_f32, Bed2BitGpuContext,
    Bed2BitRhsMatrix,
};
use crate::bedmath::SubsetDecodePlan;
use crate::blas::{
    cblas_sgemm_dispatch, rust_sgemm_backend_tag, BlasThreadGuard, CblasInt, CBLAS_NO_TRANS,
    CBLAS_ROW_MAJOR,
};
use crate::brent::brent_minimize;
use crate::decode::{
    decode_centered_block_packed_model_f32, AdditiveDecodePlan, PackedGeneticModel,
};
use crate::gfcore;
use crate::gfcore::{BimChunkReader, BimRangeSelection};
use crate::gfreader::{evaluate_packed_bed_row_qc, evaluate_packed_snp_qc, is_simple_snp_allele};
use crate::gload::{PackedBedSourceReader, WindowedBedMatrix};
use crate::linalg::{
    chi2_sf_df1, cholesky_gram_inplace, cholesky_solve_into, student_t_p_two_sided,
};
use crate::lmm_common::{
    assoc_rotate_prefers_rayon_rowmajor_f32_kernel, dot_loop, elapsed_nanos_to_secs,
    env_positive_usize, fill_packed_missing_block, fvlmm_rotate_kernel_prefers_tiled,
    missing_count_from_rate, missing_rate_from_count, record_elapsed_nanos, resolve_snp_name,
    rotate_snp_block_with_ut_blas_fvlmm as rotate_snp_block_with_ut_blas, stage_assoc_threads_or,
    stage_proj_threads_or, AssocScratch, SnpCounts, StreamingChunk,
};
use crate::reml::{
    gwas_max_output_rows_env, reml_loglike_opt_snp_with_workspace, run_rotated_assoc_block_f32,
    RemlWorkspace,
};
use crate::stats_common::{
    env_truthy, get_cached_pool, parse_index_vec_i64, parse_index_vec_i64_result, AsyncTsvWriter,
};

#[inline]
fn row_major_mat_mul_prefers_snp_parallel_rhs(
    rows: usize,
    cols: usize,
    n_rhs: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> bool {
    if rows == 0 || cols == 0 || n_rhs == 0 || n_rhs > 64 {
        return false;
    }
    let Some(tp) = pool else {
        return false;
    };
    tp.current_num_threads() > 1 && rows.saturating_mul(cols).saturating_mul(n_rhs) >= 262_144usize
}

#[inline]
fn row_major_mat_mul_f32_blas(
    a: &[f32],
    rows: usize,
    cols: usize,
    rhs: &[f32],
    n_rhs: usize,
    out: &mut [f32],
    threads: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    if rows == 0 || cols == 0 || n_rhs == 0 {
        return;
    }
    debug_assert!(a.len() >= rows.saturating_mul(cols));
    debug_assert!(rhs.len() >= cols.saturating_mul(n_rhs));
    debug_assert!(out.len() >= rows.saturating_mul(n_rhs));

    if row_major_mat_mul_prefers_snp_parallel_rhs(rows, cols, n_rhs, pool) {
        row_major_mat_mul_f32_rhs_small(a, rows, cols, rhs, n_rhs, out, pool);
        return;
    }

    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    unsafe {
        let _blas_guard = BlasThreadGuard::enter(threads.max(1));
        cblas_sgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            rows as CblasInt,
            n_rhs as CblasInt,
            cols as CblasInt,
            1.0_f32,
            a.as_ptr(),
            cols as CblasInt,
            rhs.as_ptr(),
            n_rhs as CblasInt,
            0.0_f32,
            out.as_mut_ptr(),
            n_rhs as CblasInt,
        );
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        matmul_rowmajor_f32(a, rows, cols, rhs, n_rhs, out);
    }
}

#[inline]
fn row_major_mat_mul_f32_rhs_small(
    a: &[f32],
    rows: usize,
    cols: usize,
    rhs: &[f32],
    n_rhs: usize,
    out: &mut [f32],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    if rows == 0 || cols == 0 || n_rhs == 0 {
        return;
    }
    debug_assert!(a.len() >= rows.saturating_mul(cols));
    debug_assert!(rhs.len() >= cols.saturating_mul(n_rhs));
    debug_assert!(out.len() >= rows.saturating_mul(n_rhs));

    let run_row = |row_idx: usize, out_row: &mut [f32]| {
        let a_row = &a[row_idx * cols..(row_idx + 1) * cols];
        if n_rhs == 1 {
            let mut acc = 0.0_f32;
            for k in 0..cols {
                acc += a_row[k] * rhs[k];
            }
            out_row[0] = acc;
            return;
        }
        for rhs_col in 0..n_rhs {
            let mut acc = 0.0_f32;
            for k in 0..cols {
                acc += a_row[k] * rhs[k * n_rhs + rhs_col];
            }
            out_row[rhs_col] = acc;
        }
    };

    let use_parallel = pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && rows.saturating_mul(cols).saturating_mul(n_rhs) >= 262_144usize;
    if use_parallel {
        let mut run = || {
            out.par_chunks_mut(n_rhs)
                .enumerate()
                .for_each(|(row_idx, out_row)| run_row(row_idx, out_row));
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
        return;
    }

    for (row_idx, out_row) in out.chunks_mut(n_rhs).enumerate() {
        run_row(row_idx, out_row);
    }
}

#[inline]
#[allow(dead_code)]
fn matmul_rowmajor_f32(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, out: &mut [f32]) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    debug_assert!(a.len() >= m.saturating_mul(k));
    debug_assert!(b.len() >= k.saturating_mul(n));
    debug_assert!(out.len() >= m.saturating_mul(n));
    // C(m, n) = A(m, k) * B(k, n), all row-major contiguous.
    unsafe {
        sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            n as isize,
            1,
            0.0,
            out.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

#[inline]
fn use_rotate_finalize_pipeline(default_on: bool) -> bool {
    match std::env::var("JX_GWAS_ROT_PIPELINE") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "force" => true,
            "0" | "false" | "no" | "off" => false,
            _ => default_on,
        },
        Err(_) => default_on,
    }
}

#[inline]
fn use_packed_three_stage_pipeline(default_on: bool) -> usize {
    let default = if default_on { 2 } else { 0 };
    match std::env::var("JX_GWAS_PACKED_PIPELINE") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "2" | "double" => 2,
            "1" | "true" | "yes" | "on" | "force" => default,
            "0" | "false" | "no" | "off" => 0,
            _ => default,
        },
        Err(_) => default,
    }
}

#[inline]
fn elapsed_nanos_since(t0: Instant) -> u64 {
    t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

#[inline]
fn rotate_finalize_pipeline_default_for_backend(
    backend_tag: &str,
    prefers_rayon_rotate: bool,
    block_rows: usize,
    total_rows: usize,
    proj_threads: usize,
    assoc_threads: usize,
) -> bool {
    if backend_tag == "openblas" {
        return false;
    }
    !prefers_rayon_rotate && block_rows < total_rows && assoc_threads > 1 && proj_threads > 1
}

#[inline]
fn fvlmm_bed_other_nanos(total_nanos: u64, accounted_nanos: u64) -> u64 {
    total_nanos.saturating_sub(accounted_nanos)
}

#[inline]
fn fvlmm_bed_stage_timing_enabled() -> bool {
    crate::stats_common::gwas_stage_timing_enabled(&["JX_FVLMM_BED_STAGE_TIMING"])
}

#[inline]
fn choose_fvlmm_bed_pread(value: Option<&str>) -> bool {
    match value.map(|raw| raw.trim().to_ascii_lowercase()) {
        None => true,
        Some(raw) => !matches!(raw.as_str(), "0" | "false" | "no" | "off"),
    }
}

#[inline]
fn fvlmm_bed_pread_enabled() -> bool {
    choose_fvlmm_bed_pread(std::env::var("JX_FVLMM_BED_PREAD").ok().as_deref())
}

#[inline]
fn fvlmm_prepared_scan_chunk_end(
    source_rows: &[usize],
    chunk_start: usize,
    nominal_chunk_end: usize,
    max_source_span: usize,
) -> usize {
    if chunk_start >= nominal_chunk_end || chunk_start >= source_rows.len() {
        return nominal_chunk_end.min(source_rows.len());
    }
    let first_row = source_rows[chunk_start];
    let max_span = max_source_span.max(1);
    let mut chunk_end = chunk_start;
    while chunk_end < nominal_chunk_end.min(source_rows.len())
        && source_rows[chunk_end].saturating_sub(first_row) < max_span
    {
        chunk_end += 1;
    }
    chunk_end.max(chunk_start + 1)
}

fn fvlmm_read_packed_source_block<'a>(
    reader: &mut PackedBedSourceReader,
    source_start: usize,
    source_end: usize,
    packed: &'a mut [u8],
) -> Result<&'a [u8], String> {
    let rows = source_end
        .checked_sub(source_start)
        .ok_or_else(|| "BED source range end precedes start".to_string())?;
    let byte_len = rows
        .checked_mul(reader.bytes_per_snp())
        .ok_or_else(|| "BED source range byte length overflow".to_string())?;
    if packed.len() < byte_len {
        return Err(format!(
            "packed BED buffer is too small: got {}, need {byte_len}",
            packed.len()
        ));
    }
    let got = reader.read_source_block(source_start, rows, &mut packed[..byte_len])?;
    if got != rows {
        return Err(format!(
            "BED source block length mismatch: got {got}, expected {rows}"
        ));
    }
    Ok(&packed[..byte_len])
}

#[allow(clippy::too_many_arguments)]
fn emit_fvlmm_bed_stage_timing(
    total_nanos: u64,
    decode_nanos: u64,
    projection_nanos: u64,
    association_nanos: u64,
    tsv_nanos: u64,
    rows_scanned: usize,
    rows_written: usize,
    n: usize,
    p: usize,
    block_rows: usize,
    bed_source: &str,
    bed2bit_gpu: &str,
    threads: usize,
    proj_threads: usize,
    assoc_threads: usize,
    pipeline: bool,
) {
    let accounted_nanos = decode_nanos
        .saturating_add(projection_nanos)
        .saturating_add(association_nanos)
        .saturating_add(tsv_nanos);
    let other_nanos = fvlmm_bed_other_nanos(total_nanos, accounted_nanos);
    let pct = |nanos: u64| -> f64 {
        if total_nanos == 0 {
            0.0
        } else {
            (nanos as f64) * 100.0 / (total_nanos as f64)
        }
    };
    let active_over_wall = if total_nanos == 0 {
        0.0
    } else {
        (accounted_nanos as f64) / (total_nanos as f64)
    };
    eprintln!(
        "FvLMM BED timing: decode={:.3}s ({:.1}%), projection={:.3}s ({:.1}%), association={:.3}s ({:.1}%), tsv={:.3}s ({:.1}%), other={:.3}s ({:.1}%), total={:.3}s, active_over_wall={:.2}x, rows_scanned={}, rows_written={}, n={}, p={}, block_rows={}, bed_source={}, backend={}, bed2bit_gpu={}, threads={}, proj_threads={}, assoc_threads={}, pipeline={}",
        (decode_nanos as f64) * 1e-9,
        pct(decode_nanos),
        (projection_nanos as f64) * 1e-9,
        pct(projection_nanos),
        (association_nanos as f64) * 1e-9,
        pct(association_nanos),
        (tsv_nanos as f64) * 1e-9,
        pct(tsv_nanos),
        (other_nanos as f64) * 1e-9,
        pct(other_nanos),
        (total_nanos as f64) * 1e-9,
        active_over_wall,
        rows_scanned,
        rows_written,
        n,
        p,
        block_rows,
        bed_source,
        rust_sgemm_backend_tag(),
        bed2bit_gpu,
        threads,
        proj_threads,
        assoc_threads,
        pipeline,
    );
}

const FVLMM_TSV_QUEUE_DEPTH_DEFAULT: usize = 8;
const FVLMM_TSV_WRITE_QUEUE_DEPTH_DEFAULT: usize = 32;
const FVLMM_TSV_FORMAT_THREADS_DEFAULT: usize = 2;
const FVLMM_TSV_BUF_MB_DEFAULT: usize = 8;

fn env_usize_clamped(key: &str, default: usize, min_v: usize, max_v: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|v| v.clamp(min_v, max_v))
        .unwrap_or(default)
}

struct FvLmmOutputBlock {
    chrom: Vec<String>,
    pos: Vec<i64>,
    snp: Vec<String>,
    a0: Vec<String>,
    a1: Vec<String>,
    maf: Vec<f32>,
    missing: Vec<usize>,
    results: Vec<f64>,
    rows: usize,
}

impl FvLmmOutputBlock {
    fn new(capacity: usize, out_cols: usize) -> Self {
        Self {
            chrom: Vec::with_capacity(capacity),
            pos: Vec::with_capacity(capacity),
            snp: Vec::with_capacity(capacity),
            a0: Vec::with_capacity(capacity),
            a1: Vec::with_capacity(capacity),
            maf: Vec::with_capacity(capacity),
            missing: vec![0; capacity],
            results: vec![0.0; capacity.saturating_mul(out_cols)],
            rows: 0,
        }
    }

    fn clear(&mut self) {
        self.chrom.clear();
        self.pos.clear();
        self.snp.clear();
        self.a0.clear();
        self.a1.clear();
        self.maf.clear();
        self.rows = 0;
    }
}

#[derive(Default)]
struct FvLmmTsvTiming {
    queue_wait_nanos: AtomicU64,
    format_nanos: AtomicU64,
    write_nanos: AtomicU64,
    worker_nanos: AtomicU64,
    rows: AtomicU64,
    blocks: AtomicU64,
    bytes: AtomicU64,
}

struct AsyncFvLmmTsvWriter {
    path: String,
    tx: Option<mpsc::SyncSender<FvLmmOutputBlock>>,
    free_rx: mpsc::Receiver<FvLmmOutputBlock>,
    format_handle: Option<thread::JoinHandle<Result<(), String>>>,
    write_handle: Option<thread::JoinHandle<Result<(), String>>>,
    timing: Arc<FvLmmTsvTiming>,
    profiling: bool,
    format_threads: usize,
    queue_depth: usize,
    write_queue_depth: usize,
    buf_mb: usize,
}

struct FvLmmFormattedBatch {
    parts: Vec<String>,
    used_parts: usize,
}

#[inline]
fn choose_fvlmm_tsv_format_threads(threads: usize, _use_gpu_rot: bool) -> usize {
    let effective = if threads > 0 {
        threads
    } else {
        rayon::current_num_threads()
    }
    .max(1);
    FVLMM_TSV_FORMAT_THREADS_DEFAULT.min(effective)
}

impl AsyncFvLmmTsvWriter {
    fn with_config(
        path: &str,
        block_capacity: usize,
        n_samples: usize,
        schema: AssocResultCols,
        threads: usize,
        use_gpu_rot: bool,
        profiling: bool,
    ) -> Result<Self, String> {
        let path_owned = path.to_owned();
        let out_cols = schema.as_usize();
        let queue_depth = env_usize_clamped(
            "JX_FVLMM_TSV_QUEUE_DEPTH",
            FVLMM_TSV_QUEUE_DEPTH_DEFAULT,
            2,
            32,
        );
        let default_format_threads = choose_fvlmm_tsv_format_threads(threads, use_gpu_rot);
        let format_threads =
            env_usize_clamped("JX_FVLMM_TSV_FORMAT_THREADS", default_format_threads, 1, 16);
        const MAX_TEXT_POOL_BYTES: usize = 32 * 1024 * 1024;
        let buf_mb = env_usize_clamped("JX_FVLMM_TSV_BUF_MB", FVLMM_TSV_BUF_MB_DEFAULT, 1, 64);
        let est_text_bytes = block_capacity.saturating_mul(112).max(64 * 1024);
        let auto_write_depth = (MAX_TEXT_POOL_BYTES / est_text_bytes).clamp(2, 48);
        let write_queue_depth = env_usize_clamped(
            "JX_FVLMM_TSV_WRITE_QUEUE_DEPTH",
            FVLMM_TSV_WRITE_QUEUE_DEPTH_DEFAULT.min(auto_write_depth),
            2,
            64,
        );

        let (tx, rx) = mpsc::sync_channel::<FvLmmOutputBlock>(queue_depth);
        let (free_tx, free_rx) = mpsc::sync_channel::<FvLmmOutputBlock>(queue_depth);
        for _ in 0..queue_depth {
            free_tx
                .send(FvLmmOutputBlock::new(block_capacity, out_cols))
                .map_err(|e| format!("initialize FvLMM TSV buffer pool: {e}"))?;
        }

        let (write_tx, write_rx) = mpsc::sync_channel::<FvLmmFormattedBatch>(write_queue_depth);
        let (text_free_tx, text_free_rx) =
            mpsc::sync_channel::<FvLmmFormattedBatch>(write_queue_depth);
        // Bound recycled buffers. Formatting a block can temporarily exceed this capacity.
        let max_retained_text_cap = (MAX_TEXT_POOL_BYTES / write_queue_depth.max(1)).max(64 * 1024);
        let n_parts = format_threads.max(1);
        let max_retained_part_cap = (max_retained_text_cap / n_parts).max(16 * 1024);
        let init_part_cap = (est_text_bytes.div_ceil(n_parts)).min(max_retained_part_cap);
        for _ in 0..write_queue_depth {
            let parts = (0..n_parts)
                .map(|_| String::with_capacity(init_part_cap))
                .collect();
            text_free_tx
                .send(FvLmmFormattedBatch {
                    parts,
                    used_parts: 0,
                })
                .map_err(|e| format!("initialize FvLMM TSV text pool: {e}"))?;
        }

        let timing = Arc::new(FvLmmTsvTiming::default());

        // Stage 2: Dedicated writer thread (decoupled from formatting so shared-disk I/O
        // bursts never block formatting or stall the GPU scan thread).
        let path_for_writer = path_owned.clone();
        let header = schema.header().to_vec();
        let writer_timing = Arc::clone(&timing);
        let text_free_tx_worker = text_free_tx.clone();
        let buf_bytes = buf_mb.saturating_mul(1024 * 1024);
        let write_handle = thread::Builder::new()
            .name("fvlmm-tsv-write".to_owned())
            .spawn(move || -> Result<(), String> {
                let mut error: Option<String> = None;
                let mut writer = match File::create(&path_for_writer) {
                    Ok(file) => Some(BufWriter::with_capacity(buf_bytes, file)),
                    Err(e) => {
                        error = Some(format!("create {path_for_writer}: {e}"));
                        None
                    }
                };
                if let Some(output) = writer.as_mut() {
                    let write_t0 = Instant::now();
                    if let Err(e) = output.write_all(&header) {
                        error = Some(format!("write header {path_for_writer}: {e}"));
                    } else if let Err(e) = output.flush() {
                        error = Some(format!("flush header {path_for_writer}: {e}"));
                    }
                    record_elapsed_nanos(&writer_timing.write_nanos, write_t0);
                }

                for mut batch in write_rx {
                    if error.is_none() {
                        if let Some(output) = writer.as_mut() {
                            let used = batch.used_parts.min(batch.parts.len());
                            let total_bytes: usize =
                                batch.parts[..used].iter().map(String::len).sum();
                            writer_timing
                                .bytes
                                .fetch_add(total_bytes as u64, Ordering::Relaxed);
                            let write_t0 = Instant::now();
                            for p_buf in &batch.parts[..used] {
                                if !p_buf.is_empty() {
                                    if let Err(e) = output.write_all(p_buf.as_bytes()) {
                                        error = Some(format!("write {path_for_writer}: {e}"));
                                        break;
                                    }
                                }
                            }
                            record_elapsed_nanos(&writer_timing.write_nanos, write_t0);
                        }
                    }
                    for p_buf in &mut batch.parts {
                        if p_buf.capacity() > max_retained_part_cap {
                            *p_buf = String::new();
                        } else {
                            p_buf.clear();
                        }
                    }
                    batch.used_parts = 0;
                    // The formatter can exit with output still queued for writing.
                    let _ = text_free_tx_worker.send(batch);
                }

                if error.is_none() {
                    if let Some(output) = writer.as_mut() {
                        let write_t0 = Instant::now();
                        if let Err(e) = output.flush() {
                            error = Some(format!("flush {path_for_writer}: {e}"));
                        }
                        record_elapsed_nanos(&writer_timing.write_nanos, write_t0);
                    }
                }
                match error {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            })
            .map_err(|e| format!("spawn FvLMM TSV write worker for {path_owned}: {e}"))?;
        drop(text_free_tx);

        // Stage 1: Formatter thread (parallelizes intra-block formatting directly into
        // recycled part buffers without concatenating, preserving exact row ordering).
        let path_for_fmt = path_owned.clone();
        let fmt_timing = Arc::clone(&timing);
        let free_tx_worker = free_tx.clone();
        let format_handle = thread::Builder::new()
            .name("fvlmm-tsv-format".to_owned())
            .spawn(move || -> Result<(), String> {
                let worker_t0 = Instant::now();
                let mut error: Option<String> = None;
                let fmt_pool = if format_threads > 1 {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(format_threads)
                        .build()
                        .ok()
                } else {
                    None
                };

                for mut block in rx {
                    if error.is_none() {
                        let rows = block.rows;
                        let mut batch = match text_free_rx.recv() {
                            Ok(buf) => buf,
                            Err(_) => {
                                error = Some(format!(
                                    "FvLMM TSV write worker stopped early for {path_for_fmt}"
                                ));
                                block.clear();
                                let _ = free_tx_worker.send(block);
                                break;
                            }
                        };
                        let format_t0 = Instant::now();
                        let formatted: Result<(), String> =
                            if let Some(tp) = fmt_pool.as_ref().filter(|_| rows >= 1024) {
                                let parts = batch.parts.len().min(rows);
                                let step = rows.div_ceil(parts);
                                let res_parts: Vec<Result<(), String>> = tp.install(|| {
                                    batch.parts[..parts]
                                        .par_iter_mut()
                                        .enumerate()
                                        .map(|(p_idx, p_buf)| {
                                            p_buf.clear();
                                            let st = p_idx.saturating_mul(step);
                                            if st >= rows {
                                                return Ok(());
                                            }
                                            let ed = st.saturating_add(step).min(rows);
                                            append_assoc_block_from_arrays(
                                                p_buf,
                                                AssocResultLayout::ResultCols {
                                                    schema,
                                                    row_stride: out_cols,
                                                },
                                                "add",
                                                AssocArraysBlock {
                                                    chrom: &block.chrom[st..ed],
                                                    pos: &block.pos[st..ed],
                                                    snp: &block.snp[st..ed],
                                                    allele0: &block.a0[st..ed],
                                                    allele1: &block.a1[st..ed],
                                                    maf: &block.maf[st..ed],
                                                    miss: AssocMissBlock::CountUsizeF32 {
                                                        values: &block.missing[st..ed],
                                                        n_samples,
                                                    },
                                                },
                                                &block.results[st * out_cols..ed * out_cols],
                                            )
                                        })
                                        .collect()
                                });
                                batch.used_parts = parts;
                                let mut first_err = None;
                                for r in res_parts {
                                    if let Err(e) = r {
                                        first_err = Some(e);
                                        break;
                                    }
                                }
                                match first_err {
                                    Some(e) => Err(e),
                                    None => Ok(()),
                                }
                            } else {
                                batch.parts[0].clear();
                                batch.used_parts = 1;
                                append_assoc_block_from_arrays(
                                    &mut batch.parts[0],
                                    AssocResultLayout::ResultCols {
                                        schema,
                                        row_stride: out_cols,
                                    },
                                    "add",
                                    AssocArraysBlock {
                                        chrom: &block.chrom,
                                        pos: &block.pos,
                                        snp: &block.snp,
                                        allele0: &block.a0,
                                        allele1: &block.a1,
                                        maf: &block.maf,
                                        miss: AssocMissBlock::CountUsizeF32 {
                                            values: &block.missing[..rows],
                                            n_samples,
                                        },
                                    },
                                    &block.results[..rows.saturating_mul(out_cols)],
                                )
                            };
                        record_elapsed_nanos(&fmt_timing.format_nanos, format_t0);
                        if let Err(e) = formatted {
                            error = Some(format!("format FvLMM TSV {path_for_fmt}: {e}"));
                        } else {
                            fmt_timing.rows.fetch_add(rows as u64, Ordering::Relaxed);
                            fmt_timing.blocks.fetch_add(1, Ordering::Relaxed);
                            if write_tx.send(batch).is_err() {
                                error = Some(format!(
                                    "FvLMM TSV write worker channel closed for {path_for_fmt}"
                                ));
                            }
                        }
                    }
                    block.clear();
                    if free_tx_worker.send(block).is_err() {
                        break;
                    }
                }
                drop(write_tx);
                record_elapsed_nanos(&fmt_timing.worker_nanos, worker_t0);
                match error {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            })
            .map_err(|e| format!("spawn FvLMM TSV format worker for {path_owned}: {e}"))?;
        drop(free_tx);

        Ok(Self {
            path: path_owned,
            tx: Some(tx),
            free_rx,
            format_handle: Some(format_handle),
            write_handle: Some(write_handle),
            timing,
            profiling,
            format_threads,
            queue_depth,
            write_queue_depth,
            buf_mb,
        })
    }

    fn send_chunk(&self, chunk: &mut StreamingChunk, rows: usize) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        let out_cols = if chunk.out_block.is_empty() {
            return Err("FvLMM TSV chunk has no result buffer".to_owned());
        } else if chunk.out_block.len() % chunk.miss_block.len().max(1) == 0 {
            chunk.out_block.len() / chunk.miss_block.len().max(1)
        } else {
            return Err("FvLMM TSV result buffer has an invalid stride".to_owned());
        };
        if rows > chunk.chrom.len()
            || rows > chunk.pos.len()
            || rows > chunk.snp.len()
            || rows > chunk.a0.len()
            || rows > chunk.a1.len()
            || rows > chunk.maf.len()
            || rows > chunk.miss_block.len()
            || rows.saturating_mul(out_cols) > chunk.out_block.len()
        {
            return Err(format!(
                "FvLMM TSV block is shorter than requested rows={rows}"
            ));
        }

        let queue_t0 = Instant::now();
        let mut block = self
            .free_rx
            .recv()
            .map_err(|e| format!("FvLMM TSV output worker stopped for {}: {e}", self.path))?;
        exchange_fvlmm_output_buffers(chunk, &mut block);
        block.chrom.truncate(rows);
        block.pos.truncate(rows);
        block.snp.truncate(rows);
        block.a0.truncate(rows);
        block.a1.truncate(rows);
        block.maf.truncate(rows);
        block.rows = rows;
        let send_result = self
            .tx
            .as_ref()
            .ok_or_else(|| format!("FvLMM TSV writer already closed for {}", self.path))?
            .send(block);
        if let Err(e) = send_result {
            let mut block = e.0;
            exchange_fvlmm_output_buffers(chunk, &mut block);
            return Err(format!(
                "send FvLMM TSV block for {}: channel closed",
                self.path
            ));
        }
        record_elapsed_nanos(&self.timing.queue_wait_nanos, queue_t0);
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        self.tx.take();
        let finish_t0 = Instant::now();
        let format_result = if let Some(handle) = self.format_handle.take() {
            handle
                .join()
                .map_err(|_| format!("FvLMM TSV format worker panicked for {}", self.path))?
        } else {
            Ok(())
        };
        let write_result = if let Some(handle) = self.write_handle.take() {
            handle
                .join()
                .map_err(|_| format!("FvLMM TSV write worker panicked for {}", self.path))?
        } else {
            Ok(())
        };
        let finish_wait = finish_t0.elapsed().as_secs_f64();
        if self.profiling {
            eprintln!(
                "FvLMM TSV pipeline: queue_wait={:.3}s, format={:.3}s, write={:.3}s, finish_wait={:.3}s, worker={:.3}s, rows={}, blocks={}, bytes={}, format_threads={}, queue_depth={}, write_queue_depth={}, buf_mb={}",
                elapsed_nanos_to_secs(&self.timing.queue_wait_nanos),
                elapsed_nanos_to_secs(&self.timing.format_nanos),
                elapsed_nanos_to_secs(&self.timing.write_nanos),
                finish_wait,
                elapsed_nanos_to_secs(&self.timing.worker_nanos),
                self.timing.rows.load(Ordering::Relaxed),
                self.timing.blocks.load(Ordering::Relaxed),
                self.timing.bytes.load(Ordering::Relaxed),
                self.format_threads,
                self.queue_depth,
                self.write_queue_depth,
                self.buf_mb,
            );
        }
        format_result?;
        write_result
    }
}

impl Drop for AsyncFvLmmTsvWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.format_handle.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.write_handle.take() {
            let _ = handle.join();
        }
    }
}

fn exchange_fvlmm_output_buffers(chunk: &mut StreamingChunk, block: &mut FvLmmOutputBlock) {
    std::mem::swap(&mut chunk.chrom, &mut block.chrom);
    std::mem::swap(&mut chunk.pos, &mut block.pos);
    std::mem::swap(&mut chunk.snp, &mut block.snp);
    std::mem::swap(&mut chunk.a0, &mut block.a0);
    std::mem::swap(&mut chunk.a1, &mut block.a1);
    std::mem::swap(&mut chunk.maf, &mut block.maf);
    std::mem::swap(&mut chunk.miss_block, &mut block.missing);
    std::mem::swap(&mut chunk.out_block, &mut block.results);
}
#[cfg(test)]
mod tests {
    use super::{
        choose_fvlmm_bed_pread, choose_fvlmm_tsv_format_threads, fvlmm_bed_other_nanos,
        fvlmm_prepared_scan_chunk_end, fvlmm_read_packed_source_block,
        rotate_finalize_pipeline_default_for_backend,
    };
    use crate::gload::PackedBedSourceReader;
    use crate::lmm_common::{
        choose_fvlmm_blas_tile_rows, normalize_default_assoc_threads_for_backend,
    };
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn fvlmm_bed_pread_defaults_on_and_can_be_disabled() {
        assert!(choose_fvlmm_bed_pread(None));
        assert!(choose_fvlmm_bed_pread(Some("1")));
        assert!(choose_fvlmm_bed_pread(Some("true")));
        assert!(!choose_fvlmm_bed_pread(Some("0")));
        assert!(!choose_fvlmm_bed_pread(Some(" false ")));
        assert!(!choose_fvlmm_bed_pread(Some("off")));
        assert!(choose_fvlmm_bed_pread(Some("unexpected")));
    }

    #[test]
    fn prepared_scan_chunks_bound_sparse_source_row_span() {
        let rows = [10, 11, 14, 18, 25, 26, 41];
        assert_eq!(fvlmm_prepared_scan_chunk_end(&rows, 0, 7, 8), 3);
        assert_eq!(fvlmm_prepared_scan_chunk_end(&rows, 3, 7, 8), 5);
        assert_eq!(fvlmm_prepared_scan_chunk_end(&rows, 4, 7, 8), 6);
        assert_eq!(fvlmm_prepared_scan_chunk_end(&rows, 6, 7, 8), 7);
    }

    #[test]
    fn packed_source_reader_fills_exact_bed_row_range() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_fvlmm_pread_{stamp}"));
        fs::create_dir_all(&dir).expect("create temporary BED directory");
        let prefix = dir.join("tiny");
        fs::write(
            prefix.with_extension("bed"),
            [0x6c, 0x1b, 0x01, 0x31, 0x72, 0xB4, 0xA5],
        )
        .expect("write BED fixture");

        let mut reader = PackedBedSourceReader::open(prefix.to_str().unwrap(), 4)
            .expect("open direct packed BED source");
        let mut out = [0u8; 4];
        let packed = fvlmm_read_packed_source_block(&mut reader, 1, 4, &mut out)
            .expect("read source rows [1, 4)");
        assert_eq!(packed, [0x72, 0xB4, 0xA5]);
        drop(reader);

        fs::remove_dir_all(dir).expect("remove temporary BED directory");
    }

    #[test]
    fn openblas_caps_default_assoc_threads_to_proj_threads() {
        assert_eq!(
            normalize_default_assoc_threads_for_backend("openblas", 1, 8),
            1
        );
        assert_eq!(
            normalize_default_assoc_threads_for_backend("openblas", 8, 8),
            8
        );
    }

    #[test]
    fn non_openblas_keeps_default_assoc_threads() {
        assert_eq!(
            normalize_default_assoc_threads_for_backend("accelerate", 1, 8),
            8
        );
    }

    #[test]
    fn openblas_disables_rotate_finalize_pipeline_by_default() {
        assert!(!rotate_finalize_pipeline_default_for_backend(
            "openblas", false, 8192, 1_000_000, 8, 8
        ));
        assert!(rotate_finalize_pipeline_default_for_backend(
            "accelerate",
            false,
            8192,
            1_000_000,
            8,
            8,
        ));
    }

    #[test]
    fn bed_timing_other_never_becomes_negative() {
        assert_eq!(fvlmm_bed_other_nanos(0, 0), 0);
        assert_eq!(fvlmm_bed_other_nanos(100, 40), 60);
        assert_eq!(fvlmm_bed_other_nanos(100, 120), 0);
    }

    #[test]
    fn tiled_projection_tile_rows_cover_small_and_large_blocks() {
        assert_eq!(choose_fvlmm_blas_tile_rows(0, 8), 1);
        assert_eq!(choose_fvlmm_blas_tile_rows(32, 8), 32);
        let tile = choose_fvlmm_blas_tile_rows(10_000, 8);
        assert!(tile >= 64);
        assert!(tile <= 10_000);
        assert_eq!(10_000usize.div_ceil(tile), 16);
    }

    #[test]
    fn fvlmm_tsv_format_threads_scale_with_gpu_mode() {
        assert_eq!(choose_fvlmm_tsv_format_threads(1, true), 1);
        assert_eq!(choose_fvlmm_tsv_format_threads(4, true), 2);
        assert_eq!(choose_fvlmm_tsv_format_threads(8, true), 2);
        assert_eq!(choose_fvlmm_tsv_format_threads(12, true), 2);
        assert_eq!(choose_fvlmm_tsv_format_threads(32, true), 2);
        assert_eq!(choose_fvlmm_tsv_format_threads(1, false), 1);
        assert_eq!(choose_fvlmm_tsv_format_threads(8, false), 2);
        assert_eq!(choose_fvlmm_tsv_format_threads(12, false), 2);
    }
}

struct FvlmmChunkProfileStats {
    calls: AtomicU64,
    rows: AtomicU64,
    wall_nanos: AtomicU64,
    prep_nanos: AtomicU64,
    proj_nanos: AtomicU64,
    assoc_nanos: AtomicU64,
}

impl FvlmmChunkProfileStats {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            wall_nanos: AtomicU64::new(0),
            prep_nanos: AtomicU64::new(0),
            proj_nanos: AtomicU64::new(0),
            assoc_nanos: AtomicU64::new(0),
        }
    }
}

static FVLMM_CHUNK_PROFILE_ROT_CACHE: FvlmmChunkProfileStats = FvlmmChunkProfileStats::new();
static FVLMM_CHUNK_PROFILE_ROT_RAW: FvlmmChunkProfileStats = FvlmmChunkProfileStats::new();
static FVLMM_CHUNK_PROFILE_FROM_SNP_CACHE: FvlmmChunkProfileStats = FvlmmChunkProfileStats::new();
static FVLMM_CHUNK_PROFILE_FROM_SNP_RAW: FvlmmChunkProfileStats = FvlmmChunkProfileStats::new();
static FVLMM_CHUNK_PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();
static FVLMM_CHUNK_PROFILE_EVERY: OnceLock<u64> = OnceLock::new();

#[inline]
fn fvlmm_chunk_profiling_enabled() -> bool {
    *FVLMM_CHUNK_PROFILE_ENABLED.get_or_init(|| env_truthy("JX_FVLMM_CHUNK_PROFILING"))
}

#[inline]
fn fvlmm_chunk_profile_every() -> u64 {
    *FVLMM_CHUNK_PROFILE_EVERY
        .get_or_init(|| env_positive_usize("JX_FVLMM_CHUNK_PROFILE_EVERY").unwrap_or(1) as u64)
}

#[inline]
fn fvlmm_chunk_profile_state(route: &'static str) -> &'static FvlmmChunkProfileStats {
    match route {
        "rot_cache" => &FVLMM_CHUNK_PROFILE_ROT_CACHE,
        "rot_raw" => &FVLMM_CHUNK_PROFILE_ROT_RAW,
        "from_snp_cache" => &FVLMM_CHUNK_PROFILE_FROM_SNP_CACHE,
        "from_snp_raw" => &FVLMM_CHUNK_PROFILE_FROM_SNP_RAW,
        _ => &FVLMM_CHUNK_PROFILE_FROM_SNP_CACHE,
    }
}

fn maybe_emit_fvlmm_chunk_profile(
    route: &'static str,
    rows: usize,
    n: usize,
    p: usize,
    prep_nanos: u64,
    proj_nanos: u64,
    assoc_nanos: u64,
    wall_nanos: u64,
    threads: usize,
    proj_threads: usize,
    assoc_threads: usize,
) {
    if !fvlmm_chunk_profiling_enabled() {
        return;
    }

    let stats = fvlmm_chunk_profile_state(route);
    let call_idx = stats.calls.fetch_add(1, Ordering::Relaxed) + 1;
    stats.rows.fetch_add(rows as u64, Ordering::Relaxed);
    stats.wall_nanos.fetch_add(wall_nanos, Ordering::Relaxed);
    stats.prep_nanos.fetch_add(prep_nanos, Ordering::Relaxed);
    stats.proj_nanos.fetch_add(proj_nanos, Ordering::Relaxed);
    stats.assoc_nanos.fetch_add(assoc_nanos, Ordering::Relaxed);

    let every = fvlmm_chunk_profile_every().max(1);
    if call_idx % every != 0 {
        return;
    }

    let rows_total = stats.rows.load(Ordering::Relaxed);
    let cum_wall = stats.wall_nanos.load(Ordering::Relaxed) as f64 * 1e-9;
    let cum_prep = stats.prep_nanos.load(Ordering::Relaxed) as f64 * 1e-9;
    let cum_proj = stats.proj_nanos.load(Ordering::Relaxed) as f64 * 1e-9;
    let cum_assoc = stats.assoc_nanos.load(Ordering::Relaxed) as f64 * 1e-9;
    let active_total = cum_prep + cum_proj + cum_assoc;
    let pct = |secs: f64| -> f64 {
        if active_total > 0.0 {
            secs * 100.0 / active_total
        } else {
            0.0
        }
    };
    let overlap = if cum_wall > 0.0 {
        active_total / cum_wall
    } else {
        0.0
    };

    eprintln!(
        "FvLMM chunk profiling[{route}]: calls={call_idx}, rows_total={rows_total}, last_rows={rows}, n={n}, p={p}, chunk_wall={:.3}s, chunk_prep={:.3}s, chunk_proj={:.3}s, chunk_assoc={:.3}s, cum_wall={:.3}s, cum_prep={:.3}s ({:.1}%), cum_proj={:.3}s ({:.1}%), cum_assoc={:.3}s ({:.1}%), active_over_wall={:.2}x, threads={}, proj_threads={}, assoc_threads={}",
        (wall_nanos as f64) * 1e-9,
        (prep_nanos as f64) * 1e-9,
        (proj_nanos as f64) * 1e-9,
        (assoc_nanos as f64) * 1e-9,
        cum_wall,
        cum_prep,
        pct(cum_prep),
        cum_proj,
        pct(cum_proj),
        cum_assoc,
        pct(cum_assoc),
        overlap,
        threads,
        proj_threads,
        assoc_threads,
    );
}

fn run_rotate_finalize_double_buffer_f32<FR, FF>(
    total_rows: usize,
    n: usize,
    block_rows: usize,
    enable_pipeline: bool,
    rotate_stage: FR,
    mut finalize_stage: FF,
) where
    FR: Fn(usize, usize, &mut [f32]) + Sync + Send,
    FF: FnMut(usize, usize, &[f32]),
{
    if total_rows == 0 || n == 0 || block_rows == 0 {
        return;
    }
    if !enable_pipeline || total_rows <= block_rows {
        let mut buf = vec![0.0_f32; block_rows * n];
        let mut start = 0usize;
        while start < total_rows {
            let rows = (total_rows - start).min(block_rows);
            rotate_stage(start, rows, &mut buf[..rows * n]);
            finalize_stage(start, rows, &buf[..rows * n]);
            start += rows;
        }
        return;
    }

    let buf_len = block_rows * n;
    let (task_tx, task_rx) = mpsc::sync_channel::<(usize, usize, Vec<f32>)>(2);
    let (done_tx, done_rx) = mpsc::sync_channel::<(usize, usize, Vec<f32>)>(2);

    thread::scope(|scope| {
        scope.spawn(move || {
            while let Ok((start, rows, mut buf)) = task_rx.recv() {
                rotate_stage(start, rows, &mut buf[..rows * n]);
                if done_tx.send((start, rows, buf)).is_err() {
                    break;
                }
            }
        });

        let mut next_start = 0usize;
        let mut inflight = 0usize;

        for _ in 0..2usize {
            if next_start >= total_rows {
                break;
            }
            let rows = (total_rows - next_start).min(block_rows);
            task_tx
                .send((next_start, rows, vec![0.0_f32; buf_len]))
                .expect("rotate pipeline task send");
            next_start += rows;
            inflight += 1;
        }

        while inflight > 0 {
            let (start, rows, buf) = done_rx.recv().expect("rotate pipeline recv");
            inflight -= 1;
            finalize_stage(start, rows, &buf[..rows * n]);
            if next_start < total_rows {
                let next_rows = (total_rows - next_start).min(block_rows);
                task_tx
                    .send((next_start, next_rows, buf))
                    .expect("rotate pipeline task resend");
                next_start += next_rows;
                inflight += 1;
            }
        }

        drop(task_tx);
    });
}

struct PackedStageBufferF32 {
    start: usize,
    rows: usize,
    g_block: Vec<f32>,
    rot_block: Vec<f32>,
    out_block: Vec<f64>,
    miss_block: Vec<usize>,
}

impl PackedStageBufferF32 {
    fn new(block_rows: usize, n: usize, out_cols: usize) -> Self {
        Self {
            start: 0usize,
            rows: 0usize,
            g_block: vec![0.0_f32; block_rows.saturating_mul(n)],
            rot_block: vec![0.0_f32; block_rows.saturating_mul(n)],
            out_block: vec![0.0_f64; block_rows.saturating_mul(out_cols)],
            miss_block: vec![0usize; block_rows],
        }
    }
}

fn run_packed_decode_rotate_finalize_triple_buffer_f32<FD, FR, FF, E>(
    total_rows: usize,
    n: usize,
    block_rows: usize,
    out_cols: usize,
    pipeline_depth: usize,
    decode_stage: FD,
    rotate_stage: FR,
    mut finalize_stage: FF,
) -> Result<(), E>
where
    FD: Fn(usize, usize, &mut [f32], &mut [usize]) + Sync + Send,
    FR: Fn(usize, usize, &[f32], &mut [f32]) + Sync + Send,
    FF: FnMut(usize, usize, &[f32], &mut [f64], &[usize]) -> Result<(), E>,
{
    if total_rows == 0 || n == 0 || block_rows == 0 {
        return Ok(());
    }
    // Sequential fallback: pipeline_depth < 2 or single block
    if pipeline_depth < 2 || total_rows <= block_rows {
        let mut buf = PackedStageBufferF32::new(block_rows, n, out_cols);
        let mut start = 0usize;
        while start < total_rows {
            let rows = (total_rows - start).min(block_rows);
            decode_stage(
                start,
                rows,
                &mut buf.g_block[..rows * n],
                &mut buf.miss_block[..rows],
            );
            rotate_stage(
                start,
                rows,
                &buf.g_block[..rows * n],
                &mut buf.rot_block[..rows * n],
            );
            finalize_stage(
                start,
                rows,
                &buf.rot_block[..rows * n],
                &mut buf.out_block[..rows * out_cols],
                &buf.miss_block[..rows],
            )?;
            start += rows;
        }
        return Ok(());
    }

    // Double-buffer pipeline: decode || rotate+finalize
    {
        let mut next_start = 0usize;
        crate::pipeline::run_double_buffer(
            2,
            || PackedStageBufferF32::new(block_rows, n, out_cols),
            |buf: &mut PackedStageBufferF32| {
                if next_start >= total_rows {
                    return false;
                }
                let rows = (total_rows - next_start).min(block_rows);
                buf.start = next_start;
                buf.rows = rows;
                decode_stage(
                    next_start,
                    rows,
                    &mut buf.g_block[..rows * n],
                    &mut buf.miss_block[..rows],
                );
                next_start += rows;
                next_start < total_rows
            },
            |buf: &mut PackedStageBufferF32| {
                let rows = buf.rows;
                rotate_stage(
                    buf.start,
                    rows,
                    &buf.g_block[..rows * n],
                    &mut buf.rot_block[..rows * n],
                );
                finalize_stage(
                    buf.start,
                    rows,
                    &buf.rot_block[..rows * n],
                    &mut buf.out_block[..rows * out_cols],
                    &buf.miss_block[..rows],
                )
            },
        )?;
        return Ok(());
    }
}

// ------------------------------------------------------------
// Helpers: dot loops
// ------------------------------------------------------------

struct FixedLambdaAssocCacheF32 {
    w: Vec<f32>,
    py_tilde: Vec<f32>,
    wx_tilde: Vec<f32>, // row-major (n, p)
    a_chol: Vec<f64>,
    ypy: f64,
    log_det_v: f64,
    df: i32,
}

#[pyclass]
pub struct FvLmmAssocCache {
    cache: Arc<FixedLambdaAssocCacheF32>,
    n: usize,
    p: usize,
    lbd: f64,
}

#[pymethods]
impl FvLmmAssocCache {
    #[getter]
    fn n(&self) -> usize {
        self.n
    }

    #[getter]
    fn p(&self) -> usize {
        self.p
    }

    #[getter]
    fn lbd(&self) -> f64 {
        self.lbd
    }
}

fn build_u_t_sub_from_sample_idx(
    u_slice: &[f32],
    k_full: usize,
    sample_idx: &[usize],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Vec<f32> {
    let n = sample_idx.len();
    let mut u_t_sub = vec![0.0_f32; n * n];
    let mut run = || {
        u_t_sub
            .par_chunks_mut(n.max(1))
            .enumerate()
            .for_each(|(col_idx, dst_row)| {
                for (out_col, &sid) in sample_idx.iter().enumerate() {
                    dst_row[out_col] = u_slice[sid * k_full + col_idx];
                }
            });
    };
    if let Some(tp) = pool {
        tp.install(run);
    } else {
        run();
    }
    u_t_sub
}

fn prepare_fixed_lambda_assoc_cache_f32(
    s: &[f64],
    xcov_slice: &[f64],
    y: &[f64],
    n: usize,
    p: usize,
    lbd: f64,
) -> PyResult<FixedLambdaAssocCacheF32> {
    let mut w = vec![0.0_f32; n];
    let mut log_det_v = 0.0_f64;
    for i in 0..n {
        let vv = s[i] + lbd;
        if !(vv.is_finite() && vv > 0.0) {
            return Err(PyRuntimeError::new_err("non-positive s[i]+lbd"));
        }
        w[i] = (1.0 / vv) as f32;
        log_det_v += vv.ln();
    }

    let mut a = vec![0.0_f64; p * p];
    let mut b = vec![0.0_f64; p];
    let mut ywy = 0.0_f64;
    for i in 0..n {
        let wi = w[i] as f64;
        let yi = y[i];
        ywy += wi * yi * yi;
        let base = i * p;
        for r in 0..p {
            let xir = xcov_slice[base + r];
            b[r] += wi * xir * yi;
            for c in 0..=r {
                a[r * p + c] += wi * xir * xcov_slice[base + c];
            }
        }
    }

    for r in 0..p {
        for c in 0..r {
            a[c * p + r] = a[r * p + c];
        }
    }
    if cholesky_gram_inplace(&mut a, p).is_none() {
        return Err(PyRuntimeError::new_err("X'WX not SPD"));
    }

    let mut a_inv_b = vec![0.0_f64; p];
    cholesky_solve_into(&a, p, &b, &mut a_inv_b);
    let ypy = (ywy - dot_loop(&b, &a_inv_b)).max(0.0);

    let mut wx_tilde = vec![0.0_f32; n * p];
    let mut py_tilde = vec![0.0_f32; n];
    for i in 0..n {
        let wi = w[i] as f64;
        let base = i * p;
        let mut x_aib = 0.0_f64;
        for r in 0..p {
            let xir = xcov_slice[base + r];
            wx_tilde[base + r] = (wi * xir) as f32;
            x_aib += xir * a_inv_b[r];
        }
        py_tilde[i] = (wi * (y[i] - x_aib)) as f32;
    }

    let df = (n as i32) - (p as i32) - 1;
    if df <= 0 {
        return Err(PyRuntimeError::new_err("df <= 0"));
    }

    Ok(FixedLambdaAssocCacheF32 {
        w,
        py_tilde,
        wx_tilde,
        a_chol: a,
        ypy,
        log_det_v,
        df,
    })
}

#[inline]
fn packed_rotate_block_target_bytes(n: usize) -> usize {
    let mb = std::env::var("JX_PACKED_ROTATE_BLOCK_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .or_else(|| {
            std::env::var("JX_GWAS_ROTATE_BLOCK_MB")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
        })
        .unwrap_or_else(|| {
            if n >= 8_000 {
                256usize
            } else if n >= 4_000 {
                128usize
            } else {
                64usize
            }
        });
    mb.saturating_mul(1024 * 1024)
}

#[inline]
fn packed_rotate_block_rows(max_rows: usize, n: usize, extra_row_bytes: usize) -> usize {
    let bytes_per_row = n
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<f32>())
        .saturating_add(extra_row_bytes)
        .max(1);
    max_rows
        .min((packed_rotate_block_target_bytes(n) / bytes_per_row).max(1))
        .max(1)
}

#[inline]
fn packed_progress_should_emit(
    done: usize,
    total: usize,
    progress_block: usize,
    next_emit: &mut usize,
) -> bool {
    if done >= total {
        *next_emit = total.saturating_add(progress_block.max(1));
        return true;
    }
    if done < *next_emit {
        return false;
    }
    let step = progress_block.max(1);
    while *next_emit <= done {
        *next_emit = next_emit.saturating_add(step);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn assoc_fixed_lambda_rot_block_blas_f32(
    g_rot: &[f32],
    rows: usize,
    n: usize,
    p: usize,
    cache: &FixedLambdaAssocCacheF32,
    out: &mut [f64],
    out_cols: usize,
    threads: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
    nullml: Option<f64>,
) {
    if rows == 0 {
        return;
    }
    debug_assert!(g_rot.len() >= rows.saturating_mul(n));
    debug_assert!(out.len() >= rows.saturating_mul(out_cols));

    let mut num_buf = vec![0.0_f32; rows];
    let mut c_buf = vec![0.0_f32; rows * p];
    row_major_mat_mul_f32_blas(
        g_rot,
        rows,
        n,
        &cache.py_tilde,
        1,
        &mut num_buf,
        threads,
        pool,
    );
    row_major_mat_mul_f32_blas(
        g_rot,
        rows,
        n,
        &cache.wx_tilde,
        p,
        &mut c_buf,
        threads,
        pool,
    );

    let with_plrt = nullml.is_some();
    let nullml_val = nullml.unwrap_or(0.0);
    let n_f = n as f64;
    let c_ml = n_f * (n_f.ln() - 1.0 - (2.0 * PI).ln()) / 2.0;

    run_rotated_assoc_block_f32(
        g_rot,
        rows,
        n,
        out,
        out_cols,
        pool,
        || AssocScratch::new(p),
        |idx, row, scr, out_row| {
            scr.reset();
            let crow = &c_buf[idx * p..(idx + 1) * p];

            let mut d = 0.0_f64;
            for i in 0..n {
                let gi = row[i] as f64;
                d += (cache.w[i] as f64) * gi * gi;
            }
            for r in 0..p {
                scr.c[r] = crow[r] as f64;
            }

            cholesky_solve_into(&cache.a_chol, p, &scr.c, &mut scr.a_inv_c);
            let ct_aic = dot_loop(&scr.c, &scr.a_inv_c);
            let schur = d - ct_aic;
            if schur <= 1e-12 || !schur.is_finite() {
                out_row[0] = f64::NAN;
                out_row[1] = f64::NAN;
                out_row[2] = f64::NAN;
                if with_plrt {
                    out_row[3] = 1.0;
                }
                return;
            }

            let num = num_buf[idx] as f64;
            let beta_g = num / schur;
            let rwr = (cache.ypy - (num * num) / schur).max(0.0);
            let sigma2 = rwr / (cache.df as f64);
            let se_g = (sigma2 / schur).sqrt();
            let pval = if se_g.is_finite() && se_g > 0.0 && beta_g.is_finite() && cache.df > 0 {
                let t = beta_g / se_g;
                student_t_p_two_sided(t, cache.df as i32)
            } else {
                1.0
            };

            out_row[0] = beta_g;
            out_row[1] = se_g;
            out_row[2] = pval;
            if with_plrt {
                let ml = if rwr > 0.0 && rwr.is_finite() {
                    let total_log = n_f * rwr.ln() + cache.log_det_v;
                    c_ml - 0.5 * total_log
                } else {
                    f64::NAN
                };
                let mut stat = if ml.is_finite() {
                    2.0 * (ml - nullml_val)
                } else {
                    0.0
                };
                if !stat.is_finite() || stat < 0.0 {
                    stat = 0.0;
                }
                out_row[3] = chi2_sf_df1(stat);
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn prepare_fvlmm_gpu_fused_state(
    ctx: Arc<Bed2BitGpuContext>,
    ut_flat: &[f32],
    n_samples_full: usize,
    sample_identity: bool,
    sample_idx: &[usize],
    p: usize,
    cache: &FixedLambdaAssocCacheF32,
) -> Result<(Arc<Bed2BitGpuContext>, Bed2BitRhsMatrix, Bed2BitRhsMatrix), String> {
    let n = sample_idx.len();
    if n < 2 || ut_flat.len() < n.saturating_mul(n) || cache.w.len() < n || cache.py_tilde.len() < n
    {
        return Err("invalid FvLMM rotation matrix dimensions".to_string());
    }
    // 1) Scale row c of U^T (= column c of U) by sqrt(w[c]).
    let mut u_sqrtw_t = vec![0.0_f32; n.saturating_mul(n)];
    u_sqrtw_t
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(c, dst_row)| {
            let sw = cache.w[c].max(0.0_f32).sqrt();
            let src_row = &ut_flat[c * n..(c + 1) * n];
            for j in 0..n {
                dst_row[j] = src_row[j] * sw;
            }
        });
    let rhs_u_sqrtw = ctx.prepare_ut_with_sample_idx_f32(
        &u_sqrtw_t,
        n_samples_full,
        sample_identity,
        sample_idx,
    )?;

    // 2) Build R = [U * py_tilde, U * wx_tilde] of shape (n, 1 + p) row-major.
    let proj_cols = 1usize.saturating_add(p);
    let mut r_proj = vec![0.0_f32; n.saturating_mul(proj_cols)];
    r_proj
        .par_chunks_mut(proj_cols)
        .enumerate()
        .for_each(|(j, dst)| {
            let mut acc_y = 0.0_f64;
            for c in 0..n {
                let u_jc = ut_flat[c * n + j] as f64;
                acc_y += u_jc * (cache.py_tilde[c] as f64);
            }
            dst[0] = acc_y as f32;
            for q in 0..p {
                let mut acc_x = 0.0_f64;
                for c in 0..n {
                    let u_jc = ut_flat[c * n + j] as f64;
                    acc_x += u_jc * (cache.wx_tilde[c * p + q] as f64);
                }
                dst[1 + q] = acc_x as f32;
            }
        });
    let rhs_proj = ctx.prepare_rhs_with_sample_idx_f32(
        &r_proj,
        n_samples_full,
        proj_cols,
        sample_identity,
        sample_idx,
    )?;
    Ok((ctx, rhs_u_sqrtw, rhs_proj))
}

#[allow(clippy::too_many_arguments)]
fn assoc_fixed_lambda_from_fused_stats(
    d_f64: &[f64],
    proj_f32: &[f32],
    rows: usize,
    n: usize,
    p: usize,
    cache: &FixedLambdaAssocCacheF32,
    out: &mut [f64],
    out_cols: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
    nullml: Option<f64>,
) -> Vec<usize> {
    if rows == 0 {
        return Vec::new();
    }
    let proj_cols = 1usize.saturating_add(p);
    let with_plrt = nullml.is_some();
    let nullml_val = nullml.unwrap_or(0.0);
    let n_f = n as f64;
    let c_ml = n_f * (n_f.ln() - 1.0 - (2.0 * PI).ln()) / 2.0;
    let boundary_rows: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

    let run_one = |idx: usize, out_row: &mut [f64], scr: &mut AssocScratch| {
        scr.reset();
        let prow = &proj_f32[idx * proj_cols..(idx + 1) * proj_cols];
        for r in 0..p {
            scr.c[r] = prow[1 + r] as f64;
        }
        cholesky_solve_into(&cache.a_chol, p, &scr.c, &mut scr.a_inv_c);
        let ct_aic = dot_loop(&scr.c, &scr.a_inv_c);
        let d = d_f64[idx];
        let schur = d - ct_aic;
        let scale = d.abs().max(ct_aic.abs());
        // Detect collinear or near-collinear SNPs where separate f32 rounding of `d`
        // and `c^T A^{-1} c` could leave a small positive residual; recompute these
        // rare boundary rows on the exact CPU path.
        if !schur.is_finite() || schur <= 1e-12 || (scale > 0.0 && schur <= 1e-4 * scale) {
            out_row[0] = f64::NAN;
            out_row[1] = f64::NAN;
            out_row[2] = f64::NAN;
            if with_plrt {
                out_row[3] = 1.0;
            }
            if let Ok(mut guard) = boundary_rows.lock() {
                guard.push(idx);
            }
            return;
        }
        let num = prow[0] as f64;
        let beta_g = num / schur;
        let rwr = (cache.ypy - (num * num) / schur).max(0.0);
        let sigma2 = rwr / (cache.df as f64);
        let se_g = (sigma2 / schur).sqrt();
        let pval = if se_g.is_finite() && se_g > 0.0 && beta_g.is_finite() && cache.df > 0 {
            let t = beta_g / se_g;
            student_t_p_two_sided(t, cache.df as i32)
        } else {
            1.0
        };
        out_row[0] = beta_g;
        out_row[1] = se_g;
        out_row[2] = pval;
        if with_plrt {
            let ml = if rwr > 0.0 && rwr.is_finite() {
                let total_log = n_f * rwr.ln() + cache.log_det_v;
                c_ml - 0.5 * total_log
            } else {
                f64::NAN
            };
            let mut stat = if ml.is_finite() {
                2.0 * (ml - nullml_val)
            } else {
                0.0
            };
            if !stat.is_finite() || stat < 0.0 {
                stat = 0.0;
            }
            out_row[3] = chi2_sf_df1(stat);
        }
    };

    let mut exec = || {
        out[..rows * out_cols]
            .par_chunks_mut(out_cols)
            .enumerate()
            .for_each_init(
                || AssocScratch::new(p),
                |scr, (idx, out_row)| {
                    run_one(idx, out_row, scr);
                },
            );
    };
    if let Some(tp) = pool {
        tp.install(exec);
    } else if rows >= 256 {
        exec();
    } else {
        let mut scr = AssocScratch::new(p);
        for (idx, out_row) in out[..rows * out_cols].chunks_mut(out_cols).enumerate() {
            run_one(idx, out_row, &mut scr);
        }
    }
    boundary_rows.into_inner().unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
fn recompute_fvlmm_boundary_rows_cpu(
    chunk: &mut StreamingChunk,
    boundary_rows: &[usize],
    bytes_per_snp: usize,
    n_samples_full: usize,
    n: usize,
    p: usize,
    gm: PackedGeneticModel,
    sample_identity: bool,
    sample_subset_plan: Option<&SubsetDecodePlan>,
    dense_subset_pos: Option<&[isize]>,
    ut_flat: &[f32],
    cache: &FixedLambdaAssocCacheF32,
    out_cols: usize,
    proj_threads: usize,
    proj_pool: Option<&Arc<rayon::ThreadPool>>,
    assoc_threads: usize,
    assoc_pool: Option<&Arc<rayon::ThreadPool>>,
    nullml: Option<f64>,
) {
    let k = boundary_rows.len();
    if k == 0 {
        return;
    }
    let mut sub_indices = Vec::with_capacity(k);
    let mut sub_flip = Vec::with_capacity(k);
    let mut sub_maf = Vec::with_capacity(k);
    for &r in boundary_rows {
        sub_indices.push(chunk.indices[r]);
        sub_flip.push(chunk.flip[r]);
        sub_maf.push(chunk.maf[r]);
    }
    let mut g_tmp = vec![0.0_f32; k.saturating_mul(n)];
    decode_centered_block_packed_model_f32(
        &chunk.packed_block,
        bytes_per_snp,
        &sub_flip,
        &sub_maf,
        Some(&sub_indices),
        0,
        k,
        if sample_identity { n_samples_full } else { n },
        gm,
        sample_identity,
        sample_subset_plan,
        dense_subset_pos,
        &mut g_tmp,
    );
    let mut rot_tmp = vec![0.0_f32; k.saturating_mul(n)];
    rotate_snp_block_with_ut_blas(&g_tmp, k, n, ut_flat, &mut rot_tmp, proj_threads, proj_pool);
    let mut out_tmp = vec![0.0_f64; k.saturating_mul(out_cols)];
    assoc_fixed_lambda_rot_block_blas_f32(
        &rot_tmp,
        k,
        n,
        p,
        cache,
        &mut out_tmp,
        out_cols,
        assoc_threads,
        assoc_pool,
        nullml,
    );
    for (i, &r) in boundary_rows.iter().enumerate() {
        chunk.out_block[r * out_cols..(r + 1) * out_cols]
            .copy_from_slice(&out_tmp[i * out_cols..(i + 1) * out_cols]);
    }
}

#[pyfunction]
#[pyo3(signature = (s, xcov, y_rot, log10_lbd))]
pub fn fvlmm_assoc_prepare_cache_f32<'py>(
    _py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    log10_lbd: f64,
) -> PyResult<FvLmmAssocCache> {
    let s = s.as_slice()?;
    let xcov_arr = xcov.as_array();
    let y = y_rot.as_slice()?;

    let n = y.len();
    let (xc_n, p_cov) = (xcov_arr.shape()[0], xcov_arr.shape()[1]);
    if xc_n != n {
        return Err(PyRuntimeError::new_err("Xcov.n_rows must equal len(y_rot)"));
    }
    if s.len() != n {
        return Err(PyRuntimeError::new_err("len(S) must equal len(y_rot)"));
    }
    if n <= p_cov + 1 {
        return Err(PyRuntimeError::new_err("n must be > p_cov+1"));
    }

    let lbd = 10.0_f64.powf(log10_lbd);
    if !lbd.is_finite() || lbd <= 0.0 {
        return Err(PyRuntimeError::new_err("invalid log10_lbd"));
    }

    let xcov_slice_storage = crate::stats_common::array_standard_cow(&xcov);
    let xcov_slice: &[f64] = &*xcov_slice_storage;
    let p = p_cov;
    let cache = prepare_fixed_lambda_assoc_cache_f32(s, xcov_slice, y, n, p, lbd)?;
    Ok(FvLmmAssocCache {
        cache: Arc::new(cache),
        n,
        p,
        lbd,
    })
}

fn fvlmm_assoc_chunk_with_cache_impl<'py>(
    py: Python<'py>,
    cache: Arc<FixedLambdaAssocCacheF32>,
    n: usize,
    p: usize,
    g_rot_chunk: PyReadonlyArray2<'py, f32>,
    threads: usize,
    nullml: Option<f64>,
    profile_route: Option<&'static str>,
    prep_nanos: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let g_arr = g_rot_chunk.as_array();
    if g_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err("g_rot_chunk must be (m, n)"));
    }

    let with_plrt = nullml.is_some();
    let out_cols = if with_plrt { 4 } else { 3 };
    let m = g_arr.shape()[0];
    let out = PyArray2::<f64>::zeros(py, [m, out_cols], false).into_bound();
    let out_slice: &mut [f64] = unsafe {
        out.as_slice_mut()
            .map_err(|_| PyRuntimeError::new_err("out not contiguous"))?
    };

    let g_flat: Cow<[f32]> = match crate::stats_common::array_standard_slice(&g_rot_chunk) {
        Ok(slc) => Cow::Borrowed(slc),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&g_arr)),
    };
    let assoc_threads = stage_assoc_threads_or(threads, threads);
    let pool = get_cached_pool(assoc_threads)?;

    py.detach(move || {
        let total_t0 = Instant::now();
        let at0 = Instant::now();
        assoc_fixed_lambda_rot_block_blas_f32(
            &g_flat,
            m,
            n,
            p,
            cache.as_ref(),
            out_slice,
            out_cols,
            assoc_threads,
            pool.as_ref(),
            nullml,
        );
        if let Some(route) = profile_route {
            let assoc_nanos = elapsed_nanos_since(at0);
            let wall_nanos = elapsed_nanos_since(total_t0);
            maybe_emit_fvlmm_chunk_profile(
                route,
                m,
                n,
                p,
                prep_nanos,
                0,
                assoc_nanos,
                wall_nanos,
                threads,
                0,
                assoc_threads,
            );
        }
    });

    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (cache, g_rot_chunk, threads=0, nullml=None))]
pub fn fvlmm_assoc_chunk_with_cache_f32<'py>(
    py: Python<'py>,
    cache: PyRef<'py, FvLmmAssocCache>,
    g_rot_chunk: PyReadonlyArray2<'py, f32>,
    threads: usize,
    nullml: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    fvlmm_assoc_chunk_with_cache_impl(
        py,
        Arc::clone(&cache.cache),
        cache.n,
        cache.p,
        g_rot_chunk,
        threads,
        nullml,
        Some("rot_cache"),
        0,
    )
}

#[pyfunction]
#[pyo3(signature = (s, xcov, y_rot, log10_lbd, g_rot_chunk, threads=0, nullml=None))]
pub fn fvlmm_assoc_chunk_f32<'py>(
    py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    log10_lbd: f64,
    g_rot_chunk: PyReadonlyArray2<'py, f32>,
    threads: usize,
    nullml: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = s.as_slice()?;
    let xcov_arr = xcov.as_array();
    let y = y_rot.as_slice()?;

    let n = y.len();
    let (xc_n, p_cov) = (xcov_arr.shape()[0], xcov_arr.shape()[1]);
    if xc_n != n {
        return Err(PyRuntimeError::new_err("Xcov.n_rows must equal len(y_rot)"));
    }
    if s.len() != n {
        return Err(PyRuntimeError::new_err("len(S) must equal len(y_rot)"));
    }
    if n <= p_cov + 1 {
        return Err(PyRuntimeError::new_err("n must be > p_cov+1"));
    }

    let lbd = 10.0_f64.powf(log10_lbd);
    if !lbd.is_finite() || lbd <= 0.0 {
        return Err(PyRuntimeError::new_err("invalid log10_lbd"));
    }

    let xcov_slice_storage = crate::stats_common::array_standard_cow(&xcov);
    let xcov_slice: &[f64] = &*xcov_slice_storage;
    let p = p_cov;
    let prep_t0 = Instant::now();
    let cache = Arc::new(prepare_fixed_lambda_assoc_cache_f32(
        s, xcov_slice, y, n, p, lbd,
    )?);
    let prep_nanos = elapsed_nanos_since(prep_t0);
    fvlmm_assoc_chunk_with_cache_impl(
        py,
        cache,
        n,
        p,
        g_rot_chunk,
        threads,
        nullml,
        Some("rot_raw"),
        prep_nanos,
    )
}

fn fvlmm_assoc_chunk_from_snp_with_cache_impl<'py>(
    py: Python<'py>,
    cache: &FixedLambdaAssocCacheF32,
    n: usize,
    p: usize,
    snp_chunk: PyReadonlyArray2<'py, f32>,
    u_t: PyReadonlyArray2<'py, f32>,
    threads: usize,
    nullml: Option<f64>,
    rotate_block_rows: usize,
    profile_route: &'static str,
    prep_nanos: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let snp_arr = snp_chunk.as_array();
    let ut_arr = u_t.as_array();
    if snp_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err("snp_chunk must be (m, n)"));
    }
    if ut_arr.shape()[0] != n || ut_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err(
            "u_t must be (n, n) and row-major U^T",
        ));
    }

    let out_cols = if nullml.is_some() { 4 } else { 3 };
    let m = snp_arr.shape()[0];
    let out = PyArray2::<f64>::zeros(py, [m, out_cols], false).into_bound();
    let out_slice: &mut [f64] = unsafe {
        out.as_slice_mut()
            .map_err(|_| PyRuntimeError::new_err("out not contiguous"))?
    };

    let snp_flat: Cow<[f32]> = match crate::stats_common::array_standard_slice(&snp_chunk) {
        Ok(slc) => Cow::Borrowed(slc),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&snp_arr)),
    };
    let ut_flat: Cow<[f32]> = match crate::stats_common::array_standard_slice(&u_t) {
        Ok(slc) => Cow::Borrowed(slc),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&ut_arr)),
    };

    let proj_threads = stage_proj_threads_or(threads);
    let assoc_threads = stage_assoc_threads_or(threads, proj_threads);
    let proj_pool = get_cached_pool(proj_threads)?;
    let assoc_pool = get_cached_pool(assoc_threads)?;
    let block_rows = rotate_block_rows.max(1);
    let use_pipeline = !fvlmm_rotate_kernel_prefers_tiled()
        && use_rotate_finalize_pipeline(rotate_finalize_pipeline_default_for_backend(
            rust_sgemm_backend_tag(),
            assoc_rotate_prefers_rayon_rowmajor_f32_kernel(),
            block_rows,
            m,
            proj_threads,
            assoc_threads,
        ));

    py.detach(|| {
        let total_t0 = Instant::now();
        let proj_nanos = AtomicU64::new(0);
        let assoc_nanos = AtomicU64::new(0);
        run_rotate_finalize_double_buffer_f32(
            m,
            n,
            block_rows,
            use_pipeline,
            |start, rows, rot_block| {
                let snp_block = &snp_flat[start * n..(start + rows) * n];
                let pt0 = Instant::now();
                rotate_snp_block_with_ut_blas(
                    snp_block,
                    rows,
                    n,
                    &ut_flat,
                    rot_block,
                    proj_threads,
                    proj_pool.as_ref(),
                );
                record_elapsed_nanos(&proj_nanos, pt0);
            },
            |start, rows, rot_block| {
                let out_block = &mut out_slice[start * out_cols..(start + rows) * out_cols];
                let at0 = Instant::now();
                assoc_fixed_lambda_rot_block_blas_f32(
                    rot_block,
                    rows,
                    n,
                    p,
                    cache,
                    out_block,
                    out_cols,
                    assoc_threads,
                    assoc_pool.as_ref(),
                    nullml,
                );
                record_elapsed_nanos(&assoc_nanos, at0);
            },
        );
        maybe_emit_fvlmm_chunk_profile(
            profile_route,
            m,
            n,
            p,
            prep_nanos,
            proj_nanos.load(Ordering::Relaxed),
            assoc_nanos.load(Ordering::Relaxed),
            elapsed_nanos_since(total_t0),
            threads,
            proj_threads,
            assoc_threads,
        );
    });

    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (cache, snp_chunk, u_t, threads=0, nullml=None, rotate_block_rows=512))]
pub fn fvlmm_assoc_chunk_from_snp_with_cache_f32<'py>(
    py: Python<'py>,
    cache: PyRef<'py, FvLmmAssocCache>,
    snp_chunk: PyReadonlyArray2<'py, f32>,
    u_t: PyReadonlyArray2<'py, f32>,
    threads: usize,
    nullml: Option<f64>,
    rotate_block_rows: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cache_arc = Arc::clone(&cache.cache);
    let (n, p) = (cache.n, cache.p);
    drop(cache);
    fvlmm_assoc_chunk_from_snp_with_cache_impl(
        py,
        cache_arc.as_ref(),
        n,
        p,
        snp_chunk,
        u_t,
        threads,
        nullml,
        rotate_block_rows,
        "from_snp_cache",
        0,
    )
}

#[pyfunction]
#[pyo3(signature = (s, xcov, y_rot, log10_lbd, snp_chunk, u_t, threads=0, nullml=None, rotate_block_rows=512))]
pub fn fvlmm_assoc_chunk_from_snp_f32<'py>(
    py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    log10_lbd: f64,
    snp_chunk: PyReadonlyArray2<'py, f32>,
    u_t: PyReadonlyArray2<'py, f32>,
    threads: usize,
    nullml: Option<f64>,
    rotate_block_rows: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = s.as_slice()?;
    let xcov_arr = xcov.as_array();
    let y = y_rot.as_slice()?;
    let snp_arr = snp_chunk.as_array();
    let ut_arr = u_t.as_array();

    let n = y.len();
    let (xc_n, p_cov) = (xcov_arr.shape()[0], xcov_arr.shape()[1]);
    if xc_n != n {
        return Err(PyRuntimeError::new_err("Xcov.n_rows must equal len(y_rot)"));
    }
    if s.len() != n {
        return Err(PyRuntimeError::new_err("len(S) must equal len(y_rot)"));
    }
    if snp_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err("snp_chunk must be (m, n)"));
    }
    if ut_arr.shape()[0] != n || ut_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err(
            "u_t must be (n, n) and row-major U^T",
        ));
    }
    if n <= p_cov + 1 {
        return Err(PyRuntimeError::new_err("n must be > p_cov+1"));
    }

    let lbd = 10.0_f64.powf(log10_lbd);
    if !lbd.is_finite() || lbd <= 0.0 {
        return Err(PyRuntimeError::new_err("invalid log10_lbd"));
    }

    let xcov_slice_storage = crate::stats_common::array_standard_cow(&xcov);
    let xcov_slice: &[f64] = &*xcov_slice_storage;
    let prep_t0 = Instant::now();
    let cache = prepare_fixed_lambda_assoc_cache_f32(s, xcov_slice, y, n, p_cov, lbd)?;
    let prep_nanos = elapsed_nanos_since(prep_t0);
    fvlmm_assoc_chunk_from_snp_with_cache_impl(
        py,
        &cache,
        n,
        p_cov,
        snp_chunk,
        u_t,
        threads,
        nullml,
        rotate_block_rows,
        "from_snp_raw",
        prep_nanos,
    )
}

/// FvLMM association from raw SNP chunk (not pre-rotated) that writes TSV text directly.
///
/// Takes centered genotype `snp_chunk` (m × n) and eigenvector matrix `u_t` (n × n),
/// does rotate+assoc via double-buffer BLAS pipeline, and returns pre-formatted TSV
/// text. This eliminates the numpy output array allocation and Python-side formatting
/// overhead compared to `fvlmm_assoc_chunk_from_snp_f32`.
#[allow(dead_code)]
#[allow(dead_code)]
#[pyfunction]
#[pyo3(signature = (
    s, xcov, y_rot, log10_lbd, snp_chunk, u_t,
    chrom, pos, snp, allele0, allele1, maf, miss,
    threads=0, nullml=None, rotate_block_rows=512,
    progress_callback=None, progress_every=0
))]
pub fn fvlmm_assoc_chunk_from_snp_to_tsv_f32<'py>(
    py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    log10_lbd: f64,
    snp_chunk: PyReadonlyArray2<'py, f32>,
    u_t: PyReadonlyArray2<'py, f32>,
    chrom: Vec<String>,
    pos: Vec<i64>,
    snp: Vec<String>,
    allele0: Vec<String>,
    allele1: Vec<String>,
    maf: Vec<f32>,
    miss: Vec<f32>,
    threads: usize,
    nullml: Option<f64>,
    rotate_block_rows: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
) -> PyResult<(Vec<Vec<u8>>, usize)> {
    let s_slice = s.as_slice()?;
    let xcov_arr = xcov.as_array();
    let y = y_rot.as_slice()?;
    let snp_arr = snp_chunk.as_array();
    let ut_arr = u_t.as_array();

    let n = y.len();
    let (xc_n, p_cov) = (xcov_arr.shape()[0], xcov_arr.shape()[1]);
    if xc_n != n {
        return Err(PyRuntimeError::new_err("Xcov.n_rows must equal len(y_rot)"));
    }
    if s_slice.len() != n {
        return Err(PyRuntimeError::new_err("len(S) must equal len(y_rot)"));
    }
    if snp_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err("snp_chunk must be (m, n)"));
    }
    if ut_arr.shape()[0] != n || ut_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err(
            "u_t must be (n, n) and row-major U^T",
        ));
    }
    if n <= p_cov + 1 {
        return Err(PyRuntimeError::new_err("n must be > p_cov+1"));
    }

    let lbd = 10.0_f64.powf(log10_lbd);
    if !lbd.is_finite() || lbd <= 0.0 {
        return Err(PyRuntimeError::new_err("invalid log10_lbd"));
    }

    let m = snp_arr.shape()[0];
    if m == 0 {
        return Ok((Vec::new(), 0));
    }
    if chrom.len() != m
        || pos.len() != m
        || snp.len() != m
        || allele0.len() != m
        || allele1.len() != m
        || maf.len() != m
        || miss.len() != m
    {
        return Err(PyRuntimeError::new_err(
            "TSV metadata length mismatch with snp_chunk rows",
        ));
    }

    let with_plrt = nullml.is_some();
    let out_cols = if with_plrt { 4 } else { 3 };

    let xcov_slice_storage = crate::stats_common::array_standard_cow(&xcov);
    let xcov_slice: &[f64] = &*xcov_slice_storage;
    let snp_flat: Cow<[f32]> = match crate::stats_common::array_standard_slice(&snp_chunk) {
        Ok(slc) => Cow::Borrowed(slc),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&snp_arr)),
    };
    let ut_flat: Cow<[f32]> = match crate::stats_common::array_standard_slice(&u_t) {
        Ok(slc) => Cow::Borrowed(slc),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&ut_arr)),
    };
    let p = p_cov;
    let cache = prepare_fixed_lambda_assoc_cache_f32(s_slice, xcov_slice, y, n, p, lbd)?;
    let proj_threads = stage_proj_threads_or(threads);
    let assoc_threads = stage_assoc_threads_or(threads, proj_threads);
    let proj_pool = get_cached_pool(proj_threads)?;
    let assoc_pool = get_cached_pool(assoc_threads)?;
    let block_rows = rotate_block_rows.max(1);
    let use_pipeline = !fvlmm_rotate_kernel_prefers_tiled()
        && use_rotate_finalize_pipeline(rotate_finalize_pipeline_default_for_backend(
            rust_sgemm_backend_tag(),
            assoc_rotate_prefers_rayon_rowmajor_f32_kernel(),
            block_rows,
            m,
            proj_threads,
            assoc_threads,
        ));

    let progress_block = if progress_every == 0 {
        m.max(1)
    } else {
        progress_every.max(1)
    };

    // Owned copies for 'static lifetime in py.detach
    let chrom_owned = chrom.clone();
    let pos_owned = pos.clone();
    let snp_owned = snp.clone();
    let allele0_owned = allele0.clone();
    let allele1_owned = allele1.clone();
    let maf_owned = maf.clone();
    let miss_owned = miss.clone();

    py.detach(move || {
        let mut out_block = vec![0.0_f64; block_rows * out_cols];
        let mut text_buf = String::with_capacity(block_rows * 128);
        let mut blocks: Vec<Vec<u8>> = Vec::with_capacity(m.div_ceil(block_rows));
        let mut next_progress_emit = progress_block.min(m).max(1);
        let mut done = 0usize;

        run_rotate_finalize_double_buffer_f32(
            m,
            n,
            block_rows,
            use_pipeline,
            |start, rows, rot_block| {
                let snp_block = &snp_flat[start * n..(start + rows) * n];
                rotate_snp_block_with_ut_blas(
                    snp_block,
                    rows,
                    n,
                    &ut_flat,
                    rot_block,
                    proj_threads,
                    proj_pool.as_ref(),
                );
            },
            |start, rows, rot_block| {
                let out_sub = &mut out_block[..rows * out_cols];
                assoc_fixed_lambda_rot_block_blas_f32(
                    rot_block,
                    rows,
                    n,
                    p,
                    &cache,
                    out_sub,
                    out_cols,
                    assoc_threads,
                    assoc_pool.as_ref(),
                    nullml,
                );

                text_buf.clear();
                append_assoc_block_from_arrays(
                    &mut text_buf,
                    AssocResultLayout::ResultCols {
                        schema: if with_plrt {
                            AssocResultCols::Plrt4
                        } else {
                            AssocResultCols::Basic3
                        },
                        row_stride: out_cols,
                    },
                    "add",
                    AssocArraysBlock {
                        chrom: &chrom_owned[start..start + rows],
                        pos: &pos_owned[start..start + rows],
                        snp: &snp_owned[start..start + rows],
                        allele0: &allele0_owned[start..start + rows],
                        allele1: &allele1_owned[start..start + rows],
                        maf: &maf_owned[start..start + rows],
                        miss: AssocMissBlock::Rate(&miss_owned[start..start + rows]),
                    },
                    &out_sub[..rows * out_cols],
                )
                .expect("FvLMM chunk TSV formatting should be length-consistent");
                blocks.push(std::mem::take(&mut text_buf).into_bytes());
                done = start + rows;

                if progress_every > 0 && done >= next_progress_emit {
                    if let Some(ref cb) = progress_callback {
                        let _ = Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            cb.call1(py2, (done.min(m), m))?;
                            Ok(())
                        });
                    }
                    next_progress_emit = (done / progress_block + 1)
                        .saturating_mul(progress_block)
                        .min(m);
                }
            },
        );

        if let Some(ref cb) = progress_callback {
            if done >= m {
                let _ = Python::attach(|py2| -> PyResult<()> {
                    py2.check_signals()?;
                    cb.call1(py2, (m, m))?;
                    Ok(())
                });
            }
        }
        Ok((blocks, m))
    })
}

/// This eliminates the Python chunk loop and ThreadPoolExecutor overhead for FvLMM.
#[pyfunction]
#[pyo3(signature = (
    bed_prefix,
    out_tsv,
    s, xcov, y_rot, log10_lbd, u_t,
    maf_thr, miss_thr, het_thr,
    genetic_model = "add",
    snps_only = false,
    sample_ids = None,
    row_indices = None,
    row_flip = None,
    row_missing = None,
    row_maf = None,
    threads = 0,
    nullml = None,
    rotate_block_rows = 512,
    progress_callback = None,
    progress_every = 0,
    mmap_window_mb = None,
    bimranges = None,
))]
pub fn fvlmm_assoc_bed_to_tsv_f32<'py>(
    py: Python<'py>,
    bed_prefix: &str,
    out_tsv: &str,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    log10_lbd: f64,
    u_t: PyReadonlyArray2<'py, f32>,
    maf_thr: f32,
    miss_thr: f32,
    het_thr: f32,
    genetic_model: &str,
    snps_only: bool,
    sample_ids: Option<Vec<String>>,
    row_indices: Option<PyReadonlyArray1<'py, i64>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_missing: Option<PyReadonlyArray1<'py, f32>>,
    row_maf: Option<PyReadonlyArray1<'py, f32>>,
    threads: usize,
    nullml: Option<f64>,
    rotate_block_rows: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    mmap_window_mb: Option<usize>,
    bimranges: Option<Vec<(String, i64, i64)>>,
) -> PyResult<(usize, f64, f64)> {
    let s_slice = s.as_slice()?;
    let xcov_arr = xcov.as_array();
    let y = y_rot.as_slice()?;
    let ut_arr = u_t.as_array();

    let n = y.len();
    let p = xcov_arr.shape()[1];
    if xcov_arr.shape()[0] != n {
        return Err(PyRuntimeError::new_err("Xcov.n_rows must equal len(y_rot)"));
    }
    if s_slice.len() != n {
        return Err(PyRuntimeError::new_err("len(S) must equal len(y_rot)"));
    }
    if ut_arr.shape()[0] != n || ut_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err("u_t must be (n, n) row-major U^T"));
    }
    if n <= p + 1 {
        return Err(PyRuntimeError::new_err("n must be > p+1"));
    }

    let lbd = 10.0_f64.powf(log10_lbd);
    if !lbd.is_finite() || lbd <= 0.0 {
        return Err(PyRuntimeError::new_err("invalid log10_lbd"));
    }

    let gm = PackedGeneticModel::parse(genetic_model)?;
    let with_plrt = nullml.is_some();
    let out_cols = if with_plrt { 4 } else { 3 };

    let xcov_slice_storage = crate::stats_common::array_standard_cow(&xcov);
    let xcov_slice: &[f64] = &*xcov_slice_storage;
    let ut_flat: Cow<[f32]> = match crate::stats_common::array_standard_slice(&u_t) {
        Ok(slc) => Cow::Borrowed(slc),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&ut_arr)),
    };
    let prepared_row_indices = match row_indices {
        Some(arr) => Some(
            arr.as_slice()
                .map_err(|_| PyRuntimeError::new_err("row_indices must be contiguous int64"))?
                .to_vec(),
        ),
        None => None,
    };
    let prepared_row_flip = match row_flip {
        Some(arr) => Some(
            arr.as_slice()
                .map_err(|_| PyRuntimeError::new_err("row_flip must be contiguous bool"))?
                .to_vec(),
        ),
        None => None,
    };
    let prepared_row_missing = match row_missing {
        Some(arr) => Some(
            arr.as_slice()
                .map_err(|_| PyRuntimeError::new_err("row_missing must be contiguous float32"))?
                .to_vec(),
        ),
        None => None,
    };
    let prepared_row_maf = match row_maf {
        Some(arr) => Some(
            arr.as_slice()
                .map_err(|_| PyRuntimeError::new_err("row_maf must be contiguous float32"))?
                .to_vec(),
        ),
        None => None,
    };
    let prepared_meta_input = match (
        prepared_row_indices,
        prepared_row_flip,
        prepared_row_missing,
        prepared_row_maf,
    ) {
        (None, None, None, None) => None,
        (Some(row_idx), Some(row_flip_vec), Some(row_missing_vec), Some(row_maf_vec)) => {
            let m = row_idx.len();
            if row_flip_vec.len() != m || row_missing_vec.len() != m || row_maf_vec.len() != m {
                return Err(PyRuntimeError::new_err(format!(
                    "prepared row metadata length mismatch: row_indices={m}, row_flip={}, row_missing={}, row_maf={}",
                    row_flip_vec.len(),
                    row_missing_vec.len(),
                    row_maf_vec.len(),
                )));
            }
            Some((row_idx, row_flip_vec, row_missing_vec, row_maf_vec))
        }
        _ => {
            return Err(PyRuntimeError::new_err(
                "prepared row metadata must provide all or none of: row_indices, row_flip, row_missing, row_maf",
            ))
        }
    };

    let bimranges = gfcore::normalize_bimranges(bimranges).map_err(PyRuntimeError::new_err)?;
    if !bimranges.is_empty() && prepared_meta_input.is_some() {
        return Err(PyRuntimeError::new_err(
            "bimranges cannot be combined with prepared row metadata",
        ));
    }
    let bed_prefix_owned = bed_prefix.to_string();
    let out_tsv_owned = out_tsv.to_string();

    let (rows_written, pve, log_det_v) = py
        .detach(move || -> Result<(usize, f64, f64), String> {
            // ============================================================
            // Setup: mmap BED, parse FAM/BIM, build sample index mapping
            // ============================================================
            let full_samples = gfcore::read_fam(&bed_prefix_owned)?;
            let n_samples_full = full_samples.len();
            if n_samples_full == 0 {
                return Err("no samples in PLINK FAM".to_string());
            }

            let sample_idx: Vec<usize> = match &sample_ids {
                Some(ids) => {
                    let id_to_idx: std::collections::HashMap<&str, usize> = full_samples
                        .iter()
                        .enumerate()
                        .map(|(i, name)| (name.as_str(), i))
                        .collect();
                    ids.iter()
                        .map(|sid| {
                            id_to_idx
                                .get(sid.as_str())
                                .copied()
                                .ok_or_else(|| format!("sample '{sid}' not found in PLINK FAM"))
                        })
                        .collect::<Result<Vec<usize>, String>>()?
                }
                None => (0..n_samples_full).collect(),
            };
            if sample_idx.len() != n {
                return Err(format!(
                    "sample_ids length {} != len(y_rot) {}",
                    sample_idx.len(),
                    n
                ));
            }

            let bytes_per_snp = (n_samples_full + 3) / 4;
            if bytes_per_snp == 0 {
                return Err("bytes_per_snp is zero".to_string());
            }
            // Route PGEN inputs (and optional BED pread mode) through
            // PackedBedSourceReader so both disk streaming and -pg resident
            // preload use the unified Rust double-buffered pipeline.
            let pgen_source = crate::pgen::path_uses_pgen(&bed_prefix_owned);
            let use_pread_bed = pgen_source || fvlmm_bed_pread_enabled();
            let mut bed_window = if !use_pread_bed {
                let window_mb = mmap_window_mb.filter(|&v| v > 0).unwrap_or(64);
                Some(WindowedBedMatrix::open(&bed_prefix_owned, window_mb)?)
            } else {
                None
            };
            let mut packed_reader = if use_pread_bed {
                Some(PackedBedSourceReader::open(
                    &bed_prefix_owned,
                    n_samples_full,
                )?)
            } else {
                None
            };
            let n_snps = if let Some(reader) = packed_reader.as_ref() {
                reader.n_snps()
            } else if let Some(window) = bed_window.as_ref() {
                window.n_source_snps()
            } else {
                return Err("internal error: missing BED source".to_string());
            };
            let mut bim_reader = BimChunkReader::open(&bed_prefix_owned)?;
            let prepared_meta: Option<(Vec<usize>, Vec<bool>, Vec<f32>, Vec<usize>)> =
                match prepared_meta_input.as_ref() {
                    None => None,
                    Some((row_idx64, row_flip_vec, row_missing_vec, row_maf_vec)) => {
                        let source_rows = parse_index_vec_i64_result(
                            row_idx64.as_slice(),
                            n_snps,
                            "row_indices",
                        )?;
                        let mut prev_src: Option<usize> = None;
                        for &src_row in source_rows.iter() {
                            if let Some(prev) = prev_src {
                                if src_row < prev {
                                    return Err(
                                        "prepared row_indices must be sorted in ascending BED order"
                                            .to_string(),
                                    );
                                }
                            }
                            prev_src = Some(src_row);
                        }
                        let miss_counts: Vec<usize> = row_missing_vec
                            .iter()
                            .map(|&v| missing_count_from_rate(v, n))
                            .collect();
                        Some((
                            source_rows,
                            row_flip_vec.clone(),
                            row_maf_vec.clone(),
                            miss_counts,
                        ))
                    }
                };
            let total_scan_units = prepared_meta
                .as_ref()
                .map(|(source_rows, _, _, _)| source_rows.len())
                .unwrap_or(n_snps);

            let decode_plan = AdditiveDecodePlan::from_sample_indices(n_samples_full, &sample_idx);
            let sample_identity = decode_plan.sample_identity();
            let use_selected = !sample_identity;
            let selected_excluded_sample_indices = decode_plan.selected_excluded_sample_indices();

            // ============================================================
            // Build assoc cache and thread pools (once, upfront)
            // ============================================================
            let cache = prepare_fixed_lambda_assoc_cache_f32(s_slice, xcov_slice, y, n, p, lbd)
                .map_err(|e| format!("{e}"))?;
            let y_sq = y.iter().map(|&yi| yi * yi).sum::<f64>();
            let pve_out = if y_sq > 0.0 {
                (1.0 - cache.ypy / y_sq).clamp(0.0, 1.0)
            } else {
                f64::NAN
            };
            let log_det_v_out = cache.log_det_v;

            let proj_threads = stage_proj_threads_or(threads);
            let assoc_threads = stage_assoc_threads_or(threads, proj_threads);
            let proj_pool = get_cached_pool(proj_threads).map_err(|e| format!("{e}"))?;
            let assoc_pool = get_cached_pool(assoc_threads).map_err(|e| format!("{e}"))?;
            let sample_subset_plan = decode_plan.subset_decode_plan();
            let dense_subset_pos = decode_plan.dense_subset_pos();
            let stage_timing = fvlmm_bed_stage_timing_enabled();
            let stage_total_t0 = Instant::now();
            let stage_decode_nanos = AtomicU64::new(0);
            let stage_prod_bed_io_nanos = AtomicU64::new(0);
            let stage_prod_bim_io_nanos = AtomicU64::new(0);
            let stage_prod_bim_fields_nanos = AtomicU64::new(0);
            let stage_prod_bim_alloc_nanos = AtomicU64::new(0);
            let stage_prod_qc_nanos = AtomicU64::new(0);
            let stage_prod_collect_nanos = AtomicU64::new(0);
            let stage_prod_decode_pack_nanos = AtomicU64::new(0);
            let stage_prod_chunks = AtomicU64::new(0);
            let stage_projection_nanos = AtomicU64::new(0);
            let stage_proj_lut_nanos = AtomicU64::new(0);
            let stage_proj_submit_nanos = AtomicU64::new(0);
            let stage_proj_wait_nanos = AtomicU64::new(0);
            let stage_proj_fallback_nanos = AtomicU64::new(0);
            let stage_association_nanos = AtomicU64::new(0);
            let stage_tsv_nanos = AtomicU64::new(0);
            let bed_source_mode = if pgen_source {
                "pgen"
            } else if use_pread_bed {
                "pread"
            } else {
                "windowed-mmap"
            };

            let scan_chunk_snps = rotate_block_rows.max(1).min(total_scan_units.max(1));
            let gpu_fused: Option<(Arc<Bed2BitGpuContext>, Bed2BitRhsMatrix, Bed2BitRhsMatrix)> =
                if gm == PackedGeneticModel::Add {
                    Bed2BitGpuContext::maybe_for_workload(
                        total_scan_units,
                        n_samples_full,
                        sample_idx.len().max(1),
                    )?
                    .and_then(|ctx| {
                        let backend = ctx.backend_tag().to_string();
                        match prepare_fvlmm_gpu_fused_state(
                            ctx,
                            &ut_flat,
                            n_samples_full,
                            sample_identity,
                            &sample_idx,
                            p,
                            &cache,
                        ) {
                            Ok(state) => Some(state),
                            Err(reason) => {
                                crate::bed2bit_gpu::emit_gpu_fallback_warning(
                                    "FvLMM",
                                    &backend,
                                    &reason,
                                );
                                None
                            }
                        }
                    })
                } else {
                    None
                };
            let use_gpu_rot = gpu_fused.is_some();
            let gpu_backend_base = gpu_fused
                .as_ref()
                .map(|(ctx, _, _)| format!("{}:fused", ctx.backend_tag()));
            let mut gpu_ok_chunks: u64 = 0;
            let mut gpu_fallback_chunks: u64 = 0;

            // ============================================================
            // TSV writer
            // ============================================================
            let output_schema = if with_plrt {
                AssocResultCols::Plrt4
            } else {
                AssocResultCols::Basic3
            };
            let writer = AsyncFvLmmTsvWriter::with_config(
                &out_tsv_owned,
                scan_chunk_snps,
                n,
                output_schema,
                threads,
                use_gpu_rot,
                stage_timing,
            )?;

            // ============================================================
            // Double-buffer pipeline: count+decode (bg) || rotate+assoc+write (main)
            // Uses generic pipeline from src/io/pipeline.rs.
            // ============================================================
            let mut total_rows = 0usize;
            let output_row_limit = gwas_max_output_rows_env();
            let mut written_total = 0usize;

            let progress_block = if progress_every == 0 {
                0usize
            } else {
                progress_every.max(1)
            };
            let mut next_progress_emit = if progress_block > 0 {
                progress_block.min(total_scan_units).max(1)
            } else {
                0
            };
            let mut rel_row_indices: Vec<usize> = Vec::with_capacity(scan_chunk_snps);
            let mut raw_bim_chunk = gfcore::RawBimChunk::default();
            let mut kept_bim_spans: Vec<(
                usize,
                i32,
                (usize, usize),
                (usize, usize),
                (usize, usize),
                (usize, usize),
            )> = Vec::new();

            // --- Producer: count (rayon) + filter + metadata + decode ---
            let pgen_sample_selection = if sample_identity {
                crate::pgen::GenotypeSampleSelection::all()
            } else if let Some(excl) = selected_excluded_sample_indices {
                crate::pgen::GenotypeSampleSelection::from_selected_and_excluded(&sample_idx, excl)
            } else {
                crate::pgen::GenotypeSampleSelection::include(&sample_idx)
            };
            let mut pgen_stats: Vec<crate::pgen::GenotypeRowStats> = if pgen_source {
                vec![crate::pgen::GenotypeRowStats::default(); scan_chunk_snps]
            } else {
                Vec::new()
            };
            let mut pgen_keep: Vec<bool> = if pgen_source {
                vec![false; scan_chunk_snps]
            } else {
                Vec::new()
            };
            let mut chunk_start = 0usize;
            let mut matched_range_rows = false;
            let producer_err = Arc::new(OnceLock::<String>::new());
            let producer_err_bg = Arc::clone(&producer_err);
            let producer = |chunk: &mut StreamingChunk| -> bool {
                chunk.clear();
                if chunk_start >= total_scan_units {
                    return false;
                }
                let decode_t0 = stage_timing.then(Instant::now);
                let nominal_chunk_end = (chunk_start + scan_chunk_snps).min(total_scan_units);
                let chunk_end = if use_pread_bed {
                    prepared_meta
                        .as_ref()
                        .map(|(source_rows, _, _, _)| {
                            fvlmm_prepared_scan_chunk_end(
                                source_rows,
                                chunk_start,
                                nominal_chunk_end,
                                scan_chunk_snps,
                            )
                        })
                        .unwrap_or(nominal_chunk_end)
                } else {
                    nominal_chunk_end
                };
                let prepared_batch = prepared_meta.as_ref().map(
                    |(source_rows, row_flip_all, row_maf_all, miss_count_all)| {
                        (
                            &source_rows[chunk_start..chunk_end],
                            &row_flip_all[chunk_start..chunk_end],
                            &row_maf_all[chunk_start..chunk_end],
                            &miss_count_all[chunk_start..chunk_end],
                        )
                    },
                );
                let prepared_src_start = prepared_batch
                    .as_ref()
                    .and_then(|(source_rows, _, _, _)| source_rows.first().copied());
                let prepared_uses_window = prepared_batch.is_some() && bed_window.is_some();
                if prepared_batch
                    .as_ref()
                    .is_some_and(|(source_rows, _, _, _)| source_rows.is_empty())
                {
                    chunk.scanned_to = chunk_end;
                    chunk_start = chunk_end;
                    return chunk_start < total_scan_units;
                }
                let ranged_sites = if bimranges.is_empty() {
                    None
                } else {
                    let bim_t0 = stage_timing.then(Instant::now);
                    let sites = match bim_reader.read_range_filtered(
                        chunk_start,
                        chunk_end,
                        |_, chrom, pos| {
                            Ok(if gfcore::site_matches_bimranges(chrom, pos, &bimranges) {
                                BimRangeSelection::Keep
                            } else {
                                BimRangeSelection::Skip
                            })
                        },
                    ) {
                        Ok((sites, _)) => sites,
                        Err(e) => {
                            let _ = producer_err_bg.set(e);
                            return false;
                        }
                    };
                    if let Some(t0) = bim_t0 {
                        record_elapsed_nanos(&stage_prod_bim_fields_nanos, t0);
                    }
                    if sites.is_empty() {
                        chunk.scanned_to = chunk_end;
                        chunk_start = chunk_end;
                        if let Some(t0) = decode_t0 {
                            record_elapsed_nanos(&stage_decode_nanos, t0);
                            stage_prod_chunks.fetch_add(1, Ordering::Relaxed);
                        }
                        return chunk_start < total_scan_units;
                    }
                    matched_range_rows = true;
                    Some(sites)
                };
                let (source_start, source_end) = if let Some(sites) = ranged_sites.as_ref() {
                    (sites[0].0, sites[sites.len() - 1].0 + 1)
                } else if let Some((rows, _, _, _)) = prepared_batch.as_ref() {
                    (rows[0], rows[rows.len() - 1] + 1)
                } else {
                    (chunk_start, chunk_end)
                };
                let mut ranged_sites = ranged_sites;
                let mut sparse_ranged_sites: Option<Vec<gfcore::SiteInfo>> = None;
                let mut pread_packed_len = 0usize;
                let mut used_fused_pgen_qc = false;
                let bed_io_t0 = stage_timing.then(Instant::now);
                let window_packed: Option<&[u8]> = if use_pread_bed {
                    let reader = match packed_reader.as_mut() {
                        Some(reader) => reader,
                        None => {
                            let _ = producer_err_bg.set(
                                "internal error: missing packed BED source reader".to_string(),
                            );
                            return false;
                        }
                    };
                    if pgen_source && ranged_sites.is_some() {
                        let sites = ranged_sites.as_ref().expect("checked is_some");
                        let matched_rows: Vec<usize> = sites.iter().map(|(row, _)| *row).collect();
                        let byte_len = matched_rows.len().saturating_mul(bytes_per_snp);
                        if chunk.packed_block.len() < byte_len {
                            chunk.packed_block.resize(byte_len, 0);
                        }
                        if let Err(e) = reader.read_source_rows_sparse(
                            matched_rows.as_slice(),
                            &mut chunk.packed_block[..byte_len],
                        ) {
                            let _ = producer_err_bg.set(e);
                            return false;
                        }
                        sparse_ranged_sites = ranged_sites
                            .take()
                            .map(|v| v.into_iter().map(|(_, s)| s).collect());
                        pread_packed_len = byte_len;
                        None
                    } else if pgen_source && ranged_sites.is_none() && prepared_batch.is_none() {
                        let rows = source_end.saturating_sub(source_start);
                        let byte_len = rows.saturating_mul(bytes_per_snp);
                        if chunk.packed_block.len() < byte_len {
                            chunk.packed_block.resize(byte_len, 0);
                        }
                        match reader.read_source_block_with_qc(
                            source_start,
                            rows,
                            pgen_sample_selection,
                            &mut chunk.packed_block[..byte_len],
                            &mut pgen_stats[..rows],
                            &mut pgen_keep[..rows],
                            &|_, stats| {
                                evaluate_packed_snp_qc(
                                    stats.missing_count,
                                    stats.heterozygote_count,
                                    stats.homozygous_alt_count,
                                    n,
                                    maf_thr,
                                    miss_thr,
                                    het_thr,
                                )
                                .keep
                            },
                        ) {
                            Ok(got) if got == rows => {
                                pread_packed_len = byte_len;
                                used_fused_pgen_qc = true;
                                None
                            }
                            Ok(got) => {
                                let _ = producer_err_bg.set(format!(
                                    "PGEN fused QC read returned {got} rows, expected {rows} at source row {source_start}"
                                ));
                                return false;
                            }
                            Err(e) => {
                                let _ = producer_err_bg.set(e);
                                return false;
                            }
                        }
                    } else {
                        match fvlmm_read_packed_source_block(
                            reader,
                            source_start,
                            source_end,
                            &mut chunk.packed_block,
                        ) {
                            Ok(slice) => {
                                pread_packed_len = slice.len();
                                None
                            }
                            Err(e) => {
                                let _ = producer_err_bg.set(e);
                                return false;
                            }
                        }
                    }
                } else if let Some((source_rows, _, _, _)) = prepared_batch.as_ref() {
                    let Some(window) = bed_window.as_mut() else {
                        let _ = producer_err_bg
                            .set("internal error: missing windowed BED reader".to_string());
                        return false;
                    };
                    match window.prepare_source_rows(source_rows, &mut rel_row_indices) {
                        Ok(slice) => Some(slice),
                        Err(e) => {
                            let _ = producer_err_bg.set(e);
                            return false;
                        }
                    }
                } else {
                    let Some(window) = bed_window.as_mut() else {
                        let _ = producer_err_bg
                            .set("internal error: missing windowed BED reader".to_string());
                        return false;
                    };
                    match window.read_source_range(source_start, source_end) {
                        Ok(slice) => Some(slice),
                        Err(e) => {
                            let _ = producer_err_bg.set(e);
                            return false;
                        }
                    }
                };
                if let Some(t0) = bed_io_t0 {
                    record_elapsed_nanos(&stage_prod_bed_io_nanos, t0);
                }
                if sparse_ranged_sites.is_none()
                    && ranged_sites.is_none()
                    && prepared_batch.is_none()
                {
                    // Fast default path: run QC on packed BED bytes first, then read raw BIM
                    // bytes and materialize String metadata only for rows passing QC + snps_only.
                    let n_chunk_rows = chunk_end.saturating_sub(chunk_start);
                    let qc_t0 = stage_timing.then(Instant::now);
                    let counts: Vec<Option<SnpCounts>> = if used_fused_pgen_qc {
                        (0..n_chunk_rows)
                            .map(|offset| {
                                if !pgen_keep[offset] {
                                    return None;
                                }
                                let stats = pgen_stats[offset];
                                let qc = evaluate_packed_snp_qc(
                                    stats.missing_count,
                                    stats.heterozygote_count,
                                    stats.homozygous_alt_count,
                                    n,
                                    maf_thr,
                                    miss_thr,
                                    het_thr,
                                );
                                if !qc.keep {
                                    return None;
                                }
                                Some(SnpCounts {
                                    flip: qc.row_flip,
                                    maf: qc.alt_freq,
                                    miss_rate: qc.missing_rate,
                                    missing_count: qc.missing_count,
                                    lut4: centered_additive_lut_from_counts_f32(
                                        n,
                                        qc.missing_count,
                                        qc.het_count,
                                        qc.hom_alt_count,
                                        qc.row_flip,
                                        qc.alt_freq,
                                    ),
                                })
                            })
                            .collect()
                    } else {
                        let qc_packed: &[u8] =
                            window_packed.unwrap_or(&chunk.packed_block[..pread_packed_len]);
                        (0..n_chunk_rows)
                            .into_par_iter()
                            .map(|offset| {
                                let row = &qc_packed
                                    [offset * bytes_per_snp..(offset + 1) * bytes_per_snp];
                                let qc = evaluate_packed_bed_row_qc(
                                    row,
                                    n_samples_full,
                                    if use_selected {
                                        Some(sample_idx.as_slice())
                                    } else {
                                        None
                                    },
                                    if use_selected {
                                        selected_excluded_sample_indices
                                    } else {
                                        None
                                    },
                                    n,
                                    maf_thr,
                                    miss_thr,
                                    het_thr,
                                );
                                if !qc.keep {
                                    return None;
                                }
                                Some(SnpCounts {
                                    flip: qc.row_flip,
                                    maf: qc.alt_freq,
                                    miss_rate: qc.missing_rate,
                                    missing_count: qc.missing_count,
                                    lut4: centered_additive_lut_from_counts_f32(
                                        n,
                                        qc.missing_count,
                                        qc.het_count,
                                        qc.hom_alt_count,
                                        qc.row_flip,
                                        qc.alt_freq,
                                    ),
                                })
                            })
                            .collect()
                    };
                    if let Some(t0) = qc_t0 {
                        record_elapsed_nanos(&stage_prod_qc_nanos, t0);
                    }

                    let bim_io_t0 = stage_timing.then(Instant::now);
                    if let Err(e) =
                        bim_reader.read_raw_range(chunk_start, chunk_end, &mut raw_bim_chunk)
                    {
                        let _ = producer_err_bg.set(e);
                        return false;
                    }
                    if let Some(t0) = bim_io_t0 {
                        record_elapsed_nanos(&stage_prod_bim_io_nanos, t0);
                    }

                    let parse_res = if stage_timing {
                        kept_bim_spans.clear();
                        let base_ptr = raw_bim_chunk.data.as_ptr() as usize;
                        let span_of = |s: &str| -> (usize, usize) {
                            let ptr = s.as_ptr() as usize;
                            debug_assert!(
                                ptr >= base_ptr
                                    && ptr.saturating_add(s.len())
                                        <= base_ptr.saturating_add(raw_bim_chunk.data.len())
                            );
                            let st = ptr - base_ptr;
                            (st, st + s.len())
                        };
                        let bim_fields_t0 = Instant::now();
                        let res = bim_reader.parse_raw_chunk_masked_with(
                            &raw_bim_chunk,
                            |offset| counts[offset].is_some(),
                            |offset, chrom, pos, snp, a0, a1| {
                                if counts[offset].is_none() {
                                    return;
                                }
                                if snps_only
                                    && (!is_simple_snp_allele(a0) || !is_simple_snp_allele(a1))
                                {
                                    return;
                                }
                                kept_bim_spans.push((
                                    offset,
                                    pos,
                                    span_of(chrom),
                                    span_of(snp),
                                    span_of(a0),
                                    span_of(a1),
                                ));
                            },
                        );
                        record_elapsed_nanos(&stage_prod_bim_fields_nanos, bim_fields_t0);
                        if res.is_ok() {
                            let bim_alloc_t0 = Instant::now();
                            let raw_bytes = raw_bim_chunk.data.as_slice();
                            for &(offset, pos, c_sp, s_sp, a0_sp, a1_sp) in &kept_bim_spans {
                                let Some(cnts) = counts[offset].as_ref() else {
                                    continue;
                                };
                                // SAFETY: slices came from UTF-8 validated `&str` in phase 1.
                                let chrom = unsafe {
                                    std::str::from_utf8_unchecked(&raw_bytes[c_sp.0..c_sp.1])
                                };
                                let snp = unsafe {
                                    std::str::from_utf8_unchecked(&raw_bytes[s_sp.0..s_sp.1])
                                };
                                let a0 = unsafe {
                                    std::str::from_utf8_unchecked(&raw_bytes[a0_sp.0..a0_sp.1])
                                };
                                let a1 = unsafe {
                                    std::str::from_utf8_unchecked(&raw_bytes[a1_sp.0..a1_sp.1])
                                };
                                let snp_name = resolve_snp_name(snp, chrom, pos);
                                chunk.indices.push(offset);
                                chunk.flip.push(cnts.flip);
                                chunk.maf.push(cnts.maf);
                                chunk.miss_rate.push(cnts.miss_rate);
                                if use_gpu_rot {
                                    chunk.lut4.extend_from_slice(&cnts.lut4);
                                }
                                chunk.miss_block[chunk.rows] = cnts.missing_count;
                                chunk.chrom.push(chrom.to_owned());
                                chunk.pos.push(pos as i64);
                                chunk.snp.push(snp_name);
                                chunk.a0.push(a0.to_owned());
                                chunk.a1.push(a1.to_owned());
                                chunk.rows += 1;
                            }
                            record_elapsed_nanos(&stage_prod_bim_alloc_nanos, bim_alloc_t0);
                        }
                        res
                    } else {
                        bim_reader.parse_raw_chunk_masked_with(
                            &raw_bim_chunk,
                            |offset| counts[offset].is_some(),
                            |offset, chrom, pos, snp, a0, a1| {
                                let Some(cnts) = counts[offset].as_ref() else {
                                    return;
                                };
                                if snps_only
                                    && (!is_simple_snp_allele(a0) || !is_simple_snp_allele(a1))
                                {
                                    return;
                                }
                                let snp_name = resolve_snp_name(snp, chrom, pos);
                                chunk.indices.push(offset);
                                chunk.flip.push(cnts.flip);
                                chunk.maf.push(cnts.maf);
                                chunk.miss_rate.push(cnts.miss_rate);
                                if use_gpu_rot {
                                    chunk.lut4.extend_from_slice(&cnts.lut4);
                                }
                                chunk.miss_block[chunk.rows] = cnts.missing_count;
                                chunk.chrom.push(chrom.to_owned());
                                chunk.pos.push(pos as i64);
                                chunk.snp.push(snp_name);
                                chunk.a0.push(a0.to_owned());
                                chunk.a1.push(a1.to_owned());
                                chunk.rows += 1;
                            },
                        )
                    };
                    if let Err(e) = parse_res {
                        let _ = producer_err_bg.set(e);
                        return false;
                    }
                } else {
                    let bim_t0 = stage_timing.then(Instant::now);
                    let (scan_offsets, chunk_sites) = if let Some(sites) = sparse_ranged_sites {
                        (Vec::new(), sites)
                    } else if let Some(sites) = ranged_sites {
                        sites
                            .into_iter()
                            .map(|(row, site)| (row - source_start, site))
                            .unzip()
                    } else {
                        let (source_rows, _, _, _) =
                            prepared_batch.expect("non-default branch has prepared_batch");
                        match bim_reader.read_selected_rows(source_rows) {
                            Ok(sites) => (Vec::new(), sites),
                            Err(e) => {
                                let _ = producer_err_bg.set(e);
                                return false;
                            }
                        }
                    };
                    if let Some(t0) = bim_t0 {
                        record_elapsed_nanos(&stage_prod_bim_fields_nanos, t0);
                    }

                    if let Some((source_rows, row_flip_batch, row_maf_batch, miss_count_batch)) =
                        prepared_batch.as_ref()
                    {
                        let collect_t0 = stage_timing.then(Instant::now);
                        let src_start = prepared_src_start.unwrap_or(0usize);
                        for (offset, site) in chunk_sites.into_iter().enumerate() {
                            let snp_name = resolve_snp_name(&site.snp, &site.chrom, site.pos);
                            let local_src = if prepared_uses_window {
                                rel_row_indices[offset]
                            } else {
                                source_rows[offset].saturating_sub(src_start)
                            };
                            chunk.indices.push(local_src);
                            chunk.flip.push(row_flip_batch[offset]);
                            chunk.maf.push(row_maf_batch[offset]);
                            chunk.miss_rate.push(0.0_f32);
                            chunk.miss_block[chunk.rows] = miss_count_batch[offset];
                            chunk.chrom.push(site.chrom);
                            chunk.pos.push(site.pos as i64);
                            chunk.snp.push(snp_name);
                            chunk.a0.push(site.ref_allele);
                            chunk.a1.push(site.alt_allele);
                            chunk.rows += 1;
                        }
                        if let Some(t0) = collect_t0 {
                            record_elapsed_nanos(&stage_prod_collect_nanos, t0);
                        }
                    } else {
                        // ---- rayon parallel: per-SNP counting + numeric filter ----
                        let qc_t0 = stage_timing.then(Instant::now);
                        let qc_packed: &[u8] =
                            window_packed.unwrap_or(&chunk.packed_block[..pread_packed_len]);
                        let counts: Vec<Option<SnpCounts>> = (0..chunk_sites.len())
                            .into_par_iter()
                            .map(|offset| {
                                let local_idx = scan_offsets.get(offset).copied().unwrap_or(offset);
                                let row = &qc_packed
                                    [local_idx * bytes_per_snp..(local_idx + 1) * bytes_per_snp];
                                let qc = evaluate_packed_bed_row_qc(
                                    row,
                                    n_samples_full,
                                    if use_selected {
                                        Some(sample_idx.as_slice())
                                    } else {
                                        None
                                    },
                                    if use_selected {
                                        selected_excluded_sample_indices
                                    } else {
                                        None
                                    },
                                    n,
                                    maf_thr,
                                    miss_thr,
                                    het_thr,
                                );
                                if !qc.keep {
                                    return None;
                                }
                                Some(SnpCounts {
                                    flip: qc.row_flip,
                                    maf: qc.alt_freq,
                                    miss_rate: qc.missing_rate,
                                    missing_count: qc.missing_count,
                                    lut4: centered_additive_lut_from_counts_f32(
                                        n,
                                        qc.missing_count,
                                        qc.het_count,
                                        qc.hom_alt_count,
                                        qc.row_flip,
                                        qc.alt_freq,
                                    ),
                                })
                            })
                            .collect();
                        if let Some(t0) = qc_t0 {
                            record_elapsed_nanos(&stage_prod_qc_nanos, t0);
                        }

                        // ---- Sequential: snps_only filter + metadata collection ----
                        let collect_t0 = stage_timing.then(Instant::now);
                        for (offset, (cnts_opt, site)) in
                            counts.into_iter().zip(chunk_sites.into_iter()).enumerate()
                        {
                            let cnts = match cnts_opt {
                                Some(c) => c,
                                None => continue,
                            };
                            if snps_only {
                                if !is_simple_snp_allele(&site.ref_allele)
                                    || !is_simple_snp_allele(&site.alt_allele)
                                {
                                    continue;
                                }
                            }
                            let snp_name = resolve_snp_name(&site.snp, &site.chrom, site.pos);
                            chunk
                                .indices
                                .push(scan_offsets.get(offset).copied().unwrap_or(offset));
                            chunk.flip.push(cnts.flip);
                            chunk.maf.push(cnts.maf);
                            chunk.miss_rate.push(cnts.miss_rate);
                            if use_gpu_rot {
                                chunk.lut4.extend_from_slice(&cnts.lut4);
                            }
                            chunk.miss_block[chunk.rows] = cnts.missing_count;
                            chunk.chrom.push(site.chrom);
                            chunk.pos.push(site.pos as i64);
                            chunk.snp.push(snp_name);
                            chunk.a0.push(site.ref_allele);
                            chunk.a1.push(site.alt_allele);
                            chunk.rows += 1;
                        }
                        if let Some(t0) = collect_t0 {
                            record_elapsed_nanos(&stage_prod_collect_nanos, t0);
                        }
                    }
                }

                // ---- Decode (skipped on CPU when fused 2-bit GPU rotation is active) ----
                let decode_pack_t0 = stage_timing.then(Instant::now);
                if chunk.rows > 0 {
                    if use_gpu_rot {
                        if let Some(src_packed) = window_packed {
                            let need_bytes = chunk.rows.saturating_mul(bytes_per_snp);
                            if chunk.packed_block.len() < need_bytes {
                                chunk.packed_block.resize(need_bytes, 0);
                            }
                            for r in 0..chunk.rows {
                                let src_row = chunk.indices[r];
                                let src = &src_packed
                                    [src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
                                let dst = &mut chunk.packed_block
                                    [r * bytes_per_snp..(r + 1) * bytes_per_snp];
                                dst.copy_from_slice(src);
                                chunk.indices[r] = r;
                            }
                        }
                    } else {
                        let decode_packed: &[u8] =
                            window_packed.unwrap_or(&chunk.packed_block[..pread_packed_len]);
                        decode_centered_block_packed_model_f32(
                            decode_packed,
                            bytes_per_snp,
                            &chunk.flip,
                            &chunk.maf,
                            Some(&chunk.indices),
                            0,
                            chunk.rows,
                            if sample_identity { n_samples_full } else { n },
                            gm,
                            sample_identity,
                            sample_subset_plan,
                            dense_subset_pos,
                            &mut chunk.g_block[..chunk.rows * n],
                        );
                    }
                }
                if let Some(t0) = decode_pack_t0 {
                    record_elapsed_nanos(&stage_prod_decode_pack_nanos, t0);
                }

                chunk.scanned_to = chunk_end;
                chunk_start = chunk_end;
                if let Some(t0) = decode_t0 {
                    record_elapsed_nanos(&stage_decode_nanos, t0);
                    stage_prod_chunks.fetch_add(1, Ordering::Relaxed);
                }
                chunk_start < total_scan_units
            };

            // --- Consumer: Rotate + assoc + enqueue TSV block ---
            let mut gpu_luts: Vec<f32> = Vec::new();
            let mut gpu_row_indices: Vec<u32> = Vec::new();
            let mut gpu_d_f64: Vec<f64> = Vec::new();
            let mut gpu_proj_f32: Vec<f32> = Vec::new();
            let proj_cols = 1usize.saturating_add(p);
            let mut gpu_async = gpu_fused
                .as_ref()
                .and_then(|(ctx, _, _)| ctx.create_fvlmm_async().ok());
            let mut pending_gpu: Option<(usize, StreamingChunk)> = None;
            let mut next_gpu_slot: usize = 0;

            let drain_pending_gpu = |pending: (usize, StreamingChunk),
                                     async_st: &mut crate::bed2bit_gpu::Bed2BitFvlmmAsync,
                                     gpu_d_f64: &mut Vec<f64>,
                                     gpu_proj_f32: &mut Vec<f32>,
                                     gpu_ok_chunks: &mut u64,
                                     gpu_fallback_chunks: &mut u64,
                                     written_total: &mut usize,
                                     total_rows: &mut usize,
                                     next_progress_emit: &mut usize|
             -> Result<StreamingChunk, String> {
                let (prev_slot, mut prev_chunk) = pending;
                let prev_rows = prev_chunk.rows;
                if gpu_d_f64.len() < prev_rows {
                    gpu_d_f64.resize(prev_rows, 0.0_f64);
                }
                let need_proj = prev_rows.saturating_mul(proj_cols);
                if gpu_proj_f32.len() < need_proj {
                    gpu_proj_f32.resize(need_proj, 0.0_f32);
                }
                let wait_t0 = stage_timing.then(Instant::now);
                let wait_ok = async_st
                    .wait(
                        prev_slot,
                        prev_rows,
                        proj_cols,
                        &mut gpu_d_f64[..prev_rows],
                        &mut gpu_proj_f32[..need_proj],
                    )
                    .is_ok();
                if let Some(t0) = wait_t0 {
                    let ns = elapsed_nanos_since(t0);
                    stage_proj_wait_nanos.fetch_add(ns, Ordering::Relaxed);
                    stage_projection_nanos.fetch_add(ns, Ordering::Relaxed);
                }
                if wait_ok {
                    *gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
                    let association_t0 = stage_timing.then(Instant::now);
                    let boundary_rows = assoc_fixed_lambda_from_fused_stats(
                        &gpu_d_f64[..prev_rows],
                        &gpu_proj_f32[..need_proj],
                        prev_rows,
                        n,
                        p,
                        &cache,
                        &mut prev_chunk.out_block[..prev_rows * out_cols],
                        out_cols,
                        assoc_pool.as_ref(),
                        nullml,
                    );
                    if !boundary_rows.is_empty() {
                        recompute_fvlmm_boundary_rows_cpu(
                            &mut prev_chunk,
                            &boundary_rows,
                            bytes_per_snp,
                            n_samples_full,
                            n,
                            p,
                            gm,
                            sample_identity,
                            sample_subset_plan,
                            dense_subset_pos,
                            &ut_flat,
                            &cache,
                            out_cols,
                            proj_threads,
                            proj_pool.as_ref(),
                            assoc_threads,
                            assoc_pool.as_ref(),
                            nullml,
                        );
                    }
                    if let Some(t0) = association_t0 {
                        record_elapsed_nanos(&stage_association_nanos, t0);
                    }
                } else {
                    *gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                    let fallback_t0 = stage_timing.then(Instant::now);
                    let need_cells = prev_rows.saturating_mul(n);
                    if prev_chunk.g_block.len() < need_cells {
                        prev_chunk.g_block.resize(need_cells, 0.0_f32);
                    }
                    if prev_chunk.rot_block.len() < need_cells {
                        prev_chunk.rot_block.resize(need_cells, 0.0_f32);
                    }
                    decode_centered_block_packed_model_f32(
                        &prev_chunk.packed_block,
                        bytes_per_snp,
                        &prev_chunk.flip,
                        &prev_chunk.maf,
                        Some(&prev_chunk.indices),
                        0,
                        prev_rows,
                        if sample_identity { n_samples_full } else { n },
                        gm,
                        sample_identity,
                        sample_subset_plan,
                        dense_subset_pos,
                        &mut prev_chunk.g_block[..need_cells],
                    );
                    rotate_snp_block_with_ut_blas(
                        &prev_chunk.g_block[..need_cells],
                        prev_rows,
                        n,
                        &ut_flat,
                        &mut prev_chunk.rot_block[..need_cells],
                        proj_threads,
                        proj_pool.as_ref(),
                    );
                    if let Some(t0) = fallback_t0 {
                        let ns = elapsed_nanos_since(t0);
                        stage_proj_fallback_nanos.fetch_add(ns, Ordering::Relaxed);
                        stage_projection_nanos.fetch_add(ns, Ordering::Relaxed);
                    }
                    let association_t0 = stage_timing.then(Instant::now);
                    assoc_fixed_lambda_rot_block_blas_f32(
                        &prev_chunk.rot_block[..prev_rows * n],
                        prev_rows,
                        n,
                        p,
                        &cache,
                        &mut prev_chunk.out_block[..prev_rows * out_cols],
                        out_cols,
                        assoc_threads,
                        assoc_pool.as_ref(),
                        nullml,
                    );
                    if let Some(t0) = association_t0 {
                        record_elapsed_nanos(&stage_association_nanos, t0);
                    }
                }

                let tsv_t0 = stage_timing.then(Instant::now);
                let write_rows = output_row_limit
                    .map(|limit| limit.saturating_sub(*written_total).min(prev_rows))
                    .unwrap_or(prev_rows);
                if write_rows > 0 {
                    writer.send_chunk(&mut prev_chunk, write_rows)?;
                    *written_total = written_total.saturating_add(write_rows);
                }
                if let Some(t0) = tsv_t0 {
                    record_elapsed_nanos(&stage_tsv_nanos, t0);
                }
                *total_rows += prev_rows;
                if progress_block > 0 && prev_chunk.scanned_to >= *next_progress_emit {
                    if let Some(ref cb) = progress_callback {
                        let _ = Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            cb.call1(
                                py2,
                                (
                                    prev_chunk.scanned_to.min(total_scan_units),
                                    total_scan_units,
                                ),
                            )?;
                            Ok(())
                        });
                    }
                    *next_progress_emit = (prev_chunk.scanned_to / progress_block + 1)
                        .saturating_mul(progress_block)
                        .min(total_scan_units);
                }
                Ok(prev_chunk)
            };

            {
                let consumer = |chunk: &mut StreamingChunk| {
                    let rows = chunk.rows;
                    if rows > 0 {
                        if let (
                            Some((ref gpu_ctx, ref rhs_u_sqrtw, ref rhs_proj)),
                            Some(ref mut async_st),
                        ) = (gpu_fused.as_ref(), gpu_async.as_mut())
                        {
                            let cur_slot = next_gpu_slot;
                            let lut_t0 = stage_timing.then(Instant::now);
                            let use_precomputed_lut = chunk.lut4.len() == rows.saturating_mul(4);
                            let lut_res = if use_precomputed_lut {
                                gpu_row_indices.resize(rows, 0u32);
                                let mut idx_res = Ok(());
                                for off in 0..rows {
                                    let src = chunk.indices[off];
                                    match u32::try_from(src) {
                                        Ok(v) => gpu_row_indices[off] = v,
                                        Err(_) => {
                                            idx_res = Err(format!(
                                                "row index {src} exceeds u32::MAX for GPU kernel"
                                            ));
                                            break;
                                        }
                                    }
                                }
                                idx_res
                            } else {
                                build_centered_additive_luts_f32(
                                    &chunk.packed_block,
                                    bytes_per_snp,
                                    &chunk.flip,
                                    &chunk.maf,
                                    Some(&chunk.indices),
                                    0,
                                    rows,
                                    n_samples_full,
                                    sample_identity,
                                    &sample_idx,
                                    selected_excluded_sample_indices,
                                    &mut gpu_luts,
                                    &mut gpu_row_indices,
                                )
                            };
                            if let Some(t0) = lut_t0 {
                                let ns = elapsed_nanos_since(t0);
                                stage_proj_lut_nanos.fetch_add(ns, Ordering::Relaxed);
                                stage_projection_nanos.fetch_add(ns, Ordering::Relaxed);
                            }
                            let submit_res = lut_res.and_then(|()| {
                                let lut_slice: &[f32] = if use_precomputed_lut {
                                    &chunk.lut4[..rows * 4]
                                } else {
                                    &gpu_luts[..rows * 4]
                                };
                                let submit_t0 = stage_timing.then(Instant::now);
                                let res = async_st.submit(
                                    gpu_ctx,
                                    cur_slot,
                                    &chunk.packed_block,
                                    bytes_per_snp,
                                    Some(&gpu_row_indices[..rows]),
                                    lut_slice,
                                    rows,
                                    n_samples_full,
                                    rhs_u_sqrtw,
                                    rhs_proj,
                                );
                                if let Some(t0) = submit_t0 {
                                    let ns = elapsed_nanos_since(t0);
                                    stage_proj_submit_nanos.fetch_add(ns, Ordering::Relaxed);
                                    stage_projection_nanos.fetch_add(ns, Ordering::Relaxed);
                                }
                                res
                            });
                            if submit_res.is_ok() {
                                next_gpu_slot ^= 1;
                                let mut recycled = if let Some(prev) = pending_gpu.take() {
                                    drain_pending_gpu(
                                        prev,
                                        async_st,
                                        &mut gpu_d_f64,
                                        &mut gpu_proj_f32,
                                        &mut gpu_ok_chunks,
                                        &mut gpu_fallback_chunks,
                                        &mut written_total,
                                        &mut total_rows,
                                        &mut next_progress_emit,
                                    )?
                                } else {
                                    StreamingChunk::new_gpu_fused(
                                        scan_chunk_snps,
                                        out_cols,
                                        bytes_per_snp,
                                    )
                                };
                                std::mem::swap(chunk, &mut recycled);
                                pending_gpu = Some((cur_slot, recycled));
                                return Ok::<(), String>(());
                            }
                            // Submit failed: drain any in-flight chunk first to preserve TSV order.
                            if let Some(prev) = pending_gpu.take() {
                                let _ = drain_pending_gpu(
                                    prev,
                                    async_st,
                                    &mut gpu_d_f64,
                                    &mut gpu_proj_f32,
                                    &mut gpu_ok_chunks,
                                    &mut gpu_fallback_chunks,
                                    &mut written_total,
                                    &mut total_rows,
                                    &mut next_progress_emit,
                                )?;
                            }
                            gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                            let projection_t0 = stage_timing.then(Instant::now);
                            let need_cells = rows.saturating_mul(n);
                            if chunk.g_block.len() < need_cells {
                                chunk.g_block.resize(need_cells, 0.0_f32);
                            }
                            if chunk.rot_block.len() < need_cells {
                                chunk.rot_block.resize(need_cells, 0.0_f32);
                            }
                            decode_centered_block_packed_model_f32(
                                &chunk.packed_block,
                                bytes_per_snp,
                                &chunk.flip,
                                &chunk.maf,
                                Some(&chunk.indices),
                                0,
                                rows,
                                if sample_identity { n_samples_full } else { n },
                                gm,
                                sample_identity,
                                sample_subset_plan,
                                dense_subset_pos,
                                &mut chunk.g_block[..need_cells],
                            );
                            rotate_snp_block_with_ut_blas(
                                &chunk.g_block[..need_cells],
                                rows,
                                n,
                                &ut_flat,
                                &mut chunk.rot_block[..need_cells],
                                proj_threads,
                                proj_pool.as_ref(),
                            );
                            if let Some(t0) = projection_t0 {
                                let ns = elapsed_nanos_since(t0);
                                stage_proj_fallback_nanos.fetch_add(ns, Ordering::Relaxed);
                                stage_projection_nanos.fetch_add(ns, Ordering::Relaxed);
                            }
                            let association_t0 = stage_timing.then(Instant::now);
                            assoc_fixed_lambda_rot_block_blas_f32(
                                &chunk.rot_block[..rows * n],
                                rows,
                                n,
                                p,
                                &cache,
                                &mut chunk.out_block[..rows * out_cols],
                                out_cols,
                                assoc_threads,
                                assoc_pool.as_ref(),
                                nullml,
                            );
                            if let Some(t0) = association_t0 {
                                record_elapsed_nanos(&stage_association_nanos, t0);
                            }
                        } else {
                            let mut fused_on_gpu = false;
                            if let Some((ref gpu_ctx, ref rhs_u_sqrtw, ref rhs_proj)) = gpu_fused {
                                if gpu_d_f64.len() < rows {
                                    gpu_d_f64.resize(rows, 0.0_f64);
                                }
                                let need_proj = rows.saturating_mul(proj_cols);
                                if gpu_proj_f32.len() < need_proj {
                                    gpu_proj_f32.resize(need_proj, 0.0_f32);
                                }
                                let lut_t0 = stage_timing.then(Instant::now);
                                let use_precomputed_lut =
                                    chunk.lut4.len() == rows.saturating_mul(4);
                                let lut_res = if use_precomputed_lut {
                                    gpu_row_indices.resize(rows, 0u32);
                                    let mut idx_res = Ok(());
                                    for off in 0..rows {
                                        let src = chunk.indices[off];
                                        match u32::try_from(src) {
                                            Ok(v) => gpu_row_indices[off] = v,
                                            Err(_) => {
                                                idx_res = Err(format!(
                                                    "row index {src} exceeds u32::MAX for GPU kernel"
                                                ));
                                                break;
                                            }
                                        }
                                    }
                                    idx_res
                                } else {
                                    build_centered_additive_luts_f32(
                                        &chunk.packed_block,
                                        bytes_per_snp,
                                        &chunk.flip,
                                        &chunk.maf,
                                        Some(&chunk.indices),
                                        0,
                                        rows,
                                        n_samples_full,
                                        sample_identity,
                                        &sample_idx,
                                        selected_excluded_sample_indices,
                                        &mut gpu_luts,
                                        &mut gpu_row_indices,
                                    )
                                };
                                if let Some(t0) = lut_t0 {
                                    let ns = elapsed_nanos_since(t0);
                                    stage_proj_lut_nanos.fetch_add(ns, Ordering::Relaxed);
                                    stage_projection_nanos.fetch_add(ns, Ordering::Relaxed);
                                }
                                let gpu_res = lut_res.and_then(|()| {
                                    let lut_slice: &[f32] = if use_precomputed_lut {
                                        &chunk.lut4[..rows * 4]
                                    } else {
                                        &gpu_luts[..rows * 4]
                                    };
                                    let submit_t0 = stage_timing.then(Instant::now);
                                    let res = gpu_ctx.fvlmm_fused_stats_f32(
                                        &chunk.packed_block,
                                        bytes_per_snp,
                                        Some(&gpu_row_indices[..rows]),
                                        lut_slice,
                                        rows,
                                        n_samples_full,
                                        rhs_u_sqrtw,
                                        rhs_proj,
                                        &mut gpu_d_f64[..rows],
                                        &mut gpu_proj_f32[..need_proj],
                                    );
                                    if let Some(t0) = submit_t0 {
                                        let ns = elapsed_nanos_since(t0);
                                        stage_proj_submit_nanos.fetch_add(ns, Ordering::Relaxed);
                                        stage_projection_nanos.fetch_add(ns, Ordering::Relaxed);
                                    }
                                    res
                                });
                                if gpu_res.is_ok() {
                                    fused_on_gpu = true;
                                    gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
                                } else {
                                    gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                                    let fallback_t0 = stage_timing.then(Instant::now);
                                    let need_cells = rows.saturating_mul(n);
                                    if chunk.g_block.len() < need_cells {
                                        chunk.g_block.resize(need_cells, 0.0_f32);
                                    }
                                    decode_centered_block_packed_model_f32(
                                        &chunk.packed_block,
                                        bytes_per_snp,
                                        &chunk.flip,
                                        &chunk.maf,
                                        Some(&chunk.indices),
                                        0,
                                        rows,
                                        if sample_identity { n_samples_full } else { n },
                                        gm,
                                        sample_identity,
                                        sample_subset_plan,
                                        dense_subset_pos,
                                        &mut chunk.g_block[..need_cells],
                                    );
                                    if let Some(t0) = fallback_t0 {
                                        let ns = elapsed_nanos_since(t0);
                                        stage_proj_fallback_nanos.fetch_add(ns, Ordering::Relaxed);
                                        stage_projection_nanos.fetch_add(ns, Ordering::Relaxed);
                                    }
                                }
                            }
                            if !fused_on_gpu {
                                let fallback_t0 = stage_timing.then(Instant::now);
                                let need_cells = rows.saturating_mul(n);
                                if chunk.rot_block.len() < need_cells {
                                    chunk.rot_block.resize(need_cells, 0.0_f32);
                                }
                                rotate_snp_block_with_ut_blas(
                                    &chunk.g_block[..need_cells],
                                    rows,
                                    n,
                                    &ut_flat,
                                    &mut chunk.rot_block[..need_cells],
                                    proj_threads,
                                    proj_pool.as_ref(),
                                );
                                if let Some(t0) = fallback_t0 {
                                    let ns = elapsed_nanos_since(t0);
                                    stage_proj_fallback_nanos.fetch_add(ns, Ordering::Relaxed);
                                    stage_projection_nanos.fetch_add(ns, Ordering::Relaxed);
                                }
                            }

                            let association_t0 = stage_timing.then(Instant::now);
                            if fused_on_gpu {
                                let boundary_rows = assoc_fixed_lambda_from_fused_stats(
                                    &gpu_d_f64[..rows],
                                    &gpu_proj_f32[..rows * proj_cols],
                                    rows,
                                    n,
                                    p,
                                    &cache,
                                    &mut chunk.out_block[..rows * out_cols],
                                    out_cols,
                                    assoc_pool.as_ref(),
                                    nullml,
                                );
                                if !boundary_rows.is_empty() {
                                    recompute_fvlmm_boundary_rows_cpu(
                                        chunk,
                                        &boundary_rows,
                                        bytes_per_snp,
                                        n_samples_full,
                                        n,
                                        p,
                                        gm,
                                        sample_identity,
                                        sample_subset_plan,
                                        dense_subset_pos,
                                        &ut_flat,
                                        &cache,
                                        out_cols,
                                        proj_threads,
                                        proj_pool.as_ref(),
                                        assoc_threads,
                                        assoc_pool.as_ref(),
                                        nullml,
                                    );
                                }
                            } else {
                                assoc_fixed_lambda_rot_block_blas_f32(
                                    &chunk.rot_block[..rows * n],
                                    rows,
                                    n,
                                    p,
                                    &cache,
                                    &mut chunk.out_block[..rows * out_cols],
                                    out_cols,
                                    assoc_threads,
                                    assoc_pool.as_ref(),
                                    nullml,
                                );
                            }
                            if let Some(t0) = association_t0 {
                                record_elapsed_nanos(&stage_association_nanos, t0);
                            }
                        }

                        // Hand the result buffers to the bounded formatter/writer queue.
                        let tsv_t0 = stage_timing.then(Instant::now);
                        let write_rows = output_row_limit
                            .map(|limit| limit.saturating_sub(written_total).min(rows))
                            .unwrap_or(rows);
                        if write_rows > 0 {
                            writer.send_chunk(chunk, write_rows)?;
                            written_total = written_total.saturating_add(write_rows);
                        }
                        if let Some(t0) = tsv_t0 {
                            record_elapsed_nanos(&stage_tsv_nanos, t0);
                        }
                    }

                    total_rows += rows;

                    // Progress callback
                    if pending_gpu.is_none()
                        && progress_block > 0
                        && chunk.scanned_to >= next_progress_emit
                    {
                        if let Some(ref cb) = progress_callback {
                            let _ = Python::attach(|py2| -> PyResult<()> {
                                py2.check_signals()?;
                                cb.call1(
                                    py2,
                                    (chunk.scanned_to.min(total_scan_units), total_scan_units),
                                )?;
                                Ok(())
                            });
                        }
                        next_progress_emit = (chunk.scanned_to / progress_block + 1)
                            .saturating_mul(progress_block)
                            .min(total_scan_units);
                    }

                    Ok::<(), String>(())
                };

                crate::pipeline::run_double_buffer(
                    if use_gpu_rot { 3 } else { 2 },
                    || {
                        if use_gpu_rot {
                            StreamingChunk::new_gpu_fused(scan_chunk_snps, out_cols, bytes_per_snp)
                        } else {
                            StreamingChunk::new(
                                scan_chunk_snps,
                                n,
                                out_cols,
                                bytes_per_snp,
                                use_pread_bed,
                            )
                        }
                    },
                    producer,
                    consumer,
                )?;
            }
            if let (Some(prev), Some(ref mut async_st)) = (pending_gpu.take(), gpu_async.as_mut()) {
                let _ = drain_pending_gpu(
                    prev,
                    async_st,
                    &mut gpu_d_f64,
                    &mut gpu_proj_f32,
                    &mut gpu_ok_chunks,
                    &mut gpu_fallback_chunks,
                    &mut written_total,
                    &mut total_rows,
                    &mut next_progress_emit,
                )?;
            }
            if let Some(err) = producer_err.get() {
                return Err(err.clone());
            }
            if prepared_meta.is_none() {
                bim_reader.ensure_exhausted(n_snps)?;
            }
            if !bimranges.is_empty() && !matched_range_rows {
                return Err("No SNPs match -bimrange/--bimrange.".to_string());
            }

            if let Some(ref cb) = progress_callback {
                let _ = Python::attach(|py2| -> PyResult<()> {
                    py2.check_signals()?;
                    cb.call1(py2, (total_scan_units, total_scan_units))?;
                    Ok(())
                });
            }

            let writer_finish_t0 = stage_timing.then(Instant::now);
            writer.finish()?;
            if let Some(t0) = writer_finish_t0 {
                record_elapsed_nanos(&stage_tsv_nanos, t0);
            }
            if stage_timing {
                let bed2bit_gpu_tag = crate::bed2bit_gpu::format_gpu_exec_tag(
                    gpu_backend_base.as_deref(),
                    gpu_ok_chunks,
                    gpu_fallback_chunks,
                );
                let total_nanos_now = stage_total_t0
                    .elapsed()
                    .as_nanos()
                    .min(u128::from(u64::MAX)) as u64;
                emit_fvlmm_bed_stage_timing(
                    total_nanos_now,
                    stage_decode_nanos.load(Ordering::Relaxed),
                    stage_projection_nanos.load(Ordering::Relaxed),
                    stage_association_nanos.load(Ordering::Relaxed),
                    stage_tsv_nanos.load(Ordering::Relaxed),
                    total_scan_units,
                    written_total,
                    n,
                    p,
                    scan_chunk_snps,
                    bed_source_mode,
                    &bed2bit_gpu_tag,
                    threads,
                    proj_threads,
                    assoc_threads,
                    total_scan_units > scan_chunk_snps,
                );
                let gpu_mode_str = crate::stats_common::format_gwas_gpu_mode(
                    gpu_ok_chunks > 0,
                    0,
                    total_scan_units,
                );
                let gpu_async_active = gpu_async.is_some() && gpu_ok_chunks > 0;
                crate::stats_common::emit_gwas_stage_timing(
                    &crate::stats_common::GwasStageTimingReport {
                        engine: "fvlmm",
                        path: "bed",
                        gpu_tag: &bed2bit_gpu_tag,
                        gpu_mode: &gpu_mode_str,
                        panel_mode: None,
                        io_async: true,
                        gpu_async: gpu_async_active,
                        n,
                        m_scanned: total_scan_units,
                        m_written: written_total,
                        gpu_ok_chunks,
                        gpu_fallback_chunks,
                        decode_secs: Some(
                            (stage_decode_nanos.load(Ordering::Relaxed) as f64) * 1e-9,
                        ),
                        gpu_submit_secs: gpu_async_active.then(|| {
                            (stage_proj_submit_nanos.load(Ordering::Relaxed) as f64) * 1e-9
                        }),
                        gpu_wait_secs: gpu_async_active.then(|| {
                            (stage_proj_wait_nanos.load(Ordering::Relaxed) as f64) * 1e-9
                        }),
                        proj_secs: Some(
                            (stage_projection_nanos.load(Ordering::Relaxed) as f64) * 1e-9,
                        ),
                        assoc_secs: Some(
                            (stage_association_nanos.load(Ordering::Relaxed) as f64) * 1e-9,
                        ),
                        tsv_secs: Some((stage_tsv_nanos.load(Ordering::Relaxed) as f64) * 1e-9),
                        total_secs: (total_nanos_now as f64) * 1e-9,
                    },
                );
                let prod_total = stage_decode_nanos.load(Ordering::Relaxed);
                let prod_bed_io = stage_prod_bed_io_nanos.load(Ordering::Relaxed);
                let prod_bim_io = stage_prod_bim_io_nanos.load(Ordering::Relaxed);
                let prod_bim_fields = stage_prod_bim_fields_nanos.load(Ordering::Relaxed);
                let prod_bim_alloc = stage_prod_bim_alloc_nanos.load(Ordering::Relaxed);
                let prod_qc = stage_prod_qc_nanos.load(Ordering::Relaxed);
                let prod_collect = stage_prod_collect_nanos.load(Ordering::Relaxed);
                let prod_decode_pack = stage_prod_decode_pack_nanos.load(Ordering::Relaxed);
                let prod_acct = prod_bed_io
                    .saturating_add(prod_bim_io)
                    .saturating_add(prod_bim_fields)
                    .saturating_add(prod_bim_alloc)
                    .saturating_add(prod_qc)
                    .saturating_add(prod_collect)
                    .saturating_add(prod_decode_pack);
                let prod_other = fvlmm_bed_other_nanos(prod_total, prod_acct);
                let prod_pct = |ns: u64| -> f64 {
                    if prod_total == 0 {
                        0.0
                    } else {
                        (ns as f64) * 100.0 / (prod_total as f64)
                    }
                };
                eprintln!(
                    "FvLMM BED producer: bed_io={:.3}s ({:.1}%), bim_io={:.3}s ({:.1}%), bim_fields={:.3}s ({:.1}%), bim_alloc={:.3}s ({:.1}%), qc={:.3}s ({:.1}%), collect={:.3}s ({:.1}%), decode_pack={:.3}s ({:.1}%), other={:.3}s ({:.1}%), total={:.3}s, chunks={}, prepared={}, gpu_rot={}",
                    (prod_bed_io as f64) * 1e-9,
                    prod_pct(prod_bed_io),
                    (prod_bim_io as f64) * 1e-9,
                    prod_pct(prod_bim_io),
                    (prod_bim_fields as f64) * 1e-9,
                    prod_pct(prod_bim_fields),
                    (prod_bim_alloc as f64) * 1e-9,
                    prod_pct(prod_bim_alloc),
                    (prod_qc as f64) * 1e-9,
                    prod_pct(prod_qc),
                    (prod_collect as f64) * 1e-9,
                    prod_pct(prod_collect),
                    (prod_decode_pack as f64) * 1e-9,
                    prod_pct(prod_decode_pack),
                    (prod_other as f64) * 1e-9,
                    prod_pct(prod_other),
                    (prod_total as f64) * 1e-9,
                    stage_prod_chunks.load(Ordering::Relaxed),
                    prepared_meta.is_some(),
                    use_gpu_rot,
                );
                let proj_total = stage_projection_nanos.load(Ordering::Relaxed);
                let proj_lut = stage_proj_lut_nanos.load(Ordering::Relaxed);
                let proj_submit = stage_proj_submit_nanos.load(Ordering::Relaxed);
                let proj_wait = stage_proj_wait_nanos.load(Ordering::Relaxed);
                let proj_fallback = stage_proj_fallback_nanos.load(Ordering::Relaxed);
                let proj_acct = proj_lut
                    .saturating_add(proj_submit)
                    .saturating_add(proj_wait)
                    .saturating_add(proj_fallback);
                let proj_other = fvlmm_bed_other_nanos(proj_total, proj_acct);
                let proj_pct = |ns: u64| -> f64 {
                    if proj_total == 0 {
                        0.0
                    } else {
                        (ns as f64) * 100.0 / (proj_total as f64)
                    }
                };
                eprintln!(
                    "FvLMM BED projection: lut={:.3}s ({:.1}%), submit={:.3}s ({:.1}%), wait={:.3}s ({:.1}%), fallback={:.3}s ({:.1}%), other={:.3}s ({:.1}%), total={:.3}s, async_slots={}",
                    (proj_lut as f64) * 1e-9,
                    proj_pct(proj_lut),
                    (proj_submit as f64) * 1e-9,
                    proj_pct(proj_submit),
                    (proj_wait as f64) * 1e-9,
                    proj_pct(proj_wait),
                    (proj_fallback as f64) * 1e-9,
                    proj_pct(proj_fallback),
                    (proj_other as f64) * 1e-9,
                    proj_pct(proj_other),
                    (proj_total as f64) * 1e-9,
                    gpu_async.is_some(),
                );
            }
            Ok((total_rows, pve_out, log_det_v_out))
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((rows_written, pve, log_det_v))
}

#[pyfunction]
pub fn fvlmm_assoc_packed_f32_to_tsv<'py>(
    py: Python<'py>,
    packed: PyReadonlyArray2<'py, u8>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    row_missing: PyReadonlyArray1<'py, f32>,
    u: PyReadonlyArray2<'py, f32>,
    s: PyReadonlyArray1<'py, f32>,
    y: PyReadonlyArray1<'py, f64>,
    x: Option<PyReadonlyArray2<'py, f64>>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    low: f64,
    high: f64,
    max_iter: usize,
    tol: f64,
    tau: f64,
    threads: usize,
    model: &str,
    chrom: Vec<String>,
    pos: Vec<i64>,
    snp: Vec<String>,
    allele0: Vec<String>,
    allele1: Vec<String>,
    out_tsv: &str,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    fixed_lbd: Option<f64>,
    fixed_ml0: Option<f64>,
    row_indices: Option<PyReadonlyArray1<'py, i64>>,
    rotate_block_rows: usize,
    bed_prefix: Option<&str>,
) -> PyResult<(f64, f64, f64)> {
    if fixed_lbd.is_none() && low >= high {
        return Err(PyRuntimeError::new_err("low must be < high"));
    }
    if !(tol.is_finite() && tol > 0.0) {
        return Err(PyRuntimeError::new_err("tol must be positive and finite"));
    }
    if !(tau.is_finite() && tau >= 0.0) {
        return Err(PyRuntimeError::new_err("tau must be finite and >= 0"));
    }
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("n_samples must be > 0"));
    }
    let gm = PackedGeneticModel::parse(model)?;

    let packed_arr = packed.as_array();
    if packed_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err(
            "packed must be 2D (m, bytes_per_snp)",
        ));
    }
    let m_packed = packed_arr.shape()[0];
    let bytes_per_snp = packed_arr.shape()[1];
    let expected_bps = (n_samples + 3) / 4;
    if bytes_per_snp != expected_bps {
        return Err(PyRuntimeError::new_err(format!(
            "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps}"
        )));
    }

    let row_flip = row_flip.as_slice()?;
    let row_maf = row_maf.as_slice()?;
    let row_missing = row_missing.as_slice()?;
    let row_idx: Option<Vec<usize>> = if let Some(ridx) = row_indices {
        Some(parse_index_vec_i64(
            ridx.as_slice()?,
            m_packed,
            "row_indices",
        )?)
    } else {
        None
    };
    let m = row_idx.as_ref().map(|v| v.len()).unwrap_or(m_packed);
    if row_flip.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_flip length mismatch: got {}, expected {m}",
            row_flip.len()
        )));
    }
    if row_maf.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_maf length mismatch: got {}, expected {m}",
            row_maf.len()
        )));
    }
    if row_missing.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_missing length mismatch: got {}, expected {m}",
            row_missing.len()
        )));
    }
    let (chrom, pos, snp, allele0, allele1) = resolve_assoc_tsv_metadata(
        bed_prefix,
        chrom,
        pos,
        snp,
        allele0,
        allele1,
        row_idx.as_deref(),
        m,
    )
    .map_err(PyRuntimeError::new_err)?;

    let y = y.as_slice()?;
    let n = y.len();
    if n == 0 {
        return Err(PyRuntimeError::new_err("y must not be empty"));
    }

    let sample_idx: Vec<usize> = if let Some(sidx) = sample_indices {
        let sidx_slice = sidx.as_slice()?;
        if sidx_slice.len() != n {
            return Err(PyRuntimeError::new_err(format!(
                "sample_indices length mismatch: got {}, expected {n}",
                sidx_slice.len()
            )));
        }
        parse_index_vec_i64(sidx_slice, n_samples, "sample_indices")?
    } else {
        if n != n_samples {
            return Err(PyRuntimeError::new_err(format!(
                "len(y)={} must equal n_samples={} when sample_indices is not provided",
                n, n_samples
            )));
        }
        (0..n).collect()
    };
    let decode_plan = AdditiveDecodePlan::from_sample_indices(n_samples, &sample_idx);
    let sample_identity = decode_plan.sample_identity();
    let sample_subset_plan = decode_plan.subset_decode_plan();
    let dense_subset_pos = decode_plan.dense_subset_pos();
    let selected_excluded_sample_indices = decode_plan.selected_excluded_sample_indices();

    let u_arr = u.as_array();
    if u_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err("u must be 2D (n_samples, k)"));
    }
    let (u_n, k_full) = (u_arr.shape()[0], u_arr.shape()[1]);
    if u_n != n_samples {
        return Err(PyRuntimeError::new_err(format!(
            "u row count mismatch: got {u_n}, expected {n_samples}"
        )));
    }
    if k_full == 0 {
        return Err(PyRuntimeError::new_err("u must have at least 1 component"));
    }

    let s_f32 = s.as_slice()?;
    if s_f32.len() != k_full {
        return Err(PyRuntimeError::new_err(format!(
            "s length mismatch: got {}, expected {k_full}",
            s_f32.len()
        )));
    }
    if k_full < n {
        return Err(PyRuntimeError::new_err(format!(
            "u must provide full-rank eigenvectors for packed fixed-lambda scan: got k={}, expected >= n={}",
            k_full, n
        )));
    }
    let mut s_vec: Vec<f64> = s_f32[..n].iter().map(|&v| v as f64).collect();
    if tau != 0.0 {
        for v in s_vec.iter_mut() {
            *v += tau;
        }
    }
    if s_vec.iter().any(|v| !v.is_finite()) {
        return Err(PyRuntimeError::new_err(
            "invalid s/tau produced non-finite values",
        ));
    }

    let p0 = match &x {
        Some(xarr) => {
            let xa = xarr.as_array();
            if xa.ndim() != 2 {
                return Err(PyRuntimeError::new_err("x must be 2D (n, p0)"));
            }
            let xr = xa.shape()[0];
            let xc = xa.shape()[1];
            if xr != n {
                return Err(PyRuntimeError::new_err(format!(
                    "x row count mismatch: got {xr}, expected {n}"
                )));
            }
            xc
        }
        None => 0usize,
    };
    let p = p0 + 1;
    if n <= p {
        return Err(PyRuntimeError::new_err(format!(
            "n must be > p for null model: n={n}, p={p}"
        )));
    }
    if n <= p + 1 {
        return Err(PyRuntimeError::new_err(format!(
            "n must be > p+1 for SNP tests: n={n}, p={p}"
        )));
    }

    let u_slice_storage = crate::stats_common::array_standard_cow(&u);
    let u_slice: &[f32] = &*u_slice_storage;
    let packed_flat: Cow<[u8]> = match crate::stats_common::array_standard_slice(&packed) {
        Ok(s0) => Cow::Borrowed(s0),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&packed_arr)),
    };
    let x_storage = x.as_ref().map(crate::stats_common::array_standard_cow);
    let x_slice_opt = x_storage.as_deref();

    let mut x_full = vec![0.0_f64; n * p];
    for i in 0..n {
        x_full[i * p] = 1.0;
    }
    if let Some(x_slice) = x_slice_opt {
        for i in 0..n {
            let src = &x_slice[i * p0..(i + 1) * p0];
            let dst = &mut x_full[i * p + 1..(i + 1) * p];
            dst.copy_from_slice(src);
        }
    }

    let pool = get_cached_pool(threads)?;
    let u_t_sub = build_u_t_sub_from_sample_idx(u_slice, k_full, &sample_idx, pool.as_ref());
    let mut y_rot = vec![0.0_f64; n];
    let mut x_rot = vec![0.0_f64; n * p];
    {
        let mut run = || {
            y_rot.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let ut_row = &u_t_sub[i * n..(i + 1) * n];
                let mut acc = 0.0_f64;
                for j in 0..n {
                    acc += (ut_row[j] as f64) * y[j];
                }
                *dst = acc;
            });
            x_rot.par_chunks_mut(p).enumerate().for_each(|(i, row)| {
                let ut_row = &u_t_sub[i * n..(i + 1) * n];
                for c in 0..p {
                    let mut acc = 0.0_f64;
                    for j in 0..n {
                        acc += (ut_row[j] as f64) * x_full[j * p + c];
                    }
                    row[c] = acc;
                }
            });
        };
        if let Some(tp) = &pool {
            tp.install(run);
        } else {
            run();
        }
    }

    let with_plrt = fixed_ml0.is_some();
    if let Some(v) = fixed_ml0 {
        if !v.is_finite() {
            return Err(PyRuntimeError::new_err(
                "fixed_ml0 must be finite when provided",
            ));
        }
    }

    let mut reml_ws = RemlWorkspace::new(p);
    let (lbd, ml0, reml0) = if let Some(lbd_fixed) = fixed_lbd {
        if !(lbd_fixed.is_finite() && lbd_fixed > 0.0) {
            return Err(PyRuntimeError::new_err(
                "fixed_lbd must be finite and > 0 when provided",
            ));
        }
        let log10_lbd = lbd_fixed.log10();
        let ml0 = fixed_ml0.unwrap_or(f64::NAN);
        let reml0 = if with_plrt {
            reml_loglike_opt_snp_with_workspace(
                log10_lbd,
                &s_vec,
                &x_rot,
                &y_rot,
                None,
                n,
                p,
                &mut reml_ws,
            )
        } else {
            f64::NAN
        };
        (lbd_fixed, ml0, reml0)
    } else {
        let (best_log10_lbd, best_cost) = brent_minimize(
            |x0| {
                -reml_loglike_opt_snp_with_workspace(
                    x0,
                    &s_vec,
                    &x_rot,
                    &y_rot,
                    None,
                    n,
                    p,
                    &mut reml_ws,
                )
            },
            low,
            high,
            tol,
            max_iter,
        );
        let lbd_tmp = 10.0_f64.powf(best_log10_lbd);
        (lbd_tmp, fixed_ml0.unwrap_or(f64::NAN), -best_cost)
    };
    if !lbd.is_finite() || lbd <= 0.0 {
        return Err(PyRuntimeError::new_err(
            "invalid fixed lambda in packed fvlmm",
        ));
    }

    let out_tsv_path = out_tsv.to_string();
    let progress_block = if progress_every == 0 {
        m.max(1)
    } else {
        progress_every.max(1)
    };
    let out_cols = if with_plrt { 4usize } else { 3usize };
    let stage_timing = crate::stats_common::gwas_stage_timing_enabled(&[
        "JX_FVLMM_PACKED_STAGE_TIMING",
        "JX_FASTLMM_PACKED_STAGE_TIMING",
    ]);

    let cache = prepare_fixed_lambda_assoc_cache_f32(&s_vec, &x_rot, &y_rot, n, p, lbd)?;

    py.detach(move || -> PyResult<()> {
        let total_t0 = Instant::now();
        let decode_nanos = AtomicU64::new(0);
        let proj_nanos = AtomicU64::new(0);
        let assoc_nanos = AtomicU64::new(0);
        let tsv_nanos = AtomicU64::new(0);
        let gpu_ok_chunks = AtomicU64::new(0);
        let gpu_fallback_chunks = AtomicU64::new(0);

        let header: &[u8] = if with_plrt {
            b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\tplrt\n"
        } else {
            b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\n"
        };
        let writer = AsyncTsvWriter::with_config(&out_tsv_path, header, 64 * 1024 * 1024, 4)
        .map_err(PyRuntimeError::new_err)?;

        let rotate_block_rows = if rotate_block_rows > 0 {
            rotate_block_rows.min(m).max(1)
        } else {
            packed_rotate_block_rows(
                m,
                n,
                out_cols
                    .saturating_mul(std::mem::size_of::<f64>())
                    .saturating_add(std::mem::size_of::<usize>()),
            )
        };

        let mut text_buf = String::with_capacity(rotate_block_rows * 128);
        let mut next_progress_emit = progress_block.min(m).max(1);
        let proj_threads = stage_proj_threads_or(threads);
        let assoc_threads = stage_assoc_threads_or(threads, proj_threads);
        let proj_pool = get_cached_pool(proj_threads)?;
        let assoc_pool = get_cached_pool(assoc_threads)?;
        let packed_pipeline_default = !assoc_rotate_prefers_rayon_rowmajor_f32_kernel()
            && rotate_block_rows < m
            && proj_threads > 1
            && assoc_threads > 1;
        let pipeline_depth = use_packed_three_stage_pipeline(packed_pipeline_default);
        let missing_pool = if pipeline_depth > 0 {
            None
        } else {
            assoc_pool.as_ref()
        };
        let gpu_rot: Option<(Arc<Bed2BitGpuContext>, Bed2BitRhsMatrix)> =
            if gm == PackedGeneticModel::Add {
                Bed2BitGpuContext::maybe_for_workload(m, n_samples, n.max(1))
                    .map_err(PyRuntimeError::new_err)?
                    .and_then(|ctx| {
                        match ctx.prepare_ut_with_sample_idx_f32(
                            &u_t_sub,
                            n_samples,
                            sample_identity,
                            &sample_idx,
                        ) {
                            Ok(rhs) => Some((ctx, rhs)),
                            Err(reason) => {
                                crate::bed2bit_gpu::emit_gpu_fallback_warning(
                                    "FvLMM",
                                    ctx.backend_tag(),
                                    &reason,
                                );
                                None
                            }
                        }
                    })
            } else {
                None
            };
        let use_gpu_rot = gpu_rot.is_some();
        let gpu_resident_mat: Option<(crate::bed2bit_gpu::Bed2BitPackedMatrix, usize)> = if row_idx
            .is_none()
        {
            gpu_rot.as_ref().and_then(|(ctx, _)| {
                let target_rows = if m
                    .checked_mul(bytes_per_snp)
                    .map(|pb| ctx.can_hold_resident(pb, m))
                    .unwrap_or(false)
                {
                    m
                } else if crate::bed2bit_gpu::partial_resident_enabled() {
                    crate::bed2bit_gpu::plan_partial_resident_rows(m, 512, 512, None, |cand_rows| {
                        cand_rows
                            .checked_mul(bytes_per_snp)
                            .map(|pb| ctx.can_hold_resident(pb, cand_rows))
                            .unwrap_or(false)
                    })
                    .unwrap_or(0)
                } else {
                    0
                };
                if target_rows == 0 {
                    return None;
                }
                let mut res_luts = Vec::new();
                let mut res_ridx = Vec::new();
                let prefix_packed = &packed_flat[..target_rows.saturating_mul(bytes_per_snp)];
                build_centered_additive_luts_f32(
                    prefix_packed,
                    bytes_per_snp,
                    &row_flip[..target_rows],
                    &row_maf[..target_rows],
                    None,
                    0,
                    target_rows,
                    n_samples,
                    sample_identity,
                    &sample_idx,
                    selected_excluded_sample_indices,
                    &mut res_luts,
                    &mut res_ridx,
                )
                .ok()?;
                let mat = ctx
                    .create_packed_matrix(
                        prefix_packed,
                        bytes_per_snp,
                        None,
                        &res_luts,
                        target_rows,
                        n_samples,
                    )
                    .ok()?;
                if !ctx.packed_matrix_is_device_resident(&mat) {
                    return None;
                }
                Some((mat, target_rows))
            })
        } else {
            None
        };
        let gpu_resident_rows = gpu_resident_mat.as_ref().map(|(_, r)| *r).unwrap_or(0);

        run_packed_decode_rotate_finalize_triple_buffer_f32(
            m,
            n,
            rotate_block_rows,
            out_cols,
            pipeline_depth,
            |start, rows, snp_block, miss_sub| {
                let dt0 = Instant::now();
                if !use_gpu_rot {
                    decode_centered_block_packed_model_f32(
                        &packed_flat,
                        bytes_per_snp,
                        row_flip,
                        row_maf,
                        row_idx.as_deref(),
                        start,
                        rows,
                        n,
                        gm,
                        sample_identity,
                        sample_subset_plan,
                        dense_subset_pos,
                        snp_block,
                    );
                }
                fill_packed_missing_block(
                    miss_sub,
                    sample_identity,
                    row_missing,
                    row_idx.as_deref(),
                    start,
                    &packed_flat,
                    bytes_per_snp,
                    n_samples,
                    &sample_idx,
                    missing_pool,
                );
                record_elapsed_nanos(&decode_nanos, dt0);
            },
            |start, rows, snp_block, g_rot| {
                let pt0 = Instant::now();
                let mut rotated_on_gpu = false;
                if let Some((ref gpu_ctx, ref gpu_rhs)) = gpu_rot {
                    let mut luts = Vec::new();
                    let mut ridx_u32 = Vec::new();
                    let gpu_res = if let Some((ref mat, res_rows)) = gpu_resident_mat {
                        if start < res_rows {
                            let res_cnt = (res_rows - start).min(rows);
                            let res_out = &mut g_rot[..res_cnt * n];
                            let mut r = gpu_ctx.gemm_fwd_resident_slice_f32(
                                mat, start, res_cnt, gpu_rhs, res_out,
                            );
                            if r.is_ok() && res_cnt < rows {
                                let tail_start = start + res_cnt;
                                let tail_rows = rows - res_cnt;
                                let tail_packed = &packed_flat
                                    [tail_start * bytes_per_snp..(tail_start + tail_rows) * bytes_per_snp];
                                r = build_centered_additive_luts_f32(
                                    tail_packed,
                                    bytes_per_snp,
                                    &row_flip[tail_start..tail_start + tail_rows],
                                    &row_maf[tail_start..tail_start + tail_rows],
                                    None,
                                    0,
                                    tail_rows,
                                    n_samples,
                                    sample_identity,
                                    &sample_idx,
                                    selected_excluded_sample_indices,
                                    &mut luts,
                                    &mut ridx_u32,
                                )
                                .and_then(|()| {
                                    gpu_ctx.gemm_fwd_f32(
                                        tail_packed,
                                        bytes_per_snp,
                                        None,
                                        &luts,
                                        tail_rows,
                                        n_samples,
                                        gpu_rhs,
                                        &mut g_rot[res_cnt * n..rows * n],
                                    )
                                });
                            }
                            r
                        } else {
                            let chunk_packed = &packed_flat
                                [start * bytes_per_snp..(start + rows) * bytes_per_snp];
                            build_centered_additive_luts_f32(
                                chunk_packed,
                                bytes_per_snp,
                                &row_flip[start..start + rows],
                                &row_maf[start..start + rows],
                                None,
                                0,
                                rows,
                                n_samples,
                                sample_identity,
                                &sample_idx,
                                selected_excluded_sample_indices,
                                &mut luts,
                                &mut ridx_u32,
                            )
                            .and_then(|()| {
                                gpu_ctx.gemm_fwd_f32(
                                    chunk_packed,
                                    bytes_per_snp,
                                    None,
                                    &luts,
                                    rows,
                                    n_samples,
                                    gpu_rhs,
                                    g_rot,
                                )
                            })
                        }
                    } else if let Some(indices) = row_idx.as_deref() {
                        let mut chunk_packed = vec![0u8; rows.saturating_mul(bytes_per_snp)];
                        for off in 0..rows {
                            let src_row = indices[start + off];
                            let src = &packed_flat
                                [src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
                            let dst =
                                &mut chunk_packed[off * bytes_per_snp..(off + 1) * bytes_per_snp];
                            dst.copy_from_slice(src);
                        }
                        build_centered_additive_luts_f32(
                            &chunk_packed,
                            bytes_per_snp,
                            &row_flip[start..start + rows],
                            &row_maf[start..start + rows],
                            None,
                            0,
                            rows,
                            n_samples,
                            sample_identity,
                            &sample_idx,
                            selected_excluded_sample_indices,
                            &mut luts,
                            &mut ridx_u32,
                        )
                        .and_then(|()| {
                            gpu_ctx.gemm_fwd_f32(
                                &chunk_packed,
                                bytes_per_snp,
                                None,
                                &luts,
                                rows,
                                n_samples,
                                gpu_rhs,
                                g_rot,
                            )
                        })
                    } else {
                        let chunk_packed = &packed_flat
                            [start * bytes_per_snp..(start + rows) * bytes_per_snp];
                        build_centered_additive_luts_f32(
                            chunk_packed,
                            bytes_per_snp,
                            &row_flip[start..start + rows],
                            &row_maf[start..start + rows],
                            None,
                            0,
                            rows,
                            n_samples,
                            sample_identity,
                            &sample_idx,
                            selected_excluded_sample_indices,
                            &mut luts,
                            &mut ridx_u32,
                        )
                        .and_then(|()| {
                            gpu_ctx.gemm_fwd_f32(
                                chunk_packed,
                                bytes_per_snp,
                                None,
                                &luts,
                                rows,
                                n_samples,
                                gpu_rhs,
                                g_rot,
                            )
                        })
                    };
                    if gpu_res.is_ok() {
                        gpu_ok_chunks.fetch_add(1, Ordering::Relaxed);
                        rotated_on_gpu = true;
                    } else {
                        gpu_fallback_chunks.fetch_add(1, Ordering::Relaxed);
                        let mut g_tmp = vec![0.0_f32; rows * n];
                        decode_centered_block_packed_model_f32(
                            &packed_flat,
                            bytes_per_snp,
                            row_flip,
                            row_maf,
                            row_idx.as_deref(),
                            start,
                            rows,
                            n,
                            gm,
                            sample_identity,
                            sample_subset_plan,
                            dense_subset_pos,
                            &mut g_tmp,
                        );
                        rotate_snp_block_with_ut_blas(
                            &g_tmp,
                            rows,
                            n,
                            &u_t_sub,
                            g_rot,
                            proj_threads,
                            proj_pool.as_ref(),
                        );
                        rotated_on_gpu = true;
                    }
                }
                if !rotated_on_gpu {
                    rotate_snp_block_with_ut_blas(
                        snp_block,
                        rows,
                        n,
                        &u_t_sub,
                        g_rot,
                        proj_threads,
                        proj_pool.as_ref(),
                    );
                }
                record_elapsed_nanos(&proj_nanos, pt0);
            },
            |start, rows, g_rot, out_sub, miss_sub| -> PyResult<()> {
                let at0 = Instant::now();
                assoc_fixed_lambda_rot_block_blas_f32(
                    g_rot,
                    rows,
                    n,
                    p,
                    &cache,
                    out_sub,
                    out_cols,
                    assoc_threads,
                    assoc_pool.as_ref(),
                    if with_plrt { Some(ml0) } else { None },
                );
                record_elapsed_nanos(&assoc_nanos, at0);

                let tt0 = Instant::now();
                text_buf.clear();
                if text_buf.capacity() < rows * 128 {
                    text_buf.reserve(rows * 128 - text_buf.capacity());
                }
                let miss_rate_buf: Vec<f32> = miss_sub
                    .iter()
                    .map(|&v| missing_rate_from_count(v, n))
                    .collect();
                append_assoc_block_from_arrays(
                    &mut text_buf,
                    AssocResultLayout::ResultCols {
                        schema: if with_plrt {
                            AssocResultCols::Plrt4
                        } else {
                            AssocResultCols::Basic3
                        },
                        row_stride: out_cols,
                    },
                    "add",
                    AssocArraysBlock {
                        chrom: &chrom[start..start + rows],
                        pos: &pos[start..start + rows],
                        snp: &snp[start..start + rows],
                        allele0: &allele0[start..start + rows],
                        allele1: &allele1[start..start + rows],
                        maf: &row_maf[start..start + rows],
                        miss: AssocMissBlock::Rate(miss_rate_buf.as_slice()),
                    },
                    &out_sub[..rows * out_cols],
                )
                .map_err(PyRuntimeError::new_err)?;
                send_text_buf(&writer, &mut text_buf).map_err(PyRuntimeError::new_err)?;
                let done = start + rows;
                if let Some(cb) = progress_callback.as_ref() {
                    if packed_progress_should_emit(done, m, progress_block, &mut next_progress_emit)
                    {
                        Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            cb.call1(py2, (done, m))?;
                            Ok(())
                        })?;
                    }
                } else {
                    Python::attach(|py2| py2.check_signals())?;
                }
                record_elapsed_nanos(&tsv_nanos, tt0);
                Ok(())
            },
        )?;

        let wt0 = Instant::now();
        let writer_result = writer.finish().map_err(PyRuntimeError::new_err);
        record_elapsed_nanos(&tsv_nanos, wt0);
        writer_result?;

        let decode_secs = elapsed_nanos_to_secs(&decode_nanos);
        let proj_secs = elapsed_nanos_to_secs(&proj_nanos);
        let assoc_secs = elapsed_nanos_to_secs(&assoc_nanos);
        let tsv_secs = elapsed_nanos_to_secs(&tsv_nanos);

        if stage_timing {
            let total_secs = total_t0.elapsed().as_secs_f64();
            let other_secs = (total_secs - decode_secs - proj_secs - assoc_secs - tsv_secs)
                .max(0.0_f64);
            let to_pct = |x: f64| -> f64 {
                if total_secs > 0.0 {
                    x * 100.0 / total_secs
                } else {
                    0.0
                }
            };
            let ok_c = gpu_ok_chunks.load(Ordering::Relaxed);
            let fb_c = gpu_fallback_chunks.load(Ordering::Relaxed);
            let gpu_tag = crate::bed2bit_gpu::format_gpu_exec_tag(
                gpu_rot.as_ref().map(|(c, _)| c.backend_tag()),
                ok_c,
                fb_c,
            );
            let gpu_mode_str =
                crate::stats_common::format_gwas_gpu_mode(ok_c > 0, gpu_resident_rows, m);
            eprintln!(
                "FvLMM packed timing: decode={:.3}s ({:.1}%), proj={:.3}s ({:.1}%), assoc={:.3}s ({:.1}%), tsv={:.3}s ({:.1}%), other={:.3}s ({:.1}%), total={:.3}s, rows={}, n={}, threads={}, gpu={}",
                decode_secs,
                to_pct(decode_secs),
                proj_secs,
                to_pct(proj_secs),
                assoc_secs,
                to_pct(assoc_secs),
                tsv_secs,
                to_pct(tsv_secs),
                other_secs,
                to_pct(other_secs),
                total_secs,
                m,
                n,
                if threads > 0 { threads } else { rayon::current_num_threads() },
                gpu_tag,
            );
            crate::stats_common::emit_gwas_stage_timing(
                &crate::stats_common::GwasStageTimingReport {
                    engine: "fvlmm",
                    path: "packed",
                    gpu_tag: &gpu_tag,
                    gpu_mode: &gpu_mode_str,
                    panel_mode: None,
                    io_async: pipeline_depth > 0,
                    gpu_async: false,
                    n,
                    m_scanned: m,
                    m_written: m,
                    gpu_ok_chunks: ok_c,
                    gpu_fallback_chunks: fb_c,
                    decode_secs: Some(decode_secs),
                    gpu_submit_secs: None,
                    gpu_wait_secs: None,
                    proj_secs: Some(proj_secs),
                    assoc_secs: Some(assoc_secs),
                    tsv_secs: Some(tsv_secs),
                    total_secs,
                },
            );
        }
        Ok(())
    })?;

    Ok((lbd, ml0, reml0))
}
