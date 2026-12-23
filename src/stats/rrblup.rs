//! rrBLUP marker-effect solvers over additive PLINK BED blocks.
//!
//! Let `W` denote the standardized additive genotype matrix after site
//! filtering and sample subsetting, with markers in rows and samples in
//! columns. With phenotype `y`, fixed-effect design `X`, and
//! `lambda = sigma_e^2 / sigma_beta^2`, rrBLUP solves
//!
//! `y = X b + W' beta + e,  beta ~ N(0, sigma_beta^2 I),  e ~ N(0, sigma_e^2 I)`.
//!
//! This module maintains two marker-space backends:
//!
//! 1. PCG over streamed BED blocks for large-marker settings:
//!    `(W W' + lambda I_m) beta_hat = W (y - X b_hat)`.
//! 2. Low-SNP exact spectral rrBLUP for `m << n`, specialized to the current
//!    GS intercept-only workflow (`X = 1_n`). With `M_1 = I - 11'/n`,
//!    `A_* = W M_1 W'`, and `z = W M_1 y`, the exact backend fits
//!    `beta_hat = (A_* + lambda I_m)^{-1} z`
//!    after REML optimization on the non-zero spectrum of `A_*`.
//!
//! The exact path keeps one packed decode pass over sample blocks to build
//! `A_*` and `z`, then reuses the spectral cache to solve marker effects and
//! predict GEBV as `g_hat = W' beta_hat + mean(y)`.
//!
//! The implementation keeps BLAS inside dense linear algebra kernels and uses
//! Rayon for outer decode / reduction work so both backends stay memory-bounded
//! on packed BED input.

use numpy::ndarray::{Array1, Array2};
use numpy::PyArray1;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::Bound;
use pyo3::BoundObject;
use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::bedmath::{
    decode_standardized_packed_block_rows_f32, is_identity_indices, packed_byte_lut,
};
use crate::blas::{
    cblas_dgemm_dispatch, cblas_dsyrk_dispatch, cblas_sgemm_dispatch, cblas_ssyrk_dispatch,
    rust_sgemm_prefers_rayon_rowmajor_f32_kernel, BlasThreadGuard, CblasInt, OpenBlasThreadGuard,
    CBLAS_COL_MAJOR, CBLAS_NO_TRANS, CBLAS_ROW_MAJOR, CBLAS_TRANS, CBLAS_UPPER,
};
use crate::brent::brent_minimize;
use crate::decode::decode_prepared_additive_block_packed_f32;
use crate::eigh::symmetric_eigh_f64_row_major;
use crate::gload::WindowedBedMatrix;
use crate::packed::bed_packed_row_flip_mask;
use crate::pcg::{
    adaptive_nystrom_rank, pcg_solve, DiagonalPreconditioner, IdentityPreconditioner,
    NystromPreconditioner, PcgOperator, PcgPreconditioner,
};
use crate::pipeline::run_double_buffer;
use crate::stats_common::{
    check_ctrlc, env_truthy, format_bytes, get_cached_pool, map_err_string_to_py,
    parse_index_vec_i64, process_memory_usage,
};

#[inline]
fn prefer_parallel_block_vec(
    rows: usize,
    cols: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> bool {
    let Some(tp) = pool else {
        return false;
    };
    tp.current_num_threads() > 1 && rows.saturating_mul(cols) >= 1_048_576
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum XtMulKernelStrategy {
    RowReduce,
    ColChunk,
    Blas,
}

#[inline]
fn xtmul_row_chunk(rows: usize) -> usize {
    256usize.min(rows.max(1))
}

#[inline]
fn xtmul_col_chunk(cols: usize, threads: usize) -> usize {
    let target_tasks = threads.saturating_mul(2).max(1);
    let mut chunk = cols.div_ceil(target_tasks).max(8192);
    let align = 256usize;
    let rem = chunk % align;
    if rem != 0 {
        chunk += align - rem;
    }
    chunk.min(cols.max(1))
}

#[inline]
fn xtmul_prefers_col_chunk_shape(rows: usize, cols: usize) -> bool {
    // In GS rrBLUP-PCG, `rows` is the decoded SNP-block height and `cols` is the
    // train-sample width. The memory planner already chooses a near-optimal
    // block height, so auto strategy should track block aspect ratio instead of
    // hard-coded absolute thresholds. Once the row-major block is wide enough,
    // column chunking avoids the extra reduction pass in RowReduce.
    cols >= 32_768 && cols >= rows.saturating_mul(8)
}

#[inline]
fn xtmul_forced_strategy() -> Option<XtMulKernelStrategy> {
    static OVERRIDE: OnceLock<Option<XtMulKernelStrategy>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let raw = std::env::var("JX_GS_PCG_XTMUL_KERNEL").ok()?;
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => None,
            "row_reduce" | "legacy" | "rows" => Some(XtMulKernelStrategy::RowReduce),
            "col_chunk" | "cols" | "columns" => Some(XtMulKernelStrategy::ColChunk),
            "blas" | "gemm" => Some(XtMulKernelStrategy::Blas),
            _ => None,
        }
    })
}

#[inline]
fn rrblup_exact_memory_snapshot() -> String {
    match process_memory_usage() {
        Some(usage) => {
            let rss = usage
                .rss_bytes
                .map(format_bytes)
                .unwrap_or_else(|| "NA".to_string());
            let footprint = usage
                .footprint_bytes
                .map(format_bytes)
                .unwrap_or_else(|| "NA".to_string());
            format!(
                "{}={} rss={} footprint={}",
                usage.metric,
                format_bytes(usage.current_bytes),
                rss,
                footprint,
            )
        }
        None => "memory=NA".to_string(),
    }
}

#[inline]
fn choose_xtmul_kernel_strategy(
    rows: usize,
    cols: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> XtMulKernelStrategy {
    if let Some(force) = xtmul_forced_strategy() {
        return force;
    }
    let prefer_parallel = prefer_parallel_block_vec(rows, cols, pool)
        && rust_sgemm_prefers_rayon_rowmajor_f32_kernel();
    if !prefer_parallel {
        return XtMulKernelStrategy::Blas;
    }
    if xtmul_prefers_col_chunk_shape(rows, cols) {
        return XtMulKernelStrategy::ColChunk;
    }
    XtMulKernelStrategy::RowReduce
}

#[inline]
fn row_major_block_mul_vec_f32(
    block: &[f32],
    rows: usize,
    cols: usize,
    vec: &[f32],
    out: &mut [f32],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(vec.len(), cols);
    debug_assert_eq!(out.len(), rows);
    let prefer_parallel = prefer_parallel_block_vec(rows, cols, pool)
        && rust_sgemm_prefers_rayon_rowmajor_f32_kernel();
    if prefer_parallel {
        let mut run = || {
            out.par_iter_mut().enumerate().for_each(|(r, out_cell)| {
                let row = &block[r * cols..(r + 1) * cols];
                let mut acc = 0.0_f32;
                for c in 0..cols {
                    acc += row[c] * vec[c];
                }
                *out_cell = acc;
            });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
        return;
    }
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    unsafe {
        cblas_sgemm_dispatch(
            CBLAS_COL_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            rows as CblasInt,
            1 as CblasInt,
            cols as CblasInt,
            1.0,
            block.as_ptr(),
            cols as CblasInt,
            vec.as_ptr(),
            cols as CblasInt,
            0.0,
            out.as_mut_ptr(),
            rows as CblasInt,
        );
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        for r in 0..rows {
            let row = &block[r * cols..(r + 1) * cols];
            let mut acc = 0.0_f32;
            for c in 0..cols {
                acc += row[c] * vec[c];
            }
            out[r] = acc;
        }
    }
}

#[inline]
fn row_major_block_t_mul_vec_accum_f32_row_reduce(
    block: &[f32],
    rows: usize,
    cols: usize,
    vec: &[f32],
    out: &mut [f32],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(vec.len(), rows);
    debug_assert_eq!(out.len(), cols);
    let row_chunk = xtmul_row_chunk(rows);
    let mut run = || {
        let partial = block
            .par_chunks(row_chunk * cols)
            .zip(vec.par_chunks(row_chunk))
            .fold(
                || vec![0.0_f32; cols],
                |mut acc, (block_chunk, vec_chunk)| {
                    let rows_here = vec_chunk.len();
                    for r in 0..rows_here {
                        let vr = vec_chunk[r];
                        let row = &block_chunk[r * cols..(r + 1) * cols];
                        for c in 0..cols {
                            acc[c] += row[c] * vr;
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0_f32; cols],
                |mut left, right| {
                    for c in 0..cols {
                        left[c] += right[c];
                    }
                    left
                },
            );
        for c in 0..cols {
            out[c] += partial[c];
        }
    };
    if let Some(tp) = pool {
        tp.install(run);
    } else {
        run();
    }
}

#[inline]
fn row_major_block_t_mul_vec_accum_f32_col_chunk(
    block: &[f32],
    rows: usize,
    cols: usize,
    vec: &[f32],
    out: &mut [f32],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(vec.len(), rows);
    debug_assert_eq!(out.len(), cols);
    let threads = pool.map(|tp| tp.current_num_threads()).unwrap_or(1).max(1);
    let col_chunk = xtmul_col_chunk(cols, threads);
    let mut run = || {
        out.par_chunks_mut(col_chunk)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let col_start = chunk_idx * col_chunk;
                let col_end = col_start + out_chunk.len();
                for r in 0..rows {
                    let vr = vec[r];
                    let row = &block[r * cols + col_start..r * cols + col_end];
                    for (dst, &a) in out_chunk.iter_mut().zip(row.iter()) {
                        *dst += a * vr;
                    }
                }
            });
    };
    if let Some(tp) = pool {
        tp.install(run);
    } else {
        run();
    }
}

#[inline]
fn row_major_block_t_mul_vec_accum_f32_blas_or_serial(
    block: &[f32],
    rows: usize,
    cols: usize,
    vec: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(vec.len(), rows);
    debug_assert_eq!(out.len(), cols);
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    unsafe {
        cblas_sgemm_dispatch(
            CBLAS_COL_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            cols as CblasInt,
            1 as CblasInt,
            rows as CblasInt,
            1.0,
            block.as_ptr(),
            cols as CblasInt,
            vec.as_ptr(),
            rows as CblasInt,
            1.0,
            out.as_mut_ptr(),
            cols as CblasInt,
        );
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        for r in 0..rows {
            let vr = vec[r];
            let row = &block[r * cols..(r + 1) * cols];
            for c in 0..cols {
                out[c] += row[c] * vr;
            }
        }
    }
}

#[inline]
fn row_major_block_t_mul_vec_accum_f32(
    block: &[f32],
    rows: usize,
    cols: usize,
    vec: &[f32],
    out: &mut [f32],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    match choose_xtmul_kernel_strategy(rows, cols, pool) {
        XtMulKernelStrategy::RowReduce => {
            row_major_block_t_mul_vec_accum_f32_row_reduce(block, rows, cols, vec, out, pool)
        }
        XtMulKernelStrategy::ColChunk => {
            row_major_block_t_mul_vec_accum_f32_col_chunk(block, rows, cols, vec, out, pool)
        }
        XtMulKernelStrategy::Blas => {
            row_major_block_t_mul_vec_accum_f32_blas_or_serial(block, rows, cols, vec, out)
        }
    }
}

#[inline]
fn row_major_row_sumsq_f64(row: &[f32]) -> f64 {
    let mut ss = 0.0_f64;
    for &v in row {
        let vf = v as f64;
        ss += vf * vf;
    }
    ss
}

#[inline]
fn row_major_row_sum_f64(row: &[f32]) -> f64 {
    row.iter().map(|&v| v as f64).sum::<f64>()
}

#[inline]
fn row_major_block_prepare_rhs_diag_f32(
    block: &[f32],
    rows: usize,
    cols: usize,
    dot_blk: &[f32],
    lambda_use: f32,
    b_out: &mut [f32],
    diag_inv_out: &mut [f32],
    train_row_mean_out: &mut [f32],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> f64 {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert!(dot_blk.len() >= rows);
    debug_assert!(b_out.len() >= rows);
    debug_assert!(diag_inv_out.len() >= rows);
    debug_assert!(train_row_mean_out.len() >= rows);

    if prefer_parallel_block_vec(rows, cols, pool) {
        let mut run = || {
            block
                .par_chunks(cols)
                .zip(dot_blk[..rows].par_iter())
                .zip(
                    b_out[..rows]
                        .par_iter_mut()
                        .zip(diag_inv_out[..rows].par_iter_mut())
                        .zip(train_row_mean_out[..rows].par_iter_mut()),
                )
                .map(|((row, dot), ((b_slot, diag_slot), mean_slot))| {
                    let sum = row_major_row_sum_f64(row);
                    let mean = sum / (cols as f64);
                    let ss_raw = row_major_row_sumsq_f64(row);
                    let ss = (ss_raw - (cols as f64) * mean * mean).max(0.0_f64);
                    *b_slot = *dot;
                    *mean_slot = mean as f32;
                    let d = ((ss as f32) + lambda_use).max(1e-12_f32);
                    *diag_slot = 1.0_f32 / d;
                    ss
                })
                .sum::<f64>()
        };
        if let Some(tp) = pool {
            return tp.install(run);
        }
        return run();
    }

    let mut sum_ss = 0.0_f64;
    for r in 0..rows {
        let row = &block[r * cols..(r + 1) * cols];
        let sum = row_major_row_sum_f64(row);
        let mean = sum / (cols as f64);
        let ss_raw = row_major_row_sumsq_f64(row);
        let ss = (ss_raw - (cols as f64) * mean * mean).max(0.0_f64);
        sum_ss += ss;
        b_out[r] = dot_blk[r];
        train_row_mean_out[r] = mean as f32;
        let d = ((ss as f32) + lambda_use).max(1e-12_f32);
        diag_inv_out[r] = 1.0_f32 / d;
    }
    sum_ss
}

#[derive(Clone, Copy, Debug, Default)]
struct PcgMatvecTiming {
    decode_secs: f64,
    mul_secs: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct PcgStageTimingAccum {
    decode_secs: f64,
    xmul_secs: f64,
    xtmul_secs: f64,
    callback_secs: f64,
    gpu_luts_secs: f64,
    gpu_upload_secs: f64,
    iter0_ss_secs: f64,
    gpu_resident_ok_chunks: u64,
    gpu_stream_ok_chunks: u64,
    gpu_fallback_chunks: u64,
}

enum RrblupPcgSource<'a> {
    Resident {
        packed_flat: &'a [u8],
        bytes_per_snp: usize,
    },
    Windowed {
        matrix: WindowedBedMatrix,
        bytes_per_snp: usize,
    },
}

struct DecodedBlockBuffer {
    row_start: usize,
    row_end: usize,
    decode_secs: f64,
    block: Vec<f32>,
}

struct PrepDecodedBlockBuffer {
    row_start: usize,
    row_end: usize,
    decode_secs: f64,
    block: Vec<f32>,
    dot: Vec<f32>,
}

const RRBLUP_PAR_VEC_THRESHOLD: usize = 16_384;

#[inline]
fn rrblup_stream_window_mb(n_samples: usize, block_rows: usize) -> usize {
    let bytes_per_snp = n_samples.div_ceil(4).max(1);
    let target_bytes = block_rows
        .max(1)
        .saturating_mul(bytes_per_snp)
        .saturating_mul(2);
    target_bytes.div_ceil(1024 * 1024).max(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RrblupScaleMode {
    Standardized,
    Centered,
}

#[inline]
fn rrblup_parallel_row_standardization(
    maf_keep: &[f32],
    std_eps32: f32,
    pool: Option<&Arc<rayon::ThreadPool>>,
    scale_mode: RrblupScaleMode,
) -> (Vec<f32>, Vec<f32>, usize) {
    let m = maf_keep.len();
    let mut row_mean = vec![0.0_f32; m];
    let mut row_inv_sd = vec![0.0_f32; m];
    if m == 0 {
        return (row_mean, row_inv_sd, 0usize);
    }
    let mut run_parallel = || {
        row_mean
            .par_iter_mut()
            .zip(row_inv_sd.par_iter_mut())
            .zip(maf_keep.par_iter())
            .map(|((mean_slot, inv_slot), &maf_raw)| {
                let p = maf_raw.clamp(0.0, 0.5);
                let mean = 2.0_f32 * p;
                let var = (2.0_f32 * p * (1.0_f32 - p)).max(0.0);
                *mean_slot = mean;
                if var > std_eps32 {
                    *inv_slot = match scale_mode {
                        RrblupScaleMode::Standardized => 1.0_f32 / var.sqrt(),
                        RrblupScaleMode::Centered => 1.0_f32,
                    };
                    1usize
                } else {
                    *inv_slot = 0.0_f32;
                    0usize
                }
            })
            .sum::<usize>()
    };
    let m_effective = if m >= RRBLUP_PAR_VEC_THRESHOLD {
        if let Some(tp) = pool {
            tp.install(run_parallel)
        } else {
            run_parallel()
        }
    } else {
        let mut count = 0usize;
        for j in 0..m {
            let p = maf_keep[j].clamp(0.0, 0.5);
            let mean = 2.0_f32 * p;
            let var = (2.0_f32 * p * (1.0_f32 - p)).max(0.0);
            row_mean[j] = mean;
            if var > std_eps32 {
                row_inv_sd[j] = match scale_mode {
                    RrblupScaleMode::Standardized => 1.0_f32 / var.sqrt(),
                    RrblupScaleMode::Centered => 1.0_f32,
                };
                count += 1;
            } else {
                row_inv_sd[j] = 0.0_f32;
            }
        }
        count
    };
    (row_mean, row_inv_sd, m_effective)
}

#[allow(clippy::too_many_arguments)]
fn rrblup_subset_or_validate_stats(
    row_mean_external: Option<Vec<f32>>,
    row_inv_sd_external: Option<Vec<f32>>,
    packed_row_indices: Option<&[usize]>,
    full_len: usize,
    eff_m: usize,
    std_eps32: f32,
    maf_keep: &[f32],
    pool: Option<&Arc<rayon::ThreadPool>>,
    scale_mode: RrblupScaleMode,
) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
    match (row_mean_external, row_inv_sd_external) {
        (Some(row_mean_vec), Some(row_inv_sd_vec)) => {
            let pair = if row_mean_vec.len() == eff_m && row_inv_sd_vec.len() == eff_m {
                (row_mean_vec, row_inv_sd_vec)
            } else if row_mean_vec.len() == full_len && row_inv_sd_vec.len() == full_len {
                let keep_idx = packed_row_indices.ok_or_else(|| {
                    format!(
                        "External row_mean/row_inv_sd length mismatch: got full-length arrays ({full_len}) but no packed_row_indices were provided for active subset size {eff_m}."
                    )
                })?;
                let mut mean_subset = vec![0.0_f32; eff_m];
                let mut inv_subset = vec![0.0_f32; eff_m];
                for (dst, &src) in keep_idx.iter().enumerate() {
                    mean_subset[dst] = row_mean_vec[src];
                    inv_subset[dst] = row_inv_sd_vec[src];
                }
                (mean_subset, inv_subset)
            } else {
                return Err(format!(
                    "External row_mean/row_inv_sd length mismatch: mean={}, inv={}, expected active={eff_m} or full={full_len}.",
                    row_mean_vec.len(),
                    row_inv_sd_vec.len(),
                ));
            };
            let (row_mean, row_inv_sd) = pair;
            let m_effective = row_inv_sd
                .iter()
                .filter(|&&v| v.is_finite() && (v > 0.0_f32))
                .count();
            if m_effective == 0 {
                return Err(
                    "rrBLUP standardization received zero effective markers from external row_inv_sd."
                        .to_string(),
                );
            }
            Ok((row_mean, row_inv_sd, m_effective))
        }
        (None, None) => Ok(rrblup_parallel_row_standardization(
            maf_keep,
            std_eps32,
            pool,
            scale_mode,
        )),
        _ => Err(
            "rrBLUP standardization requires row_mean and row_inv_sd together when overriding row stats."
                .to_string(),
        ),
    }
}

fn rrblupc_subset_or_validate_stats(
    row_mean_external_full: Option<Vec<f32>>,
    row_inv_sd_external_full: Option<Vec<f32>>,
    packed_row_indices: Option<&[usize]>,
    m_total: usize,
    eff_m: usize,
    std_eps32: f32,
    maf_keep: &[f32],
) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
    let row_mean = if let Some(full) = row_mean_external_full {
        if full.len() != m_total {
            return Err(format!(
                "row_mean length mismatch: got {}, expected {m_total}",
                full.len()
            ));
        }
        if let Some(keep_idx) = packed_row_indices {
            keep_idx.iter().map(|&src| full[src]).collect()
        } else {
            full
        }
    } else {
        maf_keep
            .iter()
            .map(|&p| 2.0_f32 * p.clamp(0.0, 0.5))
            .collect()
    };
    if row_mean.len() != eff_m {
        return Err(format!(
            "row_mean active length mismatch: got {}, expected {eff_m}",
            row_mean.len()
        ));
    }

    let row_inv_sd = if let Some(full) = row_inv_sd_external_full {
        if full.len() != m_total {
            return Err(format!(
                "row_inv_sd length mismatch: got {}, expected {m_total}",
                full.len()
            ));
        }
        if let Some(keep_idx) = packed_row_indices {
            keep_idx.iter().map(|&src| full[src]).collect()
        } else {
            full
        }
    } else {
        let mut inv = vec![0.0_f32; eff_m];
        for j in 0..eff_m {
            let p = maf_keep[j].clamp(0.0, 0.5);
            let var = (2.0_f32 * p * (1.0_f32 - p)).max(0.0);
            if var > std_eps32 {
                inv[j] = 1.0_f32;
            }
        }
        inv
    };
    if row_inv_sd.len() != eff_m {
        return Err(format!(
            "row_inv_sd active length mismatch: got {}, expected {eff_m}",
            row_inv_sd.len()
        ));
    }
    let m_effective = row_inv_sd
        .iter()
        .filter(|&&v| v.is_finite() && v > 0.0_f32)
        .count();
    Ok((row_mean, row_inv_sd, m_effective))
}

fn build_rrblup_source<'a>(
    resident_packed_flat: Option<&'a [u8]>,
    bytes_per_snp: usize,
    prefix: &str,
    n_samples: usize,
    block_rows: usize,
) -> Result<RrblupPcgSource<'a>, String> {
    if let Some(packed_flat) = resident_packed_flat {
        Ok(RrblupPcgSource::Resident {
            packed_flat,
            bytes_per_snp,
        })
    } else {
        let window_mb = rrblup_stream_window_mb(n_samples, block_rows);
        let matrix = WindowedBedMatrix::open_pread(prefix, window_mb)?;
        Ok(RrblupPcgSource::Windowed {
            matrix,
            bytes_per_snp,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn rrblup_prepare_rhs_diag(
    source: &mut RrblupPcgSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&[usize]>,
    block_rows: usize,
    y_center_f32: &[f32],
    lambda_use: f32,
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, f64, f64, f64, f64), String> {
    let m = row_flip.len();
    let n_train = sample_idx.len();
    let row_step = block_rows.max(1).min(m.max(1));
    let mut b = vec![0.0_f32; m];
    let mut diag_inv = vec![0.0_f32; m];
    let mut train_row_mean = vec![0.0_f32; m];
    let mut sum_ss_global = 0.0_f64;
    let mut decode_acc = 0.0_f64;
    let mut rhs_acc = 0.0_f64;
    let mut diag_acc = 0.0_f64;
    let use_double_buffer = matches!(source, RrblupPcgSource::Windowed { .. }) && m > row_step;

    if use_double_buffer {
        let pool_cloned = pool.cloned();
        let mut next_row = 0usize;
        let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let producer_err_bg = Arc::clone(&producer_err);
        run_double_buffer(
            2usize,
            || PrepDecodedBlockBuffer {
                row_start: 0,
                row_end: 0,
                decode_secs: 0.0,
                block: vec![0.0_f32; row_step * n_train],
                dot: vec![0.0_f32; row_step],
            },
            |buf| {
                if next_row >= m {
                    return false;
                }
                let st = next_row;
                let ed = (st + row_step).min(m);
                let cur_rows = ed - st;
                buf.row_start = st;
                buf.row_end = ed;
                let blk_slice = &mut buf.block[..cur_rows * n_train];
                let t_decode = Instant::now();
                if let Err(err) = decode_standardized_block_f32(
                    source,
                    n_samples,
                    row_flip,
                    row_mean,
                    row_inv_sd,
                    sample_idx,
                    full_sample_fast,
                    packed_row_indices,
                    st,
                    blk_slice,
                    code4_lut,
                    pool_cloned.as_ref(),
                ) {
                    if let Ok(mut slot) = producer_err_bg.lock() {
                        *slot = Some(err);
                    }
                    buf.row_end = buf.row_start;
                    next_row = m;
                    return false;
                }
                buf.decode_secs = t_decode.elapsed().as_secs_f64();
                next_row = ed;
                next_row < m
            },
            |buf| {
                if let Ok(slot) = producer_err.lock() {
                    if let Some(err) = slot.as_ref() {
                        return Err(err.clone());
                    }
                }
                let st = buf.row_start;
                let ed = buf.row_end;
                let cur_rows = ed - st;
                decode_acc += buf.decode_secs;
                let blk_slice = &buf.block[..cur_rows * n_train];
                let dot_slice = &mut buf.dot[..cur_rows];
                let t_rhs = Instant::now();
                row_major_block_mul_vec_f32(
                    blk_slice,
                    cur_rows,
                    n_train,
                    y_center_f32,
                    dot_slice,
                    pool,
                );
                rhs_acc += t_rhs.elapsed().as_secs_f64();
                let t_diag = Instant::now();
                sum_ss_global += row_major_block_prepare_rhs_diag_f32(
                    blk_slice,
                    cur_rows,
                    n_train,
                    dot_slice,
                    lambda_use,
                    &mut b[st..ed],
                    &mut diag_inv[st..ed],
                    &mut train_row_mean[st..ed],
                    pool,
                );
                diag_acc += t_diag.elapsed().as_secs_f64();
                check_ctrlc()?;
                Ok::<(), String>(())
            },
        )?;
        let final_err = producer_err.lock().ok().and_then(|slot| slot.clone());
        if let Some(err) = final_err {
            return Err(err);
        }
    } else {
        let mut block = vec![0.0_f32; row_step * n_train];
        let mut dot_blk = vec![0.0_f32; row_step];
        let mut tick = 0usize;
        for st in (0..m).step_by(row_step) {
            let ed = (st + row_step).min(m);
            let cur_rows = ed - st;
            let blk_slice = &mut block[..cur_rows * n_train];
            let t_decode = Instant::now();
            decode_standardized_block_f32(
                source,
                n_samples,
                row_flip,
                row_mean,
                row_inv_sd,
                sample_idx,
                full_sample_fast,
                packed_row_indices,
                st,
                blk_slice,
                code4_lut,
                pool,
            )?;
            decode_acc += t_decode.elapsed().as_secs_f64();
            let t_rhs = Instant::now();
            row_major_block_mul_vec_f32(
                blk_slice,
                cur_rows,
                n_train,
                y_center_f32,
                &mut dot_blk[..cur_rows],
                pool,
            );
            rhs_acc += t_rhs.elapsed().as_secs_f64();
            let t_diag = Instant::now();
            sum_ss_global += row_major_block_prepare_rhs_diag_f32(
                blk_slice,
                cur_rows,
                n_train,
                &dot_blk[..cur_rows],
                lambda_use,
                &mut b[st..ed],
                &mut diag_inv[st..ed],
                &mut train_row_mean[st..ed],
                pool,
            );
            diag_acc += t_diag.elapsed().as_secs_f64();
            tick += cur_rows;
            if tick >= row_step.saturating_mul(64).max(1) {
                check_ctrlc()?;
                tick = 0;
            }
        }
    }

    Ok((
        b,
        diag_inv,
        train_row_mean,
        sum_ss_global,
        decode_acc,
        rhs_acc,
        diag_acc,
    ))
}

struct RrblupPcgOperator<'a> {
    source: RrblupPcgSource<'a>,
    n_samples: usize,
    n_train: usize,
    row_flip: &'a [bool],
    row_mean: &'a [f32],
    row_inv_sd: &'a [f32],
    train_row_mean: &'a [f32],
    sample_idx: &'a [usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&'a [usize]>,
    block_rows: usize,
    code4_lut: &'a [[u8; 4]; 256],
    pool: Option<&'a Arc<rayon::ThreadPool>>,
    lambda_use: f32,
    stage_timing: bool,
    stage_accum: &'a Mutex<PcgStageTimingAccum>,
}

impl PcgOperator<f32> for RrblupPcgOperator<'_> {
    fn apply(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), String> {
        let mut xmul_t = PcgMatvecTiming::default();
        let xp = pcg_x_mul_samples(
            &mut self.source,
            self.n_samples,
            self.row_flip,
            self.row_mean,
            self.row_inv_sd,
            self.sample_idx,
            self.full_sample_fast,
            self.packed_row_indices,
            self.block_rows,
            input,
            self.code4_lut,
            self.pool,
            if self.stage_timing {
                Some(&mut xmul_t)
            } else {
                None
            },
        )?;
        let mut xtmul_t = PcgMatvecTiming::default();
        let mut ap = pcg_xt_mul_rows(
            &mut self.source,
            self.n_samples,
            self.row_flip,
            self.row_mean,
            self.row_inv_sd,
            self.sample_idx,
            self.full_sample_fast,
            self.packed_row_indices,
            self.block_rows,
            &xp,
            self.code4_lut,
            self.pool,
            if self.stage_timing {
                Some(&mut xtmul_t)
            } else {
                None
            },
        )?;
        let mean_dot = self
            .train_row_mean
            .iter()
            .zip(input.iter())
            .map(|(mu, pj)| (*mu as f64) * (*pj as f64))
            .sum::<f64>() as f32;
        if let Some(tp) = self.pool {
            tp.install(|| {
                ap.par_iter_mut()
                    .zip(input.par_iter())
                    .zip(self.train_row_mean.par_iter())
                    .for_each(|((apj, pj), mu)| {
                        *apj -= (self.n_train as f32) * *mu * mean_dot;
                        *apj += self.lambda_use * *pj;
                    });
            });
        } else {
            for j in 0..ap.len() {
                ap[j] -= (self.n_train as f32) * self.train_row_mean[j] * mean_dot;
                ap[j] += self.lambda_use * input[j];
            }
        }
        output.copy_from_slice(&ap);
        if self.stage_timing {
            if let Ok(mut acc) = self.stage_accum.lock() {
                acc.decode_secs += xmul_t.decode_secs + xtmul_t.decode_secs;
                acc.xmul_secs += xmul_t.mul_secs;
                acc.xtmul_secs += xtmul_t.mul_secs;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RrblupPcgSpace {
    Dual,
    Primal,
}

impl RrblupPcgSpace {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "dual" | "sample" => Ok(Self::Dual),
            "primal" | "marker" | "snp" => Ok(Self::Primal),
            other => Err(format!(
                "Unsupported JX_RRBLUP_PCG_SPACE '{other}'; expected 'dual' or 'primal'."
            )),
        }
    }
}

#[inline]
fn row_centered_sum_squares_f32_to_f64(
    block: &[f32],
    rows: usize,
    cols: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> f64 {
    if rows == 0 || cols == 0 {
        return 0.0_f64;
    }
    let cols_f64 = cols as f64;
    let row_ss = |row: &[f32]| -> f64 {
        let mean = row_major_row_sum_f64(row) / cols_f64;
        let ss_raw = row_major_row_sumsq_f64(row);
        (ss_raw - cols_f64 * mean * mean).max(0.0_f64)
    };
    if let Some(tp) = pool.filter(|_| rows.saturating_mul(cols) >= 1_048_576) {
        tp.install(|| block.par_chunks_exact(cols).map(row_ss).sum::<f64>())
    } else {
        block.chunks_exact(cols).map(row_ss).sum::<f64>()
    }
}

struct RrblupDualPcgOperator<'a> {
    source: RrblupPcgSource<'a>,
    n_samples: usize,
    n_train: usize,
    m: usize,
    row_flip: &'a [bool],
    row_mean: &'a [f32],
    row_inv_sd: &'a [f32],
    sample_idx: &'a [usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&'a [usize]>,
    block_rows: usize,
    code4_lut: &'a [[u8; 4]; 256],
    pool: Option<&'a Arc<rayon::ThreadPool>>,
    lambda_use: f32,
    stage_timing: bool,
    stage_accum: &'a Mutex<PcgStageTimingAccum>,
    block_buf: Vec<f32>,
    tmp_buf: Vec<f32>,
    q_buf: Vec<f32>,
    sum_ss_global: &'a mut f64,
    sum_ss_captured: &'a mut bool,
}

impl PcgOperator<f32> for RrblupDualPcgOperator<'_> {
    fn apply(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), String> {
        if input.len() != self.n_train || output.len() != self.n_train {
            return Err(format!(
                "RrblupDualPcgOperator length mismatch: input={}, output={}, n_train={}",
                input.len(),
                output.len(),
                self.n_train
            ));
        }
        let n = self.n_train;
        if n == 0 {
            return Ok(());
        }
        let mean_p = (input.iter().map(|&v| v as f64).sum::<f64>() / (n as f64)) as f32;
        for i in 0..n {
            self.q_buf[i] = input[i] - mean_p;
        }
        output.fill(0.0_f32);

        let capture_ss = !*self.sum_ss_captured;
        let mut ss_acc = 0.0_f64;
        let mut decode_acc = 0.0_f64;
        let mut xmul_acc = 0.0_f64;
        let mut xtmul_acc = 0.0_f64;
        let row_step = self.block_rows.max(1).min(self.m.max(1));
        let use_double_buffer =
            matches!(self.source, RrblupPcgSource::Windowed { .. }) && self.m > row_step;

        if use_double_buffer {
            let source = &mut self.source;
            let n_samples = self.n_samples;
            let m = self.m;
            let row_flip = self.row_flip;
            let row_mean = self.row_mean;
            let row_inv_sd = self.row_inv_sd;
            let sample_idx = self.sample_idx;
            let full_sample_fast = self.full_sample_fast;
            let packed_row_indices = self.packed_row_indices;
            let code4_lut = self.code4_lut;
            let pool = self.pool;
            let stage_timing = self.stage_timing;
            let q_buf = self.q_buf.as_slice();
            let tmp_buf = self.tmp_buf.as_mut_slice();
            let pool_cloned = pool.cloned();
            let mut next_row = 0usize;
            let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
            let producer_err_bg = Arc::clone(&producer_err);
            run_double_buffer(
                2usize,
                || DecodedBlockBuffer {
                    row_start: 0,
                    row_end: 0,
                    decode_secs: 0.0,
                    block: vec![0.0_f32; row_step * n],
                },
                |buf| {
                    if next_row >= m {
                        return false;
                    }
                    let st = next_row;
                    let ed = (st + row_step).min(m);
                    let cur_rows = ed - st;
                    buf.row_start = st;
                    buf.row_end = ed;
                    let t_decode = if stage_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let blk_slice = &mut buf.block[..cur_rows * n];
                    if let Err(err) = decode_standardized_block_f32(
                        source,
                        n_samples,
                        row_flip,
                        row_mean,
                        row_inv_sd,
                        sample_idx,
                        full_sample_fast,
                        packed_row_indices,
                        st,
                        blk_slice,
                        code4_lut,
                        pool_cloned.as_ref(),
                    ) {
                        if let Ok(mut slot) = producer_err_bg.lock() {
                            *slot = Some(err);
                        }
                        buf.row_end = buf.row_start;
                        next_row = m;
                        return false;
                    }
                    buf.decode_secs = t_decode.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                    next_row = ed;
                    next_row < m
                },
                |buf| {
                    if let Ok(slot) = producer_err.lock() {
                        if let Some(err) = slot.as_ref() {
                            return Err(err.clone());
                        }
                    }
                    let cur_rows = buf.row_end.saturating_sub(buf.row_start);
                    if cur_rows == 0 {
                        return Ok(());
                    }
                    let blk_slice = &buf.block[..cur_rows * n];
                    decode_acc += buf.decode_secs;
                    if capture_ss {
                        ss_acc += row_centered_sum_squares_f32_to_f64(blk_slice, cur_rows, n, pool);
                    }
                    let tmp_slice = &mut tmp_buf[..cur_rows];
                    let t1 = if stage_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    row_major_block_mul_vec_f32(blk_slice, cur_rows, n, q_buf, tmp_slice, pool);
                    if let Some(ts) = t1 {
                        xmul_acc += ts.elapsed().as_secs_f64();
                    }
                    let t2 = if stage_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    row_major_block_t_mul_vec_accum_f32(
                        blk_slice, cur_rows, n, tmp_slice, output, pool,
                    );
                    if let Some(ts) = t2 {
                        xtmul_acc += ts.elapsed().as_secs_f64();
                    }
                    Ok::<(), String>(())
                },
            )?;
            let final_err = producer_err.lock().ok().and_then(|slot| slot.clone());
            if let Some(err) = final_err {
                return Err(err);
            }
        } else {
            let need = row_step.saturating_mul(n);
            if self.block_buf.len() < need {
                self.block_buf.resize(need, 0.0_f32);
            }
            for row_start in (0..self.m).step_by(row_step) {
                let cur_rows = (self.m - row_start).min(row_step);
                let blk_slice = &mut self.block_buf[..cur_rows * n];
                let t0 = if self.stage_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                decode_standardized_block_f32(
                    &mut self.source,
                    self.n_samples,
                    self.row_flip,
                    self.row_mean,
                    self.row_inv_sd,
                    self.sample_idx,
                    self.full_sample_fast,
                    self.packed_row_indices,
                    row_start,
                    blk_slice,
                    self.code4_lut,
                    self.pool,
                )?;
                if let Some(ts) = t0 {
                    decode_acc += ts.elapsed().as_secs_f64();
                }
                if capture_ss {
                    ss_acc +=
                        row_centered_sum_squares_f32_to_f64(blk_slice, cur_rows, n, self.pool);
                }
                let tmp_slice = &mut self.tmp_buf[..cur_rows];
                let t1 = if self.stage_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                row_major_block_mul_vec_f32(
                    blk_slice,
                    cur_rows,
                    n,
                    &self.q_buf,
                    tmp_slice,
                    self.pool,
                );
                if let Some(ts) = t1 {
                    xmul_acc += ts.elapsed().as_secs_f64();
                }
                let t2 = if self.stage_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                row_major_block_t_mul_vec_accum_f32(
                    blk_slice, cur_rows, n, tmp_slice, output, self.pool,
                );
                if let Some(ts) = t2 {
                    xtmul_acc += ts.elapsed().as_secs_f64();
                }
            }
        }
        if capture_ss {
            *self.sum_ss_global = ss_acc;
            *self.sum_ss_captured = true;
        }
        let mean_u = (output.iter().map(|&v| v as f64).sum::<f64>() / (n as f64)) as f32;
        for i in 0..n {
            output[i] = (output[i] - mean_u) + self.lambda_use * input[i];
        }
        if self.stage_timing {
            if let Ok(mut acc) = self.stage_accum.lock() {
                acc.decode_secs += decode_acc;
                acc.xmul_secs += xmul_acc;
                acc.xtmul_secs += xtmul_acc;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn rrblup_dual_recover_beta_and_test(
    source: &mut RrblupPcgSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    train_idx: &[usize],
    full_train_fast: bool,
    test_idx: &[usize],
    full_test_fast: bool,
    packed_row_indices: Option<&[usize]>,
    block_rows: usize,
    alpha_c: &[f32],
    y_mean: f64,
    need_sum_ss: bool,
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(Vec<f32>, f32, Vec<f64>, f64), String> {
    let m = row_mean.len();
    let n_train = train_idx.len();
    let n_test = test_idx.len();
    let row_step = block_rows.max(1).min(m.max(1));
    let inv_n_train = if n_train > 0 {
        1.0_f64 / (n_train as f64)
    } else {
        0.0_f64
    };
    let mut beta = vec![0.0_f32; m];
    let mut pred_test_f32 = vec![0.0_f32; n_test];
    let mut block_train = vec![0.0_f32; row_step.saturating_mul(n_train)];
    let mut block_test = if n_test > 0 {
        vec![0.0_f32; row_step.saturating_mul(n_test)]
    } else {
        Vec::new()
    };
    let mut dot_mean_beta = 0.0_f64;
    let mut sum_ss_global = 0.0_f64;

    for row_start in (0..m).step_by(row_step) {
        let cur_rows = (m - row_start).min(row_step);
        let row_end = row_start + cur_rows;
        let blk_train = &mut block_train[..cur_rows * n_train];
        decode_standardized_block_f32(
            source,
            n_samples,
            row_flip,
            row_mean,
            row_inv_sd,
            train_idx,
            full_train_fast,
            packed_row_indices,
            row_start,
            blk_train,
            code4_lut,
            pool,
        )?;
        if need_sum_ss {
            sum_ss_global +=
                row_centered_sum_squares_f32_to_f64(blk_train, cur_rows, n_train, pool);
        }
        let beta_blk = &mut beta[row_start..row_end];
        row_major_block_mul_vec_f32(blk_train, cur_rows, n_train, alpha_c, beta_blk, pool);
        let blk_dot: f64 = if let Some(tp) = pool.filter(|_| cur_rows * n_train >= 1_048_576) {
            tp.install(|| {
                beta_blk
                    .par_iter()
                    .enumerate()
                    .map(|(r, &bj)| {
                        let row = &blk_train[r * n_train..(r + 1) * n_train];
                        let row_mu = row_major_row_sum_f64(row) * inv_n_train;
                        row_mu * (bj as f64)
                    })
                    .sum::<f64>()
            })
        } else {
            beta_blk
                .iter()
                .enumerate()
                .map(|(r, &bj)| {
                    let row = &blk_train[r * n_train..(r + 1) * n_train];
                    let row_mu = row_major_row_sum_f64(row) * inv_n_train;
                    row_mu * (bj as f64)
                })
                .sum::<f64>()
        };
        dot_mean_beta += blk_dot;

        if n_test > 0 {
            let blk_test = &mut block_test[..cur_rows * n_test];
            decode_standardized_block_f32(
                source,
                n_samples,
                row_flip,
                row_mean,
                row_inv_sd,
                test_idx,
                full_test_fast,
                packed_row_indices,
                row_start,
                blk_test,
                code4_lut,
                pool,
            )?;
            row_major_block_t_mul_vec_accum_f32(
                blk_test,
                cur_rows,
                n_test,
                beta_blk,
                &mut pred_test_f32,
                pool,
            );
        }
    }
    let alpha_use = (y_mean - dot_mean_beta) as f32;
    let pred_test_ret: Vec<f64> = pred_test_f32
        .iter()
        .map(|&v| (v as f64) + (alpha_use as f64))
        .collect();
    Ok((beta, alpha_use, pred_test_ret, sum_ss_global))
}

#[allow(clippy::too_many_arguments)]
fn rrblup_dual_finalize_train_predictions(
    resident_packed: Option<&[u8]>,
    bytes_per_snp: usize,
    prefix: &str,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    train_idx: &[usize],
    full_train_fast: bool,
    train_pred_pick: Option<&[usize]>,
    packed_row_indices: Option<&[usize]>,
    row_step: usize,
    y_vec_f64: &[f64],
    alpha_c: &[f32],
    lambda_use: f32,
    beta: &[f32],
    alpha_use: f32,
    converged: bool,
    compute_trainvar: bool,
    code4_lut: &[[u8; 4]; 256],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(Vec<f64>, f64), String> {
    let need_train_pred_all = train_pred_pick.is_none();
    let need_train_pred_subset = train_pred_pick.map(|idx| !idx.is_empty()).unwrap_or(false);
    let need_train_pred_any = need_train_pred_all || need_train_pred_subset;
    let need_train_full = compute_trainvar || need_train_pred_all;

    if converged {
        let lam_f64 = lambda_use as f64;
        let pred_train_f64: Vec<f64> = y_vec_f64
            .iter()
            .zip(alpha_c.iter())
            .map(|(&yi, &ai)| yi - lam_f64 * (ai as f64))
            .collect();
        let pred_train_ret: Vec<f64> = if let Some(local_idx) = train_pred_pick {
            local_idx.iter().map(|&i| pred_train_f64[i]).collect()
        } else {
            pred_train_f64.clone()
        };
        let pve_trainvar = if compute_trainvar {
            let resid: Vec<f64> = y_vec_f64
                .iter()
                .zip(pred_train_f64.iter())
                .map(|(&y, &p)| y - p)
                .collect();
            let var_g = sample_var_f64(&pred_train_f64, pool_ref);
            let var_e = sample_var_f64(&resid, pool_ref);
            let denom = var_g + var_e;
            if denom.is_finite() && denom > 0.0 {
                var_g / denom
            } else {
                f64::NAN
            }
        } else {
            f64::NAN
        };
        return Ok((pred_train_ret, pve_trainvar));
    }

    if need_train_full {
        let mut pred_train_source =
            build_rrblup_source(resident_packed, bytes_per_snp, prefix, n_samples, row_step)?;
        let mut pred_train_full = pcg_x_mul_samples(
            &mut pred_train_source,
            n_samples,
            row_flip,
            row_mean,
            row_inv_sd,
            train_idx,
            full_train_fast,
            packed_row_indices,
            row_step,
            beta,
            code4_lut,
            pool_ref,
            None,
        )?;
        for v in &mut pred_train_full {
            *v += alpha_use;
        }
        let pred_train_f64: Vec<f64> = pred_train_full.iter().map(|v| *v as f64).collect();
        let pred_train_ret: Vec<f64> = if let Some(local_idx) = train_pred_pick {
            local_idx.iter().map(|&i| pred_train_f64[i]).collect()
        } else {
            pred_train_f64.clone()
        };
        let pve_trainvar = if compute_trainvar {
            let resid: Vec<f64> = y_vec_f64
                .iter()
                .zip(pred_train_f64.iter())
                .map(|(&y, &p)| y - p)
                .collect();
            let var_g = sample_var_f64(&pred_train_f64, pool_ref);
            let var_e = sample_var_f64(&resid, pool_ref);
            let denom = var_g + var_e;
            if denom.is_finite() && denom > 0.0 {
                var_g / denom
            } else {
                f64::NAN
            }
        } else {
            f64::NAN
        };
        return Ok((pred_train_ret, pve_trainvar));
    }

    if need_train_pred_any {
        if let Some(local_idx) = train_pred_pick {
            let train_pred_abs: Vec<usize> = local_idx.iter().map(|&i| train_idx[i]).collect();
            let train_pred_fast = is_identity_indices(&train_pred_abs, n_samples);
            let mut pred_train_sub_source =
                build_rrblup_source(resident_packed, bytes_per_snp, prefix, n_samples, row_step)?;
            let mut pred_train_sub = pcg_x_mul_samples(
                &mut pred_train_sub_source,
                n_samples,
                row_flip,
                row_mean,
                row_inv_sd,
                &train_pred_abs,
                train_pred_fast,
                packed_row_indices,
                row_step,
                beta,
                code4_lut,
                pool_ref,
                None,
            )?;
            for v in &mut pred_train_sub {
                *v += alpha_use;
            }
            let pred_train_ret = pred_train_sub.iter().map(|v| *v as f64).collect();
            return Ok((pred_train_ret, f64::NAN));
        }
    }
    Ok((Vec::new(), f64::NAN))
}

#[inline]
fn row_2bit_value_lut(flip: bool, mean_g: f32, inv_sd: f32) -> [f32; 4] {
    if flip {
        [
            (2.0_f32 - mean_g) * inv_sd,
            0.0_f32,
            (1.0_f32 - mean_g) * inv_sd,
            (0.0_f32 - mean_g) * inv_sd,
        ]
    } else {
        [
            (0.0_f32 - mean_g) * inv_sd,
            0.0_f32,
            (1.0_f32 - mean_g) * inv_sd,
            (2.0_f32 - mean_g) * inv_sd,
        ]
    }
}

/// Fused 2-bit multi-RHS dot product `t[c] = sum_s Z_row[s] * Q[s, c]` for compile-time `K`
/// active columns (`Q` laid out row-major as `padded_n x K`). Decodes each 2-bit byte once and
/// keeps all `K` accumulators in registers for optimal L1/SIMD throughput.
#[inline]
fn row_2bit_dot_const_k<const K: usize>(
    row: &[u8],
    q_full: &[f32],
    v_lut: &[f32; 4],
) -> [f32; K] {
    debug_assert_eq!(q_full.len(), row.len() * 4 * K);
    let mut acc = [0.0_f32; K];
    let lut = *v_lut;
    for (b, &byte_u8) in row.iter().enumerate() {
        let byte = byte_u8 as usize;
        let v0 = lut[byte & 3];
        let v1 = lut[(byte >> 2) & 3];
        let v2 = lut[(byte >> 4) & 3];
        let v3 = lut[byte >> 6];
        let base = b * 4 * K;
        let q0 = &q_full[base..base + K];
        let q1 = &q_full[base + K..base + 2 * K];
        let q2 = &q_full[base + 2 * K..base + 3 * K];
        let q3 = &q_full[base + 3 * K..base + 4 * K];
        for c in 0..K {
            acc[c] += v0 * q0[c] + v1 * q1[c] + v2 * q2[c] + v3 * q3[c];
        }
    }
    acc
}

/// Fused 2-bit multi-RHS AXPY `U[s, c] += scale[c] * Z_row[s]` for compile-time `K` columns.
#[inline]
fn row_2bit_axpy_const_k<const K: usize>(
    row: &[u8],
    scale: &[f32; K],
    v_lut: &[f32; 4],
    u_local: &mut [f32],
) {
    debug_assert_eq!(u_local.len(), row.len() * 4 * K);
    if scale.iter().all(|&v| v == 0.0_f32) {
        return;
    }
    let mut tv = [[0.0_f32; K]; 4];
    for c in 0..K {
        let sc = scale[c];
        tv[0][c] = sc * v_lut[0];
        tv[2][c] = sc * v_lut[2];
        tv[3][c] = sc * v_lut[3];
    }
    for (b, &byte_u8) in row.iter().enumerate() {
        let byte = byte_u8 as usize;
        let base = b * 4 * K;
        let t0 = &tv[byte & 3];
        let t1 = &tv[(byte >> 2) & 3];
        let t2 = &tv[(byte >> 4) & 3];
        let t3 = &tv[byte >> 6];
        let u4 = &mut u_local[base..base + 4 * K];
        for c in 0..K {
            u4[c] += t0[c];
        }
        for c in 0..K {
            u4[K + c] += t1[c];
        }
        for c in 0..K {
            u4[2 * K + c] += t2[c];
        }
        for c in 0..K {
            u4[3 * K + c] += t3[c];
        }
    }
}

#[inline]
fn row_2bit_dot_dyn_k(row: &[u8], q_full: &[f32], v_lut: &[f32; 4], k: usize, out: &mut [f32]) {
    debug_assert_eq!(q_full.len(), row.len() * 4 * k);
    debug_assert_eq!(out.len(), k);
    out.fill(0.0_f32);
    let lut = *v_lut;
    for (b, &byte_u8) in row.iter().enumerate() {
        let byte = byte_u8 as usize;
        let v0 = lut[byte & 3];
        let v1 = lut[(byte >> 2) & 3];
        let v2 = lut[(byte >> 4) & 3];
        let v3 = lut[byte >> 6];
        let base = b * 4 * k;
        let q0 = &q_full[base..base + k];
        let q1 = &q_full[base + k..base + 2 * k];
        let q2 = &q_full[base + 2 * k..base + 3 * k];
        let q3 = &q_full[base + 3 * k..base + 4 * k];
        for c in 0..k {
            out[c] += v0 * q0[c] + v1 * q1[c] + v2 * q2[c] + v3 * q3[c];
        }
    }
}

#[inline]
fn row_2bit_axpy_dyn_k(
    row: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    k: usize,
    tv_buf: &mut [f32],
    u_local: &mut [f32],
) {
    debug_assert_eq!(u_local.len(), row.len() * 4 * k);
    debug_assert_eq!(tv_buf.len(), 4 * k);
    if scale.iter().all(|&v| v == 0.0_f32) {
        return;
    }
    for c in 0..k {
        let sc = scale[c];
        tv_buf[c] = sc * v_lut[0];
        tv_buf[k + c] = 0.0_f32;
        tv_buf[2 * k + c] = sc * v_lut[2];
        tv_buf[3 * k + c] = sc * v_lut[3];
    }
    for (b, &byte_u8) in row.iter().enumerate() {
        let byte = byte_u8 as usize;
        let base = b * 4 * k;
        let o0 = (byte & 3) * k;
        let o1 = ((byte >> 2) & 3) * k;
        let o2 = ((byte >> 4) & 3) * k;
        let o3 = (byte >> 6) * k;
        let u4 = &mut u_local[base..base + 4 * k];
        for c in 0..k {
            u4[c] += tv_buf[o0 + c];
        }
        for c in 0..k {
            u4[k + c] += tv_buf[o1 + c];
        }
        for c in 0..k {
            u4[2 * k + c] += tv_buf[o2 + c];
        }
        for c in 0..k {
            u4[3 * k + c] += tv_buf[o3 + c];
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn row_2bit_tile_dot_soa_scalar_const_k<const K: usize>(
    row_tile: &[u8],
    q_soa: &[f32],
    s_len: usize,
    v_lut: &[f32; 4],
    t_out: &mut [f64],
) {
    debug_assert_eq!(s_len, row_tile.len() * 4);
    debug_assert!(q_soa.len() >= K * s_len);
    debug_assert!(t_out.len() >= K);
    let lut = *v_lut;
    let mut acc = [[0.0_f32; 4]; K];
    for (b, &byte_u8) in row_tile.iter().enumerate() {
        let byte = byte_u8 as usize;
        let v0 = lut[byte & 3];
        let v1 = lut[(byte >> 2) & 3];
        let v2 = lut[(byte >> 4) & 3];
        let v3 = lut[byte >> 6];
        let s = b * 4;
        for c in 0..K {
            let q = &q_soa[c * s_len + s..c * s_len + s + 4];
            acc[c][0] += v0 * q[0];
            acc[c][1] += v1 * q[1];
            acc[c][2] += v2 * q[2];
            acc[c][3] += v3 * q[3];
        }
    }
    for c in 0..K {
        t_out[c] += (acc[c][0] as f64 + acc[c][1] as f64)
            + (acc[c][2] as f64 + acc[c][3] as f64);
    }
}

#[inline]
fn row_2bit_tile_dot_soa_scalar_dyn_k(
    row_tile: &[u8],
    q_soa: &[f32],
    s_len: usize,
    k_act: usize,
    v_lut: &[f32; 4],
    t_out: &mut [f64],
) {
    let lut = *v_lut;
    for c in 0..k_act {
        let q_col = &q_soa[c * s_len..(c + 1) * s_len];
        let mut a0 = 0.0_f32;
        let mut a1 = 0.0_f32;
        let mut a2 = 0.0_f32;
        let mut a3 = 0.0_f32;
        for (b, &byte_u8) in row_tile.iter().enumerate() {
            let byte = byte_u8 as usize;
            let s = b * 4;
            a0 += lut[byte & 3] * q_col[s];
            a1 += lut[(byte >> 2) & 3] * q_col[s + 1];
            a2 += lut[(byte >> 4) & 3] * q_col[s + 2];
            a3 += lut[byte >> 6] * q_col[s + 3];
        }
        t_out[c] += (a0 as f64 + a1 as f64) + (a2 as f64 + a3 as f64);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn row_2bit_tile_axpy_soa_scalar_const_k<const K: usize>(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    u_soa: &mut [f32],
    s_len: usize,
) {
    debug_assert_eq!(s_len, row_tile.len() * 4);
    debug_assert!(u_soa.len() >= K * s_len);
    debug_assert!(scale.len() >= K);
    let lut = *v_lut;
    let mut sc = [0.0_f32; K];
    sc.copy_from_slice(&scale[..K]);
    for (b, &byte_u8) in row_tile.iter().enumerate() {
        let byte = byte_u8 as usize;
        let v0 = lut[byte & 3];
        let v1 = lut[(byte >> 2) & 3];
        let v2 = lut[(byte >> 4) & 3];
        let v3 = lut[byte >> 6];
        let s = b * 4;
        for c in 0..K {
            let s_c = sc[c];
            let u = &mut u_soa[c * s_len + s..c * s_len + s + 4];
            u[0] += s_c * v0;
            u[1] += s_c * v1;
            u[2] += s_c * v2;
            u[3] += s_c * v3;
        }
    }
}

#[inline]
fn row_2bit_tile_axpy_soa_scalar_dyn_k(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    u_soa: &mut [f32],
    s_len: usize,
    k_act: usize,
) {
    let lut = *v_lut;
    for c in 0..k_act {
        let s_c = scale[c];
        if s_c == 0.0_f32 {
            continue;
        }
        let tv = [s_c * lut[0], 0.0_f32, s_c * lut[2], s_c * lut[3]];
        let u_col = &mut u_soa[c * s_len..(c + 1) * s_len];
        for (b, &byte_u8) in row_tile.iter().enumerate() {
            let byte = byte_u8 as usize;
            let s = b * 4;
            u_col[s] += tv[byte & 3];
            u_col[s + 1] += tv[(byte >> 2) & 3];
            u_col[s + 2] += tv[(byte >> 4) & 3];
            u_col[s + 3] += tv[byte >> 6];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_2bit_tile_dot_soa_avx2_const_k<const K: usize>(
    row_tile: &[u8],
    q_soa: &[f32],
    s_len: usize,
    v_lut: &[f32; 4],
    t_out: &mut [f64],
) {
    use std::arch::x86_64::*;
    let lut = *v_lut;
    let mut acc = [_mm256_setzero_ps(); K];
    let q_base = q_soa.as_ptr();
    let pairs = row_tile.len() / 2;
    for p in 0..pairs {
        let b0 = *row_tile.get_unchecked(p * 2) as usize;
        let b1 = *row_tile.get_unchecked(p * 2 + 1) as usize;
        let vals = [
            lut[b0 & 3],
            lut[(b0 >> 2) & 3],
            lut[(b0 >> 4) & 3],
            lut[b0 >> 6],
            lut[b1 & 3],
            lut[(b1 >> 2) & 3],
            lut[(b1 >> 4) & 3],
            lut[b1 >> 6],
        ];
        let v_vec = _mm256_loadu_ps(vals.as_ptr());
        let s = p * 8;
        for c in 0..K {
            let q_vec = _mm256_loadu_ps(q_base.add(c * s_len + s));
            acc[c] = _mm256_fmadd_ps(v_vec, q_vec, acc[c]);
        }
    }
    let mut tmp = [0.0_f32; 8];
    for c in 0..K {
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc[c]);
        t_out[c] += (tmp[0] as f64 + tmp[1] as f64)
            + (tmp[2] as f64 + tmp[3] as f64)
            + (tmp[4] as f64 + tmp[5] as f64)
            + (tmp[6] as f64 + tmp[7] as f64);
    }
    if row_tile.len() & 1 == 1 {
        let b = row_tile.len() - 1;
        let byte = *row_tile.get_unchecked(b) as usize;
        let v0 = lut[byte & 3];
        let v1 = lut[(byte >> 2) & 3];
        let v2 = lut[(byte >> 4) & 3];
        let v3 = lut[byte >> 6];
        let s = b * 4;
        for c in 0..K {
            let qp = q_base.add(c * s_len + s);
            t_out[c] += (v0 * *qp) as f64
                + (v1 * *qp.add(1)) as f64
                + (v2 * *qp.add(2)) as f64
                + (v3 * *qp.add(3)) as f64;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_2bit_tile_axpy_soa_avx2_const_k<const K: usize>(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    u_soa: &mut [f32],
    s_len: usize,
) {
    use std::arch::x86_64::*;
    let lut = *v_lut;
    let mut sc_vec = [_mm256_setzero_ps(); K];
    for c in 0..K {
        sc_vec[c] = _mm256_set1_ps(*scale.get_unchecked(c));
    }
    let u_base = u_soa.as_mut_ptr();
    let pairs = row_tile.len() / 2;
    for p in 0..pairs {
        let b0 = *row_tile.get_unchecked(p * 2) as usize;
        let b1 = *row_tile.get_unchecked(p * 2 + 1) as usize;
        let vals = [
            lut[b0 & 3],
            lut[(b0 >> 2) & 3],
            lut[(b0 >> 4) & 3],
            lut[b0 >> 6],
            lut[b1 & 3],
            lut[(b1 >> 2) & 3],
            lut[(b1 >> 4) & 3],
            lut[b1 >> 6],
        ];
        let v_vec = _mm256_loadu_ps(vals.as_ptr());
        let s = p * 8;
        for c in 0..K {
            let up = u_base.add(c * s_len + s);
            let u_vec = _mm256_loadu_ps(up);
            let res = _mm256_fmadd_ps(v_vec, sc_vec[c], u_vec);
            _mm256_storeu_ps(up, res);
        }
    }
    if row_tile.len() & 1 == 1 {
        let b = row_tile.len() - 1;
        let byte = *row_tile.get_unchecked(b) as usize;
        let v0 = lut[byte & 3];
        let v1 = lut[(byte >> 2) & 3];
        let v2 = lut[(byte >> 4) & 3];
        let v3 = lut[byte >> 6];
        let s = b * 4;
        for c in 0..K {
            let sc = *scale.get_unchecked(c);
            let up = u_base.add(c * s_len + s);
            *up += sc * v0;
            *up.add(1) += sc * v1;
            *up.add(2) += sc * v2;
            *up.add(3) += sc * v3;
        }
    }
}

#[cfg(target_arch = "aarch64")]
const fn build_bed2bit_neon_tbl_idx() -> [[u8; 16]; 256] {
    let mut tbl = [[0u8; 16]; 256];
    let mut b = 0usize;
    while b < 256 {
        let c0 = ((b & 3) * 4) as u8;
        let c1 = (((b >> 2) & 3) * 4) as u8;
        let c2 = (((b >> 4) & 3) * 4) as u8;
        let c3 = (((b >> 6) & 3) * 4) as u8;
        tbl[b] = [
            c0,
            c0 + 1,
            c0 + 2,
            c0 + 3,
            c1,
            c1 + 1,
            c1 + 2,
            c1 + 3,
            c2,
            c2 + 1,
            c2 + 2,
            c2 + 3,
            c3,
            c3 + 1,
            c3 + 2,
            c3 + 3,
        ];
        b += 1;
    }
    tbl
}

#[cfg(target_arch = "aarch64")]
static BED2BIT_NEON_TBL_IDX: [[u8; 16]; 256] = build_bed2bit_neon_tbl_idx();

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn row_2bit_tile_dot_soa_neon_const_k<const K: usize>(
    row_tile: &[u8],
    q_soa: &[f32],
    s_len: usize,
    v_lut: &[f32; 4],
    t_out: &mut [f64],
) {
    use std::arch::aarch64::*;
    debug_assert_eq!(s_len, row_tile.len() * 4);
    debug_assert!(q_soa.len() >= K * s_len);
    debug_assert!(t_out.len() >= K);
    let lut_bytes = vreinterpretq_u8_f32(vld1q_f32(v_lut.as_ptr()));
    let mut acc0 = [vdupq_n_f32(0.0); K];
    let mut acc1 = [vdupq_n_f32(0.0); K];
    let q_base = q_soa.as_ptr();
    let pairs = row_tile.len() / 2;
    for p in 0..pairs {
        let b0 = *row_tile.get_unchecked(p * 2) as usize;
        let b1 = *row_tile.get_unchecked(p * 2 + 1) as usize;
        let idx0 = vld1q_u8(BED2BIT_NEON_TBL_IDX.get_unchecked(b0).as_ptr());
        let idx1 = vld1q_u8(BED2BIT_NEON_TBL_IDX.get_unchecked(b1).as_ptr());
        let v0 = vreinterpretq_f32_u8(vqtbl1q_u8(lut_bytes, idx0));
        let v1 = vreinterpretq_f32_u8(vqtbl1q_u8(lut_bytes, idx1));
        let s = p * 8;
        for c in 0..K {
            let qp = q_base.add(c * s_len + s);
            let q0 = vld1q_f32(qp);
            let q1 = vld1q_f32(qp.add(4));
            acc0[c] = vfmaq_f32(acc0[c], v0, q0);
            acc1[c] = vfmaq_f32(acc1[c], v1, q1);
        }
    }
    if row_tile.len() & 1 == 1 {
        let b = row_tile.len() - 1;
        let byte = *row_tile.get_unchecked(b) as usize;
        let idx = vld1q_u8(BED2BIT_NEON_TBL_IDX.get_unchecked(byte).as_ptr());
        let v_vec = vreinterpretq_f32_u8(vqtbl1q_u8(lut_bytes, idx));
        let s = b * 4;
        for c in 0..K {
            let q_vec = vld1q_f32(q_base.add(c * s_len + s));
            acc0[c] = vfmaq_f32(acc0[c], v_vec, q_vec);
        }
    }
    let mut tmp0 = [0.0_f32; 4];
    let mut tmp1 = [0.0_f32; 4];
    for c in 0..K {
        vst1q_f32(tmp0.as_mut_ptr(), acc0[c]);
        vst1q_f32(tmp1.as_mut_ptr(), acc1[c]);
        t_out[c] += ((tmp0[0] as f64 + tmp0[1] as f64) + (tmp0[2] as f64 + tmp0[3] as f64))
            + ((tmp1[0] as f64 + tmp1[1] as f64) + (tmp1[2] as f64 + tmp1[3] as f64));
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn row_2bit_tile_axpy_soa_neon_const_k<const K: usize>(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    u_soa: &mut [f32],
    s_len: usize,
) {
    use std::arch::aarch64::*;
    debug_assert_eq!(s_len, row_tile.len() * 4);
    debug_assert!(u_soa.len() >= K * s_len);
    debug_assert!(scale.len() >= K);
    let lut_bytes = vreinterpretq_u8_f32(vld1q_f32(v_lut.as_ptr()));
    let mut sc_vec = [vdupq_n_f32(0.0); K];
    for c in 0..K {
        sc_vec[c] = vdupq_n_f32(*scale.get_unchecked(c));
    }
    let u_base = u_soa.as_mut_ptr();
    let pairs = row_tile.len() / 2;
    for p in 0..pairs {
        let b0 = *row_tile.get_unchecked(p * 2) as usize;
        let b1 = *row_tile.get_unchecked(p * 2 + 1) as usize;
        let idx0 = vld1q_u8(BED2BIT_NEON_TBL_IDX.get_unchecked(b0).as_ptr());
        let idx1 = vld1q_u8(BED2BIT_NEON_TBL_IDX.get_unchecked(b1).as_ptr());
        let v0 = vreinterpretq_f32_u8(vqtbl1q_u8(lut_bytes, idx0));
        let v1 = vreinterpretq_f32_u8(vqtbl1q_u8(lut_bytes, idx1));
        let s = p * 8;
        for c in 0..K {
            let up = u_base.add(c * s_len + s);
            let u0 = vld1q_f32(up);
            let u1 = vld1q_f32(up.add(4));
            vst1q_f32(up, vfmaq_f32(u0, v0, sc_vec[c]));
            vst1q_f32(up.add(4), vfmaq_f32(u1, v1, sc_vec[c]));
        }
    }
    if row_tile.len() & 1 == 1 {
        let b = row_tile.len() - 1;
        let byte = *row_tile.get_unchecked(b) as usize;
        let idx = vld1q_u8(BED2BIT_NEON_TBL_IDX.get_unchecked(byte).as_ptr());
        let v_vec = vreinterpretq_f32_u8(vqtbl1q_u8(lut_bytes, idx));
        let s = b * 4;
        for c in 0..K {
            let up = u_base.add(c * s_len + s);
            let u_vec = vld1q_f32(up);
            vst1q_f32(up, vfmaq_f32(u_vec, v_vec, sc_vec[c]));
        }
    }
}

#[inline]
pub(crate) fn row_2bit_tile_dot_soa_dispatch(
    row_tile: &[u8],
    q_soa: &[f32],
    s_len: usize,
    k_act: usize,
    v_lut: &[f32; 4],
    t_out: &mut [f64],
    use_avx2: bool,
) {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx2;
        unsafe {
            match k_act {
                1 => row_2bit_tile_dot_soa_neon_const_k::<1>(row_tile, q_soa, s_len, v_lut, t_out),
                2 => row_2bit_tile_dot_soa_neon_const_k::<2>(row_tile, q_soa, s_len, v_lut, t_out),
                3 => row_2bit_tile_dot_soa_neon_const_k::<3>(row_tile, q_soa, s_len, v_lut, t_out),
                4 => row_2bit_tile_dot_soa_neon_const_k::<4>(row_tile, q_soa, s_len, v_lut, t_out),
                5 => row_2bit_tile_dot_soa_neon_const_k::<5>(row_tile, q_soa, s_len, v_lut, t_out),
                6 => row_2bit_tile_dot_soa_neon_const_k::<6>(row_tile, q_soa, s_len, v_lut, t_out),
                7 => row_2bit_tile_dot_soa_neon_const_k::<7>(row_tile, q_soa, s_len, v_lut, t_out),
                8 => row_2bit_tile_dot_soa_neon_const_k::<8>(row_tile, q_soa, s_len, v_lut, t_out),
                _ => row_2bit_tile_dot_soa_scalar_dyn_k(row_tile, q_soa, s_len, k_act, v_lut, t_out),
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                match k_act {
                    1 => row_2bit_tile_dot_soa_avx2_const_k::<1>(row_tile, q_soa, s_len, v_lut, t_out),
                    2 => row_2bit_tile_dot_soa_avx2_const_k::<2>(row_tile, q_soa, s_len, v_lut, t_out),
                    3 => row_2bit_tile_dot_soa_avx2_const_k::<3>(row_tile, q_soa, s_len, v_lut, t_out),
                    4 => row_2bit_tile_dot_soa_avx2_const_k::<4>(row_tile, q_soa, s_len, v_lut, t_out),
                    5 => row_2bit_tile_dot_soa_avx2_const_k::<5>(row_tile, q_soa, s_len, v_lut, t_out),
                    6 => row_2bit_tile_dot_soa_avx2_const_k::<6>(row_tile, q_soa, s_len, v_lut, t_out),
                    7 => row_2bit_tile_dot_soa_avx2_const_k::<7>(row_tile, q_soa, s_len, v_lut, t_out),
                    8 => row_2bit_tile_dot_soa_avx2_const_k::<8>(row_tile, q_soa, s_len, v_lut, t_out),
                    _ => row_2bit_tile_dot_soa_scalar_dyn_k(row_tile, q_soa, s_len, k_act, v_lut, t_out),
                }
            }
            return;
        }
        let _ = use_avx2;
        match k_act {
            1 => row_2bit_tile_dot_soa_scalar_const_k::<1>(row_tile, q_soa, s_len, v_lut, t_out),
            2 => row_2bit_tile_dot_soa_scalar_const_k::<2>(row_tile, q_soa, s_len, v_lut, t_out),
            3 => row_2bit_tile_dot_soa_scalar_const_k::<3>(row_tile, q_soa, s_len, v_lut, t_out),
            4 => row_2bit_tile_dot_soa_scalar_const_k::<4>(row_tile, q_soa, s_len, v_lut, t_out),
            5 => row_2bit_tile_dot_soa_scalar_const_k::<5>(row_tile, q_soa, s_len, v_lut, t_out),
            6 => row_2bit_tile_dot_soa_scalar_const_k::<6>(row_tile, q_soa, s_len, v_lut, t_out),
            7 => row_2bit_tile_dot_soa_scalar_const_k::<7>(row_tile, q_soa, s_len, v_lut, t_out),
            8 => row_2bit_tile_dot_soa_scalar_const_k::<8>(row_tile, q_soa, s_len, v_lut, t_out),
            _ => row_2bit_tile_dot_soa_scalar_dyn_k(row_tile, q_soa, s_len, k_act, v_lut, t_out),
        }
    }
}

#[inline]
pub(crate) fn row_2bit_tile_axpy_soa_dispatch(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    u_soa: &mut [f32],
    s_len: usize,
    k_act: usize,
    use_avx2: bool,
) {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx2;
        unsafe {
            match k_act {
                1 => row_2bit_tile_axpy_soa_neon_const_k::<1>(row_tile, scale, v_lut, u_soa, s_len),
                2 => row_2bit_tile_axpy_soa_neon_const_k::<2>(row_tile, scale, v_lut, u_soa, s_len),
                3 => row_2bit_tile_axpy_soa_neon_const_k::<3>(row_tile, scale, v_lut, u_soa, s_len),
                4 => row_2bit_tile_axpy_soa_neon_const_k::<4>(row_tile, scale, v_lut, u_soa, s_len),
                5 => row_2bit_tile_axpy_soa_neon_const_k::<5>(row_tile, scale, v_lut, u_soa, s_len),
                6 => row_2bit_tile_axpy_soa_neon_const_k::<6>(row_tile, scale, v_lut, u_soa, s_len),
                7 => row_2bit_tile_axpy_soa_neon_const_k::<7>(row_tile, scale, v_lut, u_soa, s_len),
                8 => row_2bit_tile_axpy_soa_neon_const_k::<8>(row_tile, scale, v_lut, u_soa, s_len),
                _ => row_2bit_tile_axpy_soa_scalar_dyn_k(row_tile, scale, v_lut, u_soa, s_len, k_act),
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                match k_act {
                    1 => row_2bit_tile_axpy_soa_avx2_const_k::<1>(row_tile, scale, v_lut, u_soa, s_len),
                    2 => row_2bit_tile_axpy_soa_avx2_const_k::<2>(row_tile, scale, v_lut, u_soa, s_len),
                    3 => row_2bit_tile_axpy_soa_avx2_const_k::<3>(row_tile, scale, v_lut, u_soa, s_len),
                    4 => row_2bit_tile_axpy_soa_avx2_const_k::<4>(row_tile, scale, v_lut, u_soa, s_len),
                    5 => row_2bit_tile_axpy_soa_avx2_const_k::<5>(row_tile, scale, v_lut, u_soa, s_len),
                    6 => row_2bit_tile_axpy_soa_avx2_const_k::<6>(row_tile, scale, v_lut, u_soa, s_len),
                    7 => row_2bit_tile_axpy_soa_avx2_const_k::<7>(row_tile, scale, v_lut, u_soa, s_len),
                    8 => row_2bit_tile_axpy_soa_avx2_const_k::<8>(row_tile, scale, v_lut, u_soa, s_len),
                    _ => row_2bit_tile_axpy_soa_scalar_dyn_k(row_tile, scale, v_lut, u_soa, s_len, k_act),
                }
            }
            return;
        }
        let _ = use_avx2;
        match k_act {
            1 => row_2bit_tile_axpy_soa_scalar_const_k::<1>(row_tile, scale, v_lut, u_soa, s_len),
            2 => row_2bit_tile_axpy_soa_scalar_const_k::<2>(row_tile, scale, v_lut, u_soa, s_len),
            3 => row_2bit_tile_axpy_soa_scalar_const_k::<3>(row_tile, scale, v_lut, u_soa, s_len),
            4 => row_2bit_tile_axpy_soa_scalar_const_k::<4>(row_tile, scale, v_lut, u_soa, s_len),
            5 => row_2bit_tile_axpy_soa_scalar_const_k::<5>(row_tile, scale, v_lut, u_soa, s_len),
            6 => row_2bit_tile_axpy_soa_scalar_const_k::<6>(row_tile, scale, v_lut, u_soa, s_len),
            7 => row_2bit_tile_axpy_soa_scalar_const_k::<7>(row_tile, scale, v_lut, u_soa, s_len),
            8 => row_2bit_tile_axpy_soa_scalar_const_k::<8>(row_tile, scale, v_lut, u_soa, s_len),
            _ => row_2bit_tile_axpy_soa_scalar_dyn_k(row_tile, scale, v_lut, u_soa, s_len, k_act),
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn row_2bit_tile_axpy_soa_masked_scalar_const_k<const K: usize>(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    mask: &[f32],
    u_soa: &mut [f32],
    s_len: usize,
) {
    debug_assert_eq!(s_len, row_tile.len() * 4);
    debug_assert_eq!(mask.len(), s_len);
    debug_assert!(u_soa.len() >= K * s_len);
    debug_assert!(scale.len() >= K);
    let lut = *v_lut;
    let mut sc = [0.0_f32; K];
    sc.copy_from_slice(&scale[..K]);
    for (b, &byte_u8) in row_tile.iter().enumerate() {
        let byte = byte_u8 as usize;
        let s = b * 4;
        let m = &mask[s..s + 4];
        let v0 = lut[byte & 3] * m[0];
        let v1 = lut[(byte >> 2) & 3] * m[1];
        let v2 = lut[(byte >> 4) & 3] * m[2];
        let v3 = lut[byte >> 6] * m[3];
        for c in 0..K {
            let s_c = sc[c];
            let u = &mut u_soa[c * s_len + s..c * s_len + s + 4];
            u[0] += s_c * v0;
            u[1] += s_c * v1;
            u[2] += s_c * v2;
            u[3] += s_c * v3;
        }
    }
}

#[inline]
fn row_2bit_tile_axpy_soa_masked_scalar_dyn_k(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    mask: &[f32],
    u_soa: &mut [f32],
    s_len: usize,
    k_act: usize,
) {
    debug_assert_eq!(s_len, row_tile.len() * 4);
    debug_assert_eq!(mask.len(), s_len);
    let lut = *v_lut;
    for c in 0..k_act {
        let s_c = scale[c];
        if s_c == 0.0_f32 {
            continue;
        }
        let tv = [s_c * lut[0], 0.0_f32, s_c * lut[2], s_c * lut[3]];
        let u_col = &mut u_soa[c * s_len..(c + 1) * s_len];
        for (b, &byte_u8) in row_tile.iter().enumerate() {
            let byte = byte_u8 as usize;
            let s = b * 4;
            u_col[s] += tv[byte & 3] * mask[s];
            u_col[s + 1] += tv[(byte >> 2) & 3] * mask[s + 1];
            u_col[s + 2] += tv[(byte >> 4) & 3] * mask[s + 2];
            u_col[s + 3] += tv[byte >> 6] * mask[s + 3];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_2bit_tile_axpy_soa_masked_avx2_const_k<const K: usize>(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    mask: &[f32],
    u_soa: &mut [f32],
    s_len: usize,
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(s_len, row_tile.len() * 4);
    debug_assert_eq!(mask.len(), s_len);
    let lut = *v_lut;
    let mut sc_vec = [_mm256_setzero_ps(); K];
    for c in 0..K {
        sc_vec[c] = _mm256_set1_ps(*scale.get_unchecked(c));
    }
    let u_base = u_soa.as_mut_ptr();
    let m_base = mask.as_ptr();
    let pairs = row_tile.len() / 2;
    for p in 0..pairs {
        let b0 = *row_tile.get_unchecked(p * 2) as usize;
        let b1 = *row_tile.get_unchecked(p * 2 + 1) as usize;
        let vals = [
            lut[b0 & 3],
            lut[(b0 >> 2) & 3],
            lut[(b0 >> 4) & 3],
            lut[b0 >> 6],
            lut[b1 & 3],
            lut[(b1 >> 2) & 3],
            lut[(b1 >> 4) & 3],
            lut[b1 >> 6],
        ];
        let s = p * 8;
        let v_vec = _mm256_mul_ps(_mm256_loadu_ps(vals.as_ptr()), _mm256_loadu_ps(m_base.add(s)));
        for c in 0..K {
            let up = u_base.add(c * s_len + s);
            let u_vec = _mm256_loadu_ps(up);
            let res = _mm256_fmadd_ps(v_vec, sc_vec[c], u_vec);
            _mm256_storeu_ps(up, res);
        }
    }
    if row_tile.len() & 1 == 1 {
        let b = row_tile.len() - 1;
        let byte = *row_tile.get_unchecked(b) as usize;
        let s = b * 4;
        let mp = m_base.add(s);
        let v0 = lut[byte & 3] * *mp;
        let v1 = lut[(byte >> 2) & 3] * *mp.add(1);
        let v2 = lut[(byte >> 4) & 3] * *mp.add(2);
        let v3 = lut[byte >> 6] * *mp.add(3);
        for c in 0..K {
            let sc = *scale.get_unchecked(c);
            let up = u_base.add(c * s_len + s);
            *up += sc * v0;
            *up.add(1) += sc * v1;
            *up.add(2) += sc * v2;
            *up.add(3) += sc * v3;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn row_2bit_tile_axpy_soa_masked_neon_const_k<const K: usize>(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    mask: &[f32],
    u_soa: &mut [f32],
    s_len: usize,
) {
    use std::arch::aarch64::*;
    debug_assert_eq!(s_len, row_tile.len() * 4);
    debug_assert_eq!(mask.len(), s_len);
    debug_assert!(u_soa.len() >= K * s_len);
    debug_assert!(scale.len() >= K);
    let lut_bytes = vreinterpretq_u8_f32(vld1q_f32(v_lut.as_ptr()));
    let mut sc_vec = [vdupq_n_f32(0.0); K];
    for c in 0..K {
        sc_vec[c] = vdupq_n_f32(*scale.get_unchecked(c));
    }
    let u_base = u_soa.as_mut_ptr();
    let m_base = mask.as_ptr();
    let pairs = row_tile.len() / 2;
    for p in 0..pairs {
        let b0 = *row_tile.get_unchecked(p * 2) as usize;
        let b1 = *row_tile.get_unchecked(p * 2 + 1) as usize;
        let idx0 = vld1q_u8(BED2BIT_NEON_TBL_IDX.get_unchecked(b0).as_ptr());
        let idx1 = vld1q_u8(BED2BIT_NEON_TBL_IDX.get_unchecked(b1).as_ptr());
        let s = p * 8;
        let mp = m_base.add(s);
        let m0 = vld1q_f32(mp);
        let m1 = vld1q_f32(mp.add(4));
        let v0 = vmulq_f32(vreinterpretq_f32_u8(vqtbl1q_u8(lut_bytes, idx0)), m0);
        let v1 = vmulq_f32(vreinterpretq_f32_u8(vqtbl1q_u8(lut_bytes, idx1)), m1);
        for c in 0..K {
            let up = u_base.add(c * s_len + s);
            let u0 = vld1q_f32(up);
            let u1 = vld1q_f32(up.add(4));
            vst1q_f32(up, vfmaq_f32(u0, v0, sc_vec[c]));
            vst1q_f32(up.add(4), vfmaq_f32(u1, v1, sc_vec[c]));
        }
    }
    if row_tile.len() & 1 == 1 {
        let b = row_tile.len() - 1;
        let byte = *row_tile.get_unchecked(b) as usize;
        let idx = vld1q_u8(BED2BIT_NEON_TBL_IDX.get_unchecked(byte).as_ptr());
        let s = b * 4;
        let m_vec = vld1q_f32(m_base.add(s));
        let v_vec = vmulq_f32(vreinterpretq_f32_u8(vqtbl1q_u8(lut_bytes, idx)), m_vec);
        for c in 0..K {
            let up = u_base.add(c * s_len + s);
            let u_vec = vld1q_f32(up);
            vst1q_f32(up, vfmaq_f32(u_vec, v_vec, sc_vec[c]));
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn row_2bit_tile_axpy_soa_masked_dispatch(
    row_tile: &[u8],
    scale: &[f32],
    v_lut: &[f32; 4],
    mask: &[f32],
    u_soa: &mut [f32],
    s_len: usize,
    k_act: usize,
    use_avx2: bool,
) {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx2;
        unsafe {
            match k_act {
                1 => row_2bit_tile_axpy_soa_masked_neon_const_k::<1>(
                    row_tile, scale, v_lut, mask, u_soa, s_len,
                ),
                2 => row_2bit_tile_axpy_soa_masked_neon_const_k::<2>(
                    row_tile, scale, v_lut, mask, u_soa, s_len,
                ),
                3 => row_2bit_tile_axpy_soa_masked_neon_const_k::<3>(
                    row_tile, scale, v_lut, mask, u_soa, s_len,
                ),
                4 => row_2bit_tile_axpy_soa_masked_neon_const_k::<4>(
                    row_tile, scale, v_lut, mask, u_soa, s_len,
                ),
                5 => row_2bit_tile_axpy_soa_masked_neon_const_k::<5>(
                    row_tile, scale, v_lut, mask, u_soa, s_len,
                ),
                6 => row_2bit_tile_axpy_soa_masked_neon_const_k::<6>(
                    row_tile, scale, v_lut, mask, u_soa, s_len,
                ),
                7 => row_2bit_tile_axpy_soa_masked_neon_const_k::<7>(
                    row_tile, scale, v_lut, mask, u_soa, s_len,
                ),
                8 => row_2bit_tile_axpy_soa_masked_neon_const_k::<8>(
                    row_tile, scale, v_lut, mask, u_soa, s_len,
                ),
                _ => row_2bit_tile_axpy_soa_masked_scalar_dyn_k(
                    row_tile, scale, v_lut, mask, u_soa, s_len, k_act,
                ),
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                match k_act {
                    1 => row_2bit_tile_axpy_soa_masked_avx2_const_k::<1>(
                        row_tile, scale, v_lut, mask, u_soa, s_len,
                    ),
                    2 => row_2bit_tile_axpy_soa_masked_avx2_const_k::<2>(
                        row_tile, scale, v_lut, mask, u_soa, s_len,
                    ),
                    3 => row_2bit_tile_axpy_soa_masked_avx2_const_k::<3>(
                        row_tile, scale, v_lut, mask, u_soa, s_len,
                    ),
                    4 => row_2bit_tile_axpy_soa_masked_avx2_const_k::<4>(
                        row_tile, scale, v_lut, mask, u_soa, s_len,
                    ),
                    5 => row_2bit_tile_axpy_soa_masked_avx2_const_k::<5>(
                        row_tile, scale, v_lut, mask, u_soa, s_len,
                    ),
                    6 => row_2bit_tile_axpy_soa_masked_avx2_const_k::<6>(
                        row_tile, scale, v_lut, mask, u_soa, s_len,
                    ),
                    7 => row_2bit_tile_axpy_soa_masked_avx2_const_k::<7>(
                        row_tile, scale, v_lut, mask, u_soa, s_len,
                    ),
                    8 => row_2bit_tile_axpy_soa_masked_avx2_const_k::<8>(
                        row_tile, scale, v_lut, mask, u_soa, s_len,
                    ),
                    _ => row_2bit_tile_axpy_soa_masked_scalar_dyn_k(
                        row_tile, scale, v_lut, mask, u_soa, s_len, k_act,
                    ),
                }
            }
            return;
        }
        let _ = use_avx2;
        match k_act {
            1 => row_2bit_tile_axpy_soa_masked_scalar_const_k::<1>(
                row_tile, scale, v_lut, mask, u_soa, s_len,
            ),
            2 => row_2bit_tile_axpy_soa_masked_scalar_const_k::<2>(
                row_tile, scale, v_lut, mask, u_soa, s_len,
            ),
            3 => row_2bit_tile_axpy_soa_masked_scalar_const_k::<3>(
                row_tile, scale, v_lut, mask, u_soa, s_len,
            ),
            4 => row_2bit_tile_axpy_soa_masked_scalar_const_k::<4>(
                row_tile, scale, v_lut, mask, u_soa, s_len,
            ),
            5 => row_2bit_tile_axpy_soa_masked_scalar_const_k::<5>(
                row_tile, scale, v_lut, mask, u_soa, s_len,
            ),
            6 => row_2bit_tile_axpy_soa_masked_scalar_const_k::<6>(
                row_tile, scale, v_lut, mask, u_soa, s_len,
            ),
            7 => row_2bit_tile_axpy_soa_masked_scalar_const_k::<7>(
                row_tile, scale, v_lut, mask, u_soa, s_len,
            ),
            8 => row_2bit_tile_axpy_soa_masked_scalar_const_k::<8>(
                row_tile, scale, v_lut, mask, u_soa, s_len,
            ),
            _ => row_2bit_tile_axpy_soa_masked_scalar_dyn_k(
                row_tile, scale, v_lut, mask, u_soa, s_len, k_act,
            ),
        }
    }
}

/// Applies `U += Z_chunk^T (Z_chunk * Q)` directly on 2-bit packed genotype rows for `k_act`
/// active RHS columns (`Q` and `U` laid out row-major as `padded_n x k_act`).
///
/// For large cohorts (`bytes_per_snp >= 2048`, i.e., `N >= 8192` samples), uses a two-phase
/// L2-cache-tiled SoA kernel partitioned across sample tiles with Rayon dynamic work-stealing,
/// eliminating per-thread full-sample `u_locals` buffers and reducing DRAM traffic by ~100x.
/// Optionally records `beta_slab[local_r * k_act + c] = (Z_chunk * Q)[r, c]`.
#[allow(clippy::too_many_arguments)]
fn cpu_2bit_ztz_chunk_multi_rhs(
    packed_slice: &[u8],
    bytes_per_snp: usize,
    row_start: usize,
    cur_rows: usize,
    rel_map: Option<&[usize]>,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    q_slice: &[f32],
    k_act: usize,
    u_out_f64: &mut [f64],
    mut beta_slab: Option<&mut [f32]>,
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
) {
    if cur_rows == 0 || k_act == 0 {
        return;
    }
    let u_len = bytes_per_snp.saturating_mul(4).saturating_mul(k_act);
    debug_assert_eq!(q_slice.len(), u_len);
    debug_assert_eq!(u_out_f64.len(), u_len);

    let n_threads = pool_ref
        .map_or_else(rayon::current_num_threads, |tp| tp.current_num_threads())
        .max(1);

    // Small-N path (N < 8192 samples): Q and U already fit in L1/L2 cache (< 160 KiB for K=5).
    // Phase 1 computes T = Z_chunk * Q per independent row; Phase 2 partitions U by disjoint
    // sample chunks where each chunk sums rows in exact sequential order `0..cur_rows`.
    // This guarantees bit-for-bit thread-count-independent results (1 == 2 == 5 == 8 == 24 threads)
    // with total scratch memory bounded by 1x `u_local` + `T`.
    if bytes_per_snp < 2048 {
        let mut t_all = vec![0.0_f32; cur_rows * k_act];
        let compute_small_dot_row = |local_r: usize, t_row: &mut [f32]| {
            let global_r = row_start + local_r;
            let inv_sd = row_inv_sd[global_r];
            if inv_sd == 0.0_f32 {
                return;
            }
            let src_r = rel_map.map(|mp| mp[local_r]).unwrap_or(local_r);
            let row = &packed_slice[src_r * bytes_per_snp..(src_r + 1) * bytes_per_snp];
            let v_lut = row_2bit_value_lut(row_flip[global_r], row_mean[global_r], inv_sd);
            macro_rules! dot_const_k {
                ($k:expr) => {{
                    let t = row_2bit_dot_const_k::<$k>(row, q_slice, &v_lut);
                    t_row.copy_from_slice(&t);
                }};
            }
            match k_act {
                1 => dot_const_k!(1),
                2 => dot_const_k!(2),
                3 => dot_const_k!(3),
                4 => dot_const_k!(4),
                5 => dot_const_k!(5),
                6 => dot_const_k!(6),
                7 => dot_const_k!(7),
                8 => dot_const_k!(8),
                12 => dot_const_k!(12),
                16 => dot_const_k!(16),
                18 => dot_const_k!(18),
                24 => dot_const_k!(24),
                32 => dot_const_k!(32),
                _ => row_2bit_dot_dyn_k(row, q_slice, &v_lut, k_act, t_row),
            }
        };
        if n_threads > 1 && cur_rows > 1 {
            let mut run_small_p1 = || {
                t_all
                    .par_chunks_mut(k_act)
                    .enumerate()
                    .for_each(|(local_r, t_row)| compute_small_dot_row(local_r, t_row));
            };
            if let Some(tp) = pool_ref {
                tp.install(run_small_p1);
            } else {
                run_small_p1();
            }
        } else {
            for (local_r, t_row) in t_all.chunks_mut(k_act).enumerate() {
                compute_small_dot_row(local_r, t_row);
            }
        }
        if let Some(ref mut slab) = beta_slab {
            slab[..cur_rows * k_act].copy_from_slice(&t_all);
        }

        let n_sample_chunks = n_threads.min(bytes_per_snp).max(1);
        let chunk_bytes = bytes_per_snp.div_ceil(n_sample_chunks);
        let chunk_elems = chunk_bytes * 4 * k_act;
        let process_small_axpy_chunk = |chunk_idx: usize, u_chunk_f64: &mut [f64]| {
            let b_lo = chunk_idx * chunk_bytes;
            let b_hi = (b_lo + chunk_bytes).min(bytes_per_snp);
            let b_len = b_hi - b_lo;
            let mut u_local = vec![0.0_f32; b_len * 4 * k_act];
            macro_rules! axpy_const_k {
                ($k:expr) => {{
                    let mut t_arr = [0.0_f32; $k];
                    for local_r in 0..cur_rows {
                        let global_r = row_start + local_r;
                        let inv_sd = row_inv_sd[global_r];
                        if inv_sd == 0.0_f32 {
                            continue;
                        }
                        let t_row = &t_all[local_r * $k..(local_r + 1) * $k];
                        t_arr.copy_from_slice(t_row);
                        let src_r = rel_map.map(|mp| mp[local_r]).unwrap_or(local_r);
                        let row_off = src_r * bytes_per_snp;
                        let row_slice = &packed_slice[row_off + b_lo..row_off + b_hi];
                        let v_lut = row_2bit_value_lut(
                            row_flip[global_r],
                            row_mean[global_r],
                            inv_sd,
                        );
                        row_2bit_axpy_const_k::<$k>(row_slice, &t_arr, &v_lut, &mut u_local);
                    }
                }};
            }
            match k_act {
                1 => axpy_const_k!(1),
                2 => axpy_const_k!(2),
                3 => axpy_const_k!(3),
                4 => axpy_const_k!(4),
                5 => axpy_const_k!(5),
                6 => axpy_const_k!(6),
                7 => axpy_const_k!(7),
                8 => axpy_const_k!(8),
                12 => axpy_const_k!(12),
                16 => axpy_const_k!(16),
                18 => axpy_const_k!(18),
                24 => axpy_const_k!(24),
                32 => axpy_const_k!(32),
                _ => {
                    let mut tv_buf = vec![0.0_f32; 4 * k_act];
                    for local_r in 0..cur_rows {
                        let global_r = row_start + local_r;
                        let inv_sd = row_inv_sd[global_r];
                        if inv_sd == 0.0_f32 {
                            continue;
                        }
                        let t_row = &t_all[local_r * k_act..(local_r + 1) * k_act];
                        let src_r = rel_map.map(|mp| mp[local_r]).unwrap_or(local_r);
                        let row_off = src_r * bytes_per_snp;
                        let row_slice = &packed_slice[row_off + b_lo..row_off + b_hi];
                        let v_lut = row_2bit_value_lut(
                            row_flip[global_r],
                            row_mean[global_r],
                            inv_sd,
                        );
                        row_2bit_axpy_dyn_k(
                            row_slice,
                            t_row,
                            &v_lut,
                            k_act,
                            &mut tv_buf,
                            &mut u_local,
                        );
                    }
                }
            }
            for (dst, &src) in u_chunk_f64.iter_mut().zip(u_local.iter()) {
                *dst += src as f64;
            }
        };
        if n_sample_chunks > 1 {
            let mut run_small_p2 = || {
                u_out_f64
                    .par_chunks_mut(chunk_elems)
                    .enumerate()
                    .for_each(|(chunk_idx, u_chunk_f64)| {
                        process_small_axpy_chunk(chunk_idx, u_chunk_f64);
                    });
            };
            if let Some(tp) = pool_ref {
                tp.install(run_small_p2);
            } else {
                run_small_p2();
            }
        } else {
            process_small_axpy_chunk(0, u_out_f64);
        }
        return;
    }

    // Large-N sample-tiled two-phase SoA kernel:
    // Keep each sample tile's Q_soa / U_soa <= 128 KiB (16 * tile_bytes * k_act <= 131,072)
    // while creating >= 4 * n_threads tiles for balanced work-stealing on hybrid P+E CPUs.
    let mut active_rows: Vec<(usize, usize, [f32; 4])> = Vec::with_capacity(cur_rows);
    if let Some(ref mut slab) = beta_slab {
        slab[..cur_rows * k_act].fill(0.0_f32);
    }
    for local_r in 0..cur_rows {
        let global_r = row_start + local_r;
        let inv_sd = row_inv_sd[global_r];
        if inv_sd == 0.0_f32 {
            continue;
        }
        let src_r = rel_map.map(|mp| mp[local_r]).unwrap_or(local_r);
        let v_lut = row_2bit_value_lut(row_flip[global_r], row_mean[global_r], inv_sd);
        active_rows.push((local_r, src_r, v_lut));
    }
    if active_rows.is_empty() {
        return;
    }

    let max_tile_bytes = (8_192usize / k_act.max(1)).clamp(128, 1024);
    let target_tiles = n_threads.saturating_mul(4).max(8);
    let raw_tile_bytes = (bytes_per_snp / target_tiles).clamp(128, max_tile_bytes);
    let tile_bytes = (raw_tile_bytes & !1usize).max(2);
    let tile_samples = tile_bytes * 4;
    let tile_elems = tile_samples * k_act;
    let num_tiles = bytes_per_snp.div_ceil(tile_bytes);
    let t_len = active_rows.len() * k_act;
    let use_parallel_tiles = n_threads > 1 && num_tiles > 1;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    // Phase 1: T[active_rows x K] = Z_chunk * Q (parallel across sample tiles when n_threads > 1).
    let process_phase1_tile = |q_soa: &mut [f32], t_acc: &mut [f64], tile_idx: usize| {
        let b_lo = tile_idx * tile_bytes;
        let b_hi = (b_lo + tile_bytes).min(bytes_per_snp);
        let b_len = b_hi - b_lo;
        let s_lo = b_lo * 4;
        let s_len = b_len * 4;
        let q_tile_slice: &[f32] = if k_act == 1 {
            &q_slice[s_lo..s_lo + s_len]
        } else {
            for s in 0..s_len {
                let src = &q_slice[(s_lo + s) * k_act..(s_lo + s + 1) * k_act];
                for c in 0..k_act {
                    q_soa[c * s_len + s] = src[c];
                }
            }
            &q_soa[..k_act * s_len]
        };
        for (ar_idx, &(_local_r, src_r, v_lut)) in active_rows.iter().enumerate() {
            let row_off = src_r * bytes_per_snp;
            let row_tile = &packed_slice[row_off + b_lo..row_off + b_hi];
            let t_slot = &mut t_acc[ar_idx * k_act..(ar_idx + 1) * k_act];
            row_2bit_tile_dot_soa_dispatch(
                row_tile,
                q_tile_slice,
                s_len,
                k_act,
                &v_lut,
                t_slot,
                use_avx2,
            );
        }
    };

    let t_f64 = if use_parallel_tiles {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let n_workers = n_threads.min(num_tiles).max(1);
        let next_tile = AtomicUsize::new(0);
        let mut worker_t_accs: Vec<Vec<f64>> =
            (0..n_workers).map(|_| vec![0.0_f64; t_len]).collect();
        let mut run_phase1_par = || {
            worker_t_accs.par_iter_mut().for_each(|t_acc| {
                let mut q_soa = if k_act == 1 {
                    Vec::new()
                } else {
                    vec![0.0_f32; tile_elems]
                };
                loop {
                    let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                    if tile_idx >= num_tiles {
                        break;
                    }
                    process_phase1_tile(&mut q_soa, t_acc, tile_idx);
                }
            });
        };
        if let Some(tp) = pool_ref {
            tp.install(run_phase1_par);
        } else {
            run_phase1_par();
        }
        let mut iter = worker_t_accs.into_iter();
        let mut total = iter.next().expect("n_workers >= 1");
        for acc in iter {
            for (dst, &src) in total.iter_mut().zip(acc.iter()) {
                *dst += src;
            }
        }
        total
    } else {
        let mut q_soa = if k_act == 1 {
            Vec::new()
        } else {
            vec![0.0_f32; tile_elems]
        };
        let mut t_acc = vec![0.0_f64; t_len];
        for tile_idx in 0..num_tiles {
            process_phase1_tile(&mut q_soa, &mut t_acc, tile_idx);
        }
        t_acc
    };
    let t_f32: Vec<f32> = t_f64.iter().map(|&v| v as f32).collect();
    if let Some(ref mut slab) = beta_slab {
        for (ar_idx, &(local_r, _src_r, _v_lut)) in active_rows.iter().enumerate() {
            slab[local_r * k_act..(local_r + 1) * k_act]
                .copy_from_slice(&t_f32[ar_idx * k_act..(ar_idx + 1) * k_act]);
        }
    }

    // Phase 2: U[N x K] += Z_chunk^T * T (parallel across disjoint sample tiles of u_out_f64).
    let process_phase2_tile = |u_soa: &mut [f32], tile_idx: usize, u_tile_f64: &mut [f64]| {
        let b_lo = tile_idx * tile_bytes;
        let b_hi = (b_lo + tile_bytes).min(bytes_per_snp);
        let b_len = b_hi - b_lo;
        let s_len = b_len * 4;
        let u_soa_slice = &mut u_soa[..k_act * s_len];
        u_soa_slice.fill(0.0_f32);
        for (ar_idx, &(_local_r, src_r, v_lut)) in active_rows.iter().enumerate() {
            let t_row = &t_f32[ar_idx * k_act..(ar_idx + 1) * k_act];
            if t_row.iter().all(|&v| v == 0.0_f32) {
                continue;
            }
            let row_off = src_r * bytes_per_snp;
            let row_tile = &packed_slice[row_off + b_lo..row_off + b_hi];
            row_2bit_tile_axpy_soa_dispatch(
                row_tile,
                t_row,
                &v_lut,
                u_soa_slice,
                s_len,
                k_act,
                use_avx2,
            );
        }
        for s in 0..s_len {
            let dst = &mut u_tile_f64[s * k_act..(s + 1) * k_act];
            for c in 0..k_act {
                dst[c] += u_soa_slice[c * s_len + s] as f64;
            }
        }
    };
    if use_parallel_tiles {
        let mut run_phase2_par = || {
            u_out_f64
                .par_chunks_mut(tile_elems)
                .enumerate()
                .for_each_init(
                    || vec![0.0_f32; tile_elems],
                    |u_soa, (tile_idx, u_tile_f64)| {
                        process_phase2_tile(u_soa, tile_idx, u_tile_f64);
                    },
                );
        };
        if let Some(tp) = pool_ref {
            tp.install(run_phase2_par);
        } else {
            run_phase2_par();
        }
    } else {
        let mut u_soa = vec![0.0_f32; tile_elems];
        for (tile_idx, u_tile_f64) in u_out_f64.chunks_mut(tile_elems).enumerate() {
            process_phase2_tile(&mut u_soa, tile_idx, u_tile_f64);
        }
    }
}

#[inline]
fn row_2bit_train_counts(row: &[u8], train_mult: &[u32]) -> [u64; 4] {
    debug_assert_eq!(train_mult.len(), row.len() * 4);
    let mut cnt = [0u64; 4];
    for (b, &byte_u8) in row.iter().enumerate() {
        let byte = byte_u8 as usize;
        let m4 = &train_mult[b * 4..b * 4 + 4];
        cnt[byte & 3] += m4[0] as u64;
        cnt[(byte >> 2) & 3] += m4[1] as u64;
        cnt[(byte >> 4) & 3] += m4[2] as u64;
        cnt[byte >> 6] += m4[3] as u64;
    }
    cnt
}

#[inline]
fn row_2bit_centered_ss(cnt: &[u64; 4], v_lut: &[f32; 4], n_train_f64: f64) -> (f64, f64) {
    let v0 = v_lut[0] as f64;
    let v2 = v_lut[2] as f64;
    let v3 = v_lut[3] as f64;
    let c0 = cnt[0] as f64;
    let c2 = cnt[2] as f64;
    let c3 = cnt[3] as f64;
    let row_sum = c0 * v0 + c2 * v2 + c3 * v3;
    let row_sumsq = c0 * v0 * v0 + c2 * v2 * v2 + c3 * v3 * v3;
    let mean = if n_train_f64 > 0.0 {
        row_sum / n_train_f64
    } else {
        0.0_f64
    };
    let ss = (row_sumsq - n_train_f64 * mean * mean).max(0.0_f64);
    (mean, ss)
}

#[inline]
fn build_train_sample_multiplicity(sample_idx: &[usize], padded_n: usize) -> Vec<u32> {
    let mut mult = vec![0u32; padded_n];
    for &sid in sample_idx {
        mult[sid] = mult[sid].saturating_add(1);
    }
    mult
}

const FUSED_2BIT_TARGET_CHUNK_BYTES: usize = 32 * 1024 * 1024;
const FUSED_2BIT_MAX_CHUNK_BYTES: usize = 128 * 1024 * 1024;

/// Returns the effective remaining host memory budget in bytes, strictly
/// distinguishing:
/// - `None`: neither OS available memory nor an explicit limit could be detected;
/// - `Some(0)`: detected budget/limit is explicitly exhausted (`rss >= limit`);
/// - `Some(n)`: `n` bytes of remaining host budget.
#[inline]
fn rrblup_effective_host_budget_bytes() -> Option<u64> {
    let (_total, avail) = crate::sysinfo::sysinfo_virtual_memory_bytes();
    let (rss, _vms) = crate::sysinfo::sysinfo_process_memory_bytes(None);
    let mut effective = if avail > 0 { Some(avail) } else { None };
    if let Some(limit) = std::env::var("JX_RAM_LIMIT_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
    {
        let limit_avail = limit.saturating_sub(rss);
        effective = Some(match effective {
            Some(cur) => cur.min(limit_avail),
            None => limit_avail,
        });
    }
    let (cg_limit, cg_current) = crate::sysinfo::sysinfo_cgroup_memory_bytes();
    if cg_limit > 0 {
        let cg_avail = cg_limit.saturating_sub(cg_current);
        effective = Some(match effective {
            Some(cur) => cur.min(cg_avail),
            None => cg_avail,
        });
    }
    effective
}

#[inline]
fn fused_2bit_packed_row_step(base_block_rows: usize, bytes_per_snp: usize, m: usize) -> usize {
    let base = base_block_rows.max(1).min(m.max(1));
    let row_bytes = bytes_per_snp.max(1);
    let total_bytes = m.saturating_mul(row_bytes);
    if total_bytes <= FUSED_2BIT_TARGET_CHUNK_BYTES.saturating_mul(2) {
        return base;
    }
    let target_rows = (FUSED_2BIT_TARGET_CHUNK_BYTES / row_bytes).clamp(1, 16_384);
    // P2-1 + P1-2: Cap packed 2-bit I/O block bytes using live/limited host budget.
    // Explicitly exhausted (`Some(0)`) drops to minimal 1-row step instead of
    // falling back to a 128 MiB default; `None` (undetectable) uses conservative 32 MiB.
    let max_chunk_bytes: usize = match rrblup_effective_host_budget_bytes() {
        Some(0) => 0,
        Some(avail) => (avail / 16).min(FUSED_2BIT_MAX_CHUNK_BYTES as u64) as usize,
        None => FUSED_2BIT_TARGET_CHUNK_BYTES,
    };
    if max_chunk_bytes == 0 {
        return 1;
    }
    let max_rows = (max_chunk_bytes / row_bytes).max(1);
    base.max(target_rows).min(max_rows).min(m.max(1)).max(1)
}

#[inline]
fn fused_2bit_bounded_chunk_end(
    st: usize,
    m: usize,
    row_step: usize,
    bytes_per_snp: usize,
    row_source_indices: Option<&[usize]>,
) -> usize {
    let ed = st.saturating_add(row_step.max(1)).min(m);
    if let Some(indices) = row_source_indices {
        let cur_rows = ed.saturating_sub(st);
        if cur_rows > 1 {
            let src_start = indices[st];
            let src_end = indices[ed - 1].saturating_add(1);
            if src_end > src_start {
                let span = src_end - src_start;
                let max_span_bytes = FUSED_2BIT_TARGET_CHUNK_BYTES.saturating_mul(2);
                let max_span_rows = (max_span_bytes / bytes_per_snp.max(1)).max(row_step.max(1));
                if span <= cur_rows.saturating_mul(8) && span > max_span_rows {
                    let limit = src_start.saturating_add(max_span_rows);
                    let keep = indices[st..ed].partition_point(|&r| r < limit).max(1);
                    return st + keep;
                }
            }
        }
    }
    ed
}

struct PackedChunkBuffer {
    row_start: usize,
    row_end: usize,
    io_secs: f64,
    packed: Vec<u8>,
    rel_indices: Vec<usize>,
    has_rel_indices: bool,
}

#[inline]
pub(crate) fn compact_packed_chunk_for_gpu<'a>(
    packed_slice: &'a [u8],
    bps: usize,
    cur_rows: usize,
    rel_map: Option<&[usize]>,
    base_offset: usize,
    compact_buf: &'a mut Vec<u8>,
) -> Option<&'a [u8]> {
    let need_bytes = cur_rows.saturating_mul(bps);
    match rel_map {
        Some(mp) => {
            let is_contig = mp.len() == cur_rows && mp.iter().enumerate().all(|(i, &r)| i == r);
            if is_contig && packed_slice.len() >= need_bytes {
                Some(&packed_slice[..need_bytes])
            } else {
                compact_buf.clear();
                compact_buf.reserve(need_bytes);
                for &src in &mp[..cur_rows] {
                    let off = src.saturating_mul(bps);
                    let row_bytes = packed_slice.get(off..off + bps)?;
                    compact_buf.extend_from_slice(row_bytes);
                }
                Some(&compact_buf[..need_bytes])
            }
        }
        None => {
            let start = base_offset.saturating_mul(bps);
            packed_slice.get(start..start.saturating_add(need_bytes))
        }
    }
}

/// Enters an isolated GPU-resident cache scope bound to one GS run on the current thread.
#[pyfunction]
pub fn enter_rrblup_gpu_resident_cache_scope() -> u64 {
    crate::bed2bit_gpu::enter_shared_gpu_resident_cache_scope()
}

/// Exits a previously entered GPU-resident cache scope and immediately frees its cached matrix.
#[pyfunction]
pub fn exit_rrblup_gpu_resident_cache_scope(scope_id: u64) {
    crate::bed2bit_gpu::exit_shared_gpu_resident_cache_scope(scope_id);
}

/// Drops any cached cross-fold/cross-trait GPU-resident packed matrix in the active scope.
#[pyfunction]
pub fn clear_rrblup_gpu_resident_cache() {
    crate::bed2bit_gpu::clear_shared_gpu_resident_cache();
}

struct RrblupDualFusedPcgOperator<'a> {
    source: RrblupPcgSource<'a>,
    bytes_per_snp: usize,
    n_train: usize,
    m: usize,
    row_flip: &'a [bool],
    row_mean: &'a [f32],
    row_inv_sd: &'a [f32],
    sample_idx: &'a [usize],
    packed_row_indices: Option<&'a [usize]>,
    block_rows: usize,
    pool: Option<&'a Arc<rayon::ThreadPool>>,
    lambda_use: f32,
    stage_timing: bool,
    stage_accum: &'a Mutex<PcgStageTimingAccum>,
    q_full: Vec<f32>,
    train_mult: Vec<u32>,
    ss_plan: Option<crate::bed2bit_gpu::Bit2SubsetCountPlan>,
    rel_indices: Vec<usize>,
    gpu_ctx: Option<Arc<crate::bed2bit_gpu::Bed2BitGpuContext>>,
    gpu_resident: Option<Arc<crate::bed2bit_gpu::Bed2BitPackedMatrix>>,
    gpu_resident_rows: usize,
    gpu_resident_ss: Option<f64>,
    gpu_luts: Vec<f32>,
    u_full_f64: Vec<f64>,
    gpu_compact_buf: Vec<u8>,
    sum_ss_global: &'a mut f64,
    sum_ss_captured: &'a mut bool,
}

impl<'a> RrblupDualFusedPcgOperator<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        mut source: RrblupPcgSource<'a>,
        bytes_per_snp: usize,
        n_train: usize,
        m: usize,
        row_flip: &'a [bool],
        row_mean: &'a [f32],
        row_inv_sd: &'a [f32],
        sample_idx: &'a [usize],
        packed_row_indices: Option<&'a [usize]>,
        block_rows: usize,
        pool: Option<&'a Arc<rayon::ThreadPool>>,
        lambda_use: f32,
        stage_timing: bool,
        stage_accum: &'a Mutex<PcgStageTimingAccum>,
        sum_ss_global: &'a mut f64,
        sum_ss_captured: &'a mut bool,
    ) -> Result<Self, String> {
        let padded_n = bytes_per_snp.saturating_mul(4);
        let train_mult = build_train_sample_multiplicity(sample_idx, padded_n);
        let ss_plan = crate::bed2bit_gpu::Bit2SubsetCountPlan::new(bytes_per_snp, sample_idx);
        let gpu_ctx = crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(m, padded_n, 1)?;
        let mut gpu_luts = Vec::new();
        let mut gpu_resident = None;
        let mut gpu_resident_rows = 0usize;
        let mut gpu_resident_ss: Option<f64> = None;
        if let Some(ctx) = gpu_ctx.as_ref() {
            let t_luts = if stage_timing {
                Some(Instant::now())
            } else {
                None
            };
            crate::bed2bit_gpu::build_standardized_luts_f32(
                row_flip,
                row_mean,
                row_inv_sd,
                &mut gpu_luts,
            );
            if let Some(ts) = t_luts {
                if let Ok(mut acc) = stage_accum.lock() {
                    acc.gpu_luts_secs += ts.elapsed().as_secs_f64();
                }
            }
            let t_gpu_upload = if stage_timing {
                Some(Instant::now())
            } else {
                None
            };
            let allow_resident = !matches!(
                std::env::var("JX_BED2BIT_GPU_RESIDENT")
                    .unwrap_or_else(|_| "1".to_string())
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "0" | "false" | "off" | "no"
            );
            if allow_resident && m > 0 {
                let max_res_override = crate::bed2bit_gpu::resident_max_rows_override();
                let allow_partial = crate::bed2bit_gpu::partial_resident_enabled()
                    && m > 1
                    && max_res_override != Some(0);
                let allow_full = max_res_override.map_or(true, |cap| cap >= m);
                let max_res_rows = max_res_override.unwrap_or(m).min(m);
                let tail_chunk = block_rows.min(m).max(1);
                let cache_enabled = crate::bed2bit_gpu::resident_cache_enabled()
                    && crate::bed2bit_gpu::has_active_shared_gpu_resident_cache_scope();
                let source_fp_owned = if cache_enabled {
                    match &source {
                        RrblupPcgSource::Windowed { matrix, .. } => {
                            matrix.source_fingerprint().map(str::to_string)
                        }
                        RrblupPcgSource::Resident { .. } => None,
                    }
                } else {
                    None
                };

                let full_packed_bytes = match &source {
                    RrblupPcgSource::Resident { packed_flat, .. } => {
                        if packed_row_indices.is_some() {
                            packed_flat.len()
                        } else {
                            m.saturating_mul(bytes_per_snp)
                        }
                    }
                    RrblupPcgSource::Windowed { .. } => m.saturating_mul(bytes_per_snp),
                };
                let full_res_bytes =
                    (full_packed_bytes as u64).saturating_add((m as u64).saturating_mul(16));

                // 1. Cache-first reuse (avoids double-counting already-resident VRAM/HBM on
                //    CUDA/Ascend live free-memory budgets and reuses HE's partial prefix).
                let mut cached_hit = false;
                if max_res_rows > 0 {
                    if let Some(ref fp) = source_fp_owned {
                        if let Some((cached_rows, cached_mat)) =
                            crate::bed2bit_gpu::peek_shared_gpu_resident_matching(
                                ctx.backend_tag(),
                                fp,
                                bytes_per_snp,
                                padded_n,
                                m,
                                max_res_rows,
                                allow_partial,
                                |r| {
                                    (
                                        crate::bed2bit_gpu::digest_u64_pair_opt_usize(
                                            packed_row_indices.map(|idx| &idx[..r]),
                                        ),
                                        crate::bed2bit_gpu::digest_u64_pair_f32(
                                            &gpu_luts[..r.saturating_mul(4)],
                                        ),
                                    )
                                },
                            )
                        {
                            let cached_res_bytes = (cached_rows as u64)
                                .saturating_mul((bytes_per_snp as u64).saturating_add(16));
                            // All GPU backends (CUDA, Ascend, and Metal via `metal_live_budget_bytes`)
                            // already reflect live free memory after this cached matrix's allocation,
                            // so do not double-count `cached_res_bytes` when checking reuse.
                            // If an earlier stage (e.g. HE with larger K_pad) only cached a partial
                            // prefix, upgrade to full-resident when PCG itself fits all `m` rows.
                            let can_upgrade_partial_to_full = cached_rows < m && allow_full && {
                                let (_, compact_ztz_gpu, _, _) =
                                    ctx.rsvd_resident_peaks(0, m, padded_n, 1, false);
                                let need = full_res_bytes
                                    .saturating_sub(cached_res_bytes)
                                    .saturating_add(compact_ztz_gpu);
                                ctx.can_hold_peak_bytes(need)
                            };
                            let fit_approve_dense = if cached_rows == m {
                                let (_, dense_ztz_gpu, _, _) =
                                    ctx.rsvd_resident_peaks(0, m, padded_n, 1, true);
                                let (_, compact_ztz_gpu, _, _) =
                                    ctx.rsvd_resident_peaks(0, m, padded_n, 1, false);
                                if ctx.can_materialize_dense_f32(m, padded_n)
                                    && ctx.can_hold_peak_bytes(dense_ztz_gpu)
                                {
                                    Some(true)
                                } else if ctx.can_hold_peak_bytes(compact_ztz_gpu) {
                                    Some(false)
                                } else {
                                    None
                                }
                            } else if can_upgrade_partial_to_full {
                                None
                            } else {
                                let (_, ztz_gpu_peak) = ctx.rsvd_gpu_scratch_peaks(
                                    0,
                                    cached_rows.max(tail_chunk),
                                    padded_n,
                                    1,
                                    true,
                                );
                                if ctx.can_hold_peak_bytes(ztz_gpu_peak) {
                                    Some(false)
                                } else {
                                    None
                                }
                            };
                            if let Some(approve_dense) = fit_approve_dense {
                                ctx.set_packed_matrix_dense_materialize(&cached_mat, approve_dense);
                                let t_ss = stage_timing.then(Instant::now);
                                match ctx.resident_ss_f64(&cached_mat, &train_mult, true) {
                                    Ok(ss_acc) => {
                                        if let Some(ts) = t_ss {
                                            if let Ok(mut acc) = stage_accum.lock() {
                                                acc.iter0_ss_secs += ts.elapsed().as_secs_f64();
                                            }
                                        }
                                        if cached_rows == m {
                                            *sum_ss_global = ss_acc;
                                            *sum_ss_captured = true;
                                        } else {
                                            gpu_resident_ss = Some(ss_acc);
                                        }
                                        gpu_resident = Some(cached_mat);
                                        gpu_resident_rows = cached_rows;
                                        cached_hit = true;
                                    }
                                    Err(_) => {
                                        drop(cached_mat);
                                        clear_rrblup_gpu_resident_cache();
                                    }
                                }
                            }
                        }
                    }
                }

                // 2. Fresh 2-tier resident planning (Full -> Hybrid) on cache miss.
                if !cached_hit {
                    // Evict any stale or non-reusable cached GPU buffer before querying live
                    // free memory on CUDA/Ascend.
                    clear_rrblup_gpu_resident_cache();

                    let mut nocopy_resident: Option<crate::bed2bit_gpu::Bed2BitPackedMatrix> = None;
                    if allow_full {
                        if let RrblupPcgSource::Windowed { matrix, .. } = &source {
                            if let Some(res_bed) = matrix.resident_packed_bed() {
                                if ctx.backend_tag().eq_ignore_ascii_case("metal")
                                    && res_bed.packed_bed_page_aligned().is_some()
                                {
                                    let (_, compact_ztz_gpu, _, _) =
                                        ctx.rsvd_resident_peaks(0, m, padded_n, 1, false);
                                    let mat = ctx
                                        .create_packed_matrix_from_resident_nocopy(
                                            &res_bed,
                                            bytes_per_snp,
                                            packed_row_indices,
                                            Some(&gpu_luts[..m.saturating_mul(4)]),
                                            m,
                                            padded_n,
                                            compact_ztz_gpu,
                                        )
                                        .map_err(|e| {
                                            format!(
                                                "rrBLUP PCG Metal -pg zero-copy resident creation failed (no copy fallback): {e}"
                                            )
                                        })?;
                                    nocopy_resident = Some(mat);
                                }
                            }
                        }
                    }
                    let (target_rows, approve_dense) = if nocopy_resident.is_some() {
                        (m, false)
                    } else if allow_full {
                        let (_, dense_ztz_gpu, _, _) =
                            ctx.rsvd_resident_peaks(0, m, padded_n, 1, true);
                        let (_, compact_ztz_gpu, _, _) =
                            ctx.rsvd_resident_peaks(0, m, padded_n, 1, false);
                        if ctx.can_materialize_dense_f32(m, padded_n)
                            && ctx.can_hold_peak_bytes(full_res_bytes.saturating_add(dense_ztz_gpu))
                        {
                            (m, true)
                        } else if ctx
                            .can_hold_peak_bytes(full_res_bytes.saturating_add(compact_ztz_gpu))
                            && ctx.can_hold_resident(full_packed_bytes, m)
                        {
                            (m, false)
                        } else {
                            (0, false)
                        }
                    } else {
                        (0, false)
                    };
                    let (target_rows, approve_dense) = if target_rows > 0 {
                        (target_rows, approve_dense)
                    } else if allow_partial {
                        let min_hybrid_rows = (m / 10)
                            .max(tail_chunk.min(m.saturating_sub(1)))
                            .min(max_res_override.unwrap_or(m))
                            .max(1);
                        let align_rows = if max_res_override.is_some() {
                            1usize
                        } else {
                            1024usize
                        };
                        let planned = crate::bed2bit_gpu::plan_partial_resident_rows(
                            m,
                            min_hybrid_rows,
                            align_rows,
                            max_res_override,
                            |r| {
                                let res_mat_bytes = (r as u64)
                                    .saturating_mul((bytes_per_snp as u64).saturating_add(16));
                                let (_, ztz_gpu_peak) = ctx.rsvd_gpu_scratch_peaks(
                                    0,
                                    r.max(tail_chunk),
                                    padded_n,
                                    1,
                                    true,
                                );
                                ctx.can_hold_peak_bytes(res_mat_bytes.saturating_add(ztz_gpu_peak))
                            },
                        );
                        (planned.unwrap_or(0), false)
                    } else {
                        (0, false)
                    };

                    if target_rows > 0 {
                        let prefix_luts = &gpu_luts[..target_rows.saturating_mul(4)];
                        let windowed_cache_key = source_fp_owned.as_ref().map(|fp| {
                            crate::bed2bit_gpu::SharedGpuResidentCacheKey {
                                backend_tag: ctx.backend_tag().to_string(),
                                source_fingerprint: fp.clone(),
                                bytes_per_snp,
                                padded_n,
                                m_total: m,
                                resident_rows: target_rows,
                                row_indices_digest: crate::bed2bit_gpu::digest_u64_pair_opt_usize(
                                    packed_row_indices.map(|idx| &idx[..target_rows]),
                                ),
                                luts_digest: crate::bed2bit_gpu::digest_u64_pair_f32(prefix_luts),
                            }
                        });
                        let mut fresh_resident: Option<crate::bed2bit_gpu::Bed2BitPackedMatrix> =
                            nocopy_resident;
                        if fresh_resident.is_none() {
                        match &mut source {
                            RrblupPcgSource::Resident { packed_flat, .. } => {
                                if target_rows == m {
                                    let ridx_u32_opt: Option<Result<Vec<u32>, _>> =
                                        packed_row_indices.map(|idx| {
                                            idx.iter()
                                                .map(|&v| u32::try_from(v))
                                                .collect::<Result<Vec<u32>, _>>()
                                        });
                                    match ridx_u32_opt {
                                        Some(Ok(ridx_u32)) => {
                                            fresh_resident = ctx
                                                .create_packed_matrix(
                                                    packed_flat,
                                                    bytes_per_snp,
                                                    Some(ridx_u32.as_slice()),
                                                    prefix_luts,
                                                    m,
                                                    padded_n,
                                                )
                                                .ok();
                                        }
                                        None => {
                                            fresh_resident = ctx
                                                .create_packed_matrix(
                                                    packed_flat,
                                                    bytes_per_snp,
                                                    None,
                                                    prefix_luts,
                                                    m,
                                                    padded_n,
                                                )
                                                .ok();
                                        }
                                        Some(Err(_)) => {}
                                    }
                                } else if let Some(indices) = packed_row_indices {
                                    // Partial resident with row indirection: compact only [0..target_rows)
                                    // so GPU HBM holds only target_rows instead of the full packed_flat.
                                    if let Ok(mut mat) = ctx.create_packed_matrix_streaming(
                                        bytes_per_snp,
                                        prefix_luts,
                                        target_rows,
                                        padded_n,
                                    ) {
                                        let step = block_rows.min(target_rows).max(1);
                                        let mut compact_buf =
                                            vec![0u8; step.saturating_mul(bytes_per_snp)];
                                        let mut st = 0usize;
                                        let mut load_ok = true;
                                        while st < target_rows {
                                            let cur_rows = (target_rows - st).min(step);
                                            let need = cur_rows.saturating_mul(bytes_per_snp);
                                            for (local_i, &src_r) in
                                                indices[st..st + cur_rows].iter().enumerate()
                                            {
                                                let off = src_r.saturating_mul(bytes_per_snp);
                                                let Some(src_slice) =
                                                    packed_flat.get(off..off + bytes_per_snp)
                                                else {
                                                    load_ok = false;
                                                    break;
                                                };
                                                let dst_off = local_i * bytes_per_snp;
                                                compact_buf[dst_off..dst_off + bytes_per_snp]
                                                    .copy_from_slice(src_slice);
                                            }
                                            if !load_ok
                                                || mat
                                                    .write_rows(st, cur_rows, &compact_buf[..need])
                                                    .is_err()
                                            {
                                                load_ok = false;
                                                break;
                                            }
                                            st += cur_rows;
                                        }
                                        if load_ok {
                                            fresh_resident = Some(mat);
                                        }
                                    }
                                } else {
                                    let need_bytes = target_rows.saturating_mul(bytes_per_snp);
                                    if packed_flat.len() >= need_bytes {
                                        fresh_resident = ctx
                                            .create_packed_matrix(
                                                &packed_flat[..need_bytes],
                                                bytes_per_snp,
                                                None,
                                                prefix_luts,
                                                target_rows,
                                                padded_n,
                                            )
                                            .ok();
                                    }
                                }
                            }
                            RrblupPcgSource::Windowed { matrix, .. } => {
                                let t_load = Instant::now();
                                if let Ok(mut mat) = ctx.create_packed_matrix_streaming(
                                    bytes_per_snp,
                                    prefix_luts,
                                    target_rows,
                                    padded_n,
                                ) {
                                    let row_step = fused_2bit_packed_row_step(
                                        block_rows,
                                        bytes_per_snp,
                                        target_rows,
                                    );
                                    let mut rel_buf: Vec<usize> = Vec::with_capacity(row_step);
                                    let mut compact_buf: Vec<u8> = Vec::new();
                                    let mut st = 0usize;
                                    let mut load_ok = true;
                                    let n_train_f64 = n_train as f64;
                                    let precompute_upload_ss =
                                        ctx.backend_tag() == "ascend" && n_train_f64 > 0.0;
                                    let mut upload_ss_acc = 0.0_f64;
                                    while st < target_rows {
                                        let ed = fused_2bit_bounded_chunk_end(
                                            st,
                                            target_rows,
                                            row_step,
                                            bytes_per_snp,
                                            packed_row_indices,
                                        );
                                        let cur_rows = ed - st;
                                        let need_bytes = cur_rows.saturating_mul(bytes_per_snp);
                                        let chunk_res: Result<&[u8], String> =
                                            if let Some(indices) = packed_row_indices {
                                                rel_buf.clear();
                                                matrix
                                                    .prepare_source_rows(
                                                        &indices[st..ed],
                                                        &mut rel_buf,
                                                    )
                                                    .map(|slice| {
                                                        let is_contig = rel_buf.len() == cur_rows
                                                            && rel_buf
                                                                .iter()
                                                                .enumerate()
                                                                .all(|(i, &r)| i == r);
                                                        if is_contig && slice.len() >= need_bytes {
                                                            &slice[..need_bytes]
                                                        } else {
                                                            compact_buf.clear();
                                                            compact_buf.reserve(need_bytes);
                                                            for &rel_r in &rel_buf {
                                                                let off = rel_r * bytes_per_snp;
                                                                compact_buf.extend_from_slice(
                                                                    &slice
                                                                        [off..off + bytes_per_snp],
                                                                );
                                                            }
                                                            compact_buf.as_slice()
                                                        }
                                                    })
                                            } else {
                                                matrix
                                                    .read_source_range(st, ed)
                                                    .map(|s| &s[..need_bytes])
                                            };
                                        match chunk_res {
                                            Ok(chunk_bytes) => {
                                                if precompute_upload_ss {
                                                    let compute_chunk_ss = || -> f64 {
                                                        (0..cur_rows)
                                                            .into_par_iter()
                                                            .map(|local_r| {
                                                                let global_r = st + local_r;
                                                                let inv_sd = row_inv_sd[global_r];
                                                                if inv_sd == 0.0_f32 {
                                                                    return 0.0_f64;
                                                                }
                                                                let row = &chunk_bytes[local_r
                                                                    * bytes_per_snp
                                                                    ..(local_r + 1)
                                                                        * bytes_per_snp];
                                                                let v_lut = row_2bit_value_lut(
                                                                    row_flip[global_r],
                                                                    row_mean[global_r],
                                                                    inv_sd,
                                                                );
                                                                let cnt = if let Some(ref plan) =
                                                                    ss_plan
                                                                {
                                                                    let (c0, c2, c3) =
                                                                        plan.count_c023(row);
                                                                    [c0, 0, c2, c3]
                                                                } else {
                                                                    row_2bit_train_counts(
                                                                        row,
                                                                        &train_mult,
                                                                    )
                                                                };
                                                                row_2bit_centered_ss(
                                                                    &cnt,
                                                                    &v_lut,
                                                                    n_train_f64,
                                                                )
                                                                .1
                                                            })
                                                            .sum()
                                                    };
                                                    upload_ss_acc += if let Some(tp) = pool {
                                                        tp.install(compute_chunk_ss)
                                                    } else {
                                                        compute_chunk_ss()
                                                    };
                                                }
                                                if mat
                                                    .write_rows(st, cur_rows, chunk_bytes)
                                                    .is_err()
                                                {
                                                    load_ok = false;
                                                    break;
                                                }
                                            }
                                            Err(_) => {
                                                load_ok = false;
                                                break;
                                            }
                                        }
                                        st = ed;
                                    }
                                    if load_ok {
                                        if stage_timing {
                                            if let Ok(mut acc) = stage_accum.lock() {
                                                acc.decode_secs += t_load.elapsed().as_secs_f64();
                                            }
                                        }
                                        if precompute_upload_ss {
                                            gpu_resident_ss = Some(upload_ss_acc);
                                        }
                                        fresh_resident = Some(mat);
                                    }
                                }
                            }
                        }
                        }
                        if let Some(mat) = fresh_resident {
                            if target_rows < m && !ctx.packed_matrix_is_device_resident(&mat) {
                                // Ascend fell back to host RAM while dense FP32 is disabled in hybrid
                                // mode; drop the host copy and run pure streaming so the exec tag
                                // accurately reflects streaming execution.
                                gpu_resident_ss = None;
                            } else {
                                ctx.set_packed_matrix_dense_materialize(&mat, approve_dense);
                                let mat_arc = Arc::new(mat);
                                if let Some(key) = windowed_cache_key {
                                    crate::bed2bit_gpu::store_shared_gpu_resident(
                                        key,
                                        Arc::clone(&mat_arc),
                                    );
                                }
                                gpu_resident = Some(mat_arc);
                                gpu_resident_rows = target_rows;
                                if target_rows == m {
                                    if let Some(ss_val) = gpu_resident_ss {
                                        *sum_ss_global = ss_val;
                                        *sum_ss_captured = true;
                                    }
                                }
                            }
                        }
                        if let Some(ts) = t_gpu_upload {
                            if let Ok(mut acc) = stage_accum.lock() {
                                acc.gpu_upload_secs += ts.elapsed().as_secs_f64();
                            }
                        }
                    }
                }
            } else {
                clear_rrblup_gpu_resident_cache();
            }
        }
        Ok(Self {
            source,
            bytes_per_snp,
            n_train,
            m,
            row_flip,
            row_mean,
            row_inv_sd,
            sample_idx,
            packed_row_indices,
            block_rows,
            pool,
            lambda_use,
            stage_timing,
            stage_accum,
            q_full: vec![0.0_f32; padded_n],
            train_mult,
            ss_plan,
            rel_indices: Vec::new(),
            gpu_ctx,
            gpu_resident,
            gpu_resident_rows,
            gpu_resident_ss,
            gpu_luts,
            u_full_f64: vec![0.0_f64; padded_n],
            gpu_compact_buf: Vec::new(),
            sum_ss_global,
            sum_ss_captured,
        })
    }

    fn gpu_backend_info(&self) -> (Option<String>, bool) {
        (
            self.gpu_ctx.as_ref().map(|c| c.backend_tag().to_string()),
            self.gpu_resident.is_some(),
        )
    }

    /// Recovers `beta = Z @ alpha_full`, intercept `alpha_use = y_mean - dot(row_mu, beta)`,
    /// and test-set predictions `Z_test @ beta + alpha_use` directly on GPU by reusing the
    /// resident prefix (full or hybrid) plus streaming tail.
    ///
    /// Uses the identity `dot(row_mu, beta) = dot(train_mult, Z^T @ beta) / n_train`, so a
    /// single `u_all = Z^T @ beta` pass supplies both `alpha_use` and `pred_test` without a
    /// CPU 2-bit scan.
    fn try_gpu_recover_beta_and_test(
        &mut self,
        test_idx: &[usize],
        alpha_c: &[f32],
        y_mean: f64,
    ) -> Option<(Vec<f32>, f32, Vec<f64>)> {
        if !*self.sum_ss_captured || self.m == 0 || self.n_train == 0 {
            return None;
        }
        let ctx = self.gpu_ctx.as_ref()?.clone();
        let bps = self.bytes_per_snp;
        let padded_n = bps.saturating_mul(4);
        let m = self.m;

        let mut alpha_full = vec![0.0_f32; padded_n];
        for (i, &sid) in self.sample_idx.iter().enumerate() {
            alpha_full[sid] += alpha_c[i];
        }
        let rhs_alpha = ctx.prepare_rhs_f32(&alpha_full, padded_n, 1, false).ok()?;
        let mut beta = vec![0.0_f32; m];
        let mut u_all = vec![0.0_f64; padded_n];

        // Phase 1: Resident prefix [0..gpu_resident_rows) on GPU (zero genotype H2D).
        let res_rows = self.gpu_resident_rows.min(m);
        if res_rows > 0 {
            let resident = self.gpu_resident.as_deref()?;
            let slice_step = self.block_rows.max(65_536).min(res_rows);
            let mut st = 0usize;
            while st < res_rows {
                let cur = (res_rows - st).min(slice_step);
                ctx.gemm_fwd_resident_slice_f32(
                    resident,
                    st,
                    cur,
                    &rhs_alpha,
                    &mut beta[st..st + cur],
                )
                .ok()?;
                ctx.gemm_adj_resident_slice_f64(
                    resident,
                    st,
                    cur,
                    &beta[st..st + cur],
                    1,
                    &mut u_all,
                    st > 0,
                )
                .ok()?;
                st += cur;
            }
        }

        // Phase 2: Streaming tail [res_rows..m) on GPU.
        if res_rows < m {
            let row_step = self.block_rows.max(1).min(m);
            for row_start in (res_rows..m).step_by(row_step) {
                let cur_rows = (m - row_start).min(row_step);
                let row_end = row_start + cur_rows;
                let (packed_slice, rel_map, base_offset): (&[u8], Option<&[usize]>, usize) =
                    match &mut self.source {
                        RrblupPcgSource::Resident { packed_flat, .. } => {
                            if let Some(indices) = self.packed_row_indices {
                                (*packed_flat, Some(&indices[row_start..row_end]), 0usize)
                            } else {
                                (*packed_flat, None, row_start)
                            }
                        }
                        RrblupPcgSource::Windowed { matrix, .. } => {
                            if let Some(indices) = self.packed_row_indices {
                                self.rel_indices.clear();
                                let slice = matrix
                                    .prepare_source_rows(
                                        &indices[row_start..row_end],
                                        &mut self.rel_indices,
                                    )
                                    .ok()?;
                                (slice, Some(self.rel_indices.as_slice()), 0usize)
                            } else {
                                let slice = matrix.read_source_range(row_start, row_end).ok()?;
                                (slice, None, 0usize)
                            }
                        }
                    };
                let packed_for_gpu = compact_packed_chunk_for_gpu(
                    packed_slice,
                    bps,
                    cur_rows,
                    rel_map,
                    base_offset,
                    &mut self.gpu_compact_buf,
                )?;
                let lut_slice = &self.gpu_luts[row_start * 4..row_end * 4];
                ctx.gemm_fwd_f32(
                    packed_for_gpu,
                    bps,
                    None,
                    lut_slice,
                    cur_rows,
                    padded_n,
                    &rhs_alpha,
                    &mut beta[row_start..row_end],
                )
                .ok()?;
                ctx.gemm_adj_chunk_f64(
                    packed_for_gpu,
                    bps,
                    None,
                    lut_slice,
                    cur_rows,
                    padded_n,
                    &beta[row_start..row_end],
                    1,
                    &mut u_all,
                    row_start > 0,
                )
                .ok()?;
            }
        }

        let dot_mean_beta: f64 = self
            .train_mult
            .iter()
            .zip(u_all.iter())
            .map(|(&cnt, &u)| (cnt as f64) * u)
            .sum::<f64>()
            / (self.n_train as f64);
        let alpha_use = (y_mean - dot_mean_beta) as f32;
        let pred_test_ret: Vec<f64> = test_idx
            .iter()
            .map(|&sid| u_all[sid] + (alpha_use as f64))
            .collect();
        Some((beta, alpha_use, pred_test_ret))
    }

    fn try_gpu_resident_pcg_solve<F>(
        &mut self,
        b: &[f32],
        max_iter: usize,
        tol: f64,
        tiny: f64,
        step_iters: usize,
        on_iteration: &mut F,
    ) -> Option<Result<crate::pcg::PcgResult<f32>, String>>
    where
        F: FnMut(usize, usize, f64) -> Result<(), String>,
    {
        if !rrblup_allow_gpu_pcg_loop(self.n_train, self.m) {
            return None;
        }
        if self.gpu_resident_rows != self.m || self.m == 0 || self.n_train == 0 {
            return None;
        }
        if !self.train_mult.iter().all(|&v| v <= 1) {
            return None;
        }
        let ctx = self.gpu_ctx.as_ref()?.clone();
        let resident = self.gpu_resident.as_deref()?;
        if !*self.sum_ss_captured {
            let t_ss = self.stage_timing.then(Instant::now);
            match ctx.resident_ss_f64(resident, &self.train_mult, true) {
                Ok(ss_gpu) => {
                    *self.sum_ss_global = ss_gpu;
                    *self.sum_ss_captured = true;
                }
                Err(_) => return None,
            }
            if let Some(ts) = t_ss {
                if let Ok(mut acc) = self.stage_accum.lock() {
                    acc.iter0_ss_secs += ts.elapsed().as_secs_f64();
                }
            }
        }

        let padded_n = self.bytes_per_snp.saturating_mul(4);
        let mut mask_rm = vec![0u8; padded_n];
        let mut b_rm = vec![0.0_f32; padded_n];
        for (i, &sid) in self.sample_idx.iter().enumerate() {
            mask_rm[sid] = 1u8;
            b_rm[sid] = b[i];
        }
        let lambdas = [self.lambda_use];
        let n_train_arr = [self.n_train as u32];
        let t_gpu = self.stage_timing.then(Instant::now);
        let mut cb_failed = false;
        let res = ctx.pcg_resident_batch_f32(
            resident,
            &mask_rm,
            &b_rm,
            &lambdas,
            &n_train_arr,
            1,
            max_iter,
            tol,
            tiny,
            step_iters,
            false,
            |iters_now, rel_res_now, _all_done| {
                if let Err(e) = on_iteration(iters_now, max_iter, rel_res_now) {
                    cb_failed = true;
                    return Err(e);
                }
                Ok(())
            },
        )?;
        match res {
            Ok((out_x_rm, out_iters, out_conv, out_rel_res, _out_stop)) => {
                if let Some(ts) = t_gpu {
                    if let Ok(mut acc) = self.stage_accum.lock() {
                        acc.xmul_secs += ts.elapsed().as_secs_f64();
                        acc.gpu_resident_ok_chunks = acc
                            .gpu_resident_ok_chunks
                            .saturating_add(out_iters[0].max(1) as u64);
                    }
                }
                let x: Vec<f32> = self.sample_idx.iter().map(|&sid| out_x_rm[sid]).collect();
                Some(Ok(crate::pcg::PcgResult {
                    x,
                    converged: out_conv[0],
                    iters: out_iters[0],
                    rel_res: out_rel_res[0],
                }))
            }
            Err(e) => {
                if cb_failed {
                    Some(Err(e))
                } else {
                    crate::bed2bit_gpu::emit_native_notice(
                        "warning",
                        &format!(
                            "GPU resident PCG failed ({e}); falling back to host FP32 PCG loop"
                        ),
                    );
                    None
                }
            }
        }
    }

    fn verify_pcg_result_fp64(
        &mut self,
        b: &[f32],
        tol: f64,
        pcg_res: &mut crate::pcg::PcgResult<f32>,
    ) -> Result<(), String> {
        if pcg_res.iters == 0 || self.m == 0 || self.n_train == 0 {
            return Ok(());
        }
        let padded_n = self.bytes_per_snp.saturating_mul(4);
        let verify_mode = PcgVerifyFp64Mode::from_env();
        let should_verify_f64 = match verify_mode {
            PcgVerifyFp64Mode::Always => true,
            PcgVerifyFp64Mode::Off => false,
            PcgVerifyFp64Mode::Auto => {
                !pcg_res.converged
                    || (padded_n as u64).saturating_mul(self.m as u64) <= 2_000_000_000u64
            }
        };
        if !should_verify_f64 {
            return Ok(());
        }
        match compute_single_true_residual_f64(
            &mut self.source,
            padded_n,
            self.bytes_per_snp,
            self.m,
            self.row_flip,
            self.row_mean,
            self.row_inv_sd,
            self.packed_row_indices,
            self.block_rows,
            self.sample_idx,
            &pcg_res.x,
            b,
            self.lambda_use,
            self.pool,
        ) {
            Ok(rel_res_f64) => {
                let prior_res = pcg_res.rel_res;
                let f64_conv = rel_res_f64.is_finite() && rel_res_f64 <= tol;
                if pcg_res.converged && !f64_conv {
                    crate::bed2bit_gpu::emit_native_notice(
                        "warning",
                        &format!(
                            "FP64 reference residual verification failed (verified_fp32={prior_res:.3e} <= tol, verified_fp64={rel_res_f64:.3e} > tol={tol:.3e}); marking converged=false"
                        ),
                    );
                } else if !pcg_res.converged && f64_conv {
                    crate::bed2bit_gpu::emit_native_notice(
                        "info",
                        &format!(
                            "FP64 reference residual verified convergence (verified_fp32={prior_res:.3e} > tol, verified_fp64={rel_res_f64:.3e} <= tol={tol:.3e}); marking converged=true"
                        ),
                    );
                }
                pcg_res.converged = f64_conv;
                pcg_res.rel_res = rel_res_f64;
                Ok(())
            }
            Err(err) => {
                if verify_mode == PcgVerifyFp64Mode::Always {
                    crate::bed2bit_gpu::emit_native_notice(
                        "warning",
                        &format!(
                            "FP64 reference residual verification errored under JX_PCG_VERIFY_FP64=always: {err}"
                        ),
                    );
                    return Err(format!(
                        "FP64 reference residual verification failed: {err}"
                    ));
                }
                crate::bed2bit_gpu::emit_native_notice(
                    "warning",
                    &format!(
                        "FP64 reference residual verification errored ({err}); marking converged=false (unverified)"
                    ),
                );
                pcg_res.converged = false;
                Ok(())
            }
        }
    }
}

impl PcgOperator<f32> for RrblupDualFusedPcgOperator<'_> {
    fn apply(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), String> {
        if input.len() != self.n_train || output.len() != self.n_train {
            return Err(format!(
                "RrblupDualFusedPcgOperator length mismatch: input={}, output={}, n_train={}",
                input.len(),
                output.len(),
                self.n_train
            ));
        }
        let n = self.n_train;
        if n == 0 {
            return Ok(());
        }
        let n_f64 = n as f64;
        let mean_p = (input.iter().map(|&v| v as f64).sum::<f64>() / n_f64) as f32;
        self.q_full.fill(0.0_f32);
        for (i, &sid) in self.sample_idx.iter().enumerate() {
            self.q_full[sid] += input[i] - mean_p;
        }

        let capture_ss = !*self.sum_ss_captured;
        let bps = self.bytes_per_snp;
        let padded_n = bps.saturating_mul(4);

        // Fast path A: full-resident 2-bit BED on GPU (zero per-iteration upload).
        let mut full_resident_ss_failed = false;
        if self.gpu_resident_rows == self.m {
            if let (Some(ctx), Some(resident)) =
                (self.gpu_ctx.as_ref(), self.gpu_resident.as_deref())
            {
                let t_gpu = if self.stage_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                if ctx
                    .ztz_resident_f64(resident, &self.q_full, 1, &mut self.u_full_f64, false)
                    .is_ok()
                {
                    let mut resident_result_usable = true;
                    if capture_ss {
                        let t_ss = if self.stage_timing {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        if let Ok(ss_gpu) = ctx.resident_ss_f64(resident, &self.train_mult, true) {
                            *self.sum_ss_global = ss_gpu;
                            *self.sum_ss_captured = true;
                        } else if let RrblupPcgSource::Resident { packed_flat, .. } = &self.source {
                            let row_flip = self.row_flip;
                            let row_mean = self.row_mean;
                            let row_inv_sd = self.row_inv_sd;
                            let train_mult = self.train_mult.as_slice();
                            let ss_plan = self.ss_plan.as_ref();
                            let packed_row_indices = self.packed_row_indices;
                            let compute_ss = || -> f64 {
                                (0..self.m)
                                    .into_par_iter()
                                    .map(|global_r| {
                                        let inv_sd = row_inv_sd[global_r];
                                        if inv_sd == 0.0_f32 {
                                            return 0.0_f64;
                                        }
                                        let src_r = packed_row_indices
                                            .map(|mp| mp[global_r])
                                            .unwrap_or(global_r);
                                        let row = &packed_flat[src_r * bps..(src_r + 1) * bps];
                                        let v_lut = row_2bit_value_lut(
                                            row_flip[global_r],
                                            row_mean[global_r],
                                            inv_sd,
                                        );
                                        let cnt = if let Some(plan) = ss_plan {
                                            let (c0, c2, c3) = plan.count_c023(row);
                                            [c0, 0, c2, c3]
                                        } else {
                                            row_2bit_train_counts(row, train_mult)
                                        };
                                        row_2bit_centered_ss(&cnt, &v_lut, n_f64).1
                                    })
                                    .sum()
                            };
                            *self.sum_ss_global = if let Some(tp) = self.pool {
                                tp.install(compute_ss)
                            } else {
                                compute_ss()
                            };
                            *self.sum_ss_captured = true;
                        } else {
                            // Fall through to the streaming path so a resident SS backend
                            // failure cannot silently drop the trace contribution.
                            resident_result_usable = false;
                            full_resident_ss_failed = true;
                        }
                        if let Some(ts) = t_ss {
                            if let Ok(mut acc) = self.stage_accum.lock() {
                                acc.iter0_ss_secs += ts.elapsed().as_secs_f64();
                            }
                        }
                    }
                    if resident_result_usable {
                        let mut sum_u = 0.0_f64;
                        for (i, &sid) in self.sample_idx.iter().enumerate() {
                            let v = self.u_full_f64[sid] as f32;
                            output[i] = v;
                            sum_u += v as f64;
                        }
                        let mean_u = (sum_u / n_f64) as f32;
                        for i in 0..n {
                            output[i] = (output[i] - mean_u) + self.lambda_use * input[i];
                        }
                        if let Some(ts) = t_gpu {
                            if let Ok(mut acc) = self.stage_accum.lock() {
                                acc.xmul_secs += ts.elapsed().as_secs_f64();
                                acc.gpu_resident_ok_chunks =
                                    acc.gpu_resident_ok_chunks.saturating_add(1);
                            }
                        }
                        return Ok(());
                    }
                }
                // Resident execution failed: fall through to streaming GPU (or CPU) without
                // inflating cpu_fallback unless streaming GPU also falls back to CPU.
            }
        }
        if full_resident_ss_failed {
            self.gpu_resident = None;
            self.gpu_resident_rows = 0;
            self.gpu_resident_ss = None;
            clear_rrblup_gpu_resident_cache();
        }

        self.u_full_f64.fill(0.0_f64);
        let mut ss_acc = 0.0_f64;

        let mut io_acc = 0.0_f64;
        let mut fused_acc = 0.0_f64;
        let mut iter0_ss_acc = 0.0_f64;
        let m = self.m;
        let mut stream_start_row = 0usize;
        let mut resident_ok_iter: u64 = 0;
        let mut resident_prefix_ss_failed = false;

        // Fast path B: hybrid partial-resident prefix [0..gpu_resident_rows) on GPU
        // plus streaming tail [gpu_resident_rows..m) accumulated into u_full_f64.
        if self.gpu_resident_rows > 0 && self.gpu_resident_rows < m {
            if let (Some(ctx), Some(resident)) =
                (self.gpu_ctx.as_ref(), self.gpu_resident.as_deref())
            {
                let t_res = if self.stage_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                if ctx
                    .ztz_resident_f64(resident, &self.q_full, 1, &mut self.u_full_f64, false)
                    .is_ok()
                {
                    resident_ok_iter = 1;
                    stream_start_row = self.gpu_resident_rows;
                    if let Some(ts) = t_res {
                        fused_acc += ts.elapsed().as_secs_f64();
                    }
                    if capture_ss {
                        if let Some(ss_prefix) = self.gpu_resident_ss {
                            ss_acc += ss_prefix;
                        } else {
                            let t_ss = self.stage_timing.then(Instant::now);
                            if let Ok(ss_gpu) =
                                ctx.resident_ss_f64(resident, &self.train_mult, true)
                            {
                                ss_acc += ss_gpu;
                            } else if let RrblupPcgSource::Resident { packed_flat, .. } =
                                &self.source
                            {
                                let res_rows = self.gpu_resident_rows;
                                let row_flip = self.row_flip;
                                let row_mean = self.row_mean;
                                let row_inv_sd = self.row_inv_sd;
                                let train_mult = self.train_mult.as_slice();
                                let ss_plan = self.ss_plan.as_ref();
                                let packed_row_indices = self.packed_row_indices;
                                let compute_ss = || -> f64 {
                                    (0..res_rows)
                                        .into_par_iter()
                                        .map(|global_r| {
                                            let inv_sd = row_inv_sd[global_r];
                                            if inv_sd == 0.0_f32 {
                                                return 0.0_f64;
                                            }
                                            let src_r = packed_row_indices
                                                .map(|mp| mp[global_r])
                                                .unwrap_or(global_r);
                                            let row = &packed_flat[src_r * bps..(src_r + 1) * bps];
                                            let v_lut = row_2bit_value_lut(
                                                row_flip[global_r],
                                                row_mean[global_r],
                                                inv_sd,
                                            );
                                            let cnt = if let Some(plan) = ss_plan {
                                                let (c0, c2, c3) = plan.count_c023(row);
                                                [c0, 0, c2, c3]
                                            } else {
                                                row_2bit_train_counts(row, train_mult)
                                            };
                                            row_2bit_centered_ss(&cnt, &v_lut, n_f64).1
                                        })
                                        .sum()
                                };
                                ss_acc += if let Some(tp) = self.pool {
                                    tp.install(compute_ss)
                                } else {
                                    compute_ss()
                                };
                            } else {
                                // A windowed resident prefix cannot be read synchronously here.
                                // Re-run the whole packed matrix through the streaming path rather
                                // than silently omitting its contribution to sum_ss_global.
                                resident_prefix_ss_failed = true;
                            }
                            if let Some(ts) = t_ss {
                                iter0_ss_acc += ts.elapsed().as_secs_f64();
                            }
                        }
                    }
                } else {
                    self.u_full_f64.fill(0.0_f64);
                }
            }
        }
        if resident_prefix_ss_failed {
            resident_ok_iter = 0;
            stream_start_row = 0;
            self.u_full_f64.fill(0.0_f64);
            self.gpu_resident = None;
            self.gpu_resident_rows = 0;
            self.gpu_resident_ss = None;
            clear_rrblup_gpu_resident_cache();
        }

        let row_step = self.block_rows.max(1).min(m.max(1));
        let n_threads = self
            .pool
            .map_or_else(rayon::current_num_threads, |tp| tp.current_num_threads())
            .max(1);
        let q_full = self.q_full.as_slice();
        let train_mult = self.train_mult.as_slice();
        let ss_plan = self.ss_plan.as_ref();
        let row_flip = self.row_flip;
        let row_mean = self.row_mean;
        let row_inv_sd = self.row_inv_sd;
        let packed_row_indices = self.packed_row_indices;
        let pool = self.pool;
        let stage_timing = self.stage_timing;
        let gpu_ctx_opt = self.gpu_ctx.as_deref();
        let gpu_luts = self.gpu_luts.as_slice();
        let u_full_f64 = &mut self.u_full_f64;
        let gpu_compact_buf = &mut self.gpu_compact_buf;
        let mut gpu_failed = gpu_ctx_opt.is_none();
        let mut gpu_ok_chunks_iter: u64 = 0;
        let mut gpu_fallback_chunks_iter: u64 = 0;
        let use_double_buffer = matches!(self.source, RrblupPcgSource::Windowed { .. })
            && m.saturating_sub(stream_start_row) > row_step;

        let mut process_chunk = |row_start: usize,
                                 cur_rows: usize,
                                 packed_slice: &[u8],
                                 rel_map: Option<&[usize]>,
                                 base_offset: usize| {
            let t1 = if stage_timing {
                Some(Instant::now())
            } else {
                None
            };
            let compute_chunk_ss = || -> f64 {
                let ss_for_row = |local_r: usize| -> f64 {
                    let global_r = row_start + local_r;
                    let inv_sd = row_inv_sd[global_r];
                    if inv_sd == 0.0_f32 {
                        return 0.0_f64;
                    }
                    let src_r = rel_map
                        .map(|mp| mp[local_r])
                        .unwrap_or(base_offset + local_r);
                    let row = &packed_slice[src_r * bps..(src_r + 1) * bps];
                    let v_lut = row_2bit_value_lut(row_flip[global_r], row_mean[global_r], inv_sd);
                    let cnt = if let Some(plan) = ss_plan {
                        let (c0, c2, c3) = plan.count_c023(row);
                        [c0, 0, c2, c3]
                    } else {
                        row_2bit_train_counts(row, train_mult)
                    };
                    row_2bit_centered_ss(&cnt, &v_lut, n_f64).1
                };
                if n_threads > 1 && cur_rows > 1 {
                    let run_par = || (0..cur_rows).into_par_iter().map(ss_for_row).sum::<f64>();
                    if let Some(tp) = pool {
                        tp.install(run_par)
                    } else {
                        run_par()
                    }
                } else {
                    (0..cur_rows).map(ss_for_row).sum::<f64>()
                }
            };
            if !gpu_failed {
                if let Some(ctx) = gpu_ctx_opt {
                    let gpu_res = match compact_packed_chunk_for_gpu(
                        packed_slice,
                        bps,
                        cur_rows,
                        rel_map,
                        base_offset,
                        gpu_compact_buf,
                    ) {
                        Some(packed_for_gpu) => ctx.ztz_chunk_f64(
                            packed_for_gpu,
                            bps,
                            None,
                            &gpu_luts[row_start * 4..(row_start + cur_rows) * 4],
                            cur_rows,
                            padded_n,
                            q_full,
                            1,
                            u_full_f64.as_mut_slice(),
                            true,
                        ),
                        None => Err("packed row index out of bounds".to_string()),
                    };
                    if gpu_res.is_ok() {
                        if capture_ss {
                            let t_ss = stage_timing.then(Instant::now);
                            ss_acc += compute_chunk_ss();
                            if let Some(ts) = t_ss {
                                iter0_ss_acc += ts.elapsed().as_secs_f64();
                            }
                        }
                        gpu_ok_chunks_iter = gpu_ok_chunks_iter.saturating_add(1);
                        if let Some(ts) = t1 {
                            fused_acc += ts.elapsed().as_secs_f64();
                        }
                        return;
                    } else {
                        gpu_failed = true;
                        gpu_fallback_chunks_iter = gpu_fallback_chunks_iter.saturating_add(1);
                    }
                }
            } else if gpu_ctx_opt.is_some() {
                gpu_fallback_chunks_iter = gpu_fallback_chunks_iter.saturating_add(1);
            }
            if capture_ss {
                let t_ss = stage_timing.then(Instant::now);
                ss_acc += compute_chunk_ss();
                if let Some(ts) = t_ss {
                    iter0_ss_acc += ts.elapsed().as_secs_f64();
                }
            }
            let packed_for_cpu = if rel_map.is_some() {
                packed_slice
            } else {
                &packed_slice[base_offset * bps..(base_offset + cur_rows) * bps]
            };
            cpu_2bit_ztz_chunk_multi_rhs(
                packed_for_cpu,
                bps,
                row_start,
                cur_rows,
                rel_map,
                row_flip,
                row_mean,
                row_inv_sd,
                q_full,
                1,
                u_full_f64.as_mut_slice(),
                None,
                pool,
            );
            if let Some(ts) = t1 {
                fused_acc += ts.elapsed().as_secs_f64();
            }
        };

        if use_double_buffer {
            let source = &mut self.source;
            let mut next_row = stream_start_row;
            let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
            let producer_err_bg = Arc::clone(&producer_err);
            let init_cap = row_step.saturating_mul(bps);
            run_double_buffer(
                2usize,
                || PackedChunkBuffer {
                    row_start: 0,
                    row_end: 0,
                    io_secs: 0.0,
                    packed: Vec::with_capacity(init_cap),
                    rel_indices: Vec::with_capacity(row_step),
                    has_rel_indices: false,
                },
                |buf| {
                    if next_row >= m {
                        return false;
                    }
                    let st = next_row;
                    let ed = fused_2bit_bounded_chunk_end(st, m, row_step, bps, packed_row_indices);
                    buf.row_start = st;
                    buf.row_end = ed;
                    let t_io = if stage_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let res = match source {
                        RrblupPcgSource::Windowed { matrix, .. } => {
                            if let Some(indices) = packed_row_indices {
                                buf.rel_indices.clear();
                                buf.has_rel_indices = true;
                                matrix.prepare_source_rows(&indices[st..ed], &mut buf.rel_indices)
                            } else {
                                buf.has_rel_indices = false;
                                matrix.read_source_range(st, ed)
                            }
                        }
                        RrblupPcgSource::Resident { .. } => unreachable!(),
                    };
                    match res {
                        Ok(slice) => {
                            let cur_rows = ed - st;
                            let need_bytes = cur_rows.saturating_mul(bps);
                            buf.packed.clear();
                            if buf.has_rel_indices && slice.len() > need_bytes {
                                buf.packed.reserve(need_bytes);
                                for &rel_r in &buf.rel_indices {
                                    let off = rel_r * bps;
                                    buf.packed.extend_from_slice(&slice[off..off + bps]);
                                }
                                buf.has_rel_indices = false;
                            } else {
                                buf.packed.extend_from_slice(slice);
                            }
                        }
                        Err(err) => {
                            if let Ok(mut slot) = producer_err_bg.lock() {
                                *slot = Some(err);
                            }
                            buf.row_end = buf.row_start;
                            next_row = m;
                            return false;
                        }
                    }
                    buf.io_secs = t_io.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                    next_row = ed;
                    next_row < m
                },
                |buf| {
                    if let Ok(slot) = producer_err.lock() {
                        if let Some(err) = slot.as_ref() {
                            return Err(err.clone());
                        }
                    }
                    let cur_rows = buf.row_end.saturating_sub(buf.row_start);
                    if cur_rows == 0 {
                        return Ok(());
                    }
                    io_acc += buf.io_secs;
                    let rel_map = if buf.has_rel_indices {
                        Some(buf.rel_indices.as_slice())
                    } else {
                        None
                    };
                    process_chunk(buf.row_start, cur_rows, buf.packed.as_slice(), rel_map, 0);
                    Ok::<(), String>(())
                },
            )?;
            let final_err = producer_err.lock().ok().and_then(|slot| slot.clone());
            if let Some(err) = final_err {
                return Err(err);
            }
        } else {
            for row_start in (stream_start_row..m).step_by(row_step) {
                let cur_rows = (m - row_start).min(row_step);
                let row_end = row_start + cur_rows;
                let t0 = if stage_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                let (packed_slice, rel_map, base_offset): (&[u8], Option<&[usize]>, usize) =
                    match &mut self.source {
                        RrblupPcgSource::Resident { packed_flat, .. } => {
                            if let Some(indices) = packed_row_indices {
                                (*packed_flat, Some(&indices[row_start..row_end]), 0usize)
                            } else {
                                (*packed_flat, None, row_start)
                            }
                        }
                        RrblupPcgSource::Windowed { matrix, .. } => {
                            if let Some(indices) = packed_row_indices {
                                self.rel_indices.clear();
                                let slice = matrix.prepare_source_rows(
                                    &indices[row_start..row_end],
                                    &mut self.rel_indices,
                                )?;
                                (slice, Some(self.rel_indices.as_slice()), 0usize)
                            } else {
                                let slice = matrix.read_source_range(row_start, row_end)?;
                                (slice, None, 0usize)
                            }
                        }
                    };
                if let Some(ts) = t0 {
                    io_acc += ts.elapsed().as_secs_f64();
                }
                process_chunk(row_start, cur_rows, packed_slice, rel_map, base_offset);
            }
        }

        if capture_ss {
            *self.sum_ss_global = ss_acc;
            *self.sum_ss_captured = true;
        }
        let mut sum_u = 0.0_f64;
        for (i, &sid) in self.sample_idx.iter().enumerate() {
            let v = self.u_full_f64[sid] as f32;
            output[i] = v;
            sum_u += v as f64;
        }
        let mean_u = (sum_u / n_f64) as f32;
        for i in 0..n {
            output[i] = (output[i] - mean_u) + self.lambda_use * input[i];
        }
        if self.stage_timing {
            if let Ok(mut acc) = self.stage_accum.lock() {
                acc.decode_secs += io_acc;
                acc.xmul_secs += fused_acc;
                acc.iter0_ss_secs += iter0_ss_acc;
                acc.gpu_resident_ok_chunks =
                    acc.gpu_resident_ok_chunks.saturating_add(resident_ok_iter);
                acc.gpu_stream_ok_chunks =
                    acc.gpu_stream_ok_chunks.saturating_add(gpu_ok_chunks_iter);
                acc.gpu_fallback_chunks = acc
                    .gpu_fallback_chunks
                    .saturating_add(gpu_fallback_chunks_iter);
            }
        }
        Ok(())
    }
}

enum RrblupDualAnyPcgOperator<'a> {
    Block(RrblupDualPcgOperator<'a>),
    Fused(RrblupDualFusedPcgOperator<'a>),
}

impl PcgOperator<f32> for RrblupDualAnyPcgOperator<'_> {
    #[inline]
    fn apply(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), String> {
        match self {
            Self::Block(inner) => inner.apply(input, output),
            Self::Fused(inner) => inner.apply(input, output),
        }
    }
}

/// Returns the adaptive CPU decode tile budget in bytes for rrBLUP Nyström sketching.
/// Defaults to 256 MiB and honors `JANUSX_BLUP_CPU_TILE_MIB` (or `JANUSX_MFLMM_CPU_TILE_MIB`),
/// clamped to `[16 MiB, 4096 MiB]`.
#[inline]
fn rrblup_nystrom_cpu_tile_budget_bytes() -> usize {
    const DEFAULT_MIB: usize = 256;
    let mib = std::env::var("JANUSX_BLUP_CPU_TILE_MIB")
        .or_else(|_| std::env::var("JANUSX_MFLMM_CPU_TILE_MIB"))
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(16, 4096))
        .unwrap_or(DEFAULT_MIB);
    mib.saturating_mul(1024 * 1024)
}

/// Computes the adaptive CPU decode chunk row count so each `f32` decode tile stays
/// within `rrblup_nystrom_cpu_tile_budget_bytes()`.
#[inline]
fn rrblup_nystrom_cpu_chunk_rows(n_cols: usize, total_sampled: usize) -> usize {
    let budget = rrblup_nystrom_cpu_tile_budget_bytes();
    let bytes_per_row = n_cols.saturating_mul(std::mem::size_of::<f32>()).max(1);
    (budget / bytes_per_row)
        .clamp(1, 512)
        .min(total_sampled.max(1))
}

#[inline]
fn rrblup_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Centers `y_vec_f64` with a shift-stable two-pass mean and normalizes to unit RMS so
/// PCG convergence and termination thresholds are strictly invariant to phenotype scaling.
/// Returns `(y_mean, y_scale, y_norm_f32)`. For constant/degenerate phenotypes, `y_scale == 0.0`.
fn center_and_rms_normalize_y(y_vec_f64: &[f64]) -> (f64, f64, Vec<f32>) {
    let n = y_vec_f64.len();
    if n == 0 {
        return (0.0, 0.0, Vec::new());
    }
    let n_f64 = n as f64;
    let y0 = y_vec_f64[0];
    let y_mean = y0 + y_vec_f64.iter().map(|&v| v - y0).sum::<f64>() / n_f64;
    let ss: f64 = y_vec_f64
        .iter()
        .map(|&v| {
            let d = v - y_mean;
            d * d
        })
        .sum();
    let rms = (ss / n_f64).sqrt();
    if !rms.is_finite() || rms <= 0.0 {
        return (y_mean, 0.0, vec![0.0_f32; n]);
    }
    let inv_rms = 1.0_f64 / rms;
    let y_norm_f32: Vec<f32> = y_vec_f64
        .iter()
        .map(|&v| ((v - y_mean) * inv_rms) as f32)
        .collect();
    (y_mean, rms, y_norm_f32)
}

/// Generates a deterministic `r x n` centered orthonormal Gaussian probe directly in `f32`
/// using parallel Box-Muller sampling and BLAS-3 Gram orthonormalization (`Q Q^T = I`, `Q 1 = 0`).
/// Avoids allocating an `f64` `r x n` probe and eliminates single-threaded MGS.
fn generate_centered_orthonormal_probe_f32(
    n: usize,
    r: usize,
    seed: u64,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<Vec<f32>, String> {
    let mut raw_t = vec![0.0_f32; r.saturating_mul(n)];
    if n == 0 || r == 0 {
        return Ok(raw_t);
    }
    let inv_n = 1.0_f64 / (n as f64);
    let mut fill_raw = || {
        let two_pi = std::f64::consts::TAU;
        let scale = 1.0 / ((1u64 << 53) as f64);
        raw_t.par_chunks_mut(n).enumerate().for_each(|(k, dst)| {
            let mut st = seed ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut i = 0usize;
            while i < n {
                let u1 = ((((rrblup_splitmix64(&mut st) >> 11) as f64) + 0.5) * scale).max(1e-15);
                let u2 = (((rrblup_splitmix64(&mut st) >> 11) as f64) + 0.5) * scale;
                let mag = (-2.0 * u1.ln()).sqrt();
                dst[i] = (mag * (two_pi * u2).cos()) as f32;
                if i + 1 < n {
                    dst[i + 1] = (mag * (two_pi * u2).sin()) as f32;
                }
                i += 2;
            }
            let mean = dst.iter().map(|&v| v as f64).sum::<f64>() * inv_n;
            for v in dst.iter_mut() {
                *v = ((*v as f64) - mean) as f32;
            }
        });
    };
    if let Some(tp) = pool {
        tp.install(&mut fill_raw);
    } else {
        fill_raw();
    }

    let mut gram_f32 = vec![0.0_f32; r * r];
    unsafe {
        cblas_sgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            r as CblasInt,
            r as CblasInt,
            n as CblasInt,
            1.0_f32,
            raw_t.as_ptr(),
            n as CblasInt,
            raw_t.as_ptr(),
            n as CblasInt,
            0.0_f32,
            gram_f32.as_mut_ptr(),
            r as CblasInt,
        );
    }
    let mut gram_f64 = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in i..r {
            let avg = 0.5 * ((gram_f32[i * r + j] as f64) + (gram_f32[j * r + i] as f64));
            gram_f64[i * r + j] = avg;
            gram_f64[j * r + i] = avg;
        }
    }
    let (evals, evecs, _) = symmetric_eigh_f64_row_major(&gram_f64, r)?;
    let max_ev = evals.last().copied().unwrap_or(0.0).max(0.0);
    let ev_cut = (max_ev * 1e-12).max(1e-24);
    let mut t_mat_f32 = vec![0.0_f32; r * r];
    for j in 0..r {
        let ev = evals[j];
        let inv_sq = if ev > ev_cut { 1.0 / ev.sqrt() } else { 0.0 };
        let row_off = j * r;
        for i in 0..r {
            t_mat_f32[row_off + i] = (inv_sq * evecs[i * r + j]) as f32;
        }
    }
    let mut q_t = vec![0.0_f32; r * n];
    unsafe {
        cblas_sgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            r as CblasInt,
            n as CblasInt,
            r as CblasInt,
            1.0_f32,
            t_mat_f32.as_ptr(),
            r as CblasInt,
            raw_t.as_ptr(),
            n as CblasInt,
            0.0_f32,
            q_t.as_mut_ptr(),
            n as CblasInt,
        );
    }
    let mut recenter = || {
        q_t.par_chunks_mut(n).for_each(|row| {
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() * inv_n;
            for v in row.iter_mut() {
                *v = ((*v as f64) - mean) as f32;
            }
        });
    };
    if let Some(tp) = pool {
        tp.install(&mut recenter);
    } else {
        recenter();
    }
    Ok(q_t)
}

/// Computes the initial GPU column tile size for `Bed2BitGpuContext::ztz_chunk_f64`
/// based on the live GPU memory budget.
#[inline]
fn rrblup_gpu_sketch_k_tile(
    ctx: &crate::bed2bit_gpu::Bed2BitGpuContext,
    padded_n: usize,
    eff_r: usize,
) -> usize {
    let reserve: u64 = 640 * 1024 * 1024;
    let usable = ctx.gpu_budget_bytes().saturating_sub(reserve);
    let per_col = (padded_n.saturating_mul(16)).max(1) as u64;
    let raw_k = ((usable / 2) / per_col).max(1) as usize;
    let aligned_k = if raw_k >= 32 {
        (raw_k / 32) * 32
    } else if raw_k >= 16 {
        (raw_k / 16) * 16
    } else {
        raw_k
    };
    aligned_k.clamp(1, eff_r.max(1))
}

/// Applies `Z_chunk^T (Z_chunk * Omega)` on GPU via `ztz_chunk_f64`, tiling columns dynamically
/// to fit GPU VRAM and auto-halving the column tile on error. Accumulates directly into `y_t_f32`.
#[allow(clippy::too_many_arguments)]
fn gpu_ztz_chunk_accumulate_sketch(
    ctx: &crate::bed2bit_gpu::Bed2BitGpuContext,
    packed_for_gpu: &[u8],
    bytes_per_snp: usize,
    chunk_luts: &[f32],
    cur_rows: usize,
    padded_n: usize,
    sample_idx: &[usize],
    full_sample_fast: bool,
    omega_c_t_f32: &[f32],
    eff_r: usize,
    k_blk: &mut usize,
    v_rm_buf: &mut Vec<f32>,
    y_gpu_buf: &mut Vec<f64>,
    y_t_f32: &mut [f32],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    let n_train = sample_idx.len();
    let is_full_ident = full_sample_fast && n_train == padded_n;
    // Build an O(padded_n) reverse index map when `sample_idx` has no duplicates so
    // scatter + zeroing into `v_rm_buf` runs in parallel with sequential row writes.
    let inv_sid_unique: Option<Vec<u32>> = if is_full_ident {
        None
    } else {
        let mut inv = vec![u32::MAX; padded_n];
        let mut unique = true;
        for (i, &sid) in sample_idx.iter().enumerate() {
            if sid >= padded_n || inv[sid] != u32::MAX {
                unique = false;
                break;
            }
            inv[sid] = i as u32;
        }
        if unique {
            Some(inv)
        } else {
            None
        }
    };
    let mut col_st = 0usize;
    while col_st < eff_r {
        let kc = (eff_r - col_st).min((*k_blk).max(1));
        let need = padded_n.saturating_mul(kc);
        if v_rm_buf.len() < need {
            v_rm_buf.resize(need, 0.0_f32);
        }
        if y_gpu_buf.len() < need {
            y_gpu_buf.resize(need, 0.0_f64);
        }
        if is_full_ident {
            if kc == 1 {
                v_rm_buf[..n_train]
                    .copy_from_slice(&omega_c_t_f32[col_st * n_train..(col_st + 1) * n_train]);
            } else {
                let v_slice = &mut v_rm_buf[..n_train * kc];
                let mut scatter = || {
                    v_slice.par_chunks_mut(kc).enumerate().for_each(|(i, dst)| {
                        for c in 0..kc {
                            dst[c] = omega_c_t_f32[(col_st + c) * n_train + i];
                        }
                    });
                };
                if let Some(tp) = pool {
                    tp.install(&mut scatter);
                } else {
                    scatter();
                }
            }
        } else if let Some(ref inv) = inv_sid_unique {
            let v_slice = &mut v_rm_buf[..need];
            let mut scatter = || {
                v_slice
                    .par_chunks_mut(kc)
                    .enumerate()
                    .for_each(|(sid, dst)| {
                        let pos = inv[sid];
                        if pos != u32::MAX {
                            let i = pos as usize;
                            for c in 0..kc {
                                dst[c] = omega_c_t_f32[(col_st + c) * n_train + i];
                            }
                        } else {
                            dst.fill(0.0_f32);
                        }
                    });
            };
            if let Some(tp) = pool {
                tp.install(&mut scatter);
            } else {
                scatter();
            }
        } else {
            v_rm_buf[..need].fill(0.0_f32);
            for (i, &sid) in sample_idx.iter().enumerate() {
                let dst = &mut v_rm_buf[sid * kc..(sid + 1) * kc];
                for c in 0..kc {
                    dst[c] += omega_c_t_f32[(col_st + c) * n_train + i];
                }
            }
        }
        match ctx.ztz_chunk_f64(
            packed_for_gpu,
            bytes_per_snp,
            None,
            chunk_luts,
            cur_rows,
            padded_n,
            &v_rm_buf[..need],
            kc,
            &mut y_gpu_buf[..need],
            false,
        ) {
            Ok(()) => {
                let y_dst = &mut y_t_f32[col_st * n_train..(col_st + kc) * n_train];
                let y_src = &y_gpu_buf[..need];
                let mut gather = || {
                    y_dst
                        .par_chunks_mut(n_train)
                        .enumerate()
                        .for_each(|(c, dst_row)| {
                            for (i, &sid) in sample_idx.iter().enumerate() {
                                dst_row[i] += y_src[sid * kc + c] as f32;
                            }
                        });
                };
                if let Some(tp) = pool {
                    tp.install(&mut gather);
                } else {
                    gather();
                }
                col_st += kc;
            }
            Err(err) => {
                if kc > 1 {
                    *k_blk = (kc / 2).max(1);
                } else {
                    return Err(err);
                }
            }
        }
    }
    Ok(())
}

/// Resolves the target Nyström sketch rank for Dual PCG.
///
/// Environment overrides:
/// - `JANUSX_BLUP_PCG_PRECOND=identity|none|off|0`: disables Nyström preconditioning.
/// - `JANUSX_BLUP_NYSTROM_RANK=<r>`: overrides rank `r` (0 disables).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RrblupDualNystromEnvConfig {
    Disabled,
    Forced { explicit_rank: Option<usize> },
    Auto,
}

fn parse_rrblup_dual_nystrom_env(
    precond_raw: Option<&str>,
    rank_raw: Option<&str>,
) -> RrblupDualNystromEnvConfig {
    let mut forced_mode = false;
    if let Some(mode) = precond_raw {
        let lower = mode.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "identity" | "none" | "off" | "0" | "false") {
            return RrblupDualNystromEnvConfig::Disabled;
        }
        if matches!(lower.as_str(), "nystrom" | "on" | "1" | "true") {
            forced_mode = true;
        }
    }
    if let Some(rank_str) = rank_raw {
        if let Ok(parsed) = rank_str.trim().parse::<usize>() {
            if parsed == 0 {
                return RrblupDualNystromEnvConfig::Disabled;
            }
            return RrblupDualNystromEnvConfig::Forced {
                explicit_rank: Some(parsed),
            };
        }
    }
    if forced_mode {
        RrblupDualNystromEnvConfig::Forced {
            explicit_rank: None,
        }
    } else {
        RrblupDualNystromEnvConfig::Auto
    }
}

fn rrblup_dual_nystrom_env_config() -> RrblupDualNystromEnvConfig {
    let precond = std::env::var("JANUSX_BLUP_PCG_PRECOND").ok();
    let rank = std::env::var("JANUSX_BLUP_NYSTROM_RANK").ok();
    parse_rrblup_dual_nystrom_env(precond.as_deref(), rank.as_deref())
}

fn resolve_rrblup_dual_nystrom_from_env_config(
    cfg: RrblupDualNystromEnvConfig,
    n_train: usize,
    m: usize,
) -> Option<usize> {
    if n_train < 8 || m < 16 {
        return None;
    }
    match cfg {
        RrblupDualNystromEnvConfig::Disabled => None,
        RrblupDualNystromEnvConfig::Forced {
            explicit_rank: Some(parsed),
        } => Some(parsed.min(n_train.saturating_sub(1)).max(1)),
        RrblupDualNystromEnvConfig::Forced {
            explicit_rank: None,
        }
        | RrblupDualNystromEnvConfig::Auto => adaptive_nystrom_rank(n_train, m),
    }
}

/// Returns whether the Identity-only device-side PCG loop is permitted.
/// Explicit Nyström overrides (`JANUSX_BLUP_PCG_PRECOND=nystrom` or `JANUSX_BLUP_NYSTROM_RANK>0`,
/// when not disabled by `PRECOND=identity` or `RANK=0` and eligible for `(n_train, m)`)
/// always take precedence over the device-side PCG loop; if `JX_RRBLUP_PCG_GPU_LOOP=1` was also
/// explicitly set, emit a one-time warning through the unified native notice channel.
fn rrblup_allow_gpu_pcg_loop(n_train: usize, m: usize) -> bool {
    let cfg = rrblup_dual_nystrom_env_config();
    let forced_nystrom_active = matches!(cfg, RrblupDualNystromEnvConfig::Forced { .. })
        && resolve_rrblup_dual_nystrom_from_env_config(cfg, n_train, m).is_some();
    if !forced_nystrom_active {
        return true;
    }
    if let Ok(raw) = std::env::var("JX_RRBLUP_PCG_GPU_LOOP") {
        if matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ) {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::bed2bit_gpu::emit_native_notice(
                    "warning",
                    "[rrBLUP-PCG] JX_RRBLUP_PCG_GPU_LOOP=1 conflicts with explicit Nystrom preconditioner; using host PCG loop with Nystrom.",
                );
            }
        }
    }
    false
}

/// Unified Nyström gating decision shared across GPU batch, single-task Dual PCG,
/// and CPU fallback paths so resource-constrained fallbacks never turn Nyström back
/// on unexpectedly. Explicit env overrides (`JANUSX_BLUP_PCG_PRECOND=nystrom` or
/// `JANUSX_BLUP_NYSTROM_RANK=<r>`) always win unless explicitly disabled.
fn resolve_rrblup_dual_nystrom_rank(
    n_train: usize,
    m: usize,
    gpu_ctx: Option<&crate::bed2bit_gpu::Bed2BitGpuContext>,
) -> Option<usize> {
    let cfg = rrblup_dual_nystrom_env_config();
    let rank = resolve_rrblup_dual_nystrom_from_env_config(cfg, n_train, m)?;
    if matches!(cfg, RrblupDualNystromEnvConfig::Forced { .. }) {
        return Some(rank);
    }
    // On moderate-M panels (m <= 100k), building an r=512 Nyström sketch (~16k SNPs)
    // costs more compute and gigabytes of RAM than running Identity PCG directly.
    if m <= 100_000 {
        return None;
    }
    let eff_r = rank.min(n_train.saturating_sub(1));
    if eff_r == 0 {
        return None;
    }
    let per_task_bytes = (eff_r as u64).saturating_mul(n_train as u64).saturating_mul(4);
    let sketch_peak_bytes = (eff_r as u64)
        .saturating_mul(n_train as u64)
        .saturating_mul(16);
    let need_bytes = per_task_bytes.saturating_add(sketch_peak_bytes);
    if let Some(ctx) = gpu_ctx {
        if ctx.backend_tag().eq_ignore_ascii_case("metal")
            && need_bytes > ctx.gpu_budget_bytes() / 2
        {
            return None;
        }
    }
    if let Some(host_budget) = rrblup_effective_host_budget_bytes() {
        if need_bytes > host_budget / 2 {
            return None;
        }
    }
    Some(rank)
}

/// Builds a Randomized-Nyström spectral preconditioner for the Dual PCG operator
/// `A = P_0 (G^T G) P_0 + lambda_use * I_n` using a single pass over uniformly strided
/// individual markers (up to `~16,384` independent genome-wide loci; zero `N x N` GRM allocation).
/// Uses GPU 2-bit `ztz_chunk_f64` when `gpu_ctx` is available, falling back to an adaptive
/// memory-bounded CPU BLAS-3 path.
#[allow(clippy::too_many_arguments)]
fn build_rrblup_dual_nystrom_preconditioner(
    source: &mut RrblupPcgSource<'_>,
    n_samples: usize,
    n_train: usize,
    m: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&[usize]>,
    lambda_use: f32,
    rank: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
    gpu_ctx: Option<&crate::bed2bit_gpu::Bed2BitGpuContext>,
) -> Result<Option<NystromPreconditioner>, String> {
    if n_train < 4 || m == 0 || rank == 0 || !lambda_use.is_finite() || lambda_use <= 0.0 {
        return Ok(None);
    }
    let eff_r = rank.min(n_train.saturating_sub(1));
    if eff_r == 0 {
        return Ok(None);
    }

    let omega_c_t_f32 = generate_centered_orthonormal_probe_f32(
        n_train,
        eff_r,
        0x4A41_4E55_5358_0001_u64,
        pool,
    )?;

    // Sample uniformly strided individual markers across the full genome so that
    // high-density WGS panels (e.g. 8-12M SNPs) contribute ~16,384 LD-independent
    // loci rather than a few dozen contiguous LD blocks.
    const TARGET_SKETCH_SNPS: usize = 16_384;
    let stride = (m / TARGET_SKETCH_SNPS).max(1);
    let sampled_active: Vec<usize> = (0..m).step_by(stride).collect();
    let total_sampled = sampled_active.len();
    if total_sampled == 0 {
        return Ok(None);
    }

    let bytes_per_snp = match source {
        RrblupPcgSource::Resident { bytes_per_snp, .. }
        | RrblupPcgSource::Windowed { bytes_per_snp, .. } => *bytes_per_snp,
    };
    let padded_n = bytes_per_snp.saturating_mul(4);
    let gpu_full_fast = full_sample_fast && n_train == padded_n;

    let mut y_t_f32 = vec![0.0_f32; eff_r * n_train];
    let mut use_gpu = gpu_ctx.is_some() && bytes_per_snp > 0;
    let mut gpu_k_blk = gpu_ctx
        .map(|ctx| rrblup_gpu_sketch_k_tile(ctx, padded_n, eff_r))
        .unwrap_or(1);

    let cpu_chunk_rows = rrblup_nystrom_cpu_chunk_rows(n_train, total_sampled);
    let gpu_chunk_rows = ((64 * 1024 * 1024) / bytes_per_snp.max(1))
        .clamp(64, 4096)
        .min(total_sampled);
    let outer_chunk_rows = if use_gpu {
        gpu_chunk_rows
    } else {
        cpu_chunk_rows
    };

    let code4_lut = &packed_byte_lut().code4;
    let mut blk_buf: Vec<f32> = Vec::new();
    let mut z_buf: Vec<f32> = Vec::new();
    let mut y_blk_f32: Vec<f32> = Vec::new();
    let mut gpu_compact_buf: Vec<u8> = Vec::new();
    let mut gpu_luts: Vec<f32> = Vec::new();
    let mut gpu_v_rm: Vec<f32> = Vec::new();
    let mut gpu_y_buf: Vec<f64> = Vec::new();

    let mut chunk_src_rows: Vec<usize> = Vec::with_capacity(outer_chunk_rows);
    let mut chunk_flip: Vec<bool> = Vec::with_capacity(outer_chunk_rows);
    let mut chunk_mean: Vec<f32> = Vec::with_capacity(outer_chunk_rows);
    let mut chunk_inv_sd: Vec<f32> = Vec::with_capacity(outer_chunk_rows);
    let mut rel_indices: Vec<usize> = Vec::with_capacity(outer_chunk_rows);

    let mut idx = 0usize;
    while idx < total_sampled {
        let step = if use_gpu {
            gpu_chunk_rows
        } else {
            cpu_chunk_rows
        };
        let chunk = &sampled_active[idx..(idx + step).min(total_sampled)];
        idx += chunk.len();
        let cur_rows = chunk.len();

        chunk_src_rows.clear();
        chunk_flip.clear();
        chunk_mean.clear();
        chunk_inv_sd.clear();
        for &active_idx in chunk {
            let src_idx = packed_row_indices
                .map(|mp| mp[active_idx])
                .unwrap_or(active_idx);
            chunk_src_rows.push(src_idx);
            chunk_flip.push(row_flip[active_idx]);
            chunk_mean.push(row_mean[active_idx]);
            chunk_inv_sd.push(row_inv_sd[active_idx]);
        }

        if use_gpu {
            if let Some(ctx) = gpu_ctx {
                gpu_luts.clear();
                gpu_luts.reserve(cur_rows * 4);
                for r_i in 0..cur_rows {
                    let lut = row_2bit_value_lut(chunk_flip[r_i], chunk_mean[r_i], chunk_inv_sd[r_i]);
                    gpu_luts.extend_from_slice(&lut);
                }
                let packed_ok = match source {
                    RrblupPcgSource::Resident { packed_flat, .. } => {
                        gpu_compact_buf.clear();
                        gpu_compact_buf.reserve(cur_rows.saturating_mul(bytes_per_snp));
                        for &src_r in &chunk_src_rows {
                            let off = src_r * bytes_per_snp;
                            gpu_compact_buf
                                .extend_from_slice(&packed_flat[off..off + bytes_per_snp]);
                        }
                        true
                    }
                    RrblupPcgSource::Windowed { matrix, .. } => {
                        rel_indices.clear();
                        let packed_slice =
                            matrix.prepare_source_rows(&chunk_src_rows, &mut rel_indices)?;
                        gpu_compact_buf.clear();
                        gpu_compact_buf.reserve(cur_rows.saturating_mul(bytes_per_snp));
                        for &rel_r in &rel_indices {
                            let off = rel_r * bytes_per_snp;
                            gpu_compact_buf
                                .extend_from_slice(&packed_slice[off..off + bytes_per_snp]);
                        }
                        true
                    }
                };
                if packed_ok
                    && gpu_ztz_chunk_accumulate_sketch(
                        ctx,
                        &gpu_compact_buf,
                        bytes_per_snp,
                        &gpu_luts,
                        cur_rows,
                        padded_n,
                        sample_idx,
                        gpu_full_fast,
                        &omega_c_t_f32,
                        eff_r,
                        &mut gpu_k_blk,
                        &mut gpu_v_rm,
                        &mut gpu_y_buf,
                        &mut y_t_f32,
                        pool,
                    )
                    .is_ok()
                {
                    continue;
                }
                // GPU failed on this chunk; disable GPU for remaining chunks and fall through
                // to CPU sub-chunks below so this chunk is still accounted for exactly once.
                use_gpu = false;
                gpu_v_rm.clear();
                gpu_v_rm.shrink_to_fit();
                gpu_y_buf.clear();
                gpu_y_buf.shrink_to_fit();
                gpu_compact_buf.clear();
                gpu_compact_buf.shrink_to_fit();
                gpu_luts.clear();
                gpu_luts.shrink_to_fit();
            }
        }

        // CPU path (adaptive tile budget: sub-chunk if we fell back from a larger GPU chunk).
        let sub_step = cpu_chunk_rows.min(cur_rows);
        if blk_buf.len() < sub_step * n_train {
            blk_buf.resize(sub_step * n_train, 0.0_f32);
        }
        if z_buf.len() < sub_step * eff_r {
            z_buf.resize(sub_step * eff_r, 0.0_f32);
        }
        if y_blk_f32.len() < eff_r * n_train {
            y_blk_f32.resize(eff_r * n_train, 0.0_f32);
        }
        let mut sub_st = 0usize;
        while sub_st < cur_rows {
            let sub_ed = (sub_st + sub_step).min(cur_rows);
            let sub_rows = sub_ed - sub_st;
            let blk_slice = &mut blk_buf[..sub_rows * n_train];
            match source {
                RrblupPcgSource::Resident { packed_flat, .. } => {
                    decode_standardized_packed_block_rows_f32(
                        packed_flat,
                        bytes_per_snp,
                        n_samples,
                        &chunk_flip[sub_st..sub_ed],
                        &chunk_mean[sub_st..sub_ed],
                        &chunk_inv_sd[sub_st..sub_ed],
                        sample_idx,
                        full_sample_fast,
                        Some(&chunk_src_rows[sub_st..sub_ed]),
                        0usize,
                        blk_slice,
                        code4_lut,
                        pool,
                    )?
                }
                RrblupPcgSource::Windowed { matrix, .. } => {
                    rel_indices.clear();
                    let packed_slice = matrix
                        .prepare_source_rows(&chunk_src_rows[sub_st..sub_ed], &mut rel_indices)?;
                    decode_prepared_additive_block_packed_f32(
                        packed_slice,
                        bytes_per_snp,
                        n_samples,
                        &chunk_flip[sub_st..sub_ed],
                        &chunk_mean[sub_st..sub_ed],
                        &chunk_inv_sd[sub_st..sub_ed],
                        sample_idx,
                        full_sample_fast,
                        None,
                        Some(rel_indices.as_slice()),
                        0usize,
                        sub_rows,
                        blk_slice,
                        pool,
                    )?;
                }
            }

            let z_slice = &mut z_buf[..sub_rows * eff_r];
            unsafe {
                // Z (sub_rows x eff_r) = blk (sub_rows x n_train) * omega_c_t_f32^T (n_train x eff_r)
                cblas_sgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    sub_rows as CblasInt,
                    eff_r as CblasInt,
                    n_train as CblasInt,
                    1.0_f32,
                    blk_slice.as_ptr(),
                    n_train as CblasInt,
                    omega_c_t_f32.as_ptr(),
                    n_train as CblasInt,
                    0.0_f32,
                    z_slice.as_mut_ptr(),
                    eff_r as CblasInt,
                );
                // Y_blk^T (eff_r x n_train) = Z^T (eff_r x sub_rows) * blk (sub_rows x n_train)
                cblas_sgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_TRANS,
                    CBLAS_NO_TRANS,
                    eff_r as CblasInt,
                    n_train as CblasInt,
                    sub_rows as CblasInt,
                    1.0_f32,
                    z_slice.as_ptr(),
                    eff_r as CblasInt,
                    blk_slice.as_ptr(),
                    n_train as CblasInt,
                    0.0_f32,
                    y_blk_f32.as_mut_ptr(),
                    n_train as CblasInt,
                );
            }
            for (dst, &src) in y_t_f32.iter_mut().zip(y_blk_f32.iter()) {
                *dst += src;
            }
            sub_st = sub_ed;
        }
    }

    // Free sketch scratch buffers before converting to f64 for eigendecomposition.
    drop(blk_buf);
    drop(z_buf);
    drop(y_blk_f32);
    drop(gpu_compact_buf);
    drop(gpu_luts);
    drop(gpu_v_rm);
    drop(gpu_y_buf);

    // Scale to full marker count and apply left centering P_0 to each row of Y^T.
    let scale = (m as f64) / (total_sampled as f64);
    let inv_n = 1.0_f64 / (n_train as f64);
    let mut y_t_f64: Vec<f64> = y_t_f32.into_iter().map(|v| v as f64).collect();
    for k in 0..eff_r {
        let row = &mut y_t_f64[k * n_train..(k + 1) * n_train];
        let mean = row.iter().sum::<f64>() * inv_n;
        for v in row.iter_mut() {
            *v = (*v - mean) * scale;
        }
    }

    let omega_f64: Vec<f64> = omega_c_t_f32.into_iter().map(|v| v as f64).collect();
    let precond = NystromPreconditioner::from_sketch_owned_f32_only(
        omega_f64,
        y_t_f64,
        n_train,
        eff_r,
        lambda_use as f64,
    )?;
    if precond.eff_rank() == 0 {
        Ok(None)
    } else {
        Ok(Some(precond))
    }
}

/// Builds per-task `NystromPreconditioner`s for a batch of Dual PCG tasks (e.g. CV folds)
/// in a **single shared pass** over ~16,384 uniformly strided genome-wide SNPs.
/// Uses GPU 2-bit `ztz_chunk_f64` when `gpu_ctx` is available, falling back to an adaptive
/// memory-bounded CPU BLAS-3 path.
#[allow(clippy::too_many_arguments)]
fn build_rrblup_dual_nystrom_preconditioners_batch(
    matrix: &mut WindowedBedMatrix,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    tasks: &[BatchPcgTask],
    pool: Option<&Arc<rayon::ThreadPool>>,
    gpu_ctx: Option<&crate::bed2bit_gpu::Bed2BitGpuContext>,
) -> Result<Vec<Option<NystromPreconditioner>>, String> {
    let k_tasks = tasks.len();
    if k_tasks == 0 || m == 0 || n_samples == 0 {
        return Ok(vec![None; k_tasks]);
    }
    // Group eligible tasks by exact `(train_idx, eff_r)`: all tasks in this batch share the
    // exact same `row_flip`, `row_mean`, `row_inv_sd`, `packed_row_indices`, and kernel, so
    // identical `train_idx` yields an identical Nyström eigenspace `(U, mu)` that can be
    // shared via `Arc` while applying each trait's `lambda_use` independently.
    struct BasisGroup {
        rep_task_idx: usize,
        n_train: usize,
        eff_r: usize,
        member_task_indices: Vec<usize>,
    }
    let mut basis_groups: Vec<BasisGroup> = Vec::with_capacity(k_tasks);
    let mut group_map: std::collections::HashMap<(&[usize], usize), usize> =
        std::collections::HashMap::with_capacity(k_tasks);
    for (c, task) in tasks.iter().enumerate() {
        if !task.lambda_use.is_finite() || task.lambda_use <= 0.0 {
            continue;
        }
        let Some(rank) = resolve_rrblup_dual_nystrom_rank(task.train_idx.len(), m, gpu_ctx) else {
            continue;
        };
        let n_c = task.train_idx.len();
        let eff_r = rank.min(n_c.saturating_sub(1));
        if eff_r > 0 {
            let key = (task.train_idx.as_slice(), eff_r);
            if let Some(&g_idx) = group_map.get(&key) {
                basis_groups[g_idx].member_task_indices.push(c);
            } else {
                let g_idx = basis_groups.len();
                group_map.insert(key, g_idx);
                basis_groups.push(BasisGroup {
                    rep_task_idx: c,
                    n_train: n_c,
                    eff_r,
                    member_task_indices: vec![c],
                });
            }
        }
    }
    if basis_groups.is_empty() {
        return Ok(vec![None; k_tasks]);
    }

    const TARGET_SKETCH_SNPS: usize = 16_384;
    // Cap concurrent TaskSketch buffers (`omega_c_t_f32` + `y_t_f32`) to <= 1.5 GiB per
    // sub-batch so large-N multi-fold runs (e.g. 360k-450k samples x 5 folds on 16 GiB
    // Apple Silicon unified memory) never hold all folds' sketch matrices simultaneously.
    const BATCH_SKETCH_BUDGET_BYTES: usize = 1536 * 1024 * 1024;
    let stride = (m / TARGET_SKETCH_SNPS).max(1);
    let sampled_active: Vec<usize> = (0..m).step_by(stride).collect();
    let total_sampled = sampled_active.len();
    if total_sampled == 0 {
        return Ok(vec![None; k_tasks]);
    }

    struct TaskSketch {
        group_idx: usize,
        task_idx: usize,
        n_train: usize,
        eff_r: usize,
        lambda_use: f64,
        omega_c_t_f32: Vec<f32>,
        omega_full_t_f32: Vec<f32>,
        y_t_f32: Vec<f32>,
    }

    let padded_n = bytes_per_snp.saturating_mul(4);
    let mut use_gpu = gpu_ctx.is_some() && bytes_per_snp > 0;
    let cpu_chunk_rows = rrblup_nystrom_cpu_chunk_rows(n_samples, total_sampled);
    let gpu_chunk_rows = ((64 * 1024 * 1024) / bytes_per_snp.max(1))
        .clamp(64, 4096)
        .min(total_sampled);
    let full_sample_idx: Vec<usize> = (0..n_samples).collect();
    let scale = (m as f64) / (total_sampled as f64);
    let mut out: Vec<Option<NystromPreconditioner>> = vec![None; k_tasks];

    let mut pos = 0usize;
    while pos < basis_groups.len() {
        let mut sub_bytes = 0usize;
        let mut end = pos;
        while end < basis_groups.len() {
            let g = &basis_groups[end];
            let task_bytes = g.eff_r.saturating_mul(g.n_train).saturating_mul(8); // omega_f32 + y_f32
            if end > pos && sub_bytes.saturating_add(task_bytes) > BATCH_SKETCH_BUDGET_BYTES {
                break;
            }
            sub_bytes = sub_bytes.saturating_add(task_bytes);
            end += 1;
        }

        let mut sketches: Vec<TaskSketch> = Vec::with_capacity(end - pos);
        let mut max_eff_r = 0usize;
        for (offset, g) in basis_groups[pos..end].iter().enumerate() {
            let g_idx = pos + offset;
            let c = g.rep_task_idx;
            max_eff_r = max_eff_r.max(g.eff_r);
            let omega_c_t_f32 = generate_centered_orthonormal_probe_f32(
                g.n_train,
                g.eff_r,
                // Match the single-task probe. Batch ordering and memory-driven
                // chunk boundaries must not change the basis for a training set.
                0x4A41_4E55_5358_0001_u64,
                pool,
            )?;
            sketches.push(TaskSketch {
                group_idx: g_idx,
                task_idx: c,
                n_train: g.n_train,
                eff_r: g.eff_r,
                lambda_use: tasks[c].lambda_use as f64,
                omega_c_t_f32,
                omega_full_t_f32: Vec::new(),
                y_t_f32: vec![0.0_f32; g.eff_r * g.n_train],
            });
        }
        pos = end;

        let mut gpu_k_blk = gpu_ctx
            .map(|ctx| rrblup_gpu_sketch_k_tile(ctx, padded_n, max_eff_r))
            .unwrap_or(1);
        let outer_chunk_rows = if use_gpu {
            gpu_chunk_rows
        } else {
            cpu_chunk_rows
        };

        let mut blk_buf: Vec<f32> = Vec::new();
        let mut z_buf: Vec<f32> = Vec::new();
        let mut y_full_f32: Vec<f32> = Vec::new();
        let mut gpu_compact_buf: Vec<u8> = Vec::new();
        let mut gpu_luts: Vec<f32> = Vec::new();
        let mut gpu_v_rm: Vec<f32> = Vec::new();
        let mut gpu_y_buf: Vec<f64> = Vec::new();

        let mut chunk_src_rows: Vec<usize> = Vec::with_capacity(outer_chunk_rows);
        let mut chunk_flip: Vec<bool> = Vec::with_capacity(outer_chunk_rows);
        let mut chunk_mean: Vec<f32> = Vec::with_capacity(outer_chunk_rows);
        let mut chunk_inv_sd: Vec<f32> = Vec::with_capacity(outer_chunk_rows);
        let mut rel_indices: Vec<usize> = Vec::with_capacity(outer_chunk_rows);

        let mut idx = 0usize;
        while idx < total_sampled {
            let step = if use_gpu {
                gpu_chunk_rows
            } else {
                cpu_chunk_rows
            };
            let chunk = &sampled_active[idx..(idx + step).min(total_sampled)];
            idx += chunk.len();
            let cur_rows = chunk.len();

            chunk_src_rows.clear();
            chunk_flip.clear();
            chunk_mean.clear();
            chunk_inv_sd.clear();
            for &active_idx in chunk {
                let src_idx = packed_row_indices
                    .map(|mp| mp[active_idx])
                    .unwrap_or(active_idx);
                chunk_src_rows.push(src_idx);
                chunk_flip.push(row_flip[active_idx]);
                chunk_mean.push(row_mean[active_idx]);
                chunk_inv_sd.push(row_inv_sd[active_idx]);
            }

            if use_gpu {
                if let Some(ctx) = gpu_ctx {
                    rel_indices.clear();
                    let packed_slice =
                        matrix.prepare_source_rows(&chunk_src_rows, &mut rel_indices)?;
                    gpu_compact_buf.clear();
                    gpu_compact_buf.reserve(cur_rows.saturating_mul(bytes_per_snp));
                    for &rel_r in &rel_indices {
                        let off = rel_r * bytes_per_snp;
                        gpu_compact_buf
                            .extend_from_slice(&packed_slice[off..off + bytes_per_snp]);
                    }
                    gpu_luts.clear();
                    gpu_luts.reserve(cur_rows * 4);
                    for r_i in 0..cur_rows {
                        let lut = row_2bit_value_lut(
                            chunk_flip[r_i],
                            chunk_mean[r_i],
                            chunk_inv_sd[r_i],
                        );
                        gpu_luts.extend_from_slice(&lut);
                    }

                    let mut gpu_failed_at: Option<usize> = None;
                    for (sk_i, sk) in sketches.iter_mut().enumerate() {
                        let train_idx = &tasks[sk.task_idx].train_idx;
                        let full_fast = is_identity_indices(train_idx, padded_n);
                        if gpu_ztz_chunk_accumulate_sketch(
                            ctx,
                            &gpu_compact_buf,
                            bytes_per_snp,
                            &gpu_luts,
                            cur_rows,
                            padded_n,
                            train_idx,
                            full_fast,
                            &sk.omega_c_t_f32,
                            sk.eff_r,
                            &mut gpu_k_blk,
                            &mut gpu_v_rm,
                            &mut gpu_y_buf,
                            &mut sk.y_t_f32,
                            pool,
                        )
                        .is_err()
                        {
                            gpu_failed_at = Some(sk_i);
                            break;
                        }
                    }
                    if gpu_failed_at.is_none() {
                        continue;
                    }
                    use_gpu = false;
                    gpu_v_rm.clear();
                    gpu_v_rm.shrink_to_fit();
                    gpu_y_buf.clear();
                    gpu_y_buf.shrink_to_fit();
                    gpu_compact_buf.clear();
                    gpu_compact_buf.shrink_to_fit();
                    gpu_luts.clear();
                    gpu_luts.shrink_to_fit();

                    let sk_start = gpu_failed_at.unwrap_or(0);
                    for sk in &mut sketches[sk_start..] {
                        if sk.omega_full_t_f32.is_empty() {
                            let train_idx = &tasks[sk.task_idx].train_idx;
                            let mut full_t = vec![0.0_f32; sk.eff_r * n_samples];
                            for row_k in 0..sk.eff_r {
                                let src = &sk.omega_c_t_f32
                                    [row_k * sk.n_train..(row_k + 1) * sk.n_train];
                                let dst =
                                    &mut full_t[row_k * n_samples..(row_k + 1) * n_samples];
                                for (i, &sid) in train_idx.iter().enumerate() {
                                    dst[sid] += src[i];
                                }
                            }
                            sk.omega_full_t_f32 = full_t;
                        }
                    }
                    let sub_step = cpu_chunk_rows.min(cur_rows);
                    if blk_buf.len() < sub_step * n_samples {
                        blk_buf.resize(sub_step * n_samples, 0.0_f32);
                    }
                    if z_buf.len() < sub_step * max_eff_r {
                        z_buf.resize(sub_step * max_eff_r, 0.0_f32);
                    }
                    if y_full_f32.len() < max_eff_r * n_samples {
                        y_full_f32.resize(max_eff_r * n_samples, 0.0_f32);
                    }
                    let mut sub_st = 0usize;
                    while sub_st < cur_rows {
                        let sub_ed = (sub_st + sub_step).min(cur_rows);
                        let sub_rows = sub_ed - sub_st;
                        let blk_slice = &mut blk_buf[..sub_rows * n_samples];
                        rel_indices.clear();
                        let packed_slice = matrix.prepare_source_rows(
                            &chunk_src_rows[sub_st..sub_ed],
                            &mut rel_indices,
                        )?;
                        decode_prepared_additive_block_packed_f32(
                            packed_slice,
                            bytes_per_snp,
                            n_samples,
                            &chunk_flip[sub_st..sub_ed],
                            &chunk_mean[sub_st..sub_ed],
                            &chunk_inv_sd[sub_st..sub_ed],
                            &full_sample_idx,
                            true,
                            None,
                            Some(rel_indices.as_slice()),
                            0usize,
                            sub_rows,
                            blk_slice,
                            pool,
                        )?;
                        for sk in &mut sketches[sk_start..] {
                            let eff_r = sk.eff_r;
                            let z_slice = &mut z_buf[..sub_rows * eff_r];
                            let y_slice = &mut y_full_f32[..eff_r * n_samples];
                            unsafe {
                                cblas_sgemm_dispatch(
                                    CBLAS_ROW_MAJOR,
                                    CBLAS_NO_TRANS,
                                    CBLAS_TRANS,
                                    sub_rows as CblasInt,
                                    eff_r as CblasInt,
                                    n_samples as CblasInt,
                                    1.0_f32,
                                    blk_slice.as_ptr(),
                                    n_samples as CblasInt,
                                    sk.omega_full_t_f32.as_ptr(),
                                    n_samples as CblasInt,
                                    0.0_f32,
                                    z_slice.as_mut_ptr(),
                                    eff_r as CblasInt,
                                );
                                cblas_sgemm_dispatch(
                                    CBLAS_ROW_MAJOR,
                                    CBLAS_TRANS,
                                    CBLAS_NO_TRANS,
                                    eff_r as CblasInt,
                                    n_samples as CblasInt,
                                    sub_rows as CblasInt,
                                    1.0_f32,
                                    z_slice.as_ptr(),
                                    eff_r as CblasInt,
                                    blk_slice.as_ptr(),
                                    n_samples as CblasInt,
                                    0.0_f32,
                                    y_slice.as_mut_ptr(),
                                    n_samples as CblasInt,
                                );
                            }
                            let train_idx = &tasks[sk.task_idx].train_idx;
                            let n_c = sk.n_train;
                            for row_k in 0..eff_r {
                                let src_row =
                                    &y_slice[row_k * n_samples..(row_k + 1) * n_samples];
                                let dst_row = &mut sk.y_t_f32[row_k * n_c..(row_k + 1) * n_c];
                                for (i, &sid) in train_idx.iter().enumerate() {
                                    dst_row[i] += src_row[sid];
                                }
                            }
                        }
                        sub_st = sub_ed;
                    }
                    continue;
                }
            }

            // Pure CPU path (adaptive tile budget).
            for sk in sketches.iter_mut() {
                if sk.omega_full_t_f32.is_empty() {
                    let train_idx = &tasks[sk.task_idx].train_idx;
                    let mut full_t = vec![0.0_f32; sk.eff_r * n_samples];
                    for row_k in 0..sk.eff_r {
                        let src =
                            &sk.omega_c_t_f32[row_k * sk.n_train..(row_k + 1) * sk.n_train];
                        let dst = &mut full_t[row_k * n_samples..(row_k + 1) * n_samples];
                        for (i, &sid) in train_idx.iter().enumerate() {
                            dst[sid] += src[i];
                        }
                    }
                    sk.omega_full_t_f32 = full_t;
                }
            }
            if blk_buf.len() < cur_rows * n_samples {
                blk_buf.resize(cur_rows * n_samples, 0.0_f32);
            }
            if z_buf.len() < cur_rows * max_eff_r {
                z_buf.resize(cur_rows * max_eff_r, 0.0_f32);
            }
            if y_full_f32.len() < max_eff_r * n_samples {
                y_full_f32.resize(max_eff_r * n_samples, 0.0_f32);
            }

            let blk_slice = &mut blk_buf[..cur_rows * n_samples];
            rel_indices.clear();
            let packed_slice = matrix.prepare_source_rows(&chunk_src_rows, &mut rel_indices)?;
            decode_prepared_additive_block_packed_f32(
                packed_slice,
                bytes_per_snp,
                n_samples,
                &chunk_flip,
                &chunk_mean,
                &chunk_inv_sd,
                &full_sample_idx,
                true,
                None,
                Some(rel_indices.as_slice()),
                0usize,
                cur_rows,
                blk_slice,
                pool,
            )?;

            for sk in sketches.iter_mut() {
                let eff_r = sk.eff_r;
                let z_slice = &mut z_buf[..cur_rows * eff_r];
                let y_slice = &mut y_full_f32[..eff_r * n_samples];
                unsafe {
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        cur_rows as CblasInt,
                        eff_r as CblasInt,
                        n_samples as CblasInt,
                        1.0_f32,
                        blk_slice.as_ptr(),
                        n_samples as CblasInt,
                        sk.omega_full_t_f32.as_ptr(),
                        n_samples as CblasInt,
                        0.0_f32,
                        z_slice.as_mut_ptr(),
                        eff_r as CblasInt,
                    );
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_TRANS,
                        CBLAS_NO_TRANS,
                        eff_r as CblasInt,
                        n_samples as CblasInt,
                        cur_rows as CblasInt,
                        1.0_f32,
                        z_slice.as_ptr(),
                        eff_r as CblasInt,
                        blk_slice.as_ptr(),
                        n_samples as CblasInt,
                        0.0_f32,
                        y_slice.as_mut_ptr(),
                        n_samples as CblasInt,
                    );
                }
                let train_idx = &tasks[sk.task_idx].train_idx;
                let n_c = sk.n_train;
                for row_k in 0..eff_r {
                    let src_row = &y_slice[row_k * n_samples..(row_k + 1) * n_samples];
                    let dst_row = &mut sk.y_t_f32[row_k * n_c..(row_k + 1) * n_c];
                    for (i, &sid) in train_idx.iter().enumerate() {
                        dst_row[i] += src_row[sid];
                    }
                }
            }
        }

        drop(blk_buf);
        drop(z_buf);
        drop(y_full_f32);
        drop(gpu_compact_buf);
        drop(gpu_luts);
        drop(gpu_v_rm);
        drop(gpu_y_buf);

        for mut sk in sketches {
            sk.omega_full_t_f32 = Vec::new();
            let inv_n = 1.0_f64 / (sk.n_train as f64);
            let mut y_t_f64: Vec<f64> = sk.y_t_f32.into_iter().map(|v| v as f64).collect();
            for row_k in 0..sk.eff_r {
                let row = &mut y_t_f64[row_k * sk.n_train..(row_k + 1) * sk.n_train];
                let mean = row.iter().sum::<f64>() * inv_n;
                for v in row.iter_mut() {
                    *v = (*v - mean) * scale;
                }
            }
            let omega_f64: Vec<f64> = sk.omega_c_t_f32.into_iter().map(|v| v as f64).collect();
            let precond = NystromPreconditioner::from_sketch_owned_f32_only(
                omega_f64,
                y_t_f64,
                sk.n_train,
                sk.eff_r,
                sk.lambda_use,
            )?;
            if precond.eff_rank() > 0 {
                let members = &basis_groups[sk.group_idx].member_task_indices;
                for &member_idx in &members[1..] {
                    let member_lam = tasks[member_idx].lambda_use as f64;
                    out[member_idx] = Some(precond.with_lambda(member_lam)?);
                }
                out[sk.task_idx] = Some(precond);
            }
        }
    }
    Ok(out)
}

impl RrblupDualFusedPcgOperator<'_> {
    fn build_nystrom_preconditioner_with_rank(
        &mut self,
        rank: usize,
    ) -> Result<Option<NystromPreconditioner>, String> {
        let padded_n = self.bytes_per_snp.saturating_mul(4);
        let full_sample_fast = is_identity_indices(self.sample_idx, padded_n);
        build_rrblup_dual_nystrom_preconditioner(
            &mut self.source,
            padded_n,
            self.n_train,
            self.m,
            self.row_flip,
            self.row_mean,
            self.row_inv_sd,
            self.sample_idx,
            full_sample_fast,
            self.packed_row_indices,
            self.lambda_use,
            rank,
            self.pool,
            self.gpu_ctx.as_deref(),
        )
    }

    fn build_nystrom_preconditioner(&mut self) -> Result<Option<NystromPreconditioner>, String> {
        let Some(rank) = resolve_rrblup_dual_nystrom_rank(
            self.n_train,
            self.m,
            self.gpu_ctx.as_deref(),
        ) else {
            return Ok(None);
        };
        self.build_nystrom_preconditioner_with_rank(rank)
    }
}

impl RrblupDualPcgOperator<'_> {
    fn build_nystrom_preconditioner(&mut self) -> Result<Option<NystromPreconditioner>, String> {
        let Some(rank) = resolve_rrblup_dual_nystrom_rank(self.n_train, self.m, None) else {
            return Ok(None);
        };
        build_rrblup_dual_nystrom_preconditioner(
            &mut self.source,
            self.n_samples,
            self.n_train,
            self.m,
            self.row_flip,
            self.row_mean,
            self.row_inv_sd,
            self.sample_idx,
            self.full_sample_fast,
            self.packed_row_indices,
            self.lambda_use,
            rank,
            self.pool,
            None,
        )
    }
}

impl RrblupDualAnyPcgOperator<'_> {
    fn build_nystrom_preconditioner(&mut self) -> Result<Option<NystromPreconditioner>, String> {
        match self {
            Self::Block(inner) => inner.build_nystrom_preconditioner(),
            Self::Fused(inner) => inner.build_nystrom_preconditioner(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rrblup_dual_recover_beta_and_test_fused(
    source: &mut RrblupPcgSource<'_>,
    bytes_per_snp: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    train_idx: &[usize],
    test_idx: &[usize],
    packed_row_indices: Option<&[usize]>,
    block_rows: usize,
    alpha_c: &[f32],
    y_mean: f64,
    need_sum_ss: bool,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(Vec<f32>, f32, Vec<f64>, f64), String> {
    let m = row_mean.len();
    let n_train = train_idx.len();
    let n_test = test_idx.len();
    let n_train_f64 = n_train as f64;
    let row_step = block_rows.max(1).min(m.max(1));
    let padded_n = bytes_per_snp.saturating_mul(4);
    let n_threads = pool
        .map_or_else(rayon::current_num_threads, |tp| tp.current_num_threads())
        .max(1);

    let mut alpha_full = vec![0.0_f32; padded_n];
    for (i, &sid) in train_idx.iter().enumerate() {
        alpha_full[sid] += alpha_c[i];
    }
    let train_mult = build_train_sample_multiplicity(train_idx, padded_n);
    let ss_plan = if need_sum_ss {
        crate::bed2bit_gpu::Bit2SubsetCountPlan::new(bytes_per_snp, train_idx)
    } else {
        None
    };
    let mut beta = vec![0.0_f32; m];
    let mut u_all_f64 = vec![0.0_f64; padded_n];
    let mut sum_ss_global = 0.0_f64;
    let mut rel_indices = Vec::new();
    let use_double_buffer = matches!(source, RrblupPcgSource::Windowed { .. }) && m > row_step;

    let mut process_chunk = |row_start: usize,
                             cur_rows: usize,
                             packed_slice: &[u8],
                             rel_map: Option<&[usize]>,
                             base_offset: usize| {
        let row_end = row_start + cur_rows;
        let packed_for_cpu = if rel_map.is_some() {
            packed_slice
        } else {
            &packed_slice[base_offset * bytes_per_snp..(base_offset + cur_rows) * bytes_per_snp]
        };
        cpu_2bit_ztz_chunk_multi_rhs(
            packed_for_cpu,
            bytes_per_snp,
            row_start,
            cur_rows,
            rel_map,
            row_flip,
            row_mean,
            row_inv_sd,
            &alpha_full,
            1,
            &mut u_all_f64,
            Some(&mut beta[row_start..row_end]),
            pool,
        );
        if need_sum_ss {
            let ss_for_row = |local_r: usize| -> f64 {
                let global_r = row_start + local_r;
                let inv_sd = row_inv_sd[global_r];
                if inv_sd == 0.0_f32 {
                    return 0.0_f64;
                }
                let src_r = rel_map
                    .map(|mp| mp[local_r])
                    .unwrap_or(base_offset + local_r);
                let row = &packed_slice[src_r * bytes_per_snp..(src_r + 1) * bytes_per_snp];
                let v_lut = row_2bit_value_lut(row_flip[global_r], row_mean[global_r], inv_sd);
                let cnt = if let Some(plan) = ss_plan.as_ref() {
                    let (c0, c2, c3) = plan.count_c023(row);
                    [c0, 0, c2, c3]
                } else {
                    row_2bit_train_counts(row, &train_mult)
                };
                row_2bit_centered_ss(&cnt, &v_lut, n_train_f64).1
            };
            sum_ss_global += if n_threads > 1 && cur_rows > 1 {
                let run_par = || (0..cur_rows).into_par_iter().map(ss_for_row).sum::<f64>();
                if let Some(tp) = pool {
                    tp.install(run_par)
                } else {
                    run_par()
                }
            } else {
                (0..cur_rows).map(ss_for_row).sum::<f64>()
            };
        }
    };

    if use_double_buffer {
        let mut next_row = 0usize;
        let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let producer_err_bg = Arc::clone(&producer_err);
        let init_cap = row_step.saturating_mul(bytes_per_snp);
        run_double_buffer(
            2usize,
            || PackedChunkBuffer {
                row_start: 0,
                row_end: 0,
                io_secs: 0.0,
                packed: Vec::with_capacity(init_cap),
                rel_indices: Vec::with_capacity(row_step),
                has_rel_indices: false,
            },
            |buf| {
                if next_row >= m {
                    return false;
                }
                let st = next_row;
                let ed = fused_2bit_bounded_chunk_end(
                    st,
                    m,
                    row_step,
                    bytes_per_snp,
                    packed_row_indices,
                );
                buf.row_start = st;
                buf.row_end = ed;
                let res = match source {
                    RrblupPcgSource::Windowed { matrix, .. } => {
                        if let Some(indices) = packed_row_indices {
                            buf.rel_indices.clear();
                            buf.has_rel_indices = true;
                            matrix.prepare_source_rows(&indices[st..ed], &mut buf.rel_indices)
                        } else {
                            buf.has_rel_indices = false;
                            matrix.read_source_range(st, ed)
                        }
                    }
                    RrblupPcgSource::Resident { .. } => unreachable!(),
                };
                match res {
                    Ok(slice) => {
                        let cur_rows = ed - st;
                        let need_bytes = cur_rows.saturating_mul(bytes_per_snp);
                        buf.packed.clear();
                        if buf.has_rel_indices && slice.len() > need_bytes {
                            buf.packed.reserve(need_bytes);
                            for &rel_r in &buf.rel_indices {
                                let off = rel_r * bytes_per_snp;
                                buf.packed
                                    .extend_from_slice(&slice[off..off + bytes_per_snp]);
                            }
                            buf.has_rel_indices = false;
                        } else {
                            buf.packed.extend_from_slice(slice);
                        }
                    }
                    Err(err) => {
                        if let Ok(mut slot) = producer_err_bg.lock() {
                            *slot = Some(err);
                        }
                        buf.row_end = buf.row_start;
                        next_row = m;
                        return false;
                    }
                }
                next_row = ed;
                next_row < m
            },
            |buf| {
                if let Ok(slot) = producer_err.lock() {
                    if let Some(err) = slot.as_ref() {
                        return Err(err.clone());
                    }
                }
                let cur_rows = buf.row_end.saturating_sub(buf.row_start);
                if cur_rows == 0 {
                    return Ok(());
                }
                let rel_map = if buf.has_rel_indices {
                    Some(buf.rel_indices.as_slice())
                } else {
                    None
                };
                process_chunk(buf.row_start, cur_rows, buf.packed.as_slice(), rel_map, 0);
                Ok::<(), String>(())
            },
        )?;
        let final_err = producer_err.lock().ok().and_then(|slot| slot.clone());
        if let Some(err) = final_err {
            return Err(err);
        }
    } else {
        for row_start in (0..m).step_by(row_step) {
            let cur_rows = (m - row_start).min(row_step);
            let row_end = row_start + cur_rows;
            let (packed_slice, rel_map, base_offset): (&[u8], Option<&[usize]>, usize) =
                match source {
                    RrblupPcgSource::Resident { packed_flat, .. } => {
                        if let Some(indices) = packed_row_indices {
                            (*packed_flat, Some(&indices[row_start..row_end]), 0usize)
                        } else {
                            (*packed_flat, None, row_start)
                        }
                    }
                    RrblupPcgSource::Windowed { matrix, .. } => {
                        if let Some(indices) = packed_row_indices {
                            rel_indices.clear();
                            let slice = matrix.prepare_source_rows(
                                &indices[row_start..row_end],
                                &mut rel_indices,
                            )?;
                            (slice, Some(rel_indices.as_slice()), 0usize)
                        } else {
                            let slice = matrix.read_source_range(row_start, row_end)?;
                            (slice, None, 0usize)
                        }
                    }
                };
            process_chunk(row_start, cur_rows, packed_slice, rel_map, base_offset);
        }
    }

    let dot_mean_beta: f64 = if n_train > 0 {
        train_mult
            .iter()
            .zip(u_all_f64.iter())
            .map(|(&cnt, &u)| (cnt as f64) * u)
            .sum::<f64>()
            / n_train_f64
    } else {
        0.0_f64
    };
    let alpha_use = (y_mean - dot_mean_beta) as f32;
    let pred_test_ret: Vec<f64> = if n_test > 0 {
        test_idx
            .iter()
            .map(|&sid| u_all_f64[sid] + (alpha_use as f64))
            .collect()
    } else {
        Vec::new()
    };
    Ok((beta, alpha_use, pred_test_ret, sum_ss_global))
}

#[allow(clippy::too_many_arguments)]
fn decode_standardized_block_f32(
    source: &mut RrblupPcgSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&[usize]>,
    row_start: usize,
    out: &mut [f32],
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    let n_out = sample_idx.len();
    if n_out == 0 || out.is_empty() {
        return Ok(());
    }
    let cur_rows = out.len().saturating_div(n_out.max(1));
    let row_end = row_start.saturating_add(cur_rows);
    match source {
        RrblupPcgSource::Resident {
            packed_flat,
            bytes_per_snp,
        } => decode_standardized_packed_block_rows_f32(
            packed_flat,
            *bytes_per_snp,
            n_samples,
            row_flip,
            row_mean,
            row_inv_sd,
            sample_idx,
            full_sample_fast,
            packed_row_indices,
            row_start,
            out,
            code4_lut,
            pool,
        ),
        RrblupPcgSource::Windowed {
            matrix,
            bytes_per_snp,
        } => {
            let packed_slice = if let Some(indices) = packed_row_indices {
                let source_rows = &indices[row_start..row_end];
                let mut rel_indices = Vec::with_capacity(cur_rows);
                let packed_slice = matrix.prepare_source_rows(source_rows, &mut rel_indices)?;
                return decode_prepared_additive_block_packed_f32(
                    packed_slice,
                    *bytes_per_snp,
                    n_samples,
                    &row_flip[row_start..row_end],
                    &row_mean[row_start..row_end],
                    &row_inv_sd[row_start..row_end],
                    sample_idx,
                    full_sample_fast,
                    None,
                    Some(rel_indices.as_slice()),
                    0usize,
                    cur_rows,
                    out,
                    pool,
                );
            } else {
                matrix.read_source_range(row_start, row_end)?
            };
            decode_prepared_additive_block_packed_f32(
                packed_slice,
                *bytes_per_snp,
                n_samples,
                &row_flip[row_start..row_end],
                &row_mean[row_start..row_end],
                &row_inv_sd[row_start..row_end],
                sample_idx,
                full_sample_fast,
                None,
                None,
                0usize,
                cur_rows,
                out,
                pool,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_standardized_block_rows_chunked_f32(
    source: &mut RrblupPcgSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&[usize]>,
    row_block: usize,
    out: &mut [f32],
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    let n_out = sample_idx.len();
    if n_out == 0 || out.is_empty() {
        return Ok(());
    }
    let total_rows = out.len().saturating_div(n_out.max(1));
    if total_rows == 0 {
        return Ok(());
    }
    let row_step = row_block.max(1).min(total_rows);
    let mut tick = 0usize;
    for row_start in (0..total_rows).step_by(row_step) {
        let row_end = (row_start + row_step).min(total_rows);
        let out_slice = &mut out[row_start * n_out..row_end * n_out];
        decode_standardized_block_f32(
            source,
            n_samples,
            row_flip,
            row_mean,
            row_inv_sd,
            sample_idx,
            full_sample_fast,
            packed_row_indices,
            row_start,
            out_slice,
            code4_lut,
            pool,
        )?;
        tick += row_end - row_start;
        if tick >= row_step.saturating_mul(64).max(1) {
            check_ctrlc()?;
            tick = 0;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pcg_x_mul_samples(
    source: &mut RrblupPcgSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&[usize]>,
    block_rows: usize,
    weights: &[f32],
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
    timing: Option<&mut PcgMatvecTiming>,
) -> Result<Vec<f32>, String> {
    let m = weights.len();
    let n_out = sample_idx.len();
    let mut out = vec![0.0_f32; n_out];
    if m == 0 || n_out == 0 {
        return Ok(out);
    }
    let row_step = block_rows.max(1).min(m.max(1));
    let mut decode_acc = 0.0_f64;
    let mut mul_acc = 0.0_f64;
    let use_double_buffer = matches!(source, RrblupPcgSource::Windowed { .. }) && m > row_step;
    if use_double_buffer {
        let pool_cloned = pool.cloned();
        let mut next_row = 0usize;
        let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let producer_err_bg = Arc::clone(&producer_err);
        run_double_buffer(
            2usize,
            || DecodedBlockBuffer {
                row_start: 0,
                row_end: 0,
                decode_secs: 0.0,
                block: vec![0.0_f32; row_step * n_out],
            },
            |buf| {
                if next_row >= m {
                    return false;
                }
                let st = next_row;
                let ed = (st + row_step).min(m);
                let cur_rows = ed - st;
                buf.row_start = st;
                buf.row_end = ed;
                let t_decode = Instant::now();
                let blk_slice = &mut buf.block[..cur_rows * n_out];
                if let Err(err) = decode_standardized_block_f32(
                    source,
                    n_samples,
                    row_flip,
                    row_mean,
                    row_inv_sd,
                    sample_idx,
                    full_sample_fast,
                    packed_row_indices,
                    st,
                    blk_slice,
                    code4_lut,
                    pool_cloned.as_ref(),
                ) {
                    if let Ok(mut slot) = producer_err_bg.lock() {
                        *slot = Some(err);
                    }
                    buf.row_end = buf.row_start;
                    next_row = m;
                    return false;
                }
                buf.decode_secs = t_decode.elapsed().as_secs_f64();
                next_row = ed;
                next_row < m
            },
            |buf| {
                if let Ok(slot) = producer_err.lock() {
                    if let Some(err) = slot.as_ref() {
                        return Err(err.clone());
                    }
                }
                let st = buf.row_start;
                let ed = buf.row_end;
                let cur_rows = ed - st;
                decode_acc += buf.decode_secs;
                let t_mul = Instant::now();
                row_major_block_t_mul_vec_accum_f32(
                    &buf.block[..cur_rows * n_out],
                    cur_rows,
                    n_out,
                    &weights[st..ed],
                    &mut out,
                    pool,
                );
                mul_acc += t_mul.elapsed().as_secs_f64();
                check_ctrlc()?;
                Ok::<(), String>(())
            },
        )?;
        let final_err = producer_err.lock().ok().and_then(|slot| slot.clone());
        if let Some(err) = final_err {
            return Err(err);
        }
    } else {
        let mut block = vec![0.0_f32; row_step * n_out];
        let mut tick = 0usize;
        for st in (0..m).step_by(row_step) {
            let ed = (st + row_step).min(m);
            let cur_rows = ed - st;
            let blk_slice = &mut block[..cur_rows * n_out];
            let t_decode = Instant::now();
            decode_standardized_block_f32(
                source,
                n_samples,
                row_flip,
                row_mean,
                row_inv_sd,
                sample_idx,
                full_sample_fast,
                packed_row_indices,
                st,
                blk_slice,
                code4_lut,
                pool,
            )?;
            decode_acc += t_decode.elapsed().as_secs_f64();
            let t_mul = Instant::now();
            row_major_block_t_mul_vec_accum_f32(
                blk_slice,
                cur_rows,
                n_out,
                &weights[st..ed],
                &mut out,
                pool,
            );
            mul_acc += t_mul.elapsed().as_secs_f64();
            tick += cur_rows;
            if tick >= row_step.saturating_mul(64).max(1) {
                check_ctrlc()?;
                tick = 0;
            }
        }
    }
    if let Some(t) = timing {
        t.decode_secs += decode_acc;
        t.mul_secs += mul_acc;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn pcg_xt_mul_rows(
    source: &mut RrblupPcgSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&[usize]>,
    block_rows: usize,
    u: &[f32],
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
    timing: Option<&mut PcgMatvecTiming>,
) -> Result<Vec<f32>, String> {
    let m = row_flip.len();
    let n_out = sample_idx.len();
    if u.len() != n_out {
        return Err(format!(
            "pcg_xt_mul_rows length mismatch: len(u)={} != n_samples_subset={n_out}",
            u.len()
        ));
    }
    let mut out = vec![0.0_f32; m];
    if m == 0 || n_out == 0 {
        return Ok(out);
    }
    let row_step = block_rows.max(1).min(m.max(1));
    let mut decode_acc = 0.0_f64;
    let mut mul_acc = 0.0_f64;
    let use_double_buffer = matches!(source, RrblupPcgSource::Windowed { .. }) && m > row_step;
    if use_double_buffer {
        let pool_cloned = pool.cloned();
        let mut next_row = 0usize;
        let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let producer_err_bg = Arc::clone(&producer_err);
        run_double_buffer(
            2usize,
            || DecodedBlockBuffer {
                row_start: 0,
                row_end: 0,
                decode_secs: 0.0,
                block: vec![0.0_f32; row_step * n_out],
            },
            |buf| {
                if next_row >= m {
                    return false;
                }
                let st = next_row;
                let ed = (st + row_step).min(m);
                let cur_rows = ed - st;
                buf.row_start = st;
                buf.row_end = ed;
                let t_decode = Instant::now();
                let blk_slice = &mut buf.block[..cur_rows * n_out];
                if let Err(err) = decode_standardized_block_f32(
                    source,
                    n_samples,
                    row_flip,
                    row_mean,
                    row_inv_sd,
                    sample_idx,
                    full_sample_fast,
                    packed_row_indices,
                    st,
                    blk_slice,
                    code4_lut,
                    pool_cloned.as_ref(),
                ) {
                    if let Ok(mut slot) = producer_err_bg.lock() {
                        *slot = Some(err);
                    }
                    buf.row_end = buf.row_start;
                    next_row = m;
                    return false;
                }
                buf.decode_secs = t_decode.elapsed().as_secs_f64();
                next_row = ed;
                next_row < m
            },
            |buf| {
                if let Ok(slot) = producer_err.lock() {
                    if let Some(err) = slot.as_ref() {
                        return Err(err.clone());
                    }
                }
                let st = buf.row_start;
                let ed = buf.row_end;
                let cur_rows = ed - st;
                decode_acc += buf.decode_secs;
                let mut tmp = vec![0.0_f32; cur_rows];
                let t_mul = Instant::now();
                row_major_block_mul_vec_f32(
                    &buf.block[..cur_rows * n_out],
                    cur_rows,
                    n_out,
                    u,
                    &mut tmp,
                    pool,
                );
                mul_acc += t_mul.elapsed().as_secs_f64();
                out[st..ed].copy_from_slice(&tmp);
                check_ctrlc()?;
                Ok::<(), String>(())
            },
        )?;
        let final_err = producer_err.lock().ok().and_then(|slot| slot.clone());
        if let Some(err) = final_err {
            return Err(err);
        }
    } else {
        let mut block = vec![0.0_f32; row_step * n_out];
        let mut tmp = vec![0.0_f32; row_step];
        let mut tick = 0usize;
        for st in (0..m).step_by(row_step) {
            let ed = (st + row_step).min(m);
            let cur_rows = ed - st;
            let blk_slice = &mut block[..cur_rows * n_out];
            let t_decode = Instant::now();
            decode_standardized_block_f32(
                source,
                n_samples,
                row_flip,
                row_mean,
                row_inv_sd,
                sample_idx,
                full_sample_fast,
                packed_row_indices,
                st,
                blk_slice,
                code4_lut,
                pool,
            )?;
            decode_acc += t_decode.elapsed().as_secs_f64();
            let out_blk = &mut tmp[..cur_rows];
            let t_mul = Instant::now();
            row_major_block_mul_vec_f32(blk_slice, cur_rows, n_out, u, out_blk, pool);
            mul_acc += t_mul.elapsed().as_secs_f64();
            out[st..ed].copy_from_slice(out_blk);
            tick += cur_rows;
            if tick >= row_step.saturating_mul(64).max(1) {
                check_ctrlc()?;
                tick = 0;
            }
        }
    }
    if let Some(t) = timing {
        t.decode_secs += decode_acc;
        t.mul_secs += mul_acc;
    }
    Ok(out)
}

#[inline]
fn sample_var_f64(v: &[f64], pool: Option<&Arc<rayon::ThreadPool>>) -> f64 {
    let n = v.len();
    if n <= 1 {
        return 0.0;
    }
    let use_parallel = pool.is_some() && n >= RRBLUP_PAR_VEC_THRESHOLD;
    let mean = if use_parallel {
        let run = || v.par_iter().copied().sum::<f64>() / (n as f64);
        if let Some(tp) = pool {
            tp.install(run)
        } else {
            run()
        }
    } else {
        v.iter().sum::<f64>() / (n as f64)
    };
    let ss = if use_parallel {
        let run = || {
            v.par_iter()
                .map(|&x| {
                    let d = x - mean;
                    d * d
                })
                .sum::<f64>()
        };
        if let Some(tp) = pool {
            tp.install(run)
        } else {
            run()
        }
    } else {
        let mut ss_local = 0.0_f64;
        for &x in v {
            let d = x - mean;
            ss_local += d * d;
        }
        ss_local
    };
    ss / ((n - 1) as f64)
}

#[inline]
fn parse_nonnegative_index_vec_i64(values: &[i64], name: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::with_capacity(values.len());
    for (i, &raw) in values.iter().enumerate() {
        if raw < 0 {
            return Err(format!("{name}[{i}] must be >= 0, got {raw}"));
        }
        out.push(raw as usize);
    }
    Ok(out)
}

#[inline]
fn is_identity_row_indices(indices: &[usize]) -> bool {
    indices
        .iter()
        .enumerate()
        .all(|(dst_row, &src_row)| dst_row == src_row)
}

struct RrblupExactSnpPreparedInner {
    n_samples: usize,
    n_train: usize,
    n_eff: usize,
    m: usize,
    rank: usize,
    m_effective: usize,
    sample_block: usize,
    stream_row_block: usize,
    train_idx: Vec<usize>,
    packed_row_indices: Option<Vec<usize>>,
    row_flip: Vec<bool>,
    row_mean: Vec<f32>,
    row_inv_sd: Vec<f32>,
    train_row_mean: Vec<f32>,
    eigvals: Vec<f64>,
    evecs: Vec<f64>, // row-major (m, rank)
    eig_backend: String,
}

#[pyclass]
pub struct RrblupExactSnpCache {
    inner: Arc<RrblupExactSnpPreparedInner>,
}

#[pymethods]
impl RrblupExactSnpCache {
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples
    }

    #[getter]
    fn n_train(&self) -> usize {
        self.inner.n_train
    }

    #[getter]
    fn m(&self) -> usize {
        self.inner.m
    }

    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank
    }

    #[getter]
    fn m_effective(&self) -> usize {
        self.inner.m_effective
    }

    #[getter]
    fn eig_backend(&self) -> String {
        self.inner.eig_backend.clone()
    }
}

#[pyclass(name = "RrblupCenteredExactSnpCache")]
pub struct RrblupCenteredExactSnpCache {
    inner: Arc<RrblupExactSnpPreparedInner>,
}

#[pymethods]
impl RrblupCenteredExactSnpCache {
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples
    }

    #[getter]
    fn n_train(&self) -> usize {
        self.inner.n_train
    }

    #[getter]
    fn m(&self) -> usize {
        self.inner.m
    }

    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank
    }

    #[getter]
    fn m_effective(&self) -> usize {
        self.inner.m_effective
    }

    #[getter]
    fn eig_backend(&self) -> String {
        self.inner.eig_backend.clone()
    }
}

const RRBLUP_EXACT_SUBTRACTION_FALLBACK_DIRECT_MSG: &str =
    "__RRBLUP_EXACT_SUBTRACTION_FALLBACK_DIRECT__";

#[inline]
fn rrblup_source_fingerprint_from_handle<'a>(
    source: &'a RrblupPcgSource<'_>,
    fallback: &'a str,
) -> Result<&'a str, String> {
    match source {
        RrblupPcgSource::Windowed { matrix, .. } => matrix.source_fingerprint().ok_or_else(|| {
            "rrBLUP exact CV subtraction requires a verified genotype file identity fingerprint."
                .to_string()
        }),
        RrblupPcgSource::Resident { .. } => {
            let trimmed = fallback.trim();
            if trimmed.is_empty() {
                Err(
                    "rrBLUP exact CV subtraction requires a non-empty resident genotype source fingerprint."
                        .to_string(),
                )
            } else {
                Ok(trimmed)
            }
        }
    }
}

struct RrblupExactSnpRawFullInner {
    source_fingerprint: String,
    n_samples: usize,
    n_full: usize,
    m: usize,
    m_effective: usize,
    scale_mode: RrblupScaleMode,
    full_train_idx: Vec<usize>,
    packed_row_indices: Option<Vec<usize>>,
    row_flip: Vec<bool>,
    row_mean: Vec<f32>,
    row_inv_sd: Vec<f32>,
    a_full_raw: Vec<f64>,
    row_sum_full: Vec<f64>,
    raw_full_trace: f64,
}

#[pyclass(name = "RrblupExactSnpRawCache")]
pub struct RrblupExactSnpRawCache {
    inner: Arc<RrblupExactSnpRawFullInner>,
}

#[pymethods]
impl RrblupExactSnpRawCache {
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples
    }

    #[getter]
    fn n_full(&self) -> usize {
        self.inner.n_full
    }

    #[getter]
    fn m(&self) -> usize {
        self.inner.m
    }

    #[getter]
    fn m_effective(&self) -> usize {
        self.inner.m_effective
    }
}

#[inline]
fn row_major_block_row_sum_and_cast_f64(
    block_f32: &[f32],
    rows: usize,
    cols: usize,
    row_sum_accum: &mut [f64],
    row_sum_sign: f64,
    block_f64: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block_f32.len(), rows.saturating_mul(cols));
    debug_assert_eq!(row_sum_accum.len(), rows);
    debug_assert_eq!(block_f64.len(), rows.saturating_mul(cols));
    let prefer_parallel = prefer_parallel_block_vec(rows, cols, pool)
        && rust_sgemm_prefers_rayon_rowmajor_f32_kernel();
    if prefer_parallel {
        let mut row_sum_local = vec![0.0_f64; rows];
        let mut run = || {
            row_sum_local
                .par_iter_mut()
                .zip(block_f64.par_chunks_mut(cols))
                .enumerate()
                .for_each(|(r, (sum_slot, dst_row))| {
                    let src_row = &block_f32[r * cols..(r + 1) * cols];
                    let mut acc = 0.0_f64;
                    for c in 0..cols {
                        let v = src_row[c] as f64;
                        dst_row[c] = v;
                        acc += v;
                    }
                    *sum_slot = acc;
                });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
        for r in 0..rows {
            row_sum_accum[r] += row_sum_sign * row_sum_local[r];
        }
        return;
    }
    for r in 0..rows {
        let src_row = &block_f32[r * cols..(r + 1) * cols];
        let dst_row = &mut block_f64[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f64;
        for c in 0..cols {
            let v = src_row[c] as f64;
            dst_row[c] = v;
            acc += v;
        }
        row_sum_accum[r] += row_sum_sign * acc;
    }
}

#[inline]
fn symmetrize_upper_minus_rank1_in_place(
    a_upper: &mut [f64],
    n: usize,
    row_sum: &[f64],
    scale: f64,
) {
    debug_assert_eq!(a_upper.len(), n.saturating_mul(n));
    debug_assert_eq!(row_sum.len(), n);
    for i in 0..n {
        let rs_i = row_sum[i];
        for j in i..n {
            let v = a_upper[i * n + j] - scale * rs_i * row_sum[j];
            a_upper[i * n + j] = v;
            a_upper[j * n + i] = v;
        }
    }
}

#[inline]
fn rrblup_exact_reml_cost_from_spectrum(
    lambda: f64,
    eigvals: &[f64],
    y_proj: &[f64],
    y_resid_ss: f64,
    n_eff: usize,
) -> f64 {
    if !(lambda.is_finite() && lambda > 0.0) {
        return f64::INFINITY;
    }
    let r = eigvals.len();
    if r != y_proj.len() || n_eff == 0 || n_eff < r {
        return f64::INFINITY;
    }
    let mut quad = 0.0_f64;
    let mut log_det = 0.0_f64;
    let mut y_proj_ss = 0.0_f64;
    for k in 0..r {
        let s = eigvals[k];
        let yk = y_proj[k];
        if !(s.is_finite() && s >= 0.0 && yk.is_finite()) {
            return f64::INFINITY;
        }
        let vk = s + lambda;
        if !(vk.is_finite() && vk > 0.0) {
            return f64::INFINITY;
        }
        quad += (yk * yk) / vk;
        log_det += vk.ln();
        y_proj_ss += yk * yk;
    }
    let null_df = n_eff.saturating_sub(r);
    let null_ss = (y_resid_ss - y_proj_ss).max(0.0_f64);
    if null_df > 0 {
        quad += null_ss / lambda;
        log_det += (null_df as f64) * lambda.ln();
    }
    if !(quad.is_finite() && quad > 0.0 && log_det.is_finite()) {
        return f64::INFINITY;
    }
    let n_eff_f = n_eff as f64;
    0.5_f64 * (n_eff_f * quad.ln() + log_det)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_rrblup_exact_gram_from_source(
    source: &mut RrblupPcgSource<'_>,
    n_samples: usize,
    sample_idx: &[usize],
    row_flip_keep: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    sample_block_use: usize,
    stream_row_block: usize,
    a_star: &mut [f64],
    row_sum: &mut [f64],
    dsyrk_alpha: f64,
    row_sum_sign: f64,
    threads: usize,
    blas_threads: usize,
    stage_timing: bool,
) -> Result<(f64, f64, f64), String> {
    let n_subset = sample_idx.len();
    if n_subset == 0 {
        return Ok((0.0_f64, 0.0_f64, 0.0_f64));
    }
    let eff_m = row_mean.len();
    let blk_cap = sample_block_use.max(1).min(n_subset);
    let pool_owned = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let pool_ref = pool_owned.as_ref();
    let code4_lut = packed_byte_lut().code4;
    let mut block_f32 = vec![0.0_f32; eff_m * blk_cap];
    let mut block_f64 = vec![0.0_f64; eff_m * blk_cap];
    let mut build_a_decode_secs = 0.0_f64;
    let mut build_a_cast_secs = 0.0_f64;
    let mut build_a_rankk_secs = 0.0_f64;
    let blas_threads_effective = if blas_threads > 0 {
        blas_threads.max(1)
    } else {
        1usize
    };
    let _blas_guard = OpenBlasThreadGuard::enter(blas_threads_effective);
    let use_chunked_stream_decode =
        matches!(source, RrblupPcgSource::Windowed { .. }) && stream_row_block < eff_m;

    for cst in (0..n_subset).step_by(blk_cap) {
        let ced = (cst + blk_cap).min(n_subset);
        let cur_n = ced - cst;
        let blk_slice_f32 = &mut block_f32[..eff_m * cur_n];
        let t_decode = if stage_timing {
            Some(Instant::now())
        } else {
            None
        };
        if use_chunked_stream_decode {
            decode_standardized_block_rows_chunked_f32(
                source,
                n_samples,
                row_flip_keep,
                row_mean,
                row_inv_sd,
                &sample_idx[cst..ced],
                is_identity_indices(&sample_idx[cst..ced], n_samples),
                packed_row_indices,
                stream_row_block,
                blk_slice_f32,
                &code4_lut,
                pool_ref,
            )?;
        } else {
            decode_standardized_block_f32(
                source,
                n_samples,
                row_flip_keep,
                row_mean,
                row_inv_sd,
                &sample_idx[cst..ced],
                is_identity_indices(&sample_idx[cst..ced], n_samples),
                packed_row_indices,
                0usize,
                blk_slice_f32,
                &code4_lut,
                pool_ref,
            )?;
        }
        if let Some(t0) = t_decode {
            build_a_decode_secs += t0.elapsed().as_secs_f64();
        }
        let blk_slice_f64 = &mut block_f64[..eff_m * cur_n];
        let t_cast = if stage_timing {
            Some(Instant::now())
        } else {
            None
        };
        row_major_block_row_sum_and_cast_f64(
            blk_slice_f32,
            eff_m,
            cur_n,
            row_sum,
            row_sum_sign,
            blk_slice_f64,
            pool_ref,
        );
        if let Some(t0) = t_cast {
            build_a_cast_secs += t0.elapsed().as_secs_f64();
        }
        let t_rankk = if stage_timing {
            Some(Instant::now())
        } else {
            None
        };
        unsafe {
            cblas_dsyrk_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_UPPER,
                CBLAS_NO_TRANS,
                eff_m as CblasInt,
                cur_n as CblasInt,
                dsyrk_alpha,
                blk_slice_f64.as_ptr(),
                cur_n as CblasInt,
                1.0_f64,
                a_star.as_mut_ptr(),
                eff_m as CblasInt,
            );
        }
        if let Some(t0) = t_rankk {
            build_a_rankk_secs += t0.elapsed().as_secs_f64();
        }
        check_ctrlc()?;
    }
    Ok((build_a_decode_secs, build_a_cast_secs, build_a_rankk_secs))
}

#[allow(clippy::too_many_arguments)]
fn finalize_rrblup_exact_snp_cache_from_gram(
    mut a_star: Vec<f64>,
    row_sum: Vec<f64>,
    n_samples: usize,
    train_idx: Vec<usize>,
    row_flip_keep: Vec<bool>,
    row_mean: Vec<f32>,
    row_inv_sd: Vec<f32>,
    packed_row_indices: Option<Vec<usize>>,
    sample_block_use: usize,
    stream_row_block: usize,
    m_effective: usize,
    blas_threads: usize,
    subtraction_trace_scale: Option<f64>,
    stage_timing: bool,
    prepare_t0: Option<Instant>,
    build_a_decode_secs: f64,
    build_a_cast_secs: f64,
    build_a_rankk_secs: f64,
) -> Result<RrblupExactSnpPreparedInner, String> {
    let n_train = train_idx.len();
    let eff_m = row_mean.len();
    let blas_threads_effective = if blas_threads > 0 {
        blas_threads.max(1)
    } else {
        1usize
    };
    let _blas_guard = OpenBlasThreadGuard::enter(blas_threads_effective);
    if stage_timing {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT prepare checkpoint stage=post_build_A {}",
            rrblup_exact_memory_snapshot(),
        ));
    }
    let t_center = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    let center_scale = 1.0_f64 / (n_train as f64);
    let train_row_mean: Vec<f32> = row_sum
        .iter()
        .map(|v| (*v / (n_train as f64)) as f32)
        .collect();
    symmetrize_upper_minus_rank1_in_place(&mut a_star, eff_m, &row_sum, center_scale);
    drop(row_sum);
    let center_secs = t_center
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);
    let t_eigh = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    let (evals_all, mut evecs, eig_backend) = symmetric_eigh_f64_row_major(&a_star, eff_m)?;
    drop(a_star);
    if stage_timing {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT prepare checkpoint stage=post_eigh backend={} {}",
            eig_backend,
            rrblup_exact_memory_snapshot(),
        ));
    }
    let eigh_secs = t_eigh
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);
    let max_eval = evals_all.last().copied().unwrap_or(0.0_f64).max(0.0_f64);
    let tol = f64::EPSILON * max_eval.max(1.0_f64) * (eff_m.max(1) as f64);
    if let Some(trace_scale) = subtraction_trace_scale {
        let cancel_tol = 64.0_f64 * f64::EPSILON * trace_scale.max(1.0_f64) * (eff_m.max(1) as f64);
        if max_eval <= cancel_tol || evals_all.iter().any(|&v| v > tol && v <= cancel_tol) {
            return Err(RRBLUP_EXACT_SUBTRACTION_FALLBACK_DIRECT_MSG.to_string());
        }
    }
    let n_eff = n_train.saturating_sub(1);
    let mut keep_start = evals_all.iter().position(|&v| v > tol).ok_or_else(|| {
        "rrblup_exact_snp_packed found no positive spectrum after centering.".to_string()
    })?;
    let rank_pos = eff_m.saturating_sub(keep_start);
    if rank_pos > n_eff {
        keep_start = eff_m.saturating_sub(n_eff);
    }
    let eigvals = evals_all[keep_start..].to_vec();
    let rank = eigvals.len();
    if n_eff == 0 || n_eff < rank {
        return Err(format!(
            "rrblup_exact_snp_packed invalid effective df: n_eff={n_eff}, rank={rank}"
        ));
    }
    let t_basis = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    if rank < eff_m || keep_start > 0 {
        for i in 0..eff_m {
            let src_start = i * eff_m + keep_start;
            let src_end = i * eff_m + eff_m;
            let dst_start = i * rank;
            evecs.copy_within(src_start..src_end, dst_start);
        }
        evecs.truncate(eff_m * rank);
    }
    let basis_secs = t_basis
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);
    if let Some(t0) = prepare_t0 {
        let total_secs = t0.elapsed().as_secs_f64().max(1e-12_f64);
        let build_a_secs =
            build_a_decode_secs + build_a_cast_secs + build_a_rankk_secs + center_secs;
        let known_secs = build_a_secs + eigh_secs + basis_secs;
        let other_secs = (total_secs - known_secs).max(0.0_f64);
        let pct = |x: f64| -> f64 { (x * 100.0) / total_secs };
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT prepare timing n_train={} m={} rank={} build_A={:.3}s ({:.1}%) [decode={:.3}s cast={:.3}s syrk={:.3}s center={:.3}s] eigh={:.3}s ({:.1}%) basis={:.3}s ({:.1}%) other={:.3}s ({:.1}%) total={:.3}s backend={}",
            n_train,
            eff_m,
            rank,
            build_a_secs,
            pct(build_a_secs),
            build_a_decode_secs,
            build_a_cast_secs,
            build_a_rankk_secs,
            center_secs,
            eigh_secs,
            pct(eigh_secs),
            basis_secs,
            pct(basis_secs),
            other_secs,
            pct(other_secs),
            total_secs,
            eig_backend,
        ));
    }

    Ok(RrblupExactSnpPreparedInner {
        n_samples,
        n_train,
        n_eff,
        m: eff_m,
        rank,
        m_effective,
        sample_block: sample_block_use,
        stream_row_block,
        train_idx,
        packed_row_indices,
        row_flip: row_flip_keep,
        row_mean,
        row_inv_sd,
        train_row_mean,
        eigvals,
        evecs,
        eig_backend: eig_backend.to_string(),
    })
}

#[allow(clippy::too_many_arguments)]
fn build_rrblup_exact_snp_cache_from_source(
    mut source: RrblupPcgSource<'_>,
    n_samples: usize,
    train_idx: Vec<usize>,
    row_flip_keep: Vec<bool>,
    row_mean: Vec<f32>,
    row_inv_sd: Vec<f32>,
    packed_row_indices: Option<Vec<usize>>,
    sample_block_use: usize,
    stream_row_block: usize,
    m_effective: usize,
    threads: usize,
    blas_threads: usize,
) -> Result<RrblupExactSnpPreparedInner, String> {
    let stage_timing = env_truthy("JX_GS_EXACT_STAGE_TIMING") || env_truthy("JX_GS_DEBUG_STAGE");
    let prepare_t0 = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    let n_train = train_idx.len();
    if n_train <= 1 {
        return Err("rrBLUP exact SNP cache requires at least two training samples.".to_string());
    }
    let eff_m = row_mean.len();
    if eff_m == 0 {
        return Err("rrBLUP exact SNP cache received zero active markers.".to_string());
    }
    let source_backend = if matches!(source, RrblupPcgSource::Resident { .. }) {
        "resident"
    } else {
        "windowed"
    };
    let window_target_bytes = if source_backend == "windowed" {
        stream_row_block
            .max(1)
            .saturating_mul(n_samples.div_ceil(4).max(1))
            .saturating_mul(2)
    } else {
        0usize
    };
    let mut a_star = vec![0.0_f64; eff_m * eff_m];
    let mut row_sum = vec![0.0_f64; eff_m];
    if stage_timing {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT prepare workspace n_train={} m={} sample_block={} stream_row_block={} backend={} alloc[a_star={} row_sum={} window_target={}] {}",
            n_train,
            eff_m,
            sample_block_use,
            stream_row_block,
            source_backend,
            format_bytes((a_star.len() * std::mem::size_of::<f64>()) as u64),
            format_bytes((row_sum.len() * std::mem::size_of::<f64>()) as u64),
            format_bytes(window_target_bytes as u64),
            rrblup_exact_memory_snapshot(),
        ));
    }
    let (build_a_decode_secs, build_a_cast_secs, build_a_rankk_secs) =
        accumulate_rrblup_exact_gram_from_source(
            &mut source,
            n_samples,
            &train_idx,
            row_flip_keep.as_slice(),
            row_mean.as_slice(),
            row_inv_sd.as_slice(),
            packed_row_indices.as_deref(),
            sample_block_use,
            stream_row_block,
            &mut a_star,
            &mut row_sum,
            1.0_f64,
            1.0_f64,
            threads,
            blas_threads,
            stage_timing,
        )?;
    drop(source);
    finalize_rrblup_exact_snp_cache_from_gram(
        a_star,
        row_sum,
        n_samples,
        train_idx,
        row_flip_keep,
        row_mean,
        row_inv_sd,
        packed_row_indices,
        sample_block_use,
        stream_row_block,
        m_effective,
        blas_threads,
        None,
        stage_timing,
        prepare_t0,
        build_a_decode_secs,
        build_a_cast_secs,
        build_a_rankk_secs,
    )
}

fn compute_val_complement_indices(
    full_idx: &[usize],
    train_idx: &[usize],
) -> Result<Vec<usize>, String> {
    if train_idx.len() > full_idx.len() {
        return Err(format!(
            "rrBLUP exact CV subtraction requires train_idx (len={}) to be a subset of full_train_idx (len={}).",
            train_idx.len(),
            full_idx.len()
        ));
    }
    let mut remaining: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::with_capacity(train_idx.len());
    for &idx in train_idx {
        *remaining.entry(idx).or_insert(0usize) += 1;
    }
    let mut val_idx = Vec::with_capacity(full_idx.len().saturating_sub(train_idx.len()));
    for &idx in full_idx {
        if let Some(cnt) = remaining.get_mut(&idx) {
            if *cnt > 0 {
                *cnt -= 1;
                if *cnt == 0 {
                    remaining.remove(&idx);
                }
                continue;
            }
        }
        val_idx.push(idx);
    }
    if !remaining.is_empty() {
        return Err(
            "rrBLUP exact CV subtraction found train_idx sample(s) absent from full_train_idx."
                .to_string(),
        );
    }
    Ok(val_idx)
}

#[allow(clippy::too_many_arguments)]
fn build_rrblup_exact_snp_raw_full_from_source(
    mut source: RrblupPcgSource<'_>,
    source_fingerprint: String,
    n_samples: usize,
    full_train_idx: Vec<usize>,
    row_flip_keep: Vec<bool>,
    row_mean: Vec<f32>,
    row_inv_sd: Vec<f32>,
    packed_row_indices: Option<Vec<usize>>,
    sample_block_use: usize,
    stream_row_block: usize,
    m_effective: usize,
    scale_mode: RrblupScaleMode,
    threads: usize,
    blas_threads: usize,
) -> Result<RrblupExactSnpRawFullInner, String> {
    let stage_timing = env_truthy("JX_GS_EXACT_STAGE_TIMING") || env_truthy("JX_GS_DEBUG_STAGE");
    let t0 = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    let n_full = full_train_idx.len();
    if n_full <= 1 {
        return Err(
            "rrBLUP exact SNP raw full cache requires at least two training samples.".to_string(),
        );
    }
    let eff_m = row_mean.len();
    if eff_m == 0 {
        return Err("rrBLUP exact SNP raw full cache received zero active markers.".to_string());
    }
    let mut a_full_raw = vec![0.0_f64; eff_m * eff_m];
    let mut row_sum_full = vec![0.0_f64; eff_m];
    let resolved_fingerprint =
        rrblup_source_fingerprint_from_handle(&source, source_fingerprint.as_str())?.to_string();
    let (dec_s, cast_s, syrk_s) = accumulate_rrblup_exact_gram_from_source(
        &mut source,
        n_samples,
        &full_train_idx,
        row_flip_keep.as_slice(),
        row_mean.as_slice(),
        row_inv_sd.as_slice(),
        packed_row_indices.as_deref(),
        sample_block_use,
        stream_row_block,
        &mut a_full_raw,
        &mut row_sum_full,
        1.0_f64,
        1.0_f64,
        threads,
        blas_threads,
        stage_timing,
    )?;
    drop(source);
    let raw_full_trace: f64 = (0..eff_m)
        .map(|i| a_full_raw[i * eff_m + i].max(0.0_f64))
        .sum();
    if let Some(start) = t0 {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT raw_full timing n_full={} m={} decode={:.3}s cast={:.3}s syrk={:.3}s total={:.3}s",
            n_full,
            eff_m,
            dec_s,
            cast_s,
            syrk_s,
            start.elapsed().as_secs_f64(),
        ));
    }
    Ok(RrblupExactSnpRawFullInner {
        source_fingerprint: resolved_fingerprint,
        n_samples,
        n_full,
        m: eff_m,
        m_effective,
        scale_mode,
        full_train_idx,
        packed_row_indices,
        row_flip: row_flip_keep,
        row_mean,
        row_inv_sd,
        a_full_raw,
        row_sum_full,
        raw_full_trace,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_rrblup_exact_snp_cache_from_raw_full<'a, F>(
    raw_full: &RrblupExactSnpRawFullInner,
    source_fingerprint: &str,
    build_source: F,
    n_samples: usize,
    train_idx: Vec<usize>,
    row_flip_keep: Vec<bool>,
    row_mean: Vec<f32>,
    row_inv_sd: Vec<f32>,
    packed_row_indices: Option<Vec<usize>>,
    sample_block_use: usize,
    stream_row_block: usize,
    m_effective: usize,
    scale_mode: RrblupScaleMode,
    threads: usize,
    blas_threads: usize,
) -> Result<RrblupExactSnpPreparedInner, String>
where
    F: Fn() -> Result<RrblupPcgSource<'a>, String>,
{
    let stage_timing = env_truthy("JX_GS_EXACT_STAGE_TIMING") || env_truthy("JX_GS_DEBUG_STAGE");
    let prepare_t0 = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    let n_train = train_idx.len();
    if n_train <= 1 {
        return Err("rrBLUP exact SNP cache requires at least two training samples.".to_string());
    }
    let eff_m = row_mean.len();
    if eff_m == 0 {
        return Err("rrBLUP exact SNP cache received zero active markers.".to_string());
    }
    if raw_full.scale_mode != scale_mode {
        return Err("rrBLUP exact CV subtraction scale_mode mismatch.".to_string());
    }
    if raw_full.n_samples != n_samples || raw_full.m != eff_m {
        return Err(format!(
            "rrBLUP exact CV subtraction dimension mismatch: raw_full=({}, {}), fold=({}, {}).",
            raw_full.n_samples, raw_full.m, n_samples, eff_m
        ));
    }
    if raw_full.row_flip != row_flip_keep || raw_full.packed_row_indices != packed_row_indices {
        return Err("rrBLUP exact CV subtraction marker metadata mismatch.".to_string());
    }
    if raw_full.row_mean != row_mean || raw_full.row_inv_sd != row_inv_sd {
        return Err(
            "rrBLUP exact CV subtraction requires identical row_mean/row_inv_sd as raw_full."
                .to_string(),
        );
    }
    let val_idx = compute_val_complement_indices(&raw_full.full_train_idx, &train_idx)?;
    let mut source = build_source()?;
    let resolved_fp = rrblup_source_fingerprint_from_handle(&source, source_fingerprint)?;
    if raw_full.source_fingerprint != resolved_fp {
        return Err(format!(
            "rrBLUP exact CV subtraction genotype source mismatch: cached={}, requested={resolved_fp}.",
            raw_full.source_fingerprint
        ));
    }
    let mut a_star = raw_full.a_full_raw.clone();
    let mut row_sum = raw_full.row_sum_full.clone();
    let (build_a_decode_secs, build_a_cast_secs, build_a_rankk_secs) = if val_idx.is_empty() {
        drop(source);
        (0.0_f64, 0.0_f64, 0.0_f64)
    } else {
        let times = accumulate_rrblup_exact_gram_from_source(
            &mut source,
            n_samples,
            &val_idx,
            row_flip_keep.as_slice(),
            row_mean.as_slice(),
            row_inv_sd.as_slice(),
            packed_row_indices.as_deref(),
            sample_block_use,
            stream_row_block,
            &mut a_star,
            &mut row_sum,
            -1.0_f64,
            -1.0_f64,
            threads,
            blas_threads,
            stage_timing,
        )?;
        drop(source);
        times
    };
    if stage_timing {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT prepare_from_raw n_full={} n_train={} n_val={} m={}",
            raw_full.n_full,
            n_train,
            val_idx.len(),
            eff_m,
        ));
    }
    let subtraction_trace_scale = if val_idx.is_empty() {
        None
    } else {
        Some(raw_full.raw_full_trace)
    };
    match finalize_rrblup_exact_snp_cache_from_gram(
        a_star,
        row_sum,
        n_samples,
        train_idx.clone(),
        row_flip_keep.clone(),
        row_mean.clone(),
        row_inv_sd.clone(),
        packed_row_indices.clone(),
        sample_block_use,
        stream_row_block,
        m_effective,
        blas_threads,
        subtraction_trace_scale,
        stage_timing,
        prepare_t0,
        build_a_decode_secs,
        build_a_cast_secs,
        build_a_rankk_secs,
    ) {
        Ok(cache) => Ok(cache),
        Err(err) if err == RRBLUP_EXACT_SUBTRACTION_FALLBACK_DIRECT_MSG => {
            if stage_timing {
                crate::bed2bit_gpu::emit_native_notice("info", &format!(
                    "rrBLUP-EXACT prepare_from_raw fallback=direct n_train={} m={}",
                    n_train, eff_m,
                ));
            }
            let source = build_source()?;
            build_rrblup_exact_snp_cache_from_source(
                source,
                n_samples,
                train_idx,
                row_flip_keep,
                row_mean,
                row_inv_sd,
                packed_row_indices,
                sample_block_use,
                stream_row_block,
                m_effective,
                threads,
                blas_threads,
            )
        }
        Err(err) => Err(err),
    }
}

#[inline]
fn rrblup_exact_predict_block_rows(
    m: usize,
    sample_block: usize,
    n_out: usize,
    stream_row_block: usize,
) -> usize {
    let m_use = m.max(1);
    let n_out_use = n_out.max(1);
    let max_rows = 1024usize.min(stream_row_block.max(1)).min(m_use);
    let budget_cells = m_use.saturating_mul(sample_block.max(1));
    let budget_rows = budget_cells / n_out_use;
    budget_rows.max(1).min(max_rows)
}

#[allow(clippy::too_many_arguments)]
fn fit_rrblup_exact_snp_from_cache_source(
    cache: &RrblupExactSnpPreparedInner,
    resident_packed_flat: Option<&[u8]>,
    prefix: &str,
    bytes_per_snp: usize,
    n_samples: usize,
    y_vec_f64: Vec<f64>,
    test_idx: Vec<usize>,
    train_pred_pick: Option<Vec<usize>>,
    log10_lambda_low: f64,
    log10_lambda_high: f64,
    reml_tol: f64,
    reml_max_iter: usize,
    threads: usize,
    blas_threads: usize,
) -> Result<
    (
        Vec<f64>,
        Vec<f64>,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        Vec<f32>,
        String,
    ),
    String,
> {
    let stage_timing = env_truthy("JX_GS_EXACT_STAGE_TIMING") || env_truthy("JX_GS_DEBUG_STAGE");
    let fit_t0 = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    if n_samples != cache.n_samples {
        return Err(format!(
            "rrBLUP exact SNP cache sample-count mismatch: got {n_samples}, expected {}",
            cache.n_samples
        ));
    }
    if y_vec_f64.len() != cache.n_train {
        return Err(format!(
            "rrBLUP exact SNP cache phenotype length mismatch: got {}, expected {}",
            y_vec_f64.len(),
            cache.n_train
        ));
    }
    if y_vec_f64.iter().any(|v| !v.is_finite()) {
        return Err("y_train contains non-finite values.".to_string());
    }
    let pool_owned = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let pool_ref = pool_owned.as_ref();
    let code4_lut = packed_byte_lut().code4;
    let y_mean = y_vec_f64.iter().sum::<f64>() / (cache.n_train as f64);
    let y_center_f32: Vec<f32> = y_vec_f64.iter().map(|v| (*v - y_mean) as f32).collect();
    let y_center_ss = y_vec_f64
        .iter()
        .map(|v| {
            let d = *v - y_mean;
            d * d
        })
        .sum::<f64>();
    if stage_timing {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT fit workspace n_train={} m={} rank={} sample_block={} stream_row_block={} n_test={} train_pred={} backend={} alloc[y_center={} coeff={} y_proj={} beta={} pred_out={}] {}",
            cache.n_train,
            cache.m,
            cache.rank,
            cache.sample_block,
            cache.stream_row_block,
            test_idx.len(),
            train_pred_pick
                .as_ref()
                .map(|idx| idx.len())
                .unwrap_or(cache.train_idx.len()),
            if resident_packed_flat.is_some() {
                "resident"
            } else {
                "windowed"
            },
            format_bytes((y_center_f32.len() * std::mem::size_of::<f32>()) as u64),
            format_bytes((cache.rank * std::mem::size_of::<f64>()) as u64),
            format_bytes((cache.rank * std::mem::size_of::<f64>()) as u64),
            format_bytes((cache.m * std::mem::size_of::<f32>()) as u64),
            format_bytes(
                ((cache.train_idx.len() + test_idx.len()) * std::mem::size_of::<f64>()) as u64
            ),
            rrblup_exact_memory_snapshot(),
        ));
    }
    let mut source = build_rrblup_source(
        resident_packed_flat,
        bytes_per_snp,
        prefix,
        n_samples,
        cache.stream_row_block.max(1),
    )?;
    let mut z = vec![0.0_f64; cache.m];
    let row_step = cache.stream_row_block.max(1).min(cache.m.max(1));
    let mut tmp_dot = vec![0.0_f32; row_step];
    let mut block_f32 = vec![0.0_f32; row_step * cache.sample_block.max(1)];
    let mut z_decode_secs = 0.0_f64;
    let mut z_mul_secs = 0.0_f64;
    for cst in (0..cache.n_train).step_by(cache.sample_block.max(1)) {
        let ced = (cst + cache.sample_block).min(cache.n_train);
        let cur_n = ced - cst;
        for rst in (0..cache.m).step_by(row_step) {
            let red = (rst + row_step).min(cache.m);
            let cur_rows = red - rst;
            let blk_slice_f32 = &mut block_f32[..cur_rows * cur_n];
            let t_decode = if stage_timing {
                Some(Instant::now())
            } else {
                None
            };
            decode_standardized_block_f32(
                &mut source,
                n_samples,
                cache.row_flip.as_slice(),
                cache.row_mean.as_slice(),
                cache.row_inv_sd.as_slice(),
                &cache.train_idx[cst..ced],
                is_identity_indices(&cache.train_idx[cst..ced], n_samples),
                cache.packed_row_indices.as_deref(),
                rst,
                blk_slice_f32,
                &code4_lut,
                pool_ref,
            )?;
            if let Some(t0) = t_decode {
                z_decode_secs += t0.elapsed().as_secs_f64();
            }
            let t_mul = if stage_timing {
                Some(Instant::now())
            } else {
                None
            };
            row_major_block_mul_vec_f32(
                blk_slice_f32,
                cur_rows,
                cur_n,
                &y_center_f32[cst..ced],
                &mut tmp_dot[..cur_rows],
                pool_ref,
            );
            if let Some(t0) = t_mul {
                z_mul_secs += t0.elapsed().as_secs_f64();
            }
            for j in 0..cur_rows {
                z[rst + j] += tmp_dot[j] as f64;
            }
        }
        check_ctrlc()?;
    }
    drop(source);
    drop(block_f32);
    drop(tmp_dot);
    drop(y_center_f32);
    if stage_timing {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT fit checkpoint stage=post_build_z {}",
            rrblup_exact_memory_snapshot(),
        ));
    }

    let blas_threads_effective = if blas_threads > 0 {
        blas_threads.max(1)
    } else {
        1usize
    };
    let _blas_guard = OpenBlasThreadGuard::enter(blas_threads_effective);
    let t_project = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    let mut coeff = vec![0.0_f64; cache.rank];
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            cache.rank as CblasInt,
            1 as CblasInt,
            cache.m as CblasInt,
            1.0_f64,
            cache.evecs.as_ptr(),
            cache.rank as CblasInt,
            z.as_ptr(),
            1 as CblasInt,
            0.0_f64,
            coeff.as_mut_ptr(),
            1 as CblasInt,
        );
    }
    drop(z);
    let mut y_proj = vec![0.0_f64; cache.rank];
    for k in 0..cache.rank {
        y_proj[k] = coeff[k] / cache.eigvals[k].sqrt();
    }
    let project_secs = t_project
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);
    let low = log10_lambda_low.min(log10_lambda_high);
    let high = log10_lambda_low.max(log10_lambda_high);
    let t_reml = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    let (best_log10, best_cost) = brent_minimize(
        |x| {
            let lam = 10.0_f64.powf(x);
            rrblup_exact_reml_cost_from_spectrum(
                lam,
                cache.eigvals.as_slice(),
                y_proj.as_slice(),
                y_center_ss,
                cache.n_eff,
            )
        },
        low,
        high,
        reml_tol,
        reml_max_iter,
    );
    let reml_secs = t_reml
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);
    let lambda_opt = 10.0_f64.powf(best_log10).max(1e-12_f64);
    let t_solve = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    let mut quad = 0.0_f64;
    let mut y_proj_ss = 0.0_f64;
    let mut g_center_ss = 0.0_f64;
    let mut w = vec![0.0_f64; cache.rank];
    for k in 0..cache.rank {
        let yk = y_proj[k];
        let denom = cache.eigvals[k] + lambda_opt;
        quad += (yk * yk) / denom;
        y_proj_ss += yk * yk;
        let ck = coeff[k];
        g_center_ss += cache.eigvals[k] * (ck * ck) / (denom * denom);
        w[k] = ck / denom;
    }
    let null_ss = (y_center_ss - y_proj_ss).max(0.0_f64);
    let null_df = cache.n_eff.saturating_sub(cache.rank);
    if null_df > 0 {
        quad += null_ss / lambda_opt;
    }
    let sigma_beta2 = quad / (cache.n_eff as f64);
    let sigma_e2 = lambda_opt * sigma_beta2;

    let mut beta_f64 = vec![0.0_f64; cache.m];
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            cache.m as CblasInt,
            1 as CblasInt,
            cache.rank as CblasInt,
            1.0_f64,
            cache.evecs.as_ptr(),
            cache.rank as CblasInt,
            w.as_ptr(),
            1 as CblasInt,
            0.0_f64,
            beta_f64.as_mut_ptr(),
            1 as CblasInt,
        );
    }
    let solve_secs = t_solve
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);
    let beta_f32: Vec<f32> = beta_f64.iter().map(|&v| v as f32).collect();
    drop(beta_f64);
    let alpha_use = y_mean
        - cache
            .train_row_mean
            .iter()
            .zip(beta_f32.iter())
            .map(|(mu, beta)| (*mu as f64) * (*beta as f64))
            .sum::<f64>();
    let var_g = if cache.n_train > 1 {
        g_center_ss / ((cache.n_train - 1) as f64)
    } else {
        0.0_f64
    };
    if stage_timing {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT fit checkpoint stage=post_solve lambda={:.6e} var_g={:.6e} sigma_e2={:.6e} {}",
            lambda_opt,
            var_g,
            sigma_e2,
            rrblup_exact_memory_snapshot(),
        ));
    }
    let denom = var_g + sigma_e2;
    let pve_trainvar = if denom.is_finite() && denom > 0.0_f64 {
        var_g / denom
    } else {
        f64::NAN
    };

    let t_pred_train = if stage_timing {
        Some(Instant::now())
    } else {
        None
    };
    let pred_train_ret = if let Some(local_idx) = &train_pred_pick {
        if local_idx.is_empty() {
            Vec::new()
        } else {
            let train_pred_abs: Vec<usize> =
                local_idx.iter().map(|&i| cache.train_idx[i]).collect();
            let pred_block_rows = rrblup_exact_predict_block_rows(
                cache.m,
                cache.sample_block,
                train_pred_abs.len(),
                cache.stream_row_block,
            );
            let mut pred_source = build_rrblup_source(
                resident_packed_flat,
                bytes_per_snp,
                prefix,
                n_samples,
                pred_block_rows,
            )?;
            let pred_train_subset = pcg_x_mul_samples(
                &mut pred_source,
                n_samples,
                cache.row_flip.as_slice(),
                cache.row_mean.as_slice(),
                cache.row_inv_sd.as_slice(),
                train_pred_abs.as_slice(),
                is_identity_indices(train_pred_abs.as_slice(), n_samples),
                cache.packed_row_indices.as_deref(),
                pred_block_rows,
                beta_f32.as_slice(),
                &code4_lut,
                pool_ref,
                None,
            )?;
            pred_train_subset
                .into_iter()
                .map(|v| (v as f64) + alpha_use)
                .collect()
        }
    } else {
        let pred_block_rows = rrblup_exact_predict_block_rows(
            cache.m,
            cache.sample_block,
            cache.train_idx.len(),
            cache.stream_row_block,
        );
        let mut pred_source = build_rrblup_source(
            resident_packed_flat,
            bytes_per_snp,
            prefix,
            n_samples,
            pred_block_rows,
        )?;
        let pred_train_full = pcg_x_mul_samples(
            &mut pred_source,
            n_samples,
            cache.row_flip.as_slice(),
            cache.row_mean.as_slice(),
            cache.row_inv_sd.as_slice(),
            cache.train_idx.as_slice(),
            is_identity_indices(cache.train_idx.as_slice(), n_samples),
            cache.packed_row_indices.as_deref(),
            pred_block_rows,
            beta_f32.as_slice(),
            &code4_lut,
            pool_ref,
            None,
        )?;
        pred_train_full
            .into_iter()
            .map(|v| (v as f64) + alpha_use)
            .collect()
    };
    let pred_train_secs = t_pred_train
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);

    let mut pred_test_ret = Vec::new();
    let t_pred_test = if stage_timing && !test_idx.is_empty() {
        Some(Instant::now())
    } else {
        None
    };
    if !test_idx.is_empty() {
        let pred_block_rows = rrblup_exact_predict_block_rows(
            cache.m,
            cache.sample_block,
            test_idx.len(),
            cache.stream_row_block,
        );
        let mut pred_test_source = build_rrblup_source(
            resident_packed_flat,
            bytes_per_snp,
            prefix,
            n_samples,
            pred_block_rows,
        )?;
        let pred_test_f32 = pcg_x_mul_samples(
            &mut pred_test_source,
            n_samples,
            cache.row_flip.as_slice(),
            cache.row_mean.as_slice(),
            cache.row_inv_sd.as_slice(),
            test_idx.as_slice(),
            is_identity_indices(test_idx.as_slice(), n_samples),
            cache.packed_row_indices.as_deref(),
            pred_block_rows,
            beta_f32.as_slice(),
            &code4_lut,
            pool_ref,
            None,
        )?;
        pred_test_ret = pred_test_f32
            .iter()
            .map(|v| (*v as f64) + alpha_use)
            .collect();
    }
    let pred_test_secs = t_pred_test
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);
    if let Some(t0) = fit_t0 {
        let total_secs = t0.elapsed().as_secs_f64().max(1e-12_f64);
        let build_z_secs = z_decode_secs + z_mul_secs;
        let predict_secs = pred_train_secs + pred_test_secs;
        let known_secs = build_z_secs + project_secs + reml_secs + solve_secs + predict_secs;
        let other_secs = (total_secs - known_secs).max(0.0_f64);
        let pct = |x: f64| -> f64 { (x * 100.0) / total_secs };
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-EXACT fit timing n_train={} m={} rank={} build_z={:.3}s ({:.1}%) [decode={:.3}s mul={:.3}s] project={:.3}s ({:.1}%) reml={:.3}s ({:.1}%) solve_beta={:.3}s ({:.1}%) predict={:.3}s ({:.1}%) [train={:.3}s test={:.3}s] other={:.3}s ({:.1}%) total={:.3}s backend={}",
            cache.n_train,
            cache.m,
            cache.rank,
            build_z_secs,
            pct(build_z_secs),
            z_decode_secs,
            z_mul_secs,
            project_secs,
            pct(project_secs),
            reml_secs,
            pct(reml_secs),
            solve_secs,
            pct(solve_secs),
            predict_secs,
            pct(predict_secs),
            pred_train_secs,
            pred_test_secs,
            other_secs,
            pct(other_secs),
            total_secs,
            cache.eig_backend,
        ));
    }

    Ok((
        pred_train_ret,
        pred_test_ret,
        pve_trainvar,
        lambda_opt,
        -best_cost,
        var_g,
        sigma_e2,
        alpha_use,
        beta_f32,
        cache.eig_backend.clone(),
    ))
}

struct ParsedRrblupExactBedMetaInputs {
    n_samples: usize,
    eff_m: usize,
    train_idx: Vec<usize>,
    row_flip_keep: Vec<bool>,
    row_mean: Vec<f32>,
    row_inv_sd: Vec<f32>,
    packed_row_indices: Option<Vec<usize>>,
    m_effective: usize,
    bytes_per_snp: usize,
    sample_block_use: usize,
    stream_row_block_use: usize,
}

#[allow(clippy::too_many_arguments)]
fn parse_rrblup_exact_bed_meta_inputs<'py>(
    source_prefix: &str,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    scale_mode: RrblupScaleMode,
    fn_name: &str,
) -> PyResult<ParsedRrblupExactBedMetaInputs> {
    if str::trim(source_prefix).is_empty() {
        return Err(PyRuntimeError::new_err(format!(
            "{fn_name} requires non-empty source_prefix."
        )));
    }
    if !(std_eps.is_finite() && std_eps > 0.0) {
        return Err(PyRuntimeError::new_err(format!(
            "{fn_name} requires finite std_eps > 0."
        )));
    }
    let n_samples = crate::gfcore::read_fam(source_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err(format!(
            "{fn_name} found zero samples in source_prefix.fam."
        )));
    }
    let train_idx = parse_index_vec_i64(
        train_sample_indices.as_slice()?,
        n_samples,
        "train_sample_indices",
    )?;
    if train_idx.len() <= 1 {
        return Err(PyRuntimeError::new_err(format!(
            "{fn_name} requires at least two training samples."
        )));
    }
    let row_source_idx =
        parse_nonnegative_index_vec_i64(row_source_indices.as_slice()?, "row_source_indices")
            .map_err(PyRuntimeError::new_err)?;
    let eff_m = row_source_idx.len();
    if eff_m == 0 {
        return Err(PyRuntimeError::new_err(format!(
            "{fn_name} received zero active markers."
        )));
    }
    let maf_keep: Vec<f32> = match crate::stats_common::array_standard_slice(&maf) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&maf.as_array()),
    };
    let row_flip_keep: Vec<bool> = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip.as_array()),
    };
    let row_mean_external: Option<Vec<f32>> = if let Some(row_mean_ro) = row_mean {
        Some(
            match crate::stats_common::array_standard_slice(&row_mean_ro) {
                Ok(s) => s.to_vec(),
                Err(_) => crate::stats_common::copy_array_standard_layout(&row_mean_ro.as_array()),
            },
        )
    } else {
        None
    };
    let row_inv_sd_external: Option<Vec<f32>> = if let Some(row_inv_sd_ro) = row_inv_sd {
        Some(
            match crate::stats_common::array_standard_slice(&row_inv_sd_ro) {
                Ok(s) => s.to_vec(),
                Err(_) => {
                    crate::stats_common::copy_array_standard_layout(&row_inv_sd_ro.as_array())
                }
            },
        )
    } else {
        None
    };
    if maf_keep.len() != eff_m {
        return Err(PyRuntimeError::new_err(format!(
            "maf length mismatch: got {}, expected {eff_m}",
            maf_keep.len()
        )));
    }
    if row_flip_keep.len() != eff_m {
        return Err(PyRuntimeError::new_err(format!(
            "row_flip length mismatch: got {}, expected {eff_m}",
            row_flip_keep.len()
        )));
    }
    let packed_row_indices = if is_identity_row_indices(&row_source_idx) {
        None
    } else {
        Some(row_source_idx)
    };
    let std_eps32 = std_eps.max(1e-12) as f32;
    let (row_mean, row_inv_sd, m_effective) = match scale_mode {
        RrblupScaleMode::Standardized => rrblup_subset_or_validate_stats(
            row_mean_external,
            row_inv_sd_external,
            packed_row_indices.as_deref(),
            eff_m,
            eff_m,
            std_eps32,
            maf_keep.as_slice(),
            None,
            scale_mode,
        ),
        RrblupScaleMode::Centered => rrblupc_subset_or_validate_stats(
            row_mean_external,
            row_inv_sd_external,
            packed_row_indices.as_deref(),
            eff_m,
            eff_m,
            std_eps32,
            maf_keep.as_slice(),
        ),
    }
    .map_err(PyRuntimeError::new_err)?;
    if m_effective == 0 {
        return Err(PyRuntimeError::new_err(format!(
            "{fn_name} found zero effective markers after standardization."
        )));
    }
    let bytes_per_snp = n_samples.div_ceil(4);
    let sample_block_use = sample_block.max(1).min(train_idx.len().max(1));
    let stream_row_block_use = stream_row_block.max(1).min(eff_m.max(1));
    Ok(ParsedRrblupExactBedMetaInputs {
        n_samples,
        eff_m,
        train_idx,
        row_flip_keep,
        row_mean,
        row_inv_sd,
        packed_row_indices,
        m_effective,
        bytes_per_snp,
        sample_block_use,
        stream_row_block_use,
    })
}

#[allow(clippy::too_many_arguments)]
fn rrblup_exact_snp_prepare_bed_from_meta_impl<'py>(
    py: Python<'py>,
    source_prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    threads: usize,
    blas_threads: usize,
    scale_mode: RrblupScaleMode,
) -> PyResult<Arc<RrblupExactSnpPreparedInner>> {
    let parsed = parse_rrblup_exact_bed_meta_inputs(
        source_prefix.as_str(),
        train_sample_indices,
        row_source_indices,
        maf,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_block,
        stream_row_block,
        std_eps,
        scale_mode,
        "rrblup_exact_snp_prepare_bed_from_meta",
    )?;
    let _ = parsed.eff_m;
    let cache_inner = py
        .detach(move || {
            let source = build_rrblup_source(
                None,
                parsed.bytes_per_snp,
                source_prefix.as_str(),
                parsed.n_samples,
                parsed.stream_row_block_use,
            )?;
            build_rrblup_exact_snp_cache_from_source(
                source,
                parsed.n_samples,
                parsed.train_idx,
                parsed.row_flip_keep,
                parsed.row_mean,
                parsed.row_inv_sd,
                parsed.packed_row_indices,
                parsed.sample_block_use,
                parsed.stream_row_block_use,
                parsed.m_effective,
                threads,
                blas_threads,
            )
        })
        .map_err(map_err_string_to_py)?;
    Ok(Arc::new(cache_inner))
}

#[allow(clippy::too_many_arguments)]
fn rrblup_exact_snp_prepare_raw_bed_from_meta_impl<'py>(
    py: Python<'py>,
    source_prefix: String,
    full_train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    threads: usize,
    blas_threads: usize,
    scale_mode: RrblupScaleMode,
) -> PyResult<Arc<RrblupExactSnpRawFullInner>> {
    let parsed = parse_rrblup_exact_bed_meta_inputs(
        source_prefix.as_str(),
        full_train_sample_indices,
        row_source_indices,
        maf,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_block,
        stream_row_block,
        std_eps,
        scale_mode,
        "rrblup_exact_snp_prepare_raw_bed_from_meta",
    )?;
    let _ = parsed.eff_m;
    let raw_inner = py
        .detach(move || {
            let source = build_rrblup_source(
                None,
                parsed.bytes_per_snp,
                source_prefix.as_str(),
                parsed.n_samples,
                parsed.stream_row_block_use,
            )?;
            build_rrblup_exact_snp_raw_full_from_source(
                source,
                String::new(),
                parsed.n_samples,
                parsed.train_idx,
                parsed.row_flip_keep,
                parsed.row_mean,
                parsed.row_inv_sd,
                parsed.packed_row_indices,
                parsed.sample_block_use,
                parsed.stream_row_block_use,
                parsed.m_effective,
                scale_mode,
                threads,
                blas_threads,
            )
        })
        .map_err(map_err_string_to_py)?;
    Ok(Arc::new(raw_inner))
}

#[allow(clippy::too_many_arguments)]
fn rrblup_exact_snp_prepare_bed_from_raw_cache_impl<'py>(
    py: Python<'py>,
    raw_cache: &Arc<RrblupExactSnpRawFullInner>,
    source_prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    threads: usize,
    blas_threads: usize,
    scale_mode: RrblupScaleMode,
) -> PyResult<Arc<RrblupExactSnpPreparedInner>> {
    let parsed = parse_rrblup_exact_bed_meta_inputs(
        source_prefix.as_str(),
        train_sample_indices,
        row_source_indices,
        maf,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_block,
        stream_row_block,
        std_eps,
        scale_mode,
        "rrblup_exact_snp_prepare_bed_from_raw_cache",
    )?;
    let _ = parsed.eff_m;
    let raw_arc = Arc::clone(raw_cache);
    let cache_inner = py
        .detach(move || {
            build_rrblup_exact_snp_cache_from_raw_full(
                raw_arc.as_ref(),
                "",
                || {
                    build_rrblup_source(
                        None,
                        parsed.bytes_per_snp,
                        source_prefix.as_str(),
                        parsed.n_samples,
                        parsed.stream_row_block_use,
                    )
                },
                parsed.n_samples,
                parsed.train_idx,
                parsed.row_flip_keep,
                parsed.row_mean,
                parsed.row_inv_sd,
                parsed.packed_row_indices,
                parsed.sample_block_use,
                parsed.stream_row_block_use,
                parsed.m_effective,
                scale_mode,
                threads,
                blas_threads,
            )
        })
        .map_err(map_err_string_to_py)?;
    Ok(Arc::new(cache_inner))
}

#[pyfunction]
#[pyo3(signature = (
    source_prefix,
    train_sample_indices,
    row_source_indices,
    maf,
    row_flip,
    row_mean=None,
    row_inv_sd=None,
    sample_block=2048,
    stream_row_block=2048,
    std_eps=1e-12_f64,
    threads=0,
    blas_threads=0
))]
pub fn rrblup_exact_snp_prepare_bed_from_meta<'py>(
    py: Python<'py>,
    source_prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    threads: usize,
    blas_threads: usize,
) -> PyResult<RrblupExactSnpCache> {
    let inner = rrblup_exact_snp_prepare_bed_from_meta_impl(
        py,
        source_prefix,
        train_sample_indices,
        row_source_indices,
        maf,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_block,
        stream_row_block,
        std_eps,
        threads,
        blas_threads,
        RrblupScaleMode::Standardized,
    )?;
    Ok(RrblupExactSnpCache { inner })
}

#[pyfunction]
#[pyo3(signature = (
    source_prefix,
    train_sample_indices,
    row_source_indices,
    maf,
    row_flip,
    row_mean=None,
    row_inv_sd=None,
    sample_block=2048,
    stream_row_block=2048,
    std_eps=1e-12_f64,
    threads=0,
    blas_threads=0
))]
pub fn rrblupc_exact_snp_prepare_bed_from_meta<'py>(
    py: Python<'py>,
    source_prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    threads: usize,
    blas_threads: usize,
) -> PyResult<RrblupCenteredExactSnpCache> {
    let inner = rrblup_exact_snp_prepare_bed_from_meta_impl(
        py,
        source_prefix,
        train_sample_indices,
        row_source_indices,
        maf,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_block,
        stream_row_block,
        std_eps,
        threads,
        blas_threads,
        RrblupScaleMode::Centered,
    )?;
    Ok(RrblupCenteredExactSnpCache { inner })
}

#[pyfunction]
#[pyo3(signature = (
    source_prefix,
    full_train_sample_indices,
    row_source_indices,
    maf,
    row_flip,
    row_mean=None,
    row_inv_sd=None,
    sample_block=2048,
    stream_row_block=2048,
    std_eps=1e-12_f64,
    threads=0,
    blas_threads=0
))]
#[allow(clippy::too_many_arguments)]
pub fn rrblup_exact_snp_prepare_raw_bed_from_meta<'py>(
    py: Python<'py>,
    source_prefix: String,
    full_train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    threads: usize,
    blas_threads: usize,
) -> PyResult<RrblupExactSnpRawCache> {
    let inner = rrblup_exact_snp_prepare_raw_bed_from_meta_impl(
        py,
        source_prefix,
        full_train_sample_indices,
        row_source_indices,
        maf,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_block,
        stream_row_block,
        std_eps,
        threads,
        blas_threads,
        RrblupScaleMode::Standardized,
    )?;
    Ok(RrblupExactSnpRawCache { inner })
}

#[pyfunction]
#[pyo3(signature = (
    source_prefix,
    full_train_sample_indices,
    row_source_indices,
    maf,
    row_flip,
    row_mean=None,
    row_inv_sd=None,
    sample_block=2048,
    stream_row_block=2048,
    std_eps=1e-12_f64,
    threads=0,
    blas_threads=0
))]
#[allow(clippy::too_many_arguments)]
pub fn rrblupc_exact_snp_prepare_raw_bed_from_meta<'py>(
    py: Python<'py>,
    source_prefix: String,
    full_train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    threads: usize,
    blas_threads: usize,
) -> PyResult<RrblupExactSnpRawCache> {
    let inner = rrblup_exact_snp_prepare_raw_bed_from_meta_impl(
        py,
        source_prefix,
        full_train_sample_indices,
        row_source_indices,
        maf,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_block,
        stream_row_block,
        std_eps,
        threads,
        blas_threads,
        RrblupScaleMode::Centered,
    )?;
    Ok(RrblupExactSnpRawCache { inner })
}

#[pyfunction]
#[pyo3(signature = (
    raw_cache,
    source_prefix,
    train_sample_indices,
    row_source_indices,
    maf,
    row_flip,
    row_mean=None,
    row_inv_sd=None,
    sample_block=2048,
    stream_row_block=2048,
    std_eps=1e-12_f64,
    threads=0,
    blas_threads=0
))]
#[allow(clippy::too_many_arguments)]
pub fn rrblup_exact_snp_prepare_bed_from_raw_cache<'py>(
    py: Python<'py>,
    raw_cache: &RrblupExactSnpRawCache,
    source_prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    threads: usize,
    blas_threads: usize,
) -> PyResult<RrblupExactSnpCache> {
    let inner = rrblup_exact_snp_prepare_bed_from_raw_cache_impl(
        py,
        &raw_cache.inner,
        source_prefix,
        train_sample_indices,
        row_source_indices,
        maf,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_block,
        stream_row_block,
        std_eps,
        threads,
        blas_threads,
        RrblupScaleMode::Standardized,
    )?;
    Ok(RrblupExactSnpCache { inner })
}

#[pyfunction]
#[pyo3(signature = (
    raw_cache,
    source_prefix,
    train_sample_indices,
    row_source_indices,
    maf,
    row_flip,
    row_mean=None,
    row_inv_sd=None,
    sample_block=2048,
    stream_row_block=2048,
    std_eps=1e-12_f64,
    threads=0,
    blas_threads=0
))]
#[allow(clippy::too_many_arguments)]
pub fn rrblupc_exact_snp_prepare_bed_from_raw_cache<'py>(
    py: Python<'py>,
    raw_cache: &RrblupExactSnpRawCache,
    source_prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    sample_block: usize,
    stream_row_block: usize,
    std_eps: f64,
    threads: usize,
    blas_threads: usize,
) -> PyResult<RrblupCenteredExactSnpCache> {
    let inner = rrblup_exact_snp_prepare_bed_from_raw_cache_impl(
        py,
        &raw_cache.inner,
        source_prefix,
        train_sample_indices,
        row_source_indices,
        maf,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_block,
        stream_row_block,
        std_eps,
        threads,
        blas_threads,
        RrblupScaleMode::Centered,
    )?;
    Ok(RrblupCenteredExactSnpCache { inner })
}

#[allow(clippy::too_many_arguments)]
fn rrblup_exact_snp_fit_prepared_bed_impl<'py>(
    py: Python<'py>,
    cache_inner: &Arc<RrblupExactSnpPreparedInner>,
    source_prefix: String,
    y_train: PyReadonlyArray1<'py, f64>,
    test_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    train_pred_local_indices: Option<PyReadonlyArray1<'py, i64>>,
    log10_lambda_low: f64,
    log10_lambda_high: f64,
    reml_tol: f64,
    reml_max_iter: usize,
    threads: usize,
    blas_threads: usize,
    use_fitted_alpha: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    f64,
    f64,
    (f64, f64),
    usize,
    f64,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    String,
)> {
    if str::trim(source_prefix.as_str()).is_empty() {
        return Err(PyRuntimeError::new_err(
            "rrblup_exact_snp_fit_prepared_bed requires non-empty source_prefix.",
        ));
    }
    if !(log10_lambda_low.is_finite() && log10_lambda_high.is_finite()) {
        return Err(PyRuntimeError::new_err(
            "rrblup_exact_snp_fit_prepared_bed requires finite log10(lambda) bounds.",
        ));
    }
    if !(reml_tol.is_finite() && reml_tol > 0.0) {
        return Err(PyRuntimeError::new_err(
            "rrblup_exact_snp_fit_prepared_bed requires finite reml_tol > 0.",
        ));
    }
    if reml_max_iter == 0 {
        return Err(PyRuntimeError::new_err(
            "rrblup_exact_snp_fit_prepared_bed requires reml_max_iter > 0.",
        ));
    }
    let n_samples = crate::gfcore::read_fam(&source_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err(
            "rrblup_exact_snp_fit_prepared_bed found zero samples in source_prefix.fam.",
        ));
    }
    if n_samples != cache_inner.n_samples {
        return Err(PyRuntimeError::new_err(format!(
            "rrblup exact SNP bed cache sample-count mismatch: got {n_samples}, expected {}",
            cache_inner.n_samples
        )));
    }
    let n_train_cache = cache_inner.n_train;
    let y_vec_f64: Vec<f64> = match crate::stats_common::array_standard_slice(&y_train) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&y_train.as_array()),
    };
    let test_idx = if let Some(sidx) = test_sample_indices {
        parse_index_vec_i64(sidx.as_slice()?, n_samples, "test_sample_indices")?
    } else {
        Vec::new()
    };
    let train_pred_pick = if let Some(local_idx) = train_pred_local_indices {
        Some(parse_index_vec_i64(
            local_idx.as_slice()?,
            n_train_cache,
            "train_pred_local_indices",
        )?)
    } else {
        None
    };
    let cache_inner = Arc::clone(cache_inner);
    let row_mean_ret = cache_inner.row_mean.clone();
    let row_inv_sd_ret = cache_inner.row_inv_sd.clone();
    let m_effective = cache_inner.m_effective;
    let bytes_per_snp = n_samples.div_ceil(4);
    let source_prefix_fit = source_prefix.clone();
    let (
        pred_train_ret,
        pred_test_ret,
        pve_trainvar,
        lambda_opt,
        reml_opt,
        var_g,
        sigma_e2,
        alpha_ret,
        beta_ret,
        eig_backend,
    ) = py
        .detach(move || {
            fit_rrblup_exact_snp_from_cache_source(
                cache_inner.as_ref(),
                None,
                source_prefix_fit.as_str(),
                bytes_per_snp,
                n_samples,
                y_vec_f64,
                test_idx,
                train_pred_pick,
                log10_lambda_low,
                log10_lambda_high,
                reml_tol,
                reml_max_iter,
                threads,
                blas_threads,
            )
        })
        .map_err(map_err_string_to_py)?;
    let alpha = if use_fitted_alpha {
        alpha_ret
    } else {
        y_train.as_slice()?.iter().copied().sum::<f64>() / (n_train_cache as f64)
    };
    let train_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((pred_train_ret.len(), 1), pred_train_ret)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    let test_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((pred_test_ret.len(), 1), pred_test_ret)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    let beta_arr = PyArray1::from_owned_array(py, Array1::from_vec(beta_ret)).into_bound();
    let mean_arr = PyArray1::from_owned_array(py, Array1::from_vec(row_mean_ret)).into_bound();
    let inv_arr = PyArray1::from_owned_array(py, Array1::from_vec(row_inv_sd_ret)).into_bound();
    Ok((
        train_arr,
        test_arr,
        pve_trainvar,
        lambda_opt,
        reml_opt,
        (var_g, sigma_e2),
        m_effective,
        alpha,
        beta_arr,
        mean_arr,
        inv_arr,
        eig_backend,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    cache,
    source_prefix,
    y_train,
    test_sample_indices=None,
    train_pred_local_indices=None,
    log10_lambda_low=-6.0_f64,
    log10_lambda_high=6.0_f64,
    reml_tol=1e-4_f64,
    reml_max_iter=50,
    threads=0,
    blas_threads=0
))]
pub fn rrblup_exact_snp_fit_prepared_bed<'py>(
    py: Python<'py>,
    cache: PyRef<'py, RrblupExactSnpCache>,
    source_prefix: String,
    y_train: PyReadonlyArray1<'py, f64>,
    test_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    train_pred_local_indices: Option<PyReadonlyArray1<'py, i64>>,
    log10_lambda_low: f64,
    log10_lambda_high: f64,
    reml_tol: f64,
    reml_max_iter: usize,
    threads: usize,
    blas_threads: usize,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    f64,
    f64,
    (f64, f64),
    usize,
    f64,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    String,
)> {
    rrblup_exact_snp_fit_prepared_bed_impl(
        py,
        &cache.inner,
        source_prefix,
        y_train,
        test_sample_indices,
        train_pred_local_indices,
        log10_lambda_low,
        log10_lambda_high,
        reml_tol,
        reml_max_iter,
        threads,
        blas_threads,
        false,
    )
}

#[pyfunction]
#[pyo3(signature = (
    cache,
    source_prefix,
    y_train,
    test_sample_indices=None,
    train_pred_local_indices=None,
    log10_lambda_low=-6.0_f64,
    log10_lambda_high=6.0_f64,
    reml_tol=1e-4_f64,
    reml_max_iter=50,
    threads=0,
    blas_threads=0
))]
pub fn rrblupc_exact_snp_fit_prepared_bed<'py>(
    py: Python<'py>,
    cache: PyRef<'py, RrblupCenteredExactSnpCache>,
    source_prefix: String,
    y_train: PyReadonlyArray1<'py, f64>,
    test_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    train_pred_local_indices: Option<PyReadonlyArray1<'py, i64>>,
    log10_lambda_low: f64,
    log10_lambda_high: f64,
    reml_tol: f64,
    reml_max_iter: usize,
    threads: usize,
    blas_threads: usize,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    f64,
    f64,
    (f64, f64),
    usize,
    f64,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    String,
)> {
    rrblup_exact_snp_fit_prepared_bed_impl(
        py,
        &cache.inner,
        source_prefix,
        y_train,
        test_sample_indices,
        train_pred_local_indices,
        log10_lambda_low,
        log10_lambda_high,
        reml_tol,
        reml_max_iter,
        threads,
        blas_threads,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn rrblup_pcg_bed_impl<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    test_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    train_pred_local_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_keep: Option<PyReadonlyArray1<'py, bool>>,
    lambda_value: f64,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    compute_trainvar: bool,
    packed: Option<PyReadonlyArray2<'py, u8>>,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    blas_threads: usize,
    scale_mode: RrblupScaleMode,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    bool,
    usize,
    f64,
    usize,
    f64,
    f64,
    Bound<'py, PyArray1<f32>>,
    f64,
)> {
    if max_iter == 0 {
        return Err(PyRuntimeError::new_err("max_iter must be > 0"));
    }
    if !(tol.is_finite() && tol > 0.0) {
        return Err(PyRuntimeError::new_err("tol must be finite and > 0"));
    }
    if !(std_eps.is_finite() && std_eps > 0.0) {
        return Err(PyRuntimeError::new_err("std_eps must be finite and > 0"));
    }
    if !lambda_value.is_finite() || lambda_value < 0.0 {
        return Err(PyRuntimeError::new_err(
            "lambda_value must be finite and >= 0",
        ));
    }

    let stage_timing = env_truthy("JX_GS_PCG_STAGE_TIMING");
    let api_t0 = stage_timing.then(Instant::now);
    let fn_name = match scale_mode {
        RrblupScaleMode::Standardized => "rrblup_pcg_bed",
        RrblupScaleMode::Centered => "rrblupc_pcg_bed",
    };
    if packed.is_some() && row_source_indices.is_some() {
        return Err(PyRuntimeError::new_err(format!(
            "{fn_name}: packed payload and row_source_indices are mutually exclusive."
        )));
    }
    if site_keep.is_some() && row_source_indices.is_some() {
        return Err(PyRuntimeError::new_err(format!(
            "{fn_name}: site_keep and row_source_indices are mutually exclusive."
        )));
    }
    let use_external_packed = packed.is_some();
    let use_external_stats =
        (!use_external_packed) && (maf.is_some() || row_flip.is_some() || packed_n_samples > 0);
    let mut loaded_packed_arr: Option<Bound<'py, PyArray2<u8>>> = None;
    let mut loaded_maf_arr: Option<Bound<'py, PyArray1<f32>>> = None;
    #[allow(unused_assignments)]
    let mut external_packed_ro: Option<PyReadonlyArray2<'py, u8>> = None;
    #[allow(unused_assignments)]
    let mut loaded_packed_ro: Option<PyReadonlyArray2<'py, u8>> = None;
    let mut external_maf_ro: Option<PyReadonlyArray1<'py, f32>> = None;
    let mut external_row_flip_ro: Option<PyReadonlyArray1<'py, bool>> = None;
    let mut external_row_source_indices: Option<Vec<usize>> = None;

    let n_samples: usize;
    let bytes_per_snp: usize;
    let m_total: usize;
    let resident_packed_flat: Option<Cow<[u8]>>;
    let t_load_bed = stage_timing.then(Instant::now);

    if let Some(packed_ro) = packed {
        external_packed_ro = Some(packed_ro);
        external_maf_ro = Some(maf.ok_or_else(|| {
            PyRuntimeError::new_err("rrblup_pcg_bed: packed payload path requires `maf` argument.")
        })?);
        external_row_flip_ro = Some(row_flip.ok_or_else(|| {
            PyRuntimeError::new_err(
                "rrblup_pcg_bed: packed payload path requires `row_flip` argument.",
            )
        })?);
        if packed_n_samples == 0 {
            return Err(PyRuntimeError::new_err(
                "rrblup_pcg_bed: packed payload path requires packed_n_samples > 0.",
            ));
        }
        n_samples = packed_n_samples;
        let external_packed_ro_ref = external_packed_ro
            .as_ref()
            .expect("external packed readonly must exist");
        let packed_view = external_packed_ro_ref.as_array();
        if packed_view.ndim() != 2 {
            return Err(PyRuntimeError::new_err(
                "packed BED payload must be 2D (m, bytes_per_snp).",
            ));
        }
        m_total = packed_view.shape()[0];
        if m_total == 0 {
            return Err(PyRuntimeError::new_err("No SNP rows found in BED input."));
        }
        bytes_per_snp = packed_view.shape()[1];
        let expected_bps = n_samples.div_ceil(4);
        if bytes_per_snp != expected_bps {
            return Err(PyRuntimeError::new_err(format!(
                "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps}"
            )));
        }
        resident_packed_flat = Some(
            match crate::stats_common::array_standard_slice(&external_packed_ro_ref) {
                Ok(s) => Cow::Borrowed(s),
                Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
                    &packed_view,
                )),
            },
        );
    } else if use_external_stats {
        external_maf_ro = Some(maf.ok_or_else(|| {
            PyRuntimeError::new_err("rrblup_pcg_bed: streaming stats path requires `maf` argument.")
        })?);
        external_row_flip_ro = Some(row_flip.ok_or_else(|| {
            PyRuntimeError::new_err(
                "rrblup_pcg_bed: streaming stats path requires `row_flip` argument.",
            )
        })?);
        if packed_n_samples == 0 {
            return Err(PyRuntimeError::new_err(
                "rrblup_pcg_bed: streaming stats path requires packed_n_samples > 0.",
            ));
        }
        if prefix.trim().is_empty() {
            return Err(PyRuntimeError::new_err(
                "rrblup_pcg_bed: streaming stats path requires non-empty prefix.",
            ));
        }
        n_samples = packed_n_samples;
        bytes_per_snp = n_samples.div_ceil(4);
        m_total = external_maf_ro
            .as_ref()
            .expect("external maf must exist")
            .as_array()
            .len();
        if m_total == 0 {
            return Err(PyRuntimeError::new_err(
                "rrblup_pcg_bed: streaming stats path received zero marker stats.",
            ));
        }
        if let Some(row_source_ro) = row_source_indices {
            let row_source_vec =
                parse_nonnegative_index_vec_i64(row_source_ro.as_slice()?, "row_source_indices")
                    .map_err(PyRuntimeError::new_err)?;
            if row_source_vec.len() != m_total {
                return Err(PyRuntimeError::new_err(format!(
                    "row_source_indices length mismatch: got {}, expected {m_total}",
                    row_source_vec.len()
                )));
            }
            if row_source_vec.is_empty() {
                return Err(PyRuntimeError::new_err(
                    "row_source_indices must not be empty for metadata streaming path.",
                ));
            }
            external_row_source_indices = Some(row_source_vec);
        }
        resident_packed_flat = None;
    } else {
        let (packed_arr, _miss_arr, maf_arr, _std_arr, n_samples_loaded) =
            crate::gfreader::load_bed_2bit_packed(py, prefix.clone())?;
        if n_samples_loaded == 0 {
            return Err(PyRuntimeError::new_err("No samples found in BED input."));
        }
        n_samples = n_samples_loaded;
        loaded_packed_arr = Some(packed_arr);
        loaded_maf_arr = Some(maf_arr);
        loaded_packed_ro = Some(
            loaded_packed_arr
                .as_ref()
                .expect("packed array must exist")
                .readonly(),
        );
        let loaded_packed_ro_ref = loaded_packed_ro
            .as_ref()
            .expect("packed readonly view must exist");
        let packed_view = loaded_packed_ro_ref.as_array();
        if packed_view.ndim() != 2 {
            return Err(PyRuntimeError::new_err(
                "packed BED payload must be 2D (m, bytes_per_snp).",
            ));
        }
        m_total = packed_view.shape()[0];
        if m_total == 0 {
            return Err(PyRuntimeError::new_err("No SNP rows found in BED input."));
        }
        bytes_per_snp = packed_view.shape()[1];
        let expected_bps = n_samples.div_ceil(4);
        if bytes_per_snp != expected_bps {
            return Err(PyRuntimeError::new_err(format!(
                "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps}"
            )));
        }
        resident_packed_flat = Some(
            match crate::stats_common::array_standard_slice(&loaded_packed_ro_ref) {
                Ok(s) => Cow::Borrowed(s),
                Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
                    &packed_view,
                )),
            },
        );
    }

    let maf_full: Vec<f32> = if use_external_packed || use_external_stats {
        let maf_ro = external_maf_ro
            .as_ref()
            .expect("external maf must exist for external stats path");
        match crate::stats_common::array_standard_slice(&maf_ro) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&maf_ro.as_array()),
        }
    } else {
        let maf_ro = loaded_maf_arr
            .as_ref()
            .expect("maf array must exist")
            .readonly();
        match crate::stats_common::array_standard_slice(&maf_ro) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&maf_ro.as_array()),
        }
    };
    if maf_full.len() != m_total {
        return Err(PyRuntimeError::new_err(format!(
            "maf length mismatch: got {}, expected {m_total}",
            maf_full.len()
        )));
    }
    let load_bed_secs = t_load_bed.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let t_row_flip = stage_timing.then(Instant::now);

    let row_flip_full: Vec<bool> = if use_external_packed || use_external_stats {
        let row_flip_ro = external_row_flip_ro
            .as_ref()
            .expect("external row_flip must exist for external stats path");
        match crate::stats_common::array_standard_slice(&row_flip_ro) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip_ro.as_array()),
        }
    } else {
        let row_flip_full_arr = bed_packed_row_flip_mask(
            py,
            loaded_packed_arr
                .as_ref()
                .expect("packed array must exist")
                .readonly(),
            n_samples,
        )?;
        match row_flip_full_arr.readonly().as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => row_flip_full_arr
                .readonly()
                .as_array()
                .iter()
                .copied()
                .collect(),
        }
    };
    if row_flip_full.len() != m_total {
        return Err(PyRuntimeError::new_err(format!(
            "row_flip length mismatch: got {}, expected {m_total}",
            row_flip_full.len()
        )));
    }
    let row_flip_secs = t_row_flip.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let t_stats_prep = stage_timing.then(Instant::now);
    let row_mean_external_full: Option<Vec<f32>> = if let Some(row_mean_ro) = row_mean {
        Some(
            match crate::stats_common::array_standard_slice(&row_mean_ro) {
                Ok(s) => s.to_vec(),
                Err(_) => crate::stats_common::copy_array_standard_layout(&row_mean_ro.as_array()),
            },
        )
    } else {
        None
    };
    let row_inv_sd_external_full: Option<Vec<f32>> = if let Some(row_inv_sd_ro) = row_inv_sd {
        Some(
            match crate::stats_common::array_standard_slice(&row_inv_sd_ro) {
                Ok(s) => s.to_vec(),
                Err(_) => {
                    crate::stats_common::copy_array_standard_layout(&row_inv_sd_ro.as_array())
                }
            },
        )
    } else {
        None
    };

    let mut eff_m = m_total;
    let mut maf_keep: Cow<[f32]> = Cow::Borrowed(maf_full.as_slice());
    let mut row_flip_keep: Cow<[bool]> = Cow::Borrowed(row_flip_full.as_slice());
    let mut packed_row_indices: Option<Vec<usize>> = external_row_source_indices;
    if let Some(mask) = site_keep {
        let mask_vec: Vec<bool> = match crate::stats_common::array_standard_slice(&mask) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&mask.as_array()),
        };
        if mask_vec.len() != m_total {
            return Err(PyRuntimeError::new_err(format!(
                "site_keep length mismatch: got {}, expected {m_total}",
                mask_vec.len()
            )));
        }
        let keep_idx: Vec<usize> = mask_vec
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| if k { Some(i) } else { None })
            .collect();
        if keep_idx.is_empty() {
            return Err(PyRuntimeError::new_err(
                "No SNPs remained after applying site_keep mask.",
            ));
        }
        let keep_is_identity = (keep_idx.len() == m_total)
            && keep_idx
                .iter()
                .enumerate()
                .all(|(dst_row, &src_row)| dst_row == src_row);
        if !keep_is_identity {
            eff_m = keep_idx.len();
            let mut maf_subset = vec![0.0_f32; eff_m];
            let mut row_flip_subset = vec![false; eff_m];
            for (dst_row, &src_row) in keep_idx.iter().enumerate() {
                maf_subset[dst_row] = maf_full[src_row].clamp(0.0, 0.5);
                row_flip_subset[dst_row] = row_flip_full[src_row];
            }
            maf_keep = Cow::Owned(maf_subset);
            row_flip_keep = Cow::Owned(row_flip_subset);
            packed_row_indices = Some(keep_idx);
        }
    }

    let train_idx = parse_index_vec_i64(
        train_sample_indices.as_slice()?,
        n_samples,
        "train_sample_indices",
    )?;
    if train_idx.is_empty() {
        return Err(PyRuntimeError::new_err(
            "train_sample_indices must not be empty.",
        ));
    }
    let y_vec_f64: Vec<f64> = match crate::stats_common::array_standard_slice(&y_train) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&y_train.as_array()),
    };
    if y_vec_f64.len() != train_idx.len() {
        return Err(PyRuntimeError::new_err(format!(
            "y_train length mismatch: got {}, expected {}",
            y_vec_f64.len(),
            train_idx.len()
        )));
    }
    if y_vec_f64.iter().any(|v| !v.is_finite()) {
        return Err(PyRuntimeError::new_err(
            "y_train contains non-finite values.",
        ));
    }

    let test_idx = if let Some(sidx) = test_sample_indices {
        parse_index_vec_i64(sidx.as_slice()?, n_samples, "test_sample_indices")?
    } else {
        Vec::new()
    };
    let train_pred_pick: Option<Vec<usize>> = if let Some(local_idx) = train_pred_local_indices {
        Some(parse_index_vec_i64(
            local_idx.as_slice()?,
            train_idx.len(),
            "train_pred_local_indices",
        )?)
    } else {
        None
    };

    let m = eff_m;
    let n_train = train_idx.len();
    let row_step = block_rows.max(1).min(m.max(1));
    let pool_owned = get_cached_pool(threads)?;
    let pool_ref = pool_owned.as_ref();

    let code4_lut = packed_byte_lut().code4;
    let full_train_fast = is_identity_indices(&train_idx, n_samples);
    let full_test_fast = is_identity_indices(&test_idx, n_samples);

    let lambda_use = lambda_value.max(1e-8) as f32;
    let tol_use = tol.max(1e-12);
    let std_eps32 = std_eps.max(1e-12) as f32;
    let notify_step = if progress_every == 0 {
        1usize
    } else {
        progress_every.max(1)
    };
    let stage_log_every = std::env::var("JX_GS_PCG_STAGE_LOG_EVERY")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(100usize);
    let pcg_space_raw = std::env::var("JX_RRBLUP_PCG_SPACE").unwrap_or_else(|_| "dual".to_string());
    let pcg_space = RrblupPcgSpace::parse(&pcg_space_raw).map_err(PyRuntimeError::new_err)?;
    let dual_fused = !matches!(
        std::env::var("JX_RRBLUP_PCG_DUAL_FUSED")
            .unwrap_or_else(|_| "1".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    );

    let (row_mean, row_inv_sd, m_effective) = rrblup_subset_or_validate_stats(
        row_mean_external_full,
        row_inv_sd_external_full,
        packed_row_indices.as_deref(),
        m_total,
        eff_m,
        std_eps32,
        maf_keep.as_ref(),
        pool_ref,
        scale_mode,
    )
    .map_err(PyRuntimeError::new_err)?;

    let (y_mean, y_scale, y_center_f32) = center_and_rms_normalize_y(&y_vec_f64);
    let stats_prep_secs = t_stats_prep
        .map(|t| t.elapsed().as_secs_f64())
        .unwrap_or(0.0);

    let (
        pred_train_ret,
        pred_test_ret,
        pve_trainvar,
        converged,
        iters,
        rel_res,
        pve_lambda_vc,
        k_trace_mean,
        beta_ret,
        alpha_use_ret,
    ) = py
        .detach(
            move || -> Result<(Vec<f64>, Vec<f64>, f64, bool, usize, f64, f64, f64, Vec<f32>, f64), String> {
                let blas_threads_effective = if blas_threads > 0 {
                    blas_threads.max(1)
                } else {
                    1usize
                };
                let _pcg_blas_guard = OpenBlasThreadGuard::enter(blas_threads_effective);
                let stage_accum = Arc::new(Mutex::new(PcgStageTimingAccum::default()));
                if pcg_space == RrblupPcgSpace::Dual {
                    let mut last_notified = 0usize;
                    let pcg_t0 = Instant::now();
                    let resident_packed = resident_packed_flat.as_ref().map(|cow| cow.as_ref());
                    let mut sum_ss_global = 0.0_f64;
                    let mut sum_ss_captured = false;
                    let dual_row_step = if dual_fused {
                        fused_2bit_packed_row_step(row_step, bytes_per_snp, m)
                    } else {
                        row_step
                    };
                    let dual_source = build_rrblup_source(
                        resident_packed,
                        bytes_per_snp,
                        prefix.as_str(),
                        n_samples,
                        dual_row_step,
                    )?;
                    let t_op_init = stage_timing.then(Instant::now);
                    let mut dual_op = if dual_fused {
                        RrblupDualAnyPcgOperator::Fused(RrblupDualFusedPcgOperator::new(
                            dual_source,
                            bytes_per_snp,
                            n_train,
                            m,
                            row_flip_keep.as_ref(),
                            &row_mean,
                            &row_inv_sd,
                            &train_idx,
                            packed_row_indices.as_deref(),
                            dual_row_step,
                            pool_ref,
                            lambda_use,
                            stage_timing,
                            stage_accum.as_ref(),
                            &mut sum_ss_global,
                            &mut sum_ss_captured,
                        )?)
                    } else {
                        RrblupDualAnyPcgOperator::Block(RrblupDualPcgOperator {
                            source: dual_source,
                            n_samples,
                            n_train,
                            m,
                            row_flip: row_flip_keep.as_ref(),
                            row_mean: &row_mean,
                            row_inv_sd: &row_inv_sd,
                            sample_idx: &train_idx,
                            full_sample_fast: full_train_fast,
                            packed_row_indices: packed_row_indices.as_deref(),
                            block_rows: row_step,
                            code4_lut: &code4_lut,
                            pool: pool_ref,
                            lambda_use,
                            stage_timing,
                            stage_accum: stage_accum.as_ref(),
                            block_buf: Vec::new(),
                            tmp_buf: vec![0.0_f32; row_step],
                            q_buf: vec![0.0_f32; n_train],
                            sum_ss_global: &mut sum_ss_global,
                            sum_ss_captured: &mut sum_ss_captured,
                        })
                    };
                    let op_init_secs = t_op_init
                        .map(|t| t.elapsed().as_secs_f64())
                        .unwrap_or(0.0);
                    let (dual_gpu_backend, dual_gpu_resident_planned) = match &dual_op {
                        RrblupDualAnyPcgOperator::Fused(op) => op.gpu_backend_info(),
                        RrblupDualAnyPcgOperator::Block(_) => (None, false),
                    };
                    let t_pcg_solve = stage_timing.then(Instant::now);
                    let mut on_dual_iter = |iters_now: usize, iters_max: usize, rel_res_now: f64| -> Result<(), String> {
                        let cb_t0 = stage_timing.then(Instant::now);
                        if ((iters_now == 0usize) && (last_notified == 0usize))
                            || (iters_now >= last_notified.saturating_add(notify_step))
                            || (iters_now == iters_max)
                        {
                            last_notified = iters_now;
                            if let Some(cb) = progress_callback.as_ref() {
                                Python::attach(|py2| -> PyResult<()> {
                                    py2.check_signals()?;
                                    match cb.call1(py2, (iters_now, iters_max, rel_res_now)) {
                                        Ok(_) => {}
                                        Err(err) => {
                                            if err.is_instance_of::<PyTypeError>(py2) {
                                                cb.call1(py2, (iters_now, iters_max))?;
                                            } else {
                                                return Err(err);
                                            }
                                        }
                                    }
                                    Ok(())
                                })
                                .map_err(|e| e.to_string())?;
                            }
                        }
                        if (iters_now & 7) == 0 {
                            check_ctrlc()?;
                        }
                        if let Some(ts) = cb_t0 {
                            let cb_elapsed = ts.elapsed().as_secs_f64();
                            if let Ok(mut acc) = stage_accum.lock() {
                                acc.callback_secs += cb_elapsed;
                            }
                        }
                        if stage_timing {
                            if (iters_now % stage_log_every) == 0 || iters_now == iters_max {
                                if let Ok(acc) = stage_accum.lock() {
                                    let elapsed = pcg_t0.elapsed().as_secs_f64().max(1e-12_f64);
                                    let decode_s = acc.decode_secs.max(0.0);
                                    let xmul_s = acc.xmul_secs.max(0.0);
                                    let xtmul_s = acc.xtmul_secs.max(0.0);
                                    let cb_s = acc.callback_secs.max(0.0);
                                    let known = decode_s + xmul_s + xtmul_s + cb_s;
                                    let update_s = (elapsed - known).max(0.0_f64);
                                    let pct = |x: f64| -> f64 { (x * 100.0) / elapsed };
                                    let gpu_tag = crate::bed2bit_gpu::format_pcg_gpu_exec_tag(
                                        dual_gpu_backend.as_deref(),
                                        dual_gpu_resident_planned,
                                        acc.gpu_resident_ok_chunks,
                                        acc.gpu_stream_ok_chunks,
                                        acc.gpu_fallback_chunks,
                                    );
                                    crate::bed2bit_gpu::emit_native_notice("info", &format!(
                                        "rrBLUP-PCG(dual) stage timing iter={}/{} decode={:.3}s ({:.1}%) xmul={:.3}s ({:.1}%) xtmul={:.3}s ({:.1}%) update={:.3}s ({:.1}%) callback={:.3}s ({:.1}%) total={:.3}s bed2bit_gpu={}",
                                        iters_now,
                                        iters_max,
                                        decode_s,
                                        pct(decode_s),
                                        xmul_s,
                                        pct(xmul_s),
                                        xtmul_s,
                                        pct(xtmul_s),
                                        update_s,
                                        pct(update_s),
                                        cb_s,
                                        pct(cb_s),
                                        elapsed,
                                        gpu_tag
                                    ));
                                }
                            }
                        }
                        Ok(())
                    };
                    let gpu_step_iters = if progress_callback.is_some() {
                        notify_step.clamp(1, 8)
                    } else {
                        8usize
                    };
                    let mut precond_tag = "identity".to_string();
                    let mut pcg_res = if y_scale == 0.0 {
                        crate::pcg::PcgResult {
                            x: vec![0.0_f32; n_train],
                            converged: true,
                            iters: 0,
                            rel_res: 0.0,
                        }
                    } else {
                        let gpu_direct = match &mut dual_op {
                            RrblupDualAnyPcgOperator::Fused(op) => op.try_gpu_resident_pcg_solve(
                                &y_center_f32,
                                max_iter,
                                tol_use,
                                1e-20_f64,
                                gpu_step_iters,
                                &mut on_dual_iter,
                            ),
                            RrblupDualAnyPcgOperator::Block(_) => None,
                        };
                        match gpu_direct {
                            Some(res) => res?,
                            None => {
                                let t_precond = Instant::now();
                                let nystrom_precond = dual_op.build_nystrom_preconditioner()?;
                                if let Some(mut precond) = nystrom_precond {
                                    precond_tag = format!(
                                        "nystrom(r={},build={:.1}ms)",
                                        precond.eff_rank(),
                                        t_precond.elapsed().as_secs_f64() * 1000.0
                                    );
                                    pcg_solve(
                                        &y_center_f32,
                                        None,
                                        max_iter,
                                        tol_use,
                                        1e-20_f64,
                                        &mut dual_op,
                                        &mut precond,
                                        on_dual_iter,
                                    )?
                                } else {
                                    pcg_solve(
                                        &y_center_f32,
                                        None,
                                        max_iter,
                                        tol_use,
                                        1e-20_f64,
                                        &mut dual_op,
                                        IdentityPreconditioner,
                                        on_dual_iter,
                                    )?
                                }
                            }
                        }
                    };
                    if let RrblupDualAnyPcgOperator::Fused(op) = &mut dual_op {
                        op.verify_pcg_result_fp64(&y_center_f32, tol_use, &mut pcg_res)?;
                    }
                    let converged = pcg_res.converged;
                    let iters_done = pcg_res.iters;
                    let rel_res = pcg_res.rel_res;
                    let alpha_raw: Vec<f32> = pcg_res
                        .x
                        .into_iter()
                        .map(|v| ((v as f64) * y_scale) as f32)
                        .collect();
                    let alpha_mean =
                        (alpha_raw.iter().map(|&v| v as f64).sum::<f64>() / (n_train as f64))
                            as f32;
                    let alpha_c: Vec<f32> = alpha_raw.iter().map(|&v| v - alpha_mean).collect();
                    if stage_timing {
                        if let Ok(acc) = stage_accum.lock() {
                            let elapsed = pcg_t0.elapsed().as_secs_f64().max(1e-12_f64);
                            let decode_s = acc.decode_secs.max(0.0);
                            let xmul_s = acc.xmul_secs.max(0.0);
                            let xtmul_s = acc.xtmul_secs.max(0.0);
                            let cb_s = acc.callback_secs.max(0.0);
                            let known = decode_s + xmul_s + xtmul_s + cb_s;
                            let update_s = (elapsed - known).max(0.0_f64);
                            let pct = |x: f64| -> f64 { (x * 100.0) / elapsed };
                            let gpu_tag = crate::bed2bit_gpu::format_pcg_gpu_exec_tag(
                                dual_gpu_backend.as_deref(),
                                dual_gpu_resident_planned,
                                acc.gpu_resident_ok_chunks,
                                acc.gpu_stream_ok_chunks,
                                acc.gpu_fallback_chunks,
                            );
                            crate::bed2bit_gpu::emit_native_notice("info", &format!(
                                "rrBLUP-PCG(dual) stage timing final iter={}/{} decode={:.3}s ({:.1}%) xmul={:.3}s ({:.1}%) xtmul={:.3}s ({:.1}%) update={:.3}s ({:.1}%) callback={:.3}s ({:.1}%) total={:.3}s precond={} bed2bit_gpu={}",
                                iters_done,
                                max_iter,
                                decode_s,
                                pct(decode_s),
                                xmul_s,
                                pct(xmul_s),
                                xtmul_s,
                                pct(xtmul_s),
                                update_s,
                                pct(update_s),
                                cb_s,
                                pct(cb_s),
                                elapsed,
                                precond_tag,
                                gpu_tag
                            ));
                        }
                    }
                    let pcg_solve_secs = t_pcg_solve
                        .map(|t| t.elapsed().as_secs_f64())
                        .unwrap_or(0.0);
                    let t_recover = stage_timing.then(Instant::now);
                    let gpu_recovered = match &mut dual_op {
                        RrblupDualAnyPcgOperator::Fused(op) => {
                            op.try_gpu_recover_beta_and_test(&test_idx, &alpha_c, y_mean)
                        }
                        RrblupDualAnyPcgOperator::Block(_) => None,
                    };
                    drop(dual_op);
                    let (beta, alpha_use, pred_test_ret, sum_ss_rec) = if let Some((
                        beta_gpu,
                        alpha_gpu,
                        pred_test_gpu,
                    )) = gpu_recovered
                    {
                        (beta_gpu, alpha_gpu, pred_test_gpu, sum_ss_global)
                    } else {
                        let mut recover_source = build_rrblup_source(
                            resident_packed,
                            bytes_per_snp,
                            prefix.as_str(),
                            n_samples,
                            dual_row_step,
                        )?;
                        if dual_fused {
                            rrblup_dual_recover_beta_and_test_fused(
                                &mut recover_source,
                                bytes_per_snp,
                                row_flip_keep.as_ref(),
                                &row_mean,
                                &row_inv_sd,
                                &train_idx,
                                &test_idx,
                                packed_row_indices.as_deref(),
                                dual_row_step,
                                &alpha_c,
                                y_mean,
                                !sum_ss_captured,
                                pool_ref,
                            )?
                        } else {
                            rrblup_dual_recover_beta_and_test(
                                &mut recover_source,
                                n_samples,
                                row_flip_keep.as_ref(),
                                &row_mean,
                                &row_inv_sd,
                                &train_idx,
                                full_train_fast,
                                &test_idx,
                                full_test_fast,
                                packed_row_indices.as_deref(),
                                row_step,
                                &alpha_c,
                                y_mean,
                                !sum_ss_captured,
                                &code4_lut,
                                pool_ref,
                            )?
                        }
                    };
                    let recover_beta_secs = t_recover
                        .map(|t| t.elapsed().as_secs_f64())
                        .unwrap_or(0.0);
                    if !sum_ss_captured {
                        sum_ss_global = sum_ss_rec;
                    }
                    let t_train_pred = stage_timing.then(Instant::now);
                    let (pred_train_ret, pve_trainvar) = rrblup_dual_finalize_train_predictions(
                        resident_packed,
                        bytes_per_snp,
                        prefix.as_str(),
                        n_samples,
                        row_flip_keep.as_ref(),
                        &row_mean,
                        &row_inv_sd,
                        &train_idx,
                        full_train_fast,
                        train_pred_pick.as_deref(),
                        packed_row_indices.as_deref(),
                        row_step,
                        &y_vec_f64,
                        &alpha_c,
                        lambda_use,
                        &beta,
                        alpha_use,
                        converged,
                        compute_trainvar,
                        &code4_lut,
                        pool_ref,
                    )?;
                    let mean_k_trace = if n_train > 0 && m_effective > 0 {
                        sum_ss_global / ((m_effective as f64) * (n_train as f64))
                    } else {
                        f64::NAN
                    };
                    let pve_lambda_vc =
                        if mean_k_trace.is_finite() && mean_k_trace > 0.0 && m_effective > 0 {
                            let lambda_k = (lambda_use as f64) / (m_effective as f64);
                            let denom_vc = mean_k_trace + lambda_k;
                            if denom_vc.is_finite() && denom_vc > 0.0 {
                                mean_k_trace / denom_vc
                            } else {
                                f64::NAN
                            }
                        } else {
                            f64::NAN
                        };
                    let train_pred_secs = t_train_pred
                        .map(|t| t.elapsed().as_secs_f64())
                        .unwrap_or(0.0);
                    if stage_timing {
                        if let Ok(acc) = stage_accum.lock() {
                            let api_total = api_t0
                                .map(|t| t.elapsed().as_secs_f64())
                                .unwrap_or(0.0);
                            crate::bed2bit_gpu::emit_native_notice("info", &format!(
                                "rrBLUP-PCG(dual) api breakdown load_bed={:.3}s row_flip={:.3}s stats_prep={:.3}s op_init={:.3}s (luts={:.3}s gpu_upload={:.3}s) pcg_solve={:.3}s (xmul={:.3}s iter0_ss={:.3}s) recover_beta={:.3}s train_pred={:.3}s api_total={:.3}s",
                                load_bed_secs,
                                row_flip_secs,
                                stats_prep_secs,
                                op_init_secs,
                                acc.gpu_luts_secs,
                                acc.gpu_upload_secs,
                                pcg_solve_secs,
                                acc.xmul_secs,
                                acc.iter0_ss_secs,
                                recover_beta_secs,
                                train_pred_secs,
                                api_total
                            ));
                        }
                    }
                    return Ok((
                        pred_train_ret,
                        pred_test_ret,
                        pve_trainvar,
                        converged,
                        iters_done,
                        rel_res,
                        pve_lambda_vc,
                        mean_k_trace,
                        beta,
                        alpha_use as f64,
                    ));
                }
                let prep_t0 = Instant::now();
                let resident_packed = resident_packed_flat.as_ref().map(|cow| cow.as_ref());
                let mut prep_source = build_rrblup_source(
                    resident_packed,
                    bytes_per_snp,
                    prefix.as_str(),
                    n_samples,
                    row_step,
                )?;
                let (
                    b,
                    diag_inv,
                    train_row_mean,
                    sum_ss_global,
                    prep_decode_secs,
                    prep_rhs_secs,
                    prep_diag_secs,
                ) = rrblup_prepare_rhs_diag(
                    &mut prep_source,
                    n_samples,
                    row_flip_keep.as_ref(),
                    &row_mean,
                    &row_inv_sd,
                    &train_idx,
                    full_train_fast,
                    packed_row_indices.as_deref(),
                    row_step,
                    &y_center_f32,
                    lambda_use,
                    &code4_lut,
                    pool_ref,
                )?;
                if stage_timing {
                    let prep_total = prep_t0.elapsed().as_secs_f64().max(1e-12_f64);
                    let prep_decode_s = prep_decode_secs.max(0.0);
                    let prep_rhs_s = prep_rhs_secs.max(0.0);
                    let prep_diag_s = prep_diag_secs.max(0.0);
                    let prep_known = prep_decode_s + prep_rhs_s + prep_diag_s;
                    let prep_other_s = (prep_total - prep_known).max(0.0_f64);
                    let pct = |x: f64| -> f64 { (x * 100.0) / prep_total };
                    crate::bed2bit_gpu::emit_native_notice("info", &format!(
                        "rrBLUP-PCG pre-pass timing decode={:.3}s ({:.1}%) rhs={:.3}s ({:.1}%) diag={:.3}s ({:.1}%) other={:.3}s ({:.1}%) total={:.3}s",
                        prep_decode_s, pct(prep_decode_s),
                        prep_rhs_s, pct(prep_rhs_s),
                        prep_diag_s, pct(prep_diag_s),
                        prep_other_s, pct(prep_other_s),
                        prep_total
                    ));
                }

                let mut last_notified = 0usize;
                let pcg_t0 = Instant::now();
                let resident_packed = resident_packed_flat.as_ref().map(|cow| cow.as_ref());
                let apply_a = RrblupPcgOperator {
                    source: build_rrblup_source(
                        resident_packed,
                        bytes_per_snp,
                        prefix.as_str(),
                        n_samples,
                        row_step,
                    )?,
                    n_samples,
                    n_train,
                    row_flip: row_flip_keep.as_ref(),
                    row_mean: &row_mean,
                    row_inv_sd: &row_inv_sd,
                    train_row_mean: &train_row_mean,
                    sample_idx: &train_idx,
                    full_sample_fast: full_train_fast,
                    packed_row_indices: packed_row_indices.as_deref(),
                    block_rows: row_step,
                    code4_lut: &code4_lut,
                    pool: pool_ref,
                    lambda_use,
                    stage_timing,
                    stage_accum: stage_accum.as_ref(),
                };
                let pcg_res = pcg_solve(
                    &b,
                    None,
                    max_iter,
                    tol_use,
                    1e-20_f64,
                    apply_a,
                    DiagonalPreconditioner::new(&diag_inv),
                    |iters_now, iters_max, rel_res_now| {
                        let cb_t0 = Instant::now();
                        if ((iters_now == 0usize) && (last_notified == 0usize))
                            || (iters_now >= last_notified.saturating_add(notify_step))
                            || (iters_now == iters_max)
                        {
                            last_notified = iters_now;
                            if let Some(cb) = progress_callback.as_ref() {
                                Python::attach(|py2| -> PyResult<()> {
                                    py2.check_signals()?;
                                    match cb.call1(py2, (iters_now, iters_max, rel_res_now)) {
                                        Ok(_) => {}
                                        Err(err) => {
                                            if err.is_instance_of::<PyTypeError>(py2) {
                                                cb.call1(py2, (iters_now, iters_max))?;
                                            } else {
                                                return Err(err);
                                            }
                                        }
                                    }
                                    Ok(())
                                })
                                .map_err(|e| e.to_string())?;
                            }
                        }
                        if (iters_now & 7) == 0 {
                            check_ctrlc()?;
                        }
                        let cb_elapsed = cb_t0.elapsed().as_secs_f64();
                        if stage_timing {
                            if let Ok(mut acc) = stage_accum.lock() {
                                acc.callback_secs += cb_elapsed;
                            }
                            if (iters_now % stage_log_every) == 0 || iters_now == iters_max {
                                if let Ok(acc) = stage_accum.lock() {
                                    let elapsed = pcg_t0.elapsed().as_secs_f64().max(1e-12_f64);
                                    let decode_s = acc.decode_secs.max(0.0);
                                    let xmul_s = acc.xmul_secs.max(0.0);
                                    let xtmul_s = acc.xtmul_secs.max(0.0);
                                    let cb_s = acc.callback_secs.max(0.0);
                                    let known = decode_s + xmul_s + xtmul_s + cb_s;
                                    let update_s = (elapsed - known).max(0.0_f64);
                                    let pct = |x: f64| -> f64 { (x * 100.0) / elapsed };
                                    crate::bed2bit_gpu::emit_native_notice("info", &format!(
                                        "rrBLUP-PCG stage timing iter={}/{} decode={:.3}s ({:.1}%) xmul={:.3}s ({:.1}%) xtmul={:.3}s ({:.1}%) update={:.3}s ({:.1}%) callback={:.3}s ({:.1}%) total={:.3}s",
                                        iters_now,
                                        iters_max,
                                        decode_s, pct(decode_s),
                                        xmul_s, pct(xmul_s),
                                        xtmul_s, pct(xtmul_s),
                                        update_s, pct(update_s),
                                        cb_s, pct(cb_s),
                                        elapsed
                                    ));
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
                let beta: Vec<f32> = pcg_res
                    .x
                    .into_iter()
                    .map(|v| ((v as f64) * y_scale) as f32)
                    .collect();
                let alpha_use = (y_mean as f32)
                    - train_row_mean
                        .iter()
                        .zip(beta.iter())
                        .map(|(mu, bj)| *mu * *bj)
                        .sum::<f32>();
                let converged = pcg_res.converged;
                let iters_done = pcg_res.iters;
                let rel_res = pcg_res.rel_res;
                if stage_timing {
                    if let Ok(acc) = stage_accum.lock() {
                        let elapsed = pcg_t0.elapsed().as_secs_f64().max(1e-12_f64);
                        let decode_s = acc.decode_secs.max(0.0);
                        let xmul_s = acc.xmul_secs.max(0.0);
                        let xtmul_s = acc.xtmul_secs.max(0.0);
                        let cb_s = acc.callback_secs.max(0.0);
                        let known = decode_s + xmul_s + xtmul_s + cb_s;
                        let update_s = (elapsed - known).max(0.0_f64);
                        let pct = |x: f64| -> f64 { (x * 100.0) / elapsed };
                        crate::bed2bit_gpu::emit_native_notice("info", &format!(
                            "rrBLUP-PCG stage timing final iter={}/{} decode={:.3}s ({:.1}%) xmul={:.3}s ({:.1}%) xtmul={:.3}s ({:.1}%) update={:.3}s ({:.1}%) callback={:.3}s ({:.1}%) total={:.3}s",
                            iters_done,
                            max_iter,
                            decode_s, pct(decode_s),
                            xmul_s, pct(xmul_s),
                            xtmul_s, pct(xtmul_s),
                            update_s, pct(update_s),
                            cb_s, pct(cb_s),
                            elapsed
                        ));
                    }
                }

                let need_train_pred_all = train_pred_pick.is_none();
                let need_train_pred_subset = train_pred_pick
                    .as_ref()
                    .map(|idx| !idx.is_empty())
                    .unwrap_or(false);
                let need_train_pred_any = need_train_pred_all || need_train_pred_subset;
                let need_train_full = compute_trainvar || need_train_pred_all;

                let mut pred_train_ret: Vec<f64> = Vec::new();
                let pve_trainvar = if need_train_full {
                    let resident_packed = resident_packed_flat.as_ref().map(|cow| cow.as_ref());
                    let mut pred_train_source = build_rrblup_source(
                        resident_packed,
                        bytes_per_snp,
                        prefix.as_str(),
                        n_samples,
                        row_step,
                    )?;
                    let mut pred_train_full = pcg_x_mul_samples(
                        &mut pred_train_source,
                        n_samples,
                        row_flip_keep.as_ref(),
                        &row_mean,
                        &row_inv_sd,
                        &train_idx,
                        full_train_fast,
                        packed_row_indices.as_deref(),
                        row_step,
                        &beta,
                        &code4_lut,
                        pool_ref,
                        None,
                    )?;
                    for v in pred_train_full.iter_mut() {
                        *v += alpha_use;
                    }
                    let pred_train_f64: Vec<f64> =
                        pred_train_full.iter().map(|v| *v as f64).collect();
                    pred_train_ret = if let Some(local_idx) = &train_pred_pick {
                        local_idx.iter().map(|&i| pred_train_f64[i]).collect()
                    } else {
                        pred_train_f64.clone()
                    };

                    if compute_trainvar {
                        let resid: Vec<f64> =
                            if let Some(tp) = pool_ref.filter(|_| y_vec_f64.len() >= RRBLUP_PAR_VEC_THRESHOLD)
                            {
                                tp.install(|| {
                                    y_vec_f64
                                        .par_iter()
                                        .zip(pred_train_f64.par_iter())
                                        .map(|(y, p)| *y - *p)
                                        .collect()
                                })
                            } else {
                                y_vec_f64
                                    .iter()
                                    .zip(pred_train_f64.iter())
                                    .map(|(y, p)| *y - *p)
                                    .collect()
                            };
                        let var_g = sample_var_f64(&pred_train_f64, pool_ref);
                        let var_e = sample_var_f64(&resid, pool_ref);
                        let denom = var_g + var_e;
                        if denom.is_finite() && denom > 0.0 {
                            var_g / denom
                        } else {
                            f64::NAN
                        }
                    } else {
                        f64::NAN
                    }
                } else {
                    if need_train_pred_any {
                        if let Some(local_idx) = &train_pred_pick {
                            let train_pred_abs: Vec<usize> =
                                local_idx.iter().map(|&i| train_idx[i]).collect();
                            let train_pred_fast = is_identity_indices(&train_pred_abs, n_samples);
                            let resident_packed =
                                resident_packed_flat.as_ref().map(|cow| cow.as_ref());
                            let mut pred_train_sub_source = build_rrblup_source(
                                resident_packed,
                                bytes_per_snp,
                                prefix.as_str(),
                                n_samples,
                                row_step,
                            )?;
                            let mut pred_train_sub = pcg_x_mul_samples(
                                &mut pred_train_sub_source,
                                n_samples,
                                row_flip_keep.as_ref(),
                                &row_mean,
                                &row_inv_sd,
                                &train_pred_abs,
                                train_pred_fast,
                                packed_row_indices.as_deref(),
                                row_step,
                                &beta,
                                &code4_lut,
                                pool_ref,
                                None,
                            )?;
                            for v in &mut pred_train_sub {
                                *v += alpha_use;
                            }
                            pred_train_ret =
                                pred_train_sub.iter().map(|v| *v as f64).collect();
                        }
                    }
                    f64::NAN
                };
                let mean_k_trace = if n_train > 0 && m_effective > 0 {
                    sum_ss_global / ((m_effective as f64) * (n_train as f64))
                } else {
                    f64::NAN
                };
                let pve_lambda_vc =
                    if mean_k_trace.is_finite() && mean_k_trace > 0.0 && m_effective > 0 {
                        let lambda_k = (lambda_use as f64) / (m_effective as f64);
                        let denom_vc = mean_k_trace + lambda_k;
                        if denom_vc.is_finite() && denom_vc > 0.0 {
                            mean_k_trace / denom_vc
                        } else {
                            f64::NAN
                        }
                    } else {
                        f64::NAN
                    };

                let mut pred_test_ret: Vec<f64> = Vec::new();
                if !test_idx.is_empty() {
                    let resident_packed = resident_packed_flat.as_ref().map(|cow| cow.as_ref());
                    let mut pred_test_source = build_rrblup_source(
                        resident_packed,
                        bytes_per_snp,
                        prefix.as_str(),
                        n_samples,
                        row_step,
                    )?;
                    let test_pred_f32 = pcg_x_mul_samples(
                        &mut pred_test_source,
                        n_samples,
                        row_flip_keep.as_ref(),
                        &row_mean,
                        &row_inv_sd,
                        &test_idx,
                        full_test_fast,
                        packed_row_indices.as_deref(),
                        row_step,
                        &beta,
                        &code4_lut,
                        pool_ref,
                        None,
                    )?;
                    pred_test_ret = test_pred_f32
                        .iter()
                        .map(|v| (*v as f64) + (alpha_use as f64))
                        .collect();
                }

                Ok((
                    pred_train_ret,
                    pred_test_ret,
                    pve_trainvar,
                    converged,
                    iters_done,
                    rel_res,
                    pve_lambda_vc,
                    mean_k_trace,
                    beta,
                    alpha_use as f64,
                ))
            },
        )
        .map_err(map_err_string_to_py)?;

    let train_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((pred_train_ret.len(), 1), pred_train_ret)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    let test_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((pred_test_ret.len(), 1), pred_test_ret)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    let beta_arr = PyArray1::from_owned_array(py, Array1::from_vec(beta_ret)).into_bound();

    Ok((
        train_arr,
        test_arr,
        pve_trainvar,
        converged,
        iters,
        rel_res,
        m_effective,
        pve_lambda_vc,
        k_trace_mean,
        beta_arr,
        alpha_use_ret,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    train_sample_indices,
    y_train,
    test_sample_indices=None,
    train_pred_local_indices=None,
    site_keep=None,
    lambda_value=10000.0_f64,
    tol=1e-4_f64,
    max_iter=300,
    block_rows=4096,
    std_eps=1e-12_f64,
    threads=0,
    progress_callback=None,
    progress_every=0,
    compute_trainvar=false,
    packed=None,
    packed_n_samples=0,
    maf=None,
    row_flip=None,
    row_source_indices=None,
    row_mean=None,
    row_inv_sd=None,
    blas_threads=0
))]
pub fn rrblup_pcg_bed<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    test_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    train_pred_local_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_keep: Option<PyReadonlyArray1<'py, bool>>,
    lambda_value: f64,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    compute_trainvar: bool,
    packed: Option<PyReadonlyArray2<'py, u8>>,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    blas_threads: usize,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    bool,
    usize,
    f64,
    usize,
    f64,
    f64,
    Bound<'py, PyArray1<f32>>,
    f64,
)> {
    rrblup_pcg_bed_impl(
        py,
        prefix,
        train_sample_indices,
        y_train,
        test_sample_indices,
        train_pred_local_indices,
        site_keep,
        lambda_value,
        tol,
        max_iter,
        block_rows,
        std_eps,
        threads,
        progress_callback,
        progress_every,
        compute_trainvar,
        packed,
        packed_n_samples,
        maf,
        row_flip,
        row_source_indices,
        row_mean,
        row_inv_sd,
        blas_threads,
        RrblupScaleMode::Standardized,
    )
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    train_sample_indices,
    y_train,
    test_sample_indices=None,
    train_pred_local_indices=None,
    site_keep=None,
    lambda_value=10000.0_f64,
    tol=1e-4_f64,
    max_iter=300,
    block_rows=4096,
    std_eps=1e-12_f64,
    threads=0,
    progress_callback=None,
    progress_every=0,
    compute_trainvar=false,
    packed=None,
    packed_n_samples=0,
    maf=None,
    row_flip=None,
    row_source_indices=None,
    blas_threads=0
))]
pub fn rrblupc_pcg_bed<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    test_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    train_pred_local_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_keep: Option<PyReadonlyArray1<'py, bool>>,
    lambda_value: f64,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    compute_trainvar: bool,
    packed: Option<PyReadonlyArray2<'py, u8>>,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    blas_threads: usize,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    bool,
    usize,
    f64,
    usize,
    f64,
    f64,
    Bound<'py, PyArray1<f32>>,
    f64,
)> {
    rrblup_pcg_bed_impl(
        py,
        prefix,
        train_sample_indices,
        y_train,
        test_sample_indices,
        train_pred_local_indices,
        site_keep,
        lambda_value,
        tol,
        max_iter,
        block_rows,
        std_eps,
        threads,
        progress_callback,
        progress_every,
        compute_trainvar,
        packed,
        packed_n_samples,
        maf,
        row_flip,
        row_source_indices,
        None,
        None,
        blas_threads,
        RrblupScaleMode::Centered,
    )
}

struct BatchPcgTask {
    train_idx: Vec<usize>,
    y_vec_f64: Vec<f64>,
    y_mean: f64,
    y_scale: f64,
    y_center_f32: Vec<f32>,
    test_idx: Vec<usize>,
    train_pred_pick: Option<Vec<usize>>,
    lambda_use: f32,
    compute_trainvar: bool,
    return_beta: bool,
}

/// Largest width safe at every chunk offset, including after GPU width reduction.
/// A global mean reuse factor can undercharge a chunk containing distinct folds.
fn nystrom_chunk_width(tasks: &[BatchPcgTask], cap_bases: usize) -> usize {
    let mut width = tasks.len().min(32);
    if cap_bases >= width {
        return width;
    }
    let mut last = std::collections::HashMap::<&[usize], usize>::new();
    for (i, task) in tasks.iter().enumerate() {
        last.insert(task.train_idx.as_slice(), i);
        if last.len() > cap_bases {
            let earliest = *last.values().min().unwrap();
            width = width.min(i - earliest);
            last.retain(|_, pos| *pos > earliest);
        }
    }
    width
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PcgVerifyFp64Mode {
    Off,
    Auto,
    Always,
}

impl PcgVerifyFp64Mode {
    fn from_env() -> Self {
        let raw = std::env::var("JX_PCG_VERIFY_FP64")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| std::env::var("JX_ASCEND_PCG_VERIFY_FP64").ok());
        match raw.as_deref().map(|s| s.trim().to_ascii_lowercase()) {
            Some(s) if matches!(s.as_str(), "0" | "false" | "off" | "no") => Self::Off,
            Some(s) if matches!(s.as_str(), "1" | "true" | "on" | "yes" | "always") => {
                Self::Always
            }
            _ => Self::Auto,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Always => "always",
        }
    }
}

fn resolve_fp64_verify_status(
    mode: PcgVerifyFp64Mode,
    executed_any: bool,
    failed_any: bool,
) -> &'static str {
    if failed_any {
        "failed"
    } else if executed_any {
        "verified"
    } else {
        match mode {
            PcgVerifyFp64Mode::Off => "skipped_off",
            PcgVerifyFp64Mode::Auto => "skipped_auto",
            PcgVerifyFp64Mode::Always => "not_applicable",
        }
    }
}

fn format_batch_stop_reason(reasons: &[String], converged: &[bool]) -> String {
    let n_fail = converged.iter().filter(|&&c| !c).count();
    if n_fail == 0 {
        return "converged".to_string();
    }
    let mut unique: Vec<&str> = Vec::new();
    for (r, &c) in reasons.iter().zip(converged.iter()) {
        if !c {
            let tag = if r.is_empty() || r == "converged" {
                "max_iter_reached"
            } else {
                r.as_str()
            };
            if !unique.contains(&tag) {
                unique.push(tag);
            }
        }
    }
    if unique.is_empty() {
        unique.push("max_iter_reached");
    }
    format!("{} ({} failed)", unique.join(", "), n_fail)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_ztz_chunk_f64_inner(
    packed_slice: &[u8],
    rel_map: Option<&[usize]>,
    st: usize,
    cur_rows: usize,
    bytes_per_snp: usize,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    q_full_f64: &[f64],
    k: usize,
    y_full_f64: &mut [f64],
) {
    let n_bytes_active = n_samples.div_ceil(4).min(bytes_per_snp);
    // Precompute per-row f64 LUTs once for both stages (cur_rows * 32 B).
    let mut row_luts: Vec<[f64; 4]> = Vec::with_capacity(cur_rows);
    let mut row_active: Vec<bool> = Vec::with_capacity(cur_rows);
    for local_r in 0..cur_rows {
        let r = st + local_r;
        let inv_sd = row_inv_sd[r] as f64;
        if inv_sd == 0.0 || !inv_sd.is_finite() {
            row_luts.push([0.0_f64; 4]);
            row_active.push(false);
            continue;
        }
        let mean_g = row_mean[r] as f64;
        let v0 = -mean_g * inv_sd;
        let v1 = (1.0_f64 - mean_g) * inv_sd;
        let v2 = (2.0_f64 - mean_g) * inv_sd;
        if row_flip[r] {
            row_luts.push([v2, 0.0, v1, v0]);
        } else {
            row_luts.push([v0, 0.0, v1, v2]);
        }
        row_active.push(true);
    }
    // Stage 1: T = Z * Q in f64 (parallel over SNP rows; small cur_rows * k buffer).
    let mut t_chunk = vec![0.0_f64; cur_rows * k];
    t_chunk
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(local_r, t_row)| {
            if !row_active[local_r] {
                return;
            }
            let lut = row_luts[local_r];
            let src_row = rel_map.map(|m| m[local_r]).unwrap_or(local_r);
            let row_bytes = &packed_slice
                [src_row * bytes_per_snp..src_row * bytes_per_snp + n_bytes_active];
            for (bi, &byte) in row_bytes.iter().enumerate() {
                let base = bi * 4;
                let lanes = (n_samples - base).min(4);
                for lane in 0..lanes {
                    let code = ((byte >> (lane * 2)) & 0x3) as usize;
                    let z = lut[code];
                    if z != 0.0 {
                        let q_row = &q_full_f64[(base + lane) * k..(base + lane + 1) * k];
                        for c in 0..k {
                            t_row[c] += z * q_row[c];
                        }
                    }
                }
            }
        });
    // Stage 2: Y += Z^T * T in f64 over disjoint sample tiles (zero full-sample partials, zero serial reduce).
    const TILE_BYTES: usize = 1024;
    let tile_samples = TILE_BYTES * 4;
    y_full_f64
        .par_chunks_mut(tile_samples * k)
        .enumerate()
        .for_each(|(tile_idx, y_tile)| {
            let s_start = tile_idx * tile_samples;
            let tile_n = y_tile.len() / k;
            let b_lo = tile_idx * TILE_BYTES;
            let b_hi = (b_lo + tile_n.div_ceil(4)).min(n_bytes_active);
            for local_r in 0..cur_rows {
                if !row_active[local_r] {
                    continue;
                }
                let lut = row_luts[local_r];
                let t_row = &t_chunk[local_r * k..(local_r + 1) * k];
                let src_row = rel_map.map(|m| m[local_r]).unwrap_or(local_r);
                let row_off = src_row * bytes_per_snp;
                let row_slice = &packed_slice[row_off + b_lo..row_off + b_hi];
                for (bi_rel, &byte) in row_slice.iter().enumerate() {
                    let s_local_base = bi_rel * 4;
                    let lanes = (tile_n - s_local_base).min(4);
                    for lane in 0..lanes {
                        let code = ((byte >> (lane * 2)) & 0x3) as usize;
                        let z = lut[code];
                        if z != 0.0 {
                            let y_row = &mut y_tile
                                [(s_local_base + lane) * k..(s_local_base + lane + 1) * k];
                            for c in 0..k {
                                y_row[c] += z * t_row[c];
                            }
                        }
                    }
                }
            }
            let _ = s_start;
        });
}

#[allow(clippy::too_many_arguments)]
fn accumulate_ztz_chunk_f64(
    packed_slice: &[u8],
    rel_map: Option<&[usize]>,
    st: usize,
    cur_rows: usize,
    bytes_per_snp: usize,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    q_full_f64: &[f64],
    k: usize,
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    y_full_f64: &mut [f64],
) {
    if cur_rows == 0 || k == 0 || n_samples == 0 {
        return;
    }
    if let Some(pool) = pool_ref {
        pool.install(|| {
            accumulate_ztz_chunk_f64_inner(
                packed_slice,
                rel_map,
                st,
                cur_rows,
                bytes_per_snp,
                n_samples,
                row_flip,
                row_mean,
                row_inv_sd,
                q_full_f64,
                k,
                y_full_f64,
            );
        });
    } else {
        accumulate_ztz_chunk_f64_inner(
            packed_slice,
            rel_map,
            st,
            cur_rows,
            bytes_per_snp,
            n_samples,
            row_flip,
            row_mean,
            row_inv_sd,
            q_full_f64,
            k,
            y_full_f64,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_batch_true_residual_f64(
    matrix: &mut WindowedBedMatrix,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    dual_row_step: usize,
    chunk_tasks: &[BatchPcgTask],
    x_list: &[Vec<f32>],
    denom_b_list: &[f64],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
) -> Result<Vec<f64>, String> {
    let k = chunk_tasks.len();
    let mut q_full_f64 = vec![0.0_f64; n_samples * k];
    for (c, task) in chunk_tasks.iter().enumerate() {
        let x = &x_list[c];
        let n_c = task.train_idx.len();
        if n_c == 0 {
            continue;
        }
        let mean_x = x.iter().map(|&v| v as f64).sum::<f64>() / (n_c as f64);
        for (i, &sid) in task.train_idx.iter().enumerate() {
            if sid < n_samples {
                q_full_f64[sid * k + c] += (x[i] as f64) - mean_x;
            }
        }
    }
    let mut y_full_f64 = vec![0.0_f64; n_samples * k];
    let mut rel_buf = Vec::<usize>::new();
    let mut st = 0usize;
    while st < m {
        let ed = fused_2bit_bounded_chunk_end(st, m, dual_row_step, bytes_per_snp, packed_row_indices);
        let cur_rows = ed - st;
        let (packed_slice, rel_map): (&[u8], Option<&[usize]>) =
            if let Some(indices) = packed_row_indices {
                rel_buf.clear();
                let slice = matrix.prepare_source_rows(&indices[st..ed], &mut rel_buf)?;
                (slice, Some(rel_buf.as_slice()))
            } else {
                (matrix.read_source_range(st, ed)?, None)
            };
        accumulate_ztz_chunk_f64(
            packed_slice,
            rel_map,
            st,
            cur_rows,
            bytes_per_snp,
            n_samples,
            row_flip,
            row_mean,
            row_inv_sd,
            &q_full_f64,
            k,
            pool_ref,
            &mut y_full_f64,
        );
        st = ed;
    }
    let mut rel_res_out = vec![0.0_f64; k];
    for (c, task) in chunk_tasks.iter().enumerate() {
        let n_c = task.train_idx.len();
        if n_c == 0 {
            rel_res_out[c] = 0.0;
            continue;
        }
        let mut sum_u = 0.0_f64;
        for &sid in &task.train_idx {
            sum_u += y_full_f64[sid * k + c];
        }
        let mean_u = sum_u / (n_c as f64);
        let lam = task.lambda_use as f64;
        let mut rr = 0.0_f64;
        for (i, &sid) in task.train_idx.iter().enumerate() {
            let ax = (y_full_f64[sid * k + c] - mean_u) + lam * (x_list[c][i] as f64);
            let diff = (task.y_center_f32[i] as f64) - ax;
            rr += diff * diff;
        }
        rel_res_out[c] = if rr.is_finite() && rr >= 0.0 {
            (rr.sqrt() / denom_b_list[c]).max(0.0_f64)
        } else {
            f64::NAN
        };
    }
    Ok(rel_res_out)
}

#[allow(clippy::too_many_arguments)]
fn compute_single_true_residual_f64(
    source: &mut RrblupPcgSource<'_>,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    block_rows: usize,
    sample_idx: &[usize],
    x: &[f32],
    b: &[f32],
    lambda_use: f32,
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
) -> Result<f64, String> {
    let n_c = sample_idx.len();
    if n_c == 0 {
        return Ok(0.0);
    }
    let bnorm = vec_dot_f32_f64(b, b).sqrt();
    let denom_b = bnorm.max(1e-12_f64);
    let mean_x = x.iter().map(|&v| v as f64).sum::<f64>() / (n_c as f64);
    let mut q_full_f64 = vec![0.0_f64; n_samples];
    for (i, &sid) in sample_idx.iter().enumerate() {
        if sid < n_samples {
            q_full_f64[sid] += (x[i] as f64) - mean_x;
        }
    }
    let mut y_full_f64 = vec![0.0_f64; n_samples];
    match source {
        RrblupPcgSource::Resident { packed_flat, .. } => {
            accumulate_ztz_chunk_f64(
                packed_flat,
                packed_row_indices,
                0,
                m,
                bytes_per_snp,
                n_samples,
                row_flip,
                row_mean,
                row_inv_sd,
                &q_full_f64,
                1,
                pool_ref,
                &mut y_full_f64,
            );
        }
        RrblupPcgSource::Windowed { matrix, .. } => {
            let step = block_rows.max(64);
            let mut rel_buf = Vec::<usize>::new();
            let mut st = 0usize;
            while st < m {
                let ed = (st + step).min(m);
                let cur_rows = ed - st;
                let (packed_slice, rel_map): (&[u8], Option<&[usize]>) =
                    if let Some(indices) = packed_row_indices {
                        rel_buf.clear();
                        let slice = matrix.prepare_source_rows(&indices[st..ed], &mut rel_buf)?;
                        (slice, Some(rel_buf.as_slice()))
                    } else {
                        (matrix.read_source_range(st, ed)?, None)
                    };
                accumulate_ztz_chunk_f64(
                    packed_slice,
                    rel_map,
                    st,
                    cur_rows,
                    bytes_per_snp,
                    n_samples,
                    row_flip,
                    row_mean,
                    row_inv_sd,
                    &q_full_f64,
                    1,
                    pool_ref,
                    &mut y_full_f64,
                );
                st = ed;
            }
        }
    }
    let mut sum_u = 0.0_f64;
    for &sid in sample_idx {
        sum_u += y_full_f64[sid];
    }
    let mean_u = sum_u / (n_c as f64);
    let lam = lambda_use as f64;
    let mut rr = 0.0_f64;
    for (i, &sid) in sample_idx.iter().enumerate() {
        let ax = (y_full_f64[sid] - mean_u) + lam * (x[i] as f64);
        let diff = (b[i] as f64) - ax;
        rr += diff * diff;
    }
    Ok(if rr.is_finite() && rr >= 0.0 {
        (rr.sqrt() / denom_b).max(0.0_f64)
    } else {
        f64::NAN
    })
}

struct BatchPcgSolveOut {
    pred_train: Vec<f64>,
    pred_test: Vec<f64>,
    pve_trainvar: f64,
    converged: bool,
    iters: usize,
    rel_res: f64,
    pve_lambda_vc: f64,
    k_trace_mean: f64,
    beta: Vec<f32>,
    alpha_use: f64,
}

#[inline]
fn vec_dot_f32_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn solve_single_batch_task_fallback(
    prefix: &str,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    m_effective: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    row_step: usize,
    tol_use: f64,
    max_iter: usize,
    code4_lut: &[[u8; 4]; 256],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    stage_timing: bool,
    task: &BatchPcgTask,
) -> Result<BatchPcgSolveOut, String> {
    solve_single_batch_task_fallback_with_meta(
        prefix,
        n_samples,
        bytes_per_snp,
        m,
        m_effective,
        row_flip,
        row_mean,
        row_inv_sd,
        packed_row_indices,
        row_step,
        tol_use,
        max_iter,
        code4_lut,
        pool_ref,
        stage_timing,
        task,
    )
    .map(|(out, _)| out)
}

#[allow(clippy::too_many_arguments)]
fn solve_single_batch_task_fallback_with_meta(
    prefix: &str,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    m_effective: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    row_step: usize,
    tol_use: f64,
    max_iter: usize,
    code4_lut: &[[u8; 4]; 256],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    stage_timing: bool,
    task: &BatchPcgTask,
) -> Result<(BatchPcgSolveOut, usize), String> {
    let n_train = task.train_idx.len();
    let dual_row_step = fused_2bit_packed_row_step(row_step, bytes_per_snp, m);
    let dual_source = build_rrblup_source(None, bytes_per_snp, prefix, n_samples, dual_row_step)?;
    let stage_accum = Arc::new(Mutex::new(PcgStageTimingAccum::default()));
    let mut sum_ss_global = 0.0_f64;
    let mut sum_ss_captured = false;
    let mut op = RrblupDualFusedPcgOperator::new(
        dual_source,
        bytes_per_snp,
        n_train,
        m,
        row_flip,
        row_mean,
        row_inv_sd,
        &task.train_idx,
        packed_row_indices,
        dual_row_step,
        pool_ref,
        task.lambda_use,
        stage_timing,
        stage_accum.as_ref(),
        &mut sum_ss_global,
        &mut sum_ss_captured,
    )?;
    let mut precond_eff_rank = 0usize;
    let pcg_res = if task.y_scale == 0.0 {
        crate::pcg::PcgResult {
            x: vec![0.0_f32; n_train],
            converged: true,
            iters: 0,
            rel_res: 0.0,
        }
    } else {
        let nystrom_precond = op.build_nystrom_preconditioner()?;
        if let Some(mut precond) = nystrom_precond {
            precond_eff_rank = precond.eff_rank();
            pcg_solve(
                &task.y_center_f32,
                None,
                max_iter,
                tol_use,
                1e-20_f64,
                &mut op,
                &mut precond,
                |iters_now, _iters_max, _rel_res_now| {
                    if (iters_now & 7) == 0 {
                        check_ctrlc()?;
                    }
                    Ok(())
                },
            )?
        } else {
            pcg_solve(
                &task.y_center_f32,
                None,
                max_iter,
                tol_use,
                1e-20_f64,
                &mut op,
                IdentityPreconditioner,
                |iters_now, _iters_max, _rel_res_now| {
                    if (iters_now & 7) == 0 {
                        check_ctrlc()?;
                    }
                    Ok(())
                },
            )?
        }
    };
    let alpha_raw: Vec<f32> = pcg_res
        .x
        .into_iter()
        .map(|v| ((v as f64) * task.y_scale) as f32)
        .collect();
    let alpha_mean = if n_train > 0 {
        (alpha_raw.iter().map(|&v| v as f64).sum::<f64>() / (n_train as f64)) as f32
    } else {
        0.0_f32
    };
    let alpha_c: Vec<f32> = alpha_raw.iter().map(|&v| v - alpha_mean).collect();
    let gpu_recovered = op.try_gpu_recover_beta_and_test(&task.test_idx, &alpha_c, task.y_mean);
    drop(op);
    let (beta, alpha_use, pred_test, sum_ss_rec) = if let Some((b, a, pt)) = gpu_recovered {
        (b, a, pt, sum_ss_global)
    } else {
        let mut rec_src =
            build_rrblup_source(None, bytes_per_snp, prefix, n_samples, dual_row_step)?;
        rrblup_dual_recover_beta_and_test_fused(
            &mut rec_src,
            bytes_per_snp,
            row_flip,
            row_mean,
            row_inv_sd,
            &task.train_idx,
            &task.test_idx,
            packed_row_indices,
            dual_row_step,
            &alpha_c,
            task.y_mean,
            !sum_ss_captured,
            pool_ref,
        )?
    };
    if !sum_ss_captured {
        sum_ss_global = sum_ss_rec;
    }
    let full_train_fast = is_identity_indices(&task.train_idx, n_samples);
    let (pred_train, pve_trainvar) = rrblup_dual_finalize_train_predictions(
        None,
        bytes_per_snp,
        prefix,
        n_samples,
        row_flip,
        row_mean,
        row_inv_sd,
        &task.train_idx,
        full_train_fast,
        task.train_pred_pick.as_deref(),
        packed_row_indices,
        row_step,
        &task.y_vec_f64,
        &alpha_c,
        task.lambda_use,
        &beta,
        alpha_use,
        pcg_res.converged,
        task.compute_trainvar,
        code4_lut,
        pool_ref,
    )?;
    let mean_k_trace = if n_train > 0 && m_effective > 0 {
        sum_ss_global / ((m_effective as f64) * (n_train as f64))
    } else {
        f64::NAN
    };
    let pve_lambda_vc = if mean_k_trace.is_finite() && mean_k_trace > 0.0 && m_effective > 0 {
        let lambda_k = (task.lambda_use as f64) / (m_effective as f64);
        let denom_vc = mean_k_trace + lambda_k;
        if denom_vc.is_finite() && denom_vc > 0.0 {
            mean_k_trace / denom_vc
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };
    Ok((
        BatchPcgSolveOut {
            pred_train,
            pred_test,
            pve_trainvar,
            converged: pcg_res.converged,
            iters: pcg_res.iters,
            rel_res: pcg_res.rel_res,
            pve_lambda_vc,
            k_trace_mean: mean_k_trace,
            beta: if task.return_beta { beta } else { Vec::new() },
            alpha_use: alpha_use as f64,
        },
        precond_eff_rank,
    ))
}

/// Solves a batch of independent Dual rrBLUP-PCG systems sharing the same 2-bit genotype matrix
/// and marker standardization stats in a single batched GPU sweep per PCG iteration (with
/// active-column shrinking as individual folds/traits converge) and a single batched GPU
/// recovery pass for marker effects and test predictions.
#[allow(clippy::too_many_arguments)]
fn accumulate_batch_tail_ss_chunk(
    chunk_bytes: &[u8],
    bytes_per_snp: usize,
    row_start: usize,
    cur_rows: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    train_mults: &[Vec<u32>],
    ss_plans: &[Option<crate::bed2bit_gpu::Bit2SubsetCountPlan>],
    n_train_f64s: &[f64],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    tail_ss_list: &mut [f64],
) {
    let k = train_mults.len();
    if cur_rows == 0 || k == 0 {
        return;
    }
    let compute_ss = || -> Vec<f64> {
        (0..cur_rows)
            .into_par_iter()
            .fold(
                || vec![0.0_f64; k],
                |mut acc, local_r| {
                    let global_r = row_start + local_r;
                    let inv_sd = row_inv_sd[global_r];
                    if inv_sd == 0.0_f32 {
                        return acc;
                    }
                    let row = &chunk_bytes[local_r * bytes_per_snp..(local_r + 1) * bytes_per_snp];
                    let v_lut = row_2bit_value_lut(row_flip[global_r], row_mean[global_r], inv_sd);
                    for c in 0..k {
                        if n_train_f64s[c] <= 0.0 {
                            continue;
                        }
                        let cnt = if let Some(ref plan) = ss_plans[c] {
                            let (c0, c2, c3) = plan.count_c023(row);
                            [c0, 0, c2, c3]
                        } else {
                            row_2bit_train_counts(row, &train_mults[c])
                        };
                        acc[c] += row_2bit_centered_ss(&cnt, &v_lut, n_train_f64s[c]).1;
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0_f64; k],
                |mut a, b| {
                    for c in 0..k {
                        a[c] += b[c];
                    }
                    a
                },
            )
    };
    let chunk_ss = if let Some(tp) = pool_ref {
        tp.install(compute_ss)
    } else {
        compute_ss()
    };
    for c in 0..k {
        tail_ss_list[c] += chunk_ss[c];
    }
}

/// Solves a batch of independent Dual rrBLUP-PCG systems on CPU in a single multi-RHS 2-bit
/// fused sweep per PCG iteration (with active-column shrinking as individual folds/traits
/// converge), capturing iter-0 `sum_ss` during the first sweep and recovering marker effects
/// and test predictions for all columns in a single batched pass.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn rrblup_dual_fused_pcg_cpu_batch_solve(
    prefix: &str,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    m_effective: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    row_step: usize,
    tol_use: f64,
    max_iter: usize,
    code4_lut: &[[u8; 4]; 256],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    stage_timing: bool,
    progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    tasks: &[BatchPcgTask],
) -> Result<Vec<BatchPcgSolveOut>, String> {
    rrblup_dual_fused_pcg_cpu_batch_solve_with_meta(
        prefix,
        n_samples,
        bytes_per_snp,
        m,
        m_effective,
        row_flip,
        row_mean,
        row_inv_sd,
        packed_row_indices,
        row_step,
        tol_use,
        max_iter,
        code4_lut,
        pool_ref,
        stage_timing,
        progress_callback,
        progress_every,
        tasks,
    )
    .map(|(outs, _)| outs)
}

#[allow(clippy::too_many_arguments)]
fn rrblup_dual_fused_pcg_cpu_batch_solve_with_meta(
    prefix: &str,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    m_effective: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    row_step: usize,
    tol_use: f64,
    max_iter: usize,
    code4_lut: &[[u8; 4]; 256],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    stage_timing: bool,
    progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    tasks: &[BatchPcgTask],
) -> Result<(Vec<BatchPcgSolveOut>, RrblupBatchExecMeta), String> {
    if tasks.is_empty() {
        return Ok((Vec::new(), RrblupBatchExecMeta::empty()));
    }
    let t_api = stage_timing.then(Instant::now);
    let padded_n = bytes_per_snp.saturating_mul(4);
    let dual_row_step = fused_2bit_packed_row_step(row_step, bytes_per_snp, m);
    let window_mb = rrblup_stream_window_mb(n_samples, dual_row_step);
    let mut matrix = WindowedBedMatrix::open_pread(prefix, window_mb)?;
    let n_threads = pool_ref
        .map_or_else(rayon::current_num_threads, |tp| tp.current_num_threads())
        .max(1);

    let max_task_n_train = tasks.iter().map(|t| t.train_idx.len()).max().unwrap_or(0);
    let est_nystrom_rank = resolve_rrblup_dual_nystrom_rank(max_task_n_train, m, None).unwrap_or(0);
    let nystrom_per_task_bytes = (est_nystrom_rank as u64)
        .saturating_mul(max_task_n_train as u64)
        .saturating_mul(4);
    let mut use_batch_nystrom = est_nystrom_rank > 0;

    // Unified host memory ledger: sample-tiled CPU kernel accumulates directly into
    // `u_full_f64` with exactly `n_workers <= n_threads` fixed worker buffers
    // (dynamic `AtomicUsize` tile claiming, zero Rayon fold/reduce buffer blowup)
    // plus L2-resident tile buffers (<= 128 KiB each).
    let single_io_bytes = (dual_row_step as u64).saturating_mul(bytes_per_snp as u64);
    let packed_io_reserve = 2u64.saturating_mul(single_io_bytes);
    let base_col_bytes = (padded_n as u64).saturating_mul(12).max(1);
    let worker_copies = (n_threads as u64).max(1);
    let per_col_kernel_scratch_bytes = if bytes_per_snp < 2048 {
        (padded_n as u64)
            .saturating_mul(4)
            .saturating_add((dual_row_step as u64).saturating_mul(4))
    } else {
        (dual_row_step as u64)
            .saturating_mul(8)
            .saturating_mul(worker_copies)
            .saturating_add((dual_row_step as u64).saturating_mul(4))
    };
    let per_col_total_bytes = base_col_bytes
        .saturating_add(per_col_kernel_scratch_bytes)
        .max(1);
    let tile_scratch_reserve = (n_threads as u64).saturating_mul(512 * 1024);
    let max_k_hard = tasks.len().min(32).max(1);
    let host_budget_avail = rrblup_effective_host_budget_bytes();
    let use_double_buffer = m > dual_row_step
        && match host_budget_avail {
            Some(0) => false,
            Some(avail) => avail >= packed_io_reserve.saturating_mul(2),
            None => true,
        };
    let io_reserve_eff = if use_double_buffer {
        packed_io_reserve
    } else {
        single_io_bytes
    };
    let u_cap_k = match host_budget_avail {
        Some(avail) => {
            // Q, U, Phase-1/small-N fold-reduce buffers, L2 tile scratch, and five CG vectors.
            let minimum = io_reserve_eff
                .saturating_add(per_col_total_bytes)
                .saturating_add(tile_scratch_reserve)
                .saturating_add((max_task_n_train as u64).saturating_mul(20));
            if avail < minimum {
                return Err(format!(
                    "rrBLUP CPU batch PCG requires at least {minimum} bytes for one RHS, {avail} available"
                ));
            }
            let u_budget = avail
                .saturating_sub(io_reserve_eff)
                .saturating_sub(tile_scratch_reserve)
                / 4;
            ((u_budget / per_col_total_bytes) as usize).clamp(1, max_k_hard)
        }
        None => max_k_hard,
    };
    let cpu_max_k_env = std::env::var("JX_RRBLUP_CPU_BATCH_MAX_K")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(8)
        .clamp(1, 32);
    let planned_k = u_cap_k.min(cpu_max_k_env).clamp(1, max_k_hard);
    let host_nystrom_cap_k = if use_batch_nystrom && nystrom_per_task_bytes > 0 {
        let pcg_vec_reserve = (planned_k as u64)
            .saturating_mul(max_task_n_train as u64)
            .saturating_mul(32)
            .saturating_add(per_col_total_bytes.saturating_mul(planned_k as u64))
            .saturating_add(tile_scratch_reserve);
        let max_host_precond_bytes: u64 = match host_budget_avail {
            Some(0) => 0,
            Some(avail) => avail
                .saturating_sub(io_reserve_eff.saturating_add(pcg_vec_reserve))
                .saturating_mul(2)
                / 5,
            None => 2 * 1024 * 1024 * 1024,
        }
        .min(4 * 1024 * 1024 * 1024);
        let cap_bases = (max_host_precond_bytes / nystrom_per_task_bytes) as usize;
        if cap_bases == 0 {
            use_batch_nystrom = false;
            tasks.len().max(1)
        } else {
            nystrom_chunk_width(tasks, cap_bases)
        }
    } else {
        tasks.len().max(1)
    };
    let nystrom_wave_k = host_nystrom_cap_k.clamp(1, tasks.len().max(1));

    let mut all_results = Vec::with_capacity(tasks.len());
    let mut q_full = vec![0.0_f32; padded_n.saturating_mul(planned_k)];
    let mut u_full_f64 = vec![0.0_f64; padded_n.saturating_mul(planned_k)];
    let mut iter0_ss_secs = 0.0_f64;
    let mut precond_secs = 0.0_f64;
    let mut precond_active_count = 0usize;
    let mut precond_eff_rank_max = 0usize;
    let mut max_iters_done = 0usize;
    let mut pcg_solve_secs = 0.0_f64;
    let mut recover_secs = 0.0_f64;
    let mut stream_rel_buf = Vec::<usize>::new();
    let mut stream_compact_buf = Vec::<u8>::new();

    for wave_tasks in tasks.chunks(nystrom_wave_k) {
        let wave_needs_precond = use_batch_nystrom
            && max_iter > 0
            && wave_tasks.iter().any(|t| {
                !t.train_idx.is_empty()
                    && vec_dot_f32_f64(&t.y_center_f32, &t.y_center_f32) > 0.0
            });
        let mut wave_preconds: Vec<Option<NystromPreconditioner>> = if wave_needs_precond {
            let t_precond = Instant::now();
            let built = build_rrblup_dual_nystrom_preconditioners_batch(
                &mut matrix,
                n_samples,
                bytes_per_snp,
                m,
                row_flip,
                row_mean,
                row_inv_sd,
                packed_row_indices,
                wave_tasks,
                pool_ref,
                None,
            )?;
            precond_secs += t_precond.elapsed().as_secs_f64();
            for p in built.iter().flatten() {
                precond_active_count += 1;
                precond_eff_rank_max = precond_eff_rank_max.max(p.eff_rank());
            }
            built
        } else {
            vec![None; wave_tasks.len()]
        };
        let mut wave_offset = 0usize;

        for chunk_tasks in wave_tasks.chunks(planned_k) {
        let k = chunk_tasks.len();
        let mut precond_list: Vec<Option<NystromPreconditioner>> =
            wave_preconds[wave_offset..wave_offset + k]
                .iter_mut()
                .map(|p| p.take())
                .collect();
        wave_offset += k;
        let mut train_mults: Vec<Vec<u32>> = Vec::with_capacity(k);
        let mut ss_plans: Vec<Option<crate::bed2bit_gpu::Bit2SubsetCountPlan>> =
            Vec::with_capacity(k);
        let mut n_train_f64s: Vec<f64> = Vec::with_capacity(k);
        for task in chunk_tasks {
            train_mults.push(build_train_sample_multiplicity(&task.train_idx, padded_n));
            ss_plans.push(crate::bed2bit_gpu::Bit2SubsetCountPlan::new(
                bytes_per_snp,
                &task.train_idx,
            ));
            n_train_f64s.push(task.train_idx.len() as f64);
        }
        let mut sum_ss_list = vec![0.0_f64; k];
        let mut ss_captured = false;

        let t_cg = stage_timing.then(Instant::now);
        let mut x_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut r_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut z_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut p_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut ap_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut denom_b_list: Vec<f64> = Vec::with_capacity(k);
        let mut rz_old_list: Vec<f64> = Vec::with_capacity(k);
        let mut rel_res_list: Vec<f64> = vec![0.0_f64; k];
        let mut iters_list: Vec<usize> = vec![0usize; k];
        let mut converged_list: Vec<bool> = vec![false; k];
        let mut active: Vec<usize> = Vec::with_capacity(k);

        for (c, task) in chunk_tasks.iter().enumerate() {
            let n_c = task.train_idx.len();
            let b = &task.y_center_f32;
            let bnorm = vec_dot_f32_f64(b, b).sqrt();
            if !bnorm.is_finite() {
                return Err("PCG invalid RHS norm.".to_string());
            }
            let denom_b = bnorm.max(1e-12_f64);
            let rr0 = vec_dot_f32_f64(b, b);
            let rel_res = (rr0.sqrt() / denom_b).max(0.0_f64);
            x_list.push(vec![0.0_f32; n_c]);
            r_list.push(b.clone());
            z_list.push(vec![0.0_f32; n_c]);
            p_list.push(b.clone());
            ap_list.push(vec![0.0_f32; n_c]);
            denom_b_list.push(denom_b);
            rz_old_list.push(rr0);
            rel_res_list[c] = rel_res;
            if n_c == 0 || max_iter == 0 {
                converged_list[c] = n_c == 0;
            } else if rel_res.is_finite() && rel_res <= tol_use {
                converged_list[c] = true;
            } else {
                active.push(c);
            }
        }

        let notify_step = progress_every.max(1);
        let mut last_notified = 0usize;
        let mut notify_batch_progress =
            |iters_now: usize, rel_res_now: f64, force: bool| -> Result<(), String> {
                if let Some(cb) = progress_callback {
                    if force
                        || (iters_now == 0 && last_notified == 0)
                        || iters_now >= last_notified.saturating_add(notify_step)
                        || iters_now == max_iter
                    {
                        last_notified = iters_now;
                        Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            match cb.call1(py2, (iters_now, max_iter, rel_res_now)) {
                                Ok(_) => {}
                                Err(err) => {
                                    if err.is_instance_of::<PyTypeError>(py2) {
                                        cb.call1(py2, (iters_now, max_iter))?;
                                    } else {
                                        return Err(err);
                                    }
                                }
                            }
                            Ok(())
                        })
                        .map_err(|e| e.to_string())?;
                    }
                }
                Ok(())
            };

        if !active.is_empty() && use_batch_nystrom {
            for &c in &active {
                if let Some(ref mut precond) = precond_list[c] {
                    let b = &r_list[c];
                    precond.apply(b, &mut z_list[c])?;
                    rz_old_list[c] = vec_dot_f32_f64(b, &z_list[c]);
                    p_list[c].copy_from_slice(&z_list[c]);
                }
            }
        }
        let init_max_res = rel_res_list.iter().copied().fold(0.0_f64, f64::max);
        notify_batch_progress(0usize, init_max_res, false)?;

        for it in 0..max_iter {
            if active.is_empty() {
                break;
            }
            let k_act = active.len();
            let active_len = padded_n.saturating_mul(k_act);
            let q_slice = &mut q_full[..active_len];
            q_slice.fill(0.0_f32);
            for (col, &c) in active.iter().enumerate() {
                let p = &p_list[c];
                let n_c = p.len();
                let mean_p = (p.iter().map(|&v| v as f64).sum::<f64>() / (n_c as f64)) as f32;
                for (i, &sid) in chunk_tasks[c].train_idx.iter().enumerate() {
                    q_slice[sid * k_act + col] += p[i] - mean_p;
                }
            }
            let u_slice = &mut u_full_f64[..active_len];
            u_slice.fill(0.0_f64);
            let capture_ss_now = !ss_captured;

            if use_double_buffer {
                let mut next_row = 0usize;
                let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
                let producer_err_bg = Arc::clone(&producer_err);
                let init_cap = dual_row_step.saturating_mul(bytes_per_snp);
                run_double_buffer(
                    2usize,
                    || PackedChunkBuffer {
                        row_start: 0,
                        row_end: 0,
                        io_secs: 0.0,
                        packed: Vec::with_capacity(init_cap),
                        rel_indices: Vec::with_capacity(dual_row_step),
                        has_rel_indices: false,
                    },
                    |buf| {
                        if next_row >= m {
                            return false;
                        }
                        let st = next_row;
                        let ed = fused_2bit_bounded_chunk_end(
                            st,
                            m,
                            dual_row_step,
                            bytes_per_snp,
                            packed_row_indices,
                        );
                        buf.row_start = st;
                        buf.row_end = ed;
                        let res = if let Some(indices) = packed_row_indices {
                            buf.rel_indices.clear();
                            buf.has_rel_indices = true;
                            matrix.prepare_source_rows(&indices[st..ed], &mut buf.rel_indices)
                        } else {
                            buf.has_rel_indices = false;
                            matrix.read_source_range(st, ed)
                        };
                        match res {
                            Ok(slice) => {
                                let cur_rows = ed - st;
                                let need_bytes = cur_rows.saturating_mul(bytes_per_snp);
                                buf.packed.clear();
                                if buf.has_rel_indices {
                                    let is_contig = buf.rel_indices.len() == cur_rows
                                        && buf
                                            .rel_indices
                                            .iter()
                                            .enumerate()
                                            .all(|(i, &r)| i == r);
                                    if is_contig && slice.len() >= need_bytes {
                                        buf.packed.extend_from_slice(&slice[..need_bytes]);
                                    } else {
                                        buf.packed.reserve(need_bytes);
                                        for &rel_r in &buf.rel_indices {
                                            let off = rel_r * bytes_per_snp;
                                            buf.packed.extend_from_slice(
                                                &slice[off..off + bytes_per_snp],
                                            );
                                        }
                                    }
                                    buf.has_rel_indices = false;
                                } else {
                                    buf.packed.extend_from_slice(&slice[..need_bytes]);
                                }
                            }
                            Err(err) => {
                                if let Ok(mut slot) = producer_err_bg.lock() {
                                    *slot = Some(err);
                                }
                                buf.row_end = buf.row_start;
                                next_row = m;
                                return false;
                            }
                        }
                        next_row = ed;
                        next_row < m
                    },
                    |buf| {
                        if let Ok(slot) = producer_err.lock() {
                            if let Some(err) = slot.as_ref() {
                                return Err(err.clone());
                            }
                        }
                        let cur_rows = buf.row_end.saturating_sub(buf.row_start);
                        if cur_rows == 0 {
                            return Ok(());
                        }
                        cpu_2bit_ztz_chunk_multi_rhs(
                            buf.packed.as_slice(),
                            bytes_per_snp,
                            buf.row_start,
                            cur_rows,
                            None,
                            row_flip,
                            row_mean,
                            row_inv_sd,
                            q_slice,
                            k_act,
                            &mut *u_slice,
                            None,
                            pool_ref,
                        );
                        if capture_ss_now {
                            let t_ss = stage_timing.then(Instant::now);
                            accumulate_batch_tail_ss_chunk(
                                buf.packed.as_slice(),
                                bytes_per_snp,
                                buf.row_start,
                                cur_rows,
                                row_flip,
                                row_mean,
                                row_inv_sd,
                                &train_mults,
                                &ss_plans,
                                &n_train_f64s,
                                pool_ref,
                                &mut sum_ss_list,
                            );
                            if let Some(ts) = t_ss {
                                iter0_ss_secs += ts.elapsed().as_secs_f64();
                            }
                        }
                        Ok(())
                    },
                )?;
                if let Ok(slot) = producer_err.lock() {
                    if let Some(err) = slot.as_ref() {
                        return Err(err.clone());
                    }
                };
            } else {
                let mut st = 0usize;
                while st < m {
                    let ed = fused_2bit_bounded_chunk_end(
                        st,
                        m,
                        dual_row_step,
                        bytes_per_snp,
                        packed_row_indices,
                    );
                    let cur_rows = ed - st;
                    let (packed_slice, rel_map): (&[u8], Option<&[usize]>) =
                        if let Some(indices) = packed_row_indices {
                            stream_rel_buf.clear();
                            let slice =
                                matrix.prepare_source_rows(&indices[st..ed], &mut stream_rel_buf)?;
                            (slice, Some(stream_rel_buf.as_slice()))
                        } else {
                            (matrix.read_source_range(st, ed)?, None)
                        };
                    cpu_2bit_ztz_chunk_multi_rhs(
                        packed_slice,
                        bytes_per_snp,
                        st,
                        cur_rows,
                        rel_map,
                        row_flip,
                        row_mean,
                        row_inv_sd,
                        q_slice,
                        k_act,
                        u_slice,
                        None,
                        pool_ref,
                    );
                    if capture_ss_now {
                        let t_ss = stage_timing.then(Instant::now);
                        if let Some(packed_compact) = compact_packed_chunk_for_gpu(
                            packed_slice,
                            bytes_per_snp,
                            cur_rows,
                            rel_map,
                            0,
                            &mut stream_compact_buf,
                        ) {
                            accumulate_batch_tail_ss_chunk(
                                packed_compact,
                                bytes_per_snp,
                                st,
                                cur_rows,
                                row_flip,
                                row_mean,
                                row_inv_sd,
                                &train_mults,
                                &ss_plans,
                                &n_train_f64s,
                                pool_ref,
                                &mut sum_ss_list,
                            );
                        }
                        if let Some(ts) = t_ss {
                            iter0_ss_secs += ts.elapsed().as_secs_f64();
                        }
                    }
                    st = ed;
                }
            }
            if capture_ss_now {
                ss_captured = true;
            }

            // `u_slice` already contains the exact f64-accumulated result across all chunks.

            let mut next_active = Vec::with_capacity(k_act);
            for (col, &c) in active.iter().enumerate() {
                let task = &chunk_tasks[c];
                let n_c = task.train_idx.len();
                let n_f64 = n_c as f64;
                let ap = &mut ap_list[c];
                let mut sum_u = 0.0_f64;
                for (i, &sid) in task.train_idx.iter().enumerate() {
                    let v = u_slice[sid * k_act + col] as f32;
                    ap[i] = v;
                    sum_u += v as f64;
                }
                let mean_u = (sum_u / n_f64) as f32;
                let p = &p_list[c];
                let lam = task.lambda_use;
                for i in 0..n_c {
                    ap[i] = (ap[i] - mean_u) + lam * p[i];
                }
                let denom = vec_dot_f32_f64(p, ap);
                if !denom.is_finite() {
                    return Err(format!(
                        "rrBLUP CPU batch PCG encountered non-finite curvature denom={} at iter {} (task {})",
                        denom,
                        it + 1,
                        c
                    ));
                }
                if denom <= 0.0 {
                    let rr_curr = vec_dot_f32_f64(&r_list[c], &r_list[c]);
                    if precond_list[c].take().is_some() && rr_curr.is_finite() && rr_curr > 0.0 {
                        p_list[c].copy_from_slice(&r_list[c]);
                        rz_old_list[c] = rr_curr;
                        next_active.push(c);
                        continue;
                    }
                    return Err(format!(
                        "rrBLUP CPU batch PCG non-positive curvature {denom} at iter {} (task {c})",
                        it + 1
                    ));
                }
                let alpha_f64 = rz_old_list[c] / denom;
                if !(alpha_f64 as f32).is_finite() || (alpha_f64 as f32) <= 0.0 {
                    return Err(format!(
                        "rrBLUP CPU batch PCG invalid f32 step alpha={} at iter {} (task {})",
                        alpha_f64,
                        it + 1,
                        c
                    ));
                }
                let alpha = alpha_f64 as f32;
                let x = &mut x_list[c];
                let r = &mut r_list[c];
                for i in 0..n_c {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
                let rr_new = vec_dot_f32_f64(r, r);
                if !rr_new.is_finite() {
                    return Err(format!(
                        "rrBLUP CPU batch PCG encountered non-finite residual norm rr={} at iter {} (task {})",
                        rr_new,
                        it + 1,
                        c
                    ));
                }
                let rel_res = (rr_new.sqrt() / denom_b_list[c]).max(0.0_f64);
                rel_res_list[c] = rel_res;
                iters_list[c] = it + 1;
                if it + 1 > max_iters_done {
                    max_iters_done = it + 1;
                }
                if rel_res.is_finite() && rel_res <= tol_use {
                    converged_list[c] = true;
                    continue;
                }
                let (rz_new, use_z) = if let Some(ref mut precond) = precond_list[c] {
                    let z = &mut z_list[c];
                    precond.apply(r, z)?;
                    (vec_dot_f32_f64(r, z), true)
                } else {
                    (rr_new, false)
                };
                if !rz_new.is_finite() || rz_new <= 0.0 {
                    if use_z && rr_new > 0.0 {
                        precond_list[c] = None;
                        p_list[c].copy_from_slice(r);
                        rz_old_list[c] = rr_new;
                        next_active.push(c);
                        continue;
                    }
                    return Err(format!(
                        "rrBLUP CPU batch PCG invalid rz_new={rz_new} at iter {} (task {c})",
                        it + 1
                    ));
                }
                let beta = (rz_new / rz_old_list[c]) as f32;
                let beta = if beta.is_finite() { beta } else { 0.0 };
                let p_mut = &mut p_list[c];
                if use_z {
                    let z = &z_list[c];
                    for i in 0..n_c {
                        p_mut[i] = z[i] + beta * p_mut[i];
                    }
                } else {
                    for i in 0..n_c {
                        p_mut[i] = r[i] + beta * p_mut[i];
                    }
                }
                rz_old_list[c] = rz_new;
                next_active.push(c);
            }
            active = next_active;
            let iters_now = it + 1;
            let cur_max_res = if active.is_empty() {
                rel_res_list.iter().copied().fold(0.0_f64, f64::max)
            } else {
                active
                    .iter()
                    .map(|&c| rel_res_list[c])
                    .fold(0.0_f64, f64::max)
            };
            notify_batch_progress(iters_now, cur_max_res, active.is_empty())?;
            if (it & 7) == 0 {
                check_ctrlc()?;
            }
        }
        if let Some(ts) = t_cg {
            pcg_solve_secs += ts.elapsed().as_secs_f64();
        }

        // If all tasks converged before iter 0, compute `sum_ss_list` in a single pass.
        if !ss_captured {
            let t_ss = stage_timing.then(Instant::now);
            let mut st = 0usize;
            while st < m {
                let ed = fused_2bit_bounded_chunk_end(
                    st,
                    m,
                    dual_row_step,
                    bytes_per_snp,
                    packed_row_indices,
                );
                let cur_rows = ed - st;
                let (packed_slice, rel_map): (&[u8], Option<&[usize]>) =
                    if let Some(indices) = packed_row_indices {
                        stream_rel_buf.clear();
                        let slice =
                            matrix.prepare_source_rows(&indices[st..ed], &mut stream_rel_buf)?;
                        (slice, Some(stream_rel_buf.as_slice()))
                    } else {
                        (matrix.read_source_range(st, ed)?, None)
                    };
                if let Some(packed_compact) = compact_packed_chunk_for_gpu(
                    packed_slice,
                    bytes_per_snp,
                    cur_rows,
                    rel_map,
                    0,
                    &mut stream_compact_buf,
                ) {
                    accumulate_batch_tail_ss_chunk(
                        packed_compact,
                        bytes_per_snp,
                        st,
                        cur_rows,
                        row_flip,
                        row_mean,
                        row_inv_sd,
                        &train_mults,
                        &ss_plans,
                        &n_train_f64s,
                        pool_ref,
                        &mut sum_ss_list,
                    );
                }
                st = ed;
            }
            if let Some(ts) = t_ss {
                iter0_ss_secs += ts.elapsed().as_secs_f64();
            }
        }

        // Batched CPU recovery of beta[0..k) and test predictions in 1 single matrix pass.
        let t_rec = stage_timing.then(Instant::now);
        let mut alpha_c_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let full_len = padded_n.saturating_mul(k);
        let alpha_full = &mut q_full[..full_len];
        alpha_full.fill(0.0_f32);
        for (c, task) in chunk_tasks.iter().enumerate() {
            let x = &x_list[c];
            let n_c = x.len();
            let y_sc = task.y_scale;
            let x_mean = if n_c > 0 {
                x.iter().map(|&v| (v as f64) * y_sc).sum::<f64>() / (n_c as f64)
            } else {
                0.0_f64
            };
            let alpha_c: Vec<f32> = x
                .iter()
                .map(|&v| ((v as f64) * y_sc - x_mean) as f32)
                .collect();
            for (i, &sid) in task.train_idx.iter().enumerate() {
                alpha_full[sid * k + c] += alpha_c[i];
            }
            alpha_c_list.push(alpha_c);
        }

        let mut betas_list: Vec<Vec<f32>> = (0..k)
            .map(|c| {
                if chunk_tasks[c].return_beta || !converged_list[c] {
                    vec![0.0_f32; m]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let keep_beta_cols: Vec<usize> = (0..k).filter(|&c| !betas_list[c].is_empty()).collect();
        let u_all = &mut u_full_f64[..full_len];
        u_all.fill(0.0_f64);
        let mut beta_slab = if keep_beta_cols.is_empty() {
            Vec::new()
        } else {
            vec![0.0_f32; dual_row_step.saturating_mul(k)]
        };

        if use_double_buffer {
            let mut next_row = 0usize;
            let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
            let producer_err_bg = Arc::clone(&producer_err);
            let init_cap = dual_row_step.saturating_mul(bytes_per_snp);
            run_double_buffer(
                2usize,
                || PackedChunkBuffer {
                    row_start: 0,
                    row_end: 0,
                    io_secs: 0.0,
                    packed: Vec::with_capacity(init_cap),
                    rel_indices: Vec::with_capacity(dual_row_step),
                    has_rel_indices: false,
                },
                |buf| {
                    if next_row >= m {
                        return false;
                    }
                    let st = next_row;
                    let ed = fused_2bit_bounded_chunk_end(
                        st,
                        m,
                        dual_row_step,
                        bytes_per_snp,
                        packed_row_indices,
                    );
                    buf.row_start = st;
                    buf.row_end = ed;
                    let res = if let Some(indices) = packed_row_indices {
                        buf.rel_indices.clear();
                        buf.has_rel_indices = true;
                        matrix.prepare_source_rows(&indices[st..ed], &mut buf.rel_indices)
                    } else {
                        buf.has_rel_indices = false;
                        matrix.read_source_range(st, ed)
                    };
                    match res {
                        Ok(slice) => {
                            let cur_rows = ed - st;
                            let need_bytes = cur_rows.saturating_mul(bytes_per_snp);
                            buf.packed.clear();
                            if buf.has_rel_indices {
                                let is_contig = buf.rel_indices.len() == cur_rows
                                    && buf.rel_indices.iter().enumerate().all(|(i, &r)| i == r);
                                if is_contig && slice.len() >= need_bytes {
                                    buf.packed.extend_from_slice(&slice[..need_bytes]);
                                } else {
                                    buf.packed.reserve(need_bytes);
                                    for &rel_r in &buf.rel_indices {
                                        let off = rel_r * bytes_per_snp;
                                        buf.packed
                                            .extend_from_slice(&slice[off..off + bytes_per_snp]);
                                    }
                                }
                                buf.has_rel_indices = false;
                            } else {
                                buf.packed.extend_from_slice(&slice[..need_bytes]);
                            }
                        }
                        Err(err) => {
                            if let Ok(mut slot) = producer_err_bg.lock() {
                                *slot = Some(err);
                            }
                            buf.row_end = buf.row_start;
                            next_row = m;
                            return false;
                        }
                    }
                    next_row = ed;
                    next_row < m
                },
                |buf| {
                    if let Ok(slot) = producer_err.lock() {
                        if let Some(err) = slot.as_ref() {
                            return Err(err.clone());
                        }
                    }
                    let cur_rows = buf.row_end.saturating_sub(buf.row_start);
                    if cur_rows == 0 {
                        return Ok(());
                    }
                    let slab_opt = if keep_beta_cols.is_empty() {
                        None
                    } else {
                        let need = cur_rows.saturating_mul(k);
                        if beta_slab.len() < need {
                            beta_slab.resize(need, 0.0_f32);
                        }
                        Some(&mut beta_slab[..need])
                    };
                    cpu_2bit_ztz_chunk_multi_rhs(
                        buf.packed.as_slice(),
                        bytes_per_snp,
                        buf.row_start,
                        cur_rows,
                        None,
                        row_flip,
                        row_mean,
                        row_inv_sd,
                        alpha_full,
                        k,
                        &mut *u_all,
                        slab_opt,
                        pool_ref,
                    );
                    if !keep_beta_cols.is_empty() {
                        for local_r in 0..cur_rows {
                            let row_off = local_r * k;
                            let global_r = buf.row_start + local_r;
                            for &c in &keep_beta_cols {
                                betas_list[c][global_r] = beta_slab[row_off + c];
                            }
                        }
                    }
                    Ok(())
                },
            )?;
            if let Ok(slot) = producer_err.lock() {
                if let Some(err) = slot.as_ref() {
                    return Err(err.clone());
                }
            };
        } else {
            let mut st = 0usize;
            while st < m {
                let ed = fused_2bit_bounded_chunk_end(
                    st,
                    m,
                    dual_row_step,
                    bytes_per_snp,
                    packed_row_indices,
                );
                let cur_rows = ed - st;
                let (packed_slice, rel_map): (&[u8], Option<&[usize]>) =
                    if let Some(indices) = packed_row_indices {
                        stream_rel_buf.clear();
                        let slice =
                            matrix.prepare_source_rows(&indices[st..ed], &mut stream_rel_buf)?;
                        (slice, Some(stream_rel_buf.as_slice()))
                    } else {
                        (matrix.read_source_range(st, ed)?, None)
                    };
                let slab_opt = if keep_beta_cols.is_empty() {
                    None
                } else {
                    let need = cur_rows.saturating_mul(k);
                    if beta_slab.len() < need {
                        beta_slab.resize(need, 0.0_f32);
                    }
                    Some(&mut beta_slab[..need])
                };
                cpu_2bit_ztz_chunk_multi_rhs(
                    packed_slice,
                    bytes_per_snp,
                    st,
                    cur_rows,
                    rel_map,
                    row_flip,
                    row_mean,
                    row_inv_sd,
                    alpha_full,
                    k,
                    u_all,
                    slab_opt,
                    pool_ref,
                );
                if !keep_beta_cols.is_empty() {
                    for local_r in 0..cur_rows {
                        let row_off = local_r * k;
                        let global_r = st + local_r;
                        for &c in &keep_beta_cols {
                            betas_list[c][global_r] = beta_slab[row_off + c];
                        }
                    }
                }
                st = ed;
            }
        }
        if let Some(ts) = t_rec {
            recover_secs += ts.elapsed().as_secs_f64();
        }

        for (c, task) in chunk_tasks.iter().enumerate() {
            let n_train = task.train_idx.len();
            let dot_mean_beta = if n_train > 0 {
                train_mults[c]
                    .iter()
                    .enumerate()
                    .map(|(sid, &cnt)| (cnt as f64) * u_all[sid * k + c])
                    .sum::<f64>()
                    / (n_train as f64)
            } else {
                0.0_f64
            };
            let alpha_use = (task.y_mean - dot_mean_beta) as f32;
            let pred_test: Vec<f64> = task
                .test_idx
                .iter()
                .map(|&sid| u_all[sid * k + c] + (alpha_use as f64))
                .collect();
            let beta = std::mem::take(&mut betas_list[c]);
            let full_train_fast = is_identity_indices(&task.train_idx, n_samples);
            let (pred_train, pve_trainvar) = rrblup_dual_finalize_train_predictions(
                None,
                bytes_per_snp,
                prefix,
                n_samples,
                row_flip,
                row_mean,
                row_inv_sd,
                &task.train_idx,
                full_train_fast,
                task.train_pred_pick.as_deref(),
                packed_row_indices,
                row_step,
                &task.y_vec_f64,
                &alpha_c_list[c],
                task.lambda_use,
                &beta,
                alpha_use,
                converged_list[c],
                task.compute_trainvar,
                code4_lut,
                pool_ref,
            )?;
            let mean_k_trace = if n_train > 0 && m_effective > 0 {
                sum_ss_list[c] / ((m_effective as f64) * (n_train as f64))
            } else {
                f64::NAN
            };
            let pve_lambda_vc = if mean_k_trace.is_finite() && mean_k_trace > 0.0 && m_effective > 0
            {
                let lambda_k = (task.lambda_use as f64) / (m_effective as f64);
                let denom_vc = mean_k_trace + lambda_k;
                if denom_vc.is_finite() && denom_vc > 0.0 {
                    mean_k_trace / denom_vc
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };
            all_results.push(BatchPcgSolveOut {
                pred_train,
                pred_test,
                pve_trainvar,
                converged: converged_list[c],
                iters: iters_list[c],
                rel_res: rel_res_list[c],
                pve_lambda_vc,
                k_trace_mean: mean_k_trace,
                beta: if task.return_beta { beta } else { Vec::new() },
                alpha_use: alpha_use as f64,
            });
        }
        }
    }

    let exec_meta = RrblupBatchExecMeta {
        backend: "cpu_multi_rhs".to_string(),
        tasks: tasks.len(),
        planned_k,
        nystrom_wave_k,
        preconditioner: if precond_active_count > 0 {
            "nystrom".to_string()
        } else {
            "identity".to_string()
        },
        precond_active_tasks: precond_active_count,
        effective_rank: precond_eff_rank_max,
        max_iters_done,
        gpu_completed_tasks: 0,
        cpu_fallback_tasks: 0,
        fallback_count: 0,
        stop_reasons: all_results
            .iter()
            .map(|r| {
                if r.converged {
                    "converged".to_string()
                } else {
                    "max_iter_reached".to_string()
                }
            })
            .collect(),
        stop_reason: format_batch_stop_reason(
            &all_results
                .iter()
                .map(|r| {
                    if r.converged {
                        "converged".to_string()
                    } else {
                        "max_iter_reached".to_string()
                    }
                })
                .collect::<Vec<_>>(),
            &all_results.iter().map(|r| r.converged).collect::<Vec<_>>(),
        ),
        verified_fp32_rel_res: Vec::new(),
        verified_fp64_rel_res: None,
        fp64_verify_mode: PcgVerifyFp64Mode::from_env().as_str().to_string(),
        fp64_verify_status: "not_applicable".to_string(),
    };
    if stage_timing {
        let api_total = t_api.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        let precond_tag = if precond_active_count > 0 {
            format!(
                "nystrom({}/{},build={:.1}ms)",
                precond_active_count,
                tasks.len(),
                precond_secs * 1000.0
            )
        } else {
            "identity".to_string()
        };
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-PCG(dual-batch) api breakdown k={} chunk_k={} nystrom_wave_k={} max_iter_done={} gpu_upload=0.000s iter0_ss={:.3}s precond={} pcg_solve={:.3}s recover_beta={:.3}s api_total={:.3}s bed2bit_gpu=cpu_multi_rhs",
            tasks.len(),
            planned_k,
            nystrom_wave_k,
            max_iters_done,
            iter0_ss_secs,
            precond_tag,
            pcg_solve_secs,
            recover_secs,
            api_total,
        ));
    }
    Ok((all_results, exec_meta))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn rrblup_dual_fused_pcg_batch_solve(
    prefix: &str,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    m_effective: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    row_step: usize,
    tol_use: f64,
    max_iter: usize,
    code4_lut: &[[u8; 4]; 256],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    stage_timing: bool,
    progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    tasks: &[BatchPcgTask],
) -> Result<Vec<BatchPcgSolveOut>, String> {
    rrblup_dual_fused_pcg_batch_solve_with_meta(
        prefix,
        n_samples,
        bytes_per_snp,
        m,
        m_effective,
        row_flip,
        row_mean,
        row_inv_sd,
        packed_row_indices,
        row_step,
        tol_use,
        max_iter,
        code4_lut,
        pool_ref,
        stage_timing,
        progress_callback,
        progress_every,
        tasks,
    )
    .map(|(outs, _)| outs)
}

#[allow(clippy::too_many_arguments)]
fn rrblup_dual_fused_pcg_batch_solve_with_meta(
    prefix: &str,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    m_effective: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    row_step: usize,
    tol_use: f64,
    max_iter: usize,
    code4_lut: &[[u8; 4]; 256],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    stage_timing: bool,
    progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    tasks: &[BatchPcgTask],
) -> Result<(Vec<BatchPcgSolveOut>, RrblupBatchExecMeta), String> {
    rrblup_dual_fused_pcg_batch_solve_with_cap_meta(
        prefix,
        n_samples,
        bytes_per_snp,
        m,
        m_effective,
        row_flip,
        row_mean,
        row_inv_sd,
        packed_row_indices,
        row_step,
        tol_use,
        max_iter,
        code4_lut,
        pool_ref,
        stage_timing,
        progress_callback,
        progress_every,
        crate::bed2bit_gpu::resident_max_rows_override(),
        tasks,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn rrblup_dual_fused_pcg_batch_solve_with_cap(
    prefix: &str,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    m_effective: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    row_step: usize,
    tol_use: f64,
    max_iter: usize,
    code4_lut: &[[u8; 4]; 256],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    stage_timing: bool,
    progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    resident_rows_cap_override: Option<usize>,
    tasks: &[BatchPcgTask],
) -> Result<Vec<BatchPcgSolveOut>, String> {
    rrblup_dual_fused_pcg_batch_solve_with_cap_meta(
        prefix,
        n_samples,
        bytes_per_snp,
        m,
        m_effective,
        row_flip,
        row_mean,
        row_inv_sd,
        packed_row_indices,
        row_step,
        tol_use,
        max_iter,
        code4_lut,
        pool_ref,
        stage_timing,
        progress_callback,
        progress_every,
        resident_rows_cap_override,
        tasks,
    )
    .map(|(outs, _)| outs)
}

#[allow(clippy::too_many_arguments)]
fn rrblup_dual_fused_pcg_batch_solve_with_cap_meta(
    prefix: &str,
    n_samples: usize,
    bytes_per_snp: usize,
    m: usize,
    m_effective: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    packed_row_indices: Option<&[usize]>,
    row_step: usize,
    tol_use: f64,
    max_iter: usize,
    code4_lut: &[[u8; 4]; 256],
    pool_ref: Option<&Arc<rayon::ThreadPool>>,
    stage_timing: bool,
    progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    resident_rows_cap_override: Option<usize>,
    tasks: &[BatchPcgTask],
) -> Result<(Vec<BatchPcgSolveOut>, RrblupBatchExecMeta), String> {
    if tasks.is_empty() {
        return Ok((Vec::new(), RrblupBatchExecMeta::empty()));
    }
    let t_api = stage_timing.then(Instant::now);
    let padded_n = bytes_per_snp.saturating_mul(4);
    let dual_row_step = fused_2bit_packed_row_step(row_step, bytes_per_snp, m);
    let pcg_space_raw = std::env::var("JX_RRBLUP_PCG_SPACE").unwrap_or_else(|_| "dual".to_string());
    let pcg_space = RrblupPcgSpace::parse(&pcg_space_raw)?;
    let dual_fused = !matches!(
        std::env::var("JX_RRBLUP_PCG_DUAL_FUSED")
            .unwrap_or_else(|_| "1".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    );
    if pcg_space != RrblupPcgSpace::Dual || !dual_fused {
        return Err(
            "rrblup_pcg_bed_batch requires JX_RRBLUP_PCG_SPACE=dual and \
             JX_RRBLUP_PCG_DUAL_FUSED=1; use the single-column API for A/B baselines."
                .to_string(),
        );
    }
    let allow_resident = !matches!(
        std::env::var("JX_BED2BIT_GPU_RESIDENT")
            .unwrap_or_else(|_| "1".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    );

    let gpu_ctx_opt = if m > 0 {
        crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(m, padded_n, tasks.len().min(32))?
    } else {
        None
    };

    let Some(ctx) = gpu_ctx_opt else {
        if tasks.len() >= 2 && m > 0 {
            return rrblup_dual_fused_pcg_cpu_batch_solve_with_meta(
                prefix,
                n_samples,
                bytes_per_snp,
                m,
                m_effective,
                row_flip,
                row_mean,
                row_inv_sd,
                packed_row_indices,
                row_step,
                tol_use,
                max_iter,
                code4_lut,
                pool_ref,
                stage_timing,
                progress_callback,
                progress_every,
                tasks,
            );
        }
        let mut results = Vec::with_capacity(tasks.len());
        let mut precond_active = 0usize;
        let mut max_rank = 0usize;
        let mut max_it = 0usize;
        for t in tasks {
            let (out, eff_rank) = solve_single_batch_task_fallback_with_meta(
                prefix,
                n_samples,
                bytes_per_snp,
                m,
                m_effective,
                row_flip,
                row_mean,
                row_inv_sd,
                packed_row_indices,
                row_step,
                tol_use,
                max_iter,
                code4_lut,
                pool_ref,
                stage_timing,
                t,
            )?;
            if eff_rank > 0 {
                precond_active += 1;
                max_rank = max_rank.max(eff_rank);
            }
            max_it = max_it.max(out.iters);
            results.push(out);
        }
        let meta = RrblupBatchExecMeta {
            backend: "cpu_single_fallback".to_string(),
            tasks: tasks.len(),
            planned_k: 1,
            nystrom_wave_k: 1,
            preconditioner: if precond_active > 0 {
                "nystrom".to_string()
            } else {
                "identity".to_string()
            },
            precond_active_tasks: precond_active,
            effective_rank: max_rank,
            max_iters_done: max_it,
            gpu_completed_tasks: 0,
            cpu_fallback_tasks: 0,
            fallback_count: 0,
            stop_reasons: results
                .iter()
                .map(|r| {
                    if r.converged {
                        "converged".to_string()
                    } else {
                        "max_iter_reached".to_string()
                    }
                })
                .collect(),
            stop_reason: format_batch_stop_reason(
                &results
                    .iter()
                    .map(|r| {
                        if r.converged {
                            "converged".to_string()
                        } else {
                            "max_iter_reached".to_string()
                        }
                    })
                    .collect::<Vec<_>>(),
                &results.iter().map(|r| r.converged).collect::<Vec<_>>(),
            ),
            verified_fp32_rel_res: Vec::new(),
            verified_fp64_rel_res: None,
            fp64_verify_mode: PcgVerifyFp64Mode::from_env().as_str().to_string(),
            fp64_verify_status: "not_applicable".to_string(),
        };
        return Ok((results, meta));
    };

    let mut gpu_luts = Vec::new();
    crate::bed2bit_gpu::build_standardized_luts_f32(row_flip, row_mean, row_inv_sd, &mut gpu_luts);

    let window_mb = rrblup_stream_window_mb(n_samples, dual_row_step);
    let mut matrix = WindowedBedMatrix::open_pread(prefix, window_mb)?;
    let cache_enabled = crate::bed2bit_gpu::resident_cache_enabled()
        && crate::bed2bit_gpu::has_active_shared_gpu_resident_cache_scope();
    let source_fp_owned = if cache_enabled {
        matrix.source_fingerprint().map(str::to_string)
    } else {
        None
    };

    // Plan the largest safe batch width `planned_k <= 32` across three regimes while strictly
    // honoring the 80% GPU memory ceiling:
    //   1. Reuse an already-cached matching resident prefix without double-counting its
    //      VRAM/HBM footprint against live free-memory budgets (CUDA/Ascend),
    //   2. Fresh full-resident (`target_rows == m`) or hybrid partial-resident
    //      (`0 < target_rows < m`) + batched streaming tail,
    //   3. Pure batched streaming (`target_rows == 0`).
    let full_packed_bytes = m.saturating_mul(bytes_per_snp);
    let full_res_bytes = (full_packed_bytes as u64).saturating_add((m as u64).saturating_mul(16));
    let allow_full = allow_resident && resident_rows_cap_override.map_or(true, |cap| cap >= m);
    let allow_partial = allow_resident
        && crate::bed2bit_gpu::partial_resident_enabled()
        && m > 1
        && resident_rows_cap_override != Some(0);
    let max_res_rows = if allow_resident {
        resident_rows_cap_override.unwrap_or(m).min(m)
    } else {
        0
    };
    let tail_chunk = dual_row_step.min(m).max(1);
    // Gate GPU-batch Nyström preconditioning cleanly: on moderate-M panels (m <= 100k)
    // or tight unified-memory GPUs (e.g. 16 GiB Mac Mini where 1-task Nyström sketch +
    // preconditioner exceeds 50% of GPU budget), zero-memory Identity CG on GPU is both
    // faster and avoids unified-memory compression/swap. Explicit env overrides always win.
    let max_task_n_train = tasks.iter().map(|t| t.train_idx.len()).max().unwrap_or(0);
    let est_nystrom_rank =
        resolve_rrblup_dual_nystrom_rank(max_task_n_train, m, Some(ctx.as_ref())).unwrap_or(0);
    // `from_sketch_owned_f32_only` retains only `u_t_f32` (`eff_r * n_train * 4` bytes).
    let nystrom_per_task_bytes = (est_nystrom_rank as u64)
        .saturating_mul(max_task_n_train as u64)
        .saturating_mul(4);
    let nystrom_sketch_peak_bytes = (est_nystrom_rank as u64)
        .saturating_mul(max_task_n_train as u64)
        .saturating_mul(16);
    let is_unified_mem_gpu = ctx.backend_tag().eq_ignore_ascii_case("metal");
    let mut use_batch_nystrom = est_nystrom_rank > 0;
    let host_nystrom_cap_k = if use_batch_nystrom && nystrom_per_task_bytes > 0 {
        // P2-1 + P1-2 unified host memory ledger: reserve packed double-buffer I/O
        // and multi-task PCG vectors before budgeting resident Nyström preconditioners.
        // If host budget is exhausted (`Some(0)` or insufficient for 1 task), disable
        // batch Nyström cleanly instead of falling back to 4 GiB or forcing `.max(1)`.
        let packed_io_reserve = 2u64
            .saturating_mul((tail_chunk as u64).saturating_mul(bytes_per_snp as u64));
        let pcg_vec_reserve = (tasks.len() as u64)
            .saturating_mul(max_task_n_train as u64)
            .saturating_mul(32);
        let max_host_precond_bytes: u64 = match rrblup_effective_host_budget_bytes() {
            Some(0) => 0,
            Some(avail) => avail
                .saturating_sub(packed_io_reserve.saturating_add(pcg_vec_reserve))
                .saturating_mul(2)
                / 5,
            None => 2 * 1024 * 1024 * 1024,
        }
        .min(4 * 1024 * 1024 * 1024);
        let cap_bases = (max_host_precond_bytes / nystrom_per_task_bytes) as usize;
        if cap_bases == 0 {
            use_batch_nystrom = false;
            32usize
        } else {
            nystrom_chunk_width(tasks, cap_bases)
        }
    } else {
        32usize
    };
    let nystrom_unified_overhead = |cand_k: usize| -> u64 {
        if use_batch_nystrom && is_unified_mem_gpu && nystrom_per_task_bytes > 0 {
            let est_bases = cand_k.min(tasks.len()).max(1);
            nystrom_per_task_bytes
                .saturating_mul(est_bases as u64)
                .saturating_add(nystrom_sketch_peak_bytes)
        } else {
            0
        }
    };
    let mut planned_k = 0usize;
    let mut target_rows = 0usize;
    let mut approve_dense = false;
    let mut resident_arc: Option<Arc<crate::bed2bit_gpu::Bed2BitPackedMatrix>> = None;
    let mut resident_rows = 0usize;
    let mut upload_secs = 0.0_f64;

    if max_res_rows > 0 {
        if let Some(ref fp) = source_fp_owned {
            if let Some((cached_rows, cached_mat)) =
                crate::bed2bit_gpu::peek_shared_gpu_resident_matching(
                    ctx.backend_tag(),
                    fp,
                    bytes_per_snp,
                    padded_n,
                    m,
                    max_res_rows,
                    allow_partial,
                    |r| {
                        (
                            crate::bed2bit_gpu::digest_u64_pair_opt_usize(
                                packed_row_indices.map(|idx| &idx[..r]),
                            ),
                            crate::bed2bit_gpu::digest_u64_pair_f32(
                                &gpu_luts[..r.saturating_mul(4)],
                            ),
                        )
                    },
                )
            {
                let cached_res_bytes =
                    (cached_rows as u64).saturating_mul((bytes_per_snp as u64).saturating_add(16));
                // All GPU backends (CUDA, Ascend, and Metal via `metal_live_budget_bytes`)
                // already reflect live free memory after this cached matrix's allocation,
                // so do not double-count `cached_res_bytes` when checking reuse.
                // Do not keep a small partial prefix from HE if batch PCG itself fits all `m` rows.
                let can_upgrade_partial_to_full = cached_rows < m && allow_full && {
                    let (_, compact_ztz_gpu, _, _) =
                        ctx.rsvd_resident_peaks(0, m, padded_n, tasks.len().min(32), false);
                    let need = full_res_bytes
                        .saturating_sub(cached_res_bytes)
                        .saturating_add(compact_ztz_gpu);
                    ctx.can_hold_peak_bytes(need)
                };
                let mut cand_k = if can_upgrade_partial_to_full {
                    0usize
                } else if cached_rows < m {
                    tasks.len().min(32).min(host_nystrom_cap_k)
                } else {
                    tasks.len().min(32)
                };
                while cand_k >= 1 {
                    if cached_rows == m {
                        let (_, dense_ztz_gpu, _, _) =
                            ctx.rsvd_resident_peaks(0, m, padded_n, cand_k, true);
                        let (_, compact_ztz_gpu, _, _) =
                            ctx.rsvd_resident_peaks(0, m, padded_n, cand_k, false);
                        if ctx.can_materialize_dense_f32(m, padded_n)
                            && ctx.can_hold_peak_bytes(dense_ztz_gpu)
                        {
                            planned_k = cand_k;
                            target_rows = m;
                            approve_dense = true;
                            break;
                        } else if ctx.can_hold_peak_bytes(compact_ztz_gpu) {
                            planned_k = cand_k;
                            target_rows = m;
                            approve_dense = false;
                            break;
                        }
                    } else {
                        let (_, ztz_gpu_peak) = ctx.rsvd_gpu_scratch_peaks(
                            0,
                            cached_rows.max(tail_chunk),
                            padded_n,
                            cand_k,
                            true,
                        );
                        let ny_extra = nystrom_unified_overhead(cand_k);
                        if ctx.can_hold_peak_bytes(ztz_gpu_peak.saturating_add(ny_extra)) {
                            planned_k = cand_k;
                            target_rows = cached_rows;
                            approve_dense = false;
                            break;
                        }
                    }
                    if cand_k == 1 {
                        break;
                    }
                    cand_k = (cand_k / 2).max(1);
                }
                if planned_k > 0 {
                    ctx.set_packed_matrix_dense_materialize(&cached_mat, approve_dense);
                    resident_arc = Some(cached_mat);
                    resident_rows = cached_rows;
                }
            }
        }
    }

    if resident_arc.is_none() {
        // Evict any stale or non-reusable cached resident buffer before querying live free
        // GPU memory on CUDA/Ascend so fresh planning sees the full reclaimed budget.
        clear_rrblup_gpu_resident_cache();

        if allow_full && ctx.backend_tag().eq_ignore_ascii_case("metal") {
            if let Some(res_bed) = matrix.resident_packed_bed().filter(|rb| rb.packed_bed_page_aligned().is_some()) {
                let mut cand_k = tasks.len().min(32);
                let mut last_nocopy_err: Option<String> = None;
                while cand_k >= 1 {
                    let (_, compact_ztz_gpu, _, _) =
                        ctx.rsvd_resident_peaks(0, m, padded_n, cand_k, false);
                    match ctx.create_packed_matrix_from_resident_nocopy(
                        &res_bed,
                        bytes_per_snp,
                        packed_row_indices,
                        Some(&gpu_luts[..m.saturating_mul(4)]),
                        m,
                        padded_n,
                        compact_ztz_gpu,
                    ) {
                        Ok(mat) => {
                            ctx.set_packed_matrix_dense_materialize(&mat, false);
                            let mat_arc = Arc::new(mat);
                            if let Some(fp) = source_fp_owned.as_ref() {
                                let cache_key = crate::bed2bit_gpu::SharedGpuResidentCacheKey {
                                    backend_tag: ctx.backend_tag().to_string(),
                                    source_fingerprint: fp.clone(),
                                    bytes_per_snp,
                                    padded_n,
                                    m_total: m,
                                    resident_rows: m,
                                    row_indices_digest:
                                        crate::bed2bit_gpu::digest_u64_pair_opt_usize(
                                            packed_row_indices,
                                        ),
                                    luts_digest: crate::bed2bit_gpu::digest_u64_pair_f32(
                                        &gpu_luts[..m.saturating_mul(4)],
                                    ),
                                };
                                crate::bed2bit_gpu::store_shared_gpu_resident(
                                    cache_key,
                                    Arc::clone(&mat_arc),
                                );
                            }
                            planned_k = cand_k;
                            target_rows = m;
                            approve_dense = false;
                            resident_arc = Some(mat_arc);
                            resident_rows = m;
                            break;
                        }
                        Err(err) => {
                            last_nocopy_err = Some(err);
                        }
                    }
                    if cand_k == 1 {
                        break;
                    }
                    cand_k = (cand_k / 2).max(1);
                }
                if resident_arc.is_none() {
                    return Err(format!(
                        "rrBLUP batch PCG Metal -pg zero-copy resident creation failed at cand_k=1 (no copy fallback): {}",
                        last_nocopy_err.unwrap_or_else(|| "unknown error".to_string())
                    ));
                }
            }
        }

        if resident_arc.is_none() && allow_full {
            let mut cand_k = tasks.len().min(32);
            while cand_k >= 1 {
                let (_, dense_ztz_gpu, _, _) =
                    ctx.rsvd_resident_peaks(0, m, padded_n, cand_k, true);
                let (_, compact_ztz_gpu, _, _) =
                    ctx.rsvd_resident_peaks(0, m, padded_n, cand_k, false);
                if ctx.can_materialize_dense_f32(m, padded_n)
                    && ctx.can_hold_peak_bytes(full_res_bytes.saturating_add(dense_ztz_gpu))
                {
                    planned_k = cand_k;
                    target_rows = m;
                    approve_dense = true;
                    break;
                } else if ctx.can_hold_peak_bytes(full_res_bytes.saturating_add(compact_ztz_gpu))
                    && ctx.can_hold_resident(full_packed_bytes, m)
                {
                    planned_k = cand_k;
                    target_rows = m;
                    approve_dense = false;
                    break;
                }
                if cand_k == 1 {
                    break;
                }
                cand_k = (cand_k / 2).max(1);
            }
        }

        if planned_k == 0 && allow_partial {
            let min_hybrid_rows = (m / 10)
                .max(tail_chunk.min(m.saturating_sub(1)))
                .min(resident_rows_cap_override.unwrap_or(m))
                .max(1);
            let align_rows = if resident_rows_cap_override.is_some() {
                1usize
            } else {
                1024usize
            };
            let mut cand_k = tasks.len().min(32).min(host_nystrom_cap_k);
            while cand_k >= 1 {
                let ny_extra = nystrom_unified_overhead(cand_k);
                let planned = crate::bed2bit_gpu::plan_partial_resident_rows(
                    m,
                    min_hybrid_rows,
                    align_rows,
                    resident_rows_cap_override,
                    |r| {
                        let res_mat_bytes =
                            (r as u64).saturating_mul((bytes_per_snp as u64).saturating_add(16));
                        let (_, ztz_gpu_peak) = ctx.rsvd_gpu_scratch_peaks(
                            0,
                            r.max(tail_chunk),
                            padded_n,
                            cand_k,
                            true,
                        );
                        ctx.can_hold_peak_bytes(
                            res_mat_bytes
                                .saturating_add(ztz_gpu_peak)
                                .saturating_add(ny_extra),
                        )
                    },
                );
                if let Some(r) = planned {
                    planned_k = cand_k;
                    target_rows = r;
                    approve_dense = false;
                    break;
                }
                if cand_k == 1 {
                    break;
                }
                cand_k = (cand_k / 2).max(1);
            }
        }
        if planned_k == 0 {
            let mut cand_k = tasks.len().min(32).min(host_nystrom_cap_k);
            while cand_k >= 1 {
                let (_, ztz_gpu_peak) =
                    ctx.rsvd_gpu_scratch_peaks(0, tail_chunk, padded_n, cand_k, true);
                let ny_extra = nystrom_unified_overhead(cand_k);
                if ctx.can_hold_peak_bytes(ztz_gpu_peak.saturating_add(ny_extra)) {
                    planned_k = cand_k;
                    target_rows = 0;
                    approve_dense = false;
                    break;
                }
                if cand_k == 1 {
                    break;
                }
                cand_k = (cand_k / 2).max(1);
            }
        }
    }
    if planned_k == 0 {
        clear_rrblup_gpu_resident_cache();
        let mut results = Vec::with_capacity(tasks.len());
        let mut precond_active = 0usize;
        let mut max_rank = 0usize;
        let mut max_it = 0usize;
        for t in tasks {
            let (out, eff_rank) = solve_single_batch_task_fallback_with_meta(
                prefix,
                n_samples,
                bytes_per_snp,
                m,
                m_effective,
                row_flip,
                row_mean,
                row_inv_sd,
                packed_row_indices,
                row_step,
                tol_use,
                max_iter,
                code4_lut,
                pool_ref,
                stage_timing,
                t,
            )?;
            if eff_rank > 0 {
                precond_active += 1;
                max_rank = max_rank.max(eff_rank);
            }
            max_it = max_it.max(out.iters);
            results.push(out);
        }
        let meta = RrblupBatchExecMeta {
            backend: "cpu_single_fallback".to_string(),
            tasks: tasks.len(),
            planned_k: 1,
            nystrom_wave_k: 1,
            preconditioner: if precond_active > 0 {
                "nystrom".to_string()
            } else {
                "identity".to_string()
            },
            precond_active_tasks: precond_active,
            effective_rank: max_rank,
            max_iters_done: max_it,
            gpu_completed_tasks: 0,
            cpu_fallback_tasks: tasks.len(),
            fallback_count: 1,
            stop_reasons: results
                .iter()
                .map(|r| {
                    if r.converged {
                        "converged".to_string()
                    } else {
                        "max_iter_reached".to_string()
                    }
                })
                .collect(),
            stop_reason: format_batch_stop_reason(
                &results
                    .iter()
                    .map(|r| {
                        if r.converged {
                            "converged".to_string()
                        } else {
                            "max_iter_reached".to_string()
                        }
                    })
                    .collect::<Vec<_>>(),
                &results.iter().map(|r| r.converged).collect::<Vec<_>>(),
            ),
            verified_fp32_rel_res: Vec::new(),
            verified_fp64_rel_res: None,
            fp64_verify_mode: PcgVerifyFp64Mode::from_env().as_str().to_string(),
            fp64_verify_status: "not_applicable".to_string(),
        };
        return Ok((results, meta));
    }

    let mut precomputed_resident_ss: Option<Vec<f64>> = None;
    if resident_arc.is_none() && target_rows > 0 {
        let prefix_luts = &gpu_luts[..target_rows.saturating_mul(4)];
        let cache_key =
            source_fp_owned
                .as_ref()
                .map(|fp| crate::bed2bit_gpu::SharedGpuResidentCacheKey {
                    backend_tag: ctx.backend_tag().to_string(),
                    source_fingerprint: fp.clone(),
                    bytes_per_snp,
                    padded_n,
                    m_total: m,
                    resident_rows: target_rows,
                    row_indices_digest: crate::bed2bit_gpu::digest_u64_pair_opt_usize(
                        packed_row_indices.map(|idx| &idx[..target_rows]),
                    ),
                    luts_digest: crate::bed2bit_gpu::digest_u64_pair_f32(prefix_luts),
                });

        let t_upload = stage_timing.then(Instant::now);
        if let Ok(mut mat) =
            ctx.create_packed_matrix_streaming(bytes_per_snp, prefix_luts, target_rows, padded_n)
        {
            // On Ascend (where GPU resident_ss_batch unpacks to FP32), piggyback exact f64
            // 2-bit popcount sum-of-squares onto the streaming upload while each chunk is hot
            // in CPU cache. CUDA/Metal keep their native 2-bit GPU popcount kernels.
            // Only materialize Vec<u32> multiplicity when Bit2SubsetCountPlan returns None,
            // and enforce a strict 64 MiB total host memory cap across masks + multiplicities.
            const MAX_UPLOAD_SS_HOST_BYTES: usize = 64 * 1024 * 1024;
            let mut precompute_ss = ctx.backend_tag() == "ascend"
                && !tasks.is_empty()
                && tasks.len() <= 64;
            let mut upload_train_mults: Vec<Vec<u32>> = Vec::new();
            let mut upload_ss_plans: Vec<Option<crate::bed2bit_gpu::Bit2SubsetCountPlan>> =
                Vec::new();
            let mut upload_n_train_f64s: Vec<f64> = Vec::new();
            if precompute_ss {
                let mut used_host_bytes = 0usize;
                upload_train_mults.reserve(tasks.len());
                upload_ss_plans.reserve(tasks.len());
                upload_n_train_f64s.reserve(tasks.len());
                let plan_bytes = bytes_per_snp.saturating_mul(2);
                let mult_bytes = padded_n.saturating_mul(std::mem::size_of::<u32>());
                for task in tasks {
                    let can_try_plan = bytes_per_snp > 0
                        && task.train_idx.len() < (1usize << 20)
                        && used_host_bytes.saturating_add(plan_bytes) <= MAX_UPLOAD_SS_HOST_BYTES;
                    let plan = if can_try_plan {
                        crate::bed2bit_gpu::Bit2SubsetCountPlan::new(bytes_per_snp, &task.train_idx)
                    } else {
                        None
                    };
                    if plan.is_some() {
                        used_host_bytes = used_host_bytes.saturating_add(plan_bytes);
                        upload_train_mults.push(Vec::new());
                    } else {
                        if used_host_bytes.saturating_add(mult_bytes) > MAX_UPLOAD_SS_HOST_BYTES {
                            precompute_ss = false;
                            upload_train_mults.clear();
                            upload_ss_plans.clear();
                            upload_n_train_f64s.clear();
                            break;
                        }
                        used_host_bytes = used_host_bytes.saturating_add(mult_bytes);
                        upload_train_mults
                            .push(build_train_sample_multiplicity(&task.train_idx, padded_n));
                    }
                    upload_ss_plans.push(plan);
                    upload_n_train_f64s.push(task.train_idx.len() as f64);
                }
            }
            let mut upload_sum_ss = if precompute_ss {
                vec![0.0_f64; tasks.len()]
            } else {
                Vec::new()
            };

            let mut rel_buf: Vec<usize> = Vec::with_capacity(dual_row_step);
            let mut compact_buf: Vec<u8> = Vec::new();
            let mut st = 0usize;
            let mut load_ok = true;
            while st < target_rows {
                let ed = fused_2bit_bounded_chunk_end(
                    st,
                    target_rows,
                    dual_row_step,
                    bytes_per_snp,
                    packed_row_indices,
                );
                let cur_rows = ed - st;
                let need_bytes = cur_rows.saturating_mul(bytes_per_snp);
                let chunk_res: Result<&[u8], String> = if let Some(indices) = packed_row_indices {
                    rel_buf.clear();
                    matrix
                        .prepare_source_rows(&indices[st..ed], &mut rel_buf)
                        .map(|slice| {
                            let is_contig = rel_buf.len() == cur_rows
                                && rel_buf.iter().enumerate().all(|(i, &r)| i == r);
                            if is_contig && slice.len() >= need_bytes {
                                &slice[..need_bytes]
                            } else {
                                compact_buf.clear();
                                compact_buf.reserve(need_bytes);
                                for &rel_r in &rel_buf {
                                    let off = rel_r * bytes_per_snp;
                                    compact_buf.extend_from_slice(&slice[off..off + bytes_per_snp]);
                                }
                                compact_buf.as_slice()
                            }
                        })
                } else {
                    matrix.read_source_range(st, ed).map(|s| &s[..need_bytes])
                };
                match chunk_res {
                    Ok(chunk_bytes) => {
                        if precompute_ss {
                            accumulate_batch_tail_ss_chunk(
                                chunk_bytes,
                                bytes_per_snp,
                                st,
                                cur_rows,
                                row_flip,
                                row_mean,
                                row_inv_sd,
                                &upload_train_mults,
                                &upload_ss_plans,
                                &upload_n_train_f64s,
                                pool_ref,
                                &mut upload_sum_ss,
                            );
                        }
                        if mat.write_rows(st, cur_rows, chunk_bytes).is_err() {
                            load_ok = false;
                            break;
                        }
                    }
                    Err(_) => {
                        load_ok = false;
                        break;
                    }
                }
                st = ed;
            }
            if load_ok {
                if target_rows < m && !ctx.packed_matrix_is_device_resident(&mat) {
                    // Ascend fell back to host RAM in hybrid mode; drop and run pure streaming.
                } else {
                    ctx.set_packed_matrix_dense_materialize(&mat, approve_dense);
                    let arc = Arc::new(mat);
                    if let Some(key) = cache_key {
                        crate::bed2bit_gpu::store_shared_gpu_resident(key, Arc::clone(&arc));
                    }
                    resident_arc = Some(arc);
                    resident_rows = target_rows;
                    if precompute_ss {
                        precomputed_resident_ss = Some(upload_sum_ss);
                    }
                    upload_secs = t_upload.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                }
            }
        }
    }

    // If full/hybrid resident allocation failed, proceed with pure batched GPU streaming.
    let mut all_results = Vec::with_capacity(tasks.len());
    let mut q_full = vec![0.0_f32; padded_n.saturating_mul(planned_k)];
    let mut u_full_f64 = vec![0.0_f64; padded_n.saturating_mul(planned_k)];
    let mut iter0_ss_secs = 0.0_f64;
    let mut precond_secs = 0.0_f64;
    let mut precond_active_count = 0usize;
    let mut precond_eff_rank_max = 0usize;
    let mut gpu_completed_tasks = 0usize;
    let mut cpu_fallback_tasks = 0usize;
    let mut fallback_count = 0usize;
    let mut gpu_backend_tag: Option<String> = None;
    let mut fallback_backends: Vec<String> = Vec::new();
    let mut pcg_solve_secs = 0.0_f64;
    let mut recover_secs = 0.0_f64;
    let tiny_use = 1e-20_f64;
    let mut need_stream_tail = resident_rows < m;
    let mut stream_rel_buf = Vec::<usize>::new();
    let mut stream_compact_buf = Vec::<u8>::new();
    let verify_fp64_mode = PcgVerifyFp64Mode::from_env();
    let mut all_stop_reasons: Vec<String> = Vec::with_capacity(tasks.len());
    let mut all_verified_fp32_rel_res: Vec<f64> = Vec::with_capacity(tasks.len());
    let mut all_verified_fp64_rel_res: Vec<f64> = Vec::with_capacity(tasks.len());
    let mut any_fp64_verified = false;
    let mut any_fp64_verify_failed = false;

    for (chunk_idx, chunk_tasks) in tasks.chunks(planned_k).enumerate() {
        let k = chunk_tasks.len();
        let task_offset = chunk_idx.saturating_mul(planned_k);
        let t_ss = stage_timing.then(Instant::now);
        let mut train_mults: Vec<Vec<u32>> = Vec::with_capacity(k);
        let mut ss_plans: Vec<Option<crate::bed2bit_gpu::Bit2SubsetCountPlan>> =
            Vec::with_capacity(k);
        let mut n_train_f64s: Vec<f64> = Vec::with_capacity(k);
        for task in chunk_tasks {
            let mult = build_train_sample_multiplicity(&task.train_idx, padded_n);
            if need_stream_tail {
                ss_plans.push(crate::bed2bit_gpu::Bit2SubsetCountPlan::new(
                    bytes_per_snp,
                    &task.train_idx,
                ));
            }
            n_train_f64s.push(task.train_idx.len() as f64);
            train_mults.push(mult);
        }
        let mut sum_ss_list: Vec<f64> = vec![0.0_f64; k];
        let mut ss_ok = true;
        if let Some(ref resident) = resident_arc {
            if let Some(ref pre_ss) = precomputed_resident_ss {
                sum_ss_list.copy_from_slice(&pre_ss[task_offset..task_offset + k]);
            } else {
                let mut flat_mults = Vec::with_capacity(k.saturating_mul(padded_n));
                for mult in &train_mults {
                    flat_mults.extend_from_slice(mult);
                }
                match ctx.resident_ss_batch_f64(resident, &flat_mults, k, true) {
                    Ok(ss_vals) => {
                        sum_ss_list = ss_vals;
                    }
                    Err(_) => {
                        ss_ok = false;
                    }
                }
            }
        }
        if let Some(ts) = t_ss {
            iter0_ss_secs += ts.elapsed().as_secs_f64();
        }
        if !ss_ok {
            resident_arc = None;
            resident_rows = 0;
            precomputed_resident_ss = None;
            need_stream_tail = true;
            clear_rrblup_gpu_resident_cache();
            fallback_count += 1;
            cpu_fallback_tasks += chunk_tasks.len();
            if !fallback_backends.iter().any(|b| b == "cpu_single_fallback") {
                fallback_backends.push("cpu_single_fallback".to_string());
            }
            let _fallback_cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter();
            for task in chunk_tasks {
                let (out, eff_rank) = solve_single_batch_task_fallback_with_meta(
                    prefix,
                    n_samples,
                    bytes_per_snp,
                    m,
                    m_effective,
                    row_flip,
                    row_mean,
                    row_inv_sd,
                    packed_row_indices,
                    row_step,
                    tol_use,
                    max_iter,
                    code4_lut,
                    pool_ref,
                    stage_timing,
                    task,
                )?;
                if eff_rank > 0 {
                    precond_active_count += 1;
                    precond_eff_rank_max = precond_eff_rank_max.max(eff_rank);
                }
                all_results.push(out);
            }
            continue;
        }

        // Independent per-column PCG state matching `pcg_solve_into` step-for-step.
        // Build Nyström preconditioners lazily only if the full-resident GPU batch CG path
        // does not handle this chunk (avoids wasted construction and unified-memory pressure).
        let t_cg = stage_timing.then(Instant::now);
        let mut precond_list: Vec<Option<NystromPreconditioner>> = vec![None; k];
        let mut x_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut r_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut z_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut p_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut ap_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let mut denom_b_list: Vec<f64> = Vec::with_capacity(k);
        let mut rz_old_list: Vec<f64> = Vec::with_capacity(k);
        let mut rel_res_list: Vec<f64> = vec![0.0_f64; k];
        let mut iters_list: Vec<usize> = vec![0usize; k];
        let mut converged_list: Vec<bool> = vec![false; k];
        let mut stop_reason_list: Vec<String> = vec!["max_iter_reached".to_string(); k];
        let mut verified_fp32_chunk: Vec<f64> = vec![f64::NAN; k];
        let mut verified_fp64_chunk: Vec<f64> = vec![f64::NAN; k];
        let mut active: Vec<usize> = Vec::with_capacity(k);

        for (c, task) in chunk_tasks.iter().enumerate() {
            let n_c = task.train_idx.len();
            let b = &task.y_center_f32;
            let bnorm = vec_dot_f32_f64(b, b).sqrt();
            if !bnorm.is_finite() {
                return Err("PCG invalid RHS norm.".to_string());
            }
            let denom_b = bnorm.max(1e-12_f64);
            let rr0 = vec_dot_f32_f64(b, b);
            let rel_res = (rr0.sqrt() / denom_b).max(0.0_f64);
            x_list.push(vec![0.0_f32; n_c]);
            r_list.push(b.clone());
            z_list.push(vec![0.0_f32; n_c]);
            p_list.push(b.clone());
            ap_list.push(vec![0.0_f32; n_c]);
            denom_b_list.push(denom_b);
            rz_old_list.push(rr0);
            rel_res_list[c] = rel_res;
            if n_c == 0 || max_iter == 0 {
                converged_list[c] = n_c == 0;
            } else if rel_res.is_finite() && rel_res <= tol_use {
                converged_list[c] = true;
            } else {
                active.push(c);
            }
        }

        let notify_step = progress_every.max(1);
        let mut last_notified = 0usize;
        let mut notify_batch_progress =
            |iters_now: usize, rel_res_now: f64, force: bool| -> Result<(), String> {
                if let Some(cb) = progress_callback {
                    if force
                        || (iters_now == 0 && last_notified == 0)
                        || iters_now >= last_notified.saturating_add(notify_step)
                        || iters_now == max_iter
                    {
                        last_notified = iters_now;
                        Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            match cb.call1(py2, (iters_now, max_iter, rel_res_now)) {
                                Ok(_) => {}
                                Err(err) => {
                                    if err.is_instance_of::<PyTypeError>(py2) {
                                        cb.call1(py2, (iters_now, max_iter))?;
                                    } else {
                                        return Err(err);
                                    }
                                }
                            }
                            Ok(())
                        })
                        .map_err(|e| e.to_string())?;
                    }
                }
                Ok(())
            };
        let mut tail_ss_list = vec![0.0_f64; k];
        let mut tail_ss_captured = !need_stream_tail;
        let use_double_buffer_tail =
            need_stream_tail && m.saturating_sub(resident_rows) > dual_row_step;

        // A failed GPU chunk is solved again on CPU. Count only the accepted solve.
        let mut chunk_precond_count = 0usize;
        let mut chunk_precond_rank = 0usize;
        let mut gpu_cg_ok = true;
        let mut gpu_loop_done = false;
        let max_chunk_n_train = chunk_tasks
            .iter()
            .map(|t| t.train_idx.len())
            .max()
            .unwrap_or(0);
        if !need_stream_tail
            && !active.is_empty()
            && rrblup_allow_gpu_pcg_loop(max_chunk_n_train, m)
        {
            if let Some(ref resident) = resident_arc {
                let all_binary = train_mults.iter().all(|mult| mult.iter().all(|&v| v <= 1));
                if all_binary {
                    let mut mask_rm = vec![0u8; padded_n.saturating_mul(k)];
                    let mut b_rm = vec![0.0_f32; padded_n.saturating_mul(k)];
                    let mut lambdas = Vec::with_capacity(k);
                    let mut n_train_arr = Vec::with_capacity(k);
                    for (c, task) in chunk_tasks.iter().enumerate() {
                        lambdas.push(task.lambda_use);
                        n_train_arr.push(task.train_idx.len() as u32);
                        for (i, &sid) in task.train_idx.iter().enumerate() {
                            let off = sid * k + c;
                            mask_rm[off] = 1u8;
                            b_rm[off] = task.y_center_f32[i];
                        }
                    }
                    let step_iters = if progress_callback.is_some() {
                        notify_step.clamp(1, 8)
                    } else if ctx.backend_tag() == "cuda" {
                        1usize
                    } else {
                        8usize
                    };
                    let allow_cuda_default =
                        tasks.len() == 5 && k == 5 && !use_batch_nystrom;
                    let mut cb_failed = false;
                    if let Some(res) = ctx.pcg_resident_batch_f32(
                        resident,
                        &mask_rm,
                        &b_rm,
                        &lambdas,
                        &n_train_arr,
                        k,
                        max_iter,
                        tol_use,
                        tiny_use,
                        step_iters,
                        allow_cuda_default,
                        |iters_now, max_rel_res, all_done| {
                            if let Err(e) = notify_batch_progress(iters_now, max_rel_res, all_done)
                            {
                                cb_failed = true;
                                return Err(e);
                            }
                            if let Err(e) = check_ctrlc() {
                                cb_failed = true;
                                return Err(e);
                            }
                            Ok(())
                        },
                    ) {
                        match res {
                            Ok((out_x_rm, out_iters, out_conv, out_rel_res, out_stop)) => {
                                for (c, task) in chunk_tasks.iter().enumerate() {
                                    let x = &mut x_list[c];
                                    for (i, &sid) in task.train_idx.iter().enumerate() {
                                        x[i] = out_x_rm[sid * k + c];
                                    }
                                    iters_list[c] = out_iters[c];
                                    converged_list[c] = out_conv[c];
                                    rel_res_list[c] = out_rel_res[c];
                                    verified_fp32_chunk[c] = out_rel_res[c];
                                    stop_reason_list[c] = out_stop[c].as_str().to_string();
                                }
                                active.clear();
                                gpu_loop_done = true;
                            }
                            Err(err) => {
                                if cb_failed {
                                    return Err(err);
                                }
                                crate::bed2bit_gpu::emit_native_notice(
                                    "warning",
                                    &format!(
                                        "GPU resident PCG batch failed ({err}); falling back to host FP32 PCG loop"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
        if !gpu_loop_done {
            // If we planned full-resident direct CG (`!need_stream_tail`) without reserving
            // Nyström headroom and fell back to the iterative loop, re-check live unified
            // memory before building Nyström so we never overflow into swap.
            let allow_precond_here = use_batch_nystrom
                && (need_stream_tail
                    || !is_unified_mem_gpu
                    || ctx.can_hold_peak_bytes(nystrom_unified_overhead(k)));
            if !active.is_empty() && allow_precond_here {
                let t_precond = Instant::now();
                precond_list = build_rrblup_dual_nystrom_preconditioners_batch(
                    &mut matrix,
                    n_samples,
                    bytes_per_snp,
                    m,
                    row_flip,
                    row_mean,
                    row_inv_sd,
                    packed_row_indices,
                    chunk_tasks,
                    pool_ref,
                    Some(ctx.as_ref()),
                )?;
                precond_secs += t_precond.elapsed().as_secs_f64();
                for p in precond_list.iter().flatten() {
                    chunk_precond_count += 1;
                    chunk_precond_rank = chunk_precond_rank.max(p.eff_rank());
                }
                for &c in &active {
                    if let Some(ref mut precond) = precond_list[c] {
                        let b = &r_list[c];
                        precond.apply(b, &mut z_list[c])?;
                        rz_old_list[c] = vec_dot_f32_f64(b, &z_list[c]);
                        p_list[c].copy_from_slice(&z_list[c]);
                    }
                }
            }
            let init_max_res = rel_res_list.iter().copied().fold(0.0_f64, f64::max);
            notify_batch_progress(0usize, init_max_res, false)?;
        }

        for it in 0..max_iter {
            if active.is_empty() {
                break;
            }
            let k_act = active.len();
            let q_slice = &mut q_full[..padded_n * k_act];
            q_slice.fill(0.0_f32);
            for (col, &c) in active.iter().enumerate() {
                let p = &p_list[c];
                let n_c = p.len();
                let mean_p = (p.iter().map(|&v| v as f64).sum::<f64>() / (n_c as f64)) as f32;
                for (i, &sid) in chunk_tasks[c].train_idx.iter().enumerate() {
                    q_slice[sid * k_act + col] += p[i] - mean_p;
                }
            }
            let u_slice = &mut u_full_f64[..padded_n * k_act];
            if let Some(ref resident) = resident_arc {
                if ctx
                    .ztz_resident_f64(resident, q_slice, k_act, u_slice, false)
                    .is_err()
                {
                    gpu_cg_ok = false;
                    break;
                }
            } else {
                u_slice.fill(0.0_f64);
            }

            if need_stream_tail {
                let capture_tail_ss = !tail_ss_captured;
                let mut tail_ok = true;
                if use_double_buffer_tail {
                    let mut next_row = resident_rows;
                    let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
                    let producer_err_bg = Arc::clone(&producer_err);
                    let init_cap = dual_row_step.saturating_mul(bytes_per_snp);
                    run_double_buffer(
                        2usize,
                        || PackedChunkBuffer {
                            row_start: 0,
                            row_end: 0,
                            io_secs: 0.0,
                            packed: Vec::with_capacity(init_cap),
                            rel_indices: Vec::with_capacity(dual_row_step),
                            has_rel_indices: false,
                        },
                        |buf| {
                            if next_row >= m {
                                return false;
                            }
                            let st = next_row;
                            let ed = fused_2bit_bounded_chunk_end(
                                st,
                                m,
                                dual_row_step,
                                bytes_per_snp,
                                packed_row_indices,
                            );
                            buf.row_start = st;
                            buf.row_end = ed;
                            let res = if let Some(indices) = packed_row_indices {
                                buf.rel_indices.clear();
                                buf.has_rel_indices = true;
                                matrix.prepare_source_rows(&indices[st..ed], &mut buf.rel_indices)
                            } else {
                                buf.has_rel_indices = false;
                                matrix.read_source_range(st, ed)
                            };
                            match res {
                                Ok(slice) => {
                                    let cur_rows = ed - st;
                                    let need_bytes = cur_rows.saturating_mul(bytes_per_snp);
                                    buf.packed.clear();
                                    if buf.has_rel_indices {
                                        let is_contig = buf.rel_indices.len() == cur_rows
                                            && buf
                                                .rel_indices
                                                .iter()
                                                .enumerate()
                                                .all(|(i, &r)| i == r);
                                        if is_contig && slice.len() >= need_bytes {
                                            buf.packed.extend_from_slice(&slice[..need_bytes]);
                                        } else {
                                            buf.packed.reserve(need_bytes);
                                            for &rel_r in &buf.rel_indices {
                                                let off = rel_r * bytes_per_snp;
                                                buf.packed.extend_from_slice(
                                                    &slice[off..off + bytes_per_snp],
                                                );
                                            }
                                        }
                                        buf.has_rel_indices = false;
                                    } else {
                                        buf.packed.extend_from_slice(&slice[..need_bytes]);
                                    }
                                }
                                Err(err) => {
                                    if let Ok(mut slot) = producer_err_bg.lock() {
                                        *slot = Some(err);
                                    }
                                    buf.row_end = buf.row_start;
                                    next_row = m;
                                    return false;
                                }
                            }
                            next_row = ed;
                            next_row < m
                        },
                        |buf| {
                            if let Ok(slot) = producer_err.lock() {
                                if let Some(err) = slot.as_ref() {
                                    return Err(err.clone());
                                }
                            }
                            let cur_rows = buf.row_end.saturating_sub(buf.row_start);
                            if cur_rows == 0 || !tail_ok {
                                return Ok(());
                            }
                            if ctx
                                .ztz_chunk_f64(
                                    buf.packed.as_slice(),
                                    bytes_per_snp,
                                    None,
                                    &gpu_luts[buf.row_start * 4..buf.row_end * 4],
                                    cur_rows,
                                    padded_n,
                                    q_slice,
                                    k_act,
                                    u_slice,
                                    true,
                                )
                                .is_err()
                            {
                                tail_ok = false;
                                return Ok(());
                            }
                            if capture_tail_ss {
                                let t_ss_tail = stage_timing.then(Instant::now);
                                accumulate_batch_tail_ss_chunk(
                                    buf.packed.as_slice(),
                                    bytes_per_snp,
                                    buf.row_start,
                                    cur_rows,
                                    row_flip,
                                    row_mean,
                                    row_inv_sd,
                                    &train_mults,
                                    &ss_plans,
                                    &n_train_f64s,
                                    pool_ref,
                                    &mut tail_ss_list,
                                );
                                if let Some(ts) = t_ss_tail {
                                    iter0_ss_secs += ts.elapsed().as_secs_f64();
                                }
                            }
                            Ok::<(), String>(())
                        },
                    )?;
                    let final_err = producer_err.lock().ok().and_then(|slot| slot.clone());
                    if let Some(err) = final_err {
                        return Err(err);
                    }
                } else {
                    let mut st = resident_rows;
                    while st < m {
                        let ed = fused_2bit_bounded_chunk_end(
                            st,
                            m,
                            dual_row_step,
                            bytes_per_snp,
                            packed_row_indices,
                        );
                        let cur_rows = ed - st;
                        let (packed_slice, rel_map): (&[u8], Option<&[usize]>) =
                            if let Some(indices) = packed_row_indices {
                                stream_rel_buf.clear();
                                let slice = matrix
                                    .prepare_source_rows(&indices[st..ed], &mut stream_rel_buf)?;
                                (slice, Some(stream_rel_buf.as_slice()))
                            } else {
                                (matrix.read_source_range(st, ed)?, None)
                            };
                        let Some(packed_for_gpu) = compact_packed_chunk_for_gpu(
                            packed_slice,
                            bytes_per_snp,
                            cur_rows,
                            rel_map,
                            0,
                            &mut stream_compact_buf,
                        ) else {
                            tail_ok = false;
                            break;
                        };
                        if ctx
                            .ztz_chunk_f64(
                                packed_for_gpu,
                                bytes_per_snp,
                                None,
                                &gpu_luts[st * 4..ed * 4],
                                cur_rows,
                                padded_n,
                                q_slice,
                                k_act,
                                u_slice,
                                true,
                            )
                            .is_err()
                        {
                            tail_ok = false;
                            break;
                        }
                        if capture_tail_ss {
                            let t_ss_tail = stage_timing.then(Instant::now);
                            accumulate_batch_tail_ss_chunk(
                                packed_for_gpu,
                                bytes_per_snp,
                                st,
                                cur_rows,
                                row_flip,
                                row_mean,
                                row_inv_sd,
                                &train_mults,
                                &ss_plans,
                                &n_train_f64s,
                                pool_ref,
                                &mut tail_ss_list,
                            );
                            if let Some(ts) = t_ss_tail {
                                iter0_ss_secs += ts.elapsed().as_secs_f64();
                            }
                        }
                        st = ed;
                    }
                }
                if !tail_ok {
                    gpu_cg_ok = false;
                    break;
                }
                if capture_tail_ss {
                    tail_ss_captured = true;
                }
            }

            let mut next_active = Vec::with_capacity(k_act);
            for (col, &c) in active.iter().enumerate() {
                let task = &chunk_tasks[c];
                let n_c = task.train_idx.len();
                let n_f64 = n_c as f64;
                let ap = &mut ap_list[c];
                let mut sum_u = 0.0_f64;
                for (i, &sid) in task.train_idx.iter().enumerate() {
                    let v = u_slice[sid * k_act + col] as f32;
                    ap[i] = v;
                    sum_u += v as f64;
                }
                let mean_u = (sum_u / n_f64) as f32;
                let p = &p_list[c];
                let lam = task.lambda_use;
                for i in 0..n_c {
                    ap[i] = (ap[i] - mean_u) + lam * p[i];
                }
                let denom = vec_dot_f32_f64(p, ap);
                if !denom.is_finite() {
                    return Err(format!(
                        "rrBLUP GPU batch PCG encountered non-finite curvature denom={} at iter {} (task {})",
                        denom,
                        it + 1,
                        c
                    ));
                }
                if denom <= 0.0 {
                    let rr_curr = vec_dot_f32_f64(&r_list[c], &r_list[c]);
                    if precond_list[c].take().is_some() && rr_curr.is_finite() && rr_curr > 0.0 {
                        p_list[c].copy_from_slice(&r_list[c]);
                        rz_old_list[c] = rr_curr;
                        next_active.push(c);
                        continue;
                    }
                    return Err(format!(
                        "rrBLUP GPU batch PCG non-positive curvature {denom} at iter {} (task {c})",
                        it + 1
                    ));
                }
                let alpha_f64 = rz_old_list[c] / denom;
                if !(alpha_f64 as f32).is_finite() || (alpha_f64 as f32) <= 0.0 {
                    return Err(format!(
                        "rrBLUP GPU batch PCG invalid f32 step alpha={} at iter {} (task {})",
                        alpha_f64,
                        it + 1,
                        c
                    ));
                }
                let alpha = alpha_f64 as f32;
                let x = &mut x_list[c];
                let r = &mut r_list[c];
                for i in 0..n_c {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
                let rr_new = vec_dot_f32_f64(r, r);
                if !rr_new.is_finite() {
                    return Err(format!(
                        "rrBLUP GPU batch PCG encountered non-finite residual norm rr={} at iter {} (task {})",
                        rr_new,
                        it + 1,
                        c
                    ));
                }
                let rel_res = (rr_new.sqrt() / denom_b_list[c]).max(0.0_f64);
                rel_res_list[c] = rel_res;
                iters_list[c] = it + 1;
                if rel_res.is_finite() && rel_res <= tol_use {
                    converged_list[c] = true;
                    continue;
                }
                let (rz_new, use_z) = if let Some(ref mut precond) = precond_list[c] {
                    let z = &mut z_list[c];
                    precond.apply(r, z)?;
                    (vec_dot_f32_f64(r, z), true)
                } else {
                    (rr_new, false)
                };
                if !rz_new.is_finite() || rz_new <= 0.0 {
                    if use_z && rr_new > 0.0 {
                        precond_list[c] = None;
                        p_list[c].copy_from_slice(r);
                        rz_old_list[c] = rr_new;
                        next_active.push(c);
                        continue;
                    }
                    return Err(format!(
                        "rrBLUP GPU batch PCG invalid rz_new={rz_new} at iter {} (task {c})",
                        it + 1
                    ));
                }
                let beta = (rz_new / rz_old_list[c]) as f32;
                let beta = if beta.is_finite() { beta } else { 0.0 };
                let p_mut = &mut p_list[c];
                if use_z {
                    let z = &z_list[c];
                    for i in 0..n_c {
                        p_mut[i] = z[i] + beta * p_mut[i];
                    }
                } else {
                    for i in 0..n_c {
                        p_mut[i] = r[i] + beta * p_mut[i];
                    }
                }
                rz_old_list[c] = rz_new;
                next_active.push(c);
            }
            active = next_active;
            let iters_now = it + 1;
            let cur_max_res = if active.is_empty() {
                rel_res_list.iter().copied().fold(0.0_f64, f64::max)
            } else {
                active
                    .iter()
                    .map(|&c| rel_res_list[c])
                    .fold(0.0_f64, f64::max)
            };
            notify_batch_progress(iters_now, cur_max_res, active.is_empty())?;
            if (it & 7) == 0 {
                check_ctrlc()?;
            }
        }
        if let Some(ts) = t_cg {
            pcg_solve_secs += ts.elapsed().as_secs_f64();
        }

        if !gpu_cg_ok {
            resident_arc = None;
            resident_rows = 0;
            need_stream_tail = true;
            clear_rrblup_gpu_resident_cache();
            fallback_count += 1;
            cpu_fallback_tasks += chunk_tasks.len();
            if chunk_tasks.len() >= 2 && m > 0 {
                let (cpu_chunk_outs, cpu_meta) = rrblup_dual_fused_pcg_cpu_batch_solve_with_meta(
                    prefix,
                    n_samples,
                    bytes_per_snp,
                    m,
                    m_effective,
                    row_flip,
                    row_mean,
                    row_inv_sd,
                    packed_row_indices,
                    row_step,
                    tol_use,
                    max_iter,
                    code4_lut,
                    pool_ref,
                    stage_timing,
                    progress_callback,
                    progress_every,
                    chunk_tasks,
                )?;
                if !fallback_backends.iter().any(|b| b == &cpu_meta.backend) {
                    fallback_backends.push(cpu_meta.backend);
                }
                precond_active_count += cpu_meta.precond_active_tasks;
                precond_eff_rank_max = precond_eff_rank_max.max(cpu_meta.effective_rank);
                for r in &cpu_chunk_outs {
                    all_stop_reasons.push(if r.converged {
                        "converged".to_string()
                    } else {
                        "max_iter_reached".to_string()
                    });
                    all_verified_fp32_rel_res.push(f64::NAN);
                    all_verified_fp64_rel_res.push(f64::NAN);
                }
                all_results.extend(cpu_chunk_outs);
            } else {
                if !fallback_backends.iter().any(|b| b == "cpu_single_fallback") {
                    fallback_backends.push("cpu_single_fallback".to_string());
                }
                let _fallback_cache_scope =
                    crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter();
                for task in chunk_tasks {
                    let (out, eff_rank) = solve_single_batch_task_fallback_with_meta(
                        prefix,
                        n_samples,
                        bytes_per_snp,
                        m,
                        m_effective,
                        row_flip,
                        row_mean,
                        row_inv_sd,
                        packed_row_indices,
                        row_step,
                        tol_use,
                        max_iter,
                        code4_lut,
                        pool_ref,
                        stage_timing,
                        task,
                    )?;
                    if eff_rank > 0 {
                        precond_active_count += 1;
                        precond_eff_rank_max = precond_eff_rank_max.max(eff_rank);
                    }
                    all_stop_reasons.push(if out.converged {
                        "converged".to_string()
                    } else {
                        "max_iter_reached".to_string()
                    });
                    all_verified_fp32_rel_res.push(f64::NAN);
                    all_verified_fp64_rel_res.push(f64::NAN);
                    all_results.push(out);
                }
            }
            continue;
        }

        if !gpu_loop_done {
            for c in 0..k {
                stop_reason_list[c] = if converged_list[c] {
                    "converged".to_string()
                } else {
                    "max_iter_reached".to_string()
                };
            }
        }
        let any_unconv = converged_list.iter().any(|&c| !c);
        let any_iter = iters_list.iter().any(|&it| it > 0);
        let should_verify_f64 = any_iter
            && match verify_fp64_mode {
                PcgVerifyFp64Mode::Always => true,
                PcgVerifyFp64Mode::Off => false,
                PcgVerifyFp64Mode::Auto => {
                    any_unconv
                        || (n_samples as u64).saturating_mul(m as u64) <= 2_000_000_000u64
                }
            };
        if should_verify_f64 {
            let t_verify = stage_timing.then(Instant::now);
            match compute_batch_true_residual_f64(
                &mut matrix,
                n_samples,
                bytes_per_snp,
                m,
                row_flip,
                row_mean,
                row_inv_sd,
                packed_row_indices,
                dual_row_step,
                chunk_tasks,
                &x_list,
                &denom_b_list,
                pool_ref,
            ) {
                Ok(rel_res_f64) => {
                    any_fp64_verified = true;
                    for c in 0..k {
                        if iters_list[c] == 0 {
                            continue;
                        }
                        let r64 = rel_res_f64[c];
                        let prior_res = if verified_fp32_chunk[c].is_finite() {
                            verified_fp32_chunk[c]
                        } else {
                            rel_res_list[c]
                        };
                        verified_fp64_chunk[c] = r64;
                        let f64_conv = r64.is_finite() && r64 <= tol_use;
                        if converged_list[c] && !f64_conv {
                            crate::bed2bit_gpu::emit_native_notice(
                                "warning",
                                &format!(
                                    "FP64 reference residual verification failed for task {c} (prior_rel_res={prior_res:.3e} <= tol, verified_fp64={r64:.3e} > tol={tol_use:.3e}); marking converged=false"
                                ),
                            );
                            converged_list[c] = false;
                            stop_reason_list[c] = "residual_stagnation".to_string();
                        } else if !converged_list[c] && f64_conv {
                            crate::bed2bit_gpu::emit_native_notice(
                                "info",
                                &format!(
                                    "FP64 reference residual verified convergence for task {c} (prior_rel_res={prior_res:.3e} > tol, verified_fp64={r64:.3e} <= tol={tol_use:.3e}); marking converged=true"
                                ),
                            );
                            converged_list[c] = true;
                            stop_reason_list[c] = "converged".to_string();
                        }
                        rel_res_list[c] = r64;
                    }
                }
                Err(err) => {
                    if verify_fp64_mode == PcgVerifyFp64Mode::Always {
                        crate::bed2bit_gpu::emit_native_notice(
                            "warning",
                            &format!(
                                "FP64 reference residual verification errored under JX_PCG_VERIFY_FP64=always: {err}"
                            ),
                        );
                        return Err(format!(
                            "FP64 reference residual verification failed: {err}"
                        ));
                    }
                    any_fp64_verify_failed = true;
                    crate::bed2bit_gpu::emit_native_notice(
                        "warning",
                        &format!(
                            "FP64 reference residual verification errored ({err}); marking active tasks converged=false (fp64_verify_failed)"
                        ),
                    );
                    for c in 0..k {
                        if iters_list[c] > 0 {
                            converged_list[c] = false;
                            stop_reason_list[c] = "fp64_verify_failed".to_string();
                        }
                    }
                }
            }
            if let Some(ts) = t_verify {
                pcg_solve_secs += ts.elapsed().as_secs_f64();
            }
        }

        // If all tasks converged before iter 0 on a hybrid/streaming matrix, compute tail SS now.
        if need_stream_tail && !tail_ss_captured {
            let t_ss_tail = stage_timing.then(Instant::now);
            let mut st = resident_rows;
            while st < m {
                let ed = fused_2bit_bounded_chunk_end(
                    st,
                    m,
                    dual_row_step,
                    bytes_per_snp,
                    packed_row_indices,
                );
                let cur_rows = ed - st;
                let (packed_slice, rel_map): (&[u8], Option<&[usize]>) =
                    if let Some(indices) = packed_row_indices {
                        stream_rel_buf.clear();
                        let slice =
                            matrix.prepare_source_rows(&indices[st..ed], &mut stream_rel_buf)?;
                        (slice, Some(stream_rel_buf.as_slice()))
                    } else {
                        (matrix.read_source_range(st, ed)?, None)
                    };
                if let Some(packed_for_gpu) = compact_packed_chunk_for_gpu(
                    packed_slice,
                    bytes_per_snp,
                    cur_rows,
                    rel_map,
                    0,
                    &mut stream_compact_buf,
                ) {
                    accumulate_batch_tail_ss_chunk(
                        packed_for_gpu,
                        bytes_per_snp,
                        st,
                        cur_rows,
                        row_flip,
                        row_mean,
                        row_inv_sd,
                        &train_mults,
                        &ss_plans,
                        &n_train_f64s,
                        pool_ref,
                        &mut tail_ss_list,
                    );
                }
                st = ed;
            }
            if let Some(ts) = t_ss_tail {
                iter0_ss_secs += ts.elapsed().as_secs_f64();
            }
        }
        for c in 0..k {
            sum_ss_list[c] += tail_ss_list[c];
        }

        // Batched GPU recovery of beta[0..k) and test predictions in 1 single matrix pass
        // (resident prefix [0..resident_rows) + streaming tail [resident_rows..m)).
        let t_rec = stage_timing.then(Instant::now);
        let mut alpha_c_list: Vec<Vec<f32>> = Vec::with_capacity(k);
        let alpha_full = &mut q_full[..padded_n * k];
        alpha_full.fill(0.0_f32);
        for (c, task) in chunk_tasks.iter().enumerate() {
            let x = &x_list[c];
            let n_c = x.len();
            let y_sc = task.y_scale;
            let x_mean = if n_c > 0 {
                x.iter().map(|&v| (v as f64) * y_sc).sum::<f64>() / (n_c as f64)
            } else {
                0.0_f64
            };
            let alpha_c: Vec<f32> = x
                .iter()
                .map(|&v| ((v as f64) * y_sc - x_mean) as f32)
                .collect();
            for (i, &sid) in task.train_idx.iter().enumerate() {
                alpha_full[sid * k + c] += alpha_c[i];
            }
            alpha_c_list.push(alpha_c);
        }

        let mut betas_list: Vec<Vec<f32>> = (0..k)
            .map(|c| {
                if chunk_tasks[c].return_beta || !converged_list[c] {
                    vec![0.0_f32; m]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let keep_beta_cols: Vec<usize> = (0..k).filter(|&c| !betas_list[c].is_empty()).collect();
        let u_all = &mut u_full_f64[..padded_n * k];
        u_all.fill(0.0_f64);
        let mut gpu_rec_ok = false;
        if let Ok(rhs_alpha) = ctx.prepare_rhs_f32(alpha_full, padded_n, k, false) {
            let slice_step = dual_row_step.max(65_536).min(m.max(1));
            let mut beta_slab = vec![0.0_f32; slice_step.saturating_mul(k)];
            gpu_rec_ok = true;
            if let Some(ref resident) = resident_arc {
                let mut st = 0usize;
                while st < resident_rows {
                    let cur = (resident_rows - st).min(slice_step);
                    let slab_slice = &mut beta_slab[..cur * k];
                    if ctx
                        .gemm_fwd_resident_slice_f32(resident, st, cur, &rhs_alpha, slab_slice)
                        .is_err()
                        || ctx
                            .gemm_adj_resident_slice_f64(
                                resident,
                                st,
                                cur,
                                slab_slice,
                                k,
                                u_all,
                                st > 0,
                            )
                            .is_err()
                    {
                        gpu_rec_ok = false;
                        break;
                    }
                    if !keep_beta_cols.is_empty() {
                        for local_r in 0..cur {
                            let row_off = local_r * k;
                            let global_r = st + local_r;
                            for &c in &keep_beta_cols {
                                betas_list[c][global_r] = slab_slice[row_off + c];
                            }
                        }
                    }
                    st += cur;
                }
            }
            if gpu_rec_ok && need_stream_tail {
                let mut st = resident_rows;
                while st < m {
                    let ed = fused_2bit_bounded_chunk_end(
                        st,
                        m,
                        dual_row_step,
                        bytes_per_snp,
                        packed_row_indices,
                    );
                    let cur = ed - st;
                    let (packed_slice, rel_map): (&[u8], Option<&[usize]>) =
                        if let Some(indices) = packed_row_indices {
                            stream_rel_buf.clear();
                            let slice = matrix
                                .prepare_source_rows(&indices[st..ed], &mut stream_rel_buf)?;
                            (slice, Some(stream_rel_buf.as_slice()))
                        } else {
                            (matrix.read_source_range(st, ed)?, None)
                        };
                    let Some(packed_for_gpu) = compact_packed_chunk_for_gpu(
                        packed_slice,
                        bytes_per_snp,
                        cur,
                        rel_map,
                        0,
                        &mut stream_compact_buf,
                    ) else {
                        gpu_rec_ok = false;
                        break;
                    };
                    let slab_slice = &mut beta_slab[..cur * k];
                    let lut_slice = &gpu_luts[st * 4..ed * 4];
                    if ctx
                        .gemm_fwd_f32(
                            packed_for_gpu,
                            bytes_per_snp,
                            None,
                            lut_slice,
                            cur,
                            padded_n,
                            &rhs_alpha,
                            slab_slice,
                        )
                        .is_err()
                        || ctx
                            .gemm_adj_chunk_f64(
                                packed_for_gpu,
                                bytes_per_snp,
                                None,
                                lut_slice,
                                cur,
                                padded_n,
                                slab_slice,
                                k,
                                u_all,
                                st > 0,
                            )
                            .is_err()
                    {
                        gpu_rec_ok = false;
                        break;
                    }
                    if !keep_beta_cols.is_empty() {
                        for local_r in 0..cur {
                            let row_off = local_r * k;
                            let global_r = st + local_r;
                            for &c in &keep_beta_cols {
                                betas_list[c][global_r] = slab_slice[row_off + c];
                            }
                        }
                    }
                    st = ed;
                }
            }
        }
        if let Some(ts) = t_rec {
            recover_secs += ts.elapsed().as_secs_f64();
        }

        for (c, task) in chunk_tasks.iter().enumerate() {
            let n_train = task.train_idx.len();
            let (beta, alpha_use, pred_test) = if gpu_rec_ok {
                let dot_mean_beta = if n_train > 0 {
                    train_mults[c]
                        .iter()
                        .enumerate()
                        .map(|(sid, &cnt)| (cnt as f64) * u_all[sid * k + c])
                        .sum::<f64>()
                        / (n_train as f64)
                } else {
                    0.0_f64
                };
                let alpha_use = (task.y_mean - dot_mean_beta) as f32;
                let pred_test: Vec<f64> = task
                    .test_idx
                    .iter()
                    .map(|&sid| u_all[sid * k + c] + (alpha_use as f64))
                    .collect();
                (std::mem::take(&mut betas_list[c]), alpha_use, pred_test)
            } else {
                let mut rec_src =
                    build_rrblup_source(None, bytes_per_snp, prefix, n_samples, dual_row_step)?;
                let (b, a, pt, _) = rrblup_dual_recover_beta_and_test_fused(
                    &mut rec_src,
                    bytes_per_snp,
                    row_flip,
                    row_mean,
                    row_inv_sd,
                    &task.train_idx,
                    &task.test_idx,
                    packed_row_indices,
                    dual_row_step,
                    &alpha_c_list[c],
                    task.y_mean,
                    false,
                    pool_ref,
                )?;
                (b, a, pt)
            };
            let full_train_fast = is_identity_indices(&task.train_idx, n_samples);
            let (pred_train, pve_trainvar) = rrblup_dual_finalize_train_predictions(
                None,
                bytes_per_snp,
                prefix,
                n_samples,
                row_flip,
                row_mean,
                row_inv_sd,
                &task.train_idx,
                full_train_fast,
                task.train_pred_pick.as_deref(),
                packed_row_indices,
                row_step,
                &task.y_vec_f64,
                &alpha_c_list[c],
                task.lambda_use,
                &beta,
                alpha_use,
                converged_list[c],
                task.compute_trainvar,
                code4_lut,
                pool_ref,
            )?;
            let mean_k_trace = if n_train > 0 && m_effective > 0 {
                sum_ss_list[c] / ((m_effective as f64) * (n_train as f64))
            } else {
                f64::NAN
            };
            let pve_lambda_vc = if mean_k_trace.is_finite() && mean_k_trace > 0.0 && m_effective > 0
            {
                let lambda_k = (task.lambda_use as f64) / (m_effective as f64);
                let denom_vc = mean_k_trace + lambda_k;
                if denom_vc.is_finite() && denom_vc > 0.0 {
                    mean_k_trace / denom_vc
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };
            all_results.push(BatchPcgSolveOut {
                pred_train,
                pred_test,
                pve_trainvar,
                converged: converged_list[c],
                iters: iters_list[c],
                rel_res: rel_res_list[c],
                pve_lambda_vc,
                k_trace_mean: mean_k_trace,
                beta: if task.return_beta { beta } else { Vec::new() },
                alpha_use: alpha_use as f64,
            });
            all_stop_reasons.push(if converged_list[c] {
                "converged".to_string()
            } else if !stop_reason_list[c].is_empty() {
                stop_reason_list[c].clone()
            } else {
                "max_iter_reached".to_string()
            });
            all_verified_fp32_rel_res.push(verified_fp32_chunk[c]);
            all_verified_fp64_rel_res.push(verified_fp64_chunk[c]);
        }
        precond_active_count += chunk_precond_count;
        precond_eff_rank_max = precond_eff_rank_max.max(chunk_precond_rank);
        gpu_completed_tasks += k;
        if gpu_backend_tag.is_none() {
            gpu_backend_tag = Some(if resident_rows == m {
                format!("{}_resident", ctx.backend_tag())
            } else if resident_rows > 0 {
                format!("{}_hybrid({}/{})", ctx.backend_tag(), resident_rows, m)
            } else {
                format!("{}_stream", ctx.backend_tag())
            });
        }
    }

    // Includes device-native CG, which bypasses the host iteration loop.
    let max_iters_done = all_results.iter().map(|r| r.iters).max().unwrap_or(0);
    let mut backend_parts: Vec<String> = Vec::new();
    if let Some(gt) = gpu_backend_tag {
        backend_parts.push(gt);
    }
    for fb in fallback_backends {
        if !backend_parts.contains(&fb) {
            backend_parts.push(fb);
        }
    }
    let gpu_mode_tag = if !backend_parts.is_empty() {
        backend_parts.join("+")
    } else if resident_rows == m {
        format!("{}_resident", ctx.backend_tag())
    } else if resident_rows > 0 {
        format!("{}_hybrid({}/{})", ctx.backend_tag(), resident_rows, m)
    } else {
        format!("{}_stream", ctx.backend_tag())
    };
    let exec_meta = RrblupBatchExecMeta {
        backend: gpu_mode_tag.clone(),
        tasks: tasks.len(),
        planned_k,
        nystrom_wave_k: planned_k,
        preconditioner: if precond_active_count > 0 {
            "nystrom".to_string()
        } else {
            "identity".to_string()
        },
        precond_active_tasks: precond_active_count,
        effective_rank: precond_eff_rank_max,
        max_iters_done,
        gpu_completed_tasks,
        cpu_fallback_tasks,
        fallback_count,
        stop_reason: format_batch_stop_reason(
            &all_stop_reasons,
            &all_results.iter().map(|r| r.converged).collect::<Vec<_>>(),
        ),
        stop_reasons: all_stop_reasons,
        verified_fp32_rel_res: all_verified_fp32_rel_res,
        verified_fp64_rel_res: if any_fp64_verified {
            Some(all_verified_fp64_rel_res)
        } else {
            None
        },
        fp64_verify_mode: verify_fp64_mode.as_str().to_string(),
        fp64_verify_status: resolve_fp64_verify_status(
            verify_fp64_mode,
            any_fp64_verified,
            any_fp64_verify_failed,
        )
        .to_string(),
    };
    if stage_timing {
        let api_total = t_api.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        let precond_tag = if precond_active_count > 0 {
            format!(
                "nystrom({}/{},build={:.1}ms)",
                precond_active_count,
                tasks.len(),
                precond_secs * 1000.0
            )
        } else {
            "identity".to_string()
        };
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-PCG(dual-batch) api breakdown k={} chunk_k={} max_iter_done={} gpu_upload={:.3}s iter0_ss={:.3}s precond={} pcg_solve={:.3}s recover_beta={:.3}s api_total={:.3}s bed2bit_gpu={}",
            tasks.len(),
            planned_k,
            max_iters_done,
            upload_secs,
            iter0_ss_secs,
            precond_tag,
            pcg_solve_secs,
            recover_secs,
            api_total,
            gpu_mode_tag,
        ));
    }
    Ok((all_results, exec_meta))
}

type PyBatchSolveRow<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    f64,
    bool,
    usize,
    f64,
    usize,
    f64,
    f64,
    Bound<'py, PyArray1<f32>>,
    f64,
);

#[allow(clippy::too_many_arguments)]
fn rrblup_pcg_bed_batch_impl<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices_list: Vec<PyReadonlyArray1<'py, i64>>,
    y_train_list: Vec<PyReadonlyArray1<'py, f64>>,
    test_sample_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    train_pred_local_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    lambda_values: Vec<f64>,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    compute_trainvar: bool,
    packed_n_samples: usize,
    maf: PyReadonlyArray1<'py, f32>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    blas_threads: usize,
    return_beta_flags: Option<Vec<bool>>,
    scale_mode: RrblupScaleMode,
) -> PyResult<(Vec<PyBatchSolveRow<'py>>, Option<RrblupBatchExecMeta>)> {
    clear_last_rrblup_batch_exec_meta();
    let n_tasks = train_sample_indices_list.len();
    if n_tasks == 0 {
        return Ok((Vec::new(), None));
    }
    if y_train_list.len() != n_tasks
        || test_sample_indices_list.len() != n_tasks
        || train_pred_local_indices_list.len() != n_tasks
        || lambda_values.len() != n_tasks
        || return_beta_flags
            .as_ref()
            .is_some_and(|flags| flags.len() != n_tasks)
    {
        return Err(PyRuntimeError::new_err(
            "rrblup_pcg_bed_batch: task list lengths must match.",
        ));
    }
    if max_iter == 0 {
        return Err(PyRuntimeError::new_err("max_iter must be > 0"));
    }
    if !(tol.is_finite() && tol > 0.0) {
        return Err(PyRuntimeError::new_err("tol must be finite and > 0"));
    }
    if !(std_eps.is_finite() && std_eps > 0.0) {
        return Err(PyRuntimeError::new_err("std_eps must be finite and > 0"));
    }
    if packed_n_samples == 0 || prefix.trim().is_empty() {
        return Err(PyRuntimeError::new_err(
            "rrblup_pcg_bed_batch requires non-empty prefix and packed_n_samples > 0.",
        ));
    }

    let n_samples = packed_n_samples;
    let bytes_per_snp = n_samples.div_ceil(4);
    let maf_vec: Vec<f32> = match crate::stats_common::array_standard_slice(&maf) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&maf.as_array()),
    };
    let m = maf_vec.len();
    if m == 0 {
        return Err(PyRuntimeError::new_err(
            "rrblup_pcg_bed_batch received zero marker stats.",
        ));
    }
    let row_flip_vec: Vec<bool> = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip.as_array()),
    };
    if row_flip_vec.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_flip length mismatch: got {}, expected {m}",
            row_flip_vec.len()
        )));
    }
    let packed_row_indices = if let Some(rs_ro) = row_source_indices {
        let vec = parse_nonnegative_index_vec_i64(rs_ro.as_slice()?, "row_source_indices")
            .map_err(PyRuntimeError::new_err)?;
        if vec.len() != m {
            return Err(PyRuntimeError::new_err(format!(
                "row_source_indices length mismatch: got {}, expected {m}",
                vec.len()
            )));
        }
        Some(vec)
    } else {
        None
    };
    let row_mean_ext = row_mean.map(|ro| match crate::stats_common::array_standard_slice(&ro) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&ro.as_array()),
    });
    let row_inv_ext = row_inv_sd.map(|ro| match crate::stats_common::array_standard_slice(&ro) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&ro.as_array()),
    });

    let mut tasks = Vec::with_capacity(n_tasks);
    for i in 0..n_tasks {
        let lam = lambda_values[i];
        if !lam.is_finite() || lam < 0.0 {
            return Err(PyRuntimeError::new_err(format!(
                "lambda_values[{i}] must be finite and >= 0"
            )));
        }
        let train_idx = parse_index_vec_i64(
            train_sample_indices_list[i].as_slice()?,
            n_samples,
            "train_sample_indices",
        )?;
        if train_idx.is_empty() {
            return Err(PyRuntimeError::new_err(
                "train_sample_indices must not be empty.",
            ));
        }
        let y_vec_f64: Vec<f64> = match crate::stats_common::array_standard_slice(&y_train_list[i])
        {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&y_train_list[i].as_array()),
        };
        if y_vec_f64.len() != train_idx.len() {
            return Err(PyRuntimeError::new_err(format!(
                "y_train[{i}] length mismatch: got {}, expected {}",
                y_vec_f64.len(),
                train_idx.len()
            )));
        }
        if y_vec_f64.iter().any(|v| !v.is_finite()) {
            return Err(PyRuntimeError::new_err(
                "y_train contains non-finite values.",
            ));
        }
        let test_idx = if let Some(ref sidx) = test_sample_indices_list[i] {
            parse_index_vec_i64(sidx.as_slice()?, n_samples, "test_sample_indices")?
        } else {
            Vec::new()
        };
        let train_pred_pick = if let Some(ref lidx) = train_pred_local_indices_list[i] {
            Some(parse_index_vec_i64(
                lidx.as_slice()?,
                train_idx.len(),
                "train_pred_local_indices",
            )?)
        } else {
            None
        };
        let (y_mean, y_scale, y_center_f32) = center_and_rms_normalize_y(&y_vec_f64);
        let return_beta = return_beta_flags
            .as_ref()
            .map(|flags| flags[i])
            .unwrap_or(true);
        tasks.push(BatchPcgTask {
            train_idx,
            y_vec_f64,
            y_mean,
            y_scale,
            y_center_f32,
            test_idx,
            train_pred_pick,
            lambda_use: lam.max(1e-8) as f32,
            compute_trainvar,
            return_beta,
        });
    }

    let pool_owned = get_cached_pool(threads)?;
    let pool_ref = pool_owned.as_ref();
    let std_eps32 = std_eps.max(1e-12) as f32;
    let (row_mean_vec, row_inv_sd_vec, m_effective) = rrblup_subset_or_validate_stats(
        row_mean_ext,
        row_inv_ext,
        packed_row_indices.as_deref(),
        m,
        m,
        std_eps32,
        &maf_vec,
        pool_ref,
        scale_mode,
    )
    .map_err(PyRuntimeError::new_err)?;
    let row_step = block_rows.max(1).min(m.max(1));
    let tol_use = tol.max(1e-12);
    let stage_timing = env_truthy("JX_GS_PCG_STAGE_TIMING");
    let code4_lut = packed_byte_lut().code4;

    let (solved, exec_meta) = py
        .detach(move || {
            let blas_threads_effective = if blas_threads > 0 {
                blas_threads.max(1)
            } else {
                1usize
            };
            let _pcg_blas_guard = OpenBlasThreadGuard::enter(blas_threads_effective);
            rrblup_dual_fused_pcg_batch_solve_with_meta(
                prefix.as_str(),
                n_samples,
                bytes_per_snp,
                m,
                m_effective,
                &row_flip_vec,
                &row_mean_vec,
                &row_inv_sd_vec,
                packed_row_indices.as_deref(),
                row_step,
                tol_use,
                max_iter,
                &code4_lut,
                pool_ref,
                stage_timing,
                progress_callback.as_ref(),
                progress_every,
                &tasks,
            )
        })
        .map_err(map_err_string_to_py)?;
    set_last_rrblup_batch_exec_meta(exec_meta.clone());

    let mut out_py = Vec::with_capacity(solved.len());
    for res in solved {
        let n_pt = res.pred_train.len();
        let n_te = res.pred_test.len();
        let train_arr = Array2::from_shape_vec((n_pt, 1), res.pred_train)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to shape pred_train: {e}")))?;
        let test_arr = Array2::from_shape_vec((n_te, 1), res.pred_test)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to shape pred_test: {e}")))?;
        out_py.push((
            PyArray2::from_owned_array(py, train_arr),
            PyArray2::from_owned_array(py, test_arr),
            res.pve_trainvar,
            res.converged,
            res.iters,
            res.rel_res,
            m_effective,
            res.pve_lambda_vc,
            res.k_trace_mean,
            PyArray1::from_vec(py, res.beta),
            res.alpha_use,
        ));
    }
    Ok((out_py, Some(exec_meta)))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    train_sample_indices_list,
    y_train_list,
    test_sample_indices_list,
    train_pred_local_indices_list,
    lambda_values,
    tol=1e-4_f64,
    max_iter=300,
    block_rows=4096,
    std_eps=1e-12_f64,
    threads=0,
    progress_callback=None,
    progress_every=0,
    compute_trainvar=false,
    packed_n_samples=0,
    maf=None,
    row_flip=None,
    row_source_indices=None,
    row_mean=None,
    row_inv_sd=None,
    blas_threads=0,
    return_beta_flags=None
))]
#[allow(clippy::too_many_arguments)]
pub fn rrblup_pcg_bed_batch<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices_list: Vec<PyReadonlyArray1<'py, i64>>,
    y_train_list: Vec<PyReadonlyArray1<'py, f64>>,
    test_sample_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    train_pred_local_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    lambda_values: Vec<f64>,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    compute_trainvar: bool,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    blas_threads: usize,
    return_beta_flags: Option<Vec<bool>>,
) -> PyResult<Vec<PyBatchSolveRow<'py>>> {
    let maf = maf
        .ok_or_else(|| PyRuntimeError::new_err("rrblup_pcg_bed_batch requires `maf` argument."))?;
    let row_flip = row_flip.ok_or_else(|| {
        PyRuntimeError::new_err("rrblup_pcg_bed_batch requires `row_flip` argument.")
    })?;
    rrblup_pcg_bed_batch_impl(
        py,
        prefix,
        train_sample_indices_list,
        y_train_list,
        test_sample_indices_list,
        train_pred_local_indices_list,
        lambda_values,
        tol,
        max_iter,
        block_rows,
        std_eps,
        threads,
        progress_callback,
        progress_every,
        compute_trainvar,
        packed_n_samples,
        maf,
        row_flip,
        row_source_indices,
        row_mean,
        row_inv_sd,
        blas_threads,
        return_beta_flags,
        RrblupScaleMode::Standardized,
    )
    .map(|(outs, _)| outs)
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    train_sample_indices_list,
    y_train_list,
    test_sample_indices_list,
    train_pred_local_indices_list,
    lambda_values,
    tol=1e-4_f64,
    max_iter=300,
    block_rows=4096,
    std_eps=1e-12_f64,
    threads=0,
    progress_callback=None,
    progress_every=0,
    compute_trainvar=false,
    packed_n_samples=0,
    maf=None,
    row_flip=None,
    row_source_indices=None,
    row_mean=None,
    row_inv_sd=None,
    blas_threads=0,
    return_beta_flags=None
))]
#[allow(clippy::too_many_arguments)]
pub fn rrblup_pcg_bed_batch_with_meta<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices_list: Vec<PyReadonlyArray1<'py, i64>>,
    y_train_list: Vec<PyReadonlyArray1<'py, f64>>,
    test_sample_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    train_pred_local_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    lambda_values: Vec<f64>,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    compute_trainvar: bool,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    blas_threads: usize,
    return_beta_flags: Option<Vec<bool>>,
) -> PyResult<(Vec<PyBatchSolveRow<'py>>, Option<Py<PyDict>>)> {
    let maf = maf.ok_or_else(|| {
        PyRuntimeError::new_err("rrblup_pcg_bed_batch_with_meta requires `maf` argument.")
    })?;
    let row_flip = row_flip.ok_or_else(|| {
        PyRuntimeError::new_err("rrblup_pcg_bed_batch_with_meta requires `row_flip` argument.")
    })?;
    let (outs, meta_opt) = rrblup_pcg_bed_batch_impl(
        py,
        prefix,
        train_sample_indices_list,
        y_train_list,
        test_sample_indices_list,
        train_pred_local_indices_list,
        lambda_values,
        tol,
        max_iter,
        block_rows,
        std_eps,
        threads,
        progress_callback,
        progress_every,
        compute_trainvar,
        packed_n_samples,
        maf,
        row_flip,
        row_source_indices,
        row_mean,
        row_inv_sd,
        blas_threads,
        return_beta_flags,
        RrblupScaleMode::Standardized,
    )?;
    let meta_py = match meta_opt {
        Some(m) => Some(m.to_pydict(py)?),
        None => None,
    };
    Ok((outs, meta_py))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    train_sample_indices_list,
    y_train_list,
    test_sample_indices_list,
    train_pred_local_indices_list,
    lambda_values,
    tol=1e-4_f64,
    max_iter=300,
    block_rows=4096,
    std_eps=1e-12_f64,
    threads=0,
    progress_callback=None,
    progress_every=0,
    compute_trainvar=false,
    packed_n_samples=0,
    maf=None,
    row_flip=None,
    row_source_indices=None,
    blas_threads=0,
    return_beta_flags=None
))]
#[allow(clippy::too_many_arguments)]
pub fn rrblupc_pcg_bed_batch<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices_list: Vec<PyReadonlyArray1<'py, i64>>,
    y_train_list: Vec<PyReadonlyArray1<'py, f64>>,
    test_sample_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    train_pred_local_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    lambda_values: Vec<f64>,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    compute_trainvar: bool,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    blas_threads: usize,
    return_beta_flags: Option<Vec<bool>>,
) -> PyResult<Vec<PyBatchSolveRow<'py>>> {
    let maf = maf
        .ok_or_else(|| PyRuntimeError::new_err("rrblupc_pcg_bed_batch requires `maf` argument."))?;
    let row_flip = row_flip.ok_or_else(|| {
        PyRuntimeError::new_err("rrblupc_pcg_bed_batch requires `row_flip` argument.")
    })?;
    rrblup_pcg_bed_batch_impl(
        py,
        prefix,
        train_sample_indices_list,
        y_train_list,
        test_sample_indices_list,
        train_pred_local_indices_list,
        lambda_values,
        tol,
        max_iter,
        block_rows,
        std_eps,
        threads,
        progress_callback,
        progress_every,
        compute_trainvar,
        packed_n_samples,
        maf,
        row_flip,
        row_source_indices,
        None,
        None,
        blas_threads,
        return_beta_flags,
        RrblupScaleMode::Centered,
    )
    .map(|(outs, _)| outs)
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    train_sample_indices_list,
    y_train_list,
    test_sample_indices_list,
    train_pred_local_indices_list,
    lambda_values,
    tol=1e-4_f64,
    max_iter=300,
    block_rows=4096,
    std_eps=1e-12_f64,
    threads=0,
    progress_callback=None,
    progress_every=0,
    compute_trainvar=false,
    packed_n_samples=0,
    maf=None,
    row_flip=None,
    row_source_indices=None,
    blas_threads=0,
    return_beta_flags=None
))]
#[allow(clippy::too_many_arguments)]
pub fn rrblupc_pcg_bed_batch_with_meta<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices_list: Vec<PyReadonlyArray1<'py, i64>>,
    y_train_list: Vec<PyReadonlyArray1<'py, f64>>,
    test_sample_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    train_pred_local_indices_list: Vec<Option<PyReadonlyArray1<'py, i64>>>,
    lambda_values: Vec<f64>,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    compute_trainvar: bool,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    blas_threads: usize,
    return_beta_flags: Option<Vec<bool>>,
) -> PyResult<(Vec<PyBatchSolveRow<'py>>, Option<Py<PyDict>>)> {
    let maf = maf.ok_or_else(|| {
        PyRuntimeError::new_err("rrblupc_pcg_bed_batch_with_meta requires `maf` argument.")
    })?;
    let row_flip = row_flip.ok_or_else(|| {
        PyRuntimeError::new_err("rrblupc_pcg_bed_batch_with_meta requires `row_flip` argument.")
    })?;
    let (outs, meta_opt) = rrblup_pcg_bed_batch_impl(
        py,
        prefix,
        train_sample_indices_list,
        y_train_list,
        test_sample_indices_list,
        train_pred_local_indices_list,
        lambda_values,
        tol,
        max_iter,
        block_rows,
        std_eps,
        threads,
        progress_callback,
        progress_every,
        compute_trainvar,
        packed_n_samples,
        maf,
        row_flip,
        row_source_indices,
        None,
        None,
        blas_threads,
        return_beta_flags,
        RrblupScaleMode::Centered,
    )?;
    let meta_py = match meta_opt {
        Some(m) => Some(m.to_pydict(py)?),
        None => None,
    };
    Ok((outs, meta_py))
}

#[derive(Clone, Debug)]
struct RrblupBatchExecMeta {
    backend: String,
    tasks: usize,
    planned_k: usize,
    nystrom_wave_k: usize,
    preconditioner: String,
    precond_active_tasks: usize,
    effective_rank: usize,
    max_iters_done: usize,
    gpu_completed_tasks: usize,
    cpu_fallback_tasks: usize,
    fallback_count: usize,
    stop_reasons: Vec<String>,
    stop_reason: String,
    verified_fp32_rel_res: Vec<f64>,
    verified_fp64_rel_res: Option<Vec<f64>>,
    fp64_verify_mode: String,
    fp64_verify_status: String,
}

impl RrblupBatchExecMeta {
    fn empty() -> Self {
        Self {
            backend: "empty".to_string(),
            tasks: 0,
            planned_k: 0,
            nystrom_wave_k: 0,
            preconditioner: "identity".to_string(),
            precond_active_tasks: 0,
            effective_rank: 0,
            max_iters_done: 0,
            gpu_completed_tasks: 0,
            cpu_fallback_tasks: 0,
            fallback_count: 0,
            stop_reasons: Vec::new(),
            stop_reason: "converged".to_string(),
            verified_fp32_rel_res: Vec::new(),
            verified_fp64_rel_res: None,
            fp64_verify_mode: PcgVerifyFp64Mode::from_env().as_str().to_string(),
            fp64_verify_status: "not_applicable".to_string(),
        }
    }

    fn to_pydict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("backend", &self.backend)?;
        d.set_item("tasks", self.tasks)?;
        d.set_item("planned_k", self.planned_k)?;
        d.set_item("nystrom_wave_k", self.nystrom_wave_k)?;
        d.set_item("preconditioner", &self.preconditioner)?;
        d.set_item("precond_active_tasks", self.precond_active_tasks)?;
        d.set_item("effective_rank", self.effective_rank)?;
        d.set_item("max_iters_done", self.max_iters_done)?;
        d.set_item("gpu_completed_tasks", self.gpu_completed_tasks)?;
        d.set_item("cpu_fallback_tasks", self.cpu_fallback_tasks)?;
        d.set_item("fallback_count", self.fallback_count)?;
        d.set_item("stop_reasons", &self.stop_reasons)?;
        d.set_item("stop_reason", &self.stop_reason)?;
        d.set_item("verified_fp32_rel_res", &self.verified_fp32_rel_res)?;
        if let Some(ref fp64_res) = self.verified_fp64_rel_res {
            d.set_item("verified_fp64_rel_res", fp64_res)?;
        }
        d.set_item("fp64_verify_mode", &self.fp64_verify_mode)?;
        d.set_item("fp64_verify_status", &self.fp64_verify_status)?;
        Ok(d.unbind())
    }
}

thread_local! {
    static LAST_RRBLUP_BATCH_EXEC_META: std::cell::RefCell<Option<RrblupBatchExecMeta>> =
        const { std::cell::RefCell::new(None) };
}

fn clear_last_rrblup_batch_exec_meta() {
    LAST_RRBLUP_BATCH_EXEC_META.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

fn set_last_rrblup_batch_exec_meta(meta: RrblupBatchExecMeta) {
    LAST_RRBLUP_BATCH_EXEC_META.with(|cell| {
        *cell.borrow_mut() = Some(meta);
    });
}

#[pyfunction]
pub fn rrblup_pcg_bed_batch_last_meta(py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
    let meta_opt = LAST_RRBLUP_BATCH_EXEC_META.with(|cell| cell.borrow().clone());
    let Some(meta) = meta_opt else {
        return Ok(None);
    };
    Ok(Some(meta.to_pydict(py)?))
}

/// Build the rrBLUP standardized sample GRM from packed BED data using the
/// same per-marker means/scales as the marker-space operator. The dense
/// accumulation is performed through JanusX's selected Rust BLAS backend
struct PlannedGrmResidentCache {
    mat: crate::bed2bit_gpu::Bed2BitPackedMatrix,
    key: crate::bed2bit_gpu::SharedGpuResidentCacheKey,
    target_rows: usize,
    written_rows: usize,
    write_secs: f64,
}

impl PlannedGrmResidentCache {
    #[inline]
    fn write_chunk(
        &mut self,
        row_start: usize,
        cur_rows: usize,
        packed_slice: &[u8],
        bytes_per_snp: usize,
        rel_map: Option<&[usize]>,
        compact_buf: &mut Vec<u8>,
        stage_timing: bool,
    ) -> bool {
        if row_start >= self.target_rows {
            return true;
        }
        let write_rows = (self.target_rows - row_start).min(cur_rows);
        if write_rows == 0 {
            return true;
        }
        let t0 = stage_timing.then(Instant::now);
        let rel_sub = rel_map.map(|mp| &mp[..write_rows]);
        let Some(bytes) = compact_packed_chunk_for_gpu(
            packed_slice,
            bytes_per_snp,
            write_rows,
            rel_sub,
            0,
            compact_buf,
        ) else {
            return false;
        };
        let ok = self.mat.write_rows(row_start, write_rows, bytes).is_ok();
        if ok {
            self.written_rows = row_start + write_rows;
        }
        if let Some(ts) = t0 {
            self.write_secs += ts.elapsed().as_secs_f64();
        }
        ok
    }

    /// Publishes the completed resident matrix into the thread-local cache.
    /// MUST be called on the thread that entered `SharedGpuResidentCacheScope`.
    fn publish(self) -> usize {
        if self.written_rows == self.target_rows && self.target_rows > 0 {
            let rows = self.target_rows;
            crate::bed2bit_gpu::store_shared_gpu_resident(self.key, Arc::new(self.mat));
            rows
        } else {
            0
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_rrblup_grm_shared_resident_cache(
    ctx: &crate::bed2bit_gpu::Bed2BitGpuContext,
    source_fp: &str,
    resident_bed: Option<&Arc<crate::gload::ResidentPackedBed>>,
    row_indices: &[usize],
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    bytes_per_snp: usize,
    chunk_rows: usize,
    extra_gpu_peak: u64,
) -> Result<Option<PlannedGrmResidentCache>, String> {
    let m = row_indices.len();
    if m == 0 || bytes_per_snp == 0 {
        return Ok(None);
    }
    let allow_resident = !matches!(
        std::env::var("JX_BED2BIT_GPU_RESIDENT")
            .unwrap_or_else(|_| "1".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    );
    if !allow_resident
        || !crate::bed2bit_gpu::resident_cache_enabled()
        || !crate::bed2bit_gpu::has_active_shared_gpu_resident_cache_scope()
    {
        return Ok(None);
    }
    let padded_n = bytes_per_snp.saturating_mul(4);
    let backend_tag = ctx.backend_tag();
    // Evict stale cached GPU buffer before checking live free VRAM/HBM.
    clear_rrblup_gpu_resident_cache();
    let max_res_override = crate::bed2bit_gpu::resident_max_rows_override();
    let allow_partial =
        crate::bed2bit_gpu::partial_resident_enabled() && m > 1 && max_res_override != Some(0);
    let allow_full = max_res_override.map_or(true, |cap| cap >= m);
    let is_metal = backend_tag.eq_ignore_ascii_case("metal");
    if is_metal && allow_full {
        if let Some(res_bed) = resident_bed.filter(|rb| rb.packed_bed_page_aligned().is_some()) {
            let mut pcg_luts = Vec::new();
            crate::bed2bit_gpu::build_standardized_luts_f32(
                row_flip,
                row_mean,
                row_inv_sd,
                &mut pcg_luts,
            );
            let mat = ctx
                .create_packed_matrix_from_resident_nocopy(
                    res_bed,
                    bytes_per_snp,
                    Some(row_indices),
                    Some(&pcg_luts),
                    m,
                    padded_n,
                    extra_gpu_peak,
                )
                .map_err(|e| {
                    format!(
                        "rrBLUP GRM Metal -pg zero-copy shared resident cache failed (no copy fallback): {e}"
                    )
                })?;
            let key = crate::bed2bit_gpu::SharedGpuResidentCacheKey {
                backend_tag: backend_tag.to_string(),
                source_fingerprint: source_fp.to_string(),
                bytes_per_snp,
                padded_n,
                m_total: m,
                resident_rows: m,
                row_indices_digest: crate::bed2bit_gpu::digest_u64_pair_opt_usize(Some(
                    row_indices,
                )),
                luts_digest: crate::bed2bit_gpu::digest_u64_pair_f32(&pcg_luts),
            };
            crate::bed2bit_gpu::store_shared_gpu_resident(key, Arc::new(mat));
            return Ok(None);
        }
    }
    let full_packed_bytes = m.saturating_mul(bytes_per_snp);
    let full_res_bytes = (full_packed_bytes as u64).saturating_add((m as u64).saturating_mul(16));

    let mut target_rows = 0usize;
    if allow_full
        && ctx.can_hold_peak_bytes(full_res_bytes.saturating_add(extra_gpu_peak))
        && (!is_metal || ctx.can_hold_resident(full_packed_bytes, m))
    {
        target_rows = m;
    } else if allow_partial {
        let min_hybrid_rows = (m / 10)
            .max(chunk_rows.min(m.saturating_sub(1)))
            .min(max_res_override.unwrap_or(m))
            .max(1);
        let align_rows = if max_res_override.is_some() { 1 } else { 1024 };
        target_rows = crate::bed2bit_gpu::plan_partial_resident_rows(
            m,
            min_hybrid_rows,
            align_rows,
            max_res_override,
            |r| {
                let res_bytes =
                    (r as u64).saturating_mul((bytes_per_snp as u64).saturating_add(16));
                ctx.can_hold_peak_bytes(res_bytes.saturating_add(extra_gpu_peak))
            },
        )
        .unwrap_or(0);
    }
    if target_rows == 0 {
        return Ok(None);
    }

    let mut pcg_luts = Vec::new();
    crate::bed2bit_gpu::build_standardized_luts_f32(
        &row_flip[..target_rows],
        &row_mean[..target_rows],
        &row_inv_sd[..target_rows],
        &mut pcg_luts,
    );
    let Ok(mat) = ctx.create_packed_matrix_streaming(bytes_per_snp, &pcg_luts, target_rows, padded_n) else {
        return Ok(None);
    };
    if target_rows < m && !ctx.packed_matrix_is_device_resident(&mat) {
        return Ok(None);
    }
    let key = crate::bed2bit_gpu::SharedGpuResidentCacheKey {
        backend_tag: backend_tag.to_string(),
        source_fingerprint: source_fp.to_string(),
        bytes_per_snp,
        padded_n,
        m_total: m,
        resident_rows: target_rows,
        row_indices_digest: crate::bed2bit_gpu::digest_u64_pair_opt_usize(Some(
            &row_indices[..target_rows],
        )),
        luts_digest: crate::bed2bit_gpu::digest_u64_pair_f32(&pcg_luts),
    };
    Ok(Some(PlannedGrmResidentCache {
        mat,
        key,
        target_rows,
        written_rows: 0,
        write_secs: 0.0,
    }))
}

/// Builds the standardized rrBLUP GRM on GPU via `Bed2BitGrmAccum` (full-sample
/// lower-triangle SYRK followed by `sample_idx` slicing), while optionally
/// populating the thread-local `SharedGpuResidentCache` in the same BED read
/// pass using PCG's LUT semantics (`missing -> 0.0`) so subsequent rrBLUP-PCG
/// skips re-reading and uploading the packed BED.
#[allow(clippy::too_many_arguments)]
fn try_rrblup_standardized_grm_gpu(
    mut matrix: Option<&mut WindowedBedMatrix>,
    resident_packed: Option<&[u8]>,
    row_indices: &[usize],
    row_flip: &[bool],
    row_maf: &[f32],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    n_samples: usize,
    bytes_per_snp: usize,
    m_effective: usize,
    stage_timing: bool,
    force_enable: bool,
) -> Option<Vec<f64>> {
    let env_override = std::env::var("JX_RRBLUP_GRM_GPU").ok().and_then(|raw| {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => Some(true),
            "0" | "false" | "off" | "no" => Some(false),
            _ => None,
        }
    });
    if !force_enable && env_override == Some(false) {
        return None;
    }
    let m = row_indices.len();
    let n_out = sample_idx.len();
    if m == 0 || n_out == 0 || m_effective == 0 || n_samples == 0 || bytes_per_snp == 0 {
        return None;
    }
    // Full-sample GPU GRM + subset slice is only cost-effective when n_out >= 50% of n_samples.
    if (n_samples as u64) > (n_out as u64).saturating_mul(2) {
        return None;
    }
    let ctx = if force_enable {
        crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_forced_workload().ok()??
    } else {
        crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(m, n_samples, 1).ok()??
    };
    // On Apple Silicon Metal, CPU AMX SSYRK on the fold subset (~8.8s on CUBIC) beats
    // full-sample Metal MPS GRM (~15-16.7s), so Metal defaults to CPU GRM + cache fill
    // unless JX_RRBLUP_GRM_GPU=1 is explicitly requested. CUDA/Ascend default to GPU GRM.
    if !force_enable && env_override.is_none() && ctx.backend_tag() == "metal" {
        return None;
    }
    if !ctx.can_hold_grm_f32(n_samples) {
        return None;
    }

    let use_fp16 = std::env::var("JX_GRM_GPU_PREC")
        .ok()
        .map(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "fp16" | "f16" | "half"
            )
        })
        .unwrap_or(false);
    let flush_every = std::env::var("JX_GRM_GPU_FLUSH_EVERY")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(16usize);

    const MAX_PANEL_BYTES: u64 = 128 * 1024 * 1024;
    let n_aligned = ((n_samples as u64).saturating_add(31) & !31u64).max(32);
    let grm_out_bytes = n_aligned.saturating_mul(n_aligned).saturating_mul(4);
    let backend_tag = ctx.backend_tag();
    let grm_extra_peak_for_rows = |rows: usize| -> u64 {
        let rows_u64 = rows as u64;
        let panel_bytes = if backend_tag == "ascend" {
            let f32_p = rows_u64
                .saturating_mul(n_aligned)
                .saturating_mul(4)
                .min(MAX_PANEL_BYTES);
            let f16_p = if use_fp16 {
                rows_u64
                    .saturating_mul(n_aligned)
                    .saturating_mul(2)
                    .min(MAX_PANEL_BYTES / 2)
            } else {
                0
            };
            f32_p.saturating_add(f16_p)
        } else {
            let elem = if use_fp16 { 2u64 } else { 4u64 };
            rows_u64
                .saturating_mul(n_aligned)
                .saturating_mul(elem)
                .min(MAX_PANEL_BYTES)
        };
        let chunk_buf_bytes = rows_u64.saturating_mul((bytes_per_snp as u64).saturating_add(16));
        let workspace_bytes = 64u64 * 1024 * 1024;
        grm_out_bytes
            .saturating_add(panel_bytes)
            .saturating_add(chunk_buf_bytes)
            .saturating_add(workspace_bytes)
    };

    let budget_bytes = ctx.gpu_budget_bytes();
    let retained = ctx.current_staging_bytes();
    let min_chunk = 256usize.min(m).max(1);
    let max_chunk = std::env::var("JX_GRM_GPU_CHUNK_ROWS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(16_384usize)
        .min(32_768usize)
        .min(m)
        .max(min_chunk);
    if retained.saturating_add(grm_extra_peak_for_rows(min_chunk)) > budget_bytes {
        return None;
    }
    let mut chunk_rows = min_chunk;
    let mut lo = min_chunk;
    let mut hi = max_chunk;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let aligned = if mid > min_chunk { mid & !31usize } else { mid }.max(min_chunk);
        if retained.saturating_add(grm_extra_peak_for_rows(aligned)) <= budget_bytes {
            chunk_rows = aligned;
            if mid == hi {
                break;
            }
            lo = mid + 1;
        } else {
            if mid <= min_chunk {
                break;
            }
            hi = mid - 1;
        }
    }
    let grm_extra_peak = grm_extra_peak_for_rows(chunk_rows);

    let res_bed = matrix.as_deref().and_then(|mat| mat.resident_packed_bed());
    let mut planned_cache = matrix
        .as_deref()
        .and_then(|mat| mat.source_fingerprint().map(str::to_string))
        .and_then(|fp| {
            plan_rrblup_grm_shared_resident_cache(
                &ctx,
                &fp,
                res_bed.as_ref(),
                row_indices,
                row_flip,
                row_mean,
                row_inv_sd,
                bytes_per_snp,
                chunk_rows,
                grm_extra_peak,
            )
            .ok()
            .flatten()
        });

    let t_total = stage_timing.then(Instant::now);
    let mut accum =
        match ctx.create_grm_accum(n_samples, chunk_rows, bytes_per_snp, use_fp16, flush_every) {
            Ok(acc) => acc,
            Err(_) => return None,
        };

    let grm_full_len = n_samples.checked_mul(n_samples)?;
    let mut grm_full = vec![0.0_f64; grm_full_len];
    let mut rel_buf: Vec<usize> = Vec::with_capacity(chunk_rows);
    let mut compact_buf: Vec<u8> = Vec::new();
    let mut grm_chunk_luts: Vec<f32> = Vec::with_capacity(chunk_rows.saturating_mul(4));
    let mut read_secs = 0.0_f64;
    let mut push_secs = 0.0_f64;

    let mut st = 0usize;
    while st < m {
        let ed = fused_2bit_bounded_chunk_end(st, m, chunk_rows, bytes_per_snp, Some(row_indices));
        let cur_rows = ed - st;
        let t_read = stage_timing.then(Instant::now);
        let packed_for_gpu: &[u8] = if let Some(packed_flat) = resident_packed {
            compact_packed_chunk_for_gpu(
                packed_flat,
                bytes_per_snp,
                cur_rows,
                Some(&row_indices[st..ed]),
                0,
                &mut compact_buf,
            )?
        } else {
            let mat_ref = matrix.as_deref_mut()?;
            rel_buf.clear();
            let slice = mat_ref
                .prepare_source_rows(&row_indices[st..ed], &mut rel_buf)
                .ok()?;
            compact_packed_chunk_for_gpu(
                slice,
                bytes_per_snp,
                cur_rows,
                Some(rel_buf.as_slice()),
                0,
                &mut compact_buf,
            )?
        };
        if let Some(ts) = t_read {
            read_secs += ts.elapsed().as_secs_f64();
        }

        // Build GRM LUTs for this chunk preserving missing-code 01 = (max(2*maf, 0) - mean) * inv_sd.
        grm_chunk_luts.clear();
        for r in st..ed {
            let inv_sd = row_inv_sd[r];
            if inv_sd.is_finite() && inv_sd > 0.0_f32 {
                let mean = row_mean[r];
                let missing_mean = (2.0_f32 * row_maf[r]).max(0.0_f32);
                let v_miss = (missing_mean - mean) * inv_sd;
                if row_flip[r] {
                    grm_chunk_luts.extend_from_slice(&[
                        (2.0_f32 - mean) * inv_sd,
                        v_miss,
                        (1.0_f32 - mean) * inv_sd,
                        (0.0_f32 - mean) * inv_sd,
                    ]);
                } else {
                    grm_chunk_luts.extend_from_slice(&[
                        (0.0_f32 - mean) * inv_sd,
                        v_miss,
                        (1.0_f32 - mean) * inv_sd,
                        (2.0_f32 - mean) * inv_sd,
                    ]);
                }
            } else {
                grm_chunk_luts.extend_from_slice(&[0.0_f32; 4]);
            }
        }

        let t_push = stage_timing.then(Instant::now);
        if accum
            .push_chunk(packed_for_gpu, &grm_chunk_luts, cur_rows, &mut grm_full)
            .is_err()
        {
            return None;
        }
        if let Some(ts) = t_push {
            push_secs += ts.elapsed().as_secs_f64();
        }

        if let Some(ref mut pc) = planned_cache {
            if st < pc.target_rows {
                let t_rw = stage_timing.then(Instant::now);
                let write_rows = (pc.target_rows - st).min(cur_rows);
                let write_bytes = write_rows.saturating_mul(bytes_per_snp);
                if pc
                    .mat
                    .write_rows(st, write_rows, &packed_for_gpu[..write_bytes])
                    .is_ok()
                {
                    pc.written_rows = st + write_rows;
                    if let Some(ts) = t_rw {
                        pc.write_secs += ts.elapsed().as_secs_f64();
                    }
                } else {
                    planned_cache = None;
                }
            }
        }

        if check_ctrlc().is_err() {
            return None;
        }
        st = ed;
    }

    let t_fin = stage_timing.then(Instant::now);
    if accum.finish(&mut grm_full).is_err() {
        return None;
    }
    if let Some(ts) = t_fin {
        push_secs += ts.elapsed().as_secs_f64();
    }
    drop(accum);

    let res_write_secs = planned_cache
        .as_ref()
        .map(|pc| pc.write_secs)
        .unwrap_or(0.0);
    let res_written = planned_cache.map(|pc| pc.publish()).unwrap_or(0);

    // Slice & scale lower-triangle full-sample GRM into symmetric (n_out, n_out) output.
    let scale = 1.0_f64 / (m_effective as f64);
    let grm_out_len = n_out.checked_mul(n_out)?;
    let mut grm_out = vec![0.0_f64; grm_out_len];
    for i in 0..n_out {
        let si = sample_idx[i];
        for j in 0..=i {
            let sj = sample_idx[j];
            let hi = si.max(sj);
            let lo = si.min(sj);
            let v = grm_full[hi * n_samples + lo] * scale;
            grm_out[i * n_out + j] = v;
            grm_out[j * n_out + i] = v;
        }
    }

    if let Some(t0) = t_total {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "rrBLUP-GRM(gpu) backend={} n_full={} n_out={} m={} m_eff={} prec={} chunk={} read={:.3}s grm_push={:.3}s res_write={:.3}s (rows={}/{}) total={:.3}s",
            backend_tag,
            n_samples,
            n_out,
            m,
            m_effective,
            if use_fp16 { "fp16" } else { "fp32" },
            chunk_rows,
            read_secs,
            push_secs,
            res_write_secs,
            res_written,
            m,
            t0.elapsed().as_secs_f64()
        ));
    }
    Some(grm_out)
}

/// (Accelerate on macOS, OpenBLAS where available elsewhere).
#[pyfunction]
#[pyo3(signature = (
    row_indices,
    row_flip,
    row_maf,
    row_mean,
    row_inv_sd,
    sample_indices,
    n_samples,
    prefix=None,
    packed=None,
    block_rows=4096,
    threads=0,
    blas_threads=0
))]
pub fn rrblup_standardized_grm_from_source<'py>(
    py: Python<'py>,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    row_mean: PyReadonlyArray1<'py, f32>,
    row_inv_sd: PyReadonlyArray1<'py, f32>,
    sample_indices: PyReadonlyArray1<'py, i64>,
    n_samples: usize,
    prefix: Option<String>,
    packed: Option<PyReadonlyArray2<'py, u8>>,
    block_rows: usize,
    threads: usize,
    blas_threads: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("n_samples must be > 0."));
    }
    if prefix.as_deref().map(str::trim).unwrap_or("").is_empty() == packed.is_none() {
        return Err(PyRuntimeError::new_err(
            "Provide exactly one of `prefix` or `packed` to build the rrBLUP GRM.",
        ));
    }

    let row_indices_vec = parse_nonnegative_index_vec_i64(row_indices.as_slice()?, "row_indices")
        .map_err(PyRuntimeError::new_err)?;
    if row_indices_vec.is_empty() {
        return Err(PyRuntimeError::new_err("row_indices must not be empty."));
    }
    let to_vec_f32 = |values: &PyReadonlyArray1<'py, f32>| -> Vec<f32> {
        match crate::stats_common::array_standard_slice(values) {
            Ok(slice) => slice.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&values.as_array()),
        }
    };
    let row_flip_vec = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(slice) => slice.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip.as_array()),
    };
    let row_maf_vec = to_vec_f32(&row_maf);
    let row_mean_vec = to_vec_f32(&row_mean);
    let row_inv_sd_vec = to_vec_f32(&row_inv_sd);
    let m = row_indices_vec.len();
    if row_flip_vec.len() != m
        || row_maf_vec.len() != m
        || row_mean_vec.len() != m
        || row_inv_sd_vec.len() != m
    {
        return Err(PyRuntimeError::new_err(format!(
            "rrBLUP GRM row metadata length mismatch: indices={m}, flip={}, maf={}, mean={}, inv_sd={}",
            row_flip_vec.len(),
            row_maf_vec.len(),
            row_mean_vec.len(),
            row_inv_sd_vec.len(),
        )));
    }
    let sample_idx = parse_index_vec_i64(sample_indices.as_slice()?, n_samples, "sample_indices")?;
    if sample_idx.is_empty() {
        return Err(PyRuntimeError::new_err("sample_indices must not be empty."));
    }

    let packed_ro = packed;
    let mut packed_bytes_per_row = n_samples.div_ceil(4);
    let resident_packed: Option<Cow<[u8]>> = if let Some(packed_view) = packed_ro.as_ref() {
        let arr = packed_view.as_array();
        if arr.ndim() != 2 {
            return Err(PyRuntimeError::new_err(
                "packed BED payload must be 2D (m, bytes_per_snp).",
            ));
        }
        packed_bytes_per_row = arr.shape()[1];
        if packed_bytes_per_row != n_samples.div_ceil(4) {
            return Err(PyRuntimeError::new_err(format!(
                "packed BED row width mismatch: got {packed_bytes_per_row}, expected {}.",
                n_samples.div_ceil(4),
            )));
        }
        if row_indices_vec.iter().any(|&i| i >= arr.shape()[0]) {
            return Err(PyRuntimeError::new_err(
                "row_indices contain an index outside the packed BED payload.",
            ));
        }
        Some(
            match crate::stats_common::array_standard_slice(packed_view) {
                Ok(slice) => Cow::Borrowed(slice),
                Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&arr)),
            },
        )
    } else {
        None
    };

    let source_prefix = prefix.unwrap_or_default();
    let effective_rows: Vec<usize> = row_inv_sd_vec
        .iter()
        .enumerate()
        .filter_map(|(i, &inv)| {
            if inv.is_finite() && inv > 0.0 {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    let m_effective = effective_rows.len();
    if m_effective == 0 {
        return Err(PyRuntimeError::new_err(
            "rrBLUP GRM build found zero effective markers.",
        ));
    }
    let row_step = block_rows.max(1).min(m_effective);
    let n_out = sample_idx.len();
    let blas_threads_use = if blas_threads > 0 {
        blas_threads
    } else if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    };

    let force_f64_grm = env_truthy("JX_RRBLUP_GRM_F64");
    let grm_vec = py
        .detach(move || -> Result<Vec<f64>, String> {
            let mut matrix = if resident_packed.is_none() {
                let window_mb = rrblup_stream_window_mb(n_samples, row_step).max(64);
                let matrix = WindowedBedMatrix::open_pread(&source_prefix, window_mb)?;
                if matrix.n_samples_full() != n_samples {
                    return Err(format!(
                        "rrBLUP GRM sample count mismatch: BED has {}, metadata says {n_samples}.",
                        matrix.n_samples_full()
                    ));
                }
                if row_indices_vec.iter().any(|&i| i >= matrix.n_source_snps()) {
                    return Err("row_indices contain an index outside the BED input.".to_string());
                }
                Some(matrix)
            } else {
                None
            };
            let stage_timing =
                env_truthy("JX_GS_PCG_STAGE_TIMING") || env_truthy("JX_GS_DEBUG_STAGE");
            if !force_f64_grm {
                if let Some(gpu_grm) = try_rrblup_standardized_grm_gpu(
                    matrix.as_mut(),
                    resident_packed.as_deref(),
                    row_indices_vec.as_slice(),
                    row_flip_vec.as_slice(),
                    row_maf_vec.as_slice(),
                    row_mean_vec.as_slice(),
                    row_inv_sd_vec.as_slice(),
                    sample_idx.as_slice(),
                    n_samples,
                    packed_bytes_per_row,
                    m_effective,
                    stage_timing,
                    false,
                ) {
                    return Ok(gpu_grm);
                }
            }

            // Piggyback SharedGpuResidentCache population onto the CPU GRM read pass when all
            // `m` metadata rows are active in order (`m_effective == m`) and a cache scope is
            // active, so subsequent rrBLUP-PCG skips re-reading and uploading the packed BED.
            let cpu_t0 = stage_timing.then(Instant::now);
            let mut cpu_planned_cache = if m_effective == m {
                if let Some(fp) = matrix
                    .as_ref()
                    .and_then(|mat| mat.source_fingerprint().map(str::to_string))
                {
                    let padded_n = packed_bytes_per_row.saturating_mul(4);
                    if let Some(ctx) = crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(
                        m, padded_n, 1,
                    )? {
                        let (_, ztz_scratch) =
                            ctx.rsvd_gpu_scratch_peaks(0, row_step.min(m), padded_n, 1, true);
                        let res_bed = matrix.as_ref().and_then(|mat| mat.resident_packed_bed());
                        plan_rrblup_grm_shared_resident_cache(
                            &ctx,
                            &fp,
                            res_bed.as_ref(),
                            row_indices_vec.as_slice(),
                            row_flip_vec.as_slice(),
                            row_mean_vec.as_slice(),
                            row_inv_sd_vec.as_slice(),
                            packed_bytes_per_row,
                            row_step,
                            ztz_scratch,
                        )?
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let mut cpu_res_compact_buf: Vec<u8> = Vec::new();

            let pool_owned = get_cached_pool(threads).map_err(|e| e.to_string())?;
            let pool = pool_owned.as_ref();
            let _blas_guard = BlasThreadGuard::enter(blas_threads_use);
            let n = n_out;
            let grm_len = n
                .checked_mul(n)
                .ok_or_else(|| "rrBLUP GRM dimensions overflow address space.".to_string())?;
            let block_len = row_step
                .checked_mul(n)
                .ok_or_else(|| "rrBLUP GRM block dimensions overflow address space.".to_string())?;
            let mut grm = vec![0.0_f64; grm_len];
            let full_sample_fast = is_identity_indices(sample_idx.as_slice(), n_samples);

            if force_f64_grm {
                let mut block = vec![0.0_f64; block_len];
                let mut source_rows = Vec::with_capacity(row_step);
                let mut relative_rows = Vec::with_capacity(row_step);
                for start in (0..m_effective).step_by(row_step) {
                    let end = (start + row_step).min(m_effective);
                    let cur_rows = end - start;
                    source_rows.clear();
                    source_rows.extend(
                        effective_rows[start..end]
                            .iter()
                            .map(|&meta_idx| row_indices_vec[meta_idx]),
                    );
                    relative_rows.clear();
                    let packed_slice = if let Some(resident) = resident_packed.as_ref() {
                        relative_rows.extend_from_slice(source_rows.as_slice());
                        resident.as_ref()
                    } else {
                        matrix
                            .as_mut()
                            .expect("streamed BED matrix was initialized")
                            .prepare_source_rows(source_rows.as_slice(), &mut relative_rows)?
                    };
                    if let Some(ref mut pc) = cpu_planned_cache {
                        if !pc.write_chunk(
                            start,
                            cur_rows,
                            packed_slice,
                            packed_bytes_per_row,
                            Some(relative_rows.as_slice()),
                            &mut cpu_res_compact_buf,
                            stage_timing,
                        ) {
                            cpu_planned_cache = None;
                        }
                    }
                    let block_slice = &mut block[..cur_rows * n];
                    decode_rrblup_grm_block_f64(
                        packed_slice,
                        packed_bytes_per_row,
                        n_samples,
                        relative_rows.as_slice(),
                        &effective_rows[start..end],
                        row_flip_vec.as_slice(),
                        row_maf_vec.as_slice(),
                        row_mean_vec.as_slice(),
                        row_inv_sd_vec.as_slice(),
                        sample_idx.as_slice(),
                        block_slice,
                        pool,
                    )?;
                    accumulate_rrblup_grm_syrk(block_slice, cur_rows, n, grm.as_mut_slice());
                    check_ctrlc().map_err(|e| e.to_string())?;
                }
            } else {
                // Fast mixed-precision path: decode into f32 + cblas_ssyrk (AMX/SIMD)
                // per block, then accumulate upper triangle into f64. Overlap I/O+decode
                // (and optional GPU resident cache copy) with BLAS SSYRK via double-buffering.
                let mut tmp_f32 = vec![0.0_f32; grm_len];
                let use_double_buffer = m_effective > row_step;
                if use_double_buffer {
                    struct GrmF32BlockBuf {
                        cur_rows: usize,
                        block: Vec<f32>,
                    }
                    let pool_bg = pool.cloned();
                    let mut next_start = 0usize;
                    let mut source_rows = Vec::with_capacity(row_step);
                    let mut relative_rows = Vec::with_capacity(row_step);
                    let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
                    let producer_err_bg = Arc::clone(&producer_err);
                    run_double_buffer(
                        2usize,
                        || GrmF32BlockBuf {
                            cur_rows: 0,
                            block: vec![0.0_f32; block_len],
                        },
                        |buf| {
                            if next_start >= m_effective {
                                return false;
                            }
                            let start = next_start;
                            let end = (start + row_step).min(m_effective);
                            let cur_rows = end - start;
                            source_rows.clear();
                            source_rows.extend(
                                effective_rows[start..end]
                                    .iter()
                                    .map(|&meta_idx| row_indices_vec[meta_idx]),
                            );
                            relative_rows.clear();
                            let packed_res: Result<&[u8], String> = if let Some(resident) =
                                resident_packed.as_ref()
                            {
                                relative_rows.extend_from_slice(source_rows.as_slice());
                                Ok(resident.as_ref())
                            } else {
                                matrix
                                    .as_mut()
                                    .expect("streamed BED matrix was initialized")
                                    .prepare_source_rows(source_rows.as_slice(), &mut relative_rows)
                            };
                            match packed_res.and_then(|packed_slice| {
                                if let Some(ref mut pc) = cpu_planned_cache {
                                    if !pc.write_chunk(
                                        start,
                                        cur_rows,
                                        packed_slice,
                                        packed_bytes_per_row,
                                        Some(relative_rows.as_slice()),
                                        &mut cpu_res_compact_buf,
                                        stage_timing,
                                    ) {
                                        cpu_planned_cache = None;
                                    }
                                }
                                decode_rrblup_grm_block_f32(
                                    packed_slice,
                                    packed_bytes_per_row,
                                    n_samples,
                                    relative_rows.as_slice(),
                                    &effective_rows[start..end],
                                    row_flip_vec.as_slice(),
                                    row_maf_vec.as_slice(),
                                    row_mean_vec.as_slice(),
                                    row_inv_sd_vec.as_slice(),
                                    sample_idx.as_slice(),
                                    full_sample_fast,
                                    &mut buf.block[..cur_rows * n],
                                    pool_bg.as_ref(),
                                )
                            }) {
                                Ok(()) => {
                                    buf.cur_rows = cur_rows;
                                    next_start = end;
                                    next_start < m_effective
                                }
                                Err(err) => {
                                    if let Ok(mut slot) = producer_err_bg.lock() {
                                        *slot = Some(err);
                                    }
                                    buf.cur_rows = 0;
                                    next_start = m_effective;
                                    false
                                }
                            }
                        },
                        |buf| {
                            if let Ok(slot) = producer_err.lock() {
                                if let Some(err) = slot.as_ref() {
                                    return Err(err.clone());
                                }
                            }
                            if buf.cur_rows == 0 {
                                return Ok(());
                            }
                            accumulate_rrblup_grm_ssyrk_f32_to_f64(
                                &buf.block[..buf.cur_rows * n],
                                buf.cur_rows,
                                n,
                                tmp_f32.as_mut_slice(),
                                grm.as_mut_slice(),
                            );
                            check_ctrlc().map_err(|e| e.to_string())?;
                            Ok::<(), String>(())
                        },
                    )?;
                    if let Some(err) = producer_err.lock().ok().and_then(|slot| slot.clone()) {
                        return Err(err);
                    }
                } else {
                    let mut block = vec![0.0_f32; block_len];
                    let mut source_rows = Vec::with_capacity(row_step);
                    let mut relative_rows = Vec::with_capacity(row_step);
                    for start in (0..m_effective).step_by(row_step) {
                        let end = (start + row_step).min(m_effective);
                        let cur_rows = end - start;
                        source_rows.clear();
                        source_rows.extend(
                            effective_rows[start..end]
                                .iter()
                                .map(|&meta_idx| row_indices_vec[meta_idx]),
                        );
                        relative_rows.clear();
                        let packed_slice = if let Some(resident) = resident_packed.as_ref() {
                            relative_rows.extend_from_slice(source_rows.as_slice());
                            resident.as_ref()
                        } else {
                            matrix
                                .as_mut()
                                .expect("streamed BED matrix was initialized")
                                .prepare_source_rows(source_rows.as_slice(), &mut relative_rows)?
                        };
                        if let Some(ref mut pc) = cpu_planned_cache {
                            if !pc.write_chunk(
                                start,
                                cur_rows,
                                packed_slice,
                                packed_bytes_per_row,
                                Some(relative_rows.as_slice()),
                                &mut cpu_res_compact_buf,
                                stage_timing,
                            ) {
                                cpu_planned_cache = None;
                            }
                        }
                        let block_slice = &mut block[..cur_rows * n];
                        decode_rrblup_grm_block_f32(
                            packed_slice,
                            packed_bytes_per_row,
                            n_samples,
                            relative_rows.as_slice(),
                            &effective_rows[start..end],
                            row_flip_vec.as_slice(),
                            row_maf_vec.as_slice(),
                            row_mean_vec.as_slice(),
                            row_inv_sd_vec.as_slice(),
                            sample_idx.as_slice(),
                            full_sample_fast,
                            block_slice,
                            pool,
                        )?;
                        accumulate_rrblup_grm_ssyrk_f32_to_f64(
                            block_slice,
                            cur_rows,
                            n,
                            tmp_f32.as_mut_slice(),
                            grm.as_mut_slice(),
                        );
                        check_ctrlc().map_err(|e| e.to_string())?;
                    }
                }
            }

            // Publish the shared GPU-resident matrix on the calling thread (owner of scope).
            let res_write_secs = cpu_planned_cache
                .as_ref()
                .map(|pc| pc.write_secs)
                .unwrap_or(0.0);
            let res_written = cpu_planned_cache.map(|pc| pc.publish()).unwrap_or(0);

            scale_and_mirror_rrblup_grm(&mut grm, n, 1.0_f64 / m_effective as f64);
            if let Some(t0) = cpu_t0 {
                crate::bed2bit_gpu::emit_native_notice("info", &format!(
                    "rrBLUP-GRM(cpu) n_full={} n_out={} m={} m_eff={} res_write={:.3}s (rows={}/{}) total={:.3}s",
                    n_samples,
                    n_out,
                    m,
                    m_effective,
                    res_write_secs,
                    res_written,
                    m,
                    t0.elapsed().as_secs_f64()
                ));
            }
            Ok(grm)
        })
        .map_err(map_err_string_to_py)?;

    let n = n_out;
    let grm_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((n, n), grm_vec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    Ok(grm_arr)
}

#[allow(clippy::too_many_arguments)]
fn decode_rrblup_grm_block_f64(
    packed: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    relative_rows: &[usize],
    metadata_rows: &[usize],
    row_flip: &[bool],
    row_maf: &[f32],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    out: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    let n_out = sample_idx.len();
    let n_rows = relative_rows.len();
    if n_out == 0 || n_rows == 0 {
        return Ok(());
    }
    if metadata_rows.len() != n_rows || out.len() != n_rows.saturating_mul(n_out) {
        return Err("rrBLUP GRM decoded block dimensions are inconsistent.".to_string());
    }
    if bytes_per_snp < n_samples.div_ceil(4)
        || relative_rows
            .iter()
            .any(|&row| row >= packed.len().saturating_div(bytes_per_snp.max(1)))
    {
        return Err("rrBLUP GRM BED row storage is truncated.".to_string());
    }

    let mut decode = || {
        out.par_chunks_mut(n_out)
            .enumerate()
            .for_each(|(local_row, output)| {
                let meta = metadata_rows[local_row];
                let packed_row = relative_rows[local_row];
                let row = &packed[packed_row * bytes_per_snp..(packed_row + 1) * bytes_per_snp];
                let mean = row_mean[meta];
                let inv_sd = row_inv_sd[meta];
                let missing_mean = (2.0_f32 * row_maf[meta]).max(0.0_f32);
                let flip = row_flip[meta];
                let value_lut = if flip {
                    [
                        (2.0_f32 - mean) * inv_sd,
                        (missing_mean - mean) * inv_sd,
                        (1.0_f32 - mean) * inv_sd,
                        (0.0_f32 - mean) * inv_sd,
                    ]
                } else {
                    [
                        (0.0_f32 - mean) * inv_sd,
                        (missing_mean - mean) * inv_sd,
                        (1.0_f32 - mean) * inv_sd,
                        (2.0_f32 - mean) * inv_sd,
                    ]
                };
                for (dst, &sample) in output.iter_mut().zip(sample_idx.iter()) {
                    let byte = row[sample >> 2];
                    let code = ((byte >> ((sample & 3) * 2)) & 0b11) as usize;
                    *dst = value_lut[code] as f64;
                }
            });
    };
    if let Some(tp) = pool {
        tp.install(decode);
    } else {
        decode();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_rrblup_grm_block_f32(
    packed: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    relative_rows: &[usize],
    metadata_rows: &[usize],
    row_flip: &[bool],
    row_maf: &[f32],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    out: &mut [f32],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    let n_out = sample_idx.len();
    let n_rows = relative_rows.len();
    if n_out == 0 || n_rows == 0 {
        return Ok(());
    }
    if metadata_rows.len() != n_rows || out.len() != n_rows.saturating_mul(n_out) {
        return Err("rrBLUP GRM decoded block dimensions are inconsistent.".to_string());
    }
    if bytes_per_snp < n_samples.div_ceil(4)
        || relative_rows
            .iter()
            .any(|&row| row >= packed.len().saturating_div(bytes_per_snp.max(1)))
    {
        return Err("rrBLUP GRM BED row storage is truncated.".to_string());
    }

    let mut decode = || {
        out.par_chunks_mut(n_out)
            .enumerate()
            .for_each(|(local_row, output)| {
                let meta = metadata_rows[local_row];
                let packed_row = relative_rows[local_row];
                let row = &packed[packed_row * bytes_per_snp..(packed_row + 1) * bytes_per_snp];
                let mean = row_mean[meta];
                let inv_sd = row_inv_sd[meta];
                let missing_mean = (2.0_f32 * row_maf[meta]).max(0.0_f32);
                let flip = row_flip[meta];
                let value_lut = if flip {
                    [
                        (2.0_f32 - mean) * inv_sd,
                        (missing_mean - mean) * inv_sd,
                        (1.0_f32 - mean) * inv_sd,
                        (0.0_f32 - mean) * inv_sd,
                    ]
                } else {
                    [
                        (0.0_f32 - mean) * inv_sd,
                        (missing_mean - mean) * inv_sd,
                        (1.0_f32 - mean) * inv_sd,
                        (2.0_f32 - mean) * inv_sd,
                    ]
                };
                if full_sample_fast {
                    let full_bytes = n_out >> 2;
                    let rem = n_out & 3;
                    for b in 0..full_bytes {
                        let byte = row[b] as usize;
                        let base = b << 2;
                        output[base] = value_lut[byte & 3];
                        output[base + 1] = value_lut[(byte >> 2) & 3];
                        output[base + 2] = value_lut[(byte >> 4) & 3];
                        output[base + 3] = value_lut[byte >> 6];
                    }
                    if rem > 0 {
                        let byte = row[full_bytes] as usize;
                        let base = full_bytes << 2;
                        for k in 0..rem {
                            output[base + k] = value_lut[(byte >> (k * 2)) & 3];
                        }
                    }
                } else {
                    for (dst, &sample) in output.iter_mut().zip(sample_idx.iter()) {
                        let byte = row[sample >> 2];
                        let code = ((byte >> ((sample & 3) * 2)) & 0b11) as usize;
                        *dst = value_lut[code];
                    }
                }
            });
    };
    if let Some(tp) = pool {
        tp.install(decode);
    } else {
        decode();
    }
    Ok(())
}

#[inline]
fn accumulate_rrblup_grm_ssyrk_f32_to_f64(
    block: &[f32],
    block_rows: usize,
    n_samples: usize,
    tmp_f32: &mut [f32],
    grm: &mut [f64],
) {
    debug_assert_eq!(tmp_f32.len(), n_samples.saturating_mul(n_samples));
    debug_assert_eq!(grm.len(), n_samples.saturating_mul(n_samples));
    unsafe {
        cblas_ssyrk_dispatch(
            CBLAS_COL_MAJOR,
            CBLAS_UPPER,
            CBLAS_NO_TRANS,
            n_samples as CblasInt,
            block_rows as CblasInt,
            1.0_f32,
            block.as_ptr(),
            n_samples as CblasInt,
            0.0_f32,
            tmp_f32.as_mut_ptr(),
            n_samples as CblasInt,
        );
    }
    for col in 0..n_samples {
        let col_off = col * n_samples;
        for row in 0..=col {
            let idx = col_off + row;
            grm[idx] += tmp_f32[idx] as f64;
        }
    }
}

#[inline]
fn accumulate_rrblup_grm_syrk(block: &[f64], block_rows: usize, n_samples: usize, grm: &mut [f64]) {
    unsafe {
        cblas_dsyrk_dispatch(
            CBLAS_COL_MAJOR,
            CBLAS_UPPER,
            CBLAS_NO_TRANS,
            n_samples as CblasInt,
            block_rows as CblasInt,
            1.0_f64,
            block.as_ptr(),
            n_samples as CblasInt,
            1.0_f64,
            grm.as_mut_ptr(),
            n_samples as CblasInt,
        );
    }
}

#[inline]
fn scale_and_mirror_rrblup_grm(grm: &mut [f64], n: usize, scale: f64) {
    debug_assert_eq!(grm.len(), n.saturating_mul(n));
    // DSYRK wrote the upper triangle in column-major view, which is the lower
    // triangle of this row-major buffer. Mirror it without a dense temporary.
    for col in 0..n {
        grm[col * n + col] *= scale;
        for row in 0..col {
            let lower_idx = col * n + row;
            let upper_idx = row * n + col;
            let value = grm[lower_idx] * scale;
            grm[lower_idx] = value;
            grm[upper_idx] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bed2bit_gpu::{digest_u64_pair_f32, digest_u64_pair_opt_usize};

    fn make_xtmul_inputs(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
        let mut block = vec![0.0_f32; rows.saturating_mul(cols)];
        for r in 0..rows {
            let row_off = r * cols;
            let row_bias = (((r * 17 + 11) % 97) as f32 - 48.0_f32) * 0.0035_f32;
            for c in 0..cols {
                let val = (((c * 13 + r * 7 + 19) % 251) as f32 - 125.0_f32) * 0.002_f32;
                block[row_off + c] = val + row_bias;
            }
        }
        let mut weights = vec![0.0_f32; rows];
        for (r, w) in weights.iter_mut().enumerate() {
            *w = (((r * 29 + 5) % 113) as f32 - 56.0_f32) * 0.015_f32;
        }
        (block, weights)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn pcg_prepare_rhs_diag_parallel_matches_serial() {
        let rows = 257usize;
        let cols = 1536usize;
        let lambda_use = 0.37_f32;
        let (block, weights) = make_xtmul_inputs(rows, cols);
        let dot_blk: Vec<f32> = (0..rows)
            .map(|r| {
                let row = &block[r * cols..(r + 1) * cols];
                row.iter()
                    .zip(weights.iter().cycle())
                    .map(|(a, w)| *a * *w)
                    .sum::<f32>()
            })
            .collect();

        let mut b_serial = vec![0.0_f32; rows];
        let mut diag_serial = vec![0.0_f32; rows];
        let mut mean_serial = vec![0.0_f32; rows];
        let ss_serial = row_major_block_prepare_rhs_diag_f32(
            &block,
            rows,
            cols,
            &dot_blk,
            lambda_use,
            &mut b_serial,
            &mut diag_serial,
            &mut mean_serial,
            None,
        );

        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .expect("build rayon pool"),
        );
        let mut b_parallel = vec![0.0_f32; rows];
        let mut diag_parallel = vec![0.0_f32; rows];
        let mut mean_parallel = vec![0.0_f32; rows];
        let ss_parallel = row_major_block_prepare_rhs_diag_f32(
            &block,
            rows,
            cols,
            &dot_blk,
            lambda_use,
            &mut b_parallel,
            &mut diag_parallel,
            &mut mean_parallel,
            Some(&pool),
        );

        assert!((ss_serial - ss_parallel).abs() <= 1e-6_f64 * ss_serial.abs().max(1.0));
        assert!(max_abs_diff(&b_serial, &b_parallel) <= 1e-6_f32);
        assert!(max_abs_diff(&diag_serial, &diag_parallel) <= 1e-6_f32);
        assert!(max_abs_diff(&mean_serial, &mean_parallel) <= 1e-6_f32);
    }

    #[test]
    fn rrblup_grm_block_preserves_flip_missing_and_empirical_stats() {
        // PLINK two-bit order for four samples: 0, missing, 1, 2.
        let packed = [0b11_10_01_00_u8];
        let mut decoded = [0.0_f64; 4];
        decode_rrblup_grm_block_f64(
            &packed,
            1,
            4,
            &[0],
            &[0],
            &[true],
            &[0.25],
            &[0.5],
            &[2.0],
            &[0, 1, 2, 3],
            &mut decoded,
            None,
        )
        .expect("decode standardized row");
        assert_eq!(decoded, [3.0, 0.0, 1.0, -1.0]);
    }

    #[test]
    fn rrblup_grm_syrk_accumulates_and_mirrors_in_place() {
        // Three marker rows by two samples. The row-major buffer can be viewed
        // as a column-major 2x3 matrix, so DSYRK forms X'X directly.
        let block = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut grm = [0.0_f64; 4];
        accumulate_rrblup_grm_syrk(&block, 3, 2, &mut grm);
        scale_and_mirror_rrblup_grm(&mut grm, 2, 1.0 / 3.0);
        let expected = [35.0 / 3.0, 44.0 / 3.0, 44.0 / 3.0, 56.0 / 3.0];
        for (observed, expected) in grm.iter().zip(expected) {
            assert!((observed - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn rrblup_parallel_row_standardization_supports_standardized_and_centered() {
        let maf = [0.0_f32, 0.25_f32, 0.5_f32];
        let (mean_std, inv_std, eff_std) = rrblup_parallel_row_standardization(
            &maf,
            1e-12_f32,
            None,
            RrblupScaleMode::Standardized,
        );
        let (mean_cen, inv_cen, eff_cen) =
            rrblup_parallel_row_standardization(&maf, 1e-12_f32, None, RrblupScaleMode::Centered);
        assert_eq!(eff_std, 2);
        assert_eq!(eff_cen, 2);
        assert_eq!(mean_std, [0.0_f32, 0.5_f32, 1.0_f32]);
        assert_eq!(mean_cen, mean_std);
        assert_eq!(inv_std[0], 0.0_f32);
        assert!((inv_std[1] - 1.0_f32 / (0.375_f32).sqrt()).abs() < 1e-6_f32);
        assert!((inv_std[2] - 1.0_f32 / (0.5_f32).sqrt()).abs() < 1e-6_f32);
        assert_eq!(inv_cen, [0.0_f32, 1.0_f32, 1.0_f32]);
    }

    #[test]
    fn rrblup_exact_cv_subtraction_matches_direct_build_standardized_and_centered() {
        pyo3::Python::initialize();
        let n_samples = 20usize;
        let eff_m = 6usize;
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; eff_m * bytes_per_snp];
        for r in 0..eff_m {
            for s in 0..n_samples {
                let code: u8 = match (r * 7 + s * 3) % 4 {
                    0 => 0b00,
                    1 => 0b10,
                    2 => 0b11,
                    _ => 0b01,
                };
                packed[r * bytes_per_snp + (s >> 2)] |= code << ((s & 3) * 2);
            }
        }
        let maf = vec![0.25_f32; eff_m];
        let row_flip: Vec<bool> = (0..eff_m).map(|r| r % 2 == 1).collect();
        let full_train_idx: Vec<usize> = (0..16).collect();
        let fold_train_idx: Vec<usize> = (4..16).collect();
        let test_idx: Vec<usize> = (16..20).collect();
        let y_fold: Vec<f64> = fold_train_idx
            .iter()
            .enumerate()
            .map(|(i, &s)| ((s as f64) * 0.37 - (i as f64) * 0.11).sin())
            .collect();
        let y_full: Vec<f64> = full_train_idx
            .iter()
            .enumerate()
            .map(|(i, &s)| ((s as f64) * 0.37 - (i as f64) * 0.11).sin())
            .collect();

        for mode in [RrblupScaleMode::Standardized, RrblupScaleMode::Centered] {
            let (row_mean, row_inv_sd, m_eff) =
                rrblup_parallel_row_standardization(&maf, 1e-12_f32, None, mode);
            let raw_full = build_rrblup_exact_snp_raw_full_from_source(
                RrblupPcgSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp,
                },
                "resident:test".to_string(),
                n_samples,
                full_train_idx.clone(),
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                mode,
                1,
                1,
            )
            .expect("build raw_full");

            // 1. Fold subtraction (val_idx = 0..4)
            let sub_cache = build_rrblup_exact_snp_cache_from_raw_full(
                &raw_full,
                "resident:test",
                || {
                    Ok(RrblupPcgSource::Resident {
                        packed_flat: &packed,
                        bytes_per_snp,
                    })
                },
                n_samples,
                fold_train_idx.clone(),
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                mode,
                1,
                1,
            )
            .expect("build sub_cache");
            let direct_cache = build_rrblup_exact_snp_cache_from_source(
                RrblupPcgSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp,
                },
                n_samples,
                fold_train_idx.clone(),
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                1,
                1,
            )
            .expect("build direct_cache");

            assert_eq!(sub_cache.rank, direct_cache.rank);
            assert_eq!(sub_cache.n_eff, direct_cache.n_eff);
            for (a, b) in sub_cache
                .train_row_mean
                .iter()
                .zip(direct_cache.train_row_mean.iter())
            {
                assert!((a - b).abs() < 1e-6_f32);
            }
            for (a, b) in sub_cache.eigvals.iter().zip(direct_cache.eigvals.iter()) {
                assert!((a - b).abs() < 1e-10_f64);
            }

            let (_, pred_test_sub, pve_sub, lambda_sub, ..) =
                fit_rrblup_exact_snp_from_cache_source(
                    &sub_cache,
                    Some(&packed),
                    "",
                    bytes_per_snp,
                    n_samples,
                    y_fold.clone(),
                    test_idx.clone(),
                    None,
                    -6.0,
                    6.0,
                    1e-6,
                    50,
                    1,
                    1,
                )
                .expect("fit sub_cache");
            let (_, pred_test_dir, pve_dir, lambda_dir, ..) =
                fit_rrblup_exact_snp_from_cache_source(
                    &direct_cache,
                    Some(&packed),
                    "",
                    bytes_per_snp,
                    n_samples,
                    y_fold.clone(),
                    test_idx.clone(),
                    None,
                    -6.0,
                    6.0,
                    1e-6,
                    50,
                    1,
                    1,
                )
                .expect("fit direct_cache");
            assert!((lambda_sub - lambda_dir).abs() < 1e-8_f64);
            assert!((pve_sub - pve_dir).abs() < 1e-10_f64);
            for (a, b) in pred_test_sub.iter().zip(pred_test_dir.iter()) {
                assert!((a - b).abs() < 1e-10_f64);
            }

            // 2. Final full-train fit (val_idx empty)
            let full_sub_cache = build_rrblup_exact_snp_cache_from_raw_full(
                &raw_full,
                "resident:test",
                || {
                    Ok(RrblupPcgSource::Resident {
                        packed_flat: &packed,
                        bytes_per_snp,
                    })
                },
                n_samples,
                full_train_idx.clone(),
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                mode,
                1,
                1,
            )
            .expect("build full_sub_cache");
            let full_dir_cache = build_rrblup_exact_snp_cache_from_source(
                RrblupPcgSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp,
                },
                n_samples,
                full_train_idx.clone(),
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                1,
                1,
            )
            .expect("build full_dir_cache");
            let (_, pred_full_sub, _, lambda_full_sub, ..) =
                fit_rrblup_exact_snp_from_cache_source(
                    &full_sub_cache,
                    Some(&packed),
                    "",
                    bytes_per_snp,
                    n_samples,
                    y_full.clone(),
                    test_idx.clone(),
                    None,
                    -6.0,
                    6.0,
                    1e-6,
                    50,
                    1,
                    1,
                )
                .expect("fit full_sub");
            let (_, pred_full_dir, _, lambda_full_dir, ..) =
                fit_rrblup_exact_snp_from_cache_source(
                    &full_dir_cache,
                    Some(&packed),
                    "",
                    bytes_per_snp,
                    n_samples,
                    y_full.clone(),
                    test_idx.clone(),
                    None,
                    -6.0,
                    6.0,
                    1e-6,
                    50,
                    1,
                    1,
                )
                .expect("fit full_dir");
            assert!((lambda_full_sub - lambda_full_dir).abs() < 1e-10_f64);
            for (a, b) in pred_full_sub.iter().zip(pred_full_dir.iter()) {
                assert!((a - b).abs() < 1e-10_f64);
            }

            // 3. Reject mismatched genotype source fingerprint
            assert!(build_rrblup_exact_snp_cache_from_raw_full(
                &raw_full,
                "resident:other",
                || {
                    Ok(RrblupPcgSource::Resident {
                        packed_flat: &packed,
                        bytes_per_snp,
                    })
                },
                n_samples,
                fold_train_idx.clone(),
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                mode,
                1,
                1,
            )
            .is_err());
        }

        assert!(compute_val_complement_indices(&full_train_idx, &[0, 1, 18]).is_err());
    }

    #[test]
    fn rrblup_exact_cv_subtraction_falls_back_when_train_is_constant() {
        pyo3::Python::initialize();
        let n_samples = 16usize;
        let eff_m = 8usize;
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; eff_m * bytes_per_snp];
        // Samples 0..12 are constant 0b00; validation samples 12..16 vary.
        for r in 0..eff_m {
            for s in 12..16 {
                let code: u8 = if (r + s) % 2 == 0 { 0b11 } else { 0b10 };
                packed[r * bytes_per_snp + (s >> 2)] |= code << ((s & 3) * 2);
            }
        }
        let maf = vec![0.2_f32; eff_m];
        let row_flip = vec![false; eff_m];
        let full_train_idx: Vec<usize> = (0..16).collect();
        let fold_train_idx: Vec<usize> = (0..12).collect();
        for mode in [RrblupScaleMode::Standardized, RrblupScaleMode::Centered] {
            let (row_mean, row_inv_sd, m_eff) =
                rrblup_parallel_row_standardization(&maf, 1e-12_f32, None, mode);
            let raw_full = build_rrblup_exact_snp_raw_full_from_source(
                RrblupPcgSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp,
                },
                "resident:const".to_string(),
                n_samples,
                full_train_idx.clone(),
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                mode,
                1,
                1,
            )
            .expect("build raw_full");
            let sub_res = build_rrblup_exact_snp_cache_from_raw_full(
                &raw_full,
                "resident:const",
                || {
                    Ok(RrblupPcgSource::Resident {
                        packed_flat: &packed,
                        bytes_per_snp,
                    })
                },
                n_samples,
                fold_train_idx.clone(),
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                mode,
                1,
                1,
            );
            assert!(
                sub_res.is_err(),
                "constant train fold must fall back to direct build and reject zero spectrum"
            );
        }
    }

    #[test]
    fn rrblup_exact_cv_subtraction_rejects_missing_or_empty_source_fingerprint() {
        pyo3::Python::initialize();
        let n_samples = 20usize;
        let eff_m = 6usize;
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; eff_m * bytes_per_snp];
        for r in 0..eff_m {
            for s in 0..n_samples {
                let code: u8 = match (r * 7 + s * 3) % 4 {
                    0 => 0b00,
                    1 => 0b10,
                    2 => 0b11,
                    _ => 0b01,
                };
                packed[r * bytes_per_snp + (s >> 2)] |= code << ((s & 3) * 2);
            }
        }
        let maf = vec![0.25_f32; eff_m];
        let row_flip = vec![false; eff_m];
        let full_train_idx: Vec<usize> = (0..16).collect();
        let fold_train_idx: Vec<usize> = (4..16).collect();
        let mode = RrblupScaleMode::Standardized;
        let (row_mean, row_inv_sd, m_eff) =
            rrblup_parallel_row_standardization(&maf, 1e-12_f32, None, mode);

        // 1. Resident source rejects empty or whitespace-only fallback on build and reuse.
        for empty_fp in ["", "   "] {
            assert!(build_rrblup_exact_snp_raw_full_from_source(
                RrblupPcgSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp,
                },
                empty_fp.to_string(),
                n_samples,
                full_train_idx.clone(),
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                mode,
                1,
                1,
            )
            .is_err());
        }

        let resident_raw = build_rrblup_exact_snp_raw_full_from_source(
            RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            "resident:valid".to_string(),
            n_samples,
            full_train_idx.clone(),
            row_flip.clone(),
            row_mean.clone(),
            row_inv_sd.clone(),
            None,
            4,
            eff_m,
            m_eff,
            mode,
            1,
            1,
        )
        .expect("build valid resident raw_full");
        for empty_fp in ["", "   "] {
            for target_idx in [fold_train_idx.clone(), full_train_idx.clone()] {
                assert!(build_rrblup_exact_snp_cache_from_raw_full(
                    &resident_raw,
                    empty_fp,
                    || {
                        Ok(RrblupPcgSource::Resident {
                            packed_flat: &packed,
                            bytes_per_snp,
                        })
                    },
                    n_samples,
                    target_idx,
                    row_flip.clone(),
                    row_mean.clone(),
                    row_inv_sd.clone(),
                    None,
                    4,
                    eff_m,
                    m_eff,
                    mode,
                    1,
                    1,
                )
                .is_err());
            }
        }

        // 2. Windowed BED source with source_fingerprint() == None rejects build and reuse.
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_rrblup_fp_{stamp}"));
        std::fs::create_dir_all(&dir).expect("create temp BED dir");
        let prefix = dir.join("tiny");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(prefix.with_extension("bed"), &bed_bytes).expect("write BED");
        let fam_text: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write FAM");
        let prefix_str = prefix.to_string_lossy().into_owned();

        let valid_matrix = WindowedBedMatrix::open(&prefix_str, 1).expect("open BED matrix");
        assert!(valid_matrix.source_fingerprint().is_some());
        let windowed_raw = build_rrblup_exact_snp_raw_full_from_source(
            RrblupPcgSource::Windowed {
                matrix: valid_matrix,
                bytes_per_snp,
            },
            String::new(),
            n_samples,
            full_train_idx.clone(),
            row_flip.clone(),
            row_mean.clone(),
            row_inv_sd.clone(),
            None,
            4,
            eff_m,
            m_eff,
            mode,
            1,
            1,
        )
        .expect("build valid windowed raw_full");
        assert!(!windowed_raw.source_fingerprint.is_empty());

        let mut untrusted_matrix =
            WindowedBedMatrix::open(&prefix_str, 1).expect("open BED matrix");
        untrusted_matrix.clear_source_fingerprint_for_test();
        assert_eq!(untrusted_matrix.source_fingerprint(), None);
        assert!(build_rrblup_exact_snp_raw_full_from_source(
            RrblupPcgSource::Windowed {
                matrix: untrusted_matrix,
                bytes_per_snp,
            },
            "fallback_must_not_override".to_string(),
            n_samples,
            full_train_idx.clone(),
            row_flip.clone(),
            row_mean.clone(),
            row_inv_sd.clone(),
            None,
            4,
            eff_m,
            m_eff,
            mode,
            1,
            1,
        )
        .is_err());

        for target_idx in [fold_train_idx.clone(), full_train_idx.clone()] {
            assert!(build_rrblup_exact_snp_cache_from_raw_full(
                &windowed_raw,
                "fallback_must_not_override",
                || {
                    let mut m = WindowedBedMatrix::open(&prefix_str, 1)?;
                    m.clear_source_fingerprint_for_test();
                    Ok(RrblupPcgSource::Windowed {
                        matrix: m,
                        bytes_per_snp,
                    })
                },
                n_samples,
                target_idx,
                row_flip.clone(),
                row_mean.clone(),
                row_inv_sd.clone(),
                None,
                4,
                eff_m,
                m_eff,
                mode,
                1,
                1,
            )
            .is_err());
        }

        std::fs::remove_dir_all(dir).expect("remove temp BED dir");
    }

    #[test]
    fn rrblup_dual_pcg_matches_primal_beta_and_predictions() {
        let n_samples = 40usize;
        let n_train = 32usize;
        let eff_m = 128usize;
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; eff_m * bytes_per_snp];
        for m in 0..eff_m {
            for b in 0..bytes_per_snp {
                let mut byte = 0u8;
                for k in 0..4 {
                    let s = b * 4 + k;
                    let code = match (m * 19 + s * 11 + (m ^ s)) % 5 {
                        0 => 0b00,
                        1 | 2 => 0b10,
                        3 => 0b11,
                        _ => 0b01,
                    };
                    byte |= code << (2 * k);
                }
                packed[m * bytes_per_snp + b] = byte;
            }
        }
        let maf: Vec<f32> = (0..eff_m)
            .map(|m| 0.1 + 0.35 * (((m * 17) % 100) as f32 / 100.0))
            .collect();
        let row_flip = vec![false; eff_m];
        let (row_mean, row_inv_sd, _m_eff) = rrblup_parallel_row_standardization(
            &maf,
            1e-12_f32,
            None,
            RrblupScaleMode::Standardized,
        );
        let train_idx: Vec<usize> = (0..n_train).collect();
        let test_idx: Vec<usize> = (n_train..n_samples).collect();
        let y_train: Vec<f64> = (0..n_train)
            .map(|i| ((i as f64) * 0.31).sin() + 0.4 * ((i as f64) * 0.17).cos())
            .collect();
        let y_mean = y_train.iter().sum::<f64>() / (n_train as f64);
        let y_center: Vec<f32> = y_train.iter().map(|&v| (v - y_mean) as f32).collect();
        let lambda_use = 15.0_f32;
        let code4_lut = packed_byte_lut().code4;
        let stage_accum = Mutex::new(PcgStageTimingAccum::default());

        let mut prep_src = RrblupPcgSource::Resident {
            packed_flat: &packed,
            bytes_per_snp,
        };
        let (b, diag_inv, train_row_mean, sum_ss_primal, _, _, _) = rrblup_prepare_rhs_diag(
            &mut prep_src,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            false,
            None,
            32,
            &y_center,
            lambda_use,
            &code4_lut,
            None,
        )
        .expect("primal prepare");
        let primal_op = RrblupPcgOperator {
            source: RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            n_samples,
            n_train,
            row_flip: &row_flip,
            row_mean: &row_mean,
            row_inv_sd: &row_inv_sd,
            train_row_mean: &train_row_mean,
            sample_idx: &train_idx,
            full_sample_fast: false,
            packed_row_indices: None,
            block_rows: 32,
            code4_lut: &code4_lut,
            pool: None,
            lambda_use,
            stage_timing: false,
            stage_accum: &stage_accum,
        };
        let primal_res = pcg_solve(
            &b,
            None,
            200,
            1e-6_f64,
            1e-20_f64,
            primal_op,
            DiagonalPreconditioner::new(&diag_inv),
            |_, _, _| Ok(()),
        )
        .expect("primal pcg");
        assert!(primal_res.converged);
        let primal_alpha = (y_mean as f32)
            - train_row_mean
                .iter()
                .zip(primal_res.x.iter())
                .map(|(mu, bj)| *mu * *bj)
                .sum::<f32>();
        let mut pred_src = RrblupPcgSource::Resident {
            packed_flat: &packed,
            bytes_per_snp,
        };
        let primal_pred_train: Vec<f64> = pcg_x_mul_samples(
            &mut pred_src,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            false,
            None,
            32,
            &primal_res.x,
            &code4_lut,
            None,
            None,
        )
        .expect("primal pred train")
        .into_iter()
        .map(|v| (v + primal_alpha) as f64)
        .collect();
        let primal_pred_test: Vec<f64> = pcg_x_mul_samples(
            &mut pred_src,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &test_idx,
            false,
            None,
            32,
            &primal_res.x,
            &code4_lut,
            None,
            None,
        )
        .expect("primal pred test")
        .into_iter()
        .map(|v| (v + primal_alpha) as f64)
        .collect();

        let mut sum_ss_dual = 0.0_f64;
        let mut sum_ss_captured = false;
        let dual_op = RrblupDualPcgOperator {
            source: RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            n_samples,
            n_train,
            m: eff_m,
            row_flip: &row_flip,
            row_mean: &row_mean,
            row_inv_sd: &row_inv_sd,
            sample_idx: &train_idx,
            full_sample_fast: false,
            packed_row_indices: None,
            block_rows: 32,
            code4_lut: &code4_lut,
            pool: None,
            lambda_use,
            stage_timing: false,
            stage_accum: &stage_accum,
            block_buf: vec![0.0_f32; 32 * n_train],
            tmp_buf: vec![0.0_f32; 32],
            q_buf: vec![0.0_f32; n_train],
            sum_ss_global: &mut sum_ss_dual,
            sum_ss_captured: &mut sum_ss_captured,
        };
        let dual_res = pcg_solve(
            &y_center,
            None,
            200,
            1e-6_f64,
            1e-20_f64,
            dual_op,
            IdentityPreconditioner,
            |_, _, _| Ok(()),
        )
        .expect("dual pcg");
        assert!(dual_res.converged);
        assert!(sum_ss_captured);
        assert!((sum_ss_dual - sum_ss_primal).abs() < 1e-2);

        let a_mean = (dual_res.x.iter().map(|&v| v as f64).sum::<f64>() / (n_train as f64)) as f32;
        let alpha_c: Vec<f32> = dual_res.x.iter().map(|&v| v - a_mean).collect();
        let dual_pred_train: Vec<f64> = y_train
            .iter()
            .zip(alpha_c.iter())
            .map(|(&yi, &ai)| yi - (lambda_use as f64) * (ai as f64))
            .collect();
        let mut rec_src = RrblupPcgSource::Resident {
            packed_flat: &packed,
            bytes_per_snp,
        };
        let (dual_beta, _dual_alpha, dual_pred_test, _) = rrblup_dual_recover_beta_and_test(
            &mut rec_src,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            false,
            &test_idx,
            false,
            None,
            32,
            &alpha_c,
            y_mean,
            false,
            &code4_lut,
            None,
        )
        .expect("dual recover");

        assert!(max_abs_diff(&dual_beta, &primal_res.x) < 1e-4);
        let max_tr_diff = dual_pred_train
            .iter()
            .zip(primal_pred_train.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_te_diff = dual_pred_test
            .iter()
            .zip(primal_pred_test.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_tr_diff < 1e-4, "train diff={max_tr_diff}");
        assert!(max_te_diff < 1e-4, "test diff={max_te_diff}");
    }

    #[test]
    fn rrblup_dual_pcg_unconverged_max_iter_one_matches_beta_predictions() {
        let n_samples = 32usize;
        let n_train = 26usize;
        let eff_m = 96usize;
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; eff_m * bytes_per_snp];
        for m in 0..eff_m {
            for b in 0..bytes_per_snp {
                let mut byte = 0u8;
                for k in 0..4 {
                    let s = b * 4 + k;
                    let code = match (m * 29 + s * 13 + (m ^ s)) % 5 {
                        0 => 0b00,
                        1 | 2 => 0b10,
                        3 => 0b11,
                        _ => 0b01,
                    };
                    byte |= code << (2 * k);
                }
                packed[m * bytes_per_snp + b] = byte;
            }
        }
        let maf: Vec<f32> = (0..eff_m)
            .map(|m| 0.12 + 0.32 * (((m * 11) % 100) as f32 / 100.0))
            .collect();
        let row_flip = vec![false; eff_m];
        let (row_mean, row_inv_sd, _m_eff) = rrblup_parallel_row_standardization(
            &maf,
            1e-12_f32,
            None,
            RrblupScaleMode::Standardized,
        );
        let train_idx: Vec<usize> = (0..n_train).collect();
        let y_train: Vec<f64> = (0..n_train)
            .map(|i| ((i as f64) * 0.43).sin() + 0.5 * ((i as f64) * 0.19).cos())
            .collect();
        let y_mean = y_train.iter().sum::<f64>() / (n_train as f64);
        let y_center: Vec<f32> = y_train.iter().map(|&v| (v - y_mean) as f32).collect();
        let lambda_use = 5.0_f32;
        let code4_lut = packed_byte_lut().code4;
        let stage_accum = Mutex::new(PcgStageTimingAccum::default());

        let mut sum_ss = 0.0_f64;
        let mut sum_ss_captured = false;
        let dual_op = RrblupDualPcgOperator {
            source: RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            n_samples,
            n_train,
            m: eff_m,
            row_flip: &row_flip,
            row_mean: &row_mean,
            row_inv_sd: &row_inv_sd,
            sample_idx: &train_idx,
            full_sample_fast: false,
            packed_row_indices: None,
            block_rows: 32,
            code4_lut: &code4_lut,
            pool: None,
            lambda_use,
            stage_timing: false,
            stage_accum: &stage_accum,
            block_buf: Vec::new(),
            tmp_buf: vec![0.0_f32; 32],
            q_buf: vec![0.0_f32; n_train],
            sum_ss_global: &mut sum_ss,
            sum_ss_captured: &mut sum_ss_captured,
        };
        let pcg_res = pcg_solve(
            &y_center,
            None,
            1,
            1e-12_f64,
            1e-20_f64,
            dual_op,
            IdentityPreconditioner,
            |_, _, _| Ok(()),
        )
        .expect("max_iter=1 dual pcg");
        assert!(!pcg_res.converged);

        let a_mean = (pcg_res.x.iter().map(|&v| v as f64).sum::<f64>() / (n_train as f64)) as f32;
        let alpha_c: Vec<f32> = pcg_res.x.iter().map(|&v| v - a_mean).collect();
        let mut rec_src = RrblupPcgSource::Resident {
            packed_flat: &packed,
            bytes_per_snp,
        };
        let (beta, alpha_use, _, _) = rrblup_dual_recover_beta_and_test(
            &mut rec_src,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            false,
            &[],
            false,
            None,
            32,
            &alpha_c,
            y_mean,
            false,
            &code4_lut,
            None,
        )
        .expect("recover beta");

        let (pred_train_fixed, pve_fixed) = rrblup_dual_finalize_train_predictions(
            Some(&packed),
            bytes_per_snp,
            "",
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            false,
            None,
            None,
            32,
            &y_train,
            &alpha_c,
            lambda_use,
            &beta,
            alpha_use,
            pcg_res.converged,
            true,
            &code4_lut,
            None,
        )
        .expect("finalize unconverged train predictions");
        let resid_check: Vec<f64> = y_train
            .iter()
            .zip(pred_train_fixed.iter())
            .map(|(&y, &p)| y - p)
            .collect();
        let var_g_check = sample_var_f64(&pred_train_fixed, None);
        let var_e_check = sample_var_f64(&resid_check, None);
        let expected_pve = var_g_check / (var_g_check + var_e_check);
        assert!(pve_fixed.is_finite());
        assert!(
            (pve_fixed - expected_pve).abs() < 1e-12,
            "unconverged pve mismatch: got {pve_fixed}, expected {expected_pve}"
        );

        let mut check_src = RrblupPcgSource::Resident {
            packed_flat: &packed,
            bytes_per_snp,
        };
        let pred_from_beta: Vec<f64> = pcg_x_mul_samples(
            &mut check_src,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            false,
            None,
            32,
            &beta,
            &code4_lut,
            None,
            None,
        )
        .expect("direct train pred from beta")
        .into_iter()
        .map(|v| (v + alpha_use) as f64)
        .collect();
        let max_beta_diff = pred_train_fixed
            .iter()
            .zip(pred_from_beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_beta_diff < 1e-5,
            "unconverged train predictions diverged from W*beta: {max_beta_diff}"
        );
    }

    #[test]
    fn rrblup_dual_pcg_windowed_double_buffer_and_error_propagation() {
        let n_samples = 24usize;
        let eff_m = 96usize;
        let block_rows = 32usize;
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; eff_m * bytes_per_snp];
        for m in 0..eff_m {
            for b in 0..bytes_per_snp {
                let mut byte = 0u8;
                for k in 0..4 {
                    let s = b * 4 + k;
                    let code = match (m * 17 + s * 9 + (m ^ s)) % 5 {
                        0 => 0b00,
                        1 | 2 => 0b10,
                        3 => 0b11,
                        _ => 0b01,
                    };
                    byte |= code << (2 * k);
                }
                packed[m * bytes_per_snp + b] = byte;
            }
        }
        let maf: Vec<f32> = (0..eff_m)
            .map(|m| 0.1 + 0.35 * (((m * 13) % 100) as f32 / 100.0))
            .collect();
        let row_flip = vec![false; eff_m];
        let (row_mean, row_inv_sd, _m_eff) = rrblup_parallel_row_standardization(
            &maf,
            1e-12_f32,
            None,
            RrblupScaleMode::Standardized,
        );
        let train_idx: Vec<usize> = (0..n_samples).collect();
        let y_train: Vec<f64> = (0..n_samples)
            .map(|i| ((i as f64) * 0.33).sin() - 0.25 * ((i as f64) * 0.21).cos())
            .collect();
        let y_mean = y_train.iter().sum::<f64>() / (n_samples as f64);
        let y_center: Vec<f32> = y_train.iter().map(|&v| (v - y_mean) as f32).collect();
        let lambda_use = 12.0_f32;
        let code4_lut = packed_byte_lut().code4;
        let stage_accum = Mutex::new(PcgStageTimingAccum::default());

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_dual_db_{stamp}"));
        std::fs::create_dir_all(&dir).expect("create temp BED dir");
        let prefix = dir.join("tiny");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(prefix.with_extension("bed"), &bed_bytes).expect("write BED");
        let fam_text: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write FAM");
        let prefix_str = prefix.to_string_lossy().into_owned();

        let mut sum_ss_res = 0.0_f64;
        let mut cap_res = false;
        let res_op = RrblupDualPcgOperator {
            source: RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            n_samples,
            n_train: n_samples,
            m: eff_m,
            row_flip: &row_flip,
            row_mean: &row_mean,
            row_inv_sd: &row_inv_sd,
            sample_idx: &train_idx,
            full_sample_fast: true,
            packed_row_indices: None,
            block_rows,
            code4_lut: &code4_lut,
            pool: None,
            lambda_use,
            stage_timing: false,
            stage_accum: &stage_accum,
            block_buf: Vec::new(),
            tmp_buf: vec![0.0_f32; block_rows],
            q_buf: vec![0.0_f32; n_samples],
            sum_ss_global: &mut sum_ss_res,
            sum_ss_captured: &mut cap_res,
        };
        let res_sol = pcg_solve(
            &y_center,
            None,
            200,
            1e-6_f64,
            1e-20_f64,
            res_op,
            IdentityPreconditioner,
            |_, _, _| Ok(()),
        )
        .expect("resident dual pcg");

        let win_source =
            build_rrblup_source(None, bytes_per_snp, &prefix_str, n_samples, block_rows)
                .expect("open windowed BED");
        let mut sum_ss_win = 0.0_f64;
        let mut cap_win = false;
        let win_op = RrblupDualPcgOperator {
            source: win_source,
            n_samples,
            n_train: n_samples,
            m: eff_m,
            row_flip: &row_flip,
            row_mean: &row_mean,
            row_inv_sd: &row_inv_sd,
            sample_idx: &train_idx,
            full_sample_fast: true,
            packed_row_indices: None,
            block_rows,
            code4_lut: &code4_lut,
            pool: None,
            lambda_use,
            stage_timing: false,
            stage_accum: &stage_accum,
            block_buf: Vec::new(),
            tmp_buf: vec![0.0_f32; block_rows],
            q_buf: vec![0.0_f32; n_samples],
            sum_ss_global: &mut sum_ss_win,
            sum_ss_captured: &mut cap_win,
        };
        let win_sol = pcg_solve(
            &y_center,
            None,
            200,
            1e-6_f64,
            1e-20_f64,
            win_op,
            IdentityPreconditioner,
            |_, _, _| Ok(()),
        )
        .expect("windowed double-buffer dual pcg");
        assert!(win_sol.converged);
        assert!(cap_win);
        assert!((sum_ss_win - sum_ss_res).abs() < 1e-6);
        assert!(max_abs_diff(&win_sol.x, &res_sol.x) < 1e-6);

        // Verify decode error inside the double-buffer producer propagates cleanly.
        let win_mat_err = WindowedBedMatrix::open(&prefix_str, 1).expect("open windowed BED err");
        let mut bad_rows: Vec<usize> = (0..eff_m).collect();
        bad_rows[eff_m - 1] = eff_m + 10;
        let mut sum_ss_err = 0.0_f64;
        let mut cap_err = false;
        let mut err_op = RrblupDualPcgOperator {
            source: RrblupPcgSource::Windowed {
                matrix: win_mat_err,
                bytes_per_snp,
            },
            n_samples,
            n_train: n_samples,
            m: eff_m,
            row_flip: &row_flip,
            row_mean: &row_mean,
            row_inv_sd: &row_inv_sd,
            sample_idx: &train_idx,
            full_sample_fast: true,
            packed_row_indices: Some(&bad_rows),
            block_rows,
            code4_lut: &code4_lut,
            pool: None,
            lambda_use,
            stage_timing: false,
            stage_accum: &stage_accum,
            block_buf: Vec::new(),
            tmp_buf: vec![0.0_f32; block_rows],
            q_buf: vec![0.0_f32; n_samples],
            sum_ss_global: &mut sum_ss_err,
            sum_ss_captured: &mut cap_err,
        };
        let mut out_err = vec![0.0_f32; n_samples];
        let err_msg = err_op
            .apply(&y_center, &mut out_err)
            .expect_err("expected out-of-bounds decode error");
        assert!(
            err_msg.contains("out of bounds"),
            "unexpected double-buffer error message: {err_msg}"
        );
        drop(err_op);

        std::fs::remove_dir_all(dir).expect("remove temp BED dir");
    }

    #[test]
    fn rrblup_dual_fused_2bit_matches_block_dual() {
        let n_samples = 27usize;
        let m_total = 112usize;
        let block_rows = 32usize;
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; m_total * bytes_per_snp];
        for m in 0..m_total {
            for b in 0..bytes_per_snp {
                let mut byte = 0u8;
                for k in 0..4 {
                    let s = b * 4 + k;
                    let code = if s < n_samples {
                        match (m * 23 + s * 11 + (m ^ s)) % 5 {
                            0 => 0b00,
                            1 | 2 => 0b10,
                            3 => 0b11,
                            _ => 0b01,
                        }
                    } else {
                        0b11
                    };
                    byte |= code << (2 * k);
                }
                packed[m * bytes_per_snp + b] = byte;
            }
        }
        let packed_row_indices: Vec<usize> = (0..m_total).filter(|&i| i % 7 != 0).collect();
        let eff_m = packed_row_indices.len();
        let maf: Vec<f32> = (0..eff_m)
            .map(|m| 0.1 + 0.35 * (((m * 19) % 100) as f32 / 100.0))
            .collect();
        let row_flip: Vec<bool> = (0..eff_m).map(|m| (m % 3) == 0).collect();
        let (row_mean, mut row_inv_sd, _m_eff) = rrblup_parallel_row_standardization(
            &maf,
            1e-12_f32,
            None,
            RrblupScaleMode::Standardized,
        );
        row_inv_sd[0] = 0.0_f32;
        row_inv_sd[eff_m / 2] = 0.0_f32;

        let train_idx: Vec<usize> = vec![
            25, 2, 18, 0, 14, 7, 26, 5, 11, 20, 3, 16, 9, 23, 1, 13, 6, 22, 8, 17, 4,
        ];
        let test_idx: Vec<usize> = vec![10, 12, 15, 19, 21, 24];
        let n_train = train_idx.len();
        let y_train: Vec<f64> = (0..n_train)
            .map(|i| ((i as f64) * 0.37).sin() + 0.45 * ((i as f64) * 0.19).cos())
            .collect();
        let y_mean = y_train.iter().sum::<f64>() / (n_train as f64);
        let y_center: Vec<f32> = y_train.iter().map(|&v| (v - y_mean) as f32).collect();
        let lambda_use = 9.5_f32;
        let code4_lut = packed_byte_lut().code4;
        let stage_accum = Mutex::new(PcgStageTimingAccum::default());

        let mut ss_block = 0.0_f64;
        let mut cap_block = false;
        let block_op = RrblupDualPcgOperator {
            source: RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            n_samples,
            n_train,
            m: eff_m,
            row_flip: &row_flip,
            row_mean: &row_mean,
            row_inv_sd: &row_inv_sd,
            sample_idx: &train_idx,
            full_sample_fast: false,
            packed_row_indices: Some(&packed_row_indices),
            block_rows,
            code4_lut: &code4_lut,
            pool: None,
            lambda_use,
            stage_timing: false,
            stage_accum: &stage_accum,
            block_buf: Vec::new(),
            tmp_buf: vec![0.0_f32; block_rows],
            q_buf: vec![0.0_f32; n_train],
            sum_ss_global: &mut ss_block,
            sum_ss_captured: &mut cap_block,
        };
        let block_sol = pcg_solve(
            &y_center,
            None,
            200,
            1e-6_f64,
            1e-20_f64,
            block_op,
            IdentityPreconditioner,
            |_, _, _| Ok(()),
        )
        .expect("block dual pcg");
        assert!(block_sol.converged);
        let a_mu_b = (block_sol.x.iter().map(|&v| v as f64).sum::<f64>() / (n_train as f64)) as f32;
        let alpha_c_b: Vec<f32> = block_sol.x.iter().map(|&v| v - a_mu_b).collect();
        let mut rec_src_b = RrblupPcgSource::Resident {
            packed_flat: &packed,
            bytes_per_snp,
        };
        let (beta_b, alpha_b, pred_te_b, _) = rrblup_dual_recover_beta_and_test(
            &mut rec_src_b,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            false,
            &test_idx,
            false,
            Some(&packed_row_indices),
            block_rows,
            &alpha_c_b,
            y_mean,
            false,
            &code4_lut,
            None,
        )
        .expect("block recover");

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_dual_fused_{stamp}"));
        std::fs::create_dir_all(&dir).expect("create temp BED dir");
        let prefix = dir.join("tiny");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(prefix.with_extension("bed"), &bed_bytes).expect("write BED");
        let fam_text: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write FAM");
        let prefix_str = prefix.to_string_lossy().into_owned();

        for use_windowed in [false, true] {
            let src = if use_windowed {
                RrblupPcgSource::Windowed {
                    matrix: WindowedBedMatrix::open(&prefix_str, 1).expect("open windowed"),
                    bytes_per_snp,
                }
            } else {
                RrblupPcgSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp,
                }
            };
            let mut ss_f = 0.0_f64;
            let mut cap_f = false;
            let fused_op = RrblupDualFusedPcgOperator::new(
                src,
                bytes_per_snp,
                n_train,
                eff_m,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &train_idx,
                Some(&packed_row_indices),
                block_rows,
                None,
                lambda_use,
                false,
                &stage_accum,
                &mut ss_f,
                &mut cap_f,
            )
            .expect("build fused operator");
            let fused_sol = pcg_solve(
                &y_center,
                None,
                200,
                1e-6_f64,
                1e-20_f64,
                fused_op,
                IdentityPreconditioner,
                |_, _, _| Ok(()),
            )
            .expect("fused dual pcg");
            assert!(fused_sol.converged);
            assert!(cap_f);
            assert!(
                (ss_f - ss_block).abs() < 1e-4,
                "sum_ss mismatch (windowed={use_windowed}): fused={ss_f}, block={ss_block}"
            );
            assert!(max_abs_diff(&fused_sol.x, &block_sol.x) < 1e-5);

            let a_mu_f =
                (fused_sol.x.iter().map(|&v| v as f64).sum::<f64>() / (n_train as f64)) as f32;
            let alpha_c_f: Vec<f32> = fused_sol.x.iter().map(|&v| v - a_mu_f).collect();
            let mut rec_src_f = if use_windowed {
                RrblupPcgSource::Windowed {
                    matrix: WindowedBedMatrix::open(&prefix_str, 1).expect("open windowed rec"),
                    bytes_per_snp,
                }
            } else {
                RrblupPcgSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp,
                }
            };
            let (beta_f, alpha_f, pred_te_f, ss_rec_f) = rrblup_dual_recover_beta_and_test_fused(
                &mut rec_src_f,
                bytes_per_snp,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &train_idx,
                &test_idx,
                Some(&packed_row_indices),
                block_rows,
                &alpha_c_f,
                y_mean,
                true,
                None,
            )
            .expect("fused recover");
            assert!((ss_rec_f - ss_block).abs() < 1e-4);
            assert!((alpha_f - alpha_b).abs() < 1e-4);
            assert!(max_abs_diff(&beta_f, &beta_b) < 1e-5);
            let max_te_diff = pred_te_f
                .iter()
                .zip(pred_te_b.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_te_diff < 1e-4, "fused test diff={max_te_diff}");
        }

        let mut bad_rows = packed_row_indices.clone();
        bad_rows[eff_m - 1] = m_total + 5;
        let mut ss_err = 0.0_f64;
        let mut cap_err = false;
        let mut err_op = RrblupDualFusedPcgOperator::new(
            RrblupPcgSource::Windowed {
                matrix: WindowedBedMatrix::open(&prefix_str, 1).expect("open windowed err"),
                bytes_per_snp,
            },
            bytes_per_snp,
            n_train,
            eff_m,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            Some(&bad_rows),
            block_rows,
            None,
            lambda_use,
            false,
            &stage_accum,
            &mut ss_err,
            &mut cap_err,
        )
        .expect("build fused operator");
        let mut out_err = vec![0.0_f32; n_train];
        let err_msg = err_op
            .apply(&y_center, &mut out_err)
            .expect_err("expected out-of-bounds error");
        assert!(
            err_msg.contains("out of bounds"),
            "unexpected fused error: {err_msg}"
        );
        drop(err_op);
        std::fs::remove_dir_all(dir).expect("remove temp BED dir");
    }

    #[test]
    fn rrblup_dual_fused_2bit_handles_duplicate_and_overlapping_indices() {
        let n_samples = 19usize;
        let eff_m = 64usize;
        let block_rows = 24usize;
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; eff_m * bytes_per_snp];
        for m in 0..eff_m {
            for b in 0..bytes_per_snp {
                let mut byte = 0u8;
                for k in 0..4 {
                    let s = b * 4 + k;
                    let code = if s < n_samples {
                        match (m * 31 + s * 7 + (m ^ s)) % 5 {
                            0 => 0b00,
                            1 | 2 => 0b10,
                            3 => 0b11,
                            _ => 0b01,
                        }
                    } else {
                        0b10
                    };
                    byte |= code << (2 * k);
                }
                packed[m * bytes_per_snp + b] = byte;
            }
        }
        let maf: Vec<f32> = (0..eff_m)
            .map(|m| 0.12 + 0.32 * (((m * 17) % 100) as f32 / 100.0))
            .collect();
        let row_flip: Vec<bool> = (0..eff_m).map(|m| (m % 2) == 1).collect();
        let (row_mean, row_inv_sd, _m_eff) = rrblup_parallel_row_standardization(
            &maf,
            1e-12_f32,
            None,
            RrblupScaleMode::Standardized,
        );

        // Duplicate train indices, duplicate test indices, and explicit train/test overlap.
        let train_idx: Vec<usize> = vec![0, 2, 2, 5, 7, 9, 9, 11, 13, 14, 16, 18, 5, 1, 3];
        let test_idx: Vec<usize> = vec![2, 4, 4, 9, 12, 15, 17, 17, 0];
        let n_train = train_idx.len();
        let y_train: Vec<f64> = (0..n_train)
            .map(|i| ((i as f64) * 0.41).sin() - 0.3 * ((i as f64) * 0.23).cos())
            .collect();
        let y_mean = y_train.iter().sum::<f64>() / (n_train as f64);
        let y_center: Vec<f32> = y_train.iter().map(|&v| (v - y_mean) as f32).collect();
        let lambda_use = 6.0_f32;
        let code4_lut = packed_byte_lut().code4;
        let stage_accum = Mutex::new(PcgStageTimingAccum::default());

        let mut ss_block = 0.0_f64;
        let mut cap_block = false;
        let block_op = RrblupDualPcgOperator {
            source: RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            n_samples,
            n_train,
            m: eff_m,
            row_flip: &row_flip,
            row_mean: &row_mean,
            row_inv_sd: &row_inv_sd,
            sample_idx: &train_idx,
            full_sample_fast: false,
            packed_row_indices: None,
            block_rows,
            code4_lut: &code4_lut,
            pool: None,
            lambda_use,
            stage_timing: false,
            stage_accum: &stage_accum,
            block_buf: Vec::new(),
            tmp_buf: vec![0.0_f32; block_rows],
            q_buf: vec![0.0_f32; n_train],
            sum_ss_global: &mut ss_block,
            sum_ss_captured: &mut cap_block,
        };
        let block_sol = pcg_solve(
            &y_center,
            None,
            200,
            1e-6_f64,
            1e-20_f64,
            block_op,
            IdentityPreconditioner,
            |_, _, _| Ok(()),
        )
        .expect("block dual dup/overlap");
        let a_mu_b = (block_sol.x.iter().map(|&v| v as f64).sum::<f64>() / (n_train as f64)) as f32;
        let alpha_c_b: Vec<f32> = block_sol.x.iter().map(|&v| v - a_mu_b).collect();
        let mut rec_src_b = RrblupPcgSource::Resident {
            packed_flat: &packed,
            bytes_per_snp,
        };
        let (beta_b, alpha_b, pred_te_b, _) = rrblup_dual_recover_beta_and_test(
            &mut rec_src_b,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            false,
            &test_idx,
            false,
            None,
            block_rows,
            &alpha_c_b,
            y_mean,
            false,
            &code4_lut,
            None,
        )
        .expect("block recover dup/overlap");

        let mut ss_fused = 0.0_f64;
        let mut cap_fused = false;
        let fused_op = RrblupDualFusedPcgOperator::new(
            RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            bytes_per_snp,
            n_train,
            eff_m,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            None,
            block_rows,
            None,
            lambda_use,
            false,
            &stage_accum,
            &mut ss_fused,
            &mut cap_fused,
        )
        .expect("build fused operator");
        let fused_sol = pcg_solve(
            &y_center,
            None,
            200,
            1e-6_f64,
            1e-20_f64,
            fused_op,
            IdentityPreconditioner,
            |_, _, _| Ok(()),
        )
        .expect("fused dual dup/overlap");
        assert!(fused_sol.converged);
        assert!(cap_fused);
        assert!((ss_fused - ss_block).abs() < 1e-4);
        assert!(max_abs_diff(&fused_sol.x, &block_sol.x) < 1e-5);

        let a_mu_f = (fused_sol.x.iter().map(|&v| v as f64).sum::<f64>() / (n_train as f64)) as f32;
        let alpha_c_f: Vec<f32> = fused_sol.x.iter().map(|&v| v - a_mu_f).collect();
        let mut rec_src_f = RrblupPcgSource::Resident {
            packed_flat: &packed,
            bytes_per_snp,
        };
        let (beta_f, alpha_f, pred_te_f, ss_rec_f) = rrblup_dual_recover_beta_and_test_fused(
            &mut rec_src_f,
            bytes_per_snp,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            &test_idx,
            None,
            block_rows,
            &alpha_c_f,
            y_mean,
            true,
            None,
        )
        .expect("fused recover dup/overlap");
        assert!((ss_rec_f - ss_block).abs() < 1e-4);
        assert!((alpha_f - alpha_b).abs() < 1e-4);
        assert!(max_abs_diff(&beta_f, &beta_b) < 1e-5);
        let max_te_diff = pred_te_f
            .iter()
            .zip(pred_te_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_te_diff < 1e-4, "dup/overlap test diff={max_te_diff}");
        // Duplicate test indices must receive identical predictions.
        assert_eq!(pred_te_f[1], pred_te_f[2]);
        assert_eq!(pred_te_f[6], pred_te_f[7]);
    }

    #[test]
    fn rrblup_dual_fused_chunk_step_and_sparse_span_bounds() {
        // Below 64 MiB total packed size: keep base_block_rows.
        assert_eq!(fused_2bit_packed_row_step(256, 12_500, 4_000), 256);
        // 50k samples (12,500 B/SNP) x 500k SNPs (~5.9 GiB): ~32 MiB chunk (~2684 SNPs).
        let step_50k = fused_2bit_packed_row_step(256, 12_500, 500_000);
        assert_eq!(step_50k, 2684);
        // Small bytes_per_snp caps at 16,384 rows per chunk.
        assert_eq!(fused_2bit_packed_row_step(256, 512, 500_000), 16_384);

        // Dense indices: full row_step preserved.
        let dense: Vec<usize> = (0..10_000).collect();
        assert_eq!(
            fused_2bit_bounded_chunk_end(0, dense.len(), step_50k, 12_500, Some(&dense)),
            step_50k
        );

        // 1/8-density sparse indices: span would be ~8x (~256 MiB); shrink to <= 64 MiB span.
        let sparse_8x: Vec<usize> = (0..10_000).map(|i| i * 8).collect();
        let ed_8x =
            fused_2bit_bounded_chunk_end(0, sparse_8x.len(), step_50k, 12_500, Some(&sparse_8x));
        assert!(ed_8x > 0 && ed_8x < step_50k);
        let span_bytes_8x = (sparse_8x[ed_8x - 1] - sparse_8x[0] + 1) * 12_500;
        assert!(span_bytes_8x <= FUSED_2BIT_TARGET_CHUNK_BYTES * 2);

        // Very sparse (1/20-density): prepare_source_rows already uses per-row scratch.
        let sparse_20x: Vec<usize> = (0..10_000).map(|i| i * 20).collect();
        let ed_20x =
            fused_2bit_bounded_chunk_end(0, sparse_20x.len(), step_50k, 12_500, Some(&sparse_20x));
        assert_eq!(ed_20x, step_50k);
    }

    #[test]
    fn rrblup_gpu_resident_cache_reuses_across_folds_and_invalidates() {
        let _cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter();
        clear_rrblup_gpu_resident_cache();

        // Digest sanity checks (always run on all targets).
        assert_ne!(
            digest_u64_pair_f32(&[1.0, 2.0, 3.0, 4.0]),
            digest_u64_pair_f32(&[1.0, 2.0, 3.0, 4.5])
        );
        assert_ne!(
            digest_u64_pair_opt_usize(Some(&[0, 2, 4])),
            digest_u64_pair_opt_usize(Some(&[0, 2, 5]))
        );
        assert_ne!(
            digest_u64_pair_opt_usize(None),
            digest_u64_pair_opt_usize(Some(&[0]))
        );

        let n_samples = 64usize;
        let m = 4_096usize;
        let bps = n_samples.div_ceil(4);
        let mut packed = vec![0u8; m * bps];
        for r in 0..m {
            for b in 0..bps {
                packed[r * bps + b] = ((r * 37 + b * 19 + 7) % 251) as u8;
            }
        }

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_rrblup_gpu_cache_{}_{stamp}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let prefix = dir.join("toy");
        let prefix_str = prefix.to_string_lossy().into_owned();
        let fam: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 0 -9\n"))
            .collect();
        std::fs::write(format!("{prefix_str}.fam"), fam).expect("write fam");
        let bim: String = (0..m)
            .map(|j| format!("1 rs{j} 0 {} A G\n", (j + 1) * 10))
            .collect();
        std::fs::write(format!("{prefix_str}.bim"), bim).expect("write bim");
        let mut bed = Vec::with_capacity(3 + packed.len());
        bed.extend_from_slice(&[0x6C, 0x1B, 0x01]);
        bed.extend_from_slice(&packed);
        std::fs::write(format!("{prefix_str}.bed"), &bed).expect("write bed");

        let row_flip: Vec<bool> = (0..m).map(|j| (j % 3) == 0).collect();
        let row_mean: Vec<f32> = (0..m)
            .map(|j| 0.3 + 0.4 * ((j % 17) as f32 / 17.0))
            .collect();
        let row_inv_sd: Vec<f32> = (0..m)
            .map(|j| 1.1 + 0.3 * ((j % 11) as f32 / 11.0))
            .collect();
        let train_fold1: Vec<usize> = (0..48).collect();
        let train_fold2: Vec<usize> = (16..64).collect();
        let stage_accum = Mutex::new(PcgStageTimingAccum::default());

        let mut ss_fold1 = 0.0_f64;
        let mut cap_fold1 = false;
        let src1 = build_rrblup_source(None, bps, &prefix_str, n_samples, 512).expect("src1");
        let op1 = RrblupDualFusedPcgOperator::new(
            src1,
            bps,
            train_fold1.len(),
            m,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_fold1,
            None,
            512,
            None,
            10.0,
            false,
            &stage_accum,
            &mut ss_fold1,
            &mut cap_fold1,
        )
        .expect("op1");

        let cached_ptr_1 = op1.gpu_resident.as_ref().map(Arc::clone);

        if let Some(arc1) = cached_ptr_1 {
            // Fold 2 with different train_idx must reuse the exact same Arc<Bed2BitPackedMatrix>.
            let mut ss_fold2_cached = 0.0_f64;
            let mut cap_fold2_cached = false;
            let src2 = build_rrblup_source(None, bps, &prefix_str, n_samples, 512).expect("src2");
            let mut op2 = RrblupDualFusedPcgOperator::new(
                src2,
                bps,
                train_fold2.len(),
                m,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &train_fold2,
                None,
                512,
                None,
                10.0,
                false,
                &stage_accum,
                &mut ss_fold2_cached,
                &mut cap_fold2_cached,
            )
            .expect("op2");
            assert!(*op2.sum_ss_captured);
            let arc2 = op2.gpu_resident.as_ref().expect("op2 resident");
            assert!(
                Arc::ptr_eq(&arc1, arc2),
                "expected fold 2 to reuse cached GPU resident matrix"
            );

            let rhs: Vec<f32> = (0..train_fold2.len())
                .map(|i| ((i as f32) * 0.17).sin())
                .collect();
            let mut out_cached = vec![0.0_f32; train_fold2.len()];
            op2.apply(&rhs, &mut out_cached).expect("op2 apply");

            // Compare against fresh uncached build on fold 2.
            clear_rrblup_gpu_resident_cache();
            let mut ss_fold2_fresh = 0.0_f64;
            let mut cap_fold2_fresh = false;
            let src2_fresh =
                build_rrblup_source(None, bps, &prefix_str, n_samples, 512).expect("src2_fresh");
            let mut op2_fresh = RrblupDualFusedPcgOperator::new(
                src2_fresh,
                bps,
                train_fold2.len(),
                m,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &train_fold2,
                None,
                512,
                None,
                10.0,
                false,
                &stage_accum,
                &mut ss_fold2_fresh,
                &mut cap_fold2_fresh,
            )
            .expect("op2_fresh");
            let mut out_fresh = vec![0.0_f32; train_fold2.len()];
            op2_fresh
                .apply(&rhs, &mut out_fresh)
                .expect("op2_fresh apply");

            let ss_rel = (*op2.sum_ss_global - *op2_fresh.sum_ss_global).abs()
                / (*op2_fresh.sum_ss_global).abs().max(1.0);
            assert!(
                ss_rel < 1e-5,
                "cached vs fresh sum_ss mismatch: cached={}, fresh={}, rel={ss_rel:.3e}",
                *op2.sum_ss_global,
                *op2_fresh.sum_ss_global
            );
            let max_diff = out_cached
                .iter()
                .zip(out_fresh.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-5, "cached vs fresh max_diff={max_diff}");

            // Changing row_mean must miss and replace the cached Arc.
            let mut row_mean_mod = row_mean.clone();
            row_mean_mod[0] += 0.25;
            let mut ss_mod = 0.0_f64;
            let mut cap_mod = false;
            let src3 = build_rrblup_source(None, bps, &prefix_str, n_samples, 512).expect("src3");
            let op3 = RrblupDualFusedPcgOperator::new(
                src3,
                bps,
                train_fold2.len(),
                m,
                &row_flip,
                &row_mean_mod,
                &row_inv_sd,
                &train_fold2,
                None,
                512,
                None,
                10.0,
                false,
                &stage_accum,
                &mut ss_mod,
                &mut cap_mod,
            )
            .expect("op3");
            let arc3 = op3.gpu_resident.as_ref().expect("op3 resident");
            assert!(
                !Arc::ptr_eq(op2_fresh.gpu_resident.as_ref().unwrap(), arc3),
                "expected LUT change to invalidate cached resident matrix"
            );

            // Switching to an unkeyed in-memory packed source must evict the cached slot
            // before allocating a new resident matrix.
            assert!(crate::bed2bit_gpu::shared_gpu_resident_cache_is_populated());
            let mut ss_mem = 0.0_f64;
            let mut cap_mem = false;
            let src_mem = build_rrblup_source(Some(&packed), bps, &prefix_str, n_samples, 512)
                .expect("src_mem");
            let _op_mem = RrblupDualFusedPcgOperator::new(
                src_mem,
                bps,
                train_fold2.len(),
                m,
                &row_flip,
                &row_mean_mod,
                &row_inv_sd,
                &train_fold2,
                None,
                512,
                None,
                10.0,
                false,
                &stage_accum,
                &mut ss_mem,
                &mut cap_mem,
            )
            .expect("op_mem");
            assert!(
                !crate::bed2bit_gpu::shared_gpu_resident_cache_is_populated(),
                "expected unkeyed in-memory packed source to evict cached windowed GPU matrix"
            );
        }

        clear_rrblup_gpu_resident_cache();
        assert!(!crate::bed2bit_gpu::shared_gpu_resident_cache_is_populated());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rrblup_dual_fused_pcg_batch_matches_single_column_with_active_shrinking() {
        Python::initialize();
        let _cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter();
        clear_rrblup_gpu_resident_cache();

        let n_samples = 512usize;
        let m = 256usize;
        let bps = n_samples.div_ceil(4);
        let mut packed = vec![0u8; m * bps];
        for r in 0..m {
            for b in 0..bps {
                let mut byte = 0u8;
                for k in 0..4 {
                    let s = b * 4 + k;
                    let code = if s < n_samples {
                        match (r * 31 + s * 17 + (r ^ s)) % 10 {
                            0..=5 => 0b00,
                            6 | 7 => 0b10,
                            8 => 0b11,
                            _ => 0b01,
                        }
                    } else {
                        0b00
                    };
                    byte |= code << (2 * k);
                }
                packed[r * bps + b] = byte;
            }
        }
        let row_flip: Vec<bool> = (0..m).map(|i| (i % 3) == 0).collect();
        let row_mean: Vec<f32> = (0..m)
            .map(|i| 0.25 + 0.5 * (((i * 19) % 100) as f32 / 100.0))
            .collect();
        let mut row_inv_sd: Vec<f32> = (0..m)
            .map(|i| 1.0 + 0.5 * (((i * 13) % 100) as f32 / 100.0))
            .collect();
        row_inv_sd[0] = 0.0_f32;
        let m_effective = m - 1;

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_rrblup_batch_pcg_{stamp}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let prefix = dir.join("batch");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(prefix.with_extension("bed"), &bed_bytes).expect("write bed");
        let fam_text: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write fam");
        let prefix_str = prefix.to_string_lossy().into_owned();

        // 4 tasks with different folds, lambdas (so they converge at different iters), and test sets.
        let lambdas = [5000.0_f32, 200.0_f32, 50.0_f32, 1000.0_f32];
        let mut tasks = Vec::new();
        for (fold, &lam) in lambdas.iter().enumerate() {
            let train_idx: Vec<usize> = if fold < 3 {
                (0..n_samples).filter(|&i| (i % 4) != fold).collect()
            } else {
                (0..n_samples).collect()
            };
            let test_idx: Vec<usize> = if fold < 3 {
                (0..n_samples).filter(|&i| (i % 4) == fold).collect()
            } else {
                (0..32).collect()
            };
            let y_vec_f64: Vec<f64> = train_idx
                .iter()
                .map(|&s| {
                    ((s as f64) * 0.13 + (fold as f64)).sin() + 0.3 * ((s as f64) * 0.05).cos()
                })
                .collect();
            let (y_mean, y_scale, y_center_f32) = center_and_rms_normalize_y(&y_vec_f64);
            tasks.push(BatchPcgTask {
                train_idx,
                y_vec_f64,
                y_mean,
                y_scale,
                y_center_f32,
                test_idx,
                train_pred_pick: Some(Vec::new()),
                lambda_use: lam,
                compute_trainvar: false,
                return_beta: fold != 1,
            });
        }

        let code4_lut = packed_byte_lut().code4;
        let batch_out = rrblup_dual_fused_pcg_batch_solve(
            &prefix_str,
            n_samples,
            bps,
            m,
            m_effective,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            128,
            1e-5_f64,
            80,
            &code4_lut,
            None,
            false,
            None,
            0,
            &tasks,
        )
        .expect("batch solve");
        assert!(batch_out[1].beta.is_empty());
        assert_eq!(batch_out.len(), tasks.len());

        for (c, task) in tasks.iter().enumerate() {
            let single_out = solve_single_batch_task_fallback(
                &prefix_str,
                n_samples,
                bps,
                m,
                m_effective,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                128,
                1e-5_f64,
                80,
                &code4_lut,
                None,
                false,
                task,
            )
            .expect("single fallback");
            assert_eq!(batch_out[c].converged, single_out.converged);
            assert!(
                batch_out[c].iters.abs_diff(single_out.iters) <= 1,
                "task {c}: batch iters={} vs single iters={}",
                batch_out[c].iters,
                single_out.iters
            );
            let tr_rel = (batch_out[c].k_trace_mean - single_out.k_trace_mean).abs()
                / single_out.k_trace_mean.abs().max(1.0);
            assert!(
                tr_rel < 1e-5,
                "task {c}: k_trace_mean rel diff={tr_rel:.3e}"
            );
            let max_beta_diff = batch_out[c]
                .beta
                .iter()
                .zip(single_out.beta.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_beta_diff < 1e-4,
                "task {c}: max_beta_diff={max_beta_diff}"
            );
            let max_pred_diff = batch_out[c]
                .pred_test
                .iter()
                .zip(single_out.pred_test.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_pred_diff < 1e-4,
                "task {c}: max_pred_diff={max_pred_diff}"
            );
        }

        clear_rrblup_gpu_resident_cache();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rrblup_dual_fused_pcg_batch_hybrid_and_streaming_match_single_column() {
        Python::initialize();
        let _cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter();
        clear_rrblup_gpu_resident_cache();

        let n_samples = 512usize;
        let m = 256usize;
        let bps = n_samples.div_ceil(4);
        let mut packed = vec![0u8; m * bps];
        for r in 0..m {
            for b in 0..bps {
                let mut byte = 0u8;
                for k in 0..4 {
                    let s = b * 4 + k;
                    let code = if s < n_samples {
                        match (r * 23 + s * 19 + (r ^ s)) % 10 {
                            0..=5 => 0b00,
                            6 | 7 => 0b10,
                            8 => 0b11,
                            _ => 0b01,
                        }
                    } else {
                        0b00
                    };
                    byte |= code << (2 * k);
                }
                packed[r * bps + b] = byte;
            }
        }
        let row_flip: Vec<bool> = (0..m).map(|i| (i % 3) == 0).collect();
        let row_mean: Vec<f32> = (0..m)
            .map(|i| 0.25 + 0.5 * (((i * 17) % 100) as f32 / 100.0))
            .collect();
        let mut row_inv_sd: Vec<f32> = (0..m)
            .map(|i| 1.0 + 0.4 * (((i * 11) % 100) as f32 / 100.0))
            .collect();
        row_inv_sd[0] = 0.0_f32;
        let m_effective = m - 1;

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_rrblup_batch_hybrid_{stamp}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let prefix = dir.join("hybrid");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(prefix.with_extension("bed"), &bed_bytes).expect("write bed");
        let fam_text: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write fam");
        let prefix_str = prefix.to_string_lossy().into_owned();

        let lambdas = [3000.0_f32, 150.0_f32, 600.0_f32];
        let mut tasks = Vec::new();
        for (fold, &lam) in lambdas.iter().enumerate() {
            let train_idx: Vec<usize> = (0..n_samples).filter(|&i| (i % 3) != fold).collect();
            let test_idx: Vec<usize> = (0..n_samples).filter(|&i| (i % 3) == fold).collect();
            let y_vec_f64: Vec<f64> = train_idx
                .iter()
                .map(|&s| {
                    ((s as f64) * 0.11 + (fold as f64)).sin() + 0.25 * ((s as f64) * 0.07).cos()
                })
                .collect();
            let (y_mean, y_scale, y_center_f32) = center_and_rms_normalize_y(&y_vec_f64);
            tasks.push(BatchPcgTask {
                train_idx,
                y_vec_f64,
                y_mean,
                y_scale,
                y_center_f32,
                test_idx,
                train_pred_pick: Some(Vec::new()),
                lambda_use: lam,
                compute_trainvar: false,
                return_beta: fold != 1,
            });
        }

        let code4_lut = packed_byte_lut().code4;
        let fallback_cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter();
        let single_refs: Vec<BatchPcgSolveOut> = tasks
            .iter()
            .map(|task| {
                solve_single_batch_task_fallback(
                    &prefix_str,
                    n_samples,
                    bps,
                    m,
                    m_effective,
                    &row_flip,
                    &row_mean,
                    &row_inv_sd,
                    None,
                    64,
                    1e-5_f64,
                    80,
                    &code4_lut,
                    None,
                    false,
                    task,
                )
                .expect("single ref")
            })
            .collect();
        drop(fallback_cache_scope);
        assert!(!crate::bed2bit_gpu::shared_gpu_resident_cache_is_populated());

        // Test both hybrid partial-resident (128/256) and pure streaming (0/256).
        for cap in [Some(128usize), Some(0usize)] {
            clear_rrblup_gpu_resident_cache();
            let batch_out = rrblup_dual_fused_pcg_batch_solve_with_cap(
                &prefix_str,
                n_samples,
                bps,
                m,
                m_effective,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                64,
                1e-5_f64,
                80,
                &code4_lut,
                None,
                false,
                None,
                0,
                cap,
                &tasks,
            )
            .expect("hybrid/stream batch solve");
            assert!(batch_out[1].beta.is_empty());
            for c in 0..tasks.len() {
                assert_eq!(batch_out[c].converged, single_refs[c].converged);
                assert!(batch_out[c].iters.abs_diff(single_refs[c].iters) <= 1);
                let tr_rel = (batch_out[c].k_trace_mean - single_refs[c].k_trace_mean).abs()
                    / single_refs[c].k_trace_mean.abs().max(1.0);
                assert!(tr_rel < 1e-5, "cap={cap:?} task {c}: tr_rel={tr_rel:.3e}");
                let max_beta_diff = batch_out[c]
                    .beta
                    .iter()
                    .zip(single_refs[c].beta.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_beta_diff < 1e-4,
                    "cap={cap:?} task {c}: max_beta_diff={max_beta_diff}"
                );
                let max_pred_diff = batch_out[c]
                    .pred_test
                    .iter()
                    .zip(single_refs[c].pred_test.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_pred_diff < 1e-4,
                    "cap={cap:?} task {c}: max_pred_diff={max_pred_diff}"
                );
            }
        }

        clear_rrblup_gpu_resident_cache();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rrblup_standardized_grm_gpu_matches_cpu_with_missing_and_populates_pcg_cache() {
        Python::initialize();
        let Ok(Some(ctx)) = crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_forced_workload()
        else {
            return;
        };

        let n_samples = 67usize;
        let bps = n_samples.div_ceil(4);
        let padded_n = bps * 4;
        let m_source = 160usize;
        // Include missing codes (01), het (10), hom (00/11) across all rows.
        let mut raw_bed = vec![0x6cu8, 0x1b, 0x01];
        raw_bed.reserve(m_source * bps);
        for i in 0..(m_source * bps) {
            raw_bed.push(((i * 37 + 13) % 251) as u8);
        }

        let dir = std::env::temp_dir().join(format!(
            "jx_rrblup_grm_gpu_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let prefix = dir.join("grm_test");
        std::fs::write(prefix.with_extension("bed"), &raw_bed).expect("write bed");
        let fam_text: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 0 -9\n"))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write fam");
        let bim_text: String = (0..m_source)
            .map(|r| format!("1 rs{r} 0 {} A G\n", r + 1))
            .collect();
        std::fs::write(prefix.with_extension("bim"), bim_text).expect("write bim");

        let row_indices: Vec<usize> = (0..m_source).step_by(2).collect();
        let m = row_indices.len();
        let row_flip: Vec<bool> = (0..m).map(|r| r % 3 == 0).collect();
        let row_maf: Vec<f32> = (0..m).map(|r| 0.1 + 0.004 * (r as f32)).collect();
        // Deliberately shift row_mean away from 2*maf so GRM missing code (01) != 0.0
        // while PCG LUT maps code (01) -> 0.0.
        let row_mean: Vec<f32> = row_maf.iter().map(|&p| 2.0 * p + 0.07).collect();
        let row_inv_sd: Vec<f32> = (0..m)
            .map(|r| if r % 11 == 0 { 0.0_f32 } else { 1.35_f32 })
            .collect();
        let effective_rows: Vec<usize> = row_inv_sd
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v > 0.0 { Some(i) } else { None })
            .collect();
        let m_effective = effective_rows.len();
        let sample_idx: Vec<usize> = (0..n_samples).filter(|s| s % 5 != 0).collect();
        let n_out = sample_idx.len();

        // CPU reference using the exact GRM decoder.
        let packed_flat = &raw_bed[3..];
        let mut cpu_block = vec![0.0_f64; m_effective * n_out];
        let eff_src_rows: Vec<usize> = effective_rows.iter().map(|&i| row_indices[i]).collect();
        decode_rrblup_grm_block_f64(
            packed_flat,
            bps,
            n_samples,
            &eff_src_rows,
            &effective_rows,
            &row_flip,
            &row_maf,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            &mut cpu_block,
            None,
        )
        .expect("decode cpu ref");
        let mut cpu_grm = vec![0.0_f64; n_out * n_out];
        for r in 0..m_effective {
            let row = &cpu_block[r * n_out..(r + 1) * n_out];
            for i in 0..n_out {
                for j in 0..=i {
                    cpu_grm[i * n_out + j] += row[i] * row[j];
                }
            }
        }
        scale_and_mirror_rrblup_grm(&mut cpu_grm, n_out, 1.0_f64 / m_effective as f64);

        let _cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter();
        let mut matrix =
            WindowedBedMatrix::open_pread(prefix.to_str().unwrap(), 8).expect("open_pread");
        let source_fp = matrix
            .source_fingerprint()
            .expect("source_fingerprint")
            .to_string();

        let gpu_grm = try_rrblup_standardized_grm_gpu(
            Some(&mut matrix),
            None,
            &row_indices,
            &row_flip,
            &row_maf,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            n_samples,
            bps,
            m_effective,
            false,
            true,
        )
        .expect("try_rrblup_standardized_grm_gpu");

        assert_eq!(gpu_grm.len(), cpu_grm.len());
        let mut max_abs_diff = 0.0_f64;
        for (a, b) in gpu_grm.iter().zip(cpu_grm.iter()) {
            max_abs_diff = max_abs_diff.max((a - b).abs());
        }
        assert!(
            max_abs_diff < 1e-4,
            "GPU GRM diverged from CPU reference: max_abs_diff={max_abs_diff:.3e}"
        );

        // Verify SharedGpuResidentCache was populated with PCG LUTs & matching key.
        let mut pcg_luts = Vec::new();
        crate::bed2bit_gpu::build_standardized_luts_f32(
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &mut pcg_luts,
        );
        let hit = crate::bed2bit_gpu::peek_shared_gpu_resident_matching(
            ctx.backend_tag(),
            &source_fp,
            bps,
            padded_n,
            m,
            m,
            true,
            |r| {
                (
                    crate::bed2bit_gpu::digest_u64_pair_opt_usize(Some(&row_indices[..r])),
                    crate::bed2bit_gpu::digest_u64_pair_f32(&pcg_luts[..r * 4]),
                )
            },
        );
        assert!(
            hit.is_some(),
            "expected GRM GPU build to populate SharedGpuResidentCache for PCG"
        );
        assert_eq!(hit.unwrap().0, m);

        clear_rrblup_gpu_resident_cache();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dual_fused_nystrom_preconditioner_matches_identity_and_reduces_iters() {
        // Build a synthetic structured 2-bit packed genotype panel (N=160, M=512)
        // with 6 strong population structure clusters so the dual system is ill-conditioned.
        let n_samples = 160usize;
        let m = 512usize;
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; m * bytes_per_snp];
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_u64 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng
        };

        // 6 subpopulation allele frequencies per SNP.
        let mut row_mean = vec![0.0_f32; m];
        let mut row_inv_sd = vec![0.0_f32; m];
        let row_flip = vec![false; m];
        for snp in 0..m {
            let mut pop_p = [0.5_f64; 6];
            for p in pop_p.iter_mut() {
                let u = ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                *p = 0.08 + 0.84 * u;
            }
            let mut sum_g = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            let row_off = snp * bytes_per_snp;
            for i in 0..n_samples {
                let pop = (i * 6) / n_samples;
                let p = pop_p[pop];
                let u1 = ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                let u2 = ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                let g = usize::from(u1 < p) + usize::from(u2 < p);
                // PLINK BED encoding: 0 -> 0b11 (hom A2), 1 -> 0b10 (het), 2 -> 0b00 (hom A1)
                let code: u8 = match g {
                    0 => 0b11,
                    1 => 0b10,
                    _ => 0b00,
                };
                packed[row_off + (i / 4)] |= code << ((i % 4) * 2);
                let gf = g as f64;
                sum_g += gf;
                sum_sq += gf * gf;
            }
            let mean = sum_g / (n_samples as f64);
            let var = (sum_sq / (n_samples as f64) - mean * mean).max(0.0);
            row_mean[snp] = mean as f32;
            row_inv_sd[snp] = if var > 1e-6 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0_f32
            };
        }

        let train_idx: Vec<usize> = (0..n_samples).collect();
        let mut y_center = vec![0.0_f32; n_samples];
        let mut y_sum = 0.0_f64;
        for (i, slot) in y_center.iter_mut().enumerate() {
            let pop = ((i * 6) / n_samples) as f64;
            let noise = (((next_u64() >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.6;
            let v = (pop - 2.5) * 1.2 + noise;
            *slot = v as f32;
            y_sum += v;
        }
        let y_mean = (y_sum / (n_samples as f64)) as f32;
        for slot in y_center.iter_mut() {
            *slot -= y_mean;
        }

        // High heritability (h2 ~ 0.92 => lambda ~ 0.087 * m).
        let lambda_use = (0.087 * (m as f64)) as f32;
        let stage_accum = Mutex::new(PcgStageTimingAccum::default());

        let mut ss_id = 0.0_f64;
        let mut cap_id = false;
        let mut op_id = RrblupDualFusedPcgOperator::new(
            RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            bytes_per_snp,
            n_samples,
            m,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            None,
            128,
            None,
            lambda_use,
            false,
            &stage_accum,
            &mut ss_id,
            &mut cap_id,
        )
        .expect("build identity fused op");
        let res_id = pcg_solve(
            &y_center,
            None,
            300,
            1e-6_f64,
            1e-20_f64,
            &mut op_id,
            IdentityPreconditioner,
            |_, _, _| Ok(()),
        )
        .expect("identity dual pcg");
        assert!(res_id.converged);

        let mut ss_ny = 0.0_f64;
        let mut cap_ny = false;
        let mut op_ny = RrblupDualFusedPcgOperator::new(
            RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            bytes_per_snp,
            n_samples,
            m,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            None,
            128,
            None,
            lambda_use,
            false,
            &stage_accum,
            &mut ss_ny,
            &mut cap_ny,
        )
        .expect("build nystrom fused op");
        let mut precond = op_ny
            .build_nystrom_preconditioner_with_rank(32)
            .expect("build nystrom precond")
            .expect("nystrom precond should be Some");
        assert!(precond.eff_rank() >= 6);
        let res_ny = pcg_solve(
            &y_center,
            None,
            300,
            1e-6_f64,
            1e-20_f64,
            &mut op_ny,
            &mut precond,
            |_, _, _| Ok(()),
        )
        .expect("nystrom dual pcg");
        assert!(res_ny.converged);
        assert!(
            res_ny.iters < res_id.iters,
            "expected Nystrom PCG ({} iters) < Identity PCG ({} iters)",
            res_ny.iters,
            res_id.iters
        );

        // Compare mean-centered alpha_c solutions.
        let mean_id = res_id.x.iter().map(|&v| v as f64).sum::<f64>() / (n_samples as f64);
        let mean_ny = res_ny.x.iter().map(|&v| v as f64).sum::<f64>() / (n_samples as f64);
        let max_diff = res_id
            .x
            .iter()
            .zip(res_ny.x.iter())
            .map(|(&a, &b)| ((a as f64 - mean_id) - (b as f64 - mean_ny)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-4,
            "Nystrom and Identity dual solutions differ: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_center_and_rms_normalize_y_scale_and_shift_invariance() {
        let base: Vec<f64> = (0..128)
            .map(|i| ((i as f64) * 0.17).sin() + 0.4 * ((i as f64) * 0.05).cos())
            .collect();
        let (mean0, scale0, norm0) = center_and_rms_normalize_y(&base);
        assert!(scale0 > 0.1);

        // Large constant shift should preserve normalized vector and RMS scale.
        let shifted: Vec<f64> = base.iter().map(|&v| v + 1.0e8_f64).collect();
        let (mean_s, scale_s, norm_s) = center_and_rms_normalize_y(&shifted);
        assert!((mean_s - (mean0 + 1.0e8_f64)).abs() < 1e-4);
        assert!((scale_s - scale0).abs() / scale0 < 1e-8);
        let max_shift_diff = norm0
            .iter()
            .zip(norm_s.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_shift_diff < 1e-5, "shift diff={max_shift_diff}");

        // Tiny and huge multiplicative scalings must produce identical unit-RMS vectors.
        for factor in [1.0e-8_f64, 1.0e8_f64] {
            let scaled: Vec<f64> = base.iter().map(|&v| v * factor).collect();
            let (_m_f, scale_f, norm_f) = center_and_rms_normalize_y(&scaled);
            assert!((scale_f / factor - scale0).abs() / scale0 < 1e-12);
            let max_diff = norm0
                .iter()
                .zip(norm_f.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-6, "factor={factor} max_diff={max_diff}");
        }

        // Constant phenotype must cleanly return y_scale == 0.0 and all-zero normalized vector.
        let constant = vec![42.5_f64; 64];
        let (mean_c, scale_c, norm_c) = center_and_rms_normalize_y(&constant);
        assert!((mean_c - 42.5_f64).abs() < 1e-12);
        assert_eq!(scale_c, 0.0_f64);
        assert!(norm_c.iter().all(|&v| v == 0.0_f32));
    }

    #[test]
    fn test_rrblup_dual_pcg_phenotype_scale_invariance_and_f32_nystrom() {
        let n_samples = 96usize;
        let m = 256usize;
        let bps = (n_samples + 3) / 4;
        let mut packed = vec![0u8; m * bps];
        let mut state = 0x51A1_E10C_u64;
        for s in 0..m {
            for b in 0..bps {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut byte = 0u8;
                for lane in 0..4 {
                    let g = ((state >> (lane * 8)) & 3) as u8;
                    let code = match g {
                        0 => 0u8,
                        1 => 2u8,
                        2 => 3u8,
                        _ => 2u8,
                    };
                    byte |= code << (lane * 2);
                }
                packed[s * bps + b] = byte;
            }
        }
        let row_flip = vec![false; m];
        let row_mean = vec![1.0_f32; m];
        let row_inv_sd = vec![1.0_f32; m];
        let m_effective = m;

        let tmp_dir = std::env::temp_dir().join(format!(
            "jx_rrblup_scale_inv_{}_{}",
            std::process::id(),
            0xBEEF_u32
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let prefix = tmp_dir.join("panel");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6C, 0x1B, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(prefix.with_extension("bed"), &bed_bytes).expect("write bed");
        let mut bim_text = String::new();
        for s in 0..m {
            bim_text.push_str(&format!("1\tsnp{s}\t0\t{}\tA\tG\n", s + 1));
        }
        std::fs::write(prefix.with_extension("bim"), bim_text).expect("write bim");
        let mut fam_text = String::new();
        for i in 0..n_samples {
            fam_text.push_str(&format!("F{i}\tI{i}\t0\t0\t0\t-9\n"));
        }
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write fam");
        let prefix_str = prefix.to_string_lossy().into_owned();

        let train_idx: Vec<usize> = (0..72).collect();
        let test_idx: Vec<usize> = (72..n_samples).collect();
        let y_base: Vec<f64> = train_idx
            .iter()
            .map(|&s| ((s as f64) * 0.19).sin() + 0.35 * ((s as f64) * 0.07).cos())
            .collect();

        let scales = [1.0_f64, 1.0e-6_f64, 1.0e6_f64, 0.0_f64];
        let mut tasks = Vec::with_capacity(scales.len());
        for &sc in &scales {
            let y_vec_f64: Vec<f64> = if sc == 0.0 {
                vec![42.0_f64; train_idx.len()]
            } else {
                y_base.iter().map(|&v| v * sc).collect()
            };
            let (y_mean, y_scale, y_center_f32) = center_and_rms_normalize_y(&y_vec_f64);
            tasks.push(BatchPcgTask {
                train_idx: train_idx.clone(),
                y_vec_f64,
                y_mean,
                y_scale,
                y_center_f32,
                test_idx: test_idx.clone(),
                train_pred_pick: Some(Vec::new()),
                lambda_use: 120.0_f32,
                compute_trainvar: false,
                return_beta: true,
            });
        }

        let code4_lut = packed_byte_lut().code4;
        let outs = rrblup_dual_fused_pcg_batch_solve(
            &prefix_str,
            n_samples,
            bps,
            m,
            m_effective,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            64,
            1e-6_f64,
            200,
            &code4_lut,
            None,
            false,
            None,
            0,
            &tasks,
        )
        .expect("batch scale-invariance solve");

        assert!(outs[0].converged);
        let beta0_norm: f64 = outs[0]
            .beta
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);

        for &(idx_t, sc) in &[(1usize, 1.0e-6_f64), (2usize, 1.0e6_f64)] {
            assert!(outs[idx_t].converged, "scale={sc} failed to converge");
            assert_eq!(
                outs[idx_t].iters, outs[0].iters,
                "scale={sc} iters mismatch: {} vs {}",
                outs[idx_t].iters, outs[0].iters
            );
            let max_beta_rel = outs[0]
                .beta
                .iter()
                .zip(outs[idx_t].beta.iter())
                .map(|(&b0, &bs)| ((bs as f64) / sc - (b0 as f64)).abs() / beta0_norm)
                .fold(0.0_f64, f64::max);
            assert!(
                max_beta_rel < 1e-4,
                "scale={sc} beta relative error too large: {max_beta_rel}"
            );
            let max_pred_rel = outs[0]
                .pred_test
                .iter()
                .zip(outs[idx_t].pred_test.iter())
                .map(|(&p0, &ps)| (ps / sc - p0).abs() / (p0.abs().max(1.0)))
                .fold(0.0_f64, f64::max);
            assert!(
                max_pred_rel < 1e-4,
                "scale={sc} pred_test relative error too large: {max_pred_rel}"
            );
        }

        // Constant phenotype (y == 42.0) must converge in 0 iters with zero beta and pred == 42.0.
        assert!(outs[3].converged);
        assert_eq!(outs[3].iters, 0);
        assert!(outs[3].beta.iter().all(|&v| v == 0.0_f32));
        assert!(outs[3].pred_test.iter().all(|&p| (p - 42.0_f64).abs() < 1e-6));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    fn write_cpu_batch_metadata(prefix: &std::path::Path, n_samples: usize, m: usize) {
        let fam: String = (0..n_samples)
            .map(|i| format!("F{i}\tI{i}\t0\t0\t0\t-9\n"))
            .collect();
        let bim: String = (0..m)
            .map(|j| format!("1\tsnp{j}\t0\t{}\tA\tG\n", j + 1))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam).unwrap();
        std::fs::write(prefix.with_extension("bim"), bim).unwrap();
    }

    #[test]
    fn rrblup_cpu_multi_rhs_batch_matches_single_task_baseline_5fold() {
        let _cpu = crate::bed2bit_gpu::test_gpu_mode(crate::bed2bit_gpu::Bed2BitGpuMode::Off);
        Python::initialize();
        let n_samples = 83usize;
        let bps = n_samples.div_ceil(4);
        let m_source = 192usize;
        let mut raw_bed = vec![0x6cu8, 0x1b, 0x01];
        raw_bed.reserve(m_source * bps);
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        for _ in 0..(m_source * bps) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            raw_bed.push((rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8);
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "jx_rrblup_cpu_batch_5fold_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let prefix = tmp_dir.join("geno");
        std::fs::write(prefix.with_extension("bed"), &raw_bed).unwrap();
        write_cpu_batch_metadata(&prefix, n_samples, m_source);
        let prefix_str = prefix.to_string_lossy().to_string();

        let code4_lut = packed_byte_lut().code4;
        let subset_rows: Vec<usize> = (0..m_source).filter(|r| r % 5 != 2).collect();

        for use_subset in [false, true] {
            let m = if use_subset { subset_rows.len() } else { m_source };
            let packed_row_indices = if use_subset {
                Some(subset_rows.as_slice())
            } else {
                None
            };
            let mut row_flip = vec![false; m];
            let mut row_mean = vec![0.0_f32; m];
            let mut row_inv_sd = vec![0.0_f32; m];
            for r in 0..m {
                let src_r = packed_row_indices.map_or(r, |idx| idx[r]);
                let flip = (r % 3) == 1;
                row_flip[r] = flip;
                let row = &raw_bed[3 + src_r * bps..3 + (src_r + 1) * bps];
                let mut sum = 0.0_f64;
                let mut sum2 = 0.0_f64;
                let mut cnt = 0usize;
                for s in 0..n_samples {
                    let c = (row[s >> 2] >> ((s & 3) * 2)) & 3;
                    if c == 1 {
                        continue;
                    }
                    let mut g = match c {
                        0 => 0.0_f64,
                        2 => 1.0_f64,
                        3 => 2.0_f64,
                        _ => 0.0_f64,
                    };
                    if flip {
                        g = 2.0 - g;
                    }
                    sum += g;
                    sum2 += g * g;
                    cnt += 1;
                }
                if cnt > 1 {
                    let mu = sum / (cnt as f64);
                    let var = (sum2 / (cnt as f64) - mu * mu).max(0.0);
                    if var > 1e-8 {
                        row_mean[r] = mu as f32;
                        row_inv_sd[r] = (1.0 / var.sqrt()) as f32;
                    }
                }
            }

            let y_all: Vec<f64> = (0..n_samples)
                .map(|i| ((i as f64) * 0.37).sin() * 2.5 + ((i as f64) * 0.13).cos() - 0.8)
                .collect();
            let lambdas = [12.0_f32, 25.0_f32, 8.5_f32, 40.0_f32, 16.0_f32];
            let mut tasks: Vec<BatchPcgTask> = Vec::with_capacity(5);
            for fold in 0..5usize {
                let mut train_idx = Vec::new();
                let mut test_idx = Vec::new();
                for s in 0..n_samples {
                    if s % 5 == fold {
                        test_idx.push(s);
                    } else {
                        train_idx.push(s);
                    }
                }
                let y_vec_f64: Vec<f64> = train_idx.iter().map(|&s| y_all[s]).collect();
                let y_mean = y_vec_f64.iter().sum::<f64>() / (y_vec_f64.len() as f64);
                let y_center_f64: Vec<f64> = y_vec_f64.iter().map(|&v| v - y_mean).collect();
                let y_scale = y_center_f64
                    .iter()
                    .map(|&v| v.abs())
                    .fold(0.0_f64, f64::max)
                    .max(1.0);
                let y_center_f32: Vec<f32> =
                    y_center_f64.iter().map(|&v| (v / y_scale) as f32).collect();
                tasks.push(BatchPcgTask {
                    train_idx,
                    test_idx,
                    train_pred_pick: None,
                    y_vec_f64,
                    y_center_f32,
                    y_mean,
                    y_scale,
                    lambda_use: lambdas[fold],
                    return_beta: true,
                    compute_trainvar: true,
                });
            }

            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap(),
            );
            let batch_outs = rrblup_dual_fused_pcg_cpu_batch_solve(
                &prefix_str,
                n_samples,
                bps,
                m,
                m,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                packed_row_indices,
                48,
                1e-6,
                200,
                &code4_lut,
                Some(&pool),
                false,
                None,
                1,
                &tasks,
            )
            .unwrap();

            assert_eq!(batch_outs.len(), 5);
            for (fold, (task, bout)) in tasks.iter().zip(batch_outs.iter()).enumerate() {
                let sout = solve_single_batch_task_fallback(
                    &prefix_str,
                    n_samples,
                    bps,
                    m,
                    m,
                    &row_flip,
                    &row_mean,
                    &row_inv_sd,
                    packed_row_indices,
                    48,
                    1e-6,
                    200,
                    &code4_lut,
                    Some(&pool),
                    false,
                    task,
                )
                .unwrap();

                assert!(
                    bout.converged && sout.converged,
                    "subset={use_subset} fold={fold} convergence mismatch"
                );
                assert!(
                    (bout.k_trace_mean - sout.k_trace_mean).abs() < 1e-9,
                    "subset={use_subset} fold={fold} k_trace_mean diff: {} vs {}",
                    bout.k_trace_mean,
                    sout.k_trace_mean
                );
                assert!(
                    (bout.pve_lambda_vc - sout.pve_lambda_vc).abs() < 1e-9,
                    "subset={use_subset} fold={fold} pve_lambda_vc diff: {} vs {}",
                    bout.pve_lambda_vc,
                    sout.pve_lambda_vc
                );
                let max_beta_diff = bout
                    .beta
                    .iter()
                    .zip(sout.beta.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_beta_diff < 1e-4,
                    "subset={use_subset} fold={fold} max_beta_diff={max_beta_diff}"
                );
                let max_test_diff = bout
                    .pred_test
                    .iter()
                    .zip(sout.pred_test.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_test_diff < 1e-4,
                    "subset={use_subset} fold={fold} max_test_diff={max_test_diff}"
                );
                let max_train_diff = bout
                    .pred_train
                    .iter()
                    .zip(sout.pred_train.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_train_diff < 1e-4,
                    "subset={use_subset} fold={fold} max_train_diff={max_train_diff}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn rrblup_cpu_multi_rhs_batch_dyn_k_10_matches_single_task_baseline() {
        let _cpu = crate::bed2bit_gpu::test_gpu_mode(crate::bed2bit_gpu::Bed2BitGpuMode::Off);
        Python::initialize();
        let n_samples = 61usize;
        let bps = n_samples.div_ceil(4);
        let m = 96usize;
        let mut raw_bed = vec![0x6cu8, 0x1b, 0x01];
        raw_bed.reserve(m * bps);
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..(m * bps) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            raw_bed.push((rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8);
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "jx_rrblup_cpu_batch_k10_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let prefix = tmp_dir.join("geno");
        std::fs::write(prefix.with_extension("bed"), &raw_bed).unwrap();
        write_cpu_batch_metadata(&prefix, n_samples, m);
        let prefix_str = prefix.to_string_lossy().to_string();

        let code4_lut = packed_byte_lut().code4;
        let row_flip = vec![false; m];
        let mut row_mean = vec![0.0_f32; m];
        let mut row_inv_sd = vec![0.0_f32; m];
        for r in 0..m {
            let row = &raw_bed[3 + r * bps..3 + (r + 1) * bps];
            let mut sum = 0.0_f64;
            let mut sum2 = 0.0_f64;
            let mut cnt = 0usize;
            for s in 0..n_samples {
                let c = (row[s >> 2] >> ((s & 3) * 2)) & 3;
                if c == 1 {
                    continue;
                }
                let g = match c {
                    0 => 0.0_f64,
                    2 => 1.0_f64,
                    3 => 2.0_f64,
                    _ => 0.0_f64,
                };
                sum += g;
                sum2 += g * g;
                cnt += 1;
            }
            if cnt > 1 {
                let mu = sum / (cnt as f64);
                let var = (sum2 / (cnt as f64) - mu * mu).max(0.0);
                if var > 1e-8 {
                    row_mean[r] = mu as f32;
                    row_inv_sd[r] = (1.0 / var.sqrt()) as f32;
                }
            }
        }

        let mut tasks = Vec::with_capacity(10);
        for t in 0..10usize {
            let train_idx: Vec<usize> = (0..n_samples).filter(|&s| s % 10 != t).collect();
            let test_idx: Vec<usize> = (0..n_samples).filter(|&s| s % 10 == t).collect();
            let y_vec_f64: Vec<f64> = train_idx
                .iter()
                .map(|&s| {
                    if t == 9 {
                        // Constant trait exercises 0-iter convergence alongside active columns.
                        7.0_f64
                    } else {
                        ((s as f64) * 0.21 + (t as f64) * 0.7).sin() * 3.0
                    }
                })
                .collect();
            let y_mean = y_vec_f64.iter().sum::<f64>() / (y_vec_f64.len() as f64);
            let y_center_f64: Vec<f64> = y_vec_f64.iter().map(|&v| v - y_mean).collect();
            let y_scale = y_center_f64
                .iter()
                .map(|&v| v.abs())
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let y_center_f32: Vec<f32> =
                y_center_f64.iter().map(|&v| (v / y_scale) as f32).collect();
            tasks.push(BatchPcgTask {
                train_idx,
                test_idx,
                train_pred_pick: None,
                y_vec_f64,
                y_center_f32,
                y_mean,
                y_scale,
                lambda_use: 10.0_f32 + (t as f32) * 3.5_f32,
                return_beta: (t % 2) == 0,
                compute_trainvar: false,
            });
        }

        let batch_outs = rrblup_dual_fused_pcg_cpu_batch_solve(
            &prefix_str,
            n_samples,
            bps,
            m,
            m,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            32,
            1e-6,
            200,
            &code4_lut,
            None,
            false,
            None,
            1,
            &tasks,
        )
        .unwrap();
        assert_eq!(batch_outs.len(), 10);
        assert!(batch_outs[9].converged && batch_outs[9].iters == 0);
        assert!(batch_outs[9]
            .pred_test
            .iter()
            .all(|&p| (p - 7.0_f64).abs() < 1e-6));

        for (t, (task, bout)) in tasks.iter().zip(batch_outs.iter()).enumerate() {
            let sout = solve_single_batch_task_fallback(
                &prefix_str,
                n_samples,
                bps,
                m,
                m,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                32,
                1e-6,
                200,
                &code4_lut,
                None,
                false,
                task,
            )
            .unwrap();
            assert!(bout.converged && sout.converged, "task {t} convergence mismatch");
            let max_test_diff = bout
                .pred_test
                .iter()
                .zip(sout.pred_test.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_test_diff < 1e-4, "task {t} max_test_diff={max_test_diff}");
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_cpu_2bit_ztz_chunk_multi_rhs_sample_tiled_matches_reference() {
        // Exercise both odd trailing byte and bytes_per_snp >= 2048 (large-N sample-tiled SoA path)
        // across K=1 (const), K=5 (const, 5-fold CV), and K=9 (dyn_k fallback).
        let bytes_per_snp = 2051usize;
        let padded_n = bytes_per_snp * 4;
        let cur_rows = 12usize;
        let mut packed = vec![0u8; cur_rows * bytes_per_snp];
        for r in 0..cur_rows {
            for b in 0..bytes_per_snp {
                packed[r * bytes_per_snp + b] = ((r * 37 + b * 13 + 7) & 0xFF) as u8;
            }
        }
        let row_flip: Vec<bool> = (0..cur_rows).map(|r| r % 3 == 0).collect();
        let row_mean: Vec<f32> = (0..cur_rows).map(|r| 0.3 + 0.07 * (r as f32)).collect();
        let mut row_inv_sd: Vec<f32> = (0..cur_rows).map(|r| 0.8 + 0.05 * (r as f32)).collect();
        row_inv_sd[4] = 0.0_f32; // degenerate marker must be skipped cleanly

        for k in [1usize, 5usize, 9usize] {
            let mut q = vec![0.0_f32; padded_n * k];
            for s in 0..padded_n {
                for c in 0..k {
                    q[s * k + c] = (((s * 17 + c * 31) % 97) as f32 - 48.0) * 0.01;
                }
            }

            // Exact scalar reference: T = Z * Q, U = Z^T * T
            let mut ref_beta = vec![0.0_f32; cur_rows * k];
            let mut ref_u = vec![0.0_f64; padded_n * k];
            for r in 0..cur_rows {
                if row_inv_sd[r] == 0.0_f32 {
                    continue;
                }
                let lut = row_2bit_value_lut(row_flip[r], row_mean[r], row_inv_sd[r]);
                let row = &packed[r * bytes_per_snp..(r + 1) * bytes_per_snp];
                let mut t = vec![0.0_f64; k];
                for (b, &byte_u8) in row.iter().enumerate() {
                    let byte = byte_u8 as usize;
                    let vals = [
                        lut[byte & 3] as f64,
                        lut[(byte >> 2) & 3] as f64,
                        lut[(byte >> 4) & 3] as f64,
                        lut[byte >> 6] as f64,
                    ];
                    for lane in 0..4 {
                        let s = b * 4 + lane;
                        for c in 0..k {
                            t[c] += vals[lane] * (q[s * k + c] as f64);
                        }
                    }
                }
                for c in 0..k {
                    ref_beta[r * k + c] = t[c] as f32;
                }
                for (b, &byte_u8) in row.iter().enumerate() {
                    let byte = byte_u8 as usize;
                    let vals = [
                        lut[byte & 3] as f64,
                        lut[(byte >> 2) & 3] as f64,
                        lut[(byte >> 4) & 3] as f64,
                        lut[byte >> 6] as f64,
                    ];
                    for lane in 0..4 {
                        let s = b * 4 + lane;
                        for c in 0..k {
                            ref_u[s * k + c] += vals[lane] * (ref_beta[r * k + c] as f64);
                        }
                    }
                }
            }

            let mut got_u = vec![0.0_f64; padded_n * k];
            let mut got_beta = vec![-1.0_f32; cur_rows * k];
            cpu_2bit_ztz_chunk_multi_rhs(
                &packed,
                bytes_per_snp,
                0,
                cur_rows,
                None,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &q,
                k,
                &mut got_u,
                Some(&mut got_beta),
                None,
            );

            let max_beta_err = got_beta
                .iter()
                .zip(ref_beta.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_u_err = got_u
                .iter()
                .zip(ref_u.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_beta_err < 1e-3, "k={k} max_beta_err={max_beta_err}");
            assert!(max_u_err < 1e-2, "k={k} max_u_err={max_u_err}");
            for c in 0..k {
                assert_eq!(got_beta[4 * k + c], 0.0_f32);
            }
        }
    }

    #[test]
    fn test_rrblup_dual_fused_single_column_large_n_matches_reference() {
        // Exercises the large-N (bytes_per_snp >= 2048) tiled SoA kernel for single-column
        // RrblupDualFusedPcgOperator::apply and rrblup_dual_recover_beta_and_test_fused
        // across multi-chunk streaming offsets, zero-variance markers, and both 1-thread
        // and multi-thread execution.
        let bytes_per_snp = 2100usize; // 8,400 samples >= 8,192 threshold
        let n_samples = bytes_per_snp * 4;
        let m = 24usize;
        let block_rows = 10usize;
        let train_idx: Vec<usize> = (0..6720).collect();
        let test_idx: Vec<usize> = (6720..n_samples).collect();
        let n_train = train_idx.len();

        let mut packed = vec![0u8; m * bytes_per_snp];
        let mut state: u64 = 0x51A9_C0DE_1234_5678;
        for byte in &mut packed {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *byte = (state >> 56) as u8;
        }
        let row_flip: Vec<bool> = (0..m).map(|r| r % 3 == 0).collect();
        let row_mean: Vec<f32> = (0..m).map(|r| 0.35 + 0.05 * (r as f32)).collect();
        let mut row_inv_sd: Vec<f32> = (0..m).map(|r| 0.8 + 0.02 * (r as f32)).collect();
        row_inv_sd[4] = 0.0_f32;

        let mut input = vec![0.0_f32; n_train];
        for (i, v) in input.iter_mut().enumerate() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            *v = (u - 0.5) * 2.0 + if i % 17 == 0 { 0.1 } else { 0.0 };
        }
        let mean_in = (input.iter().map(|&v| v as f64).sum::<f64>() / (n_train as f64)) as f32;
        let alpha_c: Vec<f32> = input.iter().map(|&v| v - mean_in).collect();
        let lambda_use = 12.5_f32;
        let y_mean = 3.75_f64;
        let code4_lut = packed_byte_lut().code4;
        let stage_accum = Mutex::new(PcgStageTimingAccum::default());

        let mut ss_ref = 0.0_f64;
        let mut cap_ref = false;
        let mut ref_op = RrblupDualPcgOperator {
            source: RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            },
            n_samples,
            n_train,
            m,
            row_flip: &row_flip,
            row_mean: &row_mean,
            row_inv_sd: &row_inv_sd,
            sample_idx: &train_idx,
            full_sample_fast: false,
            packed_row_indices: None,
            block_rows,
            code4_lut: &code4_lut,
            pool: None,
            lambda_use,
            stage_timing: false,
            stage_accum: &stage_accum,
            block_buf: Vec::new(),
            tmp_buf: vec![0.0_f32; block_rows],
            q_buf: vec![0.0_f32; n_train],
            sum_ss_global: &mut ss_ref,
            sum_ss_captured: &mut cap_ref,
        };
        let mut out_ref = vec![0.0_f32; n_train];
        ref_op
            .apply(&input, &mut out_ref)
            .expect("ref single-col apply");
        assert!(cap_ref);

        let mut rec_src_ref = RrblupPcgSource::Resident {
            packed_flat: &packed,
            bytes_per_snp,
        };
        let (beta_ref, alpha_ref, pred_te_ref, ss_rec_ref) = rrblup_dual_recover_beta_and_test(
            &mut rec_src_ref,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &train_idx,
            false,
            &test_idx,
            false,
            None,
            block_rows,
            &alpha_c,
            y_mean,
            true,
            &code4_lut,
            None,
        )
        .expect("ref single-col recover");
        assert!((ss_rec_ref - ss_ref).abs() / ss_ref.abs().max(1.0) < 1e-6);

        let pool_1 = get_cached_pool(1).expect("1-thread pool");
        let pool_cases: [Option<&Arc<rayon::ThreadPool>>; 2] = [pool_1.as_ref(), None];

        for (case_idx, pool_opt) in pool_cases.iter().enumerate() {
            let mut ss_fused = 0.0_f64;
            let mut cap_fused = false;
            let mut fused_op = RrblupDualFusedPcgOperator::new(
                RrblupPcgSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp,
                },
                bytes_per_snp,
                n_train,
                m,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &train_idx,
                None,
                block_rows,
                *pool_opt,
                lambda_use,
                false,
                &stage_accum,
                &mut ss_fused,
                &mut cap_fused,
            )
            .expect("build fused single-col op");
            let mut out_fused = vec![0.0_f32; n_train];
            fused_op
                .apply(&input, &mut out_fused)
                .expect("fused single-col apply");
            assert!(cap_fused);
            assert!(
                (ss_fused - ss_ref).abs() / ss_ref.abs().max(1.0) < 1e-6,
                "case={case_idx} ss_fused={ss_fused} ss_ref={ss_ref}"
            );
            let out_norm = out_ref
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let out_rel_err = out_fused
                .iter()
                .zip(out_ref.iter())
                .map(|(&a, &b)| {
                    let d = (a as f64) - (b as f64);
                    d * d
                })
                .sum::<f64>()
                .sqrt()
                / out_norm;
            assert!(
                out_rel_err < 1e-5,
                "case={case_idx} out_rel_err={out_rel_err}"
            );

            let mut rec_src_f = RrblupPcgSource::Resident {
                packed_flat: &packed,
                bytes_per_snp,
            };
            let (beta_f, alpha_f, pred_te_f, ss_rec_f) = rrblup_dual_recover_beta_and_test_fused(
                &mut rec_src_f,
                bytes_per_snp,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &train_idx,
                &test_idx,
                None,
                block_rows,
                &alpha_c,
                y_mean,
                true,
                *pool_opt,
            )
            .expect("fused single-col recover");
            assert!(
                (ss_rec_f - ss_ref).abs() / ss_ref.abs().max(1.0) < 1e-6,
                "case={case_idx} ss_rec_f={ss_rec_f} ss_ref={ss_ref}"
            );
            assert_eq!(beta_f[4], 0.0_f32);
            let beta_norm = beta_ref
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let beta_rel_err = beta_f
                .iter()
                .zip(beta_ref.iter())
                .map(|(&a, &b)| {
                    let d = (a as f64) - (b as f64);
                    d * d
                })
                .sum::<f64>()
                .sqrt()
                / beta_norm;
            assert!(
                beta_rel_err < 1e-5,
                "case={case_idx} beta_rel_err={beta_rel_err}"
            );
            assert!(
                (alpha_f - alpha_ref).abs() < 1e-3,
                "case={case_idx} alpha_f={alpha_f} alpha_ref={alpha_ref}"
            );
            let pred_norm = pred_te_ref
                .iter()
                .map(|&v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let pred_rel_err = pred_te_f
                .iter()
                .zip(pred_te_ref.iter())
                .map(|(&a, &b)| {
                    let d = a - b;
                    d * d
                })
                .sum::<f64>()
                .sqrt()
                / pred_norm;
            assert!(
                pred_rel_err < 1e-5,
                "case={case_idx} pred_rel_err={pred_rel_err}"
            );
        }
    }

    #[test]
    fn test_rrblup_dual_nystrom_env_config_consistency() {
        let n = 1000usize;
        let m = 200_000usize;

        // auto + rank=64 => Forced(64) => active Nystrom
        let cfg = parse_rrblup_dual_nystrom_env(Some("auto"), Some("64"));
        assert_eq!(cfg, RrblupDualNystromEnvConfig::Forced { explicit_rank: Some(64) });
        assert_eq!(resolve_rrblup_dual_nystrom_from_env_config(cfg, n, m), Some(64));

        // nystrom + unset rank => Forced(None) => adaptive rank
        let cfg = parse_rrblup_dual_nystrom_env(Some("nystrom"), None);
        assert_eq!(cfg, RrblupDualNystromEnvConfig::Forced { explicit_rank: None });
        assert!(resolve_rrblup_dual_nystrom_from_env_config(cfg, n, m).is_some());

        // identity + rank=64 => Disabled => Identity (must NOT be treated as forced Nystrom)
        let cfg = parse_rrblup_dual_nystrom_env(Some("identity"), Some("64"));
        assert_eq!(cfg, RrblupDualNystromEnvConfig::Disabled);
        assert_eq!(resolve_rrblup_dual_nystrom_from_env_config(cfg, n, m), None);

        // nystrom + rank=0 => Disabled => Identity (must NOT be treated as forced Nystrom)
        let cfg = parse_rrblup_dual_nystrom_env(Some("nystrom"), Some("0"));
        assert_eq!(cfg, RrblupDualNystromEnvConfig::Disabled);
        assert_eq!(resolve_rrblup_dual_nystrom_from_env_config(cfg, n, m), None);

        // nystrom + unset rank on tiny n_train => resolved None (no false conflict)
        let cfg = parse_rrblup_dual_nystrom_env(Some("nystrom"), None);
        assert_eq!(resolve_rrblup_dual_nystrom_from_env_config(cfg, 4, m), None);

        // unset + unset => Auto
        let cfg = parse_rrblup_dual_nystrom_env(None, None);
        assert_eq!(cfg, RrblupDualNystromEnvConfig::Auto);
    }

    #[test]
    fn test_resolve_fp64_verify_status_rules() {
        assert_eq!(
            resolve_fp64_verify_status(PcgVerifyFp64Mode::Off, false, false),
            "skipped_off"
        );
        assert_eq!(
            resolve_fp64_verify_status(PcgVerifyFp64Mode::Auto, false, false),
            "skipped_auto"
        );
        assert_eq!(
            resolve_fp64_verify_status(PcgVerifyFp64Mode::Auto, true, false),
            "verified"
        );
        assert_eq!(
            resolve_fp64_verify_status(PcgVerifyFp64Mode::Auto, false, true),
            "failed"
        );
        assert_eq!(
            resolve_fp64_verify_status(PcgVerifyFp64Mode::Auto, true, true),
            "failed"
        );
        assert_eq!(
            resolve_fp64_verify_status(PcgVerifyFp64Mode::Always, true, false),
            "verified"
        );
        assert_eq!(
            resolve_fp64_verify_status(PcgVerifyFp64Mode::Always, false, false),
            "not_applicable"
        );
        assert_ne!(
            resolve_fp64_verify_status(PcgVerifyFp64Mode::Always, false, false),
            "skipped_auto"
        );
    }
}
