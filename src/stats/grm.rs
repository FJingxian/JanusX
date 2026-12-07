use numpy::ndarray::{Array1, Array2};
use numpy::PyArray1;
use numpy::PyUntypedArrayMethods;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::Bound;
use pyo3::BoundObject;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::bedmath::{adaptive_grm_block_rows, is_identity_indices, packed_byte_lut};
use crate::blas::{
    cblas_dsyrk_dispatch, cblas_sgemm_dispatch, cblas_ssyrk_dispatch, BlasThreadGuard, CblasInt,
    CBLAS_COL_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, CBLAS_UPPER,
};
use crate::decode::{
    apply_prepared_grm_stream_row_copy_f32 as decode_apply_prepared_grm_stream_row_copy_f32,
    decode_additive_grm_block_f32, decode_additive_grm_block_f64,
};
use crate::gfcore::{
    block_rows_from_memory_target_mb, parse_positive_env_f64, parse_positive_env_usize, read_fam,
    BedSnpIter,
};
use crate::stats_common::{
    check_ctrlc, env_truthy, get_cached_pool, map_err_string_to_py, parse_index_vec_i64,
};

#[inline]
fn normalize_plink_prefix_local(prefix: &str) -> String {
    let mut out = prefix.trim().to_string();
    let lower = out.to_ascii_lowercase();
    if lower.ends_with(".bed") || lower.ends_with(".bim") || lower.ends_with(".fam") {
        out.truncate(out.len().saturating_sub(4));
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_grm_block(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    row_flip_vec: &[bool],
    row_maf_vec: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    method: usize,
    eps: f32,
    code4_lut: &[[u8; 4]; 256],
    row_start: usize,
    row_end: usize,
    n: usize,
    out_block: &mut [f32],
    out_varsum: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    let cur_rows = row_end.saturating_sub(row_start);
    if cur_rows == 0 {
        return Ok(());
    }
    let _ = code4_lut;
    let mut dummy_rowsum = vec![0.0_f64; cur_rows];
    decode_additive_grm_block_f32(
        packed_flat,
        bytes_per_snp,
        n_samples,
        row_flip_vec,
        row_maf_vec,
        sample_idx,
        full_sample_fast,
        method,
        eps,
        row_start,
        row_end,
        n,
        out_block,
        out_varsum,
        dummy_rowsum.as_mut_slice(),
        pool,
    )
}

#[inline]
fn grm_packed_centered_varsum_full(
    row_maf_vec: &[f32],
    method: usize,
    full_sample_fast: bool,
) -> Result<f64, String> {
    if method != 1 || !full_sample_fast {
        return Ok(0.0_f64);
    }
    let mut acc = 0.0_f64;
    for &maf in row_maf_vec {
        let p = maf as f64;
        let v = 2.0_f64 * p * (1.0_f64 - p);
        if v.is_finite() && v > 0.0 {
            acc += v;
        }
    }
    if !(acc.is_finite() && acc > 0.0) {
        return Err("invalid centered GRM denominator: sum(2p(1-p)) <= 0".to_string());
    }
    Ok(acc)
}

#[inline]
fn grm_packed_cblas_flags() -> (bool, bool) {
    let cblas_copy_rhs = std::env::var("JX_GRM_PACKED_CBLAS_COPY_RHS")
        .ok()
        .map(|s| s.trim().eq_ignore_ascii_case("1") || s.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let cblas_force_tmp_accum = std::env::var("JX_GRM_PACKED_CBLAS_BETA0")
        .ok()
        .map(|s| {
            let t = s.trim().to_ascii_lowercase();
            matches!(t.as_str(), "1" | "true" | "yes" | "on")
        })
        .unwrap_or(false);
    (cblas_copy_rhs, cblas_force_tmp_accum)
}

#[inline]
fn adaptive_packed_local_xxt_rows(_n_samples: usize) -> usize {
    if let Ok(raw) = std::env::var("JX_GRM_PACKED_LOCAL_XXT_ROWS") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            return v; // 0 = no tiling, >0 = tile size
        }
    }

    // Default to 0 (no tiling): one SYRK call per block, matching the stream path.
    // f64 accumulator already provides sufficient precision for the f32→f64 merge.
    // Set JX_GRM_PACKED_LOCAL_XXT_ROWS to a power-of-two (e.g. 512) to enable
    // tiling for additional numerical stability at the cost of more BLAS calls.
    0
}

#[inline]
fn grm_packed_overlap_enabled_default() -> bool {
    if let Ok(raw) = std::env::var("JX_GRM_PACKED_OVERLAP") {
        let t = raw.trim().to_ascii_lowercase();
        return !matches!(t.as_str(), "0" | "false" | "no" | "off");
    }
    grm_overlap_enabled_default()
}

#[inline]
fn grm_packed_core_prelude(
    packed_flat: &[u8],
    n_samples: usize,
    row_flip_vec: &[bool],
    row_maf_vec: &[f32],
    sample_idx: &[usize],
    method: usize,
) -> Result<(usize, usize, usize, bool, f64), String> {
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }
    if method != 1 && method != 2 {
        return Err(format!(
            "unsupported method={method}; expected 1 (centered) or 2 (standardized)"
        ));
    }
    let m = row_flip_vec.len();
    if m == 0 {
        return Err("packed must contain at least one SNP row".to_string());
    }
    if row_maf_vec.len() != m {
        return Err(format!(
            "row_maf length mismatch: got {}, expected {m}",
            row_maf_vec.len()
        ));
    }
    if sample_idx.is_empty() {
        return Err("sample_indices must not be empty".to_string());
    }
    if let Some(&bad) = sample_idx.iter().find(|&&sid| sid >= n_samples) {
        return Err(format!("sample index out of range: {bad} >= {n_samples}"));
    }
    let bytes_per_snp = n_samples.div_ceil(4);
    let expected_len = m
        .checked_mul(bytes_per_snp)
        .ok_or_else(|| "packed length overflow".to_string())?;
    if packed_flat.len() != expected_len {
        return Err(format!(
            "packed length mismatch: got {}, expected {expected_len}",
            packed_flat.len()
        ));
    }

    let n = sample_idx.len();
    let full_sample_fast = is_identity_indices(sample_idx, n_samples);
    let varsum_full = grm_packed_centered_varsum_full(row_maf_vec, method, full_sample_fast)?;
    Ok((m, bytes_per_snp, n, full_sample_fast, varsum_full))
}

#[allow(clippy::too_many_arguments)]
fn grm_packed_f32_core_impl<P>(
    packed_flat: &[u8],
    n_samples: usize,
    row_flip_vec: &[bool],
    row_maf_vec: &[f32],
    sample_idx: &[usize],
    method: usize,
    block_cols: usize,
    threads: usize,
    progress_every: usize,
    mut progress: Option<P>,
) -> Result<(Vec<f32>, Vec<f64>, f64), String>
where
    P: FnMut(usize, usize) -> Result<(), String>,
{
    let (m, bytes_per_snp, n, full_sample_fast, varsum_full) = grm_packed_core_prelude(
        packed_flat,
        n_samples,
        row_flip_vec,
        row_maf_vec,
        sample_idx,
        method,
    )?;

    // Thread split for pipeline: decode_threads (producer, rayon) vs blas_threads (consumer)
    let total_threads = effective_threads(threads);
    let overlap_enabled = grm_overlap_enabled_default();
    let decode_threads_hint = grm_decode_threads(total_threads, overlap_enabled);
    // Pipeline overlap: on by default (matching stream path), can be disabled
    // via JX_GRM_PACKED_PIPELINE=0 or JX_GRM_STREAM_OVERLAP=0.
    // On macOS, BLAS uses AMX (independent of CPU), so decode (rayon) and
    // SYRK (AMX) do not contend. On other platforms, disable if BLAS competes.
    let packed_pipeline_env = std::env::var("JX_GRM_PACKED_PIPELINE")
        .ok()
        .map(|s| {
            let t = s.trim().to_ascii_lowercase();
            !matches!(t.as_str(), "0" | "false" | "no" | "off")
        })
        .unwrap_or(true);
    let can_pipeline = packed_pipeline_env && overlap_enabled && total_threads > 1 && m > 1024;
    let decode_threads = if can_pipeline {
        decode_threads_hint.max(1)
    } else {
        1usize
    };
    let blas_threads = if decode_threads > 1 {
        grm_blas_threads(total_threads, decode_threads, overlap_enabled)
    } else {
        total_threads.max(1)
    };

    let decode_pool = if decode_threads > 1 {
        get_cached_pool(decode_threads).map_err(|e| e.to_string())?
    } else {
        get_cached_pool(threads).map_err(|e| e.to_string())?
    };

    let row_step = adaptive_grm_block_rows(
        block_cols.max(1),
        m.max(1),
        n,
        if full_sample_fast { 0 } else { n_samples },
        threads,
    )
    .max(1);
    let notify_step = if progress_every == 0 {
        row_step
    } else {
        progress_every.max(1)
    };
    let (cblas_copy_rhs, cblas_force_tmp_accum) = grm_packed_cblas_flags();
    let local_xxt_rows = adaptive_packed_local_xxt_rows(n);
    let eps = 1e-12_f32;

    // --- output buffers ---
    let _blas_guard = BlasThreadGuard::enter(blas_threads.max(1));
    let mut grm = Vec::<f64>::with_capacity(n * n);
    let grm_ptr = grm.as_mut_ptr();
    let mut grm_tmp = vec![0.0_f32; n * n];
    let mut varsum_acc = varsum_full;
    let mut row_sum_all = vec![0.0_f64; m];

    if !can_pipeline {
        // ---- serial fallback (original path) ----
        let mut block = vec![0.0_f32; row_step * n];
        let mut last_notified = 0usize;
        let mut is_first_block = true;

        for row_start in (0..m).step_by(row_step) {
            let row_end = (row_start + row_step).min(m);
            let cur_rows = row_end - row_start;
            let mut block_varsum = vec![0.0_f64; cur_rows];
            let mut block_rowsum = vec![0.0_f64; cur_rows];
            decode_additive_grm_block_f32(
                packed_flat,
                bytes_per_snp,
                n_samples,
                row_flip_vec,
                row_maf_vec,
                sample_idx,
                full_sample_fast,
                method,
                eps,
                row_start,
                row_end,
                n,
                &mut block[..cur_rows * n],
                block_varsum.as_mut_slice(),
                block_rowsum.as_mut_slice(),
                decode_pool.as_ref(),
            )?;

            grm_rankk_update_raw_mixed_f32_to_f64(
                grm_ptr,
                &block[..cur_rows * n],
                cur_rows,
                n,
                GrmAccumMode::Syrk,
                cblas_copy_rhs,
                is_first_block,
                cblas_force_tmp_accum,
                local_xxt_rows,
                &mut grm_tmp,
            )?;
            is_first_block = false;
            if method == 1 && !full_sample_fast {
                varsum_acc += block_varsum.iter().sum::<f64>();
            }
            row_sum_all[row_start..row_end].copy_from_slice(&block_rowsum);

            let done = row_end;
            if (done >= last_notified.saturating_add(notify_step)) || (done == m) {
                last_notified = done;
                if let Some(cb) = progress.as_mut() {
                    cb(done, m)?;
                }
            }
        }

        let scale = if method == 1 {
            if !(varsum_acc.is_finite() && varsum_acc > 0.0) {
                return Err("invalid centered GRM denominator in subset path".to_string());
            }
            varsum_acc
        } else {
            m as f64
        };
        if !(scale.is_finite() && scale > 0.0) {
            return Err("invalid GRM scale factor".to_string());
        }
        let inv_scale = 1.0_f64 / scale;
        unsafe {
            grm_scale_and_symmetrize_raw_f64(grm_ptr, n, inv_scale);
            grm.set_len(n * n);
        }
        let varsum_ret = if method == 1 { varsum_acc } else { m as f64 };
        drop(grm_tmp);
        drop(block);
        let grm_f32: Vec<f32> = grm.into_iter().map(|v| v as f32).collect();
        return Ok((grm_f32, row_sum_all, varsum_ret));
    }

    // ============================================================
    // Pipeline path: double-buffer overlap of decode (producer)
    // and GEMM accumulate (consumer).
    // ============================================================

    // Per-chunk buffer
    struct Chunk {
        data: Vec<f32>,   // row_step * n
        varsum: Vec<f64>, // row_step
        rowsum: Vec<f64>, // row_step
        start: usize,
        rows: usize,
    }

    let buf_depth = 2usize;
    let make_chunk = || Chunk {
        data: vec![0.0_f32; row_step * n],
        varsum: vec![0.0_f64; row_step],
        rowsum: vec![0.0_f64; row_step],
        start: 0usize,
        rows: 0usize,
    };

    // Producer: decodes blocks from packed BED
    let mut next_start = 0usize;
    let producer = |buf: &mut Chunk| -> bool {
        if next_start >= m {
            return false;
        }
        let row_end = (next_start + row_step).min(m);
        let cur_rows = row_end - next_start;
        buf.start = next_start;
        buf.rows = cur_rows;
        decode_additive_grm_block_f32(
            packed_flat,
            bytes_per_snp,
            n_samples,
            row_flip_vec,
            row_maf_vec,
            sample_idx,
            full_sample_fast,
            method,
            eps,
            next_start,
            row_end,
            n,
            &mut buf.data[..cur_rows * n],
            &mut buf.varsum[..cur_rows],
            &mut buf.rowsum[..cur_rows],
            decode_pool.as_ref(),
        )
        .expect("packed GRM producer decode failed");
        next_start = row_end;
        next_start < m
    };

    // Consumer: GEMM accumulate on decoded blocks
    let mut is_first_block = true;
    let mut last_notified = 0usize;
    let mut done_rows = 0usize;
    let consumer = |buf: &mut Chunk| {
        let cur_rows = buf.rows;
        let cur_block = &buf.data[..cur_rows * n];
        grm_rankk_update_raw_mixed_f32_to_f64(
            grm_ptr,
            cur_block,
            cur_rows,
            n,
            GrmAccumMode::Syrk,
            cblas_copy_rhs,
            is_first_block,
            cblas_force_tmp_accum,
            local_xxt_rows,
            &mut grm_tmp,
        )?;
        is_first_block = false;
        if method == 1 && !full_sample_fast {
            varsum_acc += buf.varsum[..cur_rows].iter().sum::<f64>();
        }
        let row_end = buf.start + cur_rows;
        row_sum_all[buf.start..row_end].copy_from_slice(&buf.rowsum[..cur_rows]);
        done_rows = row_end;

        if (done_rows >= last_notified.saturating_add(notify_step)) || (done_rows >= m) {
            last_notified = done_rows;
            if let Some(cb) = progress.as_mut() {
                cb(done_rows, m)?;
            }
        }
        Ok::<(), String>(())
    };

    // Producer uses rayon global pool for parallel decode;
    // consumer uses BLAS with blas_threads (AMX on Apple Silicon).
    // These are independent hardware resources, so overlap is effective.
    crate::pipeline::run_double_buffer(buf_depth, make_chunk, producer, consumer)?;

    let scale = if method == 1 {
        if !(varsum_acc.is_finite() && varsum_acc > 0.0) {
            return Err(
                "invalid centered GRM denominator in pipelined packed subset path".to_string(),
            );
        }
        varsum_acc
    } else {
        m as f64
    };
    if !(scale.is_finite() && scale > 0.0) {
        return Err("invalid GRM scale factor".to_string());
    }
    let inv_scale = 1.0_f64 / scale;
    unsafe {
        grm_scale_and_symmetrize_raw_f64(grm_ptr, n, inv_scale);
        grm.set_len(n * n);
    }
    let varsum_ret = if method == 1 { varsum_acc } else { m as f64 };
    drop(grm_tmp);
    let grm_f32: Vec<f32> = grm.into_iter().map(|v| v as f32).collect();
    Ok((grm_f32, row_sum_all, varsum_ret))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn grm_packed_f64_core_impl<P>(
    packed_flat: &[u8],
    n_samples: usize,
    row_flip_vec: &[bool],
    row_maf_vec: &[f32],
    sample_idx: &[usize],
    method: usize,
    block_cols: usize,
    threads: usize,
    progress_every: usize,
    mut progress: Option<P>,
) -> Result<(Vec<f64>, Vec<f64>, f64), String>
where
    P: FnMut(usize, usize) -> Result<(), String>,
{
    let (m, bytes_per_snp, n, full_sample_fast, varsum_full) = grm_packed_core_prelude(
        packed_flat,
        n_samples,
        row_flip_vec,
        row_maf_vec,
        sample_idx,
        method,
    )?;
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let row_step = adaptive_grm_block_rows(
        block_cols.max(1),
        m.max(1),
        n,
        if full_sample_fast { 0 } else { n_samples },
        threads,
    )
    .max(1);
    let notify_step = if progress_every == 0 {
        row_step
    } else {
        progress_every.max(1)
    };
    let (cblas_copy_rhs, cblas_force_tmp_accum) = grm_packed_cblas_flags();

    let _blas_guard = BlasThreadGuard::enter(threads.max(1));
    let mut grm = vec![0.0_f64; n * n];
    let mut block = vec![0.0_f64; row_step * n];
    let mut varsum_acc = varsum_full;
    let eps = 1e-12_f64;
    let mut row_sum_all = vec![0.0_f64; m];
    let mut last_notified = 0usize;
    let mut is_first_block = true;

    for row_start in (0..m).step_by(row_step) {
        let row_end = (row_start + row_step).min(m);
        let cur_rows = row_end - row_start;
        let mut block_varsum = vec![0.0_f64; cur_rows];
        let mut block_rowsum = vec![0.0_f64; cur_rows];
        decode_additive_grm_block_f64(
            packed_flat,
            bytes_per_snp,
            n_samples,
            row_flip_vec,
            row_maf_vec,
            sample_idx,
            full_sample_fast,
            method,
            eps,
            row_start,
            row_end,
            n,
            &mut block[..cur_rows * n],
            block_varsum.as_mut_slice(),
            block_rowsum.as_mut_slice(),
            pool.as_ref(),
        )?;

        grm_rankk_update_f64(
            &mut grm,
            &block[..cur_rows * n],
            cur_rows,
            n,
            cblas_copy_rhs,
            is_first_block,
            cblas_force_tmp_accum,
        )?;
        is_first_block = false;
        if method == 1 && !full_sample_fast {
            varsum_acc += block_varsum.iter().sum::<f64>();
        }
        row_sum_all[row_start..row_end].copy_from_slice(&block_rowsum);

        let done = row_end;
        if (done >= last_notified.saturating_add(notify_step)) || (done == m) {
            last_notified = done;
            if let Some(cb) = progress.as_mut() {
                cb(done, m)?;
            }
        }
    }

    let scale = if method == 1 {
        if !(varsum_acc.is_finite() && varsum_acc > 0.0) {
            return Err("invalid centered GRM denominator in subset path".to_string());
        }
        varsum_acc
    } else {
        m as f64
    };
    if !(scale.is_finite() && scale > 0.0) {
        return Err("invalid GRM scale factor".to_string());
    }
    let inv_scale = 1.0_f64 / scale;
    for i in 0..n {
        let ii = i * n + i;
        grm[ii] *= inv_scale;
        for j in 0..i {
            let idx_lo = i * n + j;
            let idx_up = j * n + i;
            let v = grm[idx_lo] * inv_scale;
            grm[idx_lo] = v;
            grm[idx_up] = v;
        }
    }
    let varsum_ret = if method == 1 { varsum_acc } else { m as f64 };
    Ok((grm, row_sum_all, varsum_ret))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn grm_packed_f32_with_stats_impl<'py>(
    py: Python<'py>,
    packed: PyReadonlyArray2<'py, u8>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    method: usize,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f64>>, f64)> {
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("n_samples must be > 0"));
    }
    let packed_arr = packed.as_array();
    if packed_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err(
            "packed must be 2D (m, bytes_per_snp)",
        ));
    }
    let m = packed_arr.shape()[0];
    if m == 0 {
        return Err(PyRuntimeError::new_err(
            "packed must contain at least one SNP row",
        ));
    }
    let bytes_per_snp = packed_arr.shape()[1];
    let expected_bps = n_samples.div_ceil(4);
    if bytes_per_snp != expected_bps {
        return Err(PyRuntimeError::new_err(format!(
            "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps} for n_samples={n_samples}"
        )));
    }
    let row_flip_vec: Cow<[bool]> = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &row_flip.as_array(),
        )),
    };
    let row_maf_vec: Cow<[f32]> = match crate::stats_common::array_standard_slice(&row_maf) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &row_maf.as_array(),
        )),
    };
    if row_flip_vec.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_flip length mismatch: got {}, expected {m}",
            row_flip_vec.len()
        )));
    }
    if row_maf_vec.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_maf length mismatch: got {}, expected {m}",
            row_maf_vec.len()
        )));
    }
    let sample_idx: Vec<usize> = if let Some(sidx) = sample_indices {
        parse_index_vec_i64(sidx.as_slice()?, n_samples, "sample_indices")?
    } else {
        (0..n_samples).collect()
    };
    let n = sample_idx.len();
    if n == 0 {
        return Err(PyRuntimeError::new_err("sample_indices must not be empty"));
    }
    let packed_flat: Cow<[u8]> = match crate::stats_common::array_standard_slice(&packed) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&packed_arr)),
    };

    let (grm_vec, row_sum_vec, varsum_ret) = py
        .detach(move || -> Result<(Vec<f32>, Vec<f64>, f64), String> {
            let progress = move |done: usize, total: usize| -> Result<(), String> {
                if let Some(cb) = progress_callback.as_ref() {
                    Python::attach(|py2| -> PyResult<()> {
                        py2.check_signals()?;
                        cb.call1(py2, (done, total))?;
                        Ok(())
                    })
                    .map_err(|e| e.to_string())?;
                } else {
                    Python::attach(|py2| py2.check_signals()).map_err(|e| e.to_string())?;
                }
                Ok(())
            };
            grm_packed_f32_core_impl(
                packed_flat.as_ref(),
                n_samples,
                row_flip_vec.as_ref(),
                row_maf_vec.as_ref(),
                sample_idx.as_slice(),
                method,
                block_cols,
                threads,
                progress_every,
                Some(progress),
            )
        })
        .map_err(map_err_string_to_py)?;

    let grm_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((n, n), grm_vec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    let row_sum_arr = PyArray1::from_owned_array(py, Array1::from_vec(row_sum_vec)).into_bound();
    Ok((grm_arr, row_sum_arr, varsum_ret))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn grm_packed_f64_with_stats_impl<'py>(
    py: Python<'py>,
    packed: PyReadonlyArray2<'py, u8>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    method: usize,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>, f64)> {
    if method != 1 && method != 2 {
        return Err(PyRuntimeError::new_err(format!(
            "unsupported method={method}; additive GRM supports 1 (centered additive) or 2 (standardized additive)"
        )));
    }
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("n_samples must be > 0"));
    }
    let packed_arr = packed.as_array();
    if packed_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err(
            "packed must be 2D (m, bytes_per_snp)",
        ));
    }
    let m = packed_arr.shape()[0];
    if m == 0 {
        return Err(PyRuntimeError::new_err(
            "packed must contain at least one SNP row",
        ));
    }
    let bytes_per_snp = packed_arr.shape()[1];
    let expected_bps = n_samples.div_ceil(4);
    if bytes_per_snp != expected_bps {
        return Err(PyRuntimeError::new_err(format!(
            "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps} for n_samples={n_samples}"
        )));
    }
    let row_flip_vec: Cow<[bool]> = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &row_flip.as_array(),
        )),
    };
    let row_maf_vec: Cow<[f32]> = match crate::stats_common::array_standard_slice(&row_maf) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &row_maf.as_array(),
        )),
    };
    if row_flip_vec.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_flip length mismatch: got {}, expected {m}",
            row_flip_vec.len()
        )));
    }
    if row_maf_vec.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_maf length mismatch: got {}, expected {m}",
            row_maf_vec.len()
        )));
    }
    let sample_idx: Vec<usize> = if let Some(sidx) = sample_indices {
        parse_index_vec_i64(sidx.as_slice()?, n_samples, "sample_indices")?
    } else {
        (0..n_samples).collect()
    };
    let n = sample_idx.len();
    if n == 0 {
        return Err(PyRuntimeError::new_err("sample_indices must not be empty"));
    }
    let packed_flat: Cow<[u8]> = match crate::stats_common::array_standard_slice(&packed) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&packed_arr)),
    };

    let (grm_vec, row_sum_vec, varsum_ret) = py
        .detach(move || -> Result<(Vec<f64>, Vec<f64>, f64), String> {
            let progress = move |done: usize, total: usize| -> Result<(), String> {
                if let Some(cb) = progress_callback.as_ref() {
                    Python::attach(|py2| -> PyResult<()> {
                        py2.check_signals()?;
                        cb.call1(py2, (done, total))?;
                        Ok(())
                    })
                    .map_err(|e| e.to_string())?;
                } else {
                    Python::attach(|py2| py2.check_signals()).map_err(|e| e.to_string())?;
                }
                Ok(())
            };
            grm_packed_f64_core_impl(
                packed_flat.as_ref(),
                n_samples,
                row_flip_vec.as_ref(),
                row_maf_vec.as_ref(),
                sample_idx.as_slice(),
                method,
                block_cols,
                threads,
                progress_every,
                Some(progress),
            )
        })
        .map_err(map_err_string_to_py)?;

    let grm_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((n, n), grm_vec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    let row_sum_arr = PyArray1::from_owned_array(py, Array1::from_vec(row_sum_vec)).into_bound();
    Ok((grm_arr, row_sum_arr, varsum_ret))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn grm_packed_f64_core_no_progress(
    packed_flat: &[u8],
    n_samples: usize,
    row_flip_vec: &[bool],
    row_maf_vec: &[f32],
    sample_idx: &[usize],
    method: usize,
    block_cols: usize,
    threads: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let progress: Option<fn(usize, usize) -> Result<(), String>> = None;
    grm_packed_f64_core_impl(
        packed_flat,
        n_samples,
        row_flip_vec,
        row_maf_vec,
        sample_idx,
        method,
        block_cols,
        threads,
        0,
        progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn grm_packed_f64_from_stats_rust(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    sample_indices: &[usize],
    method: usize,
    block_cols: usize,
    threads: usize,
) -> Result<(Vec<f64>, f64), String> {
    let expected_bps = n_samples.div_ceil(4);
    if bytes_per_snp != expected_bps {
        return Err(format!(
            "bytes_per_snp mismatch: got {bytes_per_snp}, expected {expected_bps}"
        ));
    }
    let (grm, _row_sum, varsum) = grm_packed_f64_core_no_progress(
        packed_flat,
        n_samples,
        row_flip,
        row_maf,
        sample_indices,
        method,
        block_cols,
        effective_threads(threads),
    )?;
    Ok((grm, varsum))
}

#[inline]
fn decode_grm_stream_block_into_f32(
    it: &mut BedSnpIter,
    out_block: &mut [f32],
    row_step: usize,
    n_samples: usize,
    method: usize,
    maf_thr: f32,
    miss_thr: f32,
    eps: f32,
) -> (usize, usize, f64, bool) {
    let mut cur_rows = 0usize;
    let mut scanned_add = 0usize;
    let mut varsum_add = 0.0_f64;
    let mut reached_eof = false;
    let mut raw_row = vec![0.0_f32; n_samples];
    while cur_rows < row_step {
        let Some((_snp_idx, alt_sum, non_missing)) =
            it.next_snp_raw_into_with_stats(raw_row.as_mut_slice())
        else {
            reached_eof = true;
            break;
        };
        scanned_add = scanned_add.saturating_add(1);
        let Some((prep, var)) = grm_stream_row_prepare_from_stats_f32(
            method,
            maf_thr,
            miss_thr,
            eps,
            n_samples,
            alt_sum,
            non_missing,
        ) else {
            continue;
        };
        let dst = &mut out_block[cur_rows * n_samples..(cur_rows + 1) * n_samples];
        apply_grm_stream_prepared_row_copy_f32(raw_row.as_slice(), dst, prep);
        if method == 1 {
            varsum_add += var;
        }
        cur_rows += 1;
    }
    (cur_rows, scanned_add, varsum_add, reached_eof)
}

#[inline]
fn decode_grm_stream_block_parallel_into_f32(
    it: &mut BedSnpIter,
    out_block: &mut [f32],
    row_step: usize,
    n_samples: usize,
    method: usize,
    maf_thr: f32,
    miss_thr: f32,
    eps: f32,
    decode_batch_snps: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> (usize, usize, f64, bool) {
    let mut cur_rows = 0usize;
    let mut scanned_add = 0usize;
    let mut varsum_add = 0.0_f64;
    let mut reached_eof = false;
    let n_total = it.n_snps();
    let batch_cap = decode_batch_snps.max(1);
    let mut keep_flags = vec![0_u8; batch_cap];
    let mut vars = vec![0.0_f64; batch_cap];
    let mut preps = vec![
        GrmStreamRowPreparedF32 {
            mean_g: 0.0_f32,
            std_scale: 1.0_f32,
            flip_major: false,
        };
        batch_cap
    ];
    let mut raw_batch = vec![0.0_f32; batch_cap * n_samples];

    while cur_rows < row_step {
        let base = it.cursor();
        if base >= n_total {
            reached_eof = true;
            break;
        }
        if it.ensure_window_for_snp(base).is_err() {
            reached_eof = true;
            break;
        }
        let need_rows = row_step - cur_rows;
        let mapped_rows = it.mapped_contiguous_snps_from(base);
        let scan_rows = (n_total - base)
            .min(batch_cap)
            .min(need_rows)
            .min(mapped_rows.max(1));
        if scan_rows == 0 {
            reached_eof = true;
            break;
        }

        keep_flags[..scan_rows].fill(0);
        vars[..scan_rows].fill(0.0_f64);
        let raw_slice = &mut raw_batch[..scan_rows * n_samples];

        let mut run = || {
            let it_ref: &BedSnpIter = &*it;
            raw_slice
                .par_chunks_mut(n_samples)
                .zip(keep_flags[..scan_rows].par_iter_mut())
                .zip(vars[..scan_rows].par_iter_mut())
                .zip(preps[..scan_rows].par_iter_mut())
                .enumerate()
                .for_each(|(off, (((row_raw, keep_dst), var_dst), prep_dst))| {
                    let snp_idx = base + off;
                    let Some((alt_sum, non_missing)) =
                        it_ref.decode_snp_raw_into_with_stats_at(snp_idx, row_raw)
                    else {
                        return;
                    };
                    let Some((prep, var)) = grm_stream_row_prepare_from_stats_f32(
                        method,
                        maf_thr,
                        miss_thr,
                        eps,
                        n_samples,
                        alt_sum,
                        non_missing,
                    ) else {
                        return;
                    };
                    *keep_dst = 1;
                    *var_dst = var;
                    *prep_dst = prep;
                });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }

        let mut kept_rows = 0usize;
        for read in 0..scan_rows {
            if keep_flags[read] == 0 {
                continue;
            }
            let src0 = read * n_samples;
            let dst0 = (cur_rows + kept_rows) * n_samples;
            let src = &raw_slice[src0..src0 + n_samples];
            let dst = &mut out_block[dst0..dst0 + n_samples];
            apply_grm_stream_prepared_row_copy_f32(src, dst, preps[read]);
            if method == 1 {
                varsum_add += vars[read];
            }
            kept_rows += 1;
        }
        cur_rows += kept_rows;

        scanned_add = scanned_add.saturating_add(scan_rows);
        it.set_cursor(base + scan_rows);
        if base + scan_rows >= n_total {
            reached_eof = true;
            break;
        }
    }

    (cur_rows, scanned_add, varsum_add, reached_eof)
}

#[inline]
fn decode_grm_stream_block_dispatch_f32(
    it: &mut BedSnpIter,
    out_block: &mut [f32],
    row_step: usize,
    n_samples: usize,
    method: usize,
    maf_thr: f32,
    miss_thr: f32,
    eps: f32,
    parallel_decode: bool,
    decode_batch_snps: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> (usize, usize, f64, bool) {
    if parallel_decode {
        decode_grm_stream_block_parallel_into_f32(
            it,
            out_block,
            row_step,
            n_samples,
            method,
            maf_thr,
            miss_thr,
            eps,
            decode_batch_snps,
            pool,
        )
    } else {
        decode_grm_stream_block_into_f32(
            it, out_block, row_step, n_samples, method, maf_thr, miss_thr, eps,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GrmAccumMode {
    Auto,
    Syrk,
    Gemm,
}

#[derive(Clone, Copy, Debug)]
struct GrmStreamRowPreparedF32 {
    mean_g: f32,
    std_scale: f32,
    flip_major: bool,
}

#[derive(Debug)]
struct GrmStreamPreStatsF32 {
    keep_indices: Vec<usize>,
    prepared_rows: Vec<GrmStreamRowPreparedF32>,
    eff_m: usize,
    varsum: f64,
}

#[inline]
fn grm_stream_requires_extra_filters(snps_only: bool, het_threshold: f32) -> bool {
    // A heterozygosity threshold of 1.0 cannot reject a row because the rate
    // is bounded by one. Treat the CLI default as no extra filter so the
    // fused single-pass stream can handle it without a prepared-row scan.
    snps_only || (het_threshold > 0.0_f32 && het_threshold < 1.0_f32)
}

#[inline]
fn parse_grm_accum_mode(raw: &str) -> Result<GrmAccumMode, String> {
    let m = raw.trim().to_ascii_lowercase();
    match m.as_str() {
        "" | "auto" => Ok(GrmAccumMode::Auto),
        "syrk" => Ok(GrmAccumMode::Syrk),
        "gemm" => Ok(GrmAccumMode::Gemm),
        _ => Err(format!(
            "unsupported accumulation mode='{raw}', expected one of: auto, syrk, gemm"
        )),
    }
}

#[inline]
fn grm_accum_mode_from_env(preferred_var: &str) -> Result<GrmAccumMode, String> {
    if let Ok(raw) = std::env::var(preferred_var) {
        return parse_grm_accum_mode(&raw);
    }
    if let Ok(raw) = std::env::var("JX_GRM_ACCUM") {
        return parse_grm_accum_mode(&raw);
    }
    // Default to SYRK to avoid auto-probe overhead in repeated GRM builds.
    // Use JX_GRM_*_ACCUM=auto/gemm to override when needed.
    Ok(GrmAccumMode::Syrk)
}

#[inline]
fn grm_accum_mode_name(mode: GrmAccumMode) -> &'static str {
    match mode {
        GrmAccumMode::Auto => "auto",
        GrmAccumMode::Syrk => "syrk",
        GrmAccumMode::Gemm => "gemm",
    }
}

#[inline]
fn grm_stream_site_passes_snp_only(site: &crate::gfcore::SiteInfo) -> bool {
    crate::gfreader::is_simple_snp_allele(&site.ref_allele)
        && crate::gfreader::is_simple_snp_allele(&site.alt_allele)
}

#[inline]
fn grm_stream_row_prepare_from_counts_f32(
    method: usize,
    maf_thr: f32,
    miss_thr: f32,
    het_thr: f32,
    require_simple_snp: bool,
    site_passes_snp_only: bool,
    eps: f32,
    n_samples: usize,
    mut alt_sum: f64,
    non_missing: usize,
    het_count: usize,
) -> Option<(GrmStreamRowPreparedF32, f64)> {
    if require_simple_snp && !site_passes_snp_only {
        return None;
    }
    if het_thr > 0.0_f32 && non_missing > 0 {
        let het_rate = (het_count as f64) / (non_missing as f64);
        if !crate::gfreader::rate_within_threshold(het_rate, het_thr) {
            return None;
        }
    }
    if n_samples == 0 {
        return None;
    }
    let missing_rate = 1.0_f64 - (non_missing as f64 / n_samples as f64);
    if !crate::gfreader::rate_within_threshold(missing_rate, miss_thr) {
        return None;
    }
    if non_missing == 0 {
        if maf_thr > 0.0_f32 {
            return None;
        }
        let prep = GrmStreamRowPreparedF32 {
            mean_g: 0.0_f32,
            std_scale: if method == 2 { 0.0_f32 } else { 1.0_f32 },
            flip_major: false,
        };
        return Some((prep, 0.0_f64));
    }

    let mut alt_freq = alt_sum / (2.0_f64 * non_missing as f64);
    let flip_major = alt_freq > 0.5_f64;
    if flip_major {
        alt_sum = 2.0_f64 * non_missing as f64 - alt_sum;
        alt_freq = alt_sum / (2.0_f64 * non_missing as f64);
    }
    if !crate::gfreader::maf_passes_threshold_from_counts(alt_sum, non_missing, maf_thr) {
        return None;
    }

    let mean_g = (alt_sum / non_missing as f64) as f32;
    let var = (2.0_f64 * alt_freq * (1.0_f64 - alt_freq)).max(0.0_f64);
    let std_scale = if method == 2 {
        if var > eps as f64 {
            (1.0_f64 / var.sqrt()) as f32
        } else {
            0.0_f32
        }
    } else {
        1.0_f32
    };

    let prep = GrmStreamRowPreparedF32 {
        mean_g,
        std_scale,
        flip_major,
    };
    Some((prep, var))
}

#[inline]
fn grm_stream_row_prepare_from_stats_f32(
    method: usize,
    maf_thr: f32,
    miss_thr: f32,
    eps: f32,
    n_samples: usize,
    alt_sum: f64,
    non_missing: usize,
) -> Option<(GrmStreamRowPreparedF32, f64)> {
    grm_stream_row_prepare_from_counts_f32(
        method,
        maf_thr,
        miss_thr,
        0.0_f32,
        false,
        true,
        eps,
        n_samples,
        alt_sum,
        non_missing,
        0usize,
    )
}

#[inline]
fn apply_grm_stream_prepared_row_copy_f32(
    src: &[f32],
    dst: &mut [f32],
    prep: GrmStreamRowPreparedF32,
) {
    decode_apply_prepared_grm_stream_row_copy_f32(
        src,
        dst,
        prep.mean_g,
        prep.std_scale,
        prep.flip_major,
    );
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[inline]
unsafe fn grm_accum_upper_f32_tmp_into_f64(
    grm_ptr: *mut f64,
    tmp: &[f32],
    n: usize,
    is_first_block: bool,
) {
    for col in 0..n {
        for row in 0..=col {
            let idx = row + col * n;
            let dst = grm_ptr.add(idx);
            let v = tmp[idx] as f64;
            if is_first_block {
                std::ptr::write(dst, v);
            } else {
                std::ptr::write(dst, *dst + v);
            }
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[inline]
unsafe fn grm_accum_lower_f32_tmp_into_f64(
    grm_ptr: *mut f64,
    tmp: &[f32],
    n: usize,
    is_first_block: bool,
) {
    for i in 0..n {
        for j in 0..=i {
            let idx = i * n + j;
            let dst = grm_ptr.add(idx);
            let v = tmp[idx] as f64;
            if is_first_block {
                std::ptr::write(dst, v);
            } else {
                std::ptr::write(dst, *dst + v);
            }
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[inline]
unsafe fn grm_rankk_update_cblas_raw_mixed_f32_to_f64(
    grm_ptr: *mut f64,
    block: &[f32],
    cur_rows: usize,
    n: usize,
    copy_rhs: bool,
    is_first_block: bool,
    tmp: &mut [f32],
) {
    let _ = copy_rhs;
    debug_assert!(tmp.len() >= n.saturating_mul(n));
    let tmp = &mut tmp[..n * n];
    tmp.fill(0.0_f32);
    cblas_ssyrk_dispatch(
        CBLAS_COL_MAJOR,
        CBLAS_UPPER,
        CBLAS_NO_TRANS,
        n as CblasInt,
        cur_rows as CblasInt,
        1.0,
        block.as_ptr(),
        n as CblasInt,
        0.0,
        tmp.as_mut_ptr(),
        n as CblasInt,
    );
    grm_accum_upper_f32_tmp_into_f64(grm_ptr, tmp, n, is_first_block);
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[inline]
unsafe fn grm_rankk_update_cblas_raw_gemm_mixed_f32_to_f64(
    grm_ptr: *mut f64,
    block: &[f32],
    cur_rows: usize,
    n: usize,
    is_first_block: bool,
    tmp: &mut [f32],
) {
    debug_assert!(tmp.len() >= n.saturating_mul(n));
    let tmp = &mut tmp[..n * n];
    tmp.fill(0.0_f32);
    cblas_sgemm_dispatch(
        CBLAS_COL_MAJOR,
        CBLAS_NO_TRANS,
        CBLAS_TRANS,
        n as CblasInt,
        n as CblasInt,
        cur_rows as CblasInt,
        1.0,
        block.as_ptr(),
        n as CblasInt,
        block.as_ptr(),
        n as CblasInt,
        0.0,
        tmp.as_mut_ptr(),
        n as CblasInt,
    );
    grm_accum_lower_f32_tmp_into_f64(grm_ptr, tmp, n, is_first_block);
}

#[inline]
pub(crate) fn grm_rankk_update_raw_mixed_f32_to_f64(
    grm_ptr: *mut f64,
    block: &[f32],
    cur_rows: usize,
    n: usize,
    accum_mode: GrmAccumMode,
    cblas_copy_rhs: bool,
    is_first_block: bool,
    cblas_force_tmp_accum: bool,
    local_chunk_rows: usize,
    tmp: &mut [f32],
) -> Result<(), String> {
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    {
        let _ = cblas_force_tmp_accum;
        let step_rows = if local_chunk_rows == 0 {
            cur_rows.max(1)
        } else {
            local_chunk_rows.min(cur_rows.max(1)).max(1)
        };
        unsafe {
            let mut row_off = 0usize;
            while row_off < cur_rows {
                let take_rows = (cur_rows - row_off).min(step_rows);
                let sub_block = &block[row_off * n..(row_off + take_rows) * n];
                let local_first = is_first_block && row_off == 0;
                match accum_mode {
                    GrmAccumMode::Auto | GrmAccumMode::Syrk => {
                        grm_rankk_update_cblas_raw_mixed_f32_to_f64(
                            grm_ptr,
                            sub_block,
                            take_rows,
                            n,
                            cblas_copy_rhs,
                            local_first,
                            tmp,
                        )
                    }
                    GrmAccumMode::Gemm => grm_rankk_update_cblas_raw_gemm_mixed_f32_to_f64(
                        grm_ptr,
                        sub_block,
                        take_rows,
                        n,
                        local_first,
                        tmp,
                    ),
                }
                row_off += take_rows;
            }
        }
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = (
            grm_ptr,
            block,
            cur_rows,
            n,
            accum_mode,
            cblas_copy_rhs,
            is_first_block,
            cblas_force_tmp_accum,
            local_chunk_rows,
            tmp,
        );
        Err(
            "Packed GRM requires CBLAS backend on this platform; fallback to streaming GRM."
                .to_string(),
        )
    }
}

#[inline]
fn decode_grm_stream_block_prepared_into_f32(
    it: &BedSnpIter,
    out_block: &mut [f32],
    row_step: usize,
    n_samples: usize,
    keep_indices: &[usize],
    prepared_rows: &[GrmStreamRowPreparedF32],
    prepared_cursor: &mut usize,
    raw_scanned_cursor: &mut usize,
    n_total: usize,
    parallel_decode: bool,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> (usize, usize, bool) {
    let remain = keep_indices.len().saturating_sub(*prepared_cursor);
    if remain == 0 {
        let scanned_add = n_total.saturating_sub(*raw_scanned_cursor);
        *raw_scanned_cursor = n_total;
        return (0, scanned_add, true);
    }

    let rows = remain.min(row_step);
    let start = *prepared_cursor;
    let end = start + rows;
    let idx_slice = &keep_indices[start..end];
    let prep_slice = &prepared_rows[start..end];
    let out_slice = &mut out_block[..rows * n_samples];
    if parallel_decode {
        let mut run = || {
            out_slice
                .par_chunks_mut(n_samples)
                .zip(idx_slice.par_iter())
                .zip(prep_slice.par_iter())
                .for_each_init(
                    || vec![0.0_f32; n_samples],
                    |raw_row, ((dst, &snp_idx), &prep)| {
                        it.decode_snp_raw_into_with_stats_at(snp_idx, raw_row.as_mut_slice())
                            .expect("pre-stat keep index out of BED range");
                        apply_grm_stream_prepared_row_copy_f32(raw_row.as_slice(), dst, prep);
                    },
                );
        };
        if let Some(tp) = pool {
            tp.install(&mut run);
        } else {
            run();
        }
    } else {
        let mut raw_row = vec![0.0_f32; n_samples];
        for off in 0..rows {
            let snp_idx = idx_slice[off];
            let prep = prep_slice[off];
            let dst = &mut out_slice[off * n_samples..(off + 1) * n_samples];
            it.decode_snp_raw_into_with_stats_at(snp_idx, raw_row.as_mut_slice())
                .expect("pre-stat keep index out of BED range");
            apply_grm_stream_prepared_row_copy_f32(raw_row.as_slice(), dst, prep);
        }
    }
    *prepared_cursor = end;
    let reached_eof = end >= keep_indices.len();
    let mut raw_target = keep_indices[end - 1].saturating_add(1).min(n_total);
    if reached_eof {
        raw_target = n_total;
    }
    let scanned_add = raw_target.saturating_sub(*raw_scanned_cursor);
    *raw_scanned_cursor = raw_target;
    (rows, scanned_add, reached_eof)
}

#[inline]
fn grm_progress_map_ratio(done: usize, total: usize, cap: usize) -> usize {
    if total == 0 || cap == 0 {
        return 0;
    }
    let d = done.min(total) as u128;
    let t = total as u128;
    ((d * cap as u128) / t) as usize
}

#[inline]
fn grm_progress_map_between(done: usize, total: usize, lo: usize, hi: usize) -> usize {
    if hi <= lo {
        return lo;
    }
    lo.saturating_add(grm_progress_map_ratio(done, total, hi - lo))
}

#[inline]
fn grm_progress_notify(
    progress_callback: Option<&Py<PyAny>>,
    done: usize,
    total: usize,
    notify_step: usize,
    last_notified: &mut usize,
    force: bool,
) -> Result<(), String> {
    let done_clamped = done.min(total);
    if done_clamped < *last_notified {
        return Ok(());
    }
    if !force && done_clamped < last_notified.saturating_add(notify_step) {
        return Ok(());
    }
    if force && done_clamped == *last_notified && done_clamped < total {
        return Ok(());
    }
    *last_notified = done_clamped;
    if let Some(cb) = progress_callback {
        Python::attach(|py2| -> PyResult<()> {
            py2.check_signals()?;
            cb.call1(py2, (done_clamped, total))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    } else {
        check_ctrlc()?;
    }
    Ok(())
}

pub(crate) fn write_npy_f32_matrix(
    path: &str,
    data: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let expected = rows.saturating_mul(cols);
    if data.len() != expected {
        return Err(format!(
            "write_npy_f32_matrix: data length mismatch, got {}, expected {}",
            data.len(),
            expected
        ));
    }
    let f = File::create(path).map_err(|e| format!("create npy file failed: {e}"))?;
    let mut w = BufWriter::new(f);

    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    while (10 + header.len() + 1) % 16 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let header_len_u16 = u16::try_from(header.len())
        .map_err(|_| "npy header too long for v1.0 format".to_string())?;

    w.write_all(b"\x93NUMPY")
        .map_err(|e| format!("write npy magic failed: {e}"))?;
    w.write_all(&[1_u8, 0_u8])
        .map_err(|e| format!("write npy version failed: {e}"))?;
    w.write_all(&header_len_u16.to_le_bytes())
        .map_err(|e| format!("write npy header length failed: {e}"))?;
    w.write_all(header.as_bytes())
        .map_err(|e| format!("write npy header failed: {e}"))?;

    #[cfg(target_endian = "little")]
    {
        let byte_len = data.len().saturating_mul(std::mem::size_of::<f32>());
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
        w.write_all(bytes)
            .map_err(|e| format!("write npy payload failed: {e}"))?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in data.iter() {
            w.write_all(&v.to_le_bytes())
                .map_err(|e| format!("write npy payload failed: {e}"))?;
        }
    }
    w.flush()
        .map_err(|e| format!("flush npy file failed: {e}"))?;
    Ok(())
}

pub(crate) struct NpyTemporaryPath {
    pub(crate) path: PathBuf,
    keep: bool,
}

impl NpyTemporaryPath {
    pub(crate) fn beside(output: &Path) -> Result<Self, String> {
        let parent = output.parent().unwrap_or_else(|| Path::new("."));
        let basename = output
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
            .ok_or_else(|| format!("invalid NPY output path: {}", output.display()))?;
        let path = parent.join(format!(".{basename}.tmp.{}", std::process::id()));
        if path.exists() {
            return Err(format!(
                "temporary NPY output already exists: {}; remove it before retrying",
                path.display()
            ));
        }
        Ok(Self { path, keep: false })
    }

    pub(crate) fn commit(mut self, output: &Path) -> Result<(), String> {
        fs::rename(&self.path, output).map_err(|error| {
            format!(
                "rename temporary NPY output {} -> {} failed: {error}",
                self.path.display(),
                output.display()
            )
        })?;
        self.keep = true;
        Ok(())
    }
}

impl Drop for NpyTemporaryPath {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[inline]
fn grm_stream_scan_prestats_f32(
    it: &mut BedSnpIter,
    n_total: usize,
    n_samples: usize,
    method: usize,
    maf_thr: f32,
    miss_thr: f32,
    het_thr: f32,
    snps_only: bool,
    eps: f32,
    progress_callback: Option<&Py<PyAny>>,
    notify_step: usize,
    last_notified: &mut usize,
    phase1_cap: usize,
) -> Result<GrmStreamPreStatsF32, String> {
    let mut keep_indices: Vec<usize> = Vec::new();
    let mut prepared_rows: Vec<GrmStreamRowPreparedF32> = Vec::new();
    let mut eff_m = 0usize;
    let mut varsum = 0.0_f64;
    let mut scanned = 0usize;
    let use_extra_filters = grm_stream_requires_extra_filters(snps_only, het_thr);

    if use_extra_filters && snps_only && it.sites.len() != n_total {
        return Err("snps_only filter requires BED site metadata during GRM pre-scan".to_string());
    }

    if !use_extra_filters {
        while let Some((snp_idx, alt_sum, non_missing)) = it.next_snp_stats_only() {
            scanned = scanned.saturating_add(1);
            if (scanned & 0x3FFF) == 0 {
                check_ctrlc()?;
            }
            let done_mapped = grm_progress_map_ratio(scanned, n_total, phase1_cap);
            grm_progress_notify(
                progress_callback,
                done_mapped,
                n_total,
                notify_step,
                last_notified,
                false,
            )?;
            if let Some((prep, var)) = grm_stream_row_prepare_from_stats_f32(
                method,
                maf_thr,
                miss_thr,
                eps,
                n_samples,
                alt_sum,
                non_missing,
            ) {
                keep_indices.push(snp_idx);
                prepared_rows.push(prep);
                eff_m = eff_m.saturating_add(1);
                if method == 1 {
                    varsum += var;
                }
            }
        }
        grm_progress_notify(
            progress_callback,
            phase1_cap,
            n_total,
            notify_step,
            last_notified,
            true,
        )?;

        return Ok(GrmStreamPreStatsF32 {
            keep_indices,
            prepared_rows,
            eff_m,
            varsum,
        });
    }

    while it.cursor() < n_total {
        let snp_idx = it.cursor();
        it.set_cursor(snp_idx.saturating_add(1));
        scanned = scanned.saturating_add(1);
        if (scanned & 0x3FFF) == 0 {
            check_ctrlc()?;
        }
        let done_mapped = grm_progress_map_ratio(scanned, n_total, phase1_cap);
        grm_progress_notify(
            progress_callback,
            done_mapped,
            n_total,
            notify_step,
            last_notified,
            false,
        )?;
        it.ensure_window_for_snp(snp_idx)?;
        let counts = it
            .decode_snp_counts_only_at(snp_idx)
            .ok_or_else(|| format!("failed to decode BED counts for SNP index {snp_idx}"))?;
        let site_ok = if snps_only {
            grm_stream_site_passes_snp_only(&it.sites[snp_idx])
        } else {
            true
        };
        if let Some((prep, var)) = grm_stream_row_prepare_from_counts_f32(
            method,
            maf_thr,
            miss_thr,
            het_thr,
            snps_only,
            site_ok,
            eps,
            n_samples,
            counts.alt_sum,
            counts.non_missing,
            counts.het_count,
        ) {
            keep_indices.push(snp_idx);
            prepared_rows.push(prep);
            eff_m = eff_m.saturating_add(1);
            if method == 1 {
                varsum += var;
            }
        }
    }
    grm_progress_notify(
        progress_callback,
        phase1_cap,
        n_total,
        notify_step,
        last_notified,
        true,
    )?;

    Ok(GrmStreamPreStatsF32 {
        keep_indices,
        prepared_rows,
        eff_m,
        varsum,
    })
}

#[inline]
fn effective_threads(threads: usize) -> usize {
    if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
    }
}

#[inline]
fn grm_stream_block_rows(
    requested_block_rows: usize,
    m: usize,
    n_samples: usize,
    elem_bytes: usize,
) -> usize {
    let exact_mode = std::env::var("JX_GRM_STREAM_BLOCK_EXACT")
        .ok()
        .map(|s| {
            let t = s.trim().to_ascii_lowercase();
            matches!(t.as_str(), "1" | "true" | "yes" | "on")
        })
        .unwrap_or(false);
    if exact_mode {
        return requested_block_rows.max(1).min(m.max(1));
    }
    if let Some(v) = parse_positive_env_usize(&["JX_GRM_STREAM_BLOCK_ROWS"]) {
        return v.min(m.max(1));
    }
    let base = requested_block_rows.max(1).min(m.max(1));
    let target_mb = parse_positive_env_f64(&[
        "JX_GRM_STREAM_BLOCK_TARGET_MB",
        "JX_GRM_BLOCK_TARGET_MB",
        "JX_BED_BLOCK_TARGET_MB",
        "JANUSX_BED_BLOCK_TARGET_MB",
    ])
    .unwrap_or(1024.0_f64);
    let row_bytes = n_samples.saturating_mul(elem_bytes.max(1)).max(1);
    let max_rows = parse_positive_env_usize(&["JX_GRM_STREAM_BLOCK_MAX_ROWS"]).unwrap_or(m.max(1));
    let cap_rows = block_rows_from_memory_target_mb(target_mb, row_bytes, m.max(1), 1, 2, 0);
    base.min(cap_rows).min(max_rows).max(1).min(m.max(1))
}

#[inline]
fn grm_stream_decode_batch_rows(row_step: usize, n_samples: usize, elem_bytes: usize) -> usize {
    if let Ok(raw) = std::env::var("JX_GRM_STREAM_DECODE_BATCH_ROWS") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            if v > 0 {
                return v.min(row_step.max(1));
            }
        }
    }
    let target_mb = std::env::var("JX_GRM_STREAM_DECODE_BATCH_MB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(32.0_f64);
    let target_bytes = (target_mb * 1024.0_f64 * 1024.0_f64) as usize;
    let row_bytes = n_samples.saturating_mul(elem_bytes.max(1)).max(1);
    let by_mem = target_bytes.saturating_div(row_bytes).max(1);
    by_mem.max(64).min(4096).min(row_step.max(1))
}

#[inline]
fn open_grm_bed_iter(
    prefix: &str,
    use_extra_filters: bool,
    het_threshold: f32,
    mmap_window_mb: Option<usize>,
) -> Result<BedSnpIter, String> {
    if use_extra_filters {
        if let Some(window_mb) = mmap_window_mb {
            // The filtered route needs BIM metadata for -snps-only, but it
            // must still use a windowed BED mapping when a memory budget
            // requested one. Otherwise a GWAS -mem value is silently
            // defeated by a full-file mmap here.
            BedSnpIter::new_with_fill_window(
                prefix,
                0.0,
                1.0,
                false,
                false,
                het_threshold,
                window_mb,
            )
        } else {
            BedSnpIter::new_with_fill(prefix, 0.0, 1.0, false, false, het_threshold)
        }
    } else if let Some(window_mb) = mmap_window_mb {
        BedSnpIter::new_for_grm_window(prefix, window_mb)
    } else {
        BedSnpIter::new_for_grm(prefix)
    }
}

#[inline]
fn grm_decode_backend_tag() -> &'static str {
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    {
        return crate::blas::rust_sgemm_backend_tag();
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        "unsupported"
    }
}

#[inline]
fn grm_decode_threads_default_for_backend(total_threads: usize, backend: &str) -> usize {
    match backend {
        // OpenBLAS-backed GRM on large real datasets tends to be GEMM/SYRK-bound,
        // so dedicating extra cores to decode usually steals time from BLAS.
        "openblas" => 1,
        // Accelerate exposes a threaded/unthreaded mode rather than an exact
        // thread-count setter.  Once the BLAS guard enables the threaded mode,
        // it can use the available cores while Rayon decodes the next block.
        // Four decode workers hid the mounted-volume read/decode latency in
        // the macOS benchmark; cap the decode side so it does not overwhelm
        // smaller machines or compete excessively with the BLAS kernel.
        "accelerate" => {
            if total_threads >= 8 {
                (total_threads / 2).max(2).min(4)
            } else if total_threads >= 4 {
                2
            } else {
                1
            }
        }
        _ => {
            if total_threads >= 8 {
                (total_threads / 4).max(2).min(4)
            } else if total_threads >= 4 {
                2
            } else {
                1
            }
        }
    }
}

#[inline]
fn grm_decode_threads(total_threads: usize, overlap_enabled: bool) -> usize {
    if !overlap_enabled {
        return 1;
    }
    if let Ok(raw) = std::env::var("JX_GRM_DECODE_THREADS") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            return v.max(1).min(total_threads.max(1));
        }
    }
    grm_decode_threads_default_for_backend(total_threads, grm_decode_backend_tag())
}

#[inline]
fn grm_blas_threads(total_threads: usize, decode_threads: usize, overlap_enabled: bool) -> usize {
    if !overlap_enabled {
        return total_threads.max(1);
    }
    total_threads.saturating_sub(decode_threads).max(1)
}

#[inline]
fn grm_overlap_enabled_default() -> bool {
    static OV: OnceLock<bool> = OnceLock::new();
    *OV.get_or_init(|| {
        let raw = std::env::var("JX_GRM_STREAM_OVERLAP")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        !matches!(raw.as_str(), "0" | "false" | "no" | "off")
    })
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[inline]
fn grm_accum_probe_cache() -> &'static Mutex<HashMap<(usize, usize), GrmAccumMode>> {
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize), GrmAccumMode>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[inline]
fn grm_probe_accum_mode_f32(block: &[f32], rows: usize, n: usize) -> GrmAccumMode {
    if rows == 0 || n == 0 {
        return GrmAccumMode::Syrk;
    }
    let gemm_min_n = std::env::var("JX_GRM_ACCUM_GEMM_MIN_N")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(1024usize);
    if n < gemm_min_n {
        return GrmAccumMode::Syrk;
    }
    if let Ok(cache) = grm_accum_probe_cache().lock() {
        if let Some(mode) = cache.get(&(n, rows)).copied() {
            return mode;
        }
    }

    let probe_n = std::env::var("JX_GRM_ACCUM_PROBE_N")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(n)
        .min(n);
    let probe_k = std::env::var("JX_GRM_ACCUM_PROBE_K")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(rows.max(1))
        .min(rows.max(1));
    if probe_n == 0 || probe_k == 0 {
        return GrmAccumMode::Syrk;
    }

    let mut probe_a = vec![0.0_f32; probe_k * probe_n];
    for r in 0..probe_k {
        let src = &block[r * n..r * n + probe_n];
        let dst = &mut probe_a[r * probe_n..(r + 1) * probe_n];
        dst.copy_from_slice(src);
    }

    let reps = std::env::var("JX_GRM_ACCUM_PROBE_REPEATS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(2usize);
    let bench = |mode: GrmAccumMode| -> f64 {
        let mut best = f64::INFINITY;
        let mut c = vec![0.0_f32; probe_n * probe_n];
        for _ in 0..reps {
            let t0 = Instant::now();
            unsafe {
                match mode {
                    GrmAccumMode::Syrk => {
                        cblas_ssyrk_dispatch(
                            CBLAS_COL_MAJOR,
                            CBLAS_UPPER,
                            CBLAS_NO_TRANS,
                            probe_n as CblasInt,
                            probe_k as CblasInt,
                            1.0,
                            probe_a.as_ptr(),
                            probe_n as CblasInt,
                            0.0,
                            c.as_mut_ptr(),
                            probe_n as CblasInt,
                        );
                    }
                    GrmAccumMode::Gemm => {
                        cblas_sgemm_dispatch(
                            CBLAS_COL_MAJOR,
                            CBLAS_NO_TRANS,
                            CBLAS_TRANS,
                            probe_n as CblasInt,
                            probe_n as CblasInt,
                            probe_k as CblasInt,
                            1.0,
                            probe_a.as_ptr(),
                            probe_n as CblasInt,
                            probe_a.as_ptr(),
                            probe_n as CblasInt,
                            0.0,
                            c.as_mut_ptr(),
                            probe_n as CblasInt,
                        );
                    }
                    GrmAccumMode::Auto => {}
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            if dt < best {
                best = dt;
            }
        }
        best
    };

    let syrk_secs = bench(GrmAccumMode::Syrk);
    let gemm_secs = bench(GrmAccumMode::Gemm);
    let mode = if gemm_secs > 0.0 && gemm_secs < (syrk_secs * 0.90) {
        GrmAccumMode::Gemm
    } else {
        GrmAccumMode::Syrk
    };
    if let Ok(mut cache) = grm_accum_probe_cache().lock() {
        cache.insert((n, rows), mode);
    }
    mode
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
#[inline]
fn grm_probe_accum_mode_f32(_block: &[f32], _rows: usize, _n: usize) -> GrmAccumMode {
    GrmAccumMode::Syrk
}

#[inline]
fn resolve_grm_accum_mode_f32(
    mode: GrmAccumMode,
    block: &[f32],
    rows: usize,
    n: usize,
) -> GrmAccumMode {
    if mode == GrmAccumMode::Auto {
        grm_probe_accum_mode_f32(block, rows, n)
    } else {
        mode
    }
}

#[inline]
unsafe fn grm_scale_and_symmetrize_raw_f64(grm_ptr: *mut f64, n: usize, inv_scale: f64) {
    for i in 0..n {
        let ii = i * n + i;
        let d = *grm_ptr.add(ii) * inv_scale;
        std::ptr::write(grm_ptr.add(ii), d);
        for j in 0..i {
            let idx_lo = i * n + j;
            let v = *grm_ptr.add(idx_lo) * inv_scale;
            std::ptr::write(grm_ptr.add(idx_lo), v);
            let idx_up = j * n + i;
            std::ptr::write(grm_ptr.add(idx_up), v);
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
#[inline]
fn grm_rankk_update_cblas_f64(
    grm: &mut [f64],
    block: &[f64],
    cur_rows: usize,
    n: usize,
    copy_rhs: bool,
    is_first_block: bool,
    force_tmp_accum: bool,
) {
    let _ = copy_rhs;
    let beta = if is_first_block { 0.0_f64 } else { 1.0_f64 };
    if force_tmp_accum {
        let mut tmp = vec![0.0_f64; n * n];
        unsafe {
            cblas_dsyrk_dispatch(
                CBLAS_COL_MAJOR,
                CBLAS_UPPER,
                CBLAS_NO_TRANS,
                n as CblasInt,
                cur_rows as CblasInt,
                1.0,
                block.as_ptr(),
                n as CblasInt,
                0.0,
                tmp.as_mut_ptr(),
                n as CblasInt,
            );
        }
        for col in 0..n {
            for row in 0..=col {
                let idx = row + col * n;
                grm[idx] += tmp[idx];
            }
        }
    } else {
        unsafe {
            cblas_dsyrk_dispatch(
                CBLAS_COL_MAJOR,
                CBLAS_UPPER,
                CBLAS_NO_TRANS,
                n as CblasInt,
                cur_rows as CblasInt,
                1.0,
                block.as_ptr(),
                n as CblasInt,
                beta,
                grm.as_mut_ptr(),
                n as CblasInt,
            );
        }
    }
}

#[inline]
pub(crate) fn grm_rankk_update_f64(
    grm: &mut [f64],
    block: &[f64],
    cur_rows: usize,
    n: usize,
    cblas_copy_rhs: bool,
    is_first_block: bool,
    cblas_force_tmp_accum: bool,
) -> Result<(), String> {
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    {
        grm_rankk_update_cblas_f64(
            grm,
            block,
            cur_rows,
            n,
            cblas_copy_rhs,
            is_first_block,
            cblas_force_tmp_accum,
        );
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = (
            grm,
            block,
            cur_rows,
            n,
            cblas_copy_rhs,
            is_first_block,
            cblas_force_tmp_accum,
        );
        Err(
            "Packed GRM requires CBLAS backend on this platform; fallback to streaming GRM."
                .to_string(),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    packed,
    n_samples,
    row_flip,
    row_maf,
    sample_indices=None,
    method=1,
    block_cols=65536,
    threads=0,
    progress_callback=None,
    progress_every=0
))]
pub fn grm_packed_f32<'py>(
    py: Python<'py>,
    packed: PyReadonlyArray2<'py, u8>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    method: usize,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("n_samples must be > 0"));
    }
    if method != 1 && method != 2 {
        return Err(PyRuntimeError::new_err(format!(
            "unsupported method={method}; additive GRM supports 1 (centered additive) or 2 (standardized additive)"
        )));
    }

    let packed_arr = packed.as_array();
    if packed_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err(
            "packed must be 2D (m, bytes_per_snp)",
        ));
    }
    let m = packed_arr.shape()[0];
    if m == 0 {
        return Err(PyRuntimeError::new_err(
            "packed must contain at least one SNP row",
        ));
    }
    let bytes_per_snp = packed_arr.shape()[1];
    let expected_bps = (n_samples + 3) / 4;
    if bytes_per_snp != expected_bps {
        return Err(PyRuntimeError::new_err(format!(
            "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps} for n_samples={n_samples}"
        )));
    }

    let row_flip_vec: Cow<[bool]> = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &row_flip.as_array(),
        )),
    };
    let row_maf_vec: Cow<[f32]> = match crate::stats_common::array_standard_slice(&row_maf) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &row_maf.as_array(),
        )),
    };
    if row_flip_vec.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_flip length mismatch: got {}, expected {m}",
            row_flip_vec.len()
        )));
    }
    if row_maf_vec.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row_maf length mismatch: got {}, expected {m}",
            row_maf_vec.len()
        )));
    }

    let sample_idx: Vec<usize> = if let Some(sidx) = sample_indices {
        parse_index_vec_i64(sidx.as_slice()?, n_samples, "sample_indices")?
    } else {
        (0..n_samples).collect()
    };
    let n = sample_idx.len();
    if n == 0 {
        return Err(PyRuntimeError::new_err("sample_indices must not be empty"));
    }
    let full_sample_fast = is_identity_indices(&sample_idx, n_samples);

    let varsum_full = if method == 1 && full_sample_fast {
        let mut acc = 0.0_f64;
        for &maf in row_maf_vec.iter() {
            let p = maf as f64;
            let v = 2.0_f64 * p * (1.0_f64 - p);
            if v.is_finite() && v > 0.0 {
                acc += v;
            }
        }
        if !(acc.is_finite() && acc > 0.0) {
            return Err(PyRuntimeError::new_err(
                "invalid centered GRM denominator: sum(2p(1-p)) <= 0",
            ));
        }
        acc
    } else {
        0.0_f64
    };

    let packed_flat: Cow<[u8]> = match crate::stats_common::array_standard_slice(&packed) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&packed_arr)),
    };
    let total_threads = effective_threads(threads);
    let row_step = adaptive_grm_block_rows(
        block_cols.max(1),
        m.max(1),
        n,
        if full_sample_fast { 0 } else { n_samples },
        total_threads,
    )
    .max(1);
    let block_target_mb = std::env::var("JX_GRM_PACKED_BLOCK_TARGET_MB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(64.0_f64);
    let overlap_enabled = grm_packed_overlap_enabled_default();
    let decode_threads = grm_decode_threads(total_threads, overlap_enabled);
    let blas_threads = grm_blas_threads(total_threads, decode_threads, overlap_enabled);
    let pool = get_cached_pool(decode_threads)?;
    let stage_timing = env_truthy("JX_GRM_PACKED_STAGE_TIMING");
    let notify_step = if progress_every == 0 {
        row_step
    } else {
        progress_every.max(1)
    };
    let cblas_copy_rhs = std::env::var("JX_GRM_PACKED_CBLAS_COPY_RHS")
        .ok()
        .map(|s| s.trim().eq_ignore_ascii_case("1") || s.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let cblas_force_tmp_accum = std::env::var("JX_GRM_PACKED_CBLAS_BETA0")
        .ok()
        .map(|s| {
            let t = s.trim().to_ascii_lowercase();
            matches!(t.as_str(), "1" | "true" | "yes" | "on")
        })
        .unwrap_or(false);
    let local_xxt_rows = adaptive_packed_local_xxt_rows(n);
    let accum_mode =
        grm_accum_mode_from_env("JX_GRM_PACKED_ACCUM").map_err(PyRuntimeError::new_err)?;

    let grm_vec = py
        .detach(move || -> Result<Vec<f32>, String> {
            let _blas_guard = BlasThreadGuard::enter(blas_threads.max(1));
            let total_t0 = Instant::now();
            let mut decode_secs = 0.0_f64;
            let mut gemm_secs = 0.0_f64;
            let mut grm = Vec::<f64>::with_capacity(n * n);
            let grm_ptr = grm.as_mut_ptr();
            let mut grm_tmp = vec![0.0_f32; n * n];
            let mut varsum_acc = varsum_full;
            let eps = 1e-12_f32;
            let byte_lut = packed_byte_lut();

            let mut block_a = vec![0.0_f32; row_step * n];
            let mut block_b = vec![0.0_f32; row_step * n];
            let mut varsum_a = vec![0.0_f64; row_step];
            let mut varsum_b = vec![0.0_f64; row_step];
            let pipeline_overlap = overlap_enabled && (total_threads > 1) && (m > row_step);

            let mut cur_start = 0usize;
            let mut cur_end = row_step.min(m);
            let mut use_a = true;
            let mut last_notified = 0usize;
            let mut is_first_block = true;
            let mut accum_mode_runtime = accum_mode;

            let decode_t0 = Instant::now();
            decode_grm_block(
                packed_flat.as_ref(),
                bytes_per_snp,
                n_samples,
                row_flip_vec.as_ref(),
                row_maf_vec.as_ref(),
                &sample_idx,
                full_sample_fast,
                method,
                eps,
                &byte_lut.code4,
                cur_start,
                cur_end,
                n,
                &mut block_a,
                &mut varsum_a,
                pool.as_ref(),
            )?;
            decode_secs += decode_t0.elapsed().as_secs_f64();

            loop {
                let cur_rows = cur_end.saturating_sub(cur_start);
                if cur_rows == 0 {
                    break;
                }
                let next_start = cur_end;
                let next_end = (next_start + row_step).min(m);
                let has_next = next_start < m;

                if pipeline_overlap && has_next {
                    if use_a {
                        let (gemm_dt, decode_dt) =
                            std::thread::scope(|scope| -> Result<(f64, f64), String> {
                                let decode_handle = scope.spawn(|| {
                                    let dt0 = Instant::now();
                                    let r = decode_grm_block(
                                        packed_flat.as_ref(),
                                        bytes_per_snp,
                                        n_samples,
                                        row_flip_vec.as_ref(),
                                        row_maf_vec.as_ref(),
                                        &sample_idx,
                                        full_sample_fast,
                                        method,
                                        eps,
                                        &byte_lut.code4,
                                        next_start,
                                        next_end,
                                        n,
                                        &mut block_b,
                                        &mut varsum_b,
                                        pool.as_ref(),
                                    );
                                    (r, dt0.elapsed().as_secs_f64())
                                });

                                let gt0 = Instant::now();
                                if accum_mode_runtime == GrmAccumMode::Auto {
                                    accum_mode_runtime = resolve_grm_accum_mode_f32(
                                        accum_mode_runtime,
                                        &block_a[..cur_rows * n],
                                        cur_rows,
                                        n,
                                    );
                                }
                                let gemm_res = grm_rankk_update_raw_mixed_f32_to_f64(
                                    grm_ptr,
                                    &block_a[..cur_rows * n],
                                    cur_rows,
                                    n,
                                    accum_mode_runtime,
                                    cblas_copy_rhs,
                                    is_first_block,
                                    cblas_force_tmp_accum,
                                    local_xxt_rows,
                                    &mut grm_tmp,
                                );
                                let gemm_dt = gt0.elapsed().as_secs_f64();

                                let (decode_res, decode_dt) = decode_handle
                                    .join()
                                    .map_err(|_| "decode worker thread panicked".to_string())?;
                                gemm_res?;
                                decode_res?;
                                Ok((gemm_dt, decode_dt))
                            })?;
                        gemm_secs += gemm_dt;
                        decode_secs += decode_dt;
                        if method == 1 && !full_sample_fast {
                            varsum_acc += varsum_a[..cur_rows].iter().sum::<f64>();
                        }
                    } else {
                        let (gemm_dt, decode_dt) =
                            std::thread::scope(|scope| -> Result<(f64, f64), String> {
                                let decode_handle = scope.spawn(|| {
                                    let dt0 = Instant::now();
                                    let r = decode_grm_block(
                                        packed_flat.as_ref(),
                                        bytes_per_snp,
                                        n_samples,
                                        row_flip_vec.as_ref(),
                                        row_maf_vec.as_ref(),
                                        &sample_idx,
                                        full_sample_fast,
                                        method,
                                        eps,
                                        &byte_lut.code4,
                                        next_start,
                                        next_end,
                                        n,
                                        &mut block_a,
                                        &mut varsum_a,
                                        pool.as_ref(),
                                    );
                                    (r, dt0.elapsed().as_secs_f64())
                                });

                                let gt0 = Instant::now();
                                if accum_mode_runtime == GrmAccumMode::Auto {
                                    accum_mode_runtime = resolve_grm_accum_mode_f32(
                                        accum_mode_runtime,
                                        &block_b[..cur_rows * n],
                                        cur_rows,
                                        n,
                                    );
                                }
                                let gemm_res = grm_rankk_update_raw_mixed_f32_to_f64(
                                    grm_ptr,
                                    &block_b[..cur_rows * n],
                                    cur_rows,
                                    n,
                                    accum_mode_runtime,
                                    cblas_copy_rhs,
                                    is_first_block,
                                    cblas_force_tmp_accum,
                                    local_xxt_rows,
                                    &mut grm_tmp,
                                );
                                let gemm_dt = gt0.elapsed().as_secs_f64();

                                let (decode_res, decode_dt) = decode_handle
                                    .join()
                                    .map_err(|_| "decode worker thread panicked".to_string())?;
                                gemm_res?;
                                decode_res?;
                                Ok((gemm_dt, decode_dt))
                            })?;
                        gemm_secs += gemm_dt;
                        decode_secs += decode_dt;
                        if method == 1 && !full_sample_fast {
                            varsum_acc += varsum_b[..cur_rows].iter().sum::<f64>();
                        }
                    }
                } else {
                    if use_a {
                        let gemm_t0 = Instant::now();
                        if accum_mode_runtime == GrmAccumMode::Auto {
                            accum_mode_runtime = resolve_grm_accum_mode_f32(
                                accum_mode_runtime,
                                &block_a[..cur_rows * n],
                                cur_rows,
                                n,
                            );
                        }
                        grm_rankk_update_raw_mixed_f32_to_f64(
                            grm_ptr,
                            &block_a[..cur_rows * n],
                            cur_rows,
                            n,
                            accum_mode_runtime,
                            cblas_copy_rhs,
                            is_first_block,
                            cblas_force_tmp_accum,
                            local_xxt_rows,
                            &mut grm_tmp,
                        )?;
                        gemm_secs += gemm_t0.elapsed().as_secs_f64();
                        if method == 1 && !full_sample_fast {
                            varsum_acc += varsum_a[..cur_rows].iter().sum::<f64>();
                        }
                        if has_next {
                            let decode_t0 = Instant::now();
                            decode_grm_block(
                                packed_flat.as_ref(),
                                bytes_per_snp,
                                n_samples,
                                row_flip_vec.as_ref(),
                                row_maf_vec.as_ref(),
                                &sample_idx,
                                full_sample_fast,
                                method,
                                eps,
                                &byte_lut.code4,
                                next_start,
                                next_end,
                                n,
                                &mut block_b,
                                &mut varsum_b,
                                pool.as_ref(),
                            )?;
                            decode_secs += decode_t0.elapsed().as_secs_f64();
                        }
                    } else {
                        let gemm_t0 = Instant::now();
                        if accum_mode_runtime == GrmAccumMode::Auto {
                            accum_mode_runtime = resolve_grm_accum_mode_f32(
                                accum_mode_runtime,
                                &block_b[..cur_rows * n],
                                cur_rows,
                                n,
                            );
                        }
                        grm_rankk_update_raw_mixed_f32_to_f64(
                            grm_ptr,
                            &block_b[..cur_rows * n],
                            cur_rows,
                            n,
                            accum_mode_runtime,
                            cblas_copy_rhs,
                            is_first_block,
                            cblas_force_tmp_accum,
                            local_xxt_rows,
                            &mut grm_tmp,
                        )?;
                        gemm_secs += gemm_t0.elapsed().as_secs_f64();
                        if method == 1 && !full_sample_fast {
                            varsum_acc += varsum_b[..cur_rows].iter().sum::<f64>();
                        }
                        if has_next {
                            let decode_t0 = Instant::now();
                            decode_grm_block(
                                packed_flat.as_ref(),
                                bytes_per_snp,
                                n_samples,
                                row_flip_vec.as_ref(),
                                row_maf_vec.as_ref(),
                                &sample_idx,
                                full_sample_fast,
                                method,
                                eps,
                                &byte_lut.code4,
                                next_start,
                                next_end,
                                n,
                                &mut block_a,
                                &mut varsum_a,
                                pool.as_ref(),
                            )?;
                            decode_secs += decode_t0.elapsed().as_secs_f64();
                        }
                    }
                }
                is_first_block = false;

                let done = cur_end;
                if (done >= last_notified.saturating_add(notify_step)) || (done == m) {
                    last_notified = done;
                    if let Some(cb) = progress_callback.as_ref() {
                        Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            cb.call1(py2, (done, m))?;
                            Ok(())
                        })
                        .map_err(|e| e.to_string())?;
                    } else {
                        Python::attach(|py2| py2.check_signals()).map_err(|e| e.to_string())?;
                    }
                }

                if !has_next {
                    break;
                }
                cur_start = next_start;
                cur_end = next_end;
                use_a = !use_a;
            }

            let scale = if method == 1 {
                if !(varsum_acc.is_finite() && varsum_acc > 0.0) {
                    return Err("invalid centered GRM denominator in subset path".to_string());
                }
                varsum_acc
            } else {
                m as f64
            };
            if !(scale.is_finite() && scale > 0.0) {
                return Err("invalid GRM scale factor".to_string());
            }
            let inv_scale = 1.0_f64 / scale;
            unsafe {
                grm_scale_and_symmetrize_raw_f64(grm_ptr, n, inv_scale);
                grm.set_len(n * n);
            }
            if stage_timing {
                let total_secs = total_t0.elapsed().as_secs_f64();
                let stage_sum = decode_secs + gemm_secs;
                let overlap_secs = (stage_sum - total_secs).max(0.0_f64);
                let other_secs = if stage_sum <= total_secs {
                    total_secs - stage_sum
                } else {
                    0.0_f64
                };
                let to_pct = |x: f64| -> f64 {
                    if total_secs > 0.0 {
                        x * 100.0 / total_secs
                    } else {
                        0.0
                    }
                };
                eprintln!(
                    "GRM stage timing: decode={:.3}s ({:.1}%), gemm={:.3}s ({:.1}%), \
other={:.3}s ({:.1}%), overlap={:.3}s ({:.1}%), total={:.3}s, row_step={}, \
block_target_mb={:.1}, local_xxt_rows={}, n_samples={}, full_sample={}, threads_total={}, decode_threads={}, \
blas_threads={}, overlap={}, accum={}",
                    decode_secs,
                    to_pct(decode_secs),
                    gemm_secs,
                    to_pct(gemm_secs),
                    other_secs,
                    to_pct(other_secs),
                    overlap_secs,
                    to_pct(overlap_secs),
                    total_secs,
                    row_step,
                    block_target_mb,
                    local_xxt_rows,
                    n,
                    if full_sample_fast { "yes" } else { "no" },
                    total_threads,
                    decode_threads,
                    blas_threads,
                    if pipeline_overlap { "on" } else { "off" },
                    grm_accum_mode_name(accum_mode_runtime),
                );
            }
            drop(grm_tmp);
            drop(block_a);
            drop(block_b);
            drop(varsum_a);
            drop(varsum_b);
            let grm_f32: Vec<f32> = grm.into_iter().map(|v| v as f32).collect();
            Ok(grm_f32)
        })
        .map_err(map_err_string_to_py)?;

    let grm_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((n, n), grm_vec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    Ok(grm_arr)
}

fn grm_packed_f64<'py>(
    py: Python<'py>,
    packed: PyReadonlyArray2<'py, u8>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    method: usize,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (grm_arr, _row_sum_arr, _varsum_ret) = grm_packed_f64_with_stats_impl(
        py,
        packed,
        n_samples,
        row_flip,
        row_maf,
        sample_indices,
        method,
        block_cols,
        threads,
        progress_callback,
        progress_every,
    )?;
    Ok(grm_arr)
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    row_indices,
    row_flip,
    row_maf,
    sample_indices=None,
    method=1,
    block_cols=65536,
    threads=0,
    progress_callback=None,
    progress_every=0,
    mmap_window_mb=None
))]
pub fn grm_bed_f64_from_meta<'py>(
    py: Python<'py>,
    prefix: String,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    method: usize,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    mmap_window_mb: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if method != 1 && method != 2 {
        return Err(PyRuntimeError::new_err(format!(
            "unsupported method={method}; additive GRM supports 1 (centered additive) or 2 (standardized additive)"
        )));
    }

    let bed_prefix = normalize_plink_prefix_local(&prefix);
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples_full == 0 {
        return Err(PyRuntimeError::new_err("no samples found in PLINK input"));
    }
    let sample_idx: Vec<usize> = if let Some(sample_indices) = sample_indices {
        parse_index_vec_i64(sample_indices.as_slice()?, n_samples_full, "sample_indices")?
    } else {
        (0..n_samples_full).collect()
    };
    if sample_idx.is_empty() {
        return Err(PyRuntimeError::new_err("sample_indices must not be empty"));
    }

    let row_idx64 = row_indices
        .as_slice()
        .map_err(|_| PyRuntimeError::new_err("row_indices must be contiguous int64"))?
        .to_vec();
    let row_flip_vec = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip.as_array()),
    };
    let row_maf_vec = match crate::stats_common::array_standard_slice(&row_maf) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_maf.as_array()),
    };
    if row_idx64.is_empty() {
        return Err(PyRuntimeError::new_err("row_indices must not be empty"));
    }
    if row_flip_vec.len() != row_idx64.len() || row_maf_vec.len() != row_idx64.len() {
        return Err(PyRuntimeError::new_err(format!(
            "row meta length mismatch: row_indices={}, row_flip={}, row_maf={}",
            row_idx64.len(),
            row_flip_vec.len(),
            row_maf_vec.len(),
        )));
    }
    let n = sample_idx.len();

    let grm_vec = py
        .detach(move || -> Result<Vec<f64>, String> {
            let row_idx: Vec<usize> = row_idx64
                .iter()
                .map(|&sid| {
                    if sid < 0 {
                        Err(format!("row index must be non-negative, got {sid}"))
                    } else {
                        Ok(sid as usize)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            let progress = move |done: usize, total: usize| -> Result<(), String> {
                if let Some(cb) = progress_callback.as_ref() {
                    Python::attach(|py2| -> PyResult<()> {
                        py2.check_signals()?;
                        cb.call1(py2, (done, total))?;
                        Ok(())
                    })
                    .map_err(|e| e.to_string())?;
                } else {
                    Python::attach(|py2| py2.check_signals()).map_err(|e| e.to_string())?;
                }
                Ok(())
            };

            let stream_mode = match method {
                1 => crate::gblup::StreamKernelMode::Additive,
                2 => crate::gblup::StreamKernelMode::StandardizedAdditive,
                _ => unreachable!(),
            };
            let (grm, _row_sum, _varsum) = crate::gblup::build_grm_from_meta_stream(
                &bed_prefix,
                row_idx.as_slice(),
                row_flip_vec.as_slice(),
                row_maf_vec.as_slice(),
                sample_idx.as_slice(),
                stream_mode,
                block_cols,
                threads,
                mmap_window_mb,
                progress_every,
                Some(progress),
            )?;
            Ok(grm)
        })
        .map_err(map_err_string_to_py)?;

    let grm_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((n, n), grm_vec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    Ok(grm_arr)
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    method=1,
    maf_threshold=0.02,
    max_missing_rate=0.05,
    het_threshold=0.0,
    snps_only=false,
    block_cols=65536,
    threads=0,
    progress_callback=None,
    progress_every=0
))]
pub fn grm_packed_bed_f32<'py>(
    py: Python<'py>,
    prefix: String,
    method: usize,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, usize, usize)> {
    let maf_thr = maf_threshold.clamp(0.0, 0.5);
    let miss_thr = max_missing_rate.clamp(0.0, 1.0);
    let (
        packed_arr,
        _miss_arr,
        maf_arr,
        _std_arr,
        row_flip_arr,
        _site_keep_arr,
        n_samples,
        _n_total_sites,
    ) = crate::gfreader::prepare_bed_2bit_packed(
        py,
        prefix,
        maf_thr,
        miss_thr,
        het_threshold.clamp(0.0, 1.0),
        snps_only,
    )?;
    let packed_ro = packed_arr.readonly();
    let packed_view = packed_ro.as_array();
    if packed_view.ndim() != 2 {
        return Err(PyRuntimeError::new_err(
            "packed BED payload must be 2D (m, bytes_per_snp).",
        ));
    }
    let eff_m = packed_view.shape()[0];
    if eff_m == 0 {
        return Err(PyRuntimeError::new_err(
            "No SNPs remained after packed BED filtering; GRM is empty.",
        ));
    }
    let maf_ro = maf_arr.readonly();
    let row_flip_ro = row_flip_arr.readonly();
    if maf_ro.len() != eff_m || row_flip_ro.len() != eff_m {
        return Err(PyRuntimeError::new_err(format!(
            "packed BED metadata length mismatch: packed_rows={eff_m}, maf={}, row_flip={}",
            maf_ro.len(),
            row_flip_ro.len()
        )));
    }

    let grm = grm_packed_f32(
        py,
        packed_ro,
        n_samples,
        row_flip_ro,
        maf_ro,
        None,
        method,
        block_cols,
        threads,
        progress_callback,
        progress_every,
    )?;
    Ok((grm, eff_m, n_samples))
}

struct GrmGpuChunk {
    packed: Vec<u8>,
    lut4: Vec<f32>,
    kept_rows: usize,
    scanned_rows: usize,
    varsum: f64,
    eof: bool,
}

impl GrmGpuChunk {
    fn new(chunk_rows: usize, bytes_per_snp: usize) -> Self {
        Self {
            packed: vec![0u8; chunk_rows.saturating_mul(bytes_per_snp)],
            lut4: vec![0.0_f32; chunk_rows.saturating_mul(4)],
            kept_rows: 0,
            scanned_rows: 0,
            varsum: 0.0,
            eof: false,
        }
    }
}

enum GrmGpuError {
    Recoverable(String),
    Fatal(String),
}

#[allow(clippy::too_many_arguments)]
fn fill_grm_gpu_chunk(
    it: &mut BedSnpIter,
    chunk: &mut GrmGpuChunk,
    scratch_meta: &mut Vec<Option<([f32; 4], f64)>>,
    chunk_rows: usize,
    bytes_per_snp: usize,
    n_total: usize,
    n_samples: usize,
    method: usize,
    maf_thr: f32,
    miss_thr: f32,
    het_thr: f32,
    snps_only: bool,
    eps: f32,
    pool: Option<&std::sync::Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    chunk.kept_rows = 0;
    chunk.scanned_rows = 0;
    chunk.varsum = 0.0;
    chunk.eof = false;

    while chunk.kept_rows < chunk_rows && it.cursor() < n_total {
        check_ctrlc()?;
        let start_snp = it.cursor();
        let want = (chunk_rows - chunk.kept_rows).min(n_total - start_snp);
        let avail = it.ensure_window_cover_rows(start_snp, want)?.min(want);
        if avail == 0 {
            return Err("failed to map BED window during GPU GRM scan".to_string());
        }
        if scratch_meta.len() < avail {
            scratch_meta.resize(avail, None);
        }
        let base_row = chunk.kept_rows;
        let packed_base = base_row.saturating_mul(bytes_per_snp);
        let packed_end = (base_row + avail).saturating_mul(bytes_per_snp);
        let packed_view = &mut chunk.packed[packed_base..packed_end];
        let meta_view = &mut scratch_meta[..avail];

        let mut run_batch = || -> bool {
            if avail >= 256 && pool.is_some() {
                packed_view
                    .par_chunks_mut(bytes_per_snp)
                    .zip(meta_view.par_iter_mut())
                    .enumerate()
                    .map(|(local_i, (dst_row, meta_dst))| {
                        let snp_idx = start_snp + local_i;
                        let Some(counts) = it.copy_snp_bytes_and_counts_at(snp_idx, dst_row) else {
                            return false;
                        };
                        let site_ok = if snps_only {
                            grm_stream_site_passes_snp_only(&it.sites[snp_idx])
                        } else {
                            true
                        };
                        *meta_dst = grm_stream_row_prepare_from_counts_f32(
                            method,
                            maf_thr,
                            miss_thr,
                            het_thr,
                            snps_only,
                            site_ok,
                            eps,
                            n_samples,
                            counts.alt_sum,
                            counts.non_missing,
                            counts.het_count,
                        )
                        .map(|(prep, var)| {
                            let (v0, v3) = if prep.flip_major {
                                (2.0_f32, 0.0_f32)
                            } else {
                                (0.0_f32, 2.0_f32)
                            };
                            (
                                [
                                    (v0 - prep.mean_g) * prep.std_scale,
                                    0.0_f32,
                                    (1.0_f32 - prep.mean_g) * prep.std_scale,
                                    (v3 - prep.mean_g) * prep.std_scale,
                                ],
                                var,
                            )
                        });
                        true
                    })
                    .reduce(|| true, |a, b| a && b)
            } else {
                for local_i in 0..avail {
                    let snp_idx = start_snp + local_i;
                    let dst_row =
                        &mut packed_view[local_i * bytes_per_snp..(local_i + 1) * bytes_per_snp];
                    let Some(counts) = it.copy_snp_bytes_and_counts_at(snp_idx, dst_row) else {
                        return false;
                    };
                    let site_ok = if snps_only {
                        grm_stream_site_passes_snp_only(&it.sites[snp_idx])
                    } else {
                        true
                    };
                    meta_view[local_i] = grm_stream_row_prepare_from_counts_f32(
                        method,
                        maf_thr,
                        miss_thr,
                        het_thr,
                        snps_only,
                        site_ok,
                        eps,
                        n_samples,
                        counts.alt_sum,
                        counts.non_missing,
                        counts.het_count,
                    )
                    .map(|(prep, var)| {
                        let (v0, v3) = if prep.flip_major {
                            (2.0_f32, 0.0_f32)
                        } else {
                            (0.0_f32, 2.0_f32)
                        };
                        (
                            [
                                (v0 - prep.mean_g) * prep.std_scale,
                                0.0_f32,
                                (1.0_f32 - prep.mean_g) * prep.std_scale,
                                (v3 - prep.mean_g) * prep.std_scale,
                            ],
                            var,
                        )
                    });
                }
                true
            }
        };
        let ok = if avail >= 256 {
            if let Some(p) = pool {
                p.install(run_batch)
            } else {
                run_batch()
            }
        } else {
            run_batch()
        };
        if !ok {
            return Err("failed to read raw 2-bit BED row during GPU GRM scan".to_string());
        }

        // Compact in-place inside `chunk.packed` only when rows were filtered out.
        let mut write_local = 0usize;
        for local_i in 0..avail {
            if let Some((lut, var)) = meta_view[local_i] {
                let dst_k = base_row + write_local;
                if write_local != local_i {
                    let src_off = (base_row + local_i) * bytes_per_snp;
                    let dst_off = dst_k * bytes_per_snp;
                    chunk
                        .packed
                        .copy_within(src_off..src_off + bytes_per_snp, dst_off);
                }
                chunk.lut4[dst_k * 4..dst_k * 4 + 4].copy_from_slice(&lut);
                write_local += 1;
                if method == 1 {
                    chunk.varsum += var;
                }
            }
        }
        chunk.kept_rows = base_row + write_local;
        chunk.scanned_rows += avail;
        it.set_cursor(start_snp + avail);
    }
    chunk.eof = it.cursor() >= n_total;
    Ok(())
}

/// Exact per-candidate-chunk peak GPU memory footprint for 2-slot GRM streaming.
/// Computes panel allocations from the candidate `rows` rather than `n_total`, so
/// tight budgets shrink `rows` instead of prematurely falling back to CPU.
fn grm_gpu_peak_bytes_for_rows(
    backend_tag: &str,
    retained_staging_bytes: u64,
    n_samples: usize,
    bytes_per_snp: usize,
    use_fp16: bool,
    rows: usize,
) -> u64 {
    const MAX_PANEL_BYTES: u64 = 128 * 1024 * 1024;
    let n_aligned = ((n_samples as u64).saturating_add(31) & !31u64).max(32);
    let grm_out_bytes = n_aligned.saturating_mul(n_aligned).saturating_mul(4);
    let rows_u64 = rows as u64;
    let panel_bytes = if backend_tag == "ascend" {
        let f32_panel = rows_u64
            .saturating_mul(n_aligned)
            .saturating_mul(4)
            .min(MAX_PANEL_BYTES);
        let f16_panel = if use_fp16 {
            rows_u64
                .saturating_mul(n_aligned)
                .saturating_mul(2)
                .min(MAX_PANEL_BYTES / 2)
        } else {
            0
        };
        f32_panel.saturating_add(f16_panel)
    } else {
        let elem_bytes = if use_fp16 { 2u64 } else { 4u64 };
        rows_u64
            .saturating_mul(n_aligned)
            .saturating_mul(elem_bytes)
            .min(MAX_PANEL_BYTES)
    };
    let two_slot_packed_bytes = rows_u64
        .saturating_mul((bytes_per_snp as u64).saturating_add(16))
        .saturating_mul(2);
    let workspace_bytes = 64u64 * 1024 * 1024;
    retained_staging_bytes
        .saturating_add(grm_out_bytes)
        .saturating_add(panel_bytes)
        .saturating_add(two_slot_packed_bytes)
        .saturating_add(workspace_bytes)
}

/// Plans the largest GRM streaming chunk row count (up to the 128 MiB / 32,768-row
/// default target, aligned down to 32 rows) whose exact peak fits within `budget_bytes`.
/// Automatically shrinks the chunk when a large block does not fit, and returns `None`
/// only when even `min_rows` exceeds `budget_bytes`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_grm_gpu_chunk_rows_from_budget(
    backend_tag: &str,
    budget_bytes: u64,
    retained_staging_bytes: u64,
    n_samples: usize,
    bytes_per_snp: usize,
    use_fp16: bool,
    min_rows: usize,
    max_rows: usize,
    total_rows: usize,
) -> Option<usize> {
    if total_rows == 0 || budget_bytes == 0 || n_samples == 0 || bytes_per_snp == 0 {
        return None;
    }
    let cap_max = max_rows.max(1).min(total_rows);
    let cap_min = min_rows.max(1).min(cap_max);
    if grm_gpu_peak_bytes_for_rows(
        backend_tag,
        retained_staging_bytes,
        n_samples,
        bytes_per_snp,
        use_fp16,
        cap_min,
    ) > budget_bytes
    {
        return None;
    }
    const DEFAULT_SLOT_CAP: u64 = 128 * 1024 * 1024;
    let n_aligned = ((n_samples as u64).saturating_add(31) & !31u64).max(32);
    let elem_bytes = if use_fp16 { 2u64 } else { 4u64 };
    let row_weight = (bytes_per_snp as u64)
        .saturating_add(16)
        .saturating_add(n_aligned.saturating_mul(elem_bytes))
        .max(1);
    let target_hi =
        ((DEFAULT_SLOT_CAP / row_weight).min(usize::MAX as u64) as usize).clamp(cap_min, cap_max);

    let mut lo = cap_min;
    let mut hi = target_hi;
    let mut best = cap_min;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let peak = grm_gpu_peak_bytes_for_rows(
            backend_tag,
            retained_staging_bytes,
            n_samples,
            bytes_per_snp,
            use_fp16,
            mid,
        );
        if peak <= budget_bytes {
            best = mid;
            lo = mid.saturating_add(1);
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    let aligned = if best >= 32 {
        (best & !31usize).max(cap_min)
    } else {
        best.max(1)
    };
    Some(aligned)
}

#[allow(clippy::too_many_arguments)]
fn grm_stream_bed_gpu_f32(
    gpu_ctx: &crate::bed2bit_gpu::Bed2BitGpuContext,
    it: &mut BedSnpIter,
    n_total: usize,
    n_samples: usize,
    method: usize,
    maf_thr: f32,
    miss_thr: f32,
    het_thr: f32,
    snps_only: bool,
    progress_callback: Option<&Py<PyAny>>,
    notify_step: usize,
    last_notified: &mut usize,
    pool: Option<&std::sync::Arc<rayon::ThreadPool>>,
    stage_timing: bool,
) -> Result<(Vec<f32>, usize), GrmGpuError> {
    let bytes_per_snp = it.bytes_per_snp();
    if snps_only && it.sites.len() != n_total {
        return Err(GrmGpuError::Fatal(
            "snps_only filter requires BED site metadata during GRM scan".to_string(),
        ));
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
    let planned_rows = plan_grm_gpu_chunk_rows_from_budget(
        gpu_ctx.backend_tag(),
        gpu_ctx.gpu_budget_bytes(),
        gpu_ctx.current_staging_bytes(),
        n_samples,
        bytes_per_snp,
        use_fp16,
        256,
        32_768,
        n_total,
    )
    .ok_or_else(|| {
        GrmGpuError::Recoverable(
            "GPU memory budget (80%) insufficient for 2-slot GRM streaming".to_string(),
        )
    })?;
    let chunk_rows = std::env::var("JX_GRM_GPU_CHUNK_ROWS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .map(|v| v.min(planned_rows))
        .unwrap_or(planned_rows)
        .min(n_total)
        .max(1);
    let flush_every = std::env::var("JX_GRM_GPU_FLUSH_EVERY")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(16usize);
    let mut accum = gpu_ctx
        .create_grm_accum(n_samples, chunk_rows, bytes_per_snp, use_fp16, flush_every)
        .map_err(GrmGpuError::Recoverable)?;

    let eps = 1e-12_f32;
    let total_t0 = Instant::now();
    let mut prep_secs = 0.0_f64;
    let mut gpu_secs = 0.0_f64;
    let mut gpu_ok_chunks = 0u64;
    let mut grm = vec![0.0_f64; n_samples.saturating_mul(n_samples)];
    let mut chunk_a = GrmGpuChunk::new(chunk_rows, bytes_per_snp);
    let mut chunk_b = GrmGpuChunk::new(chunk_rows, bytes_per_snp);
    let mut scratch_meta = Vec::<Option<([f32; 4], f64)>>::new();
    let mut eff_m = 0usize;
    let mut scanned = 0usize;
    let mut varsum_acc = 0.0_f64;

    let prep_t0 = Instant::now();
    fill_grm_gpu_chunk(
        it,
        &mut chunk_a,
        &mut scratch_meta,
        chunk_rows,
        bytes_per_snp,
        n_total,
        n_samples,
        method,
        maf_thr,
        miss_thr,
        het_thr,
        snps_only,
        eps,
        pool,
    )
    .map_err(GrmGpuError::Fatal)?;
    prep_secs += prep_t0.elapsed().as_secs_f64();

    let mut use_a = true;
    loop {
        check_ctrlc().map_err(GrmGpuError::Fatal)?;
        let (cur, next) = if use_a {
            (&chunk_a, &mut chunk_b)
        } else {
            (&chunk_b, &mut chunk_a)
        };
        let cur_kept = cur.kept_rows;
        let cur_scanned = cur.scanned_rows;
        let cur_varsum = cur.varsum;
        let cur_eof = cur.eof;

        let (gpu_res, next_prep_res, gpu_dt, prep_dt) = std::thread::scope(|scope| {
            let gpu_handle = if cur_kept > 0 {
                Some(scope.spawn(|| -> (Result<(), String>, f64) {
                    let gt0 = Instant::now();
                    let r = accum.push_chunk(
                        &cur.packed[..cur_kept * bytes_per_snp],
                        &cur.lut4[..cur_kept * 4],
                        cur_kept,
                        &mut grm,
                    );
                    (r, gt0.elapsed().as_secs_f64())
                }))
            } else {
                None
            };
            let (prep_r, pt) = if !cur_eof {
                let pt0 = Instant::now();
                let r = fill_grm_gpu_chunk(
                    it,
                    next,
                    &mut scratch_meta,
                    chunk_rows,
                    bytes_per_snp,
                    n_total,
                    n_samples,
                    method,
                    maf_thr,
                    miss_thr,
                    het_thr,
                    snps_only,
                    eps,
                    pool,
                );
                (r, pt0.elapsed().as_secs_f64())
            } else {
                (Ok(()), 0.0_f64)
            };
            let (gpu_r, gt) = match gpu_handle {
                Some(h) => h
                    .join()
                    .unwrap_or_else(|_| (Err("GRM GPU worker thread panicked".to_string()), 0.0)),
                None => (Ok(()), 0.0_f64),
            };
            (gpu_r, prep_r, gt, pt)
        });
        gpu_res.map_err(GrmGpuError::Recoverable)?;
        next_prep_res.map_err(GrmGpuError::Fatal)?;
        if cur_kept > 0 {
            gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
            gpu_secs += gpu_dt;
        }
        prep_secs += prep_dt;
        eff_m = eff_m.saturating_add(cur_kept);
        scanned = scanned.saturating_add(cur_scanned);
        if method == 1 {
            varsum_acc += cur_varsum;
        }
        grm_progress_notify(
            progress_callback,
            scanned.min(n_total.saturating_sub(1)),
            n_total,
            notify_step,
            last_notified,
            cur_eof,
        )
        .map_err(GrmGpuError::Fatal)?;
        if cur_eof {
            break;
        }
        use_a = !use_a;
    }
    let fin_t0 = Instant::now();
    accum.finish(&mut grm).map_err(GrmGpuError::Recoverable)?;
    gpu_secs += fin_t0.elapsed().as_secs_f64();

    if eff_m == 0 {
        return Err(GrmGpuError::Fatal(
            "No SNPs remained after filtering; GRM is empty.".to_string(),
        ));
    }
    let scale = if method == 1 {
        if !(varsum_acc.is_finite() && varsum_acc > 0.0) {
            return Err(GrmGpuError::Fatal(
                "invalid centered GRM denominator: sum(2p(1-p)) <= 0".to_string(),
            ));
        }
        varsum_acc
    } else {
        eff_m as f64
    };
    if !(scale.is_finite() && scale > 0.0) {
        return Err(GrmGpuError::Fatal("invalid GRM scale factor".to_string()));
    }
    let inv_scale = 1.0_f64 / scale;
    unsafe {
        grm_scale_and_symmetrize_raw_f64(grm.as_mut_ptr(), n_samples, inv_scale);
    }
    if stage_timing || env_truthy("JX_GWAS_TIMING") {
        let total_secs = total_t0.elapsed().as_secs_f64();
        let gpu_tag =
            crate::bed2bit_gpu::format_gpu_exec_tag(Some(gpu_ctx.backend_tag()), gpu_ok_chunks, 0);
        eprintln!(
            "[grm] bed2bit_gpu={} prec={} flush={} prep={:.3}s gpu={:.3}s total={:.3}s n_samples={} eff_m={} chunk_rows={}",
            gpu_tag,
            if use_fp16 { "fp16" } else { "fp32" },
            flush_every,
            prep_secs,
            gpu_secs,
            total_secs,
            n_samples,
            eff_m,
            chunk_rows,
        );
    }
    grm_progress_notify(
        progress_callback,
        n_total,
        n_total,
        notify_step,
        last_notified,
        true,
    )
    .map_err(GrmGpuError::Fatal)?;
    let grm_f32: Vec<f32> = grm.into_iter().map(|v| v as f32).collect();
    Ok((grm_f32, eff_m))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    method=1,
    maf_threshold=0.02,
    max_missing_rate=0.05,
    het_threshold=0.0,
    snps_only=false,
    block_cols=65536,
    threads=0,
    progress_callback=None,
    progress_every=0,
    mmap_window_mb=None
))]
pub fn grm_stream_bed_f32<'py>(
    py: Python<'py>,
    prefix: String,
    method: usize,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    mmap_window_mb: Option<usize>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, usize, usize)> {
    if method != 1 && method != 2 {
        return Err(PyRuntimeError::new_err(format!(
            "unsupported method={method}; expected 1 (centered) or 2 (standardized)"
        )));
    }
    let maf_thr = maf_threshold.clamp(0.0, 0.5);
    let miss_thr = max_missing_rate.clamp(0.0, 1.0);
    let het_thr = het_threshold.clamp(0.0, 1.0);
    let use_extra_filters = grm_stream_requires_extra_filters(snps_only, het_thr);
    let two_stage_default_on = std::env::var("JX_GRM_STREAM_TWO_STAGE")
        .ok()
        .map(|s| {
            let t = s.trim().to_ascii_lowercase();
            matches!(t.as_str(), "1" | "true" | "yes" | "on")
        })
        .unwrap_or(false);

    // Keep f32 I/O, but accumulate in f64 so the stream/packed routes stay numerically aligned.
    if two_stage_default_on && mmap_window_mb.is_none() {
        let (
            packed_arr,
            _miss_arr,
            maf_arr,
            _std_arr,
            row_flip_arr,
            _site_keep_arr,
            n_samples,
            _n_total_sites,
        ) = crate::gfreader::prepare_bed_2bit_packed(
            py,
            prefix.clone(),
            maf_thr,
            miss_thr,
            het_thr,
            snps_only,
        )?;
        let packed_ro = packed_arr.readonly();
        let packed_view = packed_ro.as_array();
        if packed_view.ndim() != 2 {
            return Err(PyRuntimeError::new_err(
                "packed BED payload must be 2D (m, bytes_per_snp).",
            ));
        }
        let eff_m = packed_view.shape()[0];
        if eff_m == 0 {
            return Err(PyRuntimeError::new_err(
                "No SNPs remained after packed BED filtering; GRM is empty.",
            ));
        }
        let maf_ro = maf_arr.readonly();
        let row_flip_ro = row_flip_arr.readonly();
        if maf_ro.len() != eff_m || row_flip_ro.len() != eff_m {
            return Err(PyRuntimeError::new_err(format!(
                "packed BED metadata length mismatch: packed_rows={eff_m}, maf={}, row_flip={}",
                maf_ro.len(),
                row_flip_ro.len()
            )));
        }
        let grm64 = grm_packed_f64(
            py,
            packed_ro,
            n_samples,
            row_flip_ro,
            maf_ro,
            None,
            method,
            block_cols,
            threads,
            progress_callback,
            progress_every,
        )?;
        let grm64_ro = grm64.readonly();
        let grm64_slice = grm64_ro
            .as_slice()
            .map_err(|_| PyRuntimeError::new_err("GRM array is not contiguous"))?;
        let grm32_owned: Vec<f32> = grm64_slice.iter().map(|&v| v as f32).collect();
        let grm32 = PyArray2::from_owned_array(
            py,
            Array2::from_shape_vec((n_samples, n_samples), grm32_owned)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )
        .into_bound();
        return Ok((grm32, eff_m, n_samples));
    }

    let mut it = open_grm_bed_iter(&prefix, use_extra_filters, het_thr, mmap_window_mb)
        .map_err(PyRuntimeError::new_err)?;
    let n_samples = it.n_samples();
    let n_total = it.n_snps();
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("BED sample count is zero."));
    }
    if n_total == 0 {
        return Err(PyRuntimeError::new_err("BED SNP count is zero."));
    }

    let total_threads = effective_threads(threads);
    let overlap_enabled = grm_overlap_enabled_default();
    let can_parallel_decode = true;
    let decode_threads_hint = if can_parallel_decode {
        grm_decode_threads(total_threads, overlap_enabled)
    } else {
        1usize
    };
    let parallel_decode_pref =
        std::env::var("JX_GRM_STREAM_PAR_DECODE").unwrap_or_else(|_| "auto".to_string());
    let parallel_decode_pref_lc = parallel_decode_pref.trim().to_ascii_lowercase();
    let parallel_decode_min_samples = std::env::var("JX_GRM_STREAM_PAR_DECODE_MIN_SAMPLES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(2048usize);
    let parallel_decode_min_snps = std::env::var("JX_GRM_STREAM_PAR_DECODE_MIN_SNPS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(1_000_000usize);
    let parallel_decode = if !can_parallel_decode || decode_threads_hint <= 1 {
        false
    } else {
        match parallel_decode_pref_lc.as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => n_samples >= parallel_decode_min_samples || n_total >= parallel_decode_min_snps,
        }
    };
    let decode_threads = if parallel_decode {
        decode_threads_hint.max(1)
    } else {
        1usize
    };
    let blas_threads = grm_blas_threads(total_threads, decode_threads, overlap_enabled);
    let decode_pool = if decode_threads > 1 {
        get_cached_pool(decode_threads)?
    } else {
        None
    };
    let row_step = grm_stream_block_rows(
        block_cols.max(1),
        n_total.max(1),
        n_samples,
        std::mem::size_of::<f32>(),
    );
    let decode_batch_rows =
        grm_stream_decode_batch_rows(row_step, n_samples, std::mem::size_of::<f32>());
    let notify_step = if progress_every == 0 {
        row_step
    } else {
        progress_every.max(1)
    };
    let cblas_copy_rhs = std::env::var("JX_GRM_PACKED_CBLAS_COPY_RHS")
        .ok()
        .map(|s| s.trim().eq_ignore_ascii_case("1") || s.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let cblas_force_tmp_accum = std::env::var("JX_GRM_PACKED_CBLAS_BETA0")
        .ok()
        .map(|s| {
            let t = s.trim().to_ascii_lowercase();
            matches!(t.as_str(), "1" | "true" | "yes" | "on")
        })
        .unwrap_or(false);
    let accum_mode =
        grm_accum_mode_from_env("JX_GRM_STREAM_ACCUM").map_err(PyRuntimeError::new_err)?;
    let stream_prestat_core_requested = std::env::var("JX_GRM_STREAM_PRESTAT_CORE")
        .ok()
        .map(|s| {
            let t = s.trim().to_ascii_lowercase();
            !matches!(t.as_str(), "0" | "false" | "no" | "off")
        })
        .unwrap_or(false);
    let stream_prestat_core =
        (stream_prestat_core_requested && !it.is_windowed()) || use_extra_filters;
    let stage_timing = env_truthy("JX_GRM_STREAM_STAGE_TIMING");

    let mut last_notified = 0usize;
    if it.bytes_per_snp() == (n_samples + 3) / 4 {
        if let Some(gpu_ctx) =
            crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(n_total, n_samples, n_samples)
                .map_err(crate::bed2bit_gpu::Bed2BitGpuInitError::new_err)?
        {
            if gpu_ctx.can_hold_grm_f32(n_samples) {
                let gpu_pool = if total_threads > 1 {
                    get_cached_pool(total_threads)?
                } else {
                    None
                };
                let gpu_res = py.detach(|| -> Result<(Vec<f32>, usize), GrmGpuError> {
                    grm_stream_bed_gpu_f32(
                        gpu_ctx.as_ref(),
                        &mut it,
                        n_total,
                        n_samples,
                        method,
                        maf_thr,
                        miss_thr,
                        het_thr,
                        snps_only,
                        progress_callback.as_ref(),
                        notify_step,
                        &mut last_notified,
                        gpu_pool.as_ref(),
                        stage_timing,
                    )
                });
                match gpu_res {
                    Ok((grm_owned, eff_m)) => {
                        let grm_arr = PyArray2::from_owned_array(
                            py,
                            Array2::from_shape_vec((n_samples, n_samples), grm_owned)
                                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
                        )
                        .into_bound();
                        return Ok((grm_arr, eff_m, n_samples));
                    }
                    Err(GrmGpuError::Recoverable(msg)) => {
                        if stage_timing || env_truthy("JX_GWAS_TIMING") {
                            eprintln!(
                                "[grm] bed2bit_gpu=cpu({}_fallback=1) reason={}",
                                gpu_ctx.backend_tag(),
                                msg
                            );
                        }
                        it.set_cursor(0);
                    }
                    Err(GrmGpuError::Fatal(msg)) => {
                        return Err(map_err_string_to_py(msg));
                    }
                }
            }
        }
    }

    let grm_vec = py
        .detach(move || -> Result<(Vec<f32>, usize), String> {
            let _blas_guard = BlasThreadGuard::enter(blas_threads.max(1));
            let total_t0 = Instant::now();
            let mut decode_secs = 0.0_f64;
            let mut gemm_secs = 0.0_f64;
            let mut grm = Vec::<f64>::with_capacity(n_samples * n_samples);
            let grm_ptr = grm.as_mut_ptr();
            let mut block_a = vec![0.0_f32; row_step * n_samples];
            let mut block_b = vec![0.0_f32; row_step * n_samples];
            let mut grm_tmp = vec![0.0_f32; n_samples * n_samples];
            let mut eff_m = 0usize;
            let mut scanned = 0usize;
            let mut varsum_acc = 0.0_f64;
            let progress_pre_final_cap = n_total.saturating_sub(1);
            let progress_phase1_cap = if stream_prestat_core {
                progress_pre_final_cap / 2
            } else {
                0usize
            };
            let progress_phase2_cap = progress_pre_final_cap;
            let eps = 1e-12_f32;
            let pipeline_overlap = overlap_enabled && (total_threads > 1) && (n_total > row_step);
            let mut use_a = true;
            let mut is_first_block = true;
            let mut accum_mode_runtime = accum_mode;
            let mut prepared_cursor = 0usize;
            let mut prepared_raw_scanned = 0usize;
            let mut prestats: Option<GrmStreamPreStatsF32> = None;

            let (mut cur_rows, mut cur_scanned, mut cur_varsum, mut cur_eof) =
                if stream_prestat_core {
                    let prep_t0 = Instant::now();
                    let ps = grm_stream_scan_prestats_f32(
                        &mut it,
                        n_total,
                        n_samples,
                        method,
                        maf_thr,
                        miss_thr,
                        het_thr,
                        snps_only,
                        eps,
                        progress_callback.as_ref(),
                        notify_step,
                        &mut last_notified,
                        progress_phase1_cap,
                    )?;
                    decode_secs += prep_t0.elapsed().as_secs_f64();
                    if ps.eff_m == 0 {
                        return Err(
                            "No SNPs remained after pre-stat filtering; GRM is empty.".to_string(),
                        );
                    }
                    if method == 1 {
                        varsum_acc = ps.varsum;
                    }

                    let decode_t0 = Instant::now();
                    let (rows, scanned_now, eof_now) = decode_grm_stream_block_prepared_into_f32(
                        &it,
                        &mut block_a,
                        row_step,
                        n_samples,
                        &ps.keep_indices,
                        &ps.prepared_rows,
                        &mut prepared_cursor,
                        &mut prepared_raw_scanned,
                        n_total,
                        parallel_decode,
                        decode_pool.as_ref(),
                    );
                    decode_secs += decode_t0.elapsed().as_secs_f64();
                    prestats = Some(ps);
                    (rows, scanned_now, 0.0_f64, eof_now)
                } else {
                    let decode_t0 = Instant::now();
                    let out = decode_grm_stream_block_dispatch_f32(
                        &mut it,
                        &mut block_a,
                        row_step,
                        n_samples,
                        method,
                        maf_thr,
                        miss_thr,
                        eps,
                        parallel_decode,
                        decode_batch_rows,
                        decode_pool.as_ref(),
                    );
                    decode_secs += decode_t0.elapsed().as_secs_f64();
                    out
                };

            loop {
                check_ctrlc()?;

                if cur_rows == 0 {
                    scanned = scanned.saturating_add(cur_scanned);
                    let done_cb = if stream_prestat_core {
                        let eff_total = prestats
                            .as_ref()
                            .map(|ps| ps.eff_m)
                            .unwrap_or(1usize)
                            .max(1usize);
                        grm_progress_map_between(
                            eff_m.min(eff_total),
                            eff_total,
                            progress_phase1_cap,
                            progress_phase2_cap,
                        )
                    } else {
                        grm_progress_map_ratio(scanned, n_total, progress_phase2_cap)
                    };
                    grm_progress_notify(
                        progress_callback.as_ref(),
                        done_cb,
                        n_total,
                        notify_step,
                        &mut last_notified,
                        cur_eof,
                    )?;
                    if cur_eof {
                        break;
                    }
                    let decode_t0 = Instant::now();
                    let next = if stream_prestat_core {
                        let ps = prestats
                            .as_ref()
                            .ok_or_else(|| "missing pre-stat cache".to_string())?;
                        if use_a {
                            let (rows, scanned_now, eof_now) =
                                decode_grm_stream_block_prepared_into_f32(
                                    &it,
                                    &mut block_a,
                                    row_step,
                                    n_samples,
                                    &ps.keep_indices,
                                    &ps.prepared_rows,
                                    &mut prepared_cursor,
                                    &mut prepared_raw_scanned,
                                    n_total,
                                    parallel_decode,
                                    decode_pool.as_ref(),
                                );
                            (rows, scanned_now, 0.0_f64, eof_now)
                        } else {
                            let (rows, scanned_now, eof_now) =
                                decode_grm_stream_block_prepared_into_f32(
                                    &it,
                                    &mut block_b,
                                    row_step,
                                    n_samples,
                                    &ps.keep_indices,
                                    &ps.prepared_rows,
                                    &mut prepared_cursor,
                                    &mut prepared_raw_scanned,
                                    n_total,
                                    parallel_decode,
                                    decode_pool.as_ref(),
                                );
                            (rows, scanned_now, 0.0_f64, eof_now)
                        }
                    } else if use_a {
                        decode_grm_stream_block_dispatch_f32(
                            &mut it,
                            &mut block_a,
                            row_step,
                            n_samples,
                            method,
                            maf_thr,
                            miss_thr,
                            eps,
                            parallel_decode,
                            decode_batch_rows,
                            decode_pool.as_ref(),
                        )
                    } else {
                        decode_grm_stream_block_dispatch_f32(
                            &mut it,
                            &mut block_b,
                            row_step,
                            n_samples,
                            method,
                            maf_thr,
                            miss_thr,
                            eps,
                            parallel_decode,
                            decode_batch_rows,
                            decode_pool.as_ref(),
                        )
                    };
                    decode_secs += decode_t0.elapsed().as_secs_f64();
                    (cur_rows, cur_scanned, cur_varsum, cur_eof) = next;
                    continue;
                }

                let mut next_meta = (0usize, 0usize, 0.0_f64, true);
                if pipeline_overlap && !cur_eof {
                    if use_a {
                        let (gemm_dt, decode_dt, nxt) = std::thread::scope(
                            |scope| -> Result<(f64, f64, (usize, usize, f64, bool)), String> {
                                let decode_handle = scope.spawn(|| {
                                    let dt0 = Instant::now();
                                    let nxt = if stream_prestat_core {
                                        let ps =
                                            prestats.as_ref().expect("missing pre-stat cache");
                                        let (rows, scanned_now, eof_now) =
                                            decode_grm_stream_block_prepared_into_f32(
                                                &it,
                                                &mut block_b,
                                                row_step,
                                                n_samples,
                                                &ps.keep_indices,
                                                &ps.prepared_rows,
                                                &mut prepared_cursor,
                                                &mut prepared_raw_scanned,
                                                n_total,
                                                parallel_decode,
                                                decode_pool.as_ref(),
                                            );
                                        (rows, scanned_now, 0.0_f64, eof_now)
                                    } else {
                                        decode_grm_stream_block_dispatch_f32(
                                            &mut it,
                                            &mut block_b,
                                            row_step,
                                            n_samples,
                                            method,
                                            maf_thr,
                                            miss_thr,
                                            eps,
                                            parallel_decode,
                                            decode_batch_rows,
                                            decode_pool.as_ref(),
                                        )
                                    };
                                    (nxt, dt0.elapsed().as_secs_f64())
                                });
                                let gt0 = Instant::now();
                                let block_len = cur_rows * n_samples;
                                if accum_mode_runtime == GrmAccumMode::Auto {
                                    accum_mode_runtime = resolve_grm_accum_mode_f32(
                                        accum_mode_runtime,
                                        &block_a[..block_len],
                                        cur_rows,
                                        n_samples,
                                    );
                                }
                                grm_rankk_update_raw_mixed_f32_to_f64(
                                    grm_ptr,
                                    &block_a[..block_len],
                                    cur_rows,
                                    n_samples,
                                    accum_mode_runtime,
                                    cblas_copy_rhs,
                                    is_first_block,
                                    cblas_force_tmp_accum,
                                    0,
                                    &mut grm_tmp,
                                )?;
                                let gemm_dt = gt0.elapsed().as_secs_f64();
                                let (decode_out, decode_dt) = decode_handle.join().map_err(|_| {
                                    "stream decode worker thread panicked".to_string()
                                })?;
                                Ok((gemm_dt, decode_dt, decode_out))
                            },
                        )?;
                        gemm_secs += gemm_dt;
                        decode_secs += decode_dt;
                        next_meta = nxt;
                    } else {
                        let (gemm_dt, decode_dt, nxt) = std::thread::scope(
                            |scope| -> Result<(f64, f64, (usize, usize, f64, bool)), String> {
                                let decode_handle = scope.spawn(|| {
                                    let dt0 = Instant::now();
                                    let nxt = if stream_prestat_core {
                                        let ps =
                                            prestats.as_ref().expect("missing pre-stat cache");
                                        let (rows, scanned_now, eof_now) =
                                            decode_grm_stream_block_prepared_into_f32(
                                                &it,
                                                &mut block_a,
                                                row_step,
                                                n_samples,
                                                &ps.keep_indices,
                                                &ps.prepared_rows,
                                                &mut prepared_cursor,
                                                &mut prepared_raw_scanned,
                                                n_total,
                                                parallel_decode,
                                                decode_pool.as_ref(),
                                            );
                                        (rows, scanned_now, 0.0_f64, eof_now)
                                    } else {
                                        decode_grm_stream_block_dispatch_f32(
                                            &mut it,
                                            &mut block_a,
                                            row_step,
                                            n_samples,
                                            method,
                                            maf_thr,
                                            miss_thr,
                                            eps,
                                            parallel_decode,
                                            decode_batch_rows,
                                            decode_pool.as_ref(),
                                        )
                                    };
                                    (nxt, dt0.elapsed().as_secs_f64())
                                });
                                let gt0 = Instant::now();
                                let block_len = cur_rows * n_samples;
                                if accum_mode_runtime == GrmAccumMode::Auto {
                                    accum_mode_runtime = resolve_grm_accum_mode_f32(
                                        accum_mode_runtime,
                                        &block_b[..block_len],
                                        cur_rows,
                                        n_samples,
                                    );
                                }
                                grm_rankk_update_raw_mixed_f32_to_f64(
                                    grm_ptr,
                                    &block_b[..block_len],
                                    cur_rows,
                                    n_samples,
                                    accum_mode_runtime,
                                    cblas_copy_rhs,
                                    is_first_block,
                                    cblas_force_tmp_accum,
                                    0,
                                    &mut grm_tmp,
                                )?;
                                let gemm_dt = gt0.elapsed().as_secs_f64();
                                let (decode_out, decode_dt) = decode_handle.join().map_err(|_| {
                                    "stream decode worker thread panicked".to_string()
                                })?;
                                Ok((gemm_dt, decode_dt, decode_out))
                            },
                        )?;
                        gemm_secs += gemm_dt;
                        decode_secs += decode_dt;
                        next_meta = nxt;
                    }
                } else {
                    let gemm_t0 = Instant::now();
                    if use_a {
                        let block_len = cur_rows * n_samples;
                        if accum_mode_runtime == GrmAccumMode::Auto {
                            accum_mode_runtime = resolve_grm_accum_mode_f32(
                                accum_mode_runtime,
                                &block_a[..block_len],
                                cur_rows,
                                n_samples,
                            );
                        }
                        grm_rankk_update_raw_mixed_f32_to_f64(
                            grm_ptr,
                            &block_a[..block_len],
                            cur_rows,
                            n_samples,
                            accum_mode_runtime,
                            cblas_copy_rhs,
                            is_first_block,
                            cblas_force_tmp_accum,
                            0,
                            &mut grm_tmp,
                        )?;
                    } else {
                        let block_len = cur_rows * n_samples;
                        if accum_mode_runtime == GrmAccumMode::Auto {
                            accum_mode_runtime = resolve_grm_accum_mode_f32(
                                accum_mode_runtime,
                                &block_b[..block_len],
                                cur_rows,
                                n_samples,
                            );
                        }
                        grm_rankk_update_raw_mixed_f32_to_f64(
                            grm_ptr,
                            &block_b[..block_len],
                            cur_rows,
                            n_samples,
                            accum_mode_runtime,
                            cblas_copy_rhs,
                            is_first_block,
                            cblas_force_tmp_accum,
                            0,
                            &mut grm_tmp,
                        )?;
                    }
                    gemm_secs += gemm_t0.elapsed().as_secs_f64();
                    if !cur_eof {
                        let decode_t0 = Instant::now();
                        next_meta = if stream_prestat_core {
                            let ps = prestats
                                .as_ref()
                                .ok_or_else(|| "missing pre-stat cache".to_string())?;
                            if use_a {
                                let (rows, scanned_now, eof_now) =
                                    decode_grm_stream_block_prepared_into_f32(
                                        &it,
                                        &mut block_b,
                                        row_step,
                                        n_samples,
                                        &ps.keep_indices,
                                        &ps.prepared_rows,
                                        &mut prepared_cursor,
                                        &mut prepared_raw_scanned,
                                        n_total,
                                        parallel_decode,
                                        decode_pool.as_ref(),
                                    );
                                (rows, scanned_now, 0.0_f64, eof_now)
                            } else {
                                let (rows, scanned_now, eof_now) =
                                    decode_grm_stream_block_prepared_into_f32(
                                        &it,
                                        &mut block_a,
                                        row_step,
                                        n_samples,
                                        &ps.keep_indices,
                                        &ps.prepared_rows,
                                        &mut prepared_cursor,
                                        &mut prepared_raw_scanned,
                                        n_total,
                                        parallel_decode,
                                        decode_pool.as_ref(),
                                    );
                                (rows, scanned_now, 0.0_f64, eof_now)
                            }
                        } else if use_a {
                            decode_grm_stream_block_dispatch_f32(
                                &mut it,
                                &mut block_b,
                                row_step,
                                n_samples,
                                method,
                                maf_thr,
                                miss_thr,
                                eps,
                                parallel_decode,
                                decode_batch_rows,
                                decode_pool.as_ref(),
                            )
                        } else {
                            decode_grm_stream_block_dispatch_f32(
                                &mut it,
                                &mut block_a,
                                row_step,
                                n_samples,
                                method,
                                maf_thr,
                                miss_thr,
                                eps,
                                parallel_decode,
                                decode_batch_rows,
                                decode_pool.as_ref(),
                            )
                        };
                        decode_secs += decode_t0.elapsed().as_secs_f64();
                    }
                }
                is_first_block = false;

                scanned = scanned.saturating_add(cur_scanned);
                eff_m = eff_m.saturating_add(cur_rows);
                if method == 1 {
                    varsum_acc += cur_varsum;
                }

                let done_cb = if stream_prestat_core {
                    let eff_total = prestats
                        .as_ref()
                        .map(|ps| ps.eff_m)
                        .unwrap_or(1usize)
                        .max(1usize);
                    grm_progress_map_between(
                        eff_m.min(eff_total),
                        eff_total,
                        progress_phase1_cap,
                        progress_phase2_cap,
                    )
                } else {
                    grm_progress_map_ratio(scanned, n_total, progress_phase2_cap)
                };
                grm_progress_notify(
                    progress_callback.as_ref(),
                    done_cb,
                    n_total,
                    notify_step,
                    &mut last_notified,
                    cur_eof,
                )?;

                if cur_eof {
                    break;
                }
                (cur_rows, cur_scanned, cur_varsum, cur_eof) = next_meta;
                use_a = !use_a;
            }

            if eff_m == 0 {
                return Err("No SNPs remained after filtering; GRM is empty.".to_string());
            }
            let scale = if method == 1 {
                if !(varsum_acc.is_finite() && varsum_acc > 0.0) {
                    return Err(
                        "invalid centered GRM denominator: sum(2p(1-p)) <= 0".to_string(),
                    );
                }
                varsum_acc
            } else {
                eff_m as f64
            };
            if !(scale.is_finite() && scale > 0.0) {
                return Err("invalid GRM scale factor".to_string());
            }
            let inv_scale = 1.0_f64 / scale;
            unsafe {
                grm_scale_and_symmetrize_raw_f64(grm_ptr, n_samples, inv_scale);
                grm.set_len(n_samples * n_samples);
            }

            if stage_timing {
                let total_secs = total_t0.elapsed().as_secs_f64();
                let other_secs = (total_secs - decode_secs - gemm_secs).max(0.0_f64);
                let to_pct = |x: f64| -> f64 {
                    if total_secs > 0.0 {
                        x * 100.0 / total_secs
                    } else {
                        0.0
                    }
                };
                eprintln!(
                    "GRM stream timing: decode={:.3}s ({:.1}%), gemm={:.3}s ({:.1}%), \
other={:.3}s ({:.1}%), total={:.3}s, row_step={}, decode_batch_rows={}, n_samples={}, eff_m={}, \
threads_total={}, decode_threads={}, blas_threads={}, overlap={}, par_decode={}, accum={}, prestat_core={}",
                    decode_secs,
                    to_pct(decode_secs),
                    gemm_secs,
                    to_pct(gemm_secs),
                    other_secs,
                    to_pct(other_secs),
                    total_secs,
                    row_step,
                    decode_batch_rows,
                    n_samples,
                    eff_m,
                    total_threads,
                    decode_threads,
                    blas_threads,
                    if pipeline_overlap { "on" } else { "off" },
                    if parallel_decode { "on" } else { "off" },
                    grm_accum_mode_name(accum_mode_runtime),
                    if stream_prestat_core { "on" } else { "off" }
                );
            }
            grm_progress_notify(
                progress_callback.as_ref(),
                n_total,
                n_total,
                notify_step,
                &mut last_notified,
                true,
            )?;
            drop(grm_tmp);
            drop(block_a);
            drop(block_b);
            drop(prestats);
            let grm_f32: Vec<f32> = grm.into_iter().map(|v| v as f32).collect();
            Ok((grm_f32, eff_m))
        })
        .map_err(map_err_string_to_py)?;

    let (grm_owned, eff_m) = grm_vec;
    let grm_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((n_samples, n_samples), grm_owned)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    Ok((grm_arr, eff_m, n_samples))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    out_npy_path,
    method=1,
    maf_threshold=0.02,
    max_missing_rate=0.05,
    het_threshold=0.0,
    snps_only=false,
    block_cols=65536,
    threads=0,
    progress_callback=None,
    progress_every=0,
    mmap_window_mb=None
))]
pub fn grm_stream_bed_f32_to_npy(
    py: Python,
    prefix: String,
    out_npy_path: String,
    method: usize,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    mmap_window_mb: Option<usize>,
) -> PyResult<(usize, usize)> {
    let (grm_arr, eff_m, n_samples) = grm_stream_bed_f32(
        py,
        prefix,
        method,
        maf_threshold,
        max_missing_rate,
        het_threshold,
        snps_only,
        block_cols,
        threads,
        progress_callback,
        progress_every,
        mmap_window_mb,
    )?;
    let grm_ro = grm_arr.readonly();
    let data = grm_ro
        .as_slice()
        .map_err(|_| PyRuntimeError::new_err("GRM array is not contiguous"))?;
    write_npy_f32_matrix(&out_npy_path, data, n_samples, n_samples)
        .map_err(PyRuntimeError::new_err)?;
    Ok((eff_m, n_samples))
}

#[pyfunction]
#[pyo3(signature = (
    packed,
    n_samples,
    row_flip,
    row_maf,
    sample_indices=None,
    method=1,
    block_cols=65536,
    threads=0,
    progress_callback=None,
    progress_every=0
))]
pub fn grm_packed_f32_with_stats<'py>(
    py: Python<'py>,
    packed: PyReadonlyArray2<'py, u8>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    method: usize,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f64>>, f64)> {
    grm_packed_f32_with_stats_impl(
        py,
        packed,
        n_samples,
        row_flip,
        row_maf,
        sample_indices,
        method,
        block_cols,
        threads,
        progress_callback,
        progress_every,
    )
}

#[pyfunction]
#[pyo3(signature = (
    packed,
    n_samples,
    row_flip,
    row_maf,
    sample_indices=None,
    method=1,
    block_cols=65536,
    threads=0,
    progress_callback=None,
    progress_every=0
))]
pub fn grm_packed_f64_with_stats<'py>(
    py: Python<'py>,
    packed: PyReadonlyArray2<'py, u8>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    method: usize,
    block_cols: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>, f64)> {
    grm_packed_f64_with_stats_impl(
        py,
        packed,
        n_samples,
        row_flip,
        row_maf,
        sample_indices,
        method,
        block_cols,
        threads,
        progress_callback,
        progress_every,
    )
}

#[cfg(test)]
mod tests {
    use super::{grm_decode_threads_default_for_backend, open_grm_bed_iter};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn grm_decode_threads_accelerate_uses_four_decode_workers_on_eight_threads() {
        assert_eq!(grm_decode_threads_default_for_backend(1, "accelerate"), 1);
        assert_eq!(grm_decode_threads_default_for_backend(4, "accelerate"), 2);
        assert_eq!(grm_decode_threads_default_for_backend(8, "accelerate"), 4);
        assert_eq!(grm_decode_threads_default_for_backend(16, "accelerate"), 4);
    }

    #[test]
    fn grm_decode_threads_openblas_prefers_single_decode_thread() {
        assert_eq!(grm_decode_threads_default_for_backend(1, "openblas"), 1);
        assert_eq!(grm_decode_threads_default_for_backend(4, "openblas"), 1);
        assert_eq!(grm_decode_threads_default_for_backend(8, "openblas"), 1);
        assert_eq!(grm_decode_threads_default_for_backend(32, "openblas"), 1);
    }

    #[test]
    fn grm_filtering_keeps_memory_windowed_bed_decode() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_grm_windowed_filter_{}_{}",
            std::process::id(),
            stamp
        ));
        fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("case");
        fs::write(
            prefix.with_extension("fam"),
            "F1 I1 0 0 1 1\nF1 I2 0 0 1 1\nF1 I3 0 0 1 1\nF1 I4 0 0 1 1\n",
        )
        .unwrap();
        fs::write(prefix.with_extension("bim"), "1 rs1 0 1 A G\n").unwrap();
        fs::write(prefix.with_extension("bed"), [0x6c, 0x1b, 0x01, 0x00]).unwrap();

        let iter = open_grm_bed_iter(prefix.to_str().unwrap(), true, 0.0, Some(1)).unwrap();
        assert!(iter.is_windowed());

        drop(iter);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn grm_metal_syrk_chunk_matches_cpu_reference() {
        let Ok(ctx) = crate::bed2bit_gpu::Bed2BitGpuContext::global() else {
            return;
        };
        // 5 samples (non-multiple of 4 -> bytes_per_snp = 2), 3 SNPs with missing (0b01) & flip.
        let n = 5usize;
        let m = 3usize;
        let bps = (n + 3) / 4;
        let packed: Vec<u8> = vec![
            // SNP 0: [0, 1(miss), 2, 3] | [2]
            0b11_10_01_00,
            0b00_00_00_10,
            // SNP 1: [3, 2, 0, 0] | [1(miss)]
            0b00_00_10_11,
            0b00_00_00_01,
            // SNP 2: [2, 3, 2, 0] | [3]
            0b00_10_11_10,
            0b00_00_00_11,
        ];
        let lut4: Vec<f32> = vec![
            -0.8, 0.0, 0.2, 1.2, 1.5, 0.0, 0.5, -0.5, -0.6, 0.0, 0.4, 1.4,
        ];
        let mut cpu_grm = vec![0.0_f64; n * n];
        for r in 0..m {
            let mut row = vec![0.0_f64; n];
            for s in 0..n {
                let byte = packed[r * bps + (s / 4)];
                let code = ((byte >> ((s % 4) * 2)) & 0b11) as usize;
                row[s] = lut4[r * 4 + code] as f64;
            }
            for i in 0..n {
                for j in 0..n {
                    cpu_grm[i * n + j] += row[i] * row[j];
                }
            }
        }
        let mut gpu_grm = vec![0.0_f64; n * n];
        ctx.grm_syrk_chunk_f32_to_f64(&packed, bps, &lut4, m, n, &mut gpu_grm)
            .expect("GPU GRM SYRK chunk should succeed");
        for i in 0..n * n {
            assert!(
                (gpu_grm[i] - cpu_grm[i]).abs() < 1e-5,
                "mismatch at {i}: gpu={} cpu={}",
                gpu_grm[i],
                cpu_grm[i]
            );
        }

        // Verify stateful accumulator (multi-chunk + flush_every=2) in fp32 and fp16.
        for &(use_fp16, tol) in &[(false, 1e-5_f64), (true, 2e-2_f64)] {
            let mut acc_grm = vec![0.0_f64; n * n];
            let mut acc = ctx
                .create_grm_accum(n, 2, bps, use_fp16, 2)
                .expect("create_grm_accum");
            acc.push_chunk(&packed[..2 * bps], &lut4[..8], 2, &mut acc_grm)
                .expect("push chunk 0");
            acc.push_chunk(&packed[2 * bps..], &lut4[8..], 1, &mut acc_grm)
                .expect("push chunk 1");
            acc.finish(&mut acc_grm).expect("finish accum");
            for i in 0..n {
                for j in 0..=i {
                    assert!(
                        (acc_grm[i * n + j] - cpu_grm[i * n + j]).abs() < tol,
                        "accum fp16={use_fp16} mismatch at ({i},{j}): gpu={} cpu={}",
                        acc_grm[i * n + j],
                        cpu_grm[i * n + j]
                    );
                }
            }
        }

        // Verify tiled lower-triangle mode (N=520 >= 512 -> 4x4 grid, 10 tiles).
        let n_big = 520usize;
        let m_big = 4usize;
        let bps_big = (n_big + 3) / 4;
        let mut packed_big = vec![0u8; m_big * bps_big];
        for (idx, b) in packed_big.iter_mut().enumerate() {
            *b = ((idx * 37 + 13) & 0xFF) as u8;
        }
        let lut_big: Vec<f32> = vec![
            -0.7, 0.0, 0.3, 1.3, 1.2, 0.0, 0.2, -0.8, -0.5, 0.0, 0.5, 1.5, 0.9, 0.0, -0.1, -1.1,
        ];
        let mut cpu_big = vec![0.0_f64; n_big * n_big];
        for r in 0..m_big {
            let mut row = vec![0.0_f64; n_big];
            for s in 0..n_big {
                let byte = packed_big[r * bps_big + (s / 4)];
                let code = ((byte >> ((s % 4) * 2)) & 0b11) as usize;
                row[s] = lut_big[r * 4 + code] as f64;
            }
            for i in 0..n_big {
                for j in 0..=i {
                    cpu_big[i * n_big + j] += row[i] * row[j];
                }
            }
        }
        let mut gpu_big = vec![0.0_f64; n_big * n_big];
        let mut acc_big = ctx
            .create_grm_accum(n_big, 2, bps_big, false, 2)
            .expect("create_grm_accum tiled");
        acc_big
            .push_chunk(&packed_big[..2 * bps_big], &lut_big[..8], 2, &mut gpu_big)
            .expect("push tiled chunk 0");
        acc_big
            .push_chunk(&packed_big[2 * bps_big..], &lut_big[8..], 2, &mut gpu_big)
            .expect("push tiled chunk 1");
        acc_big.finish(&mut gpu_big).expect("finish tiled accum");
        for i in 0..n_big {
            for j in 0..=i {
                assert!(
                    (gpu_big[i * n_big + j] - cpu_big[i * n_big + j]).abs() < 1e-4,
                    "tiled mismatch at ({i},{j}): gpu={} cpu={}",
                    gpu_big[i * n_big + j],
                    cpu_big[i * n_big + j]
                );
            }
        }
    }

    #[test]
    fn grm_gpu_chunk_planner_shrinks_instead_of_premature_cpu_fallback() {
        const MIB: u64 = 1024 * 1024;
        // Ascend FP16 GRM: 2,048 samples, 224 MiB free + 384 MiB retained staging -> 80% = 486.4 MiB.
        // Full 16,384-row block exceeds 486.4 MiB, but shrinking to a smaller chunk fits cleanly.
        let budget = (608u64 * MIB).saturating_mul(4) / 5;
        let retained_staging = 384u64 * MIB;
        let shrunk = super::plan_grm_gpu_chunk_rows_from_budget(
            "ascend",
            budget,
            retained_staging,
            2048,
            512,
            true,
            256,
            32_768,
            100_000,
        );
        let rows = shrunk.expect("should shrink chunk rather than prematurely falling back to CPU");
        assert!(
            rows >= 256 && rows < 16_384,
            "unexpected shrunk rows={rows}"
        );
        assert_eq!(rows % 32, 0);
        let peak =
            super::grm_gpu_peak_bytes_for_rows("ascend", retained_staging, 2048, 512, true, rows);
        assert!(peak <= budget, "peak {peak} exceeded budget {budget}");

        // Truly insufficient budget (only 64 MiB free + 384 MiB staging -> 80% = 358.4 MiB < 384 MiB)
        let tiny_budget = (448u64 * MIB).saturating_mul(4) / 5;
        let none_fit = super::plan_grm_gpu_chunk_rows_from_budget(
            "ascend",
            tiny_budget,
            retained_staging,
            2048,
            512,
            true,
            256,
            32_768,
            100_000,
        );
        assert_eq!(none_fit, None);
    }

    #[test]
    fn grm_planner_and_bridge_guard_share_exact_80pct_device_budget() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        // Exact bridge formula (shared by cuda_bridge.cu and ascend_bridge.cpp):
        // reserve_20pct = total_mem / 5; headroom = free_mem.saturating_sub(reserve_20pct);
        // usable_budget = retained_staging + headroom (fail-closed: 0 when total_mem == 0).
        let bridge_budget = |free_mem: u64, total_mem: u64, retained: u64| -> u64 {
            if total_mem == 0 {
                return 0;
            }
            let reserve_20pct = total_mem / 5;
            let headroom = free_mem.saturating_sub(reserve_20pct);
            retained.saturating_add(headroom).min(total_mem)
        };
        let bridge_allows_delta = |free_mem: u64, total_mem: u64, delta: u64| -> bool {
            if delta == 0 {
                return true;
            }
            if total_mem == 0 {
                return false;
            }
            let reserve_20pct = total_mem / 5;
            free_mem > reserve_20pct && delta <= (free_mem - reserve_20pct)
        };

        // Case 1: 64 GiB card with 224 MiB free + 384 MiB retained staging ->
        // bridge allows 0 bytes; Rust planner must also return None (no mismatch).
        let b64 = bridge_budget(224 * MIB, 64 * GIB, 384 * MIB);
        assert_eq!(b64, 384 * MIB);
        assert!(!bridge_allows_delta(224 * MIB, 64 * GIB, 1));
        assert_eq!(
            super::plan_grm_gpu_chunk_rows_from_budget(
                "ascend",
                b64,
                384 * MIB,
                2048,
                512,
                true,
                256,
                32_768,
                100_000,
            ),
            None
        );

        // Case 2: 2 GiB card with 560 MiB free + 384 MiB retained staging ->
        // reserve_20pct = 409.6 MiB, headroom = 150.4 MiB -> Rust shrinks chunk,
        // and the bridge's actual grm_accum_create allocation MUST pass the guard.
        let free2 = 560 * MIB;
        let total2 = 2 * GIB;
        let b2 = bridge_budget(free2, total2, 384 * MIB);
        let rows = super::plan_grm_gpu_chunk_rows_from_budget(
            "ascend",
            b2,
            384 * MIB,
            2048,
            512,
            true,
            256,
            32_768,
            100_000,
        )
        .expect("should shrink chunk to fit 150.4 MiB headroom");
        let n_aligned = 2048u64;
        let grm_out = n_aligned * n_aligned * 4;
        let f32_panel = (rows as u64 * n_aligned * 4).min(128 * MIB);
        let f16_panel = (rows as u64 * n_aligned * 2).min(64 * MIB);
        let actual_bridge_alloc = grm_out + f32_panel + f16_panel;
        assert!(
            bridge_allows_delta(free2, total2, actual_bridge_alloc),
            "planned rows={rows} produced bridge alloc {actual_bridge_alloc} rejected by guard"
        );

        // Case 3: Query failure (total_mem == 0) is strictly fail-closed on both sides.
        assert_eq!(bridge_budget(0, 0, 384 * MIB), 0);
        assert!(!bridge_allows_delta(0, 0, 64));
        assert_eq!(
            super::plan_grm_gpu_chunk_rows_from_budget(
                "ascend",
                0,
                384 * MIB,
                2048,
                512,
                true,
                256,
                32_768,
                100_000,
            ),
            None
        );
    }
}
