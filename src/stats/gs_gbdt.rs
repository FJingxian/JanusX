//! Native 2-bit PLINK BED + multi-backend GPU/NPU (Metal / CUDA / Huawei Ascend NPU)
//! 4-bin histogram Gradient Boosted Decision Trees (GBDT) for Genomic Selection.
//!
//! Design highlights:
//! - Zero dense float genotype matrix: PLINK 2-bit codes (`00`, `01`, `10`, `11`) form a
//!   native 4-bin histogram (`dosage 0, 1, 2` + `missing`).
//! - Stage 1 (Full-Genome GPU/NPU Screening): Streaming 2-bit pass via `Bed2BitGpuContext`
//!   (Metal / CUDA / Huawei Ascend NPU, controlled by `JX_BED2BIT_GPU` / `JX_DEVICE`)
//!   selects top-`screen_k` SNPs packed strictly in 2-bit format (`~2 bits/sample`).
//! - Stage 2 (Depth-Wise 4-Bin Histogram Split Finding):
//!   - GPU/NPU path: Uses `Bed2BitGpuContext::gemm_fwd_resident_slice_f32` / `gemm_fwd_f32`
//!     with 3 indicator LUTs (`code=0`, `code=2`, `code=3`) against `V(n_tr, 2*U)`
//!     (`[g_i * 1[i in u], 1[i in u]]`), deriving `code=1` (missing) by subtraction.
//!     Works identically across Apple Metal, NVIDIA CUDA, and Huawei Ascend NPU.
//!   - CPU path: Rayon-parallel 2-bit histogram accumulation directly on the packed buffer.
//! - Zero-copy inner CV tuning with per-fold early stopping and strict memory-budget checks
//!   (`JX_GS_GBDT_MEM_MB`, `JX_GS_GBDT_CV_MEM_MB`).
//! - Diagnostics: `JX_GS_GBDT_REQUIRE_GPU=1` (forbids silent CPU fallback on GPU-eligible
//!   workloads) and `JX_GS_GBDT_DEBUG=1`.

use numpy::ndarray::Array1;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::BoundObject;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

use crate::bed2bit_gpu::{
    build_standardized_luts_f32, Bed2BitGpuContext, Bed2BitGpuMode, Bed2BitPackedMatrix,
    Bit2SubsetCountPlan,
};
use crate::bedmath::is_identity_indices;
use crate::farmcpu::FarmcpuPackedSource;
use crate::gfcore::read_fam;
use crate::stats_common::{get_cached_pool, parse_index_vec_i64};

const GBDT_GPU_SLAB_ROWS: usize = 65_536usize;
const DEFAULT_GBDT_SCREEN_K: usize = 16_384usize;
const DEFAULT_GBDT_MAX_SCREEN_CAP: usize = 65_536usize;
const DEFAULT_GBDT_AUTO_MEM_BYTES: usize = 256 * 1024 * 1024;
const GPU_HIST_MIN_WORK_ELEMENTS: u64 = 2_000_000;

#[derive(Default, Clone, Debug)]
struct GbdtDiag {
    scans: usize,
    scan_gpu_slabs: usize,
    scan_cpu_slabs: usize,
    hist_gpu_calls: usize,
    hist_cpu_calls: usize,
    hist_gpu_fallbacks: usize,
    gpu_resident_used: bool,
    gpu_backend: Option<String>,
    last_gpu_err: Option<String>,
}

#[inline]
fn env_truthy_gbdt(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "y" | "on"
        ),
        Err(_) => false,
    }
}

#[inline]
fn parse_env_mb_bytes_gbdt(name: &str) -> Option<usize> {
    let raw = std::env::var(name).ok()?;
    let mb: f64 = raw.trim().parse().ok()?;
    if mb.is_finite() && mb > 0.0 {
        Some(((mb * 1024.0 * 1024.0).round() as usize).max(1))
    } else {
        None
    }
}

#[inline]
fn resolve_gbdt_mem_budget_bytes(override_bytes: Option<usize>) -> Result<usize, String> {
    if let Some(b) = override_bytes {
        if b == 0 {
            return Err(
                "Insufficient memory budget for GBDT: mem_budget_bytes=0 (increase JX_GS_GBDT_MEM_MB)"
                    .to_string(),
            );
        }
        return Ok(b);
    }
    Ok(parse_env_mb_bytes_gbdt("JX_GS_GBDT_MEM_MB").unwrap_or(DEFAULT_GBDT_AUTO_MEM_BYTES))
}

#[inline]
fn resolve_gbdt_cv_mem_budget_bytes(mem_budget_bytes: usize) -> usize {
    if let Some(b) = parse_env_mb_bytes_gbdt("JX_GS_GBDT_CV_MEM_MB") {
        return b;
    }
    (mem_budget_bytes / 2).max(1)
}

/// Computes the deterministic, phenotype-independent per-RHS-column candidate cap and
/// total union row budget `(k_per_col, max_union_rows)` strictly BEFORE reading phenotypes.
#[inline]
fn resolve_gbdt_per_col_screen_cap(
    requested_k: usize,
    n_tr: usize,
    m: usize,
    k_rhs: usize,
    budget_bytes: usize,
) -> Result<(usize, usize), String> {
    if m == 0 {
        return Ok((0, 0));
    }
    let k_rhs_eff = k_rhs.max(1);
    let bps_tr = (n_tr + 3) / 4;
    // Per screened SNP: packed_tr (bps_tr) + metadata (32B) + 3 indicator LUT scratch (~16B)
    let row_bytes = bps_tr.saturating_add(48).max(1);
    let max_union_rows = (budget_bytes / row_bytes).min(m);
    let min_req = m.min(64);
    if max_union_rows < min_req || (max_union_rows < m && max_union_rows < k_rhs_eff) {
        return Err(format!(
            "Insufficient memory budget for GBDT 2-bit candidate matrix: n_train={}, k_rhs={}, row_bytes={}, budget_bytes={}, max_rows={} < min_required={} (increase JX_GS_GBDT_MEM_MB)",
            n_tr, k_rhs_eff, row_bytes, budget_bytes, max_union_rows, min_req.max(k_rhs_eff.min(m))
        ));
    }
    let per_col_mem_cap = if max_union_rows >= m {
        m
    } else {
        max_union_rows / k_rhs_eff
    };
    let target = if requested_k > 0 {
        requested_k
    } else {
        DEFAULT_GBDT_SCREEN_K
    };
    let k_per_col = target
        .min(per_col_mem_cap)
        .min(DEFAULT_GBDT_MAX_SCREEN_CAP)
        .min(m);
    Ok((k_per_col, max_union_rows))
}

#[inline]
fn resolve_gbdt_screen_cap(
    requested_k: usize,
    n_tr: usize,
    m: usize,
    budget_bytes: usize,
) -> Result<usize, String> {
    resolve_gbdt_per_col_screen_cap(requested_k, n_tr, m, 1, budget_bytes).map(|(k, _)| k)
}

#[inline]
fn check_gbdt_gpu_requirement_flag(diag: &GbdtDiag, require_gpu: bool) -> Result<(), String> {
    if require_gpu
        && (diag.gpu_backend.is_none()
            || diag.scan_cpu_slabs > 0
            || diag.hist_gpu_fallbacks > 0)
    {
        return Err(format!(
            "JX_GS_GBDT_REQUIRE_GPU=1 violated in GBDT: backend={:?}, scans={}, scan_gpu_slabs={}, scan_cpu_slabs={}, hist_gpu_calls={}, hist_cpu_calls={}, hist_gpu_fallbacks={}, last_gpu_err={:?}",
            diag.gpu_backend,
            diag.scans,
            diag.scan_gpu_slabs,
            diag.scan_cpu_slabs,
            diag.hist_gpu_calls,
            diag.hist_cpu_calls,
            diag.hist_gpu_fallbacks,
            diag.last_gpu_err
        ));
    }
    Ok(())
}

#[inline]
fn check_gbdt_gpu_requirement(diag: &GbdtDiag) -> Result<(), String> {
    check_gbdt_gpu_requirement_flag(diag, env_truthy_gbdt("JX_GS_GBDT_REQUIRE_GPU"))
}

#[inline]
fn run_with_pool<T: Send, F: FnOnce() -> T + Send>(
    pool: &Option<Arc<rayon::ThreadPool>>,
    f: F,
) -> T {
    if let Some(tp) = pool {
        tp.install(f)
    } else {
        f()
    }
}

#[inline]
fn normalize_plink_prefix_gbdt(prefix: &str) -> String {
    let trimmed = prefix.trim();
    if crate::pgen::path_uses_pgen(trimmed) {
        return crate::pgen::normalize_pgen_prefix(trimmed);
    }
    for ext in [".bed", ".bim", ".fam"] {
        if let Some(stem) = trimmed.strip_suffix(ext) {
            return stem.to_string();
        }
    }
    trimmed.to_string()
}

#[inline]
fn gbdt_slab_rows(m: usize, bytes_per_snp: usize) -> usize {
    if m == 0 {
        return 1;
    }
    let max_by_bytes = (128usize * 1024 * 1024) / bytes_per_snp.max(1);
    GBDT_GPU_SLAB_ROWS
        .min(max_by_bytes.max(256))
        .min(m)
        .max(1)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn safe_pearson_f64(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let n = y_true.len().min(y_pred.len());
    if n < 2 {
        return f64::NAN;
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut cnt = 0usize;
    for i in 0..n {
        if y_true[i].is_finite() && y_pred[i].is_finite() {
            sx += y_true[i];
            sy += y_pred[i];
            cnt += 1;
        }
    }
    if cnt < 2 {
        return f64::NAN;
    }
    let inv = 1.0 / (cnt as f64);
    let mx = sx * inv;
    let my = sy * inv;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for i in 0..n {
        if y_true[i].is_finite() && y_pred[i].is_finite() {
            let dx = y_true[i] - mx;
            let dy = y_pred[i] - my;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
    }
    if sxx <= 1e-24 || syy <= 1e-24 {
        return 0.0;
    }
    (sxy / (sxx * syy).sqrt()).clamp(-1.0, 1.0)
}

#[inline]
fn safe_r2_rmse_f64(y_true: &[f64], y_pred: &[f64]) -> (f64, f64) {
    let n = y_true.len().min(y_pred.len());
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mut sy = 0.0;
    let mut cnt = 0usize;
    for i in 0..n {
        if y_true[i].is_finite() && y_pred[i].is_finite() {
            sy += y_true[i];
            cnt += 1;
        }
    }
    if cnt == 0 {
        return (f64::NAN, f64::NAN);
    }
    let my = sy / (cnt as f64);
    let mut sse = 0.0;
    let mut sst = 0.0;
    for i in 0..n {
        if y_true[i].is_finite() && y_pred[i].is_finite() {
            let e = y_true[i] - y_pred[i];
            sse += e * e;
            let d = y_true[i] - my;
            sst += d * d;
        }
    }
    let rmse = (sse / (cnt as f64)).sqrt();
    let r2 = if sst > 1e-24 { 1.0 - sse / sst } else { 0.0 };
    (r2, rmse)
}

fn make_kfold_splits_gbdt(n: usize, n_splits: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let k = n_splits.clamp(2, n.max(2));
    let mut order: Vec<usize> = (0..n).collect();
    let mut state = seed.wrapping_add(0x517C_C1B7_2722_0A95);
    for i in (1..n).rev() {
        let j = (splitmix64(&mut state) as usize) % (i + 1);
        order.swap(i, j);
    }
    let base = n / k;
    let rem = n % k;
    let mut folds = Vec::with_capacity(k);
    let mut start = 0usize;
    for f in 0..k {
        let sz = base + usize::from(f < rem);
        let end = start + sz;
        let va: Vec<usize> = order[start..end].to_vec();
        let mut tr = Vec::with_capacity(n - sz);
        tr.extend_from_slice(&order[..start]);
        tr.extend_from_slice(&order[end..]);
        tr.sort_unstable();
        folds.push((tr, va));
        start = end;
    }
    folds
}

#[inline]
fn row_mean_inv_sd_from_counts(c0: u64, c2: u64, c3: u64, n_total: usize, flip: bool) -> (f32, f32) {
    let n_obs = c0 + c2 + c3;
    if n_obs < 2 || n_total == 0 {
        return (0.0, 0.0);
    }
    let (v0, v2, v3) = if flip {
        (0.0_f64, 1.0_f64, 2.0_f64)
    } else {
        (2.0_f64, 1.0_f64, 0.0_f64)
    };
    let sum = (c0 as f64) * v0 + (c2 as f64) * v2 + (c3 as f64) * v3;
    let mean = sum / (n_obs as f64);
    let d0 = v0 - mean;
    let d2 = v2 - mean;
    let d3 = v3 - mean;
    let ss = (c0 as f64) * d0 * d0 + (c2 as f64) * d2 * d2 + (c3 as f64) * d3 * d3;
    let var = ss / (n_total as f64);
    if !var.is_finite() || var <= 1e-12 {
        return (mean as f32, 0.0);
    }
    (mean as f32, (1.0 / var.sqrt()) as f32)
}

#[inline]
fn count_c023_fallback(row: &[u8], sample_idx: &[usize]) -> (u64, u64, u64) {
    let mut c0 = 0u64;
    let mut c2 = 0u64;
    let mut c3 = 0u64;
    for &s in sample_idx {
        let code = (row[s >> 2] >> ((s & 3) << 1)) & 0b11;
        match code {
            0 => c0 += 1,
            2 => c2 += 1,
            3 => c3 += 1,
            _ => {}
        }
    }
    (c0, c2, c3)
}

/// Stage-1 full-genome GPU/NPU (or CPU fallback) multi-RHS 2-bit screening pass:
/// computes `G_{j, c} = Z_j^T R_{:, c}` for all markers in `row_indices` and `k_rhs` columns
/// in a single streaming pass (`rhs_mat` is row-major `(n, k_rhs)`). Returns `k_rhs` vectors of length `m`.
#[allow(clippy::too_many_arguments)]
fn scan_ztr_multi_rhs_and_stats_gbdt(
    source: &FarmcpuPackedSource,
    n_samples_full: usize,
    row_indices: &[usize],
    row_flip: &[bool],
    sample_idx: &[usize],
    rhs_mat: &[f32],
    k_rhs: usize,
    row_mean: &mut Vec<f32>,
    row_inv_sd: &mut Vec<f32>,
    compute_stats: bool,
    gpu_ctx: Option<&Arc<Bed2BitGpuContext>>,
    diag: &mut GbdtDiag,
) -> Result<Vec<Vec<f32>>, String> {
    let m = row_indices.len();
    let n = sample_idx.len();
    let bps = source.bytes_per_snp();
    if compute_stats {
        row_mean.resize(m, 0.0_f32);
        row_inv_sd.resize(m, 0.0_f32);
    }
    let mut out_cols: Vec<Vec<f32>> = (0..k_rhs).map(|_| vec![0.0_f32; m]).collect();
    if m == 0 || n == 0 || k_rhs == 0 {
        return Ok(out_cols);
    }
    if rhs_mat.len() < n.saturating_mul(k_rhs) {
        return Err(format!(
            "scan_ztr_multi_rhs_and_stats_gbdt: rhs_mat too small ({} < {}*{})",
            rhs_mat.len(),
            n,
            k_rhs
        ));
    }
    diag.scans += 1;

    let sample_identity = is_identity_indices(sample_idx, n_samples_full);
    let count_plan = if compute_stats {
        Bit2SubsetCountPlan::new(bps, sample_idx)
    } else {
        None
    };
    let slab_rows = gbdt_slab_rows(m, bps);
    let mut slab_buf = vec![0u8; slab_rows.saturating_mul(bps)];
    let mut slab_luts: Vec<f32> = Vec::with_capacity(slab_rows.saturating_mul(4));
    let mut slab_out: Vec<f32> = vec![0.0_f32; slab_rows.saturating_mul(k_rhs)];

    let gpu_rhs = if let Some(gpu) = gpu_ctx {
        diag.gpu_backend = Some(gpu.backend_tag().to_string());
        match gpu.prepare_rhs_with_sample_idx_f32(
            rhs_mat,
            n_samples_full,
            k_rhs,
            sample_identity,
            sample_idx,
        ) {
            Ok(dev) => Some(dev),
            Err(e) => {
                diag.last_gpu_err = Some(e);
                None
            }
        }
    } else {
        None
    };

    let mut start = 0usize;
    while start < m {
        let end = (start + slab_rows).min(m);
        let len = end - start;
        let need_bytes = len * bps;
        source.read_rows_packed_into(None, &row_indices[start..end], &mut slab_buf[..need_bytes])?;

        if compute_stats {
            let flips = &row_flip[start..end];
            let means_dst = &mut row_mean[start..end];
            let invsds_dst = &mut row_inv_sd[start..end];
            let packed_slice = &slab_buf[..need_bytes];
            means_dst
                .par_iter_mut()
                .zip(invsds_dst.par_iter_mut())
                .enumerate()
                .for_each(|(r, (m_out, isd_out))| {
                    let row_bytes = &packed_slice[r * bps..(r + 1) * bps];
                    let (c0, c2, c3) = if let Some(ref plan) = count_plan {
                        plan.count_c023(row_bytes)
                    } else {
                        count_c023_fallback(row_bytes, sample_idx)
                    };
                    let (mu, isd) = row_mean_inv_sd_from_counts(c0, c2, c3, n, flips[r]);
                    *m_out = mu;
                    *isd_out = isd;
                });
        }

        build_standardized_luts_f32(
            &row_flip[start..end],
            &row_mean[start..end],
            &row_inv_sd[start..end],
            &mut slab_luts,
        );

        let mut used_gpu = false;
        if let (Some(gpu), Some(ref rhs_dev)) = (gpu_ctx, &gpu_rhs) {
            match gpu.gemm_fwd_f32(
                &slab_buf[..need_bytes],
                bps,
                None,
                &slab_luts[..len * 4],
                len,
                n_samples_full,
                rhs_dev,
                &mut slab_out[..len * k_rhs],
            ) {
                Ok(()) => {
                    used_gpu = true;
                    diag.scan_gpu_slabs += 1;
                }
                Err(e) => {
                    diag.last_gpu_err = Some(e);
                }
            }
        }

        if used_gpu {
            for r in 0..len {
                let row_off = r * k_rhs;
                for c in 0..k_rhs {
                    out_cols[c][start + r] = slab_out[row_off + c];
                }
            }
        } else {
            diag.scan_cpu_slabs += 1;
            let packed_slice = &slab_buf[..need_bytes];
            let luts_slice = &slab_luts[..len * 4];
            slab_out[..len * k_rhs]
                .par_chunks_mut(k_rhs)
                .enumerate()
                .for_each(|(r, g_row)| {
                    let lut = &luts_slice[r * 4..r * 4 + 4];
                    if lut[0] == 0.0 && lut[2] == 0.0 && lut[3] == 0.0 {
                        g_row.fill(0.0);
                        return;
                    }
                    let row_bytes = &packed_slice[r * bps..(r + 1) * bps];
                    let mut acc = vec![0.0_f64; k_rhs];
                    for (pos, &s) in sample_idx.iter().enumerate() {
                        let code = ((row_bytes[s >> 2] >> ((s & 3) << 1)) & 0b11) as usize;
                        let v = lut[code] as f64;
                        if v != 0.0 {
                            let rhs_row = &rhs_mat[pos * k_rhs..(pos + 1) * k_rhs];
                            for c in 0..k_rhs {
                                acc[c] += v * (rhs_row[c] as f64);
                            }
                        }
                    }
                    for c in 0..k_rhs {
                        g_row[c] = acc[c] as f32;
                    }
                });
            for r in 0..len {
                let row_off = r * k_rhs;
                for c in 0..k_rhs {
                    out_cols[c][start + r] = slab_out[row_off + c];
                }
            }
        }

        start = end;
    }

    Ok(out_cols)
}

/// Compact 2-bit packed candidate genotype matrix restricted to `n_tr` training samples.
/// Memory footprint: `k * ((n_tr + 3) / 4)` bytes (~2 bits per sample per candidate SNP).
struct PackedCandidates2Bit {
    k: usize,
    n_tr: usize,
    bps_tr: usize,
    /// Compact 2-bit rows: `k * bps_tr` bytes (sample index is `0..n_tr`).
    packed_tr: Vec<u8>,
    /// Original BED row indices (`row_idx[sel_local[r]]`).
    src_rows: Vec<usize>,
    /// Per-candidate allele flip flag.
    flips: Vec<bool>,
}

impl PackedCandidates2Bit {
    fn from_source(
        source: &FarmcpuPackedSource,
        row_idx: &[usize],
        row_flip: &[bool],
        sel_local: &[usize],
        tr: &[usize],
    ) -> Result<Self, String> {
        let k = sel_local.len();
        let n_tr = tr.len();
        let bps_full = source.bytes_per_snp();
        let bps_tr = (n_tr + 3) / 4;
        let src_rows: Vec<usize> = sel_local.iter().map(|&j| row_idx[j]).collect();
        let flips: Vec<bool> = sel_local.iter().map(|&j| row_flip[j]).collect();

        let mut packed_tr = vec![0u8; k.saturating_mul(bps_tr)];
        if k == 0 || n_tr == 0 {
            return Ok(Self {
                k,
                n_tr,
                bps_tr,
                packed_tr,
                src_rows,
                flips,
            });
        }

        let tr_identity = is_identity_indices(tr, n_tr) && bps_tr == bps_full;
        // Stream in slabs so we never hold a second full-width copy in RAM.
        let slab_rows = 4096usize.min(k).max(1);
        let mut raw_slab = vec![0u8; slab_rows * bps_full];
        let mut start = 0usize;
        while start < k {
            let end = (start + slab_rows).min(k);
            let len = end - start;
            let raw_slice = &mut raw_slab[..len * bps_full];
            source.read_rows_packed_into(None, &src_rows[start..end], raw_slice)?;

            if tr_identity {
                packed_tr[start * bps_tr..end * bps_tr].copy_from_slice(raw_slice);
            } else {
                let dst_slice = &mut packed_tr[start * bps_tr..end * bps_tr];
                dst_slice
                    .par_chunks_mut(bps_tr)
                    .enumerate()
                    .for_each(|(r, dst_row)| {
                        let src_row = &raw_slice[r * bps_full..(r + 1) * bps_full];
                        for (pos, &s) in tr.iter().enumerate() {
                            let code = (src_row[s >> 2] >> ((s & 3) << 1)) & 0b11;
                            dst_row[pos >> 2] |= code << ((pos & 3) << 1);
                        }
                    });
            }
            start = end;
        }

        Ok(Self {
            k,
            n_tr,
            bps_tr,
            packed_tr,
            src_rows,
            flips,
        })
    }

    #[inline]
    fn get_code(&self, feat: usize, sample_pos: usize) -> u8 {
        let row = &self.packed_tr[feat * self.bps_tr..(feat + 1) * self.bps_tr];
        (row[sample_pos >> 2] >> ((sample_pos & 3) << 1)) & 0b11
    }

    /// Builds a compact `PackedCandidates2Bit` containing only `row_indices` (in order).
    /// Preserves relative feature ordering when `row_indices` is sorted ascending.
    fn slice_rows(&self, row_indices: &[usize]) -> Self {
        let k = row_indices.len();
        let bps_tr = self.bps_tr;
        let mut packed_tr = Vec::with_capacity(k.saturating_mul(bps_tr));
        let mut src_rows = Vec::with_capacity(k);
        let mut flips = Vec::with_capacity(k);
        for &r in row_indices {
            packed_tr.extend_from_slice(&self.packed_tr[r * bps_tr..(r + 1) * bps_tr]);
            src_rows.push(self.src_rows[r]);
            flips.push(self.flips[r]);
        }
        Self {
            k,
            n_tr: self.n_tr,
            bps_tr,
            packed_tr,
            src_rows,
            flips,
        }
    }
}

/// Optional GPU-resident 2-bit matrix + prebuilt indicator LUTs for zero-copy Stage-2 histograms.
struct GpuHistAccelerator {
    ctx: Arc<Bed2BitGpuContext>,
    resident: Option<Bed2BitPackedMatrix>,
    lut_c0: Vec<f32>,
    lut_c2: Vec<f32>,
    lut_c3: Vec<f32>,
}

impl GpuHistAccelerator {
    fn new(
        ctx: Arc<Bed2BitGpuContext>,
        cands: &PackedCandidates2Bit,
        diag: &mut GbdtDiag,
    ) -> Self {
        let k = cands.k;
        let mut lut_c0 = vec![0.0_f32; k * 4];
        let mut lut_c2 = vec![0.0_f32; k * 4];
        let mut lut_c3 = vec![0.0_f32; k * 4];
        for r in 0..k {
            lut_c0[r * 4] = 1.0_f32;
            lut_c2[r * 4 + 2] = 1.0_f32;
            lut_c3[r * 4 + 3] = 1.0_f32;
        }
        let resident = if k > 0
            && cands.n_tr > 0
            && ctx.can_hold_resident(cands.packed_tr.len(), k)
        {
            match ctx.create_packed_matrix(
                &cands.packed_tr,
                cands.bps_tr,
                None,
                &lut_c0,
                k,
                cands.n_tr,
            ) {
                Ok(mat) => {
                    diag.gpu_resident_used = true;
                    Some(mat)
                }
                Err(e) => {
                    diag.last_gpu_err = Some(e);
                    None
                }
            }
        } else {
            None
        };
        Self {
            ctx,
            resident,
            lut_c0,
            lut_c2,
            lut_c3,
        }
    }

    /// Computes exact 4-bin `(G, C)` histograms for all `k` candidate SNPs and `num_nodes`
    /// active nodes in 3 GPU/NPU GEMM calls (Metal / CUDA / Huawei Ascend NPU).
    /// Returns `(out_c0, out_c2, out_c3)`, each row-major `[k, 2 * num_nodes]`.
    fn compute_level_histograms_gpu(
        &mut self,
        cands: &PackedCandidates2Bit,
        v_rhs: &[f32],
        num_nodes: usize,
        out_c0: &mut Vec<f32>,
        out_c2: &mut Vec<f32>,
        out_c3: &mut Vec<f32>,
    ) -> Result<(), String> {
        let k = cands.k;
        let n_tr = cands.n_tr;
        let cols = num_nodes * 2;
        let out_len = k * cols;
        out_c0.resize(out_len, 0.0_f32);
        out_c2.resize(out_len, 0.0_f32);
        out_c3.resize(out_len, 0.0_f32);

        let rhs_dev = self.ctx.prepare_rhs_f32(v_rhs, n_tr, cols, false)?;
        if let Some(ref mut mat) = self.resident {
            mat.write_luts(0, k, &self.lut_c0)?;
            self.ctx
                .gemm_fwd_resident_slice_f32(mat, 0, k, &rhs_dev, out_c0)?;
            mat.write_luts(0, k, &self.lut_c2)?;
            self.ctx
                .gemm_fwd_resident_slice_f32(mat, 0, k, &rhs_dev, out_c2)?;
            mat.write_luts(0, k, &self.lut_c3)?;
            self.ctx
                .gemm_fwd_resident_slice_f32(mat, 0, k, &rhs_dev, out_c3)?;
        } else {
            self.ctx.gemm_fwd_f32(
                &cands.packed_tr,
                cands.bps_tr,
                None,
                &self.lut_c0,
                k,
                n_tr,
                &rhs_dev,
                out_c0,
            )?;
            self.ctx.gemm_fwd_f32(
                &cands.packed_tr,
                cands.bps_tr,
                None,
                &self.lut_c2,
                k,
                n_tr,
                &rhs_dev,
                out_c2,
            )?;
            self.ctx.gemm_fwd_f32(
                &cands.packed_tr,
                cands.bps_tr,
                None,
                &self.lut_c3,
                k,
                n_tr,
                &rhs_dev,
                out_c3,
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct TreeNode {
    is_leaf: bool,
    /// Candidate index in `PackedCandidates2Bit` (`0..k`) during training;
    /// mapped to `src_row` (`0..m_full`) for test prediction.
    feat_idx: usize,
    /// 4-bit routing mask over PLINK 2-bit codes `{0,1,2,3}`:
    /// bit `c` == 1 routes code `c` to `left`, else to `right`.
    left_mask: u8,
    left: usize,
    right: usize,
    /// Scaled leaf value (`learning_rate * (-G / (C + reg_lambda))`).
    leaf_val: f64,
    gain: f64,
}

#[derive(Clone, Debug)]
struct GbtTree {
    nodes: Vec<TreeNode>,
}

impl GbtTree {
    #[inline]
    fn predict_cand_sample(&self, cands: &PackedCandidates2Bit, sample_pos: usize) -> f64 {
        let mut idx = 0usize;
        loop {
            let node = &self.nodes[idx];
            if node.is_leaf {
                return node.leaf_val;
            }
            let code = cands.get_code(node.feat_idx, sample_pos);
            idx = if ((node.left_mask >> code) & 1) != 0 {
                node.left
            } else {
                node.right
            };
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BestSplit {
    gain: f64,
    feat_idx: usize,
    left_mask: u8,
    left_g: f64,
    left_c: f64,
    right_g: f64,
    right_c: f64,
}

impl Default for BestSplit {
    fn default() -> Self {
        Self {
            gain: f64::NEG_INFINITY,
            feat_idx: usize::MAX,
            left_mask: 0,
            left_g: 0.0,
            left_c: 0.0,
            right_g: 0.0,
            right_c: 0.0,
        }
    }
}

const SPLIT_TIE_EPS: f64 = 1e-14;
const GPU_SPLIT_VERIFY_REL: f64 = 1e-3;
const GPU_SPLIT_VERIFY_ABS: f64 = 1e-5;

#[inline]
fn is_better_split(cand: &BestSplit, cur: &BestSplit) -> bool {
    if cand.gain > cur.gain + SPLIT_TIE_EPS {
        true
    } else if (cand.gain - cur.gain).abs() <= SPLIT_TIE_EPS {
        (cand.feat_idx, cand.left_mask) < (cur.feat_idx, cur.left_mask)
    } else {
        false
    }
}

#[derive(Clone, Copy, Debug)]
struct GbdtParams {
    n_trees: usize,
    learning_rate: f64,
    max_depth: usize,
    reg_lambda: f64,
    min_child_samples: usize,
    min_split_gain: f64,
    subsample: f64,
    colsample_bytree: f64,
}

/// Evaluates all 4 valid ordered 2-bit splits (`{d0} vs {d1,d2}` and `{d0,d1} vs {d2}`,
/// each with missing `code=1` going Left or Right) from 4-bin `(g, c)` totals.
#[inline]
fn eval_4bin_best_split(
    feat_idx: usize,
    flip: bool,
    g_bins: [f64; 4],
    c_bins: [f64; 4],
    parent_g: f64,
    parent_c: f64,
    reg_lambda: f64,
    min_child_samples: f64,
    min_split_gain: f64,
) -> Option<BestSplit> {
    if parent_c < 2.0 * min_child_samples {
        return None;
    }
    let parent_score = (parent_g * parent_g) / (parent_c + reg_lambda);

    // Map dosages to 2-bit codes:
    // !flip: d0 -> code 3, d1 -> code 2, d2 -> code 0, NA -> code 1
    //  flip: d0 -> code 0, d1 -> code 2, d2 -> code 3, NA -> code 1
    let (c_d0, c_d1, c_d2) = if flip { (0usize, 2usize, 3usize) } else { (3usize, 2usize, 0usize) };
    let c_na = 1usize;

    let gd0 = g_bins[c_d0];
    let cd0 = c_bins[c_d0];
    let gd1 = g_bins[c_d1];
    let cd1 = c_bins[c_d1];
    let gd2 = g_bins[c_d2];
    let cd2 = c_bins[c_d2];
    let gna = g_bins[c_na];
    let cna = c_bins[c_na];

    let mask_s0_base = 1u8 << c_d0;
    let mask_s1_base = (1u8 << c_d0) | (1u8 << c_d1);
    let mask_na = 1u8 << c_na;

    let candidates: [(f64, f64, u8); 4] = [
        // Split 0: {d0} vs {d1, d2}, NA -> Right
        (gd0, cd0, mask_s0_base),
        // Split 0: {d0, NA} vs {d1, d2}, NA -> Left
        (gd0 + gna, cd0 + cna, mask_s0_base | mask_na),
        // Split 1: {d0, d1} vs {d2}, NA -> Right
        (gd0 + gd1, cd0 + cd1, mask_s1_base),
        // Split 1: {d0, d1, NA} vs {d2}, NA -> Left
        (gd0 + gd1 + gna, cd0 + cd1 + cna, mask_s1_base | mask_na),
    ];

    // Check if there is at least two non-empty dosage bins (ignoring NA if cna == 0)
    let _ = (gd2, cd2);
    let mut best: Option<BestSplit> = None;
    for &(gl, cl, mask) in &candidates {
        let cr = parent_c - cl;
        if cl < min_child_samples || cr < min_child_samples {
            continue;
        }
        let gr = parent_g - gl;
        let gain = 0.5
            * ((gl * gl) / (cl + reg_lambda) + (gr * gr) / (cr + reg_lambda) - parent_score)
            - min_split_gain;
        if gain > 1e-12 {
            let better = match best {
                None => true,
                Some(ref b) => {
                    gain > b.gain + SPLIT_TIE_EPS
                        || ((gain - b.gain).abs() <= SPLIT_TIE_EPS && mask < b.left_mask)
                }
            };
            if better {
                best = Some(BestSplit {
                    gain,
                    feat_idx,
                    left_mask: mask,
                    left_g: gl,
                    left_c: cl,
                    right_g: gr,
                    right_c: cr,
                });
            }
        }
    }
    best
}

struct TreeScratch {
    node_of_sample: Vec<i32>,
    v_rhs: Vec<f32>,
    gpu_c0: Vec<f32>,
    gpu_c2: Vec<f32>,
    gpu_c3: Vec<f32>,
}

impl TreeScratch {
    fn new(n_tr: usize) -> Self {
        Self {
            node_of_sample: vec![-1i32; n_tr],
            v_rhs: Vec::new(),
            gpu_c0: Vec::new(),
            gpu_c2: Vec::new(),
            gpu_c3: Vec::new(),
        }
    }
}

/// Builds one depth-wise regression tree on `train_subset` (indices into `0..cands.n_tr`)
/// using gradients `grad[i] = yhat[i] - y[i]` (squared error loss, Hessian = 1).
#[allow(clippy::too_many_arguments)]
fn build_one_tree(
    cands: &PackedCandidates2Bit,
    train_subset: &[usize],
    grad: &[f64],
    feat_subset: &[usize],
    params: GbdtParams,
    gpu_accel: Option<&mut GpuHistAccelerator>,
    scratch: &mut TreeScratch,
    diag: &mut GbdtDiag,
) -> Result<GbtTree, String> {
    let n_sub = train_subset.len();
    let max_nodes = (1usize << (params.max_depth + 1)).saturating_sub(1);
    let mut nodes: Vec<TreeNode> = Vec::with_capacity(max_nodes);

    let mut root_g = 0.0_f64;
    for &i in train_subset {
        root_g += grad[i];
    }
    let root_c = n_sub as f64;
    let leaf_val_fn = |g: f64, c: f64| -> f64 {
        if c <= 0.0 {
            0.0
        } else {
            params.learning_rate * (-g / (c + params.reg_lambda))
        }
    };

    nodes.push(TreeNode {
        is_leaf: true,
        feat_idx: 0,
        left_mask: 0,
        left: 0,
        right: 0,
        leaf_val: leaf_val_fn(root_g, root_c),
        gain: 0.0,
    });

    if n_sub < 2 * params.min_child_samples || feat_subset.is_empty() || params.max_depth == 0 {
        return Ok(GbtTree { nodes });
    }

    // Track node assignment for each sample in `train_subset`.
    // `node_of_sample[i]` holds the node index in `nodes` (or -1 if not in `train_subset`).
    scratch.node_of_sample.fill(-1);
    for &i in train_subset {
        scratch.node_of_sample[i] = 0;
    }

    // Active nodes at current depth: (node_idx_in_tree, sum_g, count)
    let mut active_nodes: Vec<(usize, f64, f64)> = vec![(0usize, root_g, root_c)];
    let mut gpu_opt = gpu_accel;
    let min_child_f64 = params.min_child_samples as f64;
    let require_gpu = env_truthy_gbdt("JX_GS_GBDT_REQUIRE_GPU");
    let force_gpu = Bed2BitGpuMode::from_env() == Bed2BitGpuMode::Force || require_gpu;

    for _depth in 0..params.max_depth {
        let u_cnt = active_nodes.len();
        if u_cnt == 0 {
            break;
        }

        // Map tree node_id -> slot in 0..u_cnt
        let mut node_to_slot: Vec<i32> = vec![-1; nodes.len()];
        for (slot, &(nid, _, _)) in active_nodes.iter().enumerate() {
            node_to_slot[nid] = slot as i32;
        }

        let cols = u_cnt * 2;
        let work = (cands.k as u64)
            .saturating_mul(n_sub as u64)
            .saturating_mul(cols as u64);
        let try_gpu = gpu_opt.is_some() && (force_gpu || work >= GPU_HIST_MIN_WORK_ELEMENTS);

        let mut best_splits: Vec<BestSplit> = vec![BestSplit::default(); u_cnt];
        let mut used_gpu = false;

        if try_gpu {
            let v_len = cands.n_tr * cols;
            scratch.v_rhs.resize(v_len, 0.0_f32);
            scratch.v_rhs.fill(0.0_f32);
            for &i in train_subset {
                let nid = scratch.node_of_sample[i];
                if nid >= 0 {
                    let slot = node_to_slot[nid as usize];
                    if slot >= 0 {
                        let s = slot as usize;
                        let base = i * cols;
                        scratch.v_rhs[base + s] = grad[i] as f32;
                        scratch.v_rhs[base + u_cnt + s] = 1.0_f32;
                    }
                }
            }

            if let Some(ref mut accel) = gpu_opt {
                match accel.compute_level_histograms_gpu(
                    cands,
                    &scratch.v_rhs,
                    u_cnt,
                    &mut scratch.gpu_c0,
                    &mut scratch.gpu_c2,
                    &mut scratch.gpu_c3,
                ) {
                    Ok(()) => {
                        used_gpu = true;
                        diag.hist_gpu_calls += 1;
                    }
                    Err(e) => {
                        diag.hist_gpu_fallbacks += 1;
                        diag.last_gpu_err = Some(e);
                    }
                }
            }
        }

        if used_gpu {
            let c0_slice = &scratch.gpu_c0;
            let c2_slice = &scratch.gpu_c2;
            let c3_slice = &scratch.gpu_c3;
            let flips = &cands.flips;
            let active_ref = &active_nodes;

            best_splits = feat_subset
                .par_iter()
                .fold(
                    || vec![BestSplit::default(); u_cnt],
                    |mut local_best, &feat| {
                        let row_off = feat * cols;
                        let flip = flips[feat];
                        for slot in 0..u_cnt {
                            let (_, pg, pc) = active_ref[slot];
                            let g0 = c0_slice[row_off + slot] as f64;
                            let n0 = (c0_slice[row_off + u_cnt + slot] as f64).max(0.0);
                            let g2 = c2_slice[row_off + slot] as f64;
                            let n2 = (c2_slice[row_off + u_cnt + slot] as f64).max(0.0);
                            let g3 = c3_slice[row_off + slot] as f64;
                            let n3 = (c3_slice[row_off + u_cnt + slot] as f64).max(0.0);
                            let n1_raw = (pc - n0 - n2 - n3).max(0.0);
                            let (g1, n1) = if n1_raw < 0.5 {
                                (0.0, 0.0)
                            } else {
                                (pg - g0 - g2 - g3, n1_raw)
                            };
                            if let Some(cand_split) = eval_4bin_best_split(
                                feat,
                                flip,
                                [g0, g1, g2, g3],
                                [n0, n1, n2, n3],
                                pg,
                                pc,
                                params.reg_lambda,
                                min_child_f64,
                                params.min_split_gain,
                            ) {
                                let cur = &mut local_best[slot];
                                if is_better_split(&cand_split, cur) {
                                    *cur = cand_split;
                                }
                            }
                        }
                        local_best
                    },
                )
                .reduce(
                    || vec![BestSplit::default(); u_cnt],
                    |mut a, b| {
                        for slot in 0..u_cnt {
                            if is_better_split(&b[slot], &a[slot]) {
                                a[slot] = b[slot];
                            }
                        }
                        a
                    },
                );

            // Exact f64 verification of the GPU winner and any near-tied candidates per node
            // so f32 GPU histogram accumulation never breaks ties differently from f64 CPU.
            let any_valid = best_splits.iter().any(|b| b.gain > f64::NEG_INFINITY);
            if any_valid {
                let mut verify_feats: Vec<Vec<usize>> = vec![Vec::new(); u_cnt];
                for &feat in feat_subset {
                    let row_off = feat * cols;
                    let flip = flips[feat];
                    for slot in 0..u_cnt {
                        let best_g = best_splits[slot].gain;
                        if best_g <= f64::NEG_INFINITY {
                            continue;
                        }
                        let tol = GPU_SPLIT_VERIFY_REL * best_g.abs() + GPU_SPLIT_VERIFY_ABS;
                        let (_, pg, pc) = active_ref[slot];
                        let g0 = c0_slice[row_off + slot] as f64;
                        let n0 = (c0_slice[row_off + u_cnt + slot] as f64).max(0.0);
                        let g2 = c2_slice[row_off + slot] as f64;
                        let n2 = (c2_slice[row_off + u_cnt + slot] as f64).max(0.0);
                        let g3 = c3_slice[row_off + slot] as f64;
                        let n3 = (c3_slice[row_off + u_cnt + slot] as f64).max(0.0);
                        let n1_raw = (pc - n0 - n2 - n3).max(0.0);
                        let (g1, n1) = if n1_raw < 0.5 {
                            (0.0, 0.0)
                        } else {
                            (pg - g0 - g2 - g3, n1_raw)
                        };
                        if let Some(cand_split) = eval_4bin_best_split(
                            feat,
                            flip,
                            [g0, g1, g2, g3],
                            [n0, n1, n2, n3],
                            pg,
                            pc,
                            params.reg_lambda,
                            min_child_f64,
                            params.min_split_gain,
                        ) {
                            if cand_split.gain + tol >= best_g {
                                verify_feats[slot].push(feat);
                            }
                        }
                    }
                }
                let mut slot_samples: Vec<Vec<(usize, f64)>> = (0..u_cnt)
                    .map(|s| {
                        if verify_feats[s].is_empty() {
                            Vec::new()
                        } else {
                            Vec::with_capacity((active_ref[s].2 as usize).max(1))
                        }
                    })
                    .collect();
                for &i in train_subset {
                    let nid = scratch.node_of_sample[i];
                    if nid >= 0 {
                        let slot = node_to_slot[nid as usize];
                        if slot >= 0 && !verify_feats[slot as usize].is_empty() {
                            slot_samples[slot as usize].push((i, grad[i]));
                        }
                    }
                }
                let packed_tr = &cands.packed_tr;
                let bps_tr = cands.bps_tr;
                for slot in 0..u_cnt {
                    if verify_feats[slot].is_empty() {
                        continue;
                    }
                    let (_, pg, pc) = active_ref[slot];
                    let samples = &slot_samples[slot];
                    let mut exact_best = BestSplit::default();
                    for &feat in &verify_feats[slot] {
                        let row = &packed_tr[feat * bps_tr..(feat + 1) * bps_tr];
                        let mut hg = [0.0_f64; 4];
                        let mut hc = [0u32; 4];
                        for &(s_pos, g_val) in samples {
                            let code = ((row[s_pos >> 2] >> ((s_pos & 3) << 1)) & 0b11) as usize;
                            hg[code] += g_val;
                            hc[code] += 1;
                        }
                        let c_f = [hc[0] as f64, hc[1] as f64, hc[2] as f64, hc[3] as f64];
                        if let Some(exact_cand) = eval_4bin_best_split(
                            feat,
                            flips[feat],
                            hg,
                            c_f,
                            pg,
                            pc,
                            params.reg_lambda,
                            min_child_f64,
                            params.min_split_gain,
                        ) {
                            if is_better_split(&exact_cand, &exact_best) {
                                exact_best = exact_cand;
                            }
                        }
                    }
                    best_splits[slot] = exact_best;
                }
            }
        } else {
            diag.hist_cpu_calls += 1;
            // Compact list of (sample_pos, slot, grad_i) for cache-friendly CPU 2-bit accumulation.
            let mut active_samples: Vec<(usize, usize, f64)> = Vec::with_capacity(n_sub);
            for &i in train_subset {
                let nid = scratch.node_of_sample[i];
                if nid >= 0 {
                    let slot = node_to_slot[nid as usize];
                    if slot >= 0 {
                        active_samples.push((i, slot as usize, grad[i]));
                    }
                }
            }

            let packed_tr = &cands.packed_tr;
            let bps_tr = cands.bps_tr;
            let flips = &cands.flips;
            let active_ref = &active_nodes;

            best_splits = feat_subset
                .par_iter()
                .fold(
                    || {
                        (
                            vec![BestSplit::default(); u_cnt],
                            vec![[0.0_f64; 4]; u_cnt],
                            vec![[0u32; 4]; u_cnt],
                        )
                    },
                    |(mut local_best, mut hg, mut hc), &feat| {
                        for slot in 0..u_cnt {
                            hg[slot] = [0.0; 4];
                            hc[slot] = [0; 4];
                        }
                        let row = &packed_tr[feat * bps_tr..(feat + 1) * bps_tr];
                        for &(s_pos, slot, g_val) in &active_samples {
                            let code = ((row[s_pos >> 2] >> ((s_pos & 3) << 1)) & 0b11) as usize;
                            hg[slot][code] += g_val;
                            hc[slot][code] += 1;
                        }
                        let flip = flips[feat];
                        for slot in 0..u_cnt {
                            let (_, pg, pc) = active_ref[slot];
                            let c_f = [
                                hc[slot][0] as f64,
                                hc[slot][1] as f64,
                                hc[slot][2] as f64,
                                hc[slot][3] as f64,
                            ];
                            if let Some(cand_split) = eval_4bin_best_split(
                                feat,
                                flip,
                                hg[slot],
                                c_f,
                                pg,
                                pc,
                                params.reg_lambda,
                                min_child_f64,
                                params.min_split_gain,
                            ) {
                                let cur = &mut local_best[slot];
                                if is_better_split(&cand_split, cur) {
                                    *cur = cand_split;
                                }
                            }
                        }
                        (local_best, hg, hc)
                    },
                )
                .map(|(lb, _, _)| lb)
                .reduce(
                    || vec![BestSplit::default(); u_cnt],
                    |mut a, b| {
                        for slot in 0..u_cnt {
                            if is_better_split(&b[slot], &a[slot]) {
                                a[slot] = b[slot];
                            }
                        }
                        a
                    },
                );
        }

        // Apply best splits and prepare next depth's active nodes
        let mut next_active: Vec<(usize, f64, f64)> = Vec::with_capacity(u_cnt * 2);
        let mut split_applied = false;
        for (slot, &(nid, _, _)) in active_nodes.iter().enumerate() {
            let sp = best_splits[slot];
            if !sp.gain.is_finite() || sp.gain <= 0.0 || sp.feat_idx == usize::MAX {
                continue;
            }
            let left_id = nodes.len();
            let right_id = left_id + 1;
            nodes.push(TreeNode {
                is_leaf: true,
                feat_idx: 0,
                left_mask: 0,
                left: 0,
                right: 0,
                leaf_val: leaf_val_fn(sp.left_g, sp.left_c),
                gain: 0.0,
            });
            nodes.push(TreeNode {
                is_leaf: true,
                feat_idx: 0,
                left_mask: 0,
                left: 0,
                right: 0,
                leaf_val: leaf_val_fn(sp.right_g, sp.right_c),
                gain: 0.0,
            });
            nodes[nid].is_leaf = false;
            nodes[nid].feat_idx = sp.feat_idx;
            nodes[nid].left_mask = sp.left_mask;
            nodes[nid].left = left_id;
            nodes[nid].right = right_id;
            nodes[nid].gain = sp.gain;
            split_applied = true;

            if sp.left_c >= 2.0 * min_child_f64 {
                next_active.push((left_id, sp.left_g, sp.left_c));
            }
            if sp.right_c >= 2.0 * min_child_f64 {
                next_active.push((right_id, sp.right_g, sp.right_c));
            }
        }

        if !split_applied {
            break;
        }

        // Route samples in `train_subset` down one level
        for &i in train_subset {
            let nid = scratch.node_of_sample[i];
            if nid >= 0 {
                let node = &nodes[nid as usize];
                if !node.is_leaf {
                    let code = cands.get_code(node.feat_idx, i);
                    let child = if ((node.left_mask >> code) & 1) != 0 {
                        node.left
                    } else {
                        node.right
                    };
                    scratch.node_of_sample[i] = child as i32;
                }
            }
        }

        active_nodes = next_active;
    }

    Ok(GbtTree { nodes })
}

/// Deterministic subset sampling of `0..total` without replacement.
fn sample_indices_deterministic(total: usize, frac: f64, seed: u64, out: &mut Vec<usize>) {
    out.clear();
    if total == 0 {
        return;
    }
    if frac >= 0.999999 {
        out.extend(0..total);
        return;
    }
    let keep = ((total as f64) * frac).round().clamp(1.0, total as f64) as usize;
    let mut state = seed.wrapping_add(0xD6E8_FEB8_6659_FD93);
    // Reservoir / partial Fisher-Yates for small keep, or linear scan selection
    // Use Algorithm S (selection sampling) for O(total), sorted output, zero extra memory!
    let mut needed = keep;
    for i in 0..total {
        if needed == 0 {
            break;
        }
        let rem = total - i;
        if needed >= rem {
            out.push(i);
            needed -= 1;
        } else {
            let r = (splitmix64(&mut state) as usize) % rem;
            if r < needed {
                out.push(i);
                needed -= 1;
            }
        }
    }
}

/// Fits a GBDT ensemble on `train_idx` (indices into `0..cands.n_tr`), optionally with
/// early stopping on `val_idx`. Returns `(trees, best_n_trees, val_pred_at_best)`.
#[allow(clippy::too_many_arguments)]
fn fit_gbdt_ensemble(
    cands: &PackedCandidates2Bit,
    train_idx: &[usize],
    val_idx: Option<&[usize]>,
    allowed_feats: Option<&[usize]>,
    y_tr: &[f64],
    params: GbdtParams,
    early_stopping_rounds: usize,
    seed: u64,
    mut gpu_accel: Option<&mut GpuHistAccelerator>,
    diag: &mut GbdtDiag,
) -> Result<(Vec<GbtTree>, usize, Vec<f64>, f64), String> {
    let n_tr_fold = train_idx.len();
    let y_mean = train_idx.iter().map(|&i| y_tr[i]).sum::<f64>() / (n_tr_fold.max(1) as f64);

    let mut pred = vec![y_mean; cands.n_tr];
    let mut grad = vec![0.0_f64; cands.n_tr];
    for &i in train_idx {
        grad[i] = pred[i] - y_tr[i];
    }

    let feat_pool_len = allowed_feats.map_or(cands.k, |p| p.len());
    let mut scratch = TreeScratch::new(cands.n_tr);
    let mut sub_tr: Vec<usize> = Vec::with_capacity(n_tr_fold);
    let mut sub_pos: Vec<usize> = Vec::with_capacity(n_tr_fold);
    let mut feat_pos: Vec<usize> = Vec::with_capacity(feat_pool_len);
    let mut feat_sub: Vec<usize> = Vec::with_capacity(feat_pool_len);
    let mut trees: Vec<GbtTree> = Vec::with_capacity(params.n_trees);

    let mut best_val_mse = f64::INFINITY;
    let mut best_n_trees = 0usize;
    let mut best_val_pred = val_idx.map(|va| vec![y_mean; va.len()]).unwrap_or_default();
    let mut stale_rounds = 0usize;

    for t in 0..params.n_trees {
        let tree_seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add((t as u64).wrapping_mul(1442695040888963407))
            .wrapping_add(17);

        // Row subsampling
        if params.subsample >= 0.999999 {
            sub_tr.clear();
            sub_tr.extend_from_slice(train_idx);
        } else {
            sample_indices_deterministic(n_tr_fold, params.subsample, tree_seed ^ 0x1111, &mut sub_pos);
            sub_tr.clear();
            for &p in &sub_pos {
                sub_tr.push(train_idx[p]);
            }
        }

        // Feature subsampling (strictly restricted to fold-specific allowed_feats when provided)
        if let Some(pool) = allowed_feats {
            sample_indices_deterministic(pool.len(), params.colsample_bytree, tree_seed ^ 0x2222, &mut feat_pos);
            feat_sub.clear();
            for &p in &feat_pos {
                feat_sub.push(pool[p]);
            }
        } else {
            sample_indices_deterministic(cands.k, params.colsample_bytree, tree_seed ^ 0x2222, &mut feat_sub);
        }

        let tree = build_one_tree(
            cands,
            &sub_tr,
            &grad,
            &feat_sub,
            params,
            gpu_accel.as_deref_mut(),
            &mut scratch,
            diag,
        )?;

        let is_trivial = tree.nodes.len() <= 1;
        if !is_trivial {
            for &i in train_idx {
                let delta = tree.predict_cand_sample(cands, i);
                pred[i] += delta;
                grad[i] = pred[i] - y_tr[i];
            }
        }

        if let Some(va) = val_idx {
            if !is_trivial {
                for &i in va {
                    pred[i] += tree.predict_cand_sample(cands, i);
                }
            }
            let mut sse = 0.0_f64;
            for &i in va {
                let e = y_tr[i] - pred[i];
                sse += e * e;
            }
            let mse = sse / (va.len().max(1) as f64);
            trees.push(tree);
            if mse + 1e-12 < best_val_mse {
                best_val_mse = mse;
                best_n_trees = t + 1;
                stale_rounds = 0;
                for (vi, &i) in va.iter().enumerate() {
                    best_val_pred[vi] = pred[i];
                }
            } else {
                stale_rounds += 1;
                if early_stopping_rounds > 0 && stale_rounds >= early_stopping_rounds {
                    break;
                }
            }
        } else {
            trees.push(tree);
            best_n_trees = t + 1;
            if is_trivial {
                break;
            }
        }
    }

    if val_idx.is_some() {
        trees.truncate(best_n_trees);
    }

    Ok((trees, best_n_trees, best_val_pred, y_mean))
}

#[derive(Clone, Debug)]
struct GbdtTuneResult {
    best_n_trees: usize,
    best_lr: f64,
    best_max_depth: usize,
    best_reg_lambda: f64,
    best_r2: f64,
    best_pearson: f64,
    best_rmse: f64,
}

/// Zero-copy, memory-budgeted, leak-free inner CV tuning on the shared `PackedCandidates2Bit`.
#[allow(clippy::too_many_arguments)]
fn run_gbdt_inner_cv(
    cands: &PackedCandidates2Bit,
    y_tr: &[f64],
    folds: &[(Vec<usize>, Vec<usize>)],
    fold_feat_pools: Option<&[Vec<usize>]>,
    max_depth_grid: &[usize],
    lr_grid: &[f64],
    l2_grid: &[f64],
    max_trees: usize,
    early_stopping_rounds: usize,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    seed: u64,
    cv_mem_budget_bytes: usize,
    gpu_ctx: Option<&Arc<Bed2BitGpuContext>>,
    diag: &mut GbdtDiag,
) -> Result<GbdtTuneResult, String> {
    let n = cands.n_tr;
    let n_folds = folds.len();
    let n_cfgs = max_depth_grid
        .len()
        .saturating_mul(lr_grid.len())
        .saturating_mul(l2_grid.len())
        .max(1);

    // Strict memory budget check: OOF vectors + 1 fold working set (pred + grad + node_of_sample + v_rhs)
    let max_d = max_depth_grid.iter().copied().max().unwrap_or(3).min(6);
    let max_u = 1usize << max_d.saturating_sub(1);
    let oof_bytes = n
        .saturating_mul(n_cfgs)
        .saturating_mul(std::mem::size_of::<f64>());
    let per_worker_bytes = n
        .saturating_mul(2 * std::mem::size_of::<f64>() + std::mem::size_of::<i32>())
        .saturating_add(
            n.saturating_mul(2 * max_u)
                .saturating_mul(std::mem::size_of::<f32>()),
        )
        .saturating_add(4096);
    let min_req = oof_bytes.saturating_add(per_worker_bytes);
    if cv_mem_budget_bytes < min_req {
        return Err(format!(
            "Insufficient memory budget for GBDT inner CV: required at least {} bytes (oof={} + 1 worker={}) > budget {} bytes (increase JX_GS_GBDT_CV_MEM_MB)",
            min_req, oof_bytes, per_worker_bytes, cv_mem_budget_bytes
        ));
    }

    let mut best = GbdtTuneResult {
        best_n_trees: max_trees.min(100).max(10),
        best_lr: lr_grid[0],
        best_max_depth: max_depth_grid[0],
        best_reg_lambda: l2_grid[0],
        best_r2: f64::NEG_INFINITY,
        best_pearson: f64::NEG_INFINITY,
        best_rmse: f64::INFINITY,
    };

    let mut oofs: Vec<Vec<f64>> = (0..n_cfgs).map(|_| vec![0.0_f64; n]).collect();
    let mut all_fold_best_trees: Vec<Vec<usize>> =
        (0..n_cfgs).map(|_| Vec::with_capacity(n_folds)).collect();

    // Fold-outer loop: build one compact per-fold 2-bit candidate matrix + GPU resident per fold,
    // evaluate all hyperparameter configs on it, then drop before the next fold.
    for (fi, (f_tr, f_va)) in folds.iter().enumerate() {
        let owned_compact = fold_feat_pools.map(|ps| cands.slice_rows(&ps[fi]));
        let fold_cands: &PackedCandidates2Bit = owned_compact.as_ref().unwrap_or(cands);
        let mut fold_gpu = gpu_ctx
            .map(|ctx| GpuHistAccelerator::new(Arc::clone(ctx), fold_cands, diag));

        let mut c_i = 0usize;
        for &md in max_depth_grid {
            for &lr in lr_grid {
                for &l2 in l2_grid {
                    let cfg_idx = (c_i as u64) + 1;
                    let params = GbdtParams {
                        n_trees: max_trees,
                        learning_rate: lr,
                        max_depth: md,
                        reg_lambda: l2,
                        min_child_samples,
                        min_split_gain: 1e-7,
                        subsample,
                        colsample_bytree,
                    };
                    let f_seed = seed
                        .wrapping_add(cfg_idx.wrapping_mul(1_000_003))
                        .wrapping_add((fi as u64).wrapping_mul(97));
                    let (_trees, best_t, va_pred, _y_mean) = fit_gbdt_ensemble(
                        fold_cands,
                        f_tr,
                        Some(f_va),
                        None,
                        y_tr,
                        params,
                        early_stopping_rounds,
                        f_seed,
                        fold_gpu.as_mut(),
                        diag,
                    )?;
                    all_fold_best_trees[c_i].push(best_t.max(1));
                    for (vi, &loc) in f_va.iter().enumerate() {
                        oofs[c_i][loc] = va_pred[vi];
                    }
                    c_i += 1;
                }
            }
        }
    }

    let mut c_i = 0usize;
    for &md in max_depth_grid {
        for &lr in lr_grid {
            for &l2 in l2_grid {
                let (r2, rmse) = safe_r2_rmse_f64(y_tr, &oofs[c_i]);
                let pear = safe_pearson_f64(y_tr, &oofs[c_i]);
                let sp = if pear.is_finite() { pear } else { f64::NEG_INFINITY };
                let sr2 = if r2.is_finite() { r2 } else { f64::NEG_INFINITY };
                let better = (sp > best.best_pearson + 1e-12)
                    || ((sp - best.best_pearson).abs() <= 1e-12 && sr2 > best.best_r2 + 1e-12)
                    || ((sp - best.best_pearson).abs() <= 1e-12
                        && (sr2 - best.best_r2).abs() <= 1e-12
                        && rmse < best.best_rmse);

                if better {
                    let fbt = &mut all_fold_best_trees[c_i];
                    fbt.sort_unstable();
                    let median_t = fbt[fbt.len() / 2].max(1);
                    // Slight scale-up (e.g., 1.1x) since final fit uses 100% of training samples
                    let final_t = (((median_t as f64) * 1.1).round() as usize)
                        .clamp(1, max_trees);
                    best = GbdtTuneResult {
                        best_n_trees: final_t,
                        best_lr: lr,
                        best_max_depth: md,
                        best_reg_lambda: l2,
                        best_r2: sr2,
                        best_pearson: sp,
                        best_rmse: rmse,
                    };
                }
                c_i += 1;
            }
        }
    }

    Ok(best)
}

/// Evaluates trained GBDT trees directly on PLINK 2-bit bytes for `test_indices`
/// by reading ONLY the unique SNPs actually used in tree splits.
fn predict_gbdt_test_from_source(
    source: &FarmcpuPackedSource,
    cands: &PackedCandidates2Bit,
    trees: &[GbtTree],
    y_mean: f64,
    te: &[usize],
) -> Result<(Vec<f64>, Vec<i64>, Vec<f64>), String> {
    let n_te = te.len();
    let mut feat_gain: HashMap<usize, f64> = HashMap::new();
    for tree in trees {
        for node in &tree.nodes {
            if !node.is_leaf {
                *feat_gain.entry(node.feat_idx).or_insert(0.0) += node.gain.max(0.0);
            }
        }
    }

    let mut used_cands: Vec<(usize, f64)> = feat_gain.into_iter().collect();
    used_cands.sort_unstable_by_key(|&(feat, _)| cands.src_rows[feat]);

    let total_gain: f64 = used_cands.iter().map(|&(_, g)| g).sum();
    let mut cand_to_compact: HashMap<usize, usize> = HashMap::with_capacity(used_cands.len());
    let mut used_src_rows: Vec<usize> = Vec::with_capacity(used_cands.len());
    let mut used_rows_i64: Vec<i64> = Vec::with_capacity(used_cands.len());
    let mut used_imp: Vec<f64> = Vec::with_capacity(used_cands.len());

    for (compact_idx, &(cand_feat, gain)) in used_cands.iter().enumerate() {
        cand_to_compact.insert(cand_feat, compact_idx);
        let src_r = cands.src_rows[cand_feat];
        used_src_rows.push(src_r);
        used_rows_i64.push(src_r as i64);
        used_imp.push(if total_gain > 0.0 {
            gain / total_gain
        } else {
            0.0
        });
    }

    let mut yhat_te = vec![y_mean; n_te];
    if n_te == 0 || used_src_rows.is_empty() {
        return Ok((yhat_te, used_rows_i64, used_imp));
    }

    let bps = source.bytes_per_snp();
    let mut packed_used = vec![0u8; used_src_rows.len() * bps];
    source.read_rows_packed_into(None, &used_src_rows, &mut packed_used)?;

    // Remap tree nodes to compact used-feature indices for fast O(1) test traversal
    let remapped_trees: Vec<Vec<(bool, usize, u8, usize, usize, f64)>> = trees
        .iter()
        .map(|tree| {
            tree.nodes
                .iter()
                .map(|n| {
                    let f = if n.is_leaf {
                        0
                    } else {
                        cand_to_compact[&n.feat_idx]
                    };
                    (n.is_leaf, f, n.left_mask, n.left, n.right, n.leaf_val)
                })
                .collect()
        })
        .collect();

    yhat_te.par_iter_mut().enumerate().for_each(|(ti, dst)| {
        let s = te[ti];
        let byte_idx = s >> 2;
        let shift = (s & 3) << 1;
        let mut pred = y_mean;
        for nodes in &remapped_trees {
            let mut idx = 0usize;
            loop {
                let (is_leaf, f, mask, left, right, leaf_val) = nodes[idx];
                if is_leaf {
                    pred += leaf_val;
                    break;
                }
                let code = (packed_used[f * bps + byte_idx] >> shift) & 0b11;
                idx = if ((mask >> code) & 1) != 0 { left } else { right };
            }
        }
        *dst = pred;
    });

    Ok((yhat_te, used_rows_i64, used_imp))
}

#[derive(Clone, Copy, Debug)]
struct TopKItem {
    abs_g: f32,
    idx: usize,
}

impl PartialEq for TopKItem {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.abs_g.to_bits() == other.abs_g.to_bits()
    }
}

impl Eq for TopKItem {}

impl Ord for TopKItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Min-heap by abs_g so smallest abs_g sits at peek(); larger idx breaks ties first.
        other
            .abs_g
            .total_cmp(&self.abs_g)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for TopKItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn select_top_k_candidates(
    grad0: &[f32],
    row_inv_sd: &[f32],
    k_cap: usize,
) -> Vec<usize> {
    if k_cap == 0 || grad0.is_empty() {
        return Vec::new();
    }
    if grad0.len() <= k_cap {
        return grad0
            .iter()
            .enumerate()
            .filter(|&(j, &g)| g.is_finite() && row_inv_sd[j] > 0.0)
            .map(|(j, _)| j)
            .collect();
    }
    let mut heap: std::collections::BinaryHeap<TopKItem> =
        std::collections::BinaryHeap::with_capacity(k_cap);
    for (j, &g) in grad0.iter().enumerate() {
        if !(g.is_finite() && row_inv_sd[j] > 0.0) {
            continue;
        }
        let cand = TopKItem {
            abs_g: g.abs(),
            idx: j,
        };
        if heap.len() < k_cap {
            heap.push(cand);
        } else if let Some(mut top) = heap.peek_mut() {
            if cand < *top {
                *top = cand;
            }
        }
    }
    let mut out: Vec<usize> = heap.into_iter().map(|it| it.idx).collect();
    out.sort_unstable();
    out
}

/// Builds a row-major `(n, k_rhs)` screening RHS matrix where column `f` (`0..folds.len()`) holds
/// centered, `1/n_f`-scaled `y_tr` strictly on `folds[f].0` (0.0 on validation fold `folds[f].1`),
/// and optional last column holds full-train centered `y_tr`.
fn build_fold_rhs_matrix(
    y_tr: &[f64],
    folds: &[(Vec<usize>, Vec<usize>)],
    include_full: bool,
) -> (Vec<f32>, usize) {
    let n = y_tr.len();
    let n_folds = folds.len();
    let k_rhs = n_folds + usize::from(include_full);
    let mut rhs = vec![0.0_f32; n.saturating_mul(k_rhs)];
    for (fi, (f_tr, _)) in folds.iter().enumerate() {
        let nf = f_tr.len().max(1) as f64;
        let mu = f_tr.iter().map(|&i| y_tr[i]).sum::<f64>() / nf;
        let inv_nf = 1.0 / nf;
        for &i in f_tr {
            rhs[i * k_rhs + fi] = ((y_tr[i] - mu) * inv_nf) as f32;
        }
    }
    if include_full {
        let nf = n.max(1) as f64;
        let mu = y_tr.iter().copied().sum::<f64>() / nf;
        let inv_nf = 1.0 / nf;
        for i in 0..n {
            rhs[i * k_rhs + n_folds] = ((y_tr[i] - mu) * inv_nf) as f32;
        }
    }
    (rhs, k_rhs)
}

/// Selects top-`k_per_col` markers independently for each RHS column using a pre-fixed,
/// phenotype-independent `k_per_col` budget (`k_rhs * k_per_col <= max_union_rows` or
/// `max_union_rows >= m`), so no fold's candidate count or set ever depends on any other
/// fold's phenotypes or cross-fold overlap.
fn build_multi_rhs_union_candidates(
    grad_cols: &[Vec<f32>],
    row_inv_sd: &[f32],
    k_per_col_req: usize,
    n_tr: usize,
    m: usize,
    mem_budget: usize,
) -> Result<(Vec<usize>, Vec<Vec<usize>>), String> {
    let k_rhs = grad_cols.len();
    if m == 0 || k_rhs == 0 {
        return Ok((Vec::new(), vec![Vec::new(); k_rhs]));
    }
    let (k_per_col, max_union_rows) = resolve_gbdt_per_col_screen_cap(
        k_per_col_req,
        n_tr,
        m,
        k_rhs,
        mem_budget,
    )?;

    let per_col: Vec<Vec<usize>> = grad_cols
        .iter()
        .map(|g| select_top_k_candidates(g, row_inv_sd, k_per_col))
        .collect();
    let mut union_local: Vec<usize> = Vec::new();
    for v in &per_col {
        union_local.extend_from_slice(v);
    }
    union_local.sort_unstable();
    union_local.dedup();
    debug_assert!(union_local.len() <= max_union_rows);

    let col_pools: Vec<Vec<usize>> = per_col
        .into_iter()
        .map(|cols| {
            cols.into_iter()
                .filter_map(|j| union_local.binary_search(&j).ok())
                .collect()
        })
        .collect();
    Ok((union_local, col_pools))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    row_indices,
    row_flip,
    train_indices,
    y_train,
    max_depth_grid=None,
    lr_grid=None,
    l2_grid=None,
    max_trees=300,
    early_stopping_rounds=25,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.5,
    cv_folds=5,
    screen_k=16384,
    seed=42,
    threads=0,
    mem_budget_bytes=None
))]
#[allow(clippy::too_many_arguments)]
pub fn gs_gbdt_cv_tune_bed_f64<'py>(
    py: Python<'py>,
    prefix: String,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    train_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    max_depth_grid: Option<Vec<usize>>,
    lr_grid: Option<Vec<f64>>,
    l2_grid: Option<Vec<f64>>,
    max_trees: usize,
    early_stopping_rounds: usize,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    cv_folds: usize,
    screen_k: usize,
    seed: u64,
    threads: usize,
    mem_budget_bytes: Option<usize>,
) -> PyResult<(usize, f64, usize, f64, f64, f64, f64)> {
    let bed_prefix = normalize_plink_prefix_gbdt(&prefix);
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples_full == 0 {
        return Err(PyRuntimeError::new_err("no samples found in PLINK input"));
    }
    let tr = parse_index_vec_i64(
        train_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("train_indices must be contiguous int64"))?,
        n_samples_full,
        "train_indices",
    )?;
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?
        .to_vec();
    if tr.len() != y_tr.len() || tr.len() < 4 {
        return Err(PyValueError::new_err(
            "GBDT CV requires y_train length == train_indices length >= 4",
        ));
    }
    let row_idx64 = row_indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("row_indices must be contiguous int64"))?
        .to_vec();
    let row_flip_vec = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip.as_array()),
    };
    if row_idx64.len() != row_flip_vec.len() || row_idx64.is_empty() {
        return Err(PyValueError::new_err(
            "row_indices and row_flip length mismatch",
        ));
    }

    let depths: Vec<usize> = max_depth_grid
        .unwrap_or_else(|| vec![2, 3, 4])
        .into_iter()
        .filter(|&d| (1..=6).contains(&d))
        .collect();
    let lrs: Vec<f64> = lr_grid
        .unwrap_or_else(|| vec![0.03, 0.06])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .collect();
    let l2s: Vec<f64> = l2_grid
        .unwrap_or_else(|| vec![5.0, 20.0])
        .into_iter()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if depths.is_empty() || lrs.is_empty() || l2s.is_empty() {
        return Err(PyValueError::new_err(
            "GBDT tuning grids must be non-empty",
        ));
    }

    let pool = get_cached_pool(threads)?;
    let res = py
        .detach(move || -> Result<(usize, f64, usize, f64, f64, f64, f64), String> {
            run_with_pool(&pool, || {
                let row_idx: Vec<usize> = row_idx64
                    .iter()
                    .map(|&v| {
                        if v < 0 {
                            Err(format!("negative row index: {v}"))
                        } else {
                            Ok(v as usize)
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                drop(row_idx64);
                let source = FarmcpuPackedSource::stream(&bed_prefix, n_samples_full)?;
                let m = row_idx.len();
                let n = tr.len();
                let mem_budget = resolve_gbdt_mem_budget_bytes(mem_budget_bytes)?;
                let folds = make_kfold_splits_gbdt(n, cv_folds, seed);
                let n_folds = folds.len();
                // Fix per-fold candidate budget strictly BEFORE reading phenotypes
                let (k_per_col, _) = resolve_gbdt_per_col_screen_cap(
                    screen_k,
                    n,
                    m,
                    n_folds,
                    mem_budget,
                )?;
                let (rhs_mat, k_rhs) = build_fold_rhs_matrix(&y_tr, &folds, false);

                let gpu_ctx = Bed2BitGpuContext::maybe_for_workload(m, n_samples_full, k_rhs)
                    .ok()
                    .flatten();
                let mut diag = GbdtDiag::default();
                if let Some(ref gpu) = gpu_ctx {
                    diag.gpu_backend = Some(gpu.backend_tag().to_string());
                }
                check_gbdt_gpu_requirement(&diag)?;

                let mut row_mean = Vec::new();
                let mut row_inv_sd = Vec::new();
                let grad_cols = scan_ztr_multi_rhs_and_stats_gbdt(
                    &source,
                    n_samples_full,
                    &row_idx,
                    &row_flip_vec,
                    &tr,
                    &rhs_mat,
                    k_rhs,
                    &mut row_mean,
                    &mut row_inv_sd,
                    true,
                    gpu_ctx.as_ref(),
                    &mut diag,
                )?;
                drop(row_mean);
                drop(rhs_mat);
                check_gbdt_gpu_requirement(&diag)?;

                let (union_local, fold_feat_pools) = build_multi_rhs_union_candidates(
                    &grad_cols,
                    &row_inv_sd,
                    k_per_col,
                    n,
                    m,
                    mem_budget,
                )?;
                drop(grad_cols);
                drop(row_inv_sd);
                if union_local.is_empty() {
                    return Ok((10, lrs[0], depths[0], l2s[0], 0.0, 0.0, f64::NAN));
                }

                let cands = PackedCandidates2Bit::from_source(
                    &source,
                    &row_idx,
                    &row_flip_vec,
                    &union_local,
                    &tr,
                )?;
                drop(row_idx);
                drop(row_flip_vec);

                let cv_budget = resolve_gbdt_cv_mem_budget_bytes(mem_budget);
                let eff_min_child = min_child_samples.max(2).min((n / 4).max(2));
                let tuned = run_gbdt_inner_cv(
                    &cands,
                    &y_tr,
                    &folds,
                    Some(&fold_feat_pools),
                    &depths,
                    &lrs,
                    &l2s,
                    max_trees.max(1),
                    early_stopping_rounds,
                    eff_min_child,
                    subsample.clamp(0.1, 1.0),
                    colsample_bytree.clamp(0.05, 1.0),
                    seed,
                    cv_budget,
                    gpu_ctx.as_ref(),
                    &mut diag,
                )?;
                check_gbdt_gpu_requirement(&diag)?;

                Ok((
                    tuned.best_n_trees,
                    tuned.best_lr,
                    tuned.best_max_depth,
                    tuned.best_reg_lambda,
                    tuned.best_r2,
                    tuned.best_pearson,
                    tuned.best_rmse,
                ))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok(res)
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    row_indices,
    row_flip,
    train_indices,
    test_indices,
    y_train,
    n_trees=150,
    learning_rate=0.05,
    max_depth=3,
    reg_lambda=10.0,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.5,
    screen_k=16384,
    seed=42,
    threads=0,
    mem_budget_bytes=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gs_gbdt_fit_predict_bed_f64<'py>(
    py: Python<'py>,
    prefix: String,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    train_indices: PyReadonlyArray1<'py, i64>,
    test_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    n_trees: usize,
    learning_rate: f64,
    max_depth: usize,
    reg_lambda: f64,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    screen_k: usize,
    seed: u64,
    threads: usize,
    mem_budget_bytes: Option<usize>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    usize,
    String,
)> {
    let bed_prefix = normalize_plink_prefix_gbdt(&prefix);
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples_full == 0 {
        return Err(PyRuntimeError::new_err("no samples found in PLINK input"));
    }
    let tr = parse_index_vec_i64(
        train_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("train_indices must be contiguous int64"))?,
        n_samples_full,
        "train_indices",
    )?;
    let te = parse_index_vec_i64(
        test_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("test_indices must be contiguous int64"))?,
        n_samples_full,
        "test_indices",
    )?;
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?
        .to_vec();
    if tr.len() != y_tr.len() || tr.is_empty() {
        return Err(PyValueError::new_err(
            "GBDT fit requires non-empty y_train matching train_indices",
        ));
    }
    let row_idx64 = row_indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("row_indices must be contiguous int64"))?
        .to_vec();
    let row_flip_vec = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip.as_array()),
    };
    if row_idx64.len() != row_flip_vec.len() || row_idx64.is_empty() {
        return Err(PyValueError::new_err(
            "row_indices and row_flip length mismatch",
        ));
    }

    let pool = get_cached_pool(threads)?;
    let (yhat_tr, yhat_te, used_rows, used_imp, y_mean, trees_used, backend_tag) = py
        .detach(move || -> Result<_, String> {
            run_with_pool(&pool, || {
                let row_idx: Vec<usize> = row_idx64
                    .iter()
                    .map(|&v| {
                        if v < 0 {
                            Err(format!("negative row index: {v}"))
                        } else {
                            Ok(v as usize)
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                drop(row_idx64);
                let source = FarmcpuPackedSource::stream(&bed_prefix, n_samples_full)?;
                let m = row_idx.len();
                let n = tr.len();
                let mem_budget = resolve_gbdt_mem_budget_bytes(mem_budget_bytes)?;
                let k_cap = resolve_gbdt_screen_cap(screen_k, n, m, mem_budget)?;

                let y_mean = y_tr.iter().copied().sum::<f64>() / (n as f64);
                let inv_n = 1.0 / (n.max(1) as f64);
                let y_c_f32: Vec<f32> = y_tr.iter().map(|&v| ((v - y_mean) * inv_n) as f32).collect();

                let gpu_ctx = Bed2BitGpuContext::maybe_for_workload(m, n_samples_full, 1)
                    .ok()
                    .flatten();
                let mut diag = GbdtDiag::default();
                if let Some(ref gpu) = gpu_ctx {
                    diag.gpu_backend = Some(gpu.backend_tag().to_string());
                }
                check_gbdt_gpu_requirement(&diag)?;

                let mut row_mean = Vec::new();
                let mut row_inv_sd = Vec::new();
                let grad_cols = scan_ztr_multi_rhs_and_stats_gbdt(
                    &source,
                    n_samples_full,
                    &row_idx,
                    &row_flip_vec,
                    &tr,
                    &y_c_f32,
                    1,
                    &mut row_mean,
                    &mut row_inv_sd,
                    true,
                    gpu_ctx.as_ref(),
                    &mut diag,
                )?;
                drop(row_mean);
                drop(y_c_f32);
                check_gbdt_gpu_requirement(&diag)?;

                let sel_local = select_top_k_candidates(&grad_cols[0], &row_inv_sd, k_cap);
                drop(grad_cols);
                drop(row_inv_sd);
                if sel_local.is_empty() {
                    return Ok((
                        vec![y_mean; n],
                        vec![y_mean; te.len()],
                        Vec::new(),
                        Vec::new(),
                        y_mean,
                        0usize,
                        diag.gpu_backend.unwrap_or_else(|| "cpu".to_string()),
                    ));
                }

                let cands =
                    PackedCandidates2Bit::from_source(&source, &row_idx, &row_flip_vec, &sel_local, &tr)?;
                drop(row_idx);
                drop(row_flip_vec);
                let mut gpu_accel = gpu_ctx
                    .as_ref()
                    .map(|ctx| GpuHistAccelerator::new(Arc::clone(ctx), &cands, &mut diag));

                let all_tr: Vec<usize> = (0..n).collect();
                let params = GbdtParams {
                    n_trees: n_trees.max(1),
                    learning_rate: learning_rate.clamp(1e-4, 1.0),
                    max_depth: max_depth.clamp(1, 6),
                    reg_lambda: reg_lambda.max(0.0),
                    min_child_samples: min_child_samples.max(2).min((n / 4).max(2)),
                    min_split_gain: 1e-7,
                    subsample: subsample.clamp(0.1, 1.0),
                    colsample_bytree: colsample_bytree.clamp(0.05, 1.0),
                };

                let (trees, trees_used, _, y_mean_fit) = fit_gbdt_ensemble(
                    &cands,
                    &all_tr,
                    None,
                    None,
                    &y_tr,
                    params,
                    0,
                    seed,
                    gpu_accel.as_mut(),
                    &mut diag,
                )?;
                check_gbdt_gpu_requirement(&diag)?;

                let mut yhat_tr = vec![y_mean_fit; n];
                for i in 0..n {
                    let mut p = y_mean_fit;
                    for tree in &trees {
                        p += tree.predict_cand_sample(&cands, i);
                    }
                    yhat_tr[i] = p;
                }

                let (yhat_te, used_rows, used_imp) =
                    predict_gbdt_test_from_source(&source, &cands, &trees, y_mean_fit, &te)?;

                let backend_tag = diag.gpu_backend.clone().unwrap_or_else(|| "cpu".to_string());
                if env_truthy_gbdt("JX_GS_GBDT_DEBUG") || env_truthy_gbdt("JX_GS_DEBUG") {
                    eprintln!(
                        "[GS-GBDT-DEBUG] backend={} resident={} scans={} scan_gpu={} scan_cpu={} hist_gpu={} hist_cpu={} hist_fb={} screen_k={} trees={} used_snps={} lr={:.4} depth={} l2={:.2}",
                        backend_tag,
                        diag.gpu_resident_used,
                        diag.scans,
                        diag.scan_gpu_slabs,
                        diag.scan_cpu_slabs,
                        diag.hist_gpu_calls,
                        diag.hist_cpu_calls,
                        diag.hist_gpu_fallbacks,
                        cands.k,
                        trees_used,
                        used_rows.len(),
                        params.learning_rate,
                        params.max_depth,
                        params.reg_lambda
                    );
                }

                Ok((
                    yhat_tr,
                    yhat_te,
                    used_rows,
                    used_imp,
                    y_mean_fit,
                    trees_used,
                    backend_tag,
                ))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(used_rows)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(used_imp)).into_bound(),
        y_mean,
        trees_used,
        backend_tag,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    row_indices,
    row_flip,
    train_indices,
    test_indices,
    y_train,
    max_depth_grid=None,
    lr_grid=None,
    l2_grid=None,
    max_trees=300,
    early_stopping_rounds=25,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.5,
    cv_folds=5,
    screen_k=16384,
    seed=42,
    threads=0,
    mem_budget_bytes=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gs_gbdt_tune_and_fit_predict_bed_f64<'py>(
    py: Python<'py>,
    prefix: String,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    train_indices: PyReadonlyArray1<'py, i64>,
    test_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    max_depth_grid: Option<Vec<usize>>,
    lr_grid: Option<Vec<f64>>,
    l2_grid: Option<Vec<f64>>,
    max_trees: usize,
    early_stopping_rounds: usize,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    cv_folds: usize,
    screen_k: usize,
    seed: u64,
    threads: usize,
    mem_budget_bytes: Option<usize>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    usize,
    f64,
    usize,
    f64,
    f64,
    String,
)> {
    let bed_prefix = normalize_plink_prefix_gbdt(&prefix);
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples_full == 0 {
        return Err(PyRuntimeError::new_err("no samples found in PLINK input"));
    }
    let tr = parse_index_vec_i64(
        train_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("train_indices must be contiguous int64"))?,
        n_samples_full,
        "train_indices",
    )?;
    let te = parse_index_vec_i64(
        test_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("test_indices must be contiguous int64"))?,
        n_samples_full,
        "test_indices",
    )?;
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?
        .to_vec();
    if tr.len() != y_tr.len() || tr.len() < 4 {
        return Err(PyValueError::new_err(
            "GBDT tune+fit requires y_train length == train_indices length >= 4",
        ));
    }
    let row_idx64 = row_indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("row_indices must be contiguous int64"))?
        .to_vec();
    let row_flip_vec = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip.as_array()),
    };
    if row_idx64.len() != row_flip_vec.len() || row_idx64.is_empty() {
        return Err(PyValueError::new_err(
            "row_indices and row_flip length mismatch",
        ));
    }

    let depths: Vec<usize> = max_depth_grid
        .unwrap_or_else(|| vec![2, 3, 4])
        .into_iter()
        .filter(|&d| (1..=6).contains(&d))
        .collect();
    let lrs: Vec<f64> = lr_grid
        .unwrap_or_else(|| vec![0.03, 0.06])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .collect();
    let l2s: Vec<f64> = l2_grid
        .unwrap_or_else(|| vec![5.0, 20.0])
        .into_iter()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if depths.is_empty() || lrs.is_empty() || l2s.is_empty() {
        return Err(PyValueError::new_err(
            "GBDT tuning grids must be non-empty",
        ));
    }

    let pool = get_cached_pool(threads)?;
    let (
        yhat_tr,
        yhat_te,
        used_rows,
        used_imp,
        y_mean,
        best_n_trees,
        best_lr,
        best_max_depth,
        best_reg_lambda,
        best_r2,
        backend_tag,
    ) = py
        .detach(move || -> Result<_, String> {
            run_with_pool(&pool, || {
                let row_idx: Vec<usize> = row_idx64
                    .iter()
                    .map(|&v| {
                        if v < 0 {
                            Err(format!("negative row index: {v}"))
                        } else {
                            Ok(v as usize)
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                drop(row_idx64);
                let source = FarmcpuPackedSource::stream(&bed_prefix, n_samples_full)?;
                let m = row_idx.len();
                let n = tr.len();
                let mem_budget = resolve_gbdt_mem_budget_bytes(mem_budget_bytes)?;

                let y_mean = y_tr.iter().copied().sum::<f64>() / (n as f64);
                let folds = make_kfold_splits_gbdt(n, cv_folds, seed);
                let n_folds = folds.len();
                let k_rhs_expected = n_folds + 1;
                // Fix per-column candidate budget strictly BEFORE reading phenotypes
                let (k_per_col, _) = resolve_gbdt_per_col_screen_cap(
                    screen_k,
                    n,
                    m,
                    k_rhs_expected,
                    mem_budget,
                )?;
                let (rhs_mat, k_rhs) = build_fold_rhs_matrix(&y_tr, &folds, true);

                let gpu_ctx = Bed2BitGpuContext::maybe_for_workload(m, n_samples_full, k_rhs)
                    .ok()
                    .flatten();
                let mut diag = GbdtDiag::default();
                if let Some(ref gpu) = gpu_ctx {
                    diag.gpu_backend = Some(gpu.backend_tag().to_string());
                }
                check_gbdt_gpu_requirement(&diag)?;

                // 1. Single fused multi-RHS full-genome GPU/NPU 2-bit screening pass:
                // columns 0..n_folds screen strictly per inner training fold (zero leakage),
                // column n_folds screens on full training set for the final refit.
                let mut row_mean = Vec::new();
                let mut row_inv_sd = Vec::new();
                let grad_cols = scan_ztr_multi_rhs_and_stats_gbdt(
                    &source,
                    n_samples_full,
                    &row_idx,
                    &row_flip_vec,
                    &tr,
                    &rhs_mat,
                    k_rhs,
                    &mut row_mean,
                    &mut row_inv_sd,
                    true,
                    gpu_ctx.as_ref(),
                    &mut diag,
                )?;
                drop(row_mean);
                drop(rhs_mat);
                check_gbdt_gpu_requirement(&diag)?;

                let (union_local, all_pools) = build_multi_rhs_union_candidates(
                    &grad_cols,
                    &row_inv_sd,
                    k_per_col,
                    n,
                    m,
                    mem_budget,
                )?;
                drop(grad_cols);
                drop(row_inv_sd);
                if union_local.is_empty() {
                    return Ok((
                        vec![y_mean; n],
                        vec![y_mean; te.len()],
                        Vec::new(),
                        Vec::new(),
                        y_mean,
                        0usize,
                        lrs[0],
                        depths[0],
                        l2s[0],
                        0.0_f64,
                        diag.gpu_backend.unwrap_or_else(|| "cpu".to_string()),
                    ));
                }
                let fold_feat_pools = &all_pools[..n_folds];
                let full_feat_pool = &all_pools[n_folds];

                // 2. Pack deduplicated union once into compact 2-bit CPU buffer (GPU residency is
                // allocated per-fold on compact sliced matrices so GPU never scans unused SNPs)
                let union_cands = PackedCandidates2Bit::from_source(
                    &source,
                    &row_idx,
                    &row_flip_vec,
                    &union_local,
                    &tr,
                )?;
                drop(row_idx);
                drop(row_flip_vec);

                // 3. Zero-copy, leak-free inner CV tuning (each fold uses its own compact GPU matrix)
                let cv_budget = resolve_gbdt_cv_mem_budget_bytes(mem_budget);
                let eff_min_child = min_child_samples.max(2).min((n / 4).max(2));
                let tuned = run_gbdt_inner_cv(
                    &union_cands,
                    &y_tr,
                    &folds,
                    Some(fold_feat_pools),
                    &depths,
                    &lrs,
                    &l2s,
                    max_trees.max(1),
                    early_stopping_rounds,
                    eff_min_child,
                    subsample.clamp(0.1, 1.0),
                    colsample_bytree.clamp(0.05, 1.0),
                    seed,
                    cv_budget,
                    gpu_ctx.as_ref(),
                    &mut diag,
                )?;

                // 4. Final full-training fit on compact full-train screened matrix + GPU residency
                let cands = union_cands.slice_rows(full_feat_pool);
                drop(union_cands);
                let mut gpu_accel = gpu_ctx
                    .as_ref()
                    .map(|ctx| GpuHistAccelerator::new(Arc::clone(ctx), &cands, &mut diag));
                let all_tr: Vec<usize> = (0..n).collect();
                let final_params = GbdtParams {
                    n_trees: tuned.best_n_trees.max(1),
                    learning_rate: tuned.best_lr,
                    max_depth: tuned.best_max_depth,
                    reg_lambda: tuned.best_reg_lambda,
                    min_child_samples: eff_min_child,
                    min_split_gain: 1e-7,
                    subsample: subsample.clamp(0.1, 1.0),
                    colsample_bytree: colsample_bytree.clamp(0.05, 1.0),
                };
                let (trees, trees_used, _, y_mean_fit) = fit_gbdt_ensemble(
                    &cands,
                    &all_tr,
                    None,
                    None,
                    &y_tr,
                    final_params,
                    0,
                    seed.wrapping_add(0xABCD_EF01),
                    gpu_accel.as_mut(),
                    &mut diag,
                )?;
                drop(gpu_accel);
                check_gbdt_gpu_requirement(&diag)?;

                let mut yhat_tr = vec![y_mean_fit; n];
                for i in 0..n {
                    let mut p = y_mean_fit;
                    for tree in &trees {
                        p += tree.predict_cand_sample(&cands, i);
                    }
                    yhat_tr[i] = p;
                }

                // 5. Test prediction reading ONLY used split SNPs
                let (yhat_te, used_rows, used_imp) =
                    predict_gbdt_test_from_source(&source, &cands, &trees, y_mean_fit, &te)?;

                let backend_tag = diag.gpu_backend.clone().unwrap_or_else(|| "cpu".to_string());
                if env_truthy_gbdt("JX_GS_GBDT_DEBUG") || env_truthy_gbdt("JX_GS_DEBUG") {
                    eprintln!(
                        "[GS-GBDT-DEBUG] backend={} resident={} scans={} scan_gpu={} scan_cpu={} hist_gpu={} hist_cpu={} hist_fb={} screen_k={} best_trees={} used_snps={} lr={:.4} depth={} l2={:.2} cv_r2={:.4} cv_r={:.4}",
                        backend_tag,
                        diag.gpu_resident_used,
                        diag.scans,
                        diag.scan_gpu_slabs,
                        diag.scan_cpu_slabs,
                        diag.hist_gpu_calls,
                        diag.hist_cpu_calls,
                        diag.hist_gpu_fallbacks,
                        cands.k,
                        trees_used,
                        used_rows.len(),
                        tuned.best_lr,
                        tuned.best_max_depth,
                        tuned.best_reg_lambda,
                        tuned.best_r2,
                        tuned.best_pearson
                    );
                }

                Ok((
                    yhat_tr,
                    yhat_te,
                    used_rows,
                    used_imp,
                    y_mean_fit,
                    trees_used,
                    tuned.best_lr,
                    tuned.best_max_depth,
                    tuned.best_reg_lambda,
                    tuned.best_r2,
                    backend_tag,
                ))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(used_rows)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(used_imp)).into_bound(),
        y_mean,
        best_n_trees,
        best_lr,
        best_max_depth,
        best_reg_lambda,
        best_r2,
        backend_tag,
    ))
}

fn flatten_packed_gbdt_trees(
    trees: &[GbtTree],
    sel_local: &[usize],
    flips: &[bool],
) -> (
    Vec<i32>,
    Vec<u8>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<f64>,
    Vec<u8>,
) {
    let total_nodes: usize = trees.iter().map(|t| t.nodes.len()).sum();
    let mut tree_offsets = Vec::with_capacity(trees.len() + 1);
    let mut node_is_leaf = Vec::with_capacity(total_nodes);
    let mut node_feat = Vec::with_capacity(total_nodes);
    let mut node_left = Vec::with_capacity(total_nodes);
    let mut node_right = Vec::with_capacity(total_nodes);
    let mut node_value = Vec::with_capacity(total_nodes);
    let mut node_dosage_mask = Vec::with_capacity(total_nodes);

    tree_offsets.push(0i32);
    for tr in trees {
        for nd in &tr.nodes {
            node_is_leaf.push(u8::from(nd.is_leaf));
            if nd.is_leaf {
                node_feat.push(-1i32);
                node_left.push(0i32);
                node_right.push(0i32);
                node_value.push(nd.leaf_val);
                node_dosage_mask.push(0u8);
            } else {
                let active_idx = sel_local[nd.feat_idx] as i32;
                let flip = flips[nd.feat_idx];
                // Convert PLINK 2-bit left_mask into canonical dosage mask:
                // bit0=dosage0, bit1=dosage1, bit2=dosage2, bit3=missing.
                let code_d0 = if flip { 3u8 } else { 0u8 };
                let code_d1 = 2u8;
                let code_d2 = if flip { 0u8 } else { 3u8 };
                let code_miss = 1u8;
                let mut dmask = 0u8;
                if ((nd.left_mask >> code_d0) & 1) != 0 {
                    dmask |= 1 << 0;
                }
                if ((nd.left_mask >> code_d1) & 1) != 0 {
                    dmask |= 1 << 1;
                }
                if ((nd.left_mask >> code_d2) & 1) != 0 {
                    dmask |= 1 << 2;
                }
                if ((nd.left_mask >> code_miss) & 1) != 0 {
                    dmask |= 1 << 3;
                }
                node_feat.push(active_idx);
                node_left.push(nd.left as i32);
                node_right.push(nd.right as i32);
                node_value.push(0.0);
                node_dosage_mask.push(dmask);
            }
        }
        tree_offsets.push(node_is_leaf.len() as i32);
    }
    (
        tree_offsets,
        node_is_leaf,
        node_feat,
        node_left,
        node_right,
        node_value,
        node_dosage_mask,
    )
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    row_indices,
    row_flip,
    train_indices,
    test_indices,
    y_train,
    n_trees=150,
    learning_rate=0.05,
    max_depth=3,
    reg_lambda=10.0,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.5,
    screen_k=16384,
    seed=42,
    threads=0,
    mem_budget_bytes=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gs_gbdt_fit_export_bed_f64<'py>(
    py: Python<'py>,
    prefix: String,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    train_indices: PyReadonlyArray1<'py, i64>,
    test_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    n_trees: usize,
    learning_rate: f64,
    max_depth: usize,
    reg_lambda: f64,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    screen_k: usize,
    seed: u64,
    threads: usize,
    mem_budget_bytes: Option<usize>,
) -> PyResult<(
    (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        f64,
        usize,
        String,
    ),
    (
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<u8>>,
    ),
)> {
    let bed_prefix = normalize_plink_prefix_gbdt(&prefix);
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples_full == 0 {
        return Err(PyRuntimeError::new_err("no samples found in PLINK input"));
    }
    let tr = parse_index_vec_i64(
        train_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("train_indices must be contiguous int64"))?,
        n_samples_full,
        "train_indices",
    )?;
    let te = parse_index_vec_i64(
        test_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("test_indices must be contiguous int64"))?,
        n_samples_full,
        "test_indices",
    )?;
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?
        .to_vec();
    if tr.len() != y_tr.len() || tr.is_empty() {
        return Err(PyValueError::new_err(
            "GBDT fit requires non-empty y_train matching train_indices",
        ));
    }
    let row_idx64 = row_indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("row_indices must be contiguous int64"))?
        .to_vec();
    let row_flip_vec = match crate::stats_common::array_standard_slice(&row_flip) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip.as_array()),
    };
    if row_idx64.len() != row_flip_vec.len() || row_idx64.is_empty() {
        return Err(PyValueError::new_err(
            "row_indices and row_flip length mismatch",
        ));
    }

    let pool = get_cached_pool(threads)?;
    let (
        yhat_tr,
        yhat_te,
        used_active_rows,
        used_imp,
        y_mean_fit,
        trees_used,
        backend_tag,
        tree_offsets,
        node_is_leaf,
        node_feat,
        node_left,
        node_right,
        node_value,
        node_dosage_mask,
    ) = py
        .detach(move || -> Result<_, String> {
            run_with_pool(&pool, || {
                let row_idx: Vec<usize> = row_idx64
                    .iter()
                    .map(|&v| {
                        if v < 0 {
                            Err(format!("negative row index: {v}"))
                        } else {
                            Ok(v as usize)
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                drop(row_idx64);
                let source = FarmcpuPackedSource::stream(&bed_prefix, n_samples_full)?;
                let m = row_idx.len();
                let n = tr.len();
                let mem_budget = resolve_gbdt_mem_budget_bytes(mem_budget_bytes)?;
                let k_cap = resolve_gbdt_screen_cap(screen_k, n, m, mem_budget)?;

                let y_mean = y_tr.iter().copied().sum::<f64>() / (n as f64);
                let inv_n = 1.0 / (n.max(1) as f64);
                let y_c_f32: Vec<f32> =
                    y_tr.iter().map(|&v| ((v - y_mean) * inv_n) as f32).collect();

                let gpu_ctx = Bed2BitGpuContext::maybe_for_workload(m, n_samples_full, 1)
                    .ok()
                    .flatten();
                let mut diag = GbdtDiag::default();
                if let Some(ref gpu) = gpu_ctx {
                    diag.gpu_backend = Some(gpu.backend_tag().to_string());
                }
                check_gbdt_gpu_requirement(&diag)?;

                let mut row_mean = Vec::new();
                let mut row_inv_sd = Vec::new();
                let grad_cols = scan_ztr_multi_rhs_and_stats_gbdt(
                    &source,
                    n_samples_full,
                    &row_idx,
                    &row_flip_vec,
                    &tr,
                    &y_c_f32,
                    1,
                    &mut row_mean,
                    &mut row_inv_sd,
                    true,
                    gpu_ctx.as_ref(),
                    &mut diag,
                )?;
                let sel_local = select_top_k_candidates(&grad_cols[0], &row_inv_sd, k_cap);
                drop(grad_cols);
                drop(row_mean);
                drop(row_inv_sd);
                if sel_local.is_empty() {
                    return Ok((
                        vec![y_mean; n],
                        vec![y_mean; te.len()],
                        Vec::new(),
                        Vec::new(),
                        y_mean,
                        0usize,
                        diag.gpu_backend.unwrap_or_else(|| "cpu".to_string()),
                        vec![0i32],
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                    ));
                }

                let cands = PackedCandidates2Bit::from_source(
                    &source,
                    &row_idx,
                    &row_flip_vec,
                    &sel_local,
                    &tr,
                )?;
                drop(row_idx);
                drop(row_flip_vec);
                let mut gpu_accel = gpu_ctx
                    .as_ref()
                    .map(|ctx| GpuHistAccelerator::new(Arc::clone(ctx), &cands, &mut diag));

                let all_tr: Vec<usize> = (0..n).collect();
                let params = GbdtParams {
                    n_trees: n_trees.max(1),
                    learning_rate: learning_rate.clamp(1e-4, 1.0),
                    max_depth: max_depth.clamp(1, 6),
                    reg_lambda: reg_lambda.max(0.0),
                    min_child_samples: min_child_samples.max(2).min((n / 4).max(2)),
                    min_split_gain: 1e-7,
                    subsample: subsample.clamp(0.1, 1.0),
                    colsample_bytree: colsample_bytree.clamp(0.05, 1.0),
                };

                let (trees, trees_used, _, y_mean_fit) = fit_gbdt_ensemble(
                    &cands,
                    &all_tr,
                    None,
                    None,
                    &y_tr,
                    params,
                    0,
                    seed,
                    gpu_accel.as_mut(),
                    &mut diag,
                )?;
                check_gbdt_gpu_requirement(&diag)?;

                let mut yhat_tr = vec![y_mean_fit; n];
                for i in 0..n {
                    let mut p = y_mean_fit;
                    for tree in &trees {
                        p += tree.predict_cand_sample(&cands, i);
                    }
                    yhat_tr[i] = p;
                }

                let (yhat_te, _used_src_rows, _used_src_imp) =
                    predict_gbdt_test_from_source(&source, &cands, &trees, y_mean_fit, &te)?;

                // Summarize gain importance indexed by active marker index (0..m_active)
                let mut imp_map: std::collections::BTreeMap<usize, f64> =
                    std::collections::BTreeMap::new();
                for tr_tree in &trees {
                    for nd in &tr_tree.nodes {
                        if !nd.is_leaf && nd.gain > 0.0 {
                            *imp_map.entry(sel_local[nd.feat_idx]).or_insert(0.0) += nd.gain;
                        }
                    }
                }
                let mut used_active_rows = Vec::with_capacity(imp_map.len());
                let mut used_imp = Vec::with_capacity(imp_map.len());
                for (r, g) in imp_map {
                    used_active_rows.push(r as i64);
                    used_imp.push(g);
                }

                let (
                    tree_offsets,
                    node_is_leaf,
                    node_feat,
                    node_left,
                    node_right,
                    node_value,
                    node_dosage_mask,
                ) = flatten_packed_gbdt_trees(&trees, &sel_local, &cands.flips);

                let backend_tag = diag.gpu_backend.clone().unwrap_or_else(|| "cpu".to_string());
                Ok((
                    yhat_tr,
                    yhat_te,
                    used_active_rows,
                    used_imp,
                    y_mean_fit,
                    trees_used,
                    backend_tag,
                    tree_offsets,
                    node_is_leaf,
                    node_feat,
                    node_left,
                    node_right,
                    node_value,
                    node_dosage_mask,
                ))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        (
            PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(used_active_rows)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(used_imp)).into_bound(),
            y_mean_fit,
            trees_used,
            backend_tag,
        ),
        (
            PyArray1::from_owned_array(py, Array1::from_vec(tree_offsets)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_is_leaf)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_feat)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_left)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_right)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_value)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_dosage_mask)).into_bound(),
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_2bit_cands(k: usize, n: usize, seed: u64) -> PackedCandidates2Bit {
        let bps = (n + 3) / 4;
        let mut packed = vec![0u8; k * bps];
        let mut state = seed;
        for r in 0..k {
            for s in 0..n {
                let code = match (splitmix64(&mut state) % 10) as u8 {
                    0 => 1, // ~10% missing
                    1..=3 => 0,
                    4..=6 => 2,
                    _ => 3,
                };
                packed[r * bps + (s >> 2)] |= code << ((s & 3) << 1);
            }
        }
        let flips: Vec<bool> = (0..k).map(|i| i % 2 == 1).collect();
        PackedCandidates2Bit {
            k,
            n_tr: n,
            bps_tr: bps,
            packed_tr: packed,
            src_rows: (0..k).collect(),
            flips,
        }
    }

    #[inline]
    fn dosage_of(cands: &PackedCandidates2Bit, feat: usize, s: usize) -> f64 {
        let code = cands.get_code(feat, s);
        let flip = cands.flips[feat];
        match (code, flip) {
            (0, false) => 2.0,
            (0, true) => 0.0,
            (2, _) => 1.0,
            (3, false) => 0.0,
            (3, true) => 2.0,
            _ => 1.0, // missing -> mean dosage
        }
    }

    #[test]
    fn gbdt_4bin_split_handles_flip_and_missing_exact() {
        // Construct a SNP with flip=false: d0=code 3, d1=code 2, d2=code 0, NA=code 1
        // Make d0 and NA have negative gradient (-2.0), d1/d2 have positive (+2.0).
        let g = [20.0, -20.0, 20.0, -20.0]; // [c0(d2), c1(NA), c2(d1), c3(d0)]
        let c = [10.0, 10.0, 10.0, 10.0];
        let sp = eval_4bin_best_split(0, false, g, c, 0.0, 40.0, 1.0, 5.0, 0.0)
            .expect("should find exact split");
        // Optimal split must group d0 (code 3) + NA (code 1) to Left
        assert_eq!(sp.left_mask, (1u8 << 3) | (1u8 << 1));
        assert!((sp.left_g - (-40.0)).abs() < 1e-12);
        assert!((sp.left_c - 20.0).abs() < 1e-12);

        // Same test with flip=true: d0=code 0, d1=code 2, d2=code 3, NA=code 1
        let g_flip = [-20.0, -20.0, 20.0, 20.0];
        let sp_flip = eval_4bin_best_split(1, true, g_flip, c, 0.0, 40.0, 1.0, 5.0, 0.0)
            .expect("should find flipped split");
        assert_eq!(sp_flip.left_mask, (1u8 << 0) | (1u8 << 1));
        assert!((sp_flip.gain - sp.gain).abs() < 1e-12);
    }

    #[test]
    fn gbdt_recovers_nonlinear_epistasis_signal() {
        let n = 200usize;
        let k = 40usize;
        let cands = make_synthetic_2bit_cands(k, n, 12345);
        // Epistatic + additive phenotype: y = 2*x0 - 1.5*x1 + 3.0*(x0==2 && x2==2)
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let d0 = dosage_of(&cands, 0, i);
                let d1 = dosage_of(&cands, 1, i);
                let d2 = dosage_of(&cands, 2, i);
                let epi = if d0 >= 1.5 && d2 >= 1.5 { 3.0 } else { 0.0 };
                2.0 * d0 - 1.5 * d1 + epi
            })
            .collect();

        let tr: Vec<usize> = (0..150).collect();
        let va: Vec<usize> = (150..200).collect();
        let params = GbdtParams {
            n_trees: 120,
            learning_rate: 0.08,
            max_depth: 3,
            reg_lambda: 2.0,
            min_child_samples: 8,
            min_split_gain: 1e-7,
            subsample: 0.9,
            colsample_bytree: 0.8,
        };
        let mut diag = GbdtDiag::default();
        let (_trees, best_t, va_pred, _) =
            fit_gbdt_ensemble(&cands, &tr, Some(&va), None, &y, params, 25, 42, None, &mut diag)
                .expect("fit_gbdt_ensemble should succeed");
        let y_va: Vec<f64> = va.iter().map(|&i| y[i]).collect();
        let r = safe_pearson_f64(&y_va, &va_pred);
        assert!(best_t >= 5, "should grow multiple trees, got {best_t}");
        assert!(r > 0.85, "GBDT should recover epistatic signal, got r={r:.4}");
    }

    #[test]
    fn gbdt_gpu_histogram_matches_cpu_when_gpu_available() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };
        let n = 128usize;
        let k = 64usize;
        let cands = make_synthetic_2bit_cands(k, n, 999);
        let y: Vec<f64> = (0..n)
            .map(|i| 1.5 * dosage_of(&cands, 0, i) - 1.2 * dosage_of(&cands, 5, i))
            .collect();
        let tr: Vec<usize> = (0..n).collect();
        let params = GbdtParams {
            n_trees: 15,
            learning_rate: 0.1,
            max_depth: 3,
            reg_lambda: 5.0,
            min_child_samples: 8,
            min_split_gain: 1e-7,
            subsample: 1.0,
            colsample_bytree: 1.0,
        };

        let mut diag_cpu = GbdtDiag::default();
        let (trees_cpu, _, _, ym_cpu) =
            fit_gbdt_ensemble(&cands, &tr, None, None, &y, params, 0, 77, None, &mut diag_cpu)
                .expect("CPU fit");

        let _force_guard = crate::bed2bit_gpu::test_gpu_mode(Bed2BitGpuMode::Force);
        let mut diag_gpu = GbdtDiag::default();
        let mut accel = GpuHistAccelerator::new(ctx, &cands, &mut diag_gpu);
        let (trees_gpu, _, _, ym_gpu) = fit_gbdt_ensemble(
            &cands,
            &tr,
            None,
            None,
            &y,
            params,
            0,
            77,
            Some(&mut accel),
            &mut diag_gpu,
        )
        .expect("GPU fit");

        assert!(diag_gpu.hist_gpu_calls > 0, "GPU histogram must have executed");
        assert_eq!(diag_gpu.hist_gpu_fallbacks, 0, "Zero GPU fallbacks expected");
        let pred_cpu: Vec<f64> = (0..n)
            .map(|i| ym_cpu + trees_cpu.iter().map(|t| t.predict_cand_sample(&cands, i)).sum::<f64>())
            .collect();
        let pred_gpu: Vec<f64> = (0..n)
            .map(|i| ym_gpu + trees_gpu.iter().map(|t| t.predict_cand_sample(&cands, i)).sum::<f64>())
            .collect();
        let max_diff = pred_cpu
            .iter()
            .zip(pred_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-4,
            "GPU vs CPU GBDT predictions diverged: max_diff={max_diff:.3e}"
        );
    }

    #[test]
    fn gbdt_memory_budgets_reject_insufficient_limits() {
        // 500k samples -> bps_tr = 125,000 B/row; 256 MiB fits ~2,147 rows
        let cap_ok = resolve_gbdt_screen_cap(16_384, 500_000, 100_000, 256 * 1024 * 1024)
            .expect("256 MiB should fit > 2000 2-bit rows at 500k samples");
        assert!(cap_ok >= 2000 && cap_ok <= 2200);

        // 1 MiB budget at 500k samples cannot fit 64 rows -> must error cleanly
        let err = resolve_gbdt_screen_cap(16_384, 500_000, 100_000, 1024 * 1024);
        assert!(err.is_err(), "expected Err when budget cannot fit 64 rows");

        // Inner CV budget too small must error cleanly
        let cands = make_synthetic_2bit_cands(20, 60, 42);
        let y = vec![1.0_f64; 60];
        let folds = make_kfold_splits_gbdt(60, 3, 42);
        let mut diag = GbdtDiag::default();
        let cv_err = run_gbdt_inner_cv(
            &cands,
            &y,
            &folds,
            None,
            &[2],
            &[0.05],
            &[5.0],
            10,
            5,
            5,
            0.8,
            0.8,
            42,
            128, // 128 bytes: insufficient
            None,
            &mut diag,
        );
        assert!(cv_err.is_err(), "expected Err when CV budget is 128 bytes");
    }

    #[test]
    fn gbdt_inner_cv_fold_screening_has_no_null_leakage() {
        // Null phenotype independent of 1,500 random markers: fold-independent screening
        // must not inflate inner CV R^2 (unlike full-train pre-screening).
        let n = 120usize;
        let m = 1500usize;
        let cands = make_synthetic_2bit_cands(m, n, 2026);
        let mut r2_sum = 0.0_f64;
        let trials = 5usize;
        for trial in 0..trials {
            let mut st = 7777u64.wrapping_add((trial as u64) * 101);
            let y: Vec<f64> = (0..n)
                .map(|_| {
                    // Approximate Gaussian via sum of 6 uniforms
                    let mut s = 0.0_f64;
                    for _ in 0..6 {
                        s += ((splitmix64(&mut st) >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
                    }
                    s
                })
                .collect();
            let folds = make_kfold_splits_gbdt(n, 4, 42 + trial as u64);
            let (rhs_mat, k_rhs) = build_fold_rhs_matrix(&y, &folds, false);
            let mut grad_cols: Vec<Vec<f32>> = (0..k_rhs).map(|_| vec![0.0_f32; m]).collect();
            let row_inv_sd = vec![1.0_f32; m];
            for j in 0..m {
                for fi in 0..k_rhs {
                    let mut acc = 0.0_f64;
                    for i in 0..n {
                        let r = rhs_mat[i * k_rhs + fi] as f64;
                        if r != 0.0 {
                            acc += dosage_of(&cands, j, i) * r;
                        }
                    }
                    grad_cols[fi][j] = acc as f32;
                }
            }
            let fold_pools: Vec<Vec<usize>> = grad_cols
                .iter()
                .map(|g| select_top_k_candidates(g, &row_inv_sd, 32))
                .collect();
            let mut diag = GbdtDiag::default();
            let tuned = run_gbdt_inner_cv(
                &cands,
                &y,
                &folds,
                Some(&fold_pools),
                &[2],
                &[0.05],
                &[10.0],
                40,
                10,
                8,
                0.8,
                0.8,
                42,
                64 * 1024 * 1024,
                None,
                &mut diag,
            )
            .expect("inner CV should succeed");
            r2_sum += tuned.best_r2;
        }
        let mean_r2 = r2_sum / (trials as f64);
        assert!(
            mean_r2 < 0.08,
            "fold-independent screening should not leak null signal into inner CV R^2, got mean_r2={mean_r2:.4}"
        );
    }

    #[test]
    fn gbdt_strict_gpu_requirement_rejects_empty_or_cpu_run() {
        let diag_empty_cpu = GbdtDiag::default();
        assert!(
            check_gbdt_gpu_requirement_flag(&diag_empty_cpu, true).is_err(),
            "strict GPU mode must reject when gpu_backend is None (e.g. monomorphic/CPU-forced)"
        );
        let diag_ok = GbdtDiag {
            gpu_backend: Some("metal".to_string()),
            ..GbdtDiag::default()
        };
        assert!(check_gbdt_gpu_requirement_flag(&diag_ok, true).is_ok());
    }

    #[test]
    fn gbdt_low_memory_fold_candidates_invariant_to_val_phenotype() {
        // Under a tight memory budget (max_union_rows = 80 < m = 1000), replacing fold 0's
        // validation phenotypes must NOT change fold 0's candidate count or exact marker set.
        let n = 120usize;
        let m = 1000usize;
        let cands = make_synthetic_2bit_cands(m, n, 31415);
        let folds = make_kfold_splits_gbdt(n, 5, 42);
        let row_inv_sd = vec![1.0_f32; m];
        let bps_tr = (n + 3) / 4;
        let row_bytes = bps_tr + 48;
        let tight_budget = 80 * row_bytes;

        let mut st = 123456u64;
        let y_base: Vec<f64> = (0..n)
            .map(|_| ((splitmix64(&mut st) >> 11) as f64) / ((1u64 << 53) as f64) - 0.5)
            .collect();

        let compute_fold0_markers = |y: &[f64]| -> (Vec<usize>, usize) {
            let (rhs_mat, k_rhs) = build_fold_rhs_matrix(y, &folds, true);
            let mut grad_cols: Vec<Vec<f32>> = (0..k_rhs).map(|_| vec![0.0_f32; m]).collect();
            for j in 0..m {
                for c in 0..k_rhs {
                    let mut acc = 0.0_f64;
                    for i in 0..n {
                        let r = rhs_mat[i * k_rhs + c] as f64;
                        if r != 0.0 {
                            acc += dosage_of(&cands, j, i) * r;
                        }
                    }
                    grad_cols[c][j] = acc as f32;
                }
            }
            let (union_local, pools) = build_multi_rhs_union_candidates(
                &grad_cols,
                &row_inv_sd,
                64,
                n,
                m,
                tight_budget,
            )
            .expect("tight budget with 80 rows should succeed");
            assert!(union_local.len() <= 80);
            let fold0_markers: Vec<usize> = pools[0].iter().map(|&p| union_local[p]).collect();
            (fold0_markers, union_local.len())
        };

        let (base_f0, _) = compute_fold0_markers(&y_base);
        assert_eq!(base_f0.len(), 80 / 6);
        for trial in 1..=5 {
            let mut y_mod = y_base.clone();
            let mut st_t = 99999u64.wrapping_add(trial * 7919);
            for &va_i in &folds[0].1 {
                y_mod[va_i] = ((splitmix64(&mut st_t) >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            }
            let (mod_f0, _) = compute_fold0_markers(&y_mod);
            assert_eq!(
                mod_f0, base_f0,
                "fold 0 candidate set changed on trial {trial} when only fold 0 val phenotypes changed"
            );
        }
    }
}
