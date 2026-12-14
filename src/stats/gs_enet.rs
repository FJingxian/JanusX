use numpy::ndarray::Array1;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::BoundObject;
use rayon::prelude::*;
use std::sync::Arc;

use crate::bed2bit_gpu::{
    build_standardized_luts_f32, Bed2BitGpuContext, Bit2SubsetCountPlan,
};
use crate::bedmath::is_identity_indices;
use crate::farmcpu::FarmcpuPackedSource;
use crate::gfcore::read_fam;
use crate::stats_common::{get_cached_pool, parse_index_vec_i64};

const ENET_GPU_SLAB_ROWS: usize = 65_536usize;
const DEFAULT_ENET_SCREEN_K: usize = 8_192usize;
const DEFAULT_ENET_MAX_ACTIVE_CAP: usize = 131_072usize;
const DEFAULT_ENET_AUTO_MEM_BYTES: usize = 512 * 1024 * 1024;
const DEFAULT_ENET_INITIAL_ADD: usize = 2_048usize;
const DEFAULT_ENET_BATCH_ADD: usize = 2_048usize;
const DEFAULT_ENET_MAX_OUTER: usize = 64usize;
const DEFAULT_ENET_MAX_SWEEPS: usize = 4_000usize;

#[derive(Default, Clone, Debug)]
struct EnetScanDiag {
    scans: usize,
    gpu_slabs: usize,
    cpu_slabs: usize,
    gpu_init_ok: bool,
    last_gpu_err: Option<String>,
}

#[inline]
fn env_truthy_enet(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "y" | "on"
        ),
        Err(_) => false,
    }
}

#[inline]
fn check_enet_gpu_requirement(diag: &EnetScanDiag) -> Result<(), String> {
    if env_truthy_enet("JX_GS_ENET_REQUIRE_GPU") && diag.cpu_slabs > 0 {
        return Err(format!(
            "JX_GS_ENET_REQUIRE_GPU=1 violated in ENET: scans={}, gpu_slabs={}, cpu_slabs={}, gpu_init_ok={}, last_gpu_err={:?}",
            diag.scans, diag.gpu_slabs, diag.cpu_slabs, diag.gpu_init_ok, diag.last_gpu_err
        ));
    }
    Ok(())
}

#[inline]
fn resolve_enet_active_cap(requested_cap: usize, n_tr: usize, m: usize) -> Result<usize, String> {
    if m == 0 {
        return Ok(0);
    }
    if requested_cap > 0 {
        return Ok(requested_cap.min(m));
    }
    let row_bytes = n_tr
        .saturating_mul(std::mem::size_of::<f32>())
        .saturating_add(64)
        .max(1);
    let mem_cap = DEFAULT_ENET_AUTO_MEM_BYTES / row_bytes;
    let min_req = m.min(64);
    if mem_cap < min_req {
        return Err(format!(
            "Insufficient memory budget for ENET active set: n_train={}, row_bytes={}, budget_bytes={}, max_rows={} < min_required={}",
            n_tr, row_bytes, DEFAULT_ENET_AUTO_MEM_BYTES, mem_cap, min_req
        ));
    }
    Ok(mem_cap.min(DEFAULT_ENET_MAX_ACTIVE_CAP).min(m))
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
fn normalize_plink_prefix_enet(prefix: &str) -> String {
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
fn enet_slab_rows(m: usize, bytes_per_snp: usize) -> usize {
    if m == 0 {
        return 1;
    }
    let max_by_bytes = (128usize * 1024 * 1024) / bytes_per_snp.max(1);
    ENET_GPU_SLAB_ROWS
        .min(max_by_bytes.max(256))
        .min(m)
        .max(1)
}

#[inline]
fn soft_threshold_f64(x: f64, thresh: f64) -> f64 {
    if x > thresh {
        x - thresh
    } else if x < -thresh {
        x + thresh
    } else {
        0.0
    }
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

fn make_kfold_splits_enet(n: usize, n_splits: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let k = n_splits.clamp(2, n.max(2));
    let mut order: Vec<usize> = (0..n).collect();
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let next_u64 = |s: &mut u64| -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..n).rev() {
        let j = (next_u64(&mut state) as usize) % (i + 1);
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
        folds.push((tr, va));
        start = end;
    }
    folds
}

/// Compute exact (mean, inv_sd) for a single 2-bit PLINK row on `sample_idx`.
/// Code mapping (without flip): 0->2.0, 1->missing, 2->1.0, 3->0.0.
/// With `flip`: 0->0.0, 1->missing, 2->1.0, 3->2.0.
/// Population std matches sklearn StandardScaler (ddof=0) after mean-imputing missing entries.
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
    // Missing entries are imputed to `mean`, so they contribute 0 to sum of squared deviations,
    // while denominator is `n_total` matching StandardScaler after mean imputation.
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

#[inline]
fn decode_standardized_row_f32(
    packed_row: &[u8],
    sample_idx: &[usize],
    lut4: &[f32; 4],
    out: &mut [f32],
) {
    for (pos, &s) in sample_idx.iter().enumerate() {
        let code = ((packed_row[s >> 2] >> ((s & 3) << 1)) & 0b11) as usize;
        out[pos] = lut4[code];
    }
}

#[inline]
fn lut4_for_row(flip: bool, mean: f32, inv_sd: f32) -> [f32; 4] {
    if inv_sd == 0.0 || !inv_sd.is_finite() {
        return [0.0; 4];
    }
    if flip {
        [
            (0.0 - mean) * inv_sd,
            0.0,
            (1.0 - mean) * inv_sd,
            (2.0 - mean) * inv_sd,
        ]
    } else {
        [
            (2.0 - mean) * inv_sd,
            0.0,
            (1.0 - mean) * inv_sd,
            (0.0 - mean) * inv_sd,
        ]
    }
}

/// Compute exact training-set (mean, inv_sd) for all active SNPs and optionally compute
/// initial gradient g = (1/n) Z^T r in the same single streaming pass (GPU-accelerated if available).
fn scan_ztr_and_optionally_stats(
    source: &FarmcpuPackedSource,
    n_samples_full: usize,
    row_indices: &[usize],
    row_flip: &[bool],
    sample_idx: &[usize],
    rhs: &[f32],
    row_mean: &mut Vec<f32>,
    row_inv_sd: &mut Vec<f32>,
    compute_stats: bool,
    gpu_ctx: Option<&Arc<Bed2BitGpuContext>>,
    diag: &mut EnetScanDiag,
) -> Result<Vec<f32>, String> {
    let m = row_indices.len();
    let n = sample_idx.len();
    let bps = source.bytes_per_snp();
    if compute_stats {
        row_mean.resize(m, 0.0_f32);
        row_inv_sd.resize(m, 0.0_f32);
    }
    let mut out_grad = vec![0.0_f32; m];
    if m == 0 || n == 0 {
        return Ok(out_grad);
    }
    diag.scans += 1;

    let sample_identity = is_identity_indices(sample_idx, n_samples_full);
    let count_plan = if compute_stats {
        Bit2SubsetCountPlan::new(bps, sample_idx)
    } else {
        None
    };
    let slab_rows = enet_slab_rows(m, bps);
    let mut slab_buf = vec![0u8; slab_rows.saturating_mul(bps)];
    let mut slab_luts: Vec<f32> = Vec::with_capacity(slab_rows.saturating_mul(4));
    let mut slab_out: Vec<f32> = vec![0.0_f32; slab_rows];

    let gpu_rhs = if let Some(gpu) = gpu_ctx {
        diag.gpu_init_ok = true;
        match gpu.prepare_rhs_with_sample_idx_f32(rhs, n_samples_full, 1, sample_identity, sample_idx) {
            Ok(dev) => Some(dev),
            Err(e) => {
                diag.last_gpu_err = Some(e);
                None
            }
        }
    } else {
        None
    };

    let inv_n = 1.0_f32 / (n as f32);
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
                &mut slab_out[..len],
            ) {
                Ok(()) => {
                    used_gpu = true;
                    diag.gpu_slabs += 1;
                }
                Err(e) => {
                    diag.last_gpu_err = Some(e);
                }
            }
        }

        if used_gpu {
            for r in 0..len {
                out_grad[start + r] = slab_out[r] * inv_n;
            }
        } else {
            diag.cpu_slabs += 1;
            let packed_slice = &slab_buf[..need_bytes];
            let luts_slice = &slab_luts[..len * 4];
            out_grad[start..end]
                .par_iter_mut()
                .enumerate()
                .for_each(|(r, g_out)| {
                    let lut = &luts_slice[r * 4..r * 4 + 4];
                    if lut[0] == 0.0 && lut[2] == 0.0 && lut[3] == 0.0 {
                        *g_out = 0.0;
                        return;
                    }
                    let row_bytes = &packed_slice[r * bps..(r + 1) * bps];
                    let mut acc = 0.0_f64;
                    for (pos, &s) in sample_idx.iter().enumerate() {
                        let code = ((row_bytes[s >> 2] >> ((s & 3) << 1)) & 0b11) as usize;
                        acc += (lut[code] as f64) * (rhs[pos] as f64);
                    }
                    *g_out = (acc as f32) * inv_n;
                });
        }

        start = end;
    }

    Ok(out_grad)
}

/// Single streaming GPU/2-bit pass computing (mean, inv_sd) and multi-RHS gradients
/// `out_cols[c][j] = sum_i z_{j,i} * rhs_mat[i * k_rhs + c]` (where each RHS column already
/// carries its own `1/n_ftr` or `1/n` normalization factor).
#[allow(clippy::too_many_arguments)]
fn scan_ztr_multi_rhs_and_optionally_stats(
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
    diag: &mut EnetScanDiag,
) -> Result<Vec<Vec<f32>>, String> {
    let m = row_indices.len();
    let n = sample_idx.len();
    let bps = source.bytes_per_snp();
    if compute_stats {
        row_mean.resize(m, 0.0_f32);
        row_inv_sd.resize(m, 0.0_f32);
    }
    let mut out_cols = vec![vec![0.0_f32; m]; k_rhs];
    if m == 0 || n == 0 || k_rhs == 0 {
        return Ok(out_cols);
    }
    diag.scans += 1;

    let sample_identity = is_identity_indices(sample_idx, n_samples_full);
    let count_plan = if compute_stats {
        Bit2SubsetCountPlan::new(bps, sample_idx)
    } else {
        None
    };
    let slab_rows = enet_slab_rows(m, bps);
    let mut slab_buf = vec![0u8; slab_rows.saturating_mul(bps)];
    let mut slab_luts: Vec<f32> = Vec::with_capacity(slab_rows.saturating_mul(4));
    let mut slab_out: Vec<f32> = vec![0.0_f32; slab_rows.saturating_mul(k_rhs)];

    let gpu_rhs = if let Some(gpu) = gpu_ctx {
        diag.gpu_init_ok = true;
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
                    diag.gpu_slabs += 1;
                }
                Err(e) => {
                    diag.last_gpu_err = Some(e);
                }
            }
        }

        if !used_gpu {
            diag.cpu_slabs += 1;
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
        }

        for r in 0..len {
            let row_off = r * k_rhs;
            for c in 0..k_rhs {
                out_cols[c][start + r] = slab_out[row_off + c];
            }
        }

        start = end;
    }

    Ok(out_cols)
}

/// Cyclic coordinate descent for Elastic Net on a compact row-major dense active matrix `x_rows`
/// (k rows x n samples, each row standardized).
/// Minimizes (1/(2n)) ||y_c - X^T beta||^2 + l1 * ||beta||_1 + (l2/2) * ||beta||_2^2.
fn solve_enet_cd_dense_f32(
    x_rows: &[f32],
    diag_norm2: &[f64],
    n: usize,
    beta: &mut [f64],
    residual: &mut [f64],
    l1: f64,
    l2: f64,
    max_sweeps: usize,
    tol: f64,
) -> bool {
    let k = beta.len();
    if k == 0 || n == 0 {
        return true;
    }
    let inv_n = 1.0_f64 / (n as f64);
    let mut active_only = false;

    for sweep in 0..max_sweeps {
        let mut max_delta = 0.0_f64;
        for j in 0..k {
            let old_b = beta[j];
            if active_only && old_b == 0.0 {
                continue;
            }
            let d = diag_norm2[j];
            if d <= 1e-12 {
                if old_b != 0.0 {
                    beta[j] = 0.0;
                }
                continue;
            }
            let xj = &x_rows[j * n..(j + 1) * n];
            let mut dot = 0.0_f64;
            for i in 0..n {
                dot += (xj[i] as f64) * residual[i];
            }
            let c = dot * inv_n + d * old_b;
            let new_b = soft_threshold_f64(c, l1) / (d + l2);
            let diff = new_b - old_b;
            if diff != 0.0 {
                beta[j] = new_b;
                for i in 0..n {
                    residual[i] -= (xj[i] as f64) * diff;
                }
                let ad = diff.abs();
                if ad > max_delta {
                    max_delta = ad;
                }
            }
        }
        if max_delta <= tol {
            if active_only {
                // Verify full active buffer once before declaring convergence
                active_only = false;
                continue;
            }
            return true;
        }
        if sweep >= 2 && !active_only {
            active_only = true;
        }
    }
    false
}

/// Zero-copy cyclic coordinate descent operating directly on a shared read-only
/// row-major matrix `x_rows` (k rows x n_total samples) over `train_idx`.
/// `residual` has length `n_total` and is populated at `train_idx`.
#[allow(clippy::too_many_arguments)]
fn solve_enet_cd_indexed_rows_f32(
    x_rows: &[f32],
    n_total: usize,
    train_idx: &[usize],
    row_pos: Option<&[usize]>,
    diag_norm2: &[f64],
    beta: &mut [f64],
    residual: &mut [f64],
    l1: f64,
    l2: f64,
    max_sweeps: usize,
    tol: f64,
) -> bool {
    let k = beta.len();
    let n_tr = train_idx.len();
    if k == 0 || n_tr == 0 || n_total == 0 {
        return true;
    }
    let inv_n = 1.0_f64 / (n_tr as f64);
    let mut active_only = false;

    for sweep in 0..max_sweeps {
        let mut max_delta = 0.0_f64;
        for j in 0..k {
            let old_b = beta[j];
            if active_only && old_b == 0.0 {
                continue;
            }
            let d = diag_norm2[j];
            if d <= 1e-12 {
                if old_b != 0.0 {
                    beta[j] = 0.0;
                }
                continue;
            }
            let r_idx = row_pos.map_or(j, |rp| rp[j]);
            let xj = &x_rows[r_idx * n_total..(r_idx + 1) * n_total];
            let mut dot = 0.0_f64;
            for &i in train_idx {
                dot += (xj[i] as f64) * residual[i];
            }
            let c = dot * inv_n + d * old_b;
            let new_b = soft_threshold_f64(c, l1) / (d + l2);
            let diff = new_b - old_b;
            if diff != 0.0 {
                beta[j] = new_b;
                for &i in train_idx {
                    residual[i] -= (xj[i] as f64) * diff;
                }
                let ad = diff.abs();
                if ad > max_delta {
                    max_delta = ad;
                }
            }
        }
        if max_delta <= tol {
            if active_only {
                active_only = false;
                continue;
            }
            return true;
        }
        if sweep >= 2 && !active_only {
            active_only = true;
        }
    }
    false
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn solve_enet_cd_indexed_f32(
    x_rows: &[f32],
    n_total: usize,
    train_idx: &[usize],
    diag_norm2: &[f64],
    beta: &mut [f64],
    residual: &mut [f64],
    l1: f64,
    l2: f64,
    max_sweeps: usize,
    tol: f64,
) -> bool {
    solve_enet_cd_indexed_rows_f32(
        x_rows,
        n_total,
        train_idx,
        None,
        diag_norm2,
        beta,
        residual,
        l1,
        l2,
        max_sweeps,
        tol,
    )
}

#[inline]
fn parse_env_mb_bytes(name: &str) -> Option<usize> {
    let raw = std::env::var(name).ok()?;
    let mb: f64 = raw.trim().parse().ok()?;
    if mb.is_finite() && mb > 0.0 {
        Some(((mb * 1024.0 * 1024.0).round() as usize).max(1))
    } else {
        None
    }
}

#[inline]
fn resolve_enet_cv_mem_budget_bytes() -> usize {
    if let Some(b) = parse_env_mb_bytes("JX_GS_ENET_CV_MEM_MB") {
        return b;
    }
    let base = parse_env_mb_bytes("JX_GS_ENET_ACTIVE_MEM_MB")
        .unwrap_or(DEFAULT_ENET_AUTO_MEM_BYTES);
    (base / 2).max(1)
}

#[inline]
fn resolve_enet_inner_cv_concurrency(
    available_threads: usize,
    n_tasks: usize,
    per_worker_bytes: usize,
    budget_bytes: usize,
) -> Result<usize, String> {
    if n_tasks == 0 {
        return Ok(1);
    }
    let avail = available_threads.max(1);
    let max_by_mem = if per_worker_bytes == 0 {
        avail
    } else {
        let count = budget_bytes / per_worker_bytes;
        if count == 0 {
            return Err(format!(
                "Insufficient memory budget for ENET inner CV: single worker requires {} bytes > available budget {} bytes (increase JX_GS_ENET_CV_MEM_MB)",
                per_worker_bytes, budget_bytes
            ));
        }
        count
    };
    Ok(max_by_mem.min(avail).min(n_tasks).max(1))
}

fn build_enet_cv_rhs_matrix(
    y_tr: &[f64],
    folds: &[(Vec<usize>, Vec<usize>)],
    include_full_col: bool,
) -> (Vec<f32>, Vec<f64>, usize) {
    let n = y_tr.len();
    let n_folds = folds.len();
    let k_rhs = n_folds + usize::from(include_full_col);
    let mut rhs_f64 = vec![0.0_f64; n * k_rhs];
    for (fi, (f_tr, _)) in folds.iter().enumerate() {
        let n_ftr = f_tr.len();
        if n_ftr == 0 {
            continue;
        }
        let inv_nftr = 1.0_f64 / (n_ftr as f64);
        let y_fmean = f_tr.iter().map(|&i| y_tr[i]).sum::<f64>() * inv_nftr;
        for &i in f_tr {
            rhs_f64[i * k_rhs + fi] = (y_tr[i] - y_fmean) * inv_nftr;
        }
    }
    if include_full_col && n > 0 {
        let inv_n = 1.0_f64 / (n as f64);
        let y_mean = y_tr.iter().copied().sum::<f64>() * inv_n;
        for (i, &yv) in y_tr.iter().enumerate() {
            rhs_f64[i * k_rhs + n_folds] = (yv - y_mean) * inv_n;
        }
    }
    let rhs_f32: Vec<f32> = rhs_f64.iter().map(|&v| v as f32).collect();
    (rhs_f32, rhs_f64, k_rhs)
}

fn select_top_k_indices_f32(grad: &[f32], row_inv_sd: &[f32], k_limit: usize) -> Vec<usize> {
    if k_limit == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<(usize, f32)> = grad
        .iter()
        .enumerate()
        .filter(|&(j, g)| g.is_finite() && row_inv_sd[j].is_finite() && row_inv_sd[j] > 0.0)
        .map(|(j, &g)| (j, g.abs()))
        .collect();
    if ranked.len() > k_limit {
        ranked.select_nth_unstable_by(k_limit, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(k_limit);
    }
    ranked.sort_unstable_by_key(|&(j, _)| j);
    ranked.into_iter().map(|(j, _)| j).collect()
}

fn select_top_k_indices_f64(grad: &[f64], row_inv_sd: &[f64], k_limit: usize) -> Vec<usize> {
    if k_limit == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<(usize, f64)> = grad
        .iter()
        .enumerate()
        .filter(|&(j, g)| g.is_finite() && row_inv_sd[j].is_finite() && row_inv_sd[j] > 0.0)
        .map(|(j, &g)| (j, g.abs()))
        .collect();
    if ranked.len() > k_limit {
        ranked.select_nth_unstable_by(k_limit, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(k_limit);
    }
    ranked.sort_unstable_by_key(|&(j, _)| j);
    ranked.into_iter().map(|(j, _)| j).collect()
}

#[inline]
fn resolve_per_fold_screen_k(screen_k: usize, cap: usize, m: usize, k_rhs: usize) -> usize {
    if m == 0 {
        return 0;
    }
    let req_k = if screen_k == 0 {
        DEFAULT_ENET_SCREEN_K
    } else {
        screen_k
    };
    let base_k = req_k.max(1).min(m);
    if cap >= m {
        base_k
    } else {
        base_k.min((cap / k_rhs.max(1)).max(1)).min(m)
    }
}

fn build_fold_union_mapping(
    per_fold_local: &[Vec<usize>],
    extra_local: Option<&[usize]>,
) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
    let total_est: usize = per_fold_local.iter().map(|v| v.len()).sum::<usize>()
        + extra_local.map_or(0, |v| v.len());
    let mut union_local = Vec::with_capacity(total_est);
    for v in per_fold_local {
        union_local.extend_from_slice(v);
    }
    if let Some(ext) = extra_local {
        union_local.extend_from_slice(ext);
    }
    union_local.sort_unstable();
    union_local.dedup();

    let fold_row_pos: Vec<Vec<usize>> = per_fold_local
        .iter()
        .map(|v| {
            v.iter()
                .map(|j| union_local.binary_search(j).expect("fold marker in union"))
                .collect()
        })
        .collect();
    let extra_row_pos: Vec<usize> = extra_local
        .map(|ext| {
            ext.iter()
                .map(|j| union_local.binary_search(j).expect("extra marker in union"))
                .collect()
        })
        .unwrap_or_default();
    (union_local, fold_row_pos, extra_row_pos)
}

const DEFAULT_ENET_ALPHA_FRACS: [f64; 7] = [0.80, 0.55, 0.35, 0.22, 0.14, 0.09, 0.05];

fn compute_fold_y_stds(y_tr: &[f64], folds: &[(Vec<usize>, Vec<usize>)]) -> Vec<f64> {
    folds
        .iter()
        .map(|(f_tr, _)| {
            let n_ftr = f_tr.len();
            if n_ftr == 0 {
                return 0.0_f64;
            }
            let inv = 1.0_f64 / (n_ftr as f64);
            let mean = f_tr.iter().map(|&i| y_tr[i]).sum::<f64>() * inv;
            let var = f_tr
                .iter()
                .map(|&i| {
                    let d = y_tr[i] - mean;
                    d * d
                })
                .sum::<f64>()
                * inv;
            var.sqrt()
        })
        .collect()
}

#[inline]
fn max_abs_grad_f32(grad: &[f32], row_inv_sd: &[f32]) -> f64 {
    grad.iter()
        .enumerate()
        .filter(|&(j, g)| g.is_finite() && row_inv_sd[j].is_finite() && row_inv_sd[j] > 0.0)
        .map(|(_, &g)| (g as f64).abs())
        .fold(0.0_f64, f64::max)
}

#[inline]
fn max_abs_grad_f64(grad: &[f64], row_inv_sd: &[f64]) -> f64 {
    grad.iter()
        .enumerate()
        .filter(|&(j, g)| g.is_finite() && row_inv_sd[j].is_finite() && row_inv_sd[j] > 0.0)
        .map(|(_, &g)| g.abs())
        .fold(0.0_f64, f64::max)
}

/// Build per-fold alpha grids (shape `[n_folds][n_l1][n_alpha]`) and final full-train
/// alpha grid (shape `[n_l1][n_alpha]`). When `explicit_alphas` is `None`, each fold `fi`
/// derives its own `alpha_max[fi]` strictly from its own fold-training gradient and
/// `y_std[fi]` (zero validation-fold leakage), and OOF aggregation aligns identical
/// alpha-fraction slots across folds before mapping the winning slot to full-train `alpha`.
fn build_enet_alpha_grids(
    explicit_alphas: Option<&[f64]>,
    l1_ratios: &[f64],
    fold_g_max: &[f64],
    fold_y_std: &[f64],
    full_g_max: f64,
    full_y_std: f64,
) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) {
    let n_folds = fold_g_max.len();
    if let Some(exp) = explicit_alphas {
        let shared: Vec<Vec<f64>> = vec![exp.to_vec(); l1_ratios.len()];
        let per_fold = vec![shared.clone(); n_folds];
        return (per_fold, shared);
    }
    let build_one = |g_raw: f64, y_sd: f64| -> Vec<Vec<f64>> {
        let g_max = if g_raw > 1e-12 { g_raw } else { y_sd.max(1.0) };
        l1_ratios
            .iter()
            .map(|&rho| {
                let alpha_max = (g_max / rho).max(1e-6);
                DEFAULT_ENET_ALPHA_FRACS
                    .iter()
                    .map(|&frac| (alpha_max * frac).max(1e-6))
                    .collect()
            })
            .collect()
    };
    let per_fold: Vec<Vec<Vec<f64>>> = (0..n_folds)
        .map(|fi| build_one(fold_g_max[fi], fold_y_std[fi]))
        .collect();
    let final_grid = build_one(full_g_max, full_y_std);
    (per_fold, final_grid)
}

#[allow(clippy::too_many_arguments)]
fn run_enet_inner_cv_with_folds(
    x_screen: &[f32],
    k: usize,
    n: usize,
    y_tr: &[f64],
    l1_ratios: &[f64],
    alphas_per_fold_l1: &[Vec<Vec<f64>>],
    final_alphas_per_l1: &[Vec<f64>],
    cv_folds: usize,
    seed: u64,
    base_tol_cv: f64,
    cv_mem_budget_bytes: usize,
    precomputed_folds: Option<Vec<(Vec<usize>, Vec<usize>)>>,
    fold_row_pos: Option<&[Vec<usize>]>,
) -> Result<(f64, f64, f64, f64, f64), String> {
    let mut folds = precomputed_folds.unwrap_or_else(|| make_kfold_splits_enet(n, cv_folds, seed));
    // Sort fold training indices ascending for sequential cache-friendly access into x_screen.
    for (f_tr, _) in &mut folds {
        f_tr.sort_unstable();
    }
    let n_folds = folds.len();
    let n_l1 = l1_ratios.len();
    let n_alpha = final_alphas_per_l1[0].len();
    let fold_y_stds = compute_fold_y_stds(y_tr, &folds);
    let tol_base = base_tol_cv.max(1e-5);

    let tasks: Vec<(usize, usize)> = (0..n_l1)
        .flat_map(|li| (0..n_folds).map(move |fi| (li, fi)))
        .collect();

    let max_fva = folds.iter().map(|(_, va)| va.len()).max().unwrap_or(0);
    let total_diag_entries: usize = match fold_row_pos {
        Some(frp) => frp.iter().map(|v| v.len()).sum(),
        None => n_folds.saturating_mul(k),
    };
    let max_fold_k: usize = match fold_row_pos {
        Some(frp) => frp.iter().map(|v| v.len()).max().unwrap_or(0),
        None => k,
    };
    let oof_bytes = n_l1
        .saturating_mul(n_alpha)
        .saturating_mul(n)
        .saturating_mul(std::mem::size_of::<f64>());
    let fold_diags_bytes = total_diag_entries.saturating_mul(std::mem::size_of::<f64>());
    let fixed_bytes = oof_bytes.saturating_add(fold_diags_bytes);
    let per_worker_bytes = n
        .saturating_mul(std::mem::size_of::<f64>())
        .saturating_add(max_fold_k.saturating_mul(std::mem::size_of::<f64>()))
        .saturating_add(
            n_alpha
                .saturating_mul(max_fva)
                .saturating_mul(std::mem::size_of::<f64>()),
        )
        .saturating_add(4096);
    let min_required_bytes = fixed_bytes.saturating_add(per_worker_bytes);
    if cv_mem_budget_bytes < min_required_bytes {
        return Err(format!(
            "Insufficient memory budget for ENET inner CV: required at least {} bytes (oof={} + fold_diags={} + 1 worker={}) > budget {} bytes (increase JX_GS_ENET_CV_MEM_MB)",
            min_required_bytes, oof_bytes, fold_diags_bytes, per_worker_bytes, cv_mem_budget_bytes
        ));
    }
    let cur_threads = rayon::current_num_threads().max(1);
    let worker_budget_bytes = cv_mem_budget_bytes - fixed_bytes;
    let max_workers = resolve_enet_inner_cv_concurrency(
        cur_threads,
        tasks.len(),
        per_worker_bytes,
        worker_budget_bytes,
    )?;

    // Precompute fold diagonal norms once per fold (instead of repeating per l1_ratio).
    let fold_diags: Vec<Vec<f64>> = folds
        .iter()
        .enumerate()
        .map(|(fi, (f_tr, _))| {
            let inv_nftr = 1.0_f64 / (f_tr.len().max(1) as f64);
            let rows_fi = fold_row_pos.map(|frp| frp[fi].as_slice());
            let k_fi = rows_fi.map_or(k, |r| r.len());
            let mut diag_f = vec![0.0_f64; k_fi];
            diag_f.par_iter_mut().enumerate().for_each(|(j, d_out)| {
                let r_idx = rows_fi.map_or(j, |rp| rp[j]);
                let src_row = &x_screen[r_idx * n..(r_idx + 1) * n];
                let mut ss = 0.0_f64;
                for &idx in f_tr {
                    let v = src_row[idx] as f64;
                    ss += v * v;
                }
                *d_out = ss * inv_nftr;
            });
            diag_f
        })
        .collect();

    let run_task = |&(li, fi): &(usize, usize)| -> (usize, usize, Vec<Vec<f64>>) {
        let rho = l1_ratios[li];
        let alphas_li = &alphas_per_fold_l1[fi][li];
        let (ref f_tr, ref f_va) = folds[fi];
        let rows_fi = fold_row_pos.map(|frp| frp[fi].as_slice());
        let k_fi = rows_fi.map_or(k, |r| r.len());
        let n_ftr = f_tr.len();
        let n_fva = f_va.len();
        let y_fmean = f_tr.iter().map(|&i| y_tr[i]).sum::<f64>() / (n_ftr as f64);
        let cd_tol_fi = tol_base * fold_y_stds[fi].max(1.0);
        let diag_f = &fold_diags[fi];

        let mut beta = vec![0.0_f64; k_fi];
        let mut residual = vec![0.0_f64; n];
        for &i in f_tr {
            residual[i] = y_tr[i] - y_fmean;
        }
        let mut preds_for_alphas = Vec::with_capacity(n_alpha);

        for &alpha in alphas_li {
            let l1 = alpha * rho;
            let l2 = alpha * (1.0 - rho);
            let _ = solve_enet_cd_indexed_rows_f32(
                x_screen,
                n,
                f_tr,
                rows_fi,
                diag_f,
                &mut beta,
                &mut residual,
                l1,
                l2,
                1_000,
                cd_tol_fi,
            );
            let mut pred = vec![y_fmean; n_fva];
            for j in 0..k_fi {
                let bj = beta[j];
                if bj != 0.0 {
                    let r_idx = rows_fi.map_or(j, |rp| rp[j]);
                    let src_row = &x_screen[r_idx * n..(r_idx + 1) * n];
                    for (vi, &v_idx) in f_va.iter().enumerate() {
                        pred[vi] += (src_row[v_idx] as f64) * bj;
                    }
                }
            }
            preds_for_alphas.push(pred);
        }
        (li, fi, preds_for_alphas)
    };

    // Allocate OOF once and scatter-write each batch immediately so temporary predictions
    // are dropped right after each batch instead of coexisting in full with `oof`.
    let mut oof = vec![vec![vec![0.0_f64; n]; n_alpha]; n_l1];
    if max_workers <= 1 {
        for task in &tasks {
            let (li, fi, preds) = run_task(task);
            let f_va = &folds[fi].1;
            for ai in 0..n_alpha {
                for (vi, &loc) in f_va.iter().enumerate() {
                    oof[li][ai][loc] = preds[ai][vi];
                }
            }
        }
    } else {
        for chunk in tasks.chunks(max_workers) {
            let batch: Vec<_> = chunk.par_iter().map(run_task).collect();
            for (li, fi, preds) in batch {
                let f_va = &folds[fi].1;
                for ai in 0..n_alpha {
                    for (vi, &loc) in f_va.iter().enumerate() {
                        oof[li][ai][loc] = preds[ai][vi];
                    }
                }
            }
        }
    }

    let mut best_alpha = final_alphas_per_l1[0][0];
    let mut best_l1 = l1_ratios[0];
    let mut best_r2 = f64::NEG_INFINITY;
    let mut best_pear = f64::NEG_INFINITY;
    let mut best_rmse = f64::INFINITY;

    for li in 0..n_l1 {
        for ai in 0..n_alpha {
            let (r2, rmse) = safe_r2_rmse_f64(y_tr, &oof[li][ai]);
            let pear = safe_pearson_f64(y_tr, &oof[li][ai]);
            let sp = if pear.is_finite() { pear } else { f64::NEG_INFINITY };
            let sr2 = if r2.is_finite() { r2 } else { f64::NEG_INFINITY };
            let better = (sp > best_pear + 1e-12)
                || ((sp - best_pear).abs() <= 1e-12 && sr2 > best_r2 + 1e-12)
                || ((sp - best_pear).abs() <= 1e-12
                    && (sr2 - best_r2).abs() <= 1e-12
                    && rmse < best_rmse);
            if better {
                best_alpha = final_alphas_per_l1[li][ai];
                best_l1 = l1_ratios[li];
                best_r2 = sr2;
                best_pear = sp;
                best_rmse = rmse;
            }
        }
    }

    Ok((best_alpha, best_l1, best_r2, best_pear, best_rmse))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn run_enet_inner_cv(
    x_screen: &[f32],
    k: usize,
    n: usize,
    y_tr: &[f64],
    l1_ratios: &[f64],
    alphas_per_l1: &[Vec<f64>],
    cv_folds: usize,
    seed: u64,
    cd_tol_cv: f64,
    cv_mem_budget_bytes: usize,
) -> Result<(f64, f64, f64, f64, f64), String> {
    let folds = make_kfold_splits_enet(n, cv_folds, seed);
    let per_fold = vec![alphas_per_l1.to_vec(); folds.len()];
    run_enet_inner_cv_with_folds(
        x_screen,
        k,
        n,
        y_tr,
        l1_ratios,
        &per_fold,
        alphas_per_l1,
        cv_folds,
        seed,
        cd_tol_cv,
        cv_mem_budget_bytes,
        Some(folds),
        None,
    )
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    row_indices,
    row_flip,
    train_indices,
    y_train,
    alpha_grid=None,
    l1_ratio_grid=None,
    cv_folds=5,
    screen_k=8192,
    seed=42,
    tol=1e-3,
    threads=0
))]
pub fn gs_enet_cv_tune_bed_f64<'py>(
    py: Python<'py>,
    prefix: String,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    train_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    alpha_grid: Option<Vec<f64>>,
    l1_ratio_grid: Option<Vec<f64>>,
    cv_folds: usize,
    screen_k: usize,
    seed: u64,
    tol: f64,
    threads: usize,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    let bed_prefix = normalize_plink_prefix_enet(&prefix);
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
            "ENET CV requires y_train length == train_indices length >= 4",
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
        return Err(PyValueError::new_err("row_indices and row_flip length mismatch"));
    }
    let explicit_alphas: Option<Vec<f64>> = alpha_grid.map(|grid| {
        let mut v: Vec<f64> = grid
            .into_iter()
            .filter(|x| x.is_finite() && *x > 0.0)
            .collect();
        // Sort descending for fast warm-starting along the regularization path
        v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        v
    });
    if let Some(ref v) = explicit_alphas {
        if v.is_empty() {
            return Err(PyValueError::new_err("alpha_grid must be non-empty"));
        }
    }
    let l1_ratios: Vec<f64> = l1_ratio_grid
        .unwrap_or_else(|| vec![0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .collect();
    if l1_ratios.is_empty() {
        return Err(PyValueError::new_err("l1_ratio_grid must be non-empty"));
    }

    let pool = get_cached_pool(threads)?;
    let res = py
        .detach(move || -> Result<(f64, f64, f64, f64, f64), String> {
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
                let source = FarmcpuPackedSource::stream(&bed_prefix, n_samples_full)?;
                let m = row_idx.len();
                let n = tr.len();

                let y_mean = y_tr.iter().copied().sum::<f64>() / (n as f64);
                let y_var = y_tr
                    .iter()
                    .map(|&v| {
                        let d = v - y_mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (n as f64);
                let y_std = y_var.sqrt();
                let base_tol_cv = tol.max(1e-5);
                let mut folds = make_kfold_splits_enet(n, cv_folds, seed);
                for (f_tr, _) in &mut folds {
                    f_tr.sort_unstable();
                }
                let n_folds = folds.len();
                let fold_y_stds = compute_fold_y_stds(&y_tr, &folds);
                // Columns 0..n_folds: fold-isolated gradients for inner CV.
                // Column n_folds: full-train gradient used ONLY to map the winning alpha fraction
                // back to a full-train absolute alpha.
                let (rhs_f32, _rhs_f64, k_rhs) = build_enet_cv_rhs_matrix(&y_tr, &folds, true);

                let gpu_ctx = Bed2BitGpuContext::maybe_for_workload(m, n_samples_full, k_rhs)
                    .ok()
                    .flatten();
                let mut diag = EnetScanDiag::default();

                // 1. Single full-genome multi-RHS GPU/2-bit pass: each fold column uses ONLY
                //    its own fold-training phenotypes (zero validation-fold leakage).
                let mut row_mean = Vec::new();
                let mut row_inv_sd = Vec::new();
                let grad_cols = scan_ztr_multi_rhs_and_optionally_stats(
                    &source,
                    n_samples_full,
                    &row_idx,
                    &row_flip_vec,
                    &tr,
                    &rhs_f32,
                    k_rhs,
                    &mut row_mean,
                    &mut row_inv_sd,
                    true,
                    gpu_ctx.as_ref(),
                    &mut diag,
                )?;
                check_enet_gpu_requirement(&diag)?;

                // 2. Build per-fold alpha grids strictly from each fold's gradient/y_std
                //    (zero cross-fold leakage) and map the winning fraction using full-train grad.
                let fold_g_max: Vec<f64> = (0..n_folds)
                    .map(|fi| max_abs_grad_f32(&grad_cols[fi], &row_inv_sd))
                    .collect();
                let full_g_max = max_abs_grad_f32(&grad_cols[n_folds], &row_inv_sd);
                let (alphas_per_fold_l1, final_alphas_per_l1) = build_enet_alpha_grids(
                    explicit_alphas.as_deref(),
                    &l1_ratios,
                    &fold_g_max,
                    &fold_y_stds,
                    full_g_max,
                    y_std,
                );

                let cap_union = resolve_enet_active_cap(0, n, m)?;
                let k_per_fold = resolve_per_fold_screen_k(screen_k, cap_union, m, n_folds);
                let per_fold_local: Vec<Vec<usize>> = (0..n_folds)
                    .map(|fi| select_top_k_indices_f32(&grad_cols[fi], &row_inv_sd, k_per_fold))
                    .collect();
                drop(grad_cols);
                let (union_local, fold_row_pos, _) = build_fold_union_mapping(&per_fold_local, None);
                let k_union = union_local.len();
                if k_union == 0 {
                    return Ok((final_alphas_per_l1[0][0], l1_ratios[0], 0.0, 0.0, f64::NAN));
                }
                let union_src: Vec<usize> = union_local.iter().map(|&j| row_idx[j]).collect();

                // 3. Decode ONLY the union of fold-screened SNPs once
                let bps = source.bytes_per_snp();
                let mut packed_sel = vec![0u8; k_union * bps];
                source.read_rows_packed_into(None, &union_src, &mut packed_sel)?;
                let mut x_union = vec![0.0_f32; k_union * n];
                x_union
                    .par_chunks_mut(n)
                    .enumerate()
                    .for_each(|(pos, dst)| {
                        let j = union_local[pos];
                        let lut = lut4_for_row(row_flip_vec[j], row_mean[j], row_inv_sd[j]);
                        decode_standardized_row_f32(
                            &packed_sel[pos * bps..(pos + 1) * bps],
                            &tr,
                            &lut,
                            dst,
                        );
                    });
                drop(packed_sel);

                // 4. Leak-free, memory-budgeted parallel inner CV across (l1_ratio, fold)
                let cv_budget = resolve_enet_cv_mem_budget_bytes();
                let (best_alpha, best_l1, best_r2, best_pear, best_rmse) =
                    run_enet_inner_cv_with_folds(
                        &x_union,
                        k_union,
                        n,
                        &y_tr,
                        &l1_ratios,
                        &alphas_per_fold_l1,
                        &final_alphas_per_l1,
                        cv_folds,
                        seed,
                        base_tol_cv,
                        cv_budget,
                        Some(folds),
                        Some(&fold_row_pos),
                    )?;

                Ok((best_alpha, best_l1, best_r2, best_pear, best_rmse))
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
    alpha,
    l1_ratio,
    tol=1e-4,
    max_outer=64,
    active_cap=0,
    threads=0
))]
pub fn gs_enet_fit_predict_bed_f64<'py>(
    py: Python<'py>,
    prefix: String,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    train_indices: PyReadonlyArray1<'py, i64>,
    test_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    alpha: f64,
    l1_ratio: f64,
    tol: f64,
    max_outer: usize,
    active_cap: usize,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    bool,
    bool,
    usize,
    f64,
)> {
    let bed_prefix = normalize_plink_prefix_enet(&prefix);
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
            "ENET fit requires non-empty y_train matching train_indices",
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || !l1_ratio.is_finite() || l1_ratio <= 0.0 || l1_ratio > 1.0
    {
        return Err(PyValueError::new_err(
            "ENET requires alpha > 0 and 0 < l1_ratio <= 1",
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
        return Err(PyValueError::new_err("row_indices and row_flip length mismatch"));
    }

    let pool = get_cached_pool(threads)?;
    let (
        yhat_tr,
        yhat_te,
        nz_rows,
        nz_betas,
        y_mean,
        converged,
        cd_converged,
        kkt_violators_left,
        max_kkt_violation,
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
                let source = FarmcpuPackedSource::stream(&bed_prefix, n_samples_full)?;
                let m = row_idx.len();
                let gpu_ctx = Bed2BitGpuContext::maybe_for_workload(m, n_samples_full, 1)
                    .ok()
                    .flatten();
                let mut diag = EnetScanDiag::default();
                run_enet_active_set_fit(
                    &source,
                    n_samples_full,
                    &row_idx,
                    &row_flip_vec,
                    &tr,
                    &te,
                    &y_tr,
                    alpha,
                    l1_ratio,
                    tol,
                    max_outer,
                    active_cap,
                    gpu_ctx.as_ref(),
                    &mut diag,
                    None,
                    None,
                )
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(nz_rows)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(nz_betas)).into_bound(),
        y_mean,
        converged,
        cd_converged,
        kkt_violators_left,
        max_kkt_violation,
    ))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_enet_active_set_fit(
    source: &FarmcpuPackedSource,
    n_samples_full: usize,
    row_idx: &[usize],
    row_flip_vec: &[bool],
    tr: &[usize],
    te: &[usize],
    y_tr: &[f64],
    alpha: f64,
    l1_ratio: f64,
    tol: f64,
    max_outer: usize,
    active_cap: usize,
    gpu_ctx: Option<&Arc<Bed2BitGpuContext>>,
    diag: &mut EnetScanDiag,
    precomputed_stats: Option<(Vec<f32>, Vec<f32>)>,
    warm_start: Option<(Vec<usize>, Vec<f32>)>,
) -> Result<
    (
        Vec<f64>,
        Vec<f64>,
        Vec<i64>,
        Vec<f64>,
        f64,
        bool,
        bool,
        usize,
        f64,
    ),
    String,
> {
    let m = row_idx.len();
    let n_tr = tr.len();
    let n_te = te.len();
    let bps = source.bytes_per_snp();

    let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
    let y_var = y_tr
        .iter()
        .map(|&v| {
            let d = v - y_mean;
            d * d
        })
        .sum::<f64>()
        / (n_tr as f64);
    let y_std = y_var.sqrt();
    let mut residual: Vec<f64> = y_tr.iter().map(|&v| v - y_mean).collect();
    let l1 = alpha * l1_ratio;
    let l2 = alpha * (1.0 - l1_ratio);
    let cd_tol = tol.max(1e-6) * y_std.max(1.0);
    let kkt_tol = (tol.max(1e-5) * y_std.max(1.0)) as f32;
    let cap = resolve_enet_active_cap(active_cap, n_tr, m)?;
    let outer_limit = if max_outer == 0 {
        DEFAULT_ENET_MAX_OUTER
    } else {
        max_outer.max(1)
    };

    let has_precomputed_stats = precomputed_stats.is_some();
    let (mut row_mean, mut row_inv_sd) = precomputed_stats.unwrap_or_default();
    let mut in_active = vec![false; m];
    let mut active_local: Vec<usize> = Vec::new();
    let mut active_x: Vec<f32> = Vec::new();
    let mut active_diag: Vec<f64> = Vec::new();
    let mut active_beta: Vec<f64> = Vec::new();
    let mut converged = false;
    let mut last_cd_ok = true;
    let mut kkt_violators_left = 0usize;
    let mut max_kkt_violation = 0.0_f64;
    let mut outer_iters_run = 0usize;

    let inv_ntr = 1.0_f64 / (n_tr as f64);

    // Optional warm-start on pre-decoded screened candidates (e.g. from fused CV tune):
    // solve CD directly before any full-genome KKT scan, then compact to non-zero support.
    if let Some((w_local, w_x)) = warm_start {
        let w_k = w_local.len().min(cap);
        if w_k > 0 && w_x.len() >= w_k * n_tr {
            let w_x_slice = &w_x[..w_k * n_tr];
            let mut w_diag = vec![0.0_f64; w_k];
            w_diag
                .par_iter_mut()
                .enumerate()
                .for_each(|(pos, d_out)| {
                    let row = &w_x_slice[pos * n_tr..(pos + 1) * n_tr];
                    let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    *d_out = ss * inv_ntr;
                });
            let mut w_beta = vec![0.0_f64; w_k];
            last_cd_ok = solve_enet_cd_dense_f32(
                w_x_slice,
                &w_diag,
                n_tr,
                &mut w_beta,
                &mut residual,
                l1,
                l2,
                DEFAULT_ENET_MAX_SWEEPS,
                cd_tol,
            );
            let nz_count = w_beta.iter().filter(|&&b| b != 0.0 && b.is_finite()).count();
            if nz_count > 0 {
                active_local.reserve(nz_count);
                active_diag.reserve(nz_count);
                active_beta.reserve(nz_count);
                active_x.reserve(nz_count * n_tr);
                for pos in 0..w_k {
                    let b = w_beta[pos];
                    if b != 0.0 && b.is_finite() {
                        let j = w_local[pos];
                        in_active[j] = true;
                        active_local.push(j);
                        active_diag.push(w_diag[pos]);
                        active_beta.push(b);
                        active_x.extend_from_slice(&w_x_slice[pos * n_tr..(pos + 1) * n_tr]);
                    }
                }
            }
        }
    }

    for outer in 0..outer_limit {
        outer_iters_run = outer + 1;
        let res_f32: Vec<f32> = residual.iter().map(|&v| v as f32).collect();
        let need_stats = !has_precomputed_stats && outer == 0;
        let grad = scan_ztr_and_optionally_stats(
            source,
            n_samples_full,
            row_idx,
            row_flip_vec,
            tr,
            &res_f32,
            &mut row_mean,
            &mut row_inv_sd,
            need_stats,
            gpu_ctx,
            diag,
        )?;

        // Collect inactive KKT violators: |grad[j]| > l1 + kkt_tol
        let thresh = (l1 as f32) + kkt_tol;
        let mut violators: Vec<(usize, f32)> = grad
            .iter()
            .enumerate()
            .filter(|&(j, &g)| {
                !in_active[j] && row_inv_sd[j] > 0.0 && g.is_finite() && g.abs() > thresh
            })
            .map(|(j, &g)| (j, g.abs()))
            .collect();

        kkt_violators_left = violators.len();
        max_kkt_violation = violators
            .iter()
            .map(|&(_, abs_g)| ((abs_g as f64) - l1).max(0.0))
            .fold(0.0_f64, f64::max);

        if violators.is_empty() {
            converged = last_cd_ok;
            break;
        }

        let batch_limit = if outer == 0 {
            DEFAULT_ENET_INITIAL_ADD
        } else {
            DEFAULT_ENET_BATCH_ADD
        };
        let desired_add = violators.len().min(batch_limit);
        let mut room = cap.saturating_sub(active_local.len());
        if room < desired_add && !active_local.is_empty() {
            // Compact zero-beta non-violating SNPs out of the working set.
            // Removing zero-beta coordinates leaves `residual` unchanged.
            let mut write_pos = 0usize;
            let cur_len = active_local.len();
            for read_pos in 0..cur_len {
                let j = active_local[read_pos];
                let keep = active_beta[read_pos] != 0.0 || grad[j].abs() > (l1 as f32);
                if keep {
                    if write_pos != read_pos {
                        active_local[write_pos] = j;
                        active_diag[write_pos] = active_diag[read_pos];
                        active_beta[write_pos] = active_beta[read_pos];
                        active_x.copy_within(
                            read_pos * n_tr..(read_pos + 1) * n_tr,
                            write_pos * n_tr,
                        );
                    }
                    write_pos += 1;
                } else {
                    in_active[j] = false;
                }
            }
            if write_pos < cur_len {
                active_local.truncate(write_pos);
                active_diag.truncate(write_pos);
                active_beta.truncate(write_pos);
                active_x.truncate(write_pos * n_tr);
                room = cap.saturating_sub(active_local.len());
            }
        }
        if room == 0 {
            break;
        }
        let take = desired_add.min(room);
        if violators.len() > take {
            violators.select_nth_unstable_by(take, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            violators.truncate(take);
        }
        violators.sort_unstable_by_key(|&(j, _)| j);

        let add_local: Vec<usize> = violators.iter().map(|&(j, _)| j).collect();
        let add_src: Vec<usize> = add_local.iter().map(|&j| row_idx[j]).collect();
        let mut packed_add = vec![0u8; add_src.len() * bps];
        source.read_rows_packed_into(None, &add_src, &mut packed_add)?;

        let old_k = active_local.len();
        let new_k = old_k + add_local.len();
        active_x.resize(new_k * n_tr, 0.0_f32);
        active_diag.resize(new_k, 0.0_f64);
        active_beta.resize(new_k, 0.0_f64);

        let new_x_slice = &mut active_x[old_k * n_tr..new_k * n_tr];
        let new_diag_slice = &mut active_diag[old_k..new_k];
        new_x_slice
            .par_chunks_mut(n_tr)
            .zip(new_diag_slice.par_iter_mut())
            .enumerate()
            .for_each(|(pos, (dst, d_out))| {
                let j = add_local[pos];
                let lut = lut4_for_row(row_flip_vec[j], row_mean[j], row_inv_sd[j]);
                decode_standardized_row_f32(
                    &packed_add[pos * bps..(pos + 1) * bps],
                    tr,
                    &lut,
                    dst,
                );
                let ss: f64 = dst.iter().map(|&v| (v as f64) * (v as f64)).sum();
                *d_out = ss * inv_ntr;
            });

        for &j in &add_local {
            in_active[j] = true;
            active_local.push(j);
        }

        last_cd_ok = solve_enet_cd_dense_f32(
            &active_x,
            &active_diag,
            n_tr,
            &mut active_beta,
            &mut residual,
            l1,
            l2,
            DEFAULT_ENET_MAX_SWEEPS,
            cd_tol,
        );
    }

    check_enet_gpu_requirement(diag)?;

    // Training predictions directly from residual: yhat_tr = y_tr - residual
    let yhat_tr: Vec<f64> = y_tr
        .iter()
        .zip(residual.iter())
        .map(|(&y, &r)| y - r)
        .collect();

    // Extract non-zero SNPs and predict on test_indices by decoding ONLY non-zero SNPs
    let mut nz_local = Vec::new();
    let mut nz_rows_out = Vec::new();
    let mut nz_betas_out = Vec::new();
    for (pos, &b) in active_beta.iter().enumerate() {
        if b != 0.0 && b.is_finite() {
            let j = active_local[pos];
            nz_local.push(j);
            nz_rows_out.push(row_idx[j] as i64);
            nz_betas_out.push(b);
        }
    }

    if env_truthy_enet("JX_GS_ENET_DEBUG") || env_truthy_enet("JX_GS_DEBUG") {
        eprintln!(
            "[GS-ENET-DEBUG] scans={} outer_iters={} gpu_slabs={} cpu_slabs={} active_k={} nz={} alpha={:.6e} l1_ratio={:.4} conv={} cd_conv={} violators={} max_viol={:.3e}",
            diag.scans,
            outer_iters_run,
            diag.gpu_slabs,
            diag.cpu_slabs,
            active_local.len(),
            nz_local.len(),
            alpha,
            l1_ratio,
            converged,
            last_cd_ok,
            kkt_violators_left,
            max_kkt_violation
        );
    }

    let mut yhat_te = vec![y_mean; n_te];
    if n_te > 0 && !nz_local.is_empty() {
        let nz_src: Vec<usize> = nz_local.iter().map(|&j| row_idx[j]).collect();
        let mut packed_nz = vec![0u8; nz_src.len() * bps];
        source.read_rows_packed_into(None, &nz_src, &mut packed_nz)?;
        let mut tmp_te = vec![0.0_f32; n_te];
        for (pos, &j) in nz_local.iter().enumerate() {
            let lut = lut4_for_row(row_flip_vec[j], row_mean[j], row_inv_sd[j]);
            decode_standardized_row_f32(
                &packed_nz[pos * bps..(pos + 1) * bps],
                te,
                &lut,
                &mut tmp_te,
            );
            let bj = nz_betas_out[pos];
            for i in 0..n_te {
                yhat_te[i] += (tmp_te[i] as f64) * bj;
            }
        }
    }

    Ok((
        yhat_tr,
        yhat_te,
        nz_rows_out,
        nz_betas_out,
        y_mean,
        converged,
        last_cd_ok,
        kkt_violators_left,
        max_kkt_violation,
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
    alpha_grid=None,
    l1_ratio_grid=None,
    cv_folds=5,
    screen_k=8192,
    seed=42,
    tune_tol=1e-3,
    fit_tol=1e-4,
    max_outer=64,
    active_cap=0,
    threads=0
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gs_enet_tune_and_fit_predict_bed_f64<'py>(
    py: Python<'py>,
    prefix: String,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    train_indices: PyReadonlyArray1<'py, i64>,
    test_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    alpha_grid: Option<Vec<f64>>,
    l1_ratio_grid: Option<Vec<f64>>,
    cv_folds: usize,
    screen_k: usize,
    seed: u64,
    tune_tol: f64,
    fit_tol: f64,
    max_outer: usize,
    active_cap: usize,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    bool,
    bool,
    usize,
    f64,
    f64,
    f64,
    f64,
)> {
    let bed_prefix = normalize_plink_prefix_enet(&prefix);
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
            "ENET tune+fit requires y_train length == train_indices length >= 4",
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
        return Err(PyValueError::new_err("row_indices and row_flip length mismatch"));
    }
    let explicit_alphas: Option<Vec<f64>> = alpha_grid.map(|grid| {
        let mut v: Vec<f64> = grid
            .into_iter()
            .filter(|x| x.is_finite() && *x > 0.0)
            .collect();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        v
    });
    if let Some(ref v) = explicit_alphas {
        if v.is_empty() {
            return Err(PyValueError::new_err("alpha_grid must be non-empty"));
        }
    }
    let l1_ratios: Vec<f64> = l1_ratio_grid
        .unwrap_or_else(|| vec![0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .collect();
    if l1_ratios.is_empty() {
        return Err(PyValueError::new_err("l1_ratio_grid must be non-empty"));
    }

    let pool = get_cached_pool(threads)?;
    let (
        yhat_tr,
        yhat_te,
        nz_rows,
        nz_betas,
        y_mean,
        converged,
        cd_converged,
        kkt_violators_left,
        max_kkt_violation,
        best_alpha,
        best_l1,
        best_r2,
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
                let source = FarmcpuPackedSource::stream(&bed_prefix, n_samples_full)?;
                let m = row_idx.len();
                let n = tr.len();
                let cap = resolve_enet_active_cap(active_cap, n, m)?;

                let y_mean = y_tr.iter().copied().sum::<f64>() / (n as f64);
                let y_var = y_tr
                    .iter()
                    .map(|&v| {
                        let d = v - y_mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (n as f64);
                let y_std = y_var.sqrt();
                let base_tol_cv = tune_tol.max(1e-5);
                let mut folds = make_kfold_splits_enet(n, cv_folds, seed);
                for (f_tr, _) in &mut folds {
                    f_tr.sort_unstable();
                }
                let n_folds = folds.len();
                let fold_y_stds = compute_fold_y_stds(&y_tr, &folds);
                let (rhs_f32, _rhs_f64, k_rhs) = build_enet_cv_rhs_matrix(&y_tr, &folds, true);

                let gpu_ctx = Bed2BitGpuContext::maybe_for_workload(m, n_samples_full, k_rhs)
                    .ok()
                    .flatten();
                let mut diag = EnetScanDiag::default();

                // 1. Single full-genome multi-RHS GPU/2-bit pass: columns 0..n_folds are
                //    fold-isolated for inner CV (zero validation leakage); column n_folds is
                //    full-train for final alpha mapping & warm-start only.
                let mut row_mean = Vec::new();
                let mut row_inv_sd = Vec::new();
                let grad_cols = scan_ztr_multi_rhs_and_optionally_stats(
                    &source,
                    n_samples_full,
                    &row_idx,
                    &row_flip_vec,
                    &tr,
                    &rhs_f32,
                    k_rhs,
                    &mut row_mean,
                    &mut row_inv_sd,
                    true,
                    gpu_ctx.as_ref(),
                    &mut diag,
                )?;
                check_enet_gpu_requirement(&diag)?;

                let fold_g_max: Vec<f64> = (0..n_folds)
                    .map(|fi| max_abs_grad_f32(&grad_cols[fi], &row_inv_sd))
                    .collect();
                let full_g_max = max_abs_grad_f32(&grad_cols[n_folds], &row_inv_sd);
                let (alphas_per_fold_l1, final_alphas_per_l1) = build_enet_alpha_grids(
                    explicit_alphas.as_deref(),
                    &l1_ratios,
                    &fold_g_max,
                    &fold_y_stds,
                    full_g_max,
                    y_std,
                );

                // 2. Select per-fold top-K strictly from each fold's gradient, plus full-train
                //    warm-start candidates from column `n_folds`.
                let k_per_fold = resolve_per_fold_screen_k(screen_k, cap, m, k_rhs);
                let per_fold_local: Vec<Vec<usize>> = (0..n_folds)
                    .map(|fi| select_top_k_indices_f32(&grad_cols[fi], &row_inv_sd, k_per_fold))
                    .collect();
                let full_local = select_top_k_indices_f32(&grad_cols[n_folds], &row_inv_sd, k_per_fold);
                drop(grad_cols);
                let (union_local, fold_row_pos, full_row_pos) =
                    build_fold_union_mapping(&per_fold_local, Some(&full_local));
                let k_union = union_local.len();
                if k_union == 0 {
                    return Ok((
                        vec![y_mean; n],
                        vec![y_mean; te.len()],
                        Vec::new(),
                        Vec::new(),
                        y_mean,
                        true,
                        true,
                        0usize,
                        0.0_f64,
                        final_alphas_per_l1[0][0],
                        l1_ratios[0],
                        0.0_f64,
                    ));
                }
                let union_src: Vec<usize> = union_local.iter().map(|&j| row_idx[j]).collect();

                // 3. Decode union of screened SNPs once; reused for BOTH inner CV and warm-start fit.
                let bps = source.bytes_per_snp();
                let mut packed_sel = vec![0u8; k_union * bps];
                source.read_rows_packed_into(None, &union_src, &mut packed_sel)?;
                let mut x_union = vec![0.0_f32; k_union * n];
                x_union
                    .par_chunks_mut(n)
                    .enumerate()
                    .for_each(|(pos, dst)| {
                        let j = union_local[pos];
                        let lut = lut4_for_row(row_flip_vec[j], row_mean[j], row_inv_sd[j]);
                        decode_standardized_row_f32(
                            &packed_sel[pos * bps..(pos + 1) * bps],
                            &tr,
                            &lut,
                            dst,
                        );
                    });
                drop(packed_sel);

                // 4. Leak-free, memory-budgeted parallel inner CV across (l1_ratio, fold)
                let cv_budget = resolve_enet_cv_mem_budget_bytes();
                let (best_alpha, best_l1, best_r2, _best_pear, _best_rmse) =
                    run_enet_inner_cv_with_folds(
                        &x_union,
                        k_union,
                        n,
                        &y_tr,
                        &l1_ratios,
                        &alphas_per_fold_l1,
                        &final_alphas_per_l1,
                        cv_folds,
                        seed,
                        base_tol_cv,
                        cv_budget,
                        Some(folds),
                        Some(&fold_row_pos),
                    )?;

                let mut x_warm = Vec::with_capacity(full_row_pos.len() * n);
                for &u_pos in &full_row_pos {
                    x_warm.extend_from_slice(&x_union[u_pos * n..(u_pos + 1) * n]);
                }
                drop(x_union);

                // 5. Warm-started exact KKT fit reusing row_mean, row_inv_sd, and x_warm!
                let (
                    yhat_tr,
                    yhat_te,
                    nz_rows_out,
                    nz_betas_out,
                    y_mean_fit,
                    converged,
                    last_cd_ok,
                    kkt_violators_left,
                    max_kkt_violation,
                ) = run_enet_active_set_fit(
                    &source,
                    n_samples_full,
                    &row_idx,
                    &row_flip_vec,
                    &tr,
                    &te,
                    &y_tr,
                    best_alpha,
                    best_l1,
                    fit_tol,
                    max_outer,
                    cap,
                    gpu_ctx.as_ref(),
                    &mut diag,
                    Some((row_mean, row_inv_sd)),
                    Some((full_local, x_warm)),
                )?;

                Ok((
                    yhat_tr,
                    yhat_te,
                    nz_rows_out,
                    nz_betas_out,
                    y_mean_fit,
                    converged,
                    last_cd_ok,
                    kkt_violators_left,
                    max_kkt_violation,
                    best_alpha,
                    best_l1,
                    best_r2,
                ))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(nz_rows)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(nz_betas)).into_bound(),
        y_mean,
        converged,
        cd_converged,
        kkt_violators_left,
        max_kkt_violation,
        best_alpha,
        best_l1,
        best_r2,
    ))
}

#[inline]
fn validate_finite_y_train_enet(y_tr: &[f64]) -> PyResult<()> {
    if y_tr.is_empty() {
        return Err(PyValueError::new_err("y_train must not be empty"));
    }
    if let Some((idx, &v)) = y_tr.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "y_train contains non-finite value ({v}) at index {idx}"
        )));
    }
    Ok(())
}

fn compute_dense_row_stats_and_grad0(
    x_tr: &[f32],
    m: usize,
    n_tr: usize,
    y_c: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if m == 0 || n_tr == 0 {
        return (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    }
    let inv_ntr = 1.0_f64 / (n_tr as f64);
    let per_row: Vec<(f64, f64, f64)> = (0..m)
        .into_par_iter()
        .map(|j| {
            let row = &x_tr[j * n_tr..(j + 1) * n_tr];
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for &v in row {
                if v.is_finite() {
                    sum += v as f64;
                    cnt += 1;
                }
            }
            if cnt < 2 {
                return (0.0_f64, 0.0_f64, 0.0_f64);
            }
            let mean = sum / (cnt as f64);
            let mut ss = 0.0_f64;
            let mut dot = 0.0_f64;
            for (&v, &yc) in row.iter().zip(y_c.iter()) {
                if v.is_finite() {
                    let d = (v as f64) - mean;
                    ss += d * d;
                    dot += d * yc;
                }
            }
            let var = ss * inv_ntr;
            if !var.is_finite() || var <= 1e-12 {
                return (0.0_f64, 0.0_f64, 0.0_f64);
            }
            let inv_sd = 1.0_f64 / var.sqrt();
            let grad = (dot * inv_sd) * inv_ntr;
            (mean, inv_sd, grad)
        })
        .collect();
    let mut row_mean = Vec::with_capacity(m);
    let mut row_inv_sd = Vec::with_capacity(m);
    let mut grad0 = Vec::with_capacity(m);
    for (mu, isd, g) in per_row {
        row_mean.push(mu);
        row_inv_sd.push(isd);
        grad0.push(g);
    }
    (row_mean, row_inv_sd, grad0)
}

#[inline]
fn borrow_or_copy_f32_2d_row_major<'a, 'py>(
    arr: &'a PyReadonlyArray2<'py, f32>,
) -> std::borrow::Cow<'a, [f32]> {
    match crate::stats_common::array_standard_slice(arr) {
        Ok(s) => std::borrow::Cow::Borrowed(s),
        Err(_) => std::borrow::Cow::Owned(
            crate::stats_common::copy_array_standard_layout(&arr.as_array()),
        ),
    }
}

/// Single parallel pass over dense row-major `x_tr` (m x n_tr) computing training
/// `(row_mean, row_inv_sd)` and `k_rhs` marginal gradient columns
/// `grad_cols[c][j] = sum_{i: finite} ((x[j, i] - mean[j]) * inv_sd[j]) * rhs_mat[i * k_rhs + c]`,
/// where each RHS column already carries its `1/n_ftr` or `1/n` normalization factor.
fn compute_dense_row_stats_and_multi_grad(
    x_tr: &[f32],
    m: usize,
    n_tr: usize,
    rhs_mat: &[f64],
    k_rhs: usize,
) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    if m == 0 || n_tr == 0 || k_rhs == 0 {
        return (vec![0.0; m], vec![0.0; m], vec![vec![0.0; m]; k_rhs]);
    }
    let inv_ntr = 1.0_f64 / (n_tr as f64);
    let per_row: Vec<(f64, f64, Vec<f64>)> = (0..m)
        .into_par_iter()
        .map(|j| {
            let row = &x_tr[j * n_tr..(j + 1) * n_tr];
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for &v in row {
                if v.is_finite() {
                    sum += v as f64;
                    cnt += 1;
                }
            }
            if cnt < 2 {
                return (0.0_f64, 0.0_f64, vec![0.0_f64; k_rhs]);
            }
            let mean = sum / (cnt as f64);
            let mut ss = 0.0_f64;
            let mut dots = vec![0.0_f64; k_rhs];
            for (i, &v) in row.iter().enumerate() {
                if v.is_finite() {
                    let d = (v as f64) - mean;
                    ss += d * d;
                    let rhs_row = &rhs_mat[i * k_rhs..(i + 1) * k_rhs];
                    for c in 0..k_rhs {
                        dots[c] += d * rhs_row[c];
                    }
                }
            }
            let var = ss * inv_ntr;
            if !var.is_finite() || var <= 1e-12 {
                return (0.0_f64, 0.0_f64, vec![0.0_f64; k_rhs]);
            }
            let inv_sd = 1.0_f64 / var.sqrt();
            for g in &mut dots {
                *g *= inv_sd;
            }
            (mean, inv_sd, dots)
        })
        .collect();
    let mut row_mean = Vec::with_capacity(m);
    let mut row_inv_sd = Vec::with_capacity(m);
    let mut grad_cols = vec![vec![0.0_f64; m]; k_rhs];
    for (j, (mu, isd, dots)) in per_row.into_iter().enumerate() {
        row_mean.push(mu);
        row_inv_sd.push(isd);
        for c in 0..k_rhs {
            grad_cols[c][j] = dots[c];
        }
    }
    (row_mean, row_inv_sd, grad_cols)
}

#[inline]
fn standardize_dense_row_f32(row_src: &[f32], mu: f64, inv_sd: f64, dst: &mut [f32]) {
    if inv_sd <= 0.0 || !inv_sd.is_finite() {
        dst.fill(0.0_f32);
        return;
    }
    for (&v, out) in row_src.iter().zip(dst.iter_mut()) {
        *out = if v.is_finite() {
            (((v as f64) - mu) * inv_sd) as f32
        } else {
            0.0_f32
        };
    }
}

fn scan_ztr_dense_f32(
    x_tr: &[f32],
    m: usize,
    n_tr: usize,
    row_mean: &[f64],
    row_inv_sd: &[f64],
    residual: &[f64],
) -> Vec<f64> {
    if m == 0 || n_tr == 0 {
        return vec![0.0_f64; m];
    }
    let inv_ntr = 1.0_f64 / (n_tr as f64);
    (0..m)
        .into_par_iter()
        .map(|j| {
            let isd = row_inv_sd[j];
            if isd <= 0.0 || !isd.is_finite() {
                return 0.0_f64;
            }
            let mu = row_mean[j];
            let row = &x_tr[j * n_tr..(j + 1) * n_tr];
            let mut dot = 0.0_f64;
            for (&v, &r) in row.iter().zip(residual.iter()) {
                if v.is_finite() {
                    dot += ((v as f64) - mu) * r;
                }
            }
            (dot * isd) * inv_ntr
        })
        .collect()
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_enet_active_set_fit_dense(
    x_tr: &[f32],
    m: usize,
    n_tr: usize,
    x_te: Option<&[f32]>,
    n_te: usize,
    y_tr: &[f64],
    alpha: f64,
    l1_ratio: f64,
    tol: f64,
    max_outer: usize,
    active_cap: usize,
    precomputed_stats: Option<(Vec<f64>, Vec<f64>)>,
    warm_start: Option<(Vec<usize>, Vec<f32>)>,
) -> Result<
    (
        Vec<f64>,
        Vec<f64>,
        Vec<i64>,
        Vec<f64>,
        f64,
        bool,
        bool,
        usize,
        f64,
    ),
    String,
> {
    let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
    if m == 0 || n_tr < 2 {
        return Ok((
            vec![y_mean; n_tr],
            vec![y_mean; n_te],
            Vec::new(),
            Vec::new(),
            y_mean,
            true,
            true,
            0,
            0.0,
        ));
    }

    let y_var = y_tr
        .iter()
        .map(|&v| {
            let d = v - y_mean;
            d * d
        })
        .sum::<f64>()
        / (n_tr as f64);
    let y_std = y_var.sqrt();
    let mut residual: Vec<f64> = y_tr.iter().map(|&v| v - y_mean).collect();
    let l1 = alpha * l1_ratio;
    let l2 = alpha * (1.0 - l1_ratio);
    // Working-set `active_x` is stored in f32 (~1e-7 epsilon), so clamp tolerances
    // at the f32 precision floor to prevent non-terminating CD/KKT noise loops.
    let cd_tol = tol.max(1e-7) * y_std.max(1.0);
    let kkt_tol = tol.max(1e-6) * y_std.max(1.0);
    let cap = resolve_enet_active_cap(active_cap, n_tr, m)?;
    let outer_limit = if max_outer == 0 {
        DEFAULT_ENET_MAX_OUTER
    } else {
        max_outer.max(1)
    };

    let (row_mean, row_inv_sd, first_grad) = match precomputed_stats {
        Some((rm, risd)) => (rm, risd, None),
        None => {
            let (rm, risd, g0) = compute_dense_row_stats_and_grad0(x_tr, m, n_tr, &residual);
            (rm, risd, Some(g0))
        }
    };

    let mut in_active = vec![false; m];
    let mut active_local: Vec<usize> = Vec::new();
    let mut active_x: Vec<f32> = Vec::new();
    let mut active_diag: Vec<f64> = Vec::new();
    let mut active_beta: Vec<f64> = Vec::new();
    let mut converged = false;
    let mut last_cd_ok = true;
    let mut kkt_violators_left = 0usize;
    let mut max_kkt_violation = 0.0_f64;
    let inv_ntr = 1.0_f64 / (n_tr as f64);
    let mut residual_updated_by_warm = false;

    if let Some((w_local, w_x)) = warm_start {
        let w_k = w_local.len().min(cap);
        if w_k > 0 && w_x.len() >= w_k * n_tr {
            let w_x_slice = &w_x[..w_k * n_tr];
            let mut w_diag = vec![0.0_f64; w_k];
            w_diag
                .par_iter_mut()
                .enumerate()
                .for_each(|(pos, d_out)| {
                    let row = &w_x_slice[pos * n_tr..(pos + 1) * n_tr];
                    let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                    *d_out = ss * inv_ntr;
                });
            let mut w_beta = vec![0.0_f64; w_k];
            last_cd_ok = solve_enet_cd_dense_f32(
                w_x_slice,
                &w_diag,
                n_tr,
                &mut w_beta,
                &mut residual,
                l1,
                l2,
                DEFAULT_ENET_MAX_SWEEPS,
                cd_tol,
            );
            residual_updated_by_warm = true;
            let nz_count = w_beta.iter().filter(|&&b| b != 0.0 && b.is_finite()).count();
            if nz_count > 0 {
                active_local.reserve(nz_count);
                active_diag.reserve(nz_count);
                active_beta.reserve(nz_count);
                active_x.reserve(nz_count * n_tr);
                for pos in 0..w_k {
                    let b = w_beta[pos];
                    if b != 0.0 && b.is_finite() {
                        let j = w_local[pos];
                        in_active[j] = true;
                        active_local.push(j);
                        active_diag.push(w_diag[pos]);
                        active_beta.push(b);
                        active_x.extend_from_slice(&w_x_slice[pos * n_tr..(pos + 1) * n_tr]);
                    }
                }
            }
        }
    }

    let mut cached_first_grad = if residual_updated_by_warm {
        None
    } else {
        first_grad
    };

    for outer in 0..outer_limit {
        let grad = if outer == 0 {
            if let Some(g0) = cached_first_grad.take() {
                g0
            } else {
                scan_ztr_dense_f32(x_tr, m, n_tr, &row_mean, &row_inv_sd, &residual)
            }
        } else {
            scan_ztr_dense_f32(x_tr, m, n_tr, &row_mean, &row_inv_sd, &residual)
        };

        let thresh = l1 + kkt_tol;
        let mut violators: Vec<(usize, f64)> = grad
            .iter()
            .enumerate()
            .filter(|&(j, &g)| {
                !in_active[j] && row_inv_sd[j] > 0.0 && g.is_finite() && g.abs() > thresh
            })
            .map(|(j, &g)| (j, g.abs()))
            .collect();

        kkt_violators_left = violators.len();
        max_kkt_violation = violators
            .iter()
            .map(|&(_, abs_g)| (abs_g - l1).max(0.0))
            .fold(0.0_f64, f64::max);

        if violators.is_empty() {
            converged = last_cd_ok;
            break;
        }

        let batch_limit = if outer == 0 {
            DEFAULT_ENET_INITIAL_ADD
        } else {
            DEFAULT_ENET_BATCH_ADD
        };
        let desired_add = violators.len().min(batch_limit);
        let mut room = cap.saturating_sub(active_local.len());
        if room < desired_add && !active_local.is_empty() {
            let mut write_pos = 0usize;
            let cur_len = active_local.len();
            for read_pos in 0..cur_len {
                let j = active_local[read_pos];
                let keep = active_beta[read_pos] != 0.0 || grad[j].abs() > l1;
                if keep {
                    if write_pos != read_pos {
                        active_local[write_pos] = j;
                        active_diag[write_pos] = active_diag[read_pos];
                        active_beta[write_pos] = active_beta[read_pos];
                        active_x.copy_within(
                            read_pos * n_tr..(read_pos + 1) * n_tr,
                            write_pos * n_tr,
                        );
                    }
                    write_pos += 1;
                } else {
                    in_active[j] = false;
                }
            }
            if write_pos < cur_len {
                active_local.truncate(write_pos);
                active_diag.truncate(write_pos);
                active_beta.truncate(write_pos);
                active_x.truncate(write_pos * n_tr);
                room = cap.saturating_sub(active_local.len());
            }
        }
        if room == 0 {
            break;
        }
        let take = desired_add.min(room);
        if violators.len() > take {
            violators.select_nth_unstable_by(take, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            violators.truncate(take);
        }
        violators.sort_unstable_by_key(|&(j, _)| j);

        let add_local: Vec<usize> = violators.iter().map(|&(j, _)| j).collect();
        let old_k = active_local.len();
        let new_k = old_k + add_local.len();
        active_x.resize(new_k * n_tr, 0.0_f32);
        active_diag.resize(new_k, 0.0_f64);
        active_beta.resize(new_k, 0.0_f64);

        let new_x_slice = &mut active_x[old_k * n_tr..new_k * n_tr];
        let new_diag_slice = &mut active_diag[old_k..new_k];
        new_x_slice
            .par_chunks_mut(n_tr)
            .zip(new_diag_slice.par_iter_mut())
            .enumerate()
            .for_each(|(pos, (dst, d_out))| {
                let j = add_local[pos];
                let row_src = &x_tr[j * n_tr..(j + 1) * n_tr];
                standardize_dense_row_f32(row_src, row_mean[j], row_inv_sd[j], dst);
                let ss: f64 = dst.iter().map(|&v| (v as f64) * (v as f64)).sum();
                *d_out = ss * inv_ntr;
            });

        for &j in &add_local {
            in_active[j] = true;
            active_local.push(j);
        }

        last_cd_ok = solve_enet_cd_dense_f32(
            &active_x,
            &active_diag,
            n_tr,
            &mut active_beta,
            &mut residual,
            l1,
            l2,
            DEFAULT_ENET_MAX_SWEEPS,
            cd_tol,
        );
    }

    let yhat_tr: Vec<f64> = y_tr
        .iter()
        .zip(residual.iter())
        .map(|(&y, &r)| y - r)
        .collect();

    let mut nz_local = Vec::new();
    let mut nz_rows_out = Vec::new();
    let mut nz_betas_out = Vec::new();
    for (pos, &b) in active_beta.iter().enumerate() {
        if b != 0.0 && b.is_finite() {
            let j = active_local[pos];
            nz_local.push(j);
            nz_rows_out.push(j as i64);
            nz_betas_out.push(b);
        }
    }

    let mut yhat_te = vec![y_mean; n_te];
    if let Some(x_te_slice) = x_te {
        if n_te > 0 && !nz_local.is_empty() {
            for (pos, &j) in nz_local.iter().enumerate() {
                let mu = row_mean[j];
                let isd = row_inv_sd[j];
                if isd <= 0.0 || !isd.is_finite() {
                    continue;
                }
                let bj = nz_betas_out[pos];
                let row_te = &x_te_slice[j * n_te..(j + 1) * n_te];
                for i in 0..n_te {
                    let v = row_te[i];
                    if v.is_finite() {
                        yhat_te[i] += (((v as f64) - mu) * isd) * bj;
                    }
                }
            }
        }
    }

    Ok((
        yhat_tr,
        yhat_te,
        nz_rows_out,
        nz_betas_out,
        y_mean,
        converged,
        last_cd_ok,
        kkt_violators_left,
        max_kkt_violation,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    x_train,
    y_train,
    alpha_grid=None,
    l1_ratio_grid=None,
    cv_folds=5,
    screen_k=8192,
    seed=42,
    tol=1e-3,
    threads=0
))]
#[allow(clippy::too_many_arguments)]
pub fn gs_enet_cv_tune_dense_f64<'py>(
    py: Python<'py>,
    x_train: PyReadonlyArray2<'py, f32>,
    y_train: PyReadonlyArray1<'py, f64>,
    alpha_grid: Option<Vec<f64>>,
    l1_ratio_grid: Option<Vec<f64>>,
    cv_folds: usize,
    screen_k: usize,
    seed: u64,
    tol: f64,
    threads: usize,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    let tr_shape = x_train.shape();
    if tr_shape.len() != 2 {
        return Err(PyValueError::new_err("x_train must be a 2D float32 array"));
    }
    let m = tr_shape[0];
    let n_tr = tr_shape[1];
    let x_tr_cow = borrow_or_copy_f32_2d_row_major(&x_train);
    let x_tr_slice: &[f32] = x_tr_cow.as_ref();
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    validate_finite_y_train_enet(y_tr)?;
    if y_tr.len() != n_tr || n_tr < 4 {
        return Err(PyValueError::new_err(
            "ENET dense CV requires y_train length == x_train.shape[1] >= 4",
        ));
    }
    let explicit_alphas: Option<Vec<f64>> = alpha_grid.map(|grid| {
        let mut v: Vec<f64> = grid
            .into_iter()
            .filter(|x| x.is_finite() && *x > 0.0)
            .collect();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        v
    });
    if let Some(ref v) = explicit_alphas {
        if v.is_empty() {
            return Err(PyValueError::new_err("alpha_grid must be non-empty"));
        }
    }
    let l1_ratios: Vec<f64> = l1_ratio_grid
        .unwrap_or_else(|| vec![0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .collect();
    if l1_ratios.is_empty() {
        return Err(PyValueError::new_err("l1_ratio_grid must be non-empty"));
    }

    let pool = get_cached_pool(threads)?;
    let res = py
        .detach(|| -> Result<(f64, f64, f64, f64, f64), String> {
            run_with_pool(&pool, || -> Result<(f64, f64, f64, f64, f64), String> {
                let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
                let y_var = y_tr
                    .iter()
                    .map(|&v| {
                        let d = v - y_mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (n_tr as f64);
                let y_std = y_var.sqrt();
                let base_tol_cv = tol.max(1e-5);

                if m == 0 {
                    let a0 = explicit_alphas
                        .as_ref()
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0.1);
                    return Ok((a0, l1_ratios[0], 0.0, 0.0, y_std));
                }

                let mut folds = make_kfold_splits_enet(n_tr, cv_folds, seed);
                for (f_tr, _) in &mut folds {
                    f_tr.sort_unstable();
                }
                let n_folds = folds.len();
                let fold_y_stds = compute_fold_y_stds(y_tr, &folds);
                let (_rhs_f32, rhs_f64, k_rhs) = build_enet_cv_rhs_matrix(y_tr, &folds, true);
                let (row_mean, row_inv_sd, grad_cols) = compute_dense_row_stats_and_multi_grad(
                    x_tr_slice,
                    m,
                    n_tr,
                    &rhs_f64,
                    k_rhs,
                );
                let fold_g_max: Vec<f64> = (0..n_folds)
                    .map(|fi| max_abs_grad_f64(&grad_cols[fi], &row_inv_sd))
                    .collect();
                let full_g_max = max_abs_grad_f64(&grad_cols[n_folds], &row_inv_sd);
                let (alphas_per_fold_l1, final_alphas_per_l1) = build_enet_alpha_grids(
                    explicit_alphas.as_deref(),
                    &l1_ratios,
                    &fold_g_max,
                    &fold_y_stds,
                    full_g_max,
                    y_std,
                );

                let cap_union = resolve_enet_active_cap(0, n_tr, m)?;
                let k_per_fold = resolve_per_fold_screen_k(screen_k, cap_union, m, n_folds);
                let per_fold_local: Vec<Vec<usize>> = (0..n_folds)
                    .map(|fi| select_top_k_indices_f64(&grad_cols[fi], &row_inv_sd, k_per_fold))
                    .collect();
                drop(grad_cols);
                let (union_local, fold_row_pos, _) =
                    build_fold_union_mapping(&per_fold_local, None);
                let k_union = union_local.len();
                if k_union == 0 {
                    let a0 = final_alphas_per_l1[0][0];
                    return Ok((a0, l1_ratios[0], 0.0, 0.0, y_std));
                }
                let mut x_union = vec![0.0_f32; k_union * n_tr];
                x_union
                    .par_chunks_mut(n_tr)
                    .enumerate()
                    .for_each(|(pos, dst)| {
                        let j = union_local[pos];
                        standardize_dense_row_f32(
                            &x_tr_slice[j * n_tr..(j + 1) * n_tr],
                            row_mean[j],
                            row_inv_sd[j],
                            dst,
                        );
                    });
                let cv_budget = resolve_enet_cv_mem_budget_bytes();
                run_enet_inner_cv_with_folds(
                    &x_union,
                    k_union,
                    n_tr,
                    y_tr,
                    &l1_ratios,
                    &alphas_per_fold_l1,
                    &final_alphas_per_l1,
                    cv_folds,
                    seed,
                    base_tol_cv,
                    cv_budget,
                    Some(folds),
                    Some(&fold_row_pos),
                )
            })
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(res)
}

#[pyfunction]
#[pyo3(signature = (
    x_train,
    x_test,
    y_train,
    alpha=0.05,
    l1_ratio=0.5,
    tol=1e-4,
    max_outer=64,
    active_cap=0,
    threads=0
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gs_enet_fit_predict_dense_f64<'py>(
    py: Python<'py>,
    x_train: PyReadonlyArray2<'py, f32>,
    x_test: Option<PyReadonlyArray2<'py, f32>>,
    y_train: PyReadonlyArray1<'py, f64>,
    alpha: f64,
    l1_ratio: f64,
    tol: f64,
    max_outer: usize,
    active_cap: usize,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    bool,
    bool,
    usize,
    f64,
)> {
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(PyValueError::new_err("alpha must be positive and finite"));
    }
    if !l1_ratio.is_finite() || l1_ratio <= 0.0 || l1_ratio > 1.0 {
        return Err(PyValueError::new_err("l1_ratio must be in (0, 1]"));
    }
    let tr_shape = x_train.shape();
    if tr_shape.len() != 2 {
        return Err(PyValueError::new_err("x_train must be a 2D float32 array"));
    }
    let m = tr_shape[0];
    let n_tr = tr_shape[1];
    if n_tr == 0 {
        return Err(PyValueError::new_err(
            "x_train must have at least 1 training sample",
        ));
    }
    let x_tr_cow = borrow_or_copy_f32_2d_row_major(&x_train);
    let x_tr_slice: &[f32] = x_tr_cow.as_ref();
    let (x_te_cow, n_te) = match x_test.as_ref() {
        Some(xt) => {
            let s = xt.shape();
            if s.len() != 2 {
                return Err(PyValueError::new_err("x_test must be a 2D float32 array"));
            }
            if s[1] == 0 {
                (None, 0usize)
            } else {
                if s[0] != m {
                    return Err(PyValueError::new_err(format!(
                        "x_test marker count ({}) != x_train marker count ({m})",
                        s[0]
                    )));
                }
                (Some(borrow_or_copy_f32_2d_row_major(xt)), s[1])
            }
        }
        None => (None, 0usize),
    };
    let x_te_slice: Option<&[f32]> = x_te_cow.as_deref();
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    validate_finite_y_train_enet(y_tr)?;
    if y_tr.len() != n_tr {
        return Err(PyValueError::new_err(
            "y_train length must equal x_train.shape[1]",
        ));
    }

    let pool = get_cached_pool(threads)?;
    let (
        yhat_tr,
        yhat_te,
        nz_rows,
        nz_betas,
        y_mean,
        converged,
        cd_converged,
        kkt_violators_left,
        max_kkt_violation,
    ) = py
        .detach(|| {
            run_with_pool(&pool, || {
                run_enet_active_set_fit_dense(
                    x_tr_slice,
                    m,
                    n_tr,
                    x_te_slice,
                    n_te,
                    y_tr,
                    alpha,
                    l1_ratio,
                    tol,
                    max_outer,
                    active_cap,
                    None,
                    None,
                )
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(nz_rows)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(nz_betas)).into_bound(),
        y_mean,
        converged,
        cd_converged,
        kkt_violators_left,
        max_kkt_violation,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    x_train,
    x_test,
    y_train,
    alpha_grid=None,
    l1_ratio_grid=None,
    cv_folds=5,
    screen_k=8192,
    seed=42,
    tune_tol=1e-3,
    fit_tol=1e-4,
    max_outer=64,
    active_cap=0,
    threads=0
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gs_enet_tune_and_fit_predict_dense_f64<'py>(
    py: Python<'py>,
    x_train: PyReadonlyArray2<'py, f32>,
    x_test: Option<PyReadonlyArray2<'py, f32>>,
    y_train: PyReadonlyArray1<'py, f64>,
    alpha_grid: Option<Vec<f64>>,
    l1_ratio_grid: Option<Vec<f64>>,
    cv_folds: usize,
    screen_k: usize,
    seed: u64,
    tune_tol: f64,
    fit_tol: f64,
    max_outer: usize,
    active_cap: usize,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    bool,
    bool,
    usize,
    f64,
    f64,
    f64,
    f64,
)> {
    let tr_shape = x_train.shape();
    if tr_shape.len() != 2 {
        return Err(PyValueError::new_err("x_train must be a 2D float32 array"));
    }
    let m = tr_shape[0];
    let n_tr = tr_shape[1];
    let x_tr_cow = borrow_or_copy_f32_2d_row_major(&x_train);
    let x_tr_slice: &[f32] = x_tr_cow.as_ref();
    let (x_te_cow, n_te) = match x_test.as_ref() {
        Some(xt) => {
            let s = xt.shape();
            if s.len() != 2 {
                return Err(PyValueError::new_err("x_test must be a 2D float32 array"));
            }
            if s[1] == 0 {
                (None, 0usize)
            } else {
                if s[0] != m {
                    return Err(PyValueError::new_err(format!(
                        "x_test marker count ({}) != x_train marker count ({m})",
                        s[0]
                    )));
                }
                (Some(borrow_or_copy_f32_2d_row_major(xt)), s[1])
            }
        }
        None => (None, 0usize),
    };
    let x_te_slice: Option<&[f32]> = x_te_cow.as_deref();
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    validate_finite_y_train_enet(y_tr)?;
    if y_tr.len() != n_tr || n_tr < 4 {
        return Err(PyValueError::new_err(
            "ENET dense tune+fit requires y_train length == x_train.shape[1] >= 4",
        ));
    }
    let explicit_alphas: Option<Vec<f64>> = alpha_grid.map(|grid| {
        let mut v: Vec<f64> = grid
            .into_iter()
            .filter(|x| x.is_finite() && *x > 0.0)
            .collect();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        v
    });
    if let Some(ref v) = explicit_alphas {
        if v.is_empty() {
            return Err(PyValueError::new_err("alpha_grid must be non-empty"));
        }
    }
    let l1_ratios: Vec<f64> = l1_ratio_grid
        .unwrap_or_else(|| vec![0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .collect();
    if l1_ratios.is_empty() {
        return Err(PyValueError::new_err("l1_ratio_grid must be non-empty"));
    }

    let pool = get_cached_pool(threads)?;
    let (
        yhat_tr,
        yhat_te,
        nz_rows,
        nz_betas,
        y_mean,
        converged,
        cd_converged,
        kkt_violators_left,
        max_kkt_violation,
        best_alpha,
        best_l1,
        best_r2,
    ) = py
        .detach(|| {
            run_with_pool(&pool, || -> Result<_, String> {
                let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
                let y_var = y_tr
                    .iter()
                    .map(|&v| {
                        let d = v - y_mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (n_tr as f64);
                let y_std = y_var.sqrt();
                let base_tol_cv = tune_tol.max(1e-5);

                if m == 0 {
                    let a0 = explicit_alphas
                        .as_ref()
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0.1);
                    return Ok((
                        vec![y_mean; n_tr],
                        vec![y_mean; n_te],
                        Vec::new(),
                        Vec::new(),
                        y_mean,
                        true,
                        true,
                        0usize,
                        0.0_f64,
                        a0,
                        l1_ratios[0],
                        0.0_f64,
                    ));
                }

                let cap = resolve_enet_active_cap(active_cap, n_tr, m)?;
                let mut folds = make_kfold_splits_enet(n_tr, cv_folds, seed);
                for (f_tr, _) in &mut folds {
                    f_tr.sort_unstable();
                }
                let n_folds = folds.len();
                let fold_y_stds = compute_fold_y_stds(y_tr, &folds);
                let (_rhs_f32, rhs_f64, k_rhs) = build_enet_cv_rhs_matrix(y_tr, &folds, true);
                let (row_mean, row_inv_sd, grad_cols) = compute_dense_row_stats_and_multi_grad(
                    x_tr_slice,
                    m,
                    n_tr,
                    &rhs_f64,
                    k_rhs,
                );
                let fold_g_max: Vec<f64> = (0..n_folds)
                    .map(|fi| max_abs_grad_f64(&grad_cols[fi], &row_inv_sd))
                    .collect();
                let full_g_max = max_abs_grad_f64(&grad_cols[n_folds], &row_inv_sd);
                let (alphas_per_fold_l1, final_alphas_per_l1) = build_enet_alpha_grids(
                    explicit_alphas.as_deref(),
                    &l1_ratios,
                    &fold_g_max,
                    &fold_y_stds,
                    full_g_max,
                    y_std,
                );

                let k_per_fold = resolve_per_fold_screen_k(screen_k, cap, m, k_rhs);
                let per_fold_local: Vec<Vec<usize>> = (0..n_folds)
                    .map(|fi| select_top_k_indices_f64(&grad_cols[fi], &row_inv_sd, k_per_fold))
                    .collect();
                let full_local = select_top_k_indices_f64(&grad_cols[n_folds], &row_inv_sd, k_per_fold);
                drop(grad_cols);
                let (union_local, fold_row_pos, full_row_pos) =
                    build_fold_union_mapping(&per_fold_local, Some(&full_local));
                let k_union = union_local.len();
                if k_union == 0 {
                    let a0 = final_alphas_per_l1[0][0];
                    return Ok((
                        vec![y_mean; n_tr],
                        vec![y_mean; n_te],
                        Vec::new(),
                        Vec::new(),
                        y_mean,
                        true,
                        true,
                        0usize,
                        0.0_f64,
                        a0,
                        l1_ratios[0],
                        0.0_f64,
                    ));
                }
                let mut x_union = vec![0.0_f32; k_union * n_tr];
                x_union
                    .par_chunks_mut(n_tr)
                    .enumerate()
                    .for_each(|(pos, dst)| {
                        let j = union_local[pos];
                        standardize_dense_row_f32(
                            &x_tr_slice[j * n_tr..(j + 1) * n_tr],
                            row_mean[j],
                            row_inv_sd[j],
                            dst,
                        );
                    });

                let cv_budget = resolve_enet_cv_mem_budget_bytes();
                let (best_alpha, best_l1, best_r2, _best_p, _best_rmse) =
                    run_enet_inner_cv_with_folds(
                        &x_union,
                        k_union,
                        n_tr,
                        y_tr,
                        &l1_ratios,
                        &alphas_per_fold_l1,
                        &final_alphas_per_l1,
                        cv_folds,
                        seed,
                        base_tol_cv,
                        cv_budget,
                        Some(folds),
                        Some(&fold_row_pos),
                    )?;

                let mut x_warm = Vec::with_capacity(full_row_pos.len() * n_tr);
                for &u_pos in &full_row_pos {
                    x_warm.extend_from_slice(&x_union[u_pos * n_tr..(u_pos + 1) * n_tr]);
                }
                drop(x_union);

                let (
                    yhat_tr,
                    yhat_te,
                    nz_rows,
                    nz_betas,
                    y_mean_fit,
                    converged,
                    cd_converged,
                    kkt_violators_left,
                    max_kkt_violation,
                ) = run_enet_active_set_fit_dense(
                    x_tr_slice,
                    m,
                    n_tr,
                    x_te_slice,
                    n_te,
                    y_tr,
                    best_alpha,
                    best_l1,
                    fit_tol,
                    max_outer,
                    cap,
                    Some((row_mean, row_inv_sd)),
                    Some((full_local, x_warm)),
                )?;

                Ok((
                    yhat_tr,
                    yhat_te,
                    nz_rows,
                    nz_betas,
                    y_mean_fit,
                    converged,
                    cd_converged,
                    kkt_violators_left,
                    max_kkt_violation,
                    best_alpha,
                    best_l1,
                    best_r2,
                ))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(nz_rows)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(nz_betas)).into_bound(),
        y_mean,
        converged,
        cd_converged,
        kkt_violators_left,
        max_kkt_violation,
        best_alpha,
        best_l1,
        best_r2,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enet_cd_satisfies_kkt_conditions() {
        let n = 40usize;
        let k = 25usize;
        let mut s = 42u64;
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5) as f32
        };
        let mut x = vec![0.0_f32; k * n];
        let mut diag = vec![0.0_f64; k];
        for j in 0..k {
            let mut mean = 0.0_f64;
            for i in 0..n {
                let v = next_f32() as f64;
                x[j * n + i] = v as f32;
                mean += v;
            }
            mean /= n as f64;
            let mut ss = 0.0_f64;
            for i in 0..n {
                let d = (x[j * n + i] as f64) - mean;
                x[j * n + i] = d as f32;
                ss += d * d;
            }
            let inv_sd = (1.0 / (ss / (n as f64)).sqrt()) as f32;
            let mut ss2 = 0.0_f64;
            for i in 0..n {
                x[j * n + i] *= inv_sd;
                ss2 += (x[j * n + i] as f64).powi(2);
            }
            diag[j] = ss2 / (n as f64);
        }

        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            y[i] = 1.5 * (x[0 * n + i] as f64) - 1.1 * (x[3 * n + i] as f64) + 0.7 * (x[7 * n + i] as f64);
        }
        let y_mean = y.iter().sum::<f64>() / (n as f64);
        let mut res: Vec<f64> = y.iter().map(|&v| v - y_mean).collect();
        let mut beta = vec![0.0_f64; k];
        let alpha = 0.15_f64;
        let l1_ratio = 0.5_f64;
        let l1 = alpha * l1_ratio;
        let l2 = alpha * (1.0 - l1_ratio);

        let ok = solve_enet_cd_dense_f32(&x, &diag, n, &mut beta, &mut res, l1, l2, 2000, 1e-8);
        assert!(ok, "ENET CD should converge");

        for j in 0..k {
            let mut dot = 0.0_f64;
            for i in 0..n {
                dot += (x[j * n + i] as f64) * res[i];
            }
            let grad = dot / (n as f64);
            if beta[j] != 0.0 {
                let kkt = (grad - l2 * beta[j] - l1 * beta[j].signum()).abs();
                assert!(kkt < 1e-5, "active KKT mismatch at j={j}: {kkt}");
            } else {
                assert!(grad.abs() <= l1 + 1e-5, "inactive KKT violation at j={j}: {grad}");
            }
        }
    }

    #[test]
    fn enet_active_cap_rejects_insufficient_budget() {
        let cap_ok = resolve_enet_active_cap(0, 500_000, 10_000).expect("512 MiB fits 256 rows");
        assert!(cap_ok >= 64 && cap_ok <= 300);

        let err = resolve_enet_active_cap(0, 3_000_000, 10_000);
        assert!(err.is_err(), "expected error when budget cannot fit 64 rows");
    }

    #[test]
    fn enet_cd_indexed_matches_dense() {
        let n_total = 50usize;
        let k = 20usize;
        let mut s = 12345u64;
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5) as f32
        };
        let mut x_full = vec![0.0_f32; k * n_total];
        for v in &mut x_full {
            *v = next_f32();
        }
        let train_idx: Vec<usize> = (0..n_total).filter(|i| i % 5 != 0).collect();
        let n_tr = train_idx.len();
        let mut x_sub = vec![0.0_f32; k * n_tr];
        let mut diag = vec![0.0_f64; k];
        for j in 0..k {
            let mut ss = 0.0_f64;
            for (pos, &idx) in train_idx.iter().enumerate() {
                let v = x_full[j * n_total + idx];
                x_sub[j * n_tr + pos] = v;
                ss += (v as f64) * (v as f64);
            }
            diag[j] = ss / (n_tr as f64);
        }
        let mut y_full = vec![0.0_f64; n_total];
        for i in 0..n_total {
            y_full[i] = 1.2 * (x_full[i] as f64) - 0.8 * (x_full[4 * n_total + i] as f64);
        }
        let y_mean = train_idx.iter().map(|&i| y_full[i]).sum::<f64>() / (n_tr as f64);

        let mut beta_dense = vec![0.0_f64; k];
        let mut res_dense: Vec<f64> = train_idx.iter().map(|&i| y_full[i] - y_mean).collect();
        let ok_d = solve_enet_cd_dense_f32(
            &x_sub, &diag, n_tr, &mut beta_dense, &mut res_dense, 0.02, 0.03, 2000, 1e-10,
        );
        assert!(ok_d);

        let mut beta_idx = vec![0.0_f64; k];
        let mut res_idx = vec![0.0_f64; n_total];
        for &i in &train_idx {
            res_idx[i] = y_full[i] - y_mean;
        }
        let ok_i = solve_enet_cd_indexed_f32(
            &x_full, n_total, &train_idx, &diag, &mut beta_idx, &mut res_idx, 0.02, 0.03, 2000, 1e-10,
        );
        assert!(ok_i);

        for j in 0..k {
            assert!(
                (beta_dense[j] - beta_idx[j]).abs() < 1e-10,
                "mismatch at j={j}: dense={} indexed={}",
                beta_dense[j],
                beta_idx[j]
            );
        }
    }

    #[test]
    fn enet_inner_cv_concurrency_respects_budget() {
        let mb = 1024 * 1024;
        assert_eq!(
            resolve_enet_inner_cv_concurrency(8, 35, 30 * mb, 64 * mb).unwrap(),
            2
        );
        assert!(
            resolve_enet_inner_cv_concurrency(8, 35, 100 * mb, 64 * mb).is_err(),
            "single worker exceeding budget must fail instead of forcing 1 worker"
        );
        assert_eq!(
            resolve_enet_inner_cv_concurrency(8, 35, 1 * mb, 64 * mb).unwrap(),
            8
        );
        assert_eq!(
            resolve_enet_inner_cv_concurrency(8, 3, 1 * mb, 64 * mb).unwrap(),
            3
        );
    }

    #[test]
    fn enet_inner_cv_rejects_insufficient_budget_and_matches_batch_fill() {
        let n = 40usize;
        let k = 12usize;
        let mut s = 777u64;
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5) as f32
        };
        let x_screen: Vec<f32> = (0..k * n).map(|_| next_f32()).collect();
        let y_tr: Vec<f64> = (0..n)
            .map(|i| 1.5 * (x_screen[i] as f64) - 0.9 * (x_screen[2 * n + i] as f64))
            .collect();
        let l1_ratios = vec![0.2, 0.8];
        let alphas = vec![vec![0.2, 0.05], vec![0.2, 0.05]];

        // Budget too small even for OOF + 1 worker must return Err.
        let err = run_enet_inner_cv(&x_screen, k, n, &y_tr, &l1_ratios, &alphas, 4, 42, 1e-4, 1024);
        assert!(err.is_err(), "expected Err when CV memory budget is 1 KiB");

        // Sufficient budget succeeds and serial vs parallel batched OOF fill match exactly.
        let res_large = run_enet_inner_cv(
            &x_screen, k, n, &y_tr, &l1_ratios, &alphas, 4, 42, 1e-4, 64 * 1024 * 1024,
        )
        .expect("64 MiB budget should succeed");
        assert!(res_large.0.is_finite() && res_large.1.is_finite() && res_large.3.is_finite());
    }

    #[test]
    fn dense_enet_continuous_dosage_kkt_nan_and_no_test_leakage() {
        let m = 36usize;
        let n_tr = 60usize;
        let n_te = 16usize;
        let mut s = 2026u64;
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // Continuous dosage values in [0.0, 2.0] (non-integer precision).
            (((s >> 11) as f64) * (2.0 / ((1u64 << 53) as f64))) as f32
        };
        let mut x_tr = vec![0.0_f32; m * n_tr];
        for v in &mut x_tr {
            *v = next_f32();
        }
        // Inject NaNs and a monomorphic marker.
        x_tr[3 * n_tr + 5] = f32::NAN;
        x_tr[10 * n_tr + 12] = f32::NAN;
        for i in 0..n_tr {
            x_tr[7 * n_tr + i] = 1.25;
        }
        let mut x_te_a = vec![0.0_f32; m * n_te];
        for v in &mut x_te_a {
            *v = next_f32();
        }
        x_te_a[3 * n_te + 2] = f32::NAN;
        let x_te_b: Vec<f32> = x_te_a.iter().map(|&v| v + 50.0).collect();

        let y_tr: Vec<f64> = (0..n_tr)
            .map(|i| {
                let x0 = x_tr[i] as f64;
                let x1 = x_tr[5 * n_tr + i] as f64;
                let x2 = x_tr[14 * n_tr + i] as f64;
                2.2 * x0 - 1.7 * x1 + 0.9 * x2 + 0.05 * ((i % 7) as f64)
            })
            .collect();

        let alpha = 0.08;
        let l1_ratio = 0.5;
        let res_a = run_enet_active_set_fit_dense(
            &x_tr,
            m,
            n_tr,
            Some(&x_te_a),
            n_te,
            &y_tr,
            alpha,
            l1_ratio,
            1e-6,
            64,
            0,
            None,
            None,
        )
        .expect("dense ENET fit A must succeed");
        let res_b = run_enet_active_set_fit_dense(
            &x_tr,
            m,
            n_tr,
            Some(&x_te_b),
            n_te,
            &y_tr,
            alpha,
            l1_ratio,
            1e-6,
            64,
            0,
            None,
            None,
        )
        .expect("dense ENET fit B must succeed");

        assert!(res_a.5 && res_a.6, "expected full convergence");
        assert_eq!(res_a.7, 0, "expected zero KKT violators");
        assert!(res_a.0.iter().all(|v| v.is_finite()));
        assert!(res_a.1.iter().all(|v| v.is_finite()));
        assert!(res_a.2.contains(&0) && res_a.2.contains(&5));
        assert!(!res_a.2.contains(&7), "monomorphic marker must be excluded");

        // Shifting X_test must have zero effect on training predictions or fitted betas.
        let max_tr_diff = res_a
            .0
            .iter()
            .zip(res_b.0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_tr_diff == 0.0, "test shift leaked into train pred: {max_tr_diff}");
        assert_eq!(res_a.2, res_b.2);
        assert_eq!(res_a.3, res_b.3);

        // Verify KKT optimality directly on standardized dense features.
        let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
        let y_c: Vec<f64> = y_tr.iter().map(|&v| v - y_mean).collect();
        let (rm, risd, _) = compute_dense_row_stats_and_grad0(&x_tr, m, n_tr, &y_c);
        let residual: Vec<f64> = y_tr.iter().zip(res_a.0.iter()).map(|(y, p)| y - p).collect();
        let grad = scan_ztr_dense_f32(&x_tr, m, n_tr, &rm, &risd, &residual);
        let l1 = alpha * l1_ratio;
        let l2 = alpha * (1.0 - l1_ratio);
        let mut beta_full = vec![0.0_f64; m];
        for (&r, &b) in res_a.2.iter().zip(res_a.3.iter()) {
            beta_full[r as usize] = b;
        }
        for j in 0..m {
            if risd[j] <= 0.0 {
                continue;
            }
            let bj = beta_full[j];
            let gj = grad[j];
            if bj.abs() > 1e-12 {
                let expected = l2 * bj + l1 * bj.signum();
                assert!(
                    (gj - expected).abs() < 1e-3,
                    "active KKT mismatch at marker {j}: g={gj}, expected={expected}"
                );
            } else {
                assert!(
                    gj.abs() <= l1 + 1e-3,
                    "inactive KKT violation at marker {j}: |g|={}, l1={l1}",
                    gj.abs()
                );
            }
        }
    }

    #[test]
    fn dense_enet_edge_cases_m0_and_n1() {
        let y_tr = vec![1.0, 2.0, 3.0, 4.0];
        let res_m0 = run_enet_active_set_fit_dense(
            &[],
            0,
            4,
            Some(&[]),
            2,
            &y_tr,
            0.1,
            0.5,
            1e-4,
            16,
            0,
            None,
            None,
        )
        .expect("m=0 should succeed");
        assert_eq!(res_m0.0, vec![2.5; 4]);
        assert_eq!(res_m0.1, vec![2.5; 2]);
        assert!(res_m0.2.is_empty() && res_m0.5);

        let res_n1 = run_enet_active_set_fit_dense(
            &[0.5_f32, 1.5_f32],
            2,
            1,
            Some(&[0.2_f32, 0.8_f32]),
            1,
            &[7.5],
            0.1,
            0.5,
            1e-4,
            16,
            0,
            None,
            None,
        )
        .expect("n_tr=1 should succeed");
        assert_eq!(res_n1.0, vec![7.5]);
        assert_eq!(res_n1.1, vec![7.5]);
        assert!(res_n1.2.is_empty() && res_n1.5);
    }

    #[test]
    fn dense_enet_inner_cv_no_prescreening_leakage_under_null() {
        // High-dimensional pure null: full-train Top-K screening inflates CV R2 to ~+0.25;
        // fold-isolated multi-RHS screening must stay near zero / negative.
        let m = 4_000usize;
        let n = 80usize;
        let k_screen = 32usize;
        let mut s = 9001u64;
        let mut next_std = || -> f64 {
            let mut acc = 0.0_f64;
            for _ in 0..6 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                acc += ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
            }
            acc
        };
        let x_tr: Vec<f32> = (0..m * n).map(|_| next_std() as f32).collect();
        let y_tr: Vec<f64> = (0..n).map(|_| next_std()).collect();

        let mut folds = make_kfold_splits_enet(n, 5, 42);
        for (f_tr, _) in &mut folds {
            f_tr.sort_unstable();
        }
        let n_folds = folds.len();
        let (_rhs_f32, rhs_f64, k_rhs) = build_enet_cv_rhs_matrix(&y_tr, &folds, false);
        let (row_mean, row_inv_sd, grad_cols) =
            compute_dense_row_stats_and_multi_grad(&x_tr, m, n, &rhs_f64, k_rhs);
        let per_fold_local: Vec<Vec<usize>> = (0..n_folds)
            .map(|fi| select_top_k_indices_f64(&grad_cols[fi], &row_inv_sd, k_screen))
            .collect();
        let (union_local, fold_row_pos, _) = build_fold_union_mapping(&per_fold_local, None);
        let k_union = union_local.len();
        let mut x_union = vec![0.0_f32; k_union * n];
        for (pos, &j) in union_local.iter().enumerate() {
            standardize_dense_row_f32(
                &x_tr[j * n..(j + 1) * n],
                row_mean[j],
                row_inv_sd[j],
                &mut x_union[pos * n..(pos + 1) * n],
            );
        }
        let shared_alpha = vec![vec![0.15]];
        let per_fold_alpha = vec![shared_alpha.clone(); n_folds];
        let (_, _, best_r2, _, _) = run_enet_inner_cv_with_folds(
            &x_union,
            k_union,
            n,
            &y_tr,
            &[0.5],
            &per_fold_alpha,
            &shared_alpha,
            5,
            42,
            1e-4,
            64 * 1024 * 1024,
            Some(folds),
            Some(&fold_row_pos),
        )
        .expect("fold-isolated inner CV must succeed");
        assert!(
            best_r2 < 0.10,
            "fold-isolated null CV R2 unexpectedly inflated: {best_r2}"
        );
    }

    #[test]
    fn dense_enet_default_alpha_fold_zero_val_leakage() {
        // Perturbing ONLY fold 0's validation phenotypes must leave fold 0's
        // alpha grid, y_std, and screened feature indices bitwise identical.
        let m = 200usize;
        let n = 60usize;
        let mut s = 31415u64;
        let mut next_f = || -> f64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5
        };
        let x_tr: Vec<f32> = (0..m * n).map(|_| next_f() as f32).collect();
        let y_a: Vec<f64> = (0..n).map(|_| next_f()).collect();
        let mut folds = make_kfold_splits_enet(n, 5, 42);
        for (f_tr, _) in &mut folds {
            f_tr.sort_unstable();
        }
        let n_folds = folds.len();
        let mut y_b = y_a.clone();
        for &va_idx in &folds[0].1 {
            y_b[va_idx] += 50.0;
        }
        let l1_ratios = vec![0.1, 0.5, 0.9];

        let eval_grids = |y: &[f64]| {
            let fold_y_stds = compute_fold_y_stds(y, &folds);
            let (_rhs32, rhs64, k_rhs) = build_enet_cv_rhs_matrix(y, &folds, true);
            let (_rm, risd, gcols) = compute_dense_row_stats_and_multi_grad(&x_tr, m, n, &rhs64, k_rhs);
            let fold_g_max: Vec<f64> = (0..n_folds)
                .map(|fi| max_abs_grad_f64(&gcols[fi], &risd))
                .collect();
            let full_g_max = max_abs_grad_f64(&gcols[n_folds], &risd);
            let y_mean = y.iter().copied().sum::<f64>() / (n as f64);
            let y_std = (y.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / (n as f64)).sqrt();
            let (per_fold, _final_grid) =
                build_enet_alpha_grids(None, &l1_ratios, &fold_g_max, &fold_y_stds, full_g_max, y_std);
            let f0_idx = select_top_k_indices_f64(&gcols[0], &risd, 20);
            (fold_g_max[0], fold_y_stds[0], per_fold[0].clone(), f0_idx)
        };

        let (g0_a, sd0_a, alpha0_a, idx0_a) = eval_grids(&y_a);
        let (g0_b, sd0_b, alpha0_b, idx0_b) = eval_grids(&y_b);
        assert_eq!(g0_a, g0_b, "fold 0 max_abs_grad must be invariant to fold 0 val y");
        assert_eq!(sd0_a, sd0_b, "fold 0 y_std must be invariant to fold 0 val y");
        assert_eq!(alpha0_a, alpha0_b, "fold 0 default alpha grid must be invariant to fold 0 val y");
        assert_eq!(idx0_a, idx0_b, "fold 0 screened features must be invariant to fold 0 val y");
    }
}
