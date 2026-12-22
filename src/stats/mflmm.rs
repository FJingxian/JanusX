//! Matrix-Free Full-Rank LORO-LMM (`-mflmm`) GWAS solver.
//!
//! Solves full-rank linear mixed model GWAS **without ever allocating an `N x N` GRM**:
//!
//! 1. Builds a genome-wide uniformly strided panel `G_1` (`M_1 <= 50,000` QC-passing SNPs,
//!    standardized and covariate-projected `P_X`) and partitions the genome into contiguous
//!    Leave-One-Region-Out (LORO) regions `q = 0..R`.
//! 2. Estimates variance components `(sigma_g^2, sigma_e^2)` and `h^2` matrix-free via
//!    Randomized Haseman-Elston regression (RHE-reg, 32 Rademacher probes, exact `tr(K)`).
//! 3. Builds **one** shared Randomized-Nyström spectral preconditioner (`NystromPreconditioner`,
//!    adaptive rank `min(N/6, 6*sqrt(N)).clamp(32, 512)`) on `K_full + delta * I_N`.
//! 4. Solves all `R` full-rank LORO linear systems `(K_{-q} + delta * I_N) u_q = y_perp`
//!    **simultaneously** via Batched BLAS-3 LORO-PCG: one `SGEMM` computes `G_1^T (G_1 P_act)`
//!    across all active regions, then each region subtracts its local `1/R` slice `G_q^T (G_q p_q)`.
//! 5. Calibrates the GRAMMAR-Gamma score statistics using the `[20%, 80%]` trimmed-chi2 mean
//!    on the genome-wide panel SNPs (`E_trim[chi2_1] = 0.576562028`), eliminating proximal
//!    contamination while holding `lambda_GC ~ 1.00`.
//! 6. Streams all `M_total` SNPs from PLINK `.bed` in a single pass directly to `.mflmm.tsv`.

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyType};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::sync::Arc;
use std::time::Instant;

use crate::bed2bit_gpu::{
    Bed2BitGpuContext, Bed2BitPackedMatrix, Bed2BitRhsMatrix, Bit2SubsetCountPlan,
};
use crate::blas::{
    cblas_dgemm_dispatch, cblas_dtrsm_dispatch, cblas_sgemm_dispatch, cblas_ssyrk_dispatch,
    CblasInt, CBLAS_COL_MAJOR, CBLAS_DIAG_NON_UNIT, CBLAS_LEFT, CBLAS_LOWER, CBLAS_NO_TRANS,
    CBLAS_ROW_MAJOR, CBLAS_TRANS,
};
use crate::cholesky::dense_cholesky_lower_col_major_inplace;
use crate::eigh::symmetric_eigh_f64_row_major;
use crate::gfcore::{
    normalize_bimranges, read_fam, site_matches_bimranges, BimChunkReader, NormalizedBimRange,
    RawBimChunk,
};
use crate::gfreader::is_simple_snp_allele;
use crate::gload::WindowedBedMatrix;
use crate::linalg::chi2_sf_df1;
use crate::lmm_common::resolve_snp_name;
use crate::pcg::{NystromPreconditioner, PcgPreconditioner};
use crate::rrblup::{row_2bit_tile_axpy_soa_dispatch, row_2bit_tile_dot_soa_dispatch};
use crate::stats_common::{
    check_ctrlc, emit_gwas_stage_timing, format_gwas_gpu_mode, get_cached_pool,
    gwas_stage_timing_enabled, map_err_string_to_py, parse_index_vec_i64, AsyncTsvWriter,
    GwasStageTimingReport,
};

/// Exact median of `chi2_1` for genomic inflation factor `lambda_GC`.
const CHI2_DF1_MEDIAN: f64 = 0.454_936_423_119_572;

#[derive(Clone, Debug)]
struct LoroRegion {
    chrom: String,
    pos_end: i32,
    panel_start: usize,
    panel_end: usize,
}

/// Default sample-size threshold separating exact REML variance-component
/// estimation (`N <= 15,000`, aligned with GS BLUP / SparseLMM / GWAS PCA)
/// from large-N RHE-reg (`N > 15,000`).
const MFLMM_DEFAULT_EXACT_VC_MAX_N: usize = 15_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MflmmVcMethod {
    GrmReml,
    PanelExactReml,
    RheReg,
    RheRegRemlGuard,
    MatrixFreeReml,
    SpectralReml,
}

impl MflmmVcMethod {
    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            Self::GrmReml => "grm_reml",
            Self::PanelExactReml => "panel_exact_reml",
            Self::RheReg => "rhe_reg",
            Self::RheRegRemlGuard => "rhe_reg+mf_reml",
            Self::MatrixFreeReml => "matrix_free_reml",
            Self::SpectralReml => "spectral_reml",
        }
    }
}

fn mflmm_vc_method_from_env() -> Option<MflmmVcMethod> {
    match std::env::var("JANUSX_MFLMM_VC_METHOD")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("spectral_reml" | "spectral" | "reml_spectral") => Some(MflmmVcMethod::SpectralReml),
        Some("matrix_free_reml" | "mf_reml" | "reml") => Some(MflmmVcMethod::MatrixFreeReml),
        Some("panel_exact_reml" | "exact_reml" | "panel_reml") => {
            Some(MflmmVcMethod::PanelExactReml)
        }
        Some("rhe_reg" | "rhe") => Some(MflmmVcMethod::RheReg),
        _ => None,
    }
}

fn mflmm_exact_vc_max_n() -> usize {
    std::env::var("JANUSX_MFLMM_EXACT_VC_MAX_N")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(MFLMM_DEFAULT_EXACT_VC_MAX_N)
}

fn mflmm_exact_vc_max_mb_override_bytes() -> Option<u64> {
    std::env::var("JANUSX_MFLMM_EXACT_VC_MAX_MB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
        .map(|mb| mb.saturating_mul(1024 * 1024))
}

/// Estimate peak host RAM required for dense `n x n` symmetric EVD.
/// - `DSYEVR`: input matrix + eigenvectors + ~1*n^2 workspace (~3 * n^2 * f64)
/// - `DSYEVD` (default): input matrix + eigenvectors + ~2*n^2 workspace (~4 * n^2 * f64)
fn mflmm_exact_vc_peak_bytes(n: usize) -> u64 {
    let driver_env = std::env::var("JX_EIGH_DRIVER")
        .or_else(|_| std::env::var("JX_GWAS_EIGH_DRIVER"))
        .ok()
        .map(|s| s.trim().to_ascii_lowercase());
    let mult: u64 = match driver_env.as_deref() {
        Some("dsyevr" | "syevr" | "evr") => 3,
        _ => 4,
    };
    (n as u64)
        .saturating_mul(n as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_mul(mult)
}

/// Combine host virtual memory, process `-ram-limit`, and cgroup limits into a single
/// remaining host RAM budget in bytes, strictly distinguishing `Some(0)` (exhausted) from
/// `None` (undetectable).
fn mflmm_combine_host_budget_bytes(
    total: u64,
    avail: u64,
    rss: u64,
    ram_limit: Option<u64>,
    cg_limit: u64,
    cg_current: u64,
) -> Option<u64> {
    let mut effective = if avail > 0 {
        Some(avail)
    } else if total > 0 {
        Some(0)
    } else {
        None
    };
    if let Some(limit) = ram_limit.filter(|&v| v > 0) {
        let limit_avail = limit.saturating_sub(rss);
        effective = Some(match effective {
            Some(cur) => cur.min(limit_avail),
            None => limit_avail,
        });
    }
    if cg_limit > 0 {
        let cg_avail = cg_limit.saturating_sub(cg_current);
        effective = Some(match effective {
            Some(cur) => cur.min(cg_avail),
            None => cg_avail,
        });
    }
    effective
}

/// Effective remaining host RAM budget in bytes, combining OS available RAM,
/// `-mem-limit` (`JX_RAM_LIMIT_BYTES - rss`), and cgroup limits.
fn mflmm_effective_host_budget_bytes() -> Option<u64> {
    let (total, avail) = crate::sysinfo::sysinfo_virtual_memory_bytes();
    let (rss, _vms) = crate::sysinfo::sysinfo_process_memory_bytes(None);
    let ram_limit = std::env::var("JX_RAM_LIMIT_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0);
    let (cg_limit, cg_current) = crate::sysinfo::sysinfo_cgroup_memory_bytes();
    mflmm_combine_host_budget_bytes(total, avail, rss, ram_limit, cg_limit, cg_current)
}

/// Returns `Ok(())` if dense exact REML EVD of size `n` fits within both explicit
/// `JANUSX_MFLMM_EXACT_VC_MAX_MB` and 85% of live remaining host memory.
fn mflmm_exact_vc_within_budget(n: usize) -> Result<(), String> {
    let est = mflmm_exact_vc_peak_bytes(n);
    if let Some(max_bytes) = mflmm_exact_vc_max_mb_override_bytes() {
        if est > max_bytes {
            return Err(format!(
                "panel_exact_reml peak {:.2} GiB exceeds JANUSX_MFLMM_EXACT_VC_MAX_MB ({:.2} GiB)",
                (est as f64) / (1024.0 * 1024.0 * 1024.0),
                (max_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            ));
        }
    }
    if let Some(avail) = mflmm_effective_host_budget_bytes() {
        let safe_budget = avail.saturating_mul(85) / 100;
        if est > safe_budget {
            return Err(format!(
                "panel_exact_reml peak {:.2} GiB exceeds 85% of remaining RAM budget ({:.2} GiB)",
                (est as f64) / (1024.0 * 1024.0 * 1024.0),
                (safe_budget as f64) / (1024.0 * 1024.0 * 1024.0),
            ));
        }
    }
    Ok(())
}

fn mflmm_rhe_probes_from_env() -> usize {
    std::env::var("JANUSX_MFLMM_RHE_PROBES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|b| b.clamp(8, 256))
        .unwrap_or(32)
}

#[derive(Clone, Debug)]
pub(crate) struct MflmmSummary {
    pub n_samples: usize,
    pub n_snps_total: usize,
    pub n_snps_tested: usize,
    pub n_panel_snps: usize,
    pub n_regions: usize,
    pub vc_method: &'static str,
    pub h2_hat: f64,
    pub delta: f64,
    pub delta_reml: f64,
    pub delta_clamped: bool,
    pub sigma_g2: f64,
    pub sigma_e2: f64,
    pub nystrom_rank: usize,
    pub nystrom_build_ms: f64,
    pub pcg_max_iters: usize,
    pub pcg_avg_iters: f64,
    pub pcg_solve_secs: f64,
    pub cal_trim: f64,
    pub lambda_gc_raw: f64,
    pub lambda_gc_cal: f64,
    pub refine_requested: usize,
    pub refine_succeeded: usize,
    pub refine_failed: usize,
    pub refine_avg_iters: f64,
    pub refine_secs: f64,
    pub scan_secs: f64,
    pub total_secs: f64,
}

/// Builds an orthonormal basis `Q^T` (`c_eff x n`, row-major) for the column space of `x_cov`
/// (`n x c`, row-major) using two-pass Modified Gram-Schmidt.
fn build_orthonormal_cov_basis(x_cov: &[f64], n: usize, c: usize) -> (Vec<f64>, Vec<f32>, usize) {
    if n == 0 || c == 0 {
        // Always include an intercept column if no covariates were provided.
        if n == 0 {
            return (Vec::new(), Vec::new(), 0);
        }
        let inv = 1.0 / (n as f64).sqrt();
        let q64 = vec![inv; n];
        let q32 = vec![inv as f32; n];
        return (q64, q32, 1);
    }
    let mut q_rows: Vec<Vec<f64>> = Vec::with_capacity(c);
    let inv_sqrt_n = 1.0 / (n as f64).sqrt();
    let mut intercept_residual = vec![inv_sqrt_n; n];
    let mut has_intercept = false;
    for col in 0..c {
        let mut v = vec![0.0_f64; n];
        let mut raw_ss = 0.0_f64;
        for i in 0..n {
            let val = x_cov[i * c + col];
            v[i] = val;
            raw_ss += val * val;
        }
        let raw_norm = raw_ss.sqrt();
        if !raw_norm.is_finite() || raw_norm <= 0.0 {
            continue;
        }
        let col_norm = if has_intercept {
            let origin = v[0];
            let mean_delta = v.iter().map(|&x| x - origin).sum::<f64>() / n as f64;
            let mut c_ss = 0.0_f64;
            for x in v.iter_mut() {
                *x = (*x - origin) - mean_delta;
                c_ss += (*x) * (*x);
            }
            let cn = c_ss.sqrt();
            if !cn.is_finite() || cn == 0.0 {
                continue;
            }
            cn
        } else {
            raw_norm
        };
        let inv_col = 1.0 / col_norm;
        for x in v.iter_mut() {
            *x *= inv_col;
        }
        for _ in 0..2 {
            for q in q_rows.iter() {
                let mut dot = 0.0_f64;
                for i in 0..n {
                    dot += q[i] * v[i];
                }
                for i in 0..n {
                    v[i] -= dot * q[i];
                }
            }
        }
        let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm.is_finite() && norm > 1e-10 {
            let inv = 1.0 / norm;
            for x in v.iter_mut() {
                *x *= inv;
            }
            if !has_intercept {
                // Measure the residual directly to avoid cancellation near zero.
                let dot = v.iter().zip(&intercept_residual).map(|(a, b)| a * b).sum::<f64>();
                for (r, &q) in intercept_residual.iter_mut().zip(&v) {
                    *r -= dot * q;
                }
                has_intercept = intercept_residual.iter().map(|r| r * r).sum::<f64>() < 1e-20;
            }
            q_rows.push(v);
        }
    }
    if q_rows.is_empty() {
        let inv = 1.0 / (n as f64).sqrt();
        q_rows.push(vec![inv; n]);
    }
    let c_eff = q_rows.len();
    let mut q_t_f64 = Vec::with_capacity(c_eff * n);
    let mut q_t_f32 = Vec::with_capacity(c_eff * n);
    for row in q_rows {
        for &val in row.iter() {
            q_t_f64.push(val);
            q_t_f32.push(val as f32);
        }
    }
    (q_t_f64, q_t_f32, c_eff)
}

#[inline]
fn project_out_f64(q_t: &[f64], c_eff: usize, n: usize, v: &mut [f64]) {
    for k in 0..c_eff {
        let q = &q_t[k * n..(k + 1) * n];
        let mut dot = 0.0_f64;
        for i in 0..n {
            dot += q[i] * v[i];
        }
        for i in 0..n {
            v[i] -= dot * q[i];
        }
    }
}

#[inline]
fn project_out_f32(q_t: &[f32], c_eff: usize, n: usize, v: &mut [f32]) {
    for k in 0..c_eff {
        let q = &q_t[k * n..(k + 1) * n];
        let mut dot = 0.0_f64;
        for i in 0..n {
            dot += (q[i] as f64) * (v[i] as f64);
        }
        let d32 = dot as f32;
        for i in 0..n {
            v[i] -= d32 * q[i];
        }
    }
}

/// Decodes one packed PLINK BED row over `sample_idx` into centered+standardized `out`
/// (missing genotypes imputed to mean -> 0.0 after centering), returning `(af, miss, het, var)`.
#[inline]
fn decode_and_qc_snp_row(
    packed_row: &[u8],
    sample_idx: &[usize],
    maf_min: f64,
    miss_max: f64,
    het_max: f64,
    out_centered: &mut [f32],
) -> Option<(f64, f64, f64, f64)> {
    let n = sample_idx.len();
    if n == 0 {
        return None;
    }
    let mut sum_g = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut n_obs = 0usize;
    let mut n_het = 0usize;

    // First pass: decode raw dosages into out_centered (using -1.0 sentinel for missing).
    for (i, &sid) in sample_idx.iter().enumerate() {
        let byte = packed_row[sid >> 2];
        let code = (byte >> ((sid & 3) << 1)) & 0b11;
        match code {
            // Match LM/LMM/FvLMM/packed.rs/he.rs convention: dosage counts allele1
            // (0b00 = hom allele0 -> 0, 0b10 = het -> 1, 0b11 = hom allele1 -> 2, 0b01 = missing).
            0b00 => {
                out_centered[i] = 0.0_f32;
                n_obs += 1;
            }
            0b10 => {
                out_centered[i] = 1.0_f32;
                sum_g += 1.0;
                sum_sq += 1.0;
                n_obs += 1;
                n_het += 1;
            }
            0b11 => {
                out_centered[i] = 2.0_f32;
                sum_g += 2.0;
                sum_sq += 4.0;
                n_obs += 1;
            }
            _ => {
                out_centered[i] = -1.0_f32;
            }
        }
    }
    if n_obs == 0 {
        return None;
    }
    let miss = ((n - n_obs) as f64) / (n as f64);
    if miss > miss_max {
        return None;
    }
    let af = sum_g / (2.0 * (n_obs as f64));
    let maf = af.min(1.0 - af);
    if maf < maf_min {
        return None;
    }
    let het = (n_het as f64) / (n_obs as f64);
    if het > het_max {
        return None;
    }
    let mean = sum_g / (n_obs as f64);
    let var = (sum_sq / (n_obs as f64) - mean * mean).max(0.0);
    if !var.is_finite() || var <= 1e-8 {
        return None;
    }
    let mean32 = mean as f32;
    for v in out_centered.iter_mut() {
        if *v < 0.0_f32 {
            *v = 0.0_f32;
        } else {
            *v -= mean32;
        }
    }
    Some((af, miss, het, var))
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Adaptive CPU tile buffer budget for BLAS-3 SGEMM (shared by Nyström, large-batch
/// PCG, Schur complement tiles, and CPU scan). Defaults to 256 MiB (`M=134` rows at
/// N=500k; 512 MiB dual-buffer in CPU scan), overridable via `JANUSX_MFLMM_CPU_TILE_MB`.
#[inline]
fn mflmm_cpu_tile_budget_bytes() -> usize {
    std::env::var("JANUSX_MFLMM_CPU_TILE_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&mb| mb > 0)
        .map(|mb| mb.clamp(16, 2048).saturating_mul(1024 * 1024))
        .unwrap_or(256 * 1024 * 1024)
}

/// Exact double-precision covariate-residual recheck for collinear or near-collinear SNPs.
/// Performs two-pass Gram-Schmidt projection `g_perp = g - Q (Q^T g)` in `f64` to eliminate
/// catastrophic cancellation in `||g||^2 - ||Q^T g||^2`. Returns `None` if the SNP is
/// numerically collinear with the covariates, or `Some((||g_perp||_2^2, g_perp . u_q))`.
fn recheck_collinear_f64(
    g_f64: &mut [f64],
    q_t_f64: &[f64],
    c_eff: usize,
    u_q: &[f64],
) -> Option<(f64, f64)> {
    let n = g_f64.len();
    let g_ss: f64 = g_f64.iter().map(|&v| v * v).sum();
    if !g_ss.is_finite() || g_ss <= 0.0 {
        return None;
    }
    if c_eff > 0 {
        project_out_f64(q_t_f64, c_eff, n, g_f64);
        project_out_f64(q_t_f64, c_eff, n, g_f64);
    }
    let g_perp_ss: f64 = g_f64.iter().map(|&v| v * v).sum();
    if !g_perp_ss.is_finite() || g_perp_ss <= (1e-10 * g_ss).max(1e-10) {
        return None;
    }
    let g_dot_u: f64 = g_f64
        .iter()
        .zip(u_q.iter())
        .map(|(&a, &b)| a * b)
        .sum();
    if !g_dot_u.is_finite() {
        return None;
    }
    Some((g_perp_ss, g_dot_u))
}

/// Matrix-free Randomized Haseman-Elston (RHE-reg) variance component estimation
/// on the covariate-projected panel `G_1` (`m1 x n`, row-major f32).
/// 2-bit compressed panel matrix (16x smaller than dense f32 `G_1`), supporting
/// bounded-memory adaptive tiled decoding.
struct PackedPanel {
    packed: Vec<u8>,
    luts: Vec<f32>,
    row_ss: Vec<f64>,
    m1: usize,
    n: usize,
    bytes_per_snp: usize,
    sample_idx: Vec<usize>,
    sample_identity: bool,
    /// Optional pre-decoded `m1 x n` row-major f32 panel cached on CPU when
    /// no GPU panel is active and `m1 * n * 4 <= mflmm_cpu_tile_budget_bytes()`.
    /// Eliminates repeated 2-bit decoding across Nyström and PCG iterations.
    decoded_f32: Option<Vec<f32>>,
}

impl PackedPanel {
    fn maybe_populate_cpu_f32_cache(&mut self, pool: &Option<Arc<rayon::ThreadPool>>) {
        if self.decoded_f32.is_some() || self.m1 == 0 || self.n == 0 {
            return;
        }
        let Some(total_elems) = self.m1.checked_mul(self.n) else {
            return;
        };
        let Some(total_bytes) = total_elems.checked_mul(std::mem::size_of::<f32>()) else {
            return;
        };
        if total_bytes > mflmm_cpu_tile_budget_bytes() {
            return;
        }
        let mut buf = vec![0.0_f32; total_elems];
        self.decode_block_into(0, self.m1, &mut buf, pool);
        self.decoded_f32 = Some(buf);
    }

    #[inline]
    fn frob2(&self) -> f64 {
        self.row_ss.iter().sum()
    }

    #[inline]
    fn region_frob2(&self, r_st: usize, r_ed: usize) -> f64 {
        self.row_ss[r_st..r_ed].iter().sum()
    }

    #[inline]
    fn tile_rows_for_width(&self, width: usize) -> usize {
        (mflmm_cpu_tile_budget_bytes() / (width * 4).max(1))
            .clamp(1, 1024)
            .min(self.m1.max(1))
    }

    #[inline]
    fn decode_row_raw(&self, row_i: usize, out: &mut [f32]) {
        let packed_row = &self.packed[row_i * self.bytes_per_snp..(row_i + 1) * self.bytes_per_snp];
        let lut = &self.luts[row_i * 4..(row_i + 1) * 4];
        if self.sample_identity {
            let full_bytes = self.n >> 2;
            for b_i in 0..full_bytes {
                let byte = packed_row[b_i];
                let base = b_i << 2;
                out[base] = lut[(byte & 3) as usize];
                out[base + 1] = lut[((byte >> 2) & 3) as usize];
                out[base + 2] = lut[((byte >> 4) & 3) as usize];
                out[base + 3] = lut[((byte >> 6) & 3) as usize];
            }
            let rem_start = full_bytes << 2;
            if rem_start < self.n {
                let byte = packed_row[full_bytes];
                for k in 0..(self.n - rem_start) {
                    out[rem_start + k] = lut[((byte >> (k << 1)) & 3) as usize];
                }
            }
        } else {
            for (i, &s) in self.sample_idx.iter().enumerate() {
                let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                out[i] = lut[code as usize];
            }
        }
    }

    #[inline]
    fn decode_row_sample_slice(&self, row_i: usize, s0: usize, s1: usize, out: &mut [f32]) {
        let packed_row = &self.packed[row_i * self.bytes_per_snp..(row_i + 1) * self.bytes_per_snp];
        let lut = &self.luts[row_i * 4..(row_i + 1) * 4];
        if self.sample_identity {
            for (i, s) in (s0..s1).enumerate() {
                let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                out[i] = lut[code as usize];
            }
        } else {
            for (i, &s) in self.sample_idx[s0..s1].iter().enumerate() {
                let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                out[i] = lut[code as usize];
            }
        }
    }

    fn decode_block_into(
        &self,
        blk_st: usize,
        blk_ed: usize,
        out: &mut [f32],
        pool: &Option<Arc<rayon::ThreadPool>>,
    ) {
        let blk_rows = blk_ed - blk_st;
        let n = self.n;
        let dst = &mut out[..blk_rows * n];
        let mut run = || {
            dst.par_chunks_mut(n)
                .enumerate()
                .for_each(|(loc, row)| self.decode_row_raw(blk_st + loc, row));
        };
        if let Some(ref tp) = pool {
            tp.install(run);
        } else {
            run();
        }
    }

    fn decode_block_sample_slice(
        &self,
        blk_st: usize,
        blk_ed: usize,
        s0: usize,
        s1: usize,
        out: &mut [f32],
        pool: &Option<Arc<rayon::ThreadPool>>,
    ) {
        let blk_rows = blk_ed - blk_st;
        let nb = s1 - s0;
        let dst = &mut out[..blk_rows * nb];
        let mut run = || {
            dst.par_chunks_mut(nb)
                .enumerate()
                .for_each(|(loc, row)| self.decode_row_sample_slice(blk_st + loc, s0, s1, row));
        };
        if let Some(ref tp) = pool {
            tp.install(run);
        } else {
            run();
        }
    }

    /// Computes `out_z (m1 x k) = G_raw * X_t^T` using bounded-memory 2-bit tiles.
    /// Algebraically equal to `G_1 * X_t^T` whenever rows of `X_t` are orthogonal to `Q`.
    fn mul_rhs_t(
        &self,
        x_t: &[f32],
        k: usize,
        out_z: &mut [f32],
        pool: &Option<Arc<rayon::ThreadPool>>,
    ) {
        if k == 0 || self.n == 0 || self.m1 == 0 {
            return;
        }
        if let Some(ref dense) = self.decoded_f32 {
            unsafe {
                cblas_sgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    self.m1 as CblasInt,
                    k as CblasInt,
                    self.n as CblasInt,
                    1.0_f32,
                    dense.as_ptr(),
                    self.n as CblasInt,
                    x_t.as_ptr(),
                    self.n as CblasInt,
                    0.0_f32,
                    out_z.as_mut_ptr(),
                    k as CblasInt,
                );
            }
            return;
        }
        let tile_rows = self.tile_rows_for_width(self.n);
        let mut tile_buf = vec![0.0_f32; tile_rows * self.n];
        let mut blk_st = 0usize;
        while blk_st < self.m1 {
            let blk_ed = (blk_st + tile_rows).min(self.m1);
            let blk = blk_ed - blk_st;
            self.decode_block_into(blk_st, blk_ed, &mut tile_buf, pool);
            unsafe {
                cblas_sgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    blk as CblasInt,
                    k as CblasInt,
                    self.n as CblasInt,
                    1.0_f32,
                    tile_buf.as_ptr(),
                    self.n as CblasInt,
                    x_t.as_ptr(),
                    self.n as CblasInt,
                    0.0_f32,
                    out_z.as_mut_ptr().add(blk_st * k),
                    k as CblasInt,
                );
            }
            blk_st = blk_ed;
        }
    }

    /// Narrow RHS batches (`k <= 8` on identity-indexed cohorts using AVX2/FMA or NEON,
    /// or `k <= 4` on subset/reordered cohorts using scalar gather/scatter) use the fused
    /// 2-bit kernel; wider batches dispatch to BLAS-3 `cblas_sgemm` over f32 tiles.
    const FUSED_2BIT_MAX_K: usize = 8;

    #[inline]
    fn fused_2bit_max_k(&self) -> usize {
        if self.sample_identity {
            Self::FUSED_2BIT_MAX_K
        } else {
            4
        }
    }

    /// Fused 2-bit Gram-vector product over a contiguous panel row slice `[st, ed)`:
    /// `out_y_t (k x n) = (G_{st..ed}^T * G_{st..ed}) * x_t^T`, for `1 <= k <= fused_2bit_max_k()`.
    fn gram_subrange_mul_t_fused_2bit(
        &self,
        st: usize,
        ed: usize,
        x_t: &[f32],
        k: usize,
        out_y_t: &mut [f32],
        pool: &Option<Arc<rayon::ThreadPool>>,
    ) {
        const BLK_SAMPLES: usize = 1024;
        let n = self.n;
        let m_sub = ed.saturating_sub(st);
        if k == 0 || n == 0 || m_sub == 0 {
            out_y_t[..k * n].fill(0.0_f32);
            return;
        }
        debug_assert!(k <= Self::FUSED_2BIT_MAX_K);
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let bps = self.bytes_per_snp;
        let mut z = vec![0.0_f32; m_sub * k];
        let padded_n = (n + 3) & !3;
        let tile_bytes = padded_n >> 2;
        let x_padded_owned: Vec<f32> = if self.sample_identity && padded_n != n {
            let mut buf = vec![0.0_f32; k * padded_n];
            for col in 0..k {
                buf[col * padded_n..col * padded_n + n]
                    .copy_from_slice(&x_t[col * n..(col + 1) * n]);
            }
            buf
        } else {
            Vec::new()
        };
        let q_soa_identity: &[f32] = if self.sample_identity {
            if padded_n == n {
                &x_t[..k * n]
            } else {
                &x_padded_owned
            }
        } else {
            &[]
        };

        let mut phase1 = || {
            z.par_chunks_mut(k).enumerate().for_each(|(loc, z_row)| {
                let r = st + loc;
                let packed_row = &self.packed[r * bps..(r + 1) * bps];
                let lut = &self.luts[r * 4..(r + 1) * 4];
                if self.sample_identity {
                    let lut4 = [lut[0], lut[1], lut[2], lut[3]];
                    let mut t_acc = [0.0_f64; Self::FUSED_2BIT_MAX_K];
                    row_2bit_tile_dot_soa_dispatch(
                        &packed_row[..tile_bytes],
                        q_soa_identity,
                        padded_n,
                        k,
                        &lut4,
                        &mut t_acc[..k],
                        use_avx2,
                    );
                    for col in 0..k {
                        z_row[col] = t_acc[col] as f32;
                    }
                    return;
                }
                let mut g_blk = [0.0_f32; BLK_SAMPLES];
                let mut s0 = 0usize;
                while s0 < n {
                    let s1 = (s0 + BLK_SAMPLES).min(n);
                    let nb = s1 - s0;
                    for (j, &s) in self.sample_idx[s0..s1].iter().enumerate() {
                        let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                        g_blk[j] = lut[code as usize];
                    }
                    let g_slice = &g_blk[..nb];
                    for col in 0..k {
                        let x_slice = &x_t[col * n + s0..col * n + s1];
                        let mut dot = 0.0_f32;
                        for j in 0..nb {
                            dot += g_slice[j] * x_slice[j];
                        }
                        z_row[col] += dot;
                    }
                    s0 = s1;
                }
            });
        };
        if let Some(ref tp) = pool {
            tp.install(phase1);
        } else {
            phase1();
        }

        #[derive(Clone, Copy)]
        struct MutF32Ptr(*mut f32);
        unsafe impl Send for MutF32Ptr {}
        unsafe impl Sync for MutF32Ptr {}
        let out_ptr = MutF32Ptr(out_y_t.as_mut_ptr());
        let n_sblks = n.div_ceil(BLK_SAMPLES);
        let z_ref = z.as_slice();
        let phase2 = || {
            (0..n_sblks).into_par_iter().for_each(|sb| {
                let s0 = sb * BLK_SAMPLES;
                let s1 = (s0 + BLK_SAMPLES).min(n);
                let nb = s1 - s0;
                let base_ptr = out_ptr;
                if self.sample_identity {
                    let nb_pad = (nb + 3) & !3;
                    let b_start = s0 >> 2;
                    let b_end = b_start + (nb_pad >> 2);
                    let mut acc = vec![0.0_f32; k * nb_pad];
                    for loc in 0..m_sub {
                        let z_row = &z_ref[loc * k..(loc + 1) * k];
                        if !z_row.iter().any(|&v| v != 0.0_f32) {
                            continue;
                        }
                        let r = st + loc;
                        let lut = &self.luts[r * 4..(r + 1) * 4];
                        let lut4 = [lut[0], lut[1], lut[2], lut[3]];
                        let packed_row = &self.packed[r * bps..(r + 1) * bps];
                        row_2bit_tile_axpy_soa_dispatch(
                            &packed_row[b_start..b_end],
                            z_row,
                            &lut4,
                            &mut acc[..k * nb_pad],
                            nb_pad,
                            k,
                            use_avx2,
                        );
                    }
                    for col in 0..k {
                        unsafe {
                            let dst =
                                std::slice::from_raw_parts_mut(base_ptr.0.add(col * n + s0), nb);
                            dst.copy_from_slice(&acc[col * nb_pad..col * nb_pad + nb]);
                        }
                    }
                    return;
                }
                let mut acc = vec![0.0_f32; k * nb];
                for loc in 0..m_sub {
                    let z_row = &z_ref[loc * k..(loc + 1) * k];
                    if !z_row.iter().any(|&v| v != 0.0_f32) {
                        continue;
                    }
                    let r = st + loc;
                    let lut = &self.luts[r * 4..(r + 1) * 4];
                    let packed_row = &self.packed[r * bps..(r + 1) * bps];
                    for (j, &s) in self.sample_idx[s0..s1].iter().enumerate() {
                        let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                        let gv = lut[code as usize];
                        for col in 0..k {
                            acc[col * nb + j] += z_row[col] * gv;
                        }
                    }
                }
                for col in 0..k {
                    unsafe {
                        let dst =
                            std::slice::from_raw_parts_mut(base_ptr.0.add(col * n + s0), nb);
                        dst.copy_from_slice(&acc[col * nb..(col + 1) * nb]);
                    }
                }
            });
        };
        if let Some(ref tp) = pool {
            tp.install(phase2);
        } else {
            phase2();
        }
    }

    /// Subtracts each active column's excluded local LORO/LOCO region `G_q^T (G_q v_col)`
    /// from `ap_slice (k_act x n)` after a batched full-panel GPU Gram product
    /// `G_all^T (G_all V_act)`.
    ///
    /// - When every active column targets a distinct region (Step 4 PCG), runs in parallel
    ///   across columns with total work <= 1 pass over `G_1`.
    /// - When multiple columns share a region (`schur_cal` / `refine`), groups columns by
    ///   `region_id` and dispatches either `k=1..=8` 2-bit SIMD or tiled BLAS-3 `cblas_sgemm`
    ///   (zero-copy in-place `alpha=-1, beta=1` when the entire batch shares one region).
    fn subtract_excluded_regions_from_gram(
        &self,
        regions: &[LoroRegion],
        col_regions: &[usize],
        v_act_t: &[f32],
        ap_slice: &mut [f32],
        pool: &Option<Arc<rayon::ThreadPool>>,
    ) {
        let k_act = col_regions.len();
        let n = self.n;
        if k_act == 0 || n == 0 {
            return;
        }

        // Group columns by region_id (skipping regions with empty exclusion range).
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for (col, &rid) in col_regions.iter().enumerate() {
            let reg = &regions[rid];
            if reg.panel_start >= reg.panel_end {
                continue;
            }
            if let Some((_, cols)) = groups.iter_mut().find(|(r, _)| *r == rid) {
                cols.push(col);
            } else {
                groups.push((rid, vec![col]));
            }
        }
        if groups.is_empty() {
            return;
        }

        // Fast path A: all active columns have distinct regions (Step 4 batched LORO-PCG).
        if groups.iter().all(|(_, cols)| cols.len() == 1) {
            let bps = self.bytes_per_snp;
            let padded_n = (n + 3) & !3;
            let tile_bytes = padded_n >> 2;
            #[cfg(target_arch = "x86_64")]
            let use_avx2 =
                std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2 = false;
            const BLK_SAMPLES: usize = 1024;
            let mut run = || {
                ap_slice
                    .par_chunks_mut(n)
                    .enumerate()
                    .for_each(|(col, ap_row)| {
                        let reg = &regions[col_regions[col]];
                        let st = reg.panel_start;
                        let ed = reg.panel_end;
                        if st >= ed {
                            return;
                        }
                        let v_row = &v_act_t[col * n..(col + 1) * n];
                        if let Some(ref dense) = self.decoded_f32 {
                            for r in st..ed {
                                let g = &dense[r * n..(r + 1) * n];
                                let mut dot = 0.0_f64;
                                for i in 0..n {
                                    dot += (g[i] as f64) * (v_row[i] as f64);
                                }
                                let w = dot as f32;
                                if w != 0.0_f32 {
                                    for i in 0..n {
                                        ap_row[i] -= w * g[i];
                                    }
                                }
                            }
                            return;
                        }
                        if self.sample_identity {
                            let v_pad_owned: Vec<f32> = if padded_n != n {
                                let mut buf = vec![0.0_f32; padded_n];
                                buf[..n].copy_from_slice(v_row);
                                buf
                            } else {
                                Vec::new()
                            };
                            let v_pad_ref: &[f32] =
                                if padded_n == n { v_row } else { &v_pad_owned };
                            let mut z_local = vec![0.0_f32; ed - st];
                            for (loc, r) in (st..ed).enumerate() {
                                let lut = &self.luts[r * 4..(r + 1) * 4];
                                let lut4 = [lut[0], lut[1], lut[2], lut[3]];
                                let packed_row = &self.packed[r * bps..(r + 1) * bps];
                                let mut t_acc = [0.0_f64; 1];
                                row_2bit_tile_dot_soa_dispatch(
                                    &packed_row[..tile_bytes],
                                    v_pad_ref,
                                    padded_n,
                                    1,
                                    &lut4,
                                    &mut t_acc,
                                    use_avx2,
                                );
                                z_local[loc] = t_acc[0] as f32;
                            }
                            let mut acc = [0.0_f32; BLK_SAMPLES + 4];
                            let mut s0 = 0usize;
                            while s0 < n {
                                let s1 = (s0 + BLK_SAMPLES).min(n);
                                let nb = s1 - s0;
                                let nb_pad = (nb + 3) & !3;
                                let b_start = s0 >> 2;
                                let b_end = b_start + (nb_pad >> 2);
                                acc[..nb_pad].fill(0.0_f32);
                                for (loc, r) in (st..ed).enumerate() {
                                    let zr = z_local[loc];
                                    if zr == 0.0_f32 {
                                        continue;
                                    }
                                    let lut = &self.luts[r * 4..(r + 1) * 4];
                                    let lut4 = [lut[0], lut[1], lut[2], lut[3]];
                                    let packed_row = &self.packed[r * bps..(r + 1) * bps];
                                    let z_arr = [zr];
                                    row_2bit_tile_axpy_soa_dispatch(
                                        &packed_row[b_start..b_end],
                                        &z_arr,
                                        &lut4,
                                        &mut acc[..nb_pad],
                                        nb_pad,
                                        1,
                                        use_avx2,
                                    );
                                }
                                for j in 0..nb {
                                    ap_row[s0 + j] -= acc[j];
                                }
                                s0 = s1;
                            }
                            return;
                        }
                        for r in st..ed {
                            let lut = &self.luts[r * 4..(r + 1) * 4];
                            let packed_row = &self.packed[r * bps..(r + 1) * bps];
                            let mut dot = 0.0_f64;
                            for (i, &s) in self.sample_idx.iter().enumerate() {
                                let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                                dot += (lut[code as usize] as f64) * (v_row[i] as f64);
                            }
                            let w = dot as f32;
                            if w != 0.0_f32 {
                                let s_lut = [lut[0] * w, lut[1] * w, lut[2] * w, lut[3] * w];
                                for (i, &s) in self.sample_idx.iter().enumerate() {
                                    let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                                    ap_row[i] -= s_lut[code as usize];
                                }
                            }
                        }
                    });
            };
            if let Some(ref tp) = pool {
                tp.install(run);
            } else {
                run();
            }
            return;
        }

        // Fast path B: grouped subtraction by region_id (schur_cal / refine batches).
        let tile_rows = self.tile_rows_for_width(n);
        let mut tile_buf: Vec<f32> = Vec::new();
        let mut w_buf: Vec<f32> = Vec::new();
        let mut v_grp_buf: Vec<f32> = Vec::new();
        let mut sub_y_buf: Vec<f32> = Vec::new();

        for (rid, cols) in groups {
            let reg = &regions[rid];
            let st = reg.panel_start;
            let ed = reg.panel_end;
            let k_g = cols.len();
            let is_full_contiguous =
                k_g == k_act && cols.iter().enumerate().all(|(idx, &c)| c == idx);

            // Narrow group without f32 cache: reuse fused 2-bit SIMD subrange kernel.
            if self.decoded_f32.is_none() && k_g <= self.fused_2bit_max_k() {
                let v_grp_ref: &[f32] = if is_full_contiguous {
                    &v_act_t[..k_g * n]
                } else {
                    v_grp_buf.resize(k_g * n, 0.0_f32);
                    for (g_i, &col) in cols.iter().enumerate() {
                        v_grp_buf[g_i * n..(g_i + 1) * n]
                            .copy_from_slice(&v_act_t[col * n..(col + 1) * n]);
                    }
                    &v_grp_buf[..k_g * n]
                };
                sub_y_buf.resize(k_g * n, 0.0_f32);
                self.gram_subrange_mul_t_fused_2bit(
                    st,
                    ed,
                    v_grp_ref,
                    k_g,
                    &mut sub_y_buf[..k_g * n],
                    pool,
                );
                for (g_i, &col) in cols.iter().enumerate() {
                    let ap_row = &mut ap_slice[col * n..(col + 1) * n];
                    let sub_row = &sub_y_buf[g_i * n..(g_i + 1) * n];
                    for ii in 0..n {
                        ap_row[ii] -= sub_row[ii];
                    }
                }
                continue;
            }

            // Wide group or cached dense f32 panel: tiled BLAS-3 SGEMM.
            let v_grp_ref: &[f32] = if is_full_contiguous {
                &v_act_t[..k_g * n]
            } else {
                v_grp_buf.resize(k_g * n, 0.0_f32);
                for (g_i, &col) in cols.iter().enumerate() {
                    v_grp_buf[g_i * n..(g_i + 1) * n]
                        .copy_from_slice(&v_act_t[col * n..(col + 1) * n]);
                }
                &v_grp_buf[..k_g * n]
            };
            let max_blk = (ed - st).min(tile_rows);
            if self.decoded_f32.is_none() && tile_buf.len() < max_blk * n {
                tile_buf.resize(max_blk * n, 0.0_f32);
            }
            if w_buf.len() < max_blk * k_g {
                w_buf.resize(max_blk * k_g, 0.0_f32);
            }
            if !is_full_contiguous {
                sub_y_buf.resize(k_g * n, 0.0_f32);
            }

            let mut wrote_any = false;
            let mut blk_st = st;
            while blk_st < ed {
                let blk_ed = (blk_st + tile_rows).min(ed);
                let blk = blk_ed - blk_st;
                let tile_ref: &[f32] = if let Some(ref dense) = self.decoded_f32 {
                    &dense[blk_st * n..blk_ed * n]
                } else {
                    self.decode_block_into(blk_st, blk_ed, &mut tile_buf, pool);
                    &tile_buf[..blk * n]
                };
                unsafe {
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        blk as CblasInt,
                        k_g as CblasInt,
                        n as CblasInt,
                        1.0_f32,
                        tile_ref.as_ptr(),
                        n as CblasInt,
                        v_grp_ref.as_ptr(),
                        n as CblasInt,
                        0.0_f32,
                        w_buf.as_mut_ptr(),
                        k_g as CblasInt,
                    );
                }
                if is_full_contiguous {
                    // Zero-copy direct in-place subtraction into ap_slice.
                    unsafe {
                        cblas_sgemm_dispatch(
                            CBLAS_ROW_MAJOR,
                            CBLAS_TRANS,
                            CBLAS_NO_TRANS,
                            k_g as CblasInt,
                            n as CblasInt,
                            blk as CblasInt,
                            -1.0_f32,
                            w_buf.as_ptr(),
                            k_g as CblasInt,
                            tile_ref.as_ptr(),
                            n as CblasInt,
                            1.0_f32,
                            ap_slice.as_mut_ptr(),
                            n as CblasInt,
                        );
                    }
                } else {
                    let beta_acc = if wrote_any { 1.0_f32 } else { 0.0_f32 };
                    wrote_any = true;
                    unsafe {
                        cblas_sgemm_dispatch(
                            CBLAS_ROW_MAJOR,
                            CBLAS_TRANS,
                            CBLAS_NO_TRANS,
                            k_g as CblasInt,
                            n as CblasInt,
                            blk as CblasInt,
                            1.0_f32,
                            w_buf.as_ptr(),
                            k_g as CblasInt,
                            tile_ref.as_ptr(),
                            n as CblasInt,
                            beta_acc,
                            sub_y_buf.as_mut_ptr(),
                            n as CblasInt,
                        );
                    }
                }
                blk_st = blk_ed;
            }
            if !is_full_contiguous && wrote_any {
                for (g_i, &col) in cols.iter().enumerate() {
                    let ap_row = &mut ap_slice[col * n..(col + 1) * n];
                    let sub_row = &sub_y_buf[g_i * n..(g_i + 1) * n];
                    for ii in 0..n {
                        ap_row[ii] -= sub_row[ii];
                    }
                }
            }
        }
    }

    /// Fused 2-bit Gram-vector product `out_y_t (k x n) = (G_raw^T * G_raw) * X_t^T`,
    /// reading packed 2-bit bytes directly without materializing `f32` genotype tiles.
    /// When `regions_opt` is `Some((regions, col_regions))`, panel rows in
    /// `[reg.panel_start, reg.panel_end)` are excluded for each column (exact LORO/LOCO).
    fn gram_mul_t_fused_2bit(
        &self,
        x_t: &[f32],
        k: usize,
        regions_opt: Option<(&[LoroRegion], &[usize])>,
        z_buf: &mut Vec<f32>,
        out_y_t: &mut [f32],
        pool: &Option<Arc<rayon::ThreadPool>>,
    ) {
        const BLK_SAMPLES: usize = 1024;
        let n = self.n;
        let m1 = self.m1;
        if k == 0 || n == 0 {
            return;
        }
        if m1 == 0 {
            out_y_t[..k * n].fill(0.0_f32);
            return;
        }
        debug_assert!(k <= Self::FUSED_2BIT_MAX_K);
        debug_assert!(x_t.len() >= k * n);
        assert!(out_y_t.len() >= k * n);

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let bps = self.bytes_per_snp;
        let z_len = m1 * k;
        if z_buf.len() < z_len {
            z_buf.resize(z_len, 0.0_f32);
        }
        let z = &mut z_buf[..z_len];
        z.fill(0.0_f32);

        // For `sample_identity`, prepare a 4-sample-aligned SoA slice `q_soa (k x padded_n)`
        // (zero-copy when `n % 4 == 0`, tiny zero-padded copy otherwise) so both Phase 1
        // and Phase 2 run directly through the AVX2/FMA and aarch64 NEON 2-bit SIMD kernels.
        let padded_n = (n + 3) & !3;
        let tile_bytes = padded_n >> 2;
        let x_padded_owned: Vec<f32> = if self.sample_identity && padded_n != n {
            let mut buf = vec![0.0_f32; k * padded_n];
            for col in 0..k {
                buf[col * padded_n..col * padded_n + n]
                    .copy_from_slice(&x_t[col * n..(col + 1) * n]);
            }
            buf
        } else {
            Vec::new()
        };
        let q_soa_identity: &[f32] = if self.sample_identity {
            if padded_n == n {
                &x_t[..k * n]
            } else {
                &x_padded_owned
            }
        } else {
            &[]
        };

        // Phase 1: z[r, col] = G_raw[r, :] . X_t[col, :] directly from 2-bit packed bytes.
        let mut phase1 = || {
            z.par_chunks_mut(k).enumerate().for_each(|(r, z_row)| {
                let packed_row = &self.packed[r * bps..(r + 1) * bps];
                let lut = &self.luts[r * 4..(r + 1) * 4];
                let mut active_cols = [0usize; Self::FUSED_2BIT_MAX_K];
                let mut n_act = 0usize;
                if let Some((regions, col_regions)) = regions_opt {
                    for col in 0..k {
                        let reg = &regions[col_regions[col]];
                        if r < reg.panel_start || r >= reg.panel_end {
                            active_cols[n_act] = col;
                            n_act += 1;
                        }
                    }
                    if n_act == 0 {
                        return;
                    }
                } else {
                    for col in 0..k {
                        active_cols[col] = col;
                    }
                    n_act = k;
                }

                if self.sample_identity {
                    let lut4 = [lut[0], lut[1], lut[2], lut[3]];
                    let mut t_acc = [0.0_f64; Self::FUSED_2BIT_MAX_K];
                    row_2bit_tile_dot_soa_dispatch(
                        &packed_row[..tile_bytes],
                        q_soa_identity,
                        padded_n,
                        k,
                        &lut4,
                        &mut t_acc[..k],
                        use_avx2,
                    );
                    for &col in &active_cols[..n_act] {
                        z_row[col] = t_acc[col] as f32;
                    }
                    return;
                }

                if k == 1 {
                    let x0 = &x_t[..n];
                    let mut acc = 0.0_f32;
                    for (i, &s) in self.sample_idx.iter().enumerate() {
                        let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                        acc += lut[code as usize] * x0[i];
                    }
                    z_row[0] = acc;
                    return;
                }

                let mut g_blk = [0.0_f32; BLK_SAMPLES];
                let mut s0 = 0usize;
                while s0 < n {
                    let s1 = (s0 + BLK_SAMPLES).min(n);
                    let nb = s1 - s0;
                    for (j, &s) in self.sample_idx[s0..s1].iter().enumerate() {
                        let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                        g_blk[j] = lut[code as usize];
                    }
                    let g_slice = &g_blk[..nb];
                    for &col in &active_cols[..n_act] {
                        let x_slice = &x_t[col * n + s0..col * n + s1];
                        let mut dot = 0.0_f32;
                        for j in 0..nb {
                            dot += g_slice[j] * x_slice[j];
                        }
                        z_row[col] += dot;
                    }
                    s0 = s1;
                }
            });
        };
        if let Some(ref tp) = pool {
            tp.install(phase1);
        } else {
            phase1();
        }

        // Phase 2: out_y_t[col, s] = sum_r z[r, col] * G_raw[r, s], parallel over disjoint
        // sample blocks of BLK_SAMPLES (1024) so accumulators stay in L1/L2 cache.
        #[derive(Clone, Copy)]
        struct MutF32Ptr(*mut f32);
        unsafe impl Send for MutF32Ptr {}
        unsafe impl Sync for MutF32Ptr {}

        let out_ptr = MutF32Ptr(out_y_t.as_mut_ptr());
        let n_threads = pool
            .as_ref()
            .map(|tp| tp.current_num_threads())
            .unwrap_or_else(rayon::current_num_threads)
            .max(1);
        // Keep sample blocks byte-aligned (multiple of 4) so `s0 >> 2` is exact,
        // and split `n` across all threads so small/medium `n` never collapses to 1 thread.
        let target_blk = n.div_ceil(n_threads).max(64);
        let blk_samples = ((target_blk + 3) & !3).min(BLK_SAMPLES).max(4);
        let n_blocks = n.div_ceil(blk_samples);
        let phase2 = || {
            (0..n_blocks).into_par_iter().for_each(|blk_i| {
                let s0 = blk_i * blk_samples;
                let s1 = (s0 + blk_samples).min(n);
                let nb = s1 - s0;
                let base_ptr = out_ptr;

                if self.sample_identity {
                    let nb_pad = (nb + 3) & !3;
                    let b_start = s0 >> 2;
                    let b_end = b_start + (nb_pad >> 2);
                    let mut acc = vec![0.0_f32; k * nb_pad];
                    for r in 0..m1 {
                        let z_row = &z[r * k..(r + 1) * k];
                        if !z_row.iter().any(|&v| v != 0.0_f32) {
                            continue;
                        }
                        let lut = &self.luts[r * 4..(r + 1) * 4];
                        let lut4 = [lut[0], lut[1], lut[2], lut[3]];
                        let packed_row = &self.packed[r * bps..(r + 1) * bps];
                        row_2bit_tile_axpy_soa_dispatch(
                            &packed_row[b_start..b_end],
                            z_row,
                            &lut4,
                            &mut acc[..k * nb_pad],
                            nb_pad,
                            k,
                            use_avx2,
                        );
                    }
                    for col in 0..k {
                        unsafe {
                            let dst =
                                std::slice::from_raw_parts_mut(base_ptr.0.add(col * n + s0), nb);
                            dst.copy_from_slice(&acc[col * nb_pad..col * nb_pad + nb]);
                        }
                    }
                    return;
                }

                if k == 1 {
                    let mut acc = [0.0_f32; BLK_SAMPLES];
                    for r in 0..m1 {
                        let zr = z[r];
                        if zr == 0.0_f32 {
                            continue;
                        }
                        let lut = &self.luts[r * 4..(r + 1) * 4];
                        let s_lut = [lut[0] * zr, lut[1] * zr, lut[2] * zr, lut[3] * zr];
                        let packed_row = &self.packed[r * bps..(r + 1) * bps];
                        for (j, &s) in self.sample_idx[s0..s1].iter().enumerate() {
                            let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                            acc[j] += s_lut[code as usize];
                        }
                    }
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut(base_ptr.0.add(s0), nb);
                        dst.copy_from_slice(&acc[..nb]);
                    }
                    return;
                }

                let mut acc = vec![0.0_f32; k * nb];
                let mut g_blk = [0.0_f32; BLK_SAMPLES];
                for r in 0..m1 {
                    let z_row = &z[r * k..(r + 1) * k];
                    if !z_row.iter().any(|&v| v != 0.0_f32) {
                        continue;
                    }
                    let lut = &self.luts[r * 4..(r + 1) * 4];
                    let packed_row = &self.packed[r * bps..(r + 1) * bps];
                    for (j, &s) in self.sample_idx[s0..s1].iter().enumerate() {
                        let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                        g_blk[j] = lut[code as usize];
                    }
                    let g_slice = &g_blk[..nb];
                    for col in 0..k {
                        let zr = z_row[col];
                        if zr != 0.0_f32 {
                            let dst = &mut acc[col * nb..(col + 1) * nb];
                            for j in 0..nb {
                                dst[j] += zr * g_slice[j];
                            }
                        }
                    }
                }
                for col in 0..k {
                    unsafe {
                        let dst =
                            std::slice::from_raw_parts_mut(base_ptr.0.add(col * n + s0), nb);
                        dst.copy_from_slice(&acc[col * nb..(col + 1) * nb]);
                    }
                }
            });
        };
        if let Some(ref tp) = pool {
            tp.install(phase2);
        } else {
            phase2();
        }
    }

    /// Computes `out_y_t (k x n) = (G_raw^T * G_raw) * X_t^T` in one pass.
    /// Uses cached dense f32 BLAS-3 SGEMM when the full panel fits in the CPU tile budget,
    /// SIMD fused 2-bit for narrow batches (`k <= 8`), and tiled BLAS-3 SGEMM otherwise.
    fn gram_mul_t(
        &self,
        x_t: &[f32],
        k: usize,
        out_y_t: &mut [f32],
        pool: &Option<Arc<rayon::ThreadPool>>,
    ) {
        if k == 0 || self.n == 0 {
            return;
        }
        if self.m1 == 0 {
            out_y_t[..k * self.n].fill(0.0_f32);
            return;
        }
        let tile_rows = self.tile_rows_for_width(self.n);
        if let Some(ref dense) = self.decoded_f32 {
            let mut z_blk = vec![0.0_f32; tile_rows * k];
            let mut blk_st = 0usize;
            while blk_st < self.m1 {
                let blk_ed = (blk_st + tile_rows).min(self.m1);
                let blk = blk_ed - blk_st;
                let tile_ptr = unsafe { dense.as_ptr().add(blk_st * self.n) };
                let beta_acc = if blk_st == 0 { 0.0_f32 } else { 1.0_f32 };
                unsafe {
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        blk as CblasInt,
                        k as CblasInt,
                        self.n as CblasInt,
                        1.0_f32,
                        tile_ptr,
                        self.n as CblasInt,
                        x_t.as_ptr(),
                        self.n as CblasInt,
                        0.0_f32,
                        z_blk.as_mut_ptr(),
                        k as CblasInt,
                    );
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_TRANS,
                        CBLAS_NO_TRANS,
                        k as CblasInt,
                        self.n as CblasInt,
                        blk as CblasInt,
                        1.0_f32,
                        z_blk.as_ptr(),
                        k as CblasInt,
                        tile_ptr,
                        self.n as CblasInt,
                        beta_acc,
                        out_y_t.as_mut_ptr(),
                        self.n as CblasInt,
                    );
                }
                blk_st = blk_ed;
            }
            return;
        }
        if k <= self.fused_2bit_max_k() {
            let mut z_buf = Vec::new();
            self.gram_mul_t_fused_2bit(x_t, k, None, &mut z_buf, out_y_t, pool);
            return;
        }
        let mut tile_buf = vec![0.0_f32; tile_rows * self.n];
        let mut z_blk = vec![0.0_f32; tile_rows * k];
        let mut blk_st = 0usize;
        while blk_st < self.m1 {
            let blk_ed = (blk_st + tile_rows).min(self.m1);
            let blk = blk_ed - blk_st;
            self.decode_block_into(blk_st, blk_ed, &mut tile_buf, pool);
            let beta_acc = if blk_st == 0 { 0.0_f32 } else { 1.0_f32 };
            unsafe {
                cblas_sgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    blk as CblasInt,
                    k as CblasInt,
                    self.n as CblasInt,
                    1.0_f32,
                    tile_buf.as_ptr(),
                    self.n as CblasInt,
                    x_t.as_ptr(),
                    self.n as CblasInt,
                    0.0_f32,
                    z_blk.as_mut_ptr(),
                    k as CblasInt,
                );
                cblas_sgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_TRANS,
                    CBLAS_NO_TRANS,
                    k as CblasInt,
                    self.n as CblasInt,
                    blk as CblasInt,
                    1.0_f32,
                    z_blk.as_ptr(),
                    k as CblasInt,
                    tile_buf.as_ptr(),
                    self.n as CblasInt,
                    beta_acc,
                    out_y_t.as_mut_ptr(),
                    self.n as CblasInt,
                );
            }
            blk_st = blk_ed;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn estimate_h2_rhe_reg(
    panel: &PackedPanel,
    m1: usize,
    n: usize,
    y_perp: &[f64],
    q_t_f32: &[f32],
    c_eff: usize,
    gpu_panel: Option<(
        &Bed2BitGpuContext,
        Option<(&Bed2BitPackedMatrix, usize)>,
        usize,
        &[usize],
    )>,
    pool: &Option<Arc<rayon::ThreadPool>>,
) -> (f64, f64, f64, f64, f64, bool) {
    let df = (n.saturating_sub(c_eff)).max(1) as f64;
    let y_norm2: f64 = y_perp.iter().map(|&v| v * v).sum();
    if m1 == 0 || n <= c_eff || !y_norm2.is_finite() || y_norm2 <= 1e-20 {
        return (0.5, 1.0, 0.5, 0.5, df, false);
    }

    // Exact tr(K_perp) = (1/m1) * ||G_1||_F^2.
    let tr_k = panel.frob2() / (m1 as f64);

    // Randomized Hutchinson trace of K_perp^2 using projected Rademacher probes
    // (default B=32, overridable via JANUSX_MFLMM_RHE_PROBES).
    let b_probes = mflmm_rhe_probes_from_env();
    let y_f32: Vec<f32> = y_perp.iter().map(|&v| v as f32).collect();
    let mut state = 0x4D46_4C4D_4D5F_5248_u64;
    let mut z_t = vec![0.0_f32; b_probes * n];
    for b in 0..b_probes {
        let row = &mut z_t[b * n..(b + 1) * n];
        for v in row.iter_mut() {
            *v = if (splitmix64(&mut state) & 1) == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
        }
        project_out_f32(q_t_f32, c_eff, n, row);
    }

    // Share the PackedPanel GPU operator when active: pack y_perp (row 0) and all
    // Rademacher probes (rows 1..=b_probes) into a single batched Z^T Z call.
    let mut gpu_done = false;
    let mut y_k_y = 0.0_f64;
    let mut tr_k2 = 0.0_f64;
    if let Some((ctx, mat_opt, n_fam, sample_idx)) = gpu_panel {
        let k_batch = b_probes + 1;
        let mut batch_t = vec![0.0_f32; k_batch * n];
        batch_t[..n].copy_from_slice(&y_f32);
        batch_t[n..].copy_from_slice(&z_t);
        let mut kw_batch = vec![0.0_f32; k_batch * n];
        let mut gpu_v_rm = Vec::new();
        let mut gpu_y_f64 = Vec::new();
        if gpu_panel_ztz_f32(
            ctx,
            mat_opt,
            panel,
            n_fam,
            sample_idx,
            &batch_t,
            k_batch,
            &mut gpu_v_rm,
            &mut gpu_y_f64,
            &mut kw_batch,
            pool,
        )
        .is_ok()
        {
            let y_dot_ky: f64 = y_perp
                .iter()
                .zip(kw_batch[..n].iter())
                .map(|(&a, &b)| a * (b as f64))
                .sum();
            y_k_y = (y_dot_ky / (m1 as f64)).max(0.0);
            let mut kw_frob2 = 0.0_f64;
            for b in 0..b_probes {
                let row = &mut kw_batch[(b + 1) * n..(b + 2) * n];
                project_out_f32(q_t_f32, c_eff, n, row);
                kw_frob2 += row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
            }
            tr_k2 = kw_frob2 / ((b_probes as f64) * (m1 as f64) * (m1 as f64));
            gpu_done = true;
        }
    }
    if !gpu_done {
        // Exact y^T K_perp y = (1/m1) * ||G_1 y_perp||_2^2.
        let mut g1_y = vec![0.0_f32; m1];
        panel.mul_rhs_t(&y_f32, 1, &mut g1_y, pool);
        y_k_y = g1_y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (m1 as f64);

        let mut kw_t = vec![0.0_f32; b_probes * n];
        panel.gram_mul_t(&z_t, b_probes, &mut kw_t, pool);
        for b in 0..b_probes {
            project_out_f32(q_t_f32, c_eff, n, &mut kw_t[b * n..(b + 1) * n]);
        }
        let kw_frob2: f64 = kw_t.iter().map(|&v| (v as f64) * (v as f64)).sum();
        tr_k2 = kw_frob2 / ((b_probes as f64) * (m1 as f64) * (m1 as f64));
    }

    // Solve 2x2 RHE-reg normal equations:
    // [ tr_k2  tr_k ] [ sigma_g2 ] = [ y_k_y   ]
    // [ tr_k   df   ] [ sigma_e2 ]   [ y_norm2 ]
    let det = tr_k2 * df - tr_k * tr_k;
    let (mut sigma_g2, mut sigma_e2) = if det.is_finite() && det > 1e-12 {
        let sg = (df * y_k_y - tr_k * y_norm2) / det;
        let se = (tr_k2 * y_norm2 - tr_k * y_k_y) / det;
        (sg, se)
    } else {
        (0.5 * y_norm2 / df, 0.5 * y_norm2 / df)
    };

    let total_var = (y_norm2 / df).max(1e-12);
    let non_finite = !sigma_g2.is_finite() || !sigma_e2.is_finite();
    let raw_boundary = non_finite || sigma_g2 <= 0.0 || sigma_e2 <= 0.0;
    if non_finite {
        sigma_g2 = 0.5 * total_var;
        sigma_e2 = 0.5 * total_var;
    }
    let h2_raw = if sigma_g2 <= 0.0 {
        0.01
    } else if sigma_e2 <= 0.0 {
        0.99
    } else {
        sigma_g2 / (sigma_g2 + sigma_e2)
    };
    let hit_boundary = raw_boundary || h2_raw <= 0.02 || h2_raw >= 0.95;
    let h2 = h2_raw.clamp(0.01, 0.99);
    let delta = (1.0 - h2) / h2;
    sigma_g2 = h2 * total_var;
    sigma_e2 = (1.0 - h2) * total_var;
    (h2, delta, sigma_g2, sigma_e2, tr_k, hit_boundary)
}

/// Fast 1D Spectral REML variance-component estimation using the Nyström eigenbasis `(U_r, mu_r)`
/// and exact residual tail mean `lambda_tail`.
fn estimate_h2_spectral_reml(
    u_t_f32: &[f32],
    mu: &[f64],
    tr_k: f64,
    y_perp: &[f64],
    n: usize,
    c_eff: usize,
) -> (f64, f64, f64, f64) {
    let r = mu.len();
    let df = (n.saturating_sub(c_eff)).max(1) as f64;
    let y_norm2: f64 = y_perp.iter().map(|&v| v * v).sum();
    if r == 0 || !y_norm2.is_finite() || y_norm2 <= 1e-20 {
        let total_var = (y_norm2 / df).max(1e-12);
        return (0.5, 1.0, 0.5 * total_var, 0.5 * total_var);
    }

    let sum_mu: f64 = mu.iter().sum();
    let rem_df = (n.saturating_sub(c_eff + r)) as f64;
    let mu_min = mu.last().copied().unwrap_or(0.0).max(0.0);
    let lambda_tail = if rem_df > 0.0 {
        ((tr_k - sum_mu).max(0.0) / rem_df).min(mu_min)
    } else {
        0.0
    };

    let mut y_tilde_sq = Vec::with_capacity(r);
    let mut proj_norm2 = 0.0_f64;
    for k in 0..r {
        let u_row = &u_t_f32[k * n..(k + 1) * n];
        let mut dot = 0.0_f64;
        for i in 0..n {
            dot += (u_row[i] as f64) * y_perp[i];
        }
        let sq = dot * dot;
        y_tilde_sq.push(sq);
        proj_norm2 += sq;
    }
    let y_rem_sq = (y_norm2 - proj_norm2).max(0.0);

    let eval_nll = |log_delta: f64| -> (f64, f64) {
        let delta = log_delta.exp();
        let mut log_det = 0.0_f64;
        let mut quad = 0.0_f64;
        for k in 0..r {
            let denom = (mu[k] + delta).max(1e-15);
            log_det += denom.ln();
            quad += y_tilde_sq[k] / denom;
        }
        if rem_df > 0.0 {
            let denom_t = (lambda_tail + delta).max(1e-15);
            log_det += rem_df * denom_t.ln();
            quad += y_rem_sq / denom_t;
        }
        let quad_safe = quad.max(1e-30);
        (log_det + df * quad_safe.ln(), quad_safe)
    };

    // 41-point global grid over log(delta) in [ln(1e-3), ln(1e3)] + 40 golden-section steps.
    let lo_bound = (1e-3_f64).ln();
    let hi_bound = (1e3_f64).ln();
    const N_GRID: usize = 41;
    let step = (hi_bound - lo_bound) / ((N_GRID - 1) as f64);
    let mut best_idx = 0usize;
    let mut best_val = f64::INFINITY;
    for i in 0..N_GRID {
        let ld = lo_bound + (i as f64) * step;
        let (val, _) = eval_nll(ld);
        if val.is_finite() && val < best_val {
            best_val = val;
            best_idx = i;
        }
    }
    let mut a = if best_idx == 0 {
        lo_bound
    } else {
        lo_bound + ((best_idx - 1) as f64) * step
    };
    let mut b = if best_idx + 1 >= N_GRID {
        hi_bound
    } else {
        lo_bound + ((best_idx + 1) as f64) * step
    };
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut c = b - INV_PHI * (b - a);
    let mut d = a + INV_PHI * (b - a);
    let mut fc = eval_nll(c).0;
    let mut fd = eval_nll(d).0;
    for _ in 0..40 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - INV_PHI * (b - a);
            fc = eval_nll(c).0;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + INV_PHI * (b - a);
            fd = eval_nll(d).0;
        }
    }
    let delta_raw = (0.5 * (a + b)).exp();
    let h2 = (1.0 / (1.0 + delta_raw)).clamp(0.01, 0.99);
    let delta = (1.0 - h2) / h2;
    let (_, quad_opt) = eval_nll(delta.ln());
    let sigma_g2 = (quad_opt / df).max(1e-12);
    let sigma_e2 = (delta * sigma_g2).max(1e-12);
    (h2, delta, sigma_g2, sigma_e2)
}

/// Matrix-Free profile REML via stochastic Hutchinson trace + bracketed bisection on log(delta).
/// Uses fixed projected Rademacher probes (Common Random Numbers) packed with `y_perp` in a
/// single batched PCG call per bisection step so the score equation stays smooth.
#[allow(clippy::too_many_arguments)]
fn estimate_h2_matrix_free_reml(
    panel: &PackedPanel,
    m1: usize,
    n: usize,
    y_perp: &[f64],
    q_t_f32: &[f32],
    c_eff: usize,
    precond: &mut Option<NystromPreconditioner>,
    gpu_panel: Option<(
        &Bed2BitGpuContext,
        Option<(&Bed2BitPackedMatrix, usize)>,
        usize,
        &[usize],
    )>,
    pool: &Option<Arc<rayon::ThreadPool>>,
    fallback_h2: f64,
) -> Result<(f64, f64, f64, f64), String> {
    let df = (n.saturating_sub(c_eff)).max(1) as f64;
    let y_norm2: f64 = y_perp.iter().map(|&v| v * v).sum();
    let total_var = (y_norm2 / df).max(1e-12);
    if m1 == 0 || n <= c_eff || !y_norm2.is_finite() || y_norm2 <= 1e-20 {
        let h2 = fallback_h2.clamp(0.01, 0.99);
        let delta = (1.0 - h2) / h2;
        return Ok((h2, delta, h2 * total_var, (1.0 - h2) * total_var));
    }

    const REML_PCG_WORK_BUDGET_BYTES: usize = 512 * 1024 * 1024;
    let global_reg = [LoroRegion {
        chrom: String::new(),
        pos_end: i32::MAX,
        panel_start: 0,
        panel_end: 0,
    }];

    // Helper running one bracketed bisection pass with pure full-spectrum Hutchinson
    // trace probes (strictly independent of Nyström rank).
    let mut run_bisect_pass = |n_probes: usize,
                               lo_init: f64,
                               hi_init: f64,
                               n_steps: usize,
                               tol: f64,
                               max_iter: usize,
                               seed: u64|
     -> Result<Option<(f64, f64)>, String> {
        let k_batch = n_probes + 1;
        let mut rhs_t = vec![0.0_f32; k_batch * n];
        for i in 0..n {
            rhs_t[i] = y_perp[i] as f32;
        }
        let mut state = seed;
        for b in 0..n_probes {
            let row = &mut rhs_t[(b + 1) * n..(b + 2) * n];
            for v in row.iter_mut() {
                *v = if (splitmix64(&mut state) & 1) == 0 {
                    1.0_f32
                } else {
                    -1.0_f32
                };
            }
            project_out_f32(q_t_f32, c_eff, n, row);
        }
        let rhs_regs = vec![0usize; k_batch];

        let mut lo = lo_init;
        let mut hi = hi_init;
        let mut any_valid = false;
        for _ in 0..n_steps {
            let mid = 0.5 * (lo + hi);
            let delta_mid = mid.exp();
            if let Some(ref mut pr) = precond {
                pr.update_lambda(delta_mid)?;
            }
            let (quads, norm2s, _) = batched_loro_pcg_quad_and_norm2(
                panel,
                m1,
                n,
                &global_reg,
                q_t_f32,
                c_eff,
                delta_mid,
                precond,
                &rhs_t,
                &rhs_regs,
                tol,
                max_iter,
                pool,
                gpu_panel,
                REML_PCG_WORK_BUDGET_BYTES,
            )?;
            let y_dot_u = quads[0];
            let u_norm2 = norm2s[0];
            let mut probe_sum = 0.0_f64;
            let mut probe_cnt = 0usize;
            for &q in &quads[1..] {
                if q.is_finite() && q > 0.0 {
                    probe_sum += q;
                    probe_cnt += 1;
                }
            }
            let tr_vinv = if probe_cnt == 0 {
                f64::NAN
            } else {
                probe_sum / (probe_cnt as f64)
            };
            if !y_dot_u.is_finite()
                || y_dot_u <= 0.0
                || !u_norm2.is_finite()
                || !tr_vinv.is_finite()
            {
                break;
            }
            let score = tr_vinv - df * (u_norm2 / y_dot_u);
            if !score.is_finite() {
                break;
            }
            any_valid = true;
            if score < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if any_valid {
            Ok(Some((lo, hi)))
        } else {
            Ok(None)
        }
    };

    let ln_lo = (1.0_f64 / 99.0).ln();
    let ln_hi = (99.0_f64).ln();
    let Some((mut lo, mut hi)) = run_bisect_pass(
        16,
        ln_lo,
        ln_hi,
        10,
        5e-4,
        120,
        0x4D46_5245_4D4C_5052_u64,
    )? else {
        let h2 = fallback_h2.clamp(0.01, 0.99);
        let delta = (1.0 - h2) / h2;
        return Ok((h2, delta, h2 * total_var, (1.0 - h2) * total_var));
    };

    // Adaptive higher-probe refinement when landing near high/low h2 boundaries.
    let mid_p1 = 0.5 * (lo + hi);
    let h2_p1 = 1.0 / (1.0 + mid_p1.exp());
    if h2_p1 >= 0.90 || h2_p1 <= 0.05 || (n <= 256 && h2_p1 >= 0.85) {
        let ref_lo = (mid_p1 - 1.5).max(ln_lo);
        let ref_hi = (mid_p1 + 1.5).min(ln_hi);
        if let Some((lo2, hi2)) = run_bisect_pass(
            48,
            ref_lo,
            ref_hi,
            8,
            2e-4,
            160,
            0x4D46_5245_4D4C_4232_u64,
        )? {
            lo = lo2;
            hi = hi2;
        }
    }

    let delta_opt = (0.5 * (lo + hi)).exp();
    let h2 = (1.0 / (1.0 + delta_opt)).clamp(0.01, 0.99);
    let delta = (1.0 - h2) / h2;

    // Re-evaluate y^T V(delta)^{-1} y at the exact final delta so sigma_g2 / sigma_e2 match.
    if let Some(ref mut pr) = precond {
        pr.update_lambda(delta)?;
    }
    let y_f32: Vec<f32> = y_perp.iter().map(|&v| v as f32).collect();
    let (y_quad_final, _, _) = batched_loro_pcg_quad_and_norm2(
        panel,
        m1,
        n,
        &global_reg,
        q_t_f32,
        c_eff,
        delta,
        precond,
        &y_f32,
        &[0usize],
        1e-5,
        200,
        pool,
        gpu_panel,
        REML_PCG_WORK_BUDGET_BYTES,
    )?;
    let y_dot_u_opt = y_quad_final.first().copied().unwrap_or(f64::NAN);
    let (sigma_g2, sigma_e2) = if y_dot_u_opt.is_finite() && y_dot_u_opt > 0.0 {
        let sg = (y_dot_u_opt / df).max(1e-12);
        (sg, (delta * sg).max(1e-12))
    } else {
        (h2 * total_var, (1.0 - h2) * total_var)
    };
    Ok((h2, delta, sigma_g2, sigma_e2))
}

/// Cached restricted spectral decomposition of `P_X K_panel P_X` for a trait group,
/// enabling multi-trait reuse of `panel_exact_reml` without rebuilding `K_panel` or EVD.
struct PanelExactVcEvd {
    n: usize,
    mean_diag_k: f64,
    mu: Vec<f64>,        // length n_eff = n - c_eff (restricted eigenvalues >= 0)
    evecs_eff: Vec<f64>, // n_eff x n row-major: row k is restricted eigenvector k
}

/// Build the restricted spectral decomposition of `K_panel = (1 / m1) G_panel^T G_panel`
/// using `P_X K_panel P_X - alpha Q Q^T` so covariate eigenvectors strictly separate into
/// `evals[0..c_eff]` and restricted eigenvalues of `Q_perp^T K_panel Q_perp` occupy `evals[c_eff..n]`.
fn build_panel_exact_vc_evd(
    panel: &PackedPanel,
    m1: usize,
    n: usize,
    q_t_f64: &[f64],
    c_eff: usize,
    pool: &Option<Arc<rayon::ThreadPool>>,
) -> Result<PanelExactVcEvd, String> {
    if m1 == 0 || n <= c_eff {
        return Err("panel_exact_reml requires m1 > 0 and n > c_eff".to_string());
    }
    let mut gram_lower = vec![0.0_f64; n * n];
    let mut tile_scratch: Vec<f32> = Vec::new();
    let mut tile_gram_f32: Vec<f32> = Vec::new();
    ExactRefineCholeskyCache::accumulate_panel_gram_lower_f64(
        panel,
        0,
        m1,
        n,
        pool,
        &mut tile_scratch,
        &mut tile_gram_f32,
        &mut gram_lower,
    );
    drop(tile_scratch);
    drop(tile_gram_f32);

    let inv_m = 1.0_f64 / (m1 as f64);
    let mut diag_sum = 0.0_f64;
    let mut max_diag = 0.0_f64;
    for j in 0..n {
        let jn = j * n;
        let d = (gram_lower[jn + j] * inv_m).max(0.0);
        diag_sum += d;
        if d > max_diag {
            max_diag = d;
        }
        gram_lower[jn + j] = d;
        for i in (j + 1)..n {
            let val = gram_lower[jn + i] * inv_m;
            gram_lower[jn + i] = val;
            gram_lower[i * n + j] = val;
        }
    }
    let mean_diag_k = (diag_sum / (n as f64)).max(1e-12);

    // Form symmetric A = P_X K_panel P_X - alpha * Q Q^T in-place.
    // Since gram_lower is symmetric, col-major and row-major layouts are identical.
    if c_eff > 0 {
        let mut b_t = vec![0.0_f64; c_eff * n];
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_COL_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                n as CblasInt,
                c_eff as CblasInt,
                n as CblasInt,
                1.0_f64,
                gram_lower.as_ptr(),
                n as CblasInt,
                q_t_f64.as_ptr(),
                n as CblasInt,
                0.0_f64,
                b_t.as_mut_ptr(),
                n as CblasInt,
            );
        }
        let mut c_mat = vec![0.0_f64; c_eff * c_eff];
        for r in 0..c_eff {
            let qr = &q_t_f64[r * n..(r + 1) * n];
            for s in 0..c_eff {
                let bs = &b_t[s * n..(s + 1) * n];
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += qr[i] * bs[i];
                }
                c_mat[r * c_eff + s] = acc;
            }
        }
        let mut w_t = b_t;
        for r in 0..c_eff {
            let wr = &mut w_t[r * n..(r + 1) * n];
            for s in 0..c_eff {
                let coef = 0.5_f64 * c_mat[s * c_eff + r];
                if coef != 0.0 {
                    let qs = &q_t_f64[s * n..(s + 1) * n];
                    for i in 0..n {
                        wr[i] -= coef * qs[i];
                    }
                }
            }
        }
        let alpha_shift = max_diag.max(1.0) * 1e3 + 1e6;
        let mut apply_proj = || {
            gram_lower.par_chunks_mut(n).enumerate().for_each(|(j, col_j)| {
                for i in 0..n {
                    let mut sub = 0.0_f64;
                    for r in 0..c_eff {
                        let rn = r * n;
                        let qri = q_t_f64[rn + i];
                        let qrj = q_t_f64[rn + j];
                        sub += qri * w_t[rn + j] + w_t[rn + i] * qrj + alpha_shift * qri * qrj;
                    }
                    col_j[i] -= sub;
                }
            });
        };
        if let Some(ref tp) = pool {
            tp.install(apply_proj);
        } else {
            apply_proj();
        }
    }

    let (evals, evecs, _) = symmetric_eigh_f64_row_major(&gram_lower, n)?;
    drop(gram_lower);

    let n_eff = n - c_eff;
    let mut mu = Vec::with_capacity(n_eff);
    let mut evecs_eff = vec![0.0_f64; n_eff * n];
    for (row_idx, k) in (c_eff..n).enumerate() {
        mu.push(evals[k].max(0.0));
        let dst = &mut evecs_eff[row_idx * n..(row_idx + 1) * n];
        for i in 0..n {
            dst[i] = evecs[i * n + k];
        }
    }
    Ok(PanelExactVcEvd {
        n,
        mean_diag_k,
        mu,
        evecs_eff,
    })
}

/// Solve exact 1D profile REML from a cached `PanelExactVcEvd`.
/// Returns `(h2_report, delta_pcg, delta_raw, sigma_g2, sigma_e2)` where `sigma_g2`/`sigma_e2`
/// and `delta_raw` are strictly at the REML optimum, while `delta_pcg` is clamped for PCG stability.
fn solve_h2_from_panel_exact_vc_evd(
    evd: &PanelExactVcEvd,
    y_perp: &[f64],
    df: f64,
) -> (f64, f64, f64, f64, f64) {
    let y_norm2: f64 = y_perp.iter().map(|&v| v * v).sum();
    let total_var = (y_norm2 / df.max(1.0)).max(1e-12);
    let n_eff = evd.mu.len();
    if n_eff == 0 || !y_norm2.is_finite() || y_norm2 <= 1e-20 {
        return (0.5, evd.mean_diag_k, evd.mean_diag_k, 0.5 * total_var, 0.5 * total_var);
    }
    let n = evd.n;
    let mut y_tilde_sq = Vec::with_capacity(n_eff);
    for k in 0..n_eff {
        let row = &evd.evecs_eff[k * n..(k + 1) * n];
        let mut dot = 0.0_f64;
        for i in 0..n {
            dot += row[i] * y_perp[i];
        }
        y_tilde_sq.push(dot * dot);
    }

    let eval_nll = |log10_delta: f64| -> (f64, f64) {
        let delta = 10.0_f64.powf(log10_delta);
        let mut log_det = 0.0_f64;
        let mut quad = 0.0_f64;
        for j in 0..n_eff {
            let denom = (evd.mu[j] + delta).max(1e-15);
            log_det += denom.ln();
            quad += y_tilde_sq[j] / denom;
        }
        let quad_safe = quad.max(1e-30);
        (log_det + df * quad_safe.ln(), quad_safe)
    };

    // 61-point global grid over log10(delta) in [-5, 5] + 50 golden-section steps.
    let lo_bound = -5.0_f64;
    let hi_bound = 5.0_f64;
    const N_GRID: usize = 61;
    let step = (hi_bound - lo_bound) / ((N_GRID - 1) as f64);
    let mut best_idx = 0usize;
    let mut best_val = f64::INFINITY;
    for i in 0..N_GRID {
        let ld = lo_bound + (i as f64) * step;
        let (val, _) = eval_nll(ld);
        if val.is_finite() && val < best_val {
            best_val = val;
            best_idx = i;
        }
    }
    let mut a = if best_idx == 0 {
        lo_bound
    } else {
        lo_bound + ((best_idx - 1) as f64) * step
    };
    let mut b = if best_idx + 1 >= N_GRID {
        hi_bound
    } else {
        lo_bound + ((best_idx + 1) as f64) * step
    };
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut c = b - INV_PHI * (b - a);
    let mut d = a + INV_PHI * (b - a);
    let mut fc = eval_nll(c).0;
    let mut fd = eval_nll(d).0;
    for _ in 0..50 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - INV_PHI * (b - a);
            fc = eval_nll(c).0;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + INV_PHI * (b - a);
            fd = eval_nll(d).0;
        }
    }
    let log10_opt = 0.5 * (a + b);
    let delta_raw = 10.0_f64.powf(log10_opt);
    let h2_raw = evd.mean_diag_k / (evd.mean_diag_k + delta_raw);
    let h2_report = h2_raw.clamp(0.0, 0.99999);
    let h2_pcg = h2_raw.clamp(1e-4, 0.99);
    let delta_pcg = evd.mean_diag_k * (1.0 - h2_pcg) / h2_pcg;
    let (_, quad_opt) = eval_nll(delta_raw.log10());
    let sigma_g2 = (quad_opt / df.max(1.0)).max(1e-12);
    let sigma_e2 = (delta_raw * sigma_g2).max(1e-12);
    (h2_report, delta_pcg, delta_raw, sigma_g2, sigma_e2)
}

const MFLMM_MIN_WINDOW_BP: usize = 100_000;
const MFLMM_DEFAULT_MAX_REGIONS: usize = 128;

fn mflmm_max_regions_limit() -> usize {
    std::env::var("JANUSX_MFLMM_MAX_REGIONS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v >= 2)
        .unwrap_or(MFLMM_DEFAULT_MAX_REGIONS)
}

fn format_bp_human(bp: u128) -> String {
    if bp >= 1_000_000_000 && bp % 1_000_000_000 == 0 {
        format!("{}Gb", bp / 1_000_000_000)
    } else if bp >= 1_000_000 && bp % 1_000_000 == 0 {
        format!("{}Mb", bp / 1_000_000)
    } else if bp >= 1_000_000 && bp % 100_000 == 0 {
        format!("{:.1}Mb", (bp as f64) / 1_000_000.0)
    } else if bp >= 1_000 && bp % 1_000 == 0 {
        format!("{}kb", bp / 1_000)
    } else {
        format!("{bp}bp")
    }
}

/// Partitions panel SNPs into contiguous LOCO/LORO regions, either by equal SNP chunk count
/// per chromosome (`regions_per_chr > 0`) or by physical distance window (`region_window_bp > 0`).
/// Also returns a fast lookup map `chrom -> Vec<(pos_end, region_id)>` for full-genome scanning.
fn build_loro_regions(
    panel_sites: &[(String, i32)],
    regions_per_chr: usize,
    region_window_bp: usize,
) -> Result<(Vec<LoroRegion>, HashMap<String, Vec<(i32, usize)>>, usize), String> {
    let m1 = panel_sites.len();
    if regions_per_chr > 0 && region_window_bp > 0 {
        return Err(
            "mflmm cannot specify both chunk count (regions_per_chr) and physical window (region_window_bp) simultaneously"
                .to_string(),
        );
    }
    if regions_per_chr == 0 && region_window_bp == 0 {
        // Global non-LORO full-rank LMM mode (single region leaving out 0 SNPs).
        let regions = vec![LoroRegion {
            chrom: String::new(),
            pos_end: i32::MAX,
            panel_start: 0,
            panel_end: 0,
        }];
        return Ok((regions, HashMap::new(), 0));
    }
    if region_window_bp > 0 && region_window_bp < MFLMM_MIN_WINDOW_BP {
        return Err(format!(
            "mflmm physical window ({region_window_bp} bp) is below the minimum supported window of {MFLMM_MIN_WINDOW_BP} bp (100kb); use at least 100kb"
        ));
    }
    let rpc = regions_per_chr;
    let need_sorted_pos = region_window_bp > 0 || rpc >= 2;

    // Group contiguous chromosome runs and strictly validate that chromosomes are not interleaved
    // (and positions are non-decreasing within each chromosome when splitting into LORO regions).
    let mut chr_runs: Vec<(String, usize, usize)> = Vec::new();
    let mut seen_chrs: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut idx = 0usize;
    while idx < m1 {
        let chr = panel_sites[idx].0.clone();
        if !seen_chrs.insert(chr.clone()) {
            return Err(format!(
                "mflmm LOCO/LORO requires BIM/panel SNPs to be grouped contiguously by chromosome (chromosome '{chr}' appears in multiple non-contiguous blocks); sort the PLINK fileset by chromosome and position first"
            ));
        }
        let st = idx;
        idx += 1;
        while idx < m1 && panel_sites[idx].0 == chr {
            if need_sorted_pos && panel_sites[idx].1 < panel_sites[idx - 1].1 {
                return Err(format!(
                    "mflmm LORO requires non-decreasing physical positions within chromosome '{chr}' (saw {} before {})",
                    panel_sites[idx - 1].1,
                    panel_sites[idx].1
                ));
            }
            idx += 1;
        }
        chr_runs.push((chr, st, idx));
    }

    // In strict LOCO mode (regions_per_chr == 1), a single-chromosome panel has an empty
    // leave-one-chromosome-out complement; reject instead of silently splitting the chromosome.
    if region_window_bp == 0 && rpc == 1 && chr_runs.len() < 2 {
        return Err(
            "mflmm LOCO mode (-mflmm 1) requires at least 2 distinct chromosomes in the panel so the leave-one-chromosome-out complement is non-empty; use Global mode (-mflmm 0) or LORO (-mflmm >=2 or physical window)"
                .to_string(),
        );
    }

    let n_chrs = chr_runs.len();
    let total_span_bp: u128 = chr_runs
        .iter()
        .map(|&(_, st, ed)| {
            let p0 = i64::from(panel_sites[st].1);
            let p1 = i64::from(panel_sites[ed - 1].1);
            p1.saturating_sub(p0).max(0) as u128
        })
        .sum();

    let mut regions: Vec<LoroRegion> = Vec::new();
    if region_window_bp > 0 {
        let win_bp_i64 = i64::try_from(region_window_bp).unwrap_or(i64::MAX);
        for (chr, st, ed) in chr_runs {
            let chr_first_idx = regions.len();
            let mut cur_st = st;
            while cur_st < ed {
                let win_start = i64::from(panel_sites[cur_st].1);
                let win_limit = win_start.saturating_add(win_bp_i64);
                let mut cur_ed = cur_st + 1;
                while cur_ed < ed && i64::from(panel_sites[cur_ed].1) < win_limit {
                    cur_ed += 1;
                }
                // Never split identical (chrom, pos) records across two adjacent LORO regions.
                while cur_ed < ed && panel_sites[cur_ed].1 == panel_sites[cur_ed - 1].1 {
                    cur_ed += 1;
                }
                let pos_end = if cur_ed >= ed {
                    i32::MAX
                } else {
                    i32::try_from(win_limit.saturating_sub(1))
                        .unwrap_or(i32::MAX)
                        .max(panel_sites[cur_ed - 1].1)
                };
                regions.push(LoroRegion {
                    chrom: chr.clone(),
                    pos_end,
                    panel_start: cur_st,
                    panel_end: cur_ed,
                });
                cur_st = cur_ed;
            }
            if regions.len() > chr_first_idx {
                if let Some(last) = regions.last_mut() {
                    last.pos_end = i32::MAX;
                }
            }
        }
    } else {
        for (chr, st, ed) in chr_runs {
            let len = ed - st;
            let k_reg = if rpc == 1 {
                1
            } else if len >= rpc * 2 {
                rpc
            } else if len >= 4 {
                2
            } else {
                1
            };
            let chr_first_idx = regions.len();
            let mut cur_st = st;
            for r in 0..k_reg {
                if cur_st >= ed {
                    break;
                }
                let mut cur_ed = if r + 1 == k_reg {
                    ed
                } else {
                    let raw_ed = (st + ((r + 1) * len) / k_reg).max(cur_st + 1).min(ed);
                    let mut adj = raw_ed;
                    // Never split identical (chrom, pos) records across two adjacent LORO regions.
                    while adj < ed && panel_sites[adj].1 == panel_sites[adj - 1].1 {
                        adj += 1;
                    }
                    adj
                };
                if cur_ed > ed {
                    cur_ed = ed;
                }
                if cur_ed > cur_st {
                    let pos_end = if cur_ed >= ed {
                        i32::MAX
                    } else {
                        panel_sites[cur_ed - 1].1
                    };
                    regions.push(LoroRegion {
                        chrom: chr.clone(),
                        pos_end,
                        panel_start: cur_st,
                        panel_end: cur_ed,
                    });
                    cur_st = cur_ed;
                }
            }
            if regions.len() > chr_first_idx {
                if let Some(last) = regions.last_mut() {
                    last.pos_end = i32::MAX;
                }
            }
        }
    }

    let max_regions = mflmm_max_regions_limit();
    if regions.len() > max_regions {
        if n_chrs > max_regions {
            return Err(format!(
                "mflmm LOCO/LORO generated {} regions across {} chromosomes/scaffolds, exceeding the limit of {} because the panel itself has more chromosomes/scaffolds ({}) than the cap; set JANUSX_MFLMM_MAX_REGIONS={} (or higher) to override, or use Global mode (-mflmm 0)",
                regions.len(),
                n_chrs,
                max_regions,
                n_chrs,
                n_chrs
            ));
        } else if region_window_bp > 0 {
            let raw_suggest = if total_span_bp > 0 {
                total_span_bp.div_ceil(max_regions as u128)
            } else {
                (region_window_bp as u128).saturating_mul(2)
            };
            let step: u128 = if raw_suggest >= 1_000_000 { 1_000_000 } else { 100_000 };
            let suggest_bp = raw_suggest
                .max(MFLMM_MIN_WINDOW_BP as u128)
                .div_ceil(step)
                .saturating_mul(step);
            return Err(format!(
                "mflmm physical window ({}) generated {} regions across {} chromosomes, exceeding the limit of {} (set JANUSX_MFLMM_MAX_REGIONS to override); increase the window to at least ~{} or use chunk mode (-mflmm <k>)",
                format_bp_human(region_window_bp as u128),
                regions.len(),
                n_chrs,
                max_regions,
                format_bp_human(suggest_bp)
            ));
        } else {
            let suggest_k = (max_regions / n_chrs.max(1)).max(1);
            return Err(format!(
                "mflmm chunk mode (-mflmm {rpc}) generated {} regions across {} chromosomes, exceeding the limit of {} (set JANUSX_MFLMM_MAX_REGIONS to override); reduce chunks per chromosome to <= {suggest_k}",
                regions.len(),
                n_chrs,
                max_regions
            ));
        }
    }

    if regions.iter().any(|reg| reg.panel_end.saturating_sub(reg.panel_start) >= m1) {
        return Err(
            "mflmm LOCO/LORO produced a region covering the entire panel (empty complement); use Global mode (-mflmm 0), a smaller window, or more panel SNPs"
                .to_string(),
        );
    }

    let mut lookup: HashMap<String, Vec<(i32, usize)>> = HashMap::new();
    for (rid, reg) in regions.iter().enumerate() {
        lookup
            .entry(reg.chrom.clone())
            .or_default()
            .push((reg.pos_end, rid));
    }
    // Dedicated full-background fallback region for chromosomes without any panel coverage,
    // so unmapped chromosomes never drop an unrelated chromosome's panel block.
    let fallback_region_id = regions.len();
    regions.push(LoroRegion {
        chrom: String::new(),
        pos_end: i32::MAX,
        panel_start: 0,
        panel_end: 0,
    });
    Ok((regions, lookup, fallback_region_id))
}

#[inline]
fn resolve_loro_region(
    lookup: &HashMap<String, Vec<(i32, usize)>>,
    chrom: &str,
    pos: i32,
    fallback_region_id: usize,
) -> usize {
    if let Some(entries) = lookup.get(chrom) {
        let idx = entries.partition_point(|&(pos_end, _)| pos_end < pos);
        if let Some(&(_, rid)) = entries.get(idx) {
            return rid;
        }
        if let Some(&(_, last_rid)) = entries.last() {
            return last_rid;
        }
    }
    fallback_region_id
}

/// Computes `out_ap_t(k, n) = Z_panel^T * (Z_panel * p_act_t(k, n)^T)` on GPU using the
/// resident 2-bit panel matrix (scatter/gather over `sample_idx` into `n_fam`).
/// Because `P_X` is symmetric idempotent and callers satisfy `P_X p = p` and project `out_ap_t`,
/// `(Z_panel P_X)^T (Z_panel P_X p) = P_X Z_panel^T (Z_panel p)` identically.
#[allow(clippy::too_many_arguments)]
fn gpu_panel_ztz_f32(
    ctx: &Bed2BitGpuContext,
    mat_opt: Option<(&Bed2BitPackedMatrix, usize)>,
    panel: &PackedPanel,
    n_fam: usize,
    sample_idx: &[usize],
    p_act_t: &[f32],
    k: usize,
    v_rm_buf: &mut Vec<f32>,
    y_f64_buf: &mut Vec<f64>,
    out_ap_t: &mut [f32],
    pool: &Option<Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    let n = sample_idx.len();
    if k == 0 || n == 0 || panel.m1 == 0 {
        return Ok(());
    }
    // Size column tiles dynamically from live GPU VRAM budget so high-VRAM GPUs
    // process large batches (e.g. Nyström k=512, tail_cal k=16) in minimal passes
    // while low-VRAM GPUs safely tile without OOM. Automatically halves k_blk on error.
    let reserve: u64 = if mat_opt.is_some() {
        512 * 1024 * 1024
    } else {
        640 * 1024 * 1024
    };
    let usable = ctx.gpu_budget_bytes().saturating_sub(reserve);
    let per_col = (n_fam.saturating_mul(16)).max(1) as u64;
    let raw_k = ((usable / 2) / per_col).max(1) as usize;
    let aligned_k = if raw_k >= 32 {
        (raw_k / 32) * 32
    } else if raw_k >= 16 {
        (raw_k / 16) * 16
    } else {
        raw_k
    };
    let mut k_blk = aligned_k.clamp(1, k);
    let stream_rows = ((128 * 1024 * 1024) / panel.bytes_per_snp.max(1))
        .clamp(1, panel.m1.max(1));
    let identity_full = panel.sample_identity && n == n_fam;
    let mut col_st = 0usize;
    while col_st < k {
        let kc = (k - col_st).min(k_blk);
        let need = n_fam.saturating_mul(kc);
        if v_rm_buf.len() < need {
            v_rm_buf.resize(need, 0.0_f32);
        } else if !identity_full {
            v_rm_buf[..need].fill(0.0_f32);
        }
        if y_f64_buf.len() < need {
            y_f64_buf.resize(need, 0.0_f64);
        }
        if panel.sample_identity {
            if kc == 1 {
                v_rm_buf[..n].copy_from_slice(&p_act_t[col_st * n..(col_st + 1) * n]);
            } else {
                let v_slice = &mut v_rm_buf[..n * kc];
                let mut scatter = || {
                    v_slice.par_chunks_mut(kc).enumerate().for_each(|(i, dst)| {
                        for c in 0..kc {
                            dst[c] = p_act_t[(col_st + c) * n + i];
                        }
                    });
                };
                if let Some(ref tp) = pool {
                    tp.install(scatter);
                } else {
                    scatter();
                }
            }
        } else {
            for (i, &sid) in sample_idx.iter().enumerate() {
                let dst = &mut v_rm_buf[sid * kc..(sid + 1) * kc];
                for c in 0..kc {
                    dst[c] = p_act_t[(col_st + c) * n + i];
                }
            }
        }
        let gpu_res = if let Some((mat, res_rows)) = mat_opt {
            let mut res = ctx.ztz_resident_f64(
                mat,
                &v_rm_buf[..need],
                kc,
                &mut y_f64_buf[..need],
                false,
            );
            if res.is_ok() && res_rows < panel.m1 {
                let mut blk_st = res_rows;
                while blk_st < panel.m1 {
                    let blk_ed = (blk_st + stream_rows).min(panel.m1);
                    let bps = panel.bytes_per_snp;
                    res = ctx.ztz_chunk_f64(
                        &panel.packed[blk_st * bps..blk_ed * bps],
                        bps,
                        None,
                        &panel.luts[blk_st * 4..blk_ed * 4],
                        blk_ed - blk_st,
                        n_fam,
                        &v_rm_buf[..need],
                        kc,
                        &mut y_f64_buf[..need],
                        true,
                    );
                    if res.is_err() {
                        break;
                    }
                    blk_st = blk_ed;
                }
            }
            res
        } else {
            let mut res = Ok(());
            let mut blk_st = 0usize;
            while blk_st < panel.m1 {
                let blk_ed = (blk_st + stream_rows).min(panel.m1);
                let bps = panel.bytes_per_snp;
                res = ctx.ztz_chunk_f64(
                    &panel.packed[blk_st * bps..blk_ed * bps],
                    bps,
                    None,
                    &panel.luts[blk_st * 4..blk_ed * 4],
                    blk_ed - blk_st,
                    n_fam,
                    &v_rm_buf[..need],
                    kc,
                    &mut y_f64_buf[..need],
                    blk_st > 0,
                );
                if res.is_err() {
                    break;
                }
                blk_st = blk_ed;
            }
            res
        };
        if let Err(err) = gpu_res {
            if kc > 1 {
                k_blk = (kc / 2).max(1);
                continue;
            }
            return Err(err);
        }
        let y_slice = &y_f64_buf[..need];
        let out_slice = &mut out_ap_t[col_st * n..(col_st + kc) * n];
        if panel.sample_identity {
            let mut gather = || {
                out_slice
                    .par_chunks_mut(n)
                    .enumerate()
                    .for_each(|(c, dst)| {
                        for i in 0..n {
                            dst[i] = y_slice[i * kc + c] as f32;
                        }
                    });
            };
            if let Some(ref tp) = pool {
                tp.install(gather);
            } else {
                gather();
            }
        } else {
            let mut gather = || {
                out_slice
                    .par_chunks_mut(n)
                    .enumerate()
                    .for_each(|(c, dst)| {
                        for (i, &sid) in sample_idx.iter().enumerate() {
                            dst[i] = y_slice[sid * kc + c] as f32;
                        }
                    });
            };
            if let Some(ref tp) = pool {
                tp.install(gather);
            } else {
                gather();
            }
        }
        col_st += kc;
    }
    Ok(())
}

/// Batched BLAS-3 (or GPU 2-bit resident/streaming) PCG solver returning exact quadratic forms
/// `b_j^T (K_{-q_j} + delta * I)^{-1} b_j` for a batch of covariate-projected RHS vectors
/// Applies the exact LORO/Global LMM covariance operator
/// `A_q v = P_X ( (1 / M_{-q}) G_{-q}^T G_{-q} v + delta * v )`
/// to `k_act` vectors packed row-major in `v_act_t` (`k_act x n`), writing `ap_slice` (`k_act x n`).
#[allow(clippy::too_many_arguments)]
fn apply_loro_operator_batch(
    panel: &PackedPanel,
    m1: usize,
    n: usize,
    regions: &[LoroRegion],
    col_regions: &[usize],
    q_t_f32: &[f32],
    c_eff: usize,
    delta_f32: f32,
    v_act_t: &[f32],
    can_use_gpu: bool,
    gpu_panel: Option<(
        &Bed2BitGpuContext,
        Option<(&Bed2BitPackedMatrix, usize)>,
        usize,
        &[usize],
    )>,
    pool: &Option<Arc<rayon::ThreadPool>>,
    w_all: &mut Vec<f32>,
    gpu_v_rm: &mut Vec<f32>,
    gpu_y_f64: &mut Vec<f64>,
    ap_slice: &mut [f32],
) {
    let k_act = col_regions.len();
    if k_act == 0 {
        return;
    }
    let mut used_gpu = false;
    if can_use_gpu {
        if let Some((ctx, mat_opt, n_fam, sample_idx)) = gpu_panel {
            if gpu_panel_ztz_f32(
                ctx,
                mat_opt,
                panel,
                n_fam,
                sample_idx,
                &v_act_t[..k_act * n],
                k_act,
                gpu_v_rm,
                gpu_y_f64,
                ap_slice,
                pool,
            )
            .is_ok()
            {
                let has_exclusions = col_regions
                    .iter()
                    .any(|&q| regions[q].panel_end > regions[q].panel_start);
                if has_exclusions {
                    panel.subtract_excluded_regions_from_gram(
                        regions,
                        col_regions,
                        &v_act_t[..k_act * n],
                        ap_slice,
                        pool,
                    );
                }
                used_gpu = true;
            }
        }
    }
    if !used_gpu {
        if panel.decoded_f32.is_none() && k_act <= panel.fused_2bit_max_k() {
            panel.gram_mul_t_fused_2bit(
                &v_act_t[..k_act * n],
                k_act,
                Some((regions, col_regions)),
                w_all,
                ap_slice,
                pool,
            );
        } else {
            // Use pre-decoded dense f32 panel when cached in RAM (zero per-iter decoding),
            // otherwise stream 2-bit PackedPanel in adaptive CPU tiles (`gpu_v_rm`).
            let tile_rows = panel.tile_rows_for_width(n);
            if panel.decoded_f32.is_none() && gpu_v_rm.len() < tile_rows * n {
                gpu_v_rm.resize(tile_rows * n, 0.0_f32);
            }
            if w_all.len() < tile_rows * k_act {
                w_all.resize(tile_rows * k_act, 0.0_f32);
            }
            let has_exclusions = col_regions
                .iter()
                .any(|&q| regions[q].panel_end > regions[q].panel_start);
            let uniform_excluded_reg = if has_exclusions
                && col_regions.iter().all(|&q| q == col_regions[0])
            {
                let reg = &regions[col_regions[0]];
                (reg.panel_end > reg.panel_start).then_some(reg)
            } else {
                None
            };
            let mut wrote_any = false;
            let mut blk_st = 0usize;
            while blk_st < m1 {
                let blk_ed = (blk_st + tile_rows).min(m1);
                if let Some(reg) = uniform_excluded_reg {
                    if blk_st >= reg.panel_start && blk_ed <= reg.panel_end {
                        blk_st = blk_ed;
                        continue;
                    }
                }
                let blk = blk_ed - blk_st;
                let tile_ref: &[f32] = if let Some(ref dense) = panel.decoded_f32 {
                    &dense[blk_st * n..blk_ed * n]
                } else {
                    panel.decode_block_into(blk_st, blk_ed, gpu_v_rm, pool);
                    &gpu_v_rm[..blk * n]
                };
                let beta_acc = if wrote_any { 1.0_f32 } else { 0.0_f32 };
                wrote_any = true;
                unsafe {
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        blk as CblasInt,
                        k_act as CblasInt,
                        n as CblasInt,
                        1.0_f32,
                        tile_ref.as_ptr(),
                        n as CblasInt,
                        v_act_t.as_ptr(),
                        n as CblasInt,
                        0.0_f32,
                        w_all.as_mut_ptr(),
                        k_act as CblasInt,
                    );
                }
                // Zero excluded region rows in w_all BEFORE the second SGEMM to avoid
                // add-then-subtract catastrophic cancellation in low-delta LOCO solves.
                if has_exclusions {
                    for (col, &q) in col_regions.iter().enumerate() {
                        let reg = &regions[q];
                        let ov_st = blk_st.max(reg.panel_start);
                        let ov_ed = blk_ed.min(reg.panel_end);
                        if ov_st < ov_ed {
                            for row_i in ov_st..ov_ed {
                                w_all[(row_i - blk_st) * k_act + col] = 0.0_f32;
                            }
                        }
                    }
                }
                unsafe {
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_TRANS,
                        CBLAS_NO_TRANS,
                        k_act as CblasInt,
                        n as CblasInt,
                        blk as CblasInt,
                        1.0_f32,
                        w_all.as_ptr(),
                        k_act as CblasInt,
                        tile_ref.as_ptr(),
                        n as CblasInt,
                        beta_acc,
                        ap_slice.as_mut_ptr(),
                        n as CblasInt,
                    );
                }
                blk_st = blk_ed;
            }
            if !wrote_any {
                ap_slice.fill(0.0_f32);
            }
        }
    }
    let mut finish_ap = || {
        ap_slice
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(col, ap_row)| {
                let q = col_regions[col];
                let reg = &regions[q];
                let m_q = reg.panel_end - reg.panel_start;
                let m_minus = (m1 - m_q).max(1) as f32;
                let inv_m = 1.0_f32 / m_minus;
                let v_row = &v_act_t[col * n..(col + 1) * n];
                for ii in 0..n {
                    ap_row[ii] = ap_row[ii] * inv_m + delta_f32 * v_row[ii];
                }
                project_out_f32(q_t_f32, c_eff, n, ap_row);
            });
    };
    if let Some(ref tp) = pool {
        tp.install(finish_ap);
    } else {
        finish_ap();
    }
}

/// Full `f64` batched LORO operator `A_q v = (K_{-q} + delta I) v` used exclusively
/// for true-residual verification in Stage 1 PCG so ill-conditioned low-delta solves
/// are never blocked by `f32` GEMM rounding floors.
#[allow(clippy::too_many_arguments)]
fn apply_loro_operator_batch_f64(
    panel: &PackedPanel,
    m1: usize,
    n: usize,
    regions: &[LoroRegion],
    col_regions: &[usize],
    q_t_f64: &[f64],
    c_eff: usize,
    delta: f64,
    v_act_t: &[f64],
    pool: &Option<Arc<rayon::ThreadPool>>,
    ax_slice: &mut [f64],
) {
    let k_act = col_regions.len();
    if k_act == 0 {
        return;
    }
    let tile_rows = panel.tile_rows_for_width(n).min(m1).max(1);
    let mut tile_f32 = if panel.decoded_f32.is_none() {
        vec![0.0_f32; tile_rows * n]
    } else {
        Vec::new()
    };
    let mut tile_f64 = vec![0.0_f64; tile_rows * n];
    let mut w_f64 = vec![0.0_f64; tile_rows * k_act];
    let has_exclusions = col_regions
        .iter()
        .any(|&q| regions[q].panel_end > regions[q].panel_start);
    let mut blk_st = 0usize;
    while blk_st < m1 {
        let blk_ed = (blk_st + tile_rows).min(m1);
        let blk = blk_ed - blk_st;
        let tile_ref: &[f32] = if let Some(ref dense) = panel.decoded_f32 {
            &dense[blk_st * n..blk_ed * n]
        } else {
            panel.decode_block_into(blk_st, blk_ed, &mut tile_f32, pool);
            &tile_f32[..blk * n]
        };
        for i in 0..(blk * n) {
            tile_f64[i] = tile_ref[i] as f64;
        }
        let beta_acc = if blk_st == 0 { 0.0_f64 } else { 1.0_f64 };
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                blk as CblasInt,
                k_act as CblasInt,
                n as CblasInt,
                1.0_f64,
                tile_f64.as_ptr(),
                n as CblasInt,
                v_act_t.as_ptr(),
                n as CblasInt,
                0.0_f64,
                w_f64.as_mut_ptr(),
                k_act as CblasInt,
            );
        }
        if has_exclusions {
            for (col, &q) in col_regions.iter().enumerate() {
                let reg = &regions[q];
                let ov_st = blk_st.max(reg.panel_start);
                let ov_ed = blk_ed.min(reg.panel_end);
                if ov_st < ov_ed {
                    for row_i in ov_st..ov_ed {
                        w_f64[(row_i - blk_st) * k_act + col] = 0.0_f64;
                    }
                }
            }
        }
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                k_act as CblasInt,
                n as CblasInt,
                blk as CblasInt,
                1.0_f64,
                w_f64.as_ptr(),
                k_act as CblasInt,
                tile_f64.as_ptr(),
                n as CblasInt,
                beta_acc,
                ax_slice.as_mut_ptr(),
                n as CblasInt,
            );
        }
        blk_st = blk_ed;
    }
    let mut finish_ax = || {
        ax_slice
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(col, ax_row)| {
                let q = col_regions[col];
                let reg = &regions[q];
                let m_q = reg.panel_end - reg.panel_start;
                let inv_m = 1.0_f64 / ((m1 - m_q).max(1) as f64);
                let v_row = &v_act_t[col * n..(col + 1) * n];
                for ii in 0..n {
                    ax_row[ii] = ax_row[ii] * inv_m + delta * v_row[ii];
                }
                project_out_f64(q_t_f64, c_eff, n, ax_row);
            });
    };
    if let Some(ref tp) = pool {
        tp.install(finish_ax);
    } else {
        finish_ax();
    }
}

/// `rhs_t` (`k_total x n`, row-major f32).
#[allow(clippy::too_many_arguments)]
fn batched_loro_pcg_quad_forms(
    panel: &PackedPanel,
    m1: usize,
    n: usize,
    regions: &[LoroRegion],
    q_t_f32: &[f32],
    c_eff: usize,
    delta: f64,
    precond: &mut Option<NystromPreconditioner>,
    rhs_t: &[f32],
    rhs_regions: &[usize],
    tol: f64,
    max_iter: usize,
    pool: &Option<Arc<rayon::ThreadPool>>,
    gpu_panel: Option<(
        &Bed2BitGpuContext,
        Option<(&Bed2BitPackedMatrix, usize)>,
        usize,
        &[usize],
    )>,
    work_budget_bytes: usize,
) -> Result<(Vec<f64>, f64), String> {
    let (quad_out, _, avg_iters) = batched_loro_pcg_quad_and_norm2(
        panel,
        m1,
        n,
        regions,
        q_t_f32,
        c_eff,
        delta,
        precond,
        rhs_t,
        rhs_regions,
        tol,
        max_iter,
        pool,
        gpu_panel,
        work_budget_bytes,
    )?;
    Ok((quad_out, avg_iters))
}

/// Batched LORO-PCG returning both quadratic forms `b_j^T x_j` and solution norms `||x_j||_2^2`.
#[allow(clippy::too_many_arguments)]
fn batched_loro_pcg_quad_and_norm2(
    panel: &PackedPanel,
    m1: usize,
    n: usize,
    regions: &[LoroRegion],
    q_t_f32: &[f32],
    c_eff: usize,
    delta: f64,
    precond: &mut Option<NystromPreconditioner>,
    rhs_t: &[f32],
    rhs_regions: &[usize],
    tol: f64,
    max_iter: usize,
    pool: &Option<Arc<rayon::ThreadPool>>,
    gpu_panel: Option<(
        &Bed2BitGpuContext,
        Option<(&Bed2BitPackedMatrix, usize)>,
        usize,
        &[usize],
    )>,
    work_budget_bytes: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    if max_iter == 0 {
        return Err("mflmm PCG quadratic-form solver requires max_iter >= 1".to_string());
    }
    if !tol.is_finite() || tol <= 0.0 || tol >= 1.0 {
        return Err(format!(
            "mflmm PCG quadratic-form solver requires 0 < tol < 1, got {tol}"
        ));
    }
    let k_total = rhs_regions.len();
    if k_total == 0 {
        return Ok((Vec::new(), Vec::new(), 0.0));
    }
    // Allow overriding PCG workspace budget via JANUSX_MFLMM_PCG_WORK_MB.
    // Calibration calls pass a larger budget (e.g. 512 MiB) so GPU solves all 16-32 RHS in 1 batch
    // instead of repeating panel reads; refinement keeps a tight 48 MiB budget.
    let budget_bytes = std::env::var("JANUSX_MFLMM_PCG_WORK_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&mb| mb > 0)
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(work_budget_bytes.max(1));
    const MAX_RESIDUAL_RESTARTS: usize = 3;
    let eff_max_iter = if delta < 0.1 {
        max_iter.max(160)
    } else {
        max_iter
    };
    let delta_f32 = delta as f32;
    let mut quad_out = vec![f64::NAN; k_total];
    let mut norm2_out = vec![f64::NAN; k_total];
    let mut total_iters = 0usize;
    let can_use_gpu = gpu_panel.is_some();
    let gpu_n_fam = gpu_panel.map(|g| g.2).unwrap_or(n);
    // Account for all 6 simultaneous length-n f32 vectors per active RHS (x, r, z, p, p_act, ap_all)
    // plus either GPU temp buffers (3 * n_fam f32 equiv) or tiled CPU `w_all` (tile_rows f32).
    let tile_rows = panel.tile_rows_for_width(n);
    let bytes_per_rhs = 6usize
        .saturating_mul(n)
        .saturating_add(if can_use_gpu {
            3usize.saturating_mul(gpu_n_fam)
        } else {
            tile_rows
        })
        .saturating_mul(std::mem::size_of::<f32>())
        .max(1);
    let batch_k = (budget_bytes / bytes_per_rhs).clamp(1, 256);

    let batch_cap = k_total.min(batch_k);
    let mut p_act_t = vec![0.0_f32; batch_cap * n];
    let mut col_regs: Vec<usize> = Vec::with_capacity(batch_cap);
    let mut w_all = if can_use_gpu {
        Vec::new()
    } else {
        vec![0.0_f32; tile_rows * batch_cap]
    };
    let mut ap_all_t = vec![0.0_f32; batch_cap * n];
    let mut gpu_v_rm: Vec<f32> = Vec::new();
    let mut gpu_y_f64: Vec<f64> = Vec::new();

    let mut start = 0usize;
    while start < k_total {
        check_ctrlc()?;
        let end = (start + batch_k).min(k_total);
        let k = end - start;

        let mut x_batch: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0_f32; n]).collect();
        let mut r_batch: Vec<Vec<f32>> = (0..k)
            .map(|j| rhs_t[(start + j) * n..(start + j + 1) * n].to_vec())
            .collect();
        let mut z_batch: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0_f32; n]).collect();
        let mut p_batch: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0_f32; n]).collect();
        let mut rz_old = vec![0.0_f64; k];
        let mut b_norm = vec![0.0_f64; k];
        let mut tiny_rhs = vec![1e-30_f64; k];
        let mut iters_batch = vec![0usize; k];
        let mut rec_converged = vec![false; k];
        let mut true_converged = vec![false; k];
        let mut active: Vec<usize> = Vec::with_capacity(k);

        for j in 0..k {
            let r_j = &r_batch[j];
            let bn = r_j
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            b_norm[j] = bn;
            if !bn.is_finite() {
                continue;
            }
            if bn <= 1e-15 {
                rec_converged[j] = true;
                true_converged[j] = true;
                continue;
            }
            let tiny_j = (1e-20_f64 * bn * bn).max(1e-300_f64);
            tiny_rhs[j] = tiny_j;
            let rz = if let Some(ref mut pr) = precond {
                pr.apply(r_j, &mut z_batch[j])?;
                project_out_f32(q_t_f32, c_eff, n, &mut z_batch[j]);
                r_j.iter()
                    .zip(z_batch[j].iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum::<f64>()
            } else {
                z_batch[j].copy_from_slice(r_j);
                bn * bn
            };
            if !rz.is_finite() || rz <= tiny_j {
                continue;
            }
            p_batch[j].copy_from_slice(&z_batch[j]);
            rz_old[j] = rz;
            active.push(j);
        }

        let mut step = 0usize;
        for restart in 0..=MAX_RESIDUAL_RESTARTS {
            while !active.is_empty() && step < eff_max_iter {
                if (step & 3) == 0 {
                    check_ctrlc()?;
                }
                step += 1;
                let k_act = active.len();
                col_regs.clear();
                for (col, &j) in active.iter().enumerate() {
                    p_act_t[col * n..(col + 1) * n].copy_from_slice(&p_batch[j]);
                    col_regs.push(rhs_regions[start + j]);
                }
                let ap_slice = &mut ap_all_t[..k_act * n];
                apply_loro_operator_batch(
                    panel,
                    m1,
                    n,
                    regions,
                    &col_regs,
                    q_t_f32,
                    c_eff,
                    delta_f32,
                    &p_act_t[..k_act * n],
                    can_use_gpu,
                    gpu_panel,
                    pool,
                    &mut w_all,
                    &mut gpu_v_rm,
                    &mut gpu_y_f64,
                    ap_slice,
                );

                let mut next_active = Vec::with_capacity(k_act);
                for (col, &j) in active.iter().enumerate() {
                    let ap = &ap_slice[col * n..(col + 1) * n];
                    let p_j = &p_batch[j];
                    let denom: f64 = p_j
                        .iter()
                        .zip(ap.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum();
                    let tiny_j = tiny_rhs[j];
                    if !denom.is_finite() || denom <= tiny_j {
                        continue;
                    }
                    let alpha = (rz_old[j] / denom) as f32;
                    let x_j = &mut x_batch[j];
                    let r_j = &mut r_batch[j];
                    let mut rr_new = 0.0_f64;
                    for ii in 0..n {
                        x_j[ii] += alpha * p_j[ii];
                        let ri = r_j[ii] - alpha * ap[ii];
                        r_j[ii] = ri;
                        rr_new += (ri as f64) * (ri as f64);
                    }
                    iters_batch[j] += 1;
                    let rel_res = rr_new.sqrt() / b_norm[j];
                    if rel_res.is_finite() && rel_res <= tol {
                        rec_converged[j] = true;
                        continue;
                    }
                    if iters_batch[j] >= eff_max_iter {
                        continue;
                    }
                    let rz_new = if let Some(ref mut pr) = precond {
                        let z_j = &mut z_batch[j];
                        pr.apply(r_j, z_j)?;
                        project_out_f32(q_t_f32, c_eff, n, z_j);
                        r_j.iter()
                            .zip(z_j.iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum::<f64>()
                    } else {
                        z_batch[j].copy_from_slice(r_j);
                        rr_new
                    };
                    if !rz_new.is_finite() || rz_new <= tiny_j {
                        continue;
                    }
                    let beta = (rz_new / rz_old[j].max(tiny_j)) as f32;
                    let z_j = &z_batch[j];
                    let p_mut = &mut p_batch[j];
                    for ii in 0..n {
                        p_mut[ii] = z_j[ii] + beta * p_mut[ii];
                    }
                    rz_old[j] = rz_new;
                    next_active.push(j);
                }
                active = next_active;
            }

            // Verify true residual ||b - A x|| / ||b|| on all recursively-converged RHS entries.
            let verify_idx: Vec<usize> = (0..k)
                .filter(|&j| rec_converged[j] && !true_converged[j])
                .collect();
            if verify_idx.is_empty() {
                break;
            }
            let k_ver = verify_idx.len();
            col_regs.clear();
            for (col, &j) in verify_idx.iter().enumerate() {
                project_out_f32(q_t_f32, c_eff, n, &mut x_batch[j]);
                p_act_t[col * n..(col + 1) * n].copy_from_slice(&x_batch[j]);
                col_regs.push(rhs_regions[start + j]);
            }
            let ax_slice = &mut ap_all_t[..k_ver * n];
            apply_loro_operator_batch(
                panel,
                m1,
                n,
                regions,
                &col_regs,
                q_t_f32,
                c_eff,
                delta_f32,
                &p_act_t[..k_ver * n],
                can_use_gpu,
                gpu_panel,
                pool,
                &mut w_all,
                &mut gpu_v_rm,
                &mut gpu_y_f64,
                ax_slice,
            );

            let mut restart_active = Vec::new();
            for (col, &j) in verify_idx.iter().enumerate() {
                let rhs_j = &rhs_t[(start + j) * n..(start + j + 1) * n];
                let ax_j = &ax_slice[col * n..(col + 1) * n];
                let r_j = &mut r_batch[j];
                let mut true_rr = 0.0_f64;
                for ii in 0..n {
                    let diff = (rhs_j[ii] as f64) - (ax_j[ii] as f64);
                    r_j[ii] = diff as f32;
                    true_rr += diff * diff;
                }
                let true_rel_res = true_rr.sqrt() / b_norm[j];
                if true_rel_res.is_finite() && true_rel_res <= tol {
                    true_converged[j] = true;
                } else if restart < MAX_RESIDUAL_RESTARTS && iters_batch[j] < eff_max_iter {
                    rec_converged[j] = false;
                    let rz_new = if let Some(ref mut pr) = precond {
                        let z_j = &mut z_batch[j];
                        pr.apply(r_j, z_j)?;
                        project_out_f32(q_t_f32, c_eff, n, z_j);
                        r_j.iter()
                            .zip(z_j.iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum::<f64>()
                    } else {
                        z_batch[j].copy_from_slice(r_j);
                        true_rr
                    };
                    if rz_new.is_finite() && rz_new > tiny_rhs[j] {
                        p_batch[j].copy_from_slice(&z_batch[j]);
                        rz_old[j] = rz_new;
                        restart_active.push(j);
                    }
                }
            }
            if restart_active.is_empty() {
                break;
            }
            active = restart_active;
        }

        for j in 0..k {
            if !true_converged[j] {
                quad_out[start + j] = f64::NAN;
                norm2_out[start + j] = f64::NAN;
            } else {
                let rhs_j = &rhs_t[(start + j) * n..(start + j + 1) * n];
                let x_j = &x_batch[j];
                let dot: f64 = rhs_j
                    .iter()
                    .zip(x_j.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let xn2: f64 = x_j.iter().map(|&v| (v as f64) * (v as f64)).sum();
                quad_out[start + j] = if dot.is_finite() && dot >= 0.0 {
                    dot
                } else {
                    f64::NAN
                };
                norm2_out[start + j] = if xn2.is_finite() && xn2 >= 0.0 {
                    xn2
                } else {
                    f64::NAN
                };
            }
            total_iters += iters_batch[j];
        }
        start = end;
    }
    Ok((
        quad_out,
        norm2_out,
        (total_iters as f64) / (k_total.max(1) as f64),
    ))
}

/// Lazy, bounded-memory exact Cholesky cache for refinement quadratic forms
/// `d_exact(g) = g^T (P K_{-q} P + delta I)^{-1} g = ||L_q^{-1} g||_2^2`.
///
/// Active only when `n <= JANUSX_MFLMM_EXACT_CHOL_MAX_N` (default `4096`), `n*n*8 <= 128 MiB`,
/// and `m1 > n / 2` so that one-time Gram + per-region Cholesky + batched `DTRSM` replaces
/// tens of thousands of `O(m1 * n)` PCG matvecs with exact `O(n^2)` triangular solves.
/// For large `n` (> 4096), this stays disabled and MFLMM remains strictly matrix-free.
struct ExactRefineCholeskyCache {
    enabled: bool,
    gram_total_lower: Option<Vec<f64>>,
    cached_region: Option<(usize, Vec<f64>)>,
    tile_scratch: Vec<f32>,
    tile_gram_f32: Vec<f32>,
}

impl ExactRefineCholeskyCache {
    fn new(n: usize, m1: usize) -> Self {
        let max_n = std::env::var("JANUSX_MFLMM_EXACT_CHOL_MAX_N")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4096);
        let mat_bytes = n
            .checked_mul(n)
            .and_then(|nn| nn.checked_mul(std::mem::size_of::<f64>()))
            .unwrap_or(usize::MAX);
        let enabled = n > 0 && n <= max_n && m1 > n / 2 && mat_bytes <= 128 * 1024 * 1024;
        Self {
            enabled,
            gram_total_lower: None,
            cached_region: None,
            tile_scratch: Vec::new(),
            tile_gram_f32: Vec::new(),
        }
    }

    #[inline]
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn accumulate_panel_gram_lower_f64(
        panel: &PackedPanel,
        row_start: usize,
        row_end: usize,
        n: usize,
        pool: &Option<Arc<rayon::ThreadPool>>,
        tile_scratch: &mut Vec<f32>,
        tile_gram_f32: &mut Vec<f32>,
        out_lower_f64: &mut [f64],
    ) {
        out_lower_f64.fill(0.0_f64);
        if row_start >= row_end || n == 0 {
            return;
        }
        let tile_rows = panel.tile_rows_for_width(n);
        if panel.decoded_f32.is_none() && tile_scratch.len() < tile_rows * n {
            tile_scratch.resize(tile_rows * n, 0.0_f32);
        }
        if tile_gram_f32.len() < n * n {
            tile_gram_f32.resize(n * n, 0.0_f32);
        }
        let mut blk_st = row_start;
        while blk_st < row_end {
            let blk_ed = (blk_st + tile_rows).min(row_end);
            let blk = blk_ed - blk_st;
            let tile_ref: &[f32] = if let Some(ref dense) = panel.decoded_f32 {
                &dense[blk_st * n..blk_ed * n]
            } else {
                panel.decode_block_into(blk_st, blk_ed, tile_scratch, pool);
                &tile_scratch[..blk * n]
            };
            // Row-major `blk x n` tile is col-major `n x blk` A = T^T (lda = n),
            // so SSYRK(COL_MAJOR, LOWER, NO_TRANS) computes lower(T^T T).
            unsafe {
                cblas_ssyrk_dispatch(
                    CBLAS_COL_MAJOR,
                    CBLAS_LOWER,
                    CBLAS_NO_TRANS,
                    n as CblasInt,
                    blk as CblasInt,
                    1.0_f32,
                    tile_ref.as_ptr(),
                    n as CblasInt,
                    0.0_f32,
                    tile_gram_f32.as_mut_ptr(),
                    n as CblasInt,
                );
            }
            let tile_g = &tile_gram_f32[..n * n];
            let mut add_tile = || {
                out_lower_f64
                    .par_chunks_mut(n)
                    .enumerate()
                    .for_each(|(j, dst_col)| {
                        let src_col = &tile_g[j * n..(j + 1) * n];
                        for i in j..n {
                            dst_col[i] += src_col[i] as f64;
                        }
                    });
            };
            if let Some(ref tp) = pool {
                tp.install(add_tile);
            } else {
                add_tile();
            }
            blk_st = blk_ed;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn factor_for_region(
        &mut self,
        q: usize,
        panel: &PackedPanel,
        m1: usize,
        n: usize,
        regions: &[LoroRegion],
        q_t_f64: &[f64],
        c_eff: usize,
        delta: f64,
        pool: &Option<Arc<rayon::ThreadPool>>,
    ) -> Result<&[f64], String> {
        if let Some((cached_q, _)) = self.cached_region {
            if cached_q == q {
                return Ok(self.cached_region.as_ref().unwrap().1.as_slice());
            }
        }
        if self.gram_total_lower.is_none() {
            let mut gram_total = vec![0.0_f64; n * n];
            Self::accumulate_panel_gram_lower_f64(
                panel,
                0,
                m1,
                n,
                pool,
                &mut self.tile_scratch,
                &mut self.tile_gram_f32,
                &mut gram_total,
            );
            self.gram_total_lower = Some(gram_total);
        }
        let reg = &regions[q];
        let m_q = reg.panel_end.saturating_sub(reg.panel_start);
        let inv_m = 1.0_f64 / (m1.saturating_sub(m_q).max(1) as f64);

        let mut a_q = vec![0.0_f64; n * n];
        if m_q > 0 {
            Self::accumulate_panel_gram_lower_f64(
                panel,
                reg.panel_start,
                reg.panel_end,
                n,
                pool,
                &mut self.tile_scratch,
                &mut self.tile_gram_f32,
                &mut a_q,
            );
            let g_tot = self.gram_total_lower.as_ref().unwrap();
            for j in 0..n {
                let jn = j * n;
                for i in j..n {
                    let val = (g_tot[jn + i] - a_q[jn + i]) * inv_m;
                    a_q[jn + i] = val;
                    a_q[i * n + j] = val;
                }
            }
        } else {
            let g_tot = self.gram_total_lower.as_ref().unwrap();
            for j in 0..n {
                let jn = j * n;
                for i in j..n {
                    let val = g_tot[jn + i] * inv_m;
                    a_q[jn + i] = val;
                    a_q[i * n + j] = val;
                }
            }
        }

        // Project out covariates: P K_{-q} P = K_{-q} - Q W^T - W Q^T, where
        // B = K_{-q} Q, C = Q^T B, W = B - 0.5 Q C.
        if c_eff > 0 {
            let mut b_t = vec![0.0_f64; c_eff * n];
            unsafe {
                cblas_dgemm_dispatch(
                    CBLAS_COL_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_NO_TRANS,
                    n as CblasInt,
                    c_eff as CblasInt,
                    n as CblasInt,
                    1.0_f64,
                    a_q.as_ptr(),
                    n as CblasInt,
                    q_t_f64.as_ptr(),
                    n as CblasInt,
                    0.0_f64,
                    b_t.as_mut_ptr(),
                    n as CblasInt,
                );
            }
            let mut c_mat = vec![0.0_f64; c_eff * c_eff];
            for r in 0..c_eff {
                let qr = &q_t_f64[r * n..(r + 1) * n];
                for s in 0..c_eff {
                    let bs = &b_t[s * n..(s + 1) * n];
                    let mut acc = 0.0_f64;
                    for i in 0..n {
                        acc += qr[i] * bs[i];
                    }
                    c_mat[r * c_eff + s] = acc;
                }
            }
            let mut w_t = b_t;
            for r in 0..c_eff {
                let wr = &mut w_t[r * n..(r + 1) * n];
                for s in 0..c_eff {
                    let coef = 0.5_f64 * c_mat[s * c_eff + r];
                    if coef != 0.0 {
                        let qs = &q_t_f64[s * n..(s + 1) * n];
                        for i in 0..n {
                            wr[i] -= coef * qs[i];
                        }
                    }
                }
            }
            let mut apply_proj = || {
                a_q.par_chunks_mut(n).enumerate().for_each(|(j, col_j)| {
                    for i in j..n {
                        let mut sub = 0.0_f64;
                        for r in 0..c_eff {
                            let rn = r * n;
                            sub += q_t_f64[rn + i] * w_t[rn + j]
                                + w_t[rn + i] * q_t_f64[rn + j];
                        }
                        col_j[i] -= sub;
                    }
                    col_j[j] += delta;
                });
            };
            if let Some(ref tp) = pool {
                tp.install(apply_proj);
            } else {
                apply_proj();
            }
        } else {
            for i in 0..n {
                a_q[i * n + i] += delta;
            }
        }

        let n_threads = pool
            .as_ref()
            .map(|tp| tp.current_num_threads())
            .unwrap_or_else(rayon::current_num_threads);
        dense_cholesky_lower_col_major_inplace(
            &mut a_q,
            n,
            pool.as_ref().map(|tp| tp.as_ref()),
            n_threads,
        )?;
        self.cached_region = Some((q, a_q));
        Ok(self.cached_region.as_ref().unwrap().1.as_slice())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_quad_forms(
        &mut self,
        panel: &PackedPanel,
        m1: usize,
        n: usize,
        regions: &[LoroRegion],
        q_t_f64: &[f64],
        c_eff: usize,
        delta: f64,
        rhs_t: &[f32],
        rhs_regions: &[usize],
        pool: &Option<Arc<rayon::ThreadPool>>,
    ) -> Result<Vec<f64>, String> {
        let k_total = rhs_regions.len();
        if k_total == 0 {
            return Ok(Vec::new());
        }
        let mut by_region: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
        for (idx, &q) in rhs_regions.iter().enumerate() {
            by_region.entry(q).or_default().push(idx);
        }
        let mut quad_out = vec![f64::NAN; k_total];
        const CHUNK_K: usize = 256;
        let mut rhs_f64 = vec![0.0_f64; CHUNK_K.min(k_total) * n];
        for (q, idxs) in by_region {
            let l_q = self.factor_for_region(
                q,
                panel,
                m1,
                n,
                regions,
                q_t_f64,
                c_eff,
                delta,
                pool,
            )?;
            let mut pos = 0usize;
            while pos < idxs.len() {
                check_ctrlc()?;
                let end = (pos + CHUNK_K).min(idxs.len());
                let k_blk = end - pos;
                let rhs_slice = &mut rhs_f64[..k_blk * n];
                for (c, &idx) in idxs[pos..end].iter().enumerate() {
                    let src = &rhs_t[idx * n..(idx + 1) * n];
                    let dst = &mut rhs_slice[c * n..(c + 1) * n];
                    for i in 0..n {
                        dst[i] = src[i] as f64;
                    }
                    if c_eff > 0 {
                        project_out_f64(q_t_f64, c_eff, n, dst);
                    }
                }
                unsafe {
                    cblas_dtrsm_dispatch(
                        CBLAS_COL_MAJOR,
                        CBLAS_LEFT,
                        CBLAS_LOWER,
                        CBLAS_NO_TRANS,
                        CBLAS_DIAG_NON_UNIT,
                        n as CblasInt,
                        k_blk as CblasInt,
                        1.0_f64,
                        l_q.as_ptr(),
                        n as CblasInt,
                        rhs_slice.as_mut_ptr(),
                        n as CblasInt,
                    );
                }
                for (c, &idx) in idxs[pos..end].iter().enumerate() {
                    let col = &rhs_slice[c * n..(c + 1) * n];
                    let dot: f64 = col.iter().map(|&v| v * v).sum();
                    quad_out[idx] = if dot.is_finite() && dot >= 0.0 {
                        dot
                    } else {
                        f64::NAN
                    };
                }
                pos = end;
            }
        }
        Ok(quad_out)
    }
}

/// Core matrix-free full-rank LORO-LMM driver (callable from Rust tests).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mflmm_bed_to_tsv(
    bed_prefix: &str,
    sample_idx: &[usize],
    y: &[f64],
    x_cov: &[f64],
    n_cov: usize,
    out_tsv: &str,
    maf_min: f64,
    miss_max: f64,
    het_max: f64,
    max_panel_snps: usize,
    regions_per_chr: usize,
    pcg_tol: f64,
    pcg_max_iter: usize,
    threads: usize,
) -> Result<MflmmSummary, String> {
    run_mflmm_bed_to_tsv_with_progress(
        bed_prefix,
        sample_idx,
        y,
        x_cov,
        n_cov,
        out_tsv,
        maf_min,
        miss_max,
        het_max,
        max_panel_snps,
        regions_per_chr,
        0,
        pcg_tol,
        pcg_max_iter,
        threads,
        false,
        &[],
        None,
        0,
        None,
        None,
    )
}

/// Core matrix-free full-rank LORO-LMM driver with optional scan progress callback.
#[allow(clippy::too_many_arguments)]
/// Lightweight spectral basis transferred across missingness groups to warm-start
/// Nyström subspace iteration without keeping two resident GPU panels alive.
pub(crate) struct MflmmWarmBasis {
    sample_idx: Vec<usize>,
    u_t_f32: Vec<f32>,
    eff_r: usize,
}

/// Flat, dictionary-encoded variant metadata store for `-mflmm`.
///
/// Replaces `Vec<SiteInfo>` (~48M small heap `String` allocations for 12M SNPs,
/// which traps ~0.7–1.2 GiB in macOS `libmalloc` small-object magazines even
/// after `drop`) with contiguous large `Vec`s that return directly to the OS on
/// `drop`.
/// Bounded, single-block BIM/PVAR metadata window for streaming MFLMM scans.
/// Holds only `[row_start, row_start + len)` rows in contiguous `Vec`s so memory
/// stays O(block_rows) (~1 MiB) regardless of total variant count.
struct MflmmBimBlock {
    row_start: usize,
    chrom_names: Vec<String>,
    chrom_map: HashMap<String, u32>,
    chrom_ids: Vec<u32>,
    pos: Vec<i32>,
    allele_names: Vec<String>,
    allele_map: HashMap<String, u32>,
    ref_ids: Vec<u32>,
    alt_ids: Vec<u32>,
    snp_bytes: Vec<u8>,
    snp_offsets: Vec<u64>,
}

impl MflmmBimBlock {
    fn new_empty() -> Self {
        Self {
            row_start: 0,
            chrom_names: Vec::new(),
            chrom_map: HashMap::new(),
            chrom_ids: Vec::new(),
            pos: Vec::new(),
            allele_names: Vec::new(),
            allele_map: HashMap::new(),
            ref_ids: Vec::new(),
            alt_ids: Vec::new(),
            snp_bytes: Vec::new(),
            snp_offsets: Vec::new(),
        }
    }

    fn load_range_into(
        &mut self,
        reader: &mut BimChunkReader,
        raw: &mut RawBimChunk,
        start: usize,
        end: usize,
    ) -> Result<(), String> {
        reader.read_raw_range(start, end, raw)?;
        let count = end.saturating_sub(start);
        self.row_start = start;
        self.chrom_names.clear();
        self.chrom_map.clear();
        self.chrom_ids.clear();
        self.pos.clear();
        self.allele_names.clear();
        self.allele_map.clear();
        self.ref_ids.clear();
        self.alt_ids.clear();
        self.snp_bytes.clear();
        self.snp_offsets.clear();
        self.chrom_ids.reserve(count);
        self.pos.reserve(count);
        self.ref_ids.reserve(count);
        self.alt_ids.reserve(count);
        self.snp_offsets.reserve(count + 1);
        self.snp_offsets.push(0u64);

        #[inline]
        fn intern(names: &mut Vec<String>, map: &mut HashMap<String, u32>, s: &str) -> u32 {
            if let Some(&id) = map.get(s) {
                id
            } else {
                let id = names.len() as u32;
                let owned = s.to_owned();
                names.push(owned.clone());
                map.insert(owned, id);
                id
            }
        }

        let chrom_names = &mut self.chrom_names;
        let chrom_map = &mut self.chrom_map;
        let allele_names = &mut self.allele_names;
        let allele_map = &mut self.allele_map;
        let chrom_ids = &mut self.chrom_ids;
        let pos_vec = &mut self.pos;
        let ref_ids = &mut self.ref_ids;
        let alt_ids = &mut self.alt_ids;
        let snp_bytes = &mut self.snp_bytes;
        let snp_offsets = &mut self.snp_offsets;

        reader.parse_raw_chunk_masked_with(
            raw,
            |_| true,
            |_, chrom, bp, snp, ref_allele, alt_allele| {
                let cid = intern(chrom_names, chrom_map, chrom);
                let rid = intern(allele_names, allele_map, ref_allele);
                let aid = intern(allele_names, allele_map, alt_allele);
                chrom_ids.push(cid);
                pos_vec.push(bp);
                ref_ids.push(rid);
                alt_ids.push(aid);
                snp_bytes.extend_from_slice(snp.as_bytes());
                snp_offsets.push(snp_bytes.len() as u64);
            },
        )?;
        Ok(())
    }

    fn read_from_reader(
        reader: &mut BimChunkReader,
        raw: &mut RawBimChunk,
        start: usize,
        end: usize,
    ) -> Result<Self, String> {
        let mut block = Self::new_empty();
        block.load_range_into(reader, raw, start, end)?;
        Ok(block)
    }

    #[inline]
    fn len(&self) -> usize {
        self.pos.len()
    }

    #[inline]
    fn chrom(&self, bim_idx: usize) -> &str {
        let local = bim_idx - self.row_start;
        &self.chrom_names[self.chrom_ids[local] as usize]
    }

    #[inline]
    fn pos(&self, bim_idx: usize) -> i32 {
        self.pos[bim_idx - self.row_start]
    }

    #[inline]
    fn snp(&self, bim_idx: usize) -> &str {
        let local = bim_idx - self.row_start;
        let start = self.snp_offsets[local] as usize;
        let end = self.snp_offsets[local + 1] as usize;
        // SAFETY: `snp_bytes` is only populated via valid `&str::as_bytes()` slices
        // and `snp_offsets` records exact boundaries between those slices.
        unsafe { std::str::from_utf8_unchecked(&self.snp_bytes[start..end]) }
    }

    #[inline]
    fn ref_allele(&self, bim_idx: usize) -> &str {
        let local = bim_idx - self.row_start;
        &self.allele_names[self.ref_ids[local] as usize]
    }

    #[inline]
    fn alt_allele(&self, bim_idx: usize) -> &str {
        let local = bim_idx - self.row_start;
        &self.allele_names[self.alt_ids[local] as usize]
    }

    #[inline]
    fn matches_bimranges(&self, bim_idx: usize, ranges: &[NormalizedBimRange]) -> bool {
        site_matches_bimranges(self.chrom(bim_idx), self.pos(bim_idx), ranges)
    }

    fn any_matches_bimranges(&self, ranges: &[NormalizedBimRange]) -> bool {
        (0..self.len()).any(|local| {
            site_matches_bimranges(
                &self.chrom_names[self.chrom_ids[local] as usize],
                self.pos[local],
                ranges,
            )
        })
    }
}

fn bim_any_matches_bimranges(prefix: &str, ranges: &[NormalizedBimRange]) -> Result<bool, String> {
    if ranges.is_empty() {
        return Ok(true);
    }
    let mut reader = BimChunkReader::open(prefix)?;
    Ok(reader.count_matching_sites(ranges)? > 0)
}

fn load_sparse_bim_sites(
    prefix: &str,
    sorted_indices: &[usize],
    bimranges: &[NormalizedBimRange],
) -> Result<(usize, Vec<(String, i32)>, bool), String> {
    let mut reader = BimChunkReader::open(prefix)?;
    let mut sites: Vec<(String, i32)> = Vec::with_capacity(sorted_indices.len());
    let mut cursor = 0usize;
    let mut total = 0usize;
    let mut any_range_match = bimranges.is_empty();
    reader.for_each_site_borrowed(|chrom, bp, _snp, _ref_a, _alt_a| {
        if !any_range_match && site_matches_bimranges(chrom, bp, bimranges) {
            any_range_match = true;
        }
        if cursor < sorted_indices.len() && total == sorted_indices[cursor] {
            sites.push((chrom.to_owned(), bp));
            cursor += 1;
        }
        total += 1;
    })?;
    Ok((total, sites, any_range_match))
}

/// Precomputed genotype-panel + covariate + Nyström spectral state shared across all
/// traits that have an identical non-missing sample subset and covariate matrix.
pub(crate) struct MflmmPreparedState {
    bed_prefix: String,
    sample_idx: Vec<usize>,
    n: usize,
    n_fam: usize,
    bytes_per_snp: usize,
    m_total: usize,
    q_t_f64: Vec<f64>,
    q_t_f32: Vec<f32>,
    c_eff: usize,
    df: f64,
    maf_min: f64,
    miss_max: f64,
    het_max: f64,
    regions_per_chr: usize,
    region_window_bp: usize,
    pool: Option<Arc<rayon::ThreadPool>>,
    gpu_ctx: Option<Arc<Bed2BitGpuContext>>,
    sample_identity: bool,
    count_plan: Option<Bit2SubsetCountPlan>,
    want_gpu_panel: bool,
    stride: usize,
    panel: PackedPanel,
    gpu_panel: Option<Bed2BitPackedMatrix>,
    gpu_panel_resident_rows: usize,
    regions: Vec<LoroRegion>,
    region_lookup: HashMap<String, Vec<(i32, usize)>>,
    fallback_region_id: usize,
    g1_frob2: f64,
    tr_k: f64,
    mean_diag_k_raw: f64,
    precond: Option<NystromPreconditioner>,
    panel_exact_vc_evd: Option<PanelExactVcEvd>,
    denom_u_t_owned: Vec<f32>,
    panel_secs: f64,
    nystrom_build_ms: f64,
    prepare_secs: f64,
    warm_started: bool,
    traits_solved: usize,
    verified_bimranges: Option<Vec<NormalizedBimRange>>,
}

impl MflmmPreparedState {
    /// Release the heavy GPU/CPU genotype panels and extract only the lightweight
    /// `(sample_idx, U_r^T)` basis for warm-starting the next missingness group.
    pub(crate) fn take_warm_basis(mut self) -> Option<MflmmWarmBasis> {
        self.gpu_panel.take();
        self.panel_exact_vc_evd.take();
        let p = self.precond.take()?;
        let eff_r = p.eff_rank();
        if eff_r == 0 {
            return None;
        }
        Some(MflmmWarmBasis {
            sample_idx: self.sample_idx,
            u_t_f32: p.eigenvectors_t_f32().to_vec(),
            eff_r,
        })
    }

    /// Phase A (phenotype-independent): build covariate orthonormal basis Q, full-genome
    /// 2-bit panel G_1 (plus resident GPU panel when it fits), LORO regions, and shared
    /// Randomized-Nyström spectral basis (U_r, mu_r) on K_perp.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        bed_prefix: &str,
        sample_idx: &[usize],
        x_cov: &[f64],
        n_cov: usize,
        maf_min: f64,
        miss_max: f64,
        het_max: f64,
        max_panel_snps: usize,
        regions_per_chr: usize,
        region_window_bp: usize,
        threads: usize,
        warm_basis: Option<MflmmWarmBasis>,
        bimranges: &[NormalizedBimRange],
    ) -> Result<Self, String> {
        let t_prepare = Instant::now();
        let n = sample_idx.len();
        if n < 4 {
            return Err(format!("mflmm requires at least 4 non-missing samples, got {n}"));
        }
        if n_cov > 0 && x_cov.len() != n * n_cov {
            return Err(format!(
                "mflmm x_cov length ({}) != n * n_cov ({} * {})",
                x_cov.len(),
                n,
                n_cov
            ));
        }

        let pool = if threads > 0 {
            get_cached_pool(threads).map_err(|e| e.to_string())?
        } else {
            None
        };

        let fam = read_fam(bed_prefix)?;
        let n_fam = fam.len();
        let bytes_per_snp = n_fam.div_ceil(4);
        for &sid in sample_idx {
            if sid >= n_fam {
                return Err(format!(
                    "mflmm sample index {sid} out of bounds for .fam/.psam (n={n_fam})"
                ));
            }
        }
        let mut matrix = WindowedBedMatrix::open_pread(bed_prefix, 64)?;
        let m_total = matrix.n_source_snps();
        if m_total == 0 {
            return Err("mflmm found 0 SNPs in .bim/.pvar".to_string());
        }

        // Build covariate orthonormal basis Q (c_eff x n).
        let (q_t_f64, q_t_f32, c_eff) = build_orthonormal_cov_basis(x_cov, n, n_cov);
        if n <= c_eff + 1 {
            return Err(format!(
                "mflmm requires residual degrees of freedom > 1 after covariates (n={n}, effective covariates c_eff={c_eff})"
            ));
        }
        let df = (n - c_eff) as f64;

        let gpu_ctx = Bed2BitGpuContext::maybe_for_workload(m_total, n_fam, n.min(256))
            .ok()
            .flatten();
        let sample_identity =
            sample_idx.len() == n_fam && sample_idx.iter().enumerate().all(|(i, &s)| i == s);
        let count_plan = Bit2SubsetCountPlan::new(bytes_per_snp, sample_idx);
        let want_gpu_panel = gpu_ctx.is_some() && count_plan.is_some();

    // Step 1: Build uniformly strided full-genome QC-passing panel G_1 (m1 x n)
    // spanning ALL chromosomes without early truncation.
    let t_panel = Instant::now();
    let panel_cap = max_panel_snps.clamp(64, 100_000);
    let stride = m_total.div_ceil(panel_cap).max(1);
    let cand_indices: Vec<usize> = (0..m_total).step_by(stride).take(panel_cap).collect();
    let need_panel_sites = regions_per_chr > 0 || region_window_bp > 0;
    let cand_sites: Option<Vec<(String, i32)>> = if need_panel_sites || !bimranges.is_empty() {
        let (bim_total, sites, any_range_match) = load_sparse_bim_sites(
            bed_prefix,
            if need_panel_sites {
                cand_indices.as_slice()
            } else {
                &[]
            },
            bimranges,
        )?;
        if bim_total == 0 {
            return Err("mflmm found 0 SNPs in .bim/.pvar".to_string());
        }
        if bim_total != m_total {
            return Err(format!(
                "mflmm variant count mismatch between .bed/.pgen ({m_total}) and .bim/.pvar ({bim_total})"
            ));
        }
        if !bimranges.is_empty() && !any_range_match {
            return Err("No SNPs match -bimrange/--bimrange.".to_string());
        }
        if need_panel_sites {
            Some(sites)
        } else {
            None
        }
    } else {
        // Validate that .bim/.pvar exists and has a valid header without reading all rows.
        let _ = BimChunkReader::open(bed_prefix)?;
        None
    };
    let max_panel_gb: f64 = std::env::var("JANUSX_MFLMM_MAX_PANEL_GB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(16.0);
    let est_panel_bytes = cand_indices
        .len()
        .saturating_mul(bytes_per_snp)
        .saturating_add(
            cand_indices
                .len()
                .saturating_mul(4 * std::mem::size_of::<f32>() + std::mem::size_of::<f64>()),
        );
    let est_panel_gb = (est_panel_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    if est_panel_gb > max_panel_gb {
        return Err(format!(
            "mflmm 2-bit panel requires ~{est_panel_gb:.2} GiB (panel_cands={}, n_fam={n_fam}), exceeding limit {max_panel_gb:.2} GiB; lower --mflmm-panel or raise JANUSX_MFLMM_MAX_PANEL_GB",
            cand_indices.len()
        ));
    }
    let mut panel_sites: Vec<(String, i32)> = if need_panel_sites {
        Vec::with_capacity(cand_indices.len())
    } else {
        Vec::new()
    };
    let mut panel_packed: Vec<u8> = Vec::with_capacity(cand_indices.len() * bytes_per_snp);
    let mut panel_luts: Vec<f32> = Vec::with_capacity(cand_indices.len() * 4);
    let mut panel_row_ss: Vec<f64> = Vec::with_capacity(cand_indices.len());
    let mut rel_indices: Vec<usize> = Vec::with_capacity(512);
    let row_scratch = vec![0.0_f32; n];
    // Align panel kinship matrix K with JanusX default centered GRM (`-grm 1`, cGRM):
    // K = (1 / sum_j var_j) G_c^T G_c = (1 / m1) (G_c / sqrt(mean_var))^T (G_c / sqrt(mean_var)).
    let mut sum_panel_var = 0.0_f64;
    let mut sum_panel_raw_ss = 0.0_f64;

    let mut m1 = 0usize;
    for (chunk_idx, chunk) in cand_indices.chunks(512).enumerate() {
        check_ctrlc()?;
        rel_indices.clear();
        let packed_slice = matrix.prepare_source_rows(chunk, &mut rel_indices)?;
        let rel_ref = &rel_indices[..chunk.len()];
        let q_ref = &q_t_f32;
        let qc_chunk = || -> Vec<Option<(f64, f64, f64, [f32; 4])>> {
            chunk
                .par_iter()
                .enumerate()
                .map_init(
                    || vec![0.0_f32; n],
                    |scratch, (local_i, _)| {
                        let rel_row = rel_ref[local_i];
                        let packed_row =
                            &packed_slice[rel_row * bytes_per_snp..(rel_row + 1) * bytes_per_snp];
                        decode_and_qc_snp_row(
                            packed_row,
                            sample_idx,
                            maf_min,
                            miss_max,
                            het_max,
                            scratch,
                        )
                        .map(|(af, _miss, _het, var)| {
                            let raw_row_ss: f64 =
                                scratch.iter().map(|&v| (v as f64) * (v as f64)).sum();
                            project_out_f32(q_ref, c_eff, n, scratch);
                            let row_ss: f64 =
                                scratch.iter().map(|&v| (v as f64) * (v as f64)).sum();
                            let mean = 2.0 * af;
                            let lut = [
                                (-mean) as f32,
                                0.0_f32,
                                (1.0 - mean) as f32,
                                (2.0 - mean) as f32,
                            ];
                            (var, raw_row_ss, row_ss, lut)
                        })
                    },
                )
                .collect()
        };
        let qc_res = if let Some(ref tp) = pool {
            tp.install(qc_chunk)
        } else {
            qc_chunk()
        };
        let chunk_base = chunk_idx * 512;
        for (local_i, res) in qc_res.into_iter().enumerate() {
            if let Some((var, raw_row_ss, row_ss, lut)) = res {
                let rel_row = rel_indices[local_i];
                let packed_row =
                    &packed_slice[rel_row * bytes_per_snp..(rel_row + 1) * bytes_per_snp];
                sum_panel_var += var;
                sum_panel_raw_ss += raw_row_ss;
                panel_row_ss.push(row_ss);
                if let Some(ref sites) = cand_sites {
                    panel_sites.push(sites[chunk_base + local_i].clone());
                }
                panel_packed.extend_from_slice(packed_row);
                panel_luts.extend_from_slice(&lut);
                m1 += 1;
            }
        }
    }
    if m1 < 4 {
        return Err(format!(
            "mflmm panel has too few QC-passing SNPs (m1={m1}); check MAF/missing filters"
        ));
    }
    let inv_rms_f64 = 1.0 / (sum_panel_var / (m1 as f64)).max(1e-12).sqrt();
    let inv_rms = inv_rms_f64 as f32;
    let inv_rms_sq = inv_rms_f64 * inv_rms_f64;
    let mean_diag_k_raw = ((sum_panel_raw_ss * inv_rms_sq) / ((m1 as f64) * (n.max(1) as f64))).max(1e-12);
    for v in panel_luts.iter_mut() {
        *v *= inv_rms;
    }
    for ss in panel_row_ss.iter_mut() {
        *ss *= inv_rms_sq;
    }
    let (gpu_panel, gpu_panel_resident_rows): (Option<Bed2BitPackedMatrix>, usize) =
        if let Some(ref ctx) = gpu_ctx {
            if want_gpu_panel {
                let target_rows = if ctx.can_hold_resident(panel_packed.len(), m1) {
                    m1
                } else if crate::bed2bit_gpu::partial_resident_enabled() {
                    crate::bed2bit_gpu::plan_partial_resident_rows(m1, 512, 512, None, |cand_rows| {
                        cand_rows
                            .checked_mul(bytes_per_snp)
                            .map(|pb| ctx.can_hold_resident(pb, cand_rows))
                            .unwrap_or(false)
                    })
                    .unwrap_or(0)
                } else {
                    0
                };
                if target_rows > 0 {
                    match ctx.create_packed_matrix(
                        &panel_packed[..target_rows * bytes_per_snp],
                        bytes_per_snp,
                        None,
                        &panel_luts[..target_rows * 4],
                        target_rows,
                        n_fam,
                    ) {
                        Ok(mat) if ctx.packed_matrix_is_device_resident(&mat) => {
                            (Some(mat), target_rows)
                        }
                        _ => (None, 0),
                    }
                } else {
                    (None, 0)
                }
            } else {
                (None, 0)
            }
        } else {
            (None, 0)
        };
    let mut panel = PackedPanel {
        packed: panel_packed,
        luts: panel_luts,
        row_ss: panel_row_ss,
        m1,
        n,
        bytes_per_snp,
        sample_idx: sample_idx.to_vec(),
        sample_identity,
        decoded_f32: None,
    };
    let gpu_panel_arg = match gpu_ctx.as_deref() {
        Some(ctx) if want_gpu_panel => Some((
            ctx,
            gpu_panel.as_ref().map(|m| (m, gpu_panel_resident_rows)),
            n_fam,
            sample_idx,
        )),
        _ => None,
    };
    if gpu_panel_arg.is_none() {
        panel.maybe_populate_cpu_f32_cache(&pool);
    }
    let panel_secs = t_panel.elapsed().as_secs_f64();

    // Build LORO regions.
    let (regions, region_lookup, fallback_region_id) =
        build_loro_regions(&panel_sites, regions_per_chr, region_window_bp)?;
    drop(matrix);
    drop(rel_indices);
    drop(row_scratch);

    // Step 2: Build ONE shared Randomized-Nyström spectral basis (U_r, mu_r) on K_perp.
    // The eigenbasis is independent of delta, so we build it once and reuse it for:
    //   (a) 1D Spectral REML variance-component estimation,
    //   (b) Batched LORO-PCG preconditioning, and
    //   (c) BLAS-3 SNP-specific spectral denominators.
    let t_ny = Instant::now();
    let g1_frob2 = panel.frob2();
    let tr_k = g1_frob2 / (m1 as f64);
    let max_safe_rank = (n.saturating_sub(c_eff) / 2).min(m1 / 2).min(512);
    let nystrom_rank_req = if max_safe_rank < 16 {
        0
    } else if let Some(req) = std::env::var("JANUSX_MFLMM_NYSTROM_RANK")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        if req == 0 {
            0
        } else {
            req.clamp(16, max_safe_rank)
        }
    } else {
        let target = (((n as f64).sqrt() * 12.0).round() as usize).div_ceil(16) * 16;
        target.clamp(64, 512).min(max_safe_rank)
    };
    let mut warm_started = false;
    let precond: Option<NystromPreconditioner> = if nystrom_rank_req > 0 {
        // Randomized subspace iteration on K_perp = P_perp K P_perp.
        // Cold start uses q = 2 power iterations (3 passes) to eliminate spectral leakage.
        // When warm-starting from an overlapping missingness group (overlap >= 50%),
        // restricting the previous eigenbasis U_r to the current sample subset and
        // orthonormalizing provides an accurate initial subspace Q_0 so 1 exact pass
        // (power_iters = 0) yields an exact Nyström sketch on K_{O_t} (~3x faster).
        let mut nystrom_power_iters: usize = 2;
        let mut q_mat_f32 = vec![0.0_f32; nystrom_rank_req * n];
        if let Some(wb) = warm_basis {
            if wb.eff_r >= nystrom_rank_req {
                let prev_n = wb.sample_idx.len();
                let mut prev_pos: HashMap<usize, usize> = HashMap::with_capacity(prev_n);
                for (pos, &sid) in wb.sample_idx.iter().enumerate() {
                    prev_pos.insert(sid, pos);
                }
                let mut map_pos: Vec<Option<usize>> = Vec::with_capacity(n);
                let mut overlap = 0usize;
                for &sid in sample_idx {
                    if let Some(&p) = prev_pos.get(&sid) {
                        map_pos.push(Some(p));
                        overlap += 1;
                    } else {
                        map_pos.push(None);
                    }
                }
                if overlap * 2 >= n {
                    let u_prev = &wb.u_t_f32;
                    let mut init_warm = || {
                        let two_pi = std::f64::consts::TAU;
                        let scale = 1.0 / ((1u64 << 53) as f64);
                        q_mat_f32
                            .par_chunks_mut(n)
                            .enumerate()
                            .for_each(|(k, dst)| {
                                let src_row = &u_prev[k * prev_n..(k + 1) * prev_n];
                                let mut st = 0x5741_524D_4D46_4C4D_u64
                                    ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                                for i in 0..n {
                                    if let Some(prev_i) = map_pos[i] {
                                        dst[i] = src_row[prev_i];
                                    } else {
                                        let u1 = ((((splitmix64(&mut st) >> 11) as f64) + 0.5)
                                            * scale)
                                            .max(1e-15);
                                        let u2 =
                                            (((splitmix64(&mut st) >> 11) as f64) + 0.5) * scale;
                                        dst[i] = ((-2.0 * u1.ln()).sqrt()
                                            * (two_pi * u2).cos())
                                            as f32;
                                    }
                                }
                                project_out_f32(&q_t_f32, c_eff, n, dst);
                            });
                    };
                    if let Some(ref tp) = pool {
                        tp.install(init_warm);
                    } else {
                        init_warm();
                    }
                    warm_started = true;
                    nystrom_power_iters = 0;
                }
            }
        }
        if !warm_started {
            // Generate deterministic Gaussian probe directly in f32 in parallel (avoiding 1.91 GiB
            // f64 omega_t and single-threaded MGS; BLAS-3 `orthonormalize_into` below handles Q^T Q = I).
            let mut init_probe = || {
                let two_pi = std::f64::consts::TAU;
                let scale = 1.0 / ((1u64 << 53) as f64);
                q_mat_f32
                    .par_chunks_mut(n)
                    .enumerate()
                    .for_each(|(k, dst)| {
                        let mut st = 0x4D46_4C4D_4D5F_4E59_u64
                            ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let mut i = 0usize;
                        while i < n {
                            let u1 =
                                ((((splitmix64(&mut st) >> 11) as f64) + 0.5) * scale).max(1e-15);
                            let u2 = (((splitmix64(&mut st) >> 11) as f64) + 0.5) * scale;
                            let mag = (-2.0 * u1.ln()).sqrt();
                            dst[i] = (mag * (two_pi * u2).cos()) as f32;
                            if i + 1 < n {
                                dst[i + 1] = (mag * (two_pi * u2).sin()) as f32;
                            }
                            i += 2;
                        }
                        project_out_f32(&q_t_f32, c_eff, n, dst);
                    });
            };
            if let Some(ref tp) = pool {
                tp.install(init_probe);
            } else {
                init_probe();
            }
        }
        let mut y_f32 = vec![0.0_f32; nystrom_rank_req * n];
        let mut gram_f32 = vec![0.0_f32; nystrom_rank_req * nystrom_rank_req];
        let mut gram_f64 = vec![0.0_f64; nystrom_rank_req * nystrom_rank_req];
        let mut t_mat_f32 = vec![0.0_f32; nystrom_rank_req * nystrom_rank_req];
        let orthonormalize_into = |src_t: &[f32],
                                   dst_t: &mut [f32],
                                   gram_f32: &mut [f32],
                                   gram_f64: &mut [f64],
                                   t_mat_f32: &mut [f32]|
         -> Result<(), String> {
            unsafe {
                cblas_sgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    nystrom_rank_req as CblasInt,
                    nystrom_rank_req as CblasInt,
                    n as CblasInt,
                    1.0_f32,
                    src_t.as_ptr(),
                    n as CblasInt,
                    src_t.as_ptr(),
                    n as CblasInt,
                    0.0_f32,
                    gram_f32.as_mut_ptr(),
                    nystrom_rank_req as CblasInt,
                );
            }
            for i in 0..nystrom_rank_req {
                for j in i..nystrom_rank_req {
                    let avg = 0.5
                        * ((gram_f32[i * nystrom_rank_req + j] as f64)
                            + (gram_f32[j * nystrom_rank_req + i] as f64));
                    gram_f64[i * nystrom_rank_req + j] = avg;
                    gram_f64[j * nystrom_rank_req + i] = avg;
                }
            }
            let (evals, evecs, _) = symmetric_eigh_f64_row_major(gram_f64, nystrom_rank_req)?;
            let max_ev = evals.last().copied().unwrap_or(0.0).max(0.0);
            let ev_cut = (max_ev * 1e-12).max(1e-24);
            for j in 0..nystrom_rank_req {
                let ev = evals[j];
                let inv_sq = if ev > ev_cut { 1.0 / ev.sqrt() } else { 0.0 };
                let row_off = j * nystrom_rank_req;
                for i in 0..nystrom_rank_req {
                    t_mat_f32[row_off + i] = (inv_sq * evecs[i * nystrom_rank_req + j]) as f32;
                }
            }
            unsafe {
                cblas_sgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_NO_TRANS,
                    nystrom_rank_req as CblasInt,
                    n as CblasInt,
                    nystrom_rank_req as CblasInt,
                    1.0_f32,
                    t_mat_f32.as_ptr(),
                    nystrom_rank_req as CblasInt,
                    src_t.as_ptr(),
                    n as CblasInt,
                    0.0_f32,
                    dst_t.as_mut_ptr(),
                    n as CblasInt,
                );
            }
            let mut proj_dst = || {
                dst_t
                    .par_chunks_mut(n)
                    .for_each(|row| project_out_f32(&q_t_f32, c_eff, n, row));
            };
            if let Some(ref tp) = pool {
                tp.install(proj_dst);
            } else {
                proj_dst();
            }
            Ok(())
        };

        // Orthonormalize initial projected probe basis so Q^T Q = I and Q^T X = 0.
        y_f32.copy_from_slice(&q_mat_f32);
        orthonormalize_into(
            &y_f32,
            &mut q_mat_f32,
            &mut gram_f32,
            &mut gram_f64,
            &mut t_mat_f32,
        )?;

        // Sketch using GPU resident panel (all m1 rows) if available, otherwise streaming
        // 2-bit CPU tiles over ALL m1 rows so CPU and GPU share identical K_full covariance
        // with bounded adaptive decode scratch (`mflmm_cpu_tile_budget_bytes()`).
        let mut gpu_v_rm = Vec::new();
        let mut gpu_y_buf = Vec::new();

        for p_it in 0..=nystrom_power_iters {
            let mut sk_count = 0usize;
            if let Some((ctx, mat_opt, n_fam_g, sidx)) = gpu_panel_arg {
                if gpu_panel_ztz_f32(
                    ctx,
                    mat_opt,
                    &panel,
                    n_fam_g,
                    sidx,
                    &q_mat_f32,
                    nystrom_rank_req,
                    &mut gpu_v_rm,
                    &mut gpu_y_buf,
                    &mut y_f32,
                    &pool,
                )
                .is_ok()
                {
                    sk_count = m1;
                }
            }
            if sk_count == 0 {
                panel.gram_mul_t(&q_mat_f32, nystrom_rank_req, &mut y_f32, &pool);
                sk_count = m1;
            }
            let inv_sk_f32 = (1.0 / (sk_count.max(1) as f64)) as f32;
            let mut scale_proj = || {
                y_f32.par_chunks_mut(n).for_each(|row| {
                    for v in row.iter_mut() {
                        *v *= inv_sk_f32;
                    }
                    project_out_f32(&q_t_f32, c_eff, n, row);
                });
            };
            if let Some(ref tp) = pool {
                tp.install(scale_proj);
            } else {
                scale_proj();
            }
            if p_it < nystrom_power_iters {
                orthonormalize_into(
                    &y_f32,
                    &mut q_mat_f32,
                    &mut gram_f32,
                    &mut gram_f64,
                    &mut t_mat_f32,
                )?;
            }
        }
        drop(gpu_v_rm);
        drop(gpu_y_buf);
        let mut q_basis_f64: Vec<f64> = q_mat_f32.into_iter().map(|v| v as f64).collect();
        let mut y_t_f64: Vec<f64> = y_f32.into_iter().map(|v| v as f64).collect();
        let mut proj_f64 = || {
            q_basis_f64
                .par_chunks_mut(n)
                .for_each(|row| project_out_f64(&q_t_f64, c_eff, n, row));
            y_t_f64
                .par_chunks_mut(n)
                .for_each(|row| project_out_f64(&q_t_f64, c_eff, n, row));
        };
        if let Some(ref tp) = pool {
            tp.install(proj_f64);
        } else {
            proj_f64();
        }
        let p = NystromPreconditioner::from_sketch_owned(
            q_basis_f64,
            y_t_f64,
            n,
            nystrom_rank_req,
            1.0,
        )?;
        if p.eff_rank() > 0 {
            Some(p)
        } else {
            None
        }
    } else {
        None
    };
    let nystrom_build_ms = t_ny.elapsed().as_secs_f64() * 1000.0;
    let denom_u_t_owned: Vec<f32> = if let Some(ref p) = precond {
        if p.eff_rank() > 0 && (gpu_ctx.is_none() || count_plan.is_none()) {
            p.eigenvectors_t_f32().to_vec()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let prepare_secs = t_prepare.elapsed().as_secs_f64();

    Ok(Self {
        bed_prefix: bed_prefix.to_string(),
        sample_idx: sample_idx.to_vec(),
        n,
        n_fam,
        bytes_per_snp,
        m_total,
        q_t_f64,
        q_t_f32,
        c_eff,
        df,
        maf_min,
        miss_max,
        het_max,
        regions_per_chr,
        region_window_bp,
        pool,
        gpu_ctx,
        sample_identity,
        count_plan,
        want_gpu_panel,
        stride,
        panel,
        gpu_panel,
        gpu_panel_resident_rows,
        regions,
        region_lookup,
        fallback_region_id,
        g1_frob2,
        tr_k,
        mean_diag_k_raw,
        precond,
        panel_exact_vc_evd: None,
        denom_u_t_owned,
        panel_secs,
        nystrom_build_ms,
        prepare_secs,
        warm_started,
        traits_solved: 0,
        verified_bimranges: if !bimranges.is_empty() {
            Some(bimranges.to_vec())
        } else {
            None
        },
    })
    }

    /// Phase B (per-trait): project phenotype y onto Q_perp, estimate variance
    /// components (full-spectrum RHE-reg by default; optional spectral REML via
    /// `JANUSX_MFLMM_VC_METHOD`), update Nyström lambda, solve LORO-PCG, calibrate
    /// denominators, and stream all M_total SNPs from PLINK .bed to `out_tsv`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_trait(
        &mut self,
        y: &[f64],
        out_tsv: &str,
        pcg_tol: f64,
        pcg_max_iter: usize,
        snps_only: bool,
        bimranges: &[NormalizedBimRange],
        progress_cb: Option<&(dyn Fn(usize, usize) -> Result<(), String> + Sync)>,
        progress_every: usize,
        pcg_progress_cb: Option<
            &(dyn Fn(usize, usize, usize, usize, f64) -> Result<(), String> + Sync),
        >,
        fixed_h2: Option<f64>,
    ) -> Result<MflmmSummary, String> {
        let t_total = Instant::now();
        let stage_timing = gwas_stage_timing_enabled(&["JANUSX_MFLMM_STAGE_TIMING"]);
        let n = self.n;
        if y.len() != n {
            return Err(format!(
                "mflmm y length ({}) != sample_idx length ({n})",
                y.len()
            ));
        }
        if pcg_max_iter == 0 {
            return Err("mflmm requires pcg_max_iter >= 1".to_string());
        }
        if !pcg_tol.is_finite() || pcg_tol <= 0.0 || pcg_tol >= 1.0 {
            return Err(format!("mflmm requires 0 < pcg_tol < 1, got {pcg_tol}"));
        }
        let has_bimranges = !bimranges.is_empty();
        if has_bimranges && self.verified_bimranges.as_deref() != Some(bimranges) {
            if !bim_any_matches_bimranges(&self.bed_prefix, bimranges)? {
                return Err("No SNPs match -bimrange/--bimrange.".to_string());
            }
            self.verified_bimranges = Some(bimranges.to_vec());
        }

        let mut precond = self.precond.take();
        let mut panel_exact_vc_evd = self.panel_exact_vc_evd.take();
        let mut denom_u_t_owned = std::mem::take(&mut self.denom_u_t_owned);
        let res = (|| -> Result<MflmmSummary, String> {
            let sample_idx = self.sample_idx.as_slice();
            let n_fam = self.n_fam;
            let bytes_per_snp = self.bytes_per_snp;
            let m_total = self.m_total;
            let q_t_f64 = self.q_t_f64.as_slice();
            let q_t_f32 = self.q_t_f32.as_slice();
            let c_eff = self.c_eff;
            let df = self.df;
            let maf_min = self.maf_min;
            let miss_max = self.miss_max;
            let het_max = self.het_max;
            let regions_per_chr = self.regions_per_chr;
            let region_window_bp = self.region_window_bp;
            let is_global_mode = regions_per_chr == 0 && region_window_bp == 0;
            let pool = &self.pool;
            let gpu_ctx = &self.gpu_ctx;
            let sample_identity = self.sample_identity;
            let count_plan = &self.count_plan;
            let want_gpu_panel = self.want_gpu_panel;
            let stride = self.stride;
            let panel = &self.panel;
            let gpu_panel = &self.gpu_panel;
            let gpu_panel_resident_rows = self.gpu_panel_resident_rows;
            let regions = self.regions.as_slice();
            let region_lookup = &self.region_lookup;
            let fallback_region_id = self.fallback_region_id;
            let g1_frob2 = self.g1_frob2;
            let tr_k = self.tr_k;
            let m1 = panel.m1;
            let n_regions = regions.len();
            let nystrom_rank = precond.as_ref().map(|p| p.eff_rank()).unwrap_or(0);
            let panel_secs = if self.traits_solved == 0 {
                self.panel_secs
            } else {
                0.0
            };
            let nystrom_build_ms = if self.traits_solved == 0 {
                self.nystrom_build_ms
            } else {
                0.0
            };
            let prepare_secs_for_total = if self.traits_solved == 0 {
                self.prepare_secs
            } else {
                0.0
            };
            let gpu_panel_arg = match gpu_ctx.as_deref() {
                Some(ctx) if want_gpu_panel => Some((
                    ctx,
                    gpu_panel.as_ref().map(|m| (m, gpu_panel_resident_rows)),
                    n_fam,
                    sample_idx,
                )),
                _ => None,
            };
            let gpu_panel_stream_enabled = gpu_panel_arg.is_some();

            let mut matrix = WindowedBedMatrix::open_pread(&self.bed_prefix, 64)?;
            let mut rel_indices: Vec<usize> = Vec::with_capacity(512);
            let mut row_scratch = vec![0.0_f32; n];

            // Project phenotype y onto Q_perp and RMS-standardize.
            let y0 = y[0];
            let y_shift_mean = y.iter().map(|&v| v - y0).sum::<f64>() / (n as f64);
            let y_centered_norm = y
                .iter()
                .map(|&v| {
                    let d = (v - y0) - y_shift_mean;
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            let y_total_norm = y.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let y_ref_norm = if y_centered_norm > 0.0 {
                y_centered_norm
            } else {
                y_total_norm
            };
            let mut y_perp = y.to_vec();
            if c_eff > 0 {
                // Two-pass f64 Gram-Schmidt projection prevents floating-point leakage when
                // y lies in the covariate span (e.g. y = 3 + 2*X1 - 0.5*X2).
                project_out_f64(q_t_f64, c_eff, n, &mut y_perp);
                project_out_f64(q_t_f64, c_eff, n, &mut y_perp);
            }
            let y_norm2: f64 = y_perp.iter().map(|&v| v * v).sum();
            let y_raw_norm = y_norm2.sqrt();
            if !y_raw_norm.is_finite()
                || !y_ref_norm.is_finite()
                || y_raw_norm <= 0.0
                || y_raw_norm <= 1e-10 * y_ref_norm
            {
                return Err("mflmm phenotype has zero variance after covariate projection".to_string());
            }
            // RMS-standardize y_perp so REML, PCG, score/Wald tests, and numerical floors
            // are strictly invariant under arbitrary phenotype rescaling y -> c * y.
            let y_scale = (y_norm2 / df).sqrt();
            let inv_y_scale = 1.0 / y_scale;
            for v in y_perp.iter_mut() {
                *v *= inv_y_scale;
            }
            let y_perp_f32: Vec<f32> = y_perp.iter().map(|&v| v as f32).collect();
            let y_norm = y_perp.iter().map(|&v| v * v).sum::<f64>().sqrt();

    // Step 3: Variance-component estimation.
    // Auto policy (aligned with GS BLUP / SparseLMM / GWAS PCA 15,000-sample threshold):
    //   1) Explicit JANUSX_MFLMM_VC_METHOD env override always takes precedence (still
    //      memory-guarded for `panel_exact_reml`).
    //   2) If Python supplied an exact GRM REML phenotype-scale PVE (`fixed_h2`), reuse it
    //      directly (`grm_reml`) with scale-aligned delta = mean_diag_k * (1 - h2) / h2.
    //   3) Otherwise, if N <= 15,000 (overridable via JANUSX_MFLMM_EXACT_VC_MAX_N), run exact
    //      full-rank profile REML on K_panel (`panel_exact_reml`, caching the EVD across traits
    //      in the same group) when within live RAM / `-mem-limit` budget, falling back cleanly
    //      to `matrix_free_reml` if memory-constrained.
    //   4) For N > 15,000, use full-spectrum RHE-reg (`rhe_reg`) with `matrix_free_reml` guard.
    let t_vc = Instant::now();
    // Use pre-projection mean diagonal of K_panel so `fixed_h2` delta scaling matches
    // `PanelExactReml` identically even under strong population-structure covariates.
    let mean_diag_k_panel = self.mean_diag_k_raw;
    let requested_vc_method = mflmm_vc_method_from_env();
    let (vc_method_used, h2_hat, delta, sigma_g2_std, sigma_e2_std) = match requested_vc_method {
        Some(MflmmVcMethod::MatrixFreeReml) => {
            let (h2, d, sg, se) = estimate_h2_matrix_free_reml(
                &panel,
                m1,
                n,
                &y_perp,
                &q_t_f32,
                c_eff,
                &mut precond,
                gpu_panel_arg,
                &pool,
                0.5,
            )?;
            (MflmmVcMethod::MatrixFreeReml, h2, d, sg, se)
        }
        Some(MflmmVcMethod::SpectralReml) if precond.is_some() => {
            let p = precond.as_ref().expect("checked is_some");
            let (h2, d, sg, se) = estimate_h2_spectral_reml(
                p.eigenvectors_t_f32(),
                p.eigenvalues(),
                tr_k,
                &y_perp,
                n,
                c_eff,
            );
            (MflmmVcMethod::SpectralReml, h2, d, sg, se)
        }
        Some(MflmmVcMethod::PanelExactReml) => {
            if panel_exact_vc_evd.is_none() {
                if mflmm_exact_vc_within_budget(n).is_ok() {
                    if let Ok(evd) = build_panel_exact_vc_evd(&panel, m1, n, q_t_f64, c_eff, &pool) {
                        panel_exact_vc_evd = Some(evd);
                    }
                }
            }
            if let Some(ref evd) = panel_exact_vc_evd {
                let (h2, d_pcg, _d_raw, sg, se) = solve_h2_from_panel_exact_vc_evd(evd, &y_perp, df);
                (MflmmVcMethod::PanelExactReml, h2, d_pcg, sg, se)
            } else {
                let (h2, d, sg, se) = estimate_h2_matrix_free_reml(
                    &panel,
                    m1,
                    n,
                    &y_perp,
                    &q_t_f32,
                    c_eff,
                    &mut precond,
                    gpu_panel_arg,
                    &pool,
                    0.5,
                )?;
                (MflmmVcMethod::MatrixFreeReml, h2, d, sg, se)
            }
        }
        Some(MflmmVcMethod::RheReg) => {
            let (h2, d, sg, se, _, hit_boundary) = estimate_h2_rhe_reg(
                &panel,
                m1,
                n,
                &y_perp,
                &q_t_f32,
                c_eff,
                gpu_panel_arg,
                &pool,
            );
            if hit_boundary {
                let (h2_r, d_r, sg_r, se_r) = estimate_h2_matrix_free_reml(
                    &panel,
                    m1,
                    n,
                    &y_perp,
                    &q_t_f32,
                    c_eff,
                    &mut precond,
                    gpu_panel_arg,
                    &pool,
                    h2,
                )?;
                (MflmmVcMethod::RheRegRemlGuard, h2_r, d_r, sg_r, se_r)
            } else {
                (MflmmVcMethod::RheReg, h2, d, sg, se)
            }
        }
        _ => {
            if let Some(h2_ext) = fixed_h2.filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0) {
                let h2_report = h2_ext.clamp(0.0, 0.99999);
                let h2_pcg = h2_ext.clamp(1e-4, 0.99);
                let d_pcg = mean_diag_k_panel * (1.0 - h2_pcg) / h2_pcg;
                let total_var = (y_norm * y_norm / df).max(1e-12);
                let sg_panel = (h2_report * total_var / mean_diag_k_panel).max(1e-12);
                let se_panel = ((1.0 - h2_report) * total_var).max(1e-12);
                (
                    MflmmVcMethod::GrmReml,
                    h2_report,
                    d_pcg,
                    sg_panel,
                    se_panel,
                )
            } else if n <= mflmm_exact_vc_max_n() {
                if panel_exact_vc_evd.is_none() && mflmm_exact_vc_within_budget(n).is_ok() {
                    if let Ok(evd) = build_panel_exact_vc_evd(&panel, m1, n, q_t_f64, c_eff, &pool) {
                        panel_exact_vc_evd = Some(evd);
                    }
                }
                if let Some(ref evd) = panel_exact_vc_evd {
                    let (h2, d_pcg, _d_raw, sg, se) =
                        solve_h2_from_panel_exact_vc_evd(evd, &y_perp, df);
                    (MflmmVcMethod::PanelExactReml, h2, d_pcg, sg, se)
                } else {
                    let (h2, d, sg, se) = estimate_h2_matrix_free_reml(
                        &panel,
                        m1,
                        n,
                        &y_perp,
                        &q_t_f32,
                        c_eff,
                        &mut precond,
                        gpu_panel_arg,
                        &pool,
                        0.5,
                    )?;
                    (MflmmVcMethod::MatrixFreeReml, h2, d, sg, se)
                }
            } else {
                let (h2, d, sg, se, _, hit_boundary) = estimate_h2_rhe_reg(
                    &panel,
                    m1,
                    n,
                    &y_perp,
                    &q_t_f32,
                    c_eff,
                    gpu_panel_arg,
                    &pool,
                );
                if hit_boundary {
                    let (h2_r, d_r, sg_r, se_r) = estimate_h2_matrix_free_reml(
                        &panel,
                        m1,
                        n,
                        &y_perp,
                        &q_t_f32,
                        c_eff,
                        &mut precond,
                        gpu_panel_arg,
                        &pool,
                        h2,
                    )?;
                    (MflmmVcMethod::RheRegRemlGuard, h2_r, d_r, sg_r, se_r)
                } else {
                    (MflmmVcMethod::RheReg, h2, d, sg, se)
                }
            }
        }
    };
    if let Some(ref mut p) = precond {
        p.update_lambda(delta)?;
    }
    let y_scale2 = y_scale * y_scale;
    let sigma_g2 = sigma_g2_std * y_scale2;
    let sigma_e2 = sigma_e2_std * y_scale2;
    let delta_reml = if sigma_g2 > 0.0 && sigma_e2.is_finite() {
        sigma_e2 / sigma_g2
    } else {
        delta
    };
    let delta_clamped = (delta - delta_reml).abs() > 1e-6 * delta.max(delta_reml).max(1.0);
    let vc_secs = t_vc.elapsed().as_secs_f64();

    // Step 4: Batched Full-Rank LORO-PCG across ALL R regions simultaneously (BLAS-3 SGEMM).
    let t_pcg = Instant::now();
    let delta_f32 = delta as f32;
    let tiny = 1e-20_f64;

    let mut x_reg: Vec<Vec<f64>> = (0..n_regions).map(|_| vec![0.0_f64; n]).collect();
    let mut dx_reg: Vec<Vec<f32>> = (0..n_regions).map(|_| vec![0.0_f32; n]).collect();
    let mut r_reg: Vec<Vec<f32>> = (0..n_regions).map(|_| y_perp_f32.clone()).collect();
    let mut z_reg: Vec<Vec<f32>> = (0..n_regions).map(|_| vec![0.0_f32; n]).collect();
    let mut p_reg: Vec<Vec<f32>> = Vec::with_capacity(n_regions);
    let mut rz_old: Vec<f64> = vec![0.0_f64; n_regions];
    let mut iters_reg: Vec<usize> = vec![0usize; n_regions];
    let mut rec_converged: Vec<bool> = vec![false; n_regions];
    let mut true_converged: Vec<bool> = vec![false; n_regions];
    let mut last_rel_res: Vec<f64> = vec![f64::INFINITY; n_regions];

    let mut z0 = vec![0.0_f32; n];
    let rz0 = if let Some(ref mut p) = precond {
        p.apply(&y_perp_f32, &mut z0)?;
        project_out_f32(&q_t_f32, c_eff, n, &mut z0);
        y_perp_f32
            .iter()
            .zip(z0.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum::<f64>()
    } else {
        z0.copy_from_slice(&y_perp_f32);
        y_norm * y_norm
    };
    if !rz0.is_finite() || rz0 <= tiny {
        return Err(format!(
            "mflmm phenotype PCG failed to initialize (rz0={rz0:.3e})"
        ));
    }
    for q in 0..n_regions {
        z_reg[q].copy_from_slice(&z0);
        p_reg.push(z0.clone());
        rz_old[q] = rz0;
    }

    const MAX_RESIDUAL_RESTARTS: usize = 4;
    let mut active: Vec<usize> = (0..n_regions).collect();
    let can_gpu_pcg_step4 = gpu_panel_arg.is_some();
    let mut p_act_t = vec![0.0_f32; n_regions * n];
    let mut x_ver_f64_t = vec![0.0_f64; n_regions * n];
    let mut ax_ver_f64_t = vec![0.0_f64; n_regions * n];
    let mut w_all = if can_gpu_pcg_step4 {
        Vec::new()
    } else {
        vec![0.0_f32; m1 * n_regions]
    };
    let mut ap_all_t = vec![0.0_f32; n_regions * n];
    let mut gpu_v_rm_step4: Vec<f32> = Vec::new();
    let mut gpu_y_f64_step4: Vec<f64> = Vec::new();

    let mut step = 0usize;
    for restart in 0..=MAX_RESIDUAL_RESTARTS {
        while !active.is_empty() && step < pcg_max_iter {
            if (step & 3) == 0 {
                check_ctrlc()?;
            }
            step += 1;
            let k_act = active.len();
            for (col, &q) in active.iter().enumerate() {
                let dst = &mut p_act_t[col * n..(col + 1) * n];
                dst.copy_from_slice(&p_reg[q]);
            }
            let ap_slice = &mut ap_all_t[..k_act * n];
            apply_loro_operator_batch(
                &panel,
                m1,
                n,
                &regions,
                &active,
                &q_t_f32,
                c_eff,
                delta_f32,
                &p_act_t[..k_act * n],
                can_gpu_pcg_step4,
                gpu_panel_arg,
                &pool,
                &mut w_all,
                &mut gpu_v_rm_step4,
                &mut gpu_y_f64_step4,
                ap_slice,
            );

            let mut next_active = Vec::with_capacity(k_act);
            for (col, &q) in active.iter().enumerate() {
                let ap = &ap_slice[col * n..(col + 1) * n];
                let p_q = &p_reg[q];
                let denom: f64 = p_q
                    .iter()
                    .zip(ap.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                if !denom.is_finite() || denom <= tiny {
                    continue;
                }
                let alpha = (rz_old[q] / denom) as f32;
                let dx_q = &mut dx_reg[q];
                let r_q = &mut r_reg[q];
                let mut rr_new = 0.0_f64;
                for i in 0..n {
                    dx_q[i] += alpha * p_q[i];
                    let ri = r_q[i] - alpha * ap[i];
                    r_q[i] = ri;
                    rr_new += (ri as f64) * (ri as f64);
                }
                iters_reg[q] += 1;
                let rel_res = rr_new.sqrt() / y_norm;
                last_rel_res[q] = rel_res;
                if rel_res.is_finite() && rel_res <= pcg_tol {
                    rec_converged[q] = true;
                    continue;
                }
                if iters_reg[q] >= pcg_max_iter {
                    continue;
                }
                let rz_new = if let Some(ref mut pr) = precond {
                    let z_q = &mut z_reg[q];
                    pr.apply(r_q, z_q)?;
                    project_out_f32(&q_t_f32, c_eff, n, z_q);
                    r_q.iter()
                        .zip(z_q.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum::<f64>()
                } else {
                    z_reg[q].copy_from_slice(r_q);
                    rr_new
                };
                if !rz_new.is_finite() || rz_new <= tiny {
                    continue;
                }
                let beta = (rz_new / rz_old[q].max(tiny)) as f32;
                let z_q = &z_reg[q];
                let p_mut = &mut p_reg[q];
                for i in 0..n {
                    p_mut[i] = z_q[i] + beta * p_mut[i];
                }
                rz_old[q] = rz_new;
                next_active.push(q);
            }
            active = next_active;
            // The final update must reflect the verified residual, even on failure.
            if let Some(cb) = pcg_progress_cb.filter(|_| !active.is_empty() && step < pcg_max_iter) {
                let max_res = last_rel_res
                    .iter()
                    .copied()
                    .map(|v| if v.is_finite() { v } else { f64::INFINITY })
                    .fold(0.0_f64, f64::max);
                let converged_cnt = rec_converged.iter().filter(|&&ok| ok).count();
                cb(step, pcg_max_iter, converged_cnt, n_regions, max_res)?;
            }
        }

        // Verify true residual ||y_perp - A_q x_q||_2 / ||y_perp||_2 in full f64 so
        // ill-conditioned high-h2 solves are never blocked by f32 GEMM rounding floors.
        let verify_regs: Vec<usize> = (0..n_regions)
            .filter(|&q| rec_converged[q] && !true_converged[q])
            .collect();
        if verify_regs.is_empty() {
            break;
        }
        let k_ver = verify_regs.len();
        for (col, &q) in verify_regs.iter().enumerate() {
            let x_q = &mut x_reg[q];
            let dx_q = &mut dx_reg[q];
            for i in 0..n {
                x_q[i] += dx_q[i] as f64;
                dx_q[i] = 0.0;
            }
            project_out_f64(&q_t_f64, c_eff, n, x_q);
            x_ver_f64_t[col * n..(col + 1) * n].copy_from_slice(x_q);
        }
        let ax_f64_slice = &mut ax_ver_f64_t[..k_ver * n];
        apply_loro_operator_batch_f64(
            &panel,
            m1,
            n,
            &regions,
            &verify_regs,
            &q_t_f64,
            c_eff,
            delta,
            &x_ver_f64_t[..k_ver * n],
            &pool,
            ax_f64_slice,
        );

        let mut restart_active = Vec::new();
        for (col, &q) in verify_regs.iter().enumerate() {
            let ax_q = &ax_f64_slice[col * n..(col + 1) * n];
            let r_q = &mut r_reg[q];
            let mut true_rr = 0.0_f64;
            for i in 0..n {
                let diff = y_perp[i] - ax_q[i];
                r_q[i] = diff as f32;
                true_rr += diff * diff;
            }
            let true_rel_res = true_rr.sqrt() / y_norm;
            last_rel_res[q] = true_rel_res;
            if true_rel_res.is_finite() && true_rel_res <= pcg_tol {
                true_converged[q] = true;
            } else if restart < MAX_RESIDUAL_RESTARTS && iters_reg[q] < pcg_max_iter {
                rec_converged[q] = false;
                let rz_new = if let Some(ref mut pr) = precond {
                    let z_q = &mut z_reg[q];
                    pr.apply(r_q, z_q)?;
                    project_out_f32(&q_t_f32, c_eff, n, z_q);
                    r_q.iter()
                        .zip(z_q.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum::<f64>()
                } else {
                    z_reg[q].copy_from_slice(r_q);
                    true_rr
                };
                if rz_new.is_finite() && rz_new > tiny {
                    p_reg[q].copy_from_slice(&z_reg[q]);
                    rz_old[q] = rz_new;
                    restart_active.push(q);
                }
            }
        }
        if restart_active.is_empty() {
            break;
        }
        active = restart_active;
    }
    if let Some(cb) = pcg_progress_cb {
        let max_res = last_rel_res
            .iter()
            .copied()
            .map(|v| if v.is_finite() { v } else { f64::INFINITY })
            .fold(0.0_f64, f64::max);
        let verified = true_converged.iter().filter(|&&ok| ok).count();
        cb(step, pcg_max_iter, verified, n_regions, max_res)?;
    }
    for q in 0..n_regions {
        if !true_converged[q] {
            return Err(format!(
                "mflmm phenotype PCG failed true-residual verification for region {q} (iters={}/{pcg_max_iter}, true_rel_res={:.3e}, tol={pcg_tol:.3e}); increase pcg_max_iter or relax pcg_tol",
                iters_reg[q],
                last_rel_res[q]
            ));
        }
    }
    let pcg_solve_secs = t_pcg.elapsed().as_secs_f64();
    let pcg_max_iters = iters_reg.iter().copied().max().unwrap_or(0);
    let pcg_avg_iters =
        (iters_reg.iter().sum::<usize>() as f64) / (n_regions.max(1) as f64);

    // Free batched LORO-PCG scratch before Step 5.
    drop(w_all);
    drop(ap_all_t);
    drop(x_ver_f64_t);
    drop(ax_ver_f64_t);
    drop(dx_reg);

    // Finalize per-region u_q (enforcing P_X u_q = u_q), y^T u_q, and scale sigma2_q = y^T u_q / df.
    let mut u_regions_f64: Vec<Vec<f64>> = Vec::with_capacity(n_regions);
    let mut y_dot_u_regions: Vec<f64> = Vec::with_capacity(n_regions);
    let mut sigma2_regions: Vec<f64> = Vec::with_capacity(n_regions);
    for q in 0..n_regions {
        let mut u64 = std::mem::take(&mut x_reg[q]);
        project_out_f64(&q_t_f64, c_eff, n, &mut u64);
        let y_dot_u: f64 = y_perp
            .iter()
            .zip(u64.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        if !y_dot_u.is_finite() || y_dot_u <= 0.0 {
            return Err(format!(
                "mflmm phenotype PCG produced non-positive quadratic form for region {q} (y^T u = {y_dot_u:.3e})"
            ));
        }
        let s2 = (y_dot_u / df).max(1e-12);
        u_regions_f64.push(u64);
        y_dot_u_regions.push(y_dot_u);
        sigma2_regions.push(s2);
    }

    // Step 5a: Empirical non-panel real-SNP tail weight calibration (~0.05s).
    // Real LD-structured SNPs project differently onto tail eigenvalues than isotropic
    // Rademacher noise; solving 32 strided non-panel SNPs with exact PCG aligns background
    // lambda_GC with Exact LMM / FvLMM. Falls back to Rademacher probes on tiny panels.
    let t_tail_cal = Instant::now();
    const CAL_PCG_WORK_BUDGET_BYTES: usize = 512 * 1024 * 1024;
    let denom_r = precond.as_ref().map(|p| p.eff_rank()).unwrap_or(0);
    let w_tail_exact_opt: Option<f64> = if denom_r > 0 && n > c_eff + denom_r {
        let global_reg = [LoroRegion {
            chrom: String::new(),
            pos_end: i32::MAX,
            panel_start: 0,
            panel_end: 0,
        }];
        // Sample up to 64 QC-passing SNPs uniformly across the full genome (all chromosomes)
        // in two interleaved passes (primary anchors + offset backups) so w_tail is unbiased.
        const N_EMP_TARGET: usize = 64;
        const N_EMP_CAND: usize = 128;
        let emp_offset = (stride / 2).max(1);
        let mut emp_cands: Vec<usize> = Vec::with_capacity(N_EMP_CAND);
        if m_total > 0 {
            let n_primary = N_EMP_TARGET.min(m_total);
            for pass in 0..2usize {
                for i in 0..n_primary {
                    if emp_cands.len() >= N_EMP_CAND {
                        break;
                    }
                    let base = (i * m_total) / n_primary;
                    let shift = if pass == 0 {
                        emp_offset
                    } else {
                        emp_offset + (m_total / (2 * n_primary)).max(1)
                    };
                    let mut c_idx = (base + shift) % m_total;
                    if stride > 1 && (c_idx % stride) == 0 {
                        c_idx = (c_idx + 1) % m_total;
                    }
                    if !emp_cands.contains(&c_idx) {
                        emp_cands.push(c_idx);
                    }
                }
            }
        }

        let mut emp_g_t: Vec<f32> = Vec::with_capacity(N_EMP_TARGET * n);
        let mut k_emp = 0usize;
        if !emp_cands.is_empty() {
            rel_indices.clear();
            if let Ok(packed_emp) = matrix.prepare_source_rows(&emp_cands, &mut rel_indices) {
                for local_i in 0..emp_cands.len() {
                    if k_emp >= N_EMP_TARGET {
                        break;
                    }
                    let rel_row = rel_indices[local_i];
                    let packed_row =
                        &packed_emp[rel_row * bytes_per_snp..(rel_row + 1) * bytes_per_snp];
                    if decode_and_qc_snp_row(
                        packed_row,
                        sample_idx,
                        maf_min,
                        miss_max,
                        het_max,
                        &mut row_scratch,
                    )
                    .is_some()
                    {
                        project_out_f32(&q_t_f32, c_eff, n, &mut row_scratch);
                        let nrm = row_scratch
                            .iter()
                            .map(|&v| (v as f64) * (v as f64))
                            .sum::<f64>()
                            .sqrt();
                        if nrm.is_finite() && nrm > 1e-10 {
                            let inv = (1.0 / nrm) as f32;
                            for v in row_scratch.iter_mut() {
                                *v *= inv;
                            }
                            emp_g_t.extend_from_slice(&row_scratch);
                            k_emp += 1;
                        }
                    }
                }
            }
        }

        let mut emp_w_opt: Option<f64> = None;
        if k_emp >= 4 {
            let mut d_top_vec = vec![0.0_f64; k_emp];
            let mut tail_norm2_vec = vec![0.0_f64; k_emp];
            if let Some(ref p) = precond {
                let u_t = p.eigenvectors_t_f32();
                let mu = p.eigenvalues();
                let mut z_emp = vec![0.0_f32; k_emp * denom_r];
                unsafe {
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        k_emp as CblasInt,
                        denom_r as CblasInt,
                        n as CblasInt,
                        1.0_f32,
                        emp_g_t.as_ptr(),
                        n as CblasInt,
                        u_t.as_ptr(),
                        n as CblasInt,
                        0.0_f32,
                        z_emp.as_mut_ptr(),
                        denom_r as CblasInt,
                    );
                }
                for j in 0..k_emp {
                    let z_row = &z_emp[j * denom_r..(j + 1) * denom_r];
                    let mut top_ss = 0.0_f64;
                    let mut d_top = 0.0_f64;
                    for k in 0..denom_r {
                        let z2 = (z_row[k] as f64) * (z_row[k] as f64);
                        top_ss += z2;
                        d_top += z2 / (mu[k] + delta).max(1e-12);
                    }
                    d_top_vec[j] = d_top;
                    tail_norm2_vec[j] = (1.0 - top_ss).max(0.0);
                }
            }
            let emp_regs = vec![0usize; k_emp];
            let (d_exact_emp, _) = batched_loro_pcg_quad_forms(
                &panel,
                m1,
                n,
                &global_reg,
                &q_t_f32,
                c_eff,
                delta,
                &mut precond,
                &emp_g_t,
                &emp_regs,
                5e-4,
                60,
                &pool,
                gpu_panel_arg,
                CAL_PCG_WORK_BUDGET_BYTES,
            )?;
            let mut w_ratios: Vec<f64> = Vec::with_capacity(k_emp);
            for j in 0..k_emp {
                let tn2 = tail_norm2_vec[j];
                let de = d_exact_emp[j];
                let dt = d_top_vec[j];
                if tn2 > 0.05 && de.is_finite() && de > dt {
                    let w = (de - dt) / tn2;
                    if w.is_finite() && w > 0.0 {
                        w_ratios.push(w);
                    }
                }
            }
            if w_ratios.len() >= 4 {
                w_ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let n_w = w_ratios.len();
                let trim = (n_w / 10).min((n_w - 1) / 2);
                let slice = &w_ratios[trim..(n_w - trim)];
                let mean_w = slice.iter().sum::<f64>() / (slice.len() as f64);
                emp_w_opt = Some(mean_w);
            }
        }

        if emp_w_opt.is_some() {
            emp_w_opt
        } else {
            // Fallback: 16-probe Rademacher Hutchinson trace on tail subspace.
            const B_TAIL: usize = 16;
            let mut probe_state = 0x4D46_4C4D_5441_494C_u64;
            let mut probes_t = vec![0.0_f32; B_TAIL * n];
            if let Some(ref p) = precond {
                let u_t = p.eigenvectors_t_f32();
                let mut coef = vec![0.0_f64; denom_r];
                for b in 0..B_TAIL {
                    let row = &mut probes_t[b * n..(b + 1) * n];
                    for v in row.iter_mut() {
                        *v = if (splitmix64(&mut probe_state) & 1) == 0 {
                            1.0_f32
                        } else {
                            -1.0_f32
                        };
                    }
                    for _ in 0..2 {
                        project_out_f32(&q_t_f32, c_eff, n, row);
                        for k in 0..denom_r {
                            let u_row = &u_t[k * n..(k + 1) * n];
                            let mut d = 0.0_f64;
                            for i in 0..n {
                                d += (u_row[i] as f64) * (row[i] as f64);
                            }
                            coef[k] = d;
                        }
                        for k in 0..denom_r {
                            let c32 = coef[k] as f32;
                            if c32 != 0.0_f32 {
                                let u_row = &u_t[k * n..(k + 1) * n];
                                for i in 0..n {
                                    row[i] -= c32 * u_row[i];
                                }
                            }
                        }
                    }
                    project_out_f32(&q_t_f32, c_eff, n, row);
                    let nrm = row
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        .sqrt();
                    if nrm.is_finite() && nrm > 1e-10 {
                        let inv = (1.0 / nrm) as f32;
                        for v in row.iter_mut() {
                            *v *= inv;
                        }
                    }
                }
            }
            let probe_regs = [0usize; B_TAIL];
            let (probe_quads, _) = batched_loro_pcg_quad_forms(
                &panel,
                m1,
                n,
                &global_reg,
                &q_t_f32,
                c_eff,
                delta,
                &mut precond,
                &probes_t,
                &probe_regs,
                1e-3,
                40,
                &pool,
                gpu_panel_arg,
                CAL_PCG_WORK_BUDGET_BYTES,
            )?;
            let valid_sum: f64 = probe_quads.iter().filter(|v| v.is_finite() && **v > 0.0).sum();
            let valid_cnt = probe_quads.iter().filter(|v| v.is_finite() && **v > 0.0).count();
            if valid_cnt > 0 {
                Some(valid_sum / (valid_cnt as f64))
            } else {
                None
            }
        }
    } else {
        None
    };
    let tail_cal_secs = t_tail_cal.elapsed().as_secs_f64();

    // Step 5b: Per-region matched Nyström spectral denominator d_{ny,-q}(g) =
    // w_tail * ||g_perp||^2 - sum_k (w_tail - 1/(mu_k + delta)) * z_k^2.
    struct RegionDenom {
        v_mat_f32: Vec<f32>,
        tail_minus_eig_w: Vec<f64>,
        w_tail: f64,
        min_denom_scale: f64,
        exact_denom_thresh: f64,
    }

    let mut region_denoms: Vec<RegionDenom> = Vec::with_capacity(n_regions);
    let mut lambda_gc_raw = 1.0_f64;
    let mut cal_trim = 1.0_f64;
    let mut lambda_gc_cal = 1.0_f64;
    let mut loco_cal_g_t: Vec<f32> = Vec::new();
    let mut loco_cal_regs: Vec<usize> = Vec::new();
    let mut loco_cal_d_ny: Vec<f64> = Vec::new();
    let mut loco_cal_d_top: Vec<f64> = Vec::new();
    let mut loco_cal_d_tail: Vec<f64> = Vec::new();
    let mut n_snps_tested = 0usize;
    let mut scan_chi2_sub: Vec<(usize, f64)> = Vec::new();
    let mut refined_chi2_map: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    let sub_chi2_stride: usize = (m_total / 65_536).max(1);
    // Per-batch refinement candidate buffer cap (<= 48 MiB, exact preallocation; never a genome-wide cap).
    const REFINE_CAND_BUDGET_BYTES: usize = 48 * 1024 * 1024;
    let refine_cand_batch = (REFINE_CAND_BUDGET_BYTES / (n * std::mem::size_of::<f32>()).max(1))
        .clamp(1, 256);
    // Default: pure smooth Nyström spectral denominator (no hard-threshold refinement cliff).
    // Optional opt-in via JANUSX_MFLMM_REFINE_THRESH (e.g. 19.5).
    let refine_chisq_thresh: f64 = std::env::var("JANUSX_MFLMM_REFINE_THRESH")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(f64::INFINITY);
    // Default: automatic exact denominator refinement (0.0 if m_total <= 2048 else 6.63).
    // Override via JANUSX_MFLMM_EXACT_DENOM_THRESH:
    //   "0" | "false" | "no" | "off" => disabled (f64::INFINITY)
    //   "all" => 0.0 (refine all variants)
    //   "" | "1" | "true" | "yes" | "auto" => 0.0 if m_total <= 2048 else 6.63
    //   positive finite float => explicit chi2 threshold
    let auto_exact_denom_thresh: f64 = if m_total <= 2048 { 0.0 } else { 6.63 };
    let exact_denom_thresh_opt: f64 = match std::env::var("JANUSX_MFLMM_EXACT_DENOM_THRESH") {
        Ok(raw) => {
            let trimmed = raw.trim();
            let low = trimmed.to_ascii_lowercase();
            match low.as_str() {
                "0" | "false" | "no" | "off" => f64::INFINITY,
                "all" => 0.0,
                "" | "1" | "true" | "yes" | "auto" => auto_exact_denom_thresh,
                _ => match trimmed.parse::<f64>() {
                    Ok(v) if v.is_finite() && v > 0.0 => v,
                    _ => auto_exact_denom_thresh,
                },
            }
        }
        Err(_) => auto_exact_denom_thresh,
    };
    let mut gpu_scan_used = false;
    let mut gpu_async_used = false;
    let mut gpu_ok_chunks: u64 = 0;
    let mut gpu_fallback_chunks: u64 = 0;
    let mut scan_decode_secs = 0.0_f64;
    let mut scan_gpu_submit_secs = 0.0_f64;
    let mut scan_gpu_wait_secs = 0.0_f64;
    let mut scan_cpu_proj_secs = 0.0_f64;
    let mut scan_assoc_secs = 0.0_f64;
    let mut scan_tsv_secs = 0.0_f64;
    let gpu_panel_used = gpu_panel.is_some();

    let t_schur_cal = Instant::now();

    // Scoped immutable borrow of `precond` covering Step 5b and GPU/CPU scan RHS preparation.
    {
        let (denom_u_t_f32, mu_global) = if let Some(ref p) = precond {
            (p.eigenvectors_t_f32(), p.eigenvalues())
        } else {
            (&[][..], &[][..])
        };

        // Project panel SNPs onto U_r only when needed (LORO mode).
        // Since U_r = P U_r, G_raw * U_r == G_1 * U_r exactly.
        let mut z_panel = if denom_r > 0 && !is_global_mode {
            let mut zp = vec![0.0_f32; m1 * denom_r];
            panel.mul_rhs_t(denom_u_t_f32, denom_r, &mut zp, &pool);
            zp
        } else {
            Vec::new()
        };

        if denom_r > 0 {
            let rem_df = (n.saturating_sub(c_eff + denom_r)).max(1) as f64;
            let sum_mu_g: f64 = mu_global.iter().sum();
            let mu_min_g = mu_global.last().copied().unwrap_or(0.0).max(0.0);
            let mu_max_g = mu_global.first().copied().unwrap_or(0.0).max(0.0);
            let lambda_tail_g = ((tr_k - sum_mu_g).max(0.0) / rem_df).min(mu_min_g);
            let inv_t_g_fallback = 1.0 / (lambda_tail_g + delta).max(1e-12);
            let w_tail_global = w_tail_exact_opt.unwrap_or(inv_t_g_fallback);

            // Compute exact full-panel projection Z_full^T Z_full = m1 * U^T K_full U on U_r
            // so LORO subtraction computes the algebraically exact PSD complement Gram matrix
            // H_q = (Z_full^T Z_full - Z_q^T Z_q) / (m1 - m_q) = (1 / (m1 - m_q)) Z_{-q}^T Z_{-q}.
            let z_full_tz_full = if !is_global_mode {
                let mut zftz = vec![0.0_f32; denom_r * denom_r];
                unsafe {
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_TRANS,
                        CBLAS_NO_TRANS,
                        denom_r as CblasInt,
                        denom_r as CblasInt,
                        m1 as CblasInt,
                        1.0_f32,
                        z_panel.as_ptr(),
                        denom_r as CblasInt,
                        z_panel.as_ptr(),
                        denom_r as CblasInt,
                        0.0_f32,
                        zftz.as_mut_ptr(),
                        denom_r as CblasInt,
                    );
                }
                zftz
            } else {
                Vec::new()
            };
            let mut zq_tzq = if !is_global_mode {
                vec![0.0_f32; denom_r * denom_r]
            } else {
                Vec::new()
            };
            // First pass per region: form H_q = U^T K_{-q} U and w_tail_q.
            let mut h_mats_f64: Vec<Vec<f64>> = Vec::with_capacity(n_regions);
            let mut h_mats_f32: Vec<Vec<f32>> = Vec::with_capacity(n_regions);
            let mut w_tails_q: Vec<f64> = Vec::with_capacity(n_regions);
            let mut has_loro_reg = false;
            for reg in regions.iter() {
                let m_q = reg.panel_end.saturating_sub(reg.panel_start);
                if m_q == 0 || m_q >= m1 {
                    h_mats_f64.push(Vec::new());
                    h_mats_f32.push(Vec::new());
                    w_tails_q.push(w_tail_global);
                } else {
                    has_loro_reg = true;
                    let z_q_ptr = unsafe { z_panel.as_ptr().add(reg.panel_start * denom_r) };
                    unsafe {
                        cblas_sgemm_dispatch(
                            CBLAS_ROW_MAJOR,
                            CBLAS_TRANS,
                            CBLAS_NO_TRANS,
                            denom_r as CblasInt,
                            denom_r as CblasInt,
                            m_q as CblasInt,
                            1.0_f32,
                            z_q_ptr,
                            denom_r as CblasInt,
                            z_q_ptr,
                            denom_r as CblasInt,
                            0.0_f32,
                            zq_tzq.as_mut_ptr(),
                            denom_r as CblasInt,
                        );
                    }
                    let inv_m_minus = 1.0 / ((m1 - m_q) as f64);
                    let mut h_mat = vec![0.0_f64; denom_r * denom_r];
                    let mut h_mat_f32 = vec![0.0_f32; denom_r * denom_r];
                    for i in 0..denom_r {
                        for j in i..denom_r {
                            let off_ij = i * denom_r + j;
                            let off_ji = j * denom_r + i;
                            let zf_avg = 0.5
                                * ((z_full_tz_full[off_ij] as f64)
                                    + (z_full_tz_full[off_ji] as f64));
                            let zq_avg = 0.5 * ((zq_tzq[off_ij] as f64) + (zq_tzq[off_ji] as f64));
                            let val = (zf_avg - zq_avg) * inv_m_minus;
                            h_mat[off_ij] = val;
                            h_mat[off_ji] = val;
                            h_mat_f32[off_ij] = val as f32;
                            h_mat_f32[off_ji] = val as f32;
                        }
                    }
                    let (evals_q, _, _) = symmetric_eigh_f64_row_major(&h_mat, denom_r)?;
                    let g_q_frob2 = panel.region_frob2(reg.panel_start, reg.panel_end);
                    let tr_k_q = (g1_frob2 - g_q_frob2).max(0.0) * inv_m_minus;
                    let sum_mu_q: f64 = evals_q.iter().map(|&e| e.max(0.0)).sum();
                    let mu_min_q = evals_q.first().copied().unwrap_or(0.0).max(0.0);
                    let lambda_tail_q = ((tr_k_q - sum_mu_q).max(0.0) / rem_df).min(mu_min_q);
                    let w_tail_q = w_tail_global
                        * ((lambda_tail_g + delta).max(1e-12) / (lambda_tail_q + delta).max(1e-12));
                    h_mats_f64.push(h_mat);
                    h_mats_f32.push(h_mat_f32);
                    w_tails_q.push(w_tail_q);
                }
            }
            // Compute exact block-Schur leakage Gram matrices R_q^T R_q where
            // R_q = (I - U U^T) K_{-q} U = K_{-q} U - U H_q, streaming in sample blocks
            // (32 MiB sample slices + adaptive 2-bit panel tile budget).
            let mut rtr_regions: Vec<Vec<f32>> = if !is_global_mode && has_loro_reg {
                regions
                    .iter()
                    .map(|reg| {
                        let m_q = reg.panel_end.saturating_sub(reg.panel_start);
                        if m_q == 0 || m_q >= m1 {
                            Vec::new()
                        } else {
                            vec![0.0_f32; denom_r * denom_r]
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if !rtr_regions.is_empty() {
                // Stream 32 MiB sample slices [s0..s1) with adaptive 2-bit tiles and
                // apply exact covariate projection via R_q^T R_q = R_raw^T R_raw - (Q^T R_raw)^T (Q^T R_raw).
                let n_blk = ((32 * 1024 * 1024) / (denom_r * 4).max(1)).clamp(1, n.max(1));
                let mut w_full_blk = vec![0.0_f32; n_blk * denom_r];
                let mut r_blk = vec![0.0_f32; n_blk * denom_r];
                let mut qtr_regions: Vec<Vec<f32>> = if c_eff > 0 {
                    rtr_regions
                        .iter()
                        .map(|rtr| {
                            if rtr.is_empty() {
                                Vec::new()
                            } else {
                                vec![0.0_f32; c_eff * denom_r]
                            }
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let mut tile_buf: Vec<f32> = Vec::new();
                let mut s0 = 0usize;
                while s0 < n {
                    let nb = (n - s0).min(n_blk);
                    let s1 = s0 + nb;
                    let tile_rows = panel.tile_rows_for_width(nb);
                    if tile_buf.len() < tile_rows * nb {
                        tile_buf.resize(tile_rows * nb, 0.0_f32);
                    }
                    let mut blk_st = 0usize;
                    while blk_st < m1 {
                        let blk_ed = (blk_st + tile_rows).min(m1);
                        let blk = blk_ed - blk_st;
                        panel.decode_block_sample_slice(blk_st, blk_ed, s0, s1, &mut tile_buf, &pool);
                        let beta_acc = if blk_st == 0 { 0.0_f32 } else { 1.0_f32 };
                        unsafe {
                            cblas_sgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_TRANS,
                                CBLAS_NO_TRANS,
                                nb as CblasInt,
                                denom_r as CblasInt,
                                blk as CblasInt,
                                1.0_f32,
                                tile_buf.as_ptr(),
                                nb as CblasInt,
                                z_panel.as_ptr().add(blk_st * denom_r),
                                denom_r as CblasInt,
                                beta_acc,
                                w_full_blk.as_mut_ptr(),
                                denom_r as CblasInt,
                            );
                        }
                        blk_st = blk_ed;
                    }
                    for (q, reg) in regions.iter().enumerate() {
                        if rtr_regions[q].is_empty() {
                            continue;
                        }
                        let m_q = reg.panel_end - reg.panel_start;
                        let inv_m_minus_f32 = 1.0_f32 / ((m1 - m_q) as f32);
                        let mut r_st_b = reg.panel_start;
                        while r_st_b < reg.panel_end {
                            let r_ed_b = (r_st_b + tile_rows).min(reg.panel_end);
                            let blk = r_ed_b - r_st_b;
                            panel.decode_block_sample_slice(
                                r_st_b,
                                r_ed_b,
                                s0,
                                s1,
                                &mut tile_buf,
                                &pool,
                            );
                            let beta_acc = if r_st_b == reg.panel_start {
                                0.0_f32
                            } else {
                                1.0_f32
                            };
                            unsafe {
                                cblas_sgemm_dispatch(
                                    CBLAS_ROW_MAJOR,
                                    CBLAS_TRANS,
                                    CBLAS_NO_TRANS,
                                    nb as CblasInt,
                                    denom_r as CblasInt,
                                    blk as CblasInt,
                                    1.0_f32,
                                    tile_buf.as_ptr(),
                                    nb as CblasInt,
                                    z_panel.as_ptr().add(r_st_b * denom_r),
                                    denom_r as CblasInt,
                                    beta_acc,
                                    r_blk.as_mut_ptr(),
                                    denom_r as CblasInt,
                                );
                            }
                            r_st_b = r_ed_b;
                        }
                        let blk_elems = nb * denom_r;
                        for idx in 0..blk_elems {
                            r_blk[idx] = (w_full_blk[idx] - r_blk[idx]) * inv_m_minus_f32;
                        }
                        unsafe {
                            cblas_sgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_TRANS,
                                CBLAS_NO_TRANS,
                                nb as CblasInt,
                                denom_r as CblasInt,
                                denom_r as CblasInt,
                                -1.0_f32,
                                denom_u_t_f32.as_ptr().add(s0),
                                n as CblasInt,
                                h_mats_f32[q].as_ptr(),
                                denom_r as CblasInt,
                                1.0_f32,
                                r_blk.as_mut_ptr(),
                                denom_r as CblasInt,
                            );
                            cblas_sgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_TRANS,
                                CBLAS_NO_TRANS,
                                denom_r as CblasInt,
                                denom_r as CblasInt,
                                nb as CblasInt,
                                1.0_f32,
                                r_blk.as_ptr(),
                                denom_r as CblasInt,
                                r_blk.as_ptr(),
                                denom_r as CblasInt,
                                1.0_f32,
                                rtr_regions[q].as_mut_ptr(),
                                denom_r as CblasInt,
                            );
                            if c_eff > 0 {
                                cblas_sgemm_dispatch(
                                    CBLAS_ROW_MAJOR,
                                    CBLAS_NO_TRANS,
                                    CBLAS_NO_TRANS,
                                    c_eff as CblasInt,
                                    denom_r as CblasInt,
                                    nb as CblasInt,
                                    1.0_f32,
                                    q_t_f32.as_ptr().add(s0),
                                    n as CblasInt,
                                    r_blk.as_ptr(),
                                    denom_r as CblasInt,
                                    1.0_f32,
                                    qtr_regions[q].as_mut_ptr(),
                                    denom_r as CblasInt,
                                );
                            }
                        }
                    }
                    s0 = s1;
                }
                if c_eff > 0 {
                    for q in 0..regions.len() {
                        if rtr_regions[q].is_empty() {
                            continue;
                        }
                        unsafe {
                            cblas_sgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_TRANS,
                                CBLAS_NO_TRANS,
                                denom_r as CblasInt,
                                denom_r as CblasInt,
                                c_eff as CblasInt,
                                -1.0_f32,
                                qtr_regions[q].as_ptr(),
                                denom_r as CblasInt,
                                qtr_regions[q].as_ptr(),
                                denom_r as CblasInt,
                                1.0_f32,
                                rtr_regions[q].as_mut_ptr(),
                                denom_r as CblasInt,
                            );
                        }
                    }
                }
            }
            let mut s_mat = if !is_global_mode && has_loro_reg {
                vec![0.0_f64; denom_r * denom_r]
            } else {
                Vec::new()
            };
            for (q, reg) in regions.iter().enumerate() {
                let m_q = reg.panel_end.saturating_sub(reg.panel_start);
                if m_q == 0 || m_q >= m1 {
                    let tail_minus_eig_w: Vec<f64> = mu_global
                        .iter()
                        .map(|&mk| w_tail_global - 1.0 / (mk + delta).max(1e-12))
                        .collect();
                    let min_scale = 1.0 / (mu_max_g + delta).max(1e-12);
                    region_denoms.push(RegionDenom {
                        v_mat_f32: Vec::new(),
                        tail_minus_eig_w,
                        w_tail: w_tail_global,
                        min_denom_scale: min_scale,
                        exact_denom_thresh: exact_denom_thresh_opt,
                    });
                } else {
                    let w_tail_q = w_tails_q[q];
                    let h_mat = &h_mats_f64[q];
                    let rtr = &rtr_regions[q];
                    for i in 0..denom_r {
                        for j in i..denom_r {
                            let off_ij = i * denom_r + j;
                            let off_ji = j * denom_r + i;
                            let rtr_avg = 0.5 * ((rtr[off_ij] as f64) + (rtr[off_ji] as f64));
                            let diag_add = if i == j { delta } else { 0.0 };
                            let val = h_mat[off_ij] + diag_add - w_tail_q * rtr_avg;
                            s_mat[off_ij] = val;
                            s_mat[off_ji] = val;
                        }
                    }
                    let (mut s_evals, mut s_evecs, _) =
                        symmetric_eigh_f64_row_major(&s_mat, denom_r)?;
                    let delta_floor = delta.max(1e-12);
                    // Guard against Schur over-subtraction when w_tail_q is large (low delta):
                    // damp w_tail_q * R_q^T R_q so S_q stays strictly SPD above delta_floor.
                    if s_evals.first().copied().unwrap_or(delta_floor) < delta_floor {
                        let (h_evals, h_evecs, _) = symmetric_eigh_f64_row_major(h_mat, denom_r)?;
                        let eps_h = (0.05 * delta_floor).max(1e-12);
                        let mut t_mat = vec![0.0_f64; denom_r * denom_r];
                        for k in 0..denom_r {
                            let inv_s = 1.0 / (h_evals[k].max(0.0) + eps_h).sqrt();
                            for i in 0..denom_r {
                                t_mat[i * denom_r + k] = h_evecs[i * denom_r + k] * inv_s;
                            }
                        }
                        let mut b_mat = vec![0.0_f64; denom_r * denom_r];
                        for i in 0..denom_r {
                            for j in i..denom_r {
                                let off_ij = i * denom_r + j;
                                let off_ji = j * denom_r + i;
                                let val = w_tail_q
                                    * 0.5
                                    * ((rtr[off_ij] as f64) + (rtr[off_ji] as f64));
                                b_mat[off_ij] = val;
                                b_mat[off_ji] = val;
                            }
                        }
                        let mut tmp_bt = vec![0.0_f64; denom_r * denom_r];
                        let mut m_mat = vec![0.0_f64; denom_r * denom_r];
                        unsafe {
                            cblas_dgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_NO_TRANS,
                                CBLAS_NO_TRANS,
                                denom_r as CblasInt,
                                denom_r as CblasInt,
                                denom_r as CblasInt,
                                1.0_f64,
                                b_mat.as_ptr(),
                                denom_r as CblasInt,
                                t_mat.as_ptr(),
                                denom_r as CblasInt,
                                0.0_f64,
                                tmp_bt.as_mut_ptr(),
                                denom_r as CblasInt,
                            );
                            cblas_dgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_TRANS,
                                CBLAS_NO_TRANS,
                                denom_r as CblasInt,
                                denom_r as CblasInt,
                                denom_r as CblasInt,
                                1.0_f64,
                                t_mat.as_ptr(),
                                denom_r as CblasInt,
                                tmp_bt.as_ptr(),
                                denom_r as CblasInt,
                                0.0_f64,
                                m_mat.as_mut_ptr(),
                                denom_r as CblasInt,
                            );
                        }
                        for i in 0..denom_r {
                            for j in (i + 1)..denom_r {
                                let avg = 0.5 * (m_mat[i * denom_r + j] + m_mat[j * denom_r + i]);
                                m_mat[i * denom_r + j] = avg;
                                m_mat[j * denom_r + i] = avg;
                            }
                        }
                        let (m_evals, _, _) = symmetric_eigh_f64_row_major(&m_mat, denom_r)?;
                        let rho_max = m_evals.last().copied().unwrap_or(1.0);
                        if rho_max.is_finite() && rho_max > 0.9 {
                            let schur_alpha = (0.9 / rho_max).clamp(0.0, 1.0);
                            for i in 0..denom_r {
                                for j in i..denom_r {
                                    let off_ij = i * denom_r + j;
                                    let off_ji = j * denom_r + i;
                                    let rtr_avg = 0.5
                                        * ((rtr[off_ij] as f64) + (rtr[off_ji] as f64));
                                    let diag_add = if i == j { delta } else { 0.0 };
                                    let val = h_mat[off_ij] + diag_add
                                        - schur_alpha * w_tail_q * rtr_avg;
                                    s_mat[off_ij] = val;
                                    s_mat[off_ji] = val;
                                }
                            }
                            let (se2, sv2, _) = symmetric_eigh_f64_row_major(&s_mat, denom_r)?;
                            s_evals = se2;
                            s_evecs = sv2;
                        }
                    }
                    let tail_minus_eig_w: Vec<f64> = s_evals
                        .iter()
                        .map(|&e| w_tail_q - 1.0 / e.max(delta_floor))
                        .collect();
                    let s_max = s_evals.last().copied().unwrap_or(delta_floor).max(delta_floor);
                    let min_scale_q = 1.0 / s_max;
                    let v_mat_f32: Vec<f32> = s_evecs.iter().map(|&v| v as f32).collect();
                    region_denoms.push(RegionDenom {
                        v_mat_f32,
                        tail_minus_eig_w,
                        w_tail: w_tail_q,
                        min_denom_scale: min_scale_q,
                        exact_denom_thresh: exact_denom_thresh_opt,
                    });
                }
            }
        } else {
            let gamma_fallback = (1.0 / (1.0 + delta)).max(1e-6);
            for _ in 0..n_regions {
                region_denoms.push(RegionDenom {
                    v_mat_f32: Vec::new(),
                    tail_minus_eig_w: Vec::new(),
                    w_tail: gamma_fallback,
                    min_denom_scale: gamma_fallback,
                    exact_denom_thresh: exact_denom_thresh_opt,
                });
            }
        }

        // In LORO/LOCO mode, collect out-of-region panel SNPs for purely genotype-based
        // Schur-complement denominator calibration (d_exact / d_ny_raw) and diagnostic lambda_GC.
        // Never apply phenotype-based genomic control (cal_trim stays 1.0 in all modes).
        if !is_global_mode {
            const N_LOCO_CAL_TARGET: usize = 32;
            let mut panel_chi2_raw: Vec<f64> = Vec::with_capacity(m1);
            let mut z_rot_panel: Vec<f32> = Vec::new();
            for (q, reg) in regions.iter().enumerate() {
                if reg.panel_end <= reg.panel_start {
                    continue;
                }
                let u_q = &u_regions_f64[q];
                let s2_q = sigma2_regions[q];
                let rd = &region_denoms[q];
                let (r_st, r_ed) = (reg.panel_start, reg.panel_end);
                let len_q = r_ed - r_st;
                let quota_q = ((((len_q as f64) * (N_LOCO_CAL_TARGET as f64)) / (m1.max(1) as f64))
                    .round()
                    .max(1.0) as usize)
                    .min(len_q);
                let mut picked_q = 0usize;
                let mut next_cal_idx = if quota_q > 0 {
                    (len_q / 2) / quota_q
                } else {
                    usize::MAX
                };
                let use_rot = denom_r > 0 && !rd.v_mat_f32.is_empty();
                if use_rot {
                    z_rot_panel.resize(len_q * denom_r, 0.0_f32);
                    unsafe {
                        let z_src = z_panel.as_ptr().add(r_st * denom_r);
                        cblas_sgemm_dispatch(
                            CBLAS_ROW_MAJOR,
                            CBLAS_NO_TRANS,
                            CBLAS_NO_TRANS,
                            len_q as CblasInt,
                            denom_r as CblasInt,
                            denom_r as CblasInt,
                            1.0_f32,
                            z_src,
                            denom_r as CblasInt,
                            rd.v_mat_f32.as_ptr(),
                            denom_r as CblasInt,
                            0.0_f32,
                            z_rot_panel.as_mut_ptr(),
                            denom_r as CblasInt,
                        );
                    }
                }
                for (local_i, row_i) in (r_st..r_ed).enumerate() {
                    let g_ss = panel.row_ss[row_i];
                    if g_ss > 1e-10 {
                        // u_q is orthogonal to Q, so g_raw^T u_q == (P g_raw)^T u_q.
                        panel.decode_row_raw(row_i, &mut row_scratch);
                        let mut dot = 0.0_f64;
                        for i in 0..n {
                            dot += (row_scratch[i] as f64) * u_q[i];
                        }
                        let (d_ny, d_top_val, d_tail_val) = if denom_r > 0 {
                            let z_row = if use_rot {
                                &z_rot_panel[local_i * denom_r..(local_i + 1) * denom_r]
                            } else {
                                &z_panel[row_i * denom_r..(row_i + 1) * denom_r]
                            };
                            let mut quad = 0.0_f64;
                            let mut top_ss = 0.0_f64;
                            for k in 0..denom_r {
                                let zv = z_row[k] as f64;
                                let zv2 = zv * zv;
                                top_ss += zv2;
                                quad += rd.tail_minus_eig_w[k] * zv2;
                            }
                            let d_ny = (rd.w_tail * g_ss - quad).max(rd.min_denom_scale * g_ss);
                            let d_top = (rd.w_tail * top_ss - quad).max(0.0);
                            let d_tail = rd.w_tail * (g_ss - top_ss).max(0.0);
                            (d_ny, d_top, d_tail)
                        } else {
                            (rd.w_tail * g_ss, 0.0, rd.w_tail * g_ss)
                        };
                        if local_i >= next_cal_idx
                            && picked_q < quota_q
                            && loco_cal_regs.len() < N_LOCO_CAL_TARGET
                        {
                            project_out_f32(&q_t_f32, c_eff, n, &mut row_scratch);
                            loco_cal_g_t.extend_from_slice(&row_scratch);
                            loco_cal_regs.push(q);
                            loco_cal_d_ny.push(d_ny);
                            loco_cal_d_top.push(d_top_val);
                            loco_cal_d_tail.push(d_tail_val);
                            picked_q += 1;
                            next_cal_idx = if picked_q < quota_q {
                                (picked_q * len_q + len_q / 2) / quota_q
                            } else {
                                usize::MAX
                            };
                        }
                        let c2 = (dot * dot) / (s2_q * d_ny);
                        if c2.is_finite() && c2 >= 0.0 {
                            panel_chi2_raw.push(c2);
                        }
                    }
                }
            }
            z_panel.clear();
            z_panel.shrink_to_fit();
            z_rot_panel.clear();
            z_rot_panel.shrink_to_fit();

            panel_chi2_raw
                .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n_p = panel_chi2_raw.len();
            if n_p >= 10 {
                let med_raw = panel_chi2_raw[n_p / 2];
                lambda_gc_raw = med_raw / CHI2_DF1_MEDIAN;
                lambda_gc_cal = lambda_gc_raw;
            }
        } else {
            z_panel.clear();
            z_panel.shrink_to_fit();
        }

        // Clone U_r^T for CPU scan only when GPU 2-bit fused scan is unavailable and not yet cached.
        if denom_r > 0 && denom_u_t_owned.is_empty() && (gpu_ctx.is_none() || count_plan.is_none()) {
            denom_u_t_owned = denom_u_t_f32.to_vec();
        }
    }

    // Purely genotype-based out-of-region Schur-complement calibration for LORO/LOCO
    // spectral denominators: removes the systematic downward bias of block-diagonal
    // H_q = U^T K_{-q} U without using phenotype y.
    if !is_global_mode && loco_cal_regs.len() >= 4 {
        let cal_max_iter = if delta < 0.1 { 160 } else { 60 };
        if let Ok((d_exact_cal, _)) = batched_loro_pcg_quad_forms(
            &panel,
            m1,
            n,
            &regions,
            &q_t_f32,
            c_eff,
            delta,
            &mut precond,
            &loco_cal_g_t,
            &loco_cal_regs,
            1e-3,
            cal_max_iter,
            &pool,
            gpu_panel_arg,
            CAL_PCG_WORK_BUDGET_BYTES,
        ) {
            let mut ratios: Vec<f64> = Vec::with_capacity(loco_cal_regs.len());
            let mut s11 = 0.0_f64;
            let mut s12 = 0.0_f64;
            let mut s22 = 0.0_f64;
            let mut b1 = 0.0_f64;
            let mut b2 = 0.0_f64;
            for i in 0..loco_cal_regs.len() {
                let de = d_exact_cal[i];
                let dny = loco_cal_d_ny[i];
                if de.is_finite() && de > 1e-12 && dny.is_finite() && dny > 1e-12 {
                    let r_val = de / dny;
                    if r_val.is_finite() && r_val > 0.25 && r_val < 4.0 {
                        ratios.push(r_val);
                        let f_top = (loco_cal_d_top[i] / dny).clamp(0.0, 1.5);
                        let f_tail = (loco_cal_d_tail[i] / dny).clamp(0.0, 1.5);
                        s11 += f_top * f_top;
                        s12 += f_top * f_tail;
                        s22 += f_tail * f_tail;
                        b1 += f_top * r_val;
                        b2 += f_tail * r_val;
                    }
                }
            }
            if ratios.len() >= 4 {
                ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let g_scale = ratios[ratios.len() / 2];
                let has_top_basis = region_denoms
                    .first()
                    .map(|rd| !rd.tail_minus_eig_w.is_empty())
                    .unwrap_or(false);
                let mut a_top_g = g_scale;
                let mut a_tail_g = g_scale;
                let det = s11 * s22 - s12 * s12;
                if has_top_basis && ratios.len() >= 6 && det > 1e-10 {
                    let at = (s22 * b1 - s12 * b2) / det;
                    let al = (-s12 * b1 + s11 * b2) / det;
                    if at.is_finite()
                        && al.is_finite()
                        && at > 0.25
                        && at < 4.0
                        && al > 0.25
                        && al < 4.0
                    {
                        a_top_g = at;
                        a_tail_g = al;
                    }
                }
                for rd in region_denoms.iter_mut() {
                    let old_w_tail = rd.w_tail;
                    let new_w_tail = old_w_tail * a_tail_g;
                    for w in rd.tail_minus_eig_w.iter_mut() {
                        let inv_eig = old_w_tail - *w;
                        *w = new_w_tail - a_top_g * inv_eig;
                    }
                    rd.w_tail = new_w_tail;
                    rd.min_denom_scale *= a_top_g.min(a_tail_g);
                }
                cal_trim = g_scale;
                lambda_gc_cal = lambda_gc_raw / g_scale;
            }
        }
    }
    drop(loco_cal_g_t);
    drop(loco_cal_regs);
    drop(loco_cal_d_ny);
    drop(loco_cal_d_top);
    drop(loco_cal_d_tail);
    let schur_cal_secs = t_schur_cal.elapsed().as_secs_f64();

    // Step 6 + 7 (Single-Pass Direct Write): Stream all M_total SNPs to AsyncTsvWriter with
    let t_scan = Instant::now();
    // inline windowed GPU/BLAS-3 PCG Wald refinement (zero temp file, zero 2nd TSV rewrite).
    struct PendingCand {
        byte_start: usize,
        byte_end: usize,
        bim_idx: usize,
        chrom: String,
        pos: i32,
        snp_name: String,
        ref_allele: String,
        alt_allele: String,
        q: usize,
        af: f64,
        miss: f64,
        g_dot_u: f64,
        use_wald_alt: bool,
    }

    const FMT_CHUNK: usize = 128;
    const FLUSH_TEXT_BYTES: usize = 48 * 1024 * 1024;

    struct TempTsvGuard {
        path: Option<std::path::PathBuf>,
    }
    impl Drop for TempTsvGuard {
        fn drop(&mut self) {
            if let Some(p) = self.path.take() {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
    let use_atomic_tmp = out_tsv != "/dev/null" && !out_tsv.is_empty();
    let (writer_target, mut tmp_tsv_guard) = if use_atomic_tmp {
        static TMP_TSV_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = TMP_TSV_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_path = std::path::PathBuf::from(format!(
            "{out_tsv}.mflmm.{}.{}.tmp",
            std::process::id(),
            seq
        ));
        let target = tmp_path.to_string_lossy().into_owned();
        (target, TempTsvGuard { path: Some(tmp_path) })
    } else {
        (out_tsv.to_string(), TempTsvGuard { path: None })
    };
    let writer = AsyncTsvWriter::with_config(
        &writer_target,
        b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\n",
        32 * 1024 * 1024,
        8,
    )?;
    let mut pending_text: Vec<u8> = Vec::new();
    let mut pending_cands: Vec<PendingCand> = Vec::new();
    let mut pending_cand_g_t: Vec<f32> = Vec::new();
    struct RefineStats {
        requested: usize,
        succeeded: usize,
        failed: usize,
        iter_sum: f64,
        secs: f64,
    }
    let refine_strict = std::env::var("JANUSX_MFLMM_REFINE_STRICT")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let mut refine_line_buf = String::with_capacity(160);
    let mut refine_stats = RefineStats {
        requested: 0,
        succeeded: 0,
        failed: 0,
        iter_sum: 0.0,
        secs: 0.0,
    };
    let exact_chol_cache = std::cell::RefCell::new(ExactRefineCholeskyCache::new(n, m1));

    let flush_pending = |pending_text: &mut Vec<u8>,
                             pending_cands: &mut Vec<PendingCand>,
                             pending_cand_g_t: &mut Vec<f32>,
                             precond: &mut Option<NystromPreconditioner>,
                             refine_stats: &mut RefineStats,
                             refine_line_buf: &mut String,
                             refined_chi2_map: &mut std::collections::HashMap<usize, f64>|
     -> Result<(), String> {
        if pending_text.is_empty() && pending_cands.is_empty() {
            return Ok(());
        }
        if pending_cands.is_empty() {
            writer.send(std::mem::take(pending_text))?;
            return Ok(());
        }
        let t_ref = Instant::now();
        let cand_regions: Vec<usize> = pending_cands.iter().map(|c| c.q).collect();
        let ref_tol = if m_total <= 2048 || delta < 0.1 { 1e-4 } else { 5e-4 };
        let ref_max_iter = if delta < 0.1 { 160 } else { 80 };
        let (d_exact_vec, avg_it) = {
            let mut chol_opt = exact_chol_cache.borrow_mut();
            if chol_opt.is_enabled() {
                match chol_opt.solve_quad_forms(
                    &panel,
                    m1,
                    n,
                    &regions,
                    q_t_f64,
                    c_eff,
                    delta,
                    pending_cand_g_t,
                    &cand_regions,
                    &pool,
                ) {
                    Ok(v) => (v, 1.0_f64),
                    Err(_) => batched_loro_pcg_quad_forms(
                        &panel,
                        m1,
                        n,
                        &regions,
                        &q_t_f32,
                        c_eff,
                        delta,
                        precond,
                        pending_cand_g_t,
                        &cand_regions,
                        ref_tol,
                        ref_max_iter,
                        &pool,
                        gpu_panel_arg,
                        48 * 1024 * 1024,
                    )?,
                }
            } else {
                batched_loro_pcg_quad_forms(
                    &panel,
                    m1,
                    n,
                    &regions,
                    &q_t_f32,
                    c_eff,
                    delta,
                    precond,
                    pending_cand_g_t,
                    &cand_regions,
                    ref_tol,
                    ref_max_iter,
                    &pool,
                    gpu_panel_arg,
                    48 * 1024 * 1024,
                )?
            }
        };
        refine_stats.secs += t_ref.elapsed().as_secs_f64();
        refine_stats.requested += pending_cands.len();
        refine_stats.iter_sum += avg_it * (pending_cands.len() as f64);

        let mut out_buf = Vec::with_capacity(pending_text.len() + pending_cands.len() * 16);
        let mut cursor = 0usize;
        for (i, c) in pending_cands.iter().enumerate() {
            if c.byte_start > cursor {
                out_buf.extend_from_slice(&pending_text[cursor..c.byte_start]);
            }
            let d_exact = d_exact_vec[i];
            let mut wrote_refined = false;
            if d_exact.is_finite() && d_exact > 1e-12 {
                let beta_std = c.g_dot_u / d_exact;
                let s2_use = if c.use_wald_alt {
                    let y_u_q = y_dot_u_regions[c.q];
                    let rss_alt = (y_u_q - c.g_dot_u * beta_std).max(1e-12 * y_u_q.max(1e-30));
                    rss_alt / (df - 1.0)
                } else {
                    sigma2_regions[c.q]
                };
                let beta = beta_std * y_scale;
                let se = (s2_use / d_exact).sqrt() * y_scale;
                let chisq = (c.g_dot_u * c.g_dot_u) / (s2_use * d_exact);
                if chisq.is_finite() && chisq >= 0.0 {
                    let pwald = chi2_sf_df1(chisq);
                    refine_line_buf.clear();
                    let _ = write!(
                        refine_line_buf,
                        "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.8e}\t{:.8e}\t{:.4e}\t{:.4e}\n",
                        c.chrom,
                        c.pos,
                        c.snp_name,
                        c.ref_allele,
                        c.alt_allele,
                        c.af,
                        c.miss,
                        beta,
                        se,
                        chisq,
                        pwald
                    );
                    out_buf.extend_from_slice(refine_line_buf.as_bytes());
                    if (c.bim_idx % sub_chi2_stride) == 0 {
                        refined_chi2_map.insert(c.bim_idx, chisq);
                    }
                    wrote_refined = true;
                }
            }
            if wrote_refined {
                refine_stats.succeeded += 1;
            } else {
                refine_stats.failed += 1;
                if refine_strict {
                    return Err(format!(
                        "mflmm strict refinement failed for {}:{}",
                        c.chrom,
                        c.pos
                    ));
                }
                out_buf.extend_from_slice(&pending_text[c.byte_start..c.byte_end]);
            }
            cursor = c.byte_end;
        }
        if cursor < pending_text.len() {
            out_buf.extend_from_slice(&pending_text[cursor..]);
        }
        writer.send(out_buf)?;
        pending_text.clear();
        pending_cands.clear();
        pending_cand_g_t.clear();
        Ok(())
    };

    let mut row_start = 0usize;
    let mut next_progress_emit = if progress_every > 0 {
        progress_every
    } else {
        usize::MAX
    };
    if let Some(cb) = progress_cb {
        cb(0, m_total)?;
    }
    let mut emit_progress = |done: usize| -> Result<(), String> {
        if progress_every > 0 && done >= next_progress_emit {
            if let Some(cb) = progress_cb {
                cb(done.min(m_total), m_total)?;
            }
            while next_progress_emit <= done {
                next_progress_emit = next_progress_emit.saturating_add(progress_every);
            }
        }
        Ok(())
    };

    // Fast 2-bit GPU fused scan path for Global, LOCO, and LORO modes
    // (zero f32 genotype decode for 99.99% of SNPs; 1-region active RHS cache keeps GPU RAM flat).
    if denom_r > 0 {
        if let (Some(ctx), Some(cplan)) = (gpu_ctx.as_deref(), count_plan.as_ref()) {
            struct PendingMflmmGpuRun {
                slot: usize,
                q: usize,
                k_neg: usize,
                proj_cols: usize,
                run_st: usize,
                run_ed: usize,
                first_bim_idx: usize,
                block_row_end: Option<usize>,
                packed_block: Arc<Vec<u8>>,
                kept_gpu_meta: Arc<Vec<(u32, usize, usize, f64, f64, f64)>>,
                kept_luts: Arc<Vec<f32>>,
                bim_block: Arc<MflmmBimBlock>,
            }

            let gpu_scan_block = ((16 * 1024 * 1024) / bytes_per_snp.max(1)).clamp(2048, 16_384);
            let mut gpu_bim_reader = BimChunkReader::open(&self.bed_prefix)?;
            let mut gpu_raw_bim = RawBimChunk::default();
            let mut kept_row_idx_u32: Vec<u32> = Vec::with_capacity(gpu_scan_block);
            let mut gpu_d_f64 = vec![0.0_f64; gpu_scan_block];
            let mut gpu_proj_f32: Vec<f32> = Vec::new();
            let mut u_rot_scratch: Vec<f32> = Vec::new();
            let mut cand_scratch = vec![0.0_f32; n];
            let mut active_gpu_reg: Option<(usize, Bed2BitRhsMatrix, Bed2BitRhsMatrix, usize)> =
                None;
            let mut gpu_async = ctx.create_fvlmm_async().ok();
            let mut pending_gpu: Option<PendingMflmmGpuRun> = None;
            let mut next_gpu_slot: usize = 0;
            let n_f64 = n as f64;
            let mut gpu_failed = false;

            let mut consume_gpu_run = |q: usize,
                                       k_neg: usize,
                                       proj_cols: usize,
                                       run_st: usize,
                                       run_ed: usize,
                                       packed_block: &[u8],
                                       kept_gpu_meta: &[(u32, usize, usize, f64, f64, f64)],
                                       kept_luts: &[f32],
                                       bim_block: &MflmmBimBlock,
                                       gpu_d_run: &[f64],
                                       gpu_proj_run: &[f32],
                                       precond: &mut Option<NystromPreconditioner>| -> Result<(), String> {
                let run_len = run_ed - run_st;
                let rd = &region_denoms[q];
                let s2_q = sigma2_regions[q];
                let w_tail = rd.w_tail;
                let min_scale = rd.min_denom_scale;

                let t_assoc = stage_timing.then(Instant::now);
                let n_fmt_chunks = run_len.div_ceil(FMT_CHUNK);
                let precond_ref = precond.as_ref();
                let format_gpu_chunks = || -> Vec<(
                    String,
                    usize,
                    Vec<(usize, f64)>,
                    Vec<(usize, usize, usize, f64, bool)>,
                )> {
                    (0..n_fmt_chunks)
                        .into_par_iter()
                        .map(|c_i| {
                            let st = c_i * FMT_CHUNK;
                            let ed = (st + FMT_CHUNK).min(run_len);
                            let mut buf = String::with_capacity((ed - st) * 96);
                            let mut sub_chi2 =
                                Vec::with_capacity((ed - st) / sub_chi2_stride + 1);
                            let mut cands: Vec<(usize, usize, usize, f64, bool)> = Vec::new();
                            let mut local_tested = 0usize;
                            for loc in st..ed {
                                let idx = run_st + loc;
                                let (local_u32, bim_idx, q_i, af, miss, g_ss) = kept_gpu_meta[idx];
                                let proj_row =
                                    &gpu_proj_run[loc * proj_cols..(loc + 1) * proj_cols];
                                let mut g_dot_u = proj_row[0] as f64;
                                let mut proj_ss = 0.0_f64;
                                for c in 0..c_eff {
                                    let v = proj_row[1 + c] as f64;
                                    proj_ss += v * v;
                                }
                                let mut g_perp_ss = (g_ss - proj_ss).max(0.0);
                                let d_ny = if g_perp_ss <= (1e-4 * g_ss).max(1e-2) {
                                    // Exact f64 recheck for collinear / near-collinear SNPs
                                    // to prevent catastrophic cancellation in g_ss - proj_ss.
                                    let li = local_u32 as usize;
                                    let packed_row = &packed_block
                                        [li * bytes_per_snp..(li + 1) * bytes_per_snp];
                                    let lut = &kept_luts[idx * 4..(idx + 1) * 4];
                                    let mut g_f64 = vec![0.0_f64; n];
                                    for (i, &s) in sample_idx.iter().enumerate() {
                                        let code = (packed_row[s >> 2] >> ((s & 3) << 1)) & 3;
                                        g_f64[i] = lut[code as usize] as f64;
                                    }
                                    let Some((exact_ss, exact_dot)) = recheck_collinear_f64(
                                        &mut g_f64,
                                        &q_t_f64,
                                        c_eff,
                                        &u_regions_f64[q_i],
                                    ) else {
                                        continue;
                                    };
                                    g_perp_ss = exact_ss;
                                    g_dot_u = exact_dot;
                                    if let Some(p) = precond_ref {
                                        let u_t = p.eigenvectors_t_f32();
                                        let mut z_raw = vec![0.0_f64; denom_r];
                                        for k_i in 0..denom_r {
                                            let u_row = &u_t[k_i * n..(k_i + 1) * n];
                                            let mut d = 0.0_f64;
                                            for i in 0..n {
                                                d += g_f64[i] * (u_row[i] as f64);
                                            }
                                            z_raw[k_i] = d;
                                        }
                                        let rd = &region_denoms[q_i];
                                        let mut quad = 0.0_f64;
                                        if !rd.v_mat_f32.is_empty() {
                                            for k_j in 0..denom_r {
                                                let mut z_rot = 0.0_f64;
                                                for k_i in 0..denom_r {
                                                    z_rot += z_raw[k_i]
                                                        * (rd.v_mat_f32[k_i * denom_r + k_j]
                                                            as f64);
                                                }
                                                quad += rd.tail_minus_eig_w[k_j] * z_rot * z_rot;
                                            }
                                        } else {
                                            for k_j in 0..denom_r {
                                                quad += rd.tail_minus_eig_w[k_j]
                                                    * z_raw[k_j]
                                                    * z_raw[k_j];
                                            }
                                        }
                                        (w_tail * g_perp_ss - quad).max(min_scale * g_perp_ss)
                                    } else {
                                        w_tail * g_perp_ss
                                    }
                                } else {
                                    let mut d_neg = 0.0_f64;
                                    for c in 0..k_neg {
                                        let v = proj_row[1 + c_eff + c] as f64;
                                        d_neg += v * v;
                                    }
                                    (w_tail * g_perp_ss - gpu_d_run[loc] + d_neg)
                                        .max(min_scale * g_perp_ss)
                                };
                                let eff_denom = d_ny;
                                let chisq = (g_dot_u * g_dot_u) / (s2_q * eff_denom);
                                if !chisq.is_finite() || chisq < 0.0 {
                                    continue;
                                }
                                let beta = (g_dot_u / eff_denom) * y_scale;
                                let se = (s2_q / eff_denom).sqrt() * y_scale;
                                let pwald = chi2_sf_df1(chisq);
                                let chrom = bim_block.chrom(bim_idx);
                                let pos = bim_block.pos(bim_idx);
                                let snp_name = resolve_snp_name(bim_block.snp(bim_idx), chrom, pos);
                                let line_start = buf.len();
                                let _ = write!(
                                    buf,
                                    "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.8e}\t{:.8e}\t{:.4e}\t{:.4e}\n",
                                    chrom,
                                    pos,
                                    snp_name,
                                    bim_block.ref_allele(bim_idx),
                                    bim_block.alt_allele(bim_idx),
                                    af,
                                    miss,
                                    beta,
                                    se,
                                    chisq,
                                    pwald
                                );
                                let line_end = buf.len();
                                if (bim_idx % sub_chi2_stride) == 0 {
                                    sub_chi2.push((bim_idx, chisq));
                                }
                                let use_wald_alt = chisq >= refine_chisq_thresh;
                                if use_wald_alt || chisq >= rd.exact_denom_thresh {
                                    cands.push((line_start, line_end, idx, g_dot_u, use_wald_alt));
                                }
                                local_tested += 1;
                            }
                            (buf, local_tested, sub_chi2, cands)
                        })
                        .collect()
                };
                let formatted = if let Some(ref tp) = pool {
                    tp.install(format_gpu_chunks)
                } else {
                    format_gpu_chunks()
                };
                if let Some(t0) = t_assoc {
                    scan_assoc_secs += t0.elapsed().as_secs_f64();
                }
                let t_tsv = stage_timing.then(Instant::now);
                let block_has_cands = formatted.iter().any(|(_, _, _, c)| !c.is_empty());
                if pending_cands.is_empty() && !block_has_cands {
                    let total_bytes: usize = formatted.iter().map(|(b, _, _, _)| b.len()).sum();
                    let mut direct_buf = Vec::with_capacity(total_bytes);
                    for (buf, chunk_tested, sub_chi2, _) in formatted {
                        scan_chi2_sub.extend_from_slice(&sub_chi2);
                        direct_buf.extend_from_slice(buf.as_bytes());
                        n_snps_tested += chunk_tested;
                    }
                    writer.send(direct_buf)?;
                } else {
                    for (buf, chunk_tested, sub_chi2, cands) in formatted {
                        scan_chi2_sub.extend_from_slice(&sub_chi2);
                        let buf_bytes = buf.as_bytes();
                        let mut buf_cursor = 0usize;
                        for (line_start, line_end, idx, g_dot_u, use_wald_alt) in cands {
                            if line_start > buf_cursor {
                                pending_text
                                    .extend_from_slice(&buf_bytes[buf_cursor..line_start]);
                            }
                            if pending_cands.len() >= refine_cand_batch {
                                flush_pending(
                                    &mut pending_text,
                                    &mut pending_cands,
                                    &mut pending_cand_g_t,
                                    precond,
                                    &mut refine_stats,
                                    &mut refine_line_buf,
                                    &mut refined_chi2_map,
                                )?;
                            }
                            let cand_start = pending_text.len();
                            pending_text.extend_from_slice(&buf_bytes[line_start..line_end]);
                            let cand_end = pending_text.len();
                            buf_cursor = line_end;
                            let (local_u32, bim_idx, q_i, af, miss, _g_ss) = kept_gpu_meta[idx];
                            let li = local_u32 as usize;
                            let packed_row =
                                &packed_block[li * bytes_per_snp..(li + 1) * bytes_per_snp];
                            if decode_and_qc_snp_row(
                                packed_row,
                                sample_idx,
                                maf_min,
                                miss_max,
                                het_max,
                                &mut cand_scratch,
                            )
                            .is_some()
                            {
                                if pending_cand_g_t.capacity() == 0 {
                                    pending_cand_g_t.reserve_exact(refine_cand_batch * n);
                                    pending_cands.reserve_exact(refine_cand_batch);
                                }
                                project_out_f32(&q_t_f32, c_eff, n, &mut cand_scratch);
                                let cand_chrom = bim_block.chrom(bim_idx);
                                let cand_pos = bim_block.pos(bim_idx);
                                let cand_snp = resolve_snp_name(bim_block.snp(bim_idx), cand_chrom, cand_pos);
                                pending_cands.push(PendingCand {
                                    byte_start: cand_start,
                                    byte_end: cand_end,
                                    bim_idx,
                                    chrom: cand_chrom.to_owned(),
                                    pos: cand_pos,
                                    snp_name: cand_snp,
                                    ref_allele: bim_block.ref_allele(bim_idx).to_owned(),
                                    alt_allele: bim_block.alt_allele(bim_idx).to_owned(),
                                    q: q_i,
                                    af,
                                    miss,
                                    g_dot_u,
                                    use_wald_alt,
                                });
                                pending_cand_g_t.extend_from_slice(&cand_scratch);
                            }
                            if pending_cands.len() >= refine_cand_batch
                                || pending_text.len() >= FLUSH_TEXT_BYTES
                            {
                                flush_pending(
                                    &mut pending_text,
                                    &mut pending_cands,
                                    &mut pending_cand_g_t,
                                    precond,
                                    &mut refine_stats,
                                    &mut refine_line_buf,
                                    &mut refined_chi2_map,
                                )?;
                            }
                        }
                        if buf_cursor < buf_bytes.len() {
                            pending_text.extend_from_slice(&buf_bytes[buf_cursor..]);
                        }
                        n_snps_tested += chunk_tested;
                    }
                    if pending_cands.len() >= refine_cand_batch
                        || pending_text.len() >= FLUSH_TEXT_BYTES
                    {
                        flush_pending(
                            &mut pending_text,
                            &mut pending_cands,
                            &mut pending_cand_g_t,
                            precond,
                            &mut refine_stats,
                            &mut refine_line_buf,
                            &mut refined_chi2_map,
                        )?;
                    }
                }
                if let Some(t0) = t_tsv {
                    scan_tsv_secs += t0.elapsed().as_secs_f64();
                }
                Ok(())
            };

            while row_start < m_total && !gpu_failed {
                check_ctrlc()?;
                let row_end = (row_start + gpu_scan_block).min(m_total);
                let cur_rows = row_end - row_start;
                let cur_bim_block = Arc::new(MflmmBimBlock::read_from_reader(
                    &mut gpu_bim_reader,
                    &mut gpu_raw_bim,
                    row_start,
                    row_end,
                )?);
                if has_bimranges && !cur_bim_block.any_matches_bimranges(bimranges) {
                    row_start = row_end;
                    if pending_gpu.is_none() {
                        emit_progress(row_start)?;
                    }
                    continue;
                }
                let t_dec = stage_timing.then(Instant::now);
                let packed_block_ref = matrix.read_source_range(row_start, row_end)?;
                let bim_ref = cur_bim_block.as_ref();

                let qc_chunk = || -> Vec<Option<(u32, usize, usize, f64, f64, f64, [f32; 4])>> {
                    (0..cur_rows)
                        .into_par_iter()
                        .map(|local_i| {
                            let bim_idx = row_start + local_i;
                            if has_bimranges && !bim_ref.matches_bimranges(bim_idx, bimranges) {
                                return None;
                            }
                            if snps_only
                                && (!is_simple_snp_allele(bim_ref.ref_allele(bim_idx))
                                    || !is_simple_snp_allele(bim_ref.alt_allele(bim_idx)))
                            {
                                return None;
                            }
                            let packed_row = &packed_block_ref
                                [local_i * bytes_per_snp..(local_i + 1) * bytes_per_snp];
                            let (c0, c2, c3) = cplan.count_c023(packed_row);
                            let n_obs = (c0 + c2 + c3) as usize;
                            if n_obs == 0 {
                                return None;
                            }
                            let miss = ((n - n_obs) as f64) / n_f64;
                            if miss > miss_max {
                                return None;
                            }
                            let n_obs_f = n_obs as f64;
                            // Dosage counts allele1 (code 0b11 -> 2, 0b10 -> 1, 0b00 -> 0).
                            let sum_g = 2.0 * (c3 as f64) + (c2 as f64);
                            let af = sum_g / (2.0 * n_obs_f);
                            let maf = af.min(1.0 - af);
                            if maf < maf_min {
                                return None;
                            }
                            let het = (c2 as f64) / n_obs_f;
                            if het > het_max {
                                return None;
                            }
                            let mean = sum_g / n_obs_f;
                            let sum_sq = 4.0 * (c3 as f64) + (c2 as f64);
                            let var = (sum_sq / n_obs_f - mean * mean).max(0.0);
                            if !var.is_finite() || var <= 1e-8 {
                                return None;
                            }
                            let g_ss = var * n_obs_f;
                            let lut4 = [
                                (-mean) as f32,
                                0.0_f32,
                                (1.0 - mean) as f32,
                                (2.0 - mean) as f32,
                            ];
                            let q = if is_global_mode {
                                0
                            } else {
                                resolve_loro_region(
                                    &region_lookup,
                                    bim_ref.chrom(bim_idx),
                                    bim_ref.pos(bim_idx),
                                    fallback_region_id,
                                )
                            };
                            Some((local_i as u32, bim_idx, q, af, miss, g_ss, lut4))
                        })
                        .collect()
                };
                let qc_res = if let Some(ref tp) = pool {
                    tp.install(qc_chunk)
                } else {
                    qc_chunk()
                };

                let mut kept_gpu_meta_vec: Vec<(u32, usize, usize, f64, f64, f64)> =
                    Vec::with_capacity(cur_rows);
                kept_row_idx_u32.clear();
                let mut kept_luts_vec: Vec<f32> = Vec::with_capacity(cur_rows * 4);
                for item in qc_res.into_iter().flatten() {
                    let (local_u32, bim_idx, q, af, miss, g_ss, lut4) = item;
                    kept_gpu_meta_vec.push((local_u32, bim_idx, q, af, miss, g_ss));
                    kept_row_idx_u32.push(local_u32);
                    kept_luts_vec.extend_from_slice(&lut4);
                }
                if let Some(t0) = t_dec {
                    scan_decode_secs += t0.elapsed().as_secs_f64();
                }
                let n_kept = kept_gpu_meta_vec.len();
                if n_kept == 0 {
                    row_start = row_end;
                    if pending_gpu.is_none() {
                        emit_progress(row_start)?;
                    }
                    continue;
                }

                let packed_block_arc = if gpu_async.is_some() {
                    Some(Arc::new(packed_block_ref.to_vec()))
                } else {
                    None
                };
                let kept_gpu_meta_arc = Arc::new(kept_gpu_meta_vec);
                let kept_luts_arc = Arc::new(kept_luts_vec);

                let mut run_st = 0usize;
                while run_st < n_kept {
                    let q = kept_gpu_meta_arc[run_st].2;
                    let mut run_ed = run_st + 1;
                    while run_ed < n_kept && kept_gpu_meta_arc[run_ed].2 == q {
                        run_ed += 1;
                    }
                    let run_len = run_ed - run_st;
                    let first_bim_idx = kept_gpu_meta_arc[run_st].1;
                    let block_row_end = if run_ed == n_kept { Some(row_end) } else { None };
                    let rd = &region_denoms[q];

                    if active_gpu_reg.as_ref().map(|x| x.0) != Some(q) {
                        // Flush any in-flight GPU run before replacing active region RHS buffers.
                        if let (Some(prev), Some(ref mut async_st)) =
                            (pending_gpu.take(), gpu_async.as_mut())
                        {
                            let prev_len = prev.run_ed - prev.run_st;
                            let prev_need_proj = prev_len * prev.proj_cols;
                            if gpu_d_f64.len() < prev_len {
                                gpu_d_f64.resize(prev_len, 0.0_f64);
                            }
                            if gpu_proj_f32.len() < prev_need_proj {
                                gpu_proj_f32.resize(prev_need_proj, 0.0_f32);
                            }
                            let t_wait = stage_timing.then(Instant::now);
                            let wait_res = async_st.wait(
                                prev.slot,
                                prev_len,
                                prev.proj_cols,
                                &mut gpu_d_f64[..prev_len],
                                &mut gpu_proj_f32[..prev_need_proj],
                            );
                            if let Some(t0) = t_wait {
                                scan_gpu_wait_secs += t0.elapsed().as_secs_f64();
                            }
                            if wait_res.is_err() {
                                gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                                row_start = prev.first_bim_idx;
                                gpu_failed = true;
                                break;
                            }
                            gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
                            gpu_scan_used = true;
                            consume_gpu_run(
                                prev.q,
                                prev.k_neg,
                                prev.proj_cols,
                                prev.run_st,
                                prev.run_ed,
                                prev.packed_block.as_slice(),
                                prev.kept_gpu_meta.as_slice(),
                                prev.kept_luts.as_slice(),
                                prev.bim_block.as_ref(),
                                &gpu_d_f64[..prev_len],
                                &gpu_proj_f32[..prev_need_proj],
                                &mut precond,
                            )?;
                            if let Some(done_end) = prev.block_row_end {
                                emit_progress(done_end)?;
                            }
                        }

                        let denom_u_t = precond
                            .as_ref()
                            .map(|p| p.eigenvectors_t_f32())
                            .unwrap_or(&[]);
                        let use_rot = !rd.v_mat_f32.is_empty();
                        if use_rot {
                            if u_rot_scratch.len() != n * denom_r {
                                u_rot_scratch.resize(n * denom_r, 0.0_f32);
                            }
                            unsafe {
                                cblas_sgemm_dispatch(
                                    CBLAS_ROW_MAJOR,
                                    CBLAS_TRANS,
                                    CBLAS_NO_TRANS,
                                    n as CblasInt,
                                    denom_r as CblasInt,
                                    denom_r as CblasInt,
                                    1.0_f32,
                                    denom_u_t.as_ptr(),
                                    n as CblasInt,
                                    rd.v_mat_f32.as_ptr(),
                                    denom_r as CblasInt,
                                    0.0_f32,
                                    u_rot_scratch.as_mut_ptr(),
                                    denom_r as CblasInt,
                                );
                            }
                        }
                        let u_q = &u_regions_f64[q];
                        let mut pos_terms: Vec<(usize, f64)> = Vec::with_capacity(denom_r);
                        let mut neg_terms: Vec<(usize, f64)> = Vec::new();
                        for (k, &alpha_k) in rd.tail_minus_eig_w.iter().enumerate() {
                            if alpha_k > 0.0 {
                                pos_terms.push((k, alpha_k.sqrt()));
                            } else if alpha_k < 0.0 {
                                neg_terms.push((k, (-alpha_k).sqrt()));
                            }
                        }
                        let k_pos_pad = pos_terms.len().max(2);
                        let k_neg = neg_terms.len();
                        let proj_cols = 1 + c_eff + k_neg;
                        let mut u_pos_sub = vec![0.0_f32; n * k_pos_pad];
                        let mut proj_sub = vec![0.0_f32; n * proj_cols];
                        if use_rot {
                            for i in 0..n {
                                let u_row = &u_rot_scratch[i * denom_r..(i + 1) * denom_r];
                                let dst_pos =
                                    &mut u_pos_sub[i * k_pos_pad..(i + 1) * k_pos_pad];
                                for (c, &(k, sqrt_a)) in pos_terms.iter().enumerate() {
                                    dst_pos[c] = ((u_row[k] as f64) * sqrt_a) as f32;
                                }
                                let dst_proj =
                                    &mut proj_sub[i * proj_cols..(i + 1) * proj_cols];
                                dst_proj[0] = u_q[i] as f32;
                                for c in 0..c_eff {
                                    dst_proj[1 + c] = q_t_f32[c * n + i];
                                }
                                for (c, &(k, sqrt_neg)) in neg_terms.iter().enumerate() {
                                    dst_proj[1 + c_eff + c] =
                                        ((u_row[k] as f64) * sqrt_neg) as f32;
                                }
                            }
                        } else {
                            for i in 0..n {
                                let dst_pos =
                                    &mut u_pos_sub[i * k_pos_pad..(i + 1) * k_pos_pad];
                                for (c, &(k, sqrt_a)) in pos_terms.iter().enumerate() {
                                    dst_pos[c] =
                                        ((denom_u_t[k * n + i] as f64) * sqrt_a) as f32;
                                }
                                let dst_proj =
                                    &mut proj_sub[i * proj_cols..(i + 1) * proj_cols];
                                dst_proj[0] = u_q[i] as f32;
                                for c in 0..c_eff {
                                    dst_proj[1 + c] = q_t_f32[c * n + i];
                                }
                                for (c, &(k, sqrt_neg)) in neg_terms.iter().enumerate() {
                                    dst_proj[1 + c_eff + c] =
                                        ((denom_u_t[k * n + i] as f64) * sqrt_neg) as f32;
                                }
                            }
                        }
                        match (
                            ctx.prepare_rhs_with_sample_idx_f32(
                                &u_pos_sub,
                                n_fam,
                                k_pos_pad,
                                sample_identity,
                                sample_idx,
                            ),
                            ctx.prepare_rhs_with_sample_idx_f32(
                                &proj_sub,
                                n_fam,
                                proj_cols,
                                sample_identity,
                                sample_idx,
                            ),
                        ) {
                            (Ok(rhs_u_sqrtw), Ok(rhs_proj)) => {
                                active_gpu_reg = Some((q, rhs_u_sqrtw, rhs_proj, k_neg));
                            }
                            _ => {
                                gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                                row_start = first_bim_idx;
                                gpu_failed = true;
                                break;
                            }
                        }
                    }

                    let (_, ref rhs_u_sqrtw, ref rhs_proj, k_neg) =
                        *active_gpu_reg.as_ref().unwrap();
                    let proj_cols = 1 + c_eff + k_neg;
                    if let Some(ref mut async_st) = gpu_async {
                        let cur_slot = next_gpu_slot;
                        let packed_arc = packed_block_arc.as_ref().unwrap();
                        let t_sub = stage_timing.then(Instant::now);
                        let sub_res = async_st.submit(
                            ctx,
                            cur_slot,
                            packed_arc.as_slice(),
                            bytes_per_snp,
                            Some(&kept_row_idx_u32[run_st..run_ed]),
                            &kept_luts_arc[run_st * 4..run_ed * 4],
                            run_len,
                            n_fam,
                            rhs_u_sqrtw,
                            rhs_proj,
                        );
                        if let Some(t0) = t_sub {
                            scan_gpu_submit_secs += t0.elapsed().as_secs_f64();
                        }
                        if sub_res.is_ok() {
                            gpu_async_used = true;
                            next_gpu_slot ^= 1;
                            if let Some(prev) = pending_gpu.take() {
                                let prev_len = prev.run_ed - prev.run_st;
                                let prev_need_proj = prev_len * prev.proj_cols;
                                if gpu_d_f64.len() < prev_len {
                                    gpu_d_f64.resize(prev_len, 0.0_f64);
                                }
                                if gpu_proj_f32.len() < prev_need_proj {
                                    gpu_proj_f32.resize(prev_need_proj, 0.0_f32);
                                }
                                let t_wait = stage_timing.then(Instant::now);
                                let wait_res = async_st.wait(
                                    prev.slot,
                                    prev_len,
                                    prev.proj_cols,
                                    &mut gpu_d_f64[..prev_len],
                                    &mut gpu_proj_f32[..prev_need_proj],
                                );
                                if let Some(t0) = t_wait {
                                    scan_gpu_wait_secs += t0.elapsed().as_secs_f64();
                                }
                                if wait_res.is_err() {
                                    gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                                    row_start = prev.first_bim_idx;
                                    gpu_failed = true;
                                    break;
                                }
                                gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
                                gpu_scan_used = true;
                                consume_gpu_run(
                                    prev.q,
                                    prev.k_neg,
                                    prev.proj_cols,
                                    prev.run_st,
                                    prev.run_ed,
                                    prev.packed_block.as_slice(),
                                    prev.kept_gpu_meta.as_slice(),
                                    prev.kept_luts.as_slice(),
                                    prev.bim_block.as_ref(),
                                    &gpu_d_f64[..prev_len],
                                    &gpu_proj_f32[..prev_need_proj],
                                    &mut precond,
                                )?;
                                if let Some(done_end) = prev.block_row_end {
                                    emit_progress(done_end)?;
                                }
                            }
                            pending_gpu = Some(PendingMflmmGpuRun {
                                slot: cur_slot,
                                q,
                                k_neg,
                                proj_cols,
                                run_st,
                                run_ed,
                                first_bim_idx,
                                block_row_end,
                                packed_block: Arc::clone(packed_arc),
                                kept_gpu_meta: Arc::clone(&kept_gpu_meta_arc),
                                kept_luts: Arc::clone(&kept_luts_arc),
                                bim_block: Arc::clone(&cur_bim_block),
                            });
                        } else {
                            // Flush any prior in-flight run before falling back to CPU.
                            if let Some(prev) = pending_gpu.take() {
                                let prev_len = prev.run_ed - prev.run_st;
                                let prev_need_proj = prev_len * prev.proj_cols;
                                if gpu_d_f64.len() < prev_len {
                                    gpu_d_f64.resize(prev_len, 0.0_f64);
                                }
                                if gpu_proj_f32.len() < prev_need_proj {
                                    gpu_proj_f32.resize(prev_need_proj, 0.0_f32);
                                }
                                let t_wait = stage_timing.then(Instant::now);
                                let wait_res = async_st.wait(
                                    prev.slot,
                                    prev_len,
                                    prev.proj_cols,
                                    &mut gpu_d_f64[..prev_len],
                                    &mut gpu_proj_f32[..prev_need_proj],
                                );
                                if let Some(t0) = t_wait {
                                    scan_gpu_wait_secs += t0.elapsed().as_secs_f64();
                                }
                                if wait_res.is_ok() {
                                    gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
                                    gpu_scan_used = true;
                                    consume_gpu_run(
                                        prev.q,
                                        prev.k_neg,
                                        prev.proj_cols,
                                        prev.run_st,
                                        prev.run_ed,
                                        prev.packed_block.as_slice(),
                                        prev.kept_gpu_meta.as_slice(),
                                        prev.kept_luts.as_slice(),
                                        prev.bim_block.as_ref(),
                                        &gpu_d_f64[..prev_len],
                                        &gpu_proj_f32[..prev_need_proj],
                                        &mut precond,
                                    )?;
                                    if let Some(done_end) = prev.block_row_end {
                                        emit_progress(done_end)?;
                                    }
                                    row_start = first_bim_idx;
                                } else {
                                    gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                                    row_start = prev.first_bim_idx;
                                }
                            } else {
                                row_start = first_bim_idx;
                            }
                            gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                            gpu_failed = true;
                            break;
                        }
                    } else {
                        if gpu_d_f64.len() < run_len {
                            gpu_d_f64.resize(run_len, 0.0_f64);
                        }
                        if gpu_proj_f32.len() < run_len * proj_cols {
                            gpu_proj_f32.resize(run_len * proj_cols, 0.0_f32);
                        }
                        let t_wait = stage_timing.then(Instant::now);
                        let sync_res = ctx.fvlmm_fused_stats_f32(
                            packed_block_ref,
                            bytes_per_snp,
                            Some(&kept_row_idx_u32[run_st..run_ed]),
                            &kept_luts_arc[run_st * 4..run_ed * 4],
                            run_len,
                            n_fam,
                            rhs_u_sqrtw,
                            rhs_proj,
                            &mut gpu_d_f64[..run_len],
                            &mut gpu_proj_f32[..run_len * proj_cols],
                        );
                        if let Some(t0) = t_wait {
                            scan_gpu_wait_secs += t0.elapsed().as_secs_f64();
                        }
                        if sync_res.is_err() {
                            gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                            row_start = first_bim_idx;
                            gpu_failed = true;
                            break;
                        }
                        gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
                        gpu_scan_used = true;
                        consume_gpu_run(
                            q,
                            k_neg,
                            proj_cols,
                            run_st,
                            run_ed,
                            packed_block_ref,
                            kept_gpu_meta_arc.as_slice(),
                            kept_luts_arc.as_slice(),
                            cur_bim_block.as_ref(),
                            &gpu_d_f64[..run_len],
                            &gpu_proj_f32[..run_len * proj_cols],
                            &mut precond,
                        )?;
                    }
                    run_st = run_ed;
                }
                if !gpu_failed {
                    row_start = row_end;
                    if pending_gpu.is_none() {
                        emit_progress(row_start)?;
                    }
                }
            }
            if !gpu_failed {
                if let (Some(prev), Some(ref mut async_st)) =
                    (pending_gpu.take(), gpu_async.as_mut())
                {
                    let prev_len = prev.run_ed - prev.run_st;
                    let prev_need_proj = prev_len * prev.proj_cols;
                    if gpu_d_f64.len() < prev_len {
                        gpu_d_f64.resize(prev_len, 0.0_f64);
                    }
                    if gpu_proj_f32.len() < prev_need_proj {
                        gpu_proj_f32.resize(prev_need_proj, 0.0_f32);
                    }
                    let t_wait = stage_timing.then(Instant::now);
                    let wait_res = async_st.wait(
                        prev.slot,
                        prev_len,
                        prev.proj_cols,
                        &mut gpu_d_f64[..prev_len],
                        &mut gpu_proj_f32[..prev_need_proj],
                    );
                    if let Some(t0) = t_wait {
                        scan_gpu_wait_secs += t0.elapsed().as_secs_f64();
                    }
                    if wait_res.is_err() {
                        gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                        row_start = prev.first_bim_idx;
                        gpu_failed = true;
                    } else {
                        gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
                        gpu_scan_used = true;
                        consume_gpu_run(
                            prev.q,
                            prev.k_neg,
                            prev.proj_cols,
                            prev.run_st,
                            prev.run_ed,
                            prev.packed_block.as_slice(),
                            prev.kept_gpu_meta.as_slice(),
                            prev.kept_luts.as_slice(),
                            prev.bim_block.as_ref(),
                            &gpu_d_f64[..prev_len],
                            &gpu_proj_f32[..prev_need_proj],
                            &mut precond,
                        )?;
                        if let Some(done_end) = prev.block_row_end {
                            emit_progress(done_end)?;
                        }
                    }
                }
            }
            if !gpu_failed && row_start == m_total {
                gpu_bim_reader.ensure_exhausted(m_total)?;
            }
            if gpu_failed && denom_u_t_owned.is_empty() {
                if let Some(ref p) = precond {
                    denom_u_t_owned = p.eigenvectors_t_f32().to_vec();
                }
            }
        }
    }

    // CPU fallback (or LORO mode) streaming scan from `row_start..m_total`.
    if row_start < m_total {
        // Adaptive CPU scan working buffer (decode_buf + g_block, default 512 MiB total;
        // `M=134` rows at N=500k) so BLAS-3 SGEMM gets fat tiles instead of re-reading U^T.
        let scan_budget = mflmm_cpu_tile_budget_bytes().saturating_mul(2);
        let scan_block = (scan_budget / (n * 8).max(1)).clamp(1, 4096);
        let mut cpu_bim_reader = BimChunkReader::open(&self.bed_prefix)?;
        let mut cpu_raw_bim = RawBimChunk::default();
        let mut cpu_bim_block = MflmmBimBlock::new_empty();
        let mut decode_buf = vec![0.0_f32; scan_block * n];
        let mut g_block = vec![0.0_f32; scan_block * n];
        let mut z_block = vec![0.0_f32; scan_block * denom_r.max(1)];
        let mut z_rot_block = vec![0.0_f32; scan_block * denom_r.max(1)];
        let mut kept_meta: Vec<(usize, usize, f64, f64, f64, f64)> = Vec::with_capacity(scan_block);
        let mut kept_local_idx: Vec<usize> = Vec::with_capacity(scan_block);
        while row_start < m_total {
            check_ctrlc()?;
            let row_end = (row_start + scan_block).min(m_total);
            let cur_rows = row_end - row_start;
            cpu_bim_block.load_range_into(
                &mut cpu_bim_reader,
                &mut cpu_raw_bim,
                row_start,
                row_end,
            )?;
            if has_bimranges && !cpu_bim_block.any_matches_bimranges(bimranges) {
                row_start = row_end;
                emit_progress(row_start)?;
                continue;
            }
            let t_dec = stage_timing.then(Instant::now);
            let packed_block = matrix.read_source_range(row_start, row_end)?;
            let bim_ref = &cpu_bim_block;

            // Zero-allocation parallel decode directly into pre-allocated decode_buf.
            let decode_slice = &mut decode_buf[..cur_rows * n];
            let mut decode_chunk = || -> Vec<Option<(usize, usize, usize, f64, f64, f64, f64)>> {
                decode_slice
                    .par_chunks_mut(n)
                    .enumerate()
                    .map(|(local_i, g_buf)| {
                        let bim_idx = row_start + local_i;
                        if has_bimranges && !bim_ref.matches_bimranges(bim_idx, bimranges) {
                            return None;
                        }
                        if snps_only
                            && (!is_simple_snp_allele(bim_ref.ref_allele(bim_idx))
                                || !is_simple_snp_allele(bim_ref.alt_allele(bim_idx)))
                        {
                            return None;
                        }
                        let packed_row =
                            &packed_block[local_i * bytes_per_snp..(local_i + 1) * bytes_per_snp];
                        let (af, miss, _het, _var) = decode_and_qc_snp_row(
                            packed_row,
                            sample_idx,
                            maf_min,
                            miss_max,
                            het_max,
                            g_buf,
                        )?;
                        let q = resolve_loro_region(
                            &region_lookup,
                            bim_ref.chrom(bim_idx),
                            bim_ref.pos(bim_idx),
                            fallback_region_id,
                        );
                        let u_q = &u_regions_f64[q];
                        let mut g_dot_u = 0.0_f64;
                        let mut g_ss = 0.0_f64;
                        for i in 0..n {
                            let gv = g_buf[i] as f64;
                            g_dot_u += gv * u_q[i];
                            g_ss += gv * gv;
                        }
                        let mut proj_ss = 0.0_f64;
                        for k in 0..c_eff {
                            let q_row = &q_t_f64[k * n..(k + 1) * n];
                            let mut qg = 0.0_f64;
                            for i in 0..n {
                                qg += q_row[i] * (g_buf[i] as f64);
                            }
                            proj_ss += qg * qg;
                        }
                        let mut g_perp_ss = (g_ss - proj_ss).max(0.0);
                        if g_perp_ss <= (1e-4 * g_ss).max(1e-2) {
                            let mut g_f64: Vec<f64> = g_buf.iter().map(|&v| v as f64).collect();
                            let (exact_ss, exact_dot) =
                                recheck_collinear_f64(&mut g_f64, &q_t_f64, c_eff, u_q)?;
                            for i in 0..n {
                                g_buf[i] = g_f64[i] as f32;
                            }
                            g_perp_ss = exact_ss;
                            g_dot_u = exact_dot;
                        }
                        Some((local_i, bim_idx, q, af, miss, g_perp_ss, g_dot_u))
                    })
                    .collect()
            };
            let decoded = if let Some(ref tp) = pool {
                tp.install(decode_chunk)
            } else {
                decode_chunk()
            };

            kept_meta.clear();
            kept_local_idx.clear();
            for item in decoded.into_iter().flatten() {
                let (local_i, bim_idx, q, af, miss, g_perp_ss, g_dot_u) = item;
                kept_local_idx.push(local_i);
                kept_meta.push((bim_idx, q, af, miss, g_perp_ss, g_dot_u));
            }
            let n_kept = kept_meta.len();
            if n_kept == 0 {
                if let Some(t0) = t_dec {
                    scan_decode_secs += t0.elapsed().as_secs_f64();
                }
                row_start = row_end;
                emit_progress(row_start)?;
                continue;
            }

            // Zero-copy when all rows pass QC; parallel compaction across threads otherwise.
            let g_src: &[f32] = if n_kept == cur_rows {
                &decode_buf[..n_kept * n]
            } else {
                let compact_slice = &mut g_block[..n_kept * n];
                let mut compact_chunk = || {
                    compact_slice
                        .par_chunks_mut(n)
                        .enumerate()
                        .for_each(|(idx, dst)| {
                            let src_i = kept_local_idx[idx];
                            dst.copy_from_slice(&decode_buf[src_i * n..(src_i + 1) * n]);
                        });
                };
                if let Some(ref tp) = pool {
                    tp.install(compact_chunk);
                } else {
                    compact_chunk();
                }
                &g_block[..n_kept * n]
            };
            if let Some(t0) = t_dec {
                scan_decode_secs += t0.elapsed().as_secs_f64();
            }

            if denom_r > 0 {
                let t_proj = stage_timing.then(Instant::now);
                unsafe {
                    cblas_sgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        n_kept as CblasInt,
                        denom_r as CblasInt,
                        n as CblasInt,
                        1.0_f32,
                        g_src.as_ptr(),
                        n as CblasInt,
                        denom_u_t_owned.as_ptr(),
                        n as CblasInt,
                        0.0_f32,
                        z_block.as_mut_ptr(),
                        denom_r as CblasInt,
                    );
                }
                let mut run_st = 0usize;
                while run_st < n_kept {
                    let q = kept_meta[run_st].1;
                    let mut run_ed = run_st + 1;
                    while run_ed < n_kept && kept_meta[run_ed].1 == q {
                        run_ed += 1;
                    }
                    let run_len = run_ed - run_st;
                    let rd = &region_denoms[q];
                    if !rd.v_mat_f32.is_empty() {
                        unsafe {
                            let z_src = z_block.as_ptr().add(run_st * denom_r);
                            let z_dst = z_rot_block.as_mut_ptr().add(run_st * denom_r);
                            cblas_sgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_NO_TRANS,
                                CBLAS_NO_TRANS,
                                run_len as CblasInt,
                                denom_r as CblasInt,
                                denom_r as CblasInt,
                                1.0_f32,
                                z_src,
                                denom_r as CblasInt,
                                rd.v_mat_f32.as_ptr(),
                                denom_r as CblasInt,
                                0.0_f32,
                                z_dst,
                                denom_r as CblasInt,
                            );
                        }
                    } else {
                        let off_st = run_st * denom_r;
                        let off_ed = run_ed * denom_r;
                        z_rot_block[off_st..off_ed].copy_from_slice(&z_block[off_st..off_ed]);
                    }
                    run_st = run_ed;
                }
                if let Some(t0) = t_proj {
                    scan_cpu_proj_secs += t0.elapsed().as_secs_f64();
                }
            }

            // Batched parallel formatting (1 String per 128 SNPs instead of 1 per SNP).
            let t_assoc = stage_timing.then(Instant::now);
            let n_fmt_chunks = n_kept.div_ceil(FMT_CHUNK);
            let format_chunks =
                || -> Vec<(String, usize, Vec<(usize, f64)>, Vec<(usize, usize, usize, bool)>)> {
                (0..n_fmt_chunks)
                    .into_par_iter()
                    .map(|c_i| {
                        let st = c_i * FMT_CHUNK;
                        let ed = (st + FMT_CHUNK).min(n_kept);
                        let mut buf = String::with_capacity((ed - st) * 96);
                        let mut sub_chi2 = Vec::with_capacity((ed - st) / sub_chi2_stride + 1);
                        let mut cands: Vec<(usize, usize, usize, bool)> = Vec::new();
                        let mut local_tested = 0usize;
                        for idx in st..ed {
                            let (bim_idx, q, af, miss, g_perp_ss, g_dot_u) = kept_meta[idx];
                            let s2_q = sigma2_regions[q];
                            let rd = &region_denoms[q];
                            let d_ny = if denom_r > 0 {
                                let z_row = &z_rot_block[idx * denom_r..(idx + 1) * denom_r];
                                let mut quad = 0.0_f64;
                                for k in 0..denom_r {
                                    let zv = z_row[k] as f64;
                                    quad += rd.tail_minus_eig_w[k] * zv * zv;
                                }
                                (rd.w_tail * g_perp_ss - quad).max(rd.min_denom_scale * g_perp_ss)
                            } else {
                                rd.w_tail * g_perp_ss
                            };
                            let eff_denom = d_ny;
                            let chisq = (g_dot_u * g_dot_u) / (s2_q * eff_denom);
                            if !chisq.is_finite() || chisq < 0.0 {
                                continue;
                            }
                            let beta = (g_dot_u / eff_denom) * y_scale;
                            let se = (s2_q / eff_denom).sqrt() * y_scale;
                            let pwald = chi2_sf_df1(chisq);
                            let chrom = bim_ref.chrom(bim_idx);
                            let pos = bim_ref.pos(bim_idx);
                            let snp_name = resolve_snp_name(bim_ref.snp(bim_idx), chrom, pos);
                            let line_start = buf.len();
                            let _ = write!(
                                buf,
                                "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.8e}\t{:.8e}\t{:.4e}\t{:.4e}\n",
                                chrom,
                                pos,
                                snp_name,
                                bim_ref.ref_allele(bim_idx),
                                bim_ref.alt_allele(bim_idx),
                                af,
                                miss,
                                beta,
                                se,
                                chisq,
                                pwald
                            );
                            let line_end = buf.len();
                            if (bim_idx % sub_chi2_stride) == 0 {
                                sub_chi2.push((bim_idx, chisq));
                            }
                            let use_wald_alt = chisq >= refine_chisq_thresh;
                            if use_wald_alt || chisq >= rd.exact_denom_thresh {
                                cands.push((line_start, line_end, idx, use_wald_alt));
                            }
                            local_tested += 1;
                        }
                        (buf, local_tested, sub_chi2, cands)
                    })
                    .collect()
            };
            let formatted = if let Some(ref tp) = pool {
                tp.install(format_chunks)
            } else {
                format_chunks()
            };
            if let Some(t0) = t_assoc {
                scan_assoc_secs += t0.elapsed().as_secs_f64();
            }
            let t_tsv = stage_timing.then(Instant::now);
            let block_has_cands = formatted.iter().any(|(_, _, _, c)| !c.is_empty());
            if pending_cands.is_empty() && !block_has_cands {
                let total_bytes: usize = formatted.iter().map(|(b, _, _, _)| b.len()).sum();
                let mut direct_buf = Vec::with_capacity(total_bytes);
                for (buf, chunk_tested, sub_chi2, _) in formatted {
                    scan_chi2_sub.extend_from_slice(&sub_chi2);
                    direct_buf.extend_from_slice(buf.as_bytes());
                    n_snps_tested += chunk_tested;
                }
                writer.send(direct_buf)?;
            } else {
                let mut cpu_cand_scratch: Vec<f32> = Vec::new();
                for (buf, chunk_tested, sub_chi2, cands) in formatted {
                    scan_chi2_sub.extend_from_slice(&sub_chi2);
                    let buf_bytes = buf.as_bytes();
                    let mut buf_cursor = 0usize;
                    for (line_start, line_end, idx, use_wald_alt) in cands {
                        if line_start > buf_cursor {
                            pending_text.extend_from_slice(&buf_bytes[buf_cursor..line_start]);
                        }
                        if pending_cands.len() >= refine_cand_batch {
                            flush_pending(
                                &mut pending_text,
                                &mut pending_cands,
                                &mut pending_cand_g_t,
                                &mut precond,
                                &mut refine_stats,
                                &mut refine_line_buf,
                                &mut refined_chi2_map,
                            )?;
                        }
                        let cand_start = pending_text.len();
                        pending_text.extend_from_slice(&buf_bytes[line_start..line_end]);
                        let cand_end = pending_text.len();
                        buf_cursor = line_end;
                        if pending_cand_g_t.capacity() == 0 {
                            pending_cand_g_t.reserve_exact(refine_cand_batch * n);
                            pending_cands.reserve_exact(refine_cand_batch);
                        }
                        if cpu_cand_scratch.len() != n {
                            cpu_cand_scratch.resize(n, 0.0_f32);
                        }
                        let (bim_idx, q, af, miss, _g_perp_ss, g_dot_u) = kept_meta[idx];
                        cpu_cand_scratch.copy_from_slice(&g_src[idx * n..(idx + 1) * n]);
                        project_out_f32(&q_t_f32, c_eff, n, &mut cpu_cand_scratch);
                        let cand_chrom = bim_ref.chrom(bim_idx);
                        let cand_pos = bim_ref.pos(bim_idx);
                        let cand_snp = resolve_snp_name(bim_ref.snp(bim_idx), cand_chrom, cand_pos);
                        pending_cands.push(PendingCand {
                            byte_start: cand_start,
                            byte_end: cand_end,
                            bim_idx,
                            chrom: cand_chrom.to_owned(),
                            pos: cand_pos,
                            snp_name: cand_snp,
                            ref_allele: bim_ref.ref_allele(bim_idx).to_owned(),
                            alt_allele: bim_ref.alt_allele(bim_idx).to_owned(),
                            q,
                            af,
                            miss,
                            g_dot_u,
                            use_wald_alt,
                        });
                        pending_cand_g_t.extend_from_slice(&cpu_cand_scratch);
                        if pending_cands.len() >= refine_cand_batch
                            || pending_text.len() >= FLUSH_TEXT_BYTES
                        {
                            flush_pending(
                                &mut pending_text,
                                &mut pending_cands,
                                &mut pending_cand_g_t,
                                &mut precond,
                                &mut refine_stats,
                                &mut refine_line_buf,
                                &mut refined_chi2_map,
                            )?;
                        }
                    }
                    if buf_cursor < buf_bytes.len() {
                        pending_text.extend_from_slice(&buf_bytes[buf_cursor..]);
                    }
                    n_snps_tested += chunk_tested;
                }
                if pending_cands.len() >= refine_cand_batch
                    || pending_text.len() >= FLUSH_TEXT_BYTES
                {
                    flush_pending(
                        &mut pending_text,
                        &mut pending_cands,
                        &mut pending_cand_g_t,
                        &mut precond,
                        &mut refine_stats,
                        &mut refine_line_buf,
                        &mut refined_chi2_map,
                    )?;
                }
            }
            if let Some(t0) = t_tsv {
                scan_tsv_secs += t0.elapsed().as_secs_f64();
            }
            row_start = row_end;
            emit_progress(row_start)?;
        }
        cpu_bim_reader.ensure_exhausted(m_total)?;
    }

    flush_pending(
        &mut pending_text,
        &mut pending_cands,
        &mut pending_cand_g_t,
        &mut precond,
        &mut refine_stats,
        &mut refine_line_buf,
        &mut refined_chi2_map,
    )?;
    drop(pending_cand_g_t);
    writer.finish()?;
    if let Some(cb) = progress_cb {
        cb(m_total, m_total)?;
    }
    if let Some(tmp_path) = tmp_tsv_guard.path.take() {
        std::fs::rename(&tmp_path, out_tsv).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!(
                "mflmm failed to finalize output {} -> {}: {e}",
                tmp_path.display(),
                out_tsv
            )
        })?;
    }
    let refine_avg_iters = if refine_stats.requested > 0 {
        refine_stats.iter_sum / (refine_stats.requested as f64)
    } else {
        0.0
    };

    if scan_chi2_sub.len() >= 10 {
        let mut vals: Vec<f64> = scan_chi2_sub
            .iter()
            .map(|&(bim_idx, c)| refined_chi2_map.get(&bim_idx).copied().unwrap_or(c))
            .collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = vals[vals.len() / 2];
        let lam_scan = med / CHI2_DF1_MEDIAN;
        if is_global_mode {
            lambda_gc_raw = lam_scan;
        }
        lambda_gc_cal = lam_scan;
    }

    let scan_secs = t_scan.elapsed().as_secs_f64();
    let total_secs = t_total.elapsed().as_secs_f64() + prepare_secs_for_total;

    if stage_timing {
        let gpu_tag = if gpu_scan_used {
            gpu_ctx.as_deref().map(|c| c.backend_tag()).unwrap_or("gpu")
        } else if gpu_panel_used {
            "panel-gpu"
        } else {
            "cpu"
        };
        let panel_gpu_tag = format_gwas_gpu_mode(
            gpu_panel_stream_enabled,
            gpu_panel_resident_rows,
            m1,
        );
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "mflmm stage timing gpu={} panel_gpu={} n={} m_total={} m_tested={} m1={} regions={} h2={:.10} delta={:.10e} nystrom_r={} (build={:.1}ms) pcg_iters=avg:{:.1}/max:{} ({:.2}s) w_tail={:.6} cal_trim={:.6} (lam_raw={:.3}->lam_cal={:.3}) refine={}/{} (fail={}, {:.1}it, {:.2}s) panel={:.2}s vc={:.2}s tail_cal={:.2}s schur_cal={:.2}s scan={:.2}s total={:.2}s",
            gpu_tag,
            panel_gpu_tag,
            n,
            m_total,
            n_snps_tested,
            m1,
            n_regions,
            h2_hat,
            delta,
            nystrom_rank,
            nystrom_build_ms,
            pcg_avg_iters,
            pcg_max_iters,
            pcg_solve_secs,
            w_tail_exact_opt.unwrap_or(0.0),
            cal_trim,
            lambda_gc_raw,
            lambda_gc_cal,
            refine_stats.succeeded,
            refine_stats.requested,
            refine_stats.failed,
            refine_avg_iters,
            refine_stats.secs,
            panel_secs,
            vc_secs,
            tail_cal_secs,
            schur_cal_secs,
            scan_secs,
            total_secs
        ));
        let scan_mode = if gpu_scan_used { "stream" } else { "cpu" };
        emit_gwas_stage_timing(&GwasStageTimingReport {
            engine: "mflmm",
            path: if is_global_mode {
                "bed_global"
            } else {
                "bed_loro"
            },
            gpu_tag,
            gpu_mode: scan_mode,
            panel_mode: Some(panel_gpu_tag.as_str()),
            io_async: false,
            gpu_async: gpu_async_used,
            n,
            m_scanned: m_total,
            m_written: n_snps_tested,
            gpu_ok_chunks,
            gpu_fallback_chunks,
            decode_secs: Some(scan_decode_secs),
            gpu_submit_secs: gpu_async_used.then_some(scan_gpu_submit_secs),
            gpu_wait_secs: gpu_scan_used.then_some(scan_gpu_wait_secs),
            proj_secs: Some(scan_gpu_submit_secs + scan_gpu_wait_secs + scan_cpu_proj_secs),
            assoc_secs: Some(scan_assoc_secs),
            tsv_secs: Some(scan_tsv_secs),
            total_secs,
        });
    }

    let reported_regions = if is_global_mode {
        1
    } else {
        regions.len().saturating_sub(1)
    };
    Ok(MflmmSummary {
        n_samples: n,
        n_snps_total: m_total,
        n_snps_tested,
        n_panel_snps: m1,
        n_regions: reported_regions,
        vc_method: vc_method_used.as_str(),
        h2_hat,
        delta,
        delta_reml,
        delta_clamped,
        sigma_g2,
        sigma_e2,
        nystrom_rank,
        nystrom_build_ms,
        pcg_max_iters,
        pcg_avg_iters,
        pcg_solve_secs,
        cal_trim,
        lambda_gc_raw,
        lambda_gc_cal,
        refine_requested: refine_stats.requested,
        refine_succeeded: refine_stats.succeeded,
        refine_failed: refine_stats.failed,
        refine_avg_iters,
        refine_secs: refine_stats.secs,
        scan_secs,
        total_secs,
    })
        })();
        self.precond = precond;
        self.panel_exact_vc_evd = panel_exact_vc_evd;
        self.denom_u_t_owned = denom_u_t_owned;
        if res.is_ok() {
            self.traits_solved += 1;
        }
        res
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mflmm_bed_to_tsv_with_progress(
    bed_prefix: &str,
    sample_idx: &[usize],
    y: &[f64],
    x_cov: &[f64],
    n_cov: usize,
    out_tsv: &str,
    maf_min: f64,
    miss_max: f64,
    het_max: f64,
    max_panel_snps: usize,
    regions_per_chr: usize,
    region_window_bp: usize,
    pcg_tol: f64,
    pcg_max_iter: usize,
    threads: usize,
    snps_only: bool,
    bimranges: &[NormalizedBimRange],
    progress_cb: Option<&(dyn Fn(usize, usize) -> Result<(), String> + Sync)>,
    progress_every: usize,
    pcg_progress_cb: Option<
        &(dyn Fn(usize, usize, usize, usize, f64) -> Result<(), String> + Sync),
    >,
    fixed_h2: Option<f64>,
) -> Result<MflmmSummary, String> {
    let n = sample_idx.len();
    if n < 4 {
        return Err(format!("mflmm requires at least 4 non-missing samples, got {n}"));
    }
    if y.len() != n {
        return Err(format!("mflmm y length ({}) != sample_idx length ({n})", y.len()));
    }
    if pcg_max_iter == 0 {
        return Err("mflmm requires pcg_max_iter >= 1".to_string());
    }
    if !pcg_tol.is_finite() || pcg_tol <= 0.0 || pcg_tol >= 1.0 {
        return Err(format!("mflmm requires 0 < pcg_tol < 1, got {pcg_tol}"));
    }
    let mut state = MflmmPreparedState::build(
        bed_prefix,
        sample_idx,
        x_cov,
        n_cov,
        maf_min,
        miss_max,
        het_max,
        max_panel_snps,
        regions_per_chr,
        region_window_bp,
        threads,
        None,
        bimranges,
    )?;
    state.solve_trait(
        y,
        out_tsv,
        pcg_tol,
        pcg_max_iter,
        snps_only,
        bimranges,
        progress_cb,
        progress_every,
        pcg_progress_cb,
        fixed_h2,
    )
}

fn mflmm_summary_to_pydict<'py>(py: Python<'py>, summary: &MflmmSummary) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n_samples", summary.n_samples)?;
    d.set_item("n_snps_total", summary.n_snps_total)?;
    d.set_item("n_snps_tested", summary.n_snps_tested)?;
    d.set_item("n_panel_snps", summary.n_panel_snps)?;
    d.set_item("n_regions", summary.n_regions)?;
    d.set_item("vc_method", summary.vc_method)?;
    d.set_item("h2_hat", summary.h2_hat)?;
    d.set_item("delta", summary.delta)?;
    d.set_item("delta_reml", summary.delta_reml)?;
    d.set_item("delta_clamped", summary.delta_clamped)?;
    d.set_item("sigma_g2", summary.sigma_g2)?;
    d.set_item("sigma_e2", summary.sigma_e2)?;
    d.set_item("nystrom_rank", summary.nystrom_rank)?;
    d.set_item("nystrom_build_ms", summary.nystrom_build_ms)?;
    d.set_item("pcg_max_iters", summary.pcg_max_iters)?;
    d.set_item("pcg_avg_iters", summary.pcg_avg_iters)?;
    d.set_item("pcg_solve_secs", summary.pcg_solve_secs)?;
    d.set_item("cal_trim", summary.cal_trim)?;
    d.set_item("lambda_gc_raw", summary.lambda_gc_raw)?;
    d.set_item("lambda_gc_cal", summary.lambda_gc_cal)?;
    d.set_item("refine_requested", summary.refine_requested)?;
    d.set_item("refine_succeeded", summary.refine_succeeded)?;
    d.set_item("refine_failed", summary.refine_failed)?;
    d.set_item("refine_avg_iters", summary.refine_avg_iters)?;
    d.set_item("refine_secs", summary.refine_secs)?;
    d.set_item("scan_secs", summary.scan_secs)?;
    d.set_item("total_secs", summary.total_secs)?;
    Ok(d.unbind())
}

/// Reusable multi-trait MFLMM state holding the genotype panel (CPU + optional resident GPU),
/// covariate basis, LORO regions, and shared Randomized-Nyström spectral basis `(U_r, mu_r)`.
///
/// Traits with identical non-missing sample subsets and covariates reuse the prepared model
/// with zero panel/Nyström rebuild; traits with different missingness patterns can warm-start
/// Nyström from the previous group (`warm_from`) while immediately releasing the old GPU panel.
#[pyclass]
pub struct MflmmSharedModel {
    inner: Option<MflmmPreparedState>,
}

#[pymethods]
impl MflmmSharedModel {
    #[classmethod]
    #[pyo3(signature = (
        bed_prefix,
        sample_indices,
        x_cov,
        maf_min=0.02,
        miss_max=0.05,
        het_max=1.0,
        max_panel_snps=50000,
        regions_per_chr=0,
        threads=0,
        warm_from=None,
        region_window_bp=0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn prepare<'py>(
        _cls: &Bound<'py, PyType>,
        py: Python<'py>,
        bed_prefix: String,
        sample_indices: PyReadonlyArray1<'py, i64>,
        x_cov: PyReadonlyArray2<'py, f64>,
        maf_min: f64,
        miss_max: f64,
        het_max: f64,
        max_panel_snps: usize,
        regions_per_chr: usize,
        threads: usize,
        warm_from: Option<&Bound<'py, MflmmSharedModel>>,
        region_window_bp: usize,
    ) -> PyResult<Self> {
        let idx_slice = sample_indices.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(
                "mflmm sample_indices must be contiguous int64",
            )
        })?;
        let x_shape = x_cov.shape();
        let n_cov = if x_shape.len() == 2 { x_shape[1] } else { 0 };
        let x_arr = x_cov.as_array();
        let x_vec: Vec<f64> = if x_arr.is_standard_layout() {
            if let Some(sl) = x_arr.as_slice() {
                sl.to_vec()
            } else {
                x_arr.iter().copied().collect()
            }
        } else {
            x_arr.iter().copied().collect()
        };
        let sample_idx = parse_index_vec_i64(idx_slice, usize::MAX, "mflmm sample_indices")?;

        // Release previous group's GPU/CPU panels and extract only (sample_idx, U_r^T)
        // before allocating the new group's panel so peak VRAM never doubles.
        let warm_basis = warm_from.and_then(|prev| {
            prev.borrow_mut()
                .inner
                .take()
                .and_then(|s| s.take_warm_basis())
        });

        let state = py
            .detach(move || {
                MflmmPreparedState::build(
                    &bed_prefix,
                    &sample_idx,
                    &x_vec,
                    n_cov,
                    maf_min,
                    miss_max,
                    het_max,
                    max_panel_snps,
                    regions_per_chr,
                    region_window_bp,
                    threads,
                    warm_basis,
                    &[],
                )
            })
            .map_err(map_err_string_to_py)?;

        Ok(Self { inner: Some(state) })
    }

    #[pyo3(signature = (
        y,
        out_tsv,
        pcg_tol=1e-5,
        pcg_max_iter=200,
        progress_callback=None,
        progress_every=0,
        pcg_progress_callback=None,
        snps_only=false,
        bimranges=None,
        fixed_h2=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_trait<'py>(
        &mut self,
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
        out_tsv: String,
        pcg_tol: f64,
        pcg_max_iter: usize,
        progress_callback: Option<Py<PyAny>>,
        progress_every: usize,
        pcg_progress_callback: Option<Py<PyAny>>,
        snps_only: bool,
        bimranges: Option<Vec<(String, i64, i64)>>,
        fixed_h2: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let y_slice = y.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("mflmm y must be contiguous float64")
        })?;
        let y_vec = y_slice.to_vec();
        let bimranges_norm = normalize_bimranges(bimranges)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let mut state = self.inner.take().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("MflmmSharedModel has been closed")
        })?;

        let (state, res) = py.detach(move || {
            let cb_bridge = |done: usize, total: usize| -> Result<(), String> {
                if let Some(ref cb) = progress_callback {
                    Python::attach(|py2| -> PyResult<()> {
                        py2.check_signals()?;
                        cb.call1(py2, (done, total))?;
                        Ok(())
                    })
                    .map_err(|e| e.to_string())?;
                }
                Ok(())
            };
            let cb_opt: Option<&(dyn Fn(usize, usize) -> Result<(), String> + Sync)> =
                if progress_callback.is_some() {
                    Some(&cb_bridge)
                } else {
                    None
                };
            let pcg_cb_bridge =
                |iter: usize, max_iter: usize, conv: usize, total_reg: usize, max_res: f64|
                 -> Result<(), String> {
                    if let Some(ref cb) = pcg_progress_callback {
                        Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            cb.call1(py2, (iter, max_iter, conv, total_reg, max_res))?;
                            Ok(())
                        })
                        .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                };
            let pcg_cb_opt: Option<
                &(dyn Fn(usize, usize, usize, usize, f64) -> Result<(), String> + Sync),
            > = if pcg_progress_callback.is_some() {
                Some(&pcg_cb_bridge)
            } else {
                None
            };
            let r = state.solve_trait(
                &y_vec,
                &out_tsv,
                pcg_tol,
                pcg_max_iter,
                snps_only,
                &bimranges_norm,
                cb_opt,
                progress_every,
                pcg_cb_opt,
                fixed_h2,
            );
            (state, r)
        });
        // Always restore state before propagating errors so one bad trait cannot
        // poison the shared model for remaining traits in the same group.
        self.inner = Some(state);
        let summary = res.map_err(map_err_string_to_py)?;
        mflmm_summary_to_pydict(py, &summary)
    }

    fn close(&mut self) {
        self.inner.take();
    }

    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.as_ref().map(|s| s.n).unwrap_or(0)
    }

    #[getter]
    fn nystrom_rank(&self) -> usize {
        self.inner
            .as_ref()
            .and_then(|s| s.precond.as_ref())
            .map(|p| p.eff_rank())
            .unwrap_or(0)
    }

    #[getter]
    fn warm_started(&self) -> bool {
        self.inner.as_ref().map(|s| s.warm_started).unwrap_or(false)
    }

    #[getter]
    fn nystrom_build_ms(&self) -> f64 {
        self.inner
            .as_ref()
            .map(|s| s.nystrom_build_ms)
            .unwrap_or(0.0)
    }
}

/// Matrix-Free Full-Rank LORO-LMM GWAS (`-mflmm`) over PLINK `.bed/.bim/.fam` or `.pgen/.pvar/.psam`.
#[pyfunction]
#[pyo3(signature = (
    bed_prefix,
    sample_indices,
    y,
    x_cov,
    out_tsv,
    maf_min=0.02,
    miss_max=0.05,
    het_max=1.0,
    max_panel_snps=50000,
    regions_per_chr=0,
    pcg_tol=1e-5,
    pcg_max_iter=200,
    threads=0,
    progress_callback=None,
    progress_every=0,
    pcg_progress_callback=None,
    region_window_bp=0,
    snps_only=false,
    bimranges=None,
    fixed_h2=None
))]
#[allow(clippy::too_many_arguments)]
pub fn mflmm_assoc_bed_to_tsv<'py>(
    py: Python<'py>,
    bed_prefix: String,
    sample_indices: PyReadonlyArray1<'py, i64>,
    y: PyReadonlyArray1<'py, f64>,
    x_cov: PyReadonlyArray2<'py, f64>,
    out_tsv: String,
    maf_min: f64,
    miss_max: f64,
    het_max: f64,
    max_panel_snps: usize,
    regions_per_chr: usize,
    pcg_tol: f64,
    pcg_max_iter: usize,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    pcg_progress_callback: Option<Py<PyAny>>,
    region_window_bp: usize,
    snps_only: bool,
    bimranges: Option<Vec<(String, i64, i64)>>,
    fixed_h2: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let idx_slice = sample_indices.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("mflmm sample_indices must be contiguous int64")
    })?;
    let y_slice = y.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("mflmm y must be contiguous float64")
    })?;
    let x_shape = x_cov.shape();
    let n_cov = if x_shape.len() == 2 { x_shape[1] } else { 0 };
    let x_arr = x_cov.as_array();
    let x_vec: Vec<f64> = if x_arr.is_standard_layout() {
        if let Some(sl) = x_arr.as_slice() {
            sl.to_vec()
        } else {
            x_arr.iter().copied().collect()
        }
    } else {
        x_arr.iter().copied().collect()
    };
    let y_vec = y_slice.to_vec();
    let sample_idx = parse_index_vec_i64(idx_slice, usize::MAX, "mflmm sample_indices")?;
    let bimranges_norm = normalize_bimranges(bimranges)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let summary = py
        .detach(|| {
            let cb_bridge = |done: usize, total: usize| -> Result<(), String> {
                if let Some(ref cb) = progress_callback {
                    Python::attach(|py2| -> PyResult<()> {
                        py2.check_signals()?;
                        cb.call1(py2, (done, total))?;
                        Ok(())
                    })
                    .map_err(|e| e.to_string())?;
                }
                Ok(())
            };
            let cb_opt: Option<&(dyn Fn(usize, usize) -> Result<(), String> + Sync)> =
                if progress_callback.is_some() {
                    Some(&cb_bridge)
                } else {
                    None
                };
            let pcg_cb_bridge =
                |iter: usize, max_iter: usize, conv: usize, total_reg: usize, max_res: f64|
                 -> Result<(), String> {
                    if let Some(ref cb) = pcg_progress_callback {
                        Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            cb.call1(py2, (iter, max_iter, conv, total_reg, max_res))?;
                            Ok(())
                        })
                        .map_err(|e| e.to_string())?;
                    }
                    Ok(())
                };
            let pcg_cb_opt: Option<
                &(dyn Fn(usize, usize, usize, usize, f64) -> Result<(), String> + Sync),
            > = if pcg_progress_callback.is_some() {
                Some(&pcg_cb_bridge)
            } else {
                None
            };
            run_mflmm_bed_to_tsv_with_progress(
                &bed_prefix,
                &sample_idx,
                &y_vec,
                &x_vec,
                n_cov,
                &out_tsv,
                maf_min,
                miss_max,
                het_max,
                max_panel_snps,
                regions_per_chr,
                region_window_bp,
                pcg_tol,
                pcg_max_iter,
                threads,
                snps_only,
                &bimranges_norm,
                cb_opt,
                progress_every,
                pcg_cb_opt,
                fixed_h2,
            )
        })
        .map_err(map_err_string_to_py)?;

    mflmm_summary_to_pydict(py, &summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, File};
    use std::io::Write as IoWrite;
    use std::sync::Mutex;

    static TEST_ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn mflmm_recovers_causal_peak_with_controlled_lambda_gc() {
        pyo3::Python::initialize();
        let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Generate a synthetic structured PLINK BED dataset (N=200, M=600 across 4 chromosomes)
        // with strong population structure + 1 true causal SNP on chr2.
        let n = 200usize;
        let m = 600usize;
        let bytes_per_snp = n.div_ceil(4);
        let causal_snp = 225usize; // middle of chr2

        let tmp_dir = std::env::temp_dir().join(format!(
            "janusx_mflmm_test_{}_{}",
            std::process::id(),
            0x5A17_u32
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let prefix = tmp_dir.join("sim");
        let prefix_str = prefix.to_str().unwrap().to_string();

        // Write .fam
        {
            let mut fam = File::create(format!("{prefix_str}.fam")).unwrap();
            for i in 0..n {
                writeln!(fam, "F{i} I{i} 0 0 0 -9").unwrap();
            }
        }
        // Write .bim
        {
            let mut bim = File::create(format!("{prefix_str}.bim")).unwrap();
            for j in 0..m {
                let chr = (j / 150) + 1;
                let pos = ((j % 150) + 1) * 1000;
                writeln!(bim, "{chr}\tsnp_{j}\t0\t{pos}\tA\tG").unwrap();
            }
        }
        // Write .bed and simulate phenotype y = pop_effect + causal_effect + noise
        let mut state = 0x1234_5678_abcd_ef01_u64;
        let mut next_u01 = || -> f64 { ((splitmix64(&mut state) >> 11) as f64) / ((1u64 << 53) as f64) };
        let mut causal_g = vec![0.0_f64; n];
        {
            let mut bed = File::create(format!("{prefix_str}.bed")).unwrap();
            bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
            for j in 0..m {
                let mut pop_p = [0.5_f64; 4];
                for p in pop_p.iter_mut() {
                    *p = 0.15 + 0.70 * next_u01();
                }
                let mut row_bytes = vec![0u8; bytes_per_snp];
                for i in 0..n {
                    let pop = (i * 4) / n;
                    let p = if j == causal_snp { 0.45 } else { pop_p[pop] };
                    let g = usize::from(next_u01() < p) + usize::from(next_u01() < p);
                    if j == causal_snp {
                        causal_g[i] = g as f64;
                    }
                    let code: u8 = match g {
                        0 => 0b00,
                        1 => 0b10,
                        _ => 0b11,
                    };
                    row_bytes[i / 4] |= code << ((i % 4) * 2);
                }
                bed.write_all(&row_bytes).unwrap();
            }
        }

        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let pop = ((i * 4) / n) as f64;
            let noise = (next_u01() - 0.5) * 1.6;
            y[i] = (pop - 1.5) * 1.5 + 1.4 * causal_g[i] + noise;
        }
        let sample_idx: Vec<usize> = (0..n).collect();
        let x_cov = vec![1.0_f64; n];
        let out_tsv = tmp_dir.join("sim.mflmm.tsv");
        let out_tsv_str = out_tsv.to_str().unwrap().to_string();

        let summary = run_mflmm_bed_to_tsv(
            &prefix_str,
            &sample_idx,
            &y,
            &x_cov,
            1,
            &out_tsv_str,
            0.02,
            0.05,
            1.0,
            600,
            2,
            1e-5,
            200,
            2,
        )
        .expect("run_mflmm_bed_to_tsv should succeed");

        assert!(summary.n_snps_tested >= 500);
        assert!(summary.n_regions >= 4);
        assert!(summary.h2_hat > 0.2);
        assert!(summary.lambda_gc_cal > 0.6 && summary.lambda_gc_cal < 1.5);

        // Verify the causal SNP is the top hit and beta^2/se^2 == chisq.
        let content = fs::read_to_string(&out_tsv_str).unwrap();
        let mut best_snp = String::new();
        let mut best_p = 1.0_f64;
        for line in content.lines().skip(1) {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 11);
            let beta: f64 = cols[7].parse().unwrap();
            let se: f64 = cols[8].parse().unwrap();
            let chisq: f64 = cols[9].parse().unwrap();
            let pval: f64 = cols[10].parse().unwrap();
            let ratio = (beta / se).powi(2);
            assert!(
                (ratio - chisq).abs() <= 1e-2 * chisq.max(1.0),
                "beta^2/se^2 ({ratio}) != chisq ({chisq})"
            );
            if pval < best_p {
                best_p = pval;
                best_snp = cols[2].to_string();
            }
        }
        assert_eq!(
            best_snp,
            format!("snp_{causal_snp}"),
            "expected causal SNP to be top hit, got {best_snp} (p={best_p:.3e})"
        );
        assert!(best_p < 1e-6, "causal SNP p-value too weak: {best_p:.3e}");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mflmm_global_mode_subset_recovers_causal_peak_and_matches_gpu_cpu() {
        pyo3::Python::initialize();
        let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let n_fam = 200usize;
        let m = 600usize;
        let bytes_per_snp = n_fam.div_ceil(4);
        let causal_snp = 225usize;

        let tmp_dir = std::env::temp_dir().join(format!(
            "janusx_mflmm_global_test_{}_{}",
            std::process::id(),
            0x9B23_u32
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let prefix = tmp_dir.join("sim");
        let prefix_str = prefix.to_str().unwrap().to_string();

        {
            let mut fam = File::create(format!("{prefix_str}.fam")).unwrap();
            for i in 0..n_fam {
                writeln!(fam, "F{i} I{i} 0 0 0 -9").unwrap();
            }
        }
        {
            let mut bim = File::create(format!("{prefix_str}.bim")).unwrap();
            for j in 0..m {
                let chr = (j / 150) + 1;
                let pos = ((j % 150) + 1) * 1000;
                writeln!(bim, "{chr}\tsnp_{j}\t0\t{pos}\tA\tG").unwrap();
            }
        }
        let mut state = 0x5678_1234_ef01_abcd_u64;
        let mut next_u01 =
            || -> f64 { ((splitmix64(&mut state) >> 11) as f64) / ((1u64 << 53) as f64) };
        let mut causal_g = vec![0.0_f64; n_fam];
        {
            let mut bed = File::create(format!("{prefix_str}.bed")).unwrap();
            bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
            for j in 0..m {
                let mut pop_p = [0.5_f64; 4];
                for p in pop_p.iter_mut() {
                    *p = 0.15 + 0.70 * next_u01();
                }
                let mut row_bytes = vec![0u8; bytes_per_snp];
                for i in 0..n_fam {
                    let pop = (i * 4) / n_fam;
                    let p = if j == causal_snp { 0.45 } else { pop_p[pop] };
                    let g = usize::from(next_u01() < p) + usize::from(next_u01() < p);
                    if j == causal_snp {
                        causal_g[i] = g as f64;
                    }
                    let code: u8 = match g {
                        0 => 0b00,
                        1 => 0b10,
                        _ => 0b11,
                    };
                    row_bytes[i / 4] |= code << ((i % 4) * 2);
                }
                bed.write_all(&row_bytes).unwrap();
            }
        }

        // Non-identity sample subset (180 of 200 samples) to exercise subset scatter/gather & Bit2SubsetCountPlan.
        let sample_idx: Vec<usize> = (0..n_fam).filter(|i| i % 10 != 3).collect();
        let n = sample_idx.len();
        let mut y = vec![0.0_f64; n];
        for (idx, &sid) in sample_idx.iter().enumerate() {
            let pop = ((sid * 4) / n_fam) as f64;
            let noise = (next_u01() - 0.5) * 1.4;
            y[idx] = (pop - 1.5) * 1.4 + 1.5 * causal_g[sid] + noise;
        }
        let x_cov = vec![1.0_f64; n];
        let out_cpu = tmp_dir.join("sim_cpu.mflmm.tsv");
        let out_gpu = tmp_dir.join("sim_gpu.mflmm.tsv");

        use crate::bed2bit_gpu::{test_gpu_mode, Bed2BitGpuMode};
        let cpu_mode = test_gpu_mode(Bed2BitGpuMode::Off);
        let sum_cpu = run_mflmm_bed_to_tsv(
            &prefix_str,
            &sample_idx,
            &y,
            &x_cov,
            1,
            out_cpu.to_str().unwrap(),
            0.02,
            0.05,
            1.0,
            600,
            0,
            1e-5,
            200,
            2,
        )
        .expect("CPU global mflmm should succeed");

        drop(cpu_mode);
        let gpu_mode = test_gpu_mode(Bed2BitGpuMode::Force);
        let gpu_res = run_mflmm_bed_to_tsv(
            &prefix_str,
            &sample_idx,
            &y,
            &x_cov,
            1,
            out_gpu.to_str().unwrap(),
            0.02,
            0.05,
            1.0,
            600,
            0,
            1e-5,
            200,
            2,
        );
        drop(gpu_mode);

        assert_eq!(sum_cpu.n_regions, 1);
        assert!(sum_cpu.n_snps_tested >= 500);

        let parse_tsv = |path: &std::path::Path| -> (String, f64, Vec<(String, f64)>) {
            let content = fs::read_to_string(path).unwrap();
            let mut best_snp = String::new();
            let mut best_p = 1.0_f64;
            let mut rows = Vec::new();
            for line in content.lines().skip(1) {
                let cols: Vec<&str> = line.split('\t').collect();
                let snp = cols[2].to_string();
                let chisq: f64 = cols[9].parse().unwrap();
                let pval: f64 = cols[10].parse().unwrap();
                if pval < best_p {
                    best_p = pval;
                    best_snp = snp.clone();
                }
                rows.push((snp, chisq));
            }
            (best_snp, best_p, rows)
        };

        let (best_cpu, best_p_cpu, rows_cpu) = parse_tsv(&out_cpu);
        assert_eq!(best_cpu, format!("snp_{causal_snp}"));
        assert!(best_p_cpu < 1e-6);

        if let Ok(sum_gpu) = gpu_res {
            assert_eq!(sum_gpu.n_snps_tested, sum_cpu.n_snps_tested);
            let (best_gpu, best_p_gpu, rows_gpu) = parse_tsv(&out_gpu);
            assert_eq!(best_gpu, format!("snp_{causal_snp}"));
            assert!(best_p_gpu < 1e-6);
            assert_eq!(rows_gpu.len(), rows_cpu.len());
            let mut max_rel = 0.0_f64;
            for ((s_c, c_c), (s_g, c_g)) in rows_cpu.iter().zip(rows_gpu.iter()) {
                assert_eq!(s_c, s_g);
                let rel = (c_c - c_g).abs() / c_c.abs().max(1.0);
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            assert!(
                max_rel < 5e-2,
                "GPU vs CPU chisq drift too large: max_rel={max_rel:.3e}"
            );
        }

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mflmm_cov_basis_is_scale_invariant() {
        let n = 32usize;
        let mut x_raw = Vec::with_capacity(n * 2);
        let mut x_tiny = Vec::with_capacity(n * 2);
        for i in 0..n {
            let cov = (i as f64) - 15.5;
            x_raw.push(1.0);
            x_raw.push(cov);
            x_tiny.push(1.0);
            x_tiny.push(cov * 1e-13);
        }
        let (_q64_a, _q32_a, c_a) = build_orthonormal_cov_basis(&x_raw, n, 2);
        let (_q64_b, _q32_b, c_b) = build_orthonormal_cov_basis(&x_tiny, n, 2);
        assert_eq!(c_a, 2);
        assert_eq!(c_b, 2, "scaling covariate by 1e-13 must not drop effective rank");
    }

    #[test]
    fn mflmm_loro_unmapped_chr_uses_full_background_fallback() {
        let mut panel_sites: Vec<(String, i32)> = Vec::new();
        for i in 0..10 {
            panel_sites.push(("1".to_string(), (i + 1) * 1000));
        }
        for i in 0..10 {
            panel_sites.push(("2".to_string(), (i + 1) * 1000));
        }
        let (regions, lookup, fallback_id) = build_loro_regions(&panel_sites, 2, 0).unwrap();
        assert_eq!(regions[fallback_id].panel_start, 0);
        assert_eq!(regions[fallback_id].panel_end, 0);

        let r_chr1 = resolve_loro_region(&lookup, "1", 2000, fallback_id);
        let r_chr2 = resolve_loro_region(&lookup, "2", 2000, fallback_id);
        let r_chr3 = resolve_loro_region(&lookup, "3", 2000, fallback_id);
        assert_eq!(regions[r_chr1].chrom, "1");
        assert_eq!(regions[r_chr2].chrom, "2");
        assert_eq!(
            r_chr3, fallback_id,
            "chromosome absent from panel must map to full-background fallback region"
        );
        assert_ne!(r_chr3, r_chr1);
    }

    #[test]
    fn mflmm_pcg_rejects_zero_iter_and_nonconvergence() {
        pyo3::Python::initialize();
        let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp_dir = std::env::temp_dir().join(format!(
            "janusx_mflmm_pcg_err_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let prefix = tmp_dir.join("pcg_err");
        let n = 36usize;
        let m = 48usize;
        let bytes_per_snp = (n + 3) / 4;

        let mut fam = File::create(format!("{}.fam", prefix.display())).unwrap();
        for i in 0..n {
            writeln!(fam, "F{i} I{i} 0 0 1 -9").unwrap();
        }
        let mut bim = File::create(format!("{}.bim", prefix.display())).unwrap();
        let mut bed = File::create(format!("{}.bed", prefix.display())).unwrap();
        bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
        let mut rng = 0x51A7_BEEF_1234_5678_u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut g_mat = vec![0.0_f64; m * n];
        for j in 0..m {
            let chr = if j < m / 2 { 1 } else { 2 };
            writeln!(bim, "{chr}\tsnp_{j}\t0\t{}\tA\tG", (j + 1) * 1000).unwrap();
            let mut row = vec![0u8; bytes_per_snp];
            for i in 0..n {
                let code = match (next_u64() % 4) as u8 {
                    0 => 0b00,
                    1 | 2 => 0b10,
                    _ => 0b11,
                };
                row[i / 4] |= code << (2 * (i % 4));
                g_mat[j * n + i] = match code {
                    0b00 => 0.0,
                    0b10 => 1.0,
                    _ => 2.0,
                };
            }
            bed.write_all(&row).unwrap();
        }
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let u = ((next_u64() % 10_000) as f64) / 10_000.0 - 0.5;
            y[i] = 0.8 * g_mat[5 * n + i] + 0.5 * g_mat[20 * n + i] + u;
        }
        let sample_idx: Vec<usize> = (0..n).collect();
        let x_cov = vec![1.0_f64; n];
        let out_tsv = tmp_dir.join("out.tsv");

        // 1) pcg_max_iter == 0 must fail immediately.
        let err_zero = run_mflmm_bed_to_tsv(
            prefix.to_str().unwrap(),
            &sample_idx,
            &y,
            &x_cov,
            1,
            out_tsv.to_str().unwrap(),
            0.01,
            0.1,
            1.0,
            64,
            0,
            1e-4,
            0,
            1,
        );
        assert!(err_zero.is_err(), "pcg_max_iter=0 must return Err");

        // 2) Unconverged phenotype PCG (1 iter with ultra-tight tol and no Nyström) must fail.
        let err_nonconv = run_mflmm_bed_to_tsv(
            prefix.to_str().unwrap(),
            &sample_idx,
            &y,
            &x_cov,
            1,
            out_tsv.to_str().unwrap(),
            0.01,
            0.1,
            1.0,
            64,
            0,
            1e-12,
            1,
            1,
        );
        assert!(err_nonconv.is_err(), "unconverged PCG must return Err");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mflmm_small_panel_matches_dense_gls_and_loro_exclusion() {
        pyo3::Python::initialize();
        // Pure-Rust Cholesky / Gauss-Jordan solver for small N x N SPD matrix V = K + delta I.
        fn solve_dense_linear(a_in: &[f64], b_in: &[f64], n: usize) -> Vec<f64> {
            let mut a = a_in.to_vec();
            let mut b = b_in.to_vec();
            for col in 0..n {
                let mut piv = col;
                let mut best = a[col * n + col].abs();
                for r in (col + 1)..n {
                    let v = a[r * n + col].abs();
                    if v > best {
                        best = v;
                        piv = r;
                    }
                }
                if piv != col {
                    for c in col..n {
                        a.swap(col * n + c, piv * n + c);
                    }
                    b.swap(col, piv);
                }
                let diag = a[col * n + col];
                for r in (col + 1)..n {
                    let f = a[r * n + col] / diag;
                    if f != 0.0 {
                        for c in col..n {
                            a[r * n + c] -= f * a[col * n + c];
                        }
                        b[r] -= f * b[col];
                    }
                }
            }
            let mut x = vec![0.0_f64; n];
            for r in (0..n).rev() {
                let mut s = b[r];
                for c in (r + 1)..n {
                    s -= a[r * n + c] * x[c];
                }
                x[r] = s / a[r * n + r];
            }
            x
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "janusx_mflmm_dense_gls_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let prefix = tmp_dir.join("dense_gls");
        let n = 48usize;
        let m = 80usize;
        let bytes_per_snp = (n + 3) / 4;

        let mut fam = File::create(format!("{}.fam", prefix.display())).unwrap();
        for i in 0..n {
            writeln!(fam, "F{i} I{i} 0 0 1 -9").unwrap();
        }
        let mut bim = File::create(format!("{}.bim", prefix.display())).unwrap();
        let mut bed = File::create(format!("{}.bed", prefix.display())).unwrap();
        bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();

        let mut rng = 0xCAFE_BABE_9876_5432_u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut raw_g = vec![0.0_f64; m * n];
        let mut chr_of_snp = vec![1usize; m];
        for j in 0..m {
            let chr = if j < m / 2 { 1 } else { 2 };
            chr_of_snp[j] = chr;
            writeln!(bim, "{chr}\tsnp_{j}\t0\t{}\tA\tG", (j + 1) * 1000).unwrap();
            let mut row = vec![0u8; bytes_per_snp];
            let p_alt = 0.2 + 0.5 * ((next_u64() % 1000) as f64 / 1000.0);
            for i in 0..n {
                let u1 = (next_u64() % 10_000) as f64 / 10_000.0;
                let u2 = (next_u64() % 10_000) as f64 / 10_000.0;
                let g_cnt = (if u1 < p_alt { 1 } else { 0 }) + (if u2 < p_alt { 1 } else { 0 });
                let code = match g_cnt {
                    2 => 0b11,
                    1 => 0b10,
                    _ => 0b00,
                };
                row[i / 4] |= code << (2 * (i % 4));
                raw_g[j * n + i] = g_cnt as f64;
            }
            bed.write_all(&row).unwrap();
        }

        // Phenotype with polygenic background + causal SNP on chr1 (snp_10) + covariate.
        let mut x_cov = Vec::with_capacity(n * 2);
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let c1 = ((i as f64) - 23.5) / 10.0;
            x_cov.push(1.0);
            x_cov.push(c1);
            let mut poly = 0.0_f64;
            for j in (0..m).step_by(4) {
                poly += 0.12 * raw_g[j * n + i];
            }
            let eps = ((next_u64() % 10_000) as f64 / 10_000.0) - 0.5;
            y[i] = 1.0 + 0.4 * c1 + poly + 1.5 * raw_g[10 * n + i] + eps;
        }
        let sample_idx: Vec<usize> = (0..n).collect();

        // Build exact cGRM-scaled centered panel rows identical to MFLMM Step 1.
        let mut centered_g = vec![0.0_f64; m * n];
        let mut sum_var = 0.0_f64;
        for j in 0..m {
            let mean = raw_g[j * n..(j + 1) * n].iter().sum::<f64>() / (n as f64);
            let mut var = 0.0_f64;
            for i in 0..n {
                let d = raw_g[j * n + i] - mean;
                centered_g[j * n + i] = d;
                var += d * d;
            }
            sum_var += var / (n as f64);
        }
        let inv_scale = 1.0 / (sum_var / (m as f64)).sqrt();
        let (q_t_f64, _q_t_f32, c_eff) = build_orthonormal_cov_basis(&x_cov, n, 2);
        let mut panel_g = vec![0.0_f64; m * n];
        for j in 0..m {
            let mut row: Vec<f64> = centered_g[j * n..(j + 1) * n]
                .iter()
                .map(|&v| v * inv_scale)
                .collect();
            project_out_f64(&q_t_f64, c_eff, n, &mut row);
            panel_g[j * n..(j + 1) * n].copy_from_slice(&row);
        }
        let mut y_perp = y.clone();
        project_out_f64(&q_t_f64, c_eff, n, &mut y_perp);
        let df = (n - c_eff) as f64;

        // Helper to compute exact dense GLS (beta, se, chisq, pwald) for a given delta and excluded chr.
        let dense_gls_for_chr = |delta: f64, excl_chr: Option<usize>| -> Vec<(f64, f64, f64, f64)> {
            let kept_panel: Vec<usize> = (0..m)
                .filter(|&j| excl_chr.map_or(true, |ec| chr_of_snp[j] != ec))
                .collect();
            let m_used = kept_panel.len() as f64;
            let mut v_mat = vec![0.0_f64; n * n];
            for i in 0..n {
                v_mat[i * n + i] = delta;
            }
            for &j in kept_panel.iter() {
                let row = &panel_g[j * n..(j + 1) * n];
                for a in 0..n {
                    for b in 0..n {
                        v_mat[a * n + b] += (row[a] * row[b]) / m_used;
                    }
                }
            }
            // Solve V u = y_perp (note P_perp K P_perp + delta I preserves P_perp subspace).
            let mut u = solve_dense_linear(&v_mat, &y_perp, n);
            project_out_f64(&q_t_f64, c_eff, n, &mut u);
            let y_dot_u: f64 = y_perp.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
            let mut out = Vec::with_capacity(m);
            for j in 0..m {
                let mut g_perp = centered_g[j * n..(j + 1) * n].to_vec();
                project_out_f64(&q_t_f64, c_eff, n, &mut g_perp);
                let mut vg = solve_dense_linear(&v_mat, &g_perp, n);
                project_out_f64(&q_t_f64, c_eff, n, &mut vg);
                let g_dot_u: f64 = g_perp.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
                let d_exact: f64 = g_perp.iter().zip(vg.iter()).map(|(&a, &b)| a * b).sum();
                let beta = g_dot_u / d_exact;
                let rss_alt = (y_dot_u - g_dot_u * beta).max(1e-12);
                let s2_alt = rss_alt / (df - 1.0);
                let se = (s2_alt / d_exact).sqrt();
                let chisq = (g_dot_u * g_dot_u) / (s2_alt * d_exact);
                let pwald = chi2_sf_df1(chisq);
                out.push((beta, se, chisq, pwald));
            }
            out
        };

        let parse_full_tsv = |path: &std::path::Path| -> Vec<(String, f64, f64, f64, f64)> {
            let content = fs::read_to_string(path).unwrap();
            let mut rows = Vec::new();
            for line in content.lines().skip(1) {
                let cols: Vec<&str> = line.split('\t').collect();
                rows.push((
                    cols[2].to_string(),
                    cols[7].parse::<f64>().unwrap(),
                    cols[8].parse::<f64>().unwrap(),
                    cols[9].parse::<f64>().unwrap(),
                    cols[10].parse::<f64>().unwrap(),
                ));
            }
            rows
        };

        // Enable exact PCG denominator refinement on all SNPs for exact dense-GLS parity check.
        let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_ref = std::env::var("JANUSX_MFLMM_REFINE_THRESH").ok();
        let prev_gpu = std::env::var("JANUSX_DISABLE_GPU").ok();
        std::env::set_var("JANUSX_MFLMM_REFINE_THRESH", "1e-9");
        std::env::set_var("JANUSX_DISABLE_GPU", "1");

        let out_global = tmp_dir.join("global.tsv");
        let sum_global = run_mflmm_bed_to_tsv(
            prefix.to_str().unwrap(),
            &sample_idx,
            &y,
            &x_cov,
            2,
            out_global.to_str().unwrap(),
            0.01,
            0.1,
            1.0,
            100,
            0,
            1e-5,
            200,
            1,
        )
        .expect("global MFLMM failed");

        let out_loco = tmp_dir.join("loco.tsv");
        let sum_loco = run_mflmm_bed_to_tsv(
            prefix.to_str().unwrap(),
            &sample_idx,
            &y,
            &x_cov,
            2,
            out_loco.to_str().unwrap(),
            0.01,
            0.1,
            1.0,
            100,
            1,
            1e-5,
            200,
            1,
        )
        .expect("LOCO MFLMM failed");

        // Restore env vars immediately.
        match prev_ref {
            Some(v) => std::env::set_var("JANUSX_MFLMM_REFINE_THRESH", v),
            None => std::env::remove_var("JANUSX_MFLMM_REFINE_THRESH"),
        }
        match prev_gpu {
            Some(v) => std::env::set_var("JANUSX_DISABLE_GPU", v),
            None => std::env::remove_var("JANUSX_DISABLE_GPU"),
        }

        assert_eq!(sum_global.n_panel_snps, m);
        assert_eq!(sum_global.n_regions, 1);
        assert_eq!(sum_loco.n_regions, 2);

        // 1) Verify Global mode matches exact dense GLS on all SNPs.
        let ref_global = dense_gls_for_chr(sum_global.delta, None);
        let rows_global = parse_full_tsv(&out_global);
        assert_eq!(rows_global.len(), m);
        for j in 0..m {
            let (_snp, beta, se, chisq, pwald) = &rows_global[j];
            let (rb, rse, rc, rp) = ref_global[j];
            assert!(
                (beta - rb).abs() < 2e-2 * rb.abs().max(1.0),
                "global beta mismatch at snp_{j}: got={beta}, ref={rb}"
            );
            assert!(
                (se - rse).abs() < 2e-2 * rse.abs().max(1.0),
                "global se mismatch at snp_{j}: got={se}, ref={rse}"
            );
            assert!(
                (chisq - rc).abs() < 3e-2 * rc.abs().max(1.0),
                "global chisq mismatch at snp_{j}: got={chisq}, ref={rc}"
            );
            assert!(
                (pwald - rp).abs() < 2e-2,
                "global pwald mismatch at snp_{j}: got={pwald}, ref={rp}"
            );
        }

        // 2) Verify LOCO mode matches exact dense LOCO-GLS (excluding each SNP's own chromosome).
        let ref_loco_chr1 = dense_gls_for_chr(sum_loco.delta, Some(1));
        let ref_loco_chr2 = dense_gls_for_chr(sum_loco.delta, Some(2));
        let rows_loco = parse_full_tsv(&out_loco);
        assert_eq!(rows_loco.len(), m);
        for j in 0..m {
            let (_snp, beta, se, chisq, pwald) = &rows_loco[j];
            let (rb, rse, rc, rp) = if chr_of_snp[j] == 1 {
                ref_loco_chr1[j]
            } else {
                ref_loco_chr2[j]
            };
            assert!(
                (beta - rb).abs() < 2e-2 * rb.abs().max(1.0),
                "LOCO beta mismatch at snp_{j} (chr{}): got={beta}, ref={rb}",
                chr_of_snp[j]
            );
            assert!(
                (se - rse).abs() < 2e-2 * rse.abs().max(1.0),
                "LOCO se mismatch at snp_{j}: got={se}, ref={rse}"
            );
            assert!(
                (chisq - rc).abs() < 3e-2 * rc.abs().max(1.0),
                "LOCO chisq mismatch at snp_{j}: got={chisq}, ref={rc}"
            );
            assert!(
                (pwald - rp).abs() < 2e-2,
                "LOCO pwald mismatch at snp_{j}: got={pwald}, ref={rp}"
            );
        }

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mflmm_cov_basis_is_translation_invariant() {
        let n = 32usize;
        let mut x_shifted = Vec::with_capacity(n * 2);
        let mut x_const_dup = Vec::with_capacity(n * 2);
        for i in 0..n {
            let bit = if (i & 1) == 0 { 0.0 } else { 1.0 };
            x_shifted.push(1.0);
            x_shifted.push(bit + 1e12);
            x_const_dup.push(1.0);
            x_const_dup.push(5.0);
        }
        let (_q64_s, _q32_s, c_s) = build_orthonormal_cov_basis(&x_shifted, n, 2);
        let (_q64_d, _q32_d, c_d) = build_orthonormal_cov_basis(&x_const_dup, n, 2);
        assert_eq!(
            c_s, 2,
            "0/1 covariate shifted by +1e12 with intercept must retain rank 2"
        );
        assert_eq!(c_d, 1, "duplicate constant column must drop to rank 1");
    }

    #[test]
    fn mflmm_loco_rejects_single_chr_and_interleaved_bim() {
        // 1) Single-chromosome LOCO (regions_per_chr=1) must fail instead of splitting in half.
        let single_chr: Vec<(String, i32)> = (0..12)
            .map(|i| ("1".to_string(), (i + 1) * 1000))
            .collect();
        assert!(
            build_loro_regions(&single_chr, 1, 0).is_err(),
            "single-chromosome LOCO must return Err"
        );
        // Single-chromosome LORO (regions_per_chr=2) is valid with non-empty complements.
        let (loro_regs, _, fb_id) = build_loro_regions(&single_chr, 2, 0).unwrap();
        assert_eq!(loro_regs.len() - 1, 2);
        assert_eq!(loro_regs[fb_id].panel_end, 0);

        // 2) Interleaved chromosomes (chr1, chr2, chr1, chr2) must fail in LOCO and LORO.
        let interleaved = vec![
            ("1".to_string(), 1000),
            ("2".to_string(), 1000),
            ("1".to_string(), 2000),
            ("2".to_string(), 2000),
        ];
        assert!(
            build_loro_regions(&interleaved, 1, 0).is_err(),
            "interleaved BIM must return Err in LOCO"
        );
        assert!(
            build_loro_regions(&interleaved, 2, 0).is_err(),
            "interleaved BIM must return Err in LORO"
        );

        // 3) Unsorted positions within a chromosome must fail in LORO (regions_per_chr >= 2).
        let unsorted_pos = vec![
            ("1".to_string(), 3000),
            ("1".to_string(), 1000),
            ("2".to_string(), 1000),
            ("2".to_string(), 2000),
        ];
        assert!(
            build_loro_regions(&unsorted_pos, 2, 0).is_err(),
            "unsorted physical positions within a chromosome must return Err in LORO"
        );
    }

    #[test]
    fn mflmm_distance_slicing_guardrails_and_lookup() {
        // Reject specifying both chunk count and physical window.
        let basic = vec![
            ("1".to_string(), 1_000),
            ("1".to_string(), 200_000),
            ("2".to_string(), 1_000),
        ];
        assert!(build_loro_regions(&basic, 2, 100_000).is_err());

        // Reject window below 100kb floor.
        assert!(build_loro_regions(&basic, 0, 99_999).is_err());
        assert!(build_loro_regions(&basic, 0, 10_000).is_err());

        // Distance slicing skips empty centromere gaps, covers full physical window [win_start, win_limit)
        // for non-panel test SNPs, and never splits duplicate positions.
        let sites = vec![
            ("1".to_string(), 10_000),
            ("1".to_string(), 80_000),
            ("1".to_string(), 80_000), // duplicate pos stays in region 0 (window [10kb, 110kb))
            ("1".to_string(), 5_000_000), // large empty gap skipped -> starts region 1
            ("1".to_string(), 5_050_000),
            ("2".to_string(), 100_000), // window [100kb, 200kb)
            ("2".to_string(), 250_000),
        ];
        let (regs, lookup, fb_id) = build_loro_regions(&sites, 0, 100_000).unwrap();
        assert_eq!(regs.len() - 1, 4, "expected 2 regions on chr1 + 2 on chr2");
        assert_eq!((regs[0].panel_start, regs[0].panel_end), (0, 3));
        assert_eq!((regs[1].panel_start, regs[1].panel_end), (3, 5));
        assert_eq!((regs[2].panel_start, regs[2].panel_end), (5, 6));
        assert_eq!((regs[3].panel_start, regs[3].panel_end), (6, 7));
        assert_eq!(regs[0].pos_end, 109_999);
        assert_eq!(regs[2].pos_end, 199_999);
        // Binary search lookup checks (including non-panel SNP at 95kb inside [10kb, 110kb))
        assert_eq!(resolve_loro_region(&lookup, "1", 1, fb_id), 0);
        assert_eq!(resolve_loro_region(&lookup, "1", 95_000, fb_id), 0);
        assert_eq!(resolve_loro_region(&lookup, "1", 109_999, fb_id), 0);
        assert_eq!(resolve_loro_region(&lookup, "1", 110_000, fb_id), 1);
        assert_eq!(resolve_loro_region(&lookup, "1", 9_000_000, fb_id), 1);
        assert_eq!(resolve_loro_region(&lookup, "2", 150_000, fb_id), 2);
        assert_eq!(resolve_loro_region(&lookup, "2", 200_000, fb_id), 3);
        assert_eq!(resolve_loro_region(&lookup, "9", 50_000, fb_id), fb_id);

        // Reject > 128 total regions in distance mode and chunk mode.
        let dense_260: Vec<(String, i32)> = (0..260)
            .map(|i| ("1".to_string(), (i + 1) * 100_000))
            .collect();
        let err_dist = build_loro_regions(&dense_260, 0, 100_000).unwrap_err();
        assert!(err_dist.contains("128"), "unexpected error: {err_dist}");
        let err_chunk = build_loro_regions(&dense_260, 129, 0).unwrap_err();
        assert!(err_chunk.contains("128"), "unexpected error: {err_chunk}");

        // Dedicated guidance when n_chrs itself exceeds max_regions (128).
        let scaf_130: Vec<(String, i32)> = (0..130)
            .map(|i| (format!("scaf{i}"), 10_000))
            .collect();
        let err_scaf_loco = build_loro_regions(&scaf_130, 1, 0).unwrap_err();
        assert!(
            err_scaf_loco.contains("JANUSX_MFLMM_MAX_REGIONS=130")
                && err_scaf_loco.contains("-mflmm 0"),
            "unexpected n_chrs>cap LOCO error: {err_scaf_loco}"
        );
        let err_scaf_dist = build_loro_regions(&scaf_130, 0, 50_000_000).unwrap_err();
        assert!(
            err_scaf_dist.contains("JANUSX_MFLMM_MAX_REGIONS=130")
                && err_scaf_dist.contains("-mflmm 0"),
            "unexpected n_chrs>cap distance error: {err_scaf_dist}"
        );
    }

    #[test]
    fn mflmm_default_approx_path_matches_dense_gls_and_tails() {
        pyo3::Python::initialize();
        fn solve_dense_linear(a_in: &[f64], b_in: &[f64], n: usize) -> Vec<f64> {
            let mut a = a_in.to_vec();
            let mut b = b_in.to_vec();
            for col in 0..n {
                let mut piv = col;
                let mut best = a[col * n + col].abs();
                for r in (col + 1)..n {
                    let v = a[r * n + col].abs();
                    if v > best {
                        best = v;
                        piv = r;
                    }
                }
                if piv != col {
                    for c in col..n {
                        a.swap(col * n + c, piv * n + c);
                    }
                    b.swap(col, piv);
                }
                let diag = a[col * n + col];
                for r in (col + 1)..n {
                    let f = a[r * n + col] / diag;
                    if f != 0.0 {
                        for c in col..n {
                            a[r * n + c] -= f * a[col * n + c];
                        }
                        b[r] -= f * b[col];
                    }
                }
            }
            let mut x = vec![0.0_f64; n];
            for r in (0..n).rev() {
                let mut s = b[r];
                for c in (r + 1)..n {
                    s -= a[r * n + c] * x[c];
                }
                x[r] = s / a[r * n + r];
            }
            x
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "janusx_mflmm_approx_gls_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let prefix = tmp_dir.join("approx_gls");
        let n = 64usize;
        let m = 120usize;
        let causal_snp = 15usize;
        let bytes_per_snp = (n + 3) / 4;

        let mut fam = File::create(format!("{}.fam", prefix.display())).unwrap();
        for i in 0..n {
            writeln!(fam, "F{i} I{i} 0 0 1 -9").unwrap();
        }
        let mut bim = File::create(format!("{}.bim", prefix.display())).unwrap();
        let mut bed = File::create(format!("{}.bed", prefix.display())).unwrap();
        bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();

        let mut rng = 0x1357_9BDF_2468_ACE0_u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut raw_g = vec![0.0_f64; m * n];
        let mut chr_of_snp = vec![1usize; m];
        for j in 0..m {
            let chr = if j < m / 2 { 1 } else { 2 };
            chr_of_snp[j] = chr;
            writeln!(bim, "{chr}\tsnp_{j}\t0\t{}\tA\tG", (j + 1) * 1000).unwrap();
            let mut row = vec![0u8; bytes_per_snp];
            let p_alt = 0.2 + 0.5 * ((next_u64() % 1000) as f64 / 1000.0);
            for i in 0..n {
                let u1 = (next_u64() % 10_000) as f64 / 10_000.0;
                let u2 = (next_u64() % 10_000) as f64 / 10_000.0;
                let g_cnt = (if u1 < p_alt { 1 } else { 0 }) + (if u2 < p_alt { 1 } else { 0 });
                let code = match g_cnt {
                    2 => 0b11,
                    1 => 0b10,
                    _ => 0b00,
                };
                row[i / 4] |= code << (2 * (i % 4));
                raw_g[j * n + i] = g_cnt as f64;
            }
            bed.write_all(&row).unwrap();
        }

        let mut x_cov = Vec::with_capacity(n * 2);
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let c1 = ((i as f64) - 31.5) / 16.0;
            x_cov.push(1.0);
            x_cov.push(c1);
            let mut poly = 0.0_f64;
            for j in (0..m).step_by(5) {
                poly += 0.10 * raw_g[j * n + i];
            }
            let eps = ((next_u64() % 10_000) as f64 / 10_000.0) - 0.5;
            y[i] = 1.0 + 0.3 * c1 + poly + 1.8 * raw_g[causal_snp * n + i] + eps;
        }
        let sample_idx: Vec<usize> = (0..n).collect();

        let mut centered_g = vec![0.0_f64; m * n];
        let mut sum_var = 0.0_f64;
        for j in 0..m {
            let mean = raw_g[j * n..(j + 1) * n].iter().sum::<f64>() / (n as f64);
            let mut var = 0.0_f64;
            for i in 0..n {
                let d = raw_g[j * n + i] - mean;
                centered_g[j * n + i] = d;
                var += d * d;
            }
            sum_var += var / (n as f64);
        }
        let inv_scale = 1.0 / (sum_var / (m as f64)).sqrt();
        let (q_t_f64, _q_t_f32, c_eff) = build_orthonormal_cov_basis(&x_cov, n, 2);
        let mut panel_g = vec![0.0_f64; m * n];
        for j in 0..m {
            let mut row: Vec<f64> = centered_g[j * n..(j + 1) * n]
                .iter()
                .map(|&v| v * inv_scale)
                .collect();
            project_out_f64(&q_t_f64, c_eff, n, &mut row);
            panel_g[j * n..(j + 1) * n].copy_from_slice(&row);
        }
        let mut y_perp = y.clone();
        project_out_f64(&q_t_f64, c_eff, n, &mut y_perp);
        let df = (n - c_eff) as f64;

        let dense_gls_for_chr = |delta: f64, excl_chr: Option<usize>| -> Vec<(f64, f64, f64, f64)> {
            let kept_panel: Vec<usize> = (0..m)
                .filter(|&j| excl_chr.map_or(true, |ec| chr_of_snp[j] != ec))
                .collect();
            let m_used = kept_panel.len() as f64;
            let mut v_mat = vec![0.0_f64; n * n];
            for i in 0..n {
                v_mat[i * n + i] = delta;
            }
            for &j in kept_panel.iter() {
                let row = &panel_g[j * n..(j + 1) * n];
                for a in 0..n {
                    for b in 0..n {
                        v_mat[a * n + b] += (row[a] * row[b]) / m_used;
                    }
                }
            }
            let mut u = solve_dense_linear(&v_mat, &y_perp, n);
            project_out_f64(&q_t_f64, c_eff, n, &mut u);
            let y_dot_u: f64 = y_perp.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
            let mut out = Vec::with_capacity(m);
            for j in 0..m {
                let mut g_perp = centered_g[j * n..(j + 1) * n].to_vec();
                project_out_f64(&q_t_f64, c_eff, n, &mut g_perp);
                let mut vg = solve_dense_linear(&v_mat, &g_perp, n);
                project_out_f64(&q_t_f64, c_eff, n, &mut vg);
                let g_dot_u: f64 = g_perp.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
                let d_exact: f64 = g_perp.iter().zip(vg.iter()).map(|(&a, &b)| a * b).sum();
                let beta = g_dot_u / d_exact;
                // The default path reports a score test with the null variance.
                // The opt-in refinement above is the separate alternative-model Wald test.
                let s2_null = (y_dot_u / df).max(1e-12);
                let se = (s2_null / d_exact).sqrt();
                let chisq = (g_dot_u * g_dot_u) / (s2_null * d_exact);
                let pwald = chi2_sf_df1(chisq);
                out.push((beta, se, chisq, pwald));
            }
            out
        };

        let parse_full_tsv = |path: &std::path::Path| -> Vec<(String, f64, f64, f64, f64)> {
            let content = fs::read_to_string(path).unwrap();
            let mut rows = Vec::new();
            for line in content.lines().skip(1) {
                let cols: Vec<&str> = line.split('\t').collect();
                rows.push((
                    cols[2].to_string(),
                    cols[7].parse::<f64>().unwrap(),
                    cols[8].parse::<f64>().unwrap(),
                    cols[9].parse::<f64>().unwrap(),
                    cols[10].parse::<f64>().unwrap(),
                ));
            }
            rows
        };

        // Compare explicit opt-out (NO refinement) against DEFAULT auto exact-denominator refinement.
        let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_ref = std::env::var("JANUSX_MFLMM_REFINE_THRESH").ok();
        let prev_gpu = std::env::var("JANUSX_DISABLE_GPU").ok();
        std::env::remove_var("JANUSX_MFLMM_REFINE_THRESH");
        std::env::set_var("JANUSX_DISABLE_GPU", "1");

        let prev_exact = std::env::var("JANUSX_MFLMM_EXACT_DENOM_THRESH").ok();
        std::env::set_var("JANUSX_MFLMM_EXACT_DENOM_THRESH", "0");

        let out_loco = tmp_dir.join("loco_approx.tsv");
        let sum_loco = run_mflmm_bed_to_tsv(
            prefix.to_str().unwrap(),
            &sample_idx,
            &y,
            &x_cov,
            2,
            out_loco.to_str().unwrap(),
            0.01,
            0.1,
            1.0,
            200,
            1,
            1e-5,
            200,
            1,
        )
        .expect("opt-out approx LOCO MFLMM failed");

        std::env::remove_var("JANUSX_MFLMM_EXACT_DENOM_THRESH");
        let out_loco_exact = tmp_dir.join("loco_exact_denom.tsv");
        let sum_loco_exact = run_mflmm_bed_to_tsv(
            prefix.to_str().unwrap(),
            &sample_idx,
            &y,
            &x_cov,
            2,
            out_loco_exact.to_str().unwrap(),
            0.01,
            0.1,
            1.0,
            200,
            1,
            1e-5,
            200,
            1,
        )
        .expect("default auto exact_denom LOCO MFLMM failed");

        match prev_exact {
            Some(v) => std::env::set_var("JANUSX_MFLMM_EXACT_DENOM_THRESH", v),
            None => std::env::remove_var("JANUSX_MFLMM_EXACT_DENOM_THRESH"),
        }
        match prev_ref {
            Some(v) => std::env::set_var("JANUSX_MFLMM_REFINE_THRESH", v),
            None => std::env::remove_var("JANUSX_MFLMM_REFINE_THRESH"),
        }
        match prev_gpu {
            Some(v) => std::env::set_var("JANUSX_DISABLE_GPU", v),
            None => std::env::remove_var("JANUSX_DISABLE_GPU"),
        }
        drop(_env_guard);

        assert_eq!(
            sum_loco.refine_requested, 0,
            "JANUSX_MFLMM_EXACT_DENOM_THRESH=0 should perform 0 refinements"
        );
        assert!(
            sum_loco_exact.refine_requested > 0,
            "default MFLMM LOCO should automatically request exact denom refinements"
        );

        let ref_chr1 = dense_gls_for_chr(sum_loco.delta, Some(1));
        let ref_chr2 = dense_gls_for_chr(sum_loco.delta, Some(2));
        let rows_loco = parse_full_tsv(&out_loco);
        assert_eq!(rows_loco.len(), m);

        let mut best_j = 0usize;
        let mut best_p = 1.0_f64;
        let mut approx_thresh_mismatches = 0usize;
        for j in 0..m {
            let (_, _, _, _chisq, pwald) = rows_loco[j];
            let (_rb, _rse, _rc, rp) = if chr_of_snp[j] == 1 {
                ref_chr1[j]
            } else {
                ref_chr2[j]
            };
            if pwald < best_p {
                best_p = pwald;
                best_j = j;
            }
            if (pwald < 1e-3) != (rp < 1e-3) {
                approx_thresh_mismatches += 1;
            }
        }
        assert_eq!(best_j, causal_snp, "default approx LOCO must recover causal peak");
        let (_rb, _rse, _rc, rp_causal) = ref_chr1[causal_snp];
        let logp_got = -best_p.max(1e-300).log10();
        let logp_ref = -rp_causal.max(1e-300).log10();
        assert!(
            (logp_got - logp_ref).abs() < 0.8,
            "causal -log10(p) tail drift: got={logp_got:.2}, ref={logp_ref:.2}"
        );
        assert!(
            approx_thresh_mismatches <= 5,
            "excessive p<1e-3 threshold crossings on default zero-refine LOCO: {approx_thresh_mismatches}"
        );

        let rows_exact = parse_full_tsv(&out_loco_exact);
        assert_eq!(rows_exact.len(), m);
        let mut exact_thresh_mismatches = 0usize;
        for j in 0..m {
            let (_, _, _, chisq, pwald) = rows_exact[j];
            let (_rb, _rse, rc, rp) = if chr_of_snp[j] == 1 {
                ref_chr1[j]
            } else {
                ref_chr2[j]
            };
            assert!(
                (chisq - rc).abs() < 0.25 * rc.abs().max(2.0),
                "auto exact_denom LOCO chisq drift too large at snp_{j}: got={chisq:.3}, ref={rc:.3}"
            );
            if (pwald < 1e-3) != (rp < 1e-3) {
                exact_thresh_mismatches += 1;
            }
        }
        assert!(
            exact_thresh_mismatches <= 1,
            "too many p<1e-3 threshold crossings on auto exact_denom LOCO vs dense LOCO-GLS: {exact_thresh_mismatches}"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mflmm_null_phenotype_tail_calibration_with_kinship() {
        pyo3::Python::initialize();
        // Multi-replicate null-phenotype test preserving kinship structure:
        // y ~ N(0, h2 * K_{-chr1} + (1 - h2) * I), verifying chr1 SNPs have well-calibrated
        // lambda_GC and p < 0.05 / p < 0.01 tails on the default approximate LOCO path.
        let tmp_dir = std::env::temp_dir().join(format!(
            "janusx_mflmm_null_tail_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let prefix = tmp_dir.join("null_tail");
        let n = 64usize;
        let n_chrs = 4usize;
        let m_per_chr = 40usize;
        let m = n_chrs * m_per_chr;
        let bytes_per_snp = (n + 3) / 4;

        let mut fam = File::create(format!("{}.fam", prefix.display())).unwrap();
        for i in 0..n {
            writeln!(fam, "F{i} I{i} 0 0 1 -9").unwrap();
        }
        let mut bim = File::create(format!("{}.bim", prefix.display())).unwrap();
        let mut bed = File::create(format!("{}.bed", prefix.display())).unwrap();
        bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();

        let mut rng = 0x2468_ACE0_1357_9BDF_u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut raw_g = vec![0.0_f64; m * n];
        for j in 0..m {
            let chr = (j / m_per_chr) + 1;
            writeln!(bim, "{chr}\tsnp_{j}\t0\t{}\tA\tG", (j % m_per_chr + 1) * 1000).unwrap();
            let mut row = vec![0u8; bytes_per_snp];
            let p_alt = 0.2 + 0.5 * ((next_u64() % 1000) as f64 / 1000.0);
            for i in 0..n {
                let u1 = (next_u64() % 10_000) as f64 / 10_000.0;
                let u2 = (next_u64() % 10_000) as f64 / 10_000.0;
                let g_cnt = (if u1 < p_alt { 1 } else { 0 }) + (if u2 < p_alt { 1 } else { 0 });
                let code = match g_cnt {
                    2 => 0b11,
                    1 => 0b10,
                    _ => 0b00,
                };
                row[i / 4] |= code << (2 * (i % 4));
                raw_g[j * n + i] = g_cnt as f64;
            }
            bed.write_all(&row).unwrap();
        }

        let mut next_normal = || -> f64 {
            let u1 = (((next_u64() % 999_999) + 1) as f64) / 1_000_000.0;
            let u2 = ((next_u64() % 1_000_000) as f64) / 1_000_000.0;
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };

        // Pre-center background SNPs on chr2..chr4 (leave out chr1 completely from phenotype).
        let mut bg_rows: Vec<Vec<f64>> = Vec::with_capacity(m - m_per_chr);
        for j in m_per_chr..m {
            let mean = raw_g[j * n..(j + 1) * n].iter().sum::<f64>() / (n as f64);
            let std = (raw_g[j * n..(j + 1) * n]
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f64>()
                / (n as f64))
                .sqrt()
                .max(1e-6);
            bg_rows.push(
                raw_g[j * n..(j + 1) * n]
                    .iter()
                    .map(|&v| (v - mean) / std)
                    .collect(),
            );
        }
        let m_bg = bg_rows.len() as f64;
        let h2_true = 0.7_f64;
        let g_scale_sim = (h2_true / m_bg).sqrt();
        let e_scale_sim = (1.0 - h2_true).sqrt();
        let sample_idx: Vec<usize> = (0..n).collect();
        let x_cov = vec![1.0_f64; n];

        let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_ref = std::env::var("JANUSX_MFLMM_REFINE_THRESH").ok();
        let prev_gpu = std::env::var("JANUSX_DISABLE_GPU").ok();
        std::env::remove_var("JANUSX_MFLMM_REFINE_THRESH");
        std::env::set_var("JANUSX_DISABLE_GPU", "1");

        let n_reps = 20usize;
        let mut null_chr1_chi2: Vec<f64> = Vec::with_capacity(n_reps * m_per_chr);
        let out_tsv = tmp_dir.join("null_rep.tsv");
        for _rep in 0..n_reps {
            let mut y = vec![0.0_f64; n];
            for bg in bg_rows.iter() {
                let b_j = next_normal() * g_scale_sim;
                for i in 0..n {
                    y[i] += b_j * bg[i];
                }
            }
            for i in 0..n {
                y[i] += next_normal() * e_scale_sim;
            }
            run_mflmm_bed_to_tsv(
                prefix.to_str().unwrap(),
                &sample_idx,
                &y,
                &x_cov,
                1,
                out_tsv.to_str().unwrap(),
                0.01,
                0.1,
                1.0,
                256,
                1,
                1e-5,
                200,
                1,
            )
            .expect("null LOCO replicate failed");
            let content = fs::read_to_string(&out_tsv).unwrap();
            for line in content.lines().skip(1) {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols[0] == "1" {
                    null_chr1_chi2.push(cols[9].parse::<f64>().unwrap());
                }
            }
        }

        match prev_ref {
            Some(v) => std::env::set_var("JANUSX_MFLMM_REFINE_THRESH", v),
            None => std::env::remove_var("JANUSX_MFLMM_REFINE_THRESH"),
        }
        match prev_gpu {
            Some(v) => std::env::set_var("JANUSX_DISABLE_GPU", v),
            None => std::env::remove_var("JANUSX_DISABLE_GPU"),
        }
        drop(_env_guard);

        null_chr1_chi2.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let k = null_chr1_chi2.len();
        let lam_gc = null_chr1_chi2[k / 2] / CHI2_DF1_MEDIAN;
        let rate_05 = (null_chr1_chi2.iter().filter(|&&c| c > 3.841459).count() as f64) / (k as f64);
        let rate_01 = (null_chr1_chi2.iter().filter(|&&c| c > 6.634897).count() as f64) / (k as f64);
        assert!(
            lam_gc > 0.75 && lam_gc < 1.25,
            "null kinship LOCO lambda_GC out of range: {lam_gc:.3}"
        );
        assert!(
            rate_05 < 0.085,
            "null kinship LOCO p<0.05 tail inflated: {rate_05:.4}"
        );
        assert!(
            rate_01 < 0.025,
            "null kinship LOCO p<0.01 tail inflated: {rate_01:.4}"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mflmm_decode_and_qc_uses_allele1_dosage_direction() {
        // 4 samples packed into 1 byte: [0b00, 0b10, 0b11, 0b11] -> dosages [0, 1, 2, 2]
        // mean = 5/4 = 1.25, af(allele1) = 5/8 = 0.625, het = 1/4 = 0.25.
        let byte: u8 = (0b00) | (0b10 << 2) | (0b11 << 4) | (0b11 << 6);
        let packed = [byte];
        let sample_idx = [0usize, 1, 2, 3];
        let mut out = vec![0.0_f32; 4];
        let (af, miss, het, var) = decode_and_qc_snp_row(&packed, &sample_idx, 0.0, 1.0, 1.0, &mut out)
            .expect("row should pass QC");
        assert!((af - 0.625).abs() < 1e-12, "expected allele1 af=0.625, got {af}");
        assert!((miss - 0.0).abs() < 1e-12);
        assert!((het - 0.25).abs() < 1e-12);
        assert!(var > 0.0);
        let expected = [-1.25_f32, -0.25_f32, 0.75_f32, 0.75_f32];
        for (i, (&got, &exp)) in out.iter().zip(expected.iter()).enumerate() {
            assert!((got - exp).abs() < 1e-6, "centered dosage mismatch at {i}: got={got}, exp={exp}");
        }
    }

    #[test]
    fn exact_refine_cholesky_matches_batched_pcg_global_and_loco() {
        pyo3::Python::initialize();
        let n = 64usize;
        let m1 = 160usize;
        let delta = 0.75_f64;
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f32) / ((u32::MAX >> 1) as f32);
            u * 2.0 - 1.0
        };

        let mut decoded = vec![0.0_f32; m1 * n];
        let mut row_ss = vec![0.0_f64; m1];
        for r in 0..m1 {
            let mut mean = 0.0_f32;
            for i in 0..n {
                let v = next_f32();
                decoded[r * n + i] = v;
                mean += v;
            }
            mean /= n as f32;
            let mut ss = 0.0_f64;
            for i in 0..n {
                let c = decoded[r * n + i] - mean;
                decoded[r * n + i] = c;
                ss += (c as f64) * (c as f64);
            }
            row_ss[r] = ss;
        }
        let panel = PackedPanel {
            packed: Vec::new(),
            luts: Vec::new(),
            row_ss,
            m1,
            n,
            bytes_per_snp: 0,
            sample_idx: (0..n).collect(),
            sample_identity: true,
            decoded_f32: Some(decoded),
        };

        // Intercept + 1 covariate
        let mut x_cov = vec![0.0_f64; n];
        for i in 0..n {
            x_cov[i] = ((i as f64) / (n as f64) * 6.2831853).sin();
        }
        let (q_t_f64, q_t_f32, c_eff) = build_orthonormal_cov_basis(&x_cov, n, 1);

        let k_cands = 12usize;
        let mut rhs_t = vec![0.0_f32; k_cands * n];
        for c in 0..k_cands {
            let row = &mut rhs_t[c * n..(c + 1) * n];
            for i in 0..n {
                row[i] = next_f32();
            }
            project_out_f32(&q_t_f32, c_eff, n, row);
        }

        // 1) Global (single region, no exclusions)
        let global_regions = vec![LoroRegion {
            chrom: "all".to_string(),
            pos_end: i32::MAX,
            panel_start: 0,
            panel_end: 0,
        }];
        let global_rhs_regions = vec![0usize; k_cands];
        let mut precond: Option<NystromPreconditioner> = None;
        let (pcg_g, _) = batched_loro_pcg_quad_forms(
            &panel,
            m1,
            n,
            &global_regions,
            &q_t_f32,
            c_eff,
            delta,
            &mut precond,
            &rhs_t,
            &global_rhs_regions,
            1e-6,
            200,
            &None,
            None,
            16 * 1024 * 1024,
        )
        .unwrap();
        let mut chol_g = ExactRefineCholeskyCache::new(n, m1);
        assert!(chol_g.is_enabled());
        let direct_g = chol_g
            .solve_quad_forms(
                &panel,
                m1,
                n,
                &global_regions,
                &q_t_f64,
                c_eff,
                delta,
                &rhs_t,
                &global_rhs_regions,
                &None,
            )
            .unwrap();
        for c in 0..k_cands {
            let rel = (direct_g[c] - pcg_g[c]).abs() / pcg_g[c].abs().max(1e-12);
            assert!(rel < 1e-4, "global quad mismatch at {c}: direct={} pcg={} rel={rel}", direct_g[c], pcg_g[c]);
        }

        // 2) LOCO (2 regions with panel exclusions)
        let loco_regions = vec![
            LoroRegion {
                chrom: "1".to_string(),
                pos_end: i32::MAX,
                panel_start: 0,
                panel_end: 80,
            },
            LoroRegion {
                chrom: "2".to_string(),
                pos_end: i32::MAX,
                panel_start: 80,
                panel_end: 160,
            },
        ];
        let loco_rhs_regions: Vec<usize> = (0..k_cands).map(|c| c % 2).collect();
        let (pcg_l, _) = batched_loro_pcg_quad_forms(
            &panel,
            m1,
            n,
            &loco_regions,
            &q_t_f32,
            c_eff,
            delta,
            &mut precond,
            &rhs_t,
            &loco_rhs_regions,
            1e-6,
            200,
            &None,
            None,
            16 * 1024 * 1024,
        )
        .unwrap();
        let mut chol_l = ExactRefineCholeskyCache::new(n, m1);
        let direct_l = chol_l
            .solve_quad_forms(
                &panel,
                m1,
                n,
                &loco_regions,
                &q_t_f64,
                c_eff,
                delta,
                &rhs_t,
                &loco_rhs_regions,
                &None,
            )
            .unwrap();
        for c in 0..k_cands {
            let rel = (direct_l[c] - pcg_l[c]).abs() / pcg_l[c].abs().max(1e-12);
            assert!(rel < 1e-4, "LOCO quad mismatch at {c}: direct={} pcg={} rel={rel}", direct_l[c], pcg_l[c]);
        }
    }

    #[test]
    fn mflmm_subtract_excluded_regions_matches_loro_gram() {
        let n_fam = 37usize;
        let m1 = 24usize;
        let bps = (n_fam + 3) / 4;
        let mut packed = vec![0u8; m1 * bps];
        let mut luts = vec![0.0_f32; m1 * 4];
        let mut rng = 0x1234_5678_9abc_def0_u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for r in 0..m1 {
            for b in 0..bps {
                packed[r * bps + b] = (next_u64() & 0xff) as u8;
            }
            let m = 0.5_f32 + ((r % 5) as f32) * 0.1;
            let inv_sd = 1.0_f32 / (0.6_f32 + ((r % 3) as f32) * 0.1);
            luts[r * 4] = -m * inv_sd;
            luts[r * 4 + 1] = 0.0;
            luts[r * 4 + 2] = (1.0 - m) * inv_sd;
            luts[r * 4 + 3] = (2.0 - m) * inv_sd;
        }
        let regions = vec![
            LoroRegion { chrom: "1".into(), pos_end: 100, panel_start: 0, panel_end: 6 },
            LoroRegion { chrom: "1".into(), pos_end: i32::MAX, panel_start: 6, panel_end: 12 },
            LoroRegion { chrom: "2".into(), pos_end: 100, panel_start: 12, panel_end: 18 },
            LoroRegion { chrom: "2".into(), pos_end: i32::MAX, panel_start: 18, panel_end: 24 },
            LoroRegion { chrom: String::new(), pos_end: i32::MAX, panel_start: 0, panel_end: 0 },
        ];
        let col_regions = vec![0usize, 1, 2, 3, 4];
        let k = col_regions.len();

        for &(identity, with_dense) in &[(true, false), (false, false), (true, true)] {
            let sample_idx: Vec<usize> = if identity {
                (0..n_fam).collect()
            } else {
                (0..n_fam).step_by(2).collect()
            };
            let n = sample_idx.len();
            let mut panel = PackedPanel {
                packed: packed.clone(),
                luts: luts.clone(),
                row_ss: vec![1.0_f64; m1],
                m1,
                n,
                bytes_per_snp: bps,
                sample_idx,
                sample_identity: identity,
                decoded_f32: None,
            };
            if with_dense {
                let mut dense = vec![0.0_f32; m1 * n];
                panel.decode_block_into(0, m1, &mut dense, &None);
                panel.decoded_f32 = Some(dense);
            }
            let v_t: Vec<f32> = (0..k * n)
                .map(|i| (((next_u64() % 2001) as f32) - 1000.0) / 500.0 + (i as f32) * 1e-4)
                .collect();

            // Reference: direct LORO gram with exclusions.
            let mut z_ref = Vec::new();
            let mut y_ref = vec![0.0_f32; k * n];
            panel.gram_mul_t_fused_2bit(&v_t, k, Some((&regions, &col_regions)), &mut z_ref, &mut y_ref, &None);

            // Candidate: full-panel gram minus excluded local regions.
            let mut z_full = Vec::new();
            let mut y_sub = vec![0.0_f32; k * n];
            panel.gram_mul_t_fused_2bit(&v_t, k, None, &mut z_full, &mut y_sub, &None);
            panel.subtract_excluded_regions_from_gram(&regions, &col_regions, &v_t, &mut y_sub, &None);

            let max_diff = y_ref
                .iter()
                .zip(y_sub.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "subtract_excluded_regions mismatch (identity={identity}, dense={with_dense}): max_diff={max_diff}"
            );

            // Grouped batches: (a) mixed 10+2 shared regions (BLAS-3 + 2-bit SIMD),
            // (b) all 10 columns sharing one region (zero-copy in-place BLAS-3).
            for grp_regs in [
                vec![0usize, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0],
                vec![1usize; 10],
            ] {
                let kg = grp_regs.len();
                let vg: Vec<f32> = (0..kg * n)
                    .map(|i| (((next_u64() % 2001) as f32) - 1000.0) / 500.0 + (i as f32) * 1e-4)
                    .collect();
                let mut dense_full = vec![0.0_f32; m1 * n];
                panel.decode_block_into(0, m1, &mut dense_full, &None);
                let mut y_ref_g = vec![0.0_f32; kg * n];
                let mut y_sub_g = vec![0.0_f32; kg * n];
                for col in 0..kg {
                    let reg = &regions[grp_regs[col]];
                    let v_c = &vg[col * n..(col + 1) * n];
                    for r in 0..m1 {
                        let g = &dense_full[r * n..(r + 1) * n];
                        let dot: f32 = g.iter().zip(v_c.iter()).map(|(&a, &b)| a * b).sum();
                        for ii in 0..n {
                            y_sub_g[col * n + ii] += dot * g[ii];
                            if r < reg.panel_start || r >= reg.panel_end {
                                y_ref_g[col * n + ii] += dot * g[ii];
                            }
                        }
                    }
                }
                panel.subtract_excluded_regions_from_gram(&regions, &grp_regs, &vg, &mut y_sub_g, &None);
                let g_diff = y_ref_g
                    .iter()
                    .zip(y_sub_g.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    g_diff < 1e-3,
                    "grouped subtract mismatch (identity={identity}, dense={with_dense}, kg={kg}): max_diff={g_diff}"
                );
            }
        }
    }

    #[test]
    fn mflmm_pgen_matches_bed_output_verbatim() {
        let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        pyo3::Python::initialize();
        let n = 48usize;
        let m = 180usize;
        let bytes_per_snp = n.div_ceil(4);
        let tmp_dir = std::env::temp_dir().join(format!(
            "janusx_mflmm_pgen_test_{}_{:x}",
            std::process::id(),
            0x9E37_u32
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let bed_prefix = tmp_dir.join("sim_bed");
        let bed_prefix_str = bed_prefix.to_str().unwrap().to_string();
        let pgen_prefix = tmp_dir.join("sim_pgen");
        let pgen_prefix_str = pgen_prefix.to_str().unwrap().to_string();

        let samples: Vec<String> = (0..n).map(|i| format!("I{i}")).collect();
        {
            let mut fam = File::create(format!("{bed_prefix_str}.fam")).unwrap();
            for i in 0..n {
                writeln!(fam, "I{i} I{i} 0 0 0 -9").unwrap();
            }
        }
        {
            let mut bim = File::create(format!("{bed_prefix_str}.bim")).unwrap();
            for j in 0..m {
                let chr = (j / 60) + 1;
                let pos = ((j % 60) + 1) * 1000;
                writeln!(bim, "{chr}\tsnp_{j}\t0\t{pos}\tA\tG").unwrap();
            }
        }

        let mut state = 0x517C_C1B7_2722_0A95_u64;
        let mut next_u01 = || -> f64 { ((splitmix64(&mut state) >> 11) as f64) / ((1u64 << 53) as f64) };
        let mut pgen_writer =
            crate::pgen_writer::PgenWriter::create(&pgen_prefix, &samples).unwrap();
        let mut causal_g = vec![0.0_f64; n];
        let causal_snp = 25usize;
        {
            let mut bed = File::create(format!("{bed_prefix_str}.bed")).unwrap();
            bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
            let mut hc_row = vec![0i8; n];
            for j in 0..m {
                let chr = format!("{}", (j / 60) + 1);
                let pos = (((j % 60) + 1) * 1000) as u64;
                let p = 0.20 + 0.55 * next_u01();
                let mut row_bytes = vec![0u8; bytes_per_snp];
                for i in 0..n {
                    let g = if next_u01() < 0.02 {
                        -1i8
                    } else {
                        (i8::from(next_u01() < p)) + (i8::from(next_u01() < p))
                    };
                    hc_row[i] = g;
                    if j == causal_snp && g >= 0 {
                        causal_g[i] = g as f64;
                    }
                    let code: u8 = match g {
                        0 => 0b00,
                        1 => 0b10,
                        2 => 0b11,
                        _ => 0b01,
                    };
                    row_bytes[i / 4] |= code << ((i % 4) * 2);
                }
                bed.write_all(&row_bytes).unwrap();
                pgen_writer
                    .write_hardcall_row(&chr, pos, &format!("snp_{j}"), "A", "G", &hc_row)
                    .unwrap();
            }
        }
        pgen_writer.finish().unwrap();

        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let noise = (next_u01() - 0.5) * 1.4;
            y[i] = 1.2 * causal_g[i] + noise;
        }
        let sample_idx: Vec<usize> = (0..n).collect();
        let x_cov = vec![1.0_f64; n];
        let bed_tsv = tmp_dir.join("bed.mflmm.tsv");
        let pgen_tsv = tmp_dir.join("pgen.mflmm.tsv");

        run_mflmm_bed_to_tsv(
            &bed_prefix_str,
            &sample_idx,
            &y,
            &x_cov,
            1,
            bed_tsv.to_str().unwrap(),
            0.02,
            0.10,
            1.0,
            120,
            1,
            1e-5,
            200,
            1,
        )
        .expect("BED mflmm should succeed");

        run_mflmm_bed_to_tsv(
            &format!("{pgen_prefix_str}.pgen"),
            &sample_idx,
            &y,
            &x_cov,
            1,
            pgen_tsv.to_str().unwrap(),
            0.02,
            0.10,
            1.0,
            120,
            1,
            1e-5,
            200,
            1,
        )
        .expect("PGEN mflmm should succeed");

        let bed_text = fs::read_to_string(&bed_tsv).unwrap();
        let pgen_text = fs::read_to_string(&pgen_tsv).unwrap();
        assert_eq!(bed_text, pgen_text, "MFLMM PGEN TSV output must match BED TSV output");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_mflmm_combine_host_budget_bytes_zero_avail_and_cgroup() {
        let gib: u64 = 1024 * 1024 * 1024;
        // avail == 0 with total > 0 must return Some(0), NOT None (undetectable)
        assert_eq!(
            mflmm_combine_host_budget_bytes(16 * gib, 0, gib, None, 0, 0),
            Some(0)
        );
        // total == 0 && avail == 0 without explicit limits -> None (undetectable)
        assert_eq!(
            mflmm_combine_host_budget_bytes(0, 0, 0, None, 0, 0),
            None
        );
        // cgroup limit 16 GiB with 15 GiB used must cap remaining budget to 1 GiB
        assert_eq!(
            mflmm_combine_host_budget_bytes(
                64 * gib,
                32 * gib,
                2 * gib,
                None,
                16 * gib,
                15 * gib,
            ),
            Some(1 * gib)
        );
        // explicit JX_RAM_LIMIT_BYTES minus RSS also caps budget
        assert_eq!(
            mflmm_combine_host_budget_bytes(
                64 * gib,
                32 * gib,
                14 * gib,
                Some(16 * gib),
                0,
                0,
            ),
            Some(2 * gib)
        );
    }

    #[test]
    fn test_mflmm_fixed_h2_delta_matches_panel_exact_under_strong_covariate_and_zero_h2() {
        let _env_guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let n = 128usize;
        let m = 256usize;
        let mut seed: u64 = 0x51a7_2026_u64;
        let mut next_u01 = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };

        // Construct strong population structure correlated with covariate pc1
        let mut pc1 = vec![0.0_f64; n];
        for i in 0..n {
            pc1[i] = if i < n / 2 { -1.0 } else { 1.0 };
        }
        let mut x_cov = vec![0.0_f64; n * 2];
        for i in 0..n {
            x_cov[i * 2] = 1.0;
            x_cov[i * 2 + 1] = pc1[i];
        }

        let mut g_mat = vec![0.0_f64; m * n];
        let mut u_true = vec![0.0_f64; n];
        for j in 0..m {
            let p0 = 0.15 + 0.15 * next_u01();
            let p1 = 0.70 + 0.15 * next_u01();
            let beta_j = (next_u01() - 0.5) * 0.2;
            for i in 0..n {
                let p = if i < n / 2 { p0 } else { p1 };
                let g = (if next_u01() < p { 1.0 } else { 0.0 })
                    + (if next_u01() < p { 1.0 } else { 0.0 });
                g_mat[j * n + i] = g;
                u_true[i] += g * beta_j;
            }
        }

        // Write synthetic PLINK BED/BIM/FAM
        let tmp_dir = std::env::temp_dir().join(format!(
            "janusx_mflmm_delta_consistency_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let prefix = tmp_dir.join("cohort");
        let prefix_str = prefix.to_str().unwrap().to_string();

        {
            let mut fam = fs::File::create(format!("{prefix_str}.fam")).unwrap();
            for i in 0..n {
                writeln!(fam, "F{i} S{i} 0 0 1 -9").unwrap();
            }
            let mut bim = fs::File::create(format!("{prefix_str}.bim")).unwrap();
            for j in 0..m {
                writeln!(bim, "1\tsnp_{j}\t0\t{}\tA\tG", (j + 1) * 1000).unwrap();
            }
            let mut bed = fs::File::create(format!("{prefix_str}.bed")).unwrap();
            bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
            let bytes_per_snp = (n + 3) / 4;
            for j in 0..m {
                let mut row_bytes = vec![0u8; bytes_per_snp];
                for i in 0..n {
                    let g = g_mat[j * n + i] as i8;
                    let code: u8 = match g {
                        0 => 0b00,
                        1 => 0b10,
                        2 => 0b11,
                        _ => 0b01,
                    };
                    row_bytes[i / 4] |= code << ((i % 4) * 2);
                }
                bed.write_all(&row_bytes).unwrap();
            }
        }

        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            y[i] = 1.5 * pc1[i] + u_true[i] + (next_u01() - 0.5) * 0.5;
        }
        let sample_idx: Vec<usize> = (0..n).collect();
        let mut state = MflmmPreparedState::build(
            &prefix_str,
            &sample_idx,
            &x_cov,
            2,
            0.01,
            0.10,
            1.0,
            m,
            0,
            0,
            1,
            None,
            &[],
        )
        .expect("MflmmPreparedState::build should succeed");

        // 1) Solve with exact Panel REML
        let out_exact = tmp_dir.join("exact.tsv");
        let stats_exact = state
            .solve_trait(
                &y,
                out_exact.to_str().unwrap(),
                1e-5,
                200,
                false,
                &[],
                None,
                1,
                None,
                None,
            )
            .expect("PanelExactReml solve should succeed");
        assert_eq!(stats_exact.vc_method, "panel_exact_reml");

        // 2) Solve with fixed_h2 = Some(stats_exact.h2_hat) -> delta must match!
        let out_fixed = tmp_dir.join("fixed.tsv");
        let stats_fixed = state
            .solve_trait(
                &y,
                out_fixed.to_str().unwrap(),
                1e-5,
                200,
                false,
                &[],
                None,
                1,
                None,
                Some(stats_exact.h2_hat),
            )
            .expect("fixed_h2 solve should succeed");
        assert_eq!(stats_fixed.vc_method, "grm_reml");
        assert!(
            (stats_fixed.delta - stats_exact.delta).abs() <= 1e-6 * stats_exact.delta.max(1.0),
            "fixed_h2 delta ({}) must match panel_exact_reml delta ({}) under strong covariates",
            stats_fixed.delta,
            stats_exact.delta
        );

        // 3) Solve with fixed_h2 = Some(0.0) -> delta_reml must equal sigma_e2 / sigma_g2 and delta_clamped == true
        let out_zero = tmp_dir.join("zero.tsv");
        let stats_zero = state
            .solve_trait(
                &y,
                out_zero.to_str().unwrap(),
                1e-5,
                200,
                false,
                &[],
                None,
                1,
                None,
                Some(0.0),
            )
            .expect("fixed_h2=0.0 solve should succeed");
        let ratio = stats_zero.sigma_e2 / stats_zero.sigma_g2;
        assert!(
            (stats_zero.delta_reml - ratio).abs() <= 1e-6 * ratio.max(1.0),
            "delta_reml ({}) must match sigma_e2 / sigma_g2 ({}) when fixed_h2=0.0",
            stats_zero.delta_reml,
            ratio
        );
        assert!(
            stats_zero.delta_clamped,
            "delta_clamped must be true when fixed_h2=0.0 clamps delta to d_pcg"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
