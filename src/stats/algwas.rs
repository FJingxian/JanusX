use nalgebra::{DMatrix, DVector, SymmetricEigen};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::borrow::Cow;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::mem::size_of;
use std::sync::Arc;
use std::time::Instant;

use crate::active_path::{
    run_active_kkt_path, validate_active_path_state, ActivePathSolveConfig, ActivePathState,
};
use crate::assoc2tsv::resolve_assoc_tsv_metadata;
use crate::bed2bit_gpu::{
    build_centered_additive_luts_and_sumsq_f32, build_standardized_luts_f32, Bed2BitGpuContext,
    Bed2BitPackedMatrix, Bed2BitRhsMatrix, Bit2SubsetCountPlan,
};
use crate::bedmath::{
    adaptive_grm_block_rows, decode_plink_bed_hardcall, decode_row_centered_full_lut_f64,
    decode_standardized_packed_block_rows_f32, is_identity_indices, packed_byte_lut,
};
use crate::blas::{
    cblas_dgemm_dispatch, BlasThreadGuard, CblasInt, CBLAS_NO_TRANS, CBLAS_ROW_MAJOR, CBLAS_TRANS,
};
use crate::cholesky::dense_cholesky_solve_col_major_vec;
use crate::farmcpu::{
    resolve_assoc_chrom_pos_metadata, BimSelectedFieldStream,
    FarmcpuPackedSource,
};
use crate::he::build_row_standardization_stats;
use crate::linalg::{chi2_stat_df1_from_sf, format_chisq_value, sanitize_assoc_pvalue};
use crate::pcg::{pcg_solve, DiagonalPreconditioner, PcgOperator};
use crate::stats_common::{
    emit_gwas_stage_timing, format_gwas_gpu_mode, get_cached_pool, gwas_stage_timing_enabled,
    parse_index_vec_i64, AsyncTsvWriter, GwasStageTimingReport,
};

const DEFAULT_STANDARDIZE_EPS32: f32 = 1e-12_f32;
const DEFAULT_STAGE1_PATH_STEPS: usize = 64;
const DEFAULT_STAGE1_LAMBDA_MIN_RATIO: f32 = 0.001_f32;
const DEFAULT_STAGE1_BLOCK_ROWS: usize = 1024usize;
const DEFAULT_STAGE1_ACTIVE_TARGET_MB: usize = 1024usize;
const DEFAULT_STAGE1_ACTIVE_MIN_ROWS: usize = 256usize;
const DEFAULT_STAGE1_ALASSO_GAMMA: f32 = 1.0_f32;
const DEFAULT_STAGE1_ALASSO_RIDGE_LAMBDA: f32 = 0.001_f32;
const DEFAULT_STAGE1_ALASSO_RIDGE_TRACE_FRAC: f64 = 0.05_f64;
const DEFAULT_STAGE1_ALASSO_WEIGHT_FLOOR: f32 = 1e-8_f32;
const DEFAULT_STAGE1_ALASSO_WEIGHT_CAP: f32 = 1e8_f32;
const DEFAULT_STAGE1_ALASSO_WEIGHT_SCREEN: usize = 20_000usize;
const DEFAULT_STAGE1_ALASSO_INITIAL_WORKING_SET: usize = 4096usize;
const DEFAULT_STAGE1_ALASSO_STRONG_SET: usize = 16384usize;
const DEFAULT_STAGE1_ALASSO_PCG_MAX_ITERS: usize = 512usize;
const DEFAULT_STAGE1_ALASSO_PCG_TOL: f64 = 1e-5_f64;
const DEFAULT_STAGE1_ALASSO_PCG_ACCEPT_REL_RES: f64 = 1e-2_f64;
const DEFAULT_STAGE1_RIDGE_DIRECT_MAX_DIM: usize = 8192usize;
const DEFAULT_STAGE1_BASIL_BATCH_ADD: usize = 1024usize;
const DEFAULT_STAGE1_TWO_STAGE_STEPS: usize = 40usize;
const DEFAULT_STAGE1_TWO_STAGE_MIN_NNZ_CAP: usize = 64usize;
const DEFAULT_STAGE1_TWO_STAGE_MAX_NNZ_CAP: usize = 256usize;
const DEFAULT_STAGE1_PATH_PATIENCE: usize = 6usize;
const DEFAULT_STAGE1_EBIC_GAMMA: f64 = 0.5_f64;
const DEFAULT_STAGE1_QTN_PMAX: usize = 300usize;
const ALG_LASSO_PAR_THRESHOLD: usize = 262_144usize;
const ALGWAS_GPU_SLAB_ROWS: usize = 65_536usize;
const ALG_ROW_CHUNK: usize = 64usize;

#[inline]
fn algwas_slab_rows(m: usize, bytes_per_snp: usize) -> usize {
    if m == 0 {
        return 1;
    }
    let max_by_bytes = (128usize * 1024 * 1024) / bytes_per_snp.max(1);
    ALGWAS_GPU_SLAB_ROWS.min(max_by_bytes.max(256)).min(m).max(1)
}

#[inline]
fn algwas_stage1_target_bytes() -> usize {
    let target_mb = std::env::var("JX_ALGWAS_STAGE1_MEMORY_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .or_else(|| {
            std::env::var("JX_LASSO_ACTIVE_TARGET_MB")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
        })
        .unwrap_or(DEFAULT_STAGE1_ACTIVE_TARGET_MB);
    target_mb.saturating_mul(1024usize * 1024usize)
}

#[inline]
fn algwas_stage1_ridge_direct_max_dim(total_budget: usize) -> usize {
    let requested = std::env::var("JX_ALGWAS_STAGE1_RIDGE_DIRECT_MAX_DIM")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_STAGE1_RIDGE_DIRECT_MAX_DIM);
    let gram_budget = (total_budget / 2).max(16 * 1024 * 1024);
    let max_by_mem = ((gram_budget / std::mem::size_of::<f64>()) as f64).sqrt() as usize;
    requested.min(max_by_mem.max(256))
}

#[inline]
fn algwas_stage1_two_stage_enabled() -> bool {
    env_var_enabled_default("JX_ALGWAS_STAGE1_TWO_STAGE", true)
}

#[inline]
fn algwas_stage1_safe_kkt_enabled() -> bool {
    env_var_enabled_default("JX_ALGWAS_STAGE1_SAFE_KKT", true)
}

#[inline]
fn algwas_stage1_deferred_basil_enabled() -> bool {
    env_var_truthy("JX_ALGWAS_STAGE1_DEFERRED_BASIL")
}

#[inline]
fn algwas_stage1_path_patience() -> usize {
    std::env::var("JX_ALGWAS_STAGE1_PATIENCE")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_STAGE1_PATH_PATIENCE)
}

#[inline]
fn algwas_stage1_basil_batch_add() -> usize {
    std::env::var("JX_ALGWAS_STAGE1_BASIL_BATCH")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_STAGE1_BASIL_BATCH_ADD)
}

#[inline]
fn algwas_stage1_timing_enabled() -> bool {
    env_var_truthy("JX_ALGWAS_STAGE1_TIMING")
}

#[inline]
fn algwas_stage1_greedy_fallback_enabled() -> bool {
    match std::env::var("JX_ALGWAS_STAGE1_GREEDY_FALLBACK") {
        Ok(v) => {
            let raw = v.trim().to_ascii_lowercase();
            !matches!(raw.as_str(), "0" | "false" | "no" | "off")
        }
        Err(_) => true,
    }
}

#[inline]
fn algwas_stage1_greedy_fallback_candidates(n_features: usize) -> usize {
    if n_features == 0 {
        return 0usize;
    }
    std::env::var("JX_ALGWAS_STAGE1_GREEDY_FALLBACK_CANDIDATES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_STAGE1_ALASSO_INITIAL_WORKING_SET)
        .min(n_features)
}

#[inline]
fn algwas_stage1_greedy_fallback_patience() -> usize {
    std::env::var("JX_ALGWAS_STAGE1_GREEDY_FALLBACK_PATIENCE")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(6usize)
}

#[inline]
fn algwas_stage2_timing_enabled() -> bool {
    gwas_stage_timing_enabled(&["JX_ALGWAS_STAGE2_TIMING"])
}

#[inline]
fn algwas_stage1_ebic_gamma() -> f64 {
    std::env::var("JX_ALGWAS_STAGE1_EBIC_GAMMA")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0_f64)
        .unwrap_or(DEFAULT_STAGE1_EBIC_GAMMA)
}

#[inline]
fn algwas_stage1_site_cap(n: usize) -> usize {
    let default_cap = (((n as f64).sqrt() * 2.0_f64).floor() as usize).clamp(1usize, 100usize);
    std::env::var("JX_ALGWAS_STAGE1_SITE_CAP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default_cap)
}

#[inline]
fn algwas_stage1_pcg_max_iters() -> usize {
    std::env::var("JX_ALGWAS_STAGE1_PCG_MAX_ITERS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_STAGE1_ALASSO_PCG_MAX_ITERS)
}

#[inline]
fn algwas_stage1_ridge_lambda(n_samples: usize, k_sel: usize, trace_xxt: f64) -> f64 {
    let floor = DEFAULT_STAGE1_ALASSO_RIDGE_LAMBDA.max(1e-8_f32) as f64;
    if let Some(override_lambda) = std::env::var("JX_ALGWAS_STAGE1_RIDGE_LAMBDA")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0_f64)
    {
        return override_lambda;
    }
    if !trace_xxt.is_finite() || trace_xxt <= 0.0_f64 || k_sel == 0 {
        return floor;
    }
    if k_sel <= n_samples {
        if k_sel <= 64 {
            return floor;
        }
        // High-dimensional primal ridge with correlated LD markers becomes
        // severely ill-conditioned if regularized only by 1e-3 against
        // diagonal O(n_samples). Scale gently by 1% of mean diagonal.
        let mean_diag = trace_xxt / (k_sel as f64);
        return (0.01_f64 * mean_diag).max(floor);
    }
    (DEFAULT_STAGE1_ALASSO_RIDGE_TRACE_FRAC * trace_xxt).max(floor)
}

#[inline]
fn env_var_enabled_default(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let raw = v.trim().to_ascii_lowercase();
            !matches!(raw.as_str(), "" | "0" | "false" | "no" | "off")
        }
        Err(_) => default,
    }
}

#[inline]
fn algwas_stage1_ld_prune_r2() -> f64 {
    std::env::var("JX_ALGWAS_STAGE1_LD_R2")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0_f64)
        .unwrap_or(0.8_f64)
        .clamp(1e-6_f64, 1.0_f64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AlgwasStage1SelectCriterion {
    Ebic,
    Bic,
}

#[inline]
fn algwas_stage1_select_criterion() -> AlgwasStage1SelectCriterion {
    match std::env::var("JX_ALGWAS_STAGE1_SELECT") {
        Ok(v) => {
            let raw = v.trim().to_ascii_lowercase();
            match raw.as_str() {
                "ebic" => AlgwasStage1SelectCriterion::Ebic,
                "" | "bic" => AlgwasStage1SelectCriterion::Bic,
                _ => AlgwasStage1SelectCriterion::Bic,
            }
        }
        Err(_) => AlgwasStage1SelectCriterion::Bic,
    }
}

#[inline]
fn algwas_stage1_select_criterion_name(criterion: AlgwasStage1SelectCriterion) -> &'static str {
    match criterion {
        AlgwasStage1SelectCriterion::Ebic => "ebic",
        AlgwasStage1SelectCriterion::Bic => "bic",
    }
}

#[inline]
fn env_var_truthy(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let raw = v.trim().to_ascii_lowercase();
            !matches!(raw.as_str(), "" | "0" | "false" | "no" | "off")
        }
        Err(_) => false,
    }
}

#[inline]
fn algwas_stage2_block_rows(
    max_rows: usize,
    n_samples: usize,
    q_total: usize,
    row_stride: usize,
) -> usize {
    if max_rows <= 1 {
        return max_rows.max(1);
    }
    let target_mb = std::env::var("JX_ALGWAS_STAGE2_BLOCK_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(128usize);
    let row_bytes = n_samples
        .saturating_mul(size_of::<f64>())
        .saturating_add(
            q_total
                .saturating_mul(2usize)
                .saturating_mul(size_of::<f64>()),
        )
        .saturating_add(row_stride.saturating_mul(size_of::<f64>()))
        .saturating_add(2usize.saturating_mul(size_of::<f64>()))
        .max(1usize);
    let target_bytes = target_mb.saturating_mul(1024usize * 1024usize);
    let budget_rows = (target_bytes / row_bytes).clamp(1usize, max_rows);
    if let Some(rows) = std::env::var("JX_ALGWAS_STAGE2_BLOCK_ROWS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        return rows.min(budget_rows).max(1);
    }
    budget_rows
}

#[inline]
fn dot_f32_f64(a: &[f32], b: &[f32], pool: Option<&Arc<rayon::ThreadPool>>) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    if pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && a.len() >= ALG_LASSO_PAR_THRESHOLD
    {
        let run = || {
            a.par_iter()
                .zip(b.par_iter())
                .map(|(x, y)| (*x as f64) * (*y as f64))
                .sum()
        };
        if let Some(tp) = pool {
            return tp.install(run);
        }
        return run();
    }
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum()
}

#[inline]
fn log_choose_ln(n: usize, k: usize) -> f64 {
    if k == 0 || k >= n {
        return 0.0_f64;
    }
    let k_eff = k.min(n - k);
    libm::lgamma((n + 1) as f64)
        - libm::lgamma((k_eff + 1) as f64)
        - libm::lgamma((n - k_eff + 1) as f64)
}

#[inline]
fn algwas_stage1_tau2_from_residuals_f32(y: &[f32]) -> f64 {
    let n = y.len();
    if n <= 1 {
        return 1e-12_f64;
    }
    let mean = y.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let ss = y
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>();
    (ss / (n as f64 - 1.0_f64)).max(1e-12_f64)
}

#[inline]
fn algwas_bic_from_rss_df_tau2(n: usize, rss: f64, df: f64, tau2: f64) -> f64 {
    let tau2_use = tau2.max(1e-12_f64);
    (n as f64) * (2.0_f64 * std::f64::consts::PI * tau2_use).ln()
        + (rss.max(0.0_f64) / tau2_use)
        + df * (n as f64).ln()
}

#[inline]
fn algwas_ebic_from_bic(bic: f64, n_features: usize, nnz: usize, gamma: f64) -> f64 {
    bic + 2.0_f64 * gamma.max(0.0_f64) * log_choose_ln(n_features, nnz)
}

#[inline]
fn algwas_stage1_path_score(
    point: &AlgwasStage1PathPoint,
    criterion: AlgwasStage1SelectCriterion,
) -> f64 {
    match criterion {
        AlgwasStage1SelectCriterion::Ebic => point.ebic,
        AlgwasStage1SelectCriterion::Bic => point.bic,
    }
}

#[inline]
fn best_stage1_path_index(
    path: &[AlgwasStage1PathPoint],
    criterion: AlgwasStage1SelectCriterion,
) -> usize {
    path.iter()
        .enumerate()
        .filter(|(_, p)| p.converged && p.ols_refit_ok && algwas_stage1_path_score(p, criterion).is_finite())
        .min_by(|a, b| {
            algwas_stage1_path_score(a.1, criterion)
                .total_cmp(&algwas_stage1_path_score(b.1, criterion))
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0usize)
}

#[inline]
fn validate_finite_slice_f32(name: &str, x: &[f32]) -> Result<(), String> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(format!("{name} contains non-finite values"));
    }
    Ok(())
}

#[inline]
fn standardized_value_lut_algwas(row_flip: bool, mean_g: f32, inv_sd: f32) -> [f32; 4] {
    if row_flip {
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

#[inline]
fn packed_row_standardized_dot_full_algwas(
    row: &[u8],
    n_samples: usize,
    sample_vec: &[f32],
    value_lut: &[f32; 4],
    code4_lut: &[[u8; 4]; 256],
) -> f64 {
    let full_bytes = n_samples / 4;
    let rem = n_samples % 4;
    let mut sum = 0.0_f64;
    let mut col = 0usize;
    for &b in row.iter().take(full_bytes) {
        let codes = &code4_lut[b as usize];
        sum += (value_lut[codes[0] as usize] as f64) * (sample_vec[col] as f64);
        sum += (value_lut[codes[1] as usize] as f64) * (sample_vec[col + 1] as f64);
        sum += (value_lut[codes[2] as usize] as f64) * (sample_vec[col + 2] as f64);
        sum += (value_lut[codes[3] as usize] as f64) * (sample_vec[col + 3] as f64);
        col += 4;
    }
    if rem > 0 {
        let codes = &code4_lut[row[full_bytes] as usize];
        for lane in 0..rem {
            sum += (value_lut[codes[lane] as usize] as f64) * (sample_vec[col + lane] as f64);
        }
    }
    sum
}

#[inline]
fn packed_row_standardized_dot_selected_algwas(
    row: &[u8],
    sample_idx: &[usize],
    sample_vec: &[f32],
    value_lut: &[f32; 4],
) -> f64 {
    let mut sum = 0.0_f64;
    for (local_i, &sid) in sample_idx.iter().enumerate() {
        let code = (row[sid >> 2] >> ((sid & 3) * 2)) & 0b11;
        sum += (value_lut[code as usize] as f64) * (sample_vec[local_i] as f64);
    }
    sum
}

#[inline]
fn packed_row_standardized_sum_sumsq_dot_full_algwas(
    row: &[u8],
    n_samples: usize,
    sample_vec: &[f32],
    value_lut: &[f32; 4],
    code4_lut: &[[u8; 4]; 256],
) -> (f64, f64, f64) {
    let full_bytes = n_samples / 4;
    let rem = n_samples % 4;
    let val64 = [
        value_lut[0] as f64,
        0.0_f64,
        value_lut[2] as f64,
        value_lut[3] as f64,
    ];
    let val_sq = [
        val64[0] * val64[0],
        0.0_f64,
        val64[2] * val64[2],
        val64[3] * val64[3],
    ];
    let mut sum = 0.0_f64;
    let mut sumsq = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut col = 0usize;
    for &b in row.iter().take(full_bytes) {
        let codes = &code4_lut[b as usize];
        let c0 = codes[0] as usize;
        let c1 = codes[1] as usize;
        let c2 = codes[2] as usize;
        let c3 = codes[3] as usize;
        sum += val64[c0] + val64[c1] + val64[c2] + val64[c3];
        sumsq += val_sq[c0] + val_sq[c1] + val_sq[c2] + val_sq[c3];
        dot += val64[c0] * (sample_vec[col] as f64)
            + val64[c1] * (sample_vec[col + 1] as f64)
            + val64[c2] * (sample_vec[col + 2] as f64)
            + val64[c3] * (sample_vec[col + 3] as f64);
        col += 4;
    }
    if rem > 0 {
        let codes = &code4_lut[row[full_bytes] as usize];
        for lane in 0..rem {
            let c = codes[lane] as usize;
            let v = val64[c];
            sum += v;
            sumsq += val_sq[c];
            dot += v * (sample_vec[col + lane] as f64);
        }
    }
    (sum, sumsq, dot)
}

#[inline]
fn packed_row_standardized_sum_sumsq_dot_selected_algwas(
    row: &[u8],
    sample_idx: &[usize],
    sample_vec: &[f32],
    value_lut: &[f32; 4],
) -> (f64, f64, f64) {
    let val64 = [
        value_lut[0] as f64,
        0.0_f64,
        value_lut[2] as f64,
        value_lut[3] as f64,
    ];
    let val_sq = [
        val64[0] * val64[0],
        0.0_f64,
        val64[2] * val64[2],
        val64[3] * val64[3],
    ];
    let mut sum = 0.0_f64;
    let mut sumsq = 0.0_f64;
    let mut dot = 0.0_f64;
    for (local_i, &sid) in sample_idx.iter().enumerate() {
        let code = ((row[sid >> 2] >> ((sid & 3) * 2)) & 0b11) as usize;
        let v = val64[code];
        sum += v;
        sumsq += val_sq[code];
        dot += v * (sample_vec[local_i] as f64);
    }
    (sum, sumsq, dot)
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn current_pool_threads(pool: Option<&Arc<rayon::ThreadPool>>) -> usize {
    pool.map(|tp| tp.current_num_threads()).unwrap_or(1).max(1)
}

#[allow(dead_code)]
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
    if pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && rows.saturating_mul(cols) >= ALG_LASSO_PAR_THRESHOLD
    {
        let mut run = || {
            out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                let row = &block[r * cols..(r + 1) * cols];
                let mut acc = 0.0_f32;
                for c in 0..cols {
                    acc += row[c] * vec[c];
                }
                *dst = acc;
            });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
        return;
    }
    for r in 0..rows {
        let row = &block[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f32;
        for c in 0..cols {
            acc += row[c] * vec[c];
        }
        out[r] = acc;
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
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(vec.len(), rows);
    debug_assert_eq!(out.len(), cols);
    if pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && rows.saturating_mul(cols) >= ALG_LASSO_PAR_THRESHOLD
    {
        let chunk_rows = ALG_ROW_CHUNK.min(rows.max(1));
        let mut run = || {
            let partial = block
                .par_chunks(chunk_rows * cols)
                .zip(vec.par_chunks(chunk_rows))
                .fold(
                    || vec![0.0_f32; cols],
                    |mut acc, (block_chunk, vec_chunk)| {
                        for (r, &vr) in vec_chunk.iter().enumerate() {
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
        return;
    }
    for r in 0..rows {
        let vr = vec[r];
        let row = &block[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c] += row[c] * vr;
        }
    }
}

#[inline]
fn residualize_block_rows_in_place(
    block: &mut [f32],
    rows: usize,
    cols: usize,
    proj: &CovariateProjection,
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    if rows == 0 || cols == 0 {
        return;
    }
    if proj.is_intercept_only() {
        let mut run = || {
            block.par_chunks_mut(cols).for_each(|row| {
                let mean = row.iter().map(|&v| v as f64).sum::<f64>() * proj.inv_n;
                for v in row.iter_mut() {
                    *v -= mean as f32;
                }
            });
        };
        if pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false) {
            if let Some(tp) = pool {
                tp.install(run);
            } else {
                run();
            }
        } else {
            for row in block.chunks_mut(cols) {
                let mean = row.iter().map(|&v| v as f64).sum::<f64>() * proj.inv_n;
                for v in row.iter_mut() {
                    *v -= mean as f32;
                }
            }
        }
        return;
    }
    if !pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false) {
        let mut ztrow = vec![0.0_f64; proj.q];
        let mut coeff = vec![0.0_f64; proj.q];
        for row in block.chunks_mut(cols) {
            proj.ztv_f32(row, &mut ztrow);
            proj.apply_inv(&ztrow, &mut coeff);
            for i in 0..cols {
                let mut projv = 0.0_f64;
                let zrow = &proj.z[i * proj.q..(i + 1) * proj.q];
                for a in 0..proj.q {
                    projv += zrow[a] * coeff[a];
                }
                row[i] -= projv as f32;
            }
        }
        return;
    }
    let mut run = || {
        block.par_chunks_mut(cols).enumerate().for_each_init(
            || (vec![0.0_f64; proj.q], vec![0.0_f64; proj.q]),
            |(ztrow, coeff), (_local, row)| {
                proj.ztv_f32(row, ztrow);
                proj.apply_inv(ztrow, coeff);
                for i in 0..cols {
                    let mut projv = 0.0_f64;
                    let zrow = &proj.z[i * proj.q..(i + 1) * proj.q];
                    for a in 0..proj.q {
                        projv += zrow[a] * coeff[a];
                    }
                    row[i] -= projv as f32;
                }
            },
        );
    };
    if let Some(tp) = pool {
        tp.install(run);
    } else {
        run();
    }
}

fn residualize_dense_columns_in_place(
    x: &mut DMatrix<f64>,
    proj: &CovariateProjection,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    let n = x.nrows();
    if n != proj.n {
        return Err("dense residualization length mismatch".to_string());
    }
    let data = x.as_mut_slice();
    let mut run = || {
        data.par_chunks_mut(n).enumerate().for_each(|(_j, col)| {
            let mut ztv = vec![0.0_f64; proj.q];
            let mut coeff = vec![0.0_f64; proj.q];
            proj.ztv_f64(col, &mut ztv);
            proj.apply_inv(&ztv, &mut coeff);
            for i in 0..n {
                let zrow = &proj.z[i * proj.q..(i + 1) * proj.q];
                let mut projv = 0.0_f64;
                for a in 0..proj.q {
                    projv += zrow[a] * coeff[a];
                }
                col[i] -= projv;
            }
        });
    };
    if pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false) {
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
    } else {
        for col in data.chunks_mut(n) {
            let mut ztv = vec![0.0_f64; proj.q];
            let mut coeff = vec![0.0_f64; proj.q];
            proj.ztv_f64(col, &mut ztv);
            proj.apply_inv(&ztv, &mut coeff);
            for i in 0..n {
                let zrow = &proj.z[i * proj.q..(i + 1) * proj.q];
                let mut projv = 0.0_f64;
                for a in 0..proj.q {
                    projv += zrow[a] * coeff[a];
                }
                col[i] -= projv;
            }
        }
    }
    Ok(())
}

#[inline]
fn blas_gram_xxt_colmajor(
    x_data: &[f64],
    n: usize,
    p: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Vec<f64> {
    // `x_data` is col-major (n x p), i.e. row-major A = X^T of shape (p x n).
    // K = X X^T = A^T A (n x n, symmetric so row-major == col-major).
    let mut k_vec = vec![0.0_f64; n.saturating_mul(n)];
    if n == 0 || p == 0 {
        return k_vec;
    }
    let threads = pool.map(|pl| pl.current_num_threads()).unwrap_or(1);
    if n >= 512 && threads > 1 {
        let tile = 256usize;
        let n_tiles = n.div_ceil(tile);
        let mut pairs = Vec::with_capacity(n_tiles * (n_tiles + 1) / 2);
        for ti in 0..n_tiles {
            for tj in ti..n_tiles {
                pairs.push((ti, tj));
            }
        }
        let compute_tiles = || {
            let _blas_guard = BlasThreadGuard::enter(1);
            pairs
                .par_iter()
                .map(|&(ti, tj)| {
                    let r0 = ti * tile;
                    let rn = (n - r0).min(tile);
                    let c0 = tj * tile;
                    let cn = (n - c0).min(tile);
                    let mut buf = vec![0.0_f64; rn * cn];
                    unsafe {
                        cblas_dgemm_dispatch(
                            CBLAS_ROW_MAJOR,
                            CBLAS_TRANS,
                            CBLAS_NO_TRANS,
                            rn as CblasInt,
                            cn as CblasInt,
                            p as CblasInt,
                            1.0_f64,
                            x_data.as_ptr().add(r0),
                            n as CblasInt,
                            x_data.as_ptr().add(c0),
                            n as CblasInt,
                            0.0_f64,
                            buf.as_mut_ptr(),
                            cn as CblasInt,
                        );
                    }
                    (ti, tj, r0, rn, c0, cn, buf)
                })
                .collect::<Vec<_>>()
        };
        let tiles = if let Some(pl) = pool {
            pl.install(compute_tiles)
        } else {
            compute_tiles()
        };
        for (ti, tj, r0, rn, c0, cn, buf) in tiles {
            for dr in 0..rn {
                let src = &buf[dr * cn..(dr + 1) * cn];
                let row_off = (r0 + dr) * n + c0;
                k_vec[row_off..row_off + cn].copy_from_slice(src);
                if ti != tj {
                    for dc in 0..cn {
                        k_vec[(c0 + dc) * n + (r0 + dr)] = src[dc];
                    }
                }
            }
        }
        return k_vec;
    }
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            n as CblasInt,
            n as CblasInt,
            p as CblasInt,
            1.0_f64,
            x_data.as_ptr(),
            n as CblasInt,
            x_data.as_ptr(),
            n as CblasInt,
            0.0_f64,
            k_vec.as_mut_ptr(),
            n as CblasInt,
        );
    }
    k_vec
}

#[inline]
fn blas_gram_xtx_colmajor(
    x_data: &[f64],
    n: usize,
    p: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Vec<f64> {
    // `x_data` is col-major (n x p), i.e. row-major A = X^T of shape (p x n).
    // G = X^T X = A A^T (p x p, symmetric so row-major == col-major).
    let mut g_vec = vec![0.0_f64; p.saturating_mul(p)];
    if n == 0 || p == 0 {
        return g_vec;
    }
    let threads = pool.map(|pl| pl.current_num_threads()).unwrap_or(1);
    if p >= 512 && threads > 1 {
        let tile = 256usize;
        let n_tiles = p.div_ceil(tile);
        let mut pairs = Vec::with_capacity(n_tiles * (n_tiles + 1) / 2);
        for ti in 0..n_tiles {
            for tj in ti..n_tiles {
                pairs.push((ti, tj));
            }
        }
        let compute_tiles = || {
            let _blas_guard = BlasThreadGuard::enter(1);
            pairs
                .par_iter()
                .map(|&(ti, tj)| {
                    let r0 = ti * tile;
                    let rn = (p - r0).min(tile);
                    let c0 = tj * tile;
                    let cn = (p - c0).min(tile);
                    let mut buf = vec![0.0_f64; rn * cn];
                    unsafe {
                        cblas_dgemm_dispatch(
                            CBLAS_ROW_MAJOR,
                            CBLAS_NO_TRANS,
                            CBLAS_TRANS,
                            rn as CblasInt,
                            cn as CblasInt,
                            n as CblasInt,
                            1.0_f64,
                            x_data.as_ptr().add(r0 * n),
                            n as CblasInt,
                            x_data.as_ptr().add(c0 * n),
                            n as CblasInt,
                            0.0_f64,
                            buf.as_mut_ptr(),
                            cn as CblasInt,
                        );
                    }
                    (ti, tj, r0, rn, c0, cn, buf)
                })
                .collect::<Vec<_>>()
        };
        let tiles = if let Some(pl) = pool {
            pl.install(compute_tiles)
        } else {
            compute_tiles()
        };
        for (ti, tj, r0, rn, c0, cn, buf) in tiles {
            for dr in 0..rn {
                let src = &buf[dr * cn..(dr + 1) * cn];
                let row_off = (r0 + dr) * p + c0;
                g_vec[row_off..row_off + cn].copy_from_slice(src);
                if ti != tj {
                    for dc in 0..cn {
                        g_vec[(c0 + dc) * p + (r0 + dr)] = src[dc];
                    }
                }
            }
        }
        return g_vec;
    }
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            p as CblasInt,
            p as CblasInt,
            n as CblasInt,
            1.0_f64,
            x_data.as_ptr(),
            n as CblasInt,
            x_data.as_ptr(),
            n as CblasInt,
            0.0_f64,
            g_vec.as_mut_ptr(),
            p as CblasInt,
        );
    }
    g_vec
}

/// Accumulate `gram += X^T X` where `x_data` is col-major (`n x p`, i.e. row-major `p x n`)
/// and `gram` is symmetric (`p x p`). Uses Rayon-tiled upper-triangle DGEMM when large.
#[inline]
fn blas_gram_xtx_colmajor_accum(
    x_data: &[f64],
    n: usize,
    p: usize,
    gram: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    if n == 0 || p == 0 {
        return;
    }
    let threads = pool.map(|pl| pl.current_num_threads()).unwrap_or(1);
    if p >= 512 && threads > 1 {
        let tile = 256usize;
        let n_tiles = p.div_ceil(tile);
        let mut pairs = Vec::with_capacity(n_tiles * (n_tiles + 1) / 2);
        for ti in 0..n_tiles {
            for tj in ti..n_tiles {
                pairs.push((ti, tj));
            }
        }
        let compute_tiles = || {
            let _blas_guard = BlasThreadGuard::enter(1);
            pairs
                .par_iter()
                .map(|&(ti, tj)| {
                    let r0 = ti * tile;
                    let rn = (p - r0).min(tile);
                    let c0 = tj * tile;
                    let cn = (p - c0).min(tile);
                    let mut buf = vec![0.0_f64; rn * cn];
                    unsafe {
                        cblas_dgemm_dispatch(
                            CBLAS_ROW_MAJOR,
                            CBLAS_NO_TRANS,
                            CBLAS_TRANS,
                            rn as CblasInt,
                            cn as CblasInt,
                            n as CblasInt,
                            1.0_f64,
                            x_data.as_ptr().add(r0 * n),
                            n as CblasInt,
                            x_data.as_ptr().add(c0 * n),
                            n as CblasInt,
                            0.0_f64,
                            buf.as_mut_ptr(),
                            cn as CblasInt,
                        );
                    }
                    (ti, tj, r0, rn, c0, cn, buf)
                })
                .collect::<Vec<_>>()
        };
        let tiles = if let Some(pl) = pool {
            pl.install(compute_tiles)
        } else {
            compute_tiles()
        };
        for (ti, tj, r0, rn, c0, cn, buf) in tiles {
            for dr in 0..rn {
                let src = &buf[dr * cn..(dr + 1) * cn];
                let dst = &mut gram[(r0 + dr) * p + c0..(r0 + dr) * p + c0 + cn];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
                if ti != tj {
                    for dc in 0..cn {
                        gram[(c0 + dc) * p + (r0 + dr)] += src[dc];
                    }
                }
            }
        }
        return;
    }
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            p as CblasInt,
            p as CblasInt,
            n as CblasInt,
            1.0_f64,
            x_data.as_ptr(),
            n as CblasInt,
            x_data.as_ptr(),
            n as CblasInt,
            1.0_f64,
            gram.as_mut_ptr(),
            p as CblasInt,
        );
    }
}

#[inline]
fn blas_xtv_colmajor(
    x_data: &[f64],
    n: usize,
    p: usize,
    v: &[f64],
    out: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    // out = X^T v = A v, where A is row-major (p x n).
    if n == 0 || p == 0 {
        out.fill(0.0_f64);
        return;
    }
    let threads = pool.map(|pl| pl.current_num_threads()).unwrap_or(1);
    if n.saturating_mul(p) >= 262_144 && threads > 1 {
        let mut run = || {
            out.par_iter_mut().enumerate().for_each(|(j, dst)| {
                *dst = dot_f64(&x_data[j * n..(j + 1) * n], v);
            });
        };
        if let Some(pl) = pool {
            pl.install(run);
        } else {
            run();
        }
        return;
    }
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            p as CblasInt,
            1 as CblasInt,
            n as CblasInt,
            1.0_f64,
            x_data.as_ptr(),
            n as CblasInt,
            v.as_ptr(),
            1 as CblasInt,
            0.0_f64,
            out.as_mut_ptr(),
            1 as CblasInt,
        );
    }
}

#[inline]
fn blas_xv_colmajor(
    x_data: &[f64],
    n: usize,
    p: usize,
    v: &[f64],
    out: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    // out = X v = A^T v, where A is row-major (p x n).
    if n == 0 || p == 0 {
        out.fill(0.0_f64);
        return;
    }
    let threads = pool.map(|pl| pl.current_num_threads()).unwrap_or(1);
    if n.saturating_mul(p) >= 262_144 && threads > 1 {
        const ROW_TILE: usize = 4096;
        let mut run = || {
            out.par_chunks_mut(ROW_TILE)
                .enumerate()
                .for_each(|(bi, out_chunk)| {
                    out_chunk.fill(0.0_f64);
                    let r0 = bi * ROW_TILE;
                    let rn = out_chunk.len();
                    for j in 0..p {
                        let vj = v[j];
                        if vj != 0.0_f64 {
                            let src = &x_data[j * n + r0..j * n + r0 + rn];
                            for (d, &s) in out_chunk.iter_mut().zip(src.iter()) {
                                *d += s * vj;
                            }
                        }
                    }
                });
        };
        if let Some(pl) = pool {
            pl.install(run);
        } else {
            run();
        }
        return;
    }
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            n as CblasInt,
            1 as CblasInt,
            p as CblasInt,
            1.0_f64,
            x_data.as_ptr(),
            n as CblasInt,
            v.as_ptr(),
            1 as CblasInt,
            0.0_f64,
            out.as_mut_ptr(),
            1 as CblasInt,
        );
    }
}

fn dual_ridge_solve_alpha(
    x: &DMatrix<f64>,
    y: &[f64],
    ridge_lambda: f64,
    _max_iter: usize,
    _tol: f64,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<Vec<f64>, String> {
    let n = x.nrows();
    let p = x.ncols();
    if y.len() != n {
        return Err("dual ridge y length mismatch".to_string());
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut k_vec = blas_gram_xxt_colmajor(x.as_slice(), n, p, pool);
    if ridge_lambda != 0.0_f64 {
        for i in 0..n {
            k_vec[i * n + i] += ridge_lambda;
        }
    }
    let threads = pool.map(|pl| pl.current_num_threads()).unwrap_or(1);
    if let Ok(alpha) = dense_cholesky_solve_col_major_vec(
        &mut k_vec,
        n,
        y,
        pool.map(|pl| pl.as_ref()),
        threads,
    ) {
        return Ok(alpha);
    }
    // Rare fallback if K + lambda I is not numerically SPD: rebuild and solve via LU.
    let mut k_lu_vec = blas_gram_xxt_colmajor(x.as_slice(), n, p, pool);
    if ridge_lambda != 0.0_f64 {
        for i in 0..n {
            k_lu_vec[i * n + i] += ridge_lambda;
        }
    }
    let k_mat = DMatrix::<f64>::from_vec(n, n, k_lu_vec);
    let yv = DVector::<f64>::from_column_slice(y);
    let lu = k_mat.lu();
    if let Some(alpha) = lu.solve(&yv) {
        return Ok(alpha.as_slice().to_vec());
    }
    Err("failed to solve dense dual ridge system".to_string())
}

fn dual_ridge_beta(
    x: &DMatrix<f64>,
    y: &[f64],
    ridge_lambda: f64,
    max_iter: usize,
    tol: f64,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<Vec<f64>, String> {
    let alpha = dual_ridge_solve_alpha(x, y, ridge_lambda, max_iter, tol, pool)?;
    let mut beta = vec![0.0_f64; x.ncols()];
    blas_xtv_colmajor(x.as_slice(), x.nrows(), x.ncols(), &alpha, &mut beta, pool);
    Ok(beta)
}

fn primal_beta_from_gram(
    xtx: &mut [f64],
    dim: usize,
    xty: &[f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<Vec<f64>, String> {
    if xtx.len() != dim.saturating_mul(dim) || xty.len() != dim {
        return Err("primal beta shape mismatch".to_string());
    }
    if dim == 0 {
        return Ok(Vec::new());
    }
    let threads = pool.map(|pl| pl.current_num_threads()).unwrap_or(1);
    // Only keep an extra copy for LU fallback when dim is small (<= 32 MB);
    // large SPD ridge systems (ridge_lambda > 0) solve in-place to save RAM.
    let backup_opt = if dim <= 2048 { Some(xtx.to_vec()) } else { None };
    if let Ok(beta) = dense_cholesky_solve_col_major_vec(
        xtx,
        dim,
        xty,
        pool.map(|pl| pl.as_ref()),
        threads,
    ) {
        return Ok(beta);
    }
    if let Some(backup) = backup_opt {
        let xtx_mat = DMatrix::<f64>::from_vec(dim, dim, backup);
        let xty_vec = DVector::<f64>::from_column_slice(xty);
        let lu = xtx_mat.lu();
        if let Some(beta) = lu.solve(&xty_vec) {
            return Ok(beta.as_slice().to_vec());
        }
    }
    Err("failed to solve primal normal equations".to_string())
}

struct MemoryPrimalRidgeOp<'a> {
    x_data: &'a [f64],
    n: usize,
    p: usize,
    ridge_lambda: f64,
    scratch_n: Vec<f64>,
    pool: Option<&'a Arc<rayon::ThreadPool>>,
}

impl PcgOperator<f64> for MemoryPrimalRidgeOp<'_> {
    fn apply(&mut self, input: &[f64], output: &mut [f64]) -> Result<(), String> {
        if input.len() != self.p || output.len() != self.p {
            return Err("primal ridge PCG operator length mismatch".to_string());
        }
        blas_xv_colmajor(
            self.x_data,
            self.n,
            self.p,
            input,
            &mut self.scratch_n,
            self.pool,
        );
        blas_xtv_colmajor(
            self.x_data,
            self.n,
            self.p,
            &self.scratch_n,
            output,
            self.pool,
        );
        let ridge = self.ridge_lambda;
        if ridge != 0.0_f64 {
            for (dst, &vj) in output.iter_mut().zip(input.iter()) {
                *dst += ridge * vj;
            }
        }
        Ok(())
    }
}

struct MemoryDualRidgeOp<'a> {
    x_data: &'a [f64],
    n: usize,
    p: usize,
    ridge_lambda: f64,
    scratch_p: Vec<f64>,
    pool: Option<&'a Arc<rayon::ThreadPool>>,
}

impl PcgOperator<f64> for MemoryDualRidgeOp<'_> {
    fn apply(&mut self, input: &[f64], output: &mut [f64]) -> Result<(), String> {
        if input.len() != self.n || output.len() != self.n {
            return Err("dual ridge PCG operator length mismatch".to_string());
        }
        blas_xtv_colmajor(
            self.x_data,
            self.n,
            self.p,
            input,
            &mut self.scratch_p,
            self.pool,
        );
        blas_xv_colmajor(
            self.x_data,
            self.n,
            self.p,
            &self.scratch_p,
            output,
            self.pool,
        );
        let ridge = self.ridge_lambda;
        if ridge != 0.0_f64 {
            for (dst, &vi) in output.iter_mut().zip(input.iter()) {
                *dst += ridge * vi;
            }
        }
        Ok(())
    }
}

fn msgps_alasso_weight_beta(
    x: &DMatrix<f64>,
    y: &[f64],
    ridge_lambda: f64,
    max_iter: usize,
    tol: f64,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<Vec<f64>, String> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Ok(vec![0.0_f64; p]);
    }
    let min_dim = n.min(p);
    let direct_max_dim = algwas_stage1_ridge_direct_max_dim(algwas_stage1_target_bytes());
    if min_dim > direct_max_dim {
        let max_iter_use = max_iter.max(algwas_stage1_pcg_max_iters()).min(min_dim);
        let tol_use = if tol.is_finite() && tol > 0.0_f64 {
            tol.min(DEFAULT_STAGE1_ALASSO_PCG_TOL)
        } else {
            DEFAULT_STAGE1_ALASSO_PCG_TOL
        };
        let x_data = x.as_slice();
        if p < n {
            let mut rhs = vec![0.0_f64; p];
            blas_xtv_colmajor(x_data, n, p, y, &mut rhs, pool);
            let mut inv_diag = vec![1.0_f64; p];
            let mut compute_diag = || {
                inv_diag.par_iter_mut().enumerate().for_each(|(j, dst)| {
                    let col = &x_data[j * n..(j + 1) * n];
                    let ss = dot_f64(col, col) + ridge_lambda;
                    *dst = if ss.is_finite() && ss > 1e-12_f64 {
                        1.0_f64 / ss
                    } else {
                        1.0_f64
                    };
                });
            };
            if let Some(tp) = pool {
                tp.install(compute_diag);
            } else {
                compute_diag();
            }
            let op = MemoryPrimalRidgeOp {
                x_data,
                n,
                p,
                ridge_lambda,
                scratch_n: vec![0.0_f64; n],
                pool,
            };
            let pcg = pcg_solve(
                &rhs,
                None,
                max_iter_use,
                tol_use,
                1e-30_f64,
                op,
                DiagonalPreconditioner::new(&inv_diag),
                |_done, _total, _rel| Ok(()),
            )?;
            if !pcg.converged {
                let acceptable = pcg.rel_res.is_finite()
                    && pcg.rel_res <= DEFAULT_STAGE1_ALASSO_PCG_ACCEPT_REL_RES
                    && pcg.x.iter().all(|v| v.is_finite());
                if acceptable {
                    if algwas_stage1_timing_enabled() {
                        crate::bed2bit_gpu::emit_native_notice("info", &format!(
                            "ALGWAS primal ridge PCG accepted approximate weights: iters={} rel_res={:.3e}",
                            pcg.iters, pcg.rel_res
                        ));
                    }
                    return Ok(pcg.x);
                }
                return Err(format!(
                    "ALGWAS primal ridge PCG did not converge: iters={} rel_res={:.3e}",
                    pcg.iters, pcg.rel_res
                ));
            }
            return Ok(pcg.x);
        }
        let mut row_ss = vec![ridge_lambda; n];
        let mut compute_row_ss = || {
            const ROW_TILE: usize = 4096;
            row_ss
                .par_chunks_mut(ROW_TILE)
                .enumerate()
                .for_each(|(bi, chunk)| {
                    let r0 = bi * ROW_TILE;
                    let rn = chunk.len();
                    for j in 0..p {
                        let src = &x_data[j * n + r0..j * n + r0 + rn];
                        for (dst, &xij) in chunk.iter_mut().zip(src.iter()) {
                            *dst += xij * xij;
                        }
                    }
                });
        };
        if let Some(tp) = pool {
            tp.install(compute_row_ss);
        } else {
            compute_row_ss();
        }
        let inv_diag: Vec<f64> = row_ss
            .into_iter()
            .map(|d| {
                if d.is_finite() && d > 1e-12_f64 {
                    1.0_f64 / d
                } else {
                    1.0_f64
                }
            })
            .collect();
        let op = MemoryDualRidgeOp {
            x_data,
            n,
            p,
            ridge_lambda,
            scratch_p: vec![0.0_f64; p],
            pool,
        };
        let pcg = pcg_solve(
            y,
            None,
            max_iter_use,
            tol_use,
            1e-30_f64,
            op,
            DiagonalPreconditioner::new(&inv_diag),
            |_done, _total, _rel| Ok(()),
        )?;
        if !pcg.converged {
            let acceptable = pcg.rel_res.is_finite()
                && pcg.rel_res <= DEFAULT_STAGE1_ALASSO_PCG_ACCEPT_REL_RES
                && pcg.x.iter().all(|v| v.is_finite());
            if !acceptable {
                return Err(format!(
                    "ALGWAS dual ridge PCG did not converge: iters={} rel_res={:.3e}",
                    pcg.iters, pcg.rel_res
                ));
            }
            if algwas_stage1_timing_enabled() {
                crate::bed2bit_gpu::emit_native_notice("info", &format!(
                    "ALGWAS dual ridge PCG accepted approximate weights: iters={} rel_res={:.3e}",
                    pcg.iters, pcg.rel_res
                ));
            }
        }
        let mut beta = vec![0.0_f64; p];
        blas_xtv_colmajor(x_data, n, p, &pcg.x, &mut beta, pool);
        return Ok(beta);
    }
    if p < n {
        let mut xtx = blas_gram_xtx_colmajor(x.as_slice(), n, p, pool);
        for j in 0..p {
            xtx[j * p + j] += ridge_lambda;
        }
        let mut xty_vec = vec![0.0_f64; p];
        blas_xtv_colmajor(x.as_slice(), n, p, y, &mut xty_vec, pool);
        return primal_beta_from_gram(&mut xtx, p, &xty_vec, pool);
    }
    dual_ridge_beta(x, y, ridge_lambda, max_iter, tol, pool)
}

#[inline]
fn matvec_row_major(a: &[f64], dim: usize, rhs: &[f64], out: &mut [f64]) {
    for r in 0..dim {
        let row = &a[r * dim..(r + 1) * dim];
        out[r] = row.iter().zip(rhs.iter()).map(|(x, y)| x * y).sum();
    }
}

struct ScaledDesignSvd {
    u_basis: Vec<f64>,
    rank: usize,
}

fn scaled_design_svd(
    x_row_major: &[f64],
    n: usize,
    q: usize,
    has_intercept_col0: bool,
) -> Result<ScaledDesignSvd, String> {
    if n == 0 || q == 0 {
        return Ok(ScaledDesignSvd {
            u_basis: Vec::new(),
            rank: 0,
        });
    }
    if x_row_major.len() != n.saturating_mul(q) {
        return Err("design matrix length mismatch".to_string());
    }
    let mut means = vec![0.0_f64; q];
    let mut inv_nrms = vec![0.0_f64; q];
    let start_c = if has_intercept_col0 {
        let mut ss0 = 0.0_f64;
        for i in 0..n {
            let v = x_row_major[i * q];
            ss0 += v * v;
        }
        if ss0.is_finite() && ss0 > 0.0_f64 {
            inv_nrms[0] = 1.0_f64 / ss0.sqrt();
        }
        1usize
    } else {
        0usize
    };
    for c in start_c..q {
        let mean = if has_intercept_col0 {
            let mut sum = 0.0_f64;
            for i in 0..n {
                sum += x_row_major[i * q + c];
            }
            sum / (n as f64)
        } else {
            0.0_f64
        };
        means[c] = mean;
        let mut ss = 0.0_f64;
        for i in 0..n {
            let v = x_row_major[i * q + c] - mean;
            ss += v * v;
        }
        if ss.is_finite() && ss > 0.0_f64 {
            inv_nrms[c] = 1.0_f64 / ss.sqrt();
        }
    }
    let mut x_tilde = vec![0.0_f64; n.saturating_mul(q)];
    for i in 0..n {
        let src = &x_row_major[i * q..(i + 1) * q];
        let dst = &mut x_tilde[i * q..(i + 1) * q];
        for c in 0..q {
            dst[c] = (src[c] - means[c]) * inv_nrms[c];
        }
    }

    // Fast multi-threaded BLAS Gram + small q x q eigendecomposition when tall & well-conditioned.
    if n >= q.saturating_mul(2) && q >= 4 {
        let mut gram = vec![0.0_f64; q.saturating_mul(q)];
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                q as CblasInt,
                q as CblasInt,
                n as CblasInt,
                1.0_f64,
                x_tilde.as_ptr(),
                q as CblasInt,
                x_tilde.as_ptr(),
                q as CblasInt,
                0.0_f64,
                gram.as_mut_ptr(),
                q as CblasInt,
            );
        }
        let eig = SymmetricEigen::new(DMatrix::from_row_slice(q, q, &gram));
        let lmax = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        let lmin = eig
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if lmax.is_finite() && lmax > 0.0_f64 && lmin.is_finite() && lmin > 1e-8_f64 * lmax {
            let mut w = vec![0.0_f64; q.saturating_mul(q)];
            for k in 0..q {
                let inv_s = 1.0_f64 / eig.eigenvalues[k].sqrt();
                for r in 0..q {
                    w[r * q + k] = eig.eigenvectors[(r, k)] * inv_s;
                }
            }
            let mut u_basis = vec![0.0_f64; n.saturating_mul(q)];
            unsafe {
                cblas_dgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_NO_TRANS,
                    n as CblasInt,
                    q as CblasInt,
                    q as CblasInt,
                    1.0_f64,
                    x_tilde.as_ptr(),
                    q as CblasInt,
                    w.as_ptr(),
                    q as CblasInt,
                    0.0_f64,
                    u_basis.as_mut_ptr(),
                    q as CblasInt,
                );
            }
            if lmin <= 1e-4_f64 * lmax {
                unsafe {
                    cblas_dgemm_dispatch(
                        CBLAS_ROW_MAJOR,
                        CBLAS_TRANS,
                        CBLAS_NO_TRANS,
                        q as CblasInt,
                        q as CblasInt,
                        n as CblasInt,
                        1.0_f64,
                        u_basis.as_ptr(),
                        q as CblasInt,
                        u_basis.as_ptr(),
                        q as CblasInt,
                        0.0_f64,
                        gram.as_mut_ptr(),
                        q as CblasInt,
                    );
                }
                let eig2 = SymmetricEigen::new(DMatrix::from_row_slice(q, q, &gram));
                let lmin2 = eig2
                    .eigenvalues
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                if lmin2.is_finite() && lmin2 > 0.0_f64 {
                    for k in 0..q {
                        let inv_s = 1.0_f64 / eig2.eigenvalues[k].sqrt();
                        for r in 0..q {
                            w[r * q + k] = eig2.eigenvectors[(r, k)] * inv_s;
                        }
                    }
                    let u_prev = std::mem::replace(&mut u_basis, vec![0.0_f64; n.saturating_mul(q)]);
                    unsafe {
                        cblas_dgemm_dispatch(
                            CBLAS_ROW_MAJOR,
                            CBLAS_NO_TRANS,
                            CBLAS_NO_TRANS,
                            n as CblasInt,
                            q as CblasInt,
                            q as CblasInt,
                            1.0_f64,
                            u_prev.as_ptr(),
                            q as CblasInt,
                            w.as_ptr(),
                            q as CblasInt,
                            0.0_f64,
                            u_basis.as_mut_ptr(),
                            q as CblasInt,
                        );
                    }
                }
            }
            return Ok(ScaledDesignSvd { u_basis, rank: q });
        }
    }

    let x_mat = DMatrix::<f64>::from_row_slice(n, q, &x_tilde);
    let svd = x_mat.svd(true, false);
    let u = svd.u.ok_or_else(|| "SVD failed to produce U".to_string())?;
    let smax = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = 1e-12_f64 * smax.max(1.0_f64);
    let kept: Vec<usize> = (0..svd.singular_values.len())
        .filter(|&i| {
            let s = svd.singular_values[i];
            s.is_finite() && s > tol
        })
        .collect();
    let rank = kept.len();
    let mut u_basis = vec![0.0_f64; n.saturating_mul(rank)];
    for i in 0..n {
        for (r, &k_idx) in kept.iter().enumerate() {
            u_basis[i * rank + r] = u[(i, k_idx)];
        }
    }
    Ok(ScaledDesignSvd { u_basis, rank })
}

#[inline]
fn pinv_xtx_with_rank(xtx: &[f64], q: usize) -> Result<(Vec<f64>, usize), String> {
    if q == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut d = vec![0.0_f64; q];
    for i in 0..q {
        let diag = xtx[i * q + i];
        if diag.is_finite() && diag > 0.0_f64 {
            d[i] = 1.0_f64 / diag.sqrt();
        }
    }
    let mut a_scaled = DMatrix::<f64>::zeros(q, q);
    for i in 0..q {
        for j in 0..q {
            a_scaled[(i, j)] = d[i] * xtx[i * q + j] * d[j];
        }
    }
    let svd = a_scaled.svd(true, true);
    let u = svd.u.ok_or_else(|| "SVD failed to produce U".to_string())?;
    let vt = svd
        .v_t
        .ok_or_else(|| "SVD failed to produce V^T".to_string())?;
    let mut s_inv = DMatrix::<f64>::zeros(q, q);
    let smax = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = 1e-12_f64 * smax.max(1.0_f64);
    let mut rank = 0usize;
    for i in 0..q {
        let s = svd.singular_values[i];
        if s.is_finite() && s > cutoff {
            s_inv[(i, i)] = 1.0_f64 / s;
            rank += 1;
        }
    }
    let v = vt.transpose();
    let inv_scaled = v * s_inv * u.transpose();
    let mut out = vec![0.0_f64; q * q];
    for i in 0..q {
        for j in 0..q {
            out[i * q + j] = d[i] * inv_scaled[(i, j)] * d[j];
        }
    }
    Ok((out, rank))
}


#[inline]
fn weighted_lambda_max(xty: &[f32], weights: &[f32]) -> f32 {
    let mut out = 0.0_f32;
    for j in 0..xty.len() {
        let w = weights[j];
        if w > 0.0_f32 {
            out = out.max(xty[j].abs() / w);
        }
    }
    out
}

#[inline]
fn fill_contiguous_row_ids(buf: &mut Vec<usize>, row_start: usize, row_end: usize) {
    buf.clear();
    buf.extend(row_start..row_end);
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct F32TotalOrd(f32);

impl Eq for F32TotalOrd {}

impl PartialOrd for F32TotalOrd {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for F32TotalOrd {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[inline]
fn algwas_stage1_weight_screen_cap(n_features: usize, qtn_bound: Option<usize>) -> usize {
    if n_features == 0 {
        return 0usize;
    }
    let env_cap = std::env::var("JX_ALGWAS_STAGE1_WEIGHT_SCREEN")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_STAGE1_ALASSO_WEIGHT_SCREEN);
    let qtn_floor = qtn_bound
        .unwrap_or(DEFAULT_STAGE1_QTN_PMAX)
        .saturating_mul(8)
        .max(512usize);
    env_cap.max(qtn_floor).min(n_features)
}

#[inline]
fn algwas_stage1_initial_working_set_cap(n_features: usize) -> usize {
    if n_features == 0 {
        return 0usize;
    }
    let env_cap = std::env::var("JX_ALGWAS_STAGE1_INITIAL_WORKING_SET")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_STAGE1_ALASSO_INITIAL_WORKING_SET);
    env_cap.min(n_features)
}

#[inline]
fn algwas_stage1_strong_set_cap(n_features: usize, active_cap: usize, active_len: usize) -> usize {
    if n_features == 0 || active_len >= active_cap {
        return 0usize;
    }
    let env_cap = std::env::var("JX_ALGWAS_STAGE1_STRONG_SET")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_STAGE1_ALASSO_STRONG_SET);
    env_cap
        .min(active_cap.saturating_sub(active_len))
        .min(n_features.saturating_sub(active_len))
}

fn select_stage1_lm_screen_rows(xty: &[f32], diag_xtx: &[f32], cap: usize) -> Vec<usize> {
    if cap == 0 || xty.is_empty() || diag_xtx.len() != xty.len() {
        return Vec::new();
    }
    let mut heap = BinaryHeap::<Reverse<(F32TotalOrd, usize)>>::with_capacity(cap + 1);
    for j in 0..xty.len() {
        let diag = diag_xtx[j];
        if diag.is_finite() && diag > 0.0_f32 {
            let score = xty[j].abs() / diag.sqrt().max(1e-12_f32);
            if score.is_finite() && score > 0.0_f32 {
                let item = Reverse((F32TotalOrd(score), j));
                if heap.len() < cap {
                    heap.push(item);
                } else if let Some(peek) = heap.peek() {
                    if item.0 .0 > peek.0 .0 {
                        let _ = heap.pop();
                        heap.push(item);
                    }
                }
            }
        }
    }

    let mut out = Vec::<usize>::with_capacity(heap.len());
    while let Some(Reverse((_score, idx))) = heap.pop() {
        out.push(idx);
    }
    out.sort_unstable_by(|&a, &b| {
        let da = diag_xtx[a].max(1e-12_f32).sqrt().max(1e-12_f32);
        let db = diag_xtx[b].max(1e-12_f32).sqrt().max(1e-12_f32);
        let sa = xty[a].abs() / da;
        let sb = xty[b].abs() / db;
        sb.total_cmp(&sa)
    });
    out
}

fn select_stage1_strong_rule_rows(
    last_grad: &[f32],
    active_mask: &[bool],
    penalty_weights: &[f32],
    prev_lambda: f32,
    next_lambda: f32,
    cap: usize,
) -> Vec<usize> {
    if cap == 0
        || last_grad.is_empty()
        || active_mask.len() != last_grad.len()
        || penalty_weights.len() != last_grad.len()
        || !prev_lambda.is_finite()
        || !next_lambda.is_finite()
        || next_lambda >= prev_lambda
    {
        return Vec::new();
    }
    let strong_thr = (2.0_f32 * next_lambda - prev_lambda).max(0.0_f32);
    let mut heap = BinaryHeap::<Reverse<(F32TotalOrd, usize)>>::with_capacity(cap + 1);
    for j in 0..last_grad.len() {
        if active_mask[j] {
            continue;
        }
        let w = penalty_weights[j].max(1e-12_f32);
        let score = last_grad[j].abs() / w;
        if !score.is_finite() || score <= strong_thr {
            continue;
        }
        let item = Reverse((F32TotalOrd(score), j));
        if heap.len() < cap {
            heap.push(item);
        } else if let Some(peek) = heap.peek() {
            if item.0 .0 > peek.0 .0 {
                let _ = heap.pop();
                heap.push(item);
            }
        }
    }
    let mut out = Vec::<usize>::with_capacity(heap.len());
    while let Some(Reverse((_score, idx))) = heap.pop() {
        out.push(idx);
    }
    out.sort_unstable_by(|&a, &b| {
        let wa = penalty_weights[a].max(1e-12_f32);
        let wb = penalty_weights[b].max(1e-12_f32);
        let sa = last_grad[a].abs() / wa;
        let sb = last_grad[b].abs() / wb;
        sb.total_cmp(&sa)
    });
    out
}

#[inline]
fn algwas_stage1_candidate_pool_cap(
    n_samples: usize,
    n_features: usize,
    qtn_bound: Option<usize>,
) -> usize {
    if n_features == 0 {
        return 0usize;
    }
    let total_budget = algwas_stage1_target_bytes();
    let direct_max_dim = algwas_stage1_ridge_direct_max_dim(total_budget);
    let screen_cap = algwas_stage1_weight_screen_cap(n_features, qtn_bound);
    if n_samples > direct_max_dim {
        // Biobank-scale streaming primal Gram path: candidate columns stay 2-bit packed
        // (n_samples / 4 bytes each instead of 8 * n_samples bytes in f64) while Gram
        // is bounded by direct_max_dim x direct_max_dim.
        let packed_col_bytes = n_samples.div_ceil(4).max(1usize);
        let packed_budget = (total_budget / 2).max(16 * 1024 * 1024);
        let mem_cap = (packed_budget / packed_col_bytes)
            .min(direct_max_dim)
            .max(1usize);
        return screen_cap.min(mem_cap).min(n_features).max(1usize);
    }
    let direct_dim = n_samples.min(n_features).min(direct_max_dim);
    let gram_reserve = direct_dim
        .saturating_mul(direct_dim)
        .saturating_mul(size_of::<f64>())
        .min(total_budget / 2);
    let x_sel_budget = total_budget
        .saturating_sub(gram_reserve)
        .min(total_budget / 2)
        .max(16 * 1024 * 1024);
    let col_bytes = n_samples.saturating_mul(size_of::<f64>()).max(1usize);
    let mem_cap = (x_sel_budget / col_bytes).max(1usize);
    screen_cap.min(mem_cap).min(n_features).max(1usize)
}

#[inline]
fn algwas_stage1_two_stage_nnz_cap(n: usize, pool_cap: usize, qtn_bound: Option<usize>) -> usize {
    pool_cap
        .max(qtn_bound.unwrap_or(0usize))
        .clamp(
            DEFAULT_STAGE1_TWO_STAGE_MIN_NNZ_CAP,
            DEFAULT_STAGE1_TWO_STAGE_MAX_NNZ_CAP,
        )
        .min(n.saturating_sub(1).max(1))
        .max(1)
}

fn run_two_stage_unweighted_basil_screen(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y_resid: &[f32],
    diag_xtx: &[f32],
    xty: &[f32],
    cfg: &AlgwasConfig,
    pool_cap: usize,
) -> Result<Vec<usize>, String> {
    let n = design.n_samples();
    let p = design.n_features();
    if n == 0 || p == 0 {
        return Ok(Vec::new());
    }
    let unit_weights = vec![1.0_f32; p];
    let lambda_max = weighted_lambda_max(xty, &unit_weights);
    if !lambda_max.is_finite() || lambda_max <= 0.0_f32 {
        return Ok(Vec::new());
    }
    let steps = DEFAULT_STAGE1_TWO_STAGE_STEPS
        .min(cfg.lambda_steps.max(1))
        .max(1);
    let lambda_min_ratio = cfg.lambda_min_ratio.clamp(1e-3_f32, 1.0_f32);
    let lambda_min = (lambda_max * lambda_min_ratio).max(lambda_max * 1e-4_f32);
    let lambda_span = (lambda_min / lambda_max).clamp(1e-4_f32, 1.0_f32);
    let initial_working_cap = algwas_stage1_initial_working_set_cap(p);
    let initial_working_set = select_stage1_lm_screen_rows(xty, diag_xtx, initial_working_cap);
    let screen_nnz_cap = algwas_stage1_two_stage_nnz_cap(n, pool_cap, cfg.qtn_bound);
    let mut pre_cfg = cfg.clone();
    pre_cfg.lasso.active_cd_tol = pre_cfg.lasso.active_cd_tol.max(1e-3_f32);
    pre_cfg.lasso.active_kkt_tol = pre_cfg.lasso.active_kkt_tol.max(1e-2_f32);
    pre_cfg.lasso.max_active_outer_iter = if pre_cfg.lasso.max_active_outer_iter > 0 {
        pre_cfg.lasso.max_active_outer_iter.min(4)
    } else {
        4
    };
    pre_cfg.lasso.max_active_cd_sweeps = if pre_cfg.lasso.max_active_cd_sweeps > 0 {
        pre_cfg.lasso.max_active_cd_sweeps.min(32)
    } else {
        32
    };

    let mut warm_state: Option<AlgwasStage1WarmState> = None;
    let mut seen = vec![false; p];
    let mut max_abs_beta = vec![0.0_f32; p];
    let mut collected = Vec::<usize>::new();
    let deferred_basil = algwas_stage1_deferred_basil_enabled();
    for step in 0..steps {
        let t = if steps <= 1 {
            0.0_f32
        } else {
            step as f32 / (steps - 1) as f32
        };
        let lambda = lambda_max * lambda_span.powf(t);
        let use_seed = warm_state.is_none();
        let allow_deferred_kkt = deferred_basil && step + 1 < steps;
        let (mut beta_std, _rss, _conv, _iters, mut next_state) =
            solve_algwas_stage1_active_from_stats_with_mode(
                design,
                proj,
                y_resid,
                xty,
                diag_xtx,
                &unit_weights,
                lambda,
                &pre_cfg,
                None,
                if use_seed {
                    Some(&initial_working_set)
                } else {
                    None
                },
                warm_state.take(),
                allow_deferred_kkt,
            )?;
        let mut nnz = beta_std.iter().filter(|&&bj| bj != 0.0_f32).count();
        if allow_deferred_kkt && nnz >= screen_nnz_cap {
            let (verified_beta, _vrss, _vconv, _viters, verified_state) =
                solve_algwas_stage1_active_from_stats_with_mode(
                    design,
                    proj,
                    y_resid,
                    xty,
                    diag_xtx,
                    &unit_weights,
                    lambda,
                    &pre_cfg,
                    None,
                    None,
                    Some(next_state),
                    false,
                )?;
            beta_std = verified_beta;
            next_state = verified_state;
            nnz = beta_std.iter().filter(|&&bj| bj != 0.0_f32).count();
        }
        for (j, &bj) in beta_std.iter().enumerate() {
            if bj != 0.0_f32 {
                let ab = bj.abs();
                if ab > max_abs_beta[j] {
                    max_abs_beta[j] = ab;
                }
                if !seen[j] {
                    seen[j] = true;
                    collected.push(j);
                }
            }
        }
        warm_state = Some(next_state);
        if nnz >= screen_nnz_cap {
            break;
        }
    }
    collected.sort_unstable_by(|&a, &b| {
        max_abs_beta[b]
            .total_cmp(&max_abs_beta[a])
            .then_with(|| a.cmp(&b))
    });
    Ok(collected)
}

#[cfg_attr(not(test), allow(dead_code))]
fn compute_unified_alasso_init(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y_resid: &[f32],
    diag_xtx: &[f32],
    xty: &[f32],
    cfg: &AlgwasConfig,
    two_stage: bool,
) -> Result<AlgwasStage1AdaptiveInit, String> {
    compute_unified_alasso_init_with_pool_cap(
        design, proj, y_resid, diag_xtx, xty, cfg, two_stage, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_unified_alasso_init_with_pool_cap(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y_resid: &[f32],
    diag_xtx: &[f32],
    xty: &[f32],
    cfg: &AlgwasConfig,
    two_stage: bool,
    pool_cap_override: Option<usize>,
) -> Result<AlgwasStage1AdaptiveInit, String> {
    let n_samples = design.n_samples();
    let n_features = design.n_features();
    if y_resid.len() != n_samples {
        return Err("alasso weight residual length mismatch".to_string());
    }
    if diag_xtx.len() != n_features {
        return Err("alasso weight diag length mismatch".to_string());
    }
    if xty.len() != n_features {
        return Err("alasso weight xty length mismatch".to_string());
    }
    if n_samples == 0 || n_features == 0 {
        return Ok(AlgwasStage1AdaptiveInit {
            penalty_weights: vec![1.0_f32; n_features],
            seed_working_set: Vec::new(),
        });
    }

    let gamma = DEFAULT_STAGE1_ALASSO_GAMMA.max(1e-6_f32) as f64;
    let pool_cap = pool_cap_override
        .map(|cap| cap.clamp(1usize, n_features))
        .unwrap_or_else(|| algwas_stage1_candidate_pool_cap(n_samples, n_features, cfg.qtn_bound));

    let timing_on = algwas_stage1_timing_enabled();
    let weights_total_t0 = timing_on.then(Instant::now);
    let mut basil_secs = 0.0_f64;
    let mut pool_select_secs = 0.0_f64;
    let mut pool_decode_secs = 0.0_f64;
    let mut resid_secs = 0.0_f64;
    let mut ridge_secs = 0.0_f64;
    let mut logged_ridge_lambda = 0.0_f64;

    let mut seed_working_set = Vec::<usize>::new();
    let selected_rows: Vec<usize> = if n_features <= pool_cap {
        (0..n_features).collect()
    } else {
        let mut rows = Vec::<usize>::with_capacity(pool_cap);
        let mut seen = vec![false; n_features];
        if two_stage {
            let basil_t0 = timing_on.then(Instant::now);
            let two_stage_rows = run_two_stage_unweighted_basil_screen(
                design, proj, y_resid, diag_xtx, xty, cfg, pool_cap,
            )?;
            if let Some(t0) = basil_t0 {
                basil_secs = t0.elapsed().as_secs_f64();
            }
            for j in two_stage_rows {
                if j < n_features && !seen[j] {
                    seen[j] = true;
                    rows.push(j);
                    seed_working_set.push(j);
                    if rows.len() >= pool_cap {
                        break;
                    }
                }
            }
        }
        if rows.len() < pool_cap {
            let sel_t0 = timing_on.then(Instant::now);
            let lm_rows = select_stage1_lm_screen_rows(xty, diag_xtx, pool_cap);
            for j in lm_rows {
                if j < n_features && !seen[j] {
                    seen[j] = true;
                    rows.push(j);
                    if rows.len() >= pool_cap {
                        break;
                    }
                }
            }
            if let Some(t0) = sel_t0 {
                pool_select_secs = t0.elapsed().as_secs_f64();
            }
        }
        rows
    };

    let mut weights = vec![1.0_f32; n_features];
    let mut in_pool = vec![false; n_features];
    let mut in_pool_weights = Vec::<f32>::with_capacity(selected_rows.len());

    if !selected_rows.is_empty() {
        let k_sel = selected_rows.len();
        let total_budget = algwas_stage1_target_bytes();
        let direct_max_dim = algwas_stage1_ridge_direct_max_dim(total_budget);
        let x64_bytes = k_sel
            .saturating_mul(n_samples)
            .saturating_mul(size_of::<f64>());
        let use_streaming_primal = k_sel < n_samples
            && k_sel <= direct_max_dim
            && (x64_bytes > total_budget / 4 || n_samples >= 8192);
        let y64: Vec<f64> = y_resid.iter().map(|&v| v as f64).collect();
        let beta_sel = if use_streaming_primal {
            let stream_t0 = timing_on.then(Instant::now);
            let (mut xtx, xty_vec, trace_xxt, read_secs) =
                design.compute_streaming_primal_gram_and_xty(&selected_rows, proj, &y64)?;
            pool_decode_secs = read_secs;
            if let Some(t0) = stream_t0 {
                resid_secs = (t0.elapsed().as_secs_f64() - read_secs).max(0.0_f64);
            }
            let ridge_lambda = algwas_stage1_ridge_lambda(n_samples, k_sel, trace_xxt);
            logged_ridge_lambda = ridge_lambda;
            let ridge_t0 = timing_on.then(Instant::now);
            for j in 0..k_sel {
                xtx[j * k_sel + j] += ridge_lambda;
            }
            let beta = primal_beta_from_gram(&mut xtx, k_sel, &xty_vec, design.pool.as_ref())?;
            if let Some(t0) = ridge_t0 {
                ridge_secs = t0.elapsed().as_secs_f64();
            }
            beta
        } else {
            let decode_t0 = timing_on.then(Instant::now);
            // Sort decode order by source row so PGEN/BED reads hit sequential blocks
            // in parallel, then scatter columns back to their original `selected_rows` slots.
            let mut decode_order: Vec<(usize, usize)> = selected_rows
                .iter()
                .enumerate()
                .map(|(local, &feat_idx)| (feat_idx, local))
                .collect();
            decode_order.sort_unstable_by_key(|&(feat_idx, _)| {
                design
                    .row_indices
                    .as_ref()
                    .map(|ridx| ridx[feat_idx])
                    .unwrap_or(feat_idx)
            });
            let chunk_rows = design.block_rows.max(4096).min(k_sel).max(1);
            let mut chunk_f32 = vec![0.0_f32; chunk_rows.saturating_mul(n_samples)];
            let mut chunk_feats = Vec::<usize>::with_capacity(chunk_rows);
            let mut x64 = vec![0.0_f64; k_sel.saturating_mul(n_samples)];
            for chunk in decode_order.chunks(chunk_rows) {
                chunk_feats.clear();
                chunk_feats.extend(chunk.iter().map(|&(feat_idx, _)| feat_idx));
                let len = chunk.len().saturating_mul(n_samples);
                design.decode_rows_standardized_into(&chunk_feats, &mut chunk_f32[..len])?;
                for (ci, &(_, local)) in chunk.iter().enumerate() {
                    let src = &chunk_f32[ci * n_samples..(ci + 1) * n_samples];
                    let dst = &mut x64[local * n_samples..(local + 1) * n_samples];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s as f64;
                    }
                }
            }
            drop(chunk_f32);
            if let Some(t0) = decode_t0 {
                pool_decode_secs = t0.elapsed().as_secs_f64();
            }
            let resid_t0 = timing_on.then(Instant::now);
            let mut x_sel = DMatrix::<f64>::from_vec(n_samples, k_sel, x64);
            residualize_dense_columns_in_place(&mut x_sel, proj, design.pool.as_ref())?;
            let trace_xxt: f64 = x_sel.as_slice().iter().map(|&v| v * v).sum();
            let ridge_lambda = algwas_stage1_ridge_lambda(n_samples, k_sel, trace_xxt);
            logged_ridge_lambda = ridge_lambda;
            if let Some(t0) = resid_t0 {
                resid_secs = t0.elapsed().as_secs_f64();
            }
            let ridge_t0 = timing_on.then(Instant::now);
            let beta = msgps_alasso_weight_beta(
                &x_sel,
                &y64,
                ridge_lambda,
                cfg.lasso
                    .max_pcg_iter
                    .max(algwas_stage1_pcg_max_iters()),
                cfg.lasso.pcg_tol.max(DEFAULT_STAGE1_ALASSO_PCG_TOL),
                design.pool.as_ref(),
            )?;
            if let Some(t0) = ridge_t0 {
                ridge_secs = t0.elapsed().as_secs_f64();
            }
            beta
        };
        for (local, &idx) in selected_rows.iter().enumerate() {
            in_pool[idx] = true;
            let b_abs = beta_sel
                .get(local)
                .copied()
                .unwrap_or(0.0_f64)
                .abs()
                .max(DEFAULT_STAGE1_ALASSO_WEIGHT_FLOOR as f64);
            let w_raw = b_abs.powf(-gamma);
            let w = if w_raw.is_finite() {
                (w_raw as f32).min(DEFAULT_STAGE1_ALASSO_WEIGHT_CAP)
            } else {
                DEFAULT_STAGE1_ALASSO_WEIGHT_CAP
            };
            weights[idx] = w;
            in_pool_weights.push(w);
        }
    }

    if selected_rows.len() < n_features {
        let out_weight = if in_pool_weights.is_empty() {
            1.0_f32
        } else {
            in_pool_weights.sort_unstable_by(|a, b| a.total_cmp(b));
            let q95_idx = ((in_pool_weights.len() - 1) * 95) / 100;
            in_pool_weights[q95_idx].clamp(1.0_f32, DEFAULT_STAGE1_ALASSO_WEIGHT_CAP)
        };
        for j in 0..n_features {
            if !in_pool[j] {
                weights[j] = out_weight;
            }
        }
    }

    if let Some(t0) = weights_total_t0 {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "ALGWAS stage1 weights timing: basil={:.3}s pool_select={:.3}s pool_decode={:.3}s resid={:.3}s ridge={:.3}s k_sel={} ridge_lambda={:.3e} total={:.3}s",
            basil_secs,
            pool_select_secs,
            pool_decode_secs,
            resid_secs,
            ridge_secs,
            selected_rows.len(),
            logged_ridge_lambda,
            t0.elapsed().as_secs_f64(),
        ));
    }

    Ok(AlgwasStage1AdaptiveInit {
        penalty_weights: weights,
        seed_working_set,
    })
}

#[derive(Clone, Debug)]
struct AlgwasStage1AdaptiveInit {
    penalty_weights: Vec<f32>,
    seed_working_set: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct AlgwasStage1PathPoint {
    pub lambda: f32,
    pub bic: f64,
    pub ebic: f64,
    pub rss: f64,
    pub rss_ols: f64,
    pub ols_refit_ok: bool,
    pub nnz: usize,
    pub df: f64,
    pub converged: bool,
}

#[derive(Clone, Debug)]
pub struct AlgwasStage1Result {
    pub selected_indices: Vec<usize>,
    pub beta: Vec<f32>,
    pub lambda_best: f32,
    pub bic_best: f64,
    pub ebic_best: f64,
    pub best_step: usize,
    pub path: Vec<AlgwasStage1PathPoint>,
    pub converged: bool,
    pub alasso_selected_count: usize,
    pub greedy_fallback_triggered: bool,
    pub greedy_rescued_count: usize,
    pub selection_criterion: &'static str,
}

#[derive(Clone, Debug)]
struct AlgwasStage1Aux {
    last_kkt_grad: Option<Vec<f32>>,
    last_lambda: Option<f32>,
    ref_kkt_grad: Option<Vec<f32>>,
    ref_kkt_residual: Option<Vec<f32>>,
}

type AlgwasStage1WarmState = ActivePathState<AlgwasStage1Aux>;

#[derive(Clone, Debug)]
pub struct AlgwasConfig {
    pub lambda_steps: usize,
    pub lambda_min_ratio: f32,
    pub qtn_bound: Option<usize>,
    pub lasso: crate::lasso::LassoConfig,
}

impl Default for AlgwasConfig {
    fn default() -> Self {
        Self {
            lambda_steps: DEFAULT_STAGE1_PATH_STEPS,
            lambda_min_ratio: DEFAULT_STAGE1_LAMBDA_MIN_RATIO,
            qtn_bound: None,
            lasso: crate::lasso::LassoConfig::default(),
        }
    }
}

#[derive(Clone, Debug)]
struct CovariateProjection {
    n: usize,
    inv_n: f64,
    q: usize,
    z: Vec<f64>,
    ztz_inv: Vec<f64>,
}

impl CovariateProjection {
    fn new(x_cov: &[f64], n: usize, p_cov: usize) -> Result<Self, String> {
        if n == 0 {
            return Err("covariate projection requires n > 0".to_string());
        }
        if p_cov > 0 && x_cov.len() != n.saturating_mul(p_cov) {
            return Err(format!(
                "x_cov length mismatch: got {}, expected {}",
                x_cov.len(),
                n.saturating_mul(p_cov)
            ));
        }
        if x_cov.iter().any(|v| !v.is_finite()) {
            return Err("x_cov contains non-finite values".to_string());
        }
        let q_raw = 1usize.saturating_add(p_cov);
        if p_cov == 0 {
            if n <= 1 {
                return Err(format!(
                    "covariate projection requires n > 1 with intercept: n={n}"
                ));
            }
            return Ok(Self {
                n,
                inv_n: 1.0_f64 / n as f64,
                q: 1,
                z: vec![1.0_f64; n],
                ztz_inv: vec![1.0_f64 / n as f64],
            });
        }
        let mut z_raw = vec![0.0_f64; n * q_raw];
        for i in 0..n {
            z_raw[i * q_raw] = 1.0_f64;
            let src = &x_cov[i * p_cov..(i + 1) * p_cov];
            let dst = &mut z_raw[i * q_raw + 1..(i + 1) * q_raw];
            dst.copy_from_slice(src);
        }
        let svd = scaled_design_svd(&z_raw, n, q_raw, true)?;
        if svd.rank == 0 || n <= svd.rank {
            return Err(format!(
                "covariate projection requires n > rank with intercept: n={n}, rank={} (q={q_raw})",
                svd.rank
            ));
        }
        if svd.rank == 1 {
            return Ok(Self {
                n,
                inv_n: 1.0_f64 / n as f64,
                q: 1,
                z: vec![1.0_f64; n],
                ztz_inv: vec![1.0_f64 / n as f64],
            });
        }
        let rank = svd.rank;
        let mut ztz_inv = vec![0.0_f64; rank * rank];
        for r in 0..rank {
            ztz_inv[r * rank + r] = 1.0_f64;
        }
        Ok(Self {
            n,
            inv_n: 1.0_f64 / n as f64,
            q: rank,
            z: svd.u_basis,
            ztz_inv,
        })
    }

    #[inline]
    fn is_intercept_only(&self) -> bool {
        self.q == 1
    }

    #[inline]
    fn ztv_f32(&self, v: &[f32], out: &mut [f64]) {
        debug_assert_eq!(v.len(), self.n);
        debug_assert_eq!(out.len(), self.q);
        if self.is_intercept_only() {
            out[0] = v.iter().map(|&x| x as f64).sum::<f64>();
            return;
        }
        out.fill(0.0_f64);
        for i in 0..self.n {
            let vi = v[i] as f64;
            let row = &self.z[i * self.q..(i + 1) * self.q];
            for c in 0..self.q {
                out[c] += row[c] * vi;
            }
        }
    }

    #[inline]
    fn ztv_f64(&self, v: &[f64], out: &mut [f64]) {
        debug_assert_eq!(v.len(), self.n);
        debug_assert_eq!(out.len(), self.q);
        if self.is_intercept_only() {
            out[0] = v.iter().sum::<f64>();
            return;
        }
        out.fill(0.0_f64);
        for i in 0..self.n {
            let vi = v[i];
            let row = &self.z[i * self.q..(i + 1) * self.q];
            for c in 0..self.q {
                out[c] += row[c] * vi;
            }
        }
    }

    #[inline]
    fn apply_inv(&self, rhs: &[f64], out: &mut [f64]) {
        debug_assert_eq!(rhs.len(), self.q);
        debug_assert_eq!(out.len(), self.q);
        if self.is_intercept_only() {
            out[0] = rhs[0] * self.inv_n;
            return;
        }
        matvec_row_major(&self.ztz_inv, self.q, rhs, out);
    }

    fn residualize_y(&self, y: &[f64]) -> Result<Vec<f32>, String> {
        if y.len() != self.n {
            return Err("y length mismatch in residualization".to_string());
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err("y contains non-finite values".to_string());
        }
        if self.is_intercept_only() {
            let mean = y.iter().sum::<f64>() * self.inv_n;
            return Ok(y.iter().map(|&v| (v - mean) as f32).collect());
        }
        let mut zty = vec![0.0_f64; self.q];
        self.ztv_f64(y, &mut zty);
        let mut coeff = vec![0.0_f64; self.q];
        self.apply_inv(&zty, &mut coeff);
        let mut out = vec![0.0_f32; self.n];
        for i in 0..self.n {
            let mut proj = 0.0_f64;
            let row = &self.z[i * self.q..(i + 1) * self.q];
            for c in 0..self.q {
                proj += row[c] * coeff[c];
            }
            out[i] = (y[i] - proj) as f32;
        }
        Ok(out)
    }
}

#[inline]
fn algwas_gpu_enabled() -> bool {
    match std::env::var("JX_ALGWAS_GPU") {
        Ok(v) => {
            let s = v.trim().to_ascii_lowercase();
            !matches!(s.as_str(), "0" | "false" | "off" | "no")
        }
        Err(_) => true,
    }
}

#[inline]
fn algwas_gpu_stream_forced() -> bool {
    match std::env::var("JX_ALGWAS_GPU_STREAM") {
        Ok(v) => {
            let s = v.trim().to_ascii_lowercase();
            matches!(s.as_str(), "1" | "true" | "on" | "yes")
        }
        Err(_) => false,
    }
}

enum AlgwasPackedBackend<'a> {
    #[cfg_attr(not(test), allow(dead_code))]
    Bytes {
        data: Cow<'a, [u8]>,
        bytes_per_snp: usize,
        m_packed: usize,
    },
    Source(FarmcpuPackedSource<'a>),
}

impl<'a> AlgwasPackedBackend<'a> {
    #[inline]
    fn bytes_per_snp(&self) -> usize {
        match self {
            Self::Bytes { bytes_per_snp, .. } => *bytes_per_snp,
            Self::Source(src) => src.bytes_per_snp(),
        }
    }

    #[inline]
    fn m_packed(&self) -> usize {
        match self {
            Self::Bytes { m_packed, .. } => *m_packed,
            Self::Source(src) => src.m_packed(),
        }
    }

    #[inline]
    fn as_slice(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes { data, .. } => Some(data.as_ref()),
            Self::Source(FarmcpuPackedSource::Slice { packed_flat, .. }) => Some(*packed_flat),
            Self::Source(FarmcpuPackedSource::Stream { .. }) => None,
        }
    }

    fn open_scan_reader(&self) -> Result<Option<crate::gload::PackedBedSourceReader>, String> {
        match self {
            Self::Bytes { .. } => Ok(None),
            Self::Source(src) => src.open_scan_reader(),
        }
    }

    fn resident_packed_bed(&self) -> Option<Arc<crate::gload::ResidentPackedBed>> {
        match self {
            Self::Bytes { .. } => None,
            Self::Source(src) => src.resident_packed_bed(),
        }
    }

    fn read_rows_packed_into(
        &self,
        scan_reader: Option<&mut crate::gload::PackedBedSourceReader>,
        source_rows: &[usize],
        out: &mut [u8],
    ) -> Result<(), String> {
        match self {
            Self::Bytes {
                data,
                bytes_per_snp,
                m_packed,
            } => {
                let bps = *bytes_per_snp;
                let need = source_rows.len().saturating_mul(bps);
                if out.len() < need {
                    return Err(format!(
                        "packed row buffer too small: got {}, need {need}",
                        out.len()
                    ));
                }
                for (i, &src_row) in source_rows.iter().enumerate() {
                    if src_row >= *m_packed {
                        return Err(format!(
                            "source row {src_row} out of range (m_packed={m_packed})"
                        ));
                    }
                    out[i * bps..(i + 1) * bps]
                        .copy_from_slice(&data[src_row * bps..(src_row + 1) * bps]);
                }
                Ok(())
            }
            Self::Source(src) => src.read_rows_packed_into(scan_reader, source_rows, out),
        }
    }
}

struct AlgwasGpuCache {
    ctx: Arc<Bed2BitGpuContext>,
    mat: Option<Bed2BitPackedMatrix>,
    resident_rows: usize,
    row_ss_std: Option<Vec<f32>>,
    n_samples_full: usize,
    sample_identity: bool,
    bytes_per_snp: usize,
    count_plan: Option<Bit2SubsetCountPlan>,
}

#[allow(clippy::too_many_arguments)]
fn build_algwas_gpu_cache(
    packed_backend: &AlgwasPackedBackend<'_>,
    n_samples_full: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Option<AlgwasGpuCache> {
    if !algwas_gpu_enabled() {
        return None;
    }
    let m = row_flip.len();
    let n = sample_idx.len();
    if m < 4096 || n == 0 || n_samples_full == 0 {
        return None;
    }
    let bytes_per_snp = packed_backend.bytes_per_snp();
    let ctx = Bed2BitGpuContext::maybe_for_workload(m, n, 1)
        .ok()
        .flatten()?;
    let sample_identity = is_identity_indices(sample_idx, n_samples_full);
    let count_plan = Bit2SubsetCountPlan::new(bytes_per_snp, sample_idx);
    if !algwas_gpu_stream_forced() {
        if let Some(res_bed) = packed_backend.resident_packed_bed() {
            if let Some(packed_ref) = res_bed.packed_bed_bytes() {
                let mut lut_all = Vec::<f32>::with_capacity(m.saturating_mul(4));
                build_standardized_luts_f32(row_flip, row_mean, row_inv_sd, &mut lut_all);
                if let Some(mat) = ctx.try_create_packed_matrix_from_resident_nocopy(
                    &res_bed,
                    bytes_per_snp,
                    row_indices,
                    Some(&lut_all),
                    m,
                    n_samples_full,
                    (m as u64).saturating_mul(4).saturating_add(256 * 1024 * 1024),
                ) {
                    let row_ss_std = count_plan.as_ref().map(|plan| {
                        let mut ss_vec = vec![0.0_f32; m];
                        let mut compute_ss = || {
                            ss_vec.par_iter_mut().enumerate().for_each(|(idx, dst)| {
                                let src_row = row_indices.map_or(idx, |v| v[idx]);
                                let row = &packed_ref
                                    [src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
                                let (c0, c2, c3) = plan.count_c023(row);
                                let l0 = lut_all[idx * 4] as f64;
                                let l2 = lut_all[idx * 4 + 2] as f64;
                                let l3 = lut_all[idx * 4 + 3] as f64;
                                *dst = ((c0 as f64) * l0 * l0
                                    + (c2 as f64) * l2 * l2
                                    + (c3 as f64) * l3 * l3)
                                    as f32;
                            });
                        };
                        if let Some(tp) = pool {
                            tp.install(compute_ss);
                        } else {
                            compute_ss();
                        }
                        ss_vec
                    });
                    return Some(AlgwasGpuCache {
                        ctx,
                        mat: Some(mat),
                        resident_rows: m,
                        row_ss_std,
                        n_samples_full,
                        sample_identity,
                        bytes_per_snp,
                        count_plan,
                    });
                }
            }
        }
    }
    let target_rows = if algwas_gpu_stream_forced() {
        0
    } else if m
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

    if target_rows > 0 {
        if let Ok(mut mat) =
            ctx.create_packed_matrix_streaming(bytes_per_snp, &[], target_rows, n_samples_full)
        {
            if ctx.packed_matrix_is_device_resident(&mat) {
                let slab_rows = algwas_slab_rows(target_rows, bytes_per_snp);
                let mut packed_buf = vec![0u8; slab_rows.saturating_mul(bytes_per_snp)];
                let mut lut_buf = Vec::<f32>::with_capacity(slab_rows.saturating_mul(4));
                let mut src_rows = Vec::<usize>::with_capacity(slab_rows);
                let mut scan_reader = packed_backend.open_scan_reader().ok().flatten();
                let mut row_ss_std = count_plan.as_ref().map(|_| vec![0.0_f32; target_rows]);
                let mut ok = true;
                let mut row_start = 0usize;
                while row_start < target_rows {
                    let row_end = (row_start + slab_rows).min(target_rows);
                    let cnt = row_end - row_start;
                    src_rows.clear();
                    if let Some(ridx) = row_indices {
                        src_rows.extend_from_slice(&ridx[row_start..row_end]);
                    } else {
                        src_rows.extend(row_start..row_end);
                    }
                    let need_bytes = cnt.saturating_mul(bytes_per_snp);
                    if packed_backend
                        .read_rows_packed_into(
                            scan_reader.as_mut(),
                            &src_rows,
                            &mut packed_buf[..need_bytes],
                        )
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                    build_standardized_luts_f32(
                        &row_flip[row_start..row_end],
                        &row_mean[row_start..row_end],
                        &row_inv_sd[row_start..row_end],
                        &mut lut_buf,
                    );
                    if mat
                        .write_rows(row_start, cnt, &packed_buf[..need_bytes])
                        .is_err()
                        || mat.write_luts(row_start, cnt, &lut_buf[..cnt * 4]).is_err()
                    {
                        ok = false;
                        break;
                    }
                    if let (Some(plan), Some(ss_vec)) = (count_plan.as_ref(), row_ss_std.as_mut()) {
                        let ss_slice = &mut ss_vec[row_start..row_end];
                        let packed_slice = &packed_buf[..need_bytes];
                        let lut_slice = &lut_buf[..cnt * 4];
                        let mut compute_ss = || {
                            ss_slice.par_iter_mut().enumerate().for_each(|(l, dst)| {
                                let row = &packed_slice[l * bytes_per_snp..(l + 1) * bytes_per_snp];
                                let (c0, c2, c3) = plan.count_c023(row);
                                let l0 = lut_slice[l * 4] as f64;
                                let l2 = lut_slice[l * 4 + 2] as f64;
                                let l3 = lut_slice[l * 4 + 3] as f64;
                                *dst = ((c0 as f64) * l0 * l0
                                    + (c2 as f64) * l2 * l2
                                    + (c3 as f64) * l3 * l3) as f32;
                            });
                        };
                        if let Some(tp) = pool {
                            tp.install(compute_ss);
                        } else {
                            compute_ss();
                        }
                    }
                    row_start = row_end;
                }
                if ok {
                    return Some(AlgwasGpuCache {
                        ctx,
                        mat: Some(mat),
                        resident_rows: target_rows,
                        row_ss_std,
                        n_samples_full,
                        sample_identity,
                        bytes_per_snp,
                        count_plan,
                    });
                }
            }
        }
    }

    Some(AlgwasGpuCache {
        ctx,
        mat: None,
        resident_rows: 0,
        row_ss_std: None,
        n_samples_full,
        sample_identity,
        bytes_per_snp,
        count_plan,
    })
}

struct Stage1PrefetchedDiagXty {
    y_resid: Vec<f32>,
    diag_xtx: Vec<f32>,
    xty: Vec<f32>,
}

fn compute_row_std_norms_from_packed(
    packed_slice: &[u8],
    bytes_per_snp: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    count_plan: Option<&Bit2SubsetCountPlan>,
    pool: Option<&Arc<rayon::ThreadPool>>,
    out_norms: &mut [f32],
) {
    let mut compute = || {
        out_norms.par_iter_mut().enumerate().for_each(|(l, dst)| {
            let src_row = row_indices.map(|r| r[l]).unwrap_or(l);
            let row = &packed_slice[src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
            let lut = standardized_value_lut_algwas(row_flip[l], row_mean[l], row_inv_sd[l]);
            let ss = if let Some(plan) = count_plan {
                let (c0, c2, c3) = plan.count_c023(row);
                let l0 = lut[0] as f64;
                let l2 = lut[2] as f64;
                let l3 = lut[3] as f64;
                (c0 as f64) * l0 * l0 + (c2 as f64) * l2 * l2 + (c3 as f64) * l3 * l3
            } else {
                let mut acc = 0.0_f64;
                for &sid in sample_idx {
                    let code = (row[sid >> 2] >> ((sid & 3) * 2)) & 0b11;
                    let v = lut[code as usize] as f64;
                    acc += v * v;
                }
                acc
            };
            *dst = ss.max(0.0_f64).sqrt() as f32;
        });
    };
    if let Some(tp) = pool {
        tp.install(compute);
    } else {
        compute();
    }
}

struct AlgwasPackedDesign<'a> {
    packed_backend: AlgwasPackedBackend<'a>,
    bytes_per_snp: usize,
    n_samples_full: usize,
    n_samples_used: usize,
    n_features: usize,
    sample_idx: Vec<usize>,
    full_sample_fast: bool,
    row_flip: Vec<bool>,
    row_maf: Vec<f32>,
    row_mean: Vec<f32>,
    row_inv_sd: Vec<f32>,
    row_std_norm: Vec<f32>,
    row_indices: Option<Vec<usize>>,
    block_rows: usize,
    pool: Option<Arc<rayon::ThreadPool>>,
    gpu_cache: Option<AlgwasGpuCache>,
    prefetched_diag_xty: Option<Stage1PrefetchedDiagXty>,
}

impl<'a> AlgwasPackedDesign<'a> {
    #[inline]
    fn is_gpu_resident(&self) -> bool {
        self.gpu_cache
            .as_ref()
            .and_then(|c| c.mat.as_ref())
            .is_some()
    }

    fn into_stage2_gpu_handoff(self) -> Option<(AlgwasGpuCache, Vec<f32>)> {
        self.gpu_cache.map(|cache| (cache, self.row_inv_sd))
    }

    #[inline]
    fn standardized_row_value_lut(&self, row_idx: usize) -> [f32; 4] {
        standardized_value_lut_algwas(
            self.row_flip[row_idx],
            self.row_mean[row_idx],
            self.row_inv_sd[row_idx],
        )
    }

    #[inline]
    fn standardized_row_dot_from_bytes(
        &self,
        row: &[u8],
        row_idx: usize,
        sample_vec: &[f32],
        code4_lut: &[[u8; 4]; 256],
    ) -> f64 {
        let value_lut = self.standardized_row_value_lut(row_idx);
        if self.full_sample_fast {
            packed_row_standardized_dot_full_algwas(
                row,
                self.n_samples_used,
                sample_vec,
                &value_lut,
                code4_lut,
            )
        } else {
            packed_row_standardized_dot_selected_algwas(
                row,
                &self.sample_idx,
                sample_vec,
                &value_lut,
            )
        }
    }

    #[inline]
    fn standardized_row_sum_sumsq_dot_from_bytes(
        &self,
        row: &[u8],
        row_idx: usize,
        sample_vec: &[f32],
        code4_lut: &[[u8; 4]; 256],
    ) -> (f64, f64, f64) {
        let value_lut = self.standardized_row_value_lut(row_idx);
        if self.full_sample_fast {
            packed_row_standardized_sum_sumsq_dot_full_algwas(
                row,
                self.n_samples_used,
                sample_vec,
                &value_lut,
                code4_lut,
            )
        } else {
            packed_row_standardized_sum_sumsq_dot_selected_algwas(
                row,
                &self.sample_idx,
                sample_vec,
                &value_lut,
            )
        }
    }

    fn gpu_standardized_gemm(
        &self,
        rhs_sub: &[f32],
        k: usize,
        out: &mut [f32],
        out_row_ss: Option<&mut [f32]>,
    ) -> Result<bool, String> {
        let Some(cache) = self.gpu_cache.as_ref() else {
            return Ok(false);
        };
        let rhs = match cache.ctx.prepare_rhs_with_sample_idx_f32(
            rhs_sub,
            cache.n_samples_full,
            k,
            cache.sample_identity,
            &self.sample_idx,
        ) {
            Ok(r) => r,
            Err(_) => return Ok(false),
        };
        let m = self.n_features;
        let slab_rows = algwas_slab_rows(m, self.bytes_per_snp);
        let mut out_row_ss = out_row_ss;
        let mut stream_start_row = 0usize;
        if let Some(ref mat) = cache.mat {
            let res_m = cache.resident_rows.min(m);
            if res_m > 0 {
                let mut row_start = 0usize;
                while row_start < res_m {
                    let row_end = (row_start + slab_rows).min(res_m);
                    let cnt = row_end - row_start;
                    if cache
                        .ctx
                        .gemm_fwd_resident_slice_f32(
                            mat,
                            row_start,
                            cnt,
                            &rhs,
                            &mut out[row_start * k..row_end * k],
                        )
                        .is_err()
                    {
                        return Ok(false);
                    }
                    row_start = row_end;
                }
                if let Some(ss_dst) = out_row_ss.as_deref_mut() {
                    if let Some(ref ss_cached) = cache.row_ss_std {
                        if ss_cached.len() >= res_m {
                            ss_dst[..res_m].copy_from_slice(&ss_cached[..res_m]);
                        } else {
                            return Ok(false);
                        }
                    } else {
                        return Ok(false);
                    }
                }
                stream_start_row = res_m;
                if stream_start_row >= m {
                    return Ok(true);
                }
            }
        }

        let packed_backend = &self.packed_backend;
        let row_indices_ref = self.row_indices.as_deref();
        let bps = cache.bytes_per_snp;
        let mut lut_buf = Vec::<f32>::with_capacity(slab_rows.saturating_mul(4));
        let mut gpu_ok = true;
        let stream_res: Result<(), String> = std::thread::scope(|s| {
            let (tx, rx) =
                std::sync::mpsc::sync_channel::<Result<(usize, usize, Vec<u8>), String>>(2);
            s.spawn(move || {
                let mut scan_reader = match packed_backend.open_scan_reader() {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                let mut src_rows = Vec::<usize>::with_capacity(slab_rows);
                let mut row_start = stream_start_row;
                while row_start < m {
                    let row_end = (row_start + slab_rows).min(m);
                    let cnt = row_end - row_start;
                    src_rows.clear();
                    if let Some(ridx) = row_indices_ref {
                        src_rows.extend_from_slice(&ridx[row_start..row_end]);
                    } else {
                        src_rows.extend(row_start..row_end);
                    }
                    let need_bytes = cnt.saturating_mul(bps);
                    let mut slab_buf = vec![0u8; need_bytes];
                    if let Err(e) = packed_backend.read_rows_packed_into(
                        scan_reader.as_mut(),
                        &src_rows,
                        &mut slab_buf,
                    ) {
                        let _ = tx.send(Err(e));
                        return;
                    }
                    if tx.send(Ok((row_start, row_end, slab_buf))).is_err() {
                        return;
                    }
                    row_start = row_end;
                }
            });

            for msg in rx {
                let (row_start, row_end, slab_buf) = msg?;
                let cnt = row_end - row_start;
                let need_bytes = cnt.saturating_mul(bps);
                build_standardized_luts_f32(
                    &self.row_flip[row_start..row_end],
                    &self.row_mean[row_start..row_end],
                    &self.row_inv_sd[row_start..row_end],
                    &mut lut_buf,
                );
                if cache
                    .ctx
                    .gemm_fwd_f32(
                        &slab_buf[..need_bytes],
                        bps,
                        None,
                        &lut_buf[..cnt * 4],
                        cnt,
                        cache.n_samples_full,
                        &rhs,
                        &mut out[row_start * k..row_end * k],
                    )
                    .is_err()
                {
                    gpu_ok = false;
                    break;
                }
                if let Some(ss_dst) = out_row_ss.as_deref_mut() {
                    let Some(plan) = cache.count_plan.as_ref() else {
                        gpu_ok = false;
                        break;
                    };
                    let ss_slice = &mut ss_dst[row_start..row_end];
                    let packed_slice = &slab_buf[..need_bytes];
                    let lut_slice = &lut_buf[..cnt * 4];
                    let mut compute_ss = || {
                        ss_slice.par_iter_mut().enumerate().for_each(|(l, dst)| {
                            let row = &packed_slice[l * bps..(l + 1) * bps];
                            let (c0, c2, c3) = plan.count_c023(row);
                            let l0 = lut_slice[l * 4] as f64;
                            let l2 = lut_slice[l * 4 + 2] as f64;
                            let l3 = lut_slice[l * 4 + 3] as f64;
                            *dst = ((c0 as f64) * l0 * l0
                                + (c2 as f64) * l2 * l2
                                + (c3 as f64) * l3 * l3)
                                as f32;
                        });
                    };
                    if let Some(tp) = self.pool.as_ref() {
                        tp.install(compute_ss);
                    } else {
                        compute_ss();
                    }
                }
            }
            Ok(())
        });
        stream_res?;
        Ok(gpu_ok)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn from_parts(
        packed: Cow<'a, [u8]>,
        n_samples_full: usize,
        row_flip: Vec<bool>,
        row_maf: Vec<f32>,
        sample_idx: Vec<usize>,
        row_indices: Option<Vec<usize>>,
        threads: usize,
    ) -> Result<Self, String> {
        if n_samples_full == 0 {
            return Err("packed design requires n_samples_full > 0".to_string());
        }
        let bytes_per_snp = n_samples_full.div_ceil(4);
        if bytes_per_snp == 0 || packed.len() % bytes_per_snp != 0 {
            return Err("packed design length mismatch".to_string());
        }
        let m_packed = packed.len() / bytes_per_snp;
        Self::from_backend(
            AlgwasPackedBackend::Bytes {
                data: packed,
                bytes_per_snp,
                m_packed,
            },
            n_samples_full,
            row_flip,
            row_maf,
            sample_idx,
            row_indices,
            threads,
        )
    }

    fn from_source_with_initial_scan(
        packed_source: FarmcpuPackedSource<'a>,
        n_samples_full: usize,
        row_flip: Vec<bool>,
        row_maf: Vec<f32>,
        sample_idx: Vec<usize>,
        row_indices: Option<Vec<usize>>,
        threads: usize,
        initial_scan: Option<(&CovariateProjection, &[f32])>,
    ) -> Result<Self, String> {
        Self::from_backend_with_initial_scan(
            AlgwasPackedBackend::Source(packed_source),
            n_samples_full,
            row_flip,
            row_maf,
            sample_idx,
            row_indices,
            threads,
            initial_scan,
        )
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn from_backend(
        packed_backend: AlgwasPackedBackend<'a>,
        n_samples_full: usize,
        row_flip: Vec<bool>,
        row_maf: Vec<f32>,
        sample_idx: Vec<usize>,
        row_indices: Option<Vec<usize>>,
        threads: usize,
    ) -> Result<Self, String> {
        Self::from_backend_with_initial_scan(
            packed_backend,
            n_samples_full,
            row_flip,
            row_maf,
            sample_idx,
            row_indices,
            threads,
            None,
        )
    }

    fn from_backend_with_initial_scan(
        packed_backend: AlgwasPackedBackend<'a>,
        n_samples_full: usize,
        row_flip: Vec<bool>,
        row_maf: Vec<f32>,
        sample_idx: Vec<usize>,
        row_indices: Option<Vec<usize>>,
        threads: usize,
        initial_scan: Option<(&CovariateProjection, &[f32])>,
    ) -> Result<Self, String> {
        if n_samples_full == 0 {
            return Err("packed design requires n_samples_full > 0".to_string());
        }
        let bytes_per_snp = n_samples_full.div_ceil(4);
        if bytes_per_snp == 0 || packed_backend.bytes_per_snp() != bytes_per_snp {
            return Err("packed design length mismatch".to_string());
        }
        let m_packed = packed_backend.m_packed();
        let n_features = row_flip.len();
        if row_maf.len() != n_features {
            return Err("row_maf length mismatch".to_string());
        }
        if let Some(row_idx) = row_indices.as_ref() {
            if row_idx.len() != n_features {
                return Err("row_indices length mismatch".to_string());
            }
            if row_idx.iter().any(|&v| v >= m_packed) {
                return Err("row_indices out of range".to_string());
            }
        } else if m_packed != n_features {
            return Err("packed row count mismatch".to_string());
        }
        let timing_on = algwas_stage1_timing_enabled();
        let fb_t0 = timing_on.then(Instant::now);
        let mut read_secs = 0.0_f64;
        let mut stats_secs = 0.0_f64;
        let mut gpu_upload_secs = 0.0_f64;
        let mut ss_std_secs = 0.0_f64;
        let mut fused_diag_xty_secs = 0.0_f64;
        let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
        let (row_mean, row_inv_sd, row_std_norm, gpu_cache, prefetched_diag_xty) = if let Some(
            packed_slice,
        ) = packed_backend.as_slice()
        {
            let st_t0 = timing_on.then(Instant::now);
            let row_stats = build_row_standardization_stats(
                packed_slice,
                bytes_per_snp,
                &row_flip,
                &row_maf,
                &sample_idx,
                row_indices.as_deref(),
                DEFAULT_STANDARDIZE_EPS32,
                false,
                pool.as_ref(),
            )?;
            if let Some(t0) = st_t0 {
                stats_secs = t0.elapsed().as_secs_f64();
            }
            let up_t0 = timing_on.then(Instant::now);
            let gpu_cache = build_algwas_gpu_cache(
                &packed_backend,
                n_samples_full,
                &row_flip,
                &row_stats.row_mean,
                &row_stats.row_inv_sd,
                row_indices.as_deref(),
                &sample_idx,
                pool.as_ref(),
            );
            if let Some(t0) = up_t0 {
                gpu_upload_secs = t0.elapsed().as_secs_f64();
            }
            let mut row_std_norm = vec![0.0_f32; n_features];
            if let Some(ss_all) = gpu_cache
                .as_ref()
                .and_then(|c| c.row_ss_std.as_ref())
                .filter(|v| v.len() == n_features)
            {
                for j in 0..n_features {
                    row_std_norm[j] = (ss_all[j] as f64).max(0.0_f64).sqrt() as f32;
                }
            } else {
                let plan = Bit2SubsetCountPlan::new(bytes_per_snp, &sample_idx);
                compute_row_std_norms_from_packed(
                    packed_slice,
                    bytes_per_snp,
                    &row_flip,
                    &row_stats.row_mean,
                    &row_stats.row_inv_sd,
                    row_indices.as_deref(),
                    &sample_idx,
                    plan.as_ref(),
                    pool.as_ref(),
                    &mut row_std_norm,
                );
            }
            (
                row_stats.row_mean,
                row_stats.row_inv_sd,
                row_std_norm,
                gpu_cache,
                None,
            )
        } else {
            // Fused pipelined single-pass streaming scan: overlap disk/PGEN slab reads with
            // standardization stats, optional resident GPU upload, or (when resident=false)
            // fused diag_xtx + xty computation on the hot slab.
            let n_used = sample_idx.len();
            let gpu_ctx = if algwas_gpu_enabled() && n_features >= 4096 && n_used > 0 {
                Bed2BitGpuContext::maybe_for_workload(n_features, n_used, 1)
                    .ok()
                    .flatten()
            } else {
                None
            };
            let sample_identity = is_identity_indices(&sample_idx, n_samples_full);
            let count_plan = Bit2SubsetCountPlan::new(bytes_per_snp, &sample_idx);
            let (mut gpu_mat, mut gpu_resident_rows) = if let Some(ctx) = gpu_ctx.as_ref() {
                let nocopy_mat = if !algwas_gpu_stream_forced() {
                    packed_backend.resident_packed_bed().and_then(|res_bed| {
                        ctx.try_create_packed_matrix_from_resident_nocopy(
                            &res_bed,
                            bytes_per_snp,
                            row_indices.as_deref(),
                            None,
                            n_features,
                            n_samples_full,
                            (n_features as u64)
                                .saturating_mul(4)
                                .saturating_add(256 * 1024 * 1024),
                        )
                    })
                } else {
                    None
                };
                if let Some(mat) = nocopy_mat {
                    (Some(mat), n_features)
                } else {
                    let target_rows = if algwas_gpu_stream_forced() {
                        0
                    } else if n_features
                        .checked_mul(bytes_per_snp)
                        .map(|pb| ctx.can_hold_resident(pb, n_features))
                        .unwrap_or(false)
                    {
                        n_features
                    } else if crate::bed2bit_gpu::partial_resident_enabled() {
                        crate::bed2bit_gpu::plan_partial_resident_rows(
                            n_features,
                            512,
                            512,
                            None,
                            |cand_rows| {
                                cand_rows
                                    .checked_mul(bytes_per_snp)
                                    .map(|pb| ctx.can_hold_resident(pb, cand_rows))
                                    .unwrap_or(false)
                            },
                        )
                        .unwrap_or(0)
                    } else {
                        0
                    };
                    if target_rows > 0 {
                        match ctx.create_packed_matrix_streaming(
                            bytes_per_snp,
                            &[],
                            target_rows,
                            n_samples_full,
                        ) {
                            Ok(mat) if ctx.packed_matrix_is_device_resident(&mat) => {
                                (Some(mat), target_rows)
                            }
                            _ => (None, 0),
                        }
                    } else {
                        (None, 0)
                    }
                }
            } else {
                (None, 0)
            };
            let mut row_ss_std = if gpu_mat.is_some() && gpu_resident_rows > 0 {
                count_plan.as_ref().map(|_| vec![0.0_f32; gpu_resident_rows])
            } else {
                None
            };
            let fused_scan_target = if gpu_mat.is_none() {
                initial_scan.filter(|&(_, y_r)| y_r.len() == n_used)
            } else {
                None
            };
            let mut fused_diag_out = fused_scan_target.map(|_| vec![0.0_f32; n_features]);
            let mut fused_xty_out = fused_scan_target.map(|_| vec![0.0_f32; n_features]);
            let mut fused_gpu_rhs = if let (Some((proj, y_r)), Some(ctx), Some(_)) =
                (fused_scan_target, gpu_ctx.as_ref(), count_plan.as_ref())
            {
                let k_rhs = 1usize.saturating_add(proj.q);
                let mut rhs_sub = vec![0.0_f32; n_used.saturating_mul(k_rhs)];
                for i in 0..n_used {
                    rhs_sub[i * k_rhs] = y_r[i];
                    let zrow = &proj.z[i * proj.q..(i + 1) * proj.q];
                    for a in 0..proj.q {
                        rhs_sub[i * k_rhs + 1 + a] = zrow[a] as f32;
                    }
                }
                ctx.prepare_rhs_with_sample_idx_f32(
                    &rhs_sub,
                    n_samples_full,
                    k_rhs,
                    sample_identity,
                    &sample_idx,
                )
                .ok()
                .map(|rhs| (rhs, k_rhs))
            } else {
                None
            };
            let slab_rows = algwas_slab_rows(n_features, bytes_per_snp);
            let mut lut_buf = if gpu_mat.is_some() || fused_gpu_rhs.is_some() {
                Vec::<f32>::with_capacity(slab_rows.saturating_mul(4))
            } else {
                Vec::new()
            };
            let mut xy_xz_slab = if let Some((_, k_rhs)) = fused_gpu_rhs.as_ref() {
                vec![0.0_f32; slab_rows.saturating_mul(*k_rhs)]
            } else {
                Vec::new()
            };
            let mut row_mean = vec![0.0_f32; n_features];
            let mut row_inv_sd = vec![0.0_f32; n_features];
            let mut row_std_norm = vec![0.0_f32; n_features];
            let packed_backend_ref = &packed_backend;
            let row_indices_ref = row_indices.as_deref();
            let code4_lut = &packed_byte_lut().code4;

            let stream_res: Result<(), String> = std::thread::scope(|s| {
                let (tx, rx) =
                    std::sync::mpsc::sync_channel::<Result<(usize, usize, Vec<u8>), String>>(1);
                s.spawn(move || {
                    let mut scan_reader = match packed_backend_ref.open_scan_reader() {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            return;
                        }
                    };
                    let mut src_rows = Vec::<usize>::with_capacity(slab_rows);
                    let mut row_start = 0usize;
                    while row_start < n_features {
                        let row_end = (row_start + slab_rows).min(n_features);
                        let cnt = row_end - row_start;
                        src_rows.clear();
                        if let Some(ridx) = row_indices_ref {
                            src_rows.extend_from_slice(&ridx[row_start..row_end]);
                        } else {
                            src_rows.extend(row_start..row_end);
                        }
                        let need_bytes = cnt.saturating_mul(bytes_per_snp);
                        let mut slab_buf = vec![0u8; need_bytes];
                        if let Err(e) = packed_backend_ref.read_rows_packed_into(
                            scan_reader.as_mut(),
                            &src_rows,
                            &mut slab_buf,
                        ) {
                            let _ = tx.send(Err(e));
                            return;
                        }
                        if tx.send(Ok((row_start, row_end, slab_buf))).is_err() {
                            return;
                        }
                        row_start = row_end;
                    }
                });

                loop {
                    let r_t0 = timing_on.then(Instant::now);
                    let msg = match rx.recv() {
                        Ok(m) => m,
                        Err(_) => break,
                    };
                    if let Some(t0) = r_t0 {
                        read_secs += t0.elapsed().as_secs_f64();
                    }
                    let (row_start, row_end, slab_buf) = msg?;
                    let cnt = row_end - row_start;
                    let need_bytes = cnt.saturating_mul(bytes_per_snp);
                    let s_t0 = timing_on.then(Instant::now);
                    let row_stats = build_row_standardization_stats(
                        &slab_buf[..need_bytes],
                        bytes_per_snp,
                        &row_flip[row_start..row_end],
                        &row_maf[row_start..row_end],
                        &sample_idx,
                        None,
                        DEFAULT_STANDARDIZE_EPS32,
                        false,
                        pool.as_ref(),
                    )?;
                    row_mean[row_start..row_end].copy_from_slice(&row_stats.row_mean);
                    row_inv_sd[row_start..row_end].copy_from_slice(&row_stats.row_inv_sd);
                    if let Some(t0) = s_t0 {
                        stats_secs += t0.elapsed().as_secs_f64();
                    }
                    let mut norms_filled = false;
                    if let Some(mat) = gpu_mat.as_mut() {
                        let upload_cnt = gpu_resident_rows.saturating_sub(row_start).min(cnt);
                        if upload_cnt > 0 {
                            let upload_end = row_start + upload_cnt;
                            let upload_bytes = upload_cnt.saturating_mul(bytes_per_snp);
                            let u_t0 = timing_on.then(Instant::now);
                            build_standardized_luts_f32(
                                &row_flip[row_start..upload_end],
                                &row_mean[row_start..upload_end],
                                &row_inv_sd[row_start..upload_end],
                                &mut lut_buf,
                            );
                            let upload_ok = (mat.is_nocopy_pinned()
                                || mat
                                    .write_rows(row_start, upload_cnt, &slab_buf[..upload_bytes])
                                    .is_ok())
                                && mat
                                    .write_luts(row_start, upload_cnt, &lut_buf[..upload_cnt * 4])
                                    .is_ok();
                            if let Some(t0) = u_t0 {
                                gpu_upload_secs += t0.elapsed().as_secs_f64();
                            }
                            if !upload_ok {
                                gpu_mat = None;
                                gpu_resident_rows = 0;
                                row_ss_std = None;
                            } else if let (Some(plan), Some(ss_vec)) =
                                (count_plan.as_ref(), row_ss_std.as_mut())
                            {
                                let ss_t0 = timing_on.then(Instant::now);
                                let ss_slice = &mut ss_vec[row_start..upload_end];
                                let norm_slice = &mut row_std_norm[row_start..upload_end];
                                let packed_slice = &slab_buf[..upload_bytes];
                                let lut_slice = &lut_buf[..upload_cnt * 4];
                                let mut compute_ss = || {
                                    ss_slice
                                        .par_iter_mut()
                                        .zip(norm_slice.par_iter_mut())
                                        .enumerate()
                                        .for_each(|(l, (dst, norm_dst))| {
                                            let row = &packed_slice
                                                [l * bytes_per_snp..(l + 1) * bytes_per_snp];
                                            let (c0, c2, c3) = plan.count_c023(row);
                                            let l0 = lut_slice[l * 4] as f64;
                                            let l2 = lut_slice[l * 4 + 2] as f64;
                                            let l3 = lut_slice[l * 4 + 3] as f64;
                                            let ss_f64 = (c0 as f64) * l0 * l0
                                                + (c2 as f64) * l2 * l2
                                                + (c3 as f64) * l3 * l3;
                                            *dst = ss_f64 as f32;
                                            *norm_dst = ss_f64.max(0.0_f64).sqrt() as f32;
                                        });
                                };
                                if let Some(tp) = pool.as_ref() {
                                    tp.install(compute_ss);
                                } else {
                                    compute_ss();
                                }
                                if upload_cnt == cnt {
                                    norms_filled = true;
                                }
                                if let Some(t0) = ss_t0 {
                                    ss_std_secs += t0.elapsed().as_secs_f64();
                                }
                            }
                        }
                    } else if let (Some((proj, y_r)), Some(diag_all), Some(xty_all)) = (
                        fused_scan_target,
                        fused_diag_out.as_mut(),
                        fused_xty_out.as_mut(),
                    ) {
                        let fd_t0 = timing_on.then(Instant::now);
                        let diag_slice = &mut diag_all[row_start..row_end];
                        let xty_slice = &mut xty_all[row_start..row_end];
                        let norm_slice = &mut row_std_norm[row_start..row_end];
                        let mut done_on_gpu = false;
                        let mut disable_fused_gpu = false;
                        if let (Some(ctx), Some((ref rhs, k_rhs)), Some(plan)) = (
                            gpu_ctx.as_ref(),
                            fused_gpu_rhs.as_ref(),
                            count_plan.as_ref(),
                        ) {
                            let k_rhs = *k_rhs;
                            let need_out = cnt.saturating_mul(k_rhs);
                            if xy_xz_slab.len() < need_out {
                                xy_xz_slab.resize(need_out, 0.0_f32);
                            }
                            build_standardized_luts_f32(
                                &row_flip[row_start..row_end],
                                &row_mean[row_start..row_end],
                                &row_inv_sd[row_start..row_end],
                                &mut lut_buf,
                            );
                            if ctx
                                .gemm_fwd_f32(
                                    &slab_buf[..need_bytes],
                                    bytes_per_snp,
                                    None,
                                    &lut_buf[..cnt * 4],
                                    cnt,
                                    n_samples_full,
                                    rhs,
                                    &mut xy_xz_slab[..need_out],
                                )
                                .is_ok()
                            {
                                let packed_slice = &slab_buf[..need_bytes];
                                let lut_slice = &lut_buf[..cnt * 4];
                                let xy_xz_ro = &xy_xz_slab[..need_out];
                                let mut finish = || {
                                    diag_slice
                                        .par_iter_mut()
                                        .zip(xty_slice.par_iter_mut())
                                        .zip(norm_slice.par_iter_mut())
                                        .enumerate()
                                        .for_each_init(
                                            || (vec![0.0_f64; proj.q], vec![0.0_f64; proj.q]),
                                            |(ztrow, coeff), (l, ((diag_dst, xty_dst), norm_dst))| {
                                                let base = l * k_rhs;
                                                *xty_dst = xy_xz_ro[base];
                                                for a in 0..proj.q {
                                                    ztrow[a] = xy_xz_ro[base + 1 + a] as f64;
                                                }
                                                proj.apply_inv(ztrow, coeff);
                                                let mut proj_norm = 0.0_f64;
                                                for a in 0..proj.q {
                                                    proj_norm += ztrow[a] * coeff[a];
                                                }
                                                let row = &packed_slice
                                                    [l * bytes_per_snp..(l + 1) * bytes_per_snp];
                                                let (c0, c2, c3) = plan.count_c023(row);
                                                let l0 = lut_slice[l * 4] as f64;
                                                let l2 = lut_slice[l * 4 + 2] as f64;
                                                let l3 = lut_slice[l * 4 + 3] as f64;
                                                let ss_f64 = (c0 as f64) * l0 * l0
                                                    + (c2 as f64) * l2 * l2
                                                    + (c3 as f64) * l3 * l3;
                                                let ss_val_f32 = ss_f64 as f32;
                                                *diag_dst = (ss_val_f32 as f64 - proj_norm)
                                                    .max(1e-12_f64)
                                                    as f32;
                                                *norm_dst = ss_f64.max(0.0_f64).sqrt() as f32;
                                            },
                                        );
                                };
                                if let Some(tp) = pool.as_ref() {
                                    tp.install(finish);
                                } else {
                                    finish();
                                }
                                done_on_gpu = true;
                                norms_filled = true;
                            } else {
                                disable_fused_gpu = true;
                            }
                        }
                        if disable_fused_gpu {
                            fused_gpu_rhs = None;
                        }
                        if !done_on_gpu {
                            let packed_slice = &slab_buf[..need_bytes];
                            let flip_slice = &row_flip[row_start..row_end];
                            let mean_slice = &row_mean[row_start..row_end];
                            let inv_sd_slice = &row_inv_sd[row_start..row_end];
                            let sample_idx_ref = sample_idx.as_slice();
                            if proj.is_intercept_only() {
                                let mut run_cpu = || {
                                    diag_slice
                                        .par_iter_mut()
                                        .zip(xty_slice.par_iter_mut())
                                        .zip(norm_slice.par_iter_mut())
                                        .enumerate()
                                        .for_each(|(l, ((diag_dst, xty_dst), norm_dst))| {
                                            let row = &packed_slice
                                                [l * bytes_per_snp..(l + 1) * bytes_per_snp];
                                            let value_lut = standardized_value_lut_algwas(
                                                flip_slice[l],
                                                mean_slice[l],
                                                inv_sd_slice[l],
                                            );
                                            let (row_sum, row_ss, dot_y) = if sample_identity {
                                                packed_row_standardized_sum_sumsq_dot_full_algwas(
                                                    row, n_used, y_r, &value_lut, code4_lut,
                                                )
                                            } else {
                                                packed_row_standardized_sum_sumsq_dot_selected_algwas(
                                                    row,
                                                    sample_idx_ref,
                                                    y_r,
                                                    &value_lut,
                                                )
                                            };
                                            *diag_dst = (row_ss - row_sum * row_sum * proj.inv_n)
                                                .max(1e-12_f64)
                                                as f32;
                                            *xty_dst = dot_y as f32;
                                            *norm_dst = row_ss.max(0.0_f64).sqrt() as f32;
                                        });
                                };
                                if let Some(tp) = pool.as_ref() {
                                    tp.install(run_cpu);
                                } else {
                                    run_cpu();
                                }
                            } else {
                                let mut run_cpu_cov = || {
                                    diag_slice
                                        .par_iter_mut()
                                        .zip(xty_slice.par_iter_mut())
                                        .zip(norm_slice.par_iter_mut())
                                        .enumerate()
                                        .for_each_init(
                                            || {
                                                (
                                                    vec![0.0_f32; n_used],
                                                    vec![0.0_f64; proj.q],
                                                    vec![0.0_f64; proj.q],
                                                )
                                            },
                                            |(row_buf, ztrow, coeff), (l, ((diag_dst, xty_dst), norm_dst))| {
                                                let row = &packed_slice
                                                    [l * bytes_per_snp..(l + 1) * bytes_per_snp];
                                                let value_lut = standardized_value_lut_algwas(
                                                    flip_slice[l],
                                                    mean_slice[l],
                                                    inv_sd_slice[l],
                                                );
                                                if sample_identity {
                                                    for s in 0..n_used {
                                                        let code =
                                                            (row[s >> 2] >> ((s & 3) * 2)) & 0b11;
                                                        row_buf[s] = value_lut[code as usize];
                                                    }
                                                } else {
                                                    for (s, &sidx) in
                                                        sample_idx_ref.iter().enumerate()
                                                    {
                                                        let code = (row[sidx >> 2]
                                                            >> ((sidx & 3) * 2))
                                                            & 0b11;
                                                        row_buf[s] = value_lut[code as usize];
                                                    }
                                                }
                                                proj.ztv_f32(row_buf, ztrow);
                                                proj.apply_inv(ztrow, coeff);
                                                let mut proj_norm = 0.0_f64;
                                                for a in 0..proj.q {
                                                    proj_norm += ztrow[a] * coeff[a];
                                                }
                                                let mut ss = 0.0_f64;
                                                let mut dot_y = 0.0_f64;
                                                for (&gv, &yv) in row_buf.iter().zip(y_r.iter()) {
                                                    let gf = gv as f64;
                                                    ss += gf * gf;
                                                    dot_y += gf * (yv as f64);
                                                }
                                                *diag_dst =
                                                    (ss - proj_norm).max(1e-12_f64) as f32;
                                                *xty_dst = dot_y as f32;
                                                *norm_dst = ss.max(0.0_f64).sqrt() as f32;
                                            },
                                        );
                                };
                                if let Some(tp) = pool.as_ref() {
                                    tp.install(run_cpu_cov);
                                } else {
                                    run_cpu_cov();
                                }
                            }
                            norms_filled = true;
                        }
                        if let Some(t0) = fd_t0 {
                            fused_diag_xty_secs += t0.elapsed().as_secs_f64();
                        }
                    }
                    if !norms_filled {
                        compute_row_std_norms_from_packed(
                            &slab_buf[..need_bytes],
                            bytes_per_snp,
                            &row_flip[row_start..row_end],
                            &row_mean[row_start..row_end],
                            &row_inv_sd[row_start..row_end],
                            None,
                            &sample_idx,
                            count_plan.as_ref(),
                            pool.as_ref(),
                            &mut row_std_norm[row_start..row_end],
                        );
                    }
                }
                Ok(())
            });
            stream_res?;
            let prefetched = match (fused_scan_target, fused_diag_out, fused_xty_out) {
                (Some((_, y_r)), Some(diag_xtx), Some(xty)) => Some(Stage1PrefetchedDiagXty {
                    y_resid: y_r.to_vec(),
                    diag_xtx,
                    xty,
                }),
                _ => None,
            };
            let gpu_cache = gpu_ctx.map(|ctx| AlgwasGpuCache {
                ctx,
                resident_rows: if gpu_mat.is_some() { gpu_resident_rows } else { 0 },
                mat: gpu_mat,
                row_ss_std,
                n_samples_full,
                sample_identity,
                bytes_per_snp,
                count_plan,
            });
            (row_mean, row_inv_sd, row_std_norm, gpu_cache, prefetched)
        };
        if let Some(t0) = fb_t0 {
            let resident = gpu_cache.as_ref().and_then(|c| c.mat.as_ref()).is_some();
            crate::bed2bit_gpu::emit_native_notice("info", &format!(
                "ALGWAS stage1 from_backend timing: read_wait={:.3}s stats={:.3}s gpu_upload={:.3}s ss_std={:.3}s fused_diag_xty={:.3}s total={:.3}s resident={} prefetched={}",
                read_secs,
                stats_secs,
                gpu_upload_secs,
                ss_std_secs,
                fused_diag_xty_secs,
                t0.elapsed().as_secs_f64(),
                resident,
                prefetched_diag_xty.is_some(),
            ));
        }
        let n_samples_used = sample_idx.len();
        let sample_idx_len = n_samples_used;
        let full_sample_fast = is_identity_indices(&sample_idx, n_samples_full);
        let base_rows = DEFAULT_STAGE1_BLOCK_ROWS;
        Ok(Self {
            packed_backend,
            bytes_per_snp,
            n_samples_full,
            n_samples_used,
            n_features,
            sample_idx,
            full_sample_fast,
            row_flip,
            row_maf,
            row_mean,
            row_inv_sd,
            row_std_norm,
            row_indices,
            block_rows: adaptive_grm_block_rows(
                base_rows,
                n_features,
                sample_idx_len,
                0usize,
                threads,
            )
            .max(1),
            pool,
            gpu_cache,
            prefetched_diag_xty,
        })
    }

    #[inline]
    fn n_features(&self) -> usize {
        self.n_features
    }

    #[inline]
    fn n_samples(&self) -> usize {
        self.n_samples_used
    }

    fn decode_rows_raw_into_f64(&self, rows: &[usize], out: &mut [f64]) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        if out.len() != rows.len() * self.n_samples_used {
            return Err("raw decode output length mismatch".to_string());
        }
        let n = self.n_samples_used;
        let full_sample_fast = self.full_sample_fast;
        let sample_idx = &self.sample_idx;
        let bytes_per_snp = self.bytes_per_snp;
        let row_flip = &self.row_flip;
        let row_maf = &self.row_maf;
        let row_indices = self.row_indices.as_ref();
        let code4_lut = &packed_byte_lut().code4;

        let mut packed_owned = Vec::<u8>::new();
        let packed_is_slice = self.packed_backend.as_slice().is_some();
        if !packed_is_slice {
            let mut src_rows = Vec::with_capacity(rows.len());
            for &row_idx_local in rows {
                if row_idx_local >= self.n_features {
                    return Err(format!("selected row index out of range: {row_idx_local}"));
                }
                src_rows.push(
                    row_indices
                        .map(|idx| idx[row_idx_local])
                        .unwrap_or(row_idx_local),
                );
            }
            packed_owned.resize(rows.len().saturating_mul(bytes_per_snp), 0u8);
            self.packed_backend
                .read_rows_packed_into(None, &src_rows, &mut packed_owned)?;
        }
        let packed_slice: &[u8] = self
            .packed_backend
            .as_slice()
            .unwrap_or(packed_owned.as_slice());

        let decode_one = |local_row: usize, out_row: &mut [f64]| -> Result<(), String> {
            let row_idx_local = rows[local_row];
            if row_idx_local >= self.n_features {
                return Err(format!("selected row index out of range: {row_idx_local}"));
            }
            let row = if packed_is_slice {
                let row_idx_packed = row_indices
                    .map(|idx| idx[row_idx_local])
                    .unwrap_or(row_idx_local);
                &packed_slice[row_idx_packed * bytes_per_snp..(row_idx_packed + 1) * bytes_per_snp]
            } else {
                &packed_slice[local_row * bytes_per_snp..(local_row + 1) * bytes_per_snp]
            };
            let flip = row_flip[row_idx_local];
            let fallback_mean = (2.0_f64 * row_maf[row_idx_local] as f64).clamp(0.0_f64, 2.0_f64);
            let mut sum = 0.0_f64;
            let mut n_obs = 0usize;
            if full_sample_fast {
                let value_lut: [f64; 4] = if flip {
                    [2.0_f64, -9.0_f64, 1.0_f64, 0.0_f64]
                } else {
                    [0.0_f64, -9.0_f64, 1.0_f64, 2.0_f64]
                };
                decode_row_centered_full_lut_f64(
                    row,
                    self.n_samples_full,
                    code4_lut,
                    &value_lut,
                    out_row,
                );
                for v in out_row.iter_mut().take(n) {
                    if *v >= 0.0_f64 {
                        sum += *v;
                        n_obs += 1;
                    } else {
                        *v = f64::NAN;
                    }
                }
            } else {
                for (i, &sidx) in sample_idx.iter().enumerate() {
                    let b = row[sidx >> 2];
                    let code = (b >> ((sidx & 3) * 2)) & 0b11;
                    let maybe = decode_plink_bed_hardcall(code);
                    if let Some(mut gv) = maybe {
                        if flip {
                            gv = 2.0_f64 - gv;
                        }
                        out_row[i] = gv;
                        sum += gv;
                        n_obs += 1;
                    } else {
                        out_row[i] = f64::NAN;
                    }
                }
            }
            let mean = if n_obs > 0 {
                sum / n_obs as f64
            } else {
                fallback_mean
            };
            for v in out_row.iter_mut() {
                if !v.is_finite() {
                    *v = mean;
                }
            }
            Ok(())
        };
        if current_pool_threads(self.pool.as_ref()) > 1 {
            if let Some(tp) = self.pool.as_ref() {
                tp.install(|| {
                    out.par_chunks_mut(n)
                        .enumerate()
                        .try_for_each(|(local_row, out_row)| decode_one(local_row, out_row))
                })?;
            } else {
                for (local_row, out_row) in out.chunks_mut(n).enumerate() {
                    decode_one(local_row, out_row)?;
                }
            }
        } else {
            for (local_row, out_row) in out.chunks_mut(n).enumerate() {
                decode_one(local_row, out_row)?;
            }
        }
        Ok(())
    }

    fn decode_rows_standardized_into(&self, rows: &[usize], out: &mut [f32]) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        if out.len() != rows.len() * self.n_samples_used {
            return Err("decode output length mismatch".to_string());
        }
        let mut sel_flip = Vec::with_capacity(rows.len());
        let mut sel_mean = Vec::with_capacity(rows.len());
        let mut sel_inv_sd = Vec::with_capacity(rows.len());
        let mut packed_rows = Vec::with_capacity(rows.len());
        for &idx in rows {
            if idx >= self.n_features {
                return Err(format!("selected row index out of range: {idx}"));
            }
            sel_flip.push(self.row_flip[idx]);
            sel_mean.push(self.row_mean[idx]);
            sel_inv_sd.push(self.row_inv_sd[idx]);
            packed_rows.push(self.row_indices.as_ref().map(|v| v[idx]).unwrap_or(idx));
        }
        let code4_lut = &packed_byte_lut().code4;
        if let Some(packed_slice) = self.packed_backend.as_slice() {
            decode_standardized_packed_block_rows_f32(
                packed_slice,
                self.bytes_per_snp,
                self.n_samples_full,
                &sel_flip,
                &sel_mean,
                &sel_inv_sd,
                &self.sample_idx,
                self.full_sample_fast,
                Some(&packed_rows),
                0,
                out,
                code4_lut,
                self.pool.as_ref(),
            )?;
        } else {
            let mut packed_buf = vec![0u8; rows.len().saturating_mul(self.bytes_per_snp)];
            self.packed_backend
                .read_rows_packed_into(None, &packed_rows, &mut packed_buf)?;
            decode_standardized_packed_block_rows_f32(
                &packed_buf,
                self.bytes_per_snp,
                self.n_samples_full,
                &sel_flip,
                &sel_mean,
                &sel_inv_sd,
                &self.sample_idx,
                self.full_sample_fast,
                None,
                0,
                out,
                code4_lut,
                self.pool.as_ref(),
            )?;
        }
        Ok(())
    }

    /// GPU/NPU-accelerated panel-by-panel lower-triangle primal Gram `G = X^T X` (`k_sel x k_sel`)
    /// directly from 2-bit packed genotypes via `Bed2BitGpuContext::gemm_fwd_resident_slice_f32`.
    /// Works across CUDA, Ascend NPU, and Metal; returns `None` to fall back to CPU streaming.
    fn try_gpu_primal_gram_and_xty(
        &self,
        packed_ro: &[u8],
        local_to_packed_pos: &[usize],
        luts: &[[f64; 4]],
        proj: &CovariateProjection,
        y_resid: &[f64],
    ) -> Option<(Vec<f64>, Vec<f64>, f64)> {
        let k_sel = local_to_packed_pos.len();
        let n = self.n_samples_used;
        let bps = self.bytes_per_snp;
        if k_sel == 0 || n == 0 || bps == 0 {
            return None;
        }
        let ctx = if let Some(ref cache) = self.gpu_cache {
            Arc::clone(&cache.ctx)
        } else if algwas_gpu_enabled() && k_sel >= 512 {
            Bed2BitGpuContext::maybe_for_workload(k_sel, n, 256)
                .ok()
                .flatten()?
        } else {
            return None;
        };
        let packed_bytes = k_sel.saturating_mul(bps);
        if !ctx.can_hold_resident(packed_bytes, k_sel) {
            return None;
        }
        let ridx_u32: Vec<u32> = local_to_packed_pos
            .iter()
            .map(|&p| u32::try_from(p).ok())
            .collect::<Option<Vec<u32>>>()?;
        let mut lut4_f32 = Vec::<f32>::with_capacity(k_sel.saturating_mul(4));
        for lut in luts {
            lut4_f32.push(lut[0] as f32);
            lut4_f32.push(lut[1] as f32);
            lut4_f32.push(lut[2] as f32);
            lut4_f32.push(lut[3] as f32);
        }
        let mat = ctx
            .create_packed_matrix(
                packed_ro,
                bps,
                Some(&ridx_u32),
                &lut4_f32,
                k_sel,
                self.n_samples_full,
            )
            .ok()?;

        let sample_identity = is_identity_indices(&self.sample_idx, self.n_samples_full);
        let q = proj.q;
        let full_fast = self.full_sample_fast;
        let sample_idx = &self.sample_idx;
        let pool = self.pool.as_ref();

        // Compute xty = X_raw^T y_resid (and col_sums when q == 1) in full f64 precision
        // in parallel directly from 2-bit packed bytes.
        let mut xty = vec![0.0_f64; k_sel];
        let mut col_sums = if q == 1 { vec![0.0_f64; k_sel] } else { Vec::new() };
        if q == 1 {
            let mut run_xty = || {
                xty.par_iter_mut()
                    .zip(col_sums.par_iter_mut())
                    .enumerate()
                    .for_each(|(local, (xty_dst, sum_dst))| {
                        let pos = local_to_packed_pos[local];
                        let row = &packed_ro[pos * bps..(pos + 1) * bps];
                        let lut = luts[local];
                        let mut sy = 0.0_f64;
                        let mut cs = 0.0_f64;
                        if full_fast {
                            for s in 0..n {
                                let code = (row[s >> 2] >> ((s & 3) * 2)) & 0b11;
                                let v = lut[code as usize];
                                sy += v * y_resid[s];
                                cs += v;
                            }
                        } else {
                            for (s, &sidx) in sample_idx.iter().enumerate() {
                                let code = (row[sidx >> 2] >> ((sidx & 3) * 2)) & 0b11;
                                let v = lut[code as usize];
                                sy += v * y_resid[s];
                                cs += v;
                            }
                        }
                        *xty_dst = sy;
                        *sum_dst = cs;
                    });
            };
            if let Some(pl) = pool {
                pl.install(run_xty);
            } else {
                run_xty();
            }
        } else {
            let mut run_xty = || {
                xty.par_iter_mut().enumerate().for_each(|(local, xty_dst)| {
                    let pos = local_to_packed_pos[local];
                    let row = &packed_ro[pos * bps..(pos + 1) * bps];
                    let lut = luts[local];
                    let mut sy = 0.0_f64;
                    if full_fast {
                        for s in 0..n {
                            let code = (row[s >> 2] >> ((s & 3) * 2)) & 0b11;
                            sy += lut[code as usize] * y_resid[s];
                        }
                    } else {
                        for (s, &sidx) in sample_idx.iter().enumerate() {
                            let code = (row[sidx >> 2] >> ((sidx & 3) * 2)) & 0b11;
                            sy += lut[code as usize] * y_resid[s];
                        }
                    }
                    *xty_dst = sy;
                });
            };
            if let Some(pl) = pool {
                pl.install(run_xty);
            } else {
                run_xty();
            }
        }

        // When q > 1, compute U_c^T X_raw (q x k_sel) in one fast GPU GEMM pass.
        let utx = if q > 1 {
            let z_f32: Vec<f32> = proj.z.iter().map(|&v| v as f32).collect();
            let z_rhs = ctx
                .prepare_rhs_with_sample_idx_f32(
                    &z_f32,
                    self.n_samples_full,
                    q,
                    sample_identity,
                    sample_idx,
                )
                .ok()?;
            let mut xtz_f32 = vec![0.0_f32; k_sel.saturating_mul(q)];
            ctx.gemm_fwd_resident_slice_f32(&mat, 0, k_sel, &z_rhs, &mut xtz_f32)
                .ok()?;
            let mut out = vec![0.0_f64; q.saturating_mul(k_sel)];
            for j in 0..k_sel {
                let row = &xtz_f32[j * q..(j + 1) * q];
                for r in 0..q {
                    out[r * k_sel + j] = row[r] as f64;
                }
            }
            out
        } else {
            Vec::new()
        };

        // Choose RHS panel width so rhs_sub (n x k_panel f32) stays <= 128 MB.
        let target_rhs_bytes = 128usize * 1024 * 1024;
        let k_panel = (target_rhs_bytes / n.saturating_mul(size_of::<f32>()).max(1))
            .clamp(32, 1024)
            .min(k_sel);
        let mut rhs_sub = vec![0.0_f32; n.saturating_mul(k_panel)];
        let mut out_panel = vec![0.0_f32; k_sel.saturating_mul(k_panel)];
        let mut gram = vec![0.0_f64; k_sel.saturating_mul(k_sel)];

        let mut j0 = 0usize;
        while j0 < k_sel {
            let cur_k = (k_sel - j0).min(k_panel);
            let rhs_slice = &mut rhs_sub[..n.saturating_mul(cur_k)];
            const SAMPLE_CHUNK: usize = 256;
            let mut build_rhs = || {
                rhs_slice
                    .par_chunks_mut(SAMPLE_CHUNK.saturating_mul(cur_k))
                    .enumerate()
                    .for_each(|(ci, dst_chunk)| {
                        let s0 = ci * SAMPLE_CHUNK;
                        let bs = dst_chunk.len() / cur_k;
                        for c in 0..cur_k {
                            let local = j0 + c;
                            let pos = local_to_packed_pos[local];
                            let row = &packed_ro[pos * bps..(pos + 1) * bps];
                            let lut = [
                                lut4_f32[local * 4],
                                lut4_f32[local * 4 + 1],
                                lut4_f32[local * 4 + 2],
                                lut4_f32[local * 4 + 3],
                            ];
                            if full_fast {
                                for ds in 0..bs {
                                    let s = s0 + ds;
                                    let code = (row[s >> 2] >> ((s & 3) * 2)) & 0b11;
                                    dst_chunk[ds * cur_k + c] = lut[code as usize];
                                }
                            } else {
                                for ds in 0..bs {
                                    let sidx = sample_idx[s0 + ds];
                                    let code = (row[sidx >> 2] >> ((sidx & 3) * 2)) & 0b11;
                                    dst_chunk[ds * cur_k + c] = lut[code as usize];
                                }
                            }
                        }
                    });
            };
            if let Some(pl) = pool {
                pl.install(build_rhs);
            } else {
                build_rhs();
            }

            let rhs = ctx
                .prepare_rhs_with_sample_idx_f32(
                    rhs_slice,
                    self.n_samples_full,
                    cur_k,
                    sample_identity,
                    sample_idx,
                )
                .ok()?;
            let m_sub = k_sel - j0;
            ctx.gemm_fwd_resident_slice_f32(
                &mat,
                j0,
                m_sub,
                &rhs,
                &mut out_panel[..m_sub.saturating_mul(cur_k)],
            )
            .ok()?;

            for di in 0..m_sub {
                let i = j0 + di;
                let src = &out_panel[di * cur_k..(di + 1) * cur_k];
                let c_end = if di < cur_k { di + 1 } else { cur_k };
                let dst_row = &mut gram[i * k_sel + j0..i * k_sel + j0 + c_end];
                for c in 0..c_end {
                    dst_row[c] = src[c] as f64;
                }
                for c in 0..c_end {
                    let j = j0 + c;
                    if i != j {
                        gram[j * k_sel + i] = src[c] as f64;
                    }
                }
            }
            j0 += cur_k;
        }
        drop(mat);

        // Orthogonal covariate projection: G = X_raw^T (I - U_c U_c^T) X_raw.
        if q == 1 {
            let inv_n = proj.inv_n;
            let mut sub_rank1 = || {
                gram.par_chunks_mut(k_sel)
                    .enumerate()
                    .for_each(|(i, row)| {
                        let scale = inv_n * col_sums[i];
                        if scale != 0.0_f64 {
                            for (dst, &cj) in row.iter_mut().zip(col_sums.iter()) {
                                *dst -= scale * cj;
                            }
                        }
                    });
            };
            if let Some(pl) = pool {
                pl.install(sub_rank1);
            } else {
                sub_rank1();
            }
        } else if q > 1 {
            unsafe {
                cblas_dgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_TRANS,
                    CBLAS_NO_TRANS,
                    k_sel as CblasInt,
                    k_sel as CblasInt,
                    q as CblasInt,
                    -1.0_f64,
                    utx.as_ptr(),
                    k_sel as CblasInt,
                    utx.as_ptr(),
                    k_sel as CblasInt,
                    1.0_f64,
                    gram.as_mut_ptr(),
                    k_sel as CblasInt,
                );
            }
        }
        let trace_xxt: f64 = (0..k_sel).map(|j| gram[j * k_sel + j].max(0.0_f64)).sum();
        Some((gram, xty, trace_xxt))
    }

    /// Build residualized primal Gram `G = X^T X` (`k_sel x k_sel`), `xty = X^T y_resid`,
    /// and `tr(X^T X)` by streaming sample blocks from 2-bit packed genotypes.
    /// Avoids allocating an `n_samples x k_sel` `f64` matrix at biobank scale.
    fn compute_streaming_primal_gram_and_xty(
        &self,
        selected_rows: &[usize],
        proj: &CovariateProjection,
        y_resid: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, f64, f64), String> {
        let k_sel = selected_rows.len();
        let n = self.n_samples_used;
        if y_resid.len() != n {
            return Err("streaming primal gram y_resid length mismatch".to_string());
        }
        if k_sel == 0 || n == 0 {
            return Ok((Vec::new(), vec![0.0_f64; k_sel], 0.0_f64, 0.0_f64));
        }
        let read_t0 = Instant::now();
        let bps = self.bytes_per_snp;
        let mut luts = Vec::<[f64; 4]>::with_capacity(k_sel);
        for &feat_idx in selected_rows {
            if feat_idx >= self.n_features {
                return Err(format!("selected row index out of range: {feat_idx}"));
            }
            let lut32 = self.standardized_row_value_lut(feat_idx);
            luts.push([
                lut32[0] as f64,
                lut32[1] as f64,
                lut32[2] as f64,
                lut32[3] as f64,
            ]);
        }

        // Either borrow the in-memory packed slice directly or read the `k_sel` rows
        // once in sorted source-row order into a compact 2-bit packed buffer.
        let mut owned_packed = Vec::<u8>::new();
        let mut local_to_packed_pos = vec![0usize; k_sel];
        let packed_ro: &[u8] = if let Some(slice) = self.packed_backend.as_slice() {
            for (local, &feat_idx) in selected_rows.iter().enumerate() {
                local_to_packed_pos[local] = self
                    .row_indices
                    .as_ref()
                    .map(|v| v[feat_idx])
                    .unwrap_or(feat_idx);
            }
            slice
        } else {
            let mut order: Vec<(usize, usize)> = selected_rows
                .iter()
                .enumerate()
                .map(|(local, &feat_idx)| {
                    let src_row = self
                        .row_indices
                        .as_ref()
                        .map(|v| v[feat_idx])
                        .unwrap_or(feat_idx);
                    (src_row, local)
                })
                .collect();
            order.sort_unstable_by_key(|&(src_row, _)| src_row);
            let mut sorted_src_rows = Vec::<usize>::with_capacity(k_sel);
            for (pos, &(src_row, local)) in order.iter().enumerate() {
                sorted_src_rows.push(src_row);
                local_to_packed_pos[local] = pos;
            }
            owned_packed.resize(k_sel.saturating_mul(bps), 0u8);
            self.packed_backend.read_rows_packed_into(
                None,
                &sorted_src_rows,
                &mut owned_packed,
            )?;
            owned_packed.as_slice()
        };
        let read_secs = read_t0.elapsed().as_secs_f64();

        if let Some((gram, xty, trace_xxt)) = self.try_gpu_primal_gram_and_xty(
            packed_ro,
            &local_to_packed_pos,
            &luts,
            proj,
            y_resid,
        ) {
            return Ok((gram, xty, trace_xxt, read_secs));
        }

        // Keep sample-block f64 decode buffer around 64 MB.
        let target_blk_bytes = 64usize * 1024 * 1024;
        let sample_block = (target_blk_bytes / k_sel.saturating_mul(size_of::<f64>()).max(1))
            .clamp(256, 4096)
            .min(n);
        let mut x_blk = vec![0.0_f64; k_sel.saturating_mul(sample_block)];
        let mut gram = vec![0.0_f64; k_sel.saturating_mul(k_sel)];
        let mut xty = vec![0.0_f64; k_sel];
        let q = proj.q;
        let mut col_sums = if q == 1 { vec![0.0_f64; k_sel] } else { Vec::new() };
        let mut utx = if q > 1 {
            vec![0.0_f64; q.saturating_mul(k_sel)]
        } else {
            Vec::new()
        };
        let full_fast = self.full_sample_fast;
        let sample_idx = &self.sample_idx;
        let pool = self.pool.as_ref();

        let mut s0 = 0usize;
        while s0 < n {
            let bs = (n - s0).min(sample_block);
            let x_slice = &mut x_blk[..k_sel.saturating_mul(bs)];
            let y_blk = &y_resid[s0..s0 + bs];
            if q == 1 {
                let mut decode_blk = || {
                    x_slice
                        .par_chunks_mut(bs)
                        .zip(xty.par_iter_mut())
                        .zip(col_sums.par_iter_mut())
                        .enumerate()
                        .for_each(|(local, ((dst, xty_dst), sum_dst))| {
                            let pos = local_to_packed_pos[local];
                            let row = &packed_ro[pos * bps..(pos + 1) * bps];
                            let lut = luts[local];
                            let mut sy = 0.0_f64;
                            let mut cs = 0.0_f64;
                            if full_fast {
                                for ds in 0..bs {
                                    let s = s0 + ds;
                                    let code = (row[s >> 2] >> ((s & 3) * 2)) & 0b11;
                                    let v = lut[code as usize];
                                    dst[ds] = v;
                                    sy += v * y_blk[ds];
                                    cs += v;
                                }
                            } else {
                                for ds in 0..bs {
                                    let sidx = sample_idx[s0 + ds];
                                    let code = (row[sidx >> 2] >> ((sidx & 3) * 2)) & 0b11;
                                    let v = lut[code as usize];
                                    dst[ds] = v;
                                    sy += v * y_blk[ds];
                                    cs += v;
                                }
                            }
                            *xty_dst += sy;
                            *sum_dst += cs;
                        });
                };
                if let Some(pl) = pool {
                    pl.install(decode_blk);
                } else {
                    decode_blk();
                }
            } else {
                let mut decode_blk = || {
                    x_slice
                        .par_chunks_mut(bs)
                        .zip(xty.par_iter_mut())
                        .enumerate()
                        .for_each(|(local, (dst, xty_dst))| {
                            let pos = local_to_packed_pos[local];
                            let row = &packed_ro[pos * bps..(pos + 1) * bps];
                            let lut = luts[local];
                            let mut sy = 0.0_f64;
                            if full_fast {
                                for ds in 0..bs {
                                    let s = s0 + ds;
                                    let code = (row[s >> 2] >> ((s & 3) * 2)) & 0b11;
                                    let v = lut[code as usize];
                                    dst[ds] = v;
                                    sy += v * y_blk[ds];
                                }
                            } else {
                                for ds in 0..bs {
                                    let sidx = sample_idx[s0 + ds];
                                    let code = (row[sidx >> 2] >> ((sidx & 3) * 2)) & 0b11;
                                    let v = lut[code as usize];
                                    dst[ds] = v;
                                    sy += v * y_blk[ds];
                                }
                            }
                            *xty_dst += sy;
                        });
                };
                if let Some(pl) = pool {
                    pl.install(decode_blk);
                } else {
                    decode_blk();
                }
                if q > 1 {
                    let z_blk = &proj.z[s0 * q..(s0 + bs) * q];
                    unsafe {
                        cblas_dgemm_dispatch(
                            CBLAS_ROW_MAJOR,
                            CBLAS_TRANS,
                            CBLAS_TRANS,
                            q as CblasInt,
                            k_sel as CblasInt,
                            bs as CblasInt,
                            1.0_f64,
                            z_blk.as_ptr(),
                            q as CblasInt,
                            x_slice.as_ptr(),
                            bs as CblasInt,
                            1.0_f64,
                            utx.as_mut_ptr(),
                            k_sel as CblasInt,
                        );
                    }
                }
            }
            blas_gram_xtx_colmajor_accum(x_slice, bs, k_sel, &mut gram, pool);
            s0 += bs;
        }

        // Orthogonal covariate projection: G = X_raw^T (I - U_c U_c^T) X_raw.
        if q == 1 {
            let inv_n = proj.inv_n;
            let mut sub_rank1 = || {
                gram.par_chunks_mut(k_sel)
                    .enumerate()
                    .for_each(|(i, row)| {
                        let scale = inv_n * col_sums[i];
                        if scale != 0.0_f64 {
                            for (dst, &cj) in row.iter_mut().zip(col_sums.iter()) {
                                *dst -= scale * cj;
                            }
                        }
                    });
            };
            if let Some(pl) = pool {
                pl.install(sub_rank1);
            } else {
                sub_rank1();
            }
        } else if q > 1 {
            unsafe {
                cblas_dgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_TRANS,
                    CBLAS_NO_TRANS,
                    k_sel as CblasInt,
                    k_sel as CblasInt,
                    q as CblasInt,
                    -1.0_f64,
                    utx.as_ptr(),
                    k_sel as CblasInt,
                    utx.as_ptr(),
                    k_sel as CblasInt,
                    1.0_f64,
                    gram.as_mut_ptr(),
                    k_sel as CblasInt,
                );
            }
        }
        let trace_xxt: f64 = (0..k_sel).map(|j| gram[j * k_sel + j].max(0.0_f64)).sum();
        Ok((gram, xty, trace_xxt, read_secs))
    }

    fn scan_diag_and_xty_residualized(
        &self,
        proj: &CovariateProjection,
        y_resid: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if y_resid.len() != self.n_samples_used {
            return Err("residualized response length mismatch".to_string());
        }
        validate_finite_slice_f32("residualized response", y_resid)?;
        if let Some(ref pre) = self.prefetched_diag_xty {
            if pre.y_resid.len() == y_resid.len() && pre.y_resid == y_resid {
                return Ok((pre.diag_xtx.clone(), pre.xty.clone()));
            }
        }
        let mut diag_out = vec![0.0_f32; self.n_features];
        let mut xty_out = vec![0.0_f32; self.n_features];

        if self.gpu_cache.is_some() {
            let k_rhs = 1usize.saturating_add(proj.q);
            let mut rhs_sub = vec![0.0_f32; self.n_samples_used.saturating_mul(k_rhs)];
            for i in 0..self.n_samples_used {
                rhs_sub[i * k_rhs] = y_resid[i];
                let zrow = &proj.z[i * proj.q..(i + 1) * proj.q];
                for a in 0..proj.q {
                    rhs_sub[i * k_rhs + 1 + a] = zrow[a] as f32;
                }
            }
            let mut xy_xz = vec![0.0_f32; self.n_features.saturating_mul(k_rhs)];
            let mut row_ss_std = vec![0.0_f32; self.n_features];
            if self.gpu_standardized_gemm(&rhs_sub, k_rhs, &mut xy_xz, Some(&mut row_ss_std))? {
                let mut finish = || {
                    diag_out
                        .par_iter_mut()
                        .zip(xty_out.par_iter_mut())
                        .enumerate()
                        .for_each_init(
                            || (vec![0.0_f64; proj.q], vec![0.0_f64; proj.q]),
                            |(ztrow, coeff), (j, (diag_dst, xty_dst))| {
                                let base = j * k_rhs;
                                *xty_dst = xy_xz[base];
                                for a in 0..proj.q {
                                    ztrow[a] = xy_xz[base + 1 + a] as f64;
                                }
                                proj.apply_inv(ztrow, coeff);
                                let mut proj_norm = 0.0_f64;
                                for a in 0..proj.q {
                                    proj_norm += ztrow[a] * coeff[a];
                                }
                                *diag_dst =
                                    (row_ss_std[j] as f64 - proj_norm).max(1e-12_f64) as f32;
                            },
                        );
                };
                if let Some(tp) = self.pool.as_ref() {
                    tp.install(finish);
                } else {
                    finish();
                }
                return Ok((diag_out, xty_out));
            }
        }

        if proj.is_intercept_only() {
            let code4_lut = &packed_byte_lut().code4;
            if let Some(packed_slice) = self.packed_backend.as_slice() {
                let row_step = self.block_rows.max(1);
                let bps = self.bytes_per_snp;
                let row_indices = self.row_indices.as_deref();
                if let Some(tp) = self.pool.as_ref() {
                    tp.install(|| {
                        diag_out
                            .par_chunks_mut(row_step)
                            .zip(xty_out.par_chunks_mut(row_step))
                            .enumerate()
                            .for_each(|(chunk_idx, (diag_chunk, xty_chunk))| {
                                let row_start = chunk_idx * row_step;
                                for local_row in 0..diag_chunk.len() {
                                    let row_idx = row_start + local_row;
                                    if row_idx >= self.n_features {
                                        break;
                                    }
                                    let src_row =
                                        row_indices.map(|v| v[row_idx]).unwrap_or(row_idx);
                                    let row = &packed_slice[src_row * bps..(src_row + 1) * bps];
                                    let (row_sum, row_ss, dot_y) = self
                                        .standardized_row_sum_sumsq_dot_from_bytes(
                                            row, row_idx, y_resid, code4_lut,
                                        );
                                    diag_chunk[local_row] =
                                        (row_ss - row_sum * row_sum * proj.inv_n).max(1e-12_f64)
                                            as f32;
                                    xty_chunk[local_row] = dot_y as f32;
                                }
                            });
                    });
                } else {
                    for row_idx in 0..self.n_features {
                        let src_row = row_indices.map(|v| v[row_idx]).unwrap_or(row_idx);
                        let row = &packed_slice[src_row * bps..(src_row + 1) * bps];
                        let (row_sum, row_ss, dot_y) = self
                            .standardized_row_sum_sumsq_dot_from_bytes(
                                row, row_idx, y_resid, code4_lut,
                            );
                        diag_out[row_idx] =
                            (row_ss - row_sum * row_sum * proj.inv_n).max(1e-12_f64) as f32;
                        xty_out[row_idx] = dot_y as f32;
                    }
                }
            } else {
                let slab_rows = algwas_slab_rows(self.n_features, self.bytes_per_snp);
                let bps = self.bytes_per_snp;
                let mut slab_buf = vec![0u8; slab_rows.saturating_mul(bps)];
                let mut src_rows = Vec::<usize>::with_capacity(slab_rows);
                let mut scan_reader = self.packed_backend.open_scan_reader()?;
                let mut row_start = 0usize;
                while row_start < self.n_features {
                    let row_end = (row_start + slab_rows).min(self.n_features);
                    let cnt = row_end - row_start;
                    src_rows.clear();
                    if let Some(ridx) = self.row_indices.as_ref() {
                        src_rows.extend_from_slice(&ridx[row_start..row_end]);
                    } else {
                        src_rows.extend(row_start..row_end);
                    }
                    let need_bytes = cnt.saturating_mul(bps);
                    self.packed_backend.read_rows_packed_into(
                        scan_reader.as_mut(),
                        &src_rows,
                        &mut slab_buf[..need_bytes],
                    )?;
                    let packed_slab = &slab_buf[..need_bytes];
                    let diag_slice = &mut diag_out[row_start..row_end];
                    let xty_slice = &mut xty_out[row_start..row_end];
                    let mut run = || {
                        diag_slice
                            .par_iter_mut()
                            .zip(xty_slice.par_iter_mut())
                            .enumerate()
                            .for_each(|(l, (diag_dst, xty_dst))| {
                                let row_idx = row_start + l;
                                let row = &packed_slab[l * bps..(l + 1) * bps];
                                let (row_sum, row_ss, dot_y) = self
                                    .standardized_row_sum_sumsq_dot_from_bytes(
                                        row, row_idx, y_resid, code4_lut,
                                    );
                                *diag_dst =
                                    (row_ss - row_sum * row_sum * proj.inv_n).max(1e-12_f64) as f32;
                                *xty_dst = dot_y as f32;
                            });
                    };
                    if let Some(tp) = self.pool.as_ref() {
                        tp.install(run);
                    } else {
                        run();
                    }
                    row_start = row_end;
                }
            }
            return Ok((diag_out, xty_out));
        }

        let mut block = vec![0.0_f32; self.block_rows * self.n_samples_used];
        let mut row_ids = Vec::<usize>::with_capacity(self.block_rows);
        for row_start in (0..self.n_features).step_by(self.block_rows) {
            let row_end = (row_start + self.block_rows).min(self.n_features);
            let rows = row_end - row_start;
            fill_contiguous_row_ids(&mut row_ids, row_start, row_end);
            self.decode_rows_standardized_into(&row_ids, &mut block[..rows * self.n_samples_used])?;
            let row_block = &block[..rows * self.n_samples_used];
            let diag_slice = &mut diag_out[row_start..row_end];
            let xty_slice = &mut xty_out[row_start..row_end];
            let mut run = || {
                diag_slice
                    .par_iter_mut()
                    .zip(xty_slice.par_iter_mut())
                    .enumerate()
                    .for_each_init(
                        || (vec![0.0_f64; proj.q], vec![0.0_f64; proj.q]),
                        |(ztrow, coeff), (local, (diag_dst, xty_dst))| {
                            let row = &row_block
                                [local * self.n_samples_used..(local + 1) * self.n_samples_used];
                            proj.ztv_f32(row, ztrow);
                            proj.apply_inv(ztrow, coeff);
                            let mut proj_norm = 0.0_f64;
                            for a in 0..proj.q {
                                proj_norm += ztrow[a] * coeff[a];
                            }
                            let mut ss = 0.0_f64;
                            let mut dot_y = 0.0_f64;
                            for (&gv, &yv) in row.iter().zip(y_resid.iter()) {
                                let gf = gv as f64;
                                ss += gf * gf;
                                dot_y += gf * (yv as f64);
                            }
                            *diag_dst = (ss - proj_norm).max(1e-12_f64) as f32;
                            *xty_dst = dot_y as f32;
                        },
                    );
            };
            if let Some(tp) = self.pool.as_ref() {
                tp.install(run);
            } else {
                run();
            }
        }
        Ok((diag_out, xty_out))
    }

    fn scan_kkt_violators_bitwise_orthogonal(
        &self,
        residual: &[f32],
        active_mask: &[bool],
        penalty_weights: &[f32],
        lambda: f32,
        kkt_tol: f32,
    ) -> Result<(Vec<usize>, Vec<f32>), String> {
        if residual.len() != self.n_samples_used {
            return Err(format!(
                "residual length mismatch: got {}, expected {}",
                residual.len(),
                self.n_samples_used
            ));
        }
        if active_mask.len() != self.n_features {
            return Err(format!(
                "active_mask length mismatch: got {}, expected {}",
                active_mask.len(),
                self.n_features
            ));
        }
        if penalty_weights.len() != self.n_features {
            return Err(format!(
                "penalty_weights length mismatch: got {}, expected {}",
                penalty_weights.len(),
                self.n_features
            ));
        }
        validate_finite_slice_f32("residual", residual)?;

        let mut grad = vec![0.0_f32; self.n_features];
        let gpu_done = if self.gpu_cache.is_some() {
            self.gpu_standardized_gemm(residual, 1, &mut grad, None)?
        } else {
            false
        };

        let mut out = if gpu_done {
            let mut violators = Vec::<usize>::new();
            for row_idx in 0..self.n_features {
                if active_mask[row_idx] {
                    continue;
                }
                let thr = (lambda * penalty_weights[row_idx] + kkt_tol) as f64;
                if (grad[row_idx] as f64).abs() > thr {
                    violators.push(row_idx);
                }
            }
            violators
        } else {
            let code4_lut = &packed_byte_lut().code4;
            let bps = self.bytes_per_snp;
            if let Some(packed_slice) = self.packed_backend.as_slice() {
                let row_step = self.block_rows.max(1);
                let row_indices = self.row_indices.as_deref();
                if let Some(tp) = self.pool.as_ref() {
                    let chunks = tp.install(|| {
                        grad.par_chunks_mut(row_step)
                            .enumerate()
                            .map(|(chunk_idx, grad_chunk)| {
                                let row_start = chunk_idx * row_step;
                                let mut local = Vec::<usize>::new();
                                for (local_idx, g_dst) in grad_chunk.iter_mut().enumerate() {
                                    let row_idx = row_start + local_idx;
                                    let src_row =
                                        row_indices.map(|v| v[row_idx]).unwrap_or(row_idx);
                                    let row = &packed_slice[src_row * bps..(src_row + 1) * bps];
                                    let g = self.standardized_row_dot_from_bytes(
                                        row, row_idx, residual, code4_lut,
                                    ) as f32;
                                    *g_dst = g;
                                    if active_mask[row_idx] {
                                        continue;
                                    }
                                    let thr = (lambda * penalty_weights[row_idx] + kkt_tol) as f64;
                                    if (g as f64).abs() > thr {
                                        local.push(row_idx);
                                    }
                                }
                                local
                            })
                            .collect::<Vec<Vec<usize>>>()
                    });
                    let mut violators = Vec::<usize>::new();
                    for local in chunks {
                        violators.extend(local);
                    }
                    violators
                } else {
                    let mut violators = Vec::<usize>::new();
                    for row_idx in 0..self.n_features {
                        let src_row = row_indices.map(|v| v[row_idx]).unwrap_or(row_idx);
                        let row = &packed_slice[src_row * bps..(src_row + 1) * bps];
                        let g = self
                            .standardized_row_dot_from_bytes(row, row_idx, residual, code4_lut)
                            as f32;
                        grad[row_idx] = g;
                        if active_mask[row_idx] {
                            continue;
                        }
                        let thr = (lambda * penalty_weights[row_idx] + kkt_tol) as f64;
                        if (g as f64).abs() > thr {
                            violators.push(row_idx);
                        }
                    }
                    violators
                }
            } else {
                let slab_rows = algwas_slab_rows(self.n_features, self.bytes_per_snp);
                let packed_backend = &self.packed_backend;
                let row_indices_ref = self.row_indices.as_deref();
                let n_features = self.n_features;
                let mut violators = Vec::<usize>::new();
                let stream_res: Result<(), String> = std::thread::scope(|s| {
                    let (tx, rx) =
                        std::sync::mpsc::sync_channel::<Result<(usize, usize, Vec<u8>), String>>(1);
                    s.spawn(move || {
                        let mut scan_reader = match packed_backend.open_scan_reader() {
                            Ok(r) => r,
                            Err(e) => {
                                let _ = tx.send(Err(e));
                                return;
                            }
                        };
                        let mut src_rows = Vec::<usize>::with_capacity(slab_rows);
                        let mut row_start = 0usize;
                        while row_start < n_features {
                            let row_end = (row_start + slab_rows).min(n_features);
                            let cnt = row_end - row_start;
                            src_rows.clear();
                            if let Some(ridx) = row_indices_ref {
                                src_rows.extend_from_slice(&ridx[row_start..row_end]);
                            } else {
                                src_rows.extend(row_start..row_end);
                            }
                            let need_bytes = cnt.saturating_mul(bps);
                            let mut slab_buf = vec![0u8; need_bytes];
                            if let Err(e) = packed_backend.read_rows_packed_into(
                                scan_reader.as_mut(),
                                &src_rows,
                                &mut slab_buf,
                            ) {
                                let _ = tx.send(Err(e));
                                return;
                            }
                            if tx.send(Ok((row_start, row_end, slab_buf))).is_err() {
                                return;
                            }
                            row_start = row_end;
                        }
                    });
                    for msg in rx {
                        let (row_start, row_end, slab_buf) = msg?;
                        let packed_slab = &slab_buf[..];
                        let grad_slice = &mut grad[row_start..row_end];
                        let mut compute_slab = || {
                            grad_slice
                                .par_iter_mut()
                                .enumerate()
                                .for_each(|(l, g_dst)| {
                                    let row_idx = row_start + l;
                                    let row = &packed_slab[l * bps..(l + 1) * bps];
                                    *g_dst = self.standardized_row_dot_from_bytes(
                                        row, row_idx, residual, code4_lut,
                                    ) as f32;
                                });
                        };
                        if let Some(tp) = self.pool.as_ref() {
                            tp.install(compute_slab);
                        } else {
                            compute_slab();
                        }
                        for row_idx in row_start..row_end {
                            if active_mask[row_idx] {
                                continue;
                            }
                            let thr = (lambda * penalty_weights[row_idx] + kkt_tol) as f64;
                            if (grad[row_idx] as f64).abs() > thr {
                                violators.push(row_idx);
                            }
                        }
                    }
                    Ok(())
                });
                stream_res?;
                violators
            }
        };

        let batch_cap = algwas_stage1_basil_batch_add();
        if out.len() > batch_cap {
            out.sort_unstable_by(|&a, &b| {
                let sa = grad[a].abs() / penalty_weights[a].max(1e-12_f32);
                let sb = grad[b].abs() / penalty_weights[b].max(1e-12_f32);
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            });
            out.truncate(batch_cap);
        }
        Ok((out, grad))
    }

    fn compute_standardized_row_dots_subset(
        &self,
        rows: &[usize],
        sample_vec: &[f32],
    ) -> Result<Vec<f64>, String> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        if sample_vec.len() != self.n_samples_used {
            return Err(format!(
                "sample_vec length mismatch: got {}, expected {}",
                sample_vec.len(),
                self.n_samples_used
            ));
        }
        let code4_lut = &packed_byte_lut().code4;
        let bps = self.bytes_per_snp;
        let row_indices = self.row_indices.as_deref();
        let mut dots = vec![0.0_f64; rows.len()];

        if let Some(packed_slice) = self.packed_backend.as_slice() {
            let mut run_mem = || {
                dots.par_iter_mut()
                    .zip(rows.par_iter())
                    .for_each(|(dst, &row_idx)| {
                        let src_row = row_indices.map(|v| v[row_idx]).unwrap_or(row_idx);
                        let row = &packed_slice[src_row * bps..(src_row + 1) * bps];
                        *dst = self.standardized_row_dot_from_bytes(
                            row, row_idx, sample_vec, code4_lut,
                        );
                    });
            };
            if let Some(tp) = self.pool.as_ref() {
                tp.install(run_mem);
            } else {
                run_mem();
            }
        } else {
            let mut order: Vec<(usize, usize, usize)> = rows
                .iter()
                .enumerate()
                .map(|(out_pos, &row_idx)| {
                    let src_row = row_indices.map(|v| v[row_idx]).unwrap_or(row_idx);
                    (src_row, row_idx, out_pos)
                })
                .collect();
            order.sort_unstable_by_key(|&(src_row, _, _)| src_row);
            let slab_rows = algwas_slab_rows(order.len(), bps).min(order.len()).max(1);
            let mut slab_buf = vec![0u8; slab_rows.saturating_mul(bps)];
            let mut src_rows = Vec::<usize>::with_capacity(slab_rows);
            let mut scan_reader = self.packed_backend.open_scan_reader()?;
            for chunk in order.chunks(slab_rows) {
                let cnt = chunk.len();
                let need_bytes = cnt.saturating_mul(bps);
                src_rows.clear();
                src_rows.extend(chunk.iter().map(|&(src_row, _, _)| src_row));
                self.packed_backend.read_rows_packed_into(
                    scan_reader.as_mut(),
                    &src_rows,
                    &mut slab_buf[..need_bytes],
                )?;
                let packed_slab = &slab_buf[..need_bytes];
                let run_chunk = || -> Vec<(usize, f64)> {
                    chunk
                        .par_iter()
                        .enumerate()
                        .map(|(l, &(_, row_idx, out_pos))| {
                            let row = &packed_slab[l * bps..(l + 1) * bps];
                            let g = self.standardized_row_dot_from_bytes(
                                row, row_idx, sample_vec, code4_lut,
                            );
                            (out_pos, g)
                        })
                        .collect()
                };
                let chunk_dots = if let Some(tp) = self.pool.as_ref() {
                    tp.install(run_chunk)
                } else {
                    run_chunk()
                };
                for (out_pos, g) in chunk_dots {
                    dots[out_pos] = g;
                }
            }
        }
        Ok(dots)
    }

    fn scan_kkt_subset_bitwise_orthogonal(
        &self,
        rows: &[usize],
        residual: &[f32],
        penalty_weights: &[f32],
        lambda: f32,
        kkt_tol: f32,
    ) -> Result<Vec<usize>, String> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let dots = self.compute_standardized_row_dots_subset(rows, residual)?;
        let mut scored: Vec<(usize, f32)> = rows
            .iter()
            .zip(dots.iter())
            .filter_map(|(&row_idx, &g_f64)| {
                let g = g_f64 as f32;
                let thr = (lambda * penalty_weights[row_idx] + kkt_tol) as f64;
                if (g as f64).abs() > thr {
                    let score = g.abs() / penalty_weights[row_idx].max(1e-12_f32);
                    Some((row_idx, score))
                } else {
                    None
                }
            })
            .collect();

        let batch_cap = algwas_stage1_basil_batch_add();
        if scored.len() > batch_cap {
            scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scored.truncate(batch_cap);
        }
        Ok(scored.into_iter().map(|(idx, _)| idx).collect())
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn apply_xt_resid_into(
        &self,
        proj: &CovariateProjection,
        sample_vec: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if sample_vec.len() != self.n_samples_used {
            return Err("apply_xt length mismatch".to_string());
        }
        if out.len() != self.n_features {
            return Err("apply_xt output length mismatch".to_string());
        }
        let mut block = vec![0.0_f32; self.block_rows * self.n_samples_used];
        let mut row_ids = Vec::<usize>::with_capacity(self.block_rows);
        if proj.is_intercept_only() {
            let sample_mean = sample_vec.iter().map(|&v| v as f64).sum::<f64>() * proj.inv_n;
            for row_start in (0..self.n_features).step_by(self.block_rows) {
                let row_end = (row_start + self.block_rows).min(self.n_features);
                let rows = row_end - row_start;
                fill_contiguous_row_ids(&mut row_ids, row_start, row_end);
                self.decode_rows_standardized_into(
                    &row_ids,
                    &mut block[..rows * self.n_samples_used],
                )?;
                let row_block = &block[..rows * self.n_samples_used];
                let out_slice = &mut out[row_start..row_end];
                let mut run = || {
                    out_slice
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(local, dst)| {
                            let row = &row_block
                                [local * self.n_samples_used..(local + 1) * self.n_samples_used];
                            let mut dot_gv = 0.0_f64;
                            let mut row_sum = 0.0_f64;
                            for (&g, &sv) in row.iter().zip(sample_vec.iter()) {
                                let gf = g as f64;
                                dot_gv += gf * sv as f64;
                                row_sum += gf;
                            }
                            *dst = (dot_gv - row_sum * sample_mean) as f32;
                        });
                };
                if let Some(tp) = self.pool.as_ref() {
                    tp.install(run);
                } else {
                    run();
                }
            }
            return Ok(());
        }
        let mut ztv = vec![0.0_f64; proj.q];
        let mut proj_rhs = vec![0.0_f64; proj.q];
        proj.ztv_f32(sample_vec, &mut ztv);
        proj.apply_inv(&ztv, &mut proj_rhs);
        for row_start in (0..self.n_features).step_by(self.block_rows) {
            let row_end = (row_start + self.block_rows).min(self.n_features);
            let rows = row_end - row_start;
            fill_contiguous_row_ids(&mut row_ids, row_start, row_end);
            self.decode_rows_standardized_into(&row_ids, &mut block[..rows * self.n_samples_used])?;
            let row_block = &block[..rows * self.n_samples_used];
            let out_slice = &mut out[row_start..row_end];
            let mut run = || {
                out_slice.par_iter_mut().enumerate().for_each_init(
                    || (vec![0.0_f64; proj.q], vec![0.0_f64; proj.q]),
                    |(ztrow, coeff), (local, dst)| {
                        let row = &row_block
                            [local * self.n_samples_used..(local + 1) * self.n_samples_used];
                        let dot_gv = dot_f32_f64(row, sample_vec, None);
                        proj.ztv_f32(row, ztrow);
                        proj.apply_inv(ztrow, coeff);
                        let mut corr = 0.0_f64;
                        for a in 0..proj.q {
                            corr += ztrow[a] * proj_rhs[a];
                        }
                        *dst = (dot_gv - corr) as f32;
                    },
                );
            };
            if let Some(tp) = self.pool.as_ref() {
                tp.install(run);
            } else {
                run();
            }
        }
        Ok(())
    }

    fn apply_x_resid_into(
        &self,
        proj: &CovariateProjection,
        beta: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if beta.len() != self.n_features {
            return Err("apply_x length mismatch".to_string());
        }
        if out.len() != self.n_samples_used {
            return Err("apply_x output length mismatch".to_string());
        }
        out.fill(0.0_f32);
        let mut block = vec![0.0_f32; self.block_rows * self.n_samples_used];
        if proj.is_intercept_only() {
            let mut mean_correction = 0.0_f64;
            let mut row_ids = Vec::<usize>::with_capacity(self.block_rows);
            for row_start in (0..self.n_features).step_by(self.block_rows) {
                let row_end = (row_start + self.block_rows).min(self.n_features);
                let rows = row_end - row_start;
                fill_contiguous_row_ids(&mut row_ids, row_start, row_end);
                self.decode_rows_standardized_into(
                    &row_ids,
                    &mut block[..rows * self.n_samples_used],
                )?;
                let row_block = &block[..rows * self.n_samples_used];
                row_major_block_t_mul_vec_accum_f32(
                    row_block,
                    rows,
                    self.n_samples_used,
                    &beta[row_start..row_end],
                    out,
                    self.pool.as_ref(),
                );
                for local in 0..rows {
                    let bj = beta[row_start + local];
                    if bj == 0.0_f32 {
                        continue;
                    }
                    let row =
                        &row_block[local * self.n_samples_used..(local + 1) * self.n_samples_used];
                    let row_sum = row.iter().map(|&v| v as f64).sum::<f64>();
                    mean_correction += row_sum * bj as f64 * proj.inv_n;
                }
            }
            if mean_correction != 0.0_f64 {
                for v in out.iter_mut() {
                    *v -= mean_correction as f32;
                }
            }
            return Ok(());
        }
        let mut ztrow = vec![0.0_f64; proj.q];
        let mut zt_accum = vec![0.0_f64; proj.q];
        let mut proj_coeff = vec![0.0_f64; proj.q];
        for row_start in (0..self.n_features).step_by(self.block_rows) {
            let row_end = (row_start + self.block_rows).min(self.n_features);
            let rows = row_end - row_start;
            let row_ids: Vec<usize> = (row_start..row_end).collect();
            self.decode_rows_standardized_into(&row_ids, &mut block[..rows * self.n_samples_used])?;
            let row_block = &block[..rows * self.n_samples_used];
            row_major_block_t_mul_vec_accum_f32(
                row_block,
                rows,
                self.n_samples_used,
                &beta[row_start..row_end],
                out,
                self.pool.as_ref(),
            );
            for local in 0..rows {
                let k = row_start + local;
                let bj = beta[k];
                if bj == 0.0_f32 {
                    continue;
                }
                let row =
                    &row_block[local * self.n_samples_used..(local + 1) * self.n_samples_used];
                proj.ztv_f32(row, &mut ztrow);
                for a in 0..proj.q {
                    zt_accum[a] += ztrow[a] * (bj as f64);
                }
            }
        }
        proj.apply_inv(&zt_accum, &mut proj_coeff);
        for i in 0..self.n_samples_used {
            let zrow = &proj.z[i * proj.q..(i + 1) * proj.q];
            let mut corr = 0.0_f64;
            for a in 0..proj.q {
                corr += zrow[a] * proj_coeff[a];
            }
            out[i] -= corr as f32;
        }
        Ok(())
    }
}

#[inline]
fn algwas_stage1_active_cap(cfg: &AlgwasConfig, n_samples: usize, n_features: usize) -> usize {
    if cfg.lasso.active_cache_max_rows > 0 {
        cfg.lasso
            .active_cache_max_rows
            .clamp(1usize, n_features.max(1))
    } else {
        let row_bytes = n_samples
            .saturating_mul(std::mem::size_of::<f32>())
            .max(1usize);
        let dense_budget = (algwas_stage1_target_bytes() * 4) / 5;
        (dense_budget / row_bytes)
            .max(DEFAULT_STAGE1_ACTIVE_MIN_ROWS)
            .min(n_features.max(1))
    }
}

#[inline]
fn decode_rows_resid_standardized_into_f32(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    rows: &[usize],
    out: &mut [f32],
) -> Result<(), String> {
    design.decode_rows_standardized_into(rows, out)?;
    residualize_block_rows_in_place(
        out,
        rows.len(),
        design.n_samples(),
        proj,
        design.pool.as_ref(),
    );
    Ok(())
}

fn validate_algwas_stage1_warm_state(
    state: &AlgwasStage1WarmState,
    n_features: usize,
    n_samples: usize,
) -> Result<(), String> {
    validate_active_path_state(state, n_features, n_samples, |aux| {
        if let Some(last_grad) = aux.last_kkt_grad.as_ref() {
            if last_grad.len() != n_features {
                return Err(format!(
                    "last_kkt_grad length mismatch: got {}, expected {}",
                    last_grad.len(),
                    n_features
                ));
            }
        }
        Ok(())
    })
}

fn extend_algwas_stage1_active_set(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    state: &mut AlgwasStage1WarmState,
    rows: &[usize],
    diag_xtx: &[f32],
    penalty_weights: &[f32],
    active_cap: usize,
) -> Result<usize, String> {
    if rows.is_empty() {
        return Ok(0usize);
    }
    let n_features = design.n_features();
    let n_samples = design.n_samples();
    let mut add_rows = Vec::<usize>::with_capacity(rows.len());
    for &j in rows {
        if j < n_features && !state.active_mask[j] {
            add_rows.push(j);
        }
    }
    if add_rows.is_empty() {
        return Ok(0usize);
    }
    if let Some(ref mut dense) = state.active_dense {
        if state.active_rows.len() + add_rows.len() <= active_cap {
            let old_len = dense.len();
            let add_len = add_rows.len().saturating_mul(n_samples);
            dense.resize(old_len + add_len, 0.0_f32);
            decode_rows_resid_standardized_into_f32(
                design,
                proj,
                &add_rows,
                &mut dense[old_len..],
            )?;
        } else {
            state.active_dense = None;
        }
    }
    for &j in &add_rows {
        state.active_mask[j] = true;
        state.active_rows.push(j);
        state.active_diag.push(diag_xtx[j].max(1e-12_f32));
        state.active_weights.push(penalty_weights[j]);
        state.active_beta.push(0.0_f32);
    }
    Ok(add_rows.len())
}

fn initialize_algwas_stage1_warm_state(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y_resid: &[f32],
    xty: &[f32],
    diag_xtx: &[f32],
    penalty_weights: &[f32],
    lambda: f32,
    _cfg: &AlgwasConfig,
    beta_init: Option<&[f32]>,
    initial_working_set: Option<&[usize]>,
    active_cap: usize,
    cd_tol: f32,
    kkt_tol: f32,
) -> Result<AlgwasStage1WarmState, String> {
    let n_samples = design.n_samples();
    let n_features = design.n_features();
    let mut active_rows = Vec::<usize>::new();
    let mut active_mask = vec![false; n_features];
    let mut active_diag = Vec::<f32>::new();
    let mut active_weights = Vec::<f32>::new();
    let mut active_beta = Vec::<f32>::new();

    if let Some(beta0) = beta_init {
        if beta0.len() != n_features {
            return Err("beta_init length mismatch".to_string());
        }
        for j in 0..n_features {
            let bj = beta0[j];
            if bj.abs() > cd_tol {
                active_mask[j] = true;
                active_rows.push(j);
                active_diag.push(diag_xtx[j].max(1e-12_f32));
                active_weights.push(penalty_weights[j]);
                active_beta.push(bj);
            }
        }
    }
    if let Some(rows) = initial_working_set {
        for &j in rows {
            if j >= n_features || active_mask[j] {
                continue;
            }
            active_mask[j] = true;
            active_rows.push(j);
            active_diag.push(diag_xtx[j].max(1e-12_f32));
            active_weights.push(penalty_weights[j]);
            active_beta.push(0.0_f32);
        }
    } else {
        for j in 0..n_features {
            if !active_mask[j] {
                let thr = lambda * penalty_weights[j];
                if xty[j].abs() > thr + kkt_tol {
                    active_mask[j] = true;
                    active_rows.push(j);
                    active_diag.push(diag_xtx[j].max(1e-12_f32));
                    active_weights.push(penalty_weights[j]);
                    active_beta.push(0.0_f32);
                }
            }
        }
    }

    let mut residual = y_resid.to_vec();
    let active_dense = if !active_rows.is_empty() && active_rows.len() <= active_cap {
        let mut dense = vec![0.0_f32; active_rows.len() * n_samples];
        decode_rows_resid_standardized_into_f32(design, proj, &active_rows, &mut dense)?;
        if beta_init.is_some() {
            for (k, &bj) in active_beta.iter().enumerate() {
                if bj == 0.0_f32 {
                    continue;
                }
                let row = &dense[k * n_samples..(k + 1) * n_samples];
                for i in 0..n_samples {
                    residual[i] -= row[i] * bj;
                }
            }
        }
        Some(dense)
    } else {
        if let Some(beta0) = beta_init {
            let mut fitted = vec![0.0_f32; n_samples];
            design.apply_x_resid_into(
                proj,
                &active_mask_to_beta(&active_mask, beta0, n_features),
                &mut fitted,
            )?;
            for i in 0..n_samples {
                residual[i] -= fitted[i];
            }
        }
        None
    };

    Ok(AlgwasStage1WarmState {
        active_rows,
        active_mask,
        active_diag,
        active_weights,
        active_beta,
        active_dense,
        residual,
        aux: AlgwasStage1Aux {
            last_kkt_grad: None,
            last_lambda: None,
            ref_kkt_grad: Some(xty.to_vec()),
            ref_kkt_residual: Some(y_resid.to_vec()),
        },
    })
}

fn solve_algwas_stage1_active_from_stats(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y_resid: &[f32],
    xty: &[f32],
    diag_xtx: &[f32],
    penalty_weights: &[f32],
    lambda: f32,
    cfg: &AlgwasConfig,
    beta_init: Option<&[f32]>,
    initial_working_set: Option<&[usize]>,
    warm_state: Option<AlgwasStage1WarmState>,
) -> Result<(Vec<f32>, f64, bool, usize, AlgwasStage1WarmState), String> {
    solve_algwas_stage1_active_from_stats_with_mode(
        design,
        proj,
        y_resid,
        xty,
        diag_xtx,
        penalty_weights,
        lambda,
        cfg,
        beta_init,
        initial_working_set,
        warm_state,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_algwas_stage1_active_from_stats_with_mode(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y_resid: &[f32],
    xty: &[f32],
    diag_xtx: &[f32],
    penalty_weights: &[f32],
    lambda: f32,
    cfg: &AlgwasConfig,
    beta_init: Option<&[f32]>,
    initial_working_set: Option<&[usize]>,
    warm_state: Option<AlgwasStage1WarmState>,
    allow_deferred_kkt: bool,
) -> Result<(Vec<f32>, f64, bool, usize, AlgwasStage1WarmState), String> {
    let stage1_timing = algwas_stage1_timing_enabled();
    let mut last_kkt_full_scan = false;
    let solve_t0 = stage1_timing.then(Instant::now);
    let mut init_secs = 0.0_f64;
    let mut dense_restore_secs = 0.0_f64;
    let mut cd_dense_secs = 0.0_f64;
    let mut cd_stream_decode_secs = 0.0_f64;
    let mut cd_stream_proj_secs = 0.0_f64;
    let mut kkt_secs = 0.0_f64;
    let mut expand_secs = 0.0_f64;
    let mut strong_seed_secs = 0.0_f64;
    let mut total_strong_seed = 0usize;
    let n_samples = design.n_samples();
    let n_features = design.n_features();
    if y_resid.len() != n_samples || xty.len() != n_features || diag_xtx.len() != n_features {
        return Err("stage1 shape mismatch".to_string());
    }
    if penalty_weights.len() != n_features {
        return Err("penalty_weights length mismatch".to_string());
    }
    if lambda < 0.0_f32 || !lambda.is_finite() {
        return Err("lambda must be finite and >= 0".to_string());
    }
    let max_outer = if cfg.lasso.max_active_outer_iter > 0 {
        cfg.lasso.max_active_outer_iter
    } else {
        cfg.lasso.max_admm_iter.max(1)
    };
    let max_sweeps = if cfg.lasso.max_active_cd_sweeps > 0 {
        cfg.lasso.max_active_cd_sweeps
    } else {
        cfg.lasso.max_pcg_iter.max(500)
    };
    let cd_tol = if cfg.lasso.active_cd_tol > 0.0_f32 {
        cfg.lasso.active_cd_tol
    } else {
        cfg.lasso.admm_abs_tol.max(1e-6_f32)
    };
    let kkt_tol = if cfg.lasso.active_kkt_tol > 0.0_f32 {
        cfg.lasso.active_kkt_tol
    } else {
        cfg.lasso.admm_abs_tol.max(1e-5_f32)
    };
    let active_cap = algwas_stage1_active_cap(cfg, n_samples, n_features);
    let state_init_t0 = stage1_timing.then(Instant::now);
    let state = if let Some(state) = warm_state {
        validate_algwas_stage1_warm_state(&state, n_features, n_samples)?;
        state
    } else {
        initialize_algwas_stage1_warm_state(
            design,
            proj,
            y_resid,
            xty,
            diag_xtx,
            penalty_weights,
            lambda,
            cfg,
            beta_init,
            initial_working_set,
            active_cap,
            cd_tol,
            kkt_tol,
        )?
    };
    if let Some(t0) = state_init_t0 {
        init_secs += t0.elapsed().as_secs_f64();
    }
    let mut ztrow = vec![0.0_f64; proj.q];
    let mut coeff = vec![0.0_f64; proj.q];
    let mut stream_block = Vec::<f32>::new();
    let (state, stats) = run_active_kkt_path(
        state,
        ActivePathSolveConfig {
            lambda,
            active_cap,
            max_outer,
            max_sweeps,
            cd_tol,
            kkt_tol,
        },
        |rows| {
            let restore_t0 = stage1_timing.then(Instant::now);
            let mut dense = vec![0.0_f32; rows.len() * n_samples];
            decode_rows_resid_standardized_into_f32(design, proj, rows, &mut dense)?;
            if let Some(t0) = restore_t0 {
                dense_restore_secs += t0.elapsed().as_secs_f64();
            }
            Ok(dense)
        },
        |state| {
            if let (Some(last_grad), Some(prev_lambda)) =
                (state.aux.last_kkt_grad.as_ref(), state.aux.last_lambda)
            {
                let strong_cap =
                    algwas_stage1_strong_set_cap(n_features, active_cap, state.active_rows.len());
                if strong_cap > 0 {
                    let strong_t0 = stage1_timing.then(Instant::now);
                    let strong_rows = select_stage1_strong_rule_rows(
                        last_grad,
                        &state.active_mask,
                        penalty_weights,
                        prev_lambda,
                        lambda,
                        strong_cap,
                    );
                    let added = extend_algwas_stage1_active_set(
                        design,
                        proj,
                        state,
                        &strong_rows,
                        diag_xtx,
                        penalty_weights,
                        active_cap,
                    )?;
                    total_strong_seed += added;
                    if let Some(t0) = strong_t0 {
                        strong_seed_secs += t0.elapsed().as_secs_f64();
                    }
                    return Ok(added);
                }
            }
            Ok(0usize)
        },
        |state, lambda_now| {
            let cd_t0 = stage1_timing.then(Instant::now);
            let active_len = state.active_rows.len();
            let dense = state
                .active_dense
                .as_ref()
                .ok_or_else(|| "missing active_dense during ALGWAS dense CD sweep".to_string())?;
            let mut max_update = 0.0_f32;
            let mut nz_indices = Vec::<usize>::new();
            for k in 0..active_len {
                let row = &dense[k * n_samples..(k + 1) * n_samples];
                let bj_old = state.active_beta[k];
                let diag_k = state.active_diag[k] as f64;
                let corr = dot_f32_f64(row, &state.residual, design.pool.as_ref())
                    + diag_k * (bj_old as f64);
                let pen = (lambda_now as f64) * (state.active_weights[k] as f64);
                let shrunk = if corr > pen {
                    corr - pen
                } else if corr < -pen {
                    corr + pen
                } else {
                    0.0_f64
                };
                let bj_new = (shrunk / diag_k) as f32;
                let delta = bj_new - bj_old;
                if delta != 0.0_f32 {
                    for i in 0..n_samples {
                        state.residual[i] -= row[i] * delta;
                    }
                    state.active_beta[k] = bj_new;
                    max_update = max_update.max(delta.abs());
                }
                if bj_new != 0.0_f32 {
                    nz_indices.push(k);
                }
            }
            // Active-set inner cycling (exact glmnet strategy): when the full sweep
            // has not converged and the nonzero support is much smaller than
            // `active_len`, converge on the nonzero support before returning for
            // the next full verification sweep.
            if max_update > cd_tol
                && !nz_indices.is_empty()
                && nz_indices.len().saturating_mul(2) < active_len
            {
                let max_inner = max_sweeps.min(256);
                for _ in 0..max_inner {
                    let mut inner_max = 0.0_f32;
                    for &k in &nz_indices {
                        let row = &dense[k * n_samples..(k + 1) * n_samples];
                        let bj_old = state.active_beta[k];
                        let diag_k = state.active_diag[k] as f64;
                        let corr = dot_f32_f64(row, &state.residual, design.pool.as_ref())
                            + diag_k * (bj_old as f64);
                        let pen = (lambda_now as f64) * (state.active_weights[k] as f64);
                        let shrunk = if corr > pen {
                            corr - pen
                        } else if corr < -pen {
                            corr + pen
                        } else {
                            0.0_f64
                        };
                        let bj_new = (shrunk / diag_k) as f32;
                        let delta = bj_new - bj_old;
                        if delta != 0.0_f32 {
                            for i in 0..n_samples {
                                state.residual[i] -= row[i] * delta;
                            }
                            state.active_beta[k] = bj_new;
                            inner_max = inner_max.max(delta.abs());
                        }
                    }
                    if inner_max <= cd_tol {
                        break;
                    }
                }
            }
            if let Some(t0) = cd_t0 {
                cd_dense_secs += t0.elapsed().as_secs_f64();
            }
            Ok(max_update)
        },
        |state, lambda_now, active_cap_now| {
            let active_len = state.active_rows.len();
            // Keep streaming decode buffer <= 256 MB so PGEN/BED batch reads stay large
            // while inner 64-row sub-chunks screen clean columns in parallel.
            let max_chunk_by_mem = (256usize * 1024 * 1024)
                / n_samples.saturating_mul(std::mem::size_of::<f32>()).max(1);
            let chunk_rows = design
                .block_rows
                .min(active_cap_now.max(1))
                .min(max_chunk_by_mem.max(16))
                .max(1);
            let needed = chunk_rows.saturating_mul(n_samples);
            if stream_block.len() < needed {
                stream_block.resize(needed, 0.0_f32);
            }
            // Re-orthogonalize `state.residual` once per sweep so ((I - P_Z) x_k)^T r == x_k^T r
            // holds without f32 drift, allowing us to skip projecting zero-update columns.
            {
                let proj_t0 = stage1_timing.then(Instant::now);
                proj.ztv_f32(&state.residual, &mut ztrow);
                proj.apply_inv(&ztrow, &mut coeff);
                if proj.is_intercept_only() {
                    let c0 = coeff[0] as f32;
                    for v in &mut state.residual {
                        *v -= c0;
                    }
                } else {
                    for i in 0..n_samples {
                        let zrow = &proj.z[i * proj.q..(i + 1) * proj.q];
                        let mut projv = 0.0_f64;
                        for a in 0..proj.q {
                            projv += zrow[a] * coeff[a];
                        }
                        state.residual[i] -= projv as f32;
                    }
                }
                if let Some(t0) = proj_t0 {
                    cd_stream_proj_secs += t0.elapsed().as_secs_f64();
                }
            }
            const SUB_CHUNK_ROWS: usize = 64;
            let mut corr_batch = Vec::<f64>::with_capacity(SUB_CHUNK_ROWS);
            let mut nz_indices = Vec::<usize>::new();
            let mut max_update = 0.0_f32;
            for chunk_start in (0..active_len).step_by(chunk_rows) {
                let chunk_end = (chunk_start + chunk_rows).min(active_len);
                let rows = &state.active_rows[chunk_start..chunk_end];
                let rows_len = rows.len();
                let decode_t0 = stage1_timing.then(Instant::now);
                design.decode_rows_standardized_into(
                    rows,
                    &mut stream_block[..rows_len * n_samples],
                )?;
                if let Some(t0) = decode_t0 {
                    cd_stream_decode_secs += t0.elapsed().as_secs_f64();
                }
                let proj_t0 = stage1_timing.then(Instant::now);
                for sub_start in (0..rows_len).step_by(SUB_CHUNK_ROWS) {
                    let sub_end = (sub_start + SUB_CHUNK_ROWS).min(rows_len);
                    let sub_len = sub_end - sub_start;
                    // Batch-compute x_k^T r for this sub-chunk in one parallel pass.
                    corr_batch.resize(sub_len, 0.0_f64);
                    let sub_block_ro = &stream_block[sub_start * n_samples..sub_end * n_samples];
                    let resid_ro = &state.residual;
                    let mut compute_batch = || {
                        corr_batch
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(si, dst)| {
                                let row = &sub_block_ro[si * n_samples..(si + 1) * n_samples];
                                *dst = dot_f32_f64(row, resid_ro, None);
                            });
                    };
                    if let Some(tp) = design.pool.as_ref() {
                        tp.install(compute_batch);
                    } else {
                        compute_batch();
                    }
                    let mut sub_residual_dirty = false;
                    for si in 0..sub_len {
                        let local_k = sub_start + si;
                        let k = chunk_start + local_k;
                        let row =
                            &mut stream_block[local_k * n_samples..(local_k + 1) * n_samples];
                        let bj_old = state.active_beta[k];
                        let diag_k = state.active_diag[k] as f64;
                        let raw_dot = if !sub_residual_dirty {
                            corr_batch[si]
                        } else {
                            dot_f32_f64(row, &state.residual, design.pool.as_ref())
                        };
                        let corr = raw_dot + diag_k * (bj_old as f64);
                        let pen = (lambda_now as f64) * (state.active_weights[k] as f64);
                        let shrunk = if corr > pen {
                            corr - pen
                        } else if corr < -pen {
                            corr + pen
                        } else {
                            0.0_f64
                        };
                        let bj_new = (shrunk / diag_k) as f32;
                        let delta = bj_new - bj_old;
                        if delta != 0.0_f32 {
                            // Only project `row` against covariates when beta actually changes.
                            proj.ztv_f32(row, &mut ztrow);
                            proj.apply_inv(&ztrow, &mut coeff);
                            if proj.is_intercept_only() {
                                let c0 = coeff[0] as f32;
                                for i in 0..n_samples {
                                    state.residual[i] -= (row[i] - c0) * delta;
                                }
                            } else {
                                for i in 0..n_samples {
                                    let zrow = &proj.z[i * proj.q..(i + 1) * proj.q];
                                    let mut projv = 0.0_f64;
                                    for a in 0..proj.q {
                                        projv += zrow[a] * coeff[a];
                                    }
                                    state.residual[i] -= (row[i] - projv as f32) * delta;
                                }
                            }
                            state.active_beta[k] = bj_new;
                            max_update = max_update.max(delta.abs());
                            sub_residual_dirty = true;
                        }
                        if bj_new != 0.0_f32 {
                            nz_indices.push(k);
                        }
                    }
                }
                if let Some(t0) = proj_t0 {
                    cd_stream_proj_secs += t0.elapsed().as_secs_f64();
                }
            }
            // Active-set inner cycling (matching dense CD): cache only the small nonzero
            // support in memory and converge it to `cd_tol` before the next full sweep.
            let nz_budget = (algwas_stage1_target_bytes() / 2).max(64 * 1024 * 1024);
            let nz_bytes = nz_indices
                .len()
                .saturating_mul(n_samples)
                .saturating_mul(std::mem::size_of::<f32>());
            if max_update > cd_tol
                && !nz_indices.is_empty()
                && nz_indices.len().saturating_mul(2) < active_len
                && nz_bytes <= nz_budget
            {
                let decode_t0 = stage1_timing.then(Instant::now);
                let nz_rows: Vec<usize> = nz_indices
                    .iter()
                    .map(|&k| state.active_rows[k])
                    .collect();
                let mut nz_dense = vec![0.0_f32; nz_rows.len().saturating_mul(n_samples)];
                decode_rows_resid_standardized_into_f32(design, proj, &nz_rows, &mut nz_dense)?;
                if let Some(t0) = decode_t0 {
                    cd_stream_decode_secs += t0.elapsed().as_secs_f64();
                }
                let proj_t0 = stage1_timing.then(Instant::now);
                let max_inner = max_sweeps.min(256);
                for _ in 0..max_inner {
                    let mut inner_max = 0.0_f32;
                    for (local_nz, &k) in nz_indices.iter().enumerate() {
                        let row = &nz_dense[local_nz * n_samples..(local_nz + 1) * n_samples];
                        let bj_old = state.active_beta[k];
                        let diag_k = state.active_diag[k] as f64;
                        let corr = dot_f32_f64(row, &state.residual, design.pool.as_ref())
                            + diag_k * (bj_old as f64);
                        let pen = (lambda_now as f64) * (state.active_weights[k] as f64);
                        let shrunk = if corr > pen {
                            corr - pen
                        } else if corr < -pen {
                            corr + pen
                        } else {
                            0.0_f64
                        };
                        let bj_new = (shrunk / diag_k) as f32;
                        let delta = bj_new - bj_old;
                        if delta != 0.0_f32 {
                            for i in 0..n_samples {
                                state.residual[i] -= row[i] * delta;
                            }
                            state.active_beta[k] = bj_new;
                            inner_max = inner_max.max(delta.abs());
                        }
                    }
                    if inner_max <= cd_tol {
                        break;
                    }
                }
                if let Some(t0) = proj_t0 {
                    cd_stream_proj_secs += t0.elapsed().as_secs_f64();
                }
            }
            Ok(max_update)
        },
        |state, lambda_now, kkt_tol_now| {
            let kkt_t0 = stage1_timing.then(Instant::now);
            if let Some(dense) = state.active_dense.as_ref() {
                let active_len = state.active_rows.len();
                for i in 0..n_samples {
                    let mut acc = y_resid[i] as f64;
                    for k in 0..active_len {
                        let bk = state.active_beta[k];
                        if bk != 0.0_f32 {
                            acc -= (dense[k * n_samples + i] as f64) * (bk as f64);
                        }
                    }
                    state.residual[i] = acc as f32;
                }
            }

            // Cauchy-Schwarz safe screening using the same standardized raw column
            // operator X_std as `scan_kkt_violators_bitwise_orthogonal`:
            // |X_std,j^T r| <= |X_std,j^T r_ref| + ||X_std,j||_2 * ||r - r_ref||_2 + fp_margin,
            // using the exact per-SNP column norm ||X_std,j||_2 computed from the same LUT
            // and sample subset (handles HWE deviations where ||X_std,j||_2 can exceed sqrt(n)).
            let mut safe_suspects: Option<Vec<usize>> = None;
            if algwas_stage1_safe_kkt_enabled() {
                if let (Some(ref_grad), Some(ref_res)) = (
                    state.aux.ref_kkt_grad.as_ref(),
                    state.aux.ref_kkt_residual.as_ref(),
                ) {
                    if ref_grad.len() == n_features && ref_res.len() == n_samples {
                        let mut dr_sq = 0.0_f64;
                        for i in 0..n_samples {
                            let d = (state.residual[i] as f64) - (ref_res[i] as f64);
                            dr_sq += d * d;
                        }
                        let delta_r = dr_sq.sqrt();
                        let abs_fp_slack = (f32::EPSILON as f64) * (n_samples as f64) * 8.0_f64;
                        let mut suspects = Vec::<usize>::new();
                        let subset_cap = 32768usize.min(n_features / 16);
                        let mut exceeded_subset_cap = false;
                        for j in 0..n_features {
                            if state.active_mask[j] {
                                continue;
                            }
                            let thr = (lambda_now as f64) * (penalty_weights[j] as f64)
                                + (kkt_tol_now as f64);
                            let ref_abs = (ref_grad[j] as f64).abs();
                            let std_row_norm = design.row_std_norm[j] as f64;
                            let upper = ref_abs + std_row_norm * delta_r;
                            let fp_margin = 1e-4_f64 * upper + abs_fp_slack;
                            if upper + fp_margin > thr {
                                if suspects.len() >= subset_cap {
                                    exceeded_subset_cap = true;
                                    break;
                                }
                                suspects.push(j);
                            }
                        }
                        if !exceeded_subset_cap {
                            safe_suspects = Some(suspects);
                        }
                    }
                }
            }

            let violators = if let Some(suspects) = safe_suspects {
                last_kkt_full_scan = false;
                state.aux.last_lambda = Some(lambda_now);
                if suspects.is_empty() {
                    Vec::new()
                } else {
                    design.scan_kkt_subset_bitwise_orthogonal(
                        &suspects,
                        &state.residual,
                        penalty_weights,
                        lambda_now,
                        kkt_tol_now,
                    )?
                }
            } else if allow_deferred_kkt && !design.is_gpu_resident() {
                last_kkt_full_scan = false;
                state.aux.last_lambda = Some(lambda_now);
                Vec::new()
            } else {
                let (v, last_grad) = design.scan_kkt_violators_bitwise_orthogonal(
                    &state.residual,
                    &state.active_mask,
                    penalty_weights,
                    lambda_now,
                    kkt_tol_now,
                )?;
                state.aux.ref_kkt_grad = Some(last_grad.clone());
                state.aux.ref_kkt_residual = Some(state.residual.clone());
                state.aux.last_kkt_grad = Some(last_grad);
                state.aux.last_lambda = Some(lambda_now);
                last_kkt_full_scan = true;
                v
            };
            if let Some(t0) = kkt_t0 {
                kkt_secs += t0.elapsed().as_secs_f64();
            }
            Ok(violators)
        },
        |state, rows, active_cap_now| {
            let expand_t0 = stage1_timing.then(Instant::now);
            let added = extend_algwas_stage1_active_set(
                design,
                proj,
                state,
                rows,
                diag_xtx,
                penalty_weights,
                active_cap_now,
            )?;
            if let Some(t0) = expand_t0 {
                expand_secs += t0.elapsed().as_secs_f64();
            }
            Ok(added)
        },
    )?;

    let active_kkt_ok = if last_kkt_full_scan {
        if let Some(last_grad) = state.aux.last_kkt_grad.as_ref() {
            state.active_rows.iter().enumerate().all(|(k, &j)| {
                let g = last_grad[j] as f64;
                let pen = (lambda as f64) * (state.active_weights[k] as f64);
                let bj = state.active_beta[k];
                let diag_k = state.active_diag[k] as f64;
                let tol = (kkt_tol as f64)
                    + diag_k * (cd_tol as f64)
                    + 2e-6_f64 * (pen.abs() + diag_k * (bj.abs() as f64));
                if bj != 0.0_f32 {
                    let target = pen * (bj.signum() as f64);
                    (g - target).abs() <= tol
                } else {
                    g.abs() <= pen + tol
                }
            })
        } else {
            state.active_rows.is_empty()
        }
    } else if let Some(dense) = state.active_dense.as_ref() {
        state.active_rows.iter().enumerate().all(|(k, _)| {
            let row = &dense[k * n_samples..(k + 1) * n_samples];
            let g = dot_f32_f64(row, &state.residual, design.pool.as_ref());
            let pen = (lambda as f64) * (state.active_weights[k] as f64);
            let bj = state.active_beta[k];
            let diag_k = state.active_diag[k] as f64;
            let tol = (kkt_tol as f64)
                + diag_k * (cd_tol as f64)
                + 2e-6_f64 * (pen.abs() + diag_k * (bj.abs() as f64));
            if bj != 0.0_f32 {
                let target = pen * (bj.signum() as f64);
                (g - target).abs() <= tol
            } else {
                g.abs() <= pen + tol
            }
        })
    } else if state.active_rows.is_empty() {
        true
    } else {
        let active_dots =
            design.compute_standardized_row_dots_subset(&state.active_rows, &state.residual)?;
        state
            .active_rows
            .iter()
            .enumerate()
            .all(|(k, _)| {
                let g = active_dots[k] as f32 as f64;
                let pen = (lambda as f64) * (state.active_weights[k] as f64);
                let bj = state.active_beta[k];
                let diag_k = state.active_diag[k] as f64;
                let tol = (kkt_tol as f64)
                    + diag_k * (cd_tol as f64)
                    + 2e-6_f64 * (pen.abs() + diag_k * (bj.abs() as f64));
                if bj != 0.0_f32 {
                    let target = pen * (bj.signum() as f64);
                    (g - target).abs() <= tol
                } else {
                    g.abs() <= pen + tol
                }
            })
    };
    let converged = stats.converged && active_kkt_ok;

    total_strong_seed = stats.total_seed_rows;
    let total_cd_sweeps = stats.total_sweeps;
    let total_violators = stats.total_violators;
    let peak_active = stats.peak_active;

    let mut beta = vec![0.0_f32; n_features];
    for (k, &j) in state.active_rows.iter().enumerate() {
        beta[j] = state.active_beta[k];
    }
    let rss = dot_f32_f64(&state.residual, &state.residual, design.pool.as_ref());
    if let Some(t0) = solve_t0 {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "ALGWAS stage1 solve timing lambda={:.6e} active_end={} active_peak={} outer={} sweeps={} strong_seed={} violators={} init={:.3}s restore={:.3}s strong={:.3}s cd_dense={:.3}s cd_stream_decode={:.3}s cd_stream_proj={:.3}s kkt={:.3}s expand={:.3}s total={:.3}s",
            lambda as f64,
            state.active_rows.len(),
            peak_active,
            stats.outer_iters,
            total_cd_sweeps,
            total_strong_seed,
            total_violators,
            init_secs,
            dense_restore_secs,
            strong_seed_secs,
            cd_dense_secs,
            cd_stream_decode_secs,
            cd_stream_proj_secs,
            kkt_secs,
            expand_secs,
            t0.elapsed().as_secs_f64(),
        ));
    }
    Ok((
        beta,
        rss,
        converged,
        stats.outer_iters.max(stats.sweeps_last),
        state,
    ))
}

#[cfg_attr(not(test), allow(dead_code))]
fn fit_algwas_stage1_active_from_stats(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y_resid: &[f32],
    xty: &[f32],
    diag_xtx: &[f32],
    penalty_weights: &[f32],
    lambda: f32,
    cfg: &AlgwasConfig,
    beta_init: Option<&[f32]>,
    initial_working_set: Option<&[usize]>,
) -> Result<(Vec<f32>, f64, bool, usize), String> {
    let (beta, rss, converged, iters, _warm_state) = solve_algwas_stage1_active_from_stats(
        design,
        proj,
        y_resid,
        xty,
        diag_xtx,
        penalty_weights,
        lambda,
        cfg,
        beta_init,
        initial_working_set,
        None,
    )?;
    Ok((beta, rss, converged, iters))
}

fn fit_stage1_greedy_screen_fallback(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y_resid: &[f32],
    candidate_rows: &[usize],
    cfg: &AlgwasConfig,
    selection_criterion: AlgwasStage1SelectCriterion,
    tau2: f64,
    ebic_gamma: f64,
) -> Result<Option<AlgwasStage1Result>, String> {
    let n = design.n_samples();
    let p = design.n_features();
    if n == 0 || p == 0 || y_resid.len() != n || candidate_rows.is_empty() {
        return Ok(None);
    }
    let cand_cap = algwas_stage1_greedy_fallback_candidates(p).min(candidate_rows.len());
    if cand_cap == 0 {
        return Ok(None);
    }
    let mut candidates = Vec::<usize>::with_capacity(cand_cap);
    let mut seen = vec![false; p];
    for &row in candidate_rows.iter().take(cand_cap) {
        if row < p && !seen[row] {
            seen[row] = true;
            candidates.push(row);
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }

    const GREEDY_BATCH_TARGET_BYTES: usize = 256usize * 1024 * 1024;
    let row_bytes_f32 = n.saturating_mul(std::mem::size_of::<f32>()).max(1usize);
    let batch_cap = (GREEDY_BATCH_TARGET_BYTES / row_bytes_f32).clamp(1usize, candidates.len());
    let single_batch = candidates.len() <= batch_cap;
    let mut batch_buf = vec![0.0_f32; batch_cap.saturating_mul(n)];
    if single_batch {
        decode_rows_resid_standardized_into_f32(design, proj, &candidates, &mut batch_buf)?;
    }
    let y64: Vec<f64> = y_resid.iter().map(|&v| v as f64).collect();
    let rss0 = dot_f32_f64(y_resid, y_resid, design.pool.as_ref());
    let bic0 = algwas_bic_from_rss_df_tau2(n, rss0, 0.0_f64, tau2);
    let ebic0 = algwas_ebic_from_bic(bic0, p, 0usize, ebic_gamma);
    let mut path = vec![AlgwasStage1PathPoint {
        lambda: 0.0_f32,
        bic: bic0,
        ebic: ebic0,
        rss: rss0,
        rss_ols: rss0,
        ols_refit_ok: true,
        nnz: 0usize,
        df: 0.0_f64,
        converged: true,
    }];
    let site_cap = cfg
        .qtn_bound
        .unwrap_or_else(|| algwas_stage1_site_cap(n))
        .min(candidates.len())
        .max(1usize);
    let patience = algwas_stage1_greedy_fallback_patience();
    let mut selected_local = Vec::<usize>::new();
    let mut selected_mask = vec![false; candidates.len()];
    let mut selected_cols_f64 = Vec::<f64>::new();
    let mut best_row_f32 = if single_batch {
        Vec::new()
    } else {
        vec![0.0_f32; n]
    };
    let mut residual = y64.clone();
    let mut best_step = 0usize;
    let mut best_score = algwas_stage1_path_score(&path[0], selection_criterion);
    let mut best_beta_local = Vec::<f64>::new();
    let mut no_improve = 0usize;

    for _step in 0..site_cap {
        let mut best_local: Option<usize> = None;
        let mut best_gain = 0.0_f64;
        if single_batch {
            for (local, row) in batch_buf[..candidates.len() * n].chunks(n).enumerate() {
                if selected_mask[local] {
                    continue;
                }
                let mut dot = 0.0_f64;
                let mut ss = 0.0_f64;
                for i in 0..n {
                    let x = row[i] as f64;
                    dot += x * residual[i];
                    ss += x * x;
                }
                if ss <= 1e-12_f64 {
                    continue;
                }
                let gain = (dot * dot) / ss;
                if gain.is_finite() && gain > best_gain {
                    best_gain = gain;
                    best_local = Some(local);
                }
            }
        } else {
            for (batch_idx, batch_cands) in candidates.chunks(batch_cap).enumerate() {
                let b0 = batch_idx * batch_cap;
                let batch_slice = &mut batch_buf[..batch_cands.len() * n];
                decode_rows_resid_standardized_into_f32(design, proj, batch_cands, batch_slice)?;
                for (bi, row) in batch_slice.chunks(n).enumerate() {
                    let local = b0 + bi;
                    if selected_mask[local] {
                        continue;
                    }
                    let mut dot = 0.0_f64;
                    let mut ss = 0.0_f64;
                    for i in 0..n {
                        let x = row[i] as f64;
                        dot += x * residual[i];
                        ss += x * x;
                    }
                    if ss <= 1e-12_f64 {
                        continue;
                    }
                    let gain = (dot * dot) / ss;
                    if gain.is_finite() && gain > best_gain {
                        best_gain = gain;
                        best_local = Some(local);
                        best_row_f32.copy_from_slice(row);
                    }
                }
            }
        }
        let Some(local) = best_local else {
            break;
        };
        if best_gain <= 0.0_f64 {
            break;
        }
        selected_mask[local] = true;
        selected_local.push(local);
        let q = selected_local.len();
        let chosen_row: &[f32] = if single_batch {
            &batch_buf[local * n..(local + 1) * n]
        } else {
            &best_row_f32
        };
        selected_cols_f64.extend(chosen_row.iter().map(|&v| v as f64));
        let mut xtx_buf = vec![0.0_f64; q * q];
        let mut xty_buf = vec![0.0_f64; q];
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                q as CblasInt,
                q as CblasInt,
                n as CblasInt,
                1.0_f64,
                selected_cols_f64.as_ptr(),
                n as CblasInt,
                selected_cols_f64.as_ptr(),
                n as CblasInt,
                0.0_f64,
                xtx_buf.as_mut_ptr(),
                q as CblasInt,
            );
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                q as CblasInt,
                1 as CblasInt,
                n as CblasInt,
                1.0_f64,
                selected_cols_f64.as_ptr(),
                n as CblasInt,
                y64.as_ptr(),
                1 as CblasInt,
                0.0_f64,
                xty_buf.as_mut_ptr(),
                1 as CblasInt,
            );
        }
        let xtx = DMatrix::<f64>::from_vec(q, q, xtx_buf);
        let xty = DVector::<f64>::from_vec(xty_buf);
        let beta = if let Some(chol) = xtx.clone().cholesky() {
            chol.solve(&xty)
        } else if let Some(sol) = xtx.lu().solve(&xty) {
            sol
        } else {
            break;
        };
        let mut fitted = vec![0.0_f64; n];
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                n as CblasInt,
                1 as CblasInt,
                q as CblasInt,
                1.0_f64,
                selected_cols_f64.as_ptr(),
                n as CblasInt,
                beta.as_slice().as_ptr(),
                1 as CblasInt,
                0.0_f64,
                fitted.as_mut_ptr(),
                1 as CblasInt,
            );
        }
        let mut rss = 0.0_f64;
        for i in 0..n {
            let r = y64[i] - fitted[i];
            residual[i] = r;
            rss += r * r;
        }
        let bic = algwas_bic_from_rss_df_tau2(n, rss, q as f64, tau2);
        let ebic = algwas_ebic_from_bic(bic, p, q, ebic_gamma);
        path.push(AlgwasStage1PathPoint {
            lambda: best_gain.sqrt() as f32,
            bic,
            ebic,
            rss,
            rss_ols: rss,
            ols_refit_ok: true,
            nnz: q,
            df: q as f64,
            converged: true,
        });
        let score = algwas_stage1_path_score(
            path.last()
                .ok_or_else(|| "ALGWAS greedy fallback path unexpectedly empty".to_string())?,
            selection_criterion,
        );
        let improve_tol = 1e-9_f64 * best_score.abs().max(1.0_f64);
        if score + improve_tol < best_score {
            best_score = score;
            best_step = q;
            best_beta_local = beta.as_slice().to_vec();
            no_improve = 0;
        } else {
            no_improve = no_improve.saturating_add(1);
            if no_improve >= patience {
                break;
            }
        }
    }
    if best_step == 0 {
        return Ok(None);
    }

    let mut beta_full = vec![0.0_f32; p];
    let mut selected_indices = Vec::<usize>::with_capacity(best_step);
    for (pos, &local) in selected_local.iter().take(best_step).enumerate() {
        let row_idx = candidates[local];
        selected_indices.push(row_idx);
        if pos < best_beta_local.len() {
            beta_full[row_idx] = best_beta_local[pos] as f32;
        }
    }
    selected_indices.sort_unstable();
    let best_bic_idx = best_stage1_path_index(&path, AlgwasStage1SelectCriterion::Bic);
    let best_ebic_idx = best_stage1_path_index(&path, AlgwasStage1SelectCriterion::Ebic);
    if std::env::var_os("JX_ALGWAS_DEBUG").is_some() {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "ALGWAS stage1 greedy fallback selected {} QTNs (best_step={}, bic={:.6e}, ebic={:.6e})",
            selected_indices.len(),
            best_step,
            path.get(best_bic_idx).map(|p| p.bic).unwrap_or(f64::NAN),
            path.get(best_ebic_idx).map(|p| p.ebic).unwrap_or(f64::NAN),
        ));
    }
    let greedy_rescued_count = selected_indices.len();
    Ok(Some(AlgwasStage1Result {
        selected_indices,
        beta: beta_full,
        lambda_best: path.get(best_step).map(|p| p.lambda).unwrap_or(0.0_f32),
        bic_best: path
            .get(best_bic_idx)
            .map(|p| p.bic)
            .unwrap_or(f64::INFINITY),
        ebic_best: path
            .get(best_ebic_idx)
            .map(|p| p.ebic)
            .unwrap_or(f64::INFINITY),
        best_step,
        path,
        converged: true,
        alasso_selected_count: 0usize,
        greedy_fallback_triggered: true,
        greedy_rescued_count,
        selection_criterion: algwas_stage1_select_criterion_name(selection_criterion),
    }))
}

#[inline]
fn active_mask_to_beta(mask: &[bool], beta_init: &[f32], n_features: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; n_features];
    for j in 0..n_features {
        if mask[j] {
            out[j] = beta_init[j];
        }
    }
    out
}

#[inline]
fn algwas_pair_r2_from_rows(
    row_i: &[f64],
    mean_i: f64,
    ss_i: f64,
    row_j: &[f64],
    mean_j: f64,
    ss_j: f64,
) -> f64 {
    if !(ss_i > 0.0_f64 && ss_j > 0.0_f64) {
        return 0.0_f64;
    }
    let mut cov = 0.0_f64;
    for idx in 0..row_i.len() {
        cov += (row_i[idx] - mean_i) * (row_j[idx] - mean_j);
    }
    let r2 = (cov * cov) / (ss_i * ss_j);
    if r2.is_finite() {
        r2.clamp(0.0_f64, 1.0_f64)
    } else {
        0.0_f64
    }
}

fn algwas_stage1_ld_prune_selected(
    design: &AlgwasPackedDesign<'_>,
    chrom: &[String],
    pos: &[i64],
    beta: &[f32],
    selected_indices: &[usize],
) -> Result<Vec<usize>, String> {
    algwas_stage1_ld_prune_selected_with_budget(
        design,
        chrom,
        pos,
        beta,
        selected_indices,
        64 * 1024 * 1024,
    )
}

fn algwas_stage1_ld_prune_selected_with_budget(
    design: &AlgwasPackedDesign<'_>,
    chrom: &[String],
    pos: &[i64],
    beta: &[f32],
    selected_indices: &[usize],
    cache_budget_bytes: usize,
) -> Result<Vec<usize>, String> {
    let k = selected_indices.len();
    if k <= 1 {
        return Ok(selected_indices.to_vec());
    }
    let r2_threshold = algwas_stage1_ld_prune_r2();
    if !(r2_threshold.is_finite() && r2_threshold > 0.0_f64) {
        return Ok(selected_indices.to_vec());
    }
    let n = design.n_samples();
    if n == 0 {
        return Ok(selected_indices.to_vec());
    }

    let mut by_chrom: HashMap<&str, Vec<usize>> = HashMap::new();
    for &gidx in selected_indices {
        by_chrom.entry(chrom[gidx].as_str()).or_default().push(gidx);
    }
    let row_bytes = n.saturating_mul(std::mem::size_of::<f64>()).max(1);
    let max_cached_rows = (cache_budget_bytes / row_bytes).max(1);
    let mut cand_buf = vec![0.0_f64; n];
    let mut cache_buf = Vec::<f64>::new();
    let mut overflow_buf = Vec::<f64>::new();
    let mut kept = Vec::<usize>::with_capacity(k);

    for (_, mut chr_candidates) in by_chrom {
        if chr_candidates.len() <= 1 {
            kept.extend_from_slice(&chr_candidates);
            continue;
        }
        chr_candidates.sort_by(|&ga, &gb| {
            beta[gb]
                .abs()
                .total_cmp(&beta[ga].abs())
                .then_with(|| chrom[ga].cmp(&chrom[gb]))
                .then_with(|| pos[ga].cmp(&pos[gb]))
                .then_with(|| ga.cmp(&gb))
        });
        let cache_cap = max_cached_rows.min(chr_candidates.len());
        let need_cache = cache_cap.saturating_mul(n);
        if cache_buf.len() < need_cache {
            cache_buf.resize(need_cache, 0.0_f64);
        }
        let mut kept_chr_idx = Vec::<usize>::with_capacity(chr_candidates.len());
        let mut kept_chr_mean = Vec::<f64>::with_capacity(chr_candidates.len());
        let mut kept_chr_ss = Vec::<f64>::with_capacity(chr_candidates.len());

        'candidate: for &global_i in &chr_candidates {
            design.decode_rows_raw_into_f64(&[global_i], &mut cand_buf)?;
            let mean_i = cand_buf.iter().sum::<f64>() / (n as f64);
            let mut ss_i = 0.0_f64;
            for &v in &cand_buf {
                let d = v - mean_i;
                ss_i += d * d;
            }
            let cached_cnt = kept_chr_idx.len().min(cache_cap);
            for c in 0..cached_cnt {
                let row_j = &cache_buf[c * n..(c + 1) * n];
                let r2 = algwas_pair_r2_from_rows(
                    &cand_buf,
                    mean_i,
                    ss_i,
                    row_j,
                    kept_chr_mean[c],
                    kept_chr_ss[c],
                );
                if r2 >= r2_threshold {
                    continue 'candidate;
                }
            }
            if kept_chr_idx.len() > cached_cnt {
                let chunk_rows = max_cached_rows;
                let mut start = cached_cnt;
                while start < kept_chr_idx.len() {
                    let end = (start + chunk_rows).min(kept_chr_idx.len());
                    let cnt = end - start;
                    let need_ov = cnt.saturating_mul(n);
                    if overflow_buf.len() < need_ov {
                        overflow_buf.resize(need_ov, 0.0_f64);
                    }
                    design.decode_rows_raw_into_f64(
                        &kept_chr_idx[start..end],
                        &mut overflow_buf[..need_ov],
                    )?;
                    for local_j in 0..cnt {
                        let pos_j = start + local_j;
                        let row_j = &overflow_buf[local_j * n..(local_j + 1) * n];
                        let r2 = algwas_pair_r2_from_rows(
                            &cand_buf,
                            mean_i,
                            ss_i,
                            row_j,
                            kept_chr_mean[pos_j],
                            kept_chr_ss[pos_j],
                        );
                        if r2 >= r2_threshold {
                            continue 'candidate;
                        }
                    }
                    start = end;
                }
            }
            let slot = kept_chr_idx.len();
            if slot < cache_cap {
                cache_buf[slot * n..(slot + 1) * n].copy_from_slice(&cand_buf);
            }
            kept_chr_idx.push(global_i);
            kept_chr_mean.push(mean_i);
            kept_chr_ss.push(ss_i);
        }
        kept.extend_from_slice(&kept_chr_idx);
    }

    kept.sort_unstable();
    Ok(kept)
}

fn fit_stage1_path_unified(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y: &[f64],
    cfg: &AlgwasConfig,
    progress_callback: Option<&Py<PyAny>>,
) -> Result<AlgwasStage1Result, String> {
    fit_stage1_path_unified_with_pool_cap(design, proj, y, cfg, progress_callback, None, None)
}

fn fit_stage1_path_unified_with_pool_cap(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y: &[f64],
    cfg: &AlgwasConfig,
    progress_callback: Option<&Py<PyAny>>,
    two_stage_override: Option<bool>,
    pool_cap_override: Option<usize>,
) -> Result<AlgwasStage1Result, String> {
    let stage1_timing = algwas_stage1_timing_enabled();
    let stage1_total_t0 = stage1_timing.then(Instant::now);
    let ebic_gamma = algwas_stage1_ebic_gamma();
    let n = design.n_samples();
    let p = design.n_features();
    let lambda_steps = cfg.lambda_steps.max(1);
    let progress_total = lambda_steps + 2;
    let selection_criterion = algwas_stage1_select_criterion();
    let selection_criterion_name = algwas_stage1_select_criterion_name(selection_criterion);
    if n == 0 || p == 0 {
        return Ok(AlgwasStage1Result {
            selected_indices: Vec::new(),
            beta: vec![0.0_f32; p],
            lambda_best: 0.0_f32,
            bic_best: f64::INFINITY,
            ebic_best: f64::INFINITY,
            best_step: 0usize,
            path: Vec::new(),
            converged: true,
            alasso_selected_count: 0usize,
            greedy_fallback_triggered: false,
            greedy_rescued_count: 0usize,
            selection_criterion: selection_criterion_name,
        });
    }

    if let Some(cb) = progress_callback {
        Python::attach(|py| -> PyResult<()> {
            py.check_signals()?;
            cb.call1(py, (0usize, progress_total))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }

    let y_t0 = stage1_timing.then(Instant::now);
    let y_resid_raw = proj.residualize_y(y)?;
    let tau2_raw = algwas_stage1_tau2_from_residuals_f32(&y_resid_raw);
    let y_scale_f64 = {
        let s = tau2_raw.sqrt();
        if s.is_finite() && s > 1e-12_f64 {
            s
        } else {
            1.0_f64
        }
    };
    let y_scale_sq = y_scale_f64 * y_scale_f64;
    let inv_y_scale = (1.0_f64 / y_scale_f64) as f32;
    let y_resid: Vec<f32> = y_resid_raw.iter().map(|&v| v * inv_y_scale).collect();
    let y_resid_f64: Vec<f64> = y_resid.iter().map(|&v| v as f64).collect();
    let y_secs = y_t0.map(|t0| t0.elapsed().as_secs_f64()).unwrap_or(0.0_f64);

    let scan_t0 = stage1_timing.then(Instant::now);
    let (diag_xtx, xty) = design.scan_diag_and_xty_residualized(proj, &y_resid)?;
    let scan_secs = scan_t0
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);
    if let Some(cb) = progress_callback {
        Python::attach(|py| -> PyResult<()> {
            py.check_signals()?;
            cb.call1(py, (1usize, progress_total))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }

    let weight_t0 = stage1_timing.then(Instant::now);
    let two_stage = two_stage_override.unwrap_or_else(algwas_stage1_two_stage_enabled);
    let adaptive_init = compute_unified_alasso_init_with_pool_cap(
        design,
        proj,
        &y_resid,
        &diag_xtx,
        &xty,
        cfg,
        two_stage,
        pool_cap_override,
    )?;
    let mut penalty_weights = adaptive_init.penalty_weights;
    let weight_secs = weight_t0
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or(0.0_f64);
    for w in &mut penalty_weights {
        if !w.is_finite() || *w <= 0.0_f32 {
            *w = 1.0_f32;
        }
    }

    let initial_working_cap = algwas_stage1_initial_working_set_cap(p);
    let mut initial_working_set = Vec::<usize>::with_capacity(initial_working_cap);
    let mut seen_seed = vec![false; p];
    for &j in &adaptive_init.seed_working_set {
        if j < p && !seen_seed[j] && initial_working_set.len() < initial_working_cap {
            seen_seed[j] = true;
            initial_working_set.push(j);
        }
    }
    if initial_working_set.len() < initial_working_cap {
        let lm_rows = select_stage1_lm_screen_rows(&xty, &diag_xtx, initial_working_cap);
        for j in lm_rows {
            if j < p && !seen_seed[j] {
                seen_seed[j] = true;
                initial_working_set.push(j);
                if initial_working_set.len() >= initial_working_cap {
                    break;
                }
            }
        }
    }
    if std::env::var_os("JX_ALGWAS_DEBUG").is_some() {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "ALGWAS stage1 unified init: two_stage={} seed={} / {} (cap={})",
            two_stage,
            initial_working_set.len(),
            p,
            initial_working_cap
        ));
    }
    if let Some(cb) = progress_callback {
        Python::attach(|py| -> PyResult<()> {
            py.check_signals()?;
            cb.call1(py, (2usize, progress_total))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }

    let lambda_min_ratio = cfg.lambda_min_ratio.clamp(1e-6_f32, 1.0_f32);
    let lambda_max = weighted_lambda_max(&xty, &penalty_weights);
    if !lambda_max.is_finite() || lambda_max <= 0.0_f32 {
        if let Some(cb) = progress_callback {
            Python::attach(|py| -> PyResult<()> {
                py.check_signals()?;
                cb.call1(py, (progress_total, progress_total))?;
                Ok(())
            })
            .map_err(|e| e.to_string())?;
        }
        let rss0 = dot_f32_f64(&y_resid_raw, &y_resid_raw, design.pool.as_ref());
        let bic0 = algwas_bic_from_rss_df_tau2(n, rss0, 0.0_f64, tau2_raw);
        let path = vec![AlgwasStage1PathPoint {
            lambda: 0.0_f32,
            bic: bic0,
            ebic: bic0,
            rss: rss0,
            rss_ols: rss0,
            ols_refit_ok: true,
            nnz: 0,
            df: 0.0_f64,
            converged: true,
        }];
        return Ok(AlgwasStage1Result {
            selected_indices: Vec::new(),
            beta: vec![0.0_f32; p],
            lambda_best: 0.0_f32,
            bic_best: path[0].bic,
            ebic_best: path[0].ebic,
            best_step: 0usize,
            path,
            converged: true,
            alasso_selected_count: 0usize,
            greedy_fallback_triggered: false,
            greedy_rescued_count: 0usize,
            selection_criterion: selection_criterion_name,
        });
    }

    let lambda_min = (lambda_max * lambda_min_ratio).max(lambda_max * 1e-6_f32);
    let lambda_span = if lambda_max > 0.0_f32 && lambda_min > 0.0_f32 {
        (lambda_min / lambda_max).max(1e-6_f32)
    } else {
        1.0_f32
    };

    let mut path = Vec::<AlgwasStage1PathPoint>::with_capacity(lambda_steps + 1);
    let rss0 = dot_f32_f64(&y_resid_raw, &y_resid_raw, design.pool.as_ref());
    let bic0 = algwas_bic_from_rss_df_tau2(n, rss0, 0.0_f64, tau2_raw);
    let ebic0 = algwas_ebic_from_bic(bic0, p, 0usize, ebic_gamma);
    path.push(AlgwasStage1PathPoint {
        lambda: 0.0_f32,
        bic: bic0,
        ebic: ebic0,
        rss: rss0,
        rss_ols: rss0,
        ols_refit_ok: true,
        nnz: 0,
        df: 0.0_f64,
        converged: true,
    });

    let early_stop_cap = algwas_stage1_site_cap(n);
    let hard_model_cap = cfg.qtn_bound.unwrap_or(early_stop_cap).min(early_stop_cap);
    let path_patience = algwas_stage1_path_patience();
    let mut warm_state: Option<AlgwasStage1WarmState> = None;
    let mut best_idx = 0usize;
    let mut best_selected_score = algwas_stage1_path_score(&path[0], selection_criterion);
    let mut best_beta_std = vec![0.0_f32; p];
    let mut best_converged = true;
    let mut no_improve = 0usize;
    let mut path_solve_secs = 0.0_f64;
    let mut last_progress_done = 2usize;

    for step in 0..lambda_steps {
        let t = if lambda_steps <= 1 {
            0.0_f32
        } else {
            step as f32 / (lambda_steps - 1) as f32
        };
        let lambda = lambda_max * lambda_span.powf(t);
        let use_seed_rows = warm_state.is_none();
        let solve_t0 = stage1_timing.then(Instant::now);
        let (beta_std, rss_unit, converged, _iters, next_warm_state) =
            solve_algwas_stage1_active_from_stats(
                design,
                proj,
                &y_resid,
                &xty,
                &diag_xtx,
                &penalty_weights,
                lambda,
                cfg,
                None,
                if use_seed_rows {
                    Some(&initial_working_set)
                } else {
                    None
                },
                warm_state.take(),
            )?;
        if let Some(t0) = solve_t0 {
            path_solve_secs += t0.elapsed().as_secs_f64();
        }
        let nnz = beta_std.iter().filter(|&&v| v != 0.0_f32).count();
        let within_model_cap = nnz <= hard_model_cap && nnz <= early_stop_cap;
        let ols_refit = if nnz == 0 {
            Some((rss_unit, 0usize))
        } else if within_model_cap && nnz < n {
            compute_stage1_bic_ols_rss_blocked(
                design,
                proj,
                next_warm_state.active_dense.as_deref(),
                &next_warm_state.active_beta,
                &beta_std,
                &y_resid_f64,
                rss_unit,
                64 * 1024 * 1024,
            )?
        } else {
            None
        };
        let lambda_orig = (lambda as f64 * y_scale_f64) as f32;
        let rss_orig = rss_unit * y_scale_sq;
        let (rss_ols_orig, df, bic, ebic, ols_refit_ok) = if let Some((rss_ols_unit, eff_rank)) = ols_refit {
            let r_ols = rss_ols_unit * y_scale_sq;
            let eff_df = eff_rank as f64;
            let b = algwas_bic_from_rss_df_tau2(n, r_ols, eff_df, tau2_raw);
            let eb = algwas_ebic_from_bic(b, p, nnz, ebic_gamma);
            (r_ols, eff_df, b, eb, true)
        } else {
            (f64::NAN, nnz as f64, f64::INFINITY, f64::INFINITY, false)
        };
        path.push(AlgwasStage1PathPoint {
            lambda: lambda_orig,
            bic,
            ebic,
            rss: rss_orig,
            rss_ols: rss_ols_orig,
            ols_refit_ok,
            nnz,
            df,
            converged,
        });
        let point_ref = path
            .last()
            .ok_or_else(|| "ALGWAS stage1 path unexpectedly empty after push".to_string())?;
        let selected_score = algwas_stage1_path_score(point_ref, selection_criterion);
        let improve_tol = 1e-9_f64 * best_selected_score.abs().max(1.0_f64);
        if converged
            && ols_refit_ok
            && within_model_cap
            && selected_score.is_finite()
            && selected_score + improve_tol < best_selected_score
        {
            best_selected_score = selected_score;
            best_idx = step + 1;
            best_beta_std.clone_from(&beta_std);
            best_converged = true;
            no_improve = 0;
        } else if converged && nnz > 0 {
            no_improve = no_improve.saturating_add(1);
        }
        warm_state = Some(next_warm_state);
        if let Some(cb) = progress_callback {
            let done = step + 3;
            last_progress_done = done;
            Python::attach(|py| -> PyResult<()> {
                py.check_signals()?;
                cb.call1(py, (done, progress_total))?;
                Ok(())
            })
            .map_err(|e| e.to_string())?;
        }
        if nnz > early_stop_cap || (best_idx > 0 && no_improve >= path_patience) {
            break;
        }
    }

    let best_bic_idx = best_stage1_path_index(&path, AlgwasStage1SelectCriterion::Bic);
    let best_ebic_idx = best_stage1_path_index(&path, AlgwasStage1SelectCriterion::Ebic);
    let best_point = path
        .get(best_idx)
        .ok_or_else(|| "ALGWAS stage1 path unexpectedly empty".to_string())?;
    let mut beta_best = vec![0.0_f32; p];
    let mut selected_indices = Vec::<usize>::new();
    for j in 0..p {
        let bj = ((best_beta_std[j] as f64) * (design.row_inv_sd[j] as f64) * y_scale_f64) as f32;
        beta_best[j] = bj;
        if bj != 0.0_f32 {
            selected_indices.push(j);
        }
    }
    if let Some(qb) = cfg.qtn_bound {
        if selected_indices.len() > qb {
            selected_indices.sort_by(|&a, &b| beta_best[b].abs().total_cmp(&beta_best[a].abs()));
            selected_indices.truncate(qb);
            selected_indices.sort_unstable();
        }
    }
    let alasso_selected_count = selected_indices.len();
    let mut result = AlgwasStage1Result {
        selected_indices,
        beta: beta_best,
        lambda_best: best_point.lambda,
        bic_best: path[best_bic_idx].bic,
        ebic_best: path[best_ebic_idx].ebic,
        best_step: best_idx,
        path,
        converged: best_converged,
        alasso_selected_count,
        greedy_fallback_triggered: false,
        greedy_rescued_count: 0usize,
        selection_criterion: selection_criterion_name,
    };
    if result.selected_indices.is_empty() && algwas_stage1_greedy_fallback_enabled() {
        result.greedy_fallback_triggered = true;
        if let Some(greedy) = fit_stage1_greedy_screen_fallback(
            design,
            proj,
            &y_resid_raw,
            &initial_working_set,
            cfg,
            selection_criterion,
            tau2_raw,
            ebic_gamma,
        )? {
            let current_score = result
                .path
                .get(result.best_step)
                .map(|point| algwas_stage1_path_score(point, selection_criterion))
                .unwrap_or(f64::INFINITY);
            let greedy_score = greedy
                .path
                .get(greedy.best_step)
                .map(|point| algwas_stage1_path_score(point, selection_criterion))
                .unwrap_or(f64::INFINITY);
            if greedy_score < current_score {
                result = greedy;
            }
        }
    }

    if let Some(t0) = stage1_total_t0 {
        let total_secs = t0.elapsed().as_secs_f64().max(1e-12_f64);
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "ALGWAS stage1 unified timing: y_resid={:.3}s ({:.1}%) scan_diag_xty={:.3}s ({:.1}%) weights={:.3}s ({:.1}%) lambda_path={:.3}s ({:.1}%) total={:.3}s",
            y_secs,
            100.0_f64 * y_secs / total_secs,
            scan_secs,
            100.0_f64 * scan_secs / total_secs,
            weight_secs,
            100.0_f64 * weight_secs / total_secs,
            path_solve_secs,
            100.0_f64 * path_solve_secs / total_secs,
            total_secs,
        ));
    }

    if let Some(cb) = progress_callback {
        let done = last_progress_done.max(progress_total);
        Python::attach(|py| -> PyResult<()> {
            py.check_signals()?;
            cb.call1(py, (done, progress_total))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }

    Ok(result)
}

const ALGWAS_DEFAULT_STAGE2_WINDOW_BP: i64 = 5_000_000;

fn algwas_stage2_window_bp() -> i64 {
    std::env::var("JX_ALGWAS_STAGE2_WINDOW_BP")
        .ok()
        .and_then(|s| s.trim().parse::<i64>().ok())
        .map(|v| v.max(0))
        .unwrap_or(ALGWAS_DEFAULT_STAGE2_WINDOW_BP)
}

fn compute_stage1_bic_ols_rss_blocked(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    active_dense: Option<&[f32]>,
    active_beta: &[f32],
    beta_std: &[f32],
    y_resid_f64: &[f64],
    rss_unit: f64,
    block_budget_bytes: usize,
) -> Result<Option<(f64, usize)>, String> {
    let n = y_resid_f64.len();
    if n == 0 {
        return Ok(None);
    }
    let nz_active_cols: Vec<usize>;
    let nonzero_rows: Vec<usize>;
    let q_ols = if active_dense.is_some() {
        nz_active_cols = active_beta
            .iter()
            .enumerate()
            .filter_map(|(k_act, &bk)| (bk != 0.0_f32).then_some(k_act))
            .collect();
        nonzero_rows = Vec::new();
        nz_active_cols.len()
    } else {
        nz_active_cols = Vec::new();
        nonzero_rows = beta_std
            .iter()
            .enumerate()
            .filter_map(|(j, &v)| (v != 0.0_f32).then_some(j))
            .collect();
        nonzero_rows.len()
    };
    if q_ols == 0 || q_ols >= n {
        return Ok(None);
    }
    let budget = block_budget_bytes.max(n.saturating_mul(std::mem::size_of::<f64>()));
    if q_ols
        .saturating_mul(q_ols)
        .saturating_mul(std::mem::size_of::<f64>())
        > budget
    {
        return Ok(None);
    }
    let block_cols = (budget / n.saturating_mul(std::mem::size_of::<f64>()).max(1)).clamp(1, q_ols);

    let mut block_a = vec![0.0_f64; block_cols.saturating_mul(n)];
    let mut block_b = if q_ols > block_cols {
        vec![0.0_f64; block_cols.saturating_mul(n)]
    } else {
        Vec::new()
    };
    let mut tmp_f32 = if active_dense.is_none() {
        vec![0.0_f32; block_cols.saturating_mul(n)]
    } else {
        Vec::new()
    };
    let mut block_gram = vec![0.0_f64; block_cols.saturating_mul(block_cols)];
    let mut xtx_buf = vec![0.0_f64; q_ols.saturating_mul(q_ols)];
    let mut xty_buf = vec![0.0_f64; q_ols];

    let load_block = |col_start: usize,
                      col_end: usize,
                      dst: &mut [f64],
                      tmp_f32: &mut [f32]| -> Result<(), String> {
        let cnt = col_end - col_start;
        if let Some(dense) = active_dense {
            for l in 0..cnt {
                let k_act = nz_active_cols[col_start + l];
                let src = &dense[k_act * n..(k_act + 1) * n];
                let out = &mut dst[l * n..(l + 1) * n];
                for i in 0..n {
                    out[i] = src[i] as f64;
                }
            }
        } else {
            let slice_f32 = &mut tmp_f32[..cnt * n];
            decode_rows_resid_standardized_into_f32(
                design,
                proj,
                &nonzero_rows[col_start..col_end],
                slice_f32,
            )?;
            for i in 0..cnt * n {
                dst[i] = slice_f32[i] as f64;
            }
        }
        Ok(())
    };

    let mut i0 = 0usize;
    while i0 < q_ols {
        let i1 = (i0 + block_cols).min(q_ols);
        let ci = i1 - i0;
        load_block(i0, i1, &mut block_a, &mut tmp_f32)?;
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                ci as CblasInt,
                1 as CblasInt,
                n as CblasInt,
                1.0_f64,
                block_a.as_ptr(),
                n as CblasInt,
                y_resid_f64.as_ptr(),
                1 as CblasInt,
                0.0_f64,
                xty_buf[i0..i1].as_mut_ptr(),
                1 as CblasInt,
            );
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                ci as CblasInt,
                ci as CblasInt,
                n as CblasInt,
                1.0_f64,
                block_a.as_ptr(),
                n as CblasInt,
                block_a.as_ptr(),
                n as CblasInt,
                0.0_f64,
                block_gram.as_mut_ptr(),
                ci as CblasInt,
            );
        }
        for r in 0..ci {
            for c in 0..ci {
                xtx_buf[(i0 + r) * q_ols + (i0 + c)] = block_gram[r * ci + c];
            }
        }
        let mut j0 = i1;
        while j0 < q_ols {
            let j1 = (j0 + block_cols).min(q_ols);
            let cj = j1 - j0;
            load_block(j0, j1, &mut block_b, &mut tmp_f32)?;
            unsafe {
                cblas_dgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    ci as CblasInt,
                    cj as CblasInt,
                    n as CblasInt,
                    1.0_f64,
                    block_a.as_ptr(),
                    n as CblasInt,
                    block_b.as_ptr(),
                    n as CblasInt,
                    0.0_f64,
                    block_gram.as_mut_ptr(),
                    cj as CblasInt,
                );
            }
            for r in 0..ci {
                for c in 0..cj {
                    let v = block_gram[r * cj + c];
                    xtx_buf[(i0 + r) * q_ols + (j0 + c)] = v;
                    xtx_buf[(j0 + c) * q_ols + (i0 + r)] = v;
                }
            }
            j0 = j1;
        }
        i0 = i1;
    }

    let xtx_ols = DMatrix::<f64>::from_vec(q_ols, q_ols, xtx_buf.clone());
    let xty_ols = DVector::<f64>::from_column_slice(&xty_buf);
    let beta_and_rank_opt = xtx_ols
        .cholesky()
        .and_then(|c| {
            let l = c.l();
            let mut d_min = f64::INFINITY;
            let mut d_max = 0.0_f64;
            for k in 0..q_ols {
                let v = l[(k, k)].abs();
                if !v.is_finite() {
                    return None;
                }
                d_min = d_min.min(v);
                d_max = d_max.max(v);
            }
            if d_max > 0.0_f64 && d_min > 1e-6_f64 * d_max {
                Some((c.solve(&xty_ols), q_ols))
            } else {
                None
            }
        })
        .or_else(|| {
            pinv_xtx_with_rank(&xtx_buf, q_ols).ok().and_then(|(ixx, rank)| {
                if rank == 0 {
                    return None;
                }
                let mut b = vec![0.0_f64; q_ols];
                matvec_row_major(&ixx, q_ols, xty_ols.as_slice(), &mut b);
                Some((DVector::<f64>::from_vec(b), rank.min(q_ols)))
            })
        });
    let Some((beta_ols, eff_rank)) = beta_and_rank_opt else {
        return Ok(None);
    };

    let mut fitted = vec![0.0_f64; n];
    if q_ols <= block_cols {
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                n as CblasInt,
                1 as CblasInt,
                q_ols as CblasInt,
                1.0_f64,
                block_a.as_ptr(),
                n as CblasInt,
                beta_ols.as_slice().as_ptr(),
                1 as CblasInt,
                0.0_f64,
                fitted.as_mut_ptr(),
                1 as CblasInt,
            );
        }
    } else {
        let mut b0 = 0usize;
        while b0 < q_ols {
            let b1 = (b0 + block_cols).min(q_ols);
            let cb = b1 - b0;
            load_block(b0, b1, &mut block_a, &mut tmp_f32)?;
            unsafe {
                cblas_dgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_TRANS,
                    CBLAS_NO_TRANS,
                    n as CblasInt,
                    1 as CblasInt,
                    cb as CblasInt,
                    1.0_f64,
                    block_a.as_ptr(),
                    n as CblasInt,
                    beta_ols.as_slice()[b0..b1].as_ptr(),
                    1 as CblasInt,
                    1.0_f64,
                    fitted.as_mut_ptr(),
                    1 as CblasInt,
                );
            }
            b0 = b1;
        }
    }
    let mut rss_ols = 0.0_f64;
    for i in 0..n {
        let d = y_resid_f64[i] - fitted[i];
        rss_ols += d * d;
    }
    let rss_tol = 1e-4_f64 * rss_unit.max(1.0_f64) + 1e-8_f64;
    if rss_ols.is_finite() && rss_ols <= rss_unit + rss_tol {
        Ok(Some((rss_ols.max(0.0_f64), eff_rank)))
    } else {
        Ok(None)
    }
}

struct Stage2BackgroundModel {
    u_basis: Vec<f64>,
    rank: usize,
    y_resid: Vec<f64>,
    rss: f64,
    df: i32,
}

#[cfg_attr(not(test), allow(dead_code))]
fn compute_background_gram_and_rhs(
    y: &[f64],
    x_bg: &[f64],
    n: usize,
    q: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if n == 0 || q == 0 {
        return Err("background model requires non-empty X".to_string());
    }
    if x_bg.len() != n.saturating_mul(q) {
        return Err("background X shape mismatch".to_string());
    }
    let mut xtx = vec![0.0_f64; q * q];
    let mut xty = vec![0.0_f64; q];
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            q as CblasInt,
            q as CblasInt,
            n as CblasInt,
            1.0_f64,
            x_bg.as_ptr(),
            q as CblasInt,
            x_bg.as_ptr(),
            q as CblasInt,
            0.0_f64,
            xtx.as_mut_ptr(),
            q as CblasInt,
        );
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            q as CblasInt,
            1 as CblasInt,
            n as CblasInt,
            1.0_f64,
            x_bg.as_ptr(),
            q as CblasInt,
            y.as_ptr(),
            1 as CblasInt,
            0.0_f64,
            xty.as_mut_ptr(),
            1 as CblasInt,
        );
    }
    Ok((xtx, xty))
}

fn build_stage2_background_model(
    y: &[f64],
    x_bg_full: &[f64],
    xtx_full: &[f64],
    xty_full: &[f64],
    n: usize,
    q_total: usize,
    kept_cols: Vec<usize>,
) -> Result<Stage2BackgroundModel, String> {
    let _ = (xtx_full, xty_full);
    let q_sub = kept_cols.len();
    if n == 0 || q_sub == 0 {
        return Err("background model requires non-empty X".to_string());
    }
    let is_identity_cols = q_sub == q_total && kept_cols.iter().enumerate().all(|(i, &c)| i == c);
    let mut x_sub_owned = Vec::<f64>::new();
    let x_sub_slice: &[f64] = if is_identity_cols {
        x_bg_full
    } else {
        x_sub_owned.resize(n.saturating_mul(q_sub), 0.0_f64);
        for i in 0..n {
            let src = &x_bg_full[i * q_total..(i + 1) * q_total];
            let dst = &mut x_sub_owned[i * q_sub..(i + 1) * q_sub];
            for (a, &col) in kept_cols.iter().enumerate() {
                dst[a] = src[col];
            }
        }
        &x_sub_owned
    };
    let has_intercept_col0 = kept_cols.first().copied() == Some(0);
    let svd = scaled_design_svd(x_sub_slice, n, q_sub, has_intercept_col0)?;
    let eff_rank = svd.rank;
    if eff_rank == 0 {
        return Err("background model has zero effective rank".to_string());
    }
    if n <= eff_rank {
        return Err(format!(
            "n too small for background model: n={n}, rank={eff_rank} (q={q_sub})"
        ));
    }
    let mut uty = vec![0.0_f64; eff_rank];
    let mut fit = vec![0.0_f64; n];
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            eff_rank as CblasInt,
            1 as CblasInt,
            n as CblasInt,
            1.0_f64,
            svd.u_basis.as_ptr(),
            eff_rank as CblasInt,
            y.as_ptr(),
            1 as CblasInt,
            0.0_f64,
            uty.as_mut_ptr(),
            1 as CblasInt,
        );
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            n as CblasInt,
            1 as CblasInt,
            eff_rank as CblasInt,
            1.0_f64,
            svd.u_basis.as_ptr(),
            eff_rank as CblasInt,
            uty.as_ptr(),
            1 as CblasInt,
            0.0_f64,
            fit.as_mut_ptr(),
            1 as CblasInt,
        );
    }
    let mut y_resid = vec![0.0_f64; n];
    let mut rss = 0.0_f64;
    for i in 0..n {
        let d = y[i] - fit[i];
        y_resid[i] = d;
        rss += d * d;
    }
    Ok(Stage2BackgroundModel {
        u_basis: svd.u_basis,
        rank: eff_rank,
        y_resid,
        rss,
        df: (n as i32) - (eff_rank as i32),
    })
}

struct Stage2SubspaceModel {
    rank: usize,
    /// Row-major (rank x r0) matrix W^T = U_sub^T U_0.
    q_sub_to_full: Vec<f64>,
    /// Length r0 vector (I - W W^T) (U_0^T y), so y_resid_sub = y_resid_0 + U_0 delta_y.
    delta_y: Vec<f64>,
    rss: f64,
    df: i32,
}

fn decode_packed_rows_to_sample_major_mean_imputed(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    sample_idx: &[usize],
    row_flip: &[bool],
    row_maf: &[f32],
) -> Result<Vec<f64>, String> {
    if bytes_per_snp == 0 {
        return Err("invalid bytes_per_snp=0 in mean-imputed packed decode".to_string());
    }
    if packed_flat.len() % bytes_per_snp != 0 {
        return Err("packed length is not divisible by bytes_per_snp".to_string());
    }
    let k = row_flip.len();
    if row_maf.len() != k {
        return Err("row_maf length mismatch in mean-imputed packed decode".to_string());
    }
    if packed_flat.len() / bytes_per_snp < k {
        return Err("packed buffer shorter than requested row count".to_string());
    }
    let n = sample_idx.len();
    let mut out = vec![0.0_f64; n.saturating_mul(k)];
    for col in 0..k {
        let row = &packed_flat[col * bytes_per_snp..(col + 1) * bytes_per_snp];
        let flip = row_flip[col];
        let mean_g = (2.0_f64 * row_maf[col] as f64).max(0.0_f64);
        for (i, &sidx) in sample_idx.iter().enumerate() {
            let b = row[sidx >> 2];
            let code = (b >> ((sidx & 3) * 2)) & 0b11;
            let mut gv = match decode_plink_bed_hardcall(code) {
                Some(v) => v,
                None => mean_g,
            };
            if flip && code != 0b01 {
                gv = 2.0_f64 - gv;
            }
            out[i * k + col] = gv;
        }
    }
    Ok(out)
}

#[inline]
fn stage2_gpu_needs_f64_recheck(ss_val: f64, b22_raw: f64) -> bool {
    !b22_raw.is_finite()
        || b22_raw <= 1e-2_f64
        || (ss_val.is_finite() && ss_val > 0.0_f64 && b22_raw <= ss_val * 1e-4_f64)
}

fn compute_stage2_single_row_f64(
    packed_row: &[u8],
    flip: bool,
    maf: f32,
    sample_indices: &[usize],
    mask_id: usize,
    full_bg: &Stage2BackgroundModel,
    subspace_models: &[Stage2SubspaceModel],
) -> [f64; 5] {
    let n = sample_indices.len();
    let bg0_rank = full_bg.rank;
    let bg0_u = &full_bg.u_basis;
    let y_resid = &full_bg.y_resid;
    let mean_g = (2.0_f64 * maf as f64).max(0.0_f64);
    let mut geno_row = vec![0.0_f64; n];
    let mut sy_resid_0 = 0.0_f64;
    let mut ug_row = vec![0.0_f64; bg0_rank];
    for (sample_local, &sidx) in sample_indices.iter().enumerate() {
        let b = packed_row[sidx >> 2];
        let code = (b >> ((sidx & 3) * 2)) & 0b11;
        let mut gv = match decode_plink_bed_hardcall(code) {
            Some(v) => v,
            None => mean_g,
        };
        if flip && code != 0b01 {
            gv = 2.0_f64 - gv;
        }
        geno_row[sample_local] = gv;
        sy_resid_0 += gv * y_resid[sample_local];
        if bg0_rank > 0 {
            let u_row = &bg0_u[sample_local * bg0_rank..(sample_local + 1) * bg0_rank];
            for r in 0..bg0_rank {
                ug_row[r] += gv * u_row[r];
            }
        }
    }
    let mut s_resid = 0.0_f64;
    for s in 0..n {
        let mut proj = 0.0_f64;
        if bg0_rank > 0 {
            let u_row = &bg0_u[s * bg0_rank..(s + 1) * bg0_rank];
            for r in 0..bg0_rank {
                proj += u_row[r] * ug_row[r];
            }
        }
        let d = geno_row[s] - proj;
        s_resid += d * d;
    }
    let (b22_raw, sy_resid, bg_rss, df) = if mask_id == 0 {
        (s_resid, sy_resid_0, full_bg.rss, full_bg.df - 1)
    } else {
        let sub = &subspace_models[mask_id];
        let r_sub = sub.rank;
        let mut sy_sub = sy_resid_0;
        for c in 0..bg0_rank {
            sy_sub += ug_row[c] * sub.delta_y[c];
        }
        let mut delta_g = ug_row;
        for a in 0..r_sub {
            let q_row = &sub.q_sub_to_full[a * bg0_rank..(a + 1) * bg0_rank];
            let mut coeff = 0.0_f64;
            for c in 0..bg0_rank {
                coeff += q_row[c] * delta_g[c];
            }
            for c in 0..bg0_rank {
                delta_g[c] -= q_row[c] * coeff;
            }
        }
        for &dg in &delta_g {
            s_resid += dg * dg;
        }
        (s_resid, sy_sub, sub.rss, sub.df - 1)
    };
    if !b22_raw.is_finite() || b22_raw <= 1e-8_f64 || df <= 0 {
        return [f64::NAN; 5];
    }
    let beta_snp = sy_resid / b22_raw;
    let rss_full = (bg_rss - (sy_resid * beta_snp)).max(0.0_f64);
    let ve = rss_full / (df as f64);
    if !ve.is_finite() {
        return [f64::NAN; 5];
    }
    let se_snp = (ve / b22_raw).sqrt();
    if !beta_snp.is_finite() || !se_snp.is_finite() || se_snp <= 0.0 {
        return [f64::NAN; 5];
    }
    let t = beta_snp / se_snp;
    let pwald = student_t_p_two_sided(t, df);
    let stat = chi2_stat_df1_from_sf(pwald);
    [beta_snp, se_snp, stat, pwald, f64::NAN]
}

fn build_stage2_subspace_model(
    c_full: &[f64],
    cy: &[f64],
    n: usize,
    r0: usize,
    q_total: usize,
    full_rss: f64,
    kept_cols: &[usize],
) -> Result<Stage2SubspaceModel, String> {
    let q_sub = kept_cols.len();
    if n == 0 || r0 == 0 || q_sub == 0 {
        return Err("stage2 subspace model requires non-empty basis and columns".to_string());
    }
    let mut c_sub = DMatrix::<f64>::zeros(r0, q_sub);
    for (a, &col) in kept_cols.iter().enumerate() {
        for r in 0..r0 {
            c_sub[(r, a)] = c_full[r * q_total + col];
        }
    }
    let svd = c_sub.svd(true, false);
    let u = svd
        .u
        .ok_or_else(|| "subspace SVD failed to produce U".to_string())?;
    let smax = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = 1e-12_f64 * smax.max(1.0_f64);
    let kept_sv: Vec<usize> = (0..svd.singular_values.len())
        .filter(|&i| {
            let s = svd.singular_values[i];
            s.is_finite() && s > tol
        })
        .collect();
    let r_sub = kept_sv.len();
    if r_sub == 0 {
        return Err("stage2 subspace model has zero effective rank".to_string());
    }
    if n <= r_sub {
        return Err(format!(
            "n too small for background model: n={n}, rank={r_sub} (q={q_sub})"
        ));
    }
    // q_sub_to_full is W^T in row-major (r_sub x r0).
    let mut q_sub_to_full = vec![0.0_f64; r_sub.saturating_mul(r0)];
    let mut wt_cy = vec![0.0_f64; r_sub];
    for (a, &k_idx) in kept_sv.iter().enumerate() {
        let dst = &mut q_sub_to_full[a * r0..(a + 1) * r0];
        let mut acc = 0.0_f64;
        for r in 0..r0 {
            let w_ra = u[(r, k_idx)];
            dst[r] = w_ra;
            acc += w_ra * cy[r];
        }
        wt_cy[a] = acc;
    }
    let mut delta_y = cy.to_vec();
    for a in 0..r_sub {
        let w_row = &q_sub_to_full[a * r0..(a + 1) * r0];
        let coeff = wt_cy[a];
        for r in 0..r0 {
            delta_y[r] -= w_row[r] * coeff;
        }
    }
    let delta_y_ss: f64 = delta_y.iter().map(|&v| v * v).sum();
    Ok(Stage2SubspaceModel {
        rank: r_sub,
        q_sub_to_full,
        delta_y,
        rss: full_rss + delta_y_ss,
        df: (n as i32) - (r_sub as i32),
    })
}

enum AlgwasVariantMetaSource<'a> {
    InMemory {
        snp: &'a [String],
        allele0: &'a [String],
        allele1: &'a [String],
    },
    Stream {
        stream: BimSelectedFieldStream,
        source_row_indices: Option<&'a [usize]>,
    },
}

#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn write_stage2_tsv(
    y: &[f64],
    x_cov: &[f64],
    chrom: &[String],
    pos: &[i64],
    snp: &[String],
    allele0: &[String],
    allele1: &[String],
    packed: Cow<'_, [u8]>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_missing: &[f32],
    out_tsv: &str,
    sample_indices: &[usize],
    row_indices: Option<&[usize]>,
    selected_indices: &[usize],
    threads: usize,
    step: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    pseudo_tsv: Option<&str>,
    stage2_window_bp: i64,
) -> Result<(usize, usize, usize), String> {
    let bytes_per_snp = n_samples.div_ceil(4);
    let source = FarmcpuPackedSource::slice(packed.as_ref(), bytes_per_snp)?;
    write_stage2_tsv_from_source(
        y,
        x_cov,
        chrom,
        pos,
        AlgwasVariantMetaSource::InMemory {
            snp,
            allele0,
            allele1,
        },
        &source,
        n_samples,
        row_flip,
        row_maf,
        row_missing,
        out_tsv,
        sample_indices,
        row_indices,
        selected_indices,
        threads,
        step,
        progress_callback,
        progress_every,
        pseudo_tsv,
        stage2_window_bp,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_stage2_tsv_from_source(
    y: &[f64],
    x_cov: &[f64],
    chrom: &[String],
    pos: &[i64],
    variant_meta: AlgwasVariantMetaSource<'_>,
    packed_source: &FarmcpuPackedSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_missing: &[f32],
    out_tsv: &str,
    sample_indices: &[usize],
    row_indices: Option<&[usize]>,
    selected_indices: &[usize],
    threads: usize,
    step: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    pseudo_tsv: Option<&str>,
    stage2_window_bp: i64,
    stage1_gpu_handoff: Option<(AlgwasGpuCache, Vec<f32>)>,
) -> Result<(usize, usize, usize), String> {
    let stage2_timing = algwas_stage2_timing_enabled();
    let stage2_t0 = stage2_timing.then(Instant::now);
    let n = y.len();
    let p_cov = if n == 0 { 0 } else { x_cov.len() / n };
    if x_cov.len() != n.saturating_mul(p_cov) {
        return Err("x_cov shape mismatch".to_string());
    }
    let q_base = 1usize.saturating_add(p_cov);
    let k = selected_indices.len();
    let q_total = q_base + k;
    if chrom.len() != row_flip.len()
        || pos.len() != row_flip.len()
        || row_maf.len() != row_flip.len()
        || row_missing.len() != row_flip.len()
    {
        return Err("metadata length mismatch".to_string());
    }
    if let AlgwasVariantMetaSource::InMemory {
        snp,
        allele0,
        allele1,
    } = &variant_meta
    {
        if snp.len() != row_flip.len()
            || allele0.len() != row_flip.len()
            || allele1.len() != row_flip.len()
        {
            return Err("metadata length mismatch".to_string());
        }
    }
    if sample_indices.len() != n {
        return Err("sample index length mismatch".to_string());
    }
    let m = row_indices.map(|v| v.len()).unwrap_or(row_flip.len());
    for &qidx in selected_indices {
        if qidx >= m {
            return Err(format!("selected QTN index {qidx} out of bounds (m={m})"));
        }
    }
    if let Some(cb) = progress_callback.as_ref() {
        Python::attach(|py| -> PyResult<()> {
            py.check_signals()?;
            cb.call1(py, (0usize, m))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }
    let bytes_per_snp = n_samples.div_ceil(4);
    let mut x_bg = vec![0.0_f64; n * q_total];
    for i in 0..n {
        x_bg[i * q_total] = 1.0_f64;
        if p_cov > 0 {
            let src = &x_cov[i * p_cov..(i + 1) * p_cov];
            let dst = &mut x_bg[i * q_total + 1..i * q_total + q_base];
            dst.copy_from_slice(src);
        }
    }
    if k > 0 {
        let mut qtn_src_rows = Vec::with_capacity(k);
        let mut qtn_flip = Vec::with_capacity(k);
        let mut qtn_maf = Vec::with_capacity(k);
        for &qidx in selected_indices {
            qtn_src_rows.push(row_indices.map(|v| v[qidx]).unwrap_or(qidx));
            qtn_flip.push(row_flip[qidx]);
            qtn_maf.push(row_maf[qidx]);
        }
        let mut qtn_packed = vec![0u8; k.saturating_mul(bytes_per_snp)];
        packed_source.read_rows_packed_into(None, &qtn_src_rows, &mut qtn_packed)?;
        let qtn_rows = decode_packed_rows_to_sample_major_mean_imputed(
            &qtn_packed,
            bytes_per_snp,
            sample_indices,
            &qtn_flip,
            &qtn_maf,
        )?;
        for i in 0..n {
            let src = &qtn_rows[i * k..(i + 1) * k];
            let dst = &mut x_bg[i * q_total + q_base..(i + 1) * q_total];
            dst.copy_from_slice(src);
        }
    }

    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let t_bg_init = stage2_t0.map(|_| Instant::now());
    let full_bg = build_stage2_background_model(
        y,
        &x_bg,
        &[],
        &[],
        n,
        q_total,
        (0..q_total).collect(),
    )?;
    let bg_init_secs = t_bg_init.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let bg0_u = &full_bg.u_basis;
    let bg0_rank = full_bg.rank;
    let y_resid = &full_bg.y_resid;

    let t_masks = stage2_t0.map(|_| Instant::now());
    let mut row_mask_id: Vec<u32> = vec![0u32; m];
    let mut unique_kept_cols: Vec<Vec<usize>> = Vec::new();
    let window_bp_u64 = stage2_window_bp.max(0) as u64;
    if k > 0 {
        let mut qtn_by_chrom: HashMap<&str, Vec<(usize, i64, usize)>> = HashMap::new();
        for (j, &qidx) in selected_indices.iter().enumerate() {
            qtn_by_chrom
                .entry(chrom[qidx].as_str())
                .or_default()
                .push((j, pos[qidx], qidx));
        }
        let mut mask_cache: HashMap<Vec<usize>, u32> = HashMap::new();
        let mut excluded_j: Vec<usize> = Vec::with_capacity(k);
        for idx in 0..m {
            let Some(chr_qtns) = qtn_by_chrom.get(chrom[idx].as_str()) else {
                continue;
            };
            excluded_j.clear();
            let snp_pos = pos[idx];
            for &(j, qpos, qidx) in chr_qtns {
                if qidx == idx || snp_pos.abs_diff(qpos) <= window_bp_u64 {
                    excluded_j.push(j);
                }
            }
            if excluded_j.is_empty() {
                continue;
            }
            let mid = if let Some(&existing) = mask_cache.get(&excluded_j) {
                existing
            } else {
                let mut kept_cols = Vec::with_capacity(q_total - excluded_j.len());
                kept_cols.extend(0..q_base);
                for j in 0..k {
                    if !excluded_j.contains(&j) {
                        kept_cols.push(q_base + j);
                    }
                }
                let new_id = (unique_kept_cols.len() + 1) as u32;
                unique_kept_cols.push(kept_cols);
                mask_cache.insert(excluded_j.clone(), new_id);
                new_id
            };
            row_mask_id[idx] = mid;
        }
    }
    let mut subspace_models: Vec<Stage2SubspaceModel> = Vec::with_capacity(unique_kept_cols.len() + 1);
    subspace_models.push(Stage2SubspaceModel {
        rank: bg0_rank,
        q_sub_to_full: Vec::new(),
        delta_y: Vec::new(),
        rss: full_bg.rss,
        df: full_bg.df,
    });
    if !unique_kept_cols.is_empty() && bg0_rank > 0 {
        // Build centered & unit-norm design columns matching `scaled_design_svd(..., true)`
        // before projecting onto U_0 so shifted/scaled covariates never suffer cancellation.
        let mut x_tilde = vec![0.0_f64; n.saturating_mul(q_total)];
        let mut ss0 = 0.0_f64;
        for i in 0..n {
            let v = x_bg[i * q_total];
            ss0 += v * v;
        }
        if ss0.is_finite() && ss0 > 0.0_f64 {
            let inv_nrm = 1.0_f64 / ss0.sqrt();
            for i in 0..n {
                x_tilde[i * q_total] = x_bg[i * q_total] * inv_nrm;
            }
        }
        for c in 1..q_total {
            let mut sum = 0.0_f64;
            for i in 0..n {
                sum += x_bg[i * q_total + c];
            }
            let mean = sum / (n as f64);
            let mut ss = 0.0_f64;
            for i in 0..n {
                let v = x_bg[i * q_total + c] - mean;
                ss += v * v;
            }
            if ss.is_finite() && ss > 0.0_f64 {
                let inv_nrm = 1.0_f64 / ss.sqrt();
                for i in 0..n {
                    x_tilde[i * q_total + c] = (x_bg[i * q_total + c] - mean) * inv_nrm;
                }
            }
        }
        let mut c_full = vec![0.0_f64; bg0_rank.saturating_mul(q_total)];
        let mut cy = vec![0.0_f64; bg0_rank];
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                bg0_rank as CblasInt,
                q_total as CblasInt,
                n as CblasInt,
                1.0_f64,
                bg0_u.as_ptr(),
                bg0_rank as CblasInt,
                x_tilde.as_ptr(),
                q_total as CblasInt,
                0.0_f64,
                c_full.as_mut_ptr(),
                q_total as CblasInt,
            );
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                bg0_rank as CblasInt,
                1 as CblasInt,
                n as CblasInt,
                1.0_f64,
                bg0_u.as_ptr(),
                bg0_rank as CblasInt,
                y.as_ptr(),
                1 as CblasInt,
                0.0_f64,
                cy.as_mut_ptr(),
                1 as CblasInt,
            );
        }
        let build_all = || -> Result<Vec<Stage2SubspaceModel>, String> {
            unique_kept_cols
                .par_iter()
                .map(|kept| {
                    build_stage2_subspace_model(
                        &c_full,
                        &cy,
                        n,
                        bg0_rank,
                        q_total,
                        full_bg.rss,
                        kept,
                    )
                })
                .collect()
        };
        let built = if let Some(pl) = &pool {
            pl.install(build_all)?
        } else {
            build_all()?
        };
        subspace_models.extend(built);
    }
    let masks_secs = t_masks.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let unique_masks_count = unique_kept_cols.len();

    let qtn_lookup: HashMap<usize, usize> = selected_indices
        .iter()
        .enumerate()
        .map(|(j, &idx)| (idx, j))
        .collect();
    let step = step.max(1);
    let progress_block = if progress_every == 0 {
        step
    } else {
        progress_every.max(1)
    };
    enum AlgwasStage2Gpu {
        Resident {
            cache: AlgwasGpuCache,
            row_inv_sd: Vec<f32>,
            rhs: Bed2BitRhsMatrix,
            r_bg: usize,
            rhs_cols: usize,
        },
        Stream {
            ctx: Arc<Bed2BitGpuContext>,
            rhs: Bed2BitRhsMatrix,
            r_bg: usize,
            rhs_cols: usize,
        },
    }

    let sample_identity = is_identity_indices(sample_indices, n_samples);
    let mut gpu_stage2 = if algwas_gpu_enabled() && m >= 4096 && bg0_rank > 0 {
        let r_bg = bg0_rank;
        let rhs_cols = r_bg + 1;
        let mut rhs_sub = vec![0.0_f32; n.saturating_mul(rhs_cols)];
        let bg0_y = y_resid;
        for s in 0..n {
            let u_row = &bg0_u[s * r_bg..(s + 1) * r_bg];
            for out_c in 0..r_bg {
                rhs_sub[s * rhs_cols + out_c] = u_row[out_c] as f32;
            }
            rhs_sub[s * rhs_cols + r_bg] = bg0_y[s] as f32;
        }
        if let Some((cache, row_inv_sd)) = stage1_gpu_handoff {
            if let Ok(rhs) = cache.ctx.prepare_rhs_with_sample_idx_f32(
                &rhs_sub,
                n_samples,
                rhs_cols,
                sample_identity,
                sample_indices,
            ) {
                if cache.mat.is_some()
                    && cache.resident_rows > 0
                    && cache
                        .row_ss_std
                        .as_ref()
                        .map(|v| v.len() >= cache.resident_rows)
                        .unwrap_or(false)
                    && row_inv_sd.len() == m
                    && cache.n_samples_full == n_samples
                {
                    Some(AlgwasStage2Gpu::Resident {
                        cache,
                        row_inv_sd,
                        rhs,
                        r_bg,
                        rhs_cols,
                    })
                } else {
                    Some(AlgwasStage2Gpu::Stream {
                        ctx: cache.ctx,
                        rhs,
                        r_bg,
                        rhs_cols,
                    })
                }
            } else {
                None
            }
        } else {
            Bed2BitGpuContext::maybe_for_workload(m, n, rhs_cols)
                .ok()
                .flatten()
                .and_then(|ctx| {
                    ctx.prepare_rhs_with_sample_idx_f32(
                        &rhs_sub,
                        n_samples,
                        rhs_cols,
                        sample_identity,
                        sample_indices,
                    )
                    .ok()
                    .map(|rhs| AlgwasStage2Gpu::Stream {
                        ctx,
                        rhs,
                        r_bg,
                        rhs_cols,
                    })
                })
        }
    } else {
        None
    };

    let cpu_stage2_rows = algwas_stage2_block_rows(step, n, q_total, 5usize);
    let stage2_rows = match gpu_stage2 {
        Some(AlgwasStage2Gpu::Resident { .. }) => std::env::var("JX_ALGWAS_STAGE2_BLOCK_ROWS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(ALGWAS_GPU_SLAB_ROWS)
            .min(m.max(1))
            .max(1),
        Some(AlgwasStage2Gpu::Stream { .. }) => std::env::var("JX_ALGWAS_STAGE2_BLOCK_ROWS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| algwas_slab_rows(m, bytes_per_snp))
            .min(m.max(1))
            .max(1),
        None => cpu_stage2_rows,
    };
    let writer = AsyncTsvWriter::with_config(
        out_tsv,
        b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\n",
        64 * 1024 * 1024,
        4,
    )?;

    let pseudo_writer = if let Some(path) = pseudo_tsv {
        if k > 0 {
            Some(AsyncTsvWriter::with_config(
                path,
                b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\n",
                16 * 1024 * 1024,
                4,
            )?)
        } else {
            if std::path::Path::new(path).exists() {
                let _ = std::fs::remove_file(path);
            }
            None
        }
    } else {
        None
    };

    let row_stride = 5usize;
    let mut geno_block = if gpu_stage2.is_some() {
        Vec::new()
    } else {
        vec![0.0_f64; stage2_rows * n]
    };
    let mut ug_block = if gpu_stage2.is_some() {
        Vec::new()
    } else {
        vec![0.0_f64; stage2_rows * bg0_rank]
    };
    let mut sy_block = vec![0.0_f64; stage2_rows];
    let mut ss_block = vec![0.0_f64; stage2_rows];
    let mut out_block = vec![0.0_f64; stage2_rows * row_stride];
    let mut gx_f32_block = Vec::<f32>::new();
    let mut gpu_luts = Vec::<f32>::new();
    let mut gpu_ridx_u32 = Vec::<u32>::new();
    let initial_gpu_active = gpu_stage2.is_some();
    let initial_gpu_tag: String = match gpu_stage2.as_ref() {
        Some(AlgwasStage2Gpu::Resident { cache, .. }) => cache.ctx.backend_tag().to_string(),
        Some(AlgwasStage2Gpu::Stream { ctx, .. }) => ctx.backend_tag().to_string(),
        None => "cpu".to_string(),
    };
    let initial_resident_rows = match gpu_stage2.as_ref() {
        Some(AlgwasStage2Gpu::Resident { cache, .. }) => cache.resident_rows.min(m),
        _ => 0,
    };
    let mut stage2_async_used = false;
    let mut gpu_ok_chunks: u64 = 0;
    let mut gpu_fallback_chunks: u64 = 0;
    let mut stage2_decode_secs = 0.0_f64;
    let mut stage2_proj_secs = 0.0_f64;
    let mut stage2_assoc_secs = 0.0_f64;
    let mut stage2_tsv_secs = 0.0_f64;
    let mut packed_slab = if matches!(gpu_stage2, Some(AlgwasStage2Gpu::Resident { .. }))
        && initial_resident_rows >= m
    {
        Vec::new()
    } else {
        vec![0u8; stage2_rows.saturating_mul(bytes_per_snp)]
    };
    let mut src_rows_block = Vec::<usize>::with_capacity(stage2_rows);
    let mut scan_reader = packed_source.open_scan_reader()?;
    let mut written_rows = 0usize;

    let (in_mem_meta, stream_meta) = match variant_meta {
        AlgwasVariantMetaSource::InMemory {
            snp,
            allele0,
            allele1,
        } => (Some((snp, allele0, allele1)), None),
        AlgwasVariantMetaSource::Stream {
            stream,
            source_row_indices,
        } => (None, Some((stream, source_row_indices))),
    };

    struct AlgwasStage2OutputBlock {
        row_start: usize,
        rows: usize,
        stats: Vec<f64>,
        streamed_meta: Option<(Vec<String>, Vec<String>, Vec<String>)>,
    }

    let has_pseudo_writer = pseudo_writer.is_some();
    let pool_for_out = pool.clone();
    let next_stage2_chunk_len = move |pos: usize| -> usize {
        let mut c = std::cmp::min(stage2_rows, m - pos);
        if initial_resident_rows > 0 && pos < initial_resident_rows && pos + c > initial_resident_rows {
            c = initial_resident_rows - pos;
        }
        c
    };
    let pseudo_rows: usize = std::thread::scope(|s| -> Result<usize, String> {
        let bim_rx = if let Some((mut stream, meta_row_indices)) = stream_meta {
            let (tx, rx) = std::sync::mpsc::sync_channel::<
                Result<(Vec<String>, Vec<String>, Vec<String>), String>,
            >(2);
            s.spawn(move || {
                let mut meta_rows_block = Vec::<usize>::with_capacity(stage2_rows);
                let mut i_meta = 0usize;
                while i_meta < m {
                    let cnt = next_stage2_chunk_len(i_meta);
                    meta_rows_block.clear();
                    if let Some(meta_idx) = meta_row_indices {
                        meta_rows_block.extend_from_slice(&meta_idx[i_meta..i_meta + cnt]);
                    } else if let Some(ridx) = row_indices {
                        meta_rows_block.extend_from_slice(&ridx[i_meta..i_meta + cnt]);
                    } else {
                        meta_rows_block.extend(i_meta..i_meta + cnt);
                    }
                    match stream.read_block(&meta_rows_block) {
                        Ok(blk) => {
                            if tx.send(Ok(blk)).is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            return;
                        }
                    }
                    i_meta += cnt;
                }
            });
            Some(rx)
        } else {
            None
        };

        let packed_rx = if initial_gpu_active && initial_resident_rows < m {
            let (tx, rx) =
                std::sync::mpsc::sync_channel::<Result<(usize, usize, Vec<u8>), String>>(2);
            s.spawn(move || {
                let mut pf_reader = match packed_source.open_scan_reader() {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                let mut pf_src_rows = Vec::<usize>::with_capacity(stage2_rows);
                let mut pos = initial_resident_rows;
                while pos < m {
                    let cnt = next_stage2_chunk_len(pos);
                    pf_src_rows.clear();
                    if let Some(ridx) = row_indices {
                        pf_src_rows.extend_from_slice(&ridx[pos..pos + cnt]);
                    } else {
                        pf_src_rows.extend(pos..pos + cnt);
                    }
                    let need_bytes = cnt.saturating_mul(bytes_per_snp);
                    let mut buf = vec![0u8; need_bytes];
                    if let Err(e) = packed_source.read_rows_packed_into(
                        pf_reader.as_mut(),
                        &pf_src_rows,
                        &mut buf,
                    ) {
                        let _ = tx.send(Err(e));
                        return;
                    }
                    if tx.send(Ok((pos, cnt, buf))).is_err() {
                        return;
                    }
                    pos += cnt;
                }
            });
            Some(rx)
        } else {
            None
        };

        let (out_tx, out_rx) = std::sync::mpsc::sync_channel::<AlgwasStage2OutputBlock>(2);
        let output_worker = s.spawn(move || -> Result<usize, String> {
            let mut qtn_written = 0usize;
            let mut text_buf = String::with_capacity(stage2_rows.saturating_mul(112));
            let mut pseudo_text_buf = String::with_capacity(k.min(stage2_rows).max(1) * 128);
            let fmt_chunk_rows = 2048usize;
            for block in out_rx {
                text_buf.clear();
                let n_chunks = block.rows.div_ceil(fmt_chunk_rows);
                let format_parts = || -> Vec<String> {
                    (0..n_chunks)
                        .into_par_iter()
                        .map(|c| {
                            let chunk_start = c * fmt_chunk_rows;
                            let chunk_end = (chunk_start + fmt_chunk_rows).min(block.rows);
                            let mut part = String::with_capacity(
                                (chunk_end - chunk_start).saturating_mul(112),
                            );
                            for l in chunk_start..chunk_end {
                                let idx = block.row_start + l;
                                let base = l * row_stride;
                                let beta = block.stats[base];
                                let se = block.stats[base + 1];
                                let pwald = sanitize_assoc_pvalue(beta, se, block.stats[base + 3]);
                                let chisq = if beta.is_finite() && se.is_finite() && se > 0.0 {
                                    let z = beta / se;
                                    z * z
                                } else {
                                    f64::NAN
                                };
                                let miss_rate = row_missing[idx] as f64;
                                let (snp_s, a0_s, a1_s): (&str, &str, &str) =
                                    match (&in_mem_meta, &block.streamed_meta) {
                                        (Some((snp, allele0, allele1)), _) => (
                                            snp[idx].as_str(),
                                            allele0[idx].as_str(),
                                            allele1[idx].as_str(),
                                        ),
                                        (_, Some((snp_b, a0_b, a1_b))) => {
                                            (snp_b[l].as_str(), a0_b[l].as_str(), a1_b[l].as_str())
                                        }
                                        _ => unreachable!(),
                                    };
                                let _ = write!(
                                    part,
                                    "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4e}\n",
                                    chrom[idx],
                                    pos[idx],
                                    snp_s,
                                    a0_s,
                                    a1_s,
                                    row_maf[idx],
                                    miss_rate,
                                    beta,
                                    se,
                                    format_chisq_value(chisq),
                                    pwald
                                );
                            }
                            part
                        })
                        .collect()
                };
                let parts = if let Some(p) = &pool_for_out {
                    p.install(format_parts)
                } else {
                    format_parts()
                };
                for part in &parts {
                    text_buf.push_str(part);
                }
                if !text_buf.is_empty() {
                    writer.send_text(&mut text_buf)?;
                }
                if let Some(pw) = pseudo_writer.as_ref() {
                    pseudo_text_buf.clear();
                    let block_end = block.row_start + block.rows;
                    let mut block_qtns: Vec<usize> = qtn_lookup
                        .keys()
                        .copied()
                        .filter(|&idx| idx >= block.row_start && idx < block_end)
                        .collect();
                    block_qtns.sort_unstable();
                    for idx in block_qtns {
                        let l = idx - block.row_start;
                        let base = l * row_stride;
                        qtn_written += 1;
                        let beta = block.stats[base];
                        let se = block.stats[base + 1];
                        let pwald = sanitize_assoc_pvalue(beta, se, block.stats[base + 3]);
                        let chisq = if beta.is_finite() && se.is_finite() && se > 0.0 {
                            let z = beta / se;
                            z * z
                        } else {
                            f64::NAN
                        };
                        let miss_rate = row_missing[idx] as f64;
                        let (snp_s, a0_s, a1_s): (&str, &str, &str) =
                            match (&in_mem_meta, &block.streamed_meta) {
                                (Some((snp, allele0, allele1)), _) => (
                                    snp[idx].as_str(),
                                    allele0[idx].as_str(),
                                    allele1[idx].as_str(),
                                ),
                                (_, Some((snp_b, a0_b, a1_b))) => {
                                    (snp_b[l].as_str(), a0_b[l].as_str(), a1_b[l].as_str())
                                }
                                _ => unreachable!(),
                            };
                        let _ = write!(
                            pseudo_text_buf,
                            "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4e}\n",
                            chrom[idx],
                            pos[idx],
                            snp_s,
                            a0_s,
                            a1_s,
                            row_maf[idx],
                            miss_rate,
                            beta,
                            se,
                            format_chisq_value(chisq),
                            pwald
                        );
                    }
                    if !pseudo_text_buf.is_empty() {
                        pw.send_text(&mut pseudo_text_buf)?;
                    }
                }
            }
            writer.finish()?;
            if let Some(pw) = pseudo_writer {
                pw.finish()?;
            }
            Ok(if has_pseudo_writer { qtn_written } else { 0 })
        });

        let scan_res: Result<(), String> = (|| {
            let log_stage2_fallback = stage2_timing
                || std::env::var_os("JX_ALGWAS_DEBUG").is_some();
            let run_stat_chunk = |row_offset: usize,
                                  chunk_out: &mut [f64],
                                  sub_sy_slice: &[f64],
                                  sub_ss_slice_ro: &[f64],
                                  sub_gx_f32_ro: &[f32],
                                  sub_resident_inv_sd: Option<&[f32]>,
                                  sub_resident_ss_std: Option<&[f32]>,
                                  sub_geno_slice_opt: Option<&[f64]>,
                                  sub_ug_slice_opt: Option<&[f64]>,
                                  sub_gpu_ortho_info: Option<(usize, usize)>,
                                  sub_packed_opt: Option<&[u8]>| -> Vec<usize> {
                let deferred_recheck = std::sync::Mutex::new(Vec::<usize>::new());
                let mut stat_runner = || {
                    chunk_out
                        .par_chunks_mut(row_stride)
                        .enumerate()
                        .for_each(|(l, row_out)| {
                            let idx = row_offset + l;
                            let mask_id = row_mask_id[idx] as usize;
                            let ss_val = if let Some(ss_std_slice) = sub_resident_ss_std {
                                ss_std_slice[l] as f64
                            } else {
                                sub_ss_slice_ro[l]
                            };
                            let (b22_raw, sy_resid, bg_rss, df) =
                                if let Some((r_bg, rhs_cols)) = sub_gpu_ortho_info {
                                    let gx_row = &sub_gx_f32_ro[l * rhs_cols..(l + 1) * rhs_cols];
                                    let gpu_vals = if mask_id == 0 {
                                        let mut t2 = 0.0_f64;
                                        for c in 0..r_bg {
                                            let v = gx_row[c] as f64;
                                            t2 += v * v;
                                        }
                                        (
                                            ss_val - t2,
                                            gx_row[r_bg] as f64,
                                            full_bg.rss,
                                            full_bg.df - 1,
                                        )
                                    } else {
                                        let sub = &subspace_models[mask_id];
                                        let r_sub = sub.rank;
                                        let mut sy_sub = gx_row[r_bg] as f64;
                                        for c in 0..r_bg {
                                            sy_sub += (gx_row[c] as f64) * sub.delta_y[c];
                                        }
                                        let mut t2 = 0.0_f64;
                                        for a in 0..r_sub {
                                            let q_row =
                                                &sub.q_sub_to_full[a * r_bg..(a + 1) * r_bg];
                                            let mut acc = 0.0_f64;
                                            for c in 0..r_bg {
                                                acc += q_row[c] * (gx_row[c] as f64);
                                            }
                                            t2 += acc * acc;
                                        }
                                        (ss_val - t2, sy_sub, sub.rss, sub.df - 1)
                                    };
                                    if stage2_gpu_needs_f64_recheck(ss_val, gpu_vals.0) {
                                        if let Some(packed_block) = sub_packed_opt {
                                            let packed_row = &packed_block
                                                [l * bytes_per_snp..(l + 1) * bytes_per_snp];
                                            let exact = compute_stage2_single_row_f64(
                                                packed_row,
                                                row_flip[idx],
                                                row_maf[idx],
                                                sample_indices,
                                                mask_id,
                                                &full_bg,
                                                &subspace_models,
                                            );
                                            row_out.copy_from_slice(&exact);
                                        } else if let Ok(mut guard) = deferred_recheck.lock() {
                                            guard.push(l);
                                        }
                                        return;
                                    }
                                    gpu_vals
                                } else if mask_id == 0 {
                                    let geno_slice = sub_geno_slice_opt.unwrap();
                                    let geno_row = &geno_slice[l * n..(l + 1) * n];
                                    let ug_slice = sub_ug_slice_opt.unwrap();
                                    let ug_row = &ug_slice[l * bg0_rank..(l + 1) * bg0_rank];
                                    let mut s_resid = 0.0_f64;
                                    for s in 0..n {
                                        let u_row = &bg0_u[s * bg0_rank..(s + 1) * bg0_rank];
                                        let mut proj = 0.0_f64;
                                        for r in 0..bg0_rank {
                                            proj += u_row[r] * ug_row[r];
                                        }
                                        let d = geno_row[s] - proj;
                                        s_resid += d * d;
                                    }
                                    (s_resid, sub_sy_slice[l], full_bg.rss, full_bg.df - 1)
                                } else {
                                    let sub = &subspace_models[mask_id];
                                    let r_sub = sub.rank;
                                    let geno_slice = sub_geno_slice_opt.unwrap();
                                    let geno_row = &geno_slice[l * n..(l + 1) * n];
                                    let ug_slice = sub_ug_slice_opt.unwrap();
                                    let ug_row = &ug_slice[l * bg0_rank..(l + 1) * bg0_rank];
                                    let mut sy_sub = sub_sy_slice[l];
                                    for c in 0..bg0_rank {
                                        sy_sub += ug_row[c] * sub.delta_y[c];
                                    }
                                    let mut s_resid = 0.0_f64;
                                    for s in 0..n {
                                        let u_row = &bg0_u[s * bg0_rank..(s + 1) * bg0_rank];
                                        let mut proj = 0.0_f64;
                                        for r in 0..bg0_rank {
                                            proj += u_row[r] * ug_row[r];
                                        }
                                        let d = geno_row[s] - proj;
                                        s_resid += d * d;
                                    }
                                    // Cancellation-free ||(I - W W^T) u_g||^2 in the r0 subspace.
                                    let mut delta_g = ug_row.to_vec();
                                    for a in 0..r_sub {
                                        let q_row =
                                            &sub.q_sub_to_full[a * bg0_rank..(a + 1) * bg0_rank];
                                        let mut coeff = 0.0_f64;
                                        for c in 0..bg0_rank {
                                            coeff += q_row[c] * ug_row[c];
                                        }
                                        for c in 0..bg0_rank {
                                            delta_g[c] -= q_row[c] * coeff;
                                        }
                                    }
                                    for &dg in &delta_g {
                                        s_resid += dg * dg;
                                    }
                                    (s_resid, sy_sub, sub.rss, sub.df - 1)
                                };
                            let (beta_snp, se_snp) = if let Some(inv_sd_slice) = sub_resident_inv_sd {
                                let inv_sd = inv_sd_slice[idx] as f64;
                                if !inv_sd.is_finite() || inv_sd <= 0.0 || df <= 0 {
                                    row_out.fill(f64::NAN);
                                    return;
                                }
                                let b22_c = b22_raw / (inv_sd * inv_sd);
                                if !b22_c.is_finite() || b22_c <= 1e-8_f64 {
                                    row_out.fill(f64::NAN);
                                    return;
                                }
                                let beta_std = sy_resid / b22_raw;
                                let rss_full = (bg_rss - (sy_resid * beta_std)).max(0.0_f64);
                                let ve = rss_full / (df as f64);
                                if !ve.is_finite() {
                                    row_out.fill(f64::NAN);
                                    return;
                                }
                                let se_std = (ve / b22_raw).sqrt();
                                (beta_std * inv_sd, se_std * inv_sd)
                            } else {
                                if !b22_raw.is_finite() || b22_raw <= 1e-8_f64 || df <= 0 {
                                    row_out.fill(f64::NAN);
                                    return;
                                }
                                let beta_snp = sy_resid / b22_raw;
                                let rss_full = (bg_rss - (sy_resid * beta_snp)).max(0.0_f64);
                                let ve = rss_full / (df as f64);
                                if !ve.is_finite() {
                                    row_out.fill(f64::NAN);
                                    return;
                                }
                                let se_snp = (ve / b22_raw).sqrt();
                                (beta_snp, se_snp)
                            };
                            if !beta_snp.is_finite() || !se_snp.is_finite() || se_snp <= 0.0 {
                                row_out.fill(f64::NAN);
                                return;
                            }
                            let t = beta_snp / se_snp;
                            let pwald = student_t_p_two_sided(t, df);
                            let stat = chi2_stat_df1_from_sf(pwald);
                            row_out[0] = beta_snp;
                            row_out[1] = se_snp;
                            row_out[2] = stat;
                            row_out[3] = pwald;
                            row_out[4] = f64::NAN;
                        });
                };
                if let Some(p) = &pool {
                    p.install(stat_runner);
                } else {
                    stat_runner();
                }
                deferred_recheck.into_inner().unwrap_or_default()
            };

            let mut i = 0usize;
            while i < m {
                let cnt = next_stage2_chunk_len(i);
                let block_slice = &mut out_block[..cnt * row_stride];

                // Transition seamlessly from Resident to Stream once we pass the resident prefix
                // in Hybrid mode.
                let switch_to_stream = matches!(
                    gpu_stage2.as_ref(),
                    Some(AlgwasStage2Gpu::Resident { cache, .. }) if i >= cache.resident_rows
                );
                if switch_to_stream {
                    if let Some(AlgwasStage2Gpu::Resident {
                        cache,
                        rhs,
                        r_bg,
                        rhs_cols,
                        ..
                    }) = gpu_stage2.take()
                    {
                        gpu_stage2 = Some(AlgwasStage2Gpu::Stream {
                            ctx: cache.ctx,
                            rhs,
                            r_bg,
                            rhs_cols,
                        });
                    }
                }

                let mut used_gpu_block = false;
                let mut gpu_ortho_info: Option<(usize, usize)> = None;
                let mut resident_failed_msg: Option<String> = None;
                if let Some(AlgwasStage2Gpu::Resident {
                    ref cache,
                    ref row_inv_sd,
                    ref rhs,
                    r_bg,
                    rhs_cols,
                }) = gpu_stage2
                {
                    let need_gx = cnt.saturating_mul(rhs_cols);
                    if gx_f32_block.len() < need_gx {
                        gx_f32_block.resize(need_gx, 0.0_f32);
                    }
                    if let (Some(mat), Some(ss_std_all)) =
                        (cache.mat.as_ref(), cache.row_ss_std.as_ref())
                    {
                        let t_proj = stage2_timing.then(Instant::now);
                        let res_gemm = cache.ctx.gemm_fwd_resident_slice_f32(
                            mat,
                            i,
                            cnt,
                            rhs,
                            &mut gx_f32_block[..need_gx],
                        );
                        if let Some(t0) = t_proj {
                            stage2_proj_secs += t0.elapsed().as_secs_f64();
                        }
                        match res_gemm {
                            Ok(()) => {
                                used_gpu_block = true;
                                gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
                                let t_assoc = stage2_timing.then(Instant::now);
                                let mut recheck_local = run_stat_chunk(
                                    i,
                                    block_slice,
                                    &sy_block[..cnt],
                                    &ss_block[..cnt],
                                    &gx_f32_block[..],
                                    Some(row_inv_sd.as_slice()),
                                    Some(&ss_std_all[i..i + cnt]),
                                    None,
                                    None,
                                    Some((r_bg, rhs_cols)),
                                    None,
                                );
                                if !recheck_local.is_empty() {
                                    recheck_local.sort_unstable();
                                    let recheck_chunk_rows =
                                        algwas_slab_rows(recheck_local.len(), bytes_per_snp).max(1);
                                    let mut recheck_src = Vec::with_capacity(recheck_chunk_rows);
                                    let mut recheck_packed = vec![
                                        0u8;
                                        recheck_chunk_rows.saturating_mul(bytes_per_snp)
                                    ];
                                    for chunk in recheck_local.chunks(recheck_chunk_rows) {
                                        recheck_src.clear();
                                        for &l in chunk {
                                            let idx = i + l;
                                            recheck_src
                                                .push(row_indices.map(|v| v[idx]).unwrap_or(idx));
                                        }
                                        let need_recheck_bytes =
                                            chunk.len().saturating_mul(bytes_per_snp);
                                        packed_source.read_rows_packed_into(
                                            None,
                                            &recheck_src,
                                            &mut recheck_packed[..need_recheck_bytes],
                                        )?;
                                        for (pos, &l) in chunk.iter().enumerate() {
                                            let idx = i + l;
                                            let packed_row = &recheck_packed
                                                [pos * bytes_per_snp..(pos + 1) * bytes_per_snp];
                                            let exact = compute_stage2_single_row_f64(
                                                packed_row,
                                                row_flip[idx],
                                                row_maf[idx],
                                                sample_indices,
                                                row_mask_id[idx] as usize,
                                                &full_bg,
                                                &subspace_models,
                                            );
                                            block_slice[l * row_stride..(l + 1) * row_stride]
                                                .copy_from_slice(&exact);
                                        }
                                    }
                                }
                                if let Some(t0) = t_assoc {
                                    stage2_assoc_secs += t0.elapsed().as_secs_f64();
                                }
                            }
                            Err(err) => {
                                gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                                resident_failed_msg = Some(format!(
                                    "ALGWAS stage2 resident GPU GEMM failed at row {}: {}; falling back to CPU for remaining variants",
                                    i, err
                                ));
                            }
                        }
                    } else {
                        gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                        resident_failed_msg = Some(format!(
                            "ALGWAS stage2 resident GPU cache incomplete at row {}; falling back to CPU for remaining variants",
                            i
                        ));
                    }
                }
                if let Some(msg) = resident_failed_msg {
                    if log_stage2_fallback {
                        crate::bed2bit_gpu::emit_native_notice("info", &format!("{}", msg));
                    }
                    gpu_stage2 = None;
                    gx_f32_block = Vec::new();
                    gpu_luts = Vec::new();
                    gpu_ridx_u32 = Vec::new();
                }

                if !used_gpu_block {
                    let mut stream_packed_ready = false;
                    if i >= initial_resident_rows {
                        if let Some(rx) = packed_rx.as_ref() {
                            let t_dec = stage2_timing.then(Instant::now);
                            let (pf_i, pf_cnt, pf_buf) = rx.recv().map_err(|_| {
                                "ALGWAS Stage 2 packed prefetch thread terminated unexpectedly"
                                    .to_string()
                            })??;
                            if let Some(t0) = t_dec {
                                stage2_decode_secs += t0.elapsed().as_secs_f64();
                            }
                            if pf_i != i || pf_cnt != cnt {
                                return Err(format!(
                                    "ALGWAS Stage 2 packed prefetch misaligned: expected ({i}, {cnt}), got ({pf_i}, {pf_cnt})"
                                ));
                            }
                            packed_slab = pf_buf;
                            stream_packed_ready = true;
                            stage2_async_used = true;
                        }
                    }
                    if let Some(AlgwasStage2Gpu::Stream {
                        ctx: ref gpu_ctx,
                        rhs: ref gpu_rhs,
                        r_bg,
                        rhs_cols,
                    }) = gpu_stage2
                    {
                        let need_bytes = cnt.saturating_mul(bytes_per_snp);
                        let t_dec = stage2_timing.then(Instant::now);
                        if !stream_packed_ready {
                            src_rows_block.clear();
                            if let Some(ridx) = row_indices {
                                src_rows_block.extend_from_slice(&ridx[i..i + cnt]);
                            } else {
                                src_rows_block.extend(i..i + cnt);
                            }
                            if packed_slab.len() < need_bytes {
                                packed_slab.resize(need_bytes, 0u8);
                            }
                            packed_source.read_rows_packed_into(
                                scan_reader.as_mut(),
                                &src_rows_block,
                                &mut packed_slab[..need_bytes],
                            )?;
                            stream_packed_ready = true;
                        }
                        let packed_block = &packed_slab[..need_bytes];
                        let need_gx = cnt.saturating_mul(rhs_cols);
                        if gx_f32_block.len() < need_gx {
                            gx_f32_block.resize(need_gx, 0.0_f32);
                        }
                        let lut_res = build_centered_additive_luts_and_sumsq_f32(
                            packed_block,
                            bytes_per_snp,
                            &row_flip[i..i + cnt],
                            &row_maf[i..i + cnt],
                            None,
                            0,
                            cnt,
                            n_samples,
                            sample_identity,
                            sample_indices,
                            None,
                            &mut gpu_luts,
                            &mut ss_block,
                            &mut gpu_ridx_u32,
                        );
                        if let Some(t0) = t_dec {
                            stage2_decode_secs += t0.elapsed().as_secs_f64();
                        }
                        let t_proj = stage2_timing.then(Instant::now);
                        let stream_res = lut_res.and_then(|()| {
                            gpu_ctx.gemm_fwd_f32(
                                packed_block,
                                bytes_per_snp,
                                None,
                                &gpu_luts[..cnt * 4],
                                cnt,
                                n_samples,
                                gpu_rhs,
                                &mut gx_f32_block[..need_gx],
                            )
                        });
                        if let Some(t0) = t_proj {
                            stage2_proj_secs += t0.elapsed().as_secs_f64();
                        }
                        match stream_res {
                            Ok(()) => {
                                used_gpu_block = true;
                                gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
                                gpu_ortho_info = Some((r_bg, rhs_cols));
                            }
                            Err(err) => {
                                gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
                                if log_stage2_fallback {
                                    crate::bed2bit_gpu::emit_native_notice("info", &format!(
                                        "ALGWAS stage2 stream GPU failed at row {}: {}; falling back to CPU for remaining variants",
                                        i, err
                                    ));
                                }
                                gpu_stage2 = None;
                                gx_f32_block = Vec::new();
                                gpu_luts = Vec::new();
                                gpu_ridx_u32 = Vec::new();
                            }
                        }
                    }

                    if used_gpu_block {
                        let t_assoc = stage2_timing.then(Instant::now);
                        let _ = run_stat_chunk(
                            i,
                            block_slice,
                            &sy_block[..cnt],
                            &ss_block[..cnt],
                            &gx_f32_block[..],
                            None,
                            None,
                            None,
                            None,
                            gpu_ortho_info,
                            Some(&packed_slab[..cnt.saturating_mul(bytes_per_snp)]),
                        );
                        if let Some(t0) = t_assoc {
                            stage2_assoc_secs += t0.elapsed().as_secs_f64();
                        }
                    } else {
                        for sub_start in (0..cnt).step_by(cpu_stage2_rows) {
                            let sub_end = (sub_start + cpu_stage2_rows).min(cnt);
                            let sub_cnt = sub_end - sub_start;
                            let sub_need_bytes = sub_cnt.saturating_mul(bytes_per_snp);
                            let t_dec = stage2_timing.then(Instant::now);
                            if !stream_packed_ready {
                                src_rows_block.clear();
                                if let Some(ridx) = row_indices {
                                    src_rows_block
                                        .extend_from_slice(&ridx[i + sub_start..i + sub_end]);
                                } else {
                                    src_rows_block.extend(i + sub_start..i + sub_end);
                                }
                                if packed_slab.len() < sub_need_bytes {
                                    packed_slab.resize(sub_need_bytes, 0u8);
                                }
                                packed_source.read_rows_packed_into(
                                    scan_reader.as_mut(),
                                    &src_rows_block,
                                    &mut packed_slab[..sub_need_bytes],
                                )?;
                            }
                            let sub_packed = if stream_packed_ready {
                                &packed_slab
                                    [sub_start * bytes_per_snp..sub_end * bytes_per_snp]
                            } else {
                                &packed_slab[..sub_need_bytes]
                            };

                            if geno_block.len() < sub_cnt * n {
                                geno_block.resize(sub_cnt * n, 0.0_f64);
                            }
                            if ug_block.len() < sub_cnt * bg0_rank {
                                ug_block.resize(sub_cnt * bg0_rank, 0.0_f64);
                            }
                            let geno_slice = &mut geno_block[..sub_cnt * n];
                            let ug_slice = &mut ug_block[..sub_cnt * bg0_rank];
                            let sy_sub_slice = &mut sy_block[sub_start..sub_end];
                            let ss_sub_slice = &mut ss_block[..sub_cnt];
                            let row_base = i + sub_start;
                            let mut decode_runner = || {
                                geno_slice
                                    .par_chunks_mut(n)
                                    .zip(sy_sub_slice.par_iter_mut())
                                    .zip(ss_sub_slice.par_iter_mut())
                                    .enumerate()
                                    .for_each(|(l, ((geno_row, sy_out), ss_out))| {
                                        let idx = row_base + l;
                                        let row = &sub_packed
                                            [l * bytes_per_snp..(l + 1) * bytes_per_snp];
                                        let flip = row_flip[idx];
                                        let mean_g = (2.0_f64 * row_maf[idx] as f64).max(0.0_f64);
                                        let mut sy_resid = 0.0_f64;
                                        let mut ss = 0.0_f64;
                                        for (sample_local, &sidx) in
                                            sample_indices.iter().enumerate()
                                        {
                                            let b = row[sidx >> 2];
                                            let code = (b >> ((sidx & 3) * 2)) & 0b11;
                                            let mut gv = match decode_plink_bed_hardcall(code) {
                                                Some(v) => v,
                                                None => mean_g,
                                            };
                                            if flip && code != 0b01 {
                                                gv = 2.0_f64 - gv;
                                            }
                                            geno_row[sample_local] = gv;
                                            sy_resid += gv * y_resid[sample_local];
                                            ss += gv * gv;
                                        }
                                        *sy_out = sy_resid;
                                        *ss_out = ss;
                                    });
                            };
                            if let Some(p) = &pool {
                                p.install(decode_runner);
                            } else {
                                decode_runner();
                            }
                            if let Some(t0) = t_dec {
                                stage2_decode_secs += t0.elapsed().as_secs_f64();
                            }

                            if bg0_rank > 0 {
                                let t_proj = stage2_timing.then(Instant::now);
                                unsafe {
                                    cblas_dgemm_dispatch(
                                        CBLAS_ROW_MAJOR,
                                        CBLAS_NO_TRANS,
                                        CBLAS_NO_TRANS,
                                        sub_cnt as CblasInt,
                                        bg0_rank as CblasInt,
                                        n as CblasInt,
                                        1.0_f64,
                                        geno_slice.as_ptr(),
                                        n as CblasInt,
                                        bg0_u.as_ptr(),
                                        bg0_rank as CblasInt,
                                        0.0_f64,
                                        ug_slice.as_mut_ptr(),
                                        bg0_rank as CblasInt,
                                    );
                                }
                                if let Some(t0) = t_proj {
                                    stage2_proj_secs += t0.elapsed().as_secs_f64();
                                }
                            }

                            let t_assoc = stage2_timing.then(Instant::now);
                            let _ = run_stat_chunk(
                                row_base,
                                &mut block_slice[sub_start * row_stride..sub_end * row_stride],
                                &sy_block[sub_start..sub_end],
                                &ss_block[..sub_cnt],
                                &[],
                                None,
                                None,
                                Some(&geno_block[..sub_cnt * n]),
                                Some(&ug_block[..sub_cnt * bg0_rank]),
                                None,
                                None,
                            );
                            if let Some(t0) = t_assoc {
                                stage2_assoc_secs += t0.elapsed().as_secs_f64();
                            }
                        }
                        if stream_packed_ready {
                            let max_cpu_bytes = cpu_stage2_rows.saturating_mul(bytes_per_snp);
                            if packed_slab.len() > max_cpu_bytes {
                                packed_slab.truncate(max_cpu_bytes);
                                packed_slab.shrink_to_fit();
                            }
                        }
                    }
                }

                let streamed_meta: Option<(Vec<String>, Vec<String>, Vec<String>)> =
                    if let Some(rx) = bim_rx.as_ref() {
                        match rx.recv() {
                            Ok(res) => Some(res?),
                            Err(_) => {
                                return Err(
                                    "ALGWAS Stage 2 BIM reader thread terminated unexpectedly"
                                        .to_string(),
                                );
                            }
                        }
                    } else {
                        None
                    };

                let t_tsv = stage2_timing.then(Instant::now);
                out_tx
                    .send(AlgwasStage2OutputBlock {
                        row_start: i,
                        rows: cnt,
                        stats: out_block[..cnt * row_stride].to_vec(),
                        streamed_meta,
                    })
                    .map_err(|_| {
                        "ALGWAS Stage 2 output writer thread terminated unexpectedly".to_string()
                    })?;
                if let Some(t0) = t_tsv {
                    stage2_tsv_secs += t0.elapsed().as_secs_f64();
                }

                written_rows += cnt;
                if let Some(cb) = progress_callback.as_ref() {
                    let done = written_rows;
                    if done % progress_block == 0 || done == m || cnt < step {
                        Python::attach(|py| -> PyResult<()> {
                            py.check_signals()?;
                            cb.call1(py, (done, m))?;
                            Ok(())
                        })
                        .map_err(|e| e.to_string())?;
                    }
                }
                i += cnt;
            }
            Ok(())
        })();

        drop(out_tx);
        let worker_res = output_worker
            .join()
            .map_err(|_| "ALGWAS Stage 2 output writer thread panicked".to_string())?;
        scan_res?;
        worker_res
    })?;
    if let Some(t0) = stage2_t0 {
        let total_secs = t0.elapsed().as_secs_f64();
        let scan_secs = (total_secs - bg_init_secs - masks_secs).max(0.0);
        let gpu_mode_str = format_gwas_gpu_mode(initial_gpu_active, initial_resident_rows, m);
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "ALGWAS stage2 timing: total={:.3}s bg_init={:.3}s masks={:.3}s scan={:.3}s unique_masks={} rows={} q_bg={} selected_qtn={} block_rows={} gpu={} mode={} block_mb={}",
            total_secs,
            bg_init_secs,
            masks_secs,
            scan_secs,
            unique_masks_count,
            m,
            q_total,
            k,
            stage2_rows,
            gpu_stage2.is_some(),
            gpu_mode_str,
            std::env::var("JX_ALGWAS_STAGE2_BLOCK_MB").unwrap_or_else(|_| "128".to_string())
        ));
        emit_gwas_stage_timing(&GwasStageTimingReport {
            engine: "algwas",
            path: "stage2_packed",
            gpu_tag: &initial_gpu_tag,
            gpu_mode: &gpu_mode_str,
            panel_mode: None,
            io_async: stage2_async_used,
            gpu_async: false,
            n,
            m_scanned: m,
            m_written: written_rows,
            gpu_ok_chunks,
            gpu_fallback_chunks,
            decode_secs: Some(stage2_decode_secs),
            gpu_submit_secs: None,
            gpu_wait_secs: None,
            proj_secs: Some(stage2_proj_secs),
            assoc_secs: Some(stage2_assoc_secs),
            tsv_secs: Some(stage2_tsv_secs),
            total_secs,
        });
    }
    Ok((k, pseudo_rows, written_rows))
}

#[inline]
fn student_t_p_two_sided(t: f64, df: i32) -> f64 {
    if df <= 0 {
        return f64::NAN;
    }
    if !t.is_finite() {
        return if t.is_nan() {
            f64::NAN
        } else {
            f64::MIN_POSITIVE
        };
    }
    let v = df as f64;
    let x = v / (v + t * t);
    let a = v / 2.0_f64;
    let b = 0.5_f64;
    let mut p = betai(a, b, x);
    if !p.is_finite() {
        p = 1.0_f64;
    }
    p.clamp(f64::MIN_POSITIVE, 1.0_f64)
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let maxit = 200usize;
    let eps = 3.0e-14_f64;
    let fpmin = 1.0e-300_f64;

    let qab = a + b;
    let qap = a + 1.0_f64;
    let qam = a - 1.0_f64;

    let mut c = 1.0_f64;
    let mut d = 1.0_f64 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0_f64 / d;
    let mut h = d;

    for m in 1..=maxit {
        let m2 = 2.0_f64 * (m as f64);
        let mut aa = (m as f64) * (b - (m as f64)) * x / ((qam + m2) * (a + m2));
        d = 1.0_f64 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0_f64 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0_f64 / d;
        h *= d * c;

        aa = -(a + (m as f64)) * (qab + (m as f64)) * x / ((a + m2) * (qap + m2));
        d = 1.0_f64 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0_f64 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0_f64 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0_f64).abs() < eps {
            break;
        }
    }
    h
}

fn betai(a: f64, b: f64, x: f64) -> f64 {
    if !(0.0_f64..=1.0_f64).contains(&x) {
        return f64::NAN;
    }
    if x == 0.0_f64 {
        return 0.0_f64;
    }
    if x == 1.0_f64 {
        return 1.0_f64;
    }
    let ln_beta = libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b);
    if x < (a + 1.0_f64) / (a + b + 2.0_f64) {
        let front = ((a * x.ln()) + (b * (1.0_f64 - x).ln()) - ln_beta).exp() / a;
        front * betacf(a, b, x)
    } else {
        let front = ((b * (1.0_f64 - x).ln()) + (a * x.ln()) - ln_beta).exp() / b;
        1.0_f64 - front * betacf(b, a, 1.0_f64 - x)
    }
}

fn fit_stage1_path(
    design: &AlgwasPackedDesign<'_>,
    proj: &CovariateProjection,
    y: &[f64],
    cfg: &AlgwasConfig,
    progress_callback: Option<&Py<PyAny>>,
) -> Result<AlgwasStage1Result, String> {
    fit_stage1_path_unified(design, proj, y, cfg, progress_callback)
}

#[inline]
fn algwas_stage1_summary_path(out_tsv: &str) -> String {
    if let Some(prefix) = out_tsv.strip_suffix(".tsv") {
        format!("{prefix}.stage1.tsv")
    } else {
        format!("{out_tsv}.stage1.tsv")
    }
}

fn write_algwas_stage1_summary_tsv(
    out_tsv: &str,
    stage1: &AlgwasStage1Result,
) -> Result<String, String> {
    let summary_path = algwas_stage1_summary_path(out_tsv);
    let file = File::create(&summary_path).map_err(|e| format!("create {}: {e}", summary_path))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    writer
        .write_all(
            b"step\tlambda\trss_lasso\trss_ols\tols_refit_ok\tnnz\tdf\tbic\tebic\tconverged\tselected_by_bic\tselected_by_ebic\tselected_by_model\n",
        )
        .map_err(|e| format!("write header {}: {e}", summary_path))?;
    let best_bic_idx = best_stage1_path_index(&stage1.path, AlgwasStage1SelectCriterion::Bic);
    let best_ebic_idx = best_stage1_path_index(&stage1.path, AlgwasStage1SelectCriterion::Ebic);
    for (step, point) in stage1.path.iter().enumerate() {
        writeln!(
            writer,
            "{step}\t{:.8e}\t{:.8e}\t{:.8e}\t{}\t{}\t{:.8e}\t{:.8e}\t{:.8e}\t{}\t{}\t{}\t{}",
            point.lambda as f64,
            point.rss,
            point.rss_ols,
            if point.ols_refit_ok { 1 } else { 0 },
            point.nnz,
            point.df,
            point.bic,
            point.ebic,
            if point.converged { 1 } else { 0 },
            if step == best_bic_idx { 1 } else { 0 },
            if step == best_ebic_idx { 1 } else { 0 },
            if step == stage1.best_step { 1 } else { 0 },
        )
        .map_err(|e| format!("write {}: {e}", summary_path))?;
    }
    writer
        .flush()
        .map_err(|e| format!("flush {}: {e}", summary_path))?;
    Ok(summary_path)
}

#[pyfunction]
#[pyo3(signature = (
    y,
    x_cov,
    chrom,
    pos,
    snp,
    allele0,
    allele1,
    packed,
    n_samples,
    row_flip,
    row_maf,
    row_missing,
    out_tsv,
    sample_indices=None,
    row_indices=None,
    qtn_bound=None,
    lambda_steps=24,
    lambda_min_ratio=0.05,
    scan_step=10000,
    stage1_progress_callback=None,
    threads=0,
    progress_callback=None,
    pseudo_tsv=None,
    bed_prefix=None,
    source_row_indices=None
))]
pub fn algwas_packed_to_tsv(
    _py: Python<'_>,
    y: PyReadonlyArray1<'_, f64>,
    x_cov: PyReadonlyArray2<'_, f64>,
    chrom: Vec<String>,
    pos: Vec<i64>,
    snp: Vec<String>,
    allele0: Vec<String>,
    allele1: Vec<String>,
    packed: Option<PyReadonlyArray2<'_, u8>>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'_, bool>,
    row_maf: PyReadonlyArray1<'_, f32>,
    row_missing: PyReadonlyArray1<'_, f32>,
    out_tsv: &str,
    sample_indices: Option<PyReadonlyArray1<'_, i64>>,
    row_indices: Option<PyReadonlyArray1<'_, i64>>,
    qtn_bound: Option<usize>,
    lambda_steps: usize,
    lambda_min_ratio: f32,
    scan_step: usize,
    stage1_progress_callback: Option<Py<PyAny>>,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    pseudo_tsv: Option<&str>,
    bed_prefix: Option<&str>,
    source_row_indices: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<(usize, usize, usize)> {
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("n_samples must be > 0"));
    }
    let y = y.as_slice()?;
    let x_cov_arr = x_cov.as_array();
    if x_cov_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err("x_cov must be 2D (n, p_cov)"));
    }
    let n = y.len();
    let p_cov = x_cov_arr.shape()[1];
    if x_cov_arr.shape()[0] != n {
        return Err(PyRuntimeError::new_err("x_cov rows must equal len(y)"));
    }
    let x_cov_flat: Cow<[f64]> = match crate::stats_common::array_standard_slice(&x_cov) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&x_cov_arr)),
    };

    let sample_idx: Vec<usize> = if let Some(sidx) = sample_indices {
        parse_index_vec_i64(sidx.as_slice()?, n_samples, "sample_indices")?
    } else {
        (0..n_samples).collect()
    };
    if sample_idx.len() != n {
        return Err(PyRuntimeError::new_err(format!(
            "sample_indices length mismatch: got {}, expected len(y)={n}",
            sample_idx.len()
        )));
    }

    let row_flip = row_flip.as_slice()?;
    let row_maf = row_maf.as_slice()?;
    let row_missing = row_missing.as_slice()?;
    let expected_bps = n_samples.div_ceil(4);
    let (packed_flat_owner, stream_prefix_opt, m_packed, bytes_per_snp): (
        Option<Cow<'_, [u8]>>,
        Option<String>,
        usize,
        usize,
    ) = if let Some(ref packed_ro) = packed {
        let packed_arr = packed_ro.as_array();
        if packed_arr.ndim() != 2 {
            return Err(PyRuntimeError::new_err("packed must be 2D"));
        }
        let m_packed = packed_arr.shape()[0];
        let bytes_per_snp = packed_arr.shape()[1];
        if bytes_per_snp != expected_bps {
            return Err(PyRuntimeError::new_err(format!(
                "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps}"
            )));
        }
        let flat: Cow<[u8]> = match crate::stats_common::array_standard_slice(packed_ro) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&packed_arr)),
        };
        if flat.len() != m_packed * bytes_per_snp {
            return Err(PyRuntimeError::new_err("invalid packed flattened length"));
        }
        (Some(flat), None, m_packed, bytes_per_snp)
    } else {
        let prefix_str = bed_prefix
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                PyRuntimeError::new_err(
                    "ALGWAS streaming mode (packed=None) requires non-empty bed_prefix",
                )
            })?;
        let probe =
            FarmcpuPackedSource::stream(prefix_str, n_samples).map_err(PyRuntimeError::new_err)?;
        let m_packed = probe.m_packed();
        let bytes_per_snp = probe.bytes_per_snp();
        if bytes_per_snp != expected_bps {
            return Err(PyRuntimeError::new_err(format!(
                "stream source bytes_per_snp mismatch: got {bytes_per_snp}, expected {expected_bps}"
            )));
        }
        (None, Some(prefix_str.to_string()), m_packed, bytes_per_snp)
    };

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
    let source_row_idx: Option<Vec<usize>> = if let Some(src_idx) = source_row_indices {
        let raw = src_idx.as_slice()?;
        if raw.len() != m {
            return Err(PyRuntimeError::new_err(format!(
                "source_row_indices length mismatch: got {}, expected {m}",
                raw.len(),
            )));
        }
        Some(
            raw.iter()
                .map(|&idx| {
                    usize::try_from(idx).map_err(|_| {
                        PyValueError::new_err(format!(
                            "source_row_indices must be non-negative, got {idx}"
                        ))
                    })
                })
                .collect::<PyResult<Vec<_>>>()?,
        )
    } else {
        None
    };
    if row_flip.len() != m || row_maf.len() != m || row_missing.len() != m {
        return Err(PyRuntimeError::new_err("row metadata length mismatch"));
    }

    let all_meta_empty = chrom.is_empty()
        && pos.is_empty()
        && snp.is_empty()
        && allele0.is_empty()
        && allele1.is_empty();
    let trimmed_prefix = bed_prefix.map(str::trim).filter(|s| !s.is_empty());
    let meta_row_idx_sorted = source_row_idx
        .as_deref()
        .or(row_idx.as_deref())
        .map(|idx| idx.windows(2).all(|w| w[0] <= w[1]))
        .unwrap_or(true);
    let use_stream_bim = all_meta_empty && trimmed_prefix.is_some() && meta_row_idx_sorted;

    let make_source = || -> Result<FarmcpuPackedSource<'_>, String> {
        if let Some(ref flat) = packed_flat_owner {
            FarmcpuPackedSource::slice(flat.as_ref(), bytes_per_snp)
        } else if let Some(ref pfx) = stream_prefix_opt {
            FarmcpuPackedSource::stream(pfx, n_samples)
        } else {
            unreachable!()
        }
    };

    let cov_proj =
        CovariateProjection::new(x_cov_flat.as_ref(), n, p_cov).map_err(PyRuntimeError::new_err)?;
    let y_resid_raw_init = cov_proj.residualize_y(y).map_err(PyRuntimeError::new_err)?;
    let tau2_raw_init = algwas_stage1_tau2_from_residuals_f32(&y_resid_raw_init);
    let y_scale_init = {
        let s = tau2_raw_init.sqrt();
        if s.is_finite() && s > 1e-12_f64 {
            s
        } else {
            1.0_f64
        }
    };
    let inv_y_scale_init = (1.0_f64 / y_scale_init) as f32;
    let y_resid_init: Vec<f32> = y_resid_raw_init
        .iter()
        .map(|&v| v * inv_y_scale_init)
        .collect();
    let stage1_source = make_source().map_err(PyRuntimeError::new_err)?;
    let design = AlgwasPackedDesign::from_source_with_initial_scan(
        stage1_source,
        n_samples,
        row_flip.to_vec(),
        row_maf.to_vec(),
        sample_idx.clone(),
        row_idx.clone(),
        threads,
        Some((&cov_proj, &y_resid_init)),
    )
    .map_err(PyRuntimeError::new_err)?;
    let alg_cfg = AlgwasConfig {
        lambda_steps: lambda_steps.max(1),
        lambda_min_ratio: lambda_min_ratio.clamp(1e-6_f32, 1.0_f32),
        qtn_bound,
        lasso: crate::lasso::LassoConfig::default(),
    };

    let (qtn_count, pseudo_rows, written_rows) = _py
        .detach(move || -> Result<(usize, usize, usize), String> {
            let stage1 = fit_stage1_path(
                &design,
                &cov_proj,
                y,
                &alg_cfg,
                stage1_progress_callback.as_ref(),
            )?;
            write_algwas_stage1_summary_tsv(out_tsv, &stage1)?;

            let meta_row_idx = source_row_idx.as_deref().or(row_idx.as_deref());
            let (chrom_use, pos_use, snp_mem, allele0_mem, allele1_mem) = if use_stream_bim {
                let (c, p) = resolve_assoc_chrom_pos_metadata(
                    trimmed_prefix,
                    Vec::new(),
                    Vec::new(),
                    meta_row_idx,
                    m,
                )?;
                (c, p, Vec::new(), Vec::new(), Vec::new())
            } else {
                resolve_assoc_tsv_metadata(
                    bed_prefix,
                    chrom,
                    pos,
                    snp,
                    allele0,
                    allele1,
                    meta_row_idx,
                    m,
                )?
            };

            let mut selected_indices = stage1.selected_indices.clone();
            if selected_indices.len() > 1 {
                selected_indices = algwas_stage1_ld_prune_selected(
                    &design,
                    &chrom_use,
                    &pos_use,
                    &stage1.beta,
                    &selected_indices,
                )?;
            }
            if algwas_stage1_timing_enabled() || std::env::var_os("JX_ALGWAS_DEBUG").is_some() {
                crate::bed2bit_gpu::emit_native_notice("info", &format!(
                    "ALGWAS stage1 selection summary: criterion={} best_step={} alasso_qtn={} greedy_triggered={} greedy_rescued={} final_qtn={}",
                    stage1.selection_criterion,
                    stage1.best_step,
                    stage1.alasso_selected_count,
                    stage1.greedy_fallback_triggered,
                    stage1.greedy_rescued_count,
                    selected_indices.len(),
                ));
            }
            let stage2_gpu_handoff = design.into_stage2_gpu_handoff();

            let stage2_source = make_source()?;
            let variant_meta = if use_stream_bim {
                let pfx = trimmed_prefix
                    .ok_or_else(|| "streaming BIM requires non-empty bed_prefix".to_string())?;
                AlgwasVariantMetaSource::Stream {
                    stream: BimSelectedFieldStream::open(pfx)?,
                    source_row_indices: meta_row_idx,
                }
            } else {
                AlgwasVariantMetaSource::InMemory {
                    snp: &snp_mem,
                    allele0: &allele0_mem,
                    allele1: &allele1_mem,
                }
            };

            write_stage2_tsv_from_source(
                y,
                x_cov_flat.as_ref(),
                &chrom_use,
                &pos_use,
                variant_meta,
                &stage2_source,
                n_samples,
                row_flip,
                row_maf,
                row_missing,
                out_tsv,
                &sample_idx,
                row_idx.as_deref(),
                &selected_indices,
                threads,
                scan_step.max(1),
                progress_callback,
                scan_step.max(1),
                pseudo_tsv,
                algwas_stage2_window_bp(),
                stage2_gpu_handoff,
            )
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((qtn_count, pseudo_rows, written_rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DVector;

    fn pack_dosages_012(dosages: &[u8], n_samples: usize) -> Vec<u8> {
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut out = vec![0u8; bytes_per_snp];
        for (sid, &g) in dosages.iter().enumerate() {
            let code = match g {
                0 => 0b00,
                1 => 0b10,
                2 => 0b11,
                _ => panic!("test helper only supports 0/1/2 dosages"),
            };
            out[sid >> 2] |= code << ((sid & 3) * 2);
        }
        out
    }

    fn maf_from_row(dosages: &[u8]) -> f32 {
        let af = dosages.iter().map(|&g| g as f32).sum::<f32>() / (2.0_f32 * dosages.len() as f32);
        af.min(1.0_f32 - af)
    }

    fn standardized_row(dosages: &[u8], maf: f32) -> Vec<f64> {
        let mean = 2.0_f64 * maf as f64;
        let inv_sd = 1.0_f64 / (2.0_f64 * maf as f64 * (1.0_f64 - maf as f64)).sqrt();
        dosages
            .iter()
            .map(|&g| ((g as f64) - mean) * inv_sd)
            .collect()
    }

    fn build_test_design(rows: &[Vec<u8>]) -> (AlgwasPackedDesign<'static>, Vec<f32>) {
        let n_samples = rows[0].len();
        let mut packed = Vec::<u8>::new();
        let mut row_maf = Vec::<f32>::with_capacity(rows.len());
        for row in rows {
            row_maf.push(maf_from_row(row));
            packed.extend_from_slice(&pack_dosages_012(row, n_samples));
        }
        let design = AlgwasPackedDesign::from_parts(
            Cow::Owned(packed),
            n_samples,
            vec![false; rows.len()],
            row_maf.clone(),
            (0..n_samples).collect(),
            None,
            0,
        )
        .unwrap();
        (design, row_maf)
    }

    #[test]
    fn msgps_alasso_weights_match_dense_ridge_reference() {
        let rows = vec![
            vec![0u8, 0, 1, 1, 2, 2],
            vec![0u8, 1, 0, 1, 0, 1],
            vec![2u8, 1, 2, 1, 0, 0],
        ];
        let n_samples = rows[0].len();
        let n_features = rows.len();
        let (design, row_maf) = build_test_design(&rows);
        let proj = CovariateProjection::new(&[], n_samples, 0).unwrap();
        let y = vec![0.0_f64, 0.2, 1.0, 1.2, 2.1, 2.0];
        let y_resid = proj.residualize_y(&y).unwrap();
        let (diag_xtx, xty) = design
            .scan_diag_and_xty_residualized(&proj, &y_resid)
            .unwrap();
        let cfg = AlgwasConfig::default();
        let adaptive_init =
            compute_unified_alasso_init(&design, &proj, &y_resid, &diag_xtx, &xty, &cfg, false)
                .unwrap();
        let weights = adaptive_init.penalty_weights;

        let y_mean = y.iter().sum::<f64>() / n_samples as f64;
        let y_centered: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
        let mut x_data = vec![0.0_f64; n_samples * n_features];
        for (j, row) in rows.iter().enumerate() {
            let xj = standardized_row(row, row_maf[j]);
            for i in 0..n_samples {
                x_data[i * n_features + j] = xj[i];
            }
        }
        let x = DMatrix::<f64>::from_row_slice(n_samples, n_features, &x_data);
        let yv = DVector::<f64>::from_row_slice(&y_centered);
        let xtx = x.transpose() * &x + DMatrix::<f64>::identity(n_features, n_features) * 0.001_f64;
        let xty_ref = x.transpose() * yv;
        let beta = xtx.lu().solve(&xty_ref).unwrap();

        for j in 0..n_features {
            let want = beta[j]
                .abs()
                .max(DEFAULT_STAGE1_ALASSO_WEIGHT_FLOOR as f64)
                .powf(-(DEFAULT_STAGE1_ALASSO_GAMMA as f64));
            let got = weights[j] as f64;
            let rel = ((got - want).abs()) / want.max(1e-8_f64);
            assert!(rel < 1e-3_f64, "j={j} got={got} want={want} rel={rel}");
        }
        assert!(weights[0] < weights[1]);
        assert!(weights[0] < weights[2]);
    }

    #[test]
    fn algwas_stage1_selects_strong_signal() {
        let rows = vec![
            vec![0u8, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
            vec![0u8, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            vec![2u8, 2, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1],
            vec![0u8, 0, 1, 1, 2, 2, 1, 1, 0, 0, 1, 1],
        ];
        let n_samples = rows[0].len();
        let (design, row_maf) = build_test_design(&rows);
        let proj = CovariateProjection::new(&[], n_samples, 0).unwrap();
        let x0 = standardized_row(&rows[0], row_maf[0]);
        let x1 = standardized_row(&rows[1], row_maf[1]);
        let y: Vec<f64> = (0..n_samples)
            .map(|i| 5.0_f64 * x0[i] + 0.35_f64 * x1[i] + ((i % 3) as f64 - 1.0_f64) * 0.02_f64)
            .collect();
        let cfg = AlgwasConfig {
            lambda_steps: 32,
            lambda_min_ratio: 1e-3_f32,
            qtn_bound: None,
            lasso: crate::lasso::LassoConfig {
                max_admm_iter: 128,
                max_pcg_iter: 96,
                active_cd_tol: 1e-5_f32,
                active_kkt_tol: 5e-5_f32,
                ..crate::lasso::LassoConfig::default()
            },
        };
        let res = fit_stage1_path(&design, &proj, &y, &cfg, None).unwrap();
        assert!(
            res.selected_indices.contains(&0),
            "selected={:?} lambda_best={} bic_best={}",
            res.selected_indices,
            res.lambda_best,
            res.bic_best
        );
        assert!(!res.selected_indices.is_empty());
    }

    #[test]
    fn intercept_only_stream_stats_match_manual_formulas() {
        let rows = vec![
            vec![0u8, 0, 1, 1, 2, 2],
            vec![0u8, 1, 0, 1, 0, 1],
            vec![2u8, 1, 2, 1, 0, 0],
        ];
        let n_samples = rows[0].len();
        let (design, row_maf) = build_test_design(&rows);
        let proj = CovariateProjection::new(&[], n_samples, 0).unwrap();
        let y = vec![0.0_f64, 0.2, 1.0, 1.2, 2.1, 2.0];
        let y_resid = proj.residualize_y(&y).unwrap();
        let (diag_xtx, xty) = design
            .scan_diag_and_xty_residualized(&proj, &y_resid)
            .unwrap();

        let y_mean = y.iter().sum::<f64>() / n_samples as f64;
        let y_centered: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
        for j in 0..rows.len() {
            let x = standardized_row(&rows[j], row_maf[j]);
            let row_sum = x.iter().sum::<f64>();
            let row_ss = x.iter().map(|v| v * v).sum::<f64>();
            let want_diag = (row_ss - row_sum * row_sum / n_samples as f64).max(1e-12_f64);
            let got_diag = diag_xtx[j] as f64;
            let rel_diag = (got_diag - want_diag).abs() / want_diag.max(1e-8_f64);
            assert!(
                rel_diag < 1e-5_f64,
                "diag j={j} got={got_diag} want={want_diag} rel={rel_diag}"
            );

            let want_xty = x
                .iter()
                .zip(y_centered.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let got_xty = xty[j] as f64;
            let rel_xty = (got_xty - want_xty).abs() / want_xty.abs().max(1e-8_f64);
            assert!(
                rel_xty < 1e-5_f64,
                "xty j={j} got={got_xty} want={want_xty} rel={rel_xty}"
            );
        }
    }

    #[test]
    fn algwas_stage1_lm_screen_prefers_strong_marginal_signal() {
        let xty = vec![0.5_f32, 8.0_f32, 3.0_f32, 0.1_f32];
        let diag = vec![1.0_f32, 4.0_f32, 9.0_f32, 1.0_f32];
        let rows = select_stage1_lm_screen_rows(&xty, &diag, 2);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], 1);
        assert_eq!(rows[1], 2);
    }

    #[test]
    fn algwas_stage1_site_cap_default_matches_spec() {
        assert_eq!(algwas_stage1_site_cap(0), 1);
        assert_eq!(algwas_stage1_site_cap(1), 2);
        assert_eq!(algwas_stage1_site_cap(12), 6);
        assert_eq!(algwas_stage1_site_cap(144), 24);
        assert_eq!(algwas_stage1_site_cap(1_400), 74);
        assert_eq!(algwas_stage1_site_cap(10_000), 100);
    }

    #[test]
    fn stage2_background_model_df_uses_effective_rank_for_collinear_covariates() {
        let n = 10usize;
        let y: Vec<f64> = (0..n)
            .map(|i| 1.5_f64 + 0.7_f64 * (i as f64) + ((i % 3) as f64 - 1.0_f64) * 0.25_f64)
            .collect();
        let cov: Vec<f64> = (0..n).map(|i| (i as f64 - 4.5_f64) * 0.5_f64).collect();

        let fit_with_dups = |dups: usize| -> Stage2BackgroundModel {
            let q = 1 + dups;
            let mut x_bg = vec![0.0_f64; n * q];
            for i in 0..n {
                x_bg[i * q] = 1.0_f64;
                for d in 0..dups {
                    x_bg[i * q + 1 + d] = cov[i];
                }
            }
            let (xtx, xty) = compute_background_gram_and_rhs(&y, &x_bg, n, q).unwrap();
            build_stage2_background_model(&y, &x_bg, &xtx, &xty, n, q, (0..q).collect()).unwrap()
        };

        let m1 = fit_with_dups(1);
        let m2 = fit_with_dups(2);
        let m4 = fit_with_dups(4);
        assert_eq!(m1.df, (n as i32) - 2);
        assert_eq!(m2.df, m1.df);
        assert_eq!(m4.df, m1.df);
        assert!((m2.rss - m1.rss).abs() < 1e-10);
        assert!((m4.rss - m1.rss).abs() < 1e-10);
    }

    #[test]
    fn stage1_and_stage2_covariate_projection_is_invariant_to_extreme_column_scaling() {
        let n = 32usize;
        let c1: Vec<f64> = (0..n).map(|i| ((i as f64) - 15.5_f64) * 0.25_f64).collect();
        // Binary fractions preserve the intended covariate exactly after the large shift.
        let c2: Vec<f64> = (0..n).map(|i| (((i * 7) % 11) as f64 - 5.0_f64) * 0.375_f64).collect();
        let snp_g: Vec<u8> = (0..n).map(|i| (i % 3) as u8).collect();
        let qtn_g: Vec<u8> = (0..n).map(|i| ((i / 3) % 3) as u8).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                2.0_f64
                    + 1.8_f64 * c1[i]
                    - 0.9_f64 * c2[i]
                    + 1.5_f64 * (snp_g[i] as f64)
                    + 0.65_f64 * (qtn_g[i] as f64)
                    + ((i % 5) as f64 - 2.0_f64) * 0.1_f64
            })
            .collect();

        let mut cov_unit = Vec::with_capacity(n * 2);
        let mut cov_scaled = Vec::with_capacity(n * 2);
        let mut cov_shifted = Vec::with_capacity(n * 2);
        let mut xbg_unit = Vec::with_capacity(n * 3);
        let mut xbg_scaled = Vec::with_capacity(n * 3);
        let mut xbg_shifted = Vec::with_capacity(n * 3);
        for i in 0..n {
            cov_unit.push(c1[i]);
            cov_unit.push(c2[i]);
            cov_scaled.push(c1[i]);
            cov_scaled.push(c2[i] * 1e7_f64);
            cov_shifted.push(c1[i]);
            cov_shifted.push(c2[i] + 1e9_f64);
            xbg_unit.extend_from_slice(&[1.0_f64, c1[i], c2[i]]);
            xbg_scaled.extend_from_slice(&[1.0_f64, c1[i], c2[i] * 1e7_f64]);
            xbg_shifted.extend_from_slice(&[1.0_f64, c1[i], c2[i] + 1e9_f64]);
        }

        let proj_unit = CovariateProjection::new(&cov_unit, n, 2).unwrap();
        let proj_scaled = CovariateProjection::new(&cov_scaled, n, 2).unwrap();
        let proj_shifted = CovariateProjection::new(&cov_shifted, n, 2).unwrap();
        assert_eq!(proj_unit.q, 3);
        assert_eq!(proj_scaled.q, 3);
        assert_eq!(proj_shifted.q, 3);
        let ry_unit = proj_unit.residualize_y(&y).unwrap();
        let ry_scaled = proj_scaled.residualize_y(&y).unwrap();
        let ry_shifted = proj_shifted.residualize_y(&y).unwrap();
        for i in 0..n {
            assert!((ry_unit[i] - ry_scaled[i]).abs() < 1e-5_f32);
            assert!((ry_unit[i] - ry_shifted[i]).abs() < 1e-5_f32);
        }

        let (xtx_u, xty_u) = compute_background_gram_and_rhs(&y, &xbg_unit, n, 3).unwrap();
        let (xtx_s, xty_s) = compute_background_gram_and_rhs(&y, &xbg_scaled, n, 3).unwrap();
        let (xtx_sh, xty_sh) = compute_background_gram_and_rhs(&y, &xbg_shifted, n, 3).unwrap();
        let bg_u = build_stage2_background_model(&y, &xbg_unit, &xtx_u, &xty_u, n, 3, vec![0, 1, 2]).unwrap();
        let bg_s = build_stage2_background_model(&y, &xbg_scaled, &xtx_s, &xty_s, n, 3, vec![0, 1, 2]).unwrap();
        let bg_sh = build_stage2_background_model(&y, &xbg_shifted, &xtx_sh, &xty_sh, n, 3, vec![0, 1, 2]).unwrap();
        assert_eq!(bg_u.df, (n as i32) - 3);
        assert_eq!(bg_s.df, bg_u.df);
        assert_eq!(bg_sh.df, bg_u.df);
        assert!((bg_u.rss - bg_s.rss).abs() < 1e-10);
        assert!((bg_u.rss - bg_sh.rss).abs() < 1e-10);
        for i in 0..n {
            assert!((bg_u.y_resid[i] - bg_s.y_resid[i]).abs() < 1e-10);
            assert!((bg_u.y_resid[i] - bg_sh.y_resid[i]).abs() < 1e-10);
        }

        // Verify Stage 2 CPU scan stays invariant under +1e9 covariate shift (both unmasked & masked).
        let mut packed = Vec::new();
        packed.extend_from_slice(&pack_dosages_012(&snp_g, n));
        packed.extend_from_slice(&pack_dosages_012(&qtn_g, n));
        let row_flip = vec![false, false];
        let row_maf = vec![maf_from_row(&snp_g), maf_from_row(&qtn_g)];
        let row_missing = vec![0.0_f32, 0.0_f32];
        let chrom = vec!["1".to_string(), "2".to_string()];
        let pos = vec![10_000_i64, 20_000_i64];
        let snp_names = vec!["snp0".to_string(), "qtn1".to_string()];
        let a0 = vec!["A".to_string(), "A".to_string()];
        let a1 = vec!["G".to_string(), "G".to_string()];
        let sample_idx: Vec<usize> = (0..n).collect();
        let tmp_dir = std::env::temp_dir();
        let out_unit = tmp_dir.join("algwas_stage2_unit_cov_test.tsv");
        let out_shift = tmp_dir.join("algwas_stage2_shift_cov_test.tsv");
        let _ = std::fs::remove_file(&out_unit);
        let _ = std::fs::remove_file(&out_shift);
        write_stage2_tsv(
            &y,
            &cov_unit,
            &chrom,
            &pos,
            &snp_names,
            &a0,
            &a1,
            Cow::Borrowed(&packed),
            n,
            &row_flip,
            &row_maf,
            &row_missing,
            out_unit.to_str().unwrap(),
            &sample_idx,
            None,
            &[1usize],
            1,
            16,
            None,
            16,
            None,
            5_000_000,
        )
        .unwrap();
        write_stage2_tsv(
            &y,
            &cov_shifted,
            &chrom,
            &pos,
            &snp_names,
            &a0,
            &a1,
            Cow::Borrowed(&packed),
            n,
            &row_flip,
            &row_maf,
            &row_missing,
            out_shift.to_str().unwrap(),
            &sample_idx,
            None,
            &[1usize],
            1,
            16,
            None,
            16,
            None,
            5_000_000,
        )
        .unwrap();
        let text_unit = std::fs::read_to_string(&out_unit).unwrap();
        let text_shift = std::fs::read_to_string(&out_shift).unwrap();
        let _ = std::fs::remove_file(&out_unit);
        let _ = std::fs::remove_file(&out_shift);
        assert_eq!(text_unit, text_shift);
        for (row, line) in text_shift.lines().skip(1).enumerate() {
            let cols: Vec<&str> = line.split('\t').collect();
            let beta: f64 = cols[7].parse().unwrap();
            let se: f64 = cols[8].parse().unwrap();
            let p: f64 = cols[10].parse().unwrap();
            assert!(beta.is_finite() && se.is_finite() && se > 0.0);
            assert!((0.0..=1.0).contains(&p));
            if row == 0 {
                assert!(p < 1e-6);
            }
        }
    }

    #[test]
    fn algwas_stage1_ld_prune_removes_redundant_same_chrom_sites() {
        let rows = vec![
            vec![0u8, 0, 1, 1, 2, 2, 1, 1],
            vec![0u8, 0, 1, 1, 2, 2, 1, 1],
            vec![2u8, 1, 2, 1, 0, 0, 1, 1],
        ];
        let (design, _row_maf) = build_test_design(&rows);
        let chrom = vec!["1".to_string(), "1".to_string(), "2".to_string()];
        let pos = vec![100_i64, 120_i64, 200_i64];
        let beta = vec![0.4_f32, 1.2_f32, 0.8_f32];
        let selected = vec![0usize, 1usize, 2usize];

        let kept = algwas_stage1_ld_prune_selected(&design, &chrom, &pos, &beta, &selected)
            .expect("ld prune should succeed");

        assert_eq!(kept, vec![1usize, 2usize]);
    }

    #[test]
    fn algwas_stage1_stream_warm_state_matches_independent_refits() {
        let rows = vec![
            vec![0u8, 0, 1, 1, 2, 2, 1, 1, 0, 0, 1, 1],
            vec![0u8, 1, 2, 1, 0, 1, 2, 1, 0, 1, 0, 1],
            vec![2u8, 2, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1],
            vec![1u8, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2],
            vec![0u8, 1, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1],
        ];
        let n_samples = rows[0].len();
        let (design, row_maf) = build_test_design(&rows);
        let x_cov: Vec<f64> = (0..n_samples)
            .map(|i| (i as f64 - 5.5_f64) * 0.15_f64)
            .collect();
        let proj = CovariateProjection::new(&x_cov, n_samples, 1).unwrap();
        let x0 = standardized_row(&rows[0], row_maf[0]);
        let x2 = standardized_row(&rows[2], row_maf[2]);
        let x4 = standardized_row(&rows[4], row_maf[4]);
        let y: Vec<f64> = (0..n_samples)
            .map(|i| {
                2.5_f64 * x0[i] - 0.9_f64 * x2[i] + 0.35_f64 * x4[i] + 0.2_f64 * x_cov[i]
                    - 0.03_f64 * (i as f64)
            })
            .collect();
        let cfg = AlgwasConfig {
            lambda_steps: 10,
            lambda_min_ratio: 1e-2_f32,
            qtn_bound: None,
            lasso: crate::lasso::LassoConfig {
                max_admm_iter: 128,
                max_pcg_iter: 96,
                active_cd_tol: 1e-6_f32,
                active_kkt_tol: 5e-6_f32,
                ..crate::lasso::LassoConfig::default()
            },
        };

        let y_resid = proj.residualize_y(&y).unwrap();
        let (diag_xtx, xty) = design
            .scan_diag_and_xty_residualized(&proj, &y_resid)
            .unwrap();
        let adaptive_init =
            compute_unified_alasso_init(&design, &proj, &y_resid, &diag_xtx, &xty, &cfg, false)
                .unwrap();
        let mut penalty_weights = adaptive_init.penalty_weights;
        for w in &mut penalty_weights {
            if !w.is_finite() || *w <= 0.0_f32 {
                *w = 1.0_f32;
            }
        }
        let initial_working_set = select_stage1_lm_screen_rows(
            &xty,
            &diag_xtx,
            algwas_stage1_initial_working_set_cap(design.n_features()),
        );
        let lambda_max = weighted_lambda_max(&xty, &penalty_weights);
        let lambda_min = (lambda_max * cfg.lambda_min_ratio).max(lambda_max * 1e-6_f32);
        let lambda_span = (lambda_min / lambda_max).max(1e-6_f32);

        let mut beta_prev: Option<Vec<f32>> = None;
        let mut warm_state: Option<AlgwasStage1WarmState> = None;
        for step in 0..cfg.lambda_steps {
            let t = if cfg.lambda_steps <= 1 {
                0.0_f32
            } else {
                step as f32 / (cfg.lambda_steps - 1) as f32
            };
            let lambda = lambda_max * lambda_span.powf(t);
            let (beta_refit, rss_refit, conv_refit, _iters_refit) =
                fit_algwas_stage1_active_from_stats(
                    &design,
                    &proj,
                    &y_resid,
                    &xty,
                    &diag_xtx,
                    &penalty_weights,
                    lambda,
                    &cfg,
                    beta_prev.as_deref(),
                    Some(&initial_working_set),
                )
                .unwrap();
            let use_seed_rows = warm_state.is_none();
            let (beta_warm, rss_warm, conv_warm, _iters_warm, next_warm_state) =
                solve_algwas_stage1_active_from_stats(
                    &design,
                    &proj,
                    &y_resid,
                    &xty,
                    &diag_xtx,
                    &penalty_weights,
                    lambda,
                    &cfg,
                    None,
                    if use_seed_rows {
                        Some(&initial_working_set)
                    } else {
                        None
                    },
                    warm_state.take(),
                )
                .unwrap();

            assert_eq!(conv_refit, conv_warm, "lambda step={step} lambda={lambda}");
            for (j, (a, b)) in beta_refit.iter().zip(beta_warm.iter()).enumerate() {
                let diff = (*a as f64 - *b as f64).abs();
                assert!(
                    diff < 5e-5_f64,
                    "beta mismatch step={step} lambda={lambda} j={j} refit={a} warm={b} diff={diff}"
                );
            }
            let rss_diff = (rss_refit - rss_warm).abs();
            assert!(
                rss_diff < 5e-5_f64,
                "rss mismatch step={step} lambda={lambda} refit={rss_refit} warm={rss_warm} diff={rss_diff}"
            );

            beta_prev = Some(beta_refit);
            warm_state = Some(next_warm_state);
        }
    }

    #[test]
    fn algwas_unified_stage1_satisfies_global_kkt_conditions() {
        let rows = vec![
            vec![0u8, 0, 1, 1, 2, 2, 1, 1, 0, 0, 1, 1],
            vec![0u8, 1, 2, 1, 0, 1, 2, 1, 0, 1, 0, 1],
            vec![2u8, 2, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1],
            vec![1u8, 1, 0, 0, 2, 2, 1, 1, 0, 0, 2, 2],
            vec![0u8, 1, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1],
            vec![2u8, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1],
        ];
        let n_samples = rows[0].len();
        let n_features = rows.len();
        let (design, row_maf) = build_test_design(&rows);
        let x_cov: Vec<f64> = (0..n_samples)
            .map(|i| (i as f64 - 5.5_f64) * 0.2_f64)
            .collect();
        let proj = CovariateProjection::new(&x_cov, n_samples, 1).unwrap();
        let x0 = standardized_row(&rows[0], row_maf[0]);
        let x2 = standardized_row(&rows[2], row_maf[2]);
        let y: Vec<f64> = (0..n_samples)
            .map(|i| {
                2.5_f64 * x0[i] - 1.1_f64 * x2[i]
                    + 0.3_f64 * x_cov[i]
                    + ((i % 4) as f64 - 1.5_f64) * 0.05_f64
            })
            .collect();
        let cfg = AlgwasConfig {
            lambda_steps: 16,
            lambda_min_ratio: 1e-2_f32,
            qtn_bound: None,
            lasso: crate::lasso::LassoConfig {
                max_admm_iter: 128,
                max_pcg_iter: 128,
                active_cd_tol: 1e-6_f32,
                active_kkt_tol: 5e-6_f32,
                ..crate::lasso::LassoConfig::default()
            },
        };
        let y_resid = proj.residualize_y(&y).unwrap();
        let (diag_xtx, xty) = design
            .scan_diag_and_xty_residualized(&proj, &y_resid)
            .unwrap();
        let adaptive_init =
            compute_unified_alasso_init(&design, &proj, &y_resid, &diag_xtx, &xty, &cfg, true)
                .unwrap();
        let weights = adaptive_init.penalty_weights;
        let lambda_max = weighted_lambda_max(&xty, &weights);
        let lambda = lambda_max * 0.15_f32;
        let (beta, _rss, converged, _iters) = fit_algwas_stage1_active_from_stats(
            &design, &proj, &y_resid, &xty, &diag_xtx, &weights, lambda, &cfg, None, None,
        )
        .unwrap();
        assert!(
            converged,
            "unified stage1 active KKT solver should converge"
        );

        let mut fitted = vec![0.0_f32; n_samples];
        design
            .apply_x_resid_into(&proj, &beta, &mut fitted)
            .unwrap();
        let residual: Vec<f32> = y_resid
            .iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let mut grad = vec![0.0_f32; n_features];
        design
            .apply_xt_resid_into(&proj, &residual, &mut grad)
            .unwrap();

        let kkt_check_tol = 5e-4_f64;
        for j in 0..n_features {
            let g = grad[j] as f64;
            let pen = (lambda as f64) * (weights[j] as f64);
            if beta[j].abs() > 1e-5_f32 {
                let target = pen * (beta[j].signum() as f64);
                assert!(
                    (g - target).abs() <= kkt_check_tol * (1.0_f64 + pen.abs()),
                    "active KKT violation j={j} beta={} grad={g} target={target}",
                    beta[j]
                );
            } else {
                assert!(
                    g.abs() <= pen + kkt_check_tol * (1.0_f64 + pen.abs()),
                    "inactive KKT violation j={j} grad={g} pen={pen}"
                );
            }
        }
    }

    #[test]
    fn algwas_active_kkt_does_not_report_converged_when_cd_exhausted() {
        // Two highly correlated columns (r > 0.95) with tiny CD sweep budget:
        // even with zero out-of-active violators, solver must NOT report converged=true.
        let n_samples = 24usize;
        let row0: Vec<u8> = (0..n_samples).map(|i| (i % 3) as u8).collect();
        let mut row1 = row0.clone();
        row1[0] = (row1[0] + 1) % 3;
        let rows = vec![row0, row1];
        let (design, row_maf) = build_test_design(&rows);
        let proj = CovariateProjection::new(&[], n_samples, 0).unwrap();
        let x0 = standardized_row(&rows[0], row_maf[0]);
        let x1 = standardized_row(&rows[1], row_maf[1]);
        let y: Vec<f64> = (0..n_samples)
            .map(|i| 4.0_f64 * x0[i] - 3.5_f64 * x1[i] + ((i % 4) as f64 - 1.5_f64) * 0.05_f64)
            .collect();
        let y_resid = proj.residualize_y(&y).unwrap();
        let (diag_xtx, xty) = design
            .scan_diag_and_xty_residualized(&proj, &y_resid)
            .unwrap();
        let weights = vec![1.0_f32; 2];
        let lambda = weighted_lambda_max(&xty, &weights) * 0.05_f32;

        let mut cfg_short = AlgwasConfig::default();
        cfg_short.lasso.max_active_outer_iter = 1;
        cfg_short.lasso.max_active_cd_sweeps = 5;
        cfg_short.lasso.active_cd_tol = 1e-6_f32;
        cfg_short.lasso.active_kkt_tol = 1e-5_f32;
        let (_beta_short, _rss_short, conv_short, _iters_short) =
            fit_algwas_stage1_active_from_stats(
                &design,
                &proj,
                &y_resid,
                &xty,
                &diag_xtx,
                &weights,
                lambda,
                &cfg_short,
                None,
                Some(&[0usize, 1usize]),
            )
            .unwrap();
        assert!(
            !conv_short,
            "exhausted CD sweeps on highly correlated active columns must not report converged=true"
        );

        let mut cfg_full = AlgwasConfig::default();
        cfg_full.lasso.max_active_outer_iter = 16;
        cfg_full.lasso.max_active_cd_sweeps = 2000;
        cfg_full.lasso.active_cd_tol = 1e-6_f32;
        cfg_full.lasso.active_kkt_tol = 1e-5_f32;
        let (_beta_full, _rss_full, conv_full, _iters_full) = fit_algwas_stage1_active_from_stats(
            &design,
            &proj,
            &y_resid,
            &xty,
            &diag_xtx,
            &weights,
            lambda,
            &cfg_full,
            None,
            Some(&[0usize, 1usize]),
        )
        .unwrap();
        assert!(
            conv_full,
            "sufficient CD sweeps should converge and pass active+inactive KKT check"
        );
    }

    #[test]
    fn algwas_unified_stage1_two_stage_recovers_secondary_signal() {
        // 36 samples, 12 SNPs with fixed small candidate pool K_cand = 3 < p = 12.
        // SNP 0 (beta=3.0) and SNP 1 (beta=2.0) have strong negative correlation (~ -2/3),
        // so SNP 1's marginal correlation with y is near 0 and misses marginal top-3 screening,
        // while Two-stage unweighted BASIL pre-screening uncovers SNP 1 conditionally.
        let n_samples = 36usize;
        let mut rows = vec![vec![0u8; n_samples]; 12];
        for i in 0..n_samples {
            let g0 = (i % 3) as u8;
            rows[0][i] = g0;
            rows[1][i] = if i % 6 == 0 { g0 } else { 2 - g0 };
            // SNPs 2..5 have moderate correlation with SNP 0 so they outrank SNP 1 marginally.
            rows[2][i] = if i < 20 { g0 } else { 1 };
            rows[3][i] = if i < 18 { g0 } else { ((i + 1) % 3) as u8 };
            rows[4][i] = if i % 2 == 0 { g0 } else { 1 };
            rows[5][i] = if i % 3 == 0 { g0 } else { ((i * 2) % 3) as u8 };
            for j in 6..12 {
                rows[j][i] = ((i * (j + 1) + j * 5) % 3) as u8;
            }
        }
        let (design, row_maf) = build_test_design(&rows);
        let proj = CovariateProjection::new(&[], n_samples, 0).unwrap();
        let x0 = standardized_row(&rows[0], row_maf[0]);
        let x1 = standardized_row(&rows[1], row_maf[1]);
        let y: Vec<f64> = (0..n_samples)
            .map(|i| 3.0_f64 * x0[i] + 2.0_f64 * x1[i] + ((i % 3) as f64 - 1.0_f64) * 0.01_f64)
            .collect();
        let cfg = AlgwasConfig {
            lambda_steps: 32,
            lambda_min_ratio: 1e-3_f32,
            qtn_bound: None,
            lasso: crate::lasso::LassoConfig {
                max_admm_iter: 128,
                max_pcg_iter: 128,
                active_cd_tol: 1e-6_f32,
                active_kkt_tol: 5e-6_f32,
                ..crate::lasso::LassoConfig::default()
            },
        };
        let y_resid = proj.residualize_y(&y).unwrap();
        let (diag_xtx, xty) = design
            .scan_diag_and_xty_residualized(&proj, &y_resid)
            .unwrap();

        let init_one = compute_unified_alasso_init_with_pool_cap(
            &design,
            &proj,
            &y_resid,
            &diag_xtx,
            &xty,
            &cfg,
            false,
            Some(3),
        )
        .unwrap();
        let init_two = compute_unified_alasso_init_with_pool_cap(
            &design,
            &proj,
            &y_resid,
            &diag_xtx,
            &xty,
            &cfg,
            true,
            Some(3),
        )
        .unwrap();

        assert!(
            !init_one.seed_working_set.contains(&1),
            "one-stage marginal screen should not pre-seed suppressed SNP 1"
        );
        assert!(
            init_two.seed_working_set.contains(&1),
            "two-stage BASIL pre-screen should uncover suppressed SNP 1, got {:?}",
            init_two.seed_working_set
        );
        assert!(
            init_two.penalty_weights[1] < init_one.penalty_weights[1],
            "two-stage should assign smaller adaptive weight to SNP 1 (two={}, one={})",
            init_two.penalty_weights[1],
            init_one.penalty_weights[1]
        );

        let res = fit_stage1_path_unified_with_pool_cap(
            &design,
            &proj,
            &y,
            &cfg,
            None,
            Some(true),
            Some(3),
        )
        .unwrap();
        assert!(
            res.selected_indices.contains(&0) && res.selected_indices.contains(&1),
            "expected both primary (0) and secondary (1) signals, got {:?}",
            res.selected_indices
        );
    }

    #[test]
    fn algwas_stage2_window_exclusion_matches_conditional_ols() {
        // 12 samples, 6 SNPs testing all Stage 2 window-exclusion cases:
        // Selected QTNs: idx 0 (chr1:10Mb) and idx 2 (chr1:16Mb), window = 5Mb.
        // - idx 0 (chr1:10Mb, qtn0 itself): excludes {qtn0}, keeps {qtn1}
        // - idx 1 (chr1:13Mb, within 5Mb of both): excludes {qtn0, qtn1}, keeps {}
        // - idx 2 (chr1:16Mb, qtn1 itself): excludes {qtn1}, keeps {qtn0}
        // - idx 3 (chr1:18Mb, within 5Mb of qtn1 only): excludes {qtn1}, keeps {qtn0}
        // - idx 4 (chr1:30Mb, outside both windows): excludes {}, keeps {qtn0, qtn1}
        // - idx 5 (chr2:10Mb, same pos as qtn0 on chr2): excludes {}, keeps {qtn0, qtn1}
        let rows = vec![
            vec![0u8, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2],
            vec![0u8, 1, 1, 2, 2, 1, 0, 1, 2, 0, 0, 2],
            vec![2u8, 1, 0, 0, 1, 2, 2, 1, 0, 1, 2, 0],
            vec![2u8, 1, 0, 1, 1, 2, 1, 1, 0, 1, 2, 1],
            vec![0u8, 2, 0, 2, 1, 0, 2, 0, 1, 2, 0, 1],
            vec![1u8, 0, 2, 1, 0, 2, 1, 2, 0, 1, 0, 2],
        ];
        let n = rows[0].len();
        let m = rows.len();
        let bytes_per_snp = n.div_ceil(4);
        let mut packed = Vec::with_capacity(m * bytes_per_snp);
        let mut row_maf = Vec::with_capacity(m);
        for row in &rows {
            packed.extend_from_slice(&pack_dosages_012(row, n));
            let sum: f64 = row.iter().map(|&v| v as f64).sum();
            row_maf.push((sum / (2.0 * n as f64)) as f32);
        }
        let row_flip = vec![false; m];
        let row_missing = vec![0.0_f32; m];
        let sample_indices: Vec<usize> = (0..n).collect();
        let x_cov: Vec<f64> = (0..n).map(|i| (i as f64 - 5.5) * 0.25).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                1.5 + 0.6 * x_cov[i] + 1.8 * (rows[0][i] as f64) - 1.2 * (rows[2][i] as f64)
                    + 0.35 * (rows[4][i] as f64)
                    + ((i % 3) as f64 - 1.0) * 0.15
            })
            .collect();
        let chrom = vec![
            "1".to_string(),
            "1".to_string(),
            "1".to_string(),
            "1".to_string(),
            "1".to_string(),
            "2".to_string(),
        ];
        let pos = vec![
            10_000_000_i64,
            13_000_000_i64,
            16_000_000_i64,
            18_000_000_i64,
            30_000_000_i64,
            10_000_000_i64,
        ];
        let snp: Vec<String> = (0..m).map(|j| format!("snp{j}")).collect();
        let allele0 = vec!["A".to_string(); m];
        let allele1 = vec!["G".to_string(); m];
        let selected_indices = vec![0usize, 2usize];

        let tmp_dir = std::env::temp_dir();
        let out_path = tmp_dir.join(format!("algwas_stage2_win_test_{}.tsv", std::process::id()));
        let pseudo_path = tmp_dir.join(format!(
            "algwas_stage2_win_pseudo_{}.tsv",
            std::process::id()
        ));
        let out_str = out_path.to_string_lossy().to_string();
        let pseudo_str = pseudo_path.to_string_lossy().to_string();

        let (k_out, pseudo_rows, written_rows) = write_stage2_tsv(
            &y,
            &x_cov,
            &chrom,
            &pos,
            &snp,
            &allele0,
            &allele1,
            Cow::Borrowed(&packed),
            n,
            &row_flip,
            &row_maf,
            &row_missing,
            &out_str,
            &sample_indices,
            None,
            &selected_indices,
            1,
            4,
            None,
            4,
            Some(&pseudo_str),
            5_000_000,
        )
        .unwrap();
        assert_eq!(k_out, 2);
        assert_eq!(pseudo_rows, 2);
        assert_eq!(written_rows, m);

        let content = std::fs::read_to_string(&out_path).unwrap();
        let _ = std::fs::remove_file(&out_path);
        let _ = std::fs::remove_file(&pseudo_path);

        let lines: Vec<&str> = content.lines().skip(1).collect();
        assert_eq!(lines.len(), m);

        let expected_kept: [Vec<usize>; 6] = [
            vec![2],    // idx 0: excludes qtn0(0), keeps qtn1(2)
            vec![],     // idx 1: excludes qtn0(0) & qtn1(2)
            vec![0],    // idx 2: excludes qtn1(2), keeps qtn0(0)
            vec![0],    // idx 3: excludes qtn1(2), keeps qtn0(0)
            vec![0, 2], // idx 4: keeps both
            vec![0, 2], // idx 5: chr2, keeps both
        ];
        let y_vec = DVector::from_column_slice(&y);

        for idx in 0..m {
            let cols: Vec<&str> = lines[idx].split('\t').collect();
            let got_beta: f64 = cols[7].parse().unwrap();
            let got_se: f64 = cols[8].parse().unwrap();
            let got_p: f64 = cols[10].parse().unwrap();

            let q_cols = 2 + expected_kept[idx].len() + 1;
            let mut x_mat = DMatrix::zeros(n, q_cols);
            for i in 0..n {
                x_mat[(i, 0)] = 1.0;
                x_mat[(i, 1)] = x_cov[i];
                for (c, &qidx) in expected_kept[idx].iter().enumerate() {
                    x_mat[(i, 2 + c)] = rows[qidx][i] as f64;
                }
                x_mat[(i, q_cols - 1)] = rows[idx][i] as f64;
            }
            let xtx = x_mat.transpose() * &x_mat;
            let xtx_inv = xtx.try_inverse().unwrap();
            let beta_hat = &xtx_inv * (x_mat.transpose() * &y_vec);
            let resid = &y_vec - &x_mat * &beta_hat;
            let df = (n - q_cols) as i32;
            let ve = resid.dot(&resid) / (df as f64);
            let want_beta = beta_hat[q_cols - 1];
            let want_se = (xtx_inv[(q_cols - 1, q_cols - 1)] * ve).sqrt();
            let want_p = student_t_p_two_sided(want_beta / want_se, df);

            assert!(
                (got_beta - want_beta).abs() < 1e-3,
                "idx={idx} beta mismatch: got={got_beta} want={want_beta}"
            );
            assert!(
                (got_se - want_se).abs() < 1e-3,
                "idx={idx} se mismatch: got={got_se} want={want_se}"
            );
            let p_rel = (got_p - want_p).abs() / want_p.max(1e-12);
            assert!(
                p_rel < 2e-2,
                "idx={idx} pwald mismatch: got={got_p:.4e} want={want_p:.4e} rel={p_rel}"
            );
        }
    }

    fn pack_bed_codes_for_test(rows: &[Vec<u8>], n_samples: usize) -> Vec<u8> {
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; rows.len() * bytes_per_snp];
        for (r, codes) in rows.iter().enumerate() {
            assert_eq!(codes.len(), n_samples);
            for (s, &c) in codes.iter().enumerate() {
                packed[r * bytes_per_snp + (s >> 2)] |= (c & 0b11) << ((s & 3) * 2);
            }
        }
        packed
    }

    #[test]
    fn test_algwas_safe_kkt_row_std_norm_handles_hwe_excess_homozygosity() {
        // Equal 0/0 (0b00) and 1/1 (0b11), zero heterozygotes -> p = 0.5, HWE var = 0.5,
        // so standardized entries are +/-sqrt(2) and ||X_std,j||_2 = sqrt(2n) > sqrt(n).
        let n = 400usize;
        let mut hom_only = vec![0u8; n];
        for i in 0..n {
            hom_only[i] = if i < n / 2 { 0b00 } else { 0b11 };
        }
        let mut hwe_row = vec![0u8; n];
        for i in 0..n {
            hwe_row[i] = match i % 4 {
                0 => 0b00,
                1 | 2 => 0b10,
                _ => 0b11,
            };
        }
        let packed = pack_bed_codes_for_test(&[hom_only, hwe_row], n);
        let sample_idx: Vec<usize> = (0..n).collect();
        let design = AlgwasPackedDesign::from_parts(
            Cow::Borrowed(&packed),
            n,
            vec![false, false],
            vec![0.5_f32, 0.5_f32],
            sample_idx,
            None,
            1,
        )
        .unwrap();

        let sqrt_n = (n as f64).sqrt();
        let sqrt_2n = (2.0_f64 * n as f64).sqrt();
        assert!(
            ((design.row_std_norm[0] as f64) - sqrt_2n).abs() < 1e-3,
            "expected sqrt(2n)={sqrt_2n:.4}, got {}",
            design.row_std_norm[0]
        );
        assert!(
            ((design.row_std_norm[1] as f64) - sqrt_n).abs() < 1e-3,
            "expected sqrt(n)={sqrt_n:.4}, got {}",
            design.row_std_norm[1]
        );

        // Construct a residual aligned with row 0 (||r||_2 = 1.0, ref_grad = 0):
        // old sqrt(n) bound would give 20.0 < threshold 24.0 and miss the violator;
        // exact per-SNP norm gives sqrt(2n) ~= 28.28 >= actual gradient ~= 28.28 > 24.0.
        let mut r = vec![0.0_f32; n];
        let val = (1.0_f64 / (n as f64).sqrt()) as f32;
        for i in 0..n {
            r[i] = if i < n / 2 { -val } else { val };
        }
        let penalty_weights = vec![1.0_f32; 2];
        let active_mask = vec![false; 2];
        let (violators, grad) = design
            .scan_kkt_violators_bitwise_orthogonal(&r, &active_mask, &penalty_weights, 24.0_f32, 1e-4)
            .unwrap();
        assert_eq!(violators, vec![0]);
        let true_grad = (grad[0] as f64).abs();
        let old_upper = sqrt_n * 1.0_f64;
        let new_upper = (design.row_std_norm[0] as f64) * 1.0_f64;
        assert!(old_upper < 24.0 && true_grad > 24.0);
        assert!(
            new_upper + 1e-4 * new_upper >= true_grad,
            "exact norm bound {new_upper} must upper-bound true gradient {true_grad}"
        );
    }

    #[test]
    fn test_algwas_stage2_qtn_mean_imputation_prevents_missingness_spurious_assoc() {
        // Tested SNP has identical genotypes and missing mask as a retained background QTN,
        // and phenotype depends ONLY on missingness. Use AF = 0.25 (50% 0/0 + 50% 0/1 among
        // non-missing) so mean imputation gives 0.5 while legacy major-allele imputation gave 0.0.
        // With unified mean imputation, the tested SNP is strictly collinear with the QTN (NaN).
        let n = 400usize;
        let mut snp_codes = vec![0u8; n];
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            if i < 16 {
                snp_codes[i] = 0b01; // missing (4%)
                y[i] = 10.0;
            } else {
                snp_codes[i] = if i % 2 == 0 { 0b00 } else { 0b10 };
                y[i] = 0.0;
            }
        }
        let packed = pack_bed_codes_for_test(&[snp_codes.clone()], n);
        let bytes_per_snp = n.div_ceil(4);
        let sample_idx: Vec<usize> = (0..n).collect();
        let qtn_rows = decode_packed_rows_to_sample_major_mean_imputed(
            &packed,
            bytes_per_snp,
            &sample_idx,
            &[false],
            &[0.25_f32],
        )
        .unwrap();
        assert!(
            (qtn_rows[0] - 0.5_f64).abs() < 1e-12,
            "missing QTN entry must be mean-imputed to 0.5 at AF=0.25, got {}",
            qtn_rows[0]
        );

        let q_total = 2usize; // intercept + 1 QTN
        let mut x_bg = vec![0.0_f64; n * q_total];
        for i in 0..n {
            x_bg[i * q_total] = 1.0;
            x_bg[i * q_total + 1] = qtn_rows[i];
        }
        let full_bg =
            build_stage2_background_model(&y, &x_bg, &[], &[], n, q_total, vec![0, 1]).unwrap();
        let stats = compute_stage2_single_row_f64(
            &packed[..bytes_per_snp],
            false,
            0.25_f32,
            &sample_idx,
            0,
            &full_bg,
            &[],
        );
        assert!(
            stats.iter().all(|v| v.is_nan()),
            "collinear SNP with identical missing mask must be unestimable (NaN), got {:?}",
            stats
        );
    }

    #[test]
    fn test_algwas_stage2_gpu_cancellation_triggers_f64_recheck() {
        // Reproduces large-n f32 cancellation where ss_val - t2 ~= 0.0146 > 1e-8 on a duplicate
        // column. The gate must trigger CPU f64 recheck, while normal non-collinear SNPs bypass it.
        assert!(stage2_gpu_needs_f64_recheck(480_000.0, 0.0146));
        assert!(stage2_gpu_needs_f64_recheck(100.0, 1e-3));
        assert!(stage2_gpu_needs_f64_recheck(480_000.0, -0.5));
        assert!(stage2_gpu_needs_f64_recheck(480_000.0, f64::NAN));
        assert!(!stage2_gpu_needs_f64_recheck(480_000.0, 240_000.0));
        assert!(!stage2_gpu_needs_f64_recheck(1_000.0, 250.0));

        // Verify CPU f64 recheck marks an exact background-duplicate column as NaN.
        let n = 256usize;
        let mut codes = vec![0u8; n];
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            codes[i] = match i % 3 {
                0 => 0b00,
                1 => 0b10,
                _ => 0b11,
            };
            y[i] = (i as f64 * 0.13).sin();
        }
        let packed = pack_bed_codes_for_test(&[codes], n);
        let bytes_per_snp = n.div_ceil(4);
        let sample_idx: Vec<usize> = (0..n).collect();
        let qtn_col = decode_packed_rows_to_sample_major_mean_imputed(
            &packed,
            bytes_per_snp,
            &sample_idx,
            &[false],
            &[0.5_f32],
        )
        .unwrap();
        let mut x_bg = vec![0.0_f64; n * 2];
        for i in 0..n {
            x_bg[i * 2] = 1.0;
            x_bg[i * 2 + 1] = qtn_col[i];
        }
        let full_bg =
            build_stage2_background_model(&y, &x_bg, &[], &[], n, 2, vec![0, 1]).unwrap();
        let exact = compute_stage2_single_row_f64(
            &packed[..bytes_per_snp],
            false,
            0.5_f32,
            &sample_idx,
            0,
            &full_bg,
            &[],
        );
        assert!(exact.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn test_algwas_stage1_bic_ols_rss_blocked_matches_dense_and_respects_budget() {
        let n = 128usize;
        let p = 8usize;
        let mut rows = Vec::with_capacity(p);
        for j in 0..p {
            let mut r = vec![0u8; n];
            for i in 0..n {
                let v = (i.wrapping_mul(j + 3) + j * 11) % 7;
                r[i] = match v {
                    0 | 1 => 0b00,
                    2 | 3 | 4 => 0b10,
                    _ => 0b11,
                };
            }
            rows.push(r);
        }
        let packed = pack_bed_codes_for_test(&rows, n);
        let sample_idx: Vec<usize> = (0..n).collect();
        let design = AlgwasPackedDesign::from_parts(
            Cow::Borrowed(&packed),
            n,
            vec![false; p],
            vec![0.5_f32; p],
            sample_idx,
            None,
            1,
        )
        .unwrap();
        let proj = CovariateProjection::new(&[], n, 0).unwrap();
        let mut y_resid_f64 = vec![0.0_f64; n];
        for i in 0..n {
            y_resid_f64[i] = (i as f64 * 0.21).cos() + 0.3 * (i as f64 * 0.07).sin();
        }
        let mean_y = y_resid_f64.iter().sum::<f64>() / (n as f64);
        for v in &mut y_resid_f64 {
            *v -= mean_y;
        }
        let rss_unit = y_resid_f64.iter().map(|v| v * v).sum::<f64>();

        let beta_std = vec![1.0_f32, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]; // 6 nonzeros
        let nz_rows: Vec<usize> = beta_std
            .iter()
            .enumerate()
            .filter_map(|(j, &v)| (v != 0.0_f32).then_some(j))
            .collect();
        let mut dense_active = vec![0.0_f32; nz_rows.len() * n];
        decode_rows_resid_standardized_into_f32(&design, &proj, &nz_rows, &mut dense_active)
            .unwrap();
        let active_beta = vec![1.0_f32; nz_rows.len()];

        // Full single-block reference vs multi-block (block_cols = 2) in both dense and streaming modes.
        let (rss_single, rank_single) = compute_stage1_bic_ols_rss_blocked(
            &design,
            &proj,
            Some(&dense_active),
            &active_beta,
            &beta_std,
            &y_resid_f64,
            rss_unit,
            64 * 1024 * 1024,
        )
        .unwrap()
        .unwrap();
        let tiny_block_budget = 2 * n * std::mem::size_of::<f64>();
        let (rss_blocked_dense, rank_dense) = compute_stage1_bic_ols_rss_blocked(
            &design,
            &proj,
            Some(&dense_active),
            &active_beta,
            &beta_std,
            &y_resid_f64,
            rss_unit,
            tiny_block_budget,
        )
        .unwrap()
        .unwrap();
        let (rss_blocked_stream, rank_stream) = compute_stage1_bic_ols_rss_blocked(
            &design,
            &proj,
            None,
            &[],
            &beta_std,
            &y_resid_f64,
            rss_unit,
            tiny_block_budget,
        )
        .unwrap()
        .unwrap();
        // Col 0 and col 7 are identical under mod-7 generator, so 6 nonzeros have true rank 5.
        assert_eq!(rank_single, 5);
        assert_eq!(rank_dense, rank_single);
        assert_eq!(rank_stream, rank_single);
        assert!(rss_single < rss_unit);
        assert!(
            (rss_blocked_dense - rss_single).abs() < 1e-10,
            "blocked dense RSS mismatch: {rss_blocked_dense} vs {rss_single}"
        );
        assert!(
            (rss_blocked_stream - rss_single).abs() < 1e-10,
            "blocked stream RSS mismatch: {rss_blocked_stream} vs {rss_single}"
        );

        // Full-rank control: drop duplicate col 7 -> 5 linearly independent columns, rank == 5.
        let beta_full_rank = vec![1.0_f32, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let (rss_full_rank, rank_full_rank) = compute_stage1_bic_ols_rss_blocked(
            &design,
            &proj,
            None,
            &[],
            &beta_full_rank,
            &y_resid_f64,
            rss_unit,
            tiny_block_budget,
        )
        .unwrap()
        .unwrap();
        assert_eq!(rank_full_rank, 5);
        assert!((rss_full_rank - rss_single).abs() < 1e-10);
    }

    #[test]
    fn test_algwas_stage1_ld_prune_blocked_matches_full_cache() {
        let n = 128usize;
        // 5 SNPs on chr1 (pairs with high LD) + 1 SNP on chr2.
        let mut r0 = vec![0u8; n];
        let mut r1 = vec![0u8; n];
        let mut r2 = vec![0u8; n];
        let mut r3 = vec![0u8; n];
        let mut r4 = vec![0u8; n];
        let mut r5 = vec![0u8; n];
        for i in 0..n {
            r0[i] = match i % 4 {
                0 => 0b00,
                1 | 2 => 0b10,
                _ => 0b11,
            };
            // r1 is identical to r0 (r2 = 1.0 -> pruned)
            r1[i] = r0[i];
            r2[i] = match (i * 3 + 1) % 4 {
                0 => 0b00,
                1 | 2 => 0b10,
                _ => 0b11,
            };
            r3[i] = match (i / 4) % 4 {
                0 => 0b00,
                1 | 2 => 0b10,
                _ => 0b11,
            };
            // r4 is identical to r3 (pruned even when r3 is evicted from 1-row cache)
            r4[i] = r3[i];
            // r5 on chr2 is identical to r0 (different chrom -> kept)
            r5[i] = r0[i];
        }
        let packed = pack_bed_codes_for_test(&[r0, r1, r2, r3, r4, r5], n);
        let design = AlgwasPackedDesign::from_parts(
            Cow::Borrowed(&packed),
            n,
            vec![false; 6],
            vec![0.5_f32; 6],
            (0..n).collect(),
            None,
            1,
        )
        .unwrap();
        let chrom = vec![
            "1".to_string(),
            "1".to_string(),
            "1".to_string(),
            "1".to_string(),
            "1".to_string(),
            "2".to_string(),
        ];
        let pos = vec![100, 200, 300, 400, 500, 100];
        let beta = vec![5.0_f32, 4.0, 3.0, 2.0, 1.0, 0.5];
        let selected = vec![0usize, 1, 2, 3, 4, 5];

        let full = algwas_stage1_ld_prune_selected_with_budget(
            &design,
            &chrom,
            &pos,
            &beta,
            &selected,
            64 * 1024 * 1024,
        )
        .unwrap();
        // Force 1-row cache so overflow streaming path is exercised.
        let tiny = algwas_stage1_ld_prune_selected_with_budget(
            &design,
            &chrom,
            &pos,
            &beta,
            &selected,
            n * std::mem::size_of::<f64>(),
        )
        .unwrap();
        assert_eq!(full, vec![0, 2, 3, 5]);
        assert_eq!(tiny, full);
    }

    #[test]
    fn test_algwas_stage1_best_index_rejects_failed_ols_refit() {
        let path = vec![
            AlgwasStage1PathPoint {
                lambda: 0.0,
                bic: 100.0,
                ebic: 100.0,
                rss: 100.0,
                rss_ols: 100.0,
                ols_refit_ok: true,
                nnz: 0,
                df: 0.0,
                converged: true,
            },
            AlgwasStage1PathPoint {
                lambda: 1.0,
                bic: 50.0,
                ebic: 60.0,
                rss: 40.0,
                rss_ols: f64::NAN,
                ols_refit_ok: false,
                nnz: 101,
                df: 101.0,
                converged: true,
            },
            AlgwasStage1PathPoint {
                lambda: 2.0,
                bic: 80.0,
                ebic: 85.0,
                rss: 75.0,
                rss_ols: 70.0,
                ols_refit_ok: true,
                nnz: 3,
                df: 3.0,
                converged: true,
            },
        ];
        assert_eq!(best_stage1_path_index(&path, AlgwasStage1SelectCriterion::Bic), 2);
        assert_eq!(best_stage1_path_index(&path, AlgwasStage1SelectCriterion::Ebic), 2);
    }
}
