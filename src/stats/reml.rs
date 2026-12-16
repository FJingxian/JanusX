// Shared REML / ML helpers for spectral LMM-family code:
// reml_loglike(log10_lambda) evaluates the null or per-SNP REML objective on the rotated scale.
// ml_loglike(log10_lambda) evaluates the matching ML objective.
// final_beta_se_with_workspace(log10_lambda) returns the Wald beta / se pair for a single SNP.
//
// This module owns null-fit utilities and common likelihood code used by exact LMM/LMM2
// and fixed-lambda FvLMM/FaST-LMM routes.

use nalgebra::{DMatrix, DVector};
use numpy::PyArray1;
use numpy::PyReadonlyArray3;
use numpy::PyUntypedArrayMethods;
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::Bound;
use pyo3::BoundObject;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::borrow::Cow;
use std::f64::consts::PI;
use std::sync::Arc;

use crate::aireml::ai_reml_null_from_spectral;
use crate::brent::{brent_minimize, brent_minimize_with_init};
use crate::linalg::{
    cholesky_gram_inplace, cholesky_logdet, cholesky_solve_into, validate_fixed_effect_design,
};
use crate::stats_common::get_cached_pool;

const REML_FINAL_BEST_CACHE_MAX_DIM: usize = 64;
const REML_PROJECTION_MAX_ABS_CORRELATION: f64 = 0.9;
const REML_PROJECTION_MIN_RESIDUAL_FRACTION: f64 = 1e-4;
const REML_PROJECTION_MIN_NORMALIZED_CHOLESKY_DIAGONAL: f64 = 5e-2;

#[inline]
pub(crate) fn gwas_max_output_rows_env() -> Option<usize> {
    for key in ["JX_FVLMM_MAX_OUTPUT_ROWS", "JX_GWAS_MAX_OUTPUT_ROWS"] {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(value) = trimmed.parse::<usize>() {
                return Some(value);
            }
        }
    }
    None
}

pub(crate) fn cholesky_solve(a: &[f64], dim: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0_f64; dim];
    for i in 0..dim {
        let mut sum = b[i];
        for k in 0..i {
            sum -= a[i * dim + k] * y[k];
        }
        y[i] = sum / a[i * dim + i];
    }

    let mut x = vec![0.0_f64; dim];
    for ii in 0..dim {
        let i = dim - 1 - ii;
        let mut sum = y[i];
        for k in (i + 1)..dim {
            sum -= a[k * dim + i] * x[k];
        }
        x[i] = sum / a[i * dim + i];
    }
    x
}

#[inline]
pub(crate) fn run_rotated_assoc_block_f32<S, Init, F>(
    g_block: &[f32],
    rows: usize,
    n: usize,
    out: &mut [f64],
    out_cols: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
    init_state: Init,
    worker: F,
) where
    S: Send,
    Init: Fn() -> S + Sync,
    F: Fn(usize, &[f32], &mut S, &mut [f64]) + Sync,
{
    debug_assert!(g_block.len() >= rows.saturating_mul(n));
    debug_assert!(out.len() >= rows.saturating_mul(out_cols));
    if rows == 0 || n == 0 || out_cols == 0 {
        return;
    }
    let mut run = || {
        out[..rows * out_cols]
            .par_chunks_mut(out_cols)
            .enumerate()
            .for_each_init(
                || init_state(),
                |state, (idx, out_row)| {
                    let row = &g_block[idx * n..(idx + 1) * n];
                    worker(idx, row, state, out_row);
                },
            );
    };
    if let Some(tp) = pool {
        tp.install(run);
    } else {
        run();
    }
}

#[pyfunction]
#[pyo3(signature = (u_t, x, y, threads=0))]
pub fn lmm_rotate_x_y_with_ut_f64<'py>(
    py: Python<'py>,
    u_t: PyReadonlyArray2<'py, f32>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    threads: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let y_slice = y.as_slice()?;
    let n = y_slice.len();
    if n == 0 {
        return Err(PyRuntimeError::new_err("y must not be empty"));
    }

    let x_arr = x.as_array();
    if x_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err("x must be 2D (n, q)"));
    }
    let (xn, q) = (x_arr.shape()[0], x_arr.shape()[1]);
    if xn != n {
        return Err(PyRuntimeError::new_err(format!(
            "x rows must equal len(y): rows={xn}, len(y)={n}"
        )));
    }

    let ut_arr = u_t.as_array();
    if ut_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err("u_t must be 2D (n, n)"));
    }
    if ut_arr.shape()[0] != n || ut_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err(
            "u_t must be shape (n, n) and row-major U^T",
        ));
    }

    let ut_flat: Cow<[f32]> = match crate::stats_common::array_standard_slice(&u_t) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&ut_arr)),
    };
    let x_flat: Cow<[f64]> = match crate::stats_common::array_standard_slice(&x) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&x_arr)),
    };

    let pool = get_cached_pool(threads)?;
    let dim = q + 1;
    let mut utxy = vec![0.0_f64; n * dim];
    {
        let mut run = || {
            utxy.par_chunks_mut(dim).enumerate().for_each(|(i, row)| {
                let ut_row = &ut_flat[i * n..(i + 1) * n];
                for c in 0..q {
                    let mut acc = 0.0_f64;
                    for j in 0..n {
                        acc += (ut_row[j] as f64) * x_flat[j * q + c];
                    }
                    row[c] = acc;
                }
                let mut accy = 0.0_f64;
                for j in 0..n {
                    accy += (ut_row[j] as f64) * y_slice[j];
                }
                row[q] = accy;
            });
        };
        if let Some(p) = &pool {
            p.install(run);
        } else {
            run();
        }
    }

    let mut utx = vec![0.0_f64; n * q];
    let mut uty = vec![0.0_f64; n];
    for i in 0..n {
        let src = &utxy[i * dim..(i + 1) * dim];
        if q > 0 {
            utx[i * q..(i + 1) * q].copy_from_slice(&src[..q]);
        }
        uty[i] = src[q];
    }

    let utx_arr = numpy::ndarray::Array2::from_shape_vec((n, q), utx)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let uty_arr = numpy::ndarray::Array2::from_shape_vec((n, 1), uty)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok((
        PyArray2::from_owned_array(py, utx_arr).into_bound(),
        PyArray2::from_owned_array(py, uty_arr).into_bound(),
    ))
}

#[pyfunction]
#[pyo3(signature = (u_t, y, threads=0))]
pub fn lmm_rotate_y_with_ut_f64<'py>(
    py: Python<'py>,
    u_t: PyReadonlyArray2<'py, f32>,
    y: PyReadonlyArray1<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let y_slice = y.as_slice()?;
    let n = y_slice.len();
    if n == 0 {
        return Err(PyRuntimeError::new_err("y must not be empty"));
    }

    let ut_arr = u_t.as_array();
    if ut_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err("u_t must be 2D (n, n)"));
    }
    if ut_arr.shape()[0] != n || ut_arr.shape()[1] != n {
        return Err(PyRuntimeError::new_err(
            "u_t must be shape (n, n) and row-major U^T",
        ));
    }

    let ut_flat: Cow<[f32]> = match crate::stats_common::array_standard_slice(&u_t) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&ut_arr)),
    };
    let pool = get_cached_pool(threads)?;
    let y_rot = py.detach(|| {
        let mut out = vec![0.0_f64; n];
        let mut run = || {
            out.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let ut_row = &ut_flat[i * n..(i + 1) * n];
                let mut acc = 0.0_f64;
                for j in 0..n {
                    acc += (ut_row[j] as f64) * y_slice[j];
                }
                *dst = acc;
            });
        };
        if let Some(p) = &pool {
            p.install(run);
        } else {
            run();
        }
        out
    });

    Ok(PyArray1::from_owned_array(py, numpy::ndarray::Array1::from_vec(y_rot)).into_bound())
}

// LMM REML chunk (lmm_reml_chunk_f32)
// =============================================================================

/// Allocation-free REML objective for either a null model (`snp = None`) or a
/// single rotated SNP (`snp = Some(...)`), reusing `workspace` buffers.
pub(crate) fn reml_loglike_opt_snp_with_workspace(
    log10_lbd: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: Option<&[f64]>,
    n: usize,
    p_cov: usize,
    workspace: &mut RemlWorkspace,
) -> f64 {
    if let Some(snp_slice) = snp {
        return reml_loglike_with_workspace(log10_lbd, s, xcov, y, snp_slice, n, p_cov, workspace);
    }

    workspace.last_log10_lbd = None;
    workspace.residual_ss = f64::NAN;

    let lbd = 10.0_f64.powf(log10_lbd);
    if !lbd.is_finite()
        || lbd <= 0.0
        || s.len() != n
        || y.len() != n
        || xcov.len() != n.saturating_mul(p_cov)
        || n <= p_cov
    {
        return -1e8;
    }

    let Some(log_det_v) = fast_logdet_variance(s, lbd).or_else(|| scalar_logdet_variance(s, lbd))
    else {
        return -1e8;
    };

    let dim = p_cov;
    workspace.ensure_dim(dim);
    let gram = &mut workspace.gram[..dim * dim];
    gram.fill(0.0);
    let rhs = &mut workspace.rhs[..dim];
    rhs.fill(0.0);
    let beta = &mut workspace.beta[..dim];
    beta.fill(0.0);

    for i in 0..n {
        let vv = s[i] + lbd;
        if !vv.is_finite() || vv <= 0.0 {
            return -1e8;
        }
        let vi = 1.0 / vv;
        let yi = y[i];
        let row = i * p_cov;
        for r in 0..dim {
            let xir = xcov[row + r];
            rhs[r] += vi * xir * yi;
            for c in 0..=r {
                gram[r * dim + c] += vi * xir * xcov[row + c];
            }
        }
    }

    for r in 0..dim {
        for c in 0..r {
            gram[c * dim + r] = gram[r * dim + c];
        }
    }

    if dim > 0 {
        if cholesky_gram_inplace(gram, dim).is_none() {
            return -1e8;
        }
        cholesky_solve_into(gram, dim, rhs, beta);
    }

    let mut rtv_invr = 0.0_f64;
    for i in 0..n {
        let row = i * p_cov;
        let mut xb = 0.0_f64;
        for r in 0..dim {
            xb += xcov[row + r] * beta[r];
        }
        let ri = y[i] - xb;
        rtv_invr += ri * ri / (s[i] + lbd);
    }
    if !rtv_invr.is_finite() || rtv_invr <= 0.0 || !log_det_v.is_finite() {
        return -1e8;
    }

    let log_det_xtv = if dim > 0 {
        cholesky_logdet(gram, dim)
    } else {
        0.0
    };
    let n_f = n as f64;
    let p_f = dim as f64;
    let total_log = (n_f - p_f) * rtv_invr.ln() + log_det_v + log_det_xtv;
    let c = (n_f - p_f) * ((n_f - p_f).ln() - 1.0 - (2.0 * PI).ln()) / 2.0;
    let reml = c - 0.5 * total_log;

    if !reml.is_finite() {
        -1e8
    } else {
        workspace.last_log10_lbd = Some(log10_lbd);
        workspace.residual_ss = rtv_invr;
        reml
    }
}

#[cfg(test)]
pub(crate) fn reml_loglike(
    log10_lbd: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: Option<&[f64]>,
    n: usize,
    p_cov: usize,
) -> f64 {
    let dim = p_cov + usize::from(snp.is_some());
    let mut workspace = RemlWorkspace::new(dim);
    reml_loglike_opt_snp_with_workspace(log10_lbd, s, xcov, y, snp, n, p_cov, &mut workspace)
}

/// Per-thread scratch space for per-SNP REML objective evaluations.
///
/// `reml_loglike` remains the allocation-owning reference path. Streaming LMM
/// scans keep one workspace per Rayon worker and reuse it for every lambda
/// evaluation of each SNP.
pub(crate) struct RemlWorkspace {
    gram: Vec<f64>,
    gram_diagonal_scale: Vec<f64>,
    rhs: Vec<f64>,
    beta: Vec<f64>,
    weighted_y_ss: f64,
    last_log10_lbd: Option<f64>,
    residual_ss: f64,
    best_gram: Vec<f64>,
    best_log10_lbd: Option<f64>,
    best_residual_ss: f64,
    best_beta: f64,
    // Lazily sized scratch buffers for exact analytical Newton-Raphson REML
    gram2: Vec<f64>,
    gram3: Vec<f64>,
    rhs2: Vec<f64>,
    rhs3: Vec<f64>,
    gram_inv: Vec<f64>,
    m2: Vec<f64>,
    vec_tmp: Vec<f64>,
    vec_tmp2: Vec<f64>,
}

impl RemlWorkspace {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            gram: vec![0.0; dim.saturating_mul(dim)],
            gram_diagonal_scale: vec![0.0; dim],
            rhs: vec![0.0; dim],
            beta: vec![0.0; dim],
            weighted_y_ss: 0.0,
            last_log10_lbd: None,
            residual_ss: f64::NAN,
            best_gram: if dim <= REML_FINAL_BEST_CACHE_MAX_DIM {
                vec![0.0; dim.saturating_mul(dim)]
            } else {
                Vec::new()
            },
            best_log10_lbd: None,
            best_residual_ss: f64::NAN,
            best_beta: f64::NAN,
            gram2: Vec::new(),
            gram3: Vec::new(),
            rhs2: Vec::new(),
            rhs3: Vec::new(),
            gram_inv: Vec::new(),
            m2: Vec::new(),
            vec_tmp: Vec::new(),
            vec_tmp2: Vec::new(),
        }
    }

    fn ensure_dim(&mut self, dim: usize) {
        let gram_len = dim.saturating_mul(dim);
        if self.gram.len() != gram_len {
            self.gram.resize(gram_len, 0.0);
        }
        if self.gram_diagonal_scale.len() != dim {
            self.gram_diagonal_scale.resize(dim, 0.0);
        }
        if self.rhs.len() != dim {
            self.rhs.resize(dim, 0.0);
        }
        if self.beta.len() != dim {
            self.beta.resize(dim, 0.0);
        }
        if dim <= REML_FINAL_BEST_CACHE_MAX_DIM {
            if self.best_gram.len() != gram_len {
                self.best_gram.resize(gram_len, 0.0);
            }
        } else {
            self.best_gram.clear();
            self.clear_best_fit();
        }
    }

    fn ensure_newton_dim(&mut self, dim: usize) {
        self.ensure_dim(dim);
        let gram_len = dim.saturating_mul(dim);
        if self.gram2.len() != gram_len {
            self.gram2.resize(gram_len, 0.0);
        }
        if self.gram3.len() != gram_len {
            self.gram3.resize(gram_len, 0.0);
        }
        if self.rhs2.len() != dim {
            self.rhs2.resize(dim, 0.0);
        }
        if self.rhs3.len() != dim {
            self.rhs3.resize(dim, 0.0);
        }
        if self.gram_inv.len() != gram_len {
            self.gram_inv.resize(gram_len, 0.0);
        }
        if self.m2.len() != gram_len {
            self.m2.resize(gram_len, 0.0);
        }
        if self.vec_tmp.len() != dim {
            self.vec_tmp.resize(dim, 0.0);
        }
        if self.vec_tmp2.len() != dim {
            self.vec_tmp2.resize(dim, 0.0);
        }
    }

    fn clear_best_fit(&mut self) {
        self.best_log10_lbd = None;
        self.best_residual_ss = f64::NAN;
        self.best_beta = f64::NAN;
    }
}

/// Allocation-free REML objective for a single rotated SNP vector.
pub(crate) fn reml_loglike_with_workspace(
    log10_lbd: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    p_cov: usize,
    workspace: &mut RemlWorkspace,
) -> f64 {
    reml_loglike_with_workspace_mode::<true>(log10_lbd, s, xcov, y, snp, n, p_cov, workspace)
}

#[inline]
fn reml_loglike_with_workspace_mode<const USE_PROJECTED_RSS: bool>(
    log10_lbd: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    p_cov: usize,
    workspace: &mut RemlWorkspace,
) -> f64 {
    workspace.last_log10_lbd = None;
    workspace.residual_ss = f64::NAN;

    let lambda = 10.0_f64.powf(log10_lbd);
    let Some(dim) = p_cov.checked_add(1) else {
        return -1e8;
    };
    if !lambda.is_finite()
        || lambda <= 0.0
        || s.len() != n
        || y.len() != n
        || xcov.len() != n.saturating_mul(p_cov)
        || snp.len() != n
        || n <= dim
    {
        return -1e8;
    }

    let Some(log_det_v) =
        fast_logdet_variance(s, lambda).or_else(|| scalar_logdet_variance(s, lambda))
    else {
        return -1e8;
    };

    workspace.ensure_dim(dim);
    workspace.gram.fill(0.0);
    workspace.rhs.fill(0.0);
    workspace.beta.fill(0.0);
    workspace.weighted_y_ss = 0.0;
    let mut projection_well_conditioned = p_cov == 0;

    match p_cov {
        0 => {
            let mut gram00 = 0.0;
            let mut rhs0 = 0.0;
            for i in 0..n {
                let variance = s[i] + lambda;
                if !variance.is_finite() || variance <= 0.0 {
                    return -1e8;
                }
                let weight = 1.0 / variance;
                let genotype = snp[i];
                rhs0 += weight * genotype * y[i];
                gram00 += weight * genotype * genotype;
                workspace.weighted_y_ss += weight * y[i] * y[i];
            }
            workspace.gram[0] = gram00;
            workspace.rhs[0] = rhs0;
        }
        1 => {
            let mut gram00 = 0.0;
            let mut gram10 = 0.0;
            let mut gram11 = 0.0;
            let mut rhs0 = 0.0;
            let mut rhs1 = 0.0;
            for i in 0..n {
                let variance = s[i] + lambda;
                if !variance.is_finite() || variance <= 0.0 {
                    return -1e8;
                }
                let weight = 1.0 / variance;
                let covariate = xcov[i];
                let genotype = snp[i];
                let yi = y[i];
                rhs0 += weight * covariate * yi;
                gram00 += weight * covariate * covariate;
                rhs1 += weight * genotype * yi;
                gram10 += weight * genotype * covariate;
                gram11 += weight * genotype * genotype;
                workspace.weighted_y_ss += weight * yi * yi;
            }
            let diagonal_scale = gram00.sqrt() * gram11.sqrt();
            let weighted_correlation = if diagonal_scale.is_finite() && diagonal_scale > 0.0 {
                (gram10 / diagonal_scale).abs()
            } else {
                f64::INFINITY
            };
            projection_well_conditioned =
                weighted_correlation < REML_PROJECTION_MAX_ABS_CORRELATION;
            workspace.gram[0] = gram00;
            workspace.gram[2] = gram10;
            workspace.gram[3] = gram11;
            workspace.rhs[0] = rhs0;
            workspace.rhs[1] = rhs1;
        }
        2 => {
            if !accumulate_reml_weighted_stats_fixed::<2, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        3 => {
            if !accumulate_reml_weighted_stats_fixed::<3, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        4 => {
            if !accumulate_reml_weighted_stats_fixed::<4, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        5 => {
            if !accumulate_reml_weighted_stats_fixed::<5, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        6 => {
            if !accumulate_reml_weighted_stats_fixed::<6, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        7 => {
            if !accumulate_reml_weighted_stats_fixed::<7, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        8 => {
            if !accumulate_reml_weighted_stats_fixed::<8, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        9 => {
            if !accumulate_reml_weighted_stats_fixed::<9, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        10 => {
            if !accumulate_reml_weighted_stats_fixed::<10, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        11 => {
            if !accumulate_reml_weighted_stats_fixed::<11, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        12 => {
            if !accumulate_reml_weighted_stats_fixed::<12, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        13 => {
            if !accumulate_reml_weighted_stats_fixed::<13, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        14 => {
            if !accumulate_reml_weighted_stats_fixed::<14, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        15 => {
            if !accumulate_reml_weighted_stats_fixed::<15, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        16 => {
            if !accumulate_reml_weighted_stats_fixed::<16, USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, lambda, workspace,
            ) {
                return -1e8;
            }
        }
        _ => {
            if !accumulate_reml_weighted_stats_general::<USE_PROJECTED_RSS>(
                s, xcov, y, snp, n, p_cov, lambda, workspace,
            ) {
                return -1e8;
            }
        }
    }

    for r in 0..dim {
        for c in 0..r {
            workspace.gram[c * dim + r] = workspace.gram[r * dim + c];
        }
    }
    if USE_PROJECTED_RSS && p_cov >= 2 {
        for i in 0..dim {
            let diagonal = workspace.gram[i * dim + i];
            if !diagonal.is_finite() || diagonal <= 0.0 {
                return -1e8;
            }
            workspace.gram_diagonal_scale[i] = diagonal.sqrt();
        }
    }
    if cholesky_gram_inplace(&mut workspace.gram, dim).is_none() {
        return -1e8;
    }
    if USE_PROJECTED_RSS && p_cov >= 2 {
        projection_well_conditioned = normalized_cholesky_is_well_conditioned(
            &workspace.gram,
            &workspace.gram_diagonal_scale,
            dim,
        );
    }
    cholesky_solve_into(&workspace.gram, dim, &workspace.rhs, &mut workspace.beta);

    // The normal-equation identity avoids another sample pass when the
    // weighted design is well-conditioned. Fall back near cancellation or
    // when its normalized Cholesky pivots indicate an unstable projection.
    let mut residual_ss = if USE_PROJECTED_RSS && projection_well_conditioned {
        checked_projected_residual_ss(workspace.weighted_y_ss, &workspace.beta, &workspace.rhs)
            .unwrap_or(f64::NAN)
    } else {
        f64::NAN
    };
    if !residual_ss.is_finite() {
        residual_ss = 0.0;
        for i in 0..n {
            let mut fitted = 0.0;
            for r in 0..dim {
                let xr = if r < p_cov {
                    xcov[i * p_cov + r]
                } else {
                    snp[i]
                };
                fitted += xr * workspace.beta[r];
            }
            let residual = y[i] - fitted;
            residual_ss += residual * residual / (s[i] + lambda);
        }
    }
    if !residual_ss.is_finite() || residual_ss <= 0.0 || !log_det_v.is_finite() {
        return -1e8;
    }

    let dof = n as f64 - dim as f64;
    let total_log = dof * residual_ss.ln() + log_det_v + cholesky_logdet(&workspace.gram, dim);
    let constant = dof * (dof.ln() - 1.0 - (2.0 * PI).ln()) / 2.0;
    let reml = constant - 0.5 * total_log;
    if reml.is_finite() {
        workspace.last_log10_lbd = Some(log10_lbd);
        workspace.residual_ss = residual_ss;
        reml
    } else {
        -1e8
    }
}

/// Run Brent with one reusable scorer workspace and retain its best Cholesky
/// state when the workspace dimension is small enough for the bounded cache.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reml_brent_minimize_with_workspace(
    low: f64,
    high: f64,
    tol: f64,
    max_iter: usize,
    init_log10_lbd: Option<f64>,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    p_cov: usize,
    workspace: &mut RemlWorkspace,
) -> (f64, f64, Option<f64>) {
    let mut last_log10_lbd = None;
    let mut best_observed_cost = f64::INFINITY;
    workspace.clear_best_fit();
    let (best_log10_lbd, optimizer_cost) = brent_minimize_with_init(
        |log10_lbd| {
            last_log10_lbd = Some(log10_lbd);
            let cost =
                -reml_loglike_with_workspace(log10_lbd, s, xcov, y, snp, n, p_cov, workspace);
            if cost <= best_observed_cost {
                best_observed_cost = cost;
                workspace.clear_best_fit();
                if workspace.best_gram.len() == workspace.gram.len()
                    && workspace.last_log10_lbd == Some(log10_lbd)
                    && workspace.residual_ss.is_finite()
                    && workspace.residual_ss > 0.0
                {
                    workspace.best_gram.copy_from_slice(&workspace.gram);
                    workspace.best_log10_lbd = Some(log10_lbd);
                    workspace.best_residual_ss = workspace.residual_ss;
                    workspace.best_beta = workspace.beta[p_cov];
                }
            }
            cost
        },
        low,
        high,
        tol,
        max_iter,
        init_log10_lbd,
    );
    (best_log10_lbd, optimizer_cost, last_log10_lbd)
}

/// Returns whether per-SNP exact REML should use the null-lambda cached
/// analytical Newton-Raphson fast path (default: true; set
/// `JX_LMM_REML_SOLVER=brent` to force pure Brent for A/B verification).
pub(crate) fn reml_solver_uses_newton() -> bool {
    static USE_NEWTON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USE_NEWTON.get_or_init(|| {
        !matches!(
            std::env::var("JX_LMM_REML_SOLVER")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("brent" | "0" | "false" | "off")
        )
    })
}

/// Returns whether BLAS-3 batched null-lambda sufficient statistics should be
/// used in LMM block scans (default: true; set `JX_LMM_REML_BLAS3=0` to
/// disable for A/B benchmarking).
pub(crate) fn reml_blas3_enabled() -> bool {
    static USE_BLAS3: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USE_BLAS3.get_or_init(|| {
        !matches!(
            std::env::var("JX_LMM_REML_BLAS3")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Trait-level precomputed terms at the null REML variance ratio `lambda_0`.
///
/// For ~90%+ of markers in a GWAS scan, the per-SNP exact REML optimum lies
/// within a tiny neighborhood of `lambda_0`. Caching `w1 = 1/(s+lambda_0)`,
/// `w2 = w1^2`, `w3 = w1^3`, `log|V_0|`, the covariate-only Gram/RHS blocks,
/// and the `[W_0 X, W_0 y, W_0^2 X, W_0^2 y, W_0^3 X, W_0^3 y]^T` matrix
/// enables single-pass BLAS-3 (`dgemm`) batched evaluation of all linear
/// sufficient statistics with zero divisions, zero `ln()`, and zero covariate
/// block recomputation.
pub(crate) struct RemlNullLambdaCache {
    log10_lbd: f64,
    lambda: f64,
    n: usize,
    p_cov: usize,
    log_det_v: f64,
    tr_w1: f64,
    tr_w2: f64,
    w1: Vec<f64>,
    w2: Vec<f64>,
    w3: Vec<f64>,
    /// Row-major `(3 * (p_cov + 1)) x n` matrix storing:
    /// `[W1*X_0..W1*X_{p-1}, W1*y, W2*X_0..W2*X_{p-1}, W2*y, W3*X_0..W3*X_{p-1}, W3*y]`
    /// so a single `dgemm(G_tile, weighted_xy_t^T)` yields all linear stats.
    weighted_xy_t: Vec<f64>,
    x_w1_x: Vec<f64>,
    x_w2_x: Vec<f64>,
    x_w3_x: Vec<f64>,
    x_w1_y: Vec<f64>,
    x_w2_y: Vec<f64>,
    x_w3_y: Vec<f64>,
    y_w1_y: f64,
    y_w2_y: f64,
    y_w3_y: f64,
}

impl RemlNullLambdaCache {
    pub(crate) fn new(
        log10_lbd: f64,
        s: &[f64],
        xcov: &[f64],
        y: &[f64],
        n: usize,
        p_cov: usize,
    ) -> Option<Self> {
        let dim = p_cov.checked_add(1)?;
        if dim > REML_FINAL_BEST_CACHE_MAX_DIM
            || !log10_lbd.is_finite()
            || s.len() != n
            || y.len() != n
            || xcov.len() != n.saturating_mul(p_cov)
            || n <= dim
        {
            return None;
        }
        let lambda = 10.0_f64.powf(log10_lbd);
        if !lambda.is_finite() || lambda <= 0.0 {
            return None;
        }
        let log_det_v =
            fast_logdet_variance(s, lambda).or_else(|| scalar_logdet_variance(s, lambda))?;
        if !log_det_v.is_finite() {
            return None;
        }

        let mut w1 = vec![0.0_f64; n];
        let mut w2 = vec![0.0_f64; n];
        let mut w3 = vec![0.0_f64; n];
        let mut x_w1_x = vec![0.0_f64; p_cov.saturating_mul(p_cov)];
        let mut x_w2_x = vec![0.0_f64; p_cov.saturating_mul(p_cov)];
        let mut x_w3_x = vec![0.0_f64; p_cov.saturating_mul(p_cov)];
        let mut x_w1_y = vec![0.0_f64; p_cov];
        let mut x_w2_y = vec![0.0_f64; p_cov];
        let mut x_w3_y = vec![0.0_f64; p_cov];
        let mut tr_w1 = 0.0_f64;
        let mut tr_w2 = 0.0_f64;
        let mut y_w1_y = 0.0_f64;
        let mut y_w2_y = 0.0_f64;
        let mut y_w3_y = 0.0_f64;

        for i in 0..n {
            let variance = s[i] + lambda;
            if !variance.is_finite() || variance <= 0.0 {
                return None;
            }
            let wi1 = 1.0 / variance;
            let wi2 = wi1 * wi1;
            let wi3 = wi2 * wi1;
            if !wi1.is_finite() || !wi2.is_finite() || !wi3.is_finite() {
                return None;
            }
            w1[i] = wi1;
            w2[i] = wi2;
            w3[i] = wi3;
            tr_w1 += wi1;
            tr_w2 += wi2;

            let yi = y[i];
            let y2 = yi * yi;
            y_w1_y += wi1 * y2;
            y_w2_y += wi2 * y2;
            y_w3_y += wi3 * y2;

            let row = i * p_cov;
            for r in 0..p_cov {
                let xr = xcov[row + r];
                let xry = xr * yi;
                x_w1_y[r] += wi1 * xry;
                x_w2_y[r] += wi2 * xry;
                x_w3_y[r] += wi3 * xry;
                for c in 0..=r {
                    let xrx = xr * xcov[row + c];
                    let idx = r * p_cov + c;
                    x_w1_x[idx] += wi1 * xrx;
                    x_w2_x[idx] += wi2 * xrx;
                    x_w3_x[idx] += wi3 * xrx;
                }
            }
        }

        if !tr_w1.is_finite()
            || !tr_w2.is_finite()
            || !y_w1_y.is_finite()
            || !y_w2_y.is_finite()
            || !y_w3_y.is_finite()
        {
            return None;
        }

        let dim = p_cov + 1;
        let k_cols = 3 * dim;
        let mut weighted_xy_t = vec![0.0_f64; k_cols.saturating_mul(n)];
        for i in 0..n {
            let wi1 = w1[i];
            let wi2 = w2[i];
            let wi3 = w3[i];
            let row = i * p_cov;
            for c in 0..p_cov {
                let xc = xcov[row + c];
                weighted_xy_t[c * n + i] = wi1 * xc;
                weighted_xy_t[(dim + c) * n + i] = wi2 * xc;
                weighted_xy_t[(2 * dim + c) * n + i] = wi3 * xc;
            }
            let yi = y[i];
            weighted_xy_t[p_cov * n + i] = wi1 * yi;
            weighted_xy_t[(dim + p_cov) * n + i] = wi2 * yi;
            weighted_xy_t[(2 * dim + p_cov) * n + i] = wi3 * yi;
        }

        Some(Self {
            log10_lbd,
            lambda,
            n,
            p_cov,
            log_det_v,
            tr_w1,
            tr_w2,
            w1,
            w2,
            w3,
            weighted_xy_t,
            x_w1_x,
            x_w2_x,
            x_w3_x,
            x_w1_y,
            x_w2_y,
            x_w3_y,
            y_w1_y,
            y_w2_y,
            y_w3_y,
        })
    }

    #[inline]
    pub(crate) fn n(&self) -> usize {
        self.n
    }

    #[inline]
    pub(crate) fn p_cov(&self) -> usize {
        self.p_cov
    }

    #[inline]
    pub(crate) fn log10_lbd(&self) -> f64 {
        self.log10_lbd
    }

    #[inline]
    pub(crate) fn w1(&self) -> &[f64] {
        &self.w1
    }

    #[inline]
    pub(crate) fn w2(&self) -> &[f64] {
        &self.w2
    }

    #[inline]
    pub(crate) fn w3(&self) -> &[f64] {
        &self.w3
    }

    #[inline]
    pub(crate) fn weighted_xy_t(&self) -> &[f64] {
        &self.weighted_xy_t
    }

    #[inline]
    pub(crate) fn linear_stat_cols(&self) -> usize {
        3 * (self.p_cov + 1)
    }
}

/// Precomputed per-SNP sufficient statistics at `cache.log10_lbd` produced by
/// a batched tile pass (`gg1..3` from fused `f32->f64` scan + `linear_stats`
/// from BLAS-3 `dgemm(G_tile, cache.weighted_xy_t()^T)`).
#[derive(Clone, Copy)]
pub(crate) struct RemlNullPrecomputedRow<'a> {
    pub(crate) gg1: f64,
    pub(crate) gg2: f64,
    pub(crate) gg3: f64,
    pub(crate) linear_stats: &'a [f64],
}

#[derive(Clone, Copy)]
struct RemlDerivEval {
    reml: f64,
    d1_u: f64,
    d2_u: f64,
    residual_ss: f64,
    beta_snp: f64,
}

#[inline]
fn accumulate_reml_deriv_cached_fixed<const P_COV: usize>(
    cache: &RemlNullLambdaCache,
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    workspace: &mut RemlWorkspace,
) {
    let dim = P_COV + 1;
    let n = cache.n;
    let w1 = &cache.w1;
    let w2 = &cache.w2;
    let w3 = &cache.w3;

    // Copy precomputed covariate-only blocks into lower triangles of gram/gram2/gram3.
    for r in 0..P_COV {
        workspace.rhs[r] = cache.x_w1_y[r];
        workspace.rhs2[r] = cache.x_w2_y[r];
        workspace.rhs3[r] = cache.x_w3_y[r];
        let src_row = r * P_COV;
        let dst_row = r * dim;
        for c in 0..=r {
            workspace.gram[dst_row + c] = cache.x_w1_x[src_row + c];
            workspace.gram2[dst_row + c] = cache.x_w2_x[src_row + c];
            workspace.gram3[dst_row + c] = cache.x_w3_x[src_row + c];
        }
    }

    let mut gg1 = 0.0_f64;
    let mut gg2 = 0.0_f64;
    let mut gg3 = 0.0_f64;
    let mut gy1 = 0.0_f64;
    let mut gy2 = 0.0_f64;
    let mut gy3 = 0.0_f64;
    let mut gx1 = [0.0_f64; P_COV];
    let mut gx2 = [0.0_f64; P_COV];
    let mut gx3 = [0.0_f64; P_COV];

    for i in 0..n {
        let g = snp[i];
        let yi = y[i];
        let gw1 = g * w1[i];
        let gw2 = g * w2[i];
        let gw3 = g * w3[i];
        gg1 += gw1 * g;
        gg2 += gw2 * g;
        gg3 += gw3 * g;
        gy1 += gw1 * yi;
        gy2 += gw2 * yi;
        gy3 += gw3 * yi;
        let row = i * P_COV;
        for c in 0..P_COV {
            let xc = xcov[row + c];
            gx1[c] += gw1 * xc;
            gx2[c] += gw2 * xc;
            gx3[c] += gw3 * xc;
        }
    }

    let snp_row = P_COV * dim;
    for c in 0..P_COV {
        workspace.gram[snp_row + c] = gx1[c];
        workspace.gram2[snp_row + c] = gx2[c];
        workspace.gram3[snp_row + c] = gx3[c];
    }
    workspace.gram[snp_row + P_COV] = gg1;
    workspace.gram2[snp_row + P_COV] = gg2;
    workspace.gram3[snp_row + P_COV] = gg3;
    workspace.rhs[P_COV] = gy1;
    workspace.rhs2[P_COV] = gy2;
    workspace.rhs3[P_COV] = gy3;
}

fn accumulate_reml_deriv_cached_general(
    cache: &RemlNullLambdaCache,
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    workspace: &mut RemlWorkspace,
) {
    let p_cov = cache.p_cov;
    let dim = p_cov + 1;
    let n = cache.n;
    let w1 = &cache.w1;
    let w2 = &cache.w2;
    let w3 = &cache.w3;

    for r in 0..p_cov {
        workspace.rhs[r] = cache.x_w1_y[r];
        workspace.rhs2[r] = cache.x_w2_y[r];
        workspace.rhs3[r] = cache.x_w3_y[r];
        let src_row = r * p_cov;
        let dst_row = r * dim;
        for c in 0..=r {
            workspace.gram[dst_row + c] = cache.x_w1_x[src_row + c];
            workspace.gram2[dst_row + c] = cache.x_w2_x[src_row + c];
            workspace.gram3[dst_row + c] = cache.x_w3_x[src_row + c];
        }
    }

    let snp_row = p_cov * dim;
    for c in 0..dim {
        workspace.gram[snp_row + c] = 0.0;
        workspace.gram2[snp_row + c] = 0.0;
        workspace.gram3[snp_row + c] = 0.0;
    }
    let mut gy1 = 0.0_f64;
    let mut gy2 = 0.0_f64;
    let mut gy3 = 0.0_f64;

    for i in 0..n {
        let g = snp[i];
        let yi = y[i];
        let gw1 = g * w1[i];
        let gw2 = g * w2[i];
        let gw3 = g * w3[i];
        workspace.gram[snp_row + p_cov] += gw1 * g;
        workspace.gram2[snp_row + p_cov] += gw2 * g;
        workspace.gram3[snp_row + p_cov] += gw3 * g;
        gy1 += gw1 * yi;
        gy2 += gw2 * yi;
        gy3 += gw3 * yi;
        let row = i * p_cov;
        for c in 0..p_cov {
            let xc = xcov[row + c];
            workspace.gram[snp_row + c] += gw1 * xc;
            workspace.gram2[snp_row + c] += gw2 * xc;
            workspace.gram3[snp_row + c] += gw3 * xc;
        }
    }
    workspace.rhs[p_cov] = gy1;
    workspace.rhs2[p_cov] = gy2;
    workspace.rhs3[p_cov] = gy3;
}

/// Finish computing exact REML log-likelihood and its first and second
/// derivatives with respect to `u = log10(lambda)` from the lower-triangular
/// `Z'W^k Z`, `Z'W^k y`, and `y'W^k y` sufficient statistics already populated
/// in `workspace`.
#[allow(clippy::too_many_arguments)]
fn eval_reml_deriv_from_workspace_stats(
    log10_lbd: f64,
    lambda: f64,
    n: usize,
    p_cov: usize,
    log_det_v: f64,
    tr_w1: f64,
    tr_w2: f64,
    y1: f64,
    y2: f64,
    y3: f64,
    workspace: &mut RemlWorkspace,
) -> Option<RemlDerivEval> {
    let dim = p_cov + 1;
    for r in 0..dim {
        for c in 0..r {
            workspace.gram[c * dim + r] = workspace.gram[r * dim + c];
            workspace.gram2[c * dim + r] = workspace.gram2[r * dim + c];
            workspace.gram3[c * dim + r] = workspace.gram3[r * dim + c];
        }
    }

    if p_cov == 0 {
        let g00 = workspace.gram[0];
        if !g00.is_finite() || g00 <= 0.0 {
            return None;
        }
    } else if p_cov == 1 {
        let g00 = workspace.gram[0];
        let g10 = workspace.gram[2];
        let g11 = workspace.gram[3];
        let diagonal_scale = g00.sqrt() * g11.sqrt();
        if !diagonal_scale.is_finite()
            || diagonal_scale <= 0.0
            || (g10 / diagonal_scale).abs() >= REML_PROJECTION_MAX_ABS_CORRELATION
        {
            return None;
        }
    } else {
        for i in 0..dim {
            let d = workspace.gram[i * dim + i];
            if !d.is_finite() || d <= 0.0 {
                return None;
            }
            workspace.gram_diagonal_scale[i] = d.sqrt();
        }
    }

    cholesky_gram_inplace(&mut workspace.gram, dim)?;
    if p_cov >= 2
        && !normalized_cholesky_is_well_conditioned(
            &workspace.gram,
            &workspace.gram_diagonal_scale,
            dim,
        )
    {
        return None;
    }

    cholesky_solve_into(&workspace.gram, dim, &workspace.rhs, &mut workspace.beta);
    let q1 = checked_projected_residual_ss(y1, &workspace.beta[..dim], &workspace.rhs[..dim])?;
    if !q1.is_finite() || q1 <= 0.0 {
        return None;
    }

    // g2_beta = G2 * beta (stored in vec_tmp), q = b2 - G2 * beta (stored in vec_tmp2)
    let mut b2_dot_beta = 0.0_f64;
    let mut beta_g2_beta = 0.0_f64;
    let mut b3_dot_beta = 0.0_f64;
    let mut beta_g3_beta = 0.0_f64;
    for r in 0..dim {
        let br = workspace.beta[r];
        b2_dot_beta += workspace.rhs2[r] * br;
        b3_dot_beta += workspace.rhs3[r] * br;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let row = r * dim;
        for c in 0..dim {
            let bc = workspace.beta[c];
            s2 += workspace.gram2[row + c] * bc;
            s3 += workspace.gram3[row + c] * bc;
        }
        beta_g2_beta += br * s2;
        beta_g3_beta += br * s3;
        workspace.vec_tmp2[r] = workspace.rhs2[r] - s2;
    }

    let q2 = y2 - 2.0 * b2_dot_beta + beta_g2_beta;
    if !q2.is_finite() || q2 <= 0.0 {
        return None;
    }

    // Solve G * (G^-1 e_j) = e_j for each column j to build symmetric G^-1.
    for j in 0..dim {
        workspace.vec_tmp.fill(0.0);
        workspace.vec_tmp[j] = 1.0;
        let col_slice = &mut workspace.gram_inv[j * dim..(j + 1) * dim];
        cholesky_solve_into(&workspace.gram, dim, &workspace.vec_tmp, col_slice);
    }

    // q^T G^-1 q using symmetric G^-1 (stored column-major == row-major).
    let mut q_ginv_q = 0.0_f64;
    for r in 0..dim {
        let qr = workspace.vec_tmp2[r];
        let row = r * dim;
        let mut acc = 0.0_f64;
        for c in 0..dim {
            acc += workspace.gram_inv[row + c] * workspace.vec_tmp2[c];
        }
        q_ginv_q += qr * acc;
    }

    let r_w3_r = y3 - 2.0 * b3_dot_beta + beta_g3_beta;
    let q3 = r_w3_r - q_ginv_q;
    if !q3.is_finite() || q3 < 0.0 {
        return None;
    }

    // M2 = G^-1 * G2, tr(G^-1 G2), tr((G^-1 G2)^2), and tr(G^-1 G3)
    let mut tr_ginv_g2 = 0.0_f64;
    let mut tr_ginv_g3 = 0.0_f64;
    for i in 0..dim {
        let i_row = i * dim;
        for j in 0..dim {
            tr_ginv_g3 += workspace.gram_inv[i_row + j] * workspace.gram3[i_row + j];
            let mut sum = 0.0_f64;
            for k in 0..dim {
                sum += workspace.gram_inv[i_row + k] * workspace.gram2[k * dim + j];
            }
            workspace.m2[i_row + j] = sum;
        }
        tr_ginv_g2 += workspace.m2[i_row + i];
    }

    let mut tr_m2_sq = 0.0_f64;
    for i in 0..dim {
        let i_row = i * dim;
        for j in 0..dim {
            tr_m2_sq += workspace.m2[i_row + j] * workspace.m2[j * dim + i];
        }
    }

    let t1 = tr_w1 - tr_ginv_g2;
    let t2 = tr_w2 - 2.0 * tr_ginv_g3 + tr_m2_sq;
    let dof = (n - dim) as f64;
    let total_log = dof * q1.ln() + log_det_v + cholesky_logdet(&workspace.gram, dim);
    let constant = dof * (dof.ln() - 1.0 - (2.0 * PI).ln()) / 2.0;
    let reml = constant - 0.5 * total_log;
    let d1_lbd = 0.5 * (dof * (q2 / q1) - t1);
    let d2_lbd = 0.5 * (t2 + dof * (q2 * q2 - 2.0 * q1 * q3) / (q1 * q1));

    let ln10 = std::f64::consts::LN_10;
    let d1_u = ln10 * lambda * d1_lbd;
    let d2_u = ln10 * ln10 * lambda * (d1_lbd + lambda * d2_lbd);
    if !reml.is_finite() || !d1_u.is_finite() || !d2_u.is_finite() {
        return None;
    }

    workspace.last_log10_lbd = Some(log10_lbd);
    workspace.residual_ss = q1;
    Some(RemlDerivEval {
        reml,
        d1_u,
        d2_u,
        residual_ss: q1,
        beta_snp: workspace.beta[p_cov],
    })
}

fn eval_reml_deriv_at_null_cache(
    cache: &RemlNullLambdaCache,
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    workspace: &mut RemlWorkspace,
) -> Option<RemlDerivEval> {
    let dim = cache.p_cov + 1;
    workspace.last_log10_lbd = None;
    workspace.residual_ss = f64::NAN;
    workspace.ensure_newton_dim(dim);

    match cache.p_cov {
        0 => accumulate_reml_deriv_cached_fixed::<0>(cache, xcov, y, snp, workspace),
        1 => accumulate_reml_deriv_cached_fixed::<1>(cache, xcov, y, snp, workspace),
        2 => accumulate_reml_deriv_cached_fixed::<2>(cache, xcov, y, snp, workspace),
        3 => accumulate_reml_deriv_cached_fixed::<3>(cache, xcov, y, snp, workspace),
        4 => accumulate_reml_deriv_cached_fixed::<4>(cache, xcov, y, snp, workspace),
        5 => accumulate_reml_deriv_cached_fixed::<5>(cache, xcov, y, snp, workspace),
        6 => accumulate_reml_deriv_cached_fixed::<6>(cache, xcov, y, snp, workspace),
        7 => accumulate_reml_deriv_cached_fixed::<7>(cache, xcov, y, snp, workspace),
        8 => accumulate_reml_deriv_cached_fixed::<8>(cache, xcov, y, snp, workspace),
        _ => accumulate_reml_deriv_cached_general(cache, xcov, y, snp, workspace),
    }

    eval_reml_deriv_from_workspace_stats(
        cache.log10_lbd,
        cache.lambda,
        cache.n,
        cache.p_cov,
        cache.log_det_v,
        cache.tr_w1,
        cache.tr_w2,
        cache.y_w1_y,
        cache.y_w2_y,
        cache.y_w3_y,
        workspace,
    )
}

/// Assemble the null-`lambda_0` sufficient statistics directly from a batched
/// BLAS-3 row (zero `O(n)` sample pass) and evaluate exact REML derivatives.
fn eval_reml_deriv_from_precomputed_null_row(
    cache: &RemlNullLambdaCache,
    precomp: RemlNullPrecomputedRow<'_>,
    workspace: &mut RemlWorkspace,
) -> Option<RemlDerivEval> {
    let p_cov = cache.p_cov;
    let dim = p_cov + 1;
    if precomp.linear_stats.len() < 3 * dim {
        return None;
    }
    workspace.last_log10_lbd = None;
    workspace.residual_ss = f64::NAN;
    workspace.ensure_newton_dim(dim);

    for r in 0..p_cov {
        workspace.rhs[r] = cache.x_w1_y[r];
        workspace.rhs2[r] = cache.x_w2_y[r];
        workspace.rhs3[r] = cache.x_w3_y[r];
        let src_row = r * p_cov;
        let dst_row = r * dim;
        for c in 0..=r {
            workspace.gram[dst_row + c] = cache.x_w1_x[src_row + c];
            workspace.gram2[dst_row + c] = cache.x_w2_x[src_row + c];
            workspace.gram3[dst_row + c] = cache.x_w3_x[src_row + c];
        }
    }

    let snp_row = p_cov * dim;
    let s1 = &precomp.linear_stats[0..dim];
    let s2 = &precomp.linear_stats[dim..2 * dim];
    let s3 = &precomp.linear_stats[2 * dim..3 * dim];
    for c in 0..p_cov {
        workspace.gram[snp_row + c] = s1[c];
        workspace.gram2[snp_row + c] = s2[c];
        workspace.gram3[snp_row + c] = s3[c];
    }
    workspace.gram[snp_row + p_cov] = precomp.gg1;
    workspace.gram2[snp_row + p_cov] = precomp.gg2;
    workspace.gram3[snp_row + p_cov] = precomp.gg3;
    workspace.rhs[p_cov] = s1[p_cov];
    workspace.rhs2[p_cov] = s2[p_cov];
    workspace.rhs3[p_cov] = s3[p_cov];

    eval_reml_deriv_from_workspace_stats(
        cache.log10_lbd,
        cache.lambda,
        cache.n,
        cache.p_cov,
        cache.log_det_v,
        cache.tr_w1,
        cache.tr_w2,
        cache.y_w1_y,
        cache.y_w2_y,
        cache.y_w3_y,
        workspace,
    )
}

#[inline]
fn accumulate_reml_deriv_at_lambda_fixed<const P_COV: usize>(
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    lambda: f64,
    workspace: &mut RemlWorkspace,
) -> Option<(f64, f64, f64, f64, f64)> {
    let dim = P_COV + 1;
    let snp_row = P_COV * dim;
    let mut tr_w1 = 0.0_f64;
    let mut tr_w2 = 0.0_f64;
    let mut y1 = 0.0_f64;
    let mut y2 = 0.0_f64;
    let mut y3 = 0.0_f64;
    let mut gg1 = 0.0_f64;
    let mut gg2 = 0.0_f64;
    let mut gg3 = 0.0_f64;
    let mut gy1 = 0.0_f64;
    let mut gy2 = 0.0_f64;
    let mut gy3 = 0.0_f64;
    let mut gx1 = [0.0_f64; P_COV];
    let mut gx2 = [0.0_f64; P_COV];
    let mut gx3 = [0.0_f64; P_COV];

    for i in 0..n {
        let variance = s[i] + lambda;
        if !variance.is_finite() || variance <= 0.0 {
            return None;
        }
        let w1 = 1.0 / variance;
        let w2 = w1 * w1;
        let w3 = w2 * w1;
        if !w1.is_finite() || !w2.is_finite() || !w3.is_finite() {
            return None;
        }
        tr_w1 += w1;
        tr_w2 += w2;

        let yi = y[i];
        let yy = yi * yi;
        y1 += w1 * yy;
        y2 += w2 * yy;
        y3 += w3 * yy;

        let row = i * P_COV;
        for r in 0..P_COV {
            let xr = xcov[row + r];
            let xry = xr * yi;
            workspace.rhs[r] += w1 * xry;
            workspace.rhs2[r] += w2 * xry;
            workspace.rhs3[r] += w3 * xry;
            let dst_row = r * dim;
            for c in 0..=r {
                let xrx = xr * xcov[row + c];
                workspace.gram[dst_row + c] += w1 * xrx;
                workspace.gram2[dst_row + c] += w2 * xrx;
                workspace.gram3[dst_row + c] += w3 * xrx;
            }
        }

        let g = snp[i];
        let gw1 = g * w1;
        let gw2 = g * w2;
        let gw3 = g * w3;
        gg1 += gw1 * g;
        gg2 += gw2 * g;
        gg3 += gw3 * g;
        gy1 += gw1 * yi;
        gy2 += gw2 * yi;
        gy3 += gw3 * yi;
        for c in 0..P_COV {
            let xc = xcov[row + c];
            gx1[c] += gw1 * xc;
            gx2[c] += gw2 * xc;
            gx3[c] += gw3 * xc;
        }
    }

    for c in 0..P_COV {
        workspace.gram[snp_row + c] = gx1[c];
        workspace.gram2[snp_row + c] = gx2[c];
        workspace.gram3[snp_row + c] = gx3[c];
    }
    workspace.gram[snp_row + P_COV] = gg1;
    workspace.gram2[snp_row + P_COV] = gg2;
    workspace.gram3[snp_row + P_COV] = gg3;
    workspace.rhs[P_COV] = gy1;
    workspace.rhs2[P_COV] = gy2;
    workspace.rhs3[P_COV] = gy3;

    Some((tr_w1, tr_w2, y1, y2, y3))
}

#[allow(clippy::too_many_arguments)]
fn eval_reml_deriv_at_lambda(
    log10_lbd: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    p_cov: usize,
    workspace: &mut RemlWorkspace,
) -> Option<RemlDerivEval> {
    let dim = p_cov.checked_add(1)?;
    if dim > REML_FINAL_BEST_CACHE_MAX_DIM || !log10_lbd.is_finite() || n <= dim {
        return None;
    }
    let lambda = 10.0_f64.powf(log10_lbd);
    if !lambda.is_finite() || lambda <= 0.0 {
        return None;
    }
    let log_det_v =
        fast_logdet_variance(s, lambda).or_else(|| scalar_logdet_variance(s, lambda))?;
    if !log_det_v.is_finite() {
        return None;
    }

    workspace.last_log10_lbd = None;
    workspace.residual_ss = f64::NAN;
    workspace.ensure_newton_dim(dim);
    workspace.gram.fill(0.0);
    workspace.gram2.fill(0.0);
    workspace.gram3.fill(0.0);
    workspace.rhs.fill(0.0);
    workspace.rhs2.fill(0.0);
    workspace.rhs3.fill(0.0);

    let (tr_w1, tr_w2, y1, y2, y3) = match p_cov {
        0 => accumulate_reml_deriv_at_lambda_fixed::<0>(s, xcov, y, snp, n, lambda, workspace)?,
        1 => accumulate_reml_deriv_at_lambda_fixed::<1>(s, xcov, y, snp, n, lambda, workspace)?,
        2 => accumulate_reml_deriv_at_lambda_fixed::<2>(s, xcov, y, snp, n, lambda, workspace)?,
        3 => accumulate_reml_deriv_at_lambda_fixed::<3>(s, xcov, y, snp, n, lambda, workspace)?,
        4 => accumulate_reml_deriv_at_lambda_fixed::<4>(s, xcov, y, snp, n, lambda, workspace)?,
        5 => accumulate_reml_deriv_at_lambda_fixed::<5>(s, xcov, y, snp, n, lambda, workspace)?,
        6 => accumulate_reml_deriv_at_lambda_fixed::<6>(s, xcov, y, snp, n, lambda, workspace)?,
        7 => accumulate_reml_deriv_at_lambda_fixed::<7>(s, xcov, y, snp, n, lambda, workspace)?,
        8 => accumulate_reml_deriv_at_lambda_fixed::<8>(s, xcov, y, snp, n, lambda, workspace)?,
        _ => {
            let mut tr_w1 = 0.0_f64;
            let mut tr_w2 = 0.0_f64;
            let mut y1 = 0.0_f64;
            let mut y2 = 0.0_f64;
            let mut y3 = 0.0_f64;
            let snp_row = p_cov * dim;
            for i in 0..n {
                let variance = s[i] + lambda;
                if !variance.is_finite() || variance <= 0.0 {
                    return None;
                }
                let w1 = 1.0 / variance;
                let w2 = w1 * w1;
                let w3 = w2 * w1;
                if !w1.is_finite() || !w2.is_finite() || !w3.is_finite() {
                    return None;
                }
                tr_w1 += w1;
                tr_w2 += w2;

                let yi = y[i];
                let yy = yi * yi;
                y1 += w1 * yy;
                y2 += w2 * yy;
                y3 += w3 * yy;

                let row = i * p_cov;
                for r in 0..p_cov {
                    let xr = xcov[row + r];
                    let xry = xr * yi;
                    workspace.rhs[r] += w1 * xry;
                    workspace.rhs2[r] += w2 * xry;
                    workspace.rhs3[r] += w3 * xry;
                    let dst_row = r * dim;
                    for c in 0..=r {
                        let xrx = xr * xcov[row + c];
                        workspace.gram[dst_row + c] += w1 * xrx;
                        workspace.gram2[dst_row + c] += w2 * xrx;
                        workspace.gram3[dst_row + c] += w3 * xrx;
                    }
                }

                let g = snp[i];
                let gw1 = g * w1;
                let gw2 = g * w2;
                let gw3 = g * w3;
                workspace.rhs[p_cov] += gw1 * yi;
                workspace.rhs2[p_cov] += gw2 * yi;
                workspace.rhs3[p_cov] += gw3 * yi;
                for c in 0..p_cov {
                    let xc = xcov[row + c];
                    workspace.gram[snp_row + c] += gw1 * xc;
                    workspace.gram2[snp_row + c] += gw2 * xc;
                    workspace.gram3[snp_row + c] += gw3 * xc;
                }
                workspace.gram[snp_row + p_cov] += gw1 * g;
                workspace.gram2[snp_row + p_cov] += gw2 * g;
                workspace.gram3[snp_row + p_cov] += gw3 * g;
            }
            (tr_w1, tr_w2, y1, y2, y3)
        }
    };

    eval_reml_deriv_from_workspace_stats(
        log10_lbd, lambda, n, p_cov, log_det_v, tr_w1, tr_w2, y1, y2, y3, workspace,
    )
}

#[inline]
fn snapshot_newton_best_fit(
    log10_lbd: f64,
    ev: RemlDerivEval,
    workspace: &mut RemlWorkspace,
) {
    workspace.clear_best_fit();
    if workspace.best_gram.len() == workspace.gram.len()
        && workspace.last_log10_lbd == Some(log10_lbd)
        && ev.residual_ss.is_finite()
        && ev.residual_ss > 0.0
    {
        workspace.best_gram.copy_from_slice(&workspace.gram);
        workspace.best_log10_lbd = Some(log10_lbd);
        workspace.best_residual_ss = ev.residual_ss;
        workspace.best_beta = ev.beta_snp;
    }
}

#[inline]
fn newton_stationary_at_point(
    u: f64,
    low: f64,
    high: f64,
    tol: f64,
    ev: RemlDerivEval,
    strict_factor: f64,
) -> bool {
    if (u - low).abs() <= 1e-12 && ev.d1_u <= 0.0 && ev.d2_u < -1e-15 {
        return true;
    }
    if (high - u).abs() <= 1e-12 && ev.d1_u >= 0.0 && ev.d2_u < -1e-15 {
        return true;
    }
    if ev.d2_u < -1e-15 {
        let step = -ev.d1_u / ev.d2_u;
        let pred_gain = 0.5 * (ev.d1_u * step).abs();
        if step.is_finite()
            && pred_gain.is_finite()
            && step.abs() <= strict_factor * tol
            && pred_gain <= 1e-6
            && (u + step) >= low - 1e-12
            && (u + step) <= high + 1e-12
        {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn reml_newton_from_initial_eval(
    mut u: f64,
    mut ev: RemlDerivEval,
    low: f64,
    high: f64,
    tol: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    p_cov: usize,
    workspace: &mut RemlWorkspace,
) -> Option<(f64, f64, Option<f64>)> {
    // Fast 1-pass accept when null lambda_0 is already within 0.25*tol
    // of the exact per-SNP REML maximum (or strictly stationary on a bound).
    if newton_stationary_at_point(u, low, high, tol, ev, 0.25) {
        snapshot_newton_best_fit(u, ev, workspace);
        return Some((u, -ev.reml, Some(u)));
    }

    const MAX_NEWTON_STEPS: usize = 6;
    const MAX_NEWTON_STEP_LOG10: f64 = 1.5;
    let mut converged = false;
    for _ in 0..MAX_NEWTON_STEPS {
        if ev.d2_u >= -1e-15 {
            break;
        }
        let raw_step = -ev.d1_u / ev.d2_u;
        if !raw_step.is_finite() {
            break;
        }
        let step = raw_step.clamp(-MAX_NEWTON_STEP_LOG10, MAX_NEWTON_STEP_LOG10);
        let u_cand = (u + step).clamp(low, high);
        if (u_cand - u).abs() <= 1e-12 {
            if ((u_cand - low).abs() <= 1e-12 && ev.d1_u <= 0.0)
                || ((high - u_cand).abs() <= 1e-12 && ev.d1_u >= 0.0)
            {
                converged = true;
            }
            break;
        }

        let mut next_accept = None;
        if let Some(ev_cand) = eval_reml_deriv_at_lambda(u_cand, s, xcov, y, snp, n, p_cov, workspace) {
            if ev_cand.reml >= ev.reml - 1e-10 {
                next_accept = Some((u_cand, ev_cand));
            }
        }
        if next_accept.is_none() {
            let u_half = 0.5 * (u + u_cand);
            if (u_half - u).abs() > 1e-12 {
                if let Some(ev_half) =
                    eval_reml_deriv_at_lambda(u_half, s, xcov, y, snp, n, p_cov, workspace)
                {
                    if ev_half.reml >= ev.reml - 1e-10 {
                        next_accept = Some((u_half, ev_half));
                    }
                }
            }
        }

        let Some((u_next, ev_next)) = next_accept else {
            break;
        };
        u = u_next;
        ev = ev_next;

        if newton_stationary_at_point(u, low, high, tol, ev, 0.5) {
            converged = true;
            break;
        }
    }

    if converged {
        snapshot_newton_best_fit(u, ev, workspace);
        Some((u, -ev.reml, Some(u)))
    } else {
        None
    }
}

/// Exact per-SNP REML optimizer using batched BLAS-3 precomputed sufficient
/// statistics at `cache.log10_lbd` for the first analytical Newton evaluation,
/// falling back seamlessly to `reml_brent_minimize_with_workspace` if needed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reml_newton_or_brent_with_precomputed_null(
    low: f64,
    high: f64,
    tol: f64,
    max_iter: usize,
    init_log10_lbd: Option<f64>,
    cache: &RemlNullLambdaCache,
    precomp: RemlNullPrecomputedRow<'_>,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    p_cov: usize,
    workspace: &mut RemlWorkspace,
) -> (f64, f64, Option<f64>) {
    if cache.n == n
        && cache.p_cov == p_cov
        && cache.log10_lbd >= low - 1e-12
        && cache.log10_lbd <= high + 1e-12
    {
        let u = cache.log10_lbd.clamp(low, high);
        if let Some(ev) = eval_reml_deriv_from_precomputed_null_row(cache, precomp, workspace) {
            if let Some(res) = reml_newton_from_initial_eval(
                u, ev, low, high, tol, s, xcov, y, snp, n, p_cov, workspace,
            ) {
                return res;
            }
        }
    }

    reml_brent_minimize_with_workspace(
        low,
        high,
        tol,
        max_iter,
        init_log10_lbd,
        s,
        xcov,
        y,
        snp,
        n,
        p_cov,
        workspace,
    )
}

/// Exact per-SNP REML optimizer: starts from the trait-level null `lambda_0`
/// cache with analytical 1D Newton-Raphson (0 divisions, 0 `ln()`, 0 covariate
/// Gram recomputation on the first evaluation) and falls back seamlessly to
/// `reml_brent_minimize_with_workspace` whenever curvature is non-concave,
/// projection is ill-conditioned, or Newton does not converge within a few steps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reml_newton_or_brent_minimize_with_workspace(
    low: f64,
    high: f64,
    tol: f64,
    max_iter: usize,
    init_log10_lbd: Option<f64>,
    null_cache: Option<&RemlNullLambdaCache>,
    use_newton: bool,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    p_cov: usize,
    workspace: &mut RemlWorkspace,
) -> (f64, f64, Option<f64>) {
    if use_newton {
        if let Some(cache) = null_cache {
            if cache.n == n
                && cache.p_cov == p_cov
                && cache.log10_lbd >= low - 1e-12
                && cache.log10_lbd <= high + 1e-12
            {
                let u = cache.log10_lbd.clamp(low, high);
                if let Some(ev) = eval_reml_deriv_at_null_cache(cache, xcov, y, snp, workspace) {
                    if let Some(res) = reml_newton_from_initial_eval(
                        u, ev, low, high, tol, s, xcov, y, snp, n, p_cov, workspace,
                    ) {
                        return res;
                    }
                }
            }
        }
    }

    reml_brent_minimize_with_workspace(
        low,
        high,
        tol,
        max_iter,
        init_log10_lbd,
        s,
        xcov,
        y,
        snp,
        n,
        p_cov,
        workspace,
    )
}

/// Accumulate the lower triangle of the weighted fixed-effect/SNP Gram matrix
/// with a compile-time covariate count. The SNP terms are handled after the
/// covariate block, removing the dynamic `r < p_cov` branch from the hot loop.
#[inline]
fn accumulate_reml_weighted_stats_fixed<const P_COV: usize, const CAPTURE_WEIGHTED_Y_SS: bool>(
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    lambda: f64,
    workspace: &mut RemlWorkspace,
) -> bool {
    let dim = P_COV + 1;
    debug_assert_eq!(xcov.len(), n.saturating_mul(P_COV));
    debug_assert!(workspace.gram.len() >= dim * dim);
    debug_assert!(workspace.rhs.len() >= dim);

    for i in 0..n {
        let variance = s[i] + lambda;
        if !variance.is_finite() || variance <= 0.0 {
            return false;
        }
        let weight = 1.0 / variance;
        let yi = y[i];
        if CAPTURE_WEIGHTED_Y_SS {
            workspace.weighted_y_ss += weight * yi * yi;
        }
        let row = i * P_COV;
        for r in 0..P_COV {
            let xr = xcov[row + r];
            workspace.rhs[r] += weight * xr * yi;
            for c in 0..=r {
                workspace.gram[r * dim + c] += weight * xr * xcov[row + c];
            }
        }

        let genotype = snp[i];
        workspace.rhs[P_COV] += weight * genotype * yi;
        for c in 0..P_COV {
            workspace.gram[P_COV * dim + c] += weight * genotype * xcov[row + c];
        }
        workspace.gram[P_COV * dim + P_COV] += weight * genotype * genotype;
    }
    true
}

/// Dynamic-dimension counterpart for unusually large covariate sets. It uses
/// the same covariate block/SNP split as the fixed-dimension kernels while
/// avoiding code-size growth from specializing every possible dimension.
fn accumulate_reml_weighted_stats_general<const CAPTURE_WEIGHTED_Y_SS: bool>(
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    p_cov: usize,
    lambda: f64,
    workspace: &mut RemlWorkspace,
) -> bool {
    let dim = p_cov + 1;
    debug_assert_eq!(xcov.len(), n.saturating_mul(p_cov));
    debug_assert!(workspace.gram.len() >= dim * dim);
    debug_assert!(workspace.rhs.len() >= dim);

    for i in 0..n {
        let variance = s[i] + lambda;
        if !variance.is_finite() || variance <= 0.0 {
            return false;
        }
        let weight = 1.0 / variance;
        let yi = y[i];
        if CAPTURE_WEIGHTED_Y_SS {
            workspace.weighted_y_ss += weight * yi * yi;
        }
        let row = i * p_cov;
        for r in 0..p_cov {
            let xr = xcov[row + r];
            workspace.rhs[r] += weight * xr * yi;
            for c in 0..=r {
                workspace.gram[r * dim + c] += weight * xr * xcov[row + c];
            }
        }

        let genotype = snp[i];
        workspace.rhs[p_cov] += weight * genotype * yi;
        for c in 0..p_cov {
            workspace.gram[p_cov * dim + c] += weight * genotype * xcov[row + c];
        }
        workspace.gram[p_cov * dim + p_cov] += weight * genotype * genotype;
    }
    true
}

#[inline]
fn checked_projected_residual_ss(weighted_y_ss: f64, beta: &[f64], rhs: &[f64]) -> Option<f64> {
    if !weighted_y_ss.is_finite() || weighted_y_ss <= 0.0 || beta.len() != rhs.len() {
        return None;
    }
    let explained_ss = beta
        .iter()
        .zip(rhs)
        .map(|(beta, rhs)| beta * rhs)
        .sum::<f64>();
    let residual_ss = weighted_y_ss - explained_ss;
    if residual_ss.is_finite()
        && residual_ss > weighted_y_ss.abs() * REML_PROJECTION_MIN_RESIDUAL_FRACTION
    {
        Some(residual_ss)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn ml_weighted_residual_ss(
    weighted_y_ss: f64,
    beta: &[f64],
    rhs: &[f64],
    projection_well_conditioned: bool,
    s: &[f64],
    lambda: f64,
    xcov: &[f64],
    y: &[f64],
    snp: Option<&[f64]>,
    n: usize,
    p_cov: usize,
) -> f64 {
    let dim = p_cov + usize::from(snp.is_some());
    if projection_well_conditioned && beta.len() == dim && rhs.len() == dim {
        if let Some(residual_ss) = checked_projected_residual_ss(weighted_y_ss, beta, rhs) {
            return residual_ss;
        }
    }

    let snp = snp.unwrap_or(&[]);
    let mut residual_ss = 0.0;
    for i in 0..n {
        let mut fitted = 0.0;
        for r in 0..dim {
            let xr = if r < p_cov {
                xcov[i * p_cov + r]
            } else {
                snp[i]
            };
            fitted += xr * beta[r];
        }
        let residual = y[i] - fitted;
        residual_ss += residual * residual / (s[i] + lambda);
    }
    residual_ss
}

#[inline]
fn normalized_cholesky_is_well_conditioned(
    factor: &[f64],
    diagonal_scale: &[f64],
    dim: usize,
) -> bool {
    if factor.len() != dim.saturating_mul(dim) || diagonal_scale.len() != dim {
        return false;
    }
    let mut min_normalized_diagonal = f64::INFINITY;
    for i in 0..dim {
        let scale = diagonal_scale[i];
        let diagonal = factor[i * dim + i];
        if !scale.is_finite() || scale <= 0.0 || !diagonal.is_finite() || diagonal <= 0.0 {
            return false;
        }
        min_normalized_diagonal = min_normalized_diagonal.min(diagonal / scale);
    }
    min_normalized_diagonal >= REML_PROJECTION_MIN_NORMALIZED_CHOLESKY_DIAGONAL
}

/// Sum log(s[i] + lambda) by accumulating bounded mantissas and binary
/// exponents. Fall back for subnormal, non-positive or non-finite terms.
fn fast_logdet_variance(s: &[f64], lambda: f64) -> Option<f64> {
    const EXPONENT_MASK: u64 = 0x7ff;
    const FRACTION_MASK: u64 = (1_u64 << 52) - 1;
    const MANTISSA_EXPONENT: u64 = 1022;

    if !lambda.is_finite() {
        return None;
    }
    let mut products = [1.0_f64; 4];
    let mut exponents = [0_i64; 4];
    let mut sum = 0.0;
    for (i, &eigenvalue) in s.iter().enumerate() {
        let value = eigenvalue + lambda;
        if !value.is_finite() || value < f64::MIN_POSITIVE {
            return None;
        }
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & EXPONENT_MASK) as i64;
        if exponent == 0 || exponent == EXPONENT_MASK as i64 {
            return None;
        }
        let mantissa_bits = (bits & FRACTION_MASK) | (MANTISSA_EXPONENT << 52);
        let lane = i & 3;
        products[lane] *= f64::from_bits(mantissa_bits);
        exponents[lane] += exponent - MANTISSA_EXPONENT as i64;
        if i & 63 == 63 {
            sum += products.iter().map(|value| value.ln()).sum::<f64>();
            sum += exponents.iter().sum::<i64>() as f64 * std::f64::consts::LN_2;
            products = [1.0; 4];
            exponents = [0; 4];
        }
    }
    sum += products.iter().map(|value| value.ln()).sum::<f64>();
    sum += exponents.iter().sum::<i64>() as f64 * std::f64::consts::LN_2;
    Some(sum)
}

fn scalar_logdet_variance(s: &[f64], lambda: f64) -> Option<f64> {
    if !lambda.is_finite() || lambda <= 0.0 {
        return None;
    }
    let mut sum = 0.0;
    for &eigenvalue in s {
        let variance = eigenvalue + lambda;
        if !variance.is_finite() || variance <= 0.0 {
            return None;
        }
        sum += variance.ln();
    }
    Some(sum)
}

/// Estimate the standard error of phenotype-scale PVE from the observed
/// curvature of the profiled REML likelihood in log10(lambda), using the
/// delta method. Returns `None` at optimizer boundaries or when the local
/// likelihood is not concave enough to define a finite standard error.
fn profile_reml_pve_se(
    log10_lbd: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    n: usize,
    p_cov: usize,
    trace_mean: f64,
    low: f64,
    high: f64,
) -> Option<f64> {
    const STEP: f64 = 1.0e-2;
    if !log10_lbd.is_finite()
        || !trace_mean.is_finite()
        || trace_mean <= 0.0
        || !low.is_finite()
        || !high.is_finite()
        || low >= high
        || log10_lbd - 2.0 * STEP <= low
        || log10_lbd + 2.0 * STEP >= high
    {
        return None;
    }

    let mut workspace = RemlWorkspace::new(p_cov);
    let mut eval = |theta| {
        reml_loglike_opt_snp_with_workspace(theta, s, xcov, y, None, n, p_cov, &mut workspace)
    };
    let f0 = eval(log10_lbd);
    let fm1 = eval(log10_lbd - STEP);
    let fp1 = eval(log10_lbd + STEP);
    let fm2 = eval(log10_lbd - 2.0 * STEP);
    let fp2 = eval(log10_lbd + 2.0 * STEP);
    if [f0, fm1, fp1, fm2, fp2]
        .iter()
        .any(|v| !v.is_finite() || *v == -1.0e8)
    {
        return None;
    }

    // Five-point central second derivative of the profiled REML log-likelihood.
    let second = (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) / (12.0 * STEP * STEP);
    let observed_information = -second;
    if !observed_information.is_finite() || observed_information <= 0.0 {
        return None;
    }

    let lambda = 10.0_f64.powf(log10_lbd);
    let denom = trace_mean + lambda;
    if !lambda.is_finite() || lambda <= 0.0 || !denom.is_finite() || denom <= 0.0 {
        return None;
    }
    // PVE on phenotype scale is trace_mean / (trace_mean + lambda).
    let derivative = trace_mean * lambda * std::f64::consts::LN_10 / denom.powi(2);
    let se = derivative / observed_information.sqrt();
    (se.is_finite() && se >= 0.0).then_some(se)
}

pub(crate) fn ml_loglike(
    log10_lbd: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: Option<&[f64]>,
    n: usize,
    p_cov: usize,
) -> f64 {
    let use_snp = snp.is_some();
    let snp = snp.unwrap_or(&[]);
    let lbd = 10.0_f64.powf(log10_lbd);
    if !lbd.is_finite() || lbd <= 0.0 {
        return -1e8;
    }

    if use_snp && snp.len() != n {
        return -1e8;
    }
    let p = p_cov + if use_snp { 1 } else { 0 };
    if n <= p {
        return -1e8;
    }

    let mut v = vec![0.0_f64; n];
    let mut vinv = vec![0.0_f64; n];
    for i in 0..n {
        let vv = s[i] + lbd;
        if vv <= 0.0 {
            return -1e8;
        }
        v[i] = vv;
        vinv[i] = 1.0 / vv;
    }

    let dim = p;
    let mut xtv_inv_x = vec![0.0_f64; dim * dim];
    let mut xtv_inv_y = vec![0.0_f64; dim];

    for i in 0..n {
        let vi = vinv[i];
        let yi = y[i];
        for r in 0..dim {
            let xir = if r < p_cov {
                xcov[i * p_cov + r]
            } else {
                snp[i]
            };
            xtv_inv_y[r] += vi * xir * yi;

            for c in 0..=r {
                let xic = if c < p_cov {
                    xcov[i * p_cov + c]
                } else {
                    snp[i]
                };
                xtv_inv_x[r * dim + c] += vi * xir * xic;
            }
        }
    }

    for r in 0..dim {
        for c in 0..r {
            let vrc = xtv_inv_x[r * dim + c];
            xtv_inv_x[c * dim + r] = vrc;
        }
    }

    if cholesky_gram_inplace(&mut xtv_inv_x, dim).is_none() {
        return -1e8;
    }
    let beta = cholesky_solve(&xtv_inv_x, dim, &xtv_inv_y);

    let mut rtv_invr = 0.0_f64;
    for i in 0..n {
        let mut xb = 0.0;
        for r in 0..dim {
            let xir = if r < p_cov {
                xcov[i * p_cov + r]
            } else {
                snp[i]
            };
            xb += xir * beta[r];
        }
        let ri = y[i] - xb;
        rtv_invr += vinv[i] * ri * ri;
    }

    if !rtv_invr.is_finite() || rtv_invr <= 0.0 {
        return -1e8;
    }

    let log_det_v: f64 = v.iter().map(|vv| vv.ln()).sum();
    let n_f = n as f64;

    let total_log = n_f * (rtv_invr.ln()) + log_det_v;
    let c = n_f * (n_f.ln() - 1.0 - (2.0 * PI).ln()) / 2.0;
    let ml = c - 0.5 * total_log;

    if !ml.is_finite() {
        -1e8
    } else {
        ml
    }
}

/// Scratch storage for repeatedly evaluating a per-marker ML objective.
///
/// LMM2 invokes the ML objective many times per SNP during Brent refinement.
/// Keeping these vectors with the Rayon worker avoids allocating them for
/// every objective evaluation; the scorer also guards its projected residual
/// calculation and falls back to direct residual accumulation when needed.
pub(crate) struct MlWorkspace {
    xtv_inv_x: Vec<f64>,
    xtv_inv_y: Vec<f64>,
    beta: Vec<f64>,
}

impl MlWorkspace {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            xtv_inv_x: vec![0.0; dim.saturating_mul(dim)],
            xtv_inv_y: vec![0.0; dim],
            beta: vec![0.0; dim],
        }
    }

    fn ensure_dim(&mut self, dim: usize) {
        let gram_len = dim.saturating_mul(dim);
        if self.xtv_inv_x.len() != gram_len {
            self.xtv_inv_x.resize(gram_len, 0.0);
        }
        if self.xtv_inv_y.len() != dim {
            self.xtv_inv_y.resize(dim, 0.0);
        }
        if self.beta.len() != dim {
            self.beta.resize(dim, 0.0);
        }
    }
}

/// Accumulate the weighted ML sufficient statistics for a compile-time fixed
/// number of covariates and one marker column.
#[inline]
fn accumulate_ml_weighted_stats_fixed<const P_COV: usize>(
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    lambda: f64,
    gram: &mut [f64],
    rhs: &mut [f64],
    weighted_y_ss: &mut f64,
) -> bool {
    let dim = P_COV + 1;
    debug_assert_eq!(xcov.len(), n.saturating_mul(P_COV));
    debug_assert_eq!(snp.len(), n);
    debug_assert!(gram.len() >= dim * dim);
    debug_assert!(rhs.len() >= dim);

    for i in 0..n {
        let variance = s[i] + lambda;
        if !variance.is_finite() || variance <= 0.0 {
            return false;
        }
        let weight = 1.0 / variance;
        let yi = y[i];
        *weighted_y_ss += weight * yi * yi;
        let row = i * P_COV;
        for r in 0..P_COV {
            let xr = xcov[row + r];
            rhs[r] += weight * xr * yi;
            for c in 0..=r {
                gram[r * dim + c] += weight * xr * xcov[row + c];
            }
        }

        let genotype = snp[i];
        rhs[P_COV] += weight * genotype * yi;
        for c in 0..P_COV {
            gram[P_COV * dim + c] += weight * genotype * xcov[row + c];
        }
        gram[P_COV * dim + P_COV] += weight * genotype * genotype;
    }
    true
}

/// Dynamic-dimension fallback for larger fixed-effect designs.
fn accumulate_ml_weighted_stats_general(
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: Option<&[f64]>,
    n: usize,
    p_cov: usize,
    lambda: f64,
    gram: &mut [f64],
    rhs: &mut [f64],
    weighted_y_ss: &mut f64,
) -> bool {
    let dim = p_cov + usize::from(snp.is_some());
    let snp = snp.unwrap_or(&[]);
    for i in 0..n {
        let variance = s[i] + lambda;
        if !variance.is_finite() || variance <= 0.0 {
            return false;
        }
        let weight = 1.0 / variance;
        let yi = y[i];
        *weighted_y_ss += weight * yi * yi;
        for r in 0..dim {
            let xr = if r < p_cov {
                xcov[i * p_cov + r]
            } else {
                snp[i]
            };
            rhs[r] += weight * xr * yi;
            for c in 0..=r {
                let xc = if c < p_cov {
                    xcov[i * p_cov + c]
                } else {
                    snp[i]
                };
                gram[r * dim + c] += weight * xr * xc;
            }
        }
    }
    true
}

/// Workspace-reusing counterpart to [`ml_loglike`] for repeated ML scoring.
pub(crate) fn ml_loglike_with_workspace(
    log10_lbd: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: Option<&[f64]>,
    n: usize,
    p_cov: usize,
    workspace: &mut MlWorkspace,
) -> f64 {
    let use_snp = snp.is_some();
    let snp = snp.unwrap_or(&[]);
    let lbd = 10.0_f64.powf(log10_lbd);
    if !lbd.is_finite() || lbd <= 0.0 {
        return -1e8;
    }
    if s.len() != n
        || y.len() != n
        || xcov.len() != n.saturating_mul(p_cov)
        || (use_snp && snp.len() != n)
    {
        return -1e8;
    }
    let dim = p_cov + usize::from(use_snp);
    if n <= dim {
        return -1e8;
    }

    let Some(log_det_v) = fast_logdet_variance(s, lbd).or_else(|| scalar_logdet_variance(s, lbd))
    else {
        return -1e8;
    };

    workspace.ensure_dim(dim);
    let MlWorkspace {
        xtv_inv_x,
        xtv_inv_y,
        beta,
    } = workspace;
    let gram = &mut xtv_inv_x[..dim * dim];
    gram.fill(0.0);
    let rhs = &mut xtv_inv_y[..dim];
    rhs.fill(0.0);
    let mut weighted_y_ss = 0.0;
    let accumulated = if use_snp && p_cov <= 16 {
        macro_rules! fixed_covariate_count {
            ($p:literal) => {
                accumulate_ml_weighted_stats_fixed::<$p>(
                    s,
                    xcov,
                    y,
                    snp,
                    n,
                    lbd,
                    gram,
                    rhs,
                    &mut weighted_y_ss,
                )
            };
        }
        match p_cov {
            0 => fixed_covariate_count!(0),
            1 => fixed_covariate_count!(1),
            2 => fixed_covariate_count!(2),
            3 => fixed_covariate_count!(3),
            4 => fixed_covariate_count!(4),
            5 => fixed_covariate_count!(5),
            6 => fixed_covariate_count!(6),
            7 => fixed_covariate_count!(7),
            8 => fixed_covariate_count!(8),
            9 => fixed_covariate_count!(9),
            10 => fixed_covariate_count!(10),
            11 => fixed_covariate_count!(11),
            12 => fixed_covariate_count!(12),
            13 => fixed_covariate_count!(13),
            14 => fixed_covariate_count!(14),
            15 => fixed_covariate_count!(15),
            16 => fixed_covariate_count!(16),
            _ => unreachable!(),
        }
    } else {
        accumulate_ml_weighted_stats_general(
            s,
            xcov,
            y,
            use_snp.then_some(snp),
            n,
            p_cov,
            lbd,
            gram,
            rhs,
            &mut weighted_y_ss,
        )
    };
    if !accumulated {
        return -1e8;
    }

    for r in 0..dim {
        for c in 0..r {
            let value = gram[r * dim + c];
            gram[c * dim + r] = value;
        }
    }
    // The projected RSS subtraction is fast for one-dimensional designs. For
    // a covariate plus SNP, use it only when their weighted correlation is
    // moderate. For larger designs, diagonal-pivot heuristics do not bound
    // the full Gram condition number, so always accumulate residuals directly.
    let mut projection_well_conditioned = dim <= 1;
    if use_snp && p_cov == 1 {
        let diagonal_scale = gram[0].sqrt() * gram[dim * dim - 1].sqrt();
        let weighted_correlation = if diagonal_scale.is_finite() && diagonal_scale > 0.0 {
            (gram[dim] / diagonal_scale).abs()
        } else {
            f64::INFINITY
        };
        projection_well_conditioned = weighted_correlation < REML_PROJECTION_MAX_ABS_CORRELATION;
    }

    if dim > 0 && cholesky_gram_inplace(gram, dim).is_none() {
        return -1e8;
    }

    let beta = &mut beta[..dim];
    if dim > 0 {
        cholesky_solve_into(gram, dim, rhs, beta);
    }
    let rtv_invr = ml_weighted_residual_ss(
        weighted_y_ss,
        beta,
        rhs,
        projection_well_conditioned,
        s,
        lbd,
        xcov,
        y,
        use_snp.then_some(snp),
        n,
        p_cov,
    );
    if !rtv_invr.is_finite() || rtv_invr <= 0.0 || !log_det_v.is_finite() {
        return -1e8;
    }

    let n_f = n as f64;
    let total_log = n_f * rtv_invr.ln() + log_det_v;
    let constant = n_f * (n_f.ln() - 1.0 - (2.0 * PI).ln()) / 2.0;
    let ml = constant - 0.5 * total_log;
    if ml.is_finite() {
        ml
    } else {
        -1e8
    }
}

/// Final beta/SE calculation using the scorer's reusable Cholesky workspace.
///
/// If `last_evaluated_log10_lbd` and the workspace both identify the returned
/// Brent optimum, the weighted Gram matrix, beta, and residual sum of squares
/// are already available. Otherwise the optimum is evaluated once into the
/// same workspace before computing SE. The returned bool reports cache reuse.
#[allow(clippy::too_many_arguments)]
pub(crate) fn final_beta_se_with_workspace(
    log10_lbd: f64,
    s: &[f64],
    xcov: &[f64],
    y: &[f64],
    snp: &[f64],
    n: usize,
    p_cov: usize,
    last_evaluated_log10_lbd: Option<f64>,
    workspace: &mut RemlWorkspace,
) -> (f64, f64, f64, bool) {
    let lambda = 10.0_f64.powf(log10_lbd);
    let Some(dim) = p_cov.checked_add(1) else {
        return (f64::NAN, f64::NAN, f64::NAN, false);
    };
    if !lambda.is_finite()
        || lambda <= 0.0
        || s.len() != n
        || y.len() != n
        || xcov.len() != n.saturating_mul(p_cov)
        || snp.len() != n
        || n <= dim
    {
        return (f64::NAN, f64::NAN, lambda, false);
    }

    let best_snapshot_matches = workspace.best_log10_lbd == Some(log10_lbd)
        && workspace.best_gram.len() == dim.saturating_mul(dim)
        && workspace.best_residual_ss.is_finite()
        && workspace.best_residual_ss > 0.0
        && workspace.best_beta.is_finite();
    let reused_last_eval = last_evaluated_log10_lbd == Some(log10_lbd)
        && workspace.last_log10_lbd == Some(log10_lbd)
        && workspace.residual_ss.is_finite()
        && workspace.residual_ss > 0.0
        && workspace.gram.len() == dim.saturating_mul(dim)
        && workspace.rhs.len() == dim
        && workspace.beta.len() == dim;

    let reused_fit = best_snapshot_matches || reused_last_eval;
    if !reused_fit {
        let _ = reml_loglike_with_workspace(log10_lbd, s, xcov, y, snp, n, p_cov, workspace);
        if workspace.last_log10_lbd != Some(log10_lbd)
            || !workspace.residual_ss.is_finite()
            || workspace.residual_ss <= 0.0
        {
            return (f64::NAN, f64::NAN, lambda, false);
        }
    }

    let snp_col = dim - 1;
    let (beta, residual_ss) = if best_snapshot_matches {
        (workspace.best_beta, workspace.best_residual_ss)
    } else {
        (workspace.beta[snp_col], workspace.residual_ss)
    };
    let sigma2 = residual_ss / (n - dim) as f64;

    // The fitted beta is no longer needed. Reuse both the RHS and beta buffers
    // to solve the unit-vector system that gives the SNP diagonal of (X'WX)^-1.
    workspace.rhs.fill(0.0);
    workspace.rhs[snp_col] = 1.0;
    if best_snapshot_matches {
        cholesky_solve_into(
            &workspace.best_gram,
            dim,
            &workspace.rhs,
            &mut workspace.beta,
        );
    } else {
        cholesky_solve_into(&workspace.gram, dim, &workspace.rhs, &mut workspace.beta);
    }
    let var_beta = sigma2 * workspace.beta[snp_col];

    workspace.last_log10_lbd = None;
    workspace.residual_ss = f64::NAN;
    workspace.clear_best_fit();

    if beta.is_finite() && var_beta.is_finite() && var_beta > 0.0 {
        (beta, var_beta.sqrt(), lambda, reused_fit)
    } else {
        (f64::NAN, f64::NAN, lambda, reused_fit)
    }
}

#[pyfunction]
#[pyo3(signature = (s, xcov, y_rot, low, high, max_iter=50, tol=1e-2))]
pub fn lmm_reml_null_f32<'py>(
    py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    low: f64,
    high: f64,
    max_iter: usize,
    tol: f64,
) -> PyResult<(f64, f64, f64)> {
    let (lbd, ml_at_reml, reml, _) =
        fit_lmm_null_f32(py, s, xcov, y_rot, low, high, max_iter, tol, false)?;
    Ok((lbd, ml_at_reml, reml))
}

/// Explicit null-fit API: (REML lambda, ML at that lambda, REML, maximized ML).
/// The legacy three-tuple retains its conditional-ML contract for fixed-lambda PLRT.
#[pyfunction]
#[pyo3(signature = (s, xcov, y_rot, low, high, max_iter=50, tol=1e-2))]
pub fn lmm_null_fit_f32<'py>(
    py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    low: f64,
    high: f64,
    max_iter: usize,
    tol: f64,
) -> PyResult<(f64, f64, f64, f64)> {
    fit_lmm_null_f32(py, s, xcov, y_rot, low, high, max_iter, tol, true)
}

/// Return the delta-method standard error for phenotype-scale PVE at a
/// previously fitted null REML lambda. `NaN` means the local profile
/// likelihood does not support a finite interior estimate.
#[pyfunction]
#[pyo3(signature = (s, xcov, y_rot, log10_lbd, trace_mean, low=-5.0, high=5.0))]
pub fn lmm_null_pve_se_f64<'py>(
    py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    log10_lbd: f64,
    trace_mean: f64,
    low: f64,
    high: f64,
) -> PyResult<f64> {
    let s = s.as_slice()?;
    let xcov_arr = xcov.as_array();
    let y = y_rot.as_slice()?;
    let n = y.len();
    let p_cov = xcov_arr.shape()[1];
    if xcov_arr.shape()[0] != n || s.len() != n || n <= p_cov {
        return Err(PyRuntimeError::new_err(format!(
            "null PVE SE shape mismatch: len(S)={}, Xcov={}x{}, len(y)={n}",
            s.len(),
            xcov_arr.shape()[0],
            p_cov,
        )));
    }
    if !log10_lbd.is_finite()
        || !trace_mean.is_finite()
        || trace_mean <= 0.0
        || !low.is_finite()
        || !high.is_finite()
        || low >= high
    {
        return Err(PyRuntimeError::new_err(
            "null PVE SE requires finite lambda, positive trace mean and valid bounds",
        ));
    }

    let xcov_flat: Cow<[f64]> = match crate::stats_common::array_standard_slice(&xcov) {
        Ok(values) => Cow::Borrowed(values),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&xcov_arr)),
    };
    if s.iter()
        .chain(xcov_flat.iter())
        .chain(y.iter())
        .any(|value| !value.is_finite())
    {
        return Err(PyRuntimeError::new_err(
            "null PVE SE inputs must contain only finite values",
        ));
    }

    let pve_se = py.detach(|| {
        profile_reml_pve_se(log10_lbd, s, &xcov_flat, y, n, p_cov, trace_mean, low, high)
    });
    Ok(pve_se.unwrap_or(f64::NAN))
}

fn fit_lmm_null_f32<'py>(
    py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    low: f64,
    high: f64,
    max_iter: usize,
    tol: f64,
    maximize_ml: bool,
) -> PyResult<(f64, f64, f64, f64)> {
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
    if !low.is_finite()
        || !high.is_finite()
        || low >= high
        || max_iter == 0
        || !tol.is_finite()
        || tol <= 0.0
    {
        return Err(PyRuntimeError::new_err(
            "invalid null-fit optimizer bounds, iterations or tolerance",
        ));
    }
    if n <= p_cov || s.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(PyRuntimeError::new_err(
            "null fit requires finite inputs and n > number of fixed effects",
        ));
    }

    let xcov_flat: Cow<[f64]> = match crate::stats_common::array_standard_slice(&xcov) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&xcov_arr)),
    };
    validate_fixed_effect_design(&xcov_flat, n, p_cov).map_err(PyRuntimeError::new_err)?;
    let (best_log10_lbd, best_cost, ml_at_reml, ml_max) = py.detach(|| {
        let mut reml_ws = RemlWorkspace::new(p_cov);
        let (best_log10_lbd, best_cost) = brent_minimize(
            |x| {
                -reml_loglike_opt_snp_with_workspace(
                    x,
                    s,
                    &xcov_flat,
                    y,
                    None,
                    n,
                    p_cov,
                    &mut reml_ws,
                )
            },
            low,
            high,
            tol,
            max_iter,
        );
        let mut ml_ws = MlWorkspace::new(p_cov);
        let ml_at_reml =
            ml_loglike_with_workspace(best_log10_lbd, s, &xcov_flat, y, None, n, p_cov, &mut ml_ws);
        let ml_max = if maximize_ml {
            let (_, ml_cost) = brent_minimize(
                |x| -ml_loglike_with_workspace(x, s, &xcov_flat, y, None, n, p_cov, &mut ml_ws),
                low,
                high,
                tol,
                max_iter,
            );
            -ml_cost
        } else {
            ml_at_reml
        };
        (best_log10_lbd, best_cost, ml_at_reml, ml_max)
    });
    let reml = -best_cost;
    let lbd = 10.0_f64.powf(best_log10_lbd);
    if !lbd.is_finite()
        || lbd <= 0.0
        || !reml.is_finite()
        || reml == -1e8
        || !ml_at_reml.is_finite()
        || ml_at_reml == -1e8
        || !ml_max.is_finite()
        || ml_max == -1e8
    {
        return Err(PyRuntimeError::new_err(
            "null model fit failed; check covariance and positive residual variance",
        ));
    }
    Ok((lbd, ml_at_reml, reml, ml_max))
}

#[pyfunction]
#[pyo3(signature = (s, xcov, y_rot, log10_lbd))]
pub fn ml_loglike_null_f32<'py>(
    _py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    log10_lbd: f64,
) -> PyResult<f64> {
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

    let xcov_flat: Cow<[f64]> = match crate::stats_common::array_standard_slice(&xcov) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&xcov_arr)),
    };
    let ml = ml_loglike(log10_lbd, s, &xcov_flat, y, None, n, p_cov);
    Ok(ml)
}

#[pyfunction]
#[pyo3(signature = (s, xcov, y_rot, max_iter=100, tol=1e-6, min_var=1e-12))]
pub fn ai_reml_null_f64<'py>(
    _py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y_rot: PyReadonlyArray1<'py, f64>,
    max_iter: usize,
    tol: f64,
    min_var: f64,
) -> PyResult<(f64, f64, f64, f64, f64, usize, bool)> {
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
    let xcov_flat: Cow<[f64]> = match crate::stats_common::array_standard_slice(&xcov) {
        Ok(v) => Cow::Borrowed(v),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&xcov_arr)),
    };

    let out = ai_reml_null_from_spectral(s, &xcov_flat, y, n, p_cov, max_iter, tol, min_var)
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        out.lbd,
        out.ml,
        out.reml,
        out.sigma_g2,
        out.sigma_e2,
        out.used_iter,
        out.converged,
    ))
}

#[inline]
fn trace_ab(a: &DMatrix<f64>, b: &DMatrix<f64>) -> f64 {
    let (nr, nc) = a.shape();
    debug_assert_eq!(b.shape(), (nr, nc));
    let mut s = 0.0_f64;
    for r in 0..nr {
        for c in 0..nc {
            s += a[(r, c)] * b[(c, r)];
        }
    }
    s
}

#[pyfunction]
#[pyo3(signature = (k_stack, xcov, y, max_iter=100, tol=1e-6, min_var=1e-12, trace_probes=8, trace_seed=42))]
pub fn ai_reml_multi_f64<'py>(
    py: Python<'py>,
    k_stack: PyReadonlyArray3<'py, f64>,
    xcov: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    max_iter: usize,
    tol: f64,
    min_var: f64,
    trace_probes: usize,
    trace_seed: u64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, f64, usize, bool)> {
    let kshape = k_stack.shape();
    if kshape.len() != 3 {
        return Err(PyRuntimeError::new_err("k_stack must be 3D (q, n, n)"));
    }
    let q = kshape[0];
    let n = kshape[1];
    if kshape[2] != n {
        return Err(PyRuntimeError::new_err("k_stack must be (q, n, n)"));
    }
    if q == 0 {
        return Err(PyRuntimeError::new_err(
            "k_stack requires at least one kernel",
        ));
    }

    let y_slice = y.as_slice()?;
    if y_slice.len() != n {
        return Err(PyRuntimeError::new_err("len(y) must equal n in k_stack"));
    }

    let x_arr = xcov.as_array();
    let (xn, p) = (x_arr.shape()[0], x_arr.shape()[1]);
    if xn != n {
        return Err(PyRuntimeError::new_err(
            "xcov.n_rows must equal n in k_stack",
        ));
    }
    if p == 0 {
        return Err(PyRuntimeError::new_err(
            "xcov must have at least one column",
        ));
    }
    if n <= p {
        return Err(PyRuntimeError::new_err("n must be > p in xcov"));
    }

    let min_var = if min_var.is_finite() && min_var > 0.0 {
        min_var
    } else {
        1e-12
    };
    let tol = if tol.is_finite() && tol > 0.0 {
        tol
    } else {
        1e-6
    };

    let x_flat: Cow<[f64]> = match crate::stats_common::array_standard_slice(&xcov) {
        Ok(v) => Cow::Borrowed(v),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&x_arr)),
    };
    let x_mat = DMatrix::<f64>::from_row_slice(n, p, &x_flat);
    let x_t = x_mat.transpose();
    let y_vec = DVector::<f64>::from_row_slice(y_slice);

    let mut kmats: Vec<DMatrix<f64>> = Vec::with_capacity(q);
    if let Ok(ks) = crate::stats_common::array_standard_slice(&k_stack) {
        for qi in 0..q {
            let off = qi * n * n;
            let mut km = DMatrix::<f64>::from_row_slice(n, n, &ks[off..off + n * n]);
            km = (&km + km.transpose()) * 0.5;
            kmats.push(km);
        }
    } else {
        let k_arr = k_stack.as_array();
        for qi in 0..q {
            let mut buf = vec![0.0_f64; n * n];
            for r in 0..n {
                for c in 0..n {
                    buf[r * n + c] = k_arr[(qi, r, c)];
                }
            }
            let mut km = DMatrix::<f64>::from_row_slice(n, n, &buf);
            km = (&km + km.transpose()) * 0.5;
            kmats.push(km);
        }
    }
    let eye = DMatrix::<f64>::identity(n, n);
    let use_exact_trace = trace_probes == 0 || n <= 768;
    let probes_n = trace_probes.max(1);
    let mut trace_probes_vec: Vec<DVector<f64>> = Vec::new();
    if !use_exact_trace {
        let mut rng = StdRng::seed_from_u64(trace_seed);
        trace_probes_vec.reserve(probes_n);
        for _ in 0..probes_n {
            let mut z = DVector::<f64>::zeros(n);
            for i in 0..n {
                z[i] = if rng.random::<f64>() < 0.5 { -1.0 } else { 1.0 };
            }
            trace_probes_vec.push(z);
        }
    }

    let mut var_y = {
        let mean = y_slice.iter().copied().sum::<f64>() / (n as f64);
        let mut s2 = 0.0_f64;
        for &yi in y_slice {
            let d = yi - mean;
            s2 += d * d;
        }
        s2 / ((n.max(2) - 1) as f64)
    };
    if !var_y.is_finite() || var_y <= 0.0 {
        var_y = 1.0;
    }

    let m = q + 1; // q kernels + residual
    let mut theta = DVector::<f64>::from_element(m, (var_y / (m as f64)).max(min_var));
    let mut converged = false;
    let mut used_iter = 0usize;

    let mut last_ml = f64::NAN;
    let mut last_reml = f64::NAN;

    for it in 0..max_iter {
        used_iter = it + 1;

        // Build V = sum_j theta_j K_j + theta_e I
        let mut v = eye.clone() * theta[m - 1];
        for j in 0..q {
            v += &kmats[j] * theta[j];
        }
        let Some(chol_v) = v.clone().cholesky() else {
            break;
        };

        let vinv_x = chol_v.solve(&x_mat);
        let xt_vinv_x = &x_t * &vinv_x;
        let Some(chol_x) = xt_vinv_x.clone().cholesky() else {
            break;
        };
        let c_inv = chol_x.inverse();

        let vinv_y = chol_v.solve(&y_vec);
        let xt_vinv_y = &x_t * &vinv_y;
        let beta = chol_x.solve(&xt_vinv_y);

        let r_vec = &y_vec - &x_mat * beta;
        let vinv_r = chol_v.solve(&r_vec);
        let proj = &vinv_x * (&c_inv * (&x_t * &vinv_r));
        let alpha = &vinv_r - proj; // alpha = P y
        let qval = r_vec.dot(&vinv_r);
        if !qval.is_finite() || qval <= 0.0 {
            break;
        }

        let lv = chol_v.l();
        let mut log_det_v = 0.0_f64;
        for i in 0..n {
            log_det_v += 2.0 * lv[(i, i)].ln();
        }
        let lx = chol_x.l();
        let mut log_det_xt = 0.0_f64;
        for i in 0..p {
            log_det_xt += 2.0 * lx[(i, i)].ln();
        }
        let n_f = n as f64;
        let p_f = p as f64;
        let reml_total = (n_f - p_f) * qval.ln() + log_det_v + log_det_xt;
        let reml_c = (n_f - p_f) * ((n_f - p_f).ln() - 1.0 - (2.0 * PI).ln()) / 2.0;
        let reml_curr = reml_c - 0.5 * reml_total;
        let ml_total = n_f * qval.ln() + log_det_v;
        let ml_c = n_f * (n_f.ln() - 1.0 - (2.0 * PI).ln()) / 2.0;
        let ml_curr = ml_c - 0.5 * ml_total;
        if !reml_curr.is_finite() || !ml_curr.is_finite() {
            break;
        }
        last_reml = reml_curr;
        last_ml = ml_curr;

        let mut score = DVector::<f64>::zeros(m);
        let mut ka_list: Vec<DVector<f64>> = Vec::with_capacity(m);
        let mut pka_list: Vec<DVector<f64>> = Vec::with_capacity(m);
        let b_t = vinv_x.transpose();
        let vinv_exact = if use_exact_trace {
            Some(chol_v.inverse())
        } else {
            None
        };
        let mut vinv_probe_vec: Vec<DVector<f64>> = Vec::new();
        if !use_exact_trace {
            vinv_probe_vec.reserve(probes_n);
            for z in &trace_probes_vec {
                vinv_probe_vec.push(chol_v.solve(z));
            }
        }

        for j in 0..m {
            let kj = if j < q { &kmats[j] } else { &eye };

            let ka = kj * &alpha;
            let quad = alpha.dot(&ka);
            ka_list.push(ka.clone());

            let tr1 = if let Some(vinv) = &vinv_exact {
                trace_ab(vinv, kj)
            } else {
                // Hutchinson trace estimate for tr(V^{-1} K_j) using cached V^{-1}z.
                let mut s = 0.0_f64;
                for (z, vinv_z) in trace_probes_vec.iter().zip(vinv_probe_vec.iter()) {
                    let kz = kj * z;
                    s += vinv_z.dot(&kz);
                }
                s / probes_n as f64
            };

            // Exact correction tr((X'V^{-1}X)^{-1} X'V^{-1}K_jV^{-1}X)
            // = tr(C^{-1} B'K_jB), where B = V^{-1}X.
            let kb = kj * &vinv_x;
            let bt_kb = &b_t * &kb;
            let tr2 = trace_ab(&c_inv, &bt_kb);
            let tr_pk = tr1 - tr2;
            score[j] = -0.5 * (tr_pk - quad);

            let vinv_ka = chol_v.solve(&ka);
            let pka = &vinv_ka - &vinv_x * (&c_inv * (&b_t * &ka));
            pka_list.push(pka);
        }

        let mut ai = DMatrix::<f64>::zeros(m, m);
        for a in 0..m {
            for b in 0..=a {
                let v_ab = 0.5 * ka_list[a].dot(&pka_list[b]);
                ai[(a, b)] = v_ab;
                ai[(b, a)] = v_ab;
            }
        }
        for d in 0..m {
            ai[(d, d)] += 1e-10;
        }

        let Some(delta) = ai.lu().solve(&score) else {
            break;
        };
        if !delta.iter().all(|v| v.is_finite()) {
            break;
        }

        let mut accepted = false;
        let mut step = 1.0_f64;
        let mut theta_next = theta.clone();
        let mut reml_next = reml_curr;
        let mut ml_next = ml_curr;

        for _ in 0..24 {
            let mut cand = theta.clone();
            for j in 0..m {
                cand[j] = (theta[j] + step * delta[j]).max(min_var);
            }

            let mut v_c = eye.clone() * cand[m - 1];
            for j in 0..q {
                v_c += &kmats[j] * cand[j];
            }
            let Some(chol_vc) = v_c.clone().cholesky() else {
                step *= 0.5;
                if step < 1e-8 {
                    break;
                }
                continue;
            };
            let vinv_xc = chol_vc.solve(&x_mat);
            let xt_vinv_xc = &x_t * &vinv_xc;
            let Some(chol_xc) = xt_vinv_xc.clone().cholesky() else {
                step *= 0.5;
                if step < 1e-8 {
                    break;
                }
                continue;
            };
            let vinv_yc = chol_vc.solve(&y_vec);
            let xt_vinv_yc = &x_t * &vinv_yc;
            let beta_c = chol_xc.solve(&xt_vinv_yc);
            let r_c = &y_vec - &x_mat * beta_c;
            let vinv_rc = chol_vc.solve(&r_c);
            let q_c = r_c.dot(&vinv_rc);
            if !q_c.is_finite() || q_c <= 0.0 {
                step *= 0.5;
                if step < 1e-8 {
                    break;
                }
                continue;
            }
            let lv_c = chol_vc.l();
            let mut log_det_vc = 0.0_f64;
            for i in 0..n {
                log_det_vc += 2.0 * lv_c[(i, i)].ln();
            }
            let lx_c = chol_xc.l();
            let mut log_det_xc = 0.0_f64;
            for i in 0..p {
                log_det_xc += 2.0 * lx_c[(i, i)].ln();
            }
            let reml_total_c = (n_f - p_f) * q_c.ln() + log_det_vc + log_det_xc;
            let reml_cand = reml_c - 0.5 * reml_total_c;
            let ml_total_c = n_f * q_c.ln() + log_det_vc;
            let ml_cand = ml_c - 0.5 * ml_total_c;
            if reml_cand.is_finite() && reml_cand >= reml_curr - 1e-12 {
                accepted = true;
                theta_next = cand;
                reml_next = reml_cand;
                ml_next = ml_cand;
                break;
            }
            step *= 0.5;
            if step < 1e-8 {
                break;
            }
        }

        if !accepted {
            break;
        }

        let mut rel_max = 0.0_f64;
        for j in 0..m {
            let rel = (theta_next[j] - theta[j]).abs() / theta[j].max(min_var);
            if rel > rel_max {
                rel_max = rel;
            }
        }
        theta = theta_next;
        last_reml = reml_next;
        last_ml = ml_next;

        if rel_max < tol {
            converged = true;
            break;
        }
    }

    let theta_arr = PyArray1::<f64>::from_vec(py, theta.iter().copied().collect()).into_bound();
    Ok((theta_arr, last_ml, last_reml, used_iter, converged))
}

#[cfg(test)]
mod pve_se_tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use rand_distr::StandardNormal;

    #[test]
    fn profile_reml_curvature_produces_interior_pve_se() {
        let n = 400usize;
        let s: Vec<f64> = (0..n)
            .map(|i| 0.1 + 1.9 * (i as f64 / (n - 1) as f64))
            .collect();
        let trace_mean = s.iter().sum::<f64>() / n as f64;
        let lambda_true = 0.7_f64;
        let mut rng = StdRng::seed_from_u64(0x50e_5eed);
        let y: Vec<f64> = s
            .iter()
            .map(|&si| {
                let z: f64 = rng.sample(StandardNormal);
                z * (si + lambda_true).sqrt()
            })
            .collect();
        let xcov = vec![1.0_f64; n];
        let (theta_hat, _) = brent_minimize(
            |theta| -reml_loglike(theta, &s, &xcov, &y, None, n, 1),
            -4.0,
            4.0,
            1e-6,
            100,
        );

        let pve_se = profile_reml_pve_se(theta_hat, &s, &xcov, &y, n, 1, trace_mean, -5.0, 5.0)
            .expect("interior REML maximum should yield finite PVE SE");
        assert!(pve_se.is_finite() && pve_se > 0.0 && pve_se < 0.5);
    }

    #[test]
    fn profile_reml_pve_se_is_unavailable_at_lambda_boundary() {
        let s = [0.5_f64, 1.0, 1.5, 2.0];
        let xcov = [1.0_f64; 4];
        let y = [-1.0_f64, 0.5, 0.1, 1.2];
        assert!(profile_reml_pve_se(-5.0 + 0.01, &s, &xcov, &y, 4, 1, 1.25, -5.0, 5.0,).is_none());
    }
}

#[cfg(test)]
mod projected_rss_tests {
    use super::{
        checked_projected_residual_ss, normalized_cholesky_is_well_conditioned,
        reml_loglike_with_workspace_mode, RemlWorkspace,
    };

    #[test]
    fn projected_rss_uses_all_fixed_effect_coefficients() {
        let beta = [2.0_f64, -1.0, 0.5];
        let rhs = [3.0_f64, 4.0, 8.0];
        assert_eq!(
            checked_projected_residual_ss(100.0, &beta, &rhs),
            Some(94.0)
        );
    }

    #[test]
    fn projected_rss_rejects_cancellation_prone_residuals() {
        let beta = [1.0_f64];
        let rhs = [99.99999_f64];
        assert_eq!(checked_projected_residual_ss(100.0, &beta, &rhs), None);
    }

    #[test]
    fn projected_rss_rejects_unstable_normalized_cholesky_pivots() {
        let factor = [1.0_f64, 0.0, 0.0, 0.019];
        let diagonal_scale = [1.0_f64, 1.0];
        assert!(!normalized_cholesky_is_well_conditioned(
            &factor,
            &diagonal_scale,
            2,
        ));
    }

    #[test]
    fn multicov_projected_reml_matches_direct_residual_path() {
        let n = 1_024usize;
        let s: Vec<f64> = (0..n).map(|i| 0.1 + (i % 71) as f64 / 35.0).collect();
        let snp: Vec<f64> = (0..n)
            .map(|i| (std::f64::consts::TAU * 8.73 * i as f64 / n as f64).cos())
            .collect();

        for p_cov in [2usize, 4, 8, 17, 32] {
            let mut xcov = vec![0.0_f64; n * p_cov];
            let mut y = vec![0.0_f64; n];
            for i in 0..n {
                xcov[i * p_cov] = 1.0;
                for c in 1..p_cov {
                    let phase =
                        std::f64::consts::TAU * (0.73 + c as f64 * 0.37) * i as f64 / n as f64;
                    xcov[i * p_cov + c] = phase.sin() + 0.2 * (phase * 0.43).cos();
                }
                let fixed_effect = (0..p_cov)
                    .map(|c| xcov[i * p_cov + c] * (c as f64 + 1.0) / p_cov as f64)
                    .sum::<f64>();
                let noise = (std::f64::consts::TAU * 19.27 * i as f64 / n as f64).sin();
                y[i] = fixed_effect + 0.3 * snp[i] + 0.2 * noise;
            }

            let mut direct_workspace = RemlWorkspace::new(p_cov + 1);
            let mut projected_workspace = RemlWorkspace::new(p_cov + 1);
            for log10_lambda in [-1.0_f64, 0.0, 1.0] {
                let direct = reml_loglike_with_workspace_mode::<false>(
                    log10_lambda,
                    &s,
                    &xcov,
                    &y,
                    &snp,
                    n,
                    p_cov,
                    &mut direct_workspace,
                );
                let projected = reml_loglike_with_workspace_mode::<true>(
                    log10_lambda,
                    &s,
                    &xcov,
                    &y,
                    &snp,
                    n,
                    p_cov,
                    &mut projected_workspace,
                );
                assert!(direct.is_finite() && direct > -1e8);
                assert!(projected.is_finite() && projected > -1e8);
                assert!(
                    (direct - projected).abs() <= 1e-10 * direct.abs().max(1.0),
                    "p_cov={p_cov}, log10_lambda={log10_lambda}, direct={direct}, projected={projected}"
                );
                assert!(
                    (direct_workspace.residual_ss - projected_workspace.residual_ss).abs()
                        <= 1e-10 * direct_workspace.residual_ss.abs().max(1.0),
                    "p_cov={p_cov}, log10_lambda={log10_lambda}, direct RSS={}, projected RSS={}",
                    direct_workspace.residual_ss,
                    projected_workspace.residual_ss
                );
            }

            let mut direct_workspace = RemlWorkspace::new(p_cov + 1);
            let (direct_theta, direct_cost) = super::brent_minimize(
                |theta| {
                    -reml_loglike_with_workspace_mode::<false>(
                        theta,
                        &s,
                        &xcov,
                        &y,
                        &snp,
                        n,
                        p_cov,
                        &mut direct_workspace,
                    )
                },
                -4.0,
                4.0,
                1e-5,
                100,
            );
            let mut projected_workspace = RemlWorkspace::new(p_cov + 1);
            let (projected_theta, projected_cost) = super::brent_minimize(
                |theta| {
                    -reml_loglike_with_workspace_mode::<true>(
                        theta,
                        &s,
                        &xcov,
                        &y,
                        &snp,
                        n,
                        p_cov,
                        &mut projected_workspace,
                    )
                },
                -4.0,
                4.0,
                1e-5,
                100,
            );
            assert!(
                (direct_theta - projected_theta).abs() <= 1e-3,
                "p_cov={p_cov}, direct lambda={direct_theta}, projected lambda={projected_theta}"
            );
            assert!(
                (direct_cost - projected_cost).abs() <= 1e-7 * direct_cost.abs().max(1.0),
                "p_cov={p_cov}, direct cost={direct_cost}, projected cost={projected_cost}"
            );
        }
    }
}

#[cfg(test)]
mod ml_workspace_tests {
    use super::{ml_loglike, ml_loglike_with_workspace, MlWorkspace};

    #[test]
    fn workspace_ml_likelihood_matches_allocation_owning_reference() {
        let n = 257usize;
        let s: Vec<f64> = (0..n).map(|i| 0.15 + (i % 83) as f64 / 37.0).collect();
        let snp: Vec<f64> = (0..n)
            .map(|i| (std::f64::consts::TAU * 7.31 * i as f64 / n as f64).cos())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let phase = std::f64::consts::TAU * i as f64 / n as f64;
                0.4 * phase.sin() + 0.25 * (phase * 3.7).cos()
            })
            .collect();

        for p_cov in [0usize, 1, 3, 17] {
            let mut xcov = vec![0.0_f64; n * p_cov];
            for i in 0..n {
                for c in 0..p_cov {
                    xcov[i * p_cov + c] = if c == 0 {
                        1.0
                    } else {
                        let phase = std::f64::consts::TAU * (c as f64 + 0.7) * i as f64 / n as f64;
                        phase.sin() + 0.3 * (phase * 0.41).cos()
                    };
                }
            }

            for snp_arg in [None, Some(snp.as_slice())] {
                let dim = p_cov + usize::from(snp_arg.is_some());
                let mut workspace = MlWorkspace::new(dim);
                for log10_lambda in [-2.0_f64, -0.5, 0.0, 1.25, 3.0] {
                    let reference = ml_loglike(log10_lambda, &s, &xcov, &y, snp_arg, n, p_cov);
                    let observed = ml_loglike_with_workspace(
                        log10_lambda,
                        &s,
                        &xcov,
                        &y,
                        snp_arg,
                        n,
                        p_cov,
                        &mut workspace,
                    );
                    assert!(reference.is_finite() && observed.is_finite());
                    assert!(
                        (reference - observed).abs() <= 1e-12 * reference.abs().max(1.0),
                        "p_cov={p_cov}, has_snp={}, log10_lambda={log10_lambda}, reference={reference}, observed={observed}",
                        snp_arg.is_some()
                    );
                }
            }
        }
    }

    #[test]
    fn workspace_ml_matches_reference_for_nearly_collinear_multicovariate_design() {
        let n = 9usize;
        let p_cov = 6usize;
        let mut xcov = vec![0.0_f64; n * p_cov];
        let mut snp = vec![0.0_f64; n];
        let near_one = (1.0_f64 - 0.06_f64.powi(2)).sqrt();
        xcov[0] = 1.0;
        for col in 1..=6 {
            if col < p_cov {
                xcov[(col - 1) * p_cov + col] = near_one;
                xcov[col * p_cov + col] = 0.06;
            } else {
                snp[col - 1] = near_one;
                snp[col] = 0.06;
            }
        }
        let mut y = vec![0.0_f64; n];
        y[6] = 1.0;
        y[7] = 1.0;
        let s = vec![0.0_f64; n];
        let mut workspace = MlWorkspace::new(p_cov + 1);

        let reference = ml_loglike(0.0, &s, &xcov, &y, Some(&snp), n, p_cov);
        let observed =
            ml_loglike_with_workspace(0.0, &s, &xcov, &y, Some(&snp), n, p_cov, &mut workspace);

        assert!(reference.is_finite() && observed.is_finite());
        assert!(
            (reference - observed).abs() <= 1e-12,
            "reference={reference}, observed={observed}"
        );
    }
}

#[cfg(test)]
mod ml_projected_residual_tests {
    use super::ml_weighted_residual_ss;

    fn scalar_projection_inputs(x: &[f64], y: &[f64], s: &[f64], lambda: f64) -> (f64, f64, f64) {
        let mut weighted_y_ss = 0.0;
        let mut gram = 0.0;
        let mut rhs = 0.0;
        for i in 0..y.len() {
            let weight = 1.0 / (s[i] + lambda);
            weighted_y_ss += weight * y[i] * y[i];
            gram += weight * x[i] * x[i];
            rhs += weight * x[i] * y[i];
        }
        (weighted_y_ss, rhs / gram, rhs)
    }

    #[test]
    fn projected_ml_residual_uses_sufficient_statistics_when_safe() {
        let x = [-1.0, 0.0, 1.0, 2.0];
        let y = [-0.8, 0.3, 1.4, 1.7];
        let s = [0.3, 0.6, 0.9, 1.2];
        let lambda = 0.7;
        let (weighted_y_ss, beta, rhs) = scalar_projection_inputs(&x, &y, &s, lambda);
        let projected = weighted_y_ss - beta * rhs;
        let mut direct = 0.0;
        for i in 0..y.len() {
            let residual = y[i] - x[i] * beta;
            direct += residual * residual / (s[i] + lambda);
        }

        let observed = ml_weighted_residual_ss(
            weighted_y_ss,
            &[beta],
            &[rhs],
            true,
            &s,
            lambda,
            &[],
            &y,
            Some(&x),
            y.len(),
            0,
        );

        assert!((observed - projected).abs() <= 1e-14);
        assert!((observed - direct).abs() <= 1e-12);
    }

    #[test]
    fn projected_ml_residual_recomputes_when_subtraction_cancels() {
        let x = [1.0, 1.0];
        let y = [1.0, 1.0 + 1e-8];
        let s = [0.0, 0.0];
        let lambda = 1.0;
        let (weighted_y_ss, beta, rhs) = scalar_projection_inputs(&x, &y, &s, lambda);
        let mut direct = 0.0;
        for i in 0..y.len() {
            let residual = y[i] - x[i] * beta;
            direct += residual * residual / (s[i] + lambda);
        }

        let observed = ml_weighted_residual_ss(
            weighted_y_ss,
            &[beta],
            &[rhs],
            true,
            &s,
            lambda,
            &[],
            &y,
            Some(&x),
            y.len(),
            0,
        );

        assert!(observed > 0.0);
        assert!((observed - direct).abs() <= 1e-30);
    }
}

#[cfg(test)]
mod reml_newton_tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn reml_analytical_derivatives_match_finite_differences() {
        let mut rng = StdRng::seed_from_u64(20261216);
        let n = 80usize;
        let s: Vec<f64> = (0..n).map(|i| 0.05 + (i as f64) * 0.04).collect();
        let y: Vec<f64> = (0..n).map(|_| rng.random_range(-2.0..2.0)).collect();
        let snp: Vec<f64> = (0..n).map(|_| rng.random_range(-1.5..1.5)).collect();

        for &p_cov in &[0usize, 1, 2, 4, 9] {
            let xcov: Vec<f64> = (0..n * p_cov)
                .map(|idx| {
                    if idx % p_cov.max(1) == 0 {
                        1.0
                    } else {
                        rng.random_range(-1.0..1.0)
                    }
                })
                .collect();
            for &u in &[-1.2_f64, 0.0, 0.7] {
                let cache = RemlNullLambdaCache::new(u, &s, &xcov, &y, n, p_cov)
                    .expect("cache should build");
                let mut ws_cached = RemlWorkspace::new(p_cov + 1);
                let ev_cached = eval_reml_deriv_at_null_cache(&cache, &xcov, &y, &snp, &mut ws_cached)
                    .expect("cached deriv eval should succeed");

                let mut ws_gen = RemlWorkspace::new(p_cov + 1);
                let ev_gen = eval_reml_deriv_at_lambda(u, &s, &xcov, &y, &snp, n, p_cov, &mut ws_gen)
                    .expect("general deriv eval should succeed");

                assert!((ev_cached.reml - ev_gen.reml).abs() <= 1e-11);
                assert!((ev_cached.d1_u - ev_gen.d1_u).abs() <= 1e-10);
                assert!((ev_cached.d2_u - ev_gen.d2_u).abs() <= 1e-9);

                let h = 1e-5;
                let h2 = 1e-4;
                let f0 = reml_loglike(u, &s, &xcov, &y, Some(&snp), n, p_cov);
                let fp = reml_loglike(u + h, &s, &xcov, &y, Some(&snp), n, p_cov);
                let fm = reml_loglike(u - h, &s, &xcov, &y, Some(&snp), n, p_cov);
                let fp2 = reml_loglike(u + h2, &s, &xcov, &y, Some(&snp), n, p_cov);
                let fm2 = reml_loglike(u - h2, &s, &xcov, &y, Some(&snp), n, p_cov);
                let fd1 = (fp - fm) / (2.0 * h);
                let fd2 = (fp2 - 2.0 * f0 + fm2) / (h2 * h2);
                let ev_p = eval_reml_deriv_at_lambda(u + h, &s, &xcov, &y, &snp, n, p_cov, &mut ws_gen)
                    .expect("deriv at u+h");
                let ev_m = eval_reml_deriv_at_lambda(u - h, &s, &xcov, &y, &snp, n, p_cov, &mut ws_gen)
                    .expect("deriv at u-h");
                let fd2_from_d1 = (ev_p.d1_u - ev_m.d1_u) / (2.0 * h);

                assert!(
                    (ev_cached.reml - f0).abs() <= 1e-10,
                    "p_cov={p_cov}, u={u}: reml mismatch {} vs {}",
                    ev_cached.reml,
                    f0
                );
                assert!(
                    (ev_cached.d1_u - fd1).abs() <= 1e-5 * (1.0 + fd1.abs()),
                    "p_cov={p_cov}, u={u}: d1 mismatch {} vs {}",
                    ev_cached.d1_u,
                    fd1
                );
                assert!(
                    (ev_cached.d2_u - fd2).abs() <= 1e-4 * (1.0 + fd2.abs()),
                    "p_cov={p_cov}, u={u}: d2 mismatch {} vs {}",
                    ev_cached.d2_u,
                    fd2
                );
                assert!(
                    (ev_cached.d2_u - fd2_from_d1).abs() <= 1e-6 * (1.0 + fd2_from_d1.abs()),
                    "p_cov={p_cov}, u={u}: d2 vs d1 central diff mismatch {} vs {}",
                    ev_cached.d2_u,
                    fd2_from_d1
                );
            }
        }
    }

    #[test]
    fn reml_newton_matches_brent_across_null_strong_and_boundary_snps() {
        let mut rng = StdRng::seed_from_u64(987654321);
        let n = 120usize;
        let s: Vec<f64> = (0..n)
            .map(|i| 0.02 + ((i as f64) / (n as f64)).powi(2) * 5.0)
            .collect();
        let low = -5.0;
        let high = 5.0;
        let tol = 1e-2;
        let max_iter = 30usize;

        for &p_cov in &[0usize, 1, 4, 9] {
            let xcov: Vec<f64> = (0..n * p_cov)
                .map(|idx| {
                    if idx % p_cov.max(1) == 0 {
                        1.0
                    } else {
                        rng.random_range(-1.0..1.0)
                    }
                })
                .collect();
            let base_y: Vec<f64> = (0..n)
                .map(|i| {
                    let g_eff = (s[i] + 0.4).sqrt() * rng.random_range(-1.0..1.0);
                    g_eff + 0.3 * rng.random_range(-1.0..1.0)
                })
                .collect();

            // Fit null lambda once
            let mut null_ws = RemlWorkspace::new(p_cov);
            let (u_null, _) = brent_minimize(
                |x| -reml_loglike_opt_snp_with_workspace(x, &s, &xcov, &base_y, None, n, p_cov, &mut null_ws),
                low,
                high,
                1e-5,
                50,
            );
            let cache = RemlNullLambdaCache::new(u_null, &s, &xcov, &base_y, n, p_cov)
                .expect("null cache should build");

            // Test weak/null SNPs, strong-effect SNPs, and pure-noise boundary case
            let weak_snp: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
            let strong_snp: Vec<f64> = (0..n)
                .map(|i| 0.7 * base_y[i] + 0.3 * rng.random_range(-1.0..1.0))
                .collect();

            for (label, snp) in [("weak", &weak_snp), ("strong", &strong_snp)] {
                let mut ws_brent = RemlWorkspace::new(p_cov + 1);
                let (u_b, cost_b, last_b) = reml_brent_minimize_with_workspace(
                    low,
                    high,
                    tol,
                    max_iter,
                    Some(u_null),
                    &s,
                    &xcov,
                    &base_y,
                    snp,
                    n,
                    p_cov,
                    &mut ws_brent,
                );
                let (beta_b, se_b, _, _) = final_beta_se_with_workspace(
                    u_b,
                    &s,
                    &xcov,
                    &base_y,
                    snp,
                    n,
                    p_cov,
                    last_b,
                    &mut ws_brent,
                );

                let mut ws_newton = RemlWorkspace::new(p_cov + 1);
                let (u_n, cost_n, last_n) = reml_newton_or_brent_minimize_with_workspace(
                    low,
                    high,
                    tol,
                    max_iter,
                    Some(u_null),
                    Some(&cache),
                    true,
                    &s,
                    &xcov,
                    &base_y,
                    snp,
                    n,
                    p_cov,
                    &mut ws_newton,
                );
                let (beta_n, se_n, _, reused_n) = final_beta_se_with_workspace(
                    u_n,
                    &s,
                    &xcov,
                    &base_y,
                    snp,
                    n,
                    p_cov,
                    last_n,
                    &mut ws_newton,
                );

                assert!(reused_n, "p_cov={p_cov}, {label}: Newton fit should be reused by final_beta_se");
                assert!(
                    (u_n - u_b).abs() <= 2.0 * tol,
                    "p_cov={p_cov}, {label}: log10_lbd mismatch newton={u_n} brent={u_b}"
                );
                assert!(
                    cost_n <= cost_b + 1e-4,
                    "p_cov={p_cov}, {label}: Newton cost worse than Brent: {cost_n} vs {cost_b}"
                );
                assert!(
                    (beta_n - beta_b).abs() <= 1e-3 * (1.0 + beta_b.abs()),
                    "p_cov={p_cov}, {label}: beta mismatch newton={beta_n} brent={beta_b}"
                );
                assert!(
                    (se_n - se_b).abs() <= 1e-3 * (1.0 + se_b.abs()),
                    "p_cov={p_cov}, {label}: se mismatch newton={se_n} brent={se_b}"
                );
            }
        }
    }

    #[test]
    fn reml_blas3_precomputed_null_matches_scalar_newton() {
        use crate::blas::{
            cblas_dgemm_dispatch, CblasInt, CBLAS_NO_TRANS, CBLAS_ROW_MAJOR, CBLAS_TRANS,
        };

        let mut rng = StdRng::seed_from_u64(424242);
        let n = 96usize;
        let m_snps = 20usize;
        let s: Vec<f64> = (0..n)
            .map(|i| 0.03 + ((i as f64) / (n as f64)).powi(2) * 4.0)
            .collect();
        let low = -5.0;
        let high = 5.0;
        let tol = 1e-2;
        let max_iter = 30usize;

        for &p_cov in &[0usize, 1, 4, 9] {
            let xcov: Vec<f64> = (0..n * p_cov)
                .map(|idx| {
                    if idx % p_cov.max(1) == 0 {
                        1.0
                    } else {
                        rng.random_range(-1.0..1.0)
                    }
                })
                .collect();
            let y: Vec<f64> = (0..n)
                .map(|i| (s[i] + 0.5).sqrt() * rng.random_range(-1.0..1.0))
                .collect();
            let mut null_ws = RemlWorkspace::new(p_cov);
            let (u_null, _) = brent_minimize(
                |x| -reml_loglike_opt_snp_with_workspace(x, &s, &xcov, &y, None, n, p_cov, &mut null_ws),
                low,
                high,
                1e-5,
                50,
            );
            let cache = RemlNullLambdaCache::new(u_null, &s, &xcov, &y, n, p_cov)
                .expect("null cache should build");

            let mut tile_f64 = vec![0.0_f64; m_snps * n];
            let mut quads = vec![[0.0_f64; 3]; m_snps];
            for r in 0..m_snps {
                let strong = r % 5 == 0;
                for i in 0..n {
                    let g = if strong {
                        0.6 * y[i] + 0.4 * rng.random_range(-1.0..1.0)
                    } else {
                        rng.random_range(-1.0..1.0)
                    };
                    tile_f64[r * n + i] = g;
                    let g2 = g * g;
                    quads[r][0] += g2 * cache.w1()[i];
                    quads[r][1] += g2 * cache.w2()[i];
                    quads[r][2] += g2 * cache.w3()[i];
                }
            }

            let k_cols = cache.linear_stat_cols();
            let mut lin_stats = vec![0.0_f64; m_snps * k_cols];
            unsafe {
                cblas_dgemm_dispatch(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    m_snps as CblasInt,
                    k_cols as CblasInt,
                    n as CblasInt,
                    1.0_f64,
                    tile_f64.as_ptr(),
                    n as CblasInt,
                    cache.weighted_xy_t().as_ptr(),
                    n as CblasInt,
                    0.0_f64,
                    lin_stats.as_mut_ptr(),
                    k_cols as CblasInt,
                );
            }

            let mut ws_scalar = RemlWorkspace::new(p_cov + 1);
            let mut ws_blas3 = RemlWorkspace::new(p_cov + 1);
            for r in 0..m_snps {
                let snp = &tile_f64[r * n..(r + 1) * n];
                let (u_s, cost_s, last_s) = reml_newton_or_brent_minimize_with_workspace(
                    low,
                    high,
                    tol,
                    max_iter,
                    Some(u_null),
                    Some(&cache),
                    true,
                    &s,
                    &xcov,
                    &y,
                    snp,
                    n,
                    p_cov,
                    &mut ws_scalar,
                );
                let (beta_s, se_s, _, _) = final_beta_se_with_workspace(
                    u_s, &s, &xcov, &y, snp, n, p_cov, last_s, &mut ws_scalar,
                );

                let precomp = RemlNullPrecomputedRow {
                    gg1: quads[r][0],
                    gg2: quads[r][1],
                    gg3: quads[r][2],
                    linear_stats: &lin_stats[r * k_cols..(r + 1) * k_cols],
                };
                let (u_b, cost_b, last_b) = reml_newton_or_brent_with_precomputed_null(
                    low,
                    high,
                    tol,
                    max_iter,
                    Some(u_null),
                    &cache,
                    precomp,
                    &s,
                    &xcov,
                    &y,
                    snp,
                    n,
                    p_cov,
                    &mut ws_blas3,
                );
                let (beta_b, se_b, _, reused_b) = final_beta_se_with_workspace(
                    u_b, &s, &xcov, &y, snp, n, p_cov, last_b, &mut ws_blas3,
                );

                assert!(reused_b);
                assert!((u_s - u_b).abs() <= 1e-11, "p_cov={p_cov} r={r}: u mismatch {u_s} vs {u_b}");
                assert!(
                    (cost_s - cost_b).abs() <= 1e-10,
                    "p_cov={p_cov} r={r}: cost mismatch {cost_s} vs {cost_b}"
                );
                assert!(
                    (beta_s - beta_b).abs() <= 1e-11 * (1.0 + beta_s.abs()),
                    "p_cov={p_cov} r={r}: beta mismatch {beta_s} vs {beta_b}"
                );
                assert!(
                    (se_s - se_b).abs() <= 1e-11 * (1.0 + se_s.abs()),
                    "p_cov={p_cov} r={r}: se mismatch {se_s} vs {se_b}"
                );
            }
        }
    }
}
