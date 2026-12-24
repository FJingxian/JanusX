//! Variational BayesR (Mean-Field 4-Component Spike-and-Slab, Variational EM).
//!
//! # Important Note on Inference Semantics
//! Variational Inference (VI) computes a deterministic mean-field approximate
//! posterior $q(\beta, z) = \prod_j q_j(\beta_j, z_j)$ by maximizing the
//! Evidence Lower Bound (ELBO) via Coordinate Ascent Variational Inference
//! (CAVI) with Variational EM hyperparameter updates. It is **not** numerically
//! equivalent to Gibbs MCMC (`bayesr.rs`), especially in the presence of strong
//! linkage disequilibrium (LD), where mean-field VI tends to concentrate mass
//! on one or a few correlated markers while preserving regional genetic signal.
//!
//! # Phase Status
//! - P0 (this module): CPU Full CAVI with exact point-mass spike component,
//!   posterior-variance-corrected $\sigma_e^2$ and $\sigma_\lambda^2$ updates,
//!   deterministic Gauss-Seidel fixed-effect updates, standalone ELBO
//!   evaluation, and dense/packed/streamed BED backends.
//! - P1 (planned): GPU batched VI with damping/backtracking and dynamic active
//!   sets (`BayesRSolver::ActiveVi`).

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::types::{PyAny, PyDict};
use pyo3::{prelude::*, BoundObject};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::borrow::Cow;
use std::f64::consts::PI;
use std::sync::Arc;

use crate::bayes::{
    array2_to_f32_input, bayes_packed_blas_threads, bayes_packed_block_rows, build_bayes_source,
    compute_x2_mean_x_2bit, ddot_f64, genetic_variance_from_residual, marker_sufficient_stats,
    recompute_residual_backend_f64, Bayes2BitDirectSpec, BayesFixedEffectBackend,
    BayesMarkerBackend, BayesPackedSource, BayesPriorCalibration, DenseBayesBackend,
    PackedBayesBackend,
};
use crate::blas::OpenBlasThreadGuard;
use crate::stats_common::{get_cached_pool, parse_index_vec_i64_value_error};

pub(crate) const BAYESR_VI_COMPONENTS: usize = 4;
pub(crate) const BAYESR_VI_DEFAULT_PI: [f64; BAYESR_VI_COMPONENTS] = [0.95, 0.03, 0.01, 0.01];
pub(crate) const BAYESR_VI_DEFAULT_GAMMA: [f64; BAYESR_VI_COMPONENTS] = [0.0, 0.01, 0.1, 1.0];
const INV_VAR_B_FIXED: f64 = 1.0e-10;
const PI_FLOOR: f64 = 1.0e-15;
const VAR_FLOOR: f64 = 1.0e-12;
const RESIDUAL_RECOMPUTE_INTERVAL: usize = 50;

/// Independent solver dispatch selector for BayesR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BayesRSolver {
    /// Existing MCMC Gibbs sampler (`src/stats/bayesr.rs`).
    Gibbs,
    /// CPU Full CAVI Variational EM (P0, this module).
    Vi,
    /// GPU-native Active-set Variational BayesR (planned for P1).
    ActiveVi,
}

impl BayesRSolver {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "gibbs" => Ok(Self::Gibbs),
            "vi" | "cavi" | "full_vi" | "full-vi" => Ok(Self::Vi),
            "active_vi" | "active-vi" | "activevi" => Ok(Self::ActiveVi),
            other => Err(format!(
                "Unknown BayesR solver '{other}'; expected one of 'gibbs', 'vi', 'active_vi'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gibbs => "gibbs",
            Self::Vi => "vi",
            Self::ActiveVi => "active_vi",
        }
    }
}

/// Hyperparameter M-step mode for Variational EM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperparameterUpdate {
    /// MAP updates matching `bayesr.rs` priors (Dirichlet(alpha) on pi,
    /// scaled-inverse-chi-square on sigma_e^2 and sigma_lambda^2).
    Map,
    /// Maximum Likelihood updates without hyperparameter priors.
    Ml,
}

impl HyperparameterUpdate {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "map" => Ok(Self::Map),
            "ml" | "mle" => Ok(Self::Ml),
            other => Err(format!(
                "Unknown hyperparam_update '{other}'; expected 'map' or 'ml'"
            )),
        }
    }
}

/// Marker coordinate-ascent scan order for CPU Full CAVI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanOrder {
    Forward,
    Reverse,
    Permuted(u64),
}

impl ScanOrder {
    pub fn parse(name: &str, seed: Option<u64>) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "forward" => Ok(Self::Forward),
            "reverse" => Ok(Self::Reverse),
            "permuted" | "random" => Ok(Self::Permuted(seed.unwrap_or(42))),
            other => Err(format!(
                "Unknown scan_order '{other}'; expected 'forward', 'reverse', or 'permuted'"
            )),
        }
    }
}

/// Configuration for P0 CPU Full CAVI BayesR Variational EM.
#[derive(Clone, Debug)]
pub struct BayesRViConfig {
    pub max_iter: usize,
    pub elbo_abs_tol: f64,
    pub elbo_rel_tol: f64,
    pub beta_tol: f64,
    pub elbo_mono_abs_tol: f64,
    pub elbo_mono_rel_tol: f64,
    pub strict_elbo_monotonicity: bool,
    pub r2: f64,
    pub df0_e: f64,
    pub prior_ss_e: Option<f64>,
    pub pi_init: [f64; BAYESR_VI_COMPONENTS],
    pub gamma: [f64; BAYESR_VI_COMPONENTS],
    pub dirichlet_alpha: [f64; BAYESR_VI_COMPONENTS],
    pub df0_lambda: f64,
    pub s0_lambda2: Option<f64>,
    pub initial_sigma_e2: Option<f64>,
    pub initial_sigma_lambda2: Option<f64>,
    pub hyperparam_update: HyperparameterUpdate,
    pub update_pi: bool,
    pub update_sigma_e2: bool,
    pub update_sigma_lambda2: bool,
    pub update_fixed_effects: bool,
    pub scan_order: ScanOrder,
}

impl Default for BayesRViConfig {
    fn default() -> Self {
        Self {
            max_iter: 500,
            elbo_abs_tol: 1.0e-6,
            elbo_rel_tol: 1.0e-8,
            beta_tol: 1.0e-6,
            elbo_mono_abs_tol: 1.0e-8,
            elbo_mono_rel_tol: 1.0e-10,
            strict_elbo_monotonicity: true,
            r2: 0.5,
            df0_e: 5.0,
            prior_ss_e: None,
            pi_init: BAYESR_VI_DEFAULT_PI,
            gamma: BAYESR_VI_DEFAULT_GAMMA,
            dirichlet_alpha: [1.0; BAYESR_VI_COMPONENTS],
            df0_lambda: 4.0,
            s0_lambda2: None,
            initial_sigma_e2: None,
            initial_sigma_lambda2: None,
            hyperparam_update: HyperparameterUpdate::Map,
            update_pi: true,
            update_sigma_e2: true,
            update_sigma_lambda2: true,
            update_fixed_effects: true,
            scan_order: ScanOrder::Forward,
        }
    }
}

/// Complete variational state for BayesR (4-component spike-and-slab).
#[derive(Clone, Debug)]
pub struct BayesRViState {
    /// Component probabilities $\phi_{jk}$, shape `p * 4`.
    pub phi: Vec<f64>,
    /// Conditional posterior means $\mu_{jk}$ ($\mu_{j0} = 0$), shape `p * 4`.
    pub cond_mean: Vec<f64>,
    /// Conditional posterior variances $s_{jk}^2$ ($s_{j0}^2 = 0$), shape `p * 4`.
    pub cond_var: Vec<f64>,
    /// Marginal posterior means $\bar{\beta}_j = \sum_{k=1}^3 \phi_{jk}\mu_{jk}$, len `p`.
    pub beta_mean: Vec<f64>,
    /// Marginal posterior second moments $m_{2,j} = \sum_{k=1}^3 \phi_{jk}(\mu_{jk}^2 + s_{jk}^2)$, len `p`.
    pub beta_second_moment: Vec<f64>,
    /// Fixed-effect estimates $\alpha$, len `q`.
    pub alpha: Vec<f64>,
    /// Residual vector $r = y - X\alpha - M\bar{\beta}$ in `f64`, len `n`.
    pub residual: Vec<f64>,
    /// Mixture weights $\pi$.
    pub pi: [f64; BAYESR_VI_COMPONENTS],
    /// Global marker variance scale $\sigma_\lambda^2$.
    pub sigma_lambda2: f64,
    /// Residual variance $\sigma_e^2$.
    pub sigma_e2: f64,
}

impl BayesRViState {
    fn new(
        p: usize,
        alpha: Vec<f64>,
        residual: Vec<f64>,
        pi: [f64; BAYESR_VI_COMPONENTS],
        gamma: [f64; BAYESR_VI_COMPONENTS],
        sigma_lambda2: f64,
        sigma_e2: f64,
    ) -> Self {
        let mut phi = vec![0.0_f64; p * BAYESR_VI_COMPONENTS];
        let cond_mean = vec![0.0_f64; p * BAYESR_VI_COMPONENTS];
        let mut cond_var = vec![0.0_f64; p * BAYESR_VI_COMPONENTS];
        let beta_mean = vec![0.0_f64; p];
        let mut beta_second_moment = vec![0.0_f64; p];
        // Initialize q_j to the prior p_j(beta_j, z_j) so initial KL(q || p) = 0
        // and the first ELBO is well-defined and finite.
        for j in 0..p {
            let base = j * BAYESR_VI_COMPONENTS;
            let mut m2 = 0.0_f64;
            phi[base] = pi[0];
            for k in 1..BAYESR_VI_COMPONENTS {
                let tau2 = gamma[k] * sigma_lambda2;
                phi[base + k] = pi[k];
                cond_var[base + k] = tau2;
                m2 += pi[k] * tau2;
            }
            beta_second_moment[j] = m2;
        }
        Self {
            phi,
            cond_mean,
            cond_var,
            beta_mean,
            beta_second_moment,
            alpha,
            residual,
            pi,
            sigma_lambda2,
            sigma_e2,
        }
    }

    #[inline]
    pub fn marginal_var(&self, j: usize) -> f64 {
        (self.beta_second_moment[j] - self.beta_mean[j] * self.beta_mean[j]).max(0.0)
    }

    #[inline]
    pub fn pip(&self, j: usize) -> f64 {
        (1.0 - self.phi[j * BAYESR_VI_COMPONENTS]).clamp(0.0, 1.0)
    }
}

/// Output of P0 CPU Full CAVI Variational BayesR.
#[derive(Clone, Debug)]
pub struct BayesRViResult {
    pub beta: Vec<f64>,
    pub alpha: Vec<f64>,
    pub varbeta: Vec<f64>,
    pub second_moment: Vec<f64>,
    pub vare: f64,
    pub var_g: f64,
    pub h2_mean: f64,
    pub pip: Vec<f64>,
    pub component_prob: Vec<f64>,
    pub cond_mean: Vec<f64>,
    pub cond_var: Vec<f64>,
    pub pi: [f64; BAYESR_VI_COMPONENTS],
    pub sigma_lambda2: f64,
    pub elbo: f64,
    pub elbo_trace: Vec<f64>,
    pub max_elbo_drop: f64,
    pub converged: bool,
    pub actual_iterations: usize,
    pub solver: BayesRSolver,
}

#[derive(Clone, Copy, Debug)]
struct BayesRViScaleCalibration {
    s0_lambda2: f64,
    initial_sigma_lambda2: f64,
}

fn validate_bayesr_vi_prior(pi: &[f64], gamma: &[f64]) -> Result<(), String> {
    if pi.len() != BAYESR_VI_COMPONENTS || gamma.len() != BAYESR_VI_COMPONENTS {
        return Err(format!(
            "BayesR VI requires exactly {BAYESR_VI_COMPONENTS} pi and gamma values"
        ));
    }
    if !pi.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err("BayesR VI pi values must be finite and > 0".to_string());
    }
    let pi_sum: f64 = pi.iter().sum();
    if !pi_sum.is_finite() || pi_sum <= 0.0 {
        return Err("BayesR VI pi values must have a positive finite sum".to_string());
    }
    if !gamma[0].is_finite() || gamma[0].abs() > 1e-15 {
        return Err("BayesR VI gamma[0] must be exactly zero for the point-mass spike".to_string());
    }
    if !gamma[1..].iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err("BayesR VI non-spike gamma values must be finite and > 0".to_string());
    }
    Ok(())
}

/// Automatic scale calibration matching `src/stats/bayesr.rs::resolve_bayesr_scale`.
fn resolve_bayesr_vi_scale(
    prior_calibration: &BayesPriorCalibration,
    msx: f64,
    r2: f64,
    pi_init: &[f64; BAYESR_VI_COMPONENTS],
    gamma: &[f64; BAYESR_VI_COMPONENTS],
    df0_lambda: f64,
    explicit_s0_lambda2: Option<f64>,
) -> Result<BayesRViScaleCalibration, String> {
    if let Some(value) = explicit_s0_lambda2 {
        if !(value.is_finite() && value > 0.0) {
            return Err("BayesR VI s0_lambda2 must be finite and > 0".to_string());
        }
        return Ok(BayesRViScaleCalibration {
            s0_lambda2: value,
            initial_sigma_lambda2: value,
        });
    }
    if !(msx.is_finite() && msx > 0.0) {
        return Err("BayesR VI marker mean square must be positive".to_string());
    }
    if !(r2.is_finite() && r2 > 0.0 && r2 < 1.0) {
        return Err("BayesR VI r2 must be finite and in (0, 1)".to_string());
    }
    if !(df0_lambda.is_finite() && df0_lambda > 0.0) {
        return Err("BayesR VI df0_lambda must be finite and > 0".to_string());
    }
    validate_bayesr_vi_prior(pi_init, gamma)?;
    let pi_total = pi_init.iter().sum::<f64>();
    let expected_gamma = pi_init
        .iter()
        .zip(gamma.iter())
        .map(|(w, g)| w * g)
        .sum::<f64>()
        / pi_total;
    if !(expected_gamma.is_finite() && expected_gamma > 0.0) {
        return Err("BayesR VI weighted gamma must be finite and > 0".to_string());
    }
    let target_mode = prior_calibration.residualized_var * r2 / (msx * expected_gamma);
    if !(target_mode.is_finite() && target_mode > 0.0) {
        return Err("BayesR VI automatic marker scale must be finite and > 0".to_string());
    }
    let s0_lambda2 = target_mode * (df0_lambda + 2.0) / df0_lambda;
    if !(s0_lambda2.is_finite() && s0_lambda2 > 0.0) {
        return Err("BayesR VI automatic s0_lambda2 must be finite and > 0".to_string());
    }
    Ok(BayesRViScaleCalibration {
        s0_lambda2,
        initial_sigma_lambda2: target_mode,
    })
}

/// Closed-form single-marker CAVI update for a 4-component spike-and-slab prior
/// with an exact point mass at zero (`gamma[0] == 0.0`).
#[inline]
pub(crate) fn update_single_marker_variational(
    log_pi: &[f64; BAYESR_VI_COMPONENTS],
    tau2: &[f64; BAYESR_VI_COMPONENTS],
    u: f64,
    d: f64,
    sigma_e2: f64,
) -> Result<
    (
        [f64; BAYESR_VI_COMPONENTS],
        [f64; BAYESR_VI_COMPONENTS],
        [f64; BAYESR_VI_COMPONENTS],
        f64,
        f64,
    ),
    String,
> {
    if !(u.is_finite() && d.is_finite() && d >= 0.0) {
        return Err("BayesR VI marker sufficient statistics must be finite and d >= 0".to_string());
    }
    let inv_var_e = 1.0 / sigma_e2;
    let mut log_w = [0.0_f64; BAYESR_VI_COMPONENTS];
    let mut cond_mean = [0.0_f64; BAYESR_VI_COMPONENTS];
    let mut cond_var = [0.0_f64; BAYESR_VI_COMPONENTS];

    // Component 0: exact point mass at zero (delta_0).
    log_w[0] = log_pi[0];
    cond_mean[0] = 0.0;
    cond_var[0] = 0.0;

    for k in 1..BAYESR_VI_COMPONENTS {
        let tk2 = tau2[k];
        let denom = sigma_e2 + tk2 * d;
        // s_{jk}^2 = 1 / (d / sigma_e2 + 1 / tau_k^2) = sigma_e2 * tau_k^2 / (sigma_e2 + tau_k^2 * d)
        let s2 = (sigma_e2 * tk2) / denom;
        let mu = s2 * u * inv_var_e;
        cond_var[k] = s2;
        cond_mean[k] = mu;
        // log w_{jk} = log pi_k - 0.5 * ln(1 + tau_k^2 * d / sigma_e2) + tau_k^2 * u^2 / (2 * sigma_e2 * denom)
        log_w[k] = log_pi[k] - 0.5 * (1.0 + tk2 * d * inv_var_e).ln()
            + tk2 * u * u / (2.0 * sigma_e2 * denom);
    }

    if !log_w.iter().all(|v| v.is_finite()) {
        return Err("BayesR VI component log weights became non-finite".to_string());
    }

    // Stable log-sum-exp normalization.
    let max_log = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut phi = [0.0_f64; BAYESR_VI_COMPONENTS];
    let mut total = 0.0_f64;
    for k in 0..BAYESR_VI_COMPONENTS {
        let w = (log_w[k] - max_log).exp();
        phi[k] = w;
        total += w;
    }
    if !(total.is_finite() && total > 0.0) {
        return Err("BayesR VI component probabilities failed to normalize".to_string());
    }
    let inv_total = 1.0 / total;
    for v in &mut phi {
        *v *= inv_total;
    }

    let mut beta_mean = 0.0_f64;
    let mut beta_second = 0.0_f64;
    for k in 1..BAYESR_VI_COMPONENTS {
        let pk = phi[k];
        beta_mean += pk * cond_mean[k];
        beta_second += pk * (cond_mean[k] * cond_mean[k] + cond_var[k]);
    }
    Ok((phi, cond_mean, cond_var, beta_mean, beta_second))
}

/// Deterministic Gauss-Seidel update for fixed effects $\alpha$ maximizing the
/// exact same variational objective:
/// $$-\frac{1}{2\sigma_e^2}\|y - X\alpha - M\bar{\beta}\|_2^2 - \frac{\lambda_{\text{fix}}}{2}\|\alpha\|_2^2.$$
fn update_alpha_deterministic_gauss_seidel(
    x: &[f64],
    n: usize,
    q: usize,
    inv_var_e: f64,
    inv_var_b_fixed: f64,
    x2_x: &[f64],
    alpha: &mut [f64],
    residual: &mut [f64],
) {
    // `x` is stored in row-major order (n x q), matching `BayesFixedEffectBackend`.
    for k in 0..q {
        let mut dot = 0.0_f64;
        for i in 0..n {
            dot += x[i * q + k] * residual[i];
        }
        let old_a = alpha[k];
        let rhs = (dot + x2_x[k] * old_a) * inv_var_e;
        let precision = x2_x[k] * inv_var_e + inv_var_b_fixed;
        let new_a = rhs / precision;
        let delta = old_a - new_a;
        if delta != 0.0 {
            for i in 0..n {
                residual[i] += delta * x[i * q + k];
            }
            alpha[k] = new_a;
        }
    }
}

/// Compute exact Variational EM objective (ELBO + hyperparameter log-priors when
/// in MAP mode, plus fixed-effect ridge log-prior).
///
/// Every coordinate step in CAVI (marker $q_j$, fixed effect $\alpha$, $\pi$,
/// $\sigma_\lambda^2$, $\sigma_e^2$) monotonically increases this exact function.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_elbo(
    state: &BayesRViState,
    x2: &[f64],
    gamma: &[f64; BAYESR_VI_COMPONENTS],
    n: usize,
    prior_ss_e: f64,
    df0_e: f64,
    s0_lambda2: f64,
    df0_lambda: f64,
    dirichlet_alpha: &[f64; BAYESR_VI_COMPONENTS],
    hyperparam_update: HyperparameterUpdate,
    include_sigma_e2_prior: bool,
    include_sigma_lambda2_prior: bool,
    include_pi_prior: bool,
) -> Result<f64, String> {
    let p = x2.len();
    if !(state.sigma_e2.is_finite() && state.sigma_e2 > 0.0) {
        return Err("evaluate_elbo: sigma_e2 must be finite and > 0".to_string());
    }
    if !(state.sigma_lambda2.is_finite() && state.sigma_lambda2 > 0.0) {
        return Err("evaluate_elbo: sigma_lambda2 must be finite and > 0".to_string());
    }

    // 1. Expected residual sum of squares: ||r||^2 + sum_j x2[j] * Var_q(beta_j)
    let rss_mean = ddot_f64(&state.residual, &state.residual);
    let mut rss_var_corr = 0.0_f64;
    for j in 0..p {
        let var_j =
            (state.beta_second_moment[j] - state.beta_mean[j] * state.beta_mean[j]).max(0.0);
        rss_var_corr += x2[j] * var_j;
    }
    let expected_rss = rss_mean + rss_var_corr;
    let log_lik = -0.5 * (n as f64) * (2.0 * PI * state.sigma_e2).ln()
        - expected_rss / (2.0 * state.sigma_e2);

    // 2. Fixed-effect ridge log-prior (up to constant).
    let alpha_ss: f64 = state.alpha.iter().map(|a| a * a).sum();
    let log_prior_alpha = -0.5 * INV_VAR_B_FIXED * alpha_ss;

    // 3. Negative KL divergence: -sum_j KL(q_j || p_j).
    let mut log_pi = [0.0_f64; BAYESR_VI_COMPONENTS];
    let mut tau2 = [0.0_f64; BAYESR_VI_COMPONENTS];
    let mut log_tau2 = [0.0_f64; BAYESR_VI_COMPONENTS];
    for k in 0..BAYESR_VI_COMPONENTS {
        log_pi[k] = state.pi[k].ln();
        tau2[k] = gamma[k] * state.sigma_lambda2;
        if k > 0 {
            log_tau2[k] = tau2[k].ln();
        }
    }

    let mut neg_kl = 0.0_f64;
    for j in 0..p {
        let base = j * BAYESR_VI_COMPONENTS;
        // Component 0: point mass at 0; KL(delta_0 || delta_0) = 0, so only discrete term remains.
        let phi0 = state.phi[base];
        if phi0 > 0.0 {
            neg_kl -= phi0 * (phi0.ln() - log_pi[0]);
        }
        // Components 1..3: Gaussian slabs.
        for k in 1..BAYESR_VI_COMPONENTS {
            let phik = state.phi[base + k];
            if phik > 0.0 {
                let mu = state.cond_mean[base + k];
                let s2 = state.cond_var[base + k];
                neg_kl -= phik * (phik.ln() - log_pi[k]);
                neg_kl += 0.5 * phik * (1.0 + s2.ln() - log_tau2[k] - (mu * mu + s2) / tau2[k]);
            }
        }
    }

    // 4. Hyperparameter MAP log-priors (omitted in ML mode).
    let mut log_prior_hyper = 0.0_f64;
    if hyperparam_update == HyperparameterUpdate::Map {
        if include_sigma_e2_prior {
            log_prior_hyper +=
                -(0.5 * df0_e + 1.0) * state.sigma_e2.ln() - prior_ss_e / (2.0 * state.sigma_e2);
        }
        if include_sigma_lambda2_prior {
            log_prior_hyper += -(0.5 * df0_lambda + 1.0) * state.sigma_lambda2.ln()
                - (df0_lambda * s0_lambda2) / (2.0 * state.sigma_lambda2);
        }
        if include_pi_prior {
            for k in 0..BAYESR_VI_COMPONENTS {
                let c = dirichlet_alpha[k] - 1.0;
                if c != 0.0 {
                    log_prior_hyper += c * log_pi[k];
                }
            }
        }
    }

    let total = log_lik + log_prior_alpha + neg_kl + log_prior_hyper;
    if !total.is_finite() {
        return Err("evaluate_elbo: ELBO became non-finite".to_string());
    }
    Ok(total)
}

#[inline]
fn dot_f64_f32(a: &[f64], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        sum += av * (bv as f64);
    }
    sum
}

#[inline]
fn axpy_f64_f32(alpha: f64, x: &[f32], y: &mut [f64]) {
    if alpha == 0.0 {
        return;
    }
    for (yv, &xv) in y.iter_mut().zip(x.iter()) {
        *yv += alpha * (xv as f64);
    }
}

#[inline]
fn dot_2bit_row_f64(
    row_bytes: &[u8],
    residual: &[f64],
    lut: &[f32; 4],
    spec: &Bayes2BitDirectSpec,
) -> f64 {
    let mut sum = 0.0_f64;
    if spec.full_sample_fast {
        let n = residual.len();
        let full_bytes = n / 4;
        for b in 0..full_bytes {
            let byte = row_bytes[b];
            let base = b * 4;
            sum += (lut[(byte & 3) as usize] as f64) * residual[base];
            sum += (lut[((byte >> 2) & 3) as usize] as f64) * residual[base + 1];
            sum += (lut[((byte >> 4) & 3) as usize] as f64) * residual[base + 2];
            sum += (lut[((byte >> 6) & 3) as usize] as f64) * residual[base + 3];
        }
        let rem_start = full_bytes * 4;
        if rem_start < n {
            let byte = row_bytes[full_bytes];
            for r in rem_start..n {
                let code = ((byte >> ((r & 3) << 1)) & 3) as usize;
                sum += (lut[code] as f64) * residual[r];
            }
        }
    } else {
        for (i, &sample_idx) in spec.sample_indices.iter().enumerate() {
            let byte = row_bytes[sample_idx >> 2];
            let code = ((byte >> ((sample_idx & 3) << 1)) & 3) as usize;
            sum += (lut[code] as f64) * residual[i];
        }
    }
    sum
}

#[inline]
fn axpy_2bit_row_f64(
    alpha: f64,
    row_bytes: &[u8],
    lut: &[f32; 4],
    residual: &mut [f64],
    spec: &Bayes2BitDirectSpec,
) {
    if alpha == 0.0 {
        return;
    }
    if spec.full_sample_fast {
        let n = residual.len();
        let full_bytes = n / 4;
        for b in 0..full_bytes {
            let byte = row_bytes[b];
            let base = b * 4;
            residual[base] += alpha * (lut[(byte & 3) as usize] as f64);
            residual[base + 1] += alpha * (lut[((byte >> 2) & 3) as usize] as f64);
            residual[base + 2] += alpha * (lut[((byte >> 4) & 3) as usize] as f64);
            residual[base + 3] += alpha * (lut[((byte >> 6) & 3) as usize] as f64);
        }
        let rem_start = full_bytes * 4;
        if rem_start < n {
            let byte = row_bytes[full_bytes];
            for r in rem_start..n {
                let code = ((byte >> ((r & 3) << 1)) & 3) as usize;
                residual[r] += alpha * (lut[code] as f64);
            }
        }
    } else {
        for (i, &sample_idx) in spec.sample_indices.iter().enumerate() {
            let byte = row_bytes[sample_idx >> 2];
            let code = ((byte >> ((sample_idx & 3) << 1)) & 3) as usize;
            residual[i] += alpha * (lut[code] as f64);
        }
    }
}

fn build_scan_order(p: usize, scan_order: ScanOrder) -> Vec<usize> {
    let mut order: Vec<usize> = (0..p).collect();
    match scan_order {
        ScanOrder::Forward => {}
        ScanOrder::Reverse => order.reverse(),
        ScanOrder::Permuted(seed) => {
            let mut rng = StdRng::seed_from_u64(seed);
            order.shuffle(&mut rng);
        }
    }
    order
}

/// Core CPU Full CAVI solver over any `BayesMarkerBackend`.
///
/// For `DenseBayesBackend`, pass `dense_matrix: Some(m)` to enable arbitrary
/// `ScanOrder` (Forward / Reverse / Permuted) in $O(1)$ extra memory.
#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi_core_impl<B: BayesMarkerBackend>(
    backend: &mut B,
    dense_matrix: Option<&[f32]>,
    y: &[f64],
    x: &[f64],
    q: usize,
    config: &BayesRViConfig,
) -> Result<BayesRViResult, String> {
    let n = backend.n_samples();
    let p = backend.n_markers();
    if n <= 1 {
        return Err("BayesR VI requires n > 1".to_string());
    }
    if p == 0 {
        return Err("BayesR VI requires at least 1 marker".to_string());
    }
    if y.len() != n {
        return Err("BayesR VI phenotype length does not match genotype samples".to_string());
    }
    if q == 0 || x.len() != n.saturating_mul(q) {
        return Err("BayesR VI covariate dimensions are incompatible".to_string());
    }
    if config.max_iter == 0 {
        return Err("BayesR VI max_iter must be > 0".to_string());
    }
    if !(config.elbo_abs_tol.is_finite() && config.elbo_abs_tol >= 0.0) {
        return Err("BayesR VI elbo_abs_tol must be finite and >= 0".to_string());
    }
    if !(config.elbo_rel_tol.is_finite() && config.elbo_rel_tol >= 0.0) {
        return Err("BayesR VI elbo_rel_tol must be finite and >= 0".to_string());
    }
    if !(config.beta_tol.is_finite() && config.beta_tol >= 0.0) {
        return Err("BayesR VI beta_tol must be finite and >= 0".to_string());
    }
    if !(config.elbo_mono_abs_tol.is_finite() && config.elbo_mono_abs_tol >= 0.0) {
        return Err("BayesR VI elbo_mono_abs_tol must be finite and >= 0".to_string());
    }
    if !(config.elbo_mono_rel_tol.is_finite() && config.elbo_mono_rel_tol >= 0.0) {
        return Err("BayesR VI elbo_mono_rel_tol must be finite and >= 0".to_string());
    }
    if !(config.r2.is_finite() && config.r2 > 0.0 && config.r2 < 1.0) {
        return Err("BayesR VI r2 must be finite and in (0, 1)".to_string());
    }
    if !(config.df0_e.is_finite() && config.df0_e > 0.0) {
        return Err("BayesR VI df0_e must be finite and > 0".to_string());
    }
    if !(config.df0_lambda.is_finite() && config.df0_lambda > 0.0) {
        return Err("BayesR VI df0_lambda must be finite and > 0".to_string());
    }
    if !config
        .dirichlet_alpha
        .iter()
        .all(|a| a.is_finite() && *a >= 1.0)
    {
        return Err("BayesR VI dirichlet_alpha values must be finite and >= 1.0".to_string());
    }
    validate_bayesr_vi_prior(&config.pi_init, &config.gamma)?;

    if dense_matrix.is_none() && config.scan_order != ScanOrder::Forward {
        return Err(
            "Non-forward scan_order is only supported on dense or predecoded genotype matrices"
                .to_string(),
        );
    }

    let fixed_effects = BayesFixedEffectBackend::new(x, n, q)?;
    let fixed_init = fixed_effects.initial_state(y)?;
    let prior_calibration = BayesPriorCalibration::from_fixed_init(
        &fixed_init,
        config.r2,
        config.df0_e,
        config.prior_ss_e,
    )?;

    let fused_2bit_spec = backend.fused_2bit_spec();
    let (x2, mean_x, msx) = if let Some(ref spec) = fused_2bit_spec {
        let (x2, mean_x) = compute_x2_mean_x_2bit(backend, spec, n, p)?;
        let msx = x2.iter().sum::<f64>() / (n as f64) - mean_x.iter().map(|v| v * v).sum::<f64>();
        (x2, mean_x, msx)
    } else {
        marker_sufficient_stats(backend, n, p)?
    };
    if !(msx.is_finite() && msx > 0.0) {
        return Err("BayesR VI marker mean square must be positive".to_string());
    }

    let scale_cal = resolve_bayesr_vi_scale(
        &prior_calibration,
        msx,
        config.r2,
        &config.pi_init,
        &config.gamma,
        config.df0_lambda,
        config.s0_lambda2,
    )?;
    let s0_lambda2 = scale_cal.s0_lambda2;
    let prior_ss_e = prior_calibration.prior_ss_e;

    let pi_total: f64 = config.pi_init.iter().sum();
    let mut pi_norm = [0.0_f64; BAYESR_VI_COMPONENTS];
    for k in 0..BAYESR_VI_COMPONENTS {
        pi_norm[k] = config.pi_init[k] / pi_total;
    }

    let initial_sigma_e2 = match config.initial_sigma_e2 {
        Some(v) => {
            if !(v.is_finite() && v > 0.0) {
                return Err("BayesR VI initial_sigma_e2 must be finite and > 0".to_string());
            }
            v
        }
        None => prior_calibration.initial_var_e,
    };
    let initial_sigma_lambda2 = match config.initial_sigma_lambda2 {
        Some(v) => {
            if !(v.is_finite() && v > 0.0) {
                return Err("BayesR VI initial_sigma_lambda2 must be finite and > 0".to_string());
            }
            v
        }
        None => scale_cal.initial_sigma_lambda2,
    };

    let x2_x = fixed_effects.x2_x();
    let mut state = BayesRViState::new(
        p,
        fixed_init.alpha,
        fixed_init.residual,
        pi_norm,
        config.gamma,
        initial_sigma_lambda2,
        initial_sigma_e2,
    );

    let include_sigma_e2_prior =
        config.hyperparam_update == HyperparameterUpdate::Map && config.update_sigma_e2;
    let include_sigma_lambda2_prior =
        config.hyperparam_update == HyperparameterUpdate::Map && config.update_sigma_lambda2;
    let include_pi_prior =
        config.hyperparam_update == HyperparameterUpdate::Map && config.update_pi;

    let mut prev_elbo = evaluate_elbo(
        &state,
        &x2,
        &config.gamma,
        n,
        prior_ss_e,
        config.df0_e,
        s0_lambda2,
        config.df0_lambda,
        &config.dirichlet_alpha,
        config.hyperparam_update,
        include_sigma_e2_prior,
        include_sigma_lambda2_prior,
        include_pi_prior,
    )?;

    let scan_indices = if dense_matrix.is_some() {
        Some(build_scan_order(p, config.scan_order))
    } else {
        None
    };

    let mut elbo_trace = Vec::with_capacity(config.max_iter.min(1024));
    let mut max_elbo_drop = 0.0_f64;
    let mut converged = false;
    let mut actual_iterations = 0usize;

    for iter in 1..=config.max_iter {
        actual_iterations = iter;
        let inv_var_e = 1.0 / state.sigma_e2;

        // 1. Deterministic Gauss-Seidel update for fixed effects alpha.
        if config.update_fixed_effects {
            update_alpha_deterministic_gauss_seidel(
                x,
                n,
                q,
                inv_var_e,
                INV_VAR_B_FIXED,
                &x2_x,
                &mut state.alpha,
                &mut state.residual,
            );
        }

        // 2. E-step: full CAVI sweep over all p markers in f64 residual precision.
        let mut log_pi = [0.0_f64; BAYESR_VI_COMPONENTS];
        let mut tau2 = [0.0_f64; BAYESR_VI_COMPONENTS];
        for k in 0..BAYESR_VI_COMPONENTS {
            log_pi[k] = state.pi[k].ln();
            tau2[k] = config.gamma[k] * state.sigma_lambda2;
        }

        let mut max_beta_change = 0.0_f64;
        let sigma_e2 = state.sigma_e2;

        if let (Some(m_dense), Some(order)) = (dense_matrix, scan_indices.as_ref()) {
            for &j in order {
                let marker = &m_dense[j * n..(j + 1) * n];
                let old_beta = state.beta_mean[j];
                let dot = dot_f64_f32(&state.residual, marker);
                let u = dot + old_beta * x2[j];
                let (phi_j, mu_j, s2_j, new_beta, new_m2) =
                    update_single_marker_variational(&log_pi, &tau2, u, x2[j], sigma_e2)?;
                let delta = old_beta - new_beta;
                if delta != 0.0 {
                    axpy_f64_f32(delta, marker, &mut state.residual);
                    max_beta_change = max_beta_change.max(delta.abs());
                }
                let base = j * BAYESR_VI_COMPONENTS;
                state.phi[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&phi_j);
                state.cond_mean[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&mu_j);
                state.cond_var[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&s2_j);
                state.beta_mean[j] = new_beta;
                state.beta_second_moment[j] = new_m2;
            }
        } else if let Some(ref spec) = fused_2bit_spec {
            backend.for_each_packed_2bit_block(|row_start, row_end, packed_block, bps| {
                for offset in 0..(row_end - row_start) {
                    let j = row_start + offset;
                    let row_bytes = &packed_block[offset * bps..(offset + 1) * bps];
                    let lut = &spec.luts[j];
                    let old_beta = state.beta_mean[j];
                    let dot = dot_2bit_row_f64(row_bytes, &state.residual, lut, spec);
                    let u = dot + old_beta * x2[j];
                    let (phi_j, mu_j, s2_j, new_beta, new_m2) =
                        update_single_marker_variational(&log_pi, &tau2, u, x2[j], sigma_e2)?;
                    let delta = old_beta - new_beta;
                    if delta != 0.0 {
                        axpy_2bit_row_f64(delta, row_bytes, lut, &mut state.residual, spec);
                        max_beta_change = max_beta_change.max(delta.abs());
                    }
                    let base = j * BAYESR_VI_COMPONENTS;
                    state.phi[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&phi_j);
                    state.cond_mean[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&mu_j);
                    state.cond_var[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&s2_j);
                    state.beta_mean[j] = new_beta;
                    state.beta_second_moment[j] = new_m2;
                }
                Ok(())
            })?;
        } else {
            backend.for_each_block(|row_start, row_end, marker_block| {
                for offset in 0..(row_end - row_start) {
                    let j = row_start + offset;
                    let marker = &marker_block[offset * n..(offset + 1) * n];
                    let old_beta = state.beta_mean[j];
                    let dot = dot_f64_f32(&state.residual, marker);
                    let u = dot + old_beta * x2[j];
                    let (phi_j, mu_j, s2_j, new_beta, new_m2) =
                        update_single_marker_variational(&log_pi, &tau2, u, x2[j], sigma_e2)?;
                    let delta = old_beta - new_beta;
                    if delta != 0.0 {
                        axpy_f64_f32(delta, marker, &mut state.residual);
                        max_beta_change = max_beta_change.max(delta.abs());
                    }
                    let base = j * BAYESR_VI_COMPONENTS;
                    state.phi[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&phi_j);
                    state.cond_mean[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&mu_j);
                    state.cond_var[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&s2_j);
                    state.beta_mean[j] = new_beta;
                    state.beta_second_moment[j] = new_m2;
                }
                Ok(())
            })?;
        }

        // Periodically recompute residual in f64 to prevent floating-point drift.
        if iter % RESIDUAL_RECOMPUTE_INTERVAL == 0 {
            recompute_residual_backend_f64(
                y,
                x,
                q,
                backend,
                &state.alpha,
                &state.beta_mean,
                &mut state.residual,
            )?;
        }

        // 3. M-step: Variational EM hyperparameter updates.
        let mut phi_sum = [0.0_f64; BAYESR_VI_COMPONENTS];
        let mut scaled_second_moment_sum = 0.0_f64;
        let mut rss_var_corr = 0.0_f64;
        for j in 0..p {
            let base = j * BAYESR_VI_COMPONENTS;
            phi_sum[0] += state.phi[base];
            for k in 1..BAYESR_VI_COMPONENTS {
                let phik = state.phi[base + k];
                phi_sum[k] += phik;
                let mu = state.cond_mean[base + k];
                let s2 = state.cond_var[base + k];
                scaled_second_moment_sum += phik * (mu * mu + s2) / config.gamma[k];
            }
            let var_j =
                (state.beta_second_moment[j] - state.beta_mean[j] * state.beta_mean[j]).max(0.0);
            rss_var_corr += x2[j] * var_j;
        }
        let active_mass = phi_sum[1] + phi_sum[2] + phi_sum[3];

        // 3a. Update mixture weights pi.
        if config.update_pi {
            let mut new_pi = [0.0_f64; BAYESR_VI_COMPONENTS];
            let mut denom = 0.0_f64;
            for k in 0..BAYESR_VI_COMPONENTS {
                let prior_add = if config.hyperparam_update == HyperparameterUpdate::Map {
                    config.dirichlet_alpha[k] - 1.0
                } else {
                    0.0
                };
                let num = (phi_sum[k] + prior_add).max(PI_FLOOR);
                new_pi[k] = num;
                denom += num;
            }
            for k in 0..BAYESR_VI_COMPONENTS {
                state.pi[k] = new_pi[k] / denom;
            }
        }

        // 3b. Update global marker scale sigma_lambda2 (includes conditional second moments).
        if config.update_sigma_lambda2 {
            let new_sigma_lambda2 = match config.hyperparam_update {
                HyperparameterUpdate::Map => {
                    let num = config.df0_lambda * s0_lambda2 + scaled_second_moment_sum;
                    let den = config.df0_lambda + 2.0 + active_mass;
                    (num / den).max(VAR_FLOOR)
                }
                HyperparameterUpdate::Ml => {
                    if active_mass > 1.0e-12 {
                        (scaled_second_moment_sum / active_mass).max(VAR_FLOOR)
                    } else {
                        state.sigma_lambda2
                    }
                }
            };
            if !(new_sigma_lambda2.is_finite() && new_sigma_lambda2 > 0.0) {
                return Err("BayesR VI sigma_lambda2 became non-finite or non-positive".to_string());
            }
            state.sigma_lambda2 = new_sigma_lambda2;
        }

        // 3c. Update residual variance sigma_e2 (includes posterior variance correction).
        if config.update_sigma_e2 {
            let expected_rss = ddot_f64(&state.residual, &state.residual) + rss_var_corr;
            let new_sigma_e2 = match config.hyperparam_update {
                HyperparameterUpdate::Map => {
                    (expected_rss + prior_ss_e) / (n as f64 + config.df0_e + 2.0)
                }
                HyperparameterUpdate::Ml => expected_rss / (n as f64),
            }
            .max(VAR_FLOOR);
            if !(new_sigma_e2.is_finite() && new_sigma_e2 > 0.0) {
                return Err("BayesR VI sigma_e2 became non-finite or non-positive".to_string());
            }
            state.sigma_e2 = new_sigma_e2;
        }

        // 4. Evaluate exact ELBO and verify monotonicity with scale-adaptive tolerance.
        let elbo = evaluate_elbo(
            &state,
            &x2,
            &config.gamma,
            n,
            prior_ss_e,
            config.df0_e,
            s0_lambda2,
            config.df0_lambda,
            &config.dirichlet_alpha,
            config.hyperparam_update,
            include_sigma_e2_prior,
            include_sigma_lambda2_prior,
            include_pi_prior,
        )?;
        elbo_trace.push(elbo);

        let drop = prev_elbo - elbo;
        if drop > max_elbo_drop {
            max_elbo_drop = drop;
        }
        let mono_tol = config.elbo_mono_abs_tol + config.elbo_mono_rel_tol * prev_elbo.abs();
        if config.strict_elbo_monotonicity && drop > mono_tol {
            return Err(format!(
                "BayesR VI ELBO decreased at iter {iter}: prev={prev_elbo:.12e}, curr={elbo:.12e}, drop={drop:.6e} > tol={mono_tol:.6e}"
            ));
        }

        let conv_tol = config.elbo_abs_tol + config.elbo_rel_tol * prev_elbo.abs();
        let elbo_delta = (elbo - prev_elbo).abs();
        prev_elbo = elbo;

        if elbo_delta <= conv_tol && max_beta_change <= config.beta_tol {
            converged = true;
            break;
        }
    }

    // Final exact residual recomputation for clean genetic variance / diagnostics.
    recompute_residual_backend_f64(
        y,
        x,
        q,
        backend,
        &state.alpha,
        &state.beta_mean,
        &mut state.residual,
    )?;

    let mut varbeta = Vec::with_capacity(p);
    let mut pip = Vec::with_capacity(p);
    let mut var_g_post_corr = 0.0_f64;
    for j in 0..p {
        let vj = state.marginal_var(j);
        varbeta.push(vj);
        pip.push(state.pip(j));
        let centered_ss = (x2[j] - (n as f64) * mean_x[j] * mean_x[j]).max(0.0);
        var_g_post_corr += centered_ss * vj;
    }
    let var_g_mean = genetic_variance_from_residual(y, &state.residual, x, &state.alpha, n, q);
    let var_g = (var_g_mean + var_g_post_corr / ((n - 1) as f64)).max(0.0);
    let h2_mean = if var_g + state.sigma_e2 > 0.0 {
        var_g / (var_g + state.sigma_e2)
    } else {
        0.0
    };

    Ok(BayesRViResult {
        beta: state.beta_mean,
        alpha: state.alpha,
        varbeta,
        second_moment: state.beta_second_moment,
        vare: state.sigma_e2,
        var_g,
        h2_mean,
        pip,
        component_prob: state.phi,
        cond_mean: state.cond_mean,
        cond_var: state.cond_var,
        pi: state.pi,
        sigma_lambda2: state.sigma_lambda2,
        elbo: prev_elbo,
        elbo_trace,
        max_elbo_drop,
        converged,
        actual_iterations,
        solver: BayesRSolver::Vi,
    })
}

/// Dispatch helper enforcing explicit solver separation between Gibbs, VI (P0),
/// and ActiveVI (P1).
pub fn bayesr_vi_dense_dispatch(
    solver: BayesRSolver,
    m: &[f32],
    y: &[f64],
    x: &[f64],
    q: usize,
    config: &BayesRViConfig,
) -> Result<BayesRViResult, String> {
    match solver {
        BayesRSolver::Vi => {
            let n = y.len();
            let p = m
                .len()
                .checked_div(n)
                .ok_or_else(|| "BayesR VI M has incompatible dimensions".to_string())?;
            let mut backend = DenseBayesBackend::new(m, n, p)?;
            bayesr_vi_core_impl(&mut backend, Some(m), y, x, q, config)
        }
        BayesRSolver::Gibbs => Err(
            "BayesRSolver::Gibbs must be dispatched to the existing bayesr Gibbs entry points"
                .to_string(),
        ),
        BayesRSolver::ActiveVi => Err(
            "BayesRSolver::ActiveVi (GPU batched + dynamic active set) is planned for P1 and not yet implemented in P0"
                .to_string(),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi_packed_core_impl<'a>(
    source: &'a mut BayesPackedSource<'a>,
    n_samples_total: usize,
    y: &[f64],
    row_flip: &'a [bool],
    row_mean: &'a [f32],
    row_inv_sd: &'a [f32],
    packed_row_indices: Option<&'a [usize]>,
    sample_indices: &'a [usize],
    x: &[f64],
    q: usize,
    config: &BayesRViConfig,
    block_rows: Option<usize>,
    pool: Option<&'a Arc<rayon::ThreadPool>>,
) -> Result<BayesRViResult, String> {
    let p = row_flip.len();
    let mut backend = PackedBayesBackend::new(
        source,
        n_samples_total,
        p,
        row_flip,
        row_mean,
        row_inv_sd,
        packed_row_indices,
        sample_indices,
        block_rows,
        pool,
    )?;
    if let Some(m_dense) = backend.maybe_predecode_dense_f32()? {
        let mut dense_backend = DenseBayesBackend::new(&m_dense, sample_indices.len(), p)?;
        return bayesr_vi_core_impl(&mut dense_backend, Some(&m_dense), y, x, q, config);
    }
    bayesr_vi_core_impl(&mut backend, None, y, x, q, config)
}

#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi_stream_bed_core_impl(
    prefix: &str,
    y: &[f64],
    n_samples: usize,
    row_indices_raw: &[i64],
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_indices: &[usize],
    x: &[f64],
    q: usize,
    config: &BayesRViConfig,
    block_rows: Option<usize>,
    mmap_window_mb: Option<usize>,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<BayesRViResult, String> {
    if n_samples == 0 {
        return Err("BayesR VI n_samples must be > 0".to_string());
    }
    let p = row_indices_raw.len();
    if p == 0 {
        return Err("BayesR VI row_indices must not be empty".to_string());
    }
    let rows = block_rows
        .unwrap_or_else(|| bayes_packed_block_rows(y.len(), p))
        .max(1);
    let mut source = build_bayes_source(None, prefix, n_samples, rows, mmap_window_mb)?;
    let n_source = match &source {
        BayesPackedSource::Resident { .. } => p,
        BayesPackedSource::Windowed(matrix) => {
            if matrix.n_samples_full() != n_samples {
                return Err(format!(
                    "BayesR VI sample count mismatch: expected {}, got {}",
                    matrix.n_samples_full(),
                    n_samples
                ));
            }
            matrix.n_source_snps()
        }
    };
    let packed_row_indices =
        parse_index_vec_i64_value_error(row_indices_raw, n_source, "row_indices")
            .map_err(|error| error.to_string())?;
    let _blas_guard = OpenBlasThreadGuard::enter(bayes_packed_blas_threads());
    bayesr_vi_packed_core_impl(
        &mut source,
        n_samples,
        y,
        row_flip,
        row_mean,
        row_inv_sd,
        Some(packed_row_indices.as_slice()),
        sample_indices,
        x,
        q,
        config,
        Some(rows),
        pool,
    )
}

fn validate_pyo3_tolerances(elbo_tol: f64, beta_tol: f64) -> PyResult<()> {
    if !(elbo_tol.is_finite() && elbo_tol >= 0.0) {
        return Err(PyValueError::new_err(
            "BayesR VI elbo_tol must be finite and >= 0",
        ));
    }
    if !(beta_tol.is_finite() && beta_tol >= 0.0) {
        return Err(PyValueError::new_err(
            "BayesR VI beta_tol must be finite and >= 0",
        ));
    }
    Ok(())
}

fn array1_to_vec(arr: &PyReadonlyArray1<f64>) -> Vec<f64> {
    arr.as_array().iter().copied().collect()
}

fn array2_to_vec(arr: &PyReadonlyArray2<f64>) -> Vec<f64> {
    let view = arr.as_array();
    let (n, p) = view.dim();
    let mut out = Vec::with_capacity(n.saturating_mul(p));
    for i in 0..n {
        for j in 0..p {
            out.push(view[[i, j]]);
        }
    }
    out
}

fn parse_covariates(x: Option<&PyReadonlyArray2<f64>>, n: usize) -> PyResult<(Vec<f64>, usize)> {
    match x {
        Some(arr) => {
            let shape = arr.shape();
            if shape.len() != 2 || shape[0] != n || shape[1] == 0 {
                return Err(PyValueError::new_err(
                    "BayesR VI X must be a non-empty matrix with rows matching len(y)",
                ));
            }
            let values = if let Ok(slice) = crate::stats_common::array_standard_slice(arr) {
                slice.to_vec()
            } else {
                array2_to_vec(arr)
            };
            Ok((values, shape[1]))
        }
        None => Ok((vec![1.0; n], 1usize)),
    }
}

fn parse_prior_array(
    values: Option<&PyReadonlyArray1<f64>>,
    default: [f64; BAYESR_VI_COMPONENTS],
    label: &str,
) -> PyResult<[f64; BAYESR_VI_COMPONENTS]> {
    let vec = match values {
        Some(arr) => array1_to_vec(arr),
        None => return Ok(default),
    };
    if vec.len() != BAYESR_VI_COMPONENTS {
        return Err(PyValueError::new_err(format!(
            "BayesR VI {label} must contain exactly {BAYESR_VI_COMPONENTS} values"
        )));
    }
    Ok([vec[0], vec[1], vec[2], vec[3]])
}

fn bayesr_vi_result_to_pydict<'py>(
    py: Python<'py>,
    result: BayesRViResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py).into_bound();
    let p = result.beta.len();
    let component_prob = Array2::from_shape_vec((p, BAYESR_VI_COMPONENTS), result.component_prob)
        .map_err(|error| {
        PyValueError::new_err(format!(
            "invalid BayesR VI component probability shape: {error}"
        ))
    })?;
    let cond_mean =
        Array2::from_shape_vec((p, BAYESR_VI_COMPONENTS), result.cond_mean).map_err(|error| {
            PyValueError::new_err(format!("invalid BayesR VI cond_mean shape: {error}"))
        })?;
    let cond_var =
        Array2::from_shape_vec((p, BAYESR_VI_COMPONENTS), result.cond_var).map_err(|error| {
            PyValueError::new_err(format!("invalid BayesR VI cond_var shape: {error}"))
        })?;
    out.set_item("beta", result.beta.into_pyarray(py))?;
    out.set_item("alpha", result.alpha.into_pyarray(py))?;
    out.set_item("varbeta", result.varbeta.into_pyarray(py))?;
    out.set_item("second_moment", result.second_moment.into_pyarray(py))?;
    out.set_item("vare", result.vare)?;
    out.set_item("var_g", result.var_g)?;
    out.set_item("h2_mean", result.h2_mean)?;
    out.set_item("pip", result.pip.into_pyarray(py))?;
    out.set_item(
        "component_prob",
        PyArray2::from_owned_array(py, component_prob),
    )?;
    out.set_item("cond_mean", PyArray2::from_owned_array(py, cond_mean))?;
    out.set_item("cond_var", PyArray2::from_owned_array(py, cond_var))?;
    out.set_item("pi", result.pi.to_vec().into_pyarray(py))?;
    out.set_item("sigma_lambda2", result.sigma_lambda2)?;
    out.set_item("elbo", result.elbo)?;
    out.set_item("elbo_trace", result.elbo_trace.into_pyarray(py))?;
    out.set_item("max_elbo_drop", result.max_elbo_drop)?;
    out.set_item("converged", result.converged)?;
    out.set_item("actual_iterations", result.actual_iterations)?;
    out.set_item("solver", result.solver.as_str())?;
    out.set_item("inference_type", "variational_em_approximate")?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    y,
    m,
    x = None,
    max_iter = 500,
    elbo_tol = 1e-6,
    beta_tol = 1e-6,
    r2 = 0.5,
    df0_e = 5.0,
    prior_ss_e = None,
    pi = None,
    gamma = None,
    df0_lambda = 4.0,
    s0_lambda2 = None,
    hyperparam_update = "map",
    scan_order = "forward",
    seed = None,
    solver = "vi"
))]
#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    m: Bound<'py, PyAny>,
    x: Option<PyReadonlyArray2<'py, f64>>,
    max_iter: usize,
    elbo_tol: f64,
    beta_tol: f64,
    r2: f64,
    df0_e: f64,
    prior_ss_e: Option<f64>,
    pi: Option<PyReadonlyArray1<'py, f64>>,
    gamma: Option<PyReadonlyArray1<'py, f64>>,
    df0_lambda: f64,
    s0_lambda2: Option<f64>,
    hyperparam_update: &str,
    scan_order: &str,
    seed: Option<u64>,
    solver: &str,
) -> PyResult<Bound<'py, PyDict>> {
    validate_pyo3_tolerances(elbo_tol, beta_tol)?;
    let parsed_solver = BayesRSolver::parse(solver).map_err(PyValueError::new_err)?;
    let parsed_hyper =
        HyperparameterUpdate::parse(hyperparam_update).map_err(PyValueError::new_err)?;
    let parsed_scan = ScanOrder::parse(scan_order, seed).map_err(PyValueError::new_err)?;
    let y_vec = if let Ok(slice) = y.as_slice() {
        slice.to_vec()
    } else {
        array1_to_vec(&y)
    };
    let m_input = array2_to_f32_input(&m, "BayesR VI M")?;
    if m_input.cols() != y_vec.len() {
        return Err(PyValueError::new_err("BayesR VI M cols must match len(y)"));
    }
    let m_slice = m_input.as_slice();
    let (x_vec, q) = parse_covariates(x.as_ref(), y_vec.len())?;
    let pi_arr = parse_prior_array(pi.as_ref(), BAYESR_VI_DEFAULT_PI, "pi")?;
    let gamma_arr = parse_prior_array(gamma.as_ref(), BAYESR_VI_DEFAULT_GAMMA, "gamma")?;
    validate_bayesr_vi_prior(&pi_arr, &gamma_arr).map_err(PyValueError::new_err)?;
    let config = BayesRViConfig {
        max_iter,
        elbo_abs_tol: elbo_tol,
        elbo_rel_tol: (elbo_tol * 1e-2).max(1e-10),
        beta_tol,
        r2,
        df0_e,
        prior_ss_e,
        pi_init: pi_arr,
        gamma: gamma_arr,
        df0_lambda,
        s0_lambda2,
        hyperparam_update: parsed_hyper,
        scan_order: parsed_scan,
        ..BayesRViConfig::default()
    };
    let result =
        py.detach(|| bayesr_vi_dense_dispatch(parsed_solver, m_slice, &y_vec, &x_vec, q, &config));
    match result {
        Ok(res) => bayesr_vi_result_to_pydict(py, res),
        Err(err) => Err(PyValueError::new_err(err)),
    }
}

#[pyfunction]
#[pyo3(signature = (
    y,
    packed,
    n_samples,
    row_flip,
    row_maf,
    row_mean,
    row_inv_sd,
    sample_indices,
    x = None,
    max_iter = 500,
    elbo_tol = 1e-6,
    beta_tol = 1e-6,
    r2 = 0.5,
    df0_e = 5.0,
    prior_ss_e = None,
    pi = None,
    gamma = None,
    df0_lambda = 4.0,
    s0_lambda2 = None,
    hyperparam_update = "map",
    threads = 0,
    block_rows = None
))]
#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi_packed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    packed: PyReadonlyArray2<'py, u8>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    row_mean: PyReadonlyArray1<'py, f32>,
    row_inv_sd: PyReadonlyArray1<'py, f32>,
    sample_indices: PyReadonlyArray1<'py, i64>,
    x: Option<PyReadonlyArray2<'py, f64>>,
    max_iter: usize,
    elbo_tol: f64,
    beta_tol: f64,
    r2: f64,
    df0_e: f64,
    prior_ss_e: Option<f64>,
    pi: Option<PyReadonlyArray1<'py, f64>>,
    gamma: Option<PyReadonlyArray1<'py, f64>>,
    df0_lambda: f64,
    s0_lambda2: Option<f64>,
    hyperparam_update: &str,
    threads: usize,
    block_rows: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    if n_samples == 0 {
        return Err(PyValueError::new_err("BayesR VI n_samples must be > 0"));
    }
    validate_pyo3_tolerances(elbo_tol, beta_tol)?;
    let parsed_hyper =
        HyperparameterUpdate::parse(hyperparam_update).map_err(PyValueError::new_err)?;
    let packed_arr = packed.as_array();
    let shape = packed_arr.shape();
    if shape.len() != 2 || shape[1] != n_samples.div_ceil(4) {
        return Err(PyValueError::new_err(
            "BayesR VI packed shape is incompatible with n_samples",
        ));
    }
    let p = shape[0];
    if p == 0 {
        return Err(PyValueError::new_err(
            "BayesR VI packed genotype has no markers",
        ));
    }
    let row_flip_vec: Vec<bool> = row_flip.as_array().iter().copied().collect();
    let row_maf_vec: Vec<f32> = row_maf.as_array().iter().copied().collect();
    let row_mean_vec: Vec<f32> = row_mean.as_array().iter().copied().collect();
    let row_inv_sd_vec: Vec<f32> = row_inv_sd.as_array().iter().copied().collect();
    if row_flip_vec.len() != p
        || row_maf_vec.len() != p
        || row_mean_vec.len() != p
        || row_inv_sd_vec.len() != p
    {
        return Err(PyValueError::new_err(
            "BayesR VI packed row metadata must match packed marker count",
        ));
    }
    let y_vec = if let Ok(slice) = y.as_slice() {
        slice.to_vec()
    } else {
        array1_to_vec(&y)
    };
    let sample_idx =
        parse_index_vec_i64_value_error(sample_indices.as_slice()?, n_samples, "sample_indices")?;
    if sample_idx.len() != y_vec.len() {
        return Err(PyValueError::new_err(
            "BayesR VI sample_indices length must match len(y)",
        ));
    }
    let (x_vec, q) = parse_covariates(x.as_ref(), y_vec.len())?;
    let pi_arr = parse_prior_array(pi.as_ref(), BAYESR_VI_DEFAULT_PI, "pi")?;
    let gamma_arr = parse_prior_array(gamma.as_ref(), BAYESR_VI_DEFAULT_GAMMA, "gamma")?;
    validate_bayesr_vi_prior(&pi_arr, &gamma_arr).map_err(PyValueError::new_err)?;
    let config = BayesRViConfig {
        max_iter,
        elbo_abs_tol: elbo_tol,
        elbo_rel_tol: (elbo_tol * 1e-2).max(1e-10),
        beta_tol,
        r2,
        df0_e,
        prior_ss_e,
        pi_init: pi_arr,
        gamma: gamma_arr,
        df0_lambda,
        s0_lambda2,
        hyperparam_update: parsed_hyper,
        ..BayesRViConfig::default()
    };
    let packed_flat: Cow<'_, [u8]> = match crate::stats_common::array_standard_slice(&packed) {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&packed_arr)),
    };
    let pool_owned = get_cached_pool(threads)?;
    let pool = pool_owned.as_ref();
    let result = py.detach(|| {
        let _blas_guard = OpenBlasThreadGuard::enter(bayes_packed_blas_threads());
        let mut source = BayesPackedSource::Resident {
            packed_flat: packed_flat.as_ref(),
            bytes_per_snp: n_samples.div_ceil(4),
        };
        bayesr_vi_packed_core_impl(
            &mut source,
            n_samples,
            &y_vec,
            &row_flip_vec,
            &row_mean_vec,
            &row_inv_sd_vec,
            None,
            &sample_idx,
            &x_vec,
            q,
            &config,
            block_rows,
            pool,
        )
    });
    match result {
        Ok(res) => bayesr_vi_result_to_pydict(py, res),
        Err(err) => Err(PyValueError::new_err(err)),
    }
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    y,
    n_samples,
    row_indices,
    row_flip,
    row_maf,
    row_mean,
    row_inv_sd,
    sample_indices,
    x = None,
    max_iter = 500,
    elbo_tol = 1e-6,
    beta_tol = 1e-6,
    r2 = 0.5,
    df0_e = 5.0,
    prior_ss_e = None,
    pi = None,
    gamma = None,
    df0_lambda = 4.0,
    s0_lambda2 = None,
    hyperparam_update = "map",
    threads = 0,
    block_rows = None,
    mmap_window_mb = None
))]
#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi_stream_bed<'py>(
    py: Python<'py>,
    prefix: String,
    y: PyReadonlyArray1<'py, f64>,
    n_samples: usize,
    row_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    row_mean: PyReadonlyArray1<'py, f32>,
    row_inv_sd: PyReadonlyArray1<'py, f32>,
    sample_indices: PyReadonlyArray1<'py, i64>,
    x: Option<PyReadonlyArray2<'py, f64>>,
    max_iter: usize,
    elbo_tol: f64,
    beta_tol: f64,
    r2: f64,
    df0_e: f64,
    prior_ss_e: Option<f64>,
    pi: Option<PyReadonlyArray1<'py, f64>>,
    gamma: Option<PyReadonlyArray1<'py, f64>>,
    df0_lambda: f64,
    s0_lambda2: Option<f64>,
    hyperparam_update: &str,
    threads: usize,
    block_rows: Option<usize>,
    mmap_window_mb: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    if n_samples == 0 {
        return Err(PyValueError::new_err("BayesR VI n_samples must be > 0"));
    }
    validate_pyo3_tolerances(elbo_tol, beta_tol)?;
    let parsed_hyper =
        HyperparameterUpdate::parse(hyperparam_update).map_err(PyValueError::new_err)?;
    let row_indices_raw = row_indices.as_slice()?.to_vec();
    let p = row_indices_raw.len();
    if p == 0 {
        return Err(PyValueError::new_err(
            "BayesR VI row_indices must not be empty",
        ));
    }
    let row_flip_vec: Vec<bool> = row_flip.as_array().iter().copied().collect();
    let row_maf_vec: Vec<f32> = row_maf.as_array().iter().copied().collect();
    let row_mean_vec: Vec<f32> = row_mean.as_array().iter().copied().collect();
    let row_inv_sd_vec: Vec<f32> = row_inv_sd.as_array().iter().copied().collect();
    if row_flip_vec.len() != p
        || row_maf_vec.len() != p
        || row_mean_vec.len() != p
        || row_inv_sd_vec.len() != p
    {
        return Err(PyValueError::new_err(
            "BayesR VI stream row metadata must match row_indices",
        ));
    }
    let y_vec = if let Ok(slice) = y.as_slice() {
        slice.to_vec()
    } else {
        array1_to_vec(&y)
    };
    let sample_idx =
        parse_index_vec_i64_value_error(sample_indices.as_slice()?, n_samples, "sample_indices")?;
    if sample_idx.len() != y_vec.len() {
        return Err(PyValueError::new_err(
            "BayesR VI sample_indices length must match len(y)",
        ));
    }
    let (x_vec, q) = parse_covariates(x.as_ref(), y_vec.len())?;
    let pi_arr = parse_prior_array(pi.as_ref(), BAYESR_VI_DEFAULT_PI, "pi")?;
    let gamma_arr = parse_prior_array(gamma.as_ref(), BAYESR_VI_DEFAULT_GAMMA, "gamma")?;
    validate_bayesr_vi_prior(&pi_arr, &gamma_arr).map_err(PyValueError::new_err)?;
    let config = BayesRViConfig {
        max_iter,
        elbo_abs_tol: elbo_tol,
        elbo_rel_tol: (elbo_tol * 1e-2).max(1e-10),
        beta_tol,
        r2,
        df0_e,
        prior_ss_e,
        pi_init: pi_arr,
        gamma: gamma_arr,
        df0_lambda,
        s0_lambda2,
        hyperparam_update: parsed_hyper,
        ..BayesRViConfig::default()
    };
    let pool_owned = get_cached_pool(threads)?;
    let pool = pool_owned.as_ref();
    let result = py.detach(|| {
        bayesr_vi_stream_bed_core_impl(
            &prefix,
            &y_vec,
            n_samples,
            row_indices_raw.as_slice(),
            &row_flip_vec,
            &row_mean_vec,
            &row_inv_sd_vec,
            &sample_idx,
            &x_vec,
            q,
            &config,
            block_rows,
            mmap_window_mb,
            pool,
        )
    });
    match result {
        Ok(res) => bayesr_vi_result_to_pydict(py, res),
        Err(err) => Err(PyValueError::new_err(err)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand_distr::{ChiSquared, Gamma, StandardNormal};

    fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let ma = a.iter().sum::<f64>() / n;
        let mb = b.iter().sum::<f64>() / n;
        let mut num = 0.0_f64;
        let mut da = 0.0_f64;
        let mut db = 0.0_f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let xa = av - ma;
            let xb = bv - mb;
            num += xa * xb;
            da += xa * xa;
            db += xb * xb;
        }
        if da <= 0.0 || db <= 0.0 {
            0.0
        } else {
            num / (da * db).sqrt()
        }
    }

    fn rmse(a: &[f64], b: &[f64]) -> f64 {
        let mse = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            / (a.len() as f64);
        mse.sqrt()
    }

    fn predict_gebv(m: &[f32], n: usize, p: usize, beta: &[f64]) -> Vec<f64> {
        let mut g = vec![0.0_f64; n];
        for j in 0..p {
            let bj = beta[j];
            if bj != 0.0 {
                let row = &m[j * n..(j + 1) * n];
                for i in 0..n {
                    g[i] += (row[i] as f64) * bj;
                }
            }
        }
        g
    }

    fn standardize_rows_in_place(m: &mut [f32], n: usize, p: usize) {
        for j in 0..p {
            let row = &mut m[j * n..(j + 1) * n];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
            let var = row
                .iter()
                .map(|&v| {
                    let d = (v as f64) - mean;
                    d * d
                })
                .sum::<f64>()
                / (n as f64);
            let inv_sd = if var > 1e-12 { 1.0 / var.sqrt() } else { 0.0 };
            for v in row.iter_mut() {
                *v = (((*v as f64) - mean) * inv_sd) as f32;
            }
        }
    }

    /// Reference Gibbs sampler matching `src/stats/bayesr.rs` (kept in test
    /// scope so `src/stats/bayesr.rs` remains completely untouched).
    struct ReferenceGibbsResult {
        beta: Vec<f64>,
        alpha: Vec<f64>,
        varbeta: Vec<f64>,
        second_moment: Vec<f64>,
        pip: Vec<f64>,
        component_prob: Vec<f64>,
        pi: [f64; 4],
        sigma_lambda2: f64,
        vare: f64,
        h2_mean: f64,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_reference_gibbs(
        m: &[f32],
        y: &[f64],
        x: &[f64],
        q: usize,
        n_iter: usize,
        burnin: usize,
        r2: f64,
        df0_e: f64,
        pi_init: [f64; 4],
        gamma: [f64; 4],
        df0_lambda: f64,
        s0_lambda2_opt: Option<f64>,
        seed: u64,
    ) -> ReferenceGibbsResult {
        let n = y.len();
        let p = m.len() / n;
        let fixed = BayesFixedEffectBackend::new(x, n, q).unwrap();
        let fixed_init = fixed.initial_state(y).unwrap();
        let prior_cal =
            BayesPriorCalibration::from_fixed_init(&fixed_init, r2, df0_e, None).unwrap();
        let mut backend = DenseBayesBackend::new(m, n, p).unwrap();
        let (x2, _mean_x, msx) = marker_sufficient_stats(&mut backend, n, p).unwrap();
        let scale_cal = resolve_bayesr_vi_scale(
            &prior_cal,
            msx,
            r2,
            &pi_init,
            &gamma,
            df0_lambda,
            s0_lambda2_opt,
        )
        .unwrap();

        let mut rng = StdRng::seed_from_u64(seed);
        let mut alpha = fixed_init.alpha;
        let mut residual = fixed_init.residual;
        let x2_x = fixed.x2_x();
        let mut beta = vec![0.0_f64; p];
        let mut comp = vec![0usize; p];
        let mut pi = pi_init;
        let mut sigma_lambda2 = scale_cal.initial_sigma_lambda2;
        let mut var_e = prior_cal.initial_var_e;
        let prior_ss_e = prior_cal.prior_ss_e;
        let chi_e = ChiSquared::new(n as f64 + df0_e).unwrap();

        let mut alpha_sum = vec![0.0_f64; q];
        let mut beta_sum = vec![0.0_f64; p];
        let mut beta_sq_sum = vec![0.0_f64; p];
        let mut pip_sum = vec![0.0_f64; p];
        let mut comp_prob_sum = vec![0.0_f64; p * 4];
        let mut pi_sum = [0.0_f64; 4];
        let mut sl2_sum = 0.0_f64;
        let mut ve_sum = 0.0_f64;
        let mut h2_sum = 0.0_f64;
        let mut kept = 0usize;

        for iter in 0..n_iter {
            let inv_var_e = 1.0 / var_e;
            // Sample fixed effects
            for k in 0..q {
                let mut dot = 0.0_f64;
                for i in 0..n {
                    dot += x[i * q + k] * residual[i];
                }
                let old_a = alpha[k];
                let rhs = (dot + x2_x[k] * old_a) * inv_var_e;
                let prec = x2_x[k] * inv_var_e + INV_VAR_B_FIXED;
                let z: f64 = rng.sample(StandardNormal);
                let new_a = rhs / prec + (1.0 / prec).sqrt() * z;
                let delta = old_a - new_a;
                for i in 0..n {
                    residual[i] += delta * x[i * q + k];
                }
                alpha[k] = new_a;
            }

            let mut log_pi = [0.0_f64; 4];
            let mut tau2 = [0.0_f64; 4];
            for k in 0..4 {
                log_pi[k] = pi[k].ln();
                tau2[k] = gamma[k] * sigma_lambda2;
            }

            let retain = iter >= burnin;
            for j in 0..p {
                let row = &m[j * n..(j + 1) * n];
                let old_b = beta[j];
                let d_j = x2[j];
                let u = dot_f64_f32(&residual, row) + old_b * d_j;
                // Independently compute Gibbs 4-component conditional posterior
                // without sharing `update_single_marker_variational`.
                let mut log_w = [0.0_f64; 4];
                let mut mu_j = [0.0_f64; 4];
                let mut s2_j = [0.0_f64; 4];
                log_w[0] = log_pi[0];
                for k in 1..4 {
                    let prec = d_j * inv_var_e + 1.0 / tau2[k];
                    let s2 = 1.0 / prec;
                    let mu = s2 * u * inv_var_e;
                    s2_j[k] = s2;
                    mu_j[k] = mu;
                    log_w[k] = log_pi[k] + 0.5 * (s2 / tau2[k]).ln() + 0.5 * mu * mu / s2;
                }
                let max_lw = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut phi_j = [0.0_f64; 4];
                let mut w_sum = 0.0_f64;
                for k in 0..4 {
                    phi_j[k] = (log_w[k] - max_lw).exp();
                    w_sum += phi_j[k];
                }
                for v in &mut phi_j {
                    *v /= w_sum;
                }
                let draw = rng.random::<f64>();
                let mut cum = 0.0;
                let mut sel = 3usize;
                for (k, &pk) in phi_j.iter().enumerate() {
                    cum += pk;
                    if draw < cum {
                        sel = k;
                        break;
                    }
                }
                comp[j] = sel;
                let new_b = if sel == 0 {
                    0.0
                } else {
                    let z: f64 = rng.sample(StandardNormal);
                    mu_j[sel] + s2_j[sel].sqrt() * z
                };
                let delta = old_b - new_b;
                if delta != 0.0 {
                    axpy_f64_f32(delta, row, &mut residual);
                }
                beta[j] = new_b;
                if retain {
                    beta_sum[j] += new_b;
                    beta_sq_sum[j] += new_b * new_b;
                    pip_sum[j] += 1.0 - phi_j[0];
                    for k in 0..4 {
                        comp_prob_sum[j * 4 + k] += phi_j[k];
                    }
                }
            }

            let mut active = 0usize;
            let mut scaled_ss = 0.0_f64;
            let mut counts = [0usize; 4];
            for j in 0..p {
                let c = comp[j];
                counts[c] += 1;
                if c > 0 {
                    active += 1;
                    scaled_ss += beta[j] * beta[j] / gamma[c];
                }
            }
            let chi_l = ChiSquared::new(df0_lambda + active as f64).unwrap();
            sigma_lambda2 = (df0_lambda * scale_cal.s0_lambda2 + scaled_ss) / rng.sample(chi_l);

            let mut d_sum = 0.0_f64;
            let mut d_draws = [0.0_f64; 4];
            for k in 0..4 {
                let g = Gamma::new(1.0 + counts[k] as f64, 1.0).unwrap();
                d_draws[k] = rng.sample(g);
                d_sum += d_draws[k];
            }
            for k in 0..4 {
                pi[k] = d_draws[k] / d_sum;
            }

            var_e = (ddot_f64(&residual, &residual) + prior_ss_e) / rng.sample(chi_e);

            if retain {
                kept += 1;
                for k in 0..q {
                    alpha_sum[k] += alpha[k];
                }
                for k in 0..4 {
                    pi_sum[k] += pi[k];
                }
                sl2_sum += sigma_lambda2;
                ve_sum += var_e;
                let vg = genetic_variance_from_residual(y, &residual, x, &alpha, n, q);
                h2_sum += vg / (vg + var_e);
            }
        }

        let inv_k = 1.0 / (kept as f64);
        let beta_mean: Vec<f64> = beta_sum.iter().map(|v| v * inv_k).collect();
        let alpha_mean: Vec<f64> = alpha_sum.iter().map(|v| v * inv_k).collect();
        let second_moment: Vec<f64> = beta_sq_sum.iter().map(|v| v * inv_k).collect();
        let varbeta: Vec<f64> = beta_mean
            .iter()
            .zip(second_moment.iter())
            .map(|(b, m2)| (m2 - b * b).max(0.0))
            .collect();
        ReferenceGibbsResult {
            beta: beta_mean,
            alpha: alpha_mean,
            varbeta,
            second_moment,
            pip: pip_sum.iter().map(|v| v * inv_k).collect(),
            component_prob: comp_prob_sum.iter().map(|v| v * inv_k).collect(),
            pi: [
                pi_sum[0] * inv_k,
                pi_sum[1] * inv_k,
                pi_sum[2] * inv_k,
                pi_sum[3] * inv_k,
            ],
            sigma_lambda2: sl2_sum * inv_k,
            vare: ve_sum * inv_k,
            h2_mean: h2_sum * inv_k,
        }
    }

    // -------------------------------------------------------------------------
    // Test 1: Single-SNP analytic posterior (exact closed-form verification)
    // -------------------------------------------------------------------------
    #[test]
    fn test_1_single_snp_analytic_posterior_and_elbo() {
        let n = 80usize;
        let mut rng = StdRng::seed_from_u64(101);
        let mut m = vec![0.0_f32; n];
        for v in &mut m {
            *v = rng.sample::<f64, _>(StandardNormal) as f32;
        }
        // Center m so intercept is orthogonal to marker.
        let mean_m = m.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
        for v in &mut m {
            *v = ((*v as f64) - mean_m) as f32;
        }
        let d: f64 = m.iter().map(|&v| (v as f64).powi(2)).sum();
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            y[i] = 0.65 * (m[i] as f64) + 0.5 * rng.sample::<f64, _>(StandardNormal);
        }
        // Center y and fix alpha = 0 so single-SNP closed form is exact.
        let mean_y = y.iter().sum::<f64>() / (n as f64);
        for v in &mut y {
            *v -= mean_y;
        }
        let x = vec![1.0_f64; n];
        let pi = [0.7, 0.15, 0.10, 0.05];
        let gamma = [0.0, 0.01, 0.1, 1.0];
        let sigma_e2 = 0.4;
        let sigma_lambda2 = 0.8;

        let config = BayesRViConfig {
            max_iter: 20,
            elbo_abs_tol: 1e-13,
            elbo_rel_tol: 1e-13,
            beta_tol: 1e-13,
            pi_init: pi,
            gamma,
            s0_lambda2: Some(sigma_lambda2),
            initial_sigma_e2: Some(sigma_e2),
            initial_sigma_lambda2: Some(sigma_lambda2),
            update_pi: false,
            update_sigma_e2: false,
            update_sigma_lambda2: false,
            update_fixed_effects: false,
            ..BayesRViConfig::default()
        };
        let res = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &config)
            .expect("single-SNP VI should succeed");

        // Analytic posterior for single SNP with fixed hyperparameters:
        let u: f64 = m
            .iter()
            .zip(y.iter())
            .map(|(&mv, &yv)| (mv as f64) * yv)
            .sum();
        let mut log_w = [0.0_f64; 4];
        let mut exact_mu = [0.0_f64; 4];
        let mut exact_s2 = [0.0_f64; 4];
        log_w[0] = pi[0].ln();
        for k in 1..4 {
            let tk2 = gamma[k] * sigma_lambda2;
            exact_s2[k] = 1.0 / (d / sigma_e2 + 1.0 / tk2);
            exact_mu[k] = exact_s2[k] * u / sigma_e2;
            log_w[k] = pi[k].ln() - 0.5 * (1.0 + tk2 * d / sigma_e2).ln()
                + tk2 * u * u / (2.0 * sigma_e2 * (sigma_e2 + tk2 * d));
        }
        let max_lw = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut exact_phi = [0.0_f64; 4];
        let mut z_norm = 0.0_f64;
        for k in 0..4 {
            exact_phi[k] = (log_w[k] - max_lw).exp();
            z_norm += exact_phi[k];
        }
        for v in &mut exact_phi {
            *v /= z_norm;
        }
        let exact_beta: f64 = (1..4).map(|k| exact_phi[k] * exact_mu[k]).sum();
        let exact_m2: f64 = (1..4)
            .map(|k| exact_phi[k] * (exact_mu[k].powi(2) + exact_s2[k]))
            .sum();

        // For a single SNP, ELBO equals the exact marginal log-likelihood log p(y)!
        let yty: f64 = y.iter().map(|v| v * v).sum();
        let exact_log_py = -0.5 * (n as f64) * (2.0 * PI * sigma_e2).ln() - yty / (2.0 * sigma_e2)
            + max_lw
            + z_norm.ln();

        assert!(res.converged);
        assert_eq!(res.cond_mean[0], 0.0, "spike conditional mean must be 0");
        assert_eq!(res.cond_var[0], 0.0, "spike conditional var must be 0");
        for k in 0..4 {
            assert!((res.component_prob[k] - exact_phi[k]).abs() < 1e-12);
            assert!((res.cond_mean[k] - exact_mu[k]).abs() < 1e-12);
            assert!((res.cond_var[k] - exact_s2[k]).abs() < 1e-12);
        }
        assert!((res.beta[0] - exact_beta).abs() < 1e-12);
        assert!((res.second_moment[0] - exact_m2).abs() < 1e-12);
        assert!(
            (res.elbo - exact_log_py).abs() < 1e-10,
            "single-SNP ELBO ({}) must equal exact log p(y) ({})",
            res.elbo,
            exact_log_py
        );
    }

    // -------------------------------------------------------------------------
    // Test 2: Orthogonal SNPs analytic posterior (mean-field is exact)
    // -------------------------------------------------------------------------
    #[test]
    fn test_2_orthogonal_snps_exact_posterior() {
        // Construct n = 16 Hadamard-like orthogonal centered markers (p = 4).
        let n = 16usize;
        let p = 4usize;
        let mut m = vec![0.0_f32; p * n];
        for i in 0..n {
            m[0 * n + i] = if (i & 1) == 0 { 1.0 } else { -1.0 };
            m[1 * n + i] = if ((i >> 1) & 1) == 0 { 1.0 } else { -1.0 };
            m[2 * n + i] = if ((i >> 2) & 1) == 0 { 1.0 } else { -1.0 };
            m[3 * n + i] = if ((i >> 3) & 1) == 0 { 1.0 } else { -1.0 };
        }
        let beta_true = [1.2, 0.0, -0.5, 0.0];
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut val = 0.0;
            for j in 0..p {
                val += (m[j * n + i] as f64) * beta_true[j];
            }
            // Add orthogonal residual noise component (Walsh function 0b1111)
            let noise_sign = if (i.count_ones() % 2) == 0 { 1.0 } else { -1.0 };
            y[i] = val + 0.3 * noise_sign;
        }
        let x = vec![1.0_f64; n];
        let pi = [0.75, 0.10, 0.10, 0.05];
        let gamma = [0.0, 0.01, 0.1, 1.0];
        let sigma_e2 = 0.25;
        let sigma_lambda2 = 1.0;

        let config = BayesRViConfig {
            max_iter: 50,
            elbo_abs_tol: 1e-13,
            elbo_rel_tol: 1e-13,
            beta_tol: 1e-13,
            pi_init: pi,
            gamma,
            s0_lambda2: Some(sigma_lambda2),
            initial_sigma_e2: Some(sigma_e2),
            initial_sigma_lambda2: Some(sigma_lambda2),
            update_pi: false,
            update_sigma_e2: false,
            update_sigma_lambda2: false,
            update_fixed_effects: false,
            ..BayesRViConfig::default()
        };
        let res = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &config)
            .expect("orthogonal SNPs VI should succeed");
        assert!(res.converged);
        // Should converge in 2 iterations (1st updates all SNPs to exact posterior, 2nd confirms).
        assert!(res.actual_iterations <= 3);

        // Verify each SNP matches its independent closed-form posterior.
        let log_pi = pi.map(f64::ln);
        let tau2 = gamma.map(|g| g * sigma_lambda2);
        let d = n as f64;
        for j in 0..p {
            let u: f64 = (0..n).map(|i| (m[j * n + i] as f64) * y[i]).sum();
            let (ephi, emu, es2, ebeta, em2) =
                update_single_marker_variational(&log_pi, &tau2, u, d, sigma_e2).unwrap();
            assert!((res.beta[j] - ebeta).abs() < 1e-12);
            assert!((res.second_moment[j] - em2).abs() < 1e-12);
            for k in 0..4 {
                assert!((res.component_prob[j * 4 + k] - ephi[k]).abs() < 1e-12);
                assert!((res.cond_mean[j * 4 + k] - emu[k]).abs() < 1e-12);
                assert!((res.cond_var[j * 4 + k] - es2[k]).abs() < 1e-12);
            }
        }
        assert!(res.pip[0] > 0.99 && res.pip[2] > 0.95);
        assert!(res.pip[1] < 0.25 && res.pip[3] < 0.25);
    }

    // -------------------------------------------------------------------------
    // Test 3: Identical / perfectly duplicated SNPs
    // -------------------------------------------------------------------------
    #[test]
    fn test_3_identical_duplicated_snps() {
        let n = 120usize;
        let p = 6usize; // SNPs 0 and 1 are identical copies of the causal variant; 2..5 are null.
        let mut rng = StdRng::seed_from_u64(303);
        let mut m = vec![0.0_f32; p * n];
        for i in 0..n {
            let g0 = rng.sample::<f64, _>(StandardNormal) as f32;
            m[0 * n + i] = g0;
            m[1 * n + i] = g0; // exact duplicate
            for j in 2..p {
                m[j * n + i] = rng.sample::<f64, _>(StandardNormal) as f32;
            }
        }
        standardize_rows_in_place(&mut m, n, p);
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            y[i] = 1.0 * (m[0 * n + i] as f64) + 0.5 * rng.sample::<f64, _>(StandardNormal);
        }
        let x = vec![1.0_f64; n];

        let cfg_fwd = BayesRViConfig {
            max_iter: 300,
            scan_order: ScanOrder::Forward,
            ..BayesRViConfig::default()
        };
        let cfg_rev = BayesRViConfig {
            max_iter: 300,
            scan_order: ScanOrder::Reverse,
            ..BayesRViConfig::default()
        };
        let res_fwd = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_fwd)
            .expect("duplicated SNPs forward VI");
        let res_rev = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_rev)
            .expect("duplicated SNPs reverse VI");

        assert!(res_fwd.converged && res_rev.converged);
        // Combined effect beta[0] + beta[1] recovers the true signal (~1.0), regardless of scan order!
        let sum_fwd = res_fwd.beta[0] + res_fwd.beta[1];
        let sum_rev = res_rev.beta[0] + res_rev.beta[1];
        assert!(
            (sum_fwd - 1.0).abs() < 0.25,
            "forward combined beta={sum_fwd}"
        );
        assert!(
            (sum_rev - 1.0).abs() < 0.25,
            "reverse combined beta={sum_rev}"
        );
        assert!(
            (sum_fwd - sum_rev).abs() < 1e-4,
            "combined beta should be scan-order invariant: fwd={sum_fwd}, rev={sum_rev}"
        );
        // Regional inclusion probability 1 - (1 - pip0)(1 - pip1) is ~1.0.
        let reg_inc_fwd = 1.0 - (1.0 - res_fwd.pip[0]) * (1.0 - res_fwd.pip[1]);
        let reg_inc_rev = 1.0 - (1.0 - res_rev.pip[0]) * (1.0 - res_rev.pip[1]);
        assert!(reg_inc_fwd > 0.99 && reg_inc_rev > 0.99);
        assert!((res_fwd.elbo - res_rev.elbo).abs() < 1e-4);
    }

    // -------------------------------------------------------------------------
    // Test 4: Strong LD block (regional expected inclusion count vs regional
    // inclusion probability; no per-SNP PIP identity requirement with Gibbs)
    // -------------------------------------------------------------------------
    #[test]
    fn test_4_strong_ld_block_regional_metrics() {
        let n = 200usize;
        let p = 30usize; // Block 0..5 in strong LD (r ~ 0.96), 5..30 independent null SNPs.
        let mut rng = StdRng::seed_from_u64(404);
        let mut m = vec![0.0_f32; p * n];
        let z_block: Vec<f64> = (0..n).map(|_| rng.sample(StandardNormal)).collect();
        let rho = 0.96_f64;
        let noise_sd = (1.0 - rho * rho).sqrt();
        for j in 0..5 {
            for i in 0..n {
                m[j * n + i] =
                    (rho * z_block[i] + noise_sd * rng.sample::<f64, _>(StandardNormal)) as f32;
            }
        }
        for j in 5..p {
            for i in 0..n {
                m[j * n + i] = rng.sample::<f64, _>(StandardNormal) as f32;
            }
        }
        standardize_rows_in_place(&mut m, n, p);
        let mut y = vec![0.0_f64; n];
        let mut g_true = vec![0.0_f64; n];
        for i in 0..n {
            g_true[i] = 0.9 * (m[2 * n + i] as f64); // Causal SNP is index 2 inside LD block
            y[i] = g_true[i] + 0.6 * rng.sample::<f64, _>(StandardNormal);
        }
        let x = vec![1.0_f64; n];
        let cfg = BayesRViConfig {
            max_iter: 400,
            ..BayesRViConfig::default()
        };
        let vi = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg)
            .expect("LD block VI should succeed");
        assert!(vi.converged);

        let block_expected_count: f64 = vi.pip[0..5].iter().sum();
        let block_inclusion_prob: f64 = 1.0
            - vi.pip[0..5]
                .iter()
                .map(|&p| (1.0 - p).max(0.0))
                .product::<f64>();
        let null_max_pip: f64 = vi.pip[5..p].iter().copied().fold(0.0_f64, f64::max);
        let gebv_vi = predict_gebv(&m, n, p, &vi.beta);
        let r_gebv = pearson_corr(&gebv_vi, &g_true);

        assert!(
            block_inclusion_prob > 0.99,
            "LD block inclusion prob={block_inclusion_prob}"
        );
        assert!(
            block_expected_count >= 0.95 && block_expected_count <= 2.5,
            "LD block expected inclusion count={block_expected_count}"
        );
        assert!(
            null_max_pip < 0.5,
            "null SNPs outside LD block should stay low: max={null_max_pip}"
        );
        assert!(r_gebv > 0.95, "LD block GEBV corr={r_gebv}");
    }

    // -------------------------------------------------------------------------
    // Test 5: Sparse and highly polygenic genetic architectures
    // -------------------------------------------------------------------------
    #[test]
    fn test_5_sparse_and_polygenic_architectures() {
        let n = 220usize;
        let p = 60usize;
        let mut rng = StdRng::seed_from_u64(505);
        let mut m = vec![0.0_f32; p * n];
        for v in &mut m {
            *v = rng.sample::<f64, _>(StandardNormal) as f32;
        }
        standardize_rows_in_place(&mut m, n, p);
        let x = vec![1.0_f64; n];

        // 5a. Sparse: 3 large-effect causal SNPs.
        let mut beta_sparse = vec![0.0_f64; p];
        beta_sparse[3] = 0.85;
        beta_sparse[17] = -0.75;
        beta_sparse[41] = 0.70;
        let g_sparse = predict_gebv(&m, n, p, &beta_sparse);
        let y_sparse: Vec<f64> = g_sparse
            .iter()
            .map(|&g| g + 0.6 * rng.sample::<f64, _>(StandardNormal))
            .collect();
        let res_sparse = bayesr_vi_dense_dispatch(
            BayesRSolver::Vi,
            &m,
            &y_sparse,
            &x,
            1,
            &BayesRViConfig::default(),
        )
        .expect("sparse VI");
        assert!(res_sparse.converged);
        assert!(res_sparse.pip[3] > 0.95 && res_sparse.pip[17] > 0.95 && res_sparse.pip[41] > 0.95);
        let r_sparse = pearson_corr(&predict_gebv(&m, n, p, &res_sparse.beta), &g_sparse);
        assert!(r_sparse > 0.95, "sparse GEBV corr={r_sparse}");

        // 5b. Polygenic: 30 small-effect causal SNPs.
        let mut beta_poly = vec![0.0_f64; p];
        for j in 0..30 {
            beta_poly[j] = 0.18 * rng.sample::<f64, _>(StandardNormal);
        }
        let g_poly = predict_gebv(&m, n, p, &beta_poly);
        let var_g_poly = g_poly.iter().map(|v| v * v).sum::<f64>() / (n as f64);
        let noise_sd = (var_g_poly * 0.5).sqrt(); // h2 ~ 0.67
        let y_poly: Vec<f64> = g_poly
            .iter()
            .map(|&g| g + noise_sd * rng.sample::<f64, _>(StandardNormal))
            .collect();
        let res_poly = bayesr_vi_dense_dispatch(
            BayesRSolver::Vi,
            &m,
            &y_poly,
            &x,
            1,
            &BayesRViConfig::default(),
        )
        .expect("polygenic VI");
        assert!(res_poly.converged);
        let r_poly = pearson_corr(&predict_gebv(&m, n, p, &res_poly.beta), &g_poly);
        assert!(r_poly > 0.75, "polygenic GEBV corr={r_poly}");
        // Polygenic architecture should assign more non-spike mass than sparse.
        assert!(
            res_poly.pi[0] < res_sparse.pi[0] + 0.15,
            "polygenic pi0={} vs sparse pi0={}",
            res_poly.pi[0],
            res_sparse.pi[0]
        );
    }

    // -------------------------------------------------------------------------
    // Test 6: Varying MAF, h2, missingness, and Packed 2-bit == Dense parity
    // -------------------------------------------------------------------------
    #[test]
    fn test_6_maf_h2_missingness_and_packed_2bit_parity() {
        let n_total = 120usize;
        let p = 32usize;
        let bps = n_total.div_ceil(4);
        let mut packed = vec![0u8; p * bps];
        let mut rng = StdRng::seed_from_u64(606);
        let mafs = [0.05, 0.15, 0.30, 0.45];
        let miss_rates = [0.0, 0.05, 0.15];

        for j in 0..p {
            let maf = mafs[j % mafs.len()];
            let miss = miss_rates[j % miss_rates.len()];
            for i in 0..n_total {
                let code: u8 = if rng.random::<f64>() < miss {
                    1 // missing
                } else {
                    let a1 = (rng.random::<f64>() < maf) as u8;
                    let a2 = (rng.random::<f64>() < maf) as u8;
                    match a1 + a2 {
                        0 => 0,
                        1 => 2,
                        _ => 3,
                    }
                };
                packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
            }
        }
        let row_flip: Vec<bool> = (0..p).map(|j| j % 3 == 1).collect();
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        let mut m_dense = vec![0.0_f32; p * n_total];
        for j in 0..p {
            let flip = row_flip[j];
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for i in 0..n_total {
                let code = (packed[j * bps + (i >> 2)] >> ((i & 3) << 1)) & 3;
                let g = match (code, flip) {
                    (0, false) => Some(0.0),
                    (0, true) => Some(2.0),
                    (2, _) => Some(1.0),
                    (3, false) => Some(2.0),
                    (3, true) => Some(0.0),
                    _ => None,
                };
                if let Some(v) = g {
                    sum += v;
                    cnt += 1;
                }
            }
            let mean = sum / (cnt.max(1) as f64);
            let mut ss = 0.0_f64;
            for i in 0..n_total {
                let code = (packed[j * bps + (i >> 2)] >> ((i & 3) << 1)) & 3;
                let g = match (code, flip) {
                    (0, false) => Some(0.0),
                    (0, true) => Some(2.0),
                    (2, _) => Some(1.0),
                    (3, false) => Some(2.0),
                    (3, true) => Some(0.0),
                    _ => None,
                };
                if let Some(v) = g {
                    ss += (v - mean).powi(2);
                }
            }
            let var = ss / (n_total as f64);
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
            let lut = crate::bayes::bayes_2bit_value_lut(flip, row_mean[j], row_inv_sd[j]);
            for i in 0..n_total {
                let code = ((packed[j * bps + (i >> 2)] >> ((i & 3) << 1)) & 3) as usize;
                m_dense[j * n_total + i] = lut[code];
            }
        }

        let x = vec![1.0_f64; n_total];
        let sample_idx: Vec<usize> = (0..n_total).collect();

        // Sweep low (0.2) and high (0.8) heritability regimes + verify packed == dense.
        let mut h2_estimates = Vec::new();
        for &target_h2 in &[0.2_f64, 0.8_f64] {
            let mut y = vec![0.0_f64; n_total];
            let mut g_vec = vec![0.0_f64; n_total];
            for i in 0..n_total {
                g_vec[i] = 0.6 * (m_dense[1 * n_total + i] as f64)
                    - 0.5 * (m_dense[7 * n_total + i] as f64)
                    + 0.4 * (m_dense[15 * n_total + i] as f64);
            }
            let vg = g_vec.iter().map(|v| v * v).sum::<f64>() / (n_total as f64);
            let ve = vg * (1.0 - target_h2) / target_h2;
            for i in 0..n_total {
                y[i] = 0.5 + g_vec[i] + ve.sqrt() * rng.sample::<f64, _>(StandardNormal);
            }

            let cfg = BayesRViConfig {
                max_iter: 300,
                ..BayesRViConfig::default()
            };
            let dense_res = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m_dense, &y, &x, 1, &cfg)
                .expect("dense VI");

            // Force streaming packed 2-bit path (block_rows = Some(8) < p = 32).
            let mut src = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut packed_backend = PackedBayesBackend::new(
                &mut src,
                n_total,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &sample_idx,
                Some(8),
                None,
            )
            .expect("packed backend");
            let packed_res = bayesr_vi_core_impl(&mut packed_backend, None, &y, &x, 1, &cfg)
                .expect("packed 2-bit VI");

            let max_beta_diff = dense_res
                .beta
                .iter()
                .zip(packed_res.beta.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_beta_diff < 1e-10,
                "packed 2-bit vs dense beta mismatch: {max_beta_diff}"
            );
            assert!(
                (dense_res.elbo - packed_res.elbo).abs() < 1e-9,
                "packed 2-bit vs dense ELBO mismatch: {} vs {}",
                dense_res.elbo,
                packed_res.elbo
            );
            h2_estimates.push(dense_res.h2_mean);
        }
        assert!(
            h2_estimates[1] > h2_estimates[0] + 0.25,
            "high-h2 estimate ({}) should clearly exceed low-h2 estimate ({})",
            h2_estimates[1],
            h2_estimates[0]
        );
    }

    // -------------------------------------------------------------------------
    // Test 7: Varying initializations, scan orders, MAP vs ML, and solver dispatch
    // -------------------------------------------------------------------------
    #[test]
    fn test_7_initializations_scan_orders_ml_and_solver_dispatch() {
        let n = 150usize;
        let p = 25usize;
        let mut rng = StdRng::seed_from_u64(707);
        let mut m = vec![0.0_f32; p * n];
        for v in &mut m {
            *v = rng.sample::<f64, _>(StandardNormal) as f32;
        }
        standardize_rows_in_place(&mut m, n, p);
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            y[i] = 1.5 + 0.8 * (m[2 * n + i] as f64) - 0.6 * (m[11 * n + i] as f64)
                + 0.5 * rng.sample::<f64, _>(StandardNormal);
        }
        let x = vec![1.0_f64; n];

        // Dispatch checks
        assert!(bayesr_vi_dense_dispatch(
            BayesRSolver::ActiveVi,
            &m,
            &y,
            &x,
            1,
            &BayesRViConfig::default()
        )
        .is_err());
        assert!(bayesr_vi_dense_dispatch(
            BayesRSolver::Gibbs,
            &m,
            &y,
            &x,
            1,
            &BayesRViConfig::default()
        )
        .is_err());

        // Scan orders: Forward, Reverse, Permuted(99)
        let r_fwd = bayesr_vi_dense_dispatch(
            BayesRSolver::Vi,
            &m,
            &y,
            &x,
            1,
            &BayesRViConfig {
                scan_order: ScanOrder::Forward,
                ..BayesRViConfig::default()
            },
        )
        .expect("forward");
        let r_rev = bayesr_vi_dense_dispatch(
            BayesRSolver::Vi,
            &m,
            &y,
            &x,
            1,
            &BayesRViConfig {
                scan_order: ScanOrder::Reverse,
                ..BayesRViConfig::default()
            },
        )
        .expect("reverse");
        let r_perm = bayesr_vi_dense_dispatch(
            BayesRSolver::Vi,
            &m,
            &y,
            &x,
            1,
            &BayesRViConfig {
                scan_order: ScanOrder::Permuted(99),
                ..BayesRViConfig::default()
            },
        )
        .expect("permuted");
        assert!(r_fwd.converged && r_rev.converged && r_perm.converged);
        assert!(pearson_corr(&r_fwd.beta, &r_rev.beta) > 0.9999);
        assert!(pearson_corr(&r_fwd.beta, &r_perm.beta) > 0.9999);

        // Different initializations (sigma_e2, sigma_lambda2, pi_init)
        let r_alt_init = bayesr_vi_dense_dispatch(
            BayesRSolver::Vi,
            &m,
            &y,
            &x,
            1,
            &BayesRViConfig {
                pi_init: [0.60, 0.20, 0.10, 0.10],
                initial_sigma_e2: Some(2.0),
                initial_sigma_lambda2: Some(0.05),
                ..BayesRViConfig::default()
            },
        )
        .expect("alt init");
        assert!(r_alt_init.converged);
        assert!(pearson_corr(&r_fwd.beta, &r_alt_init.beta) > 0.999);

        // ML mode also strictly monotone and accurate
        let r_ml = bayesr_vi_dense_dispatch(
            BayesRSolver::Vi,
            &m,
            &y,
            &x,
            1,
            &BayesRViConfig {
                hyperparam_update: HyperparameterUpdate::Ml,
                ..BayesRViConfig::default()
            },
        )
        .expect("ML mode");
        assert!(r_ml.converged);
        assert!(r_ml.pip[2] > 0.95 && r_ml.pip[11] > 0.95);
    }

    // -------------------------------------------------------------------------
    // Test 8: Quantitative comparison against well-converged Gibbs
    // -------------------------------------------------------------------------
    #[test]
    fn test_8_quantitative_comparison_against_converged_gibbs() {
        let n_train = 240usize;
        let n_test = 120usize;
        let n_total = n_train + n_test;
        let p = 50usize;
        let mut rng = StdRng::seed_from_u64(808);
        let mut m_all = vec![0.0_f32; p * n_total];
        for v in &mut m_all {
            *v = rng.sample::<f64, _>(StandardNormal) as f32;
        }
        // Introduce moderate local LD on a few pairs so this tests realistic markers.
        for i in 0..n_total {
            m_all[1 * n_total + i] = 0.5 * m_all[0 * n_total + i] + 0.866 * m_all[1 * n_total + i];
        }
        standardize_rows_in_place(&mut m_all, n_total, p);

        let mut beta_true = vec![0.0_f64; p];
        beta_true[0] = 0.70;
        beta_true[8] = -0.60;
        beta_true[19] = 0.45;
        beta_true[33] = -0.35;
        beta_true[44] = 0.25;

        let g_all = predict_gebv(&m_all, n_total, p, &beta_true);
        let vg_all = g_all.iter().map(|v| v * v).sum::<f64>() / (n_total as f64);
        let sigma_e_true = (vg_all * 0.5).sqrt(); // true h2 ~ 0.67
        let y_all: Vec<f64> = g_all
            .iter()
            .map(|&g| 2.0 + g + sigma_e_true * rng.sample::<f64, _>(StandardNormal))
            .collect();

        // Split into train / test
        let mut m_train = vec![0.0_f32; p * n_train];
        let mut m_test = vec![0.0_f32; p * n_test];
        for j in 0..p {
            m_train[j * n_train..(j + 1) * n_train]
                .copy_from_slice(&m_all[j * n_total..j * n_total + n_train]);
            m_test[j * n_test..(j + 1) * n_test]
                .copy_from_slice(&m_all[j * n_total + n_train..(j + 1) * n_total]);
        }
        let y_train = &y_all[..n_train];
        let g_test_true = &g_all[n_train..];
        let y_test = &y_all[n_train..];
        let x_train = vec![1.0_f64; n_train];

        let vi = bayesr_vi_dense_dispatch(
            BayesRSolver::Vi,
            &m_train,
            y_train,
            &x_train,
            1,
            &BayesRViConfig {
                max_iter: 500,
                ..BayesRViConfig::default()
            },
        )
        .expect("VI should converge");

        let gibbs = run_reference_gibbs(
            &m_train,
            y_train,
            &x_train,
            1,
            6000,
            2000,
            0.5,
            5.0,
            BAYESR_VI_DEFAULT_PI,
            BAYESR_VI_DEFAULT_GAMMA,
            4.0,
            None,
            8080,
        );

        let gebv_vi = predict_gebv(&m_test, n_test, p, &vi.beta);
        let gebv_gibbs = predict_gebv(&m_test, n_test, p, &gibbs.beta);
        let pred_vi: Vec<f64> = gebv_vi.iter().map(|&g| g + vi.alpha[0]).collect();
        let pred_gibbs: Vec<f64> = gebv_gibbs.iter().map(|&g| g + gibbs.alpha[0]).collect();

        let beta_corr = pearson_corr(&vi.beta, &gibbs.beta);
        let varbeta_corr = pearson_corr(&vi.varbeta, &gibbs.varbeta);
        let m2_corr = pearson_corr(&vi.second_moment, &gibbs.second_moment);
        let pip_corr = pearson_corr(&vi.pip, &gibbs.pip);
        let comp_corr = pearson_corr(&vi.component_prob, &gibbs.component_prob);
        let gebv_vi_gibbs_corr = pearson_corr(&gebv_vi, &gebv_gibbs);
        let gebv_vi_true_corr = pearson_corr(&gebv_vi, g_test_true);
        let gebv_gibbs_true_corr = pearson_corr(&gebv_gibbs, g_test_true);
        let rmse_vi = rmse(&pred_vi, y_test);
        let rmse_gibbs = rmse(&pred_gibbs, y_test);

        println!(
            "=== P0 VI vs Gibbs Quantitative Comparison ===\n\
             beta corr:           {beta_corr:.4}\n\
             varbeta corr:        {varbeta_corr:.4}\n\
             second_moment corr:  {m2_corr:.4}\n\
             PIP corr:            {pip_corr:.4}\n\
             component_prob corr: {comp_corr:.4}\n\
             GEBV(VI, Gibbs) r:   {gebv_vi_gibbs_corr:.4}\n\
             GEBV(VI, true) r:    {gebv_vi_true_corr:.4}  | GEBV(Gibbs, true) r: {gebv_gibbs_true_corr:.4}\n\
             Test RMSE (VI):      {rmse_vi:.4}  | Test RMSE (Gibbs):   {rmse_gibbs:.4}\n\
             vare (VI vs Gibbs):  {:.4} vs {:.4}\n\
             h2   (VI vs Gibbs):  {:.4} vs {:.4}\n\
             sl2  (VI vs Gibbs):  {:.4} vs {:.4}\n\
             pi   (VI):           [{:.4}, {:.4}, {:.4}, {:.4}]\n\
             pi   (Gibbs):        [{:.4}, {:.4}, {:.4}, {:.4}]\n\
             VI iters / max_drop: {} / {:.3e}",
            vi.vare,
            gibbs.vare,
            vi.h2_mean,
            gibbs.h2_mean,
            vi.sigma_lambda2,
            gibbs.sigma_lambda2,
            vi.pi[0],
            vi.pi[1],
            vi.pi[2],
            vi.pi[3],
            gibbs.pi[0],
            gibbs.pi[1],
            gibbs.pi[2],
            gibbs.pi[3],
            vi.actual_iterations,
            vi.max_elbo_drop
        );

        assert!(vi.converged);
        assert!(beta_corr > 0.98, "beta_corr={beta_corr}");
        assert!(m2_corr > 0.96, "m2_corr={m2_corr}");
        assert!(pip_corr > 0.95, "pip_corr={pip_corr}");
        assert!(comp_corr > 0.95, "comp_corr={comp_corr}");
        assert!(
            gebv_vi_gibbs_corr > 0.98,
            "gebv_vi_gibbs_corr={gebv_vi_gibbs_corr}"
        );
        assert!(
            (rmse_vi - rmse_gibbs).abs() < 0.08,
            "rmse_vi={rmse_vi}, rmse_gibbs={rmse_gibbs}"
        );
        assert!(
            (vi.vare - gibbs.vare).abs() / gibbs.vare < 0.15,
            "vare VI={} vs Gibbs={}",
            vi.vare,
            gibbs.vare
        );
        assert!(
            (vi.h2_mean - gibbs.h2_mean).abs() < 0.10,
            "h2 VI={} vs Gibbs={}",
            vi.h2_mean,
            gibbs.h2_mean
        );
        // Verify causal SNPs have high PIP in both VI and Gibbs
        for &idx in &[0usize, 8, 19, 33] {
            assert!(vi.pip[idx] > 0.85, "VI causal pip[{idx}]={}", vi.pip[idx]);
            assert!(
                gibbs.pip[idx] > 0.85,
                "Gibbs causal pip[{idx}]={}",
                gibbs.pip[idx]
            );
        }
    }

    // -------------------------------------------------------------------------
    // Test 9 (P0.1): Small-sample var_g posterior correction uses (n - 1)
    // -------------------------------------------------------------------------
    #[test]
    fn test_9_small_sample_var_g_denominator_matches_sample_variance() {
        let n = 5usize;
        let p = 8usize;
        let mut rng = StdRng::seed_from_u64(909);
        let mut m = vec![0.0_f32; p * n];
        for v in &mut m {
            *v = rng.sample::<f64, _>(StandardNormal) as f32;
        }
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            y[i] = 1.2 + 0.9 * (m[0 * n + i] as f64) - 0.7 * (m[3 * n + i] as f64)
                + 0.3 * rng.sample::<f64, _>(StandardNormal);
        }
        let x = vec![1.0_f64; n];
        let res =
            bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &BayesRViConfig::default())
                .expect("small-sample VI should succeed");

        // Independent sample variance of M * beta_mean + (1/(n-1)) * sum_j centered_ss_j * Var_q(beta_j)
        let g = predict_gebv(&m, n, p, &res.beta);
        let g_mean = g.iter().sum::<f64>() / (n as f64);
        let s2_g = g.iter().map(|&v| (v - g_mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
        let mut post_corr = 0.0_f64;
        for j in 0..p {
            let row = &m[j * n..(j + 1) * n];
            let m_mean = row.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
            let centered_ss: f64 = row.iter().map(|&v| ((v as f64) - m_mean).powi(2)).sum();
            post_corr += centered_ss * res.varbeta[j];
        }
        let expected_var_g = (s2_g + post_corr / ((n - 1) as f64)).max(0.0);
        let expected_h2 = expected_var_g / (expected_var_g + res.vare);

        assert!(
            (res.var_g - expected_var_g).abs() < 1e-12,
            "var_g={} vs expected={}",
            res.var_g,
            expected_var_g
        );
        assert!(
            (res.h2_mean - expected_h2).abs() < 1e-12,
            "h2_mean={} vs expected={}",
            res.h2_mean,
            expected_h2
        );
    }

    // -------------------------------------------------------------------------
    // Test 10 (P0.1): Streamed BED rejects n_samples mismatch even with identical row bytes
    // -------------------------------------------------------------------------
    #[test]
    fn test_10_stream_bed_rejects_mismatched_sample_count_same_row_bytes() {
        let n_true = 5usize;
        let n_wrong = 6usize; // both have div_ceil(4) == 2 bytes per SNP
        let p = 6usize;
        let bps = n_true.div_ceil(4);
        assert_eq!(bps, n_wrong.div_ceil(4));

        let mut rng = StdRng::seed_from_u64(1010);
        let mut packed = vec![0u8; p * bps];
        let mut m_dense = vec![0.0_f32; p * n_true];
        let row_flip = vec![false; p];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        for j in 0..p {
            let mut raw = vec![0.0_f64; n_true];
            for i in 0..n_true {
                let code: u8 = match (i + j) % 3 {
                    0 => 0,
                    1 => 2,
                    _ => 3,
                };
                packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                raw[i] = match code {
                    0 => 0.0,
                    2 => 1.0,
                    _ => 2.0,
                };
            }
            let mean = raw.iter().sum::<f64>() / (n_true as f64);
            let var = raw.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_true as f64);
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
            let lut = crate::bayes::bayes_2bit_value_lut(row_flip[j], row_mean[j], row_inv_sd[j]);
            for i in 0..n_true {
                let code = ((packed[j * bps + (i >> 2)] >> ((i & 3) << 1)) & 3) as usize;
                m_dense[j * n_true + i] = lut[code];
            }
        }

        let base_path =
            std::env::temp_dir().join(format!("janusx_bayesr_vi_test10_{}", std::process::id()));
        let bed_path = base_path.with_extension("bed");
        let bim_path = base_path.with_extension("bim");
        let fam_path = base_path.with_extension("fam");

        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(&bed_path, &bed_bytes).expect("write temp .bed");

        let mut bim_text = String::new();
        for j in 0..p {
            bim_text.push_str(&format!("1 rs{j} 0 {} A G\n", (j + 1) * 100));
        }
        std::fs::write(&bim_path, bim_text).expect("write temp .bim");

        let mut fam_text = String::new();
        for i in 0..n_true {
            fam_text.push_str(&format!("F{i} I{i} 0 0 1 -9\n"));
        }
        std::fs::write(&fam_path, fam_text).expect("write temp .fam");

        let y_true: Vec<f64> = (0..n_true)
            .map(|i| 0.5 + 0.8 * (m_dense[i] as f64) + 0.2 * rng.sample::<f64, _>(StandardNormal))
            .collect();
        let x_true = vec![1.0_f64; n_true];
        let row_indices: Vec<i64> = (0..p as i64).collect();
        let sample_idx_true: Vec<usize> = (0..n_true).collect();
        let cfg = BayesRViConfig::default();
        let prefix_str = base_path.to_str().expect("valid utf-8 temp path");

        let ok_res = bayesr_vi_stream_bed_core_impl(
            prefix_str,
            &y_true,
            n_true,
            &row_indices,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx_true,
            &x_true,
            1,
            &cfg,
            Some(2),
            None,
            None,
        );

        let y_wrong = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let x_wrong = vec![1.0_f64; n_wrong];
        let sample_idx_wrong: Vec<usize> = (0..n_wrong).collect();
        let err_res = bayesr_vi_stream_bed_core_impl(
            prefix_str,
            &y_wrong,
            n_wrong,
            &row_indices,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx_wrong,
            &x_wrong,
            1,
            &cfg,
            Some(2),
            None,
            None,
        );

        let _ = std::fs::remove_file(&bed_path);
        let _ = std::fs::remove_file(&bim_path);
        let _ = std::fs::remove_file(&fam_path);

        let stream_res = ok_res.expect("matching n_samples=5 streamed BED should succeed");
        let dense_res =
            bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m_dense, &y_true, &x_true, 1, &cfg)
                .expect("dense reference should succeed");
        let max_beta_diff = stream_res
            .beta
            .iter()
            .zip(dense_res.beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_beta_diff < 1e-10,
            "streamed BED vs dense beta mismatch: {max_beta_diff}"
        );

        let err_msg = err_res.expect_err("mismatched n_samples=6 on 5-sample BED must fail");
        assert!(
            err_msg.contains("sample count mismatch")
                && err_msg.contains("expected 5")
                && err_msg.contains("got 6"),
            "unexpected error message: {err_msg}"
        );
    }

    // -------------------------------------------------------------------------
    // Test 11 (P0.1): Invalid convergence and monotonicity tolerances are rejected
    // -------------------------------------------------------------------------
    #[test]
    fn test_11_rejects_invalid_convergence_and_monotonicity_tolerances() {
        let n = 20usize;
        let p = 4usize;
        let mut rng = StdRng::seed_from_u64(1111);
        let m: Vec<f32> = (0..p * n)
            .map(|_| rng.sample::<f64, _>(StandardNormal) as f32)
            .collect();
        let y: Vec<f64> = (0..n).map(|_| rng.sample(StandardNormal)).collect();
        let x = vec![1.0_f64; n];

        for &bad in &[f64::INFINITY, f64::NEG_INFINITY, -1.0, f64::NAN] {
            let mut cfg = BayesRViConfig::default();
            cfg.elbo_abs_tol = bad;
            assert!(
                bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg).is_err(),
                "elbo_abs_tol={bad} must be rejected"
            );

            let mut cfg = BayesRViConfig::default();
            cfg.elbo_rel_tol = bad;
            assert!(
                bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg).is_err(),
                "elbo_rel_tol={bad} must be rejected"
            );

            let mut cfg = BayesRViConfig::default();
            cfg.beta_tol = bad;
            assert!(
                bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg).is_err(),
                "beta_tol={bad} must be rejected"
            );

            let mut cfg = BayesRViConfig::default();
            cfg.elbo_mono_abs_tol = bad;
            assert!(
                bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg).is_err(),
                "elbo_mono_abs_tol={bad} must be rejected"
            );

            let mut cfg = BayesRViConfig::default();
            cfg.elbo_mono_rel_tol = bad;
            assert!(
                bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg).is_err(),
                "elbo_mono_rel_tol={bad} must be rejected"
            );
        }
    }
}
