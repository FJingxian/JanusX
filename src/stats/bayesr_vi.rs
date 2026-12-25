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
use rayon::prelude::*;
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
use crate::blas::{
    cblas_dgemm_dispatch, cblas_dsyrk_dispatch, lapack_dsyevd_dispatch,
    AccelerateWorkerThreadGuard, CblasInt, OpenBlasThreadGuard, CBLAS_COL_MAJOR, CBLAS_NO_TRANS,
    CBLAS_TRANS, CBLAS_UPPER,
};
use crate::stats_common::{get_cached_pool, parse_index_vec_i64_value_error};

pub(crate) const BAYESR_VI_COMPONENTS: usize = 4;
pub(crate) const BAYESR_VI_DEFAULT_PI: [f64; BAYESR_VI_COMPONENTS] = [0.95, 0.03, 0.01, 0.01];
pub(crate) const BAYESR_VI_DEFAULT_GAMMA: [f64; BAYESR_VI_COMPONENTS] = [0.0, 0.01, 0.1, 1.0];
const INV_VAR_B_FIXED: f64 = 1.0e-10;
const PI_FLOOR: f64 = 1.0e-15;
const VAR_FLOOR: f64 = 1.0e-12;
const RESIDUAL_RECOMPUTE_INTERVAL: usize = 50;
const ACTIVE_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;
const BLOCK_GRAM_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;
const BLOCK_GS_PAR_WORK_THRESHOLD: usize = 65_536;
const BLOCK_GRAM_TILE_N: usize = 1024;
const BLOCK_GRAM_POPCNT_MAX_WORDS: usize = 4096;
const SQUAREM_MIN_STEP: f64 = -1.05;
const SQUAREM_MAX_STEP: f64 = -50.0;
const SQUAREM_LOG_RATIO_CLAMP: f64 = 40.0;
const SQUAREM_LOG_VAR_MIN: f64 = -27.631_021_115_928_547;
const SQUAREM_LOG_VAR_MAX: f64 = 20.0;
const SQUAREM_COOLDOWN_REJECT_TRIGGER: usize = 2;
const SQUAREM_COOLDOWN_SKIP_CYCLES: usize = 2;
const HYBRID_VI_MAX_N: usize = 6_000;
const HYBRID_VI_MAX_MEM_BYTES: usize = 1_536 * 1024 * 1024;
const HYBRID_VI_CYCLE1_MAX_ITER: usize = 25;
const HYBRID_VI_CYCLE2_MAX_ITER: usize = 40;
const HYBRID_VI_TOL: f64 = 1.0e-3;
const HYBRID_VI_ELBO_REL_TOL: f64 = 1.0e-5;
const HYBRID_VI_CHUNK_ROWS: usize = 2048;

/// Independent solver dispatch selector for BayesR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BayesRSolver {
    /// Existing MCMC Gibbs sampler (`src/stats/bayesr.rs`).
    Gibbs,
    /// CPU Full CAVI Variational EM (P0, this module).
    Vi,
    /// GPU-native Active-set Variational BayesR (planned for P1).
    ActiveVi,
    /// Whitened Hybrid GBLUP + Multi-Order Sparse BayesR-VI (`FB1+M2`).
    HybridVi,
}

impl BayesRSolver {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "gibbs" => Ok(Self::Gibbs),
            "vi" | "cavi" | "full_vi" | "full-vi" => Ok(Self::Vi),
            "active_vi" | "active-vi" | "activevi" => Ok(Self::ActiveVi),
            "hybrid_vi" | "hybrid-vi" | "hybridvi" | "whitened_vi" | "whitened-vi" => {
                Ok(Self::HybridVi)
            }
            other => Err(format!(
                "Unknown BayesR solver '{other}'; expected one of 'gibbs', 'vi', 'active_vi', 'hybrid_vi'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gibbs => "gibbs",
            Self::Vi => "vi",
            Self::ActiveVi => "active_vi",
            Self::HybridVi => "hybrid_vi",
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

/// Hyperparameter EM acceleration mode for Variational BayesR (P1.1b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperparamAccel {
    /// Standard Variational EM without extrapolation (permanent reference default).
    None,
    /// ELBO-protected SQUAREM extrapolation on mixture weights `pi` (log-ratio space).
    SquaremPi,
    /// ELBO-protected SQUAREM extrapolation on `pi` and `sigma_lambda2` (log-ratio + log space).
    SquaremPiLambda,
}

impl HyperparamAccel {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "squarem_pi" | "squarem-pi" | "pi" => Ok(Self::SquaremPi),
            "squarem_pi_lambda" | "squarem-pi-lambda" | "pi_lambda" => Ok(Self::SquaremPiLambda),
            other => Err(format!(
                "Unknown hyperparam_accel '{other}'; expected 'none', 'squarem_pi', or 'squarem_pi_lambda'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SquaremPi => "squarem_pi",
            Self::SquaremPiLambda => "squarem_pi_lambda",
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

/// Termination reason for BayesR VI solvers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BayesRViStopReason {
    Converged,
    MaxFullSweeps,
    MaxTotalSweeps,
}

impl BayesRViStopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::MaxFullSweeps => "max_full_sweeps",
            Self::MaxTotalSweeps => "max_total_sweeps",
        }
    }
}

/// Configuration for CPU Full CAVI and Active-Set Variational BayesR.
#[derive(Clone, Debug)]
pub struct BayesRViConfig {
    /// Maximum number of full-genome CAVI sweeps.
    pub max_iter: usize,
    /// Optional hard cap on total sweeps (full + active). When `None`, defaults
    /// to `max_iter` for Full CAVI and `max_iter * (active_refresh_interval + 1)`
    /// for ActiveVI.
    pub max_total_sweeps: Option<usize>,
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
    /// PIP threshold to enter the dynamic active set during full-genome refresh (P1.1).
    pub active_pip_enter: f64,
    /// Hysteresis PIP threshold below which an active SNP may leave the active set (P1.1).
    pub active_pip_exit: f64,
    /// Maximum number of inner active-only sweeps between periodic full-genome scans (P1.1).
    pub active_refresh_interval: usize,
    /// Number of initial full-genome CAVI sweeps before pruning to an active set (P1.1).
    pub active_warmup_full_sweeps: usize,
    /// Minimum number of highest-PIP SNPs retained in the active set (P1.1).
    pub active_min_size: usize,
    /// Optional ELBO-protected hyperparameter EM acceleration mode (P1.1b).
    pub hyperparam_accel: HyperparamAccel,
    /// Optional block size for Gram-assisted exact block Gauss-Seidel (P1.2a).
    /// `None` or `Some(1)` uses classic single-column sequential CAVI;
    /// `Some(B)` with `B >= 2` enables Rayon-parallel ExactBlockGS.
    pub block_gs_size: Option<usize>,
}

impl Default for BayesRViConfig {
    fn default() -> Self {
        Self {
            max_iter: 500,
            max_total_sweeps: None,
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
            active_pip_enter: 0.05,
            active_pip_exit: 0.01,
            active_refresh_interval: 10,
            active_warmup_full_sweeps: 2,
            active_min_size: 32,
            hyperparam_accel: HyperparamAccel::None,
            block_gs_size: None,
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

    /// Total heap capacity in bytes occupied by this variational state.
    pub fn allocated_bytes(&self) -> usize {
        let elems = self
            .phi
            .capacity()
            .saturating_add(self.cond_mean.capacity())
            .saturating_add(self.cond_var.capacity())
            .saturating_add(self.beta_mean.capacity())
            .saturating_add(self.beta_second_moment.capacity())
            .saturating_add(self.alpha.capacity())
            .saturating_add(self.residual.capacity());
        elems.saturating_mul(std::mem::size_of::<f64>())
    }

    /// Copy `src` into `self` in place, reusing all 7 internal `Vec` buffers
    /// without heap reallocation when capacities already suffice.
    pub fn copy_from_state(&mut self, src: &Self) {
        fn copy_vec_in_place(dst: &mut Vec<f64>, src: &[f64]) {
            if dst.len() == src.len() {
                dst.copy_from_slice(src);
            } else {
                dst.clear();
                dst.extend_from_slice(src);
            }
        }
        copy_vec_in_place(&mut self.phi, &src.phi);
        copy_vec_in_place(&mut self.cond_mean, &src.cond_mean);
        copy_vec_in_place(&mut self.cond_var, &src.cond_var);
        copy_vec_in_place(&mut self.beta_mean, &src.beta_mean);
        copy_vec_in_place(&mut self.beta_second_moment, &src.beta_second_moment);
        copy_vec_in_place(&mut self.alpha, &src.alpha);
        copy_vec_in_place(&mut self.residual, &src.residual);
        self.pi = src.pi;
        self.sigma_lambda2 = src.sigma_lambda2;
        self.sigma_e2 = src.sigma_e2;
    }
}

/// Output of Variational BayesR (`Vi` and `ActiveVi`).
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
    /// 1-indexed actual sweep numbers corresponding 1-to-1 with `elbo_trace`.
    pub elbo_sweep_indices: Vec<usize>,
    pub max_elbo_drop: f64,
    pub converged: bool,
    pub stop_reason: BayesRViStopReason,
    pub max_full_sweeps: usize,
    pub max_total_sweeps: usize,
    pub actual_iterations: usize,
    pub full_sweeps: usize,
    pub active_sweeps: usize,
    pub final_active_size: usize,
    pub mean_active_size: f64,
    pub reentry_count: usize,
    pub cache_refreshes: usize,
    /// Logical marker rows scanned/decoded during solver sweeps and active-cache refreshes
    /// (excludes initialization statistics and periodic/final residual recomputations).
    pub genotype_rows_read: usize,
    pub cache_bytes_peak: usize,
    pub hyperparam_accel: HyperparamAccel,
    pub squarem_accepted_steps: usize,
    pub squarem_rejected_steps: usize,
    /// Number of stabilizing full CAVI-EM sweeps executed for SQUAREM trials.
    pub squarem_trial_sweeps: usize,
    /// Number of invalid SQUAREM proposals discarded before running any sweep.
    pub squarem_invalid_proposals: usize,
    /// Peak heap bytes occupied by the reusable SQUAREM rollback state buffer.
    pub squarem_backup_bytes: usize,
    /// Heap bytes occupied by cached block Gram matrices for ExactBlockGS (P1.2a).
    pub gram_cache_bytes: usize,
    /// Number of packed 2-bit blocks computed via exact bitplane popcount Gram (P1.3a-1).
    pub gram_popcount_blocks: usize,
    /// Number of packed 2-bit blocks that fell back to FP64 `dsyrk` due to missing `01` genotypes.
    pub gram_dsyrk_missing_blocks: usize,
    /// Number of packed 2-bit blocks that fell back to FP64 `dsyrk` due to sample subsetting.
    pub gram_dsyrk_subset_blocks: usize,
    /// Number of packed 2-bit blocks that fell back to FP64 `dsyrk` due to `n` exceeding bitplane scratch limit.
    pub gram_dsyrk_large_n_blocks: usize,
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

#[repr(align(16))]
#[derive(Clone, Copy)]
struct PairLut2Bit([[f64; 2]; 16]);

#[inline]
fn build_pair_lut_f64(lut: &[f64; 4]) -> PairLut2Bit {
    let [v0, v1, v2, v3] = *lut;
    PairLut2Bit([
        [v0, v0],
        [v1, v0],
        [v2, v0],
        [v3, v0],
        [v0, v1],
        [v1, v1],
        [v2, v1],
        [v3, v1],
        [v0, v2],
        [v1, v2],
        [v2, v2],
        [v3, v2],
        [v0, v3],
        [v1, v3],
        [v2, v3],
        [v3, v3],
    ])
}

#[inline]
fn build_scaled_pair_lut_f64(alpha: f64, lut: &[f64; 4]) -> PairLut2Bit {
    let scaled = [
        alpha * lut[0],
        alpha * lut[1],
        alpha * lut[2],
        alpha * lut[3],
    ];
    build_pair_lut_f64(&scaled)
}

/// Permanent exact scalar reference for 2-bit dot product (pre-P1.3a-2b).
#[cfg(test)]
#[inline]
fn dot_2bit_row_f64_scalar_ref(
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

/// Permanent exact scalar reference for 2-bit AXPY (pre-P1.3a-2b).
#[cfg(test)]
#[inline]
fn axpy_2bit_row_f64_scalar_ref(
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

/// FP64 LUT + 4-accumulator scalar 2-bit dot product (portable fallback & P0 baseline).
#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline]
fn dot_2bit_full_f64_scalar4(row_bytes: &[u8], residual: &[f64], lut64: &[f64; 4]) -> f64 {
    let n = residual.len();
    let full_bytes = n / 4;
    let mut a0 = 0.0_f64;
    let mut a1 = 0.0_f64;
    let mut a2 = 0.0_f64;
    let mut a3 = 0.0_f64;
    for b in 0..full_bytes {
        let byte = row_bytes[b];
        let base = b * 4;
        a0 = lut64[(byte & 3) as usize].mul_add(residual[base], a0);
        a1 = lut64[((byte >> 2) & 3) as usize].mul_add(residual[base + 1], a1);
        a2 = lut64[((byte >> 4) & 3) as usize].mul_add(residual[base + 2], a2);
        a3 = lut64[((byte >> 6) & 3) as usize].mul_add(residual[base + 3], a3);
    }
    let mut sum = (a0 + a1) + (a2 + a3);
    let rem_start = full_bytes * 4;
    if rem_start < n {
        let byte = row_bytes[full_bytes];
        for r in rem_start..n {
            let code = ((byte >> ((r & 3) << 1)) & 3) as usize;
            sum = lut64[code].mul_add(residual[r], sum);
        }
    }
    sum
}

/// ARM64 NEON single-row 2-bit dot using 16-entry aligned PairLut2Bit and 4 vector accumulators.
#[cfg(target_arch = "aarch64")]
#[inline]
fn dot_2bit_full_f64_neon_pair_lut(row_bytes: &[u8], residual: &[f64], lut64: &[f64; 4]) -> f64 {
    use std::arch::aarch64::{vaddq_f64, vaddvq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64};
    let n = residual.len();
    let full_bytes = n / 4;
    let pl = build_pair_lut_f64(lut64);
    let mut sum = unsafe {
        let mut acc0 = vdupq_n_f64(0.0);
        let mut acc1 = vdupq_n_f64(0.0);
        let mut acc2 = vdupq_n_f64(0.0);
        let mut acc3 = vdupq_n_f64(0.0);
        let pairs = full_bytes / 2;
        let row_ptr = row_bytes.as_ptr();
        let mut r_ptr = residual.as_ptr();
        let pl_ptr = pl.0.as_ptr();
        let mut i = 0usize;
        while i < pairs {
            let b0 = *row_ptr.add(i * 2) as usize;
            let b1 = *row_ptr.add(i * 2 + 1) as usize;
            let g01 = vld1q_f64((*pl_ptr.add(b0 & 0x0F)).as_ptr());
            let g23 = vld1q_f64((*pl_ptr.add(b0 >> 4)).as_ptr());
            let g45 = vld1q_f64((*pl_ptr.add(b1 & 0x0F)).as_ptr());
            let g67 = vld1q_f64((*pl_ptr.add(b1 >> 4)).as_ptr());
            let r01 = vld1q_f64(r_ptr);
            let r23 = vld1q_f64(r_ptr.add(2));
            let r45 = vld1q_f64(r_ptr.add(4));
            let r67 = vld1q_f64(r_ptr.add(6));
            acc0 = vfmaq_f64(acc0, g01, r01);
            acc1 = vfmaq_f64(acc1, g23, r23);
            acc2 = vfmaq_f64(acc2, g45, r45);
            acc3 = vfmaq_f64(acc3, g67, r67);
            r_ptr = r_ptr.add(8);
            i += 1;
        }
        if (full_bytes & 1) != 0 {
            let b0 = *row_ptr.add(full_bytes - 1) as usize;
            let g01 = vld1q_f64((*pl_ptr.add(b0 & 0x0F)).as_ptr());
            let g23 = vld1q_f64((*pl_ptr.add(b0 >> 4)).as_ptr());
            let r01 = vld1q_f64(r_ptr);
            let r23 = vld1q_f64(r_ptr.add(2));
            acc0 = vfmaq_f64(acc0, g01, r01);
            acc1 = vfmaq_f64(acc1, g23, r23);
        }
        vaddvq_f64(vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3)))
    };
    let rem_start = full_bytes * 4;
    if rem_start < n {
        let byte = row_bytes[full_bytes];
        for r in rem_start..n {
            let code = ((byte >> ((r & 3) << 1)) & 3) as usize;
            sum = lut64[code].mul_add(residual[r], sum);
        }
    }
    sum
}

/// ARM64 NEON register-only bitplane-select 2-bit dot (benchmark comparison candidate).
#[cfg(all(test, target_arch = "aarch64"))]
#[inline]
fn dot_2bit_full_f64_neon_bitplane(row_bytes: &[u8], residual: &[f64], lut64: &[f64; 4]) -> f64 {
    use std::arch::aarch64::{
        vaddq_f64, vaddvq_f64, vbslq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vld1q_u64,
    };
    let n = residual.len();
    let full_bytes = n / 4;
    let mut sum = unsafe {
        let v0 = vdupq_n_f64(lut64[0]);
        let v1 = vdupq_n_f64(lut64[1]);
        let v2 = vdupq_n_f64(lut64[2]);
        let v3 = vdupq_n_f64(lut64[3]);
        let mut acc0 = vdupq_n_f64(0.0);
        let mut acc1 = vdupq_n_f64(0.0);
        let row_ptr = row_bytes.as_ptr();
        let mut r_ptr = residual.as_ptr();
        let mut b = 0usize;
        while b < full_bytes {
            let byte = *row_ptr.add(b);
            let m0_lo = [
                if (byte & 1) != 0 { u64::MAX } else { 0 },
                if (byte & 4) != 0 { u64::MAX } else { 0 },
            ];
            let m0_hi = [
                if (byte & 2) != 0 { u64::MAX } else { 0 },
                if (byte & 8) != 0 { u64::MAX } else { 0 },
            ];
            let m1_lo = [
                if (byte & 16) != 0 { u64::MAX } else { 0 },
                if (byte & 64) != 0 { u64::MAX } else { 0 },
            ];
            let m1_hi = [
                if (byte & 32) != 0 { u64::MAX } else { 0 },
                if (byte & 128) != 0 { u64::MAX } else { 0 },
            ];
            let sel0_lo = vld1q_u64(m0_lo.as_ptr());
            let sel0_hi = vld1q_u64(m0_hi.as_ptr());
            let sel1_lo = vld1q_u64(m1_lo.as_ptr());
            let sel1_hi = vld1q_u64(m1_hi.as_ptr());
            let g01 = vbslq_f64(
                sel0_hi,
                vbslq_f64(sel0_lo, v3, v2),
                vbslq_f64(sel0_lo, v1, v0),
            );
            let g23 = vbslq_f64(
                sel1_hi,
                vbslq_f64(sel1_lo, v3, v2),
                vbslq_f64(sel1_lo, v1, v0),
            );
            let r01 = vld1q_f64(r_ptr);
            let r23 = vld1q_f64(r_ptr.add(2));
            acc0 = vfmaq_f64(acc0, g01, r01);
            acc1 = vfmaq_f64(acc1, g23, r23);
            r_ptr = r_ptr.add(4);
            b += 1;
        }
        vaddvq_f64(vaddq_f64(acc0, acc1))
    };
    let rem_start = full_bytes * 4;
    if rem_start < n {
        let byte = row_bytes[full_bytes];
        for r in rem_start..n {
            let code = ((byte >> ((r & 3) << 1)) & 3) as usize;
            sum = lut64[code].mul_add(residual[r], sum);
        }
    }
    sum
}

/// ARM64 NEON 4-row tiled 2-bit dot sharing `residual` vector loads across 4 markers.
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_2bit_full_4rows_f64_neon_pair_lut(
    row0: &[u8],
    row1: &[u8],
    row2: &[u8],
    row3: &[u8],
    residual: &[f64],
    lut0: &[f64; 4],
    lut1: &[f64; 4],
    lut2: &[f64; 4],
    lut3: &[f64; 4],
) -> [f64; 4] {
    use std::arch::aarch64::{vaddq_f64, vaddvq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64};
    let n = residual.len();
    let full_bytes = n / 4;
    let pl0 = build_pair_lut_f64(lut0);
    let pl1 = build_pair_lut_f64(lut1);
    let pl2 = build_pair_lut_f64(lut2);
    let pl3 = build_pair_lut_f64(lut3);
    let mut out = unsafe {
        let mut a00 = vdupq_n_f64(0.0);
        let mut a01 = vdupq_n_f64(0.0);
        let mut a10 = vdupq_n_f64(0.0);
        let mut a11 = vdupq_n_f64(0.0);
        let mut a20 = vdupq_n_f64(0.0);
        let mut a21 = vdupq_n_f64(0.0);
        let mut a30 = vdupq_n_f64(0.0);
        let mut a31 = vdupq_n_f64(0.0);
        let p0 = row0.as_ptr();
        let p1 = row1.as_ptr();
        let p2 = row2.as_ptr();
        let p3 = row3.as_ptr();
        let pl0_ptr = pl0.0.as_ptr();
        let pl1_ptr = pl1.0.as_ptr();
        let pl2_ptr = pl2.0.as_ptr();
        let pl3_ptr = pl3.0.as_ptr();
        let mut r_ptr = residual.as_ptr();
        let mut b = 0usize;
        while b < full_bytes {
            let r01 = vld1q_f64(r_ptr);
            let r23 = vld1q_f64(r_ptr.add(2));
            r_ptr = r_ptr.add(4);

            let b0 = *p0.add(b) as usize;
            a00 = vfmaq_f64(a00, vld1q_f64((*pl0_ptr.add(b0 & 0x0F)).as_ptr()), r01);
            a01 = vfmaq_f64(a01, vld1q_f64((*pl0_ptr.add(b0 >> 4)).as_ptr()), r23);

            let b1 = *p1.add(b) as usize;
            a10 = vfmaq_f64(a10, vld1q_f64((*pl1_ptr.add(b1 & 0x0F)).as_ptr()), r01);
            a11 = vfmaq_f64(a11, vld1q_f64((*pl1_ptr.add(b1 >> 4)).as_ptr()), r23);

            let b2 = *p2.add(b) as usize;
            a20 = vfmaq_f64(a20, vld1q_f64((*pl2_ptr.add(b2 & 0x0F)).as_ptr()), r01);
            a21 = vfmaq_f64(a21, vld1q_f64((*pl2_ptr.add(b2 >> 4)).as_ptr()), r23);

            let b3 = *p3.add(b) as usize;
            a30 = vfmaq_f64(a30, vld1q_f64((*pl3_ptr.add(b3 & 0x0F)).as_ptr()), r01);
            a31 = vfmaq_f64(a31, vld1q_f64((*pl3_ptr.add(b3 >> 4)).as_ptr()), r23);

            b += 1;
        }
        [
            vaddvq_f64(vaddq_f64(a00, a01)),
            vaddvq_f64(vaddq_f64(a10, a11)),
            vaddvq_f64(vaddq_f64(a20, a21)),
            vaddvq_f64(vaddq_f64(a30, a31)),
        ]
    };
    let rem_start = full_bytes * 4;
    if rem_start < n {
        let b0 = row0[full_bytes];
        let b1 = row1[full_bytes];
        let b2 = row2[full_bytes];
        let b3 = row3[full_bytes];
        for r in rem_start..n {
            let shift = (r & 3) << 1;
            let rv = residual[r];
            out[0] = lut0[((b0 >> shift) & 3) as usize].mul_add(rv, out[0]);
            out[1] = lut1[((b1 >> shift) & 3) as usize].mul_add(rv, out[1]);
            out[2] = lut2[((b2 >> shift) & 3) as usize].mul_add(rv, out[2]);
            out[3] = lut3[((b3 >> shift) & 3) as usize].mul_add(rv, out[3]);
        }
    }
    out
}

/// x86_64 AVX2+FMA single-row 2-bit dot using 16-entry PairLut2Bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_2bit_full_f64_avx2_pair_lut(
    row_bytes: &[u8],
    residual: &[f64],
    lut64: &[f64; 4],
) -> f64 {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castpd128_pd256, _mm256_castpd256_pd128, _mm256_extractf128_pd,
        _mm256_fmadd_pd, _mm256_insertf128_pd, _mm256_loadu_pd, _mm256_setzero_pd, _mm_add_pd,
        _mm_cvtsd_f64, _mm_load_pd, _mm_unpackhi_pd,
    };
    let n = residual.len();
    let full_bytes = n / 4;
    let pl = build_pair_lut_f64(lut64);
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let row_ptr = row_bytes.as_ptr();
    let mut r_ptr = residual.as_ptr();
    let pl_ptr = pl.0.as_ptr();
    let pairs = full_bytes / 2;
    let mut i = 0usize;
    while i < pairs {
        let b0 = *row_ptr.add(i * 2) as usize;
        let b1 = *row_ptr.add(i * 2 + 1) as usize;
        let g0 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl_ptr.add(b0 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl_ptr.add(b0 >> 4)).as_ptr()),
            1,
        );
        let g1 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl_ptr.add(b1 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl_ptr.add(b1 >> 4)).as_ptr()),
            1,
        );
        acc0 = _mm256_fmadd_pd(g0, _mm256_loadu_pd(r_ptr), acc0);
        acc1 = _mm256_fmadd_pd(g1, _mm256_loadu_pd(r_ptr.add(4)), acc1);
        r_ptr = r_ptr.add(8);
        i += 1;
    }
    if (full_bytes & 1) != 0 {
        let b0 = *row_ptr.add(full_bytes - 1) as usize;
        let g0 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl_ptr.add(b0 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl_ptr.add(b0 >> 4)).as_ptr()),
            1,
        );
        acc0 = _mm256_fmadd_pd(g0, _mm256_loadu_pd(r_ptr), acc0);
    }
    let acc = _mm256_add_pd(acc0, acc1);
    let hi = _mm256_extractf128_pd(acc, 1);
    let lo = _mm256_castpd256_pd128(acc);
    let sum128 = _mm_add_pd(lo, hi);
    let mut sum = _mm_cvtsd_f64(_mm_add_pd(sum128, _mm_unpackhi_pd(sum128, sum128)));
    let rem_start = full_bytes * 4;
    if rem_start < n {
        let byte = row_bytes[full_bytes];
        for r in rem_start..n {
            let code = ((byte >> ((r & 3) << 1)) & 3) as usize;
            sum = lut64[code].mul_add(residual[r], sum);
        }
    }
    sum
}

/// x86_64 AVX2+FMA 4-row tiled 2-bit dot sharing `residual` loads across 4 markers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_2bit_full_4rows_f64_avx2_pair_lut(
    row0: &[u8],
    row1: &[u8],
    row2: &[u8],
    row3: &[u8],
    residual: &[f64],
    lut0: &[f64; 4],
    lut1: &[f64; 4],
    lut2: &[f64; 4],
    lut3: &[f64; 4],
) -> [f64; 4] {
    use std::arch::x86_64::{
        _mm256_castpd128_pd256, _mm256_castpd256_pd128, _mm256_extractf128_pd, _mm256_fmadd_pd,
        _mm256_insertf128_pd, _mm256_loadu_pd, _mm256_setzero_pd, _mm_add_pd, _mm_cvtsd_f64,
        _mm_load_pd, _mm_unpackhi_pd,
    };
    let n = residual.len();
    let full_bytes = n / 4;
    let pl0 = build_pair_lut_f64(lut0);
    let pl1 = build_pair_lut_f64(lut1);
    let pl2 = build_pair_lut_f64(lut2);
    let pl3 = build_pair_lut_f64(lut3);
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut a2 = _mm256_setzero_pd();
    let mut a3 = _mm256_setzero_pd();
    let p0 = row0.as_ptr();
    let p1 = row1.as_ptr();
    let p2 = row2.as_ptr();
    let p3 = row3.as_ptr();
    let pl0_ptr = pl0.0.as_ptr();
    let pl1_ptr = pl1.0.as_ptr();
    let pl2_ptr = pl2.0.as_ptr();
    let pl3_ptr = pl3.0.as_ptr();
    let mut r_ptr = residual.as_ptr();
    let mut b = 0usize;
    while b < full_bytes {
        let rv = _mm256_loadu_pd(r_ptr);
        r_ptr = r_ptr.add(4);
        let b0 = *p0.add(b) as usize;
        let g0 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl0_ptr.add(b0 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl0_ptr.add(b0 >> 4)).as_ptr()),
            1,
        );
        a0 = _mm256_fmadd_pd(g0, rv, a0);

        let b1 = *p1.add(b) as usize;
        let g1 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl1_ptr.add(b1 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl1_ptr.add(b1 >> 4)).as_ptr()),
            1,
        );
        a1 = _mm256_fmadd_pd(g1, rv, a1);

        let b2 = *p2.add(b) as usize;
        let g2 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl2_ptr.add(b2 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl2_ptr.add(b2 >> 4)).as_ptr()),
            1,
        );
        a2 = _mm256_fmadd_pd(g2, rv, a2);

        let b3 = *p3.add(b) as usize;
        let g3 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl3_ptr.add(b3 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl3_ptr.add(b3 >> 4)).as_ptr()),
            1,
        );
        a3 = _mm256_fmadd_pd(g3, rv, a3);
        b += 1;
    }
    let hsum = |v: std::arch::x86_64::__m256d| -> f64 {
        let s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        _mm_cvtsd_f64(_mm_add_pd(s, _mm_unpackhi_pd(s, s)))
    };
    let mut out = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
    let rem_start = full_bytes * 4;
    if rem_start < n {
        let b0 = row0[full_bytes];
        let b1 = row1[full_bytes];
        let b2 = row2[full_bytes];
        let b3 = row3[full_bytes];
        for r in rem_start..n {
            let shift = (r & 3) << 1;
            let rv = residual[r];
            out[0] = lut0[((b0 >> shift) & 3) as usize].mul_add(rv, out[0]);
            out[1] = lut1[((b1 >> shift) & 3) as usize].mul_add(rv, out[1]);
            out[2] = lut2[((b2 >> shift) & 3) as usize].mul_add(rv, out[2]);
            out[3] = lut3[((b3 >> shift) & 3) as usize].mul_add(rv, out[3]);
        }
    }
    out
}

#[inline]
fn dot_2bit_full_dispatch(row_bytes: &[u8], residual: &[f64], lut64: &[f64; 4]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        dot_2bit_full_f64_neon_pair_lut(row_bytes, residual, lut64)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::bayes::bayes_use_avx2() {
            return unsafe { dot_2bit_full_f64_avx2_pair_lut(row_bytes, residual, lut64) };
        }
        dot_2bit_full_f64_scalar4(row_bytes, residual, lut64)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_2bit_full_f64_scalar4(row_bytes, residual, lut64)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_2bit_4rows_full_dispatch(
    row0: &[u8],
    row1: &[u8],
    row2: &[u8],
    row3: &[u8],
    residual: &[f64],
    lut0: &[f64; 4],
    lut1: &[f64; 4],
    lut2: &[f64; 4],
    lut3: &[f64; 4],
) -> [f64; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        dot_2bit_full_4rows_f64_neon_pair_lut(
            row0, row1, row2, row3, residual, lut0, lut1, lut2, lut3,
        )
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::bayes::bayes_use_avx2() {
            return unsafe {
                dot_2bit_full_4rows_f64_avx2_pair_lut(
                    row0, row1, row2, row3, residual, lut0, lut1, lut2, lut3,
                )
            };
        }
        [
            dot_2bit_full_f64_scalar4(row0, residual, lut0),
            dot_2bit_full_f64_scalar4(row1, residual, lut1),
            dot_2bit_full_f64_scalar4(row2, residual, lut2),
            dot_2bit_full_f64_scalar4(row3, residual, lut3),
        ]
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        [
            dot_2bit_full_f64_scalar4(row0, residual, lut0),
            dot_2bit_full_f64_scalar4(row1, residual, lut1),
            dot_2bit_full_f64_scalar4(row2, residual, lut2),
            dot_2bit_full_f64_scalar4(row3, residual, lut3),
        ]
    }
}

#[inline]
fn dot_2bit_row_f64(
    row_bytes: &[u8],
    residual: &[f64],
    lut64: &[f64; 4],
    spec: &Bayes2BitDirectSpec,
) -> f64 {
    if spec.full_sample_fast {
        dot_2bit_full_dispatch(row_bytes, residual, lut64)
    } else {
        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut a2 = 0.0_f64;
        let mut a3 = 0.0_f64;
        let s_idx = &spec.sample_indices;
        let n = s_idx.len();
        let chunks = n / 4;
        for c in 0..chunks {
            let base = c * 4;
            let s0 = s_idx[base];
            let s1 = s_idx[base + 1];
            let s2 = s_idx[base + 2];
            let s3 = s_idx[base + 3];
            let c0 = ((row_bytes[s0 >> 2] >> ((s0 & 3) << 1)) & 3) as usize;
            let c1 = ((row_bytes[s1 >> 2] >> ((s1 & 3) << 1)) & 3) as usize;
            let c2 = ((row_bytes[s2 >> 2] >> ((s2 & 3) << 1)) & 3) as usize;
            let c3 = ((row_bytes[s3 >> 2] >> ((s3 & 3) << 1)) & 3) as usize;
            a0 = lut64[c0].mul_add(residual[base], a0);
            a1 = lut64[c1].mul_add(residual[base + 1], a1);
            a2 = lut64[c2].mul_add(residual[base + 2], a2);
            a3 = lut64[c3].mul_add(residual[base + 3], a3);
        }
        let mut sum = (a0 + a1) + (a2 + a3);
        for i in (chunks * 4)..n {
            let s = s_idx[i];
            let code = ((row_bytes[s >> 2] >> ((s & 3) << 1)) & 3) as usize;
            sum = lut64[code].mul_add(residual[i], sum);
        }
        sum
    }
}

/// Pre-scaled scalar 2-bit AXPY on a byte-aligned sample chunk (`s0 % 4 == 0`).
#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline]
fn axpy_2bit_slice_f64_scalar(row_slice: &[u8], scaled_lut: &[f64; 4], r_chunk: &mut [f64]) {
    let clen = r_chunk.len();
    let full_bytes = clen / 4;
    for b_local in 0..full_bytes {
        let byte = row_slice[b_local];
        let base = b_local * 4;
        r_chunk[base] += scaled_lut[(byte & 3) as usize];
        r_chunk[base + 1] += scaled_lut[((byte >> 2) & 3) as usize];
        r_chunk[base + 2] += scaled_lut[((byte >> 4) & 3) as usize];
        r_chunk[base + 3] += scaled_lut[((byte >> 6) & 3) as usize];
    }
    let rem_start = full_bytes * 4;
    if rem_start < clen {
        let byte = row_slice[full_bytes];
        for r_local in rem_start..clen {
            let code = ((byte >> ((r_local & 3) << 1)) & 3) as usize;
            r_chunk[r_local] += scaled_lut[code];
        }
    }
}

/// ARM64 NEON single-row pre-scaled PairLut2Bit AXPY on a byte-aligned chunk (`s0 % 4 == 0`).
#[cfg(target_arch = "aarch64")]
#[inline]
fn axpy_2bit_slice_f64_neon_pair_lut(row_slice: &[u8], pl: &PairLut2Bit, r_chunk: &mut [f64]) {
    use std::arch::aarch64::{vaddq_f64, vld1q_f64, vst1q_f64};
    let clen = r_chunk.len();
    let full_bytes = clen / 4;
    unsafe {
        let row_ptr = row_slice.as_ptr();
        let pl_ptr = pl.0.as_ptr();
        let mut r_ptr = r_chunk.as_mut_ptr();
        let pairs = full_bytes / 2;
        let mut i = 0usize;
        while i < pairs {
            let b0 = *row_ptr.add(i * 2) as usize;
            let b1 = *row_ptr.add(i * 2 + 1) as usize;
            let r01 = vaddq_f64(
                vld1q_f64(r_ptr),
                vld1q_f64((*pl_ptr.add(b0 & 0x0F)).as_ptr()),
            );
            let r23 = vaddq_f64(
                vld1q_f64(r_ptr.add(2)),
                vld1q_f64((*pl_ptr.add(b0 >> 4)).as_ptr()),
            );
            let r45 = vaddq_f64(
                vld1q_f64(r_ptr.add(4)),
                vld1q_f64((*pl_ptr.add(b1 & 0x0F)).as_ptr()),
            );
            let r67 = vaddq_f64(
                vld1q_f64(r_ptr.add(6)),
                vld1q_f64((*pl_ptr.add(b1 >> 4)).as_ptr()),
            );
            vst1q_f64(r_ptr, r01);
            vst1q_f64(r_ptr.add(2), r23);
            vst1q_f64(r_ptr.add(4), r45);
            vst1q_f64(r_ptr.add(6), r67);
            r_ptr = r_ptr.add(8);
            i += 1;
        }
        if (full_bytes & 1) != 0 {
            let b0 = *row_ptr.add(full_bytes - 1) as usize;
            let r01 = vaddq_f64(
                vld1q_f64(r_ptr),
                vld1q_f64((*pl_ptr.add(b0 & 0x0F)).as_ptr()),
            );
            let r23 = vaddq_f64(
                vld1q_f64(r_ptr.add(2)),
                vld1q_f64((*pl_ptr.add(b0 >> 4)).as_ptr()),
            );
            vst1q_f64(r_ptr, r01);
            vst1q_f64(r_ptr.add(2), r23);
        }
    }
    let rem_start = full_bytes * 4;
    if rem_start < clen {
        let byte = row_slice[full_bytes];
        for r_local in rem_start..clen {
            let code = ((byte >> ((r_local & 3) << 1)) & 3) as usize;
            r_chunk[r_local] += pl.0[code][0];
        }
    }
}

/// ARM64 NEON 4-marker fused pre-scaled PairLut2Bit AXPY on a byte-aligned chunk (`s0 % 4 == 0`).
/// Loads/stores `r_chunk` once per 4 markers and tree-sums `(g0 + g1) + (g2 + g3)`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn axpy_2bit_slice_4rows_f64_neon_pair_lut(
    row0: &[u8],
    row1: &[u8],
    row2: &[u8],
    row3: &[u8],
    pl0: &PairLut2Bit,
    pl1: &PairLut2Bit,
    pl2: &PairLut2Bit,
    pl3: &PairLut2Bit,
    r_chunk: &mut [f64],
) {
    use std::arch::aarch64::{vaddq_f64, vld1q_f64, vst1q_f64};
    let clen = r_chunk.len();
    let full_bytes = clen / 4;
    unsafe {
        let p0 = row0.as_ptr();
        let p1 = row1.as_ptr();
        let p2 = row2.as_ptr();
        let p3 = row3.as_ptr();
        let pl0_ptr = pl0.0.as_ptr();
        let pl1_ptr = pl1.0.as_ptr();
        let pl2_ptr = pl2.0.as_ptr();
        let pl3_ptr = pl3.0.as_ptr();
        let mut r_ptr = r_chunk.as_mut_ptr();
        let mut b = 0usize;
        while b < full_bytes {
            let b0 = *p0.add(b) as usize;
            let b1 = *p1.add(b) as usize;
            let b2 = *p2.add(b) as usize;
            let b3 = *p3.add(b) as usize;

            let lo01 = vaddq_f64(
                vld1q_f64((*pl0_ptr.add(b0 & 0x0F)).as_ptr()),
                vld1q_f64((*pl1_ptr.add(b1 & 0x0F)).as_ptr()),
            );
            let lo23 = vaddq_f64(
                vld1q_f64((*pl2_ptr.add(b2 & 0x0F)).as_ptr()),
                vld1q_f64((*pl3_ptr.add(b3 & 0x0F)).as_ptr()),
            );
            let hi01 = vaddq_f64(
                vld1q_f64((*pl0_ptr.add(b0 >> 4)).as_ptr()),
                vld1q_f64((*pl1_ptr.add(b1 >> 4)).as_ptr()),
            );
            let hi23 = vaddq_f64(
                vld1q_f64((*pl2_ptr.add(b2 >> 4)).as_ptr()),
                vld1q_f64((*pl3_ptr.add(b3 >> 4)).as_ptr()),
            );

            let r01 = vaddq_f64(vld1q_f64(r_ptr), vaddq_f64(lo01, lo23));
            let r23 = vaddq_f64(vld1q_f64(r_ptr.add(2)), vaddq_f64(hi01, hi23));
            vst1q_f64(r_ptr, r01);
            vst1q_f64(r_ptr.add(2), r23);
            r_ptr = r_ptr.add(4);
            b += 1;
        }
    }
    let rem_start = full_bytes * 4;
    if rem_start < clen {
        let b0 = row0[full_bytes];
        let b1 = row1[full_bytes];
        let b2 = row2[full_bytes];
        let b3 = row3[full_bytes];
        for r_local in rem_start..clen {
            let shift = (r_local & 3) << 1;
            let d = (pl0.0[((b0 >> shift) & 3) as usize][0]
                + pl1.0[((b1 >> shift) & 3) as usize][0])
                + (pl2.0[((b2 >> shift) & 3) as usize][0] + pl3.0[((b3 >> shift) & 3) as usize][0]);
            r_chunk[r_local] += d;
        }
    }
}

/// x86_64 AVX2 single-row pre-scaled PairLut2Bit AXPY on a byte-aligned chunk (`s0 % 4 == 0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_2bit_slice_f64_avx2_pair_lut(
    row_slice: &[u8],
    pl: &PairLut2Bit,
    r_chunk: &mut [f64],
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castpd128_pd256, _mm256_insertf128_pd, _mm256_loadu_pd,
        _mm256_storeu_pd, _mm_load_pd,
    };
    let clen = r_chunk.len();
    let full_bytes = clen / 4;
    let row_ptr = row_slice.as_ptr();
    let pl_ptr = pl.0.as_ptr();
    let mut r_ptr = r_chunk.as_mut_ptr();
    let mut b = 0usize;
    while b < full_bytes {
        let b0 = *row_ptr.add(b) as usize;
        let g = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl_ptr.add(b0 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl_ptr.add(b0 >> 4)).as_ptr()),
            1,
        );
        let rv = _mm256_add_pd(_mm256_loadu_pd(r_ptr), g);
        _mm256_storeu_pd(r_ptr, rv);
        r_ptr = r_ptr.add(4);
        b += 1;
    }
    let rem_start = full_bytes * 4;
    if rem_start < clen {
        let byte = row_slice[full_bytes];
        for r_local in rem_start..clen {
            let code = ((byte >> ((r_local & 3) << 1)) & 3) as usize;
            r_chunk[r_local] += pl.0[code][0];
        }
    }
}

/// x86_64 AVX2 4-marker fused pre-scaled PairLut2Bit AXPY on a byte-aligned chunk (`s0 % 4 == 0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn axpy_2bit_slice_4rows_f64_avx2_pair_lut(
    row0: &[u8],
    row1: &[u8],
    row2: &[u8],
    row3: &[u8],
    pl0: &PairLut2Bit,
    pl1: &PairLut2Bit,
    pl2: &PairLut2Bit,
    pl3: &PairLut2Bit,
    r_chunk: &mut [f64],
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castpd128_pd256, _mm256_insertf128_pd, _mm256_loadu_pd,
        _mm256_storeu_pd, _mm_load_pd,
    };
    let clen = r_chunk.len();
    let full_bytes = clen / 4;
    let p0 = row0.as_ptr();
    let p1 = row1.as_ptr();
    let p2 = row2.as_ptr();
    let p3 = row3.as_ptr();
    let pl0_ptr = pl0.0.as_ptr();
    let pl1_ptr = pl1.0.as_ptr();
    let pl2_ptr = pl2.0.as_ptr();
    let pl3_ptr = pl3.0.as_ptr();
    let mut r_ptr = r_chunk.as_mut_ptr();
    let mut b = 0usize;
    while b < full_bytes {
        let b0 = *p0.add(b) as usize;
        let b1 = *p1.add(b) as usize;
        let b2 = *p2.add(b) as usize;
        let b3 = *p3.add(b) as usize;
        let g0 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl0_ptr.add(b0 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl0_ptr.add(b0 >> 4)).as_ptr()),
            1,
        );
        let g1 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl1_ptr.add(b1 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl1_ptr.add(b1 >> 4)).as_ptr()),
            1,
        );
        let g2 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl2_ptr.add(b2 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl2_ptr.add(b2 >> 4)).as_ptr()),
            1,
        );
        let g3 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_load_pd((*pl3_ptr.add(b3 & 0x0F)).as_ptr())),
            _mm_load_pd((*pl3_ptr.add(b3 >> 4)).as_ptr()),
            1,
        );
        let sum = _mm256_add_pd(_mm256_add_pd(g0, g1), _mm256_add_pd(g2, g3));
        _mm256_storeu_pd(r_ptr, _mm256_add_pd(_mm256_loadu_pd(r_ptr), sum));
        r_ptr = r_ptr.add(4);
        b += 1;
    }
    let rem_start = full_bytes * 4;
    if rem_start < clen {
        let b0 = row0[full_bytes];
        let b1 = row1[full_bytes];
        let b2 = row2[full_bytes];
        let b3 = row3[full_bytes];
        for r_local in rem_start..clen {
            let shift = (r_local & 3) << 1;
            let d = (pl0.0[((b0 >> shift) & 3) as usize][0]
                + pl1.0[((b1 >> shift) & 3) as usize][0])
                + (pl2.0[((b2 >> shift) & 3) as usize][0] + pl3.0[((b3 >> shift) & 3) as usize][0]);
            r_chunk[r_local] += d;
        }
    }
}

#[inline]
fn axpy_2bit_slice_dispatch(row_slice: &[u8], pl: &PairLut2Bit, r_chunk: &mut [f64]) {
    #[cfg(target_arch = "aarch64")]
    {
        axpy_2bit_slice_f64_neon_pair_lut(row_slice, pl, r_chunk);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::bayes::bayes_use_avx2() {
            unsafe { axpy_2bit_slice_f64_avx2_pair_lut(row_slice, pl, r_chunk) };
            return;
        }
        let scaled = [pl.0[0][0], pl.0[1][0], pl.0[2][0], pl.0[3][0]];
        axpy_2bit_slice_f64_scalar(row_slice, &scaled, r_chunk);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let scaled = [pl.0[0][0], pl.0[1][0], pl.0[2][0], pl.0[3][0]];
        axpy_2bit_slice_f64_scalar(row_slice, &scaled, r_chunk);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn axpy_2bit_slice_4rows_dispatch(
    row0: &[u8],
    row1: &[u8],
    row2: &[u8],
    row3: &[u8],
    pl0: &PairLut2Bit,
    pl1: &PairLut2Bit,
    pl2: &PairLut2Bit,
    pl3: &PairLut2Bit,
    r_chunk: &mut [f64],
) {
    #[cfg(target_arch = "aarch64")]
    {
        axpy_2bit_slice_4rows_f64_neon_pair_lut(
            row0, row1, row2, row3, pl0, pl1, pl2, pl3, r_chunk,
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::bayes::bayes_use_avx2() {
            unsafe {
                axpy_2bit_slice_4rows_f64_avx2_pair_lut(
                    row0, row1, row2, row3, pl0, pl1, pl2, pl3, r_chunk,
                );
            }
            return;
        }
        let s0 = [pl0.0[0][0], pl0.0[1][0], pl0.0[2][0], pl0.0[3][0]];
        let s1 = [pl1.0[0][0], pl1.0[1][0], pl1.0[2][0], pl1.0[3][0]];
        let s2 = [pl2.0[0][0], pl2.0[1][0], pl2.0[2][0], pl2.0[3][0]];
        let s3 = [pl3.0[0][0], pl3.0[1][0], pl3.0[2][0], pl3.0[3][0]];
        axpy_2bit_slice_f64_scalar(row0, &s0, r_chunk);
        axpy_2bit_slice_f64_scalar(row1, &s1, r_chunk);
        axpy_2bit_slice_f64_scalar(row2, &s2, r_chunk);
        axpy_2bit_slice_f64_scalar(row3, &s3, r_chunk);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let s0 = [pl0.0[0][0], pl0.0[1][0], pl0.0[2][0], pl0.0[3][0]];
        let s1 = [pl1.0[0][0], pl1.0[1][0], pl1.0[2][0], pl1.0[3][0]];
        let s2 = [pl2.0[0][0], pl2.0[1][0], pl2.0[2][0], pl2.0[3][0]];
        let s3 = [pl3.0[0][0], pl3.0[1][0], pl3.0[2][0], pl3.0[3][0]];
        axpy_2bit_slice_f64_scalar(row0, &s0, r_chunk);
        axpy_2bit_slice_f64_scalar(row1, &s1, r_chunk);
        axpy_2bit_slice_f64_scalar(row2, &s2, r_chunk);
        axpy_2bit_slice_f64_scalar(row3, &s3, r_chunk);
    }
}

#[inline]
fn axpy_2bit_row_f64(
    alpha: f64,
    row_bytes: &[u8],
    lut64: &[f64; 4],
    residual: &mut [f64],
    spec: &Bayes2BitDirectSpec,
) {
    if alpha == 0.0 {
        return;
    }
    if spec.full_sample_fast {
        let pl = build_scaled_pair_lut_f64(alpha, lut64);
        axpy_2bit_slice_dispatch(row_bytes, &pl, residual);
    } else {
        let scaled = [
            alpha * lut64[0],
            alpha * lut64[1],
            alpha * lut64[2],
            alpha * lut64[3],
        ];
        for (i, &sample_idx) in spec.sample_indices.iter().enumerate() {
            let byte = row_bytes[sample_idx >> 2];
            let code = ((byte >> ((sample_idx & 3) << 1)) & 3) as usize;
            residual[i] += scaled[code];
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViProfileBackend {
    Dense,
    PredecodedDense,
    Fused2Bit,
    DecodedBlock,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
struct BayesRViProfileTimings {
    backend: Option<ViProfileBackend>,
    init_stats_ns: u64,
    gram_precompute_ns: u64,
    effective_block_size: usize,
    estep_total_ns: u64,
    phase1_dot_ns: u64,
    phase2_gs_ns: u64,
    phase3_axpy_ns: u64,
    mstep_elbo_ns: u64,
    active_sweep_ns: u64,
}

#[cfg(test)]
thread_local! {
    static VI_PROFILE: std::cell::RefCell<Option<BayesRViProfileTimings>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
#[inline]
fn vi_profile_enabled() -> bool {
    VI_PROFILE.with(|cell| cell.borrow().is_some())
}

#[cfg(test)]
#[inline]
fn vi_profile_add(f: impl FnOnce(&mut BayesRViProfileTimings)) {
    VI_PROFILE.with(|cell| {
        if let Some(ref mut p) = *cell.borrow_mut() {
            f(p);
        }
    });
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

/// Strictly upper-triangular block Gram matrices in `f64` for ExactBlockGS (P1.2a).
struct BlockGramCache {
    block_size: usize,
    upper_tri: Vec<f64>,
    block_offsets: Vec<usize>,
    block_lens: Vec<usize>,
    bytes: usize,
    gram_popcount_blocks: usize,
    gram_dsyrk_missing_blocks: usize,
    gram_dsyrk_subset_blocks: usize,
    gram_dsyrk_large_n_blocks: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackedGramKernelUsed {
    Trivial,
    Popcount,
    DsyrkMissing,
    DsyrkSubset,
    DsyrkLargeN,
}

/// Reusable per-sweep scratch buffers for ExactBlockGS (zero heap allocations in EM loop).
struct ExactBlockGsScratch {
    u_block: Vec<f64>,
    active_deltas: Vec<(usize, f64)>,
    axpy_pair_luts: Vec<PairLut2Bit>,
    residual_padded_f64: Vec<f64>,
}

impl ExactBlockGsScratch {
    fn new(block_size: usize) -> Self {
        Self {
            u_block: vec![0.0_f64; block_size],
            active_deltas: Vec::with_capacity(block_size),
            axpy_pair_luts: Vec::with_capacity(block_size),
            residual_padded_f64: Vec::new(),
        }
    }
}

#[cfg(test)]
std::thread_local! {
    static VI_SCHED_OVERRIDE: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn with_vi_sched_override<R>(dot_tasks: usize, axpy_tasks: usize, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<(usize, usize)>);
    impl Drop for Guard {
        fn drop(&mut self) {
            VI_SCHED_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = VI_SCHED_OVERRIDE.with(|c| c.replace(Some((dot_tasks.max(1), axpy_tasks.max(1)))));
    let _guard = Guard(prev);
    f()
}

#[inline]
fn resolve_block_gs_task_counts(pool: Option<&Arc<rayon::ThreadPool>>) -> (usize, usize) {
    #[cfg(test)]
    if let Some((d, a)) = VI_SCHED_OVERRIDE.with(|c| c.get()) {
        return (d.max(1), a.max(1));
    }
    let threads = pool
        .map(|p| p.current_num_threads())
        .unwrap_or_else(rayon::current_num_threads)
        .max(1);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let cap = 4usize;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let cap = 8usize;
    let dot_tasks = threads.min(cap);
    let axpy_tasks = threads.min(cap);
    (dot_tasks, axpy_tasks)
}

#[inline]
fn run_in_pool<R: Send>(pool: Option<&Arc<rayon::ThreadPool>>, f: impl FnOnce() -> R + Send) -> R {
    if let Some(p) = pool {
        p.install(f)
    } else {
        f()
    }
}

#[inline]
fn upper_tri_len(b: usize) -> usize {
    b.saturating_mul(b.saturating_sub(1)) / 2
}

const GRAM_BUDGET_FALLBACK_SENTINEL: &str = "__janusx_gram_budget_fallback__";

#[inline]
fn gram_cache_capacity_bytes(
    upper_tri_cap: usize,
    block_offsets_cap: usize,
    block_lens_cap: usize,
) -> usize {
    upper_tri_cap
        .saturating_mul(std::mem::size_of::<f64>())
        .saturating_add(
            block_offsets_cap
                .saturating_add(block_lens_cap)
                .saturating_mul(std::mem::size_of::<usize>()),
        )
}

fn estimate_block_gram_layout(
    p: usize,
    block_size: usize,
    backend_chunk_rows: Option<usize>,
) -> (usize, usize, usize) {
    let mut total_elems = 0usize;
    let mut total_blocks = 0usize;
    let mut pos = 0usize;
    let chunk = backend_chunk_rows.unwrap_or(p).max(1);
    while pos < p {
        let chunk_end = (pos + chunk).min(p);
        let mut sub = pos;
        while sub < chunk_end {
            let sub_len = (chunk_end - sub).min(block_size);
            total_elems = total_elems.saturating_add(upper_tri_len(sub_len));
            total_blocks = total_blocks.saturating_add(1);
            sub += sub_len;
        }
        pos = chunk_end;
    }
    let est_bytes = total_elems
        .saturating_mul(std::mem::size_of::<f64>())
        .saturating_add(total_blocks.saturating_mul(2 * std::mem::size_of::<usize>()));
    (total_elems, total_blocks, est_bytes)
}

#[cfg(test)]
fn estimate_block_gram_bytes(
    p: usize,
    block_size: usize,
    backend_chunk_rows: Option<usize>,
) -> usize {
    estimate_block_gram_layout(p, block_size, backend_chunk_rows).2
}

/// Compile-time lookup table mapping each PLINK 2-bit byte to 4-bit bitplane nibbles:
/// `(is_code2_mask, is_code3_mask, is_missing_code1_mask)`.
const fn build_byte_bitplane_lut() -> [(u8, u8, u8); 256] {
    let mut tbl = [(0u8, 0u8, 0u8); 256];
    let mut b = 0usize;
    while b < 256 {
        let mut m1 = 0u8;
        let mut m2 = 0u8;
        let mut mm = 0u8;
        let mut lane = 0usize;
        while lane < 4 {
            match (b >> (lane << 1)) & 3 {
                1 => mm |= 1u8 << lane,
                2 => m1 |= 1u8 << lane,
                3 => m2 |= 1u8 << lane,
                _ => {}
            }
            lane += 1;
        }
        tbl[b] = (m1, m2, mm);
        b += 1;
    }
    tbl
}

const BYTE_BITPLANE_LUT: [(u8, u8, u8); 256] = build_byte_bitplane_lut();

/// Per-thread reusable scratch buffers for FP64 block Gram precomputation (P1.3a-1).
#[derive(Default)]
struct GramBlockScratch {
    a_f64: Vec<f64>,
    c_f64: Vec<f64>,
    is1_u64: Vec<u64>,
    is2_u64: Vec<u64>,
    c0: Vec<f64>,
    d1: Vec<f64>,
    d2: Vec<f64>,
    sum_d: Vec<f64>,
}

/// Permanent reference 4-wide strictly upper-triangular `f32 -> f64` Gram kernel
/// retained for unit/benchmark parity verification.
#[cfg(test)]
#[inline]
fn accumulate_upper_tri_gram_tile_f32(rows: &[&[f32]], tile_len: usize, out_upper: &mut [f64]) {
    let b = rows.len();
    let mut dst = 0usize;
    for li in 0..b {
        let ri = rows[li];
        let mut lk = li + 1;
        while lk + 4 <= b {
            let r0 = rows[lk];
            let r1 = rows[lk + 1];
            let r2 = rows[lk + 2];
            let r3 = rows[lk + 3];
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            for s in 0..tile_len {
                let a = ri[s] as f64;
                s0 += a * (r0[s] as f64);
                s1 += a * (r1[s] as f64);
                s2 += a * (r2[s] as f64);
                s3 += a * (r3[s] as f64);
            }
            out_upper[dst] += s0;
            out_upper[dst + 1] += s1;
            out_upper[dst + 2] += s2;
            out_upper[dst + 3] += s3;
            dst += 4;
            lk += 4;
        }
        while lk < b {
            let r0 = rows[lk];
            let mut s0 = 0.0_f64;
            for s in 0..tile_len {
                s0 += (ri[s] as f64) * (r0[s] as f64);
            }
            out_upper[dst] += s0;
            dst += 1;
            lk += 1;
        }
    }
}

/// Accumulate `C += A^T A` (upper triangle, col-major `tile_len x b`) via FP64 BLAS `dsyrk`.
/// Caller must hold an outer `OpenBlasThreadGuard::enter(1)` and a per-worker
/// `AccelerateWorkerThreadGuard::enter_single_threaded()` when invoked from Rayon.
#[inline]
fn dsyrk_accumulate_tile(
    a_f64: &[f64],
    b: usize,
    tile_len: usize,
    first_tile: bool,
    c_f64: &mut [f64],
) {
    let beta = if first_tile { 0.0 } else { 1.0 };
    unsafe {
        cblas_dsyrk_dispatch(
            CBLAS_COL_MAJOR,
            CBLAS_UPPER,
            CBLAS_TRANS,
            b as CblasInt,
            tile_len as CblasInt,
            1.0,
            a_f64.as_ptr(),
            tile_len as CblasInt,
            beta,
            c_f64.as_mut_ptr(),
            b as CblasInt,
        );
    }
}

#[inline]
fn extract_upper_tri_from_col_major(c_f64: &[f64], b: usize, out_upper: &mut [f64]) {
    let mut dst = 0usize;
    for li in 0..b {
        for lk in (li + 1)..b {
            out_upper[dst] = c_f64[lk * b + li];
            dst += 1;
        }
    }
}

fn compute_upper_tri_gram_from_dense_rows(
    m_dense: &[f32],
    n: usize,
    indices: &[usize],
    scratch: &mut GramBlockScratch,
    out_upper: &mut [f64],
) {
    let b = indices.len();
    if b <= 1 {
        return;
    }
    let tile_cap = n.min(BLOCK_GRAM_TILE_N);
    scratch.a_f64.resize(b * tile_cap, 0.0);
    scratch.c_f64.resize(b * b, 0.0);
    let mut tile_start = 0usize;
    while tile_start < n {
        let tile_len = (n - tile_start).min(BLOCK_GRAM_TILE_N);
        for (li, &j) in indices.iter().enumerate() {
            let src = &m_dense[j * n + tile_start..j * n + tile_start + tile_len];
            let dst = &mut scratch.a_f64[li * tile_len..(li + 1) * tile_len];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s as f64;
            }
        }
        dsyrk_accumulate_tile(
            &scratch.a_f64[..b * tile_len],
            b,
            tile_len,
            tile_start == 0,
            &mut scratch.c_f64[..b * b],
        );
        tile_start += tile_len;
    }
    extract_upper_tri_from_col_major(&scratch.c_f64[..b * b], b, out_upper);
}

fn compute_upper_tri_gram_from_block_f32(
    marker_block: &[f32],
    n: usize,
    sub_start: usize,
    sub_len: usize,
    scratch: &mut GramBlockScratch,
    out_upper: &mut [f64],
) {
    if sub_len <= 1 {
        return;
    }
    let tile_cap = n.min(BLOCK_GRAM_TILE_N);
    scratch.a_f64.resize(sub_len * tile_cap, 0.0);
    scratch.c_f64.resize(sub_len * sub_len, 0.0);
    let mut tile_start = 0usize;
    while tile_start < n {
        let tile_len = (n - tile_start).min(BLOCK_GRAM_TILE_N);
        for li in 0..sub_len {
            let offset = sub_start + li;
            let src = &marker_block[offset * n + tile_start..offset * n + tile_start + tile_len];
            let dst = &mut scratch.a_f64[li * tile_len..(li + 1) * tile_len];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s as f64;
            }
        }
        dsyrk_accumulate_tile(
            &scratch.a_f64[..sub_len * tile_len],
            sub_len,
            tile_len,
            tile_start == 0,
            &mut scratch.c_f64[..sub_len * sub_len],
        );
        tile_start += tile_len;
    }
    extract_upper_tri_from_col_major(&scratch.c_f64[..sub_len * sub_len], sub_len, out_upper);
}

/// Tiled FP64 BLAS `dsyrk` Gram builder for packed 2-bit blocks (used for blocks containing
/// missing `01` entries, sample-subsetted queries, or very large `n`).
#[allow(clippy::too_many_arguments)]
fn compute_upper_tri_gram_packed_2bit_dsyrk(
    packed_block: &[u8],
    bps: usize,
    row_start: usize,
    sub_start: usize,
    sub_len: usize,
    spec: &Bayes2BitDirectSpec,
    n: usize,
    scratch: &mut GramBlockScratch,
    out_upper: &mut [f64],
) {
    let tile_cap = n.min(BLOCK_GRAM_TILE_N);
    scratch.a_f64.resize(sub_len * tile_cap, 0.0);
    scratch.c_f64.resize(sub_len * sub_len, 0.0);
    let mut tile_start = 0usize;
    while tile_start < n {
        let tile_len = (n - tile_start).min(BLOCK_GRAM_TILE_N);
        for li in 0..sub_len {
            let offset = sub_start + li;
            let j = row_start + offset;
            let row_bytes = &packed_block[offset * bps..(offset + 1) * bps];
            let lut = &spec.luts[j];
            let lut64 = [lut[0] as f64, lut[1] as f64, lut[2] as f64, lut[3] as f64];
            let dst = &mut scratch.a_f64[li * tile_len..(li + 1) * tile_len];
            if spec.full_sample_fast {
                let b0 = tile_start / 4;
                let full_bytes = tile_len / 4;
                for b_local in 0..full_bytes {
                    let byte = row_bytes[b0 + b_local];
                    let base = b_local * 4;
                    dst[base] = lut64[(byte & 3) as usize];
                    dst[base + 1] = lut64[((byte >> 2) & 3) as usize];
                    dst[base + 2] = lut64[((byte >> 4) & 3) as usize];
                    dst[base + 3] = lut64[((byte >> 6) & 3) as usize];
                }
                let rem_start = full_bytes * 4;
                if rem_start < tile_len {
                    let byte = row_bytes[b0 + full_bytes];
                    for r_local in rem_start..tile_len {
                        let code = ((byte >> ((r_local & 3) << 1)) & 3) as usize;
                        dst[r_local] = lut64[code];
                    }
                }
            } else {
                let s_indices = &spec.sample_indices[tile_start..tile_start + tile_len];
                for (d, &sample_idx) in dst.iter_mut().zip(s_indices.iter()) {
                    let byte = row_bytes[sample_idx >> 2];
                    let code = ((byte >> ((sample_idx & 3) << 1)) & 3) as usize;
                    *d = lut64[code];
                }
            }
        }
        dsyrk_accumulate_tile(
            &scratch.a_f64[..sub_len * tile_len],
            sub_len,
            tile_len,
            tile_start == 0,
            &mut scratch.c_f64[..sub_len * sub_len],
        );
        tile_start += tile_len;
    }
    extract_upper_tri_from_col_major(&scratch.c_f64[..sub_len * sub_len], sub_len, out_upper);
}

/// Exact LUT-preserving 2-bit bitplane popcount Gram kernel (P1.3a-1) with automatic
/// FP64 BLAS `dsyrk` fallback when missing `01` genotypes, sample subsetting, or huge `n`
/// are present.
#[allow(clippy::too_many_arguments)]
fn compute_upper_tri_gram_from_packed_2bit(
    packed_block: &[u8],
    bps: usize,
    row_start: usize,
    sub_start: usize,
    sub_len: usize,
    spec: &Bayes2BitDirectSpec,
    n: usize,
    scratch: &mut GramBlockScratch,
    out_upper: &mut [f64],
) -> PackedGramKernelUsed {
    if sub_len <= 1 {
        return PackedGramKernelUsed::Trivial;
    }
    let n_words = n.div_ceil(64);
    if !spec.full_sample_fast {
        compute_upper_tri_gram_packed_2bit_dsyrk(
            packed_block,
            bps,
            row_start,
            sub_start,
            sub_len,
            spec,
            n,
            scratch,
            out_upper,
        );
        return PackedGramKernelUsed::DsyrkSubset;
    }
    if n_words > BLOCK_GRAM_POPCNT_MAX_WORDS {
        compute_upper_tri_gram_packed_2bit_dsyrk(
            packed_block,
            bps,
            row_start,
            sub_start,
            sub_len,
            spec,
            n,
            scratch,
            out_upper,
        );
        return PackedGramKernelUsed::DsyrkLargeN;
    }

    let tail_bits = n & 63;
    let tail_mask = if tail_bits == 0 {
        u64::MAX
    } else {
        (1u64 << tail_bits) - 1
    };
    scratch.is1_u64.resize(sub_len * n_words, 0);
    scratch.is2_u64.resize(sub_len * n_words, 0);
    scratch.c0.resize(sub_len, 0.0);
    scratch.d1.resize(sub_len, 0.0);
    scratch.d2.resize(sub_len, 0.0);
    scratch.sum_d.resize(sub_len, 0.0);
    let mut any_missing = false;

    for li in 0..sub_len {
        let offset = sub_start + li;
        let j = row_start + offset;
        let row_bytes = &packed_block[offset * bps..(offset + 1) * bps];
        let lut = &spec.luts[j];
        let v0 = lut[0] as f64;
        let vd1 = (lut[2] as f64) - v0;
        let vd2 = (lut[3] as f64) - v0;
        scratch.c0[li] = v0;
        scratch.d1[li] = vd1;
        scratch.d2[li] = vd2;
        let w1_slice = &mut scratch.is1_u64[li * n_words..(li + 1) * n_words];
        let w2_slice = &mut scratch.is2_u64[li * n_words..(li + 1) * n_words];
        let mut cnt1 = 0u64;
        let mut cnt2 = 0u64;
        let mut miss_acc = 0u64;
        for w in 0..n_words {
            let b_start = w * 16;
            let b_end = (b_start + 16).min(bps);
            let mut w1 = 0u64;
            let mut w2 = 0u64;
            let mut wm = 0u64;
            for (k, &byte) in row_bytes[b_start..b_end].iter().enumerate() {
                let (m1, m2, mm) = BYTE_BITPLANE_LUT[byte as usize];
                let sh = k * 4;
                w1 |= (m1 as u64) << sh;
                w2 |= (m2 as u64) << sh;
                wm |= (mm as u64) << sh;
            }
            if w + 1 == n_words {
                w1 &= tail_mask;
                w2 &= tail_mask;
                wm &= tail_mask;
            }
            w1_slice[w] = w1;
            w2_slice[w] = w2;
            cnt1 += w1.count_ones() as u64;
            cnt2 += w2.count_ones() as u64;
            miss_acc |= wm;
        }
        if miss_acc != 0 {
            any_missing = true;
            break;
        }
        scratch.sum_d[li] = vd1 * (cnt1 as f64) + vd2 * (cnt2 as f64);
    }

    if any_missing {
        compute_upper_tri_gram_packed_2bit_dsyrk(
            packed_block,
            bps,
            row_start,
            sub_start,
            sub_len,
            spec,
            n,
            scratch,
            out_upper,
        );
        return PackedGramKernelUsed::DsyrkMissing;
    }

    let nf = n as f64;
    let mut dst = 0usize;
    for li in 0..sub_len {
        let a1 = &scratch.is1_u64[li * n_words..(li + 1) * n_words];
        let a2 = &scratch.is2_u64[li * n_words..(li + 1) * n_words];
        let c0i = scratch.c0[li];
        let d1i = scratch.d1[li];
        let d2i = scratch.d2[li];
        let sdi = scratch.sum_d[li];
        for lk in (li + 1)..sub_len {
            let b1 = &scratch.is1_u64[lk * n_words..(lk + 1) * n_words];
            let b2 = &scratch.is2_u64[lk * n_words..(lk + 1) * n_words];
            let mut n11 = 0u64;
            let mut n12 = 0u64;
            let mut n21 = 0u64;
            let mut n22 = 0u64;
            for w in 0..n_words {
                let x1 = a1[w];
                let x2 = a2[w];
                let y1 = b1[w];
                let y2 = b2[w];
                n11 += (x1 & y1).count_ones() as u64;
                n12 += (x1 & y2).count_ones() as u64;
                n21 += (x2 & y1).count_ones() as u64;
                n22 += (x2 & y2).count_ones() as u64;
            }
            let c0k = scratch.c0[lk];
            let d1k = scratch.d1[lk];
            let d2k = scratch.d2[lk];
            let sdk = scratch.sum_d[lk];
            out_upper[dst] = nf * c0i * c0k
                + c0i * sdk
                + c0k * sdi
                + (d1i * d1k) * (n11 as f64)
                + (d1i * d2k) * (n12 as f64)
                + (d2i * d1k) * (n21 as f64)
                + (d2i * d2k) * (n22 as f64);
            dst += 1;
        }
    }
    PackedGramKernelUsed::Popcount
}

fn build_block_gram_cache_with_limit<B: BayesMarkerBackend>(
    backend: &mut B,
    dense_matrix: Option<&[f32]>,
    scan_indices: Option<&[usize]>,
    fused_2bit_spec: Option<&Bayes2BitDirectSpec>,
    requested_block_size: usize,
    max_bytes: usize,
) -> Result<Option<BlockGramCache>, String> {
    let n = backend.n_samples();
    let p = backend.n_markers();
    if p < 2 {
        return Ok(None);
    }
    let is_dense = dense_matrix.is_some() && scan_indices.is_some();
    let effective_b = if is_dense {
        requested_block_size.min(p)
    } else {
        requested_block_size.min(p).min(backend.block_rows().max(1))
    };
    if effective_b < 2 {
        return Ok(None);
    }
    let backend_chunk = if is_dense {
        None
    } else {
        Some(backend.block_rows().max(1))
    };
    let (expected_elems, expected_blocks, est_bytes) =
        estimate_block_gram_layout(p, effective_b, backend_chunk);
    if est_bytes > max_bytes {
        return Ok(None);
    }

    let mut upper_tri: Vec<f64> = Vec::new();
    let mut block_offsets: Vec<usize> = Vec::new();
    let mut block_lens: Vec<usize> = Vec::new();
    if upper_tri.try_reserve_exact(expected_elems).is_err()
        || block_offsets.try_reserve_exact(expected_blocks).is_err()
        || block_lens.try_reserve_exact(expected_blocks).is_err()
    {
        return Ok(None);
    }
    if gram_cache_capacity_bytes(
        upper_tri.capacity(),
        block_offsets.capacity(),
        block_lens.capacity(),
    ) > max_bytes
    {
        return Ok(None);
    }

    let par_pool: Option<Arc<rayon::ThreadPool>> = backend.thread_pool().cloned();
    // Keep OpenBLAS single-threaded at process scope so Rayon workers never race on global
    // OpenBLAS state; macOS Accelerate uses TLS and is guarded inside each worker thread.
    let _openblas_guard = OpenBlasThreadGuard::enter(1);

    if let (Some(m_dense), Some(order)) = (dense_matrix, scan_indices) {
        let num_blocks = p.div_ceil(effective_b);
        let mut total_elems = 0usize;
        for chunk in order.chunks(effective_b) {
            block_offsets.push(total_elems);
            block_lens.push(chunk.len());
            total_elems = total_elems.saturating_add(upper_tri_len(chunk.len()));
        }
        if total_elems > upper_tri.capacity() {
            let extra = total_elems - upper_tri.len();
            if upper_tri.try_reserve_exact(extra).is_err() {
                return Ok(None);
            }
        }
        if gram_cache_capacity_bytes(
            upper_tri.capacity(),
            block_offsets.capacity(),
            block_lens.capacity(),
        ) > max_bytes
        {
            return Ok(None);
        }
        upper_tri.resize(total_elems, 0.0);
        if p * n >= BLOCK_GS_PAR_WORK_THRESHOLD && num_blocks > 1 {
            // Build non-overlapping mutable slices for each block so Rayon can compute
            // every block's Gram matrix concurrently without synchronization.
            let mut slices: Vec<&mut [f64]> = Vec::with_capacity(num_blocks);
            let mut rest = upper_tri.as_mut_slice();
            for &len in &block_lens {
                let elems = upper_tri_len(len);
                let (head, tail) = rest.split_at_mut(elems);
                slices.push(head);
                rest = tail;
            }
            run_in_pool(par_pool.as_ref(), || {
                slices.into_par_iter().enumerate().for_each_init(
                    || {
                        (
                            GramBlockScratch::default(),
                            AccelerateWorkerThreadGuard::enter_single_threaded(),
                        )
                    },
                    |(scratch, _accel_guard), (blk_idx, out_upper)| {
                        let start = blk_idx * effective_b;
                        let end = (start + effective_b).min(p);
                        compute_upper_tri_gram_from_dense_rows(
                            m_dense,
                            n,
                            &order[start..end],
                            scratch,
                            out_upper,
                        );
                    },
                );
            });
        } else {
            let _accel_guard = AccelerateWorkerThreadGuard::enter_single_threaded();
            let mut scratch = GramBlockScratch::default();
            for (blk_idx, chunk) in order.chunks(effective_b).enumerate() {
                let offset = block_offsets[blk_idx];
                let elems = upper_tri_len(chunk.len());
                compute_upper_tri_gram_from_dense_rows(
                    m_dense,
                    n,
                    chunk,
                    &mut scratch,
                    &mut upper_tri[offset..offset + elems],
                );
            }
        }
        let bytes = gram_cache_capacity_bytes(
            upper_tri.capacity(),
            block_offsets.capacity(),
            block_lens.capacity(),
        );
        if bytes > max_bytes {
            return Ok(None);
        }
        return Ok(Some(BlockGramCache {
            block_size: effective_b,
            upper_tri,
            block_offsets,
            block_lens,
            bytes,
            gram_popcount_blocks: 0,
            gram_dsyrk_missing_blocks: 0,
            gram_dsyrk_subset_blocks: 0,
            gram_dsyrk_large_n_blocks: 0,
        }));
    }

    let mut budget_fallback = false;
    let popcount_blocks = std::sync::atomic::AtomicUsize::new(0);
    let dsyrk_missing_blocks = std::sync::atomic::AtomicUsize::new(0);
    let dsyrk_subset_blocks = std::sync::atomic::AtomicUsize::new(0);
    let dsyrk_large_n_blocks = std::sync::atomic::AtomicUsize::new(0);
    let record_packed_kernel = |used: PackedGramKernelUsed| match used {
        PackedGramKernelUsed::Trivial => {}
        PackedGramKernelUsed::Popcount => {
            popcount_blocks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        PackedGramKernelUsed::DsyrkMissing => {
            dsyrk_missing_blocks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        PackedGramKernelUsed::DsyrkSubset => {
            dsyrk_subset_blocks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        PackedGramKernelUsed::DsyrkLargeN => {
            dsyrk_large_n_blocks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    };
    let iter_res = if let Some(spec) = fused_2bit_spec {
        backend.for_each_packed_2bit_block(|row_start, row_end, packed_block, bps| {
            let chunk_rows = row_end - row_start;
            let n_sub = chunk_rows.div_ceil(effective_b);
            let base_offset = upper_tri.len();
            let mut added_elems = 0usize;
            let mut sub_meta: Vec<(usize, usize, usize)> = Vec::with_capacity(n_sub);
            let mut sub_start = 0usize;
            while sub_start < chunk_rows {
                let sub_len = (chunk_rows - sub_start).min(effective_b);
                let elems = upper_tri_len(sub_len);
                sub_meta.push((sub_start, sub_len, elems));
                added_elems = added_elems.saturating_add(elems);
                sub_start += sub_len;
            }
            let needed_elems = base_offset.saturating_add(added_elems);
            if needed_elems > upper_tri.capacity() {
                let extra = needed_elems - upper_tri.len();
                if upper_tri.try_reserve_exact(extra).is_err() {
                    budget_fallback = true;
                    return Err(GRAM_BUDGET_FALLBACK_SENTINEL.to_string());
                }
            }
            if block_offsets.len().saturating_add(n_sub) > block_offsets.capacity()
                && block_offsets.try_reserve_exact(n_sub).is_err()
            {
                budget_fallback = true;
                return Err(GRAM_BUDGET_FALLBACK_SENTINEL.to_string());
            }
            if block_lens.len().saturating_add(n_sub) > block_lens.capacity()
                && block_lens.try_reserve_exact(n_sub).is_err()
            {
                budget_fallback = true;
                return Err(GRAM_BUDGET_FALLBACK_SENTINEL.to_string());
            }
            if gram_cache_capacity_bytes(
                upper_tri.capacity(),
                block_offsets.capacity(),
                block_lens.capacity(),
            ) > max_bytes
            {
                budget_fallback = true;
                return Err(GRAM_BUDGET_FALLBACK_SENTINEL.to_string());
            }
            let mut local_off = 0usize;
            for &(_, sub_len, elems) in &sub_meta {
                block_offsets.push(base_offset + local_off);
                block_lens.push(sub_len);
                local_off += elems;
            }
            upper_tri.resize(needed_elems, 0.0);
            let chunk_slice = &mut upper_tri[base_offset..needed_elems];
            if chunk_rows * n >= BLOCK_GS_PAR_WORK_THRESHOLD && n_sub > 1 {
                let mut slices: Vec<&mut [f64]> = Vec::with_capacity(n_sub);
                let mut rest = chunk_slice;
                for &(_, _, elems) in &sub_meta {
                    let (head, tail) = rest.split_at_mut(elems);
                    slices.push(head);
                    rest = tail;
                }
                run_in_pool(par_pool.as_ref(), || {
                    slices
                        .into_par_iter()
                        .zip(sub_meta.par_iter())
                        .for_each_init(
                            || {
                                (
                                    GramBlockScratch::default(),
                                    AccelerateWorkerThreadGuard::enter_single_threaded(),
                                )
                            },
                            |(scratch, _accel_guard), (out_upper, &(s_start, s_len, _))| {
                                let used = compute_upper_tri_gram_from_packed_2bit(
                                    packed_block,
                                    bps,
                                    row_start,
                                    s_start,
                                    s_len,
                                    spec,
                                    n,
                                    scratch,
                                    out_upper,
                                );
                                record_packed_kernel(used);
                            },
                        );
                });
            } else {
                let _accel_guard = AccelerateWorkerThreadGuard::enter_single_threaded();
                let mut scratch = GramBlockScratch::default();
                let mut local_off = 0usize;
                for &(s_start, s_len, elems) in &sub_meta {
                    let used = compute_upper_tri_gram_from_packed_2bit(
                        packed_block,
                        bps,
                        row_start,
                        s_start,
                        s_len,
                        spec,
                        n,
                        &mut scratch,
                        &mut chunk_slice[local_off..local_off + elems],
                    );
                    record_packed_kernel(used);
                    local_off += elems;
                }
            }
            Ok(())
        })
    } else {
        backend.for_each_block(|row_start, row_end, marker_block| {
            let chunk_rows = row_end - row_start;
            let n_sub = chunk_rows.div_ceil(effective_b);
            let base_offset = upper_tri.len();
            let mut added_elems = 0usize;
            let mut sub_meta: Vec<(usize, usize, usize)> = Vec::with_capacity(n_sub);
            let mut sub_start = 0usize;
            while sub_start < chunk_rows {
                let sub_len = (chunk_rows - sub_start).min(effective_b);
                let elems = upper_tri_len(sub_len);
                sub_meta.push((sub_start, sub_len, elems));
                added_elems = added_elems.saturating_add(elems);
                sub_start += sub_len;
            }
            let needed_elems = base_offset.saturating_add(added_elems);
            if needed_elems > upper_tri.capacity() {
                let extra = needed_elems - upper_tri.len();
                if upper_tri.try_reserve_exact(extra).is_err() {
                    budget_fallback = true;
                    return Err(GRAM_BUDGET_FALLBACK_SENTINEL.to_string());
                }
            }
            if block_offsets.len().saturating_add(n_sub) > block_offsets.capacity()
                && block_offsets.try_reserve_exact(n_sub).is_err()
            {
                budget_fallback = true;
                return Err(GRAM_BUDGET_FALLBACK_SENTINEL.to_string());
            }
            if block_lens.len().saturating_add(n_sub) > block_lens.capacity()
                && block_lens.try_reserve_exact(n_sub).is_err()
            {
                budget_fallback = true;
                return Err(GRAM_BUDGET_FALLBACK_SENTINEL.to_string());
            }
            if gram_cache_capacity_bytes(
                upper_tri.capacity(),
                block_offsets.capacity(),
                block_lens.capacity(),
            ) > max_bytes
            {
                budget_fallback = true;
                return Err(GRAM_BUDGET_FALLBACK_SENTINEL.to_string());
            }
            let mut local_off = 0usize;
            for &(_, sub_len, elems) in &sub_meta {
                block_offsets.push(base_offset + local_off);
                block_lens.push(sub_len);
                local_off += elems;
            }
            upper_tri.resize(needed_elems, 0.0);
            let chunk_slice = &mut upper_tri[base_offset..needed_elems];
            if chunk_rows * n >= BLOCK_GS_PAR_WORK_THRESHOLD && n_sub > 1 {
                let mut slices: Vec<&mut [f64]> = Vec::with_capacity(n_sub);
                let mut rest = chunk_slice;
                for &(_, _, elems) in &sub_meta {
                    let (head, tail) = rest.split_at_mut(elems);
                    slices.push(head);
                    rest = tail;
                }
                run_in_pool(par_pool.as_ref(), || {
                    slices
                        .into_par_iter()
                        .zip(sub_meta.par_iter())
                        .for_each_init(
                            || {
                                (
                                    GramBlockScratch::default(),
                                    AccelerateWorkerThreadGuard::enter_single_threaded(),
                                )
                            },
                            |(scratch, _accel_guard), (out_upper, &(s_start, s_len, _))| {
                                compute_upper_tri_gram_from_block_f32(
                                    marker_block,
                                    n,
                                    s_start,
                                    s_len,
                                    scratch,
                                    out_upper,
                                );
                            },
                        );
                });
            } else {
                let _accel_guard = AccelerateWorkerThreadGuard::enter_single_threaded();
                let mut scratch = GramBlockScratch::default();
                let mut local_off = 0usize;
                for &(s_start, s_len, elems) in &sub_meta {
                    compute_upper_tri_gram_from_block_f32(
                        marker_block,
                        n,
                        s_start,
                        s_len,
                        &mut scratch,
                        &mut chunk_slice[local_off..local_off + elems],
                    );
                    local_off += elems;
                }
            }
            Ok(())
        })
    };
    if let Err(err) = iter_res {
        if budget_fallback {
            return Ok(None);
        }
        return Err(err);
    }

    let bytes = gram_cache_capacity_bytes(
        upper_tri.capacity(),
        block_offsets.capacity(),
        block_lens.capacity(),
    );
    if bytes > max_bytes {
        return Ok(None);
    }
    Ok(Some(BlockGramCache {
        block_size: effective_b,
        upper_tri,
        block_offsets,
        block_lens,
        bytes,
        gram_popcount_blocks: popcount_blocks.into_inner(),
        gram_dsyrk_missing_blocks: dsyrk_missing_blocks.into_inner(),
        gram_dsyrk_subset_blocks: dsyrk_subset_blocks.into_inner(),
        gram_dsyrk_large_n_blocks: dsyrk_large_n_blocks.into_inner(),
    }))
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
    if let Some(mts) = config.max_total_sweeps {
        if mts < config.max_iter {
            return Err("BayesR VI max_total_sweeps must be >= max_iter".to_string());
        }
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

    #[cfg(test)]
    let t_init_stats = vi_profile_enabled().then(std::time::Instant::now);
    let mut fused_2bit_spec = backend.fused_2bit_spec();
    if let Some(ref mut spec) = fused_2bit_spec {
        spec.ensure_luts_f64();
    }
    let (x2, mean_x, msx) = if let Some(ref spec) = fused_2bit_spec {
        let (x2, mean_x) = compute_x2_mean_x_2bit(backend, spec, n, p)?;
        let msx = x2.iter().sum::<f64>() / (n as f64) - mean_x.iter().map(|v| v * v).sum::<f64>();
        (x2, mean_x, msx)
    } else {
        marker_sufficient_stats(backend, n, p)?
    };
    #[cfg(test)]
    if let Some(t0) = t_init_stats {
        let ns = t0.elapsed().as_nanos() as u64;
        vi_profile_add(|p| p.init_stats_ns = p.init_stats_ns.saturating_add(ns));
    }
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

    if config.block_gs_size == Some(0) {
        return Err("BayesR VI block_gs_size must be >= 1 when specified".to_string());
    }
    let scan_indices = if dense_matrix.is_some() {
        Some(build_scan_order(p, config.scan_order))
    } else {
        None
    };
    #[cfg(test)]
    let t_gram_pre = vi_profile_enabled().then(std::time::Instant::now);
    let block_gram_cache = match config.block_gs_size {
        Some(b) if b >= 2 => build_block_gram_cache_with_limit(
            backend,
            dense_matrix,
            scan_indices.as_deref(),
            fused_2bit_spec.as_ref(),
            b,
            BLOCK_GRAM_CACHE_MAX_BYTES,
        )?,
        _ => None,
    };
    #[cfg(test)]
    if let Some(t0) = t_gram_pre {
        let ns = t0.elapsed().as_nanos() as u64;
        let eff_b = block_gram_cache.as_ref().map_or(0, |c| c.block_size);
        let detected_backend = if dense_matrix.is_some() {
            ViProfileBackend::Dense
        } else if fused_2bit_spec.is_some() {
            ViProfileBackend::Fused2Bit
        } else {
            ViProfileBackend::DecodedBlock
        };
        vi_profile_add(|p| {
            p.gram_precompute_ns = p.gram_precompute_ns.saturating_add(ns);
            p.effective_block_size = eff_b;
            if p.backend.is_none() {
                p.backend = Some(detected_backend);
            }
        });
    }
    let gram_cache_bytes = block_gram_cache.as_ref().map_or(0, |c| c.bytes);
    let gram_popcount_blocks = block_gram_cache
        .as_ref()
        .map_or(0, |c| c.gram_popcount_blocks);
    let gram_dsyrk_missing_blocks = block_gram_cache
        .as_ref()
        .map_or(0, |c| c.gram_dsyrk_missing_blocks);
    let gram_dsyrk_subset_blocks = block_gram_cache
        .as_ref()
        .map_or(0, |c| c.gram_dsyrk_subset_blocks);
    let gram_dsyrk_large_n_blocks = block_gram_cache
        .as_ref()
        .map_or(0, |c| c.gram_dsyrk_large_n_blocks);
    let mut block_gs_scratch = block_gram_cache
        .as_ref()
        .map(|c| ExactBlockGsScratch::new(c.block_size));

    let mut elbo_trace = Vec::with_capacity(config.max_iter.min(1024));
    let mut elbo_sweep_indices = Vec::with_capacity(config.max_iter.min(1024));
    let mut max_elbo_drop = 0.0_f64;
    let mut converged = false;
    let mut actual_iterations = 0usize;
    let mut squarem_accepted_steps = 0usize;
    let mut squarem_rejected_steps = 0usize;
    let mut squarem_trial_sweeps = 0usize;
    let mut squarem_invalid_proposals = 0usize;
    let mut squarem_backup_bytes = 0usize;
    let mut squarem_backup: Option<BayesRViState> = None;
    let use_squarem = config.hyperparam_accel != HyperparamAccel::None;
    let mut squarem_cycle_pos = 0usize;
    let mut consecutive_rejects = 0usize;
    let mut cooldown_cycles = 0usize;
    let mut theta0 = [0.0_f64; 4];
    let mut theta1 = [0.0_f64; 4];
    let mut theta_dim = 0usize;

    while actual_iterations < config.max_iter {
        if use_squarem && squarem_cycle_pos == 0 {
            let (t0, dim) = pack_squarem_theta(&state, config);
            theta0 = t0;
            theta_dim = dim;
        }

        actual_iterations += 1;
        let iter = actual_iterations;
        let (elbo, max_beta_change) = run_full_cavi_em_step(
            backend,
            dense_matrix,
            scan_indices.as_deref(),
            fused_2bit_spec.as_ref(),
            block_gram_cache.as_ref(),
            block_gs_scratch.as_mut(),
            y,
            x,
            q,
            &x2,
            &x2_x,
            prior_ss_e,
            s0_lambda2,
            include_sigma_e2_prior,
            include_sigma_lambda2_prior,
            include_pi_prior,
            iter,
            config,
            &mut state,
            None,
        )?;
        elbo_trace.push(elbo);
        elbo_sweep_indices.push(iter);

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

        // Convergence is always verified on an ordinary (unextrapolated) full CAVI-EM sweep.
        if elbo_delta <= conv_tol && max_beta_change <= config.beta_tol {
            converged = true;
            break;
        }

        if use_squarem && theta_dim > 0 {
            if squarem_cycle_pos == 0 {
                let (t1, _) = pack_squarem_theta(&state, config);
                theta1 = t1;
                squarem_cycle_pos = 1;
            } else {
                let (theta2, _) = pack_squarem_theta(&state, config);
                squarem_cycle_pos = 0;
                if cooldown_cycles > 0 {
                    cooldown_cycles -= 1;
                } else if actual_iterations < config.max_iter {
                    if let Some(theta_prop) =
                        compute_squarem_proposal(&theta0, &theta1, &theta2, theta_dim)
                    {
                        match resolve_squarem_theta(&state, &theta_prop, config) {
                            Ok((prop_pi, prop_sigma_lambda2)) => {
                                // Reuse a single pre-allocated rollback buffer in place via
                                // `copy_from_state` so repeated trials never reallocate.
                                let backup = match squarem_backup.as_mut() {
                                    Some(buf) => {
                                        buf.copy_from_state(&state);
                                        buf
                                    }
                                    None => squarem_backup.insert(state.clone()),
                                };
                                squarem_backup_bytes =
                                    squarem_backup_bytes.max(backup.allocated_bytes());

                                state.pi = prop_pi;
                                state.sigma_lambda2 = prop_sigma_lambda2;

                                // Every SQUAREM stabilizing trial sweep is accounted for in
                                // `actual_iterations`, `full_sweeps`, `squarem_trial_sweeps`,
                                // and `genotype_rows_read`.
                                actual_iterations += 1;
                                squarem_trial_sweeps += 1;
                                let trial_iter = actual_iterations;
                                let trial_res = run_full_cavi_em_step(
                                    backend,
                                    dense_matrix,
                                    scan_indices.as_deref(),
                                    fused_2bit_spec.as_ref(),
                                    block_gram_cache.as_ref(),
                                    block_gs_scratch.as_mut(),
                                    y,
                                    x,
                                    q,
                                    &x2,
                                    &x2_x,
                                    prior_ss_e,
                                    s0_lambda2,
                                    include_sigma_e2_prior,
                                    include_sigma_lambda2_prior,
                                    include_pi_prior,
                                    trial_iter,
                                    config,
                                    &mut state,
                                    None,
                                );
                                match trial_res {
                                    Ok((elbo_trial, _)) if elbo_trial >= prev_elbo => {
                                        squarem_accepted_steps += 1;
                                        consecutive_rejects = 0;
                                        elbo_trace.push(elbo_trial);
                                        elbo_sweep_indices.push(trial_iter);
                                        prev_elbo = elbo_trial;
                                    }
                                    Ok(_) => {
                                        squarem_rejected_steps += 1;
                                        consecutive_rejects += 1;
                                        if consecutive_rejects >= SQUAREM_COOLDOWN_REJECT_TRIGGER {
                                            cooldown_cycles = SQUAREM_COOLDOWN_SKIP_CYCLES;
                                            consecutive_rejects = 0;
                                        }
                                        // O(1) zero-allocation rollback via pointer swap.
                                        std::mem::swap(&mut state, backup);
                                    }
                                    // Never swallow backend I/O, decode, or numerical errors.
                                    Err(err) => return Err(err),
                                }
                            }
                            Err(_) => {
                                squarem_invalid_proposals += 1;
                            }
                        }
                    }
                }
            }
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

    let stop_reason = if converged {
        BayesRViStopReason::Converged
    } else {
        BayesRViStopReason::MaxFullSweeps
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
        elbo_sweep_indices,
        max_elbo_drop,
        converged,
        stop_reason,
        max_full_sweeps: config.max_iter,
        max_total_sweeps: config.max_total_sweeps.unwrap_or(config.max_iter),
        actual_iterations,
        full_sweeps: actual_iterations,
        active_sweeps: 0,
        final_active_size: p,
        mean_active_size: p as f64,
        reentry_count: 0,
        cache_refreshes: 0,
        genotype_rows_read: actual_iterations.saturating_mul(p),
        cache_bytes_peak: 0,
        hyperparam_accel: config.hyperparam_accel,
        squarem_accepted_steps,
        squarem_rejected_steps,
        squarem_trial_sweeps,
        squarem_invalid_proposals,
        squarem_backup_bytes,
        gram_cache_bytes,
        gram_popcount_blocks,
        gram_dsyrk_missing_blocks,
        gram_dsyrk_subset_blocks,
        gram_dsyrk_large_n_blocks,
        solver: BayesRSolver::Vi,
    })
}

/// Pack active hyperparameters into an unconstrained vector for SQUAREM.
fn pack_squarem_theta(state: &BayesRViState, config: &BayesRViConfig) -> ([f64; 4], usize) {
    let mut theta = [0.0_f64; 4];
    let mut dim = 0usize;
    match config.hyperparam_accel {
        HyperparamAccel::None => return (theta, 0),
        HyperparamAccel::SquaremPi => {
            if config.update_pi {
                let log_pi0 = state.pi[0].max(PI_FLOOR).ln();
                for k in 1..BAYESR_VI_COMPONENTS {
                    theta[dim] = (state.pi[k].max(PI_FLOOR).ln() - log_pi0)
                        .clamp(-SQUAREM_LOG_RATIO_CLAMP, SQUAREM_LOG_RATIO_CLAMP);
                    dim += 1;
                }
            }
        }
        HyperparamAccel::SquaremPiLambda => {
            if config.update_pi {
                let log_pi0 = state.pi[0].max(PI_FLOOR).ln();
                for k in 1..BAYESR_VI_COMPONENTS {
                    theta[dim] = (state.pi[k].max(PI_FLOOR).ln() - log_pi0)
                        .clamp(-SQUAREM_LOG_RATIO_CLAMP, SQUAREM_LOG_RATIO_CLAMP);
                    dim += 1;
                }
            }
            if config.update_sigma_lambda2 {
                theta[dim] = state
                    .sigma_lambda2
                    .max(VAR_FLOOR)
                    .ln()
                    .clamp(SQUAREM_LOG_VAR_MIN, SQUAREM_LOG_VAR_MAX);
                dim += 1;
            }
        }
    }
    (theta, dim)
}

/// Compute a Varadhan-Roland S3 SQUAREM proposal from three consecutive points
/// `(theta0, theta1, theta2)` in unconstrained hyperparameter space.
fn compute_squarem_proposal(
    theta0: &[f64; 4],
    theta1: &[f64; 4],
    theta2: &[f64; 4],
    dim: usize,
) -> Option<[f64; 4]> {
    let mut r = [0.0_f64; 4];
    let mut v = [0.0_f64; 4];
    let mut r_norm2 = 0.0_f64;
    let mut v_norm2 = 0.0_f64;
    for i in 0..dim {
        let ri = theta1[i] - theta0[i];
        let vi = (theta2[i] - theta1[i]) - ri;
        r[i] = ri;
        v[i] = vi;
        r_norm2 += ri * ri;
        v_norm2 += vi * vi;
    }
    if !(r_norm2.is_finite() && v_norm2.is_finite()) || r_norm2 <= 1.0e-24 || v_norm2 <= 1.0e-24 {
        return None;
    }
    let alpha = -(r_norm2 / v_norm2).sqrt();
    if !alpha.is_finite() || alpha >= SQUAREM_MIN_STEP {
        return None;
    }
    let alpha = alpha.max(SQUAREM_MAX_STEP);
    let mut prop = [0.0_f64; 4];
    for i in 0..dim {
        let val = theta0[i] - 2.0 * alpha * r[i] + alpha * alpha * v[i];
        if !val.is_finite() {
            return None;
        }
        prop[i] = val;
    }
    Some(prop)
}

/// Validate and map an unconstrained SQUAREM proposal back onto valid BayesR
/// hyperparameters without mutating `state`.
fn resolve_squarem_theta(
    state: &BayesRViState,
    theta: &[f64; 4],
    config: &BayesRViConfig,
) -> Result<([f64; BAYESR_VI_COMPONENTS], f64), String> {
    let mut idx = 0usize;
    let mut out_pi = state.pi;
    let mut out_sigma_lambda2 = state.sigma_lambda2;
    let update_pi_coord = matches!(
        config.hyperparam_accel,
        HyperparamAccel::SquaremPi | HyperparamAccel::SquaremPiLambda
    ) && config.update_pi;
    let update_lambda_coord =
        config.hyperparam_accel == HyperparamAccel::SquaremPiLambda && config.update_sigma_lambda2;

    if update_pi_coord {
        let mut logits = [0.0_f64; BAYESR_VI_COMPONENTS];
        logits[0] = 0.0;
        for k in 1..BAYESR_VI_COMPONENTS {
            if !theta[idx].is_finite() {
                return Err("SQUAREM pi proposal contains non-finite logit".to_string());
            }
            logits[k] = theta[idx].clamp(-SQUAREM_LOG_RATIO_CLAMP, SQUAREM_LOG_RATIO_CLAMP);
            idx += 1;
        }
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut new_pi = [0.0_f64; BAYESR_VI_COMPONENTS];
        let mut total = 0.0_f64;
        for k in 0..BAYESR_VI_COMPONENTS {
            let w = (logits[k] - max_l).exp();
            new_pi[k] = w;
            total += w;
        }
        if !(total.is_finite() && total > 0.0) {
            return Err("SQUAREM pi proposal failed to normalize".to_string());
        }
        let mut clamped_sum = 0.0_f64;
        for v in &mut new_pi {
            *v = (*v / total).max(PI_FLOOR);
            clamped_sum += *v;
        }
        for k in 0..BAYESR_VI_COMPONENTS {
            out_pi[k] = new_pi[k] / clamped_sum;
        }
    }

    if update_lambda_coord {
        if !theta[idx].is_finite() {
            return Err("SQUAREM sigma_lambda2 proposal is non-finite".to_string());
        }
        let log_lam = theta[idx].clamp(SQUAREM_LOG_VAR_MIN, SQUAREM_LOG_VAR_MAX);
        let new_sl2 = log_lam.exp().max(VAR_FLOOR);
        if !(new_sl2.is_finite() && new_sl2 > 0.0) {
            return Err("SQUAREM sigma_lambda2 proposal became non-finite".to_string());
        }
        out_sigma_lambda2 = new_sl2;
    }
    Ok((out_pi, out_sigma_lambda2))
}

/// Execute one complete Full CAVI-EM iteration (fixed effects, full marker E-step,
/// hyperparameter M-step, and exact ELBO evaluation).
#[allow(clippy::too_many_arguments)]
fn run_full_cavi_em_step<B: BayesMarkerBackend>(
    backend: &mut B,
    dense_matrix: Option<&[f32]>,
    scan_indices: Option<&[usize]>,
    fused_2bit_spec: Option<&Bayes2BitDirectSpec>,
    block_gram_cache: Option<&BlockGramCache>,
    block_gs_scratch: Option<&mut ExactBlockGsScratch>,
    y: &[f64],
    x: &[f64],
    q: usize,
    x2: &[f64],
    x2_x: &[f64],
    prior_ss_e: f64,
    s0_lambda2: f64,
    include_sigma_e2_prior: bool,
    include_sigma_lambda2_prior: bool,
    include_pi_prior: bool,
    iter: usize,
    config: &BayesRViConfig,
    state: &mut BayesRViState,
    mut beta_changes: Option<&mut [f64]>,
) -> Result<(f64, f64), String> {
    let n = backend.n_samples();
    let p = backend.n_markers();
    let inv_var_e = 1.0 / state.sigma_e2;

    // 1. Deterministic Gauss-Seidel update for fixed effects alpha.
    if config.update_fixed_effects {
        update_alpha_deterministic_gauss_seidel(
            x,
            n,
            q,
            inv_var_e,
            INV_VAR_B_FIXED,
            x2_x,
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

    if let Some(changes) = beta_changes.as_deref_mut() {
        changes.fill(0.0);
    }
    let mut max_beta_change = 0.0_f64;
    let sigma_e2 = state.sigma_e2;

    #[cfg(test)]
    let prof_on = vi_profile_enabled();
    #[cfg(test)]
    let t_estep_start = prof_on.then(std::time::Instant::now);
    #[cfg(test)]
    let mut prof_p1_ns = 0u64;
    #[cfg(test)]
    let mut prof_p2_ns = 0u64;
    #[cfg(test)]
    let mut prof_p3_ns = 0u64;

    if let (Some(gram), Some(scratch)) = (block_gram_cache, block_gs_scratch) {
        let par_pool: Option<Arc<rayon::ThreadPool>> = backend.thread_pool().cloned();
        let block_size = gram.block_size;
        let (dot_tasks, axpy_tasks) = resolve_block_gs_task_counts(par_pool.as_ref());
        let axpy_chunk_samples = ((n.div_ceil(axpy_tasks)).max(256) + 3) & !3;
        let dot_chunk_rows = ((block_size.div_ceil(dot_tasks)).max(4) + 3) & !3;

        if let (Some(m_dense), Some(order)) = (dense_matrix, scan_indices) {
            for (blk_idx, block_indices) in order.chunks(block_size).enumerate() {
                let b = block_indices.len();
                // Phase 1: Parallel block dot products u_B = M_B r.
                #[cfg(test)]
                let t_p1 = prof_on.then(std::time::Instant::now);
                if n * b >= BLOCK_GS_PAR_WORK_THRESHOLD {
                    let residual_ref = &state.residual;
                    run_in_pool(par_pool.as_ref(), || {
                        scratch.u_block[..b]
                            .par_chunks_mut(dot_chunk_rows)
                            .enumerate()
                            .for_each(|(c_idx, u_chunk)| {
                                let base_li = c_idx * dot_chunk_rows;
                                for (k, u_out) in u_chunk.iter_mut().enumerate() {
                                    let j = block_indices[base_li + k];
                                    let marker = &m_dense[j * n..(j + 1) * n];
                                    *u_out = dot_f64_f32(residual_ref, marker);
                                }
                            });
                    });
                } else {
                    for (li, &j) in block_indices.iter().enumerate() {
                        let marker = &m_dense[j * n..(j + 1) * n];
                        scratch.u_block[li] = dot_f64_f32(&state.residual, marker);
                    }
                }
                #[cfg(test)]
                if let Some(t0) = t_p1 {
                    prof_p1_ns = prof_p1_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                }

                // Phase 2: Exact intra-block sequential Gauss-Seidel CAVI via Gram update.
                #[cfg(test)]
                let t_p2 = prof_on.then(std::time::Instant::now);
                scratch.active_deltas.clear();
                let mut gram_row_start = gram.block_offsets[blk_idx];
                for (li, &j) in block_indices.iter().enumerate() {
                    let old_beta = state.beta_mean[j];
                    let u = scratch.u_block[li] + old_beta * x2[j];
                    let (phi_j, mu_j, s2_j, new_beta, new_m2) =
                        update_single_marker_variational(&log_pi, &tau2, u, x2[j], sigma_e2)?;
                    let delta = old_beta - new_beta;
                    let rem = b - 1 - li;
                    if delta != 0.0 {
                        scratch.active_deltas.push((li, delta));
                        let abs_delta = delta.abs();
                        if let Some(changes) = beta_changes.as_deref_mut() {
                            changes[j] = abs_delta;
                        }
                        max_beta_change = max_beta_change.max(abs_delta);
                        if rem > 0 {
                            let gram_row = &gram.upper_tri[gram_row_start..gram_row_start + rem];
                            let u_tail = &mut scratch.u_block[li + 1..b];
                            for (uk, &g) in u_tail.iter_mut().zip(gram_row.iter()) {
                                *uk += g * delta;
                            }
                        }
                    }
                    gram_row_start += rem;
                    let base = j * BAYESR_VI_COMPONENTS;
                    state.phi[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&phi_j);
                    state.cond_mean[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&mu_j);
                    state.cond_var[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&s2_j);
                    state.beta_mean[j] = new_beta;
                    state.beta_second_moment[j] = new_m2;
                }
                #[cfg(test)]
                if let Some(t0) = t_p2 {
                    prof_p2_ns = prof_p2_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                }

                // Phase 3: Parallel block residual update r <- r + M_B^T delta_B.
                #[cfg(test)]
                let t_p3 = prof_on.then(std::time::Instant::now);
                let active_deltas = &scratch.active_deltas;
                if !active_deltas.is_empty() {
                    if n * active_deltas.len() >= BLOCK_GS_PAR_WORK_THRESHOLD {
                        run_in_pool(par_pool.as_ref(), || {
                            state
                                .residual
                                .par_chunks_mut(axpy_chunk_samples)
                                .enumerate()
                                .for_each(|(c_idx, r_chunk)| {
                                    let s0 = c_idx * axpy_chunk_samples;
                                    let clen = r_chunk.len();
                                    let s1 = s0 + clen;
                                    let mut idx = 0usize;
                                    while idx + 4 <= active_deltas.len() {
                                        let (li0, d0) = active_deltas[idx];
                                        let (li1, d1) = active_deltas[idx + 1];
                                        let (li2, d2) = active_deltas[idx + 2];
                                        let (li3, d3) = active_deltas[idx + 3];
                                        let m0 = &m_dense[block_indices[li0] * n + s0
                                            ..block_indices[li0] * n + s1];
                                        let m1 = &m_dense[block_indices[li1] * n + s0
                                            ..block_indices[li1] * n + s1];
                                        let m2 = &m_dense[block_indices[li2] * n + s0
                                            ..block_indices[li2] * n + s1];
                                        let m3 = &m_dense[block_indices[li3] * n + s0
                                            ..block_indices[li3] * n + s1];
                                        for s in 0..clen {
                                            r_chunk[s] += d0 * (m0[s] as f64)
                                                + d1 * (m1[s] as f64)
                                                + d2 * (m2[s] as f64)
                                                + d3 * (m3[s] as f64);
                                        }
                                        idx += 4;
                                    }
                                    while idx < active_deltas.len() {
                                        let (li, delta) = active_deltas[idx];
                                        let j = block_indices[li];
                                        let m_slice = &m_dense[j * n + s0..j * n + s1];
                                        axpy_f64_f32(delta, m_slice, r_chunk);
                                        idx += 1;
                                    }
                                });
                        });
                    } else {
                        for &(li, delta) in active_deltas {
                            let j = block_indices[li];
                            let marker = &m_dense[j * n..(j + 1) * n];
                            axpy_f64_f32(delta, marker, &mut state.residual);
                        }
                    }
                }
                #[cfg(test)]
                if let Some(t0) = t_p3 {
                    prof_p3_ns = prof_p3_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                }
            }
        } else if let Some(spec) = fused_2bit_spec {
            let use_unique_subset_fast =
                !spec.full_sample_fast && !spec.unique_subset_even_mask.is_empty();
            let use_full_simd_dot = spec.full_sample_fast || use_unique_subset_fast;
            if use_unique_subset_fast {
                if scratch.residual_padded_f64.len() != spec.n_samples_total {
                    scratch
                        .residual_padded_f64
                        .resize(spec.n_samples_total, 0.0);
                } else {
                    scratch.residual_padded_f64.fill(0.0);
                }
                for (i, &s) in spec.sample_indices.iter().enumerate() {
                    scratch.residual_padded_f64[s] = state.residual[i];
                }
            }
            let mut blk_idx = 0usize;
            backend.for_each_packed_2bit_block(|row_start, row_end, packed_block, bps| {
                let chunk_rows = row_end - row_start;
                let mut sub_start = 0usize;
                while sub_start < chunk_rows {
                    let b = (chunk_rows - sub_start).min(block_size);
                    debug_assert_eq!(gram.block_lens[blk_idx], b);

                    // Phase 1: Parallel 2-bit block dot products.
                    #[cfg(test)]
                    let t_p1 = prof_on.then(std::time::Instant::now);
                    let dot_residual_ref: &[f64] = if use_unique_subset_fast {
                        &scratch.residual_padded_f64
                    } else {
                        &state.residual
                    };
                    let dot_work = dot_residual_ref.len().saturating_mul(b);
                    if dot_work >= BLOCK_GS_PAR_WORK_THRESHOLD {
                        run_in_pool(par_pool.as_ref(), || {
                            scratch.u_block[..b]
                                .par_chunks_mut(dot_chunk_rows)
                                .enumerate()
                                .for_each(|(c_idx, u_chunk)| {
                                    let base_li = c_idx * dot_chunk_rows;
                                    if use_full_simd_dot {
                                        let clen = u_chunk.len();
                                        let mut k = 0usize;
                                        while k + 4 <= clen {
                                            let o0 = sub_start + base_li + k;
                                            let o1 = o0 + 1;
                                            let o2 = o0 + 2;
                                            let o3 = o0 + 3;
                                            let j0 = row_start + o0;
                                            let out = dot_2bit_4rows_full_dispatch(
                                                &packed_block[o0 * bps..(o0 + 1) * bps],
                                                &packed_block[o1 * bps..(o1 + 1) * bps],
                                                &packed_block[o2 * bps..(o2 + 1) * bps],
                                                &packed_block[o3 * bps..(o3 + 1) * bps],
                                                dot_residual_ref,
                                                &spec.luts_f64[j0],
                                                &spec.luts_f64[j0 + 1],
                                                &spec.luts_f64[j0 + 2],
                                                &spec.luts_f64[j0 + 3],
                                            );
                                            u_chunk[k] = out[0];
                                            u_chunk[k + 1] = out[1];
                                            u_chunk[k + 2] = out[2];
                                            u_chunk[k + 3] = out[3];
                                            k += 4;
                                        }
                                        while k < clen {
                                            let offset = sub_start + base_li + k;
                                            let j = row_start + offset;
                                            let row_bytes =
                                                &packed_block[offset * bps..(offset + 1) * bps];
                                            u_chunk[k] = dot_2bit_full_dispatch(
                                                row_bytes,
                                                dot_residual_ref,
                                                &spec.luts_f64[j],
                                            );
                                            k += 1;
                                        }
                                    } else {
                                        for (k, u_out) in u_chunk.iter_mut().enumerate() {
                                            let offset = sub_start + base_li + k;
                                            let j = row_start + offset;
                                            let row_bytes =
                                                &packed_block[offset * bps..(offset + 1) * bps];
                                            *u_out = dot_2bit_row_f64(
                                                row_bytes,
                                                dot_residual_ref,
                                                &spec.luts_f64[j],
                                                spec,
                                            );
                                        }
                                    }
                                });
                        });
                    } else if use_full_simd_dot {
                        let mut li = 0usize;
                        while li + 4 <= b {
                            let o0 = sub_start + li;
                            let o1 = o0 + 1;
                            let o2 = o0 + 2;
                            let o3 = o0 + 3;
                            let j0 = row_start + o0;
                            let out = dot_2bit_4rows_full_dispatch(
                                &packed_block[o0 * bps..(o0 + 1) * bps],
                                &packed_block[o1 * bps..(o1 + 1) * bps],
                                &packed_block[o2 * bps..(o2 + 1) * bps],
                                &packed_block[o3 * bps..(o3 + 1) * bps],
                                dot_residual_ref,
                                &spec.luts_f64[j0],
                                &spec.luts_f64[j0 + 1],
                                &spec.luts_f64[j0 + 2],
                                &spec.luts_f64[j0 + 3],
                            );
                            scratch.u_block[li] = out[0];
                            scratch.u_block[li + 1] = out[1];
                            scratch.u_block[li + 2] = out[2];
                            scratch.u_block[li + 3] = out[3];
                            li += 4;
                        }
                        while li < b {
                            let offset = sub_start + li;
                            let j = row_start + offset;
                            let row_bytes = &packed_block[offset * bps..(offset + 1) * bps];
                            scratch.u_block[li] = dot_2bit_full_dispatch(
                                row_bytes,
                                dot_residual_ref,
                                &spec.luts_f64[j],
                            );
                            li += 1;
                        }
                    } else {
                        for li in 0..b {
                            let offset = sub_start + li;
                            let j = row_start + offset;
                            let row_bytes = &packed_block[offset * bps..(offset + 1) * bps];
                            scratch.u_block[li] = dot_2bit_row_f64(
                                row_bytes,
                                &state.residual,
                                &spec.luts_f64[j],
                                spec,
                            );
                        }
                    }
                    #[cfg(test)]
                    if let Some(t0) = t_p1 {
                        prof_p1_ns = prof_p1_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    }

                    // Phase 2: Exact intra-block sequential Gauss-Seidel CAVI via Gram update.
                    #[cfg(test)]
                    let t_p2 = prof_on.then(std::time::Instant::now);
                    scratch.active_deltas.clear();
                    let mut gram_row_start = gram.block_offsets[blk_idx];
                    for li in 0..b {
                        let j = row_start + sub_start + li;
                        let old_beta = state.beta_mean[j];
                        let u = scratch.u_block[li] + old_beta * x2[j];
                        let (phi_j, mu_j, s2_j, new_beta, new_m2) =
                            update_single_marker_variational(&log_pi, &tau2, u, x2[j], sigma_e2)?;
                        let delta = old_beta - new_beta;
                        let rem = b - 1 - li;
                        if delta != 0.0 {
                            scratch.active_deltas.push((li, delta));
                            let abs_delta = delta.abs();
                            if let Some(changes) = beta_changes.as_deref_mut() {
                                changes[j] = abs_delta;
                            }
                            max_beta_change = max_beta_change.max(abs_delta);
                            if rem > 0 {
                                let gram_row =
                                    &gram.upper_tri[gram_row_start..gram_row_start + rem];
                                let u_tail = &mut scratch.u_block[li + 1..b];
                                for (uk, &g) in u_tail.iter_mut().zip(gram_row.iter()) {
                                    *uk += g * delta;
                                }
                            }
                        }
                        gram_row_start += rem;
                        let base = j * BAYESR_VI_COMPONENTS;
                        state.phi[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&phi_j);
                        state.cond_mean[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&mu_j);
                        state.cond_var[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&s2_j);
                        state.beta_mean[j] = new_beta;
                        state.beta_second_moment[j] = new_m2;
                    }

                    #[cfg(test)]
                    if let Some(t0) = t_p2 {
                        prof_p2_ns = prof_p2_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    }

                    // Phase 3: Parallel 2-bit block residual update.
                    #[cfg(test)]
                    let t_p3 = prof_on.then(std::time::Instant::now);
                    if !scratch.active_deltas.is_empty() {
                        if use_full_simd_dot {
                            scratch.axpy_pair_luts.clear();
                            for &(li, delta) in &scratch.active_deltas {
                                let j = row_start + sub_start + li;
                                scratch
                                    .axpy_pair_luts
                                    .push(build_scaled_pair_lut_f64(delta, &spec.luts_f64[j]));
                            }
                            let active_deltas = &scratch.active_deltas;
                            let axpy_pair_luts = &scratch.axpy_pair_luts;
                            let target_residual: &mut [f64] = if use_unique_subset_fast {
                                &mut scratch.residual_padded_f64
                            } else {
                                &mut state.residual
                            };
                            let target_len = target_residual.len();
                            let chunk_sz = if use_unique_subset_fast {
                                ((target_len.div_ceil(axpy_tasks)).max(256) + 3) & !3
                            } else {
                                axpy_chunk_samples
                            };
                            if target_len.saturating_mul(active_deltas.len())
                                >= BLOCK_GS_PAR_WORK_THRESHOLD
                            {
                                run_in_pool(par_pool.as_ref(), || {
                                    target_residual
                                        .par_chunks_mut(chunk_sz)
                                        .enumerate()
                                        .for_each(|(c_idx, r_chunk)| {
                                            let b0 = (c_idx * chunk_sz) / 4;
                                            let mut idx = 0usize;
                                            while idx + 4 <= active_deltas.len() {
                                                let o0 = sub_start + active_deltas[idx].0;
                                                let o1 = sub_start + active_deltas[idx + 1].0;
                                                let o2 = sub_start + active_deltas[idx + 2].0;
                                                let o3 = sub_start + active_deltas[idx + 3].0;
                                                axpy_2bit_slice_4rows_dispatch(
                                                    &packed_block[o0 * bps + b0..(o0 + 1) * bps],
                                                    &packed_block[o1 * bps + b0..(o1 + 1) * bps],
                                                    &packed_block[o2 * bps + b0..(o2 + 1) * bps],
                                                    &packed_block[o3 * bps + b0..(o3 + 1) * bps],
                                                    &axpy_pair_luts[idx],
                                                    &axpy_pair_luts[idx + 1],
                                                    &axpy_pair_luts[idx + 2],
                                                    &axpy_pair_luts[idx + 3],
                                                    r_chunk,
                                                );
                                                idx += 4;
                                            }
                                            while idx < active_deltas.len() {
                                                let offset = sub_start + active_deltas[idx].0;
                                                axpy_2bit_slice_dispatch(
                                                    &packed_block
                                                        [offset * bps + b0..(offset + 1) * bps],
                                                    &axpy_pair_luts[idx],
                                                    r_chunk,
                                                );
                                                idx += 1;
                                            }
                                        });
                                });
                            } else {
                                let mut idx = 0usize;
                                while idx + 4 <= active_deltas.len() {
                                    let o0 = sub_start + active_deltas[idx].0;
                                    let o1 = sub_start + active_deltas[idx + 1].0;
                                    let o2 = sub_start + active_deltas[idx + 2].0;
                                    let o3 = sub_start + active_deltas[idx + 3].0;
                                    axpy_2bit_slice_4rows_dispatch(
                                        &packed_block[o0 * bps..(o0 + 1) * bps],
                                        &packed_block[o1 * bps..(o1 + 1) * bps],
                                        &packed_block[o2 * bps..(o2 + 1) * bps],
                                        &packed_block[o3 * bps..(o3 + 1) * bps],
                                        &axpy_pair_luts[idx],
                                        &axpy_pair_luts[idx + 1],
                                        &axpy_pair_luts[idx + 2],
                                        &axpy_pair_luts[idx + 3],
                                        target_residual,
                                    );
                                    idx += 4;
                                }
                                while idx < active_deltas.len() {
                                    let offset = sub_start + active_deltas[idx].0;
                                    axpy_2bit_slice_dispatch(
                                        &packed_block[offset * bps..(offset + 1) * bps],
                                        &axpy_pair_luts[idx],
                                        target_residual,
                                    );
                                    idx += 1;
                                }
                            }
                            if use_unique_subset_fast {
                                for &s in &spec.non_train_indices {
                                    if s < spec.n_samples_total {
                                        scratch.residual_padded_f64[s] = 0.0;
                                    }
                                }
                            }
                        } else {
                            let active_deltas = &scratch.active_deltas;
                            if n * active_deltas.len() >= BLOCK_GS_PAR_WORK_THRESHOLD {
                                run_in_pool(par_pool.as_ref(), || {
                                    state
                                        .residual
                                        .par_chunks_mut(axpy_chunk_samples)
                                        .enumerate()
                                        .for_each(|(c_idx, r_chunk)| {
                                            let s0 = c_idx * axpy_chunk_samples;
                                            let clen = r_chunk.len();
                                            let s_indices = &spec.sample_indices[s0..s0 + clen];
                                            for &(li, delta) in active_deltas {
                                                let offset = sub_start + li;
                                                let j = row_start + offset;
                                                let row_bytes =
                                                    &packed_block[offset * bps..(offset + 1) * bps];
                                                let lut64 = &spec.luts_f64[j];
                                                let scaled = [
                                                    delta * lut64[0],
                                                    delta * lut64[1],
                                                    delta * lut64[2],
                                                    delta * lut64[3],
                                                ];
                                                for (rv, &sample_idx) in
                                                    r_chunk.iter_mut().zip(s_indices.iter())
                                                {
                                                    let byte = row_bytes[sample_idx >> 2];
                                                    let code = ((byte >> ((sample_idx & 3) << 1))
                                                        & 3)
                                                        as usize;
                                                    *rv += scaled[code];
                                                }
                                            }
                                        });
                                });
                            } else {
                                for &(li, delta) in active_deltas {
                                    let offset = sub_start + li;
                                    let j = row_start + offset;
                                    let row_bytes = &packed_block[offset * bps..(offset + 1) * bps];
                                    axpy_2bit_row_f64(
                                        delta,
                                        row_bytes,
                                        &spec.luts_f64[j],
                                        &mut state.residual,
                                        spec,
                                    );
                                }
                            }
                        }
                    }

                    #[cfg(test)]
                    if let Some(t0) = t_p3 {
                        prof_p3_ns = prof_p3_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    }

                    sub_start += b;
                    blk_idx += 1;
                }
                Ok(())
            })?;
            if use_unique_subset_fast {
                for (i, &s) in spec.sample_indices.iter().enumerate() {
                    state.residual[i] = scratch.residual_padded_f64[s];
                }
            }
        } else {
            let mut blk_idx = 0usize;
            backend.for_each_block(|row_start, row_end, marker_block| {
                let chunk_rows = row_end - row_start;
                let mut sub_start = 0usize;
                while sub_start < chunk_rows {
                    let b = (chunk_rows - sub_start).min(block_size);
                    debug_assert_eq!(gram.block_lens[blk_idx], b);

                    // Phase 1: Parallel block dot products.
                    #[cfg(test)]
                    let t_p1 = prof_on.then(std::time::Instant::now);
                    if n * b >= BLOCK_GS_PAR_WORK_THRESHOLD {
                        let residual_ref = &state.residual;
                        run_in_pool(par_pool.as_ref(), || {
                            scratch.u_block[..b]
                                .par_chunks_mut(dot_chunk_rows)
                                .enumerate()
                                .for_each(|(c_idx, u_chunk)| {
                                    let base_li = c_idx * dot_chunk_rows;
                                    for (k, u_out) in u_chunk.iter_mut().enumerate() {
                                        let offset = sub_start + base_li + k;
                                        let marker = &marker_block[offset * n..(offset + 1) * n];
                                        *u_out = dot_f64_f32(residual_ref, marker);
                                    }
                                });
                        });
                    } else {
                        for li in 0..b {
                            let offset = sub_start + li;
                            let marker = &marker_block[offset * n..(offset + 1) * n];
                            scratch.u_block[li] = dot_f64_f32(&state.residual, marker);
                        }
                    }
                    #[cfg(test)]
                    if let Some(t0) = t_p1 {
                        prof_p1_ns = prof_p1_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    }

                    // Phase 2: Exact intra-block sequential Gauss-Seidel CAVI via Gram update.
                    #[cfg(test)]
                    let t_p2 = prof_on.then(std::time::Instant::now);
                    scratch.active_deltas.clear();
                    let mut gram_row_start = gram.block_offsets[blk_idx];
                    for li in 0..b {
                        let j = row_start + sub_start + li;
                        let old_beta = state.beta_mean[j];
                        let u = scratch.u_block[li] + old_beta * x2[j];
                        let (phi_j, mu_j, s2_j, new_beta, new_m2) =
                            update_single_marker_variational(&log_pi, &tau2, u, x2[j], sigma_e2)?;
                        let delta = old_beta - new_beta;
                        let rem = b - 1 - li;
                        if delta != 0.0 {
                            scratch.active_deltas.push((li, delta));
                            let abs_delta = delta.abs();
                            if let Some(changes) = beta_changes.as_deref_mut() {
                                changes[j] = abs_delta;
                            }
                            max_beta_change = max_beta_change.max(abs_delta);
                            if rem > 0 {
                                let gram_row =
                                    &gram.upper_tri[gram_row_start..gram_row_start + rem];
                                let u_tail = &mut scratch.u_block[li + 1..b];
                                for (uk, &g) in u_tail.iter_mut().zip(gram_row.iter()) {
                                    *uk += g * delta;
                                }
                            }
                        }
                        gram_row_start += rem;
                        let base = j * BAYESR_VI_COMPONENTS;
                        state.phi[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&phi_j);
                        state.cond_mean[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&mu_j);
                        state.cond_var[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&s2_j);
                        state.beta_mean[j] = new_beta;
                        state.beta_second_moment[j] = new_m2;
                    }

                    #[cfg(test)]
                    if let Some(t0) = t_p2 {
                        prof_p2_ns = prof_p2_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    }

                    // Phase 3: Parallel block residual update.
                    #[cfg(test)]
                    let t_p3 = prof_on.then(std::time::Instant::now);
                    let active_deltas = &scratch.active_deltas;
                    if !active_deltas.is_empty() {
                        if n * active_deltas.len() >= BLOCK_GS_PAR_WORK_THRESHOLD {
                            run_in_pool(par_pool.as_ref(), || {
                                state
                                    .residual
                                    .par_chunks_mut(axpy_chunk_samples)
                                    .enumerate()
                                    .for_each(|(c_idx, r_chunk)| {
                                        let s0 = c_idx * axpy_chunk_samples;
                                        let s1 = s0 + r_chunk.len();
                                        for &(li, delta) in active_deltas {
                                            let offset = sub_start + li;
                                            let m_slice =
                                                &marker_block[offset * n + s0..offset * n + s1];
                                            axpy_f64_f32(delta, m_slice, r_chunk);
                                        }
                                    });
                            });
                        } else {
                            for &(li, delta) in active_deltas {
                                let offset = sub_start + li;
                                let marker = &marker_block[offset * n..(offset + 1) * n];
                                axpy_f64_f32(delta, marker, &mut state.residual);
                            }
                        }
                    }
                    #[cfg(test)]
                    if let Some(t0) = t_p3 {
                        prof_p3_ns = prof_p3_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    }

                    sub_start += b;
                    blk_idx += 1;
                }
                Ok(())
            })?;
        }
    } else if let (Some(m_dense), Some(order)) = (dense_matrix, scan_indices) {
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
                let abs_delta = delta.abs();
                if let Some(changes) = beta_changes.as_deref_mut() {
                    changes[j] = abs_delta;
                }
                max_beta_change = max_beta_change.max(abs_delta);
            }
            let base = j * BAYESR_VI_COMPONENTS;
            state.phi[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&phi_j);
            state.cond_mean[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&mu_j);
            state.cond_var[base..base + BAYESR_VI_COMPONENTS].copy_from_slice(&s2_j);
            state.beta_mean[j] = new_beta;
            state.beta_second_moment[j] = new_m2;
        }
    } else if let Some(spec) = fused_2bit_spec {
        backend.for_each_packed_2bit_block(|row_start, row_end, packed_block, bps| {
            for offset in 0..(row_end - row_start) {
                let j = row_start + offset;
                let row_bytes = &packed_block[offset * bps..(offset + 1) * bps];
                let lut64 = &spec.luts_f64[j];
                let old_beta = state.beta_mean[j];
                let dot = dot_2bit_row_f64(row_bytes, &state.residual, lut64, spec);
                let u = dot + old_beta * x2[j];
                let (phi_j, mu_j, s2_j, new_beta, new_m2) =
                    update_single_marker_variational(&log_pi, &tau2, u, x2[j], sigma_e2)?;
                let delta = old_beta - new_beta;
                if delta != 0.0 {
                    axpy_2bit_row_f64(delta, row_bytes, lut64, &mut state.residual, spec);
                    let abs_delta = delta.abs();
                    if let Some(changes) = beta_changes.as_deref_mut() {
                        changes[j] = abs_delta;
                    }
                    max_beta_change = max_beta_change.max(abs_delta);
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
                    let abs_delta = delta.abs();
                    if let Some(changes) = beta_changes.as_deref_mut() {
                        changes[j] = abs_delta;
                    }
                    max_beta_change = max_beta_change.max(abs_delta);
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

    #[cfg(test)]
    if let Some(t0) = t_estep_start {
        let estep_ns = t0.elapsed().as_nanos() as u64;
        vi_profile_add(|p| {
            p.estep_total_ns = p.estep_total_ns.saturating_add(estep_ns);
            p.phase1_dot_ns = p.phase1_dot_ns.saturating_add(prof_p1_ns);
            p.phase2_gs_ns = p.phase2_gs_ns.saturating_add(prof_p2_ns);
            p.phase3_axpy_ns = p.phase3_axpy_ns.saturating_add(prof_p3_ns);
        });
    }
    #[cfg(test)]
    let t_mstep_start = prof_on.then(std::time::Instant::now);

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

    // 4. Evaluate exact ELBO.
    let elbo = evaluate_elbo(
        state,
        x2,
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
    #[cfg(test)]
    if let Some(t0) = t_mstep_start {
        let ns = t0.elapsed().as_nanos() as u64;
        vi_profile_add(|p| p.mstep_elbo_ns = p.mstep_elbo_ns.saturating_add(ns));
    }
    Ok((elbo, max_beta_change))
}

/// Exact sufficient-statistic summary of the frozen inactive marker set
/// $\mathcal{I} = \{0, \dots, p-1\} \setminus \mathcal{A}$.
///
/// Because $q_j(\beta_j, z_j)$ for $j \in \mathcal{I}$ is held fixed during inner
/// active-set sweeps, these 7 scalars allow both the M-step and exact global
/// ELBO evaluation over all $p$ markers to run in $O(|\mathcal{A}| + n)$ time
/// with zero approximation error.
#[derive(Clone, Debug, Default)]
struct InactiveSetSummary {
    phi_sum: [f64; BAYESR_VI_COMPONENTS],
    scaled_second_moment_sum: f64,
    rss_var_corr: f64,
    entropy_const: f64,
}

fn build_inactive_summary(
    state: &BayesRViState,
    x2: &[f64],
    gamma: &[f64; BAYESR_VI_COMPONENTS],
    is_active: &[bool],
) -> InactiveSetSummary {
    let mut summary = InactiveSetSummary::default();
    let p = x2.len();
    let mut log_gamma = [0.0_f64; BAYESR_VI_COMPONENTS];
    for k in 1..BAYESR_VI_COMPONENTS {
        log_gamma[k] = gamma[k].ln();
    }
    for j in 0..p {
        if is_active[j] {
            continue;
        }
        let base = j * BAYESR_VI_COMPONENTS;
        let phi0 = state.phi[base];
        summary.phi_sum[0] += phi0;
        if phi0 > 0.0 {
            summary.entropy_const -= phi0 * phi0.ln();
        }
        for k in 1..BAYESR_VI_COMPONENTS {
            let phik = state.phi[base + k];
            summary.phi_sum[k] += phik;
            if phik > 0.0 {
                let mu = state.cond_mean[base + k];
                let s2 = state.cond_var[base + k];
                summary.scaled_second_moment_sum += phik * (mu * mu + s2) / gamma[k];
                summary.entropy_const -= phik * phik.ln();
                summary.entropy_const += 0.5 * phik * (1.0 + s2.ln() - log_gamma[k]);
            }
        }
        let var_j =
            (state.beta_second_moment[j] - state.beta_mean[j] * state.beta_mean[j]).max(0.0);
        summary.rss_var_corr += x2[j] * var_j;
    }
    summary
}

/// Exact global ELBO evaluated in $O(|\mathcal{A}| + n)$ time by combining
/// active markers with the frozen `InactiveSetSummary`.
#[allow(clippy::too_many_arguments)]
fn evaluate_elbo_active(
    state: &BayesRViState,
    x2: &[f64],
    active_indices: &[usize],
    inactive: &InactiveSetSummary,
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
    if !(state.sigma_e2.is_finite() && state.sigma_e2 > 0.0) {
        return Err("evaluate_elbo_active: sigma_e2 must be finite and > 0".to_string());
    }
    if !(state.sigma_lambda2.is_finite() && state.sigma_lambda2 > 0.0) {
        return Err("evaluate_elbo_active: sigma_lambda2 must be finite and > 0".to_string());
    }

    let rss_mean = ddot_f64(&state.residual, &state.residual);
    let mut rss_var_corr = inactive.rss_var_corr;
    for &j in active_indices {
        let var_j =
            (state.beta_second_moment[j] - state.beta_mean[j] * state.beta_mean[j]).max(0.0);
        rss_var_corr += x2[j] * var_j;
    }
    let expected_rss = rss_mean + rss_var_corr;
    let log_lik = -0.5 * (n as f64) * (2.0 * PI * state.sigma_e2).ln()
        - expected_rss / (2.0 * state.sigma_e2);

    let alpha_ss: f64 = state.alpha.iter().map(|a| a * a).sum();
    let log_prior_alpha = -0.5 * INV_VAR_B_FIXED * alpha_ss;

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

    // Exact inactive-set contribution to -KL(q || p).
    let mut neg_kl = inactive.entropy_const;
    for k in 0..BAYESR_VI_COMPONENTS {
        neg_kl += inactive.phi_sum[k] * log_pi[k];
    }
    let inactive_active_mass = inactive.phi_sum[1] + inactive.phi_sum[2] + inactive.phi_sum[3];
    neg_kl -= 0.5 * inactive_active_mass * state.sigma_lambda2.ln();
    neg_kl -= 0.5 * inactive.scaled_second_moment_sum / state.sigma_lambda2;

    // Active-set contribution to -KL(q || p).
    for &j in active_indices {
        let base = j * BAYESR_VI_COMPONENTS;
        let phi0 = state.phi[base];
        if phi0 > 0.0 {
            neg_kl -= phi0 * (phi0.ln() - log_pi[0]);
        }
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
        return Err("evaluate_elbo_active: ELBO became non-finite".to_string());
    }
    Ok(total)
}

/// Select the dynamic active set with hysteresis and minimum active-set floor.
fn select_active_set(
    state: &BayesRViState,
    beta_changes: &[f64],
    was_active: &[bool],
    scan_order_indices: Option<&[usize]>,
    config: &BayesRViConfig,
) -> (Vec<bool>, Vec<usize>) {
    let p = beta_changes.len();
    let mut is_active = vec![false; p];
    let mut active_count = 0usize;
    let delta_enter_tol = (config.beta_tol * 1.0e3).max(1.0e-3);
    for j in 0..p {
        let pip_j = state.pip(j);
        let keep = pip_j >= config.active_pip_enter
            || beta_changes[j] > delta_enter_tol
            || (was_active[j] && pip_j >= config.active_pip_exit);
        if keep {
            is_active[j] = true;
            active_count += 1;
        }
    }

    let min_keep = p.min(config.active_min_size);
    if active_count < min_keep {
        let mut candidates: Vec<(usize, f64)> = (0..p)
            .filter(|&j| !is_active[j])
            .map(|j| (j, state.pip(j)))
            .collect();
        let need = min_keep - active_count;
        if need < candidates.len() {
            candidates.select_nth_unstable_by(need, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            candidates.truncate(need);
        }
        for (j, _) in candidates {
            is_active[j] = true;
        }
    }

    let mut active_indices = Vec::with_capacity(p.min(active_count.max(min_keep)));
    if let Some(order) = scan_order_indices {
        for &j in order {
            if is_active[j] {
                active_indices.push(j);
            }
        }
    } else {
        for (j, &flag) in is_active.iter().enumerate() {
            if flag {
                active_indices.push(j);
            }
        }
    }
    (is_active, active_indices)
}

/// Refresh decoded `f32` rows for `active_indices` from a non-dense backend
/// using `backend.block_rows()`-bounded `fill_block` slices so only active rows
/// are read/decoded, without any $O(p)$ index map, oversized backend scratch
/// buffer, or simultaneous old+new cache allocation.
///
/// Returns `(cache_available, rows_read, current_cache_bytes)`.
fn refresh_active_row_cache<B: BayesMarkerBackend>(
    backend: &mut B,
    active_indices: &[usize],
    n: usize,
    active_cache: &mut Option<Vec<f32>>,
) -> Result<(bool, usize, usize), String> {
    let max_rows = backend.block_rows().max(1);
    let needed_elems = active_indices.len().checked_mul(n);
    let needed_bytes = needed_elems.and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()));
    let planned_scratch_bytes = max_rows
        .checked_mul(n)
        .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()));
    let (Some(elems), Some(bytes), Some(planned_scratch)) =
        (needed_elems, needed_bytes, planned_scratch_bytes)
    else {
        *active_cache = None;
        return Ok((false, 0, 0));
    };
    let effective_scratch = planned_scratch.max(backend.scratch_capacity_bytes());
    if bytes
        .checked_add(effective_scratch)
        .map_or(true, |total| total > ACTIVE_CACHE_MAX_BYTES)
    {
        *active_cache = None;
        return Ok((false, 0, 0));
    }

    // Reuse buffer in place when capacity suffices and stays within the combined
    // cache + scratch budget; explicitly drop before allocating a replacement so
    // old and new caches never coexist.
    let mut buf = match active_cache.take() {
        Some(mut existing) => {
            let existing_bytes = existing
                .capacity()
                .saturating_mul(std::mem::size_of::<f32>());
            let fits_combined_budget = existing_bytes
                .checked_add(effective_scratch)
                .map_or(false, |total| total <= ACTIVE_CACHE_MAX_BYTES);
            if existing.capacity() >= elems
                && fits_combined_budget
                && !(existing.capacity() > elems.saturating_mul(2)
                    && existing_bytes > 16 * 1024 * 1024)
            {
                existing.resize(elems, 0.0_f32);
                existing
            } else {
                drop(existing);
                vec![0.0_f32; elems]
            }
        }
        None => vec![0.0_f32; elems],
    };

    // Group active_indices into maximal contiguous runs and chunk each run by
    // `backend.block_rows()` so the backend's internal scratch buffer stays bounded.
    let mut idx = 0usize;
    while idx < active_indices.len() {
        let run_start = active_indices[idx];
        let mut run_len = 1usize;
        while idx + run_len < active_indices.len()
            && active_indices[idx + run_len] == run_start + run_len
        {
            run_len += 1;
        }
        let mut offset = 0usize;
        while offset < run_len {
            let take = (run_len - offset).min(max_rows);
            let dst_start = (idx + offset) * n;
            let dst_end = (idx + offset + take) * n;
            backend.fill_block(
                run_start + offset,
                run_start + offset + take,
                &mut buf[dst_start..dst_end],
                n,
            )?;
            offset += take;
        }
        idx += run_len;
    }

    let cache_bytes = buf.capacity().saturating_mul(std::mem::size_of::<f32>());
    *active_cache = Some(buf);
    Ok((true, active_indices.len(), cache_bytes))
}

/// P1.1 CPU Dynamic Active-Set CAVI Variational EM solver.
///
/// Guarantees:
/// 1. Periodic full-genome scans (`active_refresh_interval`) allowing inactive SNPs to re-enter.
/// 2. Exact preservation of inactive-set contributions in hyperparameter updates and ELBO.
/// 3. Mandatory full-genome CAVI verification sweep before declaring convergence.
/// Execute one active-only CAVI E-step + exact global M-step (combining frozen inactive_summary
/// and active_indices) + exact global ELBO evaluation.
#[allow(clippy::too_many_arguments)]
fn run_active_cavi_em_step(
    dense_matrix: Option<&[f32]>,
    active_cache: Option<&[f32]>,
    active_indices: &[usize],
    inactive_summary: &InactiveSetSummary,
    x: &[f64],
    n: usize,
    q: usize,
    x2: &[f64],
    x2_x: &[f64],
    prior_ss_e: f64,
    s0_lambda2: f64,
    include_sigma_e2_prior: bool,
    include_sigma_lambda2_prior: bool,
    include_pi_prior: bool,
    config: &BayesRViConfig,
    state: &mut BayesRViState,
) -> Result<(f64, f64), String> {
    let inv_var_e = 1.0 / state.sigma_e2;
    if config.update_fixed_effects {
        update_alpha_deterministic_gauss_seidel(
            x,
            n,
            q,
            inv_var_e,
            INV_VAR_B_FIXED,
            x2_x,
            &mut state.alpha,
            &mut state.residual,
        );
    }

    let mut log_pi = [0.0_f64; BAYESR_VI_COMPONENTS];
    let mut tau2 = [0.0_f64; BAYESR_VI_COMPONENTS];
    for k in 0..BAYESR_VI_COMPONENTS {
        log_pi[k] = state.pi[k].ln();
        tau2[k] = config.gamma[k] * state.sigma_lambda2;
    }
    let sigma_e2 = state.sigma_e2;
    let mut max_beta_change = 0.0_f64;

    if let Some(m_dense) = dense_matrix {
        for &j in active_indices {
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
    } else if let Some(cache) = active_cache {
        for (local_idx, &j) in active_indices.iter().enumerate() {
            let marker = &cache[local_idx * n..(local_idx + 1) * n];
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
    } else {
        return Err(
            "BayesR ActiveVI active sweep invoked without dense matrix or active cache".to_string(),
        );
    }

    // Exact global M-step combining frozen inactive_summary + active_indices.
    let mut phi_sum = inactive_summary.phi_sum;
    let mut scaled_second_moment_sum = inactive_summary.scaled_second_moment_sum;
    let mut rss_var_corr = inactive_summary.rss_var_corr;
    for &j in active_indices {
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

    let elbo = evaluate_elbo_active(
        state,
        x2,
        active_indices,
        inactive_summary,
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

    Ok((elbo, max_beta_change))
}

/// 4. Strict global ELBO monotonicity across both inner active and full sweeps.
#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi_active_core_impl<B: BayesMarkerBackend>(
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
    if let Some(mts) = config.max_total_sweeps {
        if mts < config.max_iter {
            return Err("BayesR VI max_total_sweeps must be >= max_iter".to_string());
        }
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
    if config.active_refresh_interval == 0 {
        return Err("BayesR ActiveVI active_refresh_interval must be >= 1".to_string());
    }
    if config.active_warmup_full_sweeps == 0 {
        return Err("BayesR ActiveVI active_warmup_full_sweeps must be >= 1".to_string());
    }
    if !(config.active_pip_enter.is_finite() && (0.0..=1.0).contains(&config.active_pip_enter)) {
        return Err("BayesR ActiveVI active_pip_enter must be finite and in [0, 1]".to_string());
    }
    if !(config.active_pip_exit.is_finite() && (0.0..=1.0).contains(&config.active_pip_exit)) {
        return Err("BayesR ActiveVI active_pip_exit must be finite and in [0, 1]".to_string());
    }
    if config.active_pip_exit > config.active_pip_enter {
        return Err("BayesR ActiveVI active_pip_exit must be <= active_pip_enter".to_string());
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

    #[cfg(test)]
    let t_init_stats = vi_profile_enabled().then(std::time::Instant::now);
    let mut fused_2bit_spec = backend.fused_2bit_spec();
    if let Some(ref mut spec) = fused_2bit_spec {
        spec.ensure_luts_f64();
    }
    let (x2, mean_x, msx) = if let Some(ref spec) = fused_2bit_spec {
        let (x2, mean_x) = compute_x2_mean_x_2bit(backend, spec, n, p)?;
        let msx = x2.iter().sum::<f64>() / (n as f64) - mean_x.iter().map(|v| v * v).sum::<f64>();
        (x2, mean_x, msx)
    } else {
        marker_sufficient_stats(backend, n, p)?
    };
    #[cfg(test)]
    if let Some(t0) = t_init_stats {
        let ns = t0.elapsed().as_nanos() as u64;
        vi_profile_add(|p| p.init_stats_ns = p.init_stats_ns.saturating_add(ns));
    }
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

    if config.block_gs_size == Some(0) {
        return Err("BayesR VI block_gs_size must be >= 1 when specified".to_string());
    }
    let scan_indices = if dense_matrix.is_some() {
        Some(build_scan_order(p, config.scan_order))
    } else {
        None
    };
    #[cfg(test)]
    let t_gram_pre = vi_profile_enabled().then(std::time::Instant::now);
    let block_gram_cache = match config.block_gs_size {
        Some(b) if b >= 2 => build_block_gram_cache_with_limit(
            backend,
            dense_matrix,
            scan_indices.as_deref(),
            fused_2bit_spec.as_ref(),
            b,
            BLOCK_GRAM_CACHE_MAX_BYTES,
        )?,
        _ => None,
    };
    #[cfg(test)]
    if let Some(t0) = t_gram_pre {
        let ns = t0.elapsed().as_nanos() as u64;
        let eff_b = block_gram_cache.as_ref().map_or(0, |c| c.block_size);
        let detected_backend = if dense_matrix.is_some() {
            ViProfileBackend::Dense
        } else if fused_2bit_spec.is_some() {
            ViProfileBackend::Fused2Bit
        } else {
            ViProfileBackend::DecodedBlock
        };
        vi_profile_add(|p| {
            p.gram_precompute_ns = p.gram_precompute_ns.saturating_add(ns);
            p.effective_block_size = eff_b;
            if p.backend.is_none() {
                p.backend = Some(detected_backend);
            }
        });
    }
    let gram_cache_bytes = block_gram_cache.as_ref().map_or(0, |c| c.bytes);
    let gram_popcount_blocks = block_gram_cache
        .as_ref()
        .map_or(0, |c| c.gram_popcount_blocks);
    let gram_dsyrk_missing_blocks = block_gram_cache
        .as_ref()
        .map_or(0, |c| c.gram_dsyrk_missing_blocks);
    let gram_dsyrk_subset_blocks = block_gram_cache
        .as_ref()
        .map_or(0, |c| c.gram_dsyrk_subset_blocks);
    let gram_dsyrk_large_n_blocks = block_gram_cache
        .as_ref()
        .map_or(0, |c| c.gram_dsyrk_large_n_blocks);
    let mut block_gs_scratch = block_gram_cache
        .as_ref()
        .map(|c| ExactBlockGsScratch::new(c.block_size));

    // Separate logical active-set membership (`is_active`, initialized to all false
    // so the first post-warmup selection applies `active_pip_enter`) from the
    // execution mode (`use_full_sweep_mode`).
    let mut is_active = vec![false; p];
    let mut has_active_partition = false;
    let mut use_full_sweep_mode = true;
    let mut active_indices: Vec<usize> = Vec::new();
    let mut inactive_summary = InactiveSetSummary::default();
    let mut active_cache: Option<Vec<f32>> = None;
    let mut cached_active_indices: Vec<usize> = Vec::new();
    let mut beta_changes = vec![0.0_f64; p];

    let mut elbo_trace = Vec::with_capacity(config.max_iter.min(1024));
    let mut elbo_sweep_indices = Vec::with_capacity(config.max_iter.min(1024));
    let mut max_elbo_drop = 0.0_f64;
    let mut converged = false;
    let mut actual_iterations = 0usize;
    let mut full_sweeps = 0usize;
    let mut active_sweeps = 0usize;
    let mut active_size_sum = 0usize;
    let mut reentry_count = 0usize;
    let mut cache_refreshes = 0usize;
    let mut genotype_rows_read = 0usize;
    let mut cache_bytes_peak = 0usize;
    let mut inner_since_refresh = 0usize;
    let mut need_full_sweep = true;
    // P1.1b-4 adaptive scheduling state (purely algorithmic, identical for dense & streamed BED
    // so dense/BED parity holds to machine precision).
    let mut effective_refresh_interval = config.active_refresh_interval;
    let mut last_full_elbo_per_row = 0.0_f64;
    let mut epoch_active_elbo_gain = 0.0_f64;
    let mut epoch_active_rows = 0usize;
    let mut low_efficiency_epochs = 0usize;
    let mut full_mode_backoff = 0usize;

    // Outer-cycle SQUAREM state: tracks hyperparameters at consecutive full-sweep
    // boundaries so extrapolation captures global pi contraction across both active
    // and inactive markers (and degenerates seamlessly to Full CAVI SQUAREM when
    // ActiveVI falls back to full-sweep mode).
    let mut squarem_accepted_steps = 0usize;
    let mut squarem_rejected_steps = 0usize;
    let mut squarem_trial_sweeps = 0usize;
    let mut squarem_invalid_proposals = 0usize;
    let mut squarem_backup_bytes = 0usize;
    let mut full_squarem_backup: Option<BayesRViState> = None;
    let mut trial_beta_changes: Vec<f64> = Vec::new();
    let use_squarem = config.hyperparam_accel != HyperparamAccel::None;
    let mut squarem_cycle_pos = 0usize;
    let mut consecutive_rejects = 0usize;
    let mut cooldown_cycles = 0usize;
    let (mut theta0, mut theta_dim) = if use_squarem {
        pack_squarem_theta(&state, config)
    } else {
        ([0.0_f64; 4], 0usize)
    };
    let mut theta1 = [0.0_f64; 4];

    let max_total_sweeps = match config.max_total_sweeps {
        Some(v) => v,
        None => config
            .max_iter
            .saturating_mul(config.active_refresh_interval.saturating_add(1))
            .max(config.max_iter),
    };

    while full_sweeps < config.max_iter && actual_iterations < max_total_sweeps {
        let can_run_active = dense_matrix.is_some() || active_cache.is_some();
        let do_full_sweep = need_full_sweep
            || use_full_sweep_mode
            || full_sweeps < config.active_warmup_full_sweeps
            || inner_since_refresh >= effective_refresh_interval
            || !can_run_active;

        if do_full_sweep {
            actual_iterations += 1;
            let iter = actual_iterations;
            full_sweeps += 1;
            genotype_rows_read = genotype_rows_read.saturating_add(p);
            inner_since_refresh = 0;
            need_full_sweep = false;

            let (elbo, max_beta_change) = run_full_cavi_em_step(
                backend,
                dense_matrix,
                scan_indices.as_deref(),
                fused_2bit_spec.as_ref(),
                block_gram_cache.as_ref(),
                block_gs_scratch.as_mut(),
                y,
                x,
                q,
                &x2,
                &x2_x,
                prior_ss_e,
                s0_lambda2,
                include_sigma_e2_prior,
                include_sigma_lambda2_prior,
                include_pi_prior,
                full_sweeps,
                config,
                &mut state,
                Some(&mut beta_changes),
            )?;
            elbo_trace.push(elbo);
            elbo_sweep_indices.push(iter);

            let drop = prev_elbo - elbo;
            if drop > max_elbo_drop {
                max_elbo_drop = drop;
            }
            let mono_tol = config.elbo_mono_abs_tol + config.elbo_mono_rel_tol * prev_elbo.abs();
            if config.strict_elbo_monotonicity && drop > mono_tol {
                return Err(format!(
                    "BayesR ActiveVI ELBO decreased on full sweep at iter {iter}: prev={prev_elbo:.12e}, curr={elbo:.12e}, drop={drop:.6e} > tol={mono_tol:.6e}"
                ));
            }

            let full_elbo_gain = (elbo - prev_elbo).max(0.0);
            let conv_tol = config.elbo_abs_tol + config.elbo_rel_tol * prev_elbo.abs();
            let elbo_delta = (elbo - prev_elbo).abs();
            prev_elbo = elbo;

            // Global convergence is ONLY declared after a full-genome CAVI sweep.
            if elbo_delta <= conv_tol && max_beta_change <= config.beta_tol {
                converged = true;
                break;
            }

            // Evaluate the just-completed active epoch (if any) against the previous full sweep's
            // ELBO-gain-per-row before updating `last_full_elbo_per_row`.
            if epoch_active_rows > 0 {
                let epoch_eff = epoch_active_elbo_gain / (epoch_active_rows as f64);
                if last_full_elbo_per_row > 0.0 && epoch_eff < 0.5 * last_full_elbo_per_row {
                    low_efficiency_epochs += 1;
                    effective_refresh_interval = (effective_refresh_interval / 2).max(1);
                    if low_efficiency_epochs >= 2 {
                        full_mode_backoff = 2;
                        low_efficiency_epochs = 0;
                    }
                } else {
                    low_efficiency_epochs = 0;
                    effective_refresh_interval = effective_refresh_interval
                        .saturating_add(1)
                        .min(config.active_refresh_interval);
                }
                epoch_active_elbo_gain = 0.0;
                epoch_active_rows = 0;
            }
            last_full_elbo_per_row = full_elbo_gain / (p as f64);

            // Outer-cycle SQUAREM acceleration at every 2nd full sweep.
            if use_squarem && theta_dim > 0 {
                if squarem_cycle_pos == 0 {
                    let (t1, _) = pack_squarem_theta(&state, config);
                    theta1 = t1;
                    squarem_cycle_pos = 1;
                } else {
                    let (theta2, _) = pack_squarem_theta(&state, config);
                    squarem_cycle_pos = 0;
                    if cooldown_cycles > 0 {
                        cooldown_cycles -= 1;
                    } else if full_sweeps < config.max_iter && actual_iterations < max_total_sweeps
                    {
                        if let Some(theta_prop) =
                            compute_squarem_proposal(&theta0, &theta1, &theta2, theta_dim)
                        {
                            match resolve_squarem_theta(&state, &theta_prop, config) {
                                Ok((prop_pi, prop_sigma_lambda2)) => {
                                    let backup = match full_squarem_backup.as_mut() {
                                        Some(buf) => {
                                            buf.copy_from_state(&state);
                                            buf
                                        }
                                        None => full_squarem_backup.insert(state.clone()),
                                    };
                                    if trial_beta_changes.len() != p {
                                        trial_beta_changes.resize(p, 0.0);
                                    }
                                    let total_backup_bytes = backup.allocated_bytes()
                                        + trial_beta_changes.capacity()
                                            * std::mem::size_of::<f64>();
                                    squarem_backup_bytes =
                                        squarem_backup_bytes.max(total_backup_bytes);

                                    state.pi = prop_pi;
                                    state.sigma_lambda2 = prop_sigma_lambda2;

                                    actual_iterations += 1;
                                    full_sweeps += 1;
                                    squarem_trial_sweeps += 1;
                                    genotype_rows_read = genotype_rows_read.saturating_add(p);
                                    let trial_iter = actual_iterations;
                                    let trial_res = run_full_cavi_em_step(
                                        backend,
                                        dense_matrix,
                                        scan_indices.as_deref(),
                                        fused_2bit_spec.as_ref(),
                                        block_gram_cache.as_ref(),
                                        block_gs_scratch.as_mut(),
                                        y,
                                        x,
                                        q,
                                        &x2,
                                        &x2_x,
                                        prior_ss_e,
                                        s0_lambda2,
                                        include_sigma_e2_prior,
                                        include_sigma_lambda2_prior,
                                        include_pi_prior,
                                        full_sweeps,
                                        config,
                                        &mut state,
                                        Some(&mut trial_beta_changes),
                                    );
                                    match trial_res {
                                        Ok((elbo_trial, _)) if elbo_trial >= prev_elbo => {
                                            squarem_accepted_steps += 1;
                                            consecutive_rejects = 0;
                                            std::mem::swap(
                                                &mut beta_changes,
                                                &mut trial_beta_changes,
                                            );
                                            elbo_trace.push(elbo_trial);
                                            elbo_sweep_indices.push(trial_iter);
                                            prev_elbo = elbo_trial;
                                        }
                                        Ok(_) => {
                                            squarem_rejected_steps += 1;
                                            consecutive_rejects += 1;
                                            if consecutive_rejects
                                                >= SQUAREM_COOLDOWN_REJECT_TRIGGER
                                            {
                                                cooldown_cycles = SQUAREM_COOLDOWN_SKIP_CYCLES;
                                                consecutive_rejects = 0;
                                            }
                                            std::mem::swap(&mut state, backup);
                                        }
                                        Err(err) => {
                                            return Err(err);
                                        }
                                    }
                                }
                                Err(_) => {
                                    squarem_invalid_proposals += 1;
                                }
                            }
                        }
                    }
                    let (t0, dim) = pack_squarem_theta(&state, config);
                    theta0 = t0;
                    theta_dim = dim;
                }
            }

            // Refresh active set after warmup full sweeps.
            if full_sweeps >= config.active_warmup_full_sweeps {
                let (next_is_active, next_active_indices) = select_active_set(
                    &state,
                    &beta_changes,
                    &is_active,
                    scan_indices.as_deref(),
                    config,
                );
                let mut reentry_this_refresh = 0usize;
                if has_active_partition {
                    for j in 0..p {
                        if !is_active[j] && next_is_active[j] {
                            reentry_this_refresh += 1;
                        }
                    }
                    reentry_count += reentry_this_refresh;
                }
                is_active = next_is_active;
                active_indices = next_active_indices;
                has_active_partition = true;

                let active_max_change = active_indices
                    .iter()
                    .map(|&j| beta_changes[j])
                    .fold(0.0_f64, f64::max);
                let reentry_rate =
                    (reentry_this_refresh as f64) / (active_indices.len().max(1) as f64);

                // Adaptive fallback conditions:
                // 1) Active markers are already stationary for current hyperparameters;
                // 2) Active set covers >= 25% of markers (polygenic regime where full+SQUAREM dominates);
                // 3) High re-entry churn (>= 15% of active set newly admitted);
                // 4) Efficiency backoff after repeated low-ELBO-per-row active epochs.
                let active_too_large = active_indices.len().saturating_mul(4) >= p;
                let high_reentry_churn = reentry_this_refresh > 0 && reentry_rate >= 0.15;
                let in_backoff = if full_mode_backoff > 0 {
                    full_mode_backoff -= 1;
                    true
                } else {
                    false
                };

                if active_max_change <= config.beta_tol
                    || active_too_large
                    || high_reentry_churn
                    || in_backoff
                {
                    use_full_sweep_mode = true;
                    need_full_sweep = true;
                    inactive_summary = InactiveSetSummary::default();
                    active_cache = None;
                    cached_active_indices.clear();
                } else {
                    if reentry_this_refresh > 0 && reentry_rate >= 0.05 {
                        effective_refresh_interval = effective_refresh_interval
                            .min((config.active_refresh_interval / 2).max(2));
                    }
                    use_full_sweep_mode = false;
                    inactive_summary =
                        build_inactive_summary(&state, &x2, &config.gamma, &is_active);
                    if dense_matrix.is_none() && active_indices != cached_active_indices {
                        let (ok, rows_read, cache_bytes) = refresh_active_row_cache(
                            backend,
                            &active_indices,
                            n,
                            &mut active_cache,
                        )?;
                        if ok {
                            cache_refreshes += 1;
                            genotype_rows_read = genotype_rows_read.saturating_add(rows_read);
                            cache_bytes_peak = cache_bytes_peak.max(cache_bytes);
                            cached_active_indices = active_indices.clone();
                        } else {
                            cached_active_indices.clear();
                            use_full_sweep_mode = true;
                        }
                    }
                }
            }
        } else {
            // Inner active-only CAVI sweep: O(|A| * n).
            actual_iterations += 1;
            let iter = actual_iterations;
            active_sweeps += 1;
            inner_since_refresh += 1;
            active_size_sum += active_indices.len();
            if dense_matrix.is_some() {
                genotype_rows_read = genotype_rows_read.saturating_add(active_indices.len());
            }

            #[cfg(test)]
            let t_act_sw = vi_profile_enabled().then(std::time::Instant::now);
            let (elbo, max_beta_change) = run_active_cavi_em_step(
                dense_matrix,
                active_cache.as_deref(),
                &active_indices,
                &inactive_summary,
                x,
                n,
                q,
                &x2,
                &x2_x,
                prior_ss_e,
                s0_lambda2,
                include_sigma_e2_prior,
                include_sigma_lambda2_prior,
                include_pi_prior,
                config,
                &mut state,
            )?;
            #[cfg(test)]
            if let Some(t0) = t_act_sw {
                let ns = t0.elapsed().as_nanos() as u64;
                vi_profile_add(|p| p.active_sweep_ns = p.active_sweep_ns.saturating_add(ns));
            }
            elbo_trace.push(elbo);
            elbo_sweep_indices.push(iter);

            let drop = prev_elbo - elbo;
            if drop > max_elbo_drop {
                max_elbo_drop = drop;
            }
            let mono_tol = config.elbo_mono_abs_tol + config.elbo_mono_rel_tol * prev_elbo.abs();
            if config.strict_elbo_monotonicity && drop > mono_tol {
                return Err(format!(
                    "BayesR ActiveVI ELBO decreased on active sweep at iter {iter}: prev={prev_elbo:.12e}, curr={elbo:.12e}, drop={drop:.6e} > tol={mono_tol:.6e}"
                ));
            }

            let active_elbo_gain = (elbo - prev_elbo).max(0.0);
            let active_rows_step = active_indices.len().max(1);
            epoch_active_elbo_gain += active_elbo_gain;
            epoch_active_rows = epoch_active_rows.saturating_add(active_rows_step);
            let active_elbo_per_row = active_elbo_gain / (active_rows_step as f64);

            let conv_tol = config.elbo_abs_tol + config.elbo_rel_tol * prev_elbo.abs();
            let elbo_delta = (elbo - prev_elbo).abs();
            prev_elbo = elbo;

            // Inner convergence OR diminishing ELBO-gain-per-row relative to the last full sweep
            // triggers an immediate full-genome CAVI verification/refresh sweep.
            if (elbo_delta <= conv_tol && max_beta_change <= config.beta_tol)
                || (last_full_elbo_per_row > 0.0 && active_elbo_per_row < last_full_elbo_per_row)
            {
                need_full_sweep = true;
            }
        }
    }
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
    let mean_active_size = if active_sweeps > 0 {
        (active_size_sum as f64) / (active_sweeps as f64)
    } else {
        p as f64
    };
    let stop_reason = if converged {
        BayesRViStopReason::Converged
    } else if full_sweeps >= config.max_iter {
        BayesRViStopReason::MaxFullSweeps
    } else {
        BayesRViStopReason::MaxTotalSweeps
    };
    let final_active_size = if has_active_partition {
        active_indices.len()
    } else {
        p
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
        elbo_sweep_indices,
        max_elbo_drop,
        converged,
        stop_reason,
        max_full_sweeps: config.max_iter,
        max_total_sweeps,
        actual_iterations,
        full_sweeps,
        active_sweeps,
        final_active_size,
        mean_active_size,
        reentry_count,
        cache_refreshes,
        genotype_rows_read,
        cache_bytes_peak,
        hyperparam_accel: config.hyperparam_accel,
        squarem_accepted_steps,
        squarem_rejected_steps,
        squarem_trial_sweeps,
        squarem_invalid_proposals,
        squarem_backup_bytes,
        gram_cache_bytes,
        gram_popcount_blocks,
        gram_dsyrk_missing_blocks,
        gram_dsyrk_subset_blocks,
        gram_dsyrk_large_n_blocks,
        solver: BayesRSolver::ActiveVi,
    })
}

/// Solve small symmetric positive-definite system `A x = b` via Cholesky
/// decomposition, returning `(x, ln|A|)`.
fn solve_spd_cholesky_with_logdet(
    a: &[f64],
    b: &[f64],
    q: usize,
) -> Result<(Vec<f64>, f64), String> {
    let mut l = vec![0.0_f64; q * q];
    let mut logdet = 0.0_f64;
    for i in 0..q {
        for j in 0..=i {
            let mut sum = a[i * q + j];
            for k in 0..j {
                sum -= l[i * q + k] * l[j * q + k];
            }
            if i == j {
                if !(sum.is_finite() && sum > 0.0) {
                    return Err(
                        "HybridVi REML covariate Gram matrix is not positive definite".to_string(),
                    );
                }
                let diag = sum.sqrt();
                l[i * q + j] = diag;
                logdet += 2.0 * diag.ln();
            } else {
                l[i * q + j] = sum / l[j * q + j];
            }
        }
    }
    let mut z = vec![0.0_f64; q];
    for i in 0..q {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * q + k] * z[k];
        }
        z[i] = sum / l[i * q + i];
    }
    let mut x = vec![0.0_f64; q];
    for i in (0..q).rev() {
        let mut sum = z[i];
        for k in (i + 1)..q {
            sum -= l[k * q + i] * x[k];
        }
        x[i] = sum / l[i * q + i];
    }
    Ok((x, logdet))
}

/// Exact 1D profile REML over `h2 in [1e-5, 0.99999]` in GRM eigenspace.
/// Supports arbitrary fixed-effect covariates `utx` (`n x q`, row-major).
fn fit_hybrid_reml_1d(
    d: &[f64],
    uty: &[f64],
    utx: &[f64],
    q: usize,
) -> Result<(f64, Vec<f64>, f64, f64), String> {
    let n = d.len();
    let df = (n.saturating_sub(q)).max(1) as f64;
    let eval_ll = |h2: f64| -> Result<(f64, Vec<f64>, f64), String> {
        let mut logdet_v = 0.0_f64;
        if q == 1 {
            let mut sum_w11 = INV_VAR_B_FIXED;
            let mut sum_w1y = 0.0_f64;
            for i in 0..n {
                let vi = (h2 * d[i] + (1.0 - h2)).max(VAR_FLOOR);
                let wi = 1.0 / vi;
                logdet_v += vi.ln();
                let x0 = utx[i];
                sum_w11 += wi * x0 * x0;
                sum_w1y += wi * x0 * uty[i];
            }
            let alpha0 = sum_w1y / sum_w11.max(VAR_FLOOR);
            let mut rss_w = 0.0_f64;
            for i in 0..n {
                let vi = (h2 * d[i] + (1.0 - h2)).max(VAR_FLOOR);
                let ri = uty[i] - alpha0 * utx[i];
                rss_w += ri * ri / vi;
            }
            let sigma_p2 = (rss_w / df).max(VAR_FLOOR);
            let ll = -0.5 * (logdet_v + sum_w11.max(VAR_FLOOR).ln() + df * sigma_p2.ln());
            Ok((ll, vec![alpha0], sigma_p2))
        } else {
            let mut a = vec![0.0_f64; q * q];
            let mut b = vec![0.0_f64; q];
            for k in 0..q {
                a[k * q + k] = INV_VAR_B_FIXED;
            }
            for i in 0..n {
                let vi = (h2 * d[i] + (1.0 - h2)).max(VAR_FLOOR);
                let wi = 1.0 / vi;
                logdet_v += vi.ln();
                let x_row = &utx[i * q..(i + 1) * q];
                let yi = uty[i];
                for r in 0..q {
                    let wxr = wi * x_row[r];
                    b[r] += wxr * yi;
                    for c in 0..=r {
                        a[r * q + c] += wxr * x_row[c];
                    }
                }
            }
            for r in 0..q {
                for c in (r + 1)..q {
                    a[r * q + c] = a[c * q + r];
                }
            }
            let (alpha, logdet_a) = solve_spd_cholesky_with_logdet(&a, &b, q)?;
            let mut rss_w = 0.0_f64;
            for i in 0..n {
                let vi = (h2 * d[i] + (1.0 - h2)).max(VAR_FLOOR);
                let x_row = &utx[i * q..(i + 1) * q];
                let mut pred = 0.0_f64;
                for k in 0..q {
                    pred += x_row[k] * alpha[k];
                }
                let ri = uty[i] - pred;
                rss_w += ri * ri / vi;
            }
            let sigma_p2 = (rss_w / df).max(VAR_FLOOR);
            let ll = -0.5 * (logdet_v + logdet_a + df * sigma_p2.ln());
            Ok((ll, alpha, sigma_p2))
        }
    };

    let grid_n = 50usize;
    let mut best_h2 = 0.5_f64;
    let mut best_ll = f64::NEG_INFINITY;
    for g in 0..=grid_n {
        let h2 = 1.0e-4 + (0.999 - 1.0e-4) * (g as f64) / (grid_n as f64);
        let (ll, _, _) = eval_ll(h2)?;
        if ll > best_ll {
            best_ll = ll;
            best_h2 = h2;
        }
    }
    let step = (0.999 - 1.0e-4) / (grid_n as f64);
    let mut lo = (best_h2 - step).max(1.0e-5);
    let mut hi = (best_h2 + step).min(0.99999);
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - phi * (hi - lo);
    let mut d_pt = lo + phi * (hi - lo);
    let mut fc = eval_ll(c)?.0;
    let mut fd = eval_ll(d_pt)?.0;
    for _ in 0..40 {
        if fc < fd {
            lo = c;
            c = d_pt;
            fc = fd;
            d_pt = lo + phi * (hi - lo);
            fd = eval_ll(d_pt)?.0;
        } else {
            hi = d_pt;
            d_pt = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = eval_ll(c)?.0;
        }
    }
    let h2_opt = 0.5 * (lo + hi);
    let (_, alpha_opt, sigma_p2) = eval_ll(h2_opt)?;
    Ok((
        h2_opt,
        alpha_opt,
        (h2_opt * sigma_p2).max(VAR_FLOOR),
        ((1.0 - h2_opt) * sigma_p2).max(VAR_FLOOR),
    ))
}

/// Whitened Hybrid GBLUP + Multi-Order Sparse BayesR-VI (`FB1+M2`).
///
/// For `n <= HYBRID_VI_MAX_N` (6,000) within memory budget, performs:
/// 1. Exact GRM `K = (1/P) Z Z^T`, eigendecomposition `K = U diag(d) U^T`, and
///    rotated genotypes `Z_rot = U^T Z`.
/// 2. Two outer cycles of 1D profile REML whitening + `K = 4` Rayon-parallel
///    scan-order BayesR-VI chains (`Forward`, `Reverse`, `Permuted(101)`,
///    `Permuted(202)`) with `SquaremPi` acceleration.
/// 3. Final polygenic BLUP on the sparse residual, returning a single combined
///    `(alpha, beta_total)` vector compatible with standard linear prediction.
///
/// Automatically falls back to `bayesr_vi_core_impl` (ExactBlockGS) when
/// `n > HYBRID_VI_MAX_N`, `n < 4`, `q >= n`, or dense workspace exceeds budget.
#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi_hybrid_core_impl<B: BayesMarkerBackend>(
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
    let mem_needed = n
        .saturating_mul(p)
        .saturating_mul(12)
        .saturating_add(n.saturating_mul(n).saturating_mul(8));
    if n < 4 || n > HYBRID_VI_MAX_N || q >= n || mem_needed > HYBRID_VI_MAX_MEM_BYTES {
        return bayesr_vi_core_impl(backend, dense_matrix, y, x, q, config);
    }

    // 1. Chunked GRM K = (1/P) Z Z^T in col-major (n x n, upper triangle).
    let inv_p = 1.0 / (p as f64);
    let mut k_mat = vec![0.0_f64; n * n];
    let mut chunk_f64: Vec<f64> = Vec::new();
    let mut first_chunk = true;
    if let Some(m_dense) = dense_matrix {
        let mut row_start = 0usize;
        while row_start < p {
            let chunk_rows = (p - row_start).min(HYBRID_VI_CHUNK_ROWS);
            let elems = chunk_rows * n;
            chunk_f64.resize(elems, 0.0);
            let src = &m_dense[row_start * n..(row_start + chunk_rows) * n];
            for (dst, &v) in chunk_f64.iter_mut().zip(src.iter()) {
                *dst = v as f64;
            }
            let beta = if first_chunk { 0.0 } else { 1.0 };
            unsafe {
                cblas_dsyrk_dispatch(
                    CBLAS_COL_MAJOR,
                    CBLAS_UPPER,
                    CBLAS_NO_TRANS,
                    n as CblasInt,
                    chunk_rows as CblasInt,
                    inv_p,
                    chunk_f64.as_ptr(),
                    n as CblasInt,
                    beta,
                    k_mat.as_mut_ptr(),
                    n as CblasInt,
                );
            }
            first_chunk = false;
            row_start += chunk_rows;
        }
    } else {
        backend.for_each_block(|row_start, row_end, marker_block| {
            let chunk_rows = row_end - row_start;
            let elems = chunk_rows * n;
            chunk_f64.resize(elems, 0.0);
            for (dst, &v) in chunk_f64.iter_mut().zip(marker_block[..elems].iter()) {
                *dst = v as f64;
            }
            let beta = if first_chunk { 0.0 } else { 1.0 };
            unsafe {
                cblas_dsyrk_dispatch(
                    CBLAS_COL_MAJOR,
                    CBLAS_UPPER,
                    CBLAS_NO_TRANS,
                    n as CblasInt,
                    chunk_rows as CblasInt,
                    inv_p,
                    chunk_f64.as_ptr(),
                    n as CblasInt,
                    beta,
                    k_mat.as_mut_ptr(),
                    n as CblasInt,
                );
            }
            first_chunk = false;
            Ok(())
        })?;
    }

    // 2. Eigendecomposition K = U diag(d) U^T via LAPACK dsyevd.
    let mut d = vec![0.0_f64; n];
    let jobz = b'V' as std::os::raw::c_char;
    let uplo = b'U' as std::os::raw::c_char;
    let n_i = n as CblasInt;
    let mut info: CblasInt = 0;
    let mut work_q = [0.0_f64; 1];
    let mut iwork_q = [0 as CblasInt; 1];
    let lwork_q: CblasInt = -1;
    let liwork_q: CblasInt = -1;
    unsafe {
        lapack_dsyevd_dispatch(
            &jobz,
            &uplo,
            &n_i,
            k_mat.as_mut_ptr(),
            &n_i,
            d.as_mut_ptr(),
            work_q.as_mut_ptr(),
            &lwork_q,
            iwork_q.as_mut_ptr(),
            &liwork_q,
            &mut info,
        )
        .map_err(|e| format!("HybridVi dsyevd workspace query failed: {e}"))?;
    }
    if info != 0 {
        return Err(format!(
            "HybridVi dsyevd workspace query returned info={info}"
        ));
    }
    let lwork = (work_q[0] as CblasInt).max(1);
    let liwork = iwork_q[0].max(1);
    let mut work = vec![0.0_f64; lwork as usize];
    let mut iwork = vec![0 as CblasInt; liwork as usize];
    unsafe {
        lapack_dsyevd_dispatch(
            &jobz,
            &uplo,
            &n_i,
            k_mat.as_mut_ptr(),
            &n_i,
            d.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            iwork.as_mut_ptr(),
            &liwork,
            &mut info,
        )
        .map_err(|e| format!("HybridVi dsyevd failed: {e}"))?;
    }
    if info != 0 {
        return Err(format!("HybridVi dsyevd failed with info={info}"));
    }
    drop(work);
    drop(iwork);
    for v in &mut d {
        if !v.is_finite() || *v < 0.0 {
            *v = 0.0;
        }
    }

    // 3. Rotate phenotypes, covariates, intercept vector, and genotypes: Z_rot = U^T Z.
    let mut uty = vec![0.0_f64; n];
    let mut ut1 = vec![0.0_f64; n];
    let mut utx = vec![0.0_f64; n * q];
    for i in 0..n {
        let u_col = &k_mat[i * n..(i + 1) * n];
        let mut sy = 0.0_f64;
        let mut s1 = 0.0_f64;
        for r in 0..n {
            let ur = u_col[r];
            sy += ur * y[r];
            s1 += ur;
            let x_row = &x[r * q..(r + 1) * q];
            let utx_row = &mut utx[i * q..(i + 1) * q];
            for k in 0..q {
                utx_row[k] += ur * x_row[k];
            }
        }
        uty[i] = sy;
        ut1[i] = s1;
    }

    let mut z_rot = vec![0.0_f64; n * p];
    if let Some(m_dense) = dense_matrix {
        let mut row_start = 0usize;
        while row_start < p {
            let chunk_rows = (p - row_start).min(HYBRID_VI_CHUNK_ROWS);
            let elems = chunk_rows * n;
            chunk_f64.resize(elems, 0.0);
            let src = &m_dense[row_start * n..(row_start + chunk_rows) * n];
            for (dst, &v) in chunk_f64.iter_mut().zip(src.iter()) {
                *dst = v as f64;
            }
            unsafe {
                cblas_dgemm_dispatch(
                    CBLAS_COL_MAJOR,
                    CBLAS_TRANS,
                    CBLAS_NO_TRANS,
                    n as CblasInt,
                    chunk_rows as CblasInt,
                    n as CblasInt,
                    1.0,
                    k_mat.as_ptr(),
                    n as CblasInt,
                    chunk_f64.as_ptr(),
                    n as CblasInt,
                    0.0,
                    z_rot[row_start * n..].as_mut_ptr(),
                    n as CblasInt,
                );
            }
            row_start += chunk_rows;
        }
    } else {
        backend.for_each_block(|row_start, row_end, marker_block| {
            let chunk_rows = row_end - row_start;
            let elems = chunk_rows * n;
            chunk_f64.resize(elems, 0.0);
            for (dst, &v) in chunk_f64.iter_mut().zip(marker_block[..elems].iter()) {
                *dst = v as f64;
            }
            unsafe {
                cblas_dgemm_dispatch(
                    CBLAS_COL_MAJOR,
                    CBLAS_TRANS,
                    CBLAS_NO_TRANS,
                    n as CblasInt,
                    chunk_rows as CblasInt,
                    n as CblasInt,
                    1.0,
                    k_mat.as_ptr(),
                    n as CblasInt,
                    chunk_f64.as_ptr(),
                    n as CblasInt,
                    0.0,
                    z_rot[row_start * n..].as_mut_ptr(),
                    n as CblasInt,
                );
            }
            Ok(())
        })?;
    }
    drop(chunk_f64);
    drop(k_mat);

    // 4. Two outer cycles of Whitened Multi-Order (K=4) Sparse BayesR-VI.
    let par_pool: Option<Arc<rayon::ThreadPool>> = backend.thread_pool().cloned();
    let orders = [
        ScanOrder::Forward,
        ScanOrder::Reverse,
        ScanOrder::Permuted(101),
        ScanOrder::Permuted(202),
    ];
    let c1_iter = HYBRID_VI_CYCLE1_MAX_ITER.min(config.max_iter).max(1);
    let c2_iter = HYBRID_VI_CYCLE2_MAX_ITER.min(config.max_iter).max(1);
    let eff_tol = HYBRID_VI_TOL.max(config.beta_tol).max(config.elbo_abs_tol);
    let eff_elbo_rel_tol = HYBRID_VI_ELBO_REL_TOL.max(config.elbo_rel_tol);

    let mut m_w = vec![0.0_f32; n * p];
    let mut w = vec![0.0_f64; n];
    let mut y_w = vec![0.0_f64; n];
    let mut x_w = vec![0.0_f64; n * q];

    let run_whitened_k4 = |h2: f64,
                           max_it: usize,
                           w_buf: &mut [f64],
                           y_w_buf: &mut [f64],
                           x_w_buf: &mut [f64],
                           m_w_buf: &mut [f32]|
     -> Result<Vec<BayesRViResult>, String> {
        for i in 0..n {
            let wi = 1.0 / (h2 * d[i] + (1.0 - h2)).max(VAR_FLOOR).sqrt();
            w_buf[i] = wi;
            y_w_buf[i] = wi * uty[i];
            for k in 0..q {
                x_w_buf[i * q + k] = wi * utx[i * q + k];
            }
        }
        run_in_pool(par_pool.as_ref(), || {
            m_w_buf.par_chunks_mut(n).enumerate().for_each(|(j, dst)| {
                let src = &z_rot[j * n..(j + 1) * n];
                for i in 0..n {
                    dst[i] = (w_buf[i] * src[i]) as f32;
                }
            });
            orders
                .par_iter()
                .map(|&ord| {
                    let chain_cfg = BayesRViConfig {
                        max_iter: max_it,
                        max_total_sweeps: None,
                        elbo_abs_tol: eff_tol,
                        elbo_rel_tol: eff_elbo_rel_tol,
                        beta_tol: eff_tol,
                        prior_ss_e: None,
                        initial_sigma_e2: None,
                        initial_sigma_lambda2: None,
                        scan_order: ord,
                        hyperparam_accel: HyperparamAccel::SquaremPi,
                        block_gs_size: None,
                        ..config.clone()
                    };
                    bayesr_vi_dense_dispatch(
                        BayesRSolver::Vi,
                        m_w_buf,
                        y_w_buf,
                        x_w_buf,
                        q,
                        &chain_cfg,
                    )
                })
                .collect()
        })
    };

    // Cycle 1
    let (h2_1, _, _, _) = fit_hybrid_reml_1d(&d, &uty, &utx, q)?;
    let c1_chains = run_whitened_k4(h2_1, c1_iter, &mut w, &mut y_w, &mut x_w, &mut m_w)?;
    let inv_k = 1.0 / (c1_chains.len() as f64);
    let mut beta_sp1 = vec![0.0_f64; p];
    let mut c1_sweeps = 0usize;
    let mut c1_rows = 0usize;
    for res in &c1_chains {
        c1_sweeps = c1_sweeps.max(res.full_sweeps);
        c1_rows = c1_rows.saturating_add(res.genotype_rows_read);
        for j in 0..p {
            beta_sp1[j] += res.beta[j] * inv_k;
        }
    }

    // Cycle 2
    let mut uty_rem = uty.clone();
    for j in 0..p {
        let bj = beta_sp1[j];
        if bj != 0.0 {
            let col = &z_rot[j * n..(j + 1) * n];
            for i in 0..n {
                uty_rem[i] -= col[i] * bj;
            }
        }
    }
    let (h2_2, _, _, _) = fit_hybrid_reml_1d(&d, &uty_rem, &utx, q)?;
    let c2_chains = run_whitened_k4(h2_2, c2_iter, &mut w, &mut y_w, &mut x_w, &mut m_w)?;
    drop(m_w);

    let mut beta_sp2 = vec![0.0_f64; p];
    let mut varbeta = vec![0.0_f64; p];
    let mut second_moment = vec![0.0_f64; p];
    let mut pip = vec![0.0_f64; p];
    let mut component_prob = vec![0.0_f64; p * BAYESR_VI_COMPONENTS];
    let mut cond_mean = vec![0.0_f64; p * BAYESR_VI_COMPONENTS];
    let mut cond_var = vec![0.0_f64; p * BAYESR_VI_COMPONENTS];
    let mut pi_avg = [0.0_f64; BAYESR_VI_COMPONENTS];
    let mut sigma_lambda2_avg = 0.0_f64;
    let mut elbo_avg = 0.0_f64;
    let mut max_elbo_drop = 0.0_f64;
    let mut c2_sweeps = 0usize;
    let mut c2_rows = 0usize;
    let mut any_converged = false;
    let mut sq_acc = 0usize;
    let mut sq_rej = 0usize;
    let mut sq_trial = 0usize;
    let mut sq_inv = 0usize;
    let mut sq_bytes = 0usize;

    for res in &c2_chains {
        c2_sweeps = c2_sweeps.max(res.full_sweeps);
        c2_rows = c2_rows.saturating_add(res.genotype_rows_read);
        any_converged |= res.converged;
        max_elbo_drop = max_elbo_drop.max(res.max_elbo_drop);
        elbo_avg += res.elbo * inv_k;
        sigma_lambda2_avg += res.sigma_lambda2 * inv_k;
        sq_acc += res.squarem_accepted_steps;
        sq_rej += res.squarem_rejected_steps;
        sq_trial += res.squarem_trial_sweeps;
        sq_inv += res.squarem_invalid_proposals;
        sq_bytes = sq_bytes.max(res.squarem_backup_bytes);
        for k in 0..BAYESR_VI_COMPONENTS {
            pi_avg[k] += res.pi[k] * inv_k;
        }
        for j in 0..p {
            beta_sp2[j] += res.beta[j] * inv_k;
            varbeta[j] += res.varbeta[j] * inv_k;
            second_moment[j] += res.second_moment[j] * inv_k;
            pip[j] += res.pip[j] * inv_k;
        }
        for idx in 0..(p * BAYESR_VI_COMPONENTS) {
            component_prob[idx] += res.component_prob[idx] * inv_k;
            cond_mean[idx] += res.cond_mean[idx] * inv_k;
            cond_var[idx] += res.cond_var[idx] * inv_k;
        }
    }

    // 5. Final polygenic BLUP on sparse residual + single combined effect vector.
    let mut uty_poly = uty.clone();
    for j in 0..p {
        let bj = beta_sp2[j];
        if bj != 0.0 {
            let col = &z_rot[j * n..(j + 1) * n];
            for i in 0..n {
                uty_poly[i] -= col[i] * bj;
            }
        }
    }
    let (_, alpha_fin, sigma_u2, sigma_e2) = fit_hybrid_reml_1d(&d, &uty_poly, &utx, q)?;
    let mut c_vec = vec![0.0_f64; n];
    for i in 0..n {
        let mut x_alpha = 0.0_f64;
        let utx_row = &utx[i * q..(i + 1) * q];
        for k in 0..q {
            x_alpha += utx_row[k] * alpha_fin[k];
        }
        let vi = (sigma_u2 * d[i] + sigma_e2).max(VAR_FLOOR);
        c_vec[i] = (sigma_u2 / vi) * (uty_poly[i] - x_alpha);
    }

    let mut beta_total = vec![0.0_f64; p];
    for j in 0..p {
        let col = &z_rot[j * n..(j + 1) * n];
        let mut dot = 0.0_f64;
        for i in 0..n {
            dot += col[i] * c_vec[i];
        }
        beta_total[j] = beta_sp2[j] + inv_p * dot;
    }

    // Exact genetic variance of g = Z beta_total in orthogonalized eigenspace.
    let mut g_rot = vec![0.0_f64; n];
    for j in 0..p {
        let bj = beta_total[j];
        if bj != 0.0 {
            let col = &z_rot[j * n..(j + 1) * n];
            for i in 0..n {
                g_rot[i] += col[i] * bj;
            }
        }
    }
    let g_norm2 = ddot_f64(&g_rot, &g_rot);
    let g_sum = ddot_f64(&ut1, &g_rot);
    let var_g = ((g_norm2 - g_sum * g_sum / (n as f64)) / ((n - 1) as f64)).max(0.0);
    let vare = sigma_e2.max(VAR_FLOOR);
    let h2_mean = if var_g + vare > 0.0 {
        var_g / (var_g + vare)
    } else {
        0.0
    };

    let total_sweeps = c1_sweeps.saturating_add(c2_sweeps);
    let stop_reason = if any_converged {
        BayesRViStopReason::Converged
    } else {
        BayesRViStopReason::MaxFullSweeps
    };

    Ok(BayesRViResult {
        beta: beta_total,
        alpha: alpha_fin,
        varbeta,
        second_moment,
        vare,
        var_g,
        h2_mean,
        pip,
        component_prob,
        cond_mean,
        cond_var,
        pi: pi_avg,
        sigma_lambda2: sigma_lambda2_avg,
        elbo: elbo_avg,
        elbo_trace: c2_chains[0].elbo_trace.clone(),
        elbo_sweep_indices: c2_chains[0].elbo_sweep_indices.clone(),
        max_elbo_drop,
        converged: any_converged,
        stop_reason,
        max_full_sweeps: c1_iter.saturating_add(c2_iter),
        max_total_sweeps: c1_iter.saturating_add(c2_iter),
        actual_iterations: total_sweeps,
        full_sweeps: total_sweeps,
        active_sweeps: 0,
        final_active_size: p,
        mean_active_size: p as f64,
        reentry_count: 0,
        cache_refreshes: 0,
        genotype_rows_read: c1_rows.saturating_add(c2_rows),
        cache_bytes_peak: 0,
        hyperparam_accel: HyperparamAccel::SquaremPi,
        squarem_accepted_steps: sq_acc,
        squarem_rejected_steps: sq_rej,
        squarem_trial_sweeps: sq_trial,
        squarem_invalid_proposals: sq_inv,
        squarem_backup_bytes: sq_bytes,
        gram_cache_bytes: 0,
        gram_popcount_blocks: 0,
        gram_dsyrk_missing_blocks: 0,
        gram_dsyrk_subset_blocks: 0,
        gram_dsyrk_large_n_blocks: 0,
        solver: BayesRSolver::HybridVi,
    })
}

/// Dispatch helper enforcing explicit solver separation between Gibbs, VI (P0),
/// ActiveVI (P1.1 CPU dynamic active set), and HybridVi (Whitened FB1+M2).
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
        BayesRSolver::ActiveVi => {
            let n = y.len();
            let p = m
                .len()
                .checked_div(n)
                .ok_or_else(|| "BayesR VI M has incompatible dimensions".to_string())?;
            let mut backend = DenseBayesBackend::new(m, n, p)?;
            bayesr_vi_active_core_impl(&mut backend, Some(m), y, x, q, config)
        }
        BayesRSolver::HybridVi => {
            let n = y.len();
            let p = m
                .len()
                .checked_div(n)
                .ok_or_else(|| "BayesR VI M has incompatible dimensions".to_string())?;
            let mut backend = DenseBayesBackend::new(m, n, p)?;
            bayesr_vi_hybrid_core_impl(&mut backend, Some(m), y, x, q, config)
        }
        BayesRSolver::Gibbs => Err(
            "BayesRSolver::Gibbs must be dispatched to the existing bayesr Gibbs entry points"
                .to_string(),
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi_packed_core_impl_with_solver<'a>(
    solver: BayesRSolver,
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
    if solver == BayesRSolver::Gibbs {
        return Err(
            "BayesRSolver::Gibbs must be dispatched to the existing bayesr Gibbs entry points"
                .to_string(),
        );
    }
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
        #[cfg(test)]
        vi_profile_add(|p| p.backend = Some(ViProfileBackend::PredecodedDense));
        let mut dense_backend =
            DenseBayesBackend::new(&m_dense, sample_indices.len(), p)?.with_pool(pool);
        return match solver {
            BayesRSolver::Vi => {
                bayesr_vi_core_impl(&mut dense_backend, Some(&m_dense), y, x, q, config)
            }
            BayesRSolver::ActiveVi => {
                bayesr_vi_active_core_impl(&mut dense_backend, Some(&m_dense), y, x, q, config)
            }
            BayesRSolver::HybridVi => {
                bayesr_vi_hybrid_core_impl(&mut dense_backend, Some(&m_dense), y, x, q, config)
            }
            BayesRSolver::Gibbs => unreachable!(),
        };
    }
    match solver {
        BayesRSolver::Vi => bayesr_vi_core_impl(&mut backend, None, y, x, q, config),
        BayesRSolver::ActiveVi => bayesr_vi_active_core_impl(&mut backend, None, y, x, q, config),
        BayesRSolver::HybridVi => bayesr_vi_hybrid_core_impl(&mut backend, None, y, x, q, config),
        BayesRSolver::Gibbs => unreachable!(),
    }
}

#[allow(dead_code, clippy::too_many_arguments)]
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
    bayesr_vi_packed_core_impl_with_solver(
        BayesRSolver::Vi,
        source,
        n_samples_total,
        y,
        row_flip,
        row_mean,
        row_inv_sd,
        packed_row_indices,
        sample_indices,
        x,
        q,
        config,
        block_rows,
        pool,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bayesr_vi_stream_bed_core_impl_with_solver(
    solver: BayesRSolver,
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
    if solver == BayesRSolver::Gibbs {
        return Err(
            "BayesRSolver::Gibbs must be dispatched to the existing bayesr Gibbs entry points"
                .to_string(),
        );
    }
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
    bayesr_vi_packed_core_impl_with_solver(
        solver,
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

#[cfg(test)]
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
    bayesr_vi_stream_bed_core_impl_with_solver(
        BayesRSolver::Vi,
        prefix,
        y,
        n_samples,
        row_indices_raw,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_indices,
        x,
        q,
        config,
        block_rows,
        mmap_window_mb,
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
    out.set_item(
        "elbo_sweep_indices",
        result.elbo_sweep_indices.into_pyarray(py),
    )?;
    out.set_item("max_elbo_drop", result.max_elbo_drop)?;
    out.set_item("converged", result.converged)?;
    out.set_item("stop_reason", result.stop_reason.as_str())?;
    out.set_item("max_full_sweeps", result.max_full_sweeps)?;
    out.set_item("max_total_sweeps", result.max_total_sweeps)?;
    out.set_item("actual_iterations", result.actual_iterations)?;
    out.set_item("full_sweeps", result.full_sweeps)?;
    out.set_item("active_sweeps", result.active_sweeps)?;
    out.set_item("final_active_size", result.final_active_size)?;
    out.set_item("mean_active_size", result.mean_active_size)?;
    out.set_item("reentry_count", result.reentry_count)?;
    out.set_item("cache_refreshes", result.cache_refreshes)?;
    out.set_item("genotype_rows_read", result.genotype_rows_read)?;
    out.set_item("cache_bytes_peak", result.cache_bytes_peak)?;
    out.set_item("hyperparam_accel", result.hyperparam_accel.as_str())?;
    out.set_item("squarem_accepted_steps", result.squarem_accepted_steps)?;
    out.set_item("squarem_rejected_steps", result.squarem_rejected_steps)?;
    out.set_item("squarem_trial_sweeps", result.squarem_trial_sweeps)?;
    out.set_item(
        "squarem_invalid_proposals",
        result.squarem_invalid_proposals,
    )?;
    out.set_item("squarem_backup_bytes", result.squarem_backup_bytes)?;
    out.set_item("gram_cache_bytes", result.gram_cache_bytes)?;
    out.set_item("gram_popcount_blocks", result.gram_popcount_blocks)?;
    out.set_item(
        "gram_dsyrk_missing_blocks",
        result.gram_dsyrk_missing_blocks,
    )?;
    out.set_item("gram_dsyrk_subset_blocks", result.gram_dsyrk_subset_blocks)?;
    out.set_item(
        "gram_dsyrk_large_n_blocks",
        result.gram_dsyrk_large_n_blocks,
    )?;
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
    solver = "vi",
    hyperparam_accel = "none",
    block_gs_size = None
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
    hyperparam_accel: &str,
    block_gs_size: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    validate_pyo3_tolerances(elbo_tol, beta_tol)?;
    let parsed_solver = BayesRSolver::parse(solver).map_err(PyValueError::new_err)?;
    let parsed_hyper =
        HyperparameterUpdate::parse(hyperparam_update).map_err(PyValueError::new_err)?;
    let parsed_accel = HyperparamAccel::parse(hyperparam_accel).map_err(PyValueError::new_err)?;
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
        hyperparam_accel: parsed_accel,
        block_gs_size,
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
    block_rows = None,
    solver = "vi",
    hyperparam_accel = "none",
    block_gs_size = None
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
    solver: &str,
    hyperparam_accel: &str,
    block_gs_size: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    if n_samples == 0 {
        return Err(PyValueError::new_err("BayesR VI n_samples must be > 0"));
    }
    validate_pyo3_tolerances(elbo_tol, beta_tol)?;
    let parsed_solver = BayesRSolver::parse(solver).map_err(PyValueError::new_err)?;
    let parsed_hyper =
        HyperparameterUpdate::parse(hyperparam_update).map_err(PyValueError::new_err)?;
    let parsed_accel = HyperparamAccel::parse(hyperparam_accel).map_err(PyValueError::new_err)?;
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
        hyperparam_accel: parsed_accel,
        block_gs_size,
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
        bayesr_vi_packed_core_impl_with_solver(
            parsed_solver,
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
    mmap_window_mb = None,
    solver = "vi",
    hyperparam_accel = "none",
    block_gs_size = None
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
    solver: &str,
    hyperparam_accel: &str,
    block_gs_size: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    if n_samples == 0 {
        return Err(PyValueError::new_err("BayesR VI n_samples must be > 0"));
    }
    validate_pyo3_tolerances(elbo_tol, beta_tol)?;
    let parsed_solver = BayesRSolver::parse(solver).map_err(PyValueError::new_err)?;
    let parsed_hyper =
        HyperparameterUpdate::parse(hyperparam_update).map_err(PyValueError::new_err)?;
    let parsed_accel = HyperparamAccel::parse(hyperparam_accel).map_err(PyValueError::new_err)?;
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
        hyperparam_accel: parsed_accel,
        block_gs_size,
        ..BayesRViConfig::default()
    };
    let pool_owned = get_cached_pool(threads)?;
    let pool = pool_owned.as_ref();
    let result = py.detach(|| {
        bayesr_vi_stream_bed_core_impl_with_solver(
            parsed_solver,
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

        // Dispatch checks: ActiveVi (P1.1) succeeds; Gibbs stays isolated in bayesr.rs
        let r_active = bayesr_vi_dense_dispatch(
            BayesRSolver::ActiveVi,
            &m,
            &y,
            &x,
            1,
            &BayesRViConfig::default(),
        )
        .expect("ActiveVi should succeed");
        assert_eq!(r_active.solver, BayesRSolver::ActiveVi);
        assert!(r_active.converged);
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

    // -------------------------------------------------------------------------
    // Test 12 (P1.1): ActiveVi matches Full CAVI & exact ELBO decomposition
    // -------------------------------------------------------------------------
    #[test]
    fn test_12_active_vi_matches_full_cavi_and_exact_elbo_decomposition() {
        let n = 200usize;
        let p = 200usize;
        let mut rng = StdRng::seed_from_u64(1212);
        let mut m = vec![0.0_f32; p * n];
        for v in &mut m {
            *v = rng.sample::<f64, _>(StandardNormal) as f32;
        }
        standardize_rows_in_place(&mut m, n, p);
        let mut beta_true = vec![0.0_f64; p];
        beta_true[5] = 0.85;
        beta_true[42] = -0.70;
        beta_true[117] = 0.55;
        beta_true[180] = -0.45;
        let g = predict_gebv(&m, n, p, &beta_true);
        let y: Vec<f64> = g
            .iter()
            .map(|&gi| 1.0 + gi + 0.6 * rng.sample::<f64, _>(StandardNormal))
            .collect();
        let x = vec![1.0_f64; n];

        // Verify invalid active-set config parameters are rejected.
        let mut bad_cfg = BayesRViConfig::default();
        bad_cfg.active_refresh_interval = 0;
        assert!(bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &bad_cfg).is_err());
        let mut bad_cfg = BayesRViConfig::default();
        bad_cfg.active_pip_exit = 0.2;
        bad_cfg.active_pip_enter = 0.1;
        assert!(bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &bad_cfg).is_err());

        let cfg = BayesRViConfig {
            max_iter: 500,
            ..BayesRViConfig::default()
        };
        let full = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg)
            .expect("Full CAVI should succeed");
        let active = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg)
            .expect("ActiveVi should succeed");

        assert!(full.converged && active.converged);
        assert_eq!(active.solver, BayesRSolver::ActiveVi);
        assert!(
            active.active_sweeps > 0,
            "ActiveVi should run inner active sweeps"
        );
        assert!(
            active.full_sweeps < full.actual_iterations,
            "ActiveVi full_sweeps ({}) should be fewer than Full CAVI iterations ({})",
            active.full_sweeps,
            full.actual_iterations
        );
        assert!(active.final_active_size < p);
        assert!(
            (active.elbo - full.elbo).abs() < 1e-4,
            "ActiveVi ELBO ({}) vs Full CAVI ({})",
            active.elbo,
            full.elbo
        );
        assert!(pearson_corr(&active.beta, &full.beta) > 0.9999);
        assert!(pearson_corr(&active.pip, &full.pip) > 0.999);
        assert!((active.vare - full.vare).abs() < 1e-4);
        assert!((active.h2_mean - full.h2_mean).abs() < 1e-4);

        // Verify evaluate_elbo_active algebraically matches evaluate_elbo to machine precision.
        let mut backend = DenseBayesBackend::new(&m, n, p).unwrap();
        let (x2, _, _) = marker_sufficient_stats(&mut backend, n, p).unwrap();
        let residual: Vec<f64> = y
            .iter()
            .zip(predict_gebv(&m, n, p, &active.beta).iter())
            .map(|(&yi, &gi)| yi - active.alpha[0] - gi)
            .collect();
        let state = BayesRViState {
            phi: active.component_prob.clone(),
            cond_mean: active.cond_mean.clone(),
            cond_var: active.cond_var.clone(),
            beta_mean: active.beta.clone(),
            beta_second_moment: active.second_moment.clone(),
            alpha: active.alpha.clone(),
            residual,
            pi: active.pi,
            sigma_lambda2: active.sigma_lambda2,
            sigma_e2: active.vare,
        };
        let mut is_active = vec![false; p];
        let mut active_idx = Vec::new();
        for j in 0..p {
            if j % 5 == 0 || active.pip[j] > 1e-3 {
                is_active[j] = true;
                active_idx.push(j);
            }
        }
        let inactive = build_inactive_summary(&state, &x2, &cfg.gamma, &is_active);
        let elbo_full = evaluate_elbo(
            &state,
            &x2,
            &cfg.gamma,
            n,
            2.5,
            cfg.df0_e,
            0.1,
            cfg.df0_lambda,
            &cfg.dirichlet_alpha,
            cfg.hyperparam_update,
            true,
            true,
            true,
        )
        .unwrap();
        let elbo_split = evaluate_elbo_active(
            &state,
            &x2,
            &active_idx,
            &inactive,
            &cfg.gamma,
            n,
            2.5,
            cfg.df0_e,
            0.1,
            cfg.df0_lambda,
            &cfg.dirichlet_alpha,
            cfg.hyperparam_update,
            true,
            true,
            true,
        )
        .unwrap();
        assert!(
            (elbo_full - elbo_split).abs() < 1e-10,
            "elbo_full={elbo_full} vs elbo_split={elbo_split}"
        );
    }

    // -------------------------------------------------------------------------
    // Test 13 (P1.1): p >> n, strong LD, and highly polygenic benchmarks
    // -------------------------------------------------------------------------
    #[test]
    fn test_13_active_vi_p_gg_n_strong_ld_and_polygenic_benchmarks() {
        use std::time::Instant;

        fn state_memory_bytes(p: usize, n: usize) -> usize {
            // phi(4) + cond_mean(4) + cond_var(4) + beta_mean(1) + m2(1) = 14 f64s/SNP = 112 B/SNP
            p * 14 * std::mem::size_of::<f64>() + n * std::mem::size_of::<f64>()
        }

        // Regime A: p >> n sparse (n = 150, p = 3000, 10 causal SNPs)
        {
            let n = 150usize;
            let p = 3000usize;
            let mut rng = StdRng::seed_from_u64(1301);
            let mut m = vec![0.0_f32; p * n];
            for v in &mut m {
                *v = rng.sample::<f64, _>(StandardNormal) as f32;
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            for (k, &idx) in [10, 150, 420, 777, 1024, 1500, 1888, 2222, 2600, 2950]
                .iter()
                .enumerate()
            {
                beta_true[idx] = if k % 2 == 0 { 0.45 } else { -0.40 };
            }
            let g = predict_gebv(&m, n, p, &beta_true);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| 0.5 + gi + 0.7 * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];
            let cfg = BayesRViConfig::default();

            let t0 = Instant::now();
            let full = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg)
                .expect("p>>n Full CAVI");
            let full_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let active = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg)
                .expect("p>>n ActiveVi");
            let active_ms = t1.elapsed().as_secs_f64() * 1e3;

            let gebv_corr = pearson_corr(
                &predict_gebv(&m, n, p, &full.beta),
                &predict_gebv(&m, n, p, &active.beta),
            );
            let beta_corr = pearson_corr(&full.beta, &active.beta);
            let pip_corr = pearson_corr(&full.pip, &active.pip);
            let elbo_diff = (active.elbo - full.elbo).abs();
            println!(
                "[P1.1 p>>n n={n} p={p}] Full={full_ms:.1}ms ({} full) | Active={active_ms:.1}ms ({} full, {} active, mean_|A|={:.1}, final_|A|={}) | speedup={:.2}x | state={:.2}MiB | beta_r={beta_corr:.5} pip_r={pip_corr:.5} gebv_r={gebv_corr:.5} elbo_diff={elbo_diff:.3e} max_drop={:.2e}",
                full.full_sweeps,
                active.full_sweeps,
                active.active_sweeps,
                active.mean_active_size,
                active.final_active_size,
                full_ms / active_ms.max(1e-6),
                (state_memory_bytes(p, n) as f64) / (1024.0 * 1024.0),
                active.max_elbo_drop
            );
            assert!(full.converged && active.converged);
            assert!(active.active_sweeps > 0);
            assert!(active.full_sweeps <= full.full_sweeps);
            assert!(active.final_active_size < p / 2);
            assert!(beta_corr > 0.999 && gebv_corr > 0.999);
            assert!(elbo_diff < 1e-2, "p>>n elbo_diff={elbo_diff}");
        }

        // Regime B: Strong LD blocks (n = 200, p = 600, 5 blocks of 10 SNPs at r = 0.96)
        {
            let n = 200usize;
            let p = 600usize;
            let mut rng = StdRng::seed_from_u64(1302);
            let mut m = vec![0.0_f32; p * n];
            let rho = 0.96_f64;
            let noise_sd = (1.0 - rho * rho).sqrt();
            for blk in 0..5 {
                let z: Vec<f64> = (0..n).map(|_| rng.sample(StandardNormal)).collect();
                for offset in 0..10 {
                    let j = blk * 10 + offset;
                    for i in 0..n {
                        m[j * n + i] =
                            (rho * z[i] + noise_sd * rng.sample::<f64, _>(StandardNormal)) as f32;
                    }
                }
            }
            for j in 50..p {
                for i in 0..n {
                    m[j * n + i] = rng.sample::<f64, _>(StandardNormal) as f32;
                }
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            beta_true[3] = 0.70;
            beta_true[15] = -0.60;
            beta_true[27] = 0.55;
            beta_true[34] = -0.50;
            beta_true[48] = 0.45;
            let g = predict_gebv(&m, n, p, &beta_true);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| gi + 0.7 * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];
            let cfg = BayesRViConfig::default();

            let t0 = Instant::now();
            let full = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg)
                .expect("strong-LD Full CAVI");
            let full_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let active = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg)
                .expect("strong-LD ActiveVi");
            let active_ms = t1.elapsed().as_secs_f64() * 1e3;

            let gebv_corr = pearson_corr(
                &predict_gebv(&m, n, p, &full.beta),
                &predict_gebv(&m, n, p, &active.beta),
            );
            let elbo_diff = (active.elbo - full.elbo).abs();
            println!(
                "[P1.1 Strong-LD n={n} p={p}] Full={full_ms:.1}ms ({} full) | Active={active_ms:.1}ms ({} full, {} active, mean_|A|={:.1}, final_|A|={}) | speedup={:.2}x | gebv_r={gebv_corr:.5} elbo_diff={elbo_diff:.3e} max_drop={:.2e}",
                full.full_sweeps,
                active.full_sweeps,
                active.active_sweeps,
                active.mean_active_size,
                active.final_active_size,
                full_ms / active_ms.max(1e-6),
                active.max_elbo_drop
            );
            assert!(full.converged && active.converged);
            assert!(gebv_corr > 0.998, "strong-LD gebv_corr={gebv_corr}");
            for blk in 0..5 {
                let reg_inc: f64 = 1.0
                    - active.pip[blk * 10..(blk + 1) * 10]
                        .iter()
                        .map(|&pv| (1.0 - pv).max(0.0))
                        .product::<f64>();
                assert!(reg_inc > 0.95, "LD block {blk} reg_inc={reg_inc}");
            }
        }

        // Regime C: Highly polygenic (n = 200, p = 600, 200 small-effect causal SNPs)
        {
            let n = 200usize;
            let p = 600usize;
            let mut rng = StdRng::seed_from_u64(1303);
            let mut m = vec![0.0_f32; p * n];
            for v in &mut m {
                *v = rng.sample::<f64, _>(StandardNormal) as f32;
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            for j in 0..200 {
                beta_true[j] = 0.08 * rng.sample::<f64, _>(StandardNormal);
            }
            let g = predict_gebv(&m, n, p, &beta_true);
            let vg = g.iter().map(|v| v * v).sum::<f64>() / (n as f64);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| gi + (vg * 0.5).sqrt() * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];
            let cfg = BayesRViConfig {
                max_iter: 2000,
                ..BayesRViConfig::default()
            };

            let t0 = Instant::now();
            let full = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg)
                .expect("polygenic Full CAVI");
            let full_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let active = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg)
                .expect("polygenic ActiveVi");
            let active_ms = t1.elapsed().as_secs_f64() * 1e3;

            let gebv_corr = pearson_corr(
                &predict_gebv(&m, n, p, &full.beta),
                &predict_gebv(&m, n, p, &active.beta),
            );
            let beta_corr = pearson_corr(&full.beta, &active.beta);
            let elbo_diff = (active.elbo - full.elbo).abs();
            println!(
                "[P1.1 Polygenic n={n} p={p}] Full={full_ms:.1}ms ({} full) | Active={active_ms:.1}ms ({} full, {} active, mean_|A|={:.1}, final_|A|={}) | speedup={:.2}x | beta_r={beta_corr:.5} gebv_r={gebv_corr:.5} elbo_diff={elbo_diff:.3e} max_drop={:.2e}",
                full.full_sweeps,
                active.full_sweeps,
                active.active_sweeps,
                active.mean_active_size,
                active.final_active_size,
                full_ms / active_ms.max(1e-6),
                active.max_elbo_drop
            );
            assert!(full.converged && active.converged);
            assert!(beta_corr > 0.999 && gebv_corr > 0.999);
            assert!(elbo_diff < 1e-2, "polygenic elbo_diff={elbo_diff}");
        }

        // Regime D: p >> n strong-LD with settled hyperparameters (isolates E-step active-set speedup)
        {
            let n = 150usize;
            let p = 3000usize;
            let mut rng = StdRng::seed_from_u64(1304);
            let mut m = vec![0.0_f32; p * n];
            let rho = 0.96_f64;
            let noise_sd = (1.0 - rho * rho).sqrt();
            for blk in 0..5 {
                let z: Vec<f64> = (0..n).map(|_| rng.sample(StandardNormal)).collect();
                for offset in 0..10 {
                    let j = blk * 10 + offset;
                    for i in 0..n {
                        m[j * n + i] =
                            (rho * z[i] + noise_sd * rng.sample::<f64, _>(StandardNormal)) as f32;
                    }
                }
            }
            for j in 50..p {
                for i in 0..n {
                    m[j * n + i] = rng.sample::<f64, _>(StandardNormal) as f32;
                }
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            beta_true[2] = 0.70;
            beta_true[14] = -0.60;
            beta_true[26] = 0.55;
            beta_true[33] = -0.50;
            beta_true[47] = 0.45;
            let g = predict_gebv(&m, n, p, &beta_true);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| gi + 0.6 * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];
            let cfg = BayesRViConfig {
                update_pi: false,
                update_sigma_lambda2: false,
                pi_init: [0.99, 0.005, 0.003, 0.002],
                ..BayesRViConfig::default()
            };

            let t0 = Instant::now();
            let full = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg)
                .expect("fixed-hyper p>>n Full CAVI");
            let full_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let active = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg)
                .expect("fixed-hyper p>>n ActiveVi");
            let active_ms = t1.elapsed().as_secs_f64() * 1e3;

            let gebv_corr = pearson_corr(
                &predict_gebv(&m, n, p, &full.beta),
                &predict_gebv(&m, n, p, &active.beta),
            );
            let elbo_diff = (active.elbo - full.elbo).abs();
            println!(
                "[P1.1 FixedHyper-LD p>>n n={n} p={p}] Full={full_ms:.1}ms ({} full) | Active={active_ms:.1}ms ({} full, {} active, mean_|A|={:.1}, final_|A|={}) | speedup={:.2}x | gebv_r={gebv_corr:.5} elbo_diff={elbo_diff:.3e} max_drop={:.2e}",
                full.full_sweeps,
                active.full_sweeps,
                active.active_sweeps,
                active.mean_active_size,
                active.final_active_size,
                full_ms / active_ms.max(1e-6),
                active.max_elbo_drop
            );
            assert!(full.converged && active.converged);
            assert!(active.full_sweeps < full.full_sweeps);
            assert!(gebv_corr > 0.999);
            assert!(elbo_diff < 1e-4, "fixed-hyper elbo_diff={elbo_diff}");
        }
    }

    // -------------------------------------------------------------------------
    // Test 14 (P1.1): Re-entry via periodic full scan + Packed 2-bit ActiveVi parity
    // -------------------------------------------------------------------------
    #[test]
    fn test_14_active_vi_reentry_and_packed_parity() {
        // 14a: Suppressor/masking pair (SNP 0 and SNP 50 correlated at rho = 0.85 with
        // opposite effects beta_0 = -0.95, beta_50 = +1.20). In forward scan order,
        // SNP 0 is visited first while beta_50 = 0, so its marginal covariance is
        // nearly cancelled (-0.95 + 1.20 * 0.85 = +0.07) -> genuinely INACTIVE after
        // warmup=1, then RE-ENTERS on a subsequent full refresh once SNP 50 settles.
        let n = 200usize;
        let p = 80usize;
        let mut rng = StdRng::seed_from_u64(1401);
        let mut m = vec![0.0_f32; p * n];
        for v in &mut m {
            *v = rng.sample::<f64, _>(StandardNormal) as f32;
        }
        let rho = 0.85_f64;
        let ortho = (1.0 - rho * rho).sqrt();
        for i in 0..n {
            let g0 = m[i] as f64;
            let z = rng.sample::<f64, _>(StandardNormal);
            m[50 * n + i] = (rho * g0 + ortho * z) as f32;
        }
        standardize_rows_in_place(&mut m, n, p);
        let dot00: f64 = (0..n).map(|i| (m[i] as f64).powi(2)).sum();
        let dot050: f64 = (0..n).map(|i| (m[i] as f64) * (m[50 * n + i] as f64)).sum();
        let sample_rho = dot050 / dot00;
        let mut beta_true = vec![0.0_f64; p];
        beta_true[50] = 1.20;
        beta_true[0] = -sample_rho * beta_true[50];
        let g = predict_gebv(&m, n, p, &beta_true);
        // Orthogonalize residual noise against SNP 0 so its marginal score on sweep 1
        // is strictly cancelled while beta_50 == 0.
        let mut eps: Vec<f64> = (0..n)
            .map(|_| 0.4 * rng.sample::<f64, _>(StandardNormal))
            .collect();
        let proj = (0..n).map(|i| (m[i] as f64) * eps[i]).sum::<f64>() / dot00;
        for i in 0..n {
            eps[i] -= proj * (m[i] as f64);
        }
        let y: Vec<f64> = g.iter().zip(eps.iter()).map(|(&gi, &ei)| gi + ei).collect();
        let x = vec![1.0_f64; n];

        let cfg = BayesRViConfig {
            max_iter: 400,
            active_pip_enter: 0.25,
            active_pip_exit: 0.05,
            active_warmup_full_sweeps: 1,
            active_refresh_interval: 5,
            active_min_size: 1,
            ..BayesRViConfig::default()
        };

        // Explicitly verify SNP 0 is genuinely inactive right after warmup=1.
        let cfg_warmup1 = BayesRViConfig {
            max_iter: 1,
            ..cfg.clone()
        };
        let warmup1 = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_warmup1)
            .expect("warmup=1 ActiveVi");
        let delta_enter_tol = (cfg.beta_tol * 1.0e3).max(1.0e-3);
        let was_inactive_after_warmup =
            warmup1.pip[0] < cfg.active_pip_enter && warmup1.beta[0].abs() <= delta_enter_tol;
        assert!(
            was_inactive_after_warmup,
            "SNP 0 must be genuinely inactive after warmup=1: pip[0]={}, |beta[0]|={}",
            warmup1.pip[0],
            warmup1.beta[0].abs()
        );
        assert_eq!(warmup1.stop_reason, BayesRViStopReason::MaxFullSweeps);

        // Verify MaxTotalSweeps stop_reason when total sweep budget is exhausted before max_iter.
        let cfg_total_cap = BayesRViConfig {
            max_iter: 5,
            max_total_sweeps: Some(5),
            active_refresh_interval: 10,
            ..cfg.clone()
        };
        let capped =
            bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_total_cap)
                .expect("total-cap ActiveVi");
        assert!(!capped.converged);
        assert_eq!(capped.stop_reason, BayesRViStopReason::MaxTotalSweeps);
        assert_eq!(capped.actual_iterations, 5);
        assert!(capped.full_sweeps < capped.max_full_sweeps);

        // Full run: SNP 0 must re-enter via periodic full refresh and match Full CAVI.
        let full = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg)
            .expect("reentry Full CAVI");
        let active = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg)
            .expect("reentry ActiveVi");
        assert!(full.converged && active.converged);
        assert_eq!(active.stop_reason, BayesRViStopReason::Converged);
        assert!(
            active.full_sweeps >= 2,
            "must run periodic/final full refresh"
        );
        let reentered_after_full_refresh = active.reentry_count > 0 && active.pip[0] > 0.95;
        assert!(
            reentered_after_full_refresh,
            "SNP 0 must re-enter after full refresh: reentry_count={}, pip[0]={}",
            active.reentry_count, active.pip[0]
        );
        assert!(active.pip[50] > 0.95, "pip[50]={}", active.pip[50]);
        assert!((active.elbo - full.elbo).abs() < 1e-4);
        assert!(pearson_corr(&active.beta, &full.beta) > 0.9999);

        // True causal re-entry under ActiveVi + SQUAREM(pi): SNP 0 starts inactive after
        // warmup=1 (verified above), must re-enter during periodic full refresh, and match
        // Full CAVI + SQUAREM(pi).
        let cfg_sq = BayesRViConfig {
            hyperparam_accel: HyperparamAccel::SquaremPi,
            ..cfg.clone()
        };
        let full_sq = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_sq)
            .expect("reentry Full CAVI + SquaremPi");
        let active_sq = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_sq)
            .expect("reentry ActiveVi + SquaremPi");
        assert!(full_sq.converged && active_sq.converged);
        assert_eq!(active_sq.stop_reason, BayesRViStopReason::Converged);
        assert!(
            active_sq.max_elbo_drop <= 1e-9,
            "ActiveVi + SquaremPi max_elbo_drop={}",
            active_sq.max_elbo_drop
        );
        assert!(
            active_sq.full_sweeps >= 2,
            "ActiveVi + SquaremPi must run periodic/final full refresh"
        );
        assert!(
            active_sq.reentry_count > 0 && active_sq.pip[0] > 0.95,
            "SNP 0 must re-enter from inactive under SquaremPi: reentry_count={}, pip[0]={}",
            active_sq.reentry_count,
            active_sq.pip[0]
        );
        assert!(active_sq.pip[50] > 0.95, "pip[50]={}", active_sq.pip[50]);
        assert!((active_sq.elbo - full_sq.elbo).abs() < 1e-4);
        assert!(pearson_corr(&active_sq.beta, &full_sq.beta) > 0.9999);

        // Regression test: active_refresh_interval = usize::MAX must not overflow when
        // dynamic refresh scheduling increments effective_refresh_interval.
        let cfg_max_interval = BayesRViConfig {
            active_refresh_interval: usize::MAX,
            hyperparam_accel: HyperparamAccel::SquaremPi,
            ..cfg.clone()
        };
        let active_max =
            bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_max_interval)
                .expect("usize::MAX active_refresh_interval ActiveVi");
        assert!(active_max.converged);
        assert!(
            active_max.max_elbo_drop <= 1e-9,
            "usize::MAX interval max_elbo_drop={}",
            active_max.max_elbo_drop
        );
        assert!((active_max.elbo - full_sq.elbo).abs() < 1e-4);
        assert!(pearson_corr(&active_max.beta, &full_sq.beta) > 0.9999);

        // 14b: Packed 2-bit ActiveVi (with streaming block_rows < p) matches dense ActiveVi
        // and only reads/decodes active rows during cache refresh.
        let n_pack = 100usize;
        let p_pack = 64usize;
        let bps = n_pack.div_ceil(4);
        let mut packed = vec![0u8; p_pack * bps];
        let mut m_dense = vec![0.0_f32; p_pack * n_pack];
        let row_flip = vec![false; p_pack];
        let mut row_mean = vec![0.0_f32; p_pack];
        let mut row_inv_sd = vec![0.0_f32; p_pack];
        for j in 0..p_pack {
            let mut raw = vec![0.0_f64; n_pack];
            for i in 0..n_pack {
                let a1 = (rng.random::<f64>() < 0.3) as u8;
                let a2 = (rng.random::<f64>() < 0.3) as u8;
                let code = match a1 + a2 {
                    0 => 0,
                    1 => 2,
                    _ => 3,
                };
                packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                raw[i] = (a1 + a2) as f64;
            }
            let mean = raw.iter().sum::<f64>() / (n_pack as f64);
            let var = raw.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_pack as f64);
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
            let lut = crate::bayes::bayes_2bit_value_lut(false, row_mean[j], row_inv_sd[j]);
            for i in 0..n_pack {
                let code = ((packed[j * bps + (i >> 2)] >> ((i & 3) << 1)) & 3) as usize;
                m_dense[j * n_pack + i] = lut[code];
            }
        }
        let y_pack: Vec<f64> = (0..n_pack)
            .map(|i| {
                0.8 * (m_dense[3 * n_pack + i] as f64) - 0.6 * (m_dense[25 * n_pack + i] as f64)
                    + 0.5 * rng.sample::<f64, _>(StandardNormal)
            })
            .collect();
        let x_pack = vec![1.0_f64; n_pack];
        let sample_idx: Vec<usize> = (0..n_pack).collect();
        let cfg_pack = BayesRViConfig {
            active_min_size: 8,
            ..BayesRViConfig::default()
        };
        let dense_act = bayesr_vi_dense_dispatch(
            BayesRSolver::ActiveVi,
            &m_dense,
            &y_pack,
            &x_pack,
            1,
            &cfg_pack,
        )
        .expect("dense ActiveVi");
        let mut src = BayesPackedSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let mut packed_backend = PackedBayesBackend::new(
            &mut src,
            n_pack,
            p_pack,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            &sample_idx,
            Some(8),
            None,
        )
        .expect("packed backend");
        let packed_act =
            bayesr_vi_active_core_impl(&mut packed_backend, None, &y_pack, &x_pack, 1, &cfg_pack)
                .expect("packed ActiveVi");
        assert!(dense_act.converged && packed_act.converged);
        assert!(packed_act.active_sweeps > 0);
        assert!(
            packed_act.cache_refreshes > 0,
            "packed ActiveVi should refresh active row cache"
        );
        assert!(
            packed_act.cache_bytes_peak > 0
                && packed_act.cache_bytes_peak <= ACTIVE_CACHE_MAX_BYTES,
            "cache_bytes_peak={} exceeds cap {}",
            packed_act.cache_bytes_peak,
            ACTIVE_CACHE_MAX_BYTES
        );
        assert!(
            packed_act.genotype_rows_read > packed_act.full_sweeps * p_pack
                && packed_act.genotype_rows_read < packed_act.actual_iterations * p_pack,
            "packed ActiveVi genotype_rows_read ({}) must include final full sweep ({}) and stay below all-full ({})",
            packed_act.genotype_rows_read,
            packed_act.full_sweeps * p_pack,
            packed_act.actual_iterations * p_pack
        );
        let expected_dense_rows = dense_act.full_sweeps * p_pack
            + (dense_act.active_sweeps as f64 * dense_act.mean_active_size).round() as usize;
        assert_eq!(
            dense_act.genotype_rows_read, expected_dense_rows,
            "dense ActiveVi genotype_rows_read must include final converged full sweep"
        );
        let max_beta_diff = dense_act
            .beta
            .iter()
            .zip(packed_act.beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_beta_diff < 1e-10,
            "packed ActiveVi vs dense ActiveVi beta mismatch: {max_beta_diff}"
        );
        assert!((dense_act.elbo - packed_act.elbo).abs() < 1e-9);

        // 14c: Verify refresh_active_row_cache chunks long contiguous runs by backend.block_rows().
        struct ChunkCheckedBackend {
            n: usize,
            p: usize,
            block_rows: usize,
            max_call_rows: usize,
            total_rows_filled: usize,
        }
        impl BayesMarkerBackend for ChunkCheckedBackend {
            fn n_samples(&self) -> usize {
                self.n
            }
            fn n_markers(&self) -> usize {
                self.p
            }
            fn block_rows(&self) -> usize {
                self.block_rows
            }
            fn fill_block(
                &mut self,
                row_start: usize,
                row_end: usize,
                out_block: &mut [f32],
                n: usize,
            ) -> Result<(), String> {
                let rows = row_end - row_start;
                self.max_call_rows = self.max_call_rows.max(rows);
                self.total_rows_filled += rows;
                for offset in 0..rows {
                    let j = row_start + offset;
                    out_block[offset * n..(offset + 1) * n].fill(j as f32);
                }
                Ok(())
            }
        }
        let mut mock_backend = ChunkCheckedBackend {
            n: 16,
            p: 256,
            block_rows: 8,
            max_call_rows: 0,
            total_rows_filled: 0,
        };
        let contiguous_active: Vec<usize> = (10..138).collect();
        let mut cache_buf: Option<Vec<f32>> = None;
        let (ok, rows_read, cache_bytes) =
            refresh_active_row_cache(&mut mock_backend, &contiguous_active, 16, &mut cache_buf)
                .expect("chunked cache refresh should succeed");
        assert!(ok);
        assert_eq!(rows_read, 128);
        assert_eq!(mock_backend.total_rows_filled, 128);
        assert!(
            mock_backend.max_call_rows <= 8,
            "fill_block call exceeded block_rows=8: got {}",
            mock_backend.max_call_rows
        );
        assert!(cache_bytes <= ACTIVE_CACHE_MAX_BYTES);
        let buf = cache_buf.expect("cache should be populated");
        for (slot, &j) in contiguous_active.iter().enumerate() {
            assert_eq!(buf[slot * 16], j as f32);
        }

        // 14d: Real PackedBayesBackend multi-refresh capacity ceiling test
        // (n = 8,192, p = 10,000, block_rows = 1,024; refreshes 768 -> 7,168 -> 7,169).
        // Verifies exact scratch sizing (no Vec::resize doubling) and strict
        // active_cache.capacity() + scratch.capacity() <= ACTIVE_CACHE_MAX_BYTES.
        let n_cap = 8_192usize;
        let p_cap = 10_000usize;
        let bps_cap = n_cap.div_ceil(4);
        let packed_cap = vec![0u8; p_cap * bps_cap];
        let flip_cap = vec![false; p_cap];
        let mean_cap = vec![0.0_f32; p_cap];
        let inv_sd_cap = vec![1.0_f32; p_cap];
        let sample_cap: Vec<usize> = (0..n_cap).collect();
        let mut src_cap = BayesPackedSource::Resident {
            packed_flat: &packed_cap,
            bytes_per_snp: bps_cap,
        };
        let mut real_backend = PackedBayesBackend::new(
            &mut src_cap,
            n_cap,
            p_cap,
            &flip_cap,
            &mean_cap,
            &inv_sd_cap,
            None,
            &sample_cap,
            Some(1_024),
            None,
        )
        .expect("real PackedBayesBackend for capacity test");
        let mut real_cache: Option<Vec<f32>> = None;

        // Refresh 1: 768 active rows -> 24 MiB cache + 24 MiB scratch = 48 MiB.
        let act_768: Vec<usize> = (0..768).collect();
        let (ok1, rows1, bytes1) =
            refresh_active_row_cache(&mut real_backend, &act_768, n_cap, &mut real_cache)
                .expect("refresh 768");
        assert!(ok1 && rows1 == 768);
        assert_eq!(bytes1, 24 * 1024 * 1024);
        assert_eq!(real_backend.scratch_capacity_bytes(), 24 * 1024 * 1024);
        assert!(bytes1 + real_backend.scratch_capacity_bytes() <= ACTIVE_CACHE_MAX_BYTES);

        // Refresh 2: 7,168 active rows -> 224 MiB cache + 32 MiB exact scratch = 256 MiB.
        let act_7168: Vec<usize> = (0..7_168).collect();
        let (ok2, rows2, bytes2) =
            refresh_active_row_cache(&mut real_backend, &act_7168, n_cap, &mut real_cache)
                .expect("refresh 7168");
        assert!(ok2 && rows2 == 7_168);
        assert_eq!(bytes2, 224 * 1024 * 1024);
        assert_eq!(real_backend.scratch_capacity_bytes(), 32 * 1024 * 1024);
        assert!(bytes2 + real_backend.scratch_capacity_bytes() <= ACTIVE_CACHE_MAX_BYTES);

        // Refresh 3: 7,169 active rows -> exceeds 256 MiB combined budget, must be rejected.
        let act_7169: Vec<usize> = (0..7_169).collect();
        let (ok3, rows3, bytes3) =
            refresh_active_row_cache(&mut real_backend, &act_7169, n_cap, &mut real_cache)
                .expect("refresh 7169");
        assert!(!ok3 && rows3 == 0 && bytes3 == 0 && real_cache.is_none());
        assert_eq!(real_backend.scratch_capacity_bytes(), 32 * 1024 * 1024);
    }

    // -------------------------------------------------------------------------
    // Test 15 (P1.1b): ELBO-protected SQUAREM on Full CAVI (pi vs pi+sigma_lambda2)
    // -------------------------------------------------------------------------
    #[test]
    fn test_15_squarem_full_cavi_pi_vs_pi_lambda_ablation() {
        use std::time::Instant;

        fn run_ablation_case(
            label: &str,
            m: &[f32],
            y: &[f64],
            x: &[f64],
            n: usize,
            p: usize,
            max_iter: usize,
        ) -> (BayesRViResult, BayesRViResult, BayesRViResult) {
            let cfg_base = BayesRViConfig {
                max_iter,
                hyperparam_accel: HyperparamAccel::None,
                ..BayesRViConfig::default()
            };
            let cfg_pi = BayesRViConfig {
                max_iter,
                hyperparam_accel: HyperparamAccel::SquaremPi,
                ..BayesRViConfig::default()
            };
            let cfg_pilam = BayesRViConfig {
                max_iter,
                hyperparam_accel: HyperparamAccel::SquaremPiLambda,
                ..BayesRViConfig::default()
            };

            let t0 = Instant::now();
            let base = bayesr_vi_dense_dispatch(BayesRSolver::Vi, m, y, x, 1, &cfg_base)
                .expect("baseline Full CAVI");
            let ms_base = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let sq_pi = bayesr_vi_dense_dispatch(BayesRSolver::Vi, m, y, x, 1, &cfg_pi)
                .expect("SQUAREM(pi) Full CAVI");
            let ms_pi = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = Instant::now();
            let sq_pilam = bayesr_vi_dense_dispatch(BayesRSolver::Vi, m, y, x, 1, &cfg_pilam)
                .expect("SQUAREM(pi+sl2) Full CAVI");
            let ms_pilam = t2.elapsed().as_secs_f64() * 1e3;

            let g_base = predict_gebv(m, n, p, &base.beta);
            for (tag, res, ms) in [
                ("SQUAREM(pi)    ", &sq_pi, ms_pi),
                ("SQUAREM(pi+sl2)", &sq_pilam, ms_pilam),
            ] {
                let g_res = predict_gebv(m, n, p, &res.beta);
                let beta_r = pearson_corr(&base.beta, &res.beta);
                let gebv_r = pearson_corr(&g_base, &g_res);
                let elbo_diff = res.elbo - base.elbo;
                println!(
                    "[P1.1b {label}] {tag}: sweeps={} (base={}, {:.2}x sweeps) | ms={ms:.1} (base={ms_base:.1}, {:.2}x wall) | acc={} rej={} | elbo_diff={elbo_diff:+.3e} max_drop={:.2e} beta_r={beta_r:.6} gebv_r={gebv_r:.6}",
                    res.full_sweeps,
                    base.full_sweeps,
                    (base.full_sweeps as f64) / (res.full_sweeps.max(1) as f64),
                    ms_base / ms.max(1e-6),
                    res.squarem_accepted_steps,
                    res.squarem_rejected_steps,
                    res.max_elbo_drop,
                );
                assert!(res.converged, "{label} {tag} did not converge");
                assert_eq!(res.stop_reason, BayesRViStopReason::Converged);
                assert_eq!(res.full_sweeps, res.actual_iterations);
                assert_eq!(res.genotype_rows_read, res.full_sweeps * p);
                assert_eq!(res.elbo_sweep_indices.len(), res.elbo_trace.len());
                assert_eq!(
                    res.squarem_trial_sweeps,
                    res.squarem_accepted_steps + res.squarem_rejected_steps
                );
                assert_eq!(
                    res.actual_iterations,
                    res.elbo_trace.len() + res.squarem_rejected_steps
                );
                assert!(res.elbo_sweep_indices.windows(2).all(|w| w[0] < w[1]));
                assert_eq!(
                    res.elbo_sweep_indices.last().copied(),
                    Some(res.actual_iterations)
                );
                assert!(res.squarem_backup_bytes > 0);
                assert_eq!(base.squarem_backup_bytes, 0);
                assert_eq!(base.elbo_sweep_indices.len(), base.actual_iterations);
                assert!(
                    res.max_elbo_drop <= 1e-12,
                    "{label} {tag} ELBO dropped: {}",
                    res.max_elbo_drop
                );
                assert!(
                    elbo_diff >= -1e-4,
                    "{label} {tag} final ELBO worse than baseline by {elbo_diff:.3e}"
                );
                assert!(beta_r > 0.9999, "{label} {tag} beta_r={beta_r}");
                assert!(gebv_r > 0.9999, "{label} {tag} gebv_r={gebv_r}");
            }
            (base, sq_pi, sq_pilam)
        }

        // Regime A: p >> n sparse (n = 150, p = 3000, 10 causal SNPs)
        {
            let n = 150usize;
            let p = 3000usize;
            let mut rng = StdRng::seed_from_u64(1301);
            let mut m = vec![0.0_f32; p * n];
            for v in &mut m {
                *v = rng.sample::<f64, _>(StandardNormal) as f32;
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            for (k, &idx) in [10, 150, 420, 777, 1024, 1500, 1888, 2222, 2600, 2950]
                .iter()
                .enumerate()
            {
                beta_true[idx] = if k % 2 == 0 { 0.45 } else { -0.40 };
            }
            let g = predict_gebv(&m, n, p, &beta_true);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| 0.5 + gi + 0.7 * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];
            let (base, sq_pi, sq_pilam) = run_ablation_case("p>>n sparse", &m, &y, &x, n, p, 500);
            assert!(sq_pi.squarem_accepted_steps > 0);
            assert!(sq_pilam.squarem_accepted_steps > 0);
            assert!(
                sq_pi.full_sweeps < base.full_sweeps,
                "SQUAREM(pi) sweeps {} should beat baseline {}",
                sq_pi.full_sweeps,
                base.full_sweeps
            );
        }

        // Regime B: Strong LD blocks (n = 200, p = 600, 5 blocks of 10 SNPs at r = 0.96)
        {
            let n = 200usize;
            let p = 600usize;
            let mut rng = StdRng::seed_from_u64(1302);
            let mut m = vec![0.0_f32; p * n];
            let rho = 0.96_f64;
            let noise_sd = (1.0 - rho * rho).sqrt();
            for blk in 0..5 {
                let z: Vec<f64> = (0..n).map(|_| rng.sample(StandardNormal)).collect();
                for offset in 0..10 {
                    let j = blk * 10 + offset;
                    for i in 0..n {
                        m[j * n + i] =
                            (rho * z[i] + noise_sd * rng.sample::<f64, _>(StandardNormal)) as f32;
                    }
                }
            }
            for j in 50..p {
                for i in 0..n {
                    m[j * n + i] = rng.sample::<f64, _>(StandardNormal) as f32;
                }
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            beta_true[3] = 0.70;
            beta_true[15] = -0.60;
            beta_true[27] = 0.55;
            beta_true[34] = -0.50;
            beta_true[48] = 0.45;
            let g = predict_gebv(&m, n, p, &beta_true);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| gi + 0.7 * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];
            let (base, sq_pi, _sq_pilam) = run_ablation_case("Strong-LD  ", &m, &y, &x, n, p, 500);
            assert!(sq_pi.squarem_accepted_steps > 0);
            assert!(sq_pi.full_sweeps < base.full_sweeps);
        }

        // Regime C: Highly polygenic (n = 200, p = 600, 200 small-effect causal SNPs)
        {
            let n = 200usize;
            let p = 600usize;
            let mut rng = StdRng::seed_from_u64(1303);
            let mut m = vec![0.0_f32; p * n];
            for v in &mut m {
                *v = rng.sample::<f64, _>(StandardNormal) as f32;
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            for j in 0..200 {
                beta_true[j] = 0.08 * rng.sample::<f64, _>(StandardNormal);
            }
            let g = predict_gebv(&m, n, p, &beta_true);
            let vg = g.iter().map(|v| v * v).sum::<f64>() / (n as f64);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| gi + (vg * 0.5).sqrt() * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];
            let (base, sq_pi, _sq_pilam) = run_ablation_case("Polygenic  ", &m, &y, &x, n, p, 2000);
            assert!(sq_pi.squarem_accepted_steps > 0);
            assert!(sq_pi.full_sweeps < base.full_sweeps);
        }
    }

    // -------------------------------------------------------------------------
    // Test 16 (P1.1b-2a/2c): SQUAREM error propagation, ActiveVi guard, parse,
    // and real Packed 2-bit / Streamed BED end-to-end verification
    // -------------------------------------------------------------------------
    #[test]
    fn test_16_squarem_error_propagation_packed_bed_and_active_guard() {
        // 16a: HyperparamAccel::parse valid & invalid strings.
        assert_eq!(
            HyperparamAccel::parse("none").unwrap(),
            HyperparamAccel::None
        );
        assert_eq!(
            HyperparamAccel::parse("off").unwrap(),
            HyperparamAccel::None
        );
        assert_eq!(
            HyperparamAccel::parse("squarem_pi").unwrap(),
            HyperparamAccel::SquaremPi
        );
        assert_eq!(
            HyperparamAccel::parse("squarem-pi-lambda").unwrap(),
            HyperparamAccel::SquaremPiLambda
        );
        assert!(HyperparamAccel::parse("invalid_mode").is_err());

        // 16b: Fault-injection backend fails on 4th full scan (the SQUAREM trial sweep
        // after 1 sufficient-stat scan + 2 ordinary sweeps). Error must propagate.
        struct FaultInjectingBackend<'a> {
            m: &'a [f32],
            n: usize,
            p: usize,
            reads: usize,
            fail_on_read: usize,
        }
        impl<'a> BayesMarkerBackend for FaultInjectingBackend<'a> {
            fn n_samples(&self) -> usize {
                self.n
            }
            fn n_markers(&self) -> usize {
                self.p
            }
            fn block_rows(&self) -> usize {
                self.p
            }
            fn fill_block(
                &mut self,
                row_start: usize,
                row_end: usize,
                out_block: &mut [f32],
                n: usize,
            ) -> Result<(), String> {
                if row_start == 0 {
                    self.reads += 1;
                    if self.reads == self.fail_on_read {
                        return Err("injected read failure".to_string());
                    }
                }
                let rows = row_end - row_start;
                out_block[..rows * n]
                    .copy_from_slice(&self.m[row_start * n..(row_start + rows) * n]);
                Ok(())
            }
        }

        let n = 150usize;
        let p = 200usize;
        let mut rng = StdRng::seed_from_u64(1601);
        let mut m = vec![0.0_f32; p * n];
        for v in &mut m {
            *v = rng.sample::<f64, _>(StandardNormal) as f32;
        }
        standardize_rows_in_place(&mut m, n, p);
        let mut beta_true = vec![0.0_f64; p];
        beta_true[3] = 0.70;
        beta_true[42] = -0.60;
        beta_true[111] = 0.50;
        let g = predict_gebv(&m, n, p, &beta_true);
        let y: Vec<f64> = g
            .iter()
            .map(|&gi| 0.5 + gi + 0.6 * rng.sample::<f64, _>(StandardNormal))
            .collect();
        let x = vec![1.0_f64; n];

        let cfg_fault = BayesRViConfig {
            max_iter: 3,
            hyperparam_accel: HyperparamAccel::SquaremPi,
            ..BayesRViConfig::default()
        };
        let mut fault_backend = FaultInjectingBackend {
            m: &m,
            n,
            p,
            reads: 0,
            fail_on_read: 4, // 1=stats, 2=iter1, 3=iter2, 4=SQUAREM trial sweep
        };
        let fault_err = bayesr_vi_core_impl(&mut fault_backend, None, &y, &x, 1, &cfg_fault)
            .expect_err("SQUAREM trial sweep must propagate backend read error");
        assert!(
            fault_err.contains("injected read failure"),
            "unexpected fault error: {fault_err}"
        );

        // 16c: ActiveVi + SQUAREM(pi) propagates backend read errors on trial sweeps
        // and ActiveTrialBackup reuses all 7 Vec buffers with zero reallocations.
        let cfg_active_fault = BayesRViConfig {
            max_iter: 5,
            active_warmup_full_sweeps: 5,
            hyperparam_accel: HyperparamAccel::SquaremPi,
            ..BayesRViConfig::default()
        };
        let mut active_fault_backend = FaultInjectingBackend {
            m: &m,
            n,
            p,
            reads: 0,
            fail_on_read: 4, // 1=stats, 2=iter1, 3=iter2, 4=full SQUAREM trial sweep
        };
        let active_err = bayesr_vi_active_core_impl(
            &mut active_fault_backend,
            None,
            &y,
            &x,
            1,
            &cfg_active_fault,
        )
        .expect_err("ActiveVi SQUAREM trial sweep must propagate backend read error");
        assert!(
            active_err.contains("injected read failure"),
            "unexpected ActiveVi fault error: {active_err}"
        );

        // 16d: End-to-end real Packed 2-bit & Streamed BED verification for SQUAREM(pi).
        let n_bed = 120usize;
        let p_bed = 400usize;
        let bps = n_bed.div_ceil(4);
        let mut packed = vec![0u8; p_bed * bps];
        let mut m_bed_dense = vec![0.0_f32; p_bed * n_bed];
        let row_flip = vec![false; p_bed];
        let mut row_mean = vec![0.0_f32; p_bed];
        let mut row_inv_sd = vec![0.0_f32; p_bed];
        for j in 0..p_bed {
            let mut raw = vec![0.0_f64; n_bed];
            for i in 0..n_bed {
                let a1 = (rng.random::<f64>() < 0.3) as u8;
                let a2 = (rng.random::<f64>() < 0.3) as u8;
                let code = match a1 + a2 {
                    0 => 0,
                    1 => 2,
                    _ => 3,
                };
                packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                raw[i] = (a1 + a2) as f64;
            }
            let mean = raw.iter().sum::<f64>() / (n_bed as f64);
            let var = raw.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_bed as f64);
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
            let lut = crate::bayes::bayes_2bit_value_lut(false, row_mean[j], row_inv_sd[j]);
            for i in 0..n_bed {
                let code = ((packed[j * bps + (i >> 2)] >> ((i & 3) << 1)) & 3) as usize;
                m_bed_dense[j * n_bed + i] = lut[code];
            }
        }
        let y_bed: Vec<f64> = (0..n_bed)
            .map(|i| {
                0.8 * (m_bed_dense[5 * n_bed + i] as f64)
                    - 0.7 * (m_bed_dense[110 * n_bed + i] as f64)
                    + 0.6 * (m_bed_dense[290 * n_bed + i] as f64)
                    + 0.6 * rng.sample::<f64, _>(StandardNormal)
            })
            .collect();
        let x_bed = vec![1.0_f64; n_bed];
        let sample_idx: Vec<usize> = (0..n_bed).collect();
        let row_indices: Vec<i64> = (0..p_bed as i64).collect();

        let base_path =
            std::env::temp_dir().join(format!("janusx_bayesr_vi_test16_{}", std::process::id()));
        let bed_path = base_path.with_extension("bed");
        let bim_path = base_path.with_extension("bim");
        let fam_path = base_path.with_extension("fam");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(&bed_path, &bed_bytes).expect("write temp .bed");
        let mut bim_text = String::new();
        for j in 0..p_bed {
            bim_text.push_str(&format!("1 rs{j} 0 {} A G\n", (j + 1) * 100));
        }
        std::fs::write(&bim_path, bim_text).expect("write temp .bim");
        let mut fam_text = String::new();
        for i in 0..n_bed {
            fam_text.push_str(&format!("F{i} I{i} 0 0 1 -9\n"));
        }
        std::fs::write(&fam_path, fam_text).expect("write temp .fam");

        let cfg_none = BayesRViConfig {
            max_iter: 500,
            hyperparam_accel: HyperparamAccel::None,
            ..BayesRViConfig::default()
        };
        let cfg_sq = BayesRViConfig {
            max_iter: 500,
            hyperparam_accel: HyperparamAccel::SquaremPi,
            ..BayesRViConfig::default()
        };
        let prefix_str = base_path.to_str().expect("utf-8 temp path");

        let dense_sq =
            bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m_bed_dense, &y_bed, &x_bed, 1, &cfg_sq)
                .expect("dense SQUAREM(pi)");

        let bed_none = bayesr_vi_stream_bed_core_impl(
            prefix_str,
            &y_bed,
            n_bed,
            &row_indices,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            &x_bed,
            1,
            &cfg_none,
            Some(32),
            None,
            None,
        );
        let bed_sq = bayesr_vi_stream_bed_core_impl(
            prefix_str,
            &y_bed,
            n_bed,
            &row_indices,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            &x_bed,
            1,
            &cfg_sq,
            Some(32),
            None,
            None,
        );
        let _ = std::fs::remove_file(&bed_path);
        let _ = std::fs::remove_file(&bim_path);
        let _ = std::fs::remove_file(&fam_path);

        let bed_none = bed_none.expect("streamed BED baseline");
        let bed_sq = bed_sq.expect("streamed BED SQUAREM(pi)");
        println!(
            "[P1.1b-2c Streamed BED n={n_bed} p={p_bed}] base_sweeps={} (rows={}) | sq_sweeps={} (rows={}, {:.2}x) | acc={} rej={} trial={} backup_bytes={}",
            bed_none.full_sweeps,
            bed_none.genotype_rows_read,
            bed_sq.full_sweeps,
            bed_sq.genotype_rows_read,
            (bed_none.full_sweeps as f64) / (bed_sq.full_sweeps.max(1) as f64),
            bed_sq.squarem_accepted_steps,
            bed_sq.squarem_rejected_steps,
            bed_sq.squarem_trial_sweeps,
            bed_sq.squarem_backup_bytes,
        );
        assert!(bed_none.converged && bed_sq.converged);
        assert!(bed_sq.full_sweeps < bed_none.full_sweeps);
        assert!(bed_sq.genotype_rows_read < bed_none.genotype_rows_read);
        assert!(bed_sq.max_elbo_drop <= 1e-12);
        assert_eq!(bed_sq.elbo_sweep_indices.len(), bed_sq.elbo_trace.len());
        assert_eq!(
            bed_sq.actual_iterations,
            bed_sq.elbo_trace.len() + bed_sq.squarem_rejected_steps
        );
        let max_beta_diff = dense_sq
            .beta
            .iter()
            .zip(bed_sq.beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_beta_diff < 1e-10,
            "streamed BED vs dense SQUAREM beta diff: {max_beta_diff}"
        );
        assert!((dense_sq.elbo - bed_sq.elbo).abs() < 1e-9);

        // 16e: Verify BayesRViState::copy_from_state reuses all 7 Vec buffers
        // in place (identical as_ptr() and capacity()) across repeated backups.
        let mut src_state = BayesRViState::new(
            32,
            vec![0.5, -0.25],
            vec![0.1; 16],
            BAYESR_VI_DEFAULT_PI,
            BAYESR_VI_DEFAULT_GAMMA,
            0.4,
            0.6,
        );
        let mut backup_state = src_state.clone();
        let init_ptrs = (
            backup_state.phi.as_ptr(),
            backup_state.cond_mean.as_ptr(),
            backup_state.cond_var.as_ptr(),
            backup_state.beta_mean.as_ptr(),
            backup_state.beta_second_moment.as_ptr(),
            backup_state.alpha.as_ptr(),
            backup_state.residual.as_ptr(),
        );
        let init_caps = (
            backup_state.phi.capacity(),
            backup_state.cond_mean.capacity(),
            backup_state.cond_var.capacity(),
            backup_state.beta_mean.capacity(),
            backup_state.beta_second_moment.capacity(),
            backup_state.alpha.capacity(),
            backup_state.residual.capacity(),
        );
        for step in 1..=4usize {
            src_state.beta_mean[0] = step as f64;
            src_state.residual[0] = -(step as f64);
            src_state.sigma_lambda2 = 0.4 + 0.1 * (step as f64);
            backup_state.copy_from_state(&src_state);
            assert_eq!(
                (
                    backup_state.phi.as_ptr(),
                    backup_state.cond_mean.as_ptr(),
                    backup_state.cond_var.as_ptr(),
                    backup_state.beta_mean.as_ptr(),
                    backup_state.beta_second_moment.as_ptr(),
                    backup_state.alpha.as_ptr(),
                    backup_state.residual.as_ptr(),
                ),
                init_ptrs,
                "copy_from_state reallocated backup buffer on step {step}"
            );
            assert_eq!(
                (
                    backup_state.phi.capacity(),
                    backup_state.cond_mean.capacity(),
                    backup_state.cond_var.capacity(),
                    backup_state.beta_mean.capacity(),
                    backup_state.beta_second_moment.capacity(),
                    backup_state.alpha.capacity(),
                    backup_state.residual.capacity(),
                ),
                init_caps,
                "copy_from_state changed backup capacity on step {step}"
            );
            assert_eq!(backup_state.beta_mean[0], step as f64);
            assert_eq!(backup_state.residual[0], -(step as f64));
            assert_eq!(backup_state.sigma_lambda2, 0.4 + 0.1 * (step as f64));
        }
    }

    #[test]
    fn test_17_active_vi_squarem_vs_full_cavi_squarem_baseline() {
        let assert_invariants = |label: &str, r: &BayesRViResult| {
            assert!(r.converged, "{label} did not converge: {:?}", r.stop_reason);
            assert_eq!(
                r.hyperparam_accel,
                HyperparamAccel::SquaremPi,
                "{label} hyperparam_accel mismatch"
            );
            assert_eq!(
                r.full_sweeps + r.active_sweeps,
                r.actual_iterations,
                "{label} sweep sum mismatch"
            );
            assert_eq!(
                r.squarem_trial_sweeps,
                r.squarem_accepted_steps + r.squarem_rejected_steps,
                "{label} trial sweep accounting mismatch"
            );
            assert_eq!(
                r.elbo_trace.len(),
                r.elbo_sweep_indices.len(),
                "{label} elbo_trace/indices length mismatch"
            );
            assert_eq!(
                r.actual_iterations,
                r.elbo_trace.len() + r.squarem_rejected_steps,
                "{label} actual_iterations != elbo_trace + rejected"
            );
            assert!(
                r.max_elbo_drop <= 1e-9,
                "{label} ELBO dropped: {:.3e}",
                r.max_elbo_drop
            );
        };

        let cfg_sq = BayesRViConfig {
            max_iter: 1500,
            hyperparam_accel: HyperparamAccel::SquaremPi,
            ..BayesRViConfig::default()
        };
        let cfg_none = BayesRViConfig {
            max_iter: 1500,
            hyperparam_accel: HyperparamAccel::None,
            ..BayesRViConfig::default()
        };

        // 17a: p >> n sparse (n=150, p=3000)
        {
            let n = 150usize;
            let p = 3000usize;
            let mut rng = StdRng::seed_from_u64(1501);
            let mut m = vec![0.0_f32; p * n];
            for v in &mut m {
                *v = rng.sample::<f64, _>(StandardNormal) as f32;
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            beta_true[10] = 0.85;
            beta_true[400] = -0.75;
            beta_true[1200] = 0.65;
            beta_true[2100] = -0.55;
            beta_true[2800] = 0.45;
            let g = predict_gebv(&m, n, p, &beta_true);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| 1.2 + gi + 0.6 * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];

            let t0 = std::time::Instant::now();
            let full_sq = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_sq)
                .expect("sparse full+sq");
            let full_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            let act_none =
                bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_none)
                    .expect("sparse act+none");
            let act_none_ms = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = std::time::Instant::now();
            let act_sq = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_sq)
                .expect("sparse act+sq");
            let act_sq_ms = t2.elapsed().as_secs_f64() * 1e3;

            assert_invariants("17a sparse full+sq", &full_sq);
            assert_invariants("17a sparse act+sq", &act_sq);
            let beta_r = pearson_corr(&full_sq.beta, &act_sq.beta);
            let gebv_r = pearson_corr(
                &predict_gebv(&m, n, p, &full_sq.beta),
                &predict_gebv(&m, n, p, &act_sq.beta),
            );
            let row_speedup =
                (full_sq.genotype_rows_read as f64) / (act_sq.genotype_rows_read as f64);
            let wall_speedup = full_ms / act_sq_ms;
            println!(
                "[P1.1b-3 17a Sparse n={n} p={p}] Full+SQ: full={} rows={} ({:.1}ms, acc={}, rej={}) | Act+None: full={} act={} rows={} ({:.1}ms) | Act+SQ: full={} act={} rows={} ({:.1}ms, acc={}, rej={}, backup={}B) | vs Full+SQ: row={:.2}x wall={:.2}x | beta_r={:.6} gebv_r={:.6} elbo_diff={:+.3e}",
                full_sq.full_sweeps,
                full_sq.genotype_rows_read,
                full_ms,
                full_sq.squarem_accepted_steps,
                full_sq.squarem_rejected_steps,
                act_none.full_sweeps,
                act_none.active_sweeps,
                act_none.genotype_rows_read,
                act_none_ms,
                act_sq.full_sweeps,
                act_sq.active_sweeps,
                act_sq.genotype_rows_read,
                act_sq_ms,
                act_sq.squarem_accepted_steps,
                act_sq.squarem_rejected_steps,
                act_sq.squarem_backup_bytes,
                row_speedup,
                wall_speedup,
                beta_r,
                gebv_r,
                act_sq.elbo - full_sq.elbo,
            );
            assert!(beta_r > 0.9999 && gebv_r > 0.9999);
            assert!(
                act_sq.genotype_rows_read < act_none.genotype_rows_read,
                "ActiveVi+SQ should scan fewer rows than ActiveVi(None) on sparse p>>n"
            );
            assert!(
                act_sq.genotype_rows_read <= full_sq.genotype_rows_read,
                "P1.1b-4: ActiveVi+SQ ({}) should not regress vs Full+SQ ({}) on sparse p>>n",
                act_sq.genotype_rows_read,
                full_sq.genotype_rows_read
            );
        }

        // 17b: Strong LD (n=200, p=600)
        {
            let n = 200usize;
            let p = 600usize;
            let mut rng = StdRng::seed_from_u64(1502);
            let mut m = vec![0.0_f32; p * n];
            let block_size = 30usize;
            let n_blocks = p / block_size;
            for b in 0..n_blocks {
                let mut z = vec![0.0_f64; n];
                for zi in &mut z {
                    *zi = rng.sample::<f64, _>(StandardNormal);
                }
                for off in 0..block_size {
                    let j = b * block_size + off;
                    let rho = 0.92_f64;
                    let noise_sd = (1.0 - rho * rho).sqrt();
                    for i in 0..n {
                        m[j * n + i] =
                            (rho * z[i] + noise_sd * rng.sample::<f64, _>(StandardNormal)) as f32;
                    }
                }
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            beta_true[15] = 0.75;
            beta_true[195] = -0.65;
            beta_true[375] = 0.55;
            beta_true[555] = -0.50;
            let g = predict_gebv(&m, n, p, &beta_true);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| -0.5 + gi + 0.6 * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];

            let t0 = std::time::Instant::now();
            let full_sq = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_sq)
                .expect("ld full+sq");
            let full_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            let act_none =
                bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_none)
                    .expect("ld act+none");
            let act_none_ms = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = std::time::Instant::now();
            let act_sq = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_sq)
                .expect("ld act+sq");
            let act_sq_ms = t2.elapsed().as_secs_f64() * 1e3;

            assert_invariants("17b LD full+sq", &full_sq);
            assert_invariants("17b LD act+sq", &act_sq);
            let beta_r = pearson_corr(&full_sq.beta, &act_sq.beta);
            let gebv_r = pearson_corr(
                &predict_gebv(&m, n, p, &full_sq.beta),
                &predict_gebv(&m, n, p, &act_sq.beta),
            );
            let row_speedup =
                (full_sq.genotype_rows_read as f64) / (act_sq.genotype_rows_read as f64);
            let wall_speedup = full_ms / act_sq_ms;
            println!(
                "[P1.1b-3 17b Strong-LD n={n} p={p}] Full+SQ: full={} rows={} ({:.1}ms, acc={}, rej={}) | Act+None: full={} act={} rows={} ({:.1}ms) | Act+SQ: full={} act={} rows={} ({:.1}ms, acc={}, rej={}, backup={}B) | vs Full+SQ: row={:.2}x wall={:.2}x | beta_r={:.6} gebv_r={:.6} elbo_diff={:+.3e}",
                full_sq.full_sweeps,
                full_sq.genotype_rows_read,
                full_ms,
                full_sq.squarem_accepted_steps,
                full_sq.squarem_rejected_steps,
                act_none.full_sweeps,
                act_none.active_sweeps,
                act_none.genotype_rows_read,
                act_none_ms,
                act_sq.full_sweeps,
                act_sq.active_sweeps,
                act_sq.genotype_rows_read,
                act_sq_ms,
                act_sq.squarem_accepted_steps,
                act_sq.squarem_rejected_steps,
                act_sq.squarem_backup_bytes,
                row_speedup,
                wall_speedup,
                beta_r,
                gebv_r,
                act_sq.elbo - full_sq.elbo,
            );
            assert!(beta_r > 0.9999 && gebv_r > 0.9999);
            assert!(
                act_sq.genotype_rows_read < full_sq.genotype_rows_read,
                "P1.1b-4: ActiveVi+SQ ({}) should scan fewer rows than Full+SQ ({}) on strong LD",
                act_sq.genotype_rows_read,
                full_sq.genotype_rows_read
            );
        }

        // 17c: Polygenic (n=200, p=600, 300 causal)
        {
            let n = 200usize;
            let p = 600usize;
            let mut rng = StdRng::seed_from_u64(1503);
            let mut m = vec![0.0_f32; p * n];
            for v in &mut m {
                *v = rng.sample::<f64, _>(StandardNormal) as f32;
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            for j in 0..300 {
                beta_true[j * 2] = 0.08 * rng.sample::<f64, _>(StandardNormal);
            }
            let g = predict_gebv(&m, n, p, &beta_true);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| 0.3 + gi + 0.8 * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];

            let t0 = std::time::Instant::now();
            let full_sq = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_sq)
                .expect("poly full+sq");
            let full_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            let act_none =
                bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_none)
                    .expect("poly act+none");
            let act_none_ms = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = std::time::Instant::now();
            let act_sq = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_sq)
                .expect("poly act+sq");
            let act_sq_ms = t2.elapsed().as_secs_f64() * 1e3;

            assert_invariants("17c Poly full+sq", &full_sq);
            assert_invariants("17c Poly act+sq", &act_sq);
            let beta_r = pearson_corr(&full_sq.beta, &act_sq.beta);
            let gebv_r = pearson_corr(
                &predict_gebv(&m, n, p, &full_sq.beta),
                &predict_gebv(&m, n, p, &act_sq.beta),
            );
            let row_speedup =
                (full_sq.genotype_rows_read as f64) / (act_sq.genotype_rows_read as f64);
            let wall_speedup = full_ms / act_sq_ms;
            println!(
                "[P1.1b-3 17c Polygenic n={n} p={p}] Full+SQ: full={} rows={} ({:.1}ms, acc={}, rej={}) | Act+None: full={} act={} rows={} ({:.1}ms) | Act+SQ: full={} act={} rows={} ({:.1}ms, acc={}, rej={}, backup={}B) | vs Full+SQ: row={:.2}x wall={:.2}x | beta_r={:.6} gebv_r={:.6} elbo_diff={:+.3e}",
                full_sq.full_sweeps,
                full_sq.genotype_rows_read,
                full_ms,
                full_sq.squarem_accepted_steps,
                full_sq.squarem_rejected_steps,
                act_none.full_sweeps,
                act_none.active_sweeps,
                act_none.genotype_rows_read,
                act_none_ms,
                act_sq.full_sweeps,
                act_sq.active_sweeps,
                act_sq.genotype_rows_read,
                act_sq_ms,
                act_sq.squarem_accepted_steps,
                act_sq.squarem_rejected_steps,
                act_sq.squarem_backup_bytes,
                row_speedup,
                wall_speedup,
                beta_r,
                gebv_r,
                act_sq.elbo - full_sq.elbo,
            );
            assert!(beta_r > 0.9999 && gebv_r > 0.9999);
            assert!(
                act_sq.genotype_rows_read < act_none.genotype_rows_read,
                "ActiveVi+SQ should beat ActiveVi(None) on polygenic"
            );
            assert!(
                act_sq.genotype_rows_read <= full_sq.genotype_rows_read,
                "P1.1b-4: ActiveVi+SQ ({}) should fall back cleanly and not regress vs Full+SQ ({}) on polygenic",
                act_sq.genotype_rows_read,
                full_sq.genotype_rows_read
            );
        }

        // 17d: Streamed BED (n=120, p=400, block_rows=32): Full+SQ vs ActiveVi+SQ + Dense vs BED parity
        {
            let n_bed = 120usize;
            let p_bed = 400usize;
            let mut rng = StdRng::seed_from_u64(1704);
            let bps = n_bed.div_ceil(4);
            let mut packed = vec![0u8; p_bed * bps];
            let mut m_bed_dense = vec![0.0_f32; p_bed * n_bed];
            let row_flip = vec![false; p_bed];
            let mut row_mean = vec![0.0_f32; p_bed];
            let mut row_inv_sd = vec![0.0_f32; p_bed];
            for j in 0..p_bed {
                let mut raw = vec![0.0_f64; n_bed];
                for i in 0..n_bed {
                    let a1 = (rng.random::<f64>() < 0.3) as u8;
                    let a2 = (rng.random::<f64>() < 0.3) as u8;
                    let code = match a1 + a2 {
                        0 => 0,
                        1 => 2,
                        _ => 3,
                    };
                    packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                    raw[i] = (a1 + a2) as f64;
                }
                let mean = raw.iter().sum::<f64>() / (n_bed as f64);
                let var = raw.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_bed as f64);
                row_mean[j] = mean as f32;
                row_inv_sd[j] = if var > 1e-12 {
                    (1.0 / var.sqrt()) as f32
                } else {
                    0.0
                };
                let lut = crate::bayes::bayes_2bit_value_lut(false, row_mean[j], row_inv_sd[j]);
                for i in 0..n_bed {
                    let code = ((packed[j * bps + (i >> 2)] >> ((i & 3) << 1)) & 3) as usize;
                    m_bed_dense[j * n_bed + i] = lut[code];
                }
            }
            let y_bed: Vec<f64> = (0..n_bed)
                .map(|i| {
                    0.8 * (m_bed_dense[5 * n_bed + i] as f64)
                        - 0.7 * (m_bed_dense[110 * n_bed + i] as f64)
                        + 0.6 * (m_bed_dense[290 * n_bed + i] as f64)
                        + 0.6 * rng.sample::<f64, _>(StandardNormal)
                })
                .collect();
            let x_bed = vec![1.0_f64; n_bed];
            let sample_idx: Vec<usize> = (0..n_bed).collect();
            let row_indices: Vec<i64> = (0..p_bed as i64).collect();

            let base_path = std::env::temp_dir()
                .join(format!("janusx_bayesr_vi_test17_{}", std::process::id()));
            let bed_path = base_path.with_extension("bed");
            let bim_path = base_path.with_extension("bim");
            let fam_path = base_path.with_extension("fam");
            let mut bed_bytes = Vec::with_capacity(3 + packed.len());
            bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
            bed_bytes.extend_from_slice(&packed);
            std::fs::write(&bed_path, &bed_bytes).expect("write temp .bed");
            let mut bim_text = String::new();
            for j in 0..p_bed {
                bim_text.push_str(&format!("1 rs{j} 0 {} A G\n", (j + 1) * 100));
            }
            std::fs::write(&bim_path, bim_text).expect("write temp .bim");
            let mut fam_text = String::new();
            for i in 0..n_bed {
                fam_text.push_str(&format!("F{i} I{i} 0 0 1 -9\n"));
            }
            std::fs::write(&fam_path, fam_text).expect("write temp .fam");
            let prefix_str = base_path.to_str().expect("utf-8 temp path");

            let cfg_bed_sq = BayesRViConfig {
                max_iter: 500,
                hyperparam_accel: HyperparamAccel::SquaremPi,
                ..BayesRViConfig::default()
            };
            let dense_act_sq = bayesr_vi_dense_dispatch(
                BayesRSolver::ActiveVi,
                &m_bed_dense,
                &y_bed,
                &x_bed,
                1,
                &cfg_bed_sq,
            )
            .expect("dense ActiveVi+SQ");

            let bed_full_sq = bayesr_vi_stream_bed_core_impl(
                prefix_str,
                &y_bed,
                n_bed,
                &row_indices,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &sample_idx,
                &x_bed,
                1,
                &cfg_bed_sq,
                Some(32),
                None,
                None,
            );
            let bed_act_sq = bayesr_vi_stream_bed_core_impl_with_solver(
                BayesRSolver::ActiveVi,
                prefix_str,
                &y_bed,
                n_bed,
                &row_indices,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &sample_idx,
                &x_bed,
                1,
                &cfg_bed_sq,
                Some(32),
                None,
                None,
            );
            let _ = std::fs::remove_file(&bed_path);
            let _ = std::fs::remove_file(&bim_path);
            let _ = std::fs::remove_file(&fam_path);

            let bed_full_sq = bed_full_sq.expect("streamed BED Full+SQ");
            let bed_act_sq = bed_act_sq.expect("streamed BED ActiveVi+SQ");
            assert_invariants("17d BED full+sq", &bed_full_sq);
            assert_invariants("17d BED act+sq", &bed_act_sq);
            assert_invariants("17d dense act+sq", &dense_act_sq);

            let max_dense_bed_diff = dense_act_sq
                .beta
                .iter()
                .zip(bed_act_sq.beta.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let beta_r = pearson_corr(&bed_full_sq.beta, &bed_act_sq.beta);
            println!(
                "[P1.1b-3 17d Streamed BED n={n_bed} p={p_bed}] Full+SQ: full={} rows={} (backup={}B) | Act+SQ: full={} act={} rows={} (acc={}, rej={}, cache_ref={}, backup={}B) | dense_vs_bed_max_db={:.3e} | vs Full+SQ: row={:.2}x beta_r={:.6}",
                bed_full_sq.full_sweeps,
                bed_full_sq.genotype_rows_read,
                bed_full_sq.squarem_backup_bytes,
                bed_act_sq.full_sweeps,
                bed_act_sq.active_sweeps,
                bed_act_sq.genotype_rows_read,
                bed_act_sq.squarem_accepted_steps,
                bed_act_sq.squarem_rejected_steps,
                bed_act_sq.cache_refreshes,
                bed_act_sq.squarem_backup_bytes,
                max_dense_bed_diff,
                (bed_full_sq.genotype_rows_read as f64) / (bed_act_sq.genotype_rows_read as f64),
                beta_r,
            );
            assert!(
                max_dense_bed_diff < 1e-10,
                "ActiveVi+SQ dense vs streamed BED beta mismatch: {max_dense_bed_diff:.3e}"
            );
            assert!(beta_r > 0.9999);
            assert!(
                bed_act_sq.genotype_rows_read > 0
                    && bed_act_sq.genotype_rows_read < bed_full_sq.genotype_rows_read,
                "P1.1b-4: Streamed BED ActiveVi+SQ ({}) should scan fewer rows than Full+SQ ({})",
                bed_act_sq.genotype_rows_read,
                bed_full_sq.genotype_rows_read
            );
        }

        // 17e: Correlated suppressor-pair high-churn active-set benchmark under ActiveVi + SQUAREM(pi)
        // (True causal SNP re-entry from inactive after warmup is strictly verified in test_14a.)
        {
            let n = 180usize;
            let p = 400usize;
            let mut rng = StdRng::seed_from_u64(1705);
            let mut m = vec![0.0_f32; p * n];
            for v in &mut m {
                *v = rng.sample::<f64, _>(StandardNormal) as f32;
            }
            for i in 0..n {
                let x0 = m[i] as f64;
                m[n + i] = (0.85 * x0
                    + (1.0_f64 - 0.85 * 0.85).sqrt() * rng.sample::<f64, _>(StandardNormal))
                    as f32;
            }
            standardize_rows_in_place(&mut m, n, p);
            let mut beta_true = vec![0.0_f64; p];
            beta_true[0] = 1.1;
            beta_true[1] = -0.95;
            beta_true[50] = 0.6;
            let g = predict_gebv(&m, n, p, &beta_true);
            let y: Vec<f64> = g
                .iter()
                .map(|&gi| gi + 0.5 * rng.sample::<f64, _>(StandardNormal))
                .collect();
            let x = vec![1.0_f64; n];

            let full_sq = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_sq)
                .expect("high-churn full+sq");
            let act_sq = bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_sq)
                .expect("high-churn act+sq");
            assert_invariants("17e high-churn full+sq", &full_sq);
            assert_invariants("17e high-churn act+sq", &act_sq);
            let beta_r = pearson_corr(&full_sq.beta, &act_sq.beta);
            println!(
                "[P1.1b-4 17e High-churn n={n} p={p}] Full+SQ: full={} rows={} | Act+SQ: full={} act={} rows={} reentry={} | beta_r={:.6} elbo_diff={:+.3e}",
                full_sq.full_sweeps,
                full_sq.genotype_rows_read,
                act_sq.full_sweeps,
                act_sq.active_sweeps,
                act_sq.genotype_rows_read,
                act_sq.reentry_count,
                beta_r,
                act_sq.elbo - full_sq.elbo,
            );
            assert!(beta_r > 0.9999);
            assert!(
                act_sq.reentry_count > 0,
                "P1.1b-4: correlated-pair high-churn benchmark should observe active-set re-entries"
            );
            assert!(
                act_sq.genotype_rows_read <= full_sq.genotype_rows_read,
                "P1.1b-4: ActiveVi+SQ ({}) should not regress vs Full+SQ ({}) on high-churn benchmark",
                act_sq.genotype_rows_read,
                full_sq.genotype_rows_read
            );
        }
    }

    fn make_regime_data(
        seed: u64,
        regime: &str,
        n: usize,
        p: usize,
    ) -> (Vec<f32>, Vec<f64>, Vec<f64>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut m = vec![0.0_f32; p * n];
        match regime {
            "strong_ld" => {
                let rho = 0.95_f64;
                let scale = (1.0 - rho * rho).sqrt();
                for j in 0..p {
                    if j % 10 == 0 {
                        for i in 0..n {
                            m[j * n + i] = rng.sample::<f64, _>(StandardNormal) as f32;
                        }
                    } else {
                        for i in 0..n {
                            let prev = m[(j - 1) * n + i] as f64;
                            m[j * n + i] =
                                (rho * prev + scale * rng.sample::<f64, _>(StandardNormal)) as f32;
                        }
                    }
                }
            }
            _ => {
                for v in &mut m {
                    *v = rng.sample::<f64, _>(StandardNormal) as f32;
                }
            }
        }
        standardize_rows_in_place(&mut m, n, p);
        let mut beta_true = vec![0.0_f64; p];
        match regime {
            "sparse" => {
                for &idx in &[3usize, 37, 91, 145, 212] {
                    if idx < p {
                        beta_true[idx] = if idx % 2 == 0 { 0.85 } else { -0.75 };
                    }
                }
            }
            "strong_ld" => {
                for &idx in &[0usize, 40, 100, 160] {
                    if idx < p {
                        beta_true[idx] = if idx % 80 == 0 { 0.9 } else { -0.8 };
                    }
                }
            }
            "polygenic" => {
                for j in 0..(p / 3) {
                    beta_true[j] = 0.12 * rng.sample::<f64, _>(StandardNormal);
                }
            }
            _ => unreachable!(),
        }
        let g = predict_gebv(&m, n, p, &beta_true);
        let g_var = {
            let mean = g.iter().sum::<f64>() / (n as f64);
            g.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n as f64)
        };
        let noise_sd = g_var.max(1.0).sqrt();
        let y: Vec<f64> = g
            .iter()
            .map(|&gi| gi + noise_sd * rng.sample::<f64, _>(StandardNormal))
            .collect();
        let x = vec![1.0_f64; n];
        (m, y, x)
    }

    #[test]
    fn test_18_exact_block_gs_parity_and_benchmarks() {
        let assert_invariants = |label: &str, r: &BayesRViResult| {
            assert!(r.elbo.is_finite(), "{label}: ELBO must be finite");
            assert!(
                r.max_elbo_drop <= 1e-12,
                "{label}: max_elbo_drop={:.3e} > 1e-12",
                r.max_elbo_drop
            );
            assert!(r.converged, "{label}: expected convergence");
            assert!(r.beta.iter().all(|v| v.is_finite()), "{label}: beta finite");
            assert!(
                r.varbeta.iter().all(|v| v.is_finite() && *v >= 0.0),
                "{label}: varbeta >= 0"
            );
            assert!(
                r.pip
                    .iter()
                    .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
                "{label}: pip in [0,1]"
            );
            let pi_sum: f64 = r.pi.iter().sum();
            assert!((pi_sum - 1.0).abs() < 1e-12, "{label}: sum(pi)=1");
        };

        // 18a: Exact numerical parity across Sparse, Strong-LD (rho=0.95), Polygenic,
        // B in {32, 64, 128}, both Full CAVI and Full CAVI + SQUAREM(pi), and ScanOrders.
        for regime in ["sparse", "strong_ld", "polygenic"] {
            let (m, y, x) = make_regime_data(1800, regime, 160, 260);
            for accel in [HyperparamAccel::None, HyperparamAccel::SquaremPi] {
                let cfg_seq = BayesRViConfig {
                    max_iter: if accel == HyperparamAccel::None {
                        2000
                    } else {
                        500
                    },
                    hyperparam_accel: accel,
                    block_gs_size: None,
                    ..BayesRViConfig::default()
                };
                let seq = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_seq)
                    .expect("seq reference");
                assert_invariants(&format!("18a {regime} {accel:?} seq"), &seq);
                assert_eq!(seq.gram_cache_bytes, 0);

                // block_gs_size = Some(1) must fall back cleanly to classic sequential CAVI.
                let cfg_b1 = BayesRViConfig {
                    block_gs_size: Some(1),
                    ..cfg_seq.clone()
                };
                let b1 = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_b1)
                    .expect("b=1 reference");
                assert_eq!(b1.gram_cache_bytes, 0);
                assert_eq!(b1.beta, seq.beta);

                for b_size in [32usize, 64, 128] {
                    let cfg_blk = BayesRViConfig {
                        block_gs_size: Some(b_size),
                        ..cfg_seq.clone()
                    };
                    let blk = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_blk)
                        .expect("ExactBlockGS");
                    assert_invariants(&format!("18a {regime} {accel:?} B={b_size}"), &blk);
                    assert!(blk.gram_cache_bytes > 0);
                    let max_beta_diff = seq
                        .beta
                        .iter()
                        .zip(blk.beta.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    let elbo_diff = (seq.elbo - blk.elbo).abs();
                    assert!(
                        max_beta_diff < 1e-10,
                        "18a {regime} {accel:?} B={b_size}: max_beta_diff={max_beta_diff:.3e}"
                    );
                    assert!(
                        elbo_diff < 1e-9,
                        "18a {regime} {accel:?} B={b_size}: elbo_diff={elbo_diff:.3e}"
                    );
                    assert_eq!(
                        blk.full_sweeps, seq.full_sweeps,
                        "18a {regime} {accel:?} B={b_size}: sweep count mismatch"
                    );
                }
            }
        }

        // ScanOrder::Reverse & ScanOrder::Permuted parity.
        {
            let (m, y, x) = make_regime_data(1810, "strong_ld", 140, 200);
            for scan_order in [ScanOrder::Reverse, ScanOrder::Permuted(42)] {
                let cfg_seq = BayesRViConfig {
                    max_iter: 500,
                    scan_order,
                    hyperparam_accel: HyperparamAccel::SquaremPi,
                    block_gs_size: None,
                    ..BayesRViConfig::default()
                };
                let cfg_blk = BayesRViConfig {
                    block_gs_size: Some(64),
                    ..cfg_seq.clone()
                };
                let seq = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_seq)
                    .expect("scan seq");
                let blk = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_blk)
                    .expect("scan blk");
                assert_invariants("18a scan blk", &blk);
                let max_beta_diff = seq
                    .beta
                    .iter()
                    .zip(blk.beta.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_beta_diff < 1e-10,
                    "18a scan {scan_order:?}: max_beta_diff={max_beta_diff:.3e}"
                );
                assert_eq!(blk.full_sweeps, seq.full_sweeps);
            }
        }

        // 18b: Multi-seed regression (5 seeds x 3 regimes) with ExactBlockGS(B=64) + SQUAREM(pi).
        for seed in [1801u64, 1802, 1803, 1804, 1805] {
            for regime in ["sparse", "strong_ld", "polygenic"] {
                let (m, y, x) = make_regime_data(seed, regime, 150, 240);
                let cfg_seq = BayesRViConfig {
                    max_iter: 1500,
                    hyperparam_accel: HyperparamAccel::SquaremPi,
                    block_gs_size: None,
                    ..BayesRViConfig::default()
                };
                let cfg_blk = BayesRViConfig {
                    block_gs_size: Some(64),
                    ..cfg_seq.clone()
                };
                let seq = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_seq)
                    .expect("multiseed seq");
                let blk = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_blk)
                    .expect("multiseed blk");
                assert_invariants(&format!("18b seed={seed} {regime}"), &blk);
                let max_beta_diff = seq
                    .beta
                    .iter()
                    .zip(blk.beta.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                let elbo_diff = (seq.elbo - blk.elbo).abs();
                assert!(
                    max_beta_diff < 5e-6,
                    "18b seed={seed} {regime}: max_beta_diff={max_beta_diff:.3e}"
                );
                assert!(
                    elbo_diff < 1e-6,
                    "18b seed={seed} {regime}: elbo_diff={elbo_diff:.3e}"
                );
                assert!(
                    blk.full_sweeps.abs_diff(seq.full_sweeps) <= 2,
                    "18b seed={seed} {regime}: sweep diff seq={} blk={}",
                    seq.full_sweeps,
                    blk.full_sweeps
                );
            }
        }

        // 18c: Dense vs Packed 2-bit vs Streamed BED parity for ExactBlockGS + SQUAREM(pi),
        // covering both full_sample_fast = true and full_sample_fast = false (subset sample_indices),
        // plus ActiveVi + ExactBlockGS(B=64).
        {
            let n_total = 200usize;
            let p_bed = 320usize;
            let mut rng = StdRng::seed_from_u64(1806);
            let bps = n_total.div_ceil(4);
            let mut packed = vec![0u8; p_bed * bps];
            let mut m_full_dense = vec![0.0_f32; p_bed * n_total];
            let row_flip = vec![false; p_bed];
            let mut row_mean = vec![0.0_f32; p_bed];
            let mut row_inv_sd = vec![0.0_f32; p_bed];
            for j in 0..p_bed {
                let mut raw = vec![0.0_f64; n_total];
                for i in 0..n_total {
                    let a1 = (rng.random::<f64>() < 0.35) as u8;
                    let a2 = (rng.random::<f64>() < 0.35) as u8;
                    let code = match a1 + a2 {
                        0 => 0,
                        1 => 2,
                        _ => 3,
                    };
                    packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                    raw[i] = (a1 + a2) as f64;
                }
                let mean = raw.iter().sum::<f64>() / (n_total as f64);
                let var = raw.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_total as f64);
                row_mean[j] = mean as f32;
                row_inv_sd[j] = if var > 1e-12 {
                    (1.0 / var.sqrt()) as f32
                } else {
                    0.0
                };
                let lut = crate::bayes::bayes_2bit_value_lut(false, row_mean[j], row_inv_sd[j]);
                for i in 0..n_total {
                    let code = ((packed[j * bps + (i >> 2)] >> ((i & 3) << 1)) & 3) as usize;
                    m_full_dense[j * n_total + i] = lut[code];
                }
            }
            let y_full: Vec<f64> = (0..n_total)
                .map(|i| {
                    0.85 * (m_full_dense[7 * n_total + i] as f64)
                        - 0.7 * (m_full_dense[115 * n_total + i] as f64)
                        + 0.6 * (m_full_dense[260 * n_total + i] as f64)
                        + 0.55 * rng.sample::<f64, _>(StandardNormal)
                })
                .collect();
            let row_indices: Vec<i64> = (0..p_bed as i64).collect();

            let base_path = std::env::temp_dir()
                .join(format!("janusx_bayesr_vi_test18_{}", std::process::id()));
            let bed_path = base_path.with_extension("bed");
            let bim_path = base_path.with_extension("bim");
            let fam_path = base_path.with_extension("fam");
            let mut bed_bytes = Vec::with_capacity(3 + packed.len());
            bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
            bed_bytes.extend_from_slice(&packed);
            std::fs::write(&bed_path, &bed_bytes).expect("write temp .bed");
            let mut bim_text = String::new();
            for j in 0..p_bed {
                bim_text.push_str(&format!("1 rs{j} 0 {} A G\n", (j + 1) * 100));
            }
            std::fs::write(&bim_path, bim_text).expect("write temp .bim");
            let mut fam_text = String::new();
            for i in 0..n_total {
                fam_text.push_str(&format!("F{i} I{i} 0 0 1 -9\n"));
            }
            std::fs::write(&fam_path, fam_text).expect("write temp .fam");
            let prefix_str = base_path.to_str().expect("utf-8 temp path");

            let pool_owned = get_cached_pool(0).expect("pool");
            let pool = pool_owned.as_ref();

            // Case 1: full_sample_fast = true (all 200 samples), Case 2: subset (151 samples, non-multiple of 4).
            let subset_idx: Vec<usize> = (0..n_total)
                .filter(|i| i % 4 != 3)
                .chain(std::iter::once(3))
                .collect();
            let cases: [(&str, Vec<usize>); 2] = [
                ("full_sample_fast", (0..n_total).collect()),
                ("subset_samples", subset_idx),
            ];
            for (case_name, sample_idx) in cases {
                let n_sub = sample_idx.len();
                let mut m_sub_dense = vec![0.0_f32; p_bed * n_sub];
                for j in 0..p_bed {
                    for (dst_i, &src_i) in sample_idx.iter().enumerate() {
                        m_sub_dense[j * n_sub + dst_i] = m_full_dense[j * n_total + src_i];
                    }
                }
                let y_sub: Vec<f64> = sample_idx.iter().map(|&i| y_full[i]).collect();
                let x_sub = vec![1.0_f64; n_sub];

                let cfg_seq = BayesRViConfig {
                    max_iter: 500,
                    hyperparam_accel: HyperparamAccel::SquaremPi,
                    block_gs_size: None,
                    ..BayesRViConfig::default()
                };
                let cfg_blk = BayesRViConfig {
                    block_gs_size: Some(64),
                    ..cfg_seq.clone()
                };

                let dense_seq = bayesr_vi_dense_dispatch(
                    BayesRSolver::Vi,
                    &m_sub_dense,
                    &y_sub,
                    &x_sub,
                    1,
                    &cfg_seq,
                )
                .expect("dense seq");
                let dense_blk = bayesr_vi_dense_dispatch(
                    BayesRSolver::Vi,
                    &m_sub_dense,
                    &y_sub,
                    &x_sub,
                    1,
                    &cfg_blk,
                )
                .expect("dense blk");
                let mut packed_src = BayesPackedSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp: bps,
                };
                let packed_blk = bayesr_vi_packed_core_impl_with_solver(
                    BayesRSolver::Vi,
                    &mut packed_src,
                    n_total,
                    &y_sub,
                    &row_flip,
                    &row_mean,
                    &row_inv_sd,
                    None,
                    &sample_idx,
                    &x_sub,
                    1,
                    &cfg_blk,
                    Some(128),
                    pool,
                )
                .expect("packed blk");
                let bed_blk = bayesr_vi_stream_bed_core_impl_with_solver(
                    BayesRSolver::Vi,
                    prefix_str,
                    &y_sub,
                    n_total,
                    &row_indices,
                    &row_flip,
                    &row_mean,
                    &row_inv_sd,
                    &sample_idx,
                    &x_sub,
                    1,
                    &cfg_blk,
                    Some(128),
                    Some(16),
                    pool,
                )
                .expect("bed blk");
                let act_blk = bayesr_vi_stream_bed_core_impl_with_solver(
                    BayesRSolver::ActiveVi,
                    prefix_str,
                    &y_sub,
                    n_total,
                    &row_indices,
                    &row_flip,
                    &row_mean,
                    &row_inv_sd,
                    &sample_idx,
                    &x_sub,
                    1,
                    &cfg_blk,
                    Some(128),
                    Some(16),
                    pool,
                )
                .expect("active bed blk");

                assert_invariants(&format!("18c {case_name} dense_blk"), &dense_blk);
                assert_invariants(&format!("18c {case_name} packed_blk"), &packed_blk);
                assert_invariants(&format!("18c {case_name} bed_blk"), &bed_blk);
                assert_invariants(&format!("18c {case_name} act_blk"), &act_blk);
                assert!(packed_blk.gram_cache_bytes > 0);
                assert!(bed_blk.gram_cache_bytes > 0);
                assert!(act_blk.gram_cache_bytes > 0);

                for (tag, other) in [
                    ("dense_blk", &dense_blk),
                    ("packed_blk", &packed_blk),
                    ("bed_blk", &bed_blk),
                ] {
                    let max_beta_diff = dense_seq
                        .beta
                        .iter()
                        .zip(other.beta.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        max_beta_diff < 1e-10,
                        "18c {case_name} {tag}: max_beta_diff={max_beta_diff:.3e}"
                    );
                    assert_eq!(other.full_sweeps, dense_seq.full_sweeps);
                }
                let act_r = pearson_corr(&dense_seq.beta, &act_blk.beta);
                assert!(act_r > 0.9999, "18c {case_name} act_blk beta_r={act_r}");
            }

            let _ = std::fs::remove_file(&bed_path);
            let _ = std::fs::remove_file(&bim_path);
            let _ = std::fs::remove_file(&fam_path);
        }

        // 18d: Memory-cap fallback and invalid block_gs_size = Some(0) rejection.
        {
            let (m, y, x) = make_regime_data(1807, "sparse", 80, 128);
            let cfg_zero = BayesRViConfig {
                block_gs_size: Some(0),
                ..BayesRViConfig::default()
            };
            assert!(
                bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_zero).is_err(),
                "block_gs_size = Some(0) must return Err"
            );
            assert!(
                bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_zero).is_err(),
                "ActiveVi block_gs_size = Some(0) must return Err"
            );

            assert!(
                estimate_block_gram_bytes(10_000, 10_000, None) > BLOCK_GRAM_CACHE_MAX_BYTES,
                "10k x 10k upper-tri f64 Gram should exceed 256 MiB cap"
            );
            let mut dense_backend = DenseBayesBackend::new(&m, 80, 128).expect("dense backend");
            let order: Vec<usize> = (0..128).collect();
            let capped = build_block_gram_cache_with_limit(
                &mut dense_backend,
                Some(&m),
                Some(&order),
                None,
                64,
                1024, // intentionally below required ~32 KiB
            )
            .expect("capped build should succeed with None fallback");
            assert!(
                capped.is_none(),
                "exceeding max_bytes must gracefully fall back to None"
            );
        }

        // 18e: Deferred n=150, p=3000 active_refresh_interval = usize::MAX sparse regression test.
        {
            let (m, y, x) = make_regime_data(1808, "sparse", 150, 3000);
            let cfg_full = BayesRViConfig {
                max_iter: 400,
                hyperparam_accel: HyperparamAccel::SquaremPi,
                block_gs_size: Some(64),
                ..BayesRViConfig::default()
            };
            let cfg_act_max = BayesRViConfig {
                active_refresh_interval: usize::MAX,
                ..cfg_full.clone()
            };
            let full_res = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_full)
                .expect("18e full");
            let act_res =
                bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_act_max)
                    .expect("18e act usize::MAX");
            assert_invariants("18e full", &full_res);
            assert_invariants("18e act usize::MAX", &act_res);
            let beta_r = pearson_corr(&full_res.beta, &act_res.beta);
            println!(
                "[P1.2a 18e Sparse n=150 p=3000 usize::MAX] Full+SQ+B64: full={} rows={} | Act+SQ+B64: full={} act={} rows={} | beta_r={:.6}",
                full_res.full_sweeps,
                full_res.genotype_rows_read,
                act_res.full_sweeps,
                act_res.active_sweeps,
                act_res.genotype_rows_read,
                beta_r,
            );
            assert!(beta_r > 0.999, "18e beta_r={beta_r}");
            assert!(act_res.genotype_rows_read < full_res.genotype_rows_read);
        }

        // 18f: Multi-core wall-time benchmark: sequential Full CAVI + SQUAREM(pi)
        // vs ExactBlockGS(B=64/128) + SQUAREM(pi) on 500x5000 and 2000x20000.
        for (n_bm, p_bm) in [(500usize, 5_000usize), (2_000usize, 20_000usize)] {
            let (m, y, x) = make_regime_data(1809, "sparse", n_bm, p_bm);
            let cfg_seq = BayesRViConfig {
                max_iter: 300,
                hyperparam_accel: HyperparamAccel::SquaremPi,
                block_gs_size: None,
                ..BayesRViConfig::default()
            };
            let t0 = std::time::Instant::now();
            let seq = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_seq)
                .expect("bm seq");
            let seq_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert!(seq.elbo.is_finite() && seq.max_elbo_drop <= 1e-12);

            for b_size in [64usize, 128] {
                let cfg_blk = BayesRViConfig {
                    block_gs_size: Some(b_size),
                    ..cfg_seq.clone()
                };
                let t1 = std::time::Instant::now();
                let blk = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_blk)
                    .expect("bm blk");
                let blk_ms = t1.elapsed().as_secs_f64() * 1e3;
                assert!(blk.elbo.is_finite() && blk.max_elbo_drop <= 1e-12);
                assert_eq!(blk.converged, seq.converged);
                let max_beta_diff = seq
                    .beta
                    .iter()
                    .zip(blk.beta.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                println!(
                    "[P1.2a 18f Dense {n_bm}x{p_bm} B={b_size}] Seq: {:.1} ms ({} sw, {:.2} ms/sw) | BlockGS: {:.1} ms ({} sw, {:.2} ms/sw, gram={:.2} MiB) | speedup={:.2}x | max_beta_diff={:.2e}",
                    seq_ms,
                    seq.full_sweeps,
                    seq_ms / (seq.full_sweeps.max(1) as f64),
                    blk_ms,
                    blk.full_sweeps,
                    blk_ms / (blk.full_sweeps.max(1) as f64),
                    (blk.gram_cache_bytes as f64) / (1024.0 * 1024.0),
                    seq_ms / blk_ms.max(1e-9),
                    max_beta_diff,
                );
                assert!(
                    max_beta_diff < 5e-6,
                    "18f {n_bm}x{p_bm} B={b_size}: max_beta_diff={max_beta_diff:.3e}"
                );
                assert!(
                    blk.full_sweeps.abs_diff(seq.full_sweeps) <= 2,
                    "18f {n_bm}x{p_bm} B={b_size}: sweep diff seq={} blk={}",
                    seq.full_sweeps,
                    blk.full_sweeps
                );
            }
        }
    }

    #[test]
    fn test_19_exact_block_gs_budget_bounds_pool_and_packed_parallel() {
        // P1-1a: Streamed backend with n=4, p=600_000, B=96, block_rows=2048 must stay
        // strictly within the 256 MiB capacity cap (~215.25 MiB) with zero Vec doubling.
        struct MockStreamBackend {
            n: usize,
            p: usize,
            block_rows: usize,
            fail_on_read: bool,
        }
        impl BayesMarkerBackend for MockStreamBackend {
            fn n_samples(&self) -> usize {
                self.n
            }
            fn n_markers(&self) -> usize {
                self.p
            }
            fn block_rows(&self) -> usize {
                self.block_rows
            }
            fn fill_block(
                &mut self,
                _row_start: usize,
                _row_end: usize,
                out_block: &mut [f32],
                _n: usize,
            ) -> Result<(), String> {
                if self.fail_on_read {
                    return Err("mock backend I/O failure".to_string());
                }
                out_block.fill(0.0);
                Ok(())
            }
        }

        {
            let mut mock = MockStreamBackend {
                n: 4,
                p: 600_000,
                block_rows: 2048,
                fail_on_read: false,
            };
            let (exp_elems, exp_blocks, exp_bytes) =
                estimate_block_gram_layout(600_000, 96, Some(2048));
            assert!(
                exp_bytes <= BLOCK_GRAM_CACHE_MAX_BYTES,
                "expected layout {exp_bytes} must fit within 256 MiB"
            );
            let cache = build_block_gram_cache_with_limit(
                &mut mock,
                None,
                None,
                None,
                96,
                BLOCK_GRAM_CACHE_MAX_BYTES,
            )
            .expect("mock stream gram build")
            .expect("mock stream gram should fit within 256 MiB");
            assert_eq!(cache.block_size, 96);
            assert_eq!(cache.upper_tri.len(), exp_elems);
            assert_eq!(cache.upper_tri.capacity(), exp_elems);
            assert_eq!(cache.block_offsets.len(), exp_blocks);
            assert_eq!(cache.block_offsets.capacity(), exp_blocks);
            assert_eq!(cache.block_lens.len(), exp_blocks);
            assert_eq!(cache.block_lens.capacity(), exp_blocks);
            assert_eq!(cache.bytes, exp_bytes);
            assert!(
                cache.bytes <= BLOCK_GRAM_CACHE_MAX_BYTES,
                "actual capacity {} exceeded 256 MiB cap",
                cache.bytes
            );
        }

        // P1-1b: Backend read errors must propagate instead of being swallowed as budget fallback.
        {
            let mut failing = MockStreamBackend {
                n: 4,
                p: 32,
                block_rows: 16,
                fail_on_read: true,
            };
            let err = build_block_gram_cache_with_limit(
                &mut failing,
                None,
                None,
                None,
                8,
                BLOCK_GRAM_CACHE_MAX_BYTES,
            )
            .err()
            .expect("backend read error must propagate");
            assert!(
                err.contains("mock backend I/O failure"),
                "unexpected error: {err}"
            );
        }

        // P1-2: Oversized block_gs_size = Some(usize::MAX) must clamp to effective_b and never panic/OOM.
        {
            let (m, y, x) = make_regime_data(1901, "sparse", 6, 2);
            let cfg_seq = BayesRViConfig {
                max_iter: 200,
                block_gs_size: None,
                ..BayesRViConfig::default()
            };
            let cfg_huge = BayesRViConfig {
                block_gs_size: Some(usize::MAX),
                ..cfg_seq.clone()
            };
            let seq_vi =
                bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_seq).expect("seq");
            let huge_vi = bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m, &y, &x, 1, &cfg_huge)
                .expect("huge Vi");
            let huge_act =
                bayesr_vi_dense_dispatch(BayesRSolver::ActiveVi, &m, &y, &x, 1, &cfg_huge)
                    .expect("huge ActiveVi");
            let max_diff = seq_vi
                .beta
                .iter()
                .zip(huge_vi.beta.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_diff < 1e-12, "huge Vi max_diff={max_diff:.3e}");
            assert!(huge_act.elbo.is_finite());
        }

        // P2-1: DenseBayesBackend::with_pool propagates thread pool after predecode.
        {
            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .expect("1-thread pool"),
            );
            let (m, y, x) = make_regime_data(1902, "sparse", 40, 24);
            let dense_with_pool = DenseBayesBackend::new(&m, 40, 24)
                .expect("dense")
                .with_pool(Some(&pool));
            assert!(
                dense_with_pool.thread_pool().is_some(),
                "DenseBayesBackend::with_pool must expose the thread pool"
            );
            assert_eq!(
                dense_with_pool.thread_pool().unwrap().current_num_threads(),
                1
            );
            let _ = (y, x);
        }

        // P2-2: Expanded Packed parallel hot-path parity (n_total=2755, p=323, block_rows=131, B=64)
        // with subset > 2048 samples and non-multiple block tails, covering both fused 2-bit
        // and non-fused for_each_block paths without predecode.
        struct NonFusedWrapper<'a, B: BayesMarkerBackend> {
            inner: &'a mut B,
        }
        impl<B: BayesMarkerBackend> BayesMarkerBackend for NonFusedWrapper<'_, B> {
            fn n_samples(&self) -> usize {
                self.inner.n_samples()
            }
            fn n_markers(&self) -> usize {
                self.inner.n_markers()
            }
            fn block_rows(&self) -> usize {
                self.inner.block_rows()
            }
            fn thread_pool(&self) -> Option<&Arc<rayon::ThreadPool>> {
                self.inner.thread_pool()
            }
            fn fill_block(
                &mut self,
                row_start: usize,
                row_end: usize,
                out_block: &mut [f32],
                n: usize,
            ) -> Result<(), String> {
                self.inner.fill_block(row_start, row_end, out_block, n)
            }
            fn fused_2bit_spec(&self) -> Option<Bayes2BitDirectSpec> {
                None
            }
        }

        {
            let n_total = 2755usize;
            let p_bed = 323usize;
            let block_rows = 131usize;
            let b_size = 64usize;
            let mut rng = StdRng::seed_from_u64(1903);
            let bps = n_total.div_ceil(4);
            let mut packed = vec![0u8; p_bed * bps];
            let row_flip = vec![false; p_bed];
            let mut row_mean = vec![0.0_f32; p_bed];
            let mut row_inv_sd = vec![0.0_f32; p_bed];
            let mut m_full_dense = vec![0.0_f32; p_bed * n_total];
            let codes = [0u8, 2u8, 3u8]; // Unflipped dosages 0, 1, 2.
            for j in 0..p_bed {
                let mut raw = vec![0.0_f64; n_total];
                for i in 0..n_total {
                    let dosage = rng.random_range(0..codes.len());
                    let c = codes[dosage];
                    let byte_idx = j * bps + (i >> 2);
                    packed[byte_idx] |= c << ((i & 3) << 1);
                    raw[i] = dosage as f64;
                }
                let mean = raw.iter().sum::<f64>() / (n_total as f64);
                let var = raw.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_total as f64);
                let inv_sd = if var > 1e-12 { 1.0 / var.sqrt() } else { 0.0 };
                row_mean[j] = mean as f32;
                row_inv_sd[j] = inv_sd as f32;
                for i in 0..n_total {
                    m_full_dense[j * n_total + i] = (raw[i] as f32 - row_mean[j]) * row_inv_sd[j];
                }
            }
            // Subset of 2,200 non-contiguous samples (> 2,048), so 2200 * 64 = 140,800 >= 65,536.
            let sample_idx: Vec<usize> = (0..n_total).filter(|i| i % 5 != 0).take(2200).collect();
            let n_sub = sample_idx.len();
            assert!(n_sub > 2048);
            assert!(n_sub * b_size >= BLOCK_GS_PAR_WORK_THRESHOLD);

            let mut m_sub_dense = vec![0.0_f32; p_bed * n_sub];
            for j in 0..p_bed {
                for (si, &orig_i) in sample_idx.iter().enumerate() {
                    m_sub_dense[j * n_sub + si] = m_full_dense[j * n_total + orig_i];
                }
            }
            let mut y_sub = vec![0.0_f64; n_sub];
            let causal = [7usize, 63, 130, 131, 260, 320];
            for (ci, &j) in causal.iter().enumerate() {
                let eff = if ci % 2 == 0 { 0.35 } else { -0.3 };
                for si in 0..n_sub {
                    y_sub[si] += (m_sub_dense[j * n_sub + si] as f64) * eff;
                }
            }
            for v in &mut y_sub {
                let u1: f64 = rng.random::<f64>().max(1e-12);
                let u2: f64 = rng.random::<f64>();
                *v += (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            }
            let x_sub = vec![1.0_f64; n_sub];
            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .expect("4-thread pool"),
            );

            let cfg_seq = BayesRViConfig {
                max_iter: 40,
                hyperparam_accel: HyperparamAccel::SquaremPi,
                block_gs_size: None,
                ..BayesRViConfig::default()
            };
            let cfg_blk = BayesRViConfig {
                block_gs_size: Some(b_size),
                ..cfg_seq.clone()
            };

            let seq = bayesr_vi_dense_dispatch(
                BayesRSolver::Vi,
                &m_sub_dense,
                &y_sub,
                &x_sub,
                1,
                &cfg_seq,
            )
            .expect("expanded dense seq");

            let exp_gram_bytes = estimate_block_gram_bytes(p_bed, b_size, Some(block_rows));

            // Fused 2-bit packed path (direct PackedBayesBackend, no predecode).
            let mut src_fused = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend_fused = PackedBayesBackend::new(
                &mut src_fused,
                n_total,
                p_bed,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &sample_idx,
                Some(block_rows),
                Some(&pool),
            )
            .expect("packed fused backend");
            let fused_res =
                bayesr_vi_core_impl(&mut backend_fused, None, &y_sub, &x_sub, 1, &cfg_blk)
                    .expect("expanded packed fused");
            assert_eq!(fused_res.gram_cache_bytes, exp_gram_bytes);

            // Non-fused for_each_block path (disables fused 2-bit, still exercises parallel hot path).
            let mut src_nonfused = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend_inner = PackedBayesBackend::new(
                &mut src_nonfused,
                n_total,
                p_bed,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &sample_idx,
                Some(block_rows),
                Some(&pool),
            )
            .expect("packed nonfused backend");
            let mut backend_nonfused = NonFusedWrapper {
                inner: &mut backend_inner,
            };
            let nonfused_res =
                bayesr_vi_core_impl(&mut backend_nonfused, None, &y_sub, &x_sub, 1, &cfg_blk)
                    .expect("expanded packed nonfused");
            assert_eq!(nonfused_res.gram_cache_bytes, exp_gram_bytes);

            for (tag, other) in [("fused", &fused_res), ("nonfused", &nonfused_res)] {
                let max_beta_diff = seq
                    .beta
                    .iter()
                    .zip(other.beta.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_beta_diff < 1e-10,
                    "19 expanded packed {tag}: max_beta_diff={max_beta_diff:.3e}"
                );
                assert_eq!(other.full_sweeps, seq.full_sweeps);
            }

            // Also verify packed block_rows=1 cleanly falls back to sequential CAVI (effective_b < 2).
            let mut src_br1 = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend_br1 = PackedBayesBackend::new(
                &mut src_br1,
                n_total,
                p_bed,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &sample_idx[..32],
                Some(1),
                Some(&pool),
            )
            .expect("packed br1 backend");
            let br1_res = bayesr_vi_core_impl(
                &mut backend_br1,
                None,
                &y_sub[..32],
                &x_sub[..32],
                1,
                &BayesRViConfig {
                    max_iter: 5,
                    block_gs_size: Some(64),
                    ..BayesRViConfig::default()
                },
            )
            .expect("packed br1 fallback");
            assert_eq!(br1_res.gram_cache_bytes, 0);
        }
    }

    fn strict_max_abs_diff(a: &[f64], b: &[f64]) -> Result<f64, String> {
        if a.len() != b.len() {
            return Err(format!("length mismatch: {} vs {}", a.len(), b.len()));
        }
        if a.is_empty() {
            return Err("empty vectors are not allowed".to_string());
        }
        let mut max_diff = 0.0_f64;
        for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("non-finite value at index {idx}: x={x}, y={y}"));
            }
            let d = (x - y).abs();
            if !d.is_finite() {
                return Err(format!("non-finite diff at index {idx}: {d}"));
            }
            if d > max_diff {
                max_diff = d;
            }
        }
        Ok(max_diff)
    }

    fn strict_pearson_r(a: &[f64], b: &[f64]) -> Result<f64, String> {
        if a.len() != b.len() {
            return Err(format!("length mismatch: {} vs {}", a.len(), b.len()));
        }
        if a.len() < 2 {
            return Err(format!("need at least 2 elements, got {}", a.len()));
        }
        for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("non-finite value at index {idx}: x={x}, y={y}"));
            }
        }
        let n = a.len() as f64;
        let mean_a = a.iter().sum::<f64>() / n;
        let mean_b = b.iter().sum::<f64>() / n;
        let mut cov = 0.0_f64;
        let mut va = 0.0_f64;
        let mut vb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let dx = x - mean_a;
            let dy = y - mean_b;
            cov += dx * dy;
            va += dx * dx;
            vb += dy * dy;
        }
        let denom = (va * vb).sqrt();
        if !(denom.is_finite() && denom > 1e-12) {
            return Err(format!(
                "degenerate Pearson denominator: denom={denom}, va={va}, vb={vb}"
            ));
        }
        let r = cov / denom;
        if !r.is_finite() {
            return Err(format!("non-finite Pearson r: {r}"));
        }
        Ok(r)
    }

    fn assert_finite_vi_result(label: &str, res: &BayesRViResult, gebv: &[f64]) {
        assert!(
            res.elbo.is_finite(),
            "{label}: non-finite elbo={}",
            res.elbo
        );
        assert!(
            res.max_elbo_drop.is_finite(),
            "{label}: non-finite max_elbo_drop={}",
            res.max_elbo_drop
        );
        assert!(
            res.beta.iter().all(|v| v.is_finite()),
            "{label}: non-finite beta entry detected"
        );
        assert!(
            gebv.iter().all(|v| v.is_finite()),
            "{label}: non-finite GEBV entry detected"
        );
    }

    #[test]
    fn test_21_p12b_verification_helpers_reject_nan_inf_and_constant() {
        let ref_v = [1.0_f64, 2.0, 3.0];
        let nan_v = [1.0_f64, f64::NAN, 3.0];
        let inf_v = [1.0_f64, f64::INFINITY, 3.0];
        let zero_v = [0.0_f64, 0.0, 0.0];
        let const_v = [5.0_f64, 5.0, 5.0];
        let short_v = [1.0_f64, 2.0];

        assert!(strict_max_abs_diff(&ref_v, &nan_v).is_err());
        assert!(strict_pearson_r(&ref_v, &nan_v).is_err());
        assert!(strict_max_abs_diff(&ref_v, &inf_v).is_err());
        assert!(strict_pearson_r(&ref_v, &inf_v).is_err());
        assert!(strict_pearson_r(&ref_v, &zero_v).is_err());
        assert!(strict_pearson_r(&ref_v, &const_v).is_err());
        assert!(strict_max_abs_diff(&ref_v, &short_v).is_err());
        assert!(strict_pearson_r(&ref_v, &short_v).is_err());
        assert!(strict_max_abs_diff(&[], &[]).is_err());
        assert!(strict_pearson_r(&[1.0], &[1.0]).is_err());

        let ok_db = strict_max_abs_diff(&ref_v, &[1.0, 2.5, 3.0]).expect("valid diff");
        assert!((ok_db - 0.5).abs() < 1e-12);
        let ok_r = strict_pearson_r(&ref_v, &[2.0, 4.0, 6.0]).expect("valid r");
        assert!((ok_r - 1.0).abs() < 1e-12);
    }

    #[test]
    #[ignore = "P1.2b large-scale Packed/Streamed BED profiling benchmark; run with --release -- --ignored --nocapture"]
    fn test_20_p12b_large_packed_bed_profiling() {
        fn run_profiled<F, T>(f: F) -> (T, BayesRViProfileTimings, f64)
        where
            F: FnOnce() -> T,
        {
            VI_PROFILE.with(|c| *c.borrow_mut() = Some(BayesRViProfileTimings::default()));
            let t0 = std::time::Instant::now();
            let out = f();
            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
            let prof = VI_PROFILE
                .with(|c| c.borrow_mut().take())
                .unwrap_or_default();
            (out, prof, total_ms)
        }

        fn compute_packed_gebv(
            packed: &[u8],
            bps: usize,
            n: usize,
            p: usize,
            row_mean: &[f32],
            row_inv_sd: &[f32],
            beta: &[f64],
            pool: Option<&Arc<rayon::ThreadPool>>,
        ) -> Vec<f64> {
            let mut g = vec![0.0_f64; n];
            let chunk = n.div_ceil(8).max(256);
            run_in_pool(pool, || {
                g.par_chunks_mut(chunk)
                    .enumerate()
                    .for_each(|(c_idx, g_chunk)| {
                        let s0 = c_idx * chunk;
                        let clen = g_chunk.len();
                        for j in 0..p {
                            let bj = beta[j];
                            if bj == 0.0 {
                                continue;
                            }
                            let lut = crate::bayes::bayes_2bit_value_lut(
                                false,
                                row_mean[j],
                                row_inv_sd[j],
                            );
                            let row_bytes = &packed[j * bps..(j + 1) * bps];
                            for (k, g_out) in g_chunk.iter_mut().enumerate().take(clen) {
                                let i = s0 + k;
                                let code = ((row_bytes[i >> 2] >> ((i & 3) << 1)) & 3) as usize;
                                *g_out += bj * (lut[code] as f64);
                            }
                        }
                    });
            });
            g
        }

        fn print_profile_row(
            label: &str,
            res: &BayesRViResult,
            prof: &BayesRViProfileTimings,
            total_ms: f64,
            seq_ms: f64,
            max_db: f64,
            gebv_r: f64,
        ) {
            let init_ms = prof.init_stats_ns as f64 / 1e6;
            let gram_ms = prof.gram_precompute_ns as f64 / 1e6;
            let estep_ms = prof.estep_total_ns as f64 / 1e6;
            let p1_ms = prof.phase1_dot_ns as f64 / 1e6;
            let p2_ms = prof.phase2_gs_ns as f64 / 1e6;
            let p3_ms = prof.phase3_axpy_ns as f64 / 1e6;
            let estep_other_ms = (estep_ms - (p1_ms + p2_ms + p3_ms)).max(0.0);
            let mstep_ms = prof.mstep_elbo_ns as f64 / 1e6;
            let act_ms = prof.active_sweep_ns as f64 / 1e6;
            let denom = total_ms.max(1e-9);
            let sw_ms = estep_ms / (res.full_sweeps.max(1) as f64);
            println!(
                "{label:<24} | tot={total_ms:7.1}ms ({:4.2}x) | sw={:3}/{:<3} eff_b={:3} | estep/sw={sw_ms:6.2}ms | init={init_ms:5.1}({:4.1}%) gram={gram_ms:6.1}({:4.1}%) p1_dot={p1_ms:6.1}({:4.1}%) p2_gs={p2_ms:5.1}({:4.1}%) p3_axpy={p3_ms:6.1}({:4.1}%) estep_other={estep_other_ms:6.1}({:4.1}%) mstep={mstep_ms:4.1} act={act_ms:5.1} | gmem={:5.2}MiB",
                seq_ms / denom,
                res.full_sweeps,
                res.active_sweeps,
                prof.effective_block_size,
                100.0 * init_ms / denom,
                100.0 * gram_ms / denom,
                100.0 * p1_ms / denom,
                100.0 * p2_ms / denom,
                100.0 * p3_ms / denom,
                100.0 * estep_other_ms / denom,
                (res.gram_cache_bytes as f64) / (1024.0 * 1024.0),
            );
            println!(
                "  verify: backend={:?} conv={:<5} stop={:?} max_db={:.2e} elbo={:.4} drop={:.2e} gebv_r={:.6} gram_blk=(pop={},miss={},sub={},lgn={})",
                prof.backend,
                res.converged,
                res.stop_reason,
                max_db,
                res.elbo,
                res.max_elbo_drop,
                gebv_r,
                res.gram_popcount_blocks,
                res.gram_dsyrk_missing_blocks,
                res.gram_dsyrk_subset_blocks,
                res.gram_dsyrk_large_n_blocks
            );
        }

        fn make_packed_fixture(
            n: usize,
            p: usize,
            seed: u64,
        ) -> (Vec<u8>, Vec<bool>, Vec<f32>, Vec<f32>, Vec<f64>, Vec<f64>) {
            let bps = n.div_ceil(4);
            let mut packed = vec![0u8; p * bps];
            let row_flip = vec![false; p];
            let mut row_mean = vec![0.0_f32; p];
            let mut row_inv_sd = vec![0.0_f32; p];

            // Match `bayes.rs` (`row_flip=false`) 2-bit contract:
            //   00 (0u8) -> dosage 0.0
            //   01 (1u8) -> missing
            //   10 (2u8) -> dosage 1.0
            //   11 (3u8) -> dosage 2.0
            packed
                .par_chunks_mut(bps)
                .zip(row_mean.par_iter_mut().zip(row_inv_sd.par_iter_mut()))
                .enumerate()
                .for_each(|(j, (row_bytes, (mean_out, inv_sd_out)))| {
                    let mut s = seed.wrapping_add((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut sum = 0.0_f64;
                    let mut sum2 = 0.0_f64;
                    for b in 0..bps {
                        let mut byte = 0u8;
                        let base = b * 4;
                        let lim = (n - base).min(4);
                        for lane in 0..lim {
                            s ^= s << 13;
                            s ^= s >> 7;
                            s ^= s << 17;
                            let u = (s & 0xFFFF) as f64 / 65536.0;
                            let (code, dose) = if u < 0.49 {
                                (0u8, 0.0_f64)
                            } else if u < 0.91 {
                                (2u8, 1.0_f64)
                            } else {
                                (3u8, 2.0_f64)
                            };
                            byte |= code << (lane << 1);
                            sum += dose;
                            sum2 += dose * dose;
                        }
                        row_bytes[b] = byte;
                    }
                    let mean = sum / (n as f64);
                    let var = (sum2 / (n as f64) - mean * mean).max(0.0);
                    *mean_out = mean as f32;
                    *inv_sd_out = if var > 1e-12 {
                        (1.0 / var.sqrt()) as f32
                    } else {
                        0.0
                    };
                });

            let causal = [13usize, 137, 521, 1029, 3011, 7777, 15001, 19111];
            // Verify post-standardization mean ≈ 0 and var ≈ 1 under `bayes_2bit_value_lut`.
            for &j in &[0usize, 1, 13, 137, 521, p / 2, p - 1] {
                if j >= p {
                    continue;
                }
                let lut = crate::bayes::bayes_2bit_value_lut(false, row_mean[j], row_inv_sd[j]);
                let row_bytes = &packed[j * bps..(j + 1) * bps];
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                for i in 0..n {
                    let code = ((row_bytes[i >> 2] >> ((i & 3) << 1)) & 3) as usize;
                    let z = lut[code] as f64;
                    s1 += z;
                    s2 += z * z;
                }
                let z_mean = s1 / (n as f64);
                let z_var = s2 / (n as f64) - z_mean * z_mean;
                assert!(
                    z_mean.abs() < 1e-5,
                    "row {j} standardized mean drift: {z_mean:.3e}"
                );
                assert!(
                    (z_var - 1.0).abs() < 1e-4,
                    "row {j} standardized var drift: {z_var:.6}"
                );
            }

            let mut y = vec![0.0_f64; n];
            for (ci, &j) in causal.iter().enumerate() {
                if j >= p {
                    continue;
                }
                let beta_j = if ci % 2 == 0 { 0.45 } else { -0.40 };
                let lut = crate::bayes::bayes_2bit_value_lut(false, row_mean[j], row_inv_sd[j]);
                let row_bytes = &packed[j * bps..(j + 1) * bps];
                for i in 0..n {
                    let code = ((row_bytes[i >> 2] >> ((i & 3) << 1)) & 3) as usize;
                    y[i] += beta_j * (lut[code] as f64);
                }
            }
            let mut rng = StdRng::seed_from_u64(seed ^ 0x55AA_55AA);
            for yi in &mut y {
                *yi += 1.0 * rng.sample::<f64, _>(StandardNormal);
            }
            let x = vec![1.0_f64; n];
            (packed, row_flip, row_mean, row_inv_sd, y, x)
        }

        let fused_env =
            std::env::var("JX_BAYES_FUSED_2BIT").unwrap_or_else(|_| "1(default)".into());
        let fused_active = !matches!(
            fused_env.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | "n"
        );
        let expected_packed_non_dense = if fused_active {
            ViProfileBackend::Fused2Bit
        } else {
            ViProfileBackend::DecodedBlock
        };
        let pool_owned = get_cached_pool(0).expect("pool");
        let pool = pool_owned.as_ref();
        println!(
            "=== P1.2b Large Packed/Streamed BED Profiling (JX_BAYES_FUSED_2BIT={fused_env}, threads={}) ===",
            pool.map_or_else(rayon::current_num_threads, |p| p.current_num_threads())
        );

        // Quick Dense ExactBlockGS three-phase timing verification (n=2000, p=2000, B=64).
        {
            let (dn, dp) = (2_000usize, 2_000usize);
            let (d_packed, _, d_mean, d_inv_sd, d_y, d_x) = make_packed_fixture(dn, dp, 2027);
            let d_bps = dn.div_ceil(4);
            let mut m_dense = vec![0.0_f32; dp * dn];
            for j in 0..dp {
                let lut = crate::bayes::bayes_2bit_value_lut(false, d_mean[j], d_inv_sd[j]);
                let row_bytes = &d_packed[j * d_bps..(j + 1) * d_bps];
                let out_row = &mut m_dense[j * dn..(j + 1) * dn];
                for i in 0..dn {
                    let code = ((row_bytes[i >> 2] >> ((i & 3) << 1)) & 3) as usize;
                    out_row[i] = lut[code];
                }
            }
            let cfg_d_seq = BayesRViConfig {
                max_iter: 40,
                hyperparam_accel: HyperparamAccel::SquaremPi,
                block_gs_size: None,
                ..BayesRViConfig::default()
            };
            let (d_seq_res, d_seq_prof, d_seq_ms) = run_profiled(|| {
                bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m_dense, &d_y, &d_x, 1, &cfg_d_seq)
                    .expect("dense seq")
            });
            let cfg_d_blk = BayesRViConfig {
                block_gs_size: Some(64),
                ..cfg_d_seq.clone()
            };
            let (d_blk_res, d_blk_prof, d_blk_ms) = run_profiled(|| {
                bayesr_vi_dense_dispatch(BayesRSolver::Vi, &m_dense, &d_y, &d_x, 1, &cfg_d_blk)
                    .expect("dense blk")
            });
            let d_seq_gebv = compute_packed_gebv(
                &d_packed,
                d_bps,
                dn,
                dp,
                &d_mean,
                &d_inv_sd,
                &d_seq_res.beta,
                pool,
            );
            let d_blk_gebv = compute_packed_gebv(
                &d_packed,
                d_bps,
                dn,
                dp,
                &d_mean,
                &d_inv_sd,
                &d_blk_res.beta,
                pool,
            );
            assert_finite_vi_result("Dense Seq+SQ", &d_seq_res, &d_seq_gebv);
            assert_finite_vi_result("Dense BlockGS B=64", &d_blk_res, &d_blk_gebv);
            let d_max_db = strict_max_abs_diff(&d_seq_res.beta, &d_blk_res.beta)
                .expect("Dense strict_max_abs_diff");
            let d_gebv_r =
                strict_pearson_r(&d_seq_gebv, &d_blk_gebv).expect("Dense strict_pearson_r");
            println!("\n--- Dense Sanity Profile n={dn} p={dp} max_iter=40 ---");
            print_profile_row(
                "Dense Seq+SQ",
                &d_seq_res,
                &d_seq_prof,
                d_seq_ms,
                d_seq_ms,
                0.0,
                1.0,
            );
            print_profile_row(
                "Dense BlockGS B=64",
                &d_blk_res,
                &d_blk_prof,
                d_blk_ms,
                d_seq_ms,
                d_max_db,
                d_gebv_r,
            );
            assert_eq!(d_seq_prof.backend, Some(ViProfileBackend::Dense));
            assert_eq!(d_blk_prof.backend, Some(ViProfileBackend::Dense));
            assert_eq!(d_seq_prof.effective_block_size, 0);
            assert_eq!(d_seq_res.gram_cache_bytes, 0);
            assert!(d_blk_prof.phase1_dot_ns > 0, "Dense p1_dot timing missing");
            assert!(d_blk_prof.phase2_gs_ns > 0, "Dense p2_gs timing missing");
            assert!(
                d_blk_prof.phase3_axpy_ns > 0,
                "Dense p3_axpy timing missing"
            );
            assert_eq!(d_blk_prof.effective_block_size, 64);
            assert!(d_blk_res.gram_cache_bytes > 0);
            assert_eq!(d_blk_res.converged, d_seq_res.converged);
            assert_eq!(d_blk_res.stop_reason, d_seq_res.stop_reason);
            assert_eq!(d_blk_res.full_sweeps, d_seq_res.full_sweeps);
            assert!(d_blk_res.max_elbo_drop <= 1e-6);
            assert!(d_max_db < 5e-6, "Dense max_db={d_max_db:.3e}");
            assert!(d_gebv_r > 0.999999, "Dense gebv_r={d_gebv_r:.6}");
        }

        for &(n, p, max_iter, do_bed, blocks) in &[
            (
                2_000usize,
                20_000usize,
                200usize,
                true,
                &[64usize, 128, 256][..],
            ),
            (
                5_000usize,
                50_000usize,
                20usize,
                true,
                &[64usize, 128, 256][..],
            ),
            (
                10_000usize,
                100_000usize,
                5usize,
                false,
                &[128usize, 256][..],
            ),
        ] {
            let t_gen = std::time::Instant::now();
            let (packed, row_flip, row_mean, row_inv_sd, y, x) = make_packed_fixture(n, p, 2026);
            let bps = n.div_ceil(4);
            let sample_idx: Vec<usize> = (0..n).collect();
            println!(
                "\n--- Scale n={n} p={p} max_iter={max_iter} (packed={:.1} MiB, gen={:.1} ms) ---",
                (packed.len() as f64) / (1024.0 * 1024.0),
                t_gen.elapsed().as_secs_f64() * 1e3
            );

            let cfg_seq = BayesRViConfig {
                max_iter,
                hyperparam_accel: HyperparamAccel::SquaremPi,
                block_gs_size: None,
                ..BayesRViConfig::default()
            };
            let (seq_res, seq_prof, seq_ms) = run_profiled(|| {
                let mut src = BayesPackedSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp: bps,
                };
                bayesr_vi_packed_core_impl_with_solver(
                    BayesRSolver::Vi,
                    &mut src,
                    n,
                    &y,
                    &row_flip,
                    &row_mean,
                    &row_inv_sd,
                    None,
                    &sample_idx,
                    &x,
                    1,
                    &cfg_seq,
                    None,
                    pool,
                )
                .expect("packed seq")
            });
            let seq_gebv = compute_packed_gebv(
                &packed,
                bps,
                n,
                p,
                &row_mean,
                &row_inv_sd,
                &seq_res.beta,
                pool,
            );
            assert_finite_vi_result(&format!("{n}x{p} Resident Seq+SQ"), &seq_res, &seq_gebv);
            let expected_resident_backend = if n == 2_000 && p == 20_000 {
                ViProfileBackend::PredecodedDense
            } else {
                expected_packed_non_dense
            };
            print_profile_row(
                "Resident Seq+SQ",
                &seq_res,
                &seq_prof,
                seq_ms,
                seq_ms,
                0.0,
                1.0,
            );
            assert_eq!(seq_prof.backend, Some(expected_resident_backend));
            assert_eq!(seq_prof.effective_block_size, 0);
            assert_eq!(seq_res.gram_cache_bytes, 0);
            assert!(
                seq_res.max_elbo_drop <= 1e-6,
                "{n}x{p} Seq+SQ max_elbo_drop={:.3e}",
                seq_res.max_elbo_drop
            );

            for &b_size in blocks {
                let cfg_blk = BayesRViConfig {
                    block_gs_size: Some(b_size),
                    ..cfg_seq.clone()
                };
                let (blk_res, blk_prof, blk_ms) = run_profiled(|| {
                    let mut src = BayesPackedSource::Resident {
                        packed_flat: &packed,
                        bytes_per_snp: bps,
                    };
                    bayesr_vi_packed_core_impl_with_solver(
                        BayesRSolver::Vi,
                        &mut src,
                        n,
                        &y,
                        &row_flip,
                        &row_mean,
                        &row_inv_sd,
                        None,
                        &sample_idx,
                        &x,
                        1,
                        &cfg_blk,
                        None,
                        pool,
                    )
                    .expect("packed blk")
                });
                let blk_gebv = compute_packed_gebv(
                    &packed,
                    bps,
                    n,
                    p,
                    &row_mean,
                    &row_inv_sd,
                    &blk_res.beta,
                    pool,
                );
                assert_finite_vi_result(
                    &format!("{n}x{p} Resident B={b_size}"),
                    &blk_res,
                    &blk_gebv,
                );
                let max_db = strict_max_abs_diff(&seq_res.beta, &blk_res.beta)
                    .expect("Resident BlockGS strict_max_abs_diff");
                let gebv_r = strict_pearson_r(&seq_gebv, &blk_gebv)
                    .expect("Resident BlockGS strict_pearson_r");
                print_profile_row(
                    &format!("Resident BlockGS B={b_size}"),
                    &blk_res,
                    &blk_prof,
                    blk_ms,
                    seq_ms,
                    max_db,
                    gebv_r,
                );
                assert_eq!(blk_prof.backend, Some(expected_resident_backend));
                assert_eq!(blk_prof.effective_block_size, b_size);
                assert!(blk_res.gram_cache_bytes > 0);
                assert_eq!(blk_res.converged, seq_res.converged);
                assert_eq!(blk_res.stop_reason, seq_res.stop_reason);
                assert_eq!(blk_res.full_sweeps, seq_res.full_sweeps);
                assert!(
                    max_db < 5e-6,
                    "{n}x{p} Resident B={b_size} max_db={max_db:.3e}"
                );
                assert!(
                    blk_res.max_elbo_drop <= 1e-6,
                    "{n}x{p} Resident B={b_size} max_elbo_drop={:.3e}",
                    blk_res.max_elbo_drop
                );
                assert!(
                    gebv_r > 0.999999,
                    "{n}x{p} Resident B={b_size} gebv_r={gebv_r:.6}"
                );
            }

            if n <= 5_000 {
                let cfg_act = BayesRViConfig {
                    block_gs_size: Some(128),
                    ..cfg_seq.clone()
                };
                let (act_res, act_prof, act_ms) = run_profiled(|| {
                    let mut src = BayesPackedSource::Resident {
                        packed_flat: &packed,
                        bytes_per_snp: bps,
                    };
                    bayesr_vi_packed_core_impl_with_solver(
                        BayesRSolver::ActiveVi,
                        &mut src,
                        n,
                        &y,
                        &row_flip,
                        &row_mean,
                        &row_inv_sd,
                        None,
                        &sample_idx,
                        &x,
                        1,
                        &cfg_act,
                        None,
                        pool,
                    )
                    .expect("packed act")
                });
                let act_gebv = compute_packed_gebv(
                    &packed,
                    bps,
                    n,
                    p,
                    &row_mean,
                    &row_inv_sd,
                    &act_res.beta,
                    pool,
                );
                assert_finite_vi_result(
                    &format!("{n}x{p} Resident ActiveVi+B128"),
                    &act_res,
                    &act_gebv,
                );
                let max_db = strict_max_abs_diff(&seq_res.beta, &act_res.beta)
                    .expect("ActiveVi strict_max_abs_diff");
                let gebv_r =
                    strict_pearson_r(&seq_gebv, &act_gebv).expect("ActiveVi strict_pearson_r");
                print_profile_row(
                    "Resident ActiveVi+B128",
                    &act_res,
                    &act_prof,
                    act_ms,
                    seq_ms,
                    max_db,
                    gebv_r,
                );
                assert_eq!(act_prof.backend, Some(expected_resident_backend));
                assert_eq!(act_prof.effective_block_size, 128);
                assert!(act_res.gram_cache_bytes > 0);
                if n == 2_000 {
                    assert!(act_res.converged, "2k x 20k ActiveVi+B128 should converge");
                    assert_eq!(act_res.stop_reason, BayesRViStopReason::Converged);
                    assert!(max_db < 1e-4, "2k x 20k ActiveVi+B128 max_db={max_db:.3e}");
                } else {
                    assert_eq!(act_res.stop_reason, BayesRViStopReason::MaxFullSweeps);
                    assert!(max_db < 5e-3, "{n}x{p} ActiveVi+B128 max_db={max_db:.3e}");
                }
                assert!(
                    act_res.max_elbo_drop <= 1e-6,
                    "{n}x{p} ActiveVi+B128 max_elbo_drop={:.3e}",
                    act_res.max_elbo_drop
                );
                assert!(gebv_r > 0.995, "{n}x{p} ActiveVi+B128 gebv_r={gebv_r:.6}");
            }

            if do_bed {
                let base_path = std::env::temp_dir()
                    .join(format!("janusx_p12b_{n}x{p}_{}", std::process::id()));
                let bed_path = base_path.with_extension("bed");
                let bim_path = base_path.with_extension("bim");
                let fam_path = base_path.with_extension("fam");
                let mut bed_bytes = Vec::with_capacity(3 + packed.len());
                bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
                bed_bytes.extend_from_slice(&packed);
                std::fs::write(&bed_path, &bed_bytes).expect("write .bed");
                let mut bim = String::with_capacity(p * 18);
                for j in 0..p {
                    bim.push_str(&format!("1 rs{j} 0 {} A G\n", (j + 1) * 100));
                }
                std::fs::write(&bim_path, bim).expect("write .bim");
                let mut fam = String::with_capacity(n * 18);
                for i in 0..n {
                    fam.push_str(&format!("F{i} I{i} 0 0 1 -9\n"));
                }
                std::fs::write(&fam_path, fam).expect("write .fam");
                let prefix_str = base_path.to_str().expect("utf-8");
                let row_indices: Vec<i64> = (0..p as i64).collect();

                // Independent BED read & 2-bit->f32 decode micro-benchmark.
                // Note: without root purge on macOS, pass 1 right after write likely hits OS page cache.
                let t_r1 = std::time::Instant::now();
                let raw1 = std::fs::read(&bed_path).expect("read .bed pass1");
                let read_pass1_ms = t_r1.elapsed().as_secs_f64() * 1e3;
                let t_r2 = std::time::Instant::now();
                let raw2 = std::fs::read(&bed_path).expect("read .bed pass2");
                let read_pass2_ms = t_r2.elapsed().as_secs_f64() * 1e3;
                assert_eq!(raw1.len(), raw2.len());
                drop(raw1);
                let t_dec = std::time::Instant::now();
                let mut dec_checksum = 0.0_f64;
                let blk_rows = 256usize;
                let mut dec_buf = vec![0.0_f32; blk_rows * n];
                for r0 in (0..p).step_by(blk_rows) {
                    let r1 = (r0 + blk_rows).min(p);
                    let cnt = r1 - r0;
                    run_in_pool(pool, || {
                        dec_buf[..cnt * n]
                            .par_chunks_mut(n)
                            .enumerate()
                            .for_each(|(li, dst)| {
                                let j = r0 + li;
                                let lut = crate::bayes::bayes_2bit_value_lut(
                                    false,
                                    row_mean[j],
                                    row_inv_sd[j],
                                );
                                let row_bytes = &raw2[3 + j * bps..3 + (j + 1) * bps];
                                for (i, out) in dst.iter_mut().enumerate() {
                                    let code = ((row_bytes[i >> 2] >> ((i & 3) << 1)) & 3) as usize;
                                    *out = lut[code];
                                }
                            });
                    });
                    dec_checksum += dec_buf[0] as f64;
                }
                let decode_f32_ms = t_dec.elapsed().as_secs_f64() * 1e3;
                std::hint::black_box(dec_checksum);
                drop(raw2);
                println!(
                    "  [IO/Decode microbench] bed_read_pass1={read_pass1_ms:.2}ms (post-write, OS page-cache likely warm) | bed_read_pass2={read_pass2_ms:.2}ms (cached) | parallel_2bit_to_f32_decode={decode_f32_ms:.2}ms/sweep"
                );

                let (bed_seq_res, bed_seq_prof, bed_seq_ms) = run_profiled(|| {
                    bayesr_vi_stream_bed_core_impl_with_solver(
                        BayesRSolver::Vi,
                        prefix_str,
                        &y,
                        n,
                        &row_indices,
                        &row_flip,
                        &row_mean,
                        &row_inv_sd,
                        &sample_idx,
                        &x,
                        1,
                        &cfg_seq,
                        None,
                        Some(64),
                        pool,
                    )
                    .expect("bed seq")
                });
                let bed_seq_gebv = compute_packed_gebv(
                    &packed,
                    bps,
                    n,
                    p,
                    &row_mean,
                    &row_inv_sd,
                    &bed_seq_res.beta,
                    pool,
                );
                assert_finite_vi_result(
                    &format!("{n}x{p} StreamBED Seq+SQ"),
                    &bed_seq_res,
                    &bed_seq_gebv,
                );
                let bed_seq_db = strict_max_abs_diff(&seq_res.beta, &bed_seq_res.beta)
                    .expect("StreamBED Seq strict_max_abs_diff");
                let bed_seq_r = strict_pearson_r(&seq_gebv, &bed_seq_gebv)
                    .expect("StreamBED Seq strict_pearson_r");
                print_profile_row(
                    "StreamBED Seq+SQ",
                    &bed_seq_res,
                    &bed_seq_prof,
                    bed_seq_ms,
                    bed_seq_ms,
                    bed_seq_db,
                    bed_seq_r,
                );
                assert_eq!(bed_seq_prof.backend, Some(expected_packed_non_dense));
                assert_eq!(bed_seq_prof.effective_block_size, 0);
                assert_eq!(bed_seq_res.gram_cache_bytes, 0);
                assert_eq!(bed_seq_res.converged, seq_res.converged);
                assert_eq!(bed_seq_res.stop_reason, seq_res.stop_reason);
                assert_eq!(bed_seq_res.full_sweeps, seq_res.full_sweeps);
                assert!(bed_seq_res.max_elbo_drop <= 1e-6);
                assert!(
                    bed_seq_db < 1e-10,
                    "{n}x{p} StreamBED Seq vs Resident Seq max_db={bed_seq_db:.3e}"
                );
                assert!(
                    bed_seq_r > 0.9999999,
                    "{n}x{p} StreamBED Seq gebv_r={bed_seq_r:.7}"
                );

                let cfg_b128 = BayesRViConfig {
                    block_gs_size: Some(128),
                    ..cfg_seq.clone()
                };
                let (bed_blk_res, bed_blk_prof, bed_blk_ms) = run_profiled(|| {
                    bayesr_vi_stream_bed_core_impl_with_solver(
                        BayesRSolver::Vi,
                        prefix_str,
                        &y,
                        n,
                        &row_indices,
                        &row_flip,
                        &row_mean,
                        &row_inv_sd,
                        &sample_idx,
                        &x,
                        1,
                        &cfg_b128,
                        None,
                        Some(64),
                        pool,
                    )
                    .expect("bed b128")
                });
                let bed_blk_gebv = compute_packed_gebv(
                    &packed,
                    bps,
                    n,
                    p,
                    &row_mean,
                    &row_inv_sd,
                    &bed_blk_res.beta,
                    pool,
                );
                assert_finite_vi_result(
                    &format!("{n}x{p} StreamBED B=128"),
                    &bed_blk_res,
                    &bed_blk_gebv,
                );
                let bed_blk_db = strict_max_abs_diff(&bed_seq_res.beta, &bed_blk_res.beta)
                    .expect("StreamBED B=128 strict_max_abs_diff");
                let bed_blk_r = strict_pearson_r(&bed_seq_gebv, &bed_blk_gebv)
                    .expect("StreamBED B=128 strict_pearson_r");
                print_profile_row(
                    "StreamBED BlockGS B=128",
                    &bed_blk_res,
                    &bed_blk_prof,
                    bed_blk_ms,
                    bed_seq_ms,
                    bed_blk_db,
                    bed_blk_r,
                );
                assert_eq!(bed_blk_prof.backend, Some(expected_packed_non_dense));
                assert_eq!(bed_blk_prof.effective_block_size, 128);
                assert!(bed_blk_res.gram_cache_bytes > 0);
                assert_eq!(bed_blk_res.converged, bed_seq_res.converged);
                assert_eq!(bed_blk_res.stop_reason, bed_seq_res.stop_reason);
                assert_eq!(bed_blk_res.full_sweeps, bed_seq_res.full_sweeps);
                assert!(
                    bed_blk_db < 5e-6,
                    "{n}x{p} StreamBED B=128 max_db={bed_blk_db:.3e}"
                );
                assert!(
                    bed_blk_res.max_elbo_drop <= 1e-6,
                    "{n}x{p} StreamBED B=128 max_elbo_drop={:.3e}",
                    bed_blk_res.max_elbo_drop
                );
                assert!(
                    bed_blk_r > 0.999999,
                    "{n}x{p} StreamBED B=128 gebv_r={bed_blk_r:.6}"
                );

                let _ = std::fs::remove_file(&bed_path);
                let _ = std::fs::remove_file(&bim_path);
                let _ = std::fs::remove_file(&fam_path);
            }
        }
    }

    #[test]
    #[ignore = "P1.3a-1 CPU Gram precomputation grid benchmark (n=10000, p=100000); run with --release -- --ignored --nocapture"]
    fn test_22_p13a1_gram_grid_benchmark() {
        use crate::blas::{
            cblas_dsyrk_dispatch, AccelerateWorkerThreadGuard, CblasInt, OpenBlasThreadGuard,
            CBLAS_COL_MAJOR, CBLAS_TRANS, CBLAS_UPPER,
        };

        fn peak_rss_mib() -> f64 {
            #[cfg(unix)]
            unsafe {
                let mut usage: libc::rusage = std::mem::zeroed();
                if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
                    #[cfg(target_os = "macos")]
                    {
                        return (usage.ru_maxrss as f64) / (1024.0 * 1024.0);
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        return (usage.ru_maxrss as f64) / 1024.0;
                    }
                }
            }
            0.0
        }

        fn max_abs_and_rel_err(ref_v: &[f64], test_v: &[f64]) -> (f64, f64) {
            assert_eq!(ref_v.len(), test_v.len());
            let mut max_abs = 0.0_f64;
            let mut max_rel = 0.0_f64;
            for (&a, &b) in ref_v.iter().zip(test_v.iter()) {
                assert!(a.is_finite() && b.is_finite(), "non-finite Gram entry");
                let d = (a - b).abs();
                let rel = d / a.abs().max(1.0);
                if d > max_abs {
                    max_abs = d;
                }
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            (max_abs, max_rel)
        }

        fn decode_2bit_tile_f32(
            packed: &[u8],
            bps: usize,
            row_start: usize,
            sub_len: usize,
            luts: &[[f32; 4]],
            tile_start: usize,
            tile_len: usize,
            a_buf: &mut [f32],
        ) {
            let b0 = tile_start / 4;
            let full_bytes = tile_len / 4;
            let rem_start = full_bytes * 4;
            for li in 0..sub_len {
                let j = row_start + li;
                let row_bytes = &packed[j * bps..(j + 1) * bps];
                let lut = &luts[j];
                let dst = &mut a_buf[li * tile_len..(li + 1) * tile_len];
                for b_local in 0..full_bytes {
                    let byte = row_bytes[b0 + b_local];
                    let base = b_local * 4;
                    dst[base] = lut[(byte & 3) as usize];
                    dst[base + 1] = lut[((byte >> 2) & 3) as usize];
                    dst[base + 2] = lut[((byte >> 4) & 3) as usize];
                    dst[base + 3] = lut[((byte >> 6) & 3) as usize];
                }
                if rem_start < tile_len {
                    let byte = row_bytes[b0 + full_bytes];
                    for r_local in rem_start..tile_len {
                        let code = ((byte >> ((r_local & 3) << 1)) & 3) as usize;
                        dst[r_local] = lut[code];
                    }
                }
            }
        }

        fn decode_2bit_tile_f64(
            packed: &[u8],
            bps: usize,
            row_start: usize,
            sub_len: usize,
            luts: &[[f32; 4]],
            tile_start: usize,
            tile_len: usize,
            a_buf: &mut [f64],
        ) {
            let b0 = tile_start / 4;
            let full_bytes = tile_len / 4;
            let rem_start = full_bytes * 4;
            for li in 0..sub_len {
                let j = row_start + li;
                let row_bytes = &packed[j * bps..(j + 1) * bps];
                let lut = &luts[j];
                let lut64 = [lut[0] as f64, lut[1] as f64, lut[2] as f64, lut[3] as f64];
                let dst = &mut a_buf[li * tile_len..(li + 1) * tile_len];
                for b_local in 0..full_bytes {
                    let byte = row_bytes[b0 + b_local];
                    let base = b_local * 4;
                    dst[base] = lut64[(byte & 3) as usize];
                    dst[base + 1] = lut64[((byte >> 2) & 3) as usize];
                    dst[base + 2] = lut64[((byte >> 4) & 3) as usize];
                    dst[base + 3] = lut64[((byte >> 6) & 3) as usize];
                }
                if rem_start < tile_len {
                    let byte = row_bytes[b0 + full_bytes];
                    for r_local in rem_start..tile_len {
                        let code = ((byte >> ((r_local & 3) << 1)) & 3) as usize;
                        dst[r_local] = lut64[code];
                    }
                }
            }
        }

        // Kernel 1 (P0): Current baseline 1x4 f32->f64 tiled kernel.
        fn gram_block_base_f32(
            packed: &[u8],
            bps: usize,
            row_start: usize,
            sub_len: usize,
            luts: &[[f32; 4]],
            n: usize,
            tile_n: usize,
            a_buf: &mut Vec<f32>,
            out_upper: &mut [f64],
        ) {
            out_upper.fill(0.0);
            let tile_cap = n.min(tile_n);
            a_buf.resize(sub_len * tile_cap, 0.0);
            let mut tile_start = 0usize;
            while tile_start < n {
                let tile_len = (n - tile_start).min(tile_n);
                decode_2bit_tile_f32(
                    packed,
                    bps,
                    row_start,
                    sub_len,
                    luts,
                    tile_start,
                    tile_len,
                    &mut a_buf[..sub_len * tile_len],
                );
                let mut row_slices: Vec<&[f32]> = Vec::with_capacity(sub_len);
                for li in 0..sub_len {
                    row_slices.push(&a_buf[li * tile_len..(li + 1) * tile_len]);
                }
                accumulate_upper_tri_gram_tile_f32(&row_slices, tile_len, out_upper);
                tile_start += tile_len;
            }
        }

        // Kernel 2 (P1a): FP64 NEON 4x4 register-blocked micro-kernel (with scalar fallback).
        #[inline]
        fn accumulate_upper_tri_f64_4x4(
            a_f64: &[f64],
            b: usize,
            tile_len: usize,
            out_upper: &mut [f64],
        ) {
            let mut row_offsets = [0usize; 512];
            assert!(b <= 512);
            let mut off = 0usize;
            for i in 0..b {
                row_offsets[i] = off;
                off += b - 1 - i;
            }
            let mut i = 0usize;
            while i + 4 <= b {
                // 4x4 diagonal upper-triangle (6 pairs)
                for ii in i..i + 4 {
                    let ri = &a_f64[ii * tile_len..(ii + 1) * tile_len];
                    let base = row_offsets[ii];
                    for kk in (ii + 1)..(i + 4) {
                        let rk = &a_f64[kk * tile_len..(kk + 1) * tile_len];
                        let mut s = 0.0_f64;
                        for s_idx in 0..tile_len {
                            s += ri[s_idx] * rk[s_idx];
                        }
                        out_upper[base + (kk - ii - 1)] += s;
                    }
                }
                let r_i0 = &a_f64[i * tile_len..(i + 1) * tile_len];
                let r_i1 = &a_f64[(i + 1) * tile_len..(i + 2) * tile_len];
                let r_i2 = &a_f64[(i + 2) * tile_len..(i + 3) * tile_len];
                let r_i3 = &a_f64[(i + 3) * tile_len..(i + 4) * tile_len];

                let mut k = i + 4;
                while k + 4 <= b {
                    let r_k0 = &a_f64[k * tile_len..(k + 1) * tile_len];
                    let r_k1 = &a_f64[(k + 1) * tile_len..(k + 2) * tile_len];
                    let r_k2 = &a_f64[(k + 2) * tile_len..(k + 3) * tile_len];
                    let r_k3 = &a_f64[(k + 3) * tile_len..(k + 4) * tile_len];

                    let mut c = [[0.0_f64; 4]; 4];
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::{vaddvq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64};
                        let mut c00 = vdupq_n_f64(0.0);
                        let mut c01 = vdupq_n_f64(0.0);
                        let mut c02 = vdupq_n_f64(0.0);
                        let mut c03 = vdupq_n_f64(0.0);
                        let mut c10 = vdupq_n_f64(0.0);
                        let mut c11 = vdupq_n_f64(0.0);
                        let mut c12 = vdupq_n_f64(0.0);
                        let mut c13 = vdupq_n_f64(0.0);
                        let mut c20 = vdupq_n_f64(0.0);
                        let mut c21 = vdupq_n_f64(0.0);
                        let mut c22 = vdupq_n_f64(0.0);
                        let mut c23 = vdupq_n_f64(0.0);
                        let mut c30 = vdupq_n_f64(0.0);
                        let mut c31 = vdupq_n_f64(0.0);
                        let mut c32 = vdupq_n_f64(0.0);
                        let mut c33 = vdupq_n_f64(0.0);

                        let simd_len = tile_len & !1;
                        let mut s_idx = 0usize;
                        while s_idx < simd_len {
                            let a0 = vld1q_f64(r_i0.as_ptr().add(s_idx));
                            let a1 = vld1q_f64(r_i1.as_ptr().add(s_idx));
                            let a2 = vld1q_f64(r_i2.as_ptr().add(s_idx));
                            let a3 = vld1q_f64(r_i3.as_ptr().add(s_idx));
                            let b0 = vld1q_f64(r_k0.as_ptr().add(s_idx));
                            let b1 = vld1q_f64(r_k1.as_ptr().add(s_idx));
                            let b2 = vld1q_f64(r_k2.as_ptr().add(s_idx));
                            let b3 = vld1q_f64(r_k3.as_ptr().add(s_idx));

                            c00 = vfmaq_f64(c00, a0, b0);
                            c01 = vfmaq_f64(c01, a0, b1);
                            c02 = vfmaq_f64(c02, a0, b2);
                            c03 = vfmaq_f64(c03, a0, b3);
                            c10 = vfmaq_f64(c10, a1, b0);
                            c11 = vfmaq_f64(c11, a1, b1);
                            c12 = vfmaq_f64(c12, a1, b2);
                            c13 = vfmaq_f64(c13, a1, b3);
                            c20 = vfmaq_f64(c20, a2, b0);
                            c21 = vfmaq_f64(c21, a2, b1);
                            c22 = vfmaq_f64(c22, a2, b2);
                            c23 = vfmaq_f64(c23, a2, b3);
                            c30 = vfmaq_f64(c30, a3, b0);
                            c31 = vfmaq_f64(c31, a3, b1);
                            c32 = vfmaq_f64(c32, a3, b2);
                            c33 = vfmaq_f64(c33, a3, b3);
                            s_idx += 2;
                        }
                        c[0][0] = vaddvq_f64(c00);
                        c[0][1] = vaddvq_f64(c01);
                        c[0][2] = vaddvq_f64(c02);
                        c[0][3] = vaddvq_f64(c03);
                        c[1][0] = vaddvq_f64(c10);
                        c[1][1] = vaddvq_f64(c11);
                        c[1][2] = vaddvq_f64(c12);
                        c[1][3] = vaddvq_f64(c13);
                        c[2][0] = vaddvq_f64(c20);
                        c[2][1] = vaddvq_f64(c21);
                        c[2][2] = vaddvq_f64(c22);
                        c[2][3] = vaddvq_f64(c23);
                        c[3][0] = vaddvq_f64(c30);
                        c[3][1] = vaddvq_f64(c31);
                        c[3][2] = vaddvq_f64(c32);
                        c[3][3] = vaddvq_f64(c33);
                        if simd_len < tile_len {
                            let s = simd_len;
                            let a = [r_i0[s], r_i1[s], r_i2[s], r_i3[s]];
                            let bv = [r_k0[s], r_k1[s], r_k2[s], r_k3[s]];
                            for r in 0..4 {
                                for col in 0..4 {
                                    c[r][col] += a[r] * bv[col];
                                }
                            }
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        for s in 0..tile_len {
                            let a = [r_i0[s], r_i1[s], r_i2[s], r_i3[s]];
                            let bv = [r_k0[s], r_k1[s], r_k2[s], r_k3[s]];
                            for r in 0..4 {
                                for col in 0..4 {
                                    c[r][col] += a[r] * bv[col];
                                }
                            }
                        }
                    }

                    for r in 0..4 {
                        let base = row_offsets[i + r] + (k - (i + r) - 1);
                        out_upper[base] += c[r][0];
                        out_upper[base + 1] += c[r][1];
                        out_upper[base + 2] += c[r][2];
                        out_upper[base + 3] += c[r][3];
                    }
                    k += 4;
                }
                while k < b {
                    let rk = &a_f64[k * tile_len..(k + 1) * tile_len];
                    let mut s0 = 0.0_f64;
                    let mut s1 = 0.0_f64;
                    let mut s2 = 0.0_f64;
                    let mut s3 = 0.0_f64;
                    for s_idx in 0..tile_len {
                        let bk = rk[s_idx];
                        s0 += r_i0[s_idx] * bk;
                        s1 += r_i1[s_idx] * bk;
                        s2 += r_i2[s_idx] * bk;
                        s3 += r_i3[s_idx] * bk;
                    }
                    out_upper[row_offsets[i] + (k - i - 1)] += s0;
                    out_upper[row_offsets[i + 1] + (k - (i + 1) - 1)] += s1;
                    out_upper[row_offsets[i + 2] + (k - (i + 2) - 1)] += s2;
                    out_upper[row_offsets[i + 3] + (k - (i + 3) - 1)] += s3;
                    k += 1;
                }
                i += 4;
            }
            while i < b {
                let ri = &a_f64[i * tile_len..(i + 1) * tile_len];
                let base = row_offsets[i];
                for k in (i + 1)..b {
                    let rk = &a_f64[k * tile_len..(k + 1) * tile_len];
                    let mut s = 0.0_f64;
                    for s_idx in 0..tile_len {
                        s += ri[s_idx] * rk[s_idx];
                    }
                    out_upper[base + (k - i - 1)] += s;
                }
                i += 1;
            }
        }

        fn gram_block_neon_f64(
            packed: &[u8],
            bps: usize,
            row_start: usize,
            sub_len: usize,
            luts: &[[f32; 4]],
            n: usize,
            tile_n: usize,
            a_buf: &mut Vec<f64>,
            out_upper: &mut [f64],
        ) {
            out_upper.fill(0.0);
            let tile_cap = n.min(tile_n);
            a_buf.resize(sub_len * tile_cap, 0.0);
            let mut tile_start = 0usize;
            while tile_start < n {
                let tile_len = (n - tile_start).min(tile_n);
                decode_2bit_tile_f64(
                    packed,
                    bps,
                    row_start,
                    sub_len,
                    luts,
                    tile_start,
                    tile_len,
                    &mut a_buf[..sub_len * tile_len],
                );
                accumulate_upper_tri_f64_4x4(
                    &a_buf[..sub_len * tile_len],
                    sub_len,
                    tile_len,
                    out_upper,
                );
                tile_start += tile_len;
            }
        }

        // Kernel 3 (P1b): FP64 BLAS dsyrk (caller must hold BlasThreadGuard::enter(1)).
        fn gram_block_blas_dsyrk(
            packed: &[u8],
            bps: usize,
            row_start: usize,
            sub_len: usize,
            luts: &[[f32; 4]],
            n: usize,
            tile_n: usize,
            a_buf: &mut Vec<f64>,
            c_buf: &mut Vec<f64>,
            out_upper: &mut [f64],
        ) {
            if sub_len <= 1 {
                return;
            }
            let tile_cap = n.min(tile_n);
            a_buf.resize(sub_len * tile_cap, 0.0);
            c_buf.resize(sub_len * sub_len, 0.0);
            let mut tile_start = 0usize;
            while tile_start < n {
                let tile_len = (n - tile_start).min(tile_n);
                decode_2bit_tile_f64(
                    packed,
                    bps,
                    row_start,
                    sub_len,
                    luts,
                    tile_start,
                    tile_len,
                    &mut a_buf[..sub_len * tile_len],
                );
                let beta = if tile_start == 0 { 0.0 } else { 1.0 };
                unsafe {
                    cblas_dsyrk_dispatch(
                        CBLAS_COL_MAJOR,
                        CBLAS_UPPER,
                        CBLAS_TRANS,
                        sub_len as CblasInt,
                        tile_len as CblasInt,
                        1.0,
                        a_buf.as_ptr(),
                        tile_len as CblasInt,
                        beta,
                        c_buf.as_mut_ptr(),
                        sub_len as CblasInt,
                    );
                }
                tile_start += tile_len;
            }
            let mut dst = 0usize;
            for li in 0..sub_len {
                for lk in (li + 1)..sub_len {
                    out_upper[dst] = c_buf[lk * sub_len + li];
                    dst += 1;
                }
            }
        }

        // Kernel 4 (P2): Exact LUT-preserving 2-bit bitplane popcount Gram.
        fn build_byte_bitplane_lut() -> [(u8, u8, u8); 256] {
            let mut tbl = [(0u8, 0u8, 0u8); 256];
            for b in 0..256usize {
                let mut m1 = 0u8;
                let mut m2 = 0u8;
                let mut mm = 0u8;
                for lane in 0..4 {
                    match (b >> (lane << 1)) & 3 {
                        1 => mm |= 1u8 << lane,
                        2 => m1 |= 1u8 << lane,
                        3 => m2 |= 1u8 << lane,
                        _ => {}
                    }
                }
                tbl[b] = (m1, m2, mm);
            }
            tbl
        }

        fn gram_block_popcnt_2bit(
            packed: &[u8],
            bps: usize,
            row_start: usize,
            sub_len: usize,
            luts: &[[f32; 4]],
            n: usize,
            byte_lut: &[(u8, u8, u8); 256],
            is1_buf: &mut Vec<u64>,
            is2_buf: &mut Vec<u64>,
            a_fb: &mut Vec<f64>,
            c_fb: &mut Vec<f64>,
            out_upper: &mut [f64],
        ) {
            if sub_len <= 1 {
                return;
            }
            let n_words = n.div_ceil(64);
            let tail_bits = n & 63;
            let tail_mask = if tail_bits == 0 {
                u64::MAX
            } else {
                (1u64 << tail_bits) - 1
            };
            is1_buf.resize(sub_len * n_words, 0);
            is2_buf.resize(sub_len * n_words, 0);
            let mut c0 = [0.0_f64; 512];
            let mut d1 = [0.0_f64; 512];
            let mut d2 = [0.0_f64; 512];
            let mut sum_d = [0.0_f64; 512];
            assert!(sub_len <= 512);
            let mut any_missing = false;

            for li in 0..sub_len {
                let j = row_start + li;
                let row_bytes = &packed[j * bps..(j + 1) * bps];
                let lut = &luts[j];
                let v0 = lut[0] as f64;
                let vd1 = (lut[2] as f64) - v0;
                let vd2 = (lut[3] as f64) - v0;
                c0[li] = v0;
                d1[li] = vd1;
                d2[li] = vd2;
                let w1_slice = &mut is1_buf[li * n_words..(li + 1) * n_words];
                let w2_slice = &mut is2_buf[li * n_words..(li + 1) * n_words];
                let mut cnt1 = 0u32;
                let mut cnt2 = 0u32;
                let mut miss_acc = 0u64;
                for w in 0..n_words {
                    let b_start = w * 16;
                    let b_end = (b_start + 16).min(bps);
                    let mut w1 = 0u64;
                    let mut w2 = 0u64;
                    let mut wm = 0u64;
                    for (k, &byte) in row_bytes[b_start..b_end].iter().enumerate() {
                        let (m1, m2, mm) = byte_lut[byte as usize];
                        let sh = k * 4;
                        w1 |= (m1 as u64) << sh;
                        w2 |= (m2 as u64) << sh;
                        wm |= (mm as u64) << sh;
                    }
                    if w + 1 == n_words {
                        w1 &= tail_mask;
                        w2 &= tail_mask;
                        wm &= tail_mask;
                    }
                    w1_slice[w] = w1;
                    w2_slice[w] = w2;
                    cnt1 += w1.count_ones();
                    cnt2 += w2.count_ones();
                    miss_acc |= wm;
                }
                if miss_acc != 0 {
                    any_missing = true;
                    break;
                }
                sum_d[li] = vd1 * (cnt1 as f64) + vd2 * (cnt2 as f64);
            }

            if any_missing {
                gram_block_blas_dsyrk(
                    packed, bps, row_start, sub_len, luts, n, 2048, a_fb, c_fb, out_upper,
                );
                return;
            }

            let nf = n as f64;
            let mut dst = 0usize;
            for li in 0..sub_len {
                let a1 = &is1_buf[li * n_words..(li + 1) * n_words];
                let a2 = &is2_buf[li * n_words..(li + 1) * n_words];
                let c0i = c0[li];
                let d1i = d1[li];
                let d2i = d2[li];
                let sdi = sum_d[li];
                for lk in (li + 1)..sub_len {
                    let b1 = &is1_buf[lk * n_words..(lk + 1) * n_words];
                    let b2 = &is2_buf[lk * n_words..(lk + 1) * n_words];
                    let mut n11 = 0u32;
                    let mut n12 = 0u32;
                    let mut n21 = 0u32;
                    let mut n22 = 0u32;
                    for w in 0..n_words {
                        let x1 = a1[w];
                        let x2 = a2[w];
                        let y1 = b1[w];
                        let y2 = b2[w];
                        n11 += (x1 & y1).count_ones();
                        n12 += (x1 & y2).count_ones();
                        n21 += (x2 & y1).count_ones();
                        n22 += (x2 & y2).count_ones();
                    }
                    let c0k = c0[lk];
                    let d1k = d1[lk];
                    let d2k = d2[lk];
                    let sdk = sum_d[lk];
                    out_upper[dst] = nf * c0i * c0k
                        + c0i * sdk
                        + c0k * sdi
                        + (d1i * d1k) * (n11 as f64)
                        + (d1i * d2k) * (n12 as f64)
                        + (d2i * d1k) * (n21 as f64)
                        + (d2i * d2k) * (n22 as f64);
                    dst += 1;
                }
            }
        }

        // Generate n=10000, p=100000 fixture matching bayes.rs row_flip=false contract.
        let (n, p, repeats) = (10_000usize, 100_000usize, 3usize);
        let bps = n.div_ceil(4);
        let mut packed = vec![0u8; p * bps];
        let row_flip = vec![false; p];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        packed
            .par_chunks_mut(bps)
            .zip(row_mean.par_iter_mut().zip(row_inv_sd.par_iter_mut()))
            .enumerate()
            .for_each(|(j, (row_bytes, (mean_out, inv_sd_out)))| {
                let mut s = 2026u64.wrapping_add((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut sum = 0.0_f64;
                let mut sum2 = 0.0_f64;
                for b in 0..bps {
                    let mut byte = 0u8;
                    let base = b * 4;
                    let lim = (n - base).min(4);
                    for lane in 0..lim {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        let u = (s & 0xFFFF) as f64 / 65536.0;
                        let (code, dose) = if u < 0.49 {
                            (0u8, 0.0_f64)
                        } else if u < 0.91 {
                            (2u8, 1.0_f64)
                        } else {
                            (3u8, 2.0_f64)
                        };
                        byte |= code << (lane << 1);
                        sum += dose;
                        sum2 += dose * dose;
                    }
                    row_bytes[b] = byte;
                }
                let mean = sum / (n as f64);
                let var = (sum2 / (n as f64) - mean * mean).max(0.0);
                *mean_out = mean as f32;
                *inv_sd_out = if var > 1e-12 {
                    (1.0 / var.sqrt()) as f32
                } else {
                    0.0
                };
            });
        let luts: Vec<[f32; 4]> = (0..p)
            .map(|j| crate::bayes::bayes_2bit_value_lut(row_flip[j], row_mean[j], row_inv_sd[j]))
            .collect();
        let sample_idx: Vec<usize> = (0..n).collect();
        let byte_lut = build_byte_bitplane_lut();

        // Measure current init cost once for reference.
        let t_init = std::time::Instant::now();
        {
            let mut src = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend = PackedBayesBackend::new(
                &mut src,
                n,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &sample_idx,
                None,
                None,
            )
            .expect("backend");
            let spec = backend.fused_2bit_spec().expect("2bit spec");
            let (_x2_tmp, _mx_tmp) =
                compute_x2_mean_x_2bit(&mut backend, &spec, n, p).expect("init");
        }
        let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
        println!(
            "=== P1.3a-1 CPU Gram Precomputation Grid (n={n}, p={p}, repeats={repeats}, init={init_ms:.1}ms, RSS={:.1}MiB) ===",
            peak_rss_mib()
        );

        let pools: Vec<(usize, Arc<rayon::ThreadPool>)> = [1usize, 4, 8]
            .into_iter()
            .map(|t| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build()
                    .expect("build pool");
                (t, Arc::new(pool))
            })
            .collect();
        let get_pool = |t: usize| -> &Arc<rayon::ThreadPool> {
            &pools.iter().find(|(nt, _)| *nt == t).expect("pool").1
        };

        #[derive(Clone, Copy)]
        enum GramKernel {
            BaseF32,
            NeonF64,
            BlasDsyrk,
            Popcnt2Bit,
        }

        let run_gram = |kernel: GramKernel,
                        b_size: usize,
                        tile_n: usize,
                        threads: usize,
                        out_upper: &mut Vec<f64>|
         -> f64 {
            let num_blocks = p.div_ceil(b_size);
            let mut total_elems = 0usize;
            let mut block_lens = Vec::with_capacity(num_blocks);
            for blk in 0..num_blocks {
                let start = blk * b_size;
                let len = (p - start).min(b_size);
                block_lens.push(len);
                total_elems += upper_tri_len(len);
            }
            out_upper.resize(total_elems, 0.0);
            let mut slices: Vec<&mut [f64]> = Vec::with_capacity(num_blocks);
            let mut rest = out_upper.as_mut_slice();
            for &len in &block_lens {
                let (head, tail) = rest.split_at_mut(upper_tri_len(len));
                slices.push(head);
                rest = tail;
            }
            let pool = get_pool(threads);
            let _openblas_guard = matches!(kernel, GramKernel::BlasDsyrk | GramKernel::Popcnt2Bit)
                .then(|| OpenBlasThreadGuard::enter(1));
            let t0 = std::time::Instant::now();
            pool.install(|| match kernel {
                GramKernel::BaseF32 => {
                    slices.into_par_iter().enumerate().for_each_init(
                        Vec::<f32>::new,
                        |a_buf, (blk, dst)| {
                            let start = blk * b_size;
                            let len = block_lens[blk];
                            gram_block_base_f32(
                                &packed, bps, start, len, &luts, n, tile_n, a_buf, dst,
                            );
                        },
                    );
                }
                GramKernel::NeonF64 => {
                    slices.into_par_iter().enumerate().for_each_init(
                        Vec::<f64>::new,
                        |a_buf, (blk, dst)| {
                            let start = blk * b_size;
                            let len = block_lens[blk];
                            gram_block_neon_f64(
                                &packed, bps, start, len, &luts, n, tile_n, a_buf, dst,
                            );
                        },
                    );
                }
                GramKernel::BlasDsyrk => {
                    slices.into_par_iter().enumerate().for_each_init(
                        || {
                            (
                                Vec::<f64>::new(),
                                Vec::<f64>::new(),
                                AccelerateWorkerThreadGuard::enter_single_threaded(),
                            )
                        },
                        |(a_buf, c_buf, _accel_guard), (blk, dst)| {
                            let start = blk * b_size;
                            let len = block_lens[blk];
                            gram_block_blas_dsyrk(
                                &packed, bps, start, len, &luts, n, tile_n, a_buf, c_buf, dst,
                            );
                        },
                    );
                }
                GramKernel::Popcnt2Bit => {
                    slices.into_par_iter().enumerate().for_each_init(
                        || {
                            (
                                Vec::<u64>::new(),
                                Vec::<u64>::new(),
                                Vec::<f64>::new(),
                                Vec::<f64>::new(),
                                AccelerateWorkerThreadGuard::enter_single_threaded(),
                            )
                        },
                        |(is1, is2, a_fb, c_fb, _accel_guard), (blk, dst)| {
                            let start = blk * b_size;
                            let len = block_lens[blk];
                            gram_block_popcnt_2bit(
                                &packed, bps, start, len, &luts, n, &byte_lut, is1, is2, a_fb,
                                c_fb, dst,
                            );
                        },
                    );
                }
            });
            t0.elapsed().as_secs_f64() * 1e3
        };

        for &b_size in &[64usize, 128, 256] {
            let mut ref_upper = Vec::new();
            let _ = run_gram(GramKernel::BaseF32, b_size, 2048, 8, &mut ref_upper);
            let total_pairs = ref_upper.len() as f64;
            let total_gflops = total_pairs * 2.0 * (n as f64) / 1e9;
            println!(
                "\n--- B={b_size} (upper_elems={}, work={total_gflops:.2} GFLOP) ---",
                ref_upper.len()
            );
            let mut buf = Vec::new();
            let mut bench = |label: &str, kernel: GramKernel, tile_n: usize, threads: usize| {
                let mut times = Vec::with_capacity(repeats);
                for _ in 0..repeats {
                    times.push(run_gram(kernel, b_size, tile_n, threads, &mut buf));
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let med_ms = times[repeats / 2];
                let min_ms = times[0];
                let gflops = total_gflops / (med_ms / 1e3);
                let (max_abs, max_rel) = max_abs_and_rel_err(&ref_upper, &buf);
                let gram_buf_mib =
                    (buf.capacity() * std::mem::size_of::<f64>()) as f64 / (1024.0 * 1024.0);
                let per_worker_scratch_bytes = match kernel {
                    GramKernel::BaseF32 => b_size * n.min(tile_n) * std::mem::size_of::<f32>(),
                    GramKernel::NeonF64 => b_size * n.min(tile_n) * std::mem::size_of::<f64>(),
                    GramKernel::BlasDsyrk => {
                        (b_size * n.min(tile_n) + b_size * b_size) * std::mem::size_of::<f64>()
                    }
                    GramKernel::Popcnt2Bit => {
                        2 * b_size * n.div_ceil(64) * std::mem::size_of::<u64>()
                    }
                };
                let estimated_scratch_mib =
                    (threads * per_worker_scratch_bytes) as f64 / (1024.0 * 1024.0);
                let rate_unit = match kernel {
                    GramKernel::Popcnt2Bit => "equiv_GFLOPS",
                    _ => "GFLOPS      ",
                };
                println!(
                    "{label:<22} | T={threads} tile={tile_n:5} | med={med_ms:7.1}ms min={min_ms:7.1}ms | {gflops:6.1} {rate_unit} | abs={max_abs:.2e} rel={max_rel:.2e} | gram_buf={gram_buf_mib:5.1}MiB estimated_scratch_mib={estimated_scratch_mib:5.2}MiB proc_peak_rss={:5.1}MiB",
                    peak_rss_mib()
                );
                assert!(
                    max_abs < 1e-9 && max_rel < 1e-9,
                    "{label} B={b_size} tile={tile_n} T={threads}: abs={max_abs:.3e} rel={max_rel:.3e}"
                );
            };

            // P0: baseline TILE_N grid at T=8 (+ T=1,4 for primary B=128).
            for &tile_n in &[256usize, 512, 1024, 2048] {
                bench("P0_base_f32_1x4", GramKernel::BaseF32, tile_n, 8);
            }
            if b_size == 128 {
                for &tile_n in &[256usize, 512, 1024, 2048] {
                    bench("P0_base_f32_1x4", GramKernel::BaseF32, tile_n, 4);
                }
                bench("P0_base_f32_1x4", GramKernel::BaseF32, 512, 1);
                bench("P0_base_f32_1x4", GramKernel::BaseF32, 2048, 1);
            }

            // P1a: FP64 NEON 4x4 register-blocked kernel.
            for &tile_n in &[256usize, 512, 1024] {
                bench("P1a_neon_f64_4x4", GramKernel::NeonF64, tile_n, 8);
            }
            if b_size == 128 {
                bench("P1a_neon_f64_4x4", GramKernel::NeonF64, 512, 4);
                bench("P1a_neon_f64_4x4", GramKernel::NeonF64, 512, 1);
            }

            // P1b: BLAS dsyrk (single-threaded BLAS inside Rayon).
            for &tile_n in &[512usize, 1024, 2048, 10_000] {
                bench("P1b_blas_dsyrk", GramKernel::BlasDsyrk, tile_n, 8);
            }
            if b_size == 128 {
                bench("P1b_blas_dsyrk", GramKernel::BlasDsyrk, 1024, 4);
                bench("P1b_blas_dsyrk", GramKernel::BlasDsyrk, 10_000, 4);
                bench("P1b_blas_dsyrk", GramKernel::BlasDsyrk, 1024, 1);
                bench("P1b_blas_dsyrk", GramKernel::BlasDsyrk, 10_000, 1);
            }

            // P2: Exact 2-bit popcount bitplane Gram.
            for &threads in &[1usize, 4, 8] {
                bench("P2_popcnt_2bit", GramKernel::Popcnt2Bit, n, threads);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Test 23 (P1.3a-1): Production Gram kernel edge-case parity against P0 ref
    // -------------------------------------------------------------------------
    #[test]
    fn test_23_p13a1_gram_kernel_edge_case_parity() {
        let _openblas_guard = OpenBlasThreadGuard::enter(1);
        let _accel_guard = AccelerateWorkerThreadGuard::enter_single_threaded();

        // Helper: compute exact reference upper-triangular Gram from decoded f32 rows.
        fn ref_upper_gram(decoded: &[f32], n: usize, indices: &[usize]) -> Vec<f64> {
            let b = indices.len();
            let mut out = vec![0.0_f64; upper_tri_len(b)];
            let rows: Vec<&[f32]> = indices
                .iter()
                .map(|&j| &decoded[j * n..(j + 1) * n])
                .collect();
            accumulate_upper_tri_gram_tile_f32(&rows, n, &mut out);
            out
        }

        fn assert_gram_parity(label: &str, got: &[f64], expected: &[f64], tol: f64) {
            assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
            let mut max_abs = 0.0_f64;
            for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    g.is_finite() && e.is_finite(),
                    "{label}: non-finite at idx {idx}: got={g}, exp={e}"
                );
                max_abs = max_abs.max((g - e).abs());
            }
            assert!(
                max_abs < tol,
                "{label}: max_abs={max_abs:.3e} >= tol={tol:.3e}"
            );
        }

        // Case A: n = 131 (non-multiple of 4 & 64), n = 64 (exact 64-bit word boundary),
        // and n = 1283 (> BLOCK_GRAM_TILE_N = 1024 to exercise multi-tile dsyrk beta=0/1).
        for &(n_total, with_missing) in &[
            (131usize, false),
            (131usize, true),
            (64usize, false),
            (1283usize, false),
            (1283usize, true),
        ] {
            let p = 19usize;
            let bps = n_total.div_ceil(4);
            let mut rng = StdRng::seed_from_u64(2300 + n_total as u64 + (with_missing as u64) * 97);
            let mut packed = vec![0u8; p * bps];
            let row_flip: Vec<bool> = (0..p).map(|j| j % 3 == 1).collect();
            let mut row_mean = vec![0.0_f32; p];
            let mut row_inv_sd = vec![0.0_f32; p];
            let mut luts = Vec::with_capacity(p);
            let mut decoded = vec![0.0_f32; p * n_total];

            for j in 0..p {
                let mut raw = Vec::with_capacity(n_total);
                for i in 0..n_total {
                    let code: u8 = if with_missing && (i + j) % 23 == 0 {
                        1 // PLINK missing
                    } else {
                        match rng.random::<u8>() % 3 {
                            0 => 0,
                            1 => 2,
                            _ => 3,
                        }
                    };
                    packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                    let dose = match (code, row_flip[j]) {
                        (0, false) => Some(0.0_f64),
                        (0, true) => Some(2.0_f64),
                        (2, _) => Some(1.0_f64),
                        (3, false) => Some(2.0_f64),
                        (3, true) => Some(0.0_f64),
                        _ => None,
                    };
                    if let Some(v) = dose {
                        raw.push(v);
                    }
                }
                // Deliberately inject non-zero garbage padding bits (including 0b01 missing
                // and 0b11 hom-alt) into unused trailing 2-bit slots of the last byte.
                let rem = n_total & 3;
                if rem != 0 {
                    let last_byte = &mut packed[j * bps + (bps - 1)];
                    for pad_lane in rem..4 {
                        let garbage: u8 = if (j + pad_lane) % 2 == 0 { 1 } else { 3 };
                        *last_byte |= garbage << (pad_lane << 1);
                    }
                }
                let mean = raw.iter().sum::<f64>() / (raw.len().max(1) as f64);
                let var = raw.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_total as f64);
                row_mean[j] = mean as f32;
                row_inv_sd[j] = if var > 1e-12 {
                    (1.0 / var.sqrt()) as f32
                } else {
                    0.0
                };
                let lut =
                    crate::bayes::bayes_2bit_value_lut(row_flip[j], row_mean[j], row_inv_sd[j]);
                luts.push(lut);
                for i in 0..n_total {
                    let code = ((packed[j * bps + (i >> 2)] >> ((i & 3) << 1)) & 3) as usize;
                    decoded[j * n_total + i] = lut[code];
                }
            }

            let luts_f64_full = Bayes2BitDirectSpec::luts_to_f64(&luts);
            let spec_full = Bayes2BitDirectSpec {
                n_samples_total: n_total,
                padded_n: bps * 4,
                full_sample_fast: true,
                sample_indices: (0..n_total).collect(),
                non_train_indices: (n_total..bps * 4).collect(),
                train_mask: Vec::new(),
                luts: luts.clone(),
                luts_f64: luts_f64_full,
                unique_subset_even_mask: Vec::new(),
            };
            let seq_idx: Vec<usize> = (0..p).collect();
            let expected_full = ref_upper_gram(&decoded, n_total, &seq_idx);

            let mut scratch = GramBlockScratch::default();
            let mut got_packed = vec![0.0_f64; upper_tri_len(p)];
            let used_full = compute_upper_tri_gram_from_packed_2bit(
                &packed,
                bps,
                0,
                0,
                p,
                &spec_full,
                n_total,
                &mut scratch,
                &mut got_packed,
            );
            assert_eq!(
                used_full,
                if with_missing {
                    PackedGramKernelUsed::DsyrkMissing
                } else {
                    PackedGramKernelUsed::Popcount
                },
                "unexpected packed kernel for n={n_total}, miss={with_missing}"
            );
            assert_gram_parity(
                &format!("packed_2bit(n={n_total},miss={with_missing})"),
                &got_packed,
                &expected_full,
                1e-10,
            );

            let mut got_block_f32 = vec![0.0_f64; upper_tri_len(p)];
            compute_upper_tri_gram_from_block_f32(
                &decoded,
                n_total,
                0,
                p,
                &mut scratch,
                &mut got_block_f32,
            );
            assert_gram_parity(
                &format!("block_f32(n={n_total},miss={with_missing})"),
                &got_block_f32,
                &expected_full,
                1e-10,
            );

            // Permuted dense indices parity.
            let perm_idx: Vec<usize> = (0..p).rev().collect();
            let expected_perm = ref_upper_gram(&decoded, n_total, &perm_idx);
            let mut got_dense = vec![0.0_f64; upper_tri_len(p)];
            compute_upper_tri_gram_from_dense_rows(
                &decoded,
                n_total,
                &perm_idx,
                &mut scratch,
                &mut got_dense,
            );
            assert_gram_parity(
                &format!("dense_perm(n={n_total},miss={with_missing})"),
                &got_dense,
                &expected_perm,
                1e-10,
            );

            // Sample-subsetted path (`full_sample_fast = false`, exercises dsyrk subset).
            let sub_samples: Vec<usize> = (0..n_total).step_by(2).collect();
            let n_sub = sub_samples.len();
            let mut decoded_sub = vec![0.0_f32; p * n_sub];
            for j in 0..p {
                for (si, &orig_i) in sub_samples.iter().enumerate() {
                    decoded_sub[j * n_sub + si] = decoded[j * n_total + orig_i];
                }
            }
            let luts_f64_sub = Bayes2BitDirectSpec::luts_to_f64(&luts);
            let unique_mask_sub =
                Bayes2BitDirectSpec::build_unique_subset_even_mask(n_total, false, &sub_samples);
            let spec_sub = Bayes2BitDirectSpec {
                n_samples_total: n_total,
                padded_n: bps * 4,
                full_sample_fast: false,
                sample_indices: sub_samples,
                non_train_indices: Vec::new(),
                train_mask: Vec::new(),
                luts,
                luts_f64: luts_f64_sub,
                unique_subset_even_mask: unique_mask_sub,
            };
            let expected_sub = ref_upper_gram(&decoded_sub, n_sub, &seq_idx);
            let mut got_sub = vec![0.0_f64; upper_tri_len(p)];
            let used_sub = compute_upper_tri_gram_from_packed_2bit(
                &packed,
                bps,
                0,
                0,
                p,
                &spec_sub,
                n_sub,
                &mut scratch,
                &mut got_sub,
            );
            assert_eq!(
                used_sub,
                PackedGramKernelUsed::DsyrkSubset,
                "expected DsyrkSubset for subsetted packed Gram"
            );
            assert_gram_parity(
                &format!("packed_subset(n={n_total}->{n_sub},miss={with_missing})"),
                &got_sub,
                &expected_sub,
                1e-10,
            );
        }
    }

    // -------------------------------------------------------------------------
    // Test 24 (P1.3a-1): Rayon worker BLAS single-thread isolation & diagnostics
    // -------------------------------------------------------------------------
    #[test]
    fn test_24_p13a1_blas_worker_thread_isolation_and_diagnostics() {
        use crate::blas::accelerate_blas_raw_threading_mode;

        // 1. Verify AccelerateWorkerThreadGuard sets TLS single-threaded mode (1)
        //    inside every Rayon worker thread and restores the pre-guard mode on drop.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .expect("build 8-thread Rayon pool");
        let observed: Vec<(Option<u32>, Option<u32>, Option<u32>)> = pool.install(|| {
            (0..64usize)
                .into_par_iter()
                .map(|_| {
                    let before = accelerate_blas_raw_threading_mode();
                    let during = {
                        let _guard = AccelerateWorkerThreadGuard::enter_single_threaded();
                        accelerate_blas_raw_threading_mode()
                    };
                    let after = accelerate_blas_raw_threading_mode();
                    (before, during, after)
                })
                .collect()
        });
        for (idx, (before, during, after)) in observed.iter().enumerate() {
            if before.is_some() {
                assert_eq!(
                    *during,
                    Some(1),
                    "worker task {idx} did not enter Accelerate single-threaded mode"
                );
                assert_eq!(
                    *after, *before,
                    "worker task {idx} did not restore Accelerate threading mode after drop"
                );
            }
        }

        // Verify every single worker thread (0..8) via pool.broadcast().
        let broadcast_results: Vec<(usize, Option<u32>, Option<u32>, Option<u32>)> = pool
            .broadcast(|ctx| {
                let tid = ctx.index();
                let before = accelerate_blas_raw_threading_mode();
                let during = {
                    let _guard = AccelerateWorkerThreadGuard::enter_single_threaded();
                    accelerate_blas_raw_threading_mode()
                };
                let after = accelerate_blas_raw_threading_mode();
                (tid, before, during, after)
            });
        assert_eq!(broadcast_results.len(), 8);
        for (tid, before, during, after) in broadcast_results {
            if before.is_some() {
                assert_eq!(
                    during,
                    Some(1),
                    "broadcast worker {tid} did not enter Accelerate single-threaded mode"
                );
                assert_eq!(
                    after, before,
                    "broadcast worker {tid} did not restore Accelerate threading mode after drop"
                );
            }
        }

        // Also verify for_each_init pattern used by build_block_gram_cache_with_limit.
        let in_init_modes: Vec<Option<u32>> = pool.install(|| {
            let modes = std::sync::Mutex::new(Vec::with_capacity(64));
            (0..64usize).into_par_iter().for_each_init(
                AccelerateWorkerThreadGuard::enter_single_threaded,
                |_guard, _| {
                    modes
                        .lock()
                        .unwrap()
                        .push(accelerate_blas_raw_threading_mode());
                },
            );
            modes.into_inner().unwrap()
        });
        if accelerate_blas_raw_threading_mode().is_some() {
            assert_eq!(in_init_modes.len(), 64);
            assert!(in_init_modes.iter().all(|m| *m == Some(1)));
        }

        // 2. Verify build_block_gram_cache_with_limit diagnostic counters for:
        //    (a) 0% missing -> all popcount,
        //    (b) missing in block 1 only -> split popcount + dsyrk_missing,
        //    (c) subsetted samples -> all dsyrk_subset.
        let n = 128usize;
        let p = 64usize; // 4 blocks of B=16
        let b_size = 16usize;
        let bps = n.div_ceil(4);
        let mut rng = StdRng::seed_from_u64(2401);
        let mut packed_clean = vec![0u8; p * bps];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        let row_flip = vec![false; p];
        let mut luts = Vec::with_capacity(p);
        for j in 0..p {
            let mut sum = 0.0_f64;
            let mut sq = 0.0_f64;
            for i in 0..n {
                let (code, dose) = match rng.random::<u8>() % 3 {
                    0 => (0u8, 0.0_f64),
                    1 => (2u8, 1.0_f64),
                    _ => (3u8, 2.0_f64),
                };
                packed_clean[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                sum += dose;
                sq += dose * dose;
            }
            let mean = sum / (n as f64);
            let var = (sq / (n as f64) - mean * mean).max(0.0);
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
            luts.push(crate::bayes::bayes_2bit_value_lut(
                false,
                row_mean[j],
                row_inv_sd[j],
            ));
        }

        let luts_f64_full = Bayes2BitDirectSpec::luts_to_f64(&luts);
        let spec_full = Bayes2BitDirectSpec {
            n_samples_total: n,
            padded_n: bps * 4,
            full_sample_fast: true,
            sample_indices: (0..n).collect(),
            non_train_indices: Vec::new(),
            train_mask: Vec::new(),
            luts: luts.clone(),
            luts_f64: luts_f64_full,
            unique_subset_even_mask: Vec::new(),
        };
        let all_samples: Vec<usize> = (0..n).collect();
        let pool_arc = Arc::new(pool);
        let mut src_clean = BayesPackedSource::Resident {
            packed_flat: &packed_clean,
            bytes_per_snp: bps,
        };
        let mut backend_clean = PackedBayesBackend::new(
            &mut src_clean,
            n,
            p,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            &all_samples,
            Some(p),
            Some(&pool_arc),
        )
        .expect("build clean backend");
        let cache_clean = build_block_gram_cache_with_limit(
            &mut backend_clean,
            None,
            None,
            Some(&spec_full),
            b_size,
            64 * 1024 * 1024,
        )
        .expect("clean gram")
        .expect("clean gram cache");
        assert_eq!(cache_clean.gram_popcount_blocks, 4);
        assert_eq!(cache_clean.gram_dsyrk_missing_blocks, 0);
        assert_eq!(cache_clean.gram_dsyrk_subset_blocks, 0);
        assert_eq!(cache_clean.gram_dsyrk_large_n_blocks, 0);

        // Inject a single missing genotype (0b01) into block 1 (SNP j=20, sample i=7).
        let mut packed_miss = packed_clean.clone();
        let byte_idx = 20 * bps + (7 >> 2);
        let shift = (7 & 3) << 1;
        packed_miss[byte_idx] = (packed_miss[byte_idx] & !(3u8 << shift)) | (1u8 << shift);
        let mut src_miss = BayesPackedSource::Resident {
            packed_flat: &packed_miss,
            bytes_per_snp: bps,
        };
        let mut backend_miss = PackedBayesBackend::new(
            &mut src_miss,
            n,
            p,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            &all_samples,
            Some(p),
            None,
        )
        .expect("build miss backend");
        let cache_miss = build_block_gram_cache_with_limit(
            &mut backend_miss,
            None,
            None,
            Some(&spec_full),
            b_size,
            64 * 1024 * 1024,
        )
        .expect("miss gram")
        .expect("miss gram cache");
        assert_eq!(cache_miss.gram_popcount_blocks, 3);
        assert_eq!(cache_miss.gram_dsyrk_missing_blocks, 1);
        assert_eq!(cache_miss.gram_dsyrk_subset_blocks, 0);
        assert_eq!(cache_miss.gram_dsyrk_large_n_blocks, 0);

        // Subsetted samples -> all blocks must count as dsyrk_subset.
        let sub_samples: Vec<usize> = (0..n).step_by(2).collect();
        let luts_f64_sub = Bayes2BitDirectSpec::luts_to_f64(&luts);
        let unique_mask_sub =
            Bayes2BitDirectSpec::build_unique_subset_even_mask(n, false, &sub_samples);
        let spec_sub = Bayes2BitDirectSpec {
            n_samples_total: n,
            padded_n: bps * 4,
            full_sample_fast: false,
            sample_indices: sub_samples.clone(),
            non_train_indices: Vec::new(),
            train_mask: Vec::new(),
            luts,
            luts_f64: luts_f64_sub,
            unique_subset_even_mask: unique_mask_sub,
        };
        let mut src_sub = BayesPackedSource::Resident {
            packed_flat: &packed_clean,
            bytes_per_snp: bps,
        };
        let mut backend_sub = PackedBayesBackend::new(
            &mut src_sub,
            n,
            p,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            &sub_samples,
            Some(p),
            None,
        )
        .expect("build sub backend");
        let cache_sub = build_block_gram_cache_with_limit(
            &mut backend_sub,
            None,
            None,
            Some(&spec_sub),
            b_size,
            64 * 1024 * 1024,
        )
        .expect("sub gram")
        .expect("sub gram cache");
        assert_eq!(cache_sub.gram_popcount_blocks, 0);
        assert_eq!(cache_sub.gram_dsyrk_missing_blocks, 0);
        assert_eq!(cache_sub.gram_dsyrk_subset_blocks, 4);
        assert_eq!(cache_sub.gram_dsyrk_large_n_blocks, 0);
    }

    // -------------------------------------------------------------------------
    // Test 25 (P1.3a-1): Missingness-rate fallback benchmark (n=10000, p=100000)
    // -------------------------------------------------------------------------
    #[test]
    #[ignore = "P1.3a-1 Gram missingness fallback benchmark (n=10000, p=100000, B=128, T=8); run with --release -- --ignored --nocapture"]
    fn test_25_p13a1_gram_missingness_benchmark() {
        let n = 10_000usize;
        let p = 100_000usize;
        let b_size = 128usize;
        let threads = 8usize;
        let repeats = 3usize;
        let bps = n.div_ceil(4);
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("build 8-thread pool"),
        );

        // Generate base 0%-missing packed genotype matrix.
        let mut rng = StdRng::seed_from_u64(2026_1302);
        let mut base_packed = vec![0u8; p * bps];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        let row_flip = vec![false; p];
        let mut luts = Vec::with_capacity(p);
        for j in 0..p {
            let maf = 0.05 + 0.40 * ((j % 97) as f64 / 96.0);
            let p0 = (1.0 - maf) * (1.0 - maf);
            let p1 = p0 + 2.0 * maf * (1.0 - maf);
            let mut sum = 0.0_f64;
            let mut sq = 0.0_f64;
            for i in 0..n {
                let u: f64 = rng.random();
                let (code, dose) = if u < p0 {
                    (0u8, 0.0_f64)
                } else if u < p1 {
                    (2u8, 1.0_f64)
                } else {
                    (3u8, 2.0_f64)
                };
                base_packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                sum += dose;
                sq += dose * dose;
            }
            let mean = sum / (n as f64);
            let var = (sq / (n as f64) - mean * mean).max(0.0);
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
            luts.push(crate::bayes::bayes_2bit_value_lut(
                false,
                row_mean[j],
                row_inv_sd[j],
            ));
        }

        let total_blocks = p.div_ceil(b_size);
        let mut total_pairs = 0usize;
        for blk in 0..total_blocks {
            let len = (p - blk * b_size).min(b_size);
            total_pairs += upper_tri_len(len);
        }
        let total_gflops = (total_pairs as f64) * 2.0 * (n as f64) / 1e9;
        println!(
            "\n=== P1.3a-1 Gram Missingness Fallback Benchmark (n={n}, p={p}, B={b_size}, T={threads}, blocks={total_blocks}) ==="
        );

        for &(rate, label) in &[
            (0.0_f64, "0%"),
            (1e-6_f64, "0.0001%"),
            (1e-5_f64, "0.001%"),
            (1e-4_f64, "0.01%"),
            (1e-2_f64, "1%"),
        ] {
            let mut packed = base_packed.clone();
            if rate > 0.0 {
                let mut mrng = StdRng::seed_from_u64(9001 + (rate * 1e9) as u64);
                let n_missing = ((n as f64) * (p as f64) * rate).round() as usize;
                for _ in 0..n_missing {
                    let j = (mrng.random::<u64>() as usize) % p;
                    let i = (mrng.random::<u64>() as usize) % n;
                    let idx = j * bps + (i >> 2);
                    let sh = (i & 3) << 1;
                    packed[idx] = (packed[idx] & !(3u8 << sh)) | (1u8 << sh);
                }
            }
            let luts_f64 = Bayes2BitDirectSpec::luts_to_f64(&luts);
            let spec = Bayes2BitDirectSpec {
                n_samples_total: n,
                padded_n: bps * 4,
                full_sample_fast: true,
                sample_indices: (0..n).collect(),
                non_train_indices: Vec::new(),
                train_mask: Vec::new(),
                luts: luts.clone(),
                luts_f64,
                unique_subset_even_mask: Vec::new(),
            };
            let mut times = Vec::with_capacity(repeats);
            let mut last_pop = 0usize;
            let mut last_miss = 0usize;
            let mut last_sub = 0usize;
            let mut last_lgn = 0usize;
            let mut last_mib = 0.0_f64;
            let all_samples: Vec<usize> = (0..n).collect();
            for _ in 0..repeats {
                let mut src = BayesPackedSource::Resident {
                    packed_flat: &packed,
                    bytes_per_snp: bps,
                };
                let mut backend = PackedBayesBackend::new(
                    &mut src,
                    n,
                    p,
                    &row_flip,
                    &row_mean,
                    &row_inv_sd,
                    None,
                    &all_samples,
                    Some(4096),
                    Some(&pool),
                )
                .expect("build backend");
                let t0 = std::time::Instant::now();
                let cache = build_block_gram_cache_with_limit(
                    &mut backend,
                    None,
                    None,
                    Some(&spec),
                    b_size,
                    256 * 1024 * 1024,
                )
                .expect("build gram")
                .expect("gram cache");
                times.push(t0.elapsed().as_secs_f64() * 1e3);
                last_pop = cache.gram_popcount_blocks;
                last_miss = cache.gram_dsyrk_missing_blocks;
                last_sub = cache.gram_dsyrk_subset_blocks;
                last_lgn = cache.gram_dsyrk_large_n_blocks;
                last_mib = (cache.bytes as f64) / (1024.0 * 1024.0);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let med_ms = times[repeats / 2];
            let min_ms = times[0];
            let equiv_gflops = total_gflops / (med_ms / 1e3);
            assert_eq!(last_sub, 0);
            assert_eq!(last_lgn, 0);
            assert_eq!(last_pop + last_miss, total_blocks);
            println!(
                "miss={label:<8} | med={med_ms:6.1}ms min={min_ms:6.1}ms | {equiv_gflops:6.1} equiv_GFLOPS | popcnt={last_pop:3}/{total_blocks} ({:5.1}%) miss_dsyrk={last_miss:3} | gram_buf={last_mib:5.2}MiB",
                100.0 * (last_pop as f64) / (total_blocks as f64),
            );
        }
    }

    // -------------------------------------------------------------------------
    // Test 26 (P1.3a-2a): compute_x2_mean_x_2bit exact parity across all edge cases
    // -------------------------------------------------------------------------
    #[test]
    fn test_26_p13a2a_init_2bit_edge_case_parity() {
        use crate::bayes::{
            compute_x2_mean_x_2bit_serial_ref, count_c023_lut256, count_c023_neon,
            count_c023_u64_popcnt,
        };

        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .expect("build 4-thread pool"),
        );

        // Cover <1 byte, exact byte, <8 bytes, exact u64, <16 bytes, exact NEON vector,
        // non-multiple boundaries, and >63*16=1008 bytes (multiple NEON u8-acc flushes).
        for &(n_total, p) in &[
            (1usize, 5usize),
            (3, 7),
            (4, 9),
            (7, 11),
            (15, 13),
            (16, 15),
            (17, 17),
            (63, 40),
            (64, 40),
            (65, 40),
            (131, 64),
            (1025, 96),
            (4099, 96),
        ] {
            let bps = n_total.div_ceil(4);
            let mut rng = StdRng::seed_from_u64(2600 + (n_total as u64) * 31 + p as u64);
            let mut packed = vec![0u8; p * bps];
            let row_flip: Vec<bool> = (0..p).map(|j| j % 2 == 1).collect();
            let mut row_mean = vec![0.0_f32; p];
            let mut row_inv_sd = vec![0.0_f32; p];
            let mut luts = Vec::with_capacity(p);

            for j in 0..p {
                let mut raw = Vec::with_capacity(n_total);
                for i in 0..n_total {
                    let code: u8 = if (i + j) % 19 == 0 {
                        1 // PLINK missing
                    } else {
                        match rng.random::<u8>() % 3 {
                            0 => 0,
                            1 => 2,
                            _ => 3,
                        }
                    };
                    packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                    let dose = match (code, row_flip[j]) {
                        (0, false) => Some(0.0_f64),
                        (0, true) => Some(2.0_f64),
                        (2, _) => Some(1.0_f64),
                        (3, false) => Some(2.0_f64),
                        (3, true) => Some(0.0_f64),
                        _ => None,
                    };
                    if let Some(v) = dose {
                        raw.push(v);
                    }
                }
                // Inject non-zero garbage padding bits into unused high lanes of last byte.
                let rem = n_total & 3;
                if rem != 0 {
                    let last = &mut packed[j * bps + (bps - 1)];
                    for pad_lane in rem..4 {
                        let garbage: u8 = ((j + pad_lane) % 3 + 1) as u8; // 1, 2, or 3
                        *last |= garbage << (pad_lane << 1);
                    }
                }
                let mean = raw.iter().sum::<f64>() / (raw.len().max(1) as f64);
                let var = raw.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_total as f64);
                row_mean[j] = mean as f32;
                row_inv_sd[j] = if var > 1e-12 {
                    (1.0 / var.sqrt()) as f32
                } else {
                    0.0
                };
                luts.push(crate::bayes::bayes_2bit_value_lut(
                    row_flip[j],
                    row_mean[j],
                    row_inv_sd[j],
                ));

                // Direct row-level equality across LUT256, U64Popcnt, and NEON.
                let row = &packed[j * bps..(j + 1) * bps];
                let full_bytes = n_total / 4;
                let k_lut = count_c023_lut256(row, full_bytes, n_total);
                let k_u64 = count_c023_u64_popcnt(row, full_bytes, n_total);
                let k_neon = count_c023_neon(row, full_bytes, n_total);
                assert_eq!(
                    k_lut, k_u64,
                    "lut256 vs u64_popcnt mismatch at n={n_total}, j={j}"
                );
                assert_eq!(
                    k_lut, k_neon,
                    "lut256 vs neon mismatch at n={n_total}, j={j}"
                );
            }

            // (a) Full-sample fast path (bit-for-bit exact vs serial ref).
            let all_samples: Vec<usize> = (0..n_total).collect();
            let luts_f64_full = Bayes2BitDirectSpec::luts_to_f64(&luts);
            let spec_full = Bayes2BitDirectSpec {
                n_samples_total: n_total,
                padded_n: bps * 4,
                full_sample_fast: true,
                sample_indices: all_samples.clone(),
                non_train_indices: (n_total..bps * 4).collect(),
                train_mask: Vec::new(),
                luts: luts.clone(),
                luts_f64: luts_f64_full,
                unique_subset_even_mask: Vec::new(),
            };
            let mut src1 = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend_ref = PackedBayesBackend::new(
                &mut src1,
                n_total,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &all_samples,
                Some(p),
                Some(&pool),
            )
            .expect("ref backend");
            let (ref_x2, ref_mean) =
                compute_x2_mean_x_2bit_serial_ref(&mut backend_ref, &spec_full, n_total, p)
                    .expect("serial ref");
            let (got_x2, got_mean) =
                compute_x2_mean_x_2bit(&mut backend_ref, &spec_full, n_total, p)
                    .expect("fast full");
            assert_eq!(got_x2, ref_x2, "full x2 mismatch at n={n_total}, p={p}");
            assert_eq!(
                got_mean, ref_mean,
                "full mean_x mismatch at n={n_total}, p={p}"
            );

            // (b) Subset + reversed + duplicate sample indices (multiplicity 2x/3x).
            let mut dup_samples: Vec<usize> = (0..n_total).step_by(2).rev().collect();
            dup_samples.push(0);
            dup_samples.push(0);
            if n_total > 1 {
                dup_samples.push(n_total - 1);
                dup_samples.push(n_total - 1);
            }
            let n_sub = dup_samples.len();
            let luts_f64_sub = Bayes2BitDirectSpec::luts_to_f64(&luts);
            let unique_mask_sub =
                Bayes2BitDirectSpec::build_unique_subset_even_mask(n_total, false, &dup_samples);
            let spec_sub = Bayes2BitDirectSpec {
                n_samples_total: n_total,
                padded_n: bps * 4,
                full_sample_fast: false,
                sample_indices: dup_samples.clone(),
                non_train_indices: Vec::new(),
                train_mask: Vec::new(),
                luts,
                luts_f64: luts_f64_sub,
                unique_subset_even_mask: unique_mask_sub,
            };
            let mut src2 = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend_sub = PackedBayesBackend::new(
                &mut src2,
                n_total,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &dup_samples,
                Some(p),
                Some(&pool),
            )
            .expect("sub backend");
            let (ref_sub_x2, ref_sub_mean) =
                compute_x2_mean_x_2bit_serial_ref(&mut backend_sub, &spec_sub, n_sub, p)
                    .expect("serial sub ref");
            let (got_sub_x2, got_sub_mean) =
                compute_x2_mean_x_2bit(&mut backend_sub, &spec_sub, n_sub, p).expect("fast sub");
            assert_eq!(
                got_sub_x2, ref_sub_x2,
                "subset+dup x2 mismatch at n={n_total}, n_sub={n_sub}"
            );
            assert_eq!(
                got_sub_mean, ref_sub_mean,
                "subset+dup mean_x mismatch at n={n_total}, n_sub={n_sub}"
            );
        }
    }

    // -------------------------------------------------------------------------
    // Test 27 (P1.3a-2a): compute_x2_mean_x_2bit kernel benchmark (10k x 100k)
    // -------------------------------------------------------------------------
    #[test]
    #[ignore = "P1.3a-2a compute_x2_mean_x_2bit kernel benchmark (n=10000, p=100000); run with --release -- --ignored --nocapture"]
    fn test_27_p13a2a_init_2bit_benchmark() {
        use crate::bayes::{
            compute_x2_mean_x_2bit_serial_ref, count_c023_lut256, count_c023_neon,
            count_c023_u64_popcnt,
        };

        let n = 10_000usize;
        let p = 100_000usize;
        let repeats = 3usize;
        let bps = n.div_ceil(4);
        let full_bytes = n / 4;
        let inv_n = 1.0_f64 / (n as f64);

        let mut rng = StdRng::seed_from_u64(2026_1320);
        let mut packed = vec![0u8; p * bps];
        let row_flip = vec![false; p];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        let mut luts = Vec::with_capacity(p);
        for j in 0..p {
            let maf = 0.05 + 0.40 * ((j % 97) as f64 / 96.0);
            let p0 = (1.0 - maf) * (1.0 - maf);
            let p1 = p0 + 2.0 * maf * (1.0 - maf);
            let mut sum = 0.0_f64;
            let mut sq = 0.0_f64;
            for i in 0..n {
                let u: f64 = rng.random();
                let (code, dose) = if u < p0 {
                    (0u8, 0.0_f64)
                } else if u < p1 {
                    (2u8, 1.0_f64)
                } else {
                    (3u8, 2.0_f64)
                };
                packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
                sum += dose;
                sq += dose * dose;
            }
            let mean = sum / (n as f64);
            let var = (sq / (n as f64) - mean * mean).max(0.0);
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
            luts.push(crate::bayes::bayes_2bit_value_lut(
                false,
                row_mean[j],
                row_inv_sd[j],
            ));
        }

        let all_samples: Vec<usize> = (0..n).collect();
        let luts_f64_full = Bayes2BitDirectSpec::luts_to_f64(&luts);
        let spec_full = Bayes2BitDirectSpec {
            n_samples_total: n,
            padded_n: bps * 4,
            full_sample_fast: true,
            sample_indices: all_samples.clone(),
            non_train_indices: Vec::new(),
            train_mask: Vec::new(),
            luts: luts.clone(),
            luts_f64: luts_f64_full,
            unique_subset_even_mask: Vec::new(),
        };
        let data_gb = (packed.len() as f64) / 1e9;
        println!(
            "\n=== P1.3a-2a compute_x2_mean_x_2bit Benchmark (n={n}, p={p}, packed={:.1} MB) ===",
            packed.len() as f64 / (1024.0 * 1024.0)
        );

        // Serial baseline.
        let mut ref_x2 = Vec::new();
        let mut ref_mean = Vec::new();
        let mut ser_times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let mut src = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend = PackedBayesBackend::new(
                &mut src,
                n,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &all_samples,
                Some(4096),
                None,
            )
            .expect("backend");
            let t0 = std::time::Instant::now();
            let (x2, mn) =
                compute_x2_mean_x_2bit_serial_ref(&mut backend, &spec_full, n, p).expect("serial");
            ser_times.push(t0.elapsed().as_secs_f64() * 1e3);
            ref_x2 = x2;
            ref_mean = mn;
        }
        ser_times.sort_by(|a, b| a.total_cmp(b));
        let ser_med = ser_times[repeats / 2];
        println!(
            "{:<22} | T=1 | med={:7.1}ms min={:7.1}ms | {:6.2} GB/s | speedup=  1.00x",
            "P0_serial_ref",
            ser_med,
            ser_times[0],
            data_gb / (ser_med / 1e3)
        );

        let bench_kernel =
            |label: &str, threads: usize, counter: fn(&[u8], usize, usize) -> (u64, u64, u64)| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool");
                let mut x2 = vec![0.0_f64; p];
                let mut mean_x = vec![0.0_f64; p];
                let mut times = Vec::with_capacity(repeats);
                for _ in 0..repeats {
                    let t0 = std::time::Instant::now();
                    pool.install(|| {
                        x2.par_iter_mut()
                            .zip(mean_x.par_iter_mut())
                            .enumerate()
                            .for_each(|(j, (x2_dst, mean_dst))| {
                                let row = &packed[j * bps..(j + 1) * bps];
                                let (c0, c2, c3) = counter(row, full_bytes, n);
                                let lut = &luts[j];
                                let v0 = lut[0] as f64;
                                let v2 = lut[2] as f64;
                                let v3 = lut[3] as f64;
                                *x2_dst = (c0 as f64) * v0 * v0
                                    + (c2 as f64) * v2 * v2
                                    + (c3 as f64) * v3 * v3;
                                *mean_dst =
                                    ((c0 as f64) * v0 + (c2 as f64) * v2 + (c3 as f64) * v3)
                                        * inv_n;
                            });
                    });
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                assert_eq!(x2, ref_x2, "{label} T={threads} x2 mismatch");
                assert_eq!(mean_x, ref_mean, "{label} T={threads} mean_x mismatch");
                times.sort_by(|a, b| a.total_cmp(b));
                let med = times[repeats / 2];
                println!(
                "{label:<22} | T={threads} | med={med:7.1}ms min={:7.1}ms | {:6.2} GB/s | speedup={:6.2}x",
                times[0],
                data_gb / (med / 1e3),
                ser_med / med,
            );
            };

        for &t in &[1usize, 4, 8] {
            bench_kernel("P0_par_lut256", t, count_c023_lut256);
        }
        for &t in &[1usize, 4, 8] {
            bench_kernel("P1_par_u64_popcnt", t, count_c023_u64_popcnt);
        }
        for &t in &[1usize, 4, 8] {
            bench_kernel("P1_par_neon_vcnt", t, count_c023_neon);
        }

        // End-to-end production compute_x2_mean_x_2bit (full + 80% subset) at T=8.
        let pool8 = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(8)
                .build()
                .expect("pool8"),
        );
        let mut prod_times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let mut src = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend = PackedBayesBackend::new(
                &mut src,
                n,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &all_samples,
                Some(4096),
                Some(&pool8),
            )
            .expect("backend");
            let t0 = std::time::Instant::now();
            let (x2, mn) =
                compute_x2_mean_x_2bit(&mut backend, &spec_full, n, p).expect("prod full");
            prod_times.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(x2, ref_x2);
            assert_eq!(mn, ref_mean);
        }
        prod_times.sort_by(|a, b| a.total_cmp(b));
        let prod_med = prod_times[repeats / 2];
        println!(
            "{:<22} | T=8 | med={:7.1}ms min={:7.1}ms | {:6.2} GB/s | speedup={:6.2}x",
            "PROD_full_2bit",
            prod_med,
            prod_times[0],
            data_gb / (prod_med / 1e3),
            ser_med / prod_med
        );

        let sub_samples: Vec<usize> = (0..n).filter(|i| i % 5 != 0).collect(); // 80% subset
        let n_sub = sub_samples.len();
        let luts_f64_sub = Bayes2BitDirectSpec::luts_to_f64(&luts);
        let unique_mask_sub =
            Bayes2BitDirectSpec::build_unique_subset_even_mask(n, false, &sub_samples);
        let spec_sub = Bayes2BitDirectSpec {
            n_samples_total: n,
            padded_n: bps * 4,
            full_sample_fast: false,
            sample_indices: sub_samples.clone(),
            non_train_indices: Vec::new(),
            train_mask: Vec::new(),
            luts,
            luts_f64: luts_f64_sub,
            unique_subset_even_mask: unique_mask_sub,
        };
        let mut src_sub_ref = BayesPackedSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let mut backend_sub_ref = PackedBayesBackend::new(
            &mut src_sub_ref,
            n,
            p,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            &sub_samples,
            Some(4096),
            Some(&pool8),
        )
        .expect("sub backend");
        let t0 = std::time::Instant::now();
        let (ref_sub_x2, ref_sub_mean) =
            compute_x2_mean_x_2bit_serial_ref(&mut backend_sub_ref, &spec_sub, n_sub, p)
                .expect("serial sub");
        let sub_ser_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut sub_times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let t0 = std::time::Instant::now();
            let (x2, mn) = compute_x2_mean_x_2bit(&mut backend_sub_ref, &spec_sub, n_sub, p)
                .expect("prod sub");
            sub_times.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(x2, ref_sub_x2);
            assert_eq!(mn, ref_sub_mean);
        }
        sub_times.sort_by(|a, b| a.total_cmp(b));
        let sub_med = sub_times[repeats / 2];
        println!(
            "{:<22} | T=8 | med={:7.1}ms min={:7.1}ms | (serial_sub={sub_ser_ms:6.1}ms, speedup={:5.2}x)",
            "PROD_subset_80pct",
            sub_med,
            sub_times[0],
            sub_ser_ms / sub_med
        );
    }

    #[test]
    fn test_28_p13a2b_simd_dot_axpy_and_subset_parity() {
        use crate::bayes::{
            bayes_2bit_value_lut, compute_x2_mean_x_2bit_serial_ref, count_c023_neon_masked,
            count_c023_u64_popcnt_masked,
        };
        use rand::Rng;

        let mut rng = StdRng::seed_from_u64(2801);

        // 1. Masked bitplane counters vs exact serial_ref across edge-case lengths, tail garbage,
        //    missingness, unique subsets, and duplicate-index multiplicity subsets.
        for &n_total in &[
            1usize, 3, 4, 5, 15, 16, 17, 63, 64, 65, 255, 256, 257, 4031, 4032, 4033,
        ] {
            let bps = n_total.div_ceil(4);
            let p = 12usize;
            let mut packed = vec![0u8; p * bps];
            for b in &mut packed {
                *b = rng.random::<u8>();
            }
            let row_flip: Vec<bool> = (0..p).map(|j| (j & 1) == 1).collect();
            let row_mean: Vec<f32> = (0..p).map(|j| 0.3 + 0.1 * (j as f32)).collect();
            let row_inv_sd: Vec<f32> = (0..p).map(|j| 0.9 + 0.05 * (j as f32)).collect();
            let luts: Vec<[f32; 4]> = (0..p)
                .map(|j| bayes_2bit_value_lut(row_flip[j], row_mean[j], row_inv_sd[j]))
                .collect();
            let luts_f64 = Bayes2BitDirectSpec::luts_to_f64(&luts);

            // Unique ~80% subset (including non-sorted order).
            let mut unique_sub: Vec<usize> = (0..n_total).filter(|i| i % 5 != 2).collect();
            if unique_sub.is_empty() {
                unique_sub.push(0);
            }
            unique_sub.reverse();
            let mask =
                Bayes2BitDirectSpec::build_unique_subset_even_mask(n_total, false, &unique_sub);
            assert_eq!(mask.len(), bps, "unique subset must produce packed mask");
            let spec_unique = Bayes2BitDirectSpec {
                n_samples_total: n_total,
                padded_n: bps * 4,
                full_sample_fast: false,
                sample_indices: unique_sub.clone(),
                non_train_indices: Vec::new(),
                train_mask: Vec::new(),
                luts: luts.clone(),
                luts_f64: luts_f64.clone(),
                unique_subset_even_mask: mask.clone(),
            };
            for j in 0..p {
                let row = &packed[j * bps..(j + 1) * bps];
                let c_u64 = count_c023_u64_popcnt_masked(row, &mask);
                let c_neon = count_c023_neon_masked(row, &mask);
                assert_eq!(c_u64, c_neon, "masked u64 vs neon mismatch n={n_total}");
            }
            let mut src_u = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut b_u = PackedBayesBackend::new(
                &mut src_u,
                n_total,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &unique_sub,
                Some(4),
                None,
            )
            .unwrap();
            let (ref_x2, ref_mn) =
                compute_x2_mean_x_2bit_serial_ref(&mut b_u, &spec_unique, unique_sub.len(), p)
                    .unwrap();
            let (got_x2, got_mn) =
                compute_x2_mean_x_2bit(&mut b_u, &spec_unique, unique_sub.len(), p).unwrap();
            assert_eq!(got_x2, ref_x2, "unique subset x2 mismatch n={n_total}");
            assert_eq!(got_mn, ref_mn, "unique subset mean mismatch n={n_total}");

            // Duplicate-index subset: mask MUST be empty and multiplicity MUST be preserved.
            let dup_sub = vec![0usize, 0, n_total - 1, 0, n_total - 1];
            let dup_mask =
                Bayes2BitDirectSpec::build_unique_subset_even_mask(n_total, false, &dup_sub);
            assert!(
                dup_mask.is_empty(),
                "duplicate subset must disable unique bitmask"
            );
            let spec_dup = Bayes2BitDirectSpec {
                n_samples_total: n_total,
                padded_n: bps * 4,
                full_sample_fast: false,
                sample_indices: dup_sub.clone(),
                non_train_indices: Vec::new(),
                train_mask: Vec::new(),
                luts: luts.clone(),
                luts_f64: luts_f64.clone(),
                unique_subset_even_mask: dup_mask,
            };
            let mut src_d = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut b_d = PackedBayesBackend::new(
                &mut src_d,
                n_total,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &dup_sub,
                Some(4),
                None,
            )
            .unwrap();
            // Production fused_2bit_spec() must reject duplicate sample_indices and return None
            // (routing to decoded fallback), distinct from manual spec multiplicity checks below.
            assert!(
                b_d.fused_2bit_spec().is_none(),
                "production fused_2bit_spec must return None for duplicate sample_indices"
            );
            let (ref_dx2, ref_dmn) =
                compute_x2_mean_x_2bit_serial_ref(&mut b_d, &spec_dup, dup_sub.len(), p).unwrap();
            let (got_dx2, got_dmn) =
                compute_x2_mean_x_2bit(&mut b_d, &spec_dup, dup_sub.len(), p).unwrap();
            assert_eq!(got_dx2, ref_dx2, "duplicate subset x2 mismatch n={n_total}");
            assert_eq!(
                got_dmn, ref_dmn,
                "duplicate subset mean mismatch n={n_total}"
            );
        }

        // 2. Dot & AXPY kernel parity vs permanent scalar reference across n boundaries & chunks.
        for &n in &[
            1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257, 1003,
        ] {
            let bps = n.div_ceil(4);
            let p = 8usize;
            let mut packed = vec![0u8; p * bps];
            for b in &mut packed {
                *b = rng.random::<u8>();
            }
            let luts: Vec<[f32; 4]> = (0..p)
                .map(|j| bayes_2bit_value_lut((j & 1) == 1, 0.7 + 0.05 * j as f32, 1.3))
                .collect();
            let luts_f64 = Bayes2BitDirectSpec::luts_to_f64(&luts);
            let spec_full = Bayes2BitDirectSpec {
                n_samples_total: n,
                padded_n: bps * 4,
                full_sample_fast: true,
                sample_indices: (0..n).collect(),
                non_train_indices: (n..bps * 4).collect(),
                train_mask: Vec::new(),
                luts: luts.clone(),
                luts_f64: luts_f64.clone(),
                unique_subset_even_mask: Vec::new(),
            };
            let residual: Vec<f64> = (0..n).map(|_| rng.random_range(-3.0..3.0)).collect();
            let deltas: Vec<f64> = (0..p).map(|_| rng.random_range(-0.5..0.5)).collect();

            let mut ref_dots = [0.0_f64; 8];
            for j in 0..p {
                let row = &packed[j * bps..(j + 1) * bps];
                ref_dots[j] = dot_2bit_row_f64_scalar_ref(row, &residual, &luts[j], &spec_full);
                let d_s4 = dot_2bit_full_f64_scalar4(row, &residual, &luts_f64[j]);
                let d_prod = dot_2bit_row_f64(row, &residual, &luts_f64[j], &spec_full);
                assert!(
                    (d_s4 - ref_dots[j]).abs() < 1e-11,
                    "scalar4 dot diff n={n} j={j}: got={d_s4} ref={}",
                    ref_dots[j]
                );
                assert!(
                    (d_prod - ref_dots[j]).abs() < 1e-11,
                    "prod dot diff n={n} j={j}: got={d_prod} ref={}",
                    ref_dots[j]
                );
                #[cfg(target_arch = "aarch64")]
                {
                    let d_bp = dot_2bit_full_f64_neon_bitplane(row, &residual, &luts_f64[j]);
                    assert!(
                        (d_bp - ref_dots[j]).abs() < 1e-11,
                        "neon bitplane dot diff n={n} j={j}"
                    );
                }
            }
            let d4 = dot_2bit_4rows_full_dispatch(
                &packed[0..bps],
                &packed[bps..2 * bps],
                &packed[2 * bps..3 * bps],
                &packed[3 * bps..4 * bps],
                &residual,
                &luts_f64[0],
                &luts_f64[1],
                &luts_f64[2],
                &luts_f64[3],
            );
            for k in 0..4 {
                assert!(
                    (d4[k] - ref_dots[k]).abs() < 1e-11,
                    "4-row dot diff n={n} k={k}: got={} ref={}",
                    d4[k],
                    ref_dots[k]
                );
            }

            // AXPY parity: single-row & 4-marker fused vs scalar_ref.
            let mut r_ref = residual.clone();
            let mut r_prod = residual.clone();
            let mut r_4row = residual.clone();
            for j in 0..4 {
                let row = &packed[j * bps..(j + 1) * bps];
                axpy_2bit_row_f64_scalar_ref(deltas[j], row, &luts[j], &mut r_ref, &spec_full);
                axpy_2bit_row_f64(deltas[j], row, &luts_f64[j], &mut r_prod, &spec_full);
            }
            let pl0 = build_scaled_pair_lut_f64(deltas[0], &luts_f64[0]);
            let pl1 = build_scaled_pair_lut_f64(deltas[1], &luts_f64[1]);
            let pl2 = build_scaled_pair_lut_f64(deltas[2], &luts_f64[2]);
            let pl3 = build_scaled_pair_lut_f64(deltas[3], &luts_f64[3]);
            axpy_2bit_slice_4rows_dispatch(
                &packed[0..bps],
                &packed[bps..2 * bps],
                &packed[2 * bps..3 * bps],
                &packed[3 * bps..4 * bps],
                &pl0,
                &pl1,
                &pl2,
                &pl3,
                &mut r_4row,
            );
            for s in 0..n {
                assert!(
                    (r_prod[s] - r_ref[s]).abs() < 1e-11,
                    "prod axpy diff n={n} s={s}"
                );
                assert!(
                    (r_4row[s] - r_ref[s]).abs() < 1e-11,
                    "4-row axpy diff n={n} s={s}"
                );
            }
        }

        // 3. Full-solver end-to-end 80% unique-subset parity: Fused2Bit ExactBlockGS vs Sequential.
        let n_total = 1200usize;
        let sub_samples: Vec<usize> = (0..n_total).filter(|i| i % 5 != 3).collect();
        let n_sub = sub_samples.len();
        let p = 256usize;
        let bps = n_total.div_ceil(4);
        let mut packed = vec![0u8; p * bps];
        let mut row_flip = vec![false; p];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        let mut dense_sub = vec![0.0_f32; p * n_sub];
        let codes = [0u8, 2u8, 3u8];
        for j in 0..p {
            row_flip[j] = (j % 3) == 0;
            let mut raw = vec![0.0_f64; n_total];
            for i in 0..n_total {
                let d = rng.random_range(0..3);
                let c = codes[d];
                packed[j * bps + (i >> 2)] |= c << ((i & 3) << 1);
                raw[i] = if row_flip[j] {
                    (2 - d) as f64
                } else {
                    d as f64
                };
            }
            let mean = raw.iter().sum::<f64>() / (n_total as f64);
            let var = raw.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_total as f64);
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
            for (ii, &s) in sub_samples.iter().enumerate() {
                dense_sub[j * n_sub + ii] = (raw[s] as f32 - row_mean[j]) * row_inv_sd[j];
            }
        }
        let mut y = vec![0.0_f64; n_sub];
        for i in 0..n_sub {
            y[i] = 1.5 + 0.4 * (dense_sub[3 * n_sub + i] as f64)
                - 0.35 * (dense_sub[17 * n_sub + i] as f64)
                + 0.25 * (dense_sub[99 * n_sub + i] as f64)
                + rng.random_range(-0.5..0.5);
        }
        let x = vec![1.0_f64; n_sub];
        let pool4 = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .expect("pool4"),
        );
        let cfg_seq = BayesRViConfig {
            max_iter: 25,
            block_gs_size: None,
            ..BayesRViConfig::default()
        };
        let cfg_blk = BayesRViConfig {
            max_iter: 25,
            block_gs_size: Some(64),
            ..BayesRViConfig::default()
        };
        let mut src_seq = BayesPackedSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let mut backend_seq = PackedBayesBackend::new(
            &mut src_seq,
            n_total,
            p,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            &sub_samples,
            Some(128),
            Some(&pool4),
        )
        .unwrap();
        let seq_res = bayesr_vi_core_impl(&mut backend_seq, None, &y, &x, 1, &cfg_seq).unwrap();

        let mut src_blk = BayesPackedSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let mut backend_blk = PackedBayesBackend::new(
            &mut src_blk,
            n_total,
            p,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            &sub_samples,
            Some(128),
            Some(&pool4),
        )
        .unwrap();
        let blk_res = bayesr_vi_core_impl(&mut backend_blk, None, &y, &x, 1, &cfg_blk).unwrap();

        let max_db = strict_max_abs_diff(&seq_res.beta, &blk_res.beta).expect("finite beta");
        let elbo_diff = (seq_res.elbo - blk_res.elbo).abs();
        let gebv_seq: Vec<f64> = (0..n_sub)
            .map(|i| {
                (0..p)
                    .map(|j| (dense_sub[j * n_sub + i] as f64) * seq_res.beta[j])
                    .sum()
            })
            .collect();
        let gebv_blk: Vec<f64> = (0..n_sub)
            .map(|i| {
                (0..p)
                    .map(|j| (dense_sub[j * n_sub + i] as f64) * blk_res.beta[j])
                    .sum()
            })
            .collect();
        let gebv_r = strict_pearson_r(&gebv_seq, &gebv_blk).expect("finite gebv_r");
        assert!(
            max_db < 1e-10,
            "80% subset BlockGS vs Seq max_db={max_db:.3e}"
        );
        assert!(
            elbo_diff < 1e-9,
            "80% subset BlockGS vs Seq elbo_diff={elbo_diff:.3e}"
        );
        assert_eq!(blk_res.full_sweeps, seq_res.full_sweeps);
        assert_eq!(blk_res.stop_reason, seq_res.stop_reason);
        assert!(gebv_r > 0.99999999, "80% subset gebv_r={gebv_r:.10}");
    }

    #[test]
    #[ignore]
    fn test_29_p13a2b_dot_axpy_and_subset_benchmark() {
        use crate::bayes::{bayes_2bit_value_lut, compute_x2_mean_x_2bit_serial_ref};
        use rand::Rng;

        let n = 10_000usize;
        let p = 100_000usize;
        let b_size = 128usize;
        let repeats = 3usize;
        let bps = n.div_ceil(4);
        let mut rng = StdRng::seed_from_u64(2901);

        let mut packed = vec![0u8; p * bps];
        let mut luts = Vec::with_capacity(p);
        let mut row_flip = vec![false; p];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        for j in 0..p {
            let mut s = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
            let row = &mut packed[j * bps..(j + 1) * bps];
            for byte in row.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut v = (s >> 56) as u8;
                // Avoid missing code 01.
                for shift in [0u8, 2, 4, 6] {
                    if ((v >> shift) & 3) == 1 {
                        v ^= 1 << shift;
                    }
                }
                *byte = v;
            }
            row_flip[j] = false;
            row_mean[j] = 0.6_f32;
            row_inv_sd[j] = 1.4_f32;
            luts.push(bayes_2bit_value_lut(false, row_mean[j], row_inv_sd[j]));
        }
        let luts_f64 = Bayes2BitDirectSpec::luts_to_f64(&luts);
        let spec_full = Bayes2BitDirectSpec {
            n_samples_total: n,
            padded_n: bps * 4,
            full_sample_fast: true,
            sample_indices: (0..n).collect(),
            non_train_indices: Vec::new(),
            train_mask: Vec::new(),
            luts: luts.clone(),
            luts_f64: luts_f64.clone(),
            unique_subset_even_mask: Vec::new(),
        };
        let residual: Vec<f64> = (0..n).map(|_| rng.random_range(-2.0..2.0)).collect();
        let deltas: Vec<f64> = (0..p).map(|_| rng.random_range(-1e-3..1e-3)).collect();

        println!(
            "\n=== P1.3a-2b Phase 1 Dot & Phase 3 AXPY Benchmark (n={n}, p={p}, B={b_size}, repeats={repeats}) ==="
        );

        let mut u_ref = vec![0.0_f64; p];
        let mut r_ref = residual.clone();
        // Compute reference on T=8 once for parity checks.
        let pool8 = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(8)
                .build()
                .expect("pool8"),
        );
        pool8.install(|| {
            u_ref.par_iter_mut().enumerate().for_each(|(j, out)| {
                let row = &packed[j * bps..(j + 1) * bps];
                *out = dot_2bit_row_f64_scalar_ref(row, &residual, &luts[j], &spec_full);
            });
        });
        {
            let axpy_chunk = ((n.div_ceil(8)).max(256) + 3) & !3;
            pool8.install(|| {
                r_ref
                    .par_chunks_mut(axpy_chunk)
                    .enumerate()
                    .for_each(|(c_idx, r_chunk)| {
                        let b0 = (c_idx * axpy_chunk) / 4;
                        let clen = r_chunk.len();
                        let fb = clen / 4;
                        for j in 0..p {
                            let row = &packed[j * bps + b0..(j + 1) * bps];
                            let lut = &luts[j];
                            let d = deltas[j];
                            for bl in 0..fb {
                                let byte = row[bl];
                                let base = bl * 4;
                                r_chunk[base] += d * (lut[(byte & 3) as usize] as f64);
                                r_chunk[base + 1] += d * (lut[((byte >> 2) & 3) as usize] as f64);
                                r_chunk[base + 2] += d * (lut[((byte >> 4) & 3) as usize] as f64);
                                r_chunk[base + 3] += d * (lut[((byte >> 6) & 3) as usize] as f64);
                            }
                        }
                    });
            });
        }

        let mut dot_t8_base = 0.0_f64;
        let mut axpy_t8_base = 0.0_f64;

        for &threads in &[1usize, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let dot_chunk_rows = (b_size / 8).max(4);
            let axpy_chunk = ((n.div_ceil(8)).max(256) + 3) & !3;

            // --- Phase 1 Dot candidates ---
            let mut u_buf = vec![0.0_f64; p];
            let dot_kernels: &[&str] = &[
                "dot_scalar_ref",
                "dot_P0_lut64_s4",
                #[cfg(target_arch = "aarch64")]
                "dot_P1_neon_bitplane",
                #[cfg(target_arch = "aarch64")]
                "dot_P1_neon_pl_1row",
                "dot_PROD_pl_4rows",
            ];
            for &name in dot_kernels {
                let mut times = Vec::with_capacity(repeats);
                let mut max_err = 0.0_f64;
                for _ in 0..repeats {
                    let t0 = std::time::Instant::now();
                    pool.install(|| {
                        u_buf.par_chunks_mut(dot_chunk_rows).enumerate().for_each(
                            |(c_idx, u_chunk)| {
                                let j0 = c_idx * dot_chunk_rows;
                                let clen = u_chunk.len();
                                match name {
                                    "dot_scalar_ref" => {
                                        for k in 0..clen {
                                            let j = j0 + k;
                                            u_chunk[k] = dot_2bit_row_f64_scalar_ref(
                                                &packed[j * bps..(j + 1) * bps],
                                                &residual,
                                                &luts[j],
                                                &spec_full,
                                            );
                                        }
                                    }
                                    "dot_P0_lut64_s4" => {
                                        for k in 0..clen {
                                            let j = j0 + k;
                                            u_chunk[k] = dot_2bit_full_f64_scalar4(
                                                &packed[j * bps..(j + 1) * bps],
                                                &residual,
                                                &luts_f64[j],
                                            );
                                        }
                                    }
                                    #[cfg(target_arch = "aarch64")]
                                    "dot_P1_neon_bitplane" => {
                                        for k in 0..clen {
                                            let j = j0 + k;
                                            u_chunk[k] = dot_2bit_full_f64_neon_bitplane(
                                                &packed[j * bps..(j + 1) * bps],
                                                &residual,
                                                &luts_f64[j],
                                            );
                                        }
                                    }
                                    #[cfg(target_arch = "aarch64")]
                                    "dot_P1_neon_pl_1row" => {
                                        for k in 0..clen {
                                            let j = j0 + k;
                                            u_chunk[k] = dot_2bit_full_f64_neon_pair_lut(
                                                &packed[j * bps..(j + 1) * bps],
                                                &residual,
                                                &luts_f64[j],
                                            );
                                        }
                                    }
                                    _ => {
                                        let mut k = 0usize;
                                        while k + 4 <= clen {
                                            let j = j0 + k;
                                            let out = dot_2bit_4rows_full_dispatch(
                                                &packed[j * bps..(j + 1) * bps],
                                                &packed[(j + 1) * bps..(j + 2) * bps],
                                                &packed[(j + 2) * bps..(j + 3) * bps],
                                                &packed[(j + 3) * bps..(j + 4) * bps],
                                                &residual,
                                                &luts_f64[j],
                                                &luts_f64[j + 1],
                                                &luts_f64[j + 2],
                                                &luts_f64[j + 3],
                                            );
                                            u_chunk[k..k + 4].copy_from_slice(&out);
                                            k += 4;
                                        }
                                        while k < clen {
                                            let j = j0 + k;
                                            u_chunk[k] = dot_2bit_full_dispatch(
                                                &packed[j * bps..(j + 1) * bps],
                                                &residual,
                                                &luts_f64[j],
                                            );
                                            k += 1;
                                        }
                                    }
                                }
                            },
                        );
                    });
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                    let iter_err = strict_max_abs_diff(&u_buf, &u_ref).expect("finite dot");
                    max_err = max_err.max(iter_err);
                }
                assert!(
                    max_err < 1e-10,
                    "{name} T={threads} cumulative max_err={max_err:.3e} >= 1e-10"
                );
                times.sort_by(|a, b| a.total_cmp(b));
                let med = times[repeats / 2];
                if threads == 8 && name == "dot_scalar_ref" {
                    dot_t8_base = med;
                }
                let sp = if threads == 8 && dot_t8_base > 0.0 {
                    format!("{:5.2}x", dot_t8_base / med)
                } else {
                    "  -  ".to_string()
                };
                println!(
                    "{name:<22} | T={threads} | med={med:7.1}ms min={:7.1}ms | max_err={max_err:.2e} | T8_sp={sp}",
                    times[0]
                );
            }

            // --- Phase 3 AXPY candidates (block-by-block B=128 like real solver) ---
            let axpy_kernels: &[&str] = &[
                "axpy_scalar_ref",
                "axpy_P0_scaled_s",
                #[cfg(target_arch = "aarch64")]
                "axpy_P1_neon_pl_1row",
                "axpy_PROD_pl_4rows",
            ];
            for &name in axpy_kernels {
                let mut times = Vec::with_capacity(repeats);
                let mut max_err = 0.0_f64;
                for _ in 0..repeats {
                    let mut r_buf = residual.clone();
                    let t0 = std::time::Instant::now();
                    for blk_start in (0..p).step_by(b_size) {
                        let blk_end = (blk_start + b_size).min(p);
                        let pair_luts: Vec<PairLut2Bit> = (blk_start..blk_end)
                            .map(|j| build_scaled_pair_lut_f64(deltas[j], &luts_f64[j]))
                            .collect();
                        pool.install(|| {
                            r_buf.par_chunks_mut(axpy_chunk).enumerate().for_each(
                                |(c_idx, r_chunk)| {
                                    let b0 = (c_idx * axpy_chunk) / 4;
                                    let clen = r_chunk.len();
                                    let fb = clen / 4;
                                    match name {
                                        "axpy_scalar_ref" => {
                                            for j in blk_start..blk_end {
                                                let row = &packed[j * bps + b0..(j + 1) * bps];
                                                let lut = &luts[j];
                                                let d = deltas[j];
                                                for bl in 0..fb {
                                                    let byte = row[bl];
                                                    let base = bl * 4;
                                                    r_chunk[base] +=
                                                        d * (lut[(byte & 3) as usize] as f64);
                                                    r_chunk[base + 1] += d
                                                        * (lut[((byte >> 2) & 3) as usize] as f64);
                                                    r_chunk[base + 2] += d
                                                        * (lut[((byte >> 4) & 3) as usize] as f64);
                                                    r_chunk[base + 3] += d
                                                        * (lut[((byte >> 6) & 3) as usize] as f64);
                                                }
                                            }
                                        }
                                        "axpy_P0_scaled_s" => {
                                            for (k, j) in (blk_start..blk_end).enumerate() {
                                                let row = &packed[j * bps + b0..(j + 1) * bps];
                                                let pl = &pair_luts[k];
                                                let sc = [
                                                    pl.0[0][0], pl.0[1][0], pl.0[2][0], pl.0[3][0],
                                                ];
                                                axpy_2bit_slice_f64_scalar(row, &sc, r_chunk);
                                            }
                                        }
                                        #[cfg(target_arch = "aarch64")]
                                        "axpy_P1_neon_pl_1row" => {
                                            for (k, j) in (blk_start..blk_end).enumerate() {
                                                let row = &packed[j * bps + b0..(j + 1) * bps];
                                                axpy_2bit_slice_f64_neon_pair_lut(
                                                    row,
                                                    &pair_luts[k],
                                                    r_chunk,
                                                );
                                            }
                                        }
                                        _ => {
                                            let blen = blk_end - blk_start;
                                            let mut k = 0usize;
                                            while k + 4 <= blen {
                                                let j = blk_start + k;
                                                axpy_2bit_slice_4rows_dispatch(
                                                    &packed[j * bps + b0..(j + 1) * bps],
                                                    &packed[(j + 1) * bps + b0..(j + 2) * bps],
                                                    &packed[(j + 2) * bps + b0..(j + 3) * bps],
                                                    &packed[(j + 3) * bps + b0..(j + 4) * bps],
                                                    &pair_luts[k],
                                                    &pair_luts[k + 1],
                                                    &pair_luts[k + 2],
                                                    &pair_luts[k + 3],
                                                    r_chunk,
                                                );
                                                k += 4;
                                            }
                                            while k < blen {
                                                let j = blk_start + k;
                                                axpy_2bit_slice_dispatch(
                                                    &packed[j * bps + b0..(j + 1) * bps],
                                                    &pair_luts[k],
                                                    r_chunk,
                                                );
                                                k += 1;
                                            }
                                        }
                                    }
                                },
                            );
                        });
                    }
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                    let iter_err = strict_max_abs_diff(&r_buf, &r_ref).expect("finite axpy");
                    max_err = max_err.max(iter_err);
                }
                assert!(
                    max_err < 1e-10,
                    "{name} T={threads} cumulative max_err={max_err:.3e} >= 1e-10"
                );
                times.sort_by(|a, b| a.total_cmp(b));
                let med = times[repeats / 2];
                if threads == 8 && name == "axpy_scalar_ref" {
                    axpy_t8_base = med;
                }
                let sp = if threads == 8 && axpy_t8_base > 0.0 {
                    format!("{:5.2}x", axpy_t8_base / med)
                } else {
                    "  -  ".to_string()
                };
                println!(
                    "{name:<22} | T={threads} | med={med:7.1}ms min={:7.1}ms | max_err={max_err:.2e} | T8_sp={sp}",
                    times[0]
                );
            }
        }

        // --- 80% unique-subset init benchmark ---
        let sub_samples: Vec<usize> = (0..n).filter(|i| i % 5 != 0).collect();
        let n_sub = sub_samples.len();
        let mask_sub = Bayes2BitDirectSpec::build_unique_subset_even_mask(n, false, &sub_samples);
        let spec_sub = Bayes2BitDirectSpec {
            n_samples_total: n,
            padded_n: bps * 4,
            full_sample_fast: false,
            sample_indices: sub_samples.clone(),
            non_train_indices: Vec::new(),
            train_mask: Vec::new(),
            luts,
            luts_f64,
            unique_subset_even_mask: mask_sub,
        };
        let mut src_sub = BayesPackedSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let mut backend_sub = PackedBayesBackend::new(
            &mut src_sub,
            n,
            p,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            &sub_samples,
            Some(4096),
            Some(&pool8),
        )
        .expect("sub backend");
        let t0 = std::time::Instant::now();
        let (ref_sx2, ref_smn) =
            compute_x2_mean_x_2bit_serial_ref(&mut backend_sub, &spec_sub, n_sub, p).unwrap();
        let sub_ser_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut sub_times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let t0 = std::time::Instant::now();
            let (x2, mn) = compute_x2_mean_x_2bit(&mut backend_sub, &spec_sub, n_sub, p).unwrap();
            sub_times.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(x2, ref_sx2);
            assert_eq!(mn, ref_smn);
        }
        sub_times.sort_by(|a, b| a.total_cmp(b));
        let sub_med = sub_times[repeats / 2];
        println!(
            "{:<22} | T=8 | med={:7.1}ms min={:7.1}ms | (serial_sub={sub_ser_ms:6.1}ms, speedup={:5.2}x)",
            "INIT_subset_80pct_mask",
            sub_med,
            sub_times[0],
            sub_ser_ms / sub_med
        );
    }

    #[test]
    #[ignore = "P1.3a-2c scheduling, BlockGS, sweep-count & 80% CV subset sweep (n=10000, p=100000)"]
    fn test_30_p13a2c_scheduling_and_scaling_sweep() {
        use rand::Rng;

        struct EnvRestoreGuard {
            key: &'static str,
            prev: Option<std::ffi::OsString>,
        }
        impl Drop for EnvRestoreGuard {
            fn drop(&mut self) {
                match &self.prev {
                    Some(v) => std::env::set_var(self.key, v),
                    None => std::env::remove_var(self.key),
                }
            }
        }
        let _env_lock = crate::bayes::BAYES_FUSED_2BIT_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _fused_guard = EnvRestoreGuard {
            key: "JX_BAYES_FUSED_2BIT",
            prev: std::env::var_os("JX_BAYES_FUSED_2BIT"),
        };
        std::env::set_var("JX_BAYES_FUSED_2BIT", "1");

        let n_total = 10_000usize;
        let p = 100_000usize;
        let bps = n_total.div_ceil(4);
        let mut rng = StdRng::seed_from_u64(3001);
        let mut packed = vec![0u8; p * bps];
        let row_flip = vec![false; p];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        for j in 0..p {
            let mut s = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5A5A_A5A5;
            let row = &mut packed[j * bps..(j + 1) * bps];
            let mut sum = 0u64;
            let mut sum_sq = 0u64;
            for (bi, byte) in row.iter_mut().enumerate() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut v = (s >> 56) as u8;
                for shift in [0u8, 2, 4, 6] {
                    if ((v >> shift) & 3) == 1 {
                        v ^= 1 << shift;
                    }
                }
                *byte = v;
                let base = bi * 4;
                for k in 0..4 {
                    if base + k < n_total {
                        let code = (v >> (k * 2)) & 3;
                        let d = match code {
                            0 => 0u64,
                            2 => 1u64,
                            3 => 2u64,
                            _ => 0u64,
                        };
                        sum += d;
                        sum_sq += d * d;
                    }
                }
            }
            let mean = (sum as f64) / (n_total as f64);
            let var = (sum_sq as f64) / (n_total as f64) - mean * mean;
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
        }
        let y_full: Vec<f64> = (0..n_total).map(|_| rng.random_range(-1.5..1.5)).collect();
        let x_full = vec![1.0_f64; n_total];
        let all_samples: Vec<usize> = (0..n_total).collect();
        let sub_samples: Vec<usize> = (0..n_total).filter(|i| i % 5 != 0).collect();
        let y_sub: Vec<f64> = sub_samples.iter().map(|&s| y_full[s]).collect();
        let x_sub = vec![1.0_f64; sub_samples.len()];
        let pool8 = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(8)
                .build()
                .expect("pool8"),
        );

        let run_case = |label: &str,
                        samples: &[usize],
                        y: &[f64],
                        x: &[f64],
                        block_gs: Option<usize>,
                        accel: HyperparamAccel,
                        max_iter: usize,
                        dot_k: usize,
                        axpy_k: usize| {
            let mut src = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend = PackedBayesBackend::new(
                &mut src,
                n_total,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                samples,
                Some(4096),
                Some(&pool8),
            )
            .expect("backend");
            let cfg = BayesRViConfig {
                max_iter,
                block_gs_size: block_gs,
                hyperparam_accel: accel,
                elbo_abs_tol: 0.0,
                elbo_rel_tol: 0.0,
                beta_tol: 0.0,
                ..BayesRViConfig::default()
            };
            let (res, prof, wall_ms) = with_vi_sched_override(dot_k, axpy_k, || {
                VI_PROFILE.with(|c| *c.borrow_mut() = Some(BayesRViProfileTimings::default()));
                let t0 = std::time::Instant::now();
                let res = bayesr_vi_core_impl(&mut backend, None, y, x, 1, &cfg).expect("vi");
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let prof = VI_PROFILE.with(|c| c.borrow_mut().take().unwrap_or_default());
                (res, prof, wall_ms)
            });
            let sw = res.full_sweeps.max(1) as f64;
            let p1_sw = (prof.phase1_dot_ns as f64 / 1e6) / sw;
            let p2_sw = (prof.phase2_gs_ns as f64 / 1e6) / sw;
            let p3_sw = (prof.phase3_axpy_ns as f64 / 1e6) / sw;
            let estep_sw = (prof.estep_total_ns as f64 / 1e6) / sw;
            let gram_ms = prof.gram_precompute_ns as f64 / 1e6;
            let init_ms = prof.init_stats_ns as f64 / 1e6;
            println!(
                "{label:<28} | sw={:2} B={:3} K=({dot_k},{axpy_k}) | tot={wall_ms:7.1}ms | init={init_ms:5.1} gram={gram_ms:6.1} | /sw: p1={p1_sw:5.1} p2={p2_sw:4.1} p3={p3_sw:5.1} estep={estep_sw:6.1}ms | gmem={:5.1}MiB",
                res.full_sweeps,
                prof.effective_block_size,
                (res.gram_cache_bytes as f64) / (1024.0 * 1024.0)
            );
            (res, prof, wall_ms, estep_sw)
        };

        let assert_block_contract = |tag: &str,
                                     expected_b: usize,
                                     expected_fixed_sweeps: Option<usize>,
                                     expect_squarem: bool,
                                     seq_res: &BayesRViResult,
                                     blk_res: &BayesRViResult,
                                     blk_prof: &BayesRViProfileTimings|
         -> f64 {
            assert_eq!(
                blk_prof.backend,
                Some(ViProfileBackend::Fused2Bit),
                "{tag}: expected Fused2Bit backend, got {:?}",
                blk_prof.backend
            );
            assert_eq!(
                blk_prof.effective_block_size, expected_b,
                "{tag}: effective_block_size mismatch"
            );
            assert!(
                blk_res.gram_cache_bytes > 0 && blk_prof.gram_precompute_ns > 0,
                "{tag}: expected Gram cache hit (bytes={}, ns={})",
                blk_res.gram_cache_bytes,
                blk_prof.gram_precompute_ns
            );
            let max_db = strict_max_abs_diff(&seq_res.beta, &blk_res.beta)
                .unwrap_or_else(|e| panic!("{tag}: non-finite beta: {e}"));
            assert!(max_db < 1e-10, "{tag}: max_db={max_db:.3e}");
            assert!(
                blk_res.max_elbo_drop.is_finite() && blk_res.max_elbo_drop <= 1e-8,
                "{tag}: max_elbo_drop={:.3e}",
                blk_res.max_elbo_drop
            );
            assert_eq!(
                blk_res.full_sweeps, seq_res.full_sweeps,
                "{tag}: full_sweeps mismatch"
            );
            if let Some(exp_sw) = expected_fixed_sweeps {
                assert_eq!(
                    blk_res.full_sweeps, exp_sw,
                    "{tag}: expected {exp_sw} sweeps"
                );
            }
            assert_eq!(
                blk_res.stop_reason, seq_res.stop_reason,
                "{tag}: stop_reason mismatch"
            );
            if expect_squarem {
                assert!(
                    blk_res.squarem_trial_sweeps > 0,
                    "{tag}: expected SQUAREM trial sweeps > 0"
                );
                assert_eq!(
                    blk_res.squarem_trial_sweeps, seq_res.squarem_trial_sweeps,
                    "{tag}: squarem_trial_sweeps mismatch"
                );
                assert_eq!(
                    blk_res.squarem_accepted_steps, seq_res.squarem_accepted_steps,
                    "{tag}: squarem_accepted_steps mismatch"
                );
                assert_eq!(
                    blk_res.squarem_rejected_steps, seq_res.squarem_rejected_steps,
                    "{tag}: squarem_rejected_steps mismatch"
                );
            }
            max_db
        };

        println!("\n=== P1.3a-2c Part 1: Dot(4/6/8) x AXPY(2/4/6/8) Concurrency Grid (Full CAVI 10k x 100k, B=128, sw=5) ===");
        let (ref5, _, seq5_ms, _) = run_case(
            "Full Seq(CAVI)",
            &all_samples,
            &y_full,
            &x_full,
            None,
            HyperparamAccel::None,
            5,
            8,
            8,
        );
        let mut best_k = (8usize, 8usize);
        let mut best_estep = f64::INFINITY;
        for &dk in &[4usize, 6, 8] {
            for &ak in &[2usize, 4, 6, 8] {
                let (res, prof, _, estep_sw) = run_case(
                    &format!("Full B=128 K=({dk},{ak})"),
                    &all_samples,
                    &y_full,
                    &x_full,
                    Some(128),
                    HyperparamAccel::None,
                    5,
                    dk,
                    ak,
                );
                assert_block_contract(
                    &format!("Part1 K=({dk},{ak})"),
                    128,
                    Some(5),
                    false,
                    &ref5,
                    &res,
                    &prof,
                );
                if estep_sw < best_estep {
                    best_estep = estep_sw;
                    best_k = (dk, ak);
                }
            }
        }
        println!("--> Best concurrency on Full B=128: K={best_k:?} (estep/sw={best_estep:.1}ms, Seq5={seq5_ms:.1}ms)");

        println!("\n=== P1.3a-2c Part 2: BlockGS(64/128/256/512) x Sweeps(5/20/50) (Full CAVI 10k x 100k, K={best_k:?}) ===");
        for &sweeps in &[5usize, 20, 50] {
            let (seq_res, _, seq_ms, _) = run_case(
                &format!("Full Seq(CAVI) sw={sweeps}"),
                &all_samples,
                &y_full,
                &x_full,
                None,
                HyperparamAccel::None,
                sweeps,
                best_k.0,
                best_k.1,
            );
            for &b in &[64usize, 128, 256, 512] {
                let (blk_res, blk_prof, blk_ms, _) = run_case(
                    &format!("Full B={b} sw={sweeps}"),
                    &all_samples,
                    &y_full,
                    &x_full,
                    Some(b),
                    HyperparamAccel::None,
                    sweeps,
                    best_k.0,
                    best_k.1,
                );
                let max_db = assert_block_contract(
                    &format!("Part2 B={b} sw={sweeps}"),
                    b,
                    Some(sweeps),
                    false,
                    &seq_res,
                    &blk_res,
                    &blk_prof,
                );
                println!(
                    "    -> vs Seq(CAVI,sw={sweeps}): {:.2}x (max_db={max_db:.2e}, elbo_drop={:.2e}, stop={:?})",
                    seq_ms / blk_ms,
                    blk_res.max_elbo_drop,
                    blk_res.stop_reason
                );
            }
        }

        println!("\n=== P1.3a-2c Part 3: 80% CV Unique Subset CAVI (8k/10k x 100k, sw=5/20, K={best_k:?}) ===");
        for &sweeps in &[5usize, 20] {
            let (ref_sub, _, seq_ms, _) = run_case(
                &format!("Sub80 Seq(CAVI) sw={sweeps}"),
                &sub_samples,
                &y_sub,
                &x_sub,
                None,
                HyperparamAccel::None,
                sweeps,
                best_k.0,
                best_k.1,
            );
            for &b in &[128usize, 256] {
                let (blk_sub, blk_prof, blk_ms, _) = run_case(
                    &format!("Sub80 B={b} sw={sweeps}"),
                    &sub_samples,
                    &y_sub,
                    &x_sub,
                    Some(b),
                    HyperparamAccel::None,
                    sweeps,
                    best_k.0,
                    best_k.1,
                );
                let max_db = assert_block_contract(
                    &format!("Part3 Sub80 B={b} sw={sweeps}"),
                    b,
                    Some(sweeps),
                    false,
                    &ref_sub,
                    &blk_sub,
                    &blk_prof,
                );
                println!(
                    "    -> vs Sub80 Seq(CAVI,sw={sweeps}): {:.2}x (max_db={max_db:.2e}, elbo_drop={:.2e})",
                    seq_ms / blk_ms,
                    blk_sub.max_elbo_drop
                );
            }
        }

        println!("\n=== P1.3a-2c Part 4: SQUAREM (HyperparamAccel::SquaremPi) Full & 80% CV Subset (B=128, max_iter=20, K={best_k:?}) ===");
        for (tag, samples, y, x) in [
            ("Full", &all_samples[..], &y_full[..], &x_full[..]),
            ("Sub80", &sub_samples[..], &y_sub[..], &x_sub[..]),
        ] {
            let (seq_sq, _, seq_ms, _) = run_case(
                &format!("{tag} Seq+SQ it=20"),
                samples,
                y,
                x,
                None,
                HyperparamAccel::SquaremPi,
                20,
                best_k.0,
                best_k.1,
            );
            let (blk_sq, blk_prof, blk_ms, _) = run_case(
                &format!("{tag} B=128+SQ it=20"),
                samples,
                y,
                x,
                Some(128),
                HyperparamAccel::SquaremPi,
                20,
                best_k.0,
                best_k.1,
            );
            let max_db = assert_block_contract(
                &format!("Part4 {tag} B=128+SQ"),
                128,
                None,
                true,
                &seq_sq,
                &blk_sq,
                &blk_prof,
            );
            println!(
                "    -> {tag} B=128+SQ vs Seq+SQ: {:.2}x | full_sw={} sq_trials={} sq_acc={} sq_rej={} max_db={max_db:.2e} max_elbo_drop={:.2e} stop={:?}",
                seq_ms / blk_ms,
                blk_sq.full_sweeps,
                blk_sq.squarem_trial_sweeps,
                blk_sq.squarem_accepted_steps,
                blk_sq.squarem_rejected_steps,
                blk_sq.max_elbo_drop,
                blk_sq.stop_reason
            );
        }
    }

    #[test]
    fn test_31_p13a2c_subset_squarem_rollback_and_residual_parity() {
        use rand::Rng;

        struct EnvRestoreGuard {
            key: &'static str,
            prev: Option<std::ffi::OsString>,
        }
        impl Drop for EnvRestoreGuard {
            fn drop(&mut self) {
                match &self.prev {
                    Some(v) => std::env::set_var(self.key, v),
                    None => std::env::remove_var(self.key),
                }
            }
        }
        let _env_lock = crate::bayes::BAYES_FUSED_2BIT_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _fused_guard = EnvRestoreGuard {
            key: "JX_BAYES_FUSED_2BIT",
            prev: std::env::var_os("JX_BAYES_FUSED_2BIT"),
        };
        std::env::set_var("JX_BAYES_FUSED_2BIT", "1");

        // Non-multiple-of-4 n_total with 80% unique CV subset to exercise hoisted scatter/gather,
        // non-train zeroing, and SQUAREM trial / accept / reject residual rebuild.
        let n_total = 257usize;
        let p = 192usize;
        let bps = n_total.div_ceil(4);
        let mut rng = StdRng::seed_from_u64(3101);
        let mut packed = vec![0u8; p * bps];
        let row_flip = vec![false; p];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        for j in 0..p {
            let row = &mut packed[j * bps..(j + 1) * bps];
            let mut sum = 0u64;
            let mut sum_sq = 0u64;
            for (bi, byte) in row.iter_mut().enumerate() {
                let mut v = rng.random::<u8>();
                for shift in [0u8, 2, 4, 6] {
                    if ((v >> shift) & 3) == 1 {
                        v ^= 1 << shift;
                    }
                }
                *byte = v;
                let base = bi * 4;
                for k in 0..4 {
                    if base + k < n_total {
                        let d = match (v >> (k * 2)) & 3 {
                            0 => 0u64,
                            2 => 1u64,
                            3 => 2u64,
                            _ => 0u64,
                        };
                        sum += d;
                        sum_sq += d * d;
                    }
                }
            }
            let mean = (sum as f64) / (n_total as f64);
            let var = (sum_sq as f64) / (n_total as f64) - mean * mean;
            row_mean[j] = mean as f32;
            row_inv_sd[j] = if var > 1e-12 {
                (1.0 / var.sqrt()) as f32
            } else {
                0.0
            };
        }
        let sub_samples: Vec<usize> = (0..n_total).filter(|i| i % 5 != 0).collect();
        let y_sub: Vec<f64> = (0..sub_samples.len())
            .map(|_| rng.random_range(-2.0..2.0))
            .collect();
        let x_sub = vec![1.0_f64; sub_samples.len()];

        let run = |block_gs: Option<usize>| {
            let mut src = BayesPackedSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let mut backend = PackedBayesBackend::new(
                &mut src,
                n_total,
                p,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                None,
                &sub_samples,
                Some(64),
                None,
            )
            .expect("backend");
            let cfg = BayesRViConfig {
                max_iter: 30,
                block_gs_size: block_gs,
                hyperparam_accel: HyperparamAccel::SquaremPi,
                elbo_abs_tol: 0.0,
                elbo_rel_tol: 0.0,
                beta_tol: 0.0,
                ..BayesRViConfig::default()
            };
            VI_PROFILE.with(|c| *c.borrow_mut() = Some(BayesRViProfileTimings::default()));
            let res = bayesr_vi_core_impl(&mut backend, None, &y_sub, &x_sub, 1, &cfg).expect("vi");
            let prof = VI_PROFILE.with(|c| c.borrow_mut().take().unwrap_or_default());
            (res, prof)
        };

        let (seq_res, _) = run(None);
        let (blk_res, blk_prof) = run(Some(32));

        assert_eq!(blk_prof.backend, Some(ViProfileBackend::Fused2Bit));
        assert_eq!(blk_prof.effective_block_size, 32);
        assert!(blk_res.gram_cache_bytes > 0 && blk_prof.gram_precompute_ns > 0);
        let max_db = strict_max_abs_diff(&seq_res.beta, &blk_res.beta).expect("finite beta");
        assert!(max_db < 1e-10, "Sub80 SQUAREM max_db={max_db:.3e}");
        assert!(
            blk_res.max_elbo_drop.is_finite() && blk_res.max_elbo_drop <= 1e-8,
            "Sub80 SQUAREM max_elbo_drop={:.3e}",
            blk_res.max_elbo_drop
        );
        assert!(
            blk_res.squarem_trial_sweeps > 0,
            "expected SQUAREM trial sweeps > 0"
        );
        assert!(
            blk_res.squarem_rejected_steps > 0,
            "expected SQUAREM rejection rollback to be exercised"
        );
        assert!(
            blk_res.squarem_rejected_steps > 0,
            "expected SQUAREM rejection rollback to be exercised"
        );
        assert_eq!(blk_res.full_sweeps, seq_res.full_sweeps);
        assert_eq!(blk_res.squarem_trial_sweeps, seq_res.squarem_trial_sweeps);
        assert_eq!(
            blk_res.squarem_accepted_steps,
            seq_res.squarem_accepted_steps
        );
        assert_eq!(
            blk_res.squarem_rejected_steps,
            seq_res.squarem_rejected_steps
        );
        assert_eq!(blk_res.stop_reason, seq_res.stop_reason);
    }

    #[test]
    fn test_32_hybrid_vi_dense_and_packed_parity_and_covariates() {
        let n = 120usize;
        let p = 180usize;
        let mut rng = StdRng::seed_from_u64(202605);
        // Generate correlated 2-bit genotypes (codes 0, 2, 3 -> dosage 0, 1, 2)
        let bps = n.div_ceil(4);
        let mut packed = vec![0u8; p * bps];
        let mut raw_dosage = vec![0.0_f64; p * n];
        for j in 0..p {
            let af = 0.15 + 0.35 * rng.random::<f64>();
            for i in 0..n {
                let d = if j > 0 && j % 6 != 0 && rng.random::<f64>() < 0.7 {
                    raw_dosage[(j - 1) * n + i]
                } else {
                    let a1 = if rng.random::<f64>() < af { 1.0 } else { 0.0 };
                    let a2 = if rng.random::<f64>() < af { 1.0 } else { 0.0 };
                    a1 + a2
                };
                raw_dosage[j * n + i] = d;
                let code: u8 = match d as u8 {
                    0 => 0,
                    1 => 2,
                    _ => 3,
                };
                packed[j * bps + (i >> 2)] |= code << ((i & 3) << 1);
            }
        }
        let mut row_flip = vec![false; p];
        let mut row_mean = vec![0.0_f32; p];
        let mut row_inv_sd = vec![0.0_f32; p];
        let mut m_dense = vec![0.0_f32; p * n];
        for j in 0..p {
            let row = &raw_dosage[j * n..(j + 1) * n];
            let mean = row.iter().sum::<f64>() / (n as f64);
            let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n as f64);
            let inv_sd = if var > 1e-12 { 1.0 / var.sqrt() } else { 1.0 };
            row_flip[j] = false;
            row_mean[j] = mean as f32;
            row_inv_sd[j] = inv_sd as f32;
            for i in 0..n {
                m_dense[j * n + i] = ((row[i] - mean) * inv_sd) as f32;
            }
        }

        // Mixed polygenic + 4 QTL phenotype with q=3 covariates
        let q = 3usize;
        let mut x = vec![0.0_f64; n * q];
        for i in 0..n {
            x[i * q] = 1.0;
            x[i * q + 1] = rng.sample(StandardNormal);
            x[i * q + 2] = rng.sample(StandardNormal);
        }
        let alpha_true = [2.5, -0.8, 1.2];
        let mut beta_true = vec![0.0_f64; p];
        for j in 0..p {
            beta_true[j] = 0.04 * rng.sample::<f64, _>(StandardNormal);
        }
        for &qtl in &[10usize, 50, 100, 150] {
            beta_true[qtl] += 0.9;
        }
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut yi = alpha_true[0] * x[i * q]
                + alpha_true[1] * x[i * q + 1]
                + alpha_true[2] * x[i * q + 2];
            for j in 0..p {
                yi += (m_dense[j * n + i] as f64) * beta_true[j];
            }
            yi += 0.8 * rng.sample::<f64, _>(StandardNormal);
            y[i] = yi;
        }

        let cfg = BayesRViConfig::default();
        let dense_res = bayesr_vi_dense_dispatch(BayesRSolver::HybridVi, &m_dense, &y, &x, q, &cfg)
            .expect("dense HybridVi failed");
        assert_eq!(dense_res.solver, BayesRSolver::HybridVi);
        assert_eq!(dense_res.alpha.len(), q);
        assert_eq!(dense_res.beta.len(), p);
        assert!(dense_res.beta.iter().all(|v| v.is_finite()));
        assert!(dense_res.alpha.iter().all(|v| v.is_finite()));
        assert!(dense_res.h2_mean > 0.0 && dense_res.h2_mean < 1.0);
        assert!(dense_res.vare.is_finite() && dense_res.vare > 0.0);

        let sample_idx: Vec<usize> = (0..n).collect();
        let mut source = BayesPackedSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let packed_res = bayesr_vi_packed_core_impl_with_solver(
            BayesRSolver::HybridVi,
            &mut source,
            n,
            &y,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            None,
            &sample_idx,
            &x,
            q,
            &cfg,
            Some(64),
            None,
        )
        .expect("packed HybridVi failed");
        assert_eq!(packed_res.solver, BayesRSolver::HybridVi);
        let max_beta_diff = dense_res
            .beta
            .iter()
            .zip(packed_res.beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_beta_diff < 1e-6,
            "dense vs packed HybridVi beta diff too large: {max_beta_diff:.3e}"
        );
        let max_alpha_diff = dense_res
            .alpha
            .iter()
            .zip(packed_res.alpha.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_alpha_diff < 1e-6,
            "dense vs packed HybridVi alpha diff too large: {max_alpha_diff:.3e}"
        );
    }

    #[test]
    fn test_33_hybrid_vi_parse_and_fallback_contract() {
        assert_eq!(
            BayesRSolver::parse("hybrid_vi").unwrap(),
            BayesRSolver::HybridVi
        );
        assert_eq!(
            BayesRSolver::parse("whitened-vi").unwrap(),
            BayesRSolver::HybridVi
        );
        assert_eq!(BayesRSolver::HybridVi.as_str(), "hybrid_vi");

        // Tiny n < 4 must gracefully fall back to standard Vi without error
        let n = 3usize;
        let m = vec![
            -1.0_f32, 0.0, 1.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, -1.0, 1.0, 0.0, 1.0, 0.0, -1.0,
        ];
        let y = vec![0.5, 1.0, 1.5];
        let x = vec![1.0; n];
        let cfg = BayesRViConfig {
            max_iter: 20,
            ..BayesRViConfig::default()
        };
        let res = bayesr_vi_dense_dispatch(BayesRSolver::HybridVi, &m, &y, &x, 1, &cfg)
            .expect("tiny-n HybridVi fallback failed");
        assert_eq!(res.solver, BayesRSolver::Vi);
        assert!(res.beta.iter().all(|v| v.is_finite()));
    }
}
