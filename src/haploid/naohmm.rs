//! Noise-Adaptive Open-Set Hidden Markov Model (NAOHMM) for multi-parent
//! ancestry inference (`--ancestry-model naohmm`).
//!
//! Key mathematical invariants:
//! 1. **Aligned Known vs Unknown emissions over the same observed markers**:
//!    For every target-observed marker `m` in step `t` with target allele `x_m`
//!    and panel background allele frequency `q_m = P_bg(x_m)`:
//!      - Under Unknown `U`: `log P(x_m | U) = ln(q_m)`.
//!      - Under Known founder `k`: `ln(1 - eps)` on match, `ln(eps)` on mismatch,
//!        and `ln(q_m)` (neutral 0 LLR) when founder `k` is missing at `m`.
//!    Subtracting the shared step constant `sum_{m in O_tgt} ln(q_m)` leaves all
//!    HMM posteriors mathematically identical while giving exact POPCNT-accelerated
//!    frequency-aware log-likelihood ratios `ell_t(k) - ell_t(U)`.
//! 2. **Frequency-preserving overdispersion (`rho >= 0`)**:
//!    Step log-likelihoods are scaled by `alpha_t(rho) = 1 / (1 + rho * max(0, n_t - 1))`
//!    using the shared target observation count `n_t`, so:
//!      - `rho = 0` recovers exact independent-site frequency-aware LLR.
//!      - `rho > 0` caps variance inflation on dense LD WGS while still strictly
//!        distinguishing rare-allele vs common-allele zero-mismatch windows.
//! 3. **Normalized Li-Stephens + Open-Set transitions with `K`-invariant `pi_U`**:
//!    `T_t(i -> j) = (1 - s_t) * I[i == j] + s_t * pi_j`, where `pi_U = naohmm_unknown_prior`
//!    and `pi_k = (1 - pi_U) / K`, running exact Forward-Backward in `O(T * K)`.
//! 4. **Four-state classification & parent-level track merging**:
//!    `Missing` (no target observations) -> `Out-of-panel` (`P(U) >= tau_U`) ->
//!    merge haplotype tracks per reference parent -> `Ambiguous` (margin `< delta`
//!    or top parent posterior `< naohmm_min_posterior`, default `0.75`; emitted as MAP
//!    `Known` with calibrated `confidence` when `naohmm_emit_ambiguous_map = true`,
//!    the default) -> `Known` with physical-length-weighted mean step marginal
//!    posterior as segment `confidence`.

use super::ancestry::{
    build_genetic_step_ranges, build_union_breakpoint_sparse_matrix, ChromosomeAncestryBinsSparse,
    HaplotypeMajorBits,
};
use super::pbwt::scan_chromosome_seeds_cancellable;
use super::phasing::SampleHaplotypeLayout;
use super::types::{
    AncestrySegment, BitHaplotypeMatrix, DivergentSegment, HaploidIbdConfig, NaohmmDecodeMode,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

const FREQ_CLAMP_MIN: f64 = 0.01;
const FREQ_CLAMP_MAX: f64 = 0.99;
const FREQ_PLANE_BITS: usize = 10;
const FREQ_PLANE_SCALE: f64 = 128.0; // 1/128 resolution (~0.0039 nat max error), max 7.992 > ln(100)=4.605
const BURST_ERR_RATE: f64 = 0.12;
const NEAR_BG_HALF_WIN_CM: f64 = 1.0;
const NEAR_BG_MIN_DIV: f64 = 0.02;
const NEAR_BG_MIN_LORO_COMP: u32 = 16;
const NEAR_BG_MAX_REF_SUBSET: usize = 64;
const AMBIGUOUS_MAP_STICKY_SWITCH_CM: f64 = 0.50;

fn merge_sorted_intervals(mut intervals: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    intervals.retain(|&(s, e)| s <= e);
    if intervals.is_empty() {
        return intervals;
    }
    intervals.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut() {
            if s <= last.1.saturating_add(1) {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

fn complement_intervals(span_start: u64, span_end: u64, covered: &[(u64, u64)]) -> Vec<(u64, u64)> {
    if span_start > span_end {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cursor = span_start;
    for &(s, e) in covered {
        if e < span_start {
            continue;
        }
        if s > span_end {
            break;
        }
        let cs = s.max(span_start);
        let ce = e.min(span_end);
        if cs > cursor {
            out.push((cursor, cs - 1));
        }
        if ce >= span_end {
            return out;
        }
        cursor = ce.saturating_add(1);
    }
    if cursor <= span_end {
        out.push((cursor, span_end));
    }
    out
}

fn intersect_intervals_bp(a: &[(u64, u64)], b: &[(u64, u64)]) -> u64 {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut total = 0u64;
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo <= hi {
            total = total.saturating_add(hi.saturating_sub(lo).saturating_add(1));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    total
}

#[inline]
fn is_cancelled(cancelled: Option<&AtomicBool>) -> bool {
    cancelled
        .map(|flag| flag.load(Ordering::Relaxed))
        .unwrap_or(false)
}

/// Validated core parameters for `naohmm`.
#[derive(Debug, Clone, Copy)]
pub struct NaohmmCoreConfig {
    pub base_err: f64,
    pub unknown_prior: f64,
    pub overdispersion: f64,
    pub recomb_rate: f64,
    pub unknown_threshold: f64,
    pub ambiguity_margin: f64,
    pub min_posterior: f64,
    pub burst_prob: f64,
    pub unknown_llr_bias: f64,
    pub min_switch_cm: f64,
    pub emit_ambiguous_map: bool,
    pub max_adaptive_err: f64,
    pub decode_mode: NaohmmDecodeMode,
    pub decode_switch_cost: f64,
    pub near_bg_weight: f64,
}

impl NaohmmCoreConfig {
    pub fn from_ibd_config(config: &HaploidIbdConfig) -> Result<Self, String> {
        let base_err = config.ancestry_error_rate;
        if !base_err.is_finite() || base_err <= 0.0 || base_err >= 0.25 {
            return Err(format!(
                "ancestry_error_rate must be in (0, 0.25), got {base_err}"
            ));
        }
        let unknown_prior = config.naohmm_unknown_prior;
        if !unknown_prior.is_finite() || unknown_prior <= 0.0 || unknown_prior >= 1.0 {
            return Err(format!(
                "naohmm_unknown_prior must be in (0, 1), got {unknown_prior}"
            ));
        }
        let overdispersion = config.naohmm_overdispersion;
        if !overdispersion.is_finite() || overdispersion < 0.0 {
            return Err(format!(
                "naohmm_overdispersion must be finite and >= 0, got {overdispersion}"
            ));
        }
        let recomb_rate = config.naohmm_recomb_rate;
        if !recomb_rate.is_finite() || recomb_rate <= 0.0 {
            return Err(format!(
                "naohmm_recomb_rate must be finite and > 0, got {recomb_rate}"
            ));
        }
        let unknown_threshold = config.naohmm_unknown_threshold;
        if !unknown_threshold.is_finite() || unknown_threshold <= 0.0 || unknown_threshold >= 1.0 {
            return Err(format!(
                "naohmm_unknown_threshold must be in (0, 1), got {unknown_threshold}"
            ));
        }
        let ambiguity_margin = config.naohmm_ambiguity_margin;
        if !ambiguity_margin.is_finite() || ambiguity_margin < 0.0 || ambiguity_margin >= 1.0 {
            return Err(format!(
                "naohmm_ambiguity_margin must be in [0, 1), got {ambiguity_margin}"
            ));
        }
        let min_posterior = config.naohmm_min_posterior;
        if !min_posterior.is_finite() || min_posterior <= 0.0 || min_posterior >= 1.0 {
            return Err(format!(
                "naohmm_min_posterior must be in (0, 1), got {min_posterior}"
            ));
        }
        let burst_prob = config.naohmm_burst_prob;
        if !burst_prob.is_finite() || burst_prob < 0.0 || burst_prob >= 0.5 {
            return Err(format!(
                "naohmm_burst_prob must be in [0, 0.5), got {burst_prob}"
            ));
        }
        let unknown_llr_bias = config.naohmm_unknown_llr_bias;
        if !unknown_llr_bias.is_finite() || unknown_llr_bias < 0.0 {
            return Err(format!(
                "naohmm_unknown_llr_bias must be finite and >= 0, got {unknown_llr_bias}"
            ));
        }
        let min_switch_cm = config.naohmm_min_switch_cm;
        if !min_switch_cm.is_finite() || min_switch_cm < 0.0 {
            return Err(format!(
                "naohmm_min_switch_cm must be finite and >= 0, got {min_switch_cm}"
            ));
        }
        let max_adaptive_err = config.naohmm_max_adaptive_err;
        if !max_adaptive_err.is_finite() || !(0.0..=0.20).contains(&max_adaptive_err) {
            return Err(format!(
                "naohmm_max_adaptive_err must be in [0, 0.20], got {max_adaptive_err}"
            ));
        }
        let decode_switch_cost = config.naohmm_decode_switch_cost;
        if !decode_switch_cost.is_finite() || decode_switch_cost < 0.0 {
            return Err(format!(
                "naohmm_decode_switch_cost must be finite and >= 0, got {decode_switch_cost}"
            ));
        }
        let near_bg_weight = config.naohmm_near_bg_weight;
        if !near_bg_weight.is_finite() || !(0.0..1.0).contains(&near_bg_weight) {
            return Err(format!(
                "naohmm_near_bg_weight must be in [0, 1), got {near_bg_weight}"
            ));
        }
        Ok(Self {
            base_err,
            unknown_prior,
            overdispersion,
            recomb_rate,
            unknown_threshold,
            ambiguity_margin,
            min_posterior,
            burst_prob,
            unknown_llr_bias,
            min_switch_cm,
            emit_ambiguous_map: config.naohmm_emit_ambiguous_map,
            max_adaptive_err,
            decode_mode: config.naohmm_decode,
            decode_switch_cost,
            near_bg_weight,
        })
    }
}

/// Per-sample 4-state diagnostic accumulators across chromosomes for `naohmm`.
#[derive(Debug, Clone, Default)]
pub struct NaohmmSampleDiagnosticAcc {
    pub total_bp: f64,
    pub known_bp: f64,
    pub out_of_panel_bp: f64,
    pub ambiguous_bp: f64,
    pub missing_bp: f64,
    pub weighted_known_conf: f64,
    pub weighted_unknown_post: f64,
    pub observed_bp: f64,
    pub hap_err_rate_sum: f64,
    pub n_tracks: u32,
}

impl NaohmmSampleDiagnosticAcc {
    pub fn add_assign(&mut self, other: &Self) {
        self.total_bp += other.total_bp;
        self.known_bp += other.known_bp;
        self.out_of_panel_bp += other.out_of_panel_bp;
        self.ambiguous_bp += other.ambiguous_bp;
        self.missing_bp += other.missing_bp;
        self.weighted_known_conf += other.weighted_known_conf;
        self.weighted_unknown_post += other.weighted_unknown_post;
        self.observed_bp += other.observed_bp;
        self.hap_err_rate_sum += other.hap_err_rate_sum;
        self.n_tracks = self.n_tracks.saturating_add(other.n_tracks);
    }
}

/// Read-only per-step marginal posterior record exported when
/// `--naohmm-write-step-posteriors` is enabled.
#[derive(Debug, Clone, PartialEq)]
pub struct NaohmmStepPosteriorRecord {
    pub target_sample: u32,
    pub hap: u8,
    pub chrom_idx: u16,
    pub start_bp: u64,
    pub end_bp: u64,
    pub start_cm: f32,
    pub end_cm: f32,
    pub n_obs: u32,
    /// Raw step classification prior to MAP ambiguity release:
    /// `0` = KNOWN, `1` = OUT_OF_PANEL, `2` = AMBIGUOUS, `3` = MISSING.
    pub raw_state: u8,
    /// MAP parent sample index (or `u32::MAX` when `MISSING` or no active candidates).
    pub map_parent_sample: u32,
    /// Marginal posterior of `map_parent_sample` (summed across parent haplotypes).
    pub map_posterior: f32,
    /// Runner-up parent marginal posterior.
    pub second_posterior: f32,
    /// Marginal Unknown posterior `P(U)` at this step.
    pub unknown_posterior: f32,
}

/// Output of `paint_chromosome_naohmm_cancellable`.
pub struct NaohmmChromOutput {
    pub segments: Vec<AncestrySegment>,
    pub divergent_segments: Vec<DivergentSegment>,
    pub bins: ChromosomeAncestryBinsSparse,
    pub sample_diagnostics: Vec<NaohmmSampleDiagnosticAcc>,
    pub step_posteriors: Vec<NaohmmStepPosteriorRecord>,
}

/// 10-bit fixed-point (`1/128` resolution) bitplanes storing `ln(1 / q_m(a))`
/// for alleles `a in {0, 1}`, computed from empirical reference panel frequencies.
struct BgInvFreqPlanes {
    w0_planes: [Vec<u64>; FREQ_PLANE_BITS],
    w1_planes: [Vec<u64>; FREQ_PLANE_BITS],
}

impl BgInvFreqPlanes {
    fn from_reference_panel(matrix: &BitHaplotypeMatrix, n_ref_haps: usize) -> Self {
        let n_markers = matrix.n_markers;
        let words_per_hap = n_markers.div_ceil(64);
        let stride = matrix.words_per_marker;
        let ref_full_words = n_ref_haps / 64;
        let ref_rem = n_ref_haps & 63;
        let ref_tail_mask = if ref_rem == 0 {
            0u64
        } else {
            (1u64 << ref_rem) - 1
        };
        let max_q = ((1u32 << FREQ_PLANE_BITS) - 1) as f64;

        let per_word: Vec<([u64; FREQ_PLANE_BITS], [u64; FREQ_PLANE_BITS])> = (0..words_per_hap)
            .into_par_iter()
            .map(|w_idx| {
                let m_start = w_idx * 64;
                let m_len = (n_markers - m_start).min(64);
                let mut w0 = [0u64; FREQ_PLANE_BITS];
                let mut w1 = [0u64; FREQ_PLANE_BITS];
                for bit in 0..m_len {
                    let m = m_start + bit;
                    let row_off = m * stride;
                    let mut obs_ref = 0u32;
                    let mut c1 = 0u32;
                    for rw in 0..ref_full_words {
                        let valid = !matrix.missing_bits[row_off + rw];
                        obs_ref += valid.count_ones();
                        c1 += (matrix.allele_bits[row_off + rw] & valid).count_ones();
                    }
                    if ref_rem != 0 {
                        let valid = !matrix.missing_bits[row_off + ref_full_words] & ref_tail_mask;
                        obs_ref += valid.count_ones();
                        c1 += (matrix.allele_bits[row_off + ref_full_words] & valid).count_ones();
                    }
                    let p1 = if obs_ref > 0 {
                        ((c1 as f64 + 0.5) / (obs_ref as f64 + 1.0))
                            .clamp(FREQ_CLAMP_MIN, FREQ_CLAMP_MAX)
                    } else {
                        0.5
                    };
                    let p0 = 1.0 - p1;
                    let q0 = ((1.0 / p0).ln() * FREQ_PLANE_SCALE)
                        .round()
                        .clamp(0.0, max_q) as u32;
                    let q1 = ((1.0 / p1).ln() * FREQ_PLANE_SCALE)
                        .round()
                        .clamp(0.0, max_q) as u32;
                    let bit_mask = 1u64 << bit;
                    for b in 0..FREQ_PLANE_BITS {
                        if (q0 >> b) & 1 != 0 {
                            w0[b] |= bit_mask;
                        }
                        if (q1 >> b) & 1 != 0 {
                            w1[b] |= bit_mask;
                        }
                    }
                }
                (w0, w1)
            })
            .collect();

        let mut w0_planes = std::array::from_fn(|_| vec![0u64; words_per_hap]);
        let mut w1_planes = std::array::from_fn(|_| vec![0u64; words_per_hap]);
        for (w_idx, (w0, w1)) in per_word.into_iter().enumerate() {
            for b in 0..FREQ_PLANE_BITS {
                w0_planes[b][w_idx] = w0[b];
                w1_planes[b][w_idx] = w1[b];
            }
        }
        Self {
            w0_planes,
            w1_planes,
        }
    }

    /// Count `(comparable, mismatches, sum_inv_log_q)` over `[start_marker, end_marker)`
    /// where `sum_inv_log_q = sum_{m in O_tgt ∩ O_ref} ln(1 / q_m(x_m))`.
    #[inline]
    fn step_freq_stats(
        &self,
        hap_major: &HaplotypeMajorBits,
        tgt_col: usize,
        ref_col: usize,
        start_marker: usize,
        end_marker: usize,
    ) -> (u32, u32, f64) {
        if start_marker >= end_marker || hap_major.words_per_hap == 0 {
            return (0, 0, 0.0);
        }
        let base_a = tgt_col * hap_major.words_per_hap;
        let base_b = ref_col * hap_major.words_per_hap;
        let w_start = start_marker >> 6;
        let w_end = (end_marker - 1) >> 6;
        let start_mask = !0u64 << (start_marker & 63);
        let end_rem = end_marker & 63;
        let end_mask = if end_rem == 0 {
            !0u64
        } else {
            (1u64 << end_rem) - 1
        };

        let all_a = &hap_major.allele_words[base_a..base_a + hap_major.words_per_hap];
        let all_b = &hap_major.allele_words[base_b..base_b + hap_major.words_per_hap];
        let miss_a = &hap_major.missing_words[base_a..base_a + hap_major.words_per_hap];
        let miss_b = &hap_major.missing_words[base_b..base_b + hap_major.words_per_hap];

        let mut comp = 0u32;
        let mut mis = 0u32;
        let mut qsum = 0u64;
        let mut accum_word = |w: usize, mask: u64| {
            let valid = !(miss_a[w] | miss_b[w]) & mask;
            if valid == 0 {
                return;
            }
            comp += valid.count_ones();
            mis += ((all_a[w] ^ all_b[w]) & valid).count_ones();
            let v1 = valid & all_a[w];
            let v0 = valid & !all_a[w];
            for b in 0..FREQ_PLANE_BITS {
                let bits = (v0 & self.w0_planes[b][w]) | (v1 & self.w1_planes[b][w]);
                qsum += (bits.count_ones() as u64) << b;
            }
        };

        if w_start == w_end {
            accum_word(w_start, start_mask & end_mask);
        } else {
            accum_word(w_start, start_mask);
            for w in (w_start + 1)..w_end {
                accum_word(w, !0u64);
            }
            accum_word(w_end, end_mask);
        }
        (comp, mis, qsum as f64 / FREQ_PLANE_SCALE)
    }
}

/// Count how many markers in `[start_marker, end_marker)` are observed on `hap`.
#[inline]
fn count_observed_markers(
    hap_major: &HaplotypeMajorBits,
    hap: usize,
    start_marker: usize,
    end_marker: usize,
) -> u32 {
    if start_marker >= end_marker || hap_major.words_per_hap == 0 {
        return 0;
    }
    let base = hap * hap_major.words_per_hap;
    let w_start = start_marker >> 6;
    let w_end = (end_marker - 1) >> 6;
    let start_mask = !0u64 << (start_marker & 63);
    let end_rem = end_marker & 63;
    let end_mask = if end_rem == 0 {
        !0u64
    } else {
        (1u64 << end_rem) - 1
    };
    let miss = &hap_major.missing_words[base..base + hap_major.words_per_hap];
    if w_start == w_end {
        return (!miss[w_start] & start_mask & end_mask).count_ones();
    }
    let mut total = (!miss[w_start] & start_mask).count_ones();
    for w in (w_start + 1)..w_end {
        total += (!miss[w]).count_ones();
    }
    total += (!miss[w_end] & end_mask).count_ones();
    total
}

#[inline]
pub(crate) fn log_sum_exp2(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + ((a - m).exp() + (b - m).exp()).ln()
}

#[inline]
pub(crate) fn log_mean_exp(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut max_v = f64::NEG_INFINITY;
    for &v in vals {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return max_v;
    }
    let mut sum = 0.0f64;
    for &v in vals {
        sum += (v - max_v).exp();
    }
    max_v + (sum / vals.len() as f64).ln()
}

/// Compute per-step window-level leave-one-reference-out (LORO) median nearest-neighbor
/// biological divergence `d_t in [NEAR_BG_MIN_DIV, 0.49]` across the reference panel.
///
/// For each reference haplotype `r`, scans all cross-sample reference haplotypes `r'`
/// (`sample(r') != sample(r)`) over the centered `±1.0 cM` window around step `t` via
/// step prefix sums in `O(R^2 * T)` (bounded to at most 64 evenly strided reference
/// haplotypes for large panels). Returns `Ok(None)` when fewer than 2 distinct reference
/// samples have sufficient comparable markers, cleanly falling back to `U_indep`.
pub(crate) fn compute_window_loro_divergence(
    hap_major: &HaplotypeMajorBits,
    ref_layout: &SampleHaplotypeLayout,
    n_ref_haps: usize,
    step_ranges: &[(usize, usize)],
    cm_positions: &[f64],
    cancelled: Option<&AtomicBool>,
) -> Result<Option<Vec<f64>>, String> {
    let n_steps = step_ranges.len();
    if n_ref_haps < 2 || n_steps == 0 {
        return Ok(None);
    }

    let panel_haps: Vec<usize> = if n_ref_haps <= NEAR_BG_MAX_REF_SUBSET {
        (0..n_ref_haps).collect()
    } else {
        (0..NEAR_BG_MAX_REF_SUBSET)
            .map(|i| i * n_ref_haps / NEAR_BG_MAX_REF_SUBSET)
            .collect()
    };
    let panel_samples: Vec<u32> = panel_haps
        .iter()
        .map(|&h| ref_layout.hap_to_sample[h].0)
        .collect();
    let first_s = panel_samples[0];
    if panel_samples.iter().all(|&s| s == first_s) {
        return Ok(None);
    }

    let step_mid_cm: Vec<f64> = step_ranges
        .iter()
        .map(|&(s, e)| 0.5 * (cm_positions[s] + cm_positions[e - 1]))
        .collect();
    let mut win_l = vec![0usize; n_steps];
    let mut win_r = vec![0usize; n_steps];
    let mut l_ptr = 0usize;
    let mut r_ptr = 0usize;
    for t in 0..n_steps {
        let lo_cm = step_mid_cm[t] - NEAR_BG_HALF_WIN_CM;
        let hi_cm = step_mid_cm[t] + NEAR_BG_HALF_WIN_CM;
        while l_ptr < t && step_mid_cm[l_ptr] < lo_cm {
            l_ptr += 1;
        }
        while r_ptr < n_steps && step_mid_cm[r_ptr] <= hi_cm {
            r_ptr += 1;
        }
        win_l[t] = l_ptr;
        win_r[t] = r_ptr.max(t + 1);
    }

    let r_len = panel_haps.len();
    let per_ref: Result<Vec<(Vec<f64>, f64)>, String> = (0..r_len)
        .into_par_iter()
        .map(|i| -> Result<(Vec<f64>, f64), String> {
            if is_cancelled(cancelled) {
                return Err("Interrupted".to_owned());
            }
            let h_i = panel_haps[i];
            let s_i = panel_samples[i];
            let mut nn_min = vec![f64::INFINITY; n_steps];
            let mut chrom_nn = f64::INFINITY;
            let mut pref_c = vec![0u32; n_steps + 1];
            let mut pref_m = vec![0u32; n_steps + 1];

            for j in 0..r_len {
                if panel_samples[j] == s_i {
                    continue;
                }
                if (j & 7) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_owned());
                }
                let h_j = panel_haps[j];
                pref_c[0] = 0;
                pref_m[0] = 0;
                for (t, &(m_start, m_end)) in step_ranges.iter().enumerate() {
                    let (c, m) = hap_major.count_mismatches(h_i, h_j, m_start, m_end);
                    pref_c[t + 1] = pref_c[t].saturating_add(c);
                    pref_m[t + 1] = pref_m[t].saturating_add(m);
                }
                let tot_c = pref_c[n_steps];
                if tot_c >= NEAR_BG_MIN_LORO_COMP {
                    let r_chrom = pref_m[n_steps] as f64 / tot_c as f64;
                    if r_chrom < chrom_nn {
                        chrom_nn = r_chrom;
                    }
                }
                for t in 0..n_steps {
                    let wc = pref_c[win_r[t]].saturating_sub(pref_c[win_l[t]]);
                    if wc >= NEAR_BG_MIN_LORO_COMP {
                        let wm = pref_m[win_r[t]].saturating_sub(pref_m[win_l[t]]);
                        let rate = wm as f64 / wc as f64;
                        if rate < nn_min[t] {
                            nn_min[t] = rate;
                        }
                    }
                }
            }
            Ok((nn_min, chrom_nn))
        })
        .collect();
    let per_ref = per_ref?;

    let mut chrom_vals: Vec<f64> = per_ref
        .iter()
        .map(|(_, c)| *c)
        .filter(|c| c.is_finite())
        .collect();
    if chrom_vals.len() < 2 {
        return Ok(None);
    }
    chrom_vals.sort_by(|a, b| a.total_cmp(b));
    let cn = chrom_vals.len();
    let chrom_fallback =
        (0.5 * (chrom_vals[(cn - 1) / 2] + chrom_vals[cn / 2])).clamp(NEAR_BG_MIN_DIV, 0.49);

    let mut out = vec![chrom_fallback; n_steps];
    let mut buf: Vec<f64> = Vec::with_capacity(r_len);
    for t in 0..n_steps {
        buf.clear();
        for (nn_row, _) in &per_ref {
            let v = nn_row[t];
            if v.is_finite() {
                buf.push(v);
            }
        }
        if buf.len() >= 2 {
            buf.sort_by(|a, b| a.total_cmp(b));
            let bn = buf.len();
            let med = 0.5 * (buf[(bn - 1) / 2] + buf[bn / 2]);
            out[t] = med.clamp(NEAR_BG_MIN_DIV, 0.49);
        }
    }
    Ok(Some(out))
}

/// Dedicated per-haplotype adaptive noise estimator for `naohmm`.
///
/// Scans 1.0 cM coarse windows across the chromosome and identifies windows where
/// one reference founder clearly dominates the panel (`best_rate <= 0.35 * med_rate`
/// and `med_rate - best_rate >= 0.12`). Taking the marker-weighted lower quartile (`q25`)
/// of qualifying windows resists inflation from recombination-breakpoint windows on dense
/// 12M WGS while still allowing uniformly noisy samples to adapt up to `max_adaptive_err`,
/// and the `>= 20%` chromosome-coverage guardrail rescues partially-divergent chromosomes
/// while still pinning near-100% out-of-panel or contaminated samples at `base_err`.
pub(crate) fn estimate_naohmm_haplotype_error_rate(
    hap_major: &HaplotypeMajorBits,
    tgt_col: usize,
    candidates: &[usize],
    step_ranges: &[(usize, usize)],
    cm_positions: &[f64],
    base_err: f64,
    max_adaptive_err: f64,
) -> f64 {
    const COARSE_WIN_CM: f64 = 1.0;
    const MIN_WIN_COMP: u32 = 40;
    const MAX_MED_RATIO: f64 = 0.35;
    const MIN_MED_GAP: f64 = 0.12;

    if max_adaptive_err <= base_err || candidates.len() < 3 || step_ranges.is_empty() {
        return base_err;
    }
    // Keep the coarse-window qualification ceiling decoupled from low user caps
    // (minimum 0.06 matching `ancestry.rs`) so setting a modest `max_adaptive_err`
    // (e.g. 0.015) clamps noisy WGS samples to the cap rather than rejecting all
    // windows and collapsing back to `base_err`.
    let max_best_rate = (max_adaptive_err * 1.4).clamp(0.06, 0.25);
    let mut qual_windows: Vec<(f64, u64)> = Vec::new();
    let mut rates: Vec<(f64, u32)> = Vec::with_capacity(candidates.len());
    let mut total_obs_comp = 0u64;
    let mut qual_comp = 0u64;
    let mut n_obs_windows = 0usize;

    let n_steps = step_ranges.len();
    let mut s_idx = 0usize;
    while s_idx < n_steps {
        let m_start = step_ranges[s_idx].0;
        let start_cm = cm_positions[m_start];
        let mut e_idx = s_idx + 1;
        while e_idx < n_steps
            && (cm_positions[step_ranges[e_idx - 1].1 - 1] - start_cm) < COARSE_WIN_CM
        {
            e_idx += 1;
        }
        let m_end = step_ranges[e_idx - 1].1;
        rates.clear();
        for &ref_col in candidates {
            let (comp, mis) = hap_major.count_mismatches(tgt_col, ref_col, m_start, m_end);
            if comp >= MIN_WIN_COMP {
                rates.push((mis as f64 / comp as f64, comp));
            }
        }
        if rates.len() >= 3 {
            rates.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (best_rate, best_comp) = rates[0];
            let med_rate = rates[rates.len() / 2].0;
            n_obs_windows += 1;
            total_obs_comp = total_obs_comp.saturating_add(best_comp as u64);
            if best_rate <= max_best_rate
                && med_rate > 0.0
                && best_rate <= MAX_MED_RATIO * med_rate
                && (med_rate - best_rate) >= MIN_MED_GAP
            {
                qual_windows.push((best_rate, best_comp as u64));
                qual_comp = qual_comp.saturating_add(best_comp as u64);
            }
        }
        s_idx = e_idx;
    }

    if qual_windows.is_empty()
        || total_obs_comp == 0
        || (n_obs_windows > 2 && qual_windows.len() < 2)
        || qual_comp.saturating_mul(5) < total_obs_comp
    {
        return base_err;
    }
    qual_windows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let target_weight = qual_comp / 4;
    let mut acc = 0u64;
    let mut q25 = base_err;
    for &(rate, weight) in &qual_windows {
        acc = acc.saturating_add(weight);
        if acc >= target_weight {
            q25 = rate;
            break;
        }
    }
    q25.clamp(base_err, max_adaptive_err)
}

/// Compute step log-likelihood ratio `ell_t(k) - ell_t(U)` with overdispersion `rho >= 0`
/// and optional local error-burst mixture probability `burst_prob in [0, 0.5)`.
/// At `rho == 0.0`, this is identically the independent-site frequency-aware LLR.
#[inline]
pub(crate) fn step_overdispersed_llr(
    comp: u32,
    mis: u32,
    sum_inv_log_q: f64,
    n_tgt_obs: u32,
    err_rate: f64,
    overdispersion: f64,
    burst_prob: f64,
) -> f64 {
    if comp == 0 || n_tgt_obs == 0 {
        return 0.0;
    }
    let ln_match = (1.0 - err_rate).ln();
    let ln_mis_delta = ((1.0 - err_rate) / err_rate).ln();
    let raw_llr = sum_inv_log_q + (comp as f64) * ln_match - (mis as f64) * ln_mis_delta;
    if overdispersion <= 0.0 {
        return raw_llr;
    }
    let denom = 1.0 + overdispersion * (n_tgt_obs.saturating_sub(1) as f64);
    let llr_clean = raw_llr / denom;
    if burst_prob <= 0.0 {
        return llr_clean;
    }
    let b_err = BURST_ERR_RATE.max(err_rate);
    let b_ln_match = (1.0 - b_err).ln();
    let b_ln_mis_delta = ((1.0 - b_err) / b_err).ln();
    let raw_burst = sum_inv_log_q + (comp as f64) * b_ln_match - (mis as f64) * b_ln_mis_delta;
    let llr_burst = raw_burst / denom;
    log_sum_exp2(
        (1.0 - burst_prob).ln() + llr_clean,
        burst_prob.ln() + llr_burst,
    )
}

/// Scale-invariant calibrated step LLR subtracting `unknown_llr_bias * n_eff_t`.
/// At `unknown_llr_bias == 0.0`, this is bit-for-bit identical to `step_overdispersed_llr`.
#[inline]
pub(crate) fn step_calibrated_llr(
    comp: u32,
    mis: u32,
    sum_inv_log_q: f64,
    n_tgt_obs: u32,
    err_rate: f64,
    overdispersion: f64,
    burst_prob: f64,
    unknown_llr_bias: f64,
) -> f64 {
    if comp == 0 || n_tgt_obs == 0 {
        return 0.0;
    }
    let base_llr = step_overdispersed_llr(
        comp,
        mis,
        sum_inv_log_q,
        n_tgt_obs,
        err_rate,
        overdispersion,
        burst_prob,
    );
    if unknown_llr_bias <= 0.0 {
        return base_llr;
    }
    let n_eff = if overdispersion <= 0.0 {
        comp as f64
    } else {
        (comp as f64) / (1.0 + overdispersion * (n_tgt_obs.saturating_sub(1) as f64))
    };
    base_llr - unknown_llr_bias * n_eff
}

#[derive(Debug, Clone, Copy)]
enum StepDecision {
    Missing,
    OutOfPanel {
        unknown_post: f64,
    },
    Ambiguous {
        unknown_post: f64,
    },
    Known {
        parent_sample: u32,
        parent_hap: u8,
        parent_post: f64,
        tied_parents: u16,
        unknown_post: f64,
    },
}

/// Run exact `O(T * K)` normalized Forward-Backward on `(K + 1)` states
/// (`0..k` = candidate donors, `k` = Unknown) and return per-step posteriors
/// `gamma` (row-major `n_steps * (k + 1)`).
pub(crate) fn run_open_set_forward_backward(
    step_emit_llr: &[f64], // row-major `n_steps * k`; Unknown emission is identically 0.0
    n_steps: usize,
    k: usize,
    switch_probs: &[f64], // length `n_steps`, `switch_probs[t]` = transition switch prob from `t-1 -> t`
    unknown_prior: f64,
) -> Vec<f64> {
    let n_states = k + 1;
    let unknown_idx = k;
    if n_steps == 0 || k == 0 {
        return Vec::new();
    }
    let pi_known = (1.0 - unknown_prior) / (k as f64);
    let mut pi = vec![pi_known; n_states];
    pi[unknown_idx] = unknown_prior;

    // Forward pass: store normalized `alpha[t, s]` (`sum_s alpha[t, s] == 1.0`).
    let mut alpha = vec![0.0f64; n_steps * n_states];
    let mut log_buf = vec![0.0f64; n_states];
    for t in 0..n_steps {
        let emit_row = &step_emit_llr[t * k..(t + 1) * k];
        let mut max_log = f64::NEG_INFINITY;
        if t == 0 {
            for s in 0..n_states {
                let emit = if s < k { emit_row[s] } else { 0.0 };
                let lv = pi[s].ln() + emit;
                log_buf[s] = lv;
                if lv > max_log {
                    max_log = lv;
                }
            }
        } else {
            let prev = &alpha[(t - 1) * n_states..t * n_states];
            let sw = switch_probs[t];
            let stay = 1.0 - sw;
            for s in 0..n_states {
                let pred = (stay * prev[s] + sw * pi[s]).max(1e-300);
                let emit = if s < k { emit_row[s] } else { 0.0 };
                let lv = pred.ln() + emit;
                log_buf[s] = lv;
                if lv > max_log {
                    max_log = lv;
                }
            }
        }
        let mut norm = 0.0f64;
        let cur = &mut alpha[t * n_states..(t + 1) * n_states];
        for s in 0..n_states {
            let v = (log_buf[s] - max_log).exp();
            cur[s] = v;
            norm += v;
        }
        if norm > 0.0 && norm.is_finite() {
            let inv = 1.0 / norm;
            for v in cur.iter_mut() {
                *v *= inv;
            }
        } else {
            cur.copy_from_slice(&pi);
        }
    }

    // Backward pass in O(T * K) + exact marginal posteriors `gamma[t, s]`.
    let mut gamma = vec![0.0f64; n_steps * n_states];
    let mut beta_next = vec![1.0f64; n_states];
    let mut beta_curr = vec![0.0f64; n_states];
    let mut b_emit = vec![0.0f64; n_states];

    for t in (0..n_steps).rev() {
        let a_row = &alpha[t * n_states..(t + 1) * n_states];
        let g_row = &mut gamma[t * n_states..(t + 1) * n_states];
        let mut g_norm = 0.0f64;
        for s in 0..n_states {
            let v = a_row[s] * beta_next[s];
            g_row[s] = v;
            g_norm += v;
        }
        if g_norm > 0.0 && g_norm.is_finite() {
            let inv = 1.0 / g_norm;
            for v in g_row.iter_mut() {
                *v *= inv;
            }
        } else {
            g_row.copy_from_slice(a_row);
        }

        if t > 0 {
            let emit_row = &step_emit_llr[t * k..(t + 1) * k];
            let mut max_emit = 0.0f64; // Unknown emits 0.0
            for &e in emit_row {
                if e > max_emit {
                    max_emit = e;
                }
            }
            let mut pi_dot_b = 0.0f64;
            for s in 0..n_states {
                let emit = if s < k { emit_row[s] } else { 0.0 };
                let val = beta_next[s] * (emit - max_emit).exp();
                b_emit[s] = val;
                pi_dot_b += pi[s] * val;
            }
            let sw = switch_probs[t];
            let stay = 1.0 - sw;
            let mut b_norm = 0.0f64;
            for s in 0..n_states {
                let v = stay * b_emit[s] + sw * pi_dot_b;
                beta_curr[s] = v;
                b_norm += v;
            }
            if b_norm > 0.0 && b_norm.is_finite() {
                let inv = 1.0 / b_norm;
                for v in beta_curr.iter_mut() {
                    *v *= inv;
                }
            } else {
                beta_curr.fill(1.0 / n_states as f64);
            }
            std::mem::swap(&mut beta_next, &mut beta_curr);
        }
    }
    gamma
}

/// Minimum-expected-risk path decoding over parent-level merged marginal posteriors
/// inside a single contiguous `Known` run `[r_start..r_end)`.
///
/// Minimizes:
///   `sum_t delta_cm_t * (1 - g_t(p_t)) + switch_cost * sum_t 1[p_t != p_{t-1}]`
/// where bridged zero-observation steps (`step_tgt_obs[t] == 0`) contribute `0.0`
/// emission risk so they inherit the continuous parent without artificial penalty.
pub(crate) fn decode_known_run_min_risk_path(
    parent_gamma: &[f64],
    step_cm_lens: &[f64],
    step_tgt_obs: &[u32],
    r_start: usize,
    r_end: usize,
    n_parents: usize,
    switch_cost: f64,
) -> Vec<usize> {
    let run_len = r_end.saturating_sub(r_start);
    if run_len == 0 || n_parents == 0 {
        return Vec::new();
    }
    let mut dp_prev = vec![0.0f64; n_parents];
    let mut dp_curr = vec![0.0f64; n_parents];
    let mut backptr = vec![0u32; run_len * n_parents];

    let t0 = r_start;
    if step_tgt_obs[t0] > 0 {
        let g_row = &parent_gamma[t0 * n_parents..(t0 + 1) * n_parents];
        let w = step_cm_lens[t0];
        for p in 0..n_parents {
            dp_prev[p] = w * (1.0 - g_row[p]).max(0.0);
        }
    }

    for i in 1..run_len {
        let t = r_start + i;
        let mut best_prev_p = 0usize;
        let mut best_prev_val = dp_prev[0];
        for (p, &val) in dp_prev.iter().enumerate().skip(1) {
            if val < best_prev_val {
                best_prev_val = val;
                best_prev_p = p;
            }
        }
        let sw_total = best_prev_val + switch_cost;
        let obs = step_tgt_obs[t] > 0;
        let g_row = &parent_gamma[t * n_parents..(t + 1) * n_parents];
        let w = step_cm_lens[t];
        let bp_row = &mut backptr[i * n_parents..(i + 1) * n_parents];
        for p in 0..n_parents {
            let emit_risk = if obs {
                w * (1.0 - g_row[p]).max(0.0)
            } else {
                0.0
            };
            let stay_total = dp_prev[p];
            if sw_total < stay_total {
                dp_curr[p] = emit_risk + sw_total;
                bp_row[p] = best_prev_p as u32;
            } else {
                dp_curr[p] = emit_risk + stay_total;
                bp_row[p] = p as u32;
            }
        }
        std::mem::swap(&mut dp_prev, &mut dp_curr);
    }

    let mut best_end_p = 0usize;
    let mut best_end_val = dp_prev[0];
    for (p, &val) in dp_prev.iter().enumerate().skip(1) {
        if val < best_end_val {
            best_end_val = val;
            best_end_p = p;
        }
    }
    let mut path = vec![0usize; run_len];
    let mut cur = best_end_p;
    for i in (0..run_len).rev() {
        path[i] = cur;
        if i > 0 {
            cur = backptr[i * n_parents + cur] as usize;
        }
    }
    path
}

/// Flank-sticky minimum-expected-risk resolution strictly inside a contiguous
/// in-panel `Ambiguous` run `[r_start..r_end)` when `naohmm_emit_ambiguous_map` is enabled.
///
/// Minimizes:
///   `switch_cost * 1[left_anchor != Some(p_0)]`
///   `+ sum_t delta_cm_t * (1 - g_t(p_t))`
///   `+ switch_cost * sum_t 1[p_t != p_{t-1}]`
///   `+ switch_cost * 1[right_anchor != Some(p_{end})]`
///
/// Confident `Known`, `OutOfPanel`, and `Missing` steps outside `[r_start..r_end)`
/// are never modified. Inside a shared-IBS tie or transition band this eliminates
/// alternating 50/50 micro-oscillations and spurious 3rd-parent transition islands
/// while preserving genuinely dominant interior introgressions and exact calibrated
/// marginal posteriors `g_t(p_t)`.
pub(crate) fn decode_ambiguous_map_run_pinned(
    parent_gamma: &[f64],
    step_cm_lens: &[f64],
    step_tgt_obs: &[u32],
    r_start: usize,
    r_end: usize,
    n_parents: usize,
    left_anchor: Option<usize>,
    right_anchor: Option<usize>,
    switch_cost: f64,
) -> Vec<usize> {
    let run_len = r_end.saturating_sub(r_start);
    if run_len == 0 || n_parents == 0 {
        return Vec::new();
    }
    let mut dp_prev = vec![0.0f64; n_parents];
    let mut dp_curr = vec![0.0f64; n_parents];
    let mut backptr = vec![0u32; run_len * n_parents];

    let t0 = r_start;
    let obs0 = step_tgt_obs[t0] > 0;
    let g_row0 = &parent_gamma[t0 * n_parents..(t0 + 1) * n_parents];
    let w0 = step_cm_lens[t0];
    for p in 0..n_parents {
        let entry_pen = if left_anchor.is_some_and(|la| la != p) {
            switch_cost
        } else {
            0.0
        };
        let emit_risk = if obs0 {
            w0 * (1.0 - g_row0[p]).max(0.0)
        } else {
            0.0
        };
        dp_prev[p] = entry_pen + emit_risk;
    }

    for i in 1..run_len {
        let t = r_start + i;
        let mut best_prev_p = 0usize;
        let mut best_prev_val = dp_prev[0];
        for (p, &val) in dp_prev.iter().enumerate().skip(1) {
            if val < best_prev_val {
                best_prev_val = val;
                best_prev_p = p;
            }
        }
        let sw_total = best_prev_val + switch_cost;
        let obs = step_tgt_obs[t] > 0;
        let g_row = &parent_gamma[t * n_parents..(t + 1) * n_parents];
        let w = step_cm_lens[t];
        let bp_row = &mut backptr[i * n_parents..(i + 1) * n_parents];
        for p in 0..n_parents {
            let emit_risk = if obs {
                w * (1.0 - g_row[p]).max(0.0)
            } else {
                0.0
            };
            let stay_total = dp_prev[p];
            if sw_total < stay_total {
                dp_curr[p] = emit_risk + sw_total;
                bp_row[p] = best_prev_p as u32;
            } else {
                dp_curr[p] = emit_risk + stay_total;
                bp_row[p] = p as u32;
            }
        }
        std::mem::swap(&mut dp_prev, &mut dp_curr);
    }

    if let Some(ra) = right_anchor {
        for (p, val) in dp_prev.iter_mut().enumerate() {
            if p != ra {
                *val += switch_cost;
            }
        }
    }

    let mut best_end_p = 0usize;
    let mut best_end_val = dp_prev[0];
    for (p, &val) in dp_prev.iter().enumerate().skip(1) {
        if val < best_end_val {
            best_end_val = val;
            best_end_p = p;
        }
    }
    let mut path = vec![0usize; run_len];
    let mut cur = best_end_p;
    for i in (0..run_len).rev() {
        path[i] = cur;
        if i > 0 {
            cur = backptr[i * n_parents + cur] as usize;
        }
    }
    path
}

/// Paint multi-parent ancestry using the Noise-Adaptive Open-Set HMM (`naohmm`).
#[allow(clippy::too_many_arguments)]
pub fn paint_chromosome_naohmm_cancellable(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_idx: u16,
    positions_bp: &[u64],
    cm_positions: &[f64],
    config: &HaploidIbdConfig,
    cancelled: Option<&AtomicBool>,
) -> Result<NaohmmChromOutput, String> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    let core = NaohmmCoreConfig::from_ibd_config(config)?;
    let n_markers = joint_matrix.n_markers;
    let n_ref_haps = ref_layout.total_haps;
    let n_target_haps = target_layout.total_haps;
    let empty_diag = vec![NaohmmSampleDiagnosticAcc::default(); target_layout.n_samples];
    if n_markers == 0 || n_ref_haps == 0 || n_target_haps == 0 {
        return Ok(NaohmmChromOutput {
            segments: Vec::new(),
            divergent_segments: Vec::new(),
            bins: ChromosomeAncestryBinsSparse::default(),
            sample_diagnostics: empty_diag,
            step_posteriors: Vec::new(),
        });
    }

    let step_ranges =
        build_genetic_step_ranges(cm_positions, positions_bp, config.ancestry_step_cm);
    let n_steps = step_ranges.len();

    // Candidate selection: identical to Viterbi PBWT narrowing when `n_ref_haps > ancestry_top_donors`.
    let per_target_candidates: Vec<Vec<usize>> = if n_ref_haps <= config.ancestry_top_donors {
        vec![(0..n_ref_haps).collect(); n_target_haps]
    } else {
        let seeds = scan_chromosome_seeds_cancellable(
            joint_matrix,
            cm_positions,
            (config.min_seed_cm * 0.5).max(0.2),
            config.min_markers.min(10).max(4),
            Some(n_ref_haps),
            cancelled,
        )?;
        let mut counts: Vec<HashMap<usize, u64>> = vec![HashMap::new(); n_target_haps];
        for seed in seeds {
            let (ref_h, tgt_h) = if (seed.hap_a as usize) < n_ref_haps {
                (seed.hap_a as usize, seed.hap_b as usize - n_ref_haps)
            } else {
                (seed.hap_b as usize, seed.hap_a as usize - n_ref_haps)
            };
            let span = seed.end_marker.saturating_sub(seed.start_marker) as u64;
            *counts[tgt_h].entry(ref_h).or_insert(0) += span;
        }
        counts
            .into_par_iter()
            .enumerate()
            .map(|(tgt_local_h, map)| -> Result<Vec<usize>, String> {
                if is_cancelled(cancelled) {
                    return Err("Interrupted".to_owned());
                }
                let mut ranked: Vec<(usize, u64)> = map.into_iter().collect();
                ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut cands: Vec<usize> = ranked
                    .into_iter()
                    .take(config.ancestry_top_donors)
                    .map(|(h, _)| h)
                    .collect();
                if cands.is_empty() {
                    let tgt_col = n_ref_haps + tgt_local_h;
                    let stride = (n_markers / 4096).max(1);
                    let mut scored: Vec<(usize, bool, f32, u32)> = (0..n_ref_haps)
                        .map(|ref_h| {
                            let (comp, mis) = if stride == 1 {
                                joint_matrix.count_mismatches(tgt_col, ref_h, 0, n_markers)
                            } else {
                                let mut c = 0u32;
                                let mut m_err = 0u32;
                                let mut m = 0usize;
                                while m < n_markers {
                                    if let (Some(a), Some(b)) = (
                                        joint_matrix.allele(m, tgt_col),
                                        joint_matrix.allele(m, ref_h),
                                    ) {
                                        c += 1;
                                        if a != b {
                                            m_err += 1;
                                        }
                                    }
                                    m += stride;
                                }
                                (c, m_err)
                            };
                            let matched = comp.saturating_sub(mis);
                            let score = if comp > 0 {
                                matched as f32 * 0.7 - mis as f32 * 4.5
                            } else {
                                f32::NEG_INFINITY
                            };
                            (ref_h, comp > 0, score, matched)
                        })
                        .collect();
                    scored.sort_by(|a, b| {
                        b.1.cmp(&a.1)
                            .then_with(|| b.2.total_cmp(&a.2))
                            .then_with(|| b.3.cmp(&a.3))
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    cands.extend(
                        scored
                            .into_iter()
                            .take(config.ancestry_top_donors)
                            .map(|(h, _, _, _)| h),
                    );
                }
                Ok(cands)
            })
            .collect::<Result<Vec<Vec<usize>>, String>>()?
    };

    let hap_major = HaplotypeMajorBits::from_matrix(joint_matrix, cancelled)?;
    let freq_planes = BgInvFreqPlanes::from_reference_panel(joint_matrix, n_ref_haps);
    let window_loro_div: Option<Vec<f64>> = if core.near_bg_weight > 0.0 {
        compute_window_loro_divergence(
            &hap_major,
            ref_layout,
            n_ref_haps,
            &step_ranges,
            cm_positions,
            cancelled,
        )?
    } else {
        None
    };

    // Precompute step-to-step genetic switch probabilities and step spans once per chromosome.
    let mut switch_probs = vec![0.0f64; n_steps];
    let mut step_bp_lens = vec![1.0f64; n_steps];
    let mut step_cm_lens = vec![0.01f64; n_steps];
    let mut prev_mid_cm = 0.0f64;
    for (t, &(m_start, m_end)) in step_ranges.iter().enumerate() {
        let mid_cm = 0.5 * (cm_positions[m_start] + cm_positions[m_end - 1]);
        let s_lo = positions_bp[m_start];
        let s_hi = if t + 1 < n_steps {
            positions_bp[step_ranges[t + 1].0]
                .saturating_sub(1)
                .max(s_lo)
        } else {
            positions_bp[m_end - 1]
        };
        step_bp_lens[t] = s_hi.saturating_sub(s_lo).saturating_add(1) as f64;
        let cm_lo = cm_positions[m_start];
        let cm_hi = if t + 1 < n_steps {
            cm_positions[step_ranges[t + 1].0].max(cm_lo)
        } else {
            cm_positions[m_end - 1].max(cm_lo)
        };
        step_cm_lens[t] = (cm_hi - cm_lo).max(0.01);
        if t > 0 {
            let delta_morgans = ((mid_cm - prev_mid_cm).max(1e-4)) / 100.0;
            switch_probs[t] =
                (1.0 - (-core.recomb_rate * delta_morgans).exp()).clamp(1e-7, 0.999999);
        }
        prev_mid_cm = mid_cm;
    }
    let chrom_span_bp = positions_bp[n_markers - 1]
        .saturating_sub(positions_bp[0])
        .saturating_add(1) as f64;

    let export_step_posteriors = config.naohmm_write_step_posteriors;

    type HapOut = (
        u32,
        Vec<AncestrySegment>,
        Vec<DivergentSegment>,
        NaohmmSampleDiagnosticAcc,
        Vec<NaohmmStepPosteriorRecord>,
    );

    let per_hap_results: Result<Vec<HapOut>, String> = (0..n_target_haps)
        .into_par_iter()
        .map(|tgt_local_h| -> Result<HapOut, String> {
            if is_cancelled(cancelled) {
                return Err("Interrupted".to_owned());
            }
            let tgt_col = n_ref_haps + tgt_local_h;
            let (target_sample, target_hap) = target_layout.hap_to_sample[tgt_local_h];
            let raw_candidates = &per_target_candidates[tgt_local_h];
            if raw_candidates.is_empty() || n_steps == 0 {
                return Ok((
                    target_sample,
                    Vec::new(),
                    Vec::new(),
                    NaohmmSampleDiagnosticAcc::default(),
                    Vec::new(),
                ));
            }

            // Exclude chromosome-level zero-evidence reference tracks so an all-missing
            // reference haplotype (zero comparable markers) can never receive Known prior
            // mass and swallow the explicit Unknown state.
            let active_candidates: Vec<usize> = raw_candidates
                .iter()
                .copied()
                .filter(|&ref_col| hap_major.count_mismatches(tgt_col, ref_col, 0, n_markers).0 > 0)
                .collect();
            let k = active_candidates.len();

            let mut step_tgt_obs = vec![0u32; n_steps];
            for (t, &(m_start, m_end)) in step_ranges.iter().enumerate() {
                if (t & 255) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_owned());
                }
                step_tgt_obs[t] = count_observed_markers(&hap_major, tgt_col, m_start, m_end);
            }

            let mut step_post_out: Vec<NaohmmStepPosteriorRecord> = if export_step_posteriors {
                Vec::with_capacity(n_steps)
            } else {
                Vec::new()
            };

            let (hap_err_rate, step_comp, cand_parent_info, decisions, path_tables) = if k == 0 {
                let decs: Vec<StepDecision> = (0..n_steps)
                    .map(|t| {
                        let (m_start, m_end) = step_ranges[t];
                        if step_tgt_obs[t] == 0 {
                            if export_step_posteriors {
                                step_post_out.push(NaohmmStepPosteriorRecord {
                                    target_sample,
                                    hap: target_hap,
                                    chrom_idx,
                                    start_bp: positions_bp[m_start],
                                    end_bp: positions_bp[m_end - 1],
                                    start_cm: cm_positions[m_start] as f32,
                                    end_cm: cm_positions[m_end - 1] as f32,
                                    n_obs: 0,
                                    raw_state: 3,
                                    map_parent_sample: u32::MAX,
                                    map_posterior: 0.0,
                                    second_posterior: 0.0,
                                    unknown_posterior: 0.0,
                                });
                            }
                            StepDecision::Missing
                        } else {
                            if export_step_posteriors {
                                step_post_out.push(NaohmmStepPosteriorRecord {
                                    target_sample,
                                    hap: target_hap,
                                    chrom_idx,
                                    start_bp: positions_bp[m_start],
                                    end_bp: positions_bp[m_end - 1],
                                    start_cm: cm_positions[m_start] as f32,
                                    end_cm: cm_positions[m_end - 1] as f32,
                                    n_obs: step_tgt_obs[t],
                                    raw_state: 1,
                                    map_parent_sample: u32::MAX,
                                    map_posterior: 0.0,
                                    second_posterior: 0.0,
                                    unknown_posterior: 1.0,
                                });
                            }
                            StepDecision::OutOfPanel { unknown_post: 1.0 }
                        }
                    })
                    .collect();
                (core.base_err, Vec::new(), Vec::new(), decs, None)
            } else {
                // Dedicated guardrailed per-haplotype adaptive error estimator for `naohmm`.
                let hap_err = estimate_naohmm_haplotype_error_rate(
                    &hap_major,
                    tgt_col,
                    &active_candidates,
                    &step_ranges,
                    cm_positions,
                    core.base_err,
                    core.max_adaptive_err,
                );

                // Compute aligned step LLR emissions relative to Unknown (`emit_U = 0.0`),
                // optionally blending the exact Bayesian panel-mixture near-related background
                // `P(x_t | U) = (1 - w) P(x_t | U_indep) + w * (1/K) sum_r P(x_t | r, delta_t)`
                // where `delta_t = eps + (1 - 2*eps) * d_t^{LORO}`.
                let mut step_emit_llr = vec![0.0f64; n_steps * k];
                let mut s_comp = vec![0u32; n_steps * k];
                let use_near_bg = core.near_bg_weight > 0.0 && window_loro_div.is_some();
                let mut near_row_buf: Vec<f64> = if use_near_bg {
                    Vec::with_capacity(k)
                } else {
                    Vec::new()
                };
                let ln_one_minus_w = if use_near_bg {
                    (1.0 - core.near_bg_weight).ln()
                } else {
                    0.0
                };
                let ln_w = if use_near_bg {
                    core.near_bg_weight.ln()
                } else {
                    0.0
                };
                for (t, &(m_start, m_end)) in step_ranges.iter().enumerate() {
                    if (t & 255) == 0 && is_cancelled(cancelled) {
                        return Err("Interrupted".to_owned());
                    }
                    let n_tgt = step_tgt_obs[t];
                    if n_tgt == 0 {
                        continue;
                    }
                    let row_off = t * k;
                    let delta_t = if let Some(ref loro_d) = window_loro_div {
                        if use_near_bg {
                            (hap_err + (1.0 - 2.0 * hap_err) * loro_d[t])
                                .clamp(hap_err + 1e-4, 0.499)
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    if use_near_bg {
                        near_row_buf.clear();
                    }
                    for (c_idx, &ref_col) in active_candidates.iter().enumerate() {
                        let (comp, mis, sum_inv_q) = freq_planes
                            .step_freq_stats(&hap_major, tgt_col, ref_col, m_start, m_end);
                        s_comp[row_off + c_idx] = comp;
                        step_emit_llr[row_off + c_idx] = step_calibrated_llr(
                            comp,
                            mis,
                            sum_inv_q,
                            n_tgt,
                            hap_err,
                            core.overdispersion,
                            core.burst_prob,
                            core.unknown_llr_bias,
                        );
                        if use_near_bg && comp > 0 {
                            near_row_buf.push(step_overdispersed_llr(
                                comp,
                                mis,
                                sum_inv_q,
                                n_tgt,
                                delta_t,
                                core.overdispersion,
                                0.0,
                            ));
                        }
                    }
                    if use_near_bg && !near_row_buf.is_empty() {
                        let e_panel = log_mean_exp(&near_row_buf);
                        let e_u = log_sum_exp2(ln_one_minus_w, ln_w + e_panel);
                        let e_u_missing = e_u.max(0.0);
                        // Subtract `e_u` from observed candidates (`comp > 0`). For locally
                        // all-missing candidates (`comp == 0`), clamp to `e_u.max(0.0)` so
                        // near-OOP steps (`e_u > 0`) still align to `-e_u` under `U_composite`,
                        // while distant-OOP steps (`e_u < 0`) never grant a positive reward
                        // (`-e_u > 0`) over `Unknown`.
                        for c_idx in 0..k {
                            let adj = if s_comp[row_off + c_idx] > 0 {
                                e_u
                            } else {
                                e_u_missing
                            };
                            step_emit_llr[row_off + c_idx] -= adj;
                        }
                    }
                }

                // Exact O(T * K) Forward-Backward posteriors.
                let gamma = run_open_set_forward_backward(
                    &step_emit_llr,
                    n_steps,
                    k,
                    &switch_probs,
                    core.unknown_prior,
                );
                let n_states = k + 1;

                // Map each active candidate track to `(parent_sample, parent_hap)` once.
                let cand_info: Vec<(u32, u8)> = active_candidates
                    .iter()
                    .map(|&ref_col| ref_layout.hap_to_sample[ref_col])
                    .collect();

                // Pre-index unique parents in first-seen order for O(1) per-step track merging
                // and for `path` decoding / flank-sticky MAP tie-breaking.
                let mut unique_parents: Vec<u32> = Vec::with_capacity(k);
                let mut cand_to_parent_idx: Vec<usize> = Vec::with_capacity(k);
                for &(ps, _) in &cand_info {
                    let pidx = if let Some(existing) = unique_parents.iter().position(|&u| u == ps)
                    {
                        existing
                    } else {
                        let idx = unique_parents.len();
                        unique_parents.push(ps);
                        idx
                    };
                    cand_to_parent_idx.push(pidx);
                }
                let n_unique = unique_parents.len();
                let need_parent_tables =
                    core.decode_mode == NaohmmDecodeMode::Path || core.emit_ambiguous_map;
                let mut parent_gamma: Vec<f64> = if need_parent_tables {
                    vec![0.0; n_steps * n_unique]
                } else {
                    Vec::new()
                };
                let mut parent_best_hap: Vec<u8> = if need_parent_tables {
                    vec![0; n_steps * n_unique]
                } else {
                    Vec::new()
                };

                // 4-state classification per step:
                //   1. Missing (zero target-observed markers)
                //   2. OutOfPanel (`P(U) >= unknown_threshold`)
                //   3. Merge haplotype tracks per parent -> Ambiguous vs Known
                //      (when `emit_ambiguous_map` is true, in-panel Ambiguous steps emit
                //       as flank-sticky MAP Known while preserving calibrated `parent_post`
                //       and `tied_parents`)
                let mut decs = Vec::with_capacity(n_steps);
                let mut step_is_ambiguous = vec![false; n_steps];
                let mut parent_sum_g = vec![0.0f64; n_unique];
                let mut parent_top_hap = vec![0u8; n_unique];
                let mut parent_top_hg = vec![-1.0f64; n_unique];
                let mut ro_oop_parent_sum = if export_step_posteriors {
                    vec![0.0f64; n_unique]
                } else {
                    Vec::new()
                };
                for t in 0..n_steps {
                    let (m_start, m_end) = step_ranges[t];
                    if step_tgt_obs[t] == 0 {
                        if export_step_posteriors {
                            step_post_out.push(NaohmmStepPosteriorRecord {
                                target_sample,
                                hap: target_hap,
                                chrom_idx,
                                start_bp: positions_bp[m_start],
                                end_bp: positions_bp[m_end - 1],
                                start_cm: cm_positions[m_start] as f32,
                                end_cm: cm_positions[m_end - 1] as f32,
                                n_obs: 0,
                                raw_state: 3,
                                map_parent_sample: u32::MAX,
                                map_posterior: 0.0,
                                second_posterior: 0.0,
                                unknown_posterior: 0.0,
                            });
                        }
                        decs.push(StepDecision::Missing);
                        continue;
                    }
                    let g_row = &gamma[t * n_states..(t + 1) * n_states];
                    let p_u = g_row[k];
                    if p_u >= core.unknown_threshold {
                        if export_step_posteriors {
                            ro_oop_parent_sum.fill(0.0);
                            for c_idx in 0..k {
                                ro_oop_parent_sum[cand_to_parent_idx[c_idx]] += g_row[c_idx];
                            }
                            let mut oop_best_p = u32::MAX;
                            let mut oop_best_g = -1.0f64;
                            let mut oop_second_g = 0.0f64;
                            for pidx in 0..n_unique {
                                let sum_g = ro_oop_parent_sum[pidx];
                                if sum_g > oop_best_g {
                                    if oop_best_g >= 0.0 {
                                        oop_second_g = oop_best_g;
                                    }
                                    oop_best_g = sum_g;
                                    oop_best_p = unique_parents[pidx];
                                } else if sum_g > oop_second_g {
                                    oop_second_g = sum_g;
                                }
                            }
                            step_post_out.push(NaohmmStepPosteriorRecord {
                                target_sample,
                                hap: target_hap,
                                chrom_idx,
                                start_bp: positions_bp[m_start],
                                end_bp: positions_bp[m_end - 1],
                                start_cm: cm_positions[m_start] as f32,
                                end_cm: cm_positions[m_end - 1] as f32,
                                n_obs: step_tgt_obs[t],
                                raw_state: 1,
                                map_parent_sample: oop_best_p,
                                map_posterior: oop_best_g.max(0.0) as f32,
                                second_posterior: oop_second_g.max(0.0) as f32,
                                unknown_posterior: p_u as f32,
                            });
                        }
                        decs.push(StepDecision::OutOfPanel { unknown_post: p_u });
                        continue;
                    }
                    parent_sum_g.fill(0.0);
                    parent_top_hap.fill(0);
                    parent_top_hg.fill(-1.0);
                    for c_idx in 0..k {
                        let pidx = cand_to_parent_idx[c_idx];
                        let ph = cand_info[c_idx].1;
                        let g_val = g_row[c_idx];
                        parent_sum_g[pidx] += g_val;
                        if g_val > parent_top_hg[pidx] {
                            parent_top_hg[pidx] = g_val;
                            parent_top_hap[pidx] = ph;
                        }
                    }
                    if need_parent_tables {
                        let pg_row = &mut parent_gamma[t * n_unique..(t + 1) * n_unique];
                        let ph_row = &mut parent_best_hap[t * n_unique..(t + 1) * n_unique];
                        pg_row.copy_from_slice(&parent_sum_g);
                        ph_row.copy_from_slice(&parent_top_hap);
                    }
                    let mut best_p = 0u32;
                    let mut best_hap = 0u8;
                    let mut best_g = -1.0f64;
                    let mut second_g = 0.0f64;
                    for pidx in 0..n_unique {
                        let sum_g = parent_sum_g[pidx];
                        if sum_g > best_g {
                            if best_g >= 0.0 {
                                second_g = best_g;
                            }
                            best_g = sum_g;
                            best_p = unique_parents[pidx];
                            best_hap = parent_top_hap[pidx];
                        } else if sum_g > second_g {
                            second_g = sum_g;
                        }
                    }
                    let tied = parent_sum_g
                        .iter()
                        .filter(|&&sum_g| (best_g - sum_g) <= core.ambiguity_margin)
                        .count()
                        .max(1) as u16;
                    let is_ambiguous =
                        best_g < core.min_posterior || (best_g - second_g) < core.ambiguity_margin;
                    step_is_ambiguous[t] = is_ambiguous;
                    if export_step_posteriors {
                        step_post_out.push(NaohmmStepPosteriorRecord {
                            target_sample,
                            hap: target_hap,
                            chrom_idx,
                            start_bp: positions_bp[m_start],
                            end_bp: positions_bp[m_end - 1],
                            start_cm: cm_positions[m_start] as f32,
                            end_cm: cm_positions[m_end - 1] as f32,
                            n_obs: step_tgt_obs[t],
                            raw_state: if is_ambiguous { 2 } else { 0 },
                            map_parent_sample: best_p,
                            map_posterior: best_g.max(0.0) as f32,
                            second_posterior: second_g.max(0.0) as f32,
                            unknown_posterior: p_u as f32,
                        });
                    }
                    if is_ambiguous && !core.emit_ambiguous_map {
                        decs.push(StepDecision::Ambiguous { unknown_post: p_u });
                    } else {
                        decs.push(StepDecision::Known {
                            parent_sample: best_p,
                            parent_hap: best_hap,
                            parent_post: best_g,
                            tied_parents: tied,
                            unknown_post: p_u,
                        });
                    }
                }

                // In default MAP argmax mode, resolve each contiguous in-panel ambiguous run
                // with flank-sticky minimum-expected-risk DP pinned to adjacent confident Known
                // anchors (peeking across short `< 10` markers OR `< 0.5 cM` Missing gaps).
                // Confident Known, OutOfPanel, and Missing steps are never altered.
                if core.emit_ambiguous_map
                    && core.decode_mode == NaohmmDecodeMode::Argmax
                    && n_unique > 1
                {
                    const SHORT_GAP_MIN_MARKERS: usize = 10;
                    const SHORT_GAP_MIN_CM: f64 = 0.5;
                    let mut run_idx = 0usize;
                    while run_idx < n_steps {
                        if !step_is_ambiguous[run_idx] {
                            run_idx += 1;
                            continue;
                        }
                        let mut run_end = run_idx + 1;
                        while run_end < n_steps && step_is_ambiguous[run_end] {
                            run_end += 1;
                        }
                        let left_anchor = if run_idx > 0 {
                            let mut probe = run_idx - 1;
                            while probe > 0 && matches!(decs[probe], StepDecision::Missing) {
                                probe -= 1;
                            }
                            let short_gap = if matches!(decs[run_idx - 1], StepDecision::Missing) {
                                if matches!(decs[probe], StepDecision::Missing) {
                                    false
                                } else {
                                    let m_lo = step_ranges[probe + 1].0;
                                    let m_hi = step_ranges[run_idx - 1].1;
                                    let gap_m = m_hi.saturating_sub(m_lo);
                                    let gap_cm =
                                        (cm_positions[m_hi - 1] - cm_positions[m_lo]).max(0.0);
                                    !(gap_m >= SHORT_GAP_MIN_MARKERS && gap_cm >= SHORT_GAP_MIN_CM)
                                }
                            } else {
                                true
                            };
                            if short_gap && !step_is_ambiguous[probe] {
                                match decs[probe] {
                                    StepDecision::Known { parent_sample, .. } => {
                                        unique_parents.iter().position(|&u| u == parent_sample)
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let right_anchor = if run_end < n_steps {
                            let mut probe = run_end;
                            while probe + 1 < n_steps
                                && matches!(decs[probe], StepDecision::Missing)
                            {
                                probe += 1;
                            }
                            let short_gap = if matches!(decs[run_end], StepDecision::Missing) {
                                if matches!(decs[probe], StepDecision::Missing) {
                                    false
                                } else {
                                    let m_lo = step_ranges[run_end].0;
                                    let m_hi = step_ranges[probe - 1].1;
                                    let gap_m = m_hi.saturating_sub(m_lo);
                                    let gap_cm =
                                        (cm_positions[m_hi - 1] - cm_positions[m_lo]).max(0.0);
                                    !(gap_m >= SHORT_GAP_MIN_MARKERS && gap_cm >= SHORT_GAP_MIN_CM)
                                }
                            } else {
                                true
                            };
                            if short_gap && !step_is_ambiguous[probe] {
                                match decs[probe] {
                                    StepDecision::Known { parent_sample, .. } => {
                                        unique_parents.iter().position(|&u| u == parent_sample)
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        let chosen = decode_ambiguous_map_run_pinned(
                            &parent_gamma,
                            &step_cm_lens,
                            &step_tgt_obs,
                            run_idx,
                            run_end,
                            n_unique,
                            left_anchor,
                            right_anchor,
                            AMBIGUOUS_MAP_STICKY_SWITCH_CM,
                        );
                        for (i, &pidx) in chosen.iter().enumerate() {
                            let t = run_idx + i;
                            if let StepDecision::Known {
                                ref mut parent_sample,
                                ref mut parent_hap,
                                ref mut parent_post,
                                ..
                            } = decs[t]
                            {
                                *parent_sample = unique_parents[pidx];
                                *parent_hap = parent_best_hap[t * n_unique + pidx];
                                *parent_post = parent_gamma[t * n_unique + pidx];
                            }
                        }
                        run_idx = run_end;
                    }
                }

                let p_tables = if core.decode_mode == NaohmmDecodeMode::Path {
                    Some((unique_parents, parent_gamma, parent_best_hap))
                } else {
                    None
                };
                (hap_err, s_comp, cand_info, decs, p_tables)
            };

            // Bridge short isolated `Missing` gaps (`< 10` markers OR `< 0.5 cM`) flanked
            // by identical `Known(parent, hap)` so scattered missing calls do not split segments.
            const LONG_MISSING_GAP_MIN_MARKERS: usize = 10;
            const LONG_MISSING_GAP_MIN_CM: f64 = 0.5;
            let mut final_decisions = decisions;
            let mut g_idx = 0usize;
            while g_idx < n_steps {
                if !matches!(final_decisions[g_idx], StepDecision::Missing) {
                    g_idx += 1;
                    continue;
                }
                let mut g_end = g_idx + 1;
                while g_end < n_steps && matches!(final_decisions[g_end], StepDecision::Missing) {
                    g_end += 1;
                }
                if g_idx > 0 && g_end < n_steps {
                    if let (
                        StepDecision::Known {
                            parent_sample: lp,
                            parent_hap: lh,
                            parent_post: lpost,
                            tied_parents: ltied,
                            unknown_post: lu,
                        },
                        StepDecision::Known {
                            parent_sample: rp,
                            parent_hap: rh,
                            parent_post: rpost,
                            tied_parents: rtied,
                            unknown_post: ru,
                        },
                    ) = (final_decisions[g_idx - 1], final_decisions[g_end])
                    {
                        if lp == rp && lh == rh {
                            let m_lo = step_ranges[g_idx].0;
                            let m_hi = step_ranges[g_end - 1].1;
                            let gap_markers = m_hi.saturating_sub(m_lo);
                            let gap_cm = (cm_positions[m_hi - 1] - cm_positions[m_lo]).max(0.0);
                            if !(gap_markers >= LONG_MISSING_GAP_MIN_MARKERS
                                && gap_cm >= LONG_MISSING_GAP_MIN_CM)
                            {
                                let fill = StepDecision::Known {
                                    parent_sample: lp,
                                    parent_hap: lh,
                                    parent_post: 0.5 * (lpost + rpost),
                                    tied_parents: ltied.max(rtied),
                                    unknown_post: 0.5 * (lu + ru),
                                };
                                for slot in &mut final_decisions[g_idx..g_end] {
                                    *slot = fill;
                                }
                            }
                        }
                    }
                }
                g_idx = g_end;
            }

            // When `--naohmm-decode path` is enabled, run minimum-expected-risk path decoding
            // over each contiguous in-panel run (`Known | Ambiguous`, breaking only at
            // `Missing` and `OutOfPanel`) so flanking linkage bridges short `Ambiguous`
            // transition bands around near-related jitter, while writing back ONLY to
            // originally `Known` steps (preserving `Missing`, `OutOfPanel`, and `Ambiguous`
            // labels and physical boundaries bit-for-bit).
            if let Some((ref unique_parents, ref parent_gamma, ref parent_best_hap)) = path_tables {
                let n_unique = unique_parents.len();
                if n_unique > 1 {
                    let is_in_panel = |dec: StepDecision| {
                        matches!(
                            dec,
                            StepDecision::Known { .. } | StepDecision::Ambiguous { .. }
                        )
                    };
                    let mut run_idx = 0usize;
                    while run_idx < n_steps {
                        if !is_in_panel(final_decisions[run_idx]) {
                            run_idx += 1;
                            continue;
                        }
                        let mut run_end = run_idx + 1;
                        while run_end < n_steps && is_in_panel(final_decisions[run_end]) {
                            run_end += 1;
                        }
                        if run_end - run_idx >= 2 {
                            let chosen = decode_known_run_min_risk_path(
                                parent_gamma,
                                &step_cm_lens,
                                &step_tgt_obs,
                                run_idx,
                                run_end,
                                n_unique,
                                core.decode_switch_cost,
                            );
                            let mut last_obs_hap: Option<(usize, u8)> = None;
                            for (i, &pidx) in chosen.iter().enumerate() {
                                let t = run_idx + i;
                                let new_parent = unique_parents[pidx];
                                let new_hap = if step_tgt_obs[t] > 0 {
                                    let h = parent_best_hap[t * n_unique + pidx];
                                    last_obs_hap = Some((pidx, h));
                                    h
                                } else if let Some((prev_pidx, prev_h)) = last_obs_hap {
                                    if prev_pidx == pidx {
                                        prev_h
                                    } else {
                                        0
                                    }
                                } else {
                                    0
                                };
                                if let StepDecision::Known {
                                    ref mut parent_sample,
                                    ref mut parent_hap,
                                    ref mut parent_post,
                                    ..
                                } = final_decisions[t]
                                {
                                    *parent_sample = new_parent;
                                    *parent_hap = new_hap;
                                    if step_tgt_obs[t] > 0 {
                                        *parent_post = parent_gamma[t * n_unique + pidx];
                                    }
                                }
                            }
                        }
                        run_idx = run_end;
                    }
                }
            }

            // Downgrade any contiguous `Known` run that has zero comparable markers with
            // its called founder track BEFORE segment emission and diagnostic aggregation,
            // guaranteeing 100% consistency between `.jhibd` archive and `.naohmm_diagnostics.tsv`.
            let mut check_idx = 0usize;
            while check_idx < n_steps {
                let StepDecision::Known {
                    parent_sample,
                    parent_hap,
                    ..
                } = final_decisions[check_idx]
                else {
                    check_idx += 1;
                    continue;
                };
                let mut check_end = check_idx + 1;
                while check_end < n_steps {
                    match final_decisions[check_end] {
                        StepDecision::Known {
                            parent_sample: np,
                            parent_hap: nh,
                            ..
                        } if np == parent_sample && nh == parent_hap => check_end += 1,
                        _ => break,
                    }
                }
                let cand_for_track = cand_parent_info
                    .iter()
                    .position(|&(ps, ph)| ps == parent_sample && ph == parent_hap);
                let mut run_comp = 0u32;
                for t in check_idx..check_end {
                    if let Some(ci) = cand_for_track {
                        run_comp = run_comp.saturating_add(step_comp[t * k + ci]);
                    }
                }
                if run_comp == 0 {
                    for t in check_idx..check_end {
                        if step_tgt_obs[t] == 0 {
                            final_decisions[t] = StepDecision::Missing;
                        } else {
                            let p_u = match final_decisions[t] {
                                StepDecision::Known { unknown_post, .. } => unknown_post,
                                _ => 1.0,
                            };
                            final_decisions[t] = if p_u >= core.unknown_threshold {
                                StepDecision::OutOfPanel { unknown_post: p_u }
                            } else {
                                StepDecision::Ambiguous { unknown_post: p_u }
                            };
                        }
                    }
                }
                check_idx = check_end;
            }

            // Smooth spurious micro-switches and short interior `Ambiguous` dips
            // (`span_cm < core.min_switch_cm`) flanked on both sides by the same `Known(A)`
            // whenever founder `A` remains genotype-compatible across the interior run.
            if core.min_switch_cm > 0.0 && k > 0 {
                for _pass in 0..2 {
                    let mut changed = false;
                    let mut sm_idx = 0usize;
                    while sm_idx < n_steps {
                        let is_amb =
                            matches!(final_decisions[sm_idx], StepDecision::Ambiguous { .. });
                        let known_id = match final_decisions[sm_idx] {
                            StepDecision::Known {
                                parent_sample,
                                parent_hap,
                                ..
                            } => Some((parent_sample, parent_hap)),
                            _ => None,
                        };
                        if !is_amb && known_id.is_none() {
                            sm_idx += 1;
                            continue;
                        }
                        let mut sm_end = sm_idx + 1;
                        while sm_end < n_steps {
                            let same = if is_amb {
                                matches!(final_decisions[sm_end], StepDecision::Ambiguous { .. })
                            } else {
                                match final_decisions[sm_end] {
                                    StepDecision::Known {
                                        parent_sample,
                                        parent_hap,
                                        ..
                                    } => Some((parent_sample, parent_hap)) == known_id,
                                    _ => false,
                                }
                            };
                            if same {
                                sm_end += 1;
                            } else {
                                break;
                            }
                        }
                        if sm_idx > 0 && sm_end < n_steps {
                            if let (
                                StepDecision::Known {
                                    parent_sample: lp,
                                    parent_hap: lh,
                                    parent_post: lpost,
                                    tied_parents: ltied,
                                    ..
                                },
                                StepDecision::Known {
                                    parent_sample: rp,
                                    parent_hap: rh,
                                    parent_post: rpost,
                                    tied_parents: rtied,
                                    ..
                                },
                            ) = (final_decisions[sm_idx - 1], final_decisions[sm_end])
                            {
                                let flanked_same = lp == rp && lh == rh;
                                let is_different = is_amb || known_id != Some((lp, lh));
                                if flanked_same && is_different {
                                    let m_lo = step_ranges[sm_idx].0;
                                    let m_hi = step_ranges[sm_end - 1].1;
                                    let span_cm =
                                        (cm_positions[m_hi - 1] - cm_positions[m_lo]).max(0.0);
                                    if span_cm < core.min_switch_cm {
                                        if let Some(ci) = cand_parent_info
                                            .iter()
                                            .position(|&(ps, ph)| ps == lp && ph == lh)
                                        {
                                            let (comp_a, mis_a) = hap_major.count_mismatches(
                                                tgt_col,
                                                active_candidates[ci],
                                                m_lo,
                                                m_hi,
                                            );
                                            let max_mis = if is_amb {
                                                ((comp_a as f64) * 0.10).floor() as u32
                                            } else {
                                                ((comp_a as f64) * 0.15).floor() as u32
                                            };
                                            if comp_a > 0 && mis_a <= max_mis {
                                                let fill_post = 0.5 * (lpost + rpost);
                                                let fill_tied = ltied.max(rtied);
                                                for slot in &mut final_decisions[sm_idx..sm_end] {
                                                    let orig_u = match *slot {
                                                        StepDecision::OutOfPanel {
                                                            unknown_post,
                                                        }
                                                        | StepDecision::Ambiguous {
                                                            unknown_post,
                                                        }
                                                        | StepDecision::Known {
                                                            unknown_post,
                                                            ..
                                                        } => unknown_post,
                                                        StepDecision::Missing => 0.0,
                                                    };
                                                    *slot = StepDecision::Known {
                                                        parent_sample: lp,
                                                        parent_hap: lh,
                                                        parent_post: fill_post,
                                                        tied_parents: fill_tied,
                                                        unknown_post: orig_u,
                                                    };
                                                }
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        sm_idx = sm_end;
                    }
                    if !changed {
                        break;
                    }
                }
            }

            // Assemble contiguous `Known` -> `AncestrySegment` with physical-length-weighted
            // mean step marginal posterior as `confidence`.
            let mut out_segs: Vec<AncestrySegment> = Vec::new();
            let mut step_emitted = vec![false; n_steps];
            let mut s_idx = 0usize;
            while s_idx < n_steps {
                let StepDecision::Known {
                    parent_sample,
                    parent_hap,
                    ..
                } = final_decisions[s_idx]
                else {
                    s_idx += 1;
                    continue;
                };
                let mut e_idx = s_idx + 1;
                while e_idx < n_steps {
                    match final_decisions[e_idx] {
                        StepDecision::Known {
                            parent_sample: np,
                            parent_hap: nh,
                            ..
                        } if np == parent_sample && nh == parent_hap => e_idx += 1,
                        _ => break,
                    }
                }

                // Physical-length-weighted mean of step marginal posteriors on observed steps.
                let mut conf_num = 0.0f64;
                let mut conf_den = 0.0f64;
                let mut seg_markers = 0u32;
                let mut max_tied = 1u16;
                let cand_for_track = cand_parent_info
                    .iter()
                    .position(|&(ps, ph)| ps == parent_sample && ph == parent_hap);
                for t in s_idx..e_idx {
                    if step_tgt_obs[t] > 0 {
                        if let StepDecision::Known {
                            parent_post,
                            tied_parents,
                            ..
                        } = final_decisions[t]
                        {
                            let len_bp = step_bp_lens[t];
                            conf_num += len_bp * parent_post;
                            conf_den += len_bp;
                            if tied_parents > max_tied {
                                max_tied = tied_parents;
                            }
                        }
                    }
                    if let Some(ci) = cand_for_track {
                        seg_markers = seg_markers.saturating_add(step_comp[t * k + ci]);
                    }
                }
                if seg_markers > 0 {
                    let m_start = step_ranges[s_idx].0;
                    let m_end = step_ranges[e_idx - 1].1;
                    let start_bp = positions_bp[m_start];
                    let start_cm = cm_positions[m_start] as f32;
                    let followed_by_known = e_idx < n_steps
                        && matches!(final_decisions[e_idx], StepDecision::Known { .. });
                    let (end_bp, end_cm) = if followed_by_known && m_end < n_markers {
                        (
                            positions_bp[m_end].saturating_sub(1).max(start_bp),
                            cm_positions[m_end] as f32,
                        )
                    } else {
                        (positions_bp[m_end - 1], cm_positions[m_end - 1] as f32)
                    };
                    let confidence = if conf_den > 0.0 {
                        (conf_num / conf_den).clamp(0.0, 1.0) as f32
                    } else {
                        0.0
                    };
                    for slot in &mut step_emitted[s_idx..e_idx] {
                        *slot = true;
                    }
                    out_segs.push(AncestrySegment {
                        target_sample,
                        hap: target_hap,
                        chrom_idx,
                        start_bp,
                        end_bp,
                        start_cm,
                        end_cm,
                        parent_sample,
                        parent_hap,
                        confidence,
                        ambiguous_parents: max_tied,
                        n_markers: seg_markers,
                    });
                }
                s_idx = e_idx;
            }

            // Assemble contiguous `OutOfPanel` -> `DivergentSegment` (compatible with JHIBD03).
            const DIVERGENT_DESERT_BREAK_BP: u64 = 1_000_000;
            const MIN_DIVERGENT_MARKERS: u32 = 4;
            let mut div_out: Vec<DivergentSegment> = Vec::new();
            let mut u_idx = 0usize;
            while u_idx < n_steps {
                if !matches!(final_decisions[u_idx], StepDecision::OutOfPanel { .. }) {
                    u_idx += 1;
                    continue;
                }
                let first_oop = u_idx;
                let mut last_oop = u_idx;
                let mut obs_markers = step_tgt_obs[u_idx];
                let mut cur = u_idx + 1;
                while cur < n_steps {
                    match final_decisions[cur] {
                        StepDecision::OutOfPanel { .. } => {
                            let prev_end_bp = positions_bp[step_ranges[last_oop].1 - 1];
                            let next_start_bp = positions_bp[step_ranges[cur].0];
                            if next_start_bp.saturating_sub(prev_end_bp)
                                >= DIVERGENT_DESERT_BREAK_BP
                            {
                                break;
                            }
                            last_oop = cur;
                            obs_markers = obs_markers.saturating_add(step_tgt_obs[cur]);
                            cur += 1;
                        }
                        StepDecision::Missing => {
                            let miss_start = cur;
                            let mut miss_end = cur + 1;
                            while miss_end < n_steps
                                && matches!(final_decisions[miss_end], StepDecision::Missing)
                            {
                                miss_end += 1;
                            }
                            let m_lo = step_ranges[miss_start].0;
                            let m_hi = step_ranges[miss_end - 1].1;
                            let is_long_miss = (m_hi.saturating_sub(m_lo)
                                >= LONG_MISSING_GAP_MIN_MARKERS)
                                && ((cm_positions[m_hi - 1] - cm_positions[m_lo]).max(0.0)
                                    >= LONG_MISSING_GAP_MIN_CM);
                            if is_long_miss
                                || miss_end >= n_steps
                                || !matches!(
                                    final_decisions[miss_end],
                                    StepDecision::OutOfPanel { .. }
                                )
                            {
                                cur = miss_end;
                                break;
                            }
                            let prev_end_bp = positions_bp[step_ranges[last_oop].1 - 1];
                            let next_start_bp = positions_bp[step_ranges[miss_end].0];
                            if next_start_bp.saturating_sub(prev_end_bp)
                                >= DIVERGENT_DESERT_BREAK_BP
                            {
                                cur = miss_end;
                                break;
                            }
                            cur = miss_end;
                        }
                        _ => break,
                    }
                }
                if obs_markers >= MIN_DIVERGENT_MARKERS {
                    let m_start = step_ranges[first_oop].0;
                    let m_end = step_ranges[last_oop].1;
                    for slot in &mut step_emitted[first_oop..=last_oop] {
                        *slot = true;
                    }
                    div_out.push(DivergentSegment {
                        target_sample,
                        hap: target_hap,
                        chrom_idx,
                        start_bp: positions_bp[m_start],
                        end_bp: positions_bp[m_end - 1],
                        start_cm: cm_positions[m_start] as f32,
                        end_cm: cm_positions[m_end - 1] as f32,
                        n_markers: obs_markers,
                    });
                }
                u_idx = cur;
            }

            // Accumulate diagnostics directly from the emitted archive intervals (`out_segs`,
            // `div_out`) and tiling chromosome span so `.naohmm_diagnostics.tsv` matches `.jhibd`
            // physical coordinates and segment filters (`MIN_DIVERGENT_MARKERS`, etc.) exactly.
            let track_weight = if target_layout.is_inbred[target_sample as usize] {
                1.0
            } else {
                0.5
            };
            let mut diag = NaohmmSampleDiagnosticAcc {
                total_bp: chrom_span_bp * track_weight,
                hap_err_rate_sum: hap_err_rate,
                n_tracks: 1,
                ..NaohmmSampleDiagnosticAcc::default()
            };
            // Deduplicate emitted intervals defensively so even inputs with duplicate
            // physical coordinates (e.g. split multi-allelic sites) strictly conserve
            // `known_bp + out_of_panel_bp + ambiguous_bp + missing_bp == total_bp`.
            let mut known_raw: Vec<(u64, u64)> = Vec::with_capacity(out_segs.len());
            let mut oop_raw: Vec<(u64, u64)> = Vec::with_capacity(div_out.len());
            let mut conf_bp_sum = 0.0f64;
            for seg in &out_segs {
                known_raw.push((seg.start_bp, seg.end_bp));
                let seg_bp =
                    seg.end_bp.saturating_sub(seg.start_bp).saturating_add(1) as f64 * track_weight;
                conf_bp_sum += seg_bp;
                diag.weighted_known_conf += seg_bp * (seg.confidence as f64);
            }
            for dseg in &div_out {
                oop_raw.push((dseg.start_bp, dseg.end_bp));
            }
            let known_merged = merge_sorted_intervals(known_raw);
            let oop_merged = merge_sorted_intervals(oop_raw);
            let known_bp_u64: u64 = known_merged
                .iter()
                .map(|&(s, e)| e.saturating_sub(s).saturating_add(1))
                .sum();
            let oop_bp_raw_u64: u64 = oop_merged
                .iter()
                .map(|&(s, e)| e.saturating_sub(s).saturating_add(1))
                .sum();
            let known_oop_overlap = intersect_intervals_bp(&known_merged, &oop_merged);
            let oop_bp_u64 = oop_bp_raw_u64.saturating_sub(known_oop_overlap);
            diag.known_bp = known_bp_u64 as f64 * track_weight;
            if conf_bp_sum > 0.0 && (conf_bp_sum - diag.known_bp).abs() > 1e-6 {
                diag.weighted_known_conf *= diag.known_bp / conf_bp_sum;
            }
            diag.out_of_panel_bp = oop_bp_u64 as f64 * track_weight;

            let mut emitted_raw = Vec::with_capacity(known_merged.len() + oop_merged.len());
            emitted_raw.extend_from_slice(&known_merged);
            emitted_raw.extend_from_slice(&oop_merged);
            let emitted_merged = merge_sorted_intervals(emitted_raw);
            let uncalled_complement = complement_intervals(
                positions_bp[0],
                positions_bp[n_markers - 1],
                &emitted_merged,
            );

            // Build tiling physical intervals for contiguous unemitted `Ambiguous`
            // (including sub-threshold `OutOfPanel`) runs and intersect with the archive
            // complement. Truncate right-hand tiling at `DIVERGENT_DESERT_BREAK_BP` so
            // a large marker desert (e.g. centromere) following an `Ambiguous` step is
            // attributed to `missing_bp` rather than `ambiguous_bp`. Every remaining bp
            // in the archive complement belongs to `missing_bp`, guaranteeing exact
            // 4-state conservation (`known + oop + amb + miss == total`).
            let mut amb_raw: Vec<(u64, u64)> = Vec::new();
            let mut r_idx = 0usize;
            while r_idx < n_steps {
                if step_emitted[r_idx] || matches!(final_decisions[r_idx], StepDecision::Missing) {
                    r_idx += 1;
                    continue;
                }
                let mut r_end = r_idx + 1;
                while r_end < n_steps
                    && !step_emitted[r_end]
                    && !matches!(final_decisions[r_end], StepDecision::Missing)
                {
                    r_end += 1;
                }
                let s_lo = positions_bp[step_ranges[r_idx].0];
                let last_marker_bp = positions_bp[step_ranges[r_end - 1].1 - 1];
                let s_hi = if r_end < n_steps {
                    let next_bp = positions_bp[step_ranges[r_end].0];
                    if next_bp.saturating_sub(last_marker_bp) >= DIVERGENT_DESERT_BREAK_BP {
                        last_marker_bp
                    } else {
                        next_bp.saturating_sub(1).max(s_lo)
                    }
                } else {
                    last_marker_bp
                };
                amb_raw.push((s_lo, s_hi));
                r_idx = r_end;
            }
            let amb_merged = merge_sorted_intervals(amb_raw);
            let uncalled_total_bp: u64 = uncalled_complement
                .iter()
                .map(|&(s, e)| e.saturating_sub(s).saturating_add(1))
                .sum();
            let amb_bp_u64 = intersect_intervals_bp(&uncalled_complement, &amb_merged);
            let miss_bp_u64 = uncalled_total_bp.saturating_sub(amb_bp_u64);
            diag.ambiguous_bp = amb_bp_u64 as f64 * track_weight;
            diag.missing_bp = miss_bp_u64 as f64 * track_weight;

            for t in 0..n_steps {
                let w_bp = step_bp_lens[t] * track_weight;
                match final_decisions[t] {
                    StepDecision::Missing => {}
                    StepDecision::OutOfPanel { unknown_post }
                    | StepDecision::Ambiguous { unknown_post }
                    | StepDecision::Known { unknown_post, .. } => {
                        diag.observed_bp += w_bp;
                        diag.weighted_unknown_post += w_bp * unknown_post;
                    }
                }
            }

            Ok((target_sample, out_segs, div_out, diag, step_post_out))
        })
        .collect();

    let mut segments = Vec::new();
    let mut divergent_segments = Vec::new();
    let mut step_posteriors = Vec::new();
    let mut sample_diagnostics =
        vec![NaohmmSampleDiagnosticAcc::default(); target_layout.n_samples];
    for (sample_idx, segs, divs, diag, sp) in per_hap_results? {
        segments.extend(segs);
        divergent_segments.extend(divs);
        if export_step_posteriors {
            step_posteriors.extend(sp);
        }
        if (sample_idx as usize) < sample_diagnostics.len() {
            sample_diagnostics[sample_idx as usize].add_assign(&diag);
        }
    }
    drop(hap_major);

    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }

    let bins = build_union_breakpoint_sparse_matrix(
        chrom_idx,
        target_layout,
        ref_layout.n_samples,
        &segments,
    );
    Ok(NaohmmChromOutput {
        segments,
        divergent_segments,
        bins,
        sample_diagnostics,
        step_posteriors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix_bits(m: usize, p: usize) -> u64 {
        let mut z = ((m as u64) << 16) ^ (p as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[test]
    fn rho_zero_recovers_exact_frequency_aware_independent_site_llr() {
        // 12 founders, 40 markers with varying allele frequencies and 3 mismatches.
        // Verify that `step_overdispersed_llr(..., rho = 0.0)` matches the exact
        // analytical frequency-aware independent-site log-likelihood ratio:
        //   sum_m [ ln((1-eps)/q_m) - 1[mis] * ln((1-eps)/eps) ]
        let n_ref = 12usize;
        let n_markers = 40usize;
        let mut joint = BitHaplotypeMatrix::new(n_ref + 1, n_markers);
        let eps = 0.005f64;
        let mut expected_llr = 0.0f64;

        for m in 0..n_markers {
            let n_alt = 1 + (m % (n_ref - 1)); // 1..11 out of 12
            for p in 0..n_ref {
                let a = if p < n_alt { 1u8 } else { 0u8 };
                joint.set_allele(m, p, Some(a));
            }
            let p0 = joint.allele(m, 0).unwrap();
            let is_mis = m == 5 || m == 19 || m == 33;
            let tgt = if is_mis { 1 - p0 } else { p0 };
            joint.set_allele(m, n_ref, Some(tgt));

            let p1 = ((n_alt as f64 + 0.5) / (n_ref as f64 + 1.0)).clamp(0.01, 0.99);
            let q_m = if tgt == 1 { p1 } else { 1.0 - p1 };
            let site_llr = if is_mis {
                (eps / q_m).ln()
            } else {
                ((1.0 - eps) / q_m).ln()
            };
            expected_llr += site_llr;
        }

        let hap_major = HaplotypeMajorBits::from_matrix(&joint, None).unwrap();
        let planes = BgInvFreqPlanes::from_reference_panel(&joint, n_ref);
        let (comp, mis, sum_inv_q) = planes.step_freq_stats(&hap_major, n_ref, 0, 0, n_markers);
        assert_eq!(comp, n_markers as u32);
        assert_eq!(mis, 3);
        let got_llr =
            step_overdispersed_llr(comp, mis, sum_inv_q, n_markers as u32, eps, 0.0, 0.05);
        // 10-bit fixed-point quantization has max error <= 1/256 per marker (~0.16 over 40 markers).
        assert!(
            (got_llr - expected_llr).abs() < 0.2,
            "rho=0 LLR mismatch: got={got_llr:.4}, expected={expected_llr:.4}"
        );
    }

    #[test]
    fn rare_vs_common_zero_mismatch_windows_distinguished_even_with_overdispersion() {
        // Two 20-marker zero-mismatch windows with rho = 0.06:
        //   - Window A: target & P0 match rare allele (1/20 founders -> q ~ 0.071)
        //   - Window B: target & P0 match common allele (19/20 founders -> q ~ 0.929)
        // Window A must obtain a strictly higher LLR than Window B.
        let n_ref = 20usize;
        let n_markers = 40usize;
        let mut joint = BitHaplotypeMatrix::new(n_ref + 1, n_markers);
        for m in 0..n_markers {
            if m < 20 {
                // Rare allele match: only P0 has 1, P1..P19 have 0; target has 1.
                joint.set_allele(m, 0, Some(1));
                for p in 1..n_ref {
                    joint.set_allele(m, p, Some(0));
                }
                joint.set_allele(m, n_ref, Some(1));
            } else {
                // Common allele match: P0..P18 have 0, P19 has 1; target has 0.
                for p in 0..(n_ref - 1) {
                    joint.set_allele(m, p, Some(0));
                }
                joint.set_allele(m, n_ref - 1, Some(1));
                joint.set_allele(m, n_ref, Some(0));
            }
        }
        let hap_major = HaplotypeMajorBits::from_matrix(&joint, None).unwrap();
        let planes = BgInvFreqPlanes::from_reference_panel(&joint, n_ref);
        let (c_a, m_a, q_a) = planes.step_freq_stats(&hap_major, n_ref, 0, 0, 20);
        let (c_b, m_b, q_b) = planes.step_freq_stats(&hap_major, n_ref, 0, 20, 40);
        assert_eq!((c_a, m_a, c_b, m_b), (20, 0, 20, 0));
        let llr_rare = step_overdispersed_llr(c_a, m_a, q_a, 20, 0.0025, 0.06, 0.05);
        let llr_common = step_overdispersed_llr(c_b, m_b, q_b, 20, 0.0025, 0.06, 0.05);
        assert!(
            llr_rare > llr_common * 10.0,
            "rare zero-mismatch window ({llr_rare:.3}) must strongly exceed common ({llr_common:.3})"
        );
    }

    #[test]
    fn unknown_prior_is_strictly_invariant_to_candidate_count_k() {
        // On neutral (0.0 LLR) steps, marginal P(Z_t = U | X) must equal `pi_u`
        // identically across K = 4, 16, 64.
        let pi_u = 0.07f64;
        let n_steps = 10usize;
        let sw = vec![0.02f64; n_steps];
        for k in [4usize, 16, 64] {
            let emit = vec![0.0f64; n_steps * k];
            let gamma = run_open_set_forward_backward(&emit, n_steps, k, &sw, pi_u);
            for t in 0..n_steps {
                let p_u = gamma[t * (k + 1) + k];
                assert!(
                    (p_u - pi_u).abs() < 1e-12,
                    "K={k} step {t}: expected P(U)={pi_u}, got {p_u}"
                );
            }
        }
    }

    #[test]
    fn diploid_parent_tracks_merged_before_ambiguity_classification() {
        // 1 diploid parent (2 identical tracks: hap 0 and hap 1) + 5 other inbred founders.
        // Because both tracks of parent 0 match identically, each track gets ~0.49 posterior,
        // which would falsely trigger Ambiguous if not merged first. Merging tracks per
        // parent yields P(parent 0) ~ 0.99 -> Known with high confidence.
        let n_markers = 120usize;
        let ref_layout =
            SampleHaplotypeLayout::from_inbred_flags(vec![false, true, true, true, true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let p0 = (splitmix_bits(m, 0) & 1) as u8;
            joint.set_allele(m, 0, Some(p0)); // parent 0 hap 0
            joint.set_allele(m, 1, Some(p0)); // parent 0 hap 1 (identical)
            for p in 1..6usize {
                joint.set_allele(m, p + 1, Some((splitmix_bits(m, p) & 1) as u8));
            }
            joint.set_allele(m, ref_layout.total_haps, Some(p0));
        }

        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(
            out.segments.len(),
            1,
            "expected 1 Known segment for diploid parent 0, got {:?}",
            out.segments
        );
        assert_eq!(out.segments[0].parent_sample, 0);
        assert!(
            out.segments[0].confidence > 0.95,
            "confidence={}",
            out.segments[0].confidence
        );
        assert!(out.sample_diagnostics[0].ambiguous_bp < 1.0);
    }

    #[test]
    fn four_state_separation_known_ambiguous_missing_and_out_of_panel() {
        // 12 founders, 400 markers (0.1 cM/marker = 40 cM) partitioned into 4 equal blocks:
        //   [0..100):   Known P0 (unique match)
        //   [100..200): Ambiguous (P1 and P2 are identical to target, so P(P1)≈P(P2)≈0.50, P(U)≈0)
        //   [200..300): Missing (target all-missing)
        //   [300..400): Out-of-panel (independent hidden founder mismatching all 12 founders)
        let n_parents = 12usize;
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 50_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.1).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            if m < 100 {
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            } else if m < 200 {
                let a = joint.allele(m, 1).unwrap();
                joint.set_allele(m, 2, Some(a)); // P1 == P2 on [100..200)
                joint.set_allele(m, n_parents, Some(a));
            } else if m < 300 {
                joint.set_allele(m, n_parents, None);
            } else {
                joint.set_allele(m, n_parents, Some((splitmix_bits(m, 999) & 1) as u8));
            }
        }

        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            naohmm_emit_ambiguous_map: false,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();

        // Only [0..100) should be emitted as Known P0.
        assert_eq!(
            out.segments.len(),
            1,
            "expected 1 Known P0 segment, got {:?}",
            out.segments
        );
        assert_eq!(out.segments[0].parent_sample, 0);
        assert!(out.segments[0].confidence > 0.95);
        // [300..400) should be emitted as DivergentSegment (Out-of-panel).
        assert_eq!(
            out.divergent_segments.len(),
            1,
            "expected 1 Out-of-panel block, got {:?}",
            out.divergent_segments
        );
        assert!(out.divergent_segments[0].start_bp >= pos[295]);

        // Diagnostic fractions should reflect all 4 states (~25% each).
        let d = &out.sample_diagnostics[0];
        let known_f = d.known_bp / d.total_bp;
        let amb_f = d.ambiguous_bp / d.total_bp;
        let miss_f = d.missing_bp / d.total_bp;
        let oop_f = d.out_of_panel_bp / d.total_bp;
        assert!((known_f - 0.25).abs() < 0.06, "known_f={known_f}");
        assert!((amb_f - 0.25).abs() < 0.06, "amb_f={amb_f}");
        assert!((miss_f - 0.25).abs() < 0.06, "miss_f={miss_f}");
        assert!((oop_f - 0.25).abs() < 0.06, "oop_f={oop_f}");
    }

    #[test]
    fn cubic_like_simulation_known_breakpoints_clustered_noise_missing_and_heldout() {
        // Simulation Suite #1 (known truth): 24 founders, 2,400 markers over 60 cM (0.025 cM/marker, 25 kb/marker = 60 Mb):
        //   - [0..600)    : P0 with 20% scattered missingness
        //   - [600..1200) : P5 with short clustered imputation error bursts (3 bursts of 4 consecutive flips)
        //   - [1200..1800): Held-out external founder (true out-of-panel)
        //   - [1800..2400): P11 clean
        // Verify: exact recovery of [P0, P5, P11], accurate breakpoints (<= 250 kb error),
        // and clean Out-of-panel rejection of [1200..1800).
        let n_parents = 24usize;
        let n_markers = 2_400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 25_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.025).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            let tgt = if m < 600 {
                if m % 5 == 0 {
                    None
                } else {
                    joint.allele(m, 0)
                }
            } else if m < 1200 {
                let base = joint.allele(m, 5).unwrap();
                let burst =
                    (750..754).contains(&m) || (900..904).contains(&m) || (1050..1054).contains(&m);
                Some(if burst { 1 - base } else { base })
            } else if m < 1800 {
                Some((splitmix_bits(m, 777) & 1) as u8)
            } else {
                joint.allele(m, 11)
            };
            joint.set_allele(m, n_parents, tgt);
        }

        // Exercise default `naohmm_burst_prob = 0.02` (`BURST_ERR_RATE = 0.12`) short burst absorption
        // alongside known breakpoints, scattered missingness, and a held-out external founder.
        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();

        assert_eq!(
            out.segments.len(),
            3,
            "expected [P0, P5, P11], got {:?}",
            out.segments
        );
        assert_eq!(out.segments[0].parent_sample, 0);
        assert_eq!(out.segments[1].parent_sample, 5);
        assert_eq!(out.segments[2].parent_sample, 11);
        // Breakpoint accuracy around m=600 (15.0 Mb) within <= 250 kb.
        let bp_err_0 = out.segments[1].start_bp.abs_diff(pos[600]);
        assert!(
            bp_err_0 <= 250_000,
            "P0->P5 breakpoint error too large: {bp_err_0} bp"
        );
        // Out-of-panel block [1200..1800) rejected cleanly.
        assert_eq!(
            out.divergent_segments.len(),
            1,
            "expected 1 held-out OOP block, got {:?}",
            out.divergent_segments
        );
        let d = &out.sample_diagnostics[0];
        assert!(
            d.out_of_panel_bp / d.total_bp >= 0.22,
            "oop_frac={}",
            d.out_of_panel_bp / d.total_bp
        );
    }

    #[test]
    fn all_missing_reference_track_cannot_swallow_unknown() {
        // 240-marker out-of-panel target with 8 observed founders + 1 all-missing founder.
        // Without zero-evidence filtering, the all-missing founder would tie Unknown's
        // 0.0 emission while holding Known prior mass and swallow Unknown.
        let n_obs_parents = 8usize;
        let n_parents = n_obs_parents + 1; // last parent is 100% missing
        let n_markers = 240usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 50_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.1).collect();

        for m in 0..n_markers {
            for p in 0..n_obs_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            joint.set_allele(m, n_obs_parents, None); // all-missing reference track
            joint.set_allele(m, n_parents, Some((splitmix_bits(m, 4242) & 1) as u8));
        }

        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();

        assert!(
            out.segments.is_empty(),
            "all-missing ref must yield 0 Known segments, got {:?}",
            out.segments
        );
        assert_eq!(
            out.divergent_segments.len(),
            1,
            "expected 1 full OOP block, got {:?}",
            out.divergent_segments
        );
        let d = &out.sample_diagnostics[0];
        assert_eq!(
            d.known_bp, 0.0,
            "diagnostics must agree with archive (0 Known)"
        );
        assert!(
            (d.out_of_panel_bp / d.total_bp - 1.0).abs() < 1e-6,
            "expected 100% OOP in diagnostics"
        );
    }

    #[test]
    fn flanking_linkage_resolves_shared_ibs_block_as_known() {
        // Genuine flanking linkage: P1 matches uniquely on [0..100) and [150..250),
        // while P1 == P2 on the interior shared IBS block [100..150).
        // Flanking linkage should keep P(P1) > 0.95 continuously across the shared block.
        let n_parents = 10usize;
        let n_markers = 250usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 40_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            let a1 = joint.allele(m, 1).unwrap();
            if (100..150).contains(&m) {
                joint.set_allele(m, 2, Some(a1)); // P2 shares IBS with P1 on [100..150)
            }
            joint.set_allele(m, n_parents, Some(a1));
        }

        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();

        assert_eq!(
            out.segments.len(),
            1,
            "expected 1 continuous P1 segment across flanked IBS block, got {:?}",
            out.segments
        );
        assert_eq!(out.segments[0].parent_sample, 1);
        assert!(
            out.segments[0].confidence > 0.95,
            "confidence={}",
            out.segments[0].confidence
        );
        assert_eq!(out.sample_diagnostics[0].ambiguous_bp, 0.0);
    }

    #[test]
    fn diagnostics_match_archive_on_subthreshold_oop_and_single_marker_steps() {
        // Case A: 3 observed SNPs mismatching all founders (< MIN_DIVERGENT_MARKERS = 4).
        // Archive emits 0 DivergentSegments, so diagnostics must also report 0.0 out_of_panel_bp.
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 4]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint_a = BitHaplotypeMatrix::new(5, 3);
        let pos_a = vec![100u64, 200, 300];
        let cm_a = vec![0.0, 0.1, 0.2];
        for m in 0..3 {
            for p in 0..4 {
                joint_a.set_allele(m, p, Some(0));
            }
            joint_a.set_allele(m, 4, Some(1));
        }
        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ..HaploidIbdConfig::default()
        };
        let out_a = paint_chromosome_naohmm_cancellable(
            &joint_a,
            &ref_layout,
            &tgt_layout,
            0,
            &pos_a,
            &cm_a,
            &cfg,
            None,
        )
        .unwrap();
        assert!(out_a.divergent_segments.is_empty());
        assert_eq!(out_a.sample_diagnostics[0].out_of_panel_bp, 0.0);
        assert!((out_a.sample_diagnostics[0].total_bp - 201.0).abs() < 1e-6);

        // Case B: 4 single-marker steps (0.1 cM apart, 20 kb apart -> 60,001 bp total span)
        // matching P0 uniquely. Archive emits 1 Known segment of 60,001 bp, and diagnostics
        // must accumulate 60,001 bp (not 4 bp).
        let mut joint_b = BitHaplotypeMatrix::new(5, 4);
        let pos_b = vec![10_000u64, 30_000, 50_000, 70_000];
        let cm_b = vec![0.0, 0.1, 0.2, 0.3];
        for m in 0..4 {
            joint_b.set_allele(m, 0, Some(1));
            for p in 1..4 {
                joint_b.set_allele(m, p, Some(0));
            }
            joint_b.set_allele(m, 4, Some(1));
        }
        let out_b = paint_chromosome_naohmm_cancellable(
            &joint_b,
            &ref_layout,
            &tgt_layout,
            0,
            &pos_b,
            &cm_b,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(out_b.segments.len(), 1);
        let archive_bp = (out_b.segments[0].end_bp - out_b.segments[0].start_bp + 1) as f64;
        assert!((archive_bp - 60_001.0).abs() < 1e-6);
        assert!((out_b.sample_diagnostics[0].known_bp - archive_bp).abs() < 1e-6);
        assert!((out_b.sample_diagnostics[0].total_bp - archive_bp).abs() < 1e-6);
    }

    #[test]
    fn diagnostics_exact_complement_matches_long_missing_span_without_proportional_inflation() {
        // Known P0 on [1..1_000], contiguous long Missing run on [1_001..2_000]
        // (exact 1,000 bp across 12 missing markers >= 0.5 cM), Known P0 on [2_001..3_000].
        // Diagnostics must report exact 1,000 bp Missing and exact 4-state conservation.
        let n_parents = 6usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut pos = Vec::new();
        let mut cm = Vec::new();
        for i in 0..10u64 {
            pos.push(1 + i * 111);
            cm.push(i as f64 * 0.05);
        }
        for i in 0..12u64 {
            let p = if i == 11 { 2_000 } else { 1_001 + i * 90 };
            pos.push(p);
            cm.push(1.0 + i as f64 * 0.1);
        }
        for i in 0..10u64 {
            let p = if i == 9 { 3_000 } else { 2_001 + i * 111 };
            pos.push(p);
            cm.push(3.0 + i as f64 * 0.05);
        }
        let n_markers = pos.len();
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            if (10..22).contains(&m) {
                joint.set_allele(m, n_parents, None);
            } else {
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            }
        }
        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(
            out.segments.len(),
            2,
            "long missing gap must not be bridged"
        );
        let d = &out.sample_diagnostics[0];
        assert!(
            (d.missing_bp - 1_000.0).abs() < 1e-6,
            "expected exact 1,000 bp missing_bp, got {}",
            d.missing_bp
        );
        assert_eq!(d.out_of_panel_bp, 0.0);
        assert!(
            (d.known_bp + d.out_of_panel_bp + d.ambiguous_bp + d.missing_bp - d.total_bp).abs()
                < 1e-6
        );
    }

    #[test]
    fn diagnostics_conserve_four_states_across_known_oop_adjacent_sparse_gaps() {
        // Regression test for archive-adjacent markerless gaps:
        //   [0..40)   : Known P0
        //   [40..80)  : Ambiguous P1==P2 (starts after a 50 kb sparse gap)
        //   [80..120) : Missing (starts after a 50 kb sparse gap)
        //   [120..160): OutOfPanel (starts after a 50 kb sparse gap)
        //   [160..200): Known P3 (starts after a 50 kb sparse gap)
        // Verify exact archive agreement for Known & OOP and exact 1.000000 4-state sum.
        let n_parents = 10usize;
        let n_markers = 200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let mut pos = Vec::with_capacity(n_markers);
        let mut cm = Vec::with_capacity(n_markers);
        let mut cur_bp = 10_000u64;
        let mut cur_cm = 0.0f64;
        for m in 0..n_markers {
            if m > 0 && m % 40 == 0 {
                cur_bp += 50_000;
                cur_cm += 0.2;
            } else if m > 0 {
                cur_bp += 10_000;
                cur_cm += 0.1;
            }
            pos.push(cur_bp);
            cm.push(cur_cm);
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            if m < 40 {
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            } else if m < 80 {
                let a = joint.allele(m, 1).unwrap();
                joint.set_allele(m, 2, Some(a));
                joint.set_allele(m, n_parents, Some(a));
            } else if m < 120 {
                joint.set_allele(m, n_parents, None);
            } else if m < 160 {
                joint.set_allele(m, n_parents, Some((splitmix_bits(m, 888) & 1) as u8));
            } else {
                joint.set_allele(m, n_parents, joint.allele(m, 3));
            }
        }
        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            naohmm_emit_ambiguous_map: false,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(
            out.segments.len(),
            2,
            "expected 2 Known segments, got {:?}",
            out.segments
        );
        assert_eq!(
            out.divergent_segments.len(),
            1,
            "expected 1 OOP segment, got {:?}",
            out.divergent_segments
        );
        let archive_known_bp: f64 = out
            .segments
            .iter()
            .map(|s| (s.end_bp - s.start_bp + 1) as f64)
            .sum();
        let archive_oop_bp: f64 = out
            .divergent_segments
            .iter()
            .map(|s| (s.end_bp - s.start_bp + 1) as f64)
            .sum();
        let d = &out.sample_diagnostics[0];
        assert!((d.known_bp - archive_known_bp).abs() < 1e-6);
        assert!((d.out_of_panel_bp - archive_oop_bp).abs() < 1e-6);
        // Ambiguous block spans ~400 kb (390 kb markers + 50 kb right gap = 440 kb); Missing spans ~440 kb + adjacent gaps.
        assert!(
            d.ambiguous_bp >= 300_000.0 && d.ambiguous_bp <= 550_000.0,
            "ambiguous_bp={}",
            d.ambiguous_bp
        );
        assert!(
            d.missing_bp >= 350_000.0 && d.missing_bp <= 650_000.0,
            "missing_bp={}",
            d.missing_bp
        );
        let sum_frac =
            (d.known_bp + d.out_of_panel_bp + d.ambiguous_bp + d.missing_bp) / d.total_bp;
        assert!(
            (sum_frac - 1.0).abs() < 1e-9,
            "4-state diagnostic fractions must sum to 1.0, got {sum_frac}"
        );

        // Verify identical conservation on a diploid target (`track_weight = 0.5` per haplotype).
        let dip_layout = SampleHaplotypeLayout::from_inbred_flags(vec![false]);
        let mut dip_joint = BitHaplotypeMatrix::new(n_parents + 2, n_markers);
        for m in 0..n_markers {
            for p in 0..n_parents {
                dip_joint.set_allele(m, p, joint.allele(m, p));
            }
            let a = joint.allele(m, n_parents);
            dip_joint.set_allele(m, n_parents, a);
            dip_joint.set_allele(m, n_parents + 1, a);
        }
        let dip_out = paint_chromosome_naohmm_cancellable(
            &dip_joint,
            &ref_layout,
            &dip_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();
        let dd = &dip_out.sample_diagnostics[0];
        assert!((dd.total_bp - d.total_bp).abs() < 1e-6);
        assert!((dd.known_bp - d.known_bp).abs() < 1e-6);
        assert!((dd.out_of_panel_bp - d.out_of_panel_bp).abs() < 1e-6);
        let dip_sum =
            (dd.known_bp + dd.out_of_panel_bp + dd.ambiguous_bp + dd.missing_bp) / dd.total_bp;
        assert!(
            (dip_sum - 1.0).abs() < 1e-9,
            "diploid 4-state sum={dip_sum}"
        );
    }

    #[test]
    fn diagnostics_conserve_four_states_with_duplicate_physical_positions() {
        // Duplicate physical coordinates at a Known -> OutOfPanel transition must not
        // double-count the shared bp or push the 4-state sum above 1.0.
        let n_parents = 8usize;
        let n_markers = 60usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let mut pos = Vec::with_capacity(n_markers);
        let mut cm = Vec::with_capacity(n_markers);
        for m in 0..n_markers {
            // Force duplicate bp at m=29 and m=30 (transition boundary) with distinct cM.
            let bp = if m == 30 {
                30 * 10_000
            } else {
                (m as u64 + 1) * 10_000
            };
            pos.push(bp);
            cm.push(m as f64 * 0.1);
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            if m < 30 {
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            } else {
                joint.set_allele(m, n_parents, Some((splitmix_bits(m, 777) & 1) as u8));
            }
        }
        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();
        let d = &out.sample_diagnostics[0];
        let sum_frac =
            (d.known_bp + d.out_of_panel_bp + d.ambiguous_bp + d.missing_bp) / d.total_bp;
        assert!(
            (sum_frac - 1.0).abs() < 1e-9,
            "duplicate-position 4-state sum must equal 1.0, got {sum_frac}"
        );
    }

    #[test]
    fn diagnostics_sparse_steps_use_tiling_boundaries_on_archive_complement() {
        // Sparse 301 bp chromosome with 4 single-marker steps at [1, 101, 201, 301]:
        //   step 0 (1):   Ambiguous (P0 == P1 == target)
        //   step 1 (101): Missing
        //   step 2 (201): Ambiguous (P0 == P1 == target)
        //   step 3 (301): Missing
        // With tiling right boundaries [1..100], [101..200], [201..300], [301..301],
        // the 4-state diagnostic sum must equal the full 301 bp chromosome span.
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 2]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let pos = vec![1u64, 101, 201, 301];
        let cm = vec![0.0, 0.1, 0.2, 0.3];
        let mut joint = BitHaplotypeMatrix::new(3, 4);
        for m in 0..4 {
            joint.set_allele(m, 0, Some(1));
            joint.set_allele(m, 1, Some(1));
            if m % 2 == 0 {
                joint.set_allele(m, 2, Some(1));
            } else {
                joint.set_allele(m, 2, None);
            }
        }
        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            naohmm_emit_ambiguous_map: false,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();
        let d = &out.sample_diagnostics[0];
        assert!((d.total_bp - 301.0).abs() < 1e-6);
        assert!(
            (d.ambiguous_bp - 200.0).abs() < 1e-6,
            "ambiguous_bp={}",
            d.ambiguous_bp
        );
        assert!(
            (d.missing_bp - 101.0).abs() < 1e-6,
            "missing_bp={}",
            d.missing_bp
        );
        assert!(
            (d.known_bp + d.out_of_panel_bp + d.ambiguous_bp + d.missing_bp - d.total_bp).abs()
                < 1e-6
        );
    }

    #[test]
    fn unknown_llr_bias_monotonically_increases_oop_recall_on_related_heldout_founder() {
        // Related held-out founder shares 92% alleles with P0 (8% divergence).
        // At bias=0.0, P0 can still beat panmictic Unknown; raising `naohmm_unknown_llr_bias`
        // monotonically shifts the call toward Out-of-panel while a clean in-panel P0
        // target stays 100% Known at moderate bias.
        let n_parents = 12usize;
        let n_markers = 300usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 2, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 20_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            let a0 = joint.allele(m, 0).unwrap();
            joint.set_allele(m, n_parents, Some(a0));
            let heldout = if m % 12 == 0 { 1 - a0 } else { a0 };
            joint.set_allele(m, n_parents + 1, Some(heldout));
        }

        let mut prev_oop = -1.0f64;
        let mut oop_at_zero = 0.0f64;
        let mut oop_at_high = 0.0f64;
        let mut clean_known_at_mid = 0.0f64;
        for bias in [0.0f64, 0.15, 0.35, 0.60] {
            let cfg = HaploidIbdConfig {
                ancestry_model: super::super::types::AncestryModel::Naohmm,
                naohmm_burst_prob: 0.0,
                naohmm_min_posterior: 0.50,
                naohmm_unknown_llr_bias: bias,
                naohmm_max_adaptive_err: 0.0,
                ..HaploidIbdConfig::default()
            };
            let out = paint_chromosome_naohmm_cancellable(
                &joint,
                &ref_layout,
                &tgt_layout,
                0,
                &pos,
                &cm,
                &cfg,
                None,
            )
            .unwrap();
            let oop_frac =
                out.sample_diagnostics[1].out_of_panel_bp / out.sample_diagnostics[1].total_bp;
            assert!(
                oop_frac + 1e-6 >= prev_oop,
                "OOP recall must be non-decreasing with bias: bias={bias}, prev={prev_oop}, got={oop_frac}"
            );
            prev_oop = oop_frac;
            if bias == 0.0 {
                oop_at_zero = oop_frac;
            } else if (bias - 0.15).abs() < 1e-9 {
                clean_known_at_mid =
                    out.sample_diagnostics[0].known_bp / out.sample_diagnostics[0].total_bp;
            } else if (bias - 0.60).abs() < 1e-9 {
                oop_at_high = oop_frac;
            }
        }
        assert!(
            oop_at_high > oop_at_zero + 0.5,
            "bias sweep must expand OOP recall: zero={oop_at_zero:.3}, high={oop_at_high:.3}"
        );
        assert!(
            clean_known_at_mid > 0.99,
            "clean in-panel target must stay Known at moderate bias: {clean_known_at_mid:.3}"
        );
    }

    #[test]
    fn micro_switch_smoothing_removes_spurious_blip_while_preserving_true_introgression() {
        // 10 founders, 300 markers (0.02 cM/marker = 6.0 cM).
        // Target 0: P0 everywhere, except [140..148) (0.14 cM < 0.5 cM) where P1 matches
        // 100% and P0 has only 1 error (1/8 <= 15%): smoothing absorbs the blip.
        // Target 1: P0 everywhere, except [130..150) (0.38 cM < 0.5 cM) is a real P2
        // introgression where P0 mismatches on all 20 sites: smoothing preserves P2.
        let n_parents = 10usize;
        let n_markers = 300usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 2, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.02).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            let a0 = joint.allele(m, 0).unwrap();
            if (140..148).contains(&m) {
                let a1 = if m == 144 { 1 - a0 } else { a0 };
                joint.set_allele(m, 1, Some(a1));
                joint.set_allele(m, n_parents, Some(a1));
            } else {
                joint.set_allele(m, n_parents, Some(a0));
            }
            if (130..150).contains(&m) {
                let a2 = 1 - a0;
                joint.set_allele(m, 2, Some(a2));
                joint.set_allele(m, n_parents + 1, Some(a2));
            } else {
                joint.set_allele(m, n_parents + 1, Some(a0));
            }
        }

        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            naohmm_burst_prob: 0.0,
            naohmm_min_posterior: 0.50,
            naohmm_min_switch_cm: 0.5,
            naohmm_recomb_rate: 4.0,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();
        let segs_t0: Vec<&AncestrySegment> = out
            .segments
            .iter()
            .filter(|s| s.target_sample == 0)
            .collect();
        let segs_t1: Vec<&AncestrySegment> = out
            .segments
            .iter()
            .filter(|s| s.target_sample == 1)
            .collect();
        assert_eq!(
            segs_t0.len(),
            1,
            "spurious micro-blip must be smoothed into 1 continuous P0 segment, got {segs_t0:?}"
        );
        assert_eq!(segs_t0[0].parent_sample, 0);
        assert!(
            segs_t1.iter().any(|s| s.parent_sample == 2),
            "true short P2 introgression must be preserved, got {segs_t1:?}"
        );
    }

    #[test]
    fn emit_ambiguous_map_recovers_inpanel_tied_blocks_with_calibrated_confidence() {
        // Two identical founders P0 == P1 across the whole chromosome + 6 distinct founders.
        // With `naohmm_emit_ambiguous_map = false`, the chromosome is 100% Ambiguous (0 Known).
        // With `naohmm_emit_ambiguous_map = true`, it emits 1 Known MAP segment with
        // calibrated marginal confidence (~0.50) and `ambiguous_parents >= 2`.
        let n_parents = 8usize;
        let n_markers = 120usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            let a0 = joint.allele(m, 0).unwrap();
            joint.set_allele(m, 1, Some(a0));
            joint.set_allele(m, n_parents, Some(a0));
        }

        let cfg_strict = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            naohmm_emit_ambiguous_map: false,
            ..HaploidIbdConfig::default()
        };
        let out_strict = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_strict,
            None,
        )
        .unwrap();
        assert!(out_strict.segments.is_empty());

        let cfg_map = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            naohmm_emit_ambiguous_map: true,
            ..HaploidIbdConfig::default()
        };
        let out_map = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_map,
            None,
        )
        .unwrap();
        assert_eq!(out_map.segments.len(), 1);
        assert!(out_map.segments[0].parent_sample <= 1);
        assert!(
            (out_map.segments[0].confidence - 0.50).abs() < 0.05,
            "confidence={}",
            out_map.segments[0].confidence
        );
        assert!(out_map.segments[0].ambiguous_parents >= 2);
        let d = &out_map.sample_diagnostics[0];
        let sum_frac =
            (d.known_bp + d.out_of_panel_bp + d.ambiguous_bp + d.missing_bp) / d.total_bp;
        assert!((sum_frac - 1.0).abs() < 1e-9);
    }

    #[test]
    fn naohmm_adaptive_error_estimator_rescues_noisy_wgs_line_while_blocking_partial_oop_sample() {
        // 10 founders, 1,000 markers across 10 cM (~10 coarse 1.0 cM windows of ~100 markers each):
        //   - Target 0 (noisy WGS line): true P0 with uniform 7% genotyping noise.
        //     Dedicated `naohmm` estimator must raise `hap_err` to ~0.07 when `max_adaptive_err=0.08`.
        //   - Target 1 (out-of-panel / contaminated sample): 100% hidden external founder.
        //     Guardrail must keep `hap_err` pinned at `base_err = 0.0025`.
        let n_parents = 10usize;
        let n_markers = 1_000usize;
        let mut joint = BitHaplotypeMatrix::new(n_parents + 2, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.01).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            let a0 = joint.allele(m, 0).unwrap();
            let noisy = if (m * 7) % 100 < 7 { 1 - a0 } else { a0 };
            joint.set_allele(m, n_parents, Some(noisy));
            joint.set_allele(m, n_parents + 1, Some((splitmix_bits(m, 9999) & 1) as u8));
        }

        let hap_major = HaplotypeMajorBits::from_matrix(&joint, None).unwrap();
        let step_ranges = build_genetic_step_ranges(&cm, &pos, 0.05);
        let cands: Vec<usize> = (0..n_parents).collect();

        let err_noisy = estimate_naohmm_haplotype_error_rate(
            &hap_major,
            n_parents,
            &cands,
            &step_ranges,
            &cm,
            0.0025,
            0.08,
        );
        let err_oop = estimate_naohmm_haplotype_error_rate(
            &hap_major,
            n_parents + 1,
            &cands,
            &step_ranges,
            &cm,
            0.0025,
            0.08,
        );
        assert!(
            (err_noisy - 0.07).abs() < 0.01,
            "noisy WGS line should adapt to ~0.07, got {err_noisy:.4}"
        );
        assert!(
            (err_oop - 0.0025).abs() < 1e-12,
            "out-of-panel sample must stay pinned at base_err=0.0025, got {err_oop:.4}"
        );
    }

    #[test]
    fn path_decode_zero_switch_cost_matches_argmax_on_known_runs() {
        // Mathematical sanity check: `NaohmmDecodeMode::Path` with `naohmm_decode_switch_cost = 0.0`
        // must reproduce `NaohmmDecodeMode::Argmax` identically across Known, bridged Missing,
        // long Missing, Ambiguous, and OutOfPanel blocks.
        let n_parents = 10usize;
        let n_markers = 320usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 20_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            if m < 80 {
                // Short 2-marker missing gap at [40..42) inside Known P0.
                if (40..42).contains(&m) {
                    joint.set_allele(m, n_parents, None);
                } else {
                    joint.set_allele(m, n_parents, joint.allele(m, 0));
                }
            } else if m < 160 {
                joint.set_allele(m, n_parents, joint.allele(m, 1));
            } else if m < 220 {
                let a = joint.allele(m, 2).unwrap();
                joint.set_allele(m, 3, Some(a));
                joint.set_allele(m, n_parents, Some(a));
            } else if m < 260 {
                joint.set_allele(m, n_parents, None);
            } else {
                joint.set_allele(m, n_parents, Some((splitmix_bits(m, 777) & 1) as u8));
            }
        }

        let cfg_argmax = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            naohmm_emit_ambiguous_map: false,
            naohmm_min_switch_cm: 0.0,
            naohmm_decode: NaohmmDecodeMode::Argmax,
            ..HaploidIbdConfig::default()
        };
        let cfg_path_zero = HaploidIbdConfig {
            naohmm_decode: NaohmmDecodeMode::Path,
            naohmm_decode_switch_cost: 0.0,
            ..cfg_argmax.clone()
        };
        let out_argmax = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_argmax,
            None,
        )
        .unwrap();
        let out_path = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_path_zero,
            None,
        )
        .unwrap();

        assert_eq!(out_path.segments, out_argmax.segments);
        assert_eq!(out_path.divergent_segments, out_argmax.divergent_segments);
        let d0 = &out_argmax.sample_diagnostics[0];
        let d1 = &out_path.sample_diagnostics[0];
        assert!((d0.known_bp - d1.known_bp).abs() < 1e-6);
        assert!((d0.out_of_panel_bp - d1.out_of_panel_bp).abs() < 1e-6);
        assert!((d0.ambiguous_bp - d1.ambiguous_bp).abs() < 1e-6);
        assert!((d0.missing_bp - d1.missing_bp).abs() < 1e-6);
    }

    #[test]
    fn path_decode_reduces_near_related_jitter_and_preserves_short_introgression_with_breakpoint_pr(
    ) {
        // Controlled A/B simulation on identical posteriors (`Argmax` vs `Path`):
        // 12 inbred founders, 1,200 markers over 30.0 cM (0.025 cM/marker, 25 kb/marker = 30 Mb):
        //   - [0..400)    (10.0 cM): True P0, with near-related P1 sharing ~90% alleles and 4
        //                            short 0.20 cM (8-marker) local noise blips favoring P1.
        //   - [400..440)  ( 1.0 cM): True short P2 introgression.
        //   - [440..640)  ( 5.0 cM): True P0 clean.
        //   - [640..800)  ( 4.0 cM): True Out-of-panel external founder.
        //   - [800..960)  ( 4.0 cM): True Ambiguous (P4 == P5).
        //   - [960..1080) ( 3.0 cM): True Missing.
        //   - [1080..1200)( 3.0 cM): True P3 clean.
        let n_parents = 12usize;
        let n_markers = 1_200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 25_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.025).collect();
        let jitter_windows = [(80usize, 88usize), (160, 168), (240, 248), (320, 328)];

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            if m < 400 {
                let a0 = joint.allele(m, 0).unwrap();
                let in_jitter = jitter_windows.iter().any(|&(s, e)| (s..e).contains(&m));
                let a1 = if in_jitter {
                    if m % 2 == 0 {
                        1 - a0
                    } else {
                        a0
                    }
                } else if m % 10 == 0 {
                    1 - a0
                } else {
                    a0
                };
                joint.set_allele(m, 1, Some(a1));
                joint.set_allele(m, n_parents, Some(if in_jitter { a1 } else { a0 }));
            } else if m < 440 {
                joint.set_allele(m, n_parents, joint.allele(m, 2));
            } else if m < 640 {
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            } else if m < 800 {
                joint.set_allele(m, n_parents, Some((splitmix_bits(m, 9999) & 1) as u8));
            } else if m < 960 {
                let a4 = joint.allele(m, 4).unwrap();
                joint.set_allele(m, 5, Some(a4));
                joint.set_allele(m, n_parents, Some(a4));
            } else if m < 1080 {
                joint.set_allele(m, n_parents, None);
            } else {
                joint.set_allele(m, n_parents, joint.allele(m, 3));
            }
        }

        let cfg_argmax = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            naohmm_emit_ambiguous_map: false,
            naohmm_burst_prob: 0.0,
            naohmm_max_adaptive_err: 0.0,
            naohmm_min_switch_cm: 0.0,
            naohmm_decode: NaohmmDecodeMode::Argmax,
            ..HaploidIbdConfig::default()
        };
        let cfg_path = HaploidIbdConfig {
            naohmm_decode: NaohmmDecodeMode::Path,
            naohmm_decode_switch_cost: 0.25,
            ..cfg_argmax.clone()
        };

        let out_argmax = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_argmax,
            None,
        )
        .unwrap();
        let out_path = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_path,
            None,
        )
        .unwrap();

        // 1. Rejection / non-Known boundaries must be bit-for-bit invariant.
        assert_eq!(out_path.divergent_segments, out_argmax.divergent_segments);
        let d_arg = &out_argmax.sample_diagnostics[0];
        let d_path = &out_path.sample_diagnostics[0];
        assert!((d_arg.out_of_panel_bp - d_path.out_of_panel_bp).abs() < 1e-6);
        assert!((d_arg.ambiguous_bp - d_path.ambiguous_bp).abs() < 1e-6);
        assert!((d_arg.missing_bp - d_path.missing_bp).abs() < 1e-6);
        let sum_frac =
            (d_path.known_bp + d_path.out_of_panel_bp + d_path.ambiguous_bp + d_path.missing_bp)
                / d_path.total_bp;
        assert!((sum_frac - 1.0).abs() < 1e-9, "4-state sum={sum_frac}");

        // 2. Compute in-panel wrong-parent rate over true Known intervals.
        let truth_blocks: [(u64, u64, u32); 4] = [
            (pos[0], pos[399], 0),
            (pos[400], pos[439], 2),
            (pos[440], pos[639], 0),
            (pos[1080], pos[1199], 3),
        ];
        let eval_wrong_rate = |segs: &[AncestrySegment]| -> f64 {
            let mut called_bp = 0u64;
            let mut wrong_bp = 0u64;
            for &(ts, te, tp) in &truth_blocks {
                for seg in segs {
                    let lo = seg.start_bp.max(ts);
                    let hi = seg.end_bp.min(te);
                    if lo <= hi {
                        let ov = hi - lo + 1;
                        called_bp += ov;
                        if seg.parent_sample != tp {
                            wrong_bp += ov;
                        }
                    }
                }
            }
            assert!(called_bp > 0);
            wrong_bp as f64 / called_bp as f64
        };
        let wrong_argmax = eval_wrong_rate(&out_argmax.segments);
        let wrong_path = eval_wrong_rate(&out_path.segments);
        assert!(
            wrong_argmax > 0.01,
            "expected Argmax jitter wrong-parent rate > 1%, got {wrong_argmax:.4}"
        );
        assert!(
            wrong_path < 0.01,
            "expected Path wrong-parent rate < 1%, got {wrong_path:.4}"
        );

        // 3. Verify true 1.0 cM P2 short introgression is preserved.
        assert!(
            out_path.segments.iter().any(|s| s.parent_sample == 2),
            "Path decoding must preserve the 1.0 cM P2 introgression: {:?}",
            out_path.segments
        );

        // 4. Actual Known->Known breakpoint precision and recall (tolerance <= 250 kb).
        let true_bps = [pos[400], pos[440]];
        let eval_bp_pr = |segs: &[AncestrySegment]| -> (f64, f64) {
            let mut pred_bps = Vec::new();
            for win in segs.windows(2) {
                if win[0].parent_sample != win[1].parent_sample
                    && win[1].start_bp.saturating_sub(win[0].end_bp) <= 250_000
                {
                    pred_bps.push(win[1].start_bp);
                }
            }
            let mut matched_true = vec![false; true_bps.len()];
            let mut tp = 0usize;
            for &pb in &pred_bps {
                if let Some((idx, _)) = true_bps
                    .iter()
                    .enumerate()
                    .find(|&(i, &tb)| !matched_true[i] && pb.abs_diff(tb) <= 250_000)
                {
                    matched_true[idx] = true;
                    tp += 1;
                }
            }
            let prec = if pred_bps.is_empty() {
                0.0
            } else {
                tp as f64 / pred_bps.len() as f64
            };
            let rec = tp as f64 / true_bps.len() as f64;
            (prec, rec)
        };
        let (prec_argmax, rec_argmax) = eval_bp_pr(&out_argmax.segments);
        let (prec_path, rec_path) = eval_bp_pr(&out_path.segments);
        assert!(
            (rec_path - 1.0).abs() < 1e-12,
            "Path breakpoint recall must be 1.0 (rec_argmax={rec_argmax:.2}, rec_path={rec_path:.2})"
        );
        assert!(
            (prec_path - 1.0).abs() < 1e-12 && prec_path > prec_argmax,
            "Path breakpoint precision ({prec_path:.2}) must equal 1.0 and exceed Argmax ({prec_argmax:.2})"
        );
    }

    #[test]
    fn adaptive_error_low_cap_clamps_instead_of_collapsing_to_base_err() {
        let n_markers = 1_000usize;
        let n_parents = 6usize;
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.01).collect();
        for m in 0..n_markers {
            for p in 0..n_parents {
                let a = (splitmix_bits(m, p + 17) & 1) as u8;
                joint.set_allele(m, p, Some(a));
            }
            let p0 = joint.allele(m, 0).unwrap();
            let flipped = ((m * 7) % 100) < 3; // uniform 3% noise
            joint.set_allele(m, n_parents, Some(if flipped { 1 - p0 } else { p0 }));
        }
        let hap_major = HaplotypeMajorBits::from_matrix(&joint, None).unwrap();
        let steps = build_genetic_step_ranges(&cm, &pos, 0.05);
        let cands: Vec<usize> = (0..n_parents).collect();

        let est_capped = estimate_naohmm_haplotype_error_rate(
            &hap_major, n_parents, &cands, &steps, &cm, 0.0025, 0.015,
        );
        assert!(
            (est_capped - 0.015).abs() < 1e-9,
            "expected noisy 3% target with cap=0.015 to clamp to 0.015, got {est_capped}"
        );
        let est_disabled = estimate_naohmm_haplotype_error_rate(
            &hap_major, n_parents, &cands, &steps, &cm, 0.0025, 0.0,
        );
        assert!((est_disabled - 0.0025).abs() < 1e-12);
    }

    #[test]
    fn window_loro_divergence_excludes_diploid_same_sample_twin_and_recovers_clade_distance() {
        let n_markers = 600usize;
        let n_samples = 4usize;
        let n_haps = n_samples * 2;
        let mut joint = BitHaplotypeMatrix::new(n_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.01).collect();
        for m in 0..n_markers {
            let anc = (splitmix_bits(m, 101) & 1) as u8;
            for s in 0..n_samples {
                // Each founder differs ~5% from shared ancestor => ~9.5% cross-sample distance,
                // while its two diploid haplotypes are 100% identical (0% within-sample distance).
                let flip = (splitmix_bits(m, 500 + s) % 20) == 0;
                let a = if flip { 1 - anc } else { anc };
                joint.set_allele(m, s * 2, Some(a));
                joint.set_allele(m, s * 2 + 1, Some(a));
            }
        }
        let hap_major = HaplotypeMajorBits::from_matrix(&joint, None).unwrap();
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![false; n_samples]);
        let steps = build_genetic_step_ranges(&cm, &pos, 0.05);
        let loro =
            compute_window_loro_divergence(&hap_major, &ref_layout, n_haps, &steps, &cm, None)
                .unwrap()
                .expect("expected valid LORO profile for 4 diploid reference samples");
        assert_eq!(loro.len(), steps.len());
        for (t, &d) in loro.iter().enumerate() {
            assert!(
                (0.05..=0.15).contains(&d),
                "step {t} LORO divergence {d:.4} should reflect ~9.5% cross-sample distance, not 0% within-sample diploid twin"
            );
        }

        // Single diploid sample (2 haplotypes of the same individual) has no cross-sample LORO pair.
        let one_sample_layout = SampleHaplotypeLayout::from_inbred_flags(vec![false]);
        let none_loro =
            compute_window_loro_divergence(&hap_major, &one_sample_layout, 2, &steps, &cm, None)
                .unwrap();
        assert!(none_loro.is_none());
    }

    #[test]
    fn near_related_panel_background_rejects_sister_oop_while_retaining_inpanel_and_conservation() {
        // 12 inbred founders in 3 clades of 4 sister founders each (~10% within-clade divergence,
        // ~45% between-clade divergence), 6000 markers across 3 cM (100 markers per 0.05 cM step,
        // matching WGS effective marker density n_eff ~ 14.4).
        let n_markers = 6_000usize;
        let n_parents = 12usize;
        let n_targets = 2usize; // T0 = true in-panel P0 (2% noise); T1 = unseen 5th member of Clade 0
        let mut joint = BitHaplotypeMatrix::new(n_parents + n_targets, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 1_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.0005).collect();

        for m in 0..n_markers {
            let mut clade_anc = [0u8; 3];
            for (c, slot) in clade_anc.iter_mut().enumerate() {
                *slot = (splitmix_bits(m, 300 + c) & 1) as u8;
            }
            for p in 0..n_parents {
                let c = p / 4;
                let flip = (splitmix_bits(m, 1000 + p) % 18) == 0; // ~5.5% from clade ancestor => ~10.4% pairwise
                let a = if flip { 1 - clade_anc[c] } else { clade_anc[c] };
                joint.set_allele(m, p, Some(a));
            }
            // Target 0: true in-panel P0 with 2% genotyping/imputation noise.
            let p0 = joint.allele(m, 0).unwrap();
            let t0_flip = (splitmix_bits(m, 7001) % 50) == 0;
            joint.set_allele(m, n_parents, Some(if t0_flip { 1 - p0 } else { p0 }));

            // Target 1: unseen 5th clade-0 founder (~7.7% from clade-0 ancestor => ~12.4% from P0..P3),
            // which still has positive LLR against independent-site U_indep at eps=0.025,
            // yet is cleanly rejected by the LORO-calibrated near-related panel mixture U_panel.
            let t1_flip = (splitmix_bits(m, 7002) % 13) == 0;
            let t1_a = if t1_flip {
                1 - clade_anc[0]
            } else {
                clade_anc[0]
            };
            joint.set_allele(m, n_parents + 1, Some(t1_a));
        }

        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_targets]);

        let cfg_indep = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ancestry_error_rate: 0.025,
            naohmm_max_adaptive_err: 0.0,
            naohmm_min_switch_cm: 0.0,
            naohmm_near_bg_weight: 0.0,
            ..HaploidIbdConfig::default()
        };
        let cfg_near = HaploidIbdConfig {
            naohmm_near_bg_weight: 0.80,
            ..cfg_indep.clone()
        };

        let out_indep = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_indep,
            None,
        )
        .unwrap();
        let out_near = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_near,
            None,
        )
        .unwrap();

        // Target 0 (true in-panel P0) stays >95% Known(P0) with near-related background enabled.
        let d0_near = &out_near.sample_diagnostics[0];
        let known0 = d0_near.known_bp / d0_near.total_bp;
        assert!(
            known0 >= 0.95,
            "true in-panel target must remain >=95% Known under near-bg, got {known0:.4}"
        );
        assert!(
            out_near
                .segments
                .iter()
                .filter(|s| s.target_sample == 0)
                .all(|s| s.parent_sample == 0),
            "true in-panel target should call only P0"
        );

        // Target 1 (unseen clade-0 sister founder) escapes U_indep, but is caught as OutOfPanel under near-bg.
        let d1_indep = &out_indep.sample_diagnostics[1];
        let d1_near = &out_near.sample_diagnostics[1];
        let oop1_indep = d1_indep.out_of_panel_bp / d1_indep.total_bp;
        let oop1_near = d1_near.out_of_panel_bp / d1_near.total_bp;
        assert!(
            oop1_near >= 0.70 && oop1_near > oop1_indep + 0.40,
            "near-related sister OOP recall must jump sharply under near-bg (indep={oop1_indep:.4}, near={oop1_near:.4})"
        );

        // Strict 4-state conservation holds for both targets.
        for (ti, d) in out_near.sample_diagnostics.iter().enumerate() {
            let sum_frac =
                (d.known_bp + d.out_of_panel_bp + d.ambiguous_bp + d.missing_bp) / d.total_bp;
            assert!(
                (sum_frac - 1.0).abs() < 1e-9,
                "target {ti} 4-state conservation violated: sum={sum_frac}"
            );
        }
    }

    #[test]
    fn near_bg_locally_missing_candidate_uses_same_unknown_denominator() {
        // Regression test for P1 denominator consistency:
        // Candidate P11 is observed on [0..200) (so it remains in `active_candidates`)
        // and locally all-missing (`comp == 0`) on [200..6000). Under `near_bg_weight > 0`,
        // its emission relative to `U_composite` must be `0.0 - e_u = -e_u` rather than `0.0`,
        // so it cannot steal posterior mass from `Unknown` on a near-related OOP target.
        let n_markers = 6_000usize;
        let n_parents = 12usize;
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 1_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.0005).collect();

        for m in 0..n_markers {
            let mut clade_anc = [0u8; 3];
            for (c, slot) in clade_anc.iter_mut().enumerate() {
                *slot = (splitmix_bits(m, 300 + c) & 1) as u8;
            }
            for p in 0..n_parents {
                if p == n_parents - 1 && m >= 200 {
                    joint.set_allele(m, p, None);
                    continue;
                }
                let c = p / 4;
                let flip = (splitmix_bits(m, 1000 + p) % 18) == 0;
                let a = if flip { 1 - clade_anc[c] } else { clade_anc[c] };
                joint.set_allele(m, p, Some(a));
            }
            let t_flip = (splitmix_bits(m, 7002) % 13) == 0;
            let t_a = if t_flip {
                1 - clade_anc[0]
            } else {
                clade_anc[0]
            };
            joint.set_allele(m, n_parents, Some(t_a));
        }

        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ancestry_error_rate: 0.025,
            naohmm_max_adaptive_err: 0.0,
            naohmm_min_switch_cm: 0.0,
            naohmm_near_bg_weight: 0.80,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();

        assert!(
            out.segments
                .iter()
                .all(|s| s.parent_sample != (n_parents as u32 - 1)),
            "locally missing P11 must not be called as Known: {:?}",
            out.segments
        );
        let d = &out.sample_diagnostics[0];
        let oop_frac = d.out_of_panel_bp / d.total_bp;
        assert!(
            oop_frac >= 0.70,
            "locally missing candidate must not suppress OOP recall under near-bg: oop={oop_frac:.4}"
        );
        let sum_frac =
            (d.known_bp + d.out_of_panel_bp + d.ambiguous_bp + d.missing_bp) / d.total_bp;
        assert!((sum_frac - 1.0).abs() < 1e-9, "4-state sum={sum_frac}");
    }

    #[test]
    fn near_bg_locally_missing_candidate_cannot_steal_distant_oop() {
        // Symmetric regression test for P1 denominator clamping on distant OOP:
        // Candidate P11 is observed on [0..200) (active) and locally all-missing (`comp == 0`)
        // on [200..6000), while the target is a 50%-divergent distant OOP founder (`e_u < 0`).
        // Excluding `comp == 0` from `e_panel` and clamping its adjustment to `e_u.max(0.0)`
        // ensures P11 gets zero positive emission reward over `Unknown` and cannot call Known
        // or suppress `OutOfPanel`.
        let n_markers = 6_000usize;
        let n_parents = 12usize;
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 1_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.0005).collect();

        for m in 0..n_markers {
            let mut clade_anc = [0u8; 3];
            for (c, slot) in clade_anc.iter_mut().enumerate() {
                *slot = (splitmix_bits(m, 300 + c) & 1) as u8;
            }
            for p in 0..n_parents {
                if p == n_parents - 1 && m >= 200 {
                    joint.set_allele(m, p, None);
                    continue;
                }
                let c = p / 4;
                let flip = (splitmix_bits(m, 1000 + p) % 18) == 0;
                let a = if flip { 1 - clade_anc[c] } else { clade_anc[c] };
                joint.set_allele(m, p, Some(a));
            }
            // Distant OOP target independent of all 3 clades (~50% mismatch to every founder).
            joint.set_allele(m, n_parents, Some((splitmix_bits(m, 99999) & 1) as u8));
        }

        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ancestry_error_rate: 0.025,
            naohmm_max_adaptive_err: 0.0,
            naohmm_min_switch_cm: 0.0,
            naohmm_near_bg_weight: 0.80,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();

        assert!(
            out.segments
                .iter()
                .all(|s| s.parent_sample != (n_parents as u32 - 1)),
            "locally missing P11 must not be called as Known on distant OOP: {:?}",
            out.segments
        );
        let d = &out.sample_diagnostics[0];
        let oop_frac = d.out_of_panel_bp / d.total_bp;
        assert!(
            oop_frac >= 0.90,
            "locally missing candidate must not suppress distant OOP recall: oop={oop_frac:.4}"
        );
        let sum_frac =
            (d.known_bp + d.out_of_panel_bp + d.ambiguous_bp + d.missing_bp) / d.total_bp;
        assert!((sum_frac - 1.0).abs() < 1e-9, "4-state sum={sum_frac}");
    }

    #[test]
    fn adaptive_error_20pct_guardrail_rescues_partial_noisy_chrom_while_blocking_95oop() {
        // 10 founders, 1,000 markers across 10 cM (~10 coarse 1.0 cM windows of ~100 markers):
        //   - Target 0 (MG_26/MG_31-like): 30% in-panel P0 with 3.5% noise + 70% external OOP.
        //     The 20% guardrail allows `hap_err` to adapt to ~0.035 instead of collapsing to 0.0025.
        //   - Target 1 (MG_1572/MG_908-like): 5% in-panel P0 + 95% external OOP.
        //     Still blocked by the 20% guardrail (and >=2 windows rule), staying pinned at 0.0025.
        let n_parents = 10usize;
        let n_markers = 1_000usize;
        let mut joint = BitHaplotypeMatrix::new(n_parents + 2, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.01).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, p) & 1) as u8));
            }
            let a0 = joint.allele(m, 0).unwrap();
            let ext = (splitmix_bits(m, 8888) & 1) as u8;
            if m < 300 {
                let noisy = if (m * 7) % 200 < 7 { 1 - a0 } else { a0 };
                joint.set_allele(m, n_parents, Some(noisy));
            } else {
                joint.set_allele(m, n_parents, Some(ext));
            }
            if m < 50 {
                joint.set_allele(m, n_parents + 1, Some(a0));
            } else {
                joint.set_allele(m, n_parents + 1, Some(ext));
            }
        }

        let hap_major = HaplotypeMajorBits::from_matrix(&joint, None).unwrap();
        let step_ranges = build_genetic_step_ranges(&cm, &pos, 0.05);
        let cands: Vec<usize> = (0..n_parents).collect();

        let err_partial = estimate_naohmm_haplotype_error_rate(
            &hap_major,
            n_parents,
            &cands,
            &step_ranges,
            &cm,
            0.0025,
            0.05,
        );
        let err_sentinel = estimate_naohmm_haplotype_error_rate(
            &hap_major,
            n_parents + 1,
            &cands,
            &step_ranges,
            &cm,
            0.0025,
            0.05,
        );
        assert!(
            (err_partial - 0.035).abs() < 0.01,
            "30% in-panel noisy chromosome must adapt to ~0.035, got {err_partial:.4}"
        );
        assert!(
            (err_sentinel - 0.0025).abs() < 1e-12,
            "95% OOP sentinel must remain pinned at base_err=0.0025, got {err_sentinel:.4}"
        );
    }

    #[test]
    fn moderate_heavy_tail_burst_rescues_10pct_inpanel_noise_while_rejecting_20pct_oop() {
        // 12 founders, 3,000 markers over 3.0 cM (50 markers/step, WGS-like density):
        //   - Target 0: true in-panel P0 with 2.5% baseline noise and a 10% local imputation-noise
        //     interior block on [1000..2000). Default heavy-tail (`BURST_ERR_RATE=0.12`,
        //     `naohmm_burst_prob=0.02`) keeps Target 0 >= 95% Known(P0).
        //   - Target 1: 22%-divergent true out-of-panel haplotype. Default heavy-tail does NOT
        //     absorb true OOP (`oop >= 0.70`).
        let n_parents = 12usize;
        let n_markers = 3_000usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 2, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 1_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.001).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, 2000 + p) & 1) as u8));
            }
            let a0 = joint.allele(m, 0).unwrap();
            let flip0 = if (1000..2000).contains(&m) {
                (splitmix_bits(m, 9001) % 10) == 0 // 10% local noise
            } else {
                (splitmix_bits(m, 9001) % 40) == 0 // 2.5% baseline noise
            };
            joint.set_allele(m, n_parents, Some(if flip0 { 1 - a0 } else { a0 }));

            let flip1 = (splitmix_bits(m, 9002) % 100) < 22; // 22% divergent true OOP
            joint.set_allele(m, n_parents + 1, Some(if flip1 { 1 - a0 } else { a0 }));
        }

        let cfg = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ancestry_error_rate: 0.025,
            naohmm_max_adaptive_err: 0.0,
            ..HaploidIbdConfig::default()
        };
        let out = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .unwrap();

        let d0 = &out.sample_diagnostics[0];
        let known0 = d0.known_bp / d0.total_bp;
        assert!(
            known0 >= 0.95,
            "10% local noise interior block must stay >=95% Known(P0), got {known0:.4}"
        );
        assert!(
            out.segments
                .iter()
                .filter(|s| s.target_sample == 0)
                .all(|s| s.parent_sample == 0),
            "Target 0 should call only P0"
        );

        let d1 = &out.sample_diagnostics[1];
        let oop1 = d1.out_of_panel_bp / d1.total_bp;
        assert!(
            oop1 >= 0.70,
            "22%-divergent OOP target must still be rejected under BURST_ERR_RATE=0.12, got oop={oop1:.4}"
        );
    }

    #[test]
    fn flank_sticky_map_eliminates_shared_ibs_tie_oscillations_and_spurious_transition_islands() {
        let n_parents = 3usize;
        let obs = vec![10u32; 20];
        let cm_lens = vec![0.10f64; 20]; // 2.0 cM run

        // Case A: Same-parent flank (L=0, R=0) with alternating 0.47/0.52 tie between P0 and P1.
        // Flank-sticky DP must hold P0 across all 20 steps (0 switches).
        let mut gamma_a = vec![0.0f64; 20 * n_parents];
        for t in 0..20 {
            let (g0, g1) = if t % 2 == 0 {
                (0.47, 0.52)
            } else {
                (0.51, 0.48)
            };
            gamma_a[t * n_parents] = g0;
            gamma_a[t * n_parents + 1] = g1;
            gamma_a[t * n_parents + 2] = 0.01;
        }
        let path_a = decode_ambiguous_map_run_pinned(
            &gamma_a,
            &cm_lens,
            &obs,
            0,
            20,
            n_parents,
            Some(0),
            Some(0),
            AMBIGUOUS_MAP_STICKY_SWITCH_CM,
        );
        assert!(
            path_a.iter().all(|&p| p == 0),
            "same-flank 50/50 IBS tie must stick cleanly to P0, got {path_a:?}"
        );

        // Case B: Transition band (L=0, R=1) where P0 falls and P1 rises, while spurious 3rd
        // parent P2 briefly leads at the midpoint. Must produce a single monotonic 0 -> 1 split
        // with zero P2 island.
        let mut gamma_b = vec![0.0f64; 10 * n_parents];
        for t in 0..10 {
            let frac = (t as f64 + 0.5) / 10.0;
            if t == 4 || t == 5 {
                gamma_b[t * n_parents] = 0.31;
                gamma_b[t * n_parents + 1] = 0.31;
                gamma_b[t * n_parents + 2] = 0.36;
            } else {
                gamma_b[t * n_parents] = 0.85 * (1.0 - frac);
                gamma_b[t * n_parents + 1] = 0.85 * frac;
                gamma_b[t * n_parents + 2] = 0.10;
            }
        }
        let path_b = decode_ambiguous_map_run_pinned(
            &gamma_b,
            &cm_lens[..10],
            &obs[..10],
            0,
            10,
            n_parents,
            Some(0),
            Some(1),
            AMBIGUOUS_MAP_STICKY_SWITCH_CM,
        );
        assert!(
            !path_b.contains(&2),
            "spurious 3rd parent P2 must not intrude into 0->1 transition: {path_b:?}"
        );
        let switches_b = path_b.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(
            switches_b <= 1 && path_b[0] == 0 && path_b[9] == 1,
            "transition band must make 1 clean monotonic 0->1 switch, got {path_b:?}"
        );

        // Case C: Same-parent flank (L=0, R=0) containing a genuine 2.0 cM interior introgression
        // of P2 (P2=0.70, P0=0.05 -> regret 2.0 * 0.65 = 1.30 cM > 2 * 0.50 cM). Must preserve P2.
        let mut gamma_c = vec![0.0f64; 20 * n_parents];
        for t in 0..20 {
            gamma_c[t * n_parents] = 0.05;
            gamma_c[t * n_parents + 1] = 0.05;
            gamma_c[t * n_parents + 2] = 0.70;
        }
        let path_c = decode_ambiguous_map_run_pinned(
            &gamma_c,
            &cm_lens,
            &obs,
            0,
            20,
            n_parents,
            Some(0),
            Some(0),
            AMBIGUOUS_MAP_STICKY_SWITCH_CM,
        );
        assert!(
            path_c.iter().all(|&p| p == 2),
            "genuinely dominant 2.0 cM interior P2 block must be preserved, got {path_c:?}"
        );

        // Case D: Unanchored pure 50/50 alternating tie (L=None, R=None) collapses to 1 parent.
        let path_d = decode_ambiguous_map_run_pinned(
            &gamma_a,
            &cm_lens,
            &obs,
            0,
            20,
            n_parents,
            None,
            None,
            AMBIGUOUS_MAP_STICKY_SWITCH_CM,
        );
        let switches_d = path_d.windows(2).filter(|w| w[0] != w[1]).count();
        assert_eq!(
            switches_d, 0,
            "unanchored alternating 50/50 tie must collapse to 1 segment, got {path_d:?}"
        );
    }

    #[test]
    fn flank_sticky_map_end_to_end_eliminates_ibs_tie_fragmentation_and_preserves_strict_and_oop() {
        // 12 inbred founders, 2,000 markers over 20.0 cM (0.01 cM/marker, 10 kb/marker = 20 Mb):
        //   - [0..500)     (5.0 cM): P0 clean (ConfidentKnown)
        //   - [500..1100)  (6.0 cM): Shared IBS block where P1 == P2 (both ~50% posterior),
        //                            with sparse alternating 1-SNP blips so naive stepwise MAP
        //                            argmax would oscillate P1 <-> P2 across the block.
        //   - [1100..1500) (4.0 cM): P3 clean (ConfidentKnown)
        //   - [1500..2000) (5.0 cM): External Out-of-panel founder
        let n_parents = 12usize;
        let n_markers = 2_000usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 1, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.01).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some((splitmix_bits(m, 3000 + p) & 1) as u8));
            }
            if m < 500 {
                let a0 = joint.allele(m, 0).unwrap();
                if m >= 450 {
                    joint.set_allele(m, 1, Some(1 - a0));
                    joint.set_allele(m, 2, Some(1 - a0));
                }
                joint.set_allele(m, n_parents, Some(a0));
            } else if m < 1100 {
                let a1 = joint.allele(m, 1).unwrap();
                let favor_p2 = m == 650 || m == 850;
                let favor_p1 = m == 750 || m == 950;
                let a2 = if favor_p2 || favor_p1 { 1 - a1 } else { a1 };
                joint.set_allele(m, 2, Some(a2));
                let tgt = if favor_p2 { a2 } else { a1 };
                joint.set_allele(m, n_parents, Some(tgt));
            } else if m < 1500 {
                let a3 = joint.allele(m, 3).unwrap();
                if m < 1150 {
                    joint.set_allele(m, 1, Some(1 - a3));
                    joint.set_allele(m, 2, Some(1 - a3));
                }
                joint.set_allele(m, n_parents, Some(a3));
            } else {
                joint.set_allele(m, n_parents, Some((splitmix_bits(m, 88888) & 1) as u8));
            }
        }

        // Default MAP mode (with min_switch_cm = 0 to prove flank-sticky DP alone removes jitter)
        let cfg_map = HaploidIbdConfig {
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            ancestry_error_rate: 0.05,
            naohmm_max_adaptive_err: 0.0,
            naohmm_min_switch_cm: 0.0,
            naohmm_emit_ambiguous_map: true,
            ..HaploidIbdConfig::default()
        };
        let out_map = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_map,
            None,
        )
        .unwrap();

        assert_eq!(
            out_map.segments.len(),
            3,
            "flank-sticky MAP must emit 3 clean segments [P0, P1|P2, P3] without IBS tie oscillations, got {:?}",
            out_map.segments
        );
        assert_eq!(out_map.segments[0].parent_sample, 0);
        assert!(
            out_map.segments[1].parent_sample == 1 || out_map.segments[1].parent_sample == 2,
            "middle IBS tie must resolve cleanly to P1 or P2, got {:?}",
            out_map.segments[1]
        );
        assert!(
            out_map.segments[1].ambiguous_parents >= 2,
            "IBS tie must preserve ambiguous_parents >= 2, got {}",
            out_map.segments[1].ambiguous_parents
        );
        assert_eq!(out_map.segments[2].parent_sample, 3);
        assert_eq!(
            out_map.divergent_segments.len(),
            1,
            "Out-of-panel tail must remain cleanly rejected: {:?}",
            out_map.divergent_segments
        );
        let dm = &out_map.sample_diagnostics[0];
        let oop_map = dm.out_of_panel_bp / dm.total_bp;
        assert!(oop_map >= 0.22, "expected ~25% OOP, got {oop_map:.4}");
        let sum_map =
            (dm.known_bp + dm.out_of_panel_bp + dm.ambiguous_bp + dm.missing_bp) / dm.total_bp;
        assert!((sum_map - 1.0).abs() < 1e-9, "4-state sum={sum_map}");

        // Strict mode must remain completely untouched (IBS block stays Ambiguous, OOP identical).
        let cfg_strict = HaploidIbdConfig {
            naohmm_emit_ambiguous_map: false,
            ..cfg_map.clone()
        };
        let out_strict = paint_chromosome_naohmm_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg_strict,
            None,
        )
        .unwrap();
        let ds = &out_strict.sample_diagnostics[0];
        assert!(
            ds.ambiguous_bp / ds.total_bp >= 0.20,
            "strict mode must still mark shared IBS block as Ambiguous, got {:.4}",
            ds.ambiguous_bp / ds.total_bp
        );
        assert!(
            (dm.out_of_panel_bp - ds.out_of_panel_bp).abs() < 1e-6,
            "flank-sticky MAP must not alter OutOfPanel boundaries: map={} strict={}",
            dm.out_of_panel_bp,
            ds.out_of_panel_bp
        );
    }

    #[test]
    fn default_naohmm_end_to_end_diploid_phased_unphased_and_hemi_oop_validation() {
        // End-to-end validation under `HaploidIbdConfig::default()` (`AncestryModel::Naohmm`):
        // - Mixed inbred + diploid target panel (`PloidyMode::Auto`)
        // - 50% swapped REF/ALT markers between target and reference VCFs
        // - `F2_phased`: hap 0 = P0 -> P1 crossover, hap 1 = P2 -> OutOfPanel (hemi-OOP)
        // - `F1_unphased`: unphased 0/1 diploid heterozygote (P3 + P4) phased via 1-pass PBWT
        // - `Inbred_P5`: inbred target matching P5
        // - Verifies `.naohmm_diagnostics.tsv` output and 4-state conservation.
        assert_eq!(
            HaploidIbdConfig::default().ancestry_model,
            super::super::types::AncestryModel::Viterbi
        );

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let ref_path = dir.join(format!("janusx_naohmm_dip_ref_{pid}_{unique}.vcf"));
        let tgt_path = dir.join(format!("janusx_naohmm_dip_tgt_{pid}_{unique}.vcf"));
        let out_path = dir.join(format!("janusx_naohmm_dip_out_{pid}_{unique}"));

        let n_parents = 8usize;
        let n_markers = 400usize;
        let mut ref_vcf = String::from(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
        );
        for p in 0..n_parents {
            ref_vcf.push_str(&format!("\tP{p}"));
        }
        ref_vcf.push('\n');

        let mut tgt_vcf = String::from(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF2_phased\tF1_unphased\tInbred_P5\n",
        );

        for m in 0..n_markers {
            let pos = (m as u64 + 1) * 100_000; // 0.1 Mb = 0.1 cM per marker (40 cM total)
            let mut pa = [0u8; 8];
            for p in 0..n_parents {
                pa[p] = (splitmix_bits(m, p + 10) & 1) as u8;
            }
            ref_vcf.push_str(&format!("1\t{pos}\tv{m}\tA\tG\t.\tPASS\t.\tGT"));
            for &a in &pa {
                ref_vcf.push_str(&format!("\t{a}|{a}"));
            }
            ref_vcf.push('\n');

            // F2_phased: hap 0 = P0 [0..200) -> P1 [200..400), hap 1 = P2 [0..200) -> OOP [200..400)
            let f2_h0 = if m < 200 { pa[0] } else { pa[1] };
            let f2_h1 = if m < 200 {
                pa[2]
            } else {
                (splitmix_bits(m, 999) & 1) as u8
            };
            // F1_unphased: unphased heterozygote of P3 + P4 with canonical allele order (0/1).
            let f1_a = pa[3].min(pa[4]);
            let f1_b = pa[3].max(pa[4]);
            let inb_a = pa[5];

            // Swap REF/ALT on odd markers in target VCF to exercise allele alignment.
            let swap = (m & 1) == 1;
            let (t_ref, t_alt, flip) = if swap {
                ("G", "A", 1u8)
            } else {
                ("A", "G", 0u8)
            };
            let f2_h0_enc = f2_h0 ^ flip;
            let f2_h1_enc = f2_h1 ^ flip;
            let f1_a_enc = (f1_a ^ flip).min(f1_b ^ flip);
            let f1_b_enc = (f1_a ^ flip).max(f1_b ^ flip);
            let inb_enc = inb_a ^ flip;
            tgt_vcf.push_str(&format!(
                "1\t{pos}\tv{m}\t{t_ref}\t{t_alt}\t.\tPASS\t.\tGT\t{f2_h0_enc}|{f2_h1_enc}\t{f1_a_enc}/{f1_b_enc}\t{inb_enc}|{inb_enc}\n"
            ));
        }

        std::fs::write(&ref_path, ref_vcf).unwrap();
        std::fs::write(&tgt_path, tgt_vcf).unwrap();

        let cfg = HaploidIbdConfig {
            target: tgt_path.clone(),
            reference: Some(ref_path.clone()),
            output: out_path.clone(),
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            write_tsv: true,
            naohmm_write_diagnostics: true,
            ..HaploidIbdConfig::default()
        };
        let summary = super::super::run_haploid_ibd(cfg)
            .expect("default naohmm end-to-end diploid run must succeed");
        assert_eq!(summary.inbred_samples, 1);
        assert_eq!(summary.diploid_samples, 2);
        assert_eq!(summary.aligned_exact_markers, 200);
        assert_eq!(summary.aligned_swapped_markers, 200);
        assert_eq!(summary.aligned_incompatible_markers, 0);

        let diag_path = summary
            .naohmm_diagnostics_path
            .expect("naohmm_diagnostics_path present");
        assert!(
            diag_path.ends_with(".naohmm_diagnostics.tsv"),
            "unexpected diagnostics path: {diag_path}"
        );
        let diag_text = std::fs::read_to_string(&diag_path).unwrap();
        let mut diag_by_sample: HashMap<String, (f64, f64, f64, f64)> = HashMap::new();
        for line in diag_text.lines().skip(1) {
            let cols: Vec<&str> = line.split('\t').collect();
            let k: f64 = cols[1].parse().unwrap();
            let o: f64 = cols[2].parse().unwrap();
            let a: f64 = cols[3].parse().unwrap();
            let ms: f64 = cols[4].parse().unwrap();
            assert!(
                (k + o + a + ms - 1.0).abs() < 1e-4,
                "4-state fractions for {} must sum to 1.0: {}+{}+{}+{}",
                cols[0],
                k,
                o,
                a,
                ms
            );
            diag_by_sample.insert(cols[0].to_owned(), (k, o, a, ms));
        }

        let (f2_k, f2_o, _, _) = diag_by_sample["F2_phased"];
        assert!(
            (0.70..=0.80).contains(&f2_k) && (0.20..=0.30).contains(&f2_o),
            "F2_phased should be ~75% Known + ~25% OOP, got known={f2_k:.4} oop={f2_o:.4}"
        );
        let (f1_k, f1_o, _, _) = diag_by_sample["F1_unphased"];
        assert!(
            f1_k >= 0.90 && f1_o <= 0.05,
            "F1_unphased should be >=90% Known with low OOP, got known={f1_k:.4} oop={f1_o:.4}"
        );
        let (inb_k, inb_o, _, _) = diag_by_sample["Inbred_P5"];
        assert!(
            inb_k >= 0.98 && inb_o <= 0.01,
            "Inbred_P5 should be >=98% Known, got known={inb_k:.4} oop={inb_o:.4}"
        );

        // Verify per-haplotype parent assignments in exported TSV.
        let tsv_path = summary.tsv_path.expect("tsv_path present");
        let gz_file = std::fs::File::open(&tsv_path).unwrap();
        let mut dec = flate2::read::GzDecoder::new(gz_file);
        let mut tsv_text = String::new();
        std::io::Read::read_to_string(&mut dec, &mut tsv_text).unwrap();

        let mut span_by_key: HashMap<(String, String, String), u64> = HashMap::new();
        for line in tsv_text.lines().skip(1) {
            let cols: Vec<&str> = line.split('\t').collect();
            let sample = cols[0].to_owned();
            let hap = cols[1].to_owned();
            let start_bp: u64 = cols[3].parse().unwrap();
            let end_bp: u64 = cols[4].parse().unwrap();
            let parent = cols[7].to_owned();
            *span_by_key.entry((sample, hap, parent)).or_insert(0) += end_bp - start_bp + 1;
        }
        let f2_h0_p0 = *span_by_key
            .get(&("F2_phased".into(), "0".into(), "P0".into()))
            .unwrap_or(&0);
        let f2_h0_p1 = *span_by_key
            .get(&("F2_phased".into(), "0".into(), "P1".into()))
            .unwrap_or(&0);
        let f2_h1_p2 = *span_by_key
            .get(&("F2_phased".into(), "1".into(), "P2".into()))
            .unwrap_or(&0);
        assert!(
            f2_h0_p0 >= 18_000_000 && f2_h0_p1 >= 18_000_000,
            "F2_phased hap 0 must recover P0 ({f2_h0_p0} bp) and P1 ({f2_h0_p1} bp)"
        );
        assert!(
            (18_000_000..=22_000_000).contains(&f2_h1_p2),
            "F2_phased hap 1 must recover ~20 Mb of P2 with right half OOP, got {f2_h1_p2} bp"
        );

        let f1_p3_total: u64 = ["0", "1"]
            .iter()
            .map(|h| {
                *span_by_key
                    .get(&("F1_unphased".into(), (*h).into(), "P3".into()))
                    .unwrap_or(&0)
            })
            .sum();
        let f1_p4_total: u64 = ["0", "1"]
            .iter()
            .map(|h| {
                *span_by_key
                    .get(&("F1_unphased".into(), (*h).into(), "P4".into()))
                    .unwrap_or(&0)
            })
            .sum();
        assert!(
            f1_p3_total >= 35_000_000 && f1_p4_total >= 35_000_000,
            "F1_unphased must recover both P3 ({f1_p3_total} bp) and P4 ({f1_p4_total} bp) after 1-pass PBWT phasing"
        );
        let inb_p5 = *span_by_key
            .get(&("Inbred_P5".into(), "0".into(), "P5".into()))
            .unwrap_or(&0);
        assert!(
            inb_p5 >= 39_000_000,
            "Inbred_P5 must recover P5 across swapped REF/ALT markers, got {inb_p5} bp"
        );

        let _ = std::fs::remove_file(&ref_path);
        let _ = std::fs::remove_file(&tgt_path);
        let _ = std::fs::remove_file(format!("{}.jhibd", out_path.display()));
        let _ = std::fs::remove_file(&tsv_path);
        let _ = std::fs::remove_file(&diag_path);
    }

    #[test]
    fn step_posteriors_export_is_strictly_read_only_and_bit_identical() {
        // Verify that enabling `--naohmm-write-step-posteriors` produces bit-identical
        // segments, divergent_segments, bins, and sample_diagnostics across Known,
        // Ambiguous, OutOfPanel, and Missing regions, while exporting valid step posteriors.
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let ref_path = dir.join(format!("janusx_naohmm_sp_ref_{pid}_{unique}.vcf"));
        let tgt_path = dir.join(format!("janusx_naohmm_sp_tgt_{pid}_{unique}.vcf"));
        let out_off = dir.join(format!("janusx_naohmm_sp_off_{pid}_{unique}"));
        let out_on = dir.join(format!("janusx_naohmm_sp_on_{pid}_{unique}"));

        let n_parents = 8usize;
        let n_markers = 320usize;
        let mut ref_vcf = String::from(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
        );
        for p in 0..n_parents {
            ref_vcf.push_str(&format!("\tP{p}"));
        }
        ref_vcf.push('\n');
        let mut tgt_vcf = String::from(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\n",
        );
        for m in 0..n_markers {
            let pos = (m as u64 + 1) * 100_000;
            let mut pa = [0u8; 8];
            for p in 0..n_parents {
                pa[p] = (splitmix_bits(m, p + 31) & 1) as u8;
            }
            // Make P1 == P2 on [80..160) to trigger Ambiguous region.
            if (80..160).contains(&m) {
                pa[2] = pa[1];
            }
            ref_vcf.push_str(&format!("1\t{pos}\tv{m}\tA\tG\t.\tPASS\t.\tGT"));
            for &a in &pa {
                ref_vcf.push_str(&format!("\t{a}|{a}"));
            }
            ref_vcf.push('\n');
            let gt = if m < 80 {
                format!("{}|{}", pa[0], pa[0])
            } else if m < 160 {
                format!("{}|{}", pa[1], pa[1])
            } else if m < 240 {
                let oop = (splitmix_bits(m, 888) & 1) as u8;
                format!("{oop}|{oop}")
            } else {
                ".|.".to_owned()
            };
            tgt_vcf.push_str(&format!("1\t{pos}\tv{m}\tA\tG\t.\tPASS\t.\tGT\t{gt}\n"));
        }
        std::fs::write(&ref_path, ref_vcf).unwrap();
        std::fs::write(&tgt_path, tgt_vcf).unwrap();

        let cfg_off = HaploidIbdConfig {
            target: tgt_path.clone(),
            reference: Some(ref_path.clone()),
            output: out_off.clone(),
            ancestry_model: super::super::types::AncestryModel::Naohmm,
            write_tsv: true,
            naohmm_write_diagnostics: true,
            naohmm_write_step_posteriors: false,
            ..HaploidIbdConfig::default()
        };
        let cfg_on = HaploidIbdConfig {
            output: out_on.clone(),
            naohmm_write_step_posteriors: true,
            ..cfg_off.clone()
        };

        let sum_off = super::super::run_haploid_ibd(cfg_off).unwrap();
        let sum_on = super::super::run_haploid_ibd(cfg_on).unwrap();
        assert!(sum_off.naohmm_step_posteriors_path.is_none());
        let sp_path = sum_on
            .naohmm_step_posteriors_path
            .expect("step_posteriors_path present");
        assert!(sp_path.ends_with(".naohmm_step_posteriors.tsv.gz"));

        // Verify bit-identical TSV segments and diagnostics between off and on.
        let read_gz = |p: &str| {
            let f = std::fs::File::open(p).unwrap();
            let mut dec = flate2::read::GzDecoder::new(f);
            let mut s = String::new();
            std::io::Read::read_to_string(&mut dec, &mut s).unwrap();
            s
        };
        assert_eq!(
            read_gz(sum_off.tsv_path.as_deref().unwrap()),
            read_gz(sum_on.tsv_path.as_deref().unwrap()),
            "segments TSV must be bit-identical when step posteriors export is toggled"
        );
        assert_eq!(
            std::fs::read_to_string(sum_off.naohmm_diagnostics_path.as_deref().unwrap()).unwrap(),
            std::fs::read_to_string(sum_on.naohmm_diagnostics_path.as_deref().unwrap()).unwrap(),
            "diagnostics TSV must be bit-identical when step posteriors export is toggled"
        );
        assert_eq!(sum_off.segments_written, sum_on.segments_written);
        assert_eq!(sum_off.sparse_bins_written, sum_on.sparse_bins_written);
        assert_eq!(sum_off.sparse_nnz, sum_on.sparse_nnz);

        // Validate exported step posterior rows.
        let sp_text = read_gz(&sp_path);
        let mut n_known = 0usize;
        let mut n_amb = 0usize;
        let mut n_oop = 0usize;
        let mut n_miss = 0usize;
        for line in sp_text.lines().skip(1) {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 13, "expected 13 columns, got {cols:?}");
            let n_obs: u32 = cols[7].parse().unwrap();
            let raw_state = cols[8];
            let map_p: f64 = cols[10].parse().unwrap();
            let sec_p: f64 = cols[11].parse().unwrap();
            let p_u: f64 = cols[12].parse().unwrap();
            if n_obs == 0 {
                assert_eq!(raw_state, "MISSING");
                n_miss += 1;
            } else {
                assert!(
                    map_p + p_u <= 1.0005 && map_p >= sec_p - 1e-5,
                    "invalid posteriors: map={map_p} sec={sec_p} p_u={p_u}"
                );
                match raw_state {
                    "KNOWN" => {
                        assert!(p_u < 0.5);
                        n_known += 1;
                    }
                    "AMBIGUOUS" => {
                        assert!(p_u < 0.5);
                        n_amb += 1;
                    }
                    "OUT_OF_PANEL" => {
                        assert!(p_u >= 0.5);
                        n_oop += 1;
                    }
                    other => panic!("unexpected raw_state: {other}"),
                }
            }
        }
        assert!(n_known > 0 && n_amb > 0 && n_oop > 0 && n_miss > 0);

        for p in [
            ref_path.to_string_lossy().into_owned(),
            tgt_path.to_string_lossy().into_owned(),
            sum_off.output_path,
            sum_on.output_path,
            sum_off.tsv_path.unwrap(),
            sum_on.tsv_path.unwrap(),
            sum_off.naohmm_diagnostics_path.unwrap(),
            sum_on.naohmm_diagnostics_path.unwrap(),
            sp_path,
        ] {
            let _ = std::fs::remove_file(p);
        }
    }
}
