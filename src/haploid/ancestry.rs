//! Multi-parent ancestry / mosaic painting (Mode 2: with `--ref`) using
//! whole-chromosome PBWT candidate narrowing + genetic-step Viterbi decoding,
//! plus Union-of-Breakpoints sparse ancestry dosage matrix for `src/hgwas`.

use super::naohmm::{compute_window_loro_divergence, log_mean_exp, log_sum_exp2};
use super::oop::OopScope;
use super::pbwt::scan_chromosome_seeds_cancellable;
use super::phasing::SampleHaplotypeLayout;
use super::types::{
    AncestrySegment, BitHaplotypeMatrix, DivergentSegment, GeneticMap, HaploidIbdConfig,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// Exact population-level union-of-breakpoints sparse ancestry dosage matrix
/// for one chromosome, stored in bin-major (CSC-like) layout so `src/hgwas`
/// can scan genetic bins in O(1) seek without materializing a dense 10M-SNP matrix.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChromosomeAncestryBinsSparse {
    pub chrom_idx: u16,
    pub n_target_samples: usize,
    pub n_parents: usize,
    pub bin_starts_bp: Vec<u64>,
    pub bin_ends_bp: Vec<u64>,
    pub bin_starts_cm: Vec<f32>,
    pub bin_ends_cm: Vec<f32>,
    /// Length `n_bins + 1`: entries for bin `b` lie in `bin_ptr[b]..bin_ptr[b + 1]`.
    pub bin_ptr: Vec<u64>,
    /// Target sample index for each nonzero `(bin, sample, parent)` entry.
    pub sample_idx: Vec<u32>,
    /// Reference parent sample index for each nonzero entry.
    pub parent_idx: Vec<u32>,
    /// Parent dosage in `{0.5, 1.0}` (1.0 for inbred/DH or homozygous diploid ancestry).
    pub dosage: Vec<f32>,
    /// Per-`(bin, sample)` posterior mass on the `Unknown` (out-of-panel) state,
    /// bin-major `[b * n_target_samples + s]`. Empty on legacy `JHIBD01..04` or
    /// discrete-segment archives without soft mass accounting.
    #[serde(default)]
    pub unknown_mass: Vec<f32>,
    /// Per-`(bin, sample)` founder mass dropped by soft-dosage pruning (`< 0.01`
    /// or pre-prune `< 1e-4`), bin-major `[b * n_target_samples + s]`.
    #[serde(default)]
    pub pruned_mass: Vec<f32>,
    /// Per-`(bin, sample)` masked / no-data mass (`1.0` when all haplotypes are
    /// masked/all-missing, `0.5` when one diploid haplotype is masked),
    /// bin-major `[b * n_target_samples + s]`.
    #[serde(default)]
    pub missing_mass: Vec<f32>,
}

impl ChromosomeAncestryBinsSparse {
    /// Returns true when per-`(bin, sample)` mass-conservation arrays are populated.
    pub fn has_mass_conservation(&self) -> bool {
        let expected = self.bin_starts_bp.len() * self.n_target_samples;
        expected > 0
            && self.unknown_mass.len() == expected
            && self.pruned_mass.len() == expected
            && self.missing_mass.len() == expected
    }

    /// Verify that for every exported `(bin, sample)` pair:
    /// `kept_founder_mass + pruned_mass + unknown_mass + missing_mass == 1.0`
    /// within `tol`, returning the maximum absolute deviation.
    pub fn verify_mass_conservation(&self, tol: f32) -> Result<f32, String> {
        let n_bins = self.bin_starts_bp.len();
        let n_samples = self.n_target_samples;
        if n_bins == 0 || n_samples == 0 {
            return Ok(0.0);
        }
        if !self.has_mass_conservation() {
            return Err("mass conservation arrays are not populated".to_owned());
        }
        let mut kept = vec![0.0_f32; n_samples];
        let mut max_err = 0.0_f32;
        for b in 0..n_bins {
            kept.fill(0.0);
            let lo = self.bin_ptr[b] as usize;
            let hi = self.bin_ptr[b + 1] as usize;
            for idx in lo..hi {
                let s = self.sample_idx[idx] as usize;
                if s >= n_samples {
                    return Err(format!("sample_idx {s} >= n_target_samples {n_samples}"));
                }
                let d = self.dosage[idx];
                if !d.is_finite() {
                    return Err(format!(
                        "non-finite dosage at chrom={} bin={b} sample={s}: {d}",
                        self.chrom_idx
                    ));
                }
                kept[s] += d;
            }
            let base = b * n_samples;
            for s in 0..n_samples {
                let pruned = self.pruned_mass[base + s];
                let unknown = self.unknown_mass[base + s];
                let missing = self.missing_mass[base + s];
                if !pruned.is_finite() || !unknown.is_finite() || !missing.is_finite() {
                    return Err(format!(
                        "non-finite mass at chrom={} bin={b} sample={s}: pruned={pruned}, unknown={unknown}, missing={missing}",
                        self.chrom_idx
                    ));
                }
                let total = kept[s] + pruned + unknown + missing;
                let err = (total - 1.0).abs();
                if !total.is_finite() || !(err <= tol) {
                    return Err(format!(
                        "mass conservation violated at chrom={} bin={b} sample={s}: kept={:.6} + pruned={:.6} + unknown={:.6} + missing={:.6} = {:.6} (err={:.6} > tol={:.6})",
                        self.chrom_idx,
                        kept[s],
                        pruned,
                        unknown,
                        missing,
                        total,
                        err,
                        tol
                    ));
                }
                if err > max_err {
                    max_err = err;
                }
            }
        }
        Ok(max_err)
    }
}

/// Paint multi-parent ancestry mosaic segments for all target haplotypes on one
/// chromosome against a reference parent panel.
///
/// `joint_matrix` lays out reference haplotypes in columns `0..ref_layout.total_haps`
/// and target haplotypes in columns `ref_layout.total_haps..joint_matrix.n_haps`.
#[inline]
fn is_cancelled(cancelled: Option<&AtomicBool>) -> bool {
    cancelled
        .map(|flag| flag.load(Ordering::Relaxed))
        .unwrap_or(false)
}

/// In-place 64x64 bit-matrix transpose (Hacker's Delight Fig. 7-2).
/// Converts 64 marker-major 64-haplotype words into 64 haplotype-major 64-marker words.
#[inline]
fn transpose_64x64(a: &mut [u64; 64]) {
    let mut m: u64 = 0x0000_0000_FFFF_FFFF;
    let mut j: usize = 32;
    while j != 0 {
        let mut k = 0usize;
        while k < 64 {
            for i in 0..j {
                let x = a[k + i];
                let y = a[k + i + j];
                let t = ((x >> j) ^ y) & m;
                a[k + i + j] = y ^ t;
                a[k + i] = x ^ (t << j);
            }
            k += j << 1;
        }
        j >>= 1;
        m ^= m << j;
    }
}

/// Haplotype-major 64-bit packed view of `BitHaplotypeMatrix` for O(M / 64)
/// hardware-POPCNT mismatch counting with sequential L1 cache access.
pub(crate) struct HaplotypeMajorBits {
    pub(crate) words_per_hap: usize,
    pub(crate) allele_words: Vec<u64>,
    pub(crate) missing_words: Vec<u64>,
}

impl HaplotypeMajorBits {
    pub(crate) fn from_matrix(
        matrix: &BitHaplotypeMatrix,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Self, String> {
        let n_haps = matrix.n_haps;
        let n_markers = matrix.n_markers;
        let words_per_hap = n_markers.div_ceil(64);
        let stride = matrix.words_per_marker;
        let mut allele_words = vec![0u64; n_haps * words_per_hap];
        let mut missing_words = vec![0u64; n_haps * words_per_hap];

        if n_haps == 0 || n_markers == 0 || stride == 0 {
            return Ok(Self {
                words_per_hap,
                allele_words,
                missing_words,
            });
        }

        let group_words = 64 * words_per_hap;
        allele_words
            .par_chunks_mut(group_words)
            .zip(missing_words.par_chunks_mut(group_words))
            .enumerate()
            .try_for_each(|(hap_word_idx, (out_a, out_m))| -> Result<(), String> {
                let haps_in_group = (n_haps - hap_word_idx * 64).min(64);
                let mut block_a = [0u64; 64];
                let mut block_m = [0u64; 64];
                for w_idx in 0..words_per_hap {
                    if (w_idx & 255) == 0 && is_cancelled(cancelled) {
                        return Err("Interrupted".to_string());
                    }
                    let m_start = w_idx * 64;
                    let m_len = (n_markers - m_start).min(64);
                    for b in 0..m_len {
                        let src = (m_start + b) * stride + hap_word_idx;
                        block_a[b] = matrix.allele_bits[src];
                        block_m[b] = matrix.missing_bits[src];
                    }
                    for b in m_len..64 {
                        block_a[b] = 0;
                        block_m[b] = 0;
                    }
                    transpose_64x64(&mut block_a);
                    transpose_64x64(&mut block_m);
                    for h in 0..haps_in_group {
                        let dst = h * words_per_hap + w_idx;
                        out_a[dst] = block_a[h];
                        out_m[dst] = block_m[h];
                    }
                }
                Ok(())
            })?;

        Ok(Self {
            words_per_hap,
            allele_words,
            missing_words,
        })
    }

    #[inline]
    pub(crate) fn count_mismatches(
        &self,
        hap_a: usize,
        hap_b: usize,
        start_marker: usize,
        end_marker: usize,
    ) -> (u32, u32) {
        if start_marker >= end_marker || self.words_per_hap == 0 {
            return (0, 0);
        }
        let base_a = hap_a * self.words_per_hap;
        let base_b = hap_b * self.words_per_hap;
        let w_start = start_marker >> 6;
        let w_end = (end_marker - 1) >> 6;
        let start_mask = !0u64 << (start_marker & 63);
        let end_rem = end_marker & 63;
        let end_mask = if end_rem == 0 {
            !0u64
        } else {
            (1u64 << end_rem) - 1
        };

        if w_start == w_end {
            let mask = start_mask & end_mask;
            let valid = !(self.missing_words[base_a + w_start]
                | self.missing_words[base_b + w_start])
                & mask;
            let mis = ((self.allele_words[base_a + w_start] ^ self.allele_words[base_b + w_start])
                & valid)
                .count_ones();
            return (valid.count_ones(), mis);
        }

        let all_a = &self.allele_words[base_a..base_a + self.words_per_hap];
        let all_b = &self.allele_words[base_b..base_b + self.words_per_hap];
        let miss_a = &self.missing_words[base_a..base_a + self.words_per_hap];
        let miss_b = &self.missing_words[base_b..base_b + self.words_per_hap];

        let v0 = !(miss_a[w_start] | miss_b[w_start]) & start_mask;
        let mut comp = v0.count_ones();
        let mut mis = ((all_a[w_start] ^ all_b[w_start]) & v0).count_ones();

        for w in (w_start + 1)..w_end {
            let valid = !(miss_a[w] | miss_b[w]);
            comp += valid.count_ones();
            mis += ((all_a[w] ^ all_b[w]) & valid).count_ones();
        }

        let ve = !(miss_a[w_end] | miss_b[w_end]) & end_mask;
        comp += ve.count_ones();
        mis += ((all_a[w_end] ^ all_b[w_end]) & ve).count_ones();
        (comp, mis)
    }

    /// Count exact mismatches and measure their genetic-coordinate dispersion
    /// directly at mismatch marker indices (completely invariant to `ancestry_step_cm`).
    /// Returns `(total_mismatches, mis_clusters, mis_span_cm)`, opening a new cluster
    /// only when consecutive mismatch markers are separated by `>= cluster_gap_cm`.
    #[inline]
    fn mismatch_dispersion(
        &self,
        hap_a: usize,
        hap_b: usize,
        start_marker: usize,
        end_marker: usize,
        cm_positions: &[f64],
        cluster_gap_cm: f64,
    ) -> (u32, u32, f64) {
        if start_marker >= end_marker || self.words_per_hap == 0 {
            return (0, 0, 0.0);
        }
        let base_a = hap_a * self.words_per_hap;
        let base_b = hap_b * self.words_per_hap;
        let w_start = start_marker >> 6;
        let w_end = (end_marker - 1) >> 6;
        let start_mask = !0u64 << (start_marker & 63);
        let end_rem = end_marker & 63;
        let end_mask = if end_rem == 0 {
            !0u64
        } else {
            (1u64 << end_rem) - 1
        };

        let all_a = &self.allele_words[base_a..base_a + self.words_per_hap];
        let all_b = &self.allele_words[base_b..base_b + self.words_per_hap];
        let miss_a = &self.missing_words[base_a..base_a + self.words_per_hap];
        let miss_b = &self.missing_words[base_b..base_b + self.words_per_hap];

        let mut total_mis = 0u32;
        let mut mis_clusters = 0u32;
        let mut first_mis_cm: Option<f64> = None;
        let mut last_mis_cm = 0.0f64;
        let mut scan_word = |w: usize, mask: u64| {
            let valid = !(miss_a[w] | miss_b[w]) & mask;
            let mut mis_bits = (all_a[w] ^ all_b[w]) & valid;
            while mis_bits != 0 {
                let bit = mis_bits.trailing_zeros() as usize;
                mis_bits &= mis_bits - 1;
                let m = (w << 6) + bit;
                let m_cm = cm_positions[m];
                total_mis = total_mis.saturating_add(1);
                if first_mis_cm.is_none() || (m_cm - last_mis_cm) >= cluster_gap_cm {
                    mis_clusters = mis_clusters.saturating_add(1);
                }
                if first_mis_cm.is_none() {
                    first_mis_cm = Some(m_cm);
                }
                last_mis_cm = m_cm;
            }
        };

        if w_start == w_end {
            scan_word(w_start, start_mask & end_mask);
        } else {
            scan_word(w_start, start_mask);
            for w in (w_start + 1)..w_end {
                scan_word(w, !0u64);
            }
            scan_word(w_end, end_mask);
        }
        let mis_span_cm = first_mis_cm
            .map(|lo| (last_mis_cm - lo).max(0.0))
            .unwrap_or(0.0);
        (total_mis, mis_clusters, mis_span_cm)
    }

    #[inline]
    fn is_observed(&self, hap: usize, marker: usize) -> bool {
        let w = marker >> 6;
        ((self.missing_words[hap * self.words_per_hap + w] >> (marker & 63)) & 1) == 0
    }

    /// Collect exact marker indices in `[start_marker, end_marker)` where `hap_a` and
    /// `hap_b` are both observed and carry different alleles.
    fn collect_mismatch_markers(
        &self,
        hap_a: usize,
        hap_b: usize,
        start_marker: usize,
        end_marker: usize,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        if start_marker >= end_marker || self.words_per_hap == 0 {
            return out;
        }
        let base_a = hap_a * self.words_per_hap;
        let base_b = hap_b * self.words_per_hap;
        let w_start = start_marker >> 6;
        let w_end = (end_marker - 1) >> 6;
        let start_mask = !0u64 << (start_marker & 63);
        let end_rem = end_marker & 63;
        let end_mask = if end_rem == 0 {
            !0u64
        } else {
            (1u64 << end_rem) - 1
        };
        let all_a = &self.allele_words[base_a..base_a + self.words_per_hap];
        let all_b = &self.allele_words[base_b..base_b + self.words_per_hap];
        let miss_a = &self.missing_words[base_a..base_a + self.words_per_hap];
        let miss_b = &self.missing_words[base_b..base_b + self.words_per_hap];
        let mut scan_word = |w: usize, mask: u64| {
            let valid = !(miss_a[w] | miss_b[w]) & mask;
            let mut mis_bits = (all_a[w] ^ all_b[w]) & valid;
            while mis_bits != 0 {
                let bit = mis_bits.trailing_zeros() as usize;
                mis_bits &= mis_bits - 1;
                out.push((w << 6) + bit);
            }
        };
        if w_start == w_end {
            scan_word(w_start, start_mask & end_mask);
        } else {
            scan_word(w_start, start_mask);
            for w in (w_start + 1)..w_end {
                scan_word(w, !0u64);
            }
            scan_word(w_end, end_mask);
        }
        out
    }

    /// Find the largest marker index in `[search_start, before_marker)` where `hap_a` and `hap_b` mismatch.
    fn find_nearest_mismatch_left(
        &self,
        hap_a: usize,
        hap_b: usize,
        search_start: usize,
        before_marker: usize,
    ) -> Option<usize> {
        if search_start >= before_marker || self.words_per_hap == 0 {
            return None;
        }
        let base_a = hap_a * self.words_per_hap;
        let base_b = hap_b * self.words_per_hap;
        let w_lo = search_start >> 6;
        let w_hi = (before_marker - 1) >> 6;
        let lo_mask = !0u64 << (search_start & 63);
        let hi_rem = before_marker & 63;
        let hi_mask = if hi_rem == 0 {
            !0u64
        } else {
            (1u64 << hi_rem) - 1
        };
        for w in (w_lo..=w_hi).rev() {
            let mut mask = !0u64;
            if w == w_lo {
                mask &= lo_mask;
            }
            if w == w_hi {
                mask &= hi_mask;
            }
            let valid = !(self.missing_words[base_a + w] | self.missing_words[base_b + w]) & mask;
            let mis_bits = (self.allele_words[base_a + w] ^ self.allele_words[base_b + w]) & valid;
            if mis_bits != 0 {
                let bit = 63 - mis_bits.leading_zeros() as usize;
                return Some((w << 6) + bit);
            }
        }
        None
    }

    /// Find the smallest marker index in `(after_marker, search_end)` where `hap_a` and `hap_b` mismatch.
    fn find_nearest_mismatch_right(
        &self,
        hap_a: usize,
        hap_b: usize,
        after_marker: usize,
        search_end: usize,
    ) -> Option<usize> {
        let start = after_marker + 1;
        if start >= search_end || self.words_per_hap == 0 {
            return None;
        }
        let base_a = hap_a * self.words_per_hap;
        let base_b = hap_b * self.words_per_hap;
        let w_lo = start >> 6;
        let w_hi = (search_end - 1) >> 6;
        let lo_mask = !0u64 << (start & 63);
        let hi_rem = search_end & 63;
        let hi_mask = if hi_rem == 0 {
            !0u64
        } else {
            (1u64 << hi_rem) - 1
        };
        for w in w_lo..=w_hi {
            let mut mask = !0u64;
            if w == w_lo {
                mask &= lo_mask;
            }
            if w == w_hi {
                mask &= hi_mask;
            }
            let valid = !(self.missing_words[base_a + w] | self.missing_words[base_b + w]) & mask;
            let mis_bits = (self.allele_words[base_a + w] ^ self.allele_words[base_b + w]) & valid;
            if mis_bits != 0 {
                let bit = mis_bits.trailing_zeros() as usize;
                return Some((w << 6) + bit);
            }
        }
        None
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn count_mismatches_weighted(
        &self,
        hap_a: usize,
        hap_b: usize,
        start_marker: usize,
        end_marker: usize,
        weights: &RefAlleleWeightPlanes,
        match_reward: f32,
        flat_mismatch_delta: f32,
        freq_mismatch_delta: f32,
        freq_info_shift: f32,
    ) -> (u32, f32, f32, u32, u32, u32) {
        if start_marker >= end_marker || self.words_per_hap == 0 {
            return (0, 0.0, 0.0, 0, 0, 0);
        }
        let base_a = hap_a * self.words_per_hap;
        let base_b = hap_b * self.words_per_hap;
        let w_start = start_marker >> 6;
        let w_end = (end_marker - 1) >> 6;
        let start_mask = !0u64 << (start_marker & 63);
        let end_rem = end_marker & 63;
        let end_mask = if end_rem == 0 {
            !0u64
        } else {
            (1u64 << end_rem) - 1
        };

        let all_a = &self.allele_words[base_a..base_a + self.words_per_hap];
        let all_b = &self.allele_words[base_b..base_b + self.words_per_hap];
        let miss_a = &self.missing_words[base_a..base_a + self.words_per_hap];
        let miss_b = &self.missing_words[base_b..base_b + self.words_per_hap];

        let mut comp_freq = 0u32;
        let mut mis_freq = 0u32;
        let mut comp_flat = 0u32;
        let mut mis_flat = 0u32;
        let mut qsum = 0u64;
        let mut accum_word = |w: usize, mask: u64| {
            let valid = !(miss_a[w] | miss_b[w]) & mask;
            if valid == 0 {
                return;
            }
            let diff = all_a[w] ^ all_b[w];
            let active = weights.freq_active_plane[w];
            let valid_freq = valid & active;
            if valid_freq != 0 {
                comp_freq += valid_freq.count_ones();
                mis_freq += (diff & valid_freq).count_ones();
                let v1 = valid_freq & all_a[w];
                let v0 = valid_freq & !all_a[w];
                for b in 0..6 {
                    let bits = (v0 & weights.w0_planes[b][w]) | (v1 & weights.w1_planes[b][w]);
                    qsum += (bits.count_ones() as u64) << b;
                }
            }
            let valid_flat = valid & !active;
            if valid_flat != 0 {
                comp_flat += valid_flat.count_ones();
                mis_flat += (diff & valid_flat).count_ones();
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
        let comp_total = comp_freq + comp_flat;
        let info_freq = (qsum as f32 * (1.0 / 16.0) + comp_freq as f32 * freq_info_shift).max(0.0);
        let info_flat = comp_flat as f32 * match_reward;
        let info_total = info_freq + info_flat;
        let raw_freq = info_freq - mis_freq as f32 * freq_mismatch_delta;
        let raw_flat = info_flat - mis_flat as f32 * flat_mismatch_delta;
        (
            comp_total,
            info_total,
            raw_freq + raw_flat,
            comp_freq,
            mis_freq,
            mis_flat,
        )
    }
}

const FREQ_MODEL_MIN_REF_HAPS: usize = 6;
const FREQ_ERR_RATE: f64 = 0.0025;

/// 6-bit fixed-point (`1/16` resolution, `[0.0, 3.9375]`) bitplanes of
/// `ln((1 - err) / af(allele))` precomputed from the reference panel so
/// frequency-aware Bayes LLR emissions run at 64 markers per hardware POPCNT.
/// Sites with fewer than `FREQ_MODEL_MIN_REF_HAPS` observed reference
/// haplotypes have their `freq_active_plane` bit cleared and fall back to the
/// exact legacy flat `+0.7 / -4.5` scoring model.
struct RefAlleleWeightPlanes {
    freq_active_plane: Vec<u64>,
    w0_planes: [Vec<u64>; 6],
    w1_planes: [Vec<u64>; 6],
}

impl RefAlleleWeightPlanes {
    fn from_reference_panel(
        matrix: &BitHaplotypeMatrix,
        n_ref_haps: usize,
        err_rate: f64,
    ) -> Option<Self> {
        if n_ref_haps < FREQ_MODEL_MIN_REF_HAPS
            || matrix.n_markers == 0
            || matrix.words_per_marker == 0
        {
            return None;
        }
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

        let per_word: Vec<(u64, [u64; 6], [u64; 6])> = (0..words_per_hap)
            .into_par_iter()
            .map(|w_idx| {
                let m_start = w_idx * 64;
                let m_len = (n_markers - m_start).min(64);
                let mut freq_active = 0u64;
                let mut w0 = [0u64; 6];
                let mut w1 = [0u64; 6];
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
                    if (obs_ref as usize) < FREQ_MODEL_MIN_REF_HAPS {
                        continue;
                    }
                    let bit_mask = 1u64 << bit;
                    freq_active |= bit_mask;
                    let p1 = ((c1 as f64 + 0.5) / (obs_ref as f64 + 1.0)).clamp(0.02, 0.98);
                    let af0 = 1.0 - p1;
                    let af1 = p1;
                    let q0 = ((((1.0 - err_rate) / af0).ln().clamp(0.0, 63.0 / 16.0)) * 16.0)
                        .round() as u32;
                    let q1 = ((((1.0 - err_rate) / af1).ln().clamp(0.0, 63.0 / 16.0)) * 16.0)
                        .round() as u32;
                    for b in 0..6 {
                        if (q0 >> b) & 1 != 0 {
                            w0[b] |= bit_mask;
                        }
                        if (q1 >> b) & 1 != 0 {
                            w1[b] |= bit_mask;
                        }
                    }
                }
                (freq_active, w0, w1)
            })
            .collect();

        let mut freq_active_plane = vec![0u64; words_per_hap];
        let mut w0_planes = std::array::from_fn(|_| vec![0u64; words_per_hap]);
        let mut w1_planes = std::array::from_fn(|_| vec![0u64; words_per_hap]);
        let mut any_freq_active = false;
        for (w_idx, (active, w0, w1)) in per_word.into_iter().enumerate() {
            if active != 0 {
                any_freq_active = true;
            }
            freq_active_plane[w_idx] = active;
            for b in 0..6 {
                w0_planes[b][w_idx] = w0[b];
                w1_planes[b][w_idx] = w1[b];
            }
        }
        if !any_freq_active {
            return None;
        }
        Some(Self {
            freq_active_plane,
            w0_planes,
            w1_planes,
        })
    }
}

/// One-sided Binomial log-likelihood-ratio deviance `2 * [m*ln(p_hat/p0) + (n-m)*ln((1-p_hat)/(1-p0))]`
/// testing whether observed mismatch rate `m/n` significantly exceeds the baseline error rate `p0`.
#[inline]
fn one_sided_binomial_deviance(m: f64, n: f64, p0: f64) -> f64 {
    if n <= 0.0 || m <= 0.0 {
        return 0.0;
    }
    let p_hat = (m / n).clamp(0.0, 1.0);
    if p_hat <= p0 {
        return 0.0;
    }
    let p0 = p0.clamp(1e-6, 1.0 - 1e-6);
    let term1 = m * (p_hat / p0).ln();
    let term2 = if m < n {
        (n - m) * ((1.0 - p_hat) / (1.0 - p0)).ln()
    } else {
        0.0
    };
    (2.0 * (term1 + term2)).max(0.0)
}

/// Estimate a per-haplotype empirical genotyping/imputation error floor over
/// coarse ~2.0 cM windows (`>= 100` comparable markers) where a single founder
/// clearly dominates the panel (`r_best <= 0.06` and `r_best <= 0.35 * r_med`).
/// Clean chip lines stay at `base_err`; noisy low-coverage imputed WGS lines
/// automatically adapt up to `0.05` so genuine founder blocks are retained
/// without rescuing genuinely out-of-panel haplotypes.
pub(crate) fn estimate_haplotype_adaptive_error_rate(
    hap_major: &HaplotypeMajorBits,
    tgt_col: usize,
    candidates: &[usize],
    step_ranges: &[(usize, usize)],
    cm_positions: &[f64],
    base_err: f64,
) -> f64 {
    const ADAPTIVE_WINDOW_CM: f64 = 2.0;
    const ADAPTIVE_MIN_COMP: u32 = 100;
    const ADAPTIVE_MAX_BEST_RATE: f64 = 0.06;
    const ADAPTIVE_MAX_MED_RATIO: f64 = 0.35;
    const ADAPTIVE_ERR_CAP: f64 = 0.05;

    let k = candidates.len();
    if k < FREQ_MODEL_MIN_REF_HAPS || step_ranges.is_empty() || base_err >= ADAPTIVE_ERR_CAP {
        return base_err;
    }
    let mut total_obs_comp = 0u64;
    let mut qual_windows: Vec<(f64, u32)> = Vec::new();
    let mut rates_buf = Vec::with_capacity(k);

    let mut s_start = 0usize;
    while s_start < step_ranges.len() {
        let m_start = step_ranges[s_start].0;
        let start_cm = cm_positions[m_start];
        let mut s_end = s_start + 1;
        while s_end < step_ranges.len() {
            let m_last = step_ranges[s_end - 1].1 - 1;
            if (cm_positions[m_last] - start_cm) >= ADAPTIVE_WINDOW_CM
                && (step_ranges[s_end - 1].1 - m_start) >= ADAPTIVE_MIN_COMP as usize
            {
                break;
            }
            s_end += 1;
        }
        let m_end = step_ranges[s_end - 1].1;
        rates_buf.clear();
        let mut win_max_comp = 0u32;
        let mut best_rate = f64::INFINITY;
        let mut best_comp = 0u32;
        for &ref_col in candidates {
            let (comp, mis) = hap_major.count_mismatches(tgt_col, ref_col, m_start, m_end);
            if comp > win_max_comp {
                win_max_comp = comp;
            }
            if comp >= ADAPTIVE_MIN_COMP {
                let r = mis as f64 / comp as f64;
                rates_buf.push(r);
                if r < best_rate {
                    best_rate = r;
                    best_comp = comp;
                }
            }
        }
        total_obs_comp = total_obs_comp.saturating_add(win_max_comp as u64);
        if rates_buf.len() >= FREQ_MODEL_MIN_REF_HAPS && best_comp >= ADAPTIVE_MIN_COMP {
            rates_buf.sort_by(|a, b| a.total_cmp(b));
            let med_rate = rates_buf[rates_buf.len() / 2];
            if best_rate <= ADAPTIVE_MAX_BEST_RATE
                && med_rate > 0.0
                && best_rate <= ADAPTIVE_MAX_MED_RATIO * med_rate
            {
                qual_windows.push((best_rate, best_comp));
            }
        }
        s_start = s_end;
    }

    if qual_windows.is_empty() || total_obs_comp == 0 {
        return base_err;
    }
    let qual_comp: u64 = qual_windows.iter().map(|&(_, c)| c as u64).sum();
    if qual_comp * 2 < total_obs_comp {
        return base_err;
    }
    qual_windows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let q25_target = qual_comp / 4;
    let mut acc = 0u64;
    let mut q25_rate = qual_windows[0].0;
    for &(rate, comp) in &qual_windows {
        acc += comp as u64;
        if acc >= q25_target {
            q25_rate = rate;
            break;
        }
    }
    base_err.max(q25_rate.min(ADAPTIVE_ERR_CAP))
}

pub fn paint_chromosome_ancestry(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_idx: u16,
    positions_bp: &[u64],
    cm_positions: &[f64],
    config: &HaploidIbdConfig,
) -> (Vec<AncestrySegment>, ChromosomeAncestryBinsSparse) {
    paint_chromosome_ancestry_cancellable(
        joint_matrix,
        ref_layout,
        target_layout,
        chrom_idx,
        positions_bp,
        cm_positions,
        config,
        None,
    )
    .unwrap_or_default()
}

/// Cancellable variant of `paint_chromosome_ancestry` that checks `cancelled`
/// during PBWT seed scanning, fallback donor scoring, and per-haplotype Viterbi decoding.
#[allow(clippy::too_many_arguments)]
pub fn paint_chromosome_ancestry_cancellable(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_idx: u16,
    positions_bp: &[u64],
    cm_positions: &[f64],
    config: &HaploidIbdConfig,
    cancelled: Option<&AtomicBool>,
) -> Result<(Vec<AncestrySegment>, ChromosomeAncestryBinsSparse), String> {
    let (segments, _divergent, bins) = paint_chromosome_ancestry_with_divergent_cancellable(
        joint_matrix,
        ref_layout,
        target_layout,
        chrom_idx,
        positions_bp,
        cm_positions,
        config,
        cancelled,
    )?;
    Ok((segments, bins))
}

/// Cancellable multi-parent Viterbi ancestry painter that also emits contiguous
/// panel-divergent (`Out-of-panel`) uncalled segments separately from pure
/// missing / zero-marker gaps.
#[allow(clippy::too_many_arguments)]
pub fn paint_chromosome_ancestry_with_divergent_cancellable(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_idx: u16,
    positions_bp: &[u64],
    cm_positions: &[f64],
    config: &HaploidIbdConfig,
    cancelled: Option<&AtomicBool>,
) -> Result<
    (
        Vec<AncestrySegment>,
        Vec<DivergentSegment>,
        ChromosomeAncestryBinsSparse,
    ),
    String,
> {
    paint_chromosome_ancestry_with_divergent_scoped_cancellable(
        joint_matrix,
        ref_layout,
        target_layout,
        chrom_idx,
        positions_bp,
        cm_positions,
        config,
        cancelled,
        None,
    )
}

/// Scoped variant of `paint_chromosome_ancestry_with_divergent_cancellable` used
/// by 2-Pass de novo OOP discovery (`--discover-oop`). When `oop_scope` is `Some`,
/// panel allele frequencies and adaptive error rates stay anchored strictly to
/// known founders (`0..scope.start_sample_idx`), and local OOP tracks emit
/// `f32::NEG_INFINITY` outside their discovered physical active intervals.
#[allow(clippy::too_many_arguments)]
pub fn paint_chromosome_ancestry_with_divergent_scoped_cancellable(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_idx: u16,
    positions_bp: &[u64],
    cm_positions: &[f64],
    config: &HaploidIbdConfig,
    cancelled: Option<&AtomicBool>,
    oop_scope: Option<&OopScope>,
) -> Result<
    (
        Vec<AncestrySegment>,
        Vec<DivergentSegment>,
        ChromosomeAncestryBinsSparse,
    ),
    String,
> {
    paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable(
        joint_matrix,
        ref_layout,
        target_layout,
        chrom_idx,
        positions_bp,
        cm_positions,
        config,
        cancelled,
        oop_scope,
        false,
    )
}

/// Scoped Viterbi ancestry painter with optional exact whole-path Gibbs
/// Forward-Backward marginal posterior dosage emission (`emit_posterior = true`).
///
/// When `emit_posterior` is `true`, hard `AncestrySegment`s and `DivergentSegment`s
/// remain bit-for-bit identical to standard Viterbi / Pass-2 Viterbi-OOP, while the
/// returned `ChromosomeAncestryBinsSparse` carries soft posterior dosages and exact
/// 4-way mass conservation (`kept + pruned + unknown + missing == 1.0`) over the
/// shared `step_ranges` grid for `JHIBD05`.
#[allow(clippy::too_many_arguments)]
pub fn paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_idx: u16,
    positions_bp: &[u64],
    cm_positions: &[f64],
    config: &HaploidIbdConfig,
    cancelled: Option<&AtomicBool>,
    oop_scope: Option<&OopScope>,
    emit_posterior: bool,
) -> Result<
    (
        Vec<AncestrySegment>,
        Vec<DivergentSegment>,
        ChromosomeAncestryBinsSparse,
    ),
    String,
> {
    let b1_di_env = std::env::var("JANUSX_VITERBI_B1_DI_PROTECT").ok();
    let b1_di_protect = parse_b1_di_protect_flag(b1_di_env.as_deref());
    let oop_credit_env = std::env::var("JANUSX_OOP_MISSING_CREDIT_RATIO").ok();
    let oop_min_info_env = std::env::var("JANUSX_OOP_MIN_INFO_RATIO").ok();
    let oop_emit_opts = OopEmitOptions {
        missing_credit_ratio: parse_oop_emit_ratio(
            oop_credit_env.as_deref(),
            DEFAULT_OOP_MISSING_CREDIT_RATIO,
        ),
        min_info_ratio: parse_oop_emit_ratio(oop_min_info_env.as_deref(), 0.0),
    };
    paint_chromosome_ancestry_with_divergent_with_opts_impl(
        joint_matrix,
        ref_layout,
        target_layout,
        chrom_idx,
        positions_bp,
        cm_positions,
        config,
        cancelled,
        b1_di_protect,
        oop_scope,
        oop_emit_opts,
        emit_posterior,
    )
}

const DEFAULT_FOUNDER_MISSING_CREDIT_RATIO: f32 = 0.75;
const DEFAULT_OOP_MISSING_CREDIT_RATIO: f32 = 0.0;

#[derive(Clone, Copy, Debug)]
struct OopEmitOptions {
    /// Missing-information credit ratio applied to *de novo* OOP candidates in Pass-2 DP
    /// (default `0.0`: no missing-info credit for consensus-derived OOP tracks; override via
    /// `JANUSX_OOP_MISSING_CREDIT_RATIO`).
    missing_credit_ratio: f32,
    /// Minimum fraction of `step_max_info` that an OOP candidate must observe on a step
    /// to earn positive match reward (default `0.0`; override via `JANUSX_OOP_MIN_INFO_RATIO`).
    min_info_ratio: f32,
}

impl Default for OopEmitOptions {
    fn default() -> Self {
        Self {
            missing_credit_ratio: DEFAULT_OOP_MISSING_CREDIT_RATIO,
            min_info_ratio: 0.0,
        }
    }
}

#[inline]
fn parse_oop_emit_ratio(val: Option<&str>, default: f32) -> f32 {
    val.map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(default)
}

/// Density-invariant B1 segment protection is enabled by default.
/// Set `JANUSX_VITERBI_B1_DI_PROTECT=0` (or `false`/`off`/`no`) to fall back to
/// legacy raw-count (`seg_mis <= 2`) B1 protection for post-release diff debugging.
#[inline]
fn parse_b1_di_protect_flag(val: Option<&str>) -> bool {
    match val.map(str::trim) {
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no") =>
        {
            false
        }
        _ => true,
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn paint_chromosome_ancestry_with_divergent_impl(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_idx: u16,
    positions_bp: &[u64],
    cm_positions: &[f64],
    config: &HaploidIbdConfig,
    cancelled: Option<&AtomicBool>,
    b1_di_protect: bool,
    oop_scope: Option<&OopScope>,
) -> Result<
    (
        Vec<AncestrySegment>,
        Vec<DivergentSegment>,
        ChromosomeAncestryBinsSparse,
    ),
    String,
> {
    paint_chromosome_ancestry_with_divergent_with_opts_impl(
        joint_matrix,
        ref_layout,
        target_layout,
        chrom_idx,
        positions_bp,
        cm_positions,
        config,
        cancelled,
        b1_di_protect,
        oop_scope,
        OopEmitOptions::default(),
        false,
    )
}

#[inline]
fn logsumexp_f64_slice(vals: &[f64]) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut sum = 0.0_f64;
    for &v in vals {
        if v.is_finite() {
            sum += (v - max_v).exp();
        }
    }
    max_v + sum.ln()
}

#[inline]
fn log_add_exp_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() {
        return b;
    }
    if !b.is_finite() {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// Exact O(T * K) log-domain whole-path Gibbs Forward-Backward over the Viterbi DP
/// scoring model:
///   log P(z_{0:T-1} | x) = sum_t E_t(z_t) - switch_penalty * sum_t I[z_t != z_{t+1}] - log Z
///
/// - `dp_emits` has row-major shape `[n_steps * k]` with exact DP effective emissions `E_t(c)`
///   (`f32::NEG_INFINITY` when a scoped OOP lineage state is inactive at step `t`).
/// - State `k` (`uncalled_state`) is always active with emission `0.0`.
/// - Step 0 uses uniform initialization matching Viterbi DP, and no per-step transition-row
///   renormalization is applied across OOP scope boundaries so whole-path Gibbs weights stay exact.
/// Returns row-major marginal posteriors `gamma` of shape `[n_steps * (k + 1)]`.
fn run_scoped_gibbs_fb(
    dp_emits: &[f32],
    n_steps: usize,
    k: usize,
    switch_penalty: f32,
) -> Vec<f32> {
    if n_steps == 0 || k == 0 {
        return Vec::new();
    }
    let n_states = k + 1;
    let unc = k;
    let sw = (switch_penalty as f64).max(0.0);
    let log_stay_diff = if sw <= 0.0 {
        f64::NEG_INFINITY
    } else {
        (-(-sw).exp_m1()).ln()
    };

    let mut alpha = vec![f64::NEG_INFINITY; n_steps * n_states];
    // Step 0: uniform initialization matching Viterbi DP.
    {
        let mut max_a = 0.0_f64;
        for c in 0..k {
            let e = dp_emits[c] as f64;
            if e.is_finite() {
                alpha[c] = e;
                if e > max_a {
                    max_a = e;
                }
            }
        }
        alpha[unc] = 0.0;
        for a in &mut alpha[0..n_states] {
            if a.is_finite() {
                *a -= max_a;
            }
        }
    }

    // Forward pass.
    for t in 1..n_steps {
        let prev_off = (t - 1) * n_states;
        let cur_off = t * n_states;
        let emit_off = t * k;
        let m_prev = logsumexp_f64_slice(&alpha[prev_off..prev_off + n_states]);
        let sw_term = m_prev - sw;
        let mut max_a = f64::NEG_INFINITY;

        for c in 0..k {
            let e = dp_emits[emit_off + c] as f64;
            if !e.is_finite() {
                alpha[cur_off + c] = f64::NEG_INFINITY;
                continue;
            }
            let prev_c = alpha[prev_off + c];
            let tr = if prev_c.is_finite() {
                log_add_exp_f64(prev_c + log_stay_diff, sw_term)
            } else {
                sw_term
            };
            let v = e + tr;
            alpha[cur_off + c] = v;
            if v > max_a {
                max_a = v;
            }
        }
        let prev_u = alpha[prev_off + unc];
        let v_u = if prev_u.is_finite() {
            log_add_exp_f64(prev_u + log_stay_diff, sw_term)
        } else {
            sw_term
        };
        alpha[cur_off + unc] = v_u;
        if v_u > max_a {
            max_a = v_u;
        }
        if max_a.is_finite() {
            for a in &mut alpha[cur_off..cur_off + n_states] {
                if a.is_finite() {
                    *a -= max_a;
                }
            }
        }
    }

    // Backward pass + exact marginal posteriors.
    let mut gamma = vec![0.0_f32; n_steps * n_states];
    let mut beta = vec![0.0_f64; n_states];
    let mut u_next = vec![f64::NEG_INFINITY; n_states];
    let mut b_new = vec![f64::NEG_INFINITY; n_states];
    let mut log_post = vec![f64::NEG_INFINITY; n_states];

    {
        let last_off = (n_steps - 1) * n_states;
        let lse = logsumexp_f64_slice(&alpha[last_off..last_off + n_states]);
        for s in 0..n_states {
            let lp = alpha[last_off + s];
            gamma[last_off + s] = if lp.is_finite() && lse.is_finite() {
                (lp - lse).exp() as f32
            } else {
                0.0
            };
        }
    }

    for t in (0..n_steps - 1).rev() {
        let next_emit_off = (t + 1) * k;
        for c in 0..k {
            let e = dp_emits[next_emit_off + c] as f64;
            u_next[c] = if e.is_finite() && beta[c].is_finite() {
                e + beta[c]
            } else {
                f64::NEG_INFINITY
            };
        }
        u_next[unc] = beta[unc];

        let b_all = logsumexp_f64_slice(&u_next);
        let sw_term = b_all - sw;
        let mut max_b = f64::NEG_INFINITY;
        for s in 0..n_states {
            let v = if u_next[s].is_finite() {
                log_add_exp_f64(u_next[s] + log_stay_diff, sw_term)
            } else {
                sw_term
            };
            b_new[s] = v;
            if v.is_finite() && v > max_b {
                max_b = v;
            }
        }
        if max_b.is_finite() {
            for s in 0..n_states {
                beta[s] = if b_new[s].is_finite() {
                    b_new[s] - max_b
                } else {
                    f64::NEG_INFINITY
                };
            }
        } else {
            beta.fill(0.0);
        }

        let cur_off = t * n_states;
        for s in 0..n_states {
            let a = alpha[cur_off + s];
            let b = beta[s];
            log_post[s] = if a.is_finite() && b.is_finite() {
                a + b
            } else {
                f64::NEG_INFINITY
            };
        }
        let lse = logsumexp_f64_slice(&log_post);
        for s in 0..n_states {
            let lp = log_post[s];
            gamma[cur_off + s] = if lp.is_finite() && lse.is_finite() {
                (lp - lse).exp() as f32
            } else {
                0.0
            };
        }
    }

    gamma
}

#[allow(clippy::too_many_arguments)]
fn paint_chromosome_ancestry_with_divergent_with_opts_impl(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_idx: u16,
    positions_bp: &[u64],
    cm_positions: &[f64],
    config: &HaploidIbdConfig,
    cancelled: Option<&AtomicBool>,
    b1_di_protect: bool,
    oop_scope: Option<&OopScope>,
    oop_emit_opts: OopEmitOptions,
    emit_posterior: bool,
) -> Result<
    (
        Vec<AncestrySegment>,
        Vec<DivergentSegment>,
        ChromosomeAncestryBinsSparse,
    ),
    String,
> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_string());
    }
    let n_markers = joint_matrix.n_markers;
    let n_ref_haps = ref_layout.total_haps;
    let n_target_haps = target_layout.total_haps;
    if n_markers == 0 || n_ref_haps == 0 || n_target_haps == 0 {
        return Ok((
            Vec::new(),
            Vec::new(),
            ChromosomeAncestryBinsSparse::default(),
        ));
    }

    // Step 1: Partition the chromosome into genetic steps (~0.05 cM) so even
    // 10M-SNP chromosomes decode in ~2,000-4,000 lightweight Viterbi steps.
    // When scoped OOP states are present, split steps at every OOP active-window
    // physical boundary before DP so no genetic step straddles a scope edge.
    let raw_step_ranges =
        build_genetic_step_ranges(cm_positions, positions_bp, config.ancestry_step_cm);
    let (step_ranges, raw_step_spans) = if let Some(scope) = oop_scope {
        let boundaries = scope.all_boundary_bps();
        split_step_ranges_at_bp_boundaries(&raw_step_ranges, positions_bp, &boundaries)
    } else {
        let spans = (0..raw_step_ranges.len()).map(|i| (i, i + 1)).collect();
        (raw_step_ranges.clone(), spans)
    };
    let n_steps = step_ranges.len();

    // Step 2: If reference panel is larger than `ancestry_top_donors`, run a
    // single whole-chromosome PBWT sweep (cross-group target->ref only) to
    // select the top candidate reference haplotypes per target haplotype.
    // When scoped local OOP lineage states are appended onto a compact known
    // founder panel (`n_known_ref_haps <= ancestry_top_donors`), keep all
    // candidates so neither known founders nor local OOP lineages are dropped.
    let n_known_ref_haps_for_cands = oop_scope.map(|s| s.start_hap_col).unwrap_or(n_ref_haps);
    let per_target_candidates: Vec<Vec<usize>> = if n_ref_haps <= config.ancestry_top_donors
        || (oop_scope.is_some() && n_known_ref_haps_for_cands <= config.ancestry_top_donors)
    {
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
                    return Err("Interrupted".to_string());
                }
                let mut ranked: Vec<(usize, u64)> = map.into_iter().collect();
                ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut cands: Vec<usize> = ranked
                    .into_iter()
                    .take(config.ancestry_top_donors)
                    .map(|(h, _)| h)
                    .collect();
                if cands.is_empty() {
                    // Order-independent evidence fallback when PBWT emitted zero seeds
                    // (e.g. short chromosomes/regions below `min_seed_cm` or high divergence):
                    // score all reference haplotypes by actual allele match evidence instead
                    // of taking the first `ancestry_top_donors` by file order.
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

    // Step 3: Parallel step-level Viterbi mosaic decoding per target haplotype.
    // Transpose `joint_matrix` once in parallel into 64-bit haplotype-major words
    // so emission mismatch counts run at 64 markers per hardware POPCNT instruction
    // with sequential L1 cache access.
    let hap_major = HaplotypeMajorBits::from_matrix(joint_matrix, cancelled)?;
    let err_rate = if config.ancestry_error_rate.is_finite()
        && config.ancestry_error_rate > 0.0
        && config.ancestry_error_rate < 0.25
    {
        config.ancestry_error_rate
    } else {
        FREQ_ERR_RATE
    };
    // Anchor panel allele frequencies and adaptive error estimation strictly to
    // known founders (`0..oop_start_sample_idx`) when de novo OOP tracks are
    // appended, falling back to `JANUSX_OOP_START_SAMPLE_IDX` for prototype scripts.
    let oop_start_sample_idx: Option<u32> = oop_scope.map(|s| s.start_sample_idx).or_else(|| {
        std::env::var("JANUSX_OOP_START_SAMPLE_IDX")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
    });
    let freq_ref_haps = if let Some(start_s) = oop_start_sample_idx {
        let n = ref_layout
            .hap_to_sample
            .iter()
            .take_while(|&&(s, _)| s < start_s)
            .count();
        if n > 0 {
            n
        } else {
            n_ref_haps
        }
    } else {
        n_ref_haps
    };
    let ref_weights =
        RefAlleleWeightPlanes::from_reference_panel(joint_matrix, freq_ref_haps, err_rate);
    // Log-likelihood ratio scores relative to `Uncalled` background:
    //   - For multi-parent panels (`n_ref_haps >= 6`), use empirical reference allele
    //     frequencies `af(t)` with `err = ancestry_error_rate` (default `0.0025`):
    //     `match = ln((1 - err) / af(t))`, `mismatch = match - ln((1 - err) / err)`.
    //     This suppresses false-positive IBS on common alleles for out-of-panel
    //     founders while preserving full rare-allele signal.
    //   - For tiny synthetic panels (`n_ref_haps < 6`), fall back to uniform `p = 0.5`
    //     (`match = +0.7`, `mismatch = -4.5`).
    let mismatch_penalty: f32 = 4.5;
    let match_reward: f32 = 0.7;
    let flat_mismatch_delta: f32 = match_reward + mismatch_penalty;
    let default_freq_mismatch_delta: f32 = ((1.0 - FREQ_ERR_RATE) / FREQ_ERR_RATE).ln() as f32;
    let freq_mismatch_delta: f32 = ((1.0 - err_rate) / err_rate).ln() as f32;
    let switch_penalty = config.ancestry_switch_penalty.max(0.5);
    let step_eff_markers_cap = config.ancestry_step_max_markers as f32;

    let trace_tsv_path = std::env::var_os("JANUSX_VITERBI_TRACE_TSV").filter(|v| !v.is_empty());
    let trace_enabled = trace_tsv_path.is_some();

    struct HapViterbiOut {
        segs: Vec<AncestrySegment>,
        divs: Vec<DivergentSegment>,
        trace_rows: Vec<String>,
        target_sample: u32,
        soft_entries: Vec<(u32, u32, u32, f32)>,
        step_unknown: Vec<f32>,
        step_pre_pruned: Vec<f32>,
        step_missing: Vec<f32>,
    }

    let per_hap_results: Result<Vec<HapViterbiOut>, String> = (0..n_target_haps)
        .into_par_iter()
        .map(|tgt_local_h| {
            if is_cancelled(cancelled) {
                return Err("Interrupted".to_string());
            }
            let tgt_col = n_ref_haps + tgt_local_h;
            let (target_sample, target_hap) = target_layout.hap_to_sample[tgt_local_h];
            let hap_weight = if target_layout.is_inbred[target_sample as usize] {
                1.0_f32
            } else {
                0.5_f32
            };
            let candidates = &per_target_candidates[tgt_local_h];
            let k = candidates.len();
            if k == 0 || n_steps == 0 {
                return Ok(HapViterbiOut {
                    segs: Vec::new(),
                    divs: Vec::new(),
                    trace_rows: Vec::new(),
                    target_sample,
                    soft_entries: Vec::new(),
                    step_unknown: if emit_posterior {
                        vec![0.0; n_steps]
                    } else {
                        Vec::new()
                    },
                    step_pre_pruned: if emit_posterior {
                        vec![0.0; n_steps]
                    } else {
                        Vec::new()
                    },
                    step_missing: if emit_posterior {
                        vec![hap_weight; n_steps]
                    } else {
                        Vec::new()
                    },
                });
            }

            // Standard (k + 1)-state Viterbi DP with neutral missing-data emission:
            //   - states `0..k`: candidate reference haplotypes; a step with zero
            //     comparable markers emits neutral `0.0` so scattered missing calls
            //     carry the hidden state forward instead of killing it or granting
            //     free zero-penalty switches.
            //   - state `k`: explicit `Uncalled` background state with emission `0.0`.
            // Every state transition between distinct states pays `switch_penalty`.
            let uncalled_state = k;
            let n_states = k + 1;
            let mut prev_dp = vec![f32::NEG_INFINITY; n_states];
            let mut curr_dp = vec![f32::NEG_INFINITY; n_states];
            // Use u32 backpointers so large `--ancestry-top-donors` (e.g. >= 65536)
            // never wrap `uncalled_state` to 0.
            let mut backptr = vec![uncalled_state as u32; n_steps * n_states];
            let mut step_scores = vec![0.0f32; n_steps * k];
            let mut step_infos = vec![0.0f32; n_steps * k];
            let mut step_comparable = vec![0u32; n_steps * k];
            let mut step_max_comps = vec![0u32; n_steps];
            let mut step_max_infos = vec![0.0f32; n_steps];
            let mut cand_total_comp = vec![0u64; k];
            let known_cands_buf: Vec<usize>;
            let adaptive_cands: &[usize] = if let Some(start_s) = oop_start_sample_idx {
                known_cands_buf = candidates
                    .iter()
                    .copied()
                    .filter(|&ref_col| ref_layout.hap_to_sample[ref_col].0 < start_s)
                    .collect();
                if known_cands_buf.is_empty() {
                    candidates
                } else {
                    &known_cands_buf
                }
            } else {
                candidates
            };
            let hap_err_rate = if ref_weights.is_some() {
                estimate_haplotype_adaptive_error_rate(
                    &hap_major,
                    tgt_col,
                    adaptive_cands,
                    &raw_step_ranges,
                    cm_positions,
                    err_rate,
                )
            } else {
                err_rate
            };
            let hap_freq_mismatch_delta: f32 = if (hap_err_rate - err_rate).abs() < 1e-12 {
                freq_mismatch_delta
            } else {
                ((1.0 - hap_err_rate) / hap_err_rate).ln() as f32
            };
            let hap_freq_info_shift: f32 = if (hap_err_rate - err_rate).abs() < 1e-12 {
                0.0
            } else {
                ((1.0 - hap_err_rate).ln() - (1.0 - err_rate).ln()) as f32
            };
            let oop_state_for_cand: Vec<Option<usize>> = if let Some(scope) = oop_scope {
                candidates
                    .iter()
                    .map(|&ref_col| scope.oop_state_for_col(ref_col))
                    .collect()
            } else if let Some(start_s) = oop_start_sample_idx {
                candidates
                    .iter()
                    .map(|&ref_col| {
                        let sample_idx = ref_layout.hap_to_sample[ref_col].0;
                        if sample_idx >= start_s {
                            Some((sample_idx - start_s) as usize)
                        } else {
                            None
                        }
                    })
                    .collect()
            } else {
                vec![None; k]
            };
            let cand_active_at_step = |c_idx: usize, s_idx: usize| -> bool {
                if let (Some(scope), Some(state_idx)) = (oop_scope, oop_state_for_cand[c_idx]) {
                    let (ms, me) = step_ranges[s_idx];
                    scope.is_step_active(state_idx, positions_bp[ms], positions_bp[me - 1])
                } else {
                    true
                }
            };
            let oop_interval_key_at_step = |c_idx: usize, s_idx: usize| -> Option<(usize, usize)> {
                let state_idx = oop_state_for_cand[c_idx]?;
                if let Some(scope) = oop_scope {
                    let (ms, me) = step_ranges[s_idx];
                    scope
                        .active_interval_index(state_idx, positions_bp[ms], positions_bp[me - 1])
                        .map(|iv_idx| (state_idx, iv_idx))
                } else {
                    Some((state_idx, 0))
                }
            };
            let mut observed_steps = 0usize;
            let mut scaled_steps = 0usize;

            // Precompute per-step raw LLR emissions (`step_scores`), match-information
            // potentials (`step_infos`), and comparable counts (`step_comparable`).
            // Anchor `step_max_comp` / `step_max_info` to known founders (falling back
            // to all candidates only when no known founder is observed in the step)
            // and apply `step_eff_markers_cap` per unsplit raw genetic step so
            // splitting steps at OOP boundaries never perturbs known-founder weights.
            for (step_idx, &(m_start, m_end)) in step_ranges.iter().enumerate() {
                if (step_idx & 255) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_string());
                }
                let row_off = step_idx * k;
                let mut known_max_comp = 0u32;
                let mut known_max_info = 0.0f32;
                let mut all_max_comp = 0u32;
                let mut all_max_info = 0.0f32;
                for (c_idx, &ref_col) in candidates.iter().enumerate() {
                    let (comp, info_sum, raw_score, ..) = if let Some(ref weights) = ref_weights {
                        hap_major.count_mismatches_weighted(
                            tgt_col,
                            ref_col,
                            m_start,
                            m_end,
                            weights,
                            match_reward,
                            flat_mismatch_delta,
                            hap_freq_mismatch_delta,
                            hap_freq_info_shift,
                        )
                    } else {
                        let (c, m) = hap_major.count_mismatches(tgt_col, ref_col, m_start, m_end);
                        let info = c as f32 * match_reward;
                        (c, info, info - m as f32 * flat_mismatch_delta, 0, 0, m)
                    };
                    step_comparable[row_off + c_idx] = comp;
                    step_infos[row_off + c_idx] = info_sum;
                    step_scores[row_off + c_idx] = raw_score;
                    cand_total_comp[c_idx] = cand_total_comp[c_idx].saturating_add(comp as u64);
                    if comp > all_max_comp {
                        all_max_comp = comp;
                    }
                    if info_sum > all_max_info {
                        all_max_info = info_sum;
                    }
                    if oop_state_for_cand[c_idx].is_none() {
                        if comp > known_max_comp {
                            known_max_comp = comp;
                        }
                        if info_sum > known_max_info {
                            known_max_info = info_sum;
                        }
                    }
                }
                if known_max_comp > 0 {
                    step_max_comps[step_idx] = known_max_comp;
                    step_max_infos[step_idx] = known_max_info;
                } else {
                    step_max_comps[step_idx] = all_max_comp;
                    step_max_infos[step_idx] = all_max_info;
                }
            }
            for (raw_idx, &(sub_start, sub_end)) in raw_step_spans.iter().enumerate() {
                let mut raw_max_comp = 0u32;
                for s_idx in sub_start..sub_end {
                    raw_max_comp = raw_max_comp.saturating_add(step_max_comps[s_idx]);
                }
                if raw_max_comp > 0 {
                    observed_steps += 1;
                }
                // Preserve Pass-1's exact `step_eff_markers_cap` on unsplit steps and
                // normal (< 4 Mb) split steps, while allowing multi-Mb low-recombination
                // plateaus split by OOP boundaries to scale gently with physical span
                // (`4 Mb` per `step_eff_markers_cap`, capped at `sub_end - sub_start`)
                // so real OOP tracts inside giant pericentromeric plateaus are not starved
                // below `switch_penalty`.
                let raw_cap = if sub_end.saturating_sub(sub_start) > 1 {
                    let (raw_m_start, raw_m_end) = raw_step_ranges[raw_idx];
                    let raw_span_bp = if raw_m_end > raw_m_start {
                        positions_bp[raw_m_end - 1].saturating_sub(positions_bp[raw_m_start])
                    } else {
                        0
                    };
                    let mult = (raw_span_bp as f32 / 4_000_000.0)
                        .clamp(1.0, (sub_end - sub_start) as f32);
                    step_eff_markers_cap * mult
                } else {
                    step_eff_markers_cap
                };
                if raw_cap > 0.0 && (raw_max_comp as f32) > raw_cap {
                    scaled_steps += 1;
                    let step_scale = raw_cap / raw_max_comp as f32;
                    for s_idx in sub_start..sub_end {
                        let row_off = s_idx * k;
                        step_max_infos[s_idx] *= step_scale;
                        for score in &mut step_scores[row_off..row_off + k] {
                            *score *= step_scale;
                        }
                        for info in &mut step_infos[row_off..row_off + k] {
                            *info *= step_scale;
                        }
                    }
                }
            }

            // Local step-level missingness compensation for Viterbi DP only:
            // Scales by `FOUNDER_MISSING_CREDIT_RATIO` (< 1.0) times the step's
            // frequency-weighted missing information `max_info - cand_info`, so
            // missingness NEVER beats a local match, low-information major-allele
            // sites receive proportionally tiny credit, and founders missing
            // elsewhere get ZERO bonus where locally observed.
            // All-missing founders (`cand_total_comp[c] == 0`) always emit `0.0`.
            const FOUNDER_MISSING_CREDIT_RATIO: f32 = DEFAULT_FOUNDER_MISSING_CREDIT_RATIO;
            let mut dp_emits: Vec<f32> = if emit_posterior {
                vec![f32::NEG_INFINITY; n_steps * k]
            } else {
                Vec::new()
            };

            for step_idx in 0..n_steps {
                if (step_idx & 255) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_string());
                }
                let row_off = step_idx * k;
                let bp_off = step_idx * n_states;
                let step_max_comp = step_max_comps[step_idx];
                let step_max_info = step_max_infos[step_idx];
                let dp_emit_for = |c_idx: usize| -> f32 {
                    if !cand_active_at_step(c_idx, step_idx) {
                        return f32::NEG_INFINITY;
                    }
                    let raw = step_scores[row_off + c_idx];
                    if step_max_comp == 0 || cand_total_comp[c_idx] == 0 {
                        return raw;
                    }
                    let is_oop = oop_state_for_cand[c_idx].is_some();
                    if is_oop {
                        if step_comparable[row_off + c_idx] == 0 {
                            return 0.0;
                        }
                        if oop_emit_opts.min_info_ratio > 0.0
                            && step_max_info > 0.0
                            && step_infos[row_off + c_idx]
                                < oop_emit_opts.min_info_ratio * step_max_info
                        {
                            // Withhold positive match reward when an OOP consensus covers
                            // less than `min_info_ratio` of step information, while keeping
                            // any observed mismatch penalty intact.
                            return raw.min(0.0);
                        }
                    }
                    let missing_info = (step_max_info - step_infos[row_off + c_idx]).max(0.0);
                    let credit_ratio = if is_oop {
                        oop_emit_opts.missing_credit_ratio
                    } else {
                        FOUNDER_MISSING_CREDIT_RATIO
                    };
                    if missing_info == 0.0 || credit_ratio == 0.0 {
                        raw
                    } else {
                        raw + credit_ratio * missing_info
                    }
                };

                if step_idx == 0 {
                    for c_idx in 0..k {
                        let emit = dp_emit_for(c_idx);
                        if emit_posterior {
                            dp_emits[row_off + c_idx] = emit;
                        }
                        curr_dp[c_idx] = emit;
                        backptr[bp_off + c_idx] = c_idx as u32;
                    }
                    curr_dp[uncalled_state] = 0.0;
                    backptr[bp_off + uncalled_state] = uncalled_state as u32;
                } else {
                    let mut best_prev_val = prev_dp[uncalled_state];
                    let mut best_prev_idx = uncalled_state;
                    for c_prev in 0..k {
                        let val = prev_dp[c_prev];
                        if val > best_prev_val {
                            best_prev_val = val;
                            best_prev_idx = c_prev;
                        }
                    }
                    let switch_val = best_prev_val - switch_penalty;
                    for s_idx in 0..n_states {
                        let emit = if s_idx < k {
                            let e = dp_emit_for(s_idx);
                            if emit_posterior {
                                dp_emits[row_off + s_idx] = e;
                            }
                            e
                        } else {
                            0.0
                        };
                        let stay = prev_dp[s_idx];
                        if stay >= switch_val {
                            curr_dp[s_idx] = stay + emit;
                            backptr[bp_off + s_idx] = s_idx as u32;
                        } else {
                            curr_dp[s_idx] = switch_val + emit;
                            backptr[bp_off + s_idx] = best_prev_idx as u32;
                        }
                    }
                }
                std::mem::swap(&mut prev_dp, &mut curr_dp);
            }

            // Backtrack optimal path across `0..=k` (ties prefer `uncalled_state`).
            let mut best_end_idx = uncalled_state;
            let mut best_end_val = prev_dp[uncalled_state];
            for c_idx in 0..k {
                let val = prev_dp[c_idx];
                if val > best_end_val {
                    best_end_val = val;
                    best_end_idx = c_idx;
                }
            }
            let mut path = vec![uncalled_state; n_steps];
            let mut cur_idx = best_end_idx;
            for step_idx in (0..n_steps).rev() {
                path[step_idx] = cur_idx;
                cur_idx = backptr[step_idx * n_states + cur_idx] as usize;
            }

            // Output-layer missing-gap resolution (keeps DP neutral 0.0 emission
            // and uniform switch_penalty intact while distinguishing target
            // missingness from chosen-parent missingness):
            //   - Resolve each zero-comparable run via a sub-interval worklist:
            //     when a qualified alternative parent (`alt_comp >= 4 && alt_score > 0`)
            //     wins a sub-interval, assign it only to its observable steps and
            //     re-queue every remaining contiguous zero-comparable sub-run so
            //     multiple sequential parents inside one gap (e.g. P1 then P2)
            //     are each recovered and adjacent long all-missing runs become
            //     Uncalled.
            //   - When no qualified alternative exists, bridge short target-missing
            //     gaps and short same-parent-flanked isolated founder-missing gaps,
            //     while masking long unobservable gaps (>= 10 markers AND >= 0.5 cM)
            //     to Uncalled.
            const LONG_MISSING_GAP_MIN_MARKERS: usize = 10;
            const LONG_MISSING_GAP_MIN_CM: f64 = 0.5;
            const ALT_EVIDENCE_MIN_MARKERS: u32 = 4;
            let mut called_path: Vec<Option<usize>> = (0..n_steps)
                .map(|step_idx| {
                    let st = path[step_idx];
                    if st < k {
                        Some(st)
                    } else {
                        None
                    }
                })
                .collect();
            // Opt-in layer-by-layer first-rejection-reason trace (zero overhead when disabled).
            // 0=called_dp, 1=called_gap_alt, 2=rej_dp_missing_0m, 3=rej_dp_uncalled_obs,
            // 4=rej_long_missing_gap, 5=rej_low_evidence_floor,
            // 6=rej_b1_mosaic, 7=rej_b3_excess_mis, 8=rej_b2_bridge.
            let mut step_reason: Vec<u8> = if trace_enabled {
                (0..n_steps)
                    .map(|s| {
                        if called_path[s].is_some() {
                            0u8
                        } else if step_max_comps[s] == 0 {
                            2u8
                        } else {
                            3u8
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut worklist: Vec<(usize, usize, usize)> = Vec::new();
            let mut gap_step = 0usize;
            while gap_step < n_steps {
                let Some(st) = called_path[gap_step] else {
                    gap_step += 1;
                    continue;
                };
                if step_comparable[gap_step * k + st] > 0 {
                    gap_step += 1;
                    continue;
                }
                let gap_oop_key = oop_interval_key_at_step(st, gap_step);
                let mut gap_end = gap_step + 1;
                while gap_end < n_steps
                    && called_path[gap_end] == Some(st)
                    && step_comparable[gap_end * k + st] == 0
                    && oop_interval_key_at_step(st, gap_end) == gap_oop_key
                {
                    gap_end += 1;
                }
                worklist.push((gap_step, gap_end, st));
                while let Some((sub_start, sub_end, cur_st)) = worklist.pop() {
                    if sub_start >= sub_end {
                        continue;
                    }
                    let m_lo = step_ranges[sub_start].0;
                    let m_hi = step_ranges[sub_end - 1].1;
                    let gap_markers = m_hi.saturating_sub(m_lo);
                    let gap_cm = if m_hi > m_lo {
                        (cm_positions[m_hi - 1] - cm_positions[m_lo]).max(0.0)
                    } else {
                        0.0
                    };
                    let is_long_gap = gap_markers >= LONG_MISSING_GAP_MIN_MARKERS
                        && gap_cm >= LONG_MISSING_GAP_MIN_CM;

                    // Filter qualified alternatives (`alt_comp >= ALT_EVIDENCE_MIN_MARKERS && alt_score > 0`)
                    // using raw comparable marker counts and raw scores so gap reassignment
                    // and boundary edges uniformly enforce the raw marker floor.
                    let mut best_qual_idx: Option<usize> = None;
                    let mut best_qual_score = f64::NEG_INFINITY;
                    let mut best_qual_comp: u32 = 0;
                    for ci in 0..k {
                        if ci == cur_st {
                            continue;
                        }
                        let mut alt_comp = 0u32;
                        let mut alt_score = 0.0f64;
                        for s_idx in sub_start..sub_end {
                            if !cand_active_at_step(ci, s_idx) {
                                continue;
                            }
                            let off = s_idx * k + ci;
                            let comp = step_comparable[off];
                            if comp > 0 {
                                alt_comp = alt_comp.saturating_add(comp);
                                alt_score += step_scores[off] as f64;
                            }
                        }
                        if alt_comp >= ALT_EVIDENCE_MIN_MARKERS
                            && alt_score > 0.0
                            && (alt_score > best_qual_score
                                || (alt_score == best_qual_score && alt_comp > best_qual_comp))
                        {
                            best_qual_score = alt_score;
                            best_qual_comp = alt_comp;
                            best_qual_idx = Some(ci);
                        }
                    }

                    if let Some(alt_ci) = best_qual_idx {
                        for s_idx in sub_start..sub_end {
                            let off = s_idx * k + alt_ci;
                            if cand_active_at_step(alt_ci, s_idx)
                                && step_comparable[off] > 0
                                && step_scores[off] >= 0.0
                            {
                                called_path[s_idx] = Some(alt_ci);
                                if trace_enabled {
                                    step_reason[s_idx] = 1;
                                }
                            }
                        }
                        let mut rem_step = sub_start;
                        while rem_step < sub_end {
                            let off = rem_step * k + alt_ci;
                            if cand_active_at_step(alt_ci, rem_step)
                                && step_comparable[off] > 0
                                && step_scores[off] >= 0.0
                            {
                                rem_step += 1;
                                continue;
                            }
                            let mut rem_end = rem_step + 1;
                            while rem_end < sub_end {
                                let roff = rem_end * k + alt_ci;
                                if cand_active_at_step(alt_ci, rem_end)
                                    && step_comparable[roff] > 0
                                    && step_scores[roff] >= 0.0
                                {
                                    break;
                                }
                                rem_end += 1;
                            }
                            // If another candidate has qualified positive evidence across this
                            // non-supporting (missing or mismatched) sub-run of `alt_ci`,
                            // re-queue the sub-run for independent evaluation so local
                            // contradictions are not overwritten by `alt_ci`'s overall score.
                            let mut has_qual_other = false;
                            for other_ci in 0..k {
                                if other_ci == alt_ci || other_ci == cur_st {
                                    continue;
                                }
                                let mut o_comp = 0u32;
                                let mut o_score = 0.0f64;
                                for s_idx in rem_step..rem_end {
                                    if !cand_active_at_step(other_ci, s_idx) {
                                        continue;
                                    }
                                    let o_off = s_idx * k + other_ci;
                                    let c = step_comparable[o_off];
                                    if c > 0 {
                                        o_comp = o_comp.saturating_add(c);
                                        o_score += step_scores[o_off] as f64;
                                    }
                                }
                                if o_comp >= ALT_EVIDENCE_MIN_MARKERS && o_score > 0.0 {
                                    has_qual_other = true;
                                    break;
                                }
                            }
                            if has_qual_other {
                                worklist.push((rem_step, rem_end, alt_ci));
                            } else {
                                for s_idx in rem_step..rem_end {
                                    if cand_active_at_step(alt_ci, s_idx)
                                        && step_comparable[s_idx * k + alt_ci] > 0
                                    {
                                        called_path[s_idx] = Some(alt_ci);
                                        if trace_enabled {
                                            step_reason[s_idx] = 1;
                                        }
                                    }
                                }
                                let mut z_step = rem_step;
                                while z_step < rem_end {
                                    if cand_active_at_step(alt_ci, z_step)
                                        && step_comparable[z_step * k + alt_ci] > 0
                                    {
                                        z_step += 1;
                                        continue;
                                    }
                                    let mut z_end = z_step + 1;
                                    while z_end < rem_end
                                        && (!cand_active_at_step(alt_ci, z_end)
                                            || step_comparable[z_end * k + alt_ci] == 0)
                                    {
                                        z_end += 1;
                                    }
                                    let alt_iv_key = if z_step > sub_start {
                                        oop_interval_key_at_step(alt_ci, z_step - 1)
                                    } else {
                                        None
                                    };
                                    let internal_to_alt = z_step > sub_start
                                        && z_end < sub_end
                                        && called_path[z_step - 1] == Some(alt_ci)
                                        && called_path[z_end] == Some(alt_ci)
                                        && oop_interval_key_at_step(alt_ci, z_end) == alt_iv_key
                                        && (z_step..z_end).all(|s_idx| {
                                            cand_active_at_step(alt_ci, s_idx)
                                                && oop_interval_key_at_step(alt_ci, s_idx)
                                                    == alt_iv_key
                                        });
                                    if internal_to_alt {
                                        for s_idx in z_step..z_end {
                                            called_path[s_idx] = Some(alt_ci);
                                            if trace_enabled {
                                                step_reason[s_idx] = 1;
                                            }
                                        }
                                        worklist.push((z_step, z_end, alt_ci));
                                    } else {
                                        worklist.push((z_step, z_end, cur_st));
                                    }
                                    z_step = z_end;
                                }
                            }
                            rem_step = rem_end;
                        }
                    } else if is_long_gap {
                        for s_idx in sub_start..sub_end {
                            called_path[s_idx] = None;
                            if trace_enabled {
                                step_reason[s_idx] = 4;
                            }
                        }
                    } else if oop_state_for_cand[cur_st].is_some() {
                        for s_idx in sub_start..sub_end {
                            if !cand_active_at_step(cur_st, s_idx) {
                                called_path[s_idx] = None;
                                if trace_enabled {
                                    step_reason[s_idx] = 4;
                                }
                            }
                        }
                    }
                }
                gap_step = gap_end;
            }

            // Enforce the raw comparable marker floor (`ALT_EVIDENCE_MIN_MARKERS = 4`)
            // on any DP-emitted segment that relied on missingness compensation
            // (`run_comp < run_max_comp`): a candidate with < 4 raw comparable markers
            // across a run cannot insert a spurious island solely by accumulating
            // `FOUNDER_MISSING_CREDIT` over a local target error burst.
            loop {
                let mut changed = false;
                let mut run_start = 0usize;
                while run_start < n_steps {
                    let Some(c_idx) = called_path[run_start] else {
                        run_start += 1;
                        continue;
                    };
                    let (parent_sample, parent_hap) = ref_layout.hap_to_sample[candidates[c_idx]];
                    let cur_oop_key = oop_interval_key_at_step(c_idx, run_start);
                    let mut run_end = run_start + 1;
                    while run_end < n_steps {
                        let Some(next_c) = called_path[run_end] else {
                            break;
                        };
                        let (np, nh) = ref_layout.hap_to_sample[candidates[next_c]];
                        if np != parent_sample
                            || nh != parent_hap
                            || oop_interval_key_at_step(next_c, run_end) != cur_oop_key
                        {
                            break;
                        }
                        run_end += 1;
                    }
                    let mut run_comp: u32 = 0;
                    let mut run_max_comp: u32 = 0;
                    let mut run_info = 0.0f64;
                    let mut run_max_info = 0.0f64;
                    let mut run_raw_score = 0.0f64;
                    for s_idx in run_start..run_end {
                        let chosen = called_path[s_idx].unwrap_or(c_idx);
                        let off = s_idx * k + chosen;
                        run_comp = run_comp.saturating_add(step_comparable[off]);
                        run_max_comp = run_max_comp.saturating_add(step_max_comps[s_idx]);
                        run_info += step_infos[off] as f64;
                        run_max_info += step_max_infos[s_idx] as f64;
                        run_raw_score += step_scores[off] as f64;
                    }
                    if run_comp < ALT_EVIDENCE_MIN_MARKERS
                        && (run_comp < run_max_comp || run_info + 1e-4 < run_max_info)
                    {
                        let left_c = if run_start > 0 {
                            called_path[run_start - 1]
                        } else {
                            None
                        };
                        let right_c = if run_end < n_steps {
                            called_path[run_end]
                        } else {
                            None
                        };
                        let raw_for_cand = |cand: usize| -> f64 {
                            let mut sum = 0.0f64;
                            for s_idx in run_start..run_end {
                                sum += step_scores[s_idx * k + cand] as f64;
                            }
                            sum
                        };
                        let sw = switch_penalty as f64;
                        let (flank, stands_without_credit) = match (left_c, right_c) {
                            (Some(lc), Some(rc))
                                if ref_layout.hap_to_sample[candidates[lc]]
                                    == ref_layout.hap_to_sample[candidates[rc]]
                                    && oop_interval_key_at_step(lc, run_start - 1)
                                        == oop_interval_key_at_step(rc, run_end)
                                    && (run_start..run_end).all(|s_idx| {
                                        cand_active_at_step(lc, s_idx)
                                            && oop_interval_key_at_step(lc, s_idx)
                                                == oop_interval_key_at_step(lc, run_start - 1)
                                    }) =>
                            {
                                let flank_raw = raw_for_cand(lc);
                                let uncalled_val = -2.0 * sw;
                                let best_alt = flank_raw.max(uncalled_val);
                                let fallback = if uncalled_val > flank_raw {
                                    None
                                } else {
                                    Some(lc)
                                };
                                (
                                    fallback,
                                    run_raw_score > 0.0 && (run_raw_score - 2.0 * sw) > best_alt,
                                )
                            }
                            (Some(lc), Some(rc)) => {
                                let best_nb_raw = raw_for_cand(lc).max(raw_for_cand(rc));
                                (
                                    None,
                                    run_raw_score > 0.0 && (run_raw_score - sw) > best_nb_raw,
                                )
                            }
                            (Some(nb), None) | (None, Some(nb)) => {
                                let nb_raw = raw_for_cand(nb);
                                (None, run_raw_score > 0.0 && (run_raw_score - sw) > nb_raw)
                            }
                            (None, None) => (None, run_raw_score > 0.0),
                        };
                        if !stands_without_credit {
                            for s_idx in run_start..run_end {
                                called_path[s_idx] = flank;
                                if trace_enabled && flank.is_none() {
                                    step_reason[s_idx] = 5;
                                }
                            }
                            changed = true;
                        }
                    }
                    run_start = run_end;
                }
                if !changed {
                    break;
                }
            }

            // Collapse consecutive CALLED steps with the same `(parent_sample, parent_hap)`
            // track into proto-segments so intra-parent haplotype switches split cleanly,
            // then apply out-of-panel mosaic/excess-mismatch rejection and sample-calibrated
            // IBD-fit confidence for multi-parent frequency-model panels.
            struct ProtoSeg {
                start_step: usize,
                end_step: usize,
                c_idx: usize,
                ref_col: usize,
                parent_sample: u32,
                parent_hap: u8,
                seg_comp: u32,
                seg_info: f64,
                seg_mis: u32,
                mis_clusters: u32,
                mis_span_cm: f64,
                start_cm: f64,
                end_cm: f64,
                len_cm: f64,
                best_seg_score: f64,
                second_best_score: f64,
                raw_conf: f64,
                ambiguous: u16,
                div_uncalled_left: bool,
                div_uncalled_right: bool,
                interior_mosaic_ibs: bool,
                rejected: bool,
                reject_reason: u8,
            }

            let mut proto_segs: Vec<ProtoSeg> = Vec::new();
            let mut seg_start_step = 0usize;
            while seg_start_step < n_steps {
                let Some(c_idx) = called_path[seg_start_step] else {
                    seg_start_step += 1;
                    continue;
                };
                let ref_col = candidates[c_idx];
                let (parent_sample, parent_hap) = ref_layout.hap_to_sample[ref_col];
                let seg_oop_key = oop_interval_key_at_step(c_idx, seg_start_step);
                let mut seg_end_step = seg_start_step + 1;
                while seg_end_step < n_steps {
                    let Some(next_c_idx) = called_path[seg_end_step] else {
                        break;
                    };
                    let next_ref = candidates[next_c_idx];
                    let (next_parent, next_parent_hap) = ref_layout.hap_to_sample[next_ref];
                    if next_parent != parent_sample
                        || next_parent_hap != parent_hap
                        || oop_interval_key_at_step(next_c_idx, seg_end_step) != seg_oop_key
                    {
                        break;
                    }
                    seg_end_step += 1;
                }

                let mut seg_comparable: u32 = 0;
                let mut seg_info = 0.0f64;
                let mut cand_totals = vec![0.0f64; k];
                let mut cand_comp = vec![0u32; k];
                for s_idx in seg_start_step..seg_end_step {
                    let chosen = called_path[s_idx].unwrap_or(c_idx);
                    let row_off = s_idx * k;
                    seg_comparable =
                        seg_comparable.saturating_add(step_comparable[row_off + chosen]);
                    seg_info += step_infos[row_off + chosen] as f64;
                    for ci in 0..k {
                        if !cand_active_at_step(ci, s_idx) {
                            continue;
                        }
                        cand_totals[ci] += step_scores[row_off + ci] as f64;
                        cand_comp[ci] = cand_comp[ci].saturating_add(step_comparable[row_off + ci]);
                    }
                }
                if seg_comparable == 0 {
                    seg_start_step = seg_end_step;
                    continue;
                }

                let best_seg_score = cand_totals[c_idx];
                let mut second_best_score = f64::NEG_INFINITY;
                let mut ambiguous = 0u16;
                let mut exp_sum = 0.0f64;
                for ci in 0..k {
                    if cand_comp[ci] == 0 {
                        continue;
                    }
                    let score = cand_totals[ci];
                    if ci != c_idx && score > second_best_score {
                        second_best_score = score;
                    }
                    if (best_seg_score - score) <= 0.5 {
                        ambiguous = ambiguous.saturating_add(1);
                    }
                    let delta = (score - best_seg_score).max(-40.0);
                    exp_sum += delta.exp();
                }
                // Include the `Uncalled` background hypothesis (score = 0.0) in the
                // posterior denominator so poorly-fitting out-of-panel segments with low
                // or negative raw LLR cannot report inflated `confidence = 1.0`.
                let uncalled_delta = (0.0 - best_seg_score).clamp(-40.0, 40.0);
                exp_sum += uncalled_delta.exp();
                let raw_conf = if exp_sum > 0.0 {
                    (1.0 / exp_sum).clamp(0.0, 1.0)
                } else {
                    1.0
                };

                let m_start = step_ranges[seg_start_step].0;
                let m_end = step_ranges[seg_end_step - 1].1;
                let (seg_mis, mis_clusters, mis_span_cm) = hap_major.mismatch_dispersion(
                    tgt_col,
                    ref_col,
                    m_start,
                    m_end,
                    cm_positions,
                    0.5,
                );
                let start_cm = cm_positions[m_start];
                let end_cm = cm_positions[m_end - 1];
                let len_cm = (end_cm - start_cm).max(0.0);

                proto_segs.push(ProtoSeg {
                    start_step: seg_start_step,
                    end_step: seg_end_step,
                    c_idx,
                    ref_col,
                    parent_sample,
                    parent_hap,
                    seg_comp: seg_comparable,
                    seg_info,
                    seg_mis,
                    mis_clusters,
                    mis_span_cm,
                    start_cm,
                    end_cm,
                    len_cm,
                    best_seg_score,
                    second_best_score,
                    raw_conf,
                    ambiguous: ambiguous.max(1),
                    div_uncalled_left: false,
                    div_uncalled_right: false,
                    interior_mosaic_ibs: false,
                    rejected: false,
                    reject_reason: 0,
                });
                seg_start_step = seg_end_step;
            }

            // Out-of-panel mosaic/excess-mismatch rejection & sample-baseline confidence
            // ranking adjustment (active only when the multi-parent frequency model is active).
            let mut baseline_err = hap_err_rate.clamp(0.003, 0.05);
            let ld_capped_deviance = |mis: u32, comp: u32, span_cm: f64, p0: f64| -> f64 {
                let n_eff_cap = (span_cm.max(0.5) * 20.0).max(60.0);
                let (m_eff, n_eff) = if (comp as f64) > n_eff_cap {
                    let scale = n_eff_cap / comp as f64;
                    (mis as f64 * scale, n_eff_cap)
                } else {
                    (mis as f64, comp as f64)
                };
                one_sided_binomial_deviance(m_eff, n_eff, p0)
            };
            if ref_weights.is_some() && !proto_segs.is_empty() {
                // Mark which proto-segments border a *divergence* Uncalled gap (where the
                // target had observed markers yet no panel founder beat Uncalled).
                for i in 0..proto_segs.len() {
                    let left_gap_start = if i == 0 {
                        0
                    } else {
                        proto_segs[i - 1].end_step
                    };
                    let left_gap_end = proto_segs[i].start_step;
                    if left_gap_start < left_gap_end {
                        proto_segs[i].div_uncalled_left =
                            (left_gap_start..left_gap_end).any(|s| step_max_comps[s] > 0);
                    }
                    let right_gap_start = proto_segs[i].end_step;
                    let right_gap_end = if i + 1 < proto_segs.len() {
                        proto_segs[i + 1].start_step
                    } else {
                        n_steps
                    };
                    if right_gap_start < right_gap_end {
                        proto_segs[i].div_uncalled_right =
                            (right_gap_start..right_gap_end).any(|s| step_max_comps[s] > 0);
                    }
                }

                const MOSAIC_SEG_MAX_CM: f64 = 6.0;
                const MOSAIC_GAP_MAX_CM: f64 = 6.0;

                // Estimate this target haplotype's own clean baseline mismatch rate from
                // the lower quartile (25th percentile, marker-weighted) of substantial
                // segments (`seg_comp >= 50`), floored by `hap_err_rate`. Uniformly noisy
                // samples automatically get a higher `baseline_err` so they are not
                // falsely rejected.
                let mut substantial: Vec<(f64, u32)> = proto_segs
                    .iter()
                    .filter(|s| s.seg_comp >= 50 && oop_state_for_cand[s.c_idx].is_none())
                    .map(|s| (s.seg_mis as f64 / s.seg_comp as f64, s.seg_comp))
                    .collect();
                if substantial.is_empty() {
                    substantial = proto_segs
                        .iter()
                        .filter(|s| s.seg_comp >= 50)
                        .map(|s| (s.seg_mis as f64 / s.seg_comp as f64, s.seg_comp))
                        .collect();
                }
                if !substantial.is_empty() {
                    substantial.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let total_sub_comp: u64 = substantial.iter().map(|&(_, c)| c as u64).sum();
                    let q25_target = total_sub_comp / 4;
                    let mut acc = 0u64;
                    let mut q25_rate = substantial[0].0;
                    for &(rate, comp) in &substantial {
                        acc += comp as u64;
                        if acc >= q25_target {
                            q25_rate = rate;
                            break;
                        }
                    }
                    baseline_err = q25_rate.max(hap_err_rate).clamp(0.003, 0.05);
                }

                // Rule B1: Reject contiguous rapid-switching mosaic runs whose full
                // genetic span (including any short embedded divergence Uncalled gaps
                // `<= 6.0 cM`) exhibits anomalously high switch density and excess
                // mismatch over `baseline_err`. Only *internal* short divergence gaps
                // count toward `has_internal_div_uncalled` (never outer gaps outside the
                // run). Every segment inside a run is protected independently when it has
                // `<= 2` mismatches, `raw_conf >= 0.99`, and either uncontested positive
                // evidence over Uncalled (`second_best <= 0 && best >= max(0.5 * sw, 6)`) or
                // a decisive lead over a positive runner-up (`best - second_best >= sw + 1`).
                let sw_f64 = switch_penalty as f64;
                let uncontested_floor = (0.5 * sw_f64).max(6.0);
                let contested_margin = sw_f64 + 1.0;
                let is_strong_single_seg = |seg: &ProtoSeg| -> bool {
                    let margin_over_alt = seg.best_seg_score - seg.second_best_score.max(0.0);
                    seg.seg_mis <= 2
                        && seg.raw_conf >= 0.99
                        && if seg.second_best_score <= 0.0 {
                            seg.best_seg_score >= uncontested_floor
                        } else {
                            margin_over_alt >= contested_margin
                        }
                };
                // Default density-invariant B1 segment protection (opt-out via
                // `JANUSX_VITERBI_B1_DI_PROTECT=0`; leaves Rule B2 untouched).
                let is_b1_protected_seg = |seg: &ProtoSeg| -> bool {
                    if is_strong_single_seg(seg) {
                        return true;
                    }
                    if !b1_di_protect {
                        return false;
                    }
                    let margin_over_alt = seg.best_seg_score - seg.second_best_score.max(0.0);
                    let has_margin = if seg.second_best_score <= 0.0 {
                        seg.best_seg_score >= uncontested_floor
                    } else {
                        margin_over_alt >= contested_margin
                    };
                    if seg.raw_conf < 0.99
                        || !has_margin
                        || seg.seg_comp == 0
                        || seg.seg_info <= 0.0
                    {
                        return false;
                    }
                    let seg_mis_rate = seg.seg_mis as f64 / seg.seg_comp as f64;
                    let seg_ld_dev =
                        ld_capped_deviance(seg.seg_mis, seg.seg_comp, seg.len_cm, baseline_err);
                    let best_over_info = seg.best_seg_score / seg.seg_info;
                    seg_mis_rate <= baseline_err * 1.5
                        && seg_ld_dev <= 1.0
                        && best_over_info >= 0.70
                };
                let mut idx = 0usize;
                while idx < proto_segs.len() {
                    if proto_segs[idx].len_cm > MOSAIC_SEG_MAX_CM {
                        idx += 1;
                        continue;
                    }
                    let mut end = idx + 1;
                    while end < proto_segs.len() && proto_segs[end].len_cm <= MOSAIC_SEG_MAX_CM {
                        let direct_adj = proto_segs[end - 1].end_step == proto_segs[end].start_step;
                        let gap_cm =
                            (proto_segs[end].start_cm - proto_segs[end - 1].end_cm).max(0.0);
                        let short_div_gap =
                            proto_segs[end - 1].div_uncalled_right && gap_cm <= MOSAIC_GAP_MAX_CM;
                        if !direct_adj && !short_div_gap {
                            break;
                        }
                        end += 1;
                    }
                    let run_len = end - idx;
                    if run_len >= 3 {
                        let mut run_comp = 0u32;
                        let mut run_mis = 0u32;
                        let mut run_mis_clusters = 0u32;
                        let mut weak_segs = 0usize;
                        for seg in &proto_segs[idx..end] {
                            run_comp = run_comp.saturating_add(seg.seg_comp);
                            run_mis = run_mis.saturating_add(seg.seg_mis);
                            run_mis_clusters = run_mis_clusters.saturating_add(seg.mis_clusters);
                            if !is_b1_protected_seg(seg) {
                                weak_segs += 1;
                            }
                        }
                        let has_internal_div_uncalled =
                            (idx..end - 1).any(|j| proto_segs[j].div_uncalled_right);
                        let span_cm =
                            (proto_segs[end - 1].end_cm - proto_segs[idx].start_cm).max(0.0);
                        let avg_span_cm = span_cm / run_len as f64;
                        let run_mis_rate = run_mis as f64 / run_comp.max(1) as f64;
                        let density_qualifies = (run_len >= 4
                            && weak_segs >= 3
                            && avg_span_cm < 2.5)
                            || (has_internal_div_uncalled && weak_segs >= 2 && avg_span_cm < 3.0);
                        let run_ld_dev =
                            ld_capped_deviance(run_mis, run_comp, span_cm, baseline_err);
                        if density_qualifies
                            && run_mis >= 3
                            && run_mis_clusters >= 3
                            && run_mis_rate > (baseline_err * 2.0).max(0.006)
                            && run_ld_dev >= 8.0
                        {
                            for seg in &mut proto_segs[idx..end] {
                                if !is_b1_protected_seg(seg) {
                                    seg.rejected = true;
                                    seg.reject_reason = 6;
                                }
                            }
                            for pos in (idx + 1)..(end - 1) {
                                if !proto_segs[pos].rejected
                                    && proto_segs[idx..pos].iter().any(|s| s.rejected)
                                    && proto_segs[pos + 1..end].iter().any(|s| s.rejected)
                                {
                                    proto_segs[pos].interior_mosaic_ibs = true;
                                }
                            }
                        }
                    }
                    idx = end;
                }

                // Rule B3: Reject standalone segments with *genetically dispersed* excess
                // mismatch (`>= 3` marker-coordinate mismatch clusters separated by
                // `>= 0.5 cM`, spanning `>= 1.0 cM` and `>= 35%` of segment genetic length).
                // Fully invariant to `ancestry_step_cm` and preserves contiguous noise blocks,
                // as well as long unambiguous true-founder segments with mild dispersed error
                // (<= 2.5%) and overwhelming net LLR margin over Uncalled and all competitors.
                let long_founder_mis_cap = (hap_err_rate * 2.0).clamp(0.025, 0.08);
                for seg in &mut proto_segs {
                    if seg.rejected || seg.seg_comp < 60 || seg.seg_mis < 5 {
                        continue;
                    }
                    let mis_rate = seg.seg_mis as f64 / seg.seg_comp.max(1) as f64;
                    let margin_over_alt = seg.best_seg_score - seg.second_best_score.max(0.0);
                    let best_over_info = if seg.seg_info > 0.0 {
                        seg.best_seg_score / seg.seg_info
                    } else {
                        0.0
                    };
                    let unambiguous_long_founder = seg.seg_comp >= 200
                        && seg.len_cm >= 10.0
                        && mis_rate <= long_founder_mis_cap
                        && seg.raw_conf >= 0.999
                        && seg.best_seg_score > 0.0
                        && seg.seg_info > 0.0
                        && best_over_info >= 0.45
                        && margin_over_alt >= (4.0 * sw_f64).max(40.0)
                        && margin_over_alt >= 0.50 * seg.best_seg_score;
                    let span_frac = if seg.len_cm > 1e-6 {
                        seg.mis_span_cm / seg.len_cm
                    } else {
                        0.0
                    };
                    let ld_dev =
                        ld_capped_deviance(seg.seg_mis, seg.seg_comp, seg.len_cm, baseline_err);
                    if !unambiguous_long_founder
                        && mis_rate >= (baseline_err * 3.0).max(0.015)
                        && seg.mis_clusters >= 3
                        && seg.mis_span_cm >= 1.0
                        && span_frac >= 0.35
                        && ld_dev >= 16.0
                    {
                        seg.rejected = true;
                        seg.reject_reason = 7;
                    }
                }

                // Rule B2: Single non-cascading pass rejecting short-to-medium stitched
                // bridges bordering *original* DP divergence Uncalled gaps (or directly
                // adjacent B1/B3 rejections — never feeding B2's own rejections forward
                // and never propagating across pure-missing gaps). Protects unambiguous
                // strong single-founder segments on single-sided edges.
                let pre_b2_rejected: Vec<bool> = proto_segs.iter().map(|s| s.rejected).collect();
                for i in 0..proto_segs.len() {
                    if proto_segs[i].rejected {
                        continue;
                    }
                    let left_adj_b13 = i > 0
                        && pre_b2_rejected[i - 1]
                        && proto_segs[i - 1].end_step == proto_segs[i].start_step;
                    let right_adj_b13 = i + 1 < proto_segs.len()
                        && pre_b2_rejected[i + 1]
                        && proto_segs[i].end_step == proto_segs[i + 1].start_step;
                    let left_div = proto_segs[i].div_uncalled_left || left_adj_b13;
                    let right_div = proto_segs[i].div_uncalled_right || right_adj_b13;
                    if !left_div && !right_div {
                        continue;
                    }
                    proto_segs[i].div_uncalled_left = left_div;
                    proto_segs[i].div_uncalled_right = right_div;
                    let seg = &proto_segs[i];
                    if seg.len_cm > 8.0
                        || seg.seg_mis < 2
                        || seg.mis_clusters < 2
                        || is_strong_single_seg(seg)
                    {
                        continue;
                    }
                    let mis_rate = seg.seg_mis as f64 / seg.seg_comp.max(1) as f64;
                    let dev =
                        ld_capped_deviance(seg.seg_mis, seg.seg_comp, seg.len_cm, baseline_err);
                    let sandwiched_reject = left_div
                        && right_div
                        && mis_rate > (baseline_err * 1.5).max(0.006)
                        && dev >= 4.0;
                    let edge_reject = mis_rate > (baseline_err * 2.0).max(0.008) && dev >= 6.0;
                    if sandwiched_reject || edge_reject {
                        proto_segs[i].rejected = true;
                        proto_segs[i].reject_reason = 8;
                    }
                }

                // Clear rejected segments from `called_path` so surviving neighbors stop
                // cleanly at their own last marker rather than bleeding into Uncalled gaps.
                for seg in &proto_segs {
                    if seg.rejected {
                        for s_idx in seg.start_step..seg.end_step {
                            called_path[s_idx] = None;
                            if trace_enabled {
                                step_reason[s_idx] = seg.reject_reason;
                            }
                        }
                    }
                }
            }

            let high_density_scaled =
                observed_steps > 0 && scaled_steps.saturating_mul(4) >= observed_steps;
            let mut splice_trace_rows: Vec<String> = Vec::new();
            let mut out = Vec::with_capacity(proto_segs.len());
            for seg in &proto_segs {
                if seg.rejected {
                    continue;
                }
                // Composite segment confidence / ranking score: combines competitor +
                // Uncalled posterior (`raw_conf`) with an LD-damped excess-mismatch
                // penalty (capped at 10 effective SNPs/cM and weighted by genetically
                // separated mismatch clusters so dense LD bursts do not over-penalize
                // true in-panel segments).
                let confidence = if ref_weights.is_some() {
                    let n_eff_cap = (seg.len_cm.max(0.5) * 10.0).max(20.0);
                    let (m_eff, n_eff) = if (seg.seg_comp as f64) > n_eff_cap {
                        let scale = n_eff_cap / seg.seg_comp as f64;
                        (seg.seg_mis as f64 * scale, n_eff_cap)
                    } else {
                        (seg.seg_mis as f64, seg.seg_comp as f64)
                    };
                    let dev = one_sided_binomial_deviance(m_eff, n_eff, baseline_err);
                    let ibd_fit_factor = if dev <= 0.0 {
                        1.0
                    } else {
                        let spread = (seg.mis_clusters as f64 / 4.0).clamp(0.15, 1.0);
                        let eff_ll_penalty = 0.5 * dev * spread;
                        let prior_log_odds = if seg.div_uncalled_left
                            || seg.div_uncalled_right
                            || seg.len_cm < 3.0
                        {
                            2.0
                        } else {
                            4.5
                        };
                        1.0 / (1.0 + (eff_ll_penalty - prior_log_odds).clamp(-40.0, 40.0).exp())
                    };
                    let structural_discount = if seg.interior_mosaic_ibs {
                        0.75
                    } else if seg.div_uncalled_left && seg.div_uncalled_right && seg.len_cm < 3.0 {
                        0.80
                    } else if (seg.div_uncalled_left || seg.div_uncalled_right) && seg.len_cm < 3.0
                    {
                        0.85
                    } else {
                        1.0
                    };
                    (seg.raw_conf * ibd_fit_factor * structural_discount).clamp(0.0, 1.0) as f32
                } else {
                    seg.raw_conf as f32
                };

                let m_start = step_ranges[seg.start_step].0;
                let m_end = step_ranges[seg.end_step - 1].1;
                // Share the exact recombination boundary with the next segment ONLY
                // when immediately followed by another called segment; otherwise stop
                // at this segment's own last marker so uncalled gaps remain uncalled.
                let followed_by_called =
                    seg.end_step < n_steps && called_path[seg.end_step].is_some();

                // Post-Viterbi marker-level short-introgression refinement: recovers
                // compact 250-500 kb introgressions diluted by 0.05 cM step boundaries or
                // slightly below `2 * switch_penalty` (e.g. 3-4 diagnostic SNPs) inside
                // clean multi-parent background segments, without lowering global
                // `switch_penalty`. Disabled on high-density WGS chromosomes where step
                // scaling was active or on noisy segments/samples.
                let mut splices: Vec<(usize, usize, usize, u32, u8, f32, u16, u32)> = Vec::new();
                if let Some(ref weights) = ref_weights {
                    let seg_mis_rate = seg.seg_mis as f64 / seg.seg_comp.max(1) as f64;
                    if !high_density_scaled
                        && baseline_err <= 0.015
                        && seg.seg_mis >= 3
                        && seg.seg_comp >= 50
                        && seg_mis_rate <= 0.025
                    {
                        const CLUSTER_MAX_GAP_BP: u64 = 400_000;
                        const CLUSTER_MAX_GAP_CM: f64 = 0.6;
                        const CLUSTER_MAX_SPAN_BP: u64 = 750_000;
                        const CLUSTER_MAX_SPAN_CM: f64 = 1.2;
                        let mis_markers = hap_major.collect_mismatch_markers(
                            tgt_col,
                            seg.ref_col,
                            m_start,
                            m_end,
                        );
                        let mut c_start = 0usize;
                        let mut last_splice_end = m_start;
                        while c_start < mis_markers.len() {
                            let mut c_end = c_start + 1;
                            while c_end < mis_markers.len() {
                                let prev_m = mis_markers[c_end - 1];
                                let next_m = mis_markers[c_end];
                                let gap_bp =
                                    positions_bp[next_m].saturating_sub(positions_bp[prev_m]);
                                let gap_cm = (cm_positions[next_m] - cm_positions[prev_m]).max(0.0);
                                if gap_bp <= CLUSTER_MAX_GAP_BP && gap_cm <= CLUSTER_MAX_GAP_CM {
                                    c_end += 1;
                                } else {
                                    break;
                                }
                            }
                            let cluster = &mis_markers[c_start..c_end];
                            if cluster.len() >= 3 {
                                let mut sub_windows: Vec<(usize, usize)> = Vec::with_capacity(3);
                                sub_windows.push((0, cluster.len() - 1));
                                if cluster.len() >= 4 {
                                    sub_windows.push((1, cluster.len() - 1));
                                    sub_windows.push((0, cluster.len() - 2));
                                }
                                for (lo_i, hi_i) in sub_windows {
                                    let m_lo = cluster[lo_i];
                                    let m_hi = cluster[hi_i];
                                    if m_lo < last_splice_end {
                                        continue;
                                    }
                                    let span_bp =
                                        positions_bp[m_hi].saturating_sub(positions_bp[m_lo]);
                                    let span_cm =
                                        (cm_positions[m_hi] - cm_positions[m_lo]).max(0.0);
                                    if span_bp > CLUSTER_MAX_SPAN_BP
                                        || span_cm > CLUSTER_MAX_SPAN_CM
                                    {
                                        continue;
                                    }
                                    let (_, _, bg_raw, ..) = hap_major.count_mismatches_weighted(
                                        tgt_col,
                                        seg.ref_col,
                                        m_lo,
                                        m_hi + 1,
                                        weights,
                                        match_reward,
                                        flat_mismatch_delta,
                                        hap_freq_mismatch_delta,
                                        hap_freq_info_shift,
                                    );
                                    let mut best_alt: Option<(usize, u32, f32)> = None;
                                    let mut zero_mis_parents: Vec<u32> = Vec::new();
                                    for (alt_ci, &alt_ref_col) in candidates.iter().enumerate() {
                                        if alt_ci == seg.c_idx {
                                            continue;
                                        }
                                        if let (Some(scope), Some(st)) =
                                            (oop_scope, oop_state_for_cand[alt_ci])
                                        {
                                            if !scope.is_step_active(
                                                st,
                                                positions_bp[m_lo],
                                                positions_bp[m_hi],
                                            ) {
                                                continue;
                                            }
                                        }
                                        let (alt_comp, alt_mis) = hap_major.count_mismatches(
                                            tgt_col,
                                            alt_ref_col,
                                            m_lo,
                                            m_hi + 1,
                                        );
                                        if alt_mis != 0 || alt_comp == 0 {
                                            continue;
                                        }
                                        let (alt_parent, _) = ref_layout.hap_to_sample[alt_ref_col];
                                        zero_mis_parents.push(alt_parent);
                                        let obs_diag = cluster[lo_i..=hi_i]
                                            .iter()
                                            .filter(|&&dm| hap_major.is_observed(alt_ref_col, dm))
                                            .count()
                                            as u32;
                                        if obs_diag < 3 {
                                            continue;
                                        }
                                        let min_comp = if obs_diag == 3 { 5 } else { 4 };
                                        if alt_comp < min_comp {
                                            continue;
                                        }
                                        let (_, _, alt_raw, ..) = hap_major.count_mismatches_weighted(
                                            tgt_col,
                                            alt_ref_col,
                                            m_lo,
                                            m_hi + 1,
                                            weights,
                                            match_reward,
                                            flat_mismatch_delta,
                                            hap_freq_mismatch_delta,
                                            hap_freq_info_shift,
                                        );
                                        let min_alt_raw =
                                            if obs_diag == 3 { 3.5f32 } else { 3.0f32 };
                                        let min_ll_gain = 16.0f32
                                            * (hap_freq_mismatch_delta
                                                / default_freq_mismatch_delta);
                                        let ll_gain = alt_raw - bg_raw;
                                        if alt_raw >= min_alt_raw && ll_gain >= min_ll_gain {
                                            if best_alt
                                                .map(|(_, bc, br)| {
                                                    alt_raw > br || (alt_raw == br && alt_comp > bc)
                                                })
                                                .unwrap_or(true)
                                            {
                                                best_alt = Some((alt_ci, alt_comp, alt_raw));
                                            }
                                        }
                                    }
                                    let Some((best_ci, _, _)) = best_alt else {
                                        continue;
                                    };
                                    zero_mis_parents.sort_unstable();
                                    zero_mis_parents.dedup();
                                    if zero_mis_parents.len() > 3 {
                                        continue;
                                    }
                                    let alt_ref_col = candidates[best_ci];
                                    let prev_alt_mis = hap_major.find_nearest_mismatch_left(
                                        tgt_col,
                                        alt_ref_col,
                                        last_splice_end,
                                        m_lo,
                                    );
                                    let next_alt_mis = hap_major.find_nearest_mismatch_right(
                                        tgt_col,
                                        alt_ref_col,
                                        m_hi,
                                        m_end,
                                    );
                                    let mut splice_start = prev_alt_mis
                                        .map(|p| {
                                            let bp_l = positions_bp[p];
                                            let bp_r = positions_bp[m_lo];
                                            let mid_bp = bp_l + (bp_r.saturating_sub(bp_l)) / 2;
                                            let lo = p + 1;
                                            lo + positions_bp[lo..=m_lo]
                                                .partition_point(|&bp| bp < mid_bp)
                                        })
                                        .unwrap_or(m_lo)
                                        .max(last_splice_end)
                                        .min(m_lo);
                                    let mut splice_end = next_alt_mis
                                        .map(|n| {
                                            let bp_l = positions_bp[m_hi];
                                            let bp_r = positions_bp[n];
                                            let mid_bp = bp_l + (bp_r.saturating_sub(bp_l)) / 2;
                                            let lo = m_hi + 1;
                                            lo + positions_bp[lo..n]
                                                .partition_point(|&bp| bp <= mid_bp)
                                        })
                                        .unwrap_or(m_hi + 1)
                                        .max(m_hi + 1)
                                        .min(m_end);
                                    if let (Some(scope), Some(st)) =
                                        (oop_scope, oop_state_for_cand[best_ci])
                                    {
                                        if let Some((win_s, win_e)) = scope
                                            .active_interval_containing(
                                                st,
                                                positions_bp[m_lo],
                                                positions_bp[m_hi],
                                            )
                                        {
                                            while splice_start < m_lo
                                                && positions_bp[splice_start] < win_s
                                            {
                                                splice_start += 1;
                                            }
                                            while splice_end > m_hi + 1
                                                && positions_bp[splice_end - 1] > win_e
                                            {
                                                splice_end -= 1;
                                            }
                                        }
                                    }
                                    if splice_start < splice_end {
                                        let (alt_parent, alt_hap) =
                                            ref_layout.hap_to_sample[alt_ref_col];
                                        let (sp_comp, _, sp_best_raw, ..) = hap_major
                                            .count_mismatches_weighted(
                                                tgt_col,
                                                alt_ref_col,
                                                splice_start,
                                                splice_end,
                                                weights,
                                                match_reward,
                                                flat_mismatch_delta,
                                                hap_freq_mismatch_delta,
                                                hap_freq_info_shift,
                                            );
                                        let mut sp_ambig = 0u16;
                                        let mut sp_exp_sum = 0.0f64;
                                        for &cand_ref_col in candidates {
                                            let (cc, _, cs, ..) = hap_major.count_mismatches_weighted(
                                                tgt_col,
                                                cand_ref_col,
                                                splice_start,
                                                splice_end,
                                                weights,
                                                match_reward,
                                                flat_mismatch_delta,
                                                hap_freq_mismatch_delta,
                                                hap_freq_info_shift,
                                            );
                                            if cc == 0 {
                                                continue;
                                            }
                                            if (sp_best_raw as f64 - cs as f64) <= 0.5 {
                                                sp_ambig = sp_ambig.saturating_add(1);
                                            }
                                            sp_exp_sum +=
                                                ((cs as f64 - sp_best_raw as f64).max(-40.0)).exp();
                                        }
                                        sp_exp_sum +=
                                            ((0.0 - sp_best_raw as f64).clamp(-40.0, 40.0)).exp();
                                        let sp_conf = if sp_exp_sum > 0.0 {
                                            (1.0 / sp_exp_sum).clamp(0.0, 1.0) as f32
                                        } else {
                                            1.0
                                        };
                                        splices.push((
                                            splice_start,
                                            splice_end,
                                            best_ci,
                                            alt_parent,
                                            alt_hap,
                                            sp_conf,
                                            sp_ambig.max(1),
                                            sp_comp,
                                        ));
                                        last_splice_end = splice_end;
                                        break;
                                    }
                                }
                            }
                            c_start = c_end;
                        }
                    }
                }

                let clamp_end_for_cand = |c_idx: usize,
                                          start_bp: u64,
                                          last_m_idx: usize,
                                          next_m_idx: usize,
                                          allow_extend: bool|
                 -> (u64, f32) {
                    let last_bp = positions_bp[last_m_idx];
                    let last_cm = cm_positions[last_m_idx] as f32;
                    let max_scope_end = if let (Some(scope), Some(st)) =
                        (oop_scope, oop_state_for_cand[c_idx])
                    {
                        scope
                            .active_interval_containing(st, start_bp, last_bp)
                            .map(|(_, we)| we)
                            .unwrap_or(last_bp)
                    } else {
                        u64::MAX
                    };
                    if allow_extend && next_m_idx < n_markers {
                        let ext_bp = positions_bp[next_m_idx].saturating_sub(1).max(start_bp);
                        if ext_bp <= max_scope_end {
                            (ext_bp, cm_positions[next_m_idx] as f32)
                        } else {
                            (max_scope_end.max(last_bp), last_cm)
                        }
                    } else {
                        (last_bp.min(max_scope_end).max(start_bp), last_cm)
                    }
                };

                if splices.is_empty() {
                    let start_bp = positions_bp[m_start];
                    let start_cm = cm_positions[m_start] as f32;
                    let (end_bp, end_cm) = clamp_end_for_cand(
                        seg.c_idx,
                        start_bp,
                        m_end - 1,
                        m_end,
                        followed_by_called,
                    );
                    out.push(AncestrySegment {
                        target_sample,
                        hap: target_hap,
                        chrom_idx,
                        start_bp,
                        end_bp,
                        start_cm,
                        end_cm,
                        parent_sample: seg.parent_sample,
                        parent_hap: seg.parent_hap,
                        confidence,
                        ambiguous_parents: seg.ambiguous,
                        n_markers: seg.seg_comp,
                    });
                } else {
                    let mut cursor = m_start;
                    for &(sp_start, sp_end, sp_ci, alt_p, alt_h, sp_conf, sp_ambig, sp_comp) in
                        &splices
                    {
                        if cursor < sp_start {
                            let (left_comp, _) =
                                hap_major.count_mismatches(tgt_col, seg.ref_col, cursor, sp_start);
                            if left_comp > 0 {
                                let s_bp = positions_bp[cursor];
                                let (l_e_bp, l_e_cm) = clamp_end_for_cand(
                                    seg.c_idx,
                                    s_bp,
                                    sp_start - 1,
                                    sp_start,
                                    true,
                                );
                                out.push(AncestrySegment {
                                    target_sample,
                                    hap: target_hap,
                                    chrom_idx,
                                    start_bp: s_bp,
                                    end_bp: l_e_bp,
                                    start_cm: cm_positions[cursor] as f32,
                                    end_cm: l_e_cm,
                                    parent_sample: seg.parent_sample,
                                    parent_hap: seg.parent_hap,
                                    confidence,
                                    ambiguous_parents: seg.ambiguous,
                                    n_markers: left_comp,
                                });
                            }
                        }
                        let sp_s_bp = positions_bp[sp_start];
                        let sp_has_right =
                            sp_end < m_end || (followed_by_called && m_end < n_markers);
                        let (sp_e_bp, sp_e_cm) = clamp_end_for_cand(
                            sp_ci,
                            sp_s_bp,
                            sp_end - 1,
                            sp_end,
                            sp_has_right,
                        );
                        out.push(AncestrySegment {
                            target_sample,
                            hap: target_hap,
                            chrom_idx,
                            start_bp: sp_s_bp,
                            end_bp: sp_e_bp,
                            start_cm: cm_positions[sp_start] as f32,
                            end_cm: sp_e_cm,
                            parent_sample: alt_p,
                            parent_hap: alt_h,
                            confidence: sp_conf,
                            ambiguous_parents: sp_ambig,
                            n_markers: sp_comp,
                        });
                        if trace_enabled {
                            splice_trace_rows.push(format!(
                                "{target_sample}\t{target_hap}\t{chrom_idx}\t{sp_s_bp}\t{sp_e_bp}\t{:.5}\t{:.5}\tcalled_short_splice\t0\t{alt_p}\t-2\t{sp_comp}\t{:.6}\t{:.6}\t{}",
                                cm_positions[sp_start],
                                sp_e_cm,
                                baseline_err,
                                hap_err_rate,
                                usize::from(high_density_scaled),
                            ));
                        }
                        cursor = sp_end;
                    }
                    if cursor < m_end {
                        let (right_comp, _) =
                            hap_major.count_mismatches(tgt_col, seg.ref_col, cursor, m_end);
                        if right_comp > 0 {
                            let s_bp = positions_bp[cursor];
                            let (e_bp, e_cm) = clamp_end_for_cand(
                                seg.c_idx,
                                s_bp,
                                m_end - 1,
                                m_end,
                                followed_by_called,
                            );
                            out.push(AncestrySegment {
                                target_sample,
                                hap: target_hap,
                                chrom_idx,
                                start_bp: s_bp,
                                end_bp: e_bp,
                                start_cm: cm_positions[cursor] as f32,
                                end_cm: e_cm,
                                parent_sample: seg.parent_sample,
                                parent_hap: seg.parent_hap,
                                confidence,
                                ambiguous_parents: seg.ambiguous,
                                n_markers: right_comp,
                            });
                        }
                    }
                }
            }
            // Extract contiguous *divergent* (out-of-panel) uncalled intervals where
            // observed genotypes exist (`step_max_comps[s] > 0`) yet no reference
            // founder was called (either directly in Viterbi DP or after Rule B1/B2/B3
            // rejection). Pure missing gaps (`>= 10` markers AND `>= 0.5 cM`) and
            // `>= 1 Mb` 0-marker physical deserts break divergent tracts so they remain
            // classified as Missing / No-data.
            const DIVERGENT_DESERT_BREAK_BP: u64 = 1_000_000;
            let mut div_out: Vec<DivergentSegment> = Vec::new();
            let mut step_div_exported: Vec<bool> = if trace_enabled || emit_posterior {
                vec![false; n_steps]
            } else {
                Vec::new()
            };
            let mut u_step = 0usize;
            while u_step < n_steps {
                if called_path[u_step].is_some() || step_max_comps[u_step] == 0 {
                    u_step += 1;
                    continue;
                }
                let seg_first_obs = u_step;
                let mut seg_last_obs = u_step;
                let mut seg_obs_markers = step_max_comps[u_step];
                let mut cursor = u_step + 1;
                while cursor < n_steps && called_path[cursor].is_none() {
                    if step_max_comps[cursor] > 0 {
                        let prev_end_bp = positions_bp[step_ranges[seg_last_obs].1 - 1];
                        let next_start_bp = positions_bp[step_ranges[cursor].0];
                        if next_start_bp.saturating_sub(prev_end_bp) >= DIVERGENT_DESERT_BREAK_BP {
                            break;
                        }
                        seg_last_obs = cursor;
                        seg_obs_markers = seg_obs_markers.saturating_add(step_max_comps[cursor]);
                        cursor += 1;
                    } else {
                        let miss_start = cursor;
                        let mut miss_end = cursor + 1;
                        while miss_end < n_steps
                            && called_path[miss_end].is_none()
                            && step_max_comps[miss_end] == 0
                        {
                            miss_end += 1;
                        }
                        let m_lo = step_ranges[miss_start].0;
                        let m_hi = step_ranges[miss_end - 1].1;
                        let miss_markers = m_hi.saturating_sub(m_lo);
                        let miss_cm = if m_hi > m_lo {
                            (cm_positions[m_hi - 1] - cm_positions[m_lo]).max(0.0)
                        } else {
                            0.0
                        };
                        let is_long_miss = miss_markers >= LONG_MISSING_GAP_MIN_MARKERS
                            && miss_cm >= LONG_MISSING_GAP_MIN_CM;
                        if is_long_miss {
                            cursor = miss_end;
                            break;
                        }
                        if miss_end < n_steps && called_path[miss_end].is_none() {
                            let prev_end_bp = positions_bp[step_ranges[seg_last_obs].1 - 1];
                            let next_start_bp = positions_bp[step_ranges[miss_end].0];
                            if next_start_bp.saturating_sub(prev_end_bp)
                                >= DIVERGENT_DESERT_BREAK_BP
                            {
                                cursor = miss_end;
                                break;
                            }
                            cursor = miss_end;
                        } else {
                            cursor = miss_end;
                            break;
                        }
                    }
                }
                if seg_obs_markers >= ALT_EVIDENCE_MIN_MARKERS {
                    let m_start = step_ranges[seg_first_obs].0;
                    let m_end = step_ranges[seg_last_obs].1;
                    if trace_enabled || emit_posterior {
                        for flag in &mut step_div_exported[seg_first_obs..=seg_last_obs] {
                            *flag = true;
                        }
                    }
                    div_out.push(DivergentSegment {
                        target_sample,
                        hap: target_hap,
                        chrom_idx,
                        start_bp: positions_bp[m_start],
                        end_bp: positions_bp[m_end - 1],
                        start_cm: cm_positions[m_start] as f32,
                        end_cm: cm_positions[m_end - 1] as f32,
                        n_markers: seg_obs_markers,
                    });
                }
                u_step = cursor;
            }
            let mut trace_rows: Vec<String> = Vec::new();
            if trace_enabled {
                let reason_name = |code: u8| -> &'static str {
                    match code {
                        0 => "called_dp",
                        1 => "called_gap_alt",
                        2 => "rej_dp_missing_0m",
                        3 => "rej_dp_uncalled_obs",
                        4 => "rej_long_missing_gap",
                        5 => "rej_low_evidence_floor",
                        6 => "rej_b1_mosaic",
                        7 => "rej_b3_excess_mis",
                        8 => "rej_b2_bridge",
                        _ => "unknown",
                    }
                };
                let parent_at = |s: usize| -> i64 {
                    called_path[s]
                        .map(|ci| ref_layout.hap_to_sample[candidates[ci]].0 as i64)
                        .unwrap_or(-1)
                };
                let dp_parent_at = |s: usize| -> i64 {
                    let st = path[s];
                    if st < k {
                        ref_layout.hap_to_sample[candidates[st]].0 as i64
                    } else {
                        -1
                    }
                };
                let mut r_start = 0usize;
                while r_start < n_steps {
                    let r_code = step_reason[r_start];
                    let r_div = step_div_exported[r_start];
                    let r_parent = parent_at(r_start);
                    let r_dp_parent = dp_parent_at(r_start);
                    let mut r_end = r_start + 1;
                    while r_end < n_steps
                        && step_reason[r_end] == r_code
                        && step_div_exported[r_end] == r_div
                        && parent_at(r_end) == r_parent
                        && dp_parent_at(r_end) == r_dp_parent
                    {
                        r_end += 1;
                    }
                    let m_lo = step_ranges[r_start].0;
                    let m_hi = step_ranges[r_end - 1].1;
                    let s_bp = positions_bp[m_lo];
                    let e_bp = if r_parent >= 0 && r_end < n_steps && called_path[r_end].is_some() {
                        positions_bp[step_ranges[r_end].0].saturating_sub(1).max(s_bp)
                    } else {
                        positions_bp[m_hi - 1]
                    };
                    let mut r_comp: u32 = 0;
                    for s_idx in r_start..r_end {
                        if let Some(ci) = called_path[s_idx] {
                            r_comp = r_comp.saturating_add(step_comparable[s_idx * k + ci]);
                        } else {
                            r_comp = r_comp.saturating_add(step_max_comps[s_idx]);
                        }
                    }
                    trace_rows.push(format!(
                        "{target_sample}\t{target_hap}\t{chrom_idx}\t{s_bp}\t{e_bp}\t{:.5}\t{:.5}\t{}\t{}\t{r_parent}\t{r_dp_parent}\t{r_comp}\t{:.6}\t{:.6}\t{}",
                        cm_positions[m_lo],
                        cm_positions[m_hi - 1],
                        reason_name(r_code),
                        usize::from(r_div),
                        baseline_err,
                        hap_err_rate,
                        usize::from(high_density_scaled),
                    ));
                    r_start = r_end;
                }
                trace_rows.extend(splice_trace_rows);
            }
            const SOFT_HAP_PRE_PRUNE: f32 = 1e-4;
            let mut soft_entries: Vec<(u32, u32, u32, f32)> = Vec::new();
            let mut step_unknown: Vec<f32> = Vec::new();
            let mut step_pre_pruned: Vec<f32> = Vec::new();
            let mut step_missing: Vec<f32> = Vec::new();
            if emit_posterior {
                step_unknown.resize(n_steps, 0.0);
                step_pre_pruned.resize(n_steps, 0.0);
                step_missing.resize(n_steps, 0.0);
                if step_max_comps.iter().all(|&c| c == 0) {
                    step_missing.fill(hap_weight);
                } else {
                    let gamma = run_scoped_gibbs_fb(&dp_emits, n_steps, k, switch_penalty);
                    // Classify unflanked chromosome-edge missing runs and long internal
                    // zero-observation gaps (`>= 10 markers && >= 0.5 cM`) as Missing so
                    // missing spans never leak prior mass into founder/OOP dosages.
                    let mut missing_mask = vec![false; n_steps];
                    let mut ms = 0usize;
                    while ms < n_steps {
                        if step_max_comps[ms] > 0 {
                            ms += 1;
                            continue;
                        }
                        let mut me = ms + 1;
                        while me < n_steps && step_max_comps[me] == 0 {
                            me += 1;
                        }
                        let flanked_both = ms > 0 && me < n_steps;
                        let m_lo = step_ranges[ms].0;
                        let m_hi = step_ranges[me - 1].1;
                        let gap_markers = m_hi.saturating_sub(m_lo);
                        let gap_cm = if m_hi > m_lo {
                            (cm_positions[m_hi - 1] - cm_positions[m_lo]).max(0.0)
                        } else {
                            0.0
                        };
                        let is_long_miss = gap_markers >= LONG_MISSING_GAP_MIN_MARKERS
                            && gap_cm >= LONG_MISSING_GAP_MIN_CM;
                        if !flanked_both || is_long_miss {
                            missing_mask[ms..me].fill(true);
                        }
                        ms = me;
                    }
                    for s in 0..n_steps {
                        if called_path[s].is_none()
                            && !step_div_exported[s]
                            && step_max_comps[s] == 0
                        {
                            missing_mask[s] = true;
                        }
                    }

                    soft_entries.reserve(n_steps * 2);
                    for t in 0..n_steps {
                        if missing_mask[t] {
                            step_missing[t] = hap_weight;
                            continue;
                        }
                        if step_div_exported[t] {
                            step_unknown[t] = hap_weight;
                            continue;
                        }
                        let row = &gamma[t * n_states..(t + 1) * n_states];
                        step_unknown[t] = hap_weight * row[uncalled_state];
                        let mut pre_pruned = 0.0_f32;
                        for c in 0..k {
                            let p = row[c];
                            if p >= SOFT_HAP_PRE_PRUNE {
                                let (parent_sample, _) = ref_layout.hap_to_sample[candidates[c]];
                                soft_entries.push((t as u32, target_sample, parent_sample, p * hap_weight));
                            } else if p > 0.0 {
                                pre_pruned += p * hap_weight;
                            }
                        }
                        step_pre_pruned[t] = pre_pruned;
                    }
                }
            }

            Ok(HapViterbiOut {
                segs: out,
                divs: div_out,
                trace_rows,
                target_sample,
                soft_entries,
                step_unknown,
                step_pre_pruned,
                step_missing,
            })
        })
        .collect();
    let mut segments: Vec<AncestrySegment> = Vec::new();
    let mut divergent_segments: Vec<DivergentSegment> = Vec::new();
    let mut all_trace_rows: Vec<String> = Vec::new();
    let n_target_samples = target_layout.n_samples;
    let mut per_step_entries: Vec<Vec<(u32, u32, f32)>> = if emit_posterior {
        vec![Vec::new(); n_steps]
    } else {
        Vec::new()
    };
    let mut step_unknown_all: Vec<f32> = if emit_posterior {
        vec![0.0_f32; n_steps * n_target_samples]
    } else {
        Vec::new()
    };
    let mut step_pruned_all: Vec<f32> = if emit_posterior {
        vec![0.0_f32; n_steps * n_target_samples]
    } else {
        Vec::new()
    };
    let mut step_missing_all: Vec<f32> = if emit_posterior {
        vec![0.0_f32; n_steps * n_target_samples]
    } else {
        Vec::new()
    };
    for h_out in per_hap_results? {
        segments.extend(h_out.segs);
        divergent_segments.extend(h_out.divs);
        if trace_enabled {
            all_trace_rows.extend(h_out.trace_rows);
        }
        if emit_posterior {
            for (t, s, p, d) in h_out.soft_entries {
                per_step_entries[t as usize].push((s, p, d));
            }
            let s_idx = h_out.target_sample as usize;
            for t in 0..n_steps {
                let slot = t * n_target_samples + s_idx;
                step_unknown_all[slot] += h_out.step_unknown[t];
                step_pruned_all[slot] += h_out.step_pre_pruned[t];
                step_missing_all[slot] += h_out.step_missing[t];
            }
        }
    }
    if let Some(path) = trace_tsv_path {
        write_trace_tsv_atomic(
            &path,
            "target_sample_idx\thap\tchrom_idx\tstart_bp\tend_bp\tstart_cm\tend_cm\treason\tdiv_exported\tparent_sample_idx\tdp_parent_idx\tn_comp\tbaseline_err\thap_err_rate\thigh_density_scaled",
            &all_trace_rows,
        )?;
    }
    // Release the transposed haplotype-major bitplane before allocating sparse bins.
    drop(hap_major);

    if is_cancelled(cancelled) {
        return Err("Interrupted".to_string());
    }

    // Step 4: Either assemble exact 4-way mass-conserving soft-posterior JHIBD05 bins
    // over the shared `step_ranges` grid (`emit_posterior = true`), or build the legacy
    // Union-of-Breakpoints hard-segment sparse matrix (`emit_posterior = false`).
    let sparse_bins = if emit_posterior {
        const SOFT_DOSAGE_MIN_PROB: f32 = 0.01;
        let coalesced: Vec<(Vec<(u32, u32, f32)>, Vec<f32>)> = per_step_entries
            .into_par_iter()
            .map(|mut entries| {
                let mut extra_pruned = vec![0.0_f32; n_target_samples];
                if entries.is_empty() {
                    return (Vec::new(), extra_pruned);
                }
                entries.sort_unstable_by_key(|&(s, p, _)| (s, p));
                let mut merged: Vec<(u32, u32, f32)> = Vec::with_capacity(entries.len());
                let mut cur_s = entries[0].0;
                let mut cur_p = entries[0].1;
                let mut cur_d = entries[0].2;
                for &(s, p, d) in &entries[1..] {
                    if s == cur_s && p == cur_p {
                        cur_d += d;
                    } else {
                        if cur_d >= SOFT_DOSAGE_MIN_PROB {
                            merged.push((cur_s, cur_p, cur_d));
                        } else {
                            extra_pruned[cur_s as usize] += cur_d;
                        }
                        cur_s = s;
                        cur_p = p;
                        cur_d = d;
                    }
                }
                if cur_d >= SOFT_DOSAGE_MIN_PROB {
                    merged.push((cur_s, cur_p, cur_d));
                } else {
                    extra_pruned[cur_s as usize] += cur_d;
                }
                (merged, extra_pruned)
            })
            .collect();

        let mut bin_starts_bp = Vec::with_capacity(n_steps);
        let mut bin_ends_bp = Vec::with_capacity(n_steps);
        let mut bin_starts_cm = Vec::with_capacity(n_steps);
        let mut bin_ends_cm = Vec::with_capacity(n_steps);
        let mut bin_ptr = Vec::with_capacity(n_steps + 1);
        let mut sample_idx = Vec::new();
        let mut parent_idx = Vec::new();
        let mut dosage = Vec::new();
        let mut unknown_mass = Vec::with_capacity(n_steps * n_target_samples);
        let mut pruned_mass = Vec::with_capacity(n_steps * n_target_samples);
        let mut missing_mass = Vec::with_capacity(n_steps * n_target_samples);
        bin_ptr.push(0u64);
        for (t, (entries, extra_pruned)) in coalesced.into_iter().enumerate() {
            let (m_start, m_end) = step_ranges[t];
            let s_bp = positions_bp[m_start];
            let last_bp = positions_bp[m_end - 1];
            let full_e_bp = if t + 1 < n_steps {
                positions_bp[step_ranges[t + 1].0]
                    .saturating_sub(1)
                    .max(s_bp)
            } else {
                last_bp
            };
            let s_cm = cm_positions[m_start] as f32;
            let full_e_cm = if t + 1 < n_steps {
                (cm_positions[step_ranges[t + 1].0] as f32).max(s_cm)
            } else {
                (cm_positions[m_end - 1] as f32).max(s_cm)
            };

            // Never extend an active OOP state's soft posterior across its physical
            // scope end into an inter-SNP gap before the next step's first marker.
            // If any OOP lineage active on step `t` ends strictly before `full_e_bp`,
            // split `[s_bp, full_e_bp]` at `min_active_oop_end_bp` and emit the
            // marker-less cross-boundary tail `[cut_e_bp + 1, full_e_bp]` as an
            // explicit zero-dosage `missing_mass = 1.0` gap bin.
            let oop_cut_bp: Option<u64> = oop_scope.and_then(|scope| {
                scope
                    .state_active_bp_ranges
                    .iter()
                    .enumerate()
                    .filter_map(|(st, _)| {
                        scope
                            .active_interval_containing(st, s_bp, last_bp)
                            .map(|(_, we)| we)
                    })
                    .min()
                    .filter(|&we| we < full_e_bp)
            });

            let (e_bp, e_cm) = if let Some(cut_bp) = oop_cut_bp {
                let cut_e_bp = cut_bp.max(last_bp);
                let last_cm = cm_positions[m_end - 1];
                let next_bp = positions_bp[step_ranges[t + 1].0];
                let next_cm = cm_positions[step_ranges[t + 1].0];
                let cut_e_cm = if next_bp > last_bp && cut_e_bp > last_bp {
                    let frac =
                        ((cut_e_bp - last_bp) as f64 / (next_bp - last_bp) as f64).clamp(0.0, 1.0);
                    (last_cm + frac * (next_cm - last_cm)) as f32
                } else {
                    last_cm as f32
                }
                .clamp(s_cm, full_e_cm);
                (cut_e_bp, cut_e_cm)
            } else {
                (full_e_bp, full_e_cm)
            };

            bin_starts_bp.push(s_bp);
            bin_ends_bp.push(e_bp);
            bin_starts_cm.push(s_cm);
            bin_ends_cm.push(e_cm);
            for (s, p, d) in entries {
                sample_idx.push(s);
                parent_idx.push(p);
                dosage.push(d);
            }
            bin_ptr.push(sample_idx.len() as u64);
            let base = t * n_target_samples;
            unknown_mass.extend_from_slice(&step_unknown_all[base..base + n_target_samples]);
            missing_mass.extend_from_slice(&step_missing_all[base..base + n_target_samples]);
            for s in 0..n_target_samples {
                pruned_mass.push(step_pruned_all[base + s] + extra_pruned[s]);
            }

            if e_bp < full_e_bp {
                bin_starts_bp.push(e_bp + 1);
                bin_ends_bp.push(full_e_bp);
                bin_starts_cm.push(e_cm);
                bin_ends_cm.push(full_e_cm);
                bin_ptr.push(sample_idx.len() as u64);
                unknown_mass.extend(std::iter::repeat_n(0.0_f32, n_target_samples));
                pruned_mass.extend(std::iter::repeat_n(0.0_f32, n_target_samples));
                missing_mass.extend(std::iter::repeat_n(1.0_f32, n_target_samples));
            }
        }
        ChromosomeAncestryBinsSparse {
            chrom_idx,
            n_target_samples,
            n_parents: ref_layout.n_samples,
            bin_starts_bp,
            bin_ends_bp,
            bin_starts_cm,
            bin_ends_cm,
            bin_ptr,
            sample_idx,
            parent_idx,
            dosage,
            unknown_mass,
            pruned_mass,
            missing_mass,
        }
    } else {
        build_union_breakpoint_sparse_matrix(
            chrom_idx,
            target_layout,
            ref_layout.n_samples,
            &segments,
        )
    };
    Ok((segments, divergent_segments, sparse_bins))
}

/// Atomically write an opt-in diagnostic trace TSV (temp file + flush + rename),
/// propagating any I/O failure so partial or stale trace files are never silently used.
fn write_trace_tsv_atomic(
    path: &std::ffi::OsStr,
    header: &str,
    rows: &[String],
) -> Result<(), String> {
    use std::io::Write;
    let dest = std::path::Path::new(path);
    let mut tmp_os = path.to_os_string();
    tmp_os.push(format!(".tmp.{}", std::process::id()));
    let tmp_path = std::path::PathBuf::from(tmp_os);
    let write_res = (|| -> std::io::Result<()> {
        let file = std::fs::File::create(&tmp_path)?;
        let mut w = std::io::BufWriter::new(file);
        writeln!(w, "{header}")?;
        for row in rows {
            writeln!(w, "{row}")?;
        }
        w.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Failed to write trace TSV {:?}: {e}", dest));
    }
    std::fs::rename(&tmp_path, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("Failed to publish trace TSV {:?}: {e}", dest)
    })
}

/// Fixed genetic-map grid step for density-invariant Forward-Backward decoding.
#[derive(Clone, Copy, Debug)]
struct CommonGridStep {
    m_start: usize,
    m_end: usize,
    start_bp: u64,
    end_bp: u64,
    /// Fixed genetic-map grid bin edges `bin_id * step` and `(bin_id + 1) * step`.
    grid_start_cm: f64,
    grid_end_cm: f64,
    /// Fixed genetic-map grid center used for density-invariant inter-step
    /// transition distances `d_morgan`.
    grid_mid_cm: f64,
}

/// Partition markers onto a fixed genetic-map grid `min_bin..=max_bin` where
/// `bin_id = floor(cm / step_cm)` using unified half-open physical intervals
/// `[bp_lo, bp_hi_excl)`:
///   - Physical boundaries are derived purely from `GeneticMap::invert_cm_to_bp`
///     (with `bp_lo = 1` for `bin_id == 0` so chromosome-start 0-cM SNPs are always
///     contained, and monotone fallback on observed markers when no `GeneticMap` is
///     provided), ensuring identical grids across 240K and 12M densities.
///   - Genetic bins spanning `>= 1 Mb` (zero-recombination plateaus) are split on
///     fixed `1 Mb` physical sub-bins (`bp / 1_000_000`) determined solely by the
///     genetic map, independent of marker count.
///   - Every bin in `min_bin..=max_bin` (including empty bins with `m_start == m_end`)
///     is explicitly instantiated, and every SNP is assigned strictly by its physical
///     coordinate `positions_bp[m]` into the unique half-open bin `[bp_lo, bp_hi_excl)`
///     so `start_bp <= positions_bp[m] <= end_bp` holds for 100% of SNPs.
fn build_common_genetic_grid_steps(
    cm_positions: &[f64],
    positions_bp: &[u64],
    step_cm: f64,
    genetic_map: Option<(&GeneticMap, &str)>,
) -> Vec<CommonGridStep> {
    let n = cm_positions.len();
    if n == 0 {
        return Vec::new();
    }
    let step = if step_cm.is_finite() && step_cm > 0.0 {
        step_cm
    } else {
        0.05
    };
    const PLATEAU_SUBBIN_BP: u64 = 1_000_000;

    let invert_cm = |cm: f64| -> u64 {
        if let Some((map, chrom)) = genetic_map {
            return map.invert_cm_to_bp(chrom, cm);
        }
        if cm <= cm_positions[0] {
            return positions_bp[0].max(1);
        }
        if cm > cm_positions[n - 1] {
            return positions_bp[n - 1].max(1);
        }
        let idx = cm_positions.partition_point(|&c| c < cm);
        if idx == 0 {
            return positions_bp[0].max(1);
        }
        let c_lo = cm_positions[idx - 1];
        let c_hi = cm_positions[idx];
        let b_lo = positions_bp[idx - 1];
        let b_hi = positions_bp[idx];
        if c_hi <= c_lo || b_hi <= b_lo {
            b_lo.max(1)
        } else {
            let frac = ((cm - c_lo) / (c_hi - c_lo)).clamp(0.0, 1.0);
            b_lo.saturating_add((frac * (b_hi - b_lo) as f64).round() as u64)
                .max(1)
        }
    };

    let min_bin = (cm_positions[0] / step).floor() as i64;
    let max_bin = (cm_positions[n - 1] / step).floor() as i64;
    let mut raw_bins: Vec<(u64, u64, f64, f64, f64)> =
        Vec::with_capacity(((max_bin - min_bin + 1).max(0) as usize).min(1_000_000));

    for bin_id in min_bin..=max_bin {
        let grid_start_cm = bin_id as f64 * step;
        let grid_end_cm = (bin_id + 1) as f64 * step;
        let bp_lo = if bin_id == 0 && genetic_map.is_some() {
            1
        } else {
            invert_cm(grid_start_cm)
        };
        let bp_hi_excl = invert_cm(grid_end_cm).max(bp_lo);

        if bp_hi_excl.saturating_sub(bp_lo) >= PLATEAU_SUBBIN_BP {
            let first_mb = bp_lo / PLATEAU_SUBBIN_BP;
            let last_mb = (bp_hi_excl - 1) / PLATEAU_SUBBIN_BP;
            let n_sub = (last_mb - first_mb + 1) as usize;
            for (sub_i, mb) in (first_mb..=last_mb).enumerate() {
                let sub_lo = (mb * PLATEAU_SUBBIN_BP).max(bp_lo);
                let sub_hi_excl = ((mb + 1) * PLATEAU_SUBBIN_BP).min(bp_hi_excl).max(sub_lo);
                let sub_mid_cm =
                    grid_start_cm + step * ((sub_i as f64 + 0.5) / (n_sub as f64).max(1.0));
                raw_bins.push((sub_lo, sub_hi_excl, grid_start_cm, grid_end_cm, sub_mid_cm));
            }
        } else {
            raw_bins.push((
                bp_lo,
                bp_hi_excl,
                grid_start_cm,
                grid_end_cm,
                (bin_id as f64 + 0.5) * step,
            ));
        }
    }

    if raw_bins.is_empty() {
        return Vec::new();
    }
    if positions_bp[0] < raw_bins[0].0 {
        raw_bins[0].0 = positions_bp[0];
    }
    if let Some(last) = raw_bins.last_mut() {
        let need_hi_excl = positions_bp[n - 1].saturating_add(1);
        if last.1 < need_hi_excl {
            last.1 = need_hi_excl;
        }
    }
    // Skip zero-width half-open intervals `[bp, bp)` (e.g., adjacent cM grid edges
    // inverting to the same integer bp) so exported bins never expand into a 1-bp
    // interval overlapping the next bin or receive spurious GRM physical weight.
    raw_bins.retain(|b| b.1 > b.0);

    let n_bins = raw_bins.len();
    let mut out = Vec::with_capacity(n_bins);
    let mut cursor = 0usize;
    for (idx, (bp_lo, bp_hi_excl, grid_start_cm, grid_end_cm, grid_mid_cm)) in
        raw_bins.into_iter().enumerate()
    {
        let m_start = cursor;
        if idx + 1 == n_bins {
            cursor = n;
        } else {
            while cursor < n && positions_bp[cursor] < bp_hi_excl {
                cursor += 1;
            }
        }
        let m_end = cursor;
        let start_bp = bp_lo;
        let end_bp = bp_hi_excl.saturating_sub(1).max(bp_lo);
        out.push(CommonGridStep {
            m_start,
            m_end,
            start_bp,
            end_bp,
            grid_start_cm,
            grid_end_cm,
            grid_mid_cm,
        });
    }
    out
}

/// Estimate empirical mismatch clustering factor `kappa = total_mis / indep_clusters`
/// (`>= 1.0`) directly from target-vs-best-founder mismatches inside confident
/// ~2 cM windows on a subsample of target haplotypes.
///
/// Automatically measures effective LD/imputation-error clustering without any
/// dataset-specific tuning knobs: sparse 240K arrays yield `kappa ≈ 1.2`, while
/// dense 12M imputed WGS yields `kappa ≈ 20-30`.
fn estimate_chrom_mismatch_kappa(
    hap_major: &HaplotypeMajorBits,
    n_ref_haps: usize,
    n_target_haps: usize,
    per_target_candidates: &[Vec<usize>],
    steps: &[CommonGridStep],
    cm_positions: &[f64],
    step_cm: f64,
) -> f64 {
    const MAX_SUB_HAPS: usize = 120;
    const WIN_CM: f64 = 2.0;
    const MIN_WIN_COMP: u32 = 30;
    const MIN_VALID_CANDS: usize = 6;
    const MAX_BEST_RATE: f64 = 0.06;
    const MAX_MED_RATIO: f64 = 0.35;

    if n_target_haps == 0 || steps.is_empty() {
        return 1.0;
    }
    let cluster_gap = if step_cm.is_finite() && step_cm > 0.0 {
        step_cm
    } else {
        0.05
    };
    let n_sub = n_target_haps.min(MAX_SUB_HAPS);
    let sub_haps: Vec<usize> = if n_sub == n_target_haps {
        (0..n_target_haps).collect()
    } else {
        (0..n_sub)
            .map(|i| (i * (n_target_haps - 1)) / (n_sub - 1).max(1))
            .collect()
    };

    // Precompute non-overlapping ~2.0 cM window ranges in marker coordinates,
    // safely skipping empty genetic-grid bins.
    let mut windows: Vec<(usize, usize)> = Vec::new();
    let mut s_start = 0usize;
    while s_start < steps.len() {
        let cm_lo = steps[s_start].grid_start_cm;
        let mut s_end = s_start + 1;
        while s_end < steps.len() && (steps[s_end - 1].grid_end_cm - cm_lo) < WIN_CM {
            s_end += 1;
        }
        let m_lo = steps[s_start].m_start;
        let m_hi = steps[s_end - 1].m_end;
        if m_lo < m_hi {
            windows.push((m_lo, m_hi));
        }
        s_start = s_end;
    }
    if windows.is_empty() {
        return 1.0;
    }

    let (total_mis, total_clusters): (u64, u64) = sub_haps
        .par_iter()
        .map(|&tgt_local_h| {
            let tgt_col = n_ref_haps + tgt_local_h;
            let candidates = &per_target_candidates[tgt_local_h];
            if candidates.len() < MIN_VALID_CANDS {
                return (0u64, 0u64);
            }
            let mut rates_buf = Vec::with_capacity(candidates.len());
            let mut local_mis = 0u64;
            let mut local_clusters = 0u64;
            for &(m_start, m_end) in &windows {
                rates_buf.clear();
                let mut best_ref = 0usize;
                let mut best_rate = f64::INFINITY;
                let mut best_mis = 0u32;
                for &ref_col in candidates {
                    let (comp, mis) = hap_major.count_mismatches(tgt_col, ref_col, m_start, m_end);
                    if comp >= MIN_WIN_COMP {
                        let r = mis as f64 / comp as f64;
                        rates_buf.push(r);
                        if r < best_rate {
                            best_rate = r;
                            best_ref = ref_col;
                            best_mis = mis;
                        }
                    }
                }
                if rates_buf.len() >= MIN_VALID_CANDS && best_mis >= 2 {
                    rates_buf.sort_by(|a, b| a.total_cmp(b));
                    let med_rate = rates_buf[rates_buf.len() / 2];
                    if best_rate <= MAX_BEST_RATE
                        && med_rate > 0.0
                        && best_rate <= MAX_MED_RATIO * med_rate
                    {
                        let (tm, tc, _) = hap_major.mismatch_dispersion(
                            tgt_col,
                            best_ref,
                            m_start,
                            m_end,
                            cm_positions,
                            cluster_gap,
                        );
                        if tc > 0 {
                            local_mis += tm as u64;
                            local_clusters += tc as u64;
                        }
                    }
                }
            }
            (local_mis, local_clusters)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

    if total_clusters == 0 {
        1.0
    } else {
        (total_mis as f64 / total_clusters as f64).max(1.0)
    }
}

/// Stationary `Unknown` (out-of-panel) prior for Forward-Backward decoding,
/// strictly invariant to the candidate founder count `K` (matching `naohmm`):
/// `pi_U = FB_UNKNOWN_PRIOR`, `pi_k = (1 - pi_U) / K` for `k in 0..K`.
const FB_UNKNOWN_PRIOR: f64 = 0.05;

/// Evaluate the exact in-panel Bernoulli resampling M-step objective:
///   `Q(g) = sum_t [ J_t * ln(rho_t(g)) + (W_t - J_t) * ln(1 - rho_t(g)) ]`
/// where `rho_t(g) = clamp(1 - exp(-g * d_morgan[t]), 1e-6, 0.5)`, `J_t` is the
/// exact expected in-panel resampling count at step `t` (including self-resampling),
/// and `W_t` is the in-panel 2-step joint posterior mass `P(Z_t < K, Z_{t+1} < K | X)`.
#[cfg(test)]
fn eval_in_panel_recomb_q(
    step_jumps: &[f64],
    step_weights: &[f64],
    d_morgan: &[f64],
    g: f64,
) -> f64 {
    let mut q = 0.0_f64;
    for t in 0..d_morgan.len() {
        let w = step_weights[t];
        if w <= 0.0 {
            continue;
        }
        let j = step_jumps[t].clamp(0.0, w);
        let rho = (1.0 - (-g * d_morgan[t]).exp()).clamp(1e-6, 0.5);
        let stay = (1.0 - rho).max(1e-12);
        if j > 0.0 {
            q += j * rho.ln();
        }
        if w > j {
            q += (w - j) * stay.ln();
        }
    }
    q
}

/// Exact bounded 1D maximization of the in-panel M-step objective `Q(g)` over
/// `[g_lo, g_hi]`.
///
/// Because `rho_t(g) = clamp(1 - exp(-g * dm_t), 1e-6, 0.5)` is piecewise smooth
/// with clamping breakpoints at `g = ln(2) / dm_t` and `g = -ln(1 - 1e-6) / dm_t`,
/// and `Q(g)` is concave on every smooth sub-interval between consecutive
/// breakpoints, grouping by unique `dm_t` and running golden-section search on each
/// sub-interval (plus checking every breakpoint and boundary) guarantees finding
/// the global maximum on `[g_lo, g_hi]` without missing clamping kinks.
fn maximize_in_panel_recomb_g(
    step_jumps: &[f64],
    step_weights: &[f64],
    d_morgan: &[f64],
    g_lo: f64,
    g_hi: f64,
) -> f64 {
    let lo = g_lo.max(1e-6);
    let hi = g_hi.max(lo);
    if lo >= hi || d_morgan.is_empty() {
        return lo;
    }

    // Aggregate `(J_t, W_t)` by unique `d_morgan` so both Q evaluations and
    // breakpoint enumeration stay O(U) where U is the number of distinct step sizes.
    let mut active: Vec<(f64, f64, f64)> = Vec::new();
    for t in 0..d_morgan.len() {
        let w = step_weights[t];
        let dm = d_morgan[t];
        if w > 0.0 && dm.is_finite() && dm > 0.0 {
            let j = step_jumps[t].clamp(0.0, w);
            active.push((dm, j, w));
        }
    }
    if active.is_empty() {
        return lo;
    }
    active.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut buckets: Vec<(f64, f64, f64)> = Vec::new();
    for (dm, j, w) in active {
        if let Some(last) = buckets.last_mut() {
            if (dm - last.0).abs() <= 1e-12 * last.0.max(1.0) {
                last.1 += j;
                last.2 += w;
                continue;
            }
        }
        buckets.push((dm, j, w));
    }

    let eval_buckets = |g: f64| -> f64 {
        let mut q = 0.0_f64;
        for &(dm, j, w) in &buckets {
            let rho = (1.0 - (-g * dm).exp()).clamp(1e-6, 0.5);
            let stay = (1.0 - rho).max(1e-12);
            if j > 0.0 {
                q += j * rho.ln();
            }
            if w > j {
                q += (w - j) * stay.ln();
            }
        }
        q
    };

    // Collect all clamping breakpoints inside (lo, hi), plus endpoints lo and hi.
    let ln2 = std::f64::consts::LN_2;
    let lo_clamp_num = -(-1e-6_f64).ln_1p();
    let mut pts: Vec<f64> = Vec::with_capacity(buckets.len() * 2 + 2);
    pts.push(lo);
    pts.push(hi);
    for &(dm, _, _) in &buckets {
        let g_upper = ln2 / dm;
        if g_upper > lo && g_upper < hi {
            pts.push(g_upper);
        }
        let g_lower = lo_clamp_num / dm;
        if g_lower > lo && g_lower < hi {
            pts.push(g_lower);
        }
    }
    pts.sort_by(|a, b| a.total_cmp(b));
    let mut uniq_pts: Vec<f64> = Vec::with_capacity(pts.len());
    for p in pts {
        if uniq_pts
            .last()
            .map_or(true, |&prev| (p - prev) > 1e-11 * prev.max(1.0))
        {
            uniq_pts.push(p);
        }
    }

    let mut best_g = lo;
    let mut best_q = eval_buckets(lo);
    for &p in &uniq_pts[1..] {
        let q = eval_buckets(p);
        if q > best_q {
            best_q = q;
            best_g = p;
        }
    }

    // Golden-section search on every smooth concave sub-interval [pts[i], pts[i+1]].
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    for win in uniq_pts.windows(2) {
        let mut a = win[0];
        let mut b = win[1];
        if b - a <= 1e-11 * a.max(1.0) {
            continue;
        }
        let mut c = b - INV_PHI * (b - a);
        let mut d = a + INV_PHI * (b - a);
        let mut qc = eval_buckets(c);
        let mut qd = eval_buckets(d);
        for _ in 0..45 {
            if qc < qd {
                a = c;
                c = d;
                qc = qd;
                d = a + INV_PHI * (b - a);
                qd = eval_buckets(d);
            } else {
                b = d;
                d = c;
                qd = qc;
                c = b - INV_PHI * (b - a);
                qc = eval_buckets(c);
            }
        }
        let mid = 0.5 * (a + b);
        let q_mid = eval_buckets(mid);
        if q_mid > best_q {
            best_q = q_mid;
            best_g = mid;
        }
    }
    best_g.clamp(lo, hi)
}

/// Run O(T * K) Forward-Backward HMM with an explicit `Unknown` background state
/// (`state k`, emission `0.0`) using a `K`-invariant stationary prior
/// `pi_U = FB_UNKNOWN_PRIOR`, `pi_k = (1 - pi_U) / K`, and normalized transition
/// `T_t(i -> j) = (1 - rho_t) * I[i == j] + rho_t * pi_j`, where
/// `rho_t = clamp(1 - exp(-g_recomb * d_morgan[t]), 1e-6, 0.5)`.
///
/// When `compute_em_stats` is true, records per-step exact 2-step joint-posterior
/// data-augmentation E-step statistics restricted strictly to observed
/// in-panel-to-in-panel transitions (`i < k` and `j < k`):
///   - `step_jumps[t]`: `J_t = E[jump_t * I(Z_t < k, Z_{t+1} < k) | X]`
///     (includes self-resampling back to the same founder, excludes `Unknown`).
///   - `step_weights[t]`: `W_t = P(Z_t < k, Z_{t+1} < k | X)`.
/// Returns `(gamma, step_jumps, step_weights)` where `gamma` has shape `n_steps * (k + 1)`.
fn run_fb_with_uncalled(
    scaled_emit: &[f32],
    obs_mask: &[bool],
    n_steps: usize,
    k: usize,
    d_morgan: &[f64],
    g_recomb: f64,
    unknown_prior: f64,
    compute_em_stats: bool,
) -> (Vec<f32>, Vec<f64>, Vec<f64>) {
    let n_states = k + 1;
    let unc = k;
    if n_steps == 0 || k == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let pi_u = unknown_prior.clamp(1e-6, 1.0 - 1e-6);
    let pi_k = (1.0 - pi_u) / k as f64;
    let mut alpha = vec![0.0_f64; n_steps * n_states];
    let mut emit_row = vec![0.0_f64; n_states];

    // Forward pass (normalized per step; K-invariant initialization via `pi`).
    {
        let mut max_e = 0.0_f64; // Unknown emits 0.0
        for c in 0..k {
            let e = scaled_emit[c] as f64;
            emit_row[c] = e;
            if e > max_e {
                max_e = e;
            }
        }
        emit_row[unc] = 0.0;
        let mut sum = 0.0_f64;
        for c in 0..k {
            let v = pi_k * (emit_row[c] - max_e).clamp(-50.0, 0.0).exp();
            alpha[c] = v;
            sum += v;
        }
        let vu = pi_u * (emit_row[unc] - max_e).clamp(-50.0, 0.0).exp();
        alpha[unc] = vu;
        sum += vu;
        if sum > 0.0 {
            let inv_sum = 1.0 / sum;
            for s in 0..n_states {
                alpha[s] *= inv_sum;
            }
        } else {
            for c in 0..k {
                alpha[c] = pi_k;
            }
            alpha[unc] = pi_u;
        }
    }

    for t in 1..n_steps {
        let dm = d_morgan[t - 1];
        let rho = (1.0 - (-g_recomb * dm).exp()).clamp(1e-6, 0.5);
        let stay_coef = 1.0 - rho;
        let sw_k = rho * pi_k;
        let sw_u = rho * pi_u;
        let prev_off = (t - 1) * n_states;
        let cur_off = t * n_states;
        let emit_off = t * k;

        let mut max_e = 0.0_f64;
        for c in 0..k {
            let e = scaled_emit[emit_off + c] as f64;
            emit_row[c] = e;
            if e > max_e {
                max_e = e;
            }
        }
        emit_row[unc] = 0.0;

        let mut sum = 0.0_f64;
        for c in 0..k {
            let pred = stay_coef * alpha[prev_off + c] + sw_k;
            let v = pred * (emit_row[c] - max_e).clamp(-50.0, 0.0).exp();
            alpha[cur_off + c] = v;
            sum += v;
        }
        let pred_u = stay_coef * alpha[prev_off + unc] + sw_u;
        let vu = pred_u * (emit_row[unc] - max_e).clamp(-50.0, 0.0).exp();
        alpha[cur_off + unc] = vu;
        sum += vu;

        if sum > 0.0 {
            let inv_sum = 1.0 / sum;
            for s in 0..n_states {
                alpha[cur_off + s] *= inv_sum;
            }
        } else {
            for c in 0..k {
                alpha[cur_off + c] = pi_k;
            }
            alpha[cur_off + unc] = pi_u;
        }
    }

    // Backward pass + exact 2-step joint-posterior Baum-Welch E-step.
    let mut beta = vec![1.0_f64; n_states];
    let mut eb = vec![0.0_f64; n_states];
    let mut b_new = vec![0.0_f64; n_states];
    let mut gamma = vec![0.0_f32; n_steps * n_states];
    {
        let last_off = (n_steps - 1) * n_states;
        for s in 0..n_states {
            gamma[last_off + s] = alpha[last_off + s] as f32;
        }
    }
    let mut step_jumps = if compute_em_stats && n_steps >= 2 {
        vec![0.0_f64; n_steps - 1]
    } else {
        Vec::new()
    };
    let mut step_weights = if compute_em_stats && n_steps >= 2 {
        vec![0.0_f64; n_steps - 1]
    } else {
        Vec::new()
    };

    for t in (0..n_steps - 1).rev() {
        let dm = d_morgan[t];
        let rho = (1.0 - (-g_recomb * dm).exp()).clamp(1e-6, 0.5);
        let stay_coef = 1.0 - rho;
        let next_emit_off = (t + 1) * k;

        let mut max_e = 0.0_f64;
        for c in 0..k {
            let e = scaled_emit[next_emit_off + c] as f64;
            emit_row[c] = e;
            if e > max_e {
                max_e = e;
            }
        }
        emit_row[unc] = 0.0;

        let mut eb_k_pi_sum = 0.0_f64;
        for c in 0..k {
            let v = (emit_row[c] - max_e).clamp(-50.0, 0.0).exp() * beta[c];
            eb[c] = v;
            eb_k_pi_sum += pi_k * v;
        }
        let eb_u = (emit_row[unc] - max_e).clamp(-50.0, 0.0).exp() * beta[unc];
        eb[unc] = eb_u;
        let eb_all_pi_sum = eb_k_pi_sum + pi_u * eb_u;

        let cur_off = t * n_states;
        let mut max_b = 0.0_f64;
        let jump_term = rho * eb_all_pi_sum;
        for s in 0..n_states {
            let v = stay_coef * eb[s] + jump_term;
            b_new[s] = v;
            if v > max_b {
                max_b = v;
            }
        }

        if compute_em_stats && obs_mask[t] && obs_mask[t + 1] {
            let mut z = 0.0_f64;
            let mut alpha_k_sum = 0.0_f64;
            let mut stay_kk_num = 0.0_f64;
            for c in 0..k {
                let a_c = alpha[cur_off + c];
                alpha_k_sum += a_c;
                z += a_c * b_new[c];
                stay_kk_num += a_c * stay_coef * eb[c];
            }
            z += alpha[cur_off + unc] * b_new[unc];
            if z > 1e-300 {
                // Exact 2-step joint probability of a latent recombination jump
                // remaining within the known founder panel (including self-resampling
                // back to the same founder, strictly excluding transitions into/out of Unknown).
                let jump_kk_num = rho * alpha_k_sum * eb_k_pi_sum;
                let p_kk = ((stay_kk_num + jump_kk_num) / z).clamp(0.0, 1.0);
                let p_jump_kk = (jump_kk_num / z).clamp(0.0, p_kk);
                step_jumps[t] = p_jump_kk;
                step_weights[t] = p_kk;
            }
        }

        if max_b > 1e-300 {
            let inv_b = 1.0 / max_b;
            for s in 0..n_states {
                beta[s] = b_new[s] * inv_b;
            }
        } else {
            for s in 0..n_states {
                beta[s] = 1.0;
            }
        }

        let mut g_sum = 0.0_f64;
        for s in 0..n_states {
            g_sum += alpha[cur_off + s] * beta[s];
        }
        if g_sum > 1e-300 {
            let inv_g = 1.0 / g_sum;
            for s in 0..n_states {
                gamma[cur_off + s] = (alpha[cur_off + s] * beta[s] * inv_g) as f32;
            }
        } else {
            for c in 0..k {
                gamma[cur_off + c] = pi_k as f32;
            }
            gamma[cur_off + unc] = pi_u as f32;
        }
    }
    (gamma, step_jumps, step_weights)
}

/// Self-calibrated Forward-Backward soft-posterior multi-parent ancestry painter:
///   1) Fixed genetic-map common grid (`floor(cm / ancestry_step_cm)`) with genetic-map bp bounds
///   2) Empirical mismatch-clustering calibration `beta = 1 / kappa` (zero tuning knobs)
///   3) Cohort exact 2-step joint-posterior Baum-Welch EM (bounded 1D M-step for `g`)
///   4) Full soft posterior dosages persisted into `ChromosomeAncestryBinsSparse`
///      plus MAP `AncestrySegment`s and `DivergentSegment`s for compatibility.
/// Merge overlapping or adjacent closed bp intervals `[(start_bp, end_bp)]` in-place.
fn merge_sorted_bp_intervals(intervals: &mut Vec<(u64, u64)>) {
    if intervals.len() <= 1 {
        return;
    }
    intervals.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut write = 0usize;
    for read in 1..intervals.len() {
        let (s, e) = intervals[read];
        if s <= intervals[write].1.saturating_add(1) {
            if e > intervals[write].1 {
                intervals[write].1 = e;
            }
        } else {
            write += 1;
            intervals[write] = (s, e);
        }
    }
    intervals.truncate(write + 1);
}

/// Exact physical overlap fraction in `[0.0, 1.0]` between a closed fixed-grid bin
/// `[start_bp, end_bp]` and a sorted, non-overlapping list of closed Viterbi
/// `DivergentSegment` intervals for one target haplotype.
fn compute_viterbi_divergent_overlap_frac(
    intervals: &[(u64, u64)],
    start_bp: u64,
    end_bp: u64,
) -> f32 {
    if intervals.is_empty() || end_bp < start_bp {
        return 0.0;
    }
    let width = end_bp.saturating_sub(start_bp).saturating_add(1);
    // Find first interval whose end_bp >= start_bp via binary search.
    let first = intervals.partition_point(|&(_, e)| e < start_bp);
    let mut overlap: u64 = 0;
    for &(s, e) in &intervals[first..] {
        if s > end_bp {
            break;
        }
        let lo = s.max(start_bp);
        let hi = e.min(end_bp);
        if hi >= lo {
            overlap = overlap.saturating_add(hi - lo + 1);
        }
    }
    (overlap as f64 / width as f64).clamp(0.0, 1.0) as f32
}

#[allow(clippy::too_many_arguments)]
pub fn paint_chromosome_ancestry_fb_cancellable(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_idx: u16,
    positions_bp: &[u64],
    cm_positions: &[f64],
    config: &HaploidIbdConfig,
    genetic_map: Option<(&GeneticMap, &str)>,
    cancelled: Option<&AtomicBool>,
) -> Result<
    (
        Vec<AncestrySegment>,
        Vec<DivergentSegment>,
        ChromosomeAncestryBinsSparse,
    ),
    String,
> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_string());
    }
    let n_markers = joint_matrix.n_markers;
    let n_ref_haps = ref_layout.total_haps;
    let n_target_haps = target_layout.total_haps;
    if n_markers == 0 || n_ref_haps == 0 || n_target_haps == 0 {
        return Ok((
            Vec::new(),
            Vec::new(),
            ChromosomeAncestryBinsSparse::default(),
        ));
    }

    // Optional haplotype-level Viterbi out-of-panel gate: run untouched Viterbi to
    // obtain explicit `DivergentSegment` tracts (excluding missing / low-evidence
    // uncalled gaps) and project their physical overlap onto the fixed FB grid.
    let (viterbi_divergent_opt, viterbi_div_by_hap): (
        Option<Vec<DivergentSegment>>,
        Option<Vec<Vec<(u64, u64)>>>,
    ) = if config.fb_viterbi_gate {
        let (_, v_div, _) = paint_chromosome_ancestry_with_divergent_cancellable(
            joint_matrix,
            ref_layout,
            target_layout,
            chrom_idx,
            positions_bp,
            cm_positions,
            config,
            cancelled,
        )?;
        let mut hap_lookup: HashMap<(u32, u8), usize> =
            HashMap::with_capacity(target_layout.hap_to_sample.len());
        for (h_idx, &(s, hap)) in target_layout.hap_to_sample.iter().enumerate() {
            hap_lookup.insert((s, hap), h_idx);
        }
        let mut by_hap: Vec<Vec<(u64, u64)>> = vec![Vec::new(); n_target_haps];
        for seg in &v_div {
            if let Some(&h_idx) = hap_lookup.get(&(seg.target_sample, seg.hap)) {
                by_hap[h_idx].push((seg.start_bp, seg.end_bp));
            }
        }
        for ivs in &mut by_hap {
            merge_sorted_bp_intervals(ivs);
        }
        (Some(v_div), Some(by_hap))
    } else {
        (None, None)
    };

    let steps = build_common_genetic_grid_steps(
        cm_positions,
        positions_bp,
        config.ancestry_step_cm,
        genetic_map,
    );
    let n_steps = steps.len();
    if n_steps == 0 {
        return Ok((
            Vec::new(),
            Vec::new(),
            ChromosomeAncestryBinsSparse::default(),
        ));
    }
    let step_ranges: Vec<(usize, usize)> = steps.iter().map(|s| (s.m_start, s.m_end)).collect();
    let non_empty_step_ranges: Vec<(usize, usize)> = step_ranges
        .iter()
        .copied()
        .filter(|&(a, b)| a < b)
        .collect();
    let d_morgan: Vec<f64> = if n_steps >= 2 {
        (0..n_steps - 1)
            .map(|t| ((steps[t + 1].grid_mid_cm - steps[t].grid_mid_cm).max(1e-4)) * 0.01)
            .collect()
    } else {
        Vec::new()
    };

    // Candidate narrowing (identical to Viterbi when n_ref_haps > ancestry_top_donors).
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
                    return Err("Interrupted".to_string());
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
    let err_rate = if config.ancestry_error_rate.is_finite()
        && config.ancestry_error_rate > 0.0
        && config.ancestry_error_rate < 0.25
    {
        config.ancestry_error_rate
    } else {
        FREQ_ERR_RATE
    };
    let ref_weights =
        RefAlleleWeightPlanes::from_reference_panel(joint_matrix, n_ref_haps, err_rate);
    let mismatch_penalty: f32 = 4.5;
    let match_reward: f32 = 0.7;
    let flat_mismatch_delta: f32 = match_reward + mismatch_penalty;
    let freq_mismatch_delta: f32 = ((1.0 - err_rate) / err_rate).ln() as f32;

    // Self-calibrated empirical mismatch-clustering factor kappa >= 1.0.
    let kappa = estimate_chrom_mismatch_kappa(
        &hap_major,
        n_ref_haps,
        n_target_haps,
        &per_target_candidates,
        &steps,
        cm_positions,
        config.ancestry_step_cm,
    );
    let inv_kappa = (1.0 / kappa) as f32;

    // The NAOHMM estimator expects nonempty marker ranges. Map its result back
    // to the FB grid so empty steps retain neutral emission evidence.
    let near_divergence = if config.fb_near_background {
        compute_window_loro_divergence(
            &hap_major,
            ref_layout,
            n_ref_haps,
            &non_empty_step_ranges,
            cm_positions,
            cancelled,
        )?
        .map(|div| {
            let mut div = div.into_iter();
            step_ranges
                .iter()
                .map(|&(lo, hi)| if lo < hi { div.next() } else { None })
                .collect::<Vec<_>>()
        })
    } else {
        None
    };

    // Helper computing scaled per-step emissions `(scaled_emit, step_max_comps)` for one haplotype.
    let compute_hap_emissions = |tgt_local_h: usize,
                                 use_near: bool|
     -> Result<(Vec<f32>, Vec<u32>), String> {
        const FOUNDER_MISSING_CREDIT_RATIO: f32 = 0.75;
        let tgt_col = n_ref_haps + tgt_local_h;
        let candidates = &per_target_candidates[tgt_local_h];
        let k = candidates.len();
        let mut scaled_emit = vec![0.0_f32; n_steps * k];
        let mut step_infos = vec![0.0_f32; n_steps * k];
        let mut step_max_comps = vec![0u32; n_steps];
        let mut step_max_infos = vec![0.0_f32; n_steps];
        let mut cand_total_comp = vec![0u64; k];
        let near_div = near_divergence.as_deref().filter(|_| use_near);
        let mut unknown_offsets = vec![0.0_f32; if near_div.is_some() { n_steps } else { 0 }];
        let mut near_scores = Vec::with_capacity(if near_div.is_some() { k } else { 0 });
        let mut near_llrs = Vec::with_capacity(near_scores.capacity());

        let hap_err_rate = if ref_weights.is_some() && !non_empty_step_ranges.is_empty() {
            estimate_haplotype_adaptive_error_rate(
                &hap_major,
                tgt_col,
                candidates,
                &non_empty_step_ranges,
                cm_positions,
                err_rate,
            )
        } else {
            err_rate
        };
        let hap_freq_mismatch_delta: f32 = if (hap_err_rate - err_rate).abs() < 1e-12 {
            freq_mismatch_delta
        } else {
            ((1.0 - hap_err_rate) / hap_err_rate).ln() as f32
        };
        let hap_freq_info_shift: f32 = if (hap_err_rate - err_rate).abs() < 1e-12 {
            0.0
        } else {
            ((1.0 - hap_err_rate).ln() - (1.0 - err_rate).ln()) as f32
        };

        for (step_idx, &(m_start, m_end)) in step_ranges.iter().enumerate() {
            if (step_idx & 255) == 0 && is_cancelled(cancelled) {
                return Err("Interrupted".to_string());
            }
            if m_start >= m_end {
                continue;
            }
            let row_off = step_idx * k;
            let mut smc = 0u32;
            let mut smi = 0.0_f32;
            let error_shift = |err: f64, div: f64| {
                let near_err = (err + (1.0 - 2.0 * err) * div).clamp(err + 1e-4, 0.499);
                let matched = ((1.0 - near_err) / (1.0 - err)).ln();
                (matched, (near_err / err).ln() - matched)
            };
            let near_shifts = near_div.and_then(|div| div[step_idx]).map(|div| {
                let flat_err = 1.0 / (1.0 + f64::from(flat_mismatch_delta).exp());
                (error_shift(hap_err_rate, div), error_shift(flat_err, div))
            });
            near_scores.clear();
            for (c_idx, &ref_col) in candidates.iter().enumerate() {
                let (comp, info_sum, raw_score, comp_freq, mis_freq, mis_flat) =
                    if let Some(ref weights) = ref_weights {
                        hap_major.count_mismatches_weighted(
                            tgt_col,
                            ref_col,
                            m_start,
                            m_end,
                            weights,
                            match_reward,
                            flat_mismatch_delta,
                            hap_freq_mismatch_delta,
                            hap_freq_info_shift,
                        )
                    } else {
                        let (c, m) = hap_major.count_mismatches(tgt_col, ref_col, m_start, m_end);
                        let info = c as f32 * match_reward;
                        (c, info, info - m as f32 * flat_mismatch_delta, 0, 0, m)
                    };
                if let Some((freq, flat)) = near_shifts {
                    if comp > 0 {
                        let near = f64::from(raw_score)
                            + f64::from(comp_freq) * freq.0
                            + f64::from(mis_freq) * freq.1
                            + f64::from(comp - comp_freq) * flat.0
                            + f64::from(mis_flat) * flat.1;
                        near_scores.push((near, info_sum));
                    }
                }
                scaled_emit[row_off + c_idx] = raw_score;
                step_infos[row_off + c_idx] = info_sum;
                cand_total_comp[c_idx] = cand_total_comp[c_idx].saturating_add(comp as u64);
                if comp > smc {
                    smc = comp;
                }
                if info_sum > smi {
                    smi = info_sum;
                }
            }
            step_max_comps[step_idx] = smc;
            step_max_infos[step_idx] = smi;
            if !near_scores.is_empty() {
                near_llrs.clear();
                near_llrs.extend(near_scores.iter().map(|&(raw, info)| {
                    (raw + f64::from(FOUNDER_MISSING_CREDIT_RATIO * (smi - info).max(0.0))) / kappa
                }));
                // Mix the independent and near-panel backgrounds after tempering.
                // Keep the independent background as a floor when near-panel
                // support is weak; subtract uniformly to preserve founder odds.
                let half = -std::f64::consts::LN_2;
                unknown_offsets[step_idx] =
                    log_sum_exp2(half, half + log_mean_exp(&near_llrs)).max(0.0) as f32;
            }
        }
        for step_idx in 0..n_steps {
            let row_off = step_idx * k;
            let smc = step_max_comps[step_idx];
            let smi = step_max_infos[step_idx];
            for c_idx in 0..k {
                let mut raw = scaled_emit[row_off + c_idx];
                if smc > 0 && cand_total_comp[c_idx] > 0 {
                    let miss_info = (smi - step_infos[row_off + c_idx]).max(0.0);
                    if miss_info > 0.0 {
                        raw += FOUNDER_MISSING_CREDIT_RATIO * miss_info;
                    }
                }
                scaled_emit[row_off + c_idx] =
                    raw * inv_kappa - unknown_offsets.get(step_idx).copied().unwrap_or(0.0);
            }
        }
        Ok((scaled_emit, step_max_comps))
    };

    // Cohort exact 2-step joint-posterior Baum-Welch EM (2 iterations) on a
    // representative subsample (<= 128 observed haps) to estimate effective
    // recombination generations `g_hat` in [1.0, 25.0], strictly excluding
    // all-missing haplotypes and Unknown transitions.
    let mut g_hat = 6.0_f64;
    if n_steps >= 2 {
        const EM_SUB_HAPS: usize = 128;
        let n_em = n_target_haps.min(EM_SUB_HAPS);
        let em_haps: Vec<usize> = if n_em == n_target_haps {
            (0..n_target_haps).collect()
        } else {
            (0..n_em)
                .map(|i| (i * (n_target_haps - 1)) / (n_em - 1).max(1))
                .collect()
        };
        let em_emissions: Vec<(usize, Vec<f32>, Vec<bool>)> = em_haps
            .par_iter()
            .map(
                |&h| -> Result<Option<(usize, Vec<f32>, Vec<bool>)>, String> {
                    // Fit g under the existing model to isolate the final emission change.
                    let (e, smc) = compute_hap_emissions(h, false)?;
                    if smc.iter().all(|&c| c == 0) {
                        return Ok(None);
                    }
                    let obs: Vec<bool> = smc.into_iter().map(|c| c > 0).collect();
                    Ok(Some((h, e, obs)))
                },
            )
            .collect::<Result<Vec<_>, String>>()?
            .into_iter()
            .flatten()
            .collect();
        if !em_emissions.is_empty() {
            let n_trans = n_steps - 1;
            for _ in 0..2 {
                let (tot_jumps, tot_weights): (Vec<f64>, Vec<f64>) = em_emissions
                    .par_iter()
                    .map(|(h, emit, obs)| {
                        let k = per_target_candidates[*h].len();
                        let (_, sj, sw) = run_fb_with_uncalled(
                            emit,
                            obs,
                            n_steps,
                            k,
                            &d_morgan,
                            g_hat,
                            FB_UNKNOWN_PRIOR,
                            true,
                        );
                        (sj, sw)
                    })
                    .reduce(
                        || (vec![0.0_f64; n_trans], vec![0.0_f64; n_trans]),
                        |mut a, b| {
                            for t in 0..n_trans {
                                a.0[t] += b.0[t];
                                a.1[t] += b.1[t];
                            }
                            a
                        },
                    );
                let tot_w: f64 = tot_weights.iter().sum();
                if tot_w > 1e-4 {
                    g_hat =
                        maximize_in_panel_recomb_g(&tot_jumps, &tot_weights, &d_morgan, 1.0, 25.0);
                }
            }
        }
    }

    // Final parallel Forward-Backward pass across all target haplotypes:
    //   - All-missing haplotypes (0 observed markers): emit 0 segments/divergent/dosages.
    //   - Unflanked chromosome-edge missing runs: ALWAYS masked (no endpoint extrapolation).
    //   - Bilaterally flanked missing runs normally bridge only below 0.5 cM.
    //     The opt-in policy also permits bounded confident same-founder gaps.
    //   - Observed out-of-panel steps (`P(Unknown) >= 0.50`): emit DivergentSegment.
    //   - Soft dosage pruning (`>= 0.01`) is applied AFTER coalescing per `(sample, parent)`.
    const SOFT_DOSAGE_MIN_PROB: f32 = 0.01;
    const SOFT_HAP_PRE_PRUNE: f32 = 1e-4;
    const LONG_MISSING_GAP_MIN_CM: f64 = 0.5;
    const CONDITIONAL_BRIDGE_MAX_CM: f64 = 2.0;
    const BRIDGE_FLANK_MIN_POSTERIOR: f32 = 0.90;
    const ALT_EVIDENCE_MIN_MARKERS: u32 = 4;
    struct HapFbOut {
        segments: Vec<AncestrySegment>,
        divergent: Vec<DivergentSegment>,
        /// `(step_idx, target_sample, parent_sample, weighted_dosage)`
        soft_entries: Vec<(u32, u32, u32, f32)>,
        target_sample: u32,
        step_unknown: Vec<f32>,
        step_pre_pruned: Vec<f32>,
        step_missing: Vec<f32>,
        fb_trace_rows: Vec<String>,
    }

    let fb_trace_path = std::env::var_os("JANUSX_FB_TRACE_TSV").filter(|v| !v.is_empty());
    let fb_trace_enabled = fb_trace_path.is_some();

    let per_hap_out: Vec<HapFbOut> = (0..n_target_haps)
        .into_par_iter()
        .map(|tgt_local_h| -> Result<HapFbOut, String> {
            if is_cancelled(cancelled) {
                return Err("Interrupted".to_string());
            }
            let (target_sample, target_hap) = target_layout.hap_to_sample[tgt_local_h];
            let weight = if target_layout.is_inbred[target_sample as usize] {
                1.0_f32
            } else {
                0.5_f32
            };
            let candidates = &per_target_candidates[tgt_local_h];
            let k = candidates.len();
            if k == 0 {
                return Ok(HapFbOut {
                    segments: Vec::new(),
                    divergent: Vec::new(),
                    soft_entries: Vec::new(),
                    target_sample,
                    step_unknown: vec![0.0; n_steps],
                    step_pre_pruned: vec![0.0; n_steps],
                    step_missing: vec![weight; n_steps],
                    fb_trace_rows: Vec::new(),
                });
            }
            let (scaled_emit, step_max_comps) = compute_hap_emissions(tgt_local_h, true)?;
            if step_max_comps.iter().all(|&c| c == 0) {
                // Zero emission evidence on entire chromosome: never emit prior mass as dosage.
                return Ok(HapFbOut {
                    segments: Vec::new(),
                    divergent: Vec::new(),
                    soft_entries: Vec::new(),
                    target_sample,
                    step_unknown: vec![0.0; n_steps],
                    step_pre_pruned: vec![0.0; n_steps],
                    step_missing: vec![weight; n_steps],
                    fb_trace_rows: Vec::new(),
                });
            }
            let obs_mask: Vec<bool> = step_max_comps.iter().map(|&c| c > 0).collect();

            let (gamma, _, _) = run_fb_with_uncalled(
                &scaled_emit,
                &obs_mask,
                n_steps,
                k,
                &d_morgan,
                g_hat,
                FB_UNKNOWN_PRIOR,
                false,
            );
            let n_states = k + 1;
            let unc = k;
            let mut founder_mass = Vec::new();
            let mut confident_flank = |t: usize| {
                founder_mass.resize(ref_layout.n_samples, 0.0_f32);
                founder_mass.fill(0.0);
                for (c, &ref_col) in candidates.iter().enumerate() {
                    let founder = ref_layout.hap_to_sample[ref_col].0 as usize;
                    founder_mass[founder] += gamma[t * n_states + c];
                }
                let founder = founder_mass
                    .iter()
                    .position(|&p| p >= BRIDGE_FLANK_MIN_POSTERIOR)?;
                let (m_start, m_end) = step_ranges[t];
                candidates
                    .iter()
                    .any(|&ref_col| {
                        ref_layout.hap_to_sample[ref_col].0 as usize == founder
                            && hap_major
                                .count_mismatches(n_ref_haps + tgt_local_h, ref_col, m_start, m_end)
                                .0 > 0
                    })
                    .then_some(founder)
            };

            // Classify contiguous zero-observation runs (including explicit empty genetic
            // bins and all-missing-call bins). The opt-in bridge can retain the
            // existing posterior across a bounded gap with observed same-founder flanks.
            let mut long_missing = vec![false; n_steps];
            let mut ms = 0usize;
            while ms < n_steps {
                if obs_mask[ms] {
                    ms += 1;
                    continue;
                }
                let mut me = ms + 1;
                while me < n_steps && !obs_mask[me] {
                    me += 1;
                }
                let gap_cm = (steps[me - 1].grid_end_cm - steps[ms].grid_start_cm).max(0.0);
                let flanked_both = ms > 0 && me < n_steps;
                if !flanked_both || gap_cm >= LONG_MISSING_GAP_MIN_CM {
                    let bridge = config.fb_bridge_same_founder_gaps
                        && flanked_both
                        && gap_cm <= CONDITIONAL_BRIDGE_MAX_CM + 1e-9
                        && confident_flank(ms - 1).is_some_and(|founder| {
                            confident_flank(me) == Some(founder)
                        });
                    long_missing[ms..me].fill(!bridge);
                }
                ms = me;
            }

            // Collect soft posterior entries, per-step mass accounting, and MAP parent track.
            let hap_div_intervals: &[(u64, u64)] = viterbi_div_by_hap
                .as_ref()
                .map(|v| v[tgt_local_h].as_slice())
                .unwrap_or(&[]);
            let mut soft_entries: Vec<(u32, u32, u32, f32)> = Vec::with_capacity(n_steps * 2);
            let mut map_state: Vec<Option<(usize, f32, u16)>> = vec![None; n_steps];
            let mut step_unknown = vec![0.0_f32; n_steps];
            let mut step_pre_pruned = vec![0.0_f32; n_steps];
            let mut step_missing = vec![0.0_f32; n_steps];
            for t in 0..n_steps {
                if long_missing[t] {
                    step_missing[t] = weight;
                    continue;
                }
                let div_frac = if hap_div_intervals.is_empty() {
                    0.0_f32
                } else {
                    compute_viterbi_divergent_overlap_frac(
                        hap_div_intervals,
                        steps[t].start_bp,
                        steps[t].end_bp,
                    )
                };
                let keep_frac = (1.0_f32 - div_frac).max(0.0);
                let eff_weight = weight * keep_frac;
                let row = &gamma[t * n_states..(t + 1) * n_states];
                let p_unc = row[unc];
                // Viterbi-gated out-of-panel portion goes directly into `unknown_mass`;
                // remaining `keep_frac` preserves FB's original un-renormalized founder
                // dosages and FB's original `Unknown` posterior mass.
                step_unknown[t] = weight * div_frac + eff_weight * p_unc;
                let mut best_c = 0usize;
                let mut best_p = -1.0_f32;
                let mut ambig = 0u16;
                let mut pre_pruned = 0.0_f32;
                for c in 0..k {
                    let p = row[c];
                    if eff_weight > 0.0 && p >= SOFT_HAP_PRE_PRUNE {
                        let (parent_sample, _) = ref_layout.hap_to_sample[candidates[c]];
                        soft_entries.push((t as u32, target_sample, parent_sample, p * eff_weight));
                    } else if eff_weight > 0.0 {
                        pre_pruned += p * eff_weight;
                    }
                    if p >= 0.10 {
                        ambig = ambig.saturating_add(1);
                    }
                    if p > best_p {
                        best_p = p;
                        best_c = c;
                    }
                }
                step_pre_pruned[t] = pre_pruned;
                if div_frac < 0.50 && step_unknown[t] < 0.50 * weight && best_p > 0.0 {
                    map_state[t] = Some((best_c, best_p, ambig.max(1)));
                }
            }

            // Collapse consecutive MAP steps with the same `(parent_sample, parent_hap)`
            // into AncestrySegments for TSV export and postibd summaries.
            let mut segments = Vec::new();
            let mut t = 0usize;
            while t < n_steps {
                let Some((c_idx, _, _)) = map_state[t] else {
                    t += 1;
                    continue;
                };
                let (parent_sample, parent_hap) = ref_layout.hap_to_sample[candidates[c_idx]];
                let mut t_end = t + 1;
                while t_end < n_steps {
                    let Some((nc, _, _)) = map_state[t_end] else {
                        break;
                    };
                    let (np, nh) = ref_layout.hap_to_sample[candidates[nc]];
                    if np != parent_sample || nh != parent_hap {
                        break;
                    }
                    t_end += 1;
                }
                let mut conf_sum = 0.0_f64;
                let mut max_ambig = 1u16;
                let mut n_m = 0u32;
                for s in t..t_end {
                    if let Some((_, p, amb)) = map_state[s] {
                        conf_sum += p as f64;
                        if amb > max_ambig {
                            max_ambig = amb;
                        }
                    }
                    n_m = n_m.saturating_add(step_max_comps[s]);
                }
                if n_m > 0 {
                    let seg_len = (t_end - t) as f64;
                    let raw_start_bp = steps[t].start_bp;
                    let raw_end_bp = steps[t_end - 1].end_bp;
                    let raw_start_cm = steps[t].grid_start_cm as f32;
                    let raw_end_cm = steps[t_end - 1].grid_end_cm as f32;
                    let conf = (conf_sum / seg_len).clamp(0.0, 1.0) as f32;
                    if hap_div_intervals.is_empty() {
                        segments.push(AncestrySegment {
                            target_sample,
                            hap: target_hap,
                            chrom_idx,
                            start_bp: raw_start_bp,
                            end_bp: raw_end_bp,
                            start_cm: raw_start_cm,
                            end_cm: raw_end_cm,
                            parent_sample,
                            parent_hap,
                            confidence: conf,
                            ambiguous_parents: max_ambig,
                            n_markers: n_m,
                        });
                    } else {
                        // Subtract Viterbi DivergentSegments so hard AncestrySegments and
                        // DivergentSegments remain strictly disjoint (zero double-counting
                        // in postibd or benchmark coverage evaluation).
                        let total_bp = raw_end_bp.saturating_sub(raw_start_bp).saturating_add(1) as f64;
                        let mut cur = raw_start_bp;
                        let first = hap_div_intervals.partition_point(|&(_, e)| e < raw_start_bp);
                        for &(ds, de) in &hap_div_intervals[first..] {
                            if ds > raw_end_bp {
                                break;
                            }
                            if ds > cur {
                                let sub_end = ds - 1;
                                let f0 = (cur.saturating_sub(raw_start_bp)) as f64 / total_bp;
                                let f1 = (sub_end.saturating_sub(raw_start_bp).saturating_add(1)) as f64 / total_bp;
                                segments.push(AncestrySegment {
                                    target_sample,
                                    hap: target_hap,
                                    chrom_idx,
                                    start_bp: cur,
                                    end_bp: sub_end,
                                    start_cm: raw_start_cm + (raw_end_cm - raw_start_cm) * f0 as f32,
                                    end_cm: raw_start_cm + (raw_end_cm - raw_start_cm) * f1 as f32,
                                    parent_sample,
                                    parent_hap,
                                    confidence: conf,
                                    ambiguous_parents: max_ambig,
                                    n_markers: n_m,
                                });
                            }
                            if de >= raw_end_bp {
                                cur = raw_end_bp.saturating_add(1);
                                break;
                            }
                            cur = de.saturating_add(1).max(cur);
                        }
                        if cur <= raw_end_bp {
                            let f0 = (cur.saturating_sub(raw_start_bp)) as f64 / total_bp;
                            segments.push(AncestrySegment {
                                target_sample,
                                hap: target_hap,
                                chrom_idx,
                                start_bp: cur,
                                end_bp: raw_end_bp,
                                start_cm: raw_start_cm + (raw_end_cm - raw_start_cm) * f0 as f32,
                                end_cm: raw_end_cm,
                                parent_sample,
                                parent_hap,
                                confidence: conf,
                                ambiguous_parents: max_ambig,
                                n_markers: n_m,
                            });
                        }
                    }
                }
                t = t_end;
            }

            // Extract contiguous divergent (out-of-panel) intervals where observed
            // steps have P(Unknown) >= 0.50 (broken by long missing gaps).
            let mut divergent = Vec::new();
            let mut u = 0usize;
            while u < n_steps {
                if long_missing[u] || map_state[u].is_some() || step_max_comps[u] == 0 {
                    u += 1;
                    continue;
                }
                let u_start = u;
                let mut u_last_obs = u;
                let mut obs_m = step_max_comps[u];
                let mut cur = u + 1;
                while cur < n_steps && !long_missing[cur] && map_state[cur].is_none() {
                    if step_max_comps[cur] > 0 {
                        u_last_obs = cur;
                        obs_m = obs_m.saturating_add(step_max_comps[cur]);
                    }
                    cur += 1;
                }
                if obs_m >= ALT_EVIDENCE_MIN_MARKERS {
                    divergent.push(DivergentSegment {
                        target_sample,
                        hap: target_hap,
                        chrom_idx,
                        start_bp: steps[u_start].start_bp,
                        end_bp: steps[u_last_obs].end_bp,
                        start_cm: steps[u_start].grid_start_cm as f32,
                        end_cm: steps[u_last_obs].grid_end_cm as f32,
                        n_markers: obs_m,
                    });
                }
                u = cur;
            }

            let mut fb_trace_rows: Vec<String> = Vec::new();
            if fb_trace_enabled {
                let mut f_buf = vec![0.0_f32; ref_layout.n_samples];
                for t in 0..n_steps {
                    let is_miss = usize::from(long_missing[t]);
                    let p_unk = if weight > 0.0 {
                        (step_unknown[t] / weight).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let map_p = map_state[t]
                        .map(|(ci, _, _)| ref_layout.hap_to_sample[candidates[ci]].0 as i64)
                        .unwrap_or(-1);
                    let mut dos_str = String::new();
                    if !long_missing[t] {
                        f_buf.fill(0.0);
                        let row = &gamma[t * n_states..(t + 1) * n_states];
                        for c in 0..k {
                            let p = row[c];
                            if p >= 0.005 {
                                let ps = ref_layout.hap_to_sample[candidates[c]].0 as usize;
                                f_buf[ps] += p;
                            }
                        }
                        for (ps, &val) in f_buf.iter().enumerate() {
                            if val >= 0.005 {
                                if !dos_str.is_empty() {
                                    dos_str.push(',');
                                }
                                use std::fmt::Write;
                                let _ = write!(dos_str, "{ps}:{val:.4}");
                            }
                        }
                    }
                    fb_trace_rows.push(format!(
                        "{target_sample}\t{target_hap}\t{chrom_idx}\t{}\t{}\t{is_miss}\t{p_unk:.6}\t{map_p}\t{dos_str}",
                        steps[t].start_bp,
                        steps[t].end_bp,
                    ));
                }
            }

            Ok(HapFbOut {
                segments,
                divergent,
                soft_entries,
                target_sample,
                step_unknown,
                step_pre_pruned,
                step_missing,
                fb_trace_rows,
            })
        })
        .collect::<Result<Vec<HapFbOut>, String>>()?;
    drop(hap_major);

    // Assemble CSC bin-major soft-posterior ChromosomeAncestryBinsSparse with exact
    // per-(bin, sample) mass conservation:
    //   kept_founder_mass + pruned_mass + unknown_mass + missing_mass == 1.0
    let n_target_samples = target_layout.n_samples;
    let mut segments = Vec::new();
    let mut divergent_segments = Vec::new();
    let mut per_step_entries: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); n_steps];
    let mut step_unknown_all = vec![0.0_f32; n_steps * n_target_samples];
    let mut step_pruned_all = vec![0.0_f32; n_steps * n_target_samples];
    let mut step_missing_all = vec![0.0_f32; n_steps * n_target_samples];
    let mut all_fb_trace_rows: Vec<String> = Vec::new();
    for h_out in per_hap_out {
        segments.extend(h_out.segments);
        divergent_segments.extend(h_out.divergent);
        for (t, s, p, d) in h_out.soft_entries {
            per_step_entries[t as usize].push((s, p, d));
        }
        let s_idx = h_out.target_sample as usize;
        for t in 0..n_steps {
            let slot = t * n_target_samples + s_idx;
            step_unknown_all[slot] += h_out.step_unknown[t];
            step_pruned_all[slot] += h_out.step_pre_pruned[t];
            step_missing_all[slot] += h_out.step_missing[t];
        }
        if fb_trace_enabled {
            all_fb_trace_rows.extend(h_out.fb_trace_rows);
        }
    }
    if let Some(path) = fb_trace_path {
        write_trace_tsv_atomic(
            &path,
            "target_sample_idx\thap\tchrom_idx\tstart_bp\tend_bp\tis_missing\tp_unknown\tmap_parent_idx\tdosages",
            &all_fb_trace_rows,
        )?;
    }

    // Coalesce duplicate `(sample, parent)` entries (e.g. diploid tracks) in parallel,
    // THEN apply `SOFT_DOSAGE_MIN_PROB` so haplotype-level probabilities are summed
    // to founder level before pruning, recording dropped mass into `extra_pruned`.
    // Retain ALL `n_steps` fixed-grid bins (including all-zero bins with zero kept
    // founder dosages) so cross-density N x K matrices and mass-conservation arrays
    // align bin-for-bin.
    let coalesced: Vec<(Vec<(u32, u32, f32)>, Vec<f32>)> = per_step_entries
        .into_par_iter()
        .map(|mut entries| {
            let mut extra_pruned = vec![0.0_f32; n_target_samples];
            if entries.is_empty() {
                return (Vec::new(), extra_pruned);
            }
            entries.sort_unstable_by_key(|&(s, p, _)| (s, p));
            let mut merged: Vec<(u32, u32, f32)> = Vec::with_capacity(entries.len());
            let mut cur_s = entries[0].0;
            let mut cur_p = entries[0].1;
            let mut cur_d = entries[0].2;
            for &(s, p, d) in &entries[1..] {
                if s == cur_s && p == cur_p {
                    cur_d += d;
                } else {
                    if cur_d >= SOFT_DOSAGE_MIN_PROB {
                        merged.push((cur_s, cur_p, cur_d));
                    } else {
                        extra_pruned[cur_s as usize] += cur_d;
                    }
                    cur_s = s;
                    cur_p = p;
                    cur_d = d;
                }
            }
            if cur_d >= SOFT_DOSAGE_MIN_PROB {
                merged.push((cur_s, cur_p, cur_d));
            } else {
                extra_pruned[cur_s as usize] += cur_d;
            }
            (merged, extra_pruned)
        })
        .collect();

    let mut bin_starts_bp = Vec::with_capacity(n_steps);
    let mut bin_ends_bp = Vec::with_capacity(n_steps);
    let mut bin_starts_cm = Vec::with_capacity(n_steps);
    let mut bin_ends_cm = Vec::with_capacity(n_steps);
    let mut bin_ptr = Vec::with_capacity(n_steps + 1);
    let mut sample_idx = Vec::new();
    let mut parent_idx = Vec::new();
    let mut dosage = Vec::new();
    let mut unknown_mass = Vec::with_capacity(n_steps * n_target_samples);
    let mut pruned_mass = Vec::with_capacity(n_steps * n_target_samples);
    let mut missing_mass = Vec::with_capacity(n_steps * n_target_samples);
    bin_ptr.push(0u64);
    for (t, (entries, extra_pruned)) in coalesced.into_iter().enumerate() {
        let st = steps[t];
        bin_starts_bp.push(st.start_bp);
        bin_ends_bp.push(st.end_bp);
        bin_starts_cm.push(st.grid_start_cm as f32);
        bin_ends_cm.push(st.grid_end_cm as f32);
        for (s, p, d) in entries {
            sample_idx.push(s);
            parent_idx.push(p);
            dosage.push(d);
        }
        bin_ptr.push(sample_idx.len() as u64);
        let base = t * n_target_samples;
        unknown_mass.extend_from_slice(&step_unknown_all[base..base + n_target_samples]);
        missing_mass.extend_from_slice(&step_missing_all[base..base + n_target_samples]);
        for s in 0..n_target_samples {
            pruned_mass.push(step_pruned_all[base + s] + extra_pruned[s]);
        }
    }

    let sparse_bins = ChromosomeAncestryBinsSparse {
        chrom_idx,
        n_target_samples,
        n_parents: ref_layout.n_samples,
        bin_starts_bp,
        bin_ends_bp,
        bin_starts_cm,
        bin_ends_cm,
        bin_ptr,
        sample_idx,
        parent_idx,
        dosage,
        unknown_mass,
        pruned_mass,
        missing_mass,
    };
    let final_divergent = if let Some(v_div) = viterbi_divergent_opt {
        v_div
    } else {
        divergent_segments
    };
    Ok((segments, final_divergent, sparse_bins))
}

pub(crate) fn build_genetic_step_ranges(
    cm_positions: &[f64],
    positions_bp: &[u64],
    step_cm: f64,
) -> Vec<(usize, usize)> {
    let n = cm_positions.len();
    if n == 0 {
        return Vec::new();
    }
    let step = if step_cm.is_finite() && step_cm > 0.0 {
        step_cm
    } else {
        0.05
    };
    // Safeguard for zero/near-zero recombination map plateaus on high-density WGS:
    // prevent tens of thousands of SNPs spanning multi-Mb plateaus from collapsing
    // into one atomic Viterbi step, while leaving <=24K panels untouched.
    const GIANT_STEP_MAX_MARKERS: usize = 2_000;
    const GIANT_STEP_MIN_SPAN_BP: u64 = 1_000_000;
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < n {
        let limit_cm = cm_positions[start] + step;
        let start_bp = positions_bp[start];
        let mut end = start + 1;
        while end < n && cm_positions[end] < limit_cm {
            if (end - start) >= GIANT_STEP_MAX_MARKERS
                && positions_bp[end].saturating_sub(start_bp) >= GIANT_STEP_MIN_SPAN_BP
            {
                break;
            }
            end += 1;
        }
        ranges.push((start, end));
        start = end;
    }
    ranges
}

/// Split genetic step marker ranges `[m_start, m_end)` at every sorted physical
/// boundary in `boundaries_bp` (`start_bp` and `end_bp + 1` of OOP active windows)
/// so every step lies strictly inside or strictly outside each OOP scope interval.
/// Also returns `raw_step_spans` mapping each original raw step to its contiguous
/// sub-step range `[sub_start, sub_end)` so `step_eff_markers_cap` scaling remains
/// invariant to boundary splitting.
fn split_step_ranges_at_bp_boundaries(
    step_ranges: &[(usize, usize)],
    positions_bp: &[u64],
    boundaries_bp: &[u64],
) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    if step_ranges.is_empty() || boundaries_bp.is_empty() {
        let spans = (0..step_ranges.len()).map(|i| (i, i + 1)).collect();
        return (step_ranges.to_vec(), spans);
    }
    let mut out = Vec::with_capacity(step_ranges.len() + boundaries_bp.len());
    let mut spans = Vec::with_capacity(step_ranges.len());
    for &(m_start, m_end) in step_ranges {
        let sub_start = out.len();
        if m_start < m_end {
            let step_lo_bp = positions_bp[m_start];
            let step_hi_bp = positions_bp[m_end - 1];
            // Find boundaries `b` with `step_lo_bp < b <= step_hi_bp`.
            let mut b_idx = boundaries_bp.partition_point(|&b| b <= step_lo_bp);
            let mut cur = m_start;
            while b_idx < boundaries_bp.len() && boundaries_bp[b_idx] <= step_hi_bp {
                let b = boundaries_bp[b_idx];
                let split_m = cur + positions_bp[cur..m_end].partition_point(|&bp| bp < b);
                if split_m > cur && split_m < m_end {
                    out.push((cur, split_m));
                    cur = split_m;
                }
                b_idx += 1;
            }
            if cur < m_end {
                out.push((cur, m_end));
            }
        }
        spans.push((sub_start, out.len()));
    }
    (out, spans)
}

/// Compress all ancestry segments on a chromosome into the exact population-wide
/// Union-of-Breakpoints sparse dosage matrix (bin-major CSC-like layout) using
/// lock-free block-partitioned parallel sort-and-coalesce on the active Rayon pool.
pub fn build_union_breakpoint_sparse_matrix(
    chrom_idx: u16,
    target_layout: &SampleHaplotypeLayout,
    n_parents: usize,
    segments: &[AncestrySegment],
) -> ChromosomeAncestryBinsSparse {
    build_union_breakpoint_sparse_matrix_cancellable(
        chrom_idx,
        target_layout,
        n_parents,
        segments,
        None,
    )
    .unwrap_or_default()
}

/// Cancellable variant of `build_union_breakpoint_sparse_matrix`.
pub fn build_union_breakpoint_sparse_matrix_cancellable(
    chrom_idx: u16,
    target_layout: &SampleHaplotypeLayout,
    n_parents: usize,
    segments: &[AncestrySegment],
    cancelled: Option<&AtomicBool>,
) -> Result<ChromosomeAncestryBinsSparse, String> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    if segments.is_empty() || target_layout.n_samples == 0 || n_parents == 0 {
        return Ok(ChromosomeAncestryBinsSparse {
            chrom_idx,
            n_target_samples: target_layout.n_samples,
            n_parents,
            ..ChromosomeAncestryBinsSparse::default()
        });
    }

    // Collect unique sorted breakpoint coordinates `(bp, cm)` in parallel.
    // Because adjacent segments share `left.end_bp + 1 == right.start_bp`,
    // recombination boundaries deduplicate to a single breakpoint with zero empty bins.
    let mut bp_to_cm: Vec<(u64, f32)> = Vec::with_capacity(segments.len() * 2);
    for seg in segments {
        bp_to_cm.push((seg.start_bp, seg.start_cm));
        bp_to_cm.push((seg.end_bp.saturating_add(1), seg.end_cm));
    }
    bp_to_cm.par_sort_by_key(|&(bp, _)| bp);
    bp_to_cm.dedup_by_key(|(bp, _)| *bp);
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    if bp_to_cm.len() < 2 {
        return Ok(ChromosomeAncestryBinsSparse {
            chrom_idx,
            n_target_samples: target_layout.n_samples,
            n_parents,
            ..ChromosomeAncestryBinsSparse::default()
        });
    }

    let n_bins = bp_to_cm.len() - 1;

    // Parallel binary-search mapping of every segment onto `[b_start, b_end)`.
    let seg_ranges: Vec<(u32, u32, u32, u32, f32)> = segments
        .par_iter()
        .filter_map(|seg| {
            let b_start = bp_to_cm
                .binary_search_by_key(&seg.start_bp, |&(bp, _)| bp)
                .unwrap_or(0);
            let b_end = bp_to_cm
                .binary_search_by_key(&seg.end_bp.saturating_add(1), |&(bp, _)| bp)
                .unwrap_or(n_bins)
                .min(n_bins);
            if b_start >= b_end {
                return None;
            }
            let weight = if target_layout.is_inbred[seg.target_sample as usize] {
                1.0f32
            } else {
                0.5f32
            };
            Some((
                b_start as u32,
                b_end as u32,
                seg.target_sample,
                seg.parent_sample,
                weight,
            ))
        })
        .collect();

    // Partition bins into disjoint contiguous blocks so each Rayon worker builds
    // its bins independently with cache-local Vec sort+coalesce (zero HashMaps).
    const BIN_BLOCK: usize = 256;
    let n_blocks = n_bins.div_ceil(BIN_BLOCK);
    let mut block_counts = vec![0usize; n_blocks];
    for &(b_start, b_end, _, _, _) in &seg_ranges {
        let blk0 = (b_start as usize) / BIN_BLOCK;
        let blk1 = ((b_end as usize) - 1) / BIN_BLOCK;
        for c in &mut block_counts[blk0..=blk1] {
            *c += 1;
        }
    }
    let mut block_ptr = Vec::with_capacity(n_blocks + 1);
    let mut total_refs = 0usize;
    block_ptr.push(0usize);
    for &c in &block_counts {
        total_refs += c;
        block_ptr.push(total_refs);
    }
    let mut block_write = block_ptr[..n_blocks].to_vec();
    let mut block_segs = vec![0u32; total_refs];
    for (seg_idx, &(b_start, b_end, _, _, _)) in seg_ranges.iter().enumerate() {
        let blk0 = (b_start as usize) / BIN_BLOCK;
        let blk1 = ((b_end as usize) - 1) / BIN_BLOCK;
        let seg_u32 = seg_idx as u32;
        for blk in blk0..=blk1 {
            let pos = block_write[blk];
            block_segs[pos] = seg_u32;
            block_write[blk] = pos + 1;
        }
    }
    drop(block_counts);
    drop(block_write);

    struct BlockOut {
        starts_bp: Vec<u64>,
        ends_bp: Vec<u64>,
        starts_cm: Vec<f32>,
        ends_cm: Vec<f32>,
        bin_lens: Vec<u32>,
        sample_idx: Vec<u32>,
        parent_idx: Vec<u32>,
        dosage: Vec<f32>,
    }

    let block_outputs: Vec<BlockOut> = (0..n_blocks)
        .into_par_iter()
        .map(|blk| -> Result<BlockOut, String> {
            if is_cancelled(cancelled) {
                return Err("Interrupted".to_owned());
            }
            let b0 = blk * BIN_BLOCK;
            let b1 = (b0 + BIN_BLOCK).min(n_bins);
            let local_n = b1 - b0;
            let slice = &block_segs[block_ptr[blk]..block_ptr[blk + 1]];
            let mut local_bins: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); local_n];
            for &seg_idx in slice {
                let (b_start, b_end, s, p, w) = seg_ranges[seg_idx as usize];
                let lo = (b_start as usize).max(b0);
                let hi = (b_end as usize).min(b1);
                for b in lo..hi {
                    local_bins[b - b0].push((s, p, w));
                }
            }

            let mut out = BlockOut {
                starts_bp: Vec::with_capacity(local_n),
                ends_bp: Vec::with_capacity(local_n),
                starts_cm: Vec::with_capacity(local_n),
                ends_cm: Vec::with_capacity(local_n),
                bin_lens: Vec::with_capacity(local_n),
                sample_idx: Vec::new(),
                parent_idx: Vec::new(),
                dosage: Vec::new(),
            };
            for (offset, mut entries) in local_bins.into_iter().enumerate() {
                if entries.is_empty() {
                    continue;
                }
                entries.sort_unstable_by_key(|&(s, p, _)| (s, p));
                let b = b0 + offset;
                out.starts_bp.push(bp_to_cm[b].0);
                out.ends_bp.push(bp_to_cm[b + 1].0.saturating_sub(1));
                out.starts_cm.push(bp_to_cm[b].1);
                out.ends_cm.push(bp_to_cm[b + 1].1);

                let before = out.sample_idx.len();
                let mut cur_s = entries[0].0;
                let mut cur_p = entries[0].1;
                let mut cur_d = entries[0].2;
                for &(s, p, w) in &entries[1..] {
                    if s == cur_s && p == cur_p {
                        cur_d += w;
                    } else {
                        out.sample_idx.push(cur_s);
                        out.parent_idx.push(cur_p);
                        out.dosage.push(cur_d);
                        cur_s = s;
                        cur_p = p;
                        cur_d = w;
                    }
                }
                out.sample_idx.push(cur_s);
                out.parent_idx.push(cur_p);
                out.dosage.push(cur_d);
                out.bin_lens.push((out.sample_idx.len() - before) as u32);
            }
            Ok(out)
        })
        .collect::<Result<Vec<BlockOut>, String>>()?;

    let total_bins: usize = block_outputs.iter().map(|b| b.starts_bp.len()).sum();
    let total_nnz: usize = block_outputs.iter().map(|b| b.sample_idx.len()).sum();
    let mut out_bin_starts_bp = Vec::with_capacity(total_bins);
    let mut out_bin_ends_bp = Vec::with_capacity(total_bins);
    let mut out_bin_starts_cm = Vec::with_capacity(total_bins);
    let mut out_bin_ends_cm = Vec::with_capacity(total_bins);
    let mut bin_ptr = Vec::with_capacity(total_bins + 1);
    let mut sample_idx = Vec::with_capacity(total_nnz);
    let mut parent_idx = Vec::with_capacity(total_nnz);
    let mut dosage = Vec::with_capacity(total_nnz);
    bin_ptr.push(0u64);
    for blk in block_outputs {
        out_bin_starts_bp.extend(blk.starts_bp);
        out_bin_ends_bp.extend(blk.ends_bp);
        out_bin_starts_cm.extend(blk.starts_cm);
        out_bin_ends_cm.extend(blk.ends_cm);
        sample_idx.extend(blk.sample_idx);
        parent_idx.extend(blk.parent_idx);
        dosage.extend(blk.dosage);
        let mut cursor = *bin_ptr.last().unwrap_or(&0);
        for len in blk.bin_lens {
            cursor += len as u64;
            bin_ptr.push(cursor);
        }
    }

    Ok(ChromosomeAncestryBinsSparse {
        chrom_idx,
        n_target_samples: target_layout.n_samples,
        n_parents,
        bin_starts_bp: out_bin_starts_bp,
        bin_ends_bp: out_bin_ends_bp,
        bin_starts_cm: out_bin_starts_cm,
        bin_ends_cm: out_bin_ends_cm,
        bin_ptr,
        sample_idx,
        parent_idx,
        dosage,
        unknown_mass: Vec::new(),
        pruned_mass: Vec::new(),
        missing_mass: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::paint_chromosome_ancestry;
    use crate::haploid::phasing::SampleHaplotypeLayout;
    use crate::haploid::types::{BitHaplotypeMatrix, HaploidIbdConfig};

    #[test]
    fn multi_parent_ancestry_recovers_dh_recombination_breakpoint_and_sparse_bins() {
        // 4 inbred maize parents + 2 DH progeny:
        //   DH 0: parent 0 on [0, 150), parent 2 on [150, 300)
        //   DH 1: parent 1 on [0, 300)
        let n_markers = 300;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 4]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 2]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let p0 = ((m * 3 + 1) % 2) as u8;
            let p1 = ((m * 5 + 2) % 3 == 0) as u8;
            let p2 = ((m * 7 + 4) % 2) as u8;
            let p3 = ((m * 11 + 1) % 5 < 2) as u8;
            joint.set_allele(m, 0, Some(p0));
            joint.set_allele(m, 1, Some(p1));
            joint.set_allele(m, 2, Some(p2));
            joint.set_allele(m, 3, Some(p3));

            let dh0 = if m < 150 { p0 } else { p2 };
            let dh1 = p1;
            joint.set_allele(m, 4, Some(dh0));
            joint.set_allele(m, 5, Some(dh1));
        }

        let cfg = HaploidIbdConfig {
            ancestry_step_cm: 0.25,
            ancestry_switch_penalty: 8.0,
            ..HaploidIbdConfig::default()
        };
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);

        let dh0_segs: Vec<_> = segs.iter().filter(|s| s.target_sample == 0).collect();
        let dh1_segs: Vec<_> = segs.iter().filter(|s| s.target_sample == 1).collect();
        assert_eq!(dh0_segs.len(), 2, "DH 0 should have 2 ancestry blocks");
        assert_eq!(dh0_segs[0].parent_sample, 0);
        assert_eq!(dh0_segs[1].parent_sample, 2);
        assert_eq!(dh0_segs[0].end_bp + 1, dh0_segs[1].start_bp);
        assert_eq!(dh1_segs.len(), 1, "DH 1 should have 1 ancestry block");
        assert_eq!(dh1_segs[0].parent_sample, 1);

        // Union of breakpoints across DH0 (1 shared boundary) + DH1 (0 breakpoints) = 2 bins.
        assert_eq!(bins.bin_starts_bp.len(), 2);
        assert_eq!(bins.dosage.len(), 4); // 2 samples x 2 bins
        assert!(bins.dosage.iter().all(|&d| (d - 1.0).abs() < 1e-6));
    }

    #[test]
    fn all_missing_target_leaves_ancestry_unassigned_with_zero_dosage() {
        let n_markers = 150;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 3]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 1]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();
        for m in 0..n_markers {
            joint.set_allele(m, 0, Some((m % 2) as u8));
            joint.set_allele(m, 1, Some(((m + 1) % 2) as u8));
            joint.set_allele(m, 2, Some(((m / 2) % 2) as u8));
            joint.set_allele(m, 3, None); // all-missing target
        }
        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert!(
            segs.is_empty(),
            "all-missing target must produce 0 ancestry segments"
        );
        assert!(
            bins.dosage.is_empty(),
            "all-missing target must produce 0 sparse dosages"
        );
    }

    #[test]
    fn zero_evidence_parent_cannot_beat_mismatched_parent_for_ancestry_dosage() {
        // Parent 0 is all-missing (0 comparable sites), Parent 1 mismatches target
        // at all 40 markers. Parent 0 must NEVER be emitted with dosage=1.0.
        let n_markers = 40;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();
        for m in 0..n_markers {
            joint.set_allele(m, 0, None); // all-missing parent 0
            joint.set_allele(m, 1, Some(1)); // parent 1 mismatches target everywhere
            joint.set_allele(m, 2, Some(0)); // target
        }
        let cfg = HaploidIbdConfig {
            ancestry_step_cm: 0.25,
            ..HaploidIbdConfig::default()
        };
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert!(
            segs.is_empty(),
            "zero-evidence parent must not produce ancestry segments, got {segs:?}"
        );
        assert!(bins.dosage.is_empty());
    }

    #[test]
    fn internal_missing_gap_breaks_ancestry_segment_with_zero_gap_dosage() {
        // Target matches Parent 0 on [0..40) and [60..100), with 20 consecutive
        // all-missing markers on [40..60). Must break into 2 segments and leave
        // the missing gap uncalled.
        let n_markers = 100;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();
        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            joint.set_allele(m, 0, Some(p0));
            joint.set_allele(m, 1, Some(p1));
            if (40..60).contains(&m) {
                joint.set_allele(m, 2, None);
            } else {
                joint.set_allele(m, 2, Some(p0));
            }
        }
        let cfg = HaploidIbdConfig {
            ancestry_step_cm: 0.25,
            ..HaploidIbdConfig::default()
        };
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "20-marker missing gap must break segment into 2"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 0);
        assert_eq!(segs[0].end_bp, pos[39]);
        assert_eq!(segs[1].start_bp, pos[60]);
        assert_eq!(segs[0].n_markers, 40);
        assert_eq!(segs[1].n_markers, 40);
        // Gap [pos[40]..pos[59]] must not appear in called sparse bins.
        assert_eq!(bins.bin_starts_bp.len(), 2);
        assert_eq!(bins.bin_ends_bp[0], pos[39]);
        assert_eq!(bins.bin_starts_bp[1], pos[60]);
    }

    #[test]
    fn missing_parent_cannot_suppress_observed_ancestry_in_second_half() {
        // [0..20): Parent 0 matches 20/20, Parent 1 is all-missing.
        // [20..40): Parent 0 is all-missing, Parent 1 matches 20/20.
        // Default switch_penalty (12.0) exceeds 20 * 0.25 = 5.0, yet BOTH halves
        // must be recovered because a missing parent cannot hold the Viterbi path.
        let n_markers = 40;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();
        for m in 0..n_markers {
            let a = (m % 2) as u8;
            if m < 20 {
                joint.set_allele(m, 0, Some(a));
                joint.set_allele(m, 1, None);
            } else {
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, Some(a));
            }
            joint.set_allele(m, 2, Some(a));
        }
        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "both observed halves must be recovered, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].n_markers, 20);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[1].n_markers, 20);
        assert_eq!(bins.bin_starts_bp.len(), 2);
    }

    #[test]
    fn diploid_parent_haplotype_switch_splits_ancestry_segments_by_track() {
        // Single diploid parent (hap0 & hap1 complementary); target matches
        // hap0 on [0..20) and hap1 on [20..40). Must emit 2 segments recording
        // parent_hap=0 (20 markers) and parent_hap=1 (20 markers).
        let n_markers = 40;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![false]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();
        for m in 0..n_markers {
            let h0 = (m % 2) as u8;
            let h1 = 1 - h0;
            joint.set_allele(m, 0, Some(h0));
            joint.set_allele(m, 1, Some(h1));
            joint.set_allele(m, 2, Some(if m < 20 { h0 } else { h1 }));
        }
        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "intra-parent track switch must split segment"
        );
        assert_eq!(
            (segs[0].parent_sample, segs[0].parent_hap, segs[0].n_markers),
            (0, 0, 20)
        );
        assert_eq!(
            (segs[1].parent_sample, segs[1].parent_hap, segs[1].n_markers),
            (0, 1, 20)
        );
        assert_eq!(segs[0].end_bp + 1, segs[1].start_bp);
        assert_eq!(bins.bin_starts_bp.len(), 2);
        assert!(bins.dosage.iter().all(|&d| (d - 1.0).abs() < 1e-6));
    }

    #[test]
    fn zero_seed_short_region_with_more_than_top_donors_finds_last_parent() {
        // 65 inbred reference parents (> default ancestry_top_donors=64), 40 markers
        // spanning 0.39 cM (< min_seed_cm * 0.5 = 0.5 cM -> 0 PBWT seeds).
        // Only parent #64 (the 65th parent) matches the target; candidate selection
        // must be order-independent and recover parent #64 across all 40 markers.
        let n_parents = 65usize;
        let n_markers = 40usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.01).collect(); // 0.39 cM total

        for m in 0..n_markers {
            let target_allele = (m % 2) as u8;
            for p in 0..(n_parents - 1) {
                joint.set_allele(m, p, Some(1 - target_allele));
            }
            joint.set_allele(m, n_parents - 1, Some(target_allele));
            joint.set_allele(m, n_parents, Some(target_allele));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "65th parent must be recovered despite 0 PBWT seeds, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, (n_parents - 1) as u32);
        assert_eq!(segs[0].n_markers, n_markers as u32);
        assert_eq!(bins.bin_starts_bp.len(), 1);
    }

    #[test]
    fn haplotype_major_popcnt_matches_marker_major_across_all_ranges() {
        let n_haps = 131usize; // non-multiple of 64
        let n_markers = 263usize; // non-multiple of 64
        let mut matrix = BitHaplotypeMatrix::new(n_haps, n_markers);
        for m in 0..n_markers {
            for h in 0..n_haps {
                let v = match (m * 17 + h * 31) % 11 {
                    0 => None,
                    1..=5 => Some(0),
                    _ => Some(1),
                };
                matrix.set_allele(m, h, v);
            }
        }
        let hap_major = super::HaplotypeMajorBits::from_matrix(&matrix, None).unwrap();
        let ranges = [
            (0, 1),
            (0, 64),
            (0, 65),
            (13, 47),
            (60, 70),
            (63, 193),
            (128, 263),
            (0, n_markers),
        ];
        for &(s, e) in &ranges {
            for (ha, hb) in [(0, 1), (0, 63), (63, 64), (64, 130), (129, 130)] {
                assert_eq!(
                    hap_major.count_mismatches(ha, hb, s, e),
                    matrix.count_mismatches(ha, hb, s, e),
                    "mismatch for haps ({ha}, {hb}) range [{s}, {e})"
                );
            }
        }
    }

    #[test]
    fn high_density_local_error_burst_does_not_fragment_or_drop_to_uncalled() {
        // High-density WGS scenario: 2,000 markers over 1.0 cM (100 markers per 0.05 cM step).
        // Target matches P0 on [0..1000) and P1 on [1000..2000), with a 25-marker local
        // imputation error burst (25% mismatch in step 5, markers 500..525) flipped to P1.
        // With opt-in step cap (`ancestry_step_max_markers = 8`), the burst must neither
        // trigger a spurious switch nor drop to `Uncalled`, recovering 2 contiguous segments.
        let n_markers = 2_000usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 500).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.0005).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            joint.set_allele(m, 0, Some(p0));
            joint.set_allele(m, 1, Some(p1));
            let tgt = if m < 1_000 {
                if (500..525).contains(&m) {
                    p1
                } else {
                    p0
                }
            } else {
                p1
            };
            joint.set_allele(m, 2, Some(tgt));
        }

        let cfg = HaploidIbdConfig {
            ancestry_step_max_markers: 8,
            ..HaploidIbdConfig::default()
        };
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "opt-in step cap must prevent 25-SNP error burst from fragmenting, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[0].end_bp + 1, segs[1].start_bp);
        assert_eq!(bins.bin_starts_bp.len(), 2);
    }

    #[test]
    fn default_unscaled_ancestry_recovers_short_single_step_segment() {
        // Default `ancestry_step_max_markers == 16` for LD-calibrated WGS; explicit
        // `ancestry_step_max_markers = 0` disables step scaling so a true 0.05 cM
        // (100-SNP) single-step segment from P1 embedded inside P0 is recovered.
        let n_markers = 2_000usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 500).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.0005).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            joint.set_allele(m, 0, Some(p0));
            joint.set_allele(m, 1, Some(p1));
            let tgt = if (500..600).contains(&m) { p1 } else { p0 };
            joint.set_allele(m, 2, Some(tgt));
        }

        assert_eq!(HaploidIbdConfig::default().ancestry_step_max_markers, 16);
        let cfg = HaploidIbdConfig {
            ancestry_step_max_markers: 0,
            ..HaploidIbdConfig::default()
        };
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            3,
            "default unscaled decoding must recover true 0.05 cM short segment, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[1].n_markers, 100);
        assert_eq!(segs[2].parent_sample, 0);
    }

    #[test]
    fn shared_step_scale_prevents_low_coverage_decoy_from_beating_full_parent() {
        // High-density step (100 markers per 0.05 cM) with opt-in `ancestry_step_max_markers = 8`.
        // P0 is the true full-coverage parent with 1% genotyping error (99/100 match per step).
        // P1 is a low-coverage decoy observed at only 8% of sites (8/100), matching all 8 sites.
        // Step-wide shared scaling must preserve raw candidate ranking and choose P0 everywhere.
        let n_markers = 1_000usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 500).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.0005).collect();

        for m in 0..n_markers {
            let a = (m % 2) as u8;
            joint.set_allele(m, 0, Some(a));
            if (m % 100) < 8 {
                joint.set_allele(m, 1, Some(a));
            } else {
                joint.set_allele(m, 1, None);
            }
            // 1% genotyping error on target at offset 50 of each 100-SNP step
            let tgt = if (m % 100) == 50 { 1 - a } else { a };
            joint.set_allele(m, 2, Some(tgt));
        }

        let cfg = HaploidIbdConfig {
            ancestry_step_max_markers: 8,
            ..HaploidIbdConfig::default()
        };
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "shared step scaling must keep full-coverage true parent P0 over 8% decoy P1, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].n_markers, n_markers as u32);
    }

    #[test]
    fn scattered_missingness_bridges_parent_without_free_switch() {
        // 200 markers at 0.05 cM/marker (1 marker per step under default ancestry_step_cm).
        // True parent is P0 everywhere; 1/3 of target calls are missing, and a single
        // genotyping error immediately after a missing step matches P1. Viterbi must
        // bridge scattered missing steps with neutral 0.0 emission and preserve
        // switch_penalty, emitting a single contiguous P0 segment.
        let n_markers = 200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            joint.set_allele(m, 0, Some(p0));
            joint.set_allele(m, 1, Some(p1));
            let tgt = if m % 3 == 0 {
                None
            } else if m == 91 {
                Some(p1)
            } else {
                Some(p0)
            };
            joint.set_allele(m, 2, tgt);
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "scattered missingness must bridge P0 without spurious gaps/switches, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].start_bp, pos[0]);
        assert_eq!(segs[0].end_bp, pos[n_markers - 1]);
        assert_eq!(bins.bin_starts_bp.len(), 1);
    }

    #[test]
    fn chosen_parent_missing_gap_recovers_supported_alt_parent_in_p0_p1_p0() {
        // P0-P1-P0 where target is completely observed, P0 is all-missing in the
        // middle (8 or 15 markers), and P1 matches 100% in the middle. Both cases
        // must recover P1 rather than filling P0 or outputting Uncalled.
        for mid_len in [8usize, 15usize] {
            let left_len = 40usize;
            let right_len = 40usize;
            let n_markers = left_len + mid_len + right_len;
            let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
            let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
            let mut joint =
                BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
            let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
            let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

            for m in 0..n_markers {
                let p0 = (m % 2) as u8;
                let p1 = 1 - p0;
                if m >= left_len && m < left_len + mid_len {
                    joint.set_allele(m, 0, None);
                    joint.set_allele(m, 1, Some(p1));
                    joint.set_allele(m, 2, Some(p1));
                } else {
                    joint.set_allele(m, 0, Some(p0));
                    joint.set_allele(m, 1, Some(p1));
                    joint.set_allele(m, 2, Some(p0));
                }
            }

            let cfg = HaploidIbdConfig::default();
            let (segs, bins) =
                paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
            assert_eq!(
                segs.len(),
                3,
                "mid_len={mid_len}: expected P0-P1-P0 (3 segments), got {segs:?}"
            );
            assert_eq!(segs[0].parent_sample, 0);
            assert_eq!(segs[1].parent_sample, 1);
            assert_eq!(segs[1].n_markers, mid_len as u32);
            assert_eq!(segs[2].parent_sample, 0);
            assert_eq!(bins.bin_starts_bp.len(), 3);
        }
    }

    #[test]
    fn alt_parent_recovery_does_not_overwrite_adjacent_long_missing_gap() {
        // 40 markers P0, then 20 markers where P0 is all-missing: first 4 markers
        // match P1, remaining 16 markers (>= 10 markers & >= 0.5 cM) have zero
        // observations for all parents, then 40 markers P0. Must emit P0, P1 (4
        // markers), Uncalled gap [44..60), and P0.
        let n_markers = 100usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.1).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            if (40..44).contains(&m) {
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p1));
            } else if (44..60).contains(&m) {
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, None);
                joint.set_allele(m, 2, None);
            } else {
                joint.set_allele(m, 0, Some(p0));
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            3,
            "expected [P0, P1, P0] with Uncalled gap, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[1].n_markers, 4);
        assert_eq!(segs[1].end_bp, pos[43]);
        assert_eq!(segs[2].parent_sample, 0);
        assert_eq!(segs[2].start_bp, pos[60]);
        assert_eq!(bins.bin_starts_bp.len(), 3);
    }

    #[test]
    fn alt_parent_selection_filters_by_min_markers_before_picking_best_score() {
        // P0-mid-P0 with 3 parents (P0, P1, P2): on the 8-marker middle where P0
        // is all-missing, P1 has 8 comparable markers (7 match, 1 mismatch -> score
        // ~0.4 > 0, qualified), while P2 has only 3 matching markers (score ~2.1 > 0.4,
        // unqualified). Must select P1 rather than letting P2 shadow it.
        let n_markers = 88usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 3]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            if (40..48).contains(&m) {
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, Some(if m == 47 { 1 - p1 } else { p1 }));
                joint.set_allele(m, 2, if m < 43 { Some(p1) } else { None });
                joint.set_allele(m, 3, Some(p1));
            } else {
                joint.set_allele(m, 0, Some(p0));
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p1));
                joint.set_allele(m, 3, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(segs.len(), 3, "expected [P0, P1, P0], got {segs:?}");
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[1].n_markers, 8);
        assert_eq!(segs[2].parent_sample, 0);
        assert_eq!(bins.bin_starts_bp.len(), 3);
    }

    #[test]
    fn chosen_parent_missing_gap_recovers_multiple_sequential_alt_parents() {
        // P0-[15 P1 + 14 P2]-P0: 29-marker gap where target is complete, P0 is
        // all-missing, P1 matches the first 15 markers (P2 missing), and P2
        // matches the last 14 markers (P1 missing). Must emit 4 segments:
        // [P0, P1(15), P2(14), P0] rather than blanking the P2 tail to Uncalled.
        let left_len = 40usize;
        let p1_len = 15usize;
        let p2_len = 14usize;
        let right_len = 40usize;
        let n_markers = left_len + p1_len + p2_len + right_len;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 3]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            let p2 = ((m / 2) % 2) as u8;
            if m >= left_len && m < left_len + p1_len {
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, None);
                joint.set_allele(m, 3, Some(p1));
            } else if m >= left_len + p1_len && m < left_len + p1_len + p2_len {
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, None);
                joint.set_allele(m, 2, Some(p2));
                joint.set_allele(m, 3, Some(p2));
            } else {
                joint.set_allele(m, 0, Some(p0));
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p2));
                joint.set_allele(m, 3, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            4,
            "expected [P0, P1, P2, P0] (4 segments), got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[1].n_markers, p1_len as u32);
        assert_eq!(segs[2].parent_sample, 2);
        assert_eq!(segs[2].n_markers, p2_len as u32);
        assert_eq!(segs[3].parent_sample, 0);
        assert_eq!(bins.bin_starts_bp.len(), 4);
    }

    #[test]
    fn alt_parent_recovery_re_evaluates_contradicted_tail_for_overlapping_parent() {
        // 36-marker gap where P0 is all-missing: P1 matches the first 32 markers
        // and mismatches the last 4 markers, while P2 matches the last 4 markers.
        // P1's higher overall score must not overwrite its locally contradicted tail;
        // output must recover 4 segments: [P0, P1(32), P2(4), P0].
        let left_len = 40usize;
        let p1_len = 32usize;
        let p2_len = 4usize;
        let right_len = 40usize;
        let n_markers = left_len + p1_len + p2_len + right_len;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 3]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            if m >= left_len && m < left_len + p1_len {
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, None);
                joint.set_allele(m, 3, Some(p1));
            } else if m >= left_len + p1_len && m < left_len + p1_len + p2_len {
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(1 - p1));
                joint.set_allele(m, 3, Some(1 - p1));
            } else {
                joint.set_allele(m, 0, Some(p0));
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p1));
                joint.set_allele(m, 3, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            4,
            "expected [P0, P1(32), P2(4), P0] (4 segments), got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[1].n_markers, p1_len as u32);
        assert_eq!(segs[2].parent_sample, 2);
        assert_eq!(segs[2].n_markers, p2_len as u32);
        assert_eq!(segs[3].parent_sample, 0);
        assert_eq!(bins.bin_starts_bp.len(), 4);
    }

    #[test]
    fn asymmetric_founder_missingness_does_not_let_low_missing_parent_swallow_true_founder() {
        // 4 founders over 400 markers: P0 is the true founder across the entire
        // chromosome with 50% missingness (0% mismatch on observed sites), while
        // P1/P2/P3 have 0% missingness and share 95% IBS with P0 (1 mismatch
        // every 20 markers). Call-rate-normalized emissions must recover P0
        // across the whole chromosome rather than letting 0%-missing P1 swallow it.
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 4]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let true_a = (m % 2) as u8;
            // P0: 50% missing, 0% mismatch
            joint.set_allele(m, 0, if m % 2 == 0 { Some(true_a) } else { None });
            // P1..P3: 0% missing, 95% IBS with P0 (mismatch every 20 markers at distinct phases)
            for p in 1..4usize {
                let mis = (m + p * 7) % 20 == 0;
                joint.set_allele(m, p, Some(if mis { 1 - true_a } else { true_a }));
            }
            joint.set_allele(m, 4, Some(true_a));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "50%-missing true founder P0 must not be swallowed by 0%-missing 95%-IBS founders, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].start_bp, pos[0]);
        assert_eq!(segs[0].end_bp, pos[n_markers - 1]);
        assert_eq!(bins.bin_starts_bp.len(), 1);
    }

    #[test]
    fn local_matching_decoy_missing_elsewhere_cannot_intrude_into_full_parent() {
        // P0 matches all 400 markers. Decoy P1 is missing on 360 markers and
        // observed only on the middle 40 markers where it is identical to P0.
        // Missingness elsewhere must never give P1 a local score advantage over P0.
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let a = (m % 2) as u8;
            joint.set_allele(m, 0, Some(a));
            joint.set_allele(
                m,
                1,
                if (180..220).contains(&m) {
                    Some(a)
                } else {
                    None
                },
            );
            joint.set_allele(m, 2, Some(a));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "decoy missing elsewhere must not intrude into full-coverage matching P0, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].n_markers, n_markers as u32);
        assert_eq!(bins.bin_starts_bp.len(), 1);
    }

    #[test]
    fn two_marker_p0_missing_gap_does_not_insert_spurious_p1_segment() {
        // P0 matches everywhere except a 2-marker missing gap in the middle where
        // P1 happens to match both markers. Raw comparable floor (>= 4) must keep
        // P0 bridged rather than inserting a 2-marker P1 segment.
        let n_markers = 82usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            if (40..42).contains(&m) {
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p1));
            } else {
                joint.set_allele(m, 0, Some(p0));
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "2-marker P0 missing gap must stay bridged as P0, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(bins.bin_starts_bp.len(), 1);
    }

    #[test]
    fn dp_switch_requiring_missing_credit_below_raw_floor_does_not_insert_spurious_island() {
        // 400 markers where P0 is the true parent everywhere except 5 consecutive
        // target genotyping errors on [198..203). P1 mismatches P0 outside the burst,
        // matches the target on only 1 of the 5 burst markers (m=200), and is missing
        // on the other 4 burst markers. DP missingness credit (+2.9 vs P0 -22.5) must
        // not bypass the 4-marker raw comparable floor to insert a 1-marker P1 island.
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            joint.set_allele(m, 0, Some(p0));
            if (198..203).contains(&m) {
                joint.set_allele(m, 1, if m == 200 { Some(p1) } else { None });
                joint.set_allele(m, 2, Some(p1));
            } else {
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "1-marker P1 relying on missingness credit must not insert a spurious island, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].start_bp, pos[0]);
        assert_eq!(segs[0].end_bp, pos[n_markers - 1]);
        assert_eq!(bins.bin_starts_bp.len(), 1);
    }

    #[test]
    fn short_true_segment_standing_without_missing_credit_is_preserved() {
        // 400 markers where P0 matches everywhere except 5 consecutive markers
        // [198..203) where P0 mismatches all 5 (raw -22.5). True P1 matches 3 of
        // the 5 markers (raw +2.1) and is missing on 2. Even without missingness
        // credit, P1 beats P0 by 24.6 > 2 * switch_penalty (24.0), so P1 must be
        // preserved as [P0, P1(3), P0].
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        // Strictly > default ancestry_step_cm (0.05) so every marker is its own step.
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.06).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            joint.set_allele(m, 0, Some(p0));
            if (198..203).contains(&m) {
                let p1_obs = m == 198 || m == 200 || m == 202;
                joint.set_allele(m, 1, if p1_obs { Some(p1) } else { None });
                joint.set_allele(m, 2, Some(p1));
            } else {
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            3,
            "3-match/2-miss P1 standing on uncompensated score must be preserved, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[1].n_markers, 3);
        assert_eq!(segs[2].parent_sample, 0);
        assert_eq!(bins.bin_starts_bp.len(), 3);
    }

    #[test]
    fn mismatched_single_marker_alt_loses_to_uncalled_in_same_parent_flank() {
        // 400 markers where P0 matches everywhere except 10 consecutive markers
        // [195..205) where P0 mismatches all 10 (raw -45.0). P1 has only 1 observed
        // marker in the burst (m=200), which ALSO mismatches (raw -4.5), and is
        // missing on the other 9 (compensated DP score = -4.5 + 9 * 0.55 = +0.45 > 0,
        // so DP enters P1). Uncompensated: Uncalled (-24.0) beats both P1 (-28.5)
        // and P0 (-45.0), so the burst must be left Uncalled ([P0, P0]).
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.06).collect();

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            joint.set_allele(m, 0, Some(p0));
            if (195..205).contains(&m) {
                joint.set_allele(m, 1, if m == 200 { Some(p0) } else { None });
                joint.set_allele(m, 2, Some(p1));
            } else {
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, 2, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "mismatched 1-marker P1 must lose to Uncalled (-24 vs -28.5), got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].end_bp, pos[194]);
        assert_eq!(segs[1].parent_sample, 0);
        assert_eq!(segs[1].start_bp, pos[205]);
        assert_eq!(bins.bin_starts_bp.len(), 2);
    }

    #[test]
    fn out_of_panel_hidden_founder_is_rejected_to_uncalled_under_frequency_model() {
        // 12-founder reference panel (>= FREQ_MODEL_MIN_REF_HAPS) with skewed
        // allele frequencies (2/12 carry minor allele 1, 10/12 carry major allele 0).
        // Target is an out-of-panel hidden founder sharing exact 542/600 = 90.33% IBS
        // with P0 (all 0s; 58 mismatches on target minor-allele sites). Under the old
        // flat +0.7/-4.5 model, P0 scored +118.4 and forced a full-chromosome mis-call;
        // under the frequency-aware model, P0 scores ~-151.5 and is rejected to Uncalled.
        let n_parents = 12usize;
        let n_markers = 600usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            // P0 carries major allele 0 everywhere; 2 distinct founders in 1..12
            // carry minor allele 1 at every site (af1 ≈ 17%, af0 ≈ 83%).
            let minor_a = 1 + (m % (n_parents - 1));
            let minor_b = 1 + ((m + 5) % (n_parents - 1));
            joint.set_allele(m, 0, Some(0));
            for p in 1..n_parents {
                let allele = if p == minor_a || p == minor_b {
                    1u8
                } else {
                    0u8
                };
                joint.set_allele(m, p, Some(allele));
            }
            // Hidden founder carries minor allele 1 at 58 sites (542/600 = 90.33% IBS with P0).
            let tgt = if m % 10 == 0 && m < 580 { 1u8 } else { 0u8 };
            joint.set_allele(m, n_parents, Some(tgt));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert!(
            segs.is_empty(),
            "out-of-panel founder with 90.33% IBS on skewed-MAF sites must be rejected to Uncalled, got {segs:?}"
        );
        assert!(bins.dosage.is_empty());
    }

    #[test]
    fn adding_all_missing_sixth_founder_preserves_five_founder_ancestry() {
        // 5 observed founders where P0 matches target with 12% mismatch (24/200):
        // under the legacy flat +0.7/-4.5 model, P0 scores +15.2 and is called.
        // Adding a 6th all-missing founder raises n_ref_haps to 6 (>= FREQ_MODEL_MIN_REF_HAPS),
        // but every site still has obs_ref = 5 < 6 and must fall back to the exact
        // legacy +0.7/-4.5 model, producing identical segments instead of Uncalled.
        let n_markers = 200usize;
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();
        let cfg = HaploidIbdConfig::default();

        let run_panel = |add_all_missing_sixth: bool| {
            let n_parents = if add_all_missing_sixth { 6 } else { 5 };
            let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
            let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
            let mut joint =
                BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
            for m in 0..n_markers {
                let p0 = (m % 2) as u8;
                joint.set_allele(m, 0, Some(p0));
                for p in 1..5usize {
                    joint.set_allele(m, p, Some(1 - p0));
                }
                if add_all_missing_sixth {
                    joint.set_allele(m, 5, None);
                }
                let is_err = m % 25 == 0 || m % 25 == 8 || m % 25 == 16; // 12% mismatch
                joint.set_allele(m, n_parents, Some(if is_err { 1 - p0 } else { p0 }));
            }
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg).0
        };

        let segs_5 = run_panel(false);
        let segs_6 = run_panel(true);
        assert_eq!(
            segs_5.len(),
            1,
            "5-founder panel must call P0, got {segs_5:?}"
        );
        assert_eq!(segs_5[0].parent_sample, 0);
        assert_eq!(
            segs_6.len(),
            segs_5.len(),
            "adding an all-missing 6th founder must not alter ancestry output: 5={segs_5:?}, 6={segs_6:?}"
        );
        assert_eq!(segs_6[0].parent_sample, segs_5[0].parent_sample);
        assert_eq!(segs_6[0].start_bp, segs_5[0].start_bp);
        assert_eq!(segs_6[0].end_bp, segs_5[0].end_bp);
        assert_eq!(segs_6[0].n_markers, segs_5[0].n_markers);
        assert!((segs_6[0].confidence - segs_5[0].confidence).abs() < 1e-6);
    }

    #[test]
    fn equal_comparable_counts_with_different_site_information_receives_credit() {
        // 16-founder panel, 50 steps of 8 markers each (400 markers total).
        // Every founder observes exactly 4 markers per step (`step_max_comp == 4`):
        //   - P0 observes the 4 common-allele sites (off 4..8) with 0 mismatches.
        //   - P1 observes the 4 rare-allele sites (off 0..4) with 1 mismatch (25% error).
        //   - P2..P8 observe off 0..4 (all mismatching target); P9..P15 observe off 4..8
        //     (each with 1 mismatch per step), keeping `obs_ref = 8 >= 6` at every site.
        // Even though `comp(P0) == comp(P1) == step_max_comp == 4`, P0 has lower
        // observed site information (`cand_info < step_max_info`) and must receive
        // `0.75 * (step_max_info - cand_info)` credit so 0%-error P0 beats 25%-error P1.
        let n_parents = 16usize;
        let n_steps = 50usize;
        let n_markers = n_steps * 8;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        // Each 8-marker block shares one genetic coordinate; blocks are spaced 0.06 cM (> 0.05).
        let cm: Vec<f64> = (0..n_markers).map(|m| (m / 8) as f64 * 0.06).collect();

        for m in 0..n_markers {
            let off = m % 8;
            if off < 4 {
                // Rare-allele half of step: target = 1, P0 missing, P1 has 1 mismatch at off=0,
                // P2..P8 carry 0 (so obs_ref = 8, minor allele 1 is rare).
                joint.set_allele(m, 0, None);
                joint.set_allele(m, 1, Some(if off == 0 { 0 } else { 1 }));
                for p in 2..9usize {
                    joint.set_allele(m, p, Some(0));
                }
                for p in 9..n_parents {
                    joint.set_allele(m, p, None);
                }
                joint.set_allele(m, n_parents, Some(1));
            } else {
                // Common-allele half of step: target = 0, P0 matches all 4, P1..P8 missing,
                // P9..P15 carry mostly 0 with 1 mismatch each (obs_ref = 8, major allele 0 common).
                joint.set_allele(m, 0, Some(0));
                for p in 1..9usize {
                    joint.set_allele(m, p, None);
                }
                for p in 9..n_parents {
                    let mis = off == 4 + ((p - 9) % 4);
                    joint.set_allele(m, p, Some(if mis { 1 } else { 0 }));
                }
                joint.set_allele(m, n_parents, Some(0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "0%-error P0 observing common sites must beat 25%-error P1 observing rare sites despite equal comp==4, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].n_markers, (n_steps * 4) as u32);
        assert_eq!(bins.bin_starts_bp.len(), 1);
    }

    #[test]
    fn multi_parent_asymmetric_missingness_still_recovers_high_missing_true_founder() {
        // 12-founder panel (>= FREQ_MODEL_MIN_REF_HAPS): P0 is the true founder
        // with 50% missingness (0% mismatch), while P1..P11 have 0% missingness
        // and share 95% IBS with P0. Frequency-scaled missingness credit must
        // recover P0 across the entire chromosome.
        let n_parents = 12usize;
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let true_a = if m % 4 == 0 { 1u8 } else { 0u8 };
            joint.set_allele(m, 0, if m % 2 == 0 { Some(true_a) } else { None });
            for p in 1..n_parents {
                let mis = (m + p * 7) % 20 == 0;
                joint.set_allele(m, p, Some(if mis { 1 - true_a } else { true_a }));
            }
            joint.set_allele(m, n_parents, Some(true_a));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "50%-missing true founder P0 must be recovered in 12-founder frequency model, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].start_bp, pos[0]);
        assert_eq!(segs[0].end_bp, pos[n_markers - 1]);
        assert_eq!(bins.bin_starts_bp.len(), 1);
    }

    #[test]
    fn low_llr_segment_confidence_reflects_uncalled_competition() {
        // Single 3-marker segment where P0 matches all 3 markers (raw LLR ≈ 2.1)
        // and P1 mismatches all 3 (raw LLR ≈ -13.5). Including Uncalled (0.0) in
        // the softmax denominator must keep confidence < 0.95 rather than 1.0000.
        let n_markers = 3usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.06).collect();

        for m in 0..n_markers {
            let a = (m % 2) as u8;
            joint.set_allele(m, 0, Some(a));
            joint.set_allele(m, 1, Some(1 - a));
            joint.set_allele(m, 2, Some(a));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].parent_sample, 0);
        assert!(
            segs[0].confidence < 0.95,
            "3-marker segment with raw LLR ~2.1 must reflect Uncalled competition (confidence={})",
            segs[0].confidence
        );
    }

    /// Deterministic 64-bit SplitMix hash producing uncorrelated alleles per `(m, p)`.
    fn splitmix_allele_bits(m: usize, p: usize) -> u64 {
        let mut z = ((m as u64) << 16) ^ (p as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Deterministic pairwise-distinct synthetic founder allele generator (~25% MAF).
    fn distinct_founder_allele(m: usize, p: usize) -> u8 {
        ((splitmix_allele_bits(m, p) & 3) == 0) as u8
    }

    /// Deterministic pairwise-distinct synthetic founder allele generator (~50% MAF).
    fn balanced_founder_allele(m: usize, p: usize) -> u8 {
        (splitmix_allele_bits(m, p) & 1) as u8
    }

    #[test]
    fn out_of_panel_mosaic_stitching_run_is_rejected_to_uncalled() {
        // 12 independent balanced ~50%-MAF founders over 600 markers (0.045 cM/marker).
        // [0..300) cleanly matches visible founder P0 (13.5 cM, 0 mismatches -> baseline=0.003).
        // [300..600) has 6 short 2.25 cM blocks (50 markers each, P1..P6; avg span < 2.5 cM):
        // 5 weak blocks carry 3 mismatches each (6% error, raw LLR ~+16.4 > switch_penalty),
        // while interior block P4 has 0 mismatches and strong unambiguous single-founder LLR.
        // Rule B1 must hard-reject all 5 weak mosaic blocks to Uncalled while preserving
        // strong 0-mismatch P4 with a mosaic-interior confidence discount of 0.75.
        let n_parents = 12usize;
        let n_markers = 600usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.045).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            if m >= 300 {
                let blk = (m - 300) / 50; // 0..6 -> P1..P6
                let off = (m - 300) % 50;
                let src_a = joint.allele(m, 1 + blk).unwrap();
                let flip = blk != 3 && (off == 10 || off == 25 || off == 40);
                joint.set_allele(m, n_parents, Some(if flip { 1 - src_a } else { src_a }));
            } else {
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "5 weak mosaic blocks must be rejected while preserving strong 0-mismatch P4, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert!(segs[0].end_bp >= pos[295] && segs[0].end_bp <= pos[305]);
        assert_eq!(segs[0].ambiguous_parents, 1);
        assert!(segs[0].confidence > 0.99);
        assert_eq!(segs[1].parent_sample, 4);
        assert!(
            (segs[1].confidence - 0.75).abs() < 1e-3,
            "interior short strong segment in rejected mosaic must get 0.75 discount, got {}",
            segs[1].confidence
        );
        assert_eq!(bins.bin_starts_bp.len(), 2);
    }

    #[test]
    fn b1_density_invariant_protection_preserves_high_density_true_founder_and_rejects_oop_mosaic()
    {
        // High-density regression (2,400 markers, 0.01125 cM/marker = 27 cM, 200 markers per 2.25 cM block):
        //   - [0..1200) cleanly matches P0 with 1.0% baseline error (12 mismatches -> baseline_err ~ 0.01).
        //   - [1200..2400) has 6 adjacent 2.25 cM (200-marker) blocks P1..P6:
        //       * 5 OOP mosaic blocks (P1, P2, P3, P5, P6) carry 6.0% mismatch (12 mismatches / 200).
        //       * 1 true-founder block (P4, [1800..2000)) carries normal 1.5% baseline error (3 mismatches / 200,
        //         so raw `seg_mis <= 2` fails while `seg_mis_rate <= 1.5 * baseline_err`, `seg_ld_dev <= 1.0`,
        //         and `best_over_info >= 0.70` all hold).
        // Under legacy raw-count fallback (`b1_di_protect = false` / `JANUSX_VITERBI_B1_DI_PROTECT=0`),
        // P4 is falsely rejected by B1.
        // Under default density-invariant protection (`b1_di_protect = true`), P0 and P4 are both
        // preserved while all 5 high-mismatch OOP blocks remain rejected to DivergentSegment.
        assert!(super::parse_b1_di_protect_flag(None));
        assert!(super::parse_b1_di_protect_flag(Some("")));
        assert!(super::parse_b1_di_protect_flag(Some("1")));
        assert!(super::parse_b1_di_protect_flag(Some("true")));
        assert!(!super::parse_b1_di_protect_flag(Some("0")));
        assert!(!super::parse_b1_di_protect_flag(Some(" 0 ")));
        assert!(!super::parse_b1_di_protect_flag(Some("false")));
        assert!(!super::parse_b1_di_protect_flag(Some("FALSE")));
        assert!(!super::parse_b1_di_protect_flag(Some("off")));
        assert!(!super::parse_b1_di_protect_flag(Some("no")));
        let n_parents = 12usize;
        let n_markers = 2_400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 2_500).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.01125).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            if m < 1_200 {
                let src_a = joint.allele(m, 0).unwrap();
                // 12 evenly spaced baseline errors (1.0%) on P0 anchor
                let flip = m % 100 == 50;
                joint.set_allele(m, n_parents, Some(if flip { 1 - src_a } else { src_a }));
            } else {
                let blk = (m - 1_200) / 200; // 0..6 -> P1..P6
                let off = (m - 1_200) % 200;
                let src_a = joint.allele(m, 1 + blk).unwrap();
                let flip = if blk == 3 {
                    // True-founder P4: 3 mismatches (> 2 raw count, 1.5% rate ~ baseline)
                    off == 40 || off == 100 || off == 160
                } else {
                    // High-mismatch OOP mosaic blocks: 12 mismatches (6.0% rate)
                    off % 16 == 8 && off < 192
                };
                joint.set_allele(m, n_parents, Some(if flip { 1 - src_a } else { src_a }));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs_ctrl, divs_ctrl, _) = super::paint_chromosome_ancestry_with_divergent_impl(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            false,
            None,
        )
        .expect("ctrl viterbi");
        assert_eq!(
            segs_ctrl.len(),
            1,
            "legacy seg_mis <= 2 protection falsely drops 3-mismatch high-density P4, got {segs_ctrl:?}"
        );
        assert_eq!(segs_ctrl[0].parent_sample, 0);
        assert!(!divs_ctrl.is_empty());

        let (segs_di, divs_di, _) = super::paint_chromosome_ancestry_with_divergent_impl(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            true,
            None,
        )
        .expect("b1_di viterbi");
        assert_eq!(
            segs_di.len(),
            2,
            "density-invariant B1 protection must preserve P0 and normal-error P4 while rejecting all 5 OOP blocks, got {segs_di:?}"
        );
        assert_eq!(segs_di[0].parent_sample, 0);
        assert_eq!(segs_di[1].parent_sample, 4);
        assert!(
            segs_di[1].start_bp <= pos[1_810] && segs_di[1].end_bp >= pos[1_990],
            "preserved P4 must span [1800..2000), got {:?}",
            segs_di[1]
        );
        assert_eq!(
            divs_di.len(),
            2,
            "the 3 left OOP blocks (P1..P3) and 2 right OOP blocks (P5..P6) must stay rejected as 2 DivergentSegments, got {divs_di:?}"
        );
        // Verify the two DivergentSegments cover the expected left/right OOP tracts and never overlap P4.
        let p4_start = segs_di[1].start_bp;
        let p4_end = segs_di[1].end_bp;
        assert!(
            divs_di[0].start_bp <= pos[1_210]
                && divs_di[0].end_bp >= pos[1_790]
                && divs_di[0].end_bp < p4_start,
            "left DivergentSegment must cover P1..P3 without overlapping P4 [{p4_start}..{p4_end}], got {:?}",
            divs_di[0]
        );
        assert!(
            divs_di[1].start_bp > p4_end
                && divs_di[1].start_bp <= pos[2_010]
                && divs_di[1].end_bp >= pos[2_390],
            "right DivergentSegment must cover P5..P6 without overlapping P4 [{p4_start}..{p4_end}], got {:?}",
            divs_di[1]
        );

        // Verify the public default entry point matches density-invariant protection when env is unset.
        if std::env::var_os("JANUSX_VITERBI_B1_DI_PROTECT").is_none() {
            let (segs_def, divs_def, _) =
                super::paint_chromosome_ancestry_with_divergent_cancellable(
                    &joint,
                    &ref_layout,
                    &tgt_layout,
                    0,
                    &pos,
                    &cm,
                    &cfg,
                    None,
                )
                .expect("default viterbi");
            assert_eq!(segs_def.len(), segs_di.len());
            assert_eq!(divs_def.len(), divs_di.len());
            for (a, b) in segs_def.iter().zip(segs_di.iter()) {
                assert_eq!(
                    (a.parent_sample, a.start_bp, a.end_bp),
                    (b.parent_sample, b.start_bp, b.end_bp)
                );
            }
            for (a, b) in divs_def.iter().zip(divs_di.iter()) {
                assert_eq!((a.start_bp, a.end_bp), (b.start_bp, b.end_bp));
            }
        }
    }

    #[test]
    fn out_of_panel_excess_mismatch_segment_confidence_is_calibrated_below_clean_segment() {
        // 12 pairwise-distinct founders over 600 markers (0.06 cM/marker = 36 cM).
        // [0..400) cleanly matches P0 (0 mismatches -> baseline_err=0.003, ambiguous=1).
        // [400..600) matches P1 with 4 well-separated mismatches (2.0%, 4 clusters > 0.5 cM,
        // below B3's hard-rejection count floor of 5). Both segments are emitted, P0 stays
        // > 0.995, and P1's composite confidence drops well below 0.90.
        let n_parents = 12usize;
        let n_markers = 600usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.06).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(distinct_founder_allele(m, p)));
            }
            let tgt = if m < 400 {
                joint.allele(m, 0).unwrap()
            } else {
                let p1_a = joint.allele(m, 1).unwrap();
                let flip = m == 425 || m == 475 || m == 525 || m == 575;
                if flip {
                    1 - p1_a
                } else {
                    p1_a
                }
            };
            joint.set_allele(m, n_parents, Some(tgt));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(segs.len(), 2, "expected [P0, P1], got {segs:?}");
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].ambiguous_parents, 1);
        assert_eq!(segs[1].parent_sample, 1);
        assert!(segs[0].confidence > 0.995);
        assert!(
            segs[1].confidence < 0.90,
            "2% excess-mismatch segment must have composite confidence < 0.90, got {}",
            segs[1].confidence
        );
    }

    #[test]
    fn uniformly_noisy_in_panel_sample_is_not_falsely_rejected() {
        // 12 pairwise-distinct founders over 600 markers: true P0 on [0..300) and true P1
        // on [300..600), both carrying uniform ~2.7% genotyping error (8 mismatches each).
        // Sample-baseline calibration adapts `baseline_err` to ~2.7%, preserving both
        // true in-panel segments without false out-of-panel rejection.
        let n_parents = 12usize;
        let n_markers = 600usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.06).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(distinct_founder_allele(m, p)));
            }
            let base = if m < 300 {
                joint.allele(m, 0).unwrap()
            } else {
                joint.allele(m, 1).unwrap()
            };
            let off = m % 300;
            let flip = off == 20
                || off == 55
                || off == 90
                || off == 125
                || off == 160
                || off == 195
                || off == 230
                || off == 265;
            joint.set_allele(m, n_parents, Some(if flip { 1 - base } else { base }));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "uniformly noisy in-panel sample must keep both P0 and P1, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(bins.bin_starts_bp.len(), 2);
    }

    #[test]
    fn true_short_recombination_series_without_uncalled_gaps_is_preserved() {
        // Regression for P1 (B1 & B2 non-cascading): 12 uncorrelated ~50%-MAF founders
        // so each 40-marker / 2.2 cM true block with 2 errors scores ~+14 > switch_penalty=12
        // and is emitted by Viterbi. P0 (200 markers) is followed by 4 true short
        // recombination segments P1..P4 and a 22 cM outer divergence Uncalled gap.
        // Neither B1 nor B2 may wipe or cascade through P1..P4.
        let n_parents = 12usize;
        let n_markers = 760usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.055).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let tgt = if m < 200 {
                joint.allele(m, 0).unwrap()
            } else if m < 360 {
                let blk = (m - 200) / 40; // 0..4 -> P1, P2, P3, P4 (2.2 cM each)
                let off = (m - 200) % 40;
                let src_a = joint.allele(m, 1 + blk).unwrap();
                let flip = off == 12 || off == 28;
                if flip {
                    1 - src_a
                } else {
                    src_a
                }
            } else {
                // Outer 22 cM divergence Uncalled gap beyond P4
                for p in 0..n_parents {
                    joint.set_allele(m, p, Some(0));
                }
                1u8
            };
            joint.set_allele(m, n_parents, Some(tgt));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            5,
            "true P0-P1-P2-P3-P4 short recombination series before 22 cM gap must be preserved, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[2].parent_sample, 2);
        assert_eq!(segs[3].parent_sample, 3);
        assert_eq!(segs[4].parent_sample, 4);
    }

    #[test]
    fn sandwiched_strong_single_cluster_true_segment_is_preserved_by_b2() {
        // Regression for P1 (B2 sandwiched_reject): 12 uncorrelated ~50%-MAF founders.
        // Clean P0 flanks establish baseline_err=0.003; a 90-SNP (3.6 cM) true P1 segment
        // sandwiched between two divergence Uncalled gaps has only 2 errors spaced 0.12 cM
        // apart (1 cluster, strong raw LLR ~+48, raw_conf=1.0). B2 must preserve P1.
        let n_parents = 12usize;
        let n_markers = 810usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.04).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let tgt = if m < 300 || m >= 510 {
                joint.allele(m, 0).unwrap()
            } else if (360..450).contains(&m) {
                // True 90-SNP (3.6 cM) P1 with 2 errors spaced 3 markers (0.12 cM) apart
                let base = joint.allele(m, 1).unwrap();
                if m == 400 || m == 403 {
                    1 - base
                } else {
                    base
                }
            } else {
                // Divergence Uncalled gaps on both sides of P1
                for p in 0..n_parents {
                    joint.set_allele(m, p, Some(0));
                }
                1u8
            };
            joint.set_allele(m, n_parents, Some(tgt));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            3,
            "sandwiched strong single-cluster true P1 segment must be preserved by B2, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[2].parent_sample, 0);
    }

    #[test]
    fn b3_mismatch_clustering_is_invariant_to_large_ancestry_step_cm() {
        // Regression for P1 (B3 step-size invariance): 12 distinct founders (0.01 cM/marker).
        // [0..400) is clean P0 (4 cM); [400..1400) is true P1 (10 cM, 1,000 SNPs) with 35
        // errors spaced 0.12 cM (< 0.5 cM) apart across 4.08 cM (1 single contiguous cluster).
        // Even with `--ancestry-step-cm 1.0`, marker-coordinate clustering must count 1
        // cluster and preserve P1.
        let n_parents = 12usize;
        let n_markers = 1_400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 1_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.01).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                let x = m
                    .wrapping_mul(2_654_435_761usize)
                    .wrapping_add(p.wrapping_mul(2_246_822_519usize) ^ 0x9e37_79b9usize);
                let a = (((x ^ (x >> 13)) & 1) == 1) as u8;
                joint.set_allele(m, p, Some(a));
            }
            let tgt = if m < 400 {
                joint.allele(m, 0).unwrap()
            } else {
                let base = joint.allele(m, 1).unwrap();
                // 35 errors spaced 12 markers (0.12 cM) apart across [650..1059) = 4.08 cM
                let is_err = m >= 650 && m <= 1058 && (m - 650) % 12 == 0;
                if is_err {
                    1 - base
                } else {
                    base
                }
            };
            joint.set_allele(m, n_parents, Some(tgt));
        }

        let cfg = HaploidIbdConfig {
            ancestry_step_cm: 1.0,
            ..HaploidIbdConfig::default()
        };
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "contiguous 0.12 cM-spaced error block must remain 1 cluster under step_cm=1.0, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
    }

    #[test]
    fn uncalled_flanked_true_segment_below_sample_baseline_is_preserved() {
        // Regression for P1 (B2): 12 distinct founders (balanced ~50% MAF so 60-marker P1
        // scores ~+34 > 2*switch_penalty=24 and is emitted by Viterbi). P0 flanks carry
        // 2.67% error (baseline_err ≈ 2.67%), while the 2.1 cM true P1 segment sandwiched
        // between two divergence Uncalled gaps has only 1/60 = 1.67% mismatch (< baseline).
        // B2 must preserve P1.
        let n_parents = 12usize;
        let n_markers = 780usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.035).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                let x = m
                    .wrapping_mul(2_654_435_761usize)
                    .wrapping_add(p.wrapping_mul(2_246_822_519usize) ^ 0x9e37_79b9usize);
                let a = (((x ^ (x >> 13)) & 1) == 1) as u8;
                joint.set_allele(m, p, Some(a));
            }
            let tgt = if m < 300 || m >= 480 {
                let base = joint.allele(m, 0).unwrap();
                let local = if m < 300 { m } else { m - 480 };
                let flip = (local % 37) == 10 && local < 296; // 8/300 = 2.67%
                if flip {
                    1 - base
                } else {
                    base
                }
            } else if (360..420).contains(&m) {
                // True 2.1 cM P1 segment (60 markers) with 1/60 = 1.67% mismatch (< 2.67% baseline)
                let base = joint.allele(m, 1).unwrap();
                if m == 390 {
                    1 - base
                } else {
                    base
                }
            } else {
                // Divergence Uncalled gap: all refs 0, target 1
                for p in 0..n_parents {
                    joint.set_allele(m, p, Some(0));
                }
                1u8
            };
            joint.set_allele(m, n_parents, Some(tgt));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            3,
            "Uncalled-flanked 2.1 cM true P1 segment cleaner than baseline must be preserved, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[2].parent_sample, 0);
    }

    #[test]
    fn b2_does_not_propagate_rejection_across_pure_missing_gap() {
        // Regression for P1 (B2): true P5 segment (3.15 cM, 70 markers, 2 errors) separated
        // by a 22.5 cM all-missing target gap from a B1-rejected 6-block out-of-panel mosaic.
        // B2 must NEVER propagate rejection across the pure-missing gap to delete P5, and
        // the entire far-side mosaic must be rejected to Uncalled.
        let n_parents = 12usize;
        let n_markers = 1_120usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.045).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            if m < 250 {
                // Clean P0 establishing baseline_err = 0.003
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            } else if m < 320 {
                // True P5 (70 markers, 3.15 cM, 2 mismatches -> 2.86%)
                let base = joint.allele(m, 5).unwrap();
                let flip = m == 270 || m == 300;
                joint.set_allele(m, n_parents, Some(if flip { 1 - base } else { base }));
            } else if m < 820 {
                // 500 markers = 22.5 cM pure all-missing target gap
                joint.set_allele(m, n_parents, None);
            } else {
                // 6-block B1-rejected out-of-panel mosaic on [820..1120) (50 markers/2.25 cM each)
                let blk = (m - 820) / 50;
                let off = (m - 820) % 50;
                let src_a = joint.allele(m, 1 + blk).unwrap();
                let flip = off == 10 || off == 25 || off == 40;
                joint.set_allele(m, n_parents, Some(if flip { 1 - src_a } else { src_a }));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert!(
            segs.iter()
                .any(|s| s.parent_sample == 0 && s.n_markers >= 240),
            "clean P0 must be preserved, got {segs:?}"
        );
        assert!(
            segs.iter().any(|s| s.parent_sample == 5 && s.n_markers >= 60),
            "B2 must not propagate across a 22.5 cM all-missing gap to delete true P5, got {segs:?}"
        );
        assert!(
            segs.iter().all(|s| s.end_bp < pos[820]),
            "far-side 6-block mosaic on [820..1120) must be completely rejected, got {segs:?}"
        );
    }

    #[test]
    fn high_density_contiguous_local_error_cluster_is_not_rejected_by_b3() {
        // Regression for P1 (B3): 12 distinct founders at high density (0.008 cM/marker).
        // [0..400) is clean P0 (3.2 cM, 0 mismatches -> baseline=0.003); [400..800) is true
        // P1 (3.2 cM, 400 SNPs) with 10 genotyping errors forming a single contiguous 1.15 cM
        // local noise block (consecutive errors spaced 0.128 cM < 0.5 cM -> exactly 1 cluster).
        // B3 must count consecutive-mismatch gaps and preserve P1.
        let n_parents = 12usize;
        let n_markers = 800usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 1_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.008).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                // Balanced ~50% MAF so the 10-error local block stays in P1 under Viterbi.
                let x = m
                    .wrapping_mul(2_654_435_761usize)
                    .wrapping_add(p.wrapping_mul(2_246_822_519usize) ^ 0x9e37_79b9usize);
                let a = (((x ^ (x >> 13)) & 1) == 1) as u8;
                joint.set_allele(m, p, Some(a));
            }
            let tgt = if m < 400 {
                joint.allele(m, 0).unwrap()
            } else {
                let base = joint.allele(m, 1).unwrap();
                // 10 errors spaced 16 markers (0.128 cM < 0.5 cM) apart across [520..665):
                // total span = 144 * 0.008 = 1.152 cM (> 1.0 cM, > 35% of 3.2 cM), yet 1 cluster.
                let is_burst_err = m >= 520 && m <= 664 && (m - 520) % 16 == 0;
                if is_burst_err {
                    1 - base
                } else {
                    base
                }
            };
            joint.set_allele(m, n_parents, Some(tgt));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "true 400-SNP P1 segment with a single contiguous 1.15 cM 10-error block must be preserved, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
    }

    #[test]
    fn short_clean_anchor_with_mosaic_run_does_not_pollute_baseline_err() {
        // Regression for P1 (baseline_err contamination): 50 clean markers of P0 (3.0 cM)
        // followed by 6 x 40-marker (2.4 cM) stitched mosaic blocks (~2.5% mismatch).
        // Because no segment exceeds MOSAIC_SEG_MAX_CM (6.0 cM), the mosaic blocks must
        // not inflate baseline_err; B1 must reject all 6 mosaic blocks (including P6)
        // while preserving the clean P0 anchor.
        let n_parents = 12usize;
        let n_markers = 290usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.06).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(distinct_founder_allele(m, p)));
            }
            if m >= 50 {
                let blk = (m - 50) / 40;
                let off = (m - 50) % 40;
                let primary = 1 + blk;
                let sibling = 7 + (blk % 5);
                let src_a = joint.allele(m, primary).unwrap();
                joint.set_allele(m, sibling, Some(src_a));
                let flip = (blk == 0 && (off == 12 || off == 28))
                    || ((blk == 1 || blk == 2 || blk == 4 || blk == 5) && off == 20);
                joint.set_allele(m, n_parents, Some(if flip { 1 - src_a } else { src_a }));
            } else {
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "50-marker P0 anchor + 6x40 mosaic must reject all 6 mosaic blocks including P6, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(bins.bin_starts_bp.len(), 1);
    }

    #[test]
    fn true_short_recombination_with_competing_founder_is_preserved() {
        // Regression for P1 (B1 over-rejection with positive competitor): 12 balanced founders.
        // Clean P0 (200 markers) + 4 true short 50-marker (2.4 cM) blocks P1..P4 with 1 error
        // each; on each block a related founder shares most alleles (giving second_best > 0)
        // but diverges at 3 diagnostic sites so the true founder still leads by > switch_penalty.
        // B1 must preserve all 5 segments rather than deleting true segments for second_best > 0.
        let n_parents = 12usize;
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.048).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            if m < 200 {
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            } else {
                let blk = (m - 200) / 50;
                let off = (m - 200) % 50;
                let primary = 1 + blk;
                let cousin = 7 + blk;
                let src_a = joint.allele(m, primary).unwrap();
                // Cousin shares 47/50 sites (second_best > 0) but differs at 3 diagnostic sites.
                let cousin_diff = off == 10 || off == 25 || off == 40;
                joint.set_allele(m, cousin, Some(if cousin_diff { 1 - src_a } else { src_a }));
                let flip = off == 18;
                joint.set_allele(m, n_parents, Some(if flip { 1 - src_a } else { src_a }));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            5,
            "true short recombination blocks beating a positive competitor by > switch_penalty must be preserved, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[2].parent_sample, 2);
        assert_eq!(segs[3].parent_sample, 3);
        assert_eq!(segs[4].parent_sample, 4);
    }

    #[test]
    fn short_500kb_introgression_below_viterbi_switch_threshold_is_recovered() {
        // 12 balanced founders over 400 markers (31,250 bp and 0.025 cM per marker ->
        // 16 markers = 500 kb / 0.40 cM). Background is P0; on [200..216) target carries
        // a true 500 kb P1 introgression with only 4 diagnostic SNPs (201, 205, 210, 214),
        // so 4 * 5.99 = 23.96 < 2 * switch_penalty (24.0) and Viterbi alone misses it.
        // Marker-level short-introgression refinement must recover [P0, P1, P0] with exact
        // contiguous breakpoints.
        let n_parents = 12usize;
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 31_250).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.025).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let p0 = joint.allele(m, 0).unwrap();
            if (200..216).contains(&m) {
                // P1 differs from P0 at exactly 4 diagnostic markers inside the 500 kb block.
                let diag = m == 201 || m == 205 || m == 210 || m == 214;
                let p1 = if diag { 1 - p0 } else { p0 };
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, n_parents, Some(p1));
            } else {
                // Ensure flanking markers immediately outside [200..216) distinguish P0 from P1.
                if m == 199 || m == 216 {
                    joint.set_allele(m, 1, Some(1 - p0));
                }
                joint.set_allele(m, n_parents, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, bins) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            3,
            "500 kb 4-diagnostic-SNP introgression must be recovered as [P0, P1, P0], got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[2].parent_sample, 0);
        assert_eq!(segs[0].end_bp + 1, segs[1].start_bp);
        assert_eq!(segs[1].end_bp + 1, segs[2].start_bp);
        assert_eq!(segs[1].start_bp, pos[200]);
        assert_eq!(segs[1].end_bp + 1, pos[216]);
        assert_eq!(bins.bin_starts_bp.len(), 3);
    }

    #[test]
    fn short_250kb_three_diagnostic_introgression_is_recovered() {
        // 12 balanced founders over 400 markers (31,250 bp and 0.025 cM per marker ->
        // 8 markers = 250 kb / 0.20 cM). On [200..208), true P2 introgression carries 3
        // diagnostic SNPs (201, 204, 206) spanning 6 markers (alt_comp=6 >= 5, ll_gain~18).
        // Refinement must recover [P0, P2, P0].
        let n_parents = 12usize;
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 31_250).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.025).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let p0 = joint.allele(m, 0).unwrap();
            if (200..208).contains(&m) {
                let diag = m == 201 || m == 204 || m == 206;
                let p2 = if diag { 1 - p0 } else { p0 };
                joint.set_allele(m, 2, Some(p2));
                joint.set_allele(m, n_parents, Some(p2));
            } else {
                if m == 199 || m == 208 {
                    joint.set_allele(m, 2, Some(1 - p0));
                }
                joint.set_allele(m, n_parents, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            3,
            "250 kb 3-diagnostic-SNP introgression must be recovered as [P0, P2, P0], got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 2);
        assert_eq!(segs[2].parent_sample, 0);
    }

    #[test]
    fn common_allele_correlated_noise_burst_is_not_turned_into_false_introgression() {
        // 12 skewed-MAF founders (2/12 carry minor allele 1, 10/12 carry major allele 0).
        // True parent is P0 everywhere; 3 minor-allele sites of P0 inside a 200 kb window
        // are flipped by correlated noise to major allele 0 (matching 9+ other founders).
        // Refinement must NOT splice a spurious introgression (low alt_raw + high tie count).
        let n_parents = 12usize;
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 31_250).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.025).collect();

        for m in 0..n_markers {
            if m == 200 || m == 202 || m == 205 {
                // P0 and P1 carry minor allele 1; P2..P11 carry major allele 0.
                joint.set_allele(m, 0, Some(1));
                joint.set_allele(m, 1, Some(1));
                for p in 2..n_parents {
                    joint.set_allele(m, p, Some(0));
                }
                // Correlated noise flips target from 1 -> major allele 0.
                joint.set_allele(m, n_parents, Some(0));
            } else {
                for p in 0..n_parents {
                    let a = if (200..=205).contains(&m) {
                        0u8
                    } else {
                        distinct_founder_allele(m, p)
                    };
                    joint.set_allele(m, p, Some(a));
                }
                joint.set_allele(m, n_parents, joint.allele(m, 0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            1,
            "common-allele correlated noise burst must not splice a false introgression, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
    }

    #[test]
    fn short_introgression_breakpoints_use_physical_midpoint_under_uneven_density() {
        // Non-uniform marker spacing around a 4-diagnostic-SNP P1 introgression:
        //   - Left flank mismatch p=199 at 6.00 Mb; markers 200..203 tightly clustered
        //     at 6.005..6.020 Mb; first diagnostic m_lo=204 at 6.20 Mb.
        //     Physical midpoint is 6.10 Mb -> splice_start must map to marker 204
        //     (6.20 Mb), NOT index midpoint marker 202 (6.015 Mb).
        //   - Last diagnostic m_hi=210 at 6.38 Mb; markers 211..214 tightly clustered
        //     at 6.560..6.575 Mb; right flank mismatch n=215 at 6.58 Mb.
        //     Physical midpoint is 6.48 Mb -> splice_end must map to marker 211
        //     (6.560 Mb), NOT index midpoint marker 213 (6.570 Mb).
        let n_parents = 12usize;
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let mut pos = vec![0u64; n_markers];
        for m in 0..n_markers {
            pos[m] = if m < 200 {
                (m as u64 + 1) * 30_000
            } else if m < 204 {
                6_000_000 + ((m - 199) as u64) * 5_000
            } else if m <= 210 {
                6_200_000 + ((m - 204) as u64) * 30_000
            } else if m < 215 {
                6_560_000 + ((m - 211) as u64) * 5_000
            } else if m == 215 {
                6_580_000
            } else {
                6_580_000 + ((m - 215) as u64) * 30_000
            };
        }
        let cm: Vec<f64> = pos.iter().map(|&bp| bp as f64 * 1e-6).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let p0 = joint.allele(m, 0).unwrap();
            if (200..215).contains(&m) {
                let diag = m == 204 || m == 206 || m == 208 || m == 210;
                let p1 = if diag { 1 - p0 } else { p0 };
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, n_parents, Some(p1));
            } else {
                if m == 199 || m == 215 {
                    joint.set_allele(m, 1, Some(1 - p0));
                }
                joint.set_allele(m, n_parents, Some(p0));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            3,
            "uneven-density 4-diagnostic introgression must be recovered as [P0, P1, P0], got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[2].parent_sample, 0);
        assert_eq!(segs[1].start_bp, pos[204]);
        assert_eq!(segs[1].end_bp + 1, pos[211]);
        assert_eq!(segs[0].end_bp + 1, segs[1].start_bp);
        assert_eq!(segs[1].end_bp + 1, segs[2].start_bp);
    }

    #[test]
    fn short_introgression_tie_count_includes_all_zero_mismatch_candidates() {
        // P1 satisfies all obs_diag/alt_comp/alt_raw/ll_gain thresholds on a 3-diagnostic
        // window [201..=206]. When P2, P3, P4 are partially observed (alt_comp=2, alt_mis=0)
        // and fail obs_diag >= 3, they must still count toward the zero-mismatch parent tie
        // limit (total 4 > 3), preventing P1 from being spliced. When P2..P4 carry a mismatch,
        // total zero-mismatch parents drops to 1 and P1 is recovered.
        let n_parents = 12usize;
        let n_markers = 400usize;
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 31_250).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.025).collect();
        let cfg = HaploidIbdConfig::default();

        let run = |extra_zero_mis_ties: bool| {
            let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
            let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
            let mut joint =
                BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
            for m in 0..n_markers {
                for p in 0..n_parents {
                    joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
                }
                let p0 = joint.allele(m, 0).unwrap();
                if (200..208).contains(&m) {
                    let diag = m == 201 || m == 204 || m == 206;
                    let p1 = if diag { 1 - p0 } else { p0 };
                    joint.set_allele(m, 1, Some(p1));
                    joint.set_allele(m, n_parents, Some(p1));
                    if (201..=206).contains(&m) {
                        for p in 2..=4usize {
                            if m == 202 || m == 203 {
                                let a = if extra_zero_mis_ties { p1 } else { 1 - p1 };
                                joint.set_allele(m, p, Some(a));
                            } else {
                                joint.set_allele(m, p, None);
                            }
                        }
                    }
                } else {
                    if m == 199 || m == 208 {
                        joint.set_allele(m, 1, Some(1 - p0));
                    }
                    joint.set_allele(m, n_parents, Some(p0));
                }
            }
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg).0
        };

        let segs_unique = run(false);
        assert_eq!(
            segs_unique.len(),
            3,
            "with only 1 zero-mismatch parent, P1 must be recovered, got {segs_unique:?}"
        );
        assert_eq!(segs_unique[1].parent_sample, 1);

        let segs_tied = run(true);
        assert_eq!(
            segs_tied.len(),
            1,
            "3 additional low-information zero-mismatch parents (total 4 > 3) must block splice, got {segs_tied:?}"
        );
        assert_eq!(segs_tied[0].parent_sample, 0);
    }

    #[test]
    fn higher_ancestry_error_rate_retains_noisy_in_panel_segment_without_uncalled() {
        // 12 balanced founders over 300 markers; target matches P0 with 14% uniform
        // error (42/300). At default ancestry_error_rate=0.0025 (delta=5.99), per-site
        // expected LLR ~0.69 - 0.14*5.99 = -0.15 < 0 so Viterbi drops P0 to Uncalled.
        // Raising ancestry_error_rate=0.02 (delta=3.89) makes expected LLR ~+0.13 > 0
        // (while 0.14 < 3 * 0.05 stays below B3), so P0 is retained across the chromosome.
        let n_parents = 12usize;
        let n_markers = 300usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let p0 = joint.allele(m, 0).unwrap();
            let flip = (m % 50) % 7 == 0 && (m % 50) < 49; // 14% uniform mismatch (42/300)
            joint.set_allele(m, n_parents, Some(if flip { 1 - p0 } else { p0 }));
        }

        let strict_cfg = HaploidIbdConfig::default();
        let (segs_strict, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &strict_cfg);
        assert!(
            segs_strict.is_empty(),
            "14% uniform mismatch must fall to Uncalled under strict 0.0025 error rate, got {segs_strict:?}"
        );

        let tolerant_cfg = HaploidIbdConfig {
            ancestry_error_rate: 0.02,
            ..HaploidIbdConfig::default()
        };
        let (segs_tolerant, _) = paint_chromosome_ancestry(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &tolerant_cfg,
        );
        assert_eq!(
            segs_tolerant.len(),
            1,
            "ancestry_error_rate=0.02 must retain 14%-error in-panel P0, got {segs_tolerant:?}"
        );
        assert_eq!(segs_tolerant[0].parent_sample, 0);
    }

    #[test]
    fn zero_recombination_plateau_giant_step_is_split_for_recombination_recovery() {
        // Flat 0.00 cM genetic-map plateau spanning 2.0 Mb with 4,000 SNPs (2,000 SNPs/Mb):
        // target matches P0 on [0..2000) and P1 on [2000..4000). Without the giant-step
        // safeguard (>=2,000 SNPs && >=1 Mb), all 4,000 SNPs collapse into 1 atomic step
        // where both P0 and P1 score deeply negative and Viterbi emits Uncalled.
        let n_markers = 4_000usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true, true]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 500).collect();
        let cm = vec![50.0f64; n_markers];

        for m in 0..n_markers {
            let p0 = (m % 2) as u8;
            let p1 = 1 - p0;
            joint.set_allele(m, 0, Some(p0));
            joint.set_allele(m, 1, Some(p1));
            joint.set_allele(m, 2, Some(if m < 2_000 { p0 } else { p1 }));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        assert_eq!(
            segs.len(),
            2,
            "zero-recombination 2 Mb / 4,000-SNP plateau must split and recover [P0, P1], got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].n_markers, 2_000);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(segs[1].n_markers, 2_000);
        assert_eq!(segs[0].end_bp + 1, segs[1].start_bp);
    }

    #[test]
    fn b3_protects_long_unambiguous_true_founder_with_two_percent_error_while_rejecting_four_percent(
    ) {
        // 12 balanced founders over 600 markers (0.06 cM/marker = 36 cM, strictly >
        // default ancestry_step_cm=0.05 so every marker is its own Viterbi step).
        // [0..200) (12 cM): clean P0 (0 mismatches -> baseline_err = 0.003).
        // [200..600) (24 cM, 400 SNPs): P1 with dispersed mismatches:
        //   - At 2.0% (8/400, 8 clusters >= 0.5 cM, deviance ~20.4 >= 16.0): P1 still
        //     has overwhelming LLR margin over Uncalled and all 11 other founders,
        //     so the B3 long-segment guard must preserve [P0, P1].
        //   - At 4.0% (16/400 > 2.5%): exceeds the 2.5% guard cap, so B3 must still
        //     reject P1 to Uncalled, emitting only [P0].
        let n_parents = 12usize;
        let n_markers = 600usize;
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 100_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.06).collect();
        let cfg = HaploidIbdConfig::default();

        let run = |flip_step: usize| {
            let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
            let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
            let mut joint =
                BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
            for m in 0..n_markers {
                for p in 0..n_parents {
                    joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
                }
                if m < 200 {
                    let p0 = joint.allele(m, 0).unwrap();
                    // Ensure the exact boundary marker 199 distinguishes P0 from P1 so the
                    // optimal Viterbi switch lies strictly between markers 199 and 200.
                    if m == 199 {
                        joint.set_allele(m, 1, Some(1 - p0));
                    }
                    joint.set_allele(m, n_parents, Some(p0));
                } else {
                    let off = m - 200;
                    let p1 = joint.allele(m, 1).unwrap();
                    if m == 200 {
                        joint.set_allele(m, 0, Some(1 - p1));
                    }
                    let flip = (off % flip_step) == (flip_step / 2);
                    joint.set_allele(m, n_parents, Some(if flip { 1 - p1 } else { p1 }));
                }
            }
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg).0
        };

        // 8/400 = 2.0% dispersed mismatch -> protected by B3 guard
        let segs_2pct = run(50);
        assert_eq!(
            segs_2pct.len(),
            2,
            "long unambiguous 2.0%-mismatch true founder must be protected by B3 guard, got {segs_2pct:?}"
        );
        assert_eq!(segs_2pct[0].parent_sample, 0);
        assert_eq!(segs_2pct[1].parent_sample, 1);
        assert_eq!(segs_2pct[1].n_markers, 400);

        // 16/400 = 4.0% dispersed mismatch -> still rejected by B3
        let segs_4pct = run(25);
        assert_eq!(
            segs_4pct.len(),
            1,
            "4.0% dispersed mismatch must still be rejected by B3, got {segs_4pct:?}"
        );
        assert_eq!(segs_4pct[0].parent_sample, 0);
    }

    #[test]
    fn divergent_segments_distinguish_out_of_panel_from_missing_and_marker_deserts() {
        // 4 regions along a chromosome for 2 founders (flat model, 120 markers):
        //   [0..30): clean P0 (called)
        //   [30..60): all-missing target (pure missing gap -> NOT divergent)
        //   [60..90): observed target mismatching all founders (out-of-panel -> divergent #1)
        //   >= 2 Mb 0-marker physical desert between marker 89 and marker 90
        //   [90..120): observed target mismatching all founders (out-of-panel -> divergent #2)
        let n_markers = 120usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 2]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let mut pos = vec![0u64; n_markers];
        let mut cm = vec![0.0f64; n_markers];
        for m in 0..n_markers {
            let desert_shift = if m >= 90 { 2_000_000u64 } else { 0u64 };
            pos[m] = (m as u64 + 1) * 10_000 + desert_shift;
            cm[m] = m as f64 * 0.1;
            if m < 30 {
                let a = (m % 2) as u8;
                joint.set_allele(m, 0, Some(a));
                joint.set_allele(m, 1, Some(1 - a));
                joint.set_allele(m, 2, Some(a));
            } else if m < 60 {
                joint.set_allele(m, 0, Some(0));
                joint.set_allele(m, 1, Some(1));
                joint.set_allele(m, 2, None);
            } else {
                // Both founders carry 0, target carries 1 -> out-of-panel divergent.
                joint.set_allele(m, 0, Some(0));
                joint.set_allele(m, 1, Some(0));
                joint.set_allele(m, 2, Some(1));
            }
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, divs, _) = super::paint_chromosome_ancestry_with_divergent_cancellable(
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
        assert_eq!(segs.len(), 1, "only [0..30) should be called, got {segs:?}");
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[0].end_bp, pos[29]);

        assert_eq!(
            divs.len(),
            2,
            "expected 2 divergent blocks split by the 2 Mb desert (and excluding missing [30..60)), got {divs:?}"
        );
        assert_eq!(divs[0].start_bp, pos[60]);
        assert_eq!(divs[0].end_bp, pos[89]);
        assert_eq!(divs[0].n_markers, 30);
        assert_eq!(divs[1].start_bp, pos[90]);
        assert_eq!(divs[1].end_bp, pos[119]);
        assert_eq!(divs[1].n_markers, 30);
    }

    #[test]
    fn adaptive_wgs_recovers_noisy_in_panel_founder_while_rejecting_out_of_panel() {
        // High-density WGS-like chromosome: 12 balanced founders, 4,000 markers over
        // 20 cM (10 markers per 0.05 cM step -> 200 markers/cM).
        //   - Target 0 (noisy 1x imputed in-panel line): P0 on [0..2000) with 4.0%
        //     imputation error and P1 on [2000..4000) with 4.5% imputation error.
        //   - Target 1 (genuinely out-of-panel founder): independent alleles (~50%
        //     mismatch to every founder).
        // Under HaploidIbdConfig::default() (no manual --ancestry-error-rate tuning),
        // adaptive per-haplotype error estimation + LD-capped B3 must recover [P0, P1]
        // for Target 0 while still rejecting Target 1 completely to Uncalled.
        let n_parents = 12usize;
        let n_markers = 4_000usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 2]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 5_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.005).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let t0 = if m < 2_000 {
                let base = joint.allele(m, 0).unwrap();
                if m % 25 == 12 {
                    1 - base
                } else {
                    base
                } // 4.0% error
            } else {
                let base = joint.allele(m, 1).unwrap();
                if (m - 2_000) % 22 == 11 {
                    1 - base
                } else {
                    base
                } // ~4.5% error
            };
            let t1 = balanced_founder_allele(m, 99);
            joint.set_allele(m, n_parents, Some(t0));
            joint.set_allele(m, n_parents + 1, Some(t1));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, _) =
            paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
        let t0_segs: Vec<_> = segs.iter().filter(|s| s.target_sample == 0).collect();
        let t1_segs: Vec<_> = segs.iter().filter(|s| s.target_sample == 1).collect();
        assert_eq!(
            t0_segs.len(),
            2,
            "noisy 4%-4.5% in-panel WGS target must recover [P0, P1] under defaults, got {t0_segs:?}"
        );
        assert_eq!(t0_segs[0].parent_sample, 0);
        assert_eq!(t0_segs[1].parent_sample, 1);
        assert!(
            t1_segs.is_empty(),
            "genuinely out-of-panel target must still be rejected to Uncalled, got {t1_segs:?}"
        );
    }

    #[test]
    fn short_500kb_introgression_preserved_across_default_zero_and_sixteen_with_isolated_dense_step(
    ) {
        // Chip-like chromosome (400 markers, 0.025 cM/marker) with one isolated dense
        // hotspot step of 24 markers at [40..64) (same cM) exceeding default cap=16.
        // A true 500 kb 4-diagnostic-SNP P1 introgression on [200..216) must be
        // recovered identically under default (16), explicit 0, and explicit 16.
        let n_parents = 12usize;
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 31_250).collect();
        let mut cm = vec![0.0f64; n_markers];
        for m in 0..n_markers {
            cm[m] = if (40..64).contains(&m) {
                40.0 * 0.025
            } else {
                m as f64 * 0.025
            };
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let p0 = joint.allele(m, 0).unwrap();
            if (200..216).contains(&m) {
                let diag = m == 201 || m == 205 || m == 210 || m == 214;
                let p1 = if diag { 1 - p0 } else { p0 };
                joint.set_allele(m, 1, Some(p1));
                joint.set_allele(m, n_parents, Some(p1));
            } else {
                if m == 199 || m == 216 {
                    joint.set_allele(m, 1, Some(1 - p0));
                }
                joint.set_allele(m, n_parents, Some(p0));
            }
        }

        for cap in [HaploidIbdConfig::default().ancestry_step_max_markers, 0, 16] {
            let cfg = HaploidIbdConfig {
                ancestry_step_max_markers: cap,
                ..HaploidIbdConfig::default()
            };
            let (segs, _) =
                paint_chromosome_ancestry(&joint, &ref_layout, &tgt_layout, 0, &pos, &cm, &cfg);
            assert_eq!(
                segs.len(),
                3,
                "cap={cap}: 500 kb introgression must be recovered even with an isolated dense step, got {segs:?}"
            );
            assert_eq!(segs[0].parent_sample, 0);
            assert_eq!(segs[1].parent_sample, 1);
            assert_eq!(segs[2].parent_sample, 0);
        }
    }

    #[test]
    fn partial_ibs_out_of_panel_sample_does_not_inflate_adaptive_error_rate() {
        // 12 balanced founders, 1,000 markers over 50 cM (0.05 cM/marker).
        // Out-of-panel target shares moderate 4% mismatch IBS with P0 on only 30%
        // of the chromosome [0..300) and diverges (~50% mismatch) on [300..1000).
        // Requiring >= 50% qualifying in-panel coverage must prevent `hap_err_rate`
        // from inflating above base_err (0.0025), so B3/Viterbi still reject the
        // divergent 70% and do not soften rejection.
        let n_parents = 12usize;
        let n_markers = 1_000usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 50_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let tgt = if m < 300 {
                let base = joint.allele(m, 0).unwrap();
                if m % 25 == 12 {
                    1 - base
                } else {
                    base
                } // 4% accidental IBS
            } else {
                balanced_founder_allele(m, 77) // genuinely out-of-panel
            };
            joint.set_allele(m, n_parents, Some(tgt));
        }

        let hap_major = super::HaplotypeMajorBits::from_matrix(&joint, None).unwrap();
        let steps = super::build_genetic_step_ranges(&cm, &pos, 0.05);
        let cands: Vec<usize> = (0..n_parents).collect();
        let adapted = super::estimate_haplotype_adaptive_error_rate(
            &hap_major, n_parents, &cands, &steps, &cm, 0.0025,
        );
        assert!(
            (adapted - 0.0025).abs() < 1e-12,
            "30% accidental IBS must not inflate adaptive error rate above 0.0025, got {adapted}"
        );
    }

    #[test]
    fn fb_soft_posterior_splits_identical_founders_and_rejects_out_of_panel() {
        // 8 balanced founders over 200 markers (0.05 cM/marker = 10 cM):
        //   - P0 and P1 are identical (100% IBS) everywhere.
        //   - Target 0 matches P0/P1 everywhere -> soft posterior must split ~0.5 / ~0.5.
        //   - Target 1 is an out-of-panel founder -> Uncalled dominates, 0 called segments.
        let n_parents = 8usize;
        let n_markers = 200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 2]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            let p0 = balanced_founder_allele(m, 0);
            joint.set_allele(m, 0, Some(p0));
            joint.set_allele(m, 1, Some(p0)); // identical to P0
            for p in 2..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            joint.set_allele(m, n_parents, Some(p0));
            joint.set_allele(m, n_parents + 1, Some(balanced_founder_allele(m, 99)));
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, divs, bins) = super::paint_chromosome_ancestry_fb_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            None,
        )
        .unwrap();
        let t0_segs: Vec<_> = segs.iter().filter(|s| s.target_sample == 0).collect();
        let t1_segs: Vec<_> = segs.iter().filter(|s| s.target_sample == 1).collect();
        let t1_divs: Vec<_> = divs.iter().filter(|d| d.target_sample == 1).collect();
        assert!(!t0_segs.is_empty(), "in-panel target 0 must be called");
        assert!(
            t1_segs.is_empty(),
            "out-of-panel target 1 must be rejected to Uncalled, got {t1_segs:?}"
        );
        assert!(
            !t1_divs.is_empty(),
            "out-of-panel target 1 must emit divergent segment"
        );
        // Verify middle bin splits dosage evenly between identical founders P0 and P1.
        let mid_b = bins.bin_starts_bp.len() / 2;
        let lo = bins.bin_ptr[mid_b] as usize;
        let hi = bins.bin_ptr[mid_b + 1] as usize;
        let mut d0 = 0.0_f32;
        let mut d1 = 0.0_f32;
        for idx in lo..hi {
            if bins.sample_idx[idx] == 0 {
                if bins.parent_idx[idx] == 0 {
                    d0 = bins.dosage[idx];
                } else if bins.parent_idx[idx] == 1 {
                    d1 = bins.dosage[idx];
                }
            }
        }
        assert!(
            (d0 - 0.5).abs() < 0.05 && (d1 - 0.5).abs() < 0.05,
            "identical founders P0/P1 must split soft dosage ~0.5/0.5, got d0={d0}, d1={d1}"
        );
    }

    #[test]
    fn fb_unknown_prior_is_strictly_k_invariant_and_all_missing_emits_zero_dosage() {
        // Under zero emission evidence, Unknown posterior must stay exactly at
        // `FB_UNKNOWN_PRIOR` (0.05) regardless of whether K = 4, 24, or 64.
        let n_steps = 40usize;
        let d_morgan = vec![0.0005_f64; n_steps - 1];
        let obs_none = vec![false; n_steps];
        for &k in &[4usize, 24, 64] {
            let zero_emit = vec![0.0_f32; n_steps * k];
            let (gamma, step_jumps, step_weights) = super::run_fb_with_uncalled(
                &zero_emit,
                &obs_none,
                n_steps,
                k,
                &d_morgan,
                6.0,
                super::FB_UNKNOWN_PRIOR,
                true,
            );
            let n_states = k + 1;
            for t in [0, n_steps / 2, n_steps - 1] {
                let p_u = gamma[t * n_states + k] as f64;
                assert!(
                    (p_u - super::FB_UNKNOWN_PRIOR).abs() < 1e-5,
                    "K={k} step={t}: expected Unknown posterior {}, got {p_u}",
                    super::FB_UNKNOWN_PRIOR
                );
            }
            let tot_j: f64 = step_jumps.iter().sum();
            let tot_w: f64 = step_weights.iter().sum();
            assert_eq!(tot_j, 0.0, "unobserved steps must contribute 0 EM jumps");
            assert_eq!(tot_w, 0.0, "unobserved steps must contribute 0 EM weights");
        }

        // End-to-end: an all-missing target haplotype must emit 0 segments, 0 divergent,
        // and 0 soft dosages even with K = 24 founders.
        let n_parents = 24usize;
        let n_markers = 120usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();
        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            joint.set_allele(m, n_parents, None);
        }
        let cfg = HaploidIbdConfig::default();
        let (segs, divs, bins) = super::paint_chromosome_ancestry_fb_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            None,
        )
        .unwrap();
        assert!(segs.is_empty(), "all-missing target must emit 0 segments");
        assert!(divs.is_empty(), "all-missing target must emit 0 divergent");
        assert!(
            bins.dosage.is_empty(),
            "all-missing target must emit 0 soft dosages"
        );
    }

    #[test]
    fn fb_distinguishes_short_flanked_missing_gap_from_long_missing_gap_and_out_of_panel() {
        // 8 balanced founders over 200 markers (0.05 cM/marker = 10 cM):
        //   [0..40)    : clean P0
        //   [40..44)   : 4-marker (0.20 cM) short flanked missing gap -> bridged as P0
        //   [44..80)   : clean P0
        //   [80..110)  : 30-marker (1.50 cM) long missing gap -> masked (neither called nor divergent)
        //   [110..150) : clean P1
        //   [150..200) : observed out-of-panel haplotype -> emitted as DivergentSegment
        let n_parents = 8usize;
        let n_markers = 200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let tgt = if m < 40 || (44..80).contains(&m) {
                joint.allele(m, 0)
            } else if (40..44).contains(&m) || (80..110).contains(&m) {
                None
            } else if (110..150).contains(&m) {
                joint.allele(m, 1)
            } else {
                Some(balanced_founder_allele(m, 77))
            };
            joint.set_allele(m, n_parents, tgt);
        }

        let cfg = HaploidIbdConfig::default();
        let (segs, divs, bins) = super::paint_chromosome_ancestry_fb_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            None,
        )
        .unwrap();
        // Short flanked gap [40..44) bridges P0 into one segment [0..80);
        // long gap [80..110) splits P0 and P1 cleanly with zero soft dosage inside [pos[80]..pos[109]].
        assert_eq!(
            segs.len(),
            2,
            "expected [P0(bridged), P1] separated by long missing gap, got {segs:?}"
        );
        assert_eq!(segs[0].parent_sample, 0);
        assert_eq!(segs[1].parent_sample, 1);
        assert_eq!(
            divs.len(),
            1,
            "expected 1 out-of-panel divergent tail, got {divs:?}"
        );
        assert!(divs[0].start_bp >= pos[148]);
        // Verify all bins inside the long missing gap [pos[80]..pos[109]] are retained
        // with zero soft dosage entries and missing_mass == 1.0.
        for b in 0..bins.bin_starts_bp.len() {
            let s = bins.bin_starts_bp[b];
            let e = bins.bin_ends_bp[b];
            if s >= pos[80] && e <= pos[109] {
                assert_eq!(
                    bins.bin_ptr[b],
                    bins.bin_ptr[b + 1],
                    "long missing gap bin [{s}, {e}] must emit zero soft dosage entries"
                );
                assert!(
                    (bins.missing_mass[b * bins.n_target_samples] - 1.0).abs() < 1e-5,
                    "long missing gap bin [{s}, {e}] must record missing_mass=1.0"
                );
            }
        }
    }

    #[test]
    fn fb_near_background_raises_unknown_for_close_held_out_ancestry() {
        let n_markers = 1_280;
        let n_parents = 8;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let target_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 3]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 3, n_markers);
        let pos: Vec<u64> = (1..=n_markers as u64).map(|m| m * 1_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.005).collect();
        for m in 0..n_markers {
            for p in 0..n_parents {
                let allele = balanced_founder_allele(m, p / 2);
                let flip = p % 2 == 1 && m % 32 == 0;
                joint.set_allele(m, p, Some(allele ^ u8::from(flip)));
            }
            let founder = balanced_founder_allele(m, 0);
            joint.set_allele(m, n_parents, Some(founder));
            joint.set_allele(m, n_parents + 1, Some(founder ^ u8::from(m % 32 == 16)));
            joint.set_allele(m, n_parents + 2, None);
        }
        let paint = |enabled| {
            let config = HaploidIbdConfig {
                ancestry_step_cm: 0.20,
                fb_near_background: enabled,
                ..HaploidIbdConfig::default()
            };
            super::paint_chromosome_ancestry_fb_cancellable(
                &joint,
                &ref_layout,
                &target_layout,
                0,
                &pos,
                &cm,
                &config,
                None,
                None,
            )
            .unwrap()
            .2
        };
        let plain = paint(false);
        let near = paint(true);
        assert!(near.verify_mass_conservation(1e-5).is_ok());
        let unknown = |bins: &super::ChromosomeAncestryBinsSparse, sample| {
            bins.unknown_mass
                .chunks_exact(3)
                .map(|m| m[sample])
                .sum::<f32>()
                / bins.bin_starts_bp.len() as f32
        };
        let clean = unknown(&near, 0);
        let held_out = unknown(&near, 1);
        assert!(clean < 0.10, "exact founder Unknown={clean}");
        assert!(
            held_out > 1.1 * unknown(&plain, 1) && held_out > clean,
            "held-out Unknown={} -> {held_out}, exact founder={clean}",
            unknown(&plain, 1)
        );
        assert!(near.missing_mass.chunks_exact(3).all(|m| m[2] == 1.0));
    }

    #[test]
    fn fb_opt_in_bridge_requires_observed_confident_same_founder_flanks() {
        let n_markers = 840;
        let n_parents = 8;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let target_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 2]);
        let mut joint = BitHaplotypeMatrix::new(n_parents + 2, n_markers);
        let pos: Vec<u64> = (1..=n_markers as u64).map(|m| m * 1_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.01).collect();
        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            if m >= 40 && !(200..350).contains(&m) && !(470..700).contains(&m) {
                joint.set_allele(m, n_parents, joint.allele(m, 0));
                let other = usize::from(m >= 350);
                joint.set_allele(m, n_parents + 1, joint.allele(m, other));
            } else {
                joint.set_allele(m, n_parents, None);
                joint.set_allele(m, n_parents + 1, None);
            }
        }
        let paint = |enabled| {
            let config = HaploidIbdConfig {
                ancestry_step_cm: 0.1,
                fb_bridge_same_founder_gaps: enabled,
                ..HaploidIbdConfig::default()
            };
            super::paint_chromosome_ancestry_fb_cancellable(
                &joint,
                &ref_layout,
                &target_layout,
                0,
                &pos,
                &cm,
                &config,
                None,
                None,
            )
            .unwrap()
            .2
        };
        let default = paint(false);
        let bridged = paint(true);
        assert_eq!(default.bin_starts_bp, bridged.bin_starts_bp);
        assert_eq!(default.bin_ends_bp, bridged.bin_ends_bp);
        assert!(bridged.verify_mass_conservation(1e-5).is_ok());
        for (site, expected) in [
            (20_000, [1.0, 1.0]),
            (275_000, [0.0, 1.0]),
            (580_000, [1.0, 1.0]),
        ] {
            let b = bridged.bin_ends_bp.partition_point(|&end| end < site);
            assert_eq!(
                &default.missing_mass[2 * b..2 * b + 2],
                &[1.0, 1.0],
                "{site}"
            );
            assert_eq!(&bridged.missing_mass[2 * b..2 * b + 2], &expected, "{site}");
        }
    }

    #[test]
    fn fb_exact_joint_em_excludes_unknown_and_accounts_for_self_resampling() {
        // 100 steps (d_morgan = 0.01 M/step => 1.0 M total), K = 2 founders:
        //   - Steps 0..50: founder 0 strongly supported (+20 vs -20)
        //   - Steps 50..100: founder 1 strongly supported (-20 vs +20)
        // True distinct switch count = 1 over 0.99 M; with K = 2, self-resampling
        // doubles the latent jump rate (expected jumps ~ 1 / (1 - 1/2) = 2 over ~0.99 M).
        // Adding a 100-step out-of-panel tail (-20 for all founders) must NOT inflate
        // `exp_kk_jumps` or `kk_morgan`.
        let k = 2usize;
        let run_case = |extra_oop: usize| {
            let n_steps = 100 + extra_oop;
            let d_morgan = vec![0.01_f64; n_steps - 1];
            let obs = vec![true; n_steps];
            let mut emit = vec![0.0_f32; n_steps * k];
            for t in 0..n_steps {
                if t < 50 {
                    emit[t * k] = 20.0;
                    emit[t * k + 1] = -20.0;
                } else if t < 100 {
                    emit[t * k] = -20.0;
                    emit[t * k + 1] = 20.0;
                } else {
                    emit[t * k] = -20.0;
                    emit[t * k + 1] = -20.0;
                }
            }
            super::run_fb_with_uncalled(
                &emit,
                &obs,
                n_steps,
                k,
                &d_morgan,
                2.0,
                super::FB_UNKNOWN_PRIOR,
                true,
            )
        };
        let (_, sj_clean, sw_clean) = run_case(0);
        let (_, sj_oop, sw_oop) = run_case(100);
        let jumps_clean: f64 = sj_clean.iter().sum();
        let m_clean: f64 = sw_clean.iter().map(|&w| w * 0.01).sum();
        let jumps_oop: f64 = sj_oop.iter().sum();
        let m_oop: f64 = sw_oop.iter().map(|&w| w * 0.01).sum();
        assert!(
            (m_clean - 0.99).abs() < 0.02,
            "clean in-panel Morgan should be ~0.99, got {m_clean}"
        );
        assert!(
            (m_oop - m_clean).abs() < 0.02,
            "out-of-panel tail must not inflate kk_morgan: clean={m_clean}, oop={m_oop}"
        );
        assert!(
            (jumps_oop - jumps_clean).abs() < 0.05,
            "out-of-panel tail must not inflate exp_kk_jumps: clean={jumps_clean}, oop={jumps_oop}"
        );
        // With K=2 and 1 observed switch + self-resampling across 98 stay steps at g=2.0,
        // expected latent jumps must strictly exceed 1.0 (accounting for self-resampling).
        assert!(
            jumps_clean > 1.5,
            "exact data-augmentation E-step must include self-resampling (>1.5), got {jumps_clean}"
        );
    }

    #[test]
    fn fb_exact_1d_m_step_strictly_improves_q_over_small_distance_ratio() {
        // Non-saturated 3-window counterexample (d_morgan = [0.06, 0.12] M, P0 -> P1 -> P1,
        // initial g = 3.0) where the small-distance ratio `sum(J) / sum(W * dm)` under-shoots
        // the exact bounded 1D maximum of Q(g).
        let k = 2usize;
        let n_steps = 3usize;
        let d_morgan = vec![0.06_f64, 0.12_f64];
        let obs = vec![true; n_steps];
        let emit = vec![20.0_f32, -20.0, -20.0, 20.0, -20.0, 20.0];
        let (_, sj, sw) = super::run_fb_with_uncalled(
            &emit,
            &obs,
            n_steps,
            k,
            &d_morgan,
            3.0,
            super::FB_UNKNOWN_PRIOR,
            true,
        );
        let tot_j: f64 = sj.iter().sum();
        let tot_m: f64 = sw.iter().zip(d_morgan.iter()).map(|(&w, &dm)| w * dm).sum();
        let g_ratio = (tot_j / tot_m).clamp(1.0, 25.0);
        let g_exact = super::maximize_in_panel_recomb_g(&sj, &sw, &d_morgan, 1.0, 25.0);
        let q_ratio = super::eval_in_panel_recomb_q(&sj, &sw, &d_morgan, g_ratio);
        let q_exact = super::eval_in_panel_recomb_q(&sj, &sw, &d_morgan, g_exact);
        assert!(
            q_exact > q_ratio + 1e-4,
            "exact 1D M-step must strictly improve Q(g) over ratio approx: g_ratio={g_ratio:.4} (Q={q_ratio:.6}) vs g_exact={g_exact:.4} (Q={q_exact:.6})"
        );

        // Piecewise breakpoint optimality check: with mixed distances where one step clamps
        // at rho = 0.5 around g = ln(2)/0.47635 ≈ 1.45513, piecewise optimization must find
        // the true global maximum across all clamping kinks (no worse than a 5,000-point grid).
        let dm_kink = vec![0.47635_f64, 0.05_f64];
        let j_kink = vec![0.70_f64, 0.05_f64];
        let w_kink = vec![1.0_f64, 2.0_f64];
        let g_opt = super::maximize_in_panel_recomb_g(&j_kink, &w_kink, &dm_kink, 1.0, 25.0);
        let q_opt = super::eval_in_panel_recomb_q(&j_kink, &w_kink, &dm_kink, g_opt);
        let mut q_dense_best = f64::NEG_INFINITY;
        for i in 0..=5000 {
            let g = 1.0 + 24.0 * (i as f64 / 5000.0);
            let q = super::eval_in_panel_recomb_q(&j_kink, &w_kink, &dm_kink, g);
            if q > q_dense_best {
                q_dense_best = q;
            }
        }
        let g_kink_bp = std::f64::consts::LN_2 / dm_kink[0];
        let q_kink_bp = super::eval_in_panel_recomb_q(&j_kink, &w_kink, &dm_kink, g_kink_bp);
        assert!(
            q_opt + 1e-9 >= q_dense_best.max(q_kink_bp),
            "piecewise M-step must not miss clamping-kink optimum: g_opt={g_opt:.6} (Q={q_opt:.8}) vs dense={q_dense_best:.8}, kink={q_kink_bp:.8}"
        );
    }

    #[test]
    fn fb_fixed_bp_grid_preserves_empty_bins_and_masks_unflanked_edges() {
        // 3-marker counterexample across an empty genetic gap [0.10, 1.00) cM:
        //   marker 0: bp=10_000,    cm=0.00 (bin 0: 0.00..0.05 cM)
        //   marker 1: bp=70_000,    cm=0.06 (bin 1: 0.05..0.10 cM)
        //   marker 2: bp=1_020_000, cm=1.01 (bin 20: 1.00..1.05 cM)
        // With a linear 1 cM/Mb GeneticMap (bp=10_000 at 0.00 cM -> bp=1_060_000 at 1.05 cM):
        //   - bin 1 (0.05..0.10 cM) must have exact bp bounds [60_000, 109_999],
        //     NOT stretched to 1_019_999.
        //   - bins 2..20 (18 empty bins spanning 0.90 cM >= 0.50 cM) must be explicitly
        //     instantiated with m_start == m_end.
        let mut map = super::GeneticMap::constant(1.0);
        map.chrom_points
            .insert("chr1".to_string(), vec![(10_000, 0.0), (1_060_000, 1.05)]);
        let pos = vec![10_000u64, 70_000, 1_020_000];
        let cm = vec![0.00_f64, 0.06, 1.01];
        let steps = super::build_common_genetic_grid_steps(&cm, &pos, 0.05, Some((&map, "chr1")));
        assert_eq!(
            steps.len(),
            21,
            "expected all 21 bins 0..=20 including 18 empty bins"
        );
        assert_eq!(steps[1].m_start, 1);
        assert_eq!(steps[1].m_end, 2);
        assert_eq!(steps[1].start_bp, 60_000);
        assert_eq!(steps[1].end_bp, 109_999);
        for b in 2..20 {
            assert_eq!(
                steps[b].m_start, steps[b].m_end,
                "intermediate bin {b} must be explicitly empty"
            );
        }

        // Verify 100% physical containment across all 3 edge cases:
        //   (a) chromosome start clamped to 0 cM (SNPs before first anchor bp0),
        //   (b) rounding boundary between interpolate_cm and invert_cm_to_bp,
        //   (c) trailing genetic-map plateau (last two anchors share cm_last).
        let mut edge_map = super::GeneticMap::constant(1.0);
        edge_map.chrom_points.insert(
            "chrE".to_string(),
            vec![
                (150_000, 0.0),
                (450_000, 0.17),
                (1_200_000, 0.50),
                (2_800_000, 0.50),
            ],
        );
        let edge_pos: Vec<u64> = (1..=300).map(|i| i * 10_000).collect();
        let edge_cm: Vec<f64> = edge_pos
            .iter()
            .map(|&bp| edge_map.interpolate_cm("chrE", bp))
            .collect();
        let edge_steps = super::build_common_genetic_grid_steps(
            &edge_cm,
            &edge_pos,
            0.05,
            Some((&edge_map, "chrE")),
        );
        let mut seen = 0usize;
        for (idx, s) in edge_steps.iter().enumerate() {
            assert_eq!(
                s.m_start, seen,
                "bin {idx} must form a contiguous partition"
            );
            seen = s.m_end;
            for m in s.m_start..s.m_end {
                assert!(
                    edge_pos[m] >= s.start_bp && edge_pos[m] <= s.end_bp,
                    "SNP {m} (bp={}) fell outside assigned bin {idx} [{}, {}]",
                    edge_pos[m],
                    s.start_bp,
                    s.end_bp
                );
            }
        }
        assert_eq!(
            seen,
            edge_pos.len(),
            "every SNP must be assigned to exactly one bin"
        );

        // Verify zero-width half-open bins (adjacent cM boundaries inverting to the same
        // integer bp) are skipped rather than exported as overlapping 1-bp intervals.
        let mut zw_map = super::GeneticMap::constant(1.0);
        zw_map.chrom_points.insert(
            "chrZ".to_string(),
            vec![(1_000, 0.0), (1_000, 0.15), (200_000, 0.25)],
        );
        let zw_pos = vec![1_000u64, 50_000, 150_000];
        let zw_cm: Vec<f64> = zw_pos
            .iter()
            .map(|&bp| zw_map.interpolate_cm("chrZ", bp))
            .collect();
        let zw_steps =
            super::build_common_genetic_grid_steps(&zw_cm, &zw_pos, 0.05, Some((&zw_map, "chrZ")));
        for pair in zw_steps.windows(2) {
            assert!(
                pair[0].end_bp < pair[1].start_bp,
                "exported bins must be strictly non-overlapping, got [{}, {}] and [{}, {}]",
                pair[0].start_bp,
                pair[0].end_bp,
                pair[1].start_bp,
                pair[1].end_bp
            );
        }

        // Verify end-to-end: a short 2-marker unflanked chromosome-edge missing run is
        // always masked (no dosage extrapolation beyond observed endpoints).
        let n_parents = 8usize;
        let n_markers = 60usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos2: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 50_000).collect();
        let cm2: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();
        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            let tgt = if m < 2 { None } else { joint.allele(m, 0) };
            joint.set_allele(m, n_parents, tgt);
        }
        let cfg = HaploidIbdConfig::default();
        let (segs, _, bins) = super::paint_chromosome_ancestry_fb_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos2,
            &cm2,
            &cfg,
            None,
            None,
        )
        .unwrap();
        assert!(!segs.is_empty(), "observed interior must still be called");
        assert!(
            segs[0].start_bp >= pos2[2],
            "unflanked 2-marker chromosome-edge missingness must be masked, got start_bp={}",
            segs[0].start_bp
        );
        for b in 0..bins.bin_starts_bp.len() {
            if bins.bin_starts_bp[b] < pos2[2] {
                assert_eq!(
                    bins.bin_ptr[b],
                    bins.bin_ptr[b + 1],
                    "unflanked edge bin [{}, {}] must emit zero soft dosage",
                    bins.bin_starts_bp[b],
                    bins.bin_ends_bp[b]
                );
                assert!(
                    (bins.missing_mass[b * bins.n_target_samples] - 1.0).abs() < 1e-5,
                    "unflanked edge bin must record missing_mass=1.0"
                );
            }
        }
    }

    #[test]
    fn fb_mass_conservation_holds_across_inbred_diploid_unknown_and_masked() {
        // Mix of diploid heterozygous/partially-masked sample and inbred/out-of-panel samples:
        //   - Sample 0 (diploid): hap0 = P0 everywhere, hap1 = P1 in [0..50) and missing in [50..100)
        //   - Sample 1 (diploid): hap0 = out-of-panel everywhere, hap1 = P2 in [0..50) and P0 in [50..100)
        //   - Sample 2 (diploid): both haps all-missing
        let n_parents = 8usize;
        let n_markers = 100usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![false, false, false]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 20_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            // Sample 0 (haps n_parents, n_parents + 1)
            joint.set_allele(m, n_parents, joint.allele(m, 0));
            joint.set_allele(
                m,
                n_parents + 1,
                if m < 50 { joint.allele(m, 1) } else { None },
            );
            // Sample 1 (haps n_parents + 2, n_parents + 3)
            joint.set_allele(m, n_parents + 2, Some(balanced_founder_allele(m, 77)));
            joint.set_allele(
                m,
                n_parents + 3,
                if m < 50 {
                    joint.allele(m, 2)
                } else {
                    joint.allele(m, 0)
                },
            );
            // Sample 2 (haps n_parents + 4, n_parents + 5): all missing
            joint.set_allele(m, n_parents + 4, None);
            joint.set_allele(m, n_parents + 5, None);
        }

        let cfg = HaploidIbdConfig::default();
        let (_, _, bins) = super::paint_chromosome_ancestry_fb_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            None,
        )
        .unwrap();
        assert!(bins.has_mass_conservation());
        let max_err = bins.verify_mass_conservation(1e-4).unwrap();
        assert!(max_err <= 1e-4, "expected max_err <= 1e-4, got {max_err}");

        // Check mid-late bin (in [50..100)): sample 0 has missing_mass = 0.5, sample 1 has unknown_mass ~ 0.5,
        // sample 2 has missing_mass = 1.0.
        let late_b = bins.bin_starts_bp.len() * 3 / 4;
        let base = late_b * bins.n_target_samples;
        assert!(
            (bins.missing_mass[base] - 0.5).abs() < 1e-5,
            "sample 0 half-masked diploid must have missing_mass=0.5, got {}",
            bins.missing_mass[base]
        );
        assert!(
            bins.unknown_mass[base + 1] > 0.35,
            "sample 1 half-OOP diploid must have unknown_mass > 0.35, got {}",
            bins.unknown_mass[base + 1]
        );
        assert!(
            (bins.missing_mass[base + 2] - 1.0).abs() < 1e-5,
            "sample 2 all-missing must have missing_mass=1.0, got {}",
            bins.missing_mass[base + 2]
        );

        // Verify mass conservation validator explicitly rejects NaN in dosage or mass arrays.
        let mut nan_bins = bins.clone();
        nan_bins.unknown_mass[0] = f32::NAN;
        assert!(
            nan_bins.verify_mass_conservation(1e-3).is_err(),
            "verify_mass_conservation must reject NaN in unknown_mass"
        );
        let mut nan_dosage = bins;
        if let Some(first_d) = nan_dosage.dosage.first_mut() {
            *first_d = f32::NAN;
            assert!(
                nan_dosage.verify_mass_conservation(1e-3).is_err(),
                "verify_mass_conservation must reject NaN in dosage"
            );
        }
    }

    #[test]
    fn fb_viterbi_gate_projects_divergent_overlap_and_preserves_mass_conservation() {
        // 1) Unit check on exact physical overlap projection helper:
        //    grid bin [1001, 2000] (width 1000 bp) overlapped by divergent [1501, 3000] -> 0.50.
        let ov = super::compute_viterbi_divergent_overlap_frac(&[(1501, 3000)], 1001, 2000);
        assert!((ov - 0.5).abs() < 1e-6, "expected 0.5 overlap, got {ov}");
        let ov_none = super::compute_viterbi_divergent_overlap_frac(&[(2001, 3000)], 1001, 2000);
        assert_eq!(ov_none, 0.0);
        let ov_full = super::compute_viterbi_divergent_overlap_frac(&[(500, 2500)], 1001, 2000);
        assert_eq!(ov_full, 1.0);

        // 2) End-to-end diploid + inbred Viterbi-gated FB:
        //   - Sample 0 (diploid): hap0 = P0 everywhere, hap1 = out-of-panel everywhere
        //   - Sample 1 (inbred): P1 in [0..60), long missing gap in [60..90), out-of-panel in [90..160)
        let n_parents = 8usize;
        let n_markers = 160usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_parents]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![false, true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 20_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_parents {
                joint.set_allele(m, p, Some(balanced_founder_allele(m, p)));
            }
            // Sample 0 (diploid: haps n_parents, n_parents + 1)
            joint.set_allele(m, n_parents, joint.allele(m, 0));
            joint.set_allele(m, n_parents + 1, Some(balanced_founder_allele(m, 88)));
            // Sample 1 (inbred: hap n_parents + 2)
            let s1 = if m < 60 {
                joint.allele(m, 1)
            } else if m < 90 {
                None
            } else {
                Some(balanced_founder_allele(m, 99))
            };
            joint.set_allele(m, n_parents + 2, s1);
        }

        let mut cfg = HaploidIbdConfig::default();
        cfg.fb_viterbi_gate = true;
        let (segs, divs, bins) = super::paint_chromosome_ancestry_fb_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            None,
        )
        .unwrap();
        assert!(!segs.is_empty(), "in-panel tracts must remain called");
        assert!(
            !divs.is_empty(),
            "Viterbi-gated FB must emit Viterbi DivergentSegments for out-of-panel tracts"
        );
        assert!(bins.has_mass_conservation());
        assert!(
            bins.verify_mass_conservation(1e-4).unwrap() <= 1e-4,
            "Viterbi-gated FB must strictly preserve mass conservation == 1.0"
        );

        // Verify all-zero bins in the missing gap [pos[60]..pos[89]] for sample 1 stay missing_mass=1.0
        // (never reclassified as unknown_mass) and are retained with coordinates.
        let mut checked_missing = 0usize;
        let mut checked_oop = 0usize;
        for b in 0..bins.bin_starts_bp.len() {
            let s_bp = bins.bin_starts_bp[b];
            let e_bp = bins.bin_ends_bp[b];
            let base = b * bins.n_target_samples;
            if s_bp >= pos[65] && e_bp <= pos[84] {
                assert!(
                    (bins.missing_mass[base + 1] - 1.0).abs() < 1e-5,
                    "sample 1 missing gap must stay missing_mass=1.0, got {}",
                    bins.missing_mass[base + 1]
                );
                assert!(
                    bins.unknown_mass[base + 1] < 1e-5,
                    "missing gap must not be turned into unknown_mass"
                );
                checked_missing += 1;
            }
            if s_bp >= pos[110] && e_bp <= pos[145] {
                // Sample 0: hap0 is P0 (weight 0.5), hap1 is Viterbi-gated OOP (weight 0.5 -> unknown_mass)
                assert!(
                    bins.unknown_mass[base] >= 0.45,
                    "diploid sample 0 half-OOP must have unknown_mass >= 0.45, got {}",
                    bins.unknown_mass[base]
                );
                // Sample 1: inbred OOP -> unknown_mass ~ 1.0
                assert!(
                    bins.unknown_mass[base + 1] >= 0.90,
                    "inbred sample 1 OOP must have unknown_mass >= 0.90, got {}",
                    bins.unknown_mass[base + 1]
                );
                checked_oop += 1;
            }
        }
        assert!(checked_missing > 0 && checked_oop > 0);

        // Verify hard AncestrySegments and Viterbi DivergentSegments are strictly disjoint
        // on every (target_sample, hap) so postibd never double-counts boundary bases.
        for seg in &segs {
            for div in &divs {
                if seg.target_sample == div.target_sample && seg.hap == div.hap {
                    assert!(
                        seg.end_bp < div.start_bp || div.end_bp < seg.start_bp,
                        "hard segment [{}, {}] overlaps divergent segment [{}, {}] on sample={} hap={}",
                        seg.start_bp,
                        seg.end_bp,
                        div.start_bp,
                        div.end_bp,
                        seg.target_sample,
                        seg.hap
                    );
                }
            }
        }
    }

    #[test]
    fn oop_missing_credit_ab_toggle_blocks_sparse_oop_override_of_known_founder() {
        assert!((super::parse_oop_emit_ratio(None, 0.75) - 0.75).abs() < 1e-6);
        assert!((super::parse_oop_emit_ratio(Some(""), 0.75) - 0.75).abs() < 1e-6);
        assert!((super::parse_oop_emit_ratio(Some("0"), 0.75) - 0.0).abs() < 1e-6);
        assert!((super::parse_oop_emit_ratio(Some(" 0.5 "), 0.0) - 0.5).abs() < 1e-6);
        assert!((super::parse_oop_emit_ratio(Some("1.5"), 0.0) - 1.0).abs() < 1e-6);
        assert!((super::parse_oop_emit_ratio(Some("-0.2"), 0.75) - 0.0).abs() < 1e-6);
        assert!((super::parse_oop_emit_ratio(Some("bad"), 0.75) - 0.75).abs() < 1e-6);

        // 2 known founders + 1 active OOP candidate across 10 steps of 16 markers each.
        // Per step (flat +0.7 / -4.5 model):
        //   - Known Founder 0: 16/16 observed, 15 match + 1 mismatch -> raw = 6.0, info = 11.2
        //   - Known Founder 1: 16/16 observed, 16 mismatch -> raw = -72.0
        //   - OOP candidate: only 4/16 observed (25% info), 4/4 match -> raw = 2.8, info = 2.8
        // With credit=0.75: OOP emits 2.8 + 0.75 * 8.4 = 9.1 > 6.0 (overrides Founder 0).
        // With credit=0.0 (or min_info_ratio=0.5): OOP emits 2.8 (or 0.0) < 6.0 (Founder 0 wins).
        let n_known = 2usize;
        let n_markers = 160usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known + 1]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 10_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| (m as f64) * 0.0625).collect();

        for m in 0..n_markers {
            let tgt = (m % 2) as u8;
            let f0 = if (m % 16) == 15 { 1 - tgt } else { tgt };
            joint.set_allele(m, 0, Some(f0));
            joint.set_allele(m, 1, Some(1 - tgt));
            if (m % 16) < 4 {
                joint.set_allele(m, 2, Some(tgt));
            } else {
                joint.set_allele(m, 2, None);
            }
            joint.set_allele(m, 3, Some(tgt));
        }

        let scope = super::OopScope {
            start_sample_idx: n_known as u32,
            start_hap_col: n_known,
            state_active_bp_ranges: vec![vec![(0, *pos.last().unwrap())]],
        };
        let cfg = HaploidIbdConfig {
            ancestry_step_cm: 1.0,
            ancestry_step_max_markers: 0,
            ..HaploidIbdConfig::default()
        };

        let (segs_legacy_credit, _, _) =
            super::paint_chromosome_ancestry_with_divergent_with_opts_impl(
                &joint,
                &ref_layout,
                &tgt_layout,
                0,
                &pos,
                &cm,
                &cfg,
                None,
                true,
                Some(&scope),
                super::OopEmitOptions {
                    missing_credit_ratio: super::DEFAULT_FOUNDER_MISSING_CREDIT_RATIO,
                    min_info_ratio: 0.0,
                },
                false,
            )
            .expect("legacy credit");
        assert_eq!(segs_legacy_credit.len(), 1);
        assert_eq!(segs_legacy_credit[0].parent_sample, n_known as u32);

        let (segs_default, _, _) = super::paint_chromosome_ancestry_with_divergent_with_opts_impl(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            true,
            Some(&scope),
            super::OopEmitOptions::default(),
            false,
        )
        .expect("default no-credit");
        assert_eq!(segs_default.len(), 1);
        assert_eq!(segs_default[0].parent_sample, 0);

        let (segs_min_info, _, _) = super::paint_chromosome_ancestry_with_divergent_with_opts_impl(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            true,
            Some(&scope),
            super::OopEmitOptions {
                missing_credit_ratio: 0.0,
                min_info_ratio: 0.5,
            },
            false,
        )
        .expect("no credit + min info ratio");
        assert_eq!(segs_min_info.len(), 1);
        assert_eq!(segs_min_info[0].parent_sample, 0);
    }

    #[test]
    fn scoped_gibbs_fb_matches_exact_exhaustive_whole_path_enumeration_with_oop_scope_and_slot_reuse(
    ) {
        // 6 steps, 4 candidate states + 1 Uncalled state (index 4):
        //   - states 0, 1: always-active known founders
        //   - state 2: OOP lineage A (active only on steps 1..=3)
        //   - state 3: OOP lineage B reusing the same OOP_1 slot (active only on steps 3..=5)
        // This explicitly tests mid-chromosome scope entry (t=1, t=3), scope exit (t=4 for state 2),
        // and distinct-lineage switching across a reused OOP_k output slot.
        let n_steps = 6usize;
        let k = 4usize;
        let n_states = k + 1;
        let neg_inf = f32::NEG_INFINITY;
        #[rustfmt::skip]
        let dp_emits: Vec<f32> = vec![
            // t=0: states 2 and 3 inactive
             1.2,  1.2, neg_inf, neg_inf,
            // t=1: state 2 enters scope
            -0.5,  0.3,     2.8, neg_inf,
            // t=2: state 2 dominates
            -1.0, -0.4,     2.5, neg_inf,
            // t=3: state 2 about to leave, state 3 enters scope
            -0.2,  0.4,     1.9,     2.1,
            // t=4: state 2 inactive (left scope), state 3 active
             0.1, -0.3, neg_inf,     2.6,
            // t=5: state 3 active alongside known founders
             0.9,  0.6, neg_inf,     1.4,
        ];

        for sw in [2.5_f32, 12.0_f32] {
            let got = super::run_scoped_gibbs_fb(&dp_emits, n_steps, k, sw);
            assert_eq!(got.len(), n_steps * n_states);

            // Brute-force enumerate all 5^6 = 15,625 paths under the exact whole-path Gibbs energy.
            let total_paths = n_states.pow(n_steps as u32);
            let mut path_scores = Vec::with_capacity(total_paths);
            let mut path_states = Vec::with_capacity(total_paths);
            let mut max_score = f64::NEG_INFINITY;
            for mut code in 0..total_paths {
                let mut seq = [0usize; 6];
                for t in 0..n_steps {
                    seq[t] = code % n_states;
                    code /= n_states;
                }
                let mut score = 0.0_f64;
                let mut valid = true;
                for t in 0..n_steps {
                    let s = seq[t];
                    let e = if s < k {
                        dp_emits[t * k + s] as f64
                    } else {
                        0.0
                    };
                    if !e.is_finite() {
                        valid = false;
                        break;
                    }
                    score += e;
                    if t > 0 && seq[t] != seq[t - 1] {
                        score -= sw as f64;
                    }
                }
                if valid {
                    if score > max_score {
                        max_score = score;
                    }
                    path_scores.push(score);
                    path_states.push(seq);
                }
            }

            let mut z = 0.0_f64;
            let mut exact = vec![0.0_f64; n_steps * n_states];
            for (&sc, seq) in path_scores.iter().zip(path_states.iter()) {
                let w = (sc - max_score).exp();
                z += w;
                for t in 0..n_steps {
                    exact[t * n_states + seq[t]] += w;
                }
            }
            for t in 0..n_steps {
                let mut row_sum = 0.0_f64;
                for s in 0..n_states {
                    let ex = exact[t * n_states + s] / z;
                    let g = got[t * n_states + s] as f64;
                    row_sum += g;
                    assert!(
                        (g - ex).abs() < 1e-6,
                        "sw={sw} t={t} s={s}: got={g:.9} exact={ex:.9} diff={:.3e}",
                        (g - ex).abs()
                    );
                }
                assert!(
                    (row_sum - 1.0).abs() < 1e-5,
                    "row sum must be 1, got {row_sum}"
                );
            }
            // Inactive states must have strictly zero marginal probability.
            assert_eq!(got[0 * n_states + 2], 0.0);
            assert_eq!(got[0 * n_states + 3], 0.0);
            assert_eq!(got[4 * n_states + 2], 0.0);
            assert_eq!(got[5 * n_states + 2], 0.0);
        }

        // Verify per-step transition-row normalization would distort boundary marginals at sw=2.5,
        // confirming why whole-path Gibbs normalization is required across scope boundaries.
        let sw = 2.5_f64;
        let got = super::run_scoped_gibbs_fb(&dp_emits, n_steps, k, sw as f32);
        let total_paths = n_states.pow(n_steps as u32);
        let active_count =
            |t: usize| -> usize { (0..k).filter(|&c| dp_emits[t * k + c].is_finite()).count() + 1 };
        let mut row_norm_exact = vec![0.0_f64; n_steps * n_states];
        let mut rn_scores = Vec::new();
        let mut rn_seqs = Vec::new();
        let mut rn_max = f64::NEG_INFINITY;
        for mut code in 0..total_paths {
            let mut seq = [0usize; 6];
            for t in 0..n_steps {
                seq[t] = code % n_states;
                code /= n_states;
            }
            let mut score = 0.0_f64;
            let mut valid = true;
            for t in 0..n_steps {
                let s = seq[t];
                let e = if s < k {
                    dp_emits[t * k + s] as f64
                } else {
                    0.0
                };
                if !e.is_finite() {
                    valid = false;
                    break;
                }
                score += e;
                if t > 0 {
                    let prev = seq[t - 1];
                    let prev_alive = prev == k || dp_emits[t * k + prev].is_finite();
                    let n_act = active_count(t) as f64;
                    let denom = if prev_alive {
                        (1.0 + (n_act - 1.0) * (-sw).exp()).ln()
                    } else {
                        (n_act * (-sw).exp()).ln()
                    };
                    let tr = if s == prev { 0.0 } else { -sw } - denom;
                    score += tr;
                }
            }
            if valid {
                if score > rn_max {
                    rn_max = score;
                }
                rn_scores.push(score);
                rn_seqs.push(seq);
            }
        }
        let mut z_rn = 0.0_f64;
        for (&sc, seq) in rn_scores.iter().zip(rn_seqs.iter()) {
            let w = (sc - rn_max).exp();
            z_rn += w;
            for t in 0..n_steps {
                row_norm_exact[t * n_states + seq[t]] += w;
            }
        }
        let max_scope_diff = (0..n_steps * n_states)
            .map(|i| (got[i] as f64 - row_norm_exact[i] / z_rn).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_scope_diff > 1e-2,
            "counterexample must separate whole-path Gibbs from per-step row normalization, got diff={max_scope_diff}"
        );
    }

    #[test]
    fn viterbi_emit_posterior_preserves_mass_conservation_missing_unknown_ties_and_oop_slot_coalescing(
    ) {
        // 8 known founders (F0 and F1 identical on [0..40) for IBS tie, distinct on [40..160))
        // + 2 distinct scoped OOP lineage haplotypes sharing the SAME output track slot (parent_sample = 8).
        let n_known = 8usize;
        let n_markers = 160usize;
        let mut ref_inbred = vec![true; n_known];
        // Sample index 8 is non-inbred (2 hap columns: cols 8 and 9 -> lineage A and lineage B
        // sharing the same parent_sample=8 slot).
        ref_inbred.push(false);
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(ref_inbred);
        assert_eq!(ref_layout.total_haps, n_known + 2);
        assert_eq!(ref_layout.hap_to_sample[n_known].0, n_known as u32);
        assert_eq!(ref_layout.hap_to_sample[n_known + 1].0, n_known as u32);

        // 4 targets:
        //   - S0 (diploid): hap0 = F0 (tied with F1 on [0..40)); hap1 = F2 on [0..60), unflanked edge missing [60..160)
        //   - S1 (inbred): F3 on [0..50), long missing gap [50..85), rejected out-of-panel [85..160)
        //   - S2 (inbred): all-missing
        //   - S3 (inbred): F4 [0..20), OOP_1 lineage A [20..70), OOP_1 lineage B [70..130), F4 [130..160)
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![false, true, true, true]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers).map(|m| (m as u64 + 1) * 20_000).collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for p in 0..n_known {
                let a = if p == 1 && m < 40 {
                    balanced_founder_allele(m, 0)
                } else {
                    balanced_founder_allele(m, p)
                };
                joint.set_allele(m, p, Some(a));
            }
            // OOP_1 lineage A (col 8) and lineage B (col 9): distinct out-of-panel patterns
            joint.set_allele(m, n_known, Some(balanced_founder_allele(m, 55)));
            joint.set_allele(m, n_known + 1, Some(balanced_founder_allele(m, 66)));

            let base_t = ref_layout.total_haps;
            // S0 hap0 (base_t + 0), S0 hap1 (base_t + 1)
            joint.set_allele(m, base_t, joint.allele(m, 0));
            joint.set_allele(
                m,
                base_t + 1,
                if m < 60 { joint.allele(m, 2) } else { None },
            );
            // S1 (base_t + 2)
            let s1 = if m < 50 {
                joint.allele(m, 3)
            } else if m < 85 {
                None
            } else {
                Some(balanced_founder_allele(m, 99))
            };
            joint.set_allele(m, base_t + 2, s1);
            // S2 (base_t + 3): all missing
            joint.set_allele(m, base_t + 3, None);
            // S3 (base_t + 4)
            let s3 = if m < 20 || m >= 130 {
                joint.allele(m, 4)
            } else if m < 70 {
                joint.allele(m, n_known)
            } else {
                joint.allele(m, n_known + 1)
            };
            joint.set_allele(m, base_t + 4, s3);
        }

        let scope = super::OopScope {
            start_sample_idx: n_known as u32,
            start_hap_col: n_known,
            state_active_bp_ranges: vec![vec![(pos[20], pos[69])], vec![(pos[70], pos[129])]],
        };
        let cfg = HaploidIbdConfig {
            ancestry_step_cm: 0.25,
            ancestry_switch_penalty: 12.0,
            ..HaploidIbdConfig::default()
        };

        let (hard_segs, hard_divs, _) =
            super::paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable(
                &joint,
                &ref_layout,
                &tgt_layout,
                0,
                &pos,
                &cm,
                &cfg,
                None,
                Some(&scope),
                false,
            )
            .unwrap();
        let (soft_segs, soft_divs, soft_bins) =
            super::paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable(
                &joint,
                &ref_layout,
                &tgt_layout,
                0,
                &pos,
                &cm,
                &cfg,
                None,
                Some(&scope),
                true,
            )
            .unwrap();

        // 1) Hard segments & divergent segments must be byte-for-byte identical.
        assert_eq!(
            bincode::serialize(&hard_segs).unwrap(),
            bincode::serialize(&soft_segs).unwrap(),
            "hard AncestrySegments must not change when emit_posterior=true"
        );
        assert_eq!(
            bincode::serialize(&hard_divs).unwrap(),
            bincode::serialize(&soft_divs).unwrap(),
            "hard DivergentSegments must not change when emit_posterior=true"
        );

        // 2) Exact 4-way mass conservation everywhere.
        assert!(soft_bins.has_mass_conservation());
        let max_err = soft_bins.verify_mass_conservation(1e-4).unwrap();
        assert!(max_err <= 1e-4, "mass conservation error {max_err}");

        let dosage_of = |b: usize, sample: u32, parent: u32| -> f32 {
            let lo = soft_bins.bin_ptr[b] as usize;
            let hi = soft_bins.bin_ptr[b + 1] as usize;
            for idx in lo..hi {
                if soft_bins.sample_idx[idx] == sample && soft_bins.parent_idx[idx] == parent {
                    return soft_bins.dosage[idx];
                }
            }
            0.0
        };

        let mut checked_tie = 0usize;
        let mut checked_edge_miss = 0usize;
        let mut checked_gap_miss = 0usize;
        let mut checked_oop_rej = 0usize;
        let mut checked_oop_a = 0usize;
        let mut checked_oop_b = 0usize;
        for b in 0..soft_bins.bin_starts_bp.len() {
            let s_bp = soft_bins.bin_starts_bp[b];
            let e_bp = soft_bins.bin_ends_bp[b];
            let base = b * soft_bins.n_target_samples;
            // S2 (all missing) -> missing_mass == 1.0 everywhere.
            assert!((soft_bins.missing_mass[base + 2] - 1.0).abs() < 1e-5);

            // S0 on IBS tie [0..25): hap0 is tied between F0 and F1, hap1 is F2 (0.5).
            // With switch_penalty = 12, F0 continues into [40..160), so F0 beats F1 slightly via right flank,
            // while near the start of [0..20) F1 still retains non-zero soft probability if penalty is small;
            // verify S0 hap1 = F2 ~ 0.5 and F0 + F1 ~ 0.5.
            if e_bp <= pos[20] {
                let d0 = dosage_of(b, 0, 0);
                let d1 = dosage_of(b, 0, 1);
                let d2 = dosage_of(b, 0, 2);
                assert!(d2 > 0.45, "S0 hap1 must carry F2 ~ 0.5, got {d2}");
                assert!(
                    d0 + d1 > 0.45,
                    "S0 hap0 must carry F0+F1 ~ 0.5, got {}",
                    d0 + d1
                );
                checked_tie += 1;
            }
            // S0 unflanked edge missing [80..155]: on marker-bearing bins, hap1 missing -> missing_mass == 0.5.
            // Cross-boundary 0-SNP gap bins have zero dosages and missing_mass == 1.0 for all samples.
            let bin_has_dosage = soft_bins.bin_ptr[b] < soft_bins.bin_ptr[b + 1];
            if s_bp >= pos[80] && e_bp <= pos[155] && bin_has_dosage {
                assert!(
                    (soft_bins.missing_mass[base] - 0.5).abs() < 1e-5,
                    "S0 half-missing edge must have missing_mass=0.5, got {}",
                    soft_bins.missing_mass[base]
                );
                checked_edge_miss += 1;
            }
            // S1 long internal missing gap [55..80]: missing_mass == 1.0, unknown_mass == 0.0.
            if s_bp >= pos[55] && e_bp <= pos[80] {
                assert!((soft_bins.missing_mass[base + 1] - 1.0).abs() < 1e-5);
                assert!(soft_bins.unknown_mass[base + 1] < 1e-5);
                checked_gap_miss += 1;
            }
            // S1 explicit DivergentSegment [105..150]: on marker-bearing bins, unknown_mass == 1.0, zero known founder dosage.
            if s_bp >= pos[105] && e_bp <= pos[150] && bin_has_dosage {
                assert!(
                    (soft_bins.unknown_mass[base + 1] - 1.0).abs() < 1e-5,
                    "S1 explicit out-of-panel rejection must have unknown_mass=1.0, got {}",
                    soft_bins.unknown_mass[base + 1]
                );
                for p in 0..=n_known as u32 {
                    assert_eq!(dosage_of(b, 1, p), 0.0);
                }
                checked_oop_rej += 1;
            }
            // Every non-zero OOP_1 dosage bin must lie strictly inside lineage A or lineage B scope.
            if dosage_of(b, 3, n_known as u32) > 0.0 {
                assert!(
                    scope.is_step_active(0, s_bp, e_bp) || scope.is_step_active(1, s_bp, e_bp),
                    "OOP_1 soft dosage leaked outside scope on bin [{s_bp}, {e_bp}]"
                );
            }
            // S3 scoped OOP_1 lineage A [30..60] and lineage B [80..120] coalesced onto parent_sample=8.
            if s_bp >= pos[30] && e_bp <= pos[60] && bin_has_dosage {
                assert!(
                    dosage_of(b, 3, n_known as u32) > 0.9,
                    "S3 must carry OOP_1 lineage A dosage > 0.9"
                );
                checked_oop_a += 1;
            }
            if s_bp >= pos[80] && e_bp <= pos[120] && bin_has_dosage {
                assert!(
                    dosage_of(b, 3, n_known as u32) > 0.9,
                    "S3 must carry OOP_1 lineage B dosage > 0.9"
                );
                checked_oop_b += 1;
            }
            // Outside OOP scope ([0..15] and [140..155]), OOP_1 dosage must be strictly 0.0.
            if e_bp <= pos[15] || s_bp >= pos[140] {
                assert_eq!(dosage_of(b, 3, n_known as u32), 0.0);
            }
        }
        assert!(
            checked_tie > 0
                && checked_edge_miss > 0
                && checked_gap_miss > 0
                && checked_oop_rej > 0
                && checked_oop_a > 0
                && checked_oop_b > 0
        );
    }

    #[test]
    fn viterbi_emit_posterior_clips_oop_scope_between_snps_without_overrun() {
        // Regression for P1: OOP scope end falls strictly between two SNPs.
        // Last SNP inside OOP_1 scope is at 999,000 bp; OOP_1 scope ends at 999,999 bp;
        // OOP_2 scope ends at 1,004,999 bp; next SNP starts at 1,010,000 bp (10 kb gap).
        // Soft archive must split at 999,999 bp and emit [1,000,000..=1,009,999] as an
        // explicit zero-dosage missing_mass=1.0 cross-boundary gap bin, never writing
        // non-zero OOP dosage past its lineage scope.
        let mut pos = Vec::new();
        // 40 SNPs inside [960,000 ..= 999,000] spaced by 1,000 bp.
        for i in 0..40u64 {
            pos.push(960_000 + i * 1_000);
        }
        assert_eq!(*pos.last().unwrap(), 999_000);
        // 40 SNPs after the gap inside [1,010,000 ..= 1,049,000] spaced by 1,000 bp.
        for i in 0..40u64 {
            pos.push(1_010_000 + i * 1_000);
        }
        let n_markers = pos.len();
        let cm: Vec<f64> = pos.iter().map(|&bp| (bp - 960_000) as f64 * 1e-6).collect();

        // 8 known inbred founders + 2 scoped OOP lineage tracks (OOP_1, OOP_2) + 3 targets:
        //   T0 = carries OOP_1 on [960k..999k], F0 on [1010k..1049k]
        //   T1 = carries OOP_2 on [960k..999k], F1 on [1010k..1049k]
        //   T2 = carries F2 across the entire chromosome
        let n_known = 8usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known + 2]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; 3]);
        let mut joint = BitHaplotypeMatrix::with_capacity(
            ref_layout.total_haps + tgt_layout.total_haps,
            n_markers,
        );
        let bit_for = |seed: usize, m: usize| -> u8 {
            let x = (seed as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add((m as u64).wrapping_mul(1442695040888963407));
            ((x >> 33) & 1) as u8
        };
        for m in 0..n_markers {
            let mut row = vec![None; ref_layout.total_haps + tgt_layout.total_haps];
            for f in 0..n_known {
                row[f] = Some(bit_for(f + 1, m));
            }
            // OOP_1 (col 8) and OOP_2 (col 9) distinct from all known founders and each other.
            row[8] = Some(bit_for(501, m));
            row[9] = Some(bit_for(709, m));
            // T0 (col 10): OOP_1 on first 40 SNPs, F0 on last 40 SNPs.
            row[10] = if m < 40 { row[8] } else { row[0] };
            // T1 (col 11): OOP_2 on first 40 SNPs, F1 on last 40 SNPs.
            row[11] = if m < 40 { row[9] } else { row[1] };
            // T2 (col 12): F2 everywhere.
            row[12] = row[2];
            joint.push_marker_row(&row);
        }

        let scope = super::OopScope {
            start_sample_idx: n_known as u32,
            start_hap_col: n_known,
            state_active_bp_ranges: vec![
                vec![(960_000, 999_999)],   // OOP_1 ends at 999,999 (10 kb before 1,010,000)
                vec![(960_000, 1_004_999)], // OOP_2 ends at 1,004,999 (5 kb before 1,010,000)
            ],
        };

        let mut cfg = HaploidIbdConfig::default();
        cfg.ancestry_step_cm = 0.01;
        cfg.ancestry_step_max_markers = 16;
        cfg.ancestry_switch_penalty = 6.0;
        cfg.min_output_cm = 0.0;
        cfg.min_markers = 4;

        let (hard_segs, hard_divs, _) =
            super::paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable(
                &joint,
                &ref_layout,
                &tgt_layout,
                0,
                &pos,
                &cm,
                &cfg,
                None,
                Some(&scope),
                false,
            )
            .unwrap();
        let (soft_segs, soft_divs, soft_bins) =
            super::paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable(
                &joint,
                &ref_layout,
                &tgt_layout,
                0,
                &pos,
                &cm,
                &cfg,
                None,
                Some(&scope),
                true,
            )
            .unwrap();

        assert_eq!(
            bincode::serialize(&hard_segs).unwrap(),
            bincode::serialize(&soft_segs).unwrap()
        );
        assert_eq!(
            bincode::serialize(&hard_divs).unwrap(),
            bincode::serialize(&soft_divs).unwrap()
        );
        let max_err = soft_bins.verify_mass_conservation(1e-4).unwrap();
        assert!(max_err <= 1e-4, "mass conservation err {max_err}");

        let n_bins = soft_bins.bin_starts_bp.len();
        let mut saw_oop1 = false;
        let mut saw_oop2 = false;
        let mut saw_gap_bin = false;
        for b in 0..n_bins {
            let s_bp = soft_bins.bin_starts_bp[b];
            let e_bp = soft_bins.bin_ends_bp[b];
            assert!(s_bp <= e_bp);
            if b + 1 < n_bins {
                assert_eq!(
                    e_bp + 1,
                    soft_bins.bin_starts_bp[b + 1],
                    "bins must tile continuously without gaps or overlaps"
                );
            }
            let lo = soft_bins.bin_ptr[b] as usize;
            let hi = soft_bins.bin_ptr[b + 1] as usize;
            if s_bp == 1_000_000 && e_bp == 1_009_999 {
                saw_gap_bin = true;
                assert_eq!(
                    lo, hi,
                    "cross-boundary 0-SNP gap bin must carry zero dosages"
                );
                let base = b * soft_bins.n_target_samples;
                for s in 0..soft_bins.n_target_samples {
                    assert!((soft_bins.missing_mass[base + s] - 1.0).abs() < 1e-6);
                    assert_eq!(soft_bins.unknown_mass[base + s], 0.0);
                    assert_eq!(soft_bins.pruned_mass[base + s], 0.0);
                }
            }
            for idx in lo..hi {
                let p = soft_bins.parent_idx[idx];
                let d = soft_bins.dosage[idx];
                if d > 0.0 && p >= scope.start_sample_idx {
                    let st = (p - scope.start_sample_idx) as usize;
                    assert!(
                        scope.is_step_active(st, s_bp, e_bp),
                        "OOP state {st} (parent {p}) leaked outside scope on bin [{s_bp}, {e_bp}] with dosage {d}"
                    );
                    if st == 0 {
                        saw_oop1 = true;
                    } else if st == 1 {
                        saw_oop2 = true;
                    }
                }
            }
        }
        assert!(
            saw_oop1,
            "expected non-zero OOP_1 dosage within [960k, 999,999]"
        );
        assert!(
            saw_oop2,
            "expected non-zero OOP_2 dosage within [960k, 999,999]"
        );
        assert!(
            saw_gap_bin,
            "expected explicit no-evidence cross-boundary gap bin [1,000,000, 1,009,999]"
        );
    }
}
