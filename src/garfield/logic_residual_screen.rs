//! Packed four-cell sufficient statistics for residual screening.
//!
//! This module is intentionally independent from the Logic5 discovery path.
//! It will provide a GRAMMAR-like screen from an already residualized
//! phenotype, while exact GARFIELD/GLS inference remains a separate step.

use super::score::{validate_continuous_y, PackedYSumLookup};
use crate::bed2bit_gpu::{Bed2BitGpuContext, Bed2BitGpuMode, Max6BlockSummary};
use crate::blas::ensure_garfield_blas_backend;
use crate::breader::{gather_rows_by_indices, load_bin01_as_u64_words};
use crate::bstats::{tail_mask, words_for_samples};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::cmp::Reverse;
#[cfg(test)]
use std::collections::HashSet;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;
use std::time::Instant;

// Keep the historical names private to this module while making the
// four-cell representation and all derived scores come from one shared
// primitive.
pub(crate) use super::four_cell::{
    derive_centered_product_screen_score, derive_gate5_gate6d_scores,
    derive_logic5_scores as derive_residual_gate_scores, FourCellGate,
    FourCellGateScore as ResidualGateScore, FourCellSufficientStats, Gate5Gate6dScores,
};

/// Proposal policy used by the residual screen. This is a proposal-layer
/// choice; four-cell summaries and downstream exact inference are unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResidualProposalMode {
    /// Historical best-of-four-ANDs plus optional XOR behavior.
    Max5,
    /// Max5 plus the standardized one-df four-cell dosage interaction gate.
    Max6,
    /// EXPERIMENTAL ONLY: Max5 plus the centered endpoint-product gate.
    ///
    /// This is the proposal-stage half of the experimental
    /// `nMax6 -> GRM-nMax6` variant. It is not the production Max6 screen and
    /// must not be selected implicitly by benchmark runners or mixed into the
    /// formal Max6 results. Keep this mode opt-in and report it separately.
    NMax6,
}

impl ResidualProposalMode {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "max5" | "max-5" | "baseline" => Ok(Self::Max5),
            "max6" | "max-6" | "logic6" | "standardized-contrast" => Ok(Self::Max6),
            "nmax6" | "nmax-6" | "unified6" | "centered-product" | "product6" => Ok(Self::NMax6),
            other => Err(format!(
                "proposal_mode must be one of max5, max6, or nmax6; got {other}"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Max5 => "max5",
            Self::Max6 => "max6",
            Self::NMax6 => "nmax6",
        }
    }
}

/// Inner sufficient-statistics kernel used by the residual screen.
///
/// `FourCell` is the historical reference implementation. `OneCell` is a
/// missing-free margin-reconstruction kernel: it computes only the 11 cell
/// per marker pair and recovers the other three cells from marker margins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResidualScreenKernel {
    FourCell,
    OneCell,
}

impl ResidualScreenKernel {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "four_cell" | "four-cell" | "fourcell" | "legacy" | "reference" => Ok(Self::FourCell),
            "one_cell" | "one-cell" | "onecell" | "margin" => Ok(Self::OneCell),
            other => Err(format!(
                "screen_kernel must be one of four_cell or one_cell; got {other}"
            )),
        }
    }

    /// The margin kernel is valid only for a complete (missing-free) sample
    /// set. A supplied valid mask changes the four-cell universe per pair, so
    /// safely use the historical four-cell implementation in that case.
    fn effective_for_valid_mask(self, valid_mask_supplied: bool) -> Self {
        if self == Self::OneCell && valid_mask_supplied {
            Self::FourCell
        } else {
            self
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::FourCell => "four_cell",
            Self::OneCell => "one_cell",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct OneCellMargins {
    counts: Vec<usize>,
    sums: Vec<f64>,
    n_samples: usize,
    total_y: f64,
}

/// Marker-level one-cell margins that can be shared by several scan windows.
///
/// The table is deliberately indexed by an explicit sorted marker list rather
/// than by the whole genotype matrix.  This keeps the optimization cheap for
/// interval-restricted scans while still allowing a whole-genome caller to
/// provide one table for all active markers.
#[derive(Clone, Debug)]
pub(crate) struct OneCellMarginTable {
    marker_indices: Vec<usize>,
    counts: Vec<usize>,
    sums: Vec<f64>,
    n_samples: usize,
    total_y: f64,
}

impl OneCellMarginTable {
    pub(crate) fn build_for_rows(
        bits_flat: &[u64],
        row_words: usize,
        marker_indices: &[usize],
        residual: &[f64],
        n_samples: usize,
        lookup: &PackedYSumLookup,
    ) -> Result<Self, String> {
        Self::build_for_rows_with_pool(
            bits_flat,
            row_words,
            marker_indices,
            residual,
            n_samples,
            lookup,
            None,
        )
    }

    pub(crate) fn build_for_rows_with_pool(
        bits_flat: &[u64],
        row_words: usize,
        marker_indices: &[usize],
        residual: &[f64],
        n_samples: usize,
        lookup: &PackedYSumLookup,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Self, String> {
        Self::build_for_rows_impl(
            bits_flat,
            row_words,
            marker_indices,
            residual,
            n_samples,
            lookup,
            pool,
            None,
        )
    }

    pub(crate) fn build_for_rows_with_pool_and_progress(
        bits_flat: &[u64],
        row_words: usize,
        marker_indices: &[usize],
        residual: &[f64],
        n_samples: usize,
        lookup: &PackedYSumLookup,
        pool: Option<&rayon::ThreadPool>,
        progress: &mut dyn FnMut(usize, usize) -> Result<(), String>,
    ) -> Result<Self, String> {
        Self::build_for_rows_impl(
            bits_flat,
            row_words,
            marker_indices,
            residual,
            n_samples,
            lookup,
            pool,
            Some(progress),
        )
    }

    fn build_for_rows_impl(
        bits_flat: &[u64],
        row_words: usize,
        marker_indices: &[usize],
        residual: &[f64],
        n_samples: usize,
        lookup: &PackedYSumLookup,
        pool: Option<&rayon::ThreadPool>,
        mut progress: Option<&mut dyn FnMut(usize, usize) -> Result<(), String>>,
    ) -> Result<Self, String> {
        if marker_indices.is_empty() {
            return Err("one-cell margin table requires at least one marker".to_string());
        }
        if marker_indices.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(
                "one-cell margin table marker indices must be sorted and unique".to_string(),
            );
        }
        if row_words == 0 {
            return Err("one-cell margin table requires row_words > 0".to_string());
        }
        let needed_words = words_for_samples(n_samples);
        if row_words < needed_words {
            return Err(format!(
                "one-cell margin table row_words={row_words} smaller than required {needed_words}"
            ));
        }
        validate_continuous_y(residual, n_samples, "one-cell margin table")?;
        let last_marker = *marker_indices.last().unwrap();
        let required = last_marker
            .checked_add(1)
            .and_then(|rows| rows.checked_mul(row_words))
            .ok_or_else(|| "one-cell margin table packed size overflow".to_string())?;
        if bits_flat.len() < required {
            return Err(format!(
                "one-cell margin table bits length={} smaller than required {required}",
                bits_flat.len()
            ));
        }
        if lookup.n_words() != needed_words {
            return Err(format!(
                "one-cell margin table lookup words={} does not match required {needed_words}",
                lookup.n_words()
            ));
        }

        let sample_tail = tail_mask(n_samples);
        let margin_for_marker = |&marker: &usize| {
            let row_start = marker * row_words;
            let mut count = 0usize;
            let mut sum = 0.0f64;
            for word_idx in 0..needed_words {
                let mut word = bits_flat[row_start + word_idx];
                if word_idx + 1 == needed_words {
                    if let Some(mask) = sample_tail {
                        word &= mask;
                    }
                }
                count = count.saturating_add(word.count_ones() as usize);
                sum += lookup.sum_word(word_idx, word);
            }
            (count, sum)
        };
        let margins = if let Some(progress) = progress.as_deref_mut() {
            let total = marker_indices.len();
            let chunk_size = (total / 200).max(1);
            let mut margins = Vec::with_capacity(total);
            progress(0, total)?;
            for chunk in marker_indices.chunks(chunk_size) {
                let chunk_margins = if let Some(pool) = pool {
                    pool.install(|| {
                        chunk
                            .par_iter()
                            .map(|marker| margin_for_marker(marker))
                            .collect::<Vec<_>>()
                    })
                } else {
                    chunk
                        .iter()
                        .map(|marker| margin_for_marker(marker))
                        .collect()
                };
                margins.extend(chunk_margins);
                progress(margins.len(), total)?;
            }
            margins
        } else if let Some(pool) = pool {
            pool.install(|| {
                marker_indices
                    .par_iter()
                    .map(margin_for_marker)
                    .collect::<Vec<_>>()
            })
        } else {
            marker_indices.iter().map(margin_for_marker).collect()
        };
        let (counts, sums): (Vec<_>, Vec<_>) = margins.into_iter().unzip();

        Ok(Self {
            marker_indices: marker_indices.to_vec(),
            counts,
            sums,
            n_samples,
            total_y: residual.iter().copied().sum::<f64>(),
        })
    }

    pub(crate) fn select(&self, marker_indices: &[usize]) -> Result<OneCellMargins, String> {
        let mut counts = Vec::with_capacity(marker_indices.len());
        let mut sums = Vec::with_capacity(marker_indices.len());
        for &marker in marker_indices {
            let local = self
                .marker_indices
                .binary_search(&marker)
                .map_err(|_| format!("one-cell margin table is missing marker {marker}"))?;
            counts.push(self.counts[local]);
            sums.push(self.sums[local]);
        }
        Ok(OneCellMargins {
            counts,
            sums,
            n_samples: self.n_samples,
            total_y: self.total_y,
        })
    }
}

/// Inputs for one draw in the exact Max6 null-batch scanner. The genotype
/// pair is traversed once for the whole batch; each draw retains its own
/// phenotype lookup and marker margins.
pub(crate) struct Max6ScreenNullDraw<'a> {
    pub(crate) residual: &'a [f64],
    pub(crate) lookup: &'a PackedYSumLookup,
    pub(crate) margins: &'a OneCellMarginTable,
}

/// Add one canonical pair's exact Max6 score to each draw's running maximum.
/// The accumulation order within each draw is intentionally the same as the
/// scalar one-cell screen: words are visited in sample order and each word
/// uses the existing adaptive weighted-sum kernel. `first_margin_slot` and
/// `second_margin_slot` index the shared, sorted active-marker table.
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_max6_one_cell_pair_batch(
    first: &[u64],
    second: &[u64],
    n_samples: usize,
    first_margin_slot: usize,
    second_margin_slot: usize,
    pair_global_rows: Option<(usize, usize)>,
    draws: &[Max6ScreenNullDraw<'_>],
    sum11: &mut [f64],
    maxima: &mut [f64],
    mut maximizing_pairs: Option<&mut [Option<(usize, usize)>]>,
    mut pair_scores: Option<&mut [Option<ResidualGateScore>]>,
) -> Result<(), String> {
    if draws.is_empty()
        || draws.len() != sum11.len()
        || draws.len() != maxima.len()
        || maximizing_pairs
            .as_ref()
            .is_some_and(|pairs| pairs.len() != draws.len())
        || pair_scores
            .as_ref()
            .is_some_and(|scores| scores.len() != draws.len())
    {
        return Err(format!(
            "Max6 null batch shape mismatch: draws={}, sum11={}, maxima={}, argmax_pairs={}",
            draws.len(),
            sum11.len(),
            maxima.len(),
            maximizing_pairs.as_ref().map_or(0, |pairs| pairs.len()),
        ));
    }
    if maximizing_pairs.is_some() && pair_global_rows.is_none() {
        return Err("Max6 argmax tracking requires the current global pair identity".to_string());
    }
    if pair_global_rows.is_some_and(|(first, second)| first >= second) {
        return Err("Max6 argmax pair identity must be canonical (i < j)".to_string());
    }
    let needed_words = words_for_samples(n_samples);
    if first.len() < needed_words || second.len() < needed_words {
        return Err(format!(
            "Max6 null pair row shorter than required {needed_words} words"
        ));
    }
    let first_draw = &draws[0];
    if first_margin_slot >= first_draw.margins.counts.len()
        || second_margin_slot >= first_draw.margins.counts.len()
    {
        return Err("Max6 null margin slot is out of range".to_string());
    }
    if first_draw.margins.n_samples != n_samples {
        return Err(format!(
            "Max6 null margin sample count {} != {n_samples}",
            first_draw.margins.n_samples
        ));
    }
    for (draw_idx, draw) in draws.iter().enumerate() {
        if draw.residual.len() < n_samples
            || draw.lookup.n_words() != needed_words
            || draw.margins.n_samples != n_samples
            || draw.margins.counts.len() != first_draw.margins.counts.len()
            || first_margin_slot >= draw.margins.counts.len()
            || second_margin_slot >= draw.margins.counts.len()
        {
            return Err(format!(
                "Max6 null draw {draw_idx} is incompatible with the shared pair/margin layout"
            ));
        }
    }

    sum11.fill(0.0);
    let tail = tail_mask(n_samples);
    let mut n11 = 0usize;
    for word_idx in 0..needed_words {
        let mut intersection = first[word_idx] & second[word_idx];
        if word_idx + 1 == needed_words {
            if let Some(mask) = tail {
                intersection &= mask;
            }
        }
        n11 = n11.saturating_add(intersection.count_ones() as usize);
        for (draw_idx, draw) in draws.iter().enumerate() {
            sum11[draw_idx] += draw
                .lookup
                .sum_word_adaptive(draw.residual, word_idx, intersection);
        }
    }

    let n_first = first_draw.margins.counts[first_margin_slot];
    let n_second = first_draw.margins.counts[second_margin_slot];
    if n11 > n_first || n11 > n_second {
        return Err(format!(
            "Max6 null pair intersection count {n11} exceeds marker margins {n_first}/{n_second}"
        ));
    }
    let n10 = n_first - n11;
    let n01 = n_second - n11;
    let n_union = n_first
        .checked_add(n_second)
        .and_then(|value| value.checked_sub(n11))
        .ok_or_else(|| "Max6 null cell-count overflow".to_string())?;
    let n00 = n_samples
        .checked_sub(n_union)
        .ok_or_else(|| "Max6 null cell-count underflow".to_string())?;

    for (draw_idx, draw) in draws.iter().enumerate() {
        let s_first = draw.margins.sums[first_margin_slot];
        let s_second = draw.margins.sums[second_margin_slot];
        let s11 = sum11[draw_idx];
        let stats = FourCellSufficientStats {
            counts: [n00, n01, n10, n11],
            sums: [
                draw.margins.total_y - s_first - s_second + s11,
                s_second - s11,
                s_first - s11,
                s11,
            ],
            n_valid: n_samples,
        };
        if let Some(scores) = pair_scores.as_deref_mut() {
            scores[draw_idx] = None;
        }
        if let Some(best) = best_proposal_gate_fused(stats, ResidualProposalMode::Max6, true) {
            if let Some(scores) = pair_scores.as_deref_mut() {
                scores[draw_idx] = Some(best);
            }
            let order = best.score.total_cmp(&maxima[draw_idx]);
            let should_replace = if order.is_gt() {
                true
            } else if order.is_eq() {
                match (pair_global_rows, maximizing_pairs.as_deref()) {
                    (Some(pair), Some(pairs)) => {
                        pairs[draw_idx].is_none_or(|previous| pair < previous)
                    }
                    _ => false,
                }
            } else {
                false
            };
            if should_replace {
                maxima[draw_idx] = best.score;
                if let (Some(pair), Some(pairs)) =
                    (pair_global_rows, maximizing_pairs.as_deref_mut())
                {
                    pairs[draw_idx] = Some(pair);
                }
            }
        }
    }
    Ok(())
}

impl OneCellMargins {
    fn build(
        bits_flat: &[u64],
        row_words: usize,
        n_rows: usize,
        residual: &[f64],
        n_samples: usize,
        lookup: &PackedYSumLookup,
    ) -> Result<Self, String> {
        if n_rows == 0 {
            return Err("one-cell residual screen requires n_rows > 0".to_string());
        }
        let marker_indices = (0..n_rows).collect::<Vec<_>>();
        OneCellMarginTable::build_for_rows(
            bits_flat,
            row_words,
            marker_indices.as_slice(),
            residual,
            n_samples,
            lookup,
        )?
        .select(marker_indices.as_slice())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResidualProposalSource {
    Max5,
    Max6,
    NMax6,
}

impl ResidualProposalSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::Max5 => "max5",
            Self::Max6 => "max6",
            Self::NMax6 => "nmax6",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::Max5 | Self::Max6 | Self::NMax6 => 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn four_cell_sufficient_stats_packed(
    first: &[u64],
    second: &[u64],
    first_valid: Option<&[u64]>,
    second_valid: Option<&[u64]>,
    residual: &[f64],
    n_samples: usize,
    lookup: &PackedYSumLookup,
) -> Result<FourCellSufficientStats, String> {
    if n_samples == 0 {
        return Err("four-cell residual screen requires n_samples > 0".to_string());
    }
    validate_continuous_y(residual, n_samples, "four-cell residual screen")?;
    validate_packed_cell_rows(first, second, first_valid, second_valid, n_samples)?;
    Ok(four_cell_sufficient_stats_packed_unchecked(
        first,
        second,
        first_valid,
        second_valid,
        n_samples,
        lookup,
    ))
}

#[inline]
#[cfg(test)]
fn validate_packed_cell_rows(
    first: &[u64],
    second: &[u64],
    first_valid: Option<&[u64]>,
    second_valid: Option<&[u64]>,
    n_samples: usize,
) -> Result<(), String> {
    let words = words_for_samples(n_samples);
    if first.len() < words || second.len() < words {
        return Err(format!(
            "four-cell residual screen packed row is shorter than {words} words"
        ));
    }
    for (name, row) in [("first_valid", first_valid), ("second_valid", second_valid)] {
        if let Some(row) = row {
            if row.len() < words {
                return Err(format!(
                    "four-cell residual screen {name} row is shorter than {words} words"
                ));
            }
        }
    }
    Ok(())
}

/// Fast inner-loop form of [`four_cell_sufficient_stats_packed`].  The caller
/// must have validated the packed rows, sample count, residual, and lookup.
#[inline]
fn four_cell_sufficient_stats_packed_unchecked(
    first: &[u64],
    second: &[u64],
    first_valid: Option<&[u64]>,
    second_valid: Option<&[u64]>,
    n_samples: usize,
    lookup: &PackedYSumLookup,
) -> FourCellSufficientStats {
    debug_assert!(first.len() >= words_for_samples(n_samples));
    debug_assert!(second.len() >= words_for_samples(n_samples));
    debug_assert!(first_valid
        .map(|row| row.len() >= words_for_samples(n_samples))
        .unwrap_or(true));
    debug_assert!(second_valid
        .map(|row| row.len() >= words_for_samples(n_samples))
        .unwrap_or(true));
    let words = words_for_samples(n_samples);
    let tail = tail_mask(n_samples);
    let mut counts = [0usize; 4];
    let mut sums = [0.0f64; 4];
    for word_idx in 0..words {
        let x = first[word_idx];
        let z = second[word_idx];
        let mut valid = match (first_valid, second_valid) {
            (Some(lhs), Some(rhs)) => lhs[word_idx] & rhs[word_idx],
            (Some(lhs), None) => lhs[word_idx],
            (None, Some(rhs)) => rhs[word_idx],
            (None, None) => u64::MAX,
        };
        if word_idx + 1 == words {
            if let Some(mask) = tail {
                valid &= mask;
            }
        }
        let cells = [
            (!x & !z) & valid,
            (!x & z) & valid,
            (x & !z) & valid,
            (x & z) & valid,
        ];
        for (cell, &mask) in cells.iter().enumerate() {
            counts[cell] = counts[cell].saturating_add(mask.count_ones() as usize);
            sums[cell] += lookup.sum_word(word_idx, mask);
        }
    }
    FourCellSufficientStats {
        counts,
        sums,
        n_valid: counts.iter().sum(),
    }
}

/// Missing-free four-cell summaries with the optional validity branch removed.
///
/// This preserves the lookup and accumulation order of the general primitive
/// while avoiding `Option` matching and the temporary four-cell mask array in
/// the hottest pair/word loop.
#[inline]
fn four_cell_sufficient_stats_packed_no_valid(
    first: &[u64],
    second: &[u64],
    needed_words: usize,
    tail: Option<u64>,
    lookup: &PackedYSumLookup,
) -> FourCellSufficientStats {
    let mut counts = [0usize; 4];
    let mut sums = [0.0f64; 4];
    for word_idx in 0..needed_words {
        let x = first[word_idx];
        let z = second[word_idx];
        let mut valid = u64::MAX;
        if word_idx + 1 == needed_words {
            if let Some(mask) = tail {
                valid &= mask;
            }
        }
        let cell00 = (!x & !z) & valid;
        let cell01 = (!x & z) & valid;
        let cell10 = (x & !z) & valid;
        let cell11 = (x & z) & valid;
        counts[0] = counts[0].saturating_add(cell00.count_ones() as usize);
        counts[1] = counts[1].saturating_add(cell01.count_ones() as usize);
        counts[2] = counts[2].saturating_add(cell10.count_ones() as usize);
        counts[3] = counts[3].saturating_add(cell11.count_ones() as usize);
        sums[0] += lookup.sum_word(word_idx, cell00);
        sums[1] += lookup.sum_word(word_idx, cell01);
        sums[2] += lookup.sum_word(word_idx, cell10);
        sums[3] += lookup.sum_word(word_idx, cell11);
    }
    FourCellSufficientStats {
        counts,
        sums,
        n_valid: counts.iter().sum(),
    }
}

/// Missing-free one-cell/margin sufficient statistics.
///
/// Only the packed 11 intersection is scanned for the pair. The remaining
/// cell counts and weighted sums are reconstructed from the per-marker
/// margins in `margins`. The arithmetic is statistically exact, while its
/// floating-point accumulation order intentionally differs from the
/// four-cell reference path.
#[inline]
fn one_cell_sufficient_stats_packed_no_valid(
    first: &[u64],
    second: &[u64],
    needed_words: usize,
    tail: Option<u64>,
    y: &[f64],
    first_marker: usize,
    second_marker: usize,
    margins: &OneCellMargins,
    lookup: &PackedYSumLookup,
) -> FourCellSufficientStats {
    debug_assert!(first_marker < margins.counts.len());
    debug_assert!(second_marker < margins.counts.len());
    debug_assert!(first.len() >= needed_words);
    debug_assert!(second.len() >= needed_words);

    let mut n11 = 0usize;
    let mut s11 = 0.0f64;
    for word_idx in 0..needed_words {
        let mut intersection = first[word_idx] & second[word_idx];
        if word_idx + 1 == needed_words {
            if let Some(mask) = tail {
                intersection &= mask;
            }
        }
        n11 = n11.saturating_add(intersection.count_ones() as usize);
        s11 += lookup.sum_word_adaptive(y, word_idx, intersection);
    }

    one_cell_sufficient_stats_from_n11_s11(margins, first_marker, second_marker, n11, s11)
}

#[inline]
fn one_cell_sufficient_stats_packed_no_valid_with_n11(
    first: &[u64],
    second: &[u64],
    needed_words: usize,
    tail: Option<u64>,
    y: &[f64],
    first_marker: usize,
    second_marker: usize,
    margins: &OneCellMargins,
    lookup: &PackedYSumLookup,
    n11: usize,
    skip_zero: bool,
) -> FourCellSufficientStats {
    debug_assert!(first_marker < margins.counts.len());
    debug_assert!(second_marker < margins.counts.len());
    debug_assert!(first.len() >= needed_words);
    debug_assert!(second.len() >= needed_words);
    let mut s11 = 0.0f64;
    for word_idx in 0..needed_words {
        let mut intersection = first[word_idx] & second[word_idx];
        if word_idx + 1 == needed_words {
            if let Some(mask) = tail {
                intersection &= mask;
            }
        }
        if !skip_zero || intersection != 0 {
            s11 += lookup.sum_word_adaptive(y, word_idx, intersection);
        }
    }
    one_cell_sufficient_stats_from_n11_s11(margins, first_marker, second_marker, n11, s11)
}

#[inline]
fn one_cell_sufficient_stats_from_n11_s11(
    margins: &OneCellMargins,
    first_marker: usize,
    second_marker: usize,
    n11: usize,
    s11: f64,
) -> FourCellSufficientStats {
    let n_first = margins.counts[first_marker];
    let n_second = margins.counts[second_marker];
    debug_assert!(n11 <= n_first);
    debug_assert!(n11 <= n_second);
    let n10 = n_first - n11;
    let n01 = n_second - n11;
    let union = n_first
        .checked_add(n_second)
        .and_then(|value| value.checked_sub(n11))
        .expect("one-cell residual screen cell-count overflow");
    let n00 = margins
        .n_samples
        .checked_sub(union)
        .expect("one-cell residual screen cell-count underflow");
    let s_first = margins.sums[first_marker];
    let s_second = margins.sums[second_marker];
    FourCellSufficientStats {
        counts: [n00, n01, n10, n11],
        sums: [
            margins.total_y - s_first - s_second + s11,
            s_second - s11,
            s_first - s11,
            s11,
        ],
        n_valid: margins.n_samples,
    }
}

/// Experimental one-cell variant: skip empty intersections and reuse the
/// popcount already needed to recover n11 for the adaptive weighted lookup.
#[inline]
fn one_cell_sufficient_stats_packed_no_valid_skip_zero(
    first: &[u64],
    second: &[u64],
    needed_words: usize,
    tail: Option<u64>,
    y: &[f64],
    first_marker: usize,
    second_marker: usize,
    margins: &OneCellMargins,
    lookup: &PackedYSumLookup,
) -> FourCellSufficientStats {
    debug_assert!(first_marker < margins.counts.len());
    debug_assert!(second_marker < margins.counts.len());
    debug_assert!(first.len() >= needed_words);
    debug_assert!(second.len() >= needed_words);

    let mut n11 = 0usize;
    let mut s11 = 0.0f64;
    for word_idx in 0..needed_words {
        let mut intersection = first[word_idx] & second[word_idx];
        if word_idx + 1 == needed_words {
            if let Some(mask) = tail {
                intersection &= mask;
            }
        }
        let popcount = intersection.count_ones();
        n11 = n11.saturating_add(popcount as usize);
        if popcount != 0 {
            s11 += lookup.sum_word_adaptive_with_popcount(y, word_idx, intersection, popcount);
        }
    }

    let n_first = margins.counts[first_marker];
    let n_second = margins.counts[second_marker];
    debug_assert!(n11 <= n_first);
    debug_assert!(n11 <= n_second);
    let n10 = n_first - n11;
    let n01 = n_second - n11;
    let union = n_first
        .checked_add(n_second)
        .and_then(|value| value.checked_sub(n11))
        .expect("one-cell residual screen cell-count overflow");
    let n00 = margins
        .n_samples
        .checked_sub(union)
        .expect("one-cell residual screen cell-count underflow");
    let s_first = margins.sums[first_marker];
    let s_second = margins.sums[second_marker];
    let s10 = s_first - s11;
    let s01 = s_second - s11;
    let s00 = margins.total_y - s_first - s_second + s11;

    FourCellSufficientStats {
        counts: [n00, n01, n10, n11],
        sums: [s00, s01, s10, s11],
        n_valid: margins.n_samples,
    }
}

/// Return the exact feasible interval for the 11-cell count when all four
/// complete-case cells must contain at least `min_cell` samples.
#[inline]
fn one_cell_min_cell_n11_bounds(
    n_samples: usize,
    first_count: usize,
    second_count: usize,
    min_cell: usize,
) -> Option<(usize, usize)> {
    if first_count > n_samples || second_count > n_samples {
        return None;
    }
    if min_cell
        .checked_mul(4)
        .is_none_or(|minimum| n_samples < minimum)
    {
        return None;
    }
    let n = n_samples as i128;
    let a = first_count as i128;
    let b = second_count as i128;
    let m = min_cell as i128;
    let lower = m.max(a + b + m - n);
    let upper = (a - m).min(b - m);
    if lower > upper || lower < 0 || upper < 0 {
        return None;
    }
    Some((usize::try_from(lower).ok()?, usize::try_from(upper).ok()?))
}

/// Count the 11 intersection for the MinCell gate and return its exact count
/// so accepted pairs can reuse it without per-word scratch storage.
#[inline]
fn packed_n11_min_cell_pass_count_no_scratch(
    first: &[u64],
    second: &[u64],
    n_samples: usize,
    lower: usize,
    upper: usize,
) -> Option<usize> {
    let needed_words = words_for_samples(n_samples);
    debug_assert!(first.len() >= needed_words);
    debug_assert!(second.len() >= needed_words);
    let tail = tail_mask(n_samples);
    let mut n11 = 0usize;
    let mut processed = 0usize;
    for word_idx in 0..needed_words {
        let mut intersection = first[word_idx] & second[word_idx];
        let valid_bits = if word_idx + 1 == needed_words {
            if let Some(mask) = tail {
                intersection &= mask;
                mask.count_ones() as usize
            } else {
                64
            }
        } else {
            64
        };
        n11 = n11.saturating_add(intersection.count_ones() as usize);
        processed = processed.saturating_add(valid_bits);
        if n11 > upper || n11.saturating_add(n_samples.saturating_sub(processed)) < lower {
            return None;
        }
    }
    (lower..=upper).contains(&n11).then_some(n11)
}

/// Four-word-unrolled MinCell gate. Threshold checks happen once per four
/// complete words; an optional partial tail is masked and checked afterward.
/// Returns the accepted n11 count so the caller need not write per-word scratch.
#[inline]
fn packed_n11_min_cell_pass_count_unrolled4_no_scratch(
    first: &[u64],
    second: &[u64],
    n_samples: usize,
    lower: usize,
    upper: usize,
) -> Option<usize> {
    let needed_words = words_for_samples(n_samples);
    debug_assert!(first.len() >= needed_words);
    debug_assert!(second.len() >= needed_words);
    let full_words = n_samples / 64;
    if full_words < 4 {
        return packed_n11_min_cell_pass_count_no_scratch(first, second, n_samples, lower, upper);
    }

    let mut n11 = 0usize;
    let mut word_idx = 0usize;
    while word_idx + 4 <= full_words {
        let count0 = (first[word_idx] & second[word_idx]).count_ones() as u8;
        let count1 = (first[word_idx + 1] & second[word_idx + 1]).count_ones() as u8;
        let count2 = (first[word_idx + 2] & second[word_idx + 2]).count_ones() as u8;
        let count3 = (first[word_idx + 3] & second[word_idx + 3]).count_ones() as u8;
        n11 = n11
            .saturating_add(count0 as usize + count1 as usize + count2 as usize + count3 as usize);
        word_idx += 4;
        let processed = word_idx * 64;
        if n11 > upper || n11.saturating_add(n_samples.saturating_sub(processed)) < lower {
            return None;
        }
    }

    while word_idx < full_words {
        let count = (first[word_idx] & second[word_idx]).count_ones();
        n11 = n11.saturating_add(count as usize);
        word_idx += 1;
    }
    if let Some(mask) = tail_mask(n_samples) {
        let last_word = full_words;
        let count = (first[last_word] & second[last_word] & mask).count_ones();
        n11 = n11.saturating_add(count as usize);
    }
    (lower..=upper).contains(&n11).then_some(n11)
}

/// Single-pass MinCell gate + one-cell sufficient statistics for n <= 1024.
///
/// Computes `first[w] & second[w]` and its popcount once per word, caching up
/// to 16 words on the stack. On MinCell failure it exits before touching `y`
/// or `lookup`; on success it reuses both the masked intersections and their
/// popcounts for `sum_word_adaptive_with_popcount`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn one_cell_min_cell_and_stats_small(
    first: &[u64],
    second: &[u64],
    needed_words: usize,
    tail: Option<u64>,
    n_samples: usize,
    lower: usize,
    upper: usize,
    y: &[f64],
    first_marker: usize,
    second_marker: usize,
    margins: &OneCellMargins,
    lookup: &PackedYSumLookup,
) -> Option<FourCellSufficientStats> {
    debug_assert!(needed_words <= 16);
    debug_assert!(first.len() >= needed_words);
    debug_assert!(second.len() >= needed_words);
    let mut inter_words = [0u64; 16];
    let mut popcounts = [0u8; 16];
    let mut n11 = 0usize;
    let mut processed = 0usize;
    for word_idx in 0..needed_words {
        let mut w = first[word_idx] & second[word_idx];
        let valid_bits = if word_idx + 1 == needed_words {
            if let Some(mask) = tail {
                w &= mask;
                mask.count_ones() as usize
            } else {
                64
            }
        } else {
            64
        };
        let c = w.count_ones();
        inter_words[word_idx] = w;
        popcounts[word_idx] = c as u8;
        n11 += c as usize;
        processed += valid_bits;
        if n11 > upper || n11 + n_samples.saturating_sub(processed) < lower {
            return None;
        }
    }
    if n11 < lower || n11 > upper {
        return None;
    }
    let mut s11 = 0.0f64;
    for word_idx in 0..needed_words {
        let pop = popcounts[word_idx] as u32;
        if pop != 0 {
            s11 += lookup.sum_word_adaptive_with_popcount(y, word_idx, inter_words[word_idx], pop);
        }
    }
    Some(one_cell_sufficient_stats_from_n11_s11(
        margins,
        first_marker,
        second_marker,
        n11,
        s11,
    ))
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResidualScreenCandidate {
    pub(crate) first: usize,
    pub(crate) second: usize,
    pub(crate) best_gate: ResidualGateScore,
    pub(crate) proposal_score: f64,
    pub(crate) proposal_source: ResidualProposalSource,
    pub(crate) stats: FourCellSufficientStats,
    pub(crate) derived: Gate5Gate6dScores,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResidualScreenResult {
    pub(crate) candidates: Vec<ResidualScreenCandidate>,
    pub(crate) pairs_evaluated: usize,
    pub(crate) pairs_scored: usize,
    pub(crate) n_rows: usize,
    pub(crate) n_samples: usize,
}

pub(crate) struct ResidualScreenBatchUnit<'a> {
    pub(crate) selected_global_rows: &'a [usize],
    pub(crate) pair_groups: Option<&'a [usize]>,
}

pub(crate) struct ResidualScreenBatchResult {
    pub(crate) units: Vec<ResidualScreenResult>,
    pub(crate) pairs_scored_unique: usize,
    pub(crate) score_offers: usize,
    pub(crate) used_direct_fallback: bool,
    pub(crate) timing: ResidualScreenBatchTiming,
}

/// Wall spans are disjoint. Heap reduction task time overlaps the scan span
/// and must not be subtracted from it or added to the wall-time total.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ResidualScreenPairScanProfile {
    pub(crate) sampled_anchors: usize,
    pub(crate) sampled_pairs: usize,
    pub(crate) sampled_scored_pairs: usize,
    pub(crate) sampled_score_offers: usize,
    pub(crate) cursor_merge_seconds: f64,
    pub(crate) min_cell_gate_seconds: f64,
    pub(crate) sufficient_stats_seconds: f64,
    pub(crate) topk_offer_seconds: f64,
}

impl ResidualScreenPairScanProfile {
    fn merge(&mut self, other: Self) {
        self.sampled_anchors = self.sampled_anchors.saturating_add(other.sampled_anchors);
        self.sampled_pairs = self.sampled_pairs.saturating_add(other.sampled_pairs);
        self.sampled_scored_pairs = self
            .sampled_scored_pairs
            .saturating_add(other.sampled_scored_pairs);
        self.sampled_score_offers = self
            .sampled_score_offers
            .saturating_add(other.sampled_score_offers);
        self.cursor_merge_seconds += other.cursor_merge_seconds;
        self.min_cell_gate_seconds += other.min_cell_gate_seconds;
        self.sufficient_stats_seconds += other.sufficient_stats_seconds;
        self.topk_offer_seconds += other.topk_offer_seconds;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ResidualScreenGpuBatchTiming {
    pub(crate) gpu_batches: usize,
    pub(crate) total_blocks: usize,
    pub(crate) refine_blocks: usize,
    pub(crate) finalist_pairs: usize,
    pub(crate) gather_pack_seconds: f64,
    pub(crate) block_plan_seconds: f64,
    pub(crate) gpu_reduce_seconds: f64,
    pub(crate) host_unique_count_seconds: f64,
    pub(crate) host_pass12_seconds: f64,
    pub(crate) gpu_refine_kernel_seconds: f64,
    pub(crate) host_refine_merge_seconds: f64,
}

impl ResidualScreenGpuBatchTiming {
    pub(crate) fn accumulate(&mut self, other: Self) {
        self.gpu_batches = self.gpu_batches.saturating_add(other.gpu_batches);
        self.total_blocks = self.total_blocks.saturating_add(other.total_blocks);
        self.refine_blocks = self.refine_blocks.saturating_add(other.refine_blocks);
        self.finalist_pairs = self.finalist_pairs.saturating_add(other.finalist_pairs);
        self.gather_pack_seconds += other.gather_pack_seconds;
        self.block_plan_seconds += other.block_plan_seconds;
        self.gpu_reduce_seconds += other.gpu_reduce_seconds;
        self.host_unique_count_seconds += other.host_unique_count_seconds;
        self.host_pass12_seconds += other.host_pass12_seconds;
        self.gpu_refine_kernel_seconds += other.gpu_refine_kernel_seconds;
        self.host_refine_merge_seconds += other.host_refine_merge_seconds;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ResidualScreenBatchTiming {
    pub(crate) prepare_wall_seconds: f64,
    pub(crate) scan_merge_wall_seconds: f64,
    pub(crate) merge_task_seconds: f64,
    pub(crate) fold_task_count: usize,
    pub(crate) fold_task_wall_sum_seconds: f64,
    pub(crate) fold_task_wall_max_seconds: f64,
    pub(crate) fold_anchor_count_min: usize,
    pub(crate) fold_anchor_count_max: usize,
    pub(crate) fold_active_workers: usize,
    pub(crate) worker_task_wall_min_seconds: f64,
    pub(crate) worker_task_wall_median_seconds: f64,
    pub(crate) worker_task_wall_max_seconds: f64,
    pub(crate) worker_finish_skew_seconds: f64,
    pub(crate) post_last_fold_tail_seconds: f64,
    pub(crate) topk_merge_task_seconds: f64,
    pub(crate) topk_merge_max_task_seconds: f64,
    pub(crate) topk_merge_task_count: usize,
    pub(crate) topk_merge_critical_path_seconds: f64,
    pub(crate) scan_reduce_critical_path_seconds: f64,
    pub(crate) finalize_wall_seconds: f64,
    pub(crate) source_rows: usize,
    pub(crate) memberships: usize,
    pub(crate) pair_scan_profile: ResidualScreenPairScanProfile,
    pub(crate) gpu_batch: ResidualScreenGpuBatchTiming,
    pub(crate) parallel: bool,
}

#[inline]
fn reduce_critical_path_seconds(left: f64, right: f64, merge: f64) -> f64 {
    left.max(right) + merge
}

#[inline]
fn best_gate_score(
    scores: &[ResidualGateScore; 5],
    include_xor: bool,
) -> Option<ResidualGateScore> {
    // Logic5 historically evaluates positive-first AND11, then AND01,
    // AND10, AND00.  Retain that priority for exact ties even though the
    // sufficient-statistics arrays are stored in natural cell order
    // [00, 01, 10, 11].
    let order = if include_xor {
        [3usize, 1, 2, 0, 4]
    } else {
        [3usize, 1, 2, 0, usize::MAX]
    };
    // Keep the first gate on exact ties.  This makes the derived gate label
    // deterministic and preserves the historical Logic5 ordering (AND gates
    // before XOR) without changing the score used for ranking.
    let mut best = None;
    for &gate_idx in order.iter().take(if include_xor { 5 } else { 4 }) {
        let score = scores[gate_idx];
        if !score.score.is_finite() {
            continue;
        }
        if best
            .map(|current: ResidualGateScore| score.score > current.score)
            .unwrap_or(true)
        {
            best = Some(score);
        }
    }
    best
}

#[inline]
fn best_gate6_score(
    scores: &[ResidualGateScore; 5],
    dosage_score: Option<f64>,
    contrast: Option<f64>,
    include_xor: bool,
) -> Option<ResidualGateScore> {
    let dosage_signed_score = dosage_score
        .filter(|score| score.is_finite())
        .and_then(|score| {
            contrast
                .filter(|value| value.is_finite())
                .map(|value| value.signum() * score.sqrt())
        });
    best_gate6_score_with_signed(scores, dosage_score, dosage_signed_score, include_xor)
}

#[inline]
fn best_gate6_score_with_signed(
    scores: &[ResidualGateScore; 5],
    dosage_score: Option<f64>,
    dosage_signed_score: Option<f64>,
    include_xor: bool,
) -> Option<ResidualGateScore> {
    let mut best = best_gate_score(scores, include_xor)?;
    let dosage_score = dosage_score.filter(|score| score.is_finite());
    if let Some(score) = dosage_score {
        if score > best.score {
            best = ResidualGateScore {
                gate: super::four_cell::FourCellGate::DosageInteraction,
                score,
                signed_score: dosage_signed_score.unwrap_or(f64::NAN),
                n_hit: 0,
            };
        }
    }
    Some(best)
}

#[inline]
fn derive_proposal_scores(
    stats: FourCellSufficientStats,
    proposal_mode: ResidualProposalMode,
) -> Gate5Gate6dScores {
    match proposal_mode {
        ResidualProposalMode::Max5 => Gate5Gate6dScores {
            logic5: derive_residual_gate_scores(stats),
            dosage_interaction_contrast: None,
            dosage_interaction_standardized_score: None,
            dosage_product_score: None,
            dosage_product_signed_score: None,
        },
        ResidualProposalMode::Max6 => derive_gate5_gate6d_scores(stats),
        ResidualProposalMode::NMax6 => {
            let (dosage_product_score, dosage_product_signed_score) =
                derive_centered_product_screen_score(stats)
                    .map(|(score, signed)| (Some(score), Some(signed)))
                    .unwrap_or((None, None));
            Gate5Gate6dScores {
                logic5: derive_residual_gate_scores(stats),
                dosage_interaction_contrast: None,
                dosage_interaction_standardized_score: None,
                dosage_product_score,
                dosage_product_signed_score,
            }
        }
    }
}

/// Fused proposal-stage score selection for the hot all-pair loop.
///
/// The materialized `Gate5Gate6dScores` form is still used when a finalist is
/// rebuilt, because the result needs all channel details.  During the full
/// scan we only need the winning proposal gate, so compute the same formulas
/// directly and avoid constructing the intermediate five-element score
/// array/struct on every pair.
#[inline(always)]
fn fused_logic_gate_raw(
    n_hit: usize,
    sum_hit: f64,
    total: f64,
    n_total: f64,
    n_valid: usize,
) -> Option<(f64, f64, f64)> {
    if n_valid == 0 || n_hit == 0 || n_hit >= n_valid {
        return None;
    }
    let n_miss = n_valid - n_hit;
    let hit_f = n_hit as f64;
    let miss_f = n_miss as f64;
    let denominator = hit_f * miss_f / n_total;
    if !denominator.is_finite() || denominator <= 0.0 {
        return None;
    }
    let centered_sum = sum_hit - (n_hit as f64 / n_total) * total;
    let score = n_total * centered_sum * centered_sum / (hit_f * miss_f);
    Some((score, centered_sum, denominator))
}

#[inline(always)]
fn fused_standardized_dosage_raw(stats: FourCellSufficientStats) -> Option<(f64, f64)> {
    if stats.n_valid == 0
        || stats.counts[0] == 0
        || stats.counts[1] == 0
        || stats.counts[2] == 0
        || stats.counts[3] == 0
    {
        return None;
    }
    let means = [
        stats.sums[0] / stats.counts[0] as f64,
        stats.sums[1] / stats.counts[1] as f64,
        stats.sums[2] / stats.counts[2] as f64,
        stats.sums[3] / stats.counts[3] as f64,
    ];
    let contrast = means[3] - means[2] - means[1] + means[0];
    let inverse_count_sum = 1.0 / stats.counts[0] as f64
        + 1.0 / stats.counts[1] as f64
        + 1.0 / stats.counts[2] as f64
        + 1.0 / stats.counts[3] as f64;
    if !contrast.is_finite() || !inverse_count_sum.is_finite() || inverse_count_sum <= 0.0 {
        return None;
    }
    let score = contrast * contrast / inverse_count_sum;
    score.is_finite().then_some((score, contrast))
}

#[inline(always)]
fn best_max6_gate_fused_impl(
    stats: FourCellSufficientStats,
    include_xor: bool,
    compute_signed_score: bool,
) -> Option<ResidualGateScore> {
    if stats.n_valid == 0 {
        return None;
    }
    let total = stats.sums.iter().sum::<f64>();
    let n_total = stats.n_valid as f64;
    let mut best_logic: Option<(FourCellGate, f64, usize, f64, f64)> = None;

    macro_rules! consider_gate {
        ($gate:expr, $n_hit:expr, $sum_hit:expr) => {
            if let Some((score, centered_sum, denominator)) =
                fused_logic_gate_raw($n_hit, $sum_hit, total, n_total, stats.n_valid)
            {
                if best_logic.map(|current| score > current.1).unwrap_or(true) {
                    best_logic = Some(($gate, score, $n_hit, centered_sum, denominator));
                }
            }
        };
    }

    // Preserve the historical tie priority: AND11, AND01, AND10, AND00,
    // then XOR.  Defer the sqrt/signed_score calculation so it runs once for
    // the single winning gate (or is skipped entirely during Top-K screening
    // where finalists are rebuilt from sufficient statistics).
    consider_gate!(FourCellGate::And11, stats.counts[3], stats.sums[3]);
    consider_gate!(FourCellGate::And01, stats.counts[1], stats.sums[1]);
    consider_gate!(FourCellGate::And10, stats.counts[2], stats.sums[2]);
    consider_gate!(FourCellGate::And00, stats.counts[0], stats.sums[0]);
    if include_xor {
        consider_gate!(
            FourCellGate::Xor,
            stats.counts[1].saturating_add(stats.counts[2]),
            stats.sums[1] + stats.sums[2]
        );
    }

    let (gate, score, n_hit, centered_sum, denominator) = best_logic?;
    if let Some((dosage_score, contrast)) = fused_standardized_dosage_raw(stats) {
        if dosage_score > score {
            return Some(ResidualGateScore {
                gate: FourCellGate::DosageInteraction,
                score: dosage_score,
                signed_score: if compute_signed_score {
                    contrast.signum() * dosage_score.sqrt()
                } else {
                    0.0
                },
                n_hit: 0,
            });
        }
    }
    Some(ResidualGateScore {
        gate,
        score,
        signed_score: if compute_signed_score {
            centered_sum / denominator.sqrt()
        } else {
            0.0
        },
        n_hit,
    })
}

#[inline(always)]
fn best_max6_gate_fused(
    stats: FourCellSufficientStats,
    include_xor: bool,
) -> Option<ResidualGateScore> {
    best_max6_gate_fused_impl(stats, include_xor, true)
}

#[inline(always)]
fn best_max6_gate_fused_score_only(
    stats: FourCellSufficientStats,
    include_xor: bool,
) -> Option<ResidualGateScore> {
    best_max6_gate_fused_impl(stats, include_xor, false)
}

#[inline]
fn best_proposal_gate_fused(
    stats: FourCellSufficientStats,
    proposal_mode: ResidualProposalMode,
    include_xor: bool,
) -> Option<ResidualGateScore> {
    if proposal_mode == ResidualProposalMode::Max6 {
        return best_max6_gate_fused(stats, include_xor);
    }
    let total = stats.sums.iter().sum::<f64>();
    let n_total = stats.n_valid as f64;
    let gate_order = if include_xor {
        [3usize, 1, 2, 0, 4]
    } else {
        [3usize, 1, 2, 0, usize::MAX]
    };
    let gate_count = if include_xor { 5 } else { 4 };
    let mut best = None;
    for &gate_index in gate_order.iter().take(gate_count) {
        let (gate, n_hit, sum_hit) = match gate_index {
            0 => (FourCellGate::And00, stats.counts[0], stats.sums[0]),
            1 => (FourCellGate::And01, stats.counts[1], stats.sums[1]),
            2 => (FourCellGate::And10, stats.counts[2], stats.sums[2]),
            3 => (FourCellGate::And11, stats.counts[3], stats.sums[3]),
            4 => (
                FourCellGate::Xor,
                stats.counts[1].saturating_add(stats.counts[2]),
                stats.sums[1] + stats.sums[2],
            ),
            _ => continue,
        };
        if stats.n_valid == 0 || n_hit == 0 || n_hit >= stats.n_valid {
            continue;
        }
        let n_miss = stats.n_valid - n_hit;
        let hit_f = n_hit as f64;
        let miss_f = n_miss as f64;
        let denominator = hit_f * miss_f / n_total;
        if !denominator.is_finite() || denominator <= 0.0 {
            continue;
        }
        let centered_sum = sum_hit - (n_hit as f64 / n_total) * total;
        let signed_score = centered_sum / denominator.sqrt();
        let score = n_total * centered_sum * centered_sum / (hit_f * miss_f);
        let candidate = ResidualGateScore {
            gate,
            score,
            signed_score,
            n_hit,
        };
        if best
            .map(|current: ResidualGateScore| candidate.score > current.score)
            .unwrap_or(true)
        {
            best = Some(candidate);
        }
    }
    let mut best = best?;
    match proposal_mode {
        ResidualProposalMode::Max5 => Some(best),
        ResidualProposalMode::Max6 => unreachable!("Max6 uses the specialized fused path"),
        ResidualProposalMode::NMax6 => {
            if let Some((dosage_score, dosage_signed_score)) =
                derive_centered_product_screen_score(stats)
            {
                if dosage_score > best.score {
                    best = ResidualGateScore {
                        gate: FourCellGate::DosageInteraction,
                        score: dosage_score,
                        signed_score: dosage_signed_score,
                        n_hit: 0,
                    };
                }
            }
            Some(best)
        }
    }
}

#[inline]
fn best_gate_for_proposal(
    derived: &Gate5Gate6dScores,
    proposal_mode: ResidualProposalMode,
    include_xor: bool,
) -> Option<ResidualGateScore> {
    match proposal_mode {
        ResidualProposalMode::Max5 => best_gate_score(&derived.logic5, include_xor),
        ResidualProposalMode::Max6 => best_gate6_score(
            &derived.logic5,
            derived.dosage_interaction_standardized_score,
            derived.dosage_interaction_contrast,
            include_xor,
        ),
        ResidualProposalMode::NMax6 => best_gate6_score_with_signed(
            &derived.logic5,
            derived.dosage_product_score,
            derived.dosage_product_signed_score,
            include_xor,
        ),
    }
}

#[inline]
fn proposal_cmp(
    lhs_score: f64,
    lhs_first: usize,
    lhs_second: usize,
    lhs_source: ResidualProposalSource,
    rhs_score: f64,
    rhs_first: usize,
    rhs_second: usize,
    rhs_source: ResidualProposalSource,
) -> Ordering {
    lhs_score
        .total_cmp(&rhs_score)
        .then_with(|| rhs_first.cmp(&lhs_first))
        .then_with(|| rhs_second.cmp(&lhs_second))
        .then_with(|| rhs_source.rank().cmp(&lhs_source.rank()))
}

#[inline]
fn candidate_cmp(lhs: &ResidualScreenCandidate, rhs: &ResidualScreenCandidate) -> Ordering {
    proposal_cmp(
        lhs.proposal_score,
        lhs.first,
        lhs.second,
        lhs.proposal_source,
        rhs.proposal_score,
        rhs.first,
        rhs.second,
        rhs.proposal_source,
    )
}

#[derive(Clone, Copy, Debug)]
struct CandidateHeapEntry {
    first: usize,
    second: usize,
    best_gate: ResidualGateScore,
    proposal_score: f64,
    proposal_source: ResidualProposalSource,
}

impl PartialEq for CandidateHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.first == other.first
            && self.second == other.second
            && self.best_gate.gate == other.best_gate.gate
            && self.best_gate.score.to_bits() == other.best_gate.score.to_bits()
            && self.proposal_score.to_bits() == other.proposal_score.to_bits()
            && self.proposal_source == other.proposal_source
    }
}

impl Eq for CandidateHeapEntry {}

impl Ord for CandidateHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        proposal_cmp(
            self.proposal_score,
            self.first,
            self.second,
            self.proposal_source,
            other.proposal_score,
            other.first,
            other.second,
            other.proposal_source,
        )
    }
}

impl PartialOrd for CandidateHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn push_top_k(
    heap: &mut BinaryHeap<Reverse<CandidateHeapEntry>>,
    candidate: CandidateHeapEntry,
    top_k: usize,
) {
    if top_k == 0 {
        return;
    }
    let item = Reverse(candidate);
    if heap.len() < top_k {
        heap.push(item);
    } else {
        replace_top_k_worst_if_better(heap, item);
    }
}

#[inline]
fn replace_top_k_worst_if_better(
    heap: &mut BinaryHeap<Reverse<CandidateHeapEntry>>,
    item: Reverse<CandidateHeapEntry>,
) -> bool {
    if !heap
        .peek()
        .is_some_and(|worst| item.0.cmp(&worst.0) == Ordering::Greater)
    {
        return false;
    }
    let mut worst = heap.peek_mut().expect("checked nonempty Top-K heap");
    *worst = item;
    true
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ResidualScreenProfile {
    pub(crate) sample_pairs: usize,
    pub(crate) total_pairs: usize,
    pub(crate) sample_words: usize,
    pub(crate) nonzero_intersections: usize,
    pub(crate) intersection_popcount_sum: usize,
    pub(crate) lookup_calls: usize,
    pub(crate) lut8_word_calls: usize,
    pub(crate) setbit_calls: usize,
    pub(crate) bitset_seconds: f64,
    pub(crate) weighted_y_lookup_seconds: f64,
    pub(crate) margin_recovery_seconds: f64,
    pub(crate) score_seconds: f64,
    pub(crate) heap_seconds: f64,
    pub(crate) final_sort_seconds: f64,
    pub(crate) heap_pushes: usize,
    pub(crate) heap_replacements: usize,
    pub(crate) sample_pairs_scored: usize,
    pub(crate) score_checksum: f64,
}

/// Profile the current one-cell implementation on a bounded sample of pairs.
///
/// This is intentionally a diagnostic-only second pass. It separates the
/// packed intersection, continuous phenotype lookup, margin reconstruction,
/// score, and Top-K phases without putting an `Instant::now()` call inside the
/// production pair loop. The normal scanner and its statistical definition are
/// untouched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn profile_one_cell_sample(
    bits_flat: &[u64],
    row_words: usize,
    n_rows: usize,
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    profile_pairs: usize,
    residual: &[f64],
    margins: &OneCellMargins,
    lookup: &PackedYSumLookup,
) -> Result<ResidualScreenProfile, String> {
    if n_rows < 2 || profile_pairs == 0 {
        return Ok(ResidualScreenProfile {
            total_pairs: n_rows.saturating_mul(n_rows.saturating_sub(1)) / 2,
            ..ResidualScreenProfile::default()
        });
    }

    let needed_words = words_for_samples(n_samples);
    let sample_tail = tail_mask(n_samples);
    let total_pairs = n_rows
        .checked_mul(n_rows.saturating_sub(1))
        .and_then(|value| value.checked_div(2))
        .ok_or_else(|| "residual screen profile pair counter overflow".to_string())?;
    let sample_pairs = profile_pairs.min(total_pairs);
    let mut pairs = Vec::with_capacity(sample_pairs);
    'outer: for first in 0..n_rows.saturating_sub(1) {
        for second in (first + 1)..n_rows {
            pairs.push((first, second));
            if pairs.len() == sample_pairs {
                break 'outer;
            }
        }
    }

    let mut intersections = vec![0u64; sample_pairs.saturating_mul(needed_words)];
    let mut n11_values = vec![0usize; sample_pairs];
    let mut s11_values = vec![0.0f64; sample_pairs];
    let mut stats = vec![
        FourCellSufficientStats {
            counts: [0; 4],
            sums: [0.0; 4],
            n_valid: n_samples,
        };
        sample_pairs
    ];
    let mut profile = ResidualScreenProfile {
        sample_pairs,
        total_pairs,
        sample_words: sample_pairs.saturating_mul(needed_words),
        ..ResidualScreenProfile::default()
    };

    let bitset_started = Instant::now();
    for (pair_index, &(first, second)) in pairs.iter().enumerate() {
        let first_row = &bits_flat[first * row_words..first * row_words + needed_words];
        let second_row = &bits_flat[second * row_words..second * row_words + needed_words];
        let mut n11 = 0usize;
        for word_idx in 0..needed_words {
            let mut intersection = first_row[word_idx] & second_row[word_idx];
            if word_idx + 1 == needed_words {
                if let Some(mask) = sample_tail {
                    intersection &= mask;
                }
            }
            intersections[pair_index * needed_words + word_idx] = intersection;
            let popcount = intersection.count_ones() as usize;
            n11 = n11.saturating_add(popcount);
            profile.intersection_popcount_sum =
                profile.intersection_popcount_sum.saturating_add(popcount);
            if intersection != 0 {
                profile.nonzero_intersections = profile.nonzero_intersections.saturating_add(1);
            }
        }
        n11_values[pair_index] = n11;
    }
    profile.bitset_seconds = bitset_started.elapsed().as_secs_f64();

    let lookup_started = Instant::now();
    for pair_index in 0..sample_pairs {
        let mut s11 = 0.0f64;
        for word_idx in 0..needed_words {
            let word = intersections[pair_index * needed_words + word_idx];
            if PackedYSumLookup::adaptive_uses_setbit(word) {
                profile.setbit_calls = profile.setbit_calls.saturating_add(1);
            } else {
                profile.lut8_word_calls = profile.lut8_word_calls.saturating_add(1);
            }
            s11 += lookup.sum_word_adaptive(residual, word_idx, word);
            profile.lookup_calls = profile.lookup_calls.saturating_add(1);
        }
        s11_values[pair_index] = s11;
    }
    profile.weighted_y_lookup_seconds = lookup_started.elapsed().as_secs_f64();

    let margin_started = Instant::now();
    for (pair_index, &(first, second)) in pairs.iter().enumerate() {
        let n11 = n11_values[pair_index];
        let n_first = margins.counts[first];
        let n_second = margins.counts[second];
        let n10 = n_first - n11;
        let n01 = n_second - n11;
        let n00 = margins.n_samples - n_first - n_second + n11;
        let s11 = s11_values[pair_index];
        let s_first = margins.sums[first];
        let s_second = margins.sums[second];
        stats[pair_index] = FourCellSufficientStats {
            counts: [n00, n01, n10, n11],
            sums: [
                margins.total_y - s_first - s_second + s11,
                s_second - s11,
                s_first - s11,
                s11,
            ],
            n_valid: margins.n_samples,
        };
    }
    profile.margin_recovery_seconds = margin_started.elapsed().as_secs_f64();

    let score_started = Instant::now();
    let mut entries = Vec::with_capacity(sample_pairs);
    for (pair_index, &(first, second)) in pairs.iter().enumerate() {
        let derived = derive_proposal_scores(stats[pair_index], ResidualProposalMode::Max6);
        let best_gate = best_gate_for_proposal(&derived, ResidualProposalMode::Max6, include_xor);
        if let Some(best_gate) = best_gate {
            profile.sample_pairs_scored = profile.sample_pairs_scored.saturating_add(1);
            profile.score_checksum += best_gate.score;
            entries.push(CandidateHeapEntry {
                first,
                second,
                best_gate,
                proposal_score: best_gate.score,
                proposal_source: ResidualProposalSource::Max6,
            });
        }
    }
    profile.score_seconds = score_started.elapsed().as_secs_f64();

    let heap_started = Instant::now();
    let mut heap = BinaryHeap::<Reverse<CandidateHeapEntry>>::with_capacity(top_k.min(1024));
    for entry in entries {
        if top_k == 0 {
            continue;
        }
        let item = Reverse(entry);
        if heap.len() < top_k {
            heap.push(item);
            profile.heap_pushes = profile.heap_pushes.saturating_add(1);
        } else if heap
            .peek()
            .map(|worst| item.0.cmp(&worst.0) == Ordering::Greater)
            .unwrap_or(true)
        {
            let _ = heap.pop();
            heap.push(item);
            profile.heap_pushes = profile.heap_pushes.saturating_add(1);
            profile.heap_replacements = profile.heap_replacements.saturating_add(1);
        }
    }
    profile.heap_seconds = heap_started.elapsed().as_secs_f64();

    let mut top_entries = heap
        .into_iter()
        .map(|Reverse(entry)| entry)
        .collect::<Vec<_>>();
    let sort_started = Instant::now();
    top_entries.sort_unstable_by(|lhs, rhs| {
        proposal_cmp(
            rhs.proposal_score,
            rhs.first,
            rhs.second,
            rhs.proposal_source,
            lhs.proposal_score,
            lhs.first,
            lhs.second,
            lhs.proposal_source,
        )
    });
    profile.final_sort_seconds = sort_started.elapsed().as_secs_f64();
    Ok(profile)
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn scan_residual_pairs_packed(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
) -> Result<ResidualScreenResult, String> {
    scan_residual_pairs_packed_with_parallel(
        bits_flat,
        valid_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        true,
    )
}

/// Internal variant used by callers that already parallelize over windows.
/// Standalone Python calls use Rayon; nested callers can pass `false` to keep
/// one level of thread-local Top-K heaps.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn scan_residual_pairs_packed_with_parallel(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    allow_parallel: bool,
) -> Result<ResidualScreenResult, String> {
    scan_residual_pairs_packed_with_mode(
        bits_flat,
        valid_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        ResidualProposalMode::Max5,
        allow_parallel,
    )
}

/// Internal scanner with an explicit Gate5/Gate6d proposal policy.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn scan_residual_pairs_packed_with_mode(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    proposal_mode: ResidualProposalMode,
    allow_parallel: bool,
) -> Result<ResidualScreenResult, String> {
    scan_residual_pairs_packed_with_mode_and_kernel(
        bits_flat,
        valid_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        proposal_mode,
        ResidualScreenKernel::FourCell,
        allow_parallel,
    )
}

/// Internal scanner with explicit proposal and sufficient-statistics kernels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_residual_pairs_packed_with_mode_and_kernel(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    proposal_mode: ResidualProposalMode,
    screen_kernel: ResidualScreenKernel,
    allow_parallel: bool,
) -> Result<ResidualScreenResult, String> {
    let lookup = PackedYSumLookup::build(residual, n_samples)?;
    let one_cell_margins = if screen_kernel == ResidualScreenKernel::OneCell {
        Some(OneCellMargins::build(
            bits_flat, row_words, n_rows, residual, n_samples, &lookup,
        )?)
    } else {
        None
    };
    scan_residual_pairs_packed_with_mode_and_kernel_with_context(
        bits_flat,
        valid_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        proposal_mode,
        screen_kernel,
        &lookup,
        one_cell_margins,
        allow_parallel,
    )
}

/// Scanner entry point with reusable phenotype lookup/margin context.
///
/// The caller owns the lifetime of `lookup` and may reuse it across windows
/// for the same residualized phenotype.  For the one-cell kernel,
/// `one_cell_margins` must be in the same row order as `bits_flat`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_residual_pairs_packed_with_mode_and_kernel_with_context(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    proposal_mode: ResidualProposalMode,
    screen_kernel: ResidualScreenKernel,
    lookup: &PackedYSumLookup,
    one_cell_margins: Option<OneCellMargins>,
    allow_parallel: bool,
) -> Result<ResidualScreenResult, String> {
    scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups(
        bits_flat,
        valid_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        proposal_mode,
        screen_kernel,
        lookup,
        one_cell_margins,
        None,
        allow_parallel,
    )
}

/// Scanner entry point with an optional pair-group filter.
///
/// When `pair_groups` is supplied, pairs whose two rows have the same group
/// id are skipped before any cell statistics are computed. This is used for
/// multi-window genesets; permutation pools deliberately do not use it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    proposal_mode: ResidualProposalMode,
    screen_kernel: ResidualScreenKernel,
    lookup: &PackedYSumLookup,
    one_cell_margins: Option<OneCellMargins>,
    pair_groups: Option<&[usize]>,
    allow_parallel: bool,
) -> Result<ResidualScreenResult, String> {
    if proposal_mode == ResidualProposalMode::Max6 {
        ensure_garfield_blas_backend()?;
    }
    scan_residual_pairs_packed_with_mode_options(
        bits_flat,
        valid_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        proposal_mode,
        screen_kernel,
        lookup,
        one_cell_margins,
        pair_groups,
        0,
        PairTraversalMode::CrossGroupOnly,
        None,
        allow_parallel,
        None,
        None,
    )
}

/// Thresholded screen entry point used by the Max6 operational null gate.
///
/// When `score_threshold` is supplied, `top_k` is only retained as a legacy
/// API placeholder: every finite pair whose proposal score is strictly
/// greater than the threshold is returned.  This is deliberately different
/// from a Top-K proposal, because a fixed Top-K cap could discard a pair that
/// is significant under the independently calibrated screen threshold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    proposal_mode: ResidualProposalMode,
    screen_kernel: ResidualScreenKernel,
    lookup: &PackedYSumLookup,
    one_cell_margins: Option<OneCellMargins>,
    pair_groups: Option<&[usize]>,
    min_cell: usize,
    score_threshold: Option<f64>,
    allow_parallel: bool,
) -> Result<ResidualScreenResult, String> {
    scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold_impl(
        bits_flat,
        valid_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        proposal_mode,
        screen_kernel,
        lookup,
        one_cell_margins,
        pair_groups,
        min_cell,
        score_threshold,
        allow_parallel,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold_with_progress(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    proposal_mode: ResidualProposalMode,
    screen_kernel: ResidualScreenKernel,
    lookup: &PackedYSumLookup,
    one_cell_margins: Option<OneCellMargins>,
    pair_groups: Option<&[usize]>,
    min_cell: usize,
    score_threshold: Option<f64>,
    allow_parallel: bool,
    progress: &mut dyn FnMut(usize, usize) -> Result<(), String>,
) -> Result<ResidualScreenResult, String> {
    scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold_impl(
        bits_flat,
        valid_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        proposal_mode,
        screen_kernel,
        lookup,
        one_cell_margins,
        pair_groups,
        min_cell,
        score_threshold,
        allow_parallel,
        Some(progress),
    )
}

#[allow(clippy::too_many_arguments)]
fn scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold_impl(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    proposal_mode: ResidualProposalMode,
    screen_kernel: ResidualScreenKernel,
    lookup: &PackedYSumLookup,
    one_cell_margins: Option<OneCellMargins>,
    pair_groups: Option<&[usize]>,
    min_cell: usize,
    score_threshold: Option<f64>,
    allow_parallel: bool,
    progress: Option<&mut dyn FnMut(usize, usize) -> Result<(), String>>,
) -> Result<ResidualScreenResult, String> {
    scan_residual_pairs_packed_with_mode_options(
        bits_flat,
        valid_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        proposal_mode,
        screen_kernel,
        lookup,
        one_cell_margins,
        pair_groups,
        min_cell,
        PairTraversalMode::CrossGroupOnly,
        score_threshold,
        allow_parallel,
        progress,
        None,
    )
}

/// Build sorted local-row membership lists for a multi-window geneset.
///
/// The scanner uses these lists to enumerate only cross-group pairs.  Each
/// membership list is sorted because rows are appended in local-row order;
/// that lets the caller skip all members whose index is not greater than the
/// current anchor without materializing a second pair list.
fn build_sorted_group_members(groups: &[usize]) -> Vec<(usize, Vec<usize>)> {
    let mut by_group = HashMap::<usize, Vec<usize>>::new();
    for (row, &group) in groups.iter().enumerate() {
        by_group.entry(group).or_default().push(row);
    }
    let mut members = by_group.into_iter().collect::<Vec<_>>();
    members.sort_unstable_by_key(|(group, _)| *group);
    members
}

/// Visit each cross-group row whose local index is greater than `first`.
///
/// This is deliberately callback-based: the scanner avoids allocating an
/// `O(number_of_cross_pairs)` index vector while still skipping all within-
/// group pairs before entering the packed sufficient-statistics kernel.
fn for_each_cross_group_second(
    group_members: &[(usize, Vec<usize>)],
    groups: &[usize],
    first: usize,
    mut visit: impl FnMut(usize),
) {
    let first_group = groups[first];
    for &(group, ref members) in group_members.iter() {
        if group == first_group {
            continue;
        }
        let start = members.partition_point(|&second| second <= first);
        for &second in members[start..].iter() {
            visit(second);
        }
    }
}

fn packed_pair_cells_meet_min(
    first: &[u64],
    second: &[u64],
    first_valid: Option<&[u64]>,
    second_valid: Option<&[u64]>,
    n_samples: usize,
    min_cell: usize,
) -> bool {
    let mut counts = [0usize; 4];
    let needed_words = words_for_samples(n_samples);
    let mut processed = 0usize;
    for word in 0..needed_words {
        let tail = if word + 1 == needed_words {
            tail_mask(n_samples).unwrap_or(u64::MAX)
        } else {
            u64::MAX
        };
        let valid = first_valid.map(|bits| bits[word]).unwrap_or(u64::MAX)
            & second_valid.map(|bits| bits[word]).unwrap_or(u64::MAX)
            & tail;
        let first_bits = first[word] & valid;
        let second_bits = second[word] & valid;
        counts[0] =
            counts[0].saturating_add((!first_bits & !second_bits & valid).count_ones() as usize);
        counts[1] =
            counts[1].saturating_add((!first_bits & second_bits & valid).count_ones() as usize);
        counts[2] =
            counts[2].saturating_add((first_bits & !second_bits & valid).count_ones() as usize);
        counts[3] =
            counts[3].saturating_add((first_bits & second_bits & valid).count_ones() as usize);
        processed = processed.saturating_add(valid.count_ones() as usize);
        let remaining = n_samples.saturating_sub(processed);
        if counts
            .iter()
            .any(|&count| count.saturating_add(remaining) < min_cell)
        {
            return false;
        }
    }
    counts.iter().all(|&count| count >= min_cell)
}

#[cfg(test)]
fn cross_group_second_indices(
    group_members: &[(usize, Vec<usize>)],
    groups: &[usize],
    first: usize,
) -> Vec<usize> {
    let mut seconds = Vec::new();
    for_each_cross_group_second(group_members, groups, first, |second| seconds.push(second));
    seconds.sort_unstable();
    seconds
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PairTraversalMode {
    LegacyGroupFilter,
    CrossGroupOnly,
}

/// Common Gate5/Gate6d scanner implementation.
#[allow(clippy::too_many_arguments)]
fn scan_residual_pairs_packed_with_mode_options(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    proposal_mode: ResidualProposalMode,
    screen_kernel: ResidualScreenKernel,
    lookup: &PackedYSumLookup,
    one_cell_margins: Option<OneCellMargins>,
    pair_groups: Option<&[usize]>,
    min_cell: usize,
    pair_traversal: PairTraversalMode,
    score_threshold: Option<f64>,
    allow_parallel: bool,
    mut progress: Option<&mut dyn FnMut(usize, usize) -> Result<(), String>>,
    pair_scan_seconds: Option<&mut f64>,
) -> Result<ResidualScreenResult, String> {
    if n_rows < 2 {
        return Err("four-cell residual screen requires at least two markers".to_string());
    }
    let needed_words = words_for_samples(n_samples);
    let sample_tail = tail_mask(n_samples);
    if row_words < needed_words {
        return Err(format!(
            "four-cell residual screen row_words={row_words} smaller than required {needed_words}"
        ));
    }
    let required = n_rows
        .checked_mul(row_words)
        .ok_or_else(|| "four-cell residual screen packed size overflow".to_string())?;
    if bits_flat.len() < required {
        return Err(format!(
            "four-cell residual screen bits length={} smaller than required {required}",
            bits_flat.len()
        ));
    }
    if let Some(valid) = valid_flat {
        if valid.len() < required {
            return Err(format!(
                "four-cell residual screen valid bits length={} smaller than required {required}",
                valid.len()
            ));
        }
    }
    validate_continuous_y(residual, n_samples, "four-cell residual screen")?;
    if lookup.n_words() != needed_words {
        return Err(format!(
            "four-cell residual screen lookup words={} does not match required {needed_words}",
            lookup.n_words()
        ));
    }
    if score_threshold.is_some_and(|threshold| !threshold.is_finite()) {
        return Err("four-cell residual screen threshold must be finite".to_string());
    }
    if screen_kernel == ResidualScreenKernel::OneCell && valid_flat.is_some() {
        return Err(
            "one-cell residual screen requires valid_bits=None; use four_cell for masked data"
                .to_string(),
        );
    }
    if screen_kernel == ResidualScreenKernel::OneCell
        && one_cell_margins
            .as_ref()
            .is_none_or(|margins| margins.counts.len() != n_rows)
    {
        return Err(
            "one-cell residual screen requires margins for every packed marker row".to_string(),
        );
    }
    if let Some(groups) = pair_groups {
        if groups.len() != n_rows {
            return Err(format!(
                "four-cell residual screen pair-group length={} does not match n_rows={n_rows}",
                groups.len()
            ));
        }
    }
    let heap_capacity = top_k.min(1024);
    let first_rows_end = n_rows.saturating_sub(1);
    let proposal_source = match proposal_mode {
        ResidualProposalMode::Max5 => ResidualProposalSource::Max5,
        ResidualProposalMode::Max6 => ResidualProposalSource::Max6,
        ResidualProposalMode::NMax6 => ResidualProposalSource::NMax6,
    };
    let one_cell_skip_zero = std::env::var("JX_GARFIELD_EXPERIMENTAL_SCREEN_ZERO_SKIP")
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes"
            )
        })
        .unwrap_or(false);
    let group_members = pair_groups.map(build_sorted_group_members);
    let use_cross_group_only = pair_traversal == PairTraversalMode::CrossGroupOnly;
    let use_margin_min_cell =
        screen_kernel == ResidualScreenKernel::OneCell && valid_flat.is_none() && min_cell > 0;
    let score_pair = |first: usize,
                      first_row: &[u64],
                      first_valid: Option<&[u64]>,
                      second: usize|
     -> Option<CandidateHeapEntry> {
        let second_start = second * row_words;
        let second_row = &bits_flat[second_start..second_start + needed_words];
        let second_valid =
            valid_flat.map(|valid| &valid[second_start..second_start + needed_words]);
        let one_cell_stats = if use_margin_min_cell {
            let margins = one_cell_margins
                .as_ref()
                .expect("one-cell margins must be initialized");
            let (lower, upper) = one_cell_min_cell_n11_bounds(
                n_samples,
                margins.counts[first],
                margins.counts[second],
                min_cell,
            )?;
            let n11 = packed_n11_min_cell_pass_count_unrolled4_no_scratch(
                first_row, second_row, n_samples, lower, upper,
            )?;
            Some(one_cell_sufficient_stats_packed_no_valid_with_n11(
                first_row,
                second_row,
                needed_words,
                sample_tail,
                residual,
                first,
                second,
                margins,
                lookup,
                n11,
                one_cell_skip_zero,
            ))
        } else {
            None
        };
        if !use_margin_min_cell
            && min_cell > 0
            && !packed_pair_cells_meet_min(
                first_row,
                second_row,
                first_valid,
                second_valid,
                n_samples,
                min_cell,
            )
        {
            return None;
        }
        let stats = if let Some(stats) = one_cell_stats {
            stats
        } else {
            match screen_kernel {
                ResidualScreenKernel::OneCell => {
                    let margins = one_cell_margins
                        .as_ref()
                        .expect("one-cell margins must be initialized");
                    if one_cell_skip_zero {
                        one_cell_sufficient_stats_packed_no_valid_skip_zero(
                            first_row,
                            second_row,
                            needed_words,
                            sample_tail,
                            residual,
                            first,
                            second,
                            margins,
                            lookup,
                        )
                    } else {
                        one_cell_sufficient_stats_packed_no_valid(
                            first_row,
                            second_row,
                            needed_words,
                            sample_tail,
                            residual,
                            first,
                            second,
                            margins,
                            lookup,
                        )
                    }
                }
                ResidualScreenKernel::FourCell => {
                    if valid_flat.is_none() {
                        four_cell_sufficient_stats_packed_no_valid(
                            first_row,
                            second_row,
                            needed_words,
                            sample_tail,
                            lookup,
                        )
                    } else {
                        four_cell_sufficient_stats_packed_unchecked(
                            first_row,
                            second_row,
                            first_valid,
                            second_valid,
                            n_samples,
                            lookup,
                        )
                    }
                }
            }
        };
        let best_gate = best_proposal_gate_fused(stats, proposal_mode, include_xor)?;
        Some(CandidateHeapEntry {
            first,
            second,
            best_gate,
            proposal_score: best_gate.score,
            proposal_source,
        })
    };
    let scan_first = |first: usize,
                      mut heap: BinaryHeap<Reverse<CandidateHeapEntry>>,
                      mut pairs_scored: usize|
     -> (BinaryHeap<Reverse<CandidateHeapEntry>>, usize) {
        let first_start = first * row_words;
        let first_row = &bits_flat[first_start..first_start + needed_words];
        let first_valid = valid_flat.map(|valid| &valid[first_start..first_start + needed_words]);
        let mut score_second = |second| {
            if let Some(entry) = score_pair(first, first_row, first_valid, second) {
                pairs_scored = pairs_scored.saturating_add(1);
                push_top_k(&mut heap, entry, top_k);
            }
        };
        if use_cross_group_only {
            if let (Some(groups), Some(group_members)) = (pair_groups, group_members.as_ref()) {
                for_each_cross_group_second(group_members, groups, first, &mut score_second);
            } else {
                for second in (first + 1)..n_rows {
                    score_second(second);
                }
            }
        } else {
            for second in (first + 1)..n_rows {
                if let Some(groups) = pair_groups {
                    if groups[first] == groups[second] {
                        continue;
                    }
                }
                score_second(second);
            }
        }
        (heap, pairs_scored)
    };
    let empty_heap = || BinaryHeap::<Reverse<CandidateHeapEntry>>::with_capacity(heap_capacity);
    let all_pairs = n_rows
        .checked_mul(n_rows.saturating_sub(1))
        .and_then(|value| value.checked_div(2))
        .ok_or_else(|| "four-cell residual screen pair counter overflow".to_string())?;
    let pairs_evaluated = if let Some(groups) = pair_groups {
        let group_members = group_members
            .as_ref()
            .expect("pair-group membership must be built when groups are supplied");
        let within_group = group_members
            .iter()
            .map(|(_, members)| {
                members
                    .len()
                    .saturating_mul(members.len().saturating_sub(1))
                    / 2
            })
            .sum::<usize>();
        debug_assert_eq!(groups.len(), n_rows);
        all_pairs.saturating_sub(within_group)
    } else {
        all_pairs
    };
    let pair_scan_started = pair_scan_seconds.as_ref().map(|_| Instant::now());
    if proposal_mode == ResidualProposalMode::Max6
        && screen_kernel == ResidualScreenKernel::OneCell
        && valid_flat.is_none()
    {
        if let Some(gpu_ctx) =
            resolve_garfield_max6_gpu_context(n_rows, n_samples, pairs_evaluated)?
        {
            let margins = one_cell_margins
                .as_ref()
                .expect("one-cell margins must be initialized");
            match try_scan_residual_pairs_max6_gpu_with_progress(
                &gpu_ctx,
                bits_flat,
                row_words,
                n_rows,
                residual,
                n_samples,
                top_k,
                include_xor,
                lookup,
                margins,
                pair_groups,
                min_cell,
                score_threshold,
                pairs_evaluated,
                None,
                &mut progress,
            ) {
                Ok(result) => {
                    if let (Some(elapsed_out), Some(started)) =
                        (pair_scan_seconds, pair_scan_started)
                    {
                        *elapsed_out = started.elapsed().as_secs_f64();
                    }
                    return Ok(result);
                }
                Err(GarfieldGpuScanError::Progress(err)) => return Err(err),
                Err(GarfieldGpuScanError::Fallback(_)) => {}
            }
        }
    }
    let (entries, pairs_scored) =
        if score_threshold.is_some() || (top_k > 0 && top_k >= pairs_evaluated) {
            // When K covers the entire window, a heap only inserts every pair
            // twice (once into a local heap and once into the global heap). Keep a
            // flat exact entry vector and sort finalists once below.
            let mut entries = Vec::with_capacity(pairs_evaluated);
            let mut pairs_scored = 0usize;
            let progress_total = pairs_evaluated.max(1);
            let progress_chunk = (pairs_evaluated / 200).max(1);
            let mut next_progress = progress_chunk;
            let mut progress_pairs = 0usize;
            if let Some(callback) = progress.as_deref_mut() {
                callback(0, progress_total)?;
            }
            for first in 0..first_rows_end {
                let first_start = first * row_words;
                let first_row = &bits_flat[first_start..first_start + needed_words];
                let first_valid =
                    valid_flat.map(|valid| &valid[first_start..first_start + needed_words]);
                let row_pairs = {
                    let mut row_pairs = 0usize;
                    let mut score_second = |second| {
                        row_pairs = row_pairs.saturating_add(1);
                        if let Some(entry) = score_pair(first, first_row, first_valid, second) {
                            pairs_scored = pairs_scored.saturating_add(1);
                            if score_threshold
                                .map(|threshold| entry.proposal_score > threshold)
                                .unwrap_or(true)
                            {
                                entries.push(entry);
                            }
                        }
                    };
                    if use_cross_group_only {
                        if let (Some(groups), Some(group_members)) =
                            (pair_groups, group_members.as_ref())
                        {
                            for_each_cross_group_second(
                                group_members,
                                groups,
                                first,
                                &mut score_second,
                            );
                        } else {
                            for second in (first + 1)..n_rows {
                                score_second(second);
                            }
                        }
                    } else {
                        for second in (first + 1)..n_rows {
                            if let Some(groups) = pair_groups {
                                if groups[first] == groups[second] {
                                    continue;
                                }
                            }
                            score_second(second);
                        }
                    }
                    row_pairs
                };
                progress_pairs = progress_pairs.saturating_add(row_pairs);
                if let Some(callback) = progress.as_deref_mut() {
                    if progress_pairs >= next_progress || first + 1 == first_rows_end {
                        callback(progress_pairs, progress_total)?;
                        while next_progress <= progress_pairs {
                            next_progress = next_progress.saturating_add(progress_chunk);
                        }
                    }
                }
            }
            (entries, pairs_scored)
        } else {
            let first_rows = 0..first_rows_end;
            let (heap, pairs_scored) =
                if allow_parallel && rayon::current_num_threads() > 1 && n_rows >= 32 {
                    let (heap, pairs_scored) = first_rows
                        .into_par_iter()
                        .fold(
                            || (empty_heap(), 0usize),
                            |(heap, pairs_scored), first| scan_first(first, heap, pairs_scored),
                        )
                        .reduce(
                            || (empty_heap(), 0usize),
                            |(mut left_heap, left_scored), (right_heap, right_scored)| {
                                for Reverse(entry) in right_heap {
                                    push_top_k(&mut left_heap, entry, top_k);
                                }
                                (left_heap, left_scored.saturating_add(right_scored))
                            },
                        );
                    (heap, pairs_scored)
                } else {
                    let mut serial_heap = empty_heap();
                    let mut serial_scored = 0usize;
                    for first in first_rows {
                        let (row_heap, row_scored) = scan_first(first, empty_heap(), 0);
                        for Reverse(entry) in row_heap {
                            push_top_k(&mut serial_heap, entry, top_k);
                        }
                        serial_scored = serial_scored.saturating_add(row_scored);
                    }
                    (serial_heap, serial_scored)
                };
            (
                heap.into_iter()
                    .map(|Reverse(entry)| entry)
                    .collect::<Vec<_>>(),
                pairs_scored,
            )
        };
    if let (Some(elapsed_out), Some(started)) = (pair_scan_seconds, pair_scan_started) {
        *elapsed_out = started.elapsed().as_secs_f64();
    }
    let rebuild_candidate = |entry: CandidateHeapEntry| {
        let first_start = entry.first * row_words;
        let second_start = entry.second * row_words;
        let first_row = &bits_flat[first_start..first_start + needed_words];
        let second_row = &bits_flat[second_start..second_start + needed_words];
        let stats = match screen_kernel {
            ResidualScreenKernel::OneCell => one_cell_sufficient_stats_packed_no_valid(
                first_row,
                second_row,
                needed_words,
                sample_tail,
                residual,
                entry.first,
                entry.second,
                one_cell_margins
                    .as_ref()
                    .expect("one-cell margins must be initialized"),
                &lookup,
            ),
            ResidualScreenKernel::FourCell => {
                if valid_flat.is_none() {
                    four_cell_sufficient_stats_packed_no_valid(
                        first_row,
                        second_row,
                        needed_words,
                        sample_tail,
                        &lookup,
                    )
                } else {
                    let first_valid =
                        valid_flat.map(|valid| &valid[first_start..first_start + needed_words]);
                    let second_valid =
                        valid_flat.map(|valid| &valid[second_start..second_start + needed_words]);
                    four_cell_sufficient_stats_packed_unchecked(
                        first_row,
                        second_row,
                        first_valid,
                        second_valid,
                        n_samples,
                        &lookup,
                    )
                }
            }
        };
        let derived = derive_proposal_scores(stats, proposal_mode);
        ResidualScreenCandidate {
            first: entry.first,
            second: entry.second,
            best_gate: entry.best_gate,
            proposal_score: entry.proposal_score,
            proposal_source: entry.proposal_source,
            stats,
            derived,
        }
    };
    let mut candidates = entries
        .into_iter()
        .map(rebuild_candidate)
        .collect::<Vec<_>>();
    candidates.sort_unstable_by(|lhs, rhs| candidate_cmp(rhs, lhs));
    Ok(ResidualScreenResult {
        candidates,
        pairs_evaluated,
        pairs_scored,
        n_rows,
        n_samples,
    })
}

#[derive(Clone, Copy)]
struct ResidualBatchMembershipRecord {
    global_row: usize,
    margin_slot: usize,
    unit_index: usize,
    local_index: usize,
    group: Option<usize>,
}

#[derive(Clone, Copy)]
struct ResidualBatchMembership {
    unit_index: usize,
    local_index: usize,
    group: Option<usize>,
}

struct ResidualBatchSourceRow {
    global_row: usize,
    margin_slot: usize,
    membership_start: usize,
    membership_end: usize,
}

struct ResidualBatchPartnerCursor {
    unit_index: usize,
    anchor_group: Option<usize>,
    next_local_index: usize,
    current_local_index: usize,
    current_partner: usize,
}

#[derive(Clone, Copy, Debug)]
struct ResidualBatchFoldTiming {
    worker_index: usize,
    anchors: usize,
    wall_seconds: f64,
    finish_offset_seconds: f64,
}

struct ResidualBatchWorkerState {
    merge_task_seconds: f64,
    fold_started_at: Option<Instant>,
    fold_worker_index: Option<usize>,
    fold_anchor_count: usize,
    fold_timings: Vec<ResidualBatchFoldTiming>,
    topk_merge_task_seconds: f64,
    topk_merge_max_task_seconds: f64,
    topk_merge_task_count: usize,
    topk_merge_critical_path_seconds: f64,
    scan_reduce_critical_path_seconds: f64,
    heaps: Vec<BinaryHeap<Reverse<CandidateHeapEntry>>>,
    pairs_evaluated: Vec<usize>,
    pairs_scored: Vec<usize>,
    pairs_scored_unique: usize,
    score_offers: usize,
    pair_scan_profile: ResidualScreenPairScanProfile,
    cursors: Vec<ResidualBatchPartnerCursor>,
    cursor_heap: BinaryHeap<Reverse<(usize, usize)>>,
    recipients: Vec<usize>,
}

impl ResidualBatchWorkerState {
    fn new(n_units: usize, top_k: usize) -> Self {
        let heap_capacity = top_k.min(1024);
        Self {
            merge_task_seconds: 0.0,
            fold_started_at: None,
            fold_worker_index: None,
            fold_anchor_count: 0,
            fold_timings: Vec::new(),
            topk_merge_task_seconds: 0.0,
            topk_merge_max_task_seconds: 0.0,
            topk_merge_task_count: 0,
            topk_merge_critical_path_seconds: 0.0,
            scan_reduce_critical_path_seconds: 0.0,
            heaps: (0..n_units)
                .map(|_| BinaryHeap::with_capacity(heap_capacity))
                .collect(),
            pairs_evaluated: vec![0; n_units],
            pairs_scored: vec![0; n_units],
            pairs_scored_unique: 0,
            score_offers: 0,
            pair_scan_profile: ResidualScreenPairScanProfile::default(),
            cursors: Vec::with_capacity(n_units),
            cursor_heap: BinaryHeap::with_capacity(n_units),
            recipients: Vec::with_capacity(n_units),
        }
    }
}

#[inline]
fn residual_batch_unit_pairs_evaluated(unit: &ResidualScreenBatchUnit<'_>) -> usize {
    let n_rows = unit.selected_global_rows.len();
    let total_pairs = n_rows.saturating_mul(n_rows.saturating_sub(1)) / 2;
    let Some(groups) = unit.pair_groups else {
        return total_pairs;
    };

    let mut group_counts = HashMap::<usize, usize>::new();
    for &group in groups {
        *group_counts.entry(group).or_default() += 1;
    }
    let same_group_pairs = group_counts.values().fold(0usize, |sum, &count| {
        sum.saturating_add(count.saturating_mul(count.saturating_sub(1)) / 2)
    });
    total_pairs.saturating_sub(same_group_pairs)
}

fn residual_batch_advance_partner(
    units: &[ResidualScreenBatchUnit<'_>],
    anchor_global_row: usize,
    cursor: &mut ResidualBatchPartnerCursor,
) -> Option<usize> {
    let rows = units[cursor.unit_index].selected_global_rows;
    while cursor.next_local_index < rows.len() {
        let local_index = cursor.next_local_index;
        cursor.next_local_index += 1;
        let global_row = rows[local_index];
        if global_row <= anchor_global_row {
            continue;
        }
        if let Some(groups) = units[cursor.unit_index].pair_groups {
            if Some(groups[local_index]) == cursor.anchor_group {
                continue;
            }
        }
        cursor.current_local_index = local_index;
        return Some(global_row);
    }
    None
}

/// Whether two units share at least one pair that is eligible in both units.
/// Common rows are visited once; group counts avoid a quadratic pair walk.
fn residual_batch_units_share_eligible_pair(
    left: &ResidualScreenBatchUnit<'_>,
    right: &ResidualScreenBatchUnit<'_>,
) -> bool {
    let mut left_index = 0usize;
    let mut right_index = 0usize;
    let mut common_seen = 0usize;
    let mut left_group_counts = HashMap::<usize, usize>::new();
    let mut right_group_counts = HashMap::<usize, usize>::new();
    let mut group_pair_counts = HashMap::<(usize, usize), usize>::new();

    while left_index < left.selected_global_rows.len()
        && right_index < right.selected_global_rows.len()
    {
        let left_row = left.selected_global_rows[left_index];
        let right_row = right.selected_global_rows[right_index];
        if left_row < right_row {
            left_index += 1;
            continue;
        }
        if right_row < left_row {
            right_index += 1;
            continue;
        }

        let left_group = left.pair_groups.map(|groups| groups[left_index]);
        let right_group = right.pair_groups.map(|groups| groups[right_index]);
        let same_left_count = left_group
            .and_then(|group| left_group_counts.get(&group).copied())
            .unwrap_or(0);
        let same_right_count = right_group
            .and_then(|group| right_group_counts.get(&group).copied())
            .unwrap_or(0);
        let same_both_count = match (left_group, right_group) {
            (Some(left_group), Some(right_group)) => group_pair_counts
                .get(&(left_group, right_group))
                .copied()
                .unwrap_or(0),
            _ => 0,
        };
        let excluded_previous = same_left_count
            .saturating_add(same_right_count)
            .saturating_sub(same_both_count);
        if common_seen > excluded_previous {
            return true;
        }

        common_seen += 1;
        if let Some(group) = left_group {
            *left_group_counts.entry(group).or_default() += 1;
        }
        if let Some(group) = right_group {
            *right_group_counts.entry(group).or_default() += 1;
        }
        if let (Some(left_group), Some(right_group)) = (left_group, right_group) {
            *group_pair_counts
                .entry((left_group, right_group))
                .or_default() += 1;
        }
        left_index += 1;
        right_index += 1;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn residual_batch_scan_anchor(
    anchor_index: usize,
    profile_anchor: bool,
    bits_flat: &[u64],
    row_words: usize,
    units: &[ResidualScreenBatchUnit<'_>],
    margin_slots_by_unit: &[Vec<usize>],
    source_rows: &[ResidualBatchSourceRow],
    memberships: &[ResidualBatchMembership],
    margins: &OneCellMargins,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    min_cell: usize,
    include_xor: bool,
    lookup: &PackedYSumLookup,
    state: &mut ResidualBatchWorkerState,
) {
    let anchor = &source_rows[anchor_index];
    if profile_anchor {
        state.pair_scan_profile.sampled_anchors =
            state.pair_scan_profile.sampled_anchors.saturating_add(1);
    }
    let needed_words = words_for_samples(n_samples);
    let sample_tail = tail_mask(n_samples);
    let first_margin_slot = anchor.margin_slot;
    let first_count = margins.counts[first_margin_slot];
    let anchor_row_start = anchor.global_row * row_words;
    let anchor_row = &bits_flat[anchor_row_start..anchor_row_start + needed_words];
    let cursor_init_started = profile_anchor.then(Instant::now);
    state.cursors.clear();
    state.cursor_heap.clear();
    state.recipients.clear();

    for member in &memberships[anchor.membership_start..anchor.membership_end] {
        let mut cursor = ResidualBatchPartnerCursor {
            unit_index: member.unit_index,
            anchor_group: member.group,
            next_local_index: member.local_index + 1,
            current_local_index: member.local_index,
            current_partner: usize::MAX,
        };
        if let Some(partner_global_row) =
            residual_batch_advance_partner(units, anchor.global_row, &mut cursor)
        {
            cursor.current_partner = partner_global_row;
            state.cursors.push(cursor);
        }
    }
    let use_linear_cursors = state.cursors.len() <= 16;
    if !use_linear_cursors {
        for (cursor_index, cursor) in state.cursors.iter().enumerate() {
            state
                .cursor_heap
                .push(Reverse((cursor.current_partner, cursor_index)));
        }
    }
    if let Some(started) = cursor_init_started {
        state.pair_scan_profile.cursor_merge_seconds += started.elapsed().as_secs_f64();
    }

    loop {
        let (partner_global_row, first_cursor_index) = if use_linear_cursors {
            let mut min_partner = usize::MAX;
            let mut min_idx = 0usize;
            for (idx, cursor) in state.cursors.iter().enumerate() {
                if cursor.current_partner < min_partner {
                    min_partner = cursor.current_partner;
                    min_idx = idx;
                }
            }
            if min_partner == usize::MAX {
                break;
            }
            (min_partner, min_idx)
        } else {
            match state.cursor_heap.peek().copied() {
                Some(Reverse(pair)) => pair,
                None => break,
            }
        };
        let first_cursor = &state.cursors[first_cursor_index];
        let second_margin_slot =
            margin_slots_by_unit[first_cursor.unit_index][first_cursor.current_local_index];
        let second_count = margins.counts[second_margin_slot];
        let partner_row_start = partner_global_row * row_words;
        let partner_row = &bits_flat[partner_row_start..partner_row_start + needed_words];
        if profile_anchor {
            state.pair_scan_profile.sampled_pairs =
                state.pair_scan_profile.sampled_pairs.saturating_add(1);
        }

        let best_gate = if min_cell > 0 && !profile_anchor && needed_words <= 16 {
            one_cell_min_cell_n11_bounds(n_samples, first_count, second_count, min_cell)
                .and_then(|(lower, upper)| {
                    one_cell_min_cell_and_stats_small(
                        anchor_row,
                        partner_row,
                        needed_words,
                        sample_tail,
                        n_samples,
                        lower,
                        upper,
                        residual,
                        first_margin_slot,
                        second_margin_slot,
                        margins,
                        lookup,
                    )
                })
                .and_then(|stats| best_max6_gate_fused_score_only(stats, include_xor))
        } else {
            let min_cell_n11 = if min_cell > 0 {
                let min_cell_started = profile_anchor.then(Instant::now);
                let n11 =
                    one_cell_min_cell_n11_bounds(n_samples, first_count, second_count, min_cell)
                        .and_then(|(lower, upper)| {
                            packed_n11_min_cell_pass_count_unrolled4_no_scratch(
                                anchor_row,
                                partner_row,
                                n_samples,
                                lower,
                                upper,
                            )
                        });
                if let Some(started) = min_cell_started {
                    state.pair_scan_profile.min_cell_gate_seconds +=
                        started.elapsed().as_secs_f64();
                }
                n11
            } else {
                None
            };
            let min_cell_passes = min_cell == 0 || min_cell_n11.is_some();
            if min_cell_passes {
                let sufficient_stats_started = profile_anchor.then(Instant::now);
                let stats = if let Some(n11) = min_cell_n11 {
                    one_cell_sufficient_stats_packed_no_valid_with_n11(
                        anchor_row,
                        partner_row,
                        needed_words,
                        sample_tail,
                        residual,
                        first_margin_slot,
                        second_margin_slot,
                        margins,
                        lookup,
                        n11,
                        true,
                    )
                } else {
                    one_cell_sufficient_stats_packed_no_valid_skip_zero(
                        anchor_row,
                        partner_row,
                        needed_words,
                        sample_tail,
                        residual,
                        first_margin_slot,
                        second_margin_slot,
                        margins,
                        lookup,
                    )
                };
                let best_gate = best_max6_gate_fused_score_only(stats, include_xor);
                if let Some(started) = sufficient_stats_started {
                    state.pair_scan_profile.sufficient_stats_seconds +=
                        started.elapsed().as_secs_f64();
                }
                best_gate
            } else {
                None
            }
        };

        state.recipients.clear();
        let cursor_merge_started = profile_anchor.then(Instant::now);
        if use_linear_cursors {
            for cursor in state.cursors.iter_mut() {
                if cursor.current_partner == partner_global_row {
                    if best_gate.is_some() {
                        state.recipients.push(cursor.unit_index);
                    }
                    cursor.current_partner =
                        residual_batch_advance_partner(units, anchor.global_row, cursor)
                            .unwrap_or(usize::MAX);
                }
            }
        } else {
            while let Some(Reverse((current_partner, cursor_index))) =
                state.cursor_heap.peek().copied()
            {
                if current_partner != partner_global_row {
                    break;
                }
                state.cursor_heap.pop();
                let cursor = &mut state.cursors[cursor_index];
                if best_gate.is_some() {
                    state.recipients.push(cursor.unit_index);
                }
                if let Some(next_global_row) =
                    residual_batch_advance_partner(units, anchor.global_row, cursor)
                {
                    cursor.current_partner = next_global_row;
                    state
                        .cursor_heap
                        .push(Reverse((next_global_row, cursor_index)));
                }
            }
        }
        if let Some(started) = cursor_merge_started {
            state.pair_scan_profile.cursor_merge_seconds += started.elapsed().as_secs_f64();
        }

        let Some(best_gate) = best_gate else {
            continue;
        };
        if profile_anchor {
            state.pair_scan_profile.sampled_scored_pairs = state
                .pair_scan_profile
                .sampled_scored_pairs
                .saturating_add(1);
            state.pair_scan_profile.sampled_score_offers = state
                .pair_scan_profile
                .sampled_score_offers
                .saturating_add(state.recipients.len());
        }
        let entry = CandidateHeapEntry {
            first: anchor.global_row,
            second: partner_global_row,
            best_gate,
            proposal_score: best_gate.score,
            proposal_source: ResidualProposalSource::Max6,
        };
        state.pairs_scored_unique = state.pairs_scored_unique.saturating_add(1);
        state.score_offers = state.score_offers.saturating_add(state.recipients.len());
        let topk_offer_started = profile_anchor.then(Instant::now);
        for unit_index in state.recipients.iter().copied() {
            state.pairs_scored[unit_index] = state.pairs_scored[unit_index].saturating_add(1);
            push_top_k(&mut state.heaps[unit_index], entry, top_k);
        }
        if let Some(started) = topk_offer_started {
            state.pair_scan_profile.topk_offer_seconds += started.elapsed().as_secs_f64();
        }
    }
}

/// Screen a bounded batch of units by merging their actual sorted LD-tag
/// memberships. Shared eligible pairs are scored once and offered to every
/// unit-local heap; batches without a shared eligible pair use the direct
/// per-unit scanner.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_residual_pairs_packed_max6_batch(
    bits_flat: &[u64],
    row_words: usize,
    units: &[ResidualScreenBatchUnit<'_>],
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    min_cell: usize,
    lookup: &PackedYSumLookup,
    margin_table: &OneCellMarginTable,
    allow_parallel: bool,
) -> Result<ResidualScreenBatchResult, String> {
    let platform_default = max6_fold_min_anchor_len_default();
    let min_anchor_len = std::env::var("JX_GARFIELD_MAX6_FOLD_MIN_ANCHORS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(platform_default);
    scan_residual_pairs_packed_max6_batch_with_min_anchor_len_and_profile(
        bits_flat,
        row_words,
        units,
        residual,
        n_samples,
        top_k,
        min_cell,
        lookup,
        margin_table,
        allow_parallel,
        min_anchor_len,
        super::garfield_pair_scan_profile_enabled(),
    )
}

#[inline]
fn max6_fold_min_anchor_len_default() -> usize {
    16
}

// Keep several stealable anchor chunks per worker while limiting partial-heap merge fanout.
const MAX6_ANCHOR_CHUNKS_PER_THREAD: usize = 16;
const MAX6_PROFILED_ANCHORS_PER_BATCH: usize = 2;

#[inline]
fn max6_pair_scan_profile_anchor_stride(n_anchors: usize) -> usize {
    n_anchors.div_ceil(MAX6_PROFILED_ANCHORS_PER_BATCH).max(1)
}

#[inline]
fn max6_pair_scan_profile_anchor_selected(anchor_index: usize, stride: usize) -> bool {
    anchor_index % stride.max(1) == 0
}

#[inline]
fn max6_anchor_chunk_len(n_anchors: usize, n_threads: usize, min_anchor_len: usize) -> usize {
    let target_chunk_count = n_threads
        .max(1)
        .saturating_mul(MAX6_ANCHOR_CHUNKS_PER_THREAD);
    n_anchors
        .div_ceil(target_chunk_count)
        .max(min_anchor_len.max(1))
}

#[allow(clippy::too_many_arguments)]
fn scan_residual_pairs_packed_max6_batch_with_min_anchor_len_and_profile(
    bits_flat: &[u64],
    row_words: usize,
    units: &[ResidualScreenBatchUnit<'_>],
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    min_cell: usize,
    lookup: &PackedYSumLookup,
    margin_table: &OneCellMarginTable,
    allow_parallel: bool,
    min_anchor_len: usize,
    profile_pair_scan: bool,
) -> Result<ResidualScreenBatchResult, String> {
    let prepare_started = Instant::now();
    if row_words == 0 {
        return Err("Max6 batch screen row_words must be greater than zero".to_string());
    }
    let needed_words = words_for_samples(n_samples);
    if row_words < needed_words {
        return Err(format!(
            "Max6 batch screen row_words={row_words} smaller than required {needed_words}"
        ));
    }
    validate_continuous_y(residual, n_samples, "Max6 batch screen")?;
    if lookup.n_words() != needed_words {
        return Err(format!(
            "Max6 batch screen lookup words={} does not match required {needed_words}",
            lookup.n_words()
        ));
    }
    if margin_table.n_samples != n_samples {
        return Err(format!(
            "Max6 batch screen margin samples={} does not match n_samples={n_samples}",
            margin_table.n_samples
        ));
    }
    let packed_rows = bits_flat.len() / row_words;
    let membership_count = units
        .iter()
        .try_fold(0usize, |count, unit| {
            count.checked_add(unit.selected_global_rows.len())
        })
        .ok_or_else(|| "Max6 batch screen membership count overflow".to_string())?;
    if units.iter().any(|unit| {
        unit.selected_global_rows
            .windows(2)
            .any(|rows| rows[0] >= rows[1])
            || unit
                .selected_global_rows
                .last()
                .is_some_and(|&row| row >= packed_rows)
            || unit
                .pair_groups
                .is_some_and(|groups| groups.len() != unit.selected_global_rows.len())
    }) {
        return Err("Max6 batch screen unit rows/groups are invalid or unsorted".to_string());
    }
    if units.is_empty() {
        return Ok(ResidualScreenBatchResult {
            units: Vec::new(),
            pairs_scored_unique: 0,
            score_offers: 0,
            used_direct_fallback: true,
            timing: ResidualScreenBatchTiming::default(),
        });
    }
    ensure_garfield_blas_backend()?;

    let has_shared_eligible_pair = (0..units.len()).any(|left| {
        ((left + 1)..units.len())
            .any(|right| residual_batch_units_share_eligible_pair(&units[left], &units[right]))
    });
    if !has_shared_eligible_pair {
        let prepare_wall_seconds = prepare_started.elapsed().as_secs_f64();
        let scan_started = Instant::now();
        let scan_one =
            |unit: &ResidualScreenBatchUnit<'_>| -> Result<ResidualScreenResult, String> {
                let n_rows = unit.selected_global_rows.len();
                if n_rows < 2 {
                    return Ok(ResidualScreenResult {
                        candidates: Vec::new(),
                        pairs_evaluated: 0,
                        pairs_scored: 0,
                        n_rows,
                        n_samples,
                    });
                }
                let packed = gather_rows_by_indices(
                    bits_flat,
                    row_words,
                    unit.selected_global_rows,
                    "Max6 direct batch fallback rows",
                )?;
                let margins = margin_table.select(unit.selected_global_rows)?;
                scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                    packed.as_slice(),
                    None,
                    row_words,
                    n_rows,
                    residual,
                    n_samples,
                    top_k,
                    true,
                    ResidualProposalMode::Max6,
                    ResidualScreenKernel::OneCell,
                    lookup,
                    Some(margins),
                    unit.pair_groups,
                    min_cell,
                    None,
                    false,
                )
            };
        let results = if allow_parallel && rayon::current_num_threads() > 1 && units.len() > 1 {
            units
                .par_iter()
                .map(scan_one)
                .collect::<Result<Vec<_>, String>>()?
        } else {
            units
                .iter()
                .map(scan_one)
                .collect::<Result<Vec<_>, String>>()?
        };
        let pairs_scored = results
            .iter()
            .map(|result| result.pairs_scored)
            .fold(0usize, usize::saturating_add);
        return Ok(ResidualScreenBatchResult {
            units: results,
            pairs_scored_unique: pairs_scored,
            score_offers: pairs_scored,
            used_direct_fallback: true,
            timing: ResidualScreenBatchTiming {
                prepare_wall_seconds,
                scan_merge_wall_seconds: scan_started.elapsed().as_secs_f64(),
                memberships: membership_count,
                parallel: allow_parallel && rayon::current_num_threads() > 1 && units.len() > 1,
                ..Default::default()
            },
        });
    }

    let (min_row, max_row) = units.iter().fold((usize::MAX, 0usize), |(mn, mx), unit| {
        match (
            unit.selected_global_rows.first(),
            unit.selected_global_rows.last(),
        ) {
            (Some(&first), Some(&last)) => (mn.min(first), mx.max(last)),
            _ => (mn, mx),
        }
    });
    let span = if min_row <= max_row {
        max_row - min_row + 1
    } else {
        0
    };
    let (all_rows, margin_slots_by_unit) = if span > 0 && span <= 2_000_000 {
        let mut row_to_slot = vec![u32::MAX; span];
        for unit in units {
            for &global_row in unit.selected_global_rows {
                row_to_slot[global_row - min_row] = 0;
            }
        }
        let mut all_rows = Vec::new();
        for (offset, slot) in row_to_slot.iter_mut().enumerate() {
            if *slot != u32::MAX {
                *slot = all_rows.len() as u32;
                all_rows.push(min_row + offset);
            }
        }
        let mut margin_slots_by_unit = Vec::with_capacity(units.len());
        for unit in units {
            let mut margin_slots = Vec::with_capacity(unit.selected_global_rows.len());
            for &global_row in unit.selected_global_rows {
                margin_slots.push(row_to_slot[global_row - min_row] as usize);
            }
            margin_slots_by_unit.push(margin_slots);
        }
        (all_rows, margin_slots_by_unit)
    } else {
        let mut all_rows = Vec::with_capacity(membership_count);
        for unit in units {
            all_rows.extend_from_slice(unit.selected_global_rows);
        }
        all_rows.sort_unstable();
        all_rows.dedup();
        let mut margin_slots_by_unit = Vec::with_capacity(units.len());
        for unit in units {
            let mut margin_slots = Vec::with_capacity(unit.selected_global_rows.len());
            for &global_row in unit.selected_global_rows {
                let margin_slot = all_rows
                    .binary_search(&global_row)
                    .expect("batch margin rows contain every unit membership");
                margin_slots.push(margin_slot);
            }
            margin_slots_by_unit.push(margin_slots);
        }
        (all_rows, margin_slots_by_unit)
    };
    let margins = margin_table.select(all_rows.as_slice())?;

    let pairs_evaluated_by_unit = units
        .iter()
        .map(residual_batch_unit_pairs_evaluated)
        .collect::<Vec<_>>();

    let prepare_wall_seconds = prepare_started.elapsed().as_secs_f64();
    let batch_pairs_hint: usize = pairs_evaluated_by_unit
        .iter()
        .copied()
        .fold(0usize, usize::saturating_add);
    if let Some(gpu_ctx) =
        resolve_garfield_max6_gpu_context(all_rows.len(), n_samples, batch_pairs_hint)?
    {
        match try_scan_residual_pairs_max6_batch_gpu(
            &gpu_ctx,
            bits_flat,
            row_words,
            units,
            all_rows.as_slice(),
            &margins,
            margin_slots_by_unit.as_slice(),
            pairs_evaluated_by_unit.as_slice(),
            residual,
            n_samples,
            top_k,
            min_cell,
            lookup,
            prepare_wall_seconds,
            all_rows.len(),
            membership_count,
            None,
        ) {
            Ok(result) => return Ok(result),
            Err(err) => {
                use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
                static FALLBACK_COUNT: AtomicUsize = AtomicUsize::new(0);
                let count = FALLBACK_COUNT.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                if count == 1 || super::garfield_stage_profile_enabled() {
                    crate::bed2bit_gpu::emit_native_notice("info", &format!(
                        "[MAX6-GPU-FALLBACK] count={} m_unique={} n_samples={} reason={}",
                        count,
                        all_rows.len(),
                        n_samples,
                        err
                    ));
                }
            }
        }
    }

    let cpu_prep_started = Instant::now();
    let mut records = Vec::with_capacity(membership_count);
    for (unit_index, unit) in units.iter().enumerate() {
        let margin_slots = &margin_slots_by_unit[unit_index];
        for (local_index, &global_row) in unit.selected_global_rows.iter().enumerate() {
            records.push(ResidualBatchMembershipRecord {
                global_row,
                margin_slot: margin_slots[local_index],
                unit_index,
                local_index,
                group: unit.pair_groups.map(|groups| groups[local_index]),
            });
        }
    }
    records.sort_unstable_by_key(|record| (record.global_row, record.unit_index));
    let mut source_rows = Vec::<ResidualBatchSourceRow>::with_capacity(all_rows.len());
    let mut memberships = Vec::<ResidualBatchMembership>::with_capacity(records.len());
    let mut record_start = 0usize;
    while record_start < records.len() {
        let global_row = records[record_start].global_row;
        let margin_slot = records[record_start].margin_slot;
        let membership_start = memberships.len();
        let mut record_end = record_start + 1;
        memberships.push(ResidualBatchMembership {
            unit_index: records[record_start].unit_index,
            local_index: records[record_start].local_index,
            group: records[record_start].group,
        });
        while record_end < records.len() && records[record_end].global_row == global_row {
            let record = records[record_end];
            memberships.push(ResidualBatchMembership {
                unit_index: record.unit_index,
                local_index: record.local_index,
                group: record.group,
            });
            record_end += 1;
        }
        source_rows.push(ResidualBatchSourceRow {
            global_row,
            margin_slot,
            membership_start,
            membership_end: memberships.len(),
        });
        record_start = record_end;
    }
    let prepare_wall_seconds = prepare_wall_seconds + cpu_prep_started.elapsed().as_secs_f64();
    let parallel = allow_parallel && rayon::current_num_threads() > 1 && source_rows.len() >= 32;
    let scan_started = Instant::now();
    let profile_anchor_stride = max6_pair_scan_profile_anchor_stride(source_rows.len());
    let worker_state = || ResidualBatchWorkerState::new(units.len(), top_k);
    let mut state = if parallel {
        let anchors_per_chunk = max6_anchor_chunk_len(
            source_rows.len(),
            rayon::current_num_threads(),
            min_anchor_len,
        );
        let anchor_chunk_count = source_rows.len().div_ceil(anchors_per_chunk);
        (0..anchor_chunk_count)
            .into_par_iter()
            .with_max_len(4)
            .fold(worker_state, |mut state, chunk_index| {
                if state.fold_started_at.is_none() {
                    state.fold_started_at = Some(Instant::now());
                    state.fold_worker_index = rayon::current_thread_index();
                }
                let anchor_start = chunk_index * anchors_per_chunk;
                let anchor_end = anchor_start
                    .saturating_add(anchors_per_chunk)
                    .min(source_rows.len());
                for anchor_index in anchor_start..anchor_end {
                    state.fold_anchor_count += 1;
                    residual_batch_scan_anchor(
                        anchor_index,
                        profile_pair_scan
                            && max6_pair_scan_profile_anchor_selected(
                                anchor_index,
                                profile_anchor_stride,
                            ),
                        bits_flat,
                        row_words,
                        units,
                        margin_slots_by_unit.as_slice(),
                        source_rows.as_slice(),
                        memberships.as_slice(),
                        &margins,
                        residual,
                        n_samples,
                        top_k,
                        min_cell,
                        true,
                        lookup,
                        &mut state,
                    );
                }
                state
            })
            .map(|mut state| {
                if let Some(started_at) = state.fold_started_at.take() {
                    let wall_seconds = started_at.elapsed().as_secs_f64();
                    let worker_index = state.fold_worker_index.unwrap_or(0);
                    state.scan_reduce_critical_path_seconds = wall_seconds;
                    state.fold_timings.push(ResidualBatchFoldTiming {
                        worker_index,
                        anchors: state.fold_anchor_count,
                        wall_seconds,
                        finish_offset_seconds: scan_started.elapsed().as_secs_f64(),
                    });
                }
                state
            })
            .reduce(worker_state, |mut left, mut right| {
                let merge_started = Instant::now();
                let topk_merge_started = Instant::now();
                for unit_index in 0..units.len() {
                    for Reverse(entry) in right.heaps[unit_index].drain() {
                        push_top_k(&mut left.heaps[unit_index], entry, top_k);
                    }
                }
                let topk_merge_seconds = topk_merge_started.elapsed().as_secs_f64();
                let left_merge_critical_path = left.topk_merge_critical_path_seconds;
                let right_merge_critical_path = right.topk_merge_critical_path_seconds;
                left.topk_merge_critical_path_seconds = reduce_critical_path_seconds(
                    left_merge_critical_path,
                    right_merge_critical_path,
                    topk_merge_seconds,
                );
                let left_scan_critical_path = left.scan_reduce_critical_path_seconds;
                let right_scan_critical_path = right.scan_reduce_critical_path_seconds;
                left.scan_reduce_critical_path_seconds = reduce_critical_path_seconds(
                    left_scan_critical_path,
                    right_scan_critical_path,
                    topk_merge_seconds,
                );
                left.topk_merge_task_seconds += right.topk_merge_task_seconds + topk_merge_seconds;
                left.topk_merge_max_task_seconds = left
                    .topk_merge_max_task_seconds
                    .max(right.topk_merge_max_task_seconds)
                    .max(topk_merge_seconds);
                left.topk_merge_task_count = left
                    .topk_merge_task_count
                    .saturating_add(right.topk_merge_task_count)
                    .saturating_add(1);
                left.fold_timings.append(&mut right.fold_timings);
                for unit_index in 0..units.len() {
                    left.pairs_scored[unit_index] = left.pairs_scored[unit_index]
                        .saturating_add(right.pairs_scored[unit_index]);
                }
                left.pairs_scored_unique = left
                    .pairs_scored_unique
                    .saturating_add(right.pairs_scored_unique);
                left.score_offers = left.score_offers.saturating_add(right.score_offers);
                left.pair_scan_profile.merge(right.pair_scan_profile);
                left.merge_task_seconds +=
                    right.merge_task_seconds + merge_started.elapsed().as_secs_f64();
                left
            })
    } else {
        let mut state = worker_state();
        for anchor_index in 0..source_rows.len() {
            residual_batch_scan_anchor(
                anchor_index,
                profile_pair_scan
                    && max6_pair_scan_profile_anchor_selected(anchor_index, profile_anchor_stride),
                bits_flat,
                row_words,
                units,
                margin_slots_by_unit.as_slice(),
                source_rows.as_slice(),
                memberships.as_slice(),
                &margins,
                residual,
                n_samples,
                top_k,
                min_cell,
                true,
                lookup,
                &mut state,
            );
        }
        state
    };

    state.pairs_evaluated = pairs_evaluated_by_unit;
    let scan_merge_wall_seconds = scan_started.elapsed().as_secs_f64();
    let fold_task_count = state.fold_timings.len();
    let fold_task_wall_sum_seconds = state
        .fold_timings
        .iter()
        .map(|timing| timing.wall_seconds)
        .sum::<f64>();
    let fold_task_wall_max_seconds = state
        .fold_timings
        .iter()
        .map(|timing| timing.wall_seconds)
        .fold(0.0, f64::max);
    let fold_anchor_count_min = state
        .fold_timings
        .iter()
        .map(|timing| timing.anchors)
        .min()
        .unwrap_or(0);
    let fold_anchor_count_max = state
        .fold_timings
        .iter()
        .map(|timing| timing.anchors)
        .max()
        .unwrap_or(0);
    let last_fold_finish_seconds = state
        .fold_timings
        .iter()
        .map(|timing| timing.finish_offset_seconds)
        .fold(0.0, f64::max);
    let mut worker_task_wall_seconds = Vec::<f64>::new();
    let mut worker_last_finish_seconds = Vec::<Option<f64>>::new();
    for timing in &state.fold_timings {
        if worker_task_wall_seconds.len() <= timing.worker_index {
            worker_task_wall_seconds.resize(timing.worker_index + 1, 0.0);
            worker_last_finish_seconds.resize(timing.worker_index + 1, None);
        }
        worker_task_wall_seconds[timing.worker_index] += timing.wall_seconds;
        worker_last_finish_seconds[timing.worker_index] = Some(
            worker_last_finish_seconds[timing.worker_index]
                .unwrap_or(0.0_f64)
                .max(timing.finish_offset_seconds),
        );
    }
    let mut active_worker_task_wall_seconds = worker_task_wall_seconds
        .iter()
        .copied()
        .filter(|seconds| *seconds > 0.0)
        .collect::<Vec<_>>();
    active_worker_task_wall_seconds.sort_unstable_by(f64::total_cmp);
    let fold_active_workers = active_worker_task_wall_seconds.len();
    let worker_task_wall_min_seconds = active_worker_task_wall_seconds
        .first()
        .copied()
        .unwrap_or(0.0);
    let worker_task_wall_median_seconds = active_worker_task_wall_seconds
        .get(fold_active_workers / 2)
        .copied()
        .unwrap_or(0.0);
    let worker_task_wall_max_seconds = active_worker_task_wall_seconds
        .last()
        .copied()
        .unwrap_or(0.0);
    let active_worker_finish_times = worker_last_finish_seconds
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let worker_finish_skew_seconds = active_worker_finish_times
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        - active_worker_finish_times
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
    let worker_finish_skew_seconds = if worker_finish_skew_seconds.is_finite() {
        worker_finish_skew_seconds
    } else {
        0.0
    };
    let post_last_fold_tail_seconds = if last_fold_finish_seconds.is_finite() {
        (scan_merge_wall_seconds - last_fold_finish_seconds).max(0.0)
    } else {
        0.0
    };
    let finalize_started = Instant::now();
    let mut results = Vec::with_capacity(units.len());
    for (unit_index, unit) in units.iter().enumerate() {
        let mut candidates = Vec::with_capacity(state.heaps[unit_index].len());
        for Reverse(entry) in state.heaps[unit_index].drain() {
            let first_local = unit
                .selected_global_rows
                .binary_search(&entry.first)
                .expect("batch finalist first endpoint belongs to unit");
            let second_local = unit
                .selected_global_rows
                .binary_search(&entry.second)
                .expect("batch finalist second endpoint belongs to unit");
            let first_start = entry.first * row_words;
            let second_start = entry.second * row_words;
            let first_row = &bits_flat[first_start..first_start + needed_words];
            let second_row = &bits_flat[second_start..second_start + needed_words];
            let stats = one_cell_sufficient_stats_packed_no_valid(
                first_row,
                second_row,
                needed_words,
                tail_mask(n_samples),
                residual,
                margin_slots_by_unit[unit_index][first_local],
                margin_slots_by_unit[unit_index][second_local],
                &margins,
                lookup,
            );
            let derived = derive_proposal_scores(stats, ResidualProposalMode::Max6);
            let best_gate = best_gate_for_proposal(&derived, ResidualProposalMode::Max6, true)
                .unwrap_or(entry.best_gate);
            candidates.push(ResidualScreenCandidate {
                first: first_local,
                second: second_local,
                best_gate,
                proposal_score: best_gate.score,
                proposal_source: entry.proposal_source,
                stats,
                derived,
            });
        }
        candidates.sort_unstable_by(|left, right| candidate_cmp(right, left));
        results.push(ResidualScreenResult {
            candidates,
            pairs_evaluated: state.pairs_evaluated[unit_index],
            pairs_scored: state.pairs_scored[unit_index],
            n_rows: unit.selected_global_rows.len(),
            n_samples,
        });
    }
    Ok(ResidualScreenBatchResult {
        units: results,
        pairs_scored_unique: state.pairs_scored_unique,
        score_offers: state.score_offers,
        used_direct_fallback: false,
        timing: ResidualScreenBatchTiming {
            prepare_wall_seconds,
            scan_merge_wall_seconds,
            merge_task_seconds: state.merge_task_seconds,
            fold_task_count,
            fold_task_wall_sum_seconds,
            fold_task_wall_max_seconds,
            fold_anchor_count_min,
            fold_anchor_count_max,
            fold_active_workers,
            worker_task_wall_min_seconds,
            worker_task_wall_median_seconds,
            worker_task_wall_max_seconds,
            worker_finish_skew_seconds,
            post_last_fold_tail_seconds,
            topk_merge_task_seconds: state.topk_merge_task_seconds,
            topk_merge_max_task_seconds: state.topk_merge_max_task_seconds,
            topk_merge_task_count: state.topk_merge_task_count,
            topk_merge_critical_path_seconds: state.topk_merge_critical_path_seconds,
            scan_reduce_critical_path_seconds: state.scan_reduce_critical_path_seconds,
            finalize_wall_seconds: finalize_started.elapsed().as_secs_f64(),
            source_rows: source_rows.len(),
            memberships: membership_count,
            pair_scan_profile: state.pair_scan_profile,
            gpu_batch: ResidualScreenGpuBatchTiming::default(),
            parallel,
        },
    })
}

/// Recompute the frozen Max6 score and four-cell summaries for a supplied
/// candidate list.
///
/// The proposal stage may use a dense weighted-Gram kernel and a different
/// floating-point accumulation order.  This function deliberately uses the
/// same packed four-cell primitive as the exhaustive scanner, so the retained
/// candidates have the exact Max6 score, gate label, tie-breaking fields, and
/// cell sums used by the reference implementation.  `row_ids` maps the
/// compact packed rows in `bits_flat` back to their marker indices in the full
/// window.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn rerank_residual_pairs_packed(
    bits_flat: &[u64],
    valid_flat: Option<&[u64]>,
    row_words: usize,
    row_ids: &[usize],
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    candidate_pairs: &[(usize, usize)],
    top_k: usize,
    include_xor: bool,
) -> Result<ResidualScreenResult, String> {
    if n_rows < 2 {
        return Err("four-cell residual rerank requires at least two markers".to_string());
    }
    let needed_words = words_for_samples(n_samples);
    let sample_tail = tail_mask(n_samples);
    if row_words < needed_words {
        return Err(format!(
            "four-cell residual rerank row_words={row_words} smaller than required {needed_words}"
        ));
    }
    let required = row_ids
        .len()
        .checked_mul(row_words)
        .ok_or_else(|| "four-cell residual rerank packed size overflow".to_string())?;
    if bits_flat.len() < required {
        return Err(format!(
            "four-cell residual rerank bits length={} smaller than required {required}",
            bits_flat.len()
        ));
    }
    if let Some(valid) = valid_flat {
        if valid.len() < required {
            return Err(format!(
                "four-cell residual rerank valid bits length={} smaller than required {required}",
                valid.len()
            ));
        }
    }
    validate_continuous_y(residual, n_samples, "four-cell residual rerank")?;

    let mut compact_rows = HashMap::with_capacity(row_ids.len());
    for (compact_idx, &row_id) in row_ids.iter().enumerate() {
        if row_id >= n_rows {
            return Err(format!(
                "four-cell residual rerank row id out of range: {row_id} (n_rows={n_rows})"
            ));
        }
        if compact_rows.insert(row_id, compact_idx).is_some() {
            return Err(format!(
                "four-cell residual rerank row id appears more than once: {row_id}"
            ));
        }
    }

    let lookup = PackedYSumLookup::build(residual, n_samples)?;
    let mut seen = HashSet::with_capacity(candidate_pairs.len());
    let mut candidates = Vec::with_capacity(candidate_pairs.len().min(top_k));
    let mut pairs_scored = 0usize;

    for &(raw_first, raw_second) in candidate_pairs {
        if raw_first == raw_second {
            return Err(format!(
                "four-cell residual rerank candidate is not a pair: ({raw_first}, {raw_second})"
            ));
        }
        let (first, second) = if raw_first < raw_second {
            (raw_first, raw_second)
        } else {
            (raw_second, raw_first)
        };
        if first >= n_rows || second >= n_rows {
            return Err(format!(
                "four-cell residual rerank candidate out of range: ({first}, {second}) (n_rows={n_rows})"
            ));
        }
        if !seen.insert((first, second)) {
            continue;
        }
        let first_compact = *compact_rows.get(&first).ok_or_else(|| {
            format!("four-cell residual rerank candidate first marker {first} was not loaded")
        })?;
        let second_compact = *compact_rows.get(&second).ok_or_else(|| {
            format!("four-cell residual rerank candidate second marker {second} was not loaded")
        })?;
        let first_start = first_compact * row_words;
        let second_start = second_compact * row_words;
        let first_row = &bits_flat[first_start..first_start + needed_words];
        let second_row = &bits_flat[second_start..second_start + needed_words];
        let stats = if valid_flat.is_none() {
            four_cell_sufficient_stats_packed_no_valid(
                first_row,
                second_row,
                needed_words,
                sample_tail,
                &lookup,
            )
        } else {
            let first_valid =
                valid_flat.map(|valid| &valid[first_start..first_start + needed_words]);
            let second_valid =
                valid_flat.map(|valid| &valid[second_start..second_start + needed_words]);
            four_cell_sufficient_stats_packed_unchecked(
                first_row,
                second_row,
                first_valid,
                second_valid,
                n_samples,
                &lookup,
            )
        };
        let derived = derive_gate5_gate6d_scores(stats);
        let Some(best_gate) = best_gate6_score(
            &derived.logic5,
            derived.dosage_interaction_standardized_score,
            derived.dosage_interaction_contrast,
            include_xor,
        ) else {
            continue;
        };
        pairs_scored = pairs_scored.saturating_add(1);
        candidates.push(ResidualScreenCandidate {
            first,
            second,
            best_gate,
            proposal_score: best_gate.score,
            proposal_source: ResidualProposalSource::Max6,
            stats,
            derived,
        });
    }

    candidates.sort_unstable_by(|lhs, rhs| candidate_cmp(rhs, lhs));
    candidates.truncate(top_k);
    Ok(ResidualScreenResult {
        candidates,
        pairs_evaluated: seen.len(),
        pairs_scored,
        n_rows,
        n_samples,
    })
}

fn u64_array2_to_vec(array: &PyReadonlyArray2<'_, u64>) -> Vec<u64> {
    array.as_array().iter().copied().collect()
}

fn set_screen_columns<'py>(
    out: &Bound<'py, PyDict>,
    candidates: &[ResidualScreenCandidate],
) -> PyResult<()> {
    let cell_names = ["00", "01", "10", "11"];
    for (cell, name) in cell_names.iter().enumerate() {
        out.set_item(
            format!("n{name}"),
            candidates
                .iter()
                .map(|candidate| candidate.stats.counts[cell])
                .collect::<Vec<_>>(),
        )?;
        out.set_item(
            format!("sum{name}"),
            candidates
                .iter()
                .map(|candidate| candidate.stats.sums[cell])
                .collect::<Vec<_>>(),
        )?;
        out.set_item(
            format!("residual_mean{name}"),
            candidates
                .iter()
                .map(|candidate| {
                    let count = candidate.stats.counts[cell];
                    if count == 0 {
                        f64::NAN
                    } else {
                        candidate.stats.sums[cell] / count as f64
                    }
                })
                .collect::<Vec<_>>(),
        )?;
    }
    out.set_item(
        "n_valid",
        candidates
            .iter()
            .map(|candidate| candidate.stats.n_valid)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "best_gate",
        candidates
            .iter()
            .map(|candidate| candidate.best_gate.gate.as_str())
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "screen_score",
        candidates
            .iter()
            .map(|candidate| candidate.proposal_score)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "proposal_score",
        candidates
            .iter()
            .map(|candidate| candidate.proposal_score)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "proposal_source",
        candidates
            .iter()
            .map(|candidate| candidate.proposal_source.as_str())
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "signed_score",
        candidates
            .iter()
            .map(|candidate| candidate.best_gate.signed_score)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "n_hit",
        candidates
            .iter()
            .map(|candidate| candidate.best_gate.n_hit)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "dosage_interaction_contrast",
        candidates
            .iter()
            .map(|candidate| {
                candidate
                    .derived
                    .dosage_interaction_contrast
                    .unwrap_or(f64::NAN)
            })
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "dosage_interaction_standardized_score",
        candidates
            .iter()
            .map(|candidate| {
                candidate
                    .derived
                    .dosage_interaction_standardized_score
                    .unwrap_or(f64::NAN)
            })
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "dosage_product_score",
        candidates
            .iter()
            .map(|candidate| candidate.derived.dosage_product_score.unwrap_or(f64::NAN))
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "dosage_product_signed_score",
        candidates
            .iter()
            .map(|candidate| {
                candidate
                    .derived
                    .dosage_product_signed_score
                    .unwrap_or(f64::NAN)
            })
            .collect::<Vec<_>>(),
    )?;
    let gate_names = ["and00", "and01", "and10", "and11", "xor"];
    let all_scores = candidates
        .iter()
        .map(|candidate| candidate.derived.logic5)
        .collect::<Vec<_>>();
    for (gate_idx, name) in gate_names.iter().enumerate() {
        out.set_item(
            format!("{name}_score"),
            all_scores
                .iter()
                .map(|scores| scores[gate_idx].score)
                .collect::<Vec<_>>(),
        )?;
        out.set_item(
            format!("{name}_signed_score"),
            all_scores
                .iter()
                .map(|scores| scores[gate_idx].signed_score)
                .collect::<Vec<_>>(),
        )?;
        out.set_item(
            format!("{name}_n_hit"),
            all_scores
                .iter()
                .map(|scores| scores[gate_idx].n_hit)
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}

/// Scan every packed marker pair with a residual-only Max5/Max6 primitive.
///
/// `proposal_mode="nmax6"` is an EXPERIMENTAL proposal variant only. The
/// production/default benchmark path remains `proposal_mode="max6"`; nMax6
/// results must be kept separate from Max6 results even when the same
/// candidate reranker is used.
///
/// `bin_path` stores marker-major 0/1 bits.  `valid_bits`, when provided, is
/// a marker-major `(n_rows, row_words)` uint64 matrix; pair validity is the
/// intersection of the two marker rows. The default missing-free path is the
/// exact one-cell/margin kernel. If `valid_bits` is supplied, a one-cell
/// request safely falls back to the exact four-cell reference kernel because
/// reusable global margins no longer describe each pair's valid sample set.
/// The returned screen scores are for ranking only; exact GRM-aware inference
/// must use the existing exact backend on retained candidates.
#[pyfunction(name = "garfield_logic_residual_screen_bin")]
#[pyo3(signature = (bin_path, residual, top_k=100, valid_bits=None, xor_search=true, proposal_mode="max5", screen_kernel="one_cell"))]
pub fn garfield_logic_residual_screen_bin_py<'py>(
    py: Python<'py>,
    bin_path: String,
    residual: PyReadonlyArray1<'py, f64>,
    top_k: usize,
    valid_bits: Option<PyReadonlyArray2<'py, u64>>,
    xor_search: bool,
    proposal_mode: &str,
    screen_kernel: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (bits, row_words, n_rows, n_samples) =
        load_bin01_as_u64_words(&bin_path, "garfield_logic_residual_screen_bin")
            .map_err(PyRuntimeError::new_err)?;
    let residual_slice = residual
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("garfield_logic_residual_screen_bin: {e}")))?;
    let valid_owned = if let Some(valid) = valid_bits.as_ref() {
        let shape = valid.shape();
        if shape != [n_rows, row_words] {
            return Err(PyValueError::new_err(format!(
                "valid_bits shape=({},{}) expected ({n_rows},{row_words})",
                shape[0], shape[1]
            )));
        }
        Some(u64_array2_to_vec(valid))
    } else {
        None
    };
    let proposal_mode =
        ResidualProposalMode::parse(proposal_mode).map_err(PyValueError::new_err)?;
    let requested_screen_kernel =
        ResidualScreenKernel::parse(screen_kernel).map_err(PyValueError::new_err)?;
    let screen_kernel = requested_screen_kernel.effective_for_valid_mask(valid_owned.is_some());
    let result = scan_residual_pairs_packed_with_mode_and_kernel(
        &bits,
        valid_owned.as_deref(),
        row_words,
        n_rows,
        residual_slice,
        n_samples,
        top_k,
        xor_search,
        proposal_mode,
        screen_kernel,
        true,
    )
    .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item(
        "first",
        result
            .candidates
            .iter()
            .map(|candidate| candidate.first)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "second",
        result
            .candidates
            .iter()
            .map(|candidate| candidate.second)
            .collect::<Vec<_>>(),
    )?;
    set_screen_columns(&out, result.candidates.as_slice())?;
    out.set_item("pairs_evaluated", result.pairs_evaluated)?;
    out.set_item("pairs_scored", result.pairs_scored)?;
    out.set_item("n_rows", result.n_rows)?;
    out.set_item("n_samples", result.n_samples)?;
    out.set_item("valid_mask_supplied", valid_bits.is_some())?;
    out.set_item("xor_search", xor_search)?;
    out.set_item("proposal_mode", proposal_mode.as_str())?;
    out.set_item("screen_kernel", screen_kernel.as_str())?;
    out.set_item("requested_screen_kernel", requested_screen_kernel.as_str())?;
    Ok(out)
}

const GARFIELD_MAX6_GPU_AUTO_MIN_ROWS: usize = 128;
const GARFIELD_MAX6_GPU_AUTO_MIN_SAMPLES: usize = 256;
const GARFIELD_MAX6_GPU_AUTO_MIN_PAIRS: usize = 250_000;
const GARFIELD_MAX6_GPU_MAX_SAMPLES: usize = 1 << 24;
const GARFIELD_MAX6_GPU_MIN_FINALIST_BUDGET: usize = 65_536;

fn garfield_max6_gpu_override() -> Option<bool> {
    let raw = std::env::var("JX_GARFIELD_GPU").ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "force" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn garfield_max6_gpu_force_sparse() -> bool {
    std::env::var("JX_GARFIELD_GPU")
        .map(|raw| raw.trim().eq_ignore_ascii_case("force"))
        .unwrap_or(false)
}

fn resolve_garfield_max6_gpu_context(
    m_rows: usize,
    n_samples: usize,
    pairs_hint: usize,
) -> Result<Option<Arc<Bed2BitGpuContext>>, String> {
    if m_rows < 2 || n_samples == 0 || n_samples > GARFIELD_MAX6_GPU_MAX_SAMPLES {
        return Ok(None);
    }
    let explicit = garfield_max6_gpu_override();
    if explicit == Some(false) {
        return Ok(None);
    }
    match Bed2BitGpuMode::from_env() {
        Bed2BitGpuMode::Off => Ok(None),
        Bed2BitGpuMode::Force => Bed2BitGpuContext::maybe_for_opt_in_workload(),
        Bed2BitGpuMode::Auto => {
            if n_samples < GARFIELD_MAX6_GPU_AUTO_MIN_SAMPLES {
                return Ok(None);
            }
            if explicit == Some(true) {
                if m_rows < GARFIELD_MAX6_GPU_AUTO_MIN_ROWS {
                    return Ok(None);
                }
                return Ok(Bed2BitGpuContext::global().ok());
            }
            // Auto-trigger accelerator on block-sparse backends (Metal/CUDA/Ascend)
            // when workload size justifies dispatch.
            if pairs_hint < GARFIELD_MAX6_GPU_AUTO_MIN_PAIRS {
                return Ok(None);
            }
            let Ok(ctx) = Bed2BitGpuContext::global() else {
                return Ok(None);
            };
            if ctx.max6_supports_block_sparse() {
                Ok(Some(ctx))
            } else {
                Ok(None)
            }
        }
    }
}

fn choose_garfield_max6_tile_m(
    m_rows: usize,
    n_samples: usize,
    gpu_budget_bytes: u64,
    fixed_point_lut: bool,
) -> usize {
    let max_cap = if fixed_point_lut { 2048 } else { 1024 };
    let max_tile = m_rows.min(max_cap).max(1);
    let cap_bytes = if gpu_budget_bytes > 0 {
        (gpu_budget_bytes / 2).min(192 * 1024 * 1024)
    } else {
        64 * 1024 * 1024
    };
    let n_u64 = n_samples as u64;
    let needed_words = words_for_samples(n_samples) as u64;
    let mut tile = max_tile;
    while tile > 32 {
        let t = tile as u64;
        let est = if fixed_point_lut {
            // bits_a + bits_b + out_scores_f32 + lut4_i32
            t.saturating_mul(needed_words)
                .saturating_mul(16)
                .saturating_add(t.saturating_mul(t).saturating_mul(4))
                .saturating_add(needed_words.saturating_mul(1024))
        } else {
            t.saturating_mul(n_u64.saturating_add(t)).saturating_mul(12)
        };
        if est <= cap_bytes {
            break;
        }
        tile /= 2;
    }
    if tile >= 32 {
        (tile & !31).max(32).min(max_tile)
    } else {
        tile.max(1)
    }
}

fn garfield_max6_residual_scale(residual: &[f64], n_samples: usize) -> Result<f64, String> {
    let mut y_scale = 0.0_f64;
    for &v in &residual[..n_samples] {
        let a = v.abs();
        if !a.is_finite() {
            return Err("non-finite residual in Garfield max6 GPU screen".to_string());
        }
        if a > y_scale {
            y_scale = a;
        }
    }
    if !y_scale.is_finite() || y_scale <= 0.0 || y_scale.is_subnormal() {
        return Err("degenerate residual scale in Garfield max6 GPU screen".to_string());
    }
    Ok(y_scale)
}

fn remap_groups_to_u32(groups: &[usize]) -> Result<Vec<u32>, String> {
    let mut map = HashMap::<usize, u32>::new();
    let mut out = Vec::with_capacity(groups.len());
    for &g in groups {
        let next_id = u32::try_from(map.len())
            .map_err(|_| "pair_groups distinct count exceeds u32::MAX".to_string())?;
        let id = *map.entry(g).or_insert(next_id);
        out.push(id);
    }
    Ok(out)
}

fn count_tile_evaluated_pairs(
    m_a: usize,
    m_b: usize,
    same_ab: bool,
    groups_a: Option<&[u32]>,
    groups_b: Option<&[u32]>,
) -> usize {
    let total = if same_ab {
        m_a.saturating_mul(m_a.saturating_sub(1)) / 2
    } else {
        m_a.saturating_mul(m_b)
    };
    let (Some(ga), Some(gb)) = (groups_a, groups_b) else {
        return total;
    };
    let mut counts_a = HashMap::<u32, usize>::new();
    for &g in ga {
        *counts_a.entry(g).or_insert(0) += 1;
    }
    let within = if same_ab {
        counts_a
            .values()
            .map(|&c| c.saturating_mul(c.saturating_sub(1)) / 2)
            .sum::<usize>()
    } else {
        let mut w = 0usize;
        for &g in gb {
            if let Some(&ca) = counts_a.get(&g) {
                w = w.saturating_add(ca);
            }
        }
        w
    };
    total.saturating_sub(within)
}

#[derive(Clone, Copy, Debug)]
struct Max6GpuZErrorBound {
    delta_z_abs: f64,
    delta_z_rel: f64,
}

impl Max6GpuZErrorBound {
    /// Conservative upper bound on `|sqrt(score_f64) - sqrt(score_f32)|` in
    /// `y_scale`-normalized units for all valid pairs with `n_samples <= 2^24`
    /// and cell counts `>= min_cell`.
    fn compute(
        residual: &[f64],
        n_samples: usize,
        min_cell: usize,
        y_scale: f64,
        fixed_point_lut: bool,
    ) -> Option<Self> {
        if n_samples < 2
            || n_samples > GARFIELD_MAX6_GPU_MAX_SAMPLES
            || !y_scale.is_finite()
            || y_scale <= 0.0
        {
            return None;
        }
        let m_eff = min_cell.max(1);
        if m_eff >= n_samples {
            return None;
        }
        let l1_y_scaled: f64 = residual[..n_samples]
            .iter()
            .map(|&v| (v / y_scale).abs())
            .sum();
        if !l1_y_scaled.is_finite() {
            return None;
        }
        let n_f = n_samples as f64;
        let m_f = m_eff as f64;
        let eps = f32::EPSILON as f64;
        let delta_s = if fixed_point_lut {
            // Exact i64 accumulation of Q=2^28 quantized samples (<= n * 2^-29)
            // plus margin FP32 rounding and 3 cell additions (<= 6 * eps * ||y_s||_1).
            n_f * 2.0_f64.powi(-29) + 6.0 * eps * l1_y_scaled
        } else {
            // Blocked 16-wide FP32 Cube MMA accumulation (cube_math_type=0):
            // inner 16-term block + ceil(n/16) outer steps with safety margin.
            ((n_f / 16.0).ceil() + 32.0) * eps * l1_y_scaled
        };
        let amp_logic5 = 2.0 * (n_f / (m_f * (n_f - m_f))).sqrt();
        let amp_gate6 = 2.0 / m_f.sqrt();
        let floor_abs = if fixed_point_lut { 1.0e-6 } else { 1.0e-5 };
        let delta_z_abs = 2.0 * delta_s * amp_logic5.max(amp_gate6) + floor_abs;
        let delta_z_rel = if fixed_point_lut {
            16.0 * eps
        } else {
            64.0 * eps
        };
        if !delta_z_abs.is_finite() || !delta_z_rel.is_finite() || delta_z_rel >= 0.5 {
            return None;
        }
        Some(Self {
            delta_z_abs,
            delta_z_rel,
        })
    }

    /// Lower-bound GPU score below which no pair can exceed `thr` in exact FP64.
    fn gpu_threshold_f32(&self, thr: f64) -> f32 {
        if thr <= 0.0 {
            return 0.0;
        }
        let z_min = (thr.sqrt() - self.delta_z_abs) / (1.0 + self.delta_z_rel);
        if z_min <= 0.0 || !z_min.is_finite() {
            0.0
        } else {
            let s = z_min * z_min * (1.0 - 1.0e-6);
            (s as f32).min(thr as f32)
        }
    }

    /// Lower-bound GPU score below which no pair can beat or tie a pair whose
    /// GPU score is `kth_gpu_score` in exact FP64.
    fn gpu_topk_admit_f32(&self, kth_gpu_score: f32) -> f32 {
        if kth_gpu_score <= 0.0 || !kth_gpu_score.is_finite() {
            return 0.0;
        }
        let z_k = (kth_gpu_score as f64).sqrt();
        let z_low = ((1.0 - self.delta_z_rel) * z_k - self.delta_z_abs).max(0.0);
        let z_admit = (z_low - self.delta_z_abs) / (1.0 + self.delta_z_rel);
        if z_admit <= 0.0 || !z_admit.is_finite() {
            0.0
        } else {
            let s = z_admit * z_admit * (1.0 - 1.0e-6);
            (s as f32).min(kth_gpu_score)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct OrderedF32(f32);

impl PartialEq for OrderedF32 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for OrderedF32 {}

impl Ord for OrderedF32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for OrderedF32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct GpuTopKAdmitter {
    top_k: usize,
    bound: Max6GpuZErrorBound,
    topk_scores: BinaryHeap<Reverse<OrderedF32>>,
    s_admit: f32,
    admitted: Vec<(f32, usize, usize)>,
    max_finalists: usize,
    prune_trigger: usize,
}

impl GpuTopKAdmitter {
    fn new(top_k: usize, bound: Max6GpuZErrorBound) -> Self {
        let max_finalists = top_k
            .saturating_mul(64)
            .max(GARFIELD_MAX6_GPU_MIN_FINALIST_BUDGET);
        let prune_trigger = max_finalists.saturating_mul(2);
        Self {
            top_k,
            bound,
            topk_scores: BinaryHeap::with_capacity(top_k.min(1024)),
            s_admit: 0.0,
            admitted: Vec::with_capacity(top_k.saturating_mul(4).min(1024)),
            max_finalists,
            prune_trigger,
        }
    }

    #[inline]
    fn offer(&mut self, score: f32, first: usize, second: usize) -> Result<(), String> {
        if self.top_k == 0 {
            return Ok(());
        }
        if self.topk_scores.len() < self.top_k {
            self.topk_scores.push(Reverse(OrderedF32(score)));
            if self.topk_scores.len() == self.top_k {
                let kth = self.topk_scores.peek().unwrap().0 .0;
                self.s_admit = self.bound.gpu_topk_admit_f32(kth);
            }
        } else if score > self.topk_scores.peek().unwrap().0 .0 {
            *self.topk_scores.peek_mut().unwrap() = Reverse(OrderedF32(score));
            let kth = self.topk_scores.peek().unwrap().0 .0;
            self.s_admit = self.bound.gpu_topk_admit_f32(kth);
        }
        if score >= self.s_admit {
            self.admitted.push((score, first, second));
            if self.admitted.len() >= self.prune_trigger {
                let cut = self.s_admit;
                self.admitted.retain(|&(s, _, _)| s >= cut);
                if self.admitted.len() > self.max_finalists {
                    return Err(
                        "Garfield max6 GPU coarse screen exceeded finalist budget".to_string()
                    );
                }
            }
        }
        Ok(())
    }

    fn into_pairs(mut self) -> Result<Vec<(usize, usize)>, String> {
        let cut = self.s_admit;
        self.admitted.retain(|&(s, _, _)| s >= cut);
        if self.admitted.len() > self.max_finalists {
            return Err("Garfield max6 GPU coarse screen exceeded finalist budget".to_string());
        }
        Ok(self.admitted.into_iter().map(|(_, a, b)| (a, b)).collect())
    }
}

#[derive(Debug)]
enum GarfieldGpuScanError {
    #[cfg_attr(not(test), allow(dead_code))]
    Fallback(String),
    Progress(String),
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn try_scan_residual_pairs_max6_gpu(
    ctx: &Bed2BitGpuContext,
    bits_flat: &[u64],
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    lookup: &PackedYSumLookup,
    margins: &OneCellMargins,
    pair_groups: Option<&[usize]>,
    min_cell: usize,
    score_threshold: Option<f64>,
    pairs_evaluated: usize,
    tile_m_override: Option<usize>,
) -> Result<ResidualScreenResult, String> {
    try_scan_residual_pairs_max6_gpu_with_progress(
        ctx,
        bits_flat,
        row_words,
        n_rows,
        residual,
        n_samples,
        top_k,
        include_xor,
        lookup,
        margins,
        pair_groups,
        min_cell,
        score_threshold,
        pairs_evaluated,
        tile_m_override,
        &mut None,
    )
    .map_err(|err| match err {
        GarfieldGpuScanError::Fallback(msg) | GarfieldGpuScanError::Progress(msg) => msg,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_scan_residual_pairs_max6_gpu_with_progress(
    ctx: &Bed2BitGpuContext,
    bits_flat: &[u64],
    row_words: usize,
    n_rows: usize,
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    include_xor: bool,
    lookup: &PackedYSumLookup,
    margins: &OneCellMargins,
    pair_groups: Option<&[usize]>,
    min_cell: usize,
    score_threshold: Option<f64>,
    pairs_evaluated: usize,
    tile_m_override: Option<usize>,
    progress: &mut Option<&mut dyn FnMut(usize, usize) -> Result<(), String>>,
) -> Result<ResidualScreenResult, GarfieldGpuScanError> {
    let progress_total = pairs_evaluated.max(1);
    if min_cell > n_samples / 4 {
        if let Some(cb) = progress.as_deref_mut() {
            cb(0, progress_total).map_err(GarfieldGpuScanError::Progress)?;
            cb(progress_total, progress_total).map_err(GarfieldGpuScanError::Progress)?;
        }
        return Ok(ResidualScreenResult {
            candidates: Vec::new(),
            pairs_evaluated,
            pairs_scored: 0,
            n_rows,
            n_samples,
        });
    }
    let y_scale = garfield_max6_residual_scale(residual, n_samples)
        .map_err(GarfieldGpuScanError::Fallback)?;
    let fixed_point_lut = ctx.max6_uses_fixed_point_lut();
    let error_bound =
        Max6GpuZErrorBound::compute(residual, n_samples, min_cell, y_scale, fixed_point_lut)
            .ok_or_else(|| {
                GarfieldGpuScanError::Fallback(
                    "cannot establish conservative FP32 error bound for GPU screen".to_string(),
                )
            })?;
    let needed_words = words_for_samples(n_samples);
    let sample_tail = tail_mask(n_samples);
    let y_f32: Vec<f32> = residual[..n_samples]
        .iter()
        .map(|&v| (v / y_scale) as f32)
        .collect();
    let n1_u32: Vec<u32> = margins
        .counts
        .iter()
        .map(|&c| {
            u32::try_from(c)
                .map_err(|_| GarfieldGpuScanError::Fallback("margin count exceeds u32::MAX".into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let y1_f32: Vec<f32> = margins.sums.iter().map(|&s| (s / y_scale) as f32).collect();
    let total_y_f32 = (margins.total_y / y_scale) as f32;
    let groups_u32 = pair_groups
        .map(remap_groups_to_u32)
        .transpose()
        .map_err(GarfieldGpuScanError::Fallback)?;

    let tile_m = tile_m_override
        .unwrap_or_else(|| {
            choose_garfield_max6_tile_m(n_rows, n_samples, ctx.gpu_budget_bytes(), fixed_point_lut)
        })
        .max(1)
        .min(n_rows);
    let n_tiles = n_rows.div_ceil(tile_m);
    let mut scores_buf = Vec::<f32>::new();
    let filter_cap = GARFIELD_MAX6_GPU_MIN_FINALIST_BUDGET
        .max(top_k.saturating_mul(64))
        .min(262_144);
    let mut filter_pairs = if fixed_point_lut {
        vec![0u32; filter_cap.saturating_mul(2)]
    } else {
        Vec::new()
    };
    let mut filter_scores = if fixed_point_lut {
        vec![0.0_f32; filter_cap]
    } else {
        Vec::new()
    };

    let use_flat = score_threshold.is_some() || (top_k > 0 && top_k >= pairs_evaluated);
    let scaled_threshold = match score_threshold {
        Some(thr) if thr > 0.0 => {
            let z_scaled = thr.sqrt() / y_scale;
            let s_scaled = z_scaled * z_scaled;
            if !z_scaled.is_finite() || !s_scaled.is_finite() {
                return Err(GarfieldGpuScanError::Fallback(
                    "scaled GPU threshold is not finite".to_string(),
                ));
            }
            Some(s_scaled)
        }
        Some(thr) => Some(thr),
        None => None,
    };
    let gpu_thr = scaled_threshold.map(|thr| error_bound.gpu_threshold_f32(thr));
    if let (Some(thr), Some(g_thr)) = (scaled_threshold, gpu_thr) {
        if thr > 0.0 && g_thr <= 0.0 && pairs_evaluated > GARFIELD_MAX6_GPU_MIN_FINALIST_BUDGET {
            return Err(GarfieldGpuScanError::Fallback(
                "GPU threshold error bound too wide to prune safely".to_string(),
            ));
        }
    }
    let mut flat_pairs = Vec::<(usize, usize)>::new();
    let mut admitter = GpuTopKAdmitter::new(if use_flat { 0 } else { top_k }, error_bound);
    let mut pairs_scored = 0usize;
    let mut progress_pairs = 0usize;
    if let Some(cb) = progress.as_deref_mut() {
        cb(0, progress_total).map_err(GarfieldGpuScanError::Progress)?;
    }

    for ti in 0..n_tiles {
        let a0 = ti * tile_m;
        let a1 = (a0 + tile_m).min(n_rows);
        let m_a = a1 - a0;
        let bits_a = &bits_flat[a0 * row_words..a1 * row_words];
        let n1_a = &n1_u32[a0..a1];
        let y1_a = &y1_f32[a0..a1];
        let groups_a = groups_u32.as_deref().map(|g| &g[a0..a1]);
        for tj in ti..n_tiles {
            let b0 = tj * tile_m;
            let b1 = (b0 + tile_m).min(n_rows);
            let m_b = b1 - b0;
            let same_ab = ti == tj;
            let bits_b = &bits_flat[b0 * row_words..b1 * row_words];
            let n1_b = &n1_u32[b0..b1];
            let y1_b = &y1_f32[b0..b1];
            let groups_b = groups_u32.as_deref().map(|g| &g[b0..b1]);

            let cur_min_score = if use_flat {
                gpu_thr.unwrap_or(0.0)
            } else {
                admitter.s_admit
            };
            let mut tile_done = false;
            if fixed_point_lut && cur_min_score > 0.0 {
                let (tile_scored, emitted, anomalies) = ctx
                    .max6_pair_tile_filter_f32(
                        bits_a,
                        n1_a,
                        y1_a,
                        groups_a,
                        m_a,
                        bits_b,
                        n1_b,
                        y1_b,
                        groups_b,
                        m_b,
                        row_words,
                        &y_f32,
                        n_samples,
                        total_y_f32,
                        min_cell,
                        include_xor,
                        same_ab,
                        cur_min_score,
                        &mut filter_pairs,
                        &mut filter_scores,
                    )
                    .map_err(GarfieldGpuScanError::Fallback)?;
                if anomalies > 0 {
                    return Err(GarfieldGpuScanError::Fallback(
                        "Garfield max6 GPU arithmetic anomaly; falling back to CPU".to_string(),
                    ));
                }
                if emitted <= filter_cap {
                    pairs_scored = pairs_scored.saturating_add(tile_scored);
                    for idx in 0..emitted {
                        let gi = a0 + filter_pairs[idx * 2] as usize;
                        let gj = b0 + filter_pairs[idx * 2 + 1] as usize;
                        let s = filter_scores[idx];
                        if use_flat {
                            flat_pairs.push((gi, gj));
                        } else {
                            admitter
                                .offer(s, gi, gj)
                                .map_err(GarfieldGpuScanError::Fallback)?;
                        }
                    }
                    tile_done = true;
                }
            }

            if !tile_done {
                let need = m_a.saturating_mul(m_b);
                if scores_buf.len() < need {
                    scores_buf.resize(need, 0.0_f32);
                }
                ctx.max6_pair_tile_f32(
                    bits_a,
                    n1_a,
                    y1_a,
                    groups_a,
                    m_a,
                    bits_b,
                    n1_b,
                    y1_b,
                    groups_b,
                    m_b,
                    row_words,
                    &y_f32,
                    n_samples,
                    total_y_f32,
                    min_cell,
                    include_xor,
                    same_ab,
                    &mut scores_buf[..need],
                )
                .map_err(GarfieldGpuScanError::Fallback)?;
                for li in 0..m_a {
                    let j_start = if same_ab { li + 1 } else { 0 };
                    let row_off = li * m_b;
                    let gi = a0 + li;
                    for lj in j_start..m_b {
                        let s = scores_buf[row_off + lj];
                        if !s.is_finite() || s < -1.5 {
                            return Err(GarfieldGpuScanError::Fallback(
                                "Garfield max6 GPU arithmetic anomaly; falling back to CPU"
                                    .to_string(),
                            ));
                        }
                        if s < 0.0 {
                            continue;
                        }
                        pairs_scored = pairs_scored.saturating_add(1);
                        let gj = b0 + lj;
                        if use_flat {
                            if gpu_thr.map_or(true, |thr| s >= thr) {
                                flat_pairs.push((gi, gj));
                            }
                        } else {
                            admitter
                                .offer(s, gi, gj)
                                .map_err(GarfieldGpuScanError::Fallback)?;
                        }
                    }
                }
            }

            if let Some(cb) = progress.as_deref_mut() {
                let tile_pairs = count_tile_evaluated_pairs(m_a, m_b, same_ab, groups_a, groups_b);
                progress_pairs = progress_pairs
                    .saturating_add(tile_pairs)
                    .min(progress_total);
                cb(progress_pairs, progress_total).map_err(GarfieldGpuScanError::Progress)?;
            }
        }
    }
    if let Some(cb) = progress.as_deref_mut() {
        if progress_pairs < progress_total {
            cb(progress_total, progress_total).map_err(GarfieldGpuScanError::Progress)?;
        }
    }

    let finalist_pairs: Vec<(usize, usize)> = if use_flat {
        flat_pairs
    } else {
        admitter
            .into_pairs()
            .map_err(GarfieldGpuScanError::Fallback)?
    };

    let mut candidates = Vec::with_capacity(finalist_pairs.len());
    for (first, second) in finalist_pairs {
        let first_start = first * row_words;
        let second_start = second * row_words;
        let first_row = &bits_flat[first_start..first_start + needed_words];
        let second_row = &bits_flat[second_start..second_start + needed_words];
        let stats = one_cell_sufficient_stats_packed_no_valid(
            first_row,
            second_row,
            needed_words,
            sample_tail,
            residual,
            first,
            second,
            margins,
            lookup,
        );
        let derived = derive_proposal_scores(stats, ResidualProposalMode::Max6);
        let Some(best_gate) =
            best_gate_for_proposal(&derived, ResidualProposalMode::Max6, include_xor)
        else {
            continue;
        };
        if let Some(thr) = score_threshold {
            if !(best_gate.score > thr) {
                continue;
            }
        }
        candidates.push(ResidualScreenCandidate {
            first,
            second,
            best_gate,
            proposal_score: best_gate.score,
            proposal_source: ResidualProposalSource::Max6,
            stats,
            derived,
        });
    }
    candidates.sort_unstable_by(|lhs, rhs| candidate_cmp(rhs, lhs));
    if score_threshold.is_none() {
        candidates.truncate(top_k);
    }
    Ok(ResidualScreenResult {
        candidates,
        pairs_evaluated,
        pairs_scored,
        n_rows,
        n_samples,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_scan_residual_pairs_max6_batch_gpu(
    ctx: &Bed2BitGpuContext,
    bits_flat: &[u64],
    row_words: usize,
    units: &[ResidualScreenBatchUnit<'_>],
    all_rows: &[usize],
    margins: &OneCellMargins,
    margin_slots_by_unit: &[Vec<usize>],
    pairs_evaluated_by_unit: &[usize],
    residual: &[f64],
    n_samples: usize,
    top_k: usize,
    min_cell: usize,
    lookup: &PackedYSumLookup,
    prepare_wall_seconds: f64,
    source_rows_len: usize,
    membership_count: usize,
    tile_m_override: Option<usize>,
) -> Result<ResidualScreenBatchResult, String> {
    if min_cell > n_samples / 4 {
        let results = units
            .iter()
            .enumerate()
            .map(|(u, unit)| ResidualScreenResult {
                candidates: Vec::new(),
                pairs_evaluated: pairs_evaluated_by_unit[u],
                pairs_scored: 0,
                n_rows: unit.selected_global_rows.len(),
                n_samples,
            })
            .collect();
        return Ok(ResidualScreenBatchResult {
            units: results,
            pairs_scored_unique: 0,
            score_offers: 0,
            used_direct_fallback: false,
            timing: ResidualScreenBatchTiming {
                prepare_wall_seconds,
                source_rows: source_rows_len,
                memberships: membership_count,
                parallel: false,
                ..Default::default()
            },
        });
    }
    let y_scale = garfield_max6_residual_scale(residual, n_samples)?;
    let fixed_point_lut = ctx.max6_uses_fixed_point_lut();
    let error_bound =
        Max6GpuZErrorBound::compute(residual, n_samples, min_cell, y_scale, fixed_point_lut)
            .ok_or_else(|| {
                "cannot establish conservative FP32 error bound for GPU screen".to_string()
            })?;
    let profile = super::garfield_stage_profile_enabled();
    let mut gpu_timing = ResidualScreenGpuBatchTiming {
        gpu_batches: 1,
        ..Default::default()
    };
    let scan_started = Instant::now();
    let gather_started = profile.then(Instant::now);
    let needed_words = words_for_samples(n_samples);
    let sample_tail = tail_mask(n_samples);
    let n_unique = all_rows.len();
    let bits_unique =
        gather_rows_by_indices(bits_flat, row_words, all_rows, "Max6 batch GPU unique rows")?;
    let y_f32: Vec<f32> = residual[..n_samples]
        .iter()
        .map(|&v| (v / y_scale) as f32)
        .collect();
    let n1_u32: Vec<u32> = margins
        .counts
        .iter()
        .map(|&c| u32::try_from(c).map_err(|_| "margin count exceeds u32::MAX".to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let y1_f32: Vec<f32> = margins.sums.iter().map(|&s| (s / y_scale) as f32).collect();
    let total_y_f32 = (margins.total_y / y_scale) as f32;

    let mut admitters: Vec<GpuTopKAdmitter> = (0..units.len())
        .map(|_| GpuTopKAdmitter::new(top_k, error_bound))
        .collect();
    let mut pairs_scored_by_unit = vec![0usize; units.len()];
    let mut pairs_scored_unique = 0usize;
    let mut score_offers = 0usize;
    if let Some(t0) = gather_started {
        gpu_timing.gather_pack_seconds += t0.elapsed().as_secs_f64();
    }

    if ctx.max6_supports_block_sparse() && tile_m_override.is_none() {
        // 16x16 Block-Sparse device-reduced GPU path: each 16x16 block is reduced
        // on-device to a 48-byte Max6BlockSummary (21.3x less memory/D2H traffic),
        // followed by a sparse refinement pass only on blocks whose max2_score can
        // still enter a unit's conservative Top-K admission window.
        use std::sync::atomic::{AtomicU16, AtomicU8, Ordering as AtomicOrdering};

        struct UnitBlockSpan {
            blk: u32,
            start: usize,
            end: usize,
            mask: u16,
            diag_has_cross: bool,
            local_by_bit: [u32; 16],
        }

        #[inline]
        fn csr_find_bj_in_chunk(row_bjs: &[u32], pos: &mut usize, bj: u32) -> Option<usize> {
            let mut p = *pos;
            if p >= row_bjs.len() {
                return None;
            }
            if row_bjs[p] < bj {
                p += 1;
                if p < row_bjs.len() && row_bjs[p] < bj {
                    p += row_bjs[p..].partition_point(|&x| x < bj);
                }
            }
            *pos = p;
            if p < row_bjs.len() && row_bjs[p] == bj {
                *pos = p + 1;
                Some(p)
            } else {
                None
            }
        }

        let plan_started = profile.then(Instant::now);
        let n_blk = n_unique.div_ceil(16);
        let use_par = units.len() >= 2 && rayon::current_num_threads() > 1;
        let mut unit_blk_spans = Vec::<Vec<UnitBlockSpan>>::with_capacity(units.len());
        let mut row_counts = vec![0usize; n_blk];
        let mut total_raw = 0usize;
        for (u, slots) in margin_slots_by_unit.iter().enumerate() {
            let groups = units[u].pair_groups;
            let mut spans = Vec::new();
            let mut idx = 0usize;
            while idx < slots.len() {
                let b = (slots[idx] / 16) as u32;
                let base = (b as usize) * 16;
                let start = idx;
                let mut mask = 0u16;
                let mut local_by_bit = [u32::MAX; 16];
                while idx < slots.len() && (slots[idx] / 16) as u32 == b {
                    let bit = slots[idx] - base;
                    mask |= 1u16 << bit;
                    local_by_bit[bit] = idx as u32;
                    idx += 1;
                }
                let diag_has_cross = (idx - start >= 2)
                    && groups.map_or(true, |g| {
                        let g0 = g[start];
                        g[start + 1..idx].iter().any(|&gx| gx != g0)
                    });
                spans.push(UnitBlockSpan {
                    blk: b,
                    start,
                    end: idx,
                    mask,
                    diag_has_cross,
                    local_by_bit,
                });
            }
            let n_sp = spans.len();
            for (p, span_a) in spans.iter().enumerate() {
                let cnt = usize::from(span_a.diag_has_cross) + (n_sp - 1 - p);
                if cnt > 0 {
                    row_counts[span_a.blk as usize] += cnt;
                    total_raw += cnt;
                }
            }
            unit_blk_spans.push(spans);
        }

        let mut csr_offsets = Vec::<usize>::new();
        let mut all_bi = Vec::<u32>::new();
        let mut csr_bj = Vec::<u32>::new();
        if total_raw > 0 {
            let mut raw_offsets = Vec::with_capacity(n_blk + 1);
            let mut acc = 0usize;
            for &c in &row_counts {
                raw_offsets.push(acc);
                acc += c;
            }
            raw_offsets.push(acc);
            let mut write_pos = raw_offsets[..n_blk].to_vec();
            let mut raw_bjs = vec![0u32; total_raw];
            for spans in &unit_blk_spans {
                for (p, span_a) in spans.iter().enumerate() {
                    let bi = span_a.blk as usize;
                    let mut pos = write_pos[bi];
                    if span_a.diag_has_cross {
                        raw_bjs[pos] = span_a.blk;
                        pos += 1;
                    }
                    for span_b in &spans[(p + 1)..] {
                        raw_bjs[pos] = span_b.blk;
                        pos += 1;
                    }
                    write_pos[bi] = pos;
                }
            }

            let dedup_row = |row: &mut [u32]| -> usize {
                if row.len() <= 1 {
                    return row.len();
                }
                row.sort_unstable();
                let mut w = 1usize;
                for r in 1..row.len() {
                    if row[r] != row[w - 1] {
                        row[w] = row[r];
                        w += 1;
                    }
                }
                w
            };

            let row_dedup_lens: Vec<usize> = if use_par && total_raw >= 16_384 {
                let mut slices = Vec::with_capacity(n_blk);
                let mut rest = raw_bjs.as_mut_slice();
                for bi in 0..n_blk {
                    let len = raw_offsets[bi + 1] - raw_offsets[bi];
                    let (head, tail) = rest.split_at_mut(len);
                    slices.push(head);
                    rest = tail;
                }
                slices.into_par_iter().map(dedup_row).collect()
            } else {
                let mut lens = Vec::with_capacity(n_blk);
                for bi in 0..n_blk {
                    let s = raw_offsets[bi];
                    let e = raw_offsets[bi + 1];
                    lens.push(dedup_row(&mut raw_bjs[s..e]));
                }
                lens
            };

            csr_offsets.reserve(n_blk + 1);
            let mut total_blocks = 0usize;
            for &len in &row_dedup_lens {
                csr_offsets.push(total_blocks);
                total_blocks += len;
            }
            csr_offsets.push(total_blocks);

            all_bi.reserve(total_blocks);
            csr_bj.reserve(total_blocks);
            for bi in 0..n_blk {
                let len = row_dedup_lens[bi];
                if len == 0 {
                    continue;
                }
                let s = raw_offsets[bi];
                all_bi.resize(all_bi.len() + len, bi as u32);
                csr_bj.extend_from_slice(&raw_bjs[s..s + len]);
            }
        }
        if let Some(t0) = plan_started {
            gpu_timing.block_plan_seconds += t0.elapsed().as_secs_f64();
        }

        let total_unique_blocks = csr_bj.len();
        if total_unique_blocks > 0 {
            gpu_timing.total_blocks = gpu_timing.total_blocks.saturating_add(total_unique_blocks);
            let plan_sort_started = profile.then(Instant::now);
            let cap_bytes = if ctx.gpu_budget_bytes() > 0 {
                (ctx.gpu_budget_bytes() / 2).min(128 * 1024 * 1024)
            } else {
                64 * 1024 * 1024
            };
            let max_reduce_blocks = ((cap_bytes / 48) as usize).clamp(256, 524_288);
            let max_dense_blocks = ((cap_bytes / 1024) as usize).clamp(256, 131_072);
            let mut summaries_buf =
                vec![Max6BlockSummary::default(); total_unique_blocks.min(max_reduce_blocks)];
            let mut block_list =
                Vec::<u32>::with_capacity(total_unique_blocks.min(max_reduce_blocks) * 2);
            let mut refine_scores_buf = Vec::<f32>::new();
            let mut refine_blk_list = Vec::<u32>::new();
            if let Some(t0) = plan_sort_started {
                gpu_timing.block_plan_seconds += t0.elapsed().as_secs_f64();
            }

            for chunk_start in (0..total_unique_blocks).step_by(max_reduce_blocks) {
                let chunk_plan_started = profile.then(Instant::now);
                let chunk_end = (chunk_start + max_reduce_blocks).min(total_unique_blocks);
                let chunk_len = chunk_end - chunk_start;
                block_list.clear();
                for blk_id in chunk_start..chunk_end {
                    block_list.push(all_bi[blk_id]);
                    block_list.push(csr_bj[blk_id]);
                }
                if let Some(t0) = chunk_plan_started {
                    gpu_timing.block_plan_seconds += t0.elapsed().as_secs_f64();
                }
                let reduce_started = profile.then(Instant::now);
                ctx.max6_pair_blocks_reduce_f32(
                    &bits_unique,
                    &n1_u32,
                    &y1_f32,
                    n_unique,
                    row_words,
                    &y_f32,
                    n_samples,
                    total_y_f32,
                    min_cell,
                    true,
                    &block_list,
                    chunk_len,
                    &mut summaries_buf[..chunk_len],
                )?;
                if let Some(t0) = reduce_started {
                    gpu_timing.gpu_reduce_seconds += t0.elapsed().as_secs_f64();
                }
                let summaries = &summaries_buf[..chunk_len];
                if summaries.iter().any(|s| s.anomaly != 0) {
                    return Err("Garfield max6 GPU arithmetic anomaly".to_string());
                }

                // Exact pairs_scored_unique using CSR two-pointer lookups and
                // lock-free atomic flags/masks: full ungrouped blocks use O(1)
                // scored_count; boundary/grouped blocks OR their 16-bit row masks.
                let unique_started = profile.then(Instant::now);
                let block_full: Vec<AtomicU8> = (0..chunk_len).map(|_| AtomicU8::new(0)).collect();
                let block_union: Vec<[AtomicU16; 16]> = (0..chunk_len)
                    .map(|_| std::array::from_fn(|_| AtomicU16::new(0)))
                    .collect();
                let mark_unit_unique = |(u, spans): (usize, &Vec<UnitBlockSpan>)| {
                    let slots = margin_slots_by_unit[u].as_slice();
                    let groups = units[u].pair_groups;
                    for (p, span_a) in spans.iter().enumerate() {
                        let bi = span_a.blk;
                        let bi_u = bi as usize;
                        let eff_start = csr_offsets[bi_u].max(chunk_start);
                        let eff_end = csr_offsets[bi_u + 1].min(chunk_end);
                        if eff_start >= eff_end {
                            continue;
                        }
                        let row_bjs = &csr_bj[eff_start..eff_end];
                        let base_blk_id = eff_start - chunk_start;
                        let mut pos = 0usize;
                        let a0 = bi_u * 16;

                        if span_a.diag_has_cross {
                            if let Some(rel) = csr_find_bj_in_chunk(row_bjs, &mut pos, bi) {
                                let blk_id = base_blk_id + rel;
                                if summaries[blk_id].scored_count > 0
                                    && block_full[blk_id].load(AtomicOrdering::Relaxed) == 0
                                {
                                    if groups.is_none() && span_a.mask == 0xFFFF {
                                        block_full[blk_id].store(1, AtomicOrdering::Relaxed);
                                    } else if let Some(g) = groups {
                                        let urows = &block_union[blk_id];
                                        for la in span_a.start..span_a.end {
                                            let li = slots[la] - a0;
                                            let ga = g[la];
                                            let mut rmask = 0u16;
                                            for lb in (la + 1)..span_a.end {
                                                if g[lb] != ga {
                                                    rmask |= 1u16 << (slots[lb] - a0);
                                                }
                                            }
                                            if rmask != 0 {
                                                urows[li].fetch_or(rmask, AtomicOrdering::Relaxed);
                                            }
                                        }
                                    } else {
                                        let urows = &block_union[blk_id];
                                        for la in span_a.start..span_a.end {
                                            let li = slots[la] - a0;
                                            urows[li]
                                                .fetch_or(span_a.mask, AtomicOrdering::Relaxed);
                                        }
                                    }
                                }
                            }
                        }

                        for span_b in &spans[(p + 1)..] {
                            if pos >= row_bjs.len() {
                                break;
                            }
                            let bj = span_b.blk;
                            let Some(rel) = csr_find_bj_in_chunk(row_bjs, &mut pos, bj) else {
                                continue;
                            };
                            let blk_id = base_blk_id + rel;
                            if summaries[blk_id].scored_count == 0
                                || block_full[blk_id].load(AtomicOrdering::Relaxed) != 0
                            {
                                continue;
                            }
                            if groups.is_none() && span_a.mask == 0xFFFF && span_b.mask == 0xFFFF {
                                block_full[blk_id].store(1, AtomicOrdering::Relaxed);
                            } else if let Some(g) = groups {
                                let b0 = (bj as usize) * 16;
                                let urows = &block_union[blk_id];
                                for la in span_a.start..span_a.end {
                                    let li = slots[la] - a0;
                                    let ga = g[la];
                                    let mut rmask = 0u16;
                                    for lb in span_b.start..span_b.end {
                                        if g[lb] != ga {
                                            rmask |= 1u16 << (slots[lb] - b0);
                                        }
                                    }
                                    if rmask != 0 {
                                        urows[li].fetch_or(rmask, AtomicOrdering::Relaxed);
                                    }
                                }
                            } else {
                                let urows = &block_union[blk_id];
                                for la in span_a.start..span_a.end {
                                    let li = slots[la] - a0;
                                    urows[li].fetch_or(span_b.mask, AtomicOrdering::Relaxed);
                                }
                            }
                        }
                    }
                };
                if use_par {
                    unit_blk_spans
                        .par_iter()
                        .enumerate()
                        .for_each(mark_unit_unique);
                } else {
                    unit_blk_spans.iter().enumerate().for_each(mark_unit_unique);
                }
                let chunk_unique: usize = if use_par && chunk_len >= 4096 {
                    (0..chunk_len)
                        .into_par_iter()
                        .map(|blk_id| {
                            let sum = &summaries[blk_id];
                            if sum.scored_count == 0 {
                                return 0;
                            }
                            if block_full[blk_id].load(AtomicOrdering::Relaxed) != 0 {
                                sum.scored_count as usize
                            } else {
                                let urows = &block_union[blk_id];
                                let mut c = 0usize;
                                for li in 0..16 {
                                    c += (sum.valid_rows[li]
                                        & urows[li].load(AtomicOrdering::Relaxed))
                                    .count_ones() as usize;
                                }
                                c
                            }
                        })
                        .sum()
                } else {
                    let mut acc = 0usize;
                    for blk_id in 0..chunk_len {
                        let sum = &summaries[blk_id];
                        if sum.scored_count == 0 {
                            continue;
                        }
                        if block_full[blk_id].load(AtomicOrdering::Relaxed) != 0 {
                            acc = acc.saturating_add(sum.scored_count as usize);
                        } else {
                            let urows = &block_union[blk_id];
                            let mut c = 0usize;
                            for li in 0..16 {
                                c += (sum.valid_rows[li] & urows[li].load(AtomicOrdering::Relaxed))
                                    .count_ones() as usize;
                            }
                            acc = acc.saturating_add(c);
                        }
                    }
                    acc
                };
                pairs_scored_unique = pairs_scored_unique.saturating_add(chunk_unique);

                if let Some(t0) = unique_started {
                    gpu_timing.host_unique_count_seconds += t0.elapsed().as_secs_f64();
                }

                // Parallel per-unit Pass 1 (exact scored counts + offer block max1)
                // and Pass 2 (identify rare blocks whose max2_score can still beat cut).
                let pass12_started = profile.then(Instant::now);
                let process_unit_pass12 = |(u, admitter): (usize, &mut GpuTopKAdmitter)| -> Result<
                    (usize, Vec<(usize, usize, usize, bool)>),
                    String,
                > {
                    let slots = margin_slots_by_unit[u].as_slice();
                    let groups = units[u].pair_groups;
                    let spans = &unit_blk_spans[u];
                    let mut u_scored = 0usize;
                    let mut unit_blks = Vec::<(usize, usize, usize, bool)>::new();

                    for (p, span_a) in spans.iter().enumerate() {
                        let bi = span_a.blk;
                        let bi_u = bi as usize;
                        let eff_start = csr_offsets[bi_u].max(chunk_start);
                        let eff_end = csr_offsets[bi_u + 1].min(chunk_end);
                        if eff_start >= eff_end {
                            continue;
                        }
                        let row_bjs = &csr_bj[eff_start..eff_end];
                        let base_blk_id = eff_start - chunk_start;
                        let mut pos = 0usize;
                        let a0 = bi_u * 16;

                        if span_a.diag_has_cross {
                            if let Some(rel) = csr_find_bj_in_chunk(row_bjs, &mut pos, bi) {
                                let blk_id = base_blk_id + rel;
                                let sum = &summaries[blk_id];
                                if sum.scored_count > 0 {
                                    let mut blk_u_scored = 0usize;
                                    if groups.is_none() && span_a.mask == 0xFFFF {
                                        blk_u_scored = sum.scored_count as usize;
                                    } else if let Some(g) = groups {
                                        for la in span_a.start..span_a.end {
                                            let li = slots[la] - a0;
                                            let vrow = sum.valid_rows[li];
                                            if vrow == 0 {
                                                continue;
                                            }
                                            let ga = g[la];
                                            let mut rmask = 0u16;
                                            for lb in (la + 1)..span_a.end {
                                                if g[lb] != ga {
                                                    rmask |= 1u16 << (slots[lb] - a0);
                                                }
                                            }
                                            blk_u_scored += (vrow & rmask).count_ones() as usize;
                                        }
                                    } else {
                                        for la in span_a.start..span_a.end {
                                            let li = slots[la] - a0;
                                            blk_u_scored += (sum.valid_rows[li] & span_a.mask)
                                                .count_ones()
                                                as usize;
                                        }
                                    }
                                    u_scored += blk_u_scored;
                                    if top_k > 0 && blk_u_scored > 0 {
                                        let mut max1_offered = false;
                                        if sum.max1_cell != u16::MAX {
                                            let li = (sum.max1_cell >> 4) as usize;
                                            let lj = (sum.max1_cell & 0xF) as usize;
                                            let la = span_a.local_by_bit[li];
                                            let lb = span_a.local_by_bit[lj];
                                            if la != u32::MAX && lb != u32::MAX {
                                                let (la_u, lb_u) = (la as usize, lb as usize);
                                                if la_u < lb_u
                                                    && groups.map_or(true, |g| g[la_u] != g[lb_u])
                                                {
                                                    admitter.offer(sum.max1_score, la_u, lb_u)?;
                                                    max1_offered = true;
                                                }
                                            }
                                        }
                                        if sum.max2_score >= 0.0
                                            && blk_u_scored > usize::from(max1_offered)
                                        {
                                            unit_blks.push((blk_id, p, p, max1_offered));
                                        }
                                    }
                                }
                            }
                        }

                        for q in (p + 1)..spans.len() {
                            if pos >= row_bjs.len() {
                                break;
                            }
                            let span_b = &spans[q];
                            let bj = span_b.blk;
                            let Some(rel) = csr_find_bj_in_chunk(row_bjs, &mut pos, bj) else {
                                continue;
                            };
                            let blk_id = base_blk_id + rel;
                            let sum = &summaries[blk_id];
                            if sum.scored_count > 0 {
                                let mut blk_u_scored = 0usize;
                                if groups.is_none()
                                    && span_a.mask == 0xFFFF
                                    && span_b.mask == 0xFFFF
                                {
                                    blk_u_scored = sum.scored_count as usize;
                                } else if let Some(g) = groups {
                                    let b0 = (bj as usize) * 16;
                                    for la in span_a.start..span_a.end {
                                        let li = slots[la] - a0;
                                        let vrow = sum.valid_rows[li];
                                        if vrow == 0 {
                                            continue;
                                        }
                                        let ga = g[la];
                                        let mut rmask = 0u16;
                                        for lb in span_b.start..span_b.end {
                                            if g[lb] != ga {
                                                rmask |= 1u16 << (slots[lb] - b0);
                                            }
                                        }
                                        blk_u_scored += (vrow & rmask).count_ones() as usize;
                                    }
                                } else {
                                    for la in span_a.start..span_a.end {
                                        let li = slots[la] - a0;
                                        blk_u_scored += (sum.valid_rows[li] & span_b.mask)
                                            .count_ones()
                                            as usize;
                                    }
                                }
                                u_scored += blk_u_scored;
                                if top_k > 0 && blk_u_scored > 0 {
                                    let mut max1_offered = false;
                                    if sum.max1_cell != u16::MAX {
                                        let li = (sum.max1_cell >> 4) as usize;
                                        let lj = (sum.max1_cell & 0xF) as usize;
                                        let la = span_a.local_by_bit[li];
                                        let lb = span_b.local_by_bit[lj];
                                        if la != u32::MAX && lb != u32::MAX {
                                            let (la_u, lb_u) = (la as usize, lb as usize);
                                            if la_u < lb_u
                                                && groups.map_or(true, |g| g[la_u] != g[lb_u])
                                            {
                                                admitter.offer(sum.max1_score, la_u, lb_u)?;
                                                max1_offered = true;
                                            }
                                        }
                                    }
                                    if sum.max2_score >= 0.0
                                        && blk_u_scored > usize::from(max1_offered)
                                    {
                                        unit_blks.push((blk_id, p, q, max1_offered));
                                    }
                                }
                            }
                        }
                    }

                    let mut refine_reqs = Vec::<(usize, usize, usize, bool)>::new();
                    if top_k > 0 && !unit_blks.is_empty() {
                        let heap_full = admitter.topk_scores.len() >= top_k;
                        let cut = admitter.s_admit;
                        for (blk_id, p, q, max1_offered) in unit_blks {
                            let max2 = summaries[blk_id].max2_score;
                            if max2 >= 0.0 && (!heap_full || max2 >= cut) {
                                refine_reqs.push((blk_id, p, q, max1_offered));
                            }
                        }
                    }
                    Ok((u_scored, refine_reqs))
                };

                let pass12: Vec<(usize, Vec<(usize, usize, usize, bool)>)> = if use_par {
                    admitters
                        .par_iter_mut()
                        .enumerate()
                        .map(process_unit_pass12)
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    admitters
                        .iter_mut()
                        .enumerate()
                        .map(process_unit_pass12)
                        .collect::<Result<Vec<_>, _>>()?
                };

                let mut unit_refine_reqs =
                    Vec::<Vec<(usize, usize, usize, bool)>>::with_capacity(units.len());
                let mut refine_blks = Vec::<usize>::new();
                for (u, (u_scored, reqs)) in pass12.into_iter().enumerate() {
                    pairs_scored_by_unit[u] = pairs_scored_by_unit[u].saturating_add(u_scored);
                    score_offers = score_offers.saturating_add(u_scored);
                    for &(blk_id, _, _, _) in &reqs {
                        refine_blks.push(blk_id);
                    }
                    unit_refine_reqs.push(reqs);
                }

                if let Some(t0) = pass12_started {
                    gpu_timing.host_pass12_seconds += t0.elapsed().as_secs_f64();
                }

                if !refine_blks.is_empty() {
                    refine_blks.sort_unstable();
                    refine_blks.dedup();
                    gpu_timing.refine_blocks =
                        gpu_timing.refine_blocks.saturating_add(refine_blks.len());
                    for r_start in (0..refine_blks.len()).step_by(max_dense_blocks) {
                        let r_end = (r_start + max_dense_blocks).min(refine_blks.len());
                        let r_chunk = &refine_blks[r_start..r_end];
                        refine_blk_list.clear();
                        for &blk_id in r_chunk {
                            let g_id = chunk_start + blk_id;
                            refine_blk_list.push(all_bi[g_id]);
                            refine_blk_list.push(csr_bj[g_id]);
                        }
                        let r_out_len = r_chunk.len() * 256;
                        if refine_scores_buf.len() < r_out_len {
                            refine_scores_buf.resize(r_out_len, 0.0_f32);
                        }
                        let refine_kernel_started = profile.then(Instant::now);
                        ctx.max6_pair_blocks_f32(
                            &bits_unique,
                            &n1_u32,
                            &y1_f32,
                            n_unique,
                            row_words,
                            &y_f32,
                            n_samples,
                            total_y_f32,
                            min_cell,
                            true,
                            &refine_blk_list,
                            r_chunk.len(),
                            &mut refine_scores_buf[..r_out_len],
                        )?;
                        if let Some(t0) = refine_kernel_started {
                            gpu_timing.gpu_refine_kernel_seconds += t0.elapsed().as_secs_f64();
                        }
                        let refine_merge_started = profile.then(Instant::now);
                        let r_scores = &refine_scores_buf[..r_out_len];
                        let process_refine =
                            |(u, admitter): (usize, &mut GpuTopKAdmitter)| -> Result<(), String> {
                                let reqs = &unit_refine_reqs[u];
                                if reqs.is_empty() {
                                    return Ok(());
                                }
                                let slots = margin_slots_by_unit[u].as_slice();
                                let groups = units[u].pair_groups;
                                let spans = &unit_blk_spans[u];
                                for &(blk_id, p, q, max1_offered) in reqs {
                                    let Ok(r_pos) = r_chunk.binary_search(&blk_id) else {
                                        continue;
                                    };
                                    let sum = &summaries[blk_id];
                                    let skip_cell = if max1_offered {
                                        sum.max1_cell
                                    } else {
                                        u16::MAX
                                    };
                                    let span_a = &spans[p];
                                    let span_b = &spans[q];
                                    let a0 = (span_a.blk as usize) * 16;
                                    let b0 = (span_b.blk as usize) * 16;
                                    let r_blk_off = r_pos * 256;
                                    for la in span_a.start..span_a.end {
                                        let li = slots[la] - a0;
                                        let vrow = sum.valid_rows[li];
                                        if vrow == 0 {
                                            continue;
                                        }
                                        let ga = groups.map(|g| g[la]);
                                        let lb_start = if p == q { la + 1 } else { span_b.start };
                                        let row_off = r_blk_off + li * 16;
                                        for lb in lb_start..span_b.end {
                                            if let (Some(g_a), Some(g_slice)) = (ga, groups) {
                                                if g_slice[lb] == g_a {
                                                    continue;
                                                }
                                            }
                                            let lj = slots[lb] - b0;
                                            if (vrow & (1u16 << lj)) == 0 {
                                                continue;
                                            }
                                            let cell_u16 = ((li as u16) << 4) | (lj as u16);
                                            if cell_u16 == skip_cell {
                                                continue;
                                            }
                                            let s = r_scores[row_off + lj];
                                            if !s.is_finite() || s < -1.5 {
                                                return Err("Garfield max6 GPU arithmetic anomaly"
                                                    .to_string());
                                            }
                                            if s < 0.0 {
                                                continue;
                                            }
                                            admitter.offer(s, la, lb)?;
                                        }
                                    }
                                }
                                Ok(())
                            };
                        if use_par {
                            admitters
                                .par_iter_mut()
                                .enumerate()
                                .try_for_each(process_refine)?;
                        } else {
                            admitters
                                .iter_mut()
                                .enumerate()
                                .try_for_each(process_refine)?;
                        }
                        if let Some(t0) = refine_merge_started {
                            gpu_timing.host_refine_merge_seconds += t0.elapsed().as_secs_f64();
                        }
                    }
                }
            }
        }
    } else {
        let tile_m = tile_m_override
            .unwrap_or_else(|| {
                choose_garfield_max6_tile_m(
                    n_unique,
                    n_samples,
                    ctx.gpu_budget_bytes(),
                    fixed_point_lut,
                )
            })
            .max(1)
            .min(n_unique);

        let mut unit_tile_spans = Vec::<Vec<(usize, usize, usize)>>::with_capacity(units.len());
        for slots in margin_slots_by_unit {
            let mut spans = Vec::new();
            let mut idx = 0usize;
            while idx < slots.len() {
                let t = slots[idx] / tile_m;
                let start = idx;
                idx += 1;
                while idx < slots.len() && slots[idx] / tile_m == t {
                    idx += 1;
                }
                spans.push((t, start, idx));
            }
            unit_tile_spans.push(spans);
        }

        let mut active_map =
            HashMap::<(usize, usize), Vec<(usize, usize, usize, usize, usize)>>::new();
        for (u, spans) in unit_tile_spans.iter().enumerate() {
            for p in 0..spans.len() {
                let (ti, a_start, a_end) = spans[p];
                if a_end - a_start >= 2 {
                    active_map
                        .entry((ti, ti))
                        .or_default()
                        .push((u, a_start, a_end, a_start, a_end));
                }
                for &(tj, b_start, b_end) in &spans[(p + 1)..] {
                    active_map
                        .entry((ti, tj))
                        .or_default()
                        .push((u, a_start, a_end, b_start, b_end));
                }
            }
        }
        let mut active_tiles: Vec<_> = active_map.into_iter().collect();
        active_tiles.sort_unstable_by_key(|(pair, _)| *pair);

        if tile_m_override.is_none() && !garfield_max6_gpu_force_sparse() {
            let total_tile_pairs: u64 = active_tiles
                .iter()
                .map(|&((ti, tj), _)| {
                    let a0 = ti * tile_m;
                    let m_a = (a0 + tile_m).min(n_unique) - a0;
                    let b0 = tj * tile_m;
                    let m_b = (b0 + tile_m).min(n_unique) - b0;
                    if ti == tj {
                        (m_a as u64).saturating_mul(m_a.saturating_sub(1) as u64) / 2
                    } else {
                        (m_a as u64).saturating_mul(m_b as u64)
                    }
                })
                .sum();
            let total_unit_pairs: u64 = pairs_evaluated_by_unit.iter().map(|&p| p as u64).sum();
            if total_tile_pairs > 0 && total_unit_pairs.saturating_mul(2) < total_tile_pairs {
                return Err(
                    "Garfield max6 batch tile density too sparse for GPU; using CPU cursor merge"
                        .to_string(),
                );
            }
        }

        let mut scores_buf = vec![0.0_f32; tile_m.saturating_mul(tile_m)];
        let mut tile_gen = vec![0u32; tile_m.saturating_mul(tile_m)];
        let mut gen = 0u32;

        for ((ti, tj), active_units) in active_tiles {
            let a0 = ti * tile_m;
            let a1 = (a0 + tile_m).min(n_unique);
            let m_a = a1 - a0;
            let b0 = tj * tile_m;
            let b1 = (b0 + tile_m).min(n_unique);
            let m_b = b1 - b0;
            let same_ab = ti == tj;
            ctx.max6_pair_tile_f32(
                &bits_unique[a0 * row_words..a1 * row_words],
                &n1_u32[a0..a1],
                &y1_f32[a0..a1],
                None,
                m_a,
                &bits_unique[b0 * row_words..b1 * row_words],
                &n1_u32[b0..b1],
                &y1_f32[b0..b1],
                None,
                m_b,
                row_words,
                &y_f32,
                n_samples,
                total_y_f32,
                min_cell,
                true,
                same_ab,
                &mut scores_buf[..m_a * m_b],
            )?;

            gen = gen.wrapping_add(1);
            if gen == 0 {
                tile_gen.fill(0);
                gen = 1;
            }

            for (u, a_start, a_end, b_start, b_end) in active_units {
                let slots = margin_slots_by_unit[u].as_slice();
                let groups = units[u].pair_groups;
                let admitter = &mut admitters[u];
                for la in a_start..a_end {
                    let li = slots[la] - a0;
                    let ga = groups.map(|g| g[la]);
                    let row_off = li * m_b;
                    let lb_start = if same_ab { la + 1 } else { b_start };
                    let lb_end = if same_ab { a_end } else { b_end };
                    for lb in lb_start..lb_end {
                        if let (Some(g_a), Some(g_slice)) = (ga, groups) {
                            if g_slice[lb] == g_a {
                                continue;
                            }
                        }
                        let lj = slots[lb] - b0;
                        let cell = row_off + lj;
                        let s = scores_buf[cell];
                        if !s.is_finite() || s < -1.5 {
                            return Err(
                                "Garfield max6 GPU arithmetic anomaly; falling back to CPU"
                                    .to_string(),
                            );
                        }
                        if s < 0.0 {
                            continue;
                        }
                        if tile_gen[cell] != gen {
                            tile_gen[cell] = gen;
                            pairs_scored_unique = pairs_scored_unique.saturating_add(1);
                        }
                        score_offers = score_offers.saturating_add(1);
                        pairs_scored_by_unit[u] = pairs_scored_by_unit[u].saturating_add(1);
                        admitter.offer(s, la, lb)?;
                    }
                }
            }
        }
    }
    let scan_merge_wall_seconds = scan_started.elapsed().as_secs_f64();

    let finalize_started = Instant::now();
    let finalize_unit = |u: usize,
                         unit: &ResidualScreenBatchUnit<'_>,
                         admitter: GpuTopKAdmitter|
     -> Result<(usize, ResidualScreenResult), String> {
        let finalist_pairs = admitter.into_pairs()?;
        let finalist_count = finalist_pairs.len();
        let mut candidates = Vec::with_capacity(finalist_count);
        for (first_local, second_local) in finalist_pairs {
            let first_global = unit.selected_global_rows[first_local];
            let second_global = unit.selected_global_rows[second_local];
            let first_start = first_global * row_words;
            let second_start = second_global * row_words;
            let first_row = &bits_flat[first_start..first_start + needed_words];
            let second_row = &bits_flat[second_start..second_start + needed_words];
            let stats = one_cell_sufficient_stats_packed_no_valid(
                first_row,
                second_row,
                needed_words,
                sample_tail,
                residual,
                margin_slots_by_unit[u][first_local],
                margin_slots_by_unit[u][second_local],
                margins,
                lookup,
            );
            let derived = derive_proposal_scores(stats, ResidualProposalMode::Max6);
            let Some(best_gate) =
                best_gate_for_proposal(&derived, ResidualProposalMode::Max6, true)
            else {
                continue;
            };
            candidates.push(ResidualScreenCandidate {
                first: first_local,
                second: second_local,
                best_gate,
                proposal_score: best_gate.score,
                proposal_source: ResidualProposalSource::Max6,
                stats,
                derived,
            });
        }
        candidates.sort_unstable_by(|left, right| candidate_cmp(right, left));
        candidates.truncate(top_k);
        Ok((
            finalist_count,
            ResidualScreenResult {
                candidates,
                pairs_evaluated: pairs_evaluated_by_unit[u],
                pairs_scored: pairs_scored_by_unit[u],
                n_rows: unit.selected_global_rows.len(),
                n_samples,
            },
        ))
    };
    let finalized: Vec<(usize, ResidualScreenResult)> = if units.len() >= 4 {
        units
            .par_iter()
            .zip(admitters.into_par_iter())
            .enumerate()
            .map(|(u, (unit, admitter))| finalize_unit(u, unit, admitter))
            .collect::<Result<Vec<_>, String>>()?
    } else {
        units
            .iter()
            .zip(admitters.into_iter())
            .enumerate()
            .map(|(u, (unit, admitter))| finalize_unit(u, unit, admitter))
            .collect::<Result<Vec<_>, String>>()?
    };
    let mut results = Vec::with_capacity(finalized.len());
    for (finalist_count, unit_result) in finalized {
        gpu_timing.finalist_pairs = gpu_timing.finalist_pairs.saturating_add(finalist_count);
        results.push(unit_result);
    }
    Ok(ResidualScreenBatchResult {
        units: results,
        pairs_scored_unique,
        score_offers,
        used_direct_fallback: false,
        timing: ResidualScreenBatchTiming {
            prepare_wall_seconds,
            scan_merge_wall_seconds,
            finalize_wall_seconds: finalize_started.elapsed().as_secs_f64(),
            source_rows: source_rows_len,
            memberships: membership_count,
            gpu_batch: gpu_timing,
            parallel: false,
            ..Default::default()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garfield::four_cell::{
        derive_dosage_interaction_contrast, derive_logic5_scores as derive_residual_gate_scores,
        derive_standardized_dosage_interaction_score, FourCellGate as ResidualGate,
    };
    use crate::garfield::score::score_cont_centered_gain_from_sum_and_n_hit;

    #[test]
    fn max6_topk_root_replacement_matches_pop_push_reference() {
        let entries = [
            (0.4, 4, 9),
            (0.9, 1, 8),
            (0.7, 3, 7),
            (0.4, 2, 6),
            (0.9, 0, 5),
            (0.2, 6, 4),
            (0.7, 5, 3),
            (0.6, 7, 2),
        ]
        .map(|(proposal_score, first, second)| CandidateHeapEntry {
            first,
            second,
            best_gate: ResidualGateScore {
                gate: ResidualGate::And00,
                score: proposal_score,
                signed_score: -proposal_score,
                n_hit: first + second,
            },
            proposal_score,
            proposal_source: ResidualProposalSource::Max6,
        });

        for top_k in [1, 2, 3] {
            let mut expected = BinaryHeap::new();
            let mut observed = BinaryHeap::new();
            for &entry in &entries {
                let item = Reverse(entry);
                if expected.len() < top_k {
                    expected.push(item);
                } else if expected
                    .peek()
                    .is_some_and(|worst| item.0.cmp(&worst.0) == Ordering::Greater)
                {
                    let _ = expected.pop();
                    expected.push(item);
                }

                if observed.len() < top_k {
                    observed.push(item);
                } else {
                    replace_top_k_worst_if_better(&mut observed, item);
                }
            }
            assert_eq!(observed.into_sorted_vec(), expected.into_sorted_vec());
        }
    }

    #[test]
    fn max6_fold_min_anchor_default_is_sixteen_on_all_platforms() {
        assert_eq!(max6_fold_min_anchor_len_default(), 16);
    }

    #[test]
    fn max6_anchor_chunk_len_caps_tasks_and_honors_minimum() {
        assert_eq!(max6_anchor_chunk_len(4096, 8, 16), 32);
        assert_eq!(max6_anchor_chunk_len(8, 8, 16), 16);
        assert_eq!(max6_anchor_chunk_len(4096, 8, 128), 128);
    }

    fn pack(values: &[bool]) -> Vec<u64> {
        let mut out = vec![0u64; values.len().div_ceil(64).max(1)];
        for (idx, &value) in values.iter().enumerate() {
            if value {
                out[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        out
    }

    #[test]
    fn n11_min_cell_interval_matches_explicit_four_cell_counts() {
        for n_samples in 0usize..=24 {
            for first_count in 0usize..=n_samples {
                for second_count in 0usize..=n_samples {
                    for min_cell in 0usize..=7 {
                        let bounds = one_cell_min_cell_n11_bounds(
                            n_samples,
                            first_count,
                            second_count,
                            min_cell,
                        );
                        for n11 in 0usize..=n_samples {
                            let explicit_cells = if n11 <= first_count && n11 <= second_count {
                                let zero_count =
                                    n_samples as i128 - first_count as i128 - second_count as i128
                                        + n11 as i128;
                                (zero_count >= 0).then_some([
                                    zero_count as usize,
                                    second_count - n11,
                                    first_count - n11,
                                    n11,
                                ])
                            } else {
                                None
                            };
                            let expected = explicit_cells
                                .is_some_and(|cells| cells.iter().all(|&count| count >= min_cell));
                            let observed =
                                bounds.is_some_and(|(lower, upper)| lower <= n11 && n11 <= upper);
                            assert_eq!(observed, expected, "n={n_samples}, a={first_count}, b={second_count}, m={min_cell}, t={n11}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn four_cell_stats_match_dense_reference_and_xor_derivation() {
        let first = pack(&[false, false, true, true, false, true, true, false, true]);
        let second = pack(&[false, true, false, true, false, true, false, true, true]);
        let residual = [-4.0, 1.0, 2.0, 3.0, -2.0, 0.0, 4.0, -1.0, -3.0];
        let lookup = PackedYSumLookup::build(&residual, residual.len()).unwrap();
        let stats = four_cell_sufficient_stats_packed(
            &first,
            &second,
            None,
            None,
            &residual,
            residual.len(),
            &lookup,
        )
        .unwrap();
        assert_eq!(stats.counts, [2, 2, 2, 3]);
        assert_eq!(stats.sums, [-6.0, 0.0, 6.0, 0.0]);
        assert_eq!(stats.n_valid, 9);
        assert_eq!(stats.sums[1] + stats.sums[2], 6.0);
        assert_eq!(stats.counts[1] + stats.counts[2], 4);
    }

    #[test]
    fn missing_free_stats_fast_path_matches_reference_path() {
        let first = pack(&[
            false, true, false, true, true, false, true, false, true, false, true, true,
        ]);
        let second = pack(&[
            true, true, false, false, true, true, false, true, false, false, true, false,
        ]);
        let residual = [
            -3.5, 1.25, 0.0, 4.0, -2.0, 3.0, 1.5, -1.0, 2.25, -4.0, 0.75, 5.0,
        ];
        let lookup = PackedYSumLookup::build(&residual, residual.len()).unwrap();
        let reference = four_cell_sufficient_stats_packed_unchecked(
            &first,
            &second,
            None,
            None,
            residual.len(),
            &lookup,
        );
        let fast = four_cell_sufficient_stats_packed_no_valid(
            &first,
            &second,
            words_for_samples(residual.len()),
            tail_mask(residual.len()),
            &lookup,
        );
        assert_eq!(fast, reference);
    }

    #[test]
    fn one_cell_margin_scan_matches_reference_four_cell_statistics() {
        let rows = [
            pack(&[
                false, true, false, true, true, false, true, false, true, false, true, true,
            ]),
            pack(&[
                true, true, false, false, true, true, false, true, false, false, true, false,
            ]),
            pack(&[
                false, false, true, true, false, true, true, true, false, true, false, true,
            ]),
        ];
        let bits_flat = rows.concat();
        let residual = [
            -3.5, 1.25, 0.0, 4.0, -2.0, 3.0, 1.5, -1.0, 2.25, -4.0, 0.75, 5.0,
        ];
        let lookup = PackedYSumLookup::build(&residual, residual.len()).unwrap();
        let margins = OneCellMargins::build(
            &bits_flat,
            1,
            rows.len(),
            &residual,
            residual.len(),
            &lookup,
        )
        .unwrap();
        let one_cell = scan_residual_pairs_packed_with_mode_and_kernel(
            &bits_flat,
            None,
            1,
            rows.len(),
            &residual,
            residual.len(),
            3,
            true,
            ResidualProposalMode::Max6,
            ResidualScreenKernel::OneCell,
            false,
        )
        .unwrap();
        let reference = scan_residual_pairs_packed_with_mode(
            &bits_flat,
            None,
            1,
            rows.len(),
            &residual,
            residual.len(),
            3,
            true,
            ResidualProposalMode::Max6,
            false,
        )
        .unwrap();

        assert_eq!(margins.counts, vec![7, 6, 7]);
        assert_eq!(margins.total_y, residual.iter().sum::<f64>());
        assert_eq!(one_cell.pairs_evaluated, reference.pairs_evaluated);
        assert_eq!(one_cell.pairs_scored, reference.pairs_scored);
        assert_eq!(one_cell.candidates.len(), reference.candidates.len());
        for (got, want) in one_cell.candidates.iter().zip(reference.candidates.iter()) {
            assert_eq!((got.first, got.second), (want.first, want.second));
            assert_eq!(got.stats.counts, want.stats.counts);
            for (got_sum, want_sum) in got.stats.sums.iter().zip(want.stats.sums.iter()) {
                assert!((got_sum - want_sum).abs() < 1.0e-12);
            }
            assert_eq!(got.derived.logic5.len(), want.derived.logic5.len());
            for (got_gate, want_gate) in got.derived.logic5.iter().zip(want.derived.logic5.iter()) {
                assert_eq!(got_gate.gate, want_gate.gate);
                assert_eq!(got_gate.n_hit, want_gate.n_hit);
                assert!((got_gate.score - want_gate.score).abs() < 1.0e-10);
            }
            assert_eq!(got.best_gate.gate, want.best_gate.gate);
            assert!((got.proposal_score - want.proposal_score).abs() < 1.0e-10);
        }
    }

    #[test]
    fn one_cell_zero_skip_and_reused_popcount_match_reference_stats_bitwise() {
        let n_samples = 130usize;
        let row_words = words_for_samples(n_samples);
        let first = [0b0101_0101u64, 0, 0b10];
        let second = [0b1100_1100u64, 1, 0b10];
        let bits = [first.as_slice(), second.as_slice()].concat();
        let y = (0..n_samples)
            .map(|index| (index as f64 - 65.0) * 0.03125)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&y, n_samples).unwrap();
        let margins = OneCellMargins::build(&bits, row_words, 2, &y, n_samples, &lookup).unwrap();
        let expected = one_cell_sufficient_stats_packed_no_valid(
            &first,
            &second,
            row_words,
            tail_mask(n_samples),
            &y,
            0,
            1,
            &margins,
            &lookup,
        );
        let got = one_cell_sufficient_stats_packed_no_valid_skip_zero(
            &first,
            &second,
            row_words,
            tail_mask(n_samples),
            &y,
            0,
            1,
            &margins,
            &lookup,
        );

        assert_eq!(got.counts, expected.counts);
        assert_eq!(got.n_valid, expected.n_valid);
        for (got_sum, expected_sum) in got.sums.iter().zip(expected.sums.iter()) {
            assert_eq!(got_sum.to_bits(), expected_sum.to_bits());
        }
    }

    #[test]
    fn min_cell_gate_count_reuse_preserves_one_cell_stats_bitwise() {
        let n_samples = 130usize;
        let row_words = words_for_samples(n_samples);
        let first_values = (0..n_samples)
            .map(|index| index % 3 == 0 || index % 7 == 1)
            .collect::<Vec<_>>();
        let second_values = (0..n_samples)
            .map(|index| index % 4 <= 1 || index % 11 == 0)
            .collect::<Vec<_>>();
        let first = pack(first_values.as_slice());
        let second = pack(second_values.as_slice());
        let bits = [first.as_slice(), second.as_slice()].concat();
        let y = (0..n_samples)
            .map(|index| (index as f64 - 65.0) * 0.03125)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&y, n_samples).unwrap();
        let margins = OneCellMargins::build(&bits, row_words, 2, &y, n_samples, &lookup).unwrap();
        let bounds =
            one_cell_min_cell_n11_bounds(n_samples, margins.counts[0], margins.counts[1], 2)
                .unwrap();
        let n11 = packed_n11_min_cell_pass_count_unrolled4_no_scratch(
            first.as_slice(),
            second.as_slice(),
            n_samples,
            bounds.0,
            bounds.1,
        )
        .expect("the test pair should pass the four-cell MinCell gate");
        let expected = one_cell_sufficient_stats_packed_no_valid(
            first.as_slice(),
            second.as_slice(),
            row_words,
            tail_mask(n_samples),
            &y,
            0,
            1,
            &margins,
            &lookup,
        );
        let observed = one_cell_sufficient_stats_packed_no_valid_with_n11(
            first.as_slice(),
            second.as_slice(),
            row_words,
            tail_mask(n_samples),
            &y,
            0,
            1,
            &margins,
            &lookup,
            n11,
            false,
        );
        assert_eq!(observed.counts, expected.counts);
        assert_eq!(observed.n_valid, expected.n_valid);
        for (observed_sum, expected_sum) in observed.sums.iter().zip(expected.sums.iter()) {
            assert_eq!(observed_sum.to_bits(), expected_sum.to_bits());
        }
    }

    #[test]
    fn geneset_cross_window_scan_excludes_within_group_pairs() {
        let rows = [
            pack(&[false, true, false, true, true, false, true, false]),
            pack(&[true, true, false, false, true, true, false, true]),
            pack(&[false, false, true, true, false, true, true, true]),
            pack(&[true, false, true, false, true, false, false, true]),
        ];
        let bits_flat = rows.concat();
        let residual = [-3.5, 1.25, 0.0, 4.0, -2.0, 3.0, 1.5, -1.0];
        let lookup = PackedYSumLookup::build(&residual, residual.len()).unwrap();
        let margins = OneCellMargins::build(
            &bits_flat,
            1,
            rows.len(),
            &residual,
            residual.len(),
            &lookup,
        )
        .unwrap();
        let groups = [0usize, 0, 1, 1];
        let result = scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups(
            &bits_flat,
            None,
            1,
            rows.len(),
            &residual,
            residual.len(),
            6,
            true,
            ResidualProposalMode::Max6,
            ResidualScreenKernel::OneCell,
            &lookup,
            Some(margins),
            Some(&groups),
            false,
        )
        .unwrap();

        assert_eq!(result.pairs_evaluated, 4);
        assert!(result
            .candidates
            .iter()
            .all(|candidate| groups[candidate.first] != groups[candidate.second]));
    }

    #[test]
    fn cross_group_second_indices_are_exact_and_ordered() {
        let groups = [0usize, 0, 1, 2, 1, 2];
        let group_members = build_sorted_group_members(&groups);

        assert_eq!(
            cross_group_second_indices(&group_members, &groups, 0),
            vec![2, 3, 4, 5]
        );
        assert_eq!(
            cross_group_second_indices(&group_members, &groups, 2),
            vec![3, 5]
        );
        assert_eq!(
            cross_group_second_indices(&group_members, &groups, 4),
            vec![5]
        );
        assert_eq!(
            cross_group_second_indices(&group_members, &groups, 5),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn min_cell_filters_pairs_before_max6_scoring_and_topk() {
        let n_samples = 64usize;
        let first = (0..n_samples)
            .map(|sample| sample >= 32)
            .collect::<Vec<_>>();
        let second = (0..n_samples)
            .map(|sample| sample % 32 >= 16)
            .collect::<Vec<_>>();
        let third = (0..n_samples)
            .map(|sample| {
                if sample < 10 {
                    true
                } else if (32..42).contains(&sample) {
                    false
                } else {
                    first[sample]
                }
            })
            .collect::<Vec<_>>();
        let fourth = first.clone();
        let fifth = (0..n_samples)
            .map(|sample| {
                if sample < 5 {
                    true
                } else if (32..37).contains(&sample) {
                    false
                } else {
                    first[sample]
                }
            })
            .collect::<Vec<_>>();
        let rows = [
            pack(&first),
            pack(&second),
            pack(&third),
            pack(&fourth),
            pack(&fifth),
        ];
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|sample| ((sample * 17 % 29) as f64 - 14.0) / 7.0)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let margins = OneCellMargins::build(
            &bits_flat,
            rows[0].len(),
            rows.len(),
            &residual,
            n_samples,
            &lookup,
        )
        .unwrap();

        let filtered =
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                &bits_flat,
                None,
                rows[0].len(),
                rows.len(),
                &residual,
                n_samples,
                10,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins.clone()),
                None,
                10,
                None,
                false,
            )
            .unwrap();

        assert_eq!(filtered.pairs_evaluated, 10);
        let filtered_pairs = filtered
            .candidates
            .iter()
            .map(|candidate| (candidate.first, candidate.second))
            .collect::<Vec<_>>();
        assert!(filtered_pairs.contains(&(0, 2))); // two cells are exactly at min_cell=10
        assert!(!filtered_pairs.contains(&(0, 3))); // two cells are absent
        assert!(!filtered_pairs.contains(&(0, 4))); // the smaller cells contain only five samples

        let unfiltered =
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                &bits_flat,
                None,
                rows[0].len(),
                rows.len(),
                &residual,
                n_samples,
                10,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins),
                None,
                0,
                None,
                false,
            )
            .unwrap();
        assert_eq!(unfiltered.pairs_evaluated, 10);
        assert!(unfiltered.pairs_scored > filtered.pairs_scored);
        assert!(unfiltered
            .candidates
            .iter()
            .any(|candidate| (candidate.first, candidate.second) == (0, 4)));
    }

    #[test]
    fn max6_batch_scan_matches_direct_unit_scans_with_local_groups() {
        let n_samples = 130usize;
        let row_words = words_for_samples(n_samples);
        let mut rows = Vec::new();
        for row in 0..45usize {
            let pattern = if row < 40 { row % 17 } else { row };
            let values = (0..n_samples)
                .map(|sample| (sample * 31 + pattern * 17 + sample / 7) % 101 < 48)
                .collect::<Vec<_>>();
            rows.push(pack(values.as_slice()));
        }
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|sample| ((sample * 37 % 103) as f64 - 51.0) / 13.0)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let margin_rows = (0..rows.len()).collect::<Vec<_>>();
        let margin_table = OneCellMarginTable::build_for_rows(
            &bits_flat,
            row_words,
            margin_rows.as_slice(),
            &residual,
            n_samples,
            &lookup,
        )
        .unwrap();
        let unit_rows = [
            (0..40usize).collect::<Vec<_>>(),
            (0..40usize).collect::<Vec<_>>(),
            (40..45usize).collect::<Vec<_>>(),
        ];
        let groups_a = (0..40usize).map(|row| row % 2).collect::<Vec<_>>();
        let groups_b = (0..40usize).map(|row| row % 3).collect::<Vec<_>>();
        let units = [
            ResidualScreenBatchUnit {
                selected_global_rows: &unit_rows[0],
                pair_groups: Some(groups_a.as_slice()),
            },
            ResidualScreenBatchUnit {
                selected_global_rows: &unit_rows[1],
                pair_groups: Some(groups_b.as_slice()),
            },
            ResidualScreenBatchUnit {
                selected_global_rows: &unit_rows[2],
                pair_groups: None,
            },
        ];
        let scan_direct_unit = |unit: &ResidualScreenBatchUnit<'_>| {
            let packed = gather_rows_by_indices(
                bits_flat.as_slice(),
                row_words,
                unit.selected_global_rows,
                "batch parity test rows",
            )
            .unwrap();
            let margins = margin_table.select(unit.selected_global_rows).unwrap();
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                packed.as_slice(),
                None,
                row_words,
                unit.selected_global_rows.len(),
                residual.as_slice(),
                n_samples,
                12,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins),
                unit.pair_groups,
                3,
                None,
                false,
            )
            .unwrap()
        };
        let direct = units.iter().map(scan_direct_unit).collect::<Vec<_>>();

        let serial = scan_residual_pairs_packed_max6_batch(
            bits_flat.as_slice(),
            row_words,
            &units,
            residual.as_slice(),
            n_samples,
            12,
            3,
            &lookup,
            &margin_table,
            false,
        )
        .unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let parallel = pool
            .install(|| {
                scan_residual_pairs_packed_max6_batch(
                    bits_flat.as_slice(),
                    row_words,
                    &units,
                    residual.as_slice(),
                    n_samples,
                    12,
                    3,
                    &lookup,
                    &margin_table,
                    true,
                )
            })
            .unwrap();

        assert!(serial.pairs_scored_unique < serial.score_offers);
        assert_eq!(serial.units, direct);
        assert_eq!(parallel.units, direct);
        assert_eq!(serial.units, parallel.units);

        let same_group = vec![0usize; 40];
        let no_shared_pair_units = [
            ResidualScreenBatchUnit {
                selected_global_rows: &unit_rows[0],
                pair_groups: Some(same_group.as_slice()),
            },
            ResidualScreenBatchUnit {
                selected_global_rows: &unit_rows[0],
                pair_groups: None,
            },
        ];
        let no_shared_pair_batch = scan_residual_pairs_packed_max6_batch(
            bits_flat.as_slice(),
            row_words,
            &no_shared_pair_units,
            residual.as_slice(),
            n_samples,
            12,
            3,
            &lookup,
            &margin_table,
            false,
        )
        .unwrap();
        let no_shared_pair_direct = no_shared_pair_units
            .iter()
            .map(scan_direct_unit)
            .collect::<Vec<_>>();
        assert!(no_shared_pair_batch.used_direct_fallback);
        assert_eq!(no_shared_pair_batch.units, no_shared_pair_direct);
    }

    #[test]
    #[ignore = "diagnostic benchmark; run explicitly"]
    fn geneset_cross_group_fastpath_benchmark() {
        let n_samples = 1493usize;
        let n_rows = 800usize;
        let row_words = words_for_samples(n_samples);
        let mut bits_flat = vec![0u64; n_rows * row_words];
        for row in 0..n_rows {
            for word in 0..row_words {
                let mut value = (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (word as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
                value ^= value.rotate_left((row % 63 + 1) as u32);
                bits_flat[row * row_words + word] = value;
            }
        }
        let groups = (0..n_rows).map(|row| row % 2).collect::<Vec<_>>();
        let residual = (0..n_samples)
            .map(|sample| ((sample * 37 % 101) as f64 - 50.0) / 10.0)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let margins =
            OneCellMargins::build(&bits_flat, row_words, n_rows, &residual, n_samples, &lookup)
                .unwrap();

        let run = |mode| {
            let started = Instant::now();
            let result = scan_residual_pairs_packed_with_mode_options(
                &bits_flat,
                None,
                row_words,
                n_rows,
                &residual,
                n_samples,
                5_000,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins.clone()),
                Some(&groups),
                0,
                mode,
                None,
                false,
                None,
                None,
            )
            .unwrap();
            assert_eq!(result.pairs_evaluated, 160_000);
            std::hint::black_box((result.pairs_scored, result.candidates.len()));
            (started.elapsed().as_secs_f64(), result)
        };

        let (_, legacy_warmup) = run(PairTraversalMode::LegacyGroupFilter);
        let (_, optimized_warmup) = run(PairTraversalMode::CrossGroupOnly);
        assert_eq!(
            legacy_warmup
                .candidates
                .iter()
                .map(|candidate| (candidate.first, candidate.second))
                .collect::<Vec<_>>(),
            optimized_warmup
                .candidates
                .iter()
                .map(|candidate| (candidate.first, candidate.second))
                .collect::<Vec<_>>()
        );

        let mut legacy_seconds = Vec::new();
        let mut optimized_seconds = Vec::new();
        for _ in 0..5 {
            legacy_seconds.push(run(PairTraversalMode::LegacyGroupFilter).0);
            optimized_seconds.push(run(PairTraversalMode::CrossGroupOnly).0);
        }
        legacy_seconds.sort_by(f64::total_cmp);
        optimized_seconds.sort_by(f64::total_cmp);
        let legacy_median = legacy_seconds[legacy_seconds.len() / 2];
        let optimized_median = optimized_seconds[optimized_seconds.len() / 2];
        println!(
            "geneset benchmark: legacy={legacy_median:.6}s optimized={optimized_median:.6}s speedup={:.3}x",
            legacy_median / optimized_median
        );
    }

    #[test]
    fn shared_one_cell_context_matches_window_local_context() {
        let rows = [
            pack(&[
                false, true, false, true, true, false, true, false, true, false, true, true,
            ]),
            pack(&[
                true, true, false, false, true, true, false, true, false, false, true, false,
            ]),
            pack(&[
                false, false, true, true, false, true, true, true, false, true, false, true,
            ]),
        ];
        let bits_flat = rows.concat();
        let residual = [
            -3.5, 1.25, 0.0, 4.0, -2.0, 3.0, 1.5, -1.0, 2.25, -4.0, 0.75, 5.0,
        ];
        let lookup = PackedYSumLookup::build(&residual, residual.len()).unwrap();
        let table = OneCellMarginTable::build_for_rows(
            &bits_flat,
            1,
            &[0, 1, 2],
            &residual,
            residual.len(),
            &lookup,
        )
        .unwrap();
        let selected = table.select(&[2, 0, 1]).unwrap();
        let direct = OneCellMargins::build(
            &rows.concat(),
            1,
            rows.len(),
            &residual,
            residual.len(),
            &lookup,
        )
        .unwrap();
        assert_eq!(
            selected.counts,
            vec![direct.counts[2], direct.counts[0], direct.counts[1]]
        );
        assert_eq!(
            selected.sums,
            vec![direct.sums[2], direct.sums[0], direct.sums[1]]
        );

        let local_context = scan_residual_pairs_packed_with_mode_and_kernel(
            &rows.concat(),
            None,
            1,
            rows.len(),
            &residual,
            residual.len(),
            3,
            true,
            ResidualProposalMode::Max6,
            ResidualScreenKernel::OneCell,
            false,
        )
        .unwrap();
        let reordered_bits = [rows[2].clone(), rows[0].clone(), rows[1].clone()].concat();
        let shared_context = scan_residual_pairs_packed_with_mode_and_kernel_with_context(
            &reordered_bits,
            None,
            1,
            rows.len(),
            &residual,
            residual.len(),
            3,
            true,
            ResidualProposalMode::Max6,
            ResidualScreenKernel::OneCell,
            &lookup,
            Some(selected),
            false,
        )
        .unwrap();
        assert_eq!(
            shared_context.pairs_evaluated,
            local_context.pairs_evaluated
        );
        assert_eq!(shared_context.pairs_scored, local_context.pairs_scored);
        assert_eq!(
            shared_context.candidates.len(),
            local_context.candidates.len()
        );
    }

    #[test]
    fn one_cell_margin_progress_reports_chunks_without_changing_results() {
        let rows = [
            pack(&[false, true, false, true, true, false, true, false]),
            pack(&[true, true, false, false, true, true, false, true]),
            pack(&[false, false, true, true, false, true, true, true]),
        ];
        let bits_flat = rows.concat();
        let residual = [-3.5, 1.25, 0.0, 4.0, -2.0, 3.0, 1.5, -1.0];
        let lookup = PackedYSumLookup::build(&residual, residual.len()).unwrap();
        let baseline = OneCellMarginTable::build_for_rows(
            &bits_flat,
            1,
            &[0, 1, 2],
            &residual,
            residual.len(),
            &lookup,
        )
        .unwrap();
        let mut progress = Vec::new();
        let observed = OneCellMarginTable::build_for_rows_with_pool_and_progress(
            &bits_flat,
            1,
            &[0, 1, 2],
            &residual,
            residual.len(),
            &lookup,
            None,
            &mut |done, total| {
                progress.push((done, total));
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(observed.counts, baseline.counts);
        assert_eq!(observed.sums, baseline.sums);
        assert_eq!(progress, vec![(0, 3), (1, 3), (2, 3), (3, 3)]);
    }

    #[test]
    fn threshold_pair_progress_preserves_screen_output() {
        let rows = [
            pack(&[false, true, false, true, true, false, true, false]),
            pack(&[true, true, false, false, true, true, false, true]),
            pack(&[false, false, true, true, false, true, true, true]),
        ];
        let bits_flat = rows.concat();
        let residual = [-3.5, 1.25, 0.0, 4.0, -2.0, 3.0, 1.5, -1.0];
        let lookup = PackedYSumLookup::build(&residual, residual.len()).unwrap();
        let margins = OneCellMarginTable::build_for_rows(
            &bits_flat,
            1,
            &[0, 1, 2],
            &residual,
            residual.len(),
            &lookup,
        )
        .unwrap();
        let baseline =
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                &bits_flat,
                None,
                1,
                rows.len(),
                &residual,
                residual.len(),
                0,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins.select(&[0, 1, 2]).unwrap()),
                None,
                0,
                Some(1.0e12),
                false,
            )
            .unwrap();
        let mut progress = Vec::new();
        let observed = scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold_with_progress(
            &bits_flat,
            None,
            1,
            rows.len(),
            &residual,
            residual.len(),
            0,
            true,
            ResidualProposalMode::Max6,
            ResidualScreenKernel::OneCell,
            &lookup,
            Some(margins.select(&[0, 1, 2]).unwrap()),
            None,
            0,
            Some(1.0e12),
            false,
            &mut |done, total| {
                progress.push((done, total));
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(observed, baseline);
        assert_eq!(progress, vec![(0, 3), (2, 3), (3, 3)]);
    }

    #[test]
    fn fused_proposal_gate_matches_materialized_scores() {
        let stats = FourCellSufficientStats {
            counts: [5, 7, 6, 8],
            sums: [-1.5, 2.25, -3.0, 4.75],
            n_valid: 26,
        };
        for mode in [
            ResidualProposalMode::Max5,
            ResidualProposalMode::Max6,
            ResidualProposalMode::NMax6,
        ] {
            for include_xor in [false, true] {
                let derived = derive_proposal_scores(stats, mode);
                let expected = best_gate_for_proposal(&derived, mode, include_xor);
                let actual = best_proposal_gate_fused(stats, mode, include_xor);
                assert_eq!(actual, expected, "mode={mode:?}, include_xor={include_xor}");
            }
        }
    }

    #[test]
    fn one_cell_margin_scan_rejects_valid_masked_rows() {
        let rows = [
            pack(&[false, true, false, true, true, false, true, false]),
            pack(&[true, true, false, false, true, true, false, true]),
        ];
        let valid = [
            pack(&[true, true, true, true, true, true, true, true]),
            pack(&[true, true, true, true, false, true, true, true]),
        ];
        let residual = [-3.5, 1.25, 0.0, 4.0, -2.0, 3.0, 1.5, -1.0];
        let error = scan_residual_pairs_packed_with_mode_and_kernel(
            &rows.concat(),
            Some(&valid.concat()),
            1,
            rows.len(),
            &residual,
            residual.len(),
            1,
            true,
            ResidualProposalMode::Max6,
            ResidualScreenKernel::OneCell,
            false,
        )
        .unwrap_err();
        assert!(error.contains("requires valid_bits=None"));
    }

    #[test]
    fn one_cell_public_default_falls_back_for_masked_rows() {
        assert_eq!(
            ResidualScreenKernel::OneCell.effective_for_valid_mask(false),
            ResidualScreenKernel::OneCell
        );
        assert_eq!(
            ResidualScreenKernel::OneCell.effective_for_valid_mask(true),
            ResidualScreenKernel::FourCell
        );
        assert_eq!(
            ResidualScreenKernel::FourCell.effective_for_valid_mask(true),
            ResidualScreenKernel::FourCell
        );
    }

    #[test]
    fn strict_pair_valid_mask_excludes_missing_or_heterozygous_samples() {
        let first = pack(&[false, false, true, true, false, true, true, false]);
        let second = pack(&[false, true, false, true, false, true, false, true]);
        let first_valid = pack(&[true, true, false, true, true, true, true, true]);
        let second_valid = pack(&[true, true, true, true, false, true, true, true]);
        let residual = [-3.0, 1.0, 8.0, 2.0, 9.0, -1.0, 4.0, -2.0];
        let lookup = PackedYSumLookup::build(&residual, residual.len()).unwrap();
        let stats = four_cell_sufficient_stats_packed(
            &first,
            &second,
            Some(&first_valid),
            Some(&second_valid),
            &residual,
            residual.len(),
            &lookup,
        )
        .unwrap();
        assert_eq!(stats.counts, [1, 2, 1, 2]);
        assert_eq!(stats.sums, [-3.0, -1.0, 4.0, 1.0]);
        assert_eq!(stats.n_valid, 6);
    }

    #[test]
    fn residual_gate_scores_match_centered_gain_reference() {
        let stats = FourCellSufficientStats {
            counts: [2, 2, 2, 3],
            sums: [-6.0, 0.0, 6.0, 0.0],
            n_valid: 9,
        };
        let gates = derive_residual_gate_scores(stats);
        let total = stats.sums.iter().sum::<f64>();
        let expected = [
            (2usize, -6.0),
            (2usize, 0.0),
            (2usize, 6.0),
            (3usize, 0.0),
            (4usize, 6.0),
        ];
        for (gate, (n_hit, sum_hit)) in gates.iter().zip(expected) {
            let reference =
                score_cont_centered_gain_from_sum_and_n_hit(total, sum_hit, stats.n_valid, n_hit);
            assert!(
                (gate.score - reference.raw_score).abs() < 1e-12,
                "gate={:?} n_hit={} signed={} got={} expected={}",
                gate.gate,
                n_hit,
                gate.signed_score,
                gate.score,
                reference.raw_score
            );
            assert_eq!(gate.n_hit, n_hit);
        }
    }

    #[test]
    fn zero_variance_gate_is_unidentifiable() {
        let stats = FourCellSufficientStats {
            counts: [4, 0, 0, 0],
            sums: [0.0, 0.0, 0.0, 0.0],
            n_valid: 4,
        };
        let gates = derive_residual_gate_scores(stats);
        assert!(gates[0].score.is_nan());
        assert!(gates[0].signed_score.is_nan());
    }

    #[test]
    fn pair_scan_returns_all_pairs_in_deterministic_score_order() {
        let rows = [
            pack(&[false, false, true, true, false]),
            pack(&[false, true, false, true, false]),
            pack(&[true, true, true, false, false]),
        ];
        let bits_flat = rows.concat();
        let residual = [-2.0, -1.0, 0.0, 1.0, 2.0];
        let result = scan_residual_pairs_packed(
            &bits_flat,
            None,
            1,
            rows.len(),
            &residual,
            residual.len(),
            3,
            true,
        )
        .unwrap();
        assert_eq!(result.pairs_evaluated, 3);
        assert_eq!(result.pairs_scored, 3);
        assert_eq!(result.candidates.len(), 3);

        // The scanner and the public primitive must agree on every returned
        // candidate, including the one-pass four-cell statistics.
        let lookup = PackedYSumLookup::build(&residual, residual.len()).unwrap();
        for candidate in &result.candidates {
            let first = &rows[candidate.first];
            let second = &rows[candidate.second];
            let expected = four_cell_sufficient_stats_packed(
                first,
                second,
                None,
                None,
                &residual,
                residual.len(),
                &lookup,
            )
            .unwrap();
            assert_eq!(candidate.stats, expected);
            assert_eq!(
                candidate.derived,
                Gate5Gate6dScores {
                    logic5: derive_residual_gate_scores(expected),
                    dosage_interaction_contrast: None,
                    dosage_interaction_standardized_score: None,
                    dosage_product_score: None,
                    dosage_product_signed_score: None,
                },
                "candidate branches must be derived from the same four-cell table"
            );
            let expected_gate = best_gate_score(&derive_residual_gate_scores(expected), true)
                .expect("at least one gate should have variance");
            assert_eq!(candidate.best_gate, expected_gate);
        }
        for pair in result.candidates.windows(2) {
            assert!(candidate_cmp(&pair[0], &pair[1]) != Ordering::Less);
        }
    }

    #[test]
    fn pair_scan_intersects_strict_valid_masks() {
        let rows = [
            pack(&[false, false, true, true, false]),
            pack(&[false, true, false, true, false]),
        ];
        let valid_rows = [
            pack(&[true, true, false, true, true]),
            pack(&[true, true, true, true, false]),
        ];
        let bits_flat = rows.concat();
        let valid_flat = valid_rows.concat();
        let residual = [-2.0, -1.0, 0.0, 1.0, 2.0];
        let result = scan_residual_pairs_packed(
            &bits_flat,
            Some(&valid_flat),
            1,
            rows.len(),
            &residual,
            residual.len(),
            10,
            true,
        )
        .unwrap();
        assert_eq!(result.pairs_evaluated, 1);
        assert_eq!(result.pairs_scored, 1);
        assert_eq!(result.candidates[0].stats.n_valid, 3);
        assert_eq!(result.candidates[0].stats.counts.iter().sum::<usize>(), 3);
    }

    #[test]
    fn missing_free_screen_matches_legacy_logic5_pair_scores() {
        let rows = [
            pack(&[false, false, true, true, false]),
            pack(&[false, true, false, true, false]),
            pack(&[true, true, true, false, false]),
        ];
        let bits_flat = rows.concat();
        let residual = [-2.0, -1.0, 0.0, 1.0, 2.0];
        let legacy =
            crate::garfield::all_pair::scan_all_pairs_continuous_packed_with_parallel_and_xor(
                &bits_flat,
                1,
                rows.len(),
                &residual,
                residual.len(),
                3,
                false,
                true,
            )
            .unwrap();
        let screen = scan_residual_pairs_packed(
            &bits_flat,
            None,
            1,
            rows.len(),
            &residual,
            residual.len(),
            3,
            true,
        )
        .unwrap();
        assert_eq!(legacy.candidates.len(), screen.candidates.len());
        for (old, current) in legacy.candidates.iter().zip(screen.candidates.iter()) {
            assert_eq!((old.first, old.second), (current.first, current.second));
            let expected_gate = match (old.gate, old.polarity) {
                (crate::garfield::all_pair::AllPairGate::And, 0) => ResidualGate::And11,
                (crate::garfield::all_pair::AllPairGate::And, 1) => ResidualGate::And01,
                (crate::garfield::all_pair::AllPairGate::And, 2) => ResidualGate::And10,
                (crate::garfield::all_pair::AllPairGate::And, 3) => ResidualGate::And00,
                (crate::garfield::all_pair::AllPairGate::Xor, 0) => ResidualGate::Xor,
                _ => panic!("unexpected legacy gate/polarity"),
            };
            assert_eq!(current.best_gate.gate, expected_gate);
            // AND masks use exactly the same scalar score expression.  XOR
            // is derived from the two cell sums, so allow only the rounding
            // from that final two-term addition.
            if matches!(expected_gate, ResidualGate::Xor) {
                assert!((old.raw_score - current.best_gate.score).abs() < 1e-12);
            } else {
                assert_eq!(old.raw_score.to_bits(), current.best_gate.score.to_bits());
            }
        }
    }

    #[test]
    fn missing_free_fast_scan_preserves_reference_ordering() {
        let n_samples = 130usize;
        let rows = (0..8usize)
            .map(|row| {
                let values = (0..n_samples)
                    .map(|sample| (sample * 17 + row * 13 + (sample >> 2)) % 11 < 5)
                    .collect::<Vec<_>>();
                pack(&values)
            })
            .collect::<Vec<_>>();
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|sample| {
                let base = ((sample * 37) % 101) as f64 - 50.0;
                base * 0.013 + (sample % 3) as f64 * 0.007
            })
            .collect::<Vec<_>>();

        let fast = scan_residual_pairs_packed_with_mode(
            &bits_flat,
            None,
            rows[0].len(),
            rows.len(),
            &residual,
            n_samples,
            20,
            true,
            ResidualProposalMode::Max6,
            false,
        )
        .unwrap();

        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let mut reference = Vec::new();
        for first in 0..rows.len() - 1 {
            for second in first + 1..rows.len() {
                let stats = four_cell_sufficient_stats_packed_unchecked(
                    &rows[first],
                    &rows[second],
                    None,
                    None,
                    n_samples,
                    &lookup,
                );
                let derived = derive_gate5_gate6d_scores(stats);
                let Some(best_gate) = best_gate6_score(
                    &derived.logic5,
                    derived.dosage_interaction_standardized_score,
                    derived.dosage_interaction_contrast,
                    true,
                ) else {
                    continue;
                };
                reference.push(ResidualScreenCandidate {
                    first,
                    second,
                    best_gate,
                    proposal_score: best_gate.score,
                    proposal_source: ResidualProposalSource::Max6,
                    stats,
                    derived,
                });
            }
        }
        reference.sort_unstable_by(|lhs, rhs| candidate_cmp(rhs, lhs));
        reference.truncate(20);

        assert_eq!(fast.pairs_evaluated, 28);
        assert_eq!(fast.pairs_scored, 28);
        assert_eq!(fast.candidates.len(), reference.len());
        for (got, want) in fast.candidates.iter().zip(reference.iter()) {
            assert_eq!((got.first, got.second), (want.first, want.second));
            assert_eq!(got.stats.counts, want.stats.counts);
            for (got_sum, want_sum) in got.stats.sums.iter().zip(want.stats.sums.iter()) {
                assert!((got_sum - want_sum).abs() < 1.0e-10);
            }
            assert!((got.proposal_score - want.proposal_score).abs() < 1.0e-9);
            assert_eq!(got.best_gate.gate, want.best_gate.gate);
        }
    }

    #[test]
    fn thresholded_screen_returns_all_and_only_pairs_above_threshold() {
        let n_samples = 32usize;
        let rows = (0..6usize)
            .map(|row| {
                let values = (0..n_samples)
                    .map(|sample| (sample * 7 + row * 11 + (sample >> 1)) % 13 < 6)
                    .collect::<Vec<_>>();
                pack(&values)
            })
            .collect::<Vec<_>>();
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|sample| ((sample * 19 % 23) as f64 - 11.0) * 0.07)
            .collect::<Vec<_>>();
        let all = scan_residual_pairs_packed_with_mode_and_kernel(
            &bits_flat,
            None,
            rows[0].len(),
            rows.len(),
            &residual,
            n_samples,
            100,
            true,
            ResidualProposalMode::Max6,
            ResidualScreenKernel::OneCell,
            false,
        )
        .unwrap();
        let threshold = all.candidates[2].proposal_score;
        let thresholded =
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                &bits_flat,
                None,
                rows[0].len(),
                rows.len(),
                &residual,
                n_samples,
                1,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &PackedYSumLookup::build(&residual, n_samples).unwrap(),
                Some(
                    OneCellMargins::build(
                        &bits_flat,
                        rows[0].len(),
                        rows.len(),
                        &residual,
                        n_samples,
                        &PackedYSumLookup::build(&residual, n_samples).unwrap(),
                    )
                    .unwrap(),
                ),
                None,
                0,
                Some(threshold),
                false,
            )
            .unwrap();

        let expected = all
            .candidates
            .iter()
            .filter(|candidate| candidate.proposal_score > threshold)
            .map(|candidate| (candidate.first, candidate.second))
            .collect::<Vec<_>>();
        let observed = thresholded
            .candidates
            .iter()
            .map(|candidate| (candidate.first, candidate.second))
            .collect::<Vec<_>>();
        assert_eq!(thresholded.pairs_evaluated, all.pairs_evaluated);
        assert_eq!(thresholded.pairs_scored, all.pairs_scored);
        assert_eq!(observed, expected);
        assert!(thresholded
            .candidates
            .iter()
            .all(|candidate| candidate.proposal_score > threshold));
    }

    #[test]
    fn candidate_only_rerank_matches_full_scan_when_all_pairs_are_candidates() {
        let n_samples = 130usize;
        let rows = (0..8usize)
            .map(|row| {
                let values = (0..n_samples)
                    .map(|sample| (sample * 17 + row * 13 + (sample >> 2)) % 11 < 5)
                    .collect::<Vec<_>>();
                pack(&values)
            })
            .collect::<Vec<_>>();
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|sample| {
                let base = ((sample * 37) % 101) as f64 - 50.0;
                base * 0.013 + (sample % 3) as f64 * 0.007
            })
            .collect::<Vec<_>>();
        let all_pairs = (0..rows.len() - 1)
            .flat_map(|first| ((first + 1)..rows.len()).map(move |second| (first, second)))
            .collect::<Vec<_>>();
        let row_ids = (0..rows.len()).collect::<Vec<_>>();

        let full = scan_residual_pairs_packed_with_mode(
            &bits_flat,
            None,
            rows[0].len(),
            rows.len(),
            &residual,
            n_samples,
            20,
            true,
            ResidualProposalMode::Max6,
            false,
        )
        .unwrap();
        let reranked = rerank_residual_pairs_packed(
            &bits_flat,
            None,
            rows[0].len(),
            &row_ids,
            rows.len(),
            &residual,
            n_samples,
            &all_pairs,
            20,
            true,
        )
        .unwrap();

        assert_eq!(reranked.pairs_evaluated, all_pairs.len());
        assert_eq!(reranked.pairs_scored, full.pairs_scored);
        assert_eq!(reranked.candidates.len(), full.candidates.len());
        for (got, want) in reranked.candidates.iter().zip(full.candidates.iter()) {
            assert_eq!((got.first, got.second), (want.first, want.second));
            assert_eq!(got.best_gate, want.best_gate);
            assert_eq!(got.stats, want.stats);
            for (got_gate, want_gate) in got.derived.logic5.iter().zip(want.derived.logic5.iter()) {
                assert_eq!(got_gate.gate, want_gate.gate);
                assert_eq!(got_gate.n_hit, want_gate.n_hit);
                if got_gate.score.is_nan() || want_gate.score.is_nan() {
                    assert!(got_gate.score.is_nan() && want_gate.score.is_nan());
                    assert!(got_gate.signed_score.is_nan() && want_gate.signed_score.is_nan());
                } else {
                    assert_eq!(got_gate.score.to_bits(), want_gate.score.to_bits());
                    assert_eq!(
                        got_gate.signed_score.to_bits(),
                        want_gate.signed_score.to_bits()
                    );
                }
            }
            assert_eq!(
                got.derived.dosage_interaction_contrast,
                want.derived.dosage_interaction_contrast
            );
            assert_eq!(
                got.derived.dosage_interaction_standardized_score,
                want.derived.dosage_interaction_standardized_score
            );
            assert_eq!(got.proposal_score.to_bits(), want.proposal_score.to_bits());
        }
    }

    #[test]
    fn four_cell_dosage_contrast_is_the_saturated_interaction_contrast() {
        let stats = FourCellSufficientStats {
            counts: [2, 3, 4, 5],
            sums: [2.0, 6.0, 12.0, 35.0],
            n_valid: 14,
        };
        // Cell means are [1, 2, 3, 7], hence beta_12 in the saturated
        // 0/1-by-0/1 model is 7 - 3 - 2 + 1 = 3.
        let contrast = derive_dosage_interaction_contrast(stats).unwrap();
        assert!((contrast - 3.0).abs() < 1.0e-12);
        let score = derive_standardized_dosage_interaction_score(stats).unwrap();
        let expected = 9.0 / (0.5 + 1.0 / 3.0 + 0.25 + 0.2);
        assert!((score - expected).abs() < 1.0e-12);
    }

    #[test]
    fn four_cell_dosage_contrast_requires_all_cells() {
        let stats = FourCellSufficientStats {
            counts: [2, 0, 4, 5],
            sums: [2.0, 0.0, 12.0, 35.0],
            n_valid: 11,
        };
        assert!(derive_dosage_interaction_contrast(stats).is_none());
    }

    #[test]
    fn max6_proposal_mode_parses_and_exposes_standardized_dosage_gate() {
        assert_eq!(
            ResidualProposalMode::parse("max6").unwrap(),
            ResidualProposalMode::Max6
        );
        assert_eq!(ResidualProposalMode::Max6.as_str(), "max6");

        let stats = FourCellSufficientStats {
            counts: [1, 1, 1, 1],
            sums: [1.0, -1.0, -1.0, 1.0],
            n_valid: 4,
        };
        let logic = derive_residual_gate_scores(stats);
        let dosage = derive_standardized_dosage_interaction_score(stats).expect("complete cells");
        // Use a deliberately larger calibrated dosage score here: the helper
        // must select the sixth gate whenever its proposal score wins, even
        // when a Logic5 gate ties or exceeds the raw contrast on this table.
        let calibrated_dosage = dosage + 10.0;
        let best = best_gate6_score(&logic, Some(calibrated_dosage), Some(4.0), true)
            .expect("finite gate");
        assert_eq!(best.gate, ResidualGate::DosageInteraction);
        assert_eq!(best.score, calibrated_dosage);
    }

    #[test]
    fn nmax6_proposal_mode_uses_centered_product_score() {
        assert_eq!(
            ResidualProposalMode::parse("nmax6").unwrap(),
            ResidualProposalMode::NMax6
        );
        assert_eq!(ResidualProposalMode::NMax6.as_str(), "nmax6");

        let stats = FourCellSufficientStats {
            counts: [2, 3, 4, 5],
            sums: [2.0, 6.0, 12.0, 35.0],
            n_valid: 14,
        };
        let derived = derive_proposal_scores(stats, ResidualProposalMode::NMax6);
        let (expected_score, expected_signed) =
            derive_centered_product_screen_score(stats).unwrap();
        assert_eq!(derived.dosage_product_score, Some(expected_score));
        assert_eq!(derived.dosage_product_signed_score, Some(expected_signed));
        assert_eq!(derived.dosage_interaction_standardized_score, None);

        let best = best_gate_for_proposal(&derived, ResidualProposalMode::NMax6, true)
            .expect("one of the six proposal channels must be finite");
        assert!(best.score >= expected_score || best.gate != ResidualGate::DosageInteraction);

        // Force the sixth channel to win to verify its gate construction and
        // signed-score propagation independently of this particular table's
        // Logic5 winner.
        let mut forced = derived;
        forced.dosage_product_score = Some(best.score + 1.0);
        forced.dosage_product_signed_score = Some(expected_signed.abs() + 1.0);
        let forced_best = best_gate_for_proposal(&forced, ResidualProposalMode::NMax6, true)
            .expect("forced sixth channel must be finite");
        assert_eq!(forced_best.gate, ResidualGate::DosageInteraction);
        assert_eq!(forced_best.score, best.score + 1.0);
        assert_eq!(forced_best.signed_score, expected_signed.abs() + 1.0);
    }

    #[test]
    fn max6_scan_selects_gate6d_when_the_contrast_wins() {
        let rows = [
            pack(&[
                false, false, false, false, false, true, true, true, true, true, true, true, true,
                true,
            ]),
            pack(&[
                false, false, true, true, true, false, false, false, false, true, true, true, true,
                true,
            ]),
        ];
        let residual = [
            -2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0, -1.0,
        ];
        let result = scan_residual_pairs_packed_with_mode(
            &rows.concat(),
            None,
            1,
            rows.len(),
            &residual,
            residual.len(),
            1,
            true,
            ResidualProposalMode::Max6,
            false,
        )
        .unwrap();
        let candidate = &result.candidates[0];
        assert_eq!(candidate.best_gate.gate, ResidualGate::DosageInteraction);
        assert_eq!(candidate.derived.dosage_interaction_contrast, Some(-3.0));
        let expected = 9.0 / (0.5 + 1.0 / 3.0 + 0.25 + 0.2);
        assert_eq!(
            candidate.derived.dosage_interaction_standardized_score,
            Some(expected)
        );
        assert_eq!(candidate.proposal_score, expected);
    }

    fn assert_f64_bit_eq(got: f64, want: f64, ctx: &str) {
        if got.is_nan() && want.is_nan() {
            return;
        }
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{ctx}: got={got:?}, want={want:?}"
        );
    }

    fn assert_opt_f64_bit_eq(got: Option<f64>, want: Option<f64>, ctx: &str) {
        match (got, want) {
            (None, None) => {}
            (Some(a), Some(b)) => assert_f64_bit_eq(a, b, ctx),
            _ => panic!("{ctx}: got={got:?}, want={want:?}"),
        }
    }

    fn assert_screen_result_eq(got: &ResidualScreenResult, want: &ResidualScreenResult) {
        assert_eq!(got.pairs_evaluated, want.pairs_evaluated, "pairs_evaluated");
        assert_eq!(got.pairs_scored, want.pairs_scored, "pairs_scored");
        assert_eq!(got.n_rows, want.n_rows, "n_rows");
        assert_eq!(got.n_samples, want.n_samples, "n_samples");
        assert_eq!(
            got.candidates.len(),
            want.candidates.len(),
            "candidates.len()"
        );
        for (idx, (g, w)) in got
            .candidates
            .iter()
            .zip(want.candidates.iter())
            .enumerate()
        {
            assert_eq!((g.first, g.second), (w.first, w.second), "cand[{idx}]");
            assert_eq!(g.best_gate.gate, w.best_gate.gate, "cand[{idx}].gate");
            assert_eq!(g.best_gate.n_hit, w.best_gate.n_hit, "cand[{idx}].n_hit");
            assert_f64_bit_eq(g.best_gate.score, w.best_gate.score, "best_gate.score");
            assert_f64_bit_eq(
                g.best_gate.signed_score,
                w.best_gate.signed_score,
                "best_gate.signed_score",
            );
            assert_f64_bit_eq(g.proposal_score, w.proposal_score, "proposal_score");
            assert_eq!(
                g.proposal_source, w.proposal_source,
                "cand[{idx}].proposal_source"
            );
            assert_eq!(g.stats.counts, w.stats.counts, "cand[{idx}].counts");
            assert_eq!(g.stats.n_valid, w.stats.n_valid, "cand[{idx}].n_valid");
            for cell in 0..4 {
                assert_f64_bit_eq(g.stats.sums[cell], w.stats.sums[cell], "stats.sums");
            }
            for gate_idx in 0..5 {
                let gl = g.derived.logic5[gate_idx];
                let wl = w.derived.logic5[gate_idx];
                assert_eq!(gl.gate, wl.gate, "logic5[{gate_idx}].gate");
                assert_eq!(gl.n_hit, wl.n_hit, "logic5[{gate_idx}].n_hit");
                assert_f64_bit_eq(gl.score, wl.score, "logic5.score");
                assert_f64_bit_eq(gl.signed_score, wl.signed_score, "logic5.signed_score");
            }
            assert_opt_f64_bit_eq(
                g.derived.dosage_interaction_contrast,
                w.derived.dosage_interaction_contrast,
                "dosage_interaction_contrast",
            );
            assert_opt_f64_bit_eq(
                g.derived.dosage_interaction_standardized_score,
                w.derived.dosage_interaction_standardized_score,
                "dosage_interaction_standardized_score",
            );
            assert_opt_f64_bit_eq(
                g.derived.dosage_product_score,
                w.derived.dosage_product_score,
                "dosage_product_score",
            );
            assert_opt_f64_bit_eq(
                g.derived.dosage_product_signed_score,
                w.derived.dosage_product_signed_score,
                "dosage_product_signed_score",
            );
        }
    }

    #[test]
    fn garfield_max6_gpu_single_unit_matches_cpu_with_and_without_groups_and_min_cell() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };
        let n_samples = 135usize;
        let n_rows = 42usize;
        let row_words = words_for_samples(n_samples);
        let mut rows = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let values = (0..n_samples)
                .map(|s| (s * 29 + r * 19 + (s / 5) * 7) % 103 < (32 + (r % 35)))
                .collect::<Vec<_>>();
            rows.push(pack(values.as_slice()));
        }
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|s| ((s * 41 % 97) as f64 - 48.0) * 0.05)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let margins =
            OneCellMargins::build(&bits_flat, row_words, n_rows, &residual, n_samples, &lookup)
                .unwrap();
        let groups = (0..n_rows).map(|r| r % 3).collect::<Vec<_>>();

        for &(use_groups, min_cell, include_xor) in &[
            (false, 0usize, true),
            (false, 8usize, true),
            (true, 5usize, true),
            (true, 5usize, false),
        ] {
            let grp = use_groups.then_some(groups.as_slice());
            let cpu =
                scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                    &bits_flat,
                    None,
                    row_words,
                    n_rows,
                    &residual,
                    n_samples,
                    15,
                    include_xor,
                    ResidualProposalMode::Max6,
                    ResidualScreenKernel::OneCell,
                    &lookup,
                    Some(margins.clone()),
                    grp,
                    min_cell,
                    None,
                    false,
                )
                .unwrap();
            let gpu = try_scan_residual_pairs_max6_gpu(
                &ctx,
                &bits_flat,
                row_words,
                n_rows,
                &residual,
                n_samples,
                15,
                include_xor,
                &lookup,
                &margins,
                grp,
                min_cell,
                None,
                cpu.pairs_evaluated,
                Some(16),
            )
            .unwrap();
            assert_screen_result_eq(&gpu, &cpu);
        }

        let full =
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                &bits_flat,
                None,
                row_words,
                n_rows,
                &residual,
                n_samples,
                1000,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins.clone()),
                Some(groups.as_slice()),
                5,
                None,
                false,
            )
            .unwrap();
        let thr = full.candidates[5].proposal_score;
        let cpu_thr =
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                &bits_flat,
                None,
                row_words,
                n_rows,
                &residual,
                n_samples,
                1,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins.clone()),
                Some(groups.as_slice()),
                5,
                Some(thr),
                false,
            )
            .unwrap();
        let gpu_thr = try_scan_residual_pairs_max6_gpu(
            &ctx,
            &bits_flat,
            row_words,
            n_rows,
            &residual,
            n_samples,
            1,
            true,
            &lookup,
            &margins,
            Some(groups.as_slice()),
            5,
            Some(thr),
            cpu_thr.pairs_evaluated,
            Some(16),
        )
        .unwrap();
        assert_screen_result_eq(&gpu_thr, &cpu_thr);
    }

    #[test]
    fn garfield_max6_gpu_batch_matches_cpu_overlapping_units_with_local_groups() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };
        let n_samples = 135usize;
        let row_words = words_for_samples(n_samples);
        let mut rows = Vec::new();
        for row in 0..48usize {
            let values = (0..n_samples)
                .map(|sample| (sample * 31 + row * 17 + sample / 7) % 101 < (35 + (row % 30)))
                .collect::<Vec<_>>();
            rows.push(pack(values.as_slice()));
        }
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|sample| ((sample * 37 % 103) as f64 - 51.0) / 13.0)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let margin_rows = (0..rows.len()).collect::<Vec<_>>();
        let margin_table = OneCellMarginTable::build_for_rows(
            &bits_flat,
            row_words,
            margin_rows.as_slice(),
            &residual,
            n_samples,
            &lookup,
        )
        .unwrap();
        let unit_rows = [
            (0..36usize).collect::<Vec<_>>(),
            (12..44usize).collect::<Vec<_>>(),
            (28..48usize).collect::<Vec<_>>(),
        ];
        let groups_a = (0..36usize).map(|r| r % 2).collect::<Vec<_>>();
        let groups_b = (0..32usize).map(|r| r % 3).collect::<Vec<_>>();
        let units = [
            ResidualScreenBatchUnit {
                selected_global_rows: &unit_rows[0],
                pair_groups: Some(groups_a.as_slice()),
            },
            ResidualScreenBatchUnit {
                selected_global_rows: &unit_rows[1],
                pair_groups: Some(groups_b.as_slice()),
            },
            ResidualScreenBatchUnit {
                selected_global_rows: &unit_rows[2],
                pair_groups: None,
            },
        ];
        let cpu = scan_residual_pairs_packed_max6_batch(
            bits_flat.as_slice(),
            row_words,
            &units,
            residual.as_slice(),
            n_samples,
            12,
            5,
            &lookup,
            &margin_table,
            false,
        )
        .unwrap();

        let mut all_rows = Vec::new();
        for u in &units {
            all_rows.extend_from_slice(u.selected_global_rows);
        }
        all_rows.sort_unstable();
        all_rows.dedup();
        let margins = margin_table.select(all_rows.as_slice()).unwrap();
        let margin_slots_by_unit: Vec<Vec<usize>> = units
            .iter()
            .map(|u| {
                u.selected_global_rows
                    .iter()
                    .map(|g| all_rows.binary_search(g).unwrap())
                    .collect()
            })
            .collect();
        let pairs_evaluated_by_unit: Vec<usize> = units
            .iter()
            .map(residual_batch_unit_pairs_evaluated)
            .collect();
        let gpu = try_scan_residual_pairs_max6_batch_gpu(
            &ctx,
            bits_flat.as_slice(),
            row_words,
            &units,
            all_rows.as_slice(),
            &margins,
            margin_slots_by_unit.as_slice(),
            pairs_evaluated_by_unit.as_slice(),
            residual.as_slice(),
            n_samples,
            12,
            5,
            &lookup,
            0.0,
            all_rows.len(),
            all_rows.len(),
            Some(16),
        )
        .unwrap();

        assert_eq!(gpu.units.len(), cpu.units.len());
        for (g_u, c_u) in gpu.units.iter().zip(cpu.units.iter()) {
            assert_screen_result_eq(g_u, c_u);
        }
        assert_eq!(gpu.pairs_scored_unique, cpu.pairs_scored_unique);
        assert_eq!(gpu.score_offers, cpu.score_offers);
    }

    #[test]
    fn garfield_max6_gpu_top1_recovers_fp64_winner_among_24_fp32_ties() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };
        let n_samples = 256usize;
        let n_rows = 25usize;
        let row_words = words_for_samples(n_samples);

        // Tiny FP64 ramp that vanishes in f32 (1.0 + 256e-11 rounds to 1.0_f32),
        // making all 24 pairs (0, 1..=24) tie bit-identically in FP32 while
        // pair (0, 24) has the strictly highest exact FP64 score.
        let residual: Vec<f64> = (0..n_samples)
            .map(|s| {
                if s < 128 {
                    1.0 + (s as f64) * 1.0e-11
                } else {
                    -1.0 + ((s - 128) as f64) * 1.0e-11
                }
            })
            .collect();
        let mut rows = Vec::with_capacity(n_rows);
        let row0: Vec<bool> = (0..n_samples)
            .map(|s| s < 80 || (128..176).contains(&s))
            .collect();
        rows.push(pack(&row0));
        for r in 1..n_rows {
            let vals: Vec<bool> = (0..n_samples)
                .map(|s| {
                    (r..(r + 48)).contains(&s)
                        || ((128 + r)..(144 + r)).contains(&s)
                        || (96..112).contains(&s)
                        || (192..224).contains(&s)
                })
                .collect();
            rows.push(pack(&vals));
        }
        let bits_flat = rows.concat();
        let groups: Vec<usize> = (0..n_rows).map(|r| usize::from(r > 0)).collect();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let margins =
            OneCellMargins::build(&bits_flat, row_words, n_rows, &residual, n_samples, &lookup)
                .unwrap();

        let cpu =
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                &bits_flat,
                None,
                row_words,
                n_rows,
                &residual,
                n_samples,
                1,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins.clone()),
                Some(groups.as_slice()),
                0,
                None,
                false,
            )
            .unwrap();
        assert_eq!(cpu.pairs_evaluated, 24);
        assert_eq!(cpu.candidates.len(), 1);
        assert_eq!((cpu.candidates[0].first, cpu.candidates[0].second), (0, 24));

        let gpu = try_scan_residual_pairs_max6_gpu(
            &ctx,
            &bits_flat,
            row_words,
            n_rows,
            &residual,
            n_samples,
            1,
            true,
            &lookup,
            &margins,
            Some(groups.as_slice()),
            0,
            None,
            cpu.pairs_evaluated,
            Some(32),
        )
        .unwrap();
        assert_screen_result_eq(&gpu, &cpu);
    }

    #[test]
    fn garfield_max6_gpu_large_min_cell_does_not_overflow_signed_i32() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };
        let n_samples = 256usize;
        let n_rows = 8usize;
        let row_words = words_for_samples(n_samples);
        let mut rows = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let vals: Vec<bool> = (0..n_samples)
                .map(|s| (s * 17 + r * 13) % 100 < 50)
                .collect();
            rows.push(pack(&vals));
        }
        let bits_flat = rows.concat();
        let residual: Vec<f64> = (0..n_samples)
            .map(|s| ((s * 31 % 89) as f64 - 44.0) * 0.05)
            .collect();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let margins =
            OneCellMargins::build(&bits_flat, row_words, n_rows, &residual, n_samples, &lookup)
                .unwrap();
        let huge_min_cell = 1usize << 31;

        // 1. Scanner-level fast empty return matches CPU.
        let gpu = try_scan_residual_pairs_max6_gpu(
            &ctx,
            &bits_flat,
            row_words,
            n_rows,
            &residual,
            n_samples,
            10,
            true,
            &lookup,
            &margins,
            None,
            huge_min_cell,
            None,
            n_rows * (n_rows - 1) / 2,
            Some(8),
        )
        .unwrap();
        assert_eq!(gpu.pairs_scored, 0);
        assert!(gpu.candidates.is_empty());

        // 2. Direct native kernel call must also reject min_cell = 2^31 without i32 overflow.
        let y_f32: Vec<f32> = residual.iter().map(|&v| v as f32).collect();
        let n1_u32: Vec<u32> = margins.counts.iter().map(|&c| c as u32).collect();
        let y1_f32: Vec<f32> = margins.sums.iter().map(|&s| s as f32).collect();
        let mut out_scores = vec![0.0_f32; n_rows * n_rows];
        ctx.max6_pair_tile_f32(
            &bits_flat,
            &n1_u32,
            &y1_f32,
            None,
            n_rows,
            &bits_flat,
            &n1_u32,
            &y1_f32,
            None,
            n_rows,
            row_words,
            &y_f32,
            n_samples,
            margins.total_y as f32,
            huge_min_cell,
            true,
            true,
            &mut out_scores,
        )
        .unwrap();
        assert!(out_scores.iter().all(|&s| s < 0.0));
    }

    #[test]
    fn garfield_max6_gpu_large_residual_scale_matches_cpu_without_overflow() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };
        // Reproduces the 128-row x 256-sample large-scale residual case where
        // unnormalized FP32 intermediates overflow (~7.68e36 score).
        let n_samples = 256usize;
        let n_rows = 128usize;
        let row_words = words_for_samples(n_samples);
        let mut rows = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let values = (0..n_samples)
                .map(|s| ((s + r * 3) & 1) == 0)
                .collect::<Vec<_>>();
            rows.push(pack(values.as_slice()));
        }
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|s| {
                if (s & 1) == 0 {
                    1.0e18_f64
                } else {
                    -1.0e18_f64
                }
            })
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let margins =
            OneCellMargins::build(&bits_flat, row_words, n_rows, &residual, n_samples, &lookup)
                .unwrap();

        let cpu =
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                &bits_flat,
                None,
                row_words,
                n_rows,
                &residual,
                n_samples,
                1,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins.clone()),
                None,
                0,
                None,
                false,
            )
            .unwrap();
        let gpu = try_scan_residual_pairs_max6_gpu(
            &ctx,
            &bits_flat,
            row_words,
            n_rows,
            &residual,
            n_samples,
            1,
            true,
            &lookup,
            &margins,
            None,
            0,
            None,
            cpu.pairs_evaluated,
            Some(64),
        )
        .unwrap();
        assert_screen_result_eq(&gpu, &cpu);

        // Direct native call with extreme scale (y ~ 1e20 => score ~ 1e42 > f32::MAX)
        // must report the -2.0f arithmetic overflow sentinel rather than -1.0f.
        let extreme_y = (0..n_samples)
            .map(|s| {
                if (s & 1) == 0 {
                    1.0e20_f32
                } else {
                    -1.0e20_f32
                }
            })
            .collect::<Vec<_>>();
        let n1_u32: Vec<u32> = margins.counts[..2].iter().map(|&c| c as u32).collect();
        let y1_f32 = vec![1.28e22_f32, -1.28e22_f32];
        let mut out_scores = vec![0.0_f32; 4];
        ctx.max6_pair_tile_f32(
            &bits_flat[..2 * row_words],
            &n1_u32,
            &y1_f32,
            None,
            2,
            &bits_flat[..2 * row_words],
            &n1_u32,
            &y1_f32,
            None,
            2,
            row_words,
            &extreme_y,
            n_samples,
            0.0_f32,
            0,
            true,
            true,
            &mut out_scores,
        )
        .unwrap();
        assert!(
            !out_scores[1].is_finite() || out_scores[1] < -1.5,
            "expected arithmetic anomaly sentinel for >f32::MAX score, got {}",
            out_scores[1]
        );
    }

    #[test]
    fn garfield_max6_gpu_filtered_multitile_and_progress_match_cpu() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };
        let n_samples = 135usize;
        let n_rows = 48usize;
        let row_words = words_for_samples(n_samples);
        let mut rows = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let values = (0..n_samples)
                .map(|s| (s * 31 + r * 23 + (s / 7) * 11) % 97 < (30 + (r % 37)))
                .collect::<Vec<_>>();
            rows.push(pack(values.as_slice()));
        }
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|s| ((s * 37 % 89) as f64 - 44.0) * 0.04)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let margins =
            OneCellMargins::build(&bits_flat, row_words, n_rows, &residual, n_samples, &lookup)
                .unwrap();
        let groups = (0..n_rows).map(|r| r % 4).collect::<Vec<_>>();

        let cpu =
            scan_residual_pairs_packed_with_mode_and_kernel_with_context_and_groups_threshold(
                &bits_flat,
                None,
                row_words,
                n_rows,
                &residual,
                n_samples,
                8,
                true,
                ResidualProposalMode::Max6,
                ResidualScreenKernel::OneCell,
                &lookup,
                Some(margins.clone()),
                Some(groups.as_slice()),
                5,
                None,
                false,
            )
            .unwrap();

        let mut progress_events = Vec::<(usize, usize)>::new();
        let mut cb = |done: usize, total: usize| -> Result<(), String> {
            progress_events.push((done, total));
            Ok(())
        };
        // tile_m = 12 => 4x4 upper-triangle = 10 tiles, exercising device-side
        // filtered emission on tiles 1..9 after tile 0 seeds admitter.s_admit.
        let gpu = try_scan_residual_pairs_max6_gpu_with_progress(
            &ctx,
            &bits_flat,
            row_words,
            n_rows,
            &residual,
            n_samples,
            8,
            true,
            &lookup,
            &margins,
            Some(groups.as_slice()),
            5,
            None,
            cpu.pairs_evaluated,
            Some(12),
            &mut Some(&mut cb),
        )
        .unwrap();
        assert_screen_result_eq(&gpu, &cpu);
        assert!(
            progress_events.len() >= 2,
            "expected tile progress notifications"
        );
        assert_eq!(
            progress_events.first().copied(),
            Some((0, cpu.pairs_evaluated))
        );
        assert_eq!(
            progress_events.last().copied(),
            Some((cpu.pairs_evaluated, cpu.pairs_evaluated))
        );
        assert!(
            progress_events[..progress_events.len() - 1]
                .iter()
                .all(|&(done, total)| done < total && total == cpu.pairs_evaluated),
            "grouped tile progress must not hit 100% prematurely: {progress_events:?}"
        );
    }

    #[test]
    fn garfield_max6_gpu_block_sparse_batch_matches_cpu() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };
        // Narrow-band overlapping sliding windows (8 windows x 36 rows, stride 20)
        // exercising 16x16 Block-Sparse GPU batch evaluation + parallel per-unit reduction.
        let n_samples = 135usize;
        let n_total_rows = 176usize;
        let row_words = words_for_samples(n_samples);
        let mut rows = Vec::with_capacity(n_total_rows);
        for r in 0..n_total_rows {
            let values = (0..n_samples)
                .map(|s| (s * 29 + r * 17 + (s / 5) * 13) % 101 < (34 + (r % 33)))
                .collect::<Vec<_>>();
            rows.push(pack(values.as_slice()));
        }
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|s| ((s * 43 % 97) as f64 - 48.0) * 0.04)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let all_rows = (0..n_total_rows).collect::<Vec<_>>();
        let margin_table = OneCellMarginTable::build_for_rows(
            &bits_flat, row_words, &all_rows, &residual, n_samples, &lookup,
        )
        .unwrap();

        let unit_rows: Vec<Vec<usize>> = (0..8usize)
            .map(|w| (w * 20..w * 20 + 36).collect())
            .collect();
        let group_vecs: Vec<Vec<usize>> = (0..8usize)
            .map(|w| (0..36usize).map(|i| (i + w) % 3).collect())
            .collect();
        let units: Vec<ResidualScreenBatchUnit<'_>> = (0..8usize)
            .map(|w| ResidualScreenBatchUnit {
                selected_global_rows: unit_rows[w].as_slice(),
                pair_groups: if w % 2 == 0 {
                    Some(group_vecs[w].as_slice())
                } else {
                    None
                },
            })
            .collect();

        let cpu = scan_residual_pairs_packed_max6_batch(
            &bits_flat,
            row_words,
            &units,
            &residual,
            n_samples,
            10,
            4,
            &lookup,
            &margin_table,
            false,
        )
        .unwrap();

        let margins = margin_table.select(&all_rows).unwrap();
        let margin_slots_by_unit = unit_rows.clone();
        let pairs_evaluated_by_unit: Vec<usize> = units
            .iter()
            .map(residual_batch_unit_pairs_evaluated)
            .collect();
        let gpu = try_scan_residual_pairs_max6_batch_gpu(
            &ctx,
            &bits_flat,
            row_words,
            &units,
            &all_rows,
            &margins,
            &margin_slots_by_unit,
            &pairs_evaluated_by_unit,
            &residual,
            n_samples,
            10,
            4,
            &lookup,
            0.0,
            all_rows.len(),
            units.iter().map(|u| u.selected_global_rows.len()).sum(),
            None,
        )
        .unwrap();
        assert_eq!(gpu.pairs_scored_unique, cpu.pairs_scored_unique);
        assert_eq!(gpu.score_offers, cpu.score_offers);
        assert_eq!(gpu.units.len(), cpu.units.len());
        for (g, c) in gpu.units.iter().zip(cpu.units.iter()) {
            assert_screen_result_eq(g, c);
        }
    }

    #[test]
    fn garfield_max6_gpu_block_sparse_reduce_summary_and_ties_match_cpu() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };
        if !ctx.max6_supports_block_sparse() {
            return;
        }
        // Include duplicate marker rows inside the same 16x16 block to force exact
        // score ties (max2_score == max1_score), plus unaligned boundary blocks
        // and top_k = 1 vs top_k = 10 parity against CPU.
        let n_samples = 135usize;
        let n_total_rows = 68usize;
        let row_words = words_for_samples(n_samples);
        let mut rows = Vec::with_capacity(n_total_rows);
        for r in 0..n_total_rows {
            let src = if (4..=7).contains(&r) { 4 } else { r };
            let values = (0..n_samples)
                .map(|s| (s * 23 + src * 19 + (s / 6) * 11) % 97 < (32 + (src % 31)))
                .collect::<Vec<_>>();
            rows.push(pack(values.as_slice()));
        }
        let bits_flat = rows.concat();
        let residual = (0..n_samples)
            .map(|s| ((s * 41 % 89) as f64 - 44.0) * 0.05)
            .collect::<Vec<_>>();
        let lookup = PackedYSumLookup::build(&residual, n_samples).unwrap();
        let all_rows = (0..n_total_rows).collect::<Vec<_>>();
        let margin_table = OneCellMarginTable::build_for_rows(
            &bits_flat, row_words, &all_rows, &residual, n_samples, &lookup,
        )
        .unwrap();
        let margins = margin_table.select(&all_rows).unwrap();

        // 1) Direct kernel verification: max6_pair_blocks_reduce_f32 vs max6_pair_blocks_f32.
        let y_scale = garfield_max6_residual_scale(&residual, n_samples).unwrap();
        let y_f32: Vec<f32> = residual.iter().map(|&v| (v / y_scale) as f32).collect();
        let n1_u32: Vec<u32> = margins.counts.iter().map(|&c| c as u32).collect();
        let y1_f32: Vec<f32> = margins.sums.iter().map(|&s| (s / y_scale) as f32).collect();
        let total_y_f32 = (margins.total_y / y_scale) as f32;
        let block_list = vec![0u32, 0u32, 0u32, 1u32, 1u32, 1u32, 0u32, 4u32, 4u32, 4u32];
        let num_blocks = block_list.len() / 2;
        let mut dense_scores = vec![0.0_f32; num_blocks * 256];
        let mut summaries = vec![Max6BlockSummary::default(); num_blocks];
        ctx.max6_pair_blocks_f32(
            &bits_flat,
            &n1_u32,
            &y1_f32,
            n_total_rows,
            row_words,
            &y_f32,
            n_samples,
            total_y_f32,
            4,
            true,
            &block_list,
            num_blocks,
            &mut dense_scores,
        )
        .unwrap();
        ctx.max6_pair_blocks_reduce_f32(
            &bits_flat,
            &n1_u32,
            &y1_f32,
            n_total_rows,
            row_words,
            &y_f32,
            n_samples,
            total_y_f32,
            4,
            true,
            &block_list,
            num_blocks,
            &mut summaries,
        )
        .unwrap();
        for blk in 0..num_blocks {
            let s = &summaries[blk];
            assert_eq!(s.anomaly, 0);
            let mut valid_scores = Vec::<(f32, u16)>::new();
            let mut expected_rows = [0u16; 16];
            for li in 0..16usize {
                for lj in 0..16usize {
                    let v = dense_scores[blk * 256 + li * 16 + lj];
                    if v >= 0.0 && v.is_finite() {
                        expected_rows[li] |= 1u16 << lj;
                        valid_scores.push((v, ((li as u16) << 4) | (lj as u16)));
                    }
                }
            }
            assert_eq!(s.valid_rows, expected_rows, "blk={blk} valid_rows mismatch");
            assert_eq!(
                s.scored_count as usize,
                valid_scores.len(),
                "blk={blk} count mismatch"
            );
            valid_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
            if let Some(&(best1, _)) = valid_scores.first() {
                assert_eq!(
                    s.max1_score.to_bits(),
                    best1.to_bits(),
                    "blk={blk} max1 mismatch"
                );
                let cell_score = dense_scores[blk * 256 + s.max1_cell as usize];
                assert_eq!(
                    cell_score.to_bits(),
                    best1.to_bits(),
                    "blk={blk} max1_cell mismatch"
                );
            } else {
                assert_eq!(s.max1_cell, u16::MAX);
                assert!(s.max1_score < 0.0);
            }
            if let Some(&(best2, _)) = valid_scores.get(1) {
                assert_eq!(
                    s.max2_score.to_bits(),
                    best2.to_bits(),
                    "blk={blk} max2 mismatch"
                );
            } else {
                assert!(s.max2_score < 0.0);
            }
        }

        // 2) Full batch parity with top_k = 1 and top_k = 10 on overlapping windows + ties.
        let unit_rows: Vec<Vec<usize>> = vec![
            (0..38).collect(),
            (3..45).collect(),
            (12..54).collect(),
            (20..68).collect(),
        ];
        let groups_u1: Vec<usize> = (0..42usize).map(|i| i % 3).collect();
        let units: Vec<ResidualScreenBatchUnit<'_>> = vec![
            ResidualScreenBatchUnit {
                selected_global_rows: unit_rows[0].as_slice(),
                pair_groups: None,
            },
            ResidualScreenBatchUnit {
                selected_global_rows: unit_rows[1].as_slice(),
                pair_groups: Some(groups_u1.as_slice()),
            },
            ResidualScreenBatchUnit {
                selected_global_rows: unit_rows[2].as_slice(),
                pair_groups: None,
            },
            ResidualScreenBatchUnit {
                selected_global_rows: unit_rows[3].as_slice(),
                pair_groups: None,
            },
        ];
        let pairs_evaluated_by_unit: Vec<usize> = units
            .iter()
            .map(residual_batch_unit_pairs_evaluated)
            .collect();
        for top_k in [1usize, 10usize] {
            let cpu = scan_residual_pairs_packed_max6_batch(
                &bits_flat,
                row_words,
                &units,
                &residual,
                n_samples,
                top_k,
                4,
                &lookup,
                &margin_table,
                false,
            )
            .unwrap();
            let gpu = try_scan_residual_pairs_max6_batch_gpu(
                &ctx,
                &bits_flat,
                row_words,
                &units,
                &all_rows,
                &margins,
                &unit_rows,
                &pairs_evaluated_by_unit,
                &residual,
                n_samples,
                top_k,
                4,
                &lookup,
                0.0,
                all_rows.len(),
                units.iter().map(|u| u.selected_global_rows.len()).sum(),
                None,
            )
            .unwrap();
            assert_eq!(
                gpu.pairs_scored_unique, cpu.pairs_scored_unique,
                "top_k={top_k}"
            );
            assert_eq!(gpu.score_offers, cpu.score_offers, "top_k={top_k}");
            for (g, c) in gpu.units.iter().zip(cpu.units.iter()) {
                assert_screen_result_eq(g, c);
            }
        }
    }
}
