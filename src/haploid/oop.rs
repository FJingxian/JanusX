//! ARG-inspired *de novo* out-of-panel (OOP) ancestral haplotype discovery.
//!
//! Given Pass-1 Viterbi `DivergentSegment` tracts on a chromosome, this module:
//!   1. Collects target haplotypes covered (>= 80%) by `DivergentSegment`s in each
//!      physical window (`oop_window_bp`, default 1 Mb).
//!   2. Samples up to 256 evenly spaced anchor markers per window into `[u64; 4]`
//!      bit-vectors for hardware-POPCNT pairwise mismatch calculation.
//!   3. Runs greedy high-degree exemplar clustering (`tau = oop_max_mismatch_rate`)
//!      followed by intra-window consensus merging (`oop_merge_mismatch_rate`) to
//!      unify fragmented sub-clusters of the same out-of-panel ancestor.
//!   4. Filters clusters to genuine out-of-panel ancestors (`size >= oop_min_cluster_size`,
//!      sufficient comparable anchors against at least one known founder, AND
//!      `min_dist_to_known_founders >= oop_min_founder_dist`), preventing known
//!      founders or uncomparable regions from being accepted.
//!   5. Stitches clusters across adjacent windows into distinct ARG lineages via
//!      member Jaccard continuity (`>= oop_min_jaccard`) and packs lineages into
//!      `<= oop_max_tracks` output track slots (`OOP_1..OOP_M`). Reusing a track
//!      slot for an unrelated lineage ALWAYS creates a separate Viterbi DP state
//!      so slot reuse never inherits continuity or merges distinct ancestries.
//!   6. Synthesizes full-resolution majority-vote consensus haplotypes per lineage
//!      across all chromosome markers in parallel and returns an `OopScope` recording
//!      exact active physical intervals per lineage state so Pass-2 Viterbi DP splits
//!      steps at scope boundaries and strictly forbids entering, holding, bridging,
//!      or exporting an OOP state outside its defined physical intervals.

use super::phasing::SampleHaplotypeLayout;
use super::types::{BitHaplotypeMatrix, DivergentSegment, HaploidIbdConfig};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_ANCHORS_PER_WIN: usize = 256;
const ANCHOR_WORDS: usize = MAX_ANCHORS_PER_WIN / 64; // 4 x u64 = 256 bits
const MIN_SNPS_PER_WIN: usize = 20;
const MIN_COMP_ANCHORS: u32 = 15;
const COV_FRAC_REQ: f64 = 0.80;

#[inline]
fn is_cancelled(cancelled: Option<&AtomicBool>) -> bool {
    cancelled
        .map(|flag| flag.load(Ordering::Relaxed))
        .unwrap_or(false)
}

/// Scoped local out-of-panel lineage metadata passed into Pass-2 Viterbi decoding.
///
/// Each ARG-stitched lineage gets its own independent haplotype column
/// (`start_hap_col + state_idx`) and its own active physical intervals, even when
/// multiple non-continuing lineages share the same output `OOP_k` track slot.
#[derive(Debug, Clone)]
pub struct OopScope {
    /// First reference sample index belonging to *de novo* OOP tracks (`n_known_ref_samples`).
    pub start_sample_idx: u32,
    /// First reference haplotype column index belonging to *de novo* OOP states (`n_known_ref_haps`).
    pub start_hap_col: usize,
    /// For each OOP lineage state `s` (`0..n_oop_states`), sorted, merged, non-overlapping
    /// inclusive physical intervals `(start_bp, end_bp)` where state `s` is defined.
    pub state_active_bp_ranges: Vec<Vec<(u64, u64)>>,
}

impl OopScope {
    /// Returns the OOP lineage state index (`0..n_oop_states`) for `ref_col`, or `None`
    /// if `ref_col` belongs to a known reference founder.
    #[inline]
    pub fn oop_state_for_col(&self, ref_col: usize) -> Option<usize> {
        if ref_col >= self.start_hap_col {
            let idx = ref_col - self.start_hap_col;
            if idx < self.state_active_bp_ranges.len() {
                return Some(idx);
            }
        }
        None
    }

    /// Returns true if the step physical interval `[step_start_bp, step_end_bp]` is
    /// strictly contained inside a single active interval of OOP lineage state `oop_state_idx`.
    #[inline]
    pub fn is_step_active(
        &self,
        oop_state_idx: usize,
        step_start_bp: u64,
        step_end_bp: u64,
    ) -> bool {
        self.active_interval_containing(oop_state_idx, step_start_bp, step_end_bp)
            .is_some()
    }

    /// Returns the index into `state_active_bp_ranges[oop_state_idx]` of the active
    /// inclusive interval that strictly contains `[start_bp, end_bp]`, or `None`.
    #[inline]
    pub fn active_interval_index(
        &self,
        oop_state_idx: usize,
        start_bp: u64,
        end_bp: u64,
    ) -> Option<usize> {
        let ranges = self.state_active_bp_ranges.get(oop_state_idx)?;
        if ranges.is_empty() || end_bp < start_bp {
            return None;
        }
        let idx = ranges.partition_point(|&(_, end)| end < start_bp);
        if idx < ranges.len() && ranges[idx].0 <= start_bp && end_bp <= ranges[idx].1 {
            Some(idx)
        } else {
            None
        }
    }

    /// Returns the active inclusive interval `(win_start_bp, win_end_bp)` that strictly
    /// contains `[start_bp, end_bp]` for `oop_state_idx`, or `None`.
    #[inline]
    pub fn active_interval_containing(
        &self,
        oop_state_idx: usize,
        start_bp: u64,
        end_bp: u64,
    ) -> Option<(u64, u64)> {
        let idx = self.active_interval_index(oop_state_idx, start_bp, end_bp)?;
        Some(self.state_active_bp_ranges[oop_state_idx][idx])
    }

    /// Collect all sorted, deduplicated physical boundary positions (`start_bp` and
    /// `end_bp + 1`) across all OOP lineage states so Viterbi genetic steps can be
    /// split cleanly at every scope edge before DP decoding.
    pub fn all_boundary_bps(&self) -> Vec<u64> {
        let mut pts: Vec<u64> = Vec::new();
        for ranges in &self.state_active_bp_ranges {
            for &(s, e) in ranges {
                pts.push(s);
                pts.push(e.saturating_add(1));
            }
        }
        pts.sort_unstable();
        pts.dedup();
        pts
    }
}

/// Diagnostic metadata for one reconstructed `(track, window)` OOP block.
#[derive(Debug, Clone)]
pub struct OopTrackWindowRecord {
    pub chrom: String,
    pub track_idx: usize,
    pub start_bp: u64,
    pub end_bp: u64,
    pub n_members: usize,
    pub min_founder_dist: f64,
    pub nearest_founder_sample: Option<u32>,
}

/// Result of chromosome-level *de novo* OOP discovery.
pub struct DiscoveredOopPanel {
    pub augmented_matrix: BitHaplotypeMatrix,
    pub augmented_ref_layout: SampleHaplotypeLayout,
    pub scope: OopScope,
    pub n_oop_tracks: usize,
    pub records: Vec<OopTrackWindowRecord>,
}

#[derive(Clone, Copy, Default)]
struct AnchorBits {
    valid: [u64; ANCHOR_WORDS],
    alt: [u64; ANCHOR_WORDS],
}

impl AnchorBits {
    #[inline]
    fn valid_count(&self) -> u32 {
        self.valid.iter().map(|w| w.count_ones()).sum()
    }

    #[inline]
    fn pair_mismatch(&self, other: &Self) -> (u32, u32) {
        let mut comp = 0u32;
        let mut mis = 0u32;
        for w in 0..ANCHOR_WORDS {
            let both = self.valid[w] & other.valid[w];
            comp += both.count_ones();
            mis += ((self.alt[w] ^ other.alt[w]) & both).count_ones();
        }
        (mis, comp)
    }
}

#[derive(Clone)]
struct WindowCluster {
    /// Target local haplotype indices (`0..n_target_haps`).
    members: Vec<usize>,
    min_founder_dist: f64,
    nearest_founder_sample: Option<u32>,
}

struct OopLineage {
    slot: usize,
    windows: Vec<(usize, WindowCluster)>,
}

fn extract_anchor_bits(
    joint_matrix: &BitHaplotypeMatrix,
    anchors: &[usize],
    hap_col: usize,
) -> AnchorBits {
    let mut bits = AnchorBits::default();
    let word_col = hap_col >> 6;
    let shift_col = hap_col & 63;
    let stride = joint_matrix.words_per_marker;
    for (a_idx, &m) in anchors.iter().enumerate() {
        let base = m * stride + word_col;
        let miss = (joint_matrix.missing_bits[base] >> shift_col) & 1;
        if miss == 0 {
            let aw = a_idx >> 6;
            let amask = 1u64 << (a_idx & 63);
            bits.valid[aw] |= amask;
            let al = (joint_matrix.allele_bits[base] >> shift_col) & 1;
            if al != 0 {
                bits.alt[aw] |= amask;
            }
        }
    }
    bits
}

#[inline]
fn consensus_min_depth(n_members: usize) -> usize {
    (n_members / 3).max(if n_members >= 3 { 3 } else { 2 })
}

fn build_anchor_consensus(
    member_bits: &[AnchorBits],
    n_anchors: usize,
    min_depth: usize,
) -> AnchorBits {
    let mut cons = AnchorBits::default();
    let req_depth = min_depth.max(2);
    for a_idx in 0..n_anchors {
        let aw = a_idx >> 6;
        let amask = 1u64 << (a_idx & 63);
        let mut n_v = 0usize;
        let mut n_a = 0usize;
        for b in member_bits {
            if (b.valid[aw] & amask) != 0 {
                n_v += 1;
                if (b.alt[aw] & amask) != 0 {
                    n_a += 1;
                }
            }
        }
        if n_v >= req_depth {
            if n_a * 5 >= n_v * 4 {
                cons.valid[aw] |= amask;
                cons.alt[aw] |= amask;
            } else if (n_v - n_a) * 5 >= n_v * 4 {
                cons.valid[aw] |= amask;
            }
        }
    }
    cons
}

/// Iteratively rebuild the anchor consensus (using the exact same depth rule as Pass-2
/// track synthesis) and filter members until both the member set and consensus stabilize.
fn stabilize_cluster_consensus(
    mut members: Vec<usize>,
    hap_bits: &[AnchorBits],
    n_anchors: usize,
    min_comp: u32,
    max_mismatch_rate: f64,
    min_size: usize,
) -> Option<(Vec<usize>, AnchorBits)> {
    loop {
        if members.len() < min_size {
            return None;
        }
        let bits: Vec<AnchorBits> = members.iter().map(|&k| hap_bits[k]).collect();
        let cons = build_anchor_consensus(&bits, n_anchors, consensus_min_depth(members.len()));
        if cons.valid_count() < min_comp {
            return None;
        }
        let kept: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&k| {
                let (nm, nc) = hap_bits[k].pair_mismatch(&cons);
                nc >= min_comp && (nm as f64 / nc as f64) <= max_mismatch_rate
            })
            .collect();
        if kept.len() < min_size {
            return None;
        }
        if kept.len() == members.len() {
            return Some((members, cons));
        }
        members = kept;
    }
}

#[allow(clippy::too_many_arguments)]
fn cluster_window_oop_haps(
    oop_haps: &[usize],
    anchors: &[usize],
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    n_known_ref_haps: usize,
    tau: f64,
    merge_tau: f64,
    min_cluster_size: usize,
    min_founder_dist: f64,
) -> Vec<WindowCluster> {
    let n_anchors = anchors.len();
    let min_comp = MIN_COMP_ANCHORS
        .min((n_anchors as u32).saturating_mul(2) / 3)
        .max(8);

    // Filter target haplotypes with enough observed anchor sites in this window.
    let mut valid_haps: Vec<usize> = Vec::with_capacity(oop_haps.len());
    let mut hap_bits: Vec<AnchorBits> = Vec::with_capacity(oop_haps.len());
    for &tgt_local_h in oop_haps {
        let bits = extract_anchor_bits(joint_matrix, anchors, n_known_ref_haps + tgt_local_h);
        if bits.valid_count() >= min_comp {
            valid_haps.push(tgt_local_h);
            hap_bits.push(bits);
        }
    }
    let n = valid_haps.len();
    if n < min_cluster_size {
        return Vec::new();
    }

    // Pairwise adjacency graph under mismatch rate <= tau.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let bi = &hap_bits[i];
        for j in (i + 1)..n {
            let (nm, nc) = bi.pair_mismatch(&hap_bits[j]);
            if nc >= min_comp && (nm as f64 / nc as f64) <= tau {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }

    // Greedy high-degree exemplar clustering with consensus verification.
    let mut assigned = vec![false; n];
    let mut remaining = n;
    let mut raw_clusters: Vec<(Vec<usize>, AnchorBits)> = Vec::new();
    let min_seed_size = min_cluster_size.min(3).max(2);

    while remaining >= min_seed_size {
        let mut best_i = usize::MAX;
        let mut best_deg = 0usize;
        for i in 0..n {
            if assigned[i] {
                continue;
            }
            let deg = adj[i].iter().filter(|&&j| !assigned[j]).count();
            if deg > best_deg {
                best_deg = deg;
                best_i = i;
            }
        }
        if best_i == usize::MAX || best_deg + 1 < min_seed_size {
            break;
        }

        let mut cand_idx: Vec<usize> = Vec::with_capacity(best_deg + 1);
        cand_idx.push(best_i);
        for &j in &adj[best_i] {
            if !assigned[j] {
                cand_idx.push(j);
            }
        }

        let Some((verified_kept, cons)) = stabilize_cluster_consensus(
            cand_idx,
            &hap_bits,
            n_anchors,
            min_comp,
            tau,
            min_seed_size,
        ) else {
            // Never fall back to unverified candidates; retire only the exemplar so
            // remaining neighbors can still form valid clusters.
            assigned[best_i] = true;
            remaining -= 1;
            continue;
        };
        for &k in &verified_kept {
            if !assigned[k] {
                assigned[k] = true;
                remaining -= 1;
            }
        }
        raw_clusters.push((verified_kept, cons));
    }

    if raw_clusters.is_empty() {
        return Vec::new();
    }

    // Intra-window consensus merging: unify fragmented sub-clusters of the same OOP ancestor.
    raw_clusters.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    let mut merged: Vec<(Vec<usize>, AnchorBits)> = Vec::new();
    for (c_idx, c_cons) in raw_clusters {
        let mut attached = false;
        for (m_idx, m_cons) in &mut merged {
            let (nm, nc) = c_cons.pair_mismatch(m_cons);
            if nc >= min_comp && (nm as f64 / nc as f64) <= merge_tau {
                m_idx.extend_from_slice(&c_idx);
                m_idx.sort_unstable();
                m_idx.dedup();
                let mbits: Vec<AnchorBits> = m_idx.iter().map(|&k| hap_bits[k]).collect();
                *m_cons =
                    build_anchor_consensus(&mbits, n_anchors, consensus_min_depth(m_idx.len()));
                attached = true;
                break;
            }
        }
        if !attached {
            merged.push((c_idx, c_cons));
        }
    }

    // Precompute known reference founder anchor bit-vectors once for this window.
    let ref_bits: Vec<AnchorBits> = (0..n_known_ref_haps)
        .map(|rh| extract_anchor_bits(joint_matrix, anchors, rh))
        .collect();

    let mut true_clusters: Vec<WindowCluster> = Vec::new();
    for (m_idx, _m_cons) in merged {
        // Stabilize members and consensus together using the exact Pass-2 depth rule
        // before evaluating distance against known founders.
        let Some((m_idx, m_cons)) = stabilize_cluster_consensus(
            m_idx,
            &hap_bits,
            n_anchors,
            min_comp,
            merge_tau,
            min_cluster_size,
        ) else {
            continue;
        };

        let cons_valid = m_cons.valid_count().max(min_comp) as f64;
        let mut min_dist = f64::INFINITY;
        let mut nearest_sample: Option<u32> = None;
        let mut has_comparable_founder = false;
        for (rh, rbits) in ref_bits.iter().enumerate() {
            let (nm, nc) = m_cons.pair_mismatch(rbits);
            if nc >= min_comp {
                has_comparable_founder = true;
            }
            // Evaluate every known founder on the same window-wide distance lower bound
            // (`nm / cons_valid`, treating unobserved founder sites optimistically as
            // matches). This eliminates any threshold discontinuity at `nc == min_comp`
            // and guarantees every known founder is ruled out across the full window.
            let lb = nm as f64 / cons_valid;
            if nearest_sample.is_none() || lb < min_dist {
                min_dist = lb;
                nearest_sample = Some(ref_layout.hap_to_sample[rh].0);
            }
        }
        // Require at least one comparable known founder and a window-wide distance
        // lower bound >= min_founder_dist against every known founder.
        if has_comparable_founder && nearest_sample.is_some() && min_dist >= min_founder_dist {
            let mut members: Vec<usize> = m_idx.into_iter().map(|k| valid_haps[k]).collect();
            members.sort_unstable();
            members.dedup();
            true_clusters.push(WindowCluster {
                members,
                min_founder_dist: min_dist,
                nearest_founder_sample: nearest_sample,
            });
        }
    }
    true_clusters.sort_by(|a, b| {
        b.members
            .len()
            .cmp(&a.members.len())
            .then_with(|| b.min_founder_dist.total_cmp(&a.min_founder_dist))
    });
    true_clusters
}

/// Discover *de novo* out-of-panel ancestral haplotypes on one chromosome from Pass-1
/// `DivergentSegment` tracts and synthesize an augmented `BitHaplotypeMatrix` + `OopScope`.
///
/// Returns `Ok(None)` when no genuine OOP clusters survive filtering on this chromosome.
#[allow(clippy::too_many_arguments)]
pub fn discover_chromosome_oop_panel(
    joint_matrix: &BitHaplotypeMatrix,
    ref_layout: &SampleHaplotypeLayout,
    target_layout: &SampleHaplotypeLayout,
    chrom_name: &str,
    positions_bp: &[u64],
    divergent_segments: &[DivergentSegment],
    config: &HaploidIbdConfig,
    cancelled: Option<&AtomicBool>,
) -> Result<Option<DiscoveredOopPanel>, String> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    let n_markers = joint_matrix.n_markers;
    let n_known_ref_haps = ref_layout.total_haps;
    let n_target_haps = target_layout.total_haps;
    if n_markers < MIN_SNPS_PER_WIN
        || n_known_ref_haps == 0
        || n_target_haps < config.oop_min_cluster_size
        || divergent_segments.is_empty()
        || config.oop_max_tracks == 0
    {
        return Ok(None);
    }

    let win_bp = config.oop_window_bp.max(100_000);
    let max_bp = positions_bp.last().copied().unwrap_or(0);
    let n_windows = (max_bp / win_bp) as usize + 1;

    // Map (target_sample, hap) -> tgt_local_h.
    let mut hap_lookup: HashMap<(u32, u8), usize> = HashMap::with_capacity(n_target_haps);
    for (h_idx, &(s, h)) in target_layout.hap_to_sample.iter().enumerate() {
        hap_lookup.insert((s, h), h_idx);
    }

    // Accumulate divergent bp per (tgt_local_h, window).
    let mut hap_win_bp: Vec<HashMap<usize, u64>> = vec![HashMap::new(); n_target_haps];
    for seg in divergent_segments {
        let Some(&h_idx) = hap_lookup.get(&(seg.target_sample, seg.hap)) else {
            continue;
        };
        if seg.end_bp < seg.start_bp {
            continue;
        }
        let w0 = (seg.start_bp / win_bp) as usize;
        let w1 = ((seg.end_bp / win_bp) as usize).min(n_windows - 1);
        for w in w0..=w1 {
            let ws = w as u64 * win_bp;
            let we = if w + 1 == n_windows {
                max_bp.min(ws + win_bp - 1)
            } else {
                ws + win_bp - 1
            };
            if seg.end_bp < ws || seg.start_bp > we {
                continue;
            }
            let ov = seg.end_bp.min(we).saturating_sub(seg.start_bp.max(ws)) + 1;
            if ov > 0 {
                *hap_win_bp[h_idx].entry(w).or_insert(0) += ov;
            }
        }
    }

    let full_req_bp = (win_bp as f64 * COV_FRAC_REQ).round() as u64;
    let last_win_start = ((n_windows - 1) as u64).saturating_mul(win_bp);
    let last_eff_bp = max_bp
        .saturating_sub(last_win_start)
        .saturating_add(1)
        .min(win_bp);
    let last_req_bp = ((last_eff_bp as f64) * COV_FRAC_REQ).round().max(1.0) as u64;
    let mut oop_haps_by_win: Vec<Vec<usize>> = vec![Vec::new(); n_windows];
    for (h_idx, wmap) in hap_win_bp.into_iter().enumerate() {
        for (w, bp) in wmap {
            let req_bp = if w + 1 == n_windows {
                last_req_bp
            } else {
                full_req_bp
            };
            if bp >= req_bp {
                oop_haps_by_win[w].push(h_idx);
            }
        }
    }
    for haps in &mut oop_haps_by_win {
        haps.sort_unstable();
        haps.dedup();
    }

    // Precompute marker range [m_lo, m_hi) per window.
    let mut win_marker_ranges: Vec<(usize, usize)> = vec![(0, 0); n_windows];
    let mut cursor = 0usize;
    for w in 0..n_windows {
        let hi_bp = (w as u64 + 1).saturating_mul(win_bp);
        let start = cursor;
        while cursor < n_markers && positions_bp[cursor] < hi_bp {
            cursor += 1;
        }
        win_marker_ranges[w] = (start, cursor);
    }

    // Parallel per-window clustering & TrueOOP filtering.
    let min_cluster_size = config.oop_min_cluster_size.max(2);
    let tau = config.oop_max_mismatch_rate.clamp(0.001, 0.25);
    let merge_tau = config.oop_merge_mismatch_rate.clamp(tau, 0.25);
    let min_founder_dist = config.oop_min_founder_dist.clamp(0.0, 0.5);

    let per_win_clusters: Result<Vec<Vec<WindowCluster>>, String> = (0..n_windows)
        .into_par_iter()
        .map(|w| {
            if is_cancelled(cancelled) {
                return Err("Interrupted".to_owned());
            }
            let (m_lo, m_hi) = win_marker_ranges[w];
            let n_win_snps = m_hi.saturating_sub(m_lo);
            if n_win_snps < MIN_SNPS_PER_WIN || oop_haps_by_win[w].len() < min_cluster_size {
                return Ok(Vec::new());
            }
            // Evenly sample up to 256 anchor markers across [m_lo, m_hi).
            let anchors: Vec<usize> = if n_win_snps <= MAX_ANCHORS_PER_WIN {
                (m_lo..m_hi).collect()
            } else {
                (0..MAX_ANCHORS_PER_WIN)
                    .map(|i| m_lo + (i * (n_win_snps - 1)) / (MAX_ANCHORS_PER_WIN - 1))
                    .collect()
            };
            Ok(cluster_window_oop_haps(
                &oop_haps_by_win[w],
                &anchors,
                joint_matrix,
                ref_layout,
                n_known_ref_haps,
                tau,
                merge_tau,
                min_cluster_size,
                min_founder_dist,
            ))
        })
        .collect();
    let per_win_clusters = per_win_clusters?;

    // ARG continuity-first lineage stitching & slot packing into <= max_tracks slots.
    // Crucially, output track slots (`OOP_1..OOP_M`) and ancestral lineage states are
    // separated:
    //   - Pass 1 extends an existing lineage only when Jaccard >= min_jaccard across
    //     recent windows (`w - last_win <= 2`).
    //   - Pass 2 allocates a NEW lineage state (preferring unused slots first, then
    //     longest-idle slots) so reusing a slot for an unrelated cluster NEVER inherits
    //     continuity from the previous lineage in that slot.
    let max_tracks = config.oop_max_tracks.clamp(1, 64);
    let min_jaccard = config.oop_min_jaccard.clamp(0.0, 1.0);
    let mut lineages: Vec<OopLineage> = Vec::new();
    let mut slot_active_lineage: Vec<Option<usize>> = vec![None; max_tracks];
    let mut last_win: Vec<i64> = vec![-10; max_tracks];
    let mut last_members: Vec<HashSet<usize>> = vec![HashSet::new(); max_tracks];

    for (w, true_clusts) in per_win_clusters.into_iter().enumerate() {
        if true_clusts.is_empty() {
            continue;
        }
        let mut used_slots = vec![false; max_tracks];
        let mut assigned_ci = vec![false; true_clusts.len()];

        // Pass 1: greedy best-Jaccard continuation from recent windows (w-1 or w-2).
        let mut pairs: Vec<(f64, usize, usize, usize)> = Vec::new();
        for (ci, c) in true_clusts.iter().enumerate() {
            let c_len = c.members.len();
            for k in 0..max_tracks {
                if slot_active_lineage[k].is_some()
                    && (w as i64 - last_win[k]) <= 2
                    && !last_members[k].is_empty()
                {
                    let inter = c
                        .members
                        .iter()
                        .filter(|m| last_members[k].contains(m))
                        .count();
                    if inter > 0 {
                        let union = c_len + last_members[k].len() - inter;
                        let jac = inter as f64 / union.max(1) as f64;
                        if jac >= min_jaccard {
                            pairs.push((jac, c_len, ci, k));
                        }
                    }
                }
            }
        }
        pairs.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        for (_, _, ci, k) in pairs {
            if assigned_ci[ci] || used_slots[k] {
                continue;
            }
            let Some(lin_idx) = slot_active_lineage[k] else {
                continue;
            };
            let c = true_clusts[ci].clone();
            last_win[k] = w as i64;
            last_members[k] = c.members.iter().copied().collect();
            lineages[lin_idx].windows.push((w, c));
            used_slots[k] = true;
            assigned_ci[ci] = true;
        }

        // Pass 2: assign remaining TrueOOP clusters as brand-new ancestral lineage states
        // (prefer unused slots first, then longest-idle slots).
        for (ci, c) in true_clusts.into_iter().enumerate() {
            if assigned_ci[ci] {
                continue;
            }
            let unused_slot = (0..max_tracks).find(|&k| !used_slots[k] && last_win[k] < 0);
            let chosen = unused_slot.or_else(|| {
                (0..max_tracks)
                    .filter(|&k| !used_slots[k])
                    .min_by_key(|&k| (last_win[k], k))
            });
            let Some(k) = chosen else {
                break;
            };
            let new_lin_idx = lineages.len();
            last_win[k] = w as i64;
            last_members[k] = c.members.iter().copied().collect();
            lineages.push(OopLineage {
                slot: k,
                windows: vec![(w, c)],
            });
            slot_active_lineage[k] = Some(new_lin_idx);
            used_slots[k] = true;
        }
    }

    if lineages.is_empty() {
        return Ok(None);
    }

    // Compact used track slots to contiguous `0..n_oop_slots`.
    let mut slot_remap: Vec<Option<usize>> = vec![None; max_tracks];
    let mut n_oop_slots = 0usize;
    for lin in &mut lineages {
        let mapped = match slot_remap[lin.slot] {
            Some(s) => s,
            None => {
                let s = n_oop_slots;
                n_oop_slots += 1;
                slot_remap[lin.slot] = Some(s);
                s
            }
        };
        lin.slot = mapped;
    }
    let n_oop_states = lineages.len();

    // Build merged active physical intervals per lineage state & diagnostic records per (slot, window).
    let mut state_active_bp_ranges: Vec<Vec<(u64, u64)>> = Vec::with_capacity(n_oop_states);
    let mut records: Vec<OopTrackWindowRecord> = Vec::new();
    let mut win_synth: Vec<Vec<(usize, Vec<usize>, usize)>> = vec![Vec::new(); n_windows];

    for (state_idx, lin) in lineages.iter().enumerate() {
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        for &(w, ref c) in &lin.windows {
            let ws = w as u64 * win_bp;
            let we = if w + 1 == n_windows {
                max_bp.min(ws + win_bp - 1)
            } else {
                ws + win_bp - 1
            };
            records.push(OopTrackWindowRecord {
                chrom: chrom_name.to_owned(),
                track_idx: lin.slot,
                start_bp: ws,
                end_bp: we,
                n_members: c.members.len(),
                min_founder_dist: c.min_founder_dist,
                nearest_founder_sample: c.nearest_founder_sample,
            });
            if let Some(last) = ranges.last_mut() {
                if ws <= last.1.saturating_add(1) {
                    last.1 = we.max(last.1);
                } else {
                    ranges.push((ws, we));
                }
            } else {
                ranges.push((ws, we));
            }
            let tgt_cols: Vec<usize> = c.members.iter().map(|&h| n_known_ref_haps + h).collect();
            let min_depth = consensus_min_depth(tgt_cols.len());
            win_synth[w].push((state_idx, tgt_cols, min_depth));
        }
        state_active_bp_ranges.push(ranges);
    }
    records.sort_by_key(|r| (r.track_idx, r.start_bp, r.end_bp));

    // Synthesize augmented BitHaplotypeMatrix:
    //   [0..n_known_ref_haps, OOP_state_0..OOP_state_{n_oop_states}, targets...].
    let new_total_haps = n_known_ref_haps + n_oop_states + n_target_haps;
    let mut aug_matrix = BitHaplotypeMatrix::new(new_total_haps, n_markers);
    let old_stride = joint_matrix.words_per_marker;
    let new_stride = aug_matrix.words_per_marker;

    if new_stride > 0 {
        aug_matrix
            .allele_bits
            .par_chunks_mut(new_stride)
            .zip(aug_matrix.missing_bits.par_chunks_mut(new_stride))
            .enumerate()
            .try_for_each(|(m, (dst_a, dst_m))| -> Result<(), String> {
                if (m & 16383) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_owned());
                }
                let src_base = m * old_stride;
                let src_a = &joint_matrix.allele_bits[src_base..src_base + old_stride];
                let src_m = &joint_matrix.missing_bits[src_base..src_base + old_stride];

                // 1) Copy known reference haplotypes [0..n_known_ref_haps).
                for h in 0..n_known_ref_haps {
                    let sw = h >> 6;
                    let ss = h & 63;
                    let mask = 1u64 << ss;
                    if (src_m[sw] & mask) != 0 {
                        dst_m[sw] |= mask;
                    } else if (src_a[sw] & mask) != 0 {
                        dst_a[sw] |= mask;
                    }
                }

                // 2) Initialize all OOP lineage states at this marker to missing.
                for s_idx in 0..n_oop_states {
                    let col = n_known_ref_haps + s_idx;
                    dst_m[col >> 6] |= 1u64 << (col & 63);
                }

                // 3) Fill active OOP lineage states in this marker's window via >=80% majority consensus.
                let w = ((positions_bp[m] / win_bp) as usize).min(n_windows - 1);
                for (state_idx, tgt_cols, min_depth) in &win_synth[w] {
                    let mut n_v = 0usize;
                    let mut n_1 = 0usize;
                    for &tc in tgt_cols {
                        let sw = tc >> 6;
                        let ss = tc & 63;
                        if ((src_m[sw] >> ss) & 1) == 0 {
                            n_v += 1;
                            if ((src_a[sw] >> ss) & 1) != 0 {
                                n_1 += 1;
                            }
                        }
                    }
                    if n_v >= *min_depth {
                        let col = n_known_ref_haps + *state_idx;
                        let dw = col >> 6;
                        let dmask = 1u64 << (col & 63);
                        if n_1 * 5 >= n_v * 4 {
                            dst_m[dw] &= !dmask;
                            dst_a[dw] |= dmask;
                        } else if (n_v - n_1) * 5 >= n_v * 4 {
                            dst_m[dw] &= !dmask;
                        }
                    }
                }

                // 4) Copy target haplotypes shifted right by `n_oop_states`.
                for th in 0..n_target_haps {
                    let src_col = n_known_ref_haps + th;
                    let dst_col = n_known_ref_haps + n_oop_states + th;
                    let sw = src_col >> 6;
                    let ss = src_col & 63;
                    let dw = dst_col >> 6;
                    let dmask = 1u64 << (dst_col & 63);
                    if ((src_m[sw] >> ss) & 1) != 0 {
                        dst_m[dw] |= dmask;
                    } else if ((src_a[sw] >> ss) & 1) != 0 {
                        dst_a[dw] |= dmask;
                    }
                }
                Ok(())
            })?;
    }

    let start_sample_idx = ref_layout.n_samples as u32;
    let mut hap_to_sample = ref_layout.hap_to_sample.clone();
    hap_to_sample.reserve(n_oop_states);
    // Assign a distinct per-slot lineage `parent_hap` counter so consecutive
    // non-continuing lineages packed into the same `OOP_k` slot remain
    // distinguishable in `.jhibd` and `postibd` breakpoint counting.
    let mut slot_lineage_seq = vec![0u8; n_oop_slots];
    for lin in &lineages {
        let lin_hap = slot_lineage_seq[lin.slot];
        slot_lineage_seq[lin.slot] = lin_hap.wrapping_add(1);
        hap_to_sample.push((start_sample_idx + lin.slot as u32, lin_hap));
    }
    let mut is_inbred = ref_layout.is_inbred.clone();
    is_inbred.resize(ref_layout.n_samples + n_oop_slots, true);
    let mut hap_offset = ref_layout.hap_offset.clone();
    hap_offset.resize(ref_layout.n_samples + n_oop_slots, n_known_ref_haps);
    let mut hap_count = ref_layout.hap_count.clone();
    hap_count.resize(ref_layout.n_samples + n_oop_slots, 1);

    let augmented_ref_layout = SampleHaplotypeLayout {
        n_samples: ref_layout.n_samples + n_oop_slots,
        is_inbred,
        hap_offset,
        hap_count,
        hap_to_sample,
        total_haps: n_known_ref_haps + n_oop_states,
    };

    let scope = OopScope {
        start_sample_idx,
        start_hap_col: n_known_ref_haps,
        state_active_bp_ranges,
    };

    Ok(Some(DiscoveredOopPanel {
        augmented_matrix: aug_matrix,
        augmented_ref_layout,
        scope,
        n_oop_tracks: n_oop_slots,
        records,
    }))
}

#[cfg(test)]
mod tests {
    use super::{discover_chromosome_oop_panel, OopScope};
    use crate::haploid::ancestry::{
        paint_chromosome_ancestry_with_divergent_cancellable,
        paint_chromosome_ancestry_with_divergent_scoped_cancellable,
    };
    use crate::haploid::phasing::SampleHaplotypeLayout;
    use crate::haploid::types::{BitHaplotypeMatrix, DivergentSegment, HaploidIbdConfig};

    fn hash_bit(seed: usize, m: usize) -> u8 {
        let mut x = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (m as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        ((x >> 11) & 1) as u8
    }

    #[test]
    fn oop_scope_step_active_requires_strict_containment() {
        let scope = OopScope {
            start_sample_idx: 24,
            start_hap_col: 24,
            state_active_bp_ranges: vec![
                vec![(5_000_000, 14_999_999), (25_000_000, 29_999_999)],
                vec![(0, 4_999_999)],
            ],
        };
        assert!(!scope.is_step_active(0, 1_000_000, 4_999_999));
        // Straddling the left or right boundary must be rejected.
        assert!(!scope.is_step_active(0, 4_900_000, 5_100_000));
        assert!(!scope.is_step_active(0, 14_900_000, 15_100_000));
        // Strictly contained steps are active.
        assert!(scope.is_step_active(0, 5_000_000, 14_999_999));
        assert!(scope.is_step_active(0, 10_000_000, 12_000_000));
        assert!(!scope.is_step_active(0, 15_000_000, 24_999_999));
        assert!(!scope.is_step_active(0, 29_900_000, 30_100_000));
        assert!(scope.is_step_active(0, 25_000_000, 29_999_999));
        assert!(scope.is_step_active(1, 0, 100_000));
        assert!(!scope.is_step_active(1, 5_000_000, 6_000_000));
        assert!(!scope.is_step_active(2, 0, 100_000));
        assert_eq!(
            scope.all_boundary_bps(),
            vec![0, 5_000_000, 15_000_000, 25_000_000, 30_000_000]
        );
    }

    #[test]
    fn de_novo_oop_recovers_hidden_founder_with_zero_known_founder_leakage() {
        // 8 known inbred founders + 1 hidden 9th founder across 400 SNPs spanning 20 Mb / 20 cM.
        // 20 inbred progeny:
        //   - 0..10: pure known founders (P0..P7 cycling) across entire 20 Mb
        //   - 10..20: P0 on [0, 10 Mb), hidden founder on [10 Mb, 20 Mb) with 1% genotyping error
        let n_known = 8usize;
        let n_target = 20usize;
        let n_markers = 400usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| (m as u64) * 50_000 + 10_000)
            .collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        let mut hidden_alleles = vec![0u8; n_markers];
        for m in 0..n_markers {
            for f in 0..n_known {
                joint.set_allele(m, f, Some(hash_bit(f, m)));
            }
            let h_a = hash_bit(999, m);
            hidden_alleles[m] = h_a;

            for t in 0..10usize {
                let f = t % n_known;
                joint.set_allele(m, n_known + t, Some(hash_bit(f, m)));
            }
            for t in 10..20usize {
                let base = if m < 200 { hash_bit(0, m) } else { h_a };
                let flipped = m >= 200 && ((m + t * 13) % 100 == 0);
                joint.set_allele(m, n_known + t, Some(if flipped { 1 - base } else { base }));
            }
        }

        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 5_000_000,
            oop_max_tracks: 4,
            oop_min_cluster_size: 5,
            oop_max_mismatch_rate: 0.03,
            oop_merge_mismatch_rate: 0.03,
            oop_min_founder_dist: 0.05,
            oop_min_jaccard: 0.25,
            ..HaploidIbdConfig::default()
        };

        let (p1_segs, p1_divs, _) = paint_chromosome_ancestry_with_divergent_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .expect("pass1");
        assert!(
            !p1_divs.is_empty(),
            "Pass 1 must emit DivergentSegments on the hidden-founder half"
        );
        for t in 0..10u32 {
            let t_segs: Vec<_> = p1_segs.iter().filter(|s| s.target_sample == t).collect();
            assert_eq!(t_segs.len(), 1);
            assert_eq!(t_segs[0].parent_sample, t % n_known as u32);
        }

        let oop_panel = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &p1_divs,
            &cfg,
            None,
        )
        .expect("oop discovery")
        .expect("should discover OOP track for hidden founder");

        assert_eq!(oop_panel.n_oop_tracks, 1);
        assert_eq!(oop_panel.scope.start_sample_idx, n_known as u32);
        assert!(!oop_panel.scope.is_step_active(0, 10_000, 4_999_999));
        assert!(oop_panel.scope.is_step_active(0, 10_010_000, 14_999_999));

        let mut comp = 0u32;
        let mut exact = 0u32;
        for m in 200..400 {
            if let Some(a) = oop_panel.augmented_matrix.allele(m, n_known) {
                comp += 1;
                if a == hidden_alleles[m] {
                    exact += 1;
                }
            }
        }
        assert!(comp >= 180, "expected >=180 consensus SNPs, got {comp}");
        assert!(
            (exact as f64 / comp as f64) >= 0.98,
            "expected >=98% LOFO identity, got {exact}/{comp}"
        );

        let (p2_segs, _, _) = paint_chromosome_ancestry_with_divergent_scoped_cancellable(
            &oop_panel.augmented_matrix,
            &oop_panel.augmented_ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            Some(&oop_panel.scope),
        )
        .expect("pass2");

        for t in 0..10u32 {
            let t_segs: Vec<_> = p2_segs.iter().filter(|s| s.target_sample == t).collect();
            assert_eq!(
                t_segs.len(),
                1,
                "known progeny {t} must remain 1 contiguous segment, got {t_segs:?}"
            );
            assert_eq!(t_segs[0].parent_sample, t % n_known as u32);
        }

        for t in 10..20u32 {
            let t_segs: Vec<_> = p2_segs.iter().filter(|s| s.target_sample == t).collect();
            assert!(
                t_segs
                    .iter()
                    .any(|s| s.parent_sample == 0 && s.start_bp < 5_000_000),
                "progeny {t} lost P0 on first half: {t_segs:?}"
            );
            assert!(
                t_segs
                    .iter()
                    .any(|s| s.parent_sample == n_known as u32 && s.end_bp >= 15_000_000),
                "progeny {t} failed to recover OOP_1 on second half: {t_segs:?}"
            );
            for s in &t_segs {
                if s.parent_sample == n_known as u32 {
                    assert!(
                        oop_panel.scope.is_step_active(0, s.start_bp, s.end_bp),
                        "OOP segment [{}, {}] overran active scope {:?}",
                        s.start_bp,
                        s.end_bp,
                        oop_panel.scope.state_active_bp_ranges[0]
                    );
                }
            }
        }
    }

    #[test]
    fn scoped_viterbi_splits_giant_genetic_plateau_at_oop_boundaries_without_overrun() {
        // Pericentromeric plateau: 300 SNPs across 85..100 Mb (50 kb spacing) with
        // near-zero recombination (total 0.01 cM < default 0.05 cM step) so without
        // scope-boundary step splitting, the entire 15 Mb collapses into 1 genetic step.
        // OOP_1 is active ONLY on [90_000_000, 94_999_999].
        let n_known = 8usize;
        let n_target = 1usize;
        let n_markers = 300usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known + 1]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| 85_000_000 + (m as u64) * 50_000 + 10_000)
            .collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| 50.0 + m as f64 * 0.00003).collect();

        for m in 0..n_markers {
            for f in 0..n_known {
                joint.set_allele(m, f, Some(hash_bit(f, m)));
            }
            let bp = pos[m];
            let in_oop = (90_000_000..=94_999_999).contains(&bp);
            let h_a = hash_bit(777, m);
            joint.set_allele(m, n_known, if in_oop { Some(h_a) } else { None });
            // Target matches P0 outside [90, 95) Mb and OOP_1 inside [90, 95) Mb.
            let tgt_a = if in_oop { h_a } else { hash_bit(0, m) };
            joint.set_allele(m, n_known + 1, Some(tgt_a));
        }

        let scope = OopScope {
            start_sample_idx: n_known as u32,
            start_hap_col: n_known,
            state_active_bp_ranges: vec![vec![(90_000_000, 94_999_999)]],
        };
        let cfg = HaploidIbdConfig::default();
        let (segs, _, _) = paint_chromosome_ancestry_with_divergent_scoped_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            Some(&scope),
        )
        .expect("scoped viterbi");

        let oop_segs: Vec<_> = segs
            .iter()
            .filter(|s| s.parent_sample == n_known as u32)
            .collect();
        assert_eq!(oop_segs.len(), 1, "expected 1 OOP segment, got {segs:?}");
        assert!(
            oop_segs[0].start_bp >= 90_000_000 && oop_segs[0].end_bp <= 94_999_999,
            "OOP segment [{}, {}] overran [90_000_000, 94_999_999]",
            oop_segs[0].start_bp,
            oop_segs[0].end_bp
        );
    }

    #[test]
    fn slot_reuse_without_jaccard_continuity_preserves_ancestry_switch() {
        // Reproduce P1 #2: 2 adjacent 5 Mb windows, 9 members each, only 1 shared member
        // (sample 8): Jaccard = 1/17 = 0.059 < 0.25. Even with `oop_max_tracks = 1` forcing
        // both clusters into slot `OOP_1`, they must become 2 separate DP states and sample 8
        // must be exported as 2 distinct segments (never merged into 1 continuous OOP_1).
        let n_known = 8usize;
        let n_target = 17usize;
        let n_markers = 200usize; // 100 in [0, 5 Mb), 100 in [5 Mb, 10 Mb)
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| (m as u64) * 50_000 + 10_000)
            .collect();
        let cm: Vec<f64> = (0..n_markers).map(|m| m as f64 * 0.05).collect();

        for m in 0..n_markers {
            for f in 0..n_known {
                joint.set_allele(m, f, Some(hash_bit(f, m)));
            }
            let oop_a = hash_bit(501, m);
            let oop_b = hash_bit(502, m);
            // Samples 0..8: OOP_A in win 0, known P0 in win 1.
            for t in 0..8usize {
                let a = if m < 100 { oop_a } else { hash_bit(0, m) };
                joint.set_allele(m, n_known + t, Some(a));
            }
            // Shared sample 8: OOP_A in win 0, switches to OOP_B in win 1.
            joint.set_allele(m, n_known + 8, Some(if m < 100 { oop_a } else { oop_b }));
            // Samples 9..17: known P1 in win 0, OOP_B in win 1.
            for t in 9..17usize {
                let a = if m < 100 { hash_bit(1, m) } else { oop_b };
                joint.set_allele(m, n_known + t, Some(a));
            }
        }

        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 5_000_000,
            oop_max_tracks: 1,
            oop_min_cluster_size: 5,
            oop_min_founder_dist: 0.05,
            oop_min_jaccard: 0.25,
            ..HaploidIbdConfig::default()
        };

        let (_, p1_divs, _) = paint_chromosome_ancestry_with_divergent_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
        )
        .expect("pass1");

        let panel = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &p1_divs,
            &cfg,
            None,
        )
        .expect("oop discovery")
        .expect("should discover 2 lineages in 1 slot");

        assert_eq!(panel.n_oop_tracks, 1);
        assert_eq!(
            panel.scope.state_active_bp_ranges.len(),
            2,
            "non-continuing slot reuse must create 2 distinct lineage states"
        );
        assert_eq!(panel.scope.state_active_bp_ranges[0], vec![(0, 4_999_999)]);
        assert_eq!(
            panel.scope.state_active_bp_ranges[1],
            vec![(5_000_000, *pos.last().unwrap())]
        );

        let (p2_segs, _, _) = paint_chromosome_ancestry_with_divergent_scoped_cancellable(
            &panel.augmented_matrix,
            &panel.augmented_ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            Some(&panel.scope),
        )
        .expect("pass2");

        let shared_segs: Vec<_> = p2_segs.iter().filter(|s| s.target_sample == 8).collect();
        assert_eq!(
            shared_segs.len(),
            2,
            "shared sample 8 must keep 2 separate segments across non-continuing slot reuse, got {shared_segs:?}"
        );
        assert!(shared_segs[0].end_bp <= 4_999_999);
        assert!(shared_segs[1].start_bp >= 5_000_000);
        assert_eq!(shared_segs[0].parent_sample, shared_segs[1].parent_sample);
        assert_ne!(
            shared_segs[0].parent_hap, shared_segs[1].parent_hap,
            "distinct lineages reusing the same OOP slot must carry distinct parent_hap for postibd breakpoint detection"
        );
    }

    #[test]
    fn zero_snp_gap_between_disjoint_intervals_of_same_lineage_splits_segments() {
        // Reproduce P1 #1 (CUBIC 240K chr3 165-166 Mb zero-marker desert):
        // Same OOP lineage is active on [161..165 Mb) and [166..170 Mb), with 0 SNPs in
        // [165..166 Mb). Adjacent steps on opposite sides of the desert must NEVER merge
        // into a single segment crossing [165..166 Mb).
        let n_known = 8usize;
        let n_target = 1usize;
        let n_markers = 200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known + 1]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let mut pos = Vec::with_capacity(n_markers);
        let mut cm = Vec::with_capacity(n_markers);
        for m in 0..100usize {
            pos.push(161_000_000 + (m as u64) * 39_000 + 10_000);
            cm.push(80.0 + (m as f64) * 0.05);
        }
        for m in 0..100usize {
            pos.push(166_000_000 + (m as u64) * 39_000 + 10_000);
            cm.push(85.0 + (m as f64) * 0.05);
        }

        for m in 0..n_markers {
            for f in 0..n_known {
                joint.set_allele(m, f, Some(hash_bit(f, m)));
            }
            let h_a = hash_bit(888, m);
            joint.set_allele(m, n_known, Some(h_a));
            joint.set_allele(m, n_known + 1, Some(h_a));
        }

        let scope = OopScope {
            start_sample_idx: n_known as u32,
            start_hap_col: n_known,
            state_active_bp_ranges: vec![vec![
                (161_000_000, 164_999_999),
                (166_000_000, 169_999_999),
            ]],
        };
        let cfg = HaploidIbdConfig::default();
        let (segs, _, _) = paint_chromosome_ancestry_with_divergent_scoped_cancellable(
            &joint,
            &ref_layout,
            &tgt_layout,
            0,
            &pos,
            &cm,
            &cfg,
            None,
            Some(&scope),
        )
        .expect("scoped viterbi across zero-SNP gap");

        let oop_segs: Vec<_> = segs
            .iter()
            .filter(|s| s.parent_sample == n_known as u32)
            .collect();
        assert_eq!(
            oop_segs.len(),
            2,
            "zero-SNP desert between disjoint active intervals must split into 2 segments, got {oop_segs:?}"
        );
        assert!(oop_segs[0].start_bp >= 161_000_000 && oop_segs[0].end_bp <= 164_999_999);
        assert!(oop_segs[1].start_bp >= 166_000_000 && oop_segs[1].end_bp <= 169_999_999);
    }

    #[test]
    fn full_mismatch_against_all_known_founders_is_accepted_as_true_oop() {
        // Reproduce P2 #3: all known founders have sufficient comparable anchors (nc >= min_comp)
        // and 100% mismatch (r == 1.0) against the candidate cluster. Must accept with
        // min_founder_dist == 1.0 and nearest_founder_sample.is_some().
        let n_known = 6usize;
        let n_target = 10usize;
        let n_markers = 200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| (m as u64) * 25_000 + 10_000)
            .collect();

        for m in 0..n_markers {
            let f_bit = (m % 2) as u8;
            for f in 0..n_known {
                joint.set_allele(m, f, Some(f_bit));
            }
            for t in 0..n_target {
                joint.set_allele(m, n_known + t, Some(1 - f_bit));
            }
        }

        let fake_divs: Vec<DivergentSegment> = (0..n_target as u32)
            .map(|t| DivergentSegment {
                target_sample: t,
                hap: 0,
                chrom_idx: 0,
                start_bp: pos[0],
                end_bp: *pos.last().unwrap(),
                start_cm: 0.0,
                end_cm: 10.0,
                n_markers: n_markers as u32,
            })
            .collect();

        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 5_000_000,
            oop_min_cluster_size: 5,
            oop_min_founder_dist: 0.05,
            ..HaploidIbdConfig::default()
        };
        let panel = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &fake_divs,
            &cfg,
            None,
        )
        .expect("discovery should succeed")
        .expect("100%-mismatched cluster with full founder coverage must be accepted");
        assert_eq!(panel.n_oop_tracks, 1);
        assert_eq!(panel.records.len(), 1);
        assert!((panel.records[0].min_founder_dist - 1.0).abs() < 1e-9);
        assert!(panel.records[0].nearest_founder_sample.is_some());
    }

    #[test]
    fn insufficient_founder_anchor_overlap_rejects_oop_cluster() {
        // Reproduce P1 #3: all known founders are missing in the window (nc = 0 < min_comp).
        // Must reject as insufficient evidence instead of passing with min_founder_dist=1.0.
        let n_known = 6usize;
        let n_target = 10usize;
        let n_markers = 200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| (m as u64) * 25_000 + 10_000)
            .collect();

        for m in 0..n_markers {
            for f in 0..n_known {
                joint.set_allele(m, f, None); // all-missing founders -> 0 comparable anchors
            }
            let h = hash_bit(42, m);
            for t in 0..n_target {
                joint.set_allele(m, n_known + t, Some(h));
            }
        }

        let fake_divs: Vec<DivergentSegment> = (0..n_target as u32)
            .map(|t| DivergentSegment {
                target_sample: t,
                hap: 0,
                chrom_idx: 0,
                start_bp: pos[0],
                end_bp: *pos.last().unwrap(),
                start_cm: 0.0,
                end_cm: 10.0,
                n_markers: n_markers as u32,
            })
            .collect();

        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 5_000_000,
            oop_min_cluster_size: 5,
            oop_min_founder_dist: 0.05,
            ..HaploidIbdConfig::default()
        };
        let res = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &fake_divs,
            &cfg,
            None,
        )
        .expect("discovery should succeed");
        assert!(
            res.is_none(),
            "clusters with zero comparable known founders must be rejected"
        );
    }

    #[test]
    fn oop_discovery_filters_known_founder_mimic_clusters() {
        let n_known = 6usize;
        let n_target = 10usize;
        let n_markers = 200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| (m as u64) * 25_000 + 10_000)
            .collect();

        for m in 0..n_markers {
            for f in 0..n_known {
                let a = ((m * (f + 3) + f) % 2) as u8;
                joint.set_allele(m, f, Some(a));
            }
            let p0 = ((m * 3) % 2) as u8;
            for t in 0..n_target {
                joint.set_allele(m, n_known + t, Some(p0));
            }
        }

        let fake_divs: Vec<DivergentSegment> = (0..n_target as u32)
            .map(|t| DivergentSegment {
                target_sample: t,
                hap: 0,
                chrom_idx: 0,
                start_bp: pos[0],
                end_bp: *pos.last().unwrap(),
                start_cm: 0.0,
                end_cm: 10.0,
                n_markers: n_markers as u32,
            })
            .collect();

        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 5_000_000,
            oop_min_cluster_size: 5,
            oop_min_founder_dist: 0.05,
            ..HaploidIbdConfig::default()
        };
        let res = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &fake_divs,
            &cfg,
            None,
        )
        .expect("discovery should succeed");
        assert!(
            res.is_none(),
            "known-founder mimic cluster must be filtered out by TrueOOP distance check"
        );
    }

    #[test]
    fn unverified_consensus_members_are_rejected_and_not_kept_as_cluster() {
        // P1 #1 regression: 10 candidates where exemplar 0 connects to all 9 others
        // (each sharing 15 matching anchors with exemplar 0), yet consensus is valid
        // only on markers 0..20 (depth >= 3) while every non-exemplar member overlaps
        // consensus on only 10 anchors (< MIN_COMP_ANCHORS = 15).
        // Only 1/10 (< min_seed_size) passes consensus verification, so the cluster
        // must be rejected instead of falling back to the unverified 10-member list.
        let n_known = 2usize;
        let n_target = 10usize;
        let n_markers = 65usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| (m as u64) * 14_000 + 10_000)
            .collect();

        for m in 0..n_markers {
            for f in 0..n_known {
                joint.set_allele(m, f, Some(1));
            }
            // Exemplar 0 has allele 0 across all 65 markers; initialize all other targets to missing.
            joint.set_allele(m, n_known, Some(0));
            for t in 1..n_target {
                joint.set_allele(m, n_known + t, None);
            }
        }
        for t in 1..n_target {
            // 10 shared anchors in 0..20 + 5 strictly disjoint private anchors in 20..65.
            let shared_start = if t <= 5 { 0 } else { 10 };
            for m in shared_start..shared_start + 10 {
                joint.set_allele(m, n_known + t, Some(0));
            }
            let priv_start = 20 + (t - 1) * 5;
            for m in priv_start..priv_start + 5 {
                joint.set_allele(m, n_known + t, Some(0));
            }
        }

        let fake_divs: Vec<DivergentSegment> = (0..n_target as u32)
            .map(|t| DivergentSegment {
                target_sample: t,
                hap: 0,
                chrom_idx: 0,
                start_bp: 0,
                end_bp: 999_999,
                start_cm: 0.0,
                end_cm: 2.0,
                n_markers: n_markers as u32,
            })
            .collect();
        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 1_000_000,
            oop_min_cluster_size: 5,
            oop_min_founder_dist: 0.05,
            ..HaploidIbdConfig::default()
        };
        let res = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &fake_divs,
            &cfg,
            None,
        )
        .expect("discovery should succeed");
        assert!(
            res.is_none(),
            "candidates failing consensus verification must be rejected rather than falling back to unverified members"
        );
    }

    #[test]
    fn under_covered_matching_known_founder_blocks_false_oop_call() {
        // P1 #2 regression: known founder 0 matches 14/14 anchors (< MIN_COMP_ANCHORS=15)
        // and is missing on the rest, while known founder 1 mismatches 100% of anchors.
        // Because founder 0 cannot be excluded with insufficient comparable anchors, the
        // cluster must be rejected rather than passing with min_founder_dist=1.0.
        let n_known = 2usize;
        let n_target = 10usize;
        let n_markers = 100usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| (m as u64) * 9_000 + 10_000)
            .collect();

        for m in 0..n_markers {
            let h = hash_bit(314, m);
            if m < 14 {
                joint.set_allele(m, 0, Some(h));
            } else {
                joint.set_allele(m, 0, None);
            }
            joint.set_allele(m, 1, Some(1 - h));
            for t in 0..n_target {
                joint.set_allele(m, n_known + t, Some(h));
            }
        }

        let fake_divs: Vec<DivergentSegment> = (0..n_target as u32)
            .map(|t| DivergentSegment {
                target_sample: t,
                hap: 0,
                chrom_idx: 0,
                start_bp: 0,
                end_bp: 999_999,
                start_cm: 0.0,
                end_cm: 2.0,
                n_markers: n_markers as u32,
            })
            .collect();
        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 1_000_000,
            oop_min_cluster_size: 5,
            oop_min_founder_dist: 0.05,
            ..HaploidIbdConfig::default()
        };
        let res = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &fake_divs,
            &cfg,
            None,
        )
        .expect("discovery should succeed");
        assert!(
            res.is_none(),
            "an under-covered known founder matching 14/14 anchors must block a false OOP call"
        );
    }

    #[test]
    fn terminal_partial_window_recovers_oop_cluster_by_effective_span() {
        // P2 #3 regression: chromosome ends at ~1.6 Mb with win_bp = 1.0 Mb, so the
        // terminal window [1.0 Mb, 1.6 Mb] is only 0.6 Mb wide (< 0.8 Mb) yet holds
        // 100 SNPs and 5 identical OOP targets fully covered across [1.0 Mb, 1.6 Mb].
        // Effective-span 80% coverage must recover this terminal OOP cluster.
        let n_known = 4usize;
        let n_target = 5usize;
        let n_markers = 200usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let mut pos = Vec::with_capacity(n_markers);
        for m in 0..100usize {
            pos.push((m as u64) * 9_800 + 10_000);
        }
        for m in 0..100usize {
            pos.push(1_005_000 + (m as u64) * 5_950);
        }
        let last_bp = *pos.last().unwrap();
        assert!(last_bp < 1_650_000 && last_bp > 1_550_000);

        for m in 0..n_markers {
            for f in 0..n_known {
                joint.set_allele(m, f, Some(hash_bit(f, m)));
            }
            let h = if m < 100 {
                hash_bit(0, m)
            } else {
                hash_bit(909, m)
            };
            for t in 0..n_target {
                joint.set_allele(m, n_known + t, Some(h));
            }
        }

        let fake_divs: Vec<DivergentSegment> = (0..n_target as u32)
            .map(|t| DivergentSegment {
                target_sample: t,
                hap: 0,
                chrom_idx: 0,
                start_bp: pos[100],
                end_bp: last_bp,
                start_cm: 2.0,
                end_cm: 3.2,
                n_markers: 100,
            })
            .collect();
        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 1_000_000,
            oop_min_cluster_size: 5,
            oop_min_founder_dist: 0.05,
            ..HaploidIbdConfig::default()
        };
        let panel = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &fake_divs,
            &cfg,
            None,
        )
        .expect("discovery should succeed")
        .expect("terminal 0.6 Mb partial window with 100 SNPs and full coverage must be recovered");
        assert_eq!(panel.n_oop_tracks, 1);
        assert_eq!(panel.records.len(), 1);
        assert_eq!(panel.records[0].start_bp, 1_000_000);
        assert_eq!(panel.records[0].end_bp, last_bp);
        assert_eq!(
            panel.scope.state_active_bp_ranges[0],
            vec![(1_000_000, last_bp)]
        );
        assert_eq!(panel.records[0].n_members, 5);
    }

    #[test]
    fn screening_consensus_depth_matches_pass2_and_rejects_depth2_founder_mimic() {
        // P1 #1 regression: 5 candidates match known founder 0 on 20 anchors, while
        // 2 extra mismatching anchors are observed in only 2 of the 5 candidates.
        // Pass-2 synthesis requires depth >= 3 for n=5; screening must use the exact
        // same depth rule so those 2 anchors cannot trigger a false 2/22 = 9.09% OOP call.
        let n_known = 2usize;
        let n_target = 5usize;
        let n_markers = 22usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| (m as u64) * 40_000 + 10_000)
            .collect();

        for m in 0..n_markers {
            let f0 = hash_bit(101, m);
            joint.set_allele(m, 0, Some(f0));
            joint.set_allele(m, 1, Some(1 - f0));
            for t in 0..n_target {
                if m < 20 {
                    joint.set_allele(m, n_known + t, Some(f0));
                } else if t < 2 {
                    joint.set_allele(m, n_known + t, Some(1 - f0));
                } else {
                    joint.set_allele(m, n_known + t, None);
                }
            }
        }

        let fake_divs: Vec<DivergentSegment> = (0..n_target as u32)
            .map(|t| DivergentSegment {
                target_sample: t,
                hap: 0,
                chrom_idx: 0,
                start_bp: 0,
                end_bp: 999_999,
                start_cm: 0.0,
                end_cm: 2.0,
                n_markers: n_markers as u32,
            })
            .collect();
        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 1_000_000,
            oop_min_cluster_size: 5,
            oop_min_founder_dist: 0.05,
            ..HaploidIbdConfig::default()
        };
        let res = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &fake_divs,
            &cfg,
            None,
        )
        .expect("discovery should succeed");
        assert!(
            res.is_none(),
            "depth-2 mismatching anchors unsupported in Pass 2 must not trigger a false OOP call"
        );
    }

    #[test]
    fn partial_founder_coverage_above_min_comp_cannot_jump_to_false_oop() {
        // P1 #2 regression: 256 consensus anchors; known founder 0 is observed on 15
        // anchors (14 match + 1 mismatch -> 1/15 = 6.67% >= 5%, yet window-wide lower
        // bound is only 1/256 = 0.39% < 5%), while founder 1 mismatches 256/256.
        // Eliminating the discontinuity at nc == 15 must reject this cluster.
        let n_known = 2usize;
        let n_target = 6usize;
        let n_markers = 256usize;
        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_known]);
        let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true; n_target]);
        let mut joint =
            BitHaplotypeMatrix::new(ref_layout.total_haps + tgt_layout.total_haps, n_markers);
        let pos: Vec<u64> = (0..n_markers)
            .map(|m| (m as u64) * 3_500 + 10_000)
            .collect();

        for m in 0..n_markers {
            let h = hash_bit(555, m);
            if m == 0 {
                joint.set_allele(m, 0, Some(1 - h));
            } else if m < 15 {
                joint.set_allele(m, 0, Some(h));
            } else {
                joint.set_allele(m, 0, None);
            }
            joint.set_allele(m, 1, Some(1 - h));
            for t in 0..n_target {
                joint.set_allele(m, n_known + t, Some(h));
            }
        }

        let fake_divs: Vec<DivergentSegment> = (0..n_target as u32)
            .map(|t| DivergentSegment {
                target_sample: t,
                hap: 0,
                chrom_idx: 0,
                start_bp: 0,
                end_bp: 999_999,
                start_cm: 0.0,
                end_cm: 2.0,
                n_markers: n_markers as u32,
            })
            .collect();
        let cfg = HaploidIbdConfig {
            discover_oop: true,
            oop_window_bp: 1_000_000,
            oop_min_cluster_size: 5,
            oop_min_founder_dist: 0.05,
            ..HaploidIbdConfig::default()
        };
        let res = discover_chromosome_oop_panel(
            &joint,
            &ref_layout,
            &tgt_layout,
            "chr1",
            &pos,
            &fake_divs,
            &cfg,
            None,
        )
        .expect("discovery should succeed");
        assert!(
            res.is_none(),
            "a founder with 1/15 observed mismatch out of 256 consensus anchors (lower bound 0.39%) must not jump to a false OOP call"
        );
    }
}
