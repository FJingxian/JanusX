//! Core types, configuration, genetic map interpolation, and compact 2-bit
//! whole-chromosome haplotype storage for `src/haploid`.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// Controls whether samples are treated as pseudo-haploid inbred/DH lines or
/// diploid individuals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum PloidyMode {
    /// Auto-detect per sample using `inbred_het_threshold`.
    #[default]
    Auto,
    /// Force every sample to be treated as a single pseudo-haplotype (inbred / DH).
    Inbred,
    /// Force every sample to be treated as diploid (2 haplotypes).
    Diploid,
}

/// Operating mode selected automatically by whether `--ref` is provided.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HaploidIbdMode {
    PairwiseIbd,
    MultiParentAncestry,
}

/// Multi-parent ancestry inference model (`--ancestry-model`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AncestryModel {
    /// PBWT-accelerated Viterbi ancestry inference.
    #[default]
    Viterbi,
    /// Original CUBIC founder ancestry HMM (Mott et al.).
    Mott,
    /// Noise-adaptive open-set hidden Markov model with posterior-based ancestry inference.
    Naohmm,
    /// Self-calibrated Forward-Backward soft posterior dosage HMM (empirical kappa + map transitions).
    Fb,
}

/// Within-Known-run parent decoding mode for `naohmm` (`--naohmm-decode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NaohmmDecodeMode {
    /// Stepwise parent argmax over merged marginal posteriors (default).
    #[default]
    Argmax,
    /// Minimum-expected-risk path decoding with a switch penalty inside each
    /// contiguous `Known` run, preserving `Missing`/`OutOfPanel`/`Ambiguous` boundaries.
    Path,
}

/// On-disk soft-posterior dosage encoding for `JHIBD05\0` archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DosageEncoding {
    /// Lossless `f32` soft dosages (default).
    #[default]
    F32,
    /// Eight-bit founder dosage shares with a separately stored total kept mass.
    U8,
}

fn default_threads() -> usize {
    1
}
fn default_inbred_het_threshold() -> f64 {
    0.02
}
fn default_min_seed_cm() -> f64 {
    1.0
}
fn default_min_output_cm() -> f64 {
    2.0
}
fn default_max_gap_cm() -> f64 {
    0.5
}
fn default_max_mismatch_rate() -> f64 {
    0.005
}
fn default_min_markers() -> usize {
    30
}
fn default_ancestry_switch_penalty() -> f32 {
    12.0
}
fn default_ancestry_top_donors() -> usize {
    64
}
fn default_ancestry_step_cm() -> f64 {
    0.05
}
fn default_ancestry_step_max_markers() -> usize {
    16
}
fn default_ancestry_error_rate() -> f64 {
    0.0025
}
fn default_mott_generations() -> f64 {
    9.0
}
fn default_mott_parent_match_prob() -> f64 {
    0.97
}
fn default_mott_map_scale_cm() -> f64 {
    50.0
}
fn default_mott_unknown_fold() -> f64 {
    2.0
}
fn default_mott_max_markers_per_chrom() -> usize {
    0
}
fn default_mott_ambiguity_delta() -> f64 {
    0.02
}
fn default_naohmm_unknown_prior() -> f64 {
    0.05
}
fn default_naohmm_overdispersion() -> f64 {
    0.06
}
fn default_naohmm_recomb_rate() -> f64 {
    1.0
}
fn default_naohmm_unknown_threshold() -> f64 {
    0.50
}
fn default_naohmm_ambiguity_margin() -> f64 {
    0.10
}
fn default_naohmm_min_posterior() -> f64 {
    0.75
}
fn default_naohmm_burst_prob() -> f64 {
    0.02
}
fn default_naohmm_unknown_llr_bias() -> f64 {
    0.0
}
fn default_naohmm_min_switch_cm() -> f64 {
    0.5
}
fn default_naohmm_emit_ambiguous_map() -> bool {
    true
}
fn default_naohmm_max_adaptive_err() -> f64 {
    0.05
}
fn default_naohmm_decode_switch_cost() -> f64 {
    0.25
}
fn default_naohmm_near_bg_weight() -> f64 {
    0.50
}
fn default_cm_per_mb() -> f64 {
    1.0
}
fn default_oop_window_bp() -> u64 {
    1_000_000
}
fn default_oop_max_tracks() -> usize {
    8
}
fn default_oop_min_cluster_size() -> usize {
    5
}
fn default_oop_max_mismatch_rate() -> f64 {
    0.020
}
fn default_oop_merge_mismatch_rate() -> f64 {
    0.025
}
fn default_oop_min_founder_dist() -> f64 {
    0.05
}
fn default_oop_min_jaccard() -> f64 {
    0.25
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HaploidIbdConfig {
    #[serde(alias = "gt")]
    pub target: PathBuf,
    #[serde(alias = "ref")]
    pub reference: Option<PathBuf>,
    pub map: Option<PathBuf>,
    #[serde(alias = "out")]
    pub output: PathBuf,
    pub threads: usize,
    pub ploidy_mode: PloidyMode,
    pub inbred_het_threshold: f64,
    pub min_seed_cm: f64,
    pub min_output_cm: f64,
    pub max_gap_cm: f64,
    pub max_mismatch_rate: f64,
    pub min_markers: usize,
    pub ancestry_model: AncestryModel,
    pub ancestry_switch_penalty: f32,
    pub ancestry_top_donors: usize,
    pub ancestry_step_cm: f64,
    /// Per-step effective marker cap for LD-calibrated ancestry decoding
    /// (default: `16`; `0` = disabled / unscaled).
    pub ancestry_step_max_markers: usize,
    /// Per-site genotyping/imputation error rate for frequency-aware Viterbi
    /// ancestry LLR emissions (default: `0.0025`, must lie in `(0, 0.25)`).
    pub ancestry_error_rate: f64,
    pub mott_generations: f64,
    pub mott_parent_match_prob: f64,
    pub mott_map_scale_cm: f64,
    pub mott_unknown_fold: f64,
    pub mott_max_markers_per_chrom: usize,
    pub mott_write_posterior: bool,
    pub mott_write_diagnostics: bool,
    pub mott_ambiguity_delta: f64,
    /// Total stationary prior mass `pi_U` of the explicit Unknown state in `naohmm`
    /// (invariant to candidate count `K`, default: `0.05`, must lie in `(0, 1)`).
    pub naohmm_unknown_prior: f64,
    /// Intra-step LD / error overdispersion parameter `rho >= 0` in `naohmm`
    /// (`0.0` recovers exact independent-site frequency-aware LLR; default: `0.06`).
    pub naohmm_overdispersion: f64,
    /// Effective genetic switch rate (switches per Morgan) in `naohmm` (default: `1.0`).
    pub naohmm_recomb_rate: f64,
    /// Marginal Unknown posterior threshold `tau_U` for Out-of-panel calls in `naohmm`
    /// (default: `0.50`, must lie in `(0, 1)`).
    pub naohmm_unknown_threshold: f64,
    /// Minimum top-1 vs top-2 parent-level posterior margin in `naohmm` below which
    /// an in-panel step is classified as Ambiguous (default: `0.10`, in `[0, 1)`).
    pub naohmm_ambiguity_margin: f64,
    /// Minimum top-parent marginal posterior required for a `Known` call in `naohmm`
    /// (default: `0.75`, must lie in `(0, 1)`).
    pub naohmm_min_posterior: f64,
    /// Per-step local error-burst mixture probability in `naohmm` when `naohmm_overdispersion > 0`
    /// (`0.0` disables burst mixing; default: `0.02`, must lie in `[0, 0.5)`).
    pub naohmm_burst_prob: f64,
    /// Per-effective-marker Unknown LLR baseline offset in `naohmm` (nats/eff_marker,
    /// `>= 0.0`, default: `0.0`). Raising this shifts the open-set Pareto operating point
    /// smoothly toward higher out-of-panel recall across both 40K chip and 12M WGS.
    pub naohmm_unknown_llr_bias: f64,
    /// Minimum interior segment span in cM below which micro-switches or short ambiguous
    /// dips flanked by the same founder are absorbed in `naohmm` (`0.0` disables; default: `0.5`).
    pub naohmm_min_switch_cm: f64,
    /// Emit in-panel `Ambiguous` steps (`P(U) < naohmm_unknown_threshold`) as MAP `Known`
    /// segments with calibrated marginal `confidence` and `ambiguous_parents` (default: `true`).
    pub naohmm_emit_ambiguous_map: bool,
    /// Upper cap for `naohmm`'s dedicated per-haplotype adaptive noise estimator
    /// (`0.0` disables adaptation; default: `0.05`, must lie in `[0, 0.20]`).
    pub naohmm_max_adaptive_err: f64,
    /// Within-Known-run parent decoding mode in `naohmm` (`argmax` or `path`, default: `argmax`).
    pub naohmm_decode: NaohmmDecodeMode,
    /// Parent-switch cost in cM for `--naohmm-decode path` (`>= 0.0`, default: `0.25`).
    pub naohmm_decode_switch_cost: f64,
    /// Mixture weight in `[0.0, 1.0)` for the window-level leave-one-reference-out (LORO)
    /// near-related panel background in `naohmm`'s Unknown emission (`0.0` disables and
    /// recovers pure independent-site `U_indep`; default: `0.50`).
    pub naohmm_near_bg_weight: f64,
    /// Write per-sample 4-state diagnostic summary `<out>.naohmm_diagnostics.tsv` in `naohmm`.
    pub naohmm_write_diagnostics: bool,
    /// Write per-step marginal posteriors `<out>.naohmm_step_posteriors.tsv.gz` in `naohmm`
    /// (read-only diagnostic export; does not alter segmentation or diagnostics).
    pub naohmm_write_step_posteriors: bool,
    pub cm_per_mb: f64,
    pub write_tsv: bool,
    #[serde(default)]
    pub fb_dosage_encoding: DosageEncoding,
    /// Compute exact whole-path Gibbs Forward-Backward marginal posterior dosages
    /// over the final Viterbi (or Pass-2 `--discover-oop`) state space and persist
    /// them into `JHIBD05` while keeping hard MAP segments identical (default: `false`).
    #[serde(default)]
    pub viterbi_emit_posterior: bool,
    /// Gate FB soft dosages at the haplotype level using Viterbi `DivergentSegment`
    /// physical overlaps (moving gated mass into `unknown_mass`, default: `false`).
    #[serde(default)]
    pub fb_viterbi_gate: bool,
    /// Retain FB dosages across bounded missing gaps with confident same-founder flanks.
    #[serde(default)]
    pub fb_bridge_same_founder_gaps: bool,
    /// Include a reference-calibrated near-panel component in the FB Unknown emission.
    #[serde(default)]
    pub fb_near_background: bool,
    /// Enable ARG-inspired 2-Pass *de novo* out-of-panel (OOP) ancestral haplotype
    /// discovery in Viterbi ancestry mode (`--discover-oop`, default: `false`).
    #[serde(default)]
    pub discover_oop: bool,
    /// Physical window size in bp for local OOP IBD clustering (default: `1_000_000`).
    #[serde(default = "default_oop_window_bp")]
    pub oop_window_bp: u64,
    /// Maximum number of ARG-packed *de novo* OOP tracks per chromosome (default: `8`).
    #[serde(default = "default_oop_max_tracks")]
    pub oop_max_tracks: usize,
    /// Minimum shared divergent haplotype count to form a *de novo* OOP cluster (default: `5`).
    #[serde(default = "default_oop_min_cluster_size")]
    pub oop_min_cluster_size: usize,
    /// Maximum pairwise mismatch rate within an OOP IBD cluster (default: `0.020`).
    #[serde(default = "default_oop_max_mismatch_rate")]
    pub oop_max_mismatch_rate: f64,
    /// Maximum consensus mismatch rate for intra-window OOP sub-cluster merging (default: `0.025`).
    #[serde(default = "default_oop_merge_mismatch_rate")]
    pub oop_merge_mismatch_rate: f64,
    /// Minimum mismatch distance from all known panel founders to accept a TrueOOP cluster (default: `0.05`).
    #[serde(default = "default_oop_min_founder_dist")]
    pub oop_min_founder_dist: f64,
    /// Minimum adjacent-window member Jaccard overlap to continue the same OOP track (default: `0.25`).
    #[serde(default = "default_oop_min_jaccard")]
    pub oop_min_jaccard: f64,
}

impl Default for HaploidIbdConfig {
    fn default() -> Self {
        Self {
            target: PathBuf::new(),
            reference: None,
            map: None,
            output: PathBuf::new(),
            threads: default_threads(),
            ploidy_mode: PloidyMode::Auto,
            inbred_het_threshold: default_inbred_het_threshold(),
            min_seed_cm: default_min_seed_cm(),
            min_output_cm: default_min_output_cm(),
            max_gap_cm: default_max_gap_cm(),
            max_mismatch_rate: default_max_mismatch_rate(),
            min_markers: default_min_markers(),
            ancestry_model: AncestryModel::Viterbi,
            ancestry_switch_penalty: default_ancestry_switch_penalty(),
            ancestry_top_donors: default_ancestry_top_donors(),
            ancestry_step_cm: default_ancestry_step_cm(),
            ancestry_step_max_markers: default_ancestry_step_max_markers(),
            ancestry_error_rate: default_ancestry_error_rate(),
            mott_generations: default_mott_generations(),
            mott_parent_match_prob: default_mott_parent_match_prob(),
            mott_map_scale_cm: default_mott_map_scale_cm(),
            mott_unknown_fold: default_mott_unknown_fold(),
            mott_max_markers_per_chrom: default_mott_max_markers_per_chrom(),
            mott_write_posterior: false,
            mott_write_diagnostics: false,
            mott_ambiguity_delta: default_mott_ambiguity_delta(),
            naohmm_unknown_prior: default_naohmm_unknown_prior(),
            naohmm_overdispersion: default_naohmm_overdispersion(),
            naohmm_recomb_rate: default_naohmm_recomb_rate(),
            naohmm_unknown_threshold: default_naohmm_unknown_threshold(),
            naohmm_ambiguity_margin: default_naohmm_ambiguity_margin(),
            naohmm_min_posterior: default_naohmm_min_posterior(),
            naohmm_burst_prob: default_naohmm_burst_prob(),
            naohmm_unknown_llr_bias: default_naohmm_unknown_llr_bias(),
            naohmm_min_switch_cm: default_naohmm_min_switch_cm(),
            naohmm_emit_ambiguous_map: default_naohmm_emit_ambiguous_map(),
            naohmm_max_adaptive_err: default_naohmm_max_adaptive_err(),
            naohmm_decode: NaohmmDecodeMode::Argmax,
            naohmm_decode_switch_cost: default_naohmm_decode_switch_cost(),
            naohmm_near_bg_weight: default_naohmm_near_bg_weight(),
            naohmm_write_diagnostics: false,
            naohmm_write_step_posteriors: false,
            cm_per_mb: default_cm_per_mb(),
            write_tsv: false,
            fb_dosage_encoding: DosageEncoding::F32,
            viterbi_emit_posterior: false,
            fb_viterbi_gate: false,
            fb_bridge_same_founder_gaps: false,
            fb_near_background: false,
            discover_oop: false,
            oop_window_bp: default_oop_window_bp(),
            oop_max_tracks: default_oop_max_tracks(),
            oop_min_cluster_size: default_oop_min_cluster_size(),
            oop_max_mismatch_rate: default_oop_max_mismatch_rate(),
            oop_merge_mismatch_rate: default_oop_merge_mismatch_rate(),
            oop_min_founder_dist: default_oop_min_founder_dist(),
            oop_min_jaccard: default_oop_min_jaccard(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HaploidIbdSummary {
    pub mode: HaploidIbdMode,
    pub chromosomes: usize,
    pub markers_processed: u64,
    pub target_samples: usize,
    pub reference_samples: usize,
    pub inbred_samples: usize,
    pub diploid_samples: usize,
    pub segments_written: u64,
    pub sparse_bins_written: u64,
    pub sparse_nnz: u64,
    pub output_path: String,
    pub tsv_path: Option<String>,
    #[serde(default)]
    pub posterior_path: Option<String>,
    #[serde(default)]
    pub mott_diagnostics_path: Option<String>,
    #[serde(default)]
    pub naohmm_diagnostics_path: Option<String>,
    #[serde(default)]
    pub naohmm_step_posteriors_path: Option<String>,
    #[serde(default)]
    pub aligned_exact_markers: u64,
    #[serde(default)]
    pub aligned_swapped_markers: u64,
    #[serde(default)]
    pub aligned_incompatible_markers: u64,
    #[serde(default)]
    pub mott_informative_markers: u64,
    #[serde(default)]
    pub mott_selected_markers: u64,
    #[serde(default)]
    pub oop_tracks_discovered: usize,
    #[serde(default)]
    pub oop_tracks_path: Option<String>,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HaploidIbdProgress {
    pub stage: String,
    pub chrom: String,
    pub chrom_index: u64,
    pub chrom_markers: u64,
    /// Cumulative raw target rows scanned (matches .pvar/.bim denominator).
    pub raw_target_markers_done: u64,
    /// Cumulative biallelic/aligned markers actually analyzed.
    pub markers_done: u64,
    pub segments_found: u64,
}

/// Pairwise IBD segment emitted when `--ref` is not provided.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IbdSegment {
    pub sample1: u32,
    /// Primary supporting haplotype index on `sample1` (`0` or `1`).
    pub hap1: u8,
    pub sample2: u32,
    /// Primary supporting haplotype index on `sample2` (`0` or `1`).
    pub hap2: u8,
    /// For diploid IBD2 segments (`ibd_type == 2`), the complementary second
    /// supporting haplotype pair `(hap1_second, hap2_second)` — e.g. `Some((1, 1))`
    /// for parallel `(0,0)+(1,1)` IBD2 or `Some((1, 0))` for crossed `(0,1)+(1,0)`
    /// IBD2. `None` for IBD1 and inbred/DH single-haplotype IBD2.
    #[serde(default)]
    pub track2: Option<(u8, u8)>,
    pub chrom_idx: u16,
    pub start_bp: u64,
    pub end_bp: u64,
    pub start_cm: f32,
    pub end_cm: f32,
    /// `1` for IBD1 (single shared haplotype), `2` for IBD2 (both haplotypes / inbred line match).
    pub ibd_type: u8,
    pub n_markers: u32,
    pub mismatch_rate: f32,
}

/// Contiguous multi-parent ancestry block emitted when `--ref` is provided.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AncestrySegment {
    pub target_sample: u32,
    pub hap: u8,
    pub chrom_idx: u16,
    pub start_bp: u64,
    pub end_bp: u64,
    pub start_cm: f32,
    pub end_cm: f32,
    /// Index into reference sample list (parent ID).
    pub parent_sample: u32,
    /// Reference haplotype index (`0` or `1`, `0` for inbred parent).
    pub parent_hap: u8,
    /// Local posterior confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Number of parents tied within epsilon of the winning Viterbi score.
    pub ambiguous_parents: u16,
    pub n_markers: u32,
}

/// Contiguous uncalled region where observed genotypes exist yet no reference
/// panel founder matched (e.g. out-of-panel founder, pollen contamination, or
/// Rule B1/B2/B3 rejection), distinguishing panel-divergent tracts from pure
/// missing or zero-marker gaps (such as centromeric deserts).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DivergentSegment {
    pub target_sample: u32,
    pub hap: u8,
    pub chrom_idx: u16,
    pub start_bp: u64,
    pub end_bp: u64,
    pub start_cm: f32,
    pub end_cm: f32,
    pub n_markers: u32,
}

/// Marker-major compact 2-bit haplotype storage for a single chromosome.
/// Stores one `allele_bit` (`0` = ref, `1` = alt) and one `missing_bit`
/// (`1` = missing or unphased-het wildcard) per `(marker, haplotype)`.
#[derive(Debug, Clone)]
pub struct BitHaplotypeMatrix {
    pub n_haps: usize,
    pub n_markers: usize,
    pub words_per_marker: usize,
    pub allele_bits: Vec<u64>,
    pub missing_bits: Vec<u64>,
}

impl BitHaplotypeMatrix {
    pub fn new(n_haps: usize, n_markers: usize) -> Self {
        let words_per_marker = n_haps.div_ceil(64);
        let total_words = n_markers.saturating_mul(words_per_marker);
        Self {
            n_haps,
            n_markers,
            words_per_marker,
            allele_bits: vec![0u64; total_words],
            missing_bits: vec![0u64; total_words],
        }
    }

    pub fn with_capacity(n_haps: usize, marker_capacity: usize) -> Self {
        let words_per_marker = n_haps.div_ceil(64);
        let word_cap = marker_capacity.saturating_mul(words_per_marker);
        Self {
            n_haps,
            n_markers: 0,
            words_per_marker,
            allele_bits: Vec::with_capacity(word_cap),
            missing_bits: Vec::with_capacity(word_cap),
        }
    }

    pub fn push_marker_row(&mut self, alleles: &[Option<u8>]) {
        debug_assert_eq!(alleles.len(), self.n_haps);
        let base = self.n_markers * self.words_per_marker;
        self.allele_bits.resize(base + self.words_per_marker, 0);
        self.missing_bits.resize(base + self.words_per_marker, 0);
        for (hap, &allele) in alleles.iter().enumerate() {
            let word = base + (hap >> 6);
            let mask = 1u64 << (hap & 63);
            match allele {
                Some(0) => {}
                Some(_) => self.allele_bits[word] |= mask,
                None => self.missing_bits[word] |= mask,
            }
        }
        self.n_markers += 1;
    }

    #[inline]
    pub fn set_allele(&mut self, marker: usize, hap: usize, allele: Option<u8>) {
        let word = marker * self.words_per_marker + (hap >> 6);
        let mask = 1u64 << (hap & 63);
        match allele {
            Some(0) => {
                self.allele_bits[word] &= !mask;
                self.missing_bits[word] &= !mask;
            }
            Some(_) => {
                self.allele_bits[word] |= mask;
                self.missing_bits[word] &= !mask;
            }
            None => {
                self.allele_bits[word] &= !mask;
                self.missing_bits[word] |= mask;
            }
        }
    }

    #[inline]
    pub fn allele(&self, marker: usize, hap: usize) -> Option<u8> {
        let word = marker * self.words_per_marker + (hap >> 6);
        let shift = hap & 63;
        if ((self.missing_bits[word] >> shift) & 1) != 0 {
            None
        } else {
            Some(((self.allele_bits[word] >> shift) & 1) as u8)
        }
    }

    /// Compare two haplotypes across `[start_marker, end_marker)`, returning
    /// `(comparable_markers, mismatched_markers)`.
    #[inline]
    pub fn count_mismatches(
        &self,
        hap_a: usize,
        hap_b: usize,
        start_marker: usize,
        end_marker: usize,
    ) -> (u32, u32) {
        let word_a = hap_a >> 6;
        let shift_a = hap_a & 63;
        let word_b = hap_b >> 6;
        let shift_b = hap_b & 63;
        let stride = self.words_per_marker;
        let mut comparable = 0u32;
        let mut mismatches = 0u32;
        for marker in start_marker..end_marker {
            let base = marker * stride;
            let miss_a = (self.missing_bits[base + word_a] >> shift_a) & 1;
            let miss_b = (self.missing_bits[base + word_b] >> shift_b) & 1;
            if (miss_a | miss_b) == 0 {
                comparable += 1;
                let a = (self.allele_bits[base + word_a] >> shift_a) & 1;
                let b = (self.allele_bits[base + word_b] >> shift_b) & 1;
                mismatches += (a ^ b) as u32;
            }
        }
        (comparable, mismatches)
    }
}

/// Lightweight PLINK genetic map reader (`chrom id cm bp`) with linear
/// interpolation and constant-rate fallback.
#[derive(Debug, Clone)]
pub struct GeneticMap {
    pub(crate) chrom_points: HashMap<String, Vec<(u64, f64)>>,
    cm_per_mb: f64,
}

impl GeneticMap {
    pub fn constant(cm_per_mb: f64) -> Self {
        Self {
            chrom_points: HashMap::new(),
            cm_per_mb: if cm_per_mb.is_finite() && cm_per_mb > 0.0 {
                cm_per_mb
            } else {
                1.0
            },
        }
    }

    pub fn from_plink_file(path: &Path, cm_per_mb: f64) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|err| format!("open genetic map {}: {err}", path.display()))?;
        let reader = BufReader::new(file);
        let mut chrom_points: HashMap<String, Vec<(u64, f64)>> = HashMap::new();
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|err| {
                format!(
                    "read genetic map {} line {}: {err}",
                    path.display(),
                    line_no + 1
                )
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split_whitespace().collect();
            if cols.len() < 4 {
                continue;
            }
            let Ok(cm) = cols[2].parse::<f64>() else {
                continue;
            };
            let Ok(bp) = cols[3].parse::<u64>() else {
                continue;
            };
            if cm.is_finite() {
                chrom_points
                    .entry(cols[0].to_owned())
                    .or_default()
                    .push((bp, cm));
            }
        }
        for points in chrom_points.values_mut() {
            points.sort_by_key(|&(bp, _)| bp);
            points.dedup_by_key(|(bp, _)| *bp);
        }
        Ok(Self {
            chrom_points,
            cm_per_mb: if cm_per_mb.is_finite() && cm_per_mb > 0.0 {
                cm_per_mb
            } else {
                1.0
            },
        })
    }

    pub fn interpolate_cm(&self, chrom: &str, bp: u64) -> f64 {
        let Some(points) = self.chrom_points.get(chrom) else {
            return (bp as f64 / 1_000_000.0) * self.cm_per_mb;
        };
        if points.is_empty() {
            return (bp as f64 / 1_000_000.0) * self.cm_per_mb;
        }
        match points.binary_search_by_key(&bp, |&(p_bp, _)| p_bp) {
            Ok(idx) => points[idx].1,
            Err(0) => {
                let (bp0, cm0) = points[0];
                (cm0 - ((bp0.saturating_sub(bp)) as f64 / 1_000_000.0) * self.cm_per_mb).max(0.0)
            }
            Err(idx) if idx >= points.len() => {
                let (bp_last, cm_last) = points[points.len() - 1];
                cm_last + ((bp.saturating_sub(bp_last)) as f64 / 1_000_000.0) * self.cm_per_mb
            }
            Err(idx) => {
                let (bp0, cm0) = points[idx - 1];
                let (bp1, cm1) = points[idx];
                if bp1 <= bp0 {
                    cm0
                } else {
                    let frac = (bp - bp0) as f64 / (bp1 - bp0) as f64;
                    cm0 + frac * (cm1 - cm0)
                }
            }
        }
    }

    /// Monotone inverse of `interpolate_cm`: maps a genetic position `cm` back to
    /// a physical `bp` coordinate using the same anchor points and `cm_per_mb`
    /// tail extrapolation rate, ensuring identical grid `bp` boundaries across
    /// marker densities sharing the same genetic map.
    pub fn invert_cm_to_bp(&self, chrom: &str, cm: f64) -> u64 {
        let cm = cm.max(0.0);
        let Some(points) = self.chrom_points.get(chrom) else {
            return ((cm / self.cm_per_mb) * 1_000_000.0).round().max(1.0) as u64;
        };
        if points.is_empty() {
            return ((cm / self.cm_per_mb) * 1_000_000.0).round().max(1.0) as u64;
        }
        let (bp0, cm0) = points[0];
        if cm <= cm0 {
            let delta_bp = (((cm0 - cm) / self.cm_per_mb) * 1_000_000.0).round() as u64;
            return bp0.saturating_sub(delta_bp).max(1);
        }
        let (bp_last, cm_last) = points[points.len() - 1];
        if cm > cm_last {
            let delta_bp = (((cm - cm_last) / self.cm_per_mb) * 1_000_000.0).round() as u64;
            return bp_last.saturating_add(delta_bp).max(1);
        }
        let idx = points.partition_point(|&(_, c)| c < cm);
        if idx == 0 {
            return bp0.max(1);
        }
        let (b_lo, c_lo) = points[idx - 1];
        let (b_hi, c_hi) = points[idx];
        if c_hi <= c_lo || b_hi <= b_lo {
            b_lo.max(1)
        } else {
            let frac = ((cm - c_lo) / (c_hi - c_lo)).clamp(0.0, 1.0);
            b_lo.saturating_add((frac * (b_hi - b_lo) as f64).round() as u64)
                .max(1)
        }
    }
}
