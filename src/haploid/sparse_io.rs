//! Rust-native sparse binary archives (`JHIBD01` and compact `JHIBD02`) designed for
//! direct zero-loss loading by `src/hgwas`, plus optional `.tsv.gz` export.

use super::ancestry::ChromosomeAncestryBinsSparse;
use super::ibd::SparseIbdKinshipCsr;
use super::types::{AncestrySegment, DivergentSegment, DosageEncoding, HaploidIbdMode, IbdSegment};
use flate2::write::GzEncoder;
use flate2::Compression;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const JHIBD_MAGIC: &[u8; 8] = b"JHIBD01\0";
pub const JHIBD_MAGIC_V2: &[u8; 8] = b"JHIBD02\0";
pub const JHIBD_MAGIC_V3: &[u8; 8] = b"JHIBD03\0";
pub const JHIBD_MAGIC_V4: &[u8; 8] = b"JHIBD04\0";
pub const JHIBD_MAGIC_V5: &[u8; 8] = b"JHIBD05\0";
static TMP_WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Raw chunk size (1 MiB) per independent zstd frame when multi-threaded
/// archive compression is active.
const ZSTD_PARALLEL_FRAME_BYTES: usize = 1 << 20;
/// Number of segments formatted & gzip-compressed per parallel chunk.
const TSV_PARALLEL_CHUNK_ROWS: usize = 32_768;

fn sibling_temp_path(target: &Path) -> PathBuf {
    let id = TMP_WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("haploid_out");
    let tmp_name = format!(".{file_name}.tmp.{}.{id}", std::process::id());
    target.with_file_name(tmp_name)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HaploidSparsePayload {
    PairwiseIbd {
        segments: Vec<IbdSegment>,
        kinship_csr: SparseIbdKinshipCsr,
    },
    MultiParentAncestry {
        segments: Vec<AncestrySegment>,
        chrom_bins: Vec<ChromosomeAncestryBinsSparse>,
    },
}

/// Top-level Rust-native sparse archive written by `--only-ibd` and consumed by
/// `src/hgwas` and `src/haploid/post`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HaploidSparseArchive {
    pub version: u32,
    pub mode: HaploidIbdMode,
    pub target_sample_ids: Vec<String>,
    pub reference_sample_ids: Vec<String>,
    pub chrom_names: Vec<String>,
    pub payload: HaploidSparsePayload,
    /// Optional `JHIBD03` sidecar divergent (`Out-of-panel`) segments.
    /// `Some(_)` indicates divergent classification is present; `None` indicates
    /// legacy `JHIBD01`/`JHIBD02` semantics. Skipped during `JHIBD01` bincode
    /// serialization to preserve wire-level backward compatibility.
    #[serde(skip)]
    pub divergent_segments: Option<Vec<DivergentSegment>>,
}

/// Compact uncompressed header written at the start of `JHIBD02\0` archives so
/// metadata inspection (`hgwas_inspect_jhibd`, CLI validation) completes in <1 ms
/// without decompressing the zstd payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseArchiveHeaderV2 {
    pub version: u32,
    pub mode: HaploidIbdMode,
    pub target_sample_ids: Vec<String>,
    pub reference_sample_ids: Vec<String>,
    pub chrom_names: Vec<String>,
    /// True iff target sample `s` is inbred/DH (dosage weight 1.0); false for diploid (0.5/hap).
    pub target_is_inbred: Vec<bool>,
    /// Total number of non-empty Union-of-Breakpoints bins across chromosomes.
    pub n_bins: u64,
}

/// Compact zstd-compressed payload for `JHIBD02\0` archives. Multi-parent
/// ancestry stores only lossless `segments` (typically 100x smaller than
/// expanded `chrom_bins`), which both `postibd` and `hgwas` consume directly.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum HaploidSparsePayloadV2 {
    PairwiseIbd {
        segments: Vec<IbdSegment>,
        kinship_csr: SparseIbdKinshipCsr,
    },
    MultiParentAncestry {
        segments: Vec<AncestrySegment>,
    },
}

/// Compact zstd-compressed payload for `JHIBD03\0` archives. Extends `JHIBD02`
/// multi-parent ancestry with sidecar `divergent_segments` distinguishing
/// observed out-of-panel regions from pure missing/no-marker gaps.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum HaploidSparsePayloadV3 {
    PairwiseIbd {
        segments: Vec<IbdSegment>,
        kinship_csr: SparseIbdKinshipCsr,
    },
    MultiParentAncestry {
        segments: Vec<AncestrySegment>,
        divergent_segments: Vec<DivergentSegment>,
    },
}

/// Frozen binary layout for `ChromosomeAncestryBinsSparse` in `JHIBD04\0`.
/// Preserved verbatim so legacy `JHIBD04\0` archives remain 100% readable.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChromosomeAncestryBinsSparseV4 {
    chrom_idx: u16,
    n_target_samples: usize,
    n_parents: usize,
    bin_starts_bp: Vec<u64>,
    bin_ends_bp: Vec<u64>,
    bin_starts_cm: Vec<f32>,
    bin_ends_cm: Vec<f32>,
    bin_ptr: Vec<u64>,
    sample_idx: Vec<u32>,
    parent_idx: Vec<u32>,
    dosage: Vec<f32>,
}

impl From<ChromosomeAncestryBinsSparseV4> for ChromosomeAncestryBinsSparse {
    fn from(v4: ChromosomeAncestryBinsSparseV4) -> Self {
        Self {
            chrom_idx: v4.chrom_idx,
            n_target_samples: v4.n_target_samples,
            n_parents: v4.n_parents,
            bin_starts_bp: v4.bin_starts_bp,
            bin_ends_bp: v4.bin_ends_bp,
            bin_starts_cm: v4.bin_starts_cm,
            bin_ends_cm: v4.bin_ends_cm,
            bin_ptr: v4.bin_ptr,
            sample_idx: v4.sample_idx,
            parent_idx: v4.parent_idx,
            dosage: v4.dosage,
            unknown_mass: Vec::new(),
            pruned_mass: Vec::new(),
            missing_mass: Vec::new(),
        }
    }
}

/// Compact zstd-compressed payload for `JHIBD04\0` archives. Extends `JHIBD03`
/// multi-parent ancestry with soft-posterior `chrom_bins` for `hgwas` and `grm`.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum HaploidSparsePayloadV4 {
    PairwiseIbd {
        segments: Vec<IbdSegment>,
        kinship_csr: SparseIbdKinshipCsr,
    },
    MultiParentAncestry {
        segments: Vec<AncestrySegment>,
        divergent_segments: Vec<DivergentSegment>,
        chrom_bins: Vec<ChromosomeAncestryBinsSparseV4>,
    },
}

/// Frozen binary layout for legacy `JHIBD01\0` payload (no mass-conservation vectors).
#[derive(Debug, Clone, Serialize, Deserialize)]
enum HaploidSparsePayloadV1 {
    PairwiseIbd {
        segments: Vec<IbdSegment>,
        kinship_csr: SparseIbdKinshipCsr,
    },
    MultiParentAncestry {
        segments: Vec<AncestrySegment>,
        chrom_bins: Vec<ChromosomeAncestryBinsSparseV4>,
    },
}

/// Frozen binary layout for legacy `JHIBD01\0` archive.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HaploidSparseArchiveV1 {
    version: u32,
    mode: HaploidIbdMode,
    target_sample_ids: Vec<String>,
    reference_sample_ids: Vec<String>,
    chrom_names: Vec<String>,
    payload: HaploidSparsePayloadV1,
}

impl From<&ChromosomeAncestryBinsSparse> for ChromosomeAncestryBinsSparseV4 {
    fn from(cb: &ChromosomeAncestryBinsSparse) -> Self {
        Self {
            chrom_idx: cb.chrom_idx,
            n_target_samples: cb.n_target_samples,
            n_parents: cb.n_parents,
            bin_starts_bp: cb.bin_starts_bp.clone(),
            bin_ends_bp: cb.bin_ends_bp.clone(),
            bin_starts_cm: cb.bin_starts_cm.clone(),
            bin_ends_cm: cb.bin_ends_cm.clone(),
            bin_ptr: cb.bin_ptr.clone(),
            sample_idx: cb.sample_idx.clone(),
            parent_idx: cb.parent_idx.clone(),
            dosage: cb.dosage.clone(),
        }
    }
}

impl From<&HaploidSparseArchive> for HaploidSparseArchiveV1 {
    fn from(a: &HaploidSparseArchive) -> Self {
        let payload = match &a.payload {
            HaploidSparsePayload::PairwiseIbd {
                segments,
                kinship_csr,
            } => HaploidSparsePayloadV1::PairwiseIbd {
                segments: segments.clone(),
                kinship_csr: kinship_csr.clone(),
            },
            HaploidSparsePayload::MultiParentAncestry {
                segments,
                chrom_bins,
            } => HaploidSparsePayloadV1::MultiParentAncestry {
                segments: segments.clone(),
                chrom_bins: chrom_bins.iter().map(Into::into).collect(),
            },
        };
        Self {
            version: a.version,
            mode: a.mode,
            target_sample_ids: a.target_sample_ids.clone(),
            reference_sample_ids: a.reference_sample_ids.clone(),
            chrom_names: a.chrom_names.clone(),
            payload,
        }
    }
}

impl From<HaploidSparseArchiveV1> for HaploidSparseArchive {
    fn from(v1: HaploidSparseArchiveV1) -> Self {
        let payload = match v1.payload {
            HaploidSparsePayloadV1::PairwiseIbd {
                segments,
                kinship_csr,
            } => HaploidSparsePayload::PairwiseIbd {
                segments,
                kinship_csr,
            },
            HaploidSparsePayloadV1::MultiParentAncestry {
                segments,
                chrom_bins,
            } => HaploidSparsePayload::MultiParentAncestry {
                segments,
                chrom_bins: chrom_bins.into_iter().map(Into::into).collect(),
            },
        };
        Self {
            version: v1.version,
            mode: v1.mode,
            target_sample_ids: v1.target_sample_ids,
            reference_sample_ids: v1.reference_sample_ids,
            chrom_names: v1.chrom_names,
            payload,
            divergent_segments: None,
        }
    }
}

/// Soft-dosage storage encoding for `JHIBD05\0`.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum EncodedDosagesV5 {
    F32(Vec<f32>),
    /// Sum-preserving share quantization: for each `(bin, sample)`, stores the
    /// kept-founder total mass in `kept_mass_u16` (`u16` fixed-point in `[0, 1]`)
    /// and quantizes each kept founder's share within that total into `u8`
    /// integers summing strictly to `255` via the largest-remainder method.
    U8 {
        shares: Vec<u8>,
        kept_mass_u16: Vec<u16>,
    },
}

/// Compact `JHIBD05\0` soft-posterior bins with explicit per-`(bin, sample)`
/// mass-conservation arrays (`u16` fixed-point in `[0, 65535] -> [0.0, 1.0]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChromosomeAncestryBinsSparseV5 {
    chrom_idx: u16,
    n_target_samples: usize,
    n_parents: usize,
    bin_starts_bp: Vec<u64>,
    bin_ends_bp: Vec<u64>,
    bin_starts_cm: Vec<f32>,
    bin_ends_cm: Vec<f32>,
    bin_ptr: Vec<u64>,
    sample_idx: Vec<u32>,
    parent_idx: Vec<u32>,
    dosages: EncodedDosagesV5,
    unknown_mass_u16: Vec<u16>,
    pruned_mass_u16: Vec<u16>,
    missing_mass_u16: Vec<u16>,
}

#[inline]
fn f32_mass_to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u16
}

#[inline]
fn u16_mass_to_f32(q: u16) -> f32 {
    q as f32 / 65535.0
}

/// Quantize a non-negative slice of kept-founder dosages for one `(bin, sample)`
/// into `u8` shares that sum strictly to `255` using the largest-remainder
/// (Hamilton) method, returning the quantized total kept mass as `u16`.
fn quantize_sample_shares_u8(dosages: &[f32], out_shares: &mut [u8]) -> u16 {
    debug_assert_eq!(dosages.len(), out_shares.len());
    let total: f64 = dosages.iter().map(|&d| (d as f64).max(0.0)).sum();
    if total <= 0.0 || dosages.is_empty() {
        out_shares.fill(0);
        return 0;
    }
    let total_u16 = f32_mass_to_u16(total as f32);
    if dosages.len() == 1 {
        out_shares[0] = 255;
        return total_u16;
    }
    let mut sum_floor: u32 = 0;
    let mut remainders: Vec<(f64, usize)> = Vec::with_capacity(dosages.len());
    for (i, &d) in dosages.iter().enumerate() {
        let scaled = ((d as f64).max(0.0) / total) * 255.0;
        let fl = scaled.floor().min(255.0) as u8;
        out_shares[i] = fl;
        sum_floor += fl as u32;
        remainders.push((scaled - fl as f64, i));
    }
    let deficit = 255u32.saturating_sub(sum_floor) as usize;
    if deficit > 0 {
        remainders.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, idx) in remainders.iter().take(deficit) {
            out_shares[idx] = out_shares[idx].saturating_add(1);
        }
    }
    total_u16
}

impl ChromosomeAncestryBinsSparseV5 {
    fn from_sparse(cb: &ChromosomeAncestryBinsSparse, encoding: DosageEncoding) -> Self {
        let dosages = match encoding {
            DosageEncoding::F32 => EncodedDosagesV5::F32(cb.dosage.clone()),
            DosageEncoding::U8 => {
                let n_bins = cb.bin_starts_bp.len();
                let n_samples = cb.n_target_samples;
                let mut shares = vec![0u8; cb.dosage.len()];
                let mut kept_mass_u16 = vec![0u16; n_bins * n_samples];
                for b in 0..n_bins {
                    let lo = cb.bin_ptr[b] as usize;
                    let hi = cb.bin_ptr[b + 1] as usize;
                    let base = b * n_samples;
                    let mut cur = lo;
                    while cur < hi {
                        let s = cb.sample_idx[cur] as usize;
                        let mut end = cur + 1;
                        while end < hi && cb.sample_idx[end] as usize == s {
                            end += 1;
                        }
                        let q_tot =
                            quantize_sample_shares_u8(&cb.dosage[cur..end], &mut shares[cur..end]);
                        if s < n_samples {
                            kept_mass_u16[base + s] = q_tot;
                        }
                        cur = end;
                    }
                }
                EncodedDosagesV5::U8 {
                    shares,
                    kept_mass_u16,
                }
            }
        };
        Self {
            chrom_idx: cb.chrom_idx,
            n_target_samples: cb.n_target_samples,
            n_parents: cb.n_parents,
            bin_starts_bp: cb.bin_starts_bp.clone(),
            bin_ends_bp: cb.bin_ends_bp.clone(),
            bin_starts_cm: cb.bin_starts_cm.clone(),
            bin_ends_cm: cb.bin_ends_cm.clone(),
            bin_ptr: cb.bin_ptr.clone(),
            sample_idx: cb.sample_idx.clone(),
            parent_idx: cb.parent_idx.clone(),
            dosages,
            unknown_mass_u16: cb
                .unknown_mass
                .iter()
                .copied()
                .map(f32_mass_to_u16)
                .collect(),
            pruned_mass_u16: cb
                .pruned_mass
                .iter()
                .copied()
                .map(f32_mass_to_u16)
                .collect(),
            missing_mass_u16: cb
                .missing_mass
                .iter()
                .copied()
                .map(f32_mass_to_u16)
                .collect(),
        }
    }

    fn try_into_sparse(self) -> Result<ChromosomeAncestryBinsSparse, String> {
        let n_bins = self.bin_starts_bp.len();
        let n_samples = self.n_target_samples;
        if self.bin_ends_bp.len() != n_bins || self.bin_ptr.len() != n_bins + 1 {
            return Err(format!(
                "inconsistent bin metadata lengths (starts={n_bins}, ends={}, bin_ptr={})",
                self.bin_ends_bp.len(),
                self.bin_ptr.len()
            ));
        }
        let expected_cells = n_bins.checked_mul(n_samples).ok_or_else(|| {
            format!("bin x sample cell count overflow (n_bins={n_bins}, n_samples={n_samples})")
        })?;
        if self.unknown_mass_u16.len() != expected_cells {
            return Err(format!(
                "invalid unknown_mass_u16 length={} (expected n_bins * n_samples = {expected_cells})",
                self.unknown_mass_u16.len()
            ));
        }
        if self.pruned_mass_u16.len() != expected_cells {
            return Err(format!(
                "invalid pruned_mass_u16 length={} (expected n_bins * n_samples = {expected_cells})",
                self.pruned_mass_u16.len()
            ));
        }
        if self.missing_mass_u16.len() != expected_cells {
            return Err(format!(
                "invalid missing_mass_u16 length={} (expected n_bins * n_samples = {expected_cells})",
                self.missing_mass_u16.len()
            ));
        }
        let nnz = self.sample_idx.len();
        if self.parent_idx.len() != nnz {
            return Err(format!(
                "mismatched sparse vector lengths (sample_idx={nnz}, parent_idx={})",
                self.parent_idx.len()
            ));
        }
        if self.bin_ptr[0] != 0 || self.bin_ptr[n_bins] as usize != nnz {
            return Err(format!(
                "invalid bin_ptr boundaries: start={}, end={} (expected 0..={nnz})",
                self.bin_ptr[0], self.bin_ptr[n_bins]
            ));
        }
        for b in 0..n_bins {
            let lo = self.bin_ptr[b] as usize;
            let hi = self.bin_ptr[b + 1] as usize;
            if lo > hi || hi > nnz {
                return Err(format!(
                    "bin[{b}] has out-of-range bin_ptr=({lo}, {hi}) (expected <= {nnz})"
                ));
            }
        }
        let dosage = match self.dosages {
            EncodedDosagesV5::F32(v) => {
                if v.len() != nnz {
                    return Err(format!(
                        "mismatched F32 dosage length={} (expected {nnz})",
                        v.len()
                    ));
                }
                v
            }
            EncodedDosagesV5::U8 {
                shares,
                kept_mass_u16,
            } => {
                if shares.len() != nnz {
                    return Err(format!(
                        "mismatched U8 shares length={} (expected {nnz})",
                        shares.len()
                    ));
                }
                if kept_mass_u16.len() != expected_cells {
                    return Err(format!(
                        "invalid kept_mass_u16 length={} (expected n_bins * n_samples = {expected_cells})",
                        kept_mass_u16.len()
                    ));
                }
                let mut out = vec![0.0_f32; nnz];
                for b in 0..n_bins {
                    let lo = self.bin_ptr[b] as usize;
                    let hi = self.bin_ptr[b + 1] as usize;
                    let base = b * n_samples;
                    for idx in lo..hi {
                        let s = self.sample_idx[idx] as usize;
                        if s >= n_samples {
                            return Err(format!(
                                "entry[{idx}] has out-of-range sample_idx={s} (expected < {n_samples})"
                            ));
                        }
                        let tot = u16_mass_to_f32(kept_mass_u16[base + s]);
                        out[idx] = tot * (shares[idx] as f32 / 255.0);
                    }
                }
                out
            }
        };
        Ok(ChromosomeAncestryBinsSparse {
            chrom_idx: self.chrom_idx,
            n_target_samples: self.n_target_samples,
            n_parents: self.n_parents,
            bin_starts_bp: self.bin_starts_bp,
            bin_ends_bp: self.bin_ends_bp,
            bin_starts_cm: self.bin_starts_cm,
            bin_ends_cm: self.bin_ends_cm,
            bin_ptr: self.bin_ptr,
            sample_idx: self.sample_idx,
            parent_idx: self.parent_idx,
            dosage,
            unknown_mass: self
                .unknown_mass_u16
                .into_iter()
                .map(u16_mass_to_f32)
                .collect(),
            pruned_mass: self
                .pruned_mass_u16
                .into_iter()
                .map(u16_mass_to_f32)
                .collect(),
            missing_mass: self
                .missing_mass_u16
                .into_iter()
                .map(u16_mass_to_f32)
                .collect(),
        })
    }
}

/// Compact zstd-compressed payload for `JHIBD05\0` archives.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum HaploidSparsePayloadV5 {
    PairwiseIbd {
        segments: Vec<IbdSegment>,
        kinship_csr: SparseIbdKinshipCsr,
    },
    MultiParentAncestry {
        segments: Vec<AncestrySegment>,
        divergent_segments: Vec<DivergentSegment>,
        chrom_bins: Vec<ChromosomeAncestryBinsSparseV5>,
    },
}

/// Lightweight metadata returned by `inspect_sparse_archive_meta` without
/// materializing large `chrom_bins` matrices.
#[derive(Debug, Clone)]
pub struct SparseArchiveMeta {
    pub version: u32,
    pub mode: HaploidIbdMode,
    pub target_sample_ids: Vec<String>,
    pub reference_sample_ids: Vec<String>,
    pub chrom_names: Vec<String>,
    pub n_bins: usize,
}

/// Low-memory representation of a MultiParentAncestry `.jhibd` archive (works
/// transparently for legacy `JHIBD01\0`, `JHIBD02\0`, and `JHIBD03\0` files).
#[derive(Debug, Clone)]
pub struct AncestrySegmentsArchive {
    pub version: u32,
    pub mode: HaploidIbdMode,
    pub target_sample_ids: Vec<String>,
    pub reference_sample_ids: Vec<String>,
    pub chrom_names: Vec<String>,
    pub target_is_inbred: Vec<bool>,
    pub segments: Vec<AncestrySegment>,
    /// Panel-divergent (`Out-of-panel`) uncalled intervals (`JHIBD03\0` only).
    pub divergent_segments: Vec<DivergentSegment>,
    /// True iff this archive distinguishes `Out-of-panel` from `Missing/No-data`.
    pub has_divergent_classification: bool,
    /// Only populated for synthetic `JHIBD01` archives that have empty `segments`
    /// and non-empty `chrom_bins`.
    pub fallback_chrom_bins: Vec<ChromosomeAncestryBinsSparse>,
}

/// Prefix of `HaploidSparseArchive` up to `chrom_names`, matching bincode's
/// sequential field layout in `JHIBD01\0` so we can read header + `segments`
/// and stop immediately before the multi-GB `chrom_bins` vector.
#[derive(Debug, Deserialize)]
struct LegacyArchivePrefix {
    version: u32,
    mode: HaploidIbdMode,
    target_sample_ids: Vec<String>,
    reference_sample_ids: Vec<String>,
    chrom_names: Vec<String>,
}

/// Infer per-sample inbred flags from `segments` when reading legacy `JHIBD01`
/// archives that did not record `target_is_inbred` explicitly.
pub fn infer_target_is_inbred_from_segments(
    n_samples: usize,
    segments: &[AncestrySegment],
) -> Vec<bool> {
    let mut is_inbred = vec![true; n_samples];
    for seg in segments {
        let s = seg.target_sample as usize;
        if s < n_samples && seg.hap > 0 {
            is_inbred[s] = false;
        }
    }
    is_inbred
}

/// Count the exact number of non-empty Union-of-Breakpoints bins represented by
/// `segments` across `n_chroms` chromosomes (matching
/// `build_union_breakpoint_sparse_matrix`).
pub fn count_union_breakpoint_bins(n_chroms: usize, segments: &[AncestrySegment]) -> usize {
    if n_chroms == 0 || segments.is_empty() {
        return 0;
    }
    let mut events_by_chrom: Vec<Vec<(u64, i32)>> = vec![Vec::new(); n_chroms];
    for seg in segments {
        let c = seg.chrom_idx as usize;
        if c < n_chroms && seg.end_bp >= seg.start_bp {
            events_by_chrom[c].push((seg.start_bp, 1));
            events_by_chrom[c].push((seg.end_bp.saturating_add(1), -1));
        }
    }
    events_by_chrom
        .into_par_iter()
        .map(|mut evs| {
            if evs.is_empty() {
                return 0usize;
            }
            evs.sort_unstable_by_key(|&(bp, _)| bp);
            let mut active: i64 = 0;
            let mut n_bins = 0usize;
            let mut i = 0usize;
            let len = evs.len();
            while i < len {
                let bp = evs[i].0;
                while i < len && evs[i].0 == bp {
                    active += evs[i].1 as i64;
                    i += 1;
                }
                if i < len && active > 0 {
                    n_bins += 1;
                }
            }
            n_bins
        })
        .sum()
}

/// Bounded-memory chunked parallel zstd writer that emits standard RFC 8878
/// concatenated zstd frames (transparently decoded by `zstd::stream::Decoder`).
///
/// Memory footprint: buffers up to `2 * threads` raw 1 MiB chunks before
/// dispatching a parallel batch; each raw chunk is dropped immediately after
/// its frame finishes compressing, so peak staging is roughly `2 * threads MiB`
/// for compressible data (up to `~4 * threads MiB` worst-case on incompressible
/// input), plus the 1 MiB `BufWriter` and per-worker zstd compression contexts.
struct ParallelZstdFrameWriter<W: Write> {
    inner: W,
    level: i32,
    batch_cap: usize,
    current: Vec<u8>,
    pending: Vec<Vec<u8>>,
}

impl<W: Write> ParallelZstdFrameWriter<W> {
    fn new(inner: W, level: i32, threads: usize) -> Self {
        let batch_cap = (threads.max(1) * 2).max(2);
        Self {
            inner,
            level,
            batch_cap,
            current: Vec::with_capacity(ZSTD_PARALLEL_FRAME_BYTES),
            pending: Vec::with_capacity(batch_cap),
        }
    }

    fn flush_pending_batch(&mut self) -> io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let level = self.level;
        let batch = std::mem::replace(&mut self.pending, Vec::with_capacity(self.batch_cap));
        let frames: Vec<io::Result<Vec<u8>>> = batch
            .into_par_iter()
            .map(|raw| {
                let compressed = zstd::bulk::compress(&raw, level);
                drop(raw);
                compressed
            })
            .collect();
        for frame_res in frames {
            let frame = frame_res?;
            self.inner.write_all(&frame)?;
        }
        Ok(())
    }

    fn finish(mut self) -> io::Result<W> {
        if !self.current.is_empty() {
            let tail = std::mem::take(&mut self.current);
            self.pending.push(tail);
        }
        self.flush_pending_batch()?;
        self.inner.flush()?;
        Ok(self.inner)
    }
}

impl<W: Write> Write for ParallelZstdFrameWriter<W> {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let total = buf.len();
        while !buf.is_empty() {
            let space = ZSTD_PARALLEL_FRAME_BYTES.saturating_sub(self.current.len());
            let take = buf.len().min(space);
            self.current.extend_from_slice(&buf[..take]);
            buf = &buf[take..];
            if self.current.len() >= ZSTD_PARALLEL_FRAME_BYTES {
                let full = std::mem::replace(
                    &mut self.current,
                    Vec::with_capacity(ZSTD_PARALLEL_FRAME_BYTES),
                );
                self.pending.push(full);
                if self.pending.len() >= self.batch_cap {
                    self.flush_pending_batch()?;
                }
            }
        }
        Ok(total)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_pending_batch()?;
        self.inner.flush()
    }
}

/// Write a `HaploidSparseArchive` atomically to `path` via a same-directory
/// temporary file. Multi-parent ancestry archives with segments are stored in
/// the compact `JHIBD02\0` format (uncompressed header + zstd segments, no
/// redundant expanded `chrom_bins`), while synthetic bin-only archives fall
/// back to `JHIBD01\0`.
pub fn write_sparse_archive(path: &Path, archive: &HaploidSparseArchive) -> Result<(), String> {
    write_sparse_archive_with_threads(path, archive, 1)
}

/// Multi-threaded variant of `write_sparse_archive`. When `threads > 1`,
/// compresses 1 MiB chunks into standard concatenated zstd frames in parallel
/// on the active Rayon thread pool.
pub fn write_sparse_archive_with_threads(
    path: &Path,
    archive: &HaploidSparseArchive,
    threads: usize,
) -> Result<(), String> {
    match &archive.payload {
        HaploidSparsePayload::MultiParentAncestry {
            segments,
            chrom_bins,
        } if segments.is_empty() && !chrom_bins.is_empty() => {
            write_sparse_archive_v1_with_threads(path, archive, threads)
        }
        HaploidSparsePayload::MultiParentAncestry {
            segments,
            chrom_bins,
        } => {
            let target_is_inbred =
                infer_target_is_inbred_from_segments(archive.target_sample_ids.len(), segments);
            let n_bins: u64 = if !chrom_bins.is_empty() {
                chrom_bins
                    .iter()
                    .map(|cb| cb.bin_starts_bp.len() as u64)
                    .sum()
            } else {
                count_union_breakpoint_bins(archive.chrom_names.len(), segments) as u64
            };
            if let Some(ref divs) = archive.divergent_segments {
                write_sparse_archive_v3_with_threads(
                    path,
                    archive,
                    divs,
                    &target_is_inbred,
                    n_bins,
                    threads,
                )
            } else {
                write_sparse_archive_v2_with_threads(
                    path,
                    archive,
                    &target_is_inbred,
                    n_bins,
                    threads,
                )
            }
        }
        HaploidSparsePayload::PairwiseIbd { .. } => {
            write_sparse_archive_v2_with_threads(path, archive, &[], 0, threads)
        }
    }
}

/// Write legacy `JHIBD01\0` format verbatim (retained for synthetic bin-only
/// test fixtures and backward-compatibility round-trip tests).
pub fn write_sparse_archive_v1_with_threads(
    path: &Path,
    archive: &HaploidSparseArchive,
    threads: usize,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create output directory {}: {err}", parent.display()))?;
        }
    }
    let tmp_path = sibling_temp_path(path);
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path).map_err(|err| {
            format!(
                "create sparse IBD temp output {}: {err}",
                tmp_path.display()
            )
        })?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer
            .write_all(JHIBD_MAGIC)
            .map_err(|err| format!("write magic header to {}: {err}", tmp_path.display()))?;
        let archive_v1 = HaploidSparseArchiveV1::from(archive);
        if threads > 1 {
            let mut encoder = ParallelZstdFrameWriter::new(writer, 3, threads);
            bincode::serialize_into(&mut encoder, &archive_v1).map_err(|err| {
                format!("serialize sparse IBD archive {}: {err}", tmp_path.display())
            })?;
            encoder.finish().map_err(|err| {
                format!("finish parallel zstd stream {}: {err}", tmp_path.display())
            })?;
        } else {
            let mut encoder = zstd::stream::Encoder::new(writer, 3)
                .map_err(|err| format!("init zstd encoder for {}: {err}", tmp_path.display()))?;
            bincode::serialize_into(&mut encoder, &archive_v1).map_err(|err| {
                format!("serialize sparse IBD archive {}: {err}", tmp_path.display())
            })?;
            let mut inner = encoder
                .finish()
                .map_err(|err| format!("finish zstd stream {}: {err}", tmp_path.display()))?;
            inner
                .flush()
                .map_err(|err| format!("flush sparse IBD output {}: {err}", tmp_path.display()))?;
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "finalize sparse IBD archive {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Write compact `JHIBD02\0` format: uncompressed `SparseArchiveHeaderV2`
/// followed by zstd-compressed `HaploidSparsePayloadV2` (segments only for
/// MultiParentAncestry, omitting redundant expanded `chrom_bins`).
pub fn write_sparse_archive_v2_with_threads(
    path: &Path,
    archive: &HaploidSparseArchive,
    target_is_inbred: &[bool],
    n_bins: u64,
    threads: usize,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create output directory {}: {err}", parent.display()))?;
        }
    }
    let header = SparseArchiveHeaderV2 {
        version: 2,
        mode: archive.mode,
        target_sample_ids: archive.target_sample_ids.clone(),
        reference_sample_ids: archive.reference_sample_ids.clone(),
        chrom_names: archive.chrom_names.clone(),
        target_is_inbred: if target_is_inbred.len() == archive.target_sample_ids.len() {
            target_is_inbred.to_vec()
        } else {
            vec![true; archive.target_sample_ids.len()]
        },
        n_bins,
    };
    let tmp_path = sibling_temp_path(path);
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path).map_err(|err| {
            format!(
                "create sparse IBD temp output {}: {err}",
                tmp_path.display()
            )
        })?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer
            .write_all(JHIBD_MAGIC_V2)
            .map_err(|err| format!("write magic header to {}: {err}", tmp_path.display()))?;
        bincode::serialize_into(&mut writer, &header)
            .map_err(|err| format!("serialize JHIBD02 header {}: {err}", tmp_path.display()))?;
        let serialize_payload = |enc: &mut dyn Write| -> Result<(), String> {
            match &archive.payload {
                HaploidSparsePayload::PairwiseIbd {
                    segments,
                    kinship_csr,
                } => {
                    // Tag 0u32 matches HaploidSparsePayloadV2::PairwiseIbd.
                    bincode::serialize_into(&mut *enc, &0u32)
                        .and_then(|()| bincode::serialize_into(&mut *enc, segments))
                        .and_then(|()| bincode::serialize_into(&mut *enc, kinship_csr))
                        .map_err(|err| {
                            format!(
                                "serialize JHIBD02 PairwiseIbd {}: {err}",
                                tmp_path.display()
                            )
                        })
                }
                HaploidSparsePayload::MultiParentAncestry { segments, .. } => {
                    // Tag 1u32 matches HaploidSparsePayloadV2::MultiParentAncestry.
                    bincode::serialize_into(&mut *enc, &1u32)
                        .and_then(|()| bincode::serialize_into(&mut *enc, segments))
                        .map_err(|err| {
                            format!(
                                "serialize JHIBD02 MultiParentAncestry {}: {err}",
                                tmp_path.display()
                            )
                        })
                }
            }
        };
        if threads > 1 {
            let mut encoder = ParallelZstdFrameWriter::new(writer, 3, threads);
            serialize_payload(&mut encoder)?;
            encoder.finish().map_err(|err| {
                format!("finish parallel zstd stream {}: {err}", tmp_path.display())
            })?;
        } else {
            let mut encoder = zstd::stream::Encoder::new(writer, 3)
                .map_err(|err| format!("init zstd encoder for {}: {err}", tmp_path.display()))?;
            serialize_payload(&mut encoder)?;
            let mut inner = encoder
                .finish()
                .map_err(|err| format!("finish zstd stream {}: {err}", tmp_path.display()))?;
            inner
                .flush()
                .map_err(|err| format!("flush sparse IBD output {}: {err}", tmp_path.display()))?;
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "finalize sparse IBD archive {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Write compact `JHIBD03\0` format for MultiParentAncestry: uncompressed
/// `SparseArchiveHeaderV2` (`version = 3`) followed by zstd-compressed
/// `HaploidSparsePayloadV3` (`segments` + sidecar `divergent_segments`).
pub fn write_sparse_archive_v3_with_threads(
    path: &Path,
    archive: &HaploidSparseArchive,
    divergent_segments: &[DivergentSegment],
    target_is_inbred: &[bool],
    n_bins: u64,
    threads: usize,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create output directory {}: {err}", parent.display()))?;
        }
    }
    let header = SparseArchiveHeaderV2 {
        version: 3,
        mode: archive.mode,
        target_sample_ids: archive.target_sample_ids.clone(),
        reference_sample_ids: archive.reference_sample_ids.clone(),
        chrom_names: archive.chrom_names.clone(),
        target_is_inbred: if target_is_inbred.len() == archive.target_sample_ids.len() {
            target_is_inbred.to_vec()
        } else {
            vec![true; archive.target_sample_ids.len()]
        },
        n_bins,
    };
    let tmp_path = sibling_temp_path(path);
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path).map_err(|err| {
            format!(
                "create sparse IBD temp output {}: {err}",
                tmp_path.display()
            )
        })?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer
            .write_all(JHIBD_MAGIC_V3)
            .map_err(|err| format!("write magic header to {}: {err}", tmp_path.display()))?;
        bincode::serialize_into(&mut writer, &header)
            .map_err(|err| format!("serialize JHIBD03 header {}: {err}", tmp_path.display()))?;
        let serialize_payload = |enc: &mut dyn Write| -> Result<(), String> {
            match &archive.payload {
                HaploidSparsePayload::PairwiseIbd {
                    segments,
                    kinship_csr,
                } => bincode::serialize_into(&mut *enc, &0u32)
                    .and_then(|()| bincode::serialize_into(&mut *enc, segments))
                    .and_then(|()| bincode::serialize_into(&mut *enc, kinship_csr))
                    .map_err(|err| {
                        format!(
                            "serialize JHIBD03 PairwiseIbd {}: {err}",
                            tmp_path.display()
                        )
                    }),
                HaploidSparsePayload::MultiParentAncestry { segments, .. } => {
                    bincode::serialize_into(&mut *enc, &1u32)
                        .and_then(|()| bincode::serialize_into(&mut *enc, segments))
                        .and_then(|()| bincode::serialize_into(&mut *enc, divergent_segments))
                        .map_err(|err| {
                            format!(
                                "serialize JHIBD03 MultiParentAncestry {}: {err}",
                                tmp_path.display()
                            )
                        })
                }
            }
        };
        if threads > 1 {
            let mut encoder = ParallelZstdFrameWriter::new(writer, 3, threads);
            serialize_payload(&mut encoder)?;
            encoder.finish().map_err(|err| {
                format!("finish parallel zstd stream {}: {err}", tmp_path.display())
            })?;
        } else {
            let mut encoder = zstd::stream::Encoder::new(writer, 3)
                .map_err(|err| format!("init zstd encoder for {}: {err}", tmp_path.display()))?;
            serialize_payload(&mut encoder)?;
            let mut inner = encoder
                .finish()
                .map_err(|err| format!("finish zstd stream {}: {err}", tmp_path.display()))?;
            inner
                .flush()
                .map_err(|err| format!("flush sparse IBD output {}: {err}", tmp_path.display()))?;
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "finalize sparse IBD archive {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Write compact `JHIBD04\0` format for MultiParentAncestry with soft-posterior
/// `chrom_bins`: uncompressed `SparseArchiveHeaderV2` (`version = 4`) followed
/// by zstd-compressed `HaploidSparsePayloadV4` (`segments`, `divergent_segments`, `chrom_bins`).
pub fn write_sparse_archive_v4_with_threads(
    path: &Path,
    archive: &HaploidSparseArchive,
    divergent_segments: &[DivergentSegment],
    target_is_inbred: &[bool],
    n_bins: u64,
    threads: usize,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create output directory {}: {err}", parent.display()))?;
        }
    }
    let header = SparseArchiveHeaderV2 {
        version: 4,
        mode: archive.mode,
        target_sample_ids: archive.target_sample_ids.clone(),
        reference_sample_ids: archive.reference_sample_ids.clone(),
        chrom_names: archive.chrom_names.clone(),
        target_is_inbred: if target_is_inbred.len() == archive.target_sample_ids.len() {
            target_is_inbred.to_vec()
        } else {
            vec![true; archive.target_sample_ids.len()]
        },
        n_bins,
    };
    let tmp_path = sibling_temp_path(path);
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path).map_err(|err| {
            format!(
                "create sparse IBD temp output {}: {err}",
                tmp_path.display()
            )
        })?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer
            .write_all(JHIBD_MAGIC_V4)
            .map_err(|err| format!("write magic header to {}: {err}", tmp_path.display()))?;
        bincode::serialize_into(&mut writer, &header)
            .map_err(|err| format!("serialize JHIBD04 header {}: {err}", tmp_path.display()))?;
        let serialize_payload = |enc: &mut dyn Write| -> Result<(), String> {
            match &archive.payload {
                HaploidSparsePayload::PairwiseIbd {
                    segments,
                    kinship_csr,
                } => bincode::serialize_into(&mut *enc, &0u32)
                    .and_then(|()| bincode::serialize_into(&mut *enc, segments))
                    .and_then(|()| bincode::serialize_into(&mut *enc, kinship_csr))
                    .map_err(|err| {
                        format!(
                            "serialize JHIBD04 PairwiseIbd {}: {err}",
                            tmp_path.display()
                        )
                    }),
                HaploidSparsePayload::MultiParentAncestry {
                    segments,
                    chrom_bins,
                } => {
                    let bins_v4: Vec<ChromosomeAncestryBinsSparseV4> = chrom_bins
                        .iter()
                        .map(|cb| ChromosomeAncestryBinsSparseV4 {
                            chrom_idx: cb.chrom_idx,
                            n_target_samples: cb.n_target_samples,
                            n_parents: cb.n_parents,
                            bin_starts_bp: cb.bin_starts_bp.clone(),
                            bin_ends_bp: cb.bin_ends_bp.clone(),
                            bin_starts_cm: cb.bin_starts_cm.clone(),
                            bin_ends_cm: cb.bin_ends_cm.clone(),
                            bin_ptr: cb.bin_ptr.clone(),
                            sample_idx: cb.sample_idx.clone(),
                            parent_idx: cb.parent_idx.clone(),
                            dosage: cb.dosage.clone(),
                        })
                        .collect();
                    bincode::serialize_into(&mut *enc, &1u32)
                        .and_then(|()| bincode::serialize_into(&mut *enc, segments))
                        .and_then(|()| bincode::serialize_into(&mut *enc, divergent_segments))
                        .and_then(|()| bincode::serialize_into(&mut *enc, &bins_v4))
                        .map_err(|err| {
                            format!(
                                "serialize JHIBD04 MultiParentAncestry {}: {err}",
                                tmp_path.display()
                            )
                        })
                }
            }
        };
        if threads > 1 {
            let mut encoder = ParallelZstdFrameWriter::new(writer, 3, threads);
            serialize_payload(&mut encoder)?;
            encoder.finish().map_err(|err| {
                format!("finish parallel zstd stream {}: {err}", tmp_path.display())
            })?;
        } else {
            let mut encoder = zstd::stream::Encoder::new(writer, 3)
                .map_err(|err| format!("init zstd encoder for {}: {err}", tmp_path.display()))?;
            serialize_payload(&mut encoder)?;
            let mut inner = encoder
                .finish()
                .map_err(|err| format!("finish zstd stream {}: {err}", tmp_path.display()))?;
            inner
                .flush()
                .map_err(|err| format!("flush sparse IBD output {}: {err}", tmp_path.display()))?;
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "finalize sparse IBD archive {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Write compact `JHIBD05\0` format for MultiParentAncestry with soft-posterior
/// `chrom_bins` (`F32` or `U8` dosage encoding) and per-`(bin, sample)` mass-conservation
/// arrays (`unknown_mass`, `pruned_mass`, `missing_mass`).
pub fn write_sparse_archive_v5_with_threads(
    path: &Path,
    archive: &HaploidSparseArchive,
    divergent_segments: &[DivergentSegment],
    target_is_inbred: &[bool],
    n_bins: u64,
    dosage_encoding: DosageEncoding,
    threads: usize,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create output directory {}: {err}", parent.display()))?;
        }
    }
    let header = SparseArchiveHeaderV2 {
        version: 5,
        mode: archive.mode,
        target_sample_ids: archive.target_sample_ids.clone(),
        reference_sample_ids: archive.reference_sample_ids.clone(),
        chrom_names: archive.chrom_names.clone(),
        target_is_inbred: if target_is_inbred.len() == archive.target_sample_ids.len() {
            target_is_inbred.to_vec()
        } else {
            vec![true; archive.target_sample_ids.len()]
        },
        n_bins,
    };
    let tmp_path = sibling_temp_path(path);
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path).map_err(|err| {
            format!(
                "create sparse IBD temp output {}: {err}",
                tmp_path.display()
            )
        })?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        writer
            .write_all(JHIBD_MAGIC_V5)
            .map_err(|err| format!("write magic header to {}: {err}", tmp_path.display()))?;
        bincode::serialize_into(&mut writer, &header)
            .map_err(|err| format!("serialize JHIBD05 header {}: {err}", tmp_path.display()))?;
        let serialize_payload = |enc: &mut dyn Write| -> Result<(), String> {
            match &archive.payload {
                HaploidSparsePayload::PairwiseIbd {
                    segments,
                    kinship_csr,
                } => bincode::serialize_into(&mut *enc, &0u32)
                    .and_then(|()| bincode::serialize_into(&mut *enc, segments))
                    .and_then(|()| bincode::serialize_into(&mut *enc, kinship_csr))
                    .map_err(|err| {
                        format!(
                            "serialize JHIBD05 PairwiseIbd {}: {err}",
                            tmp_path.display()
                        )
                    }),
                HaploidSparsePayload::MultiParentAncestry {
                    segments,
                    chrom_bins,
                } => {
                    let bins_v5: Vec<ChromosomeAncestryBinsSparseV5> = chrom_bins
                        .iter()
                        .map(|cb| ChromosomeAncestryBinsSparseV5::from_sparse(cb, dosage_encoding))
                        .collect();
                    bincode::serialize_into(&mut *enc, &1u32)
                        .and_then(|()| bincode::serialize_into(&mut *enc, segments))
                        .and_then(|()| bincode::serialize_into(&mut *enc, divergent_segments))
                        .and_then(|()| bincode::serialize_into(&mut *enc, &bins_v5))
                        .map_err(|err| {
                            format!(
                                "serialize JHIBD05 MultiParentAncestry {}: {err}",
                                tmp_path.display()
                            )
                        })
                }
            }
        };
        if threads > 1 {
            let mut encoder = ParallelZstdFrameWriter::new(writer, 3, threads);
            serialize_payload(&mut encoder)?;
            encoder.finish().map_err(|err| {
                format!("finish parallel zstd stream {}: {err}", tmp_path.display())
            })?;
        } else {
            let mut encoder = zstd::stream::Encoder::new(writer, 3)
                .map_err(|err| format!("init zstd encoder for {}: {err}", tmp_path.display()))?;
            serialize_payload(&mut encoder)?;
            let mut inner = encoder
                .finish()
                .map_err(|err| format!("finish zstd stream {}: {err}", tmp_path.display()))?;
            inner
                .flush()
                .map_err(|err| format!("flush sparse IBD output {}: {err}", tmp_path.display()))?;
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "finalize sparse IBD archive {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Fast metadata inspection for `.jhibd` archives:
/// - `JHIBD02\0`..`JHIBD05\0`: reads only the uncompressed header (<1 ms, zero zstd work).
/// - `JHIBD01\0`: reads header + `segments` only and stops before `chrom_bins`.
pub fn inspect_sparse_archive_meta(path: &Path) -> Result<SparseArchiveMeta, String> {
    let file = File::open(path)
        .map_err(|err| format!("open sparse IBD archive {}: {err}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|err| format!("read magic header from {}: {err}", path.display()))?;
    if &magic == JHIBD_MAGIC_V2
        || &magic == JHIBD_MAGIC_V3
        || &magic == JHIBD_MAGIC_V4
        || &magic == JHIBD_MAGIC_V5
    {
        let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader)
            .map_err(|err| format!("deserialize JHIBD header {}: {err}", path.display()))?;
        return Ok(SparseArchiveMeta {
            version: hdr.version,
            mode: hdr.mode,
            target_sample_ids: hdr.target_sample_ids,
            reference_sample_ids: hdr.reference_sample_ids,
            chrom_names: hdr.chrom_names,
            n_bins: hdr.n_bins as usize,
        });
    }
    if &magic != JHIBD_MAGIC {
        return Err(format!(
            "invalid JHIBD magic header in {}: expected {:?}, {:?}, or {:?}, got {:?}",
            path.display(),
            JHIBD_MAGIC,
            JHIBD_MAGIC_V2,
            JHIBD_MAGIC_V3,
            magic
        ));
    }
    let anc = read_ancestry_segments_archive(path)?;
    let n_bins = if !anc.segments.is_empty() {
        count_union_breakpoint_bins(anc.chrom_names.len(), &anc.segments)
    } else {
        anc.fallback_chrom_bins
            .iter()
            .map(|cb| cb.bin_starts_bp.len())
            .sum()
    };
    Ok(SparseArchiveMeta {
        version: anc.version,
        mode: anc.mode,
        target_sample_ids: anc.target_sample_ids,
        reference_sample_ids: anc.reference_sample_ids,
        chrom_names: anc.chrom_names,
        n_bins,
    })
}

/// Low-memory reader for `MultiParentAncestry` `.jhibd` archives (used by both
/// `src/stats/hgwas.rs` and `src/haploid/post.rs`).
///
/// - On `JHIBD02\0`: reads compact header + zstd `segments` directly.
/// - On `JHIBD01\0`: reads header + `segments` from the zstd stream and stops
///   immediately before the multi-GB `chrom_bins` vector whenever `segments` is
///   non-empty (falling back to `chrom_bins` only for synthetic bin-only files).
pub fn read_ancestry_segments_archive(path: &Path) -> Result<AncestrySegmentsArchive, String> {
    let file = File::open(path)
        .map_err(|err| format!("open sparse IBD archive {}: {err}", path.display()))?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|err| format!("read magic header from {}: {err}", path.display()))?;

    if &magic == JHIBD_MAGIC_V5 {
        let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader)
            .map_err(|err| format!("deserialize JHIBD05 header {}: {err}", path.display()))?;
        if hdr.mode != HaploidIbdMode::MultiParentAncestry {
            return Err(format!(
                "input .jhibd archive is in {:?} mode; expected MultiParentAncestry",
                hdr.mode
            ));
        }
        let mut decoder = zstd::stream::Decoder::new(reader)
            .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
        let payload: HaploidSparsePayloadV5 = bincode::deserialize_from(&mut decoder)
            .map_err(|err| format!("deserialize JHIBD05 payload {}: {err}", path.display()))?;
        let (segments, divergent_segments, chrom_bins) = match payload {
            HaploidSparsePayloadV5::MultiParentAncestry {
                segments,
                divergent_segments,
                chrom_bins,
            } => {
                let decoded = chrom_bins
                    .into_iter()
                    .enumerate()
                    .map(|(i, cb)| {
                        cb.try_into_sparse()
                            .map_err(|err| format!("corrupted JHIBD05 chrom_bins[{i}]: {err}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                (segments, divergent_segments, decoded)
            }
            HaploidSparsePayloadV5::PairwiseIbd { .. } => {
                return Err(
                    "input .jhibd archive payload is PairwiseIbd; expected MultiParentAncestry"
                        .to_owned(),
                );
            }
        };
        let target_is_inbred = if hdr.target_is_inbred.len() == hdr.target_sample_ids.len() {
            hdr.target_is_inbred
        } else {
            infer_target_is_inbred_from_segments(hdr.target_sample_ids.len(), &segments)
        };
        return Ok(AncestrySegmentsArchive {
            version: hdr.version,
            mode: hdr.mode,
            target_sample_ids: hdr.target_sample_ids,
            reference_sample_ids: hdr.reference_sample_ids,
            chrom_names: hdr.chrom_names,
            target_is_inbred,
            segments,
            divergent_segments,
            has_divergent_classification: true,
            fallback_chrom_bins: chrom_bins,
        });
    }

    if &magic == JHIBD_MAGIC_V4 {
        let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader)
            .map_err(|err| format!("deserialize JHIBD04 header {}: {err}", path.display()))?;
        if hdr.mode != HaploidIbdMode::MultiParentAncestry {
            return Err(format!(
                "input .jhibd archive is in {:?} mode; expected MultiParentAncestry",
                hdr.mode
            ));
        }
        let mut decoder = zstd::stream::Decoder::new(reader)
            .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
        let payload: HaploidSparsePayloadV4 = bincode::deserialize_from(&mut decoder)
            .map_err(|err| format!("deserialize JHIBD04 payload {}: {err}", path.display()))?;
        let (segments, divergent_segments, chrom_bins) = match payload {
            HaploidSparsePayloadV4::MultiParentAncestry {
                segments,
                divergent_segments,
                chrom_bins,
            } => (
                segments,
                divergent_segments,
                chrom_bins.into_iter().map(Into::into).collect(),
            ),
            HaploidSparsePayloadV4::PairwiseIbd { .. } => {
                return Err(
                    "input .jhibd archive payload is PairwiseIbd; expected MultiParentAncestry"
                        .to_owned(),
                );
            }
        };
        let target_is_inbred = if hdr.target_is_inbred.len() == hdr.target_sample_ids.len() {
            hdr.target_is_inbred
        } else {
            infer_target_is_inbred_from_segments(hdr.target_sample_ids.len(), &segments)
        };
        return Ok(AncestrySegmentsArchive {
            version: hdr.version,
            mode: hdr.mode,
            target_sample_ids: hdr.target_sample_ids,
            reference_sample_ids: hdr.reference_sample_ids,
            chrom_names: hdr.chrom_names,
            target_is_inbred,
            segments,
            divergent_segments,
            has_divergent_classification: true,
            fallback_chrom_bins: chrom_bins,
        });
    }

    if &magic == JHIBD_MAGIC_V3 {
        let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader)
            .map_err(|err| format!("deserialize JHIBD03 header {}: {err}", path.display()))?;
        if hdr.mode != HaploidIbdMode::MultiParentAncestry {
            return Err(format!(
                "input .jhibd archive is in {:?} mode; expected MultiParentAncestry",
                hdr.mode
            ));
        }
        let mut decoder = zstd::stream::Decoder::new(reader)
            .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
        let payload: HaploidSparsePayloadV3 = bincode::deserialize_from(&mut decoder)
            .map_err(|err| format!("deserialize JHIBD03 payload {}: {err}", path.display()))?;
        let (segments, divergent_segments) = match payload {
            HaploidSparsePayloadV3::MultiParentAncestry {
                segments,
                divergent_segments,
            } => (segments, divergent_segments),
            HaploidSparsePayloadV3::PairwiseIbd { .. } => {
                return Err(
                    "input .jhibd archive payload is PairwiseIbd; expected MultiParentAncestry"
                        .to_owned(),
                );
            }
        };
        let target_is_inbred = if hdr.target_is_inbred.len() == hdr.target_sample_ids.len() {
            hdr.target_is_inbred
        } else {
            infer_target_is_inbred_from_segments(hdr.target_sample_ids.len(), &segments)
        };
        return Ok(AncestrySegmentsArchive {
            version: hdr.version,
            mode: hdr.mode,
            target_sample_ids: hdr.target_sample_ids,
            reference_sample_ids: hdr.reference_sample_ids,
            chrom_names: hdr.chrom_names,
            target_is_inbred,
            segments,
            divergent_segments,
            has_divergent_classification: true,
            fallback_chrom_bins: Vec::new(),
        });
    }

    if &magic == JHIBD_MAGIC_V2 {
        let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader)
            .map_err(|err| format!("deserialize JHIBD02 header {}: {err}", path.display()))?;
        if hdr.mode != HaploidIbdMode::MultiParentAncestry {
            return Err(format!(
                "input .jhibd archive is in {:?} mode; expected MultiParentAncestry",
                hdr.mode
            ));
        }
        let mut decoder = zstd::stream::Decoder::new(reader)
            .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
        let payload: HaploidSparsePayloadV2 = bincode::deserialize_from(&mut decoder)
            .map_err(|err| format!("deserialize JHIBD02 payload {}: {err}", path.display()))?;
        let segments = match payload {
            HaploidSparsePayloadV2::MultiParentAncestry { segments } => segments,
            HaploidSparsePayloadV2::PairwiseIbd { .. } => {
                return Err(
                    "input .jhibd archive payload is PairwiseIbd; expected MultiParentAncestry"
                        .to_owned(),
                );
            }
        };
        let target_is_inbred = if hdr.target_is_inbred.len() == hdr.target_sample_ids.len() {
            hdr.target_is_inbred
        } else {
            infer_target_is_inbred_from_segments(hdr.target_sample_ids.len(), &segments)
        };
        return Ok(AncestrySegmentsArchive {
            version: hdr.version,
            mode: hdr.mode,
            target_sample_ids: hdr.target_sample_ids,
            reference_sample_ids: hdr.reference_sample_ids,
            chrom_names: hdr.chrom_names,
            target_is_inbred,
            segments,
            divergent_segments: Vec::new(),
            has_divergent_classification: false,
            fallback_chrom_bins: Vec::new(),
        });
    }

    if &magic != JHIBD_MAGIC {
        return Err(format!(
            "invalid JHIBD magic header in {}: expected {:?}, {:?}, or {:?}, got {:?}",
            path.display(),
            JHIBD_MAGIC,
            JHIBD_MAGIC_V2,
            JHIBD_MAGIC_V3,
            magic
        ));
    }

    let mut decoder = zstd::stream::Decoder::new(reader)
        .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
    let prefix: LegacyArchivePrefix = bincode::deserialize_from(&mut decoder)
        .map_err(|err| format!("deserialize JHIBD01 header {}: {err}", path.display()))?;
    if prefix.mode != HaploidIbdMode::MultiParentAncestry {
        return Err(format!(
            "input .jhibd archive is in {:?} mode; expected MultiParentAncestry",
            prefix.mode
        ));
    }
    let variant_tag: u32 = bincode::deserialize_from(&mut decoder)
        .map_err(|err| format!("deserialize JHIBD01 payload tag {}: {err}", path.display()))?;
    if variant_tag != 1 {
        return Err(
            "input .jhibd archive payload is PairwiseIbd; expected MultiParentAncestry".to_owned(),
        );
    }
    let segments: Vec<AncestrySegment> = bincode::deserialize_from(&mut decoder)
        .map_err(|err| format!("deserialize JHIBD01 segments {}: {err}", path.display()))?;
    let fallback_chrom_bins: Vec<ChromosomeAncestryBinsSparse> = if segments.is_empty() {
        let legacy_bins: Vec<ChromosomeAncestryBinsSparseV4> =
            bincode::deserialize_from(&mut decoder).map_err(|err| {
                format!("deserialize JHIBD01 chrom_bins {}: {err}", path.display())
            })?;
        legacy_bins.into_iter().map(Into::into).collect()
    } else {
        // Stop immediately before the multi-GB `chrom_bins` tail!
        Vec::new()
    };
    let target_is_inbred =
        infer_target_is_inbred_from_segments(prefix.target_sample_ids.len(), &segments);
    Ok(AncestrySegmentsArchive {
        version: prefix.version,
        mode: prefix.mode,
        target_sample_ids: prefix.target_sample_ids,
        reference_sample_ids: prefix.reference_sample_ids,
        chrom_names: prefix.chrom_names,
        target_is_inbred,
        segments,
        divergent_segments: Vec::new(),
        has_divergent_classification: false,
        fallback_chrom_bins,
    })
}

/// Load a `HaploidSparseArchive` from `path` (supports `JHIBD01\0`, `JHIBD02\0`, and `JHIBD03\0`).
pub fn read_sparse_archive(path: &Path) -> Result<HaploidSparseArchive, String> {
    let file = File::open(path)
        .map_err(|err| format!("open sparse IBD archive {}: {err}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|err| format!("read magic header from {}: {err}", path.display()))?;
    if &magic == JHIBD_MAGIC_V5 {
        let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader)
            .map_err(|err| format!("deserialize JHIBD05 header {}: {err}", path.display()))?;
        let decoder = zstd::stream::Decoder::new(reader)
            .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
        let payload_v5: HaploidSparsePayloadV5 = bincode::deserialize_from(decoder)
            .map_err(|err| format!("deserialize JHIBD05 payload {}: {err}", path.display()))?;
        let (payload, divergent_segments) = match payload_v5 {
            HaploidSparsePayloadV5::PairwiseIbd {
                segments,
                kinship_csr,
            } => (
                HaploidSparsePayload::PairwiseIbd {
                    segments,
                    kinship_csr,
                },
                None,
            ),
            HaploidSparsePayloadV5::MultiParentAncestry {
                segments,
                divergent_segments,
                chrom_bins,
            } => {
                let decoded = chrom_bins
                    .into_iter()
                    .enumerate()
                    .map(|(i, cb)| {
                        cb.try_into_sparse()
                            .map_err(|err| format!("corrupted JHIBD05 chrom_bins[{i}]: {err}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                (
                    HaploidSparsePayload::MultiParentAncestry {
                        segments,
                        chrom_bins: decoded,
                    },
                    Some(divergent_segments),
                )
            }
        };
        return Ok(HaploidSparseArchive {
            version: hdr.version,
            mode: hdr.mode,
            target_sample_ids: hdr.target_sample_ids,
            reference_sample_ids: hdr.reference_sample_ids,
            chrom_names: hdr.chrom_names,
            payload,
            divergent_segments,
        });
    }
    if &magic == JHIBD_MAGIC_V4 {
        let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader)
            .map_err(|err| format!("deserialize JHIBD04 header {}: {err}", path.display()))?;
        let decoder = zstd::stream::Decoder::new(reader)
            .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
        let payload_v4: HaploidSparsePayloadV4 = bincode::deserialize_from(decoder)
            .map_err(|err| format!("deserialize JHIBD04 payload {}: {err}", path.display()))?;
        let (payload, divergent_segments) = match payload_v4 {
            HaploidSparsePayloadV4::PairwiseIbd {
                segments,
                kinship_csr,
            } => (
                HaploidSparsePayload::PairwiseIbd {
                    segments,
                    kinship_csr,
                },
                None,
            ),
            HaploidSparsePayloadV4::MultiParentAncestry {
                segments,
                divergent_segments,
                chrom_bins,
            } => (
                HaploidSparsePayload::MultiParentAncestry {
                    segments,
                    chrom_bins: chrom_bins.into_iter().map(Into::into).collect(),
                },
                Some(divergent_segments),
            ),
        };
        return Ok(HaploidSparseArchive {
            version: hdr.version,
            mode: hdr.mode,
            target_sample_ids: hdr.target_sample_ids,
            reference_sample_ids: hdr.reference_sample_ids,
            chrom_names: hdr.chrom_names,
            payload,
            divergent_segments,
        });
    }
    if &magic == JHIBD_MAGIC_V3 {
        let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader)
            .map_err(|err| format!("deserialize JHIBD03 header {}: {err}", path.display()))?;
        let decoder = zstd::stream::Decoder::new(reader)
            .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
        let payload_v3: HaploidSparsePayloadV3 = bincode::deserialize_from(decoder)
            .map_err(|err| format!("deserialize JHIBD03 payload {}: {err}", path.display()))?;
        let (payload, divergent_segments) = match payload_v3 {
            HaploidSparsePayloadV3::PairwiseIbd {
                segments,
                kinship_csr,
            } => (
                HaploidSparsePayload::PairwiseIbd {
                    segments,
                    kinship_csr,
                },
                None,
            ),
            HaploidSparsePayloadV3::MultiParentAncestry {
                segments,
                divergent_segments,
            } => (
                HaploidSparsePayload::MultiParentAncestry {
                    segments,
                    chrom_bins: Vec::new(),
                },
                Some(divergent_segments),
            ),
        };
        return Ok(HaploidSparseArchive {
            version: hdr.version,
            mode: hdr.mode,
            target_sample_ids: hdr.target_sample_ids,
            reference_sample_ids: hdr.reference_sample_ids,
            chrom_names: hdr.chrom_names,
            payload,
            divergent_segments,
        });
    }
    if &magic == JHIBD_MAGIC_V2 {
        let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader)
            .map_err(|err| format!("deserialize JHIBD02 header {}: {err}", path.display()))?;
        let decoder = zstd::stream::Decoder::new(reader)
            .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
        let payload_v2: HaploidSparsePayloadV2 = bincode::deserialize_from(decoder)
            .map_err(|err| format!("deserialize JHIBD02 payload {}: {err}", path.display()))?;
        let payload = match payload_v2 {
            HaploidSparsePayloadV2::PairwiseIbd {
                segments,
                kinship_csr,
            } => HaploidSparsePayload::PairwiseIbd {
                segments,
                kinship_csr,
            },
            HaploidSparsePayloadV2::MultiParentAncestry { segments } => {
                HaploidSparsePayload::MultiParentAncestry {
                    segments,
                    chrom_bins: Vec::new(),
                }
            }
        };
        return Ok(HaploidSparseArchive {
            version: hdr.version,
            mode: hdr.mode,
            target_sample_ids: hdr.target_sample_ids,
            reference_sample_ids: hdr.reference_sample_ids,
            chrom_names: hdr.chrom_names,
            payload,
            divergent_segments: None,
        });
    }
    if &magic != JHIBD_MAGIC {
        return Err(format!(
            "invalid JHIBD magic header in {}: expected {:?}, {:?}, or {:?}, got {:?}",
            path.display(),
            JHIBD_MAGIC,
            JHIBD_MAGIC_V2,
            JHIBD_MAGIC_V3,
            magic
        ));
    }
    let decoder = zstd::stream::Decoder::new(reader)
        .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
    let archive_v1: HaploidSparseArchiveV1 = bincode::deserialize_from(decoder)
        .map_err(|err| format!("deserialize sparse IBD archive {}: {err}", path.display()))?;
    Ok(archive_v1.into())
}

/// Export segments in human-readable gzipped TSV alongside the binary archive
/// when `write_tsv = true`.
pub fn write_segments_tsv_gz(path: &Path, archive: &HaploidSparseArchive) -> Result<(), String> {
    write_segments_tsv_gz_cancellable(path, archive, None)
}

#[inline]
fn is_cancelled(cancelled: Option<&AtomicBool>) -> bool {
    cancelled
        .map(|flag| flag.load(Ordering::Relaxed))
        .unwrap_or(false)
}

fn gzip_bytes(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut gz = GzEncoder::new(Vec::with_capacity(raw.len() / 4 + 64), Compression::fast());
    gz.write_all(raw)
        .map_err(|err| format!("compress gzip TSV chunk: {err}"))?;
    gz.finish()
        .map_err(|err| format!("finish gzip TSV chunk: {err}"))
}

fn format_ibd_chunk(
    chunk: &[IbdSegment],
    archive: &HaploidSparseArchive,
    cancelled: Option<&AtomicBool>,
) -> Result<Vec<u8>, String> {
    let mut text = String::with_capacity(chunk.len() * 88);
    for (idx, seg) in chunk.iter().enumerate() {
        if (idx & 4095) == 0 && is_cancelled(cancelled) {
            return Err("Interrupted".to_owned());
        }
        let s1 = &archive.target_sample_ids[seg.sample1 as usize];
        let s2 = &archive.target_sample_ids[seg.sample2 as usize];
        let chrom = &archive.chrom_names[seg.chrom_idx as usize];
        let _ = match seg.track2 {
            Some((a, b)) => writeln!(
                text,
                "{s1}\t{}\t{s2}\t{}\t{a}\t{b}\t{chrom}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{:.6}",
                seg.hap1,
                seg.hap2,
                seg.start_bp,
                seg.end_bp,
                seg.start_cm,
                seg.end_cm,
                seg.ibd_type,
                seg.n_markers,
                seg.mismatch_rate,
            ),
            None => writeln!(
                text,
                "{s1}\t{}\t{s2}\t{}\t.\t.\t{chrom}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{:.6}",
                seg.hap1,
                seg.hap2,
                seg.start_bp,
                seg.end_bp,
                seg.start_cm,
                seg.end_cm,
                seg.ibd_type,
                seg.n_markers,
                seg.mismatch_rate,
            ),
        };
    }
    gzip_bytes(text.as_bytes())
}

fn format_ancestry_chunk(
    chunk: &[AncestrySegment],
    archive: &HaploidSparseArchive,
    cancelled: Option<&AtomicBool>,
) -> Result<Vec<u8>, String> {
    let mut text = String::with_capacity(chunk.len() * 80);
    for (idx, seg) in chunk.iter().enumerate() {
        if (idx & 4095) == 0 && is_cancelled(cancelled) {
            return Err("Interrupted".to_owned());
        }
        let target = &archive.target_sample_ids[seg.target_sample as usize];
        let parent = &archive.reference_sample_ids[seg.parent_sample as usize];
        let chrom = &archive.chrom_names[seg.chrom_idx as usize];
        let _ = writeln!(
            text,
            "{target}\t{}\t{chrom}\t{}\t{}\t{:.4}\t{:.4}\t{parent}\t{}\t{:.4}\t{}\t{}",
            seg.hap,
            seg.start_bp,
            seg.end_bp,
            seg.start_cm,
            seg.end_cm,
            seg.parent_hap,
            seg.confidence,
            seg.ambiguous_parents,
            seg.n_markers,
        );
    }
    gzip_bytes(text.as_bytes())
}

/// Cancellable atomic single-member gzipped TSV export checking `cancelled`
/// every 4,096 rows and renaming from a same-directory temp file only upon full
/// completion.
pub fn write_segments_tsv_gz_cancellable(
    path: &Path,
    archive: &HaploidSparseArchive,
    cancelled: Option<&AtomicBool>,
) -> Result<(), String> {
    write_segments_tsv_gz_parallel(path, archive, 1, cancelled)
}

fn write_segments_tsv_gz_single_member(
    file: File,
    archive: &HaploidSparseArchive,
    tmp_path: &Path,
    cancelled: Option<&AtomicBool>,
) -> Result<(), String> {
    let mut gz = GzEncoder::new(BufWriter::with_capacity(1 << 20, file), Compression::fast());
    match &archive.payload {
        HaploidSparsePayload::PairwiseIbd { segments, .. } => {
            writeln!(
                gz,
                "sample1\thap1\tsample2\thap2\tibd2_hap1\tibd2_hap2\tchrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tibd_type\tn_markers\tmismatch_rate"
            )
            .map_err(|err| format!("write IBD TSV header: {err}"))?;
            for (idx, seg) in segments.iter().enumerate() {
                if (idx & 4095) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_owned());
                }
                let s1 = &archive.target_sample_ids[seg.sample1 as usize];
                let s2 = &archive.target_sample_ids[seg.sample2 as usize];
                let chrom = &archive.chrom_names[seg.chrom_idx as usize];
                match seg.track2 {
                    Some((a, b)) => writeln!(
                        gz,
                        "{s1}\t{}\t{s2}\t{}\t{a}\t{b}\t{chrom}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{:.6}",
                        seg.hap1,
                        seg.hap2,
                        seg.start_bp,
                        seg.end_bp,
                        seg.start_cm,
                        seg.end_cm,
                        seg.ibd_type,
                        seg.n_markers,
                        seg.mismatch_rate,
                    ),
                    None => writeln!(
                        gz,
                        "{s1}\t{}\t{s2}\t{}\t.\t.\t{chrom}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{:.6}",
                        seg.hap1,
                        seg.hap2,
                        seg.start_bp,
                        seg.end_bp,
                        seg.start_cm,
                        seg.end_cm,
                        seg.ibd_type,
                        seg.n_markers,
                        seg.mismatch_rate,
                    ),
                }
                .map_err(|err| format!("write IBD TSV row: {err}"))?;
            }
        }
        HaploidSparsePayload::MultiParentAncestry { segments, .. } => {
            writeln!(
                gz,
                "target\thap\tchrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tparent\tparent_hap\tconfidence\tambiguous_parents\tn_markers"
            )
            .map_err(|err| format!("write ancestry TSV header: {err}"))?;
            for (idx, seg) in segments.iter().enumerate() {
                if (idx & 4095) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_owned());
                }
                let target = &archive.target_sample_ids[seg.target_sample as usize];
                let parent = &archive.reference_sample_ids[seg.parent_sample as usize];
                let chrom = &archive.chrom_names[seg.chrom_idx as usize];
                writeln!(
                    gz,
                    "{target}\t{}\t{chrom}\t{}\t{}\t{:.4}\t{:.4}\t{parent}\t{}\t{:.4}\t{}\t{}",
                    seg.hap,
                    seg.start_bp,
                    seg.end_bp,
                    seg.start_cm,
                    seg.end_cm,
                    seg.parent_hap,
                    seg.confidence,
                    seg.ambiguous_parents,
                    seg.n_markers,
                )
                .map_err(|err| format!("write ancestry TSV row: {err}"))?;
            }
        }
    }
    let mut inner = gz
        .finish()
        .map_err(|err| format!("finish gzip TSV stream {}: {err}", tmp_path.display()))?;
    inner
        .flush()
        .map_err(|err| format!("flush gzip TSV stream {}: {err}", tmp_path.display()))?;
    Ok(())
}

/// Gzipped TSV export supporting single-threaded single-member output (`threads <= 1`)
/// and multi-threaded chunked RFC 1952 concatenated-member output (`threads > 1`).
///
/// Note on readers: when `threads > 1`, each formatted chunk is compressed as an
/// independent RFC 1952 gzip member (like `pigz` / `bgzip`), so consumers must use
/// a multi-member-aware gzip reader (`gunzip`, `zcat`, Python `gzip`, or
/// `flate2::read::MultiGzDecoder`) rather than single-member raw `zlib.decompress`.
/// When `threads <= 1`, a single standard gzip member is emitted for full
/// compatibility with single-member decoders.
pub fn write_segments_tsv_gz_parallel(
    path: &Path,
    archive: &HaploidSparseArchive,
    threads: usize,
    cancelled: Option<&AtomicBool>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|err| {
                format!("create TSV output directory {}: {err}", parent.display())
            })?;
        }
    }
    let tmp_path = sibling_temp_path(path);
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path)
            .map_err(|err| format!("create TSV temp output {}: {err}", tmp_path.display()))?;
        if threads <= 1 {
            return write_segments_tsv_gz_single_member(file, archive, &tmp_path, cancelled);
        }
        let wave_chunks = (threads * 2).max(2);
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        match &archive.payload {
            HaploidSparsePayload::PairwiseIbd { segments, .. } => {
                let header = b"sample1\thap1\tsample2\thap2\tibd2_hap1\tibd2_hap2\tchrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tibd_type\tn_markers\tmismatch_rate\n";
                let hdr_gz = gzip_bytes(header)?;
                writer
                    .write_all(&hdr_gz)
                    .map_err(|err| format!("write IBD TSV header: {err}"))?;
                let chunks: Vec<&[IbdSegment]> = segments.chunks(TSV_PARALLEL_CHUNK_ROWS).collect();
                for wave in chunks.chunks(wave_chunks) {
                    if is_cancelled(cancelled) {
                        return Err("Interrupted".to_owned());
                    }
                    let compressed_wave: Result<Vec<Vec<u8>>, String> = wave
                        .par_iter()
                        .map(|chunk| format_ibd_chunk(chunk, archive, cancelled))
                        .collect();
                    for block in compressed_wave? {
                        writer
                            .write_all(&block)
                            .map_err(|err| format!("write IBD TSV block: {err}"))?;
                    }
                }
            }
            HaploidSparsePayload::MultiParentAncestry { segments, .. } => {
                let header = b"target\thap\tchrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tparent\tparent_hap\tconfidence\tambiguous_parents\tn_markers\n";
                let hdr_gz = gzip_bytes(header)?;
                writer
                    .write_all(&hdr_gz)
                    .map_err(|err| format!("write ancestry TSV header: {err}"))?;
                let chunks: Vec<&[AncestrySegment]> =
                    segments.chunks(TSV_PARALLEL_CHUNK_ROWS).collect();
                for wave in chunks.chunks(wave_chunks) {
                    if is_cancelled(cancelled) {
                        return Err("Interrupted".to_owned());
                    }
                    let compressed_wave: Result<Vec<Vec<u8>>, String> = wave
                        .par_iter()
                        .map(|chunk| format_ancestry_chunk(chunk, archive, cancelled))
                        .collect();
                    for block in compressed_wave? {
                        writer
                            .write_all(&block)
                            .map_err(|err| format!("write ancestry TSV block: {err}"))?;
                    }
                }
            }
        }
        writer
            .flush()
            .map_err(|err| format!("flush gzip TSV stream {}: {err}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "finalize TSV output {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

// ============================================================================
// Streaming `samtools view`-aligned `.jhibd` text exporter (`jx view`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JhibdViewMode {
    Auto,
    Posterior,
    Segments,
    Mass,
    HeaderOnly,
}

impl JhibdViewMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "posterior" | "post" | "soft" => Ok(Self::Posterior),
            "segments" | "segment" | "seg" => Ok(Self::Segments),
            "mass" | "audit" => Ok(Self::Mass),
            "summary" | "header" | "header-only" => Ok(Self::HeaderOnly),
            other => Err(format!(
                "unsupported view mode '{other}': expected auto, posterior, segments, mass, or summary"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct JhibdViewOptions {
    pub mode: JhibdViewMode,
    pub include_header: bool,
    pub region_chrom: Option<String>,
    pub region_start: Option<u64>,
    pub region_end: Option<u64>,
    pub samples: Option<std::collections::HashSet<String>>,
    pub min_dosage: f32,
}

impl Default for JhibdViewOptions {
    fn default() -> Self {
        Self {
            mode: JhibdViewMode::Auto,
            include_header: false,
            region_chrom: None,
            region_start: None,
            region_end: None,
            samples: None,
            min_dosage: 0.0,
        }
    }
}

#[inline]
fn norm_chrom_name(name: &str) -> String {
    let s = name.trim();
    if s.len() >= 3 && s.as_bytes()[..3].eq_ignore_ascii_case(b"chr") {
        s[3..].to_lowercase()
    } else {
        s.to_lowercase()
    }
}

pub fn parse_jhibd_region(raw: &str) -> Result<(String, Option<u64>, Option<u64>), String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err("empty region specification".to_owned());
    }
    let Some((chr_part, coord_part)) = text.split_once(':') else {
        return Ok((norm_chrom_name(text), None, None));
    };
    let chr_norm = norm_chrom_name(chr_part);
    let clean = coord_part.replace(',', "");
    let clean = clean.trim();
    let (start_bp, end_bp) = if let Some((s_str, e_str)) = clean.split_once('-') {
        let s = if s_str.trim().is_empty() {
            1u64
        } else {
            s_str
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("invalid region start in '{raw}'"))?
        };
        let e = if e_str.trim().is_empty() {
            u64::MAX
        } else {
            e_str
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("invalid region end in '{raw}'"))?
        };
        (s, e)
    } else {
        let p = clean
            .parse::<u64>()
            .map_err(|_| format!("invalid region coordinate in '{raw}'"))?;
        (p, p)
    };
    if end_bp < start_bp {
        return Err(format!(
            "invalid region '{raw}': end ({end_bp}) < start ({start_bp})"
        ));
    }
    Ok((chr_norm, Some(start_bp), Some(end_bp)))
}

#[inline]
fn map_write_err(err: io::Error) -> Result<bool, String> {
    if err.kind() == io::ErrorKind::BrokenPipe {
        Ok(true) // cleanly terminate streaming on downstream pipe close (e.g. `| head`)
    } else {
        Err(format!("write output failed: {err}"))
    }
}

fn write_jhibd_meta_header<W: Write>(
    out: &mut W,
    path: &Path,
    fmt_ver: u32,
    hdr: &SparseArchiveHeaderV2,
) -> Result<bool, String> {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("archive.jhibd");
    let n_inbred = hdr.target_is_inbred.iter().filter(|&&b| b).count();
    let mode_name = match hdr.mode {
        HaploidIbdMode::PairwiseIbd => "PairwiseIbd",
        HaploidIbdMode::MultiParentAncestry => "MultiParentAncestry",
    };
    let res = (|| -> io::Result<()> {
        writeln!(out, "##format=janusx.ibd.jhibd.v{fmt_ver}")?;
        writeln!(out, "##file={fname}")?;
        writeln!(out, "##mode={mode_name}")?;
        writeln!(out, "##n_targets={}", hdr.target_sample_ids.len())?;
        writeln!(out, "##n_references={}", hdr.reference_sample_ids.len())?;
        writeln!(out, "##n_chroms={}", hdr.chrom_names.len())?;
        writeln!(out, "##n_bins={}", hdr.n_bins)?;
        writeln!(out, "##n_inbred={n_inbred}")?;
        if !hdr.chrom_names.is_empty() {
            writeln!(out, "##chroms={}", hdr.chrom_names.join(","))?;
        }
        if !hdr.reference_sample_ids.is_empty() {
            if hdr.reference_sample_ids.len() <= 40 {
                writeln!(out, "##references={}", hdr.reference_sample_ids.join(","))?;
            } else {
                let head = hdr.reference_sample_ids[..40].join(",");
                writeln!(
                    out,
                    "##references={head},...(+{})",
                    hdr.reference_sample_ids.len() - 40
                )?;
            }
        }
        Ok(())
    })();
    match res {
        Ok(()) => Ok(false),
        Err(e) => map_write_err(e),
    }
}

#[inline]
fn checked_archive_id<'a>(
    ids: &'a [String],
    idx: usize,
    field: &str,
    record_label: &str,
) -> Result<&'a str, String> {
    ids.get(idx).map(|s| s.as_str()).ok_or_else(|| {
        format!(
            "corrupted .jhibd archive: {record_label} has out-of-range {field}={idx} (expected < {})",
            ids.len()
        )
    })
}

/// Stream a `.jhibd` archive (`JHIBD02\0`..`JHIBD05\0`) directly to `out` using
/// JanusX's built-in `zstd::stream::Decoder` without materializing the full
/// decompressed payload in memory.
///
/// - `HeaderOnly`: reads only the uncompressed header (<1 ms, zero zstd work).
/// - `Segments`: streams segments one-by-one for BOTH `MultiParentAncestry`
///   and `PairwiseIbd`, byte-identical to `write_segments_tsv_gz` when
///   `include_header == false`. Note: on this Rust streaming path, export stops
///   as soon as all segment records are emitted without reading trailing
///   `kinship_csr`, `divergent_segments`, or `chrom_bins` frames, so exit
///   status 0 confirms segment export rather than full-archive tail integrity.
/// - `Posterior`: streams soft posterior bins chromosome-by-chromosome (`JHIBD04`/`JHIBD05`).
/// - `Mass`: streams every `(bin, sample)` 4-way mass-conservation record (`JHIBD05`),
///   including empty/all-missing/all-unknown windows with `kept_mass == 0`.
pub fn stream_jhibd_view<W: Write>(
    path: &Path,
    opts: &JhibdViewOptions,
    out: &mut W,
) -> Result<(), String> {
    if !opts.min_dosage.is_finite() {
        return Err(format!(
            "invalid --min-dosage value: {} (must be finite)",
            opts.min_dosage
        ));
    }
    let file = File::open(path)
        .map_err(|err| format!("open sparse IBD archive {}: {err}", path.display()))?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|err| format!("read magic header from {}: {err}", path.display()))?;

    let fmt_ver: u32 = if &magic == JHIBD_MAGIC_V2 {
        2
    } else if &magic == JHIBD_MAGIC_V3 {
        3
    } else if &magic == JHIBD_MAGIC_V4 {
        4
    } else if &magic == JHIBD_MAGIC_V5 {
        5
    } else {
        return Err(format!(
            "unsupported .jhibd magic header in {}: {:?} (expected JHIBD02..JHIBD05)",
            path.display(),
            magic
        ));
    };

    let hdr: SparseArchiveHeaderV2 = bincode::deserialize_from(&mut reader).map_err(|err| {
        format!(
            "deserialize JHIBD0{fmt_ver} header {}: {err}",
            path.display()
        )
    })?;

    if opts.mode == JhibdViewMode::HeaderOnly || opts.include_header {
        if write_jhibd_meta_header(out, path, fmt_ver, &hdr)? {
            return Ok(());
        }
    }
    if opts.mode == JhibdViewMode::HeaderOnly {
        if let Err(e) = out.flush() {
            let _ = map_write_err(e)?;
        }
        return Ok(());
    }

    let eff_mode = match opts.mode {
        JhibdViewMode::Auto => {
            if hdr.mode == HaploidIbdMode::PairwiseIbd || fmt_ver < 4 {
                JhibdViewMode::Segments
            } else {
                JhibdViewMode::Posterior
            }
        }
        m => m,
    };

    if hdr.mode == HaploidIbdMode::PairwiseIbd && eff_mode != JhibdViewMode::Segments {
        return Err(format!(
            "archive {} is PairwiseIbd; mode {:?} only applies to MultiParentAncestry (use -m segments or -H)",
            path.display(),
            eff_mode
        ));
    }
    if eff_mode == JhibdViewMode::Posterior && fmt_ver < 4 {
        return Err(format!(
            "archive {} is JHIBD0{fmt_ver} (hard segments only, no soft posterior bins); use -m segments or -H",
            path.display()
        ));
    }
    if eff_mode == JhibdViewMode::Mass && fmt_ver < 5 {
        return Err(format!(
            "archive {} is JHIBD0{fmt_ver}; mass-conservation audit (-m mass) requires JHIBD05",
            path.display()
        ));
    }

    let chrom_norms: Vec<String> = hdr.chrom_names.iter().map(|c| norm_chrom_name(c)).collect();
    let keep_sample_mask: Option<Vec<bool>> = opts.samples.as_ref().map(|set| {
        hdr.target_sample_ids
            .iter()
            .map(|sid| set.contains(sid))
            .collect()
    });

    let mut decoder = zstd::stream::Decoder::new(reader)
        .map_err(|err| format!("init zstd decoder for {}: {err}", path.display()))?;
    let variant: u32 = bincode::deserialize_from(&mut decoder)
        .map_err(|err| format!("deserialize payload variant {}: {err}", path.display()))?;

    let region_match = |c_idx: usize, s_bp: u64, e_bp: u64| -> bool {
        if let Some(ref rc) = opts.region_chrom {
            if chrom_norms.get(c_idx).map(|s| s.as_str()) != Some(rc.as_str()) {
                return false;
            }
            if let Some(rs) = opts.region_start {
                if e_bp < rs {
                    return false;
                }
            }
            if let Some(re) = opts.region_end {
                if s_bp > re {
                    return false;
                }
            }
        }
        true
    };

    if variant == 0 {
        // PairwiseIbd: stream IbdSegment records one-by-one (exact match to write_segments_tsv_gz)
        if let Err(e) = writeln!(
            out,
            "sample1\thap1\tsample2\thap2\tibd2_hap1\tibd2_hap2\tchrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tibd_type\tn_markers\tmismatch_rate"
        ) {
            if map_write_err(e)? {
                return Ok(());
            }
        }
        let n_segs: u64 = bincode::deserialize_from(&mut decoder)
            .map_err(|err| format!("deserialize PairwiseIbd segment count: {err}"))?;
        for seg_i in 0..n_segs {
            let seg: IbdSegment = bincode::deserialize_from(&mut decoder)
                .map_err(|err| format!("deserialize IbdSegment[{seg_i}]: {err}"))?;
            let rec_label = format!("IbdSegment[{seg_i}]");
            let s1 = checked_archive_id(
                &hdr.target_sample_ids,
                seg.sample1 as usize,
                "sample1",
                &rec_label,
            )?;
            let s2 = checked_archive_id(
                &hdr.target_sample_ids,
                seg.sample2 as usize,
                "sample2",
                &rec_label,
            )?;
            let chrom = checked_archive_id(
                &hdr.chrom_names,
                seg.chrom_idx as usize,
                "chrom_idx",
                &rec_label,
            )?;
            if let Some(ref mask) = keep_sample_mask {
                let ok1 = mask.get(seg.sample1 as usize).copied().unwrap_or(false);
                let ok2 = mask.get(seg.sample2 as usize).copied().unwrap_or(false);
                if !ok1 && !ok2 {
                    continue;
                }
            }
            if !region_match(seg.chrom_idx as usize, seg.start_bp, seg.end_bp) {
                continue;
            }
            let wr = match seg.track2 {
                Some((a, b)) => writeln!(
                    out,
                    "{s1}\t{}\t{s2}\t{}\t{a}\t{b}\t{chrom}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{:.6}",
                    seg.hap1,
                    seg.hap2,
                    seg.start_bp,
                    seg.end_bp,
                    seg.start_cm,
                    seg.end_cm,
                    seg.ibd_type,
                    seg.n_markers,
                    seg.mismatch_rate,
                ),
                None => writeln!(
                    out,
                    "{s1}\t{}\t{s2}\t{}\t.\t.\t{chrom}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{:.6}",
                    seg.hap1,
                    seg.hap2,
                    seg.start_bp,
                    seg.end_bp,
                    seg.start_cm,
                    seg.end_cm,
                    seg.ibd_type,
                    seg.n_markers,
                    seg.mismatch_rate,
                ),
            };
            if let Err(e) = wr {
                if map_write_err(e)? {
                    return Ok(());
                }
            }
        }
        if let Err(e) = out.flush() {
            let _ = map_write_err(e)?;
        }
        return Ok(());
    }

    if variant != 1 {
        return Err(format!(
            "unexpected payload variant {variant} in {}",
            path.display()
        ));
    }

    let n_segs: u64 = bincode::deserialize_from(&mut decoder)
        .map_err(|err| format!("deserialize AncestrySegment count: {err}"))?;

    if eff_mode == JhibdViewMode::Segments {
        if let Err(e) = writeln!(
            out,
            "target\thap\tchrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tparent\tparent_hap\tconfidence\tambiguous_parents\tn_markers"
        ) {
            if map_write_err(e)? {
                return Ok(());
            }
        }
        for seg_i in 0..n_segs {
            let seg: AncestrySegment = bincode::deserialize_from(&mut decoder)
                .map_err(|err| format!("deserialize AncestrySegment[{seg_i}]: {err}"))?;
            let rec_label = format!("AncestrySegment[{seg_i}]");
            let target = checked_archive_id(
                &hdr.target_sample_ids,
                seg.target_sample as usize,
                "target_sample",
                &rec_label,
            )?;
            let parent = checked_archive_id(
                &hdr.reference_sample_ids,
                seg.parent_sample as usize,
                "parent_sample",
                &rec_label,
            )?;
            let chrom = checked_archive_id(
                &hdr.chrom_names,
                seg.chrom_idx as usize,
                "chrom_idx",
                &rec_label,
            )?;
            if let Some(ref mask) = keep_sample_mask {
                if !mask
                    .get(seg.target_sample as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    continue;
                }
            }
            if !region_match(seg.chrom_idx as usize, seg.start_bp, seg.end_bp) {
                continue;
            }
            if let Err(e) = writeln!(
                out,
                "{target}\t{}\t{chrom}\t{}\t{}\t{:.4}\t{:.4}\t{parent}\t{}\t{:.4}\t{}\t{}",
                seg.hap,
                seg.start_bp,
                seg.end_bp,
                seg.start_cm,
                seg.end_cm,
                seg.parent_hap,
                seg.confidence,
                seg.ambiguous_parents,
                seg.n_markers,
            ) {
                if map_write_err(e)? {
                    return Ok(());
                }
            }
        }
        if let Err(e) = out.flush() {
            let _ = map_write_err(e)?;
        }
        return Ok(());
    }

    // Skip segments & divergent_segments without allocating vectors
    const ANCESTRY_SEG_BYTES: u64 = 46;
    const DIVERGENT_SEG_BYTES: u64 = 35;
    io::copy(
        &mut (&mut decoder).take(n_segs.saturating_mul(ANCESTRY_SEG_BYTES)),
        &mut io::sink(),
    )
    .map_err(|err| format!("skip ancestry segments: {err}"))?;
    let n_divs: u64 = bincode::deserialize_from(&mut decoder)
        .map_err(|err| format!("deserialize divergent_segments count: {err}"))?;
    io::copy(
        &mut (&mut decoder).take(n_divs.saturating_mul(DIVERGENT_SEG_BYTES)),
        &mut io::sink(),
    )
    .map_err(|err| format!("skip divergent segments: {err}"))?;

    let n_chrom_bins: u64 = bincode::deserialize_from(&mut decoder)
        .map_err(|err| format!("deserialize chrom_bins count: {err}"))?;

    if eff_mode == JhibdViewMode::Mass {
        if let Err(e) = writeln!(
            out,
            "chrom\tstart_bp\tend_bp\tsample\tkept_mass\tunknown_mass\tpruned_mass\tmissing_mass"
        ) {
            if map_write_err(e)? {
                return Ok(());
            }
        }
    } else if fmt_ver >= 5 {
        if let Err(e) = writeln!(
            out,
            "chrom\tstart_bp\tend_bp\tsample\tparent\tdosage\tunknown_mass\tpruned_mass\tmissing_mass"
        ) {
            if map_write_err(e)? {
                return Ok(());
            }
        }
    } else if let Err(e) = writeln!(out, "chrom\tstart_bp\tend_bp\tsample\tparent\tdosage") {
        if map_write_err(e)? {
            return Ok(());
        }
    }

    for cb_i in 0..n_chrom_bins {
        let cb_label = format!("chrom_bins[{cb_i}]");
        let cb: ChromosomeAncestryBinsSparse = if fmt_ver == 4 {
            let v4: ChromosomeAncestryBinsSparseV4 = bincode::deserialize_from(&mut decoder)
                .map_err(|err| format!("deserialize JHIBD04 {cb_label}: {err}"))?;
            v4.into()
        } else {
            let v5: ChromosomeAncestryBinsSparseV5 = bincode::deserialize_from(&mut decoder)
                .map_err(|err| format!("deserialize JHIBD05 {cb_label}: {err}"))?;
            v5.try_into_sparse()
                .map_err(|err| format!("corrupted .jhibd archive: {cb_label}: {err}"))?
        };

        let c_idx = cb.chrom_idx as usize;
        let chrom = checked_archive_id(&hdr.chrom_names, c_idx, "chrom_idx", &cb_label)?;
        if let Some(ref rc) = opts.region_chrom {
            if chrom_norms.get(c_idx).map(|s| s.as_str()) != Some(rc.as_str()) {
                continue;
            }
        }
        let n_b = cb.bin_starts_bp.len();
        let n_s = cb.n_target_samples;
        if n_s > hdr.target_sample_ids.len() {
            return Err(format!(
                "corrupted .jhibd archive: {cb_label} has n_target_samples={n_s} (expected <= {})",
                hdr.target_sample_ids.len()
            ));
        }
        if cb.bin_ends_bp.len() != n_b || cb.bin_ptr.len() != n_b + 1 {
            return Err(format!(
                "corrupted .jhibd archive: {cb_label} has inconsistent bin metadata lengths (starts={n_b}, ends={}, ptr={})",
                cb.bin_ends_bp.len(),
                cb.bin_ptr.len()
            ));
        }
        let nnz = cb
            .sample_idx
            .len()
            .min(cb.parent_idx.len())
            .min(cb.dosage.len());
        if cb.sample_idx.len() != cb.parent_idx.len() || cb.sample_idx.len() != cb.dosage.len() {
            return Err(format!(
                "corrupted .jhibd archive: {cb_label} has mismatched sparse vector lengths (sample_idx={}, parent_idx={}, dosage={})",
                cb.sample_idx.len(),
                cb.parent_idx.len(),
                cb.dosage.len()
            ));
        }
        let expected_cells = n_b.checked_mul(n_s).ok_or_else(|| {
            format!("corrupted .jhibd archive: {cb_label} bin x sample cell count overflow")
        })?;
        if cb.bin_ptr[0] != 0 || cb.bin_ptr[n_b] as usize != nnz {
            return Err(format!(
                "corrupted .jhibd archive: {cb_label} has invalid bin_ptr boundaries (start={}, end={}, expected 0..={nnz})",
                cb.bin_ptr[0],
                cb.bin_ptr[n_b]
            ));
        }
        for b in 0..n_b {
            let lo = cb.bin_ptr[b] as usize;
            let hi = cb.bin_ptr[b + 1] as usize;
            if lo > hi || hi > nnz {
                return Err(format!(
                    "corrupted .jhibd archive: {cb_label} bin[{b}] has out-of-range bin_ptr=({lo}, {hi}) (expected <= {nnz})"
                ));
            }
        }
        if fmt_ver >= 5
            && (cb.unknown_mass.len() != expected_cells
                || cb.pruned_mass.len() != expected_cells
                || cb.missing_mass.len() != expected_cells)
        {
            return Err(format!(
                "corrupted .jhibd archive: {cb_label} has invalid mass array lengths (unknown={}, pruned={}, missing={}, expected={expected_cells})",
                cb.unknown_mass.len(),
                cb.pruned_mass.len(),
                cb.missing_mass.len()
            ));
        }

        if eff_mode == JhibdViewMode::Mass {
            let mut kept_buf = vec![0.0_f32; n_s];
            for b in 0..n_b {
                let s_bp = cb.bin_starts_bp[b];
                let e_bp = cb.bin_ends_bp[b];
                if !region_match(c_idx, s_bp, e_bp) {
                    continue;
                }
                kept_buf.fill(0.0);
                let lo = cb.bin_ptr[b] as usize;
                let hi = cb.bin_ptr[b + 1] as usize;
                if lo > hi || hi > nnz {
                    return Err(format!(
                        "corrupted .jhibd archive: {cb_label} bin[{b}] has out-of-range bin_ptr=({lo}, {hi}) (expected <= {nnz})"
                    ));
                }
                for idx in lo..hi {
                    let s_i = cb.sample_idx[idx] as usize;
                    if s_i >= n_s {
                        return Err(format!(
                            "corrupted .jhibd archive: {cb_label} entry[{idx}] has out-of-range sample_idx={s_i} (expected < {n_s})"
                        ));
                    }
                    kept_buf[s_i] += cb.dosage[idx];
                }
                let base = b * n_s;
                for s_i in 0..n_s {
                    if let Some(ref mask) = keep_sample_mask {
                        if !mask.get(s_i).copied().unwrap_or(false) {
                            continue;
                        }
                    }
                    let sample_name =
                        checked_archive_id(&hdr.target_sample_ids, s_i, "sample_idx", &cb_label)?;
                    let cell = base + s_i;
                    let u_m = cb.unknown_mass[cell];
                    let p_m = cb.pruned_mass[cell];
                    let m_m = cb.missing_mass[cell];
                    if let Err(e) = writeln!(
                        out,
                        "{chrom}\t{s_bp}\t{e_bp}\t{sample_name}\t{:.6}\t{:.6}\t{:.6}\t{:.6}",
                        kept_buf[s_i], u_m, p_m, m_m
                    ) {
                        if map_write_err(e)? {
                            return Ok(());
                        }
                    }
                }
            }
            continue;
        }

        let has_mass = fmt_ver >= 5;
        for b in 0..n_b {
            let s_bp = cb.bin_starts_bp[b];
            let e_bp = cb.bin_ends_bp[b];
            if !region_match(c_idx, s_bp, e_bp) {
                continue;
            }
            let lo = cb.bin_ptr[b] as usize;
            let hi = cb.bin_ptr[b + 1] as usize;
            if lo > hi || hi > nnz {
                return Err(format!(
                    "corrupted .jhibd archive: {cb_label} bin[{b}] has out-of-range bin_ptr=({lo}, {hi}) (expected <= {nnz})"
                ));
            }
            if lo == hi {
                continue;
            }
            let base = b * n_s;
            for idx in lo..hi {
                let s_i = cb.sample_idx[idx] as usize;
                let p_i = cb.parent_idx[idx] as usize;
                let entry_label = format!("{cb_label} entry[{idx}]");
                let sample_name =
                    checked_archive_id(&hdr.target_sample_ids, s_i, "sample_idx", &entry_label)?;
                let parent_name =
                    checked_archive_id(&hdr.reference_sample_ids, p_i, "parent_idx", &entry_label)?;
                if s_i >= n_s {
                    return Err(format!(
                        "corrupted .jhibd archive: {entry_label} has out-of-range sample_idx={s_i} (expected < {n_s})"
                    ));
                }
                if let Some(ref mask) = keep_sample_mask {
                    if !mask.get(s_i).copied().unwrap_or(false) {
                        continue;
                    }
                }
                let dos = cb.dosage[idx];
                if dos < opts.min_dosage {
                    continue;
                }
                let wr = if has_mass {
                    let cell = base + s_i;
                    let u_m = cb.unknown_mass[cell];
                    let p_m = cb.pruned_mass[cell];
                    let m_m = cb.missing_mass[cell];
                    writeln!(
                        out,
                        "{chrom}\t{s_bp}\t{e_bp}\t{sample_name}\t{parent_name}\t{dos:.6}\t{u_m:.6}\t{p_m:.6}\t{m_m:.6}"
                    )
                } else {
                    writeln!(
                        out,
                        "{chrom}\t{s_bp}\t{e_bp}\t{sample_name}\t{parent_name}\t{dos:.6}"
                    )
                };
                if let Err(e) = wr {
                    if map_write_err(e)? {
                        return Ok(());
                    }
                }
            }
        }
    }

    if let Err(e) = out.flush() {
        let _ = map_write_err(e)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        inspect_sparse_archive_meta, read_ancestry_segments_archive, read_sparse_archive,
        write_segments_tsv_gz_parallel, write_sparse_archive, write_sparse_archive_v4_with_threads,
        write_sparse_archive_v5_with_threads, write_sparse_archive_with_threads,
        ChromosomeAncestryBinsSparseV5, HaploidSparseArchive, HaploidSparsePayload,
    };
    use crate::haploid::ibd::SparseIbdKinshipCsr;
    use crate::haploid::types::{AncestrySegment, HaploidIbdMode, IbdSegment};
    use flate2::read::{GzDecoder, MultiGzDecoder};
    use std::fs::File;
    use std::io::Read;

    #[test]
    fn sparse_archive_round_trips_losslessly() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("janusx_haploid_test_{}.jhibd", std::process::id()));
        let archive = HaploidSparseArchive {
            version: 1,
            mode: HaploidIbdMode::PairwiseIbd,
            target_sample_ids: vec!["L1".to_owned(), "L2".to_owned()],
            reference_sample_ids: Vec::new(),
            chrom_names: vec!["chr1".to_owned()],
            payload: HaploidSparsePayload::PairwiseIbd {
                segments: vec![IbdSegment {
                    sample1: 0,
                    hap1: 0,
                    sample2: 1,
                    hap2: 0,
                    track2: None,
                    chrom_idx: 0,
                    start_bp: 1000,
                    end_bp: 500_000,
                    start_cm: 0.1,
                    end_cm: 5.0,
                    ibd_type: 2,
                    n_markers: 250,
                    mismatch_rate: 0.002,
                }],
                kinship_csr: SparseIbdKinshipCsr {
                    n_samples: 2,
                    total_genome_cm: 10.0,
                    row_ptr: vec![0, 1, 1],
                    col_idx: vec![1],
                    ibd1_frac: vec![0.0],
                    ibd2_frac: vec![0.49],
                    kinship: vec![0.245],
                },
            },
            divergent_segments: None,
        };
        write_sparse_archive(&path, &archive).unwrap();
        let loaded = read_sparse_archive(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.mode, HaploidIbdMode::PairwiseIbd);
        assert_eq!(loaded.target_sample_ids, archive.target_sample_ids);
        match loaded.payload {
            HaploidSparsePayload::PairwiseIbd {
                segments,
                kinship_csr,
            } => {
                assert_eq!(segments.len(), 1);
                assert_eq!(segments[0].end_bp, 500_000);
                assert_eq!(kinship_csr.col_idx, vec![1]);
            }
            _ => panic!("unexpected payload variant"),
        }
    }

    #[test]
    fn sparse_archive_multithreaded_multi_frame_and_parallel_tsv_round_trip() {
        // Build > 2.5 MiB of bincode payload (~70,000 ancestry segments) so
        // `write_sparse_archive_with_threads(..., 4)` emits multiple concatenated
        // zstd frames and `write_segments_tsv_gz_parallel(..., 4)` emits multiple
        // concatenated gzip members, verifying lossless round-trip and exact order.
        let n_segs = 70_000usize;
        let segments: Vec<AncestrySegment> = (0..n_segs)
            .map(|i| AncestrySegment {
                target_sample: (i % 4) as u32,
                hap: 0,
                chrom_idx: 0,
                start_bp: (i as u64) * 100 + 1,
                end_bp: (i as u64) * 100 + 100,
                start_cm: (i as f32) * 0.001,
                end_cm: ((i + 1) as f32) * 0.001,
                parent_sample: (i % 3) as u32,
                parent_hap: 0,
                confidence: 0.99,
                ambiguous_parents: 1,
                n_markers: 25,
            })
            .collect();
        let archive = HaploidSparseArchive {
            version: 1,
            mode: HaploidIbdMode::MultiParentAncestry,
            target_sample_ids: vec![
                "T0".to_owned(),
                "T1".to_owned(),
                "T2".to_owned(),
                "T3".to_owned(),
            ],
            reference_sample_ids: vec!["P0".to_owned(), "P1".to_owned(), "P2".to_owned()],
            chrom_names: vec!["chr1".to_owned()],
            payload: HaploidSparsePayload::MultiParentAncestry {
                segments,
                chrom_bins: Vec::new(),
            },
            divergent_segments: None,
        };

        let dir = std::env::temp_dir();
        let jhibd_path = dir.join(format!(
            "janusx_haploid_mt_test_{}.jhibd",
            std::process::id()
        ));
        let tsv_path = dir.join(format!(
            "janusx_haploid_mt_test_{}.jhibd.tsv.gz",
            std::process::id()
        ));

        write_sparse_archive_with_threads(&jhibd_path, &archive, 4).unwrap();
        let loaded = read_sparse_archive(&jhibd_path).unwrap();
        let _ = std::fs::remove_file(&jhibd_path);

        match loaded.payload {
            HaploidSparsePayload::MultiParentAncestry { segments: out, .. } => {
                assert_eq!(out.len(), n_segs);
                assert_eq!(out[0].start_bp, 1);
                assert_eq!(out[n_segs - 1].start_bp, ((n_segs - 1) as u64) * 100 + 1);
            }
            _ => panic!("unexpected payload variant"),
        }

        write_segments_tsv_gz_parallel(&tsv_path, &archive, 4, None).unwrap();
        let mut decoder = MultiGzDecoder::new(File::open(&tsv_path).unwrap());
        let mut text = String::new();
        decoder.read_to_string(&mut text).unwrap();
        let _ = std::fs::remove_file(&tsv_path);

        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), n_segs + 1);
        assert!(lines[0].starts_with("target\thap\tchrom\t"));
        assert!(lines[1].starts_with("T0\t0\tchr1\t1\t100\t"));
        assert!(lines[n_segs].starts_with(&format!(
            "T{}\t0\tchr1\t{}\t{}\t",
            (n_segs - 1) % 4,
            ((n_segs - 1) as u64) * 100 + 1,
            ((n_segs - 1) as u64) * 100 + 100
        )));
    }

    #[test]
    fn tsv_gz_single_thread_writes_single_gzip_member() {
        let segments: Vec<AncestrySegment> = (0..16)
            .map(|i| AncestrySegment {
                target_sample: 0,
                hap: 0,
                chrom_idx: 0,
                start_bp: (i as u64) * 100 + 1,
                end_bp: (i as u64) * 100 + 100,
                start_cm: (i as f32) * 0.01,
                end_cm: ((i + 1) as f32) * 0.01,
                parent_sample: 0,
                parent_hap: 0,
                confidence: 0.99,
                ambiguous_parents: 1,
                n_markers: 20,
            })
            .collect();
        let archive = HaploidSparseArchive {
            version: 1,
            mode: HaploidIbdMode::MultiParentAncestry,
            target_sample_ids: vec!["T0".to_owned()],
            reference_sample_ids: vec!["P0".to_owned()],
            chrom_names: vec!["chr1".to_owned()],
            payload: HaploidSparsePayload::MultiParentAncestry {
                segments,
                chrom_bins: Vec::new(),
            },
            divergent_segments: None,
        };
        let dir = std::env::temp_dir();
        let tsv_path = dir.join(format!(
            "janusx_haploid_st_test_{}.jhibd.tsv.gz",
            std::process::id()
        ));
        write_segments_tsv_gz_parallel(&tsv_path, &archive, 1, None).unwrap();

        // Single-member `GzDecoder` (analogous to `zlib.decompress(..., wbits=31)`)
        // must read the header AND all 16 data rows (17 lines total).
        let mut decoder = GzDecoder::new(File::open(&tsv_path).unwrap());
        let mut text = String::new();
        decoder.read_to_string(&mut text).unwrap();
        let _ = std::fs::remove_file(&tsv_path);

        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 17);
        assert!(lines[0].starts_with("target\thap\tchrom\t"));
        assert!(lines[16].starts_with("T0\t0\tchr1\t1501\t1600\t"));
    }

    #[test]
    fn sparse_archive_v3_round_trips_divergent_segments_and_v2_remains_compatible() {
        use super::{
            inspect_sparse_archive_meta, read_ancestry_segments_archive,
            write_sparse_archive_v2_with_threads, write_sparse_archive_v3_with_threads,
        };
        use crate::haploid::types::DivergentSegment;

        let archive = HaploidSparseArchive {
            version: 3,
            mode: HaploidIbdMode::MultiParentAncestry,
            target_sample_ids: vec!["T0".to_owned()],
            reference_sample_ids: vec!["P0".to_owned(), "P1".to_owned()],
            chrom_names: vec!["chr1".to_owned()],
            payload: HaploidSparsePayload::MultiParentAncestry {
                segments: vec![AncestrySegment {
                    target_sample: 0,
                    hap: 0,
                    chrom_idx: 0,
                    start_bp: 1,
                    end_bp: 1_000_000,
                    start_cm: 0.0,
                    end_cm: 1.0,
                    parent_sample: 0,
                    parent_hap: 0,
                    confidence: 0.99,
                    ambiguous_parents: 1,
                    n_markers: 50,
                }],
                chrom_bins: Vec::new(),
            },
            divergent_segments: None,
        };
        let divergent = vec![DivergentSegment {
            target_sample: 0,
            hap: 0,
            chrom_idx: 0,
            start_bp: 2_000_001,
            end_bp: 3_000_000,
            start_cm: 2.0,
            end_cm: 3.0,
            n_markers: 40,
        }];

        let dir = std::env::temp_dir();
        let v3_path = dir.join(format!(
            "janusx_haploid_v3_test_{}.jhibd",
            std::process::id()
        ));
        let v2_path = dir.join(format!(
            "janusx_haploid_v2_test_{}.jhibd",
            std::process::id()
        ));

        write_sparse_archive_v3_with_threads(&v3_path, &archive, &divergent, &[true], 1, 1)
            .unwrap();
        let meta3 = inspect_sparse_archive_meta(&v3_path).unwrap();
        assert_eq!(meta3.version, 3);
        assert_eq!(meta3.n_bins, 1);
        let loaded3 = read_ancestry_segments_archive(&v3_path).unwrap();
        let generic3 = read_sparse_archive(&v3_path).unwrap();
        let _ = std::fs::remove_file(&v3_path);
        assert!(loaded3.has_divergent_classification);
        assert_eq!(loaded3.segments.len(), 1);
        assert_eq!(loaded3.divergent_segments, divergent);
        assert_eq!(
            generic3.divergent_segments.as_deref(),
            Some(divergent.as_slice())
        );

        write_sparse_archive_v2_with_threads(&v2_path, &archive, &[true], 1, 1).unwrap();
        let loaded2 = read_ancestry_segments_archive(&v2_path).unwrap();
        let generic2 = read_sparse_archive(&v2_path).unwrap();
        let _ = std::fs::remove_file(&v2_path);
        assert!(!loaded2.has_divergent_classification);
        assert!(loaded2.divergent_segments.is_empty());
        assert_eq!(loaded2.segments.len(), 1);
        assert!(generic2.divergent_segments.is_none());
    }

    #[test]
    fn jhibd05_roundtrip_f32_u8_and_jhibd04_backward_compat() {
        use super::super::ancestry::ChromosomeAncestryBinsSparse;
        use super::super::types::DosageEncoding;

        let bins = ChromosomeAncestryBinsSparse {
            chrom_idx: 0,
            n_target_samples: 2,
            n_parents: 3,
            bin_starts_bp: vec![1, 50_001],
            bin_ends_bp: vec![50_000, 100_000],
            bin_starts_cm: vec![0.0, 0.05],
            bin_ends_cm: vec![0.05, 0.10],
            bin_ptr: vec![0, 2, 3],
            sample_idx: vec![0, 0, 0],
            parent_idx: vec![0, 1, 2],
            dosage: vec![0.73, 0.25, 0.40],
            unknown_mass: vec![0.015, 0.0, 0.59, 0.0],
            pruned_mass: vec![0.005, 0.0, 0.01, 0.0],
            missing_mass: vec![0.0, 1.0, 0.0, 1.0],
        };
        assert!(bins.verify_mass_conservation(1e-5).unwrap() <= 1e-5);

        let archive = HaploidSparseArchive {
            version: 5,
            mode: HaploidIbdMode::MultiParentAncestry,
            target_sample_ids: vec!["S0".to_owned(), "S1".to_owned()],
            reference_sample_ids: vec!["P0".to_owned(), "P1".to_owned(), "P2".to_owned()],
            chrom_names: vec!["chr1".to_owned()],
            payload: HaploidSparsePayload::MultiParentAncestry {
                segments: vec![AncestrySegment {
                    target_sample: 0,
                    hap: 0,
                    chrom_idx: 0,
                    start_bp: 1,
                    end_bp: 100_000,
                    start_cm: 0.0,
                    end_cm: 0.10,
                    parent_sample: 0,
                    parent_hap: 0,
                    confidence: 0.9,
                    ambiguous_parents: 1,
                    n_markers: 20,
                }],
                chrom_bins: vec![bins],
            },
            divergent_segments: Some(Vec::new()),
        };

        let tmp = std::env::temp_dir();
        let pid = std::process::id();
        let v5_f32 = tmp.join(format!("janusx_v5_f32_{pid}.jhibd"));
        let v5_u8 = tmp.join(format!("janusx_v5_u8_{pid}.jhibd"));
        let v4_leg = tmp.join(format!("janusx_v4_leg_{pid}.jhibd"));

        write_sparse_archive_v5_with_threads(
            &v5_f32,
            &archive,
            &[],
            &[true, true],
            2,
            DosageEncoding::F32,
            1,
        )
        .unwrap();
        let meta_f32 = inspect_sparse_archive_meta(&v5_f32).unwrap();
        assert_eq!(meta_f32.version, 5);
        let loaded_f32 = read_ancestry_segments_archive(&v5_f32).unwrap();
        assert_eq!(loaded_f32.version, 5);
        assert!(loaded_f32.fallback_chrom_bins[0].has_mass_conservation());
        assert!(
            loaded_f32.fallback_chrom_bins[0]
                .verify_mass_conservation(5e-5)
                .unwrap()
                <= 5e-5
        );
        let _ = std::fs::remove_file(&v5_f32);

        write_sparse_archive_v5_with_threads(
            &v5_u8,
            &archive,
            &[],
            &[true, true],
            2,
            DosageEncoding::U8,
            1,
        )
        .unwrap();
        let loaded_u8 = read_ancestry_segments_archive(&v5_u8).unwrap();
        let cb_u8 = &loaded_u8.fallback_chrom_bins[0];
        assert!(cb_u8.has_mass_conservation());
        // Sum-preserving share quantization preserves per-(bin, sample) total mass to u16 precision.
        assert!(cb_u8.verify_mass_conservation(1e-4).unwrap() <= 1e-4);
        let _ = std::fs::remove_file(&v5_u8);

        // 24 equal founders (1/24 each): sum-preserving U8 must sum to 1.000000 (not 1.035294).
        let n_eq = 24usize;
        let eq_bins = ChromosomeAncestryBinsSparse {
            chrom_idx: 0,
            n_target_samples: 1,
            n_parents: n_eq,
            bin_starts_bp: vec![1],
            bin_ends_bp: vec![50_000],
            bin_starts_cm: vec![0.0],
            bin_ends_cm: vec![0.05],
            bin_ptr: vec![0, n_eq as u64],
            sample_idx: vec![0; n_eq],
            parent_idx: (0..n_eq as u32).collect(),
            dosage: vec![1.0_f32 / n_eq as f32; n_eq],
            unknown_mass: vec![0.0],
            pruned_mass: vec![0.0],
            missing_mass: vec![0.0],
        };
        let eq_v5 = ChromosomeAncestryBinsSparseV5::from_sparse(&eq_bins, DosageEncoding::U8);
        let eq_dec = eq_v5.try_into_sparse().unwrap();
        let eq_sum: f32 = eq_dec.dosage.iter().sum();
        assert!(
            (eq_sum - 1.0).abs() < 1e-5,
            "24 equal founders under sum-preserving U8 must sum to 1.0, got {eq_sum}"
        );
        assert!(eq_dec.verify_mass_conservation(1e-4).unwrap() <= 1e-4);

        // Legacy JHIBD04 write/read must remain 100% compatible.
        write_sparse_archive_v4_with_threads(&v4_leg, &archive, &[], &[true, true], 2, 1).unwrap();
        let meta_v4 = inspect_sparse_archive_meta(&v4_leg).unwrap();
        assert_eq!(meta_v4.version, 4);
        let loaded_v4 = read_ancestry_segments_archive(&v4_leg).unwrap();
        assert_eq!(loaded_v4.version, 4);
        assert!(!loaded_v4.fallback_chrom_bins[0].has_mass_conservation());
        assert_eq!(
            loaded_v4.fallback_chrom_bins[0].dosage,
            vec![0.73, 0.25, 0.40]
        );
        let _ = std::fs::remove_file(&v4_leg);

        // JHIBD01 write/read regression with legacy chrom_bins and empty segments.
        let v1_leg = tmp.join(format!("janusx_v1_leg_{pid}.jhibd"));
        let v1_archive = HaploidSparseArchive {
            version: 1,
            mode: HaploidIbdMode::MultiParentAncestry,
            target_sample_ids: vec!["S0".to_owned(), "S1".to_owned()],
            reference_sample_ids: vec!["P0".to_owned(), "P1".to_owned(), "P2".to_owned()],
            chrom_names: vec!["chr1".to_owned()],
            payload: HaploidSparsePayload::MultiParentAncestry {
                segments: Vec::new(),
                chrom_bins: vec![eq_bins],
            },
            divergent_segments: None,
        };
        write_sparse_archive_with_threads(&v1_leg, &v1_archive, 1).unwrap();
        let loaded_v1_seg = read_ancestry_segments_archive(&v1_leg).unwrap();
        assert_eq!(loaded_v1_seg.version, 1);
        assert_eq!(loaded_v1_seg.fallback_chrom_bins.len(), 1);
        assert_eq!(loaded_v1_seg.fallback_chrom_bins[0].dosage.len(), n_eq);
        assert!(!loaded_v1_seg.fallback_chrom_bins[0].has_mass_conservation());
        let loaded_v1_full = read_sparse_archive(&v1_leg).unwrap();
        assert_eq!(loaded_v1_full.version, 1);

        // Independently encode the pre-V5 fields. The stream ends after the
        // dosage vector, with no trailing divergent_segments Option tag.
        let mut legacy_body = bincode::serialize(&(
            1_u32,
            1_u32,
            vec!["S0"],
            vec!["P0"],
            vec!["chr1"],
            1_u32,
            Vec::<u8>::new(),
            1_u64,
        ))
        .unwrap();
        bincode::serialize_into(
            &mut legacy_body,
            &(
                0_u16,
                1_usize,
                1_usize,
                vec![1_u64],
                vec![100_u64],
                vec![0.0_f32],
                vec![0.05_f32],
                vec![0_u64, 1],
                vec![0_u32],
                vec![0_u32],
                vec![0.5_f32],
            ),
        )
        .unwrap();
        let mut historical_bytes = b"JHIBD01\0".to_vec();
        historical_bytes.extend(zstd::encode_all(legacy_body.as_slice(), 3).unwrap());
        std::fs::write(&v1_leg, historical_bytes).unwrap();
        let legacy_segments = read_ancestry_segments_archive(&v1_leg).unwrap();
        assert_eq!(legacy_segments.fallback_chrom_bins[0].dosage, [0.5]);
        let legacy_full = read_sparse_archive(&v1_leg).unwrap();
        let HaploidSparsePayload::MultiParentAncestry { chrom_bins, .. } = legacy_full.payload
        else {
            panic!("expected legacy ancestry payload");
        };
        assert_eq!(chrom_bins[0].dosage, [0.5]);
        assert!(legacy_full.divergent_segments.is_none());
        let _ = std::fs::remove_file(&v1_leg);
    }

    #[test]
    fn stream_jhibd_view_matches_write_segments_tsv_gz_and_handles_mass_audit() {
        use super::super::ancestry::ChromosomeAncestryBinsSparse;
        use super::super::types::DosageEncoding;
        use super::{parse_jhibd_region, stream_jhibd_view, JhibdViewMode, JhibdViewOptions};

        let tmp = std::env::temp_dir();
        let pid = std::process::id();

        // 1) PairwiseIbd byte-for-byte equivalence with write_segments_tsv_gz
        let pw_archive = HaploidSparseArchive {
            version: 2,
            mode: HaploidIbdMode::PairwiseIbd,
            target_sample_ids: vec!["L1".to_owned(), "L2".to_owned()],
            reference_sample_ids: Vec::new(),
            chrom_names: vec!["chr1".to_owned()],
            payload: HaploidSparsePayload::PairwiseIbd {
                segments: vec![IbdSegment {
                    sample1: 0,
                    hap1: 0,
                    sample2: 1,
                    hap2: 0,
                    track2: Some((1, 1)),
                    chrom_idx: 0,
                    start_bp: 1000,
                    end_bp: 500_000,
                    start_cm: 0.1,
                    end_cm: 5.0,
                    ibd_type: 2,
                    n_markers: 250,
                    mismatch_rate: 0.002,
                }],
                kinship_csr: SparseIbdKinshipCsr {
                    n_samples: 2,
                    total_genome_cm: 10.0,
                    row_ptr: vec![0, 1, 1],
                    col_idx: vec![1],
                    ibd1_frac: vec![0.0],
                    ibd2_frac: vec![0.49],
                    kinship: vec![0.245],
                },
            },
            divergent_segments: None,
        };
        let pw_jhibd = tmp.join(format!("janusx_view_pw_{pid}.jhibd"));
        let pw_tsv = tmp.join(format!("janusx_view_pw_{pid}.tsv.gz"));
        write_sparse_archive(&pw_jhibd, &pw_archive).unwrap();
        write_segments_tsv_gz_parallel(&pw_tsv, &pw_archive, 1, None).unwrap();
        let mut expected_pw = String::new();
        GzDecoder::new(File::open(&pw_tsv).unwrap())
            .read_to_string(&mut expected_pw)
            .unwrap();
        let mut got_pw = Vec::new();
        stream_jhibd_view(&pw_jhibd, &JhibdViewOptions::default(), &mut got_pw).unwrap();
        assert_eq!(String::from_utf8(got_pw).unwrap(), expected_pw);
        let _ = std::fs::remove_file(&pw_jhibd);
        let _ = std::fs::remove_file(&pw_tsv);

        // 2) MultiParentAncestry JHIBD05 (U8): segments byte-for-byte equivalence + empty/missing cell in `mass` mode
        let bins = ChromosomeAncestryBinsSparse {
            chrom_idx: 0,
            n_target_samples: 2,
            n_parents: 3,
            bin_starts_bp: vec![1, 50_001],
            bin_ends_bp: vec![50_000, 100_000],
            bin_starts_cm: vec![0.0, 0.05],
            bin_ends_cm: vec![0.05, 0.10],
            bin_ptr: vec![0, 2, 3],
            sample_idx: vec![0, 0, 0],
            parent_idx: vec![0, 1, 2],
            dosage: vec![0.73, 0.25, 0.40],
            unknown_mass: vec![0.015, 0.0, 0.59, 0.0],
            pruned_mass: vec![0.005, 0.0, 0.01, 0.0],
            missing_mass: vec![0.0, 1.0, 0.0, 1.0],
        };
        let anc_archive = HaploidSparseArchive {
            version: 5,
            mode: HaploidIbdMode::MultiParentAncestry,
            target_sample_ids: vec!["S0".to_owned(), "S1".to_owned()],
            reference_sample_ids: vec!["P0".to_owned(), "P1".to_owned(), "P2".to_owned()],
            chrom_names: vec!["chr1".to_owned()],
            payload: HaploidSparsePayload::MultiParentAncestry {
                segments: vec![AncestrySegment {
                    target_sample: 0,
                    hap: 0,
                    chrom_idx: 0,
                    start_bp: 1,
                    end_bp: 100_000,
                    start_cm: 0.0,
                    end_cm: 0.10,
                    parent_sample: 0,
                    parent_hap: 0,
                    confidence: 0.9,
                    ambiguous_parents: 1,
                    n_markers: 20,
                }],
                chrom_bins: vec![bins],
            },
            divergent_segments: Some(Vec::new()),
        };
        let anc_jhibd = tmp.join(format!("janusx_view_v5_{pid}.jhibd"));
        let anc_tsv = tmp.join(format!("janusx_view_v5_{pid}.tsv.gz"));
        write_sparse_archive_v5_with_threads(
            &anc_jhibd,
            &anc_archive,
            &[],
            &[true, true],
            2,
            DosageEncoding::U8,
            1,
        )
        .unwrap();
        write_segments_tsv_gz_parallel(&anc_tsv, &anc_archive, 1, None).unwrap();
        let mut expected_anc = String::new();
        GzDecoder::new(File::open(&anc_tsv).unwrap())
            .read_to_string(&mut expected_anc)
            .unwrap();

        let mut got_seg = Vec::new();
        stream_jhibd_view(
            &anc_jhibd,
            &JhibdViewOptions {
                mode: JhibdViewMode::Segments,
                ..Default::default()
            },
            &mut got_seg,
        )
        .unwrap();
        assert_eq!(String::from_utf8(got_seg).unwrap(), expected_anc);

        let (rc, rs, re) = parse_jhibd_region("1:1-50000").unwrap();
        let mut got_mass = Vec::new();
        stream_jhibd_view(
            &anc_jhibd,
            &JhibdViewOptions {
                mode: JhibdViewMode::Mass,
                include_header: true,
                region_chrom: Some(rc),
                region_start: rs,
                region_end: re,
                ..Default::default()
            },
            &mut got_mass,
        )
        .unwrap();
        let mass_txt = String::from_utf8(got_mass).unwrap();
        assert!(mass_txt.contains("##format=janusx.ibd.jhibd.v5"));
        assert!(mass_txt.contains("chr1\t1\t50000\tS1\t0.000000\t0.000000\t0.000000\t1.000000"));

        let mut got_hdr = Vec::new();
        stream_jhibd_view(
            &anc_jhibd,
            &JhibdViewOptions {
                mode: JhibdViewMode::HeaderOnly,
                ..Default::default()
            },
            &mut got_hdr,
        )
        .unwrap();
        let hdr_txt = String::from_utf8(got_hdr).unwrap();
        assert!(hdr_txt.contains("##n_targets=2"));
        assert!(!hdr_txt.contains("chrom\tstart_bp"));

        // Reject non-finite min_dosage (NaN / Inf)
        let mut sink_buf = Vec::new();
        assert!(stream_jhibd_view(
            &anc_jhibd,
            &JhibdViewOptions {
                min_dosage: f32::NAN,
                ..Default::default()
            },
            &mut sink_buf,
        )
        .is_err());

        // Non-ASCII UTF-8 chromosome names (e.g. "éé7") must never panic in norm_chrom_name
        assert_eq!(parse_jhibd_region("éé7").unwrap().0, "éé7");
        assert_eq!(parse_jhibd_region("CHRéé7:1-100").unwrap().0, "éé7");

        // Corrupted out-of-range parent_sample index must return a parse Err instead of panicking
        let bad_archive = HaploidSparseArchive {
            version: 2,
            mode: HaploidIbdMode::MultiParentAncestry,
            target_sample_ids: vec!["S0".to_owned()],
            reference_sample_ids: vec!["P0".to_owned(), "P1".to_owned()],
            chrom_names: vec!["chr1".to_owned()],
            payload: HaploidSparsePayload::MultiParentAncestry {
                segments: vec![AncestrySegment {
                    target_sample: 0,
                    hap: 0,
                    chrom_idx: 0,
                    start_bp: 1,
                    end_bp: 1000,
                    start_cm: 0.0,
                    end_cm: 0.01,
                    parent_sample: 25,
                    parent_hap: 0,
                    confidence: 0.9,
                    ambiguous_parents: 1,
                    n_markers: 10,
                }],
                chrom_bins: Vec::new(),
            },
            divergent_segments: None,
        };
        let bad_jhibd = tmp.join(format!("janusx_view_bad_parent_{pid}.jhibd"));
        write_sparse_archive(&bad_jhibd, &bad_archive).unwrap();
        let mut bad_out = Vec::new();
        let bad_err = stream_jhibd_view(
            &bad_jhibd,
            &JhibdViewOptions {
                mode: JhibdViewMode::Segments,
                ..Default::default()
            },
            &mut bad_out,
        )
        .unwrap_err();
        assert!(
            bad_err.contains("parent_sample=25"),
            "unexpected error: {bad_err}"
        );
        let _ = std::fs::remove_file(&bad_jhibd);

        // Corrupted JHIBD05 U8 bins: short bin_ptr, out-of-range bin_ptr end, and missing mass arrays
        let make_u8_v5 = |bin_ptr: Vec<u64>, kept_u16: Vec<u16>, unk_u16: Vec<u16>| {
            ChromosomeAncestryBinsSparseV5 {
                chrom_idx: 0,
                n_target_samples: 1,
                n_parents: 2,
                bin_starts_bp: vec![1],
                bin_ends_bp: vec![50_000],
                bin_starts_cm: vec![0.0],
                bin_ends_cm: vec![0.05],
                bin_ptr,
                sample_idx: vec![0, 0],
                parent_idx: vec![0, 1],
                dosages: super::EncodedDosagesV5::U8 {
                    shares: vec![128, 127],
                    kept_mass_u16: kept_u16,
                },
                unknown_mass_u16: unk_u16,
                pruned_mass_u16: vec![0],
                missing_mass_u16: vec![0],
            }
        };
        assert!(make_u8_v5(vec![0], vec![65535], vec![0])
            .try_into_sparse()
            .unwrap_err()
            .contains("bin_ptr=1"));
        assert!(make_u8_v5(vec![0, 3], vec![65535], vec![0])
            .try_into_sparse()
            .unwrap_err()
            .contains("invalid bin_ptr boundaries"));
        assert!(make_u8_v5(vec![1, 2], vec![65535], vec![0])
            .try_into_sparse()
            .unwrap_err()
            .contains("start=1, end=2"));
        assert!(make_u8_v5(vec![0, 1], vec![65535], vec![0])
            .try_into_sparse()
            .unwrap_err()
            .contains("start=0, end=1"));
        assert!(make_u8_v5(vec![0, 2], vec![], vec![0])
            .try_into_sparse()
            .unwrap_err()
            .contains("kept_mass_u16"));
        assert!(make_u8_v5(vec![0, 2], vec![65535], vec![])
            .try_into_sparse()
            .unwrap_err()
            .contains("unknown_mass_u16"));

        let _ = std::fs::remove_file(&anc_jhibd);
        let _ = std::fs::remove_file(&anc_tsv);
    }
}
