use numpy::PyArray1;
use numpy::PyArrayMethods;
use numpy::PyReadonlyArray1;
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::Bound;
use pyo3::BoundObject;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

#[cfg(test)]
use crate::bedmath::decode_row_centered_full_lut_f64;
use crate::bedmath::{decode_row_centered_full_lut, packed_byte_lut, packed_pair_lut};
#[cfg(test)]
use crate::blas::cblas_dsyrk_dispatch;
use crate::blas::{
    cblas_ssyrk_dispatch, CblasInt, OpenBlasThreadGuard, CBLAS_COL_MAJOR, CBLAS_TRANS, CBLAS_UPPER,
};
use crate::math_ld::{
    build_bitplanes_u64, build_bitplanes_u64_for_samples, build_row_bitplanes_u64_with_aux,
    classify_ld_pair_by_maf, compute_packed_row_stats, compute_packed_row_stats_for_samples,
    dot_nomiss_pair_bitplanes, dot_nomiss_pair_from_packed, dot_nomiss_row_bitplanes,
    fill_row_bitplanes_hlav_u64, packed_prune_kernel_stats as packed_prune_kernel_stats_core,
    r2_pairwise_complete_bitplanes, r2_pairwise_complete_bitplanes_cached_masks,
    r2_pairwise_complete_from_packed, PackedRowStats,
};
use crate::stats_common::{get_cached_pool, map_err_string_to_py};

#[inline]
fn should_write_output_site(max_output_sites: Option<usize>, written: usize) -> bool {
    max_output_sites.map(|lim| written < lim).unwrap_or(true)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LdPruneMode {
    Fast,
    Strict,
}

#[inline]
fn resolve_ld_prune_mode() -> LdPruneMode {
    let raw = std::env::var("JX_LD_PRUNE_MODE")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "".to_string());
    // Strict semantics are now the default/only supported runtime behavior.
    // Legacy env tokens are accepted for compatibility and map to strict.
    match raw.as_str() {
        "strict" | "plink" | "exact" | "fast" | "" => LdPruneMode::Strict,
        _ => LdPruneMode::Strict,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LdR2Kernel {
    Blas,
    Bitwise,
}

#[inline]
fn resolve_ld_r2_kernel() -> LdR2Kernel {
    let raw = std::env::var("JX_LD_R2_KERNEL")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "".to_string());
    match raw.as_str() {
        "bitwise" | "packed" => LdR2Kernel::Bitwise,
        "blas" | "syrk" | "" => LdR2Kernel::Blas,
        _ => LdR2Kernel::Blas,
    }
}

#[inline]
fn ld_gpu_enabled() -> bool {
    !matches!(
        std::env::var("JX_LD_GPU")
            .unwrap_or_else(|_| "1".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Minimum LD block size and FLOP-equivalent (`m * m * n`) for `Auto` mode GPU offload.
/// Explicit `Force` mode (`-device gpu0`, `JX_BED2BIT_GPU=1|cuda|metal|ascend`) bypasses this.
const LD_AUTO_GPU_MIN_M: usize = 512;
const LD_AUTO_GPU_MIN_WORK: u64 = 2_000_000_000;

fn resolve_ld_gpu_context(
    m: usize,
    n_samples: usize,
) -> PyResult<Option<Arc<crate::bed2bit_gpu::Bed2BitGpuContext>>> {
    if resolve_ld_r2_kernel() != LdR2Kernel::Blas || !ld_gpu_enabled() || m <= 1 {
        return Ok(None);
    }
    if crate::bed2bit_gpu::Bed2BitGpuMode::from_env() == crate::bed2bit_gpu::Bed2BitGpuMode::Auto {
        let work = (m as u64)
            .saturating_mul(m as u64)
            .saturating_mul(n_samples as u64);
        if m < LD_AUTO_GPU_MIN_M || work < LD_AUTO_GPU_MIN_WORK {
            return Ok(None);
        }
    }
    crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(m, m, n_samples)
        .map_err(crate::bed2bit_gpu::Bed2BitGpuInitError::new_err)
}

#[inline]
fn ld_timing_enabled() -> bool {
    for var in ["JX_LD_TIMING", "JX_GWAS_TIMING"] {
        if let Ok(raw) = std::env::var(var) {
            if matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            ) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn effective_threads(threads: usize) -> usize {
    if threads > 0 {
        threads
    } else {
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
    }
}

#[inline]
fn ld_prune_row_is_noninformative(stats: PackedRowStats, n_samples: usize) -> bool {
    n_samples >= 2 && !(stats.maf > 0.0)
}

#[pyfunction]
#[pyo3(signature = (reset=false))]
pub fn packed_prune_kernel_stats(
    reset: bool,
) -> (String, bool, bool, bool, u64, u64, u64, u64, f64) {
    packed_prune_kernel_stats_core(reset)
}

fn prune_one_chrom_packed(
    idx_list: &[usize],
    pos_vec: &[i64],
    n_samples: usize,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    stats: &[PackedRowStats],
    bitplane_h: &[u64],
    bitplane_l: &[u64],
    bitplane_m: &[u64],
    bitplane_words: usize,
    bitplane_masks: &[u64],
    enable_intra_chrom_parallel: bool,
    intra_parallel_min_neighbors: usize,
    mode: LdPruneMode,
) -> Vec<bool> {
    let l = idx_list.len();
    let mut dropped: Vec<bool> = idx_list
        .iter()
        .map(|&idx| ld_prune_row_is_noninformative(stats[idx], n_samples))
        .collect();
    if l <= 1 {
        return dropped;
    }

    let denom = (n_samples.saturating_sub(1)).max(1) as f64;
    let n_samples_f = n_samples as f64;
    let eps = 1e-12_f64;
    let prune_r2_thresh = r2_threshold * (1.0_f64 + eps);
    let step = step_variants.max(1);
    let use_bp = window_bp.is_some();
    let mut pos_sorted = true;
    for k in 1..l {
        if pos_vec[idx_list[k]] < pos_vec[idx_list[k - 1]] {
            pos_sorted = false;
            break;
        }
    }
    let mut bp_end_ptr = 1usize;

    if mode == LdPruneMode::Fast {
        let mut block_start = 0usize;
        while block_start < l {
            let block_end = (block_start + step).min(l);
            for li in block_start..block_end {
                if dropped[li] {
                    continue;
                }
                let end = if use_bp {
                    let bp = window_bp.unwrap_or(1);
                    if pos_sorted {
                        if bp_end_ptr < li + 1 {
                            bp_end_ptr = li + 1;
                        }
                        let target = pos_vec[idx_list[li]].saturating_add(bp);
                        while bp_end_ptr < l && pos_vec[idx_list[bp_end_ptr]] <= target {
                            bp_end_ptr += 1;
                        }
                        bp_end_ptr
                    } else {
                        let mut e = li + 1;
                        let p0 = pos_vec[idx_list[li]];
                        while e < l {
                            let d = pos_vec[idx_list[e]].saturating_sub(p0);
                            if d <= bp {
                                e += 1;
                            } else if pos_vec[idx_list[e]] > p0 {
                                break;
                            } else {
                                e += 1;
                            }
                        }
                        e
                    }
                } else {
                    (li + window_variants.unwrap_or(1)).min(l)
                };
                if end <= li + 1 {
                    continue;
                }

                let gi = idx_list[li];
                let st_i = stats[gi];
                let off_i = gi * bitplane_words;
                let hi_i = &bitplane_h[off_i..off_i + bitplane_words];
                let li_i = &bitplane_l[off_i..off_i + bitplane_words];
                let mi_i = &bitplane_m[off_i..off_i + bitplane_words];
                let mut drop_i = false;
                let mut drop_low: Vec<usize> = Vec::new();
                let classify_lj = |lj: usize| -> Option<u8> {
                    if dropped[lj] {
                        return None;
                    }
                    let gj = idx_list[lj];
                    let st_j = stats[gj];
                    let off_j = gj * bitplane_words;
                    let hi_j = &bitplane_h[off_j..off_j + bitplane_words];
                    let li_j = &bitplane_l[off_j..off_j + bitplane_words];
                    let mi_j = &bitplane_m[off_j..off_j + bitplane_words];
                    let r2 = if !st_i.has_missing && !st_j.has_missing {
                        let dot_imp = dot_nomiss_pair_bitplanes(
                            gi,
                            gj,
                            bitplane_h,
                            bitplane_l,
                            bitplane_words,
                            bitplane_masks,
                        );
                        let cov = dot_imp - n_samples_f * st_i.mean * st_j.mean;
                        let denom_corr = denom * st_i.std * st_j.std;
                        let corr = if denom_corr > 0.0_f64 {
                            cov / denom_corr
                        } else {
                            0.0_f64
                        };
                        corr * corr
                    } else {
                        r2_pairwise_complete_bitplanes(
                            hi_i,
                            li_i,
                            mi_i,
                            hi_j,
                            li_j,
                            mi_j,
                            bitplane_masks,
                        )
                        .unwrap_or(f64::NAN)
                    };
                    if !(r2.is_finite() && r2 > prune_r2_thresh) {
                        return None;
                    }
                    Some(classify_ld_pair_by_maf(st_i.maf, st_j.maf, eps))
                };

                let n_neighbors = end.saturating_sub(li + 1);
                if enable_intra_chrom_parallel && n_neighbors >= intra_parallel_min_neighbors {
                    let decisions: Vec<(usize, u8)> = ((li + 1)..end)
                        .into_par_iter()
                        .filter_map(|lj| classify_lj(lj).map(|tag| (lj, tag)))
                        .collect();
                    if decisions.iter().any(|(_, tag)| *tag == 1u8) {
                        drop_i = true;
                    } else {
                        drop_low.extend(decisions.into_iter().filter_map(|(lj, tag)| {
                            if tag == 2u8 {
                                Some(lj)
                            } else {
                                None
                            }
                        }));
                    }
                } else {
                    for lj in (li + 1)..end {
                        if let Some(tag) = classify_lj(lj) {
                            if tag == 1u8 {
                                drop_i = true;
                                break;
                            }
                            drop_low.push(lj);
                        }
                    }
                }

                if drop_i {
                    dropped[li] = true;
                } else if !drop_low.is_empty() {
                    for j in drop_low {
                        dropped[j] = true;
                    }
                }
            }
            block_start = block_start.saturating_add(step);
        }
        return dropped;
    }

    let mut first_unchecked = vec![0usize; l];
    for (li, slot) in first_unchecked.iter_mut().enumerate() {
        *slot = li.saturating_add(1);
    }

    let mut block_start = 0usize;
    while block_start < l {
        let end = if use_bp {
            let bp = window_bp.unwrap_or(1);
            if pos_sorted {
                if bp_end_ptr < block_start + 1 {
                    bp_end_ptr = block_start + 1;
                }
                let target = pos_vec[idx_list[block_start]].saturating_add(bp);
                while bp_end_ptr < l && pos_vec[idx_list[bp_end_ptr]] <= target {
                    bp_end_ptr += 1;
                }
                bp_end_ptr
            } else {
                let mut e = block_start + 1;
                let p0 = pos_vec[idx_list[block_start]];
                while e < l {
                    let d = pos_vec[idx_list[e]].saturating_sub(p0);
                    if d <= bp {
                        e += 1;
                    } else if pos_vec[idx_list[e]] > p0 {
                        break;
                    } else {
                        e += 1;
                    }
                }
                e
            }
        } else {
            (block_start + window_variants.unwrap_or(1)).min(l)
        };

        if end > block_start + 1 {
            loop {
                let mut at_least_one_prune = false;
                for li in block_start..end.saturating_sub(1) {
                    if dropped[li] {
                        continue;
                    }
                    let scan_min = first_unchecked[li].max(block_start.saturating_add(1));
                    if scan_min >= end {
                        first_unchecked[li] = end;
                        continue;
                    }

                    let gi = idx_list[li];
                    let st_i = stats[gi];
                    let off_i = gi * bitplane_words;
                    let hi_i = &bitplane_h[off_i..off_i + bitplane_words];
                    let li_i = &bitplane_l[off_i..off_i + bitplane_words];
                    let mi_i = &bitplane_m[off_i..off_i + bitplane_words];
                    let mut pruned_this_round = false;
                    let mut lj = scan_min;
                    while lj < end {
                        if dropped[lj] {
                            lj = lj.saturating_add(1);
                            continue;
                        }
                        let gj = idx_list[lj];
                        let st_j = stats[gj];
                        let off_j = gj * bitplane_words;
                        let hi_j = &bitplane_h[off_j..off_j + bitplane_words];
                        let li_j = &bitplane_l[off_j..off_j + bitplane_words];
                        let mi_j = &bitplane_m[off_j..off_j + bitplane_words];
                        let r2 = if !st_i.has_missing && !st_j.has_missing {
                            let dot_imp = dot_nomiss_pair_bitplanes(
                                gi,
                                gj,
                                bitplane_h,
                                bitplane_l,
                                bitplane_words,
                                bitplane_masks,
                            );
                            let cov = dot_imp - n_samples_f * st_i.mean * st_j.mean;
                            let denom_corr = denom * st_i.std * st_j.std;
                            let corr = if denom_corr > 0.0_f64 {
                                cov / denom_corr
                            } else {
                                0.0_f64
                            };
                            corr * corr
                        } else {
                            r2_pairwise_complete_bitplanes(
                                hi_i,
                                li_i,
                                mi_i,
                                hi_j,
                                li_j,
                                mi_j,
                                bitplane_masks,
                            )
                            .unwrap_or(f64::NAN)
                        };
                        if r2.is_finite() && r2 > prune_r2_thresh {
                            at_least_one_prune = true;
                            pruned_this_round = true;
                            let tag = classify_ld_pair_by_maf(st_i.maf, st_j.maf, eps);
                            if tag == 1u8 {
                                dropped[li] = true;
                            } else {
                                dropped[lj] = true;
                                let mut nxt = lj.saturating_add(1);
                                while nxt < end && dropped[nxt] {
                                    nxt = nxt.saturating_add(1);
                                }
                                first_unchecked[li] = nxt;
                            }
                            break;
                        }
                        lj = lj.saturating_add(1);
                    }

                    if !pruned_this_round && !dropped[li] {
                        first_unchecked[li] = end;
                    }
                }
                if !at_least_one_prune {
                    break;
                }
            }
        }

        if end >= l {
            break;
        }
        block_start = block_start.saturating_add(step);
    }
    dropped
}

fn bed_packed_ld_prune_keep(
    packed_flat: &[u8],
    m: usize,
    bytes_per_snp: usize,
    n_samples: usize,
    ld_sample_indices: &[usize],
    chrom_vec: &[i32],
    pos_vec: &[i64],
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    threads: usize,
) -> Result<Vec<bool>, String> {
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }
    if m == 0 {
        return Ok(Vec::new());
    }
    let expected_bps = (n_samples + 3) / 4;
    if bytes_per_snp != expected_bps {
        return Err(format!(
            "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps} for n_samples={n_samples}"
        ));
    }
    if packed_flat.len() != m.saturating_mul(bytes_per_snp) {
        return Err(format!(
            "packed payload length mismatch: got {}, expected {}",
            packed_flat.len(),
            m.saturating_mul(bytes_per_snp)
        ));
    }
    if ld_sample_indices.iter().any(|&idx| idx >= n_samples)
        || ld_sample_indices.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err("LD sample indices must be unique, increasing, and in range".to_string());
    }
    if ld_sample_indices.len() < 2 {
        return Ok(vec![true; m]);
    }
    if chrom_vec.len() != m {
        return Err(format!(
            "chrom_codes length mismatch: got {}, expected {m}",
            chrom_vec.len()
        ));
    }
    if pos_vec.len() != m {
        return Err(format!(
            "positions length mismatch: got {}, expected {m}",
            pos_vec.len()
        ));
    }
    if !(r2_threshold.is_finite() && r2_threshold > 0.0 && r2_threshold <= 1.0) {
        return Err("r2_threshold must be finite and in (0, 1]".to_string());
    }
    if step_variants == 0 {
        return Err("step_variants must be > 0".to_string());
    }
    if window_bp.is_none() && window_variants.is_none() {
        return Err("provide one of window_bp or window_variants".to_string());
    }
    if let Some(bp) = window_bp {
        if bp <= 0 {
            return Err("window_bp must be > 0".to_string());
        }
    }
    if let Some(wv) = window_variants {
        if wv == 0 {
            return Err("window_variants must be > 0".to_string());
        }
    }

    let use_all_samples = ld_sample_indices.len() == n_samples
        && ld_sample_indices
            .iter()
            .enumerate()
            .all(|(idx, &sample_idx)| idx == sample_idx);
    let ld_n_samples = ld_sample_indices.len();
    let mut stats = vec![PackedRowStats::default(); m];
    let byte_lut = packed_byte_lut();
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    {
        let mut run = || {
            stats.par_iter_mut().enumerate().for_each(|(row_idx, st)| {
                let row = &packed_flat[row_idx * bytes_per_snp..(row_idx + 1) * bytes_per_snp];
                if use_all_samples {
                    *st = compute_packed_row_stats(row, n_samples, byte_lut);
                } else {
                    *st = compute_packed_row_stats_for_samples(row, ld_sample_indices);
                }
            });
        };
        if let Some(tp) = &pool {
            tp.install(run);
        } else {
            run();
        }
    }

    let mut by_chr: HashMap<i32, Vec<usize>> = HashMap::new();
    for i in 0..m {
        by_chr.entry(chrom_vec[i]).or_default().push(i);
    }
    let chrom_groups: Vec<Vec<usize>> = by_chr.into_values().collect();

    let (bitplane_h, bitplane_l, bitplane_m, bitplane_words, bitplane_masks) = if use_all_samples {
        build_bitplanes_u64(packed_flat, m, bytes_per_snp, n_samples, pool.as_ref())
    } else {
        build_bitplanes_u64_for_samples(
            packed_flat,
            m,
            bytes_per_snp,
            ld_sample_indices,
            pool.as_ref(),
        )
    };
    let mode = resolve_ld_prune_mode();
    let worker_ct = if threads > 0 {
        threads
    } else {
        rayon::current_num_threads()
    };
    let max_chrom_group = chrom_groups.iter().map(|g| g.len()).max().unwrap_or(0usize);
    // Refined intra/outer parallel strategy:
    // - Always enable for single chromosome.
    // - Also enable when chromosome groups are few relative to workers and one
    //   group is large enough to dominate runtime.
    let enable_intra_chrom_parallel = chrom_groups.len() == 1
        || ((chrom_groups.len().saturating_mul(2) <= worker_ct) && (max_chrom_group >= 50_000));
    let intra_parallel_min_neighbors = 64usize;
    let dropped_groups: Vec<Vec<bool>> = {
        let run = || {
            chrom_groups
                .par_iter()
                .map(|idx_list| {
                    prune_one_chrom_packed(
                        idx_list,
                        pos_vec,
                        ld_n_samples,
                        window_bp,
                        window_variants,
                        step_variants,
                        r2_threshold,
                        &stats,
                        &bitplane_h,
                        &bitplane_l,
                        &bitplane_m,
                        bitplane_words,
                        &bitplane_masks,
                        enable_intra_chrom_parallel,
                        intra_parallel_min_neighbors,
                        mode,
                    )
                })
                .collect::<Vec<Vec<bool>>>()
        };
        if let Some(tp) = &pool {
            tp.install(run)
        } else {
            run()
        }
    };

    let mut keep = vec![true; m];
    for (idx_list, dropped) in chrom_groups.iter().zip(dropped_groups.iter()) {
        for (local_idx, &global_idx) in idx_list.iter().enumerate() {
            if dropped[local_idx] {
                keep[global_idx] = false;
            }
        }
    }
    Ok(keep)
}

#[pyfunction]
pub fn bed_fam_founder_indices(prefix: String) -> PyResult<Vec<i64>> {
    let prefix = crate::gload::canonicalize_plink_source(&prefix);
    if prefix.is_empty() {
        return Err(PyRuntimeError::new_err("PLINK prefix must not be empty"));
    }
    crate::gfcore::read_fam_founder_indices(&prefix)
        .map(|indices| indices.into_iter().map(|idx| idx as i64).collect())
        .map_err(map_err_string_to_py)
}

#[inline]
fn normalize_chr_token(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 3 && t[..3].eq_ignore_ascii_case("chr") {
        t[3..].to_string()
    } else {
        t.to_string()
    }
}

#[inline]
fn normalize_direct_filter_chr_key(s: &str) -> String {
    let mut t = normalize_chr_token(s).trim().to_ascii_uppercase();
    if t == "M" {
        t = "MT".to_string();
    }
    t
}

#[inline]
fn is_simple_snp_allele_local(allele: &str) -> bool {
    let a = allele.trim().to_ascii_uppercase();
    matches!(a.as_str(), "A" | "C" | "G" | "T")
}

#[inline]
fn is_simple_biallelic_snp_local(ref_allele: &str, alt_allele: &str) -> bool {
    let ref_a = ref_allele.trim().to_ascii_uppercase();
    let alt_a = alt_allele.trim().to_ascii_uppercase();
    if ref_a.is_empty()
        || alt_a.is_empty()
        || ref_a == "."
        || alt_a == "."
        || ref_a.contains(',')
        || alt_a.contains(',')
        || ref_a == alt_a
    {
        return false;
    }
    ref_a.len() == 1
        && alt_a.len() == 1
        && is_simple_snp_allele_local(&ref_a)
        && is_simple_snp_allele_local(&alt_a)
}

fn parse_bim_line_direct_filter_site(
    line: &str,
    line_no: usize,
    path: &str,
) -> Result<(String, i64, String, String), String> {
    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
    let cols: Vec<&str> = trimmed.split_whitespace().collect();
    if cols.len() < 6 {
        return Err(format!(
            "{path}:{line_no}: invalid BIM row (need >= 6 columns)"
        ));
    }
    let chrom = normalize_direct_filter_chr_key(cols[0]);
    let pos = cols[3]
        .parse::<f64>()
        .map_err(|e| format!("{path}:{line_no}: invalid BIM position: {e}"))? as i64;
    Ok((chrom, pos, cols[4].to_string(), cols[5].to_string()))
}

fn build_direct_filter_range_map(
    ranges: &[(String, i64, i64)],
) -> Result<HashMap<String, Vec<(i64, i64)>>, String> {
    let mut out: HashMap<String, Vec<(i64, i64)>> = HashMap::new();
    for (i, (chrom_raw, start_raw, end_raw)) in ranges.iter().enumerate() {
        let chrom = normalize_direct_filter_chr_key(chrom_raw);
        let mut start = *start_raw;
        let mut end = *end_raw;
        if start < 0 || end < 0 {
            return Err(format!(
                "ranges[{i}] start/end must be >= 0, got ({start}, {end})"
            ));
        }
        if start > end {
            std::mem::swap(&mut start, &mut end);
        }
        out.entry(chrom).or_default().push((start, end));
    }
    Ok(out)
}

fn scan_selected_snp_indices_from_bim(
    prefix: &str,
    snp_sites: Option<&[(String, i64)]>,
    bim_range: Option<&(String, i64, i64)>,
    chr_keys: Option<&[String]>,
    bp_min: Option<i64>,
    bp_max: Option<i64>,
    ranges: Option<&[(String, i64, i64)]>,
    require_simple_snp: bool,
) -> Result<Vec<i64>, String> {
    let selected_sites: Option<HashSet<(String, i64)>> = snp_sites.map(|pairs| {
        let mut set = HashSet::with_capacity(pairs.len());
        for (chrom, pos) in pairs.iter() {
            set.insert((normalize_direct_filter_chr_key(chrom), *pos));
        }
        set
    });
    let normalized_bim_range: Option<(String, i64, i64)> = bim_range.map(|(chrom, start, end)| {
        let mut start2 = *start;
        let mut end2 = *end;
        if start2 > end2 {
            std::mem::swap(&mut start2, &mut end2);
        }
        (normalize_direct_filter_chr_key(chrom), start2, end2)
    });
    let normalized_chr_keys: Option<HashSet<String>> = chr_keys.map(|keys| {
        keys.iter()
            .map(|k| normalize_direct_filter_chr_key(k))
            .collect()
    });
    let normalized_ranges = match ranges {
        Some(v) => Some(build_direct_filter_range_map(v)?),
        None => None,
    };

    let mut out_idx: Vec<i64> = Vec::new();
    if crate::gfcore::genotype_prefix_uses_pgen(prefix) {
        let (pvar_path, reader) = crate::pgen::open_pvar_reader(prefix)?;
        let pvar_label = pvar_path.display().to_string();
        let mut chrom_col: Option<usize> = None;
        let mut pos_col: Option<usize> = None;
        let mut ref_col: Option<usize> = None;
        let mut alt_col: Option<usize> = None;
        let mut variant_idx = 0usize;

        for (line_no0, line_res) in reader.lines().enumerate() {
            let line_no = line_no0 + 1;
            let line = line_res.map_err(|e| format!("{pvar_label}:{line_no}: {e}"))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("##") {
                continue;
            }
            if trimmed.starts_with('#') {
                for (idx, field) in trimmed.split_whitespace().enumerate() {
                    match field.trim_start_matches('#').to_ascii_uppercase().as_str() {
                        "CHROM" => chrom_col = Some(idx),
                        "POS" => pos_col = Some(idx),
                        "REF" => ref_col = Some(idx),
                        "ALT" => alt_col = Some(idx),
                        _ => {}
                    }
                }
                if chrom_col.is_none() || pos_col.is_none() || ref_col.is_none() || alt_col.is_none() {
                    return Err(format!(
                        "{pvar_label}:{line_no}: PVAR header must include CHROM, POS, REF, and ALT"
                    ));
                }
                continue;
            }
            let c_idx = chrom_col.ok_or_else(|| {
                format!("{pvar_label}:{line_no}: PVAR must include a #CHROM header")
            })?;
            let p_idx = pos_col.ok_or_else(|| {
                format!("{pvar_label}:{line_no}: PVAR must include a #CHROM header")
            })?;
            let r_idx = ref_col.ok_or_else(|| {
                format!("{pvar_label}:{line_no}: PVAR must include a #CHROM header")
            })?;
            let a_idx = alt_col.ok_or_else(|| {
                format!("{pvar_label}:{line_no}: PVAR must include a #CHROM header")
            })?;
            let max_idx = c_idx.max(p_idx).max(r_idx).max(a_idx);
            let mut chrom_raw: Option<&str> = None;
            let mut pos_raw: Option<&str> = None;
            let mut ref_raw: Option<&str> = None;
            let mut alt_raw: Option<&str> = None;
            for (idx, tok) in trimmed.split_whitespace().enumerate() {
                if idx == c_idx {
                    chrom_raw = Some(tok);
                }
                if idx == p_idx {
                    pos_raw = Some(tok);
                }
                if idx == r_idx {
                    ref_raw = Some(tok);
                }
                if idx == a_idx {
                    alt_raw = Some(tok);
                }
                if idx >= max_idx {
                    break;
                }
            }
            let row_idx = variant_idx;
            variant_idx += 1;
            let chrom = normalize_direct_filter_chr_key(chrom_raw.ok_or_else(|| {
                format!("{pvar_label}:{line_no}: missing CHROM column")
            })?);
            let pos_str = pos_raw.ok_or_else(|| {
                format!("{pvar_label}:{line_no}: missing POS column")
            })?;
            let pos = pos_str.parse::<i64>().or_else(|_| {
                pos_str
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .map(|v| v as i64)
                    .ok_or_else(|| format!("{pvar_label}:{line_no}: invalid POS '{pos_str}'"))
            })?;
            let ref_allele = ref_raw.ok_or_else(|| {
                format!("{pvar_label}:{line_no}: missing REF column")
            })?;
            let alt_allele = alt_raw.ok_or_else(|| {
                format!("{pvar_label}:{line_no}: missing ALT column")
            })?;

            if let Some(site_set) = selected_sites.as_ref() {
                if !site_set.contains(&(chrom.clone(), pos)) {
                    continue;
                }
            }
            if let Some((range_chr, range_start, range_end)) = normalized_bim_range.as_ref() {
                if chrom != *range_chr || pos < *range_start || pos > *range_end {
                    continue;
                }
            }
            if let Some(chr_set) = normalized_chr_keys.as_ref() {
                if !chr_set.contains(&chrom) {
                    continue;
                }
            }
            if let Some(min_bp) = bp_min {
                if pos < min_bp {
                    continue;
                }
            }
            if let Some(max_bp) = bp_max {
                if pos > max_bp {
                    continue;
                }
            }
            if let Some(range_map) = normalized_ranges.as_ref() {
                let Some(chrom_ranges) = range_map.get(&chrom) else {
                    continue;
                };
                if !pos_in_ranges(pos, chrom_ranges.as_slice()) {
                    continue;
                }
            }
            if require_simple_snp && !is_simple_biallelic_snp_local(ref_allele, alt_allele) {
                continue;
            }
            out_idx.push(row_idx as i64);
        }
        return Ok(out_idx);
    }

    let bim_path = format!("{prefix}.bim");
    let file = File::open(&bim_path).map_err(|e| format!("{bim_path}: {e}"))?;
    let reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    for (line_no0, line_res) in reader.lines().enumerate() {
        let line_no = line_no0 + 1;
        let line = line_res.map_err(|e| format!("{bim_path}:{line_no}: {e}"))?;
        let (chrom, pos, ref_allele, alt_allele) =
            parse_bim_line_direct_filter_site(&line, line_no, &bim_path)?;

        if let Some(site_set) = selected_sites.as_ref() {
            if !site_set.contains(&(chrom.clone(), pos)) {
                continue;
            }
        }
        if let Some((range_chr, range_start, range_end)) = normalized_bim_range.as_ref() {
            if chrom != *range_chr || pos < *range_start || pos > *range_end {
                continue;
            }
        }
        if let Some(chr_set) = normalized_chr_keys.as_ref() {
            if !chr_set.contains(&chrom) {
                continue;
            }
        }
        if let Some(min_bp) = bp_min {
            if pos < min_bp {
                continue;
            }
        }
        if let Some(max_bp) = bp_max {
            if pos > max_bp {
                continue;
            }
        }
        if let Some(range_map) = normalized_ranges.as_ref() {
            let Some(chrom_ranges) = range_map.get(&chrom) else {
                continue;
            };
            if !pos_in_ranges(pos, chrom_ranges.as_slice()) {
                continue;
            }
        }
        if require_simple_snp && !is_simple_biallelic_snp_local(&ref_allele, &alt_allele) {
            continue;
        }
        out_idx.push(line_no0 as i64);
    }

    Ok(out_idx)
}

fn build_bimrange_map(
    chrom_ranges: &[String],
    start_bp: &[i64],
    end_bp: &[i64],
) -> Result<HashMap<String, Vec<(i64, i64)>>, String> {
    if chrom_ranges.len() != start_bp.len() || chrom_ranges.len() != end_bp.len() {
        return Err(format!(
            "bimrange length mismatch: chrom_ranges={}, start_bp={}, end_bp={}",
            chrom_ranges.len(),
            start_bp.len(),
            end_bp.len()
        ));
    }
    if chrom_ranges.is_empty() {
        return Err("bimrange list must not be empty".to_string());
    }
    let mut out: HashMap<String, Vec<(i64, i64)>> = HashMap::new();
    for i in 0..chrom_ranges.len() {
        let chrom = normalize_chr_token(&chrom_ranges[i]);
        let mut s = start_bp[i];
        let mut e = end_bp[i];
        if s < 0 || e < 0 {
            return Err(format!(
                "bimrange[{i}] start/end must be >= 0, got ({s}, {e})"
            ));
        }
        if s > e {
            std::mem::swap(&mut s, &mut e);
        }
        out.entry(chrom).or_default().push((s, e));
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    snp_sites=None,
    bim_range=None,
    chr_keys=None,
    bp_min=None,
    bp_max=None,
    ranges=None,
    require_simple_snp=false
))]
pub fn scan_plink_selected_snp_indices_from_bim_rust<'py>(
    py: Python<'py>,
    prefix: String,
    snp_sites: Option<Vec<(String, i64)>>,
    bim_range: Option<(String, i64, i64)>,
    chr_keys: Option<Vec<String>>,
    bp_min: Option<i64>,
    bp_max: Option<i64>,
    ranges: Option<Vec<(String, i64, i64)>>,
    require_simple_snp: bool,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let normalized_prefix = crate::gload::canonicalize_plink_source(&prefix);
    if normalized_prefix.is_empty() {
        return Err(PyRuntimeError::new_err("prefix must not be empty"));
    }
    let out = py
        .detach(|| {
            scan_selected_snp_indices_from_bim(
                &normalized_prefix,
                snp_sites.as_deref(),
                bim_range.as_ref(),
                chr_keys.as_deref(),
                bp_min,
                bp_max,
                ranges.as_deref(),
                require_simple_snp,
            )
        })
        .map_err(map_err_string_to_py)?;
    Ok(PyArray1::from_vec(py, out).into_bound())
}

#[inline]
fn pos_in_ranges(pos: i64, ranges: &[(i64, i64)]) -> bool {
    for &(s, e) in ranges.iter() {
        if pos >= s && pos <= e {
            return true;
        }
    }
    false
}

fn select_bim_indices_for_ld(
    raw_source: &str,
    bimrange_map: &HashMap<String, Vec<(i64, i64)>>,
    selected_sites: Option<&HashSet<(String, i64)>>,
) -> Result<(usize, Vec<usize>, Vec<String>, Vec<i64>), String> {
    let mut reader = crate::gfcore::BimChunkReader::open(raw_source)?;
    let mut total_snps = 0usize;
    let mut selected_idx: Vec<usize> = Vec::new();
    let mut selected_chr: Vec<String> = Vec::new();
    let mut selected_pos: Vec<i64> = Vec::new();

    reader.for_each_chrom_pos_i64(|chrom_str, pos| {
        let chrom_norm = normalize_chr_token(chrom_str);
        let mut keep = false;
        if let Some(ranges) = bimrange_map.get(&chrom_norm) {
            keep = pos_in_ranges(pos, ranges);
        }
        if keep {
            if let Some(sel) = selected_sites {
                if !sel.contains(&(chrom_norm.clone(), pos)) {
                    keep = false;
                }
            }
        }
        if keep {
            selected_idx.push(total_snps);
            selected_chr.push(chrom_norm);
            selected_pos.push(pos);
        }
        total_snps = total_snps.saturating_add(1);
    })?;
    if total_snps == 0 {
        return Err(format!("no variant rows in {raw_source}"));
    }
    Ok((total_snps, selected_idx, selected_chr, selected_pos))
}

fn with_selected_packed_rows<T, F>(
    raw_source: &str,
    n_samples: usize,
    total_snps: usize,
    selected_idx: &[usize],
    f: F,
) -> Result<T, String>
where
    F: FnOnce(&[u8]) -> Result<T, String>,
{
    if selected_idx.is_empty() {
        return f(&[]);
    }
    let mut reader = crate::gload::PackedBedSourceReader::open(raw_source, n_samples)?;
    if reader.n_samples_full() != n_samples {
        return Err(format!(
            "{raw_source}: sample count mismatch between .fam/.psam ({n_samples}) and genotype matrix ({})",
            reader.n_samples_full()
        ));
    }
    if reader.n_snps() != total_snps {
        return Err(format!(
            "{raw_source}: variant count mismatch between .bim/.pvar ({total_snps}) and genotype matrix ({})",
            reader.n_snps()
        ));
    }
    let bytes_per_snp = reader.bytes_per_snp();
    let expected_len = selected_idx
        .len()
        .checked_mul(bytes_per_snp)
        .ok_or_else(|| format!("{raw_source}: selected packed row size overflow"))?;
    let is_contiguous = selected_idx
        .windows(2)
        .all(|w| w[1] == w[0].saturating_add(1));
    if is_contiguous {
        let start = selected_idx[0];
        if let Some(resident) = reader.resident_packed_bed() {
            let packed = resident
                .packed_bed_bytes()
                .expect("resident_packed_bed returns unpacked 2-bit BED bytes");
            let byte_start = start
                .checked_mul(bytes_per_snp)
                .ok_or_else(|| format!("{raw_source}: resident slice offset overflow"))?;
            let byte_end = byte_start
                .checked_add(expected_len)
                .ok_or_else(|| format!("{raw_source}: resident slice end overflow"))?;
            let slice = packed.get(byte_start..byte_end).ok_or_else(|| {
                format!("{raw_source}: resident packed slice out of bounds")
            })?;
            return f(slice);
        }
        let mut out = vec![0u8; expected_len];
        let got = reader.read_source_block(start, selected_idx.len(), &mut out)?;
        if got != selected_idx.len() {
            return Err(format!(
                "{raw_source}: packed block truncated: got {got}, expected {}",
                selected_idx.len()
            ));
        }
        return f(&out);
    }
    let mut out = vec![0u8; expected_len];
    reader.read_source_rows_sparse(selected_idx, &mut out)?;
    f(&out)
}

fn ld_r2_matrix_from_packed_rows_bitwise(
    packed_rows: &[u8],
    m: usize,
    bytes_per_snp: usize,
    n_samples: usize,
    threads: usize,
) -> Result<Vec<f32>, String> {
    if m == 0 {
        return Ok(Vec::new());
    }
    if m == 1 {
        return Ok(vec![1.0_f32]);
    }
    if packed_rows.len() != m.saturating_mul(bytes_per_snp) {
        return Err(format!(
            "packed row length mismatch: got {}, expected {}",
            packed_rows.len(),
            m.saturating_mul(bytes_per_snp)
        ));
    }
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let byte_lut = packed_byte_lut();
    let mut stats = vec![PackedRowStats::default(); m];
    {
        let mut run = || {
            stats.par_iter_mut().enumerate().for_each(|(i, st)| {
                let row = &packed_rows[i * bytes_per_snp..(i + 1) * bytes_per_snp];
                *st = compute_packed_row_stats(row, n_samples, byte_lut);
            });
        };
        if let Some(tp) = &pool {
            tp.install(run);
        } else {
            run();
        }
    }
    let (bit_h, bit_l, bit_m, bit_words, bit_masks) =
        build_bitplanes_u64(packed_rows, m, bytes_per_snp, n_samples, pool.as_ref());
    let mut bit_a = vec![0u64; m.saturating_mul(bit_words)];
    let mut bit_v = vec![0u64; m.saturating_mul(bit_words)];
    {
        let tail_mask = bit_masks[bit_words - 1];
        let mut run = || {
            bit_a
                .par_chunks_mut(bit_words)
                .zip(bit_v.par_chunks_mut(bit_words))
                .enumerate()
                .for_each(|(i, (arow, vrow))| {
                    let off = i * bit_words;
                    let hrow = &bit_h[off..off + bit_words];
                    let lrow = &bit_l[off..off + bit_words];
                    let mrow = &bit_m[off..off + bit_words];
                    for w in 0..bit_words {
                        arow[w] = hrow[w] & lrow[w];
                        vrow[w] = !mrow[w];
                    }
                    vrow[bit_words - 1] &= tail_mask;
                });
        };
        if let Some(tp) = &pool {
            tp.install(run);
        } else {
            run();
        }
    }

    let n_samples_f = n_samples as f64;
    let denom = (n_samples.saturating_sub(1)).max(1) as f64;
    let mut out = vec![0.0_f32; m.saturating_mul(m)];
    {
        let mut run = || {
            out.par_chunks_mut(m).enumerate().for_each(|(i, row)| {
                row[i] = 1.0_f32;
                let st_i = stats[i];
                let off_i = i * bit_words;
                let hi_i = &bit_h[off_i..off_i + bit_words];
                let ai_i = &bit_a[off_i..off_i + bit_words];
                let vi_i = &bit_v[off_i..off_i + bit_words];
                for j in (i + 1)..m {
                    let st_j = stats[j];
                    let off_j = j * bit_words;
                    let hi_j = &bit_h[off_j..off_j + bit_words];
                    let ai_j = &bit_a[off_j..off_j + bit_words];
                    let vi_j = &bit_v[off_j..off_j + bit_words];
                    let r2 = if !st_i.has_missing && !st_j.has_missing {
                        let dot_imp =
                            dot_nomiss_pair_bitplanes(i, j, &bit_h, &bit_l, bit_words, &bit_masks);
                        let cov = dot_imp - n_samples_f * st_i.mean * st_j.mean;
                        let denom_corr = denom * st_i.std * st_j.std;
                        let corr = if denom_corr > 0.0_f64 {
                            cov / denom_corr
                        } else {
                            0.0_f64
                        };
                        corr * corr
                    } else {
                        r2_pairwise_complete_bitplanes_cached_masks(
                            hi_i, ai_i, vi_i, hi_j, ai_j, vi_j,
                        )
                        .unwrap_or(f64::NAN)
                    };
                    let rr = if r2.is_finite() {
                        r2.clamp(0.0_f64, 1.0_f64) as f32
                    } else {
                        0.0_f32
                    };
                    row[j] = rr;
                }
            });
        };
        if let Some(tp) = &pool {
            tp.install(run);
        } else {
            run();
        }
    }
    for i in 1..m {
        for j in 0..i {
            let v = out[j * m + i];
            out[i * m + j] = v;
        }
    }
    Ok(out)
}

fn try_ld_r2_matrix_from_packed_rows_gpu(
    gpu_ctx: &crate::bed2bit_gpu::Bed2BitGpuContext,
    packed_rows: &[u8],
    m: usize,
    bytes_per_snp: usize,
    n_samples: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<Vec<f32>, String> {
    if !gpu_ctx.can_hold_grm_f32(m) {
        return Err(format!(
            "LD Gram matrix ({m}x{m} f32) exceeds {} working-set budget",
            gpu_ctx.backend_tag()
        ));
    }
    let t0 = std::time::Instant::now();
    let byte_lut = packed_byte_lut();
    let mut lut4 = vec![0.0_f32; m.saturating_mul(4)];
    {
        let mut run = || {
            lut4.par_chunks_mut(4).enumerate().for_each(|(i, dst)| {
                let row = &packed_rows[i * bytes_per_snp..(i + 1) * bytes_per_snp];
                let st = compute_packed_row_stats(row, n_samples, byte_lut);
                let mean_g = st.mean as f32;
                // Missing code (0b01) maps to 0 after centering,
                // equivalent to mean-impute then center.
                dst[0] = 0.0_f32 - mean_g;
                dst[1] = 0.0_f32;
                dst[2] = 1.0_f32 - mean_g;
                dst[3] = 2.0_f32 - mean_g;
            });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
    }
    let t_lut = t0.elapsed();

    let t_syrk_start = std::time::Instant::now();
    let mut gram = vec![0.0_f32; m.saturating_mul(m)];
    let normalized_on_device =
        gpu_ctx.ld_syrk_f32(packed_rows, bytes_per_snp, &lut4, m, n_samples, &mut gram)?;
    let t_syrk = t_syrk_start.elapsed();

    let t_norm_start = std::time::Instant::now();
    if !normalized_on_device {
        normalize_lower_gram_to_r2_sym(&mut gram, m, gpu_ctx.backend_tag(), pool)?;
    }
    if ld_timing_enabled() {
        let t_norm = t_norm_start.elapsed();
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "[ld] r2_matrix backend={} m={} n={} total={:.3}s (lut={:.3}s syrk={:.3}s norm={:.3}s)",
            gpu_ctx.backend_tag(),
            m,
            n_samples,
            t0.elapsed().as_secs_f64(),
            t_lut.as_secs_f64(),
            t_syrk.as_secs_f64(),
            t_norm.as_secs_f64()
        ));
    }
    Ok(gram)
}

/// Normalizes the row-major lower triangle of `gram(m, m)` into a symmetric `r^2` matrix
/// using parallel row normalization followed by 64x64 cache-blocked mirroring.
fn normalize_lower_gram_to_r2_sym(
    gram: &mut [f32],
    m: usize,
    backend_tag: &str,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    let mut std_vec = vec![0.0_f32; m];
    for i in 0..m {
        let d = gram[i * m + i];
        if !d.is_finite() {
            return Err(format!(
                "non-finite LD Gram diagonal at row {i} from {backend_tag} backend"
            ));
        }
        std_vec[i] = d.max(0.0_f32).sqrt();
    }
    let eps = 1e-20_f32;
    {
        let mut run = || {
            gram.par_chunks_mut(m).enumerate().for_each(|(row, slice)| {
                let s_row = std_vec[row];
                for col in 0..row {
                    let den = s_row * std_vec[col];
                    let corr = if den > eps { slice[col] / den } else { 0.0_f32 };
                    let mut r2 = corr * corr;
                    if !r2.is_finite() {
                        r2 = 0.0_f32;
                    }
                    slice[col] = r2.clamp(0.0_f32, 1.0_f32);
                }
                slice[row] = 1.0_f32;
            });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
    }
    const TILE: usize = 64;
    let mut bi = 0usize;
    while bi < m {
        let bi_end = (bi + TILE).min(m);
        let mut bj = 0usize;
        while bj <= bi {
            let bj_end = (bj + TILE).min(m);
            for row in bi..bi_end {
                let row_off = row * m;
                let col_limit = bj_end.min(row);
                for col in bj..col_limit {
                    gram[col * m + row] = gram[row_off + col];
                }
            }
            bj += TILE;
        }
        bi += TILE;
    }
    Ok(())
}

fn ld_r2_matrix_from_packed_rows_blas_cpu(
    packed_rows: &[u8],
    m: usize,
    bytes_per_snp: usize,
    n_samples: usize,
    threads: usize,
) -> Result<Vec<f32>, String> {
    if m == 0 {
        return Ok(Vec::new());
    }
    if m == 1 {
        return Ok(vec![1.0_f32]);
    }
    if packed_rows.len() != m.saturating_mul(bytes_per_snp) {
        return Err(format!(
            "packed row length mismatch: got {}, expected {}",
            packed_rows.len(),
            m.saturating_mul(bytes_per_snp)
        ));
    }
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }

    let t0 = std::time::Instant::now();
    let total_threads = effective_threads(threads);
    let pool = get_cached_pool(total_threads).map_err(|e| e.to_string())?;
    let byte_lut = packed_byte_lut();
    let code4_lut = &byte_lut.code4;

    // Row-major (m x n_samples) buffer. Under ColMajor + TRANS in SYRK,
    // this maps directly to C = X * X^T without an explicit transpose.
    let mut x_row_major = vec![0.0_f32; m.saturating_mul(n_samples)];
    {
        let mut run = || {
            x_row_major
                .par_chunks_mut(n_samples)
                .enumerate()
                .for_each(|(i, out_row)| {
                    let row = &packed_rows[i * bytes_per_snp..(i + 1) * bytes_per_snp];
                    let st = compute_packed_row_stats(row, n_samples, byte_lut);
                    let mean_g = st.mean as f32;
                    // Missing code (0b01) maps to 0 after centering,
                    // equivalent to mean-impute then center.
                    let value_lut = [
                        0.0_f32 - mean_g,
                        0.0_f32,
                        1.0_f32 - mean_g,
                        2.0_f32 - mean_g,
                    ];
                    decode_row_centered_full_lut(row, n_samples, code4_lut, &value_lut, out_row);
                });
        };
        if let Some(tp) = &pool {
            tp.install(run);
        } else {
            run();
        }
    }

    let mut gram_col_major = vec![0.0_f32; m.saturating_mul(m)];
    let _blas_guard = OpenBlasThreadGuard::enter(total_threads.max(1));
    unsafe {
        cblas_ssyrk_dispatch(
            CBLAS_COL_MAJOR,
            CBLAS_UPPER,
            CBLAS_TRANS,
            m as CblasInt,
            n_samples as CblasInt,
            1.0,
            x_row_major.as_ptr(),
            n_samples as CblasInt,
            0.0,
            gram_col_major.as_mut_ptr(),
            m as CblasInt,
        );
    }

    let mut diag = vec![0.0_f32; m];
    for i in 0..m {
        diag[i] = gram_col_major[i + i * m].max(0.0_f32);
    }

    let mut out = vec![0.0_f32; m.saturating_mul(m)];
    let eps = 1e-20_f32;
    for col in 0..m {
        for row in 0..=col {
            let rr = if row == col {
                1.0_f32
            } else {
                let cov = gram_col_major[row + col * m];
                let den = (diag[row] * diag[col]).sqrt();
                let corr = if den > eps { cov / den } else { 0.0_f32 };
                let mut r2 = corr * corr;
                if !r2.is_finite() {
                    r2 = 0.0_f32;
                }
                r2.clamp(0.0_f32, 1.0_f32)
            };
            out[row * m + col] = rr;
            out[col * m + row] = rr;
        }
    }
    if ld_timing_enabled() {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "[ld] r2_matrix backend=cpu_blas m={} n={} total={:.3}s",
            m,
            n_samples,
            t0.elapsed().as_secs_f64()
        ));
    }
    Ok(out)
}

fn ld_r2_matrix_from_packed_rows_blas(
    packed_rows: &[u8],
    m: usize,
    bytes_per_snp: usize,
    n_samples: usize,
    threads: usize,
    gpu_ctx: Option<&Arc<crate::bed2bit_gpu::Bed2BitGpuContext>>,
) -> Result<Vec<f32>, String> {
    if m == 0 {
        return Ok(Vec::new());
    }
    if m == 1 {
        return Ok(vec![1.0_f32]);
    }
    if packed_rows.len() != m.saturating_mul(bytes_per_snp) {
        return Err(format!(
            "packed row length mismatch: got {}, expected {}",
            packed_rows.len(),
            m.saturating_mul(bytes_per_snp)
        ));
    }
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }

    if let Some(ctx) = gpu_ctx {
        let total_threads = effective_threads(threads);
        let pool = get_cached_pool(total_threads).map_err(|e| e.to_string())?;
        match try_ld_r2_matrix_from_packed_rows_gpu(
            ctx,
            packed_rows,
            m,
            bytes_per_snp,
            n_samples,
            pool.as_ref(),
        ) {
            Ok(out) => return Ok(out),
            Err(e) => {
                if ld_timing_enabled() {
                    crate::bed2bit_gpu::emit_native_notice("info", &format!("[ld] gpu_syrk fallback to cpu_blas: {e}"));
                }
            }
        }
    }

    ld_r2_matrix_from_packed_rows_blas_cpu(packed_rows, m, bytes_per_snp, n_samples, threads)
}

#[cfg(test)]
fn ld_corr_matrix_from_packed_rows_blas(
    packed_rows: &[u8],
    m: usize,
    bytes_per_snp: usize,
    n_samples: usize,
    threads: usize,
) -> Result<(Vec<f64>, Vec<usize>), String> {
    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if packed_rows.len() != m.saturating_mul(bytes_per_snp) {
        return Err(format!(
            "packed row length mismatch: got {}, expected {}",
            packed_rows.len(),
            m.saturating_mul(bytes_per_snp)
        ));
    }
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }

    let total_threads = effective_threads(threads);
    let pool = get_cached_pool(total_threads).map_err(|e| e.to_string())?;
    let byte_lut = packed_byte_lut();
    let code4_lut = &byte_lut.code4;
    // Keep the centered genotype rows in f64 so the correlation matrix remains
    // numerically PSD for highly duplicated loci.  The compacted row buffer is
    // reused directly by DSYRK; unlike the old f32 path this avoids both a
    // lower-precision Gram matrix and a second dense centered-row allocation.
    let mut decoded = vec![0.0_f64; m.saturating_mul(n_samples)];
    let mut sumsq = vec![0.0_f64; m];
    {
        let mut run = || {
            decoded
                .par_chunks_mut(n_samples)
                .zip(sumsq.par_iter_mut())
                .enumerate()
                .for_each(|(i, (out_row, ss))| {
                    let row = &packed_rows[i * bytes_per_snp..(i + 1) * bytes_per_snp];
                    let st = compute_packed_row_stats(row, n_samples, byte_lut);
                    let mean_g = st.mean;
                    let value_lut = [-mean_g, 0.0_f64, 1.0_f64 - mean_g, 2.0_f64 - mean_g];
                    decode_row_centered_full_lut_f64(
                        row, n_samples, code4_lut, &value_lut, out_row,
                    );
                    *ss = out_row.iter().map(|&value| value * value).sum();
                });
        };
        if let Some(tp) = &pool {
            tp.install(run);
        } else {
            run();
        }
    }

    let retained: Vec<usize> = sumsq
        .iter()
        .enumerate()
        .filter_map(|(idx, &ss)| (ss.is_finite() && ss > 0.0).then_some(idx))
        .collect();
    let kept_m = retained.len();
    if kept_m == 0 {
        return Ok((Vec::new(), retained));
    }

    for (kept_idx, &source_idx) in retained.iter().enumerate() {
        let dst_start = kept_idx * n_samples;
        let src_start = source_idx * n_samples;
        if dst_start != src_start {
            decoded.copy_within(src_start..src_start + n_samples, dst_start);
        }
    }
    decoded.truncate(kept_m.saturating_mul(n_samples));

    let mut gram_col_major = vec![0.0_f64; kept_m.saturating_mul(kept_m)];
    let _blas_guard = OpenBlasThreadGuard::enter(total_threads.max(1));
    unsafe {
        cblas_dsyrk_dispatch(
            CBLAS_COL_MAJOR,
            CBLAS_UPPER,
            CBLAS_TRANS,
            kept_m as CblasInt,
            n_samples as CblasInt,
            1.0,
            decoded.as_ptr(),
            n_samples as CblasInt,
            0.0,
            gram_col_major.as_mut_ptr(),
            kept_m as CblasInt,
        );
    }

    let mut diag = vec![0.0_f64; kept_m];
    for i in 0..kept_m {
        let value = gram_col_major[i + i * kept_m];
        if !(value.is_finite() && value > 0.0) {
            return Err(format!("non-finite or zero signed LD diagonal at row {i}"));
        }
        diag[i] = value;
    }

    for col in 0..kept_m {
        for row in 0..=col {
            let corr = if row == col {
                1.0_f64
            } else {
                let corr = gram_col_major[row + col * kept_m] / (diag[row] * diag[col]).sqrt();
                if !corr.is_finite() {
                    return Err(format!(
                        "non-finite signed LD correlation at rows {row} and {col}"
                    ));
                }
                corr.clamp(-1.0, 1.0)
            };
            // A fully mirrored symmetric matrix has identical row-major and
            // column-major byte layouts, so the column-major BLAS buffer can
            // be returned directly without another m x m allocation.
            gram_col_major[row + col * kept_m] = corr;
            gram_col_major[col + row * kept_m] = corr;
        }
    }
    Ok((gram_col_major, retained))
}

fn ld_r2_matrix_from_packed_rows(
    packed_rows: &[u8],
    m: usize,
    bytes_per_snp: usize,
    n_samples: usize,
    threads: usize,
    gpu_ctx: Option<&Arc<crate::bed2bit_gpu::Bed2BitGpuContext>>,
) -> Result<Vec<f32>, String> {
    match resolve_ld_r2_kernel() {
        LdR2Kernel::Bitwise => {
            ld_r2_matrix_from_packed_rows_bitwise(packed_rows, m, bytes_per_snp, n_samples, threads)
        }
        LdR2Kernel::Blas => ld_r2_matrix_from_packed_rows_blas(
            packed_rows,
            m,
            bytes_per_snp,
            n_samples,
            threads,
            gpu_ctx,
        )
        .or_else(|e_blas| {
            ld_r2_matrix_from_packed_rows_bitwise(packed_rows, m, bytes_per_snp, n_samples, threads)
                .map_err(|e_bw| {
                    format!("LD BLAS path failed: {e_blas}; bitwise fallback failed: {e_bw}")
                })
        }),
    }
}

fn read_bim_lines_chrom_pos(prefix: &str) -> Result<(Vec<String>, Vec<i32>, Vec<i64>), String> {
    let bim_path = format!("{prefix}.bim");
    let file = File::open(&bim_path).map_err(|e| format!("{bim_path}: {e}"))?;
    let reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut lines: Vec<String> = Vec::new();
    let mut chrom_codes: Vec<i32> = Vec::new();
    let mut positions: Vec<i64> = Vec::new();
    let mut chr_map: HashMap<String, i32> = HashMap::new();
    let mut next_code: i32 = 0;
    for (line_no, line) in reader.lines().enumerate() {
        let l = line.map_err(|e| format!("{bim_path}:{}: {}", line_no + 1, e))?;
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        let mut toks = t.split_whitespace();
        let Some(chr_tok) = toks.next() else {
            continue;
        };
        let _id = toks.next();
        let _cm = toks.next();
        let Some(pos_tok) = toks.next() else {
            return Err(format!(
                "{bim_path}:{}: malformed BIM row (need >=4 columns)",
                line_no + 1
            ));
        };
        let chr_raw = chr_tok.to_string();
        let pos = pos_tok.parse::<i64>().map_err(|_| {
            format!(
                "{bim_path}:{}: invalid POS column '{}'",
                line_no + 1,
                pos_tok
            )
        })?;
        let code = if let Some(&c) = chr_map.get(&chr_raw) {
            c
        } else {
            let c = next_code;
            chr_map.insert(chr_raw, c);
            next_code = next_code.saturating_add(1);
            c
        };
        lines.push(t.to_string());
        chrom_codes.push(code);
        positions.push(pos);
    }
    if lines.is_empty() {
        return Err(format!("no variant rows in {bim_path}"));
    }
    Ok((lines, chrom_codes, positions))
}

fn read_bed_payload(prefix: &str, n_samples: usize, n_snps: usize) -> Result<Vec<u8>, String> {
    let bed_path = format!("{prefix}.bed");
    let mut f = File::open(&bed_path).map_err(|e| format!("{bed_path}: {e}"))?;
    let mut bytes = Vec::<u8>::new();
    f.read_to_end(&mut bytes)
        .map_err(|e| format!("{bed_path}: {e}"))?;
    if bytes.len() < 3 {
        return Err(format!("{bed_path}: invalid BED header"));
    }
    if bytes[0] != 0x6C || bytes[1] != 0x1B || bytes[2] != 0x01 {
        return Err(format!(
            "{bed_path}: unsupported BED header (expect SNP-major 0x6C 0x1B 0x01)"
        ));
    }
    let bps = (n_samples + 3) / 4;
    let expect = n_snps.saturating_mul(bps);
    let got = bytes.len().saturating_sub(3);
    if got != expect {
        return Err(format!(
            "{bed_path}: payload size mismatch, got {got}, expected {expect} (n_snps={n_snps}, n_samples={n_samples})"
        ));
    }
    Ok(bytes[3..].to_vec())
}

fn write_pruned_plink(
    src_prefix: &str,
    out_prefix: &str,
    keep: &[bool],
    bed_payload: &[u8],
    bytes_per_snp: usize,
    bim_lines: &[String],
    max_output_sites: Option<usize>,
) -> Result<(usize, usize), String> {
    if keep.len() != bim_lines.len() {
        return Err(format!(
            "keep mask length mismatch: keep={}, bim_rows={}",
            keep.len(),
            bim_lines.len()
        ));
    }
    if bed_payload.len() != keep.len().saturating_mul(bytes_per_snp) {
        return Err(format!(
            "bed payload mismatch: got {}, expected {}",
            bed_payload.len(),
            keep.len().saturating_mul(bytes_per_snp)
        ));
    }
    let out_bed = format!("{out_prefix}.bed");
    let out_bim = format!("{out_prefix}.bim");
    let out_fam = format!("{out_prefix}.fam");
    let src_fam = format!("{src_prefix}.fam");
    if let Some(parent) = Path::new(&out_bed).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }

    let mut wbed = BufWriter::with_capacity(
        8 * 1024 * 1024,
        File::create(&out_bed).map_err(|e| format!("{out_bed}: {e}"))?,
    );
    wbed.write_all(&[0x6C, 0x1B, 0x01])
        .map_err(|e| format!("{out_bed}: {e}"))?;
    let mut wbim = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(&out_bim).map_err(|e| format!("{out_bim}: {e}"))?,
    );

    let mut kept = 0usize;
    let mut written = 0usize;
    for i in 0..keep.len() {
        if !keep[i] {
            continue;
        }
        kept = kept.saturating_add(1);
        let write_this = should_write_output_site(max_output_sites, written);
        if !write_this {
            continue;
        }
        let s = i.saturating_mul(bytes_per_snp);
        let e = s.saturating_add(bytes_per_snp);
        wbed.write_all(&bed_payload[s..e])
            .map_err(|e| format!("{out_bed}: {e}"))?;
        wbim.write_all(bim_lines[i].as_bytes())
            .and_then(|_| wbim.write_all(b"\n"))
            .map_err(|e| format!("{out_bim}: {e}"))?;
        written = written.saturating_add(1);
    }
    wbed.flush().map_err(|e| format!("{out_bed}: {e}"))?;
    wbim.flush().map_err(|e| format!("{out_bim}: {e}"))?;

    fs::copy(&src_fam, &out_fam).map_err(|e| format!("{src_fam} -> {out_fam}: {e}"))?;
    Ok((kept, keep.len()))
}

#[inline]
fn validate_ld_prune_args(
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
) -> Result<(), String> {
    if !(r2_threshold.is_finite() && r2_threshold > 0.0 && r2_threshold <= 1.0) {
        return Err("r2_threshold must be finite and in (0, 1]".to_string());
    }
    if step_variants == 0 {
        return Err("step_variants must be > 0".to_string());
    }
    if window_bp.is_none() && window_variants.is_none() {
        return Err("provide one of window_bp or window_variants".to_string());
    }
    if let Some(bp) = window_bp {
        if bp <= 0 {
            return Err("window_bp must be > 0".to_string());
        }
    }
    if let Some(wv) = window_variants {
        if wv == 0 {
            return Err("window_variants must be > 0".to_string());
        }
    }
    Ok(())
}

fn parse_bim_line_chrom_pos(
    line: &str,
    line_no: usize,
    bim_path: &str,
) -> Result<(String, i64), String> {
    let t = line.trim();
    if t.is_empty() {
        return Err(format!("{bim_path}:{}: empty BIM row", line_no));
    }
    let mut toks = t.split_whitespace();
    let Some(chrom) = toks.next() else {
        return Err(format!("{bim_path}:{}: empty BIM row", line_no));
    };
    let _id = toks.next();
    let _cm = toks.next();
    let Some(pos_tok) = toks.next() else {
        return Err(format!(
            "{bim_path}:{}: malformed BIM row (need >=4 columns)",
            line_no
        ));
    };
    let pos = pos_tok
        .parse::<i64>()
        .map_err(|_| format!("{bim_path}:{}: invalid POS column '{}'", line_no, pos_tok))?;
    Ok((chrom.to_string(), pos))
}

#[derive(Clone)]
struct BimChromBlock {
    chrom: String,
    start_idx: usize,
    len: usize,
    bim_start: u64,
    bim_end: u64,
    pos_sorted: bool,
}

struct BimStreamScan {
    total_snps: usize,
    chrom_last_index: HashMap<String, usize>,
    chrom_pos_sorted: bool,
    chrom_contiguous: bool,
    blocks: Vec<BimChromBlock>,
}

#[derive(Clone)]
struct SelectedBimChromBlock {
    chrom: String,
    source_block_start_idx: usize,
    source_bim_start: u64,
    source_bim_end: u64,
    source_indices: Vec<usize>,
}

struct SelectedBimStreamScan {
    total_snps: usize,
    blocks: Vec<SelectedBimChromBlock>,
}

fn scan_bim_stream_blocks(prefix: &str) -> Result<BimStreamScan, String> {
    let bim_path = format!("{prefix}.bim");
    let file = File::open(&bim_path).map_err(|e| format!("{bim_path}: {e}"))?;
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut chrom_last_index: HashMap<String, usize> = HashMap::new();
    let mut last_pos_by_chrom: HashMap<String, i64> = HashMap::new();
    let mut closed_chroms: HashSet<String> = HashSet::new();
    let mut blocks: Vec<BimChromBlock> = Vec::new();
    let mut chrom_pos_sorted = true;
    let mut chrom_contiguous = true;
    let mut total = 0usize;
    let mut byte_pos = 0u64;
    let mut line = String::new();
    let mut current_chrom: Option<String> = None;
    let mut block_start_idx = 0usize;
    let mut block_start_byte = 0u64;
    let mut block_len = 0usize;
    let mut block_pos_sorted = true;
    let mut block_last_pos: Option<i64> = None;

    loop {
        line.clear();
        let line_start = byte_pos;
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("{bim_path}:{}: {}", total + 1, e))?;
        if n == 0 {
            break;
        }
        byte_pos = byte_pos.saturating_add(n as u64);
        let (chrom, pos) = parse_bim_line_chrom_pos(&line, total + 1, &bim_path)?;

        let starts_new_block = current_chrom.as_ref().map(|c| c != &chrom).unwrap_or(true);
        if starts_new_block {
            if let Some(prev_chrom) = current_chrom.take() {
                closed_chroms.insert(prev_chrom.clone());
                blocks.push(BimChromBlock {
                    chrom: prev_chrom,
                    start_idx: block_start_idx,
                    len: block_len,
                    bim_start: block_start_byte,
                    bim_end: line_start,
                    pos_sorted: block_pos_sorted,
                });
            }
            if closed_chroms.contains(&chrom) {
                chrom_contiguous = false;
            }
            current_chrom = Some(chrom.clone());
            block_start_idx = total;
            block_start_byte = line_start;
            block_len = 0usize;
            block_pos_sorted = true;
            block_last_pos = None;
        }

        if let Some(prev) = last_pos_by_chrom.insert(chrom.clone(), pos) {
            if pos < prev {
                chrom_pos_sorted = false;
            }
        }
        if let Some(prev) = block_last_pos.replace(pos) {
            if pos < prev {
                block_pos_sorted = false;
            }
        }
        chrom_last_index.insert(chrom, total);
        block_len = block_len.saturating_add(1);
        total = total.saturating_add(1);
    }

    if let Some(prev_chrom) = current_chrom.take() {
        blocks.push(BimChromBlock {
            chrom: prev_chrom,
            start_idx: block_start_idx,
            len: block_len,
            bim_start: block_start_byte,
            bim_end: byte_pos,
            pos_sorted: block_pos_sorted,
        });
    }

    if total == 0 {
        return Err(format!("no variant rows in {bim_path}"));
    }
    Ok(BimStreamScan {
        total_snps: total,
        chrom_last_index,
        chrom_pos_sorted,
        chrom_contiguous,
        blocks,
    })
}

fn build_selected_bim_stream_scan(
    source_scan: &BimStreamScan,
    selected_source_indices: &[usize],
) -> Result<SelectedBimStreamScan, String> {
    if selected_source_indices.is_empty() {
        return Err("selected_snp_indices is empty".to_string());
    }
    if selected_source_indices.windows(2).any(|w| w[0] >= w[1]) {
        return Err("selected_snp_indices must be strictly increasing".to_string());
    }

    let mut blocks: Vec<SelectedBimChromBlock> = Vec::new();
    let mut sel_ptr = 0usize;
    for block in source_scan.blocks.iter() {
        let block_end = block.start_idx.saturating_add(block.len);
        if sel_ptr >= selected_source_indices.len() {
            break;
        }
        if selected_source_indices[sel_ptr] < block.start_idx {
            return Err("selected_snp_indices is out of source BIM order".to_string());
        }
        let start_ptr = sel_ptr;
        while sel_ptr < selected_source_indices.len()
            && selected_source_indices[sel_ptr] < block_end
        {
            sel_ptr = sel_ptr.saturating_add(1);
        }
        if sel_ptr > start_ptr {
            blocks.push(SelectedBimChromBlock {
                chrom: block.chrom.clone(),
                source_block_start_idx: block.start_idx,
                source_bim_start: block.bim_start,
                source_bim_end: block.bim_end,
                source_indices: selected_source_indices[start_ptr..sel_ptr].to_vec(),
            });
        }
    }
    if sel_ptr != selected_source_indices.len() {
        return Err("selected_snp_indices contains out-of-range source rows".to_string());
    }
    if blocks.is_empty() {
        return Err("selected_snp_indices resolved to no chromosome blocks".to_string());
    }
    Ok(SelectedBimStreamScan {
        total_snps: selected_source_indices.len(),
        blocks,
    })
}

struct StreamingPruneBufferedRow {
    pos: i64,
    chrom_seq: usize,
    first_unchecked_seq: usize,
    packed: Vec<u8>,
    ld_packed: Vec<u8>,
    bim_line: String,
    stats: PackedRowStats,
    bit_h: Option<Vec<u64>>,
    bit_l: Option<Vec<u64>>,
    bit_m: Option<Vec<u64>>,
    bit_a: Option<Vec<u64>>,
    bit_v: Option<Vec<u64>>,
    dropped: bool,
    finalized: bool,
}

impl StreamingPruneBufferedRow {
    fn mark_dropped(&mut self) {
        self.dropped = true;
        self.finalized = true;
        self.packed.clear();
        self.ld_packed.clear();
        self.bim_line.clear();
        self.bit_h = None;
        self.bit_l = None;
        self.bit_m = None;
        self.bit_a = None;
        self.bit_v = None;
    }
}

#[inline]
fn mark_streaming_row_dropped(rows: &mut [Option<StreamingPruneBufferedRow>], rid: usize) -> bool {
    if let Some(Some(row)) = rows.get_mut(rid) {
        if !row.finalized && !row.dropped {
            row.mark_dropped();
            return true;
        }
    }
    false
}

#[inline]
fn row_expired_from_window(
    row: &StreamingPruneBufferedRow,
    current_pos: i64,
    current_chrom_seq: usize,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
) -> bool {
    if let Some(bp) = window_bp {
        current_pos > row.pos.saturating_add(bp)
    } else {
        current_chrom_seq >= row.chrom_seq.saturating_add(window_variants.unwrap_or(1))
    }
}

fn finalize_expired_streaming_rows(
    active: &mut VecDeque<usize>,
    rows: &mut [Option<StreamingPruneBufferedRow>],
    current_pos: i64,
    current_chrom_seq: usize,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
) {
    loop {
        let Some(&rid) = active.front() else {
            break;
        };
        let should_pop = match rows.get_mut(rid) {
            Some(Some(row)) => {
                if row.finalized {
                    true
                } else if row_expired_from_window(
                    row,
                    current_pos,
                    current_chrom_seq,
                    window_bp,
                    window_variants,
                ) {
                    row.finalized = true;
                    true
                } else {
                    false
                }
            }
            _ => true,
        };
        if should_pop {
            active.pop_front();
        } else {
            break;
        }
    }
}

#[inline]
fn finalize_all_streaming_rows(
    active: &mut VecDeque<usize>,
    rows: &mut [Option<StreamingPruneBufferedRow>],
) {
    while let Some(rid) = active.pop_front() {
        if let Some(Some(row)) = rows.get_mut(rid) {
            row.finalized = true;
        }
    }
}

fn finalize_streaming_rows_before_seq(
    active: &mut VecDeque<usize>,
    rows: &mut [Option<StreamingPruneBufferedRow>],
    min_seq: usize,
) {
    loop {
        let Some(&rid) = active.front() else {
            break;
        };
        let should_pop = match rows.get_mut(rid) {
            Some(Some(row)) => {
                if row.finalized {
                    true
                } else if row.chrom_seq < min_seq {
                    row.finalized = true;
                    true
                } else {
                    false
                }
            }
            _ => true,
        };
        if should_pop {
            active.pop_front();
        } else {
            break;
        }
    }
}

#[inline]
fn lower_bound_window_seq(
    rows: &[Option<StreamingPruneBufferedRow>],
    window_ids: &[usize],
    start_idx: usize,
    min_seq: usize,
) -> usize {
    let mut lo = start_idx.min(window_ids.len());
    let mut hi = window_ids.len();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let rid = window_ids[mid];
        let seq = rows
            .get(rid)
            .and_then(|x| x.as_ref())
            .map(|row| row.chrom_seq)
            .unwrap_or(usize::MAX);
        if seq < min_seq {
            lo = mid.saturating_add(1);
        } else {
            hi = mid;
        }
    }
    lo
}

fn classify_streaming_pair_by_maf(
    rows: &[Option<StreamingPruneBufferedRow>],
    i_has_missing: bool,
    i_non_missing: usize,
    i_mean_scaled: f64,
    i_corr_scale: f64,
    i_maf: f64,
    ih: &[u64],
    il: &[u64],
    ia: &[u64],
    iv: &[u64],
    rid_j: usize,
    prune_r2_thresh: f64,
    eps: f64,
    word_masks: &[u64],
) -> Option<u8> {
    let row_j = rows.get(rid_j)?.as_ref()?;
    if row_j.finalized || row_j.dropped {
        return None;
    }

    let (jh, jl, ja, jv) = match (
        row_j.bit_h.as_deref(),
        row_j.bit_l.as_deref(),
        row_j.bit_a.as_deref(),
        row_j.bit_v.as_deref(),
    ) {
        (Some(h), Some(l), Some(a), Some(v)) => (h, l, a, v),
        _ => return None,
    };

    let r2 = if !i_has_missing && !row_j.stats.has_missing {
        let dot_imp = dot_nomiss_row_bitplanes(ih, il, jh, jl, word_masks);
        let cov = dot_imp - i_mean_scaled * row_j.stats.mean;
        let denom_corr = i_corr_scale * row_j.stats.std;
        let corr = if denom_corr > 0.0_f64 {
            cov / denom_corr
        } else {
            0.0_f64
        };
        corr * corr
    } else {
        if i_non_missing <= 1 || row_j.stats.non_missing <= 1 {
            return None;
        }
        r2_pairwise_complete_bitplanes_cached_masks(ih, ia, iv, jh, ja, jv).unwrap_or(f64::NAN)
    };
    if !(r2.is_finite() && r2 > prune_r2_thresh) {
        return None;
    }

    Some(classify_ld_pair_by_maf(i_maf, row_j.stats.maf, eps))
}

fn drain_finalized_streaming_rows(
    rows: &mut Vec<Option<StreamingPruneBufferedRow>>,
    next_write: &mut usize,
    wbed: &mut BufWriter<File>,
    wbim: &mut BufWriter<File>,
    kept: &mut usize,
    written: &mut usize,
    max_output_sites: Option<usize>,
    out_bed: &str,
    out_bim: &str,
) -> Result<(), String> {
    while *next_write < rows.len() {
        let ready = rows[*next_write]
            .as_ref()
            .map(|row| row.finalized)
            .unwrap_or(true);
        if !ready {
            break;
        }
        if let Some(row) = rows[*next_write].take() {
            if !row.dropped {
                *kept = kept.saturating_add(1);
                let write_this = should_write_output_site(max_output_sites, *written);
                if write_this {
                    wbed.write_all(&row.packed)
                        .map_err(|e| format!("{out_bed}: {e}"))?;
                    wbim.write_all(row.bim_line.as_bytes())
                        .and_then(|_| wbim.write_all(b"\n"))
                        .map_err(|e| format!("{out_bim}: {e}"))?;
                    *written = written.saturating_add(1);
                }
            }
        }
        *next_write = (*next_write).saturating_add(1);
    }
    Ok(())
}

struct StreamChromRow {
    first_unchecked_seq: usize,
    pos: i64,
    packed: Vec<u8>,
    bim_line: String,
    stats: PackedRowStats,
    bits: Vec<u64>,
    dropped: bool,
}

struct ChromPruneTempResult {
    block_idx: usize,
    kept: usize,
    temp_bed: Option<String>,
    temp_bim: Option<String>,
}

#[inline]
fn stream_row_alive(rows: &[StreamChromRow], base_seq: usize, seq: usize) -> bool {
    if seq < base_seq {
        return false;
    }
    let idx = seq - base_seq;
    rows.get(idx).map(|r| !r.dropped).unwrap_or(false)
}

#[inline]
fn stream_chrom_bit_slices(bits: &[u64]) -> Option<(&[u64], &[u64], &[u64], &[u64])> {
    let words = bits.len() / 4;
    if words == 0 || words.saturating_mul(4) != bits.len() {
        return None;
    }
    Some((
        &bits[..words],
        &bits[words..words.saturating_mul(2)],
        &bits[words.saturating_mul(2)..words.saturating_mul(3)],
        &bits[words.saturating_mul(3)..],
    ))
}

#[inline]
fn drop_stream_chrom_row(row: &mut StreamChromRow, bit_pool: &mut Vec<Vec<u64>>) {
    row.dropped = true;
    row.packed.clear();
    row.bim_line.clear();
    let mut bits = std::mem::take(&mut row.bits);
    bits.clear();
    if bits.capacity() > 0 {
        bit_pool.push(bits);
    }
}

fn classify_stream_chrom_pair_by_maf(
    row_i: &StreamChromRow,
    row_j: &StreamChromRow,
    n_samples_f: f64,
    denom: f64,
    prune_r2_thresh: f64,
    eps: f64,
    word_masks: &[u64],
) -> Option<u8> {
    let (ih, il, ia, iv) = stream_chrom_bit_slices(&row_i.bits)?;
    let (jh, jl, ja, jv) = stream_chrom_bit_slices(&row_j.bits)?;
    let r2 = if !row_i.stats.has_missing && !row_j.stats.has_missing {
        let dot_imp = dot_nomiss_row_bitplanes(ih, il, jh, jl, word_masks);
        let cov = dot_imp - n_samples_f * row_i.stats.mean * row_j.stats.mean;
        let denom_corr = denom * row_i.stats.std * row_j.stats.std;
        let corr = if denom_corr > 0.0_f64 {
            cov / denom_corr
        } else {
            0.0_f64
        };
        corr * corr
    } else {
        if row_i.stats.non_missing <= 1 || row_j.stats.non_missing <= 1 {
            return None;
        }
        r2_pairwise_complete_bitplanes_cached_masks(ih, ia, iv, jh, ja, jv).unwrap_or(f64::NAN)
    };
    if !(r2.is_finite() && r2 > prune_r2_thresh) {
        return None;
    }
    Some(classify_ld_pair_by_maf(
        row_i.stats.maf,
        row_j.stats.maf,
        eps,
    ))
}

fn flush_stream_chrom_rows(
    rows: &mut Vec<StreamChromRow>,
    base_seq: &mut usize,
    flush_before: usize,
    kept: &mut usize,
    bit_pool: &mut Vec<Vec<u64>>,
    wbed: Option<&mut BufWriter<File>>,
    wbim: Option<&mut BufWriter<File>>,
    out_bed: &str,
    out_bim: &str,
) -> Result<(), String> {
    if flush_before <= *base_seq {
        return Ok(());
    }
    let drain_n = flush_before.saturating_sub(*base_seq).min(rows.len());
    if drain_n == 0 {
        return Ok(());
    }
    let mut wbed_opt = wbed;
    let mut wbim_opt = wbim;
    for mut row in rows.drain(0..drain_n) {
        if row.dropped {
            let mut bits = std::mem::take(&mut row.bits);
            bits.clear();
            if bits.capacity() > 0 {
                bit_pool.push(bits);
            }
            continue;
        }
        *kept = kept.saturating_add(1);
        if let (Some(wbed_ref), Some(wbim_ref)) = (wbed_opt.as_deref_mut(), wbim_opt.as_deref_mut())
        {
            wbed_ref
                .write_all(&row.packed)
                .map_err(|e| format!("{out_bed}: {e}"))?;
            wbim_ref
                .write_all(row.bim_line.as_bytes())
                .and_then(|_| wbim_ref.write_all(b"\n"))
                .map_err(|e| format!("{out_bim}: {e}"))?;
        }
        let mut bits = std::mem::take(&mut row.bits);
        bits.clear();
        if bits.capacity() > 0 {
            bit_pool.push(bits);
        }
    }
    *base_seq = base_seq.saturating_add(drain_n);
    Ok(())
}

fn process_stream_chrom_ready_windows(
    rows: &mut Vec<StreamChromRow>,
    base_seq: &mut usize,
    seen_count: usize,
    chrom_done: bool,
    next_start: &mut usize,
    bp_scan: &mut usize,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step: usize,
    r2_threshold: f64,
    n_samples_f: f64,
    denom: f64,
    word_masks: &[u64],
    kept: &mut usize,
    bit_pool: &mut Vec<Vec<u64>>,
    mut wbed: Option<&mut BufWriter<File>>,
    mut wbim: Option<&mut BufWriter<File>>,
    out_bed: &str,
    out_bim: &str,
) -> Result<(), String> {
    let eps = 1e-12_f64;
    let prune_r2_thresh = r2_threshold * (1.0_f64 + eps);
    loop {
        if *next_start >= seen_count {
            break;
        }
        if *next_start < *base_seq {
            *next_start = *base_seq;
        }
        let (window_end_seq, ready) = if let Some(bp) = window_bp {
            let start_idx = next_start.saturating_sub(*base_seq);
            let Some(start_row) = rows.get(start_idx) else {
                break;
            };
            let target = start_row.pos.saturating_add(bp);
            if *bp_scan < next_start.saturating_add(1) {
                *bp_scan = next_start.saturating_add(1);
            }
            while *bp_scan < seen_count {
                let idx = bp_scan.saturating_sub(*base_seq);
                let Some(row) = rows.get(idx) else {
                    break;
                };
                if row.pos > target {
                    break;
                }
                *bp_scan = bp_scan.saturating_add(1);
            }
            let ready_now = chrom_done || (*bp_scan < seen_count);
            let end_seq = if ready_now { *bp_scan } else { seen_count };
            (end_seq, ready_now)
        } else {
            let want_end = next_start.saturating_add(window_variants.unwrap_or(1));
            let end_seq = want_end.min(seen_count);
            let ready_now = chrom_done || (seen_count >= want_end);
            (end_seq, ready_now)
        };
        if !ready {
            break;
        }

        if window_end_seq > next_start.saturating_add(1) {
            let mut window_seqs: Vec<usize> = ((*next_start)..window_end_seq)
                .filter(|seq| stream_row_alive(rows, *base_seq, *seq))
                .collect();
            loop {
                let mut keep_n = 0usize;
                for read_idx in 0..window_seqs.len() {
                    let seq = window_seqs[read_idx];
                    if stream_row_alive(rows, *base_seq, seq) {
                        if keep_n != read_idx {
                            window_seqs[keep_n] = seq;
                        }
                        keep_n = keep_n.saturating_add(1);
                    }
                }
                window_seqs.truncate(keep_n);
                if window_seqs.len() <= 1 {
                    break;
                }

                let mut at_least_one_prune = false;
                for wi in 0..window_seqs.len().saturating_sub(1) {
                    let seq_i = window_seqs[wi];
                    if !stream_row_alive(rows, *base_seq, seq_i) {
                        continue;
                    }
                    let i_idx = seq_i.saturating_sub(*base_seq);
                    let scan_min_seq = rows[i_idx]
                        .first_unchecked_seq
                        .max(next_start.saturating_add(1));
                    if scan_min_seq >= window_end_seq {
                        rows[i_idx].first_unchecked_seq =
                            rows[i_idx].first_unchecked_seq.max(window_end_seq);
                        continue;
                    }

                    let wj_start = window_seqs.partition_point(|seq| *seq < scan_min_seq);
                    let mut prune_hit: Option<(u8, usize, usize)> = None;
                    for wj in wj_start..window_seqs.len() {
                        let seq_j = window_seqs[wj];
                        if seq_j >= window_end_seq {
                            break;
                        }
                        if !stream_row_alive(rows, *base_seq, seq_j) {
                            continue;
                        }
                        let j_idx = seq_j.saturating_sub(*base_seq);
                        if let Some(tag) = classify_stream_chrom_pair_by_maf(
                            &rows[i_idx],
                            &rows[j_idx],
                            n_samples_f,
                            denom,
                            prune_r2_thresh,
                            eps,
                            word_masks,
                        ) {
                            prune_hit = Some((tag, wj, seq_j));
                            break;
                        }
                    }

                    if let Some((tag, wj, seq_j)) = prune_hit {
                        at_least_one_prune = true;
                        if tag == 1u8 {
                            drop_stream_chrom_row(&mut rows[i_idx], bit_pool);
                        } else {
                            let j_idx = seq_j.saturating_sub(*base_seq);
                            drop_stream_chrom_row(&mut rows[j_idx], bit_pool);
                            let mut next_seq = window_end_seq;
                            for &candidate_seq in window_seqs.iter().skip(wj + 1) {
                                if candidate_seq >= window_end_seq {
                                    break;
                                }
                                if stream_row_alive(rows, *base_seq, candidate_seq) {
                                    next_seq = candidate_seq;
                                    break;
                                }
                            }
                            if stream_row_alive(rows, *base_seq, seq_i) {
                                rows[i_idx].first_unchecked_seq =
                                    rows[i_idx].first_unchecked_seq.max(next_seq);
                            }
                        }
                    } else if stream_row_alive(rows, *base_seq, seq_i) {
                        rows[i_idx].first_unchecked_seq =
                            rows[i_idx].first_unchecked_seq.max(window_end_seq);
                    }
                }
                if !at_least_one_prune {
                    break;
                }
            }
        }

        *next_start = next_start.saturating_add(step);
        let flush_before = (*next_start).min(seen_count);
        flush_stream_chrom_rows(
            rows,
            base_seq,
            flush_before,
            kept,
            bit_pool,
            wbed.as_deref_mut(),
            wbim.as_deref_mut(),
            out_bed,
            out_bim,
        )?;
    }
    Ok(())
}

fn notify_chrom_prune_progress(
    callback: Option<&Arc<Mutex<Py<PyAny>>>>,
    block_idx: usize,
    chrom: &str,
    done: usize,
    total: usize,
    finished: bool,
) -> Result<(), String> {
    let Some(cb_arc) = callback else {
        return Ok(());
    };
    let cb_guard = cb_arc
        .lock()
        .map_err(|_| "chromosome progress callback lock poisoned".to_string())?;
    Python::attach(|py2| -> PyResult<()> {
        py2.check_signals()?;
        cb_guard.call1(py2, (block_idx, chrom, done, total, finished))?;
        Ok(())
    })
    .map_err(|e| e.to_string())
}

#[inline]
fn ld_sample_indices_are_all(indices: &[usize], n_samples: usize) -> bool {
    indices.len() == n_samples
        && indices
            .iter()
            .enumerate()
            .all(|(idx, &sample_idx)| idx == sample_idx)
}

fn pack_plink_sample_subset(row: &[u8], sample_indices: &[usize], out: &mut Vec<u8>) {
    out.clear();
    out.resize(sample_indices.len().div_ceil(4), 0u8);
    for (ld_sample_idx, &sample_idx) in sample_indices.iter().enumerate() {
        let code = (row[sample_idx / 4] >> ((sample_idx % 4) * 2)) & 0b11;
        out[ld_sample_idx / 4] |= code << ((ld_sample_idx % 4) * 2);
    }
}

fn build_stream_prune_row_state(
    row: &[u8],
    n_samples: usize,
    ld_sample_indices: &[usize],
    all_samples: bool,
    ld_row_buf: &mut Vec<u8>,
    bit_pool: &mut Vec<Vec<u64>>,
) -> (PackedRowStats, Vec<u64>) {
    let (ld_row, ld_n_samples) = if all_samples {
        (row, n_samples)
    } else {
        pack_plink_sample_subset(row, ld_sample_indices, ld_row_buf);
        (ld_row_buf.as_slice(), ld_sample_indices.len())
    };
    let stats = compute_packed_row_stats(ld_row, ld_n_samples, packed_byte_lut());
    let mut bits = bit_pool.pop().unwrap_or_default();
    fill_row_bitplanes_hlav_u64(ld_row, ld_n_samples, &mut bits);
    (stats, bits)
}

fn process_stream_chrom_block(
    src_prefix: &str,
    out_prefix: &str,
    block: &BimChromBlock,
    block_idx: usize,
    n_samples: usize,
    ld_sample_indices: &[usize],
    bytes_per_snp: usize,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    word_masks: &[u64],
    write_temp: bool,
    chrom_progress_callback: Option<&Arc<Mutex<Py<PyAny>>>>,
    progress_every: usize,
) -> Result<ChromPruneTempResult, String> {
    let src_bed = format!("{src_prefix}.bed");
    let src_bim = format!("{src_prefix}.bim");
    let pid = std::process::id();
    let temp_bed = if write_temp {
        Some(format!("{out_prefix}.jxprune_chr_{pid}_{block_idx}.bedtmp"))
    } else {
        None
    };
    let temp_bim = if write_temp {
        Some(format!("{out_prefix}.jxprune_chr_{pid}_{block_idx}.bimtmp"))
    } else {
        None
    };

    let mut bed_file = File::open(&src_bed).map_err(|e| format!("{src_bed}: {e}"))?;
    let bed_offset = 3u64
        .checked_add(
            (block.start_idx as u64)
                .checked_mul(bytes_per_snp as u64)
                .ok_or_else(|| "BED row offset overflow".to_string())?,
        )
        .ok_or_else(|| "BED row offset overflow".to_string())?;
    bed_file
        .seek(SeekFrom::Start(bed_offset))
        .map_err(|e| format!("{src_bed}: {e}"))?;
    let mut bed_reader = BufReader::with_capacity(8 * 1024 * 1024, bed_file);

    let mut bim_file = File::open(&src_bim).map_err(|e| format!("{src_bim}: {e}"))?;
    bim_file
        .seek(SeekFrom::Start(block.bim_start))
        .map_err(|e| format!("{src_bim}: {e}"))?;
    let mut bim_reader = BufReader::with_capacity(4 * 1024 * 1024, bim_file);

    if let Some(parent) = Path::new(out_prefix).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut wbed = match temp_bed.as_ref() {
        Some(path) => Some(BufWriter::with_capacity(
            8 * 1024 * 1024,
            File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };
    let mut wbim = match temp_bim.as_ref() {
        Some(path) => Some(BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };

    let ld_n_samples = ld_sample_indices.len();
    let all_ld_samples = ld_sample_indices_are_all(ld_sample_indices, n_samples);
    let denom = (ld_n_samples.saturating_sub(1)).max(1) as f64;
    let n_samples_f = ld_n_samples as f64;
    let step = step_variants.max(1);
    let mut rows: Vec<StreamChromRow> = Vec::new();
    let mut bit_pool: Vec<Vec<u64>> = Vec::new();
    let mut base_seq = 0usize;
    let mut seen_count = 0usize;
    let mut next_start = 0usize;
    let mut bp_scan = 0usize;
    let mut kept = 0usize;
    let mut row_buf = vec![0u8; bytes_per_snp];
    let mut ld_row_buf = vec![0u8; ld_n_samples.div_ceil(4)];
    let mut line_buf = String::new();
    let mut consumed_bim = block.bim_start;
    let notify_step = if progress_every == 0 {
        (block.len / 100).max(1)
    } else {
        progress_every.max(1)
    };
    let mut last_notified = 0usize;

    notify_chrom_prune_progress(
        chrom_progress_callback,
        block_idx,
        &block.chrom,
        0usize,
        block.len,
        false,
    )?;

    for local_seq in 0..block.len {
        line_buf.clear();
        let n_line = bim_reader
            .read_line(&mut line_buf)
            .map_err(|e| format!("{src_bim}:{}: {}", block.start_idx + local_seq + 1, e))?;
        if n_line == 0 {
            return Err(format!(
                "{src_bim}: unexpected EOF at variant row {}",
                block.start_idx + local_seq + 1
            ));
        }
        consumed_bim = consumed_bim.saturating_add(n_line as u64);
        if consumed_bim > block.bim_end {
            return Err(format!(
                "{src_bim}: chromosome block {} exceeded BIM byte range",
                block.chrom
            ));
        }
        let bim_line_trimmed = line_buf.trim_end_matches(&['\r', '\n'][..]);
        let (_chrom, pos) =
            parse_bim_line_chrom_pos(bim_line_trimmed, block.start_idx + local_seq + 1, &src_bim)?;
        bed_reader
            .read_exact(&mut row_buf)
            .map_err(|e| format!("{src_bed}: row {}: {}", block.start_idx + local_seq + 1, e))?;

        let (stats, bits) = build_stream_prune_row_state(
            &row_buf,
            n_samples,
            ld_sample_indices,
            all_ld_samples,
            &mut ld_row_buf,
            &mut bit_pool,
        );
        rows.push(StreamChromRow {
            first_unchecked_seq: seen_count.saturating_add(1),
            pos,
            packed: if write_temp {
                row_buf.to_vec()
            } else {
                Vec::new()
            },
            bim_line: if write_temp {
                bim_line_trimmed.to_string()
            } else {
                String::new()
            },
            stats,
            bits,
            dropped: ld_prune_row_is_noninformative(stats, ld_n_samples),
        });
        seen_count = seen_count.saturating_add(1);
        process_stream_chrom_ready_windows(
            &mut rows,
            &mut base_seq,
            seen_count,
            false,
            &mut next_start,
            &mut bp_scan,
            window_bp,
            window_variants,
            step,
            r2_threshold,
            n_samples_f,
            denom,
            word_masks,
            &mut kept,
            &mut bit_pool,
            wbed.as_mut(),
            wbim.as_mut(),
            temp_bed.as_deref().unwrap_or(""),
            temp_bim.as_deref().unwrap_or(""),
        )?;
        let done = local_seq.saturating_add(1);
        if done >= last_notified.saturating_add(notify_step) || done == block.len {
            last_notified = done;
            notify_chrom_prune_progress(
                chrom_progress_callback,
                block_idx,
                &block.chrom,
                done,
                block.len,
                done == block.len,
            )?;
        }
    }

    process_stream_chrom_ready_windows(
        &mut rows,
        &mut base_seq,
        seen_count,
        true,
        &mut next_start,
        &mut bp_scan,
        window_bp,
        window_variants,
        step,
        r2_threshold,
        n_samples_f,
        denom,
        word_masks,
        &mut kept,
        &mut bit_pool,
        wbed.as_mut(),
        wbim.as_mut(),
        temp_bed.as_deref().unwrap_or(""),
        temp_bim.as_deref().unwrap_or(""),
    )?;
    flush_stream_chrom_rows(
        &mut rows,
        &mut base_seq,
        seen_count,
        &mut kept,
        &mut bit_pool,
        wbed.as_mut(),
        wbim.as_mut(),
        temp_bed.as_deref().unwrap_or(""),
        temp_bim.as_deref().unwrap_or(""),
    )?;
    if !rows.is_empty() {
        return Err(format!(
            "streaming chromosome block {} finished with unflushed rows",
            block.chrom
        ));
    }
    if let Some(w) = wbed.as_mut() {
        w.flush()
            .map_err(|e| format!("{}: {e}", temp_bed.as_deref().unwrap_or("")))?;
    }
    if let Some(w) = wbim.as_mut() {
        w.flush()
            .map_err(|e| format!("{}: {e}", temp_bim.as_deref().unwrap_or("")))?;
    }

    Ok(ChromPruneTempResult {
        block_idx,
        kept,
        temp_bed,
        temp_bim,
    })
}

fn process_stream_masked_chrom_block(
    src_prefix: &str,
    out_prefix: &str,
    block: &BimChromBlock,
    block_keep: &[bool],
    block_idx: usize,
    n_samples: usize,
    ld_sample_indices: &[usize],
    bytes_per_snp: usize,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    word_masks: &[u64],
    write_temp: bool,
    chrom_progress_callback: Option<&Arc<Mutex<Py<PyAny>>>>,
    progress_every: usize,
) -> Result<ChromPruneTempResult, String> {
    if block_keep.len() != block.len {
        return Err(format!(
            "masked streaming block {} keep-mask length mismatch: got {}, expected {}",
            block.chrom,
            block_keep.len(),
            block.len
        ));
    }
    let total_selected = block_keep.iter().filter(|&&x| x).count();
    notify_chrom_prune_progress(
        chrom_progress_callback,
        block_idx,
        &block.chrom,
        0usize,
        total_selected,
        total_selected == 0,
    )?;
    if total_selected == 0 {
        return Ok(ChromPruneTempResult {
            block_idx,
            kept: 0usize,
            temp_bed: None,
            temp_bim: None,
        });
    }

    let src_bed = format!("{src_prefix}.bed");
    let src_bim = format!("{src_prefix}.bim");
    let pid = std::process::id();
    let temp_bed = if write_temp {
        Some(format!(
            "{out_prefix}.jxprune_chrmask_{pid}_{block_idx}.bedtmp"
        ))
    } else {
        None
    };
    let temp_bim = if write_temp {
        Some(format!(
            "{out_prefix}.jxprune_chrmask_{pid}_{block_idx}.bimtmp"
        ))
    } else {
        None
    };

    let mut bed_file = File::open(&src_bed).map_err(|e| format!("{src_bed}: {e}"))?;
    let bed_offset = 3u64
        .checked_add(
            (block.start_idx as u64)
                .checked_mul(bytes_per_snp as u64)
                .ok_or_else(|| "BED row offset overflow".to_string())?,
        )
        .ok_or_else(|| "BED row offset overflow".to_string())?;
    bed_file
        .seek(SeekFrom::Start(bed_offset))
        .map_err(|e| format!("{src_bed}: {e}"))?;
    let mut bed_reader = BufReader::with_capacity(8 * 1024 * 1024, bed_file);

    let mut bim_file = File::open(&src_bim).map_err(|e| format!("{src_bim}: {e}"))?;
    bim_file
        .seek(SeekFrom::Start(block.bim_start))
        .map_err(|e| format!("{src_bim}: {e}"))?;
    let mut bim_reader = BufReader::with_capacity(4 * 1024 * 1024, bim_file);

    if let Some(parent) = Path::new(out_prefix).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut wbed = match temp_bed.as_ref() {
        Some(path) => Some(BufWriter::with_capacity(
            8 * 1024 * 1024,
            File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };
    let mut wbim = match temp_bim.as_ref() {
        Some(path) => Some(BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };

    let ld_n_samples = ld_sample_indices.len();
    let all_ld_samples = ld_sample_indices_are_all(ld_sample_indices, n_samples);
    let denom = (ld_n_samples.saturating_sub(1)).max(1) as f64;
    let n_samples_f = ld_n_samples as f64;
    let step = step_variants.max(1);
    let mut rows: Vec<StreamChromRow> = Vec::new();
    let mut bit_pool: Vec<Vec<u64>> = Vec::new();
    let mut base_seq = 0usize;
    let mut seen_count = 0usize;
    let mut next_start = 0usize;
    let mut bp_scan = 0usize;
    let mut kept = 0usize;
    let mut selected_done = 0usize;
    let mut row_buf = vec![0u8; bytes_per_snp];
    let mut ld_row_buf = vec![0u8; ld_n_samples.div_ceil(4)];
    let mut line_buf = String::new();
    let mut consumed_bim = block.bim_start;
    let notify_step = if progress_every == 0 {
        (total_selected / 100).max(1)
    } else {
        progress_every.max(1)
    };
    let mut last_notified = 0usize;

    for local_seq in 0..block.len {
        line_buf.clear();
        let n_line = bim_reader
            .read_line(&mut line_buf)
            .map_err(|e| format!("{src_bim}:{}: {}", block.start_idx + local_seq + 1, e))?;
        if n_line == 0 {
            return Err(format!(
                "{src_bim}: unexpected EOF at variant row {}",
                block.start_idx + local_seq + 1
            ));
        }
        consumed_bim = consumed_bim.saturating_add(n_line as u64);
        if consumed_bim > block.bim_end {
            return Err(format!(
                "{src_bim}: chromosome block {} exceeded BIM byte range",
                block.chrom
            ));
        }
        bed_reader
            .read_exact(&mut row_buf)
            .map_err(|e| format!("{src_bed}: row {}: {}", block.start_idx + local_seq + 1, e))?;
        if !block_keep[local_seq] {
            continue;
        }

        let bim_line_trimmed = line_buf.trim_end_matches(&['\r', '\n'][..]);
        let (_chrom, pos) =
            parse_bim_line_chrom_pos(bim_line_trimmed, block.start_idx + local_seq + 1, &src_bim)?;

        let (stats, bits) = build_stream_prune_row_state(
            &row_buf,
            n_samples,
            ld_sample_indices,
            all_ld_samples,
            &mut ld_row_buf,
            &mut bit_pool,
        );
        rows.push(StreamChromRow {
            first_unchecked_seq: seen_count.saturating_add(1),
            pos,
            packed: if write_temp {
                row_buf.to_vec()
            } else {
                Vec::new()
            },
            bim_line: if write_temp {
                bim_line_trimmed.to_string()
            } else {
                String::new()
            },
            stats,
            bits,
            dropped: ld_prune_row_is_noninformative(stats, ld_n_samples),
        });
        seen_count = seen_count.saturating_add(1);
        selected_done = selected_done.saturating_add(1);
        process_stream_chrom_ready_windows(
            &mut rows,
            &mut base_seq,
            seen_count,
            false,
            &mut next_start,
            &mut bp_scan,
            window_bp,
            window_variants,
            step,
            r2_threshold,
            n_samples_f,
            denom,
            word_masks,
            &mut kept,
            &mut bit_pool,
            wbed.as_mut(),
            wbim.as_mut(),
            temp_bed.as_deref().unwrap_or(""),
            temp_bim.as_deref().unwrap_or(""),
        )?;
        if selected_done >= last_notified.saturating_add(notify_step)
            || selected_done == total_selected
        {
            last_notified = selected_done;
            notify_chrom_prune_progress(
                chrom_progress_callback,
                block_idx,
                &block.chrom,
                selected_done,
                total_selected,
                selected_done == total_selected,
            )?;
        }
    }

    process_stream_chrom_ready_windows(
        &mut rows,
        &mut base_seq,
        seen_count,
        true,
        &mut next_start,
        &mut bp_scan,
        window_bp,
        window_variants,
        step,
        r2_threshold,
        n_samples_f,
        denom,
        word_masks,
        &mut kept,
        &mut bit_pool,
        wbed.as_mut(),
        wbim.as_mut(),
        temp_bed.as_deref().unwrap_or(""),
        temp_bim.as_deref().unwrap_or(""),
    )?;
    flush_stream_chrom_rows(
        &mut rows,
        &mut base_seq,
        seen_count,
        &mut kept,
        &mut bit_pool,
        wbed.as_mut(),
        wbim.as_mut(),
        temp_bed.as_deref().unwrap_or(""),
        temp_bim.as_deref().unwrap_or(""),
    )?;
    if !rows.is_empty() {
        return Err(format!(
            "masked streaming chromosome block {} finished with unflushed rows",
            block.chrom
        ));
    }
    if let Some(w) = wbed.as_mut() {
        w.flush()
            .map_err(|e| format!("{}: {e}", temp_bed.as_deref().unwrap_or("")))?;
    }
    if let Some(w) = wbim.as_mut() {
        w.flush()
            .map_err(|e| format!("{}: {e}", temp_bim.as_deref().unwrap_or("")))?;
    }

    Ok(ChromPruneTempResult {
        block_idx,
        kept,
        temp_bed,
        temp_bim,
    })
}

fn process_stream_selected_chrom_block(
    src_prefix: &str,
    out_prefix: &str,
    block: &SelectedBimChromBlock,
    block_idx: usize,
    n_samples: usize,
    ld_sample_indices: &[usize],
    bytes_per_snp: usize,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    word_masks: &[u64],
    write_temp: bool,
    chrom_progress_callback: Option<&Arc<Mutex<Py<PyAny>>>>,
    progress_every: usize,
) -> Result<ChromPruneTempResult, String> {
    if block.source_indices.is_empty() {
        return Err(format!(
            "selected streaming prune block {} has no source rows",
            block.chrom
        ));
    }
    let src_bed = format!("{src_prefix}.bed");
    let src_bim = format!("{src_prefix}.bim");
    let pid = std::process::id();
    let temp_bed = if write_temp {
        Some(format!(
            "{out_prefix}.jxprune_chrsel_{pid}_{block_idx}.bedtmp"
        ))
    } else {
        None
    };
    let temp_bim = if write_temp {
        Some(format!(
            "{out_prefix}.jxprune_chrsel_{pid}_{block_idx}.bimtmp"
        ))
    } else {
        None
    };

    let mut bed_file = File::open(&src_bed).map_err(|e| format!("{src_bed}: {e}"))?;
    let first_source_idx = block.source_indices[0];
    let bed_offset = 3u64
        .checked_add(
            (first_source_idx as u64)
                .checked_mul(bytes_per_snp as u64)
                .ok_or_else(|| "BED row offset overflow".to_string())?,
        )
        .ok_or_else(|| "BED row offset overflow".to_string())?;
    bed_file
        .seek(SeekFrom::Start(bed_offset))
        .map_err(|e| format!("{src_bed}: {e}"))?;
    let mut bed_reader = BufReader::with_capacity(8 * 1024 * 1024, bed_file);

    let mut bim_file = File::open(&src_bim).map_err(|e| format!("{src_bim}: {e}"))?;
    bim_file
        .seek(SeekFrom::Start(block.source_bim_start))
        .map_err(|e| format!("{src_bim}: {e}"))?;
    let mut bim_reader = BufReader::with_capacity(4 * 1024 * 1024, bim_file);

    if let Some(parent) = Path::new(out_prefix).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut wbed = match temp_bed.as_ref() {
        Some(path) => Some(BufWriter::with_capacity(
            8 * 1024 * 1024,
            File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };
    let mut wbim = match temp_bim.as_ref() {
        Some(path) => Some(BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };

    let ld_n_samples = ld_sample_indices.len();
    let all_ld_samples = ld_sample_indices_are_all(ld_sample_indices, n_samples);
    let denom = (ld_n_samples.saturating_sub(1)).max(1) as f64;
    let n_samples_f = ld_n_samples as f64;
    let step = step_variants.max(1);
    let mut rows: Vec<StreamChromRow> = Vec::new();
    let mut bit_pool: Vec<Vec<u64>> = Vec::new();
    let mut base_seq = 0usize;
    let mut seen_count = 0usize;
    let mut next_start = 0usize;
    let mut bp_scan = 0usize;
    let mut kept = 0usize;
    let mut row_buf = vec![0u8; bytes_per_snp];
    let mut ld_row_buf = vec![0u8; ld_n_samples.div_ceil(4)];
    let mut line_buf = String::new();
    let mut consumed_bim = block.source_bim_start;
    let total_selected = block.source_indices.len();
    let notify_step = if progress_every == 0 {
        (total_selected / 100).max(1)
    } else {
        progress_every.max(1)
    };
    let mut last_notified = 0usize;
    let mut bim_source_idx = block.source_block_start_idx;
    let mut prev_source_idx_opt: Option<usize> = None;

    notify_chrom_prune_progress(
        chrom_progress_callback,
        block_idx,
        &block.chrom,
        0usize,
        total_selected,
        false,
    )?;

    for (local_seq, &source_idx) in block.source_indices.iter().enumerate() {
        if source_idx < block.source_block_start_idx {
            return Err(format!(
                "selected source row {} is before chromosome block {} start {}",
                source_idx, block.chrom, block.source_block_start_idx
            ));
        }

        while bim_source_idx < source_idx {
            line_buf.clear();
            let n_skip = bim_reader
                .read_line(&mut line_buf)
                .map_err(|e| format!("{src_bim}:{}: {}", bim_source_idx + 1, e))?;
            if n_skip == 0 {
                return Err(format!(
                    "{src_bim}: unexpected EOF while skipping to variant row {}",
                    source_idx + 1
                ));
            }
            consumed_bim = consumed_bim.saturating_add(n_skip as u64);
            if consumed_bim > block.source_bim_end {
                return Err(format!(
                    "{src_bim}: chromosome block {} exceeded BIM byte range while skipping",
                    block.chrom
                ));
            }
            bim_source_idx = bim_source_idx.saturating_add(1);
        }

        line_buf.clear();
        let n_line = bim_reader
            .read_line(&mut line_buf)
            .map_err(|e| format!("{src_bim}:{}: {}", source_idx + 1, e))?;
        if n_line == 0 {
            return Err(format!(
                "{src_bim}: unexpected EOF at variant row {}",
                source_idx + 1
            ));
        }
        consumed_bim = consumed_bim.saturating_add(n_line as u64);
        if consumed_bim > block.source_bim_end {
            return Err(format!(
                "{src_bim}: chromosome block {} exceeded BIM byte range",
                block.chrom
            ));
        }
        bim_source_idx = bim_source_idx.saturating_add(1);
        let bim_line_trimmed = line_buf.trim_end_matches(&['\r', '\n'][..]);
        let (_chrom, pos) = parse_bim_line_chrom_pos(bim_line_trimmed, source_idx + 1, &src_bim)?;

        match prev_source_idx_opt {
            None => {}
            Some(prev_source_idx) => {
                if source_idx <= prev_source_idx {
                    return Err(
                        "selected source indices must be strictly increasing within block"
                            .to_string(),
                    );
                }
                let skip_rows = source_idx.saturating_sub(prev_source_idx).saturating_sub(1);
                if skip_rows > 0 {
                    let skip_bytes = skip_rows
                        .checked_mul(bytes_per_snp)
                        .ok_or_else(|| "BED seek offset overflow".to_string())?;
                    bed_reader
                        .seek(SeekFrom::Current(skip_bytes as i64))
                        .map_err(|e| format!("{src_bed}: {e}"))?;
                }
            }
        }
        bed_reader
            .read_exact(&mut row_buf)
            .map_err(|e| format!("{src_bed}: row {}: {}", source_idx + 1, e))?;
        prev_source_idx_opt = Some(source_idx);

        let (stats, bits) = build_stream_prune_row_state(
            &row_buf,
            n_samples,
            ld_sample_indices,
            all_ld_samples,
            &mut ld_row_buf,
            &mut bit_pool,
        );
        rows.push(StreamChromRow {
            first_unchecked_seq: seen_count.saturating_add(1),
            pos,
            packed: if write_temp {
                row_buf.to_vec()
            } else {
                Vec::new()
            },
            bim_line: if write_temp {
                bim_line_trimmed.to_string()
            } else {
                String::new()
            },
            stats,
            bits,
            dropped: ld_prune_row_is_noninformative(stats, ld_n_samples),
        });
        seen_count = seen_count.saturating_add(1);
        process_stream_chrom_ready_windows(
            &mut rows,
            &mut base_seq,
            seen_count,
            false,
            &mut next_start,
            &mut bp_scan,
            window_bp,
            window_variants,
            step,
            r2_threshold,
            n_samples_f,
            denom,
            word_masks,
            &mut kept,
            &mut bit_pool,
            wbed.as_mut(),
            wbim.as_mut(),
            temp_bed.as_deref().unwrap_or(""),
            temp_bim.as_deref().unwrap_or(""),
        )?;
        let done = local_seq.saturating_add(1);
        if done >= last_notified.saturating_add(notify_step) || done == total_selected {
            last_notified = done;
            notify_chrom_prune_progress(
                chrom_progress_callback,
                block_idx,
                &block.chrom,
                done,
                total_selected,
                done == total_selected,
            )?;
        }
    }

    process_stream_chrom_ready_windows(
        &mut rows,
        &mut base_seq,
        seen_count,
        true,
        &mut next_start,
        &mut bp_scan,
        window_bp,
        window_variants,
        step,
        r2_threshold,
        n_samples_f,
        denom,
        word_masks,
        &mut kept,
        &mut bit_pool,
        wbed.as_mut(),
        wbim.as_mut(),
        temp_bed.as_deref().unwrap_or(""),
        temp_bim.as_deref().unwrap_or(""),
    )?;
    flush_stream_chrom_rows(
        &mut rows,
        &mut base_seq,
        seen_count,
        &mut kept,
        &mut bit_pool,
        wbed.as_mut(),
        wbim.as_mut(),
        temp_bed.as_deref().unwrap_or(""),
        temp_bim.as_deref().unwrap_or(""),
    )?;
    if !rows.is_empty() {
        return Err(format!(
            "selected streaming chromosome block {} finished with unflushed rows",
            block.chrom
        ));
    }
    if let Some(w) = wbed.as_mut() {
        w.flush()
            .map_err(|e| format!("{}: {e}", temp_bed.as_deref().unwrap_or("")))?;
    }
    if let Some(w) = wbim.as_mut() {
        w.flush()
            .map_err(|e| format!("{}: {e}", temp_bim.as_deref().unwrap_or("")))?;
    }

    Ok(ChromPruneTempResult {
        block_idx,
        kept,
        temp_bed,
        temp_bim,
    })
}

fn copy_exact_bytes_limited(
    src_path: &str,
    dst: &mut BufWriter<File>,
    n_bytes: usize,
) -> Result<(), String> {
    let mut src = BufReader::with_capacity(
        8 * 1024 * 1024,
        File::open(src_path).map_err(|e| format!("{src_path}: {e}"))?,
    );
    let mut remaining = n_bytes;
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    while remaining > 0 {
        let take = remaining.min(buf.len());
        src.read_exact(&mut buf[..take])
            .map_err(|e| format!("{src_path}: {e}"))?;
        dst.write_all(&buf[..take])
            .map_err(|e| format!("{src_path}: {e}"))?;
        remaining -= take;
    }
    Ok(())
}

fn copy_bim_lines_limited(
    src_path: &str,
    dst: &mut BufWriter<File>,
    n_lines: usize,
) -> Result<(), String> {
    let mut src = BufReader::with_capacity(
        4 * 1024 * 1024,
        File::open(src_path).map_err(|e| format!("{src_path}: {e}"))?,
    );
    let mut line = String::new();
    for _ in 0..n_lines {
        line.clear();
        let n = src
            .read_line(&mut line)
            .map_err(|e| format!("{src_path}: {e}"))?;
        if n == 0 {
            return Err(format!("{src_path}: unexpected EOF while copying BIM rows"));
        }
        dst.write_all(line.as_bytes())
            .map_err(|e| format!("{src_path}: {e}"))?;
    }
    Ok(())
}

fn concat_stream_chrom_results_to_plink(
    src_prefix: &str,
    out_prefix: &str,
    results: &[ChromPruneTempResult],
    bytes_per_snp: usize,
    max_output_sites: Option<usize>,
) -> Result<(), String> {
    let out_bed = format!("{out_prefix}.bed");
    let out_bim = format!("{out_prefix}.bim");
    let out_fam = format!("{out_prefix}.fam");
    let src_fam = format!("{src_prefix}.fam");
    if let Some(parent) = Path::new(&out_bed).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut wbed = BufWriter::with_capacity(
        8 * 1024 * 1024,
        File::create(&out_bed).map_err(|e| format!("{out_bed}: {e}"))?,
    );
    let mut wbim = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(&out_bim).map_err(|e| format!("{out_bim}: {e}"))?,
    );
    wbed.write_all(&[0x6C, 0x1B, 0x01])
        .map_err(|e| format!("{out_bed}: {e}"))?;

    let mut written = 0usize;
    let max_rows = max_output_sites.unwrap_or(usize::MAX);
    for result in results {
        if written >= max_rows {
            break;
        }
        let rows_to_copy = result.kept.min(max_rows - written);
        if rows_to_copy == 0 {
            continue;
        }
        let bed_path = result
            .temp_bed
            .as_deref()
            .ok_or_else(|| "missing chromosome temporary BED output".to_string())?;
        let bim_path = result
            .temp_bim
            .as_deref()
            .ok_or_else(|| "missing chromosome temporary BIM output".to_string())?;
        copy_exact_bytes_limited(
            bed_path,
            &mut wbed,
            rows_to_copy
                .checked_mul(bytes_per_snp)
                .ok_or_else(|| "BED output byte count overflow".to_string())?,
        )?;
        copy_bim_lines_limited(bim_path, &mut wbim, rows_to_copy)?;
        written = written.saturating_add(rows_to_copy);
    }
    wbed.flush().map_err(|e| format!("{out_bed}: {e}"))?;
    wbim.flush().map_err(|e| format!("{out_bim}: {e}"))?;
    fs::copy(&src_fam, &out_fam).map_err(|e| format!("{src_fam} -> {out_fam}: {e}"))?;

    for result in results {
        if let Some(path) = result.temp_bed.as_ref() {
            let _ = fs::remove_file(path);
        }
        if let Some(path) = result.temp_bim.as_ref() {
            let _ = fs::remove_file(path);
        }
    }
    Ok(())
}

fn stream_prune_chrom_blocks_to_plink(
    src_prefix: &str,
    out_prefix: &str,
    scan: BimStreamScan,
    n_samples: usize,
    ld_sample_indices: &[usize],
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    chrom_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    max_output_sites: Option<usize>,
) -> Result<(usize, usize), String> {
    if scan.blocks.is_empty() {
        return Err("no chromosome blocks found in BIM".to_string());
    }
    let bytes_per_snp = (n_samples + 3) / 4;
    let words = ld_sample_indices.len().div_ceil(64);
    let mut word_masks = vec![u64::MAX; words];
    if words > 0 {
        let rem = ld_sample_indices.len() % 64;
        if rem != 0 {
            word_masks[words - 1] = (1u64 << rem) - 1u64;
        }
    }
    let write_temp = max_output_sites != Some(0usize);
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let blocks = scan.blocks;
    let chrom_progress = chrom_progress_callback.map(|cb| Arc::new(Mutex::new(cb)));
    let run = || -> Result<Vec<ChromPruneTempResult>, String> {
        blocks
            .par_iter()
            .enumerate()
            .map(|(block_idx, block)| {
                process_stream_chrom_block(
                    src_prefix,
                    out_prefix,
                    block,
                    block_idx,
                    n_samples,
                    ld_sample_indices,
                    bytes_per_snp,
                    window_bp,
                    window_variants,
                    step_variants,
                    r2_threshold,
                    &word_masks,
                    write_temp,
                    chrom_progress.as_ref(),
                    progress_every,
                )
            })
            .collect()
    };
    let mut results = if let Some(tp) = pool.as_ref() {
        tp.install(run)?
    } else {
        run()?
    };
    results.sort_by_key(|r| r.block_idx);
    let kept = results
        .iter()
        .fold(0usize, |acc, r| acc.saturating_add(r.kept));
    concat_stream_chrom_results_to_plink(
        src_prefix,
        out_prefix,
        &results,
        bytes_per_snp,
        max_output_sites,
    )?;
    if let Some(cb) = progress_callback.as_ref() {
        Python::attach(|py2| -> PyResult<()> {
            py2.check_signals()?;
            cb.call1(py2, (scan.total_snps, scan.total_snps))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }
    Ok((kept, scan.total_snps))
}

fn stream_prune_masked_chrom_blocks_to_plink(
    src_prefix: &str,
    out_prefix: &str,
    scan: BimStreamScan,
    keep_mask: Vec<bool>,
    n_samples: usize,
    ld_sample_indices: &[usize],
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    chrom_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    max_output_sites: Option<usize>,
) -> Result<(usize, usize), String> {
    if scan.blocks.is_empty() {
        return Err("no chromosome blocks found in BIM".to_string());
    }
    if keep_mask.len() != scan.total_snps {
        return Err(format!(
            "keep_mask length mismatch: got {}, expected {}",
            keep_mask.len(),
            scan.total_snps
        ));
    }
    let total_selected = keep_mask.iter().filter(|&&x| x).count();
    if total_selected == 0 {
        return Err("no variants remained after applying keep_mask".to_string());
    }

    let bytes_per_snp = (n_samples + 3) / 4;
    let words = ld_sample_indices.len().div_ceil(64);
    let mut word_masks = vec![u64::MAX; words];
    if words > 0 {
        let rem = ld_sample_indices.len() % 64;
        if rem != 0 {
            word_masks[words - 1] = (1u64 << rem) - 1u64;
        }
    }
    let write_temp = max_output_sites != Some(0usize);
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let blocks = scan.blocks;
    let keep_mask = Arc::new(keep_mask);
    let chrom_progress = chrom_progress_callback.map(|cb| Arc::new(Mutex::new(cb)));
    let run = || -> Result<Vec<ChromPruneTempResult>, String> {
        blocks
            .par_iter()
            .enumerate()
            .map(|(block_idx, block)| {
                let block_end = block.start_idx.saturating_add(block.len);
                process_stream_masked_chrom_block(
                    src_prefix,
                    out_prefix,
                    block,
                    &keep_mask[block.start_idx..block_end],
                    block_idx,
                    n_samples,
                    ld_sample_indices,
                    bytes_per_snp,
                    window_bp,
                    window_variants,
                    step_variants,
                    r2_threshold,
                    &word_masks,
                    write_temp,
                    chrom_progress.as_ref(),
                    progress_every,
                )
            })
            .collect()
    };
    let mut results = if let Some(tp) = pool.as_ref() {
        tp.install(run)?
    } else {
        run()?
    };
    results.sort_by_key(|r| r.block_idx);
    let kept = results
        .iter()
        .fold(0usize, |acc, r| acc.saturating_add(r.kept));
    concat_stream_chrom_results_to_plink(
        src_prefix,
        out_prefix,
        &results,
        bytes_per_snp,
        max_output_sites,
    )?;
    if let Some(cb) = progress_callback.as_ref() {
        Python::attach(|py2| -> PyResult<()> {
            py2.check_signals()?;
            cb.call1(py2, (total_selected, total_selected))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }
    Ok((kept, total_selected))
}

fn stream_prune_selected_chrom_blocks_to_plink(
    src_prefix: &str,
    out_prefix: &str,
    scan: SelectedBimStreamScan,
    n_samples: usize,
    ld_sample_indices: &[usize],
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    chrom_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    max_output_sites: Option<usize>,
) -> Result<(usize, usize), String> {
    if scan.blocks.is_empty() {
        return Err("no selected chromosome blocks found in BIM".to_string());
    }
    let bytes_per_snp = (n_samples + 3) / 4;
    let words = ld_sample_indices.len().div_ceil(64);
    let mut word_masks = vec![u64::MAX; words];
    if words > 0 {
        let rem = ld_sample_indices.len() % 64;
        if rem != 0 {
            word_masks[words - 1] = (1u64 << rem) - 1u64;
        }
    }
    let write_temp = max_output_sites != Some(0usize);
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let blocks = scan.blocks;
    let chrom_progress = chrom_progress_callback.map(|cb| Arc::new(Mutex::new(cb)));
    let run = || -> Result<Vec<ChromPruneTempResult>, String> {
        blocks
            .par_iter()
            .enumerate()
            .map(|(block_idx, block)| {
                process_stream_selected_chrom_block(
                    src_prefix,
                    out_prefix,
                    block,
                    block_idx,
                    n_samples,
                    ld_sample_indices,
                    bytes_per_snp,
                    window_bp,
                    window_variants,
                    step_variants,
                    r2_threshold,
                    &word_masks,
                    write_temp,
                    chrom_progress.as_ref(),
                    progress_every,
                )
            })
            .collect()
    };
    let mut results = if let Some(tp) = pool.as_ref() {
        tp.install(run)?
    } else {
        run()?
    };
    results.sort_by_key(|r| r.block_idx);
    let kept = results
        .iter()
        .fold(0usize, |acc, r| acc.saturating_add(r.kept));
    concat_stream_chrom_results_to_plink(
        src_prefix,
        out_prefix,
        &results,
        bytes_per_snp,
        max_output_sites,
    )?;
    if let Some(cb) = progress_callback.as_ref() {
        Python::attach(|py2| -> PyResult<()> {
            py2.check_signals()?;
            cb.call1(py2, (scan.total_snps, scan.total_snps))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }
    Ok((kept, scan.total_snps))
}

fn stream_prune_plink_to_plink(
    src_prefix: &str,
    out_prefix: &str,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    chrom_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    max_output_sites: Option<usize>,
    pre_scan: Option<BimStreamScan>,
) -> Result<(usize, usize), String> {
    validate_ld_prune_args(window_bp, window_variants, step_variants, r2_threshold)?;
    let mode = resolve_ld_prune_mode();

    let scan = match pre_scan {
        Some(scan) => scan,
        None => scan_bim_stream_blocks(src_prefix)?,
    };
    let total_snps = scan.total_snps;
    let chrom_pos_sorted = scan.chrom_pos_sorted;
    if mode == LdPruneMode::Strict
        && scan.chrom_contiguous
        && (window_bp.is_none() || scan.blocks.iter().all(|b| b.pos_sorted))
    {
        let n_samples = crate::gfcore::read_fam(src_prefix)?.len();
        let ld_sample_indices = crate::gfcore::read_fam_founder_indices(src_prefix)?;
        if n_samples == 0 || total_snps == 0 {
            return Err("empty PLINK input (no samples or no SNPs)".to_string());
        }
        return stream_prune_chrom_blocks_to_plink(
            src_prefix,
            out_prefix,
            scan,
            n_samples,
            &ld_sample_indices,
            window_bp,
            window_variants,
            step_variants,
            r2_threshold,
            threads,
            progress_callback,
            chrom_progress_callback,
            progress_every,
            max_output_sites,
        );
    }
    let chrom_last_index = scan.chrom_last_index;
    if window_bp.is_some() && !chrom_pos_sorted {
        return Err(
            "streaming packed prune requires BIM positions to be nondecreasing within each chromosome"
                .to_string(),
        );
    }

    let n_samples = crate::gfcore::read_fam(src_prefix)?.len();
    let ld_sample_indices = crate::gfcore::read_fam_founder_indices(src_prefix)?;
    if n_samples == 0 || total_snps == 0 {
        return Err("empty PLINK input (no samples or no SNPs)".to_string());
    }

    let src_bed = format!("{src_prefix}.bed");
    let src_bim = format!("{src_prefix}.bim");
    let src_fam = format!("{src_prefix}.fam");
    let out_bed = format!("{out_prefix}.bed");
    let out_bim = format!("{out_prefix}.bim");
    let out_fam = format!("{out_prefix}.fam");
    if let Some(parent) = Path::new(&out_bed).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }

    let mut bread = BufReader::with_capacity(
        8 * 1024 * 1024,
        File::open(&src_bed).map_err(|e| format!("{src_bed}: {e}"))?,
    );
    let mut header = [0u8; 3];
    bread
        .read_exact(&mut header)
        .map_err(|e| format!("{src_bed}: {e}"))?;
    if header != [0x6C, 0x1B, 0x01] {
        return Err(format!(
            "{src_bed}: unsupported BED header (expect SNP-major 0x6C 0x1B 0x01)"
        ));
    }

    let bim_file = File::open(&src_bim).map_err(|e| format!("{src_bim}: {e}"))?;
    let mut bim_reader = BufReader::with_capacity(8 * 1024 * 1024, bim_file);
    let mut wbed = BufWriter::with_capacity(
        8 * 1024 * 1024,
        File::create(&out_bed).map_err(|e| format!("{out_bed}: {e}"))?,
    );
    let mut wbim = BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(&out_bim).map_err(|e| format!("{out_bim}: {e}"))?,
    );
    wbed.write_all(&header)
        .map_err(|e| format!("{out_bed}: {e}"))?;

    let bytes_per_snp = (n_samples + 3) / 4;
    let byte_lut = packed_byte_lut();
    let pair_lut = packed_pair_lut();
    let code4_lut = &byte_lut.code4;
    let ld_n_samples = ld_sample_indices.len();
    let all_ld_samples = ld_sample_indices_are_all(&ld_sample_indices, n_samples);
    let denom = (ld_n_samples.saturating_sub(1)).max(1) as f64;
    let n_samples_f = ld_n_samples as f64;
    let mut ld_row_buf = vec![0u8; ld_n_samples.div_ceil(4)];
    let eps = 1e-12_f64;
    let step = step_variants.max(1);
    let notify_step = if progress_every == 0 {
        ((total_snps / 200).max(1)).max(step_variants.max(1))
    } else {
        progress_every.max(1)
    };
    let mut last_notified = 0usize;
    let words = ld_n_samples.div_ceil(64);
    let mut word_masks = vec![u64::MAX; words];
    if words > 0 {
        let rem = ld_n_samples % 64;
        if rem != 0 {
            word_masks[words - 1] = (1u64 << rem) - 1u64;
        }
    }
    if let Some(cb) = progress_callback.as_ref() {
        Python::attach(|py2| -> PyResult<()> {
            py2.check_signals()?;
            cb.call1(py2, (0usize, total_snps))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }

    let mut rows: Vec<Option<StreamingPruneBufferedRow>> = Vec::new();
    let mut next_write = 0usize;
    let mut kept = 0usize;
    let mut written = 0usize;
    let mut active_by_chrom: HashMap<String, VecDeque<usize>> = HashMap::new();
    let mut seen_by_chrom: HashMap<String, usize> = HashMap::new();
    let mut chrom_pos_by_seq: HashMap<String, Vec<i64>> = HashMap::new();
    let mut next_window_start_seq_by_chrom: HashMap<String, usize> = HashMap::new();
    let mut bp_end_scan_seq_by_chrom: HashMap<String, usize> = HashMap::new();
    let mut row_buf = vec![0u8; bytes_per_snp];
    let mut line_buf = String::new();
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;

    if mode == LdPruneMode::Fast {
        let mut next_anchor_seq_by_chrom: HashMap<String, usize> = HashMap::new();
        for row_idx in 0..total_snps {
            line_buf.clear();
            let n_line = bim_reader
                .read_line(&mut line_buf)
                .map_err(|e| format!("{src_bim}:{}: {}", row_idx + 1, e))?;
            if n_line == 0 {
                return Err(format!(
                    "{src_bim}: unexpected EOF at variant row {}",
                    row_idx + 1
                ));
            }
            let bim_line_trimmed = line_buf.trim_end_matches(&['\r', '\n'][..]);
            let (chrom, pos) = parse_bim_line_chrom_pos(bim_line_trimmed, row_idx + 1, &src_bim)?;

            let current_chrom_seq = {
                let entry = seen_by_chrom.entry(chrom.clone()).or_insert(0usize);
                let out = *entry;
                *entry = entry.saturating_add(1);
                out
            };
            let run_ld_compare = {
                let next_anchor = next_anchor_seq_by_chrom
                    .entry(chrom.clone())
                    .or_insert(0usize);
                if current_chrom_seq >= *next_anchor {
                    while *next_anchor <= current_chrom_seq {
                        *next_anchor = next_anchor.saturating_add(step);
                    }
                    true
                } else {
                    false
                }
            };

            if let Some(active) = active_by_chrom.get_mut(&chrom) {
                finalize_expired_streaming_rows(
                    active,
                    &mut rows,
                    pos,
                    current_chrom_seq,
                    window_bp,
                    window_variants,
                );
                active.retain(|rid| {
                    rows[*rid]
                        .as_ref()
                        .map(|row| !row.finalized)
                        .unwrap_or(false)
                });
            }

            bread
                .read_exact(&mut row_buf)
                .map_err(|e| format!("{src_bed}: row {}: {}", row_idx + 1, e))?;

            let ld_row = if all_ld_samples {
                row_buf.as_slice()
            } else {
                pack_plink_sample_subset(&row_buf, &ld_sample_indices, &mut ld_row_buf);
                ld_row_buf.as_slice()
            };
            let current_stats = compute_packed_row_stats(ld_row, ld_n_samples, byte_lut);
            let (h_now, l_now, m_now, a_now, v_now) =
                build_row_bitplanes_u64_with_aux(ld_row, ld_n_samples);
            let current_bit_h = Some(h_now);
            let current_bit_l = Some(l_now);
            let current_bit_m = Some(m_now);
            let current_bit_a = Some(a_now);
            let current_bit_v = Some(v_now);

            let mut current_dropped = ld_prune_row_is_noninformative(current_stats, ld_n_samples);
            let mut drop_prior_ids: Vec<usize> = Vec::new();
            if run_ld_compare && !current_dropped {
                if let Some(active) = active_by_chrom.get(&chrom) {
                    let classify_prior = |prior: &StreamingPruneBufferedRow| -> Option<u8> {
                        let r2 = match (
                            prior.bit_h.as_deref(),
                            prior.bit_l.as_deref(),
                            prior.bit_m.as_deref(),
                            prior.bit_a.as_deref(),
                            prior.bit_v.as_deref(),
                            current_bit_h.as_deref(),
                            current_bit_l.as_deref(),
                            current_bit_m.as_deref(),
                            current_bit_a.as_deref(),
                            current_bit_v.as_deref(),
                        ) {
                            (
                                Some(ph),
                                Some(pl),
                                Some(pm),
                                Some(pa),
                                Some(pv),
                                Some(ch),
                                Some(cl),
                                Some(cm),
                                Some(ca),
                                Some(cv),
                            ) => {
                                if !prior.stats.has_missing && !current_stats.has_missing {
                                    let dot_imp =
                                        dot_nomiss_row_bitplanes(ph, pl, ch, cl, &word_masks);
                                    let cov = dot_imp
                                        - n_samples_f * prior.stats.mean * current_stats.mean;
                                    let denom_corr = denom * prior.stats.std * current_stats.std;
                                    let corr = if denom_corr > 0.0_f64 {
                                        cov / denom_corr
                                    } else {
                                        0.0_f64
                                    };
                                    corr * corr
                                } else {
                                    if prior.stats.non_missing <= 1
                                        || current_stats.non_missing <= 1
                                    {
                                        f64::NAN
                                    } else {
                                        let _ = pm;
                                        let _ = cm;
                                        r2_pairwise_complete_bitplanes_cached_masks(
                                            ph, pa, pv, ch, ca, cv,
                                        )
                                        .unwrap_or(f64::NAN)
                                    }
                                }
                            }
                            (
                                Some(ph),
                                Some(pl),
                                Some(pm),
                                _,
                                _,
                                Some(ch),
                                Some(cl),
                                Some(cm),
                                _,
                                _,
                            ) => {
                                if !prior.stats.has_missing && !current_stats.has_missing {
                                    let dot_imp =
                                        dot_nomiss_row_bitplanes(ph, pl, ch, cl, &word_masks);
                                    let cov = dot_imp
                                        - n_samples_f * prior.stats.mean * current_stats.mean;
                                    let denom_corr = denom * prior.stats.std * current_stats.std;
                                    let corr = if denom_corr > 0.0_f64 {
                                        cov / denom_corr
                                    } else {
                                        0.0_f64
                                    };
                                    corr * corr
                                } else {
                                    r2_pairwise_complete_bitplanes(
                                        ph,
                                        pl,
                                        pm,
                                        ch,
                                        cl,
                                        cm,
                                        &word_masks,
                                    )
                                    .unwrap_or(f64::NAN)
                                }
                            }
                            _ => {
                                let prior_ld_row = if prior.ld_packed.is_empty() {
                                    prior.packed.as_slice()
                                } else {
                                    prior.ld_packed.as_slice()
                                };
                                let current_ld_row = if all_ld_samples {
                                    row_buf.as_slice()
                                } else {
                                    ld_row_buf.as_slice()
                                };
                                if !prior.stats.has_missing && !current_stats.has_missing {
                                    let dot_imp = dot_nomiss_pair_from_packed(
                                        prior_ld_row,
                                        current_ld_row,
                                        ld_n_samples,
                                        pair_lut,
                                        code4_lut,
                                    );
                                    let cov = dot_imp
                                        - n_samples_f * prior.stats.mean * current_stats.mean;
                                    let denom_corr = denom * prior.stats.std * current_stats.std;
                                    let corr = if denom_corr > 0.0_f64 {
                                        cov / denom_corr
                                    } else {
                                        0.0_f64
                                    };
                                    corr * corr
                                } else {
                                    r2_pairwise_complete_from_packed(
                                        prior_ld_row,
                                        current_ld_row,
                                        ld_n_samples,
                                        pair_lut,
                                        code4_lut,
                                    )
                                    .unwrap_or(f64::NAN)
                                }
                            }
                        };
                        let prune_r2_thresh = r2_threshold * (1.0_f64 + eps);
                        if !(r2.is_finite() && r2 > prune_r2_thresh) {
                            return None;
                        }
                        Some(classify_ld_pair_by_maf(
                            prior.stats.maf,
                            current_stats.maf,
                            eps,
                        ))
                    };

                    let active_ids: Vec<usize> = active
                        .iter()
                        .copied()
                        .filter(|rid| {
                            rows.get(*rid)
                                .and_then(|x| x.as_ref())
                                .map(|row| !row.finalized && !row.dropped)
                                .unwrap_or(false)
                        })
                        .collect();
                    let use_parallel_active = pool.is_some() && active_ids.len() >= 128usize;
                    if use_parallel_active {
                        let decisions: Vec<(usize, u8)> = if let Some(tp) = pool.as_ref() {
                            tp.install(|| {
                                active_ids
                                    .par_iter()
                                    .filter_map(|rid| {
                                        let prior = rows.get(*rid).and_then(|x| x.as_ref())?;
                                        let tag = classify_prior(prior)?;
                                        Some((*rid, tag))
                                    })
                                    .collect()
                            })
                        } else {
                            Vec::new()
                        };
                        current_dropped = decisions.iter().any(|(_, tag)| *tag == 2u8);
                        drop_prior_ids.extend(decisions.into_iter().filter_map(|(rid, tag)| {
                            if tag == 1u8 {
                                Some(rid)
                            } else {
                                None
                            }
                        }));
                    } else {
                        for rid in active_ids.into_iter() {
                            let Some(Some(prior)) = rows.get(rid) else {
                                continue;
                            };
                            if let Some(tag) = classify_prior(prior) {
                                if tag == 2u8 {
                                    current_dropped = true;
                                } else {
                                    drop_prior_ids.push(rid);
                                }
                            }
                        }
                    }
                }
            }

            if !drop_prior_ids.is_empty() {
                for rid in drop_prior_ids {
                    if let Some(Some(prior)) = rows.get_mut(rid) {
                        if !prior.finalized {
                            prior.mark_dropped();
                        }
                    }
                }
            }

            let keep_output_payload = should_write_output_site(max_output_sites, written);
            let stored_row = if current_dropped {
                StreamingPruneBufferedRow {
                    pos,
                    chrom_seq: current_chrom_seq,
                    first_unchecked_seq: current_chrom_seq.saturating_add(1),
                    packed: Vec::new(),
                    ld_packed: Vec::new(),
                    bim_line: String::new(),
                    stats: current_stats,
                    bit_h: None,
                    bit_l: None,
                    bit_m: None,
                    bit_a: None,
                    bit_v: None,
                    dropped: true,
                    finalized: true,
                }
            } else {
                StreamingPruneBufferedRow {
                    pos,
                    chrom_seq: current_chrom_seq,
                    first_unchecked_seq: current_chrom_seq.saturating_add(1),
                    packed: if keep_output_payload {
                        row_buf.to_vec()
                    } else {
                        Vec::new()
                    },
                    ld_packed: if all_ld_samples && keep_output_payload {
                        Vec::new()
                    } else if all_ld_samples {
                        row_buf.to_vec()
                    } else {
                        ld_row_buf.clone()
                    },
                    bim_line: if keep_output_payload {
                        bim_line_trimmed.to_string()
                    } else {
                        String::new()
                    },
                    stats: current_stats,
                    bit_h: current_bit_h,
                    bit_l: current_bit_l,
                    bit_m: current_bit_m,
                    bit_a: current_bit_a,
                    bit_v: current_bit_v,
                    dropped: false,
                    finalized: false,
                }
            };
            let row_id = rows.len();
            rows.push(Some(stored_row));

            let active = active_by_chrom.entry(chrom.clone()).or_default();
            active.retain(|rid| {
                rows[*rid]
                    .as_ref()
                    .map(|row| !row.finalized)
                    .unwrap_or(false)
            });
            if !current_dropped {
                active.push_back(row_id);
            }

            if chrom_last_index.get(&chrom).copied() == Some(row_idx) {
                if let Some(active_done) = active_by_chrom.get_mut(&chrom) {
                    finalize_all_streaming_rows(active_done, &mut rows);
                }
                active_by_chrom.remove(&chrom);
                next_anchor_seq_by_chrom.remove(&chrom);
            }

            drain_finalized_streaming_rows(
                &mut rows,
                &mut next_write,
                &mut wbed,
                &mut wbim,
                &mut kept,
                &mut written,
                max_output_sites,
                &out_bed,
                &out_bim,
            )?;
            let done = row_idx.saturating_add(1);
            if done >= last_notified.saturating_add(notify_step) || done == total_snps {
                last_notified = done;
                if let Some(cb) = progress_callback.as_ref() {
                    Python::attach(|py2| -> PyResult<()> {
                        py2.check_signals()?;
                        cb.call1(py2, (done, total_snps))?;
                        Ok(())
                    })
                    .map_err(|e| e.to_string())?;
                } else {
                    Python::attach(|py2| py2.check_signals()).map_err(|e| e.to_string())?;
                }
            }
        }
    } else {
        for row_idx in 0..total_snps {
            line_buf.clear();
            let n_line = bim_reader
                .read_line(&mut line_buf)
                .map_err(|e| format!("{src_bim}:{}: {}", row_idx + 1, e))?;
            if n_line == 0 {
                return Err(format!(
                    "{src_bim}: unexpected EOF at variant row {}",
                    row_idx + 1
                ));
            }
            let bim_line_trimmed = line_buf.trim_end_matches(&['\r', '\n'][..]);
            let (chrom, pos) = parse_bim_line_chrom_pos(bim_line_trimmed, row_idx + 1, &src_bim)?;

            let current_chrom_seq = {
                let entry = seen_by_chrom.entry(chrom.clone()).or_insert(0usize);
                let out = *entry;
                *entry = entry.saturating_add(1);
                out
            };
            chrom_pos_by_seq.entry(chrom.clone()).or_default().push(pos);

            bread
                .read_exact(&mut row_buf)
                .map_err(|e| format!("{src_bed}: row {}: {}", row_idx + 1, e))?;

            let ld_row = if all_ld_samples {
                row_buf.as_slice()
            } else {
                pack_plink_sample_subset(&row_buf, &ld_sample_indices, &mut ld_row_buf);
                ld_row_buf.as_slice()
            };
            let current_stats = compute_packed_row_stats(ld_row, ld_n_samples, byte_lut);
            let (h_now, l_now, m_now, a_now, v_now) =
                build_row_bitplanes_u64_with_aux(ld_row, ld_n_samples);
            let current_bit_h = Some(h_now);
            let current_bit_l = Some(l_now);
            let current_bit_m = Some(m_now);
            let current_bit_a = Some(a_now);
            let current_bit_v = Some(v_now);

            let keep_output_payload = should_write_output_site(max_output_sites, written);
            let stored_row = StreamingPruneBufferedRow {
                pos,
                chrom_seq: current_chrom_seq,
                first_unchecked_seq: current_chrom_seq.saturating_add(1),
                packed: if keep_output_payload {
                    row_buf.to_vec()
                } else {
                    Vec::new()
                },
                ld_packed: Vec::new(),
                bim_line: if keep_output_payload {
                    bim_line_trimmed.to_string()
                } else {
                    String::new()
                },
                stats: current_stats,
                bit_h: current_bit_h,
                bit_l: current_bit_l,
                bit_m: current_bit_m,
                bit_a: current_bit_a,
                bit_v: current_bit_v,
                dropped: ld_prune_row_is_noninformative(current_stats, ld_n_samples),
                finalized: ld_prune_row_is_noninformative(current_stats, ld_n_samples),
            };
            let row_id = rows.len();
            rows.push(Some(stored_row));

            if !ld_prune_row_is_noninformative(current_stats, ld_n_samples) {
                let active = active_by_chrom.entry(chrom.clone()).or_default();
                active.push_back(row_id);
            }

            let chrom_done = chrom_last_index.get(&chrom).copied() == Some(row_idx);
            {
                let active = active_by_chrom.entry(chrom.clone()).or_default();
                active.retain(|rid| {
                    rows[*rid]
                        .as_ref()
                        .map(|row| !row.finalized)
                        .unwrap_or(false)
                });

                let chrom_positions = chrom_pos_by_seq.get(&chrom).ok_or_else(|| {
                    "streaming prune internal error: missing chromosome positions".to_string()
                })?;
                let seen_count = chrom_positions.len();
                let mut next_start = *next_window_start_seq_by_chrom
                    .get(&chrom)
                    .unwrap_or(&0usize);
                let mut bp_scan = *bp_end_scan_seq_by_chrom.get(&chrom).unwrap_or(&0usize);

                loop {
                    if next_start >= seen_count {
                        break;
                    }

                    let (window_end_seq, ready) = if let Some(bp) = window_bp {
                        let start_pos = chrom_positions[next_start];
                        let target = start_pos.saturating_add(bp);
                        if bp_scan < next_start.saturating_add(1) {
                            bp_scan = next_start.saturating_add(1);
                        }
                        while bp_scan < seen_count && chrom_positions[bp_scan] <= target {
                            bp_scan = bp_scan.saturating_add(1);
                        }
                        let ready_now = chrom_done || (bp_scan < seen_count);
                        let end_seq = if ready_now { bp_scan } else { seen_count };
                        (end_seq, ready_now)
                    } else {
                        let want_end = next_start.saturating_add(window_variants.unwrap_or(1));
                        let end_seq = want_end.min(seen_count);
                        let ready_now = chrom_done || (seen_count >= want_end);
                        (end_seq, ready_now)
                    };
                    if !ready {
                        break;
                    }
                    if window_end_seq > next_start.saturating_add(1) {
                        // Build window membership once, then keep the state resident
                        // through strict re-scan rounds by in-place compaction.
                        let mut window_ids: Vec<usize> = Vec::with_capacity(active.len());
                        for &rid in active.iter() {
                            let Some(Some(row)) = rows.get(rid) else {
                                continue;
                            };
                            if row.chrom_seq < next_start {
                                continue;
                            }
                            if row.chrom_seq >= window_end_seq {
                                break;
                            }
                            if !row.finalized && !row.dropped {
                                window_ids.push(rid);
                            }
                        }
                        loop {
                            let mut keep_n = 0usize;
                            for read_idx in 0..window_ids.len() {
                                let rid = window_ids[read_idx];
                                let keep = rows
                                    .get(rid)
                                    .and_then(|x| x.as_ref())
                                    .map(|row| !row.finalized && !row.dropped)
                                    .unwrap_or(false);
                                if keep {
                                    if keep_n != read_idx {
                                        window_ids[keep_n] = rid;
                                    }
                                    keep_n = keep_n.saturating_add(1);
                                }
                            }
                            window_ids.truncate(keep_n);
                            if window_ids.len() <= 1 {
                                break;
                            }

                            let mut at_least_one_prune = false;
                            for wi in 0..window_ids.len().saturating_sub(1) {
                                let rid_i = window_ids[wi];
                                let (i_alive, scan_min_seq) = rows
                                    .get(rid_i)
                                    .and_then(|x| x.as_ref())
                                    .map(|row| {
                                        (
                                            !row.finalized && !row.dropped,
                                            row.first_unchecked_seq
                                                .max(next_start.saturating_add(1)),
                                        )
                                    })
                                    .unwrap_or((false, window_end_seq));
                                if !i_alive {
                                    continue;
                                }
                                if scan_min_seq >= window_end_seq {
                                    if let Some(Some(row_i)) = rows.get_mut(rid_i) {
                                        if !row_i.finalized && !row_i.dropped {
                                            row_i.first_unchecked_seq =
                                                row_i.first_unchecked_seq.max(window_end_seq);
                                        }
                                    }
                                    continue;
                                }

                                let mut pruned_this_round = false;
                                let wj_start = lower_bound_window_seq(
                                    &rows,
                                    &window_ids,
                                    wi + 1,
                                    scan_min_seq,
                                );
                                let wj_end = lower_bound_window_seq(
                                    &rows,
                                    &window_ids,
                                    wj_start,
                                    window_end_seq,
                                );
                                let mut prune_hit: Option<(u8, usize, usize)> = None;
                                {
                                    let Some(Some(row_i)) = rows.get(rid_i) else {
                                        continue;
                                    };
                                    let (ih, il, ia, iv) = match (
                                        row_i.bit_h.as_deref(),
                                        row_i.bit_l.as_deref(),
                                        row_i.bit_a.as_deref(),
                                        row_i.bit_v.as_deref(),
                                    ) {
                                        (Some(h), Some(l), Some(a), Some(v)) => (h, l, a, v),
                                        _ => continue,
                                    };
                                    let i_has_missing = row_i.stats.has_missing;
                                    let i_non_missing = row_i.stats.non_missing;
                                    let i_mean = row_i.stats.mean;
                                    let i_std = row_i.stats.std;
                                    let i_maf = row_i.stats.maf;
                                    let i_mean_scaled = n_samples_f * i_mean;
                                    let i_corr_scale = denom * i_std;
                                    let prune_r2_thresh = r2_threshold * (1.0_f64 + eps);

                                    for wj in wj_start..wj_end {
                                        let rid_j = window_ids[wj];
                                        if let Some(tag) = classify_streaming_pair_by_maf(
                                            &rows,
                                            i_has_missing,
                                            i_non_missing,
                                            i_mean_scaled,
                                            i_corr_scale,
                                            i_maf,
                                            ih,
                                            il,
                                            ia,
                                            iv,
                                            rid_j,
                                            prune_r2_thresh,
                                            eps,
                                            &word_masks,
                                        ) {
                                            prune_hit = Some((tag, wj, rid_j));
                                            break;
                                        }
                                    }
                                }
                                if let Some((tag, wj, rid_j)) = prune_hit {
                                    at_least_one_prune = true;
                                    pruned_this_round = true;
                                    if tag == 1u8 {
                                        mark_streaming_row_dropped(&mut rows, rid_i);
                                    } else {
                                        mark_streaming_row_dropped(&mut rows, rid_j);
                                        let mut next_seq = window_end_seq;
                                        for wk in (wj + 1)..wj_end {
                                            let rid_k = window_ids[wk];
                                            let Some(Some(row_k)) = rows.get(rid_k) else {
                                                continue;
                                            };
                                            if row_k.finalized || row_k.dropped {
                                                continue;
                                            }
                                            next_seq = row_k.chrom_seq;
                                            break;
                                        }
                                        if let Some(Some(row_i)) = rows.get_mut(rid_i) {
                                            if !row_i.finalized && !row_i.dropped {
                                                row_i.first_unchecked_seq =
                                                    row_i.first_unchecked_seq.max(next_seq);
                                            }
                                        }
                                    }
                                }
                                if !pruned_this_round {
                                    if let Some(Some(row_i)) = rows.get_mut(rid_i) {
                                        if !row_i.finalized && !row_i.dropped {
                                            row_i.first_unchecked_seq =
                                                row_i.first_unchecked_seq.max(window_end_seq);
                                        }
                                    }
                                }
                            }

                            if !at_least_one_prune {
                                break;
                            }
                        }
                    }

                    next_start = next_start.saturating_add(step);
                    finalize_streaming_rows_before_seq(active, &mut rows, next_start);
                }

                next_window_start_seq_by_chrom.insert(chrom.clone(), next_start);
                bp_end_scan_seq_by_chrom.insert(chrom.clone(), bp_scan);
                active.retain(|rid| {
                    rows[*rid]
                        .as_ref()
                        .map(|row| !row.finalized)
                        .unwrap_or(false)
                });
                if chrom_done {
                    finalize_all_streaming_rows(active, &mut rows);
                }
            }

            if chrom_done {
                active_by_chrom.remove(&chrom);
                next_window_start_seq_by_chrom.remove(&chrom);
                bp_end_scan_seq_by_chrom.remove(&chrom);
                chrom_pos_by_seq.remove(&chrom);
            }

            drain_finalized_streaming_rows(
                &mut rows,
                &mut next_write,
                &mut wbed,
                &mut wbim,
                &mut kept,
                &mut written,
                max_output_sites,
                &out_bed,
                &out_bim,
            )?;
            let done = row_idx.saturating_add(1);
            if done >= last_notified.saturating_add(notify_step) || done == total_snps {
                last_notified = done;
                if let Some(cb) = progress_callback.as_ref() {
                    Python::attach(|py2| -> PyResult<()> {
                        py2.check_signals()?;
                        cb.call1(py2, (done, total_snps))?;
                        Ok(())
                    })
                    .map_err(|e| e.to_string())?;
                } else {
                    Python::attach(|py2| py2.check_signals()).map_err(|e| e.to_string())?;
                }
            }
        }
    }

    let mut extra = [0u8; 1];
    let extra_n = bread
        .read(&mut extra)
        .map_err(|e| format!("{src_bed}: {e}"))?;
    if extra_n != 0 {
        return Err(format!(
            "{src_bed}: payload size mismatch, found extra bytes after {total_snps} SNP rows"
        ));
    }
    line_buf.clear();
    if bim_reader
        .read_line(&mut line_buf)
        .map_err(|e| format!("{src_bim}: {e}"))?
        != 0
    {
        return Err(format!(
            "{src_bim}: contains more rows than expected ({total_snps})"
        ));
    }

    for active in active_by_chrom.values_mut() {
        finalize_all_streaming_rows(active, &mut rows);
    }
    drain_finalized_streaming_rows(
        &mut rows,
        &mut next_write,
        &mut wbed,
        &mut wbim,
        &mut kept,
        &mut written,
        max_output_sites,
        &out_bed,
        &out_bim,
    )?;
    if next_write != rows.len() {
        return Err("streaming prune finished with unflushed rows".to_string());
    }

    wbed.flush().map_err(|e| format!("{out_bed}: {e}"))?;
    wbim.flush().map_err(|e| format!("{out_bim}: {e}"))?;
    fs::copy(&src_fam, &out_fam).map_err(|e| format!("{src_fam} -> {out_fam}: {e}"))?;
    Ok((kept, total_snps))
}

#[pyfunction]
#[pyo3(signature = (
    packed,
    n_samples,
    chrom_codes,
    positions,
    window_bp=None,
    window_variants=None,
    step_variants=1,
    r2_threshold=0.2,
    threads=0,
    founder_indices=None
))]
pub fn bed_packed_ld_prune_maf_priority<'py>(
    py: Python<'py>,
    packed: PyReadonlyArray2<'py, u8>,
    n_samples: usize,
    chrom_codes: PyReadonlyArray1<'py, i32>,
    positions: PyReadonlyArray1<'py, i64>,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    threads: usize,
    founder_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let packed_arr = packed.as_array();
    if packed_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err(
            "packed must be 2D (m, bytes_per_snp)",
        ));
    }
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("n_samples must be > 0"));
    }
    if !(r2_threshold.is_finite() && r2_threshold > 0.0 && r2_threshold <= 1.0) {
        return Err(PyRuntimeError::new_err(
            "r2_threshold must be finite and in (0, 1]",
        ));
    }
    if step_variants == 0 {
        return Err(PyRuntimeError::new_err("step_variants must be > 0"));
    }
    if window_bp.is_none() && window_variants.is_none() {
        return Err(PyRuntimeError::new_err(
            "provide one of window_bp or window_variants",
        ));
    }
    if let Some(bp) = window_bp {
        if bp <= 0 {
            return Err(PyRuntimeError::new_err("window_bp must be > 0"));
        }
    }
    if let Some(wv) = window_variants {
        if wv == 0 {
            return Err(PyRuntimeError::new_err("window_variants must be > 0"));
        }
    }

    let m = packed_arr.shape()[0];
    let bytes_per_snp = packed_arr.shape()[1];
    let expected_bps = (n_samples + 3) / 4;
    if bytes_per_snp != expected_bps {
        return Err(PyRuntimeError::new_err(format!(
            "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps} for n_samples={n_samples}"
        )));
    }
    let ld_sample_indices: Vec<usize> = if let Some(indices) = founder_indices {
        let raw: Cow<[i64]> = match crate::stats_common::array_standard_slice(&indices) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
                &indices.as_array(),
            )),
        };
        let mut parsed = Vec::with_capacity(raw.len());
        for &idx in raw.iter() {
            if idx < 0 || idx as u128 >= n_samples as u128 {
                return Err(PyRuntimeError::new_err(format!(
                    "founder sample index out of range: {idx} for n_samples={n_samples}"
                )));
            }
            parsed.push(idx as usize);
        }
        parsed
    } else {
        (0..n_samples).collect()
    };
    let chrom_vec: Cow<[i32]> = match crate::stats_common::array_standard_slice(&chrom_codes) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &chrom_codes.as_array(),
        )),
    };
    let pos_vec: Cow<[i64]> = match crate::stats_common::array_standard_slice(&positions) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &positions.as_array(),
        )),
    };
    if chrom_vec.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "chrom_codes length mismatch: got {}, expected {m}",
            chrom_vec.len()
        )));
    }
    if pos_vec.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "positions length mismatch: got {}, expected {m}",
            pos_vec.len()
        )));
    }

    let packed_flat: Cow<[u8]> = match crate::stats_common::array_standard_slice(&packed) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&packed_arr)),
    };

    let keep = py
        .detach(|| {
            bed_packed_ld_prune_keep(
                &packed_flat,
                m,
                bytes_per_snp,
                n_samples,
                &ld_sample_indices,
                &chrom_vec,
                &pos_vec,
                window_bp,
                window_variants,
                step_variants,
                r2_threshold,
                threads,
            )
        })
        .map_err(map_err_string_to_py)?;

    let out = PyArray1::<bool>::zeros(py, [m], false).into_bound();
    let out_slice = unsafe {
        out.as_slice_mut()
            .map_err(|_| PyRuntimeError::new_err("output not contiguous"))?
    };
    out_slice.copy_from_slice(&keep);
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    src_prefix,
    out_prefix,
    keep_mask,
    window_bp=None,
    window_variants=None,
    step_variants=1,
    r2_threshold=0.2,
    threads=0,
    progress_callback=None,
    chrom_progress_callback=None,
    progress_every=0,
    max_output_sites=None
))]
pub fn bed_prune_mask_to_plink_rust<'py>(
    py: Python<'py>,
    src_prefix: String,
    out_prefix: String,
    keep_mask: PyReadonlyArray1<'py, bool>,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    chrom_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    max_output_sites: Option<usize>,
) -> PyResult<(usize, usize)> {
    let src = crate::gload::normalize_plink_prefix(&src_prefix);
    let out = crate::gload::normalize_plink_prefix(&out_prefix);
    if src.is_empty() || out.is_empty() {
        return Err(PyRuntimeError::new_err(
            "src_prefix/out_prefix must not be empty",
        ));
    }
    validate_ld_prune_args(window_bp, window_variants, step_variants, r2_threshold)
        .map_err(map_err_string_to_py)?;

    let keep_slice: Cow<[bool]> = match crate::stats_common::array_standard_slice(&keep_mask) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &keep_mask.as_array(),
        )),
    };
    if keep_slice.is_empty() {
        return Err(PyRuntimeError::new_err("keep_mask is empty"));
    }

    let source_scan = scan_bim_stream_blocks(&src).map_err(map_err_string_to_py)?;
    if keep_slice.len() != source_scan.total_snps {
        return Err(PyRuntimeError::new_err(format!(
            "keep_mask length mismatch: got {}, expected {}",
            keep_slice.len(),
            source_scan.total_snps
        )));
    }
    if !source_scan.chrom_contiguous
        || (window_bp.is_some() && !source_scan.blocks.iter().all(|b| b.pos_sorted))
    {
        return Err(PyRuntimeError::new_err(
            "masked streaming prune currently requires chromosome-contiguous BIM ordering \
             and nondecreasing within-chromosome positions for bp windows",
        ));
    }
    let total_selected = keep_slice.iter().filter(|&&x| x).count();
    if total_selected == 0 {
        return Err(PyRuntimeError::new_err(
            "keep_mask removed all variants before LD prune",
        ));
    }
    if total_selected == source_scan.total_snps {
        let n_samples = crate::gfcore::read_fam(&src)
            .map_err(map_err_string_to_py)?
            .len();
        let ld_sample_indices =
            crate::gfcore::read_fam_founder_indices(&src).map_err(map_err_string_to_py)?;
        if n_samples == 0 {
            return Err(PyRuntimeError::new_err("empty PLINK input"));
        }
        return py
            .detach(|| {
                stream_prune_chrom_blocks_to_plink(
                    &src,
                    &out,
                    source_scan,
                    n_samples,
                    &ld_sample_indices,
                    window_bp,
                    window_variants,
                    step_variants,
                    r2_threshold,
                    threads,
                    progress_callback,
                    chrom_progress_callback,
                    progress_every,
                    max_output_sites,
                )
            })
            .map_err(map_err_string_to_py);
    }

    let keep_vec: Vec<bool> = keep_slice.iter().copied().collect();
    let n_samples = crate::gfcore::read_fam(&src)
        .map_err(map_err_string_to_py)?
        .len();
    let ld_sample_indices =
        crate::gfcore::read_fam_founder_indices(&src).map_err(map_err_string_to_py)?;
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("empty PLINK input"));
    }
    py.detach(|| {
        stream_prune_masked_chrom_blocks_to_plink(
            &src,
            &out,
            source_scan,
            keep_vec,
            n_samples,
            &ld_sample_indices,
            window_bp,
            window_variants,
            step_variants,
            r2_threshold,
            threads,
            progress_callback,
            chrom_progress_callback,
            progress_every,
            max_output_sites,
        )
    })
    .map_err(map_err_string_to_py)
}

#[pyfunction]
#[pyo3(signature = (
    src_prefix,
    out_prefix,
    selected_snp_indices,
    window_bp=None,
    window_variants=None,
    step_variants=1,
    r2_threshold=0.2,
    threads=0,
    progress_callback=None,
    chrom_progress_callback=None,
    progress_every=0,
    max_output_sites=None
))]
pub fn bed_prune_selected_to_plink_rust<'py>(
    py: Python<'py>,
    src_prefix: String,
    out_prefix: String,
    selected_snp_indices: PyReadonlyArray1<'py, i64>,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    chrom_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    max_output_sites: Option<usize>,
) -> PyResult<(usize, usize)> {
    let src = crate::gload::normalize_plink_prefix(&src_prefix);
    let out = crate::gload::normalize_plink_prefix(&out_prefix);
    if src.is_empty() || out.is_empty() {
        return Err(PyRuntimeError::new_err(
            "src_prefix/out_prefix must not be empty",
        ));
    }
    validate_ld_prune_args(window_bp, window_variants, step_variants, r2_threshold)
        .map_err(map_err_string_to_py)?;

    let idx_slice: Cow<[i64]> =
        match crate::stats_common::array_standard_slice(&selected_snp_indices) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
                &selected_snp_indices.as_array(),
            )),
        };
    if idx_slice.is_empty() {
        return Err(PyRuntimeError::new_err("selected_snp_indices is empty"));
    }
    let mut selected_vec = Vec::<usize>::with_capacity(idx_slice.len());
    let mut prev_idx: Option<usize> = None;
    for &idx64 in idx_slice.iter() {
        if idx64 < 0 {
            return Err(PyRuntimeError::new_err(format!(
                "selected_snp_indices must be >= 0, got {idx64}"
            )));
        }
        let idx = idx64 as usize;
        if let Some(prev) = prev_idx {
            if idx <= prev {
                return Err(PyRuntimeError::new_err(
                    "selected_snp_indices must be strictly increasing",
                ));
            }
        }
        prev_idx = Some(idx);
        selected_vec.push(idx);
    }

    let source_scan = scan_bim_stream_blocks(&src).map_err(map_err_string_to_py)?;
    if !source_scan.chrom_contiguous
        || (window_bp.is_some() && !source_scan.blocks.iter().all(|b| b.pos_sorted))
    {
        return Err(PyRuntimeError::new_err(
            "selected streaming prune currently requires chromosome-contiguous BIM ordering \
             and nondecreasing within-chromosome positions for bp windows",
        ));
    }
    let selected_scan = build_selected_bim_stream_scan(&source_scan, selected_vec.as_slice())
        .map_err(map_err_string_to_py)?;
    let n_samples = crate::gfcore::read_fam(&src)
        .map_err(map_err_string_to_py)?
        .len();
    let ld_sample_indices =
        crate::gfcore::read_fam_founder_indices(&src).map_err(map_err_string_to_py)?;
    if n_samples == 0 || selected_scan.total_snps == 0 {
        return Err(PyRuntimeError::new_err(
            "empty PLINK input or no selected SNPs",
        ));
    }

    py.detach(|| {
        stream_prune_selected_chrom_blocks_to_plink(
            &src,
            &out,
            selected_scan,
            n_samples,
            &ld_sample_indices,
            window_bp,
            window_variants,
            step_variants,
            r2_threshold,
            threads,
            progress_callback,
            chrom_progress_callback,
            progress_every,
            max_output_sites,
        )
    })
    .map_err(map_err_string_to_py)
}

#[pyfunction]
#[pyo3(signature = (
    src_prefix,
    out_prefix,
    window_bp=None,
    window_variants=None,
    step_variants=1,
    r2_threshold=0.2,
    threads=0,
    progress_callback=None,
    chrom_progress_callback=None,
    progress_every=0,
    max_output_sites=None
))]
pub fn bed_prune_to_plink_rust(
    py: Python<'_>,
    src_prefix: String,
    out_prefix: String,
    window_bp: Option<i64>,
    window_variants: Option<usize>,
    step_variants: usize,
    r2_threshold: f64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    chrom_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    max_output_sites: Option<usize>,
) -> PyResult<(usize, usize)> {
    let src = crate::gload::normalize_plink_prefix(&src_prefix);
    let out = crate::gload::normalize_plink_prefix(&out_prefix);
    if src.is_empty() || out.is_empty() {
        return Err(PyRuntimeError::new_err(
            "src_prefix/out_prefix must not be empty",
        ));
    }

    validate_ld_prune_args(window_bp, window_variants, step_variants, r2_threshold)
        .map_err(map_err_string_to_py)?;

    let bim_scan = scan_bim_stream_blocks(&src);
    let use_streaming = match &bim_scan {
        Ok(scan) => {
            if window_bp.is_some() {
                scan.chrom_pos_sorted
            } else {
                true
            }
        }
        Err(_) => false,
    };

    if use_streaming {
        return py
            .detach(|| {
                stream_prune_plink_to_plink(
                    &src,
                    &out,
                    window_bp,
                    window_variants,
                    step_variants,
                    r2_threshold,
                    threads,
                    progress_callback,
                    chrom_progress_callback,
                    progress_every,
                    max_output_sites,
                    bim_scan.ok(),
                )
            })
            .map_err(map_err_string_to_py);
    }

    let (bim_lines, chrom_codes, positions) =
        read_bim_lines_chrom_pos(&src).map_err(map_err_string_to_py)?;
    let n_snps = bim_lines.len();
    let n_samples = crate::gfcore::read_fam(&src)
        .map_err(map_err_string_to_py)?
        .len();
    if n_samples == 0 || n_snps == 0 {
        return Err(PyRuntimeError::new_err(
            "empty PLINK input (no samples or no SNPs)",
        ));
    }

    let ld_sample_indices =
        crate::gfcore::read_fam_founder_indices(&src).map_err(map_err_string_to_py)?;

    let bed_payload = read_bed_payload(&src, n_samples, n_snps).map_err(map_err_string_to_py)?;
    let bytes_per_snp = (n_samples + 3) / 4;

    let keep = py
        .detach(|| {
            bed_packed_ld_prune_keep(
                &bed_payload,
                n_snps,
                bytes_per_snp,
                n_samples,
                &ld_sample_indices,
                &chrom_codes,
                &positions,
                window_bp,
                window_variants,
                step_variants,
                r2_threshold,
                threads,
            )
        })
        .map_err(map_err_string_to_py)?;

    let (kept, total) = write_pruned_plink(
        &src,
        &out,
        &keep,
        &bed_payload,
        bytes_per_snp,
        &bim_lines,
        max_output_sites,
    )
    .map_err(map_err_string_to_py)?;
    if let Some(cb) = progress_callback.as_ref() {
        Python::attach(|py2| -> PyResult<()> {
            py2.check_signals()?;
            cb.call1(py2, (total, total))?;
            Ok(())
        })?;
    }
    Ok((kept, total))
}

const F32_NATIVE_TYPESTR: &str = if cfg!(target_endian = "big") {
    ">f4"
} else {
    "<f4"
};

/// Owns a contiguous row-major `m x m` `f32` matrix on the Rust heap and exposes it
/// zero-copy to NumPy via `__array_interface__` (compatible with `abi3-py310` and
/// avoiding `rust-numpy`'s lazy `PY_ARRAY_API` capsule initializer).
///
/// The raw writable pointer is extracted once from `Vec<f32>::as_mut_ptr()` before
/// handoff and is never re-borrowed as a Rust slice while owned by this object,
/// preserving valid mutable provenance for NumPy writes.
#[pyclass(frozen, module = "janusx")]
struct OwnedF32Matrix {
    ptr: *mut f32,
    len: usize,
    cap: usize,
    m: usize,
}

// SAFETY: `OwnedF32Matrix` exclusively owns the heap allocation from `Vec<f32>`
// and never dereferences `ptr` from Rust; Python/NumPy reads and writes through
// `__array_interface__` while keeping this object alive via `ndarray.base`.
unsafe impl Send for OwnedF32Matrix {}
unsafe impl Sync for OwnedF32Matrix {}

impl OwnedF32Matrix {
    fn from_vec(vec: Vec<f32>, m: usize) -> Self {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        Self {
            ptr: vec.as_mut_ptr(),
            len: vec.len(),
            cap: vec.capacity(),
            m,
        }
    }
}

impl Drop for OwnedF32Matrix {
    fn drop(&mut self) {
        // SAFETY: `(ptr, len, cap)` originated from a `Vec<f32>` via `ManuallyDrop`
        // and has never been reallocated or freed; `Drop` runs only after Python's
        // reference count reaches zero (all NumPy views have been released).
        unsafe {
            drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
        }
    }
}

#[pymethods]
impl OwnedF32Matrix {
    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let iface = PyDict::new(py);
        iface.set_item("shape", (self.m, self.m))?;
        iface.set_item("typestr", F32_NATIVE_TYPESTR)?;
        iface.set_item("data", (self.ptr as usize, false))?;
        iface.set_item("version", 3)?;
        Ok(iface)
    }
}

#[pyfunction]
#[pyo3(signature = (
    bfile,
    chrom_ranges,
    start_bp,
    end_bp,
    selected_chrom=None,
    selected_pos=None,
    threads=0
))]
pub fn bed_ldblock_r2_rust<'py>(
    py: Python<'py>,
    bfile: String,
    chrom_ranges: Vec<String>,
    start_bp: Vec<i64>,
    end_bp: Vec<i64>,
    selected_chrom: Option<Vec<String>>,
    selected_pos: Option<Vec<i64>>,
    threads: usize,
) -> PyResult<(Bound<'py, PyAny>, Vec<String>, Vec<i64>)> {
    py.check_signals()?;
    // Construct NumPy arrays via pure PyO3 calls instead of rust-numpy's
    // lazy PY_ARRAY_API capsule initializer so SIGINT always propagates as
    // KeyboardInterrupt instead of panicking inside rust-numpy.
    let np = py.import("numpy")?;
    let raw_source = bfile.trim();
    if raw_source.is_empty() || crate::gload::normalize_plink_prefix(raw_source).is_empty() {
        return Err(PyRuntimeError::new_err("bfile must not be empty"));
    }

    let bimrange_map =
        build_bimrange_map(&chrom_ranges, &start_bp, &end_bp).map_err(map_err_string_to_py)?;
    let selected_sites: Option<HashSet<(String, i64)>> = match (selected_chrom, selected_pos) {
        (None, None) => None,
        (Some(ch), Some(ps)) => {
            if ch.len() != ps.len() {
                return Err(PyRuntimeError::new_err(format!(
                    "selected_chrom/selected_pos length mismatch: {} vs {}",
                    ch.len(),
                    ps.len()
                )));
            }
            let mut set = HashSet::<(String, i64)>::with_capacity(ch.len());
            for i in 0..ch.len() {
                set.insert((normalize_chr_token(&ch[i]), ps[i]));
            }
            Some(set)
        }
        _ => {
            return Err(PyRuntimeError::new_err(
                "selected_chrom and selected_pos must be provided together",
            ))
        }
    };

    let (total_snps, selected_idx, selected_chr, selected_pos) =
        select_bim_indices_for_ld(raw_source, &bimrange_map, selected_sites.as_ref())
            .map_err(map_err_string_to_py)?;

    if selected_idx.is_empty() {
        py.check_signals()?;
        let out = np.call_method1("zeros", ((0usize, 0usize), "float32"))?;
        return Ok((out, Vec::new(), Vec::new()));
    }

    let n_samples = crate::gfcore::read_fam(raw_source)
        .map_err(map_err_string_to_py)?
        .len();
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err(
            "empty PLINK input (no samples in .fam/.psam)",
        ));
    }
    let bytes_per_snp = (n_samples + 3) / 4;
    let gpu_ctx = resolve_ld_gpu_context(selected_idx.len(), n_samples)?;

    let r2_vec = py
        .detach(|| -> Result<Vec<f32>, String> {
            with_selected_packed_rows(
                raw_source,
                n_samples,
                total_snps,
                &selected_idx,
                |packed_rows| {
                    ld_r2_matrix_from_packed_rows(
                        packed_rows,
                        selected_idx.len(),
                        bytes_per_snp,
                        n_samples,
                        threads,
                        gpu_ctx.as_ref(),
                    )
                },
            )
        })
        .map_err(map_err_string_to_py)?;

    py.check_signals()?;
    let m = selected_idx.len();
    let expected = m
        .checked_mul(m)
        .ok_or_else(|| PyRuntimeError::new_err("LD matrix size overflow"))?;
    if r2_vec.len() != expected {
        return Err(PyRuntimeError::new_err(format!(
            "LD matrix size mismatch: got {}, expected {}x{}",
            r2_vec.len(),
            m,
            m
        )));
    }
    let owner = Bound::new(py, OwnedF32Matrix::from_vec(r2_vec, m))?;
    let out = np.call_method1("asarray", (owner,))?;
    Ok((out, selected_chr, selected_pos))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_test_dosage_rows(rows: &[Vec<f64>]) -> Vec<u8> {
        let n_samples = rows.first().map_or(0, Vec::len);
        let bytes_per_snp = (n_samples + 3) / 4;
        let mut packed = vec![0u8; rows.len() * bytes_per_snp];
        for (row_idx, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), n_samples);
            for (sample_idx, &dosage) in row.iter().enumerate() {
                let code = match dosage {
                    0.0 => 0b00,
                    1.0 => 0b10,
                    2.0 => 0b11,
                    _ => panic!("test dosage must be 0, 1, or 2"),
                };
                packed[row_idx * bytes_per_snp + sample_idx / 4] |= code << ((sample_idx % 4) * 2);
            }
        }
        packed
    }

    fn pack_test_plink_codes(rows: &[Vec<u8>]) -> Vec<u8> {
        let n_samples = rows.first().map_or(0, Vec::len);
        let bytes_per_snp = (n_samples + 3) / 4;
        let mut packed = vec![0u8; rows.len() * bytes_per_snp];
        for (row_idx, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), n_samples);
            for (sample_idx, &code) in row.iter().enumerate() {
                assert!(matches!(code, 0b00 | 0b01 | 0b10 | 0b11));
                packed[row_idx * bytes_per_snp + sample_idx / 4] |= code << ((sample_idx % 4) * 2);
            }
        }
        packed
    }

    #[test]
    fn signed_ld_preserves_negative_correlation_and_drops_monomorphic_rows() {
        let dosage = vec![
            vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
            vec![2.0, 2.0, 1.0, 1.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ];
        let packed = pack_test_dosage_rows(&dosage);
        let (r, retained) =
            ld_corr_matrix_from_packed_rows_blas(&packed, 3, (6 + 3) / 4, 6, 1).unwrap();
        assert_eq!(retained, vec![0, 1]);
        assert_eq!(r, vec![1.0, -1.0, -1.0, 1.0]);
    }

    #[test]
    fn signed_ld_mean_imputes_missing_genotypes_and_preserves_matrix_invariants() {
        let missing_fixture =
            pack_test_plink_codes(&[vec![0b00, 0b01, 0b11, 0b11], vec![0b00, 0b00, 0b11, 0b11]]);
        let (missing_r, missing_retained) =
            ld_corr_matrix_from_packed_rows_blas(&missing_fixture, 2, 1, 4, 1).unwrap();
        assert_eq!(missing_retained, vec![0, 1]);
        assert!((missing_r[1] - 0.816_496_58).abs() < 1e-6);

        let nontrivial = pack_test_dosage_rows(&[
            vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
            vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
            vec![2.0, 1.0, 0.0, 2.0, 1.0, 0.0],
        ]);
        let (r, retained) = ld_corr_matrix_from_packed_rows_blas(&nontrivial, 3, 2, 6, 1).unwrap();
        assert_eq!(retained, vec![0, 1, 2]);
        for row in 0..3 {
            assert_eq!(r[row * 3 + row], 1.0);
            for col in 0..3 {
                assert!(r[row * 3 + col].is_finite());
                assert!((-1.0..=1.0).contains(&r[row * 3 + col]));
                assert_eq!(r[row * 3 + col], r[col * 3 + row]);
            }
        }
    }

    #[test]
    fn ld_r2_gpu_syrk_matches_cpu_blas_small_missing_and_monomorphic() {
        let Ok(ctx) = crate::bed2bit_gpu::Bed2BitGpuContext::global() else {
            return;
        };
        for &(m, n_samples) in &[(16usize, 13usize), (48usize, 67usize)] {
            let bps = (n_samples + 3) / 4;
            let mut packed = vec![0u8; m * bps];
            for r in 0..m {
                let row = &mut packed[r * bps..(r + 1) * bps];
                if r == 0 {
                    // Monomorphic all-00 row
                    row.fill(0x00);
                } else if r == 1 {
                    // All-missing 01 row
                    row.fill(0x55);
                } else {
                    for (b, slot) in row.iter_mut().enumerate() {
                        *slot = ((r * 73 + b * 37 + 19) % 251) as u8;
                    }
                }
            }
            let cpu = ld_r2_matrix_from_packed_rows_blas_cpu(&packed, m, bps, n_samples, 2)
                .expect("cpu blas r2");
            let gpu = try_ld_r2_matrix_from_packed_rows_gpu(&ctx, &packed, m, bps, n_samples, None)
                .expect("gpu syrk r2");
            assert_eq!(gpu.len(), cpu.len());
            let mut max_abs = 0.0_f32;
            for i in 0..m {
                assert_eq!(gpu[i * m + i], 1.0_f32, "diag mismatch at {i}");
                for j in 0..m {
                    let g = gpu[i * m + j];
                    let c = cpu[i * m + j];
                    assert!(g.is_finite() && (0.0..=1.0).contains(&g));
                    assert_eq!(g, gpu[j * m + i], "symmetry mismatch ({i},{j})");
                    if (i == 0 || i == 1 || j == 0 || j == 1) && i != j {
                        assert_eq!(g, 0.0_f32, "monomorphic/missing off-diag ({i},{j})={g}");
                    }
                    let d = (g - c).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                }
            }
            assert!(
                max_abs < 1e-4,
                "GPU vs CPU LD r2 mismatch (m={m}, n={n_samples}): max_abs={max_abs:.3e}"
            );
        }
    }

    #[test]
    fn ld_r2_gpu_syrk_matches_cpu_blas_tiled_large_m() {
        let Ok(ctx) = crate::bed2bit_gpu::Bed2BitGpuContext::global() else {
            return;
        };
        // m >= 512 exercises Metal's 4x4 lower-triangle tiling path.
        let m = 540usize;
        let n_samples = 123usize;
        let bps = (n_samples + 3) / 4;
        let mut packed = vec![0u8; m * bps];
        for r in 0..m {
            let row = &mut packed[r * bps..(r + 1) * bps];
            for (b, slot) in row.iter_mut().enumerate() {
                *slot = ((r * 97 + b * 41 + 11) % 253) as u8;
            }
        }
        let cpu = ld_r2_matrix_from_packed_rows_blas_cpu(&packed, m, bps, n_samples, 2)
            .expect("cpu blas r2");
        let gpu = try_ld_r2_matrix_from_packed_rows_gpu(&ctx, &packed, m, bps, n_samples, None)
            .expect("gpu syrk r2");
        let mut max_abs = 0.0_f32;
        for i in 0..m {
            assert_eq!(gpu[i * m + i], 1.0_f32);
            for j in 0..=i {
                let g = gpu[i * m + j];
                assert_eq!(g, gpu[j * m + i]);
                let d = (g - cpu[i * m + j]).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
        }
        assert!(
            max_abs < 1e-4,
            "GPU vs CPU tiled LD r2 mismatch (m={m}, n={n_samples}): max_abs={max_abs:.3e}"
        );
    }

    #[test]
    fn ld_r2_gpu_syrk_matches_cpu_blas_multi_slab_large_n() {
        let Ok(ctx) = crate::bed2bit_gpu::Bed2BitGpuContext::global() else {
            return;
        };
        // m * n * 4 = 1024 * 33001 * 4 ≈ 135.2 MiB > 128 MiB -> exercises multi-slab sample tiling
        // with non-4-multiple n_samples (tail bits in final byte).
        let m = 1024usize;
        let n_samples = 33_001usize;
        let bps = (n_samples + 3) / 4;
        let mut packed = vec![0u8; m * bps];
        for r in 0..m {
            let row = &mut packed[r * bps..(r + 1) * bps];
            for (b, slot) in row.iter_mut().enumerate() {
                *slot = ((r.wrapping_mul(131) ^ b.wrapping_mul(53) ^ 0xA5) & 0xFF) as u8;
            }
        }
        let cpu = ld_r2_matrix_from_packed_rows_blas_cpu(&packed, m, bps, n_samples, 4)
            .expect("cpu blas r2");
        let gpu = try_ld_r2_matrix_from_packed_rows_gpu(&ctx, &packed, m, bps, n_samples, None)
            .expect("gpu syrk r2");
        let mut max_abs = 0.0_f32;
        for i in 0..m {
            assert_eq!(gpu[i * m + i], 1.0_f32);
            for j in 0..=i {
                let g = gpu[i * m + j];
                assert_eq!(g, gpu[j * m + i]);
                let d = (g - cpu[i * m + j]).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
        }
        assert!(
            max_abs < 1e-4,
            "GPU vs CPU multi-slab LD r2 mismatch (m={m}, n={n_samples}): max_abs={max_abs:.3e}"
        );
    }

    #[test]
    fn pgen_ldblock_selection_and_r2_matches_bed() {
        let dir = std::env::temp_dir().join(format!(
            "janusx_ld_pgen_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let samples: Vec<String> = (0..8).map(|i| format!("S{i}")).collect();
        let n_samples = samples.len();
        let bps = (n_samples + 3) / 4;
        let rows = vec![
            vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 1.0],
            vec![2.0, 2.0, 1.0, 1.0, 0.0, 0.0, 2.0, 1.0],
            vec![0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        ];
        let bed_packed = pack_test_dosage_rows(&rows);
        let bed_prefix = dir.join("panel_bed");
        {
            let mut bed = File::create(format!("{}.bed", bed_prefix.display())).expect("bed");
            bed.write_all(&[0x6C, 0x1B, 0x01]).expect("bed hdr");
            bed.write_all(&bed_packed).expect("bed body");
            let mut bim = File::create(format!("{}.bim", bed_prefix.display())).expect("bim");
            writeln!(bim, "1\trs1\t0\t100\tA\tG").unwrap();
            writeln!(bim, "1\trs2\t0\t250\tC\tT").unwrap();
            writeln!(bim, "2\trs3\t0\t500\tG\tA").unwrap();
            let mut fam = File::create(format!("{}.fam", bed_prefix.display())).expect("fam");
            for s in &samples {
                writeln!(fam, "{s}\t{s}\t0\t0\t0\t-9").unwrap();
            }
        }

        let pgen_prefix = dir.join("panel_pgen");
        {
            let mut writer = crate::pgen_writer::PgenWriter::create_overwrite_with_options(
                &pgen_prefix,
                &samples,
                true,
            )
            .expect("create compressed pgen");
            let meta = [
                ("1", 100u64, "rs1", "G", "A"),
                ("1", 250u64, "rs2", "T", "C"),
                ("2", 500u64, "rs3", "A", "G"),
            ];
            for (row_idx, (chrom, pos, id, r_allele, a_allele)) in meta.iter().enumerate() {
                let mut hardcalls = vec![-1i8; n_samples];
                for (si, &dos) in rows[row_idx].iter().enumerate() {
                    hardcalls[si] = match dos as i32 {
                        0 => 0i8,
                        1 => 1i8,
                        2 => 2i8,
                        _ => -1i8,
                    };
                }
                writer
                    .write_hardcall_row(chrom, *pos, id, r_allele, a_allele, &hardcalls)
                    .expect("write pgen variant");
            }
            writer.finish().expect("finish pgen");
        }

        let bimrange_map =
            build_bimrange_map(&["1".to_string()], &[50], &[300]).expect("bimrange");
        let bed_src = bed_prefix.to_string_lossy().to_string();
        let pgen_src = format!("{}.pgen", pgen_prefix.display());

        let (bed_total, bed_idx, bed_chr, bed_pos) =
            select_bim_indices_for_ld(&bed_src, &bimrange_map, None).expect("bed select");
        let (pgen_total, pgen_idx, pgen_chr, pgen_pos) =
            select_bim_indices_for_ld(&pgen_src, &bimrange_map, None).expect("pgen select");
        assert_eq!(bed_total, 3);
        assert_eq!(pgen_total, 3);
        assert_eq!(bed_idx, vec![0, 1]);
        assert_eq!(pgen_idx, bed_idx);
        assert_eq!(pgen_chr, bed_chr);
        assert_eq!(pgen_pos, bed_pos);

        let bed_r2 = with_selected_packed_rows(
            &bed_src,
            n_samples,
            bed_total,
            &bed_idx,
            |bed_rows| {
                ld_r2_matrix_from_packed_rows(bed_rows, bed_idx.len(), bps, n_samples, 1, None)
            },
        )
        .expect("bed r2");
        let pgen_r2 = with_selected_packed_rows(
            &pgen_src,
            n_samples,
            pgen_total,
            &pgen_idx,
            |pgen_rows| {
                ld_r2_matrix_from_packed_rows(pgen_rows, pgen_idx.len(), bps, n_samples, 1, None)
            },
        )
        .expect("pgen r2");
        assert_eq!(bed_r2.len(), pgen_r2.len());
        for (a, b) in bed_r2.iter().zip(pgen_r2.iter()) {
            assert!((a - b).abs() < 1e-6, "BED vs PGEN LD mismatch: {a} vs {b}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pgen_scan_selected_snp_indices_matches_bim() {
        let dir = std::env::temp_dir().join(format!(
            "janusx_ld_scan_pvar_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let bed_prefix = dir.join("panel_bed").to_string_lossy().to_string();
        let pgen_prefix = dir.join("panel_pgen").to_string_lossy().to_string();

        fs::write(
            format!("{bed_prefix}.bim"),
            "1\ts1\t0\t100\tG\tA\n1\ts2\t0\t200\tAT\tA\n1\ts3\t0\t350\tT\tC\n2\ts4\t0\t150\tC\tG\n",
        )
        .expect("write bim");
        fs::write(
            format!("{pgen_prefix}.pvar"),
            "##fileformat=PVAR\n#CHROM\tPOS\tID\tREF\tALT\n1\t100\ts1\tA\tG\n1\t200\ts2\tA\tAT\n1\t350\ts3\tC\tT\n2\t150\ts4\tG\tC\n",
        )
        .expect("write pvar");
        fs::write(format!("{pgen_prefix}.pgen"), b"").expect("write dummy pgen");
        fs::write(format!("{pgen_prefix}.psam"), "#FID\tIID\nF1\tS1\n").expect("write psam");

        let chr_keys = vec!["chr1".to_string()];
        let bed_idx = scan_selected_snp_indices_from_bim(
            &bed_prefix,
            None,
            None,
            Some(&chr_keys),
            Some(100),
            Some(400),
            None,
            true,
        )
        .expect("bim scan");
        let pgen_idx = scan_selected_snp_indices_from_bim(
            &format!("{pgen_prefix}.pgen"),
            None,
            None,
            Some(&chr_keys),
            Some(100),
            Some(400),
            None,
            true,
        )
        .expect("pvar scan");
        assert_eq!(bed_idx, vec![0, 2]);
        assert_eq!(pgen_idx, bed_idx);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn postgwas_ld_uses_unified_reader_and_resident_snapshot() {
        pyo3::Python::initialize();
        let mut resident_guard = crate::gload::lock_resident_test();
        let dir = std::env::temp_dir().join(format!(
            "janusx_ld_unified_resident_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");

        let bed_prefix = dir.join("ld_bed").to_string_lossy().to_string();
        let bed_path = format!("{bed_prefix}.bed");
        let bim_path = format!("{bed_prefix}.bim");
        let fam_path = format!("{bed_prefix}.fam");
        // 4 samples, 3 SNPs (including > i32::MAX coordinates): 0x38, 0x2F, 0xE0
        fs::write(&bed_path, [0x6c, 0x1b, 0x01, 0x38, 0x2F, 0xE0]).expect("write bed");
        fs::write(
            &bim_path,
            "1\trs1\t0\t100\tA\tG\n1\trs2\t0\t2500000000\tC\tT\n1\trs3\t0\t3000000000\tG\tA\n",
        )
        .expect("write bim");
        fs::write(
            &fam_path,
            "F1\tS1\t0\t0\t0\t-9\nF2\tS2\t0\t0\t0\t-9\nF3\tS3\t0\t0\t0\t-9\nF4\tS4\t0\t0\t0\t-9\n",
        )
        .expect("write fam");

        let pgen_prefix = dir.join("ld_pgen").to_string_lossy().to_string();
        let pgen_path = format!("{pgen_prefix}.pgen");
        let pvar_path = format!("{pgen_prefix}.pvar");
        let n_snps = 3usize;
        let n_samples = 4usize;
        let bps = n_samples.div_ceil(4);
        let mut meta = vec![0u8; n_snps.div_ceil(2)];
        meta.resize(n_snps.div_ceil(2) + n_snps, bps as u8);
        let data_offset = (12 + 8 + meta.len()) as u64;
        let mut pgen = Vec::new();
        pgen.extend_from_slice(&[0x6C, 0x1B, 0x10]);
        pgen.extend_from_slice(&(n_snps as u32).to_le_bytes());
        pgen.extend_from_slice(&(n_samples as u32).to_le_bytes());
        pgen.push(0);
        pgen.extend_from_slice(&data_offset.to_le_bytes());
        pgen.extend_from_slice(&meta);
        pgen.push(0u8 | (1u8 << 2) | (2u8 << 4) | (0u8 << 6));
        pgen.push(2u8 | (2u8 << 2) | (1u8 << 4) | (0u8 << 6));
        pgen.push(0u8 | (0u8 << 2) | (1u8 << 4) | (2u8 << 6));
        fs::write(&pgen_path, &pgen).expect("write pgen");
        fs::write(
            &pvar_path,
            "##fileformat=PVAR\n#CHROM\tPOS\tID\tREF\tALT\n1\t100\trs1\tA\tG\n1\t2500000000\trs2\tC\tT\n1\t3000000000\trs3\tG\tA\n",
        )
        .expect("write pvar");
        fs::write(
            format!("{pgen_prefix}.psam"),
            "#FID\tIID\nF1\tS1\nF2\tS2\nF3\tS3\nF4\tS4\n",
        )
        .expect("write psam");

        let bimrange_map =
            build_bimrange_map(&["chr1".to_string()], &[100], &[3_000_000_000]).expect("bimrange");
        let mut sel = HashSet::new();
        sel.insert(("1".to_string(), 100));
        sel.insert(("1".to_string(), 3_000_000_000));

        let (tot_bed, idx_bed, chr_bed, pos_bed) =
            select_bim_indices_for_ld(&bed_prefix, &bimrange_map, Some(&sel)).expect("bed idx");
        let (tot_pgen, idx_pgen, chr_pgen, pos_pgen) =
            select_bim_indices_for_ld(&pgen_path, &bimrange_map, Some(&sel)).expect("pgen idx");
        assert_eq!(
            (tot_bed, &idx_bed, &chr_bed, &pos_bed),
            (3, &vec![0, 2], &vec!["1".to_string(), "1".to_string()], &vec![100, 3_000_000_000])
        );
        assert_eq!((tot_pgen, &idx_pgen, &chr_pgen, &pos_pgen), (tot_bed, &idx_bed, &chr_bed, &pos_bed));

        let rows_bed = with_selected_packed_rows(&bed_prefix, 4, tot_bed, &idx_bed, |s| Ok(s.to_vec()))
            .expect("bed rows");
        let rows_pgen = with_selected_packed_rows(&pgen_path, 4, tot_pgen, &idx_pgen, |s| Ok(s.to_vec()))
            .expect("pgen rows");
        assert_eq!(rows_bed, vec![0x38, 0xE0]);
        assert_eq!(rows_pgen, rows_bed);

        // Preload BED as resident (-pg), corrupt on-disk .bed/.bim, and verify
        // both contiguous zero-copy and sparse LD reads come from the resident snapshot.
        let (entry_bed, token_bed) =
            crate::gload::load_resident_packed_bed(&bed_prefix, 1).expect("load resident bed");
        resident_guard.register_token(token_bed);
        let resident_ptr = entry_bed.packed_bed_bytes().expect("resident bytes").as_ptr();
        fs::write(&bed_path, b"CORRUPT_BED").expect("corrupt bed");
        fs::write(&bim_path, b"CORRUPT_BIM").expect("corrupt bim");
        let (tot_res, idx_res, _, _) =
            select_bim_indices_for_ld(&bed_prefix, &bimrange_map, Some(&sel)).expect("res idx");
        let rows_res = with_selected_packed_rows(&bed_prefix, 4, tot_res, &idx_res, |s| Ok(s.to_vec()))
            .expect("res sparse rows");
        assert_eq!(rows_res, rows_bed);
        // Contiguous selection must borrow directly from resident_ptr (zero-copy).
        let borrowed_ptr = with_selected_packed_rows(&bed_prefix, 4, tot_res, &[0, 1], |s| {
            assert_eq!(s, &[0x38, 0x2F]);
            Ok(s.as_ptr())
        })
        .expect("res contiguous zero-copy");
        assert_eq!(borrowed_ptr, resident_ptr);
        drop(entry_bed);
        crate::gload::clear_resident_packed_bed(Some(token_bed));

        // Preload compressed PGEN as resident (-pg), corrupt on-disk .pgen/.pvar,
        // and verify LD still reads from the in-memory compressed PGEN snapshot.
        let (entry_pgen, token_pgen) =
            crate::gload::load_resident_packed_bed(&pgen_path, 1).expect("load resident pgen");
        resident_guard.register_token(token_pgen);
        assert!(entry_pgen.open_pgen_reader().expect("resident pgen").is_some());
        fs::write(&pgen_path, b"CORRUPT_PGEN").expect("corrupt pgen");
        fs::write(&pvar_path, b"CORRUPT_PVAR").expect("corrupt pvar");
        let (tot_res_pgen, idx_res_pgen, _, _) =
            select_bim_indices_for_ld(&pgen_path, &bimrange_map, Some(&sel)).expect("res pgen idx");
        let rows_res_pgen =
            with_selected_packed_rows(&pgen_path, 4, tot_res_pgen, &idx_res_pgen, |s| Ok(s.to_vec()))
                .expect("res pgen rows");
        assert_eq!(rows_res_pgen, rows_bed);
        drop(entry_pgen);
        crate::gload::clear_resident_packed_bed(Some(token_pgen));

        // Invalid POS must error strictly on both .bim and .pvar (never silently parse as 0).
        let bad_bim_prefix = dir.join("bad_bim").to_string_lossy().to_string();
        fs::write(format!("{bad_bim_prefix}.bim"), "1\trs1\t0\tBAD_POS\tA\tG\n").expect("bad bim");
        assert!(select_bim_indices_for_ld(&bad_bim_prefix, &bimrange_map, None).is_err());

        let bad_pvar_prefix = dir.join("bad_pvar").to_string_lossy().to_string();
        fs::write(
            format!("{bad_pvar_prefix}.pvar"),
            "##fileformat=PVAR\n#CHROM\tPOS\tID\tREF\tALT\n1\tBAD_POS\trs1\tA\tG\n",
        )
        .expect("bad pvar");
        fs::write(format!("{bad_pvar_prefix}.pgen"), b"").expect("dummy pgen");
        assert!(select_bim_indices_for_ld(&format!("{bad_pvar_prefix}.pgen"), &bimrange_map, None).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
