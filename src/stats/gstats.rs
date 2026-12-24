use numpy::ndarray::Array1;
use numpy::PyArray1;
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use pyo3::Bound;
use pyo3::BoundObject;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

use crate::bedmath::{packed_byte_lut, packed_pair_lut};
use crate::gfcore;
use crate::gfreader::{
    count_packed_row_counts as count_packed_row_counts_simd,
    count_packed_row_counts_selected_with_excluded, SampleSubsetPlan,
};
use crate::gload::PackedBedSourceReader;
use crate::math_ld::{
    build_bitplanes_u64, compute_packed_row_stats, dot_nomiss_pair_bitplanes,
    dot_nomiss_pair_from_packed, r2_pairwise_complete_bitplanes, r2_pairwise_complete_from_packed,
    PackedRowStats,
};
use crate::stats_common::{get_cached_pool, map_err_string_to_py};

const LDSC_BITPLANE_MAX_MB_DEFAULT: u64 = 1024;

#[derive(Clone, Copy, Debug)]
enum LdscWindow {
    Variants(usize),
    Bp(i64),
    Cm(f64),
}

#[derive(Clone, Copy, Debug, Default)]
struct GstatsRequest {
    site_maf: bool,
    site_miss: bool,
    site_het: bool,
    individual_miss: bool,
    individual_het: bool,
}

impl GstatsRequest {
    #[inline]
    fn needs_site(self) -> bool {
        self.site_maf || self.site_miss || self.site_het
    }

    #[inline]
    fn needs_individual(self) -> bool {
        self.individual_miss || self.individual_het
    }
}

struct GstatsCombinedOutput {
    site_maf: Option<Vec<f32>>,
    site_miss: Option<Vec<f32>>,
    site_het: Option<Vec<f32>>,
    individual_miss: Option<Vec<f32>>,
    individual_het: Option<Vec<f32>>,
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
fn packed_site_rates(
    n_samples: usize,
    missing: usize,
    het_count: usize,
    hom_alt: usize,
) -> (f32, f32, f32) {
    let non_missing = n_samples.saturating_sub(missing);
    let miss_rate = (missing as f32) / (n_samples as f32);
    if non_missing == 0 {
        return (0.0_f32, miss_rate, 0.0_f32);
    }
    let alt_sum = het_count.saturating_add(hom_alt.saturating_mul(2));
    let p_alt = (alt_sum as f32) / (2.0_f32 * non_missing as f32);
    (
        p_alt.min(1.0_f32 - p_alt),
        miss_rate,
        (het_count as f32) / (non_missing as f32),
    )
}

#[inline]
fn accumulate_individual_row_counts(
    row: &[u8],
    code4_lut: &[[u8; 4]; 256],
    full_bytes: usize,
    rem: usize,
    miss_ct: &mut [u64],
    nonmiss_ct: &mut [u64],
    het_ct: &mut [u64],
) {
    let mut sample_idx = 0usize;
    for &b in row.iter().take(full_bytes) {
        let codes = &code4_lut[b as usize];
        for &code in codes.iter() {
            match code {
                0b01 => miss_ct[sample_idx] += 1,
                0b10 => {
                    nonmiss_ct[sample_idx] += 1;
                    het_ct[sample_idx] += 1;
                }
                0b00 | 0b11 => nonmiss_ct[sample_idx] += 1,
                _ => {}
            }
            sample_idx += 1;
        }
    }
    if rem > 0 {
        let codes = &code4_lut[row[full_bytes] as usize];
        for &code in codes.iter().take(rem) {
            match code {
                0b01 => miss_ct[sample_idx] += 1,
                0b10 => {
                    nonmiss_ct[sample_idx] += 1;
                    het_ct[sample_idx] += 1;
                }
                0b00 | 0b11 => nonmiss_ct[sample_idx] += 1,
                _ => {}
            }
            sample_idx += 1;
        }
    }
}

fn finalize_individual_rates(
    miss_ct: Vec<u64>,
    nonmiss_ct: Vec<u64>,
    het_ct: Vec<u64>,
    n_snps: usize,
    request: GstatsRequest,
) -> (Option<Vec<f32>>, Option<Vec<f32>>) {
    let mut miss_rate = request
        .individual_miss
        .then(|| vec![0.0_f32; miss_ct.len()]);
    let mut het_rate = request.individual_het.then(|| vec![0.0_f32; miss_ct.len()]);
    let n_snps_f = n_snps as f32;
    for i in 0..miss_ct.len() {
        if let Some(dst) = miss_rate.as_mut() {
            dst[i] = (miss_ct[i] as f32) / n_snps_f;
        }
        if let Some(dst) = het_rate.as_mut() {
            if nonmiss_ct[i] > 0 {
                dst[i] = (het_ct[i] as f32) / (nonmiss_ct[i] as f32);
            }
        }
    }
    (miss_rate, het_rate)
}

fn compute_site_stats_unified_from_prefix(
    prefix: &str,
    threads: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, usize, usize), String> {
    let bed_prefix = crate::gload::canonicalize_plink_source(prefix);
    let n_samples_full = gfcore::read_fam(&bed_prefix)?.len();
    if n_samples_full == 0 {
        return Err("no samples found in PLINK input".to_string());
    }
    let mut reader = PackedBedSourceReader::open(&bed_prefix, n_samples_full)?;
    let n_markers_total = reader.n_snps();
    if n_markers_total == 0 {
        return Err(format!("{bed_prefix}: no variant rows found"));
    }
    let bytes_per_snp = reader.bytes_per_snp();
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    if let Some(res) = reader.resident_packed_bed() {
        if let Some(packed_src) = res.packed_bed_bytes() {
            let mut maf = vec![0.0_f32; n_markers_total];
            let mut miss = vec![0.0_f32; n_markers_total];
            let mut het = vec![0.0_f32; n_markers_total];
            let mut run = || {
                maf.par_iter_mut()
                    .zip(miss.par_iter_mut())
                    .zip(het.par_iter_mut())
                    .zip(packed_src.par_chunks_exact(bytes_per_snp))
                    .for_each(|(((maf_dst, miss_dst), het_dst), row)| {
                        let (missing, het_count, hom_alt) =
                            count_packed_row_counts_simd(row, n_samples_full);
                        (*maf_dst, *miss_dst, *het_dst) =
                            packed_site_rates(n_samples_full, missing, het_count, hom_alt);
                    });
            };
            if let Some(ref tp) = pool {
                tp.install(run);
            } else {
                run();
            }
            return Ok((maf, miss, het, n_samples_full, n_markers_total));
        }
    }
    let block_rows = ((16usize * 1024 * 1024) / bytes_per_snp.max(1))
        .clamp(1, 65_536)
        .min(n_markers_total.max(1));
    let mut packed_block = vec![0u8; block_rows.saturating_mul(bytes_per_snp)];
    let mut maf = vec![0.0_f32; n_markers_total];
    let mut miss = vec![0.0_f32; n_markers_total];
    let mut het = vec![0.0_f32; n_markers_total];

    for row_start in (0..n_markers_total).step_by(block_rows) {
        let rows_here = block_rows.min(n_markers_total - row_start);
        let byte_len = rows_here.saturating_mul(bytes_per_snp);
        let got = reader.read_source_block(row_start, rows_here, &mut packed_block[..byte_len])?;
        if got != rows_here {
            return Err(format!(
                "{bed_prefix}.bed: source block length mismatch at row {row_start}: got {got}, expected {rows_here}"
            ));
        }
        let rows = row_start..row_start + rows_here;
        let mut run = || {
            maf[rows.clone()]
                .par_iter_mut()
                .zip(miss[rows.clone()].par_iter_mut())
                .zip(het[rows.clone()].par_iter_mut())
                .zip(packed_block[..byte_len].par_chunks_exact(bytes_per_snp))
                .for_each(|(((maf_dst, miss_dst), het_dst), row)| {
                    let (missing, het_count, hom_alt) =
                        count_packed_row_counts_simd(row, n_samples_full);
                    (*maf_dst, *miss_dst, *het_dst) =
                        packed_site_rates(n_samples_full, missing, het_count, hom_alt);
                });
        };
        if let Some(ref tp) = pool {
            tp.install(run);
        } else {
            run();
        }
    }
    Ok((maf, miss, het, n_samples_full, n_markers_total))
}

fn compute_joint_site_only_from_prefix(
    prefix: &str,
    request: GstatsRequest,
    threads: usize,
) -> Result<(GstatsCombinedOutput, usize, usize), String> {
    let (maf, miss, het, n_samples_full, n_markers_total) =
        compute_site_stats_unified_from_prefix(prefix, threads)?;
    Ok((
        GstatsCombinedOutput {
            site_maf: request.site_maf.then_some(maf),
            site_miss: request.site_miss.then_some(miss),
            site_het: request.site_het.then_some(het),
            individual_miss: None,
            individual_het: None,
        },
        n_samples_full,
        n_markers_total,
    ))
}

fn compute_individual_counts_core(
    packed_src: &[u8],
    n_samples_full: usize,
    n_snps: usize,
    bytes_per_snp: usize,
    sample_indices: Option<&[usize]>,
    threads: usize,
) -> Result<(Vec<u64>, Vec<u64>, Vec<u64>), String> {
    let n_output_samples = sample_indices.map_or(n_samples_full, <[usize]>::len);
    if n_snps == 0 {
        return Ok((
            vec![0u64; n_output_samples],
            vec![0u64; n_output_samples],
            vec![0u64; n_output_samples],
        ));
    }
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let code4_lut = &packed_byte_lut().code4;
    let full_bytes = n_samples_full / 4;
    let rem = n_samples_full % 4;
    let block_rows = 2048usize;
    let n_blocks = n_snps.div_ceil(block_rows);

    let run = || {
        let actual_threads = rayon::current_num_threads().max(1);
        let n_parts = n_blocks.min(actual_threads).max(1);
        let part_rows = n_snps.div_ceil(n_parts);
        let mut ranges = Vec::with_capacity(n_parts);
        let mut row_start = 0usize;
        while row_start < n_snps {
            let row_end = (row_start + part_rows).min(n_snps);
            ranges.push((row_start, row_end));
            row_start = row_end;
        }
        ranges
            .into_par_iter()
            .map(|(row_start, row_end)| {
                let mut miss_ct = vec![0u64; n_output_samples];
                let mut nonmiss_ct = vec![0u64; n_output_samples];
                let mut het_ct = vec![0u64; n_output_samples];
                for row_idx in row_start..row_end {
                    let row = &packed_src[row_idx * bytes_per_snp..(row_idx + 1) * bytes_per_snp];
                    if let Some(indices) = sample_indices {
                        accumulate_individual_row_counts_selected(
                            row,
                            indices,
                            &mut miss_ct,
                            &mut nonmiss_ct,
                            &mut het_ct,
                        );
                    } else {
                        accumulate_individual_row_counts(
                            row,
                            code4_lut,
                            full_bytes,
                            rem,
                            &mut miss_ct,
                            &mut nonmiss_ct,
                            &mut het_ct,
                        );
                    }
                }
                (miss_ct, nonmiss_ct, het_ct)
            })
            .reduce_with(|mut left, right| {
                let (ref mut miss_l, ref mut nonmiss_l, ref mut het_l) = left;
                let (miss_r, nonmiss_r, het_r) = right;
                for i in 0..n_output_samples {
                    miss_l[i] += miss_r[i];
                    nonmiss_l[i] += nonmiss_r[i];
                    het_l[i] += het_r[i];
                }
                left
            })
            .unwrap()
    };

    let (miss_ct, nonmiss_ct, het_ct) = if let Some(tp) = &pool {
        tp.install(run)
    } else {
        run()
    };

    Ok((miss_ct, nonmiss_ct, het_ct))
}

fn compute_joint_stats_core(
    packed_src: &[u8],
    n_samples: usize,
    n_snps: usize,
    bytes_per_snp: usize,
    request: GstatsRequest,
    threads: usize,
) -> Result<GstatsCombinedOutput, String> {
    let needs_ind = request.needs_individual();
    let mut site_maf = request.site_maf.then(|| vec![0.0_f32; n_snps]);
    let mut site_miss = request.site_miss.then(|| vec![0.0_f32; n_snps]);
    let mut site_het = request.site_het.then(|| vec![0.0_f32; n_snps]);
    if n_snps == 0 {
        return Ok(GstatsCombinedOutput {
            site_maf,
            site_miss,
            site_het,
            individual_miss: request.individual_miss.then(|| vec![0.0_f32; n_samples]),
            individual_het: request.individual_het.then(|| vec![0.0_f32; n_samples]),
        });
    }
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let code4_lut = &packed_byte_lut().code4;
    let full_bytes = n_samples / 4;
    let rem = n_samples % 4;
    let block_rows = 2048usize;
    let n_blocks = n_snps.div_ceil(block_rows);

    let mut run = || -> Option<(Vec<u64>, Vec<u64>, Vec<u64>)> {
        let chunk_rows = if needs_ind {
            let actual_threads = rayon::current_num_threads().max(1);
            let n_parts = n_blocks.min(actual_threads).max(1);
            n_snps.div_ceil(n_parts)
        } else {
            block_rows
        };
        let mut maf_iter = site_maf.as_deref_mut().map(|v| v.chunks_mut(chunk_rows));
        let mut miss_iter = site_miss.as_deref_mut().map(|v| v.chunks_mut(chunk_rows));
        let mut het_iter = site_het.as_deref_mut().map(|v| v.chunks_mut(chunk_rows));
        let mut part_slices = Vec::with_capacity(n_snps.div_ceil(chunk_rows));
        let mut row_start = 0usize;
        while row_start < n_snps {
            let row_end = (row_start + chunk_rows).min(n_snps);
            part_slices.push((
                row_start,
                row_end,
                maf_iter.as_mut().and_then(Iterator::next),
                miss_iter.as_mut().and_then(Iterator::next),
                het_iter.as_mut().and_then(Iterator::next),
            ));
            row_start = row_end;
        }

        if needs_ind {
            part_slices
                .into_par_iter()
                .map(
                    |(row_start, row_end, mut maf_dst, mut miss_dst, mut het_dst)| {
                        let mut miss_ct = vec![0u64; n_samples];
                        let mut nonmiss_ct = vec![0u64; n_samples];
                        let mut het_ct = vec![0u64; n_samples];
                        for (local_row, row_idx) in (row_start..row_end).enumerate() {
                            let row =
                                &packed_src[row_idx * bytes_per_snp..(row_idx + 1) * bytes_per_snp];
                            if request.needs_site() {
                                let (missing, het_count, hom_alt) =
                                    count_packed_row_counts_simd(row, n_samples);
                                let (maf_v, miss_v, het_v) =
                                    packed_site_rates(n_samples, missing, het_count, hom_alt);
                                if let Some(dst) = maf_dst.as_deref_mut() {
                                    dst[local_row] = maf_v;
                                }
                                if let Some(dst) = miss_dst.as_deref_mut() {
                                    dst[local_row] = miss_v;
                                }
                                if let Some(dst) = het_dst.as_deref_mut() {
                                    dst[local_row] = het_v;
                                }
                            }
                            accumulate_individual_row_counts(
                                row,
                                code4_lut,
                                full_bytes,
                                rem,
                                &mut miss_ct,
                                &mut nonmiss_ct,
                                &mut het_ct,
                            );
                        }
                        (miss_ct, nonmiss_ct, het_ct)
                    },
                )
                .reduce_with(|mut left, right| {
                    for i in 0..n_samples {
                        left.0[i] += right.0[i];
                        left.1[i] += right.1[i];
                        left.2[i] += right.2[i];
                    }
                    left
                })
        } else {
            part_slices.into_par_iter().for_each(
                |(row_start, row_end, mut maf_dst, mut miss_dst, mut het_dst)| {
                    if !request.needs_site() {
                        return;
                    }
                    for (local_row, row_idx) in (row_start..row_end).enumerate() {
                        let row =
                            &packed_src[row_idx * bytes_per_snp..(row_idx + 1) * bytes_per_snp];
                        let (missing, het_count, hom_alt) =
                            count_packed_row_counts_simd(row, n_samples);
                        let (maf_v, miss_v, het_v) =
                            packed_site_rates(n_samples, missing, het_count, hom_alt);
                        if let Some(dst) = maf_dst.as_deref_mut() {
                            dst[local_row] = maf_v;
                        }
                        if let Some(dst) = miss_dst.as_deref_mut() {
                            dst[local_row] = miss_v;
                        }
                        if let Some(dst) = het_dst.as_deref_mut() {
                            dst[local_row] = het_v;
                        }
                    }
                },
            );
            None
        }
    };

    let ind_totals = if let Some(tp) = &pool {
        tp.install(&mut run)
    } else {
        run()
    };

    let (individual_miss, individual_het) = match ind_totals {
        Some((total_miss_ct, total_nonmiss_ct, total_het_ct)) => finalize_individual_rates(
            total_miss_ct,
            total_nonmiss_ct,
            total_het_ct,
            n_snps,
            request,
        ),
        None => (None, None),
    };

    Ok(GstatsCombinedOutput {
        site_maf,
        site_miss,
        site_het,
        individual_miss,
        individual_het,
    })
}

fn validate_selection_indices<'a>(
    indices: Option<&'a [usize]>,
    upper_bound: usize,
    label: &str,
) -> Result<Option<&'a [usize]>, String> {
    let Some(indices) = indices else {
        return Ok(None);
    };
    if indices.is_empty() {
        return Err(format!("{label}_indices must not be empty"));
    }
    let mut previous = None;
    for &index in indices {
        if index >= upper_bound {
            return Err(format!(
                "{label}_indices contains out-of-range index {index} (size={upper_bound})"
            ));
        }
        if previous.is_some_and(|value| index <= value) {
            return Err(format!(
                "{label}_indices must be strictly increasing and unique"
            ));
        }
        previous = Some(index);
    }
    Ok(Some(indices))
}

#[inline]
fn accumulate_individual_row_counts_selected(
    row: &[u8],
    sample_indices: &[usize],
    miss_ct: &mut [u64],
    nonmiss_ct: &mut [u64],
    het_ct: &mut [u64],
) {
    for (output_idx, &sample_idx) in sample_indices.iter().enumerate() {
        let code = (row[sample_idx >> 2] >> ((sample_idx & 3) << 1)) & 0b11;
        match code {
            0b01 => miss_ct[output_idx] += 1,
            0b10 => {
                nonmiss_ct[output_idx] += 1;
                het_ct[output_idx] += 1;
            }
            0b00 | 0b11 => nonmiss_ct[output_idx] += 1,
            _ => unreachable!(),
        }
    }
}

fn compute_joint_stats_selected_validated(
    packed_src: &[u8],
    n_samples_full: usize,
    n_snps_full: usize,
    bytes_per_snp: usize,
    request: GstatsRequest,
    sample_indices: Option<&[usize]>,
    site_indices: Option<&[usize]>,
    threads: usize,
) -> Result<GstatsCombinedOutput, String> {
    if sample_indices.is_none() && site_indices.is_none() {
        return compute_joint_stats_core(
            packed_src,
            n_samples_full,
            n_snps_full,
            bytes_per_snp,
            request,
            threads,
        );
    }

    let n_samples = sample_indices.map_or(n_samples_full, <[usize]>::len);
    let n_snps = site_indices.map_or(n_snps_full, <[usize]>::len);
    let needs_ind = request.needs_individual();
    let mut site_maf = request.site_maf.then(|| vec![0.0_f32; n_snps]);
    let mut site_miss = request.site_miss.then(|| vec![0.0_f32; n_snps]);
    let mut site_het = request.site_het.then(|| vec![0.0_f32; n_snps]);
    if n_snps == 0 {
        return Ok(GstatsCombinedOutput {
            site_maf,
            site_miss,
            site_het,
            individual_miss: request.individual_miss.then(|| vec![0.0_f32; n_samples]),
            individual_het: request.individual_het.then(|| vec![0.0_f32; n_samples]),
        });
    }
    let subset_plan = SampleSubsetPlan::from_optional_indices(n_samples_full, sample_indices);
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let code4_lut = &packed_byte_lut().code4;
    let full_bytes = n_samples_full / 4;
    let rem = n_samples_full % 4;
    let block_rows = 2048usize;
    let n_blocks = n_snps.div_ceil(block_rows);

    let mut run = || -> Option<(Vec<u64>, Vec<u64>, Vec<u64>)> {
        let chunk_rows = if needs_ind {
            let actual_threads = rayon::current_num_threads().max(1);
            let n_parts = n_blocks.min(actual_threads).max(1);
            n_snps.div_ceil(n_parts)
        } else {
            block_rows
        };
        let mut maf_iter = site_maf.as_deref_mut().map(|v| v.chunks_mut(chunk_rows));
        let mut miss_iter = site_miss.as_deref_mut().map(|v| v.chunks_mut(chunk_rows));
        let mut het_iter = site_het.as_deref_mut().map(|v| v.chunks_mut(chunk_rows));
        let mut part_slices = Vec::with_capacity(n_snps.div_ceil(chunk_rows));
        let mut output_start = 0usize;
        while output_start < n_snps {
            let output_end = (output_start + chunk_rows).min(n_snps);
            part_slices.push((
                output_start,
                output_end,
                maf_iter.as_mut().and_then(Iterator::next),
                miss_iter.as_mut().and_then(Iterator::next),
                het_iter.as_mut().and_then(Iterator::next),
            ));
            output_start = output_end;
        }

        if needs_ind {
            part_slices
                .into_par_iter()
                .map(
                    |(output_start, output_end, mut maf_dst, mut miss_dst, mut het_dst)| {
                        let mut miss_ct = vec![0u64; n_samples];
                        let mut nonmiss_ct = vec![0u64; n_samples];
                        let mut het_ct = vec![0u64; n_samples];
                        for output_idx in output_start..output_end {
                            let source_idx =
                                site_indices.map_or(output_idx, |indices| indices[output_idx]);
                            let row = &packed_src
                                [source_idx * bytes_per_snp..(source_idx + 1) * bytes_per_snp];
                            if request.needs_site() {
                                let (missing, het_count, hom_alt) = if subset_plan.is_identity() {
                                    count_packed_row_counts_simd(row, n_samples_full)
                                } else {
                                    count_packed_row_counts_selected_with_excluded(
                                        row,
                                        n_samples_full,
                                        subset_plan.selected().unwrap(),
                                        subset_plan.excluded(),
                                    )
                                };
                                let (maf_value, miss_value, het_value) =
                                    packed_site_rates(n_samples, missing, het_count, hom_alt);
                                let local_idx = output_idx - output_start;
                                if let Some(values) = maf_dst.as_deref_mut() {
                                    values[local_idx] = maf_value;
                                }
                                if let Some(values) = miss_dst.as_deref_mut() {
                                    values[local_idx] = miss_value;
                                }
                                if let Some(values) = het_dst.as_deref_mut() {
                                    values[local_idx] = het_value;
                                }
                            }
                            if let Some(indices) = sample_indices {
                                accumulate_individual_row_counts_selected(
                                    row,
                                    indices,
                                    &mut miss_ct,
                                    &mut nonmiss_ct,
                                    &mut het_ct,
                                );
                            } else {
                                accumulate_individual_row_counts(
                                    row,
                                    code4_lut,
                                    full_bytes,
                                    rem,
                                    &mut miss_ct,
                                    &mut nonmiss_ct,
                                    &mut het_ct,
                                );
                            }
                        }
                        (miss_ct, nonmiss_ct, het_ct)
                    },
                )
                .reduce_with(|mut left, right| {
                    for i in 0..n_samples {
                        left.0[i] += right.0[i];
                        left.1[i] += right.1[i];
                        left.2[i] += right.2[i];
                    }
                    left
                })
        } else {
            part_slices.into_par_iter().for_each(
                |(output_start, output_end, mut maf_dst, mut miss_dst, mut het_dst)| {
                    if !request.needs_site() {
                        return;
                    }
                    for output_idx in output_start..output_end {
                        let source_idx =
                            site_indices.map_or(output_idx, |indices| indices[output_idx]);
                        let row = &packed_src
                            [source_idx * bytes_per_snp..(source_idx + 1) * bytes_per_snp];
                        let (missing, het_count, hom_alt) = if subset_plan.is_identity() {
                            count_packed_row_counts_simd(row, n_samples_full)
                        } else {
                            count_packed_row_counts_selected_with_excluded(
                                row,
                                n_samples_full,
                                subset_plan.selected().unwrap(),
                                subset_plan.excluded(),
                            )
                        };
                        let (maf_value, miss_value, het_value) =
                            packed_site_rates(n_samples, missing, het_count, hom_alt);
                        let local_idx = output_idx - output_start;
                        if let Some(values) = maf_dst.as_deref_mut() {
                            values[local_idx] = maf_value;
                        }
                        if let Some(values) = miss_dst.as_deref_mut() {
                            values[local_idx] = miss_value;
                        }
                        if let Some(values) = het_dst.as_deref_mut() {
                            values[local_idx] = het_value;
                        }
                    }
                },
            );
            None
        }
    };

    let ind_totals = if let Some(pool) = &pool {
        pool.install(&mut run)
    } else {
        run()
    };

    let (individual_miss, individual_het) = match ind_totals {
        Some((total_miss, total_nonmiss, total_het)) => {
            finalize_individual_rates(total_miss, total_nonmiss, total_het, n_snps, request)
        }
        None => (None, None),
    };
    Ok(GstatsCombinedOutput {
        site_maf,
        site_miss,
        site_het,
        individual_miss,
        individual_het,
    })
}

#[cfg(test)]
fn compute_joint_stats_selected_core(
    packed_src: &[u8],
    n_samples_full: usize,
    n_snps_full: usize,
    bytes_per_snp: usize,
    request: GstatsRequest,
    sample_indices: Option<&[usize]>,
    site_indices: Option<&[usize]>,
    threads: usize,
) -> Result<GstatsCombinedOutput, String> {
    let sample_indices = validate_selection_indices(sample_indices, n_samples_full, "sample")?;
    let site_indices = validate_selection_indices(site_indices, n_snps_full, "site")?;
    compute_joint_stats_selected_validated(
        packed_src,
        n_samples_full,
        n_snps_full,
        bytes_per_snp,
        request,
        sample_indices,
        site_indices,
        threads,
    )
}

fn read_contiguous_runs_into(
    reader: &mut PackedBedSourceReader,
    indices: &[usize],
    bytes_per_snp: usize,
    out: &mut [u8],
) -> Result<(), String> {
    let mut i = 0usize;
    while i < indices.len() {
        let run_start = indices[i];
        let mut run_len = 1usize;
        while i + run_len < indices.len() && indices[i + run_len] == run_start + run_len {
            run_len += 1;
        }
        let dst_start = i.saturating_mul(bytes_per_snp);
        let run_bytes = run_len.saturating_mul(bytes_per_snp);
        let got = reader.read_source_block(
            run_start,
            run_len,
            &mut out[dst_start..dst_start + run_bytes],
        )?;
        if got != run_len {
            return Err(format!(
                "Genotype source block length mismatch at row {run_start}: got {got}, expected {run_len}"
            ));
        }
        i += run_len;
    }
    Ok(())
}

fn compute_packed_stats_core(
    prefix: &str,
    request: GstatsRequest,
    sample_indices: Option<&[usize]>,
    site_indices: Option<&[usize]>,
    threads: usize,
) -> Result<(GstatsCombinedOutput, usize, usize), String> {
    let norm_prefix = crate::gload::canonicalize_plink_source(prefix);
    let sample_count = gfcore::read_fam(&norm_prefix)?.len();
    if sample_count == 0 {
        return Err("no samples found in genotype input".to_string());
    }
    let mut reader = PackedBedSourceReader::open(&norm_prefix, sample_count)?;
    let n_snps_full = reader.n_snps();
    let sample_indices = validate_selection_indices(sample_indices, sample_count, "sample")?;
    let site_indices = validate_selection_indices(site_indices, n_snps_full, "site")?;
    let n_samples = sample_indices.map_or(sample_count, <[usize]>::len);
    let n_snps = site_indices.map_or(n_snps_full, <[usize]>::len);
    let bytes_per_snp = reader.bytes_per_snp();
    if let Some(res) = reader.resident_packed_bed() {
        if let Some(packed_src) = res.packed_bed_bytes() {
            let out = compute_joint_stats_selected_validated(
                packed_src,
                sample_count,
                n_snps_full,
                bytes_per_snp,
                request,
                sample_indices,
                site_indices,
                threads,
            )?;
            return Ok((out, n_samples, n_snps));
        }
    }
    let block_rows = ((16usize * 1024 * 1024) / bytes_per_snp.max(1))
        .clamp(1, 65_536)
        .min(n_snps_full.max(1));
    let mut packed_block = vec![0u8; block_rows.saturating_mul(bytes_per_snp)];
    let mut site_maf = request.site_maf.then(|| Vec::with_capacity(n_snps));
    let mut site_miss = request.site_miss.then(|| Vec::with_capacity(n_snps));
    let mut site_het = request.site_het.then(|| Vec::with_capacity(n_snps));
    let mut total_miss = request.needs_individual().then(|| vec![0u64; n_samples]);
    let mut total_nonmiss = request.needs_individual().then(|| vec![0u64; n_samples]);
    let mut total_het = request.needs_individual().then(|| vec![0u64; n_samples]);

    let mut process_block = |block_bytes: &[u8], rows_here: usize| -> Result<(), String> {
        if request.needs_site() {
            let local_request = GstatsRequest {
                individual_miss: false,
                individual_het: false,
                ..request
            };
            let out = compute_joint_stats_selected_validated(
                block_bytes,
                sample_count,
                rows_here,
                bytes_per_snp,
                local_request,
                sample_indices,
                None,
                threads,
            )?;
            if let (Some(dst), Some(src)) = (site_maf.as_mut(), out.site_maf) {
                dst.extend(src);
            }
            if let (Some(dst), Some(src)) = (site_miss.as_mut(), out.site_miss) {
                dst.extend(src);
            }
            if let (Some(dst), Some(src)) = (site_het.as_mut(), out.site_het) {
                dst.extend(src);
            }
        }

        if request.needs_individual() {
            let (miss, nonmiss, het) = compute_individual_counts_core(
                block_bytes,
                sample_count,
                rows_here,
                bytes_per_snp,
                sample_indices,
                threads,
            )?;
            for (dst, src) in total_miss.as_mut().unwrap().iter_mut().zip(miss) {
                *dst += src;
            }
            for (dst, src) in total_nonmiss.as_mut().unwrap().iter_mut().zip(nonmiss) {
                *dst += src;
            }
            for (dst, src) in total_het.as_mut().unwrap().iter_mut().zip(het) {
                *dst += src;
            }
        }
        Ok(())
    };

    if let Some(indices) = site_indices {
        let mut sel_pos = 0usize;
        while sel_pos < n_snps {
            let max_end = (sel_pos + block_rows).min(n_snps);
            let candidate = &indices[sel_pos..max_end];
            let runs = 1usize + candidate.windows(2).filter(|w| w[1] != w[0] + 1).count();
            let span = candidate[candidate.len() - 1] - candidate[0] + 1;
            if runs == 1 || runs <= 16 || candidate.len() / runs >= 64 {
                let rows_here = candidate.len();
                let byte_len = rows_here.saturating_mul(bytes_per_snp);
                read_contiguous_runs_into(
                    &mut reader,
                    candidate,
                    bytes_per_snp,
                    &mut packed_block[..byte_len],
                )?;
                process_block(&packed_block[..byte_len], rows_here)?;
                sel_pos = max_end;
            } else if span <= candidate.len().saturating_mul(4) {
                let win_start = candidate[0];
                let mut win_len = 1usize;
                while win_len < candidate.len() && candidate[win_len] - win_start + 1 <= block_rows
                {
                    win_len += 1;
                }
                let win = &candidate[..win_len];
                let win_span = win[win_len - 1] - win_start + 1;
                let span_bytes = win_span.saturating_mul(bytes_per_snp);
                let got = reader.read_source_block(
                    win_start,
                    win_span,
                    &mut packed_block[..span_bytes],
                )?;
                if got != win_span {
                    return Err(format!(
                        "Genotype source block length mismatch at row {win_start}: got {got}, expected {win_span}"
                    ));
                }
                for (dst_row, &src_row) in win.iter().enumerate() {
                    let rel = src_row - win_start;
                    if dst_row != rel {
                        let src_off = rel.saturating_mul(bytes_per_snp);
                        let dst_off = dst_row.saturating_mul(bytes_per_snp);
                        packed_block.copy_within(src_off..src_off + bytes_per_snp, dst_off);
                    }
                }
                let byte_len = win_len.saturating_mul(bytes_per_snp);
                process_block(&packed_block[..byte_len], win_len)?;
                sel_pos += win_len;
            } else {
                let rows_here = candidate.len();
                let byte_len = rows_here.saturating_mul(bytes_per_snp);
                reader.read_source_rows_sparse(candidate, &mut packed_block[..byte_len])?;
                process_block(&packed_block[..byte_len], rows_here)?;
                sel_pos = max_end;
            }
        }
    } else {
        for source_start in (0..n_snps_full).step_by(block_rows) {
            let rows_here = block_rows.min(n_snps_full - source_start);
            let byte_len = rows_here.saturating_mul(bytes_per_snp);
            let got =
                reader.read_source_block(source_start, rows_here, &mut packed_block[..byte_len])?;
            if got != rows_here {
                return Err(format!(
                    "Genotype source block length mismatch at row {source_start}: got {got}, expected {rows_here}"
                ));
            }
            process_block(&packed_block[..byte_len], rows_here)?;
        }
    }
    let (individual_miss, individual_het) = match (total_miss, total_nonmiss, total_het) {
        (Some(miss), Some(nonmiss), Some(het)) => {
            finalize_individual_rates(miss, nonmiss, het, n_snps, request)
        }
        _ => (None, None),
    };
    Ok((
        GstatsCombinedOutput {
            site_maf,
            site_miss,
            site_het,
            individual_miss,
            individual_het,
        },
        n_samples,
        n_snps,
    ))
}

fn contiguous_site_range(indices: &[usize]) -> Option<(usize, usize)> {
    let (&start, rest) = indices.split_first()?;
    if rest
        .iter()
        .enumerate()
        .all(|(offset, &value)| value == start + offset + 1)
    {
        Some((start, start + indices.len()))
    } else {
        None
    }
}

fn compact_bed_selection(
    packed_src: &[u8],
    bytes_per_snp_full: usize,
    n_snps_full: usize,
    site_indices: Option<&[usize]>,
    sample_indices: Option<&[usize]>,
) -> Vec<u8> {
    let n_sites = site_indices.map_or(n_snps_full, <[usize]>::len);
    if sample_indices.is_none() {
        let mut output = Vec::with_capacity(n_sites * bytes_per_snp_full);
        for output_idx in 0..n_sites {
            let source_idx = site_indices.map_or(output_idx, |indices| indices[output_idx]);
            output.extend_from_slice(
                &packed_src[source_idx * bytes_per_snp_full..(source_idx + 1) * bytes_per_snp_full],
            );
        }
        return output;
    }

    let samples = sample_indices.unwrap();
    let bytes_per_snp = samples.len().div_ceil(4);
    let mut output = vec![0_u8; n_sites * bytes_per_snp];
    for output_site in 0..n_sites {
        let source_site = site_indices.map_or(output_site, |indices| indices[output_site]);
        let source_row =
            &packed_src[source_site * bytes_per_snp_full..(source_site + 1) * bytes_per_snp_full];
        let output_row =
            &mut output[output_site * bytes_per_snp..(output_site + 1) * bytes_per_snp];
        for (output_sample, &source_sample) in samples.iter().enumerate() {
            let code = (source_row[source_sample >> 2] >> ((source_sample & 3) << 1)) & 0b11;
            output_row[output_sample >> 2] |= code << ((output_sample & 3) << 1);
        }
    }
    output
}

#[cfg(test)]
fn compact_selected_bed(
    packed_src: &[u8],
    bytes_per_snp_full: usize,
    site_indices: &[usize],
    sample_indices: Option<&[usize]>,
) -> Vec<u8> {
    compact_bed_selection(
        packed_src,
        bytes_per_snp_full,
        site_indices.len(),
        Some(site_indices),
        sample_indices,
    )
}

fn readonly_indices_to_usize(
    values: Option<PyReadonlyArray1<'_, i64>>,
    label: &str,
) -> PyResult<Option<Vec<usize>>> {
    let Some(values) = values else {
        return Ok(None);
    };
    let mut output = Vec::with_capacity(values.as_array().len());
    for &value in values.as_array().iter() {
        if value < 0 {
            return Err(map_err_string_to_py(format!(
                "{label}_indices contains negative index {value}"
            )));
        }
        output.push(value as usize);
    }
    Ok(Some(output))
}

fn parse_bim_ldsc_meta(prefix: &str) -> Result<(Vec<i32>, Vec<i64>, Vec<f64>), String> {
    let bim_path = format!("{prefix}.bim");
    let file = File::open(&bim_path).map_err(|e| format!("{bim_path}: {e}"))?;
    let reader = BufReader::new(file);

    let mut chrom_codes = Vec::<i32>::new();
    let mut positions = Vec::<i64>::new();
    let mut cm_positions = Vec::<f64>::new();
    let mut chrom_dict = HashMap::<String, i32>::new();

    for (line_no0, line) in reader.lines().enumerate() {
        let line_no = line_no0 + 1;
        let l = line.map_err(|e| format!("{bim_path}:{line_no}: {e}"))?;
        let toks: Vec<&str> = l.split_whitespace().collect();
        if toks.len() < 4 {
            return Err(format!(
                "{bim_path}:{line_no}: malformed BIM row, expect at least 4 columns"
            ));
        }
        let chrom = normalize_chr_token(toks[0]);
        let cm = toks[2]
            .parse::<f64>()
            .map_err(|e| format!("{bim_path}:{line_no}: invalid cM value '{}': {e}", toks[2]))?;
        let bp = toks[3]
            .parse::<i64>()
            .map_err(|e| format!("{bim_path}:{line_no}: invalid BP value '{}': {e}", toks[3]))?;
        let next_code = chrom_dict.len() as i32;
        let chrom_code = *chrom_dict.entry(chrom).or_insert(next_code);
        chrom_codes.push(chrom_code);
        positions.push(bp);
        cm_positions.push(cm);
    }

    if chrom_codes.is_empty() {
        return Err(format!("{bim_path}: no variant rows found"));
    }
    Ok((chrom_codes, positions, cm_positions))
}

fn parse_pvar_ldsc_meta(
    prefix: &str,
    require_cm: bool,
) -> Result<(Vec<i32>, Vec<i64>, Vec<f64>), String> {
    let pvar_path = crate::pgen::pvar_path_for_prefix(&crate::pgen::normalize_pgen_prefix(prefix))
        .to_string_lossy()
        .into_owned();
    let reader = crate::pgen::open_text_reader(std::path::Path::new(&pvar_path))?;
    let mut header: Option<Vec<String>> = None;
    let mut chrom_codes = Vec::<i32>::new();
    let mut positions = Vec::<i64>::new();
    let mut cm_positions = Vec::<f64>::new();
    let mut chrom_dict = HashMap::<String, i32>::new();

    for (line_idx, line) in reader.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = line.map_err(|e| format!("{pvar_path}:{line_no}: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("##") {
            continue;
        }
        if trimmed.starts_with('#') {
            let columns = trimmed
                .split_whitespace()
                .map(|field| field.trim_start_matches('#').to_ascii_uppercase())
                .collect::<Vec<_>>();
            for name in ["CHROM", "POS"] {
                if !columns.iter().any(|column| column == name) {
                    return Err(format!(
                        "{pvar_path}:{line_no}: PVAR header is missing {name}"
                    ));
                }
            }
            header = Some(columns);
            continue;
        }
        let columns = header.as_ref().ok_or_else(|| {
            format!("{pvar_path}:{line_no}: PVAR data appears before #CHROM header")
        })?;
        let fields = trimmed.split_whitespace().collect::<Vec<_>>();
        let column = |name: &str| -> Result<&str, String> {
            let idx = columns
                .iter()
                .position(|field| field == name)
                .ok_or_else(|| format!("{pvar_path}: PVAR header is missing {name}"))?;
            fields
                .get(idx)
                .copied()
                .ok_or_else(|| format!("{pvar_path}:{line_no}: PVAR row is missing {name}"))
        };
        let chrom = normalize_chr_token(column("CHROM")?);
        let pos = column("POS")?
            .parse::<i64>()
            .map_err(|e| format!("{pvar_path}:{line_no}: invalid POS value: {e}"))?;
        let cm = if columns.iter().any(|field| field == "CM") {
            let raw = column("CM")?;
            if raw == "." {
                if require_cm {
                    return Err(format!(
                        "{pvar_path}:{line_no}: genetic-distance LD score requires numeric CM values"
                    ));
                }
                0.0
            } else {
                raw.parse::<f64>()
                    .map_err(|e| format!("{pvar_path}:{line_no}: invalid CM value '{raw}': {e}"))?
            }
        } else if require_cm {
            return Err(format!(
                "{pvar_path}: genetic-distance LD score requires a CM column in the PVAR header"
            ));
        } else {
            0.0
        };
        let next_code = chrom_dict.len() as i32;
        let chrom_code = *chrom_dict.entry(chrom).or_insert(next_code);
        chrom_codes.push(chrom_code);
        positions.push(pos);
        cm_positions.push(cm);
    }
    if chrom_codes.is_empty() {
        return Err(format!("{pvar_path}: no variant rows found"));
    }
    Ok((chrom_codes, positions, cm_positions))
}

fn compute_packed_ldscore(
    prefix: &str,
    window: LdscWindow,
    sample_indices: Option<&[usize]>,
    site_indices: Option<&[usize]>,
    threads: usize,
) -> Result<(Vec<i64>, Vec<f64>, usize), String> {
    let use_pgen = crate::pgen::path_uses_pgen(prefix);
    let norm_prefix = crate::gload::canonicalize_plink_source(prefix);
    let n_samples_full = gfcore::read_fam(&norm_prefix)?.len();
    if n_samples_full == 0 {
        return Err("no samples found in genotype input".to_string());
    }
    let mut source = PackedBedSourceReader::open(&norm_prefix, n_samples_full)?;
    let n_snps_full = source.n_snps();
    let bytes_per_snp_full = source.bytes_per_snp();
    let sample_indices = validate_selection_indices(sample_indices, n_samples_full, "sample")?;
    let site_indices = validate_selection_indices(site_indices, n_snps_full, "site")?;
    let (chrom_codes_full, positions_full, cm_positions_full) = if use_pgen {
        parse_pvar_ldsc_meta(&norm_prefix, matches!(window, LdscWindow::Cm(_)))?
    } else {
        parse_bim_ldsc_meta(&norm_prefix)?
    };
    if chrom_codes_full.len() != n_snps_full
        || positions_full.len() != n_snps_full
        || cm_positions_full.len() != n_snps_full
    {
        return Err(format!(
            "Genotype/variant row mismatch: source={n_snps_full}, meta={}",
            chrom_codes_full.len()
        ));
    }

    let n_samples = sample_indices.map_or(n_samples_full, <[usize]>::len);
    let n_snps = site_indices.map_or(n_snps_full, <[usize]>::len);
    let mut by_chr = HashMap::<i32, Vec<usize>>::new();
    for sel_i in 0..n_snps {
        let src_i = site_indices.map_or(sel_i, |indices| indices[sel_i]);
        by_chr
            .entry(chrom_codes_full[src_i])
            .or_default()
            .push(sel_i);
    }

    let resident_packed = source.resident_packed_bed();
    let mut m_counts = vec![0_i64; n_snps];
    let mut ld_scores = vec![0.0_f64; n_snps];
    for selected_idx_list in by_chr.into_values() {
        let group_len = selected_idx_list.len();
        let mut group_source_rows = Vec::with_capacity(group_len);
        let mut chr_chroms = Vec::with_capacity(group_len);
        let mut chr_positions = Vec::with_capacity(group_len);
        let mut chr_cm = Vec::with_capacity(group_len);
        for &sel_i in &selected_idx_list {
            let src_i = site_indices.map_or(sel_i, |indices| indices[sel_i]);
            group_source_rows.push(src_i);
            chr_chroms.push(chrom_codes_full[src_i]);
            chr_positions.push(positions_full[src_i]);
            chr_cm.push(cm_positions_full[src_i]);
        }
        let owned_chr: Vec<u8>;
        let raw_chr: &[u8] = if let Some((start, end)) = contiguous_site_range(&group_source_rows) {
            if let Some(bytes) = resident_packed
                .as_ref()
                .and_then(|res| res.packed_bed_bytes())
            {
                &bytes[start * bytes_per_snp_full..end * bytes_per_snp_full]
            } else {
                let mut buf = vec![0u8; group_len.saturating_mul(bytes_per_snp_full)];
                let got = source.read_source_block(start, end - start, &mut buf)?;
                if got != group_len {
                    return Err(format!(
                        "Genotype source block length mismatch at row {start}: got {got}, expected {group_len}"
                    ));
                }
                owned_chr = buf;
                &owned_chr
            }
        } else {
            let mut buf = vec![0u8; group_len.saturating_mul(bytes_per_snp_full)];
            source.read_source_rows_sparse(&group_source_rows, &mut buf)?;
            owned_chr = buf;
            &owned_chr
        };
        let (chr_m, chr_ld) = if sample_indices.is_some() {
            let compact =
                compact_bed_selection(raw_chr, bytes_per_snp_full, group_len, None, sample_indices);
            compute_ldscore_core(
                &compact,
                n_samples,
                group_len,
                n_samples.div_ceil(4),
                &chr_chroms,
                &chr_positions,
                &chr_cm,
                window,
                threads,
            )?
        } else {
            compute_ldscore_core(
                raw_chr,
                n_samples,
                group_len,
                bytes_per_snp_full,
                &chr_chroms,
                &chr_positions,
                &chr_cm,
                window,
                threads,
            )?
        };
        for (local_i, &sel_i) in selected_idx_list.iter().enumerate() {
            m_counts[sel_i] = chr_m[local_i];
            ld_scores[sel_i] = chr_ld[local_i];
        }
    }
    Ok((m_counts, ld_scores, n_samples))
}

fn parse_ldsc_window(kind: &str, value: f64) -> Result<LdscWindow, String> {
    if !(value.is_finite() && value > 0.0_f64) {
        return Err(format!("window_value must be finite and > 0, got {value}"));
    }
    let key = kind.trim().to_ascii_lowercase();
    match key.as_str() {
        "variant" | "variants" | "snp" | "snps" => {
            let rounded = value.round();
            if (rounded - value).abs() > 1e-9 {
                return Err(format!(
                    "variant-count LD-score window must be an integer, got {value}"
                ));
            }
            let w = rounded as i64;
            if w <= 0 {
                return Err(format!(
                    "variant-count LD-score window must be > 0, got {w}"
                ));
            }
            Ok(LdscWindow::Variants(w as usize))
        }
        "bp" | "b" | "kb" | "mb" => {
            let rounded = value.round();
            if (rounded - value).abs() > 1e-6 {
                return Err(format!(
                    "bp LD-score window must resolve to an integer, got {value}"
                ));
            }
            let w = rounded as i64;
            if w <= 0 {
                return Err(format!("bp LD-score window must be > 0, got {w}"));
            }
            Ok(LdscWindow::Bp(w))
        }
        "cm" | "genetic" => Ok(LdscWindow::Cm(value)),
        _ => Err(format!(
            "window_kind must be one of: variants, bp, cm; got '{kind}'"
        )),
    }
}

fn ldsc_bitplane_max_bytes() -> u64 {
    let raw = std::env::var("JANUSX_GSTATS_LDSC_BITPLANE_MAX_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(LDSC_BITPLANE_MAX_MB_DEFAULT);
    raw.saturating_mul(1024_u64 * 1024_u64)
}

fn build_sorted_chrom_groups(
    chrom_codes: &[i32],
    positions: &[i64],
    cm_positions: &[f64],
    window: LdscWindow,
) -> Vec<Vec<usize>> {
    let mut by_chr = HashMap::<i32, Vec<usize>>::new();
    for (idx, &chrom_code) in chrom_codes.iter().enumerate() {
        by_chr.entry(chrom_code).or_default().push(idx);
    }
    let mut groups: Vec<Vec<usize>> = by_chr.into_values().collect();
    for group in groups.iter_mut() {
        match window {
            LdscWindow::Cm(_) => group.sort_by(|a, b| {
                cm_positions[*a]
                    .partial_cmp(&cm_positions[*b])
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| positions[*a].cmp(&positions[*b]))
            }),
            _ => group.sort_by_key(|&idx| positions[idx]),
        }
    }
    groups
}

fn compute_window_bounds(
    group: &[usize],
    positions: &[i64],
    cm_positions: &[f64],
    window: LdscWindow,
) -> (Vec<usize>, Vec<usize>) {
    let n = group.len();
    let mut starts = vec![0usize; n];
    let mut ends = vec![0usize; n];
    match window {
        LdscWindow::Variants(w) => {
            for i in 0..n {
                starts[i] = i.saturating_sub(w);
                ends[i] = std::cmp::min(n, i.saturating_add(w).saturating_add(1));
            }
        }
        LdscWindow::Bp(w) => {
            let mut left = 0usize;
            let mut right = 0usize;
            for i in 0..n {
                let pos_i = positions[group[i]];
                while left < i && pos_i.saturating_sub(positions[group[left]]) > w {
                    left += 1;
                }
                if right < i {
                    right = i;
                }
                while right + 1 < n && positions[group[right + 1]].saturating_sub(pos_i) <= w {
                    right += 1;
                }
                starts[i] = left;
                ends[i] = right + 1;
            }
        }
        LdscWindow::Cm(w) => {
            let eps = 1e-12_f64;
            let mut left = 0usize;
            let mut right = 0usize;
            for i in 0..n {
                let cm_i = cm_positions[group[i]];
                while left < i && (cm_i - cm_positions[group[left]]) > w + eps {
                    left += 1;
                }
                if right < i {
                    right = i;
                }
                while right + 1 < n && (cm_positions[group[right + 1]] - cm_i) <= w + eps {
                    right += 1;
                }
                starts[i] = left;
                ends[i] = right + 1;
            }
        }
    }
    (starts, ends)
}

#[inline]
fn nomiss_r2_from_stats_and_bitplanes(
    i: usize,
    j: usize,
    n_samples: usize,
    stats: &[PackedRowStats],
    h_bits: &[u64],
    l_bits: &[u64],
    bitplane_words: usize,
    word_masks: &[u64],
) -> f64 {
    let st_i = stats[i];
    let st_j = stats[j];
    let denom = (n_samples.saturating_sub(1)).max(1) as f64;
    let dot = dot_nomiss_pair_bitplanes(i, j, h_bits, l_bits, bitplane_words, word_masks);
    let cov = dot - (n_samples as f64) * st_i.mean * st_j.mean;
    let denom_corr = denom * st_i.std * st_j.std;
    if denom_corr > 0.0_f64 && cov.is_finite() {
        let corr = cov / denom_corr;
        (corr * corr).clamp(0.0_f64, 1.0_f64)
    } else {
        0.0_f64
    }
}

#[inline]
fn nomiss_r2_from_stats_and_packed(
    row_i: &[u8],
    row_j: &[u8],
    n_samples: usize,
    stats_i: PackedRowStats,
    stats_j: PackedRowStats,
) -> f64 {
    let denom = (n_samples.saturating_sub(1)).max(1) as f64;
    let byte_lut = packed_byte_lut();
    let dot =
        dot_nomiss_pair_from_packed(row_i, row_j, n_samples, packed_pair_lut(), &byte_lut.code4);
    let cov = dot - (n_samples as f64) * stats_i.mean * stats_j.mean;
    let denom_corr = denom * stats_i.std * stats_j.std;
    if denom_corr > 0.0_f64 && cov.is_finite() {
        let corr = cov / denom_corr;
        (corr * corr).clamp(0.0_f64, 1.0_f64)
    } else {
        0.0_f64
    }
}

fn compute_ldscore_core(
    packed_src: &[u8],
    n_samples: usize,
    n_snps: usize,
    bytes_per_snp: usize,
    chrom_codes: &[i32],
    positions: &[i64],
    cm_positions: &[f64],
    window: LdscWindow,
    threads: usize,
) -> Result<(Vec<i64>, Vec<f64>), String> {
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let byte_lut = packed_byte_lut();
    let mut row_stats = vec![PackedRowStats::default(); n_snps];

    let mut stats_run = || {
        row_stats
            .par_iter_mut()
            .enumerate()
            .for_each(|(row_idx, dst)| {
                let row = &packed_src[row_idx * bytes_per_snp..(row_idx + 1) * bytes_per_snp];
                *dst = compute_packed_row_stats(row, n_samples, byte_lut);
            });
    };
    if let Some(tp) = &pool {
        tp.install(&mut stats_run);
    } else {
        stats_run();
    }

    let chrom_groups = build_sorted_chrom_groups(chrom_codes, positions, cm_positions, window);
    let words = n_samples.div_ceil(64);
    let bitplane_bytes = 3_u64
        .saturating_mul(n_snps as u64)
        .saturating_mul(words as u64)
        .saturating_mul(std::mem::size_of::<u64>() as u64);
    let use_bitplanes = words > 0 && bitplane_bytes <= ldsc_bitplane_max_bytes();

    let mut m_counts = vec![0_i64; n_snps];
    let mut ld_scores = vec![0.0_f64; n_snps];

    if use_bitplanes {
        let (h_bits, l_bits, m_bits, bitplane_words, word_masks) =
            build_bitplanes_u64(packed_src, n_snps, bytes_per_snp, n_samples, pool.as_ref());
        for group in chrom_groups.iter() {
            let (starts, ends) = compute_window_bounds(group, positions, cm_positions, window);
            let run = || {
                group
                    .par_iter()
                    .enumerate()
                    .map(|(local_i, &global_i)| {
                        let st_i = row_stats[global_i];
                        let mut sum = if st_i.non_missing > 1 && st_i.maf > 0.0_f64 {
                            1.0_f64
                        } else {
                            0.0_f64
                        };
                        let off_i = global_i * bitplane_words;
                        let hi_i = &h_bits[off_i..off_i + bitplane_words];
                        let li_i = &l_bits[off_i..off_i + bitplane_words];
                        let mi_i = &m_bits[off_i..off_i + bitplane_words];
                        for local_j in starts[local_i]..ends[local_i] {
                            if local_j == local_i {
                                continue;
                            }
                            let global_j = group[local_j];
                            let st_j = row_stats[global_j];
                            let r2 = if !st_i.has_missing && !st_j.has_missing {
                                nomiss_r2_from_stats_and_bitplanes(
                                    global_i,
                                    global_j,
                                    n_samples,
                                    &row_stats,
                                    &h_bits,
                                    &l_bits,
                                    bitplane_words,
                                    &word_masks,
                                )
                            } else {
                                let off_j = global_j * bitplane_words;
                                let hi_j = &h_bits[off_j..off_j + bitplane_words];
                                let li_j = &l_bits[off_j..off_j + bitplane_words];
                                let mi_j = &m_bits[off_j..off_j + bitplane_words];
                                r2_pairwise_complete_bitplanes(
                                    hi_i,
                                    li_i,
                                    mi_i,
                                    hi_j,
                                    li_j,
                                    mi_j,
                                    &word_masks,
                                )
                                .unwrap_or(0.0_f64)
                                .clamp(0.0_f64, 1.0_f64)
                            };
                            if r2.is_finite() {
                                sum += r2;
                            }
                        }
                        ((ends[local_i] - starts[local_i]) as i64, sum)
                    })
                    .collect::<Vec<(i64, f64)>>()
            };
            let local_out = if let Some(tp) = &pool {
                tp.install(run)
            } else {
                run()
            };
            for (local_i, &global_i) in group.iter().enumerate() {
                m_counts[global_i] = local_out[local_i].0;
                ld_scores[global_i] = local_out[local_i].1;
            }
        }
    } else {
        let code4_lut = &byte_lut.code4;
        let pair_lut = packed_pair_lut();
        for group in chrom_groups.iter() {
            let (starts, ends) = compute_window_bounds(group, positions, cm_positions, window);
            let run = || {
                group
                    .par_iter()
                    .enumerate()
                    .map(|(local_i, &global_i)| {
                        let st_i = row_stats[global_i];
                        let row_i =
                            &packed_src[global_i * bytes_per_snp..(global_i + 1) * bytes_per_snp];
                        let mut sum = if st_i.non_missing > 1 && st_i.maf > 0.0_f64 {
                            1.0_f64
                        } else {
                            0.0_f64
                        };
                        for local_j in starts[local_i]..ends[local_i] {
                            if local_j == local_i {
                                continue;
                            }
                            let global_j = group[local_j];
                            let st_j = row_stats[global_j];
                            let row_j = &packed_src
                                [global_j * bytes_per_snp..(global_j + 1) * bytes_per_snp];
                            let r2 = if !st_i.has_missing && !st_j.has_missing {
                                nomiss_r2_from_stats_and_packed(row_i, row_j, n_samples, st_i, st_j)
                            } else {
                                r2_pairwise_complete_from_packed(
                                    row_i, row_j, n_samples, pair_lut, code4_lut,
                                )
                                .unwrap_or(0.0_f64)
                                .clamp(0.0_f64, 1.0_f64)
                            };
                            if r2.is_finite() {
                                sum += r2;
                            }
                        }
                        ((ends[local_i] - starts[local_i]) as i64, sum)
                    })
                    .collect::<Vec<(i64, f64)>>()
            };
            let local_out = if let Some(tp) = &pool {
                tp.install(run)
            } else {
                run()
            };
            for (local_i, &global_i) in group.iter().enumerate() {
                m_counts[global_i] = local_out[local_i].0;
                ld_scores[global_i] = local_out[local_i].1;
            }
        }
    }

    Ok((m_counts, ld_scores))
}

#[pyfunction]
#[pyo3(signature = (prefix, threads=0, sample_indices=None, site_indices=None))]
pub fn gstats_bed_site_stats<'py>(
    py: Python<'py>,
    prefix: String,
    threads: usize,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    usize,
)> {
    let sample_indices = readonly_indices_to_usize(sample_indices, "sample")?;
    let site_indices = readonly_indices_to_usize(site_indices, "site")?;
    let (maf, miss, het, n_samples) = py
        .detach(
            move || -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, usize), String> {
                if !crate::pgen::path_uses_pgen(&prefix)
                    && sample_indices.is_none()
                    && site_indices.is_none()
                {
                    let (maf, miss, het, n_samples, _n_snps) =
                        compute_site_stats_unified_from_prefix(&prefix, threads)?;
                    return Ok((maf, miss, het, n_samples));
                }
                let request = GstatsRequest {
                    site_maf: true,
                    site_miss: true,
                    site_het: true,
                    ..GstatsRequest::default()
                };
                let (out, n_samples, _n_snps) = compute_packed_stats_core(
                    &prefix,
                    request,
                    sample_indices.as_deref(),
                    site_indices.as_deref(),
                    threads,
                )?;
                Ok((
                    out.site_maf.unwrap(),
                    out.site_miss.unwrap(),
                    out.site_het.unwrap(),
                    n_samples,
                ))
            },
        )
        .map_err(map_err_string_to_py)?;

    let maf_arr = PyArray1::from_owned_array(py, Array1::from_vec(maf)).into_bound();
    let miss_arr = PyArray1::from_owned_array(py, Array1::from_vec(miss)).into_bound();
    let het_arr = PyArray1::from_owned_array(py, Array1::from_vec(het)).into_bound();
    Ok((maf_arr, miss_arr, het_arr, n_samples))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    site_maf=true,
    site_miss=true,
    site_het=true,
    individual_miss=true,
    individual_het=true,
    threads=0,
    sample_indices=None,
    site_indices=None
))]
pub fn gstats_bed_joint_stats<'py>(
    py: Python<'py>,
    prefix: String,
    site_maf: bool,
    site_miss: bool,
    site_het: bool,
    individual_miss: bool,
    individual_het: bool,
    threads: usize,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<(
    Option<Bound<'py, PyArray1<f32>>>,
    Option<Bound<'py, PyArray1<f32>>>,
    Option<Bound<'py, PyArray1<f32>>>,
    Option<Bound<'py, PyArray1<f32>>>,
    Option<Bound<'py, PyArray1<f32>>>,
    usize,
    usize,
)> {
    let sample_indices = readonly_indices_to_usize(sample_indices, "sample")?;
    let site_indices = readonly_indices_to_usize(site_indices, "site")?;
    let bed_prefix = crate::gload::canonicalize_plink_source(&prefix);
    let request = GstatsRequest {
        site_maf,
        site_miss,
        site_het,
        individual_miss,
        individual_het,
    };
    let out = py
        .detach(
            move || -> Result<(GstatsCombinedOutput, usize, usize), String> {
                if !crate::pgen::path_uses_pgen(&prefix)
                    && sample_indices.is_none()
                    && site_indices.is_none()
                    && !request.needs_individual()
                {
                    compute_joint_site_only_from_prefix(&bed_prefix, request, threads)
                } else {
                    compute_packed_stats_core(
                        &prefix,
                        request,
                        sample_indices.as_deref(),
                        site_indices.as_deref(),
                        threads,
                    )
                }
            },
        )
        .map_err(map_err_string_to_py)?;

    let (out, n_samples, n_snps) = out;
    let maf_arr = out
        .site_maf
        .map(|v| PyArray1::from_owned_array(py, Array1::from_vec(v)).into_bound());
    let miss_arr = out
        .site_miss
        .map(|v| PyArray1::from_owned_array(py, Array1::from_vec(v)).into_bound());
    let het_arr = out
        .site_het
        .map(|v| PyArray1::from_owned_array(py, Array1::from_vec(v)).into_bound());
    let imiss_arr = out
        .individual_miss
        .map(|v| PyArray1::from_owned_array(py, Array1::from_vec(v)).into_bound());
    let ihet_arr = out
        .individual_het
        .map(|v| PyArray1::from_owned_array(py, Array1::from_vec(v)).into_bound());
    Ok((
        maf_arr, miss_arr, het_arr, imiss_arr, ihet_arr, n_samples, n_snps,
    ))
}

#[pyfunction]
#[pyo3(signature = (prefix, threads=0, sample_indices=None, site_indices=None))]
pub fn gstats_bed_individual_stats<'py>(
    py: Python<'py>,
    prefix: String,
    threads: usize,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>, usize)> {
    let sample_indices = readonly_indices_to_usize(sample_indices, "sample")?;
    let site_indices = readonly_indices_to_usize(site_indices, "site")?;
    let (miss_rate, het_rate, n_snps) = py
        .detach(move || -> Result<(Vec<f32>, Vec<f32>, usize), String> {
            let request = GstatsRequest {
                individual_miss: true,
                individual_het: true,
                ..GstatsRequest::default()
            };
            let (out, _n_samples, n_snps) = compute_packed_stats_core(
                &prefix,
                request,
                sample_indices.as_deref(),
                site_indices.as_deref(),
                threads,
            )?;
            Ok((
                out.individual_miss.unwrap(),
                out.individual_het.unwrap(),
                n_snps,
            ))
        })
        .map_err(map_err_string_to_py)?;

    let miss_arr = PyArray1::from_owned_array(py, Array1::from_vec(miss_rate)).into_bound();
    let het_arr = PyArray1::from_owned_array(py, Array1::from_vec(het_rate)).into_bound();
    Ok((miss_arr, het_arr, n_snps))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    window_kind,
    window_value,
    threads=0,
    sample_indices=None,
    site_indices=None
))]
pub fn gstats_bed_ldscore<'py>(
    py: Python<'py>,
    prefix: String,
    window_kind: String,
    window_value: f64,
    threads: usize,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>, usize)> {
    let sample_indices = readonly_indices_to_usize(sample_indices, "sample")?;
    let site_indices = readonly_indices_to_usize(site_indices, "site")?;
    let window = parse_ldsc_window(&window_kind, window_value).map_err(map_err_string_to_py)?;
    let (m_counts, ld_scores, n_samples) = py
        .detach(move || -> Result<(Vec<i64>, Vec<f64>, usize), String> {
            compute_packed_ldscore(
                &prefix,
                window,
                sample_indices.as_deref(),
                site_indices.as_deref(),
                threads,
            )
        })
        .map_err(map_err_string_to_py)?;

    let m_arr = PyArray1::from_owned_array(py, Array1::from_vec(m_counts)).into_bound();
    let ld_arr = PyArray1::from_owned_array(py, Array1::from_vec(ld_scores)).into_bound();
    Ok((m_arr, ld_arr, n_samples))
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    use std::path::PathBuf;

    struct TempPgenDataset {
        dir: PathBuf,
        prefix: PathBuf,
        n_samples: usize,
        n_variants: usize,
    }

    impl TempPgenDataset {
        fn new(bed_rows: Vec<u8>, n_samples: usize, n_variants: usize) -> Self {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "janusx_gstats_pgen_{}_{}",
                std::process::id(),
                stamp
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let prefix = dir.join("toy");
            let bytes_per_variant = n_samples.div_ceil(4);
            assert_eq!(bed_rows.len(), n_variants * bytes_per_variant);

            let mut pgen = vec![0x6c, 0x1b, 0x02];
            pgen.extend_from_slice(&(n_variants as u32).to_le_bytes());
            pgen.extend_from_slice(&(n_samples as u32).to_le_bytes());
            pgen.push(0); // fixed hard-call storage
            for row in bed_rows.chunks_exact(bytes_per_variant) {
                let mut category_row = vec![0u8; bytes_per_variant];
                for sample_idx in 0..n_samples {
                    let bed_code = (row[sample_idx >> 2] >> ((sample_idx & 3) * 2)) & 3;
                    let category = match bed_code {
                        0b00 => 0b00,
                        0b10 => 0b01,
                        0b11 => 0b10,
                        0b01 => 0b11,
                        _ => unreachable!(),
                    };
                    category_row[sample_idx >> 2] |= category << ((sample_idx & 3) * 2);
                }
                pgen.extend_from_slice(&category_row);
            }
            std::fs::write(prefix.with_extension("pgen"), pgen).unwrap();
            std::fs::write(
                prefix.with_extension("psam"),
                format!(
                    "#FID IID\n{}",
                    (0..n_samples)
                        .map(|i| format!("F{i} I{i}\n"))
                        .collect::<String>()
                ),
            )
            .unwrap();
            std::fs::write(
                prefix.with_extension("pvar"),
                format!(
                    "#CHROM POS ID REF ALT CM\n{}",
                    (0..n_variants)
                        .map(|i| format!(
                            "{} {} v{} A C {}\n",
                            if i == 2 { 2 } else { 1 },
                            (i + 1) * 100,
                            i + 1,
                            (i + 1) as f64 / 10.0
                        ))
                        .collect::<String>()
                ),
            )
            .unwrap();

            Self {
                dir,
                prefix,
                n_samples,
                n_variants,
            }
        }

        fn pgen_path(&self) -> String {
            format!("{}.pgen", self.prefix.to_string_lossy())
        }
    }

    impl Drop for TempPgenDataset {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn selected_joint_stats_use_selected_samples_and_sites() {
        // Four samples per row, PLINK codes packed low-to-high in one byte.
        let packed = [120_u8, 47_u8, 233_u8];
        let request = GstatsRequest {
            site_maf: true,
            site_miss: true,
            site_het: true,
            individual_miss: true,
            individual_het: true,
        };
        let out = compute_joint_stats_selected_core(
            &packed,
            4,
            3,
            1,
            request,
            Some(&[1, 3]),
            Some(&[0, 2]),
            1,
        )
        .unwrap();

        assert_eq!(out.site_maf.unwrap(), vec![0.5, 0.25]);
        assert_eq!(out.site_miss.unwrap(), vec![0.5, 0.0]);
        assert_eq!(out.site_het.unwrap(), vec![1.0, 0.5]);
        assert_eq!(out.individual_miss.unwrap(), vec![0.0, 0.5]);
        assert_eq!(out.individual_het.unwrap(), vec![1.0, 0.0]);
    }

    #[test]
    fn selection_indices_must_be_strictly_increasing() {
        assert!(validate_selection_indices(Some(&[1, 1]), 4, "sample").is_err());
        assert!(validate_selection_indices(Some(&[2, 1]), 4, "sample").is_err());
        assert!(validate_selection_indices(Some(&[4]), 4, "sample").is_err());
        assert!(validate_selection_indices(Some(&[]), 4, "sample").is_err());
        assert_eq!(
            validate_selection_indices(Some(&[0, 2]), 4, "sample").unwrap(),
            Some(&[0, 2][..])
        );
    }

    #[test]
    fn selected_bed_repacking_preserves_plink_codes() {
        let packed = [120_u8, 47_u8, 233_u8];
        let compact = compact_selected_bed(&packed, 1, &[0, 2], Some(&[1, 3]));
        assert_eq!(compact, vec![6_u8, 14_u8]);
        assert_eq!(contiguous_site_range(&[1, 2]), Some((1, 3)));
        assert_eq!(contiguous_site_range(&[0, 2]), None);
    }

    #[test]
    fn pgen_site_only_preserves_order_across_reader_blocks() {
        let mut rows = vec![0_u8; 65_535];
        rows.extend_from_slice(&[0x55, 0xaa, 0xe4]);
        let dataset = TempPgenDataset::new(rows, 4, 65_538);
        let (maf, miss, het, n, m) =
            compute_site_stats_unified_from_prefix(&dataset.pgen_path(), 2).unwrap();
        assert_eq!((n, m), (4, 65_538));
        assert_eq!(&maf[65_534..], &[0.0, 0.0, 0.5, 0.5]);
        assert_eq!(&miss[65_534..], &[0.0, 1.0, 0.0, 0.25]);
        assert_eq!(&het[65_534..], &[0.0, 0.0, 1.0, 1.0 / 3.0]);
    }

    #[test]
    fn pgen_joint_stats_match_bed_for_selected_samples_and_sites() {
        let bed_rows = vec![0x78, 0x02, 0xe4, 0x01, 0x1b, 0x02, 0x2c, 0x00];
        let dataset = TempPgenDataset::new(bed_rows.clone(), 5, 4);
        let request = GstatsRequest {
            site_maf: true,
            site_miss: true,
            site_het: true,
            individual_miss: true,
            individual_het: true,
        };
        let sample_indices = [0usize, 2, 4];
        let site_indices = [0usize, 2, 3];
        let (pgen, n_samples, n_sites) = compute_packed_stats_core(
            &dataset.pgen_path(),
            request,
            Some(&sample_indices),
            Some(&site_indices),
            2,
        )
        .unwrap();
        let bed = compute_joint_stats_selected_core(
            &bed_rows,
            dataset.n_samples,
            dataset.n_variants,
            dataset.n_samples.div_ceil(4),
            request,
            Some(&sample_indices),
            Some(&site_indices),
            2,
        )
        .unwrap();

        assert_eq!(
            (n_samples, n_sites),
            (sample_indices.len(), site_indices.len())
        );
        for (pgen, bed) in [
            (pgen.site_maf.unwrap(), bed.site_maf.unwrap()),
            (pgen.site_miss.unwrap(), bed.site_miss.unwrap()),
            (pgen.site_het.unwrap(), bed.site_het.unwrap()),
            (pgen.individual_miss.unwrap(), bed.individual_miss.unwrap()),
            (pgen.individual_het.unwrap(), bed.individual_het.unwrap()),
        ] {
            assert_eq!(pgen.len(), bed.len());
            for (lhs, rhs) in pgen.iter().zip(bed.iter()) {
                assert!((lhs - rhs).abs() <= 1e-7, "PGEN={lhs}, BED={rhs}");
            }
        }
    }

    #[test]
    fn pgen_ldscore_matches_bed_for_selected_samples_and_sites() {
        let bed_rows = vec![0x78, 0x02, 0xe4, 0x01, 0x1b, 0x02, 0x2c, 0x00];
        let dataset = TempPgenDataset::new(bed_rows.clone(), 5, 4);
        let sample_indices = [0usize, 2, 4];
        let site_indices = [0usize, 2, 3];
        let (pgen_m, pgen_ld, n_samples) = compute_packed_ldscore(
            &dataset.pgen_path(),
            LdscWindow::Bp(250),
            Some(&sample_indices),
            Some(&site_indices),
            2,
        )
        .unwrap();
        let compact = compact_bed_selection(
            &bed_rows,
            dataset.n_samples.div_ceil(4),
            dataset.n_variants,
            Some(&site_indices),
            Some(&sample_indices),
        );
        let (expected_m, expected_ld) = compute_ldscore_core(
            &compact,
            sample_indices.len(),
            site_indices.len(),
            sample_indices.len().div_ceil(4),
            &[0, 1, 0],
            &[100, 300, 400],
            &[0.1, 0.3, 0.4],
            LdscWindow::Bp(250),
            2,
        )
        .unwrap();

        assert_eq!(n_samples, sample_indices.len());
        assert_eq!(pgen_m, expected_m);
        assert_eq!(pgen_ld.len(), expected_ld.len());
        for (lhs, rhs) in pgen_ld.iter().zip(expected_ld.iter()) {
            assert!((lhs - rhs).abs() <= 1e-10, "PGEN={lhs}, BED={rhs}");
        }
    }

    #[test]
    fn resident_packed_and_sparse_bed_match_disk_full_scan() {
        let mut resident_guard = crate::gload::lock_resident_test();
        let bed_rows = vec![
            0x78, 0x02, // site 0, chr 1
            0xe4, 0x01, // site 1, chr 1
            0x1b, 0x02, // site 2, chr 1
            0x2c, 0x00, // site 3, chr 1
            0x93, 0x03, // site 4, chr 2
            0x6c, 0x01, // site 5, chr 2
        ];
        let n_samples = 5usize;
        let n_variants = 6usize;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_gstats_resident_bed_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("toy");
        let mut bed_file = vec![0x6c, 0x1b, 0x01];
        bed_file.extend_from_slice(&bed_rows);
        std::fs::write(prefix.with_extension("bed"), bed_file).unwrap();
        std::fs::write(
            prefix.with_extension("fam"),
            (0..n_samples)
                .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
                .collect::<String>(),
        )
        .unwrap();
        std::fs::write(
            prefix.with_extension("bim"),
            (0..n_variants)
                .map(|i| {
                    let chr = if i < 4 { 1 } else { 2 };
                    format!(
                        "{chr}\tv{i}\t{:.1}\t{}\tA\tC\n",
                        (i + 1) as f64 / 10.0,
                        (i + 1) * 100
                    )
                })
                .collect::<String>(),
        )
        .unwrap();
        let prefix_str = prefix.to_string_lossy().to_string();
        let request = GstatsRequest {
            site_maf: true,
            site_miss: true,
            site_het: true,
            individual_miss: true,
            individual_het: true,
        };
        let sample_indices = [0usize, 2, 4];
        let sparse_sites = [0usize, 2, 4, 5];
        let contig_sites = [1usize, 2, 3];

        // Disk baselines (non-resident)
        let disk_site_only = compute_site_stats_unified_from_prefix(&prefix_str, 2).unwrap();
        let disk_full = compute_packed_stats_core(&prefix_str, request, None, None, 2).unwrap();
        let disk_sparse = compute_packed_stats_core(
            &prefix_str,
            request,
            Some(&sample_indices),
            Some(&sparse_sites),
            2,
        )
        .unwrap();
        let disk_contig = compute_packed_stats_core(
            &prefix_str,
            request,
            Some(&sample_indices),
            Some(&contig_sites),
            2,
        )
        .unwrap();
        let disk_ld_contig = compute_packed_ldscore(
            &prefix_str,
            LdscWindow::Bp(250),
            None,
            Some(&contig_sites),
            2,
        )
        .unwrap();
        let disk_ld_sparse = compute_packed_ldscore(
            &prefix_str,
            LdscWindow::Bp(250),
            Some(&sample_indices),
            Some(&sparse_sites),
            2,
        )
        .unwrap();

        // Preload ResidentPacked and verify zero-copy parity
        let (_entry, token) = crate::gload::load_resident_packed_bed(&prefix_str, 2).unwrap();
        resident_guard.register_token(token);

        let res_site_only = compute_site_stats_unified_from_prefix(&prefix_str, 2).unwrap();
        assert_eq!(res_site_only.0, disk_site_only.0);
        assert_eq!(res_site_only.1, disk_site_only.1);
        assert_eq!(res_site_only.2, disk_site_only.2);

        let assert_joint_eq =
            |lhs: (GstatsCombinedOutput, usize, usize),
             rhs: (GstatsCombinedOutput, usize, usize)| {
                assert_eq!(lhs.1, rhs.1);
                assert_eq!(lhs.2, rhs.2);
                assert_eq!(lhs.0.site_maf, rhs.0.site_maf);
                assert_eq!(lhs.0.site_miss, rhs.0.site_miss);
                assert_eq!(lhs.0.site_het, rhs.0.site_het);
                assert_eq!(lhs.0.individual_miss, rhs.0.individual_miss);
                assert_eq!(lhs.0.individual_het, rhs.0.individual_het);
            };

        let res_full = compute_packed_stats_core(&prefix_str, request, None, None, 2).unwrap();
        assert_joint_eq(res_full, disk_full);

        let res_sparse = compute_packed_stats_core(
            &prefix_str,
            request,
            Some(&sample_indices),
            Some(&sparse_sites),
            2,
        )
        .unwrap();
        assert_joint_eq(res_sparse, disk_sparse);

        let res_contig = compute_packed_stats_core(
            &prefix_str,
            request,
            Some(&sample_indices),
            Some(&contig_sites),
            2,
        )
        .unwrap();
        assert_joint_eq(res_contig, disk_contig);

        let res_ld_contig = compute_packed_ldscore(
            &prefix_str,
            LdscWindow::Bp(250),
            None,
            Some(&contig_sites),
            2,
        )
        .unwrap();
        assert_eq!(res_ld_contig.0, disk_ld_contig.0);
        assert_eq!(res_ld_contig.1, disk_ld_contig.1);
        assert_eq!(res_ld_contig.2, disk_ld_contig.2);

        let res_ld_sparse = compute_packed_ldscore(
            &prefix_str,
            LdscWindow::Bp(250),
            Some(&sample_indices),
            Some(&sparse_sites),
            2,
        )
        .unwrap();
        assert_eq!(res_ld_sparse.0, disk_ld_sparse.0);
        assert_eq!(res_ld_sparse.1, disk_ld_sparse.1);
        assert_eq!(res_ld_sparse.2, disk_ld_sparse.2);

        drop(_entry);
        drop(resident_guard);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn selection_dispatch_and_multiblock_fold_match_reference() {
        let mut resident_guard = crate::gload::lock_resident_test();
        let n_samples = 7usize;
        let n_variants = 2_500usize; // spans > 1 Rayon 2,048-SNP fold block
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut bed_rows = Vec::with_capacity(n_variants * bytes_per_snp);
        for v in 0..n_variants {
            let b0 = ((v * 37 + 13) & 0xff) as u8;
            // 3 samples in second byte (low 6 bits valid)
            let b1 = ((v * 53 + 7) & 0x3f) as u8;
            bed_rows.push(b0);
            bed_rows.push(b1);
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_gstats_dispatch_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("toy");
        let mut bed_file = vec![0x6c, 0x1b, 0x01];
        bed_file.extend_from_slice(&bed_rows);
        std::fs::write(prefix.with_extension("bed"), bed_file).unwrap();
        std::fs::write(
            prefix.with_extension("fam"),
            (0..n_samples)
                .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
                .collect::<String>(),
        )
        .unwrap();
        std::fs::write(
            prefix.with_extension("bim"),
            (0..n_variants)
                .map(|i| format!("1\tv{i}\t0.0\t{}\tA\tC\n", (i + 1) * 100))
                .collect::<String>(),
        )
        .unwrap();
        let pgen_dataset = TempPgenDataset::new(bed_rows.clone(), n_samples, n_variants);
        let bed_prefix = prefix.to_string_lossy().to_string();
        let pgen_path = pgen_dataset.pgen_path();

        let request = GstatsRequest {
            site_maf: true,
            site_miss: true,
            site_het: true,
            individual_miss: true,
            individual_het: true,
        };
        let sample_subset = [0usize, 2, 4, 6];
        // 1) Near-contiguous: 1 skipped SNP in the middle (2 runs -> read_contiguous_runs_into)
        let near_contig: Vec<usize> = (0..n_variants).filter(|&i| i != 1250).collect();
        // 2) High-density scattered: skip every 3rd SNP (many runs, span <= 4*len -> spanning window + copy_within)
        let dense_scattered: Vec<usize> = (0..n_variants).filter(|&i| i % 3 != 2).collect();
        // 3) Truly sparse: every 6th SNP (span > 4*len -> read_source_rows_sparse)
        let truly_sparse: Vec<usize> = (0..n_variants).step_by(6).collect();

        let assert_eq_out = |lhs: &GstatsCombinedOutput, rhs: &GstatsCombinedOutput| {
            assert_eq!(lhs.site_maf, rhs.site_maf);
            assert_eq!(lhs.site_miss, rhs.site_miss);
            assert_eq!(lhs.site_het, rhs.site_het);
            assert_eq!(lhs.individual_miss, rhs.individual_miss);
            assert_eq!(lhs.individual_het, rhs.individual_het);
        };

        let cases: [(&str, Option<&[usize]>, Option<&[usize]>); 5] = [
            ("full", None, None),
            ("near_contig_all_samples", None, Some(&near_contig)),
            (
                "near_contig_sub_samples",
                Some(&sample_subset),
                Some(&near_contig),
            ),
            (
                "dense_scattered",
                Some(&sample_subset),
                Some(&dense_scattered),
            ),
            ("truly_sparse", Some(&sample_subset), Some(&truly_sparse)),
        ];

        let mut refs = Vec::new();
        for (_name, s_idx, v_idx) in cases {
            let expected = compute_joint_stats_selected_core(
                &bed_rows,
                n_samples,
                n_variants,
                bytes_per_snp,
                request,
                s_idx,
                v_idx,
                2,
            )
            .unwrap();
            let (disk_bed, _, _) =
                compute_packed_stats_core(&bed_prefix, request, s_idx, v_idx, 2).unwrap();
            assert_eq_out(&disk_bed, &expected);
            let (disk_pgen, _, _) =
                compute_packed_stats_core(&pgen_path, request, s_idx, v_idx, 2).unwrap();
            assert_eq_out(&disk_pgen, &expected);
            refs.push(expected);
        }

        // Verify ResidentPacked matches all 5 cases (including multi-block fold + reduce)
        let (_entry, token) = crate::gload::load_resident_packed_bed(&bed_prefix, 2).unwrap();
        resident_guard.register_token(token);
        for ((_name, s_idx, v_idx), expected) in cases.iter().zip(refs.iter()) {
            let (res_bed, _, _) =
                compute_packed_stats_core(&bed_prefix, request, *s_idx, *v_idx, 2).unwrap();
            assert_eq_out(&res_bed, expected);
        }

        drop(_entry);
        drop(resident_guard);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
