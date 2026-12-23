// src/gmerge.rs
use pyo3::types::PyDict;
use pyo3::{prelude::*, BoundObject};

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, Read};
use std::path::Path;
use std::sync::{mpsc, Arc};

use rayon::prelude::*;
use rayon::ThreadPoolBuilder;

use crate::gfcore::{
    extract_vcf_sample_gt_code, extract_vcf_sample_gt_code_and_phase, find_vcf_gt_format_index,
    hmp_gt_bytes_to_code, infer_hmp_ref_alt_from_bytes, normalize_genotype_prefix,
    open_text_maybe_gz, parse_hmp_alleles_bytes, parse_i32_bytes_or_zero, process_snp_row,
    process_snp_row_with_stats_preserve_alt, read_bim,
    trim_ascii_bytes, trim_line_end_bytes, HmpSnpIter, RawTextChunkReader, SiteInfo,
};
use crate::gfreader::build_sample_selection;
use crate::gload::read_file_exact_at;
use crate::gwriter::{HmpWriter, PlinkBfileWriter, SampleRecord, VcfWriter};
use crate::pgen::{
    normalize_pgen_prefix, path_uses_pgen, read_psam_fid_iids, read_pvar_sites, PgenReader,
};
use crate::pgen_writer::{
    encode_hardcall_rows_parallel, encode_hardcall_rows_with_phase_parallel,
    encode_phase_track_from_het_states, HardcallRowMeta, PgenWriter,
};

// ============================================================
// Output format
// ============================================================

#[derive(Clone, Copy, Debug)]
enum OutFmt {
    Vcf,
    Hmp,
    Plink,
    Pgen,
}

fn is_vcf_path(s: &str) -> bool {
    let x = s.to_ascii_lowercase();
    x.ends_with(".vcf") || x.ends_with(".vcf.gz")
}

fn is_hmp_path(s: &str) -> bool {
    let x = s.to_ascii_lowercase();
    x.ends_with(".hmp") || x.ends_with(".hmp.gz")
}

fn has_dataset_prefix(name: &str) -> bool {
    let b = name.as_bytes();
    if b.len() < 3 || b[0] != b'D' {
        return false;
    }
    let mut i = 1usize;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    i > 1 && i < b.len() && b[i] == b'_'
}

fn infer_out_fmt(out: &str, out_fmt: &str) -> Result<OutFmt, String> {
    let f = out_fmt.to_ascii_lowercase();
    if f == "auto" {
        if is_vcf_path(out) {
            Ok(OutFmt::Vcf)
        } else if is_hmp_path(out) {
            Ok(OutFmt::Hmp)
        } else if out.to_ascii_lowercase().ends_with(".pgen") {
            Ok(OutFmt::Pgen)
        } else {
            Ok(OutFmt::Plink)
        }
    } else if f == "vcf" {
        Ok(OutFmt::Vcf)
    } else if f == "hmp" {
        Ok(OutFmt::Hmp)
    } else if f == "plink" || f == "bfile" || f == "bed" {
        Ok(OutFmt::Plink)
    } else if f == "pgen" || f == "pfile" {
        Ok(OutFmt::Pgen)
    } else {
        Err("out_fmt must be one of: auto, vcf, hmp, plink, pgen".to_string())
    }
}

fn write_pgen_site(
    writer: &mut PgenWriter,
    site: &SiteInfo,
    gref: &str,
    galt: &str,
    row_i8: &[i8],
) -> Result<(), String> {
    let fallback_id;
    let id = if site.snp.trim().is_empty() || site.snp.trim() == "." {
        fallback_id = format!("{}_{}", site.chrom, site.pos);
        fallback_id.as_str()
    } else {
        site.snp.trim()
    };
    let pos = u64::try_from(site.pos)
        .map_err(|_| format!("PGEN position {}:{} must be positive", site.chrom, site.pos))?;
    writer.write_hardcall_row(&site.chrom, pos, id, gref, galt, row_i8)
}

fn write_pgen_batch_parallel(
    py: Python<'_>,
    pool: &rayon::ThreadPool,
    writer: &mut PgenWriter,
    kept: &[(SiteInfo, String, String, Vec<i8>)],
) -> Result<(), String> {
    if kept.is_empty() {
        return Ok(());
    }
    let n_samples = kept[0].3.len();
    let fallback_ids: Vec<Option<String>> = kept
        .iter()
        .map(|(site, _, _, _)| {
            let trimmed = site.snp.trim();
            if trimmed.is_empty() || trimmed == "." {
                Some(format!("{}_{}", site.chrom, site.pos))
            } else {
                None
            }
        })
        .collect();
    let mut metas: Vec<HardcallRowMeta<'_>> = Vec::with_capacity(kept.len());
    for (idx, (site, gref, galt, _)) in kept.iter().enumerate() {
        let pos = u64::try_from(site.pos)
            .map_err(|_| format!("PGEN position {}:{} must be positive", site.chrom, site.pos))?;
        let id = fallback_ids[idx]
            .as_deref()
            .unwrap_or_else(|| site.snp.trim());
        metas.push(HardcallRowMeta {
            chrom: &site.chrom,
            pos,
            id,
            ref_allele: gref.as_str(),
            alt_allele: galt.as_str(),
        });
    }
    let start_variant_idx = writer.variant_count();
    let chunks = py.detach(|| {
        pool.install(|| {
            encode_hardcall_rows_parallel(n_samples, start_variant_idx, kept.len(), |i| {
                kept[i].3.as_slice()
            })
        })
    })?;
    writer.write_encoded_hardcall_chunks(&chunks, &metas)
}

fn write_pgen_batch_with_phase_parallel(
    py: Python<'_>,
    pool: &rayon::ThreadPool,
    writer: &mut PgenWriter,
    kept: &[(SiteInfo, String, String, Vec<i8>, Option<Vec<u8>>)],
) -> Result<(), String> {
    if kept.is_empty() {
        return Ok(());
    }
    let n_samples = kept[0].3.len();
    let fallback_ids: Vec<Option<String>> = kept
        .iter()
        .map(|(site, _, _, _, _)| {
            let trimmed = site.snp.trim();
            if trimmed.is_empty() || trimmed == "." {
                Some(format!("{}_{}", site.chrom, site.pos))
            } else {
                None
            }
        })
        .collect();
    let mut metas: Vec<HardcallRowMeta<'_>> = Vec::with_capacity(kept.len());
    for (idx, (site, gref, galt, _, _)) in kept.iter().enumerate() {
        let pos = u64::try_from(site.pos)
            .map_err(|_| format!("PGEN position {}:{} must be positive", site.chrom, site.pos))?;
        let id = fallback_ids[idx]
            .as_deref()
            .unwrap_or_else(|| site.snp.trim());
        metas.push(HardcallRowMeta {
            chrom: &site.chrom,
            pos,
            id,
            ref_allele: gref.as_str(),
            alt_allele: galt.as_str(),
        });
    }
    let start_variant_idx = writer.variant_count();
    let chunks = py.detach(|| {
        pool.install(|| {
            encode_hardcall_rows_with_phase_parallel(
                n_samples,
                start_variant_idx,
                kept.len(),
                |i| kept[i].3.as_slice(),
                |i| kept[i].4.as_deref(),
            )
        })
    })?;
    writer.write_encoded_hardcall_chunks(&chunks, &metas)
}

#[allow(clippy::too_many_arguments)]
fn decode_bed_row_bytes_to_i8_qc(
    snp_bytes: &[u8],
    n_input_samples: usize,
    selected_indices: &[usize],
    full_sample_selection: bool,
    gref: &mut String,
    galt: &mut String,
    maf_threshold: f32,
    max_missing_rate: f32,
    apply_het_filter: bool,
    het_threshold: f32,
) -> Option<Vec<i8>> {
    let n_out = if full_sample_selection {
        n_input_samples
    } else {
        selected_indices.len()
    };
    if n_out == 0 {
        return None;
    }
    let mut row_i8 = Vec::with_capacity(n_out);
    let mut non_missing: usize = 0;
    let mut alt_sum: usize = 0;
    let mut het_count: usize = 0;
    if full_sample_selection {
        let full_bytes = n_input_samples / 4;
        let rem = n_input_samples % 4;
        for &byte in &snp_bytes[..full_bytes] {
            for within in 0..4 {
                let code = (byte >> (within * 2)) & 0b11;
                let g = match code {
                    0b00 => {
                        non_missing += 1;
                        0i8
                    }
                    0b10 => {
                        non_missing += 1;
                        alt_sum += 1;
                        het_count += 1;
                        1i8
                    }
                    0b11 => {
                        non_missing += 1;
                        alt_sum += 2;
                        2i8
                    }
                    _ => -9i8,
                };
                row_i8.push(g);
            }
        }
        if rem > 0 {
            let byte = snp_bytes[full_bytes];
            for within in 0..rem {
                let code = (byte >> (within * 2)) & 0b11;
                let g = match code {
                    0b00 => {
                        non_missing += 1;
                        0i8
                    }
                    0b10 => {
                        non_missing += 1;
                        alt_sum += 1;
                        het_count += 1;
                        1i8
                    }
                    0b11 => {
                        non_missing += 1;
                        alt_sum += 2;
                        2i8
                    }
                    _ => -9i8,
                };
                row_i8.push(g);
            }
        }
    } else {
        for &samp_idx in selected_indices {
            if samp_idx >= n_input_samples {
                row_i8.push(-9i8);
                continue;
            }
            let byte = snp_bytes[samp_idx >> 2];
            let code = (byte >> ((samp_idx & 3) * 2)) & 0b11;
            let g = match code {
                0b00 => {
                    non_missing += 1;
                    0i8
                }
                0b10 => {
                    non_missing += 1;
                    alt_sum += 1;
                    het_count += 1;
                    1i8
                }
                0b11 => {
                    non_missing += 1;
                    alt_sum += 2;
                    2i8
                }
                _ => -9i8,
            };
            row_i8.push(g);
        }
    }

    let missing_rate = 1.0 - (non_missing as f64 / n_out as f64);
    if !crate::gfreader::rate_within_threshold(missing_rate, max_missing_rate) {
        return None;
    }
    if non_missing == 0 {
        if maf_threshold > 0.0 {
            return None;
        }
        return Some(row_i8);
    }
    if apply_het_filter {
        let het_rate = het_count as f64 / non_missing as f64;
        if !crate::gfreader::rate_within_threshold(het_rate, het_threshold) {
            return None;
        }
    }
    let alt_freq = alt_sum as f64 / (2.0 * non_missing as f64);
    if alt_freq > 0.5 {
        for g in row_i8.iter_mut() {
            if *g == 0 {
                *g = 2;
            } else if *g == 2 {
                *g = 0;
            }
        }
        std::mem::swap(gref, galt);
    }
    let maf = alt_freq.min(1.0 - alt_freq);
    if !crate::gfreader::maf_passes_threshold(maf, maf_threshold) {
        return None;
    }
    Some(row_i8)
}

fn normalize_snp_name_template(template: Option<String>) -> Result<Option<String>, String> {
    let Some(raw) = template else {
        return Ok(None);
    };
    let text = raw.trim().to_string();
    if text.is_empty() {
        return Err("snp_name_template must not be empty".to_string());
    }
    if text.chars().any(|ch| ch.is_whitespace()) {
        return Err("snp_name_template must not contain whitespace".to_string());
    }
    let has_brace_chr = text.contains("{chr}");
    let has_brace_pos = text.contains("{pos}");
    if has_brace_chr || has_brace_pos {
        if !(has_brace_chr && has_brace_pos) {
            return Err("snp_name_template must contain both {chr} and {pos}".to_string());
        }
        return Ok(Some(text));
    }
    if !(text.contains("chr") && text.contains("pos")) {
        return Err("snp_name_template must contain both chr and pos placeholders".to_string());
    }
    Ok(Some(text))
}

#[inline]
fn format_snp_name(template: &str, chrom: &str, pos: i32) -> String {
    let pos_txt = pos.to_string();
    if template.contains("{chr}") || template.contains("{pos}") {
        template
            .replace("{chr}", chrom)
            .replace("{pos}", pos_txt.as_str())
    } else {
        template
            .replace("chr", chrom)
            .replace("pos", pos_txt.as_str())
    }
}

#[inline]
fn apply_snp_name_template(site: &mut SiteInfo, snp_name_template: Option<&str>) {
    if let Some(template) = snp_name_template {
        site.snp = format_snp_name(template, &site.chrom, site.pos);
    }
}

// ============================================================
// Sample identity: (FID, IID)
// ============================================================

#[derive(Clone, Debug)]
struct SampleKey {
    fid: String,
    iid: String,
    father: String,
    mother: String,
    sex: String,
    phenotype: String,
}

impl SampleKey {
    /// VCF sample name.
    fn vcf_name(&self) -> String {
        self.iid.clone()
    }
}

impl SampleRecord for SampleKey {
    fn fid(&self) -> &str {
        &self.fid
    }

    fn iid(&self) -> &str {
        &self.iid
    }

    fn father_id(&self) -> &str {
        &self.father
    }

    fn mother_id(&self) -> &str {
        &self.mother
    }

    fn sex(&self) -> &str {
        &self.sex
    }

    fn phenotype(&self) -> &str {
        &self.phenotype
    }
}

#[derive(Clone, Debug)]
struct FamSample {
    fid: String,
    iid: String,
    father: String,
    mother: String,
    sex: String,
    phenotype: String,
}

// ============================================================
// Stats (PyO3-facing)
// ============================================================

#[pyclass]
#[derive(Clone, Debug)]
pub struct PyMergeStats {
    #[pyo3(get)]
    pub n_inputs: usize,
    #[pyo3(get)]
    pub out_fmt: String,
    #[pyo3(get)]
    pub out: String,

    #[pyo3(get)]
    pub sample_counts: Vec<usize>,
    #[pyo3(get)]
    pub n_samples_total: usize,

    #[pyo3(get)]
    pub n_sites_written: u64,
    #[pyo3(get)]
    pub n_sites_union_seen: u64,

    #[pyo3(get)]
    pub n_sites_dropped_multiallelic: u64,
    #[pyo3(get)]
    pub n_sites_dropped_non_snp: u64,
    #[pyo3(get)]
    pub n_sites_dropped_maf: u64,
    #[pyo3(get)]
    pub n_sites_dropped_geno: u64,

    #[pyo3(get)]
    pub per_input_present_sites: Vec<u64>,
    #[pyo3(get)]
    pub per_input_unaligned_sites: Vec<u64>,
    #[pyo3(get)]
    pub per_input_absent_sites: Vec<u64>,
}

#[pymethods]
impl PyMergeStats {
    pub fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py).into_bound();
        d.set_item("n_inputs", self.n_inputs)?;
        d.set_item("out_fmt", &self.out_fmt)?;
        d.set_item("out", &self.out)?;
        d.set_item("sample_counts", self.sample_counts.clone())?;
        d.set_item("n_samples_total", self.n_samples_total)?;
        d.set_item("n_sites_written", self.n_sites_written)?;
        d.set_item("n_sites_union_seen", self.n_sites_union_seen)?;
        d.set_item(
            "n_sites_dropped_multiallelic",
            self.n_sites_dropped_multiallelic,
        )?;
        d.set_item("n_sites_dropped_non_snp", self.n_sites_dropped_non_snp)?;
        d.set_item("n_sites_dropped_maf", self.n_sites_dropped_maf)?;
        d.set_item("n_sites_dropped_geno", self.n_sites_dropped_geno)?;
        d.set_item(
            "per_input_present_sites",
            self.per_input_present_sites.clone(),
        )?;
        d.set_item(
            "per_input_unaligned_sites",
            self.per_input_unaligned_sites.clone(),
        )?;
        d.set_item(
            "per_input_absent_sites",
            self.per_input_absent_sites.clone(),
        )?;
        Ok(d)
    }
}

// ============================================================
// Conversion stats (PyO3-facing)
// ============================================================

#[pyclass]
#[derive(Clone, Debug)]
pub struct PyConvertStats {
    #[pyo3(get)]
    pub input: String,
    #[pyo3(get)]
    pub out_fmt: String,
    #[pyo3(get)]
    pub out: String,

    #[pyo3(get)]
    pub n_samples: usize,
    #[pyo3(get)]
    pub n_sites_seen: u64,
    #[pyo3(get)]
    pub n_sites_written: u64,
    #[pyo3(get)]
    pub n_sites_dropped_multiallelic: u64,
    #[pyo3(get)]
    pub n_sites_dropped_non_snp: u64,
}

#[pymethods]
impl PyConvertStats {
    pub fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py).into_bound();
        d.set_item("input", &self.input)?;
        d.set_item("out_fmt", &self.out_fmt)?;
        d.set_item("out", &self.out)?;
        d.set_item("n_samples", self.n_samples)?;
        d.set_item("n_sites_seen", self.n_sites_seen)?;
        d.set_item("n_sites_written", self.n_sites_written)?;
        d.set_item(
            "n_sites_dropped_multiallelic",
            self.n_sites_dropped_multiallelic,
        )?;
        d.set_item("n_sites_dropped_non_snp", self.n_sites_dropped_non_snp)?;
        Ok(d)
    }
}

// ============================================================
// Allele helpers (biallelic A/C/G/T only; allow swap + strand complement)
// ============================================================

#[inline]
fn is_acgt(a: &str) -> bool {
    matches!(a, "A" | "C" | "G" | "T")
}

#[inline]
fn complement_base(a: &str) -> Option<&'static str> {
    match a {
        "A" => Some("T"),
        "T" => Some("A"),
        "C" => Some("G"),
        "G" => Some("C"),
        _ => None,
    }
}

/// Return Some((REF,ALT)) if it is a clean biallelic SNP A/C/G/T.
/// Return None for multiallelic (contains comma), indel/SV (len != 1), invalid.
#[inline]
fn normalize_biallelic_snp(ref_a: &str, alt_a: &str) -> Option<(String, String)> {
    if ref_a.contains(',') || alt_a.contains(',') {
        return None;
    }
    if ref_a.len() != 1 || alt_a.len() != 1 {
        return None;
    }
    let r = ref_a.to_ascii_uppercase();
    let a = alt_a.to_ascii_uppercase();
    if !is_acgt(&r) || !is_acgt(&a) || r == a {
        return None;
    }
    Some((r, a))
}

/// Return Some((REF,ALT)) for a biallelic variant.
/// - snps_only=true : keep only SNP A/C/G/T.
/// - snps_only=false: keep non-SNP biallelic variants as well (e.g. indels),
///   while still dropping multiallelic/invalid rows.
/// - REF==ALT monomorphic rows are retained and can be filtered downstream
///   by MAF/missingness thresholds.
#[inline]
fn normalize_biallelic_variant(
    ref_a: &str,
    alt_a: &str,
    snps_only: bool,
) -> Option<(String, String)> {
    if ref_a.contains(',') || alt_a.contains(',') {
        return None;
    }
    let r = ref_a.trim().to_ascii_uppercase();
    let a = alt_a.trim().to_ascii_uppercase();
    if r.is_empty() || a.is_empty() || r == "." || a == "." {
        return None;
    }
    if snps_only {
        if r.len() != 1 || a.len() != 1 {
            return None;
        }
        if !is_acgt(&r) || !is_acgt(&a) {
            return None;
        }
    }
    Some((r, a))
}

#[derive(Clone, Copy, Debug)]
enum AlleleMap {
    Identity,
    Swap,
    StrandIdentity,
    StrandSwap,
}

fn infer_map(dref: &str, dalt: &str, gref: &str, galt: &str) -> Option<AlleleMap> {
    // Honor the explicit allele labels and their order first. Palindromic
    // pairs are ambiguous only when strand-complement inference is needed.
    if dref == gref && dalt == galt {
        return Some(AlleleMap::Identity);
    }
    if dref == galt && dalt == gref {
        return Some(AlleleMap::Swap);
    }

    if is_palindromic_pair(dref, dalt) || is_palindromic_pair(gref, galt) {
        return None;
    }

    let cr = complement_base(dref)?;
    let ca = complement_base(dalt)?;
    if cr == gref && ca == galt {
        return Some(AlleleMap::StrandIdentity);
    }
    if cr == galt && ca == gref {
        return Some(AlleleMap::StrandSwap);
    }
    None
}

#[inline]
fn is_palindromic_pair(a: &str, b: &str) -> bool {
    matches!((a, b), ("A", "T") | ("T", "A") | ("C", "G") | ("G", "C"))
}

#[inline]
fn apply_map_dosage(g: f32, amap: AlleleMap) -> f32 {
    if g < 0.0 {
        return g;
    }
    match amap {
        AlleleMap::Identity | AlleleMap::StrandIdentity => g,
        AlleleMap::Swap | AlleleMap::StrandSwap => 2.0 - g,
    }
}


#[inline]
fn dosage_to_i8_rounded(g: f32) -> i8 {
    if g < 0.0 {
        return -9;
    }
    let mut v = g.round() as i32;
    if v < 0 {
        v = 0;
    } else if v > 2 {
        v = 2;
    }
    match v {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => -9,
    }
}

#[cfg(test)]
mod tests {
    use super::{infer_map, AlleleMap};

    #[test]
    fn palindromic_alleles_are_mapped_by_exact_order() {
        assert!(matches!(
            infer_map("A", "T", "A", "T"),
            Some(AlleleMap::Identity)
        ));
        assert!(matches!(
            infer_map("A", "T", "T", "A"),
            Some(AlleleMap::Swap)
        ));
        assert!(matches!(
            infer_map("C", "G", "C", "G"),
            Some(AlleleMap::Identity)
        ));
        assert!(matches!(
            infer_map("C", "G", "G", "C"),
            Some(AlleleMap::Swap)
        ));
    }

    #[test]
    fn different_palindromic_pairs_remain_unaligned() {
        assert!(infer_map("A", "T", "C", "G").is_none());
    }

    #[test]
    fn non_palindromic_strand_mapping_remains_supported() {
        assert!(matches!(
            infer_map("A", "C", "T", "G"),
            Some(AlleleMap::StrandIdentity)
        ));
        assert!(matches!(
            infer_map("A", "C", "G", "T"),
            Some(AlleleMap::StrandSwap)
        ));
    }

    #[test]
    fn fast_text_vcf_and_hmp_parsers_match_plink_and_pgen_with_allele_flip() {
        // VCF line with alt_freq > 0.5 (1/1, 1/1, 0/1, ./., 0/0) -> alt_sum=5, non_missing=4 -> freq=0.625 -> flip!
        let vcf_line = b"1\t100\trs1\tA\tG\t.\tPASS\t.\tDP:GT\t10:1/1\t20:1|1\t30:0/1\t40:./.\t50:0|0";
        let plink_out = super::process_vcf_bytes_for_plink_output(
            vcf_line, 5, &[], true, true, 0.0, 1.0, false, false, 1.0,
        );
        let pgen_out = super::process_vcf_bytes_for_pgen_output(
            vcf_line, 5, &[], true, true, 0.0, 1.0, false, false, 1.0, false, false,
        );
        match (plink_out, pgen_out) {
            (
                super::PackedPlinkRowOutcome::Keep {
                    gref: p_ref,
                    galt: p_alt,
                    row_bed,
                    ..
                },
                super::TextI8RowOutcome::Keep {
                    gref: g_ref,
                    galt: g_alt,
                    row_i8,
                    phase_track,
                    ..
                },
            ) => {
                assert_eq!((p_ref.as_str(), p_alt.as_str()), ("G", "A"));
                assert_eq!((g_ref.as_str(), g_alt.as_str()), ("G", "A"));
                assert_eq!(row_i8, vec![0, 0, 1, -9, 2]);
                assert!(phase_track.is_none());
                // Check packed BED bytes match flipped row_i8: [0(00), 0(00), 1(10), miss(01)] -> 0b01_10_00_00 = 0x60; [2(11), pad(01), pad(01), pad(01)] -> 0b01_01_01_11 = 0x57
                assert_eq!(row_bed, vec![0x60, 0x57]);
            }
            _ => panic!("expected VCF Keep outcomes"),
        }

        // HMP line with identical genotypes (GG, GG, R, NN, AA)
        let hmp_line = b"rs1\tA/G\t1\t100\t+\t.\t.\t.\t.\t.\t.\tGG\tGG\tR\tNN\tAA";
        let hmp_plink = super::process_hmp_bytes_for_plink_output(
            hmp_line, 5, &[], true, true, 0.0, 1.0, false, false, 1.0,
        );
        let hmp_pgen = super::process_hmp_bytes_for_pgen_output(
            hmp_line, 5, &[], true, true, 0.0, 1.0, false, false, 1.0, false,
        );
        match (hmp_plink, hmp_pgen) {
            (
                super::PackedPlinkRowOutcome::Keep {
                    gref: p_ref,
                    galt: p_alt,
                    row_bed,
                    ..
                },
                super::TextI8RowOutcome::Keep {
                    gref: g_ref,
                    galt: g_alt,
                    row_i8,
                    phase_track,
                    ..
                },
            ) => {
                assert_eq!((p_ref.as_str(), p_alt.as_str()), ("G", "A"));
                assert_eq!((g_ref.as_str(), g_alt.as_str()), ("G", "A"));
                assert_eq!(row_i8, vec![0, 0, 1, -9, 2]);
                assert!(phase_track.is_none());
                assert_eq!(row_bed, vec![0x60, 0x57]);
            }
            _ => panic!("expected HMP Keep outcomes"),
        }
    }

    #[test]
    fn fast_text_pgen_preserve_alt_orientation_and_phase() {
        // alt_freq > 0.5 (1|1, 1|1, 0|1, 1|0, 0/1) -> with preserve_alt_orientation=true,
        // REF/ALT stay A/G, genotypes stay [2, 2, 1, 1, 1], and phase preserves mixed hets.
        let vcf_phased =
            b"1\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t1|1\t1|1\t0|1\t1|0\t0/1";
        match super::process_vcf_bytes_for_pgen_output(
            vcf_phased, 5, &[], true, true, 0.0, 1.0, false, false, 1.0, true, true,
        ) {
            super::TextI8RowOutcome::Keep {
                gref,
                galt,
                row_i8,
                phase_track,
                ..
            } => {
                assert_eq!((gref.as_str(), galt.as_str()), ("A", "G"));
                assert_eq!(row_i8, vec![2, 2, 1, 1, 1]);
                // 3 hets: [0|1 (phased 0), 1|0 (phased 1), 0/1 (unphased)]
                // presence byte: bit0=1 (mixed), bit1=1 (het0 phased), bit2=1 (het1 phased), bit3=0 -> 0b0000_0111
                // orientation byte: bit0=0 (het0 is 0|1), bit1=1 (het1 is 1|0) -> 0b0000_0010
                assert_eq!(phase_track, Some(vec![0b0000_0111, 0b0000_0010]));
            }
            _ => panic!("expected VCF Keep outcome"),
        }

        // Same row with preserve_alt_orientation=false, preserve_phase=true -> flips REF/ALT
        // AND flips 0|1 <-> 1|0 so phase orientation byte becomes 0b0000_0001.
        match super::process_vcf_bytes_for_pgen_output(
            vcf_phased, 5, &[], true, true, 0.0, 1.0, false, false, 1.0, false, true,
        ) {
            super::TextI8RowOutcome::Keep {
                gref,
                galt,
                row_i8,
                phase_track,
                ..
            } => {
                assert_eq!((gref.as_str(), galt.as_str()), ("G", "A"));
                assert_eq!(row_i8, vec![0, 0, 1, 1, 1]);
                assert_eq!(phase_track, Some(vec![0b0000_0111, 0b0000_0001]));
            }
            _ => panic!("expected VCF Keep outcome"),
        }

        // Unphased VCF row with preserve_phase=true -> phase_track is None (zero overhead).
        let vcf_unphased =
            b"1\t200\trs2\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1\t1/0\t1/1\t./.";
        match super::process_vcf_bytes_for_pgen_output(
            vcf_unphased, 5, &[], true, true, 0.0, 1.0, false, false, 1.0, true, true,
        ) {
            super::TextI8RowOutcome::Keep { phase_track, .. } => {
                assert!(phase_track.is_none());
            }
            _ => panic!("expected VCF Keep outcome"),
        }

        // HMP row with alt_freq > 0.5 and preserve_alt_orientation=true keeps A/G & [2, 2, 1, -9, 0].
        let hmp_line = b"rs1\tA/G\t1\t100\t+\t.\t.\t.\t.\t.\t.\tGG\tGG\tR\tNN\tAA";
        match super::process_hmp_bytes_for_pgen_output(
            hmp_line, 5, &[], true, true, 0.0, 1.0, false, false, 1.0, true,
        ) {
            super::TextI8RowOutcome::Keep {
                gref,
                galt,
                row_i8,
                phase_track,
                ..
            } => {
                assert_eq!((gref.as_str(), galt.as_str()), ("A", "G"));
                assert_eq!(row_i8, vec![2, 2, 1, -9, 0]);
                assert!(phase_track.is_none());
            }
            _ => panic!("expected HMP Keep outcome"),
        }
    }
}

// ============================================================
// Chrom/pos ordering for k-way merge
// ============================================================

fn chrom_ord_key(chrom: &str) -> (u8, i32, String) {
    let c = chrom.trim();
    let lower = c.trim_start_matches("chr").trim_start_matches("Chr");
    if let Ok(v) = lower.parse::<i32>() {
        (0, v, String::new())
    } else {
        (1, i32::MAX, c.to_string())
    }
}

fn cmp_site(a: &SiteInfo, b: &SiteInfo) -> Ordering {
    let ka = chrom_ord_key(&a.chrom);
    let kb = chrom_ord_key(&b.chrom);
    match ka.cmp(&kb) {
        Ordering::Equal => a.pos.cmp(&b.pos),
        other => other,
    }
}

// ============================================================
// Raw iterators (NO process_snp_row flipping/imputation)
// ============================================================

struct BedSnpIterRaw {
    samples: Vec<String>,
    sample_metadata: Vec<FamSample>,
    sites: Vec<SiteInfo>,
    bed_file: File,
    n_samples: usize,
    bytes_per_snp: usize,
    cur: usize,
}

impl BedSnpIterRaw {
    fn new(prefix: &str) -> Result<Self, String> {
        let prefix = normalize_genotype_prefix(prefix);
        let prefix = prefix.as_str();
        let sample_metadata = read_fam_records(prefix)?;
        let samples = sample_metadata
            .iter()
            .map(|sample| sample.iid.clone())
            .collect::<Vec<_>>();
        let sites = read_bim(prefix)?;
        for (idx, pair) in sites.windows(2).enumerate() {
            if cmp_site(&pair[1], &pair[0]) == Ordering::Less {
                return Err(format!(
                    "{prefix}.bim is not sorted by chromosome/position at row {}: {}:{} follows {}:{}",
                    idx + 2,
                    pair[1].chrom,
                    pair[1].pos,
                    pair[0].chrom,
                    pair[0].pos
                ));
            }
        }
        let n_samples = samples.len();

        let bed_path = format!("{prefix}.bed");
        let mut bed_file = File::open(&bed_path).map_err(|e| e.to_string())?;
        let file_len = bed_file.metadata().map_err(|e| e.to_string())?.len();
        if file_len < 3 {
            return Err("BED too small".into());
        }
        let mut header = [0u8; 3];
        bed_file
            .read_exact(&mut header)
            .map_err(|e| e.to_string())?;
        if header != [0x6C, 0x1B, 0x01] {
            return Err("Only SNP-major BED supported".into());
        }

        let bytes_per_snp = (n_samples + 3) / 4;
        Ok(Self {
            samples,
            sample_metadata,
            sites,
            bed_file,
            n_samples,
            bytes_per_snp,
            cur: 0,
        })
    }

    fn sample_ids(&self) -> &[String] {
        &self.samples
    }
    fn n_samples(&self) -> usize {
        self.n_samples
    }

    fn decode_row(&self, snp_idx: usize) -> Vec<f32> {
        let offset = 3u64 + (snp_idx * self.bytes_per_snp) as u64;
        let mut snp_bytes = vec![0u8; self.bytes_per_snp];
        read_file_exact_at(&self.bed_file, &mut snp_bytes, offset)
            .expect("BED row offset out of bounds during gmerge");

        let mut row: Vec<f32> = vec![-9.0; self.n_samples];
        for (byte_idx, byte) in snp_bytes.iter().enumerate() {
            for within in 0..4 {
                let samp_idx = byte_idx * 4 + within;
                if samp_idx >= self.n_samples {
                    break;
                }
                let code = (byte >> (within * 2)) & 0b11;
                row[samp_idx] = match code {
                    0b00 => 0.0,
                    0b10 => 1.0,
                    0b11 => 2.0,
                    0b01 => -9.0,
                    _ => -9.0,
                };
            }
        }
        row
    }

    fn next_snp(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        if self.cur >= self.sites.len() {
            return None;
        }
        let idx = self.cur;
        self.cur += 1;
        let site = self.sites[idx].clone();
        let row = self.decode_row(idx);
        Some((row, site))
    }
}

fn read_fam_records(prefix: &str) -> Result<Vec<FamSample>, String> {
    let prefix = normalize_genotype_prefix(prefix);
    let fam_path = format!("{prefix}.fam");
    let file = File::open(&fam_path).map_err(|e| format!("{fam_path}: {e}"))?;
    let mut samples = Vec::new();
    for (line_idx, line) in std::io::BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("{fam_path}:{}: {e}", line_idx + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let fid = fields
            .next()
            .ok_or_else(|| format!("{fam_path}:{}: missing FID", line_idx + 1))?;
        let iid = fields
            .next()
            .ok_or_else(|| format!("{fam_path}:{}: missing IID", line_idx + 1))?;
        let father = fields.next().unwrap_or("0");
        let mother = fields.next().unwrap_or("0");
        let sex = fields.next().unwrap_or("1");
        let phenotype = fields.next().unwrap_or("-9");
        samples.push(FamSample {
            fid: fid.to_string(),
            iid: iid.to_string(),
            father: father.to_string(),
            mother: mother.to_string(),
            sex: sex.to_string(),
            phenotype: phenotype.to_string(),
        });
    }
    if samples.is_empty() {
        return Err(format!("{fam_path}: no samples found"));
    }
    Ok(samples)
}

struct VcfSnpIterRaw {
    samples: Vec<String>,
    reader: Box<dyn BufRead + Send>,
    finished: bool,
}

impl VcfSnpIterRaw {
    fn new(path: &str) -> Result<Self, String> {
        let p = Path::new(path);
        let mut reader = open_text_maybe_gz(p)?;

        // parse header
        let mut header_line = String::new();
        let samples: Vec<String>;
        loop {
            header_line.clear();
            let n = reader
                .read_line(&mut header_line)
                .map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("No #CHROM header found in VCF".into());
            }
            if header_line.starts_with("#CHROM") {
                let parts: Vec<_> = header_line.trim_end().split('\t').collect();
                if parts.len() < 10 {
                    return Err("#CHROM header too short".into());
                }
                samples = parts[9..].iter().map(|s| s.to_string()).collect();
                break;
            }
        }

        Ok(Self {
            samples,
            reader,
            finished: false,
        })
    }

    fn sample_ids(&self) -> &[String] {
        &self.samples
    }
    fn n_samples(&self) -> usize {
        self.samples.len()
    }

    fn next_snp(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        if self.finished {
            return None;
        }

        let mut line = Vec::with_capacity(self.samples.len().saturating_mul(4).max(256));
        loop {
            line.clear();
            let n = self.reader.read_until(b'\n', &mut line).ok()?;
            if n == 0 {
                self.finished = true;
                return None;
            }
            let trimmed = trim_line_end_bytes(&line);
            if trimmed.is_empty() || trimmed[0] == b'#' {
                continue;
            }

            let mut it = trimmed.split(|&b| b == b'\t');
            let chrom_b = it.next()?;
            let pos_b = it.next()?;
            let id_b = it.next()?;
            let ref_b = it.next()?;
            let alt_b = it.next()?;
            let _qual = it.next()?;
            let _filt = it.next()?;
            let _info = it.next()?;
            let Some(format_b) = it.next() else {
                continue;
            };
            let Some(gt_idx) = find_vcf_gt_format_index(format_b) else {
                continue;
            };

            let chrom = String::from_utf8_lossy(chrom_b).into_owned();
            let pos = parse_i32_bytes_or_zero(pos_b);
            let id_trimmed = trim_ascii_bytes(id_b);
            let snp = if !id_trimmed.is_empty() && id_trimmed != b"." {
                String::from_utf8_lossy(id_trimmed).into_owned()
            } else {
                format!("{}_{}", chrom, String::from_utf8_lossy(pos_b))
            };
            let site = SiteInfo {
                chrom,
                pos,
                snp,
                ref_allele: String::from_utf8_lossy(ref_b).into_owned(),
                alt_allele: String::from_utf8_lossy(alt_b).into_owned(),
            };

            let mut row: Vec<f32> = Vec::with_capacity(self.samples.len());
            for sample_b in it {
                let code = extract_vcf_sample_gt_code(sample_b, gt_idx);
                row.push(if code < 0 { -9.0 } else { code as f32 });
            }
            if row.is_empty() {
                continue;
            }
            return Some((row, site));
        }
    }
}

struct HmpSnpIterRaw {
    samples: Vec<String>,
    inner: HmpSnpIter,
}

impl HmpSnpIterRaw {
    fn new(path: &str) -> Result<Self, String> {
        let inner = HmpSnpIter::new_with_fill(path, 0.0, 1.0, false, false, 0.02)?;
        let samples = inner.samples.clone();
        Ok(Self { samples, inner })
    }

    fn sample_ids(&self) -> &[String] {
        &self.samples
    }

    fn n_samples(&self) -> usize {
        self.samples.len()
    }

    fn next_snp(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        self.inner.next_snp_raw()
    }
}

const fn build_bed_flip_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut out = 0u8;
        let mut lane = 0usize;
        while lane < 4 {
            let shift = lane * 2;
            let code = ((byte as u8) >> shift) & 0b11;
            let flipped = match code {
                0b00 => 0b11,
                0b11 => 0b00,
                other => other,
            };
            out |= flipped << shift;
            lane += 1;
        }
        lut[byte] = out;
        byte += 1;
    }
    lut
}

const BED_FLIP_LUT: [u8; 256] = build_bed_flip_lut();

/// Open `RawTextChunkReader`, advance past the VCF `#CHROM` or HapMap header
/// line, and push any remaining bytes of the first chunk back into the reader's
/// carry buffer so variant streaming begins immediately after the header.
fn open_raw_text_reader_skip_header(
    path: &str,
    is_vcf: bool,
    pool: Option<&rayon::ThreadPool>,
) -> Result<RawTextChunkReader, String> {
    let mut reader = RawTextChunkReader::open(Path::new(path))?;
    loop {
        let Some(chunk) = reader.next_chunk(pool, 512 * 1024)? else {
            return Err(if is_vcf {
                "No #CHROM header found in VCF".to_string()
            } else {
                "No HapMap header found".to_string()
            });
        };
        let mut pos = 0usize;
        while pos < chunk.len() {
            let rel_nl = chunk[pos..].iter().position(|&b| b == b'\n');
            let line_end = match rel_nl {
                Some(off) => pos + off,
                None => chunk.len(),
            };
            let next_pos = match rel_nl {
                Some(off) => pos + off + 1,
                None => chunk.len(),
            };
            let line = trim_line_end_bytes(&chunk[pos..line_end]);
            if is_vcf {
                if line.starts_with(b"#CHROM") {
                    reader.push_carry(&chunk[next_pos..]);
                    return Ok(reader);
                }
            } else {
                let trimmed = trim_ascii_bytes(line);
                if !trimmed.is_empty() && trimmed[0] != b'#' {
                    let tab_cols = trimmed.split(|&b| b == b'\t').count();
                    let cols = if tab_cols >= 12 {
                        tab_cols
                    } else {
                        trimmed
                            .split(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                            .filter(|s| !s.is_empty())
                            .count()
                    };
                    if cols < 12 {
                        return Err("Malformed HapMap header: expected >=12 columns".to_string());
                    }
                    reader.push_carry(&chunk[next_pos..]);
                    return Ok(reader);
                }
            }
            pos = next_pos;
        }
    }
}

fn spawn_text_chunk_producer(
    mut reader: RawTextChunkReader,
    pool: Option<Arc<rayon::ThreadPool>>,
    target_chunk_bytes: usize,
) -> (mpsc::Receiver<Result<Vec<u8>, String>>, std::thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::sync_channel::<Result<Vec<u8>, String>>(3);
    let handle = std::thread::spawn(move || loop {
        match reader.next_chunk(pool.as_deref(), target_chunk_bytes) {
            Ok(Some(chunk)) => {
                if tx.send(Ok(chunk)).is_err() {
                    break;
                }
            }
            Ok(None) => break,
            Err(err) => {
                let _ = tx.send(Err(err));
                break;
            }
        }
    });
    (rx, handle)
}

#[inline]
fn apply_hardcall_qc_stats(
    n_out: usize,
    non_missing: usize,
    alt_sum: usize,
    het_count: usize,
    maf_f32: f32,
    geno_f32: f32,
    apply_het_filter: bool,
    het_f32: f32,
) -> Option<bool> {
    if n_out == 0 {
        return None;
    }
    let missing_rate = 1.0 - (non_missing as f64 / n_out as f64);
    if !crate::gfreader::rate_within_threshold(missing_rate, geno_f32) {
        return None;
    }
    if non_missing == 0 {
        return if maf_f32 > 0.0 { None } else { Some(false) };
    }
    if apply_het_filter {
        let het_rate = het_count as f64 / non_missing as f64;
        if !crate::gfreader::rate_within_threshold(het_rate, het_f32) {
            return None;
        }
    }
    let alt_freq = alt_sum as f64 / (2.0 * non_missing as f64);
    let maf = alt_freq.min(1.0 - alt_freq);
    if !crate::gfreader::maf_passes_threshold(maf, maf_f32) {
        return None;
    }
    Some(alt_freq > 0.5)
}

#[inline]
fn hardcall_code_to_plink2bits(code: i8) -> u8 {
    match code {
        0 => 0b00,
        1 => 0b10,
        2 => 0b11,
        _ => 0b01,
    }
}

struct PgenSnpIterRaw {
    samples: Vec<String>,
    sample_metadata: Vec<FamSample>,
    sites: Vec<SiteInfo>,
    reader: PgenReader,
    n_samples: usize,
    cur: usize,
    buf_start: usize,
    buf_rows: usize,
    buf_f32: Vec<f32>,
}

impl PgenSnpIterRaw {
    fn new(path_or_prefix: &str) -> Result<Self, String> {
        let prefix = normalize_pgen_prefix(path_or_prefix);
        let fid_iids = read_psam_fid_iids(&prefix)?;
        let mut sample_metadata = Vec::with_capacity(fid_iids.len());
        let mut samples = Vec::with_capacity(fid_iids.len());
        for (fid, iid) in fid_iids {
            samples.push(iid.clone());
            sample_metadata.push(FamSample {
                fid,
                iid,
                father: "0".to_string(),
                mother: "0".to_string(),
                sex: "1".to_string(),
                phenotype: "-9".to_string(),
            });
        }
        let n_samples = samples.len();
        let pgen_sites = read_pvar_sites(&prefix)?;
        let sites = pgen_sites
            .into_iter()
            .map(|s| {
                let snp = if s.id.trim().is_empty() || s.id.trim() == "." {
                    format!("{}_{}", s.chrom, s.pos)
                } else {
                    s.id
                };
                SiteInfo {
                    chrom: s.chrom,
                    pos: s.pos,
                    snp,
                    ref_allele: s.ref_allele,
                    alt_allele: s.alt_allele,
                }
            })
            .collect::<Vec<_>>();
        let pgen_path = format!("{prefix}.pgen");
        let reader = PgenReader::open(Path::new(&pgen_path), n_samples, sites.len())?;
        Ok(Self {
            samples,
            sample_metadata,
            sites,
            reader,
            n_samples,
            cur: 0,
            buf_start: 0,
            buf_rows: 0,
            buf_f32: Vec::new(),
        })
    }

    fn sample_ids(&self) -> &[String] {
        &self.samples
    }

    fn n_samples(&self) -> usize {
        self.n_samples
    }

    fn next_snp(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        if self.cur >= self.sites.len() {
            return None;
        }
        if self.cur >= self.buf_start + self.buf_rows {
            let block_rows = ((16 * 1024 * 1024)
                / (self.n_samples.max(1) * std::mem::size_of::<f32>()))
            .clamp(1, 4096);
            let want = block_rows.min(self.sites.len() - self.cur);
            self.buf_f32.resize(want * self.n_samples, 0.0);
            let got = self
                .reader
                .read_source_block_f32(self.cur, want, &mut self.buf_f32)
                .ok()?;
            if got == 0 {
                return None;
            }
            self.buf_start = self.cur;
            self.buf_rows = got;
        }
        let local = self.cur - self.buf_start;
        let start = local * self.n_samples;
        let row = self.buf_f32[start..start + self.n_samples].to_vec();
        let site = self.sites[self.cur].clone();
        self.cur += 1;
        Some((row, site))
    }
}

enum InputIter {
    Bed(BedSnpIterRaw),
    Pgen(PgenSnpIterRaw),
    Vcf(VcfSnpIterRaw),
    Hmp(HmpSnpIterRaw),
}

impl InputIter {
    fn new(path_or_prefix: &str) -> Result<Self, String> {
        if is_vcf_path(path_or_prefix) {
            Ok(InputIter::Vcf(VcfSnpIterRaw::new(path_or_prefix)?))
        } else if is_hmp_path(path_or_prefix) {
            Ok(InputIter::Hmp(HmpSnpIterRaw::new(path_or_prefix)?))
        } else if path_uses_pgen(path_or_prefix) {
            Ok(InputIter::Pgen(PgenSnpIterRaw::new(path_or_prefix)?))
        } else {
            // Treat input as a PLINK prefix (or canonical .bed/.bim/.fam path).
            // Normalizing only known PLINK suffixes preserves prefixes containing dots,
            // e.g. "geno/DH.10k".
            let prefix = normalize_genotype_prefix(path_or_prefix);
            let bed = format!("{prefix}.bed");
            let bim = format!("{prefix}.bim");
            let fam = format!("{prefix}.fam");
            if !(Path::new(&bed).exists() && Path::new(&bim).exists() && Path::new(&fam).exists()) {
                return Err(format!(
                    "PLINK prefix not found or missing .bed/.bim/.fam: {path_or_prefix}"
                ));
            }
            Ok(InputIter::Bed(BedSnpIterRaw::new(&prefix)?))
        }
    }

    fn sample_ids(&self) -> &[String] {
        match self {
            InputIter::Bed(it) => it.sample_ids(),
            InputIter::Pgen(it) => it.sample_ids(),
            InputIter::Vcf(it) => it.sample_ids(),
            InputIter::Hmp(it) => it.sample_ids(),
        }
    }

    fn sample_metadata(&self) -> Option<&[FamSample]> {
        match self {
            InputIter::Bed(it) => Some(&it.sample_metadata),
            InputIter::Pgen(it) => Some(&it.sample_metadata),
            InputIter::Vcf(_) | InputIter::Hmp(_) => None,
        }
    }

    fn n_samples(&self) -> usize {
        match self {
            InputIter::Bed(it) => it.n_samples(),
            InputIter::Pgen(it) => it.n_samples(),
            InputIter::Vcf(it) => it.n_samples(),
            InputIter::Hmp(it) => it.n_samples(),
        }
    }

    fn n_sites_hint(&self) -> usize {
        match self {
            InputIter::Bed(it) => it.sites.len(),
            InputIter::Pgen(it) => it.sites.len(),
            InputIter::Vcf(_) | InputIter::Hmp(_) => 0usize,
        }
    }

    fn next_snp(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        match self {
            InputIter::Bed(it) => it.next_snp(),
            InputIter::Pgen(it) => it.next_snp(),
            InputIter::Vcf(it) => it.next_snp(),
            InputIter::Hmp(it) => it.next_snp(),
        }
    }
}

enum RowOutcome {
    Keep {
        site: SiteInfo,
        gref: String,
        galt: String,
        row_i8: Vec<i8>,
    },
    DropMulti,
    DropNonSnp,
    DropFiltered,
}

enum PackedPlinkRowOutcome {
    Keep {
        site: SiteInfo,
        gref: String,
        galt: String,
        row_bed: Vec<u8>,
    },
    SkipInput,
    DropMulti,
    DropNonSnp,
    DropFiltered,
    Error(String),
}

#[inline]
fn dosage_to_plink2bits_rounded(g: f32) -> u8 {
    match dosage_to_i8_rounded(g) {
        0 => 0b00,
        1 => 0b10,
        2 => 0b11,
        _ => 0b01,
    }
}

fn encode_plink_row_from_f32(row: &[f32]) -> Vec<u8> {
    let n_samples = row.len();
    let bytes_per_snp = (n_samples + 3) / 4;
    let mut row_bed = vec![0u8; bytes_per_snp];
    for byte_idx in 0..bytes_per_snp {
        let mut packed: u8 = 0;
        for within in 0..4 {
            let samp_idx = byte_idx * 4 + within;
            let code = if samp_idx < n_samples {
                dosage_to_plink2bits_rounded(row[samp_idx])
            } else {
                0b01
            };
            packed |= code << (within * 2);
        }
        row_bed[byte_idx] = packed;
    }
    row_bed
}

fn select_row_by_indices(row: &[f32], sample_indices: &[usize]) -> Result<Vec<f32>, String> {
    let mut selected = Vec::with_capacity(sample_indices.len());
    for &idx in sample_indices.iter() {
        if idx >= row.len() {
            return Err("sample index out of range while converting row".into());
        }
        selected.push(row[idx]);
    }
    Ok(selected)
}

enum TextI8RowOutcome {
    Keep {
        site: SiteInfo,
        gref: String,
        galt: String,
        row_i8: Vec<i8>,
        phase_track: Option<Vec<u8>>,
    },
    SkipInput,
    DropMulti,
    DropNonSnp,
    DropFiltered,
    Error(String),
}

#[inline]
fn parse_vcf_line_header_bytes(line: &[u8]) -> Option<(&[u8], &[u8], &[u8], &[u8], &[u8], usize, &[u8])> {
    let mut tab_pos = [0usize; 9];
    let mut found = 0usize;
    for (idx, &b) in line.iter().enumerate() {
        if b == b'\t' {
            tab_pos[found] = idx;
            found += 1;
            if found == 9 {
                break;
            }
        }
    }
    if found < 9 {
        return None;
    }
    let chrom_b = &line[..tab_pos[0]];
    let pos_b = &line[tab_pos[0] + 1..tab_pos[1]];
    let id_b = &line[tab_pos[1] + 1..tab_pos[2]];
    let ref_b = &line[tab_pos[2] + 1..tab_pos[3]];
    let alt_b = &line[tab_pos[3] + 1..tab_pos[4]];
    let format_b = &line[tab_pos[7] + 1..tab_pos[8]];
    let gt_idx = find_vcf_gt_format_index(format_b)?;
    let samples_tail = &line[tab_pos[8] + 1..];
    Some((chrom_b, pos_b, id_b, ref_b, alt_b, gt_idx, samples_tail))
}

#[inline]
fn build_vcf_site_info(chrom_b: &[u8], pos_b: &[u8], id_b: &[u8], ref_str: &str, alt_str: &str) -> SiteInfo {
    let chrom = String::from_utf8_lossy(chrom_b).into_owned();
    let pos = parse_i32_bytes_or_zero(pos_b);
    let id_trimmed = trim_ascii_bytes(id_b);
    let snp = if !id_trimmed.is_empty() && id_trimmed != b"." {
        String::from_utf8_lossy(id_trimmed).into_owned()
    } else {
        format!("{}_{}", chrom, String::from_utf8_lossy(pos_b))
    };
    SiteInfo {
        chrom,
        pos,
        snp,
        ref_allele: ref_str.to_string(),
        alt_allele: alt_str.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn process_vcf_bytes_for_plink_output(
    raw_line: &[u8],
    expected_input_samples: usize,
    selected_indices: &[usize],
    full_sample_selection: bool,
    snps_only: bool,
    maf_f32: f32,
    geno_f32: f32,
    impute: bool,
    apply_het_filter: bool,
    het_f32: f32,
) -> PackedPlinkRowOutcome {
    let line = trim_line_end_bytes(raw_line);
    if line.is_empty() || line[0] == b'#' {
        return PackedPlinkRowOutcome::SkipInput;
    }
    let Some((chrom_b, pos_b, id_b, ref_b, alt_b, gt_idx, samples_tail)) =
        parse_vcf_line_header_bytes(line)
    else {
        return PackedPlinkRowOutcome::SkipInput;
    };
    let ref_str = String::from_utf8_lossy(ref_b);
    let alt_str = String::from_utf8_lossy(alt_b);
    let (mut gref, mut galt) = match normalize_biallelic_variant(&ref_str, &alt_str, snps_only) {
        Some(x) => x,
        None => {
            if ref_str.contains(',') || alt_str.contains(',') {
                return PackedPlinkRowOutcome::DropMulti;
            }
            return PackedPlinkRowOutcome::DropNonSnp;
        }
    };

    if !impute && full_sample_selection {
        let bytes_per_snp = expected_input_samples.div_ceil(4);
        let mut row_bed = vec![0u8; bytes_per_snp];
        let mut non_missing = 0usize;
        let mut alt_sum = 0usize;
        let mut het_count = 0usize;
        let mut seen = 0usize;
        let mut packed = 0u8;
        for tok in samples_tail.split(|&b| b == b'\t') {
            if seen >= expected_input_samples {
                seen += 1;
                continue;
            }
            let g = extract_vcf_sample_gt_code(tok, gt_idx);
            match g {
                0 => {
                    non_missing += 1;
                }
                1 => {
                    non_missing += 1;
                    alt_sum += 1;
                    het_count += 1;
                }
                2 => {
                    non_missing += 1;
                    alt_sum += 2;
                }
                _ => {}
            }
            let lane = seen & 3;
            packed |= hardcall_code_to_plink2bits(g) << (lane * 2);
            if lane == 3 {
                row_bed[seen >> 2] = packed;
                packed = 0;
            }
            seen += 1;
        }
        if seen != expected_input_samples {
            return PackedPlinkRowOutcome::Error(format!(
                "VCF sample column count mismatch: expected {expected_input_samples}, got {seen}"
            ));
        }
        let rem = expected_input_samples & 3;
        if rem > 0 {
            for lane in rem..4 {
                packed |= 0b01 << (lane * 2);
            }
            row_bed[expected_input_samples >> 2] = packed;
        }
        let Some(should_flip) = apply_hardcall_qc_stats(
            expected_input_samples,
            non_missing,
            alt_sum,
            het_count,
            maf_f32,
            geno_f32,
            apply_het_filter,
            het_f32,
        ) else {
            return PackedPlinkRowOutcome::DropFiltered;
        };
        if should_flip {
            for b in row_bed.iter_mut() {
                *b = BED_FLIP_LUT[*b as usize];
            }
            std::mem::swap(&mut gref, &mut galt);
        }
        let site = build_vcf_site_info(chrom_b, pos_b, id_b, &ref_str, &alt_str);
        return PackedPlinkRowOutcome::Keep {
            site,
            gref,
            galt,
            row_bed,
        };
    }

    let mut row_f32: Vec<f32> = if full_sample_selection {
        let mut v = Vec::with_capacity(expected_input_samples);
        for tok in samples_tail.split(|&b| b == b'\t') {
            let g = extract_vcf_sample_gt_code(tok, gt_idx);
            v.push(if g < 0 { -9.0 } else { g as f32 });
        }
        if v.len() != expected_input_samples {
            return PackedPlinkRowOutcome::Error(format!(
                "VCF sample column count mismatch: expected {expected_input_samples}, got {}",
                v.len()
            ));
        }
        v
    } else {
        let sample_slices: Vec<&[u8]> = samples_tail.split(|&b| b == b'\t').collect();
        if sample_slices.len() != expected_input_samples {
            return PackedPlinkRowOutcome::Error(format!(
                "VCF sample column count mismatch: expected {expected_input_samples}, got {}",
                sample_slices.len()
            ));
        }
        let mut v = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices {
            if idx >= sample_slices.len() {
                return PackedPlinkRowOutcome::Error(
                    "sample index out of range while converting row".into(),
                );
            }
            let g = extract_vcf_sample_gt_code(sample_slices[idx], gt_idx);
            v.push(if g < 0 { -9.0 } else { g as f32 });
        }
        v
    };

    let keep = process_snp_row(
        &mut row_f32,
        &mut gref,
        &mut galt,
        maf_f32,
        geno_f32,
        impute,
        apply_het_filter,
        het_f32,
    );
    if !keep {
        return PackedPlinkRowOutcome::DropFiltered;
    }
    let site = build_vcf_site_info(chrom_b, pos_b, id_b, &ref_str, &alt_str);
    PackedPlinkRowOutcome::Keep {
        site,
        gref,
        galt,
        row_bed: encode_plink_row_from_f32(&row_f32),
    }
}

#[allow(clippy::too_many_arguments)]
fn process_vcf_bytes_for_pgen_output(
    raw_line: &[u8],
    expected_input_samples: usize,
    selected_indices: &[usize],
    full_sample_selection: bool,
    snps_only: bool,
    maf_f32: f32,
    geno_f32: f32,
    impute: bool,
    apply_het_filter: bool,
    het_f32: f32,
    preserve_alt_orientation: bool,
    preserve_phase: bool,
) -> TextI8RowOutcome {
    let line = trim_line_end_bytes(raw_line);
    if line.is_empty() || line[0] == b'#' {
        return TextI8RowOutcome::SkipInput;
    }
    let Some((chrom_b, pos_b, id_b, ref_b, alt_b, gt_idx, samples_tail)) =
        parse_vcf_line_header_bytes(line)
    else {
        return TextI8RowOutcome::SkipInput;
    };
    let ref_str = String::from_utf8_lossy(ref_b);
    let alt_str = String::from_utf8_lossy(alt_b);
    let (mut gref, mut galt) = match normalize_biallelic_variant(&ref_str, &alt_str, snps_only) {
        Some(x) => x,
        None => {
            if ref_str.contains(',') || alt_str.contains(',') {
                return TextI8RowOutcome::DropMulti;
            }
            return TextI8RowOutcome::DropNonSnp;
        }
    };

    if !impute && full_sample_selection {
        let mut row_i8 = Vec::with_capacity(expected_input_samples);
        let mut het_states: Vec<u8> = Vec::new();
        let mut non_missing = 0usize;
        let mut alt_sum = 0usize;
        let mut het_count = 0usize;
        if preserve_phase {
            for tok in samples_tail.split(|&b| b == b'\t') {
                let (g, phase_st) = extract_vcf_sample_gt_code_and_phase(tok, gt_idx);
                match g {
                    0 => {
                        non_missing += 1;
                    }
                    1 => {
                        non_missing += 1;
                        alt_sum += 1;
                        het_count += 1;
                        het_states.push(phase_st);
                    }
                    2 => {
                        non_missing += 1;
                        alt_sum += 2;
                    }
                    _ => {}
                }
                row_i8.push(g);
            }
        } else {
            for tok in samples_tail.split(|&b| b == b'\t') {
                let g = extract_vcf_sample_gt_code(tok, gt_idx);
                match g {
                    0 => {
                        non_missing += 1;
                    }
                    1 => {
                        non_missing += 1;
                        alt_sum += 1;
                        het_count += 1;
                    }
                    2 => {
                        non_missing += 1;
                        alt_sum += 2;
                    }
                    _ => {}
                }
                row_i8.push(g);
            }
        }
        if row_i8.len() != expected_input_samples {
            return TextI8RowOutcome::Error(format!(
                "VCF sample column count mismatch: expected {expected_input_samples}, got {}",
                row_i8.len()
            ));
        }
        let Some(should_flip) = apply_hardcall_qc_stats(
            expected_input_samples,
            non_missing,
            alt_sum,
            het_count,
            maf_f32,
            geno_f32,
            apply_het_filter,
            het_f32,
        ) else {
            return TextI8RowOutcome::DropFiltered;
        };
        let do_flip = should_flip && !preserve_alt_orientation;
        if do_flip {
            for g in row_i8.iter_mut() {
                if *g == 0 {
                    *g = 2;
                } else if *g == 2 {
                    *g = 0;
                }
            }
            if preserve_phase {
                for st in het_states.iter_mut() {
                    if *st == 1 {
                        *st = 2;
                    } else if *st == 2 {
                        *st = 1;
                    }
                }
            }
            std::mem::swap(&mut gref, &mut galt);
        }
        let phase_track = if preserve_phase {
            encode_phase_track_from_het_states(&het_states)
        } else {
            None
        };
        let site = build_vcf_site_info(chrom_b, pos_b, id_b, &ref_str, &alt_str);
        return TextI8RowOutcome::Keep {
            site,
            gref,
            galt,
            row_i8,
            phase_track,
        };
    }

    let collect_phase = preserve_phase && !impute;
    let mut het_states: Vec<u8> = Vec::new();
    let mut row_f32: Vec<f32> = if full_sample_selection {
        let mut v = Vec::with_capacity(expected_input_samples);
        for tok in samples_tail.split(|&b| b == b'\t') {
            let (g, phase_st) = if collect_phase {
                extract_vcf_sample_gt_code_and_phase(tok, gt_idx)
            } else {
                (extract_vcf_sample_gt_code(tok, gt_idx), 0)
            };
            if collect_phase && g == 1 {
                het_states.push(phase_st);
            }
            v.push(if g < 0 { -9.0 } else { g as f32 });
        }
        if v.len() != expected_input_samples {
            return TextI8RowOutcome::Error(format!(
                "VCF sample column count mismatch: expected {expected_input_samples}, got {}",
                v.len()
            ));
        }
        v
    } else {
        let sample_slices: Vec<&[u8]> = samples_tail.split(|&b| b == b'\t').collect();
        if sample_slices.len() != expected_input_samples {
            return TextI8RowOutcome::Error(format!(
                "VCF sample column count mismatch: expected {expected_input_samples}, got {}",
                sample_slices.len()
            ));
        }
        let mut v = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices {
            if idx >= sample_slices.len() {
                return TextI8RowOutcome::Error(
                    "sample index out of range while converting row".into(),
                );
            }
            let (g, phase_st) = if collect_phase {
                extract_vcf_sample_gt_code_and_phase(sample_slices[idx], gt_idx)
            } else {
                (extract_vcf_sample_gt_code(sample_slices[idx], gt_idx), 0)
            };
            if collect_phase && g == 1 {
                het_states.push(phase_st);
            }
            v.push(if g < 0 { -9.0 } else { g as f32 });
        }
        v
    };

    let orig_ref = if collect_phase && !preserve_alt_orientation {
        Some(gref.clone())
    } else {
        None
    };
    let keep = if preserve_alt_orientation {
        process_snp_row_with_stats_preserve_alt(
            &mut row_f32,
            &mut gref,
            &mut galt,
            maf_f32,
            geno_f32,
            impute,
            apply_het_filter,
            het_f32,
        )
        .is_some()
    } else {
        process_snp_row(
            &mut row_f32,
            &mut gref,
            &mut galt,
            maf_f32,
            geno_f32,
            impute,
            apply_het_filter,
            het_f32,
        )
    };
    if !keep {
        return TextI8RowOutcome::DropFiltered;
    }
    if let Some(prev_ref) = orig_ref {
        if prev_ref != gref {
            for st in het_states.iter_mut() {
                if *st == 1 {
                    *st = 2;
                } else if *st == 2 {
                    *st = 1;
                }
            }
        }
    }
    let phase_track = if collect_phase {
        encode_phase_track_from_het_states(&het_states)
    } else {
        None
    };
    let mut row_i8 = Vec::with_capacity(row_f32.len());
    row_i8.extend(row_f32.iter().map(|&g| dosage_to_i8_rounded(g)));
    let site = build_vcf_site_info(chrom_b, pos_b, id_b, &ref_str, &alt_str);
    TextI8RowOutcome::Keep {
        site,
        gref,
        galt,
        row_i8,
        phase_track,
    }
}

#[inline]
fn split_hmp_tab_header_bytes(line: &[u8]) -> Option<(&[u8], &[u8], &[u8], &[u8], &[u8])> {
    let mut tab_pos = [0usize; 11];
    let mut found = 0usize;
    for (idx, &b) in line.iter().enumerate() {
        if b == b'\t' {
            tab_pos[found] = idx;
            found += 1;
            if found == 11 {
                break;
            }
        }
    }
    if found < 11 {
        return None;
    }
    Some((
        &line[..tab_pos[0]],
        &line[tab_pos[0] + 1..tab_pos[1]],
        &line[tab_pos[1] + 1..tab_pos[2]],
        &line[tab_pos[2] + 1..tab_pos[3]],
        &line[tab_pos[10] + 1..],
    ))
}

#[inline]
fn build_hmp_site_info(snp_b: &[u8], chrom_b: &[u8], pos_b: &[u8], ref_b: u8, alt_b: u8) -> SiteInfo {
    let chrom = String::from_utf8_lossy(chrom_b).into_owned();
    let pos = parse_i32_bytes_or_zero(pos_b);
    let snp_trimmed = trim_ascii_bytes(snp_b);
    let snp = if !snp_trimmed.is_empty() && snp_trimmed != b"." {
        String::from_utf8_lossy(snp_trimmed).into_owned()
    } else {
        format!("{}_{}", chrom, pos)
    };
    SiteInfo {
        chrom,
        pos,
        snp,
        ref_allele: (ref_b as char).to_string(),
        alt_allele: (alt_b as char).to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn process_hmp_bytes_for_plink_output(
    raw_line: &[u8],
    expected_input_samples: usize,
    selected_indices: &[usize],
    full_sample_selection: bool,
    snps_only: bool,
    maf_f32: f32,
    geno_f32: f32,
    impute: bool,
    apply_het_filter: bool,
    het_f32: f32,
) -> PackedPlinkRowOutcome {
    let trimmed = trim_ascii_bytes(raw_line);
    if trimmed.is_empty() || trimmed[0] == b'#' {
        return PackedPlinkRowOutcome::SkipInput;
    }

    let (snp_b, alleles_b, chrom_b, pos_b, tab_samples_tail, ws_samples): (
        &[u8],
        &[u8],
        &[u8],
        &[u8],
        Option<&[u8]>,
        Vec<&[u8]>,
    ) = if let Some((s, a, c, p, tail)) = split_hmp_tab_header_bytes(trimmed) {
        (s, a, c, p, Some(tail), Vec::new())
    } else {
        let cols: Vec<&[u8]> = trimmed
            .split(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            .filter(|s| !s.is_empty())
            .collect();
        if cols.len() < 11 {
            return PackedPlinkRowOutcome::SkipInput;
        }
        let samples = if cols.len() > 11 {
            cols[11..].to_vec()
        } else {
            Vec::new()
        };
        (cols[0], cols[1], cols[2], cols[3], None, samples)
    };

    let (ref_b, alt_b) = if let Some((r, a)) = parse_hmp_alleles_bytes(alleles_b) {
        if r != a {
            (r, a)
        } else if let Some(tail) = tab_samples_tail {
            infer_hmp_ref_alt_from_bytes(tail.split(|&b| b == b'\t'))
        } else {
            infer_hmp_ref_alt_from_bytes(ws_samples.iter().copied())
        }
    } else if let Some(tail) = tab_samples_tail {
        infer_hmp_ref_alt_from_bytes(tail.split(|&b| b == b'\t'))
    } else {
        infer_hmp_ref_alt_from_bytes(ws_samples.iter().copied())
    };

    let ref_arr = [ref_b];
    let alt_arr = [alt_b];
    let ref_str = std::str::from_utf8(&ref_arr).unwrap_or("A");
    let alt_str = std::str::from_utf8(&alt_arr).unwrap_or("C");
    let (mut gref, mut galt) = match normalize_biallelic_variant(ref_str, alt_str, snps_only) {
        Some(x) => x,
        None => return PackedPlinkRowOutcome::DropNonSnp,
    };

    if !impute && full_sample_selection {
        let bytes_per_snp = expected_input_samples.div_ceil(4);
        let mut row_bed = vec![0u8; bytes_per_snp];
        let mut non_missing = 0usize;
        let mut alt_sum = 0usize;
        let mut het_count = 0usize;
        let mut seen = 0usize;
        let mut packed = 0u8;
        let mut feed = |tok: &[u8]| {
            if seen < expected_input_samples {
                let g = hmp_gt_bytes_to_code(tok, ref_b, alt_b);
                match g {
                    0 => {
                        non_missing += 1;
                    }
                    1 => {
                        non_missing += 1;
                        alt_sum += 1;
                        het_count += 1;
                    }
                    2 => {
                        non_missing += 1;
                        alt_sum += 2;
                    }
                    _ => {}
                }
                let lane = seen & 3;
                packed |= hardcall_code_to_plink2bits(g) << (lane * 2);
                if lane == 3 {
                    row_bed[seen >> 2] = packed;
                    packed = 0;
                }
            }
            seen += 1;
        };
        if let Some(tail) = tab_samples_tail {
            for tok in tail.split(|&b| b == b'\t') {
                feed(tok);
            }
        } else {
            for &tok in &ws_samples {
                feed(tok);
            }
        }
        if seen != expected_input_samples {
            return PackedPlinkRowOutcome::Error(format!(
                "HMP sample column count mismatch: expected {expected_input_samples}, got {seen}"
            ));
        }
        let rem = expected_input_samples & 3;
        if rem > 0 {
            for lane in rem..4 {
                packed |= 0b01 << (lane * 2);
            }
            row_bed[expected_input_samples >> 2] = packed;
        }
        let Some(should_flip) = apply_hardcall_qc_stats(
            expected_input_samples,
            non_missing,
            alt_sum,
            het_count,
            maf_f32,
            geno_f32,
            apply_het_filter,
            het_f32,
        ) else {
            return PackedPlinkRowOutcome::DropFiltered;
        };
        if should_flip {
            for b in row_bed.iter_mut() {
                *b = BED_FLIP_LUT[*b as usize];
            }
            std::mem::swap(&mut gref, &mut galt);
        }
        let site = build_hmp_site_info(snp_b, chrom_b, pos_b, ref_b, alt_b);
        return PackedPlinkRowOutcome::Keep {
            site,
            gref,
            galt,
            row_bed,
        };
    }

    let sample_slices: Vec<&[u8]> = if let Some(tail) = tab_samples_tail {
        tail.split(|&b| b == b'\t').collect()
    } else {
        ws_samples
    };
    if sample_slices.len() != expected_input_samples {
        return PackedPlinkRowOutcome::Error(format!(
            "HMP sample column count mismatch: expected {expected_input_samples}, got {}",
            sample_slices.len()
        ));
    }
    let mut row_f32: Vec<f32> = if full_sample_selection {
        sample_slices
            .iter()
            .map(|&tok| {
                let g = hmp_gt_bytes_to_code(tok, ref_b, alt_b);
                if g < 0 { -9.0 } else { g as f32 }
            })
            .collect()
    } else {
        let mut v = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices {
            if idx >= sample_slices.len() {
                return PackedPlinkRowOutcome::Error(
                    "sample index out of range while converting row".into(),
                );
            }
            let g = hmp_gt_bytes_to_code(sample_slices[idx], ref_b, alt_b);
            v.push(if g < 0 { -9.0 } else { g as f32 });
        }
        v
    };
    let keep = process_snp_row(
        &mut row_f32,
        &mut gref,
        &mut galt,
        maf_f32,
        geno_f32,
        impute,
        apply_het_filter,
        het_f32,
    );
    if !keep {
        return PackedPlinkRowOutcome::DropFiltered;
    }
    let site = build_hmp_site_info(snp_b, chrom_b, pos_b, ref_b, alt_b);
    PackedPlinkRowOutcome::Keep {
        site,
        gref,
        galt,
        row_bed: encode_plink_row_from_f32(&row_f32),
    }
}

#[allow(clippy::too_many_arguments)]
fn process_hmp_bytes_for_pgen_output(
    raw_line: &[u8],
    expected_input_samples: usize,
    selected_indices: &[usize],
    full_sample_selection: bool,
    snps_only: bool,
    maf_f32: f32,
    geno_f32: f32,
    impute: bool,
    apply_het_filter: bool,
    het_f32: f32,
    preserve_alt_orientation: bool,
) -> TextI8RowOutcome {
    let trimmed = trim_ascii_bytes(raw_line);
    if trimmed.is_empty() || trimmed[0] == b'#' {
        return TextI8RowOutcome::SkipInput;
    }

    let (snp_b, alleles_b, chrom_b, pos_b, tab_samples_tail, ws_samples): (
        &[u8],
        &[u8],
        &[u8],
        &[u8],
        Option<&[u8]>,
        Vec<&[u8]>,
    ) = if let Some((s, a, c, p, tail)) = split_hmp_tab_header_bytes(trimmed) {
        (s, a, c, p, Some(tail), Vec::new())
    } else {
        let cols: Vec<&[u8]> = trimmed
            .split(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            .filter(|s| !s.is_empty())
            .collect();
        if cols.len() < 11 {
            return TextI8RowOutcome::SkipInput;
        }
        let samples = if cols.len() > 11 {
            cols[11..].to_vec()
        } else {
            Vec::new()
        };
        (cols[0], cols[1], cols[2], cols[3], None, samples)
    };

    let (ref_b, alt_b) = if let Some((r, a)) = parse_hmp_alleles_bytes(alleles_b) {
        if r != a {
            (r, a)
        } else if let Some(tail) = tab_samples_tail {
            infer_hmp_ref_alt_from_bytes(tail.split(|&b| b == b'\t'))
        } else {
            infer_hmp_ref_alt_from_bytes(ws_samples.iter().copied())
        }
    } else if let Some(tail) = tab_samples_tail {
        infer_hmp_ref_alt_from_bytes(tail.split(|&b| b == b'\t'))
    } else {
        infer_hmp_ref_alt_from_bytes(ws_samples.iter().copied())
    };

    let ref_arr = [ref_b];
    let alt_arr = [alt_b];
    let ref_str = std::str::from_utf8(&ref_arr).unwrap_or("A");
    let alt_str = std::str::from_utf8(&alt_arr).unwrap_or("C");
    let (mut gref, mut galt) = match normalize_biallelic_variant(ref_str, alt_str, snps_only) {
        Some(x) => x,
        None => return TextI8RowOutcome::DropNonSnp,
    };

    if !impute && full_sample_selection {
        let mut row_i8 = Vec::with_capacity(expected_input_samples);
        let mut non_missing = 0usize;
        let mut alt_sum = 0usize;
        let mut het_count = 0usize;
        let mut feed = |tok: &[u8]| {
            let g = hmp_gt_bytes_to_code(tok, ref_b, alt_b);
            match g {
                0 => {
                    non_missing += 1;
                }
                1 => {
                    non_missing += 1;
                    alt_sum += 1;
                    het_count += 1;
                }
                2 => {
                    non_missing += 1;
                    alt_sum += 2;
                }
                _ => {}
            }
            row_i8.push(g);
        };
        if let Some(tail) = tab_samples_tail {
            for tok in tail.split(|&b| b == b'\t') {
                feed(tok);
            }
        } else {
            for &tok in &ws_samples {
                feed(tok);
            }
        }
        if row_i8.len() != expected_input_samples {
            return TextI8RowOutcome::Error(format!(
                "HMP sample column count mismatch: expected {expected_input_samples}, got {}",
                row_i8.len()
            ));
        }
        let Some(should_flip) = apply_hardcall_qc_stats(
            expected_input_samples,
            non_missing,
            alt_sum,
            het_count,
            maf_f32,
            geno_f32,
            apply_het_filter,
            het_f32,
        ) else {
            return TextI8RowOutcome::DropFiltered;
        };
        if should_flip && !preserve_alt_orientation {
            for g in row_i8.iter_mut() {
                if *g == 0 {
                    *g = 2;
                } else if *g == 2 {
                    *g = 0;
                }
            }
            std::mem::swap(&mut gref, &mut galt);
        }
        let site = build_hmp_site_info(snp_b, chrom_b, pos_b, ref_b, alt_b);
        return TextI8RowOutcome::Keep {
            site,
            gref,
            galt,
            row_i8,
            phase_track: None,
        };
    }

    let sample_slices: Vec<&[u8]> = if let Some(tail) = tab_samples_tail {
        tail.split(|&b| b == b'\t').collect()
    } else {
        ws_samples
    };
    if sample_slices.len() != expected_input_samples {
        return TextI8RowOutcome::Error(format!(
            "HMP sample column count mismatch: expected {expected_input_samples}, got {}",
            sample_slices.len()
        ));
    }
    let mut row_f32: Vec<f32> = if full_sample_selection {
        sample_slices
            .iter()
            .map(|&tok| {
                let g = hmp_gt_bytes_to_code(tok, ref_b, alt_b);
                if g < 0 { -9.0 } else { g as f32 }
            })
            .collect()
    } else {
        let mut v = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices {
            if idx >= sample_slices.len() {
                return TextI8RowOutcome::Error(
                    "sample index out of range while converting row".into(),
                );
            }
            let g = hmp_gt_bytes_to_code(sample_slices[idx], ref_b, alt_b);
            v.push(if g < 0 { -9.0 } else { g as f32 });
        }
        v
    };
    let keep = if preserve_alt_orientation {
        process_snp_row_with_stats_preserve_alt(
            &mut row_f32,
            &mut gref,
            &mut galt,
            maf_f32,
            geno_f32,
            impute,
            apply_het_filter,
            het_f32,
        )
        .is_some()
    } else {
        process_snp_row(
            &mut row_f32,
            &mut gref,
            &mut galt,
            maf_f32,
            geno_f32,
            impute,
            apply_het_filter,
            het_f32,
        )
    };
    if !keep {
        return TextI8RowOutcome::DropFiltered;
    }
    let mut row_i8 = Vec::with_capacity(row_f32.len());
    row_i8.extend(row_f32.iter().map(|&g| dosage_to_i8_rounded(g)));
    let site = build_hmp_site_info(snp_b, chrom_b, pos_b, ref_b, alt_b);
    TextI8RowOutcome::Keep {
        site,
        gref,
        galt,
        row_i8,
        phase_track: None,
    }
}

#[derive(Default)]
struct MergeOrderState {
    last_chrom: Option<String>,
    last_chrom_key: Option<(u8, i32, String)>,
    last_pos: i32,
    record_count: usize,
}

fn advance_merge_inputs_with_progress(
    py: Python<'_>,
    iters: &mut [InputIter],
    cur: &mut [Option<(Vec<f32>, SiteInfo)>],
    idxs: &[usize],
    order_states: &mut [MergeOrderState],
    input_labels: &[String],
    progress_callback: Option<&Py<PyAny>>,
    progress_total: u64,
    progress_every: u64,
    progress_done: &mut u64,
    last_report: &mut u64,
) -> PyResult<()> {
    for &i in idxs.iter() {
        cur[i] = next_merge_site_checked(&mut iters[i], &mut order_states[i], &input_labels[i])?;
    }

    if progress_callback.is_none() || progress_every == 0 {
        return Ok(());
    }

    *progress_done = (*progress_done).saturating_add(idxs.len() as u64);
    if (*progress_done).saturating_sub(*last_report) >= progress_every {
        if let Some(cb) = progress_callback {
            cb.call1(py, (*progress_done, progress_total))?;
        }
        *last_report = *progress_done;
    }
    Ok(())
}

fn next_merge_site_checked(
    iter: &mut InputIter,
    order_state: &mut MergeOrderState,
    input_label: &str,
) -> PyResult<Option<(Vec<f32>, SiteInfo)>> {
    let next = iter.next_snp();
    if let Some((_, site)) = &next {
        order_state.record_count = order_state.record_count.saturating_add(1);
        let same_chrom = order_state.last_chrom.as_deref() == Some(site.chrom.as_str());
        let current_key = (!same_chrom).then(|| chrom_ord_key(&site.chrom));
        if let Some(previous_key) = order_state.last_chrom_key.as_ref() {
            let key_order = current_key
                .as_ref()
                .map(|key| key.cmp(previous_key))
                .unwrap_or(Ordering::Equal);
            let out_of_order = key_order == Ordering::Less
                || (key_order == Ordering::Equal && site.pos < order_state.last_pos);
            if out_of_order {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "gmerge input {input_label:?} is not sorted by chromosome/position at parsed record {}: {}:{} follows {}:{}",
                    order_state.record_count,
                    site.chrom,
                    site.pos,
                    order_state.last_chrom.as_deref().unwrap_or("?"),
                    order_state.last_pos
                )));
            }
        }
        if !same_chrom {
            order_state.last_chrom = Some(site.chrom.clone());
            order_state.last_chrom_key = current_key;
        }
        order_state.last_pos = site.pos;
    }
    Ok(next)
}

// ============================================================
// Main merge API (PyO3)
// ============================================================

#[pyfunction(signature = (
    inputs,
    out,
    out_fmt=None,
    sample_prefix=false,
    maf=0.0,
    geno=1.0,
    progress_callback=None,
    progress_total=0,
    progress_every=10000
))]
pub fn merge_genotypes(
    py: Python<'_>,
    inputs: Vec<String>,
    out: String,
    out_fmt: Option<String>,
    sample_prefix: bool,
    maf: f64,
    geno: f64,
    progress_callback: Option<Py<PyAny>>,
    progress_total: usize,
    progress_every: usize,
) -> PyResult<PyMergeStats> {
    if inputs.len() < 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "inputs must contain at least 2 items",
        ));
    }

    let fmt = infer_out_fmt(&out, out_fmt.as_deref().unwrap_or("auto"))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    if !(0.0..=0.5).contains(&maf) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "maf must be within [0, 0.5]",
        ));
    }
    if !(0.0..=1.0).contains(&geno) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "geno must be within [0, 1]",
        ));
    }

    // open inputs
    let mut iters: Vec<InputIter> = Vec::with_capacity(inputs.len());
    for p in inputs.iter() {
        let it = InputIter::new(p).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        iters.push(it);
    }

    let report_progress = progress_callback.is_some() && progress_every > 0;
    let progress_total_hint = if progress_total > 0 {
        progress_total as u64
    } else {
        iters.iter().map(|it| it.n_sites_hint() as u64).sum()
    };
    let mut progress_done: u64 = 0;
    let mut last_report: u64 = 0;
    if report_progress {
        if let Some(cb) = progress_callback.as_ref() {
            cb.call1(py, (0u64, progress_total_hint))?;
        }
    }

    // merged samples
    let mut merged_samples: Vec<SampleKey> = Vec::new();
    let mut seen_output_names: HashSet<String> = HashSet::new();
    let mut sample_counts: Vec<usize> = Vec::with_capacity(iters.len());

    for (i, it) in iters.iter().enumerate() {
        let source_metadata = it.sample_metadata();
        sample_counts.push(it.n_samples());
        let mut output_iids = Vec::with_capacity(it.n_samples());
        let mut output_iid_by_source_key: HashMap<(String, String), String> = HashMap::new();
        for (sample_idx, sid) in it.sample_ids().iter().enumerate() {
            let base_name = if sample_prefix {
                if has_dataset_prefix(sid) {
                    sid.clone()
                } else {
                    format!("D{}_{}", i + 1, sid)
                }
            } else {
                sid.clone()
            };
            let mut out_name = base_name.clone();
            if !seen_output_names.insert(out_name.clone()) {
                let mut k: usize = 2;
                loop {
                    let cand = format!("{}__dup{}", base_name, k);
                    if seen_output_names.insert(cand.clone()) {
                        out_name = cand;
                        break;
                    }
                    k += 1;
                }
            }
            let source = source_metadata.and_then(|records| records.get(sample_idx));
            let source_fid = source.map(|record| record.fid.as_str()).unwrap_or("0");
            output_iid_by_source_key
                .entry((source_fid.to_string(), sid.clone()))
                .or_insert_with(|| out_name.clone());
            output_iids.push(out_name);
        }
        for (sample_idx, sid) in it.sample_ids().iter().enumerate() {
            let mut record = source_metadata
                .and_then(|records| records.get(sample_idx))
                .cloned()
                .unwrap_or_else(|| FamSample {
                    fid: "0".to_string(),
                    iid: sid.clone(),
                    father: "0".to_string(),
                    mother: "0".to_string(),
                    sex: "1".to_string(),
                    phenotype: "-9".to_string(),
                });
            if record.father != "0" {
                if let Some(parent_iid) =
                    output_iid_by_source_key.get(&(record.fid.clone(), record.father.clone()))
                {
                    record.father = parent_iid.clone();
                }
            }
            if record.mother != "0" {
                if let Some(parent_iid) =
                    output_iid_by_source_key.get(&(record.fid.clone(), record.mother.clone()))
                {
                    record.mother = parent_iid.clone();
                }
            }
            merged_samples.push(SampleKey {
                fid: record.fid,
                iid: output_iids[sample_idx].clone(),
                father: record.father,
                mother: record.mother,
                sex: record.sex,
                phenotype: record.phenotype,
            });
        }
    }

    let merged_sample_names_vcf: Vec<String> =
        merged_samples.iter().map(|s| s.vcf_name()).collect();

    let mut stats = PyMergeStats {
        n_inputs: iters.len(),
        out_fmt: match fmt {
            OutFmt::Vcf => "vcf".into(),
            OutFmt::Hmp => "hmp".into(),
            OutFmt::Plink => "plink".into(),
            OutFmt::Pgen => "pgen".into(),
        },
        out: out.clone(),
        sample_counts: sample_counts.clone(),
        n_samples_total: merged_samples.len(),
        n_sites_written: 0,
        n_sites_union_seen: 0,
        n_sites_dropped_multiallelic: 0,
        n_sites_dropped_non_snp: 0,
        n_sites_dropped_maf: 0,
        n_sites_dropped_geno: 0,
        per_input_present_sites: vec![0; iters.len()],
        per_input_unaligned_sites: vec![0; iters.len()],
        per_input_absent_sites: vec![0; iters.len()],
    };

    // K-way merge output is coordinate-sorted. Keep only the current coordinate's
    // allele pairs so duplicate suppression does not grow with genome size.
    let mut last_written_coordinate: Option<(String, i32)> = None;
    let mut written_allele_pairs: HashSet<(String, String)> = HashSet::new();

    // writers
    let mut vcf_w: Option<VcfWriter> = None;
    let mut hmp_w: Option<HmpWriter> = None;
    let mut plink_w: Option<PlinkBfileWriter> = None;
    let mut pgen_w: Option<PgenWriter> = None;
    match fmt {
        OutFmt::Vcf => {
            vcf_w = Some(
                VcfWriter::new(&out, &merged_sample_names_vcf, Some("JanusX-merge"))
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
            );
        }
        OutFmt::Hmp => {
            hmp_w = Some(
                HmpWriter::new(&out, &merged_sample_names_vcf)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
            );
        }
        OutFmt::Plink => {
            plink_w = Some(
                PlinkBfileWriter::new(&out, &merged_samples, None)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
            );
        }
        OutFmt::Pgen => {
            pgen_w = Some(
                PgenWriter::create_overwrite(Path::new(&out), &merged_sample_names_vcf)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
            );
        }
    }

    // pull first record from each input
    let mut order_states = (0..iters.len())
        .map(|_| MergeOrderState::default())
        .collect::<Vec<_>>();
    let mut cur: Vec<Option<(Vec<f32>, SiteInfo)>> = Vec::with_capacity(iters.len());
    for i in 0..iters.len() {
        cur.push(next_merge_site_checked(
            &mut iters[i],
            &mut order_states[i],
            &inputs[i],
        )?);
    }

    // k-way merge loop
    loop {
        // find min site
        let mut min_site: Option<SiteInfo> = None;
        for item in cur.iter() {
            if let Some((_row, site)) = item {
                min_site = match min_site {
                    None => Some(site.clone()),
                    Some(ref s0) => {
                        if cmp_site(site, s0) == Ordering::Less {
                            Some(site.clone())
                        } else {
                            Some(s0.clone())
                        }
                    }
                };
            }
        }
        let min_site = match min_site {
            Some(s) => s,
            None => break,
        };
        stats.n_sites_union_seen += 1;

        // inputs present at this position
        let mut idxs: Vec<usize> = Vec::new();
        let mut present_mask: Vec<bool> = vec![false; iters.len()];
        for (i, item) in cur.iter().enumerate() {
            if let Some((_row, site)) = item {
                if site.chrom == min_site.chrom && site.pos == min_site.pos {
                    idxs.push(i);
                    present_mask[i] = true;
                }
            }
        }

        // choose candidate allele from first biallelic SNP
        let mut cand_ref: Option<String> = None;
        let mut cand_alt: Option<String> = None;
        let mut cand_idx: Option<usize> = None;
        for &i in idxs.iter() {
            if let Some((_row, site)) = &cur[i] {
                match normalize_biallelic_snp(&site.ref_allele, &site.alt_allele) {
                    Some((r, a)) => {
                        cand_ref = Some(r);
                        cand_alt = Some(a);
                        cand_idx = Some(i);
                        break;
                    }
                    None => {
                        if site.ref_allele.contains(',') || site.alt_allele.contains(',') {
                            stats.n_sites_dropped_multiallelic += 1;
                        } else {
                            stats.n_sites_dropped_non_snp += 1;
                        }
                    }
                }
            }
        }
        let (cand_ref, cand_alt) = match (cand_ref, cand_alt) {
            (Some(r), Some(a)) => (r, a),
            _ => {
                advance_merge_inputs_with_progress(
                    py,
                    &mut iters,
                    &mut cur,
                    &idxs,
                    &mut order_states,
                    &inputs,
                    progress_callback.as_ref(),
                    progress_total_hint,
                    progress_every as u64,
                    &mut progress_done,
                    &mut last_report,
                )?;
                continue;
            }
        };

        // infer mapping per input (for those present)
        let mut maps: Vec<Option<AlleleMap>> = vec![None; iters.len()];
        for &i in idxs.iter() {
            if let Some((_row, site)) = &cur[i] {
                if let Some((r, a)) = normalize_biallelic_snp(&site.ref_allele, &site.alt_allele) {
                    maps[i] = if Some(i) == cand_idx {
                        Some(AlleleMap::Identity)
                    } else {
                        infer_map(&r, &a, &cand_ref, &cand_alt)
                    };
                }
            }
        }

        // compute global ALT freq under candidate definition
        let mut alt_sum: f64 = 0.0;
        let mut non_missing: f64 = 0.0;
        for &i in idxs.iter() {
            if let (Some((row, _)), Some(amap)) = (&cur[i], maps[i]) {
                for &g0 in row.iter() {
                    let g = apply_map_dosage(g0, amap);
                    if g >= 0.0 {
                        alt_sum += g as f64;
                        non_missing += 1.0;
                    }
                }
            }
        }

        // global MAF reorder: if ALT freq > 0.5 then swap global ref/alt
        let mut gref = cand_ref.clone();
        let mut galt = cand_alt.clone();
        let mut global_swap = false;
        if non_missing > 0.0 {
            let alt_freq = alt_sum / (2.0 * non_missing);
            if alt_freq > 0.5 {
                std::mem::swap(&mut gref, &mut galt);
                global_swap = true;
            }
        }

        // build merged row in i8 (0/1/2/-9) for all samples (dataset concatenation)
        let mut merged_row: Vec<i8> = Vec::with_capacity(stats.n_samples_total);

        for ds_i in 0..iters.len() {
            let ns = stats.sample_counts[ds_i];

            if present_mask[ds_i] {
                stats.per_input_present_sites[ds_i] += 1;

                if let (Some((row, _site)), Some(amap)) = (&cur[ds_i], maps[ds_i]) {
                    for &g0 in row.iter() {
                        let mut g = apply_map_dosage(g0, amap);
                        if global_swap && g >= 0.0 {
                            g = 2.0 - g;
                        }
                        let gi8 = if g < 0.0 {
                            -9
                        } else if (g - 0.0).abs() < 1e-6 {
                            0
                        } else if (g - 1.0).abs() < 1e-6 {
                            1
                        } else if (g - 2.0).abs() < 1e-6 {
                            2
                        } else {
                            -9
                        };
                        merged_row.push(gi8);
                    }
                } else {
                    stats.per_input_unaligned_sites[ds_i] += 1;
                    for _ in 0..ns {
                        merged_row.push(-9);
                    }
                }
            } else {
                stats.per_input_absent_sites[ds_i] += 1;
                for _ in 0..ns {
                    merged_row.push(-9);
                }
            }
        }

        // QC on merged row (missingness and MAF)
        let mut called: usize = 0;
        let mut alt_dosage_sum: usize = 0;
        for &g in merged_row.iter() {
            match g {
                0 => {
                    called += 1;
                }
                1 => {
                    called += 1;
                    alt_dosage_sum += 1;
                }
                2 => {
                    called += 1;
                    alt_dosage_sum += 2;
                }
                _ => {}
            }
        }
        let missing_rate = if merged_row.is_empty() {
            1.0
        } else {
            1.0 - (called as f64 / merged_row.len() as f64)
        };
        if missing_rate > geno {
            stats.n_sites_dropped_geno += 1;
            advance_merge_inputs_with_progress(
                py,
                &mut iters,
                &mut cur,
                &idxs,
                &mut order_states,
                &inputs,
                progress_callback.as_ref(),
                progress_total_hint,
                progress_every as u64,
                &mut progress_done,
                &mut last_report,
            )?;
            continue;
        }
        if maf > 0.0 {
            let maf_obs = if called == 0 {
                0.0
            } else {
                let af = alt_dosage_sum as f64 / (2.0 * called as f64);
                if af <= 0.5 {
                    af
                } else {
                    1.0 - af
                }
            };
            if maf_obs < maf {
                stats.n_sites_dropped_maf += 1;
                advance_merge_inputs_with_progress(
                    py,
                    &mut iters,
                    &mut cur,
                    &idxs,
                    &mut order_states,
                    &inputs,
                    progress_callback.as_ref(),
                    progress_total_hint,
                    progress_every as u64,
                    &mut progress_done,
                    &mut last_report,
                )?;
                continue;
            }
        }

        // write
        let coordinate = (min_site.chrom.clone(), min_site.pos);
        if last_written_coordinate.as_ref() != Some(&coordinate) {
            last_written_coordinate = Some(coordinate);
            written_allele_pairs.clear();
        }
        let allele_key = if gref <= galt {
            (gref.clone(), galt.clone())
        } else {
            (galt.clone(), gref.clone())
        };
        if written_allele_pairs.contains(&allele_key) {
            // The same biallelic record appeared in more than one input.
            advance_merge_inputs_with_progress(
                py,
                &mut iters,
                &mut cur,
                &idxs,
                &mut order_states,
                &inputs,
                progress_callback.as_ref(),
                progress_total_hint,
                progress_every as u64,
                &mut progress_done,
                &mut last_report,
            )?;
            continue;
        }
        match fmt {
            OutFmt::Vcf => {
                vcf_w
                    .as_mut()
                    .unwrap()
                    .write_site(&min_site, &gref, &galt, &merged_row)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            }
            OutFmt::Hmp => {
                hmp_w
                    .as_mut()
                    .unwrap()
                    .write_site(&min_site, &gref, &galt, &merged_row)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            }
            OutFmt::Plink => {
                plink_w
                    .as_mut()
                    .unwrap()
                    .write_site(&min_site, &gref, &galt, &merged_row)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            }
            OutFmt::Pgen => {
                write_pgen_site(
                    pgen_w.as_mut().unwrap(),
                    &min_site,
                    &gref,
                    &galt,
                    &merged_row,
                )
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            }
        }
        written_allele_pairs.insert(allele_key);

        stats.n_sites_written += 1;

        // advance participating inputs
        advance_merge_inputs_with_progress(
            py,
            &mut iters,
            &mut cur,
            &idxs,
            &mut order_states,
            &inputs,
            progress_callback.as_ref(),
            progress_total_hint,
            progress_every as u64,
            &mut progress_done,
            &mut last_report,
        )?;
    }

    if report_progress && progress_done != last_report {
        if let Some(cb) = progress_callback.as_ref() {
            cb.call1(py, (progress_done, progress_total_hint))?;
        }
    }

    // finalize writers
    match fmt {
        OutFmt::Vcf => {
            vcf_w
                .take()
                .unwrap()
                .finish()
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
        OutFmt::Hmp => {
            hmp_w
                .take()
                .unwrap()
                .finish()
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
        OutFmt::Plink => {
            plink_w
                .take()
                .unwrap()
                .finish()
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
        OutFmt::Pgen => {
            pgen_w
                .take()
                .unwrap()
                .finish()
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
    }

    Ok(stats)
}

// ============================================================
// Single-input conversion (PyO3)
// ============================================================

#[pyfunction(signature = (
    input,
    out,
    out_fmt=None,
    progress_callback=None,
    progress_every=10000,
    threads=0,
    snps_only=true,
    maf=0.0,
    geno=1.0,
    impute=false,
    model="add",
    het=1.0,
    sample_ids=None,
    sample_indices=None,
    snp_name_template=None,
    preserve_alt_orientation=false,
    preserve_phase=false,
    compress_pvar=false
))]
#[allow(clippy::too_many_arguments)]
pub fn convert_genotypes(
    py: Python<'_>,
    input: String,
    out: String,
    out_fmt: Option<String>,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    threads: usize,
    snps_only: bool,
    maf: f64,
    geno: f64,
    impute: bool,
    model: &str,
    het: f64,
    sample_ids: Option<Vec<String>>,
    sample_indices: Option<Vec<usize>>,
    snp_name_template: Option<String>,
    preserve_alt_orientation: bool,
    preserve_phase: bool,
    compress_pvar: bool,
) -> PyResult<PyConvertStats> {
    if !(0.0..=0.5).contains(&maf) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "maf must be within [0, 0.5]",
        ));
    }
    if !(0.0..=1.0).contains(&geno) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "geno must be within [0, 1]",
        ));
    }
    if !(0.0..=1.0).contains(&het) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "het must be within [0, 1.0]",
        ));
    }
    if !model.trim().eq_ignore_ascii_case("add") {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "model must be 'add'; non-additive genotype coding is unsupported",
        ));
    }
    let maf_f32 = maf as f32;
    let geno_f32 = geno as f32;
    let het_f32 = het as f32;
    let apply_het_filter = het_f32 < 1.0_f32;

    let fmt = infer_out_fmt(&out, out_fmt.as_deref().unwrap_or("auto"))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let snp_name_template = normalize_snp_name_template(snp_name_template)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let snp_name_template_ref = snp_name_template.as_deref();

    let mut it = InputIter::new(&input).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let (selected_indices, selected_sample_ids) =
        build_sample_selection(it.sample_ids(), sample_ids, sample_indices)
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let n_samples = selected_indices.len();
    let full_sample_selection = n_samples == it.n_samples();

    let mut stats = PyConvertStats {
        input: input.clone(),
        out_fmt: match fmt {
            OutFmt::Vcf => "vcf".into(),
            OutFmt::Hmp => "hmp".into(),
            OutFmt::Plink => "plink".into(),
            OutFmt::Pgen => "pgen".into(),
        },
        out: out.clone(),
        n_samples,
        n_sites_seen: 0,
        n_sites_written: 0,
        n_sites_dropped_multiallelic: 0,
        n_sites_dropped_non_snp: 0,
    };

    let mut vcf_w: Option<VcfWriter> = None;
    let mut hmp_w: Option<HmpWriter> = None;
    let mut plink_w: Option<PlinkBfileWriter> = None;
    let mut pgen_w: Option<PgenWriter> = None;
    match fmt {
        OutFmt::Vcf => {
            vcf_w = Some(
                VcfWriter::new(&out, &selected_sample_ids, None)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
            );
        }
        OutFmt::Hmp => {
            hmp_w = Some(
                HmpWriter::new(&out, &selected_sample_ids)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
            );
        }
        OutFmt::Plink => {
            let samples: Vec<SampleKey> = selected_sample_ids
                .iter()
                .map(|sid| SampleKey {
                    fid: sid.clone(),
                    iid: sid.clone(),
                    father: "0".to_string(),
                    mother: "0".to_string(),
                    sex: "1".to_string(),
                    phenotype: "-9".to_string(),
                })
                .collect();
            plink_w = Some(
                PlinkBfileWriter::new(&out, &samples, None)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
            );
        }
        OutFmt::Pgen => {
            pgen_w = Some(
                PgenWriter::create_overwrite_with_options(
                    Path::new(&out),
                    &selected_sample_ids,
                    compress_pvar,
                )
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
            );
        }
    }

    let report_progress = progress_callback.is_some() && progress_every > 0;
    let total_sites = if report_progress {
        match &it {
            InputIter::Bed(bed) => bed.sites.len() as u64,
            InputIter::Pgen(pgen) => pgen.sites.len() as u64,
            _ => 0,
        }
    } else {
        0
    };
    let mut last_report: u64 = 0;

    let eff_threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };

    let use_parallel_bed = eff_threads > 1 && matches!(&it, InputIter::Bed(_));
    let use_parallel_pgen = eff_threads > 1 && matches!(&it, InputIter::Pgen(_));
    let use_fast_text_to_plink = matches!(fmt, OutFmt::Plink)
        && matches!(&it, InputIter::Vcf(_) | InputIter::Hmp(_));
    let use_fast_text_to_pgen = matches!(fmt, OutFmt::Pgen)
        && matches!(&it, InputIter::Vcf(_) | InputIter::Hmp(_));

    if use_parallel_bed {
        let pool = ThreadPoolBuilder::new()
            .num_threads(eff_threads)
            .build()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        let InputIter::Bed(bed) = it else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "internal error: expected BED iterator",
            ));
        };
        let n_sites = bed.sites.len();
        let sites = &bed.sites;
        let bytes_per_snp = bed.bytes_per_snp;
        let input_samples = bed.n_samples;
        let selected_indices_ref = &selected_indices;
        let target_bytes = 16usize * 1024 * 1024;
        let mut chunk_size = target_bytes / n_samples.max(1);
        if chunk_size == 0 {
            chunk_size = 1;
        }
        if chunk_size > 4096 {
            chunk_size = 4096;
        }
        let mut raw_bed_chunk: Vec<u8> = Vec::new();
        let mut pgen_kept: Vec<(SiteInfo, String, String, Vec<i8>)> = Vec::new();

        for start in (0..n_sites).step_by(chunk_size) {
            let end = (start + chunk_size).min(n_sites);
            let want = end - start;
            raw_bed_chunk.resize(want * bytes_per_snp, 0);
            let offset = 3u64 + (start * bytes_per_snp) as u64;
            read_file_exact_at(&bed.bed_file, &mut raw_bed_chunk, offset)
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            let raw_bed_ref = raw_bed_chunk.as_slice();

            let rows: Vec<RowOutcome> = py.detach(|| {
                pool.install(|| {
                    (0..want)
                        .into_par_iter()
                        .map(|local_idx| {
                            let idx = start + local_idx;
                            let site = sites[idx].clone();
                            let (mut gref, mut galt) = match normalize_biallelic_variant(
                                &site.ref_allele,
                                &site.alt_allele,
                                snps_only,
                            ) {
                                Some(x) => x,
                                None => {
                                    if site.ref_allele.contains(',')
                                        || site.alt_allele.contains(',')
                                    {
                                        return RowOutcome::DropMulti;
                                    }
                                    return RowOutcome::DropNonSnp;
                                }
                            };

                            let snp_bytes = &raw_bed_ref
                                [local_idx * bytes_per_snp..(local_idx + 1) * bytes_per_snp];
                            if !impute {
                                let Some(row_i8) = decode_bed_row_bytes_to_i8_qc(
                                    snp_bytes,
                                    input_samples,
                                    selected_indices_ref,
                                    full_sample_selection,
                                    &mut gref,
                                    &mut galt,
                                    maf_f32,
                                    geno_f32,
                                    apply_het_filter,
                                    het_f32,
                                ) else {
                                    return RowOutcome::DropFiltered;
                                };
                                return RowOutcome::Keep {
                                    site,
                                    gref,
                                    galt,
                                    row_i8,
                                };
                            }

                            let mut row_f32 = if full_sample_selection {
                                let mut row = vec![-9.0f32; input_samples];
                                for (byte_idx, &byte) in snp_bytes.iter().enumerate() {
                                    for within in 0..4 {
                                        let samp_idx = byte_idx * 4 + within;
                                        if samp_idx >= input_samples {
                                            break;
                                        }
                                        let code = (byte >> (within * 2)) & 0b11;
                                        row[samp_idx] = match code {
                                            0b00 => 0.0,
                                            0b10 => 1.0,
                                            0b11 => 2.0,
                                            _ => -9.0,
                                        };
                                    }
                                }
                                row
                            } else {
                                let mut row = vec![-9.0f32; selected_indices_ref.len()];
                                for (out_i, &samp_idx) in selected_indices_ref.iter().enumerate() {
                                    if samp_idx >= input_samples {
                                        continue;
                                    }
                                    let byte = snp_bytes[samp_idx >> 2];
                                    let code = (byte >> ((samp_idx & 3) * 2)) & 0b11;
                                    row[out_i] = match code {
                                        0b00 => 0.0,
                                        0b10 => 1.0,
                                        0b11 => 2.0,
                                        _ => -9.0,
                                    };
                                }
                                row
                            };
                            let keep = process_snp_row(
                                &mut row_f32,
                                &mut gref,
                                &mut galt,
                                maf_f32,
                                geno_f32,
                                impute,
                                apply_het_filter,
                                het_f32,
                            );
                            if !keep {
                                return RowOutcome::DropFiltered;
                            }

                            let mut row_i8: Vec<i8> = Vec::with_capacity(row_f32.len());
                            row_i8.extend(row_f32.iter().map(|&g| dosage_to_i8_rounded(g)));
                            RowOutcome::Keep {
                                site,
                                gref,
                                galt,
                                row_i8,
                            }
                        })
                        .collect()
                })
            });

            pgen_kept.clear();
            for row in rows {
                stats.n_sites_seen += 1;
                if report_progress && stats.n_sites_seen - last_report >= progress_every as u64 {
                    if let Some(cb) = progress_callback.as_ref() {
                        cb.call1(py, (stats.n_sites_seen, total_sites))?;
                    }
                    last_report = stats.n_sites_seen;
                }

                match row {
                    RowOutcome::Keep {
                        site,
                        gref,
                        galt,
                        row_i8,
                    } => {
                        let mut site = site;
                        apply_snp_name_template(&mut site, snp_name_template_ref);
                        match fmt {
                            OutFmt::Vcf => {
                                vcf_w
                                    .as_mut()
                                    .unwrap()
                                    .write_site(&site, &gref, &galt, &row_i8)
                                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                            }
                            OutFmt::Hmp => {
                                hmp_w
                                    .as_mut()
                                    .unwrap()
                                    .write_site(&site, &gref, &galt, &row_i8)
                                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                            }
                            OutFmt::Plink => {
                                plink_w
                                    .as_mut()
                                    .unwrap()
                                    .write_site(&site, &gref, &galt, &row_i8)
                                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                            }
                            OutFmt::Pgen => {
                                pgen_kept.push((site, gref, galt, row_i8));
                            }
                        }
                        stats.n_sites_written += 1;
                    }
                    RowOutcome::DropMulti => {
                        stats.n_sites_dropped_multiallelic += 1;
                    }
                    RowOutcome::DropNonSnp => {
                        stats.n_sites_dropped_non_snp += 1;
                    }
                    RowOutcome::DropFiltered => {}
                }
            }
            if matches!(fmt, OutFmt::Pgen) && !pgen_kept.is_empty() {
                write_pgen_batch_parallel(py, &pool, pgen_w.as_mut().unwrap(), &pgen_kept)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            }
        }
    } else if use_parallel_pgen {
        let pool = ThreadPoolBuilder::new()
            .num_threads(eff_threads)
            .build()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        let InputIter::Pgen(mut pgen) = it else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "internal error: expected PGEN iterator",
            ));
        };
        let n_sites = pgen.sites.len();
        let input_samples = pgen.n_samples;
        let selected_indices_ref = &selected_indices;
        let target_bytes = 16usize * 1024 * 1024;
        let mut chunk_size = target_bytes / (input_samples.max(1) * std::mem::size_of::<f32>());
        if chunk_size == 0 {
            chunk_size = 1;
        }
        if chunk_size > 4096 {
            chunk_size = 4096;
        }
        let mut block_f32: Vec<f32> = Vec::new();
        let mut pgen_kept: Vec<(SiteInfo, String, String, Vec<i8>)> = Vec::new();

        for start in (0..n_sites).step_by(chunk_size) {
            let end = (start + chunk_size).min(n_sites);
            let want = end - start;
            block_f32.resize(want * input_samples, 0.0);
            let got = py
                .detach(|| {
                    pool.install(|| {
                        pgen.reader
                            .read_source_block_f32(start, want, &mut block_f32)
                    })
                })
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            let sites_slice = &pgen.sites[start..start + got];
            let rows: Vec<RowOutcome> = py.detach(|| {
                pool.install(|| {
                    (0..got)
                        .into_par_iter()
                        .map(|local_idx| {
                            let site = sites_slice[local_idx].clone();
                            let (mut gref, mut galt) = match normalize_biallelic_variant(
                                &site.ref_allele,
                                &site.alt_allele,
                                snps_only,
                            ) {
                                Some(x) => x,
                                None => {
                                    if site.ref_allele.contains(',')
                                        || site.alt_allele.contains(',')
                                    {
                                        return RowOutcome::DropMulti;
                                    }
                                    return RowOutcome::DropNonSnp;
                                }
                            };

                            let raw_slice = &block_f32
                                [local_idx * input_samples..(local_idx + 1) * input_samples];
                            let mut row_f32 = if full_sample_selection {
                                raw_slice.to_vec()
                            } else {
                                let mut v = Vec::with_capacity(selected_indices_ref.len());
                                for &idx in selected_indices_ref {
                                    v.push(raw_slice[idx]);
                                }
                                v
                            };
                            let keep = process_snp_row(
                                &mut row_f32,
                                &mut gref,
                                &mut galt,
                                maf_f32,
                                geno_f32,
                                impute,
                                apply_het_filter,
                                het_f32,
                            );
                            if !keep {
                                return RowOutcome::DropFiltered;
                            }

                            let mut row_i8: Vec<i8> = Vec::with_capacity(row_f32.len());
                            row_i8.extend(row_f32.iter().map(|&g| dosage_to_i8_rounded(g)));
                            RowOutcome::Keep {
                                site,
                                gref,
                                galt,
                                row_i8,
                            }
                        })
                        .collect()
                })
            });

            pgen_kept.clear();
            for row in rows {
                stats.n_sites_seen += 1;
                if report_progress && stats.n_sites_seen - last_report >= progress_every as u64 {
                    if let Some(cb) = progress_callback.as_ref() {
                        cb.call1(py, (stats.n_sites_seen, total_sites))?;
                    }
                    last_report = stats.n_sites_seen;
                }

                match row {
                    RowOutcome::Keep {
                        site,
                        gref,
                        galt,
                        row_i8,
                    } => {
                        let mut site = site;
                        apply_snp_name_template(&mut site, snp_name_template_ref);
                        match fmt {
                            OutFmt::Vcf => {
                                vcf_w
                                    .as_mut()
                                    .unwrap()
                                    .write_site(&site, &gref, &galt, &row_i8)
                                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                            }
                            OutFmt::Hmp => {
                                hmp_w
                                    .as_mut()
                                    .unwrap()
                                    .write_site(&site, &gref, &galt, &row_i8)
                                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                            }
                            OutFmt::Plink => {
                                plink_w
                                    .as_mut()
                                    .unwrap()
                                    .write_site(&site, &gref, &galt, &row_i8)
                                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                            }
                            OutFmt::Pgen => {
                                pgen_kept.push((site, gref, galt, row_i8));
                            }
                        }
                        stats.n_sites_written += 1;
                    }
                    RowOutcome::DropMulti => {
                        stats.n_sites_dropped_multiallelic += 1;
                    }
                    RowOutcome::DropNonSnp => {
                        stats.n_sites_dropped_non_snp += 1;
                    }
                    RowOutcome::DropFiltered => {}
                }
            }
            if matches!(fmt, OutFmt::Pgen) && !pgen_kept.is_empty() {
                write_pgen_batch_parallel(py, &pool, pgen_w.as_mut().unwrap(), &pgen_kept)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            }
        }
    } else if use_fast_text_to_plink {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(eff_threads)
                .build()
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?,
        );

        let input_samples = it.n_samples();
        let text_is_vcf = matches!(&it, InputIter::Vcf(_));
        drop(it);

        let raw_reader = open_raw_text_reader_skip_header(&input, text_is_vcf, Some(pool.as_ref()))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        let (rx, producer_handle) =
            spawn_text_chunk_producer(raw_reader, Some(Arc::clone(&pool)), 8 * 1024 * 1024);
        let rx = std::sync::Mutex::new(rx);

        let loop_res: PyResult<()> = (|| {
            let selected_indices_ref = &selected_indices;
            loop {
                let recv_res = py.detach(|| rx.lock().unwrap().recv());
                let chunk = match recv_res {
                    Ok(Ok(c)) => c,
                    Ok(Err(err)) => return Err(pyo3::exceptions::PyRuntimeError::new_err(err)),
                    Err(_) => break,
                };
                if chunk.is_empty() {
                    continue;
                }

                let rows: Vec<PackedPlinkRowOutcome> = py.detach(|| {
                    let lines: Vec<&[u8]> = chunk
                        .split(|&b| b == b'\n')
                        .filter(|line| {
                            let t = trim_line_end_bytes(line);
                            !t.is_empty() && t[0] != b'#'
                        })
                        .collect();
                    if eff_threads > 1 {
                        pool.install(|| {
                            lines
                                .into_par_iter()
                                .map(|line| {
                                    if text_is_vcf {
                                        process_vcf_bytes_for_plink_output(
                                            line,
                                            input_samples,
                                            selected_indices_ref,
                                            full_sample_selection,
                                            snps_only,
                                            maf_f32,
                                            geno_f32,
                                            impute,
                                            apply_het_filter,
                                            het_f32,
                                        )
                                    } else {
                                        process_hmp_bytes_for_plink_output(
                                            line,
                                            input_samples,
                                            selected_indices_ref,
                                            full_sample_selection,
                                            snps_only,
                                            maf_f32,
                                            geno_f32,
                                            impute,
                                            apply_het_filter,
                                            het_f32,
                                        )
                                    }
                                })
                                .collect()
                        })
                    } else {
                        lines
                            .into_iter()
                            .map(|line| {
                                if text_is_vcf {
                                    process_vcf_bytes_for_plink_output(
                                        line,
                                        input_samples,
                                        selected_indices_ref,
                                        full_sample_selection,
                                        snps_only,
                                        maf_f32,
                                        geno_f32,
                                        impute,
                                        apply_het_filter,
                                        het_f32,
                                    )
                                } else {
                                    process_hmp_bytes_for_plink_output(
                                        line,
                                        input_samples,
                                        selected_indices_ref,
                                        full_sample_selection,
                                        snps_only,
                                        maf_f32,
                                        geno_f32,
                                        impute,
                                        apply_het_filter,
                                        het_f32,
                                    )
                                }
                            })
                            .collect()
                    }
                });

                for row in rows {
                    match row {
                        PackedPlinkRowOutcome::SkipInput => {}
                        PackedPlinkRowOutcome::Keep {
                            site,
                            gref,
                            galt,
                            row_bed,
                        } => {
                            let mut site = site;
                            apply_snp_name_template(&mut site, snp_name_template_ref);
                            stats.n_sites_seen += 1;
                            if report_progress
                                && stats.n_sites_seen - last_report >= progress_every as u64
                            {
                                if let Some(cb) = progress_callback.as_ref() {
                                    cb.call1(py, (stats.n_sites_seen, total_sites))?;
                                }
                                last_report = stats.n_sites_seen;
                            }
                            plink_w
                                .as_mut()
                                .unwrap()
                                .write_site_encoded(&site, &gref, &galt, &row_bed)
                                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                            stats.n_sites_written += 1;
                        }
                        PackedPlinkRowOutcome::DropMulti => {
                            stats.n_sites_seen += 1;
                            if report_progress
                                && stats.n_sites_seen - last_report >= progress_every as u64
                            {
                                if let Some(cb) = progress_callback.as_ref() {
                                    cb.call1(py, (stats.n_sites_seen, total_sites))?;
                                }
                                last_report = stats.n_sites_seen;
                            }
                            stats.n_sites_dropped_multiallelic += 1;
                        }
                        PackedPlinkRowOutcome::DropNonSnp => {
                            stats.n_sites_seen += 1;
                            if report_progress
                                && stats.n_sites_seen - last_report >= progress_every as u64
                            {
                                if let Some(cb) = progress_callback.as_ref() {
                                    cb.call1(py, (stats.n_sites_seen, total_sites))?;
                                }
                                last_report = stats.n_sites_seen;
                            }
                            stats.n_sites_dropped_non_snp += 1;
                        }
                        PackedPlinkRowOutcome::DropFiltered => {
                            stats.n_sites_seen += 1;
                            if report_progress
                                && stats.n_sites_seen - last_report >= progress_every as u64
                            {
                                if let Some(cb) = progress_callback.as_ref() {
                                    cb.call1(py, (stats.n_sites_seen, total_sites))?;
                                }
                                last_report = stats.n_sites_seen;
                            }
                        }
                        PackedPlinkRowOutcome::Error(msg) => {
                            return Err(pyo3::exceptions::PyRuntimeError::new_err(msg));
                        }
                    }
                }
            }
            Ok(())
        })();
        drop(rx);
        let _ = producer_handle.join();
        loop_res?;
    } else if use_fast_text_to_pgen {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(eff_threads)
                .build()
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?,
        );

        let input_samples = it.n_samples();
        let text_is_vcf = matches!(&it, InputIter::Vcf(_));
        drop(it);

        let raw_reader = open_raw_text_reader_skip_header(&input, text_is_vcf, Some(pool.as_ref()))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        let (rx, producer_handle) =
            spawn_text_chunk_producer(raw_reader, Some(Arc::clone(&pool)), 8 * 1024 * 1024);
        let rx = std::sync::Mutex::new(rx);

        let loop_res: PyResult<()> = (|| {
            let selected_indices_ref = &selected_indices;
            let mut pgen_kept: Vec<(SiteInfo, String, String, Vec<i8>, Option<Vec<u8>>)> =
                Vec::new();
            loop {
                let recv_res = py.detach(|| rx.lock().unwrap().recv());
                let chunk = match recv_res {
                    Ok(Ok(c)) => c,
                    Ok(Err(err)) => return Err(pyo3::exceptions::PyRuntimeError::new_err(err)),
                    Err(_) => break,
                };
                if chunk.is_empty() {
                    continue;
                }

                let rows: Vec<TextI8RowOutcome> = py.detach(|| {
                    let lines: Vec<&[u8]> = chunk
                        .split(|&b| b == b'\n')
                        .filter(|line| {
                            let t = trim_line_end_bytes(line);
                            !t.is_empty() && t[0] != b'#'
                        })
                        .collect();
                    if eff_threads > 1 {
                        pool.install(|| {
                            lines
                                .into_par_iter()
                                .map(|line| {
                                    if text_is_vcf {
                                        process_vcf_bytes_for_pgen_output(
                                            line,
                                            input_samples,
                                            selected_indices_ref,
                                            full_sample_selection,
                                            snps_only,
                                            maf_f32,
                                            geno_f32,
                                            impute,
                                            apply_het_filter,
                                            het_f32,
                                            preserve_alt_orientation,
                                            preserve_phase,
                                        )
                                    } else {
                                        process_hmp_bytes_for_pgen_output(
                                            line,
                                            input_samples,
                                            selected_indices_ref,
                                            full_sample_selection,
                                            snps_only,
                                            maf_f32,
                                            geno_f32,
                                            impute,
                                            apply_het_filter,
                                            het_f32,
                                            preserve_alt_orientation,
                                        )
                                    }
                                })
                                .collect()
                        })
                    } else {
                        lines
                            .into_iter()
                            .map(|line| {
                                if text_is_vcf {
                                    process_vcf_bytes_for_pgen_output(
                                        line,
                                        input_samples,
                                        selected_indices_ref,
                                        full_sample_selection,
                                        snps_only,
                                        maf_f32,
                                        geno_f32,
                                        impute,
                                        apply_het_filter,
                                        het_f32,
                                        preserve_alt_orientation,
                                        preserve_phase,
                                    )
                                } else {
                                    process_hmp_bytes_for_pgen_output(
                                        line,
                                        input_samples,
                                        selected_indices_ref,
                                        full_sample_selection,
                                        snps_only,
                                        maf_f32,
                                        geno_f32,
                                        impute,
                                        apply_het_filter,
                                        het_f32,
                                        preserve_alt_orientation,
                                    )
                                }
                            })
                            .collect()
                    }
                });

                pgen_kept.clear();
                for row in rows {
                    match row {
                        TextI8RowOutcome::SkipInput => {}
                        TextI8RowOutcome::Keep {
                            site,
                            gref,
                            galt,
                            row_i8,
                            phase_track,
                        } => {
                            let mut site = site;
                            apply_snp_name_template(&mut site, snp_name_template_ref);
                            stats.n_sites_seen += 1;
                            if report_progress
                                && stats.n_sites_seen - last_report >= progress_every as u64
                            {
                                if let Some(cb) = progress_callback.as_ref() {
                                    cb.call1(py, (stats.n_sites_seen, total_sites))?;
                                }
                                last_report = stats.n_sites_seen;
                            }
                            pgen_kept.push((site, gref, galt, row_i8, phase_track));
                            stats.n_sites_written += 1;
                        }
                        TextI8RowOutcome::DropMulti => {
                            stats.n_sites_seen += 1;
                            if report_progress
                                && stats.n_sites_seen - last_report >= progress_every as u64
                            {
                                if let Some(cb) = progress_callback.as_ref() {
                                    cb.call1(py, (stats.n_sites_seen, total_sites))?;
                                }
                                last_report = stats.n_sites_seen;
                            }
                            stats.n_sites_dropped_multiallelic += 1;
                        }
                        TextI8RowOutcome::DropNonSnp => {
                            stats.n_sites_seen += 1;
                            if report_progress
                                && stats.n_sites_seen - last_report >= progress_every as u64
                            {
                                if let Some(cb) = progress_callback.as_ref() {
                                    cb.call1(py, (stats.n_sites_seen, total_sites))?;
                                }
                                last_report = stats.n_sites_seen;
                            }
                            stats.n_sites_dropped_non_snp += 1;
                        }
                        TextI8RowOutcome::DropFiltered => {
                            stats.n_sites_seen += 1;
                            if report_progress
                                && stats.n_sites_seen - last_report >= progress_every as u64
                            {
                                if let Some(cb) = progress_callback.as_ref() {
                                    cb.call1(py, (stats.n_sites_seen, total_sites))?;
                                }
                                last_report = stats.n_sites_seen;
                            }
                        }
                        TextI8RowOutcome::Error(msg) => {
                            return Err(pyo3::exceptions::PyRuntimeError::new_err(msg));
                        }
                    }
                }
                if !pgen_kept.is_empty() {
                    write_pgen_batch_with_phase_parallel(
                        py,
                        pool.as_ref(),
                        pgen_w.as_mut().unwrap(),
                        &pgen_kept,
                    )
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                }
            }
            Ok(())
        })();
        drop(rx);
        let _ = producer_handle.join();
        loop_res?;
    } else {
        let mut row_i8: Vec<i8> = Vec::with_capacity(n_samples.max(1));
        while let Some((row, site)) = it.next_snp() {
            stats.n_sites_seen += 1;
            if report_progress && stats.n_sites_seen - last_report >= progress_every as u64 {
                if let Some(cb) = progress_callback.as_ref() {
                    cb.call1(py, (stats.n_sites_seen, total_sites))?;
                }
                last_report = stats.n_sites_seen;
            }

            let (mut gref, mut galt) =
                match normalize_biallelic_variant(&site.ref_allele, &site.alt_allele, snps_only) {
                    Some(x) => x,
                    None => {
                        if site.ref_allele.contains(',') || site.alt_allele.contains(',') {
                            stats.n_sites_dropped_multiallelic += 1;
                        } else {
                            stats.n_sites_dropped_non_snp += 1;
                        }
                        continue;
                    }
                };

            let mut row_sel = if full_sample_selection {
                row
            } else {
                select_row_by_indices(&row, &selected_indices)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?
            };

            let keep = process_snp_row(
                &mut row_sel,
                &mut gref,
                &mut galt,
                maf_f32,
                geno_f32,
                impute,
                apply_het_filter,
                het_f32,
            );
            if !keep {
                continue;
            }

            row_i8.clear();
            row_i8.extend(row_sel.iter().map(|&g| dosage_to_i8_rounded(g)));

            let mut site = site;
            apply_snp_name_template(&mut site, snp_name_template_ref);

            match fmt {
                OutFmt::Vcf => {
                    vcf_w
                        .as_mut()
                        .unwrap()
                        .write_site(&site, &gref, &galt, &row_i8)
                        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                }
                OutFmt::Hmp => {
                    hmp_w
                        .as_mut()
                        .unwrap()
                        .write_site(&site, &gref, &galt, &row_i8)
                        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                }
                OutFmt::Plink => {
                    plink_w
                        .as_mut()
                        .unwrap()
                        .write_site(&site, &gref, &galt, &row_i8)
                        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                }
                OutFmt::Pgen => {
                    write_pgen_site(pgen_w.as_mut().unwrap(), &site, &gref, &galt, &row_i8)
                        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
                }
            }
            stats.n_sites_written += 1;
        }
    }

    if report_progress {
        if let Some(cb) = progress_callback.as_ref() {
            cb.call1(py, (stats.n_sites_seen, total_sites))?;
        }
    }

    match fmt {
        OutFmt::Vcf => {
            vcf_w
                .take()
                .unwrap()
                .finish()
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
        OutFmt::Hmp => {
            hmp_w
                .take()
                .unwrap()
                .finish()
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
        OutFmt::Plink => {
            plink_w
                .take()
                .unwrap()
                .finish()
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
        OutFmt::Pgen => {
            pgen_w
                .take()
                .unwrap()
                .finish()
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
    }

    Ok(stats)
}
