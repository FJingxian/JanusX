/*!
Packed FarmCPU implementation.

Notation
========

Let

  - `y` be the phenotype vector
  - `X0 = [1, C]` be the intercept plus user covariates
  - `S_t` be the pseudo-QTN index set at iteration `t`
  - `X_t = [X0, G_{S_t}]` be the background design at iteration `t`
  - `p_t(i)` be the stage1 FEM p-value for marker `i` conditional on `X_t`
  - `L_t(s, b)` be the lead set selected by window size `s` and lead count `b`
  - `tau` be the stage1 signal threshold supplied by the caller

Stage1 pieces
====================

The classic route runs a conditional FEM scan on `X_t` and scores REM candidate lead sets
by minimizing the FarmCPU log-likelihood over `(window_bp, n_lead)` grid pairs.

Raw route: `-farmcpu`
=========================

This route follows the classic FEM/REM/SUPER chain.

  1. Run the current background model `X_t = [X0, G_{S_t}]`
  2. Use its stage1 prior p-values to build REM candidate lead sets and choose
     `L_t* = argmin_{s,b} REM(L_t(s,b) | X_t, y)`
  3. Apply the rMVP-style threshold / saved-QTN rules to obtain the candidate
     union for this loop
  4. SUPER / Remove update: `S_{t+1} = SUPER(...)` with the classic
     redundancy rule `|r| > 0.7`
  5. Refit the updated background model on `S_{t+1}` to produce the next-loop
     prior p-values
  6. Stop when stage1 reaches the same QTN set, enters a 2-cycle, or hits the
     loop cap

Final scan
==========

After stage1 converges, the classic route performs the packed association scan
using the final background design and writes pseudo-QTN rows.
*/

use crate::assoc2tsv::resolve_assoc_tsv_metadata;
use crate::bedmath::{
    additive_missing_impute_value, decode_mean_imputed_additive_packed_block_rows_f64_stats,
    decode_plink_bed_hardcall, is_identity_indices, packed_byte_lut,
    packed_row_missing_count_selected,
};
use crate::blas::{
    cblas_dgemm_dispatch, CblasInt, OpenBlasThreadGuard, CBLAS_NO_TRANS, CBLAS_ROW_MAJOR,
    CBLAS_TRANS,
};
use crate::brent::brent_minimize;
use crate::eigh::symmetric_eigh_f64_row_major;
use crate::gload::PackedBedSourceReader;
use crate::linalg::{
    chisq_from_beta_se_and_optional_plrt, format_chisq_value, sanitize_assoc_pvalue,
};
use crate::stats_common::{
    check_ctrlc, env_truthy, format_bytes, get_cached_pool, parse_index_vec_i64,
    process_memory_usage, AsyncTsvWriter,
};
use nalgebra::DMatrix;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::f64::consts::LN_10;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FarmcpuRoute {
    Raw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FarmcpuRawRemScorer {
    LegacyPrepared,
    ExactSpectrum,
}

#[inline]
fn farmcpu_raw_rem_scorer_mode() -> FarmcpuRawRemScorer {
    match std::env::var("JX_FARMCPU_RAW_REM_SCORER") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "exact" | "spectrum" | "exact_spectrum" => FarmcpuRawRemScorer::ExactSpectrum,
            _ => FarmcpuRawRemScorer::LegacyPrepared,
        },
        Err(_) => FarmcpuRawRemScorer::LegacyPrepared,
    }
}

#[inline]
fn farmcpu_stage1_timing_enabled() -> bool {
    env_truthy("JX_FARMCPU_STAGE1_TIMING")
}

#[inline]
fn farmcpu_mem_debug_enabled() -> bool {
    env_truthy("JX_FARMCPU_MEM_DEBUG")
}

#[inline]
fn farmcpu_emit_mem_debug(stage: &str, detail: &str) {
    if !farmcpu_mem_debug_enabled() {
        return;
    }
    if let Some(usage) = process_memory_usage() {
        let rss = usage
            .rss_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "NA".to_string());
        let footprint = usage
            .footprint_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "NA".to_string());
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "[farmcpu-mem] stage={stage} {}={} rss={} footprint={} detail={detail}",
            usage.metric,
            format_bytes(usage.current_bytes),
            rss,
            footprint,
        ));
    } else {
        crate::bed2bit_gpu::emit_native_notice("info", &format!("[farmcpu-mem] stage={stage} rss=NA detail={detail}"));
    }
}

#[inline]
fn farmcpu_scan_blas_threads(total_threads: usize) -> usize {
    let raw_override = std::env::var("JX_FARMCPU_BLAS_THREADS").ok();
    farmcpu_scan_blas_threads_from_override(total_threads, raw_override.as_deref())
}

#[inline]
fn farmcpu_scan_blas_threads_from_override(
    total_threads: usize,
    raw_override: Option<&str>,
) -> usize {
    let fallback = total_threads.max(1);
    let Some(raw) = raw_override else {
        return fallback;
    };

    match raw.trim().parse::<usize>() {
        Ok(parsed) if parsed > 0 => parsed,
        _ => fallback,
    }
}

#[inline]
fn farmcpu_raw_major_impute_enabled() -> bool {
    std::env::var("JX_FARMCPU_RAW_IMPUTE_MAJOR").map_or(true, |v| {
        let raw = v.trim().to_ascii_lowercase();
        if matches!(raw.as_str(), "1" | "true" | "yes" | "y" | "on") {
            true
        } else if matches!(raw.as_str(), "0" | "false" | "no" | "n" | "off") {
            false
        } else {
            true
        }
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct FarmcpuStage1TimingAccum {
    iter_count: usize,
    build_x_secs: f64,
    pinv_secs: f64,
    fem_secs: f64,
    rem_secs: f64,
    merge_secs: f64,
    callback_secs: f64,
    total_secs: f64,
    final_merge_secs: f64,
}

impl FarmcpuStage1TimingAccum {
    #[inline]
    fn add_iter(
        &mut self,
        build_x_secs: f64,
        pinv_secs: f64,
        fem_secs: f64,
        rem_secs: f64,
        merge_secs: f64,
        callback_secs: f64,
        total_secs: f64,
    ) {
        self.iter_count += 1;
        self.build_x_secs += build_x_secs;
        self.pinv_secs += pinv_secs;
        self.fem_secs += fem_secs;
        self.rem_secs += rem_secs;
        self.merge_secs += merge_secs;
        self.callback_secs += callback_secs;
        self.total_secs += total_secs;
    }
}

fn farmcpu_stage1_emit_iter_timing(
    _route: FarmcpuRoute,
    iter_idx: usize,
    max_iter: usize,
    qtn_in: usize,
    qtn_out: usize,
    candidate_count: usize,
    build_x_secs: f64,
    pinv_secs: f64,
    fem_secs: f64,
    rem_secs: f64,
    merge_secs: f64,
    callback_secs: f64,
    total_secs: f64,
) {
    let route_label = "raw";
    let known = build_x_secs + pinv_secs + fem_secs + rem_secs + merge_secs + callback_secs;
    let other_secs = (total_secs - known).max(0.0_f64);
    let pct = |x: f64| -> f64 {
        if total_secs > 0.0_f64 {
            (x * 100.0_f64) / total_secs
        } else {
            0.0_f64
        }
    };
    crate::bed2bit_gpu::emit_native_notice("info", &format!(
        "FarmCPU stage1 iter timing route={} iter={}/{} qtn_in={} qtn_out={} candidates={} build_x={:.3}s ({:.1}%) pinv={:.3}s ({:.1}%) fem={:.3}s ({:.1}%) rem={:.3}s ({:.1}%) merge={:.3}s ({:.1}%) callback={:.3}s ({:.1}%) other={:.3}s ({:.1}%) total={:.3}s",
        route_label,
        iter_idx + 1,
        max_iter,
        qtn_in,
        qtn_out,
        candidate_count,
        build_x_secs,
        pct(build_x_secs),
        pinv_secs,
        pct(pinv_secs),
        fem_secs,
        pct(fem_secs),
        rem_secs,
        pct(rem_secs),
        merge_secs,
        pct(merge_secs),
        callback_secs,
        pct(callback_secs),
        other_secs,
        pct(other_secs),
        total_secs,
    ));
}

fn farmcpu_stage1_emit_total_timing(_route: FarmcpuRoute, acc: &FarmcpuStage1TimingAccum) {
    if acc.iter_count == 0 {
        return;
    }
    let route_label = "raw";
    let known = acc.build_x_secs
        + acc.pinv_secs
        + acc.fem_secs
        + acc.rem_secs
        + acc.merge_secs
        + acc.callback_secs
        + acc.final_merge_secs;
    let other_secs = (acc.total_secs - known).max(0.0_f64);
    let pct = |x: f64| -> f64 {
        if acc.total_secs > 0.0_f64 {
            (x * 100.0_f64) / acc.total_secs
        } else {
            0.0_f64
        }
    };
    let fem_side_secs = acc.build_x_secs + acc.pinv_secs + acc.fem_secs;
    crate::bed2bit_gpu::emit_native_notice("info", &format!(
        "FarmCPU stage1 total timing route={} iters={} fem_side={:.3}s ({:.1}%) [build_x={:.3}s ({:.1}%) pinv={:.3}s ({:.1}%) fem_scan={:.3}s ({:.1}%)] rem={:.3}s ({:.1}%) merge={:.3}s ({:.1}%) final_merge={:.3}s ({:.1}%) callback={:.3}s ({:.1}%) other={:.3}s ({:.1}%) total={:.3}s",
        route_label,
        acc.iter_count,
        fem_side_secs,
        pct(fem_side_secs),
        acc.build_x_secs,
        pct(acc.build_x_secs),
        acc.pinv_secs,
        pct(acc.pinv_secs),
        acc.fem_secs,
        pct(acc.fem_secs),
        acc.rem_secs,
        pct(acc.rem_secs),
        acc.merge_secs,
        pct(acc.merge_secs),
        acc.final_merge_secs,
        pct(acc.final_merge_secs),
        acc.callback_secs,
        pct(acc.callback_secs),
        other_secs,
        pct(other_secs),
        acc.total_secs,
    ));
}

#[inline]
fn farmcpu_stage1_debug_path() -> Option<String> {
    match std::env::var("JX_FARMCPU_STAGE1_DEBUG_PATH") {
        Ok(raw) => {
            let s = raw.trim();
            if s.is_empty() {
                None
            } else {
                Some(s.to_string())
            }
        }
        Err(_) => None,
    }
}

struct FarmcpuStage1DebugSink {
    writer: BufWriter<File>,
}

impl FarmcpuStage1DebugSink {
    fn from_env() -> Result<Option<Self>, String> {
        let Some(path) = farmcpu_stage1_debug_path() else {
            return Ok(None);
        };
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("failed to open FarmCPU stage1 debug path '{path}': {e}"))?;
        Ok(Some(Self {
            writer: BufWriter::new(file),
        }))
    }

    fn write_line(&mut self, line: &str) -> Result<(), String> {
        self.writer
            .write_all(line.as_bytes())
            .map_err(|e| format!("failed to write FarmCPU stage1 debug line: {e}"))?;
        self.writer
            .write_all(b"\n")
            .map_err(|e| format!("failed to terminate FarmCPU stage1 debug line: {e}"))
    }

    fn flush(&mut self) -> Result<(), String> {
        self.writer
            .flush()
            .map_err(|e| format!("failed to flush FarmCPU stage1 debug sink: {e}"))
    }
}

fn farmcpu_debug_format_idx_list_1based(idx: &[usize], row_idx: Option<&[usize]>) -> String {
    if idx.is_empty() {
        return "NULL".to_string();
    }
    let mut out = String::new();
    for (i, &marker_idx) in idx.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let src1 = row_idx
            .and_then(|rows| rows.get(marker_idx).copied())
            .unwrap_or(marker_idx)
            .saturating_add(1);
        let _ = write!(out, "{src1}");
    }
    out
}

fn farmcpu_debug_format_marker_list(
    idx: &[usize],
    row_idx: Option<&[usize]>,
    chrom: &CompactChromTable,
    pos: &[i64],
    prior: &FarmcpuStage1Prior,
) -> String {
    if idx.is_empty() {
        return "NULL".to_string();
    }
    let mut out = String::new();
    for (i, &marker_idx) in idx.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let src1 = row_idx
            .and_then(|rows| rows.get(marker_idx).copied())
            .unwrap_or(marker_idx)
            .saturating_add(1);
        let chrom_name = chrom.get(marker_idx).unwrap_or("<missing_chr>");
        let pos_bp = pos.get(marker_idx).copied().unwrap_or(-1_i64);
        let p = prior.p_value(marker_idx);
        if p.is_finite() {
            let _ = write!(out, "{src1}|{chrom_name}:{pos_bp}|{p:.6e}");
        } else {
            let _ = write!(out, "{src1}|{chrom_name}:{pos_bp}|NA");
        }
    }
    out
}

fn farmcpu_debug_format_marker_names(
    idx: &[usize],
    row_idx: Option<&[usize]>,
    chrom: &CompactChromTable,
    pos: &[i64],
) -> String {
    if idx.is_empty() {
        return "NULL".to_string();
    }
    let mut out = String::new();
    for (i, &marker_idx) in idx.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let src1 = row_idx
            .and_then(|rows| rows.get(marker_idx).copied())
            .unwrap_or(marker_idx)
            .saturating_add(1);
        let chrom_name = chrom.get(marker_idx).unwrap_or("<missing_chr>");
        let pos_bp = pos.get(marker_idx).copied().unwrap_or(-1_i64);
        let _ = write!(out, "{src1}|{chrom_name}:{pos_bp}");
    }
    out
}

#[inline]
fn farmcpu_debug_format_score(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v.is_infinite() {
        if v.is_sign_negative() {
            "-Inf".to_string()
        } else {
            "Inf".to_string()
        }
    } else {
        format!("{v:.6e}")
    }
}

#[derive(Clone, Debug)]
struct FarmcpuRemComboResult {
    sz: i64,
    n_lead: usize,
    score: f64,
    leadidx: Vec<usize>,
}

#[derive(Clone, Debug)]
struct FarmcpuRemLeadSearchResult {
    best_combo_idx: usize,
    combos: Vec<FarmcpuRemComboResult>,
}

fn farmcpu_stage1_emit_rem_combo_debug(
    debug: &mut FarmcpuStage1DebugSink,
    _route: FarmcpuRoute,
    iter_idx1: usize,
    rem_result: &FarmcpuRemLeadSearchResult,
    row_idx: Option<&[usize]>,
    chrom: &CompactChromTable,
    pos: &[i64],
    prior: &FarmcpuStage1Prior,
) -> Result<(), String> {
    let route_label = "raw";
    for (combo_idx0, combo) in rem_result.combos.iter().enumerate() {
        let combo_idx1 = combo_idx0 + 1;
        debug.write_line(&format!(
            "rem_combo route={} iter={} combo_idx={} is_best={} sz={} nbin={} lead_n={} score={} lead_rows1={}",
            route_label,
            iter_idx1,
            combo_idx1,
            if combo_idx0 == rem_result.best_combo_idx { 1 } else { 0 },
            combo.sz,
            combo.n_lead,
            combo.leadidx.len(),
            farmcpu_debug_format_score(combo.score),
            farmcpu_debug_format_idx_list_1based(&combo.leadidx, row_idx),
        ))?;
        debug.write_line(&format!(
            "rem_combo_detail route={} iter={} combo_idx={} sz={} nbin={} lead={}",
            route_label,
            iter_idx1,
            combo_idx1,
            combo.sz,
            combo.n_lead,
            farmcpu_debug_format_marker_list(&combo.leadidx, row_idx, chrom, pos, prior),
        ))?;
    }
    debug.flush()
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Debug)]
struct FarmcpuExactRemPrepared {
    n: usize,
    p: usize,
    rank_x: usize,
    x_flat: Vec<f64>,
    ixx: Vec<f64>,
    xtx: Vec<f64>,
    xty_resid: Vec<f64>,
    y_resid: Vec<f64>,
    y_resid_ss: f64,
}

#[derive(Clone, Copy)]
struct PvarColumnIndices {
    chrom: usize,
    pos: usize,
    snp: usize,
    allele0: usize,
    allele1: usize,
}

fn read_pvar_header(
    reader: &mut dyn BufRead,
    path: &str,
) -> Result<(PvarColumnIndices, usize), String> {
    let mut line = String::new();
    let mut line_no = 0usize;
    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("{path}:{}: {e}", line_no + 1))?;
        if n_read == 0 {
            return Err(format!("{path}: missing #CHROM PVAR header"));
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("##") {
            continue;
        }
        if !trimmed.starts_with('#') {
            return Err(format!(
                "{path}:{line_no}: PVAR data appears before #CHROM header"
            ));
        }
        let columns = trimmed
            .split_whitespace()
            .map(|field| field.trim_start_matches('#').to_ascii_uppercase())
            .collect::<Vec<_>>();
        let index = |name: &str| {
            columns
                .iter()
                .position(|column| column == name)
                .ok_or_else(|| format!("{path}: PVAR header is missing {name}"))
        };
        return Ok((
            PvarColumnIndices {
                chrom: index("CHROM")?,
                pos: index("POS")?,
                snp: index("ID")?,
                allele0: index("REF")?,
                allele1: index("ALT")?,
            },
            line_no,
        ));
    }
}

fn normalize_farmcpu_prefix(prefix: &str) -> String {
    let mut normalized = prefix.trim().to_string();
    let lower = normalized.to_ascii_lowercase();
    for suffix in [
        ".bed",
        ".bim",
        ".fam",
        ".pgen",
        ".pvar.zst",
        ".pvar",
        ".psam",
    ] {
        if lower.ends_with(suffix) {
            normalized.truncate(normalized.len().saturating_sub(suffix.len()));
            break;
        }
    }
    normalized
}

fn read_pvar_chrom_pos_selected(
    prefix: &str,
    row_indices: Option<&[usize]>,
    expected_len: usize,
) -> Result<(Vec<String>, Vec<i64>), String> {
    let raw_prefix = prefix;
    let prefix = crate::pgen::normalize_pgen_prefix(prefix);
    let path = crate::pgen::pvar_path_for_prefix(&prefix)
        .to_string_lossy()
        .into_owned();
    let mut reader = if let Some(resident_reader) =
        crate::gload::open_resident_variant_meta_reader(raw_prefix)?
    {
        resident_reader
    } else {
        crate::pgen::open_text_reader(std::path::Path::new(&path))?
    };
    let (columns, mut line_no) = read_pvar_header(&mut reader, &path)?;

    let mut requested = row_indices
        .map(|indices| {
            indices
                .iter()
                .copied()
                .enumerate()
                .map(|(out_idx, source_idx)| (source_idx, out_idx))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    requested.sort_unstable_by_key(|&(source_idx, _)| source_idx);

    let mut chrom_out = if row_indices.is_some() {
        vec![String::new(); expected_len]
    } else {
        Vec::with_capacity(expected_len)
    };
    let mut pos_out = if row_indices.is_some() {
        vec![0i64; expected_len]
    } else {
        Vec::with_capacity(expected_len)
    };
    let mut requested_ptr = 0usize;
    let mut variant_idx = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("{path}:{}: {e}", line_no + 1))?;
        if n_read == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("##") || trimmed.starts_with('#') {
            continue;
        }

        let selected_here = if row_indices.is_some() {
            requested_ptr < requested.len() && requested[requested_ptr].0 == variant_idx
        } else {
            true
        };
        if selected_here {
            let fields = trimmed.split_whitespace().collect::<Vec<_>>();
            let needed = [columns.chrom, columns.pos].into_iter().max().unwrap_or(0);
            if fields.len() <= needed {
                return Err(format!("{path}:{line_no}: malformed PVAR row"));
            }
            let chrom = fields[columns.chrom].to_string();
            let pos = fields[columns.pos].parse::<i64>().map_err(|e| {
                format!(
                    "{path}:{line_no}: invalid POS '{}': {e}",
                    fields[columns.pos]
                )
            })?;
            if row_indices.is_some() {
                while requested_ptr < requested.len() && requested[requested_ptr].0 == variant_idx {
                    let out_idx = requested[requested_ptr].1;
                    chrom_out[out_idx] = chrom.clone();
                    pos_out[out_idx] = pos;
                    requested_ptr += 1;
                }
            } else {
                chrom_out.push(chrom);
                pos_out.push(pos);
            }
        }
        variant_idx = variant_idx.saturating_add(1);
        if row_indices.is_some() && requested_ptr == requested.len() {
            break;
        }
    }

    if row_indices.is_some() && requested_ptr != requested.len() {
        return Err(format!(
            "PVAR ended early: needed row {} but only resolved {} selected rows from {path}",
            requested[requested_ptr].0, requested_ptr
        ));
    }
    if chrom_out.len() != expected_len || pos_out.len() != expected_len {
        return Err(format!(
            "PVAR chrom/pos metadata length mismatch: expected={expected_len}, chrom={}, pos={}",
            chrom_out.len(),
            pos_out.len(),
        ));
    }
    Ok((chrom_out, pos_out))
}

pub(crate) fn resolve_assoc_chrom_pos_metadata(
    bed_prefix: Option<&str>,
    chrom: Vec<String>,
    pos: Vec<i64>,
    row_indices: Option<&[usize]>,
    expected_len: usize,
) -> Result<(Vec<String>, Vec<i64>), String> {
    let all_empty = chrom.is_empty() && pos.is_empty();
    if !all_empty {
        if chrom.len() != expected_len || pos.len() != expected_len {
            return Err(format!(
                "TSV chrom/pos metadata length mismatch: rows={expected_len}, chrom={}, pos={}",
                chrom.len(),
                pos.len(),
            ));
        }
        return Ok((chrom, pos));
    }

    let prefix = bed_prefix
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "empty chrom/pos metadata requires non-empty bed_prefix".to_string())?;
    if crate::pgen::path_uses_pgen(prefix) {
        return read_pvar_chrom_pos_selected(prefix, row_indices, expected_len);
    }
    let bim_prefix = normalize_farmcpu_prefix(prefix);
    let bim_path = format!("{bim_prefix}.bim");
    let select = match row_indices {
        Some(idx) if idx.is_empty() => return Ok((Vec::new(), Vec::new())),
        Some(idx) => Some(idx),
        None => None,
    };
    if let Some(idx) = select {
        if !idx.windows(2).all(|w| w[0] <= w[1]) {
            let (chrom2, pos2, _snp2, _allele02, _allele12) =
                crate::gfcore::read_bim_columns(&bim_prefix, Some(idx))?;
            let pos64 = pos2.into_iter().map(|v| v as i64).collect::<Vec<i64>>();
            if chrom2.len() != expected_len || pos64.len() != expected_len {
                return Err(format!(
                    "BIM chrom/pos metadata length mismatch: expected={expected_len}, chrom={}, pos={}",
                    chrom2.len(),
                    pos64.len(),
                ));
            }
            return Ok((chrom2, pos64));
        }
    }

    let reader: Box<dyn BufRead + Send> =
        if let Some(resident_reader) = crate::gload::open_resident_variant_meta_reader(prefix)? {
            resident_reader
        } else {
            let file = File::open(&bim_path).map_err(|e| format!("{bim_path}: {e}"))?;
            Box::new(BufReader::with_capacity(8 * 1024 * 1024, file))
        };
    let mut chrom_out = Vec::<String>::with_capacity(expected_len);
    let mut pos_out = Vec::<i64>::with_capacity(expected_len);
    let mut want_ptr = 0usize;
    for (line_no, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("{bim_path}:{}: {}", line_no + 1, e))?;
        if let Some(idx) = select {
            if want_ptr >= idx.len() {
                break;
            }
            if line_no != idx[want_ptr] {
                continue;
            }
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 4 {
            return Err(format!(
                "{bim_path}:{}: malformed BIM row (need >=4 columns)",
                line_no + 1
            ));
        }
        let pos_val = toks[3].parse::<i64>().map_err(|_| {
            format!(
                "{bim_path}:{}: invalid POS column '{}'",
                line_no + 1,
                toks[3]
            )
        })?;
        chrom_out.push(toks[0].to_string());
        pos_out.push(pos_val);
        if select.is_some() {
            want_ptr += 1;
        }
    }

    if let Some(idx) = select {
        if want_ptr != idx.len() {
            return Err(format!(
                "BIM ended early: needed row {} but only resolved {} selected rows from {}",
                idx[want_ptr], want_ptr, bim_path
            ));
        }
    }
    if chrom_out.len() != expected_len || pos_out.len() != expected_len {
        return Err(format!(
            "BIM chrom/pos metadata length mismatch: expected={expected_len}, chrom={}, pos={}",
            chrom_out.len(),
            pos_out.len(),
        ));
    }
    Ok((chrom_out, pos_out))
}

/// Dictionary-encoded chromosome label table for FarmCPU.
///
/// Replaces `Vec<String>` (millions of individual heap `String` allocations)
/// with one contiguous `Vec<u32>` (~4 bytes/marker) plus a small `names`
/// dictionary, cutting ~400–500 MB of RSS and avoiding `libmalloc` small-object
/// fragmentation.
#[derive(Clone, Debug, Default)]
struct CompactChromTable {
    names: Vec<String>,
    ids: Vec<u32>,
}

impl CompactChromTable {
    #[inline]
    fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    fn names(&self) -> &[String] {
        &self.names
    }

    #[inline]
    fn id_at(&self, idx: usize) -> usize {
        self.ids[idx] as usize
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<&str> {
        self.ids
            .get(idx)
            .map(|&id| self.names[id as usize].as_str())
    }

    #[inline]
    fn as_str(&self, idx: usize) -> &str {
        &self.names[self.ids[idx] as usize]
    }

    #[inline]
    fn intern(names: &mut Vec<String>, map: &mut HashMap<String, u32>, label: &str) -> u32 {
        if let Some(&id) = map.get(label) {
            id
        } else {
            let id = names.len() as u32;
            let owned = label.to_owned();
            names.push(owned.clone());
            map.insert(owned, id);
            id
        }
    }

    fn from_strings(chrom: Vec<String>) -> Self {
        let mut names = Vec::new();
        let mut map: HashMap<String, u32> = HashMap::new();
        let mut ids = Vec::with_capacity(chrom.len());
        for label in chrom {
            let id = Self::intern(&mut names, &mut map, &label);
            ids.push(id);
        }
        Self { names, ids }
    }
}

fn read_pvar_chrom_pos_compact(
    prefix: &str,
    row_indices: Option<&[usize]>,
    expected_len: usize,
) -> Result<(CompactChromTable, Vec<i64>), String> {
    let raw_prefix = prefix;
    let prefix = crate::pgen::normalize_pgen_prefix(prefix);
    let path = crate::pgen::pvar_path_for_prefix(&prefix)
        .to_string_lossy()
        .into_owned();
    let mut reader = if let Some(resident_reader) =
        crate::gload::open_resident_variant_meta_reader(raw_prefix)?
    {
        resident_reader
    } else {
        crate::pgen::open_text_reader(std::path::Path::new(&path))?
    };
    let (columns, mut line_no) = read_pvar_header(&mut reader, &path)?;

    let mut requested = row_indices
        .map(|indices| {
            indices
                .iter()
                .copied()
                .enumerate()
                .map(|(out_idx, source_idx)| (source_idx, out_idx))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    requested.sort_unstable_by_key(|&(source_idx, _)| source_idx);

    let mut names = Vec::<String>::new();
    let mut name_map = HashMap::<String, u32>::new();
    let mut chrom_ids = if row_indices.is_some() {
        vec![0u32; expected_len]
    } else {
        Vec::with_capacity(expected_len)
    };
    let mut pos_out = if row_indices.is_some() {
        vec![0i64; expected_len]
    } else {
        Vec::with_capacity(expected_len)
    };
    let mut requested_ptr = 0usize;
    let mut variant_idx = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("{path}:{}: {e}", line_no + 1))?;
        if n_read == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("##") || trimmed.starts_with('#') {
            continue;
        }

        let selected_here = if row_indices.is_some() {
            requested_ptr < requested.len() && requested[requested_ptr].0 == variant_idx
        } else {
            true
        };
        if selected_here {
            let fields = trimmed.split_whitespace().collect::<Vec<_>>();
            let needed = [columns.chrom, columns.pos].into_iter().max().unwrap_or(0);
            if fields.len() <= needed {
                return Err(format!("{path}:{line_no}: malformed PVAR row"));
            }
            let cid = CompactChromTable::intern(&mut names, &mut name_map, fields[columns.chrom]);
            let pos = fields[columns.pos].parse::<i64>().map_err(|e| {
                format!(
                    "{path}:{line_no}: invalid POS '{}': {e}",
                    fields[columns.pos]
                )
            })?;
            if row_indices.is_some() {
                while requested_ptr < requested.len() && requested[requested_ptr].0 == variant_idx {
                    let out_idx = requested[requested_ptr].1;
                    chrom_ids[out_idx] = cid;
                    pos_out[out_idx] = pos;
                    requested_ptr += 1;
                }
            } else {
                chrom_ids.push(cid);
                pos_out.push(pos);
            }
        }
        variant_idx = variant_idx.saturating_add(1);
        if row_indices.is_some() && requested_ptr == requested.len() {
            break;
        }
    }

    if row_indices.is_some() && requested_ptr != requested.len() {
        return Err(format!(
            "PVAR ended early: needed row {} but only resolved {} selected rows from {path}",
            requested[requested_ptr].0, requested_ptr
        ));
    }
    if chrom_ids.len() != expected_len || pos_out.len() != expected_len {
        return Err(format!(
            "PVAR chrom/pos metadata length mismatch: expected={expected_len}, chrom={}, pos={}",
            chrom_ids.len(),
            pos_out.len(),
        ));
    }
    Ok((
        CompactChromTable {
            names,
            ids: chrom_ids,
        },
        pos_out,
    ))
}

fn resolve_assoc_chrom_pos_compact(
    bed_prefix: Option<&str>,
    row_indices: Option<&[usize]>,
    expected_len: usize,
) -> Result<(CompactChromTable, Vec<i64>), String> {
    let prefix = bed_prefix
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "empty chrom/pos metadata requires non-empty bed_prefix".to_string())?;
    if crate::pgen::path_uses_pgen(prefix) {
        return read_pvar_chrom_pos_compact(prefix, row_indices, expected_len);
    }
    let bim_prefix = normalize_farmcpu_prefix(prefix);
    let bim_path = format!("{bim_prefix}.bim");
    let select = match row_indices {
        Some(idx) if idx.is_empty() => return Ok((CompactChromTable::default(), Vec::new())),
        Some(idx) => Some(idx),
        None => None,
    };
    if let Some(idx) = select {
        if !idx.windows(2).all(|w| w[0] <= w[1]) {
            let (chrom2, pos2, _snp2, _allele02, _allele12) =
                crate::gfcore::read_bim_columns(&bim_prefix, Some(idx))?;
            let pos64 = pos2.into_iter().map(|v| v as i64).collect::<Vec<i64>>();
            if chrom2.len() != expected_len || pos64.len() != expected_len {
                return Err(format!(
                    "BIM chrom/pos metadata length mismatch: expected={expected_len}, chrom={}, pos={}",
                    chrom2.len(),
                    pos64.len(),
                ));
            }
            return Ok((CompactChromTable::from_strings(chrom2), pos64));
        }
    }

    let mut reader: Box<dyn BufRead + Send> =
        if let Some(resident_reader) = crate::gload::open_resident_variant_meta_reader(prefix)? {
            resident_reader
        } else {
            let file = File::open(&bim_path).map_err(|e| format!("{bim_path}: {e}"))?;
            Box::new(BufReader::with_capacity(8 * 1024 * 1024, file))
        };
    let mut names = Vec::<String>::new();
    let mut name_map = HashMap::<String, u32>::new();
    let mut chrom_ids = Vec::<u32>::with_capacity(expected_len);
    let mut pos_out = Vec::<i64>::with_capacity(expected_len);
    let mut want_ptr = 0usize;
    let mut line_no = 0usize;
    let mut line = String::new();
    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("{bim_path}:{}: {e}", line_no + 1))?;
        if n_read == 0 {
            break;
        }
        if let Some(idx) = select {
            if want_ptr >= idx.len() {
                break;
            }
            if line_no != idx[want_ptr] {
                line_no += 1;
                continue;
            }
        }
        let mut toks = line.split_whitespace();
        let chrom_tok = toks.next();
        let _snp_tok = toks.next();
        let _cm_tok = toks.next();
        let pos_tok = toks.next();
        let (Some(chrom_tok), Some(pos_tok)) = (chrom_tok, pos_tok) else {
            return Err(format!(
                "{bim_path}:{}: malformed BIM row (need >=4 columns)",
                line_no + 1
            ));
        };
        let pos_val = pos_tok.parse::<i64>().map_err(|_| {
            format!(
                "{bim_path}:{}: invalid POS column '{}'",
                line_no + 1,
                pos_tok
            )
        })?;
        let cid = CompactChromTable::intern(&mut names, &mut name_map, chrom_tok);
        if let Some(idx) = select {
            while want_ptr < idx.len() && line_no == idx[want_ptr] {
                chrom_ids.push(cid);
                pos_out.push(pos_val);
                want_ptr += 1;
            }
        } else {
            chrom_ids.push(cid);
            pos_out.push(pos_val);
        }
        line_no += 1;
    }

    if let Some(idx) = select {
        if want_ptr != idx.len() {
            return Err(format!(
                "BIM ended early: needed row {} but only resolved {} selected rows from {}",
                idx[want_ptr], want_ptr, bim_path
            ));
        }
    }
    if chrom_ids.len() != expected_len || pos_out.len() != expected_len {
        return Err(format!(
            "BIM chrom/pos metadata length mismatch: expected={expected_len}, chrom={}, pos={}",
            chrom_ids.len(),
            pos_out.len(),
        ));
    }
    Ok((
        CompactChromTable {
            names,
            ids: chrom_ids,
        },
        pos_out,
    ))
}

pub(crate) struct BimSelectedFieldStream {
    metadata_path: String,
    reader: Box<dyn BufRead + Send>,
    next_line_no: usize,
    next_row_idx: usize,
    pvar_columns: Option<PvarColumnIndices>,
}

impl BimSelectedFieldStream {
    pub(crate) fn open(prefix: &str) -> Result<Self, String> {
        let is_pgen = crate::pgen::path_uses_pgen(prefix);
        let normalized_prefix = if is_pgen {
            crate::pgen::normalize_pgen_prefix(prefix)
        } else {
            normalize_farmcpu_prefix(prefix)
        };
        let metadata_path = if is_pgen {
            crate::pgen::pvar_path_for_prefix(&normalized_prefix)
                .to_string_lossy()
                .into_owned()
        } else {
            format!("{normalized_prefix}.bim")
        };
        let mut reader = if let Some(resident_reader) =
            crate::gload::open_resident_variant_meta_reader(prefix)?
        {
            resident_reader
        } else if is_pgen {
            crate::pgen::open_text_reader(std::path::Path::new(&metadata_path))?
        } else {
            let file = File::open(&metadata_path).map_err(|e| format!("{metadata_path}: {e}"))?;
            Box::new(BufReader::with_capacity(8 * 1024 * 1024, file))
        };
        let (pvar_columns, next_line_no) = if is_pgen {
            let (columns, line_no) = read_pvar_header(&mut reader, &metadata_path)?;
            (Some(columns), line_no)
        } else {
            (None, 0usize)
        };
        Ok(Self {
            metadata_path,
            reader,
            next_line_no,
            next_row_idx: 0usize,
            pvar_columns,
        })
    }

    pub(crate) fn read_block(
        &mut self,
        source_rows: &[usize],
    ) -> Result<(Vec<String>, Vec<String>, Vec<String>), String> {
        if source_rows.is_empty() {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        if !source_rows.windows(2).all(|w| w[0] <= w[1]) {
            return Err("variant metadata stream requires sorted source_rows".to_string());
        }
        let mut snp = Vec::<String>::with_capacity(source_rows.len());
        let mut allele0 = Vec::<String>::with_capacity(source_rows.len());
        let mut allele1 = Vec::<String>::with_capacity(source_rows.len());
        let mut want_ptr = 0usize;
        let mut line = String::new();
        while want_ptr < source_rows.len() {
            line.clear();
            let n_read = self
                .reader
                .read_line(&mut line)
                .map_err(|e| format!("{}:{}: {}", self.metadata_path, self.next_line_no + 1, e))?;
            if n_read == 0 {
                return Err(format!(
                    "variant metadata ended early: needed row {} but only resolved {} selected rows from {}",
                    source_rows[want_ptr], want_ptr, self.metadata_path
                ));
            }
            self.next_line_no += 1;
            let trimmed = line.trim();
            if trimmed.is_empty()
                || (self.pvar_columns.is_some()
                    && (trimmed.starts_with("##") || trimmed.starts_with('#')))
            {
                continue;
            }
            let cur_row_idx = self.next_row_idx;
            self.next_row_idx = self.next_row_idx.saturating_add(1);
            let want_row = source_rows[want_ptr];
            if cur_row_idx < want_row {
                continue;
            }
            if cur_row_idx > want_row {
                return Err(format!(
                    "BIM stream advanced past requested row: current={}, requested={} ({})",
                    cur_row_idx, want_row, self.metadata_path
                ));
            }
            let fields: Vec<&str> = trimmed.split_whitespace().collect();
            if let Some(columns) = self.pvar_columns {
                let needed = [columns.snp, columns.allele0, columns.allele1]
                    .into_iter()
                    .max()
                    .unwrap_or(0);
                if fields.len() <= needed {
                    return Err(format!(
                        "{}:{}: malformed PVAR row",
                        self.metadata_path, self.next_line_no
                    ));
                }
                while want_ptr < source_rows.len() && source_rows[want_ptr] == cur_row_idx {
                    snp.push(fields[columns.snp].to_string());
                    allele0.push(fields[columns.allele0].to_string());
                    allele1.push(fields[columns.allele1].to_string());
                    want_ptr += 1;
                }
            } else {
                if fields.len() < 6 {
                    return Err(format!(
                        "{}:{}: malformed BIM row (need >=6 columns)",
                        self.metadata_path, self.next_line_no
                    ));
                }
                while want_ptr < source_rows.len() && source_rows[want_ptr] == cur_row_idx {
                    snp.push(fields[1].to_string());
                    allele0.push(fields[4].to_string());
                    allele1.push(fields[5].to_string());
                    want_ptr += 1;
                }
            }
        }
        Ok((snp, allele0, allele1))
    }
}

fn parse_nonnegative_index_vec_i64(indices: &[i64], label: &str) -> PyResult<Vec<usize>> {
    let mut out = Vec::with_capacity(indices.len());
    for (i, &v) in indices.iter().enumerate() {
        if v < 0 {
            return Err(PyRuntimeError::new_err(format!(
                "{label}[{i}] must be >= 0, got {v}"
            )));
        }
        out.push(v as usize);
    }
    Ok(out)
}

#[inline]
pub(crate) fn decode_packed_rows_to_sample_major(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    row_indices: &[usize],
    packed_row_lookup: Option<&[usize]>,
    sample_idx: &[usize],
    row_flip: &[bool],
    row_maf: &[f32],
) -> Result<Vec<f64>, String> {
    if bytes_per_snp == 0 {
        return Err("invalid bytes_per_snp=0 in packed decode".to_string());
    }
    if packed_flat.len() % bytes_per_snp != 0 {
        return Err("packed length is not divisible by bytes_per_snp in packed decode".to_string());
    }
    let n = sample_idx.len();
    let k = row_indices.len();
    let packed_rows = packed_flat.len() / bytes_per_snp;
    let impute_major = farmcpu_raw_major_impute_enabled();
    let mut out = vec![0.0_f64; n * k];
    for (col, &local_row_idx) in row_indices.iter().enumerate() {
        if local_row_idx >= row_flip.len() || local_row_idx >= row_maf.len() {
            return Err(format!(
                "row metadata index out of bounds in packed decode: idx={}, row_flip={}, row_maf={}",
                local_row_idx,
                row_flip.len(),
                row_maf.len()
            ));
        }
        let packed_row_idx = if let Some(lookup) = packed_row_lookup {
            *lookup.get(local_row_idx).ok_or_else(|| {
                format!(
                    "packed row lookup index out of bounds in packed decode: idx={}, lookup_len={}",
                    local_row_idx,
                    lookup.len()
                )
            })?
        } else {
            local_row_idx
        };
        if packed_row_idx >= packed_rows {
            return Err(format!(
                "packed row index out of bounds in packed decode: idx={}, packed_rows={}",
                packed_row_idx, packed_rows
            ));
        }
        let row =
            &packed_flat[packed_row_idx * bytes_per_snp..(packed_row_idx + 1) * bytes_per_snp];
        let flip = row_flip[local_row_idx];
        let mean_g = 2.0_f64 * row_maf[local_row_idx] as f64;
        let missing_g = additive_missing_impute_value(mean_g, impute_major);
        for (i, &sidx) in sample_idx.iter().enumerate() {
            let b = row[sidx >> 2];
            let code = (b >> ((sidx & 3) * 2)) & 0b11;
            let mut gv = match decode_plink_bed_hardcall(code) {
                Some(v) => v,
                None => missing_g,
            };
            if flip && code != 0b01 {
                gv = 2.0 - gv;
            }
            out[i * k + col] = gv;
        }
    }
    Ok(out)
}

fn rank_bin_leads_by_abs_t(sz: i64, prior: &FarmcpuStage1Prior, pos: &[i64]) -> Vec<usize> {
    let abs_t = &prior.abs_t;
    if abs_t.is_empty() {
        return Vec::new();
    }

    let t_sat = prior.t_evaluator.saturation_abs_t();
    let has_zero_qtn = prior.zero_qtn_p.is_some();

    let mut bin_slots: HashMap<i64, usize> = HashMap::new();
    // (bin_id, best_marker_idx, lazily cached exact p-value of best_marker_idx)
    let mut bins: Vec<(i64, usize, Option<f64>)> = Vec::new();
    let mut previous_bin: Option<(i64, usize)> = None;
    for idx in 0..abs_t.len() {
        let bin = pos[idx].div_euclid(sz);
        // Genomic rows usually stay in one bin for many consecutive markers.
        // Reuse its slot without hashing every marker; the map also handles
        // unsorted rows and bins revisited later in the input.
        let slot = match previous_bin {
            Some((last_bin, slot)) if last_bin == bin => slot,
            _ => {
                let slot = *bin_slots.entry(bin).or_insert_with(|| {
                    bins.push((bin, idx, None));
                    bins.len() - 1
                });
                previous_bin = Some((bin, slot));
                slot
            }
        };
        let best_idx = bins[slot].1;
        if idx == best_idx {
            continue;
        }
        let cand_t = abs_t[idx];
        let best_t = abs_t[best_idx];
        // Exact equality of |t| yields identical p_two_sided(t), so ties keep first.
        // Saturation: if best_t >= t_sat (with no zero-p QTN override), best_p is
        // already f64::MIN_POSITIVE and cannot be beaten.
        // Outside the df-scaled near-tie band around best_t (guarding against
        // rounding non-monotonicity and the betacf branch seam), cand_t < best_t
        // cannot yield a smaller p.
        if (!has_zero_qtn && best_t >= t_sat)
            || cand_t == best_t
            || (cand_t < best_t
                && (!best_t.is_finite()
                    || (best_t - cand_t) > prior.t_evaluator.near_tie_tol(best_t)))
        {
            continue;
        }
        // Evaluate exact p on running maxima and near-ties around best_t,
        // guaranteeing bit-for-bit identical tie-breaking.
        let best_p = *bins[slot].2.get_or_insert_with(|| prior.p_value(best_idx));
        let cand_p = prior.p_value(idx);
        if cand_p.total_cmp(&best_p).is_lt() {
            bins[slot].1 = idx;
            bins[slot].2 = Some(cand_p);
        }
    }

    // Compute exact p once per bin lead (reusing cached values) and sort by a
    // fixed, strictly transitive (p, bin_id) total order matching legacy behavior.
    let mut bins_with_p: Vec<(i64, usize, f64)> = bins
        .into_iter()
        .map(|(bin, idx, cached_p)| (bin, idx, cached_p.unwrap_or_else(|| prior.p_value(idx))))
        .collect();
    bins_with_p.sort_unstable_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    bins_with_p.into_iter().map(|(_, idx, _)| idx).collect()
}

fn farmcpu_raw_prepare_seq_qtn_with_lookup(
    qtn_saved: &[usize],
    opt_lead: &[usize],
    p_at: impl Fn(usize) -> f64,
    global_pos: &[i64],
    qtn_threshold: f64,
    keep_saved: bool,
) -> Vec<usize> {
    let mut union: Vec<usize> = Vec::with_capacity(opt_lead.len() + qtn_saved.len());
    let mut seen_union: HashSet<usize> = HashSet::with_capacity(opt_lead.len() + qtn_saved.len());
    for &idx in opt_lead.iter() {
        if seen_union.insert(idx) {
            union.push(idx);
        }
    }
    for &idx in qtn_saved.iter() {
        if seen_union.insert(idx) {
            union.push(idx);
        }
    }
    if union.is_empty() {
        return Vec::new();
    }

    let saved_set: HashSet<usize> = if keep_saved {
        qtn_saved.iter().copied().collect()
    } else {
        HashSet::new()
    };
    let threshold_enabled = qtn_threshold.is_finite() && qtn_threshold > 0.0;
    let mut filtered: Vec<(usize, f64)> = union
        .into_iter()
        .filter_map(|idx| {
            let p = p_at(idx);
            if keep_saved && saved_set.contains(&idx) {
                return Some((idx, p));
            }
            if !threshold_enabled || (p.is_finite() && p < qtn_threshold) {
                Some((idx, p))
            } else {
                None
            }
        })
        .collect();
    if filtered.is_empty() {
        return Vec::new();
    }

    filtered.sort_by(|&(a, pa), &(b, pb)| pa.total_cmp(&pb).then_with(|| a.cmp(&b)));

    let mut pos_seen: HashSet<i64> = HashSet::with_capacity(filtered.len());
    let mut out: Vec<usize> = Vec::with_capacity(filtered.len());
    for (idx, _) in filtered.into_iter() {
        let gp = global_pos.get(idx).copied().unwrap_or(i64::MIN);
        if pos_seen.insert(gp) {
            out.push(idx);
        }
    }
    out
}

#[cfg(test)]
fn farmcpu_raw_prepare_seq_qtn(
    qtn_saved: &[usize],
    opt_lead: &[usize],
    femp: &[f64],
    global_pos: &[i64],
    qtn_threshold: f64,
    keep_saved: bool,
) -> Vec<usize> {
    farmcpu_raw_prepare_seq_qtn_with_lookup(
        qtn_saved,
        opt_lead,
        |idx| femp.get(idx).copied().unwrap_or(1.0_f64),
        global_pos,
        qtn_threshold,
        keep_saved,
    )
}

fn farmcpu_sorted_intersection_len(a: &[usize], b: &[usize]) -> usize {
    let aset: HashSet<usize> = a.iter().copied().collect();
    b.iter().filter(|&&idx| aset.contains(&idx)).count()
}

fn farmcpu_sorted_union_len(a: &[usize], b: &[usize]) -> usize {
    let mut aset: HashSet<usize> = a.iter().copied().collect();
    aset.extend(b.iter().copied());
    aset.len()
}

fn farmcpu_sorted_overlap_ratio(a: &[usize], b: &[usize]) -> f64 {
    let denom = farmcpu_sorted_union_len(a, b);
    if denom == 0 {
        0.0
    } else {
        farmcpu_sorted_intersection_len(a, b) as f64 / denom as f64
    }
}

pub(crate) enum FarmcpuPackedSource<'a> {
    Slice {
        packed_flat: &'a [u8],
        bytes_per_snp: usize,
        m_packed: usize,
    },
    Stream {
        prefix: String,
        n_samples_full: usize,
        bytes_per_snp: usize,
        m_packed: usize,
        reader: Mutex<PackedBedSourceReader>,
    },
}

impl<'a> FarmcpuPackedSource<'a> {
    pub(crate) fn slice(packed_flat: &'a [u8], bytes_per_snp: usize) -> Result<Self, String> {
        if bytes_per_snp == 0 {
            return Err("invalid packed shape".to_string());
        }
        if packed_flat.len() % bytes_per_snp != 0 {
            return Err("packed length is not divisible by bytes_per_snp".to_string());
        }
        let m_packed = packed_flat.len() / bytes_per_snp;
        Ok(Self::Slice {
            packed_flat,
            bytes_per_snp,
            m_packed,
        })
    }

    pub(crate) fn stream(prefix: &str, n_samples_full: usize) -> Result<Self, String> {
        let reader = PackedBedSourceReader::open(prefix, n_samples_full)?;
        let bytes_per_snp = reader.bytes_per_snp();
        let m_packed = reader.n_snps();
        Ok(Self::Stream {
            prefix: prefix.to_string(),
            n_samples_full,
            bytes_per_snp,
            m_packed,
            reader: Mutex::new(reader),
        })
    }

    #[inline]
    pub(crate) fn bytes_per_snp(&self) -> usize {
        match self {
            Self::Slice { bytes_per_snp, .. } | Self::Stream { bytes_per_snp, .. } => {
                *bytes_per_snp
            }
        }
    }

    #[inline]
    pub(crate) fn m_packed(&self) -> usize {
        match self {
            Self::Slice { m_packed, .. } | Self::Stream { m_packed, .. } => *m_packed,
        }
    }

    pub(crate) fn resident_packed_bed(&self) -> Option<Arc<crate::gload::ResidentPackedBed>> {
        match self {
            Self::Slice { .. } => None,
            Self::Stream { reader, .. } => {
                reader.lock().ok().and_then(|r| r.resident_packed_bed())
            }
        }
    }

    pub(crate) fn open_scan_reader(&self) -> Result<Option<PackedBedSourceReader>, String> {
        match self {
            Self::Slice { .. } => Ok(None),
            Self::Stream {
                prefix,
                n_samples_full,
                ..
            } => Ok(Some(PackedBedSourceReader::open(prefix, *n_samples_full)?)),
        }
    }

    pub(crate) fn read_rows_packed_into(
        &self,
        scan_reader: Option<&mut PackedBedSourceReader>,
        source_rows: &[usize],
        out: &mut [u8],
    ) -> Result<(), String> {
        let bps = self.bytes_per_snp();
        let need = source_rows.len().saturating_mul(bps);
        if out.len() < need {
            return Err(format!(
                "packed row buffer too small: got {}, need {need}",
                out.len()
            ));
        }
        if source_rows.is_empty() {
            return Ok(());
        }
        match self {
            Self::Slice {
                packed_flat,
                m_packed,
                ..
            } => {
                for (i, &src_row) in source_rows.iter().enumerate() {
                    if src_row >= *m_packed {
                        return Err(format!(
                            "source row {src_row} out of range (m_packed={m_packed})"
                        ));
                    }
                    out[i * bps..(i + 1) * bps]
                        .copy_from_slice(&packed_flat[src_row * bps..(src_row + 1) * bps]);
                }
                Ok(())
            }
            Self::Stream { reader, .. } => {
                let is_sorted = source_rows.windows(2).all(|w| w[0] <= w[1]);
                let first = source_rows[0];
                let last = *source_rows.last().unwrap_or(&first);
                let span = if is_sorted {
                    last.saturating_sub(first).saturating_add(1)
                } else {
                    usize::MAX
                };
                let contiguous = is_sorted && span == source_rows.len();
                let dense_span = is_sorted
                    && !contiguous
                    && span <= source_rows.len().saturating_mul(6).max(4096);
                let mut read_with = |r: &mut PackedBedSourceReader| -> Result<(), String> {
                    if contiguous {
                        let got = r.read_source_block(first, span, &mut out[..need])?;
                        if got != span {
                            return Err(format!(
                                "short BED block read: got {got}, expected {span}"
                            ));
                        }
                    } else if dense_span {
                        const MAX_DENSE_SPAN_BYTES: usize = 64 * 1024 * 1024;
                        let max_span_rows = (MAX_DENSE_SPAN_BYTES / bps.max(1)).max(1);
                        let mut raw_buf = Vec::<u8>::new();
                        let mut sub_start = 0usize;
                        while sub_start < source_rows.len() {
                            let sub_first = source_rows[sub_start];
                            let mut sub_end = sub_start + 1;
                            while sub_end < source_rows.len()
                                && source_rows[sub_end].saturating_sub(sub_first) < max_span_rows
                            {
                                sub_end += 1;
                            }
                            let sub_rows = &source_rows[sub_start..sub_end];
                            let sub_last = sub_rows[sub_rows.len() - 1];
                            let sub_span = sub_last.saturating_sub(sub_first).saturating_add(1);
                            let sub_need = sub_span.saturating_mul(bps);
                            if raw_buf.len() < sub_need {
                                raw_buf.resize(sub_need, 0);
                            }
                            let got = r.read_source_block(
                                sub_first,
                                sub_span,
                                &mut raw_buf[..sub_need],
                            )?;
                            if got != sub_span {
                                return Err(format!(
                                    "short BED span read: got {got}, expected {sub_span}"
                                ));
                            }
                            let out_sub = &mut out[sub_start * bps..sub_end * bps];
                            if sub_rows.len() >= 1024 && rayon::current_num_threads() > 1 {
                                let raw_ref = &raw_buf[..sub_need];
                                out_sub
                                    .par_chunks_mut(bps)
                                    .enumerate()
                                    .for_each(|(i, dst)| {
                                        let rel = sub_rows[i] - sub_first;
                                        dst.copy_from_slice(&raw_ref[rel * bps..(rel + 1) * bps]);
                                    });
                            } else {
                                for (i, &src_row) in sub_rows.iter().enumerate() {
                                    let rel = src_row - sub_first;
                                    out_sub[i * bps..(i + 1) * bps].copy_from_slice(
                                        &raw_buf[rel * bps..(rel + 1) * bps],
                                    );
                                }
                            }
                            sub_start = sub_end;
                        }
                    } else {
                        r.read_source_rows_sparse(source_rows, &mut out[..need])?;
                    }
                    Ok(())
                };
                if let Some(r) = scan_reader {
                    read_with(r)?;
                } else {
                    let mut guard = reader
                        .lock()
                        .map_err(|_| "packed stream reader mutex poisoned".to_string())?;
                    read_with(&mut guard)?;
                }
                Ok(())
            }
        }
    }

    fn decode_rows_to_sample_major(
        &self,
        row_indices: &[usize],
        packed_row_lookup: Option<&[usize]>,
        sample_idx: &[usize],
        row_flip: &[bool],
        row_maf: &[f32],
    ) -> Result<Vec<f64>, String> {
        match self {
            Self::Slice {
                packed_flat,
                bytes_per_snp,
                ..
            } => decode_packed_rows_to_sample_major(
                packed_flat,
                *bytes_per_snp,
                row_indices,
                packed_row_lookup,
                sample_idx,
                row_flip,
                row_maf,
            ),
            Self::Stream {
                bytes_per_snp,
                reader,
                ..
            } => {
                if row_indices.is_empty() {
                    return Ok(Vec::new());
                }
                let mut source_rows = Vec::with_capacity(row_indices.len());
                let mut sub_flip = Vec::with_capacity(row_indices.len());
                let mut sub_maf = Vec::with_capacity(row_indices.len());
                for &local_row_idx in row_indices.iter() {
                    if local_row_idx >= row_flip.len() || local_row_idx >= row_maf.len() {
                        return Err(format!(
                            "row metadata index out of bounds in packed decode: idx={}, row_flip={}, row_maf={}",
                            local_row_idx,
                            row_flip.len(),
                            row_maf.len()
                        ));
                    }
                    let src_row = if let Some(lookup) = packed_row_lookup {
                        *lookup.get(local_row_idx).ok_or_else(|| {
                            format!(
                                "packed row lookup index out of bounds in packed decode: idx={}, lookup_len={}",
                                local_row_idx,
                                lookup.len()
                            )
                        })?
                    } else {
                        local_row_idx
                    };
                    source_rows.push(src_row);
                    sub_flip.push(row_flip[local_row_idx]);
                    sub_maf.push(row_maf[local_row_idx]);
                }
                let mut buf = vec![0u8; source_rows.len().saturating_mul(*bytes_per_snp)];
                {
                    let mut guard = reader
                        .lock()
                        .map_err(|_| "FarmCPU stream reader mutex poisoned".to_string())?;
                    guard.read_source_rows_sparse(&source_rows, &mut buf)?;
                }
                let local_idx: Vec<usize> = (0..source_rows.len()).collect();
                decode_packed_rows_to_sample_major(
                    &buf,
                    *bytes_per_snp,
                    &local_idx,
                    None,
                    sample_idx,
                    &sub_flip,
                    &sub_maf,
                )
            }
        }
    }

    fn read_sparse_row_missing_counts(
        &self,
        local_indices: &[usize],
        packed_row_lookup: Option<&[usize]>,
        n_samples: usize,
        sample_idx: &[usize],
    ) -> Result<Vec<usize>, String> {
        if local_indices.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::Slice {
                packed_flat,
                bytes_per_snp,
                ..
            } => {
                let mut out = Vec::with_capacity(local_indices.len());
                for &idx in local_indices.iter() {
                    let src_row = packed_row_lookup.map(|v| v[idx]).unwrap_or(idx);
                    let row =
                        &packed_flat[src_row * *bytes_per_snp..(src_row + 1) * *bytes_per_snp];
                    out.push(packed_row_missing_count_selected(
                        row, n_samples, sample_idx,
                    ));
                }
                Ok(out)
            }
            Self::Stream {
                bytes_per_snp,
                reader,
                ..
            } => {
                let source_rows: Vec<usize> = local_indices
                    .iter()
                    .map(|&idx| packed_row_lookup.map(|v| v[idx]).unwrap_or(idx))
                    .collect();
                let mut buf = vec![0u8; source_rows.len().saturating_mul(*bytes_per_snp)];
                {
                    let mut guard = reader
                        .lock()
                        .map_err(|_| "FarmCPU stream reader mutex poisoned".to_string())?;
                    guard.read_source_rows_sparse(&source_rows, &mut buf)?;
                }
                let mut out = Vec::with_capacity(source_rows.len());
                for i in 0..source_rows.len() {
                    let row = &buf[i * *bytes_per_snp..(i + 1) * *bytes_per_snp];
                    out.push(packed_row_missing_count_selected(
                        row, n_samples, sample_idx,
                    ));
                }
                Ok(out)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_scan_block(
        &self,
        scan_reader: &mut Option<PackedBedSourceReader>,
        packed_scratch: &mut Vec<u8>,
        rel_indices_scratch: &mut Vec<usize>,
        n_samples: usize,
        row_flip: &[bool],
        row_maf: &[f32],
        impute_major: bool,
        sample_idx: &[usize],
        full_sample_fast: bool,
        row_indices: Option<&[usize]>,
        row_start: usize,
        n_block: usize,
        rhs: &[f64],
        geno_slice: &mut [f64],
        sy_slice: &mut [f64],
        ss_slice: &mut [f64],
        miss_slice: Option<&mut [usize]>,
        code4_lut: &[[u8; 4]; 256],
        pool: Option<&std::sync::Arc<rayon::ThreadPool>>,
    ) -> Result<(), String> {
        let run_decode = |packed_buf: &[u8],
                          bps: usize,
                          flip_slice: &[bool],
                          maf_slice: &[f32],
                          lookup: Option<&[usize]>,
                          start_idx: usize,
                          geno_dst: &mut [f64],
                          sy_dst: &mut [f64],
                          ss_dst: &mut [f64],
                          miss_dst: Option<&mut [usize]>|
         -> Result<(), String> {
            let mut runner = || {
                decode_mean_imputed_additive_packed_block_rows_f64_stats(
                    packed_buf,
                    bps,
                    n_samples,
                    flip_slice,
                    maf_slice,
                    impute_major,
                    sample_idx,
                    full_sample_fast,
                    lookup,
                    start_idx,
                    rhs,
                    geno_dst,
                    sy_dst,
                    ss_dst,
                    code4_lut,
                    pool,
                )
            };
            if let Some(p) = pool {
                p.install(&mut runner)?;
            } else {
                runner()?;
            }
            if let Some(miss_out) = miss_dst {
                let mut fill_miss = || {
                    miss_out
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(local_idx, dst)| {
                            let src_row = if let Some(l) = lookup {
                                l[start_idx + local_idx]
                            } else {
                                start_idx + local_idx
                            };
                            let row = &packed_buf[src_row * bps..(src_row + 1) * bps];
                            *dst = packed_row_missing_count_selected(row, n_samples, sample_idx);
                        });
                };
                if let Some(p) = pool {
                    p.install(fill_miss);
                } else {
                    fill_miss();
                }
            }
            Ok(())
        };
        match self {
            Self::Slice {
                packed_flat,
                bytes_per_snp,
                ..
            } => run_decode(
                packed_flat,
                *bytes_per_snp,
                row_flip,
                row_maf,
                row_indices,
                row_start,
                geno_slice,
                sy_slice,
                ss_slice,
                miss_slice,
            ),
            Self::Stream { bytes_per_snp, .. } => {
                let reader = scan_reader
                    .as_mut()
                    .ok_or_else(|| "FarmCPU scan stream reader is unavailable".to_string())?;
                let bps = *bytes_per_snp;
                let row_end = row_start + n_block;
                let sub_flip = &row_flip[row_start..row_end];
                let sub_maf = &row_maf[row_start..row_end];
                if let Some(ridx) = row_indices {
                    let block_src = &ridx[row_start..row_end];
                    let first = block_src[0];
                    let is_contig = block_src.iter().enumerate().all(|(i, &r)| r == first + i);
                    if is_contig {
                        let need = n_block.saturating_mul(bps);
                        if packed_scratch.len() < need {
                            packed_scratch.resize(need, 0);
                        }
                        let got = reader.read_source_block(
                            first,
                            n_block,
                            &mut packed_scratch[..need],
                        )?;
                        if got != n_block {
                            return Err(format!(
                                "FarmCPU stream read truncated: requested {n_block} rows at {first}, got {got}"
                            ));
                        }
                        run_decode(
                            &packed_scratch[..need],
                            bps,
                            sub_flip,
                            sub_maf,
                            None,
                            0,
                            geno_slice,
                            sy_slice,
                            ss_slice,
                            miss_slice,
                        )
                    } else {
                        let is_sorted = block_src.windows(2).all(|w| w[0] <= w[1]);
                        let span = if is_sorted {
                            block_src[n_block - 1]
                                .saturating_sub(first)
                                .saturating_add(1)
                        } else {
                            usize::MAX
                        };
                        if is_sorted
                            && span <= n_block.saturating_mul(4).max(4096)
                            && span <= 65_536
                        {
                            let need = span.saturating_mul(bps);
                            if packed_scratch.len() < need {
                                packed_scratch.resize(need, 0);
                            }
                            let got = reader.read_source_block(
                                first,
                                span,
                                &mut packed_scratch[..need],
                            )?;
                            if got != span {
                                return Err(format!(
                                    "FarmCPU stream span read truncated: requested {span} rows at {first}, got {got}"
                                ));
                            }
                            rel_indices_scratch.clear();
                            rel_indices_scratch.extend(block_src.iter().map(|&r| r - first));
                            run_decode(
                                &packed_scratch[..need],
                                bps,
                                sub_flip,
                                sub_maf,
                                Some(rel_indices_scratch.as_slice()),
                                0,
                                geno_slice,
                                sy_slice,
                                ss_slice,
                                miss_slice,
                            )
                        } else {
                            let need = n_block.saturating_mul(bps);
                            if packed_scratch.len() < need {
                                packed_scratch.resize(need, 0);
                            }
                            reader
                                .read_source_rows_sparse(block_src, &mut packed_scratch[..need])?;
                            run_decode(
                                &packed_scratch[..need],
                                bps,
                                sub_flip,
                                sub_maf,
                                None,
                                0,
                                geno_slice,
                                sy_slice,
                                ss_slice,
                                miss_slice,
                            )
                        }
                    }
                } else {
                    let need = n_block.saturating_mul(bps);
                    if packed_scratch.len() < need {
                        packed_scratch.resize(need, 0);
                    }
                    let got = reader.read_source_block(
                        row_start,
                        n_block,
                        &mut packed_scratch[..need],
                    )?;
                    if got != n_block {
                        return Err(format!(
                            "FarmCPU stream read truncated: requested {n_block} rows at {row_start}, got {got}"
                        ));
                    }
                    run_decode(
                        &packed_scratch[..need],
                        bps,
                        sub_flip,
                        sub_maf,
                        None,
                        0,
                        geno_slice,
                        sy_slice,
                        ss_slice,
                        miss_slice,
                    )
                }
            }
        }
    }
}

const FARMCPU_GPU_SLAB_ROWS: usize = 65_536;
const FARMCPU_GPU_PRELOAD_ROWS: usize = 16_384;

#[inline]
fn farmcpu_gpu_resident_enabled() -> bool {
    match std::env::var("JX_BED2BIT_GPU_RESIDENT") {
        Ok(raw) => !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

#[derive(Clone, Debug, Default)]
struct FarmcpuGpuTelemetry {
    backend: Option<String>,
    preload_secs: f64,
    resident_ok: u64,
    stream_ok: u64,
    cpu_fallback: u64,
    gpu_secs: f64,
    stats_secs: f64,
    boundary_rows: u64,
}

struct FarmcpuGpuResidentCache {
    ctx: std::sync::Arc<crate::bed2bit_gpu::Bed2BitGpuContext>,
    mat: Option<crate::bed2bit_gpu::Bed2BitPackedMatrix>,
    ss_centered_f64: Vec<f64>,
    miss_count: Vec<u32>,
    n_samples: usize,
    sample_identity: bool,
    bytes_per_snp: usize,
    n_active: usize,
    impute_major: bool,
    count_plan: Option<crate::bed2bit_gpu::Bit2SubsetCountPlan>,
}

struct FarmcpuGpuStreamSlot {
    row_start: usize,
    n_block: usize,
    packed: Vec<u8>,
    lut4: Vec<f32>,
    ss_centered_f64: Vec<f64>,
    miss_count: Vec<u32>,
}

impl FarmcpuGpuStreamSlot {
    fn new(max_rows: usize, bytes_per_snp: usize) -> Self {
        Self {
            row_start: 0,
            n_block: 0,
            packed: vec![0u8; max_rows.saturating_mul(bytes_per_snp)],
            lut4: vec![0.0_f32; max_rows.saturating_mul(4)],
            ss_centered_f64: vec![0.0_f64; max_rows],
            miss_count: vec![0u32; max_rows],
        }
    }
}

fn plan_farmcpu_gpu_stream_rows(
    ctx: &crate::bed2bit_gpu::Bed2BitGpuContext,
    bytes_per_snp: usize,
    n_samples: usize,
    rhs_cols: usize,
    m: usize,
) -> Option<usize> {
    let rhs_bytes = (n_samples as u64)
        .saturating_mul(rhs_cols.max(1) as u64)
        .saturating_mul(4);
    // Ascend gemm_fwd additionally allocates an unpacked FP32 device panel (~128 MiB)
    // plus aclnn/Cube operator workspace inside ascend_bridge.cpp.
    let fixed_scratch: u64 = if ctx.backend_tag() == "ascend" {
        256 * 1024 * 1024
    } else {
        64 * 1024 * 1024
    };
    let reserved_bytes = rhs_bytes.saturating_add(fixed_scratch);
    let bytes_per_row = (bytes_per_snp as u64)
        .saturating_add(16)
        .saturating_add((rhs_cols.max(1) as u64).saturating_mul(4));
    ctx.plan_double_buffer_chunk_rows(
        reserved_bytes,
        bytes_per_row,
        256 * 1024 * 1024,
        1024,
        FARMCPU_GPU_SLAB_ROWS,
        m,
    )
}

#[allow(clippy::too_many_arguments)]
fn fill_farmcpu_gpu_stream_slot(
    slot: &mut FarmcpuGpuStreamSlot,
    packed_source: &FarmcpuPackedSource<'_>,
    scan_reader: &mut Option<PackedBedSourceReader>,
    read_scratch: &mut Vec<u8>,
    bytes_per_snp: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_indices: Option<&[usize]>,
    row_start: usize,
    n_block: usize,
    n_active: usize,
    count_plan: &crate::bed2bit_gpu::Bit2SubsetCountPlan,
    impute_major: bool,
    pool: Option<&std::sync::Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    slot.row_start = row_start;
    slot.n_block = n_block;
    if n_block == 0 {
        return Ok(());
    }
    let row_end = row_start + n_block;
    let need_compact = n_block.saturating_mul(bytes_per_snp);
    if slot.packed.len() < need_compact {
        slot.packed.resize(need_compact, 0);
    }
    if slot.lut4.len() < n_block.saturating_mul(4) {
        slot.lut4.resize(n_block.saturating_mul(4), 0.0);
    }
    if slot.ss_centered_f64.len() < n_block {
        slot.ss_centered_f64.resize(n_block, 0.0);
    }
    if slot.miss_count.len() < n_block {
        slot.miss_count.resize(n_block, 0);
    }

    match packed_source {
        FarmcpuPackedSource::Slice { packed_flat, .. } => {
            if let Some(ridx) = row_indices {
                let block_src = &ridx[row_start..row_end];
                let first = block_src[0];
                let is_contig = block_src.iter().enumerate().all(|(i, &r)| r == first + i);
                if is_contig {
                    let off = first.saturating_mul(bytes_per_snp);
                    slot.packed[..need_compact]
                        .copy_from_slice(&packed_flat[off..off + need_compact]);
                } else {
                    for (local_i, &src_row) in block_src.iter().enumerate() {
                        let src_off = src_row.saturating_mul(bytes_per_snp);
                        let dst_off = local_i.saturating_mul(bytes_per_snp);
                        slot.packed[dst_off..dst_off + bytes_per_snp]
                            .copy_from_slice(&packed_flat[src_off..src_off + bytes_per_snp]);
                    }
                }
            } else {
                let off = row_start.saturating_mul(bytes_per_snp);
                slot.packed[..need_compact].copy_from_slice(&packed_flat[off..off + need_compact]);
            }
        }
        FarmcpuPackedSource::Stream { .. } => {
            let reader = scan_reader
                .as_mut()
                .ok_or_else(|| "missing FarmCPU stream reader".to_string())?;
            if let Some(ridx) = row_indices {
                let block_src = &ridx[row_start..row_end];
                let first = block_src[0];
                let is_contig = block_src.iter().enumerate().all(|(i, &r)| r == first + i);
                if is_contig {
                    let got = reader.read_source_block(
                        first,
                        n_block,
                        &mut slot.packed[..need_compact],
                    )?;
                    if got != n_block {
                        return Err(format!(
                            "FarmCPU GPU stream short read: expected {n_block}, got {got}"
                        ));
                    }
                } else {
                    let is_sorted = block_src.windows(2).all(|w| w[0] <= w[1]);
                    let span = if is_sorted {
                        block_src[n_block - 1]
                            .saturating_sub(first)
                            .saturating_add(1)
                    } else {
                        usize::MAX
                    };
                    if is_sorted && span <= n_block.saturating_mul(4).max(4096) && span <= 65_536 {
                        let need_span = span.saturating_mul(bytes_per_snp);
                        if read_scratch.len() < need_span {
                            read_scratch.resize(need_span, 0);
                        }
                        let got = reader.read_source_block(
                            first,
                            span,
                            &mut read_scratch[..need_span],
                        )?;
                        if got != span {
                            return Err(format!(
                                "FarmCPU GPU stream short span read: expected {span}, got {got}"
                            ));
                        }
                        for (local_i, &src_row) in block_src.iter().enumerate() {
                            let rel = src_row - first;
                            let src_off = rel.saturating_mul(bytes_per_snp);
                            let dst_off = local_i.saturating_mul(bytes_per_snp);
                            slot.packed[dst_off..dst_off + bytes_per_snp]
                                .copy_from_slice(&read_scratch[src_off..src_off + bytes_per_snp]);
                        }
                    } else {
                        reader
                            .read_source_rows_sparse(block_src, &mut slot.packed[..need_compact])?;
                    }
                }
            } else {
                let got = reader.read_source_block(
                    row_start,
                    n_block,
                    &mut slot.packed[..need_compact],
                )?;
                if got != n_block {
                    return Err(format!(
                        "FarmCPU GPU stream short read: expected {n_block}, got {got}"
                    ));
                }
            }
        }
    }

    let n_u64 = n_active as u64;
    let inv_n = 1.0_f64 / (n_active as f64);
    let block_packed = &slot.packed[..need_compact];
    let ss_slice = &mut slot.ss_centered_f64[..n_block];
    let miss_slice = &mut slot.miss_count[..n_block];
    let lut_slice = &mut slot.lut4[..n_block.saturating_mul(4)];
    let flip_slice = &row_flip[row_start..row_end];
    let maf_slice = &row_maf[row_start..row_end];
    let mut fill_stats = || {
        ss_slice
            .par_iter_mut()
            .zip(miss_slice.par_iter_mut())
            .zip(lut_slice.par_chunks_mut(4))
            .enumerate()
            .for_each(|(local_i, ((ss_dst, miss_dst), lut_dst))| {
                let row = &block_packed[local_i * bytes_per_snp..(local_i + 1) * bytes_per_snp];
                let (c0, c2, c3) = count_plan.count_c023(row);
                let c1 = n_u64.saturating_sub(c0 + c2 + c3);
                let mean_g = (2.0_f64 * maf_slice[local_i] as f64).clamp(0.0_f64, 2.0_f64);
                let missing_g = additive_missing_impute_value(mean_g, impute_major);
                let (v0, v3) = if flip_slice[local_i] {
                    (2.0_f64, 0.0_f64)
                } else {
                    (0.0_f64, 2.0_f64)
                };
                let v1 = missing_g;
                let v2 = 1.0_f64;
                let g_bar =
                    ((c0 as f64) * v0 + (c1 as f64) * v1 + (c2 as f64) * v2 + (c3 as f64) * v3)
                        * inv_n;
                let d0 = v0 - g_bar;
                let d1 = v1 - g_bar;
                let d2 = v2 - g_bar;
                let d3 = v3 - g_bar;
                lut_dst[0] = d0 as f32;
                lut_dst[1] = d1 as f32;
                lut_dst[2] = d2 as f32;
                lut_dst[3] = d3 as f32;
                *ss_dst = (c0 as f64) * (d0 * d0)
                    + (c1 as f64) * (d1 * d1)
                    + (c2 as f64) * (d2 * d2)
                    + (c3 as f64) * (d3 * d3);
                *miss_dst = c1.min(u32::MAX as u64) as u32;
            });
    };
    if let Some(p) = pool {
        p.install(fill_stats);
    } else {
        fill_stats();
    }
    Ok(())
}

struct FarmcpuGpuOrthoRhs {
    rhs_sub_f32: Vec<f32>,
    rhs_cols: usize,
    r_rest: usize,
    y_scale: f64,
    bg_rss: f64,
    y_resid: Vec<f64>,
    m_qtn: Vec<f64>, // row-major (r_rest, k_qtn), empty when k_qtn == 0
}

#[allow(clippy::too_many_arguments)]
fn build_farmcpu_gpu_ortho_rhs(
    y: &[f64],
    x_flat: &[f64],
    ixx_flat: &[f64],
    bg_beta: &[f64],
    n: usize,
    q0: usize,
    q_base: usize,
    rank_x: usize,
) -> Result<FarmcpuGpuOrthoRhs, String> {
    if n == 0 || q0 == 0 || rank_x == 0 || q_base > q0 {
        return Err("invalid FarmCPU GPU ortho RHS dimensions".to_string());
    }
    if rank_x != q0 {
        return Err(format!(
            "FarmCPU GPU ortho RHS requires full-rank background X: rank={rank_x}, q0={q0}"
        ));
    }
    if y.len() != n || x_flat.len() != n * q0 || ixx_flat.len() != q0 * q0 || bg_beta.len() != q0 {
        return Err("FarmCPU GPU ortho RHS slice length mismatch".to_string());
    }
    let has_unit_intercept = (0..n).all(|i| (x_flat[i * q0] - 1.0_f64).abs() <= 1e-12);
    if !has_unit_intercept {
        return Err("FarmCPU GPU ortho RHS requires unit intercept in column 0".to_string());
    }

    let inv_sqrt_n = 1.0_f64 / (n as f64).sqrt();
    let mut q_rest: Vec<Vec<f64>> = Vec::with_capacity(rank_x.saturating_sub(1));
    for j in 1..q0 {
        let mut v = vec![0.0_f64; n];
        let mut norm0_sq = 0.0_f64;
        for i in 0..n {
            let xv = x_flat[i * q0 + j];
            if !xv.is_finite() {
                return Err("FarmCPU GPU RHS contains non-finite X".to_string());
            }
            v[i] = xv;
            norm0_sq += xv * xv;
        }
        let norm0 = norm0_sq.sqrt();
        if !norm0.is_finite() || norm0 <= 1e-12 {
            continue;
        }
        for _pass in 0..2 {
            let proj0 = v.iter().sum::<f64>() * inv_sqrt_n;
            let shift0 = proj0 * inv_sqrt_n;
            for x in &mut v {
                *x -= shift0;
            }
            for q_col in &q_rest {
                let proj = dot(&v, q_col);
                for (x, &qv) in v.iter_mut().zip(q_col.iter()) {
                    *x -= proj * qv;
                }
            }
        }
        let norm = dot(&v, &v).sqrt();
        if norm.is_finite() && norm > 1e-10 * norm0.max(1.0) {
            let inv_norm = 1.0_f64 / norm;
            for x in &mut v {
                *x *= inv_norm;
            }
            q_rest.push(v);
        }
    }
    let r_rest = q_rest.len();
    if r_rest + 1 != rank_x {
        return Err(format!(
            "FarmCPU GPU ortho basis rank mismatch: basis={}, rank_x={}",
            r_rest + 1,
            rank_x
        ));
    }

    let mut y_resid = vec![0.0_f64; n];
    let mut bg_rss = 0.0_f64;
    for i in 0..n {
        let yi = y[i];
        if !yi.is_finite() {
            return Err("FarmCPU GPU RHS contains non-finite y".to_string());
        }
        let xrow = &x_flat[i * q0..(i + 1) * q0];
        let r = yi - dot(xrow, bg_beta);
        if !r.is_finite() {
            return Err("FarmCPU GPU RHS contains non-finite residual".to_string());
        }
        y_resid[i] = r;
        bg_rss += r * r;
    }
    if !bg_rss.is_finite() {
        return Err("FarmCPU GPU RHS produced non-finite bg_rss".to_string());
    }
    let y_scale = if bg_rss > 0.0 { bg_rss.sqrt() } else { 0.0_f64 };
    let inv_y_scale = if y_scale > 0.0 {
        1.0_f64 / y_scale
    } else {
        0.0_f64
    };

    let rhs_cols = 1usize.saturating_add(r_rest);
    let mut rhs_sub_f32 = vec![0.0_f32; n.saturating_mul(rhs_cols)];
    for i in 0..n {
        let dst = &mut rhs_sub_f32[i * rhs_cols..(i + 1) * rhs_cols];
        dst[0] = (y_resid[i] * inv_y_scale) as f32;
        for c in 0..r_rest {
            dst[1 + c] = q_rest[c][i] as f32;
        }
    }

    let k_qtn = q0.saturating_sub(q_base);
    let mut m_qtn = Vec::new();
    if k_qtn > 0 {
        if r_rest > 0 {
            let mut qt_x = vec![0.0_f64; r_rest.saturating_mul(q0)];
            for c in 0..r_rest {
                let q_col = &q_rest[c];
                let dst = &mut qt_x[c * q0..(c + 1) * q0];
                for i in 0..n {
                    let qv = q_col[i];
                    let xrow = &x_flat[i * q0..(i + 1) * q0];
                    for j in 0..q0 {
                        dst[j] += qv * xrow[j];
                    }
                }
            }
            m_qtn.resize(r_rest.saturating_mul(k_qtn), 0.0_f64);
            for c in 0..r_rest {
                let qx_row = &qt_x[c * q0..(c + 1) * q0];
                let dst = &mut m_qtn[c * k_qtn..(c + 1) * k_qtn];
                for slot in 0..k_qtn {
                    let col = q_base + slot;
                    let mut acc = 0.0_f64;
                    for j in 0..q0 {
                        acc += qx_row[j] * ixx_flat[j * q0 + col];
                    }
                    dst[slot] = acc;
                }
            }
        }
    }

    Ok(FarmcpuGpuOrthoRhs {
        rhs_sub_f32,
        rhs_cols,
        r_rest,
        y_scale,
        bg_rss,
        y_resid,
        m_qtn,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_farmcpu_gpu_resident_cache(
    ctx: Arc<crate::bed2bit_gpu::Bed2BitGpuContext>,
    packed_source: &FarmcpuPackedSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    pool: Option<&std::sync::Arc<rayon::ThreadPool>>,
    telemetry: &mut FarmcpuGpuTelemetry,
) -> Result<Option<FarmcpuGpuResidentCache>, String> {
    let m = row_flip.len();
    let n = sample_idx.len();
    if m == 0 || n == 0 || n_samples == 0 {
        return Ok(None);
    }
    let bytes_per_snp = (n_samples + 3) / 4;
    if bytes_per_snp == 0 || packed_source.bytes_per_snp() != bytes_per_snp {
        return Ok(None);
    }
    let Some(count_plan) = crate::bed2bit_gpu::Bit2SubsetCountPlan::new(bytes_per_snp, sample_idx) else {
        return Ok(None);
    };
    let sample_identity = is_identity_indices(sample_idx, n_samples);
    let impute_major = farmcpu_raw_major_impute_enabled();
    let force_stream = env_truthy("JX_FARMCPU_GPU_STREAM");
    if ctx.backend_tag().eq_ignore_ascii_case("metal")
        && farmcpu_gpu_resident_enabled()
        && !force_stream
    {
        if let Some(res_bed) = packed_source
            .resident_packed_bed()
            .filter(|rb| rb.packed_bed_page_aligned().is_some())
        {
            let fail_nocopy = |reason: String| -> Result<Option<FarmcpuGpuResidentCache>, String> {
                let msg = format!(
                    "[FarmCPU Metal -pg zero-copy] failed (no copy fallback): {reason} (m={m}, n_samples={n_samples}, bytes_per_snp={bytes_per_snp}, resident_n_snps={}, resident_bytes_per_snp={})",
                    res_bed.n_snps, res_bed.bytes_per_snp
                );
                crate::bed2bit_gpu::emit_native_notice("warning", &format!("{msg}"));
                Err(msg)
            };
            if !res_bed.is_active() {
                return fail_nocopy("resident packed BED is no longer active".to_string());
            }
            if res_bed.bytes_per_snp != bytes_per_snp {
                return fail_nocopy(format!(
                    "bytes_per_snp mismatch (resident={} expected={bytes_per_snp})",
                    res_bed.bytes_per_snp
                ));
            }
            let (packed_ptr, packed_aligned_bytes) = match res_bed.packed_bed_page_aligned() {
                Some(pair) => pair,
                None => {
                    return fail_nocopy(
                        "resident packed BED is not page-aligned or unavailable".to_string(),
                    );
                }
            };
            let packed_ref = match res_bed.packed_bed_bytes() {
                Some(bytes) => bytes,
                None => {
                    return fail_nocopy("resident packed BED bytes slice is unavailable".to_string());
                }
            };
            let row_indices_u32: Option<Vec<u32>> = if let Some(ridx) = row_indices {
                if ridx.len() < m {
                    return fail_nocopy(format!(
                        "row_indices length {} < m {m}",
                        ridx.len()
                    ));
                }
                let ridx = &ridx[..m];
                if m <= res_bed.n_snps && ridx.iter().enumerate().all(|(i, &r)| r == i) {
                    None
                } else {
                    let mut mapped = Vec::with_capacity(m);
                    for &r in ridx {
                        if r >= res_bed.n_snps {
                            return fail_nocopy(format!(
                                "row index {r} out of range for resident n_snps={}",
                                res_bed.n_snps
                            ));
                        }
                        let r_u32 = match u32::try_from(r) {
                            Ok(v) => v,
                            Err(_) => {
                                return fail_nocopy(format!(
                                    "row index {r} exceeds u32::MAX"
                                ));
                            }
                        };
                        mapped.push(r_u32);
                    }
                    Some(mapped)
                }
            } else if m <= res_bed.n_snps {
                None
            } else {
                return fail_nocopy(format!(
                    "m {m} exceeds resident n_snps {}",
                    res_bed.n_snps
                ));
            };
            let extra_bytes = (m as u64)
                .saturating_mul(16)
                .saturating_add(
                    row_indices_u32
                        .as_ref()
                        .map_or(0, |v| (v.len() as u64).saturating_mul(4)),
                )
                .saturating_add((m as u64).saturating_mul(12))
                .saturating_add(256 * 1024 * 1024);
            if !ctx.can_hold_peak_bytes(extra_bytes) {
                return fail_nocopy(format!(
                    "GPU peak memory budget check failed: extra_bytes={extra_bytes} packed_aligned_bytes={packed_aligned_bytes}"
                ));
            }
            let preload_t0 = Instant::now();
            let mut lut4 = vec![0.0_f32; m.saturating_mul(4)];
            let mut ss_centered_f64 = vec![0.0_f64; m];
            let mut miss_count = vec![0u32; m];
            let n_u64 = n as u64;
            let inv_n = 1.0_f64 / (n as f64);
            let mut fill_stats = || {
                ss_centered_f64
                    .par_iter_mut()
                    .zip(miss_count.par_iter_mut())
                    .zip(lut4.par_chunks_mut(4))
                    .enumerate()
                    .for_each(|(idx, ((ss_dst, miss_dst), lut_dst))| {
                        let src_row = row_indices.map_or(idx, |v| v[idx]);
                        let row_off = src_row * bytes_per_snp;
                        let row = &packed_ref[row_off..row_off + bytes_per_snp];
                        let (c0, c2, c3) = count_plan.count_c023(row);
                        let c1 = n_u64.saturating_sub(c0 + c2 + c3);
                        let mean_g = (2.0_f64 * row_maf[idx] as f64).clamp(0.0_f64, 2.0_f64);
                        let missing_g = additive_missing_impute_value(mean_g, impute_major);
                        let (v0, v3) = if row_flip[idx] {
                            (2.0_f64, 0.0_f64)
                        } else {
                            (0.0_f64, 2.0_f64)
                        };
                        let v1 = missing_g;
                        let v2 = 1.0_f64;
                        let g_bar = ((c0 as f64) * v0
                            + (c1 as f64) * v1
                            + (c2 as f64) * v2
                            + (c3 as f64) * v3)
                            * inv_n;
                        let d0 = v0 - g_bar;
                        let d1 = v1 - g_bar;
                        let d2 = v2 - g_bar;
                        let d3 = v3 - g_bar;
                        lut_dst[0] = d0 as f32;
                        lut_dst[1] = d1 as f32;
                        lut_dst[2] = d2 as f32;
                        lut_dst[3] = d3 as f32;
                        *ss_dst = (c0 as f64) * (d0 * d0)
                            + (c1 as f64) * (d1 * d1)
                            + (c2 as f64) * (d2 * d2)
                            + (c3 as f64) * (d3 * d3);
                        *miss_dst = c1.min(u32::MAX as u64) as u32;
                    });
            };
            if let Some(p) = pool {
                p.install(fill_stats);
            } else {
                fill_stats();
            }
            let mat = match ctx.create_packed_matrix_nocopy(
                Arc::clone(&res_bed) as Arc<dyn std::any::Any + Send + Sync>,
                packed_ptr,
                packed_aligned_bytes,
                bytes_per_snp,
                row_indices_u32.as_deref(),
                Some(&lut4),
                m,
                n_samples,
            ) {
                Ok(mat) => mat,
                Err(err) => {
                    return fail_nocopy(format!(
                        "create_packed_matrix_nocopy error (packed_aligned_bytes={packed_aligned_bytes}, has_row_indices={}): {err}",
                        row_indices_u32.is_some()
                    ));
                }
            };
            telemetry.backend = Some(format!("{}:resident_nocopy", ctx.backend_tag()));
            telemetry.preload_secs = preload_t0.elapsed().as_secs_f64();
            return Ok(Some(FarmcpuGpuResidentCache {
                ctx,
                mat: Some(mat),
                ss_centered_f64,
                miss_count,
                n_samples,
                sample_identity,
                bytes_per_snp,
                n_active: n,
                impute_major,
                count_plan: Some(count_plan),
            }));
        }
    }
    let packed_bytes = m.checked_mul(bytes_per_snp);
    let try_resident = farmcpu_gpu_resident_enabled()
        && !force_stream
        && packed_bytes
            .map(|pb| ctx.can_hold_resident(pb, m))
            .unwrap_or(false);

    if try_resident {
        let preload_t0 = Instant::now();
        if let Ok(mut mat) = ctx.create_packed_matrix_streaming(bytes_per_snp, &[], m, n_samples) {
            let mut ss_centered_f64 = vec![0.0_f64; m];
            let mut miss_count = vec![0u32; m];
            let mut slot =
                FarmcpuGpuStreamSlot::new(FARMCPU_GPU_PRELOAD_ROWS.min(m), bytes_per_snp);
            let mut scan_reader = packed_source.open_scan_reader().ok().flatten();
            let mut read_scratch = Vec::<u8>::new();
            let mut preload_ok = true;

            let mut row_start = 0usize;
            while row_start < m {
                let row_end = (row_start + FARMCPU_GPU_PRELOAD_ROWS).min(m);
                let n_block = row_end - row_start;
                if fill_farmcpu_gpu_stream_slot(
                    &mut slot,
                    packed_source,
                    &mut scan_reader,
                    &mut read_scratch,
                    bytes_per_snp,
                    row_flip,
                    row_maf,
                    row_indices,
                    row_start,
                    n_block,
                    n,
                    &count_plan,
                    impute_major,
                    pool,
                )
                .is_err()
                {
                    preload_ok = false;
                    break;
                }
                let need_compact = n_block.saturating_mul(bytes_per_snp);
                if mat
                    .write_rows(row_start, n_block, &slot.packed[..need_compact])
                    .is_err()
                    || mat
                        .write_luts(row_start, n_block, &slot.lut4[..n_block.saturating_mul(4)])
                        .is_err()
                {
                    preload_ok = false;
                    break;
                }
                ss_centered_f64[row_start..row_end]
                    .copy_from_slice(&slot.ss_centered_f64[..n_block]);
                miss_count[row_start..row_end].copy_from_slice(&slot.miss_count[..n_block]);
                row_start = row_end;
            }
            if preload_ok {
                telemetry.backend = Some(format!("{}:resident", ctx.backend_tag()));
                telemetry.preload_secs = preload_t0.elapsed().as_secs_f64();
                return Ok(Some(FarmcpuGpuResidentCache {
                    ctx,
                    mat: Some(mat),
                    ss_centered_f64,
                    miss_count,
                    n_samples,
                    sample_identity,
                    bytes_per_snp,
                    n_active: n,
                    impute_major,
                    count_plan: Some(count_plan),
                }));
            }
        }
    }

    // Verify 80% GPU budget can accommodate at least the minimum 2-slot streaming chunk.
    if plan_farmcpu_gpu_stream_rows(&ctx, bytes_per_snp, n_samples, 8, m).is_none() {
        return Ok(None);
    }
    telemetry.backend = Some(format!("{}:stream", ctx.backend_tag()));
    telemetry.preload_secs = 0.0;
    Ok(Some(FarmcpuGpuResidentCache {
        ctx,
        mat: None,
        ss_centered_f64: Vec::new(),
        miss_count: Vec::new(),
        n_samples,
        sample_identity,
        bytes_per_snp,
        n_active: n,
        impute_major,
        count_plan: Some(count_plan),
    }))
}

#[allow(clippy::too_many_arguments)]
struct FarmcpuStage1Prior {
    abs_t: Vec<f64>,
    t_evaluator: PreparedStudentT,
    // Legacy farmcpu_fix_zero_pvalues mapped infinite QTN t^2 sentinels (p = 0.0)
    // to (min_nonzero_p * 0.01).clamp(f64::MIN_POSITIVE, 1.0). Stored separately
    // (empty in normal runs) so those QTN indices preserve exact legacy p-values.
    zero_qtn_p: Option<(HashSet<usize>, f64)>,
}

impl FarmcpuStage1Prior {
    #[inline]
    fn p_value(&self, idx: usize) -> f64 {
        if let Some((ref zero_set, repl_p)) = self.zero_qtn_p {
            if zero_set.contains(&idx) {
                return repl_p;
            }
        }
        let t = self.abs_t.get(idx).copied().unwrap_or(0.0_f64);
        let p = self.t_evaluator.p_two_sided(t);
        if p.is_finite() {
            p.clamp(f64::MIN_POSITIVE, 1.0)
        } else {
            1.0_f64
        }
    }

    fn min_p_value(&self) -> f64 {
        if let Some((_, repl_p)) = self.zero_qtn_p {
            if repl_p.is_finite() {
                return repl_p;
            }
        }
        let mut max_t = -1.0_f64;
        for &t in &self.abs_t {
            if !t.is_nan() && t > max_t {
                max_t = t;
            }
        }
        if max_t < 0.0 {
            return f64::INFINITY;
        }
        let eval_p = |t: f64| -> f64 {
            let p = self.t_evaluator.p_two_sided(t);
            if p.is_finite() {
                p.clamp(f64::MIN_POSITIVE, 1.0)
            } else {
                1.0_f64
            }
        };
        let mut best_p = eval_p(max_t);
        if max_t.is_finite() {
            let near_lo = (max_t - self.t_evaluator.near_tie_tol(max_t)).max(0.0);
            for &t in &self.abs_t {
                if t >= near_lo && t < max_t {
                    let p = eval_p(t);
                    if p.total_cmp(&best_p).is_lt() {
                        best_p = p;
                    }
                }
            }
        }
        best_p
    }

    fn count_below_p(&self, p_threshold: f64) -> usize {
        if !p_threshold.is_finite() || p_threshold <= 0.0 {
            return 0;
        }
        if p_threshold <= f64::MIN_POSITIVE {
            return match self.zero_qtn_p {
                Some((ref zero_set, repl_p)) if repl_p.is_finite() && repl_p < p_threshold => {
                    zero_set.len()
                }
                _ => 0,
            };
        }
        if p_threshold > 1.0 {
            return self.abs_t.len();
        }
        let Some(t_crit) = self.t_evaluator.critical_abs_t_for_p(p_threshold) else {
            return (0..self.abs_t.len())
                .filter(|&idx| {
                    let p = self.p_value(idx);
                    p.is_finite() && p < p_threshold
                })
                .count();
        };
        let guard = self.t_evaluator.near_tie_tol(t_crit) + 1e-12;
        let lo_guard = (t_crit - guard).max(0.0);
        let hi_guard = t_crit + guard;
        let mut count = self
            .abs_t
            .iter()
            .filter(|&&t| {
                if t.is_finite() && t > hi_guard {
                    true
                } else if t >= lo_guard {
                    let p = self.t_evaluator.p_two_sided(t);
                    p.is_finite() && p < p_threshold
                } else {
                    false
                }
            })
            .count();
        if let Some((ref zero_set, repl_p)) = self.zero_qtn_p {
            if !(repl_p.is_finite() && repl_p < p_threshold) {
                count = count.saturating_sub(zero_set.len());
            }
        }
        count
    }
}

fn farmcpu_raw_prior_from_model(
    y: &[f64],
    x_qtn: &[f64],
    ixx: &[f64],
    qtn_estimable: &[bool],
    rank_x: usize,
    packed_source: &FarmcpuPackedSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    q_base: usize,
    qtn_idx: &[usize],
    threads: usize,
    gpu_cache: Option<&FarmcpuGpuResidentCache>,
    gpu_telemetry: Option<&mut FarmcpuGpuTelemetry>,
) -> Result<FarmcpuStage1Prior, String> {
    if qtn_estimable.len() != qtn_idx.len() {
        return Err("FarmCPU QTN estimability length mismatch".to_string());
    }
    let (mut prior_abs_t, qtn_max_t2, t_evaluator) = scan_packed_full_matrix_reduced_abs_t(
        y,
        x_qtn,
        ixx,
        packed_source,
        n_samples,
        row_flip,
        row_maf,
        row_indices,
        sample_idx,
        q_base,
        rank_x,
        threads,
        gpu_cache,
        gpu_telemetry,
    )?;
    let mut zero_qtn_set: HashSet<usize> = HashSet::new();
    for (j, &idx) in qtn_idx.iter().enumerate() {
        if qtn_estimable[j] && idx < prior_abs_t.len() {
            let q_t2 = qtn_max_t2.get(j).copied().unwrap_or(-1.0_f64);
            if !q_t2.is_nan() && q_t2 >= 0.0 {
                if q_t2.is_infinite() {
                    prior_abs_t[idx] = f64::INFINITY;
                    zero_qtn_set.insert(idx);
                } else {
                    prior_abs_t[idx] = q_t2.sqrt();
                }
            } else {
                prior_abs_t[idx] = 0.0_f64;
            }
        }
    }
    let zero_qtn_p = if zero_qtn_set.is_empty() {
        None
    } else {
        let mut min_nonzero: Option<f64> = None;
        for (i, &t) in prior_abs_t.iter().enumerate() {
            if zero_qtn_set.contains(&i) || t.is_nan() {
                continue;
            }
            let p = t_evaluator.p_two_sided(t);
            let p = if p.is_finite() {
                p.clamp(f64::MIN_POSITIVE, 1.0)
            } else {
                1.0_f64
            };
            if p > 0.0 {
                min_nonzero = Some(match min_nonzero {
                    Some(cur) if cur.total_cmp(&p).is_le() => cur,
                    _ => p,
                });
            }
        }
        let repl_p = if let Some(base) = min_nonzero {
            (base * 0.01_f64).clamp(f64::MIN_POSITIVE, 1.0_f64)
        } else {
            0.0_f64
        };
        Some((zero_qtn_set, repl_p))
    };
    Ok(FarmcpuStage1Prior {
        abs_t: prior_abs_t,
        t_evaluator,
        zero_qtn_p,
    })
}

fn farmcpu_exact_reml_log10_bounds_from_legacy_delta(
    delta_exp_start: f64,
    delta_exp_end: f64,
) -> (f64, f64) {
    let mut low = delta_exp_start.min(delta_exp_end) / LN_10;
    let mut high = delta_exp_start.max(delta_exp_end) / LN_10;
    if !low.is_finite() || !high.is_finite() {
        low = -6.0;
        high = 6.0;
    }
    if low == high {
        low -= 1.0;
        high += 1.0;
    }
    (low, high)
}

#[inline]
fn farmcpu_exact_reml_cost_from_spectrum(
    lambda: f64,
    eigvals: &[f64],
    y_proj: &[f64],
    y_resid_ss: f64,
    n_eff: usize,
) -> f64 {
    if !(lambda.is_finite() && lambda > 0.0) {
        return f64::INFINITY;
    }
    let r = eigvals.len();
    if r != y_proj.len() || n_eff == 0 || n_eff < r {
        return f64::INFINITY;
    }
    let mut quad = 0.0_f64;
    let mut log_det = 0.0_f64;
    let mut y_proj_ss = 0.0_f64;
    for k in 0..r {
        let s = eigvals[k];
        let yk = y_proj[k];
        if !(s.is_finite() && s >= 0.0 && yk.is_finite()) {
            return f64::INFINITY;
        }
        let vk = s + lambda;
        if !(vk.is_finite() && vk > 0.0) {
            return f64::INFINITY;
        }
        quad += (yk * yk) / vk;
        log_det += vk.ln();
        y_proj_ss += yk * yk;
    }
    let null_df = n_eff.saturating_sub(r);
    let null_ss = (y_resid_ss - y_proj_ss).max(0.0_f64);
    if null_df > 0 {
        quad += null_ss / lambda;
        log_det += (null_df as f64) * lambda.ln();
    }
    if !(quad.is_finite() && quad > 0.0 && log_det.is_finite()) {
        return f64::INFINITY;
    }
    0.5_f64 * ((n_eff as f64) * quad.ln() + log_det)
}

fn prepare_farmcpu_exact_rem(
    y: &[f64],
    x: &[f64],
    n: usize,
    p: usize,
) -> Result<FarmcpuExactRemPrepared, String> {
    if n == 0 || p == 0 {
        return Err("invalid shape in ll score: empty y/X".to_string());
    }
    if y.len() != n {
        return Err("invalid y length in ll score".to_string());
    }
    if x.len() != n * p {
        return Err("invalid X length in ll score".to_string());
    }
    // Center y before forming X^T y whenever column 0 is a unit intercept so
    // large constant offsets (e.g. y + 1e8) do not contaminate the OLS projection.
    let has_unit_intercept = (0..n).all(|i| (x[i * p] - 1.0_f64).abs() <= 1e-12);
    let y_mean = if has_unit_intercept {
        y.iter().sum::<f64>() / (n as f64)
    } else {
        0.0_f64
    };
    let mut xtx = vec![0.0_f64; p * p];
    let mut xty = vec![0.0_f64; p];
    for i in 0..n {
        let yi = y[i] - y_mean;
        let row = &x[i * p..(i + 1) * p];
        for a in 0..p {
            let va = row[a];
            xty[a] += va * yi;
            for b in a..p {
                xtx[a * p + b] += va * row[b];
            }
        }
    }
    for a in 0..p {
        for b in 0..a {
            xtx[a * p + b] = xtx[b * p + a];
        }
    }
    let (ixx, rank_x) = pinv_xtx_with_rank(&xtx, p)?;
    if rank_x == 0 || rank_x >= n {
        return Err(format!(
            "invalid fixed-effect rank for exact FarmCPU REML: rank_x={rank_x}, n={n}"
        ));
    }
    let mut beta_y = vec![0.0_f64; p];
    matvec_into(&ixx, p, &xty, &mut beta_y);
    let mut y_resid = vec![0.0_f64; n];
    let mut xty_resid = vec![0.0_f64; p];
    let mut y_resid_ss = 0.0_f64;
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        let yr = (y[i] - y_mean) - dot(row, &beta_y);
        y_resid[i] = yr;
        y_resid_ss += yr * yr;
        for a in 0..p {
            xty_resid[a] += row[a] * yr;
        }
    }
    Ok(FarmcpuExactRemPrepared {
        n,
        p,
        rank_x,
        x_flat: x.to_vec(),
        ixx,
        xtx,
        xty_resid,
        y_resid,
        y_resid_ss,
    })
}

fn farmcpu_ll_score_from_sample_major_prepared(
    prepared: &FarmcpuExactRemPrepared,
    snp_pool_sample_major: &[f64],
    k: usize,
    delta_exp_start: f64,
    delta_exp_end: f64,
    reml_tol: f64,
    reml_max_iter: usize,
    eig_eps: f64,
) -> Result<f64, String> {
    if k == 0 {
        return Err("FarmCPU exact REML scorer received zero candidate markers".to_string());
    }
    if snp_pool_sample_major.len() != prepared.n * k {
        return Err("invalid snp_pool length in ll score".to_string());
    }
    if !(reml_tol.is_finite() && reml_tol > 0.0) {
        return Err("exact FarmCPU REML requires finite reml_tol > 0".to_string());
    }
    if reml_max_iter == 0 {
        return Err("exact FarmCPU REML requires reml_max_iter > 0".to_string());
    }
    let n_eff = prepared.n.saturating_sub(prepared.rank_x);
    if n_eff == 0 {
        return Err("exact FarmCPU REML has zero effective degrees of freedom".to_string());
    }

    let mut xtg = vec![0.0_f64; prepared.p * k];
    for i in 0..prepared.n {
        let x_row = &prepared.x_flat[i * prepared.p..(i + 1) * prepared.p];
        let g_row = &snp_pool_sample_major[i * k..(i + 1) * k];
        for a in 0..prepared.p {
            let xa = x_row[a];
            for j in 0..k {
                xtg[a * k + j] += xa * g_row[j];
            }
        }
    }

    let mut x_proj_g = vec![0.0_f64; prepared.p * k];
    for a in 0..prepared.p {
        let ixx_row = &prepared.ixx[a * prepared.p..(a + 1) * prepared.p];
        for j in 0..k {
            let mut acc = 0.0_f64;
            for b in 0..prepared.p {
                acc += ixx_row[b] * xtg[b * k + j];
            }
            x_proj_g[a * k + j] = acc;
        }
    }

    let mut g_resid = vec![0.0_f64; prepared.n * k];
    for i in 0..prepared.n {
        let x_row = &prepared.x_flat[i * prepared.p..(i + 1) * prepared.p];
        let g_row = &snp_pool_sample_major[i * k..(i + 1) * k];
        let out_row = &mut g_resid[i * k..(i + 1) * k];
        for j in 0..k {
            let mut fit = 0.0_f64;
            for a in 0..prepared.p {
                fit += x_row[a] * x_proj_g[a * k + j];
            }
            out_row[j] = g_row[j] - fit;
        }
    }

    let mut a_star = vec![0.0_f64; k * k];
    let mut z = vec![0.0_f64; k];
    for i in 0..prepared.n {
        let g_row = &g_resid[i * k..(i + 1) * k];
        let yr = prepared.y_resid[i];
        for a in 0..k {
            let ga = g_row[a];
            z[a] += ga * yr;
            for b in a..k {
                a_star[a * k + b] += ga * g_row[b];
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            a_star[a * k + b] = a_star[b * k + a];
        }
    }

    let (evals_all, evecs_all, _eig_backend) = symmetric_eigh_f64_row_major(&a_star, k)?;
    if evals_all.is_empty() {
        return Err("exact FarmCPU REML eigendecomposition returned empty spectrum".to_string());
    }
    let max_eval = evals_all.last().copied().unwrap_or(0.0_f64).max(0.0_f64);
    let tol = eig_eps
        .max(1e-12_f64)
        .max(f64::EPSILON * max_eval.max(1.0_f64) * (k.max(1) as f64));
    let mut keep_start = evals_all
        .iter()
        .position(|&v| v > tol)
        .ok_or_else(|| "exact FarmCPU REML found no positive spectrum".to_string())?;
    let rank_pos = k.saturating_sub(keep_start);
    if rank_pos > n_eff {
        keep_start = k.saturating_sub(n_eff);
    }
    let eigvals = &evals_all[keep_start..];
    let rank = eigvals.len();
    if rank == 0 || rank > n_eff {
        return Err(format!(
            "invalid exact FarmCPU REML rank after projection: rank={rank}, n_eff={n_eff}"
        ));
    }

    let mut coeff = vec![0.0_f64; rank];
    for comp in 0..rank {
        let eig_col = keep_start + comp;
        let mut acc = 0.0_f64;
        for row in 0..k {
            acc += evecs_all[row * k + eig_col] * z[row];
        }
        coeff[comp] = acc;
    }
    let mut y_proj = vec![0.0_f64; rank];
    for comp in 0..rank {
        y_proj[comp] = coeff[comp] / eigvals[comp].sqrt().max(1e-18_f64);
    }

    let (log10_low, log10_high) =
        farmcpu_exact_reml_log10_bounds_from_legacy_delta(delta_exp_start, delta_exp_end);
    let (best_log10, best_cost) = brent_minimize(
        |x0| {
            let lambda = 10.0_f64.powf(x0);
            farmcpu_exact_reml_cost_from_spectrum(
                lambda,
                eigvals,
                y_proj.as_slice(),
                prepared.y_resid_ss,
                n_eff,
            )
        },
        log10_low,
        log10_high,
        reml_tol,
        reml_max_iter,
    );
    let lambda_best = 10.0_f64.powf(best_log10);
    let final_cost = farmcpu_exact_reml_cost_from_spectrum(
        lambda_best,
        eigvals,
        y_proj.as_slice(),
        prepared.y_resid_ss,
        n_eff,
    );
    if !best_cost.is_finite() || !final_cost.is_finite() {
        return Err("exact FarmCPU REML failed to evaluate a finite optimum".to_string());
    }
    Ok(2.0_f64 * final_cost)
}

fn farmcpu_ll_score_from_sample_major_legacy_prepared(
    prepared: &FarmcpuExactRemPrepared,
    snp_pool_sample_major: &[f64],
    k: usize,
    delta_exp_start: f64,
    delta_exp_end: f64,
    delta_step: f64,
    svd_eps: f64,
    pinv_rcond: f64,
) -> Result<f64, String> {
    let n = prepared.n;
    let p = prepared.p;
    if k == 0 {
        return Err("legacy FarmCPU ll scorer received zero candidate markers".to_string());
    }
    if snp_pool_sample_major.len() != n.saturating_mul(k) {
        return Err("invalid snp_pool length in legacy FarmCPU ll score".to_string());
    }
    if !(delta_step.is_finite() && delta_step > 0.0_f64) {
        return Err("legacy FarmCPU ll scorer requires finite delta_step > 0".to_string());
    }
    if !(svd_eps.is_finite() && svd_eps >= 0.0_f64) {
        return Err("legacy FarmCPU ll scorer requires finite svd_eps >= 0".to_string());
    }
    if !(pinv_rcond.is_finite() && pinv_rcond >= 0.0_f64) {
        return Err("legacy FarmCPU ll scorer requires finite pinv_rcond >= 0".to_string());
    }

    let mut delta_start = delta_exp_start;
    let mut delta_end = delta_exp_end;
    if n <= 1 {
        delta_start = 100.0_f64;
        delta_end = 100.0_f64;
    } else {
        for col in 0..k {
            let mut mean = 0.0_f64;
            for row in 0..n {
                mean += snp_pool_sample_major[row * k + col];
            }
            mean /= n as f64;
            let mut ss = 0.0_f64;
            for row in 0..n {
                let z = snp_pool_sample_major[row * k + col] - mean;
                ss += z * z;
            }
            if ss / ((n - 1) as f64) == 0.0_f64 {
                delta_start = 100.0_f64;
                delta_end = 100.0_f64;
                break;
            }
        }
    }
    if delta_start > delta_end {
        return Err("legacy FarmCPU ll scorer received empty delta grid".to_string());
    }

    let snp_pool = DMatrix::<f64>::from_row_slice(n, k, snp_pool_sample_major);
    let svd = snp_pool.svd(true, false);
    let u = svd
        .u
        .ok_or_else(|| "SVD failed to produce U for legacy FarmCPU ll".to_string())?;
    let keep_cols: Vec<usize> = svd
        .singular_values
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(idx, s)| if s > svd_eps { Some(idx) } else { None })
        .collect();
    let r = keep_cols.len();
    let d: Vec<f64> = keep_cols
        .iter()
        .map(|&idx| {
            let s = svd.singular_values[idx];
            s * s
        })
        .collect();

    let mut u1 = vec![0.0_f64; n * r];
    for (new_col, &old_col) in keep_cols.iter().enumerate() {
        for row in 0..n {
            u1[row * r + new_col] = u[(row, old_col)];
        }
    }

    // Use y_resid = y - X beta_ols (exact profile-likelihood invariance under y -> y - X b0)
    // and evaluate part222 directly from residuals without quadratic expansion.
    let mut u1tx = vec![0.0_f64; r * p];
    let mut u1ty = vec![0.0_f64; r];
    for row in 0..n {
        let x_row = &prepared.x_flat[row * p..(row + 1) * p];
        let yi = prepared.y_resid[row];
        let u1_row = &u1[row * r..(row + 1) * r];
        for comp in 0..r {
            let uval = u1_row[comp];
            u1ty[comp] += uval * yi;
            for a in 0..p {
                u1tx[comp * p + a] += uval * x_row[a];
            }
        }
    }

    let mut y_resid = vec![0.0_f64; n];
    let mut x_resid = vec![0.0_f64; n * p];
    for row in 0..n {
        let u1_row = &u1[row * r..(row + 1) * r];
        let x_row = &prepared.x_flat[row * p..(row + 1) * p];
        let x_resid_row = &mut x_resid[row * p..(row + 1) * p];
        let mut proj_y = 0.0_f64;
        for comp in 0..r {
            proj_y += u1_row[comp] * u1ty[comp];
        }
        y_resid[row] = prepared.y_resid[row] - proj_y;
        for a in 0..p {
            let mut proj_x = 0.0_f64;
            for comp in 0..r {
                proj_x += u1_row[comp] * u1tx[comp * p + a];
            }
            x_resid_row[a] = x_row[a] - proj_x;
        }
    }

    let mut x_resid_t_x_resid = vec![0.0_f64; p * p];
    let mut x_resid_t_y_resid = vec![0.0_f64; p];
    for row in 0..n {
        let x_row = &x_resid[row * p..(row + 1) * p];
        let yi = y_resid[row];
        for a in 0..p {
            let xa = x_row[a];
            x_resid_t_y_resid[a] += xa * yi;
            for b in 0..p {
                x_resid_t_x_resid[a * p + b] += xa * x_row[b];
            }
        }
    }

    let mut best_ll = f64::NEG_INFINITY;
    let delta_end_inclusive = delta_end + 1e-12_f64;
    let part11 = (n as f64) * (2.0_f64 * std::f64::consts::PI).ln();
    let mut beta1 = vec![0.0_f64; p * p];
    let mut beta3 = vec![0.0_f64; p];
    let mut beta_mat = vec![0.0_f64; p * p];
    let mut beta_rhs = vec![0.0_f64; p];
    let mut beta = vec![0.0_f64; p];
    let mut expv = delta_start;
    while expv <= delta_end_inclusive {
        let delta = expv.exp();
        if delta.is_finite() && delta > 0.0_f64 {
            beta1.fill(0.0_f64);
            beta3.fill(0.0_f64);
            let mut part12 = 0.0_f64;
            if r > 0 {
                for comp in 0..r {
                    let denom = d[comp] + delta;
                    if !(denom.is_finite() && denom > 0.0_f64) {
                        part12 = f64::NAN;
                        break;
                    }
                    let w = 1.0_f64 / denom;
                    part12 += denom.ln();
                    let u_row = &u1tx[comp * p..(comp + 1) * p];
                    for a in 0..p {
                        beta3[a] += u_row[a] * w * u1ty[comp];
                        let ua = u_row[a] * w;
                        for b in 0..p {
                            beta1[a * p + b] += ua * u_row[b];
                        }
                    }
                }
            }
            if part12.is_finite() {
                let delta_inv = 1.0_f64 / delta;
                for a in 0..p {
                    beta_rhs[a] = beta3[a] + x_resid_t_y_resid[a] * delta_inv;
                    for b in 0..p {
                        beta_mat[a * p + b] =
                            beta1[a * p + b] + x_resid_t_x_resid[a * p + b] * delta_inv;
                    }
                }
                let beta_pinv = pinv_square_svd(&beta_mat, p, pinv_rcond)?;
                matvec_into(&beta_pinv, p, &beta_rhs, &mut beta);

                let part13 = ((n - r) as f64) * delta.ln();
                let part1 = -0.5_f64 * (part11 + part12 + part13);

                let mut part221 = 0.0_f64;
                if r > 0 {
                    for comp in 0..r {
                        let u_row = &u1tx[comp * p..(comp + 1) * p];
                        let resid_u = u1ty[comp] - dot(u_row, &beta);
                        part221 += (resid_u * resid_u) / (d[comp] + delta);
                    }
                }

                let mut part222 = 0.0_f64;
                for row in 0..n {
                    let resid_i = y_resid[row] - dot(&x_resid[row * p..(row + 1) * p], &beta);
                    part222 += resid_i * resid_i;
                }
                part222 /= delta;

                let sigma_term = (part221 + part222) / (n as f64);
                if sigma_term.is_finite() && sigma_term > 0.0_f64 {
                    let part2 = -0.5_f64 * ((n as f64) + (n as f64) * sigma_term.ln());
                    let ll = part1 + part2;
                    if ll > best_ll {
                        best_ll = ll;
                    }
                }
            }
        }
        expv += delta_step;
    }

    if !best_ll.is_finite() {
        return Err("legacy FarmCPU ll scorer failed to find a finite optimum".to_string());
    }
    Ok(-2.0_f64 * best_ll)
}

#[allow(clippy::too_many_arguments)]
fn farmcpu_ll_score_from_legacy_sufficient_stats(
    n: usize,
    p: usize,
    d: &[f64],
    u1tx: &[f64],
    u1ty: &[f64],
    x_resid_t_x_resid: &[f64],
    x_resid_t_y_resid: &[f64],
    y_resid_ss: f64,
    delta_start: f64,
    delta_end: f64,
    delta_step: f64,
    pinv_rcond: f64,
) -> Result<f64, String> {
    let r = d.len();
    let mut best_ll = f64::NEG_INFINITY;
    let delta_end_inclusive = delta_end + 1e-12_f64;
    let part11 = (n as f64) * (2.0_f64 * std::f64::consts::PI).ln();
    let mut beta1 = vec![0.0_f64; p * p];
    let mut beta3 = vec![0.0_f64; p];
    let mut beta_mat = vec![0.0_f64; p * p];
    let mut beta_rhs = vec![0.0_f64; p];
    let mut beta = vec![0.0_f64; p];
    let mut expv = delta_start;
    while expv <= delta_end_inclusive {
        let delta = expv.exp();
        if delta.is_finite() && delta > 0.0_f64 {
            beta1.fill(0.0_f64);
            beta3.fill(0.0_f64);
            let mut part12 = 0.0_f64;
            if r > 0 {
                for comp in 0..r {
                    let denom = d[comp] + delta;
                    if !(denom.is_finite() && denom > 0.0_f64) {
                        part12 = f64::NAN;
                        break;
                    }
                    let w = 1.0_f64 / denom;
                    part12 += denom.ln();
                    let u_row = &u1tx[comp * p..(comp + 1) * p];
                    for a in 0..p {
                        beta3[a] += u_row[a] * w * u1ty[comp];
                        let ua = u_row[a] * w;
                        for b in 0..p {
                            beta1[a * p + b] += ua * u_row[b];
                        }
                    }
                }
            }
            if part12.is_finite() {
                let delta_inv = 1.0_f64 / delta;
                for a in 0..p {
                    beta_rhs[a] = beta3[a] + x_resid_t_y_resid[a] * delta_inv;
                    for b in 0..p {
                        beta_mat[a * p + b] =
                            beta1[a * p + b] + x_resid_t_x_resid[a * p + b] * delta_inv;
                    }
                }
                let beta_pinv = pinv_square_svd(&beta_mat, p, pinv_rcond)?;
                matvec_into(&beta_pinv, p, &beta_rhs, &mut beta);

                let part13 = ((n - r) as f64) * delta.ln();
                let part1 = -0.5_f64 * (part11 + part12 + part13);

                let mut part221 = 0.0_f64;
                if r > 0 {
                    for comp in 0..r {
                        let u_row = &u1tx[comp * p..(comp + 1) * p];
                        let resid_u = u1ty[comp] - dot(u_row, &beta);
                        part221 += (resid_u * resid_u) / (d[comp] + delta);
                    }
                }

                let mut quad_beta = 0.0_f64;
                for a in 0..p {
                    let ba = beta[a];
                    let mut row_acc = 0.0_f64;
                    for b in 0..p {
                        row_acc += x_resid_t_x_resid[a * p + b] * beta[b];
                    }
                    quad_beta += ba * row_acc;
                }
                let part222 = (y_resid_ss - 2.0_f64 * dot(&beta, x_resid_t_y_resid) + quad_beta)
                    .max(0.0_f64)
                    / delta;

                let sigma_term = (part221 + part222) / (n as f64);
                if sigma_term.is_finite() && sigma_term > 0.0_f64 {
                    let part2 = -0.5_f64 * ((n as f64) + (n as f64) * sigma_term.ln());
                    let ll = part1 + part2;
                    if ll > best_ll {
                        best_ll = ll;
                    }
                }
            }
        }
        expv += delta_step;
    }

    if !best_ll.is_finite() {
        return Err("legacy FarmCPU ll scorer failed to find a finite optimum".to_string());
    }
    Ok(-2.0_f64 * best_ll)
}

#[allow(clippy::too_many_arguments)]
fn farmcpu_ll_score_from_gram_legacy_prepared(
    prepared: &FarmcpuExactRemPrepared,
    gtg: &[f64],
    gtx: &[f64],
    gty: &[f64],
    k: usize,
    any_zero_var: bool,
    delta_exp_start: f64,
    delta_exp_end: f64,
    delta_step: f64,
    svd_eps: f64,
    pinv_rcond: f64,
) -> Result<f64, String> {
    let n = prepared.n;
    let p = prepared.p;
    if k == 0 {
        return Err("legacy FarmCPU ll scorer received zero candidate markers".to_string());
    }
    if gtg.len() != k.saturating_mul(k) || gtx.len() != k.saturating_mul(p) || gty.len() != k {
        return Err("invalid Gram/cross-product lengths in legacy FarmCPU ll score".to_string());
    }
    if !(delta_step.is_finite() && delta_step > 0.0_f64) {
        return Err("legacy FarmCPU ll scorer requires finite delta_step > 0".to_string());
    }
    if !(svd_eps.is_finite() && svd_eps >= 0.0_f64) {
        return Err("legacy FarmCPU ll scorer requires finite svd_eps >= 0".to_string());
    }
    if !(pinv_rcond.is_finite() && pinv_rcond >= 0.0_f64) {
        return Err("legacy FarmCPU ll scorer requires finite pinv_rcond >= 0".to_string());
    }

    let (delta_start, delta_end) = if n <= 1 || any_zero_var {
        (100.0_f64, 100.0_f64)
    } else {
        (delta_exp_start, delta_exp_end)
    };
    if delta_start > delta_end {
        return Err("legacy FarmCPU ll scorer received empty delta grid".to_string());
    }

    let mut gtg_sym = vec![0.0_f64; k * k];
    for a in 0..k {
        gtg_sym[a * k + a] = gtg[a * k + a];
        for b in (a + 1)..k {
            let v = 0.5_f64 * (gtg[a * k + b] + gtg[b * k + a]);
            gtg_sym[a * k + b] = v;
            gtg_sym[b * k + a] = v;
        }
    }

    let (evals_all, evecs_all, _eig_backend) = symmetric_eigh_f64_row_major(&gtg_sym, k)?;
    let max_eval = evals_all.last().copied().unwrap_or(0.0_f64).max(0.0_f64);
    let tol = (svd_eps * svd_eps).max(max_eval * 1e-13_f64);
    let keep_cols: Vec<usize> = evals_all
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(idx, ev)| if ev > tol { Some(idx) } else { None })
        .collect();
    let r = keep_cols.len();
    if r > n {
        return Err(format!(
            "Gram legacy FarmCPU ll rank exceeds sample count: r={r}, n={n}"
        ));
    }

    let mut d = Vec::with_capacity(r);
    let mut u1tx = vec![0.0_f64; r * p];
    let mut u1ty = vec![0.0_f64; r];
    for (comp, &eig_col) in keep_cols.iter().enumerate() {
        let ev = evals_all[eig_col];
        d.push(ev);
        let inv_s = 1.0_f64 / ev.sqrt();
        let mut acc_y = 0.0_f64;
        let u1tx_row = &mut u1tx[comp * p..(comp + 1) * p];
        for j in 0..k {
            let v_ji = evecs_all[j * k + eig_col];
            acc_y += v_ji * gty[j];
            let gtx_row = &gtx[j * p..(j + 1) * p];
            for a in 0..p {
                u1tx_row[a] += v_ji * gtx_row[a];
            }
        }
        u1ty[comp] = acc_y * inv_s;
        for a in 0..p {
            u1tx_row[a] *= inv_s;
        }
    }

    let mut x_resid_t_x_resid = prepared.xtx.clone();
    let mut x_resid_t_y_resid = prepared.xty_resid.clone();
    let mut u1ty_ss = 0.0_f64;
    for comp in 0..r {
        let uy = u1ty[comp];
        u1ty_ss += uy * uy;
        let u_row = &u1tx[comp * p..(comp + 1) * p];
        for a in 0..p {
            let ua = u_row[a];
            x_resid_t_y_resid[a] -= ua * uy;
            for b in a..p {
                x_resid_t_x_resid[a * p + b] -= ua * u_row[b];
            }
        }
    }
    for a in 0..p {
        if x_resid_t_x_resid[a * p + a] < 0.0_f64 {
            x_resid_t_x_resid[a * p + a] = 0.0_f64;
        }
        for b in 0..a {
            x_resid_t_x_resid[a * p + b] = x_resid_t_x_resid[b * p + a];
        }
    }
    let y_resid_ss = (prepared.y_resid_ss - u1ty_ss).max(0.0_f64);

    farmcpu_ll_score_from_legacy_sufficient_stats(
        n,
        p,
        &d,
        &u1tx,
        &u1ty,
        &x_resid_t_x_resid,
        &x_resid_t_y_resid,
        y_resid_ss,
        delta_start,
        delta_end,
        delta_step,
        pinv_rcond,
    )
}

pub(crate) fn farmcpu_super_keep_from_sample_major(
    sample_major: &[f64],
    n: usize,
    k: usize,
    _pval: &[f64],
    thr: f64,
) -> Vec<bool> {
    let mut keep = vec![true; k];
    if k == 0 || n == 0 {
        return keep;
    }

    let mut centered = vec![0.0_f64; k * n];
    let mut std = vec![0.0_f64; k];
    for c in 0..k {
        let mut mean = 0.0_f64;
        for i in 0..n {
            mean += sample_major[i * k + c];
        }
        mean /= n as f64;

        let mut ss = 0.0_f64;
        for i in 0..n {
            let z = sample_major[i * k + c] - mean;
            centered[c * n + i] = z;
            ss += z * z;
        }
        std[c] = if n > 1 {
            (ss / ((n - 1) as f64)).sqrt()
        } else {
            0.0
        };
    }

    // The input candidate order is already sorted by prior P. Mirror
    // rMVP::FarmCPU.Remove exactly: once an earlier column has |r| > threshold
    // with the current column, drop the current column and keep the earlier one.
    for j in 0..k {
        for i in 0..j {
            let denom = ((n.saturating_sub(1)) as f64) * std[i] * std[j];
            let cij = if denom > 0.0 && denom.is_finite() {
                let mut dot_ij = 0.0_f64;
                for t in 0..n {
                    dot_ij += centered[i * n + t] * centered[j * n + t];
                }
                dot_ij / denom
            } else {
                f64::NAN
            };
            if cij.is_finite() && cij.abs() > thr {
                keep[j] = false;
                break;
            }
        }
    }
    keep
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let maxit = 200;
    let eps = 3.0e-14;
    let fpmin = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=maxit {
        let m2 = 2.0 * (m as f64);
        let mut aa = (m as f64) * (b - (m as f64)) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;

        aa = -(a + (m as f64)) * (qab + (m as f64)) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < eps {
            break;
        }
    }
    h
}

fn betai(a: f64, b: f64, x: f64) -> f64 {
    if !(0.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    let ln_beta = libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b);
    if x < (a + 1.0) / (a + b + 2.0) {
        let front = ((a * x.ln()) + (b * (1.0 - x).ln()) - ln_beta).exp() / a;
        front * betacf(a, b, x)
    } else {
        let front = ((b * (1.0 - x).ln()) + (a * x.ln()) - ln_beta).exp() / b;
        1.0 - front * betacf(b, a, 1.0 - x)
    }
}

#[inline]
fn student_t_p_two_sided(t: f64, df: i32) -> f64 {
    if df <= 0 {
        return f64::NAN;
    }
    if !t.is_finite() {
        return if t.is_nan() {
            f64::NAN
        } else {
            f64::MIN_POSITIVE
        };
    }
    let v = df as f64;
    let x = v / (v + t * t);
    let a = v / 2.0;
    let b = 0.5;
    let mut p = betai(a, b, x);
    if !p.is_finite() {
        p = 1.0;
    }
    p.clamp(f64::MIN_POSITIVE, 1.0)
}

// A reduced FEM scan has one fixed residual df. Keep the legacy expression
// order and special-value behavior, but prepare its beta constants once.
struct PreparedStudentT {
    df: i32,
    v: f64,
    a: f64,
    b: f64,
    ln_beta: f64,
    split: f64,
}

impl PreparedStudentT {
    fn new(df: i32) -> Self {
        let v = df as f64;
        let a = v / 2.0;
        let b = 0.5;
        Self {
            df,
            v,
            a,
            b,
            ln_beta: libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b),
            split: (a + 1.0) / (a + b + 2.0),
        }
    }

    #[inline]
    fn p_two_sided(&self, t: f64) -> f64 {
        if self.df <= 0 {
            return f64::NAN;
        }
        if !t.is_finite() {
            return if t.is_nan() {
                f64::NAN
            } else {
                f64::MIN_POSITIVE
            };
        }
        let x = self.v / (self.v + t * t);
        let a = self.a;
        let b = self.b;
        let mut p = if !(0.0..=1.0).contains(&x) {
            f64::NAN
        } else if x == 0.0 {
            0.0
        } else if x == 1.0 {
            1.0
        } else if x < self.split {
            let front = ((a * x.ln()) + (b * (1.0 - x).ln()) - self.ln_beta).exp() / a;
            front * betacf(a, b, x)
        } else {
            let front = ((b * (1.0 - x).ln()) + (a * x.ln()) - self.ln_beta).exp() / b;
            1.0 - front * betacf(b, a, 1.0 - x)
        };
        if !p.is_finite() {
            p = 1.0;
        }
        p.clamp(f64::MIN_POSITIVE, 1.0)
    }

    fn critical_abs_t_for_p(&self, p_threshold: f64) -> Option<f64> {
        if self.df <= 0 || !p_threshold.is_finite() || p_threshold <= f64::MIN_POSITIVE {
            return None;
        }
        if p_threshold > 1.0 {
            return Some(0.0_f64);
        }
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        while self.p_two_sided(hi) >= p_threshold {
            lo = hi;
            if hi >= f64::MAX * 0.5 {
                if self.p_two_sided(f64::MAX) >= p_threshold {
                    return None;
                }
                hi = f64::MAX;
                break;
            }
            hi *= 2.0_f64;
        }
        if !(self.p_two_sided(hi) < p_threshold) {
            return None;
        }
        for _ in 0..64 {
            let mid = lo + 0.5 * (hi - lo);
            if mid == lo || mid == hi {
                break;
            }
            if self.p_two_sided(mid) >= p_threshold {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(hi)
    }

    fn saturation_abs_t(&self) -> f64 {
        if self.df <= 0 {
            return f64::INFINITY;
        }
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        while self.p_two_sided(hi) > f64::MIN_POSITIVE {
            lo = hi;
            if hi >= f64::MAX * 0.5 {
                if self.p_two_sided(f64::MAX) > f64::MIN_POSITIVE {
                    return f64::INFINITY;
                }
                hi = f64::MAX;
                break;
            }
            hi *= 2.0_f64;
        }
        for _ in 0..64 {
            let mid = lo + 0.5 * (hi - lo);
            if mid == lo || mid == hi {
                break;
            }
            if self.p_two_sided(mid) > f64::MIN_POSITIVE {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    }

    #[inline]
    fn near_tie_tol(&self, t: f64) -> f64 {
        // Guard against floating-point non-monotonicity in p_two_sided(t):
        // rounding error in exp(a * ln(x)) scales with df = 2a and peaks
        // across the betacf branch seam at x == split (|t| ~ sqrt(3)).
        let df_scale = (self.v * 1e-4).max(1.0);
        (1e-9 * df_scale).min(1e-3) * t.max(1.0)
    }
}

#[inline]
fn farmcpu_marker_abs_t_from_beta_ve_b22(beta_marker: f64, ve: f64, b22: f64) -> f64 {
    if !beta_marker.is_finite() || !ve.is_finite() || ve < 0.0 || !b22.is_finite() || b22 <= 0.0 {
        return 0.0_f64;
    }
    let se_marker = (ve / b22).sqrt();
    if se_marker.is_finite() && se_marker > 0.0 {
        let abs_t = (beta_marker / se_marker).abs();
        if abs_t.is_nan() {
            0.0_f64
        } else {
            abs_t
        }
    } else {
        0.0_f64
    }
}

#[inline]
fn xs_t_ixx_into(xs: &[f64], ixx: &[f64], q0: usize, out_b21: &mut [f64]) {
    for j in 0..q0 {
        let mut acc = 0.0;
        for k in 0..q0 {
            acc += xs[k] * ixx[k * q0 + j];
        }
        out_b21[j] = acc;
    }
}

#[inline]
fn build_ixxs_into(ixx: &[f64], b21: &[f64], invb22: f64, q0: usize, out_ixxs: &mut [f64]) {
    let dim = q0 + 1;
    for r in 0..q0 {
        for c in 0..q0 {
            out_ixxs[r * dim + c] = ixx[r * q0 + c] + invb22 * (b21[r] * b21[c]);
        }
    }
    out_ixxs[q0 * dim + q0] = invb22;
    for j in 0..q0 {
        let v = -invb22 * b21[j];
        out_ixxs[q0 * dim + j] = v;
        out_ixxs[j * dim + q0] = v;
    }
}

#[inline]
fn matvec_into(a: &[f64], dim: usize, rhs: &[f64], out: &mut [f64]) {
    for r in 0..dim {
        let row = &a[r * dim..(r + 1) * dim];
        out[r] = row.iter().zip(rhs.iter()).map(|(x, y)| x * y).sum();
    }
}

struct GlmScratch {
    xs: Vec<f64>,
    b21: Vec<f64>,
    rhs: Vec<f64>,
    beta: Vec<f64>,
    ixxs: Vec<f64>,
}

impl GlmScratch {
    fn new(q0: usize) -> Self {
        let dim = q0 + 1;
        Self {
            xs: vec![0.0; q0],
            b21: vec![0.0; q0],
            rhs: vec![0.0; dim],
            beta: vec![0.0; dim],
            ixxs: vec![0.0; dim * dim],
        }
    }
    #[inline]
    fn reset_xs(&mut self) {
        self.xs.fill(0.0);
    }
}

const FARMCPU_SCAN_BLOCK_MAX_ROWS: usize = 8_192;
const FARMCPU_SCAN_BLOCK_TARGET_BYTES: usize = 128 * 1024 * 1024;

#[inline]
fn farmcpu_scan_row_block_size(n_samples: usize, n_markers: usize) -> usize {
    if n_markers == 0 {
        return 0;
    }
    let bytes_per_row = n_samples.saturating_mul(std::mem::size_of::<f64>());
    let rows_by_memory = if bytes_per_row == 0 {
        FARMCPU_SCAN_BLOCK_MAX_ROWS
    } else {
        (FARMCPU_SCAN_BLOCK_TARGET_BYTES / bytes_per_row).max(1)
    };
    n_markers
        .min(FARMCPU_SCAN_BLOCK_MAX_ROWS)
        .min(rows_by_memory)
}

struct FarmcpuScanBlock {
    row_start: usize,
    rows: usize,
    geno_block: Vec<f64>,
    sy_block: Vec<f64>,
    ss_block: Vec<f64>,
    miss_block: Vec<usize>,
    xs_block: Vec<f64>,
    b21_block: Vec<f64>,
    stat_block: Vec<f64>,
}

impl FarmcpuScanBlock {
    fn new(capacity: usize, n: usize, q0: usize, stat_stride: usize) -> Self {
        Self {
            row_start: 0usize,
            rows: 0usize,
            geno_block: vec![0.0_f64; capacity.saturating_mul(n)],
            sy_block: vec![0.0_f64; capacity],
            ss_block: vec![0.0_f64; capacity],
            miss_block: vec![0usize; capacity],
            xs_block: vec![0.0_f64; capacity.saturating_mul(q0)],
            b21_block: vec![0.0_f64; capacity.saturating_mul(q0)],
            stat_block: vec![f64::NAN; capacity.saturating_mul(stat_stride.max(1))],
        }
    }
}

struct FarmcpuOutputBlock {
    row_start: usize,
    rows: usize,
    snp: Vec<String>,
    allele0: Vec<String>,
    allele1: Vec<String>,
    miss_counts: Vec<usize>,
    stats: Vec<f64>,
}

#[inline]
fn farmcpu_qtn_source_row(
    row: usize,
    row_indices: Option<&[usize]>,
    source_row_indices: Option<&[usize]>,
) -> Option<usize> {
    source_row_indices
        .and_then(|indices| indices.get(row).copied())
        .or_else(|| row_indices.and_then(|indices| indices.get(row).copied()))
        .or(Some(row))
}

fn append_farmcpu_output_row(
    text_buf: &mut String,
    qtn_text_buf: Option<&mut String>,
    chrom: &str,
    pos: i64,
    snp: &str,
    allele0: &str,
    allele1: &str,
    maf: f32,
    miss_count: usize,
    n: usize,
    beta: f64,
    se: f64,
    pwald: f64,
    source_row: Option<usize>,
) {
    let chisq_txt = format_chisq_value(chisq_from_beta_se_and_optional_plrt(beta, se, None));
    let _ = write!(
        text_buf,
        "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4e}\n",
        chrom,
        pos,
        snp,
        allele0,
        allele1,
        maf,
        miss_count as f64 / n as f64,
        beta,
        se,
        chisq_txt,
        pwald
    );
    if let (Some(qtn_text_buf), Some(source_row)) = (qtn_text_buf, source_row) {
        let _ = write!(
            qtn_text_buf,
            "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4e}\t{}\n",
            chrom,
            pos,
            snp,
            allele0,
            allele1,
            maf,
            miss_count as f64 / n as f64,
            beta,
            se,
            chisq_txt,
            pwald,
            source_row
        );
    }
}

struct FarmcpuQtnColumnCache {
    n: usize,
    columns: HashMap<usize, Vec<f64>>,
}

impl FarmcpuQtnColumnCache {
    #[inline]
    fn new(n: usize) -> Self {
        Self {
            n,
            columns: HashMap::new(),
        }
    }

    #[inline]
    fn ensure_decoded(
        &mut self,
        qtn_idx: &[usize],
        packed_source: &FarmcpuPackedSource<'_>,
        row_indices: Option<&[usize]>,
        sample_idx: &[usize],
        row_flip: &[bool],
        row_maf: &[f32],
    ) -> Result<(), String> {
        let mut missing = Vec::<usize>::new();
        for &idx in qtn_idx.iter() {
            if !self.columns.contains_key(&idx) {
                missing.push(idx);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let decoded = packed_source.decode_rows_to_sample_major(
            &missing,
            row_indices,
            sample_idx,
            row_flip,
            row_maf,
        )?;
        let k_missing = missing.len();
        for (col_pos, &idx) in missing.iter().enumerate() {
            let mut col = vec![0.0_f64; self.n];
            for i in 0..self.n {
                col[i] = decoded[i * k_missing + col_pos];
            }
            self.columns.insert(idx, col);
        }
        Ok(())
    }

    #[inline]
    fn build_x_from_base(
        &mut self,
        base_x: &[f64],
        q_base: usize,
        qtn_idx: &[usize],
        packed_source: &FarmcpuPackedSource<'_>,
        row_indices: Option<&[usize]>,
        sample_idx: &[usize],
        row_flip: &[bool],
        row_maf: &[f32],
    ) -> Result<(Vec<f64>, usize), String> {
        if base_x.len() != self.n.saturating_mul(q_base) {
            return Err("base X shape mismatch".to_string());
        }
        self.ensure_decoded(
            qtn_idx,
            packed_source,
            row_indices,
            sample_idx,
            row_flip,
            row_maf,
        )?;
        let k = qtn_idx.len();
        let q_total = q_base + k;
        let mut out = vec![0.0_f64; self.n.saturating_mul(q_total)];
        for i in 0..self.n {
            let src = &base_x[i * q_base..(i + 1) * q_base];
            let dst = &mut out[i * q_total..i * q_total + q_base];
            dst.copy_from_slice(src);
        }
        for (j, &idx) in qtn_idx.iter().enumerate() {
            let col = self
                .columns
                .get(&idx)
                .ok_or_else(|| format!("QTN cache missing decoded column for row {idx}"))?;
            for i in 0..self.n {
                out[i * q_total + q_base + j] = col[i];
            }
        }
        Ok((out, q_total))
    }

    #[inline]
    fn sample_major_matrix(
        &mut self,
        qtn_idx: &[usize],
        packed_source: &FarmcpuPackedSource<'_>,
        row_indices: Option<&[usize]>,
        sample_idx: &[usize],
        row_flip: &[bool],
        row_maf: &[f32],
    ) -> Result<Vec<f64>, String> {
        self.ensure_decoded(
            qtn_idx,
            packed_source,
            row_indices,
            sample_idx,
            row_flip,
            row_maf,
        )?;
        let k = qtn_idx.len();
        let mut out = vec![0.0_f64; self.n.saturating_mul(k)];
        for (j, &idx) in qtn_idx.iter().enumerate() {
            let col = self
                .columns
                .get(&idx)
                .ok_or_else(|| format!("QTN cache missing decoded column for row {idx}"))?;
            for i in 0..self.n {
                out[i * k + j] = col[i];
            }
        }
        Ok(out)
    }
}

fn farmcpu_chromosome_blocks(chrom: &CompactChromTable) -> Vec<i64> {
    // Preserve lexicographic chromosome ranks while operating only on the
    // compact dictionary of unique chromosome names (O(C log C) instead of O(M)).
    let names = chrom.names();
    let mut order: Vec<usize> = (0..names.len()).collect();
    order.sort_unstable_by(|&a, &b| names[a].as_str().cmp(names[b].as_str()));
    let mut rank_by_id = vec![0_i64; names.len()];
    for (rank, id) in order.into_iter().enumerate() {
        rank_by_id[id] = rank as i64;
    }
    rank_by_id
}

fn pinv_xtx_with_rank(xtx: &[f64], q: usize) -> Result<(Vec<f64>, usize), String> {
    let (inverse, rank, _estimable) = pinv_xtx_with_rank_and_estimability(xtx, q)?;
    Ok((inverse, rank))
}

fn pinv_xtx_with_rank_and_estimability(
    xtx: &[f64],
    q: usize,
) -> Result<(Vec<f64>, usize, Vec<bool>), String> {
    pinv_symmetric_scaled_with_rank_and_estimability(xtx, q, 1.0e-12_f64, "X'X")
}

fn pinv_symmetric_scaled_with_rank_and_estimability(
    matrix: &[f64],
    q: usize,
    rcond: f64,
    matrix_name: &str,
) -> Result<(Vec<f64>, usize, Vec<bool>), String> {
    if q == 0 {
        return Ok((Vec::new(), 0usize, Vec::new()));
    }
    if matrix.len() != q.saturating_mul(q) {
        return Err(format!("{matrix_name} shape mismatch for pseudo-inverse"));
    }
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err(format!("non-finite value in {matrix_name}"));
    }

    // Normalize the symmetric Gram matrix before rank selection so units do
    // not make a valid design dimension look like a zero column.
    let mut column_norm = vec![0.0_f64; q];
    for j in 0..q {
        let diagonal = matrix[j * q + j];
        if diagonal < 0.0 {
            return Err(format!("negative diagonal value in {matrix_name}"));
        }
        if diagonal > 0.0 {
            column_norm[j] = diagonal.sqrt();
        }
    }
    let mut normalized = DMatrix::<f64>::zeros(q, q);
    for i in 0..q {
        if column_norm[i] == 0.0 {
            continue;
        }
        for j in 0..q {
            if column_norm[j] == 0.0 {
                continue;
            }
            let value = matrix[i * q + j] / column_norm[i] / column_norm[j];
            if !value.is_finite() {
                return Err(format!("non-finite value while normalizing {matrix_name}"));
            }
            normalized[(i, j)] = value;
        }
    }

    let svd = normalized.svd(true, true);
    let u = svd
        .u
        .ok_or_else(|| format!("SVD failed to produce U for {matrix_name} pseudo-inverse"))?;
    let vt = svd
        .v_t
        .ok_or_else(|| format!("SVD failed to produce V^T for {matrix_name} pseudo-inverse"))?;
    let mut s_inv = DMatrix::<f64>::zeros(q, q);
    let smax = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = rcond * smax;
    let mut rank = 0usize;
    let mut null_projection_diag = vec![0.0_f64; q];
    for i in 0..q {
        let s = svd.singular_values[i];
        if s.is_finite() && s > cutoff {
            s_inv[(i, i)] = 1.0 / s;
            rank += 1;
        } else {
            for j in 0..q {
                let component = vt[(i, j)];
                null_projection_diag[j] += component * component;
            }
        }
    }
    // A coefficient is estimable iff its coordinate has no component in the
    // design null space. Scaling columns is invertible, so the zero/nonzero
    // support of each null-space coordinate is unchanged by normalization.
    // The projector diagonal is a squared loading. A fixed tolerance such as
    // 1e-10 can hide small but real loadings (and thus mark a coefficient as
    // estimable even though it participates in a discarded null direction).
    // Use a tolerance derived from the expected floating-point error in an
    // orthonormal basis instead.
    let null_projection_tolerance = (64.0 * f64::EPSILON * q as f64).powi(2);
    let estimable = null_projection_diag
        .iter()
        .map(|&projection| projection <= null_projection_tolerance)
        .collect::<Vec<_>>();
    let v = vt.transpose();
    let normalized_inverse = v * s_inv * u.transpose();
    let mut ixx = DMatrix::<f64>::zeros(q, q);
    for i in 0..q {
        if column_norm[i] == 0.0 {
            continue;
        }
        for j in 0..q {
            if column_norm[j] == 0.0 {
                continue;
            }
            let value = normalized_inverse[(i, j)] / column_norm[i] / column_norm[j];
            if !value.is_finite() {
                return Err(format!("non-finite value while rescaling ({matrix_name})"));
            }
            ixx[(i, j)] = value;
        }
    }
    Ok((ixx.as_slice().to_vec(), rank, estimable))
}

fn pinv_square_svd(a_flat: &[f64], q: usize, rcond: f64) -> Result<Vec<f64>, String> {
    let (inverse, _rank, _estimable) =
        pinv_symmetric_scaled_with_rank_and_estimability(a_flat, q, rcond, "square matrix")?;
    Ok(inverse)
}

#[inline]
fn farmcpu_raw_qtn_threshold_override() -> Option<f64> {
    if let Ok(raw) = std::env::var("JX_FARMCPU_RAW_QTN_THRESHOLD") {
        if let Ok(v) = raw.trim().parse::<f64>() {
            if v.is_finite() && v > 0.0 {
                return Some(v);
            }
        }
    }
    if let Ok(raw) = std::env::var("JX_FARMCPU_RAW_BENCH_QTN_THRESHOLD") {
        if let Ok(v) = raw.trim().parse::<f64>() {
            if v.is_finite() && v > 0.0 {
                return Some(v);
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn farmcpu_best_rem_lead_set(
    y: &[f64],
    x_qtn: &[f64],
    q_total: usize,
    prior: &FarmcpuStage1Prior,
    global_pos: &[i64],
    szbin_i64: &[i64],
    nbin_vals: &[usize],
    packed_source: &FarmcpuPackedSource<'_>,
    row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    row_flip: &[bool],
    row_maf: &[f32],
    pool: Option<&std::sync::Arc<rayon::ThreadPool>>,
) -> Result<FarmcpuRemLeadSearchResult, String> {
    let n = y.len();
    let rem_prepared = Some(prepare_farmcpu_exact_rem(y, x_qtn, n, q_total)?);
    let raw_rem_scorer = farmcpu_raw_rem_scorer_mode();
    let mut combine: Vec<(i64, usize)> = Vec::new();
    for &sz in szbin_i64.iter() {
        for &nn in nbin_vals.iter() {
            combine.push((sz, nn));
        }
    }
    if combine.is_empty() {
        return Ok(FarmcpuRemLeadSearchResult {
            best_combo_idx: 0usize,
            combos: Vec::new(),
        });
    }

    // Pin OpenBLAS to 1 thread once outside the Rayon parallel sections so
    // worker threads never race on the process-global BLAS thread count.
    let _blas_guard = OpenBlasThreadGuard::enter(1);
    let rem_task = || {
        // Ranking depends on this iteration's FEM |t| scores and window size,
        // not the requested number of leads. Share it across nbin candidates
        // only within this REM search; never reuse scores across iterations.
        struct PerSizeRemBundle {
            ranked: Vec<usize>,
            sample_major: Vec<f64>, // row-major (n, max_k)
            gtg: Vec<f64>,          // row-major (max_k, max_k)
            gtx: Vec<f64>,          // row-major (max_k, p)
            gty: Vec<f64>,          // len max_k
            col_zero_var: Vec<bool>,
        }

        let rem_prep_ref = rem_prepared.as_ref().expect("prepared REM scorer missing");
        let p_rem = rem_prep_ref.p;
        let max_leads = nbin_vals.iter().copied().max().unwrap_or(0);
        let bundles_by_size: HashMap<i64, Result<PerSizeRemBundle, String>> = if max_leads > 0 {
            let mut unique_sizes: Vec<i64> = szbin_i64.to_vec();
            unique_sizes.sort_unstable();
            unique_sizes.dedup();
            unique_sizes
                .into_par_iter()
                .map(|sz| {
                    let mut ranked = rank_bin_leads_by_abs_t(sz, prior, global_pos);
                    ranked.truncate(max_leads);
                    let max_k = ranked.len();
                    if max_k == 0 {
                        return (
                            sz,
                            Ok(PerSizeRemBundle {
                                ranked,
                                sample_major: Vec::new(),
                                gtg: Vec::new(),
                                gtx: Vec::new(),
                                gty: Vec::new(),
                                col_zero_var: Vec::new(),
                            }),
                        );
                    }
                    let sample_major = match packed_source.decode_rows_to_sample_major(
                        &ranked,
                        row_indices,
                        sample_idx,
                        row_flip,
                        row_maf,
                    ) {
                        Ok(v) => v,
                        Err(e) => return (sz, Err(e)),
                    };
                    let mut col_zero_var = vec![false; max_k];
                    if n <= 1 {
                        col_zero_var.fill(true);
                    } else {
                        let inv_n = 1.0_f64 / (n as f64);
                        for col in 0..max_k {
                            let mut mean = 0.0_f64;
                            for row in 0..n {
                                mean += sample_major[row * max_k + col];
                            }
                            mean *= inv_n;
                            let mut ss = 0.0_f64;
                            for row in 0..n {
                                let z = sample_major[row * max_k + col] - mean;
                                ss += z * z;
                            }
                            if ss / ((n - 1) as f64) == 0.0_f64 {
                                col_zero_var[col] = true;
                            }
                        }
                    }

                    let mut gtg = Vec::new();
                    let mut gtx = Vec::new();
                    let mut gty = Vec::new();
                    if matches!(raw_rem_scorer, FarmcpuRawRemScorer::LegacyPrepared) && n > 1 {
                        gtg = vec![0.0_f64; max_k * max_k];
                        gtx = vec![0.0_f64; max_k * p_rem];
                        gty = vec![0.0_f64; max_k];
                        unsafe {
                            cblas_dgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_TRANS,
                                CBLAS_NO_TRANS,
                                max_k as CblasInt,
                                max_k as CblasInt,
                                n as CblasInt,
                                1.0,
                                sample_major.as_ptr(),
                                max_k as CblasInt,
                                sample_major.as_ptr(),
                                max_k as CblasInt,
                                0.0,
                                gtg.as_mut_ptr(),
                                max_k as CblasInt,
                            );
                            cblas_dgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_TRANS,
                                CBLAS_NO_TRANS,
                                max_k as CblasInt,
                                p_rem as CblasInt,
                                n as CblasInt,
                                1.0,
                                sample_major.as_ptr(),
                                max_k as CblasInt,
                                rem_prep_ref.x_flat.as_ptr(),
                                p_rem as CblasInt,
                                0.0,
                                gtx.as_mut_ptr(),
                                p_rem as CblasInt,
                            );
                            cblas_dgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_TRANS,
                                CBLAS_NO_TRANS,
                                max_k as CblasInt,
                                1 as CblasInt,
                                n as CblasInt,
                                1.0,
                                sample_major.as_ptr(),
                                max_k as CblasInt,
                                rem_prep_ref.y_resid.as_ptr(),
                                1 as CblasInt,
                                0.0,
                                gty.as_mut_ptr(),
                                1 as CblasInt,
                            );
                        }
                    }
                    (
                        sz,
                        Ok(PerSizeRemBundle {
                            ranked,
                            sample_major,
                            gtg,
                            gtx,
                            gty,
                            col_zero_var,
                        }),
                    )
                })
                .collect()
        } else {
            HashMap::new()
        };

        combine
            .par_iter()
            .map(|&(sz, nn)| {
                let Some(Ok(bundle)) = bundles_by_size.get(&sz) else {
                    return FarmcpuRemComboResult {
                        sz,
                        n_lead: nn,
                        score: f64::INFINITY,
                        leadidx: Vec::new(),
                    };
                };
                let max_k = bundle.ranked.len();
                let k = max_k.min(nn);
                let mut leadidx = bundle.ranked[..k].to_vec();
                leadidx.sort_unstable();
                if k == 0 {
                    return FarmcpuRemComboResult {
                        sz,
                        n_lead: nn,
                        score: f64::INFINITY,
                        leadidx,
                    };
                }
                let score = match raw_rem_scorer {
                    FarmcpuRawRemScorer::LegacyPrepared if n > k && !bundle.gtg.is_empty() => {
                        let any_zero_var = bundle.col_zero_var[..k].iter().any(|&z| z);
                        let mut gtg_sub = vec![0.0_f64; k * k];
                        for r in 0..k {
                            gtg_sub[r * k..(r + 1) * k]
                                .copy_from_slice(&bundle.gtg[r * max_k..r * max_k + k]);
                        }
                        let gtx_sub = &bundle.gtx[..k * p_rem];
                        let gty_sub = &bundle.gty[..k];
                        farmcpu_ll_score_from_gram_legacy_prepared(
                            rem_prep_ref,
                            &gtg_sub,
                            gtx_sub,
                            gty_sub,
                            k,
                            any_zero_var,
                            -5.0,
                            5.0,
                            0.1,
                            1e-8,
                            1e-12,
                        )
                    }
                    FarmcpuRawRemScorer::LegacyPrepared => {
                        let mut sample_major_sub = vec![0.0_f64; n * k];
                        for row in 0..n {
                            sample_major_sub[row * k..(row + 1) * k].copy_from_slice(
                                &bundle.sample_major[row * max_k..row * max_k + k],
                            );
                        }
                        farmcpu_ll_score_from_sample_major_legacy_prepared(
                            rem_prep_ref,
                            &sample_major_sub,
                            k,
                            -5.0,
                            5.0,
                            0.1,
                            1e-8,
                            1e-12,
                        )
                    }
                    FarmcpuRawRemScorer::ExactSpectrum => {
                        let mut sample_major_sub = vec![0.0_f64; n * k];
                        for row in 0..n {
                            sample_major_sub[row * k..(row + 1) * k].copy_from_slice(
                                &bundle.sample_major[row * max_k..row * max_k + k],
                            );
                        }
                        farmcpu_ll_score_from_sample_major_prepared(
                            rem_prep_ref,
                            &sample_major_sub,
                            k,
                            -5.0,
                            5.0,
                            1e-4,
                            50,
                            1e-8,
                        )
                    }
                }
                .unwrap_or(f64::INFINITY);
                FarmcpuRemComboResult {
                    sz,
                    n_lead: nn,
                    score,
                    leadidx,
                }
            })
            .collect::<Vec<FarmcpuRemComboResult>>()
    };
    let rem_res = if let Some(p) = pool {
        p.install(rem_task)
    } else {
        rem_task()
    };
    if rem_res.is_empty() {
        return Ok(FarmcpuRemLeadSearchResult {
            best_combo_idx: 0usize,
            combos: Vec::new(),
        });
    }
    let mut best_i = 0usize;
    let mut best_score = rem_res[0].score;
    for (i, combo) in rem_res.iter().enumerate().skip(1) {
        if combo.score.total_cmp(&best_score).is_lt() {
            best_score = combo.score;
            best_i = i;
        }
    }
    Ok(FarmcpuRemLeadSearchResult {
        best_combo_idx: best_i,
        combos: rem_res,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_x_with_qtn_packed(
    base_x: &[f64],
    n: usize,
    q_base: usize,
    qtn_idx: &[usize],
    packed_source: &FarmcpuPackedSource<'_>,
    row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    row_flip: &[bool],
    row_maf: &[f32],
    qtn_cache: Option<&mut FarmcpuQtnColumnCache>,
) -> Result<(Vec<f64>, usize), String> {
    if let Some(cache) = qtn_cache {
        return cache.build_x_from_base(
            base_x,
            q_base,
            qtn_idx,
            packed_source,
            row_indices,
            sample_idx,
            row_flip,
            row_maf,
        );
    }
    if base_x.len() != n * q_base {
        return Err("base X shape mismatch".to_string());
    }
    let k = qtn_idx.len();
    let q_total = q_base + k;
    let mut out = vec![0.0_f64; n * q_total];
    for i in 0..n {
        let src = &base_x[i * q_base..(i + 1) * q_base];
        let dst = &mut out[i * q_total..i * q_total + q_base];
        dst.copy_from_slice(src);
    }
    if k > 0 {
        let decoded = packed_source.decode_rows_to_sample_major(
            qtn_idx,
            row_indices,
            sample_idx,
            row_flip,
            row_maf,
        )?;
        for i in 0..n {
            let src = &decoded[i * k..(i + 1) * k];
            let dst = &mut out[i * q_total + q_base..(i + 1) * q_total];
            dst.copy_from_slice(src);
        }
    }
    Ok((out, q_total))
}

#[allow(dead_code)]
fn scan_packed_full_matrix(
    y: &[f64],
    x_flat: &[f64],   // row-major (n, q0)
    ixx_flat: &[f64], // row-major (q0, q0)
    packed_flat: &[u8],
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    threads: usize,
) -> Result<(Vec<f64>, usize, usize), String> {
    let n = y.len();
    if n == 0 {
        return Err("empty y".to_string());
    }
    if sample_idx.len() != n {
        return Err("sample_idx length mismatch".to_string());
    }
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }
    let bytes_per_snp = (n_samples + 3) / 4;
    if bytes_per_snp == 0 {
        return Err("invalid packed shape".to_string());
    }
    if packed_flat.len() % bytes_per_snp != 0 {
        return Err("packed length is not divisible by bytes_per_snp".to_string());
    }
    let m_packed = packed_flat.len() / bytes_per_snp;
    let m = row_indices.map(|v| v.len()).unwrap_or(m_packed);
    if row_flip.len() != m || row_maf.len() != m {
        return Err("row_flip/row_maf length mismatch".to_string());
    }
    let q0 = if n == 0 { 0 } else { x_flat.len() / n };
    if x_flat.len() != n * q0 {
        return Err("X shape mismatch".to_string());
    }
    if ixx_flat.len() != q0 * q0 {
        return Err("ixx shape mismatch".to_string());
    }
    if n <= q0 + 1 {
        return Err(format!("n too small for LM core: n={n}, q={q0}"));
    }

    let row_stride = q0 + 3;
    let dim = q0 + 1;
    let mut xy = vec![0.0_f64; q0];
    for i in 0..n {
        let yi = y[i];
        let row = &x_flat[i * q0..(i + 1) * q0];
        for j in 0..q0 {
            xy[j] += row[j] * yi;
        }
    }
    let yy: f64 = y.iter().map(|v| v * v).sum();
    let mut out = vec![f64::NAN; m * row_stride];
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let impute_major = farmcpu_raw_major_impute_enabled();
    let mut runner = || {
        out.par_chunks_mut(row_stride).enumerate().for_each_init(
            || GlmScratch::new(q0),
            |scr, (idx, row_out)| {
                scr.reset_xs();
                let src_row = row_indices.map(|v| v[idx]).unwrap_or(idx);
                let row = &packed_flat[src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
                let flip = row_flip[idx];
                let mean_g = (2.0_f64 * row_maf[idx] as f64).max(0.0);
                let missing_g = additive_missing_impute_value(mean_g, impute_major);
                let mut sy = 0.0_f64;
                let mut ss = 0.0_f64;
                for (k, &sidx) in sample_idx.iter().enumerate() {
                    let b = row[sidx >> 2];
                    let code = (b >> ((sidx & 3) * 2)) & 0b11;
                    let mut gv = match decode_plink_bed_hardcall(code) {
                        Some(v) => v,
                        None => missing_g,
                    };
                    if flip && code != 0b01 {
                        gv = 2.0 - gv;
                    }
                    sy += gv * y[k];
                    ss += gv * gv;
                    let xrow = &x_flat[k * q0..(k + 1) * q0];
                    for j in 0..q0 {
                        scr.xs[j] += xrow[j] * gv;
                    }
                }
                xs_t_ixx_into(&scr.xs, ixx_flat, q0, &mut scr.b21);
                let t2 = dot(&scr.b21, &scr.xs);
                let b22 = ss - t2;
                let (invb22, df) = if b22 < 1e-8 {
                    (0.0, (n as i32) - (q0 as i32))
                } else {
                    (1.0 / b22, (n as i32) - (q0 as i32) - 1)
                };
                if df <= 0 {
                    row_out.fill(f64::NAN);
                    return;
                }
                build_ixxs_into(ixx_flat, &scr.b21, invb22, q0, &mut scr.ixxs);
                scr.rhs[..q0].copy_from_slice(&xy);
                scr.rhs[q0] = sy;
                matvec_into(&scr.ixxs, dim, &scr.rhs, &mut scr.beta);
                let beta_rhs = dot(&scr.beta, &scr.rhs);
                let ve = (yy - beta_rhs) / (df as f64);
                for ff in 0..dim {
                    let se = (scr.ixxs[ff * dim + ff] * ve).sqrt();
                    let t = scr.beta[ff] / se;
                    row_out[2 + ff] = student_t_p_two_sided(t, df);
                }
                if invb22 == 0.0 {
                    row_out[0] = f64::NAN;
                    row_out[1] = f64::NAN;
                    row_out[2 + q0] = f64::NAN;
                } else {
                    row_out[0] = scr.beta[q0];
                    row_out[1] = (scr.ixxs[q0 * dim + q0] * ve).sqrt();
                }
            },
        );
    };
    if let Some(p) = &pool {
        p.install(&mut runner);
    } else {
        runner();
    }
    Ok((out, m, row_stride))
}

#[allow(clippy::too_many_arguments)]
fn scan_packed_full_matrix_reduced_abs_t(
    y: &[f64],
    x_flat: &[f64],   // row-major (n, q0)
    ixx_flat: &[f64], // row-major (q0, q0)
    packed_source: &FarmcpuPackedSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    q_base: usize,
    rank_x: usize,
    threads: usize,
    gpu_cache: Option<&FarmcpuGpuResidentCache>,
    mut gpu_telemetry: Option<&mut FarmcpuGpuTelemetry>,
) -> Result<(Vec<f64>, Vec<f64>, PreparedStudentT), String> {
    let n = y.len();
    if n == 0 {
        return Err("empty y".to_string());
    }
    if sample_idx.len() != n {
        return Err("sample_idx length mismatch".to_string());
    }
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }
    let bytes_per_snp = (n_samples + 3) / 4;
    if bytes_per_snp == 0 || packed_source.bytes_per_snp() != bytes_per_snp {
        return Err("invalid packed shape".to_string());
    }
    let m_packed = packed_source.m_packed();
    let m = row_indices.map(|v| v.len()).unwrap_or(m_packed);
    if row_flip.len() != m || row_maf.len() != m {
        return Err("row_flip/row_maf length mismatch".to_string());
    }
    let q0 = if n == 0 { 0 } else { x_flat.len() / n };
    if x_flat.len() != n * q0 {
        return Err("X shape mismatch".to_string());
    }
    if ixx_flat.len() != q0 * q0 {
        return Err("ixx shape mismatch".to_string());
    }
    if rank_x == 0 || rank_x > q0 {
        return Err(format!(
            "invalid FarmCPU background rank: rank={rank_x}, q={q0}"
        ));
    }
    if n <= rank_x + 1 {
        return Err(format!("n too small for LM core: n={n}, rank={rank_x}"));
    }
    if q_base > q0 {
        return Err(format!(
            "q_base exceeds background design width: q_base={q_base}, q0={q0}"
        ));
    }
    if row_indices
        .map(|v| v.iter().any(|&idx| idx >= m_packed))
        .unwrap_or(false)
    {
        return Err("row_indices out of bounds for packed rows".to_string());
    }

    let k_qtn = q0.saturating_sub(q_base);
    let mut xy = vec![0.0_f64; q0];
    for i in 0..n {
        let yi = y[i];
        let row = &x_flat[i * q0..(i + 1) * q0];
        for j in 0..q0 {
            xy[j] += row[j] * yi;
        }
    }
    let bg_df = (n as i32) - (rank_x as i32);
    if bg_df <= 0 {
        return Err(format!(
            "n too small for reduced FarmCPU scan background: n={n}, rank={rank_x}"
        ));
    }
    let t_evaluator = PreparedStudentT::new(bg_df - 1);
    let mut bg_beta = vec![0.0_f64; q0];
    matvec_into(ixx_flat, q0, &xy, &mut bg_beta);
    let mut y_resid = vec![0.0_f64; n];
    let mut bg_rss = 0.0_f64;
    for i in 0..n {
        let row = &x_flat[i * q0..(i + 1) * q0];
        let r = y[i] - dot(row, &bg_beta);
        y_resid[i] = r;
        bg_rss += r * r;
    }
    let qtn_bg_beta = bg_beta[q_base..].to_vec();
    let qtn_diag_ixx = (q_base..q0)
        .map(|idx| ixx_flat[idx * q0 + idx])
        .collect::<Vec<f64>>();
    let code4_lut = &packed_byte_lut().code4;
    let full_sample_fast = is_identity_indices(sample_idx, n_samples);
    let impute_major = farmcpu_raw_major_impute_enabled();
    let blas_threads = farmcpu_scan_blas_threads(threads);

    let mut marker_abs_t = vec![0.0_f64; m];
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let row_block = farmcpu_scan_row_block_size(n, m);
    let mut qtn_max_t2 = vec![-1.0_f64; k_qtn];

    if let Some(cache) = gpu_cache {
        let gpu_rhs_opt =
            build_farmcpu_gpu_ortho_rhs(y, x_flat, ixx_flat, &bg_beta, n, q0, q_base, rank_x)
                .ok()
                .and_then(|ortho| {
                    let slab_rows = if cache.mat.is_some() {
                        Some(FARMCPU_GPU_SLAB_ROWS.min(m).max(1))
                    } else {
                        plan_farmcpu_gpu_stream_rows(
                            &cache.ctx,
                            cache.bytes_per_snp,
                            cache.n_samples,
                            ortho.rhs_cols,
                            m,
                        )
                    }?;
                    cache
                        .ctx
                        .prepare_rhs_with_sample_idx_f32(
                            &ortho.rhs_sub_f32,
                            cache.n_samples,
                            ortho.rhs_cols,
                            cache.sample_identity,
                            sample_idx,
                        )
                        .ok()
                        .map(|rhs| (ortho, rhs, slab_rows))
                });
        if let Some((ortho, gpu_rhs, gpu_slab_rows)) = gpu_rhs_opt {
            let rhs_cols = ortho.rhs_cols;
            let r_rest = ortho.r_rest;
            let y_scale = ortho.y_scale;
            let ortho_bg_rss = ortho.bg_rss;
            let is_resident = cache.mat.is_some();
            let mut gx_f32 = vec![0.0_f32; gpu_slab_rows.saturating_mul(rhs_cols)];
            let mut qg_f64 = if k_qtn > 0 && r_rest > 0 {
                vec![0.0_f64; gpu_slab_rows.saturating_mul(r_rest)]
            } else {
                Vec::new()
            };
            let mut b21_qtn_f64 = if k_qtn > 0 && r_rest > 0 {
                vec![0.0_f64; gpu_slab_rows.saturating_mul(k_qtn)]
            } else {
                Vec::new()
            };
            let mut fb_reader: Option<PackedBedSourceReader> = None;
            let mut fb_packed_scratch = Vec::<u8>::new();
            let mut fb_rel_scratch = Vec::<usize>::new();
            let mut fb_block: Option<FarmcpuScanBlock> = None;
            let mut stream_reader = if is_resident {
                None
            } else {
                packed_source.open_scan_reader()?
            };
            let mut stream_read_scratch = Vec::<u8>::new();
            let mut slot_a = if is_resident {
                FarmcpuGpuStreamSlot::new(0, 0)
            } else {
                FarmcpuGpuStreamSlot::new(gpu_slab_rows, cache.bytes_per_snp)
            };
            let mut slot_b = if is_resident {
                FarmcpuGpuStreamSlot::new(0, 0)
            } else {
                FarmcpuGpuStreamSlot::new(gpu_slab_rows, cache.bytes_per_snp)
            };
            let mut use_a = true;
            if !is_resident && m > 0 {
                let count_plan = cache
                    .count_plan
                    .as_ref()
                    .ok_or_else(|| "FarmCPU GPU streaming missing count_plan".to_string())?;
                let first_block = gpu_slab_rows.min(m);
                fill_farmcpu_gpu_stream_slot(
                    &mut slot_a,
                    packed_source,
                    &mut stream_reader,
                    &mut stream_read_scratch,
                    cache.bytes_per_snp,
                    row_flip,
                    row_maf,
                    row_indices,
                    0,
                    first_block,
                    cache.n_active,
                    count_plan,
                    cache.impute_major,
                    pool.as_ref(),
                )?;
            }

            let mut row_start = 0usize;
            while row_start < m {
                check_ctrlc()?;
                let row_end = (row_start + gpu_slab_rows).min(m);
                let n_block = row_end - row_start;
                let gx_slice = &mut gx_f32[..n_block.saturating_mul(rhs_cols)];
                let (gpu_ok, gpu_elapsed) = if let Some(ref mat) = cache.mat {
                    let gpu_t0 = Instant::now();
                    let ok = cache
                        .ctx
                        .gemm_fwd_resident_slice_f32(mat, row_start, n_block, &gpu_rhs, gx_slice)
                        .is_ok();
                    (ok, gpu_t0.elapsed().as_secs_f64())
                } else {
                    let count_plan = cache
                        .count_plan
                        .as_ref()
                        .ok_or_else(|| "FarmCPU GPU streaming missing count_plan".to_string())?;
                    let bps = cache.bytes_per_snp;
                    let n_samples_gpu = cache.n_samples;
                    let n_active_gpu = cache.n_active;
                    let impute_major_gpu = cache.impute_major;
                    let next_start = row_end;
                    let next_block = (next_start + gpu_slab_rows)
                        .min(m)
                        .saturating_sub(next_start);
                    let (cur, next) = if use_a {
                        (&slot_a, &mut slot_b)
                    } else {
                        (&slot_b, &mut slot_a)
                    };
                    let (gpu_res, next_res, gt) = std::thread::scope(|scope| {
                        let gpu_handle = scope.spawn(|| -> (bool, f64) {
                            let gt0 = Instant::now();
                            let ok = cache
                                .ctx
                                .gemm_fwd_f32(
                                    &cur.packed[..n_block.saturating_mul(bps)],
                                    bps,
                                    None,
                                    &cur.lut4[..n_block.saturating_mul(4)],
                                    n_block,
                                    n_samples_gpu,
                                    &gpu_rhs,
                                    gx_slice,
                                )
                                .is_ok();
                            (ok, gt0.elapsed().as_secs_f64())
                        });
                        let prep_r = if next_block > 0 {
                            fill_farmcpu_gpu_stream_slot(
                                next,
                                packed_source,
                                &mut stream_reader,
                                &mut stream_read_scratch,
                                bps,
                                row_flip,
                                row_maf,
                                row_indices,
                                next_start,
                                next_block,
                                n_active_gpu,
                                count_plan,
                                impute_major_gpu,
                                pool.as_ref(),
                            )
                        } else {
                            Ok(())
                        };
                        let (ok, dt) = gpu_handle.join().unwrap_or((false, 0.0));
                        (ok, prep_r, dt)
                    });
                    next_res?;
                    (gpu_res, gt)
                };
                if gpu_ok {
                    if let Some(tel) = gpu_telemetry.as_deref_mut() {
                        if is_resident {
                            tel.resident_ok = tel.resident_ok.saturating_add(1);
                        } else {
                            tel.stream_ok = tel.stream_ok.saturating_add(1);
                        }
                        tel.gpu_secs += gpu_elapsed;
                    }
                    let stats_t0 = Instant::now();
                    if k_qtn > 0 && r_rest > 0 {
                        let qg_slice = &mut qg_f64[..n_block.saturating_mul(r_rest)];
                        let mut copy_qg = || {
                            qg_slice.par_chunks_mut(r_rest).enumerate().for_each(
                                |(local_idx, dst)| {
                                    let src = &gx_slice
                                        [local_idx * rhs_cols + 1..local_idx * rhs_cols + rhs_cols];
                                    for c in 0..r_rest {
                                        dst[c] = src[c] as f64;
                                    }
                                },
                            );
                        };
                        if let Some(p) = &pool {
                            p.install(copy_qg);
                        } else {
                            copy_qg();
                        }
                        let b21_slice = &mut b21_qtn_f64[..n_block.saturating_mul(k_qtn)];
                        let _blas_guard = OpenBlasThreadGuard::enter(blas_threads);
                        unsafe {
                            cblas_dgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_NO_TRANS,
                                CBLAS_NO_TRANS,
                                n_block as CblasInt,
                                k_qtn as CblasInt,
                                r_rest as CblasInt,
                                1.0_f64,
                                qg_slice.as_ptr(),
                                r_rest as CblasInt,
                                ortho.m_qtn.as_ptr(),
                                k_qtn as CblasInt,
                                0.0_f64,
                                b21_slice.as_mut_ptr(),
                                k_qtn as CblasInt,
                            );
                        }
                    }
                    let abs_t_slice = &mut marker_abs_t[row_start..row_end];
                    let ss_slice: &[f64] = if is_resident {
                        &cache.ss_centered_f64[row_start..row_end]
                    } else if use_a {
                        &slot_a.ss_centered_f64[..n_block]
                    } else {
                        &slot_b.ss_centered_f64[..n_block]
                    };
                    let b21_qtn_view: &[f64] = if k_qtn > 0 && r_rest > 0 {
                        &b21_qtn_f64[..n_block.saturating_mul(k_qtn)]
                    } else {
                        &[]
                    };
                    let mut run_stats = || -> (Vec<f64>, Vec<usize>) {
                        abs_t_slice
                            .par_iter_mut()
                            .enumerate()
                            .fold(
                                || (vec![-1.0_f64; k_qtn], Vec::<usize>::new()),
                                |(mut local_qtn_max_t2, mut local_boundary),
                                 (local_idx, abs_t_out)| {
                                    let gx_row =
                                        &gx_slice[local_idx * rhs_cols..(local_idx + 1) * rhs_cols];
                                    let mut proj_sq = 0.0_f64;
                                    for c in 0..r_rest {
                                        let v = gx_row[1 + c] as f64;
                                        proj_sq += v * v;
                                    }
                                    let ss = ss_slice[local_idx];
                                    let b22 = ss - proj_sq;
                                    let df = bg_df - 1;
                                    if df <= 0
                                        || !b22.is_finite()
                                        || b22 <= 1e-8
                                        || (ss > 0.0 && b22 <= 1e-4 * ss)
                                    {
                                        local_boundary.push(row_start + local_idx);
                                        *abs_t_out = 0.0_f64;
                                        return (local_qtn_max_t2, local_boundary);
                                    }
                                    let sy_adj = (gx_row[0] as f64) * y_scale;
                                    let beta_marker = sy_adj / b22;
                                    let ve = (ortho_bg_rss - sy_adj * beta_marker).max(0.0)
                                        / (df as f64);
                                    if !beta_marker.is_finite() || !ve.is_finite() || ve < 0.0 {
                                        *abs_t_out = 0.0_f64;
                                        return (local_qtn_max_t2, local_boundary);
                                    }
                                    *abs_t_out =
                                        farmcpu_marker_abs_t_from_beta_ve_b22(beta_marker, ve, b22);
                                    if k_qtn > 0 {
                                        let inv_b22 = 1.0_f64 / b22;
                                        if r_rest > 0 {
                                            let b21_row = &b21_qtn_view
                                                [local_idx * k_qtn..(local_idx + 1) * k_qtn];
                                            for slot in 0..k_qtn {
                                                let b21_q = b21_row[slot];
                                                let beta_q =
                                                    qtn_bg_beta[slot] - b21_q * beta_marker;
                                                let diag_q =
                                                    qtn_diag_ixx[slot] + (b21_q * b21_q) * inv_b22;
                                                let denom = diag_q * ve;
                                                if beta_q.is_finite()
                                                    && denom.is_finite()
                                                    && denom > 0.0
                                                {
                                                    let t2 = (beta_q * beta_q) / denom;
                                                    if !t2.is_nan() && t2 > local_qtn_max_t2[slot] {
                                                        local_qtn_max_t2[slot] = t2;
                                                    }
                                                }
                                            }
                                        } else {
                                            for slot in 0..k_qtn {
                                                let beta_q = qtn_bg_beta[slot];
                                                let denom = qtn_diag_ixx[slot] * ve;
                                                if beta_q.is_finite()
                                                    && denom.is_finite()
                                                    && denom > 0.0
                                                {
                                                    let t2 = (beta_q * beta_q) / denom;
                                                    if !t2.is_nan() && t2 > local_qtn_max_t2[slot] {
                                                        local_qtn_max_t2[slot] = t2;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    (local_qtn_max_t2, local_boundary)
                                },
                            )
                            .reduce(
                                || (vec![-1.0_f64; k_qtn], Vec::<usize>::new()),
                                |(mut acc_q, mut acc_b), (loc_q, loc_b)| {
                                    for (dst, &src) in acc_q.iter_mut().zip(loc_q.iter()) {
                                        if !src.is_nan() && src > *dst {
                                            *dst = src;
                                        }
                                    }
                                    acc_b.extend(loc_b);
                                    (acc_q, acc_b)
                                },
                            )
                    };
                    let (block_qtn_max_t2, boundary_rows) = if let Some(p) = &pool {
                        p.install(run_stats)
                    } else {
                        run_stats()
                    };
                    for (dst, &src) in qtn_max_t2.iter_mut().zip(block_qtn_max_t2.iter()) {
                        if !src.is_nan() && src > *dst {
                            *dst = src;
                        }
                    }
                    if !boundary_rows.is_empty() {
                        if let Some(tel) = gpu_telemetry.as_deref_mut() {
                            tel.boundary_rows =
                                tel.boundary_rows.saturating_add(boundary_rows.len() as u64);
                        }
                        let decoded = packed_source.decode_rows_to_sample_major(
                            &boundary_rows,
                            row_indices,
                            sample_idx,
                            row_flip,
                            row_maf,
                        )?;
                        let k_b = boundary_rows.len();
                        let mut xs_buf = vec![0.0_f64; q0];
                        let mut b21_buf = vec![0.0_f64; q0];
                        for (col_pos, &global_idx) in boundary_rows.iter().enumerate() {
                            xs_buf.fill(0.0);
                            let mut sy_adj = 0.0_f64;
                            let mut ss = 0.0_f64;
                            for i in 0..n {
                                let gv = decoded[i * k_b + col_pos];
                                sy_adj += gv * ortho.y_resid[i];
                                ss += gv * gv;
                                let xrow = &x_flat[i * q0..(i + 1) * q0];
                                for j in 0..q0 {
                                    xs_buf[j] += xrow[j] * gv;
                                }
                            }
                            xs_t_ixx_into(&xs_buf, ixx_flat, q0, &mut b21_buf);
                            let b22 = ss - dot(&b21_buf, &xs_buf);
                            let df = bg_df - 1;
                            if df <= 0 || b22 <= 1e-8 || !b22.is_finite() {
                                marker_abs_t[global_idx] = 0.0_f64;
                                continue;
                            }
                            let beta_marker = sy_adj / b22;
                            let ve = (ortho_bg_rss - sy_adj * beta_marker).max(0.0) / (df as f64);
                            if !beta_marker.is_finite() || !ve.is_finite() || ve < 0.0 {
                                marker_abs_t[global_idx] = 0.0_f64;
                                continue;
                            }
                            marker_abs_t[global_idx] =
                                farmcpu_marker_abs_t_from_beta_ve_b22(beta_marker, ve, b22);
                            for slot in 0..k_qtn {
                                let b21_q = b21_buf[q_base + slot];
                                let beta_q = qtn_bg_beta[slot] - b21_q * beta_marker;
                                let diag_q = qtn_diag_ixx[slot] + b21_q * b21_q / b22;
                                let denom = diag_q * ve;
                                if beta_q.is_finite() && denom.is_finite() && denom > 0.0 {
                                    let t2 = (beta_q * beta_q) / denom;
                                    if !t2.is_nan() && t2 > qtn_max_t2[slot] {
                                        qtn_max_t2[slot] = t2;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(tel) = gpu_telemetry.as_deref_mut() {
                        tel.stats_secs += stats_t0.elapsed().as_secs_f64();
                    }
                } else {
                    if let Some(tel) = gpu_telemetry.as_deref_mut() {
                        tel.cpu_fallback = tel.cpu_fallback.saturating_add(1);
                    }
                    if fb_reader.is_none() {
                        fb_reader = packed_source.open_scan_reader()?;
                    }
                    let fb_chunk = fb_block.get_or_insert_with(|| {
                        FarmcpuScanBlock::new(row_block.max(1), n, q0, 1usize)
                    });
                    let mut sub_start = row_start;
                    while sub_start < row_end {
                        let sub_end = (sub_start + row_block).min(row_end);
                        let sub_n = sub_end - sub_start;
                        let geno_slice = &mut fb_chunk.geno_block[..sub_n * n];
                        let sy_slice = &mut fb_chunk.sy_block[..sub_n];
                        let ss_slice = &mut fb_chunk.ss_block[..sub_n];
                        packed_source.decode_scan_block(
                            &mut fb_reader,
                            &mut fb_packed_scratch,
                            &mut fb_rel_scratch,
                            n_samples,
                            row_flip,
                            row_maf,
                            impute_major,
                            sample_idx,
                            full_sample_fast,
                            row_indices,
                            sub_start,
                            sub_n,
                            &ortho.y_resid,
                            geno_slice,
                            sy_slice,
                            ss_slice,
                            None,
                            code4_lut,
                            pool.as_ref(),
                        )?;
                        let xs_slice = &mut fb_chunk.xs_block[..sub_n * q0];
                        let b21_slice = &mut fb_chunk.b21_block[..sub_n * q0];
                        {
                            let _blas_guard = OpenBlasThreadGuard::enter(blas_threads);
                            unsafe {
                                cblas_dgemm_dispatch(
                                    CBLAS_ROW_MAJOR,
                                    CBLAS_NO_TRANS,
                                    CBLAS_NO_TRANS,
                                    sub_n as CblasInt,
                                    q0 as CblasInt,
                                    n as CblasInt,
                                    1.0_f64,
                                    geno_slice.as_ptr(),
                                    n as CblasInt,
                                    x_flat.as_ptr(),
                                    q0 as CblasInt,
                                    0.0_f64,
                                    xs_slice.as_mut_ptr(),
                                    q0 as CblasInt,
                                );
                                cblas_dgemm_dispatch(
                                    CBLAS_ROW_MAJOR,
                                    CBLAS_NO_TRANS,
                                    CBLAS_NO_TRANS,
                                    sub_n as CblasInt,
                                    q0 as CblasInt,
                                    q0 as CblasInt,
                                    1.0_f64,
                                    xs_slice.as_ptr(),
                                    q0 as CblasInt,
                                    ixx_flat.as_ptr(),
                                    q0 as CblasInt,
                                    0.0_f64,
                                    b21_slice.as_mut_ptr(),
                                    q0 as CblasInt,
                                );
                            }
                        }
                        for local_idx in 0..sub_n {
                            let xs = &xs_slice[local_idx * q0..(local_idx + 1) * q0];
                            let b21 = &b21_slice[local_idx * q0..(local_idx + 1) * q0];
                            let b22 = ss_slice[local_idx] - dot(b21, xs);
                            let df = bg_df - 1;
                            if df <= 0 || b22 <= 1e-8 || !b22.is_finite() {
                                marker_abs_t[sub_start + local_idx] = 0.0_f64;
                                continue;
                            }
                            let sy_adj = sy_slice[local_idx];
                            let beta_marker = sy_adj / b22;
                            let ve = (ortho_bg_rss - sy_adj * beta_marker).max(0.0) / (df as f64);
                            if !beta_marker.is_finite() || !ve.is_finite() || ve < 0.0 {
                                marker_abs_t[sub_start + local_idx] = 0.0_f64;
                                continue;
                            }
                            marker_abs_t[sub_start + local_idx] =
                                farmcpu_marker_abs_t_from_beta_ve_b22(beta_marker, ve, b22);
                            for slot in 0..k_qtn {
                                let b21_q = b21[q_base + slot];
                                let beta_q = qtn_bg_beta[slot] - b21_q * beta_marker;
                                let diag_q = qtn_diag_ixx[slot] + b21_q * b21_q / b22;
                                let denom = diag_q * ve;
                                if beta_q.is_finite() && denom.is_finite() && denom > 0.0 {
                                    let t2 = (beta_q * beta_q) / denom;
                                    if !t2.is_nan() && t2 > qtn_max_t2[slot] {
                                        qtn_max_t2[slot] = t2;
                                    }
                                }
                            }
                        }
                        sub_start = sub_end;
                    }
                }
                if !is_resident {
                    use_a = !use_a;
                }
                row_start = row_end;
            }
            return Ok((marker_abs_t, qtn_max_t2, t_evaluator));
        } else if let Some(tel) = gpu_telemetry.as_deref_mut() {
            tel.cpu_fallback = tel.cpu_fallback.saturating_add(1);
        }
    }
    let mut scan_reader = packed_source.open_scan_reader()?;
    let mut packed_scratch = Vec::<u8>::new();
    let mut rel_indices_scratch = Vec::<usize>::new();
    let producer_err = std::sync::Arc::new(std::sync::OnceLock::<String>::new());
    let producer_err_bg = std::sync::Arc::clone(&producer_err);
    let mut next_row_start = 0usize;
    let producer = |chunk: &mut FarmcpuScanBlock| -> bool {
        chunk.rows = 0usize;
        if let Err(err) = check_ctrlc() {
            let _ = producer_err_bg.set(err);
            return false;
        }
        if next_row_start >= m {
            return false;
        }
        let row_start = next_row_start;
        let row_end = (row_start + row_block).min(m);
        let n_block = row_end - row_start;
        chunk.row_start = row_start;
        chunk.rows = n_block;
        let geno_slice = &mut chunk.geno_block[..n_block * n];
        let sy_slice = &mut chunk.sy_block[..n_block];
        let ss_slice = &mut chunk.ss_block[..n_block];
        let decode_res = packed_source.decode_scan_block(
            &mut scan_reader,
            &mut packed_scratch,
            &mut rel_indices_scratch,
            n_samples,
            row_flip,
            row_maf,
            impute_major,
            sample_idx,
            full_sample_fast,
            row_indices,
            row_start,
            n_block,
            &y_resid,
            geno_slice,
            sy_slice,
            ss_slice,
            None,
            code4_lut,
            pool.as_ref(),
        );
        if let Err(err) = decode_res {
            let _ = producer_err_bg.set(err);
            chunk.rows = 0usize;
            return false;
        }
        next_row_start = row_end;
        next_row_start < m
    };
    let consumer = |chunk: &mut FarmcpuScanBlock| -> Result<(), String> {
        let row_start = chunk.row_start;
        let n_block = chunk.rows;
        if n_block == 0 {
            return Ok(());
        }
        let row_end = row_start + n_block;
        let geno_slice = &chunk.geno_block[..n_block * n];
        let sy_slice = &chunk.sy_block[..n_block];
        let ss_slice = &chunk.ss_block[..n_block];
        let xs_slice = &mut chunk.xs_block[..n_block * q0];
        let b21_slice = &mut chunk.b21_block[..n_block * q0];
        let _blas_guard = OpenBlasThreadGuard::enter(blas_threads);
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                n_block as CblasInt,
                q0 as CblasInt,
                n as CblasInt,
                1.0_f64,
                geno_slice.as_ptr(),
                n as CblasInt,
                x_flat.as_ptr(),
                q0 as CblasInt,
                0.0_f64,
                xs_slice.as_mut_ptr(),
                q0 as CblasInt,
            );
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                n_block as CblasInt,
                q0 as CblasInt,
                q0 as CblasInt,
                1.0_f64,
                xs_slice.as_ptr(),
                q0 as CblasInt,
                ixx_flat.as_ptr(),
                q0 as CblasInt,
                0.0_f64,
                b21_slice.as_mut_ptr(),
                q0 as CblasInt,
            );
        }

        let abs_t_slice = &mut marker_abs_t[row_start..row_end];
        let block_qtn_max_t2 = if k_qtn > 0 {
            let mut stat_runner = || {
                abs_t_slice
                    .par_iter_mut()
                    .enumerate()
                    .fold(
                        || vec![-1.0_f64; k_qtn],
                        |mut local_qtn_max_t2, (local_idx, abs_t_out)| -> Vec<f64> {
                            let xs = &xs_slice[local_idx * q0..(local_idx + 1) * q0];
                            let b21 = &b21_slice[local_idx * q0..(local_idx + 1) * q0];
                            let b22 = ss_slice[local_idx] - dot(b21, xs);
                            let df = bg_df - 1;
                            if df <= 0 || b22 <= 1e-8 || !b22.is_finite() {
                                *abs_t_out = 0.0_f64;
                                return local_qtn_max_t2;
                            }

                            let sy_adj = sy_slice[local_idx];
                            let beta_marker = sy_adj / b22;
                            let ve = (bg_rss - sy_adj * beta_marker).max(0.0) / (df as f64);
                            if !beta_marker.is_finite() || !ve.is_finite() || ve < 0.0 {
                                *abs_t_out = 0.0_f64;
                                return local_qtn_max_t2;
                            }

                            *abs_t_out =
                                farmcpu_marker_abs_t_from_beta_ve_b22(beta_marker, ve, b22);

                            for slot in 0..k_qtn {
                                let b21_q = b21[q_base + slot];
                                let beta_q = qtn_bg_beta[slot] - b21_q * beta_marker;
                                let diag_q = qtn_diag_ixx[slot] + b21_q * b21_q / b22;
                                let denom = diag_q * ve;
                                if beta_q.is_finite() && denom.is_finite() && denom > 0.0 {
                                    let t2 = (beta_q * beta_q) / denom;
                                    if !t2.is_nan() && t2 > local_qtn_max_t2[slot] {
                                        local_qtn_max_t2[slot] = t2;
                                    }
                                }
                            }
                            local_qtn_max_t2
                        },
                    )
                    .reduce(
                        || vec![-1.0_f64; k_qtn],
                        |mut acc, local| {
                            for (dst, &src) in acc.iter_mut().zip(local.iter()) {
                                if !src.is_nan() && src > *dst {
                                    *dst = src;
                                }
                            }
                            acc
                        },
                    )
            };
            if let Some(p) = &pool {
                p.install(stat_runner)
            } else {
                stat_runner()
            }
        } else {
            let mut stat_runner = || {
                abs_t_slice
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(local_idx, abs_t_out)| {
                        let xs = &xs_slice[local_idx * q0..(local_idx + 1) * q0];
                        let b21 = &b21_slice[local_idx * q0..(local_idx + 1) * q0];
                        let b22 = ss_slice[local_idx] - dot(b21, xs);
                        let df = bg_df - 1;
                        if df <= 0 || b22 <= 1e-8 || !b22.is_finite() {
                            *abs_t_out = 0.0_f64;
                            return;
                        }

                        let sy_adj = sy_slice[local_idx];
                        let beta_marker = sy_adj / b22;
                        let ve = (bg_rss - sy_adj * beta_marker).max(0.0) / (df as f64);
                        if !beta_marker.is_finite() || !ve.is_finite() || ve < 0.0 {
                            *abs_t_out = 0.0_f64;
                            return;
                        }

                        *abs_t_out = farmcpu_marker_abs_t_from_beta_ve_b22(beta_marker, ve, b22);
                    });
            };
            if let Some(p) = &pool {
                p.install(stat_runner);
            } else {
                stat_runner();
            }
            Vec::new()
        };

        for (dst, &src) in qtn_max_t2.iter_mut().zip(block_qtn_max_t2.iter()) {
            if !src.is_nan() && src > *dst {
                *dst = src;
            }
        }
        Ok(())
    };
    crate::pipeline::run_double_buffer(
        2usize,
        || FarmcpuScanBlock::new(row_block, n, q0, 1usize),
        producer,
        consumer,
    )?;
    if let Some(err) = producer_err.get() {
        return Err(err.clone());
    }

    Ok((marker_abs_t, qtn_max_t2, t_evaluator))
}

#[cfg(test)]
fn scan_packed_full_matrix_reduced(
    y: &[f64],
    x_flat: &[f64],
    ixx_flat: &[f64],
    packed_source: &FarmcpuPackedSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    q_base: usize,
    rank_x: usize,
    threads: usize,
    gpu_cache: Option<&FarmcpuGpuResidentCache>,
    gpu_telemetry: Option<&mut FarmcpuGpuTelemetry>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let (marker_abs_t, qtn_max_t2, t_evaluator) = scan_packed_full_matrix_reduced_abs_t(
        y,
        x_flat,
        ixx_flat,
        packed_source,
        n_samples,
        row_flip,
        row_maf,
        row_indices,
        sample_idx,
        q_base,
        rank_x,
        threads,
        gpu_cache,
        gpu_telemetry,
    )?;
    let marker_p = marker_abs_t
        .into_iter()
        .map(|t| {
            let p = t_evaluator.p_two_sided(t);
            if p.is_finite() {
                p.clamp(f64::MIN_POSITIVE, 1.0)
            } else {
                1.0_f64
            }
        })
        .collect();
    let qtn_min_p = qtn_max_t2
        .into_iter()
        .map(|t2| {
            if t2 >= 0.0 {
                if t2.is_infinite() {
                    0.0_f64
                } else {
                    let p_q = t_evaluator.p_two_sided(t2.sqrt());
                    if p_q.is_finite() {
                        p_q
                    } else {
                        1.0_f64
                    }
                }
            } else {
                1.0_f64
            }
        })
        .collect();
    Ok((marker_p, qtn_min_p))
}

#[inline]
fn farmcpu_bim_rows_for_chunk<'a>(
    row_start: usize,
    row_end: usize,
    bim_row_indices: Option<&'a [usize]>,
    packed_row_indices: Option<&'a [usize]>,
) -> Result<Option<&'a [usize]>, String> {
    let selected = bim_row_indices.or(packed_row_indices);
    match selected {
        Some(rows) => rows
            .get(row_start..row_end)
            .map(Some)
            .ok_or_else(|| "FarmCPU BIM row mapping does not cover scan chunk".to_string()),
        None => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn write_farmcpu_packed_main_scan(
    out_writer: AsyncTsvWriter,
    qtn_writer: Option<AsyncTsvWriter>,
    qtn_path_for_err: &str,
    y: &[f64],
    x_qtn: &[f64],
    ixx_flat: &[f64],
    packed_source: &FarmcpuPackedSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_indices: Option<&[usize]>,
    bim_row_indices: Option<&[usize]>,
    sample_idx: &[usize],
    threads: usize,
    scan_progress_callback: Option<&Py<PyAny>>,
    chrom: &CompactChromTable,
    pos: &[i64],
    q_base: usize,
    rank_x: usize,
    qtn_lookup: &HashMap<usize, usize>,
    qtn_estimable: &[bool],
    bim_stream: &mut BimSelectedFieldStream,
    gpu_cache: Option<&FarmcpuGpuResidentCache>,
    mut gpu_telemetry: Option<&mut FarmcpuGpuTelemetry>,
) -> Result<(usize, usize), String> {
    let n = y.len();
    if n == 0 {
        return Err("empty phenotype vector".to_string());
    }
    if sample_idx.len() != n {
        return Err("sample_idx length mismatch".to_string());
    }
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }
    let q0 = x_qtn.len() / n;
    if x_qtn.len() != n * q0 {
        return Err("X shape mismatch".to_string());
    }
    if ixx_flat.len() != q0 * q0 {
        return Err("ixx shape mismatch".to_string());
    }
    let m = chrom.len();
    if pos.len() != m || row_flip.len() != m || row_maf.len() != m {
        return Err("FarmCPU metadata length mismatch during streaming scan".to_string());
    }
    if qtn_estimable.len() != qtn_lookup.len() {
        return Err("FarmCPU QTN estimability length mismatch".to_string());
    }
    if bim_row_indices.map(|v| v.len() != m).unwrap_or(false) {
        return Err(
            "FarmCPU BIM source-row mapping length mismatch during streaming scan".to_string(),
        );
    }

    let bytes_per_snp = (n_samples + 3) / 4;
    if bytes_per_snp == 0 || packed_source.bytes_per_snp() != bytes_per_snp {
        return Err("invalid packed shape".to_string());
    }
    let m_packed = packed_source.m_packed();
    if row_indices
        .map(|v| v.iter().any(|&idx| idx >= m_packed))
        .unwrap_or(false)
    {
        return Err("row_indices out of bounds for packed rows".to_string());
    }
    if rank_x == 0 || rank_x > q0 {
        return Err(format!(
            "invalid FarmCPU background rank: rank={rank_x}, q={q0}"
        ));
    }
    if n <= rank_x + 1 {
        return Err(format!("n too small for LM core: n={n}, rank={rank_x}"));
    }

    let mut xy = vec![0.0_f64; q0];
    for i in 0..n {
        let yi = y[i];
        let row = &x_qtn[i * q0..(i + 1) * q0];
        for j in 0..q0 {
            xy[j] += row[j] * yi;
        }
    }
    let bg_df = (n as i32) - (rank_x as i32);
    if bg_df <= 0 {
        return Err(format!(
            "n too small for FarmCPU background model: n={n}, rank={rank_x}"
        ));
    }
    let mut bg_beta = vec![0.0_f64; q0];
    matvec_into(ixx_flat, q0, &xy, &mut bg_beta);
    let mut y_resid = vec![0.0_f64; n];
    let mut bg_rss = 0.0_f64;
    for i in 0..n {
        let row = &x_qtn[i * q0..(i + 1) * q0];
        let r = y[i] - dot(row, &bg_beta);
        y_resid[i] = r;
        bg_rss += r * r;
    }
    let bg_ve = bg_rss / (bg_df as f64);
    let mut bg_se = vec![f64::NAN; q0];
    let mut bg_pwald = vec![f64::NAN; q0];
    for j in 0..q0 {
        let se = (ixx_flat[j * q0 + j] * bg_ve).sqrt();
        bg_se[j] = se;
        if se.is_finite() && se > 0.0 && bg_beta[j].is_finite() {
            bg_pwald[j] = student_t_p_two_sided(bg_beta[j] / se, bg_df);
        }
    }

    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let code4_lut = &packed_byte_lut().code4;
    let full_sample_fast = is_identity_indices(sample_idx, n_samples);
    let impute_major = farmcpu_raw_major_impute_enabled();
    let blas_threads = farmcpu_scan_blas_threads(threads);
    let row_block = farmcpu_scan_row_block_size(n, m);
    let row_stride = 3usize;
    let t_evaluator = PreparedStudentT::new(bg_df - 1);

    let gpu_rhs_opt = gpu_cache.and_then(|cache| {
        match build_farmcpu_gpu_ortho_rhs(y, x_qtn, ixx_flat, &bg_beta, n, q0, q0, rank_x)
            .ok()
            .and_then(|ortho| {
                let slab_rows = if cache.mat.is_some() {
                    Some(FARMCPU_GPU_SLAB_ROWS.min(m).max(1))
                } else {
                    plan_farmcpu_gpu_stream_rows(
                        &cache.ctx,
                        cache.bytes_per_snp,
                        cache.n_samples,
                        ortho.rhs_cols,
                        m,
                    )
                }?;
                cache
                    .ctx
                    .prepare_rhs_with_sample_idx_f32(
                        &ortho.rhs_sub_f32,
                        cache.n_samples,
                        ortho.rhs_cols,
                        cache.sample_identity,
                        sample_idx,
                    )
                    .ok()
                    .map(|rhs| (ortho, rhs, slab_rows))
            }) {
            Some((ortho, rhs, slab_rows)) => Some((cache, ortho, rhs, slab_rows)),
            None => {
                if let Some(tel) = gpu_telemetry.as_deref_mut() {
                    tel.cpu_fallback = tel.cpu_fallback.saturating_add(1);
                }
                None
            }
        }
    });
    if let Some((cache, ortho, gpu_rhs, gpu_slab_rows)) = gpu_rhs_opt {
        let rhs_cols = ortho.rhs_cols;
        let r_rest = ortho.r_rest;
        let y_scale = ortho.y_scale;
        let ortho_bg_rss = ortho.bg_rss;
        let is_resident = cache.mat.is_some();
        type BimSlab = (usize, usize, Vec<String>, Vec<String>, Vec<String>);
        let (bim_tx, bim_rx) = std::sync::mpsc::sync_channel::<BimSlab>(2);
        let (output_tx, output_rx) = std::sync::mpsc::sync_channel::<FarmcpuOutputBlock>(2);
        // Strict 2-slot recycling pool: exactly 2 host streaming buffers exist at any time.
        let (prep_pair_opt, scan_pair_opt) = if is_resident {
            (None, None)
        } else {
            let (empty_tx, empty_rx) = std::sync::mpsc::sync_channel::<FarmcpuGpuStreamSlot>(2);
            let (full_tx, full_rx) = std::sync::mpsc::sync_channel::<FarmcpuGpuStreamSlot>(2);
            let _ = empty_tx.send(FarmcpuGpuStreamSlot::new(
                gpu_slab_rows,
                cache.bytes_per_snp,
            ));
            let _ = empty_tx.send(FarmcpuGpuStreamSlot::new(
                gpu_slab_rows,
                cache.bytes_per_snp,
            ));
            (Some((empty_rx, full_tx)), Some((empty_tx, full_rx)))
        };
        let qtn_path_for_err_owned = qtn_path_for_err.to_owned();
        let pool_for_out = pool.clone();
        let pool_for_prep = pool.clone();
        let (bim_result, prep_result, scan_result, output_result) = std::thread::scope(|scope| {
            let prep_worker = prep_pair_opt.map(|(empty_rx, full_tx)| {
                scope.spawn(move || -> Result<(), String> {
                    let count_plan = cache
                        .count_plan
                        .as_ref()
                        .ok_or_else(|| "FarmCPU GPU streaming missing count_plan".to_string())?;
                    let mut stream_reader = packed_source.open_scan_reader()?;
                    let mut read_scratch = Vec::<u8>::new();
                    let mut row_start = 0usize;
                    while row_start < m {
                        check_ctrlc()?;
                        let Ok(mut slot) = empty_rx.recv() else {
                            break;
                        };
                        let row_end = (row_start + gpu_slab_rows).min(m);
                        let n_block = row_end - row_start;
                        fill_farmcpu_gpu_stream_slot(
                            &mut slot,
                            packed_source,
                            &mut stream_reader,
                            &mut read_scratch,
                            cache.bytes_per_snp,
                            row_flip,
                            row_maf,
                            row_indices,
                            row_start,
                            n_block,
                            cache.n_active,
                            count_plan,
                            cache.impute_major,
                            pool_for_prep.as_ref(),
                        )?;
                        if full_tx.send(slot).is_err() {
                            break;
                        }
                        row_start = row_end;
                    }
                    Ok(())
                })
            });
            let bim_worker = scope.spawn(move || -> Result<(), String> {
                let mut row_start = 0usize;
                while row_start < m {
                    check_ctrlc()?;
                    let row_end = (row_start + gpu_slab_rows).min(m);
                    let n_block = row_end - row_start;
                    let source_rows_owned;
                    let source_rows_block: &[usize] = if let Some(rows) =
                        farmcpu_bim_rows_for_chunk(
                            row_start,
                            row_end,
                            bim_row_indices,
                            row_indices,
                        )? {
                        rows
                    } else {
                        source_rows_owned = (row_start..row_end).collect::<Vec<usize>>();
                        source_rows_owned.as_slice()
                    };
                    let (snp_block, allele0_block, allele1_block) =
                        bim_stream.read_block(source_rows_block)?;
                    if bim_tx
                        .send((row_start, n_block, snp_block, allele0_block, allele1_block))
                        .is_err()
                    {
                        break;
                    }
                    row_start = row_end;
                }
                Ok(())
            });

            let output_worker = scope.spawn(move || -> Result<usize, String> {
                let mut qtn_rows_written = 0usize;
                let mut text_buf = String::with_capacity(gpu_slab_rows.saturating_mul(128));
                let mut qtn_text_buf_opt = if qtn_writer.is_some() {
                    Some(String::with_capacity(
                        gpu_slab_rows
                            .min(qtn_lookup.len().max(1))
                            .saturating_mul(128),
                    ))
                } else {
                    None
                };
                let mut qtn_dummy_main = String::new();
                let fmt_chunk_rows = 2048usize;
                for block in output_rx {
                    text_buf.clear();
                    let n_chunks = (block.rows + fmt_chunk_rows - 1) / fmt_chunk_rows;
                    let format_parts = || -> Vec<String> {
                        (0..n_chunks)
                            .into_par_iter()
                            .map(|c| {
                                let chunk_start = c * fmt_chunk_rows;
                                let chunk_end = (chunk_start + fmt_chunk_rows).min(block.rows);
                                let mut part = String::with_capacity(
                                    (chunk_end - chunk_start).saturating_mul(112),
                                );
                                for local_idx in chunk_start..chunk_end {
                                    let i = block.row_start + local_idx;
                                    let stat_base = local_idx * row_stride;
                                    append_farmcpu_output_row(
                                        &mut part,
                                        None,
                                        chrom.as_str(i),
                                        pos[i],
                                        &block.snp[local_idx],
                                        &block.allele0[local_idx],
                                        &block.allele1[local_idx],
                                        row_maf[i],
                                        block.miss_counts[local_idx],
                                        n,
                                        block.stats[stat_base],
                                        block.stats[stat_base + 1],
                                        block.stats[stat_base + 2],
                                        None,
                                    );
                                }
                                part
                            })
                            .collect()
                    };
                    let parts = if let Some(p) = &pool_for_out {
                        p.install(format_parts)
                    } else {
                        format_parts()
                    };
                    for part in &parts {
                        text_buf.push_str(part);
                    }
                    if !text_buf.is_empty() {
                        out_writer.send_text(&mut text_buf)?;
                    }
                    if let (Some(q_writer), Some(qtn_text_buf)) =
                        (qtn_writer.as_ref(), qtn_text_buf_opt.as_mut())
                    {
                        qtn_text_buf.clear();
                        let block_end = block.row_start + block.rows;
                        let mut block_qtns: Vec<usize> = qtn_lookup
                            .keys()
                            .copied()
                            .filter(|&i| i >= block.row_start && i < block_end)
                            .collect();
                        block_qtns.sort_unstable();
                        for i in block_qtns {
                            let local_idx = i - block.row_start;
                            let stat_base = local_idx * row_stride;
                            qtn_rows_written = qtn_rows_written.saturating_add(1);
                            let qtn_source =
                                farmcpu_qtn_source_row(i, row_indices, bim_row_indices);
                            qtn_dummy_main.clear();
                            append_farmcpu_output_row(
                                &mut qtn_dummy_main,
                                Some(qtn_text_buf),
                                chrom.as_str(i),
                                pos[i],
                                &block.snp[local_idx],
                                &block.allele0[local_idx],
                                &block.allele1[local_idx],
                                row_maf[i],
                                block.miss_counts[local_idx],
                                n,
                                block.stats[stat_base],
                                block.stats[stat_base + 1],
                                block.stats[stat_base + 2],
                                qtn_source,
                            );
                        }
                        if !qtn_text_buf.is_empty() {
                            q_writer
                                .send_text(qtn_text_buf)
                                .map_err(|e| format!("{qtn_path_for_err_owned}: {e}"))?;
                        }
                    }
                }
                out_writer.finish()?;
                if let Some(q_writer) = qtn_writer {
                    q_writer
                        .finish()
                        .map_err(|e| format!("{qtn_path_for_err_owned}: {e}"))?;
                }
                Ok(qtn_rows_written)
            });

            let scan_res: Result<(), String> = (|| {
                let mut gx_f32 = vec![0.0_f32; gpu_slab_rows.saturating_mul(rhs_cols)];
                let mut stats_buf = vec![f64::NAN; gpu_slab_rows.saturating_mul(row_stride)];
                let mut fb_reader: Option<PackedBedSourceReader> = None;
                let mut fb_packed_scratch = Vec::<u8>::new();
                let mut fb_rel_scratch = Vec::<usize>::new();
                let mut fb_block: Option<FarmcpuScanBlock> = None;

                let (empty_tx_opt, full_rx_opt) = match scan_pair_opt {
                    Some((tx, rx)) => (Some(tx), Some(rx)),
                    None => (None, None),
                };
                for (row_start, n_block, snp_block, allele0_block, allele1_block) in bim_rx {
                    check_ctrlc()?;
                    let row_end = row_start + n_block;
                    let gx_slice = &mut gx_f32[..n_block.saturating_mul(rhs_cols)];
                    let stats_slice = &mut stats_buf[..n_block.saturating_mul(row_stride)];
                    let stream_slot_opt = if let Some(ref rx) = full_rx_opt {
                        let slot = rx.recv().map_err(|_| {
                            "FarmCPU GPU stream prep worker terminated early".to_string()
                        })?;
                        if slot.row_start != row_start || slot.n_block != n_block {
                            return Err(format!(
                                "FarmCPU GPU stream slot mismatch: got {}..{}, expected {}..{}",
                                slot.row_start,
                                slot.row_start + slot.n_block,
                                row_start,
                                row_end
                            ));
                        }
                        Some(slot)
                    } else {
                        None
                    };
                    let gpu_t0 = Instant::now();
                    let gpu_ok = if let Some(ref mat) = cache.mat {
                        cache
                            .ctx
                            .gemm_fwd_resident_slice_f32(
                                mat, row_start, n_block, &gpu_rhs, gx_slice,
                            )
                            .is_ok()
                    } else if let Some(ref slot) = stream_slot_opt {
                        cache
                            .ctx
                            .gemm_fwd_f32(
                                &slot.packed[..n_block.saturating_mul(cache.bytes_per_snp)],
                                cache.bytes_per_snp,
                                None,
                                &slot.lut4[..n_block.saturating_mul(4)],
                                n_block,
                                cache.n_samples,
                                &gpu_rhs,
                                gx_slice,
                            )
                            .is_ok()
                    } else {
                        false
                    };
                    let gpu_elapsed = gpu_t0.elapsed().as_secs_f64();
                    if gpu_ok {
                        if let Some(tel) = gpu_telemetry.as_deref_mut() {
                            if is_resident {
                                tel.resident_ok = tel.resident_ok.saturating_add(1);
                            } else {
                                tel.stream_ok = tel.stream_ok.saturating_add(1);
                            }
                            tel.gpu_secs += gpu_elapsed;
                        }
                        let stats_t0 = Instant::now();
                        let ss_slice: &[f64] = if let Some(ref slot) = stream_slot_opt {
                            &slot.ss_centered_f64[..n_block]
                        } else {
                            &cache.ss_centered_f64[row_start..row_end]
                        };
                        let mut run_stats = || -> Vec<usize> {
                            stats_slice
                                .par_chunks_mut(row_stride)
                                .enumerate()
                                .fold(
                                    Vec::<usize>::new,
                                    |mut local_boundary, (local_idx, stat_out)| {
                                        let gx_row = &gx_slice
                                            [local_idx * rhs_cols..(local_idx + 1) * rhs_cols];
                                        let mut proj_sq = 0.0_f64;
                                        for c in 0..r_rest {
                                            let v = gx_row[1 + c] as f64;
                                            proj_sq += v * v;
                                        }
                                        let ss = ss_slice[local_idx];
                                        let b22 = ss - proj_sq;
                                        let df_row = bg_df - 1;
                                        if df_row <= 0
                                            || !b22.is_finite()
                                            || b22 <= 1e-8
                                            || (ss > 0.0 && b22 <= 1e-4 * ss)
                                        {
                                            local_boundary.push(local_idx);
                                            stat_out[0] = f64::NAN;
                                            stat_out[1] = f64::NAN;
                                            stat_out[2] = f64::NAN;
                                            return local_boundary;
                                        }
                                        let sy_resid = (gx_row[0] as f64) * y_scale;
                                        let beta = sy_resid / b22;
                                        let rss_full = (ortho_bg_rss - sy_resid * beta).max(0.0);
                                        let ve = rss_full / (df_row as f64);
                                        let se = (ve / b22).sqrt();
                                        if !beta.is_finite() || !se.is_finite() || se <= 0.0 {
                                            stat_out[0] = f64::NAN;
                                            stat_out[1] = f64::NAN;
                                            stat_out[2] = f64::NAN;
                                            return local_boundary;
                                        }
                                        stat_out[0] = beta;
                                        stat_out[1] = se;
                                        stat_out[2] = t_evaluator.p_two_sided(beta / se);
                                        local_boundary
                                    },
                                )
                                .reduce(Vec::new, |mut acc, loc| {
                                    acc.extend(loc);
                                    acc
                                })
                        };
                        let mut boundary_local = if let Some(p) = &pool {
                            p.install(run_stats)
                        } else {
                            run_stats()
                        };
                        if !qtn_lookup.is_empty() {
                            boundary_local.retain(|&l| !qtn_lookup.contains_key(&(row_start + l)));
                        }
                        if !boundary_local.is_empty() {
                            if let Some(tel) = gpu_telemetry.as_deref_mut() {
                                tel.boundary_rows = tel
                                    .boundary_rows
                                    .saturating_add(boundary_local.len() as u64);
                            }
                            let boundary_global: Vec<usize> =
                                boundary_local.iter().map(|&l| row_start + l).collect();
                            let decoded = packed_source.decode_rows_to_sample_major(
                                &boundary_global,
                                row_indices,
                                sample_idx,
                                row_flip,
                                row_maf,
                            )?;
                            let k_b = boundary_local.len();
                            let mut xs_buf = vec![0.0_f64; q0];
                            let mut b21_buf = vec![0.0_f64; q0];
                            for (col_pos, &local_idx) in boundary_local.iter().enumerate() {
                                xs_buf.fill(0.0);
                                let mut sy_resid = 0.0_f64;
                                let mut ss = 0.0_f64;
                                for i in 0..n {
                                    let gv = decoded[i * k_b + col_pos];
                                    sy_resid += gv * ortho.y_resid[i];
                                    ss += gv * gv;
                                    let xrow = &x_qtn[i * q0..(i + 1) * q0];
                                    for j in 0..q0 {
                                        xs_buf[j] += xrow[j] * gv;
                                    }
                                }
                                xs_t_ixx_into(&xs_buf, ixx_flat, q0, &mut b21_buf);
                                let b22 = ss - dot(&b21_buf, &xs_buf);
                                let df_row = bg_df - 1;
                                let stat_base = local_idx * row_stride;
                                if df_row <= 0 || b22 <= 1e-8 || !b22.is_finite() {
                                    stats_slice[stat_base] = f64::NAN;
                                    stats_slice[stat_base + 1] = f64::NAN;
                                    stats_slice[stat_base + 2] = f64::NAN;
                                    continue;
                                }
                                let beta = sy_resid / b22;
                                let rss_full = (ortho_bg_rss - sy_resid * beta).max(0.0);
                                let ve = rss_full / (df_row as f64);
                                let se = (ve / b22).sqrt();
                                if !beta.is_finite() || !se.is_finite() || se <= 0.0 {
                                    stats_slice[stat_base] = f64::NAN;
                                    stats_slice[stat_base + 1] = f64::NAN;
                                    stats_slice[stat_base + 2] = f64::NAN;
                                    continue;
                                }
                                stats_slice[stat_base] = beta;
                                stats_slice[stat_base + 1] = se;
                                stats_slice[stat_base + 2] = t_evaluator.p_two_sided(beta / se);
                            }
                        }
                        if let Some(tel) = gpu_telemetry.as_deref_mut() {
                            tel.stats_secs += stats_t0.elapsed().as_secs_f64();
                        }
                    } else {
                        if let Some(tel) = gpu_telemetry.as_deref_mut() {
                            tel.cpu_fallback = tel.cpu_fallback.saturating_add(1);
                        }
                        if fb_reader.is_none() {
                            fb_reader = packed_source.open_scan_reader()?;
                        }
                        let fb_chunk = fb_block.get_or_insert_with(|| {
                            FarmcpuScanBlock::new(row_block.max(1), n, q0, row_stride)
                        });
                        let mut sub_start = row_start;
                        while sub_start < row_end {
                            let sub_end = (sub_start + row_block).min(row_end);
                            let sub_n = sub_end - sub_start;
                            let geno_slice = &mut fb_chunk.geno_block[..sub_n * n];
                            let sy_slice = &mut fb_chunk.sy_block[..sub_n];
                            let ss_slice = &mut fb_chunk.ss_block[..sub_n];
                            packed_source.decode_scan_block(
                                &mut fb_reader,
                                &mut fb_packed_scratch,
                                &mut fb_rel_scratch,
                                n_samples,
                                row_flip,
                                row_maf,
                                impute_major,
                                sample_idx,
                                full_sample_fast,
                                row_indices,
                                sub_start,
                                sub_n,
                                &y_resid,
                                geno_slice,
                                sy_slice,
                                ss_slice,
                                None,
                                code4_lut,
                                pool.as_ref(),
                            )?;
                            let xs_slice = &mut fb_chunk.xs_block[..sub_n * q0];
                            let b21_slice = &mut fb_chunk.b21_block[..sub_n * q0];
                            {
                                let _blas_guard = OpenBlasThreadGuard::enter(blas_threads);
                                unsafe {
                                    cblas_dgemm_dispatch(
                                        CBLAS_ROW_MAJOR,
                                        CBLAS_NO_TRANS,
                                        CBLAS_NO_TRANS,
                                        sub_n as CblasInt,
                                        q0 as CblasInt,
                                        n as CblasInt,
                                        1.0_f64,
                                        geno_slice.as_ptr(),
                                        n as CblasInt,
                                        x_qtn.as_ptr(),
                                        q0 as CblasInt,
                                        0.0_f64,
                                        xs_slice.as_mut_ptr(),
                                        q0 as CblasInt,
                                    );
                                    cblas_dgemm_dispatch(
                                        CBLAS_ROW_MAJOR,
                                        CBLAS_NO_TRANS,
                                        CBLAS_NO_TRANS,
                                        sub_n as CblasInt,
                                        q0 as CblasInt,
                                        q0 as CblasInt,
                                        1.0_f64,
                                        xs_slice.as_ptr(),
                                        q0 as CblasInt,
                                        ixx_flat.as_ptr(),
                                        q0 as CblasInt,
                                        0.0_f64,
                                        b21_slice.as_mut_ptr(),
                                        q0 as CblasInt,
                                    );
                                }
                            }
                            for local_sub in 0..sub_n {
                                let local_idx = (sub_start - row_start) + local_sub;
                                let idx = sub_start + local_sub;
                                let stat_base = local_idx * row_stride;
                                if qtn_lookup.contains_key(&idx) {
                                    stats_slice[stat_base] = f64::NAN;
                                    stats_slice[stat_base + 1] = f64::NAN;
                                    stats_slice[stat_base + 2] = f64::NAN;
                                    continue;
                                }
                                let xs = &xs_slice[local_sub * q0..(local_sub + 1) * q0];
                                let b21 = &b21_slice[local_sub * q0..(local_sub + 1) * q0];
                                let b22 = ss_slice[local_sub] - dot(b21, xs);
                                let df_row = bg_df - 1;
                                if df_row <= 0 || b22 <= 1e-8 || !b22.is_finite() {
                                    stats_slice[stat_base] = f64::NAN;
                                    stats_slice[stat_base + 1] = f64::NAN;
                                    stats_slice[stat_base + 2] = f64::NAN;
                                    continue;
                                }
                                let sy_resid = sy_slice[local_sub];
                                let beta = sy_resid / b22;
                                let rss_full = (bg_rss - (sy_resid * sy_resid / b22)).max(0.0);
                                let ve = rss_full / (df_row as f64);
                                let se = (ve / b22).sqrt();
                                if !beta.is_finite() || !se.is_finite() || se <= 0.0 {
                                    stats_slice[stat_base] = f64::NAN;
                                    stats_slice[stat_base + 1] = f64::NAN;
                                    stats_slice[stat_base + 2] = f64::NAN;
                                    continue;
                                }
                                stats_slice[stat_base] = beta;
                                stats_slice[stat_base + 1] = se;
                                stats_slice[stat_base + 2] = t_evaluator.p_two_sided(beta / se);
                            }
                            sub_start = sub_end;
                        }
                    }

                    for local_idx in 0..n_block {
                        let stat_base = local_idx * row_stride;
                        if !stats_slice[stat_base + 2].is_finite() {
                            stats_slice[stat_base + 2] = 1.0;
                        }
                    }
                    for (&i, &j) in qtn_lookup.iter() {
                        if i >= row_start && i < row_end {
                            let stat_base = (i - row_start) * row_stride;
                            let coef_idx = q_base + j;
                            if coef_idx < q0 && qtn_estimable[j] {
                                let beta = bg_beta[coef_idx];
                                let se = bg_se[coef_idx];
                                stats_slice[stat_base] = beta;
                                stats_slice[stat_base + 1] = se;
                                stats_slice[stat_base + 2] =
                                    sanitize_assoc_pvalue(beta, se, bg_pwald[coef_idx]);
                            } else {
                                stats_slice[stat_base] = f64::NAN;
                                stats_slice[stat_base + 1] = f64::NAN;
                                stats_slice[stat_base + 2] = 1.0;
                            }
                        }
                    }

                    let miss_counts: Vec<usize> = if let Some(slot) = stream_slot_opt {
                        let out: Vec<usize> = slot.miss_count[..n_block]
                            .iter()
                            .map(|&v| v as usize)
                            .collect();
                        if let Some(ref tx) = empty_tx_opt {
                            let _ = tx.send(slot);
                        }
                        out
                    } else {
                        cache.miss_count[row_start..row_end]
                            .iter()
                            .map(|&v| v as usize)
                            .collect()
                    };
                    let block = FarmcpuOutputBlock {
                        row_start,
                        rows: n_block,
                        snp: snp_block,
                        allele0: allele0_block,
                        allele1: allele1_block,
                        miss_counts,
                        stats: stats_slice.to_vec(),
                    };
                    output_tx
                        .send(block)
                        .map_err(|e| format!("queue FarmCPU output block: {e}"))?;
                    if let Some(cb) = scan_progress_callback {
                        Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            cb.call1(py2, (row_end, m))?;
                            Ok(())
                        })
                        .map_err(|e| e.to_string())?;
                    }
                }
                drop(empty_tx_opt);
                drop(full_rx_opt);
                drop(output_tx);
                Ok(())
            })();

            let bim_res = bim_worker
                .join()
                .map_err(|_| "FarmCPU BIM worker panicked".to_string())
                .and_then(|r| r);
            let prep_res = match prep_worker {
                Some(h) => h
                    .join()
                    .map_err(|_| "FarmCPU GPU stream prep worker panicked".to_string())
                    .and_then(|r| r),
                None => Ok(()),
            };
            let output_res = output_worker
                .join()
                .map_err(|_| "FarmCPU output worker panicked".to_string())
                .and_then(|r| r);
            (bim_res, prep_res, scan_res, output_res)
        });
        let qtn_rows_written = output_result?;
        scan_result?;
        prep_result?;
        bim_result?;
        return Ok((m, qtn_rows_written));
    }
    let mut scan_reader = packed_source.open_scan_reader()?;
    let mut packed_scratch = Vec::<u8>::new();
    let mut rel_indices_scratch = Vec::<usize>::new();
    let producer_err = std::sync::Arc::new(std::sync::OnceLock::<String>::new());
    let producer_err_bg = std::sync::Arc::clone(&producer_err);
    let mut next_row_start = 0usize;
    let producer = |chunk: &mut FarmcpuScanBlock| -> bool {
        chunk.rows = 0usize;
        if let Err(err) = check_ctrlc() {
            let _ = producer_err_bg.set(err);
            return false;
        }
        if next_row_start >= m {
            return false;
        }
        let row_start = next_row_start;
        let row_end = (row_start + row_block).min(m);
        let n_block = row_end - row_start;
        chunk.row_start = row_start;
        chunk.rows = n_block;
        let geno_slice = &mut chunk.geno_block[..n_block * n];
        let sy_slice = &mut chunk.sy_block[..n_block];
        let ss_slice = &mut chunk.ss_block[..n_block];
        let miss_slice = &mut chunk.miss_block[..n_block];
        let decode_res = packed_source.decode_scan_block(
            &mut scan_reader,
            &mut packed_scratch,
            &mut rel_indices_scratch,
            n_samples,
            row_flip,
            row_maf,
            impute_major,
            sample_idx,
            full_sample_fast,
            row_indices,
            row_start,
            n_block,
            &y_resid,
            geno_slice,
            sy_slice,
            ss_slice,
            Some(miss_slice),
            code4_lut,
            pool.as_ref(),
        );
        if let Err(err) = decode_res {
            let _ = producer_err_bg.set(err);
            chunk.rows = 0usize;
            return false;
        }
        next_row_start = row_end;
        next_row_start < m
    };
    let (output_tx, output_rx) = std::sync::mpsc::sync_channel::<FarmcpuOutputBlock>(2);
    let output_tx_consumer = output_tx.clone();
    drop(output_tx);
    let qtn_path_for_err_owned = qtn_path_for_err.to_owned();
    let pool_for_consumer = pool.as_ref();
    let consumer = move |chunk: &mut FarmcpuScanBlock| -> Result<(), String> {
        let row_start = chunk.row_start;
        let n_block = chunk.rows;
        if n_block == 0 {
            return Ok(());
        }
        let row_end = row_start + n_block;
        let geno_slice = &chunk.geno_block[..n_block * n];
        let sy_slice = &chunk.sy_block[..n_block];
        let ss_slice = &chunk.ss_block[..n_block];
        let xs_slice = &mut chunk.xs_block[..n_block * q0];
        let b21_slice = &mut chunk.b21_block[..n_block * q0];
        let stats_slice = &mut chunk.stat_block[..n_block * row_stride];
        let source_rows_owned;
        let source_rows_block: &[usize] = if let Some(rows) =
            farmcpu_bim_rows_for_chunk(row_start, row_end, bim_row_indices, row_indices)?
        {
            rows
        } else {
            source_rows_owned = (row_start..row_end).collect::<Vec<usize>>();
            source_rows_owned.as_slice()
        };
        let (snp_block, allele0_block, allele1_block) = bim_stream.read_block(source_rows_block)?;
        let _blas_guard = OpenBlasThreadGuard::enter(blas_threads);
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                n_block as CblasInt,
                q0 as CblasInt,
                n as CblasInt,
                1.0_f64,
                geno_slice.as_ptr(),
                n as CblasInt,
                x_qtn.as_ptr(),
                q0 as CblasInt,
                0.0_f64,
                xs_slice.as_mut_ptr(),
                q0 as CblasInt,
            );
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                n_block as CblasInt,
                q0 as CblasInt,
                q0 as CblasInt,
                1.0_f64,
                xs_slice.as_ptr(),
                q0 as CblasInt,
                ixx_flat.as_ptr(),
                q0 as CblasInt,
                0.0_f64,
                b21_slice.as_mut_ptr(),
                q0 as CblasInt,
            );
        }

        let mut stat_runner = || {
            stats_slice
                .par_chunks_mut(row_stride)
                .enumerate()
                .for_each(|(local_idx, stat_out)| {
                    let idx = row_start + local_idx;
                    if qtn_lookup.contains_key(&idx) {
                        stat_out[0] = f64::NAN;
                        stat_out[1] = f64::NAN;
                        stat_out[2] = f64::NAN;
                        return;
                    }
                    let xs = &xs_slice[local_idx * q0..(local_idx + 1) * q0];
                    let b21 = &b21_slice[local_idx * q0..(local_idx + 1) * q0];
                    let b22 = ss_slice[local_idx] - dot(b21, xs);
                    let df_row = bg_df - 1;
                    if df_row <= 0 || b22 <= 1e-8 || !b22.is_finite() {
                        stat_out[0] = f64::NAN;
                        stat_out[1] = f64::NAN;
                        stat_out[2] = f64::NAN;
                        return;
                    }
                    let sy_resid = sy_slice[local_idx];
                    let beta = sy_resid / b22;
                    let rss_full = (bg_rss - (sy_resid * sy_resid / b22)).max(0.0);
                    let ve = rss_full / (df_row as f64);
                    let se = (ve / b22).sqrt();
                    if !beta.is_finite() || !se.is_finite() || se <= 0.0 {
                        stat_out[0] = f64::NAN;
                        stat_out[1] = f64::NAN;
                        stat_out[2] = f64::NAN;
                        return;
                    }
                    let t = beta / se;
                    stat_out[0] = beta;
                    stat_out[1] = se;
                    stat_out[2] = student_t_p_two_sided(t, df_row);
                });
        };
        if let Some(p) = pool_for_consumer {
            p.install(&mut stat_runner);
        } else {
            stat_runner();
        }

        for local_idx in 0..n_block {
            let i = row_start + local_idx;
            let stat_base = local_idx * row_stride;
            let mut beta = stats_slice[stat_base];
            let mut se = stats_slice[stat_base + 1];
            let mut pwald = stats_slice[stat_base + 2];
            if !pwald.is_finite() {
                pwald = 1.0;
            }
            if let Some(&j) = qtn_lookup.get(&i) {
                let coef_idx = q_base + j;
                if coef_idx < q0 && qtn_estimable[j] {
                    beta = bg_beta[coef_idx];
                    se = bg_se[coef_idx];
                    pwald = sanitize_assoc_pvalue(beta, se, bg_pwald[coef_idx]);
                } else {
                    beta = f64::NAN;
                    se = f64::NAN;
                    pwald = 1.0;
                }
            }
            stats_slice[stat_base] = beta;
            stats_slice[stat_base + 1] = se;
            stats_slice[stat_base + 2] = pwald;
        }

        let block = FarmcpuOutputBlock {
            row_start,
            rows: n_block,
            snp: snp_block,
            allele0: allele0_block,
            allele1: allele1_block,
            miss_counts: chunk.miss_block[..n_block].to_vec(),
            stats: stats_slice.to_vec(),
        };
        output_tx_consumer
            .send(block)
            .map_err(|e| format!("queue FarmCPU output block: {e}"))?;
        if let Some(cb) = scan_progress_callback {
            Python::attach(|py2| -> PyResult<()> {
                py2.check_signals()?;
                cb.call1(py2, (row_end, m))?;
                Ok(())
            })
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    };
    let (scan_result, output_result) = std::thread::scope(|scope| {
        let output_worker = scope.spawn(move || -> Result<usize, String> {
            let mut qtn_rows_written = 0usize;
            let mut text_buf = String::with_capacity(row_block.saturating_mul(128));
            let mut qtn_text_buf_opt = if qtn_writer.is_some() {
                Some(String::with_capacity(
                    row_block.min(qtn_lookup.len().max(1)).saturating_mul(128),
                ))
            } else {
                None
            };

            for block in output_rx {
                text_buf.clear();
                if let Some(qtn_text_buf) = qtn_text_buf_opt.as_mut() {
                    qtn_text_buf.clear();
                }
                for local_idx in 0..block.rows {
                    let i = block.row_start + local_idx;
                    let stat_base = local_idx * row_stride;
                    let qtn_source = if qtn_text_buf_opt.is_some() && qtn_lookup.contains_key(&i) {
                        qtn_rows_written = qtn_rows_written.saturating_add(1);
                        farmcpu_qtn_source_row(i, row_indices, bim_row_indices)
                    } else {
                        None
                    };
                    append_farmcpu_output_row(
                        &mut text_buf,
                        qtn_text_buf_opt.as_mut(),
                        chrom.as_str(i),
                        pos[i],
                        &block.snp[local_idx],
                        &block.allele0[local_idx],
                        &block.allele1[local_idx],
                        row_maf[i],
                        block.miss_counts[local_idx],
                        n,
                        block.stats[stat_base],
                        block.stats[stat_base + 1],
                        block.stats[stat_base + 2],
                        qtn_source,
                    );
                }

                if !text_buf.is_empty() {
                    out_writer.send_text(&mut text_buf)?;
                }
                if let (Some(q_writer), Some(qtn_text_buf)) =
                    (qtn_writer.as_ref(), qtn_text_buf_opt.as_mut())
                {
                    if !qtn_text_buf.is_empty() {
                        q_writer
                            .send_text(qtn_text_buf)
                            .map_err(|e| format!("{qtn_path_for_err_owned}: {e}"))?;
                    }
                }
            }

            out_writer.finish()?;
            if let Some(q_writer) = qtn_writer {
                q_writer
                    .finish()
                    .map_err(|e| format!("{qtn_path_for_err_owned}: {e}"))?;
            }
            Ok(qtn_rows_written)
        });

        let scan_result = crate::pipeline::run_double_buffer(
            2usize,
            || FarmcpuScanBlock::new(row_block, n, q0, row_stride),
            producer,
            consumer,
        );
        let output_result = output_worker
            .join()
            .map_err(|_| "FarmCPU output worker panicked".to_string())
            .and_then(|result| result);
        (scan_result, output_result)
    });

    let qtn_rows_written = output_result?;
    scan_result?;
    if let Some(err) = producer_err.get() {
        return Err(err.clone());
    }

    Ok((m, qtn_rows_written))
}

fn write_farmcpu_pseudo_qtn_only(
    out_tsv: &str,
    y: &[f64],
    x_qtn: &[f64],
    ixx_flat: &[f64],
    rank_x: usize,
    q_base: usize,
    qtn_idx: &[usize],
    qtn_estimable: &[bool],
    chrom: &[String],
    pos: &[i64],
    snp: &[String],
    allele0: &[String],
    allele1: &[String],
    row_maf: &[f32],
    miss_counts: &[usize],
    source_rows: &[usize],
) -> Result<usize, String> {
    let n = y.len();
    if n == 0 {
        return Err("empty phenotype vector".to_string());
    }
    let q0 = x_qtn.len() / n;
    if x_qtn.len() != n * q0 {
        return Err("X shape mismatch".to_string());
    }
    if ixx_flat.len() != q0 * q0 {
        return Err("ixx shape mismatch".to_string());
    }
    let k_qtn = qtn_idx.len();
    if chrom.len() != k_qtn
        || qtn_estimable.len() != k_qtn
        || pos.len() != k_qtn
        || snp.len() != k_qtn
        || allele0.len() != k_qtn
        || allele1.len() != k_qtn
        || row_maf.len() != k_qtn
        || miss_counts.len() != k_qtn
        || source_rows.len() != k_qtn
    {
        return Err("FarmCPU pseudo-QTN metadata length mismatch".to_string());
    }

    let mut xy = vec![0.0_f64; q0];
    for i in 0..n {
        let yi = y[i];
        let row = &x_qtn[i * q0..(i + 1) * q0];
        for j in 0..q0 {
            xy[j] += row[j] * yi;
        }
    }
    let yy: f64 = y.iter().map(|v| v * v).sum();
    if rank_x == 0 || rank_x > q0 {
        return Err(format!(
            "invalid FarmCPU background rank: rank={rank_x}, q={q0}"
        ));
    }
    let bg_df = (n as i32) - (rank_x as i32);
    if bg_df <= 0 {
        return Err(format!(
            "n too small for FarmCPU background model: n={n}, rank={rank_x}"
        ));
    }
    let mut bg_beta = vec![0.0_f64; q0];
    matvec_into(ixx_flat, q0, &xy, &mut bg_beta);
    let bg_rss = (yy - dot(&bg_beta, &xy)).max(0.0);
    let bg_ve = bg_rss / (bg_df as f64);

    let writer = AsyncTsvWriter::with_config(
        out_tsv,
        b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\tsource_row\n",
        16 * 1024 * 1024,
        4,
    )?;
    let mut text_buf = String::with_capacity(k_qtn.max(1) * 128);
    for j in 0..k_qtn {
        let coef_idx = q_base + j;
        let (beta, se, pwald) = if coef_idx < q0 && qtn_estimable[j] {
            let se = (ixx_flat[coef_idx * q0 + coef_idx] * bg_ve).sqrt();
            let pwald = if se.is_finite() && se > 0.0 && bg_beta[coef_idx].is_finite() {
                student_t_p_two_sided(bg_beta[coef_idx] / se, bg_df)
            } else {
                1.0_f64
            };
            (
                bg_beta[coef_idx],
                se,
                sanitize_assoc_pvalue(bg_beta[coef_idx], se, pwald),
            )
        } else {
            (f64::NAN, f64::NAN, 1.0_f64)
        };
        let chisq = chisq_from_beta_se_and_optional_plrt(beta, se, None);
        let chisq_txt = format_chisq_value(chisq);
        let _ = write!(
            text_buf,
            "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4e}\t{}\n",
            chrom[j],
            pos[j],
            snp[j],
            allele0[j],
            allele1[j],
            row_maf[j],
            miss_counts[j] as f64 / n as f64,
            beta,
            se,
            chisq_txt,
            pwald,
            source_rows[j]
        );
    }
    if !text_buf.is_empty() {
        writer.send(text_buf.into_bytes())?;
    }
    writer.finish()?;
    Ok(k_qtn)
}

#[pyfunction]
#[pyo3(signature = (
    y,
    x_cov,
    packed,
    n_samples,
    row_flip,
    row_maf,
    row_missing,
    out_tsv,
    sample_indices=None,
    row_indices=None,
    source_row_indices=None,
    threshold=1e-6,
    max_iter=30,
    qtn_bound=None,
    nbin=5,
    szbin=vec![5e5, 5e6, 5e7],
    threads=0,
    stage1_progress_callback=None,
    progress_callback=None,
    pseudo_tsv=None,
    bed_prefix=None,
    raw=true,
    skip_main_scan=false
))]
pub fn farmcpu_packed_to_tsv(
    py: Python<'_>,
    y: PyReadonlyArray1<'_, f64>,
    x_cov: PyReadonlyArray2<'_, f64>,
    packed: Option<PyReadonlyArray2<'_, u8>>,
    n_samples: usize,
    row_flip: PyReadonlyArray1<'_, bool>,
    row_maf: PyReadonlyArray1<'_, f32>,
    row_missing: PyReadonlyArray1<'_, f32>,
    out_tsv: &str,
    sample_indices: Option<PyReadonlyArray1<'_, i64>>,
    row_indices: Option<PyReadonlyArray1<'_, i64>>,
    source_row_indices: Option<PyReadonlyArray1<'_, i64>>,
    threshold: f64,
    max_iter: usize,
    qtn_bound: Option<usize>,
    nbin: usize,
    szbin: Vec<f64>,
    threads: usize,
    stage1_progress_callback: Option<Py<PyAny>>,
    progress_callback: Option<Py<PyAny>>,
    pseudo_tsv: Option<&str>,
    bed_prefix: Option<&str>,
    raw: bool,
    skip_main_scan: bool,
) -> PyResult<(usize, usize, usize, f64, f64)> {
    if !raw {
        return Err(PyValueError::new_err(
            "raw=False unified FarmCPU route is retired; use the classic route (raw=True)",
        ));
    }
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("n_samples must be > 0"));
    }
    if !(threshold.is_finite() && threshold > 0.0) {
        return Err(PyRuntimeError::new_err("threshold must be finite and > 0"));
    }
    let y = y.as_slice()?;
    let n = y.len();
    if n == 0 {
        return Err(PyRuntimeError::new_err("empty phenotype vector"));
    }

    let x_cov_arr = x_cov.as_array();
    if x_cov_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err("x_cov must be 2D (n, p_cov)"));
    }
    if x_cov_arr.shape()[0] != n {
        return Err(PyRuntimeError::new_err(format!(
            "x_cov rows mismatch: got {}, expected n={n}",
            x_cov_arr.shape()[0]
        )));
    }
    let p_cov = x_cov_arr.shape()[1];
    let q_base = 1 + p_cov; // intercept + covariates

    let sample_idx: Vec<usize> = if let Some(sidx) = sample_indices {
        parse_index_vec_i64(sidx.as_slice()?, n_samples, "sample_indices")?
    } else {
        (0..n_samples).collect()
    };
    if sample_idx.len() != n {
        return Err(PyRuntimeError::new_err(format!(
            "sample_indices length mismatch: got {}, expected len(y)={n}",
            sample_idx.len()
        )));
    }

    let expected_bps = (n_samples + 3) / 4;
    let (packed_flat_owner, stream_source_opt, m_packed, bytes_per_snp): (
        Option<Cow<'_, [u8]>>,
        Option<FarmcpuPackedSource<'static>>,
        usize,
        usize,
    ) = if let Some(ref packed_ro) = packed {
        let packed_arr = packed_ro.as_array();
        if packed_arr.ndim() != 2 {
            return Err(PyRuntimeError::new_err(
                "packed must be 2D (m, bytes_per_snp)",
            ));
        }
        let m_packed = packed_arr.shape()[0];
        let bytes_per_snp = packed_arr.shape()[1];
        if bytes_per_snp != expected_bps {
            return Err(PyRuntimeError::new_err(format!(
                "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps}"
            )));
        }
        let flat: Cow<'_, [u8]> = match crate::stats_common::array_standard_slice(packed_ro) {
            Ok(s) => {
                farmcpu_emit_mem_debug(
                    "farmcpu_packed_to_tsv/packed_slice",
                    &format!(
                        "mode=borrowed rows={m_packed} bytes_per_snp={bytes_per_snp} packed_bytes={}",
                        format_bytes(s.len() as u64),
                    ),
                );
                Cow::Borrowed(s)
            }
            Err(_) => {
                farmcpu_emit_mem_debug(
                    "farmcpu_packed_to_tsv/packed_slice",
                    &format!("mode=owned_copy_start rows={m_packed} bytes_per_snp={bytes_per_snp}"),
                );
                let owned: Vec<u8> = packed_arr.iter().copied().collect();
                farmcpu_emit_mem_debug(
                    "farmcpu_packed_to_tsv/packed_slice",
                    &format!(
                        "mode=owned_copy_done packed_bytes={}",
                        format_bytes(owned.len() as u64)
                    ),
                );
                Cow::Owned(owned)
            }
        };
        if flat.len() != m_packed * bytes_per_snp {
            return Err(PyRuntimeError::new_err("invalid packed flattened length"));
        }
        (Some(flat), None, m_packed, bytes_per_snp)
    } else {
        let prefix_str = bed_prefix
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                PyRuntimeError::new_err(
                    "FarmCPU streaming mode (packed=None) requires non-empty bed_prefix",
                )
            })?;
        let src =
            FarmcpuPackedSource::stream(prefix_str, n_samples).map_err(PyRuntimeError::new_err)?;
        let m_packed = src.m_packed();
        let bytes_per_snp = src.bytes_per_snp();
        if bytes_per_snp != expected_bps {
            return Err(PyRuntimeError::new_err(format!(
                "stream source bytes_per_snp mismatch: got {bytes_per_snp}, expected {expected_bps}"
            )));
        }
        farmcpu_emit_mem_debug(
            "farmcpu_packed_to_tsv/packed_source",
            &format!("mode=stream rows={m_packed} bytes_per_snp={bytes_per_snp}"),
        );
        (None, Some(src), m_packed, bytes_per_snp)
    };
    let packed_source: FarmcpuPackedSource<'_> = match (&packed_flat_owner, stream_source_opt) {
        (Some(flat), None) => FarmcpuPackedSource::slice(flat.as_ref(), bytes_per_snp)
            .map_err(PyRuntimeError::new_err)?,
        (None, Some(src)) => src,
        _ => unreachable!(),
    };
    let row_idx: Option<Vec<usize>> = if let Some(ridx) = row_indices {
        Some(parse_index_vec_i64(
            ridx.as_slice()?,
            m_packed,
            "row_indices",
        )?)
    } else {
        None
    };
    let m = row_idx.as_ref().map(|v| v.len()).unwrap_or(m_packed);
    if m == 0 {
        return Err(PyRuntimeError::new_err("empty packed marker matrix"));
    }
    let source_row_idx: Option<Vec<usize>> = if let Some(src_idx) = source_row_indices {
        Some(parse_nonnegative_index_vec_i64(
            src_idx.as_slice()?,
            "source_row_indices",
        )?)
    } else {
        None
    };
    if let Some(src_idx) = source_row_idx.as_ref() {
        if src_idx.len() != m {
            return Err(PyRuntimeError::new_err(format!(
                "source_row_indices length mismatch: got {}, expected {m}",
                src_idx.len(),
            )));
        }
    }
    let meta_row_idx = source_row_idx.as_deref().or(row_idx.as_deref());
    let (chrom, pos) = resolve_assoc_chrom_pos_compact(bed_prefix, meta_row_idx, m)
        .map_err(PyRuntimeError::new_err)?;
    let row_flip = row_flip.as_slice()?;
    let row_maf = row_maf.as_slice()?;
    let row_missing = row_missing.as_slice()?;
    if row_flip.len() != m || row_maf.len() != m || row_missing.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "row metadata length mismatch: row_flip={}, row_maf={}, row_missing={}, m={m}",
            row_flip.len(),
            row_maf.len(),
            row_missing.len(),
        )));
    }

    let x_cov_flat: Cow<[f64]> = match crate::stats_common::array_standard_slice(&x_cov) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&x_cov_arr)),
    };
    let mut base_x = vec![0.0_f64; n * q_base];
    for i in 0..n {
        base_x[i * q_base] = 1.0;
        let src = &x_cov_flat[i * p_cov..(i + 1) * p_cov];
        let dst = &mut base_x[i * q_base + 1..(i + 1) * q_base];
        dst.copy_from_slice(src);
    }

    let chr_block = farmcpu_chromosome_blocks(&chrom);
    let global_pos: Vec<i64> = (0..m)
        .map(|i| {
            let block = *chr_block.get(chrom.id_at(i)).unwrap_or(&0_i64);
            pos[i].saturating_add(block.saturating_mul(1_000_000_000_000_i64))
        })
        .collect();

    let mut qtn_idx: Vec<usize> = Vec::new();
    let mut qtn_prev_idx: Option<Vec<usize>> = None;
    let route = FarmcpuRoute::Raw;
    let qtn_threshold_eff = threshold;
    let raw_qtn_threshold_eff =
        farmcpu_raw_qtn_threshold_override().unwrap_or_else(|| qtn_threshold_eff.max(0.01_f64));
    let max_iter_i = max_iter.max(1);
    let qb = qtn_bound.unwrap_or_else(|| {
        let nf = n as f64;
        if nf <= 2.0 {
            1
        } else {
            let den = nf.log10();
            if !den.is_finite() || den <= 0.0 {
                1
            } else {
                ((nf / den).sqrt().floor() as usize).max(1)
            }
        }
    });
    let qb_eff = qb.max(1);
    let nbin_den = nbin.max(1);
    let nbin_step = (qb_eff / nbin_den).max(1);
    let mut nbin_vals: Vec<usize> = (nbin_step..=qb_eff).step_by(nbin_step).collect();
    if nbin_vals.is_empty() {
        nbin_vals.push(qb_eff);
    }
    let mut szbin_i64: Vec<i64> = szbin
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.round() as i64)
        .map(|v| v.max(1))
        .collect();
    if szbin_i64.is_empty() {
        szbin_i64 = vec![500_000_i64, 5_000_000_i64, 50_000_000_i64];
    }
    let pool = get_cached_pool(threads)?;

    let (written_rows, qtn_count, qtn_rows_written, stage1_search_secs, stage2_scan_secs) =
        py.detach(|| -> PyResult<(usize, usize, usize, f64, f64)> {
        let meta_row_idx = source_row_idx.as_deref().or(row_idx.as_deref());
        let stage1_wall_t0 = Instant::now();
        let mut gpu_telemetry = FarmcpuGpuTelemetry::default();
        let gpu_ctx =
            crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(row_flip.len(), n_samples, 8)
                .map_err(PyRuntimeError::new_err)?;
        let gpu_cache = match gpu_ctx {
            Some(ctx) => build_farmcpu_gpu_resident_cache(
                ctx,
                &packed_source,
                n_samples,
                row_flip,
                row_maf,
                row_idx.as_deref(),
                &sample_idx,
                pool.as_ref(),
                &mut gpu_telemetry,
            )
            .map_err(PyRuntimeError::new_err)?,
            None => None,
        };
        let mut final_model_cache: Option<(Vec<f64>, usize, Vec<f64>, usize, Vec<bool>)> = None;
        let mut qtn_cache = FarmcpuQtnColumnCache::new(n);
        let stage1_timing = farmcpu_stage1_timing_enabled();
        let gwas_timing = env_truthy("JX_GWAS_TIMING");
        let mut stage1_timing_acc = FarmcpuStage1TimingAccum::default();
        let mut stage1_debug =
            FarmcpuStage1DebugSink::from_env().map_err(PyRuntimeError::new_err)?;
        if let Some(debug) = stage1_debug.as_mut() {
            debug
                .write_line(&format!(
                    "run_start route={:?} threshold={:.6e} raw_threshold={:.6e} qtn_bound={} nbin={} nbin_vals={} szbin_bp={} markers={} samples={} q_base={}",
                    route,
                    qtn_threshold_eff,
                    raw_qtn_threshold_eff,
                    qb_eff,
                    nbin_den,
                    nbin_vals
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<String>>()
                        .join(","),
                    szbin_i64
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<String>>()
                        .join(","),
                    m,
                    n,
                    q_base,
                ))
                .map_err(PyRuntimeError::new_err)?;
            debug.flush().map_err(PyRuntimeError::new_err)?;
        }
        {
            let mut prior_p_opt: Option<FarmcpuStage1Prior> = None;
            let mut current_model_cache: Option<(Vec<f64>, usize, Vec<f64>, usize, Vec<bool>)> = None;
            for it_idx in 0..max_iter_i {
                let iter_t0 = if stage1_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                let qtn_in = qtn_idx.len();
                let mut build_x_secs = 0.0_f64;
                let mut pinv_secs = 0.0_f64;
                let mut fem_secs = 0.0_f64;
                let mut rem_secs = 0.0_f64;
                let mut merge_secs = 0.0_f64;
                let mut callback_secs = 0.0_f64;

                let (x_qtn, q_total, ixx, rank_x, estimable_cols) = if let Some(cached) = current_model_cache.take() {
                    cached
                } else {
                    let t_build = if stage1_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let (x_qtn, q_total) = build_x_with_qtn_packed(
                        &base_x,
                        n,
                        q_base,
                        &qtn_idx,
                        &packed_source,
                        row_idx.as_deref(),
                        &sample_idx,
                        row_flip,
                        row_maf,
                        Some(&mut qtn_cache),
                    )
                    .map_err(PyRuntimeError::new_err)?;
                    if let Some(t0) = t_build {
                        build_x_secs += t0.elapsed().as_secs_f64();
                    }
                    let t_pinv = if stage1_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let mut xtx = vec![0.0_f64; q_total * q_total];
                    for i in 0..n {
                        let row = &x_qtn[i * q_total..(i + 1) * q_total];
                        for a in 0..q_total {
                            let va = row[a];
                            for b in 0..q_total {
                                xtx[a * q_total + b] += va * row[b];
                            }
                        }
                    }
                    let (ixx, rank_x, estimable_cols) = pinv_xtx_with_rank_and_estimability(
                        &xtx,
                        q_total,
                    )
                    .map_err(PyRuntimeError::new_err)?;
                    if let Some(t0) = t_pinv {
                        pinv_secs += t0.elapsed().as_secs_f64();
                    }
                    (x_qtn, q_total, ixx, rank_x, estimable_cols)
                };

                if prior_p_opt.is_none() {
                    let t_fem = if stage1_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let prior_p_next = farmcpu_raw_prior_from_model(
                        y,
                        &x_qtn,
                        &ixx,
                        &estimable_cols[q_base..],
                        rank_x,
                        &packed_source,
                        n_samples,
                        row_flip,
                        row_maf,
                        row_idx.as_deref(),
                        &sample_idx,
                        q_base,
                        &qtn_idx,
                        threads,
                        gpu_cache.as_ref(),
                        Some(&mut gpu_telemetry),
                    )
                    .map_err(PyRuntimeError::new_err)?;
                    if let Some(t0) = t_fem {
                        fem_secs += t0.elapsed().as_secs_f64();
                    }
                    if let Some(debug) = stage1_debug.as_mut() {
                        debug
                            .write_line(&format!(
                                "iter route=raw iter={} qtn_in_n={} signal_n=0 lead_n=0 lead_outside_threshold_n=0 qtn_next_n={} qtn_in_rows1={} lead_rows1=[] lead_outside_threshold_rows1=[] qtn_next_rows1={}",
                                it_idx + 1,
                                qtn_in,
                                qtn_idx.len(),
                                farmcpu_debug_format_idx_list_1based(&qtn_idx, meta_row_idx),
                                farmcpu_debug_format_idx_list_1based(&qtn_idx, meta_row_idx),
                            ))
                            .map_err(PyRuntimeError::new_err)?;
                        debug
                            .write_line(&format!(
                                "iter_detail route=raw iter={} qtn_in={} lead=[] lead_outside_threshold=[] qtn_next={}",
                                it_idx + 1,
                                farmcpu_debug_format_marker_list(
                                    &qtn_idx,
                                    meta_row_idx,
                                    &chrom,
                                    &pos,
                                    &prior_p_next,
                                ),
                                farmcpu_debug_format_marker_list(
                                    &qtn_idx,
                                    meta_row_idx,
                                    &chrom,
                                    &pos,
                                    &prior_p_next,
                                ),
                            ))
                            .map_err(PyRuntimeError::new_err)?;
                        debug.flush().map_err(PyRuntimeError::new_err)?;
                    }
                    let t_cb = if stage1_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    if let Some(cb) = stage1_progress_callback.as_ref() {
                        Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            cb.call1(py2, (it_idx + 1, max_iter_i))?;
                            Ok(())
                        })?;
                    }
                    if let Some(t0) = t_cb {
                        callback_secs += t0.elapsed().as_secs_f64();
                    }
                    if let Some(t0) = iter_t0 {
                        let total_secs = t0.elapsed().as_secs_f64();
                        stage1_timing_acc.add_iter(
                            build_x_secs,
                            pinv_secs,
                            fem_secs,
                            rem_secs,
                            merge_secs,
                            callback_secs,
                            total_secs,
                        );
                        farmcpu_stage1_emit_iter_timing(
                            route,
                            it_idx,
                            max_iter_i,
                            qtn_in,
                            qtn_idx.len(),
                            0usize,
                            build_x_secs,
                            pinv_secs,
                            fem_secs,
                            rem_secs,
                            merge_secs,
                            callback_secs,
                            total_secs,
                        );
                    }
                    if it_idx + 1 >= max_iter_i {
                        final_model_cache = Some((x_qtn, q_total, ixx, rank_x, estimable_cols));
                        break;
                    }
                    qtn_prev_idx = Some(qtn_idx.clone());
                    current_model_cache = Some((x_qtn, q_total, ixx, rank_x, estimable_cols));
                    prior_p_opt = Some(prior_p_next);
                    continue;
                }

                let prior_p = prior_p_opt.take().expect("raw prior p-values missing");
                let signal_count = prior_p.count_below_p(raw_qtn_threshold_eff);

                let t_rem = if stage1_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                let rem_result = farmcpu_best_rem_lead_set(
                    y,
                    &x_qtn,
                    q_total,
                    &prior_p,
                    &global_pos,
                    &szbin_i64,
                    &nbin_vals,
                    &packed_source,
                    row_idx.as_deref(),
                    &sample_idx,
                    row_flip,
                    row_maf,
                    pool.as_ref(),
                )
                .map_err(PyRuntimeError::new_err)?;
                let opt_lead = rem_result
                    .combos
                    .get(rem_result.best_combo_idx)
                    .map(|combo| combo.leadidx.clone())
                    .unwrap_or_default();
                if let Some(t0) = t_rem {
                    rem_secs = t0.elapsed().as_secs_f64();
                }
                if let Some(debug) = stage1_debug.as_mut() {
                    farmcpu_stage1_emit_rem_combo_debug(
                        debug,
                        route,
                        it_idx + 1,
                        &rem_result,
                        meta_row_idx,
                        &chrom,
                        &pos,
                        &prior_p,
                    )
                    .map_err(PyRuntimeError::new_err)?;
                }

                let t_merge = if stage1_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                let force_loop2_null = if it_idx + 1 == 2 {
                    prior_p.min_p_value() > raw_qtn_threshold_eff
                } else {
                    false
                };
                let keep_saved = !qtn_idx.is_empty();
                let qtn_union = if force_loop2_null {
                    Vec::new()
                } else {
                    farmcpu_raw_prepare_seq_qtn_with_lookup(
                        &qtn_idx,
                        &opt_lead,
                        |idx| prior_p.p_value(idx),
                        &global_pos,
                        raw_qtn_threshold_eff,
                        keep_saved,
                    )
                };

                let mut qtn_next: Vec<usize> = if qtn_union.is_empty() {
                    Vec::new()
                } else {
                    let sample_major = qtn_cache
                        .sample_major_matrix(
                            &qtn_union,
                            &packed_source,
                            row_idx.as_deref(),
                            &sample_idx,
                            row_flip,
                            row_maf,
                        )
                        .map_err(PyRuntimeError::new_err)?;
                    let pvals: Vec<f64> = qtn_union.iter().map(|&ix| prior_p.p_value(ix)).collect();
                    let keep = farmcpu_super_keep_from_sample_major(
                        &sample_major,
                        n,
                        qtn_union.len(),
                        &pvals,
                        0.7,
                    );
                    qtn_union
                        .iter()
                        .zip(keep.iter())
                        .filter_map(|(&ix, &k)| if k { Some(ix) } else { None })
                        .collect()
                };
                qtn_next.sort_unstable();
                qtn_next.dedup();
                let opt_lead_outside_threshold: Vec<usize> = opt_lead
                    .iter()
                    .copied()
                    .filter(|&idx| {
                        let p = prior_p.p_value(idx);
                        !(p.is_finite() && p < raw_qtn_threshold_eff)
                    })
                    .collect();
                if let Some(t0) = t_merge {
                    merge_secs = t0.elapsed().as_secs_f64();
                }
                if let Some(debug) = stage1_debug.as_mut() {
                    debug
                        .write_line(&format!(
                            "iter route=raw iter={} qtn_in_n={} signal_n={} lead_n={} lead_outside_threshold_n={} qtn_next_n={} loop2_null={} qtn_in_rows1={} lead_rows1={} lead_outside_threshold_rows1={} qtn_next_rows1={}",
                            it_idx + 1,
                            qtn_in,
                            signal_count,
                            opt_lead.len(),
                            opt_lead_outside_threshold.len(),
                            qtn_next.len(),
                            usize::from(force_loop2_null),
                            farmcpu_debug_format_idx_list_1based(&qtn_idx, meta_row_idx),
                            farmcpu_debug_format_idx_list_1based(&opt_lead, meta_row_idx),
                            farmcpu_debug_format_idx_list_1based(&opt_lead_outside_threshold, meta_row_idx),
                            farmcpu_debug_format_idx_list_1based(&qtn_next, meta_row_idx),
                        ))
                        .map_err(PyRuntimeError::new_err)?;
                    debug
                        .write_line(&format!(
                            "iter_detail route=raw iter={} qtn_in={} lead={} lead_outside_threshold={} qtn_next={}",
                            it_idx + 1,
                            farmcpu_debug_format_marker_list(&qtn_idx, meta_row_idx, &chrom, &pos, &prior_p),
                            farmcpu_debug_format_marker_list(&opt_lead, meta_row_idx, &chrom, &pos, &prior_p),
                            farmcpu_debug_format_marker_list(&opt_lead_outside_threshold, meta_row_idx, &chrom, &pos, &prior_p),
                            farmcpu_debug_format_marker_list(&qtn_next, meta_row_idx, &chrom, &pos, &prior_p),
                        ))
                        .map_err(PyRuntimeError::new_err)?;
                    debug.flush().map_err(PyRuntimeError::new_err)?;
                }

                if force_loop2_null {
                    let t_cb = if stage1_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    if let Some(cb) = stage1_progress_callback.as_ref() {
                        Python::attach(|py2| -> PyResult<()> {
                            py2.check_signals()?;
                            cb.call1(py2, (it_idx + 1, max_iter_i))?;
                            Ok(())
                        })?;
                    }
                    if let Some(t0) = t_cb {
                        callback_secs += t0.elapsed().as_secs_f64();
                    }
                    if let Some(t0) = iter_t0 {
                        let total_secs = t0.elapsed().as_secs_f64();
                        stage1_timing_acc.add_iter(
                            build_x_secs,
                            pinv_secs,
                            fem_secs,
                            rem_secs,
                            merge_secs,
                            callback_secs,
                            total_secs,
                        );
                        farmcpu_stage1_emit_iter_timing(
                            route,
                            it_idx,
                            max_iter_i,
                            qtn_in,
                            qtn_idx.len(),
                            signal_count,
                            build_x_secs,
                            pinv_secs,
                            fem_secs,
                            rem_secs,
                            merge_secs,
                            callback_secs,
                            total_secs,
                        );
                    }
                    final_model_cache = Some((x_qtn, q_total, ixx, rank_x, estimable_cols));
                    break;
                }

                let converge = farmcpu_sorted_overlap_ratio(&qtn_next, &qtn_idx);
                let circle = qtn_prev_idx
                    .as_ref()
                    .map(|prev| farmcpu_sorted_overlap_ratio(&qtn_next, prev) >= 1.0_f64)
                    .unwrap_or(false);
                let is_done = (it_idx + 1 >= max_iter_i) || converge >= 1.0_f64 || circle;

                let (next_model_cache, next_prior_p) = if qtn_next == qtn_idx {
                    ((x_qtn, q_total, ixx, rank_x, estimable_cols), prior_p)
                } else {
                    let t_build = if stage1_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let (next_x_qtn, next_q_total) = build_x_with_qtn_packed(
                        &base_x,
                        n,
                        q_base,
                        &qtn_next,
                        &packed_source,
                        row_idx.as_deref(),
                        &sample_idx,
                        row_flip,
                        row_maf,
                        Some(&mut qtn_cache),
                    )
                    .map_err(PyRuntimeError::new_err)?;
                    if let Some(t0) = t_build {
                        build_x_secs += t0.elapsed().as_secs_f64();
                    }
                    let t_pinv = if stage1_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let mut next_xtx = vec![0.0_f64; next_q_total * next_q_total];
                    for i in 0..n {
                        let row = &next_x_qtn[i * next_q_total..(i + 1) * next_q_total];
                        for a in 0..next_q_total {
                            let va = row[a];
                            for b in 0..next_q_total {
                                next_xtx[a * next_q_total + b] += va * row[b];
                            }
                        }
                    }
                    let (next_ixx, next_rank_x, next_estimable_cols) =
                        pinv_xtx_with_rank_and_estimability(&next_xtx, next_q_total)
                            .map_err(PyRuntimeError::new_err)?;
                    if let Some(t0) = t_pinv {
                        pinv_secs += t0.elapsed().as_secs_f64();
                    }
                    let t_fem = if stage1_timing {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    let next_prior_p = farmcpu_raw_prior_from_model(
                        y,
                        &next_x_qtn,
                        &next_ixx,
                        &next_estimable_cols[q_base..],
                        next_rank_x,
                        &packed_source,
                        n_samples,
                        row_flip,
                        row_maf,
                        row_idx.as_deref(),
                        &sample_idx,
                        q_base,
                        &qtn_next,
                        threads,
                        gpu_cache.as_ref(),
                        Some(&mut gpu_telemetry),
                    )
                    .map_err(PyRuntimeError::new_err)?;
                    if let Some(t0) = t_fem {
                        fem_secs += t0.elapsed().as_secs_f64();
                    }
                    (
                        (
                            next_x_qtn,
                            next_q_total,
                            next_ixx,
                            next_rank_x,
                            next_estimable_cols,
                        ),
                        next_prior_p,
                    )
                };

                let t_cb = if stage1_timing {
                    Some(Instant::now())
                } else {
                    None
                };
                if let Some(cb) = stage1_progress_callback.as_ref() {
                    Python::attach(|py2| -> PyResult<()> {
                        py2.check_signals()?;
                        cb.call1(py2, (it_idx + 1, max_iter_i))?;
                        Ok(())
                    })?;
                }
                if let Some(t0) = t_cb {
                    callback_secs += t0.elapsed().as_secs_f64();
                }
                if let Some(t0) = iter_t0 {
                    let total_secs = t0.elapsed().as_secs_f64();
                    stage1_timing_acc.add_iter(
                        build_x_secs,
                        pinv_secs,
                        fem_secs,
                        rem_secs,
                        merge_secs,
                        callback_secs,
                        total_secs,
                    );
                    farmcpu_stage1_emit_iter_timing(
                        route,
                        it_idx,
                        max_iter_i,
                        qtn_in,
                        qtn_next.len(),
                        signal_count,
                        build_x_secs,
                        pinv_secs,
                        fem_secs,
                        rem_secs,
                        merge_secs,
                        callback_secs,
                        total_secs,
                    );
                }

                if is_done {
                    qtn_idx = qtn_next;
                    final_model_cache = Some(next_model_cache);
                    break;
                }
                qtn_prev_idx = Some(qtn_idx.clone());
                qtn_idx = qtn_next;
                current_model_cache = Some(next_model_cache);
                prior_p_opt = Some(next_prior_p);
            }
        }

        if let Some(debug) = stage1_debug.as_mut() {
            debug
                .write_line(&format!(
                    "run_final route={:?} final_qtn_n={} final_qtn_rows1={} final_qtn={}",
                    route,
                    qtn_idx.len(),
                    farmcpu_debug_format_idx_list_1based(&qtn_idx, meta_row_idx),
                    farmcpu_debug_format_marker_names(&qtn_idx, meta_row_idx, &chrom, &pos),
                ))
                .map_err(PyRuntimeError::new_err)?;
            debug.flush().map_err(PyRuntimeError::new_err)?;
        }

        if stage1_timing {
            farmcpu_stage1_emit_total_timing(route, &stage1_timing_acc);
        }
        let stage1_search_secs = stage1_wall_t0.elapsed().as_secs_f64();

        let stage2_scan_t0 = Instant::now();
        let (x_qtn, _q_total, ixx, rank_x, estimable_cols) = if let Some(cached) = final_model_cache.take() {
            cached
        } else {
            let (x_qtn, q_total) = build_x_with_qtn_packed(
                &base_x,
                n,
                q_base,
                &qtn_idx,
                &packed_source,
                row_idx.as_deref(),
                &sample_idx,
                row_flip,
                row_maf,
                Some(&mut qtn_cache),
            )
            .map_err(PyRuntimeError::new_err)?;
            let mut xtx = vec![0.0_f64; q_total * q_total];
            for i in 0..n {
                let row = &x_qtn[i * q_total..(i + 1) * q_total];
                for a in 0..q_total {
                    let va = row[a];
                    for b in 0..q_total {
                        xtx[a * q_total + b] += va * row[b];
                    }
                }
            }
            let (ixx, rank_x, estimable_cols) =
                pinv_xtx_with_rank_and_estimability(&xtx, q_total)
                    .map_err(PyRuntimeError::new_err)?;
            (x_qtn, q_total, ixx, rank_x, estimable_cols)
        };
        let k_qtn = qtn_idx.len();
        let mut qtn_lookup: HashMap<usize, usize> = HashMap::with_capacity(k_qtn);
        for (j, &idx) in qtn_idx.iter().enumerate() {
            qtn_lookup.insert(idx, j);
        }

        let qtn_rows_written = if skip_main_scan && !qtn_idx.is_empty() {
            if let Some(pseudo_path) = pseudo_tsv {
                if !qtn_idx.is_empty() {
                    let qtn_row_lookup = qtn_idx
                        .iter()
                        .map(|&idx| meta_row_idx.map(|v| v[idx]).unwrap_or(idx))
                        .collect::<Vec<usize>>();
                    let (q_chrom, q_pos, q_snp, q_allele0, q_allele1) =
                        resolve_assoc_tsv_metadata(
                            bed_prefix,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Some(qtn_row_lookup.as_slice()),
                            qtn_idx.len(),
                        )
                        .map_err(PyRuntimeError::new_err)?;
                    let qtn_maf = qtn_idx.iter().map(|&idx| row_maf[idx]).collect::<Vec<f32>>();
                    let qtn_miss = packed_source
                        .read_sparse_row_missing_counts(
                            &qtn_idx,
                            row_idx.as_deref(),
                            n_samples,
                            &sample_idx,
                        )
                        .map_err(PyRuntimeError::new_err)?;
                    write_farmcpu_pseudo_qtn_only(
                        pseudo_path,
                        y,
                        &x_qtn,
                        &ixx,
                        rank_x,
                        q_base,
                        &qtn_idx,
                        &estimable_cols[q_base..],
                        &q_chrom,
                        &q_pos,
                        &q_snp,
                        &q_allele0,
                        &q_allele1,
                        &qtn_maf,
                        &qtn_miss,
                        qtn_row_lookup.as_slice(),
                    )
                    .map_err(PyRuntimeError::new_err)?
                } else {
                    0usize
                }
            } else {
                0usize
            }
        } else {
            let out_path = out_tsv.to_string();
            let writer = AsyncTsvWriter::with_config(
                &out_path,
                b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\n",
                64 * 1024 * 1024,
                4,
            )
            .map_err(PyRuntimeError::new_err)?;

            let mut qtn_writer_opt: Option<AsyncTsvWriter> = None;
            let mut qtn_path_for_err = String::new();
            if let Some(pseudo_path) = pseudo_tsv {
                if !qtn_idx.is_empty() {
                    qtn_path_for_err = pseudo_path.to_string();
                    qtn_writer_opt = Some(
                        AsyncTsvWriter::with_config(
                            &qtn_path_for_err,
                            b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\tsource_row\n",
                            16 * 1024 * 1024,
                            4,
                        )
                        .map_err(PyRuntimeError::new_err)?,
                    );
                }
            }
            let prefix_for_stream = bed_prefix
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    PyRuntimeError::new_err(
                        "FarmCPU streaming scan requires non-empty bed_prefix",
                    )
                })?;
            let mut bim_stream =
                BimSelectedFieldStream::open(prefix_for_stream).map_err(PyRuntimeError::new_err)?;

            let (written_rows, qtn_rows_written) = write_farmcpu_packed_main_scan(
                writer,
                qtn_writer_opt,
                &qtn_path_for_err,
                y,
                &x_qtn,
                &ixx,
                &packed_source,
                n_samples,
                row_flip,
                row_maf,
                row_idx.as_deref(),
                meta_row_idx,
                &sample_idx,
                threads,
                progress_callback.as_ref(),
                &chrom,
                &pos,
                q_base,
                rank_x,
                &qtn_lookup,
                &estimable_cols[q_base..],
                &mut bim_stream,
                gpu_cache.as_ref(),
                Some(&mut gpu_telemetry),
            )
            .map_err(PyRuntimeError::new_err)?;
            let stage2_scan_secs = stage2_scan_t0.elapsed().as_secs_f64();
            if stage1_timing || gwas_timing {
                let gpu_tag = crate::bed2bit_gpu::format_gpu_exec_tag(
                    gpu_telemetry.backend.as_deref(),
                    gpu_telemetry.resident_ok.saturating_add(gpu_telemetry.stream_ok),
                    gpu_telemetry.cpu_fallback,
                );
                crate::bed2bit_gpu::emit_native_notice("info", &format!(
                    "[farmcpu] bed2bit_gpu={} preload={:.3}s stage1={:.3}s stage2={:.3}s gpu={:.3}s stats={:.3}s boundary={}",
                    gpu_tag,
                    gpu_telemetry.preload_secs,
                    stage1_search_secs,
                    stage2_scan_secs,
                    gpu_telemetry.gpu_secs,
                    gpu_telemetry.stats_secs,
                    gpu_telemetry.boundary_rows,
                ));
            }
            return Ok((
                written_rows,
                qtn_idx.len(),
                qtn_rows_written,
                stage1_search_secs,
                stage2_scan_secs,
            ));
        };
        if stage1_timing || gwas_timing {
            let gpu_tag = crate::bed2bit_gpu::format_gpu_exec_tag(
                gpu_telemetry.backend.as_deref(),
                gpu_telemetry.resident_ok.saturating_add(gpu_telemetry.stream_ok),
                gpu_telemetry.cpu_fallback,
            );
            crate::bed2bit_gpu::emit_native_notice("info", &format!(
                "[farmcpu] bed2bit_gpu={} preload={:.3}s stage1={:.3}s stage2=0.000s gpu={:.3}s stats={:.3}s boundary={}",
                gpu_tag,
                gpu_telemetry.preload_secs,
                stage1_search_secs,
                gpu_telemetry.gpu_secs,
                gpu_telemetry.stats_secs,
                gpu_telemetry.boundary_rows,
            ));
        }
        Ok((
            0usize,
            qtn_idx.len(),
            qtn_rows_written,
            stage1_search_secs,
            0.0_f64,
        ))
    })?;

    Ok((
        written_rows,
        qtn_count,
        qtn_rows_written,
        stage1_search_secs,
        stage2_scan_secs,
    ))
}

// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn farmcpu_scan_blas_threads_defaults_to_requested_thread_count() {
        assert_eq!(farmcpu_scan_blas_threads_from_override(8, None), 8);
        assert_eq!(farmcpu_scan_blas_threads_from_override(0, None), 1);
    }

    #[test]
    fn farmcpu_scan_blas_threads_override_is_preserved_and_invalid_values_fall_back() {
        assert_eq!(farmcpu_scan_blas_threads_from_override(24, Some("12")), 12);
        assert_eq!(farmcpu_scan_blas_threads_from_override(24, Some("0")), 24);
        assert_eq!(
            farmcpu_scan_blas_threads_from_override(24, Some("invalid")),
            24
        );
    }

    fn encode_bed_code(call: Option<u8>) -> u8 {
        match call {
            Some(0) => 0b00,
            Some(1) => 0b10,
            Some(2) => 0b11,
            None => 0b01,
            Some(v) => panic!("unsupported hardcall dosage in test: {v}"),
        }
    }

    fn pack_bed_rows(rows: &[Vec<Option<u8>>]) -> Vec<u8> {
        let n_samples = rows.first().map(|r| r.len()).unwrap_or(0);
        let bytes_per_snp = n_samples.div_ceil(4);
        let mut packed = vec![0u8; rows.len() * bytes_per_snp];
        for (row_idx, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), n_samples);
            for (sample_idx, &call) in row.iter().enumerate() {
                let byte_idx = row_idx * bytes_per_snp + (sample_idx >> 2);
                let shift = (sample_idx & 3) * 2;
                packed[byte_idx] |= encode_bed_code(call) << shift;
            }
        }
        packed
    }

    fn assert_close_or_nan(lhs: f64, rhs: f64, tol: f64) {
        if lhs.is_nan() || rhs.is_nan() {
            assert!(lhs.is_nan() && rhs.is_nan(), "lhs={lhs:?}, rhs={rhs:?}");
        } else {
            assert!(
                (lhs - rhs).abs() <= tol,
                "lhs={lhs:.16e}, rhs={rhs:.16e}, diff={:.16e}, tol={tol:.1e}",
                (lhs - rhs).abs()
            );
        }
    }

    #[test]
    fn farmcpu_compacted_scan_uses_source_rows_for_bim_metadata() {
        let packed_rows = [0usize, 1, 2, 3];
        let source_rows = [2usize, 5, 8, 11];

        let selected = farmcpu_bim_rows_for_chunk(1, 3, Some(&source_rows), Some(&packed_rows))
            .expect("source row mapping covers the chunk");
        assert_eq!(selected, Some(&source_rows[1..3]));

        let legacy = farmcpu_bim_rows_for_chunk(1, 3, None, Some(&packed_rows))
            .expect("packed row mapping covers the chunk");
        assert_eq!(legacy, Some(&packed_rows[1..3]));

        assert!(farmcpu_bim_rows_for_chunk(3, 5, Some(&source_rows), None).is_err());
    }

    #[test]
    fn farmcpu_metadata_stream_reads_selected_pvar_rows() {
        let root = std::env::temp_dir().join(format!("janusx_farmcpu_pvar_{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create temporary test directory");
        let prefix = root.join("cohort").to_string_lossy().into_owned();
        std::fs::write(format!("{prefix}.pgen"), b"test").expect("write PGEN marker");
        std::fs::write(
            format!("{prefix}.pvar"),
            "##fileformat= some metadata\n#CHROM POS ID REF ALT INFO\n1 100 rs1 A G .\n1 250 rs2 C T .\n2 900 rs3 G A .\n",
        )
        .expect("write PVAR metadata");

        let selected_rows = [0usize, 2usize];
        let (chrom, pos) = resolve_assoc_chrom_pos_metadata(
            Some(&prefix),
            Vec::new(),
            Vec::new(),
            Some(&selected_rows),
            selected_rows.len(),
        )
        .expect("read selected PVAR coordinates");
        assert_eq!(chrom, ["1", "2"]);
        assert_eq!(pos, [100, 900]);

        let unsorted_rows = [2usize, 0usize];
        let (chrom, pos) = resolve_assoc_chrom_pos_metadata(
            Some(&prefix),
            Vec::new(),
            Vec::new(),
            Some(&unsorted_rows),
            unsorted_rows.len(),
        )
        .expect("read unsorted selected PVAR coordinates");
        assert_eq!(chrom, ["2", "1"]);
        assert_eq!(pos, [900, 100]);

        let mut stream = BimSelectedFieldStream::open(&prefix).expect("open PVAR field stream");
        let (snp, allele0, allele1) = stream
            .read_block(&[1usize, 2usize])
            .expect("read selected PVAR fields");
        assert_eq!(snp, ["rs2", "rs3"]);
        assert_eq!(allele0, ["C", "G"]);
        assert_eq!(allele1, ["T", "A"]);

        std::fs::remove_dir_all(root).expect("remove temporary test directory");
    }

    #[test]
    fn farmcpu_metadata_accepts_explicit_bed_paths() {
        let root = std::env::temp_dir().join(format!(
            "janusx_farmcpu_explicit_bed_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create temporary test directory");
        let prefix = root.join("cohort").to_string_lossy().into_owned();
        let explicit_bed = format!("{prefix}.bed");
        std::fs::write(&explicit_bed, [0x6c, 0x1b, 0x01]).expect("write BED marker");
        std::fs::write(
            format!("{prefix}.bim"),
            "1 rs1 0 100 A G\n1 rs2 0 250 C T\n2 rs3 0 900 G A\n",
        )
        .expect("write BIM metadata");

        let selected_rows = [0usize, 2usize];
        let (chrom, pos) = resolve_assoc_chrom_pos_metadata(
            Some(&explicit_bed),
            Vec::new(),
            Vec::new(),
            Some(&selected_rows),
            selected_rows.len(),
        )
        .expect("read selected BIM coordinates from an explicit BED path");
        assert_eq!(chrom, ["1", "2"]);
        assert_eq!(pos, [100, 900]);

        let mut stream =
            BimSelectedFieldStream::open(&explicit_bed).expect("open BIM field stream");
        let (snp, allele0, allele1) = stream
            .read_block(&[1usize, 2usize])
            .expect("read selected BIM fields from an explicit BED path");
        assert_eq!(snp, ["rs2", "rs3"]);
        assert_eq!(allele0, ["C", "G"]);
        assert_eq!(allele1, ["T", "A"]);

        std::fs::remove_dir_all(root).expect("remove temporary test directory");
    }

    #[test]
    fn reduced_packed_scan_matches_full_scan_reference() {
        let y = vec![1.2, -0.4, 0.8, 2.1, -1.3];
        let x_flat = vec![
            1.0, -1.2, 0.3, //
            1.0, 0.5, 1.1, //
            1.0, 1.3, -0.4, //
            1.0, -0.7, 2.0, //
            1.0, 0.2, 0.8,
        ];
        let q_base = 2usize;
        let q0 = 3usize;
        let n = y.len();
        let mut xtx = vec![0.0_f64; q0 * q0];
        for i in 0..n {
            let row = &x_flat[i * q0..(i + 1) * q0];
            for a in 0..q0 {
                let va = row[a];
                for b in 0..q0 {
                    xtx[a * q0 + b] += va * row[b];
                }
            }
        }
        let (ixx, _rank) = pinv_xtx_with_rank(&xtx, q0).expect("pinv_xtx should succeed");

        let packed_rows = vec![
            vec![Some(0), Some(1), None, Some(2), Some(1), Some(0), Some(2)],
            vec![Some(2), Some(2), Some(1), Some(0), None, Some(1), Some(0)],
            vec![None, Some(0), Some(0), Some(1), Some(2), Some(2), Some(1)],
            vec![Some(1), Some(1), Some(2), None, Some(0), Some(0), Some(2)],
            vec![Some(0), None, Some(1), Some(2), Some(2), Some(1), Some(0)],
        ];
        let packed_flat = pack_bed_rows(&packed_rows);
        let n_samples = 7usize;
        let sample_idx = vec![0usize, 1, 3, 4, 6];
        let row_indices = vec![4usize, 1, 3];
        let row_flip = vec![false, true, false];
        let row_maf = vec![0.25_f32, 0.40_f32, 0.15_f32];

        let (full_stats, m_ref, row_stride) = scan_packed_full_matrix(
            &y,
            &x_flat,
            &ixx,
            &packed_flat,
            n_samples,
            &row_flip,
            &row_maf,
            Some(&row_indices),
            &sample_idx,
            1,
        )
        .expect("full packed scan should succeed");
        assert_eq!(m_ref, row_indices.len());
        assert_eq!(row_stride, q0 + 3);

        let packed_source = FarmcpuPackedSource::slice(&packed_flat, (n_samples + 3) / 4)
            .expect("valid packed source");
        let (marker_p, qtn_min_p) = scan_packed_full_matrix_reduced(
            &y,
            &x_flat,
            &ixx,
            &packed_source,
            n_samples,
            &row_flip,
            &row_maf,
            Some(&row_indices),
            &sample_idx,
            q_base,
            q0,
            1,
            None,
            None,
        )
        .expect("reduced packed scan should succeed");

        let mut marker_ref = vec![1.0_f64; m_ref];
        let mut qtn_ref = vec![1.0_f64; q0 - q_base];
        for idx in 0..m_ref {
            let row = &full_stats[idx * row_stride..(idx + 1) * row_stride];
            marker_ref[idx] = sanitize_assoc_pvalue(row[0], row[1], row[2 + q0]);
            for slot in 0..(q0 - q_base) {
                let p = row[2 + q_base + slot];
                if p.is_finite() && p.total_cmp(&qtn_ref[slot]).is_lt() {
                    qtn_ref[slot] = p;
                }
            }
        }

        for (lhs, rhs) in marker_p.iter().zip(marker_ref.iter()) {
            assert_close_or_nan(*lhs, *rhs, 1e-10);
        }
        for (lhs, rhs) in qtn_min_p.iter().zip(qtn_ref.iter()) {
            assert_close_or_nan(*lhs, *rhs, 1e-10);
        }
    }

    #[test]
    fn farmcpu_gpu_resident_matches_cpu_with_collinear_and_subset() {
        let Ok(ctx) = crate::bed2bit_gpu::Bed2BitGpuContext::global() else {
            return;
        };
        let packed_rows = vec![
            vec![
                Some(0),
                Some(1),
                None,
                Some(2),
                Some(1),
                Some(0),
                Some(2),
                Some(1),
            ],
            vec![
                Some(0),
                Some(2),
                Some(1),
                Some(0),
                Some(2),
                Some(1),
                Some(0),
                Some(2),
            ],
            vec![
                Some(2),
                Some(0),
                Some(1),
                None,
                Some(2),
                Some(0),
                Some(1),
                Some(2),
            ],
            vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
            ],
        ];
        let n_samples = 8usize;
        let packed_flat = pack_bed_rows(&packed_rows);
        let sample_idx = vec![7usize, 5, 4, 2, 1, 0];
        let n = sample_idx.len();
        let row_indices = vec![2usize, 1, 0, 3];
        let row_flip = vec![true, false, false, false];
        let row_maf = vec![0.35_f32, 0.50_f32, 0.25_f32, 0.50_f32];
        let y = vec![1.5, -0.8, 0.4, 2.2, -1.1, 0.9];
        let q_base = 2usize;
        let q0 = 3usize;
        let packed_source = FarmcpuPackedSource::slice(&packed_flat, (n_samples + 3) / 4)
            .expect("valid packed source");
        let qtn_col = packed_source
            .decode_rows_to_sample_major(
                &[1usize],
                Some(&row_indices),
                &sample_idx,
                &row_flip,
                &row_maf,
            )
            .expect("decode qtn col");
        let cov = [-0.5, 1.2, -0.3, 0.8, 0.4, -1.1];
        let mut x_flat = vec![0.0_f64; n * q0];
        for i in 0..n {
            x_flat[i * q0] = 1.0;
            x_flat[i * q0 + 1] = cov[i];
            x_flat[i * q0 + 2] = qtn_col[i];
        }
        let mut xtx = vec![0.0_f64; q0 * q0];
        for i in 0..n {
            let row = &x_flat[i * q0..(i + 1) * q0];
            for a in 0..q0 {
                for b in 0..q0 {
                    xtx[a * q0 + b] += row[a] * row[b];
                }
            }
        }
        let (ixx, rank) = pinv_xtx_with_rank(&xtx, q0).expect("pinv_xtx");

        let (cpu_p, cpu_qtn_p) = scan_packed_full_matrix_reduced(
            &y,
            &x_flat,
            &ixx,
            &packed_source,
            n_samples,
            &row_flip,
            &row_maf,
            Some(&row_indices),
            &sample_idx,
            q_base,
            rank,
            1,
            None,
            None,
        )
        .expect("CPU reduced scan");

        let bps = (n_samples + 3) / 4;
        let impute_major = farmcpu_raw_major_impute_enabled();
        let mut lut4 = vec![0.0_f32; row_indices.len() * 4];
        let mut ss_centered_f64 = vec![0.0_f64; row_indices.len()];
        let mut miss_count = vec![0u32; row_indices.len()];
        let mut compact = vec![0u8; row_indices.len() * bps];
        let count_plan =
            crate::bed2bit_gpu::Bit2SubsetCountPlan::new(bps, &sample_idx).expect("count plan");
        for (i, &src_r) in row_indices.iter().enumerate() {
            let row = &packed_flat[src_r * bps..(src_r + 1) * bps];
            compact[i * bps..(i + 1) * bps].copy_from_slice(row);
            let mean_g = (2.0_f64 * row_maf[i] as f64).clamp(0.0, 2.0);
            let missing_g = additive_missing_impute_value(mean_g, impute_major);
            let (v0, v3) = if row_flip[i] { (2.0, 0.0) } else { (0.0, 2.0) };
            let (c0, c2, c3) = count_plan.count_c023(row);
            let c1 = (n as u64).saturating_sub(c0 + c2 + c3);
            let g_bar =
                ((c0 as f64) * v0 + (c1 as f64) * missing_g + (c2 as f64) * 1.0 + (c3 as f64) * v3)
                    / (n as f64);
            let d0 = v0 - g_bar;
            let d1 = missing_g - g_bar;
            let d2 = 1.0 - g_bar;
            let d3 = v3 - g_bar;
            lut4[i * 4] = d0 as f32;
            lut4[i * 4 + 1] = d1 as f32;
            lut4[i * 4 + 2] = d2 as f32;
            lut4[i * 4 + 3] = d3 as f32;
            ss_centered_f64[i] = (c0 as f64) * (d0 * d0)
                + (c1 as f64) * (d1 * d1)
                + (c2 as f64) * (d2 * d2)
                + (c3 as f64) * (d3 * d3);
            miss_count[i] = c1 as u32;
        }
        let mut mat = ctx
            .create_packed_matrix_streaming(bps, &[], row_indices.len(), n_samples)
            .expect("create resident matrix");
        mat.write_rows(0, row_indices.len(), &compact)
            .expect("write resident rows");
        mat.write_luts(0, row_indices.len(), &lut4)
            .expect("write resident luts");
        let cache = FarmcpuGpuResidentCache {
            ctx,
            mat: Some(mat),
            ss_centered_f64,
            miss_count,
            n_samples,
            sample_identity: false,
            bytes_per_snp: bps,
            n_active: sample_idx.len(),
            impute_major: false,
            count_plan: None,
        };
        let mut tel = FarmcpuGpuTelemetry {
            backend: Some("metal:resident".to_string()),
            ..Default::default()
        };
        let (gpu_p, gpu_qtn_p) = scan_packed_full_matrix_reduced(
            &y,
            &x_flat,
            &ixx,
            &packed_source,
            n_samples,
            &row_flip,
            &row_maf,
            Some(&row_indices),
            &sample_idx,
            q_base,
            rank,
            1,
            Some(&cache),
            Some(&mut tel),
        )
        .expect("GPU reduced scan");

        assert_eq!(tel.resident_ok, 1);
        assert_eq!(tel.cpu_fallback, 0);
        assert_eq!(gpu_p[1], 1.0);
        assert_eq!(gpu_p[3], 1.0);
        for (lhs, rhs) in gpu_p.iter().zip(cpu_p.iter()) {
            assert_close_or_nan(*lhs, *rhs, 1e-5);
        }
        for (lhs, rhs) in gpu_qtn_p.iter().zip(cpu_qtn_p.iter()) {
            assert_close_or_nan(*lhs, *rhs, 1e-5);
        }

        // Verify large phenotype shift (+16,384) does not introduce cancellation on CPU or GPU.
        let y_shifted: Vec<f64> = y.iter().map(|&v| v + 16_384.0).collect();
        let (cpu_shift_p, cpu_shift_qtn_p) = scan_packed_full_matrix_reduced(
            &y_shifted,
            &x_flat,
            &ixx,
            &packed_source,
            n_samples,
            &row_flip,
            &row_maf,
            Some(&row_indices),
            &sample_idx,
            q_base,
            rank,
            1,
            None,
            None,
        )
        .expect("CPU reduced scan shifted y");
        for (lhs, rhs) in cpu_shift_p.iter().zip(cpu_p.iter()) {
            assert_close_or_nan(*lhs, *rhs, 1e-8);
        }
        for (lhs, rhs) in cpu_shift_qtn_p.iter().zip(cpu_qtn_p.iter()) {
            assert_close_or_nan(*lhs, *rhs, 1e-8);
        }
        let (gpu_shift_p, gpu_shift_qtn_p) = scan_packed_full_matrix_reduced(
            &y_shifted,
            &x_flat,
            &ixx,
            &packed_source,
            n_samples,
            &row_flip,
            &row_maf,
            Some(&row_indices),
            &sample_idx,
            q_base,
            rank,
            1,
            Some(&cache),
            Some(&mut tel),
        )
        .expect("GPU reduced scan shifted y");
        assert_eq!(gpu_shift_p[1], 1.0);
        assert_eq!(gpu_shift_p[3], 1.0);
        for (lhs, rhs) in gpu_shift_p.iter().zip(cpu_p.iter()) {
            assert_close_or_nan(*lhs, *rhs, 1e-5);
        }
        for (lhs, rhs) in gpu_shift_qtn_p.iter().zip(cpu_qtn_p.iter()) {
            assert_close_or_nan(*lhs, *rhs, 1e-5);
        }

        // Verify rank-deficient background X falls back cleanly to CPU rather than building a mismatched subspace.
        let q0_def = q0 + 1;
        let mut x_def = vec![0.0_f64; n * q0_def];
        for i in 0..n {
            for j in 0..q0 {
                x_def[i * q0_def + j] = x_flat[i * q0 + j];
            }
            x_def[i * q0_def + q0] = x_flat[i * q0 + 1];
        }
        let mut xtx_def = vec![0.0_f64; q0_def * q0_def];
        for i in 0..n {
            let row = &x_def[i * q0_def..(i + 1) * q0_def];
            for a in 0..q0_def {
                for b in 0..q0_def {
                    xtx_def[a * q0_def + b] += row[a] * row[b];
                }
            }
        }
        let (ixx_def, rank_def) = pinv_xtx_with_rank(&xtx_def, q0_def).expect("pinv_xtx_def");
        assert!(rank_def < q0_def);
        let (cpu_def_p, _) = scan_packed_full_matrix_reduced(
            &y,
            &x_def,
            &ixx_def,
            &packed_source,
            n_samples,
            &row_flip,
            &row_maf,
            Some(&row_indices),
            &sample_idx,
            q_base,
            rank_def,
            1,
            None,
            None,
        )
        .expect("CPU rank-deficient scan");
        let mut tel_def = FarmcpuGpuTelemetry {
            backend: Some("metal:resident".to_string()),
            ..Default::default()
        };
        let (gpu_def_p, _) = scan_packed_full_matrix_reduced(
            &y,
            &x_def,
            &ixx_def,
            &packed_source,
            n_samples,
            &row_flip,
            &row_maf,
            Some(&row_indices),
            &sample_idx,
            q_base,
            rank_def,
            1,
            Some(&cache),
            Some(&mut tel_def),
        )
        .expect("GPU rank-deficient fallback scan");
        assert_eq!(tel_def.resident_ok, 0);
        assert_eq!(tel_def.cpu_fallback, 1);
        for (lhs, rhs) in gpu_def_p.iter().zip(cpu_def_p.iter()) {
            assert_close_or_nan(*lhs, *rhs, 1e-10);
        }
    }

    #[test]
    fn raw_prepare_seq_qtn_matches_rmvp_threshold_and_order_rules() {
        let qtn_saved = vec![9usize, 5usize];
        let opt_lead = vec![3usize, 7usize, 5usize, 11usize];
        let femp = vec![
            1.0, 1.0, 1.0, 2.0e-4, 1.0, 5.0e-1, 1.0, 8.0e-3, 1.0, 9.0e-1, 1.0, 1.0e-5,
        ];
        let global_pos = vec![0_i64, 1, 2, 30, 4, 50, 6, 70, 8, 90, 10, 70];

        let first_iter =
            farmcpu_raw_prepare_seq_qtn(&[], &opt_lead, &femp, &global_pos, 1.0e-2, false);
        assert_eq!(first_iter, vec![11usize, 3usize]);

        let later_iter =
            farmcpu_raw_prepare_seq_qtn(&qtn_saved, &opt_lead, &femp, &global_pos, 1.0e-2, true);
        assert_eq!(later_iter, vec![11usize, 3usize, 5usize, 9usize]);
    }
}

#[cfg(test)]
mod farmcpu_output_format_tests {
    use super::{
        append_farmcpu_output_row, farmcpu_ll_score_from_gram_legacy_prepared,
        farmcpu_ll_score_from_sample_major_legacy_prepared, farmcpu_qtn_source_row,
        prepare_farmcpu_exact_rem,
    };

    #[test]
    fn qtn_source_row_prefers_original_source_mapping_over_compact_row_index() {
        let row_indices = [0_usize, 1, 2];
        let source_row_indices = [1242_usize, 41360, 56619];

        assert_eq!(
            farmcpu_qtn_source_row(0, Some(&row_indices), Some(&source_row_indices)),
            Some(1242)
        );
        assert_eq!(
            farmcpu_qtn_source_row(2, Some(&row_indices), Some(&source_row_indices)),
            Some(56619)
        );
    }

    #[test]
    fn qtn_source_row_falls_back_to_row_index_without_source_mapping() {
        assert_eq!(farmcpu_qtn_source_row(7, Some(&[3, 7, 9]), None), Some(7));
        assert_eq!(farmcpu_qtn_source_row(7, None, None), Some(7));
    }

    #[test]
    fn formats_main_and_pseudo_qtn_rows_identically() {
        let mut main = String::new();
        let mut qtn = String::new();
        append_farmcpu_output_row(
            &mut main,
            Some(&mut qtn),
            "1",
            10,
            "rs1",
            "A",
            "G",
            0.123456,
            2,
            20,
            0.25,
            0.125,
            0.03,
            Some(19),
        );
        assert_eq!(
            main,
            "1\t10\trs1\tA\tG\t0.1235\t0.1000\t0.2500\t0.1250\t4.0000e0\t3.0000e-2\n"
        );
        assert_eq!(
            qtn,
            "1\t10\trs1\tA\tG\t0.1235\t0.1000\t0.2500\t0.1250\t4.0000e0\t3.0000e-2\t19\n"
        );
    }

    #[test]
    fn farmcpu_legacy_rem_gram_matches_svd_exactly() {
        let n = 300usize;
        let k = 40usize;
        let p = 5usize;

        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || -> u64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        let mut next_f64 = || -> f64 { ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64) - 0.5 };

        let mut x = vec![0.0_f64; n * p];
        for i in 0..n {
            x[i * p] = 1.0;
            for a in 1..p {
                x[i * p + a] = next_f64() * 2.0;
            }
        }
        let mut y_base = vec![0.0_f64; n];
        for i in 0..n {
            y_base[i] = 0.7 * x[i * p + 1] - 0.4 * x[i * p + 2] + next_f64();
        }
        let mut g_base = vec![0.0_f64; n * k];
        for i in 0..n {
            for j in 0..k {
                g_base[i * k + j] = (next_u64() % 3) as f64;
            }
        }

        let run_case = |label: &str, y: &[f64], g: &[f64]| -> (f64, f64) {
            let prepared = prepare_farmcpu_exact_rem(y, &x, n, p).expect("prepare");
            let svd_score = farmcpu_ll_score_from_sample_major_legacy_prepared(
                &prepared, g, k, -5.0, 5.0, 0.1, 1e-8, 1e-12,
            )
            .expect("svd score");

            let mut gtg = vec![0.0_f64; k * k];
            let mut gtx = vec![0.0_f64; k * p];
            let mut gty_resid = vec![0.0_f64; k];
            let mut any_zero_var = false;
            for col in 0..k {
                let mut mean = 0.0_f64;
                for row in 0..n {
                    mean += g[row * k + col];
                }
                mean /= n as f64;
                let mut ss = 0.0_f64;
                for row in 0..n {
                    let z = g[row * k + col] - mean;
                    ss += z * z;
                }
                if ss / ((n - 1) as f64) == 0.0_f64 {
                    any_zero_var = true;
                }
            }
            for row in 0..n {
                let g_row = &g[row * k..(row + 1) * k];
                let x_row = &x[row * p..(row + 1) * p];
                let yr = prepared.y_resid[row];
                for a in 0..k {
                    let ga = g_row[a];
                    gty_resid[a] += ga * yr;
                    for b in 0..k {
                        gtg[a * k + b] += ga * g_row[b];
                    }
                    for c in 0..p {
                        gtx[a * p + c] += ga * x_row[c];
                    }
                }
            }
            let gram_score = farmcpu_ll_score_from_gram_legacy_prepared(
                &prepared,
                &gtg,
                &gtx,
                &gty_resid,
                k,
                any_zero_var,
                -5.0,
                5.0,
                0.1,
                1e-8,
                1e-12,
            )
            .expect("gram score");
            let diff = (svd_score - gram_score).abs();
            assert!(
                diff < 1e-7,
                "{label}: svd_score={svd_score}, gram_score={gram_score}, diff={diff}"
            );
            (svd_score, gram_score)
        };

        // (a) standard full-rank
        let (base_svd, _base_gram) = run_case("standard", &y_base, &g_base);

        // (b) rank-deficient / duplicated columns
        let mut g_rank_def = g_base.clone();
        for i in 0..n {
            g_rank_def[i * k + 5] = g_rank_def[i * k + 1];
            g_rank_def[i * k + 17] = 2.0 * g_rank_def[i * k + 2];
        }
        run_case("rank_deficient", &y_base, &g_rank_def);

        // (c) zero-variance column
        let mut g_zero_var = g_base.clone();
        for i in 0..n {
            g_zero_var[i * k + 10] = 1.0;
        }
        run_case("zero_var", &y_base, &g_zero_var);

        // (d) large-mean y (+1000.0 and +1e8): verify both Gram-vs-SVD parity
        // and shift invariance against the unshifted baseline.
        for &(label, shift) in &[
            ("large_mean_1e3", 1_000.0_f64),
            ("large_mean_1e8", 1.0e8_f64),
        ] {
            let y_shifted: Vec<f64> = y_base.iter().map(|&v| v + shift).collect();
            let (svd_shifted, gram_shifted) = run_case(label, &y_shifted, &g_base);
            assert!(
                (svd_shifted - base_svd).abs() < 1e-6,
                "{label}: svd shift drift={}, base={base_svd}, shifted={svd_shifted}",
                (svd_shifted - base_svd).abs()
            );
            assert!(
                (gram_shifted - base_svd).abs() < 1e-6,
                "{label}: gram shift drift={}, base={base_svd}, shifted={gram_shifted}",
                (gram_shifted - base_svd).abs()
            );
        }
    }
}
