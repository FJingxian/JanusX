// src/gfcore.rs
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::bedmath::packed_byte_lut;
use crate::bincore::parse_bin01_header as parse_bin01_header_ctx;
use crate::binsidecar::{
    BIN_SITE_HEADER_LEN, BIN_SITE_MAGIC, LEGACY_BSITE_HEADER_LEN, LEGACY_BSITE_MAGIC,
    LEGACY_BSITE_VERSION,
};
use crate::gload::{load_file_owned, read_file_exact_at};
use flate2::read::{DeflateDecoder, MultiGzDecoder};
use memmap2::Mmap;
use rayon::prelude::*;

#[cfg(test)]
use crate::bincore::BIN01_MAGIC;

const BED_HEADER_LEN: usize = 3;

#[inline]
pub(crate) fn parse_positive_env_usize(keys: &[&str]) -> Option<usize> {
    for &key in keys {
        if let Ok(v) = std::env::var(key) {
            if let Ok(parsed) = v.trim().parse::<usize>() {
                if parsed > 0 {
                    return Some(parsed);
                }
            }
        }
    }
    None
}

#[inline]
pub(crate) fn parse_positive_env_f64(keys: &[&str]) -> Option<f64> {
    for &key in keys {
        if let Ok(v) = std::env::var(key) {
            if let Ok(parsed) = v.trim().parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 {
                    return Some(parsed);
                }
            }
        }
    }
    None
}

#[inline]
pub(crate) fn block_rows_from_memory_target_mb(
    target_mb: f64,
    row_bytes: usize,
    max_rows: usize,
    min_rows: usize,
    buffers: usize,
    reserve_bytes: usize,
) -> usize {
    if max_rows == 0 {
        return 1;
    }
    let floor_rows = min_rows.max(1).min(max_rows);
    if !(target_mb.is_finite() && target_mb > 0.0) {
        return floor_rows;
    }
    let target_bytes_f = target_mb * 1024.0_f64 * 1024.0_f64;
    if !(target_bytes_f.is_finite() && target_bytes_f > 0.0) {
        return floor_rows;
    }
    let target_bytes = target_bytes_f.min(usize::MAX as f64) as usize;
    if target_bytes == 0 {
        return floor_rows;
    }
    if reserve_bytes >= target_bytes {
        return floor_rows;
    }
    let bytes_per_row = row_bytes.max(1).saturating_mul(buffers.max(1)).max(1);
    let usable_bytes = target_bytes.saturating_sub(reserve_bytes);
    let rows = usable_bytes.saturating_div(bytes_per_row).max(1);
    rows.max(floor_rows).min(max_rows)
}

// ---------------------------
// Variant metadata
// ---------------------------
#[derive(Clone, Debug)]
pub struct SiteInfo {
    pub chrom: String,
    pub pos: i32,
    pub snp: String,
    pub ref_allele: String,
    pub alt_allele: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BimRangeSelection {
    Keep,
    Skip,
    Stop,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct NormalizedBimRange {
    pub(crate) chrom_key: String,
    pub(crate) start: i64,
    pub(crate) end: i64,
}

pub(crate) fn normalize_bim_chrom_key(chrom: &str) -> String {
    let trimmed = chrom.trim();
    let stripped = if trimmed
        .get(..3)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("chr"))
    {
        &trimmed[3..]
    } else {
        trimmed
    };
    if stripped.is_ascii() {
        stripped.to_ascii_uppercase()
    } else {
        stripped.to_uppercase()
    }
}

pub(crate) fn normalize_bimranges(
    bimranges: Option<Vec<(String, i64, i64)>>,
) -> Result<Vec<NormalizedBimRange>, String> {
    let Some(raw) = bimranges else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(raw.len());
    for (idx, (chrom, start, end)) in raw.into_iter().enumerate() {
        let chrom_key = normalize_bim_chrom_key(&chrom);
        if chrom_key.is_empty() {
            return Err(format!("bimranges[{idx}] chromosome must not be empty"));
        }
        if start < 0 || end < 0 {
            return Err(format!(
                "bimranges[{idx}] has invalid bounds ({start}, {end})"
            ));
        }
        let (lo, hi) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
        out.push(NormalizedBimRange {
            chrom_key,
            start: lo,
            end: hi,
        });
    }
    Ok(out)
}

#[inline]
pub(crate) fn site_matches_bimranges(chrom: &str, pos: i32, ranges: &[NormalizedBimRange]) -> bool {
    let trimmed = chrom.trim();
    let stripped = if trimmed
        .get(..3)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("chr"))
    {
        &trimmed[3..]
    } else {
        trimmed
    };
    let pos = i64::from(pos);
    ranges.iter().any(|r| {
        pos >= r.start
            && pos <= r.end
            && if stripped.is_ascii() {
                r.chrom_key.eq_ignore_ascii_case(stripped)
            } else {
                r.chrom_key == stripped.to_uppercase()
            }
    })
}

#[derive(Default)]
pub(crate) struct RawBimChunk {
    pub(crate) data: Vec<u8>,
    pub(crate) lines: Vec<(usize, usize, usize)>,
}

#[derive(Clone)]
pub(crate) struct RawBimLineParser {
    path: PathBuf,
    pvar_columns: Option<PvarColumnIndices>,
}

impl RawBimLineParser {
    #[inline]
    pub(crate) fn parse_line_fields<'a>(
        &self,
        raw: &'a RawBimChunk,
        idx: usize,
    ) -> Result<(&'a str, i32, &'a str, &'a str, &'a str), String> {
        let (start, end, line_no) = raw.lines[idx];
        let line = std::str::from_utf8(&raw.data[start..end])
            .map_err(|e| format!("{}:{}: {}", self.path.display(), line_no, e))?;
        if let Some(columns) = self.pvar_columns {
            let f = parse_pvar_fields(&self.path, line_no, line.trim_end(), columns)?;
            Ok((f.chrom, f.pos, f.snp, f.ref_allele, f.alt_allele))
        } else {
            let f = parse_bim_fields(&self.path, line_no, line)?;
            Ok((f.chrom, f.pos, f.snp, f.ref_allele, f.alt_allele))
        }
    }
}

pub struct BimChunkReader {
    path: PathBuf,
    reader: Box<dyn BufRead + Send>,
    next_row: usize,
    pvar_columns: Option<PvarColumnIndices>,
}

#[derive(Clone, Copy, Debug)]
struct PvarColumnIndices {
    chrom: usize,
    pos: usize,
    id: usize,
    ref_allele: usize,
    alt_allele: usize,
}

struct BimLineFields<'a> {
    chrom: &'a str,
    snp: &'a str,
    pos: i32,
    ref_allele: &'a str,
    alt_allele: &'a str,
}

struct PvarLineFields<'a> {
    chrom: &'a str,
    snp: &'a str,
    pos: i32,
    ref_allele: &'a str,
    alt_allele: &'a str,
}

impl BimChunkReader {
    pub fn open(prefix: &str) -> Result<Self, String> {
        let raw_prefix = prefix;
        let pgen_source = genotype_prefix_uses_pgen(raw_prefix);
        let prefix = if pgen_source {
            crate::pgen::normalize_pgen_prefix(raw_prefix)
        } else {
            normalize_genotype_prefix(raw_prefix)
        };
        let path = if pgen_source {
            crate::pgen::pvar_path_for_prefix(&prefix)
        } else {
            PathBuf::from(format!("{prefix}.bim"))
        };
        let mut reader = if let Some(resident_reader) =
            crate::gload::open_resident_variant_meta_reader(raw_prefix)?
        {
            resident_reader
        } else if pgen_source {
            crate::pgen::open_text_reader(&path)?
        } else {
            let file = File::open(&path).map_err(|e| e.to_string())?;
            crate::gload::hint_file_sequential(&file);
            Box::new(BufReader::with_capacity(8 * 1024 * 1024, file))
        };
        let pvar_columns = if pgen_source {
            Some({
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader
                        .read_line(&mut line)
                        .map_err(|e| format!("{}: {e}", path.display()))?
                        == 0
                    {
                        return Err(format!("{}: missing #CHROM PVAR header", path.display()));
                    }
                    let trimmed = line.trim();
                    if trimmed.starts_with("##") || trimmed.is_empty() {
                        continue;
                    }
                    if trimmed.starts_with('#') {
                        let columns = trimmed
                            .split_whitespace()
                            .map(|field| field.trim_start_matches('#').to_ascii_uppercase())
                            .collect::<Vec<_>>();
                        let column_index = |name: &str| {
                            columns
                                .iter()
                                .position(|field| field == name)
                                .ok_or_else(|| {
                                    format!("{}: PVAR header is missing {name}", path.display())
                                })
                        };
                        break PvarColumnIndices {
                            chrom: column_index("CHROM")?,
                            pos: column_index("POS")?,
                            id: column_index("ID")?,
                            ref_allele: column_index("REF")?,
                            alt_allele: column_index("ALT")?,
                        };
                    }
                    return Err(format!(
                        "{}: PVAR data appears before #CHROM header",
                        path.display()
                    ));
                }
            })
        } else {
            None
        };
        Ok(Self {
            path,
            reader,
            next_row: 0usize,
            pvar_columns,
        })
    }

    pub fn read_range(&mut self, start: usize, end: usize) -> Result<Vec<SiteInfo>, String> {
        if start > end {
            return Err(format!("invalid BIM range: start {start} > end {end}"));
        }
        if start < self.next_row {
            return Err(format!(
                "BIM range must be read sequentially: requested start {start} < current {}",
                self.next_row
            ));
        }
        if start == end {
            return Ok(Vec::new());
        }

        let mut line = String::new();
        while self.next_row < start {
            let row_idx = self.read_next_line_into(&mut line)?.ok_or_else(|| {
                format!(
                    "BIM ended early: needed row {start} but only saw {} rows from {}",
                    self.next_row,
                    self.path.display()
                )
            })?;
            let trimmed = line.trim_end();
            if let Some(columns) = self.pvar_columns {
                validate_pvar_line(&self.path, row_idx + 1, trimmed, columns)?;
            } else {
                validate_bim_line(&self.path, row_idx + 1, trimmed)?;
            }
        }

        let mut sites = Vec::with_capacity(end - start);
        while self.next_row < end {
            let row_idx = self.read_next_line_into(&mut line)?.ok_or_else(|| {
                format!(
                    "BIM ended early: needed row {end} but only saw {} rows from {}",
                    self.next_row,
                    self.path.display()
                )
            })?;
            let trimmed = line.trim_end();
            let site = if let Some(columns) = self.pvar_columns {
                parse_pvar_line(&self.path, row_idx + 1, trimmed, columns)?
            } else {
                parse_bim_line(&self.path, row_idx + 1, trimmed)?
            };
            sites.push(site);
        }
        Ok(sites)
    }

    /// Read raw line bytes for `[start, end)` into a reusable `RawBimChunk`
    /// without field splitting or per-row `String` allocations.
    pub(crate) fn read_raw_range(
        &mut self,
        start: usize,
        end: usize,
        out: &mut RawBimChunk,
    ) -> Result<(), String> {
        if start > end {
            return Err(format!("invalid BIM range: start {start} > end {end}"));
        }
        if start < self.next_row {
            return Err(format!(
                "BIM range must be read sequentially: requested start {start} < current {}",
                self.next_row
            ));
        }
        out.data.clear();
        out.lines.clear();
        if start == end {
            return Ok(());
        }

        let mut skip_buf = Vec::new();
        while self.next_row < start {
            skip_buf.clear();
            let row_idx = self
                .read_next_raw_line_into(&mut skip_buf)?
                .ok_or_else(|| {
                    format!(
                        "BIM ended early: needed row {start} but only saw {} rows from {}",
                        self.next_row,
                        self.path.display()
                    )
                })?;
            let line = std::str::from_utf8(&skip_buf)
                .map_err(|e| format!("{}:{}: {}", self.path.display(), row_idx + 1, e))?
                .trim_end();
            if let Some(columns) = self.pvar_columns {
                validate_pvar_line(&self.path, row_idx + 1, line, columns)?;
            } else {
                validate_bim_line(&self.path, row_idx + 1, line)?;
            }
        }

        out.lines.reserve(end - start);
        while self.next_row < end {
            let line_start = out.data.len();
            let Some(row_idx) = self.read_next_raw_line_into(&mut out.data)? else {
                return Err(format!(
                    "BIM ended early: needed row {end} but only saw {} rows from {}",
                    self.next_row,
                    self.path.display()
                ));
            };
            let mut line_end = out.data.len();
            while line_end > line_start && matches!(out.data[line_end - 1], b'\n' | b'\r') {
                line_end -= 1;
            }
            out.lines.push((line_start, line_end, row_idx + 1));
        }
        Ok(())
    }

    /// Parse a previously read `RawBimChunk`, validating every row while only
    /// invoking `on_kept` for rows where `keep(offset)` is true.
    pub(crate) fn parse_raw_chunk_masked_with<K, F>(
        &self,
        raw: &RawBimChunk,
        mut keep: K,
        mut on_kept: F,
    ) -> Result<(), String>
    where
        K: FnMut(usize) -> bool,
        F: FnMut(usize, &str, i32, &str, &str, &str),
    {
        if let Some(columns) = self.pvar_columns {
            for (offset, &(start, end, line_no)) in raw.lines.iter().enumerate() {
                let line = std::str::from_utf8(&raw.data[start..end])
                    .map_err(|e| format!("{}:{}: {}", self.path.display(), line_no, e))?
                    .trim_end();
                if keep(offset) {
                    let f = parse_pvar_fields(&self.path, line_no, line, columns)?;
                    on_kept(offset, f.chrom, f.pos, f.snp, f.ref_allele, f.alt_allele);
                } else {
                    validate_pvar_line(&self.path, line_no, line, columns)?;
                }
            }
        } else {
            for (offset, &(start, end, line_no)) in raw.lines.iter().enumerate() {
                let line = std::str::from_utf8(&raw.data[start..end])
                    .map_err(|e| format!("{}:{}: {}", self.path.display(), line_no, e))?;
                let f = parse_bim_fields(&self.path, line_no, line)?;
                if keep(offset) {
                    on_kept(offset, f.chrom, f.pos, f.snp, f.ref_allele, f.alt_allele);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn next_site(&mut self) -> Result<Option<SiteInfo>, String> {
        self.read_next_site()
    }

    /// Read a sequential BIM/PVAR range while materializing only rows accepted
    /// by `select`. Every row is still parsed and validated. The callback sees
    /// borrowed metadata, so callers can inspect chromosome and position
    /// without allocating a complete `SiteInfo` for skipped rows.
    pub(crate) fn read_range_filtered<F>(
        &mut self,
        start: usize,
        end: usize,
        mut select: F,
    ) -> Result<(Vec<(usize, SiteInfo)>, usize), String>
    where
        F: FnMut(usize, &str, i32) -> Result<BimRangeSelection, String>,
    {
        if start > end {
            return Err(format!("invalid BIM range: start {start} > end {end}"));
        }
        if start < self.next_row {
            return Err(format!(
                "BIM range must be read sequentially: requested start {start} < current {}",
                self.next_row
            ));
        }

        let mut line = String::new();
        while self.next_row < start {
            self.read_next_line_into(&mut line)?.ok_or_else(|| {
                format!(
                    "BIM ended early: needed row {start} but only saw {} rows from {}",
                    self.next_row,
                    self.path.display()
                )
            })?;
        }

        let expected_rows = end.saturating_sub(start);
        let mut sites = Vec::with_capacity(expected_rows.min(4096));
        let mut scanned = 0usize;
        for _ in 0..expected_rows {
            let row_idx = self.read_next_line_into(&mut line)?.ok_or_else(|| {
                format!(
                    "BIM ended early: needed row {end} but only saw {} rows from {}",
                    self.next_row,
                    self.path.display()
                )
            })?;
            scanned = scanned.saturating_add(1);
            let line = line.trim_end();
            let (selection, site) = if let Some(columns) = self.pvar_columns {
                let fields = parse_pvar_fields(&self.path, row_idx + 1, line, columns)?;
                let selection = select(row_idx, fields.chrom, fields.pos)?;
                let site = (selection == BimRangeSelection::Keep)
                    .then(|| site_info_from_pvar_fields(fields));
                (selection, site)
            } else {
                let fields = parse_bim_fields(&self.path, row_idx + 1, line)?;
                let selection = select(row_idx, fields.chrom, fields.pos)?;
                let site = (selection == BimRangeSelection::Keep)
                    .then(|| site_info_from_bim_fields(fields));
                (selection, site)
            };
            if let Some(site) = site {
                sites.push((row_idx, site));
            }
            if selection == BimRangeSelection::Stop {
                break;
            }
        }
        Ok((sites, scanned))
    }

    /// Count sites matching any normalized BIM/PVAR range without allocating
    /// per-site metadata strings.
    pub(crate) fn count_matching_sites(
        &mut self,
        ranges: &[NormalizedBimRange],
    ) -> Result<usize, String> {
        let mut line = String::new();
        let mut matched = 0usize;
        while let Some(row_idx) = self.read_next_line_into(&mut line)? {
            let trimmed = line.trim_end();
            let (chrom, pos) = if let Some(columns) = self.pvar_columns {
                let fields = parse_pvar_fields(&self.path, row_idx + 1, trimmed, columns)?;
                (fields.chrom, fields.pos)
            } else {
                let fields = parse_bim_fields(&self.path, row_idx + 1, trimmed)?;
                (fields.chrom, fields.pos)
            };
            if ranges.is_empty() || site_matches_bimranges(chrom, pos, ranges) {
                matched = matched.saturating_add(1);
            }
        }
        Ok(matched)
    }

    /// Stream every site in `.bim`/`.pvar` (including resident variant metadata)
    /// into `on_site` using a single reusable line buffer, avoiding per-row
    /// `String` / `SiteInfo` heap allocations.
    pub(crate) fn for_each_site_borrowed<F>(&mut self, mut on_site: F) -> Result<(), String>
    where
        F: FnMut(&str, i32, &str, &str, &str),
    {
        let mut line = String::new();
        while let Some(row_idx) = self.read_next_line_into(&mut line)? {
            let trimmed = line.trim_end();
            if let Some(columns) = self.pvar_columns {
                let fields = parse_pvar_fields(&self.path, row_idx + 1, trimmed, columns)?;
                on_site(
                    fields.chrom,
                    fields.pos,
                    fields.snp,
                    fields.ref_allele,
                    fields.alt_allele,
                );
            } else {
                let fields = parse_bim_fields(&self.path, row_idx + 1, trimmed)?;
                on_site(
                    fields.chrom,
                    fields.pos,
                    fields.snp,
                    fields.ref_allele,
                    fields.alt_allele,
                );
            }
        }
        Ok(())
    }

    /// Stream `(chrom, pos)` for every site in `.bim`/`.pvar` (including
    /// resident variant metadata) with strict `i64` coordinate parsing on both
    /// BIM and PVAR inputs. Invalid or non-integer coordinates always return
    /// an error rather than defaulting to `0`, and coordinates above `i32::MAX`
    /// are preserved losslessly.
    pub(crate) fn for_each_chrom_pos_i64<F>(&mut self, mut on_site: F) -> Result<(), String>
    where
        F: FnMut(&str, i64),
    {
        let mut line = String::new();
        while let Some(row_idx) = self.read_next_line_into(&mut line)? {
            let line_no = row_idx + 1;
            let trimmed = line.trim_end();
            if let Some(columns) = self.pvar_columns {
                let max_col = columns.chrom.max(columns.pos);
                let mut chrom_raw: Option<&str> = None;
                let mut pos_raw: Option<&str> = None;
                for (idx, tok) in trimmed.split_whitespace().enumerate() {
                    if idx == columns.chrom {
                        chrom_raw = Some(tok);
                    }
                    if idx == columns.pos {
                        pos_raw = Some(tok);
                    }
                    if idx >= max_col {
                        break;
                    }
                }
                let chrom = chrom_raw.ok_or_else(|| {
                    format!("{}:{line_no}: PVAR row is missing CHROM", self.path.display())
                })?;
                let pos_tok = pos_raw.ok_or_else(|| {
                    format!("{}:{line_no}: PVAR row is missing POS", self.path.display())
                })?;
                let pos = pos_tok.parse::<i64>().map_err(|e| {
                    format!(
                        "{}:{line_no}: invalid POS '{pos_tok}': {e}",
                        self.path.display()
                    )
                })?;
                on_site(chrom, pos);
            } else {
                let mut cols = trimmed.split_whitespace();
                let chrom = cols.next().ok_or_else(|| {
                    format!(
                        "malformed BIM line {} in {}: expected 6 columns",
                        line_no,
                        self.path.display()
                    )
                })?;
                let _snp = cols.next().ok_or_else(|| {
                    format!(
                        "malformed BIM line {} in {}: expected 6 columns",
                        line_no,
                        self.path.display()
                    )
                })?;
                let _cm = cols.next().ok_or_else(|| {
                    format!(
                        "malformed BIM line {} in {}: expected 6 columns",
                        line_no,
                        self.path.display()
                    )
                })?;
                let pos_tok = cols.next().ok_or_else(|| {
                    format!(
                        "malformed BIM line {} in {}: expected 6 columns",
                        line_no,
                        self.path.display()
                    )
                })?;
                let _a1 = cols.next().ok_or_else(|| {
                    format!(
                        "malformed BIM line {} in {}: expected 6 columns",
                        line_no,
                        self.path.display()
                    )
                })?;
                let _a2 = cols.next().ok_or_else(|| {
                    format!(
                        "malformed BIM line {} in {}: expected 6 columns",
                        line_no,
                        self.path.display()
                    )
                })?;
                let pos = pos_tok.parse::<i64>().map_err(|e| {
                    format!(
                        "{}:{line_no}: invalid POS '{pos_tok}': {e}",
                        self.path.display()
                    )
                })?;
                on_site(chrom, pos);
            }
        }
        Ok(())
    }

    /// Read a sequential BIM range while materializing only rows selected by
    /// `keep`. Unselected rows are still checked for the six required BIM
    /// fields, but their String payload is never allocated.
    pub fn read_range_masked(
        &mut self,
        start: usize,
        end: usize,
        keep: &[bool],
    ) -> Result<Vec<SiteInfo>, String> {
        if start > end {
            return Err(format!("invalid BIM range: start {start} > end {end}"));
        }
        if keep.len() != end.saturating_sub(start) {
            return Err(format!(
                "BIM mask length mismatch: got {}, expected {}",
                keep.len(),
                end.saturating_sub(start)
            ));
        }
        if start < self.next_row {
            return Err(format!(
                "BIM range must be read sequentially: requested start {start} < current {}",
                self.next_row
            ));
        }

        let mut line = String::new();
        while self.next_row < start {
            self.read_next_line_into(&mut line)?.ok_or_else(|| {
                format!(
                    "BIM ended early: needed row {start} but only saw {} rows from {}",
                    self.next_row,
                    self.path.display()
                )
            })?;
        }

        let kept_n = keep.iter().filter(|&&selected| selected).count();
        let mut sites = Vec::with_capacity(kept_n);
        for &selected in keep.iter() {
            let row_idx = self.read_next_line_into(&mut line)?.ok_or_else(|| {
                format!(
                    "BIM ended early: needed row {end} but only saw {} rows from {}",
                    self.next_row,
                    self.path.display()
                )
            })?;
            let line = line.trim_end();
            if selected {
                let site = if let Some(columns) = self.pvar_columns {
                    parse_pvar_line(&self.path, row_idx + 1, line, columns)?
                } else {
                    parse_bim_line(&self.path, row_idx + 1, line)?
                };
                sites.push(site);
            } else {
                if let Some(columns) = self.pvar_columns {
                    validate_pvar_line(&self.path, row_idx + 1, line, columns)?;
                } else {
                    validate_bim_line(&self.path, row_idx + 1, line)?;
                }
            }
        }
        Ok(sites)
    }

    pub fn read_selected_rows(&mut self, row_indices: &[usize]) -> Result<Vec<SiteInfo>, String> {
        if row_indices.is_empty() {
            return Ok(Vec::new());
        }
        let mut sites = Vec::with_capacity(row_indices.len());
        let mut prev = None::<usize>;
        let mut line = String::new();
        for &target in row_indices {
            if let Some(prev_idx) = prev {
                if target < prev_idx {
                    return Err(format!(
                        "BIM selected rows must be nondecreasing: requested {target} after {prev_idx}"
                    ));
                }
            }
            if target < self.next_row {
                return Err(format!(
                    "BIM selected rows must be read sequentially: requested row {target} < current {}",
                    self.next_row
                ));
            }
            while self.next_row < target {
                let row_idx = self.read_next_line_into(&mut line)?.ok_or_else(|| {
                    format!(
                        "BIM ended early: needed row {target} but only saw {} rows from {}",
                        self.next_row,
                        self.path.display()
                    )
                })?;
                let trimmed = line.trim_end();
                if let Some(columns) = self.pvar_columns {
                    validate_pvar_line(&self.path, row_idx + 1, trimmed, columns)?;
                } else {
                    validate_bim_line(&self.path, row_idx + 1, trimmed)?;
                }
            }
            let row_idx = self.read_next_line_into(&mut line)?.ok_or_else(|| {
                format!(
                    "BIM ended early: needed row {target} but only saw {} rows from {}",
                    self.next_row,
                    self.path.display()
                )
            })?;
            let trimmed = line.trim_end();
            let site = if let Some(columns) = self.pvar_columns {
                parse_pvar_line(&self.path, row_idx + 1, trimmed, columns)?
            } else {
                parse_bim_line(&self.path, row_idx + 1, trimmed)?
            };
            sites.push(site);
            prev = Some(target);
        }
        Ok(sites)
    }

    /// Return a `Send + Sync` parser handle for decoding lines from a `RawBimChunk`
    /// across worker threads without per-row `SiteInfo` / `String` allocations.
    pub(crate) fn line_parser(&self) -> RawBimLineParser {
        RawBimLineParser {
            path: self.path.clone(),
            pvar_columns: self.pvar_columns,
        }
    }

    /// Read raw line bytes for strictly/monotonically increasing `row_indices`
    /// into a reusable `RawBimChunk` without per-row `String` allocations.
    pub(crate) fn read_selected_raw_rows(
        &mut self,
        row_indices: &[usize],
        out: &mut RawBimChunk,
    ) -> Result<(), String> {
        out.data.clear();
        out.lines.clear();
        if row_indices.is_empty() {
            return Ok(());
        }
        out.lines.reserve(row_indices.len());
        let mut prev = None::<usize>;
        let mut skip_buf = Vec::<u8>::new();
        for &target in row_indices {
            if let Some(prev_idx) = prev {
                if target < prev_idx {
                    return Err(format!(
                        "BIM selected rows must be nondecreasing: requested {target} after {prev_idx}"
                    ));
                }
            }
            if target < self.next_row {
                return Err(format!(
                    "BIM selected rows must be read sequentially: requested row {target} < current {}",
                    self.next_row
                ));
            }
            while self.next_row < target {
                skip_buf.clear();
                let row_idx = self
                    .read_next_raw_line_into(&mut skip_buf)?
                    .ok_or_else(|| {
                        format!(
                            "BIM ended early: needed row {target} but only saw {} rows from {}",
                            self.next_row,
                            self.path.display()
                        )
                    })?;
                let line = std::str::from_utf8(&skip_buf)
                    .map_err(|e| format!("{}:{}: {}", self.path.display(), row_idx + 1, e))?
                    .trim_end();
                if let Some(columns) = self.pvar_columns {
                    validate_pvar_line(&self.path, row_idx + 1, line, columns)?;
                } else {
                    validate_bim_line(&self.path, row_idx + 1, line)?;
                }
            }
            let line_start = out.data.len();
            let row_idx = self
                .read_next_raw_line_into(&mut out.data)?
                .ok_or_else(|| {
                    format!(
                        "BIM ended early: needed row {target} but only saw {} rows from {}",
                        self.next_row,
                        self.path.display()
                    )
                })?;
            let mut line_end = out.data.len();
            while line_end > line_start && matches!(out.data[line_end - 1], b'\n' | b'\r') {
                line_end -= 1;
            }
            out.lines.push((line_start, line_end, row_idx + 1));
            prev = Some(target);
        }
        Ok(())
    }

    pub fn ensure_exhausted(&mut self, expected_rows: usize) -> Result<(), String> {
        if self.read_next_line()?.is_none() {
            Ok(())
        } else {
            Err(format!(
                "site count exceeds genotype variant count: expected {expected_rows}, saw extra row {} in {}",
                self.next_row,
                self.path.display()
            ))
        }
    }

    fn read_next_raw_line_into(&mut self, dst: &mut Vec<u8>) -> Result<Option<usize>, String> {
        loop {
            let line_start = dst.len();
            let line_no = self.next_row + 1;
            let bytes = self
                .reader
                .read_until(b'\n', dst)
                .map_err(|e| format!("{}:{}: {}", self.path.display(), line_no, e))?;
            if bytes == 0 {
                return Ok(None);
            }
            if self.pvar_columns.is_some() {
                let content = std::str::from_utf8(&dst[line_start..])
                    .map_err(|e| format!("{}:{}: {}", self.path.display(), line_no, e))?
                    .trim_start();
                if content.is_empty() || content.starts_with('#') {
                    dst.truncate(line_start);
                    continue;
                }
            }
            let row_idx = self.next_row;
            self.next_row = self.next_row.saturating_add(1);
            return Ok(Some(row_idx));
        }
    }

    fn read_next_line_into(&mut self, line: &mut String) -> Result<Option<usize>, String> {
        loop {
            line.clear();
            let line_no = self.next_row + 1;
            let bytes = self
                .reader
                .read_line(line)
                .map_err(|e| format!("{}:{}: {}", self.path.display(), line_no, e))?;
            if bytes == 0 {
                return Ok(None);
            }
            if self.pvar_columns.is_some()
                && (line.trim().is_empty() || line.trim_start().starts_with('#'))
            {
                continue;
            }
            let row_idx = self.next_row;
            self.next_row = self.next_row.saturating_add(1);
            return Ok(Some(row_idx));
        }
    }

    fn read_next_line(&mut self) -> Result<Option<(usize, String)>, String> {
        let mut line = String::new();
        match self.read_next_line_into(&mut line)? {
            Some(row_idx) => Ok(Some((row_idx, line))),
            None => Ok(None),
        }
    }

    fn read_next_site(&mut self) -> Result<Option<SiteInfo>, String> {
        let Some((row_idx, line)) = self.read_next_line()? else {
            return Ok(None);
        };
        if let Some(columns) = self.pvar_columns {
            parse_pvar_line(&self.path, row_idx + 1, line.trim_end(), columns).map(Some)
        } else {
            parse_bim_line(&self.path, row_idx + 1, line.trim_end()).map(Some)
        }
    }
}

// ---------------------------
// PLINK helpers
// ---------------------------
pub(crate) fn normalize_genotype_prefix(path_or_prefix: &str) -> String {
    let mut prefix = path_or_prefix.trim().to_string();
    let lower = prefix.to_ascii_lowercase();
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
            prefix.truncate(prefix.len().saturating_sub(suffix.len()));
            break;
        }
    }
    prefix
}

pub(crate) fn genotype_prefix_uses_pgen(path_or_prefix: &str) -> bool {
    crate::pgen::path_uses_pgen(path_or_prefix)
}

pub fn read_fam(prefix: &str) -> Result<Vec<String>, String> {
    if genotype_prefix_uses_pgen(prefix) {
        return crate::pgen::read_psam_iids(prefix);
    }
    let prefix = normalize_genotype_prefix(prefix);
    let fam_path = format!("{prefix}.fam");
    let file = File::open(&fam_path).map_err(|e| e.to_string())?;
    let reader = BufReader::new(file);

    let mut samples = Vec::new();
    for line in reader.lines() {
        let l = line.map_err(|e| e.to_string())?;
        let mut it = l.split_whitespace();
        it.next(); // FID
        if let Some(iid) = it.next() {
            samples.push(iid.to_string());
        } else {
            return Err(format!("Malformed FAM line: {l}"));
        }
    }
    Ok(samples)
}

/// Return sample indices which PLINK treats as founders for LD calculations.
///
/// A sample is a founder when both parental IDs are missing in the FAM file.
pub fn read_fam_founder_indices(prefix: &str) -> Result<Vec<usize>, String> {
    if genotype_prefix_uses_pgen(prefix) {
        let pgen_prefix = normalize_genotype_prefix(prefix);
        let psam_path = format!("{pgen_prefix}.psam");
        let file = File::open(&psam_path).map_err(|e| format!("{psam_path}: {e}"))?;
        let reader = BufReader::new(file);
        let mut header: Option<Vec<String>> = None;
        let mut founder_indices = Vec::new();
        let mut sample_idx = 0usize;
        for (line_idx, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| format!("{psam_path}:{}: {e}", line_idx + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("##") {
                continue;
            }
            let fields = trimmed.split_whitespace().collect::<Vec<_>>();
            if trimmed.starts_with('#') {
                header = Some(
                    fields
                        .iter()
                        .map(|field| field.trim_start_matches('#').to_ascii_uppercase())
                        .collect(),
                );
                continue;
            }
            let (father_idx, mother_idx) = if let Some(columns) = header.as_ref() {
                let father = columns.iter().position(|col| col == "PAT");
                let mother = columns.iter().position(|col| col == "MAT");
                (father, mother)
            } else if fields.len() >= 4 {
                (Some(2), Some(3))
            } else {
                (None, None)
            };
            let founder = match (father_idx, mother_idx) {
                (Some(father), Some(mother)) => {
                    fields.get(father).is_some_and(|value| *value == "0")
                        && fields.get(mother).is_some_and(|value| *value == "0")
                }
                _ => true,
            };
            if founder {
                founder_indices.push(sample_idx);
            }
            sample_idx = sample_idx.saturating_add(1);
        }
        if sample_idx == 0 {
            return Err(format!("PSAM contains zero samples: {psam_path}"));
        }
        return Ok(founder_indices);
    }
    let prefix = normalize_genotype_prefix(prefix);
    let fam_path = format!("{prefix}.fam");
    let file = File::open(&fam_path).map_err(|e| format!("{fam_path}: {e}"))?;
    let reader = BufReader::new(file);
    let mut founder_indices = Vec::new();
    let mut sample_idx = 0usize;
    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("{fam_path}:{}: {e}", line_idx + 1))?;
        let mut fields = line.split_whitespace();
        let _fid = fields.next();
        let iid = fields.next();
        let father = fields.next();
        let mother = fields.next();
        if iid.is_none() || father.is_none() || mother.is_none() {
            return Err(format!(
                "Malformed FAM line {} (expected FID IID PID MID): {line}",
                line_idx + 1
            ));
        }
        let father_missing = father == Some("0");
        let mother_missing = mother == Some("0");
        if father_missing && mother_missing {
            founder_indices.push(sample_idx);
        }
        sample_idx = sample_idx.saturating_add(1);
    }
    if sample_idx == 0 {
        return Err(format!("FAM contains zero samples: {fam_path}"));
    }
    Ok(founder_indices)
}

#[inline]
fn count_fam_samples(prefix: &str) -> Result<usize, String> {
    if genotype_prefix_uses_pgen(prefix) {
        return crate::pgen::count_psam_samples(prefix);
    }
    let prefix = normalize_genotype_prefix(prefix);
    let fam_path = format!("{prefix}.fam");
    let file = File::open(&fam_path).map_err(|e| e.to_string())?;
    let reader = BufReader::new(file);
    let mut n = 0usize;
    for line in reader.lines() {
        let l = line.map_err(|e| e.to_string())?;
        if l.trim().is_empty() {
            continue;
        }
        n = n.saturating_add(1);
    }
    if n == 0 {
        return Err("FAM contains zero samples".to_string());
    }
    Ok(n)
}

pub fn read_bim(prefix: &str) -> Result<Vec<SiteInfo>, String> {
    if genotype_prefix_uses_pgen(prefix) {
        return crate::pgen::read_pvar_sites(prefix).map(|sites| {
            sites
                .into_iter()
                .map(|site| SiteInfo {
                    chrom: site.chrom,
                    pos: site.pos,
                    snp: site.id,
                    ref_allele: site.ref_allele,
                    alt_allele: site.alt_allele,
                })
                .collect()
        });
    }
    let prefix = normalize_genotype_prefix(prefix);
    let bim_path = PathBuf::from(format!("{prefix}.bim"));
    read_bim_file(&bim_path)
}

pub fn read_bim_columns(
    prefix: &str,
    row_indices: Option<&[usize]>,
) -> Result<(Vec<String>, Vec<i32>, Vec<String>, Vec<String>, Vec<String>), String> {
    if genotype_prefix_uses_pgen(prefix) {
        let sites = read_bim(prefix)?;
        let selected: Vec<SiteInfo> = if let Some(rows) = row_indices {
            let mut selected = Vec::with_capacity(rows.len());
            for &idx in rows {
                selected.push(sites.get(idx).cloned().ok_or_else(|| {
                    format!(
                        "PVAR row index {idx} is out of range ({} variants)",
                        sites.len()
                    )
                })?);
            }
            selected
        } else {
            sites
        };
        return Ok((
            selected.iter().map(|site| site.chrom.clone()).collect(),
            selected.iter().map(|site| site.pos).collect(),
            selected.iter().map(|site| site.snp.clone()).collect(),
            selected
                .iter()
                .map(|site| site.ref_allele.clone())
                .collect(),
            selected
                .iter()
                .map(|site| site.alt_allele.clone())
                .collect(),
        ));
    }
    let prefix = normalize_genotype_prefix(prefix);
    let bim_path = PathBuf::from(format!("{prefix}.bim"));
    read_bim_columns_file(&bim_path, row_indices)
}

// ---------------------------
// VCF open helper
// ---------------------------
const TEXT_IO_BUF_BYTES: usize = 1024 * 1024;

pub fn open_text_maybe_gz(path: &Path) -> Result<Box<dyn BufRead + Send + Sync>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    crate::gload::hint_file_sequential(&file);
    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"))
    {
        let buffered_file = BufReader::with_capacity(TEXT_IO_BUF_BYTES, file);
        Ok(Box::new(BufReader::with_capacity(
            TEXT_IO_BUF_BYTES,
            MultiGzDecoder::new(buffered_file),
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(TEXT_IO_BUF_BYTES, file)))
    }
}

/// Parse a BGZF header's extra subfields to locate the `BC` subfield and
/// return `(block_size_bytes)` (`BSIZE + 1`).
#[inline]
fn parse_bgzf_bsize_from_extra(extra: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i + 4 <= extra.len() {
        let si1 = extra[i];
        let si2 = extra[i + 1];
        let slen = u16::from_le_bytes([extra[i + 2], extra[i + 3]]) as usize;
        let payload_start = i + 4;
        let payload_end = payload_start.checked_add(slen)?;
        if payload_end > extra.len() {
            return None;
        }
        if si1 == b'B' && si2 == b'C' && slen == 2 {
            let bsize = u16::from_le_bytes([extra[payload_start], extra[payload_start + 1]]) as usize;
            return Some(bsize + 1);
        }
        i = payload_end;
    }
    None
}

#[inline]
fn inflate_bgzf_block(deflate_bytes: &[u8], dst: &mut [u8]) -> Result<(), String> {
    let mut dec = DeflateDecoder::new(deflate_bytes);
    dec.read_exact(dst)
        .map_err(|e| format!("BGZF block decompression failed: {e}"))?;
    Ok(())
}

fn read_exact_or_eof(file: &mut File, buf: &mut [u8]) -> Result<usize, String> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = file.read(&mut buf[filled..]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok(filled)
}

enum RawChunkBackend {
    Plain(File),
    Gzip(MultiGzDecoder<BufReader<File>>),
    Bgzf {
        file: File,
        file_pos: u64,
        compressed_buf: Vec<u8>,
    },
    Eof,
}

/// High-throughput line-aligned raw byte chunk reader for `.vcf`/`.hmp` and
/// `.vcf.gz`/`.hmp.gz` files.
///
/// Automatically detects BGZF blocks (`bgzip`/`bcftools`) and inflates batches
/// of blocks in parallel on Rayon; seamlessly falls back to large-buffered
/// `MultiGzDecoder` for standard gzip streams or direct `File` reads for plain text.
pub(crate) struct RawTextChunkReader {
    backend: RawChunkBackend,
    carry: Vec<u8>,
}

impl RawTextChunkReader {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        crate::gload::hint_file_sequential(&file);

        let mut header = [0u8; 12];
        let n = read_exact_or_eof(&mut file, &mut header)?;
        let backend = if n >= 2 && header[0] == 0x1f && header[1] == 0x8b {
            let mut is_bgzf = false;
            if n == 12 && header[2] == 8 && header[3] == 0x04 {
                let xlen = u16::from_le_bytes([header[10], header[11]]) as usize;
                if xlen >= 6 && xlen <= 4096 {
                    let mut extra = vec![0u8; xlen];
                    if read_exact_or_eof(&mut file, &mut extra)? == xlen {
                        if let Some(bsize_plus_1) = parse_bgzf_bsize_from_extra(&extra) {
                            if bsize_plus_1 >= 12 + xlen + 8 {
                                is_bgzf = true;
                            }
                        }
                    }
                }
            }
            file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
            if is_bgzf {
                RawChunkBackend::Bgzf {
                    file,
                    file_pos: 0,
                    compressed_buf: Vec::with_capacity(2 * 1024 * 1024),
                }
            } else {
                RawChunkBackend::Gzip(MultiGzDecoder::new(BufReader::with_capacity(
                    TEXT_IO_BUF_BYTES,
                    file,
                )))
            }
        } else {
            file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
            RawChunkBackend::Plain(file)
        };

        Ok(Self {
            backend,
            carry: Vec::new(),
        })
    }

    /// Prepend unread bytes (e.g. remainder after header parsing) so they are
    /// returned at the start of the next chunk.
    pub(crate) fn push_carry(&mut self, tail: &[u8]) {
        if tail.is_empty() {
            return;
        }
        if self.carry.is_empty() {
            self.carry.extend_from_slice(tail);
        } else {
            let mut merged = Vec::with_capacity(tail.len() + self.carry.len());
            merged.extend_from_slice(tail);
            merged.extend_from_slice(&self.carry);
            self.carry = merged;
        }
    }

    /// Read the next line-aligned raw byte chunk (roughly `target_bytes`).
    /// Every returned chunk ends at a `\n` boundary except possibly the final
    /// chunk at EOF if the input file lacks a trailing newline.
    pub(crate) fn next_chunk(
        &mut self,
        pool: Option<&rayon::ThreadPool>,
        target_bytes: usize,
    ) -> Result<Option<Vec<u8>>, String> {
        let target_bytes = target_bytes.max(256 * 1024);
        loop {
            match &mut self.backend {
                RawChunkBackend::Eof => {
                    if self.carry.is_empty() {
                        return Ok(None);
                    }
                    return Ok(Some(std::mem::take(&mut self.carry)));
                }
                RawChunkBackend::Plain(_) | RawChunkBackend::Gzip(_) => {
                    let mut buf = std::mem::take(&mut self.carry);
                    let read_step = (target_bytes / 4).clamp(256 * 1024, 2 * 1024 * 1024);
                    let mut hit_eof = false;
                    while buf.len() < target_bytes {
                        let old_len = buf.len();
                        buf.resize(old_len + read_step, 0);
                        let n = match &mut self.backend {
                            RawChunkBackend::Plain(f) => {
                                f.read(&mut buf[old_len..]).map_err(|e| e.to_string())?
                            }
                            RawChunkBackend::Gzip(gz) => {
                                gz.read(&mut buf[old_len..]).map_err(|e| e.to_string())?
                            }
                            _ => unreachable!(),
                        };
                        buf.truncate(old_len + n);
                        if n == 0 {
                            hit_eof = true;
                            self.backend = RawChunkBackend::Eof;
                            break;
                        }
                    }
                    if let Some(nl_pos) = buf.iter().rposition(|&b| b == b'\n') {
                        self.carry.extend_from_slice(&buf[nl_pos + 1..]);
                        buf.truncate(nl_pos + 1);
                        return Ok(Some(buf));
                    }
                    if hit_eof {
                        if buf.is_empty() {
                            return Ok(None);
                        }
                        return Ok(Some(buf));
                    }
                    // Single line longer than target_bytes; accumulate in carry.
                    self.carry = buf;
                }
                RawChunkBackend::Bgzf {
                    file,
                    file_pos,
                    compressed_buf,
                } => {
                    const MAX_BGZF_BLOCKS_PER_BATCH: usize = 256;
                    const MAX_BGZF_ISIZE: usize = 1024 * 1024;
                    compressed_buf.clear();
                    let mut blocks: Vec<(usize, usize, usize)> = Vec::with_capacity(128);
                    let mut total_uncompressed = 0usize;
                    let mut hit_eof = false;
                    let mut fallback_to_gzip_pos: Option<u64> = None;

                    while total_uncompressed < target_bytes
                        && blocks.len() < MAX_BGZF_BLOCKS_PER_BATCH
                    {
                        let block_start_pos = *file_pos;
                        let mut hdr = [0u8; 12];
                        let n = read_exact_or_eof(file, &mut hdr)?;
                        if n == 0 {
                            hit_eof = true;
                            break;
                        }
                        if n < 12 || hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 8 || hdr[3] != 0x04
                        {
                            fallback_to_gzip_pos = Some(block_start_pos);
                            break;
                        }
                        let xlen = u16::from_le_bytes([hdr[10], hdr[11]]) as usize;
                        if xlen < 6 || xlen > 4096 {
                            fallback_to_gzip_pos = Some(block_start_pos);
                            break;
                        }
                        let mut extra = [0u8; 64];
                        let block_size_opt = if xlen <= extra.len() {
                            if read_exact_or_eof(file, &mut extra[..xlen])? != xlen {
                                fallback_to_gzip_pos = Some(block_start_pos);
                                break;
                            }
                            parse_bgzf_bsize_from_extra(&extra[..xlen])
                        } else {
                            let mut dyn_extra = vec![0u8; xlen];
                            if read_exact_or_eof(file, &mut dyn_extra)? != xlen {
                                fallback_to_gzip_pos = Some(block_start_pos);
                                break;
                            }
                            parse_bgzf_bsize_from_extra(&dyn_extra)
                        };
                        let Some(block_size) = block_size_opt else {
                            fallback_to_gzip_pos = Some(block_start_pos);
                            break;
                        };
                        let header_len = 12 + xlen;
                        if block_size < header_len + 8 {
                            fallback_to_gzip_pos = Some(block_start_pos);
                            break;
                        }
                        let rem_len = block_size - header_len;
                        let deflate_start = compressed_buf.len();
                        compressed_buf.resize(deflate_start + rem_len, 0);
                        if read_exact_or_eof(file, &mut compressed_buf[deflate_start..])? != rem_len
                        {
                            compressed_buf.truncate(deflate_start);
                            fallback_to_gzip_pos = Some(block_start_pos);
                            break;
                        }
                        let footer_start = deflate_start + rem_len - 8;
                        let expected_isize = u32::from_le_bytes([
                            compressed_buf[footer_start + 4],
                            compressed_buf[footer_start + 5],
                            compressed_buf[footer_start + 6],
                            compressed_buf[footer_start + 7],
                        ]) as usize;
                        if expected_isize > MAX_BGZF_ISIZE {
                            compressed_buf.truncate(deflate_start);
                            fallback_to_gzip_pos = Some(block_start_pos);
                            break;
                        }
                        *file_pos = block_start_pos + block_size as u64;
                        if expected_isize > 0 {
                            blocks.push((deflate_start, footer_start, expected_isize));
                            total_uncompressed = total_uncompressed.saturating_add(expected_isize);
                        }
                    }

                    let mut out = Vec::new();
                    if !blocks.is_empty() {
                        let carry_len = self.carry.len();
                        out.resize(carry_len + total_uncompressed, 0);
                        if carry_len > 0 {
                            out[..carry_len].copy_from_slice(&self.carry);
                            self.carry.clear();
                        }
                        let comp_slice = compressed_buf.as_slice();
                        if blocks.len() >= 2 {
                            if let Some(p) = pool {
                                let mut slices: Vec<(usize, usize, &mut [u8])> =
                                    Vec::with_capacity(blocks.len());
                                let mut rest = &mut out[carry_len..];
                                for &(d_start, d_end, isize_val) in &blocks {
                                    let (head, tail) = rest.split_at_mut(isize_val);
                                    slices.push((d_start, d_end, head));
                                    rest = tail;
                                }
                                p.install(|| {
                                    slices.into_par_iter().try_for_each(
                                        |(d_start, d_end, dst)| {
                                            inflate_bgzf_block(&comp_slice[d_start..d_end], dst)
                                        },
                                    )
                                })?;
                            } else {
                                let mut offset = carry_len;
                                for &(d_start, d_end, isize_val) in &blocks {
                                    inflate_bgzf_block(
                                        &comp_slice[d_start..d_end],
                                        &mut out[offset..offset + isize_val],
                                    )?;
                                    offset += isize_val;
                                }
                            }
                        } else {
                            let (d_start, d_end, isize_val) = blocks[0];
                            inflate_bgzf_block(
                                &comp_slice[d_start..d_end],
                                &mut out[carry_len..carry_len + isize_val],
                            )?;
                        }
                    } else if !self.carry.is_empty() && hit_eof {
                        out = std::mem::take(&mut self.carry);
                    }

                    if let Some(seek_pos) = fallback_to_gzip_pos {
                        let prev = std::mem::replace(&mut self.backend, RawChunkBackend::Eof);
                        if let RawChunkBackend::Bgzf { mut file, .. } = prev {
                            file.seek(SeekFrom::Start(seek_pos))
                                .map_err(|e| e.to_string())?;
                            self.backend = RawChunkBackend::Gzip(MultiGzDecoder::new(
                                BufReader::with_capacity(TEXT_IO_BUF_BYTES, file),
                            ));
                        }
                    } else if hit_eof {
                        self.backend = RawChunkBackend::Eof;
                    }

                    if out.is_empty() {
                        if hit_eof {
                            return Ok(None);
                        }
                        continue;
                    }

                    if let Some(nl_pos) = out.iter().rposition(|&b| b == b'\n') {
                        self.carry.extend_from_slice(&out[nl_pos + 1..]);
                        out.truncate(nl_pos + 1);
                        return Ok(Some(out));
                    }
                    if hit_eof {
                        return Ok(Some(out));
                    }
                    self.carry = out;
                }
            }
        }
    }
}

// ---------------------------
// SNP row processing
// ---------------------------
#[derive(Clone, Copy, Debug)]
pub struct ProcessedSnpRowStats {
    pub missing_count: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DecodedSnpRowCounts {
    pub(crate) alt_sum: f64,
    pub(crate) non_missing: usize,
    pub(crate) het_count: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DecodedSnpPureLineCounts {
    pub(crate) logic_missing: usize,
    pub(crate) hom_alt: usize,
    pub(crate) has_raw_missing: bool,
    pub(crate) has_het: bool,
}

#[inline]
pub(crate) fn scan_snp_row_counts(row: &[f32], apply_het_filter: bool) -> DecodedSnpRowCounts {
    let mut counts = DecodedSnpRowCounts::default();
    for &g in row.iter() {
        if g >= 0.0 {
            counts.alt_sum += g as f64;
            counts.non_missing += 1;
            if apply_het_filter && (g - 1.0).abs() < 1e-6 {
                counts.het_count += 1;
            }
        }
    }
    counts
}

fn process_snp_row_with_precomputed_counts_impl(
    row: &mut [f32],
    ref_allele: &mut String,
    alt_allele: &mut String,
    counts: DecodedSnpRowCounts,
    maf_threshold: f32,
    max_missing_rate: f32,
    fill_missing: bool,
    apply_het_filter: bool,
    het_threshold: f32,
    preserve_alt_orientation: bool,
) -> Option<ProcessedSnpRowStats> {
    let non_missing = counts.non_missing;
    let raw_alt_sum = counts.alt_sum;
    let mut alt_sum = raw_alt_sum;
    let het_count = counts.het_count;
    let n_samples = row.len() as f64;
    if n_samples == 0.0 {
        return None;
    }

    let missing_rate = 1.0 - (non_missing as f64 / n_samples);
    let missing_count = row.len().saturating_sub(non_missing) as u32;
    if !crate::gfreader::rate_within_threshold(missing_rate, max_missing_rate) {
        return None;
    }

    if non_missing == 0 {
        if maf_threshold > 0.0 {
            return None;
        }
        if fill_missing {
            row.fill(0.0);
        }
        return Some(ProcessedSnpRowStats { missing_count });
    }

    if apply_het_filter {
        let het_rate = het_count as f64 / non_missing as f64;
        if !crate::gfreader::rate_within_threshold(het_rate, het_threshold) {
            return None;
        }
    }

    let alt_freq = raw_alt_sum / (2.0 * non_missing as f64);
    if !preserve_alt_orientation && alt_freq > 0.5 {
        for g in row.iter_mut() {
            if *g >= 0.0 {
                *g = 2.0 - *g;
            }
        }
        std::mem::swap(ref_allele, alt_allele);
        alt_sum = 2.0 * non_missing as f64 - raw_alt_sum;
    }

    let maf = alt_freq.min(1.0 - alt_freq);
    if !crate::gfreader::maf_passes_threshold(maf, maf_threshold) {
        return None;
    }

    if fill_missing {
        let mean_g = alt_sum / non_missing as f64;
        let imputed = mean_g as f32;
        for g in row.iter_mut() {
            if *g < 0.0 {
                *g = imputed;
            }
        }
    }

    Some(ProcessedSnpRowStats { missing_count })
}

pub(crate) fn process_snp_row_with_precomputed_counts(
    row: &mut [f32],
    ref_allele: &mut String,
    alt_allele: &mut String,
    counts: DecodedSnpRowCounts,
    maf_threshold: f32,
    max_missing_rate: f32,
    fill_missing: bool,
    apply_het_filter: bool,
    het_threshold: f32,
) -> Option<ProcessedSnpRowStats> {
    process_snp_row_with_precomputed_counts_impl(
        row,
        ref_allele,
        alt_allele,
        counts,
        maf_threshold,
        max_missing_rate,
        fill_missing,
        apply_het_filter,
        het_threshold,
        false,
    )
}

pub(crate) fn process_snp_row_with_precomputed_counts_preserve_alt(
    row: &mut [f32],
    ref_allele: &mut String,
    alt_allele: &mut String,
    counts: DecodedSnpRowCounts,
    maf_threshold: f32,
    max_missing_rate: f32,
    fill_missing: bool,
    apply_het_filter: bool,
    het_threshold: f32,
) -> Option<ProcessedSnpRowStats> {
    process_snp_row_with_precomputed_counts_impl(
        row,
        ref_allele,
        alt_allele,
        counts,
        maf_threshold,
        max_missing_rate,
        fill_missing,
        apply_het_filter,
        het_threshold,
        true,
    )
}

pub fn process_snp_row_with_stats(
    row: &mut [f32],
    ref_allele: &mut String,
    alt_allele: &mut String,
    maf_threshold: f32,
    max_missing_rate: f32,
    fill_missing: bool,
    apply_het_filter: bool,
    het_threshold: f32,
) -> Option<ProcessedSnpRowStats> {
    let counts = scan_snp_row_counts(row, apply_het_filter);
    process_snp_row_with_precomputed_counts(
        row,
        ref_allele,
        alt_allele,
        counts,
        maf_threshold,
        max_missing_rate,
        fill_missing,
        apply_het_filter,
        het_threshold,
    )
}

pub fn process_snp_row_with_stats_preserve_alt(
    row: &mut [f32],
    ref_allele: &mut String,
    alt_allele: &mut String,
    maf_threshold: f32,
    max_missing_rate: f32,
    fill_missing: bool,
    apply_het_filter: bool,
    het_threshold: f32,
) -> Option<ProcessedSnpRowStats> {
    let counts = scan_snp_row_counts(row, apply_het_filter);
    process_snp_row_with_precomputed_counts_preserve_alt(
        row,
        ref_allele,
        alt_allele,
        counts,
        maf_threshold,
        max_missing_rate,
        fill_missing,
        apply_het_filter,
        het_threshold,
    )
}

pub fn process_snp_row(
    row: &mut [f32],
    ref_allele: &mut String,
    alt_allele: &mut String,
    maf_threshold: f32,
    max_missing_rate: f32,
    fill_missing: bool,
    apply_het_filter: bool,
    het_threshold: f32,
) -> bool {
    process_snp_row_with_stats(
        row,
        ref_allele,
        alt_allele,
        maf_threshold,
        max_missing_rate,
        fill_missing,
        apply_het_filter,
        het_threshold,
    )
    .is_some()
}

fn parse_delimiter_char(delimiter: Option<&str>) -> Result<Option<char>, String> {
    match delimiter {
        None => Ok(None),
        Some(s) => {
            let d = s.trim();
            if d.is_empty() {
                return Ok(None);
            }
            if d == "\\t" {
                return Ok(Some('\t'));
            }
            let mut chars = d.chars();
            let ch = chars
                .next()
                .ok_or_else(|| "delimiter is empty".to_string())?;
            if chars.next().is_some() {
                return Err(format!(
                    "delimiter must be a single character or \"\\\\t\", got: {d}"
                ));
            }
            Ok(Some(ch))
        }
    }
}

fn parse_txt_numeric_token(tok: &str) -> Result<f32, String> {
    let t = tok.trim();
    if t.is_empty() {
        return Err("empty token".to_string());
    }
    let up = t.to_ascii_uppercase();
    // Treat common textual missing-value markers as internal missing code.
    if matches!(up.as_str(), "NA" | "NAN" | "NULL" | "." | "-") {
        return Ok(-9.0);
    }
    t.parse::<f32>()
        .map_err(|_| format!("invalid float token: {tok}"))
}

fn split_line_tokens<'a>(line: &'a str, delimiter: Option<char>) -> Vec<&'a str> {
    if let Some(delim) = delimiter {
        if delim.is_ascii_whitespace() {
            line.split_whitespace().collect()
        } else {
            line.split(|c: char| c == delim || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .collect()
        }
    } else {
        line.split(|c: char| c.is_whitespace() || c == ',' || c == ';')
            .filter(|s| !s.is_empty())
            .collect()
    }
}

struct TxtPaths {
    prefix: PathBuf,
    txt_path: Option<PathBuf>,
    npy_path: PathBuf,
    bin_path: Option<PathBuf>,
    id_path: PathBuf,
    src_site_path: Option<PathBuf>,
    src_bim_path: Option<PathBuf>,
    cache_bim_path: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TxtMatrixKind {
    NpyF32,
    Bin01,
}

/// A row-oriented numeric hard-call matrix reader used by `jx imp`.
/// Unlike `TxtSnpIter`, this keeps site metadata in a sequential reader rather
/// than retaining one allocated `SiteInfo` per variant.
pub(crate) struct ImpNumericReader {
    samples: Vec<String>,
    mmap: Mmap,
    data_offset: usize,
    #[allow(dead_code)] // Used by native numeric-reader tests.
    n_samples: usize,
    n_variants: usize,
    row_bytes: usize,
    next_variant: usize,
    sites: ImpSiteStream,
    sites_checked: bool,
}

enum ImpSiteStream {
    Bim(BimChunkReader),
    Text(ImpTextSiteReader),
}

struct ImpTextSiteReader {
    path: PathBuf,
    reader: BufReader<File>,
    line_no: usize,
    delimiter: Option<char>,
    header_seen: bool,
    idx_chr: usize,
    idx_pos: usize,
    idx_ref: usize,
    idx_alt: usize,
    idx_id: Option<usize>,
}

impl ImpTextSiteReader {
    fn open(path: &Path) -> Result<Self, String> {
        Ok(Self {
            path: path.to_path_buf(),
            reader: BufReader::new(
                File::open(path)
                    .map_err(|e| format!("open site metadata {}: {e}", path.display()))?,
            ),
            line_no: 0,
            delimiter: None,
            header_seen: false,
            idx_chr: 0,
            idx_pos: 1,
            idx_ref: 2,
            idx_alt: 3,
            idx_id: None,
        })
    }

    fn next_site(&mut self) -> Result<Option<SiteInfo>, String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .reader
                .read_line(&mut line)
                .map_err(|e| format!("{}:{}: {e}", self.path.display(), self.line_no + 1))?;
            if n == 0 {
                return Ok(None);
            }
            self.line_no += 1;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if self.header_seen && trimmed.starts_with('#') {
                continue;
            }
            if self.delimiter.is_none() {
                self.delimiter = infer_text_delimiter(trimmed);
            }
            let toks = split_line_tokens(trimmed, self.delimiter);
            if toks.is_empty() {
                continue;
            }
            if !self.header_seen {
                self.header_seen = true;
                let low = toks
                    .iter()
                    .map(|x| x.trim().to_ascii_lowercase())
                    .collect::<Vec<_>>();
                let pick = |candidates: &[&str]| {
                    low.iter()
                        .position(|value| candidates.iter().any(|candidate| value == candidate))
                };
                if let (Some(chr), Some(pos), Some(ref_allele), Some(alt_allele)) = (
                    pick(&["#chrom", "chrom", "chr", "chromosome"]),
                    pick(&["pos", "bp", "position", "ps"]),
                    pick(&["ref", "a0", "allele0", "allele_0", "ref_allele"]),
                    pick(&["alt", "a1", "allele1", "allele_1", "alt_allele"]),
                ) {
                    self.idx_chr = chr;
                    self.idx_pos = pos;
                    self.idx_ref = ref_allele;
                    self.idx_alt = alt_allele;
                    self.idx_id = pick(&["snp", "id", "marker", "marker_id", "rs", "rsid"]);
                    continue;
                }
                if trimmed.starts_with('#') {
                    continue;
                }
            }
            if self.idx_pos == 1 && self.idx_ref == 2 && self.idx_alt == 3 && toks.len() >= 6 {
                let strand = toks[1];
                if matches!(strand, "+" | "-" | "0" | "1") && toks[3].parse::<i32>().is_ok() {
                    self.idx_pos = 3;
                    self.idx_ref = 4;
                    self.idx_alt = 5;
                }
            }
            let needed = self
                .idx_chr
                .max(self.idx_pos)
                .max(self.idx_ref)
                .max(self.idx_alt);
            if toks.len() <= needed {
                return Err(format!(
                    "malformed site metadata at {}:{}: {trimmed}",
                    self.path.display(),
                    self.line_no
                ));
            }
            let chrom = toks[self.idx_chr].to_owned();
            let pos = toks[self.idx_pos].parse::<i32>().map_err(|_| {
                format!(
                    "invalid site position at {}:{}: {}",
                    self.path.display(),
                    self.line_no,
                    toks[self.idx_pos]
                )
            })?;
            let id = self
                .idx_id
                .and_then(|index| toks.get(index))
                .map(|value| value.trim())
                .filter(|value| !value.is_empty() && *value != ".")
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{chrom}_{pos}"));
            return Ok(Some(SiteInfo {
                chrom,
                pos,
                snp: id,
                ref_allele: toks[self.idx_ref].to_owned(),
                alt_allele: toks[self.idx_alt].to_owned(),
            }));
        }
    }
}

impl ImpSiteStream {
    fn next_site(&mut self) -> Result<Option<SiteInfo>, String> {
        match self {
            Self::Bim(reader) => reader.next_site(),
            Self::Text(reader) => reader.next_site(),
        }
    }
}

impl ImpNumericReader {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let path_text = path.to_string_lossy();
        let paths = resolve_txt_paths(&path_text)?;
        if paths.bin_path.is_some() || path.extension().is_some_and(|ext| ext == "bin") {
            return Err(format!(
                "{} is a BIN01/k-mer presence matrix (0/1 presence, not diploid genotypes); convert to 0/1/2 hard calls before phasing",
                path.display()
            ));
        }
        let samples = read_id_file(&paths.id_path)?;
        let n_samples = samples.len();
        let (matrix_path, n_variants, n_cols) = if let Some(txt_path) = paths.txt_path.as_ref() {
            let (rows, cols) = ensure_cached_text_npy(txt_path, &paths.npy_path, None, n_samples)?;
            (paths.npy_path.clone(), rows, cols)
        } else {
            (paths.npy_path.clone(), 0, 0)
        };
        let file = File::open(&matrix_path).map_err(|e| {
            format!(
                "open numeric genotype matrix {}: {e}",
                matrix_path.display()
            )
        })?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("map numeric genotype matrix {}: {e}", matrix_path.display()))?;
        let (mapped_variants, mapped_samples, data_offset) = parse_npy_f32_header(&mmap[..])?;
        let (n_variants, n_cols) = if n_variants == 0 {
            (mapped_variants, mapped_samples)
        } else {
            (n_variants, n_cols)
        };
        if mapped_variants != n_variants || mapped_samples != n_cols || n_cols != n_samples {
            return Err(format!(
                "numeric matrix shape mismatch for {}: NPY=({mapped_variants},{mapped_samples}), IDs={}, expected rows={n_variants}",
                matrix_path.display(),
                n_samples
            ));
        }
        let row_bytes = n_samples
            .checked_mul(4)
            .ok_or_else(|| "numeric genotype row byte size overflow".to_string())?;
        let sites = if let Some(bim_path) = paths.src_bim_path.as_ref() {
            let prefix = bim_path.with_extension("");
            ImpSiteStream::Bim(BimChunkReader::open(&prefix.to_string_lossy())?)
        } else if let Some(site_path) = paths.src_site_path.as_ref() {
            let ext = site_path
                .extension()
                .and_then(|value| value.to_str())
                .unwrap_or_default();
            if matches!(ext.to_ascii_lowercase().as_str(), "bsite") {
                return Err(format!(
                    "streaming numeric input does not read binary site metadata {}; provide a text .site or .bim sidecar",
                    site_path.display()
                ));
            }
            ImpSiteStream::Text(ImpTextSiteReader::open(site_path)?)
        } else {
            return Err(format!(
                "numeric input {} requires a .site/.bim sidecar with chromosome, position, REF, and ALT",
                path.display()
            ));
        };
        Ok(Self {
            samples,
            mmap,
            data_offset,
            n_samples,
            n_variants,
            row_bytes,
            next_variant: 0,
            sites,
            sites_checked: false,
        })
    }

    pub(crate) fn samples(&self) -> &[String] {
        &self.samples
    }

    pub(crate) fn next_row(&mut self) -> Result<Option<(Vec<f32>, SiteInfo)>, String> {
        if self.next_variant >= self.n_variants {
            if !self.sites_checked {
                self.sites_checked = true;
                if self.sites.next_site()?.is_some() {
                    return Err(
                        "site metadata contains more rows than the numeric genotype matrix"
                            .to_owned(),
                    );
                }
            }
            return Ok(None);
        }
        let start = self
            .data_offset
            .checked_add(
                self.next_variant
                    .checked_mul(self.row_bytes)
                    .ok_or_else(|| "numeric genotype row offset overflow".to_string())?,
            )
            .ok_or_else(|| "numeric genotype row offset overflow".to_string())?;
        let end = start
            .checked_add(self.row_bytes)
            .ok_or_else(|| "numeric genotype row end overflow".to_string())?;
        let bytes = self.mmap.get(start..end).ok_or_else(|| {
            format!(
                "truncated NPY genotype data at variant {}",
                self.next_variant + 1
            )
        })?;
        let values = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect::<Vec<_>>();
        let site = self.sites.next_site()?.ok_or_else(|| {
            format!(
                "site metadata ended before numeric matrix row {}",
                self.next_variant + 1
            )
        })?;
        self.next_variant += 1;
        Ok(Some((values, site)))
    }
}

fn cache_prefix_path(prefix: &Path) -> PathBuf {
    let name = prefix.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.starts_with('~') {
        return prefix.to_path_buf();
    }
    let mut cached = prefix.to_path_buf();
    cached.set_file_name(format!("~{name}"));
    cached
}

fn strip_cache_prefix(prefix: &Path) -> Option<PathBuf> {
    let name = prefix.file_name()?.to_str()?;
    if !name.starts_with('~') {
        return None;
    }
    let mut original = prefix.to_path_buf();
    original.set_file_name(&name[1..]);
    Some(original)
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os: OsString = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn find_txt_with_prefix(prefix: &Path) -> Option<PathBuf> {
    let txt = append_suffix(prefix, ".txt");
    if txt.exists() {
        return Some(txt);
    }
    let tsv = append_suffix(prefix, ".tsv");
    if tsv.exists() {
        return Some(tsv);
    }
    let csv = append_suffix(prefix, ".csv");
    if csv.exists() {
        return Some(csv);
    }
    None
}

fn find_id_with_prefix(prefix: &Path) -> Option<PathBuf> {
    let bin_id = append_suffix(prefix, ".bin.id");
    if bin_id.exists() {
        return Some(bin_id);
    }
    let id = append_suffix(prefix, ".id");
    if id.exists() {
        return Some(id);
    }
    let fam = append_suffix(prefix, ".fam");
    if fam.exists() {
        return Some(fam);
    }
    None
}

fn find_bin_with_prefix(prefix: &Path) -> Option<PathBuf> {
    let bin = append_suffix(prefix, ".bin");
    if bin.exists() {
        return Some(bin);
    }
    None
}

fn find_site_with_prefix(prefix: &Path) -> Option<PathBuf> {
    let candidates = [
        append_suffix(prefix, ".bsite"),
        append_suffix(prefix, ".bin.site"),
        append_suffix(prefix, ".site"),
        append_suffix(prefix, ".site.tsv"),
        append_suffix(prefix, ".site.txt"),
        append_suffix(prefix, ".site.csv"),
        append_suffix(prefix, ".sites.tsv"),
        append_suffix(prefix, ".sites.txt"),
        append_suffix(prefix, ".sites.csv"),
    ];
    for cand in candidates {
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

fn find_bim_with_prefix(prefix: &Path) -> Option<PathBuf> {
    let bim = append_suffix(prefix, ".bim");
    if bim.exists() {
        return Some(bim);
    }
    None
}

fn resolve_txt_paths(path_or_prefix: &str) -> Result<TxtPaths, String> {
    let input = Path::new(path_or_prefix);
    let ext = input
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());

    if let Some(ext) = ext.as_deref() {
        if matches!(ext, "txt" | "tsv" | "csv") {
            if !input.exists() {
                return Err(format!("text matrix file not found: {}", input.display()));
            }
            let mut prefix = input.with_extension("");
            if let Some(p) = strip_cache_prefix(&prefix) {
                prefix = p;
            }
            let cache_prefix = cache_prefix_path(&prefix);
            let npy_path = append_suffix(&cache_prefix, ".npy");
            let id_path = find_id_with_prefix(&prefix)
                .or_else(|| find_id_with_prefix(&cache_prefix))
                .unwrap_or_else(|| append_suffix(&prefix, ".id"));
            let src_site_path = find_site_with_prefix(&prefix);
            let src_bim_path =
                find_bim_with_prefix(&prefix).or_else(|| find_bim_with_prefix(&cache_prefix));
            let cache_bim_path = append_suffix(&cache_prefix, ".bim");
            return Ok(TxtPaths {
                prefix,
                txt_path: Some(input.to_path_buf()),
                npy_path,
                bin_path: None,
                id_path,
                src_site_path,
                src_bim_path,
                cache_bim_path,
            });
        }
        if ext == "npy" {
            if !input.exists() {
                return Err(format!("NPY file not found: {}", input.display()));
            }
            let cache_prefix = input.with_extension("");
            let prefix = strip_cache_prefix(&cache_prefix).unwrap_or_else(|| cache_prefix.clone());
            let txt_path =
                find_txt_with_prefix(&prefix).or_else(|| find_txt_with_prefix(&cache_prefix));
            let id_path = find_id_with_prefix(&prefix)
                .or_else(|| find_id_with_prefix(&cache_prefix))
                .unwrap_or_else(|| append_suffix(&prefix, ".id"));
            let src_site_path =
                find_site_with_prefix(&prefix).or_else(|| find_site_with_prefix(&cache_prefix));
            let src_bim_path =
                find_bim_with_prefix(&prefix).or_else(|| find_bim_with_prefix(&cache_prefix));
            let cache_bim_path = append_suffix(&cache_prefix_path(&prefix), ".bim");
            return Ok(TxtPaths {
                prefix,
                txt_path,
                npy_path: input.to_path_buf(),
                bin_path: None,
                id_path,
                src_site_path,
                src_bim_path,
                cache_bim_path,
            });
        }
        if ext == "bin" {
            if !input.exists() {
                return Err(format!("BIN file not found: {}", input.display()));
            }
            let cache_prefix = input.with_extension("");
            let prefix = strip_cache_prefix(&cache_prefix).unwrap_or_else(|| cache_prefix.clone());
            let txt_path =
                find_txt_with_prefix(&prefix).or_else(|| find_txt_with_prefix(&cache_prefix));
            let id_path = find_id_with_prefix(&prefix)
                .or_else(|| find_id_with_prefix(&cache_prefix))
                .unwrap_or_else(|| append_suffix(&prefix, ".id"));
            let src_site_path =
                find_site_with_prefix(&prefix).or_else(|| find_site_with_prefix(&cache_prefix));
            let src_bim_path =
                find_bim_with_prefix(&prefix).or_else(|| find_bim_with_prefix(&cache_prefix));
            let cache_bim_path = append_suffix(&cache_prefix_path(&prefix), ".bim");
            let npy_cache_path = append_suffix(&cache_prefix_path(&prefix), ".npy");
            return Ok(TxtPaths {
                prefix,
                txt_path,
                npy_path: npy_cache_path,
                bin_path: Some(input.to_path_buf()),
                id_path,
                src_site_path,
                src_bim_path,
                cache_bim_path,
            });
        }
    }

    if input.exists() && input.is_file() {
        // Unknown extension: treat as text matrix path, cache to "<path>.npy".
        let prefix = strip_cache_prefix(input).unwrap_or_else(|| input.to_path_buf());
        let cache_prefix = cache_prefix_path(&prefix);
        let npy_path = append_suffix(&cache_prefix, ".npy");
        let id_path = find_id_with_prefix(&prefix)
            .or_else(|| find_id_with_prefix(&cache_prefix))
            .unwrap_or_else(|| append_suffix(&prefix, ".id"));
        let src_site_path =
            find_site_with_prefix(&prefix).or_else(|| find_site_with_prefix(&cache_prefix));
        let src_bim_path =
            find_bim_with_prefix(&prefix).or_else(|| find_bim_with_prefix(&cache_prefix));
        let cache_bim_path = append_suffix(&cache_prefix, ".bim");
        return Ok(TxtPaths {
            prefix,
            txt_path: Some(input.to_path_buf()),
            npy_path,
            bin_path: None,
            id_path,
            src_site_path,
            src_bim_path,
            cache_bim_path,
        });
    }

    let raw_prefix = input.to_path_buf();
    let prefix = strip_cache_prefix(&raw_prefix).unwrap_or(raw_prefix.clone());
    let txt_path = find_txt_with_prefix(&prefix).or_else(|| find_txt_with_prefix(&raw_prefix));
    let cache_prefix = cache_prefix_path(&prefix);
    let npy_path = append_suffix(&cache_prefix, ".npy");
    let bin_path = find_bin_with_prefix(&prefix)
        .or_else(|| find_bin_with_prefix(&raw_prefix))
        .or_else(|| find_bin_with_prefix(&cache_prefix));
    let id_path = find_id_with_prefix(&prefix)
        .or_else(|| find_id_with_prefix(&raw_prefix))
        .or_else(|| find_id_with_prefix(&cache_prefix))
        .unwrap_or_else(|| append_suffix(&prefix, ".id"));
    let src_site_path = find_site_with_prefix(&prefix)
        .or_else(|| find_site_with_prefix(&raw_prefix))
        .or_else(|| find_site_with_prefix(&cache_prefix));
    let src_bim_path = find_bim_with_prefix(&prefix)
        .or_else(|| find_bim_with_prefix(&raw_prefix))
        .or_else(|| find_bim_with_prefix(&cache_prefix));
    let cache_bim_path = append_suffix(&cache_prefix, ".bim");
    if !npy_path.exists() && txt_path.is_none() && bin_path.is_none() {
        return Err(format!("text matrix not found: {path_or_prefix}"));
    }
    Ok(TxtPaths {
        prefix,
        txt_path,
        npy_path,
        bin_path,
        id_path,
        src_site_path,
        src_bim_path,
        cache_bim_path,
    })
}

fn read_id_file(path: &Path) -> Result<Vec<String>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let reader = BufReader::new(file);
    let mut samples = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let is_fam = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("fam"))
        .unwrap_or(false);

    for (line_no, line) in reader.lines().enumerate() {
        let l = line.map_err(|e| format!("{}:{}: {}", path.display(), line_no + 1, e))?;
        let trimmed = l.trim();
        if trimmed.is_empty() {
            continue;
        }
        let sid = if is_fam {
            let toks: Vec<&str> = trimmed.split_whitespace().collect();
            if toks.len() < 2 {
                return Err(format!(
                    "{}:{}: expected PLINK FAM line with >=2 columns (FID IID ...)",
                    path.display(),
                    line_no + 1
                ));
            }
            toks[1].to_string()
        } else {
            let toks = split_line_tokens(trimmed, None);
            if toks.len() != 1 {
                return Err(format!(
                    "{}:{}: expected 1 sample ID per line",
                    path.display(),
                    line_no + 1
                ));
            }
            toks[0].to_string()
        };
        if !seen.insert(sid.clone()) {
            return Err(format!("duplicate sample ID in {}: {sid}", path.display()));
        }
        samples.push(sid);
    }
    if samples.is_empty() {
        return Err(format!("no sample IDs found in {}", path.display()));
    }
    Ok(samples)
}

fn infer_text_delimiter(line: &str) -> Option<char> {
    if line.contains(',') && !line.contains('\t') {
        Some(',')
    } else if line.contains('\t') {
        Some('\t')
    } else {
        None
    }
}

#[inline]
fn decode_base_2bit(code: u8) -> char {
    match code & 0b11 {
        0 => 'A',
        1 => 'T',
        2 => 'C',
        _ => 'G',
    }
}

fn decode_kmer_2bit(packed: &[u8], klen: usize) -> String {
    let mut out = String::with_capacity(klen);
    for i in 0..klen {
        let byte = packed[i >> 2];
        let code = (byte >> ((i & 0b11) * 2)) & 0b11;
        out.push(decode_base_2bit(code));
    }
    out
}

#[inline]
fn decode_allele_nibble(code: u8) -> char {
    match code & 0x0F {
        0 => 'A',
        1 => 'T',
        2 => 'C',
        3 => 'G',
        _ => 'N',
    }
}

fn decode_allele_nibbles(packed: &[u8], n_chars: usize) -> String {
    let mut out = String::with_capacity(n_chars.max(1));
    for i in 0..n_chars {
        let b = packed[i >> 1];
        let code = if (i & 1) == 0 {
            b & 0x0F
        } else {
            (b >> 4) & 0x0F
        };
        out.push(decode_allele_nibble(code));
    }
    out
}

fn read_bin_site_file(path: &Path) -> Result<Vec<SiteInfo>, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut header = [0u8; BIN_SITE_HEADER_LEN];
    file.read_exact(&mut header).map_err(|e| {
        format!(
            "failed to read binary site header {}: {}",
            path.display(),
            e
        )
    })?;
    if &header[0..8] != BIN_SITE_MAGIC {
        return Err(format!(
            "invalid binary site magic in {} (expect {:?})",
            path.display(),
            BIN_SITE_MAGIC
        ));
    }
    let n_sites_u64 = u64::from_le_bytes(
        header[8..16]
            .try_into()
            .map_err(|_| "invalid binary site n_sites".to_string())?,
    );
    let n_sites = usize::try_from(n_sites_u64)
        .map_err(|_| "binary site n_sites too large for this platform".to_string())?;

    let mut sites = Vec::with_capacity(n_sites);
    for idx in 0..n_sites {
        let mut len_buf = [0u8; 2];
        file.read_exact(&mut len_buf).map_err(|e| {
            format!(
                "binary site truncated at record {} in {}: {}",
                idx + 1,
                path.display(),
                e
            )
        })?;
        let klen = u16::from_le_bytes(len_buf) as usize;
        if klen == 0 {
            return Err(format!(
                "invalid zero-length k-mer at record {} in {}",
                idx + 1,
                path.display()
            ));
        }
        let nbytes = (klen + 3) / 4;
        let mut packed = vec![0u8; nbytes];
        file.read_exact(&mut packed).map_err(|e| {
            format!(
                "binary site payload truncated at record {} in {}: {}",
                idx + 1,
                path.display(),
                e
            )
        })?;
        let alt = decode_kmer_2bit(&packed, klen);
        let pos = i32::try_from(idx + 1).unwrap_or(i32::MAX);
        let snp = format!("KMER_{pos}");
        sites.push(SiteInfo {
            chrom: "KMER".to_string(),
            pos,
            snp,
            ref_allele: "N".to_string(),
            alt_allele: alt,
        });
    }
    Ok(sites)
}

fn read_bsite_file(path: &Path) -> Result<Vec<SiteInfo>, String> {
    let bytes = load_file_owned(path)?;
    if bytes.len() < LEGACY_BSITE_HEADER_LEN {
        return Err(format!("failed to read bsite header {}", path.display()));
    }
    if &bytes[0..8] != LEGACY_BSITE_MAGIC {
        return Err(format!(
            "invalid bsite magic in {} (expect {:?})",
            path.display(),
            LEGACY_BSITE_MAGIC
        ));
    }
    let version = u16::from_le_bytes(
        bytes[8..10]
            .try_into()
            .map_err(|_| "invalid bsite version".to_string())?,
    );
    if version != LEGACY_BSITE_VERSION {
        return Err(format!(
            "unsupported bsite version {} in {} (expect {})",
            version,
            path.display(),
            LEGACY_BSITE_VERSION
        ));
    }

    let n_sites_u64 = u64::from_le_bytes(
        bytes[12..20]
            .try_into()
            .map_err(|_| "invalid bsite n_sites".to_string())?,
    );
    let n_sites = usize::try_from(n_sites_u64)
        .map_err(|_| "bsite n_sites too large for this platform".to_string())?;
    let n_chrom_u32 = u32::from_le_bytes(
        bytes[20..24]
            .try_into()
            .map_err(|_| "invalid bsite n_chrom".to_string())?,
    );
    let n_chrom = usize::try_from(n_chrom_u32)
        .map_err(|_| "bsite n_chrom too large for this platform".to_string())?;
    let dict_offset_u64 = u64::from_le_bytes(
        bytes[24..32]
            .try_into()
            .map_err(|_| "invalid bsite dictionary offset".to_string())?,
    );
    let dict_offset = usize::try_from(dict_offset_u64)
        .map_err(|_| "bsite dictionary offset too large for this platform".to_string())?;
    if dict_offset < LEGACY_BSITE_HEADER_LEN || dict_offset > bytes.len() {
        return Err(format!(
            "invalid bsite dictionary offset in {}: {}",
            path.display(),
            dict_offset
        ));
    }

    let mut rows: Vec<(usize, u8, i32, String, String)> = Vec::with_capacity(n_sites);
    let mut cur = LEGACY_BSITE_HEADER_LEN;
    for i in 0..n_sites {
        if cur + 13 > dict_offset {
            return Err(format!(
                "bsite truncated at record {} header in {}",
                i + 1,
                path.display()
            ));
        }
        let chrom_code_u32 = u32::from_le_bytes(
            bytes[cur..cur + 4]
                .try_into()
                .map_err(|_| "invalid bsite chrom_code".to_string())?,
        );
        let chrom_code = usize::try_from(chrom_code_u32)
            .map_err(|_| "bsite chrom_code too large for this platform".to_string())?;
        let strand = bytes[cur + 4];
        // reserved for future score functions / display; not used in current SiteInfo.
        let _cm = f32::from_le_bytes(
            bytes[cur + 5..cur + 9]
                .try_into()
                .map_err(|_| "invalid bsite cM".to_string())?,
        );
        let bp = i32::from_le_bytes(
            bytes[cur + 9..cur + 13]
                .try_into()
                .map_err(|_| "invalid bsite bp".to_string())?,
        );
        cur += 13;

        if cur + 2 > dict_offset {
            return Err(format!(
                "bsite truncated at record {} allele0 length in {}",
                i + 1,
                path.display()
            ));
        }
        let a0_len = u16::from_le_bytes(
            bytes[cur..cur + 2]
                .try_into()
                .map_err(|_| "invalid bsite allele0 length".to_string())?,
        ) as usize;
        cur += 2;
        let a0_bytes = if a0_len == 0 { 0 } else { a0_len.div_ceil(2) };
        if cur + a0_bytes > dict_offset {
            return Err(format!(
                "bsite truncated at record {} allele0 payload in {}",
                i + 1,
                path.display()
            ));
        }
        let a0 = if a0_len == 0 {
            "N".to_string()
        } else {
            decode_allele_nibbles(&bytes[cur..cur + a0_bytes], a0_len)
        };
        cur += a0_bytes;

        if cur + 2 > dict_offset {
            return Err(format!(
                "bsite truncated at record {} allele1 length in {}",
                i + 1,
                path.display()
            ));
        }
        let a1_len = u16::from_le_bytes(
            bytes[cur..cur + 2]
                .try_into()
                .map_err(|_| "invalid bsite allele1 length".to_string())?,
        ) as usize;
        cur += 2;
        let a1_bytes = if a1_len == 0 { 0 } else { a1_len.div_ceil(2) };
        if cur + a1_bytes > dict_offset {
            return Err(format!(
                "bsite truncated at record {} allele1 payload in {}",
                i + 1,
                path.display()
            ));
        }
        let a1 = if a1_len == 0 {
            "N".to_string()
        } else {
            decode_allele_nibbles(&bytes[cur..cur + a1_bytes], a1_len)
        };
        cur += a1_bytes;

        rows.push((chrom_code, strand, bp, a0, a1));
    }

    let mut chrom_names: Vec<String> = Vec::with_capacity(n_chrom);
    let mut dcur = dict_offset;
    for i in 0..n_chrom {
        if dcur + 2 > bytes.len() {
            return Err(format!(
                "bsite chromosome dictionary truncated at entry {} in {}",
                i,
                path.display()
            ));
        }
        let slen = u16::from_le_bytes(
            bytes[dcur..dcur + 2]
                .try_into()
                .map_err(|_| "invalid bsite chromosome length".to_string())?,
        ) as usize;
        dcur += 2;
        if dcur + slen > bytes.len() {
            return Err(format!(
                "bsite chromosome name truncated at entry {} in {}",
                i,
                path.display()
            ));
        }
        let name = String::from_utf8_lossy(&bytes[dcur..dcur + slen]).to_string();
        dcur += slen;
        chrom_names.push(name);
    }

    let mut out: Vec<SiteInfo> = Vec::with_capacity(rows.len());
    for (i, (chrom_code, strand, bp, allele0, allele1)) in rows.into_iter().enumerate() {
        let chrom_base = chrom_names.get(chrom_code).ok_or_else(|| {
            format!(
                "bsite chromosome code out of range at row {} in {}",
                i + 1,
                path.display()
            )
        })?;
        let chrom = match strand {
            0 => format!("{chrom_base}_1"),
            1 => format!("{chrom_base}_2"),
            _ => chrom_base.clone(),
        };
        let snp = format!("{}_{}", chrom, bp);
        out.push(SiteInfo {
            chrom,
            pos: bp,
            snp,
            ref_allele: allele0,
            alt_allele: allele1,
        });
    }
    Ok(out)
}

fn read_site_file_text(path: &Path) -> Result<Vec<SiteInfo>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let reader = BufReader::new(file);

    let mut sites = Vec::new();
    let mut delimiter: Option<char> = None;
    let mut header_ready = false;
    let mut idx_chr = 0usize;
    let mut idx_pos = 1usize;
    let mut idx_ref = 2usize;
    let mut idx_alt = 3usize;
    let mut idx_snp: Option<usize> = None;

    for (line_no, line) in reader.lines().enumerate() {
        let l = line.map_err(|e| format!("{}:{}: {}", path.display(), line_no + 1, e))?;
        let trimmed = l.trim();
        if trimmed.is_empty() {
            continue;
        }
        if delimiter.is_none() {
            delimiter = infer_text_delimiter(trimmed);
        }
        let toks = split_line_tokens(trimmed, delimiter);
        if toks.is_empty() {
            continue;
        }
        if !header_ready {
            header_ready = true;
            let low: Vec<String> = toks.iter().map(|x| x.trim().to_ascii_lowercase()).collect();
            let pick = |cands: &[&str]| -> Option<usize> {
                low.iter().position(|v| cands.iter().any(|cand| v == cand))
            };
            if let (Some(chr_i), Some(pos_i), Some(ref_i), Some(alt_i)) = (
                pick(&["#chrom", "chrom", "chr", "chromosome"]),
                pick(&["pos", "bp", "position", "ps"]),
                pick(&["ref", "a0", "allele0", "allele_0", "ref_allele"]),
                pick(&["alt", "a1", "allele1", "allele_1", "alt_allele"]),
            ) {
                idx_chr = chr_i;
                idx_pos = pos_i;
                idx_ref = ref_i;
                idx_alt = alt_i;
                idx_snp = pick(&["snp", "id", "marker", "marker_id", "rs", "rsid"]);
                continue;
            }
        }
        if idx_pos == 1 && idx_ref == 2 && idx_alt == 3 && toks.len() >= 6 {
            let strand_tok = toks[1];
            let looks_new_layout =
                matches!(strand_tok, "+" | "-" | "0" | "1") && toks[3].parse::<i32>().is_ok();
            if looks_new_layout {
                idx_pos = 3;
                idx_ref = 4;
                idx_alt = 5;
            }
        }
        if toks.len() <= idx_alt {
            return Err(format!(
                "Malformed site line at {}:{}: {trimmed}",
                path.display(),
                line_no + 1
            ));
        }
        let chrom = toks[idx_chr].to_string();
        let pos: i32 = toks[idx_pos].parse().map_err(|_| {
            format!(
                "invalid position at {}:{} -> {}",
                path.display(),
                line_no + 1,
                toks[idx_pos]
            )
        })?;
        let snp = idx_snp
            .and_then(|i| toks.get(i))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != ".")
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}_{}", chrom, pos));
        sites.push(SiteInfo {
            chrom,
            pos,
            snp,
            ref_allele: toks[idx_ref].to_string(),
            alt_allele: toks[idx_alt].to_string(),
        });
    }
    if sites.is_empty() {
        return Err(format!("no site rows found in {}", path.display()));
    }
    Ok(sites)
}

pub(crate) fn read_site_file(path: &Path) -> Result<Vec<SiteInfo>, String> {
    let mut probe = File::open(path).map_err(|e| e.to_string())?;
    let mut magic = [0u8; 8];
    if probe.read_exact(&mut magic).is_ok() {
        if &magic == BIN_SITE_MAGIC {
            return read_bin_site_file(path);
        }
        if &magic == LEGACY_BSITE_MAGIC {
            return read_bsite_file(path);
        }
    }
    read_site_file_text(path)
}

fn default_sites(n_rows: usize) -> Vec<SiteInfo> {
    let mut sites = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        let pos = i32::try_from(i + 1).unwrap_or(i32::MAX);
        sites.push(SiteInfo {
            chrom: "N".to_string(),
            pos,
            snp: format!("N_{pos}"),
            ref_allele: "N".to_string(),
            alt_allele: "N".to_string(),
        });
    }
    sites
}

fn read_bim_file(path: &Path) -> Result<Vec<SiteInfo>, String> {
    let reader: Box<dyn BufRead + Send> = if let Some(resident_reader) =
        crate::gload::open_resident_variant_meta_reader(&path.to_string_lossy())?
    {
        resident_reader
    } else {
        let file = File::open(path).map_err(|e| e.to_string())?;
        Box::new(BufReader::new(file))
    };

    let mut sites = Vec::new();
    for (line_no, line) in reader.lines().enumerate() {
        let l = line.map_err(|e| format!("{}:{}: {}", path.display(), line_no + 1, e))?;
        sites.push(parse_bim_line(path, line_no + 1, &l)?);
    }
    Ok(sites)
}

#[inline]
fn parse_i32_ascii_or_zero(s: &str) -> i32 {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return 0;
    }
    let (neg, digits) = if bytes[0] == b'-' {
        (true, &bytes[1..])
    } else if bytes[0] == b'+' {
        (false, &bytes[1..])
    } else {
        (false, bytes)
    };
    if digits.is_empty() || digits.len() > 9 {
        return s.parse::<i32>().unwrap_or(0);
    }
    let mut acc: i32 = 0;
    for &b in digits {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return 0;
        }
        acc = acc * 10 + d as i32;
    }
    if neg {
        -acc
    } else {
        acc
    }
}

#[inline]
fn next_ascii_ws_token<'a>(bytes: &'a [u8], cursor: &mut usize) -> Option<&'a str> {
    let len = bytes.len();
    let mut i = *cursor;
    while i < len && matches!(bytes[i], b' ' | b'\t'..=b'\r') {
        i += 1;
    }
    if i >= len {
        *cursor = len;
        return None;
    }
    let start = i;
    while i < len && !matches!(bytes[i], b' ' | b'\t'..=b'\r') {
        i += 1;
    }
    *cursor = i;
    // SAFETY: Caller only invokes this on `line.is_ascii()`, so every byte boundary is valid UTF-8.
    Some(unsafe { std::str::from_utf8_unchecked(&bytes[start..i]) })
}

#[inline]
fn parse_bim_fields<'a>(
    path: &Path,
    line_no: usize,
    line: &'a str,
) -> Result<BimLineFields<'a>, String> {
    let malformed = || {
        format!(
            "Malformed BIM line at {}:{}: {line}",
            path.display(),
            line_no
        )
    };
    if line.is_ascii() {
        let bytes = line.as_bytes();
        let mut cursor = 0usize;
        let chrom_tok = next_ascii_ws_token(bytes, &mut cursor).ok_or_else(malformed)?;
        let snp_tok = next_ascii_ws_token(bytes, &mut cursor).ok_or_else(malformed)?;
        let _cm_tok = next_ascii_ws_token(bytes, &mut cursor).ok_or_else(malformed)?;
        let pos_tok = next_ascii_ws_token(bytes, &mut cursor).ok_or_else(malformed)?;
        let a1_tok = next_ascii_ws_token(bytes, &mut cursor).ok_or_else(malformed)?;
        let a2_tok = next_ascii_ws_token(bytes, &mut cursor).ok_or_else(malformed)?;
        return Ok(BimLineFields {
            chrom: chrom_tok,
            snp: snp_tok,
            pos: parse_i32_ascii_or_zero(pos_tok),
            ref_allele: a1_tok,
            alt_allele: a2_tok,
        });
    }

    let mut cols = line.split_whitespace();
    let chrom_tok = cols.next().ok_or_else(malformed)?;
    let snp_tok = cols.next().ok_or_else(malformed)?;
    let _cm_tok = cols.next().ok_or_else(malformed)?;
    let pos_tok = cols.next().ok_or_else(malformed)?;
    let a1_tok = cols.next().ok_or_else(malformed)?;
    let a2_tok = cols.next().ok_or_else(malformed)?;

    Ok(BimLineFields {
        chrom: chrom_tok,
        snp: snp_tok,
        pos: pos_tok.parse::<i32>().unwrap_or(0),
        ref_allele: a1_tok,
        alt_allele: a2_tok,
    })
}

#[inline]
fn validate_bim_line(path: &Path, line_no: usize, line: &str) -> Result<(), String> {
    parse_bim_fields(path, line_no, line).map(|_| ())
}

#[inline]
fn site_info_from_bim_fields(fields: BimLineFields<'_>) -> SiteInfo {
    SiteInfo {
        chrom: fields.chrom.to_string(),
        pos: fields.pos,
        snp: fields.snp.to_string(),
        ref_allele: fields.ref_allele.to_string(),
        alt_allele: fields.alt_allele.to_string(),
    }
}

#[inline]
fn parse_bim_line(path: &Path, line_no: usize, line: &str) -> Result<SiteInfo, String> {
    parse_bim_fields(path, line_no, line).map(site_info_from_bim_fields)
}

#[inline]
fn parse_pvar_fields<'a>(
    path: &Path,
    line_no: usize,
    line: &'a str,
    columns: PvarColumnIndices,
) -> Result<PvarLineFields<'a>, String> {
    let mut chrom = None;
    let mut pos = None;
    let mut id = None;
    let mut ref_allele = None;
    let mut alt_allele = None;
    let last_column = columns
        .chrom
        .max(columns.pos)
        .max(columns.id)
        .max(columns.ref_allele)
        .max(columns.alt_allele);
    for (index, value) in line.split_whitespace().enumerate() {
        if index == columns.chrom {
            chrom = Some(value);
        }
        if index == columns.pos {
            pos = Some(value);
        }
        if index == columns.id {
            id = Some(value);
        }
        if index == columns.ref_allele {
            ref_allele = Some(value);
        }
        if index == columns.alt_allele {
            alt_allele = Some(value);
        }
        if index >= last_column {
            break;
        }
    }
    let malformed = || {
        format!(
            "Malformed PVAR line at {}:{}: {line}",
            path.display(),
            line_no
        )
    };
    let chrom = chrom.ok_or_else(malformed)?;
    let id = id.ok_or_else(malformed)?;
    let ref_allele = ref_allele.ok_or_else(malformed)?;
    let alt = alt_allele.ok_or_else(malformed)?;
    let pos_token = pos.ok_or_else(malformed)?;
    if alt == "." || alt.contains(',') {
        return Err(format!(
            "{}:{}: only biallelic PGEN variants are supported; ALT={alt}",
            path.display(),
            line_no
        ));
    }
    let pos = pos_token.parse::<i32>().map_err(|e| {
        format!(
            "{}:{}: invalid PVAR POS value: {e}",
            path.display(),
            line_no
        )
    })?;
    Ok(PvarLineFields {
        chrom,
        pos,
        snp: id,
        ref_allele,
        alt_allele: alt,
    })
}

#[inline]
fn validate_pvar_line(
    path: &Path,
    line_no: usize,
    line: &str,
    columns: PvarColumnIndices,
) -> Result<(), String> {
    parse_pvar_fields(path, line_no, line, columns).map(|_| ())
}

#[inline]
fn site_info_from_pvar_fields(fields: PvarLineFields<'_>) -> SiteInfo {
    SiteInfo {
        chrom: fields.chrom.to_string(),
        pos: fields.pos,
        snp: fields.snp.to_string(),
        ref_allele: fields.ref_allele.to_string(),
        alt_allele: fields.alt_allele.to_string(),
    }
}

#[inline]
fn parse_pvar_line(
    path: &Path,
    line_no: usize,
    line: &str,
    columns: PvarColumnIndices,
) -> Result<SiteInfo, String> {
    parse_pvar_fields(path, line_no, line, columns).map(site_info_from_pvar_fields)
}

fn read_bim_columns_file(
    path: &Path,
    row_indices: Option<&[usize]>,
) -> Result<(Vec<String>, Vec<i32>, Vec<String>, Vec<String>, Vec<String>), String> {
    let select = match row_indices {
        Some(idx) if idx.is_empty() => {
            return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()));
        }
        Some(idx) => Some(idx),
        None => None,
    };
    if let Some(idx) = select {
        let is_nondecreasing = idx.windows(2).all(|w| w[0] <= w[1]);
        if !is_nondecreasing {
            let sites = read_bim_file(path)?;
            let mut chrom = Vec::with_capacity(idx.len());
            let mut pos = Vec::with_capacity(idx.len());
            let mut snp = Vec::with_capacity(idx.len());
            let mut allele0 = Vec::with_capacity(idx.len());
            let mut allele1 = Vec::with_capacity(idx.len());
            for &src in idx {
                let site = sites.get(src).ok_or_else(|| {
                    format!("BIM row index out of range: {src} >= {}", sites.len())
                })?;
                chrom.push(site.chrom.clone());
                pos.push(site.pos);
                snp.push(site.snp.clone());
                allele0.push(site.ref_allele.clone());
                allele1.push(site.alt_allele.clone());
            }
            return Ok((chrom, pos, snp, allele0, allele1));
        }
    }

    let reader: Box<dyn BufRead + Send> = if let Some(resident_reader) =
        crate::gload::open_resident_variant_meta_reader(&path.to_string_lossy())?
    {
        resident_reader
    } else {
        let file = File::open(path).map_err(|e| e.to_string())?;
        Box::new(BufReader::new(file))
    };
    let want_len = select.map(|idx| idx.len()).unwrap_or(0);
    let mut chrom = Vec::with_capacity(want_len);
    let mut pos = Vec::with_capacity(want_len);
    let mut snp = Vec::with_capacity(want_len);
    let mut allele0 = Vec::with_capacity(want_len);
    let mut allele1 = Vec::with_capacity(want_len);
    let mut want_ptr = 0usize;

    for (line_no, line) in reader.lines().enumerate() {
        let l = line.map_err(|e| format!("{}:{}: {}", path.display(), line_no + 1, e))?;
        if let Some(idx) = select {
            if want_ptr >= idx.len() {
                break;
            }
            if line_no != idx[want_ptr] {
                continue;
            }
        }
        let site = parse_bim_line(path, line_no + 1, &l)?;
        chrom.push(site.chrom);
        pos.push(site.pos);
        snp.push(site.snp);
        allele0.push(site.ref_allele);
        allele1.push(site.alt_allele);
        if select.is_some() {
            want_ptr += 1;
        }
    }

    if let Some(idx) = select {
        if want_ptr != idx.len() {
            return Err(format!(
                "BIM ended early: needed row {} but only resolved {} selected rows from {}",
                idx[want_ptr],
                want_ptr,
                path.display()
            ));
        }
    }
    Ok((chrom, pos, snp, allele0, allele1))
}

fn write_bim_file(path: &Path, sites: &[SiteInfo]) -> Result<(), String> {
    let file = File::create(path).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(file);
    for s in sites.iter() {
        let sid = if s.snp.trim().is_empty() {
            format!("{}_{}", s.chrom, s.pos)
        } else {
            s.snp.clone()
        };
        writeln!(
            writer,
            "{}\t{}\t0\t{}\t{}\t{}",
            s.chrom, sid, s.pos, s.ref_allele, s.alt_allele
        )
        .map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())
}

fn resolve_txt_sites(paths: &TxtPaths, n_snps: usize) -> Result<Vec<SiteInfo>, String> {
    if let Some(src_site) = paths.src_site_path.as_ref() {
        let sites = read_site_file(src_site)?;
        if sites.len() != n_snps {
            return Err(format!(
                "site row count mismatch: {} has {} rows, expected {}",
                src_site.display(),
                sites.len(),
                n_snps
            ));
        }
        write_bim_file(&paths.cache_bim_path, &sites)?;
        return Ok(sites);
    }

    if let Some(src_bim) = paths.src_bim_path.as_ref() {
        let sites = read_bim_file(src_bim)?;
        if sites.len() != n_snps {
            return Err(format!(
                "bim row count mismatch: {} has {} rows, expected {}",
                src_bim.display(),
                sites.len(),
                n_snps
            ));
        }
        write_bim_file(&paths.cache_bim_path, &sites)?;
        return Ok(sites);
    }

    if paths.cache_bim_path.exists() {
        let sites = read_bim_file(&paths.cache_bim_path)?;
        if sites.len() != n_snps {
            return Err(format!(
                "cached bim row count mismatch: {} has {} rows, expected {}",
                paths.cache_bim_path.display(),
                sites.len(),
                n_snps
            ));
        }
        return Ok(sites);
    }

    let sites = default_sites(n_snps);
    write_bim_file(&paths.cache_bim_path, &sites)?;
    Ok(sites)
}

fn purge_stale_txt_cache(paths: &TxtPaths) -> Result<(), String> {
    // Only compare freshness when the original text matrix is available.
    if paths.txt_path.is_none() || paths.bin_path.is_some() {
        return Ok(());
    }

    let mut source_files: Vec<&Path> = Vec::with_capacity(4);
    if let Some(txt_path) = paths.txt_path.as_ref() {
        source_files.push(txt_path.as_path());
    }
    source_files.push(paths.id_path.as_path());
    if let Some(src_site_path) = paths.src_site_path.as_ref() {
        source_files.push(src_site_path.as_path());
    }
    if let Some(src_bim_path) = paths.src_bim_path.as_ref() {
        // Avoid self-reference: when source BIM is resolved to cached
        // "~prefix.bim", it must not participate in stale-source checks.
        if src_bim_path != &paths.cache_bim_path {
            source_files.push(src_bim_path.as_path());
        }
    }
    if source_files.is_empty() {
        return Ok(());
    }

    let cache_files = [paths.npy_path.as_path(), paths.cache_bim_path.as_path()];
    let existing_cache_files: Vec<&Path> =
        cache_files.iter().copied().filter(|p| p.exists()).collect();
    if existing_cache_files.is_empty() {
        return Ok(());
    }

    let newest_source = source_files
        .iter()
        .filter_map(|p| fs::metadata(p).and_then(|m| m.modified()).ok())
        .max();
    let oldest_cache = existing_cache_files
        .iter()
        .filter_map(|p| fs::metadata(p).and_then(|m| m.modified()).ok())
        .min();

    if matches!((newest_source, oldest_cache), (Some(src), Some(cache)) if cache < src) {
        crate::bed2bit_gpu::emit_native_notice(
            "warning",
            &format!(
                "Detected stale TXT cache for {} (cache older than genotype files); removing and rebuilding.",
                paths.prefix.display()
            ),
        );
        for path in cache_files {
            if path.exists() {
                fs::remove_file(path).map_err(|e| {
                    format!(
                        "failed to remove stale cache file {}: {}",
                        path.display(),
                        e
                    )
                })?;
            }
        }
    }

    Ok(())
}

fn write_npy_f32_header(w: &mut File, rows: usize, cols: usize) -> Result<usize, String> {
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    let preamble_len = 10usize; // magic(6)+version(2)+header_len(2)
    let pad_len = (16 - ((preamble_len + header.len() + 1) % 16)) % 16;
    if pad_len > 0 {
        header.push_str(&" ".repeat(pad_len));
    }
    header.push('\n');

    let header_len = header.len();
    if header_len > u16::MAX as usize {
        return Err("NPY header too large for v1.0".into());
    }

    w.write_all(b"\x93NUMPY").map_err(|e| e.to_string())?;
    w.write_all(&[1u8, 0u8]).map_err(|e| e.to_string())?;
    w.write_all(&(header_len as u16).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(header.as_bytes()).map_err(|e| e.to_string())?;

    Ok(preamble_len + header_len)
}

fn parse_npy_shape(header: &str) -> Result<(usize, usize), String> {
    let shape_key_pos = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| "NPY header missing shape field".to_string())?;
    let after = &header[shape_key_pos..];
    let open = after
        .find('(')
        .ok_or_else(|| "NPY header has malformed shape tuple".to_string())?;
    let close = after[open + 1..]
        .find(')')
        .ok_or_else(|| "NPY header has malformed shape tuple".to_string())?;
    let inside = &after[open + 1..open + 1 + close];

    let dims: Vec<usize> = inside
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| format!("invalid NPY shape dimension: {s}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    match dims.as_slice() {
        [rows] => Ok((*rows, 1)),
        [rows, cols] => Ok((*rows, *cols)),
        _ => Err(format!("unsupported NPY shape rank: {:?}", dims)),
    }
}

fn parse_npy_f32_header(bytes: &[u8]) -> Result<(usize, usize, usize), String> {
    if bytes.len() < 10 {
        return Err("NPY file too small".into());
    }
    if &bytes[0..6] != b"\x93NUMPY" {
        return Err("invalid NPY magic".into());
    }

    let major = bytes[6];
    let minor = bytes[7];
    let (header_len, header_start) = match major {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (len, 10usize)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("NPY file too small for v2/v3 header".into());
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12usize)
        }
        _ => return Err(format!("unsupported NPY version: {major}.{minor}")),
    };
    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| "NPY header overflow".to_string())?;
    if header_end > bytes.len() {
        return Err("NPY header exceeds file size".into());
    }

    let header =
        std::str::from_utf8(&bytes[header_start..header_end]).map_err(|e| e.to_string())?;
    if !header.contains("descr': '<f4'")
        && !header.contains("descr': '|f4'")
        && !header.contains("descr\": \"<f4\"")
        && !header.contains("descr\": \"|f4\"")
    {
        return Err("NPY dtype is not float32".into());
    }
    if header.contains("fortran_order': True") || header.contains("fortran_order\": true") {
        return Err("fortran_order=True NPY is not supported".into());
    }

    let (rows, cols) = parse_npy_shape(header)?;
    let data_offset = header_end;
    let data_bytes = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "NPY data size overflow".to_string())?;
    let expected_end = data_offset
        .checked_add(data_bytes)
        .ok_or_else(|| "NPY file size overflow".to_string())?;
    if expected_end > bytes.len() {
        return Err("NPY data truncated".into());
    }
    Ok((rows, cols, data_offset))
}

fn parse_bin01_header(bytes: &[u8]) -> Result<(usize, usize, usize), String> {
    let (n_snps, n_samples, _row_bytes, data_offset) =
        parse_bin01_header_ctx(bytes, "gfcore::parse_bin01_header")?;
    Ok((n_snps, n_samples, data_offset))
}

fn convert_text_matrix_to_npy(
    txt_path: &Path,
    npy_path: &Path,
    delimiter: Option<char>,
    expected_cols: usize,
) -> Result<(usize, usize), String> {
    let input = File::open(txt_path).map_err(|e| e.to_string())?;
    let reader = BufReader::new(input);

    let raw_tmp_path = PathBuf::from(format!("{}.rawtmp", npy_path.to_string_lossy()));
    let raw_tmp = File::create(&raw_tmp_path).map_err(|e| e.to_string())?;
    let mut raw_writer = BufWriter::new(raw_tmp);

    let mut n_rows: usize = 0;

    for (line_no, line) in reader.lines().enumerate() {
        let l = line.map_err(|e| format!("{}:{}: {}", txt_path.display(), line_no + 1, e))?;
        let trimmed = l.trim();
        if trimmed.is_empty() {
            continue;
        }
        let toks = split_line_tokens(trimmed, delimiter);
        if toks.is_empty() {
            continue;
        }

        if toks.len() != expected_cols {
            return Err(format!(
                "column count mismatch at {}:{}: expected {}, got {}",
                txt_path.display(),
                line_no + 1,
                expected_cols,
                toks.len()
            ));
        }

        for tok in toks {
            let v: f32 = parse_txt_numeric_token(tok).map_err(|_| {
                format!(
                    "invalid float at {}:{} -> {}",
                    txt_path.display(),
                    line_no + 1,
                    tok
                )
            })?;
            raw_writer
                .write_all(&v.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        n_rows += 1;
    }
    raw_writer.flush().map_err(|e| e.to_string())?;

    if n_rows == 0 {
        let _ = fs::remove_file(&raw_tmp_path);
        return Err(format!(
            "no numeric matrix rows found in {}",
            txt_path.display()
        ));
    }

    let mut npy_file = File::create(npy_path).map_err(|e| e.to_string())?;
    write_npy_f32_header(&mut npy_file, n_rows, expected_cols)?;
    let mut raw_reader = File::open(&raw_tmp_path).map_err(|e| e.to_string())?;
    std::io::copy(&mut raw_reader, &mut npy_file).map_err(|e| e.to_string())?;
    npy_file.sync_all().map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&raw_tmp_path);
    Ok((n_rows, expected_cols))
}

fn ensure_cached_text_npy(
    txt_path: &Path,
    npy_path: &Path,
    delimiter: Option<char>,
    expected_cols: usize,
) -> Result<(usize, usize), String> {
    let txt_mtime = fs::metadata(txt_path).and_then(|m| m.modified()).ok();
    let npy_mtime = fs::metadata(npy_path).and_then(|m| m.modified()).ok();
    let use_cache =
        npy_path.exists() && matches!((txt_mtime, npy_mtime), (Some(t), Some(n)) if n >= t);

    if use_cache {
        let file = File::open(npy_path).map_err(|e| e.to_string())?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?;
        if let Ok((rows, cols, _)) = parse_npy_f32_header(&mmap[..]) {
            return Ok((rows, cols));
        }
    }

    convert_text_matrix_to_npy(txt_path, npy_path, delimiter, expected_cols)
}

// ======================================================================
// BED SNP iterator (single SNP each time): returns Vec<f32> (len n)
// ======================================================================
pub struct BedSnpIter {
    #[allow(dead_code)]
    pub prefix: String,
    pub samples: Vec<String>,
    pub sites: Vec<SiteInfo>,
    window_offset: usize,
    window_snps: Option<usize>,
    window_start_snp: usize,
    window_len_snps: usize,
    pread_buffer: Vec<u8>,
    bed_len: usize,
    bed_file: Option<File>,
    resident: Option<Arc<crate::gload::ResidentPackedBed>>,
    pgen_source: Option<Arc<Mutex<PgenIterSource>>>,
    pgen_window: Vec<u8>,
    pgen_window_start: usize,
    pgen_window_rows: usize,
    pgen_window_max_rows: usize,
    n_samples: usize,
    n_snps: usize,
    bytes_per_snp: usize,
    cur: usize,
    #[allow(dead_code)]
    maf: f32,
    #[allow(dead_code)]
    miss: f32,
    #[allow(dead_code)]
    fill_missing: bool,
    #[allow(dead_code)]
    apply_het_filter: bool,
    #[allow(dead_code)]
    het_threshold: f32,
}

const PGEN_ITER_PACKED_WINDOW_TARGET_BYTES: usize = 16 * 1024 * 1024;
const PGEN_ITER_PACKED_WINDOW_MAX_ROWS: usize = 1 << 15;

#[inline]
fn pgen_iter_packed_window_rows(bytes_per_variant: usize, n_variants: usize) -> usize {
    if bytes_per_variant == 0 || n_variants == 0 {
        return 0;
    }
    (PGEN_ITER_PACKED_WINDOW_TARGET_BYTES / bytes_per_variant)
        .max(1)
        .min(PGEN_ITER_PACKED_WINDOW_MAX_ROWS)
        .min(n_variants)
}

pub(crate) struct PgenIterSource {
    reader: crate::pgen::PgenReader,
    cached_source_row: Option<usize>,
    packed_row: Vec<u8>,
}

pub(crate) enum PackedRowBytes<'a> {
    Bed(&'a [u8]),
    BedOwned(Vec<u8>),
    PgenWindow(&'a [u8]),
    Pgen(MutexGuard<'a, PgenIterSource>),
}

impl std::ops::Deref for PackedRowBytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Bed(bytes) => bytes,
            Self::BedOwned(bytes) => bytes.as_slice(),
            Self::PgenWindow(bytes) => bytes,
            Self::Pgen(source) => source.packed_row.as_slice(),
        }
    }
}

impl AsRef<[u8]> for PackedRowBytes<'_> {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

fn open_pgen_iter_source(
    path_or_prefix: &str,
    n_samples: usize,
    count_pvar_rows: bool,
) -> Result<Option<(Arc<Mutex<PgenIterSource>>, usize, usize)>, String> {
    if !genotype_prefix_uses_pgen(path_or_prefix) {
        return Ok(None);
    }
    let prefix = normalize_genotype_prefix(path_or_prefix);
    let psam_samples = crate::pgen::count_psam_samples(&prefix)?;
    if psam_samples != n_samples {
        return Err(format!(
            "PGEN/PSAM sample count mismatch: expected {n_samples}, found {psam_samples}"
        ));
    }
    let n_variants = if count_pvar_rows {
        crate::pgen::count_pvar_variants(&prefix)?
    } else {
        crate::pgen::count_pgen_variants(&prefix, n_samples)?
    };
    let path = PathBuf::from(format!("{prefix}.pgen"));
    let reader = crate::pgen::PgenReader::open(&path, n_samples, n_variants)?;
    let bytes_per_variant = n_samples.div_ceil(4);
    let source = Arc::new(Mutex::new(PgenIterSource {
        reader,
        cached_source_row: None,
        packed_row: vec![0; bytes_per_variant],
    }));
    Ok(Some((source, n_variants, bytes_per_variant)))
}

#[inline]
fn bed_code_to_dosage(code: u8) -> f32 {
    match code {
        0b00 => 0.0,
        0b10 => 1.0,
        0b11 => 2.0,
        0b01 => -9.0,
        _ => -9.0,
    }
}

impl BedSnpIter {
    fn try_new_pgen(
        prefix: &str,
        samples: &[String],
        sites: &[SiteInfo],
        maf: f32,
        miss: f32,
        fill_missing: bool,
        apply_het_filter: bool,
        het_threshold: f32,
    ) -> Result<Option<Self>, String> {
        Self::try_new_pgen_with_count_mode(
            prefix,
            samples,
            sites,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
            false,
        )
    }

    fn try_new_pgen_with_count_mode(
        prefix: &str,
        samples: &[String],
        sites: &[SiteInfo],
        maf: f32,
        miss: f32,
        fill_missing: bool,
        apply_het_filter: bool,
        het_threshold: f32,
        count_pvar_rows: bool,
    ) -> Result<Option<Self>, String> {
        let n_samples = if samples.is_empty() {
            count_fam_samples(prefix)?
        } else {
            samples.len()
        };
        let Some((pgen_source, n_snps, bytes_per_snp)) =
            open_pgen_iter_source(prefix, n_samples, count_pvar_rows)?
        else {
            return Ok(None);
        };
        if !sites.is_empty() && n_snps != sites.len() {
            return Err(format!(
                "PGEN/PVAR variant count mismatch: pgen={n_snps}, pvar={}",
                sites.len()
            ));
        }
        Ok(Some(Self {
            prefix: normalize_genotype_prefix(prefix),
            samples: samples.to_vec(),
            sites: sites.to_vec(),
            window_offset: 0,
            window_snps: None,
            window_start_snp: 0,
            window_len_snps: n_snps,
            pread_buffer: Vec::new(),
            bed_len: 0,
            bed_file: None,
            resident: None,
            pgen_source: Some(pgen_source),
            pgen_window: Vec::new(),
            pgen_window_start: 0,
            pgen_window_rows: 0,
            pgen_window_max_rows: pgen_iter_packed_window_rows(bytes_per_snp, n_snps),
            n_samples,
            n_snps,
            bytes_per_snp,
            cur: 0,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
        }))
    }

    #[inline]
    fn open_bed_and_infer_shape(
        prefix: &str,
        n_samples: usize,
    ) -> Result<(File, usize, usize, usize), String> {
        if n_samples == 0 {
            return Err("BED sample count is zero".to_string());
        }
        let bytes_per_snp = (n_samples + 3) / 4;
        if bytes_per_snp == 0 {
            return Err("invalid BED bytes_per_snp (zero)".to_string());
        }
        // Python may pass an explicit `.bed` path to preserve the selected
        // PLINK family when a same-prefix PGEN set is also present. This
        // reader operates on prefixes, so normalize before appending `.bed`.
        let prefix = normalize_genotype_prefix(prefix);
        let bed_path = format!("{prefix}.bed");
        let mut file = File::open(&bed_path).map_err(|e| e.to_string())?;
        let bed_len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if bed_len < BED_HEADER_LEN {
            return Err("BED too small".into());
        }
        let mut header = [0u8; BED_HEADER_LEN];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        if header[0] != 0x6C || header[1] != 0x1B || header[2] != 0x01 {
            return Err("Only SNP-major BED supported".into());
        }
        let data_len = bed_len - BED_HEADER_LEN;
        if data_len % bytes_per_snp != 0 {
            return Err(format!(
                "BED payload size mismatch: data_len={data_len} not divisible by bytes_per_snp={bytes_per_snp}"
            ));
        }
        let n_snps = data_len / bytes_per_snp;
        Ok((file, bed_len, bytes_per_snp, n_snps))
    }

    pub fn new_with_fill(
        prefix: &str,
        maf: f32,
        miss: f32,
        fill_missing: bool,
        apply_het_filter: bool,
        het_threshold: f32,
    ) -> Result<Self, String> {
        let samples = read_fam(prefix)?;
        let sites = read_bim(prefix)?;
        let n_samples = samples.len();
        if let Some(iter) = Self::try_new_resident(
            prefix,
            &samples,
            &sites,
            n_samples,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
        )? {
            return Ok(iter);
        }
        if let Some(iter) = Self::try_new_pgen(
            prefix,
            &samples,
            &sites,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
        )? {
            return Ok(iter);
        }
        let (file, bed_len, bytes_per_snp, n_snps) =
            Self::open_bed_and_infer_shape(prefix, n_samples)?;
        if n_snps != sites.len() {
            return Err(format!(
                "BED/BIM SNP count mismatch: bed={n_snps}, bim={}",
                sites.len()
            ));
        }
        let window_snps = std::cmp::max(1, (64 * 1024 * 1024) / bytes_per_snp);

        Ok(Self {
            prefix: prefix.to_string(),
            samples,
            sites,
            window_offset: BED_HEADER_LEN,
            window_snps: Some(window_snps),
            window_start_snp: 0,
            window_len_snps: 0,
            pread_buffer: Vec::new(),
            bed_len,
            bed_file: Some(file),
            resident: None,
            pgen_source: None,
            pgen_window: Vec::new(),
            pgen_window_start: 0,
            pgen_window_rows: 0,
            pgen_window_max_rows: 0,
            n_samples,
            n_snps,
            bytes_per_snp,
            cur: 0,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
        })
    }

    pub fn new_with_fill_window(
        prefix: &str,
        maf: f32,
        miss: f32,
        fill_missing: bool,
        apply_het_filter: bool,
        het_threshold: f32,
        mmap_window_mb: usize,
    ) -> Result<Self, String> {
        Self::new_with_fill_pread_window(
            prefix,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
            mmap_window_mb,
        )
    }

    /// Sequential BED iterator backed by reusable positioned-read buffers.
    pub fn new_with_fill_pread_window(
        prefix: &str,
        maf: f32,
        miss: f32,
        fill_missing: bool,
        apply_het_filter: bool,
        het_threshold: f32,
        window_mb: usize,
    ) -> Result<Self, String> {
        if window_mb == 0 {
            return Err("window_mb must be > 0".into());
        }
        let samples = read_fam(prefix)?;
        let sites = read_bim(prefix)?;
        let n_samples = samples.len();
        if let Some(iter) = Self::try_new_resident(
            prefix,
            &samples,
            &sites,
            n_samples,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
        )? {
            return Ok(iter);
        }
        if let Some(iter) = Self::try_new_pgen(
            prefix,
            &samples,
            &sites,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
        )? {
            return Ok(iter);
        }
        let (file, bed_len, bytes_per_snp, n_snps) =
            Self::open_bed_and_infer_shape(prefix, n_samples)?;
        if n_snps != sites.len() {
            return Err(format!(
                "BED/BIM SNP count mismatch: bed={n_snps}, bim={}",
                sites.len()
            ));
        }
        let window_bytes = window_mb.saturating_mul(1024 * 1024);
        let window_snps = std::cmp::max(1, window_bytes / bytes_per_snp);

        Ok(Self {
            prefix: prefix.to_string(),
            samples,
            sites,
            window_offset: BED_HEADER_LEN,
            window_snps: Some(window_snps),
            window_start_snp: 0,
            window_len_snps: 0,
            pread_buffer: Vec::new(),
            bed_len,
            bed_file: Some(file),
            resident: None,
            pgen_source: None,
            pgen_window: Vec::new(),
            pgen_window_start: 0,
            pgen_window_rows: 0,
            pgen_window_max_rows: 0,
            n_samples,
            n_snps,
            bytes_per_snp,
            cur: 0,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
        })
    }

    /// Lightweight constructor for GRM streaming path:
    /// parses FAM count and BED shape, skips full BIM metadata parse.
    pub fn new_for_grm(prefix: &str) -> Result<Self, String> {
        Self::new_for_grm_window_count_mode(prefix, 64, false)
    }

    /// Lightweight constructor with pread windowing for GRM streaming path:
    /// parses FAM count and genotype shape, skips the full PVAR count pass.
    pub fn new_for_grm_window(prefix: &str, mmap_window_mb: usize) -> Result<Self, String> {
        Self::new_for_grm_window_count_mode(prefix, mmap_window_mb, false)
    }

    /// Lightweight constructor with pread windowing for BED metadata/GRM streaming.
    pub fn new_for_grm_pread_window(prefix: &str, window_mb: usize) -> Result<Self, String> {
        Self::new_for_grm_window_count_mode(prefix, window_mb, false)
    }

    /// GARFIELD's range-bounded preparation reads BIM/PVAR rows alongside the
    /// selected chromosome scan. It can therefore use the PGEN header count
    /// and avoid a full PVAR count pass before the bounded metadata read.
    pub(crate) fn new_for_grm_window_header_count(
        prefix: &str,
        mmap_window_mb: usize,
    ) -> Result<Self, String> {
        Self::new_for_grm_window_count_mode(prefix, mmap_window_mb, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_new_resident(
        prefix: &str,
        samples: &[String],
        sites: &[SiteInfo],
        n_samples: usize,
        maf: f32,
        miss: f32,
        fill_missing: bool,
        apply_het_filter: bool,
        het_threshold: f32,
    ) -> Result<Option<Self>, String> {
        let Some(resident) = crate::gload::lookup_resident_packed_bed(prefix) else {
            return Ok(None);
        };
        if resident.n_samples_full != n_samples {
            return Ok(None);
        }
        if !sites.is_empty() && resident.n_snps != sites.len() {
            return Err(format!(
                "BED/BIM SNP count mismatch: bed={}, bim={}",
                resident.n_snps,
                sites.len()
            ));
        }
        let n_snps = resident.n_snps;
        let bytes_per_snp = resident.bytes_per_snp;
        let (bed_len, resident_field, pgen_source, pgen_window_max_rows) =
            if resident.packed_bed_bytes().is_some() {
                (
                    BED_HEADER_LEN.saturating_add(resident.resident_bytes_len()),
                    Some(resident),
                    None,
                    0,
                )
            } else {
                let reader = resident
                    .open_pgen_reader()?
                    .ok_or_else(|| "resident compressed PGEN reader unavailable".to_string())?;
                let source = Arc::new(Mutex::new(PgenIterSource {
                    reader,
                    cached_source_row: None,
                    packed_row: vec![0; bytes_per_snp],
                }));
                (
                    0,
                    Some(resident),
                    Some(source),
                    pgen_iter_packed_window_rows(bytes_per_snp, n_snps),
                )
            };
        Ok(Some(Self {
            prefix: prefix.to_string(),
            samples: samples.to_vec(),
            sites: sites.to_vec(),
            window_offset: 0,
            window_snps: None,
            window_start_snp: 0,
            window_len_snps: n_snps,
            pread_buffer: Vec::new(),
            bed_len,
            bed_file: None,
            resident: resident_field,
            pgen_source,
            pgen_window: Vec::new(),
            pgen_window_start: 0,
            pgen_window_rows: 0,
            pgen_window_max_rows,
            n_samples,
            n_snps,
            bytes_per_snp,
            cur: 0,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
        }))
    }

    fn new_for_grm_window_count_mode(
        prefix: &str,
        mmap_window_mb: usize,
        count_pvar_rows: bool,
    ) -> Result<Self, String> {
        if mmap_window_mb == 0 {
            return Err("mmap_window_mb must be > 0".into());
        }
        let n_samples = count_fam_samples(prefix)?;
        if let Some(iter) =
            Self::try_new_resident(prefix, &[], &[], n_samples, 0.0, 1.0, false, false, 0.02)?
        {
            return Ok(iter);
        }
        if let Some(iter) = Self::try_new_pgen_with_count_mode(
            prefix,
            &[],
            &[],
            0.0,
            1.0,
            false,
            false,
            0.02,
            count_pvar_rows,
        )? {
            return Ok(iter);
        }
        let (file, bed_len, bytes_per_snp, n_snps) =
            Self::open_bed_and_infer_shape(prefix, n_samples)?;
        let window_bytes = mmap_window_mb.saturating_mul(1024 * 1024);
        let window_snps = std::cmp::max(1, window_bytes / bytes_per_snp);
        Ok(Self {
            prefix: prefix.to_string(),
            samples: Vec::new(),
            sites: Vec::new(),
            window_offset: BED_HEADER_LEN,
            window_snps: Some(window_snps),
            window_start_snp: 0,
            window_len_snps: 0,
            pread_buffer: Vec::new(),
            bed_len,
            bed_file: Some(file),
            resident: None,
            pgen_source: None,
            pgen_window: Vec::new(),
            pgen_window_start: 0,
            pgen_window_rows: 0,
            pgen_window_max_rows: 0,
            n_samples,
            n_snps,
            bytes_per_snp,
            cur: 0,
            maf: 0.0_f32,
            miss: 1.0_f32,
            fill_missing: false,
            apply_het_filter: false,
            het_threshold: 0.02_f32,
        })
    }

    fn remap_window(&mut self, start_snp: usize) -> Result<(), String> {
        let window_snps = self
            .window_snps
            .ok_or_else(|| "window_snps not set".to_string())?;
        let file = self
            .bed_file
            .as_ref()
            .ok_or_else(|| "bed_file not set".to_string())?;
        let data_len = self
            .bed_len
            .checked_sub(BED_HEADER_LEN)
            .ok_or_else(|| "BED too small".to_string())?;
        let max_snps = data_len / self.bytes_per_snp;
        if start_snp >= max_snps {
            return Err("window start SNP out of range".into());
        }
        let window_len_snps = (max_snps - start_snp).min(window_snps);
        let len = window_len_snps.saturating_mul(self.bytes_per_snp);
        let offset = BED_HEADER_LEN.saturating_add(start_snp.saturating_mul(self.bytes_per_snp));
        self.pread_buffer.resize(len, 0);
        read_file_exact_at(file, &mut self.pread_buffer, offset as u64)?;
        self.window_offset = offset;
        self.window_start_snp = start_snp;
        self.window_len_snps = window_len_snps;
        Ok(())
    }

    fn bed_snp_bytes(&self, snp_idx: usize) -> Option<&[u8]> {
        if let Some(packed) = self
            .resident
            .as_deref()
            .and_then(crate::gload::ResidentPackedBed::packed_bed_bytes)
        {
            let start = snp_idx.checked_mul(self.bytes_per_snp)?;
            let end = start.checked_add(self.bytes_per_snp)?;
            return packed.get(start..end);
        }
        let offset = BED_HEADER_LEN + snp_idx * self.bytes_per_snp;
        if let Some(_window_snps) = self.window_snps {
            let window_end = self.window_start_snp + self.window_len_snps;
            if snp_idx < self.window_start_snp || snp_idx >= window_end {
                return None;
            }
        }
        let rel = offset.checked_sub(self.window_offset)?;
        let end = rel + self.bytes_per_snp;
        let data = self.pread_buffer.as_slice();
        if end > data.len() {
            return None;
        }
        Some(&data[rel..end])
    }

    fn snp_bytes(&self, snp_idx: usize) -> Option<PackedRowBytes<'_>> {
        if let Some(pgen_source) = self.pgen_source.as_ref() {
            let window_end = self.pgen_window_start.saturating_add(self.pgen_window_rows);
            if snp_idx >= self.pgen_window_start && snp_idx < window_end {
                let row_start =
                    (snp_idx - self.pgen_window_start).checked_mul(self.bytes_per_snp)?;
                let row_end = row_start.checked_add(self.bytes_per_snp)?;
                return self
                    .pgen_window
                    .get(row_start..row_end)
                    .map(PackedRowBytes::PgenWindow);
            }
            let mut source = pgen_source.lock().ok()?;
            if source.cached_source_row != Some(snp_idx) {
                let PgenIterSource {
                    reader,
                    packed_row,
                    cached_source_row,
                } = &mut *source;
                reader.read_source_block(snp_idx, 1, packed_row).ok()?;
                *cached_source_row = Some(snp_idx);
            }
            Some(PackedRowBytes::Pgen(source))
        } else if let Some(slice) = self.bed_snp_bytes(snp_idx) {
            Some(PackedRowBytes::Bed(slice))
        } else {
            let file = self.bed_file.as_ref()?;
            let offset = BED_HEADER_LEN.checked_add(snp_idx.checked_mul(self.bytes_per_snp)?)?;
            let mut row = vec![0u8; self.bytes_per_snp];
            read_file_exact_at(file, &mut row, offset as u64).ok()?;
            Some(PackedRowBytes::BedOwned(row))
        }
    }

    #[inline]
    fn decode_snp_bytes_into_with_counts(
        &self,
        snp_bytes: &[u8],
        out: &mut [f32],
    ) -> DecodedSnpRowCounts {
        let byte_lut = packed_byte_lut();
        let value_lut: [f32; 4] = [0.0_f32, -9.0_f32, 1.0_f32, 2.0_f32];
        let mut counts = DecodedSnpRowCounts::default();
        let full_bytes = self.n_samples / 4;
        let rem = self.n_samples % 4;
        let mut col = 0usize;

        for &b in snp_bytes.iter().take(full_bytes) {
            let idx = b as usize;
            counts.non_missing += byte_lut.nonmiss[idx] as usize;
            counts.alt_sum += byte_lut.alt_sum[idx] as f64;
            counts.het_count += byte_lut.het_sum[idx] as usize;
            let codes = &byte_lut.code4[idx];
            out[col] = value_lut[codes[0] as usize];
            out[col + 1] = value_lut[codes[1] as usize];
            out[col + 2] = value_lut[codes[2] as usize];
            out[col + 3] = value_lut[codes[3] as usize];
            col += 4;
        }
        if rem > 0 {
            let b = snp_bytes[full_bytes];
            let idx = b as usize;
            let codes = &byte_lut.code4[idx];
            for lane in 0..rem {
                out[col + lane] = value_lut[codes[lane] as usize];
                if codes[lane] != 0b01 {
                    counts.non_missing += 1;
                    counts.alt_sum += value_lut[codes[lane] as usize] as f64;
                    if codes[lane] == 0b10 {
                        counts.het_count += 1;
                    }
                }
            }
        }
        counts
    }

    #[inline]
    fn decode_snp_bytes_into_with_stats(&self, snp_bytes: &[u8], out: &mut [f32]) -> (f64, usize) {
        let counts = self.decode_snp_bytes_into_with_counts(snp_bytes, out);
        (counts.alt_sum, counts.non_missing)
    }

    #[inline]
    fn decode_snp_bytes_counts_only(&self, snp_bytes: &[u8]) -> DecodedSnpRowCounts {
        const LO_MASK: u64 = 0x5555_5555_5555_5555;
        let mut counts = DecodedSnpRowCounts::default();
        let full_bytes = self.n_samples / 4;
        let rem = self.n_samples % 4;
        let full_slice = &snp_bytes[..full_bytes];
        let mut chunks = full_slice.chunks_exact(8);
        let mut miss_words = 0usize;
        let mut het_words = 0usize;
        let mut hom_alt_words = 0usize;
        let mut n_words = 0usize;
        for chunk in chunks.by_ref() {
            let w = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let lo = w & LO_MASK;
            let hi = (w >> 1) & LO_MASK;
            miss_words += (lo & !hi).count_ones() as usize;
            het_words += (hi & !lo).count_ones() as usize;
            hom_alt_words += (hi & lo).count_ones() as usize;
            n_words += 1;
        }
        let mut non_missing = n_words * 32 - miss_words;
        let mut alt_sum_u = het_words + 2 * hom_alt_words;
        let mut het_count = het_words;

        let tail = chunks.remainder();
        if !tail.is_empty() || rem > 0 {
            let byte_lut = packed_byte_lut();
            for &b in tail {
                let idx = b as usize;
                non_missing += byte_lut.nonmiss[idx] as usize;
                alt_sum_u += byte_lut.alt_sum[idx] as usize;
                het_count += byte_lut.het_sum[idx] as usize;
            }
            if rem > 0 {
                let b = snp_bytes[full_bytes];
                let codes = &byte_lut.code4[b as usize];
                for &code in &codes[..rem] {
                    match code {
                        0b00 => {
                            non_missing += 1;
                        }
                        0b10 => {
                            non_missing += 1;
                            alt_sum_u += 1;
                            het_count += 1;
                        }
                        0b11 => {
                            non_missing += 1;
                            alt_sum_u += 2;
                        }
                        _ => {}
                    }
                }
            }
        }
        counts.non_missing = non_missing;
        counts.alt_sum = alt_sum_u as f64;
        counts.het_count = het_count;
        counts
    }

    #[inline]
    fn decode_snp_bytes_pure_line_counts_only(&self, snp_bytes: &[u8]) -> DecodedSnpPureLineCounts {
        let byte_lut = packed_byte_lut();
        let mut counts = DecodedSnpPureLineCounts::default();
        let full_bytes = self.n_samples / 4;
        let rem = self.n_samples % 4;
        for &b in snp_bytes.iter().take(full_bytes) {
            let idx = b as usize;
            counts.logic_missing += byte_lut.logic_missing[idx] as usize;
            counts.hom_alt += byte_lut.hom_alt[idx] as usize;
            counts.has_raw_missing |= byte_lut.has_raw_missing[idx];
            counts.has_het |= byte_lut.has_het[idx];
        }
        if rem > 0 {
            let codes = &byte_lut.code4[snp_bytes[full_bytes] as usize];
            for &code in codes.iter().take(rem) {
                match code {
                    0b01 => {
                        counts.logic_missing += 1;
                        counts.has_raw_missing = true;
                    }
                    0b10 => {
                        counts.logic_missing += 1;
                        counts.has_het = true;
                    }
                    0b11 => counts.hom_alt += 1,
                    _ => {}
                }
            }
        }
        counts
    }

    #[inline]
    fn decode_snp_bytes_selected_counts_only(
        &self,
        snp_bytes: &[u8],
        sample_indices: &[usize],
    ) -> DecodedSnpRowCounts {
        let mut counts = DecodedSnpRowCounts::default();
        for &samp_idx in sample_indices.iter() {
            let byte = snp_bytes[samp_idx >> 2];
            let code = (byte >> ((samp_idx & 3) * 2)) & 0b11;
            match code {
                0b00 => {
                    counts.non_missing += 1;
                }
                0b10 => {
                    counts.non_missing += 1;
                    counts.alt_sum += 1.0;
                    counts.het_count += 1;
                }
                0b11 => {
                    counts.non_missing += 1;
                    counts.alt_sum += 2.0;
                }
                _ => {}
            }
        }
        counts
    }

    #[inline]
    fn decode_snp_bytes_selected_counts_only_with_excluded(
        &self,
        snp_bytes: &[u8],
        sample_indices: &[usize],
        excluded_sample_indices: Option<&[usize]>,
    ) -> DecodedSnpRowCounts {
        if let Some(excluded_sample_indices) = excluded_sample_indices {
            let mut counts = self.decode_snp_bytes_counts_only(snp_bytes);
            let excluded_counts =
                self.decode_snp_bytes_selected_counts_only(snp_bytes, excluded_sample_indices);
            counts.alt_sum -= excluded_counts.alt_sum;
            counts.non_missing = counts
                .non_missing
                .saturating_sub(excluded_counts.non_missing);
            counts.het_count = counts.het_count.saturating_sub(excluded_counts.het_count);
            return counts;
        }
        self.decode_snp_bytes_selected_counts_only(snp_bytes, sample_indices)
    }

    #[inline]
    fn decode_snp_bytes_stats_only(&self, snp_bytes: &[u8]) -> (f64, usize) {
        let counts = self.decode_snp_bytes_counts_only(snp_bytes);
        (counts.alt_sum, counts.non_missing)
    }

    pub fn decode_snp_counts_only_at(&self, snp_idx: usize) -> Option<DecodedSnpRowCounts> {
        if snp_idx >= self.n_snps {
            return None;
        }
        let snp_bytes = self.snp_bytes(snp_idx)?;
        Some(self.decode_snp_bytes_counts_only(&snp_bytes))
    }

    pub fn decode_snp_pure_line_counts_only_at(
        &self,
        snp_idx: usize,
    ) -> Option<DecodedSnpPureLineCounts> {
        if snp_idx >= self.n_snps {
            return None;
        }
        let snp_bytes = self.snp_bytes(snp_idx)?;
        Some(self.decode_snp_bytes_pure_line_counts_only(&snp_bytes))
    }

    pub fn decode_snp_selected_counts_only_at(
        &self,
        snp_idx: usize,
        sample_indices: &[usize],
        excluded_sample_indices: Option<&[usize]>,
    ) -> Option<DecodedSnpRowCounts> {
        if snp_idx >= self.n_snps {
            return None;
        }
        let snp_bytes = self.snp_bytes(snp_idx)?;
        Some(self.decode_snp_bytes_selected_counts_only_with_excluded(
            &snp_bytes,
            sample_indices,
            excluded_sample_indices,
        ))
    }

    /// Random-access decode for one SNP row into caller-provided buffer.
    /// Returns (alt_sum, non_missing_count). In windowed mode the SNP must
    /// already lie inside the currently mapped window.
    pub fn decode_snp_raw_into_with_stats_at(
        &self,
        snp_idx: usize,
        out: &mut [f32],
    ) -> Option<(f64, usize)> {
        if snp_idx >= self.n_snps || out.len() < self.n_samples {
            return None;
        }
        let snp_bytes = self.snp_bytes(snp_idx)?;
        Some(self.decode_snp_bytes_into_with_stats(&snp_bytes, out))
    }

    fn decode_snp_row_raw(&self, snp_idx: usize) -> Option<(Vec<f32>, SiteInfo)> {
        if snp_idx >= self.n_snps {
            return None;
        }

        let snp_bytes = self.snp_bytes(snp_idx)?;

        let mut row: Vec<f32> = vec![-9.0; self.n_samples];

        for (byte_idx, byte) in snp_bytes.iter().enumerate() {
            for within in 0..4 {
                let samp_idx = byte_idx * 4 + within;
                if samp_idx >= self.n_samples {
                    break;
                }
                let code = (byte >> (within * 2)) & 0b11;
                row[samp_idx] = bed_code_to_dosage(code);
            }
        }

        let site = self.sites[snp_idx].clone();
        Some((row, site))
    }

    /// 随机访问解码某个 SNP（用于并行）
    pub fn get_snp_row_raw(&self, snp_idx: usize) -> Option<(Vec<f32>, SiteInfo)> {
        self.decode_snp_row_raw(snp_idx)
    }

    /// Random access + decode only selected samples (in requested order).
    pub fn get_snp_row_selected_raw(
        &self,
        snp_idx: usize,
        sample_indices: &[usize],
    ) -> Option<(Vec<f32>, SiteInfo)> {
        if sample_indices.len() == self.n_samples {
            return self.decode_snp_row_raw(snp_idx);
        }
        if snp_idx >= self.n_snps {
            return None;
        }

        let snp_bytes = self.snp_bytes(snp_idx)?;
        let mut row: Vec<f32> = vec![-9.0; sample_indices.len()];
        for (out_i, &samp_idx) in sample_indices.iter().enumerate() {
            if samp_idx >= self.n_samples {
                return None;
            }
            let byte = snp_bytes[samp_idx >> 2];
            let code = (byte >> ((samp_idx & 3) * 2)) & 0b11;
            row[out_i] = bed_code_to_dosage(code);
        }
        let site = self.sites[snp_idx].clone();
        Some((row, site))
    }

    /// 随机访问并按迭代器参数过滤 SNP
    #[allow(dead_code)]
    pub fn get_snp_row(&self, snp_idx: usize) -> Option<(Vec<f32>, SiteInfo)> {
        let (mut row, mut site) = self.decode_snp_row_raw(snp_idx)?;
        let keep = crate::gfcore::process_snp_row(
            &mut row,
            &mut site.ref_allele,
            &mut site.alt_allele,
            self.maf,
            self.miss,
            self.fill_missing,
            self.apply_het_filter,
            self.het_threshold,
        );
        if keep {
            Some((row, site))
        } else {
            None
        }
    }

    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    pub fn n_snps(&self) -> usize {
        self.n_snps
    }

    #[inline]
    pub fn bytes_per_snp(&self) -> usize {
        self.bytes_per_snp
    }

    pub fn cursor(&self) -> usize {
        self.cur
    }

    pub fn set_cursor(&mut self, idx: usize) {
        self.cur = idx.min(self.n_snps);
    }

    pub fn is_windowed(&self) -> bool {
        self.window_snps.is_some()
    }

    #[inline]
    pub fn is_pgen_source(&self) -> bool {
        self.pgen_source.is_some()
    }

    /// Copies the raw 2-bit packed bytes for `snp_idx` into `dst` (length >= `bytes_per_snp`)
    /// and returns its non-missing / alt_sum / het_count statistics in a single pass.
    #[inline]
    pub(crate) fn copy_snp_bytes_and_counts_at(
        &self,
        snp_idx: usize,
        dst: &mut [u8],
    ) -> Option<DecodedSnpRowCounts> {
        if dst.len() < self.bytes_per_snp {
            return None;
        }
        let row = self.snp_bytes(snp_idx)?;
        let raw = row.as_ref();
        if raw.len() != self.bytes_per_snp {
            return None;
        }
        dst[..self.bytes_per_snp].copy_from_slice(raw);
        Some(self.decode_snp_bytes_counts_only(raw))
    }

    /// Decode the next sequential PGEN block directly into row-major f32
    /// dosages. This bypasses the intermediate BED-compatible packed row.
    pub fn read_next_pgen_block_f32(
        &mut self,
        requested_rows: usize,
        out: &mut [f32],
    ) -> Result<usize, String> {
        let Some(pgen_source) = self.pgen_source.as_ref() else {
            return Err("direct PGEN dosage reads require a PGEN source".to_string());
        };
        let rows = requested_rows.min(self.n_snps.saturating_sub(self.cur));
        let required_values = rows
            .checked_mul(self.n_samples)
            .ok_or_else(|| "PGEN dosage block size overflow".to_string())?;
        if out.len() < required_values {
            return Err(format!(
                "PGEN dosage destination is too small: got {}, need {required_values}",
                out.len()
            ));
        }
        if rows == 0 {
            return Ok(0);
        }

        let source_start = self.cur;
        let mut source = pgen_source
            .lock()
            .map_err(|_| "PGEN iterator reader lock was poisoned".to_string())?;
        let PgenIterSource {
            reader,
            cached_source_row,
            ..
        } = &mut *source;
        let rows_read =
            reader.read_source_block_f32(source_start, rows, &mut out[..required_values])?;
        if rows_read != rows {
            return Err(format!(
                "PGEN dosage reader returned {rows_read} rows; requested {rows} starting at {source_start}"
            ));
        }
        *cached_source_row = None;
        self.cur += rows;
        Ok(rows)
    }

    /// Decode the next sequential PGEN block directly into row-major f64
    /// dosages for consumers whose genotype workspace uses double precision.
    #[allow(dead_code)] // Rust streaming API for future f64 consumers.
    pub fn read_next_pgen_block_f64(
        &mut self,
        requested_rows: usize,
        out: &mut [f64],
    ) -> Result<usize, String> {
        let Some(pgen_source) = self.pgen_source.as_ref() else {
            return Err("direct PGEN dosage reads require a PGEN source".to_string());
        };
        let rows = requested_rows.min(self.n_snps.saturating_sub(self.cur));
        let required_values = rows
            .checked_mul(self.n_samples)
            .ok_or_else(|| "PGEN dosage block size overflow".to_string())?;
        if out.len() < required_values {
            return Err(format!(
                "PGEN dosage destination is too small: got {}, need {required_values}",
                out.len()
            ));
        }
        if rows == 0 {
            return Ok(0);
        }

        let source_start = self.cur;
        let mut source = pgen_source
            .lock()
            .map_err(|_| "PGEN iterator reader lock was poisoned".to_string())?;
        let PgenIterSource {
            reader,
            cached_source_row,
            ..
        } = &mut *source;
        let rows_read =
            reader.read_source_block_f64(source_start, rows, &mut out[..required_values])?;
        if rows_read != rows {
            return Err(format!(
                "PGEN dosage reader returned {rows_read} rows; requested {rows} starting at {source_start}"
            ));
        }
        *cached_source_row = None;
        self.cur += rows;
        Ok(rows)
    }

    /// Keep positioned-read storage bounded by the active scan chunk.
    pub fn set_pread_window_snps(&mut self, max_rows: usize) {
        if max_rows == 0 {
            return;
        }
        if let Some(window_snps) = self.window_snps.as_mut() {
            *window_snps = (*window_snps).min(max_rows);
        }
    }

    pub fn ensure_window_for_snp(&mut self, snp_idx: usize) -> Result<(), String> {
        if snp_idx >= self.n_snps {
            return Err("SNP index out of range".to_string());
        }
        if let Some(pgen_source) = self.pgen_source.as_ref() {
            let cached_end = self.pgen_window_start.saturating_add(self.pgen_window_rows);
            if snp_idx >= self.pgen_window_start && snp_idx < cached_end {
                return Ok(());
            }
            let rows_per_window = self.pgen_window_max_rows.max(1);
            let window_start = (snp_idx / rows_per_window) * rows_per_window;
            let window_rows = (self.n_snps - window_start).min(rows_per_window);
            let output_len = window_rows
                .checked_mul(self.bytes_per_snp)
                .ok_or_else(|| "PGEN packed window size overflow".to_string())?;
            self.pgen_window.resize(output_len, 0);
            let mut source = pgen_source
                .lock()
                .map_err(|_| "PGEN iterator reader lock was poisoned".to_string())?;
            let PgenIterSource {
                reader,
                cached_source_row,
                ..
            } = &mut *source;
            let rows_read = reader.read_source_block(
                window_start,
                window_rows,
                self.pgen_window.as_mut_slice(),
            )?;
            if rows_read != window_rows {
                return Err(format!(
                    "PGEN packed window reader returned {rows_read} rows; requested {window_rows} starting at {window_start}"
                ));
            }
            *cached_source_row = None;
            self.pgen_window_start = window_start;
            self.pgen_window_rows = window_rows;
            return Ok(());
        }
        if self.window_snps.is_some() {
            let window_end = self.window_start_snp + self.window_len_snps;
            if snp_idx < self.window_start_snp || snp_idx >= window_end {
                self.remap_window(snp_idx)?;
            }
        }
        Ok(())
    }

    /// Ensure a contiguous BED window starts at `snp_idx` so a fused consumer
    /// can consume its entire metadata run without crossing an mmap boundary.
    /// PGEN sources already provide block-level reads and use their existing
    /// decoded window.
    pub(crate) fn ensure_window_cover_rows(
        &mut self,
        snp_idx: usize,
        rows: usize,
    ) -> Result<usize, String> {
        if self.pgen_source.is_some() {
            self.ensure_window_for_snp(snp_idx)?;
            return Ok(self.mapped_contiguous_snps_from(snp_idx));
        }
        if snp_idx >= self.n_snps {
            return Err("SNP index out of range".to_string());
        }
        if self.window_snps.is_some() {
            let window_end = self.window_start_snp.saturating_add(self.window_len_snps);
            let available = if snp_idx < self.window_start_snp || snp_idx >= window_end {
                0
            } else {
                window_end.saturating_sub(snp_idx)
            };
            if available < rows {
                self.remap_window(snp_idx)?;
            }
        }
        Ok(self.mapped_contiguous_snps_from(snp_idx))
    }

    pub fn mapped_contiguous_snps_from(&self, snp_idx: usize) -> usize {
        if snp_idx >= self.n_snps {
            return 0;
        }
        if self.pgen_source.is_some() {
            let window_end = self.pgen_window_start.saturating_add(self.pgen_window_rows);
            if snp_idx >= self.pgen_window_start && snp_idx < window_end {
                return window_end.saturating_sub(snp_idx);
            }
            return 1;
        }
        if self.window_snps.is_some() {
            let window_end = self.window_start_snp + self.window_len_snps;
            if snp_idx < self.window_start_snp || snp_idx >= window_end {
                0
            } else {
                window_end.saturating_sub(snp_idx)
            }
        } else {
            self.n_snps.saturating_sub(snp_idx)
        }
    }

    /// Maximum contiguous SNPs that `ensure_window_cover_rows` can map in a
    /// single window, valid even before the first mmap window is realized.
    pub(crate) fn max_contiguous_window_snps(&self) -> usize {
        if self.pgen_source.is_some() {
            self.n_snps
        } else if let Some(window_snps) = self.window_snps {
            window_snps.min(self.n_snps).max(usize::from(self.n_snps > 0))
        } else {
            self.n_snps
        }
    }

    #[inline]
    pub(crate) fn packed_snp_bytes_at(&self, snp_idx: usize) -> Option<PackedRowBytes<'_>> {
        if snp_idx >= self.n_snps {
            return None;
        }
        self.snp_bytes(snp_idx)
    }

    pub(crate) fn has_pgen_source(&self) -> bool {
        self.pgen_source.is_some()
    }

    /// Read a contiguous packed source-row range into caller-owned storage.
    /// PGEN rows are decoded directly into `out`; BED rows are copied from the
    /// caller-prepared mmap window.
    pub(crate) fn read_packed_source_rows(
        &mut self,
        source_start: usize,
        rows: usize,
        out: &mut [u8],
    ) -> Result<(), String> {
        let end = source_start
            .checked_add(rows)
            .ok_or_else(|| "packed genotype source range overflow".to_string())?;
        if end > self.n_snps {
            return Err(format!(
                "packed genotype source range {source_start}..{end} exceeds {} rows",
                self.n_snps
            ));
        }
        let byte_len = rows
            .checked_mul(self.bytes_per_snp)
            .ok_or_else(|| "packed genotype source byte length overflow".to_string())?;
        if out.len() < byte_len {
            return Err(format!(
                "packed genotype destination is too small: got {}, need {byte_len}",
                out.len()
            ));
        }
        if rows == 0 {
            return Ok(());
        }

        if let Some(pgen_source) = self.pgen_source.as_ref().map(Arc::clone) {
            let mut source = pgen_source
                .lock()
                .map_err(|_| "PGEN iterator reader lock was poisoned".to_string())?;
            let PgenIterSource {
                reader,
                cached_source_row,
                ..
            } = &mut *source;
            let rows_read = reader.read_source_block(source_start, rows, &mut out[..byte_len])?;
            if rows_read != rows {
                return Err(format!(
                    "PGEN packed reader returned {rows_read} rows; requested {rows} starting at {source_start}"
                ));
            }
            *cached_source_row = None;
        } else {
            for row_offset in 0..rows {
                let source_row = source_start + row_offset;
                let packed_row = self
                    .packed_snp_bytes_at(source_row)
                    .ok_or_else(|| format!("missing packed genotype row {source_row}"))?;
                let row_start = row_offset * self.bytes_per_snp;
                out[row_start..row_start + self.bytes_per_snp].copy_from_slice(packed_row.as_ref());
            }
        }
        self.cur = end;
        Ok(())
    }

    /// Decode next SNP row into caller-provided buffer (len >= n_samples)
    /// and return the source SNP index.
    #[allow(dead_code)]
    pub fn next_snp_raw_into(&mut self, out: &mut [f32]) -> Option<usize> {
        self.next_snp_raw_into_with_stats(out)
            .map(|(snp_idx, _alt_sum, _non_missing)| snp_idx)
    }

    /// Decode next SNP row into caller-provided buffer (len >= n_samples),
    /// and return (source_snp_index, alt_sum, non_missing_count).
    pub fn next_snp_raw_into_with_stats(&mut self, out: &mut [f32]) -> Option<(usize, f64, usize)> {
        if out.len() < self.n_samples {
            return None;
        }
        while self.cur < self.n_snps {
            let snp_idx = self.cur;
            self.cur += 1;

            if self.window_snps.is_some() {
                let window_end = self.window_start_snp + self.window_len_snps;
                if snp_idx < self.window_start_snp || snp_idx >= window_end {
                    if let Err(e) = self.remap_window(snp_idx) {
                        panic!("failed to remap BED window: {e}");
                    }
                }
            }

            let snp_bytes = match self.snp_bytes(snp_idx) {
                Some(bytes) => bytes,
                None => return None,
            };

            let (alt_sum, non_missing) = self.decode_snp_bytes_into_with_stats(&snp_bytes, out);
            return Some((snp_idx, alt_sum, non_missing));
        }
        None
    }

    /// Scan next SNP and return (source_snp_index, alt_sum, non_missing_count)
    /// without decoding full row values into an output buffer.
    pub fn next_snp_stats_only(&mut self) -> Option<(usize, f64, usize)> {
        while self.cur < self.n_snps {
            let snp_idx = self.cur;
            self.cur += 1;

            if self.window_snps.is_some() {
                let window_end = self.window_start_snp + self.window_len_snps;
                if snp_idx < self.window_start_snp || snp_idx >= window_end {
                    if let Err(e) = self.remap_window(snp_idx) {
                        panic!("failed to remap BED window: {e}");
                    }
                }
            }

            let snp_bytes = match self.snp_bytes(snp_idx) {
                Some(bytes) => bytes,
                None => return None,
            };

            let (alt_sum, non_missing) = self.decode_snp_bytes_stats_only(&snp_bytes);
            return Some((snp_idx, alt_sum, non_missing));
        }
        None
    }

    pub fn next_snp_raw(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        while self.cur < self.n_snps {
            let snp_idx = self.cur;
            self.cur += 1;

            if self.window_snps.is_some() {
                let window_end = self.window_start_snp + self.window_len_snps;
                if snp_idx < self.window_start_snp || snp_idx >= window_end {
                    if let Err(e) = self.remap_window(snp_idx) {
                        panic!("failed to remap BED window: {e}");
                    }
                }
            }

            let snp_bytes = match self.snp_bytes(snp_idx) {
                Some(bytes) => bytes,
                None => return None,
            };

            let mut row: Vec<f32> = vec![-9.0; self.n_samples];

            for (byte_idx, byte) in snp_bytes.iter().enumerate() {
                for within in 0..4 {
                    let samp_idx = byte_idx * 4 + within;
                    if samp_idx >= self.n_samples {
                        break;
                    }
                    let code = (byte >> (within * 2)) & 0b11;
                    row[samp_idx] = bed_code_to_dosage(code);
                }
            }

            let site = self.sites[snp_idx].clone();
            return Some((row, site));
        }
        None
    }

    pub fn next_snp_selected_raw(
        &mut self,
        sample_indices: &[usize],
    ) -> Option<(Vec<f32>, SiteInfo)> {
        if sample_indices.len() == self.n_samples {
            return self.next_snp_raw();
        }
        while self.cur < self.n_snps {
            let snp_idx = self.cur;
            self.cur += 1;

            if self.window_snps.is_some() {
                let window_end = self.window_start_snp + self.window_len_snps;
                if snp_idx < self.window_start_snp || snp_idx >= window_end {
                    if let Err(e) = self.remap_window(snp_idx) {
                        panic!("failed to remap BED window: {e}");
                    }
                }
            }

            let snp_bytes = match self.snp_bytes(snp_idx) {
                Some(bytes) => bytes,
                None => return None,
            };

            let mut row: Vec<f32> = vec![-9.0; sample_indices.len()];
            for (out_i, &samp_idx) in sample_indices.iter().enumerate() {
                if samp_idx >= self.n_samples {
                    return None;
                }
                let byte = snp_bytes[samp_idx >> 2];
                let code = (byte >> ((samp_idx & 3) * 2)) & 0b11;
                row[out_i] = bed_code_to_dosage(code);
            }

            let site = self.sites[snp_idx].clone();
            return Some((row, site));
        }
        None
    }

    #[allow(dead_code)]
    pub fn next_snp(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        loop {
            let (mut row, mut site) = self.next_snp_raw()?;
            let keep = process_snp_row(
                &mut row,
                &mut site.ref_allele,
                &mut site.alt_allele,
                self.maf,
                self.miss,
                self.fill_missing,
                self.apply_het_filter,
                self.het_threshold,
            );
            if keep {
                return Some((row, site));
            }
        }
    }
}

// ======================================================================
// VCF SNP iterator (single SNP each time)
// ======================================================================
pub struct VcfSnpIter {
    pub samples: Vec<String>,
    reader: Box<dyn BufRead + Send + Sync + 'static>,
    #[allow(dead_code)]
    maf: f32,
    #[allow(dead_code)]
    miss: f32,
    #[allow(dead_code)]
    fill_missing: bool,
    #[allow(dead_code)]
    apply_het_filter: bool,
    #[allow(dead_code)]
    het_threshold: f32,
    finished: bool,
}

impl VcfSnpIter {
    pub fn new_with_fill(
        path: &str,
        maf: f32,
        miss: f32,
        fill_missing: bool,
        apply_het_filter: bool,
        het_threshold: f32,
    ) -> Result<Self, String> {
        let p = Path::new(path);
        let mut reader = open_text_maybe_gz(p)?;

        // parse header to get samples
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
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
            finished: false,
        })
    }

    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    pub fn next_snp_raw(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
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

    #[allow(dead_code)]
    pub fn next_snp(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        loop {
            let (mut row, mut site) = self.next_snp_raw()?;
            let keep = process_snp_row(
                &mut row,
                &mut site.ref_allele,
                &mut site.alt_allele,
                self.maf,
                self.miss,
                self.fill_missing,
                self.apply_het_filter,
                self.het_threshold,
            );
            if keep {
                return Some((row, site));
            }
        }
    }
}

// ======================================================================
// Zero-allocation byte-level VCF / HMP parsing helpers
// ======================================================================

#[inline]
pub(crate) fn trim_line_end_bytes(mut bytes: &[u8]) -> &[u8] {
    while let Some(&last) = bytes.last() {
        if matches!(last, b'\n' | b'\r') {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

#[inline]
pub(crate) fn trim_ascii_bytes(mut bytes: &[u8]) -> &[u8] {
    while let Some(&first) = bytes.first() {
        if matches!(first, b' ' | b'\t' | b'\r' | b'\n') {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = bytes.last() {
        if matches!(last, b' ' | b'\t' | b'\r' | b'\n') {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

#[inline]
pub(crate) fn parse_i32_bytes_or_zero(bytes: &[u8]) -> i32 {
    let bytes = trim_ascii_bytes(bytes);
    if bytes.is_empty() {
        return 0;
    }
    let (neg, digits) = if bytes[0] == b'-' {
        (true, &bytes[1..])
    } else if bytes[0] == b'+' {
        (false, &bytes[1..])
    } else {
        (false, bytes)
    };
    if digits.is_empty() || digits.len() > 9 {
        return std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
    }
    let mut acc: i32 = 0;
    for &b in digits {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return 0;
        }
        acc = acc * 10 + d as i32;
    }
    if neg { -acc } else { acc }
}

#[inline]
pub(crate) fn find_vcf_gt_format_index(format_bytes: &[u8]) -> Option<usize> {
    if format_bytes == b"GT" || format_bytes.starts_with(b"GT:") {
        return Some(0);
    }
    format_bytes.split(|&b| b == b':').position(|f| f == b"GT")
}

#[inline]
pub(crate) fn parse_vcf_gt_code(gt_bytes: &[u8]) -> i8 {
    if gt_bytes.len() == 3 && (gt_bytes[1] == b'/' || gt_bytes[1] == b'|') {
        match (gt_bytes[0], gt_bytes[2]) {
            (b'0', b'0') => 0,
            (b'0', b'1') | (b'1', b'0') => 1,
            (b'1', b'1') => 2,
            _ => -9,
        }
    } else {
        -9
    }
}

#[inline]
pub(crate) fn extract_vcf_sample_gt_code(sample_bytes: &[u8], gt_idx: usize) -> i8 {
    if gt_idx == 0 {
        if sample_bytes.len() >= 3 && (sample_bytes.len() == 3 || sample_bytes[3] == b':') {
            return parse_vcf_gt_code(&sample_bytes[..3]);
        }
        return -9;
    }
    sample_bytes
        .split(|&b| b == b':')
        .nth(gt_idx)
        .map(parse_vcf_gt_code)
        .unwrap_or(-9)
}

/// Parse a diploid biallelic VCF GT token into `(dosage_code, het_phase_state)`:
/// - `dosage_code`: `0` (`0/0` or `0|0`), `1` (`0/1`, `1/0`, `0|1`, `1|0`), `2` (`1/1` or `1|1`), `-9` (missing/other)
/// - `het_phase_state`: `0` (not a phased het), `1` (`0|1`), `2` (`1|0`)
#[inline]
pub(crate) fn parse_vcf_gt_code_and_phase(gt_bytes: &[u8]) -> (i8, u8) {
    if gt_bytes.len() == 3 {
        match (gt_bytes[0], gt_bytes[1], gt_bytes[2]) {
            (b'0', b'/' | b'|', b'0') => (0, 0),
            (b'0', b'/', b'1') | (b'1', b'/', b'0') => (1, 0),
            (b'0', b'|', b'1') => (1, 1),
            (b'1', b'|', b'0') => (1, 2),
            (b'1', b'/' | b'|', b'1') => (2, 0),
            _ => (-9, 0),
        }
    } else {
        (-9, 0)
    }
}

#[inline]
pub(crate) fn extract_vcf_sample_gt_code_and_phase(
    sample_bytes: &[u8],
    gt_idx: usize,
) -> (i8, u8) {
    if gt_idx == 0 {
        if sample_bytes.len() >= 3 && (sample_bytes.len() == 3 || sample_bytes[3] == b':') {
            return parse_vcf_gt_code_and_phase(&sample_bytes[..3]);
        }
        return (-9, 0);
    }
    sample_bytes
        .split(|&b| b == b':')
        .nth(gt_idx)
        .map(parse_vcf_gt_code_and_phase)
        .unwrap_or((-9, 0))
}

// ======================================================================
// HMP SNP iterator (single SNP each time)
// Supports HapMap text files (.hmp / .hmp.gz).
// ======================================================================

#[inline]
pub(crate) fn is_dna_base_u8(b: u8) -> bool {
    matches!(b, b'A' | b'C' | b'G' | b'T')
}

#[inline]
pub(crate) fn default_alt_for_ref_u8(r: u8) -> u8 {
    match r {
        b'A' => b'C',
        b'C' | b'G' | b'T' => b'A',
        _ => b'A',
    }
}

#[inline]
pub(crate) fn iupac_to_pair_u8(b: u8) -> Option<(u8, u8)> {
    match b {
        b'R' => Some((b'A', b'G')),
        b'Y' => Some((b'C', b'T')),
        b'S' => Some((b'G', b'C')),
        b'W' => Some((b'A', b'T')),
        b'K' => Some((b'G', b'T')),
        b'M' => Some((b'A', b'C')),
        _ => None,
    }
}

fn split_hmp_fields(line: &str) -> Vec<&str> {
    let tab_cols: Vec<&str> = line.trim_end().split('\t').collect();
    if tab_cols.len() >= 12 {
        return tab_cols;
    }
    line.split_whitespace().collect()
}

#[inline]
pub(crate) fn parse_hmp_alleles_bytes(field: &[u8]) -> Option<(u8, u8)> {
    let f = trim_ascii_bytes(field);
    if f.is_empty() {
        return None;
    }
    // Ultra-fast path: "A/G", "C/T", etc.
    if f.len() == 3 && matches!(f[1], b'/' | b'|' | b',' | b';') {
        let a = f[0].to_ascii_uppercase();
        let b = f[2].to_ascii_uppercase();
        if is_dna_base_u8(a) && is_dna_base_u8(b) {
            if a != b {
                return Some((a, b));
            }
            return Some((a, default_alt_for_ref_u8(a)));
        }
    }
    let mut bases = [0u8; 2];
    let mut base_count = 0usize;
    for part in f.split(|&b| matches!(b, b'/' | b'|' | b',' | b';')) {
        if part.is_empty() {
            continue;
        }
        for &ch in part {
            let up = ch.to_ascii_uppercase();
            if is_dna_base_u8(up) {
                if base_count == 0 {
                    bases[0] = up;
                    base_count = 1;
                } else if bases[0] != up {
                    bases[1] = up;
                    return Some((bases[0], bases[1]));
                }
                break;
            }
        }
    }
    let mut letters = [0u8; 3];
    let mut letter_count = 0usize;
    for &ch in f {
        if ch.is_ascii_alphabetic() {
            if letter_count < 3 {
                letters[letter_count] = ch.to_ascii_uppercase();
            }
            letter_count += 1;
        }
    }
    if letter_count == 2 && is_dna_base_u8(letters[0]) && is_dna_base_u8(letters[1]) {
        if letters[0] != letters[1] {
            return Some((letters[0], letters[1]));
        }
        return Some((letters[0], default_alt_for_ref_u8(letters[0])));
    }
    if letter_count == 1 && is_dna_base_u8(letters[0]) {
        return Some((letters[0], default_alt_for_ref_u8(letters[0])));
    }
    None
}

#[inline]
pub(crate) fn parse_hmp_gt_bytes(token: &[u8]) -> Option<(u8, u8)> {
    let t = trim_ascii_bytes(token);
    match t.len() {
        0 => None,
        1 => {
            let c = t[0].to_ascii_uppercase();
            if is_dna_base_u8(c) {
                Some((c, c))
            } else {
                iupac_to_pair_u8(c)
            }
        }
        2 => {
            let a = t[0].to_ascii_uppercase();
            let b = t[1].to_ascii_uppercase();
            if is_dna_base_u8(a) && is_dna_base_u8(b) {
                Some((a, b))
            } else {
                None
            }
        }
        3 if t[1] == b'/' || t[1] == b'|' => {
            let a = t[0].to_ascii_uppercase();
            let b = t[2].to_ascii_uppercase();
            if is_dna_base_u8(a) && is_dna_base_u8(b) {
                Some((a, b))
            } else {
                None
            }
        }
        _ => {
            if t.contains(&b'/') || t.contains(&b'|') {
                let mut alleles = [0u8; 2];
                let mut count = 0usize;
                for part in t.split(|&b| b == b'/' || b == b'|') {
                    if part.is_empty() {
                        continue;
                    }
                    for &ch in part {
                        let up = ch.to_ascii_uppercase();
                        if is_dna_base_u8(up) {
                            alleles[count] = up;
                            count += 1;
                            break;
                        }
                    }
                    if count >= 2 {
                        return Some((alleles[0], alleles[1]));
                    }
                }
                return None;
            }
            let mut letters = [0u8; 2];
            let mut count = 0usize;
            for &ch in t {
                if ch.is_ascii_alphabetic() {
                    if count < 2 {
                        letters[count] = ch.to_ascii_uppercase();
                    }
                    count += 1;
                }
            }
            if count == 1 {
                let c = letters[0];
                if is_dna_base_u8(c) {
                    return Some((c, c));
                }
                return iupac_to_pair_u8(c);
            }
            if count >= 2 && is_dna_base_u8(letters[0]) && is_dna_base_u8(letters[1]) {
                return Some((letters[0], letters[1]));
            }
            None
        }
    }
}

#[inline]
pub(crate) fn hmp_gt_bytes_to_code(token: &[u8], ref_b: u8, alt_b: u8) -> i8 {
    if let Some((a1, a2)) = parse_hmp_gt_bytes(token) {
        if (a1 == ref_b || a1 == alt_b) && (a2 == ref_b || a2 == alt_b) {
            ((a1 == alt_b) as i8) + ((a2 == alt_b) as i8)
        } else {
            -9
        }
    } else {
        -9
    }
}

pub(crate) fn infer_hmp_ref_alt_from_bytes<'a, I>(tokens: I) -> (u8, u8)
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut first = 0u8;
    for tok in tokens {
        if let Some((a, b)) = parse_hmp_gt_bytes(tok) {
            for x in [a, b] {
                if is_dna_base_u8(x) {
                    if first == 0 {
                        first = x;
                    } else if first != x {
                        return (first, x);
                    }
                }
            }
        }
    }
    if first != 0 {
        return (first, default_alt_for_ref_u8(first));
    }
    (b'A', b'C')
}

pub struct HmpSnpIter {
    pub samples: Vec<String>,
    reader: Box<dyn BufRead + Send + Sync + 'static>,
    #[allow(dead_code)]
    maf: f32,
    #[allow(dead_code)]
    miss: f32,
    #[allow(dead_code)]
    fill_missing: bool,
    #[allow(dead_code)]
    apply_het_filter: bool,
    #[allow(dead_code)]
    het_threshold: f32,
    finished: bool,
}

impl HmpSnpIter {
    pub fn new_with_fill(
        path: &str,
        maf: f32,
        miss: f32,
        fill_missing: bool,
        apply_het_filter: bool,
        het_threshold: f32,
    ) -> Result<Self, String> {
        let p = Path::new(path);
        let mut reader = open_text_maybe_gz(p)?;
        let mut header_line = String::new();
        let samples: Vec<String>;

        loop {
            header_line.clear();
            let n = reader
                .read_line(&mut header_line)
                .map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("No HapMap header found".into());
            }
            let trimmed = header_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let parts = split_hmp_fields(trimmed);
            if parts.len() < 12 {
                return Err("Malformed HapMap header: expected >=12 columns".into());
            }
            samples = parts[11..].iter().map(|s| s.to_string()).collect();
            break;
        }

        Ok(Self {
            samples,
            reader,
            maf,
            miss,
            fill_missing,
            apply_het_filter,
            het_threshold,
            finished: false,
        })
    }

    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    pub fn next_snp_raw(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        if self.finished {
            return None;
        }

        let mut line = Vec::with_capacity(self.samples.len().saturating_mul(3).max(256));
        loop {
            line.clear();
            let n = self.reader.read_until(b'\n', &mut line).ok()?;
            if n == 0 {
                self.finished = true;
                return None;
            }
            let trimmed = trim_ascii_bytes(&line);
            if trimmed.is_empty() || trimmed[0] == b'#' {
                continue;
            }

            // Fast path for standard tab-delimited HapMap rows.
            let tab_fields: Option<(&[u8], &[u8], &[u8], &[u8], &[u8])> = {
                let mut tab_positions = [0usize; 11];
                let mut found = 0usize;
                for (idx, &b) in trimmed.iter().enumerate() {
                    if b == b'\t' {
                        tab_positions[found] = idx;
                        found += 1;
                        if found == 11 {
                            break;
                        }
                    }
                }
                if found == 11 {
                    Some((
                        &trimmed[..tab_positions[0]],
                        &trimmed[tab_positions[0] + 1..tab_positions[1]],
                        &trimmed[tab_positions[1] + 1..tab_positions[2]],
                        &trimmed[tab_positions[2] + 1..tab_positions[3]],
                        &trimmed[tab_positions[10] + 1..],
                    ))
                } else {
                    None
                }
            };

            if let Some((snp_b, alleles_b, chrom_b, pos_b, samples_tail)) = tab_fields {
                let chrom = String::from_utf8_lossy(chrom_b).into_owned();
                let pos = parse_i32_bytes_or_zero(pos_b);
                let (ref_b, alt_b) = if let Some((r, a)) = parse_hmp_alleles_bytes(alleles_b) {
                    if r != a {
                        (r, a)
                    } else {
                        infer_hmp_ref_alt_from_bytes(samples_tail.split(|&b| b == b'\t'))
                    }
                } else {
                    infer_hmp_ref_alt_from_bytes(samples_tail.split(|&b| b == b'\t'))
                };

                let mut row: Vec<f32> = Vec::with_capacity(self.samples.len());
                let mut sample_it = samples_tail.split(|&b| b == b'\t');
                for _ in 0..self.samples.len() {
                    let tok = sample_it.next().unwrap_or(b"N");
                    let code = hmp_gt_bytes_to_code(tok, ref_b, alt_b);
                    row.push(if code < 0 { -9.0 } else { code as f32 });
                }
                let snp_trimmed = trim_ascii_bytes(snp_b);
                let snp = if !snp_trimmed.is_empty() && snp_trimmed != b"." {
                    String::from_utf8_lossy(snp_trimmed).into_owned()
                } else {
                    format!("{}_{}", chrom, pos)
                };
                let site = SiteInfo {
                    chrom,
                    pos,
                    snp,
                    ref_allele: (ref_b as char).to_string(),
                    alt_allele: (alt_b as char).to_string(),
                };
                return Some((row, site));
            }

            // Fallback for whitespace-delimited HapMap rows.
            let line_str = String::from_utf8_lossy(trimmed);
            let parts = split_hmp_fields(&line_str);
            if parts.len() < 11 {
                continue;
            }
            let chrom = parts[2].to_string();
            let pos = parse_i32_bytes_or_zero(parts[3].as_bytes());
            let sample_fields = if parts.len() > 11 {
                &parts[11..]
            } else {
                &[][..]
            };
            let (ref_b, alt_b) = if let Some((r, a)) = parse_hmp_alleles_bytes(parts[1].as_bytes()) {
                if r != a {
                    (r, a)
                } else {
                    infer_hmp_ref_alt_from_bytes(sample_fields.iter().map(|s| s.as_bytes()))
                }
            } else {
                infer_hmp_ref_alt_from_bytes(sample_fields.iter().map(|s| s.as_bytes()))
            };
            let mut row: Vec<f32> = Vec::with_capacity(self.samples.len());
            for i in 0..self.samples.len() {
                let tok = if i < sample_fields.len() {
                    sample_fields[i].as_bytes()
                } else {
                    b"N"
                };
                let code = hmp_gt_bytes_to_code(tok, ref_b, alt_b);
                row.push(if code < 0 { -9.0 } else { code as f32 });
            }
            let snp = parts
                .first()
                .map(|value| value.trim())
                .filter(|value| !value.is_empty() && *value != ".")
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{}_{}", chrom, pos));
            let site = SiteInfo {
                chrom,
                pos,
                snp,
                ref_allele: (ref_b as char).to_string(),
                alt_allele: (alt_b as char).to_string(),
            };
            return Some((row, site));
        }
    }

    #[allow(dead_code)]
    pub fn next_snp(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        loop {
            let (mut row, mut site) = self.next_snp_raw()?;
            let keep = process_snp_row(
                &mut row,
                &mut site.ref_allele,
                &mut site.alt_allele,
                self.maf,
                self.miss,
                self.fill_missing,
                self.apply_het_filter,
                self.het_threshold,
            );
            if keep {
                return Some((row, site));
            }
        }
    }
}

// ======================================================================
// FILE matrix iterator for TXT/NPY/BIN:
// - TXT: read numeric text matrix in chunks and cache as .npy (float32, C-order)
// - NPY: mmap float32 matrix directly
// - BIN: mmap bit-packed 0/1 matrix directly
// ======================================================================
pub struct TxtSnpIter {
    #[allow(dead_code)]
    pub path: String,
    #[allow(dead_code)]
    pub matrix_path: String,
    pub samples: Vec<String>,
    pub sites: Vec<SiteInfo>,
    mmap: Mmap,
    matrix_kind: TxtMatrixKind,
    data_offset: usize,
    n_samples: usize,
    n_snps: usize,
    row_bytes: usize,
    cur: usize,
}

impl TxtSnpIter {
    pub fn new(path: &str, delimiter: Option<&str>) -> Result<Self, String> {
        let paths = resolve_txt_paths(path)?;

        let delimiter = parse_delimiter_char(delimiter)?;
        let samples = read_id_file(&paths.id_path)?;
        let n_samples = samples.len();
        if n_samples == 0 {
            return Err("sample IDs are empty".into());
        }

        purge_stale_txt_cache(&paths)?;

        let (matrix_kind, matrix_path, n_snps, n_cols) =
            if let Some(bin_path) = paths.bin_path.as_ref() {
                let file = File::open(bin_path).map_err(|e| e.to_string())?;
                let mmap = unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?;
                let (rows, cols, _) = parse_bin01_header(&mmap[..])?;
                (TxtMatrixKind::Bin01, bin_path.clone(), rows, cols)
            } else {
                let (rows, cols) = if let Some(txt_path) = paths.txt_path.as_ref() {
                    ensure_cached_text_npy(txt_path, &paths.npy_path, delimiter, n_samples)?
                } else {
                    let file = File::open(&paths.npy_path).map_err(|e| e.to_string())?;
                    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?;
                    let (rows, cols, _) = parse_npy_f32_header(&mmap[..])?;
                    (rows, cols)
                };
                (TxtMatrixKind::NpyF32, paths.npy_path.clone(), rows, cols)
            };
        if n_cols != n_samples {
            return Err(format!(
                "sample ID count mismatch: ids={}, matrix columns={}",
                n_samples, n_cols
            ));
        }
        let sites = resolve_txt_sites(&paths, n_snps)?;

        let file = File::open(&matrix_path).map_err(|e| e.to_string())?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?;
        let (rows, cols, data_offset) = match matrix_kind {
            TxtMatrixKind::NpyF32 => parse_npy_f32_header(&mmap[..])?,
            TxtMatrixKind::Bin01 => parse_bin01_header(&mmap[..])?,
        };
        if rows != n_snps || cols != n_samples {
            return Err(format!(
                "cached matrix shape mismatch for {}: expected ({}, {}), got ({}, {})",
                matrix_path.display(),
                n_snps,
                n_samples,
                rows,
                cols
            ));
        }
        let row_bytes = match matrix_kind {
            TxtMatrixKind::NpyF32 => n_samples
                .checked_mul(4)
                .ok_or_else(|| "row byte size overflow".to_string())?,
            TxtMatrixKind::Bin01 => (n_samples + 7) / 8,
        };

        Ok(Self {
            path: paths.prefix.to_string_lossy().to_string(),
            matrix_path: matrix_path.to_string_lossy().to_string(),
            samples,
            sites,
            mmap,
            matrix_kind,
            data_offset,
            n_samples,
            n_snps,
            row_bytes,
            cur: 0,
        })
    }

    fn row_bytes(&self, snp_idx: usize) -> Option<&[u8]> {
        if snp_idx >= self.n_snps {
            return None;
        }
        let start = self
            .data_offset
            .checked_add(snp_idx.checked_mul(self.row_bytes)?)?;
        let end = start.checked_add(self.row_bytes)?;
        if end > self.mmap.len() {
            return None;
        }
        Some(&self.mmap[start..end])
    }

    pub fn get_snp_row(&self, snp_idx: usize) -> Option<(Vec<f32>, SiteInfo)> {
        let bytes = self.row_bytes(snp_idx)?;
        let mut row = Vec::with_capacity(self.n_samples);
        match self.matrix_kind {
            TxtMatrixKind::NpyF32 => {
                for chunk in bytes.chunks_exact(4) {
                    row.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            TxtMatrixKind::Bin01 => {
                let mut idx: usize = 0;
                for &b in bytes.iter() {
                    for bit in 0..8 {
                        if idx >= self.n_samples {
                            break;
                        }
                        let v = if ((b >> bit) & 1) != 0 { 1.0 } else { 0.0 };
                        row.push(v);
                        idx += 1;
                    }
                }
            }
        }
        if row.len() != self.n_samples {
            return None;
        }
        Some((row, self.sites[snp_idx].clone()))
    }

    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    pub fn next_snp(&mut self) -> Option<(Vec<f32>, SiteInfo)> {
        if self.cur >= self.n_snps {
            return None;
        }
        let idx = self.cur;
        self.cur += 1;
        self.get_snp_row(idx)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        normalize_bimranges, process_snp_row_with_stats, process_snp_row_with_stats_preserve_alt,
        read_bim, site_matches_bimranges, BedSnpIter, BimChunkReader, TxtSnpIter, BIN01_MAGIC,
        BIN_SITE_MAGIC, LEGACY_BSITE_HEADER_LEN, LEGACY_BSITE_MAGIC, LEGACY_BSITE_VERSION,
    };
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(prefix: &str) -> std::path::PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_{prefix}_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn bed_snp_iter_pread_window_matches_mmap_and_respects_row_capacity() {
        let dir = make_temp_dir("bed_iter_pread");
        let prefix = dir.join("toy");
        fs::write(
            prefix.with_extension("fam"),
            "1 1 0 0 1 -9\n2 2 0 0 1 -9\n3 3 0 0 1 -9\n4 4 0 0 1 -9\n",
        )
        .unwrap();
        fs::write(
            prefix.with_extension("bim"),
            "1 rs1 0 10 A G\n1 rs2 0 20 C T\n1 rs3 0 30 G A\n1 rs4 0 40 T C\n",
        )
        .unwrap();
        fs::write(
            prefix.with_extension("bed"),
            [0x6c, 0x1b, 0x01, 0xE4, 0x39, 0xB4, 0xA5],
        )
        .unwrap();

        let mut mmap = BedSnpIter::new_with_fill_window(
            prefix.to_str().unwrap(),
            0.0,
            1.0,
            false,
            false,
            1.0,
            1,
        )
        .unwrap();
        let mut pread = BedSnpIter::new_with_fill_pread_window(
            prefix.to_str().unwrap(),
            0.0,
            1.0,
            false,
            false,
            1.0,
            1,
        )
        .unwrap();
        pread.set_pread_window_snps(2);

        for _ in 0..4 {
            let expected = mmap.next_snp_raw().unwrap();
            let observed = pread.next_snp_raw().unwrap();
            assert_eq!(observed.0, expected.0);
            assert_eq!(observed.1.chrom, expected.1.chrom);
            assert_eq!(observed.1.pos, expected.1.pos);
            assert_eq!(observed.1.snp, expected.1.snp);
            assert_eq!(observed.1.ref_allele, expected.1.ref_allele);
            assert_eq!(observed.1.alt_allele, expected.1.alt_allele);
            assert!(pread.pread_buffer.len() <= 2 * pread.bytes_per_snp);
        }

        assert!(mmap.next_snp_raw().is_none());
        assert!(pread.next_snp_raw().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pgen_iter_reads_sequential_dosage_blocks_directly() {
        let dir = make_temp_dir("pgen_iter_f32");
        let prefix = dir.join("toy");
        let mut pgen = vec![0x6c, 0x1b, 0x02];
        pgen.extend_from_slice(&2u32.to_le_bytes());
        pgen.extend_from_slice(&5u32.to_le_bytes());
        pgen.push(0); // fixed hard-call storage flags
        pgen.extend_from_slice(&[0xc4, 0x01, 0xaa, 0x02]);
        fs::write(prefix.with_extension("pgen"), pgen).unwrap();
        fs::write(
            prefix.with_extension("psam"),
            "#FID IID\nf1 s1\nf1 s2\nf1 s3\nf1 s4\nf1 s5\n",
        )
        .unwrap();
        fs::write(
            prefix.with_extension("pvar"),
            "#CHROM POS ID REF ALT\n1 10 rs1 A G\n1 20 rs2 C T\n",
        )
        .unwrap();

        let mut iter =
            BedSnpIter::new_with_fill(prefix.to_str().unwrap(), 0.0, 1.0, false, false, 1.0)
                .unwrap();
        assert!(iter.is_pgen_source());
        let mut values = [99.0_f32; 10];
        assert_eq!(iter.read_next_pgen_block_f32(3, &mut values).unwrap(), 2);
        assert_eq!(values, [0.0, 1.0, 0.0, -9.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0]);
        assert_eq!(iter.cursor(), 2);
        assert_eq!(iter.read_next_pgen_block_f32(1, &mut [0.0; 5]).unwrap(), 0);
        iter.set_cursor(0);
        let mut values_f64 = [99.0_f64; 10];
        assert_eq!(
            iter.read_next_pgen_block_f64(2, &mut values_f64).unwrap(),
            2
        );
        assert_eq!(
            values_f64,
            [0.0, 1.0, 0.0, -9.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pgen_grm_window_batches_rows_and_preserves_packed_calls() {
        let dir = make_temp_dir("pgen_iter_packed_window");
        let prefix = dir.join("toy");
        let mut pgen = vec![0x6c, 0x1b, 0x02];
        pgen.extend_from_slice(&2u32.to_le_bytes());
        pgen.extend_from_slice(&5u32.to_le_bytes());
        pgen.push(0); // fixed hard-call storage flags
        pgen.extend_from_slice(&[0xc4, 0x01, 0xaa, 0x02]);
        fs::write(prefix.with_extension("pgen"), pgen).unwrap();
        fs::write(
            prefix.with_extension("psam"),
            "#FID IID\nf1 s1\nf1 s2\nf1 s3\nf1 s4\nf1 s5\n",
        )
        .unwrap();
        fs::write(
            prefix.with_extension("pvar"),
            "#CHROM POS ID REF ALT\n1 10 rs1 A G\n1 20 rs2 C T\n",
        )
        .unwrap();

        let mut iter = BedSnpIter::new_for_grm_window(prefix.to_str().unwrap(), 1).unwrap();
        assert!(iter.is_pgen_source());
        iter.ensure_window_for_snp(0).unwrap();
        assert_eq!(iter.mapped_contiguous_snps_from(0), 2);

        assert_eq!(iter.packed_snp_bytes_at(0).unwrap().as_ref(), &[0x48, 0x02]);
        assert_eq!(iter.packed_snp_bytes_at(1).unwrap().as_ref(), &[0xff, 0x03]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn windowed_bed_max_contiguous_window_snps_nonzero_before_first_remap() {
        let dir = std::env::temp_dir().join(format!(
            "janusx_bed_win_cap_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("tiny_bed");
        let n_snps = 12usize;
        let mut bed = vec![0x6c_u8, 0x1b, 0x01];
        bed.extend(std::iter::repeat_n(0x00_u8, n_snps));
        fs::write(prefix.with_extension("bed"), bed).unwrap();
        fs::write(
            prefix.with_extension("fam"),
            "f1 s1 0 0 0 -9\nf1 s2 0 0 0 -9\nf1 s3 0 0 0 -9\nf1 s4 0 0 0 -9\n",
        )
        .unwrap();
        let mut bim = String::new();
        for i in 0..n_snps {
            bim.push_str(&format!("1\trs{i}\t0\t{}\tA\tG\n", (i + 1) * 100));
        }
        fs::write(prefix.with_extension("bim"), bim).unwrap();

        let mut iter = BedSnpIter::new_for_grm_window(prefix.to_str().unwrap(), 1).unwrap();
        iter.window_snps = Some(4);
        iter.window_start_snp = 0;
        iter.window_len_snps = 0;
        assert_eq!(iter.mapped_contiguous_snps_from(0), 0);
        assert_eq!(iter.max_contiguous_window_snps(), 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn process_snp_row_preserve_alt_keeps_original_allele_order() {
        let mut row_preserve = vec![2.0_f32, 2.0, 1.0, 0.0, -9.0];
        let mut ref_preserve = "C".to_string();
        let mut alt_preserve = "G".to_string();
        let stats_preserve = process_snp_row_with_stats_preserve_alt(
            &mut row_preserve,
            &mut ref_preserve,
            &mut alt_preserve,
            0.02,
            0.5,
            true,
            false,
            0.0,
        )
        .expect("preserve-alt row should pass filters");
        assert_eq!(stats_preserve.missing_count, 1);
        assert_eq!(ref_preserve, "C");
        assert_eq!(alt_preserve, "G");
        assert_eq!(&row_preserve[..4], &[2.0, 2.0, 1.0, 0.0]);
        assert!((row_preserve[4] - 1.25).abs() < 1e-6);

        let mut row_legacy = vec![2.0_f32, 2.0, 1.0, 0.0, -9.0];
        let mut ref_legacy = "C".to_string();
        let mut alt_legacy = "G".to_string();
        let stats_legacy = process_snp_row_with_stats(
            &mut row_legacy,
            &mut ref_legacy,
            &mut alt_legacy,
            0.02,
            0.5,
            true,
            false,
            0.0,
        )
        .expect("legacy row should pass filters");
        assert_eq!(stats_legacy.missing_count, 1);
        assert_eq!(ref_legacy, "G");
        assert_eq!(alt_legacy, "C");
        assert_eq!(&row_legacy[..4], &[0.0, 0.0, 1.0, 2.0]);
        assert!((row_legacy[4] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn txt_iter_defaults_work() {
        let dir = make_temp_dir("txt_default");
        let txt_path = dir.join("geno.txt");
        let id_path = dir.join("geno.id");

        fs::write(&txt_path, "0.1 -0.2 0.3\n-0.4 0.5 -0.6\n").unwrap();
        fs::write(&id_path, "s1\ns2\ns3\n").unwrap();

        let mut it = TxtSnpIter::new(txt_path.to_str().unwrap(), None).unwrap();
        assert_eq!(it.n_samples(), 3);
        assert_eq!(it.sites.len(), 2);
        assert_eq!(it.sites[0].chrom, "N");
        assert_eq!(it.sites[0].pos, 1);
        assert_eq!(it.sites[1].chrom, "N");
        assert_eq!(it.sites[1].pos, 2);

        let (row0, site0) = it.next_snp().unwrap();
        assert_eq!(site0.pos, 1);
        assert!((row0[0] - 0.1).abs() < 1e-6);
        assert!((row0[1] + 0.2).abs() < 1e-6);
        assert!((row0[2] - 0.3).abs() < 1e-6);

        let (row1, site1) = it.next_snp().unwrap();
        assert_eq!(site1.pos, 2);
        assert!((row1[0] + 0.4).abs() < 1e-6);
        assert!((row1[1] - 0.5).abs() < 1e-6);
        assert!((row1[2] + 0.6).abs() < 1e-6);
        assert!(it.next_snp().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bim_chunk_reader_masked_range_only_materializes_kept_rows() {
        let dir = make_temp_dir("bim_masked_range");
        let prefix = dir.join("toy");
        let bim_path = prefix.with_extension("bim");
        fs::write(
            &bim_path,
            "1 rs1 0 10 A G\n1 rs2 0 20 C T\n1 rs3 0 30 G A\n1 rs4 0 40 T C\n",
        )
        .unwrap();

        let mut reader = BimChunkReader::open(prefix.to_str().unwrap()).unwrap();
        let sites = reader
            .read_range_masked(0, 4, &[false, true, false, true])
            .unwrap();
        assert_eq!(sites.len(), 2);
        assert_eq!(sites[0].snp, "rs2");
        assert_eq!(sites[1].snp, "rs4");
        reader.ensure_exhausted(4).unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bim_chunk_reader_raw_range_masked_matches_read_range() {
        let dir = make_temp_dir("bim_raw_range");
        let prefix = dir.join("toy");
        let bim_path = prefix.with_extension("bim");
        fs::write(
            &bim_path,
            "1\trs1\t0\t10\tA\tG\r\n2\x0brs2\x0c0\t2000\tC\tT\n3\t.\t0\t300\tG\tA\n4\trs4\t0\t-5\tT\tC\n",
        )
        .unwrap();

        let mut reader = BimChunkReader::open(prefix.to_str().unwrap()).unwrap();
        let mut raw = super::RawBimChunk::default();
        reader.read_raw_range(0, 4, &mut raw).unwrap();
        let keep = [false, true, false, true];
        let mut got = Vec::new();
        reader
            .parse_raw_chunk_masked_with(
                &raw,
                |offset| keep[offset],
                |offset, chrom, pos, snp, a0, a1| {
                    got.push((
                        offset,
                        chrom.to_owned(),
                        pos,
                        snp.to_owned(),
                        a0.to_owned(),
                        a1.to_owned(),
                    ));
                },
            )
            .unwrap();
        assert_eq!(
            got,
            vec![
                (
                    1,
                    "2".to_owned(),
                    2000,
                    "rs2".to_owned(),
                    "C".to_owned(),
                    "T".to_owned()
                ),
                (
                    3,
                    "4".to_owned(),
                    -5,
                    "rs4".to_owned(),
                    "T".to_owned(),
                    "C".to_owned()
                ),
            ]
        );
        reader.ensure_exhausted(4).unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bim_chunk_reader_raw_range_edge_cases_and_pvar_validation() {
        // 1. parse_i32_ascii_or_zero: 10-digit bounds, overflow, sign, invalid
        assert_eq!(super::parse_i32_ascii_or_zero("2147483647"), i32::MAX);
        assert_eq!(super::parse_i32_ascii_or_zero("-2147483648"), i32::MIN);
        assert_eq!(super::parse_i32_ascii_or_zero("+42"), 42);
        assert_eq!(super::parse_i32_ascii_or_zero("9999999999"), 0);
        assert_eq!(super::parse_i32_ascii_or_zero("abc"), 0);
        assert_eq!(super::parse_i32_ascii_or_zero(""), 0);

        // 2. Multi-chunk RawBimChunk reuse + non-ASCII fallback
        let dir = make_temp_dir("bim_raw_edges");
        let prefix = dir.join("multi");
        fs::write(
            prefix.with_extension("bim"),
            "1\trs1\t0\t10\tA\tG\n2\trs_α\t0\t20\tC\tT\n3\trs3\t0\t30\tG\tA\n4\trs4\t0\t40\tT\tC\n",
        )
        .unwrap();
        let mut reader = BimChunkReader::open(prefix.to_str().unwrap()).unwrap();
        let mut raw = super::RawBimChunk::default();
        let mut seen = Vec::new();
        for (st, ed) in [(0, 2), (2, 4)] {
            reader.read_raw_range(st, ed, &mut raw).unwrap();
            reader
                .parse_raw_chunk_masked_with(
                    &raw,
                    |_| true,
                    |_, chrom, pos, snp, a0, a1| {
                        seen.push((
                            chrom.to_owned(),
                            pos,
                            snp.to_owned(),
                            a0.to_owned(),
                            a1.to_owned(),
                        ));
                    },
                )
                .unwrap();
        }
        assert_eq!(seen.len(), 4);
        assert_eq!(seen[1].2, "rs_α");
        assert_eq!(seen[3].1, 40);
        reader.ensure_exhausted(4).unwrap();
        drop(reader);

        // 3. Dropped malformed row still errors
        let bad_prefix = dir.join("bad");
        fs::write(
            bad_prefix.with_extension("bim"),
            "1\trs1\t0\t10\tA\tG\n2\tONLY_THREE\t0\n",
        )
        .unwrap();
        let mut bad_reader = BimChunkReader::open(bad_prefix.to_str().unwrap()).unwrap();
        bad_reader.read_raw_range(0, 2, &mut raw).unwrap();
        let err = bad_reader
            .parse_raw_chunk_masked_with(&raw, |offset| offset == 0, |_, _, _, _, _, _| {})
            .unwrap_err();
        assert!(err.contains("Malformed BIM line"), "unexpected err: {err}");
        drop(bad_reader);

        // 4. PVAR comments/empty lines skipped + multiallelic ALT rejected even if dropped
        let pvar_prefix = dir.join("pv");
        fs::write(
            pvar_prefix.with_extension("pgen"),
            [0x6c, 0x1b, 0x02, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        )
        .unwrap();
        fs::write(
            pvar_prefix.with_extension("pvar"),
            "##meta=1\n#CHROM\tPOS\tID\tREF\tALT\n\n#comment\n1\t100\trs1\tA\tG\n1\t200\trs2\tC\tT,G\n",
        )
        .unwrap();
        let mut pv_reader = BimChunkReader::open(pvar_prefix.to_str().unwrap()).unwrap();
        pv_reader.read_raw_range(0, 2, &mut raw).unwrap();
        let pv_err = pv_reader
            .parse_raw_chunk_masked_with(&raw, |offset| offset == 0, |_, _, _, _, _, _| {})
            .unwrap_err();
        assert!(
            pv_err.contains("only biallelic PGEN variants are supported"),
            "unexpected pvar err: {pv_err}"
        );
        drop(pv_reader);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn txt_iter_reads_header_delim() {
        let dir = make_temp_dir("txt_header_delim");
        let txt_path = dir.join("geno.txt");
        let id_path = dir.join("geno.id");

        fs::write(&txt_path, "1,2,3\n4,5,6\n").unwrap();
        fs::write(&id_path, "a\nb\nc\n").unwrap();

        let it = TxtSnpIter::new(txt_path.to_str().unwrap(), Some(",")).unwrap();
        assert_eq!(it.n_samples(), 3);
        assert_eq!(it.sites.len(), 2);
        assert_eq!(it.samples[0], "a");
        assert_eq!(it.samples[1], "b");
        assert_eq!(it.samples[2], "c");
        assert_eq!(it.sites[0].chrom, "N");
        assert_eq!(it.sites[0].pos, 1);
        assert_eq!(it.sites[0].ref_allele, "N");
        assert_eq!(it.sites[0].alt_allele, "N");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn txt_iter_prefers_source_bim_and_writes_cache_bim() {
        let dir = make_temp_dir("txt_bim_cache");
        let txt_path = dir.join("g.txt");
        let id_path = dir.join("g.id");
        let bim_path = dir.join("g.bim");
        let cache_prefix = dir.join("~g");
        let cache_bim_path = dir.join("~g.bim");

        fs::write(&txt_path, "0.1 0.2\n0.3 0.4\n").unwrap();
        fs::write(&id_path, "s1\ns2\n").unwrap();
        fs::write(&bim_path, "2 rsA 0 101 A G\n5 rsB 0 202 C T\n").unwrap();

        let it = TxtSnpIter::new(txt_path.to_str().unwrap(), None).unwrap();
        assert_eq!(it.sites.len(), 2);
        assert_eq!(it.sites[0].chrom, "2");
        assert_eq!(it.sites[0].pos, 101);
        assert_eq!(it.sites[0].ref_allele, "A");
        assert_eq!(it.sites[0].alt_allele, "G");
        assert_eq!(it.sites[1].chrom, "5");
        assert_eq!(it.sites[1].pos, 202);
        assert_eq!(it.sites[1].ref_allele, "C");
        assert_eq!(it.sites[1].alt_allele, "T");

        assert!(cache_bim_path.exists());
        let cached_sites = read_bim(cache_prefix.to_str().unwrap()).unwrap();
        assert_eq!(cached_sites.len(), 2);
        assert_eq!(cached_sites[0].chrom, "2");
        assert_eq!(cached_sites[0].pos, 101);
        assert_eq!(cached_sites[0].ref_allele, "A");
        assert_eq!(cached_sites[0].alt_allele, "G");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn txt_iter_accepts_fam_sidecar() {
        let dir = make_temp_dir("txt_with_fam");
        let txt_path = dir.join("geno.txt");
        let fam_path = dir.join("geno.fam");

        fs::write(&txt_path, "1 0 1\n0 1 0\n").unwrap();
        fs::write(
            &fam_path,
            "F1 S1 0 0 0 -9\nF2 S2 0 0 0 -9\nF3 S3 0 0 0 -9\n",
        )
        .unwrap();

        let it = TxtSnpIter::new(txt_path.to_str().unwrap(), None).unwrap();
        assert_eq!(it.n_samples(), 3);
        assert_eq!(it.samples, vec!["S1", "S2", "S3"]);
        assert_eq!(it.sites.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bin_iter_reads_bitpacked_rows() {
        let dir = make_temp_dir("bin_iter");
        let bin_path = dir.join("k.bin");
        let id_path = dir.join("k.id");
        let bim_path = dir.join("k.bim");

        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(BIN01_MAGIC);
        bytes.extend_from_slice(&(2u64).to_le_bytes()); // n_snps
        bytes.extend_from_slice(&(5u64).to_le_bytes()); // n_samples
        bytes.extend_from_slice(&(0u64).to_le_bytes()); // reserved
                                                        // row0: [0,1,0,1,1]
        bytes.push(0b0001_1010);
        // row1: [1,0,1,0,0]
        bytes.push(0b0000_0101);
        fs::write(&bin_path, bytes).unwrap();
        fs::write(&id_path, "a\nb\nc\nd\ne\n").unwrap();
        fs::write(&bim_path, "1 rs1 0 1 A K1\n1 rs2 0 2 A K2\n").unwrap();

        let mut it = TxtSnpIter::new(bin_path.to_str().unwrap(), None).unwrap();
        assert_eq!(it.n_samples(), 5);
        assert_eq!(it.sites.len(), 2);
        let (r0, _) = it.next_snp().unwrap();
        assert_eq!(r0, vec![0.0, 1.0, 0.0, 1.0, 1.0]);
        let (r1, _) = it.next_snp().unwrap();
        assert_eq!(r1, vec![1.0, 0.0, 1.0, 0.0, 0.0]);
        assert!(it.next_snp().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bin_iter_reads_bin_id_and_bin_site() {
        let dir = make_temp_dir("bin_iter_bin_sidecars");
        let bin_path = dir.join("k.bin");
        let id_path = dir.join("k.bin.id");
        let site_path = dir.join("k.bin.site");

        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(BIN01_MAGIC);
        bytes.extend_from_slice(&(2u64).to_le_bytes()); // n_snps
        bytes.extend_from_slice(&(3u64).to_le_bytes()); // n_samples
        bytes.extend_from_slice(&(0u64).to_le_bytes()); // reserved
                                                        // row0: [1,0,1]
        bytes.push(0b0000_0101);
        // row1: [0,1,0]
        bytes.push(0b0000_0010);
        fs::write(&bin_path, bytes).unwrap();
        fs::write(&id_path, "S1\nS2\nS3\n").unwrap();

        // binary site payload:
        // header + two kmers: "ATCG", "TGCA"
        let mut sb: Vec<u8> = Vec::new();
        sb.extend_from_slice(BIN_SITE_MAGIC);
        sb.extend_from_slice(&(2u64).to_le_bytes()); // n_sites
        sb.extend_from_slice(&(0u64).to_le_bytes()); // reserved
                                                     // "ATCG" => 00,01,10,11 => 0b1110_0100
        sb.extend_from_slice(&(4u16).to_le_bytes());
        sb.push(0b1110_0100);
        // "TGCA" => 01,11,10,00 => 0b0010_1101
        sb.extend_from_slice(&(4u16).to_le_bytes());
        sb.push(0b0010_1101);
        fs::write(&site_path, sb).unwrap();

        let it = TxtSnpIter::new(bin_path.to_str().unwrap(), None).unwrap();
        assert_eq!(it.n_samples(), 3);
        assert_eq!(it.samples, vec!["S1", "S2", "S3"]);
        assert_eq!(it.sites.len(), 2);
        assert_eq!(it.sites[0].chrom, "KMER");
        assert_eq!(it.sites[0].pos, 1);
        assert_eq!(it.sites[0].alt_allele, "ATCG");
        assert_eq!(it.sites[1].alt_allele, "TGCA");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bin_iter_reads_bsite_sidecar() {
        let dir = make_temp_dir("bin_iter_bsite");
        let bin_path = dir.join("k.bin");
        let id_path = dir.join("k.id");
        let bsite_path = dir.join("k.bsite");

        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(BIN01_MAGIC);
        bytes.extend_from_slice(&(2u64).to_le_bytes()); // n_snps
        bytes.extend_from_slice(&(3u64).to_le_bytes()); // n_samples
        bytes.extend_from_slice(&(0u64).to_le_bytes()); // reserved
        bytes.push(0b0000_0101);
        bytes.push(0b0000_0010);
        fs::write(&bin_path, bytes).unwrap();
        fs::write(&id_path, "S1\nS2\nS3\n").unwrap();

        let row1_len = 13usize + 2usize + 1usize + 2usize + 1usize;
        let row2_len = 13usize + 2usize + 2usize + 2usize + 1usize;
        let dict_offset = (LEGACY_BSITE_HEADER_LEN + row1_len + row2_len) as u64;

        let mut sb: Vec<u8> = Vec::new();
        sb.extend_from_slice(LEGACY_BSITE_MAGIC);
        sb.extend_from_slice(&LEGACY_BSITE_VERSION.to_le_bytes());
        sb.extend_from_slice(&(0u16).to_le_bytes()); // flags
        sb.extend_from_slice(&(2u64).to_le_bytes()); // n_sites
        sb.extend_from_slice(&(1u32).to_le_bytes()); // n_chrom
        sb.extend_from_slice(&dict_offset.to_le_bytes());
        sb.extend_from_slice(&(0u32).to_le_bytes()); // reserved
                                                     // row 1
        sb.extend_from_slice(&(0u32).to_le_bytes()); // chrom code
        sb.push(0u8); // strand '-'
        sb.extend_from_slice(&(0.0f32).to_le_bytes()); // cM
        sb.extend_from_slice(&(123i32).to_le_bytes()); // bp
        sb.extend_from_slice(&(1u16).to_le_bytes()); // a0 len
        sb.push(0x00); // A
        sb.extend_from_slice(&(1u16).to_le_bytes()); // a1 len
        sb.push(0x01); // T
                       // row 2
        sb.extend_from_slice(&(0u32).to_le_bytes()); // chrom code
        sb.push(1u8); // strand '+'
        sb.extend_from_slice(&(0.0f32).to_le_bytes()); // cM
        sb.extend_from_slice(&(456i32).to_le_bytes()); // bp
        sb.extend_from_slice(&(4u16).to_le_bytes()); // a0 len
        sb.push(0x10); // A,T
        sb.push(0x22); // C,C
        sb.extend_from_slice(&(1u16).to_le_bytes()); // a1 len
        sb.push(0x04); // N
                       // chromosome dictionary
        sb.extend_from_slice(&(4u16).to_le_bytes());
        sb.extend_from_slice(b"chr1");
        fs::write(&bsite_path, sb).unwrap();

        let it = TxtSnpIter::new(bin_path.to_str().unwrap(), None).unwrap();
        assert_eq!(it.n_samples(), 3);
        assert_eq!(it.samples, vec!["S1", "S2", "S3"]);
        assert_eq!(it.sites.len(), 2);
        assert_eq!(it.sites[0].chrom, "chr1_1");
        assert_eq!(it.sites[0].pos, 123);
        assert_eq!(it.sites[0].ref_allele, "A");
        assert_eq!(it.sites[0].alt_allele, "T");
        assert_eq!(it.sites[1].chrom, "chr1_2");
        assert_eq!(it.sites[1].pos, 456);
        assert_eq!(it.sites[1].ref_allele, "ATCC");
        assert_eq!(it.sites[1].alt_allele, "N");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalize_and_match_bimranges_handles_chr_prefix_case_and_bounds() {
        let ranges = normalize_bimranges(Some(vec![
            ("chr1".to_string(), 100, 200),
            ("CHR2".to_string(), 500, 300),
            ("chrX".to_string(), 10, 20),
        ]))
        .unwrap();

        assert_eq!(ranges[0].chrom_key, "1");
        assert_eq!((ranges[0].start, ranges[0].end), (100, 200));
        assert_eq!(ranges[1].chrom_key, "2");
        assert_eq!((ranges[1].start, ranges[1].end), (300, 500));
        assert_eq!(ranges[2].chrom_key, "X");

        assert!(site_matches_bimranges("1", 150, &ranges));
        assert!(site_matches_bimranges("chr1", 150, &ranges));
        assert!(site_matches_bimranges("CHR1", 100, &ranges));
        assert!(site_matches_bimranges("2", 400, &ranges));
        assert!(site_matches_bimranges("chrx", 15, &ranges));
        assert!(!site_matches_bimranges("1", 201, &ranges));
        assert!(!site_matches_bimranges("3", 150, &ranges));

        assert!(normalize_bimranges(Some(vec![("chr".to_string(), 1, 10)])).is_err());
        assert!(normalize_bimranges(Some(vec![("1".to_string(), -1, 10)])).is_err());
    }

    fn make_bgzf_block(payload: &[u8]) -> Vec<u8> {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write as _;

        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(payload).unwrap();
        let compressed = enc.finish().unwrap();

        let mut crc: u32 = 0xffff_ffff;
        for &b in payload {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        crc = !crc;

        // 10-byte GZIP header + 2-byte XLEN + 6-byte BC subfield + compressed + 8-byte trailer
        let total_size = 18 + compressed.len() + 8;
        let bsize = (total_size - 1) as u16;
        let mut block = Vec::with_capacity(total_size);
        block.extend_from_slice(&[
            0x1f, 0x8b, // ID1, ID2
            8,    // CM = deflate
            0x04, // FLG = FEXTRA
            0, 0, 0, 0, // MTIME
            0, // XFL
            255, // OS
            6, 0, // XLEN = 6
            b'B', b'C', 2, 0, // SI1, SI2, SLEN
        ]);
        block.extend_from_slice(&bsize.to_le_bytes());
        block.extend_from_slice(&compressed);
        block.extend_from_slice(&crc.to_le_bytes());
        block.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        block
    }

    #[test]
    fn raw_text_chunk_reader_handles_plain_gzip_and_parallel_bgzf() {
        use flate2::write::GzEncoder;
        use flate2::Compression;
        use std::io::Write as _;

        let dir = make_temp_dir("raw_text_chunk_reader");
        let mut expected = Vec::new();
        for i in 0..2000usize {
            expected.extend_from_slice(format!("chr1\t{}\trs{}\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1\t1/1\n", i + 1, i).as_bytes());
        }

        // 1. Plain text
        let plain_path = dir.join("test.vcf");
        fs::write(&plain_path, &expected).unwrap();
        let mut plain_reader = super::RawTextChunkReader::open(&plain_path).unwrap();
        let mut plain_out = Vec::new();
        while let Some(chunk) = plain_reader.next_chunk(None, 256 * 1024).unwrap() {
            assert_eq!(chunk.last().copied(), Some(b'\n'));
            plain_out.extend_from_slice(&chunk);
        }
        assert_eq!(plain_out, expected);

        // 2. Standard GZIP
        let gz_path = dir.join("test_std.vcf.gz");
        {
            let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(&expected).unwrap();
            fs::write(&gz_path, enc.finish().unwrap()).unwrap();
        }
        let mut gz_reader = super::RawTextChunkReader::open(&gz_path).unwrap();
        let mut gz_out = Vec::new();
        while let Some(chunk) = gz_reader.next_chunk(None, 256 * 1024).unwrap() {
            assert_eq!(chunk.last().copied(), Some(b'\n'));
            gz_out.extend_from_slice(&chunk);
        }
        assert_eq!(gz_out, expected);

        // 3. Multi-block BGZF inflated in parallel on a Rayon pool (including empty EOF block)
        let bgzf_path = dir.join("test_bgzf.vcf.gz");
        {
            let mut bgzf_bytes = Vec::new();
            for piece in expected.chunks(8192) {
                bgzf_bytes.extend_from_slice(&make_bgzf_block(piece));
            }
            // Standard BGZF EOF empty block
            bgzf_bytes.extend_from_slice(&make_bgzf_block(&[]));
            fs::write(&bgzf_path, bgzf_bytes).unwrap();
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut bgzf_reader = super::RawTextChunkReader::open(&bgzf_path).unwrap();
        let mut bgzf_out = Vec::new();
        while let Some(chunk) = bgzf_reader.next_chunk(Some(&pool), 256 * 1024).unwrap() {
            assert_eq!(chunk.last().copied(), Some(b'\n'));
            bgzf_out.extend_from_slice(&chunk);
        }
        assert_eq!(bgzf_out, expected);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn byte_level_vcf_and_hmp_parsers_handle_edge_cases() {
        assert_eq!(super::find_vcf_gt_format_index(b"GT"), Some(0));
        assert_eq!(super::find_vcf_gt_format_index(b"GT:DP:GQ"), Some(0));
        assert_eq!(super::find_vcf_gt_format_index(b"DP:GT:GQ"), Some(1));
        assert_eq!(super::find_vcf_gt_format_index(b"DP:GQ"), None);

        assert_eq!(super::extract_vcf_sample_gt_code(b"0/0", 0), 0);
        assert_eq!(super::extract_vcf_sample_gt_code(b"0|1:12:99", 0), 1);
        assert_eq!(super::extract_vcf_sample_gt_code(b"1/0:12", 0), 1);
        assert_eq!(super::extract_vcf_sample_gt_code(b"1|1:5", 0), 2);
        assert_eq!(super::extract_vcf_sample_gt_code(b"./.:0", 0), -9);
        assert_eq!(super::extract_vcf_sample_gt_code(b"15:1/1:40", 1), 2);
        assert_eq!(super::extract_vcf_sample_gt_code(b"15:./.:40", 1), -9);

        assert_eq!(super::parse_hmp_alleles_bytes(b"A/G"), Some((b'A', b'G')));
        assert_eq!(super::parse_hmp_alleles_bytes(b"c|t"), Some((b'C', b'T')));
        assert_eq!(super::hmp_gt_bytes_to_code(b"AA", b'A', b'G'), 0);
        assert_eq!(super::hmp_gt_bytes_to_code(b"AG", b'A', b'G'), 1);
        assert_eq!(super::hmp_gt_bytes_to_code(b"GA", b'A', b'G'), 1);
        assert_eq!(super::hmp_gt_bytes_to_code(b"GG", b'A', b'G'), 2);
        assert_eq!(super::hmp_gt_bytes_to_code(b"R", b'A', b'G'), 1);
        assert_eq!(super::hmp_gt_bytes_to_code(b"A", b'A', b'G'), 0);
        assert_eq!(super::hmp_gt_bytes_to_code(b"G", b'A', b'G'), 2);
        assert_eq!(super::hmp_gt_bytes_to_code(b"NN", b'A', b'G'), -9);
        assert_eq!(super::hmp_gt_bytes_to_code(b"CC", b'A', b'G'), -9);
    }
}
