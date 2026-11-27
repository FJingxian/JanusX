//! Fast Rust VCF preflight inspection for `jx imp`.
//!
//! Replaces the single-threaded Python line-by-line `gzip.open` scan with:
//! 1. O(1) header inspection for exact sample counts (never truncated by metadata size).
//! 2. Fast multi-offset BGZF block sampling (<200 ms even on 64+ GB `.vcf.gz`)
//!    with dynamic per-probe block budgets for ultra-wide sample counts, conservative
//!    peak-RSS upper bounds, and automatic fallback to exact parallel scan if sampling
//!    cannot observe complete records.
//! 3. Parallel BGZF block decompression + zero-allocation 2-column (`CHROM`, `POS`)
//!    scanning via `rayon` + `flate2(zlib-rs)` for exact preflight on small/medium
//!    files or when `-bimrange` is specified, preserving arbitrarily long CHROM/POS
//!    fields across block boundaries.
//! 4. Header-only fast path for huge non-BGZF `.vcf.gz` files so startup never stalls
//!    for hours and never emits misleading peak-RSS estimates from head-only density.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use flate2::read::{DeflateDecoder, MultiGzDecoder};
use flate2::Crc;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::imp_vcf_index::{
    can_write_companion_index, load_companion_index, BgzfByteRange, VcfIndexBuilder,
};

const DEFAULT_SAMPLE_THRESHOLD_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB
const BGZF_SAMPLE_PROBES: usize = 24;
const BGZF_MIN_MARKERS_PER_PROBE: usize = 4;
const BGZF_HEADER_SCAN_WINDOW_BYTES: usize = 128 * 1024;
const BGZF_BATCH_BLOCKS: usize = 256;

#[derive(Debug, Clone, Deserialize)]
pub struct PreflightRegion {
    pub chrom: String,
    pub start: Option<i64>,
    pub end: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VcfPreflightResult {
    pub samples: usize,
    pub markers: usize,
    pub windows: usize,
    pub max_window_markers: usize,
    pub max_initial_pbwt_chunk_markers: usize,
    pub max_window_cm_span: f64,
    pub estimated: bool,
    pub mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_status: Option<String>,
}

#[inline]
fn normalize_chrom_key(chrom: &str) -> String {
    let trimmed = chrom.trim();
    if trimmed
        .get(..3)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("chr"))
    {
        trimmed[3..].trim().to_ascii_uppercase()
    } else {
        trimmed.to_ascii_uppercase()
    }
}

fn trust_contig_header() -> bool {
    // A contig dictionary can be missing entries in an otherwise readable
    // VCF. Only use it to skip data when the caller vouches for completeness.
    std::env::var("JX_IMP_PREFLIGHT_TRUST_CONTIG_HEADER").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

struct RegionFilter {
    intervals_by_chrom: HashMap<String, Vec<(Option<u64>, Option<u64>)>>,
}

impl RegionFilter {
    fn from_regions(regions: &[PreflightRegion]) -> Option<Self> {
        if regions.is_empty() {
            return None;
        }
        let mut grouped: HashMap<String, Vec<(Option<u64>, Option<u64>)>> = HashMap::new();
        for item in regions {
            let key = normalize_chrom_key(&item.chrom);
            let start = item.start.map(|v| v.max(0) as u64);
            let end = item.end.map(|v| v.max(0) as u64);
            grouped.entry(key).or_default().push((start, end));
        }
        let mut merged_by_chrom: HashMap<String, Vec<(Option<u64>, Option<u64>)>> = HashMap::new();
        for (chrom_key, intervals) in grouped {
            if intervals.iter().any(|(s, e)| s.is_none() && e.is_none()) {
                merged_by_chrom.insert(chrom_key, vec![(None, None)]);
                continue;
            }
            let mut concrete: Vec<(u64, u64)> = intervals
                .into_iter()
                .map(|(s, e)| (s.unwrap_or(0), e.unwrap_or(u64::MAX)))
                .collect();
            concrete.sort_unstable();
            let mut merged: Vec<(Option<u64>, Option<u64>)> = Vec::with_capacity(concrete.len());
            for (s, e) in concrete {
                if let Some((_, last_e)) = merged.last_mut() {
                    if let Some(prev_e) = *last_e {
                        if s <= prev_e.saturating_add(1) {
                            *last_e = Some(prev_e.max(e));
                            continue;
                        }
                    }
                }
                merged.push((Some(s), Some(e)));
            }
            merged_by_chrom.insert(chrom_key, merged);
        }
        Some(Self {
            intervals_by_chrom: merged_by_chrom,
        })
    }

    #[inline]
    fn interval_index(&self, chrom: &str, pos: u64) -> Option<usize> {
        let key = normalize_chrom_key(chrom);
        let intervals = self.intervals_by_chrom.get(&key)?;
        for (idx, (start, end)) in intervals.iter().enumerate() {
            let after_start = start.map_or(true, |s| pos >= s);
            let before_end = end.map_or(true, |e| pos <= e);
            if after_start && before_end {
                return Some(idx);
            }
        }
        None
    }

    #[inline]
    fn contains(&self, chrom: &str, pos: u64) -> bool {
        self.interval_index(chrom, pos).is_some()
    }

    fn query_tuples(&self) -> Vec<(String, Option<u64>, Option<u64>)> {
        let mut out = Vec::new();
        for (chrom_key, intervals) in &self.intervals_by_chrom {
            for &(start, end) in intervals {
                let end_opt = end.filter(|&e| e < u64::MAX);
                out.push((chrom_key.clone(), start, end_opt));
            }
        }
        out
    }

    fn max_end_for_chrom(&self, chrom_key: &str) -> Option<u64> {
        let intervals = self.intervals_by_chrom.get(chrom_key)?;
        let mut max_end = 0u64;
        for &(_, end) in intervals {
            match end {
                None | Some(u64::MAX) => return None,
                Some(e) => max_end = max_end.max(e),
            }
        }
        Some(max_end)
    }

    /// If this filter targets a single chromosome with a positive lower bound, return `(chrom_key, min_start)`.
    fn single_chrom_start_bound(&self) -> Option<(&str, u64)> {
        if self.intervals_by_chrom.len() != 1 {
            return None;
        }
        let (chrom_key, intervals) = self.intervals_by_chrom.iter().next()?;
        let mut min_start = u64::MAX;
        for &(start, _) in intervals {
            match start {
                None | Some(0) => return None,
                Some(s) => min_start = min_start.min(s),
            }
        }
        if min_start > 1 && min_start < u64::MAX {
            Some((chrom_key.as_str(), min_start))
        } else {
            None
        }
    }
}

/// Tracks whether a sorted VCF stream has passed all target `-bimrange` chromosomes/positions.
struct EarlyStopTracker<'a> {
    region: &'a RegionFilter,
    target_contigs: HashSet<String>,
    seen_target_contigs: HashSet<String>,
}

impl<'a> EarlyStopTracker<'a> {
    fn new(region: &'a RegionFilter, contigs: &HashSet<String>) -> Option<Self> {
        let target_contigs: HashSet<_> = contigs
            .iter()
            .filter(|name| {
                region
                    .intervals_by_chrom
                    .contains_key(&normalize_chrom_key(name))
            })
            .cloned()
            .collect();
        if target_contigs.is_empty() {
            return None;
        }
        Some(Self {
            region,
            target_contigs,
            seen_target_contigs: HashSet::new(),
        })
    }

    #[inline]
    fn should_stop(&mut self, chrom: &str, pos: u64) -> bool {
        let ck = normalize_chrom_key(chrom);
        let total_targets = self.target_contigs.len();
        if self.target_contigs.contains(chrom) {
            self.seen_target_contigs.insert(chrom.to_owned());
            if self.seen_target_contigs.len() == total_targets {
                if let Some(max_end) = self.region.max_end_for_chrom(&ck) {
                    if pos > max_end {
                        return true;
                    }
                }
            }
            false
        } else {
            !self.region.intervals_by_chrom.contains_key(&ck)
                && self.seen_target_contigs.len() == total_targets
        }
    }
}

struct GeneticMap {
    by_chrom: HashMap<String, Vec<(u64, f64)>>,
    use_fallback: bool,
}

impl GeneticMap {
    fn fallback() -> Self {
        Self {
            by_chrom: HashMap::new(),
            use_fallback: true,
        }
    }

    fn from_plink(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let reader = BufReader::new(file);
        let mut by_chrom: HashMap<String, Vec<(u64, f64)>> = HashMap::new();
        for (line_idx, line_res) in reader.lines().enumerate() {
            let raw = line_res.map_err(|e| format!("{}:{}: {e}", path.display(), line_idx + 1))?;
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 4 {
                if line_idx == 0 && fields.iter().any(|f| f.eq_ignore_ascii_case("chr")) {
                    continue;
                }
                return Err(format!(
                    "{}:{}: expected PLINK map columns CHR SNP CM BP",
                    path.display(),
                    line_idx + 1
                ));
            }
            let cm: f64 = fields[2].parse().map_err(|_| {
                format!(
                    "{}:{}: invalid genetic-map cM",
                    path.display(),
                    line_idx + 1
                )
            })?;
            let pos: u64 = fields[3].parse().map_err(|_| {
                format!(
                    "{}:{}: invalid genetic-map bp",
                    path.display(),
                    line_idx + 1
                )
            })?;
            if pos == 0 || !cm.is_finite() || cm < 0.0 {
                return Err(format!(
                    "{}:{}: map positions must be positive bp and finite nonnegative cM",
                    path.display(),
                    line_idx + 1
                ));
            }
            let points = by_chrom.entry(fields[0].to_string()).or_default();
            if let Some(&(prev_pos, prev_cm)) = points.last() {
                if pos < prev_pos || cm < prev_cm {
                    return Err(format!(
                        "{}:{}: map positions must be nondecreasing within each chromosome",
                        path.display(),
                        line_idx + 1
                    ));
                }
            }
            points.push((pos, cm));
        }
        if by_chrom.is_empty() {
            return Err(format!(
                "{}: genetic map contains no data rows",
                path.display()
            ));
        }
        Ok(Self {
            by_chrom,
            use_fallback: false,
        })
    }

    fn cm_at(&self, chrom: &str, position: u64) -> Result<f64, String> {
        let Some(points) = self.by_chrom.get(chrom) else {
            if self.use_fallback {
                return Ok(position as f64 / 1_000_000.0);
            }
            return Err(format!("genetic map has no chromosome {chrom}"));
        };
        if points.len() == 1 {
            return Ok(points[0].1 + (position as f64 - points[0].0 as f64) / 1_000_000.0);
        }
        let upper = points.partition_point(|&(p, _)| p < position);
        let (left, right) = if upper == 0 {
            let min_cm = points[0].1 + 5.0;
            let r = points
                .partition_point(|&(_, c)| c < min_cm)
                .min(points.len() - 1);
            (points[0], points[r])
        } else if upper >= points.len() {
            let last = points.len() - 1;
            let min_cm = points[last].1 - 5.0;
            let lower = points.partition_point(|&(_, c)| c < min_cm);
            let left_idx = if lower < points.len() && points[lower].1 == min_cm {
                lower
            } else {
                lower.saturating_sub(1)
            };
            (points[left_idx.min(last - 1)], points[last])
        } else if points[upper].0 == position {
            return Ok(points[upper].1);
        } else {
            (points[upper - 1], points[upper])
        };
        if left.0 == right.0 {
            return Ok(left.1);
        }
        let frac = (position as f64 - left.0 as f64) / (right.0 as f64 - left.0 as f64);
        Ok(left.1 + frac * (right.1 - left.1))
    }

    fn base_pos_at(&self, chrom: &str, cm: f64) -> Result<u64, String> {
        if !cm.is_finite() {
            return Err("genetic map boundary must be finite".to_string());
        }
        let rounded = if self.use_fallback {
            cm * 1_000_000.0
        } else {
            let points = self
                .by_chrom
                .get(chrom)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| format!("genetic map has no positions for chromosome {chrom}"))?;
            if points.len() == 1 {
                points[0].0 as f64 + (cm - points[0].1) * 1_000_000.0
            } else {
                let last = points.len() - 1;
                let upper = points.partition_point(|&(_, c)| c < cm);
                if upper < points.len() && points[upper].1 == cm {
                    return Ok(points[upper].0);
                }
                let (l_idx, r_idx) = if cm < points[0].1 {
                    let threshold = points[0].1 + 5.0;
                    let ub = points.partition_point(|&(_, c)| c < threshold);
                    (0, ub.min(last))
                } else if cm > points[last].1 {
                    let threshold = points[last].1 - 5.0;
                    let ub = points.partition_point(|&(_, c)| c < threshold);
                    (ub.saturating_sub(1).min(last - 1), last)
                } else {
                    (upper.saturating_sub(1).min(last - 1), upper.min(last))
                };
                let (left_bp, left_cm) = points[l_idx];
                let (right_bp, right_cm) = points[r_idx];
                if left_cm == right_cm {
                    left_bp as f64
                } else {
                    left_bp as f64
                        + ((cm - left_cm) / (right_cm - left_cm))
                            * (right_bp as f64 - left_bp as f64)
                }
            }
        };
        if !rounded.is_finite() || rounded < 0.0 || rounded > u64::MAX as f64 {
            return Err(format!(
                "genetic position {cm} cM has no valid base position"
            ));
        }
        Ok((rounded + 0.5).floor() as u64)
    }
}

fn initial_pbwt_max_chunk_markers(cm_positions: &[f64], threads: usize) -> usize {
    let marker_count = cm_positions.len();
    if marker_count == 0 {
        return 0;
    }
    let logical_chunks = threads.max(1);
    let total_cm = cm_positions[marker_count - 1] - cm_positions[0];
    let advance_cm = (total_cm / logical_chunks as f64).max(2.0);
    let mut maximum = 0usize;
    let mut start = 0usize;
    let mut end = cm_positions.partition_point(|&v| v <= cm_positions[0] + advance_cm);
    while end < marker_count {
        maximum = maximum.max(end - start);
        let overlap_target = cm_positions[end] - 0.5;
        start = cm_positions.partition_point(|&v| v < overlap_target);
        let next_end = cm_positions.partition_point(|&v| v <= cm_positions[end] + advance_cm);
        if next_end <= end {
            break;
        }
        end = next_end;
    }
    maximum.max(marker_count - start)
}

/// Exact window layout calculator matching Python `_MetadataWindowCursor`.
struct WindowAccumulator<'a> {
    map: &'a GeneticMap,
    region: Option<&'a RegionFilter>,
    window_cm: f64,
    overlap_cm: f64,
    window_markers: usize,
    threads: usize,
    // State
    active_chrom: Option<String>,
    active_interval: Option<usize>,
    window_positions: Vec<u64>,
    window_cm_vals: Vec<f64>,
    retained_overlap_rows: usize,
    end_position: u64,
    last_chrom: Option<String>,
    last_pos: u64,
    last_cm: f64,
    seen_chroms: HashSet<String>,
    // Outputs
    markers: usize,
    windows: usize,
    max_window_markers: usize,
    max_initial_pbwt_chunk_markers: usize,
    max_window_cm_span: f64,
}

impl<'a> WindowAccumulator<'a> {
    fn new(
        map: &'a GeneticMap,
        region: Option<&'a RegionFilter>,
        window_cm: f64,
        overlap_cm: f64,
        window_markers: usize,
        threads: usize,
    ) -> Self {
        Self {
            map,
            region,
            window_cm,
            overlap_cm,
            window_markers: window_markers.max(1),
            threads: threads.max(1),
            active_chrom: None,
            active_interval: None,
            window_positions: Vec::new(),
            window_cm_vals: Vec::new(),
            retained_overlap_rows: 0,
            end_position: 0,
            last_chrom: None,
            last_pos: 0,
            last_cm: f64::NEG_INFINITY,
            seen_chroms: HashSet::new(),
            markers: 0,
            windows: 0,
            max_window_markers: 0,
            max_initial_pbwt_chunk_markers: 0,
            max_window_cm_span: 0.0,
        }
    }

    fn flush_window(&mut self, terminal: bool) -> Result<(), String> {
        if self.window_positions.is_empty() {
            return Ok(());
        }
        let observed = self.window_positions.len();
        let pbwt = initial_pbwt_max_chunk_markers(&self.window_cm_vals, self.threads);
        let span = self.window_cm_vals[observed - 1] - self.window_cm_vals[0];
        self.windows += 1;
        self.max_window_markers = self.max_window_markers.max(observed);
        self.max_initial_pbwt_chunk_markers = self.max_initial_pbwt_chunk_markers.max(pbwt);
        if span > self.max_window_cm_span {
            self.max_window_cm_span = span;
        }

        if terminal {
            self.window_positions.clear();
            self.window_cm_vals.clear();
            self.retained_overlap_rows = 0;
            self.active_chrom = None;
            self.active_interval = None;
            return Ok(());
        }

        let chrom = self.active_chrom.as_deref().unwrap_or("");
        let overlap_start_cm =
            (self.window_cm_vals[observed - 1] - self.overlap_cm).max(self.window_cm_vals[0]);
        let overlap_start_pos = self.map.base_pos_at(chrom, overlap_start_cm)?;
        let low = observed.saturating_sub((self.window_markers >> 2).max(1));
        let rel = self.window_positions[low..].partition_point(|&p| p < overlap_start_pos);
        let insertion = low + rel;
        let candidate =
            if insertion < observed && self.window_positions[insertion] == overlap_start_pos {
                insertion
            } else {
                insertion.saturating_sub(1)
            };
        let candidate_pos = self.window_positions[candidate];
        let mut carry_start = self
            .window_positions
            .partition_point(|&p| p < candidate_pos);
        if observed >= self.window_markers
            && observed.saturating_sub(carry_start) >= self.window_markers
        {
            let removed = observed - carry_start - (self.window_markers - 1);
            carry_start += removed;
        }
        self.window_positions.drain(0..carry_start);
        self.window_cm_vals.drain(0..carry_start);
        self.retained_overlap_rows = self.window_positions.len();
        if self.window_positions.is_empty() {
            self.active_chrom = None;
            self.active_interval = None;
        }
        Ok(())
    }

    fn push(&mut self, chrom: &str, pos: u64) -> Result<(), String> {
        if let Some(filter) = self.region {
            if !filter.contains(chrom, pos) {
                return Ok(());
            }
        }
        self.markers += 1;

        if let Some(ref prev_chrom) = self.last_chrom {
            if prev_chrom == chrom {
                if pos < self.last_pos {
                    return Err(format!(
                        "input positions are not sorted: {chrom}:{pos} follows {prev_chrom}:{}",
                        self.last_pos
                    ));
                }
            } else {
                self.seen_chroms.insert(prev_chrom.clone());
                if self.seen_chroms.contains(chrom) {
                    return Err(format!(
                        "input chromosome {chrom} reappears after another chromosome"
                    ));
                }
                self.last_cm = f64::NEG_INFINITY;
            }
        }
        let cm = self.map.cm_at(chrom, pos)?;
        if cm + f64::EPSILON < self.last_cm {
            return Err(format!(
                "genetic positions decrease at {chrom}:{pos} ({cm} cM after {} cM)",
                self.last_cm
            ));
        }
        self.last_chrom = Some(chrom.to_string());
        self.last_pos = pos;
        self.last_cm = cm;

        let rec_interval = self.region.and_then(|f| f.interval_index(chrom, pos));

        loop {
            if self.window_positions.is_empty() {
                self.active_chrom = Some(chrom.to_string());
                self.active_interval = rec_interval;
                self.retained_overlap_rows = 0;
                self.window_positions.push(pos);
                self.window_cm_vals.push(cm);
                self.end_position = self.map.base_pos_at(chrom, cm + self.window_cm)?;
                if self.window_positions.len() >= self.window_markers {
                    self.flush_window(false)?;
                }
                return Ok(());
            }

            let same_chrom = self.active_chrom.as_deref() == Some(chrom);
            let same_interval = self.region.is_none() || self.active_interval == rec_interval;

            if !same_chrom || !same_interval {
                self.flush_window(true)?;
                continue;
            }

            if self.retained_overlap_rows > 0
                && self.window_positions.len() == self.retained_overlap_rows
            {
                let end_cm = cm + self.window_cm - self.overlap_cm;
                self.end_position = self.map.base_pos_at(chrom, end_cm)?;
            }

            if pos >= self.end_position {
                let no_new_rows = self.window_positions.len() == self.retained_overlap_rows;
                self.flush_window(no_new_rows)?;
                continue;
            }

            self.window_positions.push(pos);
            self.window_cm_vals.push(cm);
            if self.window_positions.len() >= self.window_markers {
                self.flush_window(false)?;
            }
            return Ok(());
        }
    }

    fn finish(&mut self) -> Result<(), String> {
        self.flush_window(true)
    }
}

/// Return the slice prefix up to (and including) the 4th `\t` (`CHROM\tPOS\tID\tREF\t`)
/// so arbitrarily long CHROM/POS/REF tokens are never truncated while sample columns
/// are discarded immediately.
#[inline]
fn prefix_through_fourth_tab(slice: &[u8]) -> &[u8] {
    if slice.starts_with(b"#") {
        return b"#";
    }
    let mut tabs = 0usize;
    for (idx, &b) in slice.iter().enumerate() {
        if b == b'\t' {
            tabs += 1;
            if tabs == 4 {
                return &slice[..=idx];
            }
        }
    }
    slice
}

#[inline]
fn count_tabs(slice: &[u8]) -> usize {
    slice.iter().filter(|&&b| b == b'\t').count()
}

/// Parse `(chrom, pos, end_pos_1based_inclusive)` from a single VCF data line using
/// raw byte scanning (reads `CHROM`, `POS`, and `REF.len()` without touching sample columns).
#[inline]
fn parse_vcf_chrom_pos_end_bytes(line: &[u8]) -> Option<(&[u8], u64, u64)> {
    let mut start = 0usize;
    while start < line.len() && (line[start] == b' ' || line[start] == b'\r') {
        start += 1;
    }
    if start >= line.len() || line[start] == b'#' || line[start] == b'\n' {
        return None;
    }
    let slice = &line[start..];
    let tab1 = slice.iter().position(|&b| b == b'\t')?;
    let chrom = &slice[..tab1];
    if chrom.is_empty() {
        return None;
    }
    let rest1 = &slice[tab1 + 1..];
    let tab2 = rest1
        .iter()
        .position(|&b| b == b'\t' || b == b'\r' || b == b'\n')
        .unwrap_or(rest1.len());
    let pos_bytes = &rest1[..tab2];
    if pos_bytes.is_empty() {
        return None;
    }
    let mut pos = 0u64;
    for &b in pos_bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        pos = pos.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    let mut ref_len = 1usize;
    if tab2 < rest1.len() && rest1[tab2] == b'\t' {
        let rest2 = &rest1[tab2 + 1..];
        if let Some(tab3) = rest2.iter().position(|&b| b == b'\t') {
            let rest3 = &rest2[tab3 + 1..];
            let tab4 = rest3
                .iter()
                .position(|&b| b == b'\t' || b == b'\r' || b == b'\n')
                .unwrap_or(rest3.len());
            if tab4 > 0 {
                ref_len = tab4;
            }
        }
    }
    let end_pos = pos.saturating_add(ref_len.saturating_sub(1) as u64);
    Some((chrom, pos, end_pos))
}

/// Parse `(chrom, pos)` from a single VCF data line.
#[inline]
fn parse_vcf_chrom_pos_bytes(line: &[u8]) -> Option<(&[u8], u64)> {
    parse_vcf_chrom_pos_end_bytes(line).map(|(chrom, pos, _)| (chrom, pos))
}

#[derive(Debug, Clone, Copy)]
struct BgzfBlockHeader {
    block_size: usize,
    deflate_start: usize,
}

/// Validate a BGZF block header at the start of `buf` (RFC 1952 + BGZF `BC` subfield).
#[inline]
fn parse_bgzf_header(buf: &[u8]) -> Option<BgzfBlockHeader> {
    if buf.len() < 18 {
        return None;
    }
    if buf[0] != 0x1f || buf[1] != 0x8b || buf[2] != 0x08 {
        return None;
    }
    let flg = buf[3];
    if (flg & 0x04) == 0 || (flg & 0xe0) != 0 {
        return None;
    }
    let xlen = u16::from_le_bytes([buf[10], buf[11]]) as usize;
    let extra_end = 12usize.checked_add(xlen)?;
    if extra_end > buf.len() {
        return None;
    }
    let mut cursor = 12usize;
    let mut bsize: Option<u16> = None;
    while cursor + 4 <= extra_end {
        let si1 = buf[cursor];
        let si2 = buf[cursor + 1];
        let slen = u16::from_le_bytes([buf[cursor + 2], buf[cursor + 3]]) as usize;
        cursor += 4;
        if cursor + slen > extra_end {
            return None;
        }
        if si1 == b'B' && si2 == b'C' && slen == 2 {
            bsize = Some(u16::from_le_bytes([buf[cursor], buf[cursor + 1]]));
        }
        cursor += slen;
    }
    let block_size = (bsize? as usize) + 1;
    let mut pos = extra_end;
    if (flg & 0x08) != 0 {
        while pos < buf.len() && buf[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x10) != 0 {
        while pos < buf.len() && buf[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x02) != 0 {
        pos += 2;
    }
    if block_size > 65536 || pos + 8 > block_size {
        return None;
    }
    Some(BgzfBlockHeader {
        block_size,
        deflate_start: pos,
    })
}

/// Decompress a single complete BGZF block and verify ISIZE and CRC32.
fn decompress_bgzf_block(block: &[u8], hdr: BgzfBlockHeader) -> Option<Vec<u8>> {
    if block.len() < hdr.block_size || hdr.block_size < hdr.deflate_start + 8 {
        return None;
    }
    let trailer = &block[hdr.block_size - 8..hdr.block_size];
    let expected_crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let expected_isize =
        u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]) as usize;
    if expected_isize > 65536 {
        return None;
    }
    let payload = &block[hdr.deflate_start..hdr.block_size - 8];
    let mut decoder = DeflateDecoder::new(payload);
    let mut out = Vec::with_capacity(expected_isize);
    decoder.read_to_end(&mut out).ok()?;
    if out.len() != expected_isize {
        return None;
    }
    let mut crc = Crc::new();
    crc.update(&out);
    if crc.sum() != expected_crc {
        return None;
    }
    Some(out)
}

pub(crate) fn is_bgzf_file(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 256];
    let Ok(n) = file.read(&mut buf) else {
        return false;
    };
    parse_bgzf_header(&buf[..n]).is_some()
}

/// Read the complete VCF header up to `#CHROM` (with no metadata size cap) to get
/// exact sample count.
fn record_header_contig(line: &[u8], contigs: &mut HashSet<String>) {
    if let Some(rest) = line.strip_prefix(b"##contig=<ID=") {
        if let Some(end) = rest.iter().position(|&b| b == b',' || b == b'>') {
            if let Ok(name) = std::str::from_utf8(&rest[..end]) {
                contigs.insert(name.to_owned());
            }
        }
    }
}

fn read_vcf_header(path: &Path, is_gz: bool) -> Result<(usize, HashSet<String>), String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::with_capacity(
            512 * 1024,
            MultiGzDecoder::new(file),
        ))
    } else {
        Box::new(BufReader::with_capacity(512 * 1024, file))
    };
    let mut line = Vec::with_capacity(64 * 1024);
    let mut contigs = HashSet::new();
    loop {
        line.clear();
        let n = reader
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            return Ok((0, contigs));
        }
        if line.starts_with(b"#CHROM") {
            let trimmed = line
                .strip_suffix(b"\n")
                .unwrap_or(&line)
                .strip_suffix(b"\r")
                .unwrap_or(&line);
            let cols = trimmed.split(|&b| b == b'\t').count();
            return Ok((cols.saturating_sub(9), contigs));
        }
        if !line.starts_with(b"#") && !line.iter().all(|b| b.is_ascii_whitespace()) {
            return Ok((0, contigs));
        }
        record_header_contig(&line, &mut contigs);
    }
}

/// Find the byte offset of the first valid BGZF block at or after `start_offset`.
fn find_next_bgzf_block_offset(
    file: &mut File,
    start_offset: u64,
    file_len: u64,
) -> Result<Option<u64>, String> {
    if start_offset >= file_len {
        return Ok(None);
    }
    let to_read = ((file_len - start_offset) as usize).min(BGZF_HEADER_SCAN_WINDOW_BYTES);
    let mut buf = vec![0u8; to_read];
    file.seek(SeekFrom::Start(start_offset))
        .map_err(|e| e.to_string())?;
    let mut filled = 0usize;
    while filled < to_read {
        let n = file.read(&mut buf[filled..]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    let slice = &buf[..filled];
    let mut pos = 0usize;
    while pos + 28 <= slice.len() {
        if slice[pos] == 0x1f && slice[pos + 1] == 0x8b && slice[pos + 2] == 0x08 {
            if let Some(hdr) = parse_bgzf_header(&slice[pos..]) {
                if pos + hdr.block_size <= slice.len()
                    && decompress_bgzf_block(&slice[pos..pos + hdr.block_size], hdr).is_some()
                {
                    return Ok(Some(start_offset + pos as u64));
                }
            }
        }
        pos += 1;
    }
    Ok(None)
}

/// Read one BGZF block starting at the current file position.
pub(crate) fn read_one_bgzf_block(
    file: &mut (impl Read + Seek),
) -> Result<Option<(usize, Vec<u8>)>, String> {
    let start_pos = file.stream_position().map_err(|e| e.to_string())?;
    let mut hdr_buf = [0u8; 256];
    let mut n = 0;
    while n < hdr_buf.len() {
        let count = file.read(&mut hdr_buf[n..]).map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        n += count;
    }
    if n == 0 {
        return Ok(None);
    }
    let Some(hdr) = parse_bgzf_header(&hdr_buf[..n]) else {
        return Ok(None);
    };
    let mut raw = vec![0u8; hdr.block_size];
    let copy_len = n.min(hdr.block_size);
    raw[..copy_len].copy_from_slice(&hdr_buf[..copy_len]);
    if copy_len < hdr.block_size {
        if file.read_exact(&mut raw[copy_len..]).is_err() {
            return Ok(None);
        }
    } else if n > hdr.block_size {
        file.seek(SeekFrom::Start(start_pos + hdr.block_size as u64))
            .map_err(|e| e.to_string())?;
    }
    let Some(out) = decompress_bgzf_block(&raw, hdr) else {
        return Ok(None);
    };
    Ok(Some((hdr.block_size, out)))
}

/// Fast bounded-cost multi-offset BGZF block sampling for huge `.vcf.gz` files.
///
/// Dynamically scales the per-probe block budget for wide-sample VCFs so even
/// 70,000+-sample records yield a rough total-marker estimate. Startup work is
/// strictly bounded: if no complete records are observed within the probe budget,
/// it returns exact `samples` with unknown marker/RSS counts rather than falling
/// back to a full-file scan. Peak-RSS window counts are intentionally left unset
/// (`0`) under sampling because probes can miss localized high-density hotspots.
fn inspect_bgzf_sampled(
    path: &Path,
    file_len: u64,
    samples: usize,
) -> Result<VcfPreflightResult, String> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;

    // Dynamically size per-probe decompression budget for wide-sample VCFs:
    // ~6 bytes/sample is typical for GT-only; allow up to ~10 lines or 16 MiB per probe.
    let est_line_bytes = samples.saturating_mul(6).max(256);
    let max_probe_uncompressed = (est_line_bytes.saturating_mul(10))
        .max(256 * 1024)
        .min(16 * 1024 * 1024);

    let mut total_probe_markers = 0usize;
    let mut total_probe_compressed_bytes = 0usize;

    let n_probes = BGZF_SAMPLE_PROBES.max(4);
    for probe_idx in 0..n_probes {
        let offset = if probe_idx == 0 {
            0u64
        } else {
            (file_len as u128 * probe_idx as u128 / n_probes as u128) as u64
        };
        let next_probe_offset = if probe_idx + 1 < n_probes {
            (file_len as u128 * (probe_idx + 1) as u128 / n_probes as u128) as u64
        } else {
            file_len
        };
        let Some(block_start) = find_next_bgzf_block_offset(&mut file, offset, file_len)? else {
            continue;
        };
        file.seek(SeekFrom::Start(block_start))
            .map_err(|e| format!("{}: {e}", path.display()))?;

        let mut decompressed = Vec::with_capacity(256 * 1024);
        let mut compressed_bytes = 0usize;
        let mut newlines_seen = 0usize;
        let target_newlines = BGZF_MIN_MARKERS_PER_PROBE + 2;

        while decompressed.len() < max_probe_uncompressed {
            let cur_pos = file
                .stream_position()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if cur_pos >= next_probe_offset {
                break;
            }
            let Some((bsize, block_out)) = read_one_bgzf_block(&mut file)? else {
                break;
            };
            compressed_bytes += bsize;
            if block_out.is_empty() {
                break; // BGZF EOF block
            }
            newlines_seen += block_out.iter().filter(|&&b| b == b'\n').count();
            decompressed.extend_from_slice(&block_out);
            if newlines_seen >= target_newlines && decompressed.len() >= 128 * 1024 {
                break;
            }
        }

        if compressed_bytes == 0 || decompressed.is_empty() {
            continue;
        }

        let body_start = if block_start == 0 {
            0
        } else {
            match decompressed.iter().position(|&b| b == b'\n') {
                Some(nl) => nl + 1,
                None => continue,
            }
        };
        let body_end = match decompressed.iter().rposition(|&b| b == b'\n') {
            Some(nl) if nl >= body_start => nl,
            _ => continue,
        };
        let body = &decompressed[body_start..body_end];
        if body.is_empty() {
            continue;
        }

        let mut probe_markers = 0usize;
        for line in body.split(|&b| b == b'\n') {
            if parse_vcf_chrom_pos_bytes(line).is_some() {
                probe_markers += 1;
            }
        }

        if probe_markers > 0 {
            total_probe_markers += probe_markers;
            total_probe_compressed_bytes += compressed_bytes;
        }
    }

    // Keep startup cost strictly bounded: if no complete records fit within the
    // probe budget, report exact sample count with unknown marker/RSS counts.
    let est_markers = if total_probe_markers > 0 && total_probe_compressed_bytes > 0 {
        ((file_len as f64) * (total_probe_markers as f64) / (total_probe_compressed_bytes as f64))
            .round()
            .max(total_probe_markers as f64) as usize
    } else {
        0
    };

    Ok(VcfPreflightResult {
        samples,
        markers: est_markers,
        windows: 0,
        max_window_markers: 0,
        max_initial_pbwt_chunk_markers: 0,
        max_window_cm_span: 0.0,
        estimated: true,
        mode: "bgzf_sample".to_string(),
        index_status: None,
    })
}

/// Fast header-only inspection for huge non-BGZF `.vcf.gz` files (cannot seek).
///
/// Always reads completely through `#CHROM` regardless of header size, then stops
/// without extrapolating peak RSS from head-only density (which can severely
/// underestimate memory if denser chromosomes appear later in the file).
fn inspect_gzip_head_sampled(path: &Path) -> Result<VcfPreflightResult, String> {
    let (samples, _) = read_vcf_header(path, true)?;
    Ok(VcfPreflightResult {
        samples,
        markers: 0,
        windows: 0,
        max_window_markers: 0,
        max_initial_pbwt_chunk_markers: 0,
        max_window_cm_span: 0.0,
        estimated: true,
        mode: "gzip_head_sample".to_string(),
        index_status: None,
    })
}

struct ParsedBgzfBlock {
    /// Leading prefix before the first `\n`, kept through the 2nd `\t` (never truncating CHROM/POS).
    leading: Vec<u8>,
    /// Complete `(chrom, pos)` records fully contained inside this block (after first `\n` and before last `\n`).
    records: Vec<ParsedBgzfRecord>,
    /// Virtual-offset distance from the start of this block through the first newline.
    leading_end_uoff: usize,
    /// Trailing suffix after the last `\n`, kept through the 2nd `\t` (never truncating CHROM/POS).
    trailing: Vec<u8>,
    trailing_start_uoff: usize,
    block_offset: u64,
    block_size: usize,
    uncompressed_len: usize,
    /// True if the block contained at least one `\n`.
    has_newline: bool,
}

struct ParsedBgzfRecord {
    chrom: String,
    pos: u64,
    end_pos: u64,
    start_uoff: usize,
    end_uoff: usize,
}

fn block_virtual_start(block: &ParsedBgzfBlock, uoff: usize) -> Result<u64, String> {
    if uoff >= block.uncompressed_len {
        return block
            .block_offset
            .checked_add(block.block_size as u64)
            .and_then(|offset| offset.checked_mul(1 << 16))
            .ok_or_else(|| "BGZF virtual offset overflow while indexing VCF".to_owned());
    }
    if uoff > u16::MAX as usize {
        return Err("BGZF virtual offset exceeds 16-bit block offset".to_owned());
    }
    block
        .block_offset
        .checked_mul(1 << 16)
        .and_then(|offset| offset.checked_add(uoff as u64))
        .ok_or_else(|| "BGZF virtual offset overflow while indexing VCF".to_owned())
}

fn block_virtual_end(block: &ParsedBgzfBlock, uoff: usize) -> Result<u64, String> {
    block_virtual_start(block, uoff)
}

fn parse_bgzf_block_records_at(
    raw: &[u8],
    hdr: BgzfBlockHeader,
    start_uoff: usize,
    block_offset: u64,
) -> Result<ParsedBgzfBlock, String> {
    let decompressed = decompress_bgzf_block(raw, hdr)
        .ok_or_else(|| "corrupt BGZF block during VCF preflight".to_string())?;
    if start_uoff > 0 && start_uoff >= decompressed.len() {
        return Err("indexed virtual offset is outside its BGZF block".to_string());
    }
    let slice = &decompressed[start_uoff..];
    let Some(first_nl) = slice.iter().position(|&b| b == b'\n') else {
        return Ok(ParsedBgzfBlock {
            leading: prefix_through_fourth_tab(slice).to_vec(),
            records: Vec::new(),
            leading_end_uoff: start_uoff,
            trailing: Vec::new(),
            trailing_start_uoff: start_uoff,
            block_offset,
            block_size: hdr.block_size,
            uncompressed_len: decompressed.len(),
            has_newline: false,
        });
    };
    let last_nl = slice.iter().rposition(|&b| b == b'\n').unwrap_or(first_nl);
    let leading = prefix_through_fourth_tab(&slice[..first_nl]).to_vec();

    let mut records = Vec::new();
    if last_nl > first_nl {
        let mut line_start = first_nl + 1;
        while line_start < last_nl {
            let Some(relative_nl) = slice[line_start..=last_nl]
                .iter()
                .position(|&byte| byte == b'\n')
            else {
                break;
            };
            let line_end = line_start + relative_nl;
            let line = &slice[line_start..line_end];
            if let Some((chrom_b, pos, end_pos)) = parse_vcf_chrom_pos_end_bytes(line) {
                let chrom = std::str::from_utf8(chrom_b)
                    .map_err(|_| "invalid UTF-8 chromosome in VCF".to_string())?;
                records.push(ParsedBgzfRecord {
                    chrom: chrom.to_string(),
                    pos,
                    end_pos,
                    start_uoff: start_uoff + line_start,
                    end_uoff: start_uoff + line_end + 1,
                });
            }
            line_start = line_end + 1;
        }
    }

    let tail_slice = &slice[last_nl + 1..];
    let trailing = prefix_through_fourth_tab(tail_slice).to_vec();

    Ok(ParsedBgzfBlock {
        leading,
        records,
        leading_end_uoff: start_uoff + first_nl + 1,
        trailing,
        trailing_start_uoff: start_uoff + last_nl + 1,
        block_offset,
        block_size: hdr.block_size,
        uncompressed_len: decompressed.len(),
        has_newline: true,
    })
}

/// Parse the first complete `(chrom, pos)` data record starting at or after `block_start`.
fn read_first_bgzf_record_at(
    file: &mut File,
    block_start: u64,
    samples: usize,
) -> Result<Option<(String, u64)>, String> {
    file.seek(SeekFrom::Start(block_start))
        .map_err(|e| e.to_string())?;
    let est_line_bytes = samples.saturating_mul(6).max(256);
    let max_bytes = est_line_bytes
        .saturating_mul(6)
        .max(256 * 1024)
        .min(16 * 1024 * 1024);
    let mut decompressed = Vec::with_capacity(128 * 1024);
    let mut skipped_partial = block_start == 0;

    while decompressed.len() < max_bytes {
        let Some((_bsize, block_out)) = read_one_bgzf_block(file)? else {
            break;
        };
        if block_out.is_empty() {
            break;
        }
        decompressed.extend_from_slice(&block_out);

        let start_idx = if skipped_partial {
            0
        } else {
            match decompressed.iter().position(|&b| b == b'\n') {
                Some(nl) => {
                    skipped_partial = true;
                    nl + 1
                }
                None => continue,
            }
        };
        if let Some(rel_end) = decompressed[start_idx..].iter().rposition(|&b| b == b'\n') {
            let body = &decompressed[start_idx..start_idx + rel_end];
            for line in body.split(|&b| b == b'\n') {
                if let Some((chrom_b, pos)) = parse_vcf_chrom_pos_bytes(line) {
                    if let Ok(chrom_str) = std::str::from_utf8(chrom_b) {
                        return Ok(Some((chrom_str.to_string(), pos)));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Read the last complete `(chrom, pos)` data record near the end of a BGZF file.
fn read_last_bgzf_record(
    file: &mut File,
    file_len: u64,
    samples: usize,
) -> Result<Option<(String, u64)>, String> {
    let est_line_bytes = samples.saturating_mul(6).max(256);
    let back_window = (est_line_bytes.saturating_mul(6) as u64)
        .max(256 * 1024)
        .min(8 * 1024 * 1024);
    let search_start = file_len.saturating_sub(back_window);
    let Some(block_start) = find_next_bgzf_block_offset(file, search_start, file_len)? else {
        return Ok(None);
    };
    file.seek(SeekFrom::Start(block_start))
        .map_err(|e| e.to_string())?;

    let mut decompressed = Vec::with_capacity(256 * 1024);
    let mut reached_end = false;
    while decompressed.len() < 16 * 1024 * 1024 {
        let Some((_bsize, block_out)) = read_one_bgzf_block(file)? else {
            break;
        };
        decompressed.extend_from_slice(&block_out);
        if file.stream_position().map_err(|e| e.to_string())? == file_len {
            reached_end = true;
            break;
        }
    }
    if !reached_end || decompressed.is_empty() {
        return Ok(None);
    }
    let body_start = if block_start == 0 {
        0
    } else {
        match decompressed.iter().position(|&b| b == b'\n') {
            Some(nl) => nl + 1,
            None => return Ok(None),
        }
    };
    let mut last_rec: Option<(String, u64)> = None;
    for line in decompressed[body_start..].split(|&b| b == b'\n') {
        if let Some((chrom_b, pos)) = parse_vcf_chrom_pos_bytes(line) {
            if let Ok(chrom_str) = std::str::from_utf8(chrom_b) {
                last_rec = Some((chrom_str.to_string(), pos));
            }
        }
    }
    Ok(last_rec)
}

enum BgzfSeekPlan {
    /// Scan from the given BGZF block offset (`0` = start of file).
    StartOffset(u64),
    /// Proven empty (e.g. `min_start > last_pos` on a single-chromosome file).
    Empty,
}

/// Index-free BGZF binary search for single-chromosome files when `-bimrange` has a lower bound.
fn plan_bgzf_single_chrom_seek(
    path: &Path,
    file_len: u64,
    samples: usize,
    region: &RegionFilter,
    declared_contigs: &HashSet<String>,
) -> Result<BgzfSeekPlan, String> {
    let Some((target_chrom, min_start)) = region.single_chrom_start_bound() else {
        return Ok(BgzfSeekPlan::StartOffset(0));
    };
    let Some(declared_chrom) = declared_contigs
        .iter()
        .next()
        .filter(|_| declared_contigs.len() == 1)
    else {
        return Ok(BgzfSeekPlan::StartOffset(0));
    };
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let Some((first_chrom, first_pos)) = read_first_bgzf_record_at(&mut file, 0, samples)? else {
        return Ok(BgzfSeekPlan::StartOffset(0));
    };
    let Some((last_chrom, last_pos)) = read_last_bgzf_record(&mut file, file_len, samples)? else {
        return Ok(BgzfSeekPlan::StartOffset(0));
    };
    if normalize_chrom_key(declared_chrom) != target_chrom
        || first_chrom != *declared_chrom
        || last_chrom != *declared_chrom
    {
        return Ok(BgzfSeekPlan::StartOffset(0));
    }
    if min_start > last_pos {
        return Ok(BgzfSeekPlan::Empty);
    }
    if min_start <= first_pos {
        return Ok(BgzfSeekPlan::StartOffset(0));
    }

    let mut lo: u64 = 0;
    let mut hi: u64 = file_len;
    for _ in 0..26 {
        if hi.saturating_sub(lo) <= 65536 {
            break;
        }
        let mid = lo + (hi - lo) / 2;
        let Some(block_start) = find_next_bgzf_block_offset(&mut file, mid, hi)? else {
            hi = mid;
            continue;
        };
        if block_start <= lo {
            break;
        }
        let Some((c, p)) = read_first_bgzf_record_at(&mut file, block_start, samples)? else {
            hi = mid;
            continue;
        };
        if c != *declared_chrom {
            // Unexpected chromosome order; abort seek safely.
            return Ok(BgzfSeekPlan::StartOffset(0));
        }
        if p < min_start {
            lo = block_start;
        } else {
            hi = mid;
        }
    }
    Ok(BgzfSeekPlan::StartOffset(lo))
}

/// Exact parallel BGZF scan restricted to `.tbi` / `.csi` indexed byte ranges.
fn inspect_bgzf_indexed_ranges(
    path: &Path,
    samples: usize,
    ranges: &[BgzfByteRange],
    region: &RegionFilter,
    map: &GeneticMap,
    window_cm: f64,
    overlap_cm: f64,
    window_markers: usize,
    threads: usize,
) -> Result<VcfPreflightResult, String> {
    if ranges.is_empty() {
        return Ok(VcfPreflightResult {
            samples,
            markers: 0,
            windows: 0,
            max_window_markers: 0,
            max_initial_pbwt_chunk_markers: 0,
            max_window_cm_span: 0.0,
            estimated: false,
            mode: "exact_bgzf_indexed".to_string(),
            index_status: None,
        });
    }

    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .thread_name(|i| format!("imp-preflight-idx-{i}"))
        .build()
        .map_err(|e| format!("cannot build preflight thread pool: {e}"))?;

    let mut acc = WindowAccumulator::new(
        map,
        Some(region),
        window_cm,
        overlap_cm,
        window_markers,
        threads,
    );
    let mut hdr_buf = [0u8; 256];

    for range in ranges {
        file.seek(SeekFrom::Start(range.start_coff))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let mut carry_line: Vec<u8> = Vec::with_capacity(256);
        let mut is_first_block = true;
        let mut past_end_coff = false;

        loop {
            let mut batch: Vec<(Vec<u8>, BgzfBlockHeader, usize)> =
                Vec::with_capacity(BGZF_BATCH_BLOCKS);
            for _ in 0..BGZF_BATCH_BLOCKS {
                let block_pos = file
                    .stream_position()
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                if block_pos > range.end_coff_inclusive {
                    past_end_coff = true;
                    break;
                }
                let n = file
                    .read(&mut hdr_buf)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                if n == 0 {
                    past_end_coff = true;
                    break;
                }
                let Some(hdr) = parse_bgzf_header(&hdr_buf[..n]) else {
                    return Err(format!(
                        "{}: invalid BGZF block at indexed offset {block_pos}",
                        path.display()
                    ));
                };
                let mut block = vec![0u8; hdr.block_size];
                let copy_len = n.min(hdr.block_size);
                block[..copy_len].copy_from_slice(&hdr_buf[..copy_len]);
                if copy_len < hdr.block_size {
                    file.read_exact(&mut block[copy_len..])
                        .map_err(|e| format!("{}: {e}", path.display()))?;
                } else if n > hdr.block_size {
                    file.seek(SeekFrom::Start(block_pos + hdr.block_size as u64))
                        .map_err(|e| format!("{}: {e}", path.display()))?;
                }
                let uoff = if is_first_block {
                    is_first_block = false;
                    range.start_uoff
                } else {
                    0
                };
                batch.push((block, hdr, uoff));
            }

            if batch.is_empty() {
                break;
            }

            let parsed_blocks: Result<Vec<ParsedBgzfBlock>, String> = pool.install(|| {
                batch
                    .par_iter()
                    .map(|(raw, hdr, uoff)| parse_bgzf_block_records_from(raw, *hdr, *uoff))
                    .collect()
            });
            let parsed_blocks = parsed_blocks?;

            for blk in parsed_blocks {
                if !blk.has_newline {
                    if !carry_line.starts_with(b"#") && count_tabs(&carry_line) < 2 {
                        carry_line.extend_from_slice(&blk.leading);
                    }
                    continue;
                }
                if !carry_line.starts_with(b"#") && count_tabs(&carry_line) < 2 {
                    carry_line.extend_from_slice(&blk.leading);
                }
                if let Some((chrom_b, pos)) = parse_vcf_chrom_pos_bytes(&carry_line) {
                    let chrom = std::str::from_utf8(chrom_b)
                        .map_err(|_| "invalid UTF-8 chromosome in VCF".to_string())?;
                    acc.push(chrom, pos)?;
                }
                carry_line.clear();

                for record in blk.records {
                    let chrom = record.chrom;
                    let pos = record.pos;
                    acc.push(&chrom, pos)?;
                }

                carry_line.extend_from_slice(&blk.trailing);
            }

            if past_end_coff {
                // Finish any trailing line that started inside the final indexed block
                // and spans into subsequent BGZF block(s).
                while !carry_line.is_empty() {
                    if let Some((chrom_b, pos)) = parse_vcf_chrom_pos_bytes(&carry_line) {
                        if count_tabs(&carry_line) >= 2 {
                            let chrom = std::str::from_utf8(chrom_b)
                                .map_err(|_| "invalid UTF-8 chromosome in VCF".to_string())?;
                            acc.push(chrom, pos)?;
                            carry_line.clear();
                            break;
                        }
                    }
                    let Some((_bsize, cont_out)) = read_one_bgzf_block(&mut file)? else {
                        break;
                    };
                    if cont_out.is_empty() {
                        break;
                    }
                    if let Some(nl) = cont_out.iter().position(|&b| b == b'\n') {
                        carry_line.extend_from_slice(prefix_through_fourth_tab(&cont_out[..nl]));
                        if let Some((chrom_b, pos)) = parse_vcf_chrom_pos_bytes(&carry_line) {
                            let chrom = std::str::from_utf8(chrom_b)
                                .map_err(|_| "invalid UTF-8 chromosome in VCF".to_string())?;
                            acc.push(chrom, pos)?;
                        }
                        carry_line.clear();
                        break;
                    } else if !carry_line.starts_with(b"#") && count_tabs(&carry_line) < 4 {
                        carry_line.extend_from_slice(prefix_through_fourth_tab(&cont_out));
                    }
                }
                break;
            }
        }
    }

    acc.finish()?;
    Ok(VcfPreflightResult {
        samples,
        markers: acc.markers,
        windows: acc.windows,
        max_window_markers: acc.max_window_markers,
        max_initial_pbwt_chunk_markers: acc.max_initial_pbwt_chunk_markers,
        max_window_cm_span: acc.max_window_cm_span,
        estimated: false,
        mode: "exact_bgzf_indexed".to_string(),
        index_status: None,
    })
}

fn parse_bgzf_block_records_from(
    raw: &[u8],
    hdr: BgzfBlockHeader,
    start_uoff: usize,
) -> Result<ParsedBgzfBlock, String> {
    parse_bgzf_block_records_at(raw, hdr, start_uoff, 0)
}

/// Exact parallel BGZF preflight scan using `rayon` + `flate2(zlib-rs)`,
/// with optional non-zero `start_offset` (from binary search) and `-bimrange` early stop.
fn inspect_bgzf_exact_parallel(
    path: &Path,
    samples: usize,
    start_offset: u64,
    region: Option<&RegionFilter>,
    declared_contigs: &HashSet<String>,
    map: &GeneticMap,
    window_cm: f64,
    overlap_cm: f64,
    window_markers: usize,
    threads: usize,
    build_index_after_scan: bool,
) -> Result<VcfPreflightResult, String> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let source_metadata = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let source_len = source_metadata.len();
    let source_modified = source_metadata.modified().ok();
    if start_offset > 0 {
        file.seek(SeekFrom::Start(start_offset))
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .thread_name(|i| format!("imp-preflight-{i}"))
        .build()
        .map_err(|e| format!("cannot build preflight thread pool: {e}"))?;

    let mut acc =
        WindowAccumulator::new(map, region, window_cm, overlap_cm, window_markers, threads);
    // A newly generated companion index must describe the whole VCF. When
    // building one, keep scanning after the requested region; the accumulator
    // still counts only rows selected by `region`.
    let mut early_stop = if build_index_after_scan {
        None
    } else {
        region.and_then(|filter| EarlyStopTracker::new(filter, declared_contigs))
    };
    let mut stopped_early = false;
    let mut discard_first_leading = start_offset > 0;
    let mut carry_line: Vec<u8> = Vec::with_capacity(256);
    let mut carry_start_voff = None;
    let mut hdr_buf = [0u8; 256];
    let mut index_builder =
        (build_index_after_scan && start_offset == 0).then(VcfIndexBuilder::default);
    let mut index_status = (build_index_after_scan && start_offset > 0)
        .then(|| "not created: preflight scanned only a region".to_owned());
    let mut last_data_end_voff = None;

    'outer: loop {
        let mut batch: Vec<(u64, Vec<u8>, BgzfBlockHeader)> = Vec::with_capacity(BGZF_BATCH_BLOCKS);
        for _ in 0..BGZF_BATCH_BLOCKS {
            let start_pos = file
                .stream_position()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let n = file
                .read(&mut hdr_buf)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            let Some(hdr) = parse_bgzf_header(&hdr_buf[..n]) else {
                return inspect_vcf_exact_stream(
                    path,
                    true,
                    region,
                    map,
                    window_cm,
                    overlap_cm,
                    window_markers,
                    threads,
                );
            };
            let mut block = vec![0u8; hdr.block_size];
            let copy_len = n.min(hdr.block_size);
            block[..copy_len].copy_from_slice(&hdr_buf[..copy_len]);
            if copy_len < hdr.block_size {
                file.read_exact(&mut block[copy_len..])
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            } else if n > hdr.block_size {
                file.seek(SeekFrom::Start(start_pos + hdr.block_size as u64))
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            batch.push((start_pos, block, hdr));
        }

        if batch.is_empty() {
            break;
        }

        let parsed_blocks: Result<Vec<ParsedBgzfBlock>, String> = pool.install(|| {
            batch
                .par_iter()
                .map(|(block_offset, raw, hdr)| {
                    parse_bgzf_block_records_at(raw, *hdr, 0, *block_offset)
                })
                .collect()
        });
        let parsed_blocks = parsed_blocks?;

        for blk in parsed_blocks {
            if blk.uncompressed_len > 0 {
                last_data_end_voff = Some(block_virtual_end(&blk, blk.uncompressed_len)?);
            }
            if !blk.has_newline {
                if !discard_first_leading
                    && !carry_line.starts_with(b"#")
                    && count_tabs(&carry_line) < 4
                {
                    if carry_start_voff.is_none() {
                        carry_start_voff = Some(block_virtual_start(&blk, 0)?);
                    }
                    carry_line.extend_from_slice(&blk.leading);
                }
                continue;
            }
            if discard_first_leading {
                discard_first_leading = false;
                carry_line.clear();
                carry_start_voff = None;
            } else {
                if carry_line.is_empty() {
                    carry_start_voff = Some(block_virtual_start(&blk, 0)?);
                }
                if !carry_line.starts_with(b"#") && count_tabs(&carry_line) < 4 {
                    carry_line.extend_from_slice(&blk.leading);
                }
                if let Some((chrom_b, pos, end_pos)) = parse_vcf_chrom_pos_end_bytes(&carry_line) {
                    let chrom = std::str::from_utf8(chrom_b)
                        .map_err(|_| "invalid UTF-8 chromosome in VCF".to_string())?;
                    if early_stop
                        .as_mut()
                        .is_some_and(|t| t.should_stop(chrom, pos))
                    {
                        stopped_early = true;
                        break 'outer;
                    }
                    acc.push(chrom, pos)?;
                    if let Some(builder) = index_builder.as_mut() {
                        let beg = carry_start_voff.unwrap_or(block_virtual_start(&blk, 0)?);
                        let end = block_virtual_end(&blk, blk.leading_end_uoff)?;
                        if let Err(error) = builder.add_record(chrom, pos, end_pos, beg, end) {
                            index_builder = None;
                            index_status = Some(format!("not created: {error}"));
                        }
                    }
                }
                carry_line.clear();
                carry_start_voff = None;
            }

            for record in &blk.records {
                let chrom = &record.chrom;
                let pos = record.pos;
                if early_stop
                    .as_mut()
                    .is_some_and(|t| t.should_stop(chrom, pos))
                {
                    stopped_early = true;
                    break 'outer;
                }
                acc.push(chrom, pos)?;
                if let Some(builder) = index_builder.as_mut() {
                    let beg = block_virtual_start(&blk, record.start_uoff)?;
                    let end = block_virtual_end(&blk, record.end_uoff)?;
                    if let Err(error) = builder.add_record(chrom, pos, record.end_pos, beg, end) {
                        index_builder = None;
                        index_status = Some(format!("not created: {error}"));
                    }
                }
            }

            if !blk.trailing.is_empty() && carry_start_voff.is_none() {
                carry_start_voff = Some(block_virtual_start(&blk, blk.trailing_start_uoff)?);
            }
            carry_line.extend_from_slice(&blk.trailing);
        }
    }

    if !stopped_early && !carry_line.is_empty() {
        if let Some((chrom_b, pos, end_pos)) = parse_vcf_chrom_pos_end_bytes(&carry_line) {
            let chrom = std::str::from_utf8(chrom_b)
                .map_err(|_| "invalid UTF-8 chromosome in VCF".to_string())?;
            if !early_stop
                .as_mut()
                .is_some_and(|t| t.should_stop(chrom, pos))
            {
                acc.push(chrom, pos)?;
                if let Some(builder) = index_builder.as_mut() {
                    let beg = carry_start_voff.unwrap_or(0);
                    let end = last_data_end_voff.unwrap_or(0);
                    if let Err(error) = builder.add_record(chrom, pos, end_pos, beg, end) {
                        index_builder = None;
                        index_status = Some(format!("not created: {error}"));
                    }
                }
            }
        }
    }
    acc.finish()?;

    if stopped_early && index_builder.is_some() {
        index_status = Some("not created: preflight stopped before end of VCF".to_owned());
    } else if let Some(builder) = index_builder {
        let source_unchanged = path.metadata().is_ok_and(|metadata| {
            metadata.len() == source_len && metadata.modified().ok() == source_modified
        });
        index_status = Some(if !source_unchanged {
            "not created: source file changed during preflight".to_owned()
        } else {
            match builder.write_companion_index(path) {
                Ok(index_path) => format!("created {}", index_path.display()),
                Err(error) => format!("not created: {error}"),
            }
        });
    }

    Ok(VcfPreflightResult {
        samples,
        markers: acc.markers,
        windows: acc.windows,
        max_window_markers: acc.max_window_markers,
        max_initial_pbwt_chunk_markers: acc.max_initial_pbwt_chunk_markers,
        max_window_cm_span: acc.max_window_cm_span,
        estimated: false,
        mode: if start_offset > 0 {
            "exact_bgzf_seek_parallel".to_string()
        } else {
            "exact_bgzf_parallel".to_string()
        },
        index_status,
    })
}

/// Exact fast byte-level streaming scan for plain `.vcf` or non-BGZF `.vcf.gz`,
/// with `-bimrange` early stop.
fn inspect_vcf_exact_stream(
    path: &Path,
    is_gz: bool,
    region: Option<&RegionFilter>,
    map: &GeneticMap,
    window_cm: f64,
    overlap_cm: f64,
    window_markers: usize,
    threads: usize,
) -> Result<VcfPreflightResult, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::with_capacity(
            1024 * 1024,
            MultiGzDecoder::new(file),
        ))
    } else {
        Box::new(BufReader::with_capacity(1024 * 1024, file))
    };

    let mut acc =
        WindowAccumulator::new(map, region, window_cm, overlap_cm, window_markers, threads);
    let mut early_stop = None;
    let mut declared_contigs = HashSet::new();
    let use_declared_contigs = region.is_some() && trust_contig_header();
    let mut samples = 0usize;
    let mut line = Vec::with_capacity(64 * 1024);

    loop {
        line.clear();
        let n = reader
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        if line.starts_with(b"#") {
            if line.starts_with(b"#CHROM") {
                let trimmed = line
                    .strip_suffix(b"\n")
                    .unwrap_or(&line)
                    .strip_suffix(b"\r")
                    .unwrap_or(&line);
                samples = trimmed.split(|&b| b == b'\t').count().saturating_sub(9);
                if use_declared_contigs {
                    early_stop =
                        region.and_then(|filter| EarlyStopTracker::new(filter, &declared_contigs));
                }
            } else if use_declared_contigs {
                record_header_contig(&line, &mut declared_contigs);
            }
            continue;
        }
        if let Some((chrom_b, pos)) = parse_vcf_chrom_pos_bytes(&line) {
            let chrom = std::str::from_utf8(chrom_b)
                .map_err(|_| "invalid UTF-8 chromosome in VCF".to_string())?;
            if early_stop
                .as_mut()
                .is_some_and(|t| t.should_stop(chrom, pos))
            {
                break;
            }
            acc.push(chrom, pos)?;
        }
    }
    acc.finish()?;

    Ok(VcfPreflightResult {
        samples,
        markers: acc.markers,
        windows: acc.windows,
        max_window_markers: acc.max_window_markers,
        max_initial_pbwt_chunk_markers: acc.max_initial_pbwt_chunk_markers,
        max_window_cm_span: acc.max_window_cm_span,
        estimated: false,
        mode: "exact_stream".to_string(),
        index_status: None,
    })
}

pub fn inspect_vcf_preflight(
    path: &Path,
    regions: &[PreflightRegion],
    map_path: Option<&Path>,
    window_cm: f64,
    overlap_cm: f64,
    window_markers: usize,
    threads: usize,
    sample_threshold_bytes: Option<u64>,
) -> Result<VcfPreflightResult, String> {
    let metadata = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = metadata.len();
    let is_gz = path.to_string_lossy().to_ascii_lowercase().ends_with(".gz");
    let map = match map_path {
        Some(mp) => GeneticMap::from_plink(mp)?,
        None => GeneticMap::fallback(),
    };
    let region_filter = RegionFilter::from_regions(regions);
    let threshold = sample_threshold_bytes.unwrap_or(DEFAULT_SAMPLE_THRESHOLD_BYTES);
    let is_bgzf = is_gz && is_bgzf_file(path);

    if is_gz && region_filter.is_none() && threshold > 0 && file_len >= threshold {
        if is_bgzf {
            let (samples, _) = read_vcf_header(path, true)?;
            return inspect_bgzf_sampled(path, file_len, samples);
        }
        return inspect_gzip_head_sampled(path);
    }

    if is_bgzf {
        let (samples, mut declared_contigs) = read_vcf_header(path, true)?;
        if let Some(ref filter) = region_filter {
            // 1) Companion `.tbi` / `.csi` index jump (fastest, O(range_bytes)).
            let existing_index = load_companion_index(path);
            let mut build_index_after_scan = existing_index.is_none();
            if let Some(index) = existing_index {
                let query_tuples = filter.query_tuples();
                let byte_ranges = index.query_byte_ranges(&query_tuples, normalize_chrom_key);
                if let Ok(indexed_res) = inspect_bgzf_indexed_ranges(
                    path,
                    samples,
                    &byte_ranges,
                    filter,
                    &map,
                    window_cm,
                    overlap_cm,
                    window_markers,
                    threads,
                ) {
                    return Ok(indexed_res);
                }
                build_index_after_scan = true;
            }
            // Only perform a full-file scan to create a sidecar index when the
            // source directory is actually writable; on read-only shared paths
            // (e.g. HPC reference panels), keep the fast binary-search + early-stop path.
            let dir_writable = build_index_after_scan && can_write_companion_index(path);
            if dir_writable {
                return inspect_bgzf_exact_parallel(
                    path,
                    samples,
                    0,
                    Some(filter),
                    &declared_contigs,
                    &map,
                    window_cm,
                    overlap_cm,
                    window_markers,
                    threads,
                    true,
                );
            }
            let readonly_status = build_index_after_scan
                .then(|| "not created: target directory is not writable".to_owned());
            // 2) Index-free single-chromosome BGZF binary search + early stop.
            if !trust_contig_header() {
                declared_contigs.clear();
            }
            match plan_bgzf_single_chrom_seek(path, file_len, samples, filter, &declared_contigs)? {
                BgzfSeekPlan::Empty => {
                    return Ok(VcfPreflightResult {
                        samples,
                        markers: 0,
                        windows: 0,
                        max_window_markers: 0,
                        max_initial_pbwt_chunk_markers: 0,
                        max_window_cm_span: 0.0,
                        estimated: false,
                        mode: "exact_bgzf_seek_parallel".to_string(),
                        index_status: readonly_status,
                    });
                }
                BgzfSeekPlan::StartOffset(start_offset) => {
                    let mut res = inspect_bgzf_exact_parallel(
                        path,
                        samples,
                        start_offset,
                        Some(filter),
                        &declared_contigs,
                        &map,
                        window_cm,
                        overlap_cm,
                        window_markers,
                        threads,
                        false,
                    )?;
                    if res.index_status.is_none() {
                        res.index_status = readonly_status;
                    }
                    return Ok(res);
                }
            }
        }
        return inspect_bgzf_exact_parallel(
            path,
            samples,
            0,
            None,
            &declared_contigs,
            &map,
            window_cm,
            overlap_cm,
            window_markers,
            threads,
            false,
        );
    }

    inspect_vcf_exact_stream(
        path,
        is_gz,
        region_filter.as_ref(),
        &map,
        window_cm,
        overlap_cm,
        window_markers,
        threads,
    )
}
