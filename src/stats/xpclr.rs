//! XP-CLR selection scans for PLINK BED and PLINK 2 PGEN files.
//!
//! The implementation follows the likelihood model used by
//! `hardingnj/xpclr` (v1.1.2).  Packed genotype rows remain packed while allele
//! counts are collected; only the bounded set of sites in the current window is
//! decoded to dosages for Rogers--Huff LD weighting.  Windows are evaluated in a
//! Rayon pool and results are written after normalization.

use crate::gload::PackedBedSourceReader;
use crate::stats_common::{
    emit_progress_callback, get_cached_pool, map_err_string_to_py, progress_step,
};
use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::seq::index::sample as sample_indices;
use rand::SeedableRng;
use rayon::prelude::*;
use statrs::function::gamma::ln_gamma;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
const XPCLR_BLOCK_SITES: usize = 4096;
const XPCLR_HEADER: &str =
    "chrom\tstart\tend\tmodelL\tnullL\tsel_coef\tnsnp\tnsnp_avail\tXPCLR\tnorm_XPCLR";
const SELECTION_COEFFICIENTS: [f64; 16] = [
    0.0, 0.00001, 0.00005, 0.0001, 0.0002, 0.0004, 0.0006, 0.0008, 0.001, 0.003, 0.005, 0.01, 0.05,
    0.08, 0.1, 0.15,
];

#[derive(Clone, Debug)]
struct BimSite {
    chrom: String,
    pos: i64,
}

#[derive(Clone, Debug)]
struct FamSample {
    fid: String,
    iid: String,
}

#[derive(Clone, Debug)]
struct SiteCounts {
    pos: i64,
    alt1: usize,
    calls1: usize,
    q2: f64,
    genetic_distance: f64,
    null_likelihood: f64,
    dosages: Vec<i8>,
}

#[derive(Clone, Debug)]
struct RawWindowResult {
    chrom: String,
    start: i64,
    stop: i64,
    pos_start: i64,
    pos_stop: i64,
    n_snps: usize,
    n_snps_avail: usize,
    model_l: f64,
    null_l: f64,
    sel_coef: f64,
}

struct BedInput {
    reader: PackedBedSourceReader,
    n_samples: usize,
    n_sites: usize,
    bytes_per_snp: usize,
    fam: Vec<FamSample>,
    is_pgen: bool,
}

#[derive(Clone, Debug)]
struct XpclrWindowWork {
    start: i64,
    stop: i64,
    n_snps_avail: usize,
    sites: Vec<SiteCounts>,
}

#[derive(Default)]
struct XpclrResultReorder {
    next_sequence: usize,
    pending: BTreeMap<usize, RawWindowResult>,
}

impl XpclrResultReorder {
    fn push(&mut self, sequence_id: usize, result: RawWindowResult) -> Vec<RawWindowResult> {
        self.pending.insert(sequence_id, result);
        let mut ready = Vec::new();
        while let Some(result) = self.pending.remove(&self.next_sequence) {
            ready.push(result);
            self.next_sequence = self.next_sequence.saturating_add(1);
        }
        ready
    }
}

struct XpclrWindowTaskResult {
    sequence_id: usize,
    result: Result<RawWindowResult, String>,
}

struct XpclrWindowPipeline {
    sender: SyncSender<XpclrWindowTaskResult>,
    receiver: Receiver<XpclrWindowTaskResult>,
    reorder: XpclrResultReorder,
    next_submit: usize,
    in_flight: usize,
    max_in_flight: usize,
}

impl XpclrWindowPipeline {
    fn new(max_in_flight: usize) -> Self {
        let capacity = max_in_flight.max(1);
        let (sender, receiver) = sync_channel(capacity);
        Self {
            sender,
            receiver,
            reorder: XpclrResultReorder::default(),
            next_submit: 0,
            in_flight: 0,
            max_in_flight: capacity,
        }
    }

    fn submit(
        &mut self,
        pool: &rayon::ThreadPool,
        work: XpclrWindowWork,
        omega: f64,
        ld_cutoff: f64,
        minsnps: usize,
        chrom: &str,
        spool: &mut XpclrRawSpool,
    ) -> Result<(), String> {
        if self.in_flight >= self.max_in_flight {
            self.drain_one(spool)?;
        }
        let sequence_id = self.next_submit;
        self.next_submit = self.next_submit.saturating_add(1);
        self.in_flight = self.in_flight.saturating_add(1);
        let sender = self.sender.clone();
        let chrom = chrom.to_string();
        pool.spawn(move || {
            // A panic in a detached Rayon task must become a receiver error;
            // otherwise the bounded producer could wait forever for a result
            // that will never be sent.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compute_window_work(&work, omega, ld_cutoff, minsnps, &chrom)
            }))
            .map_err(|_| "XP-CLR window task panicked".to_string());
            let _ = sender.send(XpclrWindowTaskResult {
                sequence_id,
                result,
            });
        });
        Ok(())
    }

    fn drain_one(&mut self, spool: &mut XpclrRawSpool) -> Result<(), String> {
        let task = self.receiver.recv().map_err(|error| {
            format!("XP-CLR window pipeline disconnected before result was received: {error}")
        })?;
        self.in_flight = self.in_flight.checked_sub(1).ok_or_else(|| {
            "XP-CLR window pipeline received more results than submitted".to_string()
        })?;
        let result = task.result?;
        let ready = self.reorder.push(task.sequence_id, result);
        spool.append(&ready)
    }

    fn drain_all(&mut self, spool: &mut XpclrRawSpool) -> Result<(), String> {
        while self.in_flight > 0 {
            self.drain_one(spool)?;
        }
        if !self.reorder.pending.is_empty() {
            return Err("XP-CLR window pipeline has a gap in result sequence".to_string());
        }
        self.reorder = XpclrResultReorder::default();
        self.next_submit = 0;
        Ok(())
    }
}

struct XpclrRawSpool {
    path: PathBuf,
    writer: BufWriter<File>,
    count: usize,
}

impl XpclrRawSpool {
    fn new(output: &Path, chrom_idx: usize) -> Result<Self, String> {
        let parent = output.parent().unwrap_or_else(|| Path::new("."));
        let stem = output
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("xpclr.tsv");
        let path = parent.join(format!(
            ".{stem}.janusx-raw.{}.{}",
            std::process::id(),
            chrom_idx
        ));
        let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self {
            path,
            writer: BufWriter::new(file),
            count: 0,
        })
    }

    fn append(&mut self, results: &[RawWindowResult]) -> Result<(), String> {
        for result in results {
            for value in [result.start, result.stop, result.pos_start, result.pos_stop] {
                self.writer
                    .write_all(&value.to_le_bytes())
                    .map_err(|e| format!("{}: {e}", self.path.display()))?;
            }
            for value in [result.n_snps as u64, result.n_snps_avail as u64] {
                self.writer
                    .write_all(&value.to_le_bytes())
                    .map_err(|e| format!("{}: {e}", self.path.display()))?;
            }
            for value in [result.model_l, result.null_l, result.sel_coef] {
                self.writer
                    .write_all(&value.to_le_bytes())
                    .map_err(|e| format!("{}: {e}", self.path.display()))?;
            }
            self.count += 1;
        }
        Ok(())
    }

    fn finalize<W: Write>(
        &mut self,
        writer: &mut W,
        chrom: &str,
        output: &str,
    ) -> Result<(usize, usize), String> {
        self.writer
            .flush()
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        let mut reader = BufReader::new(
            File::open(&self.path).map_err(|e| format!("{}: {e}", self.path.display()))?,
        );
        let mut finite_count = 0usize;
        let mut sum = 0.0;
        while let Some(result) = read_raw_window(&mut reader, chrom)? {
            if let Some(value) = raw_xpclr_value(&result) {
                sum += value;
                finite_count += 1;
            }
        }
        let mean = if finite_count > 0 {
            sum / finite_count as f64
        } else {
            f64::NAN
        };

        let mut variance = 0.0;
        if finite_count > 0 {
            let mut reader = BufReader::new(
                File::open(&self.path).map_err(|e| format!("{}: {e}", self.path.display()))?,
            );
            while let Some(result) = read_raw_window(&mut reader, chrom)? {
                if let Some(value) = raw_xpclr_value(&result) {
                    variance += (value - mean).powi(2);
                }
            }
            variance /= finite_count as f64;
        }
        let sd = variance.sqrt();
        let mut valid = 0usize;
        let mut reader = BufReader::new(
            File::open(&self.path).map_err(|e| format!("{}: {e}", self.path.display()))?,
        );
        while let Some(result) = read_raw_window(&mut reader, chrom)? {
            let xpclr = raw_xpclr_value(&result).unwrap_or(f64::NAN);
            let xpclr_norm = if xpclr.is_finite() && sd > 0.0 {
                (xpclr - mean) / sd
            } else {
                f64::NAN
            };
            if xpclr.is_finite() {
                valid += 1;
            }
            write_xpclr_row(writer, &result, xpclr, xpclr_norm, output)?;
        }
        std::fs::remove_file(&self.path).map_err(|e| format!("{}: {e}", self.path.display()))?;
        Ok((self.count, valid))
    }
}

impl Drop for XpclrRawSpool {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn read_raw_window<R: Read>(
    reader: &mut R,
    chrom: &str,
) -> Result<Option<RawWindowResult>, String> {
    let mut first = [0u8; 8];
    let read = reader
        .read(&mut first)
        .map_err(|e| format!("XP-CLR raw spool ({chrom}): {e}"))?;
    if read == 0 {
        return Ok(None);
    }
    if read != first.len() {
        return Err(format!("XP-CLR raw spool ({chrom}) is truncated"));
    }
    let read_i64 = |reader: &mut R, first: Option<[u8; 8]>| -> Result<i64, String> {
        let mut bytes = first.unwrap_or([0u8; 8]);
        if first.is_none() {
            reader
                .read_exact(&mut bytes)
                .map_err(|e| format!("XP-CLR raw spool ({chrom}): {e}"))?;
        }
        Ok(i64::from_le_bytes(bytes))
    };
    let start = read_i64(reader, Some(first))?;
    let stop = read_i64(reader, None)?;
    let pos_start = read_i64(reader, None)?;
    let pos_stop = read_i64(reader, None)?;
    let mut u64_bytes = [0u8; 8];
    reader
        .read_exact(&mut u64_bytes)
        .map_err(|e| format!("XP-CLR raw spool ({chrom}): {e}"))?;
    let n_snps = u64::from_le_bytes(u64_bytes) as usize;
    reader
        .read_exact(&mut u64_bytes)
        .map_err(|e| format!("XP-CLR raw spool ({chrom}): {e}"))?;
    let n_snps_avail = u64::from_le_bytes(u64_bytes) as usize;
    let mut f64_bytes = [0u8; 8];
    let mut read_f64 = || -> Result<f64, String> {
        reader
            .read_exact(&mut f64_bytes)
            .map_err(|e| format!("XP-CLR raw spool ({chrom}): {e}"))?;
        Ok(f64::from_le_bytes(f64_bytes))
    };
    Ok(Some(RawWindowResult {
        chrom: chrom.to_string(),
        start,
        stop,
        pos_start,
        pos_stop,
        n_snps,
        n_snps_avail,
        model_l: read_f64()?,
        null_l: read_f64()?,
        sel_coef: read_f64()?,
    }))
}

fn raw_xpclr_value(result: &RawWindowResult) -> Option<f64> {
    (result.model_l.is_finite() && result.null_l.is_finite())
        .then(|| 2.0 * (result.model_l - result.null_l))
}

fn format_xpclr_value(value: f64) -> String {
    if value.is_finite() && value.abs() < 0.0001 {
        format!("{value:.4e}")
    } else {
        format!("{value:.4}")
    }
}

fn write_xpclr_row<W: Write>(
    writer: &mut W,
    raw: &RawWindowResult,
    xpclr: f64,
    xpclr_norm: f64,
    output: &str,
) -> Result<(), String> {
    writeln!(
        writer,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        raw.chrom,
        raw.start,
        raw.stop,
        format_xpclr_value(raw.model_l),
        format_xpclr_value(raw.null_l),
        format_xpclr_value(raw.sel_coef),
        raw.n_snps,
        raw.n_snps_avail,
        format_xpclr_value(xpclr),
        format_xpclr_value(xpclr_norm),
    )
    .map_err(|e| format!("{output}: {e}"))
}

struct XpclrWindowAccumulator {
    next_start: i64,
    pending: VecDeque<SiteCounts>,
}

impl XpclrWindowAccumulator {
    fn new() -> Self {
        Self {
            next_start: 1,
            pending: VecDeque::new(),
        }
    }

    fn push(
        &mut self,
        site: SiteCounts,
        window: i64,
        step: i64,
        maxsnps: usize,
        seed: u64,
        chrom_idx: usize,
    ) -> Vec<XpclrWindowWork> {
        let mut emitted = Vec::new();
        while self.next_start < site.pos {
            let stop = self.next_start.saturating_add(window - 1);
            // XP-CLR follows searchsorted(stop), so `stop` is exclusive.
            if site.pos < stop {
                break;
            }
            if self.pending.is_empty() {
                emitted.push(self.make_work(window, maxsnps, seed, chrom_idx));
                self.advance(step);
                continue;
            }
            emitted.push(self.make_work(window, maxsnps, seed, chrom_idx));
            self.advance(step);
        }
        let stop = self.next_start.saturating_add(window - 1);
        if site.pos >= self.next_start && site.pos < stop {
            self.pending.push_back(site);
        }
        emitted
    }

    fn finish(
        &mut self,
        max_pos: i64,
        window: i64,
        step: i64,
        maxsnps: usize,
        seed: u64,
        chrom_idx: usize,
    ) -> Vec<XpclrWindowWork> {
        let mut emitted = Vec::new();
        while self.next_start < max_pos {
            emitted.push(self.make_work(window, maxsnps, seed, chrom_idx));
            self.advance(step);
        }
        emitted
    }

    fn make_work(
        &self,
        window: i64,
        maxsnps: usize,
        seed: u64,
        chrom_idx: usize,
    ) -> XpclrWindowWork {
        let stop = self.next_start.saturating_add(window - 1);
        let available = self
            .pending
            .iter()
            .take_while(|site| site.pos < stop)
            .count();
        let indices = (0..available).collect::<Vec<_>>();
        let selected = select_sites_seeded(
            &indices,
            maxsnps,
            window_seed(
                seed,
                chrom_idx,
                self.next_start,
                self.next_start.saturating_add(window - 1),
            ),
        );
        XpclrWindowWork {
            start: self.next_start,
            stop,
            n_snps_avail: available,
            sites: selected
                .into_iter()
                .map(|idx| self.pending[idx].clone())
                .collect(),
        }
    }

    fn advance(&mut self, step: i64) {
        self.next_start = self.next_start.saturating_add(step);
        while self
            .pending
            .front()
            .is_some_and(|site| site.pos < self.next_start)
        {
            self.pending.pop_front();
        }
    }
}

#[derive(Clone, Debug)]
struct SampleMask {
    words: Vec<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
struct BitPlanes {
    ref_bits: u64,
    het_bits: u64,
    alt_bits: u64,
}

#[inline]
fn words_for_samples(n_samples: usize) -> usize {
    n_samples.div_ceil(64)
}

#[inline]
fn set_sample_bit(words: &mut [u64], sample_idx: usize) {
    words[sample_idx >> 6] |= 1u64 << (sample_idx & 63);
}

fn sample_mask(indices: &[usize], n_samples: usize) -> Result<SampleMask, String> {
    let mut words = vec![0u64; words_for_samples(n_samples)];
    let mut seen = HashSet::new();
    for &sample_idx in indices {
        if sample_idx >= n_samples {
            return Err(format!(
                "sample index {sample_idx} >= the BED sample count {n_samples}"
            ));
        }
        if !seen.insert(sample_idx) {
            return Err(format!("duplicate sample index {sample_idx}"));
        }
        set_sample_bit(&mut words, sample_idx);
    }
    if indices.is_empty() {
        return Err("population sample list is empty".to_string());
    }
    Ok(SampleMask { words })
}

const fn build_byte_plane_lut(code: u8) -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut packed = 0usize;
    while packed < 256 {
        let mut lane = 0usize;
        let mut bits = 0u8;
        while lane < 4 {
            if ((packed as u8 >> (lane * 2)) & 0b11) == code {
                bits |= 1u8 << lane;
            }
            lane += 1;
        }
        lut[packed] = bits;
        packed += 1;
    }
    lut
}

const REF_BYTE_PLANE_LUT: [u8; 256] = build_byte_plane_lut(0b00);
const HET_BYTE_PLANE_LUT: [u8; 256] = build_byte_plane_lut(0b10);
const ALT_BYTE_PLANE_LUT: [u8; 256] = build_byte_plane_lut(0b11);

#[inline]
fn transpose_bed_word(row: &[u8], sample_start: usize, n_samples: usize) -> BitPlanes {
    let end = (sample_start + 64).min(n_samples);
    let valid = end - sample_start;
    let byte_count = valid.div_ceil(4);
    let byte_start = sample_start / 4;
    let mut out = BitPlanes::default();
    for byte_idx in 0..byte_count {
        let packed = row[byte_start + byte_idx] as usize;
        let shift = byte_idx * 4;
        out.ref_bits |= u64::from(REF_BYTE_PLANE_LUT[packed]) << shift;
        out.het_bits |= u64::from(HET_BYTE_PLANE_LUT[packed]) << shift;
        out.alt_bits |= u64::from(ALT_BYTE_PLANE_LUT[packed]) << shift;
    }
    if valid < 64 {
        let valid_mask = (1u64 << valid) - 1;
        out.ref_bits &= valid_mask;
        out.het_bits &= valid_mask;
        out.alt_bits &= valid_mask;
    }
    out
}

fn count_population_bitwise(
    row: &[u8],
    n_samples: usize,
    mask: &SampleMask,
    alt_is_11: bool,
) -> (usize, usize) {
    // PLINK BED encodes 00/10/11 as A1/A1, A1/A2, A2/A2 (where A1 is ALT in
    // PLINK's VCF/hardingnj-xpclr convention).  PGEN decoded by PgenReader
    // encodes 00/10/11 as REF/REF, REF/ALT, ALT/ALT, so ALT is 11 for PGEN.
    let mut allele1_count = 0usize;
    let mut het_count = 0usize;
    let mut allele2_count = 0usize;
    for (word_idx, sample_start) in (0..n_samples).step_by(64).enumerate() {
        let planes = transpose_bed_word(row, sample_start, n_samples);
        let mask_word = mask.words[word_idx];
        allele1_count += (planes.ref_bits & mask_word).count_ones() as usize;
        het_count += (planes.het_bits & mask_word).count_ones() as usize;
        allele2_count += (planes.alt_bits & mask_word).count_ones() as usize;
    }
    let alt_count = if alt_is_11 {
        het_count + 2 * allele2_count
    } else {
        het_count + 2 * allele1_count
    };
    (alt_count, allele1_count + het_count + allele2_count)
}

/// XP-CLR's conversion from recombination distance `r` and selection
/// coefficient `s` to the correlation parameter `c`.
pub(crate) fn determine_c(r: f64, s: f64) -> f64 {
    if s <= 0.0 {
        return 1.0;
    }
    let exponent = -libm::log(2.0 * 20_000.0) * r.max(1.0e-7) / s;
    (1.0 - libm::exp(exponent)).mul_add(100_000.0, 0.0).round() / 100_000.0
}

/// Mean XP-CLR drift statistic used as the variance multiplier.
#[cfg(test)]
pub(crate) fn determine_omega(q1: &[f64], q2: &[f64]) -> f64 {
    if q1.len() != q2.len() || q1.is_empty() {
        return f64::NAN;
    }
    q1.iter()
        .zip(q2)
        .map(|(&p1, &p2)| {
            let denominator = p2 * (1.0 - p2);
            if denominator <= 0.0 {
                f64::NAN
            } else {
                (p1 - p2).powi(2) / denominator
            }
        })
        .sum::<f64>()
        / q1.len() as f64
}

/// Return half-open genomic window starts as inclusive `(start, stop)`
/// coordinates.  `stop` is the exclusive scan bound, matching the reference
/// implementation's `arange(start, stop, step)` behavior.
#[cfg(test)]
pub(crate) fn window_starts(start: i64, stop: i64, window: i64, step: i64) -> Vec<(i64, i64)> {
    if stop <= start || window <= 0 || step <= 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut current = start;
    while current < stop {
        out.push((current, current.saturating_add(window - 1)));
        current = current.saturating_add(step);
    }
    out
}

/// Normalize finite XP-CLR scores while preserving invalid windows as NaN.
#[cfg(test)]
pub(crate) fn normalize_scores(values: &[f64]) -> Vec<f64> {
    let finite = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect::<Vec<_>>();
    if finite.is_empty() {
        return values.iter().map(|_| f64::NAN).collect();
    }
    let mean = finite.iter().sum::<f64>() / finite.len() as f64;
    let variance = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / finite.len() as f64;
    let sd = variance.sqrt();
    values
        .iter()
        .map(|v| {
            if v.is_finite() && sd > 0.0 {
                (v - mean) / sd
            } else {
                f64::NAN
            }
        })
        .collect()
}

#[inline]
fn binomial_log_coefficient(k: usize, n: usize) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    ln_gamma((n + 1) as f64) - ln_gamma((k + 1) as f64) - ln_gamma((n - k + 1) as f64)
}

#[inline]
fn binomial_pmf_with_log_coefficient(log_coefficient: f64, k: usize, n: usize, p: f64) -> f64 {
    if k > n || !(0.0..=1.0).contains(&p) {
        return 0.0;
    }
    if p == 0.0 {
        return usize::from(k == 0) as f64;
    }
    if p == 1.0 {
        return usize::from(k == n) as f64;
    }
    let log_probability =
        log_coefficient + k as f64 * libm::log(p) + (n - k) as f64 * libm::log1p(-p);
    libm::exp(log_probability)
}

#[inline]
fn xpclr_pdf_with_constants(
    p1: f64,
    c: f64,
    p2: f64,
    c2: f64,
    normalizer: f64,
    denominator: f64,
) -> f64 {
    let mut result = 0.0;
    // The reference implementation adds both tails when c > 0.5; these are
    // deliberately independent conditions rather than an if/else chain.
    if p1 < c {
        let b = (c - p1) / c2;
        let centered = p1 - c * p2;
        result += normalizer * b * libm::exp(-(centered * centered) / denominator);
    }
    // ``hardingnj/xpclr`` uses ``bisect_right`` on the scalar sample, so the
    // right tail starts strictly after ``1-c`` (not at the boundary).  This
    // matters because the adaptive integrator evaluates split endpoints.
    if p1 > 1.0 - c {
        let shifted = p1 + c - 1.0;
        let b = shifted / c2;
        let centered = shifted - c * p2;
        result += normalizer * b * libm::exp(-(centered * centered) / denominator);
    }
    result
}

fn adaptive_simpson<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64, eps: f64, depth: u32) -> f64 {
    if !(b > a) {
        return 0.0;
    }
    let c = (a + b) * 0.5;
    let fa = f(a);
    let fb = f(b);
    let fc = f(c);
    let whole = (b - a) * (fa + 4.0 * fc + fb) / 6.0;
    adaptive_simpson_inner(f, a, b, fa, fb, fc, whole, eps, depth)
}

fn adaptive_simpson_inner<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    fa: f64,
    fb: f64,
    fc: f64,
    whole: f64,
    eps: f64,
    depth: u32,
) -> f64 {
    if !whole.is_finite() {
        return 0.0;
    }
    let c = (a + b) * 0.5;
    let left_mid = (a + c) * 0.5;
    let right_mid = (c + b) * 0.5;
    let f_left_mid = f(left_mid);
    let f_right_mid = f(right_mid);
    let left = (c - a) * (fa + 4.0 * f_left_mid + fc) / 6.0;
    let right = (b - c) * (fc + 4.0 * f_right_mid + fb) / 6.0;
    let delta = left + right - whole;
    if depth == 0 || delta.abs() <= 15.0 * eps {
        return left + right + delta / 15.0;
    }
    adaptive_simpson_inner(f, a, c, fa, fc, f_left_mid, left, eps * 0.5, depth - 1)
        + adaptive_simpson_inner(f, c, b, fc, fb, f_right_mid, right, eps * 0.5, depth - 1)
}

fn integrate_split<F: Fn(f64) -> f64>(f: F, c: f64, extra_points: &[f64]) -> f64 {
    const A: f64 = 0.001;
    const B: f64 = 0.999;
    let mut points = vec![A, B];
    for point in [c, 1.0 - c].into_iter().chain(extra_points.iter().copied()) {
        if point > A && point < B {
            points.push(point);
        }
    }
    points.sort_by(|lhs, rhs| lhs.partial_cmp(rhs).unwrap_or(Ordering::Equal));
    points.dedup_by(|lhs, rhs| (*lhs - *rhs).abs() < 1.0e-14);
    points
        .windows(2)
        // The reference uses scipy.quad(epsrel=1e-3, epsabs=0).  A fixed
        // 1e-8 absolute tolerance loses the numerator when its integral is
        // itself around 1e-8, so use a tighter absolute floor and more depth.
        .map(|pair| adaptive_simpson(&f, pair[0], pair[1], 1.0e-12, 28))
        .sum()
}

/// The Chen likelihood ratio for one SNP/window observation.  The tuple is
/// `(alternate alleles in pop1, called alleles in pop1, c, pop2 frequency,
/// variance)` and mirrors `xpclr.methods.chen_likelihood`.
pub(crate) fn chen_likelihood(data: (usize, usize, f64, f64, f64)) -> f64 {
    let (xj, nj, c, p2, variance) = data;
    if nj == 0 || !c.is_finite() || !p2.is_finite() || variance <= 0.0 {
        return 0.0;
    }
    let sample_frequency = xj as f64 / nj as f64;
    // The binomial coefficient is independent of the quadrature point.  The
    // previous implementation recomputed three lgamma values at every
    // adaptive-Simpson evaluation, which dominated large XP-CLR windows.
    // Hoisting it preserves the exact arithmetic expression while removing
    // that redundant work from the hot loop.
    let log_coefficient = binomial_log_coefficient(xj, nj);
    let c2 = c * c;
    if c2 == 0.0 {
        return -1800.0;
    }
    let normalizer = (2.0 * std::f64::consts::PI * variance).sqrt().recip();
    let denominator = 2.0 * c2 * variance;
    let marginal = integrate_split(
        |p| xpclr_pdf_with_constants(p, c, p2, c2, normalizer, denominator),
        c,
        &[],
    );
    let integrated = integrate_split(
        |p| {
            xpclr_pdf_with_constants(p, c, p2, c2, normalizer, denominator)
                * binomial_pmf_with_log_coefficient(log_coefficient, xj, nj, p)
        },
        c,
        &[sample_frequency],
    );
    if marginal <= 0.0 || integrated <= 0.0 || !marginal.is_finite() || !integrated.is_finite() {
        -1800.0
    } else {
        libm::log(integrated) - libm::log(marginal)
    }
}

fn calculate_xpclr(
    rows: &[(usize, usize, f64, f64, f64)],
    omega: f64,
    null_likelihood: f64,
) -> (f64, f64, f64) {
    if rows.is_empty() || !omega.is_finite() || omega < 0.0 || !null_likelihood.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let mut maximum_likelihood = null_likelihood;
    let mut maximum_selection = 0.0;
    // The null likelihood is independent of the window distance and selection
    // grid.  It is supplied by the caller after being cached once per site.
    for &selection in SELECTION_COEFFICIENTS.iter().skip(1) {
        let mut likelihood = 0.0;
        for &(alt1, n1, distance, q2, weight) in rows {
            let variance = omega * q2 * (1.0 - q2);
            let c = determine_c(distance, selection);
            likelihood += weight * chen_likelihood((alt1, n1, c, q2, variance));
        }
        if likelihood > maximum_likelihood {
            maximum_likelihood = likelihood;
            maximum_selection = selection;
        } else {
            // `hardingnj/xpclr` stops once its monotonic selection grid starts
            // decreasing, so retain the same early-exit behavior.
            break;
        }
    }
    (maximum_likelihood, null_likelihood, maximum_selection)
}

#[inline]
fn bed_dosage(row: &[u8], sample_idx: usize, alt_is_11: bool) -> i8 {
    match (row[sample_idx >> 2] >> ((sample_idx & 3) * 2)) & 0b11 {
        0b00 => {
            if alt_is_11 {
                0
            } else {
                2
            }
        }
        0b10 => 1,
        0b11 => {
            if alt_is_11 {
                2
            } else {
                0
            }
        }
        _ => -1,
    }
}

fn decode_population_into(
    row: &[u8],
    sample_indices: &[usize],
    destination: &mut [i8],
    alt_is_11: bool,
) {
    debug_assert_eq!(sample_indices.len(), destination.len());
    for (&sample_idx, dosage) in sample_indices.iter().zip(destination.iter_mut()) {
        *dosage = bed_dosage(row, sample_idx, alt_is_11);
    }
}

fn rogers_huff_r_squared(lhs: &[i8], rhs: &[i8]) -> Option<f64> {
    let mut n = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for (&x, &y) in lhs.iter().zip(rhs) {
        // scikit-allel's ``to_n_alt(fill=0)`` is used by the reference
        // implementation for unphased LD, so an individual missing call is
        // represented as dosage zero rather than removed pairwise.
        let x = x.max(0) as f64;
        let y = y.max(0) as f64;
        n += 1.0;
        sx += x;
        sy += y;
        sxx += x * x;
        syy += y * y;
        sxy += x * y;
    }
    if n == 0.0 {
        return None;
    }
    let covariance = sxy - sx * sy / n;
    let x_variance = sxx - sx * sx / n;
    let y_variance = syy - sy * sy / n;
    if x_variance <= 0.0 || y_variance <= 0.0 {
        None
    } else {
        Some((covariance * covariance) / (x_variance * y_variance))
    }
}

#[cfg(test)]
fn determine_weights_flat(
    dosages: &[i8],
    n_sites: usize,
    n_samples: usize,
    ld_cutoff: f64,
) -> Vec<f64> {
    debug_assert_eq!(dosages.len(), n_sites * n_samples);
    let mut highly_correlated = vec![0usize; n_sites];
    for lhs in 0..n_sites {
        let lhs_start = lhs * n_samples;
        let lhs_dosages = &dosages[lhs_start..lhs_start + n_samples];
        for rhs in lhs + 1..n_sites {
            let rhs_start = rhs * n_samples;
            let above_cutoff =
                rogers_huff_r_squared(lhs_dosages, &dosages[rhs_start..rhs_start + n_samples])
                    .map(|r_squared| r_squared > ld_cutoff)
                    .unwrap_or(true);
            if above_cutoff {
                highly_correlated[lhs] += 1;
                highly_correlated[rhs] += 1;
            }
        }
    }
    highly_correlated
        .into_iter()
        .map(|count| 1.0 / (1.0 + count as f64))
        .collect()
}

fn determine_weights_for_sites(sites: &[SiteCounts], ld_cutoff: f64) -> Vec<f64> {
    let mut highly_correlated = vec![0usize; sites.len()];
    for lhs in 0..sites.len() {
        for rhs in lhs + 1..sites.len() {
            let above_cutoff = rogers_huff_r_squared(&sites[lhs].dosages, &sites[rhs].dosages)
                .map(|r_squared| r_squared > ld_cutoff)
                .unwrap_or(true);
            if above_cutoff {
                highly_correlated[lhs] += 1;
                highly_correlated[rhs] += 1;
            }
        }
    }
    highly_correlated
        .into_iter()
        .map(|count| 1.0 / (1.0 + count as f64))
        .collect()
}

fn read_fam(path: &str) -> Result<Vec<FamSample>, String> {
    let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut samples = Vec::new();
    for (line_no, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("{path}: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let columns = line.split_whitespace().collect::<Vec<_>>();
        if columns.len() < 2 {
            return Err(format!("malformed FAM line {}: {}", line_no + 1, line));
        }
        samples.push(FamSample {
            fid: columns[0].to_string(),
            iid: columns[1].to_string(),
        });
    }
    if samples.is_empty() {
        return Err(format!("{path}: no samples found"));
    }
    Ok(samples)
}

struct BimReader {
    path: String,
    reader: BufReader<File>,
    line_no: usize,
    remaining_sites: Option<usize>,
}

impl BimReader {
    fn open_at(
        prefix: &str,
        bim_offset: u64,
        remaining_sites: Option<usize>,
    ) -> Result<Self, String> {
        let path = format!("{prefix}.bim");
        let file = File::open(&path).map_err(|e| format!("{path}: {e}"))?;
        let mut reader = BufReader::new(file);
        if bim_offset > 0 {
            reader
                .seek(SeekFrom::Start(bim_offset))
                .map_err(|e| format!("{path}: {e}"))?;
        }
        Ok(Self {
            path,
            reader,
            line_no: 0,
            remaining_sites,
        })
    }

    fn next_site(&mut self) -> Result<Option<BimSite>, String> {
        if self.remaining_sites == Some(0) {
            return Ok(None);
        }
        let mut line = String::new();
        loop {
            line.clear();
            if self
                .reader
                .read_line(&mut line)
                .map_err(|e| format!("{}: {e}", self.path))?
                == 0
            {
                return Ok(None);
            }
            self.line_no += 1;
            if !line.trim().is_empty() {
                break;
            }
        }
        let raw = line.trim_end();
        let columns = raw.split_whitespace().collect::<Vec<_>>();
        if columns.len() < 4 {
            return Err(format!(
                "malformed BIM line {}:{}: {raw}",
                self.path, self.line_no
            ));
        }
        let pos = columns[3].parse::<i64>().map_err(|e| {
            format!(
                "invalid BIM position at {}:{}: {e}",
                self.path, self.line_no
            )
        })?;
        if let Some(remaining) = self.remaining_sites.as_mut() {
            *remaining -= 1;
        }
        Ok(Some(BimSite {
            chrom: columns[0].to_string(),
            pos,
        }))
    }
}

struct PvarXpclrReader {
    path: PathBuf,
    reader: Box<dyn BufRead + Send>,
    line_no: usize,
    chrom_col: usize,
    pos_col: usize,
    id_col: usize,
    alt_col: usize,
    remaining_sites: Option<usize>,
}

impl PvarXpclrReader {
    fn open(
        prefix: &str,
        skip_sites: usize,
        remaining_sites: Option<usize>,
    ) -> Result<Self, String> {
        let norm = crate::pgen::normalize_pgen_prefix(prefix);
        let path = crate::pgen::pvar_path_for_prefix(&norm);
        let mut reader =
            if let Some(resident) = crate::gload::open_resident_variant_meta_reader(prefix)? {
                resident
            } else {
                crate::pgen::open_text_reader(&path)?
            };
        let mut line = String::new();
        let mut line_no = 0usize;
        let (chrom_col, pos_col, id_col, alt_col) = loop {
            line.clear();
            if reader
                .read_line(&mut line)
                .map_err(|e| format!("{}: {e}", path.display()))?
                == 0
            {
                return Err(format!("{}: missing #CHROM PVAR header", path.display()));
            }
            line_no += 1;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("##") {
                continue;
            }
            if trimmed.starts_with('#') {
                let cols = trimmed
                    .split_whitespace()
                    .map(|field| field.trim_start_matches('#').to_ascii_uppercase())
                    .collect::<Vec<_>>();
                let col_idx = |name: &str| {
                    cols.iter()
                        .position(|field| field == name)
                        .ok_or_else(|| format!("{}: PVAR header is missing {name}", path.display()))
                };
                let chrom = col_idx("CHROM")?;
                let pos = col_idx("POS")?;
                let id = col_idx("ID")?;
                let _ref_col = col_idx("REF")?;
                let alt = col_idx("ALT")?;
                break (chrom, pos, id, alt);
            }
            return Err(format!(
                "{}: PVAR data appears before #CHROM header",
                path.display()
            ));
        };
        let mut out = Self {
            path,
            reader,
            line_no,
            chrom_col,
            pos_col,
            id_col,
            alt_col,
            remaining_sites: None,
        };
        for _ in 0..skip_sites {
            if out.next_site()?.is_none() {
                return Err(format!(
                    "{}: PVAR ended while skipping to site {skip_sites}",
                    out.path.display()
                ));
            }
        }
        out.remaining_sites = remaining_sites;
        Ok(out)
    }

    fn next_site(&mut self) -> Result<Option<BimSite>, String> {
        if self.remaining_sites == Some(0) {
            return Ok(None);
        }
        let mut line = String::new();
        loop {
            line.clear();
            if self
                .reader
                .read_line(&mut line)
                .map_err(|e| format!("{}: {e}", self.path.display()))?
                == 0
            {
                return Ok(None);
            }
            self.line_no += 1;
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                break;
            }
        }
        let raw = line.trim_end();
        let columns = raw.split_whitespace().collect::<Vec<_>>();
        let needed = self
            .chrom_col
            .max(self.pos_col)
            .max(self.id_col)
            .max(self.alt_col);
        if columns.len() <= needed {
            return Err(format!(
                "malformed PVAR line {}:{}: {raw}",
                self.path.display(),
                self.line_no
            ));
        }
        let alt = columns[self.alt_col];
        if alt == "." || alt.contains(',') {
            return Err(format!(
                "{}:{}: only biallelic PGEN variants are supported; ALT={alt}",
                self.path.display(),
                self.line_no
            ));
        }
        let pos = columns[self.pos_col].parse::<i64>().map_err(|e| {
            format!(
                "invalid PVAR position at {}:{}: {e}",
                self.path.display(),
                self.line_no
            )
        })?;
        if let Some(remaining) = self.remaining_sites.as_mut() {
            *remaining -= 1;
        }
        Ok(Some(BimSite {
            chrom: columns[self.chrom_col].to_string(),
            pos,
        }))
    }
}

enum XpclrVariantReader {
    Bed(BimReader),
    Pgen(PvarXpclrReader),
}

impl XpclrVariantReader {
    fn open(
        prefix: &str,
        is_pgen: bool,
        site_start: usize,
        bim_offset: u64,
        remaining_sites: Option<usize>,
    ) -> Result<Self, String> {
        if is_pgen {
            Ok(Self::Pgen(PvarXpclrReader::open(
                prefix,
                site_start,
                remaining_sites,
            )?))
        } else {
            let bed_prefix = normalize_prefix(prefix);
            Ok(Self::Bed(BimReader::open_at(
                &bed_prefix,
                bim_offset,
                remaining_sites,
            )?))
        }
    }

    fn next_site(&mut self) -> Result<Option<BimSite>, String> {
        match self {
            Self::Bed(reader) => reader.next_site(),
            Self::Pgen(reader) => reader.next_site(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BimScanPlan {
    site_start: usize,
    n_sites: usize,
    bim_offset: u64,
}

fn scan_bim_range(
    prefix: &str,
    chrom_filter: Option<&str>,
    total_sites: usize,
    is_pgen: bool,
) -> Result<BimScanPlan, String> {
    let Some(target) = chrom_filter
        .map(str::trim)
        .filter(|chrom| !chrom.is_empty())
    else {
        return Ok(BimScanPlan {
            site_start: 0,
            n_sites: total_sites,
            bim_offset: 0,
        });
    };

    let target_norm = normalize_chrom_key(target);
    let matches_target = |chrom: &str| chrom == target || normalize_chrom_key(chrom) == target_norm;

    if is_pgen {
        let mut reader = PvarXpclrReader::open(prefix, 0, None)?;
        let mut site_idx = 0usize;
        let mut site_start = None::<usize>;
        let mut n_sites = 0usize;
        let mut left_target = false;
        while let Some(site) = reader.next_site()? {
            if site_idx >= total_sites {
                return Err(format!(
                    "PVAR contains more variants than PGEN: PVAR>{total_sites}"
                ));
            }
            if matches_target(&site.chrom) {
                if left_target {
                    return Err(format!(
                        "PVAR chromosome {target} reappears after a later chromosome; XP-CLR requires chromosome-sorted PVAR"
                    ));
                }
                if site_start.is_none() {
                    site_start = Some(site_idx);
                }
                n_sites += 1;
            } else if site_start.is_some() {
                left_target = true;
            }
            site_idx += 1;
        }
        if site_idx != total_sites {
            return Err(format!(
                "PGEN/PVAR variant count mismatch: PGEN={total_sites}, PVAR={site_idx}"
            ));
        }
        return Ok(BimScanPlan {
            site_start: site_start.unwrap_or(total_sites),
            n_sites,
            bim_offset: 0,
        });
    }

    let bed_prefix = normalize_prefix(prefix);
    let path = format!("{bed_prefix}.bim");
    let file = File::open(&path).map_err(|e| format!("{path}: {e}"))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut byte_offset = 0u64;
    let mut site_idx = 0usize;
    let mut site_start = None::<usize>;
    let mut bim_offset = None::<u64>;
    let mut n_sites = 0usize;
    let mut left_target = false;
    loop {
        line.clear();
        let bytes_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("{path}: {e}"))?;
        if bytes_read == 0 {
            break;
        }
        let line_start = byte_offset;
        byte_offset = byte_offset.saturating_add(bytes_read as u64);
        if line.trim().is_empty() {
            continue;
        }
        let chrom = line
            .split_whitespace()
            .next()
            .ok_or_else(|| format!("malformed BIM line {}:{}", path, site_idx + 1))?;
        if site_idx >= total_sites {
            return Err(format!(
                "BIM contains more variants than BED: BIM>{total_sites} at {}:{}",
                path,
                site_idx + 1
            ));
        }
        if matches_target(chrom) {
            if left_target {
                return Err(format!(
                    "BIM chromosome {target} reappears after a later chromosome; XP-CLR requires chromosome-sorted BIM"
                ));
            }
            if site_start.is_none() {
                site_start = Some(site_idx);
                bim_offset = Some(line_start);
            }
            n_sites += 1;
        } else if site_start.is_some() {
            left_target = true;
        }
        site_idx += 1;
    }
    if site_idx != total_sites {
        return Err(format!(
            "BED/BIM variant count mismatch: BED={total_sites}, BIM={site_idx}"
        ));
    }
    Ok(BimScanPlan {
        site_start: site_start.unwrap_or(total_sites),
        n_sites,
        bim_offset: bim_offset.unwrap_or(byte_offset),
    })
}

fn normalize_prefix(prefix: &str) -> String {
    let trimmed = prefix.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.ends_with(".bed") || lower.ends_with(".bim") || lower.ends_with(".fam") {
        trimmed[..trimmed.len() - 4].to_string()
    } else {
        trimmed.to_string()
    }
}

fn open_bed(prefix: &str) -> Result<BedInput, String> {
    let is_pgen = crate::pgen::path_uses_pgen(prefix);
    let fam = if is_pgen {
        crate::pgen::read_psam_fid_iids(prefix)?
            .into_iter()
            .map(|(fid, iid)| FamSample { fid, iid })
            .collect::<Vec<_>>()
    } else {
        let bed_prefix = normalize_prefix(prefix);
        read_fam(&format!("{bed_prefix}.fam"))?
    };
    let n_samples = fam.len();
    let reader = PackedBedSourceReader::open(prefix, n_samples)?;
    let n_sites = reader.n_snps();
    let bytes_per_snp = reader.bytes_per_snp();
    Ok(BedInput {
        reader,
        n_samples,
        n_sites,
        bytes_per_snp,
        fam,
        is_pgen,
    })
}

fn read_population(path: &str, fam: &[FamSample]) -> Result<Vec<usize>, String> {
    let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut by_key = HashMap::<(&str, &str), usize>::new();
    let mut by_iid = HashMap::<&str, Vec<usize>>::new();
    for (idx, sample) in fam.iter().enumerate() {
        by_key.insert((&sample.fid, &sample.iid), idx);
        by_iid.entry(&sample.iid).or_default().push(idx);
    }
    let mut selected = Vec::new();
    let mut seen = HashSet::new();
    for (line_no, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("{path}: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let columns = trimmed.split_whitespace().collect::<Vec<_>>();
        let sample_idx = if columns.len() >= 2 {
            by_key
                .get(&(columns[0], columns[1]))
                .copied()
                .ok_or_else(|| {
                    format!(
                        "{path}: sample FID/IID {} {} at line {} is absent from FAM",
                        columns[0],
                        columns[1],
                        line_no + 1
                    )
                })?
        } else {
            let matches = by_iid.get(columns[0]).ok_or_else(|| {
                format!(
                    "{path}: sample IID {} at line {} is absent from FAM",
                    columns[0],
                    line_no + 1
                )
            })?;
            if matches.len() != 1 {
                return Err(format!(
                    "{path}: IID {} at line {} is ambiguous; provide FID IID",
                    columns[0],
                    line_no + 1
                ));
            }
            matches[0]
        };
        if !seen.insert(sample_idx) {
            return Err(format!("{path}: duplicate sample at line {}", line_no + 1));
        }
        selected.push(sample_idx);
    }
    if selected.is_empty() {
        return Err(format!("{path}: no samples found"));
    }
    Ok(selected)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapFormat {
    Plink,
    Xpclr,
}

impl MapFormat {
    fn as_str(self) -> &'static str {
        match self {
            Self::Plink => "plink",
            Self::Xpclr => "xpclr",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapUnit {
    Auto,
    Centimorgan,
    Morgan,
}

impl MapUnit {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "cm" | "centimorgan" | "centimorgans" => Ok(Self::Centimorgan),
            "m" | "morgan" | "morgans" => Ok(Self::Morgan),
            other => Err(format!(
                "invalid map_unit '{other}': expected one of auto, cm, morgan"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Centimorgan => "cM",
            Self::Morgan => "Morgan",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MapAnchor {
    pos: i64,
    gdist_morgan: f64,
}

#[derive(Clone, Debug)]
struct ChromGeneticMap {
    anchors: Vec<MapAnchor>,
    extrap_rate_morgan_per_bp: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapLookupKind {
    Exact,
    Interpolated,
    ExtrapolatedLeft,
    ExtrapolatedRight,
    MissingChromFallback,
}

#[derive(Default)]
struct MapUsageCounters {
    exact: AtomicUsize,
    interpolated: AtomicUsize,
    extrapolated_left: AtomicUsize,
    extrapolated_right: AtomicUsize,
    missing_chrom_fallback: AtomicUsize,
}

impl MapUsageCounters {
    fn record(&self, kind: MapLookupKind) {
        match kind {
            MapLookupKind::Exact => {
                self.exact.fetch_add(1, AtomicOrdering::Relaxed);
            }
            MapLookupKind::Interpolated => {
                self.interpolated.fetch_add(1, AtomicOrdering::Relaxed);
            }
            MapLookupKind::ExtrapolatedLeft => {
                self.extrapolated_left.fetch_add(1, AtomicOrdering::Relaxed);
            }
            MapLookupKind::ExtrapolatedRight => {
                self.extrapolated_right.fetch_add(1, AtomicOrdering::Relaxed);
            }
            MapLookupKind::MissingChromFallback => {
                self.missing_chrom_fallback
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
    }
}

#[derive(Clone, Debug)]
struct GeneticMap {
    chroms: HashMap<String, ChromGeneticMap>,
    display_names: HashMap<String, String>,
    format: MapFormat,
    resolved_unit: MapUnit,
    n_anchors: usize,
    warnings: Vec<String>,
}

fn normalize_chrom_key(chrom: &str) -> String {
    let trimmed = chrom.trim();
    let stripped = trimmed
        .strip_prefix("chr")
        .or_else(|| trimmed.strip_prefix("CHR"))
        .or_else(|| trimmed.strip_prefix("Chr"))
        .unwrap_or(trimmed);
    stripped.to_ascii_lowercase()
}

fn is_chrom_header_token(token: &str) -> bool {
    matches!(
        token.trim().trim_start_matches('#').to_ascii_lowercase().as_str(),
        "chr" | "chrom" | "chromosome"
    )
}

fn parse_unit_header_token(token: &str) -> Option<MapUnit> {
    let raw = token.trim().trim_start_matches('#').to_ascii_lowercase();
    if raw.is_empty() {
        return None;
    }
    let stripped = raw.trim_matches(|c| matches!(c, '(' | ')' | '[' | ']'));
    if matches!(
        stripped,
        "cm" | "centimorgan"
            | "centimorgans"
            | "c_m"
            | "gdist_cm"
            | "genetic_cm"
            | "map_cm"
            | "pos_cm"
    ) || raw.ends_with("_cm")
        || raw.ends_with("(cm)")
        || raw.ends_with("[cm]")
    {
        return Some(MapUnit::Centimorgan);
    }
    if matches!(
        stripped,
        "m" | "morgan" | "morgans" | "gdist_m" | "genetic_m" | "map_m" | "pos_m"
    ) || raw.ends_with("_m")
        || raw.ends_with("(m)")
        || raw.ends_with("[m]")
    {
        return Some(MapUnit::Morgan);
    }
    None
}

fn is_snp_header_token(token: &str) -> bool {
    matches!(
        token.trim().trim_start_matches('#').to_ascii_lowercase().as_str(),
        "snp"
            | "snp_id"
            | "snpid"
            | "id"
            | "rsid"
            | "rs"
            | "variant"
            | "variant_id"
            | "marker"
            | "marker_id"
            | "name"
    )
}

fn is_pos_header_token(token: &str) -> bool {
    let raw = token.trim().trim_start_matches('#').to_ascii_lowercase();
    let stripped = raw.trim_matches(|c| matches!(c, '(' | ')' | '[' | ']'));
    matches!(
        stripped,
        "bp"
            | "pos"
            | "position"
            | "phys"
            | "phys_pos"
            | "physical_pos"
            | "physical_position"
            | "coord"
            | "basepair"
            | "base_pair"
            | "bp_pos"
            | "pos_bp"
    ) || raw.ends_with("_bp")
        || raw.ends_with("(bp)")
        || raw.ends_with("[bp]")
}

fn is_gdist_header_token(token: &str) -> bool {
    if parse_unit_header_token(token).is_some() {
        return true;
    }
    let raw = token.trim().trim_start_matches('#').to_ascii_lowercase();
    let stripped = raw.trim_matches(|c| matches!(c, '(' | ')' | '[' | ']'));
    matches!(
        stripped,
        "gdist"
            | "gd"
            | "gen"
            | "genetic"
            | "genetic_dist"
            | "genetic_distance"
            | "genetic_pos"
            | "genetic_position"
            | "map"
            | "dist"
            | "distance"
    )
}

fn parse_map_header_columns(cols: &[&str]) -> Option<(MapFormat, Option<MapUnit>)> {
    if cols.len() < 4 {
        return None;
    }
    if !is_gdist_header_token(cols[2]) || !is_pos_header_token(cols[3]) {
        return None;
    }
    if is_chrom_header_token(cols[0]) && is_snp_header_token(cols[1]) {
        return Some((MapFormat::Plink, parse_unit_header_token(cols[2])));
    }
    if is_snp_header_token(cols[0]) && is_chrom_header_token(cols[1]) {
        return Some((MapFormat::Xpclr, parse_unit_header_token(cols[2])));
    }
    None
}

fn looks_like_chrom_token(token: &str) -> bool {
    let s = token.trim();
    if s.is_empty() || s.contains(':') {
        return false;
    }
    let low = s.to_ascii_lowercase();
    if low.starts_with("rs") && low[2..].chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let core = low.strip_prefix("chr").unwrap_or(&low);
    if core.is_empty() {
        return false;
    }
    core.chars().all(|c| c.is_ascii_digit())
        || matches!(core, "x" | "y" | "z" | "w" | "m" | "mt" | "un" | "pt" | "chloroplast")
}

fn looks_like_snp_id_token(token: &str) -> bool {
    let s = token.trim();
    if s == "." || s.contains(':') {
        return true;
    }
    let low = s.to_ascii_lowercase();
    if low.starts_with("rs") && low.len() > 2 && low[2..].chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    // Common SNP IDs like `1_911587` or `1_911587_T_C`.
    if let Some((head, tail)) = s.split_once('_') {
        if looks_like_chrom_token(head)
            && tail
                .split('_')
                .next()
                .is_some_and(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()))
        {
            return true;
        }
    }
    false
}

fn detect_map_format(
    raw_rows: &[(String, String, f64, i64)],
    header_format: Option<MapFormat>,
    hint_chroms: &[String],
) -> MapFormat {
    if let Some(fmt) = header_format {
        return fmt;
    }
    if !hint_chroms.is_empty() {
        let hint_exact: HashSet<&str> = hint_chroms.iter().map(String::as_str).collect();
        let hint_norm: HashSet<String> = hint_chroms
            .iter()
            .map(|c| normalize_chrom_key(c))
            .collect();
        let mut col0_hits = 0usize;
        let mut col1_hits = 0usize;
        for (c0, c1, _, _) in raw_rows {
            if hint_exact.contains(c0.as_str()) || hint_norm.contains(&normalize_chrom_key(c0)) {
                col0_hits += 1;
            }
            if hint_exact.contains(c1.as_str()) || hint_norm.contains(&normalize_chrom_key(c1)) {
                col1_hits += 1;
            }
        }
        if col0_hits > 0 && col1_hits == 0 {
            return MapFormat::Plink;
        }
        if col1_hits > 0 && col0_hits == 0 {
            return MapFormat::Xpclr;
        }
    }

    let uniq0: HashSet<&str> = raw_rows.iter().map(|r| r.0.as_str()).collect();
    let uniq1: HashSet<&str> = raw_rows.iter().map(|r| r.1.as_str()).collect();
    if raw_rows.len() >= 4 {
        if uniq0.len() < uniq1.len() && uniq0.len().saturating_mul(2) <= raw_rows.len() {
            return MapFormat::Plink;
        }
        if uniq1.len() < uniq0.len() && uniq1.len().saturating_mul(2) <= raw_rows.len() {
            return MapFormat::Xpclr;
        }
    }

    let mut plink_score: i64 = 0;
    let mut xpclr_score: i64 = 0;
    for (c0, c1, _, _) in raw_rows.iter().take(256) {
        if looks_like_chrom_token(c0) {
            plink_score += 2;
        }
        if looks_like_snp_id_token(c1) {
            plink_score += 2;
        }
        if looks_like_chrom_token(c1) {
            xpclr_score += 2;
        }
        if looks_like_snp_id_token(c0) {
            xpclr_score += 2;
        }
    }
    if xpclr_score > plink_score {
        MapFormat::Xpclr
    } else {
        MapFormat::Plink
    }
}

impl GeneticMap {
    fn get_chrom(&self, chrom: &str) -> Option<&ChromGeneticMap> {
        let norm = normalize_chrom_key(chrom);
        self.chroms.get(&norm)
    }

    fn lookup(&self, chrom: &str, pos: i64, fallback_rrate: f64) -> (f64, MapLookupKind) {
        let Some(cmap) = self.get_chrom(chrom) else {
            return (pos as f64 * fallback_rrate, MapLookupKind::MissingChromFallback);
        };
        let anchors = &cmap.anchors;
        let first = anchors[0];
        if pos < first.pos {
            let g = first.gdist_morgan
                - cmap.extrap_rate_morgan_per_bp * (first.pos - pos) as f64;
            return (g, MapLookupKind::ExtrapolatedLeft);
        }
        let last = anchors[anchors.len() - 1];
        if pos > last.pos {
            let g = last.gdist_morgan
                + cmap.extrap_rate_morgan_per_bp * (pos - last.pos) as f64;
            return (g, MapLookupKind::ExtrapolatedRight);
        }
        let idx = anchors.partition_point(|anchor| anchor.pos < pos);
        if idx < anchors.len() && anchors[idx].pos == pos {
            return (anchors[idx].gdist_morgan, MapLookupKind::Exact);
        }
        let left = anchors[idx - 1];
        let right = anchors[idx];
        let span = (right.pos - left.pos) as f64;
        let frac = if span > 0.0 {
            (pos - left.pos) as f64 / span
        } else {
            0.0
        };
        let g = left.gdist_morgan + frac * (right.gdist_morgan - left.gdist_morgan);
        (g, MapLookupKind::Interpolated)
    }

    fn sample_chrom_names(&self, limit: usize) -> Vec<String> {
        let mut names = self.display_names.values().cloned().collect::<Vec<_>>();
        names.sort();
        names.truncate(limit);
        names
    }
}

fn read_genetic_map(
    path: &str,
    requested_unit: MapUnit,
    fallback_rrate: f64,
    hint_chroms: &[String],
) -> Result<GeneticMap, String> {
    let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut raw_rows: Vec<(String, String, f64, i64)> = Vec::new();
    let mut header_format: Option<MapFormat> = None;
    let mut header_unit: Option<MapUnit> = None;
    let mut saw_first_non_comment = false;

    for (line_no, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("{path}: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("##") {
            continue;
        }
        if trimmed.starts_with('#') {
            if !saw_first_non_comment {
                let cols = trimmed
                    .trim_start_matches('#')
                    .split_whitespace()
                    .collect::<Vec<_>>();
                // Only parse format/unit from a `#` line when all 4 columns match a real
                // map header (chrom, SNP, genetic distance, physical position), never from
                // arbitrary prose comments such as `# Chromosome 1 only (AGPv4)`.
                if let Some((fmt, unit)) = parse_map_header_columns(&cols) {
                    header_format = Some(fmt);
                    if unit.is_some() {
                        header_unit = unit;
                    }
                }
            }
            continue;
        }
        let columns = trimmed.split_whitespace().collect::<Vec<_>>();
        if columns.len() < 4 {
            return Err(format!("malformed map line {}: {}", line_no + 1, line));
        }
        let parsed_gdist = columns[2].parse::<f64>();
        let parsed_pos = columns[3].parse::<i64>();
        if !saw_first_non_comment {
            saw_first_non_comment = true;
            if parsed_gdist.is_err() || parsed_pos.is_err() {
                if let Some((fmt, unit)) = parse_map_header_columns(&columns) {
                    header_format = Some(fmt);
                    if unit.is_some() {
                        header_unit = unit;
                    }
                    continue;
                }
                let looks_like_generic_header = parsed_gdist.is_err()
                    && parsed_pos.is_err()
                    && !looks_like_chrom_token(columns[0])
                    && !looks_like_chrom_token(columns[1]);
                if looks_like_generic_header {
                    continue;
                }
            }
        }
        let genetic_distance = parsed_gdist
            .map_err(|e| format!("invalid genetic distance at {}:{}: {e}", path, line_no + 1))?;
        if !genetic_distance.is_finite() || genetic_distance < 0.0 {
            return Err(format!(
                "invalid genetic distance {genetic_distance} at {}:{}: must be finite and non-negative",
                path,
                line_no + 1
            ));
        }
        let position = parsed_pos
            .map_err(|e| format!("invalid map position at {}:{}: {e}", path, line_no + 1))?;
        if position < 0 {
            return Err(format!(
                "invalid map position {position} at {}:{}: must be non-negative",
                path,
                line_no + 1
            ));
        }
        raw_rows.push((
            columns[0].to_string(),
            columns[1].to_string(),
            genetic_distance,
            position,
        ));
    }
    if raw_rows.is_empty() {
        return Err(format!("{path}: no map records found"));
    }

    let format = detect_map_format(&raw_rows, header_format, hint_chroms);
    // Normalize chromosome names BEFORE grouping so aliases like `1` and `chr1`
    // in the same map file merge into a single anchor table.
    let mut by_chrom_raw: HashMap<String, Vec<(i64, f64)>> = HashMap::new();
    let mut display_names: HashMap<String, String> = HashMap::new();
    let mut alias_names: HashMap<String, Vec<String>> = HashMap::new();
    for (c0, c1, gdist, pos) in raw_rows {
        let raw_chrom = match format {
            MapFormat::Plink => c0,
            MapFormat::Xpclr => c1,
        };
        let norm_key = normalize_chrom_key(&raw_chrom);
        display_names
            .entry(norm_key.clone())
            .or_insert_with(|| raw_chrom.clone());
        let aliases = alias_names.entry(norm_key.clone()).or_default();
        if !aliases.iter().any(|existing| existing == &raw_chrom) {
            aliases.push(raw_chrom);
        }
        by_chrom_raw.entry(norm_key).or_default().push((pos, gdist));
    }

    let mut warnings: Vec<String> = Vec::new();
    let mut merged_alias_keys = alias_names
        .iter()
        .filter(|(_, aliases)| aliases.len() > 1)
        .map(|(k, _)| k.clone())
        .collect::<Vec<_>>();
    merged_alias_keys.sort();
    for norm_key in merged_alias_keys {
        if let Some(aliases) = alias_names.get(&norm_key) {
            warnings.push(format!(
                "genetic map merged chromosome aliases [{}] into normalized key '{}'",
                aliases.join(", "),
                norm_key
            ));
        }
    }

    let mut sorted_by_chrom: HashMap<String, Vec<(i64, f64)>> = HashMap::new();
    let mut chrom_rates_raw: Vec<f64> = Vec::new();
    let mut total_bp_span: i128 = 0;
    let mut max_gdist_raw: f64 = 0.0;

    for (norm_key, mut pts) in by_chrom_raw {
        let chrom_label = display_names
            .get(&norm_key)
            .map(String::as_str)
            .unwrap_or(&norm_key);
        let was_unsorted = pts.windows(2).any(|w| w[1].0 < w[0].0);
        if was_unsorted {
            warnings.push(format!(
                "genetic map chromosome {chrom_label} was not sorted by physical position; sorted automatically"
            ));
            pts.sort_by_key(|&(pos, _)| pos);
        }
        // Deduplicate identical physical positions and validate monotonic genetic distance.
        let mut dedup: Vec<(i64, f64)> = Vec::with_capacity(pts.len());
        let mut dup_conflict_reported = false;
        let mut i = 0usize;
        while i < pts.len() {
            let pos = pts[i].0;
            let mut g_min = pts[i].1;
            let mut g_max = pts[i].1;
            let mut g_sum = pts[i].1;
            let mut count = 1usize;
            i += 1;
            while i < pts.len() && pts[i].0 == pos {
                let g = pts[i].1;
                g_min = g_min.min(g);
                g_max = g_max.max(g);
                g_sum += g;
                count += 1;
                i += 1;
            }
            if count > 1 && (g_max - g_min) > 1.0e-6 && !dup_conflict_reported {
                dup_conflict_reported = true;
                warnings.push(format!(
                    "genetic map chromosome {chrom_label} has duplicate positions with differing genetic distances (e.g. pos={pos}); averaged"
                ));
            }
            let g_val = g_sum / count as f64;
            if let Some(&(prev_pos, prev_g)) = dedup.last() {
                if g_val + 1.0e-6 < prev_g {
                    return Err(format!(
                        "{path}: non-monotonic genetic map on chromosome {chrom_label}: pos {pos} has genetic distance {g_val} < previous {prev_g} at pos {prev_pos}"
                    ));
                }
                dedup.push((pos, g_val.max(prev_g)));
            } else {
                dedup.push((pos, g_val));
            }
        }
        if let (Some(&first), Some(&last)) = (dedup.first(), dedup.last()) {
            max_gdist_raw = max_gdist_raw.max(last.1);
            let bp_span = last.0.saturating_sub(first.0);
            let g_span = last.1 - first.1;
            if bp_span > 0 && g_span > 0.0 {
                chrom_rates_raw.push(g_span / bp_span as f64);
                total_bp_span += i128::from(bp_span);
            }
        }
        sorted_by_chrom.insert(norm_key, dedup);
    }

    chrom_rates_raw.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let median_rate_raw = if chrom_rates_raw.is_empty() {
        0.0
    } else {
        chrom_rates_raw[chrom_rates_raw.len() / 2]
    };

    // Precedence: explicit -map-unit > header column unit > format default (PLINK=cM, XP-CLR=Morgan).
    // Numeric heuristics are advisory warnings only and never silently rescale distances.
    let resolved_unit = match requested_unit {
        MapUnit::Centimorgan => MapUnit::Centimorgan,
        MapUnit::Morgan => MapUnit::Morgan,
        MapUnit::Auto => header_unit.unwrap_or(match format {
            MapFormat::Plink => MapUnit::Centimorgan,
            MapFormat::Xpclr => MapUnit::Morgan,
        }),
    };
    match resolved_unit {
        MapUnit::Centimorgan => {
            if max_gdist_raw > 0.0
                && max_gdist_raw <= 5.0
                && total_bp_span >= 50_000_000
                && median_rate_raw < 2.0e-8
            {
                warnings.push(
                    "genetic map values are very small for cM over a large physical span; verify whether values are in Morgans (pass -map-unit morgan if so)"
                        .to_string(),
                );
            }
        }
        MapUnit::Morgan => {
            if max_gdist_raw > 15.0 || (total_bp_span >= 1_000_000 && median_rate_raw > 1.0e-7) {
                warnings.push(
                    "genetic map values appear large for Morgans; verify whether values are in cM (pass -map-unit cm if so)"
                        .to_string(),
                );
            }
        }
        MapUnit::Auto => {}
    }

    let unit_scale = match resolved_unit {
        MapUnit::Centimorgan => 0.01,
        MapUnit::Morgan | MapUnit::Auto => 1.0,
    };

    let mut global_g_span = 0.0f64;
    let mut global_bp_span = 0.0f64;
    for pts in sorted_by_chrom.values() {
        if let (Some(&first), Some(&last)) = (pts.first(), pts.last()) {
            let bp_span = (last.0 - first.0) as f64;
            let g_span = (last.1 - first.1) * unit_scale;
            if bp_span > 0.0 && g_span > 0.0 {
                global_g_span += g_span;
                global_bp_span += bp_span;
            }
        }
    }
    let global_rate = if global_bp_span > 0.0 && global_g_span > 0.0 {
        global_g_span / global_bp_span
    } else {
        fallback_rrate
    };

    let mut chroms = HashMap::with_capacity(sorted_by_chrom.len());
    let mut n_anchors = 0usize;
    for (norm_key, pts) in sorted_by_chrom {
        let chrom_label = display_names
            .get(&norm_key)
            .map(String::as_str)
            .unwrap_or(&norm_key);
        let anchors = pts
            .into_iter()
            .map(|(pos, g_raw)| MapAnchor {
                pos,
                gdist_morgan: g_raw * unit_scale,
            })
            .collect::<Vec<_>>();
        n_anchors += anchors.len();
        let chrom_rate = if anchors.len() >= 2 {
            let first = anchors[0];
            let last = anchors[anchors.len() - 1];
            let bp_span = (last.pos - first.pos) as f64;
            let g_span = last.gdist_morgan - first.gdist_morgan;
            if bp_span > 0.0 && g_span > 0.0 {
                g_span / bp_span
            } else {
                global_rate
            }
        } else {
            global_rate
        };
        if chrom_rate > 1.0e-5 {
            warnings.push(format!(
                "genetic map chromosome {chrom_label} has unusually high average recombination rate ({:.3e} Morgan/bp); verify map units and reference genome build",
                chrom_rate
            ));
        }
        chroms.insert(
            norm_key,
            ChromGeneticMap {
                anchors,
                extrap_rate_morgan_per_bp: chrom_rate,
            },
        );
    }

    Ok(GeneticMap {
        chroms,
        display_names,
        format,
        resolved_unit,
        n_anchors,
        warnings,
    })
}

fn select_sites_seeded(sites: &[usize], maxsnps: usize, seed: u64) -> Vec<usize> {
    if sites.len() <= maxsnps {
        return sites.to_vec();
    }
    if maxsnps == 0 {
        return Vec::new();
    }
    if maxsnps == 1 {
        return vec![sites[sites.len() / 2]];
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut selected = sample_indices(&mut rng, sites.len(), maxsnps)
        .into_iter()
        .map(|idx| sites[idx])
        .collect::<Vec<_>>();
    selected.sort_unstable();
    selected
}

#[inline]
fn window_seed(seed: u64, chrom_idx: usize, start: i64, stop: i64) -> u64 {
    let mut value = seed ^ (chrom_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value ^= (start as u64).rotate_left(17);
    value ^= (stop as u64).rotate_right(11);
    // SplitMix64 finalizer; the mapping is deterministic and independent of
    // Rayon scheduling.
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn compute_window_work(
    work: &XpclrWindowWork,
    omega: f64,
    ld_cutoff: f64,
    minsnps: usize,
    chrom: &str,
) -> RawWindowResult {
    let n_snps = work.sites.len();
    let n_snps_avail = work.n_snps_avail;
    if n_snps < minsnps {
        return RawWindowResult {
            chrom: chrom.to_string(),
            start: work.start,
            stop: work.stop,
            pos_start: 0,
            pos_stop: 0,
            n_snps,
            n_snps_avail,
            model_l: f64::NAN,
            null_l: f64::NAN,
            sel_coef: f64::NAN,
        };
    }

    let pos_start = work.sites[0].pos;
    let pos_stop = work.sites.last().unwrap().pos;
    let mean_gdist = work
        .sites
        .iter()
        .map(|site| site.genetic_distance)
        .sum::<f64>()
        / work.sites.len() as f64;
    let weights = determine_weights_for_sites(&work.sites, ld_cutoff);
    let rows = work
        .sites
        .iter()
        .zip(weights.iter().copied())
        .map(|(site, weight)| {
            (
                site.alt1,
                site.calls1 * 2,
                (site.genetic_distance - mean_gdist).abs(),
                site.q2,
                weight,
            )
        })
        .collect::<Vec<_>>();
    let null_l = work
        .sites
        .iter()
        .zip(weights.iter())
        .map(|(site, &weight)| weight * site.null_likelihood)
        .sum::<f64>();
    let (model_l, _, sel_coef) = calculate_xpclr(&rows, omega, null_l);
    RawWindowResult {
        chrom: chrom.to_string(),
        start: work.start,
        stop: work.stop,
        pos_start,
        pos_stop,
        n_snps,
        n_snps_avail,
        model_l,
        null_l,
        sel_coef,
    }
}

fn scan_site_counts(
    row: &[u8],
    n_samples: usize,
    bim: &BimSite,
    pop1_mask: &SampleMask,
    pop2_mask: &SampleMask,
    pop2_indices: &[usize],
    map: Option<&GeneticMap>,
    map_counters: Option<&MapUsageCounters>,
    rrate: f64,
    omega: Option<f64>,
    decode_dosages: bool,
    alt_is_11: bool,
) -> Result<Option<SiteCounts>, String> {
    let (alt1, calls1) = count_population_bitwise(row, n_samples, pop1_mask, alt_is_11);
    let (alt2, calls2) = count_population_bitwise(row, n_samples, pop2_mask, alt_is_11);
    if calls1 == 0 || calls2 == 0 {
        return Ok(None);
    }
    let total2 = calls2 * 2;
    // Match xpclr's biallelic, non-fixed, non-singleton pop2 filter.
    if alt2 == 0 || alt2 == total2 || alt2 == 1 || alt2 + 1 == total2 {
        return Ok(None);
    }
    let q2 = alt2 as f64 / total2 as f64;
    let genetic_distance = if let Some(gmap) = map {
        if let Some(counters) = map_counters {
            let (gdist, kind) = gmap.lookup(&bim.chrom, bim.pos, rrate);
            counters.record(kind);
            gdist
        } else {
            0.0
        }
    } else {
        bim.pos as f64 * rrate
    };
    let null_likelihood = omega.map(|omega| {
        let variance = omega * q2 * (1.0 - q2);
        chen_likelihood((alt1, calls1 * 2, 1.0, q2, variance))
    });
    let dosages = if decode_dosages {
        let mut dosages = vec![0i8; pop2_indices.len()];
        decode_population_into(row, pop2_indices, &mut dosages, alt_is_11);
        dosages
    } else {
        Vec::new()
    };
    Ok(Some(SiteCounts {
        pos: bim.pos,
        alt1,
        calls1,
        q2,
        genetic_distance,
        null_likelihood: null_likelihood.unwrap_or(f64::NAN),
        dosages,
    }))
}

fn scan_block_sites(
    block_payload: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    block_sites: &[BimSite],
    pop1_mask: &SampleMask,
    pop2_mask: &SampleMask,
    pop2_indices: &[usize],
    map: Option<&GeneticMap>,
    map_counters: Option<&MapUsageCounters>,
    rrate: f64,
    omega: Option<f64>,
    decode_dosages: bool,
    alt_is_11: bool,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Vec<Result<Option<SiteCounts>, String>> {
    debug_assert_eq!(block_payload.len(), block_sites.len() * bytes_per_snp);
    let scan = || {
        block_sites
            .par_iter()
            .enumerate()
            .map(|(offset, bim)| {
                let row = &block_payload[offset * bytes_per_snp..(offset + 1) * bytes_per_snp];
                scan_site_counts(
                    row,
                    n_samples,
                    bim,
                    pop1_mask,
                    pop2_mask,
                    pop2_indices,
                    map,
                    map_counters,
                    rrate,
                    omega,
                    decode_dosages,
                    alt_is_11,
                )
            })
            .collect::<Vec<_>>()
    };
    match pool {
        Some(pool) => pool.install(scan),
        None => scan(),
    }
}

fn finish_xpclr_chrom_pipeline(
    pipeline: &mut XpclrWindowPipeline,
    pool: &rayon::ThreadPool,
    accumulator: &mut Option<XpclrWindowAccumulator>,
    max_pos: i64,
    window: i64,
    step: i64,
    maxsnps: usize,
    sample_seed: u64,
    chrom_idx: usize,
    spool: &mut XpclrRawSpool,
    writer: &mut BufWriter<File>,
    omega: f64,
    ld_cutoff: f64,
    minsnps: usize,
    chrom: &str,
    output: &str,
) -> Result<(usize, usize), String> {
    if let Some(mut accumulator) = accumulator.take() {
        for work in accumulator.finish(max_pos, window, step, maxsnps, sample_seed, chrom_idx) {
            pipeline.submit(pool, work, omega, ld_cutoff, minsnps, chrom, spool)?;
        }
    }
    pipeline.drain_all(spool)?;
    spool.finalize(writer, chrom, output)
}

fn emit_map_report_callback(
    callback: Option<&Py<PyAny>>,
    report_json: &str,
) -> Result<(), String> {
    if let Some(cb) = callback {
        Python::attach(|py| -> PyResult<()> {
            cb.call1(py, (report_json,))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn run_xpclr(
    prefix: &str,
    pop1_path: &str,
    pop2_path: &str,
    map_path: Option<&str>,
    map_unit: &str,
    chrom_filter: Option<&str>,
    output: &str,
    window: i64,
    step: i64,
    maxsnps: usize,
    minsnps: usize,
    ld_cutoff: f64,
    rrate: f64,
    sample_seed: u64,
    threads: usize,
    progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    report_callback: Option<&Py<PyAny>>,
) -> Result<(usize, usize), String> {
    if window <= 0 || step <= 0 {
        return Err("window and step must be positive".to_string());
    }
    if maxsnps == 0 || minsnps < 2 {
        return Err("maxsnps must be positive and minsnps must be at least 2".to_string());
    }
    if !(0.0..=1.0).contains(&ld_cutoff) {
        return Err("ld cutoff must be between 0 and 1".to_string());
    }
    if !rrate.is_finite() || rrate < 0.0 {
        return Err("rrate must be finite and non-negative".to_string());
    }
    let requested_map_unit = MapUnit::parse(map_unit)?;
    let mut input = open_bed(prefix)?;
    if input.n_samples != input.fam.len() {
        return Err("genotype sample metadata length mismatch".to_string());
    }
    let pop1 = read_population(pop1_path, &input.fam)?;
    let pop2 = read_population(pop2_path, &input.fam)?;
    let pop1_set = pop1.iter().copied().collect::<HashSet<_>>();
    if pop2.iter().any(|idx| pop1_set.contains(idx)) {
        return Err("pop1 and pop2 contain overlapping samples".to_string());
    }
    let pop1_mask = sample_mask(&pop1, input.n_samples)?;
    let pop2_mask = sample_mask(&pop2, input.n_samples)?;

    let scan_plan = scan_bim_range(prefix, chrom_filter, input.n_sites, input.is_pgen)?;
    let scan_sites = scan_plan.n_sites;
    let check_full_exhaustion = chrom_filter.map(str::trim).map_or(true, str::is_empty);
    let remaining_sites = (!check_full_exhaustion).then_some(scan_sites);

    let map = match map_path.map(str::trim).filter(|path| !path.is_empty()) {
        Some(path) => {
            let mut hint_chroms: Vec<String> = Vec::new();
            if let Some(target) = chrom_filter.map(str::trim).filter(|c| !c.is_empty()) {
                hint_chroms.push(target.to_string());
            } else if scan_sites > 0 {
                if let Ok(mut probe) = XpclrVariantReader::open(
                    prefix,
                    input.is_pgen,
                    scan_plan.site_start,
                    scan_plan.bim_offset,
                    Some(1),
                ) {
                    if let Ok(Some(first_site)) = probe.next_site() {
                        hint_chroms.push(first_site.chrom);
                    }
                }
            }
            Some(read_genetic_map(
                path,
                requested_map_unit,
                rrate,
                &hint_chroms,
            )?)
        }
        None => None,
    };
    let map_counters = MapUsageCounters::default();

    // XP-CLR uses the same exact Rayon worker budget for the site scan and
    // the window pipeline.  The Python wrapper validates positive `-t`, while
    // the direct Rust/PyO3 API historically allowed zero to mean "default";
    // make that case deterministic and serial rather than silently falling
    // back to an unrelated global pool.
    let effective_threads = threads.max(1);
    let pool = get_cached_pool(effective_threads)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "XP-CLR failed to create its Rayon thread pool".to_string())?;
    let progress_step = progress_step(scan_sites, progress_every);
    let mut next_progress = progress_step;
    if progress_callback.is_some() {
        emit_progress_callback(progress_callback, 0, 0, scan_sites)?;
    }

    // Pass 1: stream BIM/PVAR + BED/PGEN once to estimate the global omega.
    // No per-site metadata or window index is retained.
    let mut bim_reader = XpclrVariantReader::open(
        prefix,
        input.is_pgen,
        scan_plan.site_start,
        scan_plan.bim_offset,
        remaining_sites,
    )?;
    let mut omega_sum = 0.0;
    let mut omega_sites = 0usize;
    let mut usable_sites = 0usize;
    let mut pass1_chroms: Vec<String> = Vec::new();
    let mut pass1_chrom_set: HashSet<String> = HashSet::new();
    let mut block_start = 0usize;
    while block_start < scan_sites {
        let block_len = (scan_sites - block_start).min(XPCLR_BLOCK_SITES);
        let abs_start = scan_plan.site_start + block_start;
        let mut block_payload = vec![0u8; block_len * input.bytes_per_snp];
        let got = input
            .reader
            .read_source_block(abs_start, block_len, &mut block_payload)?;
        if got != block_len {
            return Err(format!(
                "genotype reader returned {got} rows; expected {block_len} starting at {abs_start}"
            ));
        }
        let block_sites = (0..block_len)
            .map(|_| {
                bim_reader.next_site()?.ok_or_else(|| {
                    "BIM/PVAR ended before all variants during XP-CLR omega scan".to_string()
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let block_results = scan_block_sites(
            &block_payload,
            input.bytes_per_snp,
            input.n_samples,
            &block_sites,
            &pop1_mask,
            &pop2_mask,
            &pop2,
            map.as_ref(),
            None,
            rrate,
            None,
            false,
            input.is_pgen,
            Some(&pool),
        );
        for (bim, result) in block_sites.iter().zip(block_results) {
            let Some(site) = result? else { continue };
            if pass1_chrom_set.insert(bim.chrom.clone()) {
                pass1_chroms.push(bim.chrom.clone());
            }
            let q1 = site.alt1 as f64 / (site.calls1 * 2) as f64;
            let denominator = site.q2 * (1.0 - site.q2);
            omega_sum += (q1 - site.q2).powi(2) / denominator;
            omega_sites += 1;
            usable_sites += 1;
        }
        if progress_callback.is_some()
            && (block_start + block_len >= next_progress || block_start + block_len == scan_sites)
        {
            let done = block_start + block_len;
            emit_progress_callback(progress_callback, 0, done, scan_sites)?;
            while next_progress <= done {
                next_progress = next_progress.saturating_add(progress_step);
            }
        }
        block_start += block_len;
    }
    if check_full_exhaustion && bim_reader.next_site()?.is_some() {
        return Err(format!(
            "genotype/variant count mismatch during XP-CLR omega scan: genotypes={}",
            input.n_sites
        ));
    }
    if usable_sites == 0 || omega_sites == 0 {
        return Err("no usable biallelic sites remain after XP-CLR filtering".to_string());
    }
    if let Some(gmap) = map.as_ref() {
        if !pass1_chroms.iter().any(|c| gmap.get_chrom(c).is_some()) {
            let geno_sample = pass1_chroms
                .iter()
                .take(5)
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            let map_sample = gmap.sample_chrom_names(5).join(", ");
            return Err(format!(
                "genetic map has no chromosomes matching genotype input (genotype chroms: [{geno_sample}], map chroms: [{map_sample}])"
            ));
        }
    }
    let omega = omega_sum / omega_sites as f64;

    if progress_callback.is_some() {
        emit_progress_callback(progress_callback, 0, scan_sites, scan_sites)?;
        emit_progress_callback(progress_callback, 1, 0, scan_sites)?;
        next_progress = progress_step;
    }

    let output_path = Path::new(output);
    if let Some(parent) = output_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let file = File::create(output).map_err(|e| format!("{output}: {e}"))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{XPCLR_HEADER}").map_err(|e| format!("{output}: {e}"))?;
    let mut chrom_pos_ranges: Vec<(String, i64, i64)> = Vec::new();
    let (total_windows, valid) = {
        // Keep only a bounded number of window payloads in the Rayon task
        // graph.  The producer can continue decoding while workers calculate;
        // once the bound is reached it drains one completed result, which is
        // both backpressure and dynamic scheduling for uneven windows.
        let max_in_flight = effective_threads.saturating_mul(4).max(32);
        let mut pipeline = XpclrWindowPipeline::new(max_in_flight);
        let mut valid = 0usize;
        let mut total_windows = 0usize;
        let mut bim_reader = XpclrVariantReader::open(
            prefix,
            input.is_pgen,
            scan_plan.site_start,
            scan_plan.bim_offset,
            remaining_sites,
        )?;
        let mut current_chrom = None::<String>;
        let mut current_chrom_idx = 0usize;
        let mut seen_chromosome = false;
        let mut completed_chroms = HashSet::<String>::new();
        let mut accumulator = None::<XpclrWindowAccumulator>;
        let mut min_pos = i64::MAX;
        let mut max_pos = 0i64;
        let mut last_pos = None::<i64>;
        let mut spool = None::<XpclrRawSpool>;

        let mut block_start = 0usize;
        while block_start < scan_sites {
            let block_len = (scan_sites - block_start).min(XPCLR_BLOCK_SITES);
            let abs_start = scan_plan.site_start + block_start;
            let mut block_payload = vec![0u8; block_len * input.bytes_per_snp];
            let got = input
                .reader
                .read_source_block(abs_start, block_len, &mut block_payload)?;
            if got != block_len {
                return Err(format!(
                    "genotype reader returned {got} rows; expected {block_len} starting at {abs_start}"
                ));
            }
            let block_sites = (0..block_len)
                .map(|_| {
                    bim_reader.next_site()?.ok_or_else(|| {
                        "BIM/PVAR ended before all variants during XP-CLR scan".to_string()
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            let block_results = scan_block_sites(
                &block_payload,
                input.bytes_per_snp,
                input.n_samples,
                &block_sites,
                &pop1_mask,
                &pop2_mask,
                &pop2,
                map.as_ref(),
                map.as_ref().map(|_| &map_counters),
                rrate,
                Some(omega),
                true,
                input.is_pgen,
                Some(&pool),
            );
            for (bim, result) in block_sites.into_iter().zip(block_results) {
                let Some(site) = result? else { continue };
                let site_chrom = bim.chrom.clone();
                if current_chrom.as_deref() != Some(site_chrom.as_str()) {
                    if let Some(chrom) = current_chrom.take() {
                        chrom_pos_ranges.push((chrom.clone(), min_pos, max_pos));
                        let mut chrom_spool = spool.take().ok_or_else(|| {
                            "internal XP-CLR error: missing chromosome spool".to_string()
                        })?;
                        let (count, chrom_valid) = finish_xpclr_chrom_pipeline(
                            &mut pipeline,
                            &pool,
                            &mut accumulator,
                            max_pos,
                            window,
                            step,
                            maxsnps,
                            sample_seed,
                            current_chrom_idx,
                            &mut chrom_spool,
                            &mut writer,
                            omega,
                            ld_cutoff,
                            minsnps,
                            &chrom,
                            output,
                        )?;
                        total_windows += count;
                        valid += chrom_valid;
                        completed_chroms.insert(chrom);
                    }
                    if completed_chroms.contains(&site_chrom) {
                        return Err(format!(
                            "BIM chromosome {} reappears after a later chromosome; XP-CLR requires chromosome-sorted BIM",
                            site_chrom
                        ));
                    }
                    current_chrom = Some(site_chrom.clone());
                    if seen_chromosome {
                        current_chrom_idx += 1;
                    }
                    seen_chromosome = true;
                    accumulator = Some(XpclrWindowAccumulator::new());
                    spool = Some(XpclrRawSpool::new(output_path, current_chrom_idx)?);
                    min_pos = i64::MAX;
                    max_pos = 0;
                    last_pos = None;
                }
                if last_pos.is_some_and(|previous| site.pos < previous) {
                    return Err(format!(
                        "BIM positions are not sorted within chromosome {}",
                        site_chrom
                    ));
                }
                last_pos = Some(site.pos);
                min_pos = min_pos.min(site.pos);
                max_pos = max_pos.max(site.pos);
                let emitted = accumulator.as_mut().unwrap().push(
                    site,
                    window,
                    step,
                    maxsnps,
                    sample_seed,
                    current_chrom_idx,
                );
                let chrom = current_chrom.as_deref().unwrap().to_string();
                for work in emitted {
                    pipeline.submit(
                        &pool,
                        work,
                        omega,
                        ld_cutoff,
                        minsnps,
                        &chrom,
                        spool.as_mut().ok_or_else(|| {
                            "internal XP-CLR error: missing chromosome spool".to_string()
                        })?,
                    )?;
                }
            }
            if progress_callback.is_some()
                && (block_start + block_len >= next_progress
                    || block_start + block_len == scan_sites)
            {
                let done = block_start + block_len;
                let progress_done = if done == scan_sites {
                    done.saturating_sub(1)
                } else {
                    done
                };
                emit_progress_callback(progress_callback, 1, progress_done, scan_sites)?;
                while next_progress <= done {
                    next_progress = next_progress.saturating_add(progress_step);
                }
            }
            block_start += block_len;
        }
        if check_full_exhaustion && bim_reader.next_site()?.is_some() {
            return Err(format!(
                "genotype/variant count mismatch during XP-CLR scan: genotypes={}",
                input.n_sites
            ));
        }
        if let Some(chrom) = current_chrom.take() {
            chrom_pos_ranges.push((chrom.clone(), min_pos, max_pos));
            let mut chrom_spool = spool
                .take()
                .ok_or_else(|| "internal XP-CLR error: missing chromosome spool".to_string())?;
            let (count, chrom_valid) = finish_xpclr_chrom_pipeline(
                &mut pipeline,
                &pool,
                &mut accumulator,
                max_pos,
                window,
                step,
                maxsnps,
                sample_seed,
                current_chrom_idx,
                &mut chrom_spool,
                &mut writer,
                omega,
                ld_cutoff,
                minsnps,
                &chrom,
                output,
            )?;
            total_windows += count;
            valid += chrom_valid;
        }
        (total_windows, valid)
    };
    writer.flush().map_err(|e| format!("{output}: {e}"))?;

    if let Some(gmap) = map.as_ref() {
        let exact = map_counters.exact.load(AtomicOrdering::Relaxed);
        let interpolated = map_counters.interpolated.load(AtomicOrdering::Relaxed);
        let extrap_left = map_counters.extrapolated_left.load(AtomicOrdering::Relaxed);
        let extrap_right = map_counters.extrapolated_right.load(AtomicOrdering::Relaxed);
        let missing_fallback = map_counters
            .missing_chrom_fallback
            .load(AtomicOrdering::Relaxed);

        let mut warnings = gmap.warnings.clone();
        let mut mapped_chroms = 0usize;
        let mut missing_chroms: Vec<String> = Vec::new();
        for (chrom, _geno_min, geno_max) in &chrom_pos_ranges {
            if let Some(cmap) = gmap.get_chrom(chrom) {
                mapped_chroms += 1;
                if let Some(last_anchor) = cmap.anchors.last() {
                    let map_max = last_anchor.pos;
                    if map_max > geno_max.saturating_add(1_000_000)
                        && (map_max as f64) > (*geno_max as f64) * 1.15
                    {
                        warnings.push(format!(
                            "chromosome {chrom}: genetic map extends significantly beyond genotype max pos (map_max={map_max} vs geno_max={geno_max}); verify reference genome build"
                        ));
                    } else if *geno_max > map_max.saturating_add(1_000_000)
                        && (*geno_max as f64) > (map_max as f64) * 1.5
                    {
                        warnings.push(format!(
                            "chromosome {chrom}: genotype coordinates extend significantly beyond genetic map (geno_max={geno_max} vs map_max={map_max}); verify reference genome build or map coverage"
                        ));
                    }
                }
            } else {
                missing_chroms.push(chrom.clone());
            }
        }
        if mapped_chroms == 0 && !chrom_pos_ranges.is_empty() {
            let geno_sample = chrom_pos_ranges
                .iter()
                .take(5)
                .map(|(c, _, _)| c.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let map_sample = gmap.sample_chrom_names(5).join(", ");
            return Err(format!(
                "genetic map has no chromosomes matching genotype input (genotype chroms: [{geno_sample}], map chroms: [{map_sample}])"
            ));
        }
        if !missing_chroms.is_empty() {
            warnings.push(format!(
                "genetic map is missing {} chromosome(s) ({}); fell back to physical distance * rrate ({:.3e}) for {} site(s)",
                missing_chroms.len(),
                missing_chroms.join(", "),
                rrate,
                missing_fallback
            ));
        }
        let extrap_total = extrap_left + extrap_right;
        let mapped_sites = exact + interpolated + extrap_total;
        if mapped_sites > 0
            && extrap_total >= 100
            && (extrap_total as f64 / mapped_sites as f64) > 0.20
        {
            warnings.push(format!(
                "{extrap_total}/{mapped_sites} ({:.1}%) mapped sites were extrapolated outside anchor bounds; verify map coverage and reference genome build",
                100.0 * extrap_total as f64 / mapped_sites as f64
            ));
        }
        if report_callback.is_some() {
            let report = serde_json::json!({
                "format": gmap.format.as_str(),
                "unit": gmap.resolved_unit.as_str(),
                "n_anchors": gmap.n_anchors,
                "n_chroms": gmap.chroms.len(),
                "exact_sites": exact,
                "interpolated_sites": interpolated,
                "extrapolated_left": extrap_left,
                "extrapolated_right": extrap_right,
                "missing_chrom_fallback_sites": missing_fallback,
                "warnings": warnings,
            });
            emit_map_report_callback(report_callback, &report.to_string())?;
        }
    }

    if progress_callback.is_some() {
        emit_progress_callback(progress_callback, 1, scan_sites, scan_sites)?;
    }
    Ok((total_windows, valid))
}

#[pyfunction]
#[pyo3(signature = (prefix, pop1, pop2, output, map_path=None, chrom=None, window=50000, step=50000, maxsnps=600, minsnps=10, ld_cutoff=0.95, rrate=1e-8, seed=42, threads=0, progress_callback=None, progress_every=0, map_unit="auto", report_callback=None))]
pub fn xpclr_bed_to_tsv(
    py: Python<'_>,
    prefix: String,
    pop1: String,
    pop2: String,
    output: String,
    map_path: Option<String>,
    chrom: Option<String>,
    window: i64,
    step: i64,
    maxsnps: usize,
    minsnps: usize,
    ld_cutoff: f64,
    rrate: f64,
    seed: u64,
    threads: usize,
    progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    map_unit: &str,
    report_callback: Option<Py<PyAny>>,
) -> PyResult<(usize, usize)> {
    let map_unit_owned = map_unit.to_string();
    py.detach(move || {
        run_xpclr(
            &prefix,
            &pop1,
            &pop2,
            map_path.as_deref(),
            &map_unit_owned,
            chrom.as_deref(),
            &output,
            window,
            step,
            maxsnps,
            minsnps,
            ld_cutoff,
            rrate,
            seed,
            threads,
            progress_callback.as_ref(),
            progress_every,
            report_callback.as_ref(),
        )
    })
    .map_err(map_err_string_to_py)
}

#[cfg(test)]
mod tests {
    use super::{
        calculate_xpclr, chen_likelihood, determine_c, determine_omega, determine_weights_flat,
        normalize_scores, select_sites_seeded, window_starts,
    };

    #[test]
    fn xpclr_reference_defaults_and_window_contract_are_stable() {
        assert_eq!(determine_c(0.0, 0.0), 1.0);
        assert_eq!(determine_c(0.01, 0.001), 1.0);
        assert!((determine_omega(&[0.25, 0.5], &[0.2, 0.4]) - 0.028645833333333332).abs() < 1e-12);
        assert_eq!(window_starts(1, 101, 50, 50), vec![(1, 50), (51, 100)]);
        let value = chen_likelihood((2, 8, 1.0, 0.25, 0.03125 * 0.25));
        assert!(value.is_finite());
    }

    #[test]
    fn xpclr_normalization_ignores_nan_windows() {
        let values = normalize_scores(&[1.0, 2.0, f64::NAN, 3.0]);
        assert!(values[2].is_nan());
        assert!((values[0] + 1.224744871391589).abs() < 1e-12);
        assert!(values[1].abs() < 1e-12);
        assert!((values[3] - 1.224744871391589).abs() < 1e-12);
    }

    #[test]
    fn xpclr_uses_a_precomputed_null_likelihood() {
        let rows = [(2, 8, 0.0, 0.25, 1.0)];
        let supplied_null = 12.5;
        let (_, null_likelihood, _) = calculate_xpclr(&rows, 0.03125, supplied_null);
        assert_eq!(null_likelihood, supplied_null);
    }

    #[test]
    fn xpclr_flat_ld_weights_match_the_pairwise_contract() {
        let dosages = [0, 1, 2, 1, 0, 1, 2, 1, 2, 2, 2, 2];
        let weights = determine_weights_flat(&dosages, 3, 4, 0.95);
        assert_eq!(weights, vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
    }

    #[test]
    fn xpclr_maxsnps_sampling_is_seeded_sorted_and_without_replacement() {
        let sites = (0usize..100).collect::<Vec<_>>();
        let first = select_sites_seeded(&sites, 12, 42);
        let second = select_sites_seeded(&sites, 12, 42);
        let other = select_sites_seeded(&sites, 12, 43);
        assert_eq!(first, second);
        assert_ne!(first, other);
        assert_eq!(first.len(), 12);
        assert!(first.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(
            first
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            12
        );
    }

    #[test]
    fn streaming_window_accumulator_keeps_empty_and_overlapping_windows() {
        let mut accumulator = super::XpclrWindowAccumulator::new();
        let site = |pos| super::SiteCounts {
            pos,
            alt1: 2,
            calls1: 4,
            q2: 0.25,
            genetic_distance: pos as f64,
            null_likelihood: -1.0,
            dosages: vec![0, 1],
        };
        let mut emitted = Vec::new();
        emitted.extend(accumulator.push(site(10), 20, 10, 600, 42, 0));
        emitted.extend(accumulator.push(site(25), 20, 10, 600, 42, 0));
        emitted.extend(accumulator.finish(25, 20, 10, 600, 42, 0));
        assert_eq!(
            emitted
                .iter()
                .map(|work| (work.start, work.stop, work.n_snps_avail))
                .collect::<Vec<_>>(),
            vec![(1, 20, 1), (11, 30, 1), (21, 40, 1)],
        );
    }

    #[test]
    fn xpclr_pgen_matches_bed_output() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_pgen_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("cohort");
        let pop1_path = dir.join("pop1.txt");
        let pop2_path = dir.join("pop2.txt");
        let bed_out = dir.join("bed.xpclr.tsv");
        let pgen_out = dir.join("pgen.xpclr.tsv");

        // 8 samples: S1..S4 in pop1, S5..S8 in pop2.
        let fam = (1..=8)
            .map(|i| format!("F1 S{i} 0 0 0 -9\n"))
            .collect::<String>();
        let psam = std::iter::once("#FID\tIID\tSEX\n".to_string())
            .chain((1..=8).map(|i| format!("F1\tS{i}\t0\n")))
            .collect::<String>();
        std::fs::write(prefix.with_extension("fam"), fam).unwrap();
        std::fs::write(prefix.with_extension("psam"), psam).unwrap();
        std::fs::write(&pop1_path, "S1\nS2\nS3\nS4\n").unwrap();
        std::fs::write(&pop2_path, "S5\nS6\nS7\nS8\n").unwrap();

        // 4 sites on chr1 (A1=G is ALT in BED, ALT=G in PVAR), plus 1 site on chr2.
        // Dosage vector (count of ALT=G) per site:
        //   pop1: [2, 2, 1, 0], pop2: [0, 1, 1, 2]  (non-fixed, non-singleton in pop2)
        // In BED (00=2 ALT, 10=1 ALT, 11=0 ALT, 01=missing):
        //   byte0 (S1..S4): [00, 00, 10, 11] = 0b11_10_00_00 = 0xe0
        //   byte1 (S5..S8): [11, 10, 10, 00] = 0b00_10_10_11 = 0x2b
        // In PGEN categories (0=0 ALT, 1=1 ALT, 2=2 ALT, 3=missing):
        //   byte0 (S1..S4): [2, 2, 1, 0] = 0b00_01_10_10 = 0x1a
        //   byte1 (S5..S8): [0, 1, 1, 2] = 0b10_01_01_00 = 0x94
        let mut bim = String::new();
        let mut pvar = String::from("#CHROM\tPOS\tID\tREF\tALT\n");
        let mut bed = vec![0x6c, 0x1b, 0x01];
        let mut pgen = vec![0x6c, 0x1b, 0x02];
        pgen.extend_from_slice(&5u32.to_le_bytes());
        pgen.extend_from_slice(&8u32.to_le_bytes());
        pgen.push(0);
        for (idx, (chrom, pos)) in [("1", 100), ("1", 200), ("1", 300), ("1", 400), ("2", 100)]
            .into_iter()
            .enumerate()
        {
            bim.push_str(&format!("{chrom} rs{} 0 {pos} G A\n", idx + 1));
            pvar.push_str(&format!("{chrom}\t{pos}\trs{}\tA\tG\n", idx + 1));
            bed.extend_from_slice(&[0xe0, 0x2b]);
            pgen.extend_from_slice(&[0x1a, 0x94]);
        }
        std::fs::write(prefix.with_extension("bim"), bim).unwrap();
        std::fs::write(prefix.with_extension("pvar"), pvar).unwrap();
        std::fs::write(prefix.with_extension("bed"), bed).unwrap();
        std::fs::write(prefix.with_extension("pgen"), pgen).unwrap();

        let bed_res = super::run_xpclr(
            prefix.with_extension("bed").to_str().unwrap(),
            pop1_path.to_str().unwrap(),
            pop2_path.to_str().unwrap(),
            None,
            "auto",
            Some("1"),
            bed_out.to_str().unwrap(),
            500,
            500,
            600,
            2,
            0.95,
            1e-8,
            42,
            1,
            None,
            0,
            None,
        )
        .unwrap();
        let pgen_res = super::run_xpclr(
            prefix.with_extension("pgen").to_str().unwrap(),
            pop1_path.to_str().unwrap(),
            pop2_path.to_str().unwrap(),
            None,
            "auto",
            Some("1"),
            pgen_out.to_str().unwrap(),
            500,
            500,
            600,
            2,
            0.95,
            1e-8,
            42,
            1,
            None,
            0,
            None,
        )
        .unwrap();

        assert_eq!(bed_res, pgen_res);
        assert_eq!(
            std::fs::read_to_string(&bed_out).unwrap(),
            std::fs::read_to_string(&pgen_out).unwrap()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_rejects_invalid_bim_position() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_invalid_pos_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("cohort");
        let pop1_path = dir.join("pop1.txt");
        let pop2_path = dir.join("pop2.txt");
        let out = dir.join("out.xpclr.tsv");

        let fam = (1..=8)
            .map(|i| format!("F1 S{i} 0 0 0 -9\n"))
            .collect::<String>();
        std::fs::write(prefix.with_extension("fam"), fam).unwrap();
        std::fs::write(&pop1_path, "S1\nS2\nS3\nS4\n").unwrap();
        std::fs::write(&pop2_path, "S5\nS6\nS7\nS8\n").unwrap();
        std::fs::write(
            prefix.with_extension("bim"),
            "1 rs1 0 invalid G A\n1 rs2 0 200 G A\n",
        )
        .unwrap();
        std::fs::write(
            prefix.with_extension("bed"),
            [0x6c, 0x1b, 0x01, 0xe0, 0x2b, 0xe0, 0x2b],
        )
        .unwrap();

        let err = super::run_xpclr(
            prefix.with_extension("bed").to_str().unwrap(),
            pop1_path.to_str().unwrap(),
            pop2_path.to_str().unwrap(),
            None,
            "auto",
            None,
            out.to_str().unwrap(),
            500,
            500,
            600,
            2,
            0.95,
            1e-8,
            42,
            1,
            None,
            0,
            None,
        )
        .unwrap_err();
        assert!(err.contains("invalid BIM position"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_accepts_four_column_bim_and_i64_positions() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_4col_i64_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("cohort");
        let pop1_path = dir.join("pop1.txt");
        let pop2_path = dir.join("pop2.txt");
        let out = dir.join("out.xpclr.tsv");

        let fam = (1..=8)
            .map(|i| format!("F1 S{i} 0 0 0 -9\n"))
            .collect::<String>();
        std::fs::write(prefix.with_extension("fam"), fam).unwrap();
        std::fs::write(&pop1_path, "S1\nS2\nS3\nS4\n").unwrap();
        std::fs::write(&pop2_path, "S5\nS6\nS7\nS8\n").unwrap();

        // Four-column BIM (no allele columns) with coordinates exceeding i32::MAX.
        let base: i64 = i64::from(i32::MAX) + 1_000;
        let mut bim = String::new();
        let mut bed = vec![0x6c, 0x1b, 0x01];
        for (idx, offset) in [100i64, 200, 300, 400].into_iter().enumerate() {
            bim.push_str(&format!("1 rs{} 0 {}\n", idx + 1, base + offset));
            bed.extend_from_slice(&[0xe0, 0x2b]);
        }
        std::fs::write(prefix.with_extension("bim"), bim).unwrap();
        std::fs::write(prefix.with_extension("bed"), bed).unwrap();

        let (total_windows, valid) = super::run_xpclr(
            prefix.with_extension("bed").to_str().unwrap(),
            pop1_path.to_str().unwrap(),
            pop2_path.to_str().unwrap(),
            None,
            "auto",
            None,
            out.to_str().unwrap(),
            10_000_000,
            10_000_000,
            600,
            2,
            0.95,
            1e-8,
            42,
            1,
            None,
            0,
            None,
        )
        .unwrap();
        assert!(
            total_windows > 0 && valid >= 1,
            "windows={total_windows}, valid={valid}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_plink_map_sparse_interpolation_extrapolation_and_cm_to_morgan() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_plink_map_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let map_path = dir.join("genetic_map.plink.map");
        // Standard PLINK MAP: CHR SNP cM BP (1 cM per Mb -> 1e-8 Morgan/bp).
        std::fs::write(
            &map_path,
            "1\t1_911587\t0.000000\t911587\n\
             1\t1_1911587\t1.000000\t1911587\n\
             1\t1_247311587\t246.400000\t247311587\n",
        )
        .unwrap();

        let gmap = super::read_genetic_map(
            map_path.to_str().unwrap(),
            super::MapUnit::Auto,
            1e-8,
            &["1".to_string()],
        )
        .unwrap();
        assert_eq!(gmap.format, super::MapFormat::Plink);
        assert_eq!(gmap.resolved_unit, super::MapUnit::Centimorgan);

        // Exact anchor hit -> converted from cM to Morgan.
        let (g_exact, kind_exact) = gmap.lookup("1", 1_911_587, 1e-8);
        assert_eq!(kind_exact, super::MapLookupKind::Exact);
        assert!((g_exact - 0.01).abs() < 1e-12, "g_exact={g_exact}");

        // Interior linear interpolation halfway between 911587 and 1911587 -> 0.5 cM = 0.005 Morgan.
        let (g_interp, kind_interp) = gmap.lookup("1", 1_411_587, 1e-8);
        assert_eq!(kind_interp, super::MapLookupKind::Interpolated);
        assert!((g_interp - 0.005).abs() < 1e-12, "g_interp={g_interp}");

        // Left extrapolation before first anchor (e.g., 26291 < 911587) keeps relative slope.
        let (g_left1, kind_left1) = gmap.lookup("1", 26_291, 1e-8);
        let (g_left2, kind_left2) = gmap.lookup("1", 76_291, 1e-8);
        assert_eq!(kind_left1, super::MapLookupKind::ExtrapolatedLeft);
        assert_eq!(kind_left2, super::MapLookupKind::ExtrapolatedLeft);
        assert!(g_left2 > g_left1);
        let delta_left = g_left2 - g_left1;
        assert!(
            (delta_left - 50_000.0 * (2.464 / 246_400_000.0)).abs() < 1e-12,
            "delta_left={delta_left}"
        );

        // Right extrapolation past last anchor.
        let (g_right, kind_right) = gmap.lookup("1", 248_311_587, 1e-8);
        assert_eq!(kind_right, super::MapLookupKind::ExtrapolatedRight);
        assert!((g_right - 2.474).abs() < 1e-9, "g_right={g_right}");

        // Also accepts `chr1` normalized lookup.
        let (g_chr, kind_chr) = gmap.lookup("chr1", 1_911_587, 1e-8);
        assert_eq!(kind_chr, super::MapLookupKind::Exact);
        assert!((g_chr - 0.01).abs() < 1e-12);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_legacy_map_format_and_non_monotonic_validation() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_legacy_map_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();

        // Legacy XP-CLR .snp format: SNP CHR Morgan BP
        let legacy_path = dir.join("legacy.snp");
        std::fs::write(
            &legacy_path,
            "rs1\t1\t0.001\t100000\n\
             rs2\t1\t0.002\t200000\n\
             rs3\t1\t0.003\t300000\n\
             rs4\t1\t0.004\t400000\n",
        )
        .unwrap();
        let gmap = super::read_genetic_map(
            legacy_path.to_str().unwrap(),
            super::MapUnit::Auto,
            1e-8,
            &["1".to_string()],
        )
        .unwrap();
        assert_eq!(gmap.format, super::MapFormat::Xpclr);
        assert_eq!(gmap.resolved_unit, super::MapUnit::Morgan);
        let (g_mid, kind) = gmap.lookup("1", 150_000, 1e-8);
        assert_eq!(kind, super::MapLookupKind::Interpolated);
        assert!((g_mid - 0.0015).abs() < 1e-12);

        // Non-monotonic genetic distance must be rejected.
        let bad_path = dir.join("bad.map");
        std::fs::write(
            &bad_path,
            "1\t1_100\t1.0\t100000\n\
             1\t1_200\t0.5\t200000\n",
        )
        .unwrap();
        let err = super::read_genetic_map(
            bad_path.to_str().unwrap(),
            super::MapUnit::Auto,
            1e-8,
            &["1".to_string()],
        )
        .unwrap_err();
        assert!(err.contains("non-monotonic genetic map"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_map_header_unit_and_format_default_prevent_100x_heuristic_flip() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_unit_prec_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();

        // Low-recombination PLINK map with explicit `cM` header (0.5 cM over 10 Mb).
        // Must stay in cM (0.005 Morgan), never flipped to Morgan by numeric heuristics.
        let cm_path = dir.join("low_recomb_cm.map");
        std::fs::write(
            &cm_path,
            "CHR\tSNP\tcM\tBP\n\
             1\tsnp1\t0.0\t1000000\n\
             1\tsnp2\t0.5\t11000000\n",
        )
        .unwrap();
        let gmap_auto = super::read_genetic_map(
            cm_path.to_str().unwrap(),
            super::MapUnit::Auto,
            1e-8,
            &["1".to_string()],
        )
        .unwrap();
        assert_eq!(gmap_auto.format, super::MapFormat::Plink);
        assert_eq!(gmap_auto.resolved_unit, super::MapUnit::Centimorgan);
        let (g_end, kind_end) = gmap_auto.lookup("1", 11_000_000, 1e-8);
        assert_eq!(kind_end, super::MapLookupKind::Exact);
        assert!((g_end - 0.005).abs() < 1e-12, "g_end={g_end}");

        // Explicit -map-unit morgan overrides header unit.
        let gmap_override = super::read_genetic_map(
            cm_path.to_str().unwrap(),
            super::MapUnit::Morgan,
            1e-8,
            &["1".to_string()],
        )
        .unwrap();
        assert_eq!(gmap_override.resolved_unit, super::MapUnit::Morgan);
        let (g_override, _) = gmap_override.lookup("1", 11_000_000, 1e-8);
        assert!((g_override - 0.5).abs() < 1e-12, "g_override={g_override}");

        // XP-CLR format with explicit `cM` header overrides format default (Morgan).
        let xpclr_cm_path = dir.join("xpclr_with_cm_header.snp");
        std::fs::write(
            &xpclr_cm_path,
            "SNP\tCHR\tcM\tBP\n\
             rs1\t1\t0.0\t100000\n\
             rs2\t1\t0.2\t300000\n",
        )
        .unwrap();
        let gmap_xpclr_cm = super::read_genetic_map(
            xpclr_cm_path.to_str().unwrap(),
            super::MapUnit::Auto,
            1e-8,
            &["1".to_string()],
        )
        .unwrap();
        assert_eq!(gmap_xpclr_cm.format, super::MapFormat::Xpclr);
        assert_eq!(gmap_xpclr_cm.resolved_unit, super::MapUnit::Centimorgan);
        let (g_xpclr, _) = gmap_xpclr_cm.lookup("1", 300_000, 1e-8);
        assert!((g_xpclr - 0.002).abs() < 1e-12, "g_xpclr={g_xpclr}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_map_merges_mixed_chromosome_aliases_before_building_anchors() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_alias_merge_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();

        let alias_path = dir.join("mixed_aliases.map");
        std::fs::write(
            &alias_path,
            "1\tsnp1\t0.0\t100000\n\
             chr1\tsnp2\t1.0\t1100000\n\
             1\tsnp3\t2.0\t2100000\n",
        )
        .unwrap();
        let gmap = super::read_genetic_map(
            alias_path.to_str().unwrap(),
            super::MapUnit::Auto,
            1e-8,
            &["1".to_string()],
        )
        .unwrap();
        assert_eq!(gmap.chroms.len(), 1);
        assert_eq!(gmap.n_anchors, 3);
        assert!(
            gmap.warnings
                .iter()
                .any(|w| w.contains("merged chromosome aliases")),
            "warnings={:?}",
            gmap.warnings
        );

        let (g1, k1) = gmap.lookup("1", 600_000, 1e-8);
        assert_eq!(k1, super::MapLookupKind::Interpolated);
        assert!((g1 - 0.005).abs() < 1e-12, "g1={g1}");

        let (g2, k2) = gmap.lookup("chr1", 1_600_000, 1e-8);
        assert_eq!(k2, super::MapLookupKind::Interpolated);
        assert!((g2 - 0.015).abs() < 1e-12, "g2={g2}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_chromosome_mismatch_does_not_overwrite_existing_output() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_no_clobber_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("cohort");
        let pop1_path = dir.join("pop1.txt");
        let pop2_path = dir.join("pop2.txt");
        let map_path = dir.join("mismatch.map");
        let out = dir.join("existing.xpclr.tsv");

        let sentinel = "sentinel-previous-result\n";
        std::fs::write(&out, sentinel).unwrap();

        let fam = (1..=8)
            .map(|i| format!("F1 S{i} 0 0 0 -9\n"))
            .collect::<String>();
        std::fs::write(prefix.with_extension("fam"), fam).unwrap();
        std::fs::write(&pop1_path, "S1\nS2\nS3\nS4\n").unwrap();
        std::fs::write(&pop2_path, "S5\nS6\nS7\nS8\n").unwrap();

        let mut bim = String::new();
        let mut bed = vec![0x6c, 0x1b, 0x01];
        for (idx, pos) in [100i64, 200, 300, 400].into_iter().enumerate() {
            bim.push_str(&format!("1 rs{} 0 {pos} G A\n", idx + 1));
            bed.extend_from_slice(&[0xe0, 0x2b]);
        }
        std::fs::write(prefix.with_extension("bim"), bim).unwrap();
        std::fs::write(prefix.with_extension("bed"), bed).unwrap();

        // Map contains only chromosome 9, so zero overlap with genotype chromosome 1.
        std::fs::write(
            &map_path,
            "9\t9_100\t0.0\t100\n\
             9\t9_400\t0.5\t400\n",
        )
        .unwrap();

        let err = super::run_xpclr(
            prefix.with_extension("bed").to_str().unwrap(),
            pop1_path.to_str().unwrap(),
            pop2_path.to_str().unwrap(),
            Some(map_path.to_str().unwrap()),
            "auto",
            None,
            out.to_str().unwrap(),
            500,
            500,
            600,
            2,
            0.95,
            1e-8,
            42,
            1,
            None,
            0,
            None,
        )
        .unwrap_err();
        assert!(
            err.contains("no chromosomes matching genotype input"),
            "{err}"
        );
        assert_eq!(std::fs::read_to_string(&out).unwrap(), sentinel);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_comment_before_header_does_not_override_unit() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_comment_hdr_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();

        let map_path = dir.join("comment_before_header.map");
        std::fs::write(
            &map_path,
            "# Converted from Morgan to cM\n\
             CHR\tSNP\tcM\tBP\n\
             1\trs1\t0\t1\n\
             1\trs2\t0.5\t10000001\n",
        )
        .unwrap();
        let gmap = super::read_genetic_map(
            map_path.to_str().unwrap(),
            super::MapUnit::Auto,
            1e-8,
            &["1".to_string()],
        )
        .unwrap();
        assert_eq!(gmap.format, super::MapFormat::Plink);
        assert_eq!(gmap.resolved_unit, super::MapUnit::Centimorgan);
        let (g_end, kind) = gmap.lookup("1", 10_000_001, 1e-8);
        assert_eq!(kind, super::MapLookupKind::Exact);
        assert!((g_end - 0.005).abs() < 1e-12, "g_end={g_end}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_first_data_row_with_invalid_gdist_is_rejected_not_skipped() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_bad_first_row_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();

        let map_path = dir.join("bad_first_row.map");
        std::fs::write(
            &map_path,
            "1\trs1\tbad_gdist\t100000\n\
             1\trs2\t1.0\t200000\n",
        )
        .unwrap();
        let err = super::read_genetic_map(
            map_path.to_str().unwrap(),
            super::MapUnit::Auto,
            1e-8,
            &["1".to_string()],
        )
        .unwrap_err();
        assert!(err.contains("invalid genetic distance"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_chrom_filter_matches_normalized_chr_prefix_in_bed_and_pgen() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_chr_filter_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("cohort");
        let pop1_path = dir.join("pop1.txt");
        let pop2_path = dir.join("pop2.txt");
        let bed_out = dir.join("bed_chr1.xpclr.tsv");
        let pgen_out = dir.join("pgen_chr1.xpclr.tsv");

        let fam = (1..=8)
            .map(|i| format!("F1 S{i} 0 0 0 -9\n"))
            .collect::<String>();
        let psam = std::iter::once("#FID\tIID\tSEX\n".to_string())
            .chain((1..=8).map(|i| format!("F1\tS{i}\t0\n")))
            .collect::<String>();
        std::fs::write(prefix.with_extension("fam"), fam).unwrap();
        std::fs::write(prefix.with_extension("psam"), psam).unwrap();
        std::fs::write(&pop1_path, "S1\nS2\nS3\nS4\n").unwrap();
        std::fs::write(&pop2_path, "S5\nS6\nS7\nS8\n").unwrap();

        let mut bim = String::new();
        let mut pvar = String::from("#CHROM\tPOS\tID\tREF\tALT\n");
        let mut bed = vec![0x6c, 0x1b, 0x01];
        let mut pgen = vec![0x6c, 0x1b, 0x02];
        pgen.extend_from_slice(&5u32.to_le_bytes());
        pgen.extend_from_slice(&8u32.to_le_bytes());
        pgen.push(0);
        for (idx, (chrom, pos)) in [("1", 100), ("1", 200), ("1", 300), ("1", 400), ("2", 100)]
            .into_iter()
            .enumerate()
        {
            bim.push_str(&format!("{chrom} rs{} 0 {pos} G A\n", idx + 1));
            pvar.push_str(&format!("{chrom}\t{pos}\trs{}\tA\tG\n", idx + 1));
            bed.extend_from_slice(&[0xe0, 0x2b]);
            pgen.extend_from_slice(&[0x1a, 0x94]);
        }
        std::fs::write(prefix.with_extension("bim"), bim).unwrap();
        std::fs::write(prefix.with_extension("pvar"), pvar).unwrap();
        std::fs::write(prefix.with_extension("bed"), bed).unwrap();
        std::fs::write(prefix.with_extension("pgen"), pgen).unwrap();

        // Filter with `chr1` while BIM/PVAR stores `1`.
        let bed_res = super::run_xpclr(
            prefix.with_extension("bed").to_str().unwrap(),
            pop1_path.to_str().unwrap(),
            pop2_path.to_str().unwrap(),
            None,
            "auto",
            Some("chr1"),
            bed_out.to_str().unwrap(),
            500,
            500,
            600,
            2,
            0.95,
            1e-8,
            42,
            1,
            None,
            0,
            None,
        )
        .unwrap();
        let pgen_res = super::run_xpclr(
            prefix.with_extension("pgen").to_str().unwrap(),
            pop1_path.to_str().unwrap(),
            pop2_path.to_str().unwrap(),
            None,
            "auto",
            Some("chr1"),
            pgen_out.to_str().unwrap(),
            500,
            500,
            600,
            2,
            0.95,
            1e-8,
            42,
            1,
            None,
            0,
            None,
        )
        .unwrap();
        assert_eq!(bed_res, pgen_res);
        assert!(bed_res.0 > 0 && bed_res.1 > 0, "bed_res={bed_res:?}");
        assert_eq!(
            std::fs::read_to_string(&bed_out).unwrap(),
            std::fs::read_to_string(&pgen_out).unwrap()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xpclr_chromosome_comment_after_header_does_not_overwrite_unit() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_xpclr_chr_comment_{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();

        let map_path = dir.join("chr_comment_after_header.map");
        std::fs::write(
            &map_path,
            "#CHR\tSNP\tMorgan\tBP\n\
             # Chromosome 1 only (AGPv4)\n\
             1\trs1\t0\t1\n\
             1\trs2\t0.5\t10000001\n",
        )
        .unwrap();
        let gmap = super::read_genetic_map(
            map_path.to_str().unwrap(),
            super::MapUnit::Auto,
            1e-8,
            &["1".to_string()],
        )
        .unwrap();
        assert_eq!(gmap.format, super::MapFormat::Plink);
        assert_eq!(gmap.resolved_unit, super::MapUnit::Morgan);
        let (g_end, kind) = gmap.lookup("1", 10_000_001, 1e-8);
        assert_eq!(kind, super::MapLookupKind::Exact);
        assert!((g_end - 0.5).abs() < 1e-12, "g_end={g_end}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
