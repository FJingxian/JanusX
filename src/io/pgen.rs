//! Native, streaming reader for the biallelic hard-call subset of PLINK 2 PGEN.
//!
//! PGEN is decoded directly into JanusX's BED-compatible two-bit row layout:
//! `00=REF/REF`, `10=REF/ALT`, `11=ALT/ALT`, `01=missing`. Dosage and phase
//! auxiliary tracks are intentionally ignored to match BED hard-call semantics.

use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

const PGEN_BLOCK_VARIANTS: usize = 1 << 16;
const PGEN_PARALLEL_WORK_THRESHOLD: usize = 1 << 20;
const PGEN_PARALLEL_ANCHORS_PER_TASK: usize = 128;
const PGEN_PARALLEL_TARGET_BYTES_PER_TASK: usize = 2 * 1024 * 1024;
const PGEN_FIXED_QC_CHUNK_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn pgen_parallel_anchors_per_task(anchors_in_range: usize, bytes_per_variant: usize) -> usize {
    if anchors_in_range <= 1 {
        return 1;
    }
    let threads = rayon::current_num_threads().max(1);
    let target_tasks = threads.saturating_mul(4).max(1);
    let by_threads = anchors_in_range.div_ceil(target_tasks);
    let by_bytes = (PGEN_PARALLEL_TARGET_BYTES_PER_TASK / bytes_per_variant.max(1)).max(1);
    by_threads
        .min(by_bytes)
        .clamp(1, PGEN_PARALLEL_ANCHORS_PER_TASK)
}

#[derive(Clone, Debug)]
pub(crate) struct PgenSite {
    pub chrom: String,
    pub pos: i32,
    pub id: String,
    pub ref_allele: String,
    pub alt_allele: String,
}

/// Per-variant hard-call counts, shared by packed genotype readers and their
/// GWAS/GS/GARFIELD consumers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GenotypeRowStats {
    pub sample_count: usize,
    pub missing_count: usize,
    pub heterozygote_count: usize,
    pub homozygous_alt_count: usize,
}

impl GenotypeRowStats {
    #[inline]
    pub(crate) fn missing_rate(self) -> Option<f32> {
        (self.sample_count > 0).then(|| self.missing_count as f32 / self.sample_count as f32)
    }

    #[inline]
    pub(crate) fn minor_allele_frequency(self) -> Option<f32> {
        self.alternate_allele_frequency()
            .map(|alt_frequency| alt_frequency.min(1.0_f32 - alt_frequency))
    }

    #[inline]
    pub(crate) fn alternate_allele_frequency(self) -> Option<f32> {
        let called = self.sample_count.saturating_sub(self.missing_count);
        if called == 0 {
            return None;
        }
        let alt_count = self
            .heterozygote_count
            .saturating_add(self.homozygous_alt_count.saturating_mul(2));
        Some(alt_count as f32 / (2.0_f32 * called as f32))
    }

    #[inline]
    pub(crate) fn heterozygosity_rate(self) -> Option<f32> {
        let called = self.sample_count.saturating_sub(self.missing_count);
        (called > 0).then(|| self.heterozygote_count as f32 / called as f32)
    }
}

/// Selects the sample set used for row-level QC. Exclusion is useful when a
/// caller keeps most samples: the packed row can be counted once and only the
/// small excluded set needs per-sample adjustments.
#[derive(Clone, Copy, Debug)]
pub(crate) enum GenotypeSampleSelection<'a> {
    All,
    Include(&'a [usize]),
    Exclude(&'a [usize]),
}

impl<'a> GenotypeSampleSelection<'a> {
    #[inline]
    pub(crate) const fn all() -> Self {
        Self::All
    }

    #[inline]
    pub(crate) const fn include(indices: &'a [usize]) -> Self {
        Self::Include(indices)
    }

    /// Pick the cheaper representation for an already validated selected set
    /// and its complement.
    #[inline]
    pub(crate) fn from_selected_and_excluded(selected: &'a [usize], excluded: &'a [usize]) -> Self {
        if excluded.len() < selected.len() {
            Self::Exclude(excluded)
        } else {
            Self::Include(selected)
        }
    }

    pub(crate) fn validate(self, n_samples: usize) -> Result<(), String> {
        let indices = match self {
            Self::All => return Ok(()),
            Self::Include(indices) | Self::Exclude(indices) => indices,
        };
        if let Some(&bad_index) = indices.iter().find(|&&idx| idx >= n_samples) {
            return Err(format!(
                "QC sample index {bad_index} exceeds sample count {n_samples}"
            ));
        }
        // This is checked once per block, not once per variant. Duplicate
        // indices would otherwise double-count an included sample or subtract
        // an excluded call more than once.
        let mut sorted = indices.to_vec();
        sorted.sort_unstable();
        if sorted.windows(2).any(|window| window[0] == window[1]) {
            return Err("QC sample selection contains duplicate indices".to_string());
        }
        Ok(())
    }
}

pub(crate) trait PgenDosageValue: Copy + Send + Sync {
    fn from_raw_genotype_code(code: u8) -> Self;
}

impl PgenDosageValue for f32 {
    #[inline]
    fn from_raw_genotype_code(code: u8) -> Self {
        match code {
            0 => 0.0,
            1 => 1.0,
            2 => 2.0,
            _ => -9.0,
        }
    }
}

impl PgenDosageValue for f64 {
    #[inline]
    fn from_raw_genotype_code(code: u8) -> Self {
        match code {
            0 => 0.0,
            1 => 1.0,
            2 => 2.0,
            _ => -9.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum StorageMode {
    BedCompat,
    FixedHardcall,
    Variable,
}

#[derive(Default)]
struct BlockMeta {
    record_types: Vec<u8>,
    record_lengths: Vec<usize>,
    record_offsets: Vec<usize>,
    anchor_rows: Vec<usize>,
}

enum PgenSource {
    File(BufReader<File>),
    Memory { bytes: Arc<Vec<u8>>, pos: usize },
}

impl PgenSource {
    #[inline]
    fn memory_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Memory { bytes, .. } => Some(bytes.as_slice()),
            Self::File(_) => None,
        }
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> Result<(), String> {
        match self {
            Self::File(file) => crate::gload::read_file_exact_at(file.get_ref(), buf, offset),
            Self::Memory { bytes, .. } => {
                let start = usize::try_from(offset)
                    .map_err(|_| format!("in-memory PGEN offset overflow: {offset}"))?;
                let end = start
                    .checked_add(buf.len())
                    .ok_or_else(|| "in-memory PGEN slice overflow".to_string())?;
                if end > bytes.len() {
                    return Err(format!(
                        "in-memory PGEN read out of bounds: {start}..{end} > {}",
                        bytes.len()
                    ));
                }
                buf.copy_from_slice(&bytes[start..end]);
                Ok(())
            }
        }
    }

    fn advise_dontneed(&self, offset: u64, len: u64) {
        if let Self::File(file) = self {
            crate::gload::hint_file_dontneed(file.get_ref(), offset, len);
        }
    }
}

impl Read for PgenSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Memory { bytes, pos } => {
                let avail = bytes.len().saturating_sub(*pos);
                let n = buf.len().min(avail);
                buf[..n].copy_from_slice(&bytes[*pos..*pos + n]);
                *pos += n;
                Ok(n)
            }
        }
    }
}

impl Seek for PgenSource {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        match self {
            Self::File(file) => file.seek(pos),
            Self::Memory { bytes, pos: cur } => {
                let next: i128 = match pos {
                    SeekFrom::Start(offset) => offset as i128,
                    SeekFrom::End(delta) => bytes.len() as i128 + delta as i128,
                    SeekFrom::Current(delta) => *cur as i128 + delta as i128,
                };
                if next < 0 || next > usize::MAX as i128 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "invalid seek to a negative or overflowing position",
                    ));
                }
                *cur = next as usize;
                Ok(next as u64)
            }
        }
    }
}

/// PGEN decoder with a compact in-memory index, the active variable-record
/// block, and reusable genotype scratch rows.
pub(crate) struct PgenReader {
    path: PathBuf,
    source: PgenSource,
    file_pos: Option<u64>,
    file_size: u64,
    mode: StorageMode,
    n_samples: usize,
    n_variants: usize,
    bytes_per_variant: usize,
    variant_block_offsets: Vec<u64>,
    block_meta_offsets: Vec<u64>,
    meta_cache: Vec<u8>,
    meta_cache_start: u64,
    record_type_bits: usize,
    record_length_bytes: usize,
    fixed_data_offset: u64,
    current_block: Option<usize>,
    block_payload_loaded: bool,
    block_meta: BlockMeta,
    block_records: Vec<u8>,
    block_records_lead: usize,
    block_records_len: usize,
    block_record_cursor: usize,
    next_variant: usize,
    record_offset: u64,
    base_categories: Vec<u8>,
    current_categories: Vec<u8>,
    record_buf: Vec<u8>,
    scratch_packed: Vec<u8>,
    preload_nocache: bool,
}

impl PgenReader {
    pub(crate) fn open(
        path: &Path,
        n_samples: usize,
        n_variants_expected: usize,
    ) -> Result<Self, String> {
        Self::open_with_options(path, n_samples, n_variants_expected, false)
    }

    #[allow(dead_code)]
    pub(crate) fn open_for_preload(
        path: &Path,
        n_samples: usize,
        n_variants_expected: usize,
    ) -> Result<Self, String> {
        Self::open_with_options(path, n_samples, n_variants_expected, true)
    }

    pub(crate) fn open_from_memory(
        path: &Path,
        bytes: Arc<Vec<u8>>,
        n_samples: usize,
        n_variants_expected: usize,
    ) -> Result<Self, String> {
        let file_size = bytes.len() as u64;
        Self::open_from_source(
            path,
            PgenSource::Memory { bytes, pos: 0 },
            file_size,
            n_samples,
            n_variants_expected,
            false,
        )
    }

    fn open_with_options(
        path: &Path,
        n_samples: usize,
        n_variants_expected: usize,
        preload_nocache: bool,
    ) -> Result<Self, String> {
        if n_samples == 0 || n_variants_expected == 0 {
            return Err("PGEN input contains zero samples or variants".to_string());
        }
        let raw_file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        if preload_nocache {
            crate::gload::hint_file_nocache(&raw_file);
        } else {
            crate::gload::hint_file_sequential(&raw_file);
        }
        let file_size = raw_file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len();
        // PGEN's variable records are individually sized. An 8 MiB BufReader
        // batches sequential reads cleanly on both local SSD and NFS mounts.
        let source = PgenSource::File(BufReader::with_capacity(8 << 20, raw_file));
        Self::open_from_source(
            path,
            source,
            file_size,
            n_samples,
            n_variants_expected,
            preload_nocache,
        )
    }

    fn open_from_source(
        path: &Path,
        mut file: PgenSource,
        file_size: u64,
        n_samples: usize,
        n_variants_expected: usize,
        preload_nocache: bool,
    ) -> Result<Self, String> {
        if n_samples == 0 || n_variants_expected == 0 {
            return Err("PGEN input contains zero samples or variants".to_string());
        }
        let mut magic = [0u8; 3];
        file.read_exact(&mut magic)
            .map_err(|e| format!("read PGEN header {}: {e}", path.display()))?;
        if magic[0..2] != [0x6c, 0x1b] {
            return Err(format!("{}: invalid PGEN magic bytes", path.display()));
        }
        let bytes_per_variant = n_samples.div_ceil(4);
        let mut variant_block_offsets = Vec::new();
        let mut block_meta_offsets = Vec::new();
        let mut record_type_bits = 0usize;
        let mut record_length_bytes = 0usize;
        let mut fixed_data_offset = 0u64;
        let mode = match magic[2] {
            0x01 => {
                let expected = 3u64
                    .checked_add(
                        (bytes_per_variant as u64).saturating_mul(n_variants_expected as u64),
                    )
                    .ok_or_else(|| format!("{}: PGEN size overflow", path.display()))?;
                if file_size != expected {
                    return Err(format!(
                        "{}: BED-compatible PGEN size mismatch; expected {expected}, got {file_size}",
                        path.display()
                    ));
                }
                fixed_data_offset = 3;
                StorageMode::BedCompat
            }
            0x02 => {
                let (n_variants, n_samples_header, header_format) =
                    read_standard_dimensions(&mut file, path)?;
                validate_dimensions(
                    path,
                    n_samples_header,
                    n_variants,
                    n_samples,
                    n_variants_expected,
                )?;
                if header_format & 0x0f != 0 {
                    return Err(format!(
                        "{}: fixed-width PGEN has a nonzero record-index format",
                        path.display()
                    ));
                }
                let allele_count_mode = (header_format >> 4) & 0x03;
                if allele_count_mode != 0 {
                    return Err(format!(
                        "{}: fixed-width PGEN with allele-count metadata is outside the biallelic hard-call reader",
                        path.display()
                    ));
                }
                let provisional_ref_mode = header_format >> 6;
                if provisional_ref_mode == 3 {
                    fixed_data_offset = 12 + (n_variants.div_ceil(8) as u64);
                } else {
                    fixed_data_offset = 12;
                }
                if fixed_data_offset > file_size {
                    return Err(format!(
                        "{}: truncated fixed-width PGEN header",
                        path.display()
                    ));
                }
                let expected_size = fixed_data_offset
                    .checked_add((bytes_per_variant as u64).saturating_mul(n_variants as u64))
                    .ok_or_else(|| format!("{}: fixed-width PGEN size overflow", path.display()))?;
                if expected_size != file_size {
                    return Err(format!(
                        "{}: fixed-width PGEN size mismatch; expected {expected_size}, got {file_size}",
                        path.display()
                    ));
                }
                StorageMode::FixedHardcall
            }
            0x10 => {
                let (n_variants, n_samples_header, header_format) =
                    read_standard_dimensions(&mut file, path)?;
                validate_dimensions(
                    path,
                    n_samples_header,
                    n_variants,
                    n_samples,
                    n_variants_expected,
                )?;
                let format = (header_format & 0x0f) as usize;
                if format > 7 {
                    return Err(format!(
                        "{}: reserved PGEN record-index format {format}",
                        path.display()
                    ));
                }
                record_type_bits = if format < 4 { 4 } else { 8 };
                record_length_bytes = (format & 3) + 1;
                let allele_count_mode = (header_format >> 4) & 0x03;
                if allele_count_mode != 0 {
                    return Err(format!(
                        "{}: PGEN stores per-variant allele counts; multi-allelic input is not supported",
                        path.display()
                    ));
                }
                let provisional_ref_mode = header_format >> 6;
                let block_count = n_variants.div_ceil(PGEN_BLOCK_VARIANTS);
                let offsets_end = 12u64
                    .checked_add((block_count as u64).saturating_mul(8))
                    .ok_or_else(|| format!("{}: PGEN header size overflow", path.display()))?;
                if offsets_end > file_size {
                    return Err(format!(
                        "{}: truncated PGEN variant-block index",
                        path.display()
                    ));
                }
                file.seek(SeekFrom::Start(12))
                    .map_err(|e| format!("seek {} header: {e}", path.display()))?;
                variant_block_offsets.reserve(block_count);
                for _ in 0..block_count {
                    let mut bytes = [0u8; 8];
                    file.read_exact(&mut bytes)
                        .map_err(|e| format!("read {} block offsets: {e}", path.display()))?;
                    variant_block_offsets.push(u64::from_le_bytes(bytes));
                }
                let mut meta_pos = offsets_end;
                block_meta_offsets.reserve(block_count);
                for block_idx in 0..block_count {
                    let rows =
                        (n_variants - block_idx * PGEN_BLOCK_VARIANTS).min(PGEN_BLOCK_VARIANTS);
                    block_meta_offsets.push(meta_pos);
                    let type_bytes = rows.saturating_mul(record_type_bits).div_ceil(8);
                    let length_bytes = rows.checked_mul(record_length_bytes).ok_or_else(|| {
                        format!("{}: PGEN record-index size overflow", path.display())
                    })?;
                    let allele_bytes = 0usize;
                    let ref_bytes = if provisional_ref_mode == 3 {
                        rows.div_ceil(8)
                    } else {
                        0
                    };
                    meta_pos = meta_pos
                        .checked_add(type_bytes as u64)
                        .and_then(|v| v.checked_add(length_bytes as u64))
                        .and_then(|v| v.checked_add(allele_bytes as u64))
                        .and_then(|v| v.checked_add(ref_bytes as u64))
                        .ok_or_else(|| {
                            format!("{}: PGEN header offset overflow", path.display())
                        })?;
                }
                if block_meta_offsets.first().copied().unwrap_or(0) >= file_size
                    || variant_block_offsets
                        .iter()
                        .any(|&offset| offset > file_size)
                {
                    return Err(format!(
                        "{}: PGEN header index points outside the file",
                        path.display()
                    ));
                }
                if meta_pos > variant_block_offsets[0]
                    || variant_block_offsets
                        .windows(2)
                        .any(|pair| pair[0] > pair[1])
                {
                    return Err(format!(
                        "{}: PGEN variant block index overlaps the header or is not increasing",
                        path.display()
                    ));
                }
                StorageMode::Variable
            }
            other => {
                let description = match other {
                    0x03 | 0x04 => "fixed-width dosage-only storage",
                    0x11 => "PGEN with optional extensions",
                    0x20 | 0x21 => "PGEN using a separate index file",
                    _ => "unknown or unsupported storage mode",
                };
                return Err(format!(
                    "{}: {description} (storage mode 0x{other:02x}) is not supported by the biallelic hard-call reader",
                    path.display()
                ));
            }
        };
        let mut out = Self {
            path: path.to_path_buf(),
            source: file,
            file_pos: None,
            file_size,
            mode,
            n_samples,
            n_variants: n_variants_expected,
            bytes_per_variant,
            variant_block_offsets,
            block_meta_offsets,
            meta_cache: Vec::new(),
            meta_cache_start: 0,
            record_type_bits,
            record_length_bytes,
            fixed_data_offset,
            current_block: None,
            block_payload_loaded: false,
            block_meta: BlockMeta::default(),
            block_records: Vec::new(),
            block_records_lead: 0,
            block_records_len: 0,
            block_record_cursor: 0,
            next_variant: 0,
            record_offset: fixed_data_offset,
            base_categories: vec![0u8; bytes_per_variant],
            current_categories: vec![0u8; bytes_per_variant],
            record_buf: Vec::new(),
            scratch_packed: vec![0u8; bytes_per_variant],
            preload_nocache,
        };
        match out.mode {
            StorageMode::BedCompat => {}
            StorageMode::FixedHardcall => {
                out.source
                    .seek(SeekFrom::Start(out.fixed_data_offset))
                    .map_err(|e| format!("seek {} genotype data: {e}", out.path.display()))?;
            }
            // Variable PGEN metadata and payload are loaded on demand. Avoid
            // reading the first full variant block when the caller will only
            // sample a handful of random rows (for example, SparseLMM gamma).
            StorageMode::Variable => {}
        }
        Ok(out)
    }

    #[allow(dead_code)]
    pub(crate) fn advise_preload_dontneed(&self) {
        self.source.advise_dontneed(0, 0);
    }

    pub(crate) fn read_source_block(
        &mut self,
        source_start: usize,
        requested_rows: usize,
        out: &mut [u8],
    ) -> Result<usize, String> {
        if source_start > self.n_variants {
            return Err(format!(
                "PGEN source row {source_start} exceeds variant count {}",
                self.n_variants
            ));
        }
        let rows = requested_rows.min(self.n_variants - source_start);
        let byte_len = rows
            .checked_mul(self.bytes_per_variant)
            .ok_or_else(|| "PGEN output block size overflow".to_string())?;
        if out.len() < byte_len {
            return Err(format!(
                "packed PGEN destination is too small: got {}, need {byte_len}",
                out.len()
            ));
        }
        if rows == 0 {
            return Ok(0);
        }
        if matches!(self.mode, StorageMode::Variable) {
            self.read_variable_rows(source_start, rows, &mut out[..byte_len])?;
            self.next_variant = source_start + rows;
            return Ok(rows);
        }
        if source_start != self.next_variant {
            self.reset_to(source_start)?;
        }
        for row in 0..rows {
            let range = row * self.bytes_per_variant..(row + 1) * self.bytes_per_variant;
            self.read_variant_into(&mut out[range])?;
        }
        Ok(rows)
    }

    /// Read arbitrary source rows without loading complete PGEN variant-block
    /// payloads. Variable records are decoded from their nearest independent
    /// anchor, and the output remains in the caller's requested order.
    pub(crate) fn read_source_rows_sparse(
        &mut self,
        source_rows: &[usize],
        out: &mut [u8],
    ) -> Result<(), String> {
        let expected_len = source_rows
            .len()
            .checked_mul(self.bytes_per_variant)
            .ok_or_else(|| "sparse PGEN output size overflow".to_string())?;
        if out.len() < expected_len {
            return Err(format!(
                "sparse PGEN destination is too small: got {}, need {expected_len}",
                out.len()
            ));
        }
        if let Some(&source_row) = source_rows.iter().find(|&&row| row >= self.n_variants) {
            return Err(format!(
                "PGEN source row {source_row} exceeds variant count {}",
                self.n_variants
            ));
        }
        if source_rows.is_empty() {
            return Ok(());
        }

        if matches!(self.mode, StorageMode::Variable) {
            let is_sorted = source_rows.windows(2).all(|w| w[0] <= w[1]);
            let order: Vec<usize> = if is_sorted {
                Vec::new()
            } else {
                let mut ord = (0..source_rows.len()).collect::<Vec<_>>();
                ord.sort_unstable_by_key(|&output_row| source_rows[output_row]);
                ord
            };
            let bps = self.bytes_per_variant;
            let n_rows = source_rows.len();
            let mut scratch_rec = Vec::<u8>::new();
            let mut scratch_cur = vec![0u8; bps];
            let mut scratch_base = vec![0u8; bps];
            let mut block_buf = Vec::<u8>::new();
            let mut start = 0usize;
            while start < n_rows {
                let first_out = if is_sorted { start } else { order[start] };
                let block_idx = source_rows[first_out] / PGEN_BLOCK_VARIANTS;
                self.load_block_metadata(block_idx)?;
                let mut end = start + 1;
                while end < n_rows {
                    let out_idx = if is_sorted { end } else { order[end] };
                    if source_rows[out_idx] / PGEN_BLOCK_VARIANTS != block_idx {
                        break;
                    }
                    end += 1;
                }
                let count = end - start;
                let use_par = count >= 64 && rayon::current_num_threads() > 1;
                if is_sorted {
                    if use_par {
                        let out_slice = &mut out[start * bps..end * bps];
                        let src_slice = &source_rows[start..end];
                        out_slice
                            .par_chunks_mut(bps)
                            .enumerate()
                            .try_for_each_init(
                                || (Vec::<u8>::new(), vec![0u8; bps], vec![0u8; bps]),
                                |(rec, cur, base), (k, dst)| {
                                    self.read_variable_sparse_row_with_scratch(
                                        src_slice[k],
                                        dst,
                                        rec,
                                        cur,
                                        base,
                                    )
                                },
                            )?;
                    } else {
                        for idx in start..end {
                            self.read_variable_sparse_row_with_scratch(
                                source_rows[idx],
                                &mut out[idx * bps..(idx + 1) * bps],
                                &mut scratch_rec,
                                &mut scratch_cur,
                                &mut scratch_base,
                            )?;
                        }
                    }
                } else if use_par {
                    let ord_slice = &order[start..end];
                    let need_bytes = count * bps;
                    if block_buf.len() < need_bytes {
                        block_buf.resize(need_bytes, 0);
                    }
                    block_buf[..need_bytes]
                        .par_chunks_mut(bps)
                        .enumerate()
                        .try_for_each_init(
                            || (Vec::<u8>::new(), vec![0u8; bps], vec![0u8; bps]),
                            |(rec, cur, base), (k, dst)| {
                                self.read_variable_sparse_row_with_scratch(
                                    source_rows[ord_slice[k]],
                                    dst,
                                    rec,
                                    cur,
                                    base,
                                )
                            },
                        )?;
                    for (k, &output_row) in ord_slice.iter().enumerate() {
                        out[output_row * bps..(output_row + 1) * bps]
                            .copy_from_slice(&block_buf[k * bps..(k + 1) * bps]);
                    }
                } else {
                    for &output_row in &order[start..end] {
                        let source_row = source_rows[output_row];
                        self.read_variable_sparse_row_with_scratch(
                            source_row,
                            &mut out[output_row * bps..(output_row + 1) * bps],
                            &mut scratch_rec,
                            &mut scratch_cur,
                            &mut scratch_base,
                        )?;
                    }
                }
                start = end;
            }
            return Ok(());
        }

        let mut raw = vec![0u8; self.bytes_per_variant];
        let mut current = vec![0u8; self.bytes_per_variant];
        let mut base = vec![0u8; self.bytes_per_variant];
        for (output_row, &source_row) in source_rows.iter().enumerate() {
            let output_start = output_row * self.bytes_per_variant;
            let output = &mut out[output_start..output_start + self.bytes_per_variant];
            let source_offset = self
                .fixed_data_offset
                .checked_add(
                    (source_row as u64)
                        .checked_mul(self.bytes_per_variant as u64)
                        .ok_or_else(|| "PGEN sparse row offset overflow".to_string())?,
                )
                .ok_or_else(|| "PGEN sparse row offset overflow".to_string())?;
            match self.mode {
                StorageMode::BedCompat => {
                    self.source.read_exact_at(output, source_offset)?;
                }
                StorageMode::FixedHardcall => {
                    self.source.read_exact_at(&mut raw, source_offset)?;
                    decode_packed_record(
                        0,
                        &raw,
                        self.n_samples,
                        source_row,
                        &self.path,
                        &mut current,
                        &mut base,
                    )?;
                    for (dst, &category_byte) in output.iter_mut().zip(&current) {
                        *dst = pgen_category_byte_to_row_byte(category_byte);
                    }
                    clear_unused_output_lanes(output, self.n_samples);
                }
                StorageMode::Variable => unreachable!(),
            }
        }
        Ok(())
    }

    pub(crate) fn read_source_block_phase_bits(
        &mut self,
        source_start: usize,
        requested_rows: usize,
        hardcall_rows: &[u8],
        phase_present: &mut [u64],
        phase_orientation: &mut [u64],
    ) -> Result<usize, String> {
        if source_start > self.n_variants {
            return Err(format!(
                "PGEN source row {source_start} exceeds variant count {}",
                self.n_variants
            ));
        }
        let rows = requested_rows.min(self.n_variants - source_start);
        let words_per_row = self.n_samples.div_ceil(64);
        let hardcall_len = rows
            .checked_mul(self.bytes_per_variant)
            .ok_or_else(|| "PGEN hardcall block size overflow".to_owned())?;
        let phase_len = rows
            .checked_mul(words_per_row)
            .ok_or_else(|| "PGEN phase block size overflow".to_owned())?;
        if hardcall_rows.len() < hardcall_len
            || phase_present.len() < phase_len
            || phase_orientation.len() < phase_len
        {
            return Err("invalid PGEN phase block buffers".to_owned());
        }
        phase_present[..phase_len].fill(0);
        phase_orientation[..phase_len].fill(0);
        if rows == 0 || !matches!(self.mode, StorageMode::Variable) {
            return Ok(rows);
        }

        let mut processed = 0usize;
        while processed < rows {
            let source_variant = source_start + processed;
            let block_idx = source_variant / PGEN_BLOCK_VARIANTS;
            self.load_block(block_idx)?;
            let block_start = block_idx * PGEN_BLOCK_VARIANTS;
            let local_start = source_variant - block_start;
            let block_rows = self.block_meta.record_types.len();
            let local_rows = (rows - processed).min(block_rows - local_start);
            let phase_start = processed * words_per_row;
            let phase_end = phase_start + local_rows * words_per_row;
            let hardcall_start = processed * self.bytes_per_variant;
            let hardcall_end = hardcall_start + local_rows * self.bytes_per_variant;
            let record_types = &self.block_meta.record_types;
            let record_offsets = &self.block_meta.record_offsets;
            let block_records = self.block_records_payload();
            let path = &self.path;
            phase_present[phase_start..phase_end]
                .par_chunks_mut(words_per_row)
                .zip(phase_orientation[phase_start..phase_end].par_chunks_mut(words_per_row))
                .zip(hardcall_rows[hardcall_start..hardcall_end].par_chunks(self.bytes_per_variant))
                .enumerate()
                .try_for_each(
                    |(local_row, ((present_row, orientation_row), hardcall_row))| {
                        let row = local_start + local_row;
                        let record_type = record_types[row];
                        if record_type & 0x08 != 0 {
                            return Err(format!(
                                "{}: multi-allelic PGEN hard calls are not supported (variant {})",
                                path.display(),
                                block_start + row
                            ));
                        }
                        if record_type & 0x10 == 0 {
                            return Ok(());
                        }
                        let record = &block_records[record_offsets[row]..record_offsets[row + 1]];
                        decode_phase_bits_for_record(
                            path,
                            block_start + row,
                            record_type,
                            record,
                            hardcall_row,
                            self.n_samples,
                            present_row,
                            orientation_row,
                        )
                    },
                )?;
            processed += local_rows;
        }
        Ok(rows)
    }

    /// Decode hard calls directly into row-major f32 dosages. Missing values
    /// use the same `-9.0` sentinel as the genotype streaming iterators.
    pub(crate) fn read_source_block_f32(
        &mut self,
        source_start: usize,
        requested_rows: usize,
        out: &mut [f32],
    ) -> Result<usize, String> {
        self.read_source_block_values(source_start, requested_rows, out)
    }

    /// f64 counterpart to `read_source_block_f32`, for consumers whose
    /// downstream association calculations operate in double precision.
    #[allow(dead_code)] // Shared native streaming API; current Python scans use f32.
    pub(crate) fn read_source_block_f64(
        &mut self,
        source_start: usize,
        requested_rows: usize,
        out: &mut [f64],
    ) -> Result<usize, String> {
        self.read_source_block_values(source_start, requested_rows, out)
    }

    fn read_source_block_values<T: PgenDosageValue>(
        &mut self,
        source_start: usize,
        requested_rows: usize,
        out: &mut [T],
    ) -> Result<usize, String> {
        if source_start > self.n_variants {
            return Err(format!(
                "PGEN source row {source_start} exceeds variant count {}",
                self.n_variants
            ));
        }
        let rows = requested_rows.min(self.n_variants - source_start);
        let value_len = rows
            .checked_mul(self.n_samples)
            .ok_or_else(|| "PGEN dosage block size overflow".to_string())?;
        if out.len() < value_len {
            return Err(format!(
                "PGEN dosage destination is too small: got {}, need {value_len}",
                out.len()
            ));
        }
        if rows == 0 {
            return Ok(0);
        }
        if matches!(self.mode, StorageMode::Variable) {
            self.read_variable_rows_to_values(source_start, rows, &mut out[..value_len])?;
            self.next_variant = source_start + rows;
            return Ok(rows);
        }

        let packed_len = rows
            .checked_mul(self.bytes_per_variant)
            .ok_or_else(|| "PGEN packed dosage scratch size overflow".to_string())?;
        let mut packed = vec![0u8; packed_len];
        self.read_source_block(source_start, rows, &mut packed)?;
        for (row_idx, packed_row) in packed.chunks_exact(self.bytes_per_variant).enumerate() {
            decode_bed_row_to_values(
                packed_row,
                self.n_samples,
                &mut out[row_idx * self.n_samples..(row_idx + 1) * self.n_samples],
            );
        }
        Ok(rows)
    }

    /// Decodes a source block, computes selected-sample QC counts in the same
    /// PGEN pass, and converts only rows accepted by `keep_variant` to BED
    /// packed codes. Rejected packed rows are zeroed; callers must use
    /// `keep_out` before consuming a row.
    pub(crate) fn read_source_block_with_qc<F>(
        &mut self,
        source_start: usize,
        requested_rows: usize,
        sample_selection: GenotypeSampleSelection<'_>,
        out_packed: &mut [u8],
        stats_out: &mut [GenotypeRowStats],
        keep_out: &mut [bool],
        keep_variant: &F,
    ) -> Result<usize, String>
    where
        F: Fn(usize, GenotypeRowStats) -> bool + Sync,
    {
        self.read_source_block_qc_impl(
            source_start,
            requested_rows,
            sample_selection,
            Some(out_packed),
            stats_out,
            keep_out,
            keep_variant,
        )
    }

    /// Computes QC and the keep mask without materializing BED-packed rows.
    /// Use this for metadata scans whose downstream consumer only needs counts.
    pub(crate) fn read_source_block_qc_only<F>(
        &mut self,
        source_start: usize,
        requested_rows: usize,
        sample_selection: GenotypeSampleSelection<'_>,
        stats_out: &mut [GenotypeRowStats],
        keep_out: &mut [bool],
        keep_variant: &F,
    ) -> Result<usize, String>
    where
        F: Fn(usize, GenotypeRowStats) -> bool + Sync,
    {
        self.read_source_block_qc_impl(
            source_start,
            requested_rows,
            sample_selection,
            None,
            stats_out,
            keep_out,
            keep_variant,
        )
    }

    fn read_source_block_qc_impl<F>(
        &mut self,
        source_start: usize,
        requested_rows: usize,
        sample_selection: GenotypeSampleSelection<'_>,
        mut out_packed: Option<&mut [u8]>,
        stats_out: &mut [GenotypeRowStats],
        keep_out: &mut [bool],
        keep_variant: &F,
    ) -> Result<usize, String>
    where
        F: Fn(usize, GenotypeRowStats) -> bool + Sync,
    {
        if source_start > self.n_variants {
            return Err(format!(
                "PGEN source row {source_start} exceeds variant count {}",
                self.n_variants
            ));
        }
        sample_selection.validate(self.n_samples)?;
        let rows = requested_rows.min(self.n_variants - source_start);
        let byte_len = rows
            .checked_mul(self.bytes_per_variant)
            .ok_or_else(|| "PGEN QC packed block size overflow".to_string())?;
        if let Some(out_packed) = out_packed.as_deref() {
            if out_packed.len() < byte_len {
                return Err(format!(
                    "packed PGEN QC destination is too small: got {}, need {byte_len}",
                    out_packed.len()
                ));
            }
        }
        if stats_out.len() < rows || keep_out.len() < rows {
            return Err(format!(
                "PGEN QC metadata destination too small: stats={}, keep={}, need {rows}",
                stats_out.len(),
                keep_out.len()
            ));
        }
        if rows == 0 {
            return Ok(0);
        }
        if matches!(self.mode, StorageMode::Variable) {
            let packed_out = out_packed.as_deref_mut().map(|out| &mut out[..byte_len]);
            self.read_variable_rows_with_qc(
                source_start,
                rows,
                sample_selection,
                keep_variant,
                packed_out,
                &mut stats_out[..rows],
                &mut keep_out[..rows],
            )?;
            self.next_variant = source_start + rows;
            return Ok(rows);
        }

        let bps = self.bytes_per_variant;
        let n_samples = self.n_samples;
        let use_parallel =
            rows > 1 && rows.saturating_mul(n_samples) >= PGEN_PARALLEL_WORK_THRESHOLD;
        if let Some(out_packed) = out_packed {
            self.read_source_block(source_start, rows, &mut out_packed[..byte_len])?;
            if use_parallel {
                out_packed[..byte_len]
                    .par_chunks_mut(bps)
                    .zip(stats_out[..rows].par_iter_mut())
                    .zip(keep_out[..rows].par_iter_mut())
                    .enumerate()
                    .for_each(|(row_idx, ((row_packed, stats_dst), keep_dst))| {
                        let stats = count_bed_genotype_row(row_packed, n_samples, sample_selection);
                        let keep = keep_variant(source_start + row_idx, stats);
                        *stats_dst = stats;
                        *keep_dst = keep;
                        if !keep {
                            row_packed.fill(0);
                        }
                    });
            } else {
                for row_idx in 0..rows {
                    let row_start = row_idx * bps;
                    let row_end = row_start + bps;
                    let stats = count_bed_genotype_row(
                        &out_packed[row_start..row_end],
                        n_samples,
                        sample_selection,
                    );
                    let keep = keep_variant(source_start + row_idx, stats);
                    stats_out[row_idx] = stats;
                    keep_out[row_idx] = keep;
                    if !keep {
                        out_packed[row_start..row_end].fill(0);
                    }
                }
            }
        } else {
            let chunk_rows = (PGEN_FIXED_QC_CHUNK_BYTES / bps.max(1)).clamp(1, rows);
            let mut chunk_buf = vec![0u8; chunk_rows * bps];
            let mut row_offset = 0usize;
            while row_offset < rows {
                let cur_rows = (rows - row_offset).min(chunk_rows);
                let cur_bytes = cur_rows * bps;
                let got = self.read_source_block(
                    source_start + row_offset,
                    cur_rows,
                    &mut chunk_buf[..cur_bytes],
                )?;
                if got != cur_rows {
                    return Err(format!(
                        "PGEN fixed QC read returned {got} rows, expected {cur_rows} at source row {}",
                        source_start + row_offset
                    ));
                }
                let cur_parallel = cur_rows > 1
                    && cur_rows.saturating_mul(n_samples) >= PGEN_PARALLEL_WORK_THRESHOLD;
                if cur_parallel {
                    chunk_buf[..cur_bytes]
                        .par_chunks(bps)
                        .zip(stats_out[row_offset..row_offset + cur_rows].par_iter_mut())
                        .zip(keep_out[row_offset..row_offset + cur_rows].par_iter_mut())
                        .enumerate()
                        .for_each(|(i, ((row_packed, stats_dst), keep_dst))| {
                            let stats =
                                count_bed_genotype_row(row_packed, n_samples, sample_selection);
                            *stats_dst = stats;
                            *keep_dst = keep_variant(source_start + row_offset + i, stats);
                        });
                } else {
                    for i in 0..cur_rows {
                        let row_packed = &chunk_buf[i * bps..(i + 1) * bps];
                        let stats = count_bed_genotype_row(row_packed, n_samples, sample_selection);
                        stats_out[row_offset + i] = stats;
                        keep_out[row_offset + i] =
                            keep_variant(source_start + row_offset + i, stats);
                    }
                }
                row_offset += cur_rows;
            }
        }
        Ok(rows)
    }

    fn reset_to(&mut self, target: usize) -> Result<(), String> {
        self.next_variant = 0;
        self.record_offset = self.fixed_data_offset;
        self.current_block = None;
        self.file_pos = None;
        self.base_categories.fill(0xff);
        self.current_categories.fill(0xff);
        if matches!(self.mode, StorageMode::Variable) {
            let block_idx = target / PGEN_BLOCK_VARIANTS;
            self.load_block(block_idx)?;
            self.next_variant = block_idx * PGEN_BLOCK_VARIANTS;
        } else {
            self.source
                .seek(SeekFrom::Start(self.fixed_data_offset))
                .map_err(|e| format!("seek {}: {e}", self.path.display()))?;
        }
        while self.next_variant < target {
            let mut discard = std::mem::take(&mut self.scratch_packed);
            self.read_variant_into(&mut discard)?;
            self.scratch_packed = discard;
        }
        Ok(())
    }

    #[inline]
    fn block_records_payload(&self) -> &[u8] {
        match &self.source {
            PgenSource::Memory { bytes, .. } => {
                &bytes[self.block_records_lead..self.block_records_lead + self.block_records_len]
            }
            PgenSource::File(_) => {
                &self.block_records
                    [self.block_records_lead..self.block_records_lead + self.block_records_len]
            }
        }
    }

    fn load_block(&mut self, block_idx: usize) -> Result<(), String> {
        self.load_block_metadata(block_idx)?;
        if self.block_payload_loaded {
            return Ok(());
        }
        let block_data_offset = self.variant_block_offsets[block_idx];
        let block_bytes = *self
            .block_meta
            .record_offsets
            .last()
            .ok_or_else(|| "PGEN block has no record offsets".to_string())?;
        if let Some(mem) = self.source.memory_bytes() {
            let start = usize::try_from(block_data_offset)
                .map_err(|_| format!("{}: PGEN block offset overflow", self.path.display()))?;
            let end = start
                .checked_add(block_bytes)
                .ok_or_else(|| format!("{}: PGEN block size overflow", self.path.display()))?;
            if end > mem.len() {
                return Err(format!(
                    "{}: truncated in-memory PGEN block payload ({start}..{end} > {})",
                    self.path.display(),
                    mem.len()
                ));
            }
            self.block_records_lead = start;
            self.block_records_len = block_bytes;
        } else if self.preload_nocache && block_bytes > 0 {
            const PAGE_ALIGN: u64 = 16 * 1024;
            let aligned_start = block_data_offset & !(PAGE_ALIGN - 1);
            let raw_end = block_data_offset.saturating_add(block_bytes as u64);
            let aligned_end = raw_end
                .div_ceil(PAGE_ALIGN)
                .saturating_mul(PAGE_ALIGN)
                .min(self.file_size);
            let read_len = (aligned_end - aligned_start) as usize;
            let lead = (block_data_offset - aligned_start) as usize;
            self.block_records.resize(read_len, 0);
            self.source
                .read_exact_at(&mut self.block_records[..read_len], aligned_start)
                .map_err(|e| format!("read {} variant block payload: {e}", self.path.display()))?;
            self.block_records_lead = lead;
            self.block_records_len = block_bytes;
            self.source.advise_dontneed(aligned_start, read_len as u64);
        } else {
            // On Windows FileExt::seek_read also changes the file cursor.
            // Positioned metadata or sparse reads can invalidate this offset.
            if !cfg!(unix) || self.file_pos != Some(block_data_offset) {
                self.file_pos = None;
                self.source
                    .seek(SeekFrom::Start(block_data_offset))
                    .map_err(|e| format!("seek {} variant block: {e}", self.path.display()))?;
            }
            self.block_records.resize(block_bytes, 0);
            self.file_pos = None;
            self.source
                .read_exact(&mut self.block_records)
                .map_err(|e| format!("read {} variant block payload: {e}", self.path.display()))?;
            self.file_pos = block_data_offset.checked_add(block_bytes as u64);
            self.block_records_lead = 0;
            self.block_records_len = block_bytes;
        }
        self.block_record_cursor = 0;
        self.record_offset = block_data_offset;
        self.block_payload_loaded = true;
        Ok(())
    }

    fn load_block_metadata(&mut self, block_idx: usize) -> Result<(), String> {
        if self.current_block == Some(block_idx) {
            return Ok(());
        }
        let block_start = block_idx.saturating_mul(PGEN_BLOCK_VARIANTS);
        if block_start >= self.n_variants {
            return Err(format!("PGEN block index out of range: {block_idx}"));
        }
        let rows = (self.n_variants - block_start).min(PGEN_BLOCK_VARIANTS);
        let block_data_offset = *self.variant_block_offsets.get(block_idx).ok_or_else(|| {
            format!(
                "{}: missing variant block offset {block_idx}",
                self.path.display()
            )
        })?;
        let next_block_offset = self
            .variant_block_offsets
            .get(block_idx + 1)
            .copied()
            .unwrap_or(self.file_size);
        if block_data_offset > next_block_offset || next_block_offset > self.file_size {
            return Err(format!(
                "{}: invalid PGEN block offsets",
                self.path.display()
            ));
        }
        let meta_start = *self.block_meta_offsets.get(block_idx).ok_or_else(|| {
            format!(
                "{}: missing block metadata offset {block_idx}",
                self.path.display()
            )
        })?;
        let type_bytes_len = rows.saturating_mul(self.record_type_bits).div_ceil(8);
        let length_bytes_len = rows
            .checked_mul(self.record_length_bytes)
            .ok_or_else(|| "PGEN block length table size overflow".to_string())?;
        let need_meta_bytes = type_bytes_len
            .checked_add(length_bytes_len)
            .ok_or_else(|| "PGEN block metadata size overflow".to_string())?;
        let meta_end = meta_start
            .checked_add(need_meta_bytes as u64)
            .ok_or_else(|| "PGEN block metadata offset overflow".to_string())?;
        if meta_end > self.file_size {
            return Err(format!(
                "{}: truncated PGEN block metadata at block {block_idx}",
                self.path.display()
            ));
        }
        let (packed_types, packed_lengths) = if let Some(mem) = self.source.memory_bytes() {
            let start = meta_start as usize;
            (
                &mem[start..start + type_bytes_len],
                &mem[start + type_bytes_len..start + need_meta_bytes],
            )
        } else {
            // Positioned reads preserve the sequential cursor on Unix.
            // On sequential block scans, batch up to 4 MiB of contiguous metadata
            // into `meta_cache` to avoid two small RPCs per block.
            let cache_end = self
                .meta_cache_start
                .saturating_add(self.meta_cache.len() as u64);
            if meta_start < self.meta_cache_start || meta_end > cache_end {
                const META_PREFETCH_BYTES: usize = 4 << 20;
                let sequential = self
                    .current_block
                    .map_or(block_idx == 0, |prev| block_idx == prev.saturating_add(1));
                let meta_limit = self
                    .variant_block_offsets
                    .first()
                    .copied()
                    .unwrap_or(self.file_size)
                    .min(self.file_size);
                let fetch_len = if sequential && meta_limit > meta_start {
                    let avail = (meta_limit - meta_start).min(usize::MAX as u64) as usize;
                    META_PREFETCH_BYTES
                        .max(need_meta_bytes)
                        .min(avail)
                        .max(need_meta_bytes)
                } else {
                    need_meta_bytes
                };
                self.meta_cache.resize(fetch_len, 0);
                if let Err(err) = self
                    .source
                    .read_exact_at(&mut self.meta_cache[..fetch_len], meta_start)
                {
                    self.meta_cache.clear();
                    return Err(format!(
                        "read {} block metadata: {err}",
                        self.path.display()
                    ));
                }
                self.meta_cache_start = meta_start;
            }
            let rel = (meta_start - self.meta_cache_start) as usize;
            (
                &self.meta_cache[rel..rel + type_bytes_len],
                &self.meta_cache[rel + type_bytes_len..rel + need_meta_bytes],
            )
        };
        let mut record_types = Vec::with_capacity(rows);
        let mut record_lengths = Vec::with_capacity(rows);
        for idx in 0..rows {
            let record_type = if self.record_type_bits == 4 {
                let byte = packed_types[idx >> 1];
                if idx & 1 == 0 {
                    byte & 0x0f
                } else {
                    byte >> 4
                }
            } else {
                packed_types[idx]
            };
            record_types.push(record_type);
            let start = idx * self.record_length_bytes;
            let mut length = 0usize;
            for (byte_idx, &byte) in packed_lengths[start..start + self.record_length_bytes]
                .iter()
                .enumerate()
            {
                length |= (byte as usize) << (byte_idx * 8);
            }
            let record_type = record_types[idx];
            if length == 0 && record_type & 0x07 != 5 {
                return Err(format!(
                    "{}: variant {} has an empty PGEN record",
                    self.path.display(),
                    block_start + idx
                ));
            }
            record_lengths.push(length);
        }
        if record_types
            .first()
            .is_some_and(|record_type| matches!(record_type & 0x07, 2 | 3))
        {
            return Err(format!(
                "{}: first variant in PGEN block {} uses LD compression",
                self.path.display(),
                block_idx
            ));
        }
        let total_record_bytes = record_lengths
            .iter()
            .try_fold(0u64, |acc, &len| acc.checked_add(len as u64))
            .ok_or_else(|| "PGEN variant-block record-size overflow".to_string())?;
        if block_data_offset
            .checked_add(total_record_bytes)
            .unwrap_or(u64::MAX)
            > next_block_offset
        {
            return Err(format!(
                "{}: PGEN record lengths exceed their block boundary",
                self.path.display()
            ));
        }
        let block_bytes = usize::try_from(total_record_bytes).map_err(|_| {
            format!(
                "{}: PGEN variant block is too large for this platform",
                self.path.display()
            )
        })?;
        let mut record_offsets = Vec::with_capacity(rows + 1);
        let mut record_cursor = 0usize;
        let mut anchor_rows = Vec::with_capacity(rows);
        for (row, (&record_type, &record_len)) in
            record_types.iter().zip(&record_lengths).enumerate()
        {
            record_offsets.push(record_cursor);
            record_cursor = record_cursor
                .checked_add(record_len)
                .ok_or_else(|| "PGEN block record offsets overflow".to_string())?;
            if !matches!(record_type & 0x07, 2 | 3) {
                anchor_rows.push(row);
            }
        }
        record_offsets.push(record_cursor);
        if record_cursor != block_bytes {
            return Err(format!(
                "{}: PGEN block record lengths do not match indexed payload",
                self.path.display()
            ));
        }
        self.block_meta = BlockMeta {
            record_types,
            record_lengths,
            record_offsets,
            anchor_rows,
        };
        self.current_block = Some(block_idx);
        self.block_records.clear();
        self.block_records_lead = 0;
        self.block_records_len = 0;
        self.block_record_cursor = 0;
        self.record_offset = block_data_offset;
        self.block_payload_loaded = false;
        Ok(())
    }

    fn read_variable_sparse_row_with_scratch(
        &self,
        source_row: usize,
        out: &mut [u8],
        record_bytes: &mut Vec<u8>,
        current: &mut [u8],
        base: &mut [u8],
    ) -> Result<(), String> {
        let block_idx = source_row / PGEN_BLOCK_VARIANTS;
        let block_start = block_idx * PGEN_BLOCK_VARIANTS;
        let local_row = source_row - block_start;
        if out.len() < self.bytes_per_variant
            || current.len() < self.bytes_per_variant
            || base.len() < self.bytes_per_variant
            || self.current_block != Some(block_idx)
            || local_row >= self.block_meta.record_types.len()
        {
            return Err("invalid sparse PGEN row request".to_string());
        }
        let first_anchor_idx = self
            .block_meta
            .anchor_rows
            .partition_point(|&anchor| anchor <= local_row)
            .saturating_sub(1);
        let anchor_row = *self
            .block_meta
            .anchor_rows
            .get(first_anchor_idx)
            .ok_or_else(|| format!("PGEN block {block_idx} has no preceding anchor"))?;
        let read_and_decode_row = |row: usize,
                                   record_buf: &mut Vec<u8>,
                                   cur: &mut [u8],
                                   bas: &mut [u8]|
         -> Result<(), String> {
            let rec_start = self.block_meta.record_offsets[row];
            let rec_end = self.block_meta.record_offsets[row + 1];
            let rec_len = rec_end - rec_start;
            if let Some(mem) = self.source.memory_bytes() {
                let file_offset = self.variant_block_offsets[block_idx]
                    .checked_add(rec_start as u64)
                    .ok_or_else(|| "PGEN sparse row offset overflow".to_string())?;
                let start = usize::try_from(file_offset)
                    .map_err(|_| "PGEN sparse row offset overflow".to_string())?;
                let end = start
                    .checked_add(rec_len)
                    .ok_or_else(|| "PGEN sparse row offset overflow".to_string())?;
                if end > mem.len() {
                    return Err(format!(
                        "{}: sparse PGEN record exceeds in-memory buffer",
                        self.path.display()
                    ));
                }
                return decode_packed_record(
                    self.block_meta.record_types[row],
                    &mem[start..end],
                    self.n_samples,
                    block_start + row,
                    &self.path,
                    cur,
                    bas,
                );
            }
            record_buf.clear();
            record_buf.resize(rec_len, 0);
            if rec_len > 0 {
                let file_offset = self.variant_block_offsets[block_idx]
                    .checked_add(rec_start as u64)
                    .ok_or_else(|| "PGEN sparse row offset overflow".to_string())?;
                self.source
                    .read_exact_at(&mut record_buf[..rec_len], file_offset)?;
            }
            decode_packed_record(
                self.block_meta.record_types[row],
                &record_buf[..rec_len],
                self.n_samples,
                block_start + row,
                &self.path,
                cur,
                bas,
            )
        };
        let cur = &mut current[..self.bytes_per_variant];
        let bas = &mut base[..self.bytes_per_variant];
        // Every record strictly between `anchor_row` and `local_row` is an LD
        // difflist (type 2 or 3) that reads `base` without modifying it.
        // Reading only the anchor record and (when distinct) the target record
        // avoids allocating or decoding long intermediate LD chains.
        read_and_decode_row(anchor_row, record_bytes, cur, bas)?;
        if local_row != anchor_row {
            read_and_decode_row(local_row, record_bytes, cur, bas)?;
        }
        for (dst, &category_byte) in out[..self.bytes_per_variant].iter_mut().zip(cur.iter()) {
            *dst = pgen_category_byte_to_row_byte(category_byte);
        }
        clear_unused_output_lanes(&mut out[..self.bytes_per_variant], self.n_samples);
        Ok(())
    }

    fn read_variable_rows(
        &mut self,
        source_start: usize,
        rows: usize,
        out: &mut [u8],
    ) -> Result<(), String> {
        let mut rows_read = 0usize;
        while rows_read < rows {
            let source_row = source_start + rows_read;
            let block_idx = source_row / PGEN_BLOCK_VARIANTS;
            self.load_block(block_idx)?;
            let block_start = block_idx * PGEN_BLOCK_VARIANTS;
            let local_start = source_row - block_start;
            let block_rows = self.block_meta.record_types.len();
            let local_rows = (rows - rows_read).min(block_rows - local_start);
            let output_start = rows_read * self.bytes_per_variant;
            let output_end = output_start + local_rows * self.bytes_per_variant;
            self.read_variable_block_range(
                local_start,
                local_rows,
                &mut out[output_start..output_end],
            )?;
            rows_read += local_rows;
        }
        Ok(())
    }

    fn read_variable_block_range(
        &self,
        local_start: usize,
        rows: usize,
        out: &mut [u8],
    ) -> Result<(), String> {
        let local_end = local_start + rows;
        let block_rows = self.block_meta.record_types.len();
        if local_end > block_rows || out.len() != rows * self.bytes_per_variant {
            return Err("invalid PGEN block output range".to_string());
        }

        #[derive(Clone, Copy)]
        struct DecodeTask {
            variant_start: usize,
            variant_end: usize,
            output_start: usize,
        }

        let anchors = &self.block_meta.anchor_rows;
        let first_anchor = anchors
            .partition_point(|&anchor| anchor <= local_start)
            .saturating_sub(1);
        let end_anchor = anchors.partition_point(|&anchor| anchor < local_end);
        let anchors_per_task = pgen_parallel_anchors_per_task(
            end_anchor.saturating_sub(first_anchor),
            self.bytes_per_variant,
        );
        let mut tasks = Vec::new();
        let mut anchor_idx = first_anchor;
        while anchor_idx < anchors.len() && anchors[anchor_idx] < local_end {
            let task_anchor_end = (anchor_idx + anchors_per_task).min(anchors.len());
            let variant_start = anchors[anchor_idx];
            let variant_end = if task_anchor_end < anchors.len() {
                anchors[task_anchor_end]
            } else {
                block_rows
            }
            .min(local_end);
            tasks.push(DecodeTask {
                variant_start,
                variant_end,
                output_start: variant_start.max(local_start),
            });
            if variant_end == local_end {
                break;
            }
            anchor_idx = task_anchor_end;
        }
        if tasks.is_empty() {
            return Err("PGEN block range has no preceding anchor variant".to_string());
        }

        let decode_task_into = |task: &DecodeTask, task_output: &mut [u8]| -> Result<(), String> {
            let output_rows = task.variant_end - task.output_start;
            let expected_len = output_rows
                .checked_mul(self.bytes_per_variant)
                .ok_or_else(|| "PGEN task output size overflow".to_string())?;
            if task_output.len() != expected_len {
                return Err("invalid PGEN task output slice".to_string());
            }
            let block_start = self
                .current_block
                .unwrap_or_default()
                .saturating_mul(PGEN_BLOCK_VARIANTS);
            let mut current = vec![0u8; self.bytes_per_variant];
            let mut base = vec![0u8; self.bytes_per_variant];
            for variant in task.variant_start..task.variant_end {
                let record_type = self.block_meta.record_types[variant];
                let record_start = self.block_meta.record_offsets[variant];
                let record_end = self.block_meta.record_offsets[variant + 1];
                decode_packed_record(
                    record_type,
                    &self.block_records_payload()[record_start..record_end],
                    self.n_samples,
                    block_start + variant,
                    &self.path,
                    &mut current,
                    &mut base,
                )?;
                if variant >= task.output_start {
                    let row_offset = (variant - task.output_start) * self.bytes_per_variant;
                    for (dst, &category_byte) in task_output
                        [row_offset..row_offset + self.bytes_per_variant]
                        .iter_mut()
                        .zip(current.iter())
                    {
                        *dst = pgen_category_byte_to_row_byte(category_byte);
                    }
                }
            }
            Ok(())
        };

        let expected_output_len = tasks.iter().try_fold(0usize, |total, task| {
            (task.variant_end - task.output_start)
                .checked_mul(self.bytes_per_variant)
                .and_then(|task_len| total.checked_add(task_len))
        });
        if expected_output_len != Some(out.len()) {
            return Err(format!(
                "PGEN task ranges cover {} bytes, output has {}",
                expected_output_len.unwrap_or(usize::MAX),
                out.len()
            ));
        }
        let mut task_outputs = Vec::with_capacity(tasks.len());
        let mut output_remainder = out;
        for task in &tasks {
            let task_len = (task.variant_end - task.output_start) * self.bytes_per_variant;
            let (task_output, remainder) = output_remainder.split_at_mut(task_len);
            task_outputs.push(task_output);
            output_remainder = remainder;
        }

        let work = rows.saturating_mul(self.n_samples);
        if work >= PGEN_PARALLEL_WORK_THRESHOLD && tasks.len() > 1 {
            tasks
                .par_iter()
                .zip(task_outputs.into_par_iter())
                .try_for_each(|(task, task_output)| decode_task_into(task, task_output))?;
        } else {
            tasks
                .iter()
                .zip(task_outputs.into_iter())
                .try_for_each(|(task, task_output)| decode_task_into(task, task_output))?;
        }
        Ok(())
    }

    fn read_variable_rows_with_qc<F>(
        &mut self,
        source_start: usize,
        rows: usize,
        sample_selection: GenotypeSampleSelection<'_>,
        keep_variant: &F,
        mut out_packed: Option<&mut [u8]>,
        stats_out: &mut [GenotypeRowStats],
        keep_out: &mut [bool],
    ) -> Result<(), String>
    where
        F: Fn(usize, GenotypeRowStats) -> bool + Sync,
    {
        let mut rows_read = 0usize;
        while rows_read < rows {
            let source_row = source_start + rows_read;
            let block_idx = source_row / PGEN_BLOCK_VARIANTS;
            self.load_block(block_idx)?;
            let block_start = block_idx * PGEN_BLOCK_VARIANTS;
            let local_start = source_row - block_start;
            let block_rows = self.block_meta.record_types.len();
            let local_rows = (rows - rows_read).min(block_rows - local_start);
            let packed_start = rows_read * self.bytes_per_variant;
            let packed_end = packed_start + local_rows * self.bytes_per_variant;
            let packed_out = out_packed
                .as_deref_mut()
                .map(|out| &mut out[packed_start..packed_end]);
            self.read_variable_block_range_with_qc(
                local_start,
                local_rows,
                sample_selection,
                keep_variant,
                packed_out,
                &mut stats_out[rows_read..rows_read + local_rows],
                &mut keep_out[rows_read..rows_read + local_rows],
            )?;
            rows_read += local_rows;
        }
        Ok(())
    }

    fn read_variable_rows_to_values<T: PgenDosageValue>(
        &mut self,
        source_start: usize,
        rows: usize,
        out: &mut [T],
    ) -> Result<(), String> {
        let expected_len = rows
            .checked_mul(self.n_samples)
            .ok_or_else(|| "PGEN dosage block size overflow".to_string())?;
        if out.len() != expected_len {
            return Err(format!(
                "invalid PGEN dosage destination: got {}, need {expected_len}",
                out.len()
            ));
        }
        let mut rows_read = 0usize;
        while rows_read < rows {
            let source_row = source_start + rows_read;
            let block_idx = source_row / PGEN_BLOCK_VARIANTS;
            self.load_block(block_idx)?;
            let block_start = block_idx * PGEN_BLOCK_VARIANTS;
            let local_start = source_row - block_start;
            let block_rows = self.block_meta.record_types.len();
            let local_rows = (rows - rows_read).min(block_rows - local_start);
            let value_start = rows_read * self.n_samples;
            let value_end = value_start + local_rows * self.n_samples;
            self.read_variable_block_range_to_values(
                local_start,
                local_rows,
                &mut out[value_start..value_end],
            )?;
            rows_read += local_rows;
        }
        Ok(())
    }

    fn read_variable_block_range_to_values<T: PgenDosageValue>(
        &self,
        local_start: usize,
        rows: usize,
        out: &mut [T],
    ) -> Result<(), String> {
        let local_end = local_start + rows;
        let block_rows = self.block_meta.record_types.len();
        if local_end > block_rows || out.len() != rows * self.n_samples {
            return Err("invalid PGEN direct-dosage output range".to_string());
        }

        #[derive(Clone, Copy)]
        struct DecodeTask {
            variant_start: usize,
            variant_end: usize,
            output_start: usize,
        }

        let anchors = &self.block_meta.anchor_rows;
        let first_anchor = anchors
            .partition_point(|&anchor| anchor <= local_start)
            .saturating_sub(1);
        let end_anchor = anchors.partition_point(|&anchor| anchor < local_end);
        let anchors_per_task = pgen_parallel_anchors_per_task(
            end_anchor.saturating_sub(first_anchor),
            self.bytes_per_variant,
        );
        let mut tasks = Vec::new();
        let mut anchor_idx = first_anchor;
        while anchor_idx < anchors.len() && anchors[anchor_idx] < local_end {
            let task_anchor_end = (anchor_idx + anchors_per_task).min(anchors.len());
            let variant_start = anchors[anchor_idx];
            let variant_end = if task_anchor_end < anchors.len() {
                anchors[task_anchor_end]
            } else {
                block_rows
            }
            .min(local_end);
            tasks.push(DecodeTask {
                variant_start,
                variant_end,
                output_start: variant_start.max(local_start),
            });
            if variant_end == local_end {
                break;
            }
            anchor_idx = task_anchor_end;
        }
        if tasks.is_empty() {
            return Err("PGEN dosage range has no preceding anchor variant".to_string());
        }

        let block_start = self
            .current_block
            .unwrap_or_default()
            .saturating_mul(PGEN_BLOCK_VARIANTS);
        let decode_task_into = |task: &DecodeTask, task_output: &mut [T]| {
            let output_rows = task.variant_end - task.output_start;
            let expected_len = output_rows * self.n_samples;
            if task_output.len() != expected_len {
                return Err("invalid PGEN direct-dosage task output slice".to_string());
            }
            let mut current = vec![0u8; self.bytes_per_variant];
            let mut base = vec![0u8; self.bytes_per_variant];
            for variant in task.variant_start..task.variant_end {
                let record_type = self.block_meta.record_types[variant];
                let record_start = self.block_meta.record_offsets[variant];
                let record_end = self.block_meta.record_offsets[variant + 1];
                decode_packed_record(
                    record_type,
                    &self.block_records_payload()[record_start..record_end],
                    self.n_samples,
                    block_start + variant,
                    &self.path,
                    &mut current,
                    &mut base,
                )?;
                if variant >= task.output_start {
                    let row_idx = variant - task.output_start;
                    let row_start = row_idx * self.n_samples;
                    let row_end = row_start + self.n_samples;
                    decode_pgen_category_row_to_values(
                        &current,
                        self.n_samples,
                        &mut task_output[row_start..row_end],
                    );
                }
            }
            Ok(())
        };

        let mut task_outputs = Vec::with_capacity(tasks.len());
        let mut output_remainder = out;
        for task in &tasks {
            let task_len = (task.variant_end - task.output_start) * self.n_samples;
            let (task_output, remainder) = output_remainder.split_at_mut(task_len);
            task_outputs.push(task_output);
            output_remainder = remainder;
        }
        let work = rows.saturating_mul(self.n_samples);
        if work >= PGEN_PARALLEL_WORK_THRESHOLD && tasks.len() > 1 {
            tasks
                .par_iter()
                .zip(task_outputs.into_par_iter())
                .try_for_each(|(task, task_output)| decode_task_into(task, task_output))?;
        } else {
            tasks
                .iter()
                .zip(task_outputs.into_iter())
                .try_for_each(|(task, task_output)| decode_task_into(task, task_output))?;
        }
        Ok(())
    }

    fn read_variable_block_range_with_qc<F>(
        &self,
        local_start: usize,
        rows: usize,
        sample_selection: GenotypeSampleSelection<'_>,
        keep_variant: &F,
        out: Option<&mut [u8]>,
        stats_out: &mut [GenotypeRowStats],
        keep_out: &mut [bool],
    ) -> Result<(), String>
    where
        F: Fn(usize, GenotypeRowStats) -> bool + Sync,
    {
        let local_end = local_start + rows;
        let block_rows = self.block_meta.record_types.len();
        if local_end > block_rows
            || out
                .as_ref()
                .is_some_and(|packed| packed.len() != rows * self.bytes_per_variant)
            || stats_out.len() != rows
            || keep_out.len() != rows
        {
            return Err("invalid PGEN fused-QC output range".to_string());
        }

        #[derive(Clone, Copy)]
        struct DecodeTask {
            variant_start: usize,
            variant_end: usize,
            output_start: usize,
        }

        let anchors = &self.block_meta.anchor_rows;
        let first_anchor = anchors
            .partition_point(|&anchor| anchor <= local_start)
            .saturating_sub(1);
        let end_anchor = anchors.partition_point(|&anchor| anchor < local_end);
        let anchors_per_task = pgen_parallel_anchors_per_task(
            end_anchor.saturating_sub(first_anchor),
            self.bytes_per_variant,
        );
        let mut tasks = Vec::new();
        let mut anchor_idx = first_anchor;
        while anchor_idx < anchors.len() && anchors[anchor_idx] < local_end {
            let task_anchor_end = (anchor_idx + anchors_per_task).min(anchors.len());
            let variant_start = anchors[anchor_idx];
            let variant_end = if task_anchor_end < anchors.len() {
                anchors[task_anchor_end]
            } else {
                block_rows
            }
            .min(local_end);
            tasks.push(DecodeTask {
                variant_start,
                variant_end,
                output_start: variant_start.max(local_start),
            });
            if variant_end == local_end {
                break;
            }
            anchor_idx = task_anchor_end;
        }
        if tasks.is_empty() {
            return Err("PGEN fused-QC range has no preceding anchor variant".to_string());
        }

        let block_start = self
            .current_block
            .unwrap_or_default()
            .saturating_mul(PGEN_BLOCK_VARIANTS);
        let decode_task_into = |task: &DecodeTask,
                                mut task_output: Option<&mut [u8]>,
                                task_stats: &mut [GenotypeRowStats],
                                task_keep: &mut [bool]| {
            let output_rows = task.variant_end - task.output_start;
            let expected_packed = output_rows * self.bytes_per_variant;
            if task_output
                .as_deref()
                .is_some_and(|packed| packed.len() != expected_packed)
                || task_stats.len() != output_rows
                || task_keep.len() != output_rows
            {
                return Err("invalid PGEN fused-QC task output slice".to_string());
            }
            let mut current = vec![0u8; self.bytes_per_variant];
            let mut base = vec![0u8; self.bytes_per_variant];
            for variant in task.variant_start..task.variant_end {
                let record_type = self.block_meta.record_types[variant];
                let record_start = self.block_meta.record_offsets[variant];
                let record_end = self.block_meta.record_offsets[variant + 1];
                decode_packed_record(
                    record_type,
                    &self.block_records_payload()[record_start..record_end],
                    self.n_samples,
                    block_start + variant,
                    &self.path,
                    &mut current,
                    &mut base,
                )?;
                if variant >= task.output_start {
                    let row_idx = variant - task.output_start;
                    let row_start = row_idx * self.bytes_per_variant;
                    let row_end = row_start + self.bytes_per_variant;
                    let stats = count_pgen_category_row(&current, self.n_samples, sample_selection);
                    let keep = keep_variant(block_start + variant, stats);
                    task_stats[row_idx] = stats;
                    task_keep[row_idx] = keep;
                    if let Some(task_output) = task_output.as_deref_mut() {
                        if keep {
                            for (dst, &category_byte) in
                                task_output[row_start..row_end].iter_mut().zip(&current)
                            {
                                *dst = pgen_category_byte_to_row_byte(category_byte);
                            }
                            clear_unused_output_lanes(
                                &mut task_output[row_start..row_end],
                                self.n_samples,
                            );
                        } else {
                            task_output[row_start..row_end].fill(0);
                        }
                    }
                }
            }
            Ok(())
        };

        let mut task_packed_outputs: Vec<Option<&mut [u8]>> = Vec::with_capacity(tasks.len());
        if let Some(out) = out {
            let mut packed_remainder = out;
            for task in &tasks {
                let task_rows = task.variant_end - task.output_start;
                let packed_len = task_rows * self.bytes_per_variant;
                let (packed_task, packed_next) = packed_remainder.split_at_mut(packed_len);
                task_packed_outputs.push(Some(packed_task));
                packed_remainder = packed_next;
            }
        } else {
            task_packed_outputs.extend(tasks.iter().map(|_| None));
        }
        let mut task_stats_outputs = Vec::with_capacity(tasks.len());
        let mut stats_remainder = stats_out;
        let mut task_keep_outputs = Vec::with_capacity(tasks.len());
        let mut keep_remainder = keep_out;
        for task in &tasks {
            let task_rows = task.variant_end - task.output_start;
            let (stats_task, stats_next) = stats_remainder.split_at_mut(task_rows);
            task_stats_outputs.push(stats_task);
            stats_remainder = stats_next;
            let (keep_task, keep_next) = keep_remainder.split_at_mut(task_rows);
            task_keep_outputs.push(keep_task);
            keep_remainder = keep_next;
        }

        let work = rows.saturating_mul(self.n_samples);
        if work >= PGEN_PARALLEL_WORK_THRESHOLD && tasks.len() > 1 {
            tasks
                .par_iter()
                .zip(task_packed_outputs.into_par_iter())
                .zip(task_stats_outputs.into_par_iter())
                .zip(task_keep_outputs.into_par_iter())
                .try_for_each(|(((task, packed), stats), keep)| {
                    decode_task_into(task, packed, stats, keep)
                })?;
        } else {
            tasks
                .iter()
                .zip(task_packed_outputs.into_iter())
                .zip(task_stats_outputs.into_iter())
                .zip(task_keep_outputs.into_iter())
                .try_for_each(|(((task, packed), stats), keep)| {
                    decode_task_into(task, packed, stats, keep)
                })?;
        }
        Ok(())
    }

    fn read_variant_into(&mut self, out: &mut [u8]) -> Result<(), String> {
        if self.next_variant >= self.n_variants {
            return Err("PGEN read past end of variants".to_string());
        }
        if out.len() < self.bytes_per_variant {
            return Err("PGEN packed row destination is too small".to_string());
        }
        match self.mode {
            StorageMode::BedCompat => {
                self.source
                    .read_exact(&mut out[..self.bytes_per_variant])
                    .map_err(|e| {
                        format!("read {} BED-compatible PGEN row: {e}", self.path.display())
                    })?;
                self.record_offset = self
                    .record_offset
                    .saturating_add(self.bytes_per_variant as u64);
                self.next_variant += 1;
                return Ok(());
            }
            StorageMode::FixedHardcall => {
                self.record_buf.resize(self.bytes_per_variant, 0);
                self.source.read_exact(&mut self.record_buf).map_err(|e| {
                    format!("read {} fixed-width PGEN row: {e}", self.path.display())
                })?;
                let record = std::mem::take(&mut self.record_buf);
                let decoded = self.decode_uncompressed(&record);
                self.record_buf = record;
                decoded?;
                self.next_variant += 1;
            }
            StorageMode::Variable => {
                let block_idx = self.next_variant / PGEN_BLOCK_VARIANTS;
                if self.current_block != Some(block_idx) || !self.block_payload_loaded {
                    self.load_block(block_idx)?;
                }
                let local_idx = self.next_variant - block_idx * PGEN_BLOCK_VARIANTS;
                let record_type =
                    *self.block_meta.record_types.get(local_idx).ok_or_else(|| {
                        format!(
                            "{}: missing record type for variant {}",
                            self.path.display(),
                            self.next_variant
                        )
                    })?;
                let record_len =
                    *self
                        .block_meta
                        .record_lengths
                        .get(local_idx)
                        .ok_or_else(|| {
                            format!(
                                "{}: missing record length for variant {}",
                                self.path.display(),
                                self.next_variant
                            )
                        })?;
                let record_end = self
                    .block_record_cursor
                    .checked_add(record_len)
                    .ok_or_else(|| "PGEN block record cursor overflow".to_string())?;
                if record_end > self.block_records_len {
                    return Err(format!(
                        "{}: variant {} record exceeds the loaded PGEN block payload",
                        self.path.display(),
                        self.next_variant
                    ));
                }
                let record_start = self.block_record_cursor;
                self.block_record_cursor = record_end;
                let record_slice = match &self.source {
                    PgenSource::Memory { bytes, .. } => {
                        &bytes[self.block_records_lead + record_start
                            ..self.block_records_lead + record_end]
                    }
                    PgenSource::File(_) => {
                        &self.block_records[self.block_records_lead + record_start
                            ..self.block_records_lead + record_end]
                    }
                };
                let decoded = decode_packed_record(
                    record_type,
                    record_slice,
                    self.n_samples,
                    self.next_variant,
                    &self.path,
                    &mut self.current_categories,
                    &mut self.base_categories,
                );
                decoded?;
                self.record_offset = self.record_offset.saturating_add(record_len as u64);
                self.next_variant += 1;
            }
        }
        for (dst, &src) in out[..self.bytes_per_variant]
            .iter_mut()
            .zip(&self.current_categories)
        {
            *dst = pgen_category_byte_to_row_byte(src);
        }
        clear_unused_output_lanes(&mut out[..self.bytes_per_variant], self.n_samples);
        Ok(())
    }

    fn decode_uncompressed(&mut self, record: &[u8]) -> Result<(), String> {
        decode_packed_record(
            0,
            record,
            self.n_samples,
            self.next_variant,
            &self.path,
            &mut self.current_categories,
            &mut self.base_categories,
        )
    }
}

fn decode_packed_record(
    record_type: u8,
    record: &[u8],
    n_samples: usize,
    variant_idx: usize,
    path: &Path,
    current: &mut [u8],
    base: &mut [u8],
) -> Result<(), String> {
    let packed_len = n_samples.div_ceil(4);
    if n_samples == 0 || current.len() != packed_len || base.len() != packed_len {
        return Err(format!(
            "{}: invalid packed category state for {} samples",
            path.display(),
            n_samples
        ));
    }
    if record_type & 0x08 != 0 {
        return Err(format!(
            "{}: multi-allelic hard calls are not supported (variant {variant_idx})",
            path.display()
        ));
    }

    let compression = record_type & 0x07;
    match compression {
        0 => {
            if record.len() < packed_len {
                return Err(format!(
                    "{}: truncated uncompressed PGEN hard-call track at variant {variant_idx}",
                    path.display()
                ));
            }
            current.copy_from_slice(&record[..packed_len]);
            clear_unused_output_lanes(current, n_samples);
            base.copy_from_slice(current);
        }
        1 => {
            decode_one_bit_packed(record, n_samples, path, variant_idx, current)?;
            clear_unused_output_lanes(current, n_samples);
            base.copy_from_slice(current);
        }
        2 | 3 => {
            current.copy_from_slice(base);
            let mut pos = 0usize;
            apply_difflist(record, &mut pos, n_samples, |sample, category| {
                set_packed_category(current, sample, category);
            })?;
            if compression == 3 {
                invert_packed_categories(current);
            }
            clear_unused_output_lanes(current, n_samples);
        }
        4 | 6 | 7 => {
            let common = match compression {
                4 => 0,
                6 => 2,
                _ => 3,
            };
            current.fill(common * 0x55);
            let mut pos = 0usize;
            apply_difflist(record, &mut pos, n_samples, |sample, category| {
                set_packed_category(current, sample, category);
            })?;
            clear_unused_output_lanes(current, n_samples);
            base.copy_from_slice(current);
        }
        5 => {
            current.fill(0);
            base.copy_from_slice(current);
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn hardcall_track_end(record: &[u8], compression: u8, n_samples: usize) -> Result<usize, String> {
    let packed_len = n_samples.div_ceil(4);
    let mut pos = match compression {
        0 => {
            if record.len() < packed_len {
                return Err("truncated uncompressed PGEN hard-call track".to_string());
            }
            packed_len
        }
        1 => {
            let one_bit_end = 1usize
                .checked_add(n_samples.div_ceil(8))
                .ok_or_else(|| "PGEN one-bit array size overflow".to_string())?;
            if record.len() < one_bit_end {
                return Err("truncated one-bit PGEN hard-call track".to_string());
            }
            one_bit_end
        }
        2 | 3 | 4 | 6 | 7 => 0,
        5 => return Ok(0),
        other => return Err(format!("unsupported PGEN compression mode {other}")),
    };
    if matches!(compression, 1 | 2 | 3 | 4 | 6 | 7) {
        apply_difflist(record, &mut pos, n_samples, |_, _| {})?;
    }
    Ok(pos)
}

fn decode_phase_bits_for_record(
    path: &Path,
    source_variant: usize,
    record_type: u8,
    record: &[u8],
    hardcall_row: &[u8],
    n_samples: usize,
    phase_present: &mut [u64],
    phase_orientation: &mut [u64],
) -> Result<(), String> {
    if phase_present.len() != n_samples.div_ceil(64)
        || phase_orientation.len() != phase_present.len()
        || hardcall_row.len() < n_samples.div_ceil(4)
    {
        return Err("invalid PGEN phase row buffers".to_owned());
    }
    let aux2_start = hardcall_track_end(record, record_type & 0x07, n_samples)
        .map_err(|err| format!("{}: variant {source_variant}: {err}", path.display()))?;
    let aux2 = record.get(aux2_start..).ok_or_else(|| {
        format!(
            "{}: truncated PGEN phase auxiliary track at variant {source_variant}",
            path.display()
        )
    })?;
    let Some(&header) = aux2.first() else {
        return Err(format!(
            "{}: empty PGEN phase auxiliary track at variant {source_variant}",
            path.display()
        ));
    };
    let het_count = (0..n_samples)
        .filter(|&sample| packed_row_code(hardcall_row, sample) == 0b10)
        .count();
    let (info_start, info_end, phase_mask) = if header & 1 == 0 {
        let info_bytes = (het_count + 1).div_ceil(8);
        if aux2.len() < info_bytes {
            return Err(format!(
                "{}: truncated PGEN phase-info bits at variant {source_variant}",
                path.display()
            ));
        }
        (0usize, info_bytes, None)
    } else {
        let presence_bytes = (het_count + 1).div_ceil(8);
        if aux2.len() < presence_bytes {
            return Err(format!(
                "{}: truncated PGEN phase-present mask at variant {source_variant}",
                path.display()
            ));
        }
        let phase_count = (0..het_count)
            .filter(|&het_idx| bit_at(aux2, het_idx + 1))
            .count();
        let info_bytes = phase_count.div_ceil(8);
        let info_end = presence_bytes
            .checked_add(info_bytes)
            .ok_or_else(|| "PGEN phase-info length overflow".to_owned())?;
        if aux2.len() < info_end {
            return Err(format!(
                "{}: truncated PGEN phase-info bits at variant {source_variant}",
                path.display()
            ));
        }
        (presence_bytes, info_end, Some(aux2))
    };

    let mut het_idx = 0usize;
    let mut phase_idx = 0usize;
    for sample in 0..n_samples {
        if packed_row_code(hardcall_row, sample) != 0b10 {
            continue;
        }
        let phase_available = phase_mask
            .map(|presence| bit_at(presence, het_idx + 1))
            .unwrap_or(true);
        het_idx += 1;
        if !phase_available {
            continue;
        }
        let orientation = if header & 1 == 0 {
            bit_at(aux2, het_idx)
        } else {
            let phase = bit_at(&aux2[info_start..info_end], phase_idx);
            phase_idx += 1;
            phase
        };
        set_phase_bit(phase_present, sample);
        if orientation {
            set_phase_bit(phase_orientation, sample);
        }
    }
    Ok(())
}

#[inline]
fn set_phase_bit(bits: &mut [u64], sample: usize) {
    bits[sample >> 6] |= 1u64 << (sample & 63);
}

#[inline]
fn packed_row_code(row: &[u8], sample: usize) -> u8 {
    (row[sample >> 2] >> ((sample & 3) * 2)) & 0x03
}

#[inline]
fn bit_at(bytes: &[u8], bit_index: usize) -> bool {
    bytes
        .get(bit_index >> 3)
        .is_some_and(|byte| (byte >> (bit_index & 7)) & 1 != 0)
}

fn decode_one_bit_packed(
    record: &[u8],
    n_samples: usize,
    path: &Path,
    variant_idx: usize,
    out: &mut [u8],
) -> Result<(), String> {
    let pair_code = *record
        .first()
        .ok_or_else(|| format!("{}: truncated one-bit PGEN record", path.display()))?;
    let pair_idx = one_bit_pair_index(pair_code).ok_or_else(|| {
        format!(
            "{}: invalid PGEN one-bit category pair {pair_code} at variant {variant_idx}",
            path.display()
        )
    })?;
    let bit_bytes = n_samples.div_ceil(8);
    let bit_end = 1usize
        .checked_add(bit_bytes)
        .ok_or_else(|| "PGEN one-bit array size overflow".to_string())?;
    if record.len() < bit_end {
        return Err(format!(
            "{}: truncated PGEN one-bit array at variant {variant_idx}",
            path.display()
        ));
    }
    let bits = &record[1..bit_end];
    for (packed_idx, packed_byte) in out.iter_mut().enumerate() {
        let first_sample = packed_idx * 4;
        let bit_byte = bits[first_sample >> 3];
        let selector = (bit_byte >> (first_sample & 7)) & 0x0f;
        *packed_byte = ONE_BIT_NIBBLE_LUT[pair_idx][selector as usize];
    }
    let mut pos = bit_end;
    apply_difflist(record, &mut pos, n_samples, |sample, category| {
        set_packed_category(out, sample, category);
    })?;
    Ok(())
}

#[inline]
fn clear_unused_output_lanes(packed: &mut [u8], n_samples: usize) {
    let used_in_last_byte = n_samples & 3;
    if used_in_last_byte != 0 {
        if let Some(last) = packed.last_mut() {
            let mask = (1u16 << (used_in_last_byte * 2)) - 1;
            *last &= mask as u8;
        }
    }
}

fn read_standard_dimensions<R: Read + Seek>(
    file: &mut R,
    path: &Path,
) -> Result<(usize, usize, u8), String> {
    file.seek(SeekFrom::Start(3))
        .map_err(|e| format!("seek {} header: {e}", path.display()))?;
    let mut dims = [0u8; 9];
    file.read_exact(&mut dims)
        .map_err(|e| format!("read {} dimensions: {e}", path.display()))?;
    let n_variants = u32::from_le_bytes(dims[0..4].try_into().unwrap()) as usize;
    let n_samples = u32::from_le_bytes(dims[4..8].try_into().unwrap()) as usize;
    if n_variants == 0 || n_samples == 0 {
        return Err(format!(
            "{}: PGEN header reports zero samples or variants",
            path.display()
        ));
    }
    Ok((n_variants, n_samples, dims[8]))
}

fn validate_dimensions(
    path: &Path,
    header_samples: usize,
    header_variants: usize,
    psam_samples: usize,
    expected_variants: usize,
) -> Result<(), String> {
    if header_samples != psam_samples {
        return Err(format!(
            "{}: PGEN/PSAM sample count mismatch (pgen={header_samples}, psam={psam_samples})",
            path.display()
        ));
    }
    if header_variants != expected_variants {
        return Err(format!(
            "{}: PGEN variant count mismatch (header={header_variants}, expected={expected_variants})",
            path.display()
        ));
    }
    Ok(())
}

const fn build_pgen_category_byte_to_row_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut byte = 0usize;
    while byte < lut.len() {
        let mut lane = 0usize;
        while lane < 4 {
            let category = ((byte >> (lane * 2)) & 0x03) as u8;
            let row_code = match category {
                0 => 0b00,
                1 => 0b10,
                2 => 0b11,
                _ => 0b01,
            };
            lut[byte] |= row_code << (lane * 2);
            lane += 1;
        }
        byte += 1;
    }
    lut
}

const PGEN_CATEGORY_BYTE_TO_ROW_LUT: [u8; 256] = build_pgen_category_byte_to_row_lut();

const fn build_pgen_category_byte_to_dosage_lut() -> [[u8; 4]; 256] {
    let mut lut = [[0u8; 4]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut lane = 0usize;
        while lane < 4 {
            let category = ((byte >> (lane * 2)) & 0x03) as u8;
            lut[byte][lane] = match category {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 3,
            };
            lane += 1;
        }
        byte += 1;
    }
    lut
}

const fn build_bed_byte_to_dosage_lut() -> [[u8; 4]; 256] {
    let mut lut = [[0u8; 4]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut lane = 0usize;
        while lane < 4 {
            let code = ((byte >> (lane * 2)) & 0x03) as u8;
            lut[byte][lane] = match code {
                0 => 0,
                1 => 3,
                2 => 1,
                _ => 2,
            };
            lane += 1;
        }
        byte += 1;
    }
    lut
}

const PGEN_CATEGORY_BYTE_TO_DOSAGE_LUT: [[u8; 4]; 256] = build_pgen_category_byte_to_dosage_lut();
const BED_BYTE_TO_DOSAGE_LUT: [[u8; 4]; 256] = build_bed_byte_to_dosage_lut();

#[inline]
pub(crate) fn pgen_category_byte_to_row_byte(byte: u8) -> u8 {
    PGEN_CATEGORY_BYTE_TO_ROW_LUT[byte as usize]
}

fn decode_pgen_category_row_to_values<T: PgenDosageValue>(
    row: &[u8],
    n_samples: usize,
    out: &mut [T],
) {
    debug_assert!(out.len() >= n_samples);
    for (byte_idx, &byte) in row.iter().enumerate() {
        let sample_start = byte_idx * 4;
        if sample_start >= n_samples {
            break;
        }
        let lane_count = (n_samples - sample_start).min(4);
        let codes = PGEN_CATEGORY_BYTE_TO_DOSAGE_LUT[byte as usize];
        for lane in 0..lane_count {
            out[sample_start + lane] = T::from_raw_genotype_code(codes[lane]);
        }
    }
}

pub(crate) fn decode_bed_row_to_values<T: PgenDosageValue>(
    row: &[u8],
    n_samples: usize,
    out: &mut [T],
) {
    debug_assert!(out.len() >= n_samples);
    for (byte_idx, &byte) in row.iter().enumerate() {
        let sample_start = byte_idx * 4;
        if sample_start >= n_samples {
            break;
        }
        let lane_count = (n_samples - sample_start).min(4);
        let codes = BED_BYTE_TO_DOSAGE_LUT[byte as usize];
        for lane in 0..lane_count {
            out[sample_start + lane] = T::from_raw_genotype_code(codes[lane]);
        }
    }
}

pub(crate) fn count_bed_genotype_row(
    row: &[u8],
    n_samples: usize,
    sample_selection: GenotypeSampleSelection<'_>,
) -> GenotypeRowStats {
    count_two_bit_genotypes(row, n_samples, sample_selection, false)
}

fn count_pgen_category_row(
    row: &[u8],
    n_samples: usize,
    sample_selection: GenotypeSampleSelection<'_>,
) -> GenotypeRowStats {
    count_two_bit_genotypes(row, n_samples, sample_selection, true)
}

fn count_two_bit_genotypes(
    row: &[u8],
    n_samples: usize,
    sample_selection: GenotypeSampleSelection<'_>,
    pgen_categories: bool,
) -> GenotypeRowStats {
    if let GenotypeSampleSelection::Include(indices) = sample_selection {
        let mut counts = GenotypeRowStats {
            sample_count: indices.len(),
            ..GenotypeRowStats::default()
        };
        for &sample_idx in indices {
            let code = (row[sample_idx / 4] >> ((sample_idx % 4) * 2)) & 0x03;
            match (pgen_categories, code) {
                (_, 0) => {}
                (true, 1) | (false, 2) => counts.heterozygote_count += 1,
                (true, 2) | (false, 3) => counts.homozygous_alt_count += 1,
                (true, 3) | (false, 1) => counts.missing_count += 1,
                _ => unreachable!("two-bit genotype code is in range"),
            }
        }
        return counts;
    }

    let mut counts = GenotypeRowStats {
        sample_count: n_samples,
        ..GenotypeRowStats::default()
    };
    let full_bytes = n_samples / 4;
    for &byte in row.iter().take(full_bytes) {
        let low = byte & 0x55;
        let high = (byte >> 1) & 0x55;
        if pgen_categories {
            counts.missing_count += (low & high).count_ones() as usize;
            counts.heterozygote_count += (low & !high).count_ones() as usize;
            counts.homozygous_alt_count += (!low & high & 0x55).count_ones() as usize;
        } else {
            counts.missing_count += (low & !high).count_ones() as usize;
            counts.heterozygote_count += (!low & high & 0x55).count_ones() as usize;
            counts.homozygous_alt_count += (low & high).count_ones() as usize;
        }
    }
    let remainder = n_samples & 3;
    if remainder > 0 {
        let byte = row[full_bytes];
        for lane in 0..remainder {
            let code = (byte >> (lane * 2)) & 0x03;
            match (pgen_categories, code) {
                (_, 0) => {}
                (true, 1) | (false, 2) => counts.heterozygote_count += 1,
                (true, 2) | (false, 3) => counts.homozygous_alt_count += 1,
                (true, 3) | (false, 1) => counts.missing_count += 1,
                _ => unreachable!("two-bit genotype code is in range"),
            }
        }
    }
    if let GenotypeSampleSelection::Exclude(indices) = sample_selection {
        counts.sample_count = n_samples.saturating_sub(indices.len());
        for &sample_idx in indices {
            let code = (row[sample_idx / 4] >> ((sample_idx % 4) * 2)) & 0x03;
            match (pgen_categories, code) {
                (_, 0) => {}
                (true, 1) | (false, 2) => counts.heterozygote_count -= 1,
                (true, 2) | (false, 3) => counts.homozygous_alt_count -= 1,
                (true, 3) | (false, 1) => counts.missing_count -= 1,
                _ => unreachable!("two-bit genotype code is in range"),
            }
        }
    }
    counts
}

const ONE_BIT_PAIR_CATEGORIES: [(u8, u8); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

const fn build_one_bit_nibble_lut() -> [[u8; 16]; 6] {
    let mut lut = [[0u8; 16]; 6];
    let mut pair_idx = 0usize;
    while pair_idx < ONE_BIT_PAIR_CATEGORIES.len() {
        let (low, high) = ONE_BIT_PAIR_CATEGORIES[pair_idx];
        let mut selector = 0usize;
        while selector < 16 {
            let mut lane = 0usize;
            while lane < 4 {
                let category = if (selector >> lane) & 1 == 0 {
                    low
                } else {
                    high
                };
                lut[pair_idx][selector] |= category << (lane * 2);
                lane += 1;
            }
            selector += 1;
        }
        pair_idx += 1;
    }
    lut
}

const ONE_BIT_NIBBLE_LUT: [[u8; 16]; 6] = build_one_bit_nibble_lut();

#[inline]
fn one_bit_pair_index(pair_code: u8) -> Option<usize> {
    match pair_code {
        1 => Some(0),
        2 => Some(1),
        3 => Some(2),
        5 => Some(3),
        6 => Some(4),
        9 => Some(5),
        _ => None,
    }
}

#[inline]
#[cfg(test)]
fn one_bit_nibble_to_packed(pair_code: u8, selector_nibble: u8) -> Result<u8, String> {
    let pair_idx = one_bit_pair_index(pair_code)
        .ok_or_else(|| format!("invalid PGEN one-bit category pair {pair_code}"))?;
    Ok(ONE_BIT_NIBBLE_LUT[pair_idx][(selector_nibble & 0x0f) as usize])
}

#[inline]
fn set_packed_category(packed: &mut [u8], sample: usize, category: u8) {
    let byte = &mut packed[sample >> 2];
    let shift = (sample & 3) * 2;
    let mask = 0x03 << shift;
    *byte = (*byte & !mask) | ((category & 0x03) << shift);
}

#[inline]
fn invert_packed_categories(packed: &mut [u8]) {
    for byte in packed {
        let low_bits = *byte & 0x55;
        let swap_high_bits = (!low_bits) & 0x55;
        *byte ^= swap_high_bits << 1;
    }
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut value = 0u32;
    for byte_idx in 0..5u32 {
        let byte = *data
            .get(*pos)
            .ok_or_else(|| "truncated PGEN varint".to_string())?;
        *pos += 1;
        if byte_idx == 4 && byte & 0xf0 != 0 {
            return Err("PGEN varint overflow".to_string());
        }
        value |= ((byte & 0x7f) as u32) << (byte_idx * 7);
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err("PGEN varint overflow".to_string())
}

fn apply_difflist(
    data: &[u8],
    pos: &mut usize,
    n_samples: usize,
    mut apply: impl FnMut(usize, u8),
) -> Result<(), String> {
    let count = read_varint(data, pos)? as usize;
    if count == 0 {
        return Ok(());
    }
    if count > n_samples {
        return Err(format!(
            "PGEN difflist length {count} exceeds sample count {n_samples}"
        ));
    }
    let groups = count.div_ceil(64);
    let id_width = difflist_sample_id_width(n_samples);
    let ids_start = *pos;
    let ids_end = pos
        .checked_add(groups.saturating_mul(id_width))
        .ok_or_else(|| "PGEN difflist sample-ID array overflow".to_string())?;
    let group_sizes_end = ids_end
        .checked_add(groups.saturating_sub(1))
        .ok_or_else(|| "PGEN difflist group-size array overflow".to_string())?;
    if group_sizes_end > data.len() {
        return Err("truncated PGEN difflist group index".to_string());
    }
    *pos = group_sizes_end;
    let values_len = count.div_ceil(4);
    let values_end = pos
        .checked_add(values_len)
        .ok_or_else(|| "PGEN difflist genotype array overflow".to_string())?;
    let values = data
        .get(*pos..values_end)
        .ok_or_else(|| "truncated PGEN difflist genotype array".to_string())?;
    *pos = values_end;
    let mut sample_id = 0usize;
    for idx in 0..count {
        if idx % 64 == 0 {
            let group_start = ids_start + (idx / 64) * id_width;
            sample_id = 0;
            for byte_idx in 0..id_width {
                sample_id |= (data[group_start + byte_idx] as usize) << (byte_idx * 8);
            }
        } else {
            sample_id = sample_id
                .checked_add(read_varint(data, pos)? as usize)
                .ok_or_else(|| "PGEN difflist sample-ID overflow".to_string())?;
        }
        if sample_id >= n_samples {
            return Err(format!(
                "PGEN difflist sample index {sample_id} is out of range"
            ));
        }
        let category = (values[idx >> 2] >> ((idx & 3) * 2)) & 0x03;
        apply(sample_id, category);
    }
    Ok(())
}

#[inline]
fn difflist_sample_id_width(n_samples: usize) -> usize {
    if n_samples < (1 << 8) {
        1
    } else if n_samples < (1 << 16) {
        2
    } else if n_samples < (1 << 24) {
        3
    } else {
        4
    }
}

pub(crate) fn normalize_pgen_prefix(path_or_prefix: &str) -> String {
    let path = path_or_prefix.trim();
    let lower = path.to_ascii_lowercase();
    for suffix in [".pvar.zst", ".pgen", ".pvar", ".psam"] {
        if lower.ends_with(suffix) {
            return path[..path.len() - suffix.len()].to_string();
        }
    }
    path.to_string()
}

type InputKindOverrides = HashMap<String, (bool, usize)>;

static INPUT_KIND_OVERRIDES: OnceLock<Mutex<InputKindOverrides>> = OnceLock::new();

fn input_kind_override_key(path_or_prefix: &str) -> String {
    let path = path_or_prefix.trim();
    let prefix = if explicit_input_kind(path) == Some(false) {
        path[..path.len() - 4].to_string()
    } else {
        normalize_pgen_prefix(path)
    };
    if cfg!(windows) {
        prefix.replace('/', "\\").to_ascii_lowercase()
    } else {
        prefix
    }
}

fn explicit_input_kind(path_or_prefix: &str) -> Option<bool> {
    let lower = path_or_prefix.trim().to_ascii_lowercase();
    if [".pgen", ".pvar.zst", ".pvar", ".psam"]
        .iter()
        .any(|suffix| lower.ends_with(suffix))
    {
        Some(true)
    } else if [".bed", ".bim", ".fam"]
        .iter()
        .any(|suffix| lower.ends_with(suffix))
    {
        Some(false)
    } else {
        None
    }
}

/// Keep an explicitly selected PLINK file kind visible after callers
/// normalize `.pgen`/`.bed` suffixes away. The override is scoped to one
/// native GARFIELD call and keyed by the normalized genotype prefix so helper
/// readers and worker threads use the same input family.
pub(crate) struct InputKindOverrideGuard {
    key: String,
    pgen: bool,
}

impl Drop for InputKindOverrideGuard {
    fn drop(&mut self) {
        let Some(overrides) = INPUT_KIND_OVERRIDES.get() else {
            return;
        };
        if let Ok(mut overrides) = overrides.lock() {
            if let Some((kind, count)) = overrides.get_mut(&self.key) {
                if *kind == self.pgen {
                    if *count > 1 {
                        *count -= 1;
                    } else {
                        overrides.remove(&self.key);
                    }
                }
            }
        }
    }
}

pub(crate) fn scoped_input_kind_override(
    path_or_prefix: &str,
) -> Result<Option<InputKindOverrideGuard>, String> {
    let Some(pgen) = explicit_input_kind(path_or_prefix) else {
        return Ok(None);
    };
    let key = input_kind_override_key(path_or_prefix);
    let overrides = INPUT_KIND_OVERRIDES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut overrides = overrides
        .lock()
        .map_err(|_| "PLINK input-kind override lock is poisoned".to_string())?;
    match overrides.get_mut(&key) {
        Some((kind, count)) if *kind == pgen => *count = count.saturating_add(1),
        Some((kind, _)) => {
            return Err(format!(
                "conflicting PLINK input kinds were selected concurrently for '{}': existing={}, requested={}",
                key,
                if *kind { "pfile" } else { "bfile" },
                if pgen { "pfile" } else { "bfile" },
            ));
        }
        None => {
            overrides.insert(key.clone(), (pgen, 1));
        }
    }
    Ok(Some(InputKindOverrideGuard { key, pgen }))
}

pub(crate) fn path_uses_pgen(path_or_prefix: &str) -> bool {
    let lower = path_or_prefix.trim().to_ascii_lowercase();
    if let Some(pgen) = explicit_input_kind(lower.as_str()) {
        return pgen;
    }
    let key = input_kind_override_key(path_or_prefix);
    if let Some(overrides) = INPUT_KIND_OVERRIDES.get() {
        if let Ok(overrides) = overrides.lock() {
            if let Some((pgen, _)) = overrides.get(key.as_str()) {
                return *pgen;
            }
        }
    }
    let prefix = normalize_pgen_prefix(path_or_prefix);
    Path::new(&format!("{prefix}.pgen")).is_file() && !Path::new(&format!("{prefix}.bed")).is_file()
}

pub(crate) fn read_psam_iids(path_or_prefix: &str) -> Result<Vec<String>, String> {
    read_psam_fid_iids(path_or_prefix).map(|rows| rows.into_iter().map(|(_, iid)| iid).collect())
}

pub(crate) fn read_psam_fid_iids(path_or_prefix: &str) -> Result<Vec<(String, String)>, String> {
    let prefix = normalize_pgen_prefix(path_or_prefix);
    let path = PathBuf::from(format!("{prefix}.psam"));
    let file = std::fs::File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut header: Option<Vec<String>> = None;
    let mut sample_ids = Vec::new();
    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read {}:{}: {e}", path.display(), line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("##") {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }
        if trimmed.starts_with('#') {
            let cols = fields
                .iter()
                .map(|field| field.trim_start_matches('#').to_ascii_uppercase())
                .collect::<Vec<_>>();
            if !cols.iter().any(|field| field == "IID") {
                return Err(format!(
                    "{}:{}: PSAM header has no IID column",
                    path.display(),
                    line_idx + 1
                ));
            }
            header = Some(cols);
            continue;
        }
        let (fid_idx, iid_idx) = if let Some(cols) = header.as_ref() {
            let fid = cols.iter().position(|field| field == "FID");
            let iid = cols
                .iter()
                .position(|field| field == "IID")
                .unwrap_or(usize::MAX);
            (fid, iid)
        } else if fields.len() >= 6 {
            (Some(0), 1)
        } else {
            (None, 0)
        };
        let iid = fields
            .get(iid_idx)
            .ok_or_else(|| format!("{}:{}: malformed PSAM row", path.display(), line_idx + 1))?;
        let fid = if let Some(idx) = fid_idx {
            *fields
                .get(idx)
                .ok_or_else(|| format!("{}:{}: malformed PSAM row", path.display(), line_idx + 1))?
        } else {
            "0"
        };
        sample_ids.push((fid.to_string(), (*iid).to_string()));
    }
    if sample_ids.is_empty() {
        return Err(format!("{} contains zero samples", path.display()));
    }
    Ok(sample_ids)
}

pub(crate) fn open_text_reader(path: &Path) -> Result<Box<dyn BufRead + Send>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    crate::gload::hint_file_sequential(&file);
    if path
        .to_string_lossy()
        .to_ascii_lowercase()
        .ends_with(".zst")
    {
        let decoder = zstd::stream::read::Decoder::new(BufReader::with_capacity(8 << 20, file))
            .map_err(|e| format!("open zstd reader {}: {e}", path.display()))?;
        Ok(Box::new(BufReader::with_capacity(8 << 20, decoder)))
    } else {
        Ok(Box::new(BufReader::with_capacity(8 << 20, file)))
    }
}

pub(crate) fn pvar_path_for_prefix(prefix: &str) -> PathBuf {
    let compressed = PathBuf::from(format!("{prefix}.pvar.zst"));
    if compressed.is_file() {
        compressed
    } else {
        PathBuf::from(format!("{prefix}.pvar"))
    }
}

fn count_non_comment_rows(path: &Path) -> Result<usize, String> {
    let mut reader = open_text_reader(path)?;
    let mut line = Vec::with_capacity(256);
    let mut count = 0usize;
    let mut line_idx = 0usize;
    loop {
        line.clear();
        let bytes_read = reader
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("read {}:{}: {e}", path.display(), line_idx + 1))?;
        if bytes_read == 0 {
            break;
        }
        line_idx += 1;
        let first_non_whitespace = line
            .iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace());
        if first_non_whitespace.is_some_and(|byte| byte != b'#') {
            count = count.saturating_add(1);
        }
    }
    Ok(count)
}

pub(crate) fn count_psam_samples(path_or_prefix: &str) -> Result<usize, String> {
    let prefix = normalize_pgen_prefix(path_or_prefix);
    let path = PathBuf::from(format!("{prefix}.psam"));
    let count = count_non_comment_rows(&path)?;
    if count == 0 {
        return Err(format!("{} contains zero samples", path.display()));
    }
    Ok(count)
}

pub(crate) fn open_pvar_reader(path_or_prefix: &str) -> Result<(PathBuf, Box<dyn BufRead>), String> {
    let prefix = normalize_pgen_prefix(path_or_prefix);
    let path = pvar_path_for_prefix(&prefix);
    let reader = if let Some(resident_reader) =
        crate::gload::open_resident_variant_meta_reader(path_or_prefix)?
    {
        resident_reader
    } else {
        open_text_reader(&path)?
    };
    Ok((path, reader))
}

pub(crate) fn read_pvar_sites(path_or_prefix: &str) -> Result<Vec<PgenSite>, String> {
    let (path, reader) = open_pvar_reader(path_or_prefix)?;
    let mut header: Option<Vec<String>> = None;
    let mut sites = Vec::new();
    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read {}:{}: {e}", path.display(), line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("##") {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }
        if trimmed.starts_with('#') {
            let cols = fields
                .iter()
                .map(|field| field.trim_start_matches('#').to_ascii_uppercase())
                .collect::<Vec<_>>();
            for required in ["CHROM", "POS", "ID", "REF", "ALT"] {
                if !cols.iter().any(|field| field == required) {
                    return Err(format!(
                        "{}:{}: PVAR header is missing {required}",
                        path.display(),
                        line_idx + 1
                    ));
                }
            }
            header = Some(cols);
            continue;
        }
        let cols = header.as_ref().ok_or_else(|| {
            format!(
                "{}:{}: PVAR must include a #CHROM header",
                path.display(),
                line_idx + 1
            )
        })?;
        let field = |name: &str| -> Result<&str, String> {
            let idx = cols
                .iter()
                .position(|col| col == name)
                .ok_or_else(|| format!("{}: PVAR header is missing {name}", path.display()))?;
            fields.get(idx).copied().ok_or_else(|| {
                format!(
                    "{}:{}: PVAR row is missing {name}",
                    path.display(),
                    line_idx + 1
                )
            })
        };
        let alt = field("ALT")?;
        if alt == "." || alt.contains(',') {
            return Err(format!(
                "{}:{}: only biallelic PGEN variants are supported; ALT={alt}",
                path.display(),
                line_idx + 1
            ));
        }
        let pos = field("POS")?.parse::<i32>().map_err(|e| {
            format!(
                "{}:{}: invalid POS value: {e}",
                path.display(),
                line_idx + 1
            )
        })?;
        sites.push(PgenSite {
            chrom: field("CHROM")?.to_string(),
            pos,
            id: field("ID")?.to_string(),
            ref_allele: field("REF")?.to_string(),
            alt_allele: alt.to_string(),
        });
    }
    if sites.is_empty() {
        return Err(format!("{} contains zero variants", path.display()));
    }
    Ok(sites)
}

pub(crate) fn count_pvar_variants(path_or_prefix: &str) -> Result<usize, String> {
    let prefix = normalize_pgen_prefix(path_or_prefix);
    let path = pvar_path_for_prefix(&prefix);
    let count = count_non_comment_rows(&path)?;
    if count == 0 {
        return Err(format!("{} contains zero variants", path.display()));
    }
    Ok(count)
}

/// Read the variant count from the PGEN container without scanning the
/// companion PVAR text file.
pub(crate) fn count_pgen_variants(path_or_prefix: &str, n_samples: usize) -> Result<usize, String> {
    if n_samples == 0 {
        return Err("PGEN sample count must be greater than zero".to_string());
    }
    let prefix = normalize_pgen_prefix(path_or_prefix);
    let path = PathBuf::from(format!("{prefix}.pgen"));
    let file = std::fs::File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let file_size = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 3];
    reader
        .read_exact(&mut magic)
        .map_err(|e| format!("read {} header: {e}", path.display()))?;
    if magic[0..2] != [0x6c, 0x1b] {
        return Err(format!("{}: invalid PGEN magic bytes", path.display()));
    }
    let n_variants = match magic[2] {
        0x01 => {
            let bytes_per_variant = n_samples.div_ceil(4);
            let payload_bytes = file_size.saturating_sub(3);
            if bytes_per_variant == 0 || payload_bytes % bytes_per_variant as u64 != 0 {
                return Err(format!(
                    "{}: BED-compatible PGEN size is not divisible by {bytes_per_variant} bytes per variant",
                    path.display()
                ));
            }
            (payload_bytes / bytes_per_variant as u64) as usize
        }
        0x02 | 0x10 => {
            let (n_variants, header_samples, _) = read_standard_dimensions(&mut reader, &path)?;
            if header_samples != n_samples {
                return Err(format!(
                    "{}: PGEN/PSAM sample count mismatch (pgen={header_samples}, psam={n_samples})",
                    path.display()
                ));
            }
            n_variants
        }
        other => {
            return Err(format!(
                "{}: unsupported PGEN storage mode 0x{other:02x}",
                path.display()
            ));
        }
    };
    if n_variants == 0 {
        return Err(format!("{} contains zero variants", path.display()));
    }
    Ok(n_variants)
}

#[cfg(test)]
mod tests {
    use super::{
        decode_packed_record, invert_packed_categories, one_bit_nibble_to_packed, path_uses_pgen,
        pgen_category_byte_to_row_byte, scoped_input_kind_override, set_packed_category,
        GenotypeRowStats, GenotypeSampleSelection, PgenReader, PGEN_BLOCK_VARIANTS,
    };
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_FILE_ID: AtomicUsize = AtomicUsize::new(0);

    struct TempPgen(PathBuf);

    impl TempPgen {
        fn new(bytes: &[u8]) -> Self {
            let id = TEMP_FILE_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("janusx-pgen-unit-{}-{id}.pgen", std::process::id()));
            fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for TempPgen {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn variable_pgen(n_samples: usize, records: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let block_count = records.len().div_ceil(PGEN_BLOCK_VARIANTS);
        let wide_record_types = records.iter().any(|(record_type, _)| record_type >> 4 != 0);
        let mut block_metas = Vec::with_capacity(block_count);
        for block in records.chunks(PGEN_BLOCK_VARIANTS) {
            let mut meta = Vec::with_capacity(block.len().div_ceil(2) + block.len());
            if wide_record_types {
                meta.extend(block.iter().map(|(record_type, _)| *record_type));
            } else {
                for pair in block.chunks(2) {
                    let low = pair[0].0;
                    let high = pair.get(1).map(|entry| entry.0).unwrap_or(0);
                    meta.push(low | (high << 4));
                }
            }
            for (_, record) in block {
                assert!(record.len() < 256);
                meta.push(record.len() as u8);
            }
            block_metas.push(meta);
        }

        let mut record_offsets = Vec::with_capacity(block_count);
        let mut data_offset =
            12 + block_count * 8 + block_metas.iter().map(Vec::len).sum::<usize>();
        for block in records.chunks(PGEN_BLOCK_VARIANTS) {
            record_offsets.push(data_offset as u64);
            data_offset += block.iter().map(|(_, record)| record.len()).sum::<usize>();
        }

        let mut bytes = Vec::with_capacity(data_offset);
        bytes.extend_from_slice(&[0x6c, 0x1b, 0x10]);
        bytes.extend_from_slice(&(records.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(n_samples as u32).to_le_bytes());
        bytes.push(if wide_record_types { 4 } else { 0 }); // Record-type width and 1-byte length.
        for offset in record_offsets {
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        for meta in block_metas {
            bytes.extend_from_slice(&meta);
        }
        for (_, record) in records {
            bytes.extend_from_slice(record);
        }
        bytes
    }

    fn decode_record(
        record_type: u8,
        record: &[u8],
        n_samples: usize,
        current: &mut [u8],
        base: &mut [u8],
    ) -> Result<(), String> {
        decode_packed_record(
            record_type,
            record,
            n_samples,
            0,
            std::path::Path::new("unit.pgen"),
            current,
            base,
        )
    }

    #[test]
    fn packed_category_byte_maps_to_existing_row_codes() {
        assert_eq!(pgen_category_byte_to_row_byte(0xe4), 0x78);
    }

    #[test]
    fn one_bit_selector_nibble_builds_expected_categories() {
        for (pair_code, expected) in [
            (1, 0x44),
            (2, 0x88),
            (3, 0xcc),
            (5, 0x99),
            (6, 0xdd),
            (9, 0xee),
        ] {
            assert_eq!(
                one_bit_nibble_to_packed(pair_code, 0x0a).unwrap(),
                expected,
                "pair code {pair_code}"
            );
        }
    }

    #[test]
    fn one_bit_selector_nibble_rejects_invalid_pair_code() {
        assert!(one_bit_nibble_to_packed(0x04, 0x0a).is_err());
    }

    #[test]
    fn packed_difflist_sample_ids_use_one_more_byte_at_power_of_256_boundaries() {
        for (n_samples, record) in [
            (256usize, vec![1, 0xff, 0x00, 0x02]),
            (65_536, vec![1, 0xff, 0xff, 0x00, 0x02]),
            (16_777_216, vec![1, 0xff, 0xff, 0xff, 0x00, 0x02]),
        ] {
            let mut current = vec![0u8; n_samples.div_ceil(4)];
            let mut base = vec![0u8; n_samples.div_ceil(4)];
            decode_record(4, &record, n_samples, &mut current, &mut base).unwrap();
            assert_eq!(current[n_samples.div_ceil(4) - 1], 0x80, "n={n_samples}");
            assert_eq!(base[n_samples.div_ceil(4) - 1], 0x80, "n={n_samples}");
        }
    }

    #[test]
    fn packed_category_update_preserves_neighbor_lanes() {
        let mut packed = [0x1b, 0b1011_0100];
        set_packed_category(&mut packed, 4, 2);
        assert_eq!(packed, [0x1b, 0b1011_0110]);
    }

    #[test]
    fn packed_category_inversion_swaps_only_homozygotes() {
        let mut packed = [0xe4]; // packed categories [0, 1, 2, 3]
        invert_packed_categories(&mut packed);
        assert_eq!(packed, [0xc6]); // packed categories [2, 1, 0, 3]
    }

    #[test]
    fn packed_uncompressed_record_copies_and_clears_padding() {
        for (n_samples, record, expected) in [
            (1usize, vec![0xff], vec![0x03]),
            (3usize, vec![0xe4], vec![0x24]),
            (5usize, vec![0xe4, 0b1111_1101], vec![0xe4, 0x01]),
        ] {
            let mut current = vec![0u8; n_samples.div_ceil(4)];
            let mut base = vec![0u8; n_samples.div_ceil(4)];
            decode_record(0, &record, n_samples, &mut current, &mut base).unwrap();
            assert_eq!(current, expected);
            assert_eq!(base, expected);
        }
    }

    #[test]
    fn packed_one_bit_record_applies_sparse_override() {
        let mut current = [0u8; 2];
        let mut base = [0u8; 2];
        // Pair (0,2), selector bits for samples 1 and 3, then sample 4 -> category 1.
        decode_record(1, &[2, 0x0a, 1, 4, 1], 5, &mut current, &mut base).unwrap();
        assert_eq!(current, [0x88, 0x01]);
        assert_eq!(base, [0x88, 0x01]);
    }

    #[test]
    fn packed_common_category_difflist_patches_only_selected_lane() {
        let mut current = [0xff];
        let mut base = [0xff];
        // Type 4: common category 0; sample 1 differs with category 2.
        decode_record(4, &[1, 1, 2], 4, &mut current, &mut base).unwrap();
        assert_eq!(current, [0x08]);
        assert_eq!(base, [0x08]);

        // Type 6: common category 2; sample 0 differs with category 0.
        decode_record(6, &[1, 0, 0], 4, &mut current, &mut base).unwrap();
        assert_eq!(current, [0xa8]);
        assert_eq!(base, [0xa8]);

        // Type 7: common category 3; sample 2 differs with category 1.
        decode_record(7, &[1, 2, 1], 4, &mut current, &mut base).unwrap();
        assert_eq!(current, [0xdf]);
        assert_eq!(base, [0xdf]);
    }

    #[test]
    fn packed_difflist_decodes_across_64_sample_groups() {
        let mut record = vec![65, 0, 64, 64];
        record.extend([0x55; 17]);
        record.extend([1; 63]);
        let mut current = [0u8; 17];
        let mut base = [0u8; 17];

        decode_record(4, &record, 65, &mut current, &mut base).unwrap();

        let mut expected = [0x55; 17];
        expected[16] = 0x01;
        assert_eq!(current, expected);
        assert_eq!(base, expected);
    }

    #[test]
    fn packed_ld_difflist_keeps_base_and_inverts_only_for_type_three() {
        let mut current = [0xe4];
        let mut base = [0xe4];
        decode_record(2, &[1, 1, 3], 4, &mut current, &mut base).unwrap();
        assert_eq!(current, [0xec]);
        assert_eq!(base, [0xe4]);

        decode_record(3, &[1, 2, 0], 4, &mut current, &mut base).unwrap();
        assert_eq!(current, [0xe6]);
        assert_eq!(base, [0xe4]);
    }

    #[test]
    fn packed_decoder_rejects_multiallelic_records() {
        let mut current = [0u8; 1];
        let mut base = [0u8; 1];
        assert!(decode_record(8, &[0], 4, &mut current, &mut base).is_err());
    }

    #[test]
    fn packed_type_five_record_decodes_an_all_reference_row() {
        let mut current = [0xff];
        let mut base = [0xff];
        decode_record(5, &[], 4, &mut current, &mut base).unwrap();
        assert_eq!(current, [0x00]);
        assert_eq!(base, [0x00]);
    }

    #[test]
    fn pgen_variant_count_comes_from_header_without_reading_pvar() {
        let mut pgen = vec![0x6c, 0x1b, 0x02];
        pgen.extend_from_slice(&2u32.to_le_bytes());
        pgen.extend_from_slice(&5u32.to_le_bytes());
        pgen.push(0); // fixed hard-call storage flags
        pgen.extend_from_slice(&[0xc4, 0x01, 0xaa, 0x02]);
        let file = TempPgen::new(&pgen);
        assert_eq!(
            super::count_pgen_variants(file.0.to_str().unwrap(), 5).unwrap(),
            2
        );
    }

    #[test]
    fn packed_reader_keeps_bed_compatible_mode_as_passthrough() {
        let file = TempPgen::new(&[0x6c, 0x1b, 0x01, 0x78]);
        let mut reader = PgenReader::open(&file.0, 4, 1).unwrap();
        let mut output = [0u8; 1];
        assert_eq!(reader.read_source_block(0, 1, &mut output).unwrap(), 1);
        assert_eq!(output, [0x78]);

        let mut qc_reader = PgenReader::open(&file.0, 4, 1).unwrap();
        let mut stats = [GenotypeRowStats::default(); 1];
        let mut keep = [false; 1];
        qc_reader
            .read_source_block_qc_only(
                0,
                1,
                GenotypeSampleSelection::all(),
                &mut stats,
                &mut keep,
                &|_, _| true,
            )
            .unwrap();
        assert_eq!(stats[0].missing_count, 1);
        assert_eq!(stats[0].heterozygote_count, 1);
        assert_eq!(stats[0].homozygous_alt_count, 1);
        assert_eq!(keep, [true]);
    }

    #[test]
    fn scoped_input_kind_override_preserves_explicit_pgen_with_same_prefix_bed() {
        let file = TempPgen::new(&[0x6c, 0x1b, 0x01, 0x78]);
        let prefix = file.0.with_extension("");
        let bed_path = prefix.with_extension("bed");
        fs::write(&bed_path, [0x6c, 0x1b, 0x01, 0x78]).unwrap();
        let prefix_text = prefix.to_string_lossy().to_string();
        let pgen_path = file.0.to_string_lossy().to_string();

        assert!(!path_uses_pgen(&prefix_text));
        assert!(!path_uses_pgen(&bed_path.to_string_lossy()));
        {
            let _guard = scoped_input_kind_override(&pgen_path).unwrap().unwrap();
            assert!(path_uses_pgen(&prefix_text));
            assert!(path_uses_pgen(&pgen_path));
        }
        assert!(!path_uses_pgen(&prefix_text));

        let _ = fs::remove_file(bed_path);
    }

    #[test]
    fn packed_reader_fixed_hardcall_clears_unused_output_lanes() {
        let mut bytes = vec![0x6c, 0x1b, 0x02];
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.push(0);
        bytes.extend_from_slice(&[0xe4, 0b1111_1101]);
        let file = TempPgen::new(&bytes);
        let mut reader = PgenReader::open(&file.0, 5, 1).unwrap();
        let mut output = [0xff; 2];
        assert_eq!(reader.read_source_block(0, 1, &mut output).unwrap(), 1);
        assert_eq!(output, [0x78, 0x02]);

        let mut qc_reader = PgenReader::open(&file.0, 5, 1).unwrap();
        let mut stats = [GenotypeRowStats::default(); 1];
        let mut keep = [false; 1];
        qc_reader
            .read_source_block_qc_only(
                0,
                1,
                GenotypeSampleSelection::all(),
                &mut stats,
                &mut keep,
                &|_, _| true,
            )
            .unwrap();
        assert_eq!(stats[0].missing_count, 1);
        assert_eq!(stats[0].heterozygote_count, 2);
        assert_eq!(stats[0].homozygous_alt_count, 1);
        assert_eq!(keep, [true]);
    }

    #[test]
    fn packed_reader_seeks_past_fixed_provisional_ref_flags_before_first_row() {
        let mut bytes = vec![0x6c, 0x1b, 0x02];
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.push(0xc0); // provisional-ref mode 3 stores one flag byte.
        bytes.push(0x01); // ref flags, not genotype data.
        bytes.push(0xe4); // packed PGEN categories [0, 1, 2, 3].
        let file = TempPgen::new(&bytes);
        let mut reader = PgenReader::open(&file.0, 4, 1).unwrap();
        let mut output = [0u8; 1];
        assert_eq!(reader.read_source_block(0, 1, &mut output).unwrap(), 1);
        assert_eq!(output, [0x78]);
    }

    #[test]
    fn packed_reader_accepts_zero_length_type_five_all_reference_variant() {
        let file = TempPgen::new(&variable_pgen(4, &[(5, vec![])]));
        let mut reader = PgenReader::open(&file.0, 4, 1).unwrap();
        let mut output = [0xff];
        assert_eq!(reader.read_source_block(0, 1, &mut output).unwrap(), 1);
        assert_eq!(output, [0x00]);
    }

    #[test]
    fn packed_reader_parallel_anchor_groups_match_sequential_decode() {
        let n_samples = 1024;
        let records = (0..1024)
            .map(|idx| match idx % 4 {
                0 => (4, vec![1, 0, 0, 2]),
                1 => (2, vec![1, 1, 0, 1]),
                2 => (3, vec![1, 2, 0, 3]),
                _ => (2, vec![0]),
            })
            .collect::<Vec<_>>();
        let file = TempPgen::new(&variable_pgen(n_samples, &records));
        let mut reader = PgenReader::open(&file.0, n_samples, records.len()).unwrap();
        let bytes_per_variant = n_samples.div_ceil(4);
        let mut actual = vec![0u8; records.len() * bytes_per_variant];

        reader
            .read_source_block(0, records.len(), &mut actual)
            .unwrap();

        let mut expected = vec![0u8; actual.len()];
        let mut current = vec![0u8; bytes_per_variant];
        let mut base = vec![0u8; bytes_per_variant];
        for (variant, (record_type, record)) in records.iter().enumerate() {
            decode_packed_record(
                *record_type,
                record,
                n_samples,
                variant,
                &file.0,
                &mut current,
                &mut base,
            )
            .unwrap();
            let row_start = variant * bytes_per_variant;
            for (dst, &category_byte) in expected[row_start..row_start + bytes_per_variant]
                .iter_mut()
                .zip(&current)
            {
                *dst = pgen_category_byte_to_row_byte(category_byte);
            }
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn fused_pgen_qc_uses_sample_subset_and_skips_bed_encoding_for_rejected_rows() {
        let records = vec![
            (0u8, vec![0xc4, 0x01]), // categories [0, 1, 2, 3, 1] for five samples.
            (4u8, vec![1, 1, 2]),    // common category 0; sample 1 is category 2.
        ];
        let file = TempPgen::new(&variable_pgen(5, &records));
        let mut reader = PgenReader::open(&file.0, 5, records.len()).unwrap();
        let sample_indices = [1usize, 3, 4];
        let mut packed = [0xaau8; 4];
        let mut stats = [GenotypeRowStats::default(); 2];
        let mut keep = [true; 2];

        assert_eq!(
            reader
                .read_source_block_with_qc(
                    0,
                    2,
                    GenotypeSampleSelection::include(&sample_indices),
                    &mut packed,
                    &mut stats,
                    &mut keep,
                    &|source_idx, row_stats| source_idx == 1 && row_stats.missing_count == 0,
                )
                .unwrap(),
            2
        );

        assert_eq!(stats[0].sample_count, 3);
        assert_eq!(stats[0].missing_count, 1);
        assert_eq!(stats[0].heterozygote_count, 2);
        assert_eq!(stats[0].homozygous_alt_count, 0);
        assert_eq!(stats[1].sample_count, 3);
        assert_eq!(stats[1].missing_count, 0);
        assert_eq!(stats[1].heterozygote_count, 0);
        assert_eq!(stats[1].homozygous_alt_count, 1);
        assert_eq!(keep, [false, true]);
        assert_eq!(packed, [0, 0, 0x0c, 0]);
    }

    #[test]
    fn pgen_qc_only_matches_packed_qc_without_emitting_rows() {
        let records = vec![(0u8, vec![0xc4, 0x01]), (4u8, vec![1, 1, 2])];
        let file = TempPgen::new(&variable_pgen(5, &records));
        let mut packed_reader = PgenReader::open(&file.0, 5, records.len()).unwrap();
        let mut stats_only_reader = PgenReader::open(&file.0, 5, records.len()).unwrap();
        let mut packed = [0xaau8; 4];
        let mut packed_stats = [GenotypeRowStats::default(); 2];
        let mut packed_keep = [false; 2];
        let mut stats_only = [GenotypeRowStats::default(); 2];
        let mut stats_only_keep = [false; 2];
        let filter =
            |source_idx, stats: GenotypeRowStats| source_idx == 1 && stats.missing_count == 0;

        packed_reader
            .read_source_block_with_qc(
                0,
                2,
                GenotypeSampleSelection::all(),
                &mut packed,
                &mut packed_stats,
                &mut packed_keep,
                &filter,
            )
            .unwrap();
        stats_only_reader
            .read_source_block_qc_only(
                0,
                2,
                GenotypeSampleSelection::all(),
                &mut stats_only,
                &mut stats_only_keep,
                &filter,
            )
            .unwrap();

        assert_eq!(stats_only, packed_stats);
        assert_eq!(stats_only_keep, packed_keep);
        assert_eq!(packed, [0, 0, 0x0c, 0]);
    }

    #[test]
    fn pgen_streaming_dosage_decode_writes_f32_and_f64_directly() {
        let records = vec![(0u8, vec![0xc4, 0x01]), (4u8, vec![1, 1, 2])];
        let file = TempPgen::new(&variable_pgen(5, &records));
        let mut f32_reader = PgenReader::open(&file.0, 5, records.len()).unwrap();
        let mut f64_reader = PgenReader::open(&file.0, 5, records.len()).unwrap();
        let mut values_f32 = [0.0_f32; 10];
        let mut values_f64 = [0.0_f64; 10];

        assert_eq!(
            f32_reader
                .read_source_block_f32(0, 2, &mut values_f32)
                .unwrap(),
            2
        );
        assert_eq!(
            f64_reader
                .read_source_block_f64(0, 2, &mut values_f64)
                .unwrap(),
            2
        );
        assert_eq!(
            values_f32,
            [0.0, 1.0, 0.0, -9.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            values_f64,
            [0.0, 1.0, 0.0, -9.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn metadata_row_counter_skips_headers_comments_and_blank_lines() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "janusx-pgen-row-count-{}-{stamp}.pvar",
            std::process::id()
        ));
        fs::write(
            &path,
            b"##meta=value\r\n#CHROM\tPOS\tID\tREF\tALT\r\n\r\n  # comment\n1\t100\trs1\tA\tG\n2\t200\trs2\tC\tT\n",
        )
        .unwrap();
        assert_eq!(super::count_non_comment_rows(&path).unwrap(), 2);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn fused_pgen_qc_exclusion_selection_matches_inclusion_selection() {
        let records = vec![(0u8, vec![0xc4, 0x01])];
        let file = TempPgen::new(&variable_pgen(5, &records));
        let mut include_reader = PgenReader::open(&file.0, 5, 1).unwrap();
        let mut exclude_reader = PgenReader::open(&file.0, 5, 1).unwrap();
        let include = [1usize, 3, 4];
        let exclude = [0usize, 2];
        let mut include_packed = [0u8; 2];
        let mut exclude_packed = [0u8; 2];
        let mut include_stats = [GenotypeRowStats::default(); 1];
        let mut exclude_stats = [GenotypeRowStats::default(); 1];
        let mut include_keep = [false; 1];
        let mut exclude_keep = [false; 1];

        include_reader
            .read_source_block_with_qc(
                0,
                1,
                GenotypeSampleSelection::include(&include),
                &mut include_packed,
                &mut include_stats,
                &mut include_keep,
                &|_, _| true,
            )
            .unwrap();
        exclude_reader
            .read_source_block_with_qc(
                0,
                1,
                GenotypeSampleSelection::Exclude(&exclude),
                &mut exclude_packed,
                &mut exclude_stats,
                &mut exclude_keep,
                &|_, _| true,
            )
            .unwrap();

        assert_eq!(exclude_stats, include_stats);
        assert_eq!(exclude_keep, include_keep);
        assert_eq!(exclude_packed, include_packed);
    }

    #[test]
    fn packed_reader_zero_row_read_at_exact_block_boundary_eof_is_empty() {
        let records = vec![(4u8, vec![0]); PGEN_BLOCK_VARIANTS];
        let file = TempPgen::new(&variable_pgen(4, &records));
        let mut reader = PgenReader::open(&file.0, 4, records.len()).unwrap();
        let mut first = [0u8; 1];
        assert_eq!(reader.read_source_block(0, 1, &mut first).unwrap(), 1);
        assert_eq!(
            reader.read_source_block(records.len(), 0, &mut []).unwrap(),
            0
        );
    }

    #[test]
    fn packed_reader_resets_and_crosses_pgen_variant_block_boundary() {
        let n_samples = 4;
        // An all-reference block has zero-length type-5 records, so its data
        // offset is shared with the following block's data offset.
        let mut records = vec![(5u8, vec![]); PGEN_BLOCK_VARIANTS + 2];
        records[PGEN_BLOCK_VARIANTS] = (6, vec![0]); // New block base: all category 2.
        records[PGEN_BLOCK_VARIANTS + 1] = (2, vec![1, 0, 0]); // LD patch sample 0 to category 0.
        let file = TempPgen::new(&variable_pgen(n_samples, &records));
        let mut reader = PgenReader::open(&file.0, n_samples, records.len()).unwrap();

        let mut late = [0u8; 1];
        assert_eq!(
            reader
                .read_source_block(PGEN_BLOCK_VARIANTS + 1, 1, &mut late)
                .unwrap(),
            1
        );
        assert_eq!(late, [0xfc]);

        let mut all_rows = vec![0u8; records.len()];
        assert_eq!(
            reader
                .read_source_block(0, records.len(), &mut all_rows)
                .unwrap(),
            records.len()
        );
        assert_eq!(all_rows[PGEN_BLOCK_VARIANTS], 0xff);
        assert_eq!(all_rows[PGEN_BLOCK_VARIANTS + 1], 0xfc);

        // A sparse read can move the underlying file cursor on Windows.
        // The all-reference first block and the second block share a data offset.
        let mut reader = PgenReader::open(&file.0, n_samples, records.len()).unwrap();
        assert_eq!(reader.read_source_block(0, 1, &mut late).unwrap(), 1);
        reader
            .read_source_rows_sparse(&[PGEN_BLOCK_VARIANTS + 1], &mut late)
            .unwrap();
        assert_eq!(late, [0xfc]);
        let mut tail = [0u8; 2];
        assert_eq!(
            reader
                .read_source_block(PGEN_BLOCK_VARIANTS, 2, &mut tail)
                .unwrap(),
            2
        );
        assert_eq!(tail, [0xff, 0xfc]);
    }

    #[test]
    fn sparse_random_rows_match_sequential_variable_pgen_decode() {
        let records = [
            (6u8, vec![0]),       // Anchor: all alternate.
            (2u8, vec![1, 0, 0]), // LD diff-list from the anchor.
            (3u8, vec![1, 0, 0]), // Inverted LD diff-list.
            (5u8, vec![]),        // Zero-length reference anchor.
            (4u8, vec![0]),       // Reference with a diff-list.
            (2u8, vec![1, 0, 0]), // Another LD diff-list.
        ];
        let file = TempPgen::new(&variable_pgen(4, &records));
        let mut sequential = PgenReader::open(&file.0, 4, records.len()).unwrap();
        let mut all_rows = vec![0u8; records.len()];
        assert_eq!(
            sequential
                .read_source_block(0, records.len(), &mut all_rows)
                .unwrap(),
            records.len()
        );

        let requested = [5usize, 1, 4, 2, 0, 3, 1];
        let mut expected = vec![0u8; requested.len()];
        for (dst, &source_row) in expected.iter_mut().zip(&requested) {
            *dst = all_rows[source_row];
        }

        let mut sparse = PgenReader::open(&file.0, 4, records.len()).unwrap();
        let mut observed = vec![0u8; requested.len()];
        sparse
            .read_source_rows_sparse(&requested, &mut observed)
            .unwrap();
        assert_eq!(observed, expected);
    }

    #[test]
    fn phase_bits_decode_fully_phased_heterozygotes() {
        let records = [(0x10u8, vec![0x05, 0x02])];
        let file = TempPgen::new(&variable_pgen(4, &records));
        let mut reader = PgenReader::open(&file.0, 4, records.len()).unwrap();
        let mut hardcalls = [0u8; 1];
        assert_eq!(reader.read_source_block(0, 1, &mut hardcalls).unwrap(), 1);
        assert_eq!(hardcalls, [0x0a]);

        let mut present = [0u64; 1];
        let mut orientation = [0u64; 1];
        assert_eq!(
            reader
                .read_source_block_phase_bits(0, 1, &hardcalls, &mut present, &mut orientation,)
                .unwrap(),
            1
        );
        assert_eq!(present, [0b11]);
        assert_eq!(orientation, [0b01]);
    }

    #[test]
    fn open_from_memory_matches_disk_reader_for_variable_pgen() {
        let records = [
            (0u8, vec![0b01_10_00_11]),
            (2u8, vec![0b01, 0b00, 0x02]),
            (3u8, vec![0b01, 0b01, 0x03]),
            (0u8, vec![0b11_00_10_01]),
            (2u8, vec![0b01, 0b10, 0x00]),
        ];
        let raw = variable_pgen(4, &records);
        let file = TempPgen::new(&raw);

        let mut disk = PgenReader::open(&file.0, 4, records.len()).unwrap();
        let mut mem =
            PgenReader::open_from_memory(&file.0, std::sync::Arc::new(raw), 4, records.len())
                .unwrap();

        let mut disk_all = vec![0u8; records.len()];
        let mut mem_all = vec![0u8; records.len()];
        assert_eq!(
            disk.read_source_block(0, records.len(), &mut disk_all)
                .unwrap(),
            records.len()
        );
        assert_eq!(
            mem.read_source_block(0, records.len(), &mut mem_all)
                .unwrap(),
            records.len()
        );
        assert_eq!(mem_all, disk_all);

        let sparse_rows = [4usize, 1, 3, 0, 2];
        let mut disk_sparse = vec![0u8; sparse_rows.len()];
        let mut mem_sparse = vec![0u8; sparse_rows.len()];
        disk.read_source_rows_sparse(&sparse_rows, &mut disk_sparse)
            .unwrap();
        mem.read_source_rows_sparse(&sparse_rows, &mut mem_sparse)
            .unwrap();
        assert_eq!(mem_sparse, disk_sparse);

        let mut disk_stats = vec![GenotypeRowStats::default(); records.len()];
        let mut mem_stats = vec![GenotypeRowStats::default(); records.len()];
        let mut disk_keep = vec![false; records.len()];
        let mut mem_keep = vec![false; records.len()];
        disk.read_source_block_qc_only(
            0,
            records.len(),
            GenotypeSampleSelection::all(),
            &mut disk_stats,
            &mut disk_keep,
            &|_, _| true,
        )
        .unwrap();
        mem.read_source_block_qc_only(
            0,
            records.len(),
            GenotypeSampleSelection::all(),
            &mut mem_stats,
            &mut mem_keep,
            &|_, _| true,
        )
        .unwrap();
        assert_eq!(mem_keep, disk_keep);
        for (m, d) in mem_stats.iter().zip(disk_stats.iter()) {
            assert_eq!(m.sample_count, d.sample_count);
            assert_eq!(m.missing_count, d.missing_count);
            assert_eq!(m.heterozygote_count, d.heterozygote_count);
            assert_eq!(m.homozygous_alt_count, d.homozygous_alt_count);
        }
    }
}
