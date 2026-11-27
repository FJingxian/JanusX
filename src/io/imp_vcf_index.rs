//! Lightweight `.tbi` (Tabix) and `.csi` (Coordinate-Sorted Index) parser
//! for BGZF-compressed VCF files.
//!
//! Used by `imp_preflight` to jump directly to BGZF byte ranges overlapping
//! `-bimrange` intervals without decompressing the entire `.vcf.gz` file.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::read::MultiGzDecoder;
use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};

use crate::imp_preflight::read_one_bgzf_block;

#[derive(Debug, Clone, Copy)]
pub(crate) struct BgzfChunk {
    pub(crate) beg: u64,
    pub(crate) end: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BgzfByteRange {
    /// Compressed byte offset of the starting BGZF block.
    pub(crate) start_coff: u64,
    /// Uncompressed byte offset within the starting BGZF block.
    pub(crate) start_uoff: usize,
    /// Compressed byte offset of the last BGZF block to read (inclusive).
    pub(crate) end_coff_inclusive: u64,
}

#[derive(Debug)]
struct IndexBin {
    id: u32,
    chunks: Vec<BgzfChunk>,
}

#[derive(Debug)]
struct RefIndex {
    bins: Vec<IndexBin>,
    /// Linear index (TBI only; empty for CSI).
    linear_ioff: Vec<u64>,
}

#[derive(Debug)]
pub(crate) struct VcfIndex {
    min_shift: u32,
    depth: u32,
    pseudo_bin: u32,
    ref_names: Vec<String>,
    refs: Vec<RefIndex>,
}

#[derive(Default)]
struct RefIndexBuilder {
    name: String,
    /// Single bin map: uses `TBI_DEPTH` until `VcfIndexBuilder::use_csi` flips true,
    /// at which point existing keys are remapped 1-to-1 to `CSI_DEPTH`.
    bins: BTreeMap<u32, Vec<BgzfChunk>>,
    /// Linear 16 kb window lower bounds (TBI mode only).
    linear_ioff: Vec<u64>,
    /// Sparse 16 kb window minimum overlapping virtual offset (CSI mode only).
    csi_linear_ioff: BTreeMap<u64, u64>,
    first_voff: u64,
    last_end_voff: u64,
    n_mapped: u64,
    last_pos: u64,
}

/// Builds a standard Tabix/CSI sidecar while the exact BGZF preflight already
/// walks the file. It stores only coordinate chunks and linear offsets, not VCF
/// records or sample genotypes.
#[derive(Default)]
pub(crate) struct VcfIndexBuilder {
    refs: Vec<RefIndexBuilder>,
    ref_lookup: HashMap<String, usize>,
    closed_refs: HashSet<usize>,
    current_ref: Option<usize>,
    max_pos: u64,
    use_csi: bool,
}

static INDEX_TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

const TBI_MIN_SHIFT: u32 = 14;
const TBI_DEPTH: u32 = 5;
const TBI_MAX_COORD: u64 = 1u64 << (TBI_MIN_SHIFT + 3 * TBI_DEPTH);
const CSI_DEPTH: u32 = 10;
const CSI_MAX_COORD: u64 = 1u64 << (TBI_MIN_SHIFT + 3 * CSI_DEPTH);
const BGZF_EOF_BLOCK: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 0x06, 0, 0x42, 0x43, 0x02, 0, 0x1b, 0, 0x03, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
];

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32_le<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(i32::from_le_bytes(buf))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(buf))
}

fn parse_nul_separated_names(buf: &[u8]) -> Vec<String> {
    buf.split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

fn read_index_bytes<R: Read>(reader: &mut R, len: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    reader
        .take(len as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() != len {
        return Err("truncated index metadata".to_string());
    }
    Ok(bytes)
}

fn parse_tbi<R: Read>(r: &mut R) -> Result<VcfIndex, String> {
    let n_ref = read_i32_le(r)?;
    if n_ref < 0 {
        return Err("negative n_ref in TBI".to_string());
    }
    let format = read_i32_le(r)?;
    let col_seq = read_i32_le(r)?;
    let col_beg = read_i32_le(r)?;
    let col_end = read_i32_le(r)?;
    let meta = read_i32_le(r)?;
    let skip = read_i32_le(r)?;
    if (format, col_seq, col_beg, col_end, meta, skip) != (2, 1, 2, 0, b'#' as i32, 0) {
        return Err("Tabix index is not configured for VCF".to_string());
    }
    let l_nm = read_i32_le(r)?;
    if l_nm < 0 {
        return Err("negative l_nm in TBI".to_string());
    }
    let names_buf = read_index_bytes(r, l_nm as usize)?;
    let ref_names = parse_nul_separated_names(&names_buf);

    let mut refs = Vec::new();
    for _ in 0..n_ref {
        let n_bin = read_i32_le(r)?;
        if n_bin < 0 {
            return Err("negative n_bin in TBI".to_string());
        }
        let mut bins = Vec::new();
        for _ in 0..n_bin {
            let bin_id = read_u32_le(r)?;
            let n_chunk = read_i32_le(r)?;
            if n_chunk < 0 {
                return Err("negative n_chunk in TBI".to_string());
            }
            let mut chunks = Vec::new();
            for _ in 0..n_chunk {
                let beg = read_u64_le(r)?;
                let end = read_u64_le(r)?;
                chunks.push(BgzfChunk { beg, end });
            }
            bins.push(IndexBin { id: bin_id, chunks });
        }
        let n_intv = read_i32_le(r)?;
        if n_intv < 0 {
            return Err("negative n_intv in TBI".to_string());
        }
        let mut linear_ioff = Vec::new();
        for _ in 0..n_intv {
            linear_ioff.push(read_u64_le(r)?);
        }
        refs.push(RefIndex { bins, linear_ioff });
    }

    Ok(VcfIndex {
        min_shift: 14,
        depth: 5,
        pseudo_bin: 37450,
        ref_names,
        refs,
    })
}

fn parse_csi<R: Read>(r: &mut R) -> Result<VcfIndex, String> {
    let min_shift = read_i32_le(r)?;
    let depth = read_i32_le(r)?;
    if !(1..64).contains(&min_shift) || !(0..=10).contains(&depth) || min_shift + 3 * depth >= 64 {
        return Err(format!(
            "invalid CSI parameters: min_shift={min_shift}, depth={depth}"
        ));
    }
    let l_aux = read_i32_le(r)?;
    if l_aux < 0 {
        return Err("negative l_aux in CSI".to_string());
    }
    let aux = read_index_bytes(r, l_aux as usize)?;
    let ref_names = if aux.len() >= 28 {
        let l_nm = i32::from_le_bytes([aux[24], aux[25], aux[26], aux[27]]);
        if l_nm >= 0 && 28 + (l_nm as usize) <= aux.len() {
            parse_nul_separated_names(&aux[28..28 + l_nm as usize])
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let n_ref = read_i32_le(r)?;
    if n_ref < 0 {
        return Err("negative n_ref in CSI".to_string());
    }
    let mut refs = Vec::new();
    for _ in 0..n_ref {
        let n_bin = read_i32_le(r)?;
        if n_bin < 0 {
            return Err("negative n_bin in CSI".to_string());
        }
        let mut bins = Vec::new();
        for _ in 0..n_bin {
            let bin_id = read_u32_le(r)?;
            let _loffset = read_u64_le(r)?;
            let n_chunk = read_i32_le(r)?;
            if n_chunk < 0 {
                return Err("negative n_chunk in CSI".to_string());
            }
            let mut chunks = Vec::new();
            for _ in 0..n_chunk {
                let beg = read_u64_le(r)?;
                let end = read_u64_le(r)?;
                chunks.push(BgzfChunk { beg, end });
            }
            bins.push(IndexBin { id: bin_id, chunks });
        }
        refs.push(RefIndex {
            bins,
            linear_ioff: Vec::new(),
        });
    }

    let depth_u = depth as u32;
    let pseudo_bin = ((((1u64 << (3 * depth_u + 3)) - 1) / 7) + 1) as u32;
    Ok(VcfIndex {
        min_shift: min_shift as u32,
        depth: depth_u,
        pseudo_bin,
        ref_names,
        refs,
    })
}

/// Exact 1-to-1 bin ID remapping from `TBI_DEPTH` (5) to `CSI_DEPTH` (10).
/// Every bin at level `l` in depth 5 has the identical genomic span as level
/// `l + (CSI_DEPTH - TBI_DEPTH)` in depth 10.
fn remap_tbi_bin_to_csi(tbi_bin: u32) -> u32 {
    let mut level_start: u64 = 0;
    let b = tbi_bin as u64;
    for l in 0..=TBI_DEPTH {
        let level_count = 1u64 << (3 * l);
        if b < level_start + level_count {
            let local_idx = b - level_start;
            let csi_level = l + (CSI_DEPTH - TBI_DEPTH);
            let csi_start = ((1u64 << (3 * csi_level)) - 1) / 7;
            return (csi_start + local_idx) as u32;
        }
        level_start += level_count;
    }
    tbi_bin
}

/// Return the first 16 kb linear window index (`beg >> min_shift`) covered by `bin`.
fn bin_first_linear_window(bin: u32, depth: u32) -> u64 {
    let mut level_start: u64 = 0;
    let b = bin as u64;
    for l in 0..=depth {
        let level_count = 1u64 << (3 * l);
        if b < level_start + level_count {
            let local_idx = b - level_start;
            return local_idx << (3 * (depth - l));
        }
        level_start += level_count;
    }
    0
}

/// Probe whether the directory containing `vcf_path` is writable so read-only
/// shared directories skip full-file index building and use fast regional seek.
pub(crate) fn can_write_companion_index(vcf_path: &Path) -> bool {
    let probe = unique_temp_path(&append_suffix(vcf_path, ".tbi"));
    match OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

impl VcfIndexBuilder {
    fn upgrade_to_csi(&mut self) {
        if self.use_csi {
            return;
        }
        self.use_csi = true;
        for reference in &mut self.refs {
            let old_bins = std::mem::take(&mut reference.bins);
            for (tbi_bin, chunks) in old_bins {
                let csi_bin = remap_tbi_bin_to_csi(tbi_bin);
                reference.bins.insert(csi_bin, chunks);
            }
            let old_linear = std::mem::take(&mut reference.linear_ioff);
            for (win_idx, voff) in old_linear.into_iter().enumerate() {
                if voff != 0 {
                    reference.csi_linear_ioff.insert(win_idx as u64, voff);
                }
            }
        }
    }

    pub(crate) fn add_record(
        &mut self,
        chrom: &str,
        pos: u64,
        end_pos: u64,
        beg_voff: u64,
        end_voff: u64,
    ) -> Result<(), String> {
        if chrom.is_empty() || pos == 0 || beg_voff >= end_voff {
            return Err("invalid VCF coordinate or virtual offset while building index".to_owned());
        }
        let beg = pos - 1;
        let end = end_pos.max(pos);
        if end > CSI_MAX_COORD {
            return Err(format!(
                "VCF coordinate {end} exceeds the maximum supported CSI coordinate {CSI_MAX_COORD}"
            ));
        }
        if end > TBI_MAX_COORD && !self.use_csi {
            self.upgrade_to_csi();
        }

        let ref_index = if let Some(&index) = self.ref_lookup.get(chrom) {
            if self.current_ref != Some(index) && self.closed_refs.contains(&index) {
                return Err(format!(
                    "VCF contig {chrom:?} reappears after another contig; cannot create a coordinate index"
                ));
            }
            index
        } else {
            if let Some(previous) = self.current_ref.replace(self.refs.len()) {
                self.closed_refs.insert(previous);
            }
            let index = self.refs.len();
            self.ref_lookup.insert(chrom.to_owned(), index);
            self.refs.push(RefIndexBuilder {
                name: chrom.to_owned(),
                ..RefIndexBuilder::default()
            });
            index
        };
        if self.current_ref != Some(ref_index) {
            if let Some(previous) = self.current_ref.replace(ref_index) {
                self.closed_refs.insert(previous);
            }
        }

        let reference = &mut self.refs[ref_index];
        if pos < reference.last_pos {
            return Err(format!(
                "VCF positions are not sorted on {chrom}: {pos} follows {}",
                reference.last_pos
            ));
        }
        reference.last_pos = pos;
        self.max_pos = self.max_pos.max(end);
        if reference.n_mapped == 0 {
            reference.first_voff = beg_voff;
        }
        reference.last_end_voff = reference.last_end_voff.max(end_voff);
        reference.n_mapped = reference.n_mapped.saturating_add(1);

        let depth = if self.use_csi { CSI_DEPTH } else { TBI_DEPTH };
        push_index_chunk(
            reference
                .bins
                .entry(reg2bin(beg, end, TBI_MIN_SHIFT, depth))
                .or_default(),
            beg_voff,
            end_voff,
        );

        let first_win = beg >> TBI_MIN_SHIFT;
        let last_win = (end - 1) >> TBI_MIN_SHIFT;
        if !self.use_csi {
            let last_idx = last_win as usize;
            if reference.linear_ioff.len() <= last_idx {
                reference.linear_ioff.resize(last_idx + 1, 0);
            }
            for w in (first_win as usize)..=last_idx {
                if reference.linear_ioff[w] == 0 || beg_voff < reference.linear_ioff[w] {
                    reference.linear_ioff[w] = beg_voff;
                }
            }
        } else {
            for w in first_win..=last_win {
                reference
                    .csi_linear_ioff
                    .entry(w)
                    .and_modify(|existing| {
                        if beg_voff < *existing {
                            *existing = beg_voff;
                        }
                    })
                    .or_insert(beg_voff);
            }
        }
        Ok(())
    }

    /// Write a standards-compatible BGZF-compressed `.tbi` (ordinary genomic
    /// coordinates) or `.csi` (coordinates beyond TBI's 2^29 limit) sidecar.
    /// The sidecar is written beside the source through a unique temporary file
    /// and atomically renamed after it is complete.
    pub(crate) fn write_companion_index(&self, vcf_path: &Path) -> Result<PathBuf, String> {
        if self.refs.is_empty() {
            return Err("VCF contains no indexable variant records".to_owned());
        }
        if self.max_pos > CSI_MAX_COORD {
            return Err(format!(
                "maximum VCF coordinate {} exceeds CSI index capacity {CSI_MAX_COORD}",
                self.max_pos
            ));
        }
        let use_tbi = !self.use_csi && self.max_pos <= TBI_MAX_COORD;
        let payload = if use_tbi {
            self.encode_tbi()?
        } else {
            self.encode_csi()?
        };
        let suffix = if use_tbi { ".tbi" } else { ".csi" };
        let index_path = append_suffix(vcf_path, suffix);

        // Another run may have finished the same index while this process was
        // doing its exact scan. Keep that completed index when it is valid.
        if let Some((existing_path, _)) = load_companion_index_with_path(vcf_path) {
            return Ok(existing_path);
        }

        let temp_path = unique_temp_path(&index_path);
        let temp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .map_err(|e| {
                format!(
                    "cannot create temporary VCF index {}: {e}",
                    temp_path.display()
                )
            })?;
        let write_result = write_bgzf_payload(temp_file, &payload);
        if let Err(error) = write_result {
            let _ = fs::remove_file(&temp_path);
            return Err(format!(
                "cannot write VCF index {}: {error}",
                temp_path.display()
            ));
        }

        // On Unix rename replaces a stale sidecar atomically. Windows does not
        // replace an existing destination, so remove only the stale index after
        // the complete temporary file has been written.
        if index_path.exists() {
            if let Some((existing_path, _)) = load_companion_index_with_path(vcf_path) {
                let _ = fs::remove_file(&temp_path);
                return Ok(existing_path);
            }
            #[cfg(windows)]
            fs::remove_file(&index_path).map_err(|e| {
                let _ = fs::remove_file(&temp_path);
                format!(
                    "cannot replace stale VCF index {}: {e}",
                    index_path.display()
                )
            })?;
        }
        if let Err(error) = fs::rename(&temp_path, &index_path) {
            let _ = fs::remove_file(&temp_path);
            return Err(format!(
                "cannot install VCF index {}: {error}",
                index_path.display()
            ));
        }
        Ok(index_path)
    }

    fn encode_tbi(&self) -> Result<Vec<u8>, String> {
        let names = encode_reference_names(&self.refs)?;
        let mut out = Vec::new();
        out.extend_from_slice(b"TBI\x01");
        write_i32(
            &mut out,
            checked_i32(self.refs.len(), "TBI reference count")?,
        );
        for value in [2, 1, 2, 0, b'#' as i32, 0] {
            write_i32(&mut out, value);
        }
        write_i32(&mut out, checked_i32(names.len(), "TBI reference names")?);
        out.extend_from_slice(&names);
        let tbi_pseudo_bin: u32 = 37450;
        for reference in &self.refs {
            let include_meta = reference.n_mapped > 0;
            let n_bins = reference.bins.len() + usize::from(include_meta);
            write_i32(&mut out, checked_i32(n_bins, "TBI bin count")?);
            for (&bin, chunks) in &reference.bins {
                write_u32(&mut out, bin);
                write_i32(&mut out, checked_i32(chunks.len(), "TBI chunk count")?);
                for chunk in chunks {
                    write_u64(&mut out, chunk.beg);
                    write_u64(&mut out, chunk.end);
                }
            }
            if include_meta {
                write_u32(&mut out, tbi_pseudo_bin);
                write_i32(&mut out, 2);
                write_u64(&mut out, reference.first_voff);
                write_u64(&mut out, reference.last_end_voff);
                write_u64(&mut out, reference.n_mapped);
                write_u64(&mut out, 0);
            }
            let mut linear = reference.linear_ioff.clone();
            fill_linear_index_gaps(&mut linear);
            write_i32(
                &mut out,
                checked_i32(linear.len(), "TBI linear index length")?,
            );
            for offset in linear {
                write_u64(&mut out, offset);
            }
        }
        Ok(out)
    }

    fn encode_csi(&self) -> Result<Vec<u8>, String> {
        let names = encode_reference_names(&self.refs)?;
        let mut aux = Vec::with_capacity(28 + names.len());
        for value in [2, 1, 2, 0, b'#' as i32, 0] {
            write_i32(&mut aux, value);
        }
        write_i32(&mut aux, checked_i32(names.len(), "CSI reference names")?);
        aux.extend_from_slice(&names);

        let mut out = Vec::new();
        out.extend_from_slice(b"CSI\x01");
        write_i32(&mut out, TBI_MIN_SHIFT as i32);
        write_i32(&mut out, CSI_DEPTH as i32);
        write_i32(&mut out, checked_i32(aux.len(), "CSI auxiliary data")?);
        out.extend_from_slice(&aux);
        write_i32(
            &mut out,
            checked_i32(self.refs.len(), "CSI reference count")?,
        );
        let csi_pseudo_bin = ((((1u64 << (3 * CSI_DEPTH + 3)) - 1) / 7) + 1) as u32;
        for reference in &self.refs {
            let include_meta = reference.n_mapped > 0;
            let n_bins = reference.bins.len() + usize::from(include_meta);
            write_i32(&mut out, checked_i32(n_bins, "CSI bin count")?);
            for (&bin, chunks) in &reference.bins {
                write_u32(&mut out, bin);
                // Spec-compliant CSI loffset: minimum virtual offset of any record
                // overlapping the bin's first 16 kb window (including ancestor bins),
                // never exceeding the bin's own earliest chunk.
                let bin_min = chunks.iter().map(|chunk| chunk.beg).min().unwrap_or(0);
                let first_win = bin_first_linear_window(bin, CSI_DEPTH);
                let loffset = reference
                    .csi_linear_ioff
                    .get(&first_win)
                    .copied()
                    .map_or(0, |win_min| win_min.min(bin_min));
                write_u64(&mut out, loffset);
                write_i32(&mut out, checked_i32(chunks.len(), "CSI chunk count")?);
                for chunk in chunks {
                    write_u64(&mut out, chunk.beg);
                    write_u64(&mut out, chunk.end);
                }
            }
            if include_meta {
                write_u32(&mut out, csi_pseudo_bin);
                write_u64(&mut out, 0);
                write_i32(&mut out, 2);
                write_u64(&mut out, reference.first_voff);
                write_u64(&mut out, reference.last_end_voff);
                write_u64(&mut out, reference.n_mapped);
                write_u64(&mut out, 0);
            }
        }
        Ok(out)
    }
}

fn push_index_chunk(chunks: &mut Vec<BgzfChunk>, beg: u64, end: u64) {
    if let Some(last) = chunks.last_mut() {
        if beg <= last.end {
            last.end = last.end.max(end);
            return;
        }
    }
    chunks.push(BgzfChunk { beg, end });
}

fn reg2bin(beg: u64, end: u64, min_shift: u32, depth: u32) -> u32 {
    let end = end.saturating_sub(1);
    for level in (0..=depth).rev() {
        let shift = min_shift + 3 * (depth - level);
        if (beg >> shift) == (end >> shift) {
            let offset = if level == 0 {
                0
            } else {
                ((1u64 << (3 * level)) - 1) / 7
            };
            return (offset + (beg >> shift)) as u32;
        }
    }
    0
}

fn fill_linear_index_gaps(offsets: &mut [u64]) {
    let mut previous = 0;
    for offset in offsets {
        if *offset == 0 {
            *offset = previous;
        } else {
            previous = *offset;
        }
    }
}

fn encode_reference_names(refs: &[RefIndexBuilder]) -> Result<Vec<u8>, String> {
    let mut names = Vec::new();
    for reference in refs {
        names.extend_from_slice(reference.name.as_bytes());
        names.push(0);
    }
    if names.is_empty() {
        return Err("VCF index has no reference names".to_owned());
    }
    Ok(names)
}

fn checked_i32(value: usize, label: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{label} exceeds the index format limit"))
}

fn write_i32(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut value = path.as_os_str().to_os_string();
    value.push(suffix);
    PathBuf::from(value)
}

fn unique_temp_path(index_path: &Path) -> PathBuf {
    let mut value = index_path.as_os_str().to_os_string();
    let sequence = INDEX_TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    value.push(format!(
        ".tmp.{}.{}.{}",
        std::process::id(),
        nanos,
        sequence
    ));
    PathBuf::from(value)
}

fn write_bgzf_payload(file: File, payload: &[u8]) -> io::Result<()> {
    let mut output = BufWriter::new(file);
    for raw in payload.chunks(60_000) {
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(raw)?;
        let compressed = encoder.finish()?;
        let block_size = 18usize + compressed.len() + 8;
        if block_size > 65_536 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "compressed TBI/CSI block exceeds BGZF limit",
            ));
        }
        let mut header = [
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 0x06, 0, 0x42, 0x43, 0x02, 0, 0, 0,
        ];
        header[16..18].copy_from_slice(&((block_size - 1) as u16).to_le_bytes());
        let mut crc = Crc::new();
        crc.update(raw);
        output.write_all(&header)?;
        output.write_all(&compressed)?;
        output.write_all(&crc.sum().to_le_bytes())?;
        output.write_all(&(raw.len() as u32).to_le_bytes())?;
    }
    output.write_all(&BGZF_EOF_BLOCK)?;
    output.flush()
}

/// Locate and parse a companion `.tbi` or `.csi` index for `vcf_path`, if present.
pub(crate) fn load_companion_index(vcf_path: &Path) -> Option<VcfIndex> {
    load_companion_index_with_path(vcf_path).map(|(_, index)| index)
}

fn load_companion_index_with_path(vcf_path: &Path) -> Option<(PathBuf, VcfIndex)> {
    let source = vcf_path.metadata().ok()?;
    let source_modified = source.modified().ok()?;
    let base = vcf_path.to_string_lossy();
    let candidates = [
        PathBuf::from(format!("{base}.tbi")),
        PathBuf::from(format!("{base}.csi")),
    ];
    for cand in candidates {
        if !cand.is_file() {
            continue;
        }
        let Ok(file) = File::open(&cand) else {
            continue;
        };
        if !file
            .metadata()
            .and_then(|meta| meta.modified())
            .is_ok_and(|time| time >= source_modified)
        {
            continue;
        }
        let mut reader = BufReader::with_capacity(256 * 1024, MultiGzDecoder::new(file));
        let mut magic = [0u8; 4];
        if reader.read_exact(&mut magic).is_err() {
            continue;
        }
        let parsed = if &magic == b"TBI\x01" {
            parse_tbi(&mut reader)
        } else if &magic == b"CSI\x01" {
            parse_csi(&mut reader)
        } else {
            continue;
        };
        if let Ok(index) = parsed {
            // Consume the optional n_no_coor field and validate the gzip trailer.
            let mut trailer = Vec::new();
            if reader.take(9).read_to_end(&mut trailer).is_ok()
                && matches!(trailer.len(), 0 | 8)
                && !index.ref_names.is_empty()
                && index.ref_names.len() == index.refs.len()
                && index.offsets_fit(source.len())
            {
                return Some((cand, index));
            }
        }
    }
    None
}

/// Compute all HTSlib/Tabix/CSI bin IDs overlapping 0-based half-open `[beg, end)`.
fn reg2bins(beg: u64, end: u64, min_shift: u32, depth: u32) -> Vec<(u32, u32)> {
    let max_coord = 1u64.checked_shl(min_shift + 3 * depth).unwrap_or(u64::MAX);
    let beg = beg.min(max_coord.saturating_sub(1));
    let end = end.max(beg.saturating_add(1)).min(max_coord);
    let end_incl = end - 1;

    let mut ranges = Vec::with_capacity((depth + 1) as usize);
    let mut s = min_shift + 3 * depth;
    let mut t: u64 = 0;
    for l in 0..=depth {
        let lo = (t + (beg >> s)) as u32;
        let hi = (t + (end_incl >> s)) as u32;
        ranges.push((lo, hi));
        t += 1u64 << (3 * l);
        s = s.saturating_sub(3);
    }
    ranges
}

impl VcfIndex {
    fn offsets_fit(&self, file_len: u64) -> bool {
        let valid_end = |offset: u64| {
            offset >> 16 < file_len || (offset >> 16 == file_len && offset & 0xffff == 0)
        };
        self.refs.iter().all(|reference| {
            reference.linear_ioff.iter().copied().all(valid_end)
                && reference
                    .bins
                    .iter()
                    .filter(|bin| bin.id != self.pseudo_bin)
                    .all(|bin| {
                        bin.chunks.iter().all(|chunk| {
                            chunk.beg < chunk.end
                                && chunk.beg >> 16 < file_len
                                && valid_end(chunk.end)
                        })
                    })
        })
    }

    /// Query merged BGZF byte ranges covering all requested `(norm_chrom_key, start_1based_opt, end_1based_opt)` intervals.
    pub(crate) fn query_byte_ranges<F>(
        &self,
        queries: &[(String, Option<u64>, Option<u64>)],
        normalize_chrom: F,
    ) -> Vec<BgzfByteRange>
    where
        F: Fn(&str) -> String,
    {
        let mut merged: Vec<BgzfByteRange> = Vec::new();
        for chunk in self.query_chunks(queries, normalize_chrom) {
            let start_coff = chunk.beg >> 16;
            let end_coff = chunk.end >> 16;
            if let Some(last) = merged.last_mut() {
                if start_coff <= last.end_coff_inclusive {
                    last.end_coff_inclusive = last.end_coff_inclusive.max(end_coff);
                    continue;
                }
            }
            merged.push(BgzfByteRange {
                start_coff,
                start_uoff: (chunk.beg & 0xffff) as usize,
                end_coff_inclusive: end_coff,
            });
        }
        merged
    }

    pub(crate) fn query_chunks<F>(
        &self,
        queries: &[(String, Option<u64>, Option<u64>)],
        normalize_chrom: F,
    ) -> Vec<BgzfChunk>
    where
        F: Fn(&str) -> String,
    {
        let mut raw_chunks: Vec<BgzfChunk> = Vec::new();
        let max_coord = 1u64
            .checked_shl(self.min_shift + 3 * self.depth)
            .unwrap_or(u64::MAX);

        for (target_key, start_opt, end_opt) in queries {
            for (ref_idx, ref_name) in self.ref_names.iter().enumerate() {
                if normalize_chrom(ref_name) != *target_key {
                    continue;
                }
                let ref_index = &self.refs[ref_idx];
                if start_opt.is_none() && end_opt.is_none() {
                    // Whole chromosome: span min(beg)..max(end) across all data bins.
                    let mut min_beg = u64::MAX;
                    let mut max_end = 0u64;
                    for bin in &ref_index.bins {
                        if bin.id == self.pseudo_bin {
                            continue;
                        }
                        for c in &bin.chunks {
                            if c.beg < min_beg {
                                min_beg = c.beg;
                            }
                            if c.end > max_end {
                                max_end = c.end;
                            }
                        }
                    }
                    if min_beg < max_end {
                        raw_chunks.push(BgzfChunk {
                            beg: min_beg,
                            end: max_end,
                        });
                    }
                    continue;
                }

                let beg0 = start_opt.unwrap_or(1).saturating_sub(1);
                let end0 = end_opt.unwrap_or(max_coord).min(max_coord);
                let bin_ranges = reg2bins(beg0, end0, self.min_shift, self.depth);

                // Linear index lower bound (TBI only).
                let min_voff = if !ref_index.linear_ioff.is_empty() {
                    let idx =
                        ((beg0 >> self.min_shift) as usize).min(ref_index.linear_ioff.len() - 1);
                    let mut v = ref_index.linear_ioff[idx];
                    if v == 0 {
                        for k in (0..idx).rev() {
                            if ref_index.linear_ioff[k] != 0 {
                                v = ref_index.linear_ioff[k];
                                break;
                            }
                        }
                    }
                    v
                } else {
                    0u64
                };

                for bin in &ref_index.bins {
                    if bin.id == self.pseudo_bin {
                        continue;
                    }
                    let overlaps = bin_ranges
                        .iter()
                        .any(|&(lo, hi)| bin.id >= lo && bin.id <= hi);
                    if !overlaps {
                        continue;
                    }
                    for c in &bin.chunks {
                        if c.end > min_voff {
                            raw_chunks.push(BgzfChunk {
                                beg: c.beg.max(min_voff),
                                end: c.end,
                            });
                        }
                    }
                }
            }
        }

        if raw_chunks.is_empty() {
            return Vec::new();
        }

        raw_chunks.sort_unstable_by_key(|c| (c.beg, c.end));

        let mut merged: Vec<BgzfChunk> = Vec::with_capacity(raw_chunks.len());
        for c in raw_chunks {
            if let Some(last) = merged.last_mut() {
                if c.beg <= last.end {
                    last.end = last.end.max(c.end);
                    continue;
                }
            }
            merged.push(c);
        }
        merged
    }
}

/// Stream complete VCF lines from disjoint, half-open Tabix virtual chunks.
pub(crate) struct IndexedBgzfReader {
    file: BufReader<File>,
    chunks: std::vec::IntoIter<BgzfChunk>,
    active: Option<BgzfChunk>,
    block: Vec<u8>,
    cursor: usize,
    limit: usize,
    last_byte: Option<u8>,
}

impl IndexedBgzfReader {
    pub(crate) fn open(path: &Path, chunks: Vec<BgzfChunk>) -> io::Result<Self> {
        let mut reader = Self {
            file: BufReader::with_capacity(128 * 1024, File::open(path)?),
            chunks: chunks.into_iter(),
            active: None,
            block: Vec::new(),
            cursor: 0,
            limit: 0,
            last_byte: None,
        };
        // Probe the first chunk before replacing the sequential reader.
        reader.fill_block()?;
        Ok(reader)
    }

    fn fill_block(&mut self) -> io::Result<bool> {
        loop {
            let (chunk, first) = if let Some(chunk) = self.active {
                (chunk, false)
            } else {
                let Some(chunk) = self.chunks.next() else {
                    return Ok(false);
                };
                if self.last_byte.is_some_and(|byte| byte != b'\n') {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "indexed VCF chunk ended inside a record",
                    ));
                }
                self.last_byte = None;
                self.file.seek(SeekFrom::Start(chunk.beg >> 16))?;
                self.active = Some(chunk);
                (chunk, true)
            };
            let block_offset = self.file.stream_position()?;
            let end_block = chunk.end >> 16;
            let end_in_block = (chunk.end & 0xffff) as usize;
            if block_offset == end_block && end_in_block == 0 {
                self.active = None;
                continue;
            }
            if block_offset > end_block {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "indexed VCF chunk ends between BGZF blocks",
                ));
            }
            let (_, block) = read_one_bgzf_block(&mut self.file)
                .map_err(io::Error::other)?
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid BGZF block in indexed VCF chunk",
                    )
                })?;
            let start = if first {
                (chunk.beg & 0xffff) as usize
            } else {
                0
            };
            let end = if block_offset == end_block {
                end_in_block
            } else {
                block.len()
            };
            if start > end || end > block.len() || (start > 0 && block[start - 1] != b'\n') {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid virtual offset in indexed VCF chunk",
                ));
            }
            if block_offset == end_block {
                self.active = None;
            }
            if start < end {
                self.last_byte = Some(block[end - 1]);
                self.block = block;
                self.cursor = start;
                self.limit = end;
                return Ok(true);
            }
        }
    }
}

impl Read for IndexedBgzfReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() || (self.cursor == self.limit && !self.fill_block()?) {
            return Ok(0);
        }
        let len = out.len().min(self.limit - self.cursor);
        out[..len].copy_from_slice(&self.block[self.cursor..self.cursor + len]);
        self.cursor += len;
        Ok(len)
    }
}
