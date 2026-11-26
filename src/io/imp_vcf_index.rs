//! Lightweight `.tbi` (Tabix) and `.csi` (Coordinate-Sorted Index) parser
//! for BGZF-compressed VCF files.
//!
//! Used by `imp_preflight` to jump directly to BGZF byte ranges overlapping
//! `-bimrange` intervals without decompressing the entire `.vcf.gz` file.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use flate2::read::MultiGzDecoder;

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

/// Locate and parse a companion `.tbi` or `.csi` index for `vcf_path`, if present.
pub(crate) fn load_companion_index(vcf_path: &Path) -> Option<VcfIndex> {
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
                return Some(index);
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
