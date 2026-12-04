use crate::gload::read_file_exact_at;
use crate::kmer::encode::bucket_shift_and_mask;
use anyhow::{bail, Context, Result};
use std::cell::RefCell;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

pub const JXK_MAGIC: &[u8; 8] = b"JXKMER1\0";
pub const JXK_VERSION: u32 = 1;
pub const JXK_HEADER_SIZE: usize = 64;
pub const JXK_FLAG_CANONICAL: u32 = 1 << 0;
pub const JXK_FLAG_ZSTD_BUCKETS: u32 = 1 << 1;
pub const JXK_DEFAULT_BUCKET_BITS: u8 = 10;
pub const JXK_ZSTD_LEVEL: i32 = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JxkHeader {
    pub version: u32,
    pub k: u32,
    pub flags: u32,
    pub bucket_bits: u8,
    pub counter_bytes: u8,
    pub n_unique_kmers: u64,
    pub n_total_kmers: u64,
    pub index_offset: u64,
    pub cutoff_min: u32,
    pub counter_max: u32,
}

impl JxkHeader {
    pub fn is_canonical(&self) -> bool {
        (self.flags & JXK_FLAG_CANONICAL) != 0
    }

    pub fn is_zstd_buckets(&self) -> bool {
        (self.flags & JXK_FLAG_ZSTD_BUCKETS) != 0
    }

    pub fn n_buckets(&self) -> usize {
        1usize << self.bucket_bits
    }

    pub fn encode(&self) -> [u8; JXK_HEADER_SIZE] {
        let mut buf = [0u8; JXK_HEADER_SIZE];
        buf[0..8].copy_from_slice(JXK_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.k.to_le_bytes());
        buf[16..20].copy_from_slice(&self.flags.to_le_bytes());
        buf[20] = self.bucket_bits;
        buf[21] = self.counter_bytes;
        buf[24..32].copy_from_slice(&self.n_unique_kmers.to_le_bytes());
        buf[32..40].copy_from_slice(&self.n_total_kmers.to_le_bytes());
        buf[40..48].copy_from_slice(&self.index_offset.to_le_bytes());
        buf[48..52].copy_from_slice(&self.cutoff_min.to_le_bytes());
        buf[52..56].copy_from_slice(&self.counter_max.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() < JXK_HEADER_SIZE {
            bail!("truncated .jxk header: {} bytes", buf.len());
        }
        if &buf[0..8] != JXK_MAGIC {
            bail!("invalid .jxk magic header");
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != JXK_VERSION {
            bail!("unsupported .jxk version {version} (expected {JXK_VERSION})");
        }
        let k = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if k == 0 || k > 31 {
            bail!("invalid .jxk k-mer length {k} (supported: 1..=31)");
        }
        let flags = u32::from_le_bytes(buf[16..20].try_into().unwrap());
        let bucket_bits = buf[20];
        if bucket_bits == 0 || bucket_bits > 20 {
            bail!("invalid .jxk bucket_bits {bucket_bits} (supported: 1..=20)");
        }
        let counter_bytes = buf[21];
        if counter_bytes != 1 && counter_bytes != 2 {
            bail!("unsupported .jxk counter_bytes {counter_bytes} (expected 1 or 2)");
        }
        let n_unique_kmers = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let n_total_kmers = u64::from_le_bytes(buf[32..40].try_into().unwrap());
        let index_offset = u64::from_le_bytes(buf[40..48].try_into().unwrap());
        let cutoff_min = u32::from_le_bytes(buf[48..52].try_into().unwrap());
        let counter_max = u32::from_le_bytes(buf[52..56].try_into().unwrap());
        Ok(Self {
            version,
            k,
            flags,
            bucket_bits,
            counter_bytes,
            n_unique_kmers,
            n_total_kmers,
            index_offset,
            cutoff_min,
            counter_max,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JxkBucketIndexEntry {
    pub offset: u64,
    pub compressed_len: u64,
    pub n_kmers: u64,
}

impl JxkBucketIndexEntry {
    pub const BYTE_SIZE: usize = 24;

    pub fn encode(&self) -> [u8; Self::BYTE_SIZE] {
        let mut buf = [0u8; Self::BYTE_SIZE];
        buf[0..8].copy_from_slice(&self.offset.to_le_bytes());
        buf[8..16].copy_from_slice(&self.compressed_len.to_le_bytes());
        buf[16..24].copy_from_slice(&self.n_kmers.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Self {
        Self {
            offset: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            compressed_len: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            n_kmers: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        }
    }
}

#[inline]
fn write_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

const TLS_SCRATCH_MAX_RETAIN_BYTES: usize = 4 * 1024 * 1024;
/// Worst-case retained thread-local decode scratch (`payload_buf` + `raw_buf`) per worker thread.
pub const JXK_TLS_SCRATCH_MAX_BYTES_PER_THREAD: u64 = (TLS_SCRATCH_MAX_RETAIN_BYTES as u64) * 2;

/// Shared Stage 2 direct-`.jxk` RAM budget calculation for both `kmerge` and `kstats`.
/// Returns `(working_budget_bytes, per_buf_tls_retain_limit_bytes)` so each caller binds its
/// per-buffer TLS scratch retain cap to its own `JxkBucketPool` without global mutable state.
pub fn compute_jxk_stage2_ram_budget(memory_mb: usize, threads: usize) -> (u64, usize) {
    let threads_u64 = threads.max(1) as u64;
    let raw_budget_bytes = (memory_mb.max(1) as u64)
        .saturating_mul(1024 * 1024 / 2)
        .max(64 * 1024);
    let max_tls_total = threads_u64.saturating_mul(JXK_TLS_SCRATCH_MAX_BYTES_PER_THREAD);
    let tls_total_cap = max_tls_total.min(raw_budget_bytes / 4);
    let per_buf_retain =
        (tls_total_cap / (threads_u64 * 2)).min(TLS_SCRATCH_MAX_RETAIN_BYTES as u64) as usize;
    let actual_tls_reserve = (per_buf_retain as u64)
        .saturating_mul(2)
        .saturating_mul(threads_u64);
    let working_budget = raw_budget_bytes
        .saturating_sub(actual_tls_reserve)
        .max(64 * 1024);
    (working_budget, per_buf_retain)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecompressPath {
    BulkInitial,
    BulkRetry,
    StreamingFallback,
}

#[derive(Default)]
struct JxkDecodeScratch {
    decompressor: Option<zstd::bulk::Decompressor<'static>>,
    payload_buf: Vec<u8>,
    raw_buf: Vec<u8>,
}

#[inline]
fn reserve_exact_cleared(buf: &mut Vec<u8>, target_cap: usize) {
    buf.clear();
    if buf.capacity() < target_cap {
        buf.reserve_exact(target_cap);
    }
}

fn decompress_zstd_into(
    decompressor_slot: &mut Option<zstd::bulk::Decompressor<'static>>,
    payload: &[u8],
    n_kmers: usize,
    counter_bytes: u8,
    raw_buf: &mut Vec<u8>,
) -> Result<DecompressPath> {
    let format_max_bytes = n_kmers
        .checked_mul(10usize.saturating_add(usize::from(counter_bytes)))
        .ok_or_else(|| anyhow::anyhow!(".jxk bucket max uncompressed size overflow"))?;
    if decompressor_slot.is_none() {
        *decompressor_slot = Some(
            zstd::bulk::Decompressor::new()
                .context("failed to initialize zstd decompressor for .jxk bucket")?,
        );
    }
    let decompressor = decompressor_slot.as_mut().unwrap();
    let est_cap = n_kmers
        .saturating_mul(6)
        .max(4096)
        .min(format_max_bytes.max(1));
    reserve_exact_cleared(raw_buf, est_cap);
    if decompressor.decompress_to_buffer(payload, raw_buf).is_ok() {
        if raw_buf.len() > format_max_bytes {
            raw_buf.clear();
            bail!(
                "corrupted .jxk bucket: decompressed payload exceeds format limit ({format_max_bytes} bytes for {n_kmers} k-mers)"
            );
        }
        return Ok(DecompressPath::BulkInitial);
    }

    // Retry once with the strict upper-bound uncompressed size (10-byte max varint + counter),
    // using exact capacity growth so the buffer never doubles past the working-set estimate.
    let max_cap = format_max_bytes.max(1);
    if max_cap > raw_buf.capacity() {
        reserve_exact_cleared(raw_buf, max_cap);
        if decompressor.decompress_to_buffer(payload, raw_buf).is_ok() {
            return Ok(DecompressPath::BulkRetry);
        }
    }

    // Fallback for multi-frame or streaming-encoded zstd payloads: read into a fixed-length
    // buffer of exactly `format_max_bytes` and probe 1 extra byte on the stack so `raw_buf`
    // capacity can never double past `format_max_bytes`.
    let mut decoder = zstd::stream::read::Decoder::new(payload)
        .context("failed to open zstd decoder for .jxk bucket")?;
    reserve_exact_cleared(raw_buf, format_max_bytes);
    raw_buf.resize(format_max_bytes, 0);
    let mut filled = 0usize;
    while filled < format_max_bytes {
        let n = decoder
            .read(&mut raw_buf[filled..format_max_bytes])
            .context("failed to decompress .jxk bucket")?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    if filled == format_max_bytes {
        let mut extra = [0u8; 1];
        let n = decoder
            .read(&mut extra)
            .context("failed to decompress .jxk bucket")?;
        if n > 0 {
            raw_buf.clear();
            bail!(
                "corrupted .jxk bucket: decompressed payload exceeds format limit ({format_max_bytes} bytes for {n_kmers} k-mers)"
            );
        }
    }
    raw_buf.truncate(filled);
    Ok(DecompressPath::StreamingFallback)
}

impl JxkDecodeScratch {
    fn decompress_payload(
        &mut self,
        payload: &[u8],
        n_kmers: usize,
        counter_bytes: u8,
    ) -> Result<()> {
        let _ = decompress_zstd_into(
            &mut self.decompressor,
            payload,
            n_kmers,
            counter_bytes,
            &mut self.raw_buf,
        )?;
        Ok(())
    }

    fn decompress_self_payload(
        &mut self,
        comp_len: usize,
        n_kmers: usize,
        counter_bytes: u8,
    ) -> Result<()> {
        let _ = decompress_zstd_into(
            &mut self.decompressor,
            &self.payload_buf[..comp_len],
            n_kmers,
            counter_bytes,
            &mut self.raw_buf,
        )?;
        Ok(())
    }

    fn trim_oversized(&mut self, retain_limit: usize) {
        if self.payload_buf.capacity() > retain_limit {
            self.payload_buf = Vec::new();
        } else {
            self.payload_buf.clear();
        }
        if self.raw_buf.capacity() > retain_limit {
            self.raw_buf = Vec::new();
        } else {
            self.raw_buf.clear();
        }
    }
}

#[derive(Default)]
struct JxkEncodeScratch {
    compressor: Option<zstd::bulk::Compressor<'static>>,
    raw_buf: Vec<u8>,
}

impl JxkEncodeScratch {
    fn trim_oversized(&mut self, retain_limit: usize) {
        if self.raw_buf.capacity() > retain_limit {
            self.raw_buf = Vec::new();
        } else {
            self.raw_buf.clear();
        }
    }
}

thread_local! {
    static JXK_DECODE_SCRATCH: RefCell<JxkDecodeScratch> = RefCell::new(JxkDecodeScratch::default());
    static JXK_ENCODE_SCRATCH: RefCell<JxkEncodeScratch> = RefCell::new(JxkEncodeScratch::default());
}

#[inline(always)]
fn read_varint_u64(data: &[u8], pos: &mut usize) -> Result<u64> {
    let p = *pos;
    if p >= data.len() {
        bail!("unexpected EOF while decoding varint in .jxk bucket");
    }
    let b0 = data[p];
    if b0 < 0x80 {
        *pos = p + 1;
        return Ok(u64::from(b0));
    }
    if p + 1 < data.len() {
        let b1 = data[p + 1];
        if b1 < 0x80 {
            *pos = p + 2;
            return Ok(u64::from(b0 & 0x7F) | (u64::from(b1) << 7));
        }
    }
    read_varint_u64_multi(data, pos)
}

#[inline]
fn read_varint_u64_multi(data: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            bail!("unexpected EOF while decoding varint in .jxk bucket");
        }
        let byte = data[*pos];
        *pos += 1;
        let low = u64::from(byte & 0x7F);
        if shift >= 64 || (shift == 63 && low > 1) {
            bail!("varint overflow in .jxk bucket");
        }
        val |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

#[inline]
fn read_varint_u64_from_bufread<R: BufRead>(reader: &mut R) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let buf = reader
            .fill_buf()
            .context("failed to read varint byte from .jxk bucket")?;
        if buf.is_empty() {
            bail!("unexpected EOF while decoding varint in .jxk bucket");
        }
        let byte = buf[0];
        reader.consume(1);
        let low = u64::from(byte & 0x7F);
        if shift >= 64 || (shift == 63 && low > 1) {
            bail!("varint overflow in .jxk bucket");
        }
        val |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

/// Encode a strictly-ascending slice of `(kmer, count)` pairs into a zstd-compressed
/// column-split `.jxk` bucket payload (`delta-varint u64 kmers` + `u16 LE counts`).
pub fn encode_jxk_bucket_u16(kmers: &[u64], counts: &[u16]) -> Result<Vec<u8>> {
    if kmers.len() != counts.len() {
        bail!(
            "jxk bucket encode length mismatch: kmers={} vs counts={}",
            kmers.len(),
            counts.len()
        );
    }
    if kmers.is_empty() {
        return Ok(Vec::new());
    }
    JXK_ENCODE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let res = (|| -> Result<Vec<u8>> {
            let scratch = &mut *scratch;
            let est = kmers.len().saturating_mul(6);
            if scratch.raw_buf.capacity() < est {
                scratch.raw_buf.reserve(est - scratch.raw_buf.len());
            }
            scratch.raw_buf.clear();
            let mut prev = 0u64;
            for (idx, &code) in kmers.iter().enumerate() {
                let delta = if idx == 0 {
                    code
                } else {
                    if code <= prev {
                        bail!("jxk bucket k-mers must be strictly ascending");
                    }
                    code - prev
                };
                write_varint_u64(delta, &mut scratch.raw_buf);
                prev = code;
            }
            for &c in counts {
                scratch.raw_buf.extend_from_slice(&c.to_le_bytes());
            }
            if scratch.compressor.is_none() {
                scratch.compressor = Some(
                    zstd::bulk::Compressor::new(JXK_ZSTD_LEVEL)
                        .context("failed to initialize zstd compressor for .jxk bucket")?,
                );
            }
            let compressed = scratch
                .compressor
                .as_mut()
                .unwrap()
                .compress(&scratch.raw_buf)
                .context("failed to zstd-compress .jxk bucket")?;
            Ok(compressed)
        })();
        scratch.trim_oversized(TLS_SCRATCH_MAX_RETAIN_BYTES);
        res
    })
}

fn decode_jxk_bucket_raw(
    raw: &[u8],
    n_kmers: usize,
    counter_bytes: u8,
    kmers_out: &mut Vec<u64>,
    counts_out: &mut Vec<u32>,
) -> Result<()> {
    kmers_out.reserve(n_kmers);
    counts_out.reserve(n_kmers);
    let mut pos = 0usize;
    let mut prev = 0u64;
    for idx in 0..n_kmers {
        let delta = read_varint_u64(raw, &mut pos)?;
        let code = if idx == 0 {
            delta
        } else {
            if delta == 0 {
                bail!("corrupted .jxk bucket: duplicate k-mer delta=0");
            }
            prev.checked_add(delta)
                .ok_or_else(|| anyhow::anyhow!("corrupted .jxk bucket: k-mer delta overflow"))?
        };
        kmers_out.push(code);
        prev = code;
    }

    let cbytes = usize::from(counter_bytes);
    let expected_count_bytes = n_kmers
        .checked_mul(cbytes)
        .ok_or_else(|| anyhow::anyhow!("jxk bucket count byte length overflow"))?;
    if raw.len().saturating_sub(pos) != expected_count_bytes {
        bail!(
            "corrupted .jxk bucket: trailing count bytes mismatch (got {}, expected {})",
            raw.len().saturating_sub(pos),
            expected_count_bytes
        );
    }
    let count_slice = &raw[pos..];
    match counter_bytes {
        1 => {
            for &b in count_slice {
                counts_out.push(u32::from(b));
            }
        }
        2 => {
            for chunk in count_slice.chunks_exact(2) {
                counts_out.push(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        }
        other => bail!("unsupported .jxk counter_bytes {other}"),
    }
    Ok(())
}

/// Decode a `.jxk` bucket payload into `kmers_out` and `counts_out` (cleared first).
pub fn decode_jxk_bucket(
    payload: &[u8],
    n_kmers: usize,
    counter_bytes: u8,
    zstd_compressed: bool,
    kmers_out: &mut Vec<u64>,
    counts_out: &mut Vec<u32>,
) -> Result<()> {
    kmers_out.clear();
    counts_out.clear();
    if n_kmers == 0 {
        return Ok(());
    }
    if !zstd_compressed {
        return decode_jxk_bucket_raw(payload, n_kmers, counter_bytes, kmers_out, counts_out);
    }
    JXK_DECODE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let res = scratch
            .decompress_payload(payload, n_kmers, counter_bytes)
            .and_then(|()| {
                decode_jxk_bucket_raw(
                    &scratch.raw_buf,
                    n_kmers,
                    counter_bytes,
                    kmers_out,
                    counts_out,
                )
            });
        scratch.trim_oversized(TLS_SCRATCH_MAX_RETAIN_BYTES);
        res
    })
}

fn decode_jxk_bucket_filtered_raw(
    raw: &[u8],
    n_kmers: usize,
    counter_bytes: u8,
    min_count: u32,
    key_range: Option<(u64, u64)>,
    kmers_out: &mut Vec<u64>,
) -> Result<usize> {
    let cbytes = usize::from(counter_bytes);
    let expected_count_bytes = n_kmers
        .checked_mul(cbytes)
        .ok_or_else(|| anyhow::anyhow!("jxk bucket count byte length overflow"))?;

    if min_count <= 1 {
        if key_range.is_none() {
            kmers_out.reserve(n_kmers);
        }
        let mut pos = 0usize;
        let mut prev = 0u64;
        let mut stopped_early = false;
        for idx in 0..n_kmers {
            let delta = read_varint_u64(raw, &mut pos)?;
            let code = if idx == 0 {
                delta
            } else {
                if delta == 0 {
                    bail!("corrupted .jxk bucket: duplicate k-mer delta=0");
                }
                prev.checked_add(delta)
                    .ok_or_else(|| anyhow::anyhow!("corrupted .jxk bucket: k-mer delta overflow"))?
            };
            prev = code;
            if let Some((lo, hi)) = key_range {
                if code < lo {
                    continue;
                }
                if code >= hi {
                    stopped_early = true;
                    break;
                }
            }
            kmers_out.push(code);
        }
        if !stopped_early && raw.len().saturating_sub(pos) != expected_count_bytes {
            bail!(
                "corrupted .jxk bucket: trailing count bytes mismatch (got {}, expected {})",
                raw.len().saturating_sub(pos),
                expected_count_bytes
            );
        }
        return Ok(kmers_out.len());
    }

    if key_range.is_none() {
        kmers_out.reserve(n_kmers);
    }
    let mut first_match_idx: Option<usize> = None;
    let mut pos = 0usize;
    let mut prev = 0u64;
    for idx in 0..n_kmers {
        let delta = read_varint_u64(raw, &mut pos)?;
        let code = if idx == 0 {
            delta
        } else {
            if delta == 0 {
                bail!("corrupted .jxk bucket: duplicate k-mer delta=0");
            }
            prev.checked_add(delta)
                .ok_or_else(|| anyhow::anyhow!("corrupted .jxk bucket: k-mer delta overflow"))?
        };
        prev = code;
        if let Some((lo, hi)) = key_range {
            if code < lo || code >= hi {
                continue;
            }
        }
        if first_match_idx.is_none() {
            first_match_idx = Some(idx);
        }
        kmers_out.push(code);
    }

    if raw.len().saturating_sub(pos) != expected_count_bytes {
        bail!(
            "corrupted .jxk bucket: trailing count bytes mismatch (got {}, expected {})",
            raw.len().saturating_sub(pos),
            expected_count_bytes
        );
    }
    let Some(base_idx) = first_match_idx else {
        return Ok(0);
    };
    let count_slice = &raw[pos..];
    let mut write_idx = 0usize;
    match counter_bytes {
        1 => {
            for j in 0..kmers_out.len() {
                if u32::from(count_slice[base_idx + j]) >= min_count {
                    kmers_out[write_idx] = kmers_out[j];
                    write_idx += 1;
                }
            }
        }
        2 => {
            for j in 0..kmers_out.len() {
                let off = (base_idx + j) * 2;
                let cnt = u32::from(u16::from_le_bytes([count_slice[off], count_slice[off + 1]]));
                if cnt >= min_count {
                    kmers_out[write_idx] = kmers_out[j];
                    write_idx += 1;
                }
            }
        }
        other => bail!("unsupported .jxk counter_bytes {other}"),
    }
    kmers_out.truncate(write_idx);
    Ok(write_idx)
}

/// Decode only surviving k-mers from a `.jxk` bucket payload, applying optional `min_count`
/// and half-open `key_range = [lo, hi)` filtering.
/// When `min_count <= 1`, skips decoding the count array and stops early once `code >= hi`.
pub fn decode_jxk_bucket_filtered(
    payload: &[u8],
    n_kmers: usize,
    counter_bytes: u8,
    zstd_compressed: bool,
    min_count: u32,
    key_range: Option<(u64, u64)>,
    kmers_out: &mut Vec<u64>,
) -> Result<usize> {
    kmers_out.clear();
    if n_kmers == 0 {
        return Ok(0);
    }
    if !zstd_compressed {
        return decode_jxk_bucket_filtered_raw(
            payload,
            n_kmers,
            counter_bytes,
            min_count,
            key_range,
            kmers_out,
        );
    }
    JXK_DECODE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let res = scratch
            .decompress_payload(payload, n_kmers, counter_bytes)
            .and_then(|()| {
                decode_jxk_bucket_filtered_raw(
                    &scratch.raw_buf,
                    n_kmers,
                    counter_bytes,
                    min_count,
                    key_range,
                    kmers_out,
                )
            });
        scratch.trim_oversized(TLS_SCRATCH_MAX_RETAIN_BYTES);
        res
    })
}

/// Atomic writer for `.jxk` files. Writes to `<final_path>.tmp` and renames on `finish()`.
pub struct JxkWriter {
    final_path: PathBuf,
    tmp_path: PathBuf,
    writer: Option<BufWriter<File>>,
    header: JxkHeader,
    index: Vec<JxkBucketIndexEntry>,
    cursor: u64,
    finished: bool,
}

impl JxkWriter {
    pub fn create(
        path: &Path,
        k: u32,
        bucket_bits: u8,
        canonical: bool,
        cutoff_min: u32,
        counter_max: u32,
    ) -> Result<Self> {
        if k == 0 || k > 31 {
            bail!("k must be within 1..=31, got {k}");
        }
        if bucket_bits == 0 || bucket_bits > 20 {
            bail!("bucket_bits must be within 1..=20, got {bucket_bits}");
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("failed to create dir: {}", parent.display()))?;
            }
        }
        let tmp_path = PathBuf::from(format!("{}.tmp", path.display()));
        let file = File::create(&tmp_path)
            .with_context(|| format!("failed to create .jxk temp file: {}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let flags = (if canonical { JXK_FLAG_CANONICAL } else { 0 }) | JXK_FLAG_ZSTD_BUCKETS;
        let header = JxkHeader {
            version: JXK_VERSION,
            k,
            flags,
            bucket_bits,
            counter_bytes: 2,
            n_unique_kmers: 0,
            n_total_kmers: 0,
            index_offset: 0,
            cutoff_min,
            counter_max,
        };
        writer.write_all(&header.encode())?;
        let n_buckets = 1usize << bucket_bits;
        Ok(Self {
            final_path: path.to_path_buf(),
            tmp_path,
            writer: Some(writer),
            header,
            index: vec![JxkBucketIndexEntry::default(); n_buckets],
            cursor: JXK_HEADER_SIZE as u64,
            finished: false,
        })
    }

    pub fn write_compressed_bucket(
        &mut self,
        bucket_id: usize,
        n_kmers: u64,
        compressed_payload: &[u8],
    ) -> Result<()> {
        if bucket_id >= self.index.len() {
            bail!(
                "bucket_id {bucket_id} out of range (n_buckets={})",
                self.index.len()
            );
        }
        if n_kmers == 0 || compressed_payload.is_empty() {
            self.index[bucket_id] = JxkBucketIndexEntry::default();
            return Ok(());
        }
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!(".jxk writer already closed"))?;
        let offset = self.cursor;
        let len = compressed_payload.len() as u64;
        writer.write_all(compressed_payload)?;
        self.cursor = self
            .cursor
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!(".jxk file offset overflow"))?;
        self.index[bucket_id] = JxkBucketIndexEntry {
            offset,
            compressed_len: len,
            n_kmers,
        };
        Ok(())
    }

    pub fn finish(mut self, n_unique_kmers: u64, n_total_kmers: u64) -> Result<PathBuf> {
        let mut writer = self
            .writer
            .take()
            .ok_or_else(|| anyhow::anyhow!(".jxk writer already finished"))?;
        let index_offset = self.cursor;
        for entry in &self.index {
            writer.write_all(&entry.encode())?;
        }
        writer.flush()?;
        let mut file = writer
            .into_inner()
            .map_err(|err| anyhow::anyhow!("flush .jxk failed: {}", err.error()))?;
        self.header.n_unique_kmers = n_unique_kmers;
        self.header.n_total_kmers = n_total_kmers;
        self.header.index_offset = index_offset;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&self.header.encode())?;
        file.flush()?;
        drop(file);
        fs::rename(&self.tmp_path, &self.final_path).with_context(|| {
            format!(
                "failed to rename {} -> {}",
                self.tmp_path.display(),
                self.final_path.display()
            )
        })?;
        self.finished = true;
        Ok(self.final_path.clone())
    }
}

impl Drop for JxkWriter {
    fn drop(&mut self) {
        let _ = self.writer.take();
        if !self.finished {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

/// Thread-safe random-access reader for a `.jxk` file using positioned reads (`pread`).
pub struct JxkFile {
    path: PathBuf,
    file: File,
    pub header: JxkHeader,
    pub index: Vec<JxkBucketIndexEntry>,
}

impl JxkFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("failed to open .jxk file: {}", path.display()))?;
        let mut hdr_buf = [0u8; JXK_HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .with_context(|| format!("failed to read .jxk header: {}", path.display()))?;
        let header = JxkHeader::decode(&hdr_buf)
            .with_context(|| format!("invalid .jxk header in {}", path.display()))?;
        let n_buckets = header.n_buckets();
        let index_bytes = n_buckets
            .checked_mul(JxkBucketIndexEntry::BYTE_SIZE)
            .ok_or_else(|| anyhow::anyhow!(".jxk index size overflow"))?;
        let mut raw_index = vec![0u8; index_bytes];
        file.seek(SeekFrom::Start(header.index_offset))
            .with_context(|| format!("failed to seek .jxk index in {}", path.display()))?;
        file.read_exact(&mut raw_index)
            .with_context(|| format!("failed to read .jxk index in {}", path.display()))?;
        let mut index = Vec::with_capacity(n_buckets);
        for chunk in raw_index.chunks_exact(JxkBucketIndexEntry::BYTE_SIZE) {
            index.push(JxkBucketIndexEntry::decode(chunk));
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            header,
            index,
        })
    }

    pub fn read_header_only(path: &Path) -> Result<JxkHeader> {
        let mut file = File::open(path)
            .with_context(|| format!("failed to open .jxk file: {}", path.display()))?;
        let mut hdr_buf = [0u8; JXK_HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .with_context(|| format!("failed to read .jxk header: {}", path.display()))?;
        JxkHeader::decode(&hdr_buf)
            .with_context(|| format!("invalid .jxk header in {}", path.display()))
    }

    /// Thread-safe bucket decode using positioned reads (`read_file_exact_at`).
    pub fn read_bucket(
        &self,
        bucket_id: usize,
        kmers_out: &mut Vec<u64>,
        counts_out: &mut Vec<u32>,
    ) -> Result<usize> {
        let entry = self
            .index
            .get(bucket_id)
            .ok_or_else(|| anyhow::anyhow!("bucket_id {bucket_id} out of range"))?;
        let n_kmers = usize::try_from(entry.n_kmers)
            .map_err(|_| anyhow::anyhow!("bucket n_kmers overflow"))?;
        if n_kmers == 0 || entry.compressed_len == 0 {
            kmers_out.clear();
            counts_out.clear();
            return Ok(0);
        }
        let comp_len = usize::try_from(entry.compressed_len)
            .map_err(|_| anyhow::anyhow!("bucket compressed_len overflow"))?;
        kmers_out.clear();
        counts_out.clear();
        JXK_DECODE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let res = (|| -> Result<usize> {
                reserve_exact_cleared(&mut scratch.payload_buf, comp_len);
                scratch.payload_buf.resize(comp_len, 0);
                read_file_exact_at(
                    &self.file,
                    &mut scratch.payload_buf[..comp_len],
                    entry.offset,
                )
                .map_err(|err| {
                    anyhow::anyhow!(
                        "failed to read bucket {bucket_id} from {}: {err}",
                        self.path.display()
                    )
                })?;
                if self.header.is_zstd_buckets() {
                    scratch.decompress_self_payload(
                        comp_len,
                        n_kmers,
                        self.header.counter_bytes,
                    )?;
                    decode_jxk_bucket_raw(
                        &scratch.raw_buf,
                        n_kmers,
                        self.header.counter_bytes,
                        kmers_out,
                        counts_out,
                    )?;
                } else {
                    decode_jxk_bucket_raw(
                        &scratch.payload_buf[..comp_len],
                        n_kmers,
                        self.header.counter_bytes,
                        kmers_out,
                        counts_out,
                    )?;
                }
                Ok(n_kmers)
            })();
            scratch.trim_oversized(TLS_SCRATCH_MAX_RETAIN_BYTES);
            res
        })
    }
}

const MAX_OPEN_JXK_POOL_FILES: usize = 128;

fn current_nofile_soft_limit() -> Option<usize> {
    #[cfg(unix)]
    {
        let mut rl = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut rl) };
        if rc == 0 {
            return Some(usize::try_from(rl.rlim_cur).unwrap_or(usize::MAX));
        }
    }
    None
}

/// Compute a unified `(max_concurrent_buckets, input_pool_fd_cap)` budget from `RLIMIT_NOFILE`
/// so concurrent output part writers and open `.jxk` input handles never exceed the process limit.
pub fn compute_jxk_stage2_fd_budget(
    requested_threads: usize,
    output_fds_per_bucket: usize,
) -> (usize, usize) {
    const BASE_RESERVED_FDS: usize = 16;
    let threads = requested_threads.max(1);
    let soft_limit = current_nofile_soft_limit().unwrap_or(1024);
    let available = soft_limit.saturating_sub(BASE_RESERVED_FDS).max(8);
    let max_concurrent_buckets = if output_fds_per_bucket == 0 {
        threads
    } else {
        let for_outputs = available.saturating_sub(4);
        (for_outputs / output_fds_per_bucket).clamp(1, threads)
    };
    let output_fds_used = max_concurrent_buckets.saturating_mul(output_fds_per_bucket);
    let input_pool_cap = available
        .saturating_sub(output_fds_used)
        .clamp(2, MAX_OPEN_JXK_POOL_FILES);
    (max_concurrent_buckets, input_pool_cap)
}

fn effective_jxk_fd_cap(reserved_fds: usize) -> usize {
    if let Some(soft) = current_nofile_soft_limit() {
        return soft
            .saturating_sub(reserved_fds)
            .clamp(4, MAX_OPEN_JXK_POOL_FILES);
    }
    MAX_OPEN_JXK_POOL_FILES
}

/// Bounded-FD multi-sample `.jxk` reader pool supporting thousands of `.jxk` files
/// without hitting `RLIMIT_NOFILE`, while keeping a lock-free fast path for small cohorts.
pub struct JxkBucketPool {
    paths: Vec<PathBuf>,
    headers: Vec<JxkHeader>,
    indices: Vec<Vec<JxkBucketIndexEntry>>,
    direct_files: Option<Vec<Arc<File>>>,
    fd_cache: Mutex<Vec<(usize, Arc<File>)>>,
    fd_cv: Condvar,
    max_open_files: usize,
    tls_retain_limit_bytes: usize,
}

impl JxkBucketPool {
    pub fn open(paths: &[PathBuf], reserved_fds: usize) -> Result<Self> {
        Self::open_with_fd_cap(paths, effective_jxk_fd_cap(reserved_fds))
    }

    pub fn open_with_fd_cap(paths: &[PathBuf], max_open_files: usize) -> Result<Self> {
        if paths.is_empty() {
            bail!("JxkBucketPool requires at least one .jxk file");
        }
        let cap = max_open_files.max(1);
        let keep_direct = paths.len() <= cap;
        let mut headers = Vec::with_capacity(paths.len());
        let mut indices = Vec::with_capacity(paths.len());
        let mut direct_files = if keep_direct {
            Some(Vec::with_capacity(paths.len()))
        } else {
            None
        };

        for path in paths {
            let mut file = File::open(path)
                .with_context(|| format!("failed to open .jxk file: {}", path.display()))?;
            let mut hdr_buf = [0u8; JXK_HEADER_SIZE];
            file.read_exact(&mut hdr_buf)
                .with_context(|| format!("failed to read .jxk header: {}", path.display()))?;
            let header = JxkHeader::decode(&hdr_buf)
                .with_context(|| format!("invalid .jxk header in {}", path.display()))?;
            let n_buckets = header.n_buckets();
            let index_bytes = n_buckets
                .checked_mul(JxkBucketIndexEntry::BYTE_SIZE)
                .ok_or_else(|| anyhow::anyhow!(".jxk index size overflow"))?;
            let mut raw_index = vec![0u8; index_bytes];
            file.seek(SeekFrom::Start(header.index_offset))
                .with_context(|| format!("failed to seek .jxk index in {}", path.display()))?;
            file.read_exact(&mut raw_index)
                .with_context(|| format!("failed to read .jxk index in {}", path.display()))?;
            let mut index = Vec::with_capacity(n_buckets);
            for chunk in raw_index.chunks_exact(JxkBucketIndexEntry::BYTE_SIZE) {
                index.push(JxkBucketIndexEntry::decode(chunk));
            }
            headers.push(header);
            indices.push(index);
            if let Some(direct) = direct_files.as_mut() {
                direct.push(Arc::new(file));
            }
        }

        Ok(Self {
            paths: paths.to_vec(),
            headers,
            indices,
            direct_files,
            fd_cache: Mutex::new(Vec::with_capacity(cap)),
            fd_cv: Condvar::new(),
            max_open_files: cap,
            tls_retain_limit_bytes: TLS_SCRATCH_MAX_RETAIN_BYTES,
        })
    }

    pub fn set_tls_retain_limit(&mut self, limit_bytes: usize) {
        self.tls_retain_limit_bytes = limit_bytes.min(TLS_SCRATCH_MAX_RETAIN_BYTES);
    }

    pub fn n_samples(&self) -> usize {
        self.paths.len()
    }

    pub fn k(&self) -> u32 {
        self.headers[0].k
    }

    pub fn bucket_bits(&self) -> u8 {
        self.headers[0].bucket_bits
    }

    pub fn bucket_total_kmers(&self, bucket_id: usize) -> u64 {
        self.indices
            .iter()
            .map(|idx| idx.get(bucket_id).map(|e| e.n_kmers).unwrap_or(0))
            .sum()
    }

    pub fn sample_bucket_kmers(&self, sample_idx: usize, bucket_id: usize) -> u64 {
        self.indices
            .get(sample_idx)
            .and_then(|idx| idx.get(bucket_id))
            .map(|e| e.n_kmers)
            .unwrap_or(0)
    }

    /// Estimate peak working-set bytes required to decode `(sample_idx, bucket_id)` in RAM,
    /// accounting for compressed payload, zstd decompression buffer, and output `Vec<u64>`.
    pub fn sample_bucket_decode_bytes(&self, sample_idx: usize, bucket_id: usize) -> u64 {
        let Some(entry) = self
            .indices
            .get(sample_idx)
            .and_then(|idx| idx.get(bucket_id))
        else {
            return 0;
        };
        if entry.n_kmers == 0 || entry.compressed_len == 0 {
            return 0;
        }
        let header = &self.headers[sample_idx];
        let keys_bytes = entry.n_kmers.saturating_mul(8);
        let decompress_bytes = if header.is_zstd_buckets() {
            entry
                .n_kmers
                .saturating_mul(12u64.saturating_add(u64::from(header.counter_bytes)))
        } else {
            0
        };
        entry
            .compressed_len
            .saturating_add(keys_bytes)
            .saturating_add(decompress_bytes)
    }

    /// Estimate total peak working-set bytes to decode all samples for `bucket_id` together.
    pub fn bucket_decode_bytes(&self, bucket_id: usize) -> u64 {
        (0..self.paths.len())
            .map(|s| self.sample_bucket_decode_bytes(s, bucket_id))
            .sum()
    }

    /// Return `(lo_inclusive, span)` for all valid k-mer codes belonging to `bucket_id`.
    pub fn bucket_key_bounds(&self, bucket_id: usize) -> (u64, u64) {
        let (shift, _) = bucket_shift_and_mask(self.k(), self.bucket_bits());
        let lo = (bucket_id as u64) << shift;
        let span = 1u64 << shift;
        (lo, span)
    }

    fn read_exact_at(&self, sample_idx: usize, offset: u64, buf: &mut [u8]) -> Result<()> {
        if let Some(direct) = &self.direct_files {
            return read_file_exact_at(&direct[sample_idx], buf, offset).map_err(|err| {
                anyhow::anyhow!(
                    "failed to read .jxk file {} at offset {}: {err}",
                    self.paths[sample_idx].display(),
                    offset
                )
            });
        }

        let file = {
            let mut cache = self.fd_cache.lock().unwrap();
            loop {
                if let Some(pos) = cache.iter().position(|(idx, _)| *idx == sample_idx) {
                    let entry = cache.remove(pos);
                    let handle = Arc::clone(&entry.1);
                    cache.push(entry);
                    break handle;
                }
                if cache.len() < self.max_open_files {
                    let path = &self.paths[sample_idx];
                    let opened = Arc::new(File::open(path).with_context(|| {
                        format!("failed to open .jxk file: {}", path.display())
                    })?);
                    cache.push((sample_idx, Arc::clone(&opened)));
                    break opened;
                }
                if let Some(evict_pos) = cache.iter().position(|(_, f)| Arc::strong_count(f) == 1) {
                    cache.remove(evict_pos);
                    let path = &self.paths[sample_idx];
                    match File::open(path) {
                        Ok(f) => {
                            let opened = Arc::new(f);
                            cache.push((sample_idx, Arc::clone(&opened)));
                            break opened;
                        }
                        Err(err) => {
                            self.fd_cv.notify_one();
                            return Err(err).with_context(|| {
                                format!("failed to open .jxk file: {}", path.display())
                            });
                        }
                    }
                }
                cache = self.fd_cv.wait(cache).unwrap();
            }
        };

        let read_res = read_file_exact_at(&file, buf, offset).map_err(|err| {
            anyhow::anyhow!(
                "failed to read .jxk file {} at offset {}: {err}",
                self.paths[sample_idx].display(),
                offset
            )
        });
        drop(file);
        let _guard = self.fd_cache.lock().unwrap();
        self.fd_cv.notify_one();
        drop(_guard);
        read_res
    }

    pub fn read_bucket_filtered(
        &self,
        sample_idx: usize,
        bucket_id: usize,
        min_count: u32,
        key_range: Option<(u64, u64)>,
        kmers_out: &mut Vec<u64>,
    ) -> Result<usize> {
        let entry = self.indices[sample_idx]
            .get(bucket_id)
            .ok_or_else(|| anyhow::anyhow!("bucket_id {bucket_id} out of range"))?;
        let n_kmers = usize::try_from(entry.n_kmers)
            .map_err(|_| anyhow::anyhow!("bucket n_kmers overflow"))?;
        if n_kmers == 0 || entry.compressed_len == 0 {
            kmers_out.clear();
            return Ok(0);
        }
        let comp_len = usize::try_from(entry.compressed_len)
            .map_err(|_| anyhow::anyhow!("bucket compressed_len overflow"))?;
        let header = &self.headers[sample_idx];
        kmers_out.clear();
        JXK_DECODE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let res = (|| -> Result<usize> {
                reserve_exact_cleared(&mut scratch.payload_buf, comp_len);
                scratch.payload_buf.resize(comp_len, 0);
                self.read_exact_at(
                    sample_idx,
                    entry.offset,
                    &mut scratch.payload_buf[..comp_len],
                )?;
                if header.is_zstd_buckets() {
                    scratch.decompress_self_payload(comp_len, n_kmers, header.counter_bytes)?;
                    decode_jxk_bucket_filtered_raw(
                        &scratch.raw_buf,
                        n_kmers,
                        header.counter_bytes,
                        min_count,
                        key_range,
                        kmers_out,
                    )
                } else {
                    decode_jxk_bucket_filtered_raw(
                        &scratch.payload_buf[..comp_len],
                        n_kmers,
                        header.counter_bytes,
                        min_count,
                        key_range,
                        kmers_out,
                    )
                }
            })();
            scratch.trim_oversized(self.tls_retain_limit_bytes);
            res
        })
    }

    /// Stream a single oversized sample bucket directly into a `PresenceSubrunWriter` in O(1)
    /// RAM without allocating a whole-bucket payload or k-mer vector.
    pub fn stream_bucket_into_subrun(
        &self,
        sample_idx: usize,
        bucket_id: usize,
        min_count: u32,
        writer: &mut PresenceSubrunWriter,
    ) -> Result<()> {
        let entry = self.indices[sample_idx]
            .get(bucket_id)
            .ok_or_else(|| anyhow::anyhow!("bucket_id {bucket_id} out of range"))?;
        let n_kmers = usize::try_from(entry.n_kmers)
            .map_err(|_| anyhow::anyhow!("bucket n_kmers overflow"))?;
        if n_kmers == 0 || entry.compressed_len == 0 {
            return Ok(());
        }
        if min_count > 1 {
            bail!(
                "single sample bucket {bucket_id} in {} ({n_kmers} k-mers) exceeds memory budget when min_count > 1; increase memory budget",
                self.paths[sample_idx].display()
            );
        }
        let header = &self.headers[sample_idx];
        let slice_reader = JxkPoolSliceReader {
            pool: self,
            sample_idx,
            next_offset: entry.offset,
            remaining: entry.compressed_len,
        };
        if header.is_zstd_buckets() {
            let buf_in = BufReader::with_capacity(64 * 1024, slice_reader);
            let decoder = zstd::stream::read::Decoder::with_buffer(buf_in)
                .context("failed to open streaming zstd decoder for .jxk bucket")?;
            let mut buf_dec = BufReader::with_capacity(64 * 1024, decoder);
            writer.append_single_sample_stream(
                sample_idx,
                n_kmers,
                header.counter_bytes,
                &mut buf_dec,
            )
        } else {
            let mut buf_in = BufReader::with_capacity(64 * 1024, slice_reader);
            writer.append_single_sample_stream(
                sample_idx,
                n_kmers,
                header.counter_bytes,
                &mut buf_in,
            )
        }
    }
}

struct JxkPoolSliceReader<'a> {
    pool: &'a JxkBucketPool,
    sample_idx: usize,
    next_offset: u64,
    remaining: u64,
}

impl Read for JxkPoolSliceReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.remaining == 0 || buf.is_empty() {
            return Ok(0);
        }
        let to_read = (self.remaining as usize).min(buf.len());
        self.pool
            .read_exact_at(self.sample_idx, self.next_offset, &mut buf[..to_read])
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::Other, err.to_string()))?;
        self.next_offset += to_read as u64;
        self.remaining -= to_read as u64;
        Ok(to_read)
    }
}

/// Fixed-capacity K-way tournament (loser) tree for multi-way sorted stream merging.
/// Replaces `BinaryHeap` pop+push pairs with a single leaf-to-root pass (`log2(K)` comparisons).
/// Ties on equal keys are broken deterministically in ascending stream-index order.
pub struct LoserTree<K: Ord + Copy> {
    n: usize,
    m: usize,
    keys: Vec<Option<K>>,
    tree: Vec<usize>,
}

#[inline]
fn loser_tree_is_better<K: Ord + Copy>(keys: &[Option<K>], a: usize, b: usize) -> bool {
    match (keys[a], keys[b]) {
        (Some(ka), Some(kb)) => ka < kb || (ka == kb && a < b),
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => a < b,
    }
}

impl<K: Ord + Copy> LoserTree<K> {
    pub fn new(mut initial_keys: Vec<Option<K>>) -> Self {
        let n = initial_keys.len();
        if n == 0 {
            return Self {
                n: 0,
                m: 0,
                keys: Vec::new(),
                tree: Vec::new(),
            };
        }
        let m = n.next_power_of_two();
        if initial_keys.capacity() < m {
            initial_keys.reserve_exact(m - initial_keys.len());
        }
        initial_keys.resize(m, None);
        if m == 1 {
            return Self {
                n,
                m: 1,
                keys: initial_keys,
                tree: vec![0],
            };
        }
        let mut tree = vec![0usize; m];
        let mut winners = vec![0usize; m];
        for node in (m / 2)..m {
            let left = (node - m / 2) * 2;
            let right = left + 1;
            if loser_tree_is_better(&initial_keys, left, right) {
                winners[node] = left;
                tree[node] = right;
            } else {
                winners[node] = right;
                tree[node] = left;
            }
        }
        for node in (1..(m / 2)).rev() {
            let left = winners[node * 2];
            let right = winners[node * 2 + 1];
            if loser_tree_is_better(&initial_keys, left, right) {
                winners[node] = left;
                tree[node] = right;
            } else {
                winners[node] = right;
                tree[node] = left;
            }
        }
        tree[0] = winners[1];
        Self {
            n,
            m,
            keys: initial_keys,
            tree,
        }
    }

    #[inline]
    pub fn peek_winner(&self) -> Option<(usize, K)> {
        if self.n == 0 {
            return None;
        }
        let idx = self.tree[0];
        self.keys[idx].map(|k| (idx, k))
    }

    #[inline]
    pub fn replace_winner(&mut self, new_key: Option<K>) {
        if self.n == 0 {
            return;
        }
        let mut winner = self.tree[0];
        self.keys[winner] = new_key;
        if self.m == 1 {
            return;
        }
        let mut node = (winner + self.m) >> 1;
        while node > 0 {
            let challenger = self.tree[node];
            if loser_tree_is_better(&self.keys, challenger, winner) {
                self.tree[node] = winner;
                winner = challenger;
            }
            node >>= 1;
        }
        self.tree[0] = winner;
    }
}

const PRESENCE_SUBRUN_REC_BYTES: usize = 12; // kmer: u64 + sample_id: u32
const PRESENCE_SUBRUN_READ_BUDGET: usize = 4 * 1024 * 1024;

/// Single-file temporary sub-run writer for merging an oversized bucket in sample batches
/// without key-space skew sensitivity and using only 1 OS file descriptor.
pub struct PresenceSubrunWriter {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    cursor: u64,
    slices: Vec<(u64, u64)>,
    transferred: bool,
}

impl PresenceSubrunWriter {
    pub fn create(path: PathBuf) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create subrun parent dir: {}", parent.display())
                })?;
            }
        }
        let file = File::create(&path)
            .with_context(|| format!("failed to create bucket subrun file: {}", path.display()))?;
        Ok(Self {
            path,
            writer: Some(BufWriter::with_capacity(256 * 1024, file)),
            cursor: 0,
            slices: Vec::new(),
            transferred: false,
        })
    }

    /// Heap-merge a decoded batch of samples (`sample_offset .. sample_offset + sample_kmers.len()`)
    /// into one sorted `(kmer, sample_id)` slice in the single temporary sub-run file.
    pub fn append_sample_batch(
        &mut self,
        sample_offset: usize,
        sample_kmers: &mut [Vec<u64>],
    ) -> Result<()> {
        let initial: Vec<Option<u64>> = sample_kmers.iter().map(|v| v.first().copied()).collect();
        let mut tree = LoserTree::new(initial);
        if tree.peek_winner().is_none() {
            return Ok(());
        }
        let mut positions = vec![0usize; sample_kmers.len()];
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("subrun writer already closed"))?;
        let start_offset = self.cursor;
        let mut rec_buf = [0u8; PRESENCE_SUBRUN_REC_BYTES];
        let mut written_bytes = 0u64;

        while let Some((local_idx, kmer)) = tree.peek_winner() {
            let sample_id = u32::try_from(sample_offset + local_idx)
                .map_err(|_| anyhow::anyhow!("sample_id exceeds u32"))?;
            rec_buf[0..8].copy_from_slice(&kmer.to_le_bytes());
            rec_buf[8..12].copy_from_slice(&sample_id.to_le_bytes());
            writer.write_all(&rec_buf)?;
            written_bytes += PRESENCE_SUBRUN_REC_BYTES as u64;
            positions[local_idx] += 1;
            let next_key = sample_kmers[local_idx].get(positions[local_idx]).copied();
            if next_key.is_none() {
                sample_kmers[local_idx] = Vec::new();
            }
            tree.replace_winner(next_key);
        }
        self.cursor = self
            .cursor
            .checked_add(written_bytes)
            .ok_or_else(|| anyhow::anyhow!("subrun file offset overflow"))?;
        self.slices.push((start_offset, written_bytes));
        Ok(())
    }

    /// Stream-decode a single sample's delta-varint k-mer list into one sorted slice in O(1) RAM.
    pub fn append_single_sample_stream<R: BufRead>(
        &mut self,
        sample_idx: usize,
        n_kmers: usize,
        counter_bytes: u8,
        reader: &mut R,
    ) -> Result<()> {
        if n_kmers == 0 {
            return Ok(());
        }
        let sample_id =
            u32::try_from(sample_idx).map_err(|_| anyhow::anyhow!("sample_id exceeds u32"))?;
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("subrun writer already closed"))?;
        let start_offset = self.cursor;
        let mut rec_buf = [0u8; PRESENCE_SUBRUN_REC_BYTES];
        rec_buf[8..12].copy_from_slice(&sample_id.to_le_bytes());
        let mut written_bytes = 0u64;
        let mut prev = 0u64;

        for idx in 0..n_kmers {
            let delta = read_varint_u64_from_bufread(reader)?;
            let code = if idx == 0 {
                delta
            } else {
                if delta == 0 {
                    bail!("corrupted .jxk bucket: duplicate k-mer delta=0");
                }
                prev.checked_add(delta)
                    .ok_or_else(|| anyhow::anyhow!("corrupted .jxk bucket: k-mer delta overflow"))?
            };
            prev = code;
            rec_buf[0..8].copy_from_slice(&code.to_le_bytes());
            writer.write_all(&rec_buf)?;
            written_bytes += PRESENCE_SUBRUN_REC_BYTES as u64;
        }

        let expected_count_bytes = (n_kmers as u64)
            .checked_mul(u64::from(counter_bytes))
            .ok_or_else(|| anyhow::anyhow!("jxk bucket count byte length overflow"))?;
        let mut trailing_bytes = 0u64;
        loop {
            let buf = reader
                .fill_buf()
                .context("failed to verify trailing count bytes in .jxk bucket")?;
            if buf.is_empty() {
                break;
            }
            let n = buf.len();
            trailing_bytes = trailing_bytes.saturating_add(n as u64);
            reader.consume(n);
        }
        if trailing_bytes != expected_count_bytes {
            bail!(
                "corrupted .jxk bucket: trailing count bytes mismatch (got {trailing_bytes}, expected {expected_count_bytes})"
            );
        }

        self.cursor = self
            .cursor
            .checked_add(written_bytes)
            .ok_or_else(|| anyhow::anyhow!("subrun file offset overflow"))?;
        self.slices.push((start_offset, written_bytes));
        Ok(())
    }

    fn append_merged_slices(
        &mut self,
        src_file: &File,
        src_path: &Path,
        src_slices: &[(u64, u64)],
    ) -> Result<()> {
        if src_slices.is_empty() {
            return Ok(());
        }
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("subrun writer already closed"))?;
        let per_slice_buf = compute_presence_subrun_slice_buf(src_slices.len());
        let mut cursors = Vec::with_capacity(src_slices.len());
        let mut initial = Vec::with_capacity(src_slices.len().next_power_of_two());
        for &(offset, byte_len) in src_slices {
            let mut cur =
                PresenceSliceCursor::new(src_file, src_path, offset, byte_len, per_slice_buf)?;
            initial.push(cur.read_next()?);
            cursors.push(cur);
        }
        let mut tree = LoserTree::new(initial);
        if tree.peek_winner().is_none() {
            return Ok(());
        }
        let start_offset = self.cursor;
        let mut rec_buf = [0u8; PRESENCE_SUBRUN_REC_BYTES];
        let mut written_bytes = 0u64;
        while let Some((slice_idx, (kmer, sample_id))) = tree.peek_winner() {
            rec_buf[0..8].copy_from_slice(&kmer.to_le_bytes());
            rec_buf[8..12].copy_from_slice(&sample_id.to_le_bytes());
            writer.write_all(&rec_buf)?;
            written_bytes += PRESENCE_SUBRUN_REC_BYTES as u64;
            let next_key = cursors[slice_idx].read_next()?;
            tree.replace_winner(next_key);
        }
        self.cursor = self
            .cursor
            .checked_add(written_bytes)
            .ok_or_else(|| anyhow::anyhow!("subrun file offset overflow"))?;
        self.slices.push((start_offset, written_bytes));
        Ok(())
    }

    pub fn finish(mut self) -> Result<PresenceSubrunReader> {
        if let Some(mut w) = self.writer.take() {
            w.flush()?;
        }
        let file = File::open(&self.path).with_context(|| {
            format!(
                "failed to reopen bucket subrun file: {}",
                self.path.display()
            )
        })?;
        self.transferred = true;
        Ok(PresenceSubrunReader {
            path: self.path.clone(),
            file,
            slices: std::mem::take(&mut self.slices),
        })
    }
}

impl Drop for PresenceSubrunWriter {
    fn drop(&mut self) {
        let _ = self.writer.take();
        if !self.transferred {
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct PresenceSliceCursor<'a> {
    file: &'a File,
    path: &'a Path,
    next_offset: u64,
    end_offset: u64,
    buf: Vec<u8>,
    pos: usize,
    cap: usize,
}

impl<'a> PresenceSliceCursor<'a> {
    fn new(
        file: &'a File,
        path: &'a Path,
        offset: u64,
        byte_len: u64,
        max_buf: usize,
    ) -> Result<Self> {
        let aligned = (max_buf / PRESENCE_SUBRUN_REC_BYTES).max(1) * PRESENCE_SUBRUN_REC_BYTES;
        let buf_len = aligned
            .min(byte_len as usize)
            .max(PRESENCE_SUBRUN_REC_BYTES);
        Ok(Self {
            file,
            path,
            next_offset: offset,
            end_offset: offset.saturating_add(byte_len),
            buf: vec![0u8; buf_len],
            pos: 0,
            cap: 0,
        })
    }

    fn read_next(&mut self) -> Result<Option<(u64, u32)>> {
        if self.pos == self.cap {
            let remaining = self.end_offset.saturating_sub(self.next_offset);
            if remaining == 0 {
                return Ok(None);
            }
            let to_read = (remaining as usize).min(self.buf.len());
            let aligned = to_read - (to_read % PRESENCE_SUBRUN_REC_BYTES);
            read_file_exact_at(self.file, &mut self.buf[..aligned], self.next_offset).map_err(
                |err| {
                    anyhow::anyhow!(
                        "failed to read bucket subrun {} at offset {}: {err}",
                        self.path.display(),
                        self.next_offset
                    )
                },
            )?;
            self.next_offset += aligned as u64;
            self.pos = 0;
            self.cap = aligned;
        }
        let chunk = &self.buf[self.pos..self.pos + PRESENCE_SUBRUN_REC_BYTES];
        self.pos += PRESENCE_SUBRUN_REC_BYTES;
        let kmer = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let sample_id = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        Ok(Some((kmer, sample_id)))
    }
}

/// Single-FD streaming reader over all sample-batch sub-runs of one bucket; removes its
/// temporary file automatically on drop.
pub struct PresenceSubrunReader {
    path: PathBuf,
    file: File,
    slices: Vec<(u64, u64)>,
}

const PRESENCE_SUBRUN_MIN_SLICE_BUF: usize = 1020; // multiple of PRESENCE_SUBRUN_REC_BYTES (12)

impl PresenceSubrunReader {
    pub fn merge_each_kmer<F>(&self, n_samples: usize, on_kmer: F) -> Result<()>
    where
        F: FnMut(u64, &[u32]) -> Result<()>,
    {
        self.merge_each_kmer_with_fanin(n_samples, max_subrun_merge_fanin(), on_kmer)
    }

    fn merge_each_kmer_with_fanin<F>(
        &self,
        n_samples: usize,
        max_fanin: usize,
        mut on_kmer: F,
    ) -> Result<()>
    where
        F: FnMut(u64, &[u32]) -> Result<()>,
    {
        if self.slices.is_empty() {
            return Ok(());
        }
        let fanin = max_fanin.max(2);
        let mut compacted: Option<PresenceSubrunReader> = None;
        let mut pass = 0usize;
        loop {
            let (src_file, src_path, src_slices) = match compacted.as_ref() {
                Some(r) => (&r.file, r.path.as_path(), r.slices.as_slice()),
                None => (&self.file, self.path.as_path(), self.slices.as_slice()),
            };
            if src_slices.len() <= fanin {
                return merge_presence_slices(
                    src_file,
                    src_path,
                    src_slices,
                    n_samples,
                    &mut on_kmer,
                );
            }
            let compact_path = PathBuf::from(format!("{}.compact_{pass}.tmp", self.path.display()));
            let mut compact_writer = PresenceSubrunWriter::create(compact_path)?;
            for chunk in src_slices.chunks(fanin) {
                compact_writer.append_merged_slices(src_file, src_path, chunk)?;
            }
            compacted = Some(compact_writer.finish()?);
            pass += 1;
        }
    }
}

fn merge_presence_slices<F>(
    file: &File,
    path: &Path,
    slices: &[(u64, u64)],
    n_samples: usize,
    on_kmer: &mut F,
) -> Result<()>
where
    F: FnMut(u64, &[u32]) -> Result<()>,
{
    let per_slice_buf = compute_presence_subrun_slice_buf(slices.len());
    let mut cursors = Vec::with_capacity(slices.len());
    let mut initial = Vec::with_capacity(slices.len().next_power_of_two());
    for &(offset, byte_len) in slices {
        let mut cur = PresenceSliceCursor::new(file, path, offset, byte_len, per_slice_buf)?;
        initial.push(cur.read_next()?);
        cursors.push(cur);
    }
    let mut tree = LoserTree::new(initial);
    let mut present_samples = Vec::<u32>::with_capacity(n_samples);
    while let Some((first_slice, (current_kmer, first_sample))) = tree.peek_winner() {
        present_samples.clear();
        present_samples.push(first_sample);
        let next_key = cursors[first_slice].read_next()?;
        tree.replace_winner(next_key);
        while let Some((slice_idx, (nk, sample_id))) = tree.peek_winner() {
            if nk != current_kmer {
                break;
            }
            present_samples.push(sample_id);
            let next_key = cursors[slice_idx].read_next()?;
            tree.replace_winner(next_key);
        }
        on_kmer(current_kmer, &present_samples)?;
    }
    Ok(())
}

impl Drop for PresenceSubrunReader {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn subrun_merge_meta_bytes(n_slices: usize) -> usize {
    if n_slices == 0 {
        return 0;
    }
    let m = n_slices.next_power_of_two();
    let cursors_bytes = n_slices.saturating_mul(std::mem::size_of::<PresenceSliceCursor<'_>>());
    let tree_keys_bytes = m.saturating_mul(std::mem::size_of::<Option<(u64, u32)>>());
    // Account for both `LoserTree::tree` and temporary `winners` during `LoserTree::new`.
    let tree_idx_bytes = m.saturating_mul(2 * std::mem::size_of::<usize>());
    cursors_bytes
        .saturating_add(tree_keys_bytes)
        .saturating_add(tree_idx_bytes)
}

fn max_subrun_merge_fanin() -> usize {
    let mut lo = 2usize;
    let mut hi = (PRESENCE_SUBRUN_READ_BUDGET / PRESENCE_SUBRUN_MIN_SLICE_BUF).max(2);
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        let needed = subrun_merge_meta_bytes(mid)
            .saturating_add(mid.saturating_mul(PRESENCE_SUBRUN_MIN_SLICE_BUF));
        if needed <= PRESENCE_SUBRUN_READ_BUDGET {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn compute_presence_subrun_slice_buf(n_slices: usize) -> usize {
    if n_slices == 0 {
        return 0;
    }
    let meta_bytes = subrun_merge_meta_bytes(n_slices);
    let buf_budget = PRESENCE_SUBRUN_READ_BUDGET.saturating_sub(meta_bytes);
    let raw_per_slice = (buf_budget / n_slices).min(48 * 1024);
    let aligned = (raw_per_slice / PRESENCE_SUBRUN_REC_BYTES) * PRESENCE_SUBRUN_REC_BYTES;
    aligned.max(PRESENCE_SUBRUN_REC_BYTES)
}

/// Normalize a user-supplied prefix or `.jxk` path into the canonical `.jxk` file path.
pub fn resolve_jxk_path(path_or_prefix: &str) -> PathBuf {
    let trimmed = path_or_prefix.trim();
    if trimmed.to_ascii_lowercase().ends_with(".jxk") {
        PathBuf::from(trimmed)
    } else {
        PathBuf::from(format!("{trimmed}.jxk"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn jxk_roundtrip_multiple_buckets() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_jxk_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.jxk");

        let mut writer = JxkWriter::create(&path, 21, 4, true, 2, 65535).unwrap();
        let b0_k = vec![0u64, 5, 19, 1000];
        let b0_c = vec![2u16, 15, 300, 65535];
        let b0_payload = encode_jxk_bucket_u16(&b0_k, &b0_c).unwrap();
        writer
            .write_compressed_bucket(0, b0_k.len() as u64, &b0_payload)
            .unwrap();

        let b3_k = vec![10_000_000u64, 10_000_001, 10_000_500];
        let b3_c = vec![3u16, 42, 7];
        let b3_payload = encode_jxk_bucket_u16(&b3_k, &b3_c).unwrap();
        writer
            .write_compressed_bucket(3, b3_k.len() as u64, &b3_payload)
            .unwrap();

        writer.finish(7, 65904).unwrap();

        let reader = JxkFile::open(&path).unwrap();
        assert_eq!(reader.header.k, 21);
        assert_eq!(reader.header.bucket_bits, 4);
        assert_eq!(reader.header.counter_bytes, 2);
        assert!(reader.header.is_canonical());
        assert_eq!(reader.header.n_unique_kmers, 7);
        assert_eq!(reader.header.n_total_kmers, 65904);

        let mut kmers = Vec::new();
        let mut counts = Vec::new();
        assert_eq!(reader.read_bucket(0, &mut kmers, &mut counts).unwrap(), 4);
        assert_eq!(kmers, b0_k);
        assert_eq!(counts, vec![2, 15, 300, 65535]);

        assert_eq!(reader.read_bucket(1, &mut kmers, &mut counts).unwrap(), 0);
        assert!(kmers.is_empty());

        assert_eq!(reader.read_bucket(3, &mut kmers, &mut counts).unwrap(), 3);
        assert_eq!(kmers, b3_k);
        assert_eq!(counts, vec![3, 42, 7]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn jxk_bucket_pool_bounded_fd_and_subrange_filtering() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_jxk_pool_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let mut paths = Vec::new();
        for s in 0..4u64 {
            let path = dir.join(format!("s{s}.jxk"));
            let mut writer = JxkWriter::create(&path, 8, 2, true, 1, 65535).unwrap();
            // k=8, bucket_bits=2 -> shift=14, bucket 0 covers [0, 16384)
            let kmers = vec![10 + s, 1000 + s, 9000 + s, 15000 + s];
            let counts = vec![1u16, 5, 20, 2];
            let payload = encode_jxk_bucket_u16(&kmers, &counts).unwrap();
            writer
                .write_compressed_bucket(0, kmers.len() as u64, &payload)
                .unwrap();
            writer.finish(kmers.len() as u64, 28).unwrap();
            paths.push(path);
        }

        let pool = JxkBucketPool::open_with_fd_cap(&paths, 1).unwrap();
        assert_eq!(pool.n_samples(), 4);
        assert_eq!(pool.bucket_total_kmers(0), 16);
        let (lo, span) = pool.bucket_key_bounds(0);
        assert_eq!((lo, span), (0, 1 << 14));

        let mut out = Vec::new();
        // Split [0, 16384) into [0, 8192) and [8192, 16384)
        let mut combined = Vec::new();
        pool.read_bucket_filtered(2, 0, 1, Some((0, 8192)), &mut out)
            .unwrap();
        combined.extend_from_slice(&out);
        pool.read_bucket_filtered(2, 0, 1, Some((8192, 16384)), &mut out)
            .unwrap();
        combined.extend_from_slice(&out);
        assert_eq!(combined, vec![12, 1002, 9002, 15002]);

        // min_count = 5 keeps only counts 5 and 20
        pool.read_bucket_filtered(1, 0, 5, None, &mut out).unwrap();
        assert_eq!(out, vec![1001, 9001]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stream_bucket_into_subrun_and_read_budget_cap() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_jxk_stream_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let path = dir.join("s0.jxk");
        let mut writer = JxkWriter::create(&path, 8, 2, true, 1, 65535).unwrap();
        let kmers = vec![10u64, 500, 4096, 12345];
        let counts = vec![1u16, 3, 2, 7];
        let payload = encode_jxk_bucket_u16(&kmers, &counts).unwrap();
        writer
            .write_compressed_bucket(0, kmers.len() as u64, &payload)
            .unwrap();
        writer.finish(kmers.len() as u64, 13).unwrap();

        let pool = JxkBucketPool::open_with_fd_cap(&[path], 1).unwrap();
        let subrun_path = dir.join("subrun.tmp");
        let mut sub_writer = PresenceSubrunWriter::create(subrun_path).unwrap();

        // min_count > 1 must fail fast before allocating.
        assert!(pool
            .stream_bucket_into_subrun(0, 0, 2, &mut sub_writer)
            .is_err());

        // min_count <= 1 streams all k-mers identically.
        pool.stream_bucket_into_subrun(0, 0, 1, &mut sub_writer)
            .unwrap();
        let reader = sub_writer.finish().unwrap();
        let mut observed = Vec::new();
        reader
            .merge_each_kmer(1, |kmer, present| {
                assert_eq!(present, &[0]);
                observed.push(kmer);
                Ok(())
            })
            .unwrap();
        assert_eq!(observed, kmers);
        drop(reader);

        // Verify max_subrun_merge_fanin stays strictly within the 4 MiB budget.
        let max_fanin = max_subrun_merge_fanin();
        let per_slice_buf = compute_presence_subrun_slice_buf(max_fanin);
        assert_eq!(per_slice_buf % PRESENCE_SUBRUN_REC_BYTES, 0);
        assert!(
            subrun_merge_meta_bytes(max_fanin) + max_fanin * per_slice_buf
                <= PRESENCE_SUBRUN_READ_BUDGET
        );

        // Verify multi-pass compaction when slices exceed max_fanin.
        let mp_path = dir.join("multipass.tmp");
        let mut mp_writer = PresenceSubrunWriter::create(mp_path.clone()).unwrap();
        for s in 0..25usize {
            let mut batch = vec![vec![100u64, 200 + (s as u64 % 5)]];
            mp_writer.append_sample_batch(s, &mut batch).unwrap();
        }
        let mp_reader = mp_writer.finish().unwrap();
        let mut merged = Vec::<(u64, Vec<u32>)>::new();
        mp_reader
            .merge_each_kmer_with_fanin(25, 4, |kmer, present| {
                merged.push((kmer, present.to_vec()));
                Ok(())
            })
            .unwrap();
        drop(mp_reader);
        assert_eq!(merged.len(), 6);
        assert_eq!(merged[0].0, 100);
        assert_eq!(merged[0].1.len(), 25);
        for idx in 0..5usize {
            assert_eq!(merged[idx + 1].0, 200 + idx as u64);
            assert_eq!(merged[idx + 1].1.len(), 5);
        }
        assert!(!mp_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loser_tree_merges_various_arities_and_duplicates() {
        for n in [0usize, 1, 2, 3, 7, 17] {
            let streams: Vec<Vec<u64>> = (0..n)
                .map(|i| {
                    if i % 4 == 3 {
                        Vec::new()
                    } else {
                        vec![10, 20 + (i as u64 % 3), 100 + i as u64]
                    }
                })
                .collect();
            let initial: Vec<Option<u64>> = streams.iter().map(|s| s.first().copied()).collect();
            let mut tree = LoserTree::new(initial);
            let mut pos = vec![0usize; n];
            let mut got = Vec::<(u64, usize)>::new();
            while let Some((idx, k)) = tree.peek_winner() {
                got.push((k, idx));
                pos[idx] += 1;
                tree.replace_winner(streams[idx].get(pos[idx]).copied());
            }
            let mut expected = Vec::<(u64, usize)>::new();
            for (idx, s) in streams.iter().enumerate() {
                for &k in s {
                    expected.push((k, idx));
                }
            }
            expected.sort_unstable();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn jxk_decode_scratch_handles_sparse_varints_and_multiframe_zstd() {
        let mut decompressor = None;
        let mut raw_buf = Vec::new();

        // 1. Dense bucket fits in the initial 6 * n_kmers capacity hint (BulkInitial).
        let dense_kmers: Vec<u64> = (0..1_000u64).map(|i| i * 3).collect();
        let dense_counts = vec![2u16; dense_kmers.len()];
        let dense_payload = encode_jxk_bucket_u16(&dense_kmers, &dense_counts).unwrap();
        let path_initial = decompress_zstd_into(
            &mut decompressor,
            &dense_payload,
            dense_kmers.len(),
            2,
            &mut raw_buf,
        )
        .unwrap();
        assert_eq!(path_initial, DecompressPath::BulkInitial);

        // 2. Sparse 8-byte varint deltas (10 bytes/kmer > 6 bytes/kmer initial hint) must trigger
        // BulkRetry and stay within the exact upper-bound budget without doubling overshoot.
        raw_buf = Vec::new();
        let sparse_n = 1_000usize;
        let sparse_kmers: Vec<u64> = (0..sparse_n as u64).map(|i| i * (1u64 << 50)).collect();
        let sparse_counts: Vec<u16> = (0..sparse_n).map(|i| (i % 5 + 1) as u16).collect();
        let sparse_payload = encode_jxk_bucket_u16(&sparse_kmers, &sparse_counts).unwrap();
        let path_retry = decompress_zstd_into(
            &mut decompressor,
            &sparse_payload,
            sparse_n,
            2,
            &mut raw_buf,
        )
        .unwrap();
        assert_eq!(path_retry, DecompressPath::BulkRetry);
        assert!(
            raw_buf.capacity() <= sparse_n * (10 + 2),
            "expected exact capacity <= {}, got {}",
            sparse_n * 12,
            raw_buf.capacity()
        );

        let mut out_k = Vec::new();
        let mut out_c = Vec::new();
        decode_jxk_bucket(&sparse_payload, sparse_n, 2, true, &mut out_k, &mut out_c).unwrap();
        assert_eq!(out_k, sparse_kmers);
        assert_eq!(out_c.len(), sparse_n);

        decode_jxk_bucket_filtered(&sparse_payload, sparse_n, 2, true, 4, None, &mut out_k)
            .unwrap();
        assert_eq!(out_k.len(), sparse_n * 2 / 5);

        // 3. Corrupt payload 1 byte past n_kmers * (10 + counter_bytes) must be rejected without
        // doubling raw_buf capacity past format_max_bytes.
        raw_buf = Vec::new();
        let limit_kmers = 65_536usize;
        let format_max = limit_kmers * (10 + 2);
        let over_raw = vec![0x5Au8; format_max + 1];
        let over_payload = zstd::bulk::compress(&over_raw, 3).unwrap();
        let err = decompress_zstd_into(
            &mut decompressor,
            &over_payload,
            limit_kmers,
            2,
            &mut raw_buf,
        )
        .unwrap_err();
        assert!(err.to_string().contains("exceeds format limit"));
        assert_eq!(raw_buf.capacity(), format_max);

        // 4. Pure per-task Stage 2 RAM budget scales per-buffer TLS retain limit without global
        // mutable state, so concurrent low- and high-budget jobs cannot overwrite each other.
        let (low_budget, low_retain) = compute_jxk_stage2_ram_budget(8, 8);
        let (high_budget, high_retain) = compute_jxk_stage2_ram_budget(2048, 8);
        assert_eq!(low_retain, 64 * 1024);
        assert_eq!(low_budget, 3 * 1024 * 1024);
        assert_eq!(high_retain, TLS_SCRATCH_MAX_RETAIN_BYTES);
        assert!(high_budget > low_budget);
    }
}
