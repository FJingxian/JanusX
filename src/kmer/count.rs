use crate::gload::read_file_exact_at;
use crate::kmer::encode::{bucket_shift_and_mask, encode_base_acgt};
use crate::kmer::jxk::{
    encode_jxk_bucket_u16, resolve_jxk_path, JxkWriter, LoserTree, JXK_DEFAULT_BUCKET_BITS,
};
use anyhow::{bail, Context, Result};
use flate2::read::{GzDecoder, MultiGzDecoder};
use pyo3::exceptions::{PyKeyboardInterrupt, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_VARINT_REC_BYTES: usize = 20; // max 10 bytes (delta u64) + 10 bytes (count u64)
const RADIX_SORT_THRESHOLD: usize = 2048;
static TEMP_RUN_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
fn encode_varint_u64(mut v: u64, out: &mut [u8; 10]) -> usize {
    let mut i = 0usize;
    while v >= 0x80 {
        out[i] = ((v as u8) & 0x7F) | 0x80;
        v >>= 7;
        i += 1;
    }
    out[i] = v as u8;
    i + 1
}

#[inline]
fn decode_varint_u64(data: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            bail!("truncated varint u64 in spill slice");
        }
        let byte = data[*pos];
        *pos += 1;
        let low = u64::from(byte & 0x7F);
        if shift >= 64 || (shift == 63 && low > 1) {
            bail!("varint u64 overflow in spill slice");
        }
        val |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn write_delta_varint_pairs(writer: &mut BufWriter<File>, entries: &[(u64, u64)]) -> Result<u64> {
    let mut kbuf = [0u8; 10];
    let mut cbuf = [0u8; 10];
    let mut written = 0u64;
    let mut prev = 0u64;
    for (idx, &(kmer, count)) in entries.iter().enumerate() {
        let delta = if idx == 0 {
            kmer
        } else {
            if kmer <= prev {
                bail!("spill bucket k-mers must be strictly ascending");
            }
            kmer - prev
        };
        prev = kmer;
        let kn = encode_varint_u64(delta, &mut kbuf);
        let cn = encode_varint_u64(count, &mut cbuf);
        writer.write_all(&kbuf[..kn])?;
        writer.write_all(&cbuf[..cn])?;
        written = written
            .checked_add((kn + cn) as u64)
            .ok_or_else(|| anyhow::anyhow!("spill bucket byte length overflow"))?;
    }
    Ok(written)
}

fn write_delta_varint_sorted_codes(
    writer: &mut BufWriter<File>,
    sorted_codes: &[u64],
) -> Result<u64> {
    if sorted_codes.is_empty() {
        return Ok(0);
    }
    let mut kbuf = [0u8; 10];
    let mut cbuf = [0u8; 10];
    let mut written = 0u64;
    let mut cur = sorted_codes[0];
    let mut cnt = 1u64;
    let mut prev = 0u64;
    let mut first = true;

    for &c in &sorted_codes[1..] {
        if c == cur {
            cnt = cnt.saturating_add(1);
        } else {
            let delta = if first {
                first = false;
                cur
            } else {
                cur - prev
            };
            prev = cur;
            let kn = encode_varint_u64(delta, &mut kbuf);
            let cn = encode_varint_u64(cnt, &mut cbuf);
            writer.write_all(&kbuf[..kn])?;
            writer.write_all(&cbuf[..cn])?;
            written = written
                .checked_add((kn + cn) as u64)
                .ok_or_else(|| anyhow::anyhow!("spill bucket byte length overflow"))?;
            cur = c;
            cnt = 1;
        }
    }
    let delta = if first { cur } else { cur - prev };
    let kn = encode_varint_u64(delta, &mut kbuf);
    let cn = encode_varint_u64(cnt, &mut cbuf);
    writer.write_all(&kbuf[..kn])?;
    writer.write_all(&cbuf[..cn])?;
    written = written
        .checked_add((kn + cn) as u64)
        .ok_or_else(|| anyhow::anyhow!("spill bucket byte length overflow"))?;
    Ok(written)
}

const PACKED_COUNT_BITS: u32 = 16;
const PACKED_COUNT_MASK: u64 = (1u64 << PACKED_COUNT_BITS) - 1;
const PACKED_COUNT_OVERFLOW: u64 = PACKED_COUNT_MASK;
const PACKED_INITIAL_SLOTS: usize = 64;
const SUB_BUCKET_BITS: u32 = 4;
const SUB_BUCKETS_MAX: usize = 1usize << SUB_BUCKET_BITS;
const SUB_SCATTER_CAP: usize = 256;

#[inline(always)]
fn mix_suffix(suffix: u64) -> usize {
    let h = (suffix ^ (suffix >> 23)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h ^ (h >> 32)) as usize
}

/// Radix-sort unique packed `(low_suffix << 16) | count` entries in ascending `low_suffix` order.
/// Because every `low_suffix` is distinct and occupies bytes `2..end_byte`, the entire 16-bit
/// count in bytes `0..2` is skipped completely.
fn radix_sort_packed_entries(entries: &mut [u64], scratch: &mut Vec<u64>, end_byte: usize) {
    let n = entries.len();
    if n <= 1 {
        return;
    }
    if n <= RADIX_SORT_THRESHOLD || end_byte <= 2 {
        entries.sort_unstable();
        return;
    }
    let limit = end_byte.min(8);
    let mut counts = [[0usize; 256]; 8];
    for &val in entries.iter() {
        for (p, hist) in counts.iter_mut().enumerate().take(limit).skip(2) {
            hist[((val >> (p * 8)) & 0xFF) as usize] += 1;
        }
    }

    scratch.resize(n, 0);
    let mut from_entries = true;
    for (p, hist) in counts.iter().enumerate().take(limit).skip(2) {
        if hist.iter().any(|&c| c == n) {
            continue;
        }
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for i in 0..256 {
            offsets[i] = sum;
            sum += hist[i];
        }
        let shift = p * 8;
        if from_entries {
            for &val in entries.iter() {
                let b = ((val >> shift) & 0xFF) as usize;
                scratch[offsets[b]] = val;
                offsets[b] += 1;
            }
        } else {
            for &val in scratch.iter() {
                let b = ((val >> shift) & 0xFF) as usize;
                entries[offsets[b]] = val;
                offsets[b] += 1;
            }
        }
        from_entries = !from_entries;
    }
    if !from_entries {
        entries.copy_from_slice(&scratch[..n]);
    }
}

/// L2-cache-resident open-addressing sub-table packing `(low_suffix: 48 bits | count: 16 bits)`
/// into a single `u64` slot (8 bytes/slot). Counts >= 65_535 spill into exact `u64` `overflow`.
struct PackedSubTable {
    slots: Vec<u64>,
    len: usize,
    grow_at: usize,
    overflow: HashMap<u64, u64>,
}

impl PackedSubTable {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            grow_at: 0,
            overflow: HashMap::new(),
        }
    }

    #[inline]
    fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn ram_bytes(&self) -> usize {
        self.slots
            .capacity()
            .saturating_mul(std::mem::size_of::<u64>())
            .saturating_add(self.overflow.capacity().saturating_mul(24))
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = if self.slots.is_empty() {
            PACKED_INITIAL_SLOTS
        } else {
            self.slots
                .len()
                .checked_mul(2)
                .expect("packed sub-table capacity overflow")
        };
        let mut new_slots = vec![0u64; new_cap];
        let mask = new_cap - 1;
        for &entry in &self.slots {
            if entry != 0 {
                let low_suffix = entry >> PACKED_COUNT_BITS;
                let mut idx = mix_suffix(low_suffix) & mask;
                while new_slots[idx] != 0 {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = entry;
            }
        }
        self.slots = new_slots;
        self.grow_at = (new_cap * 7) / 10;
    }

    #[inline]
    fn insert_low_suffix(&mut self, low_suffix: u64) {
        if self.len >= self.grow_at {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut idx = mix_suffix(low_suffix) & mask;
        let key_shifted = low_suffix << PACKED_COUNT_BITS;
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                self.slots[idx] = key_shifted | 1;
                self.len += 1;
                return;
            }
            if (slot & !PACKED_COUNT_MASK) == key_shifted {
                let cnt = slot & PACKED_COUNT_MASK;
                if cnt < PACKED_COUNT_OVERFLOW - 1 {
                    self.slots[idx] = slot + 1;
                } else if cnt == PACKED_COUNT_OVERFLOW - 1 {
                    self.slots[idx] = key_shifted | PACKED_COUNT_OVERFLOW;
                    self.overflow.insert(low_suffix, PACKED_COUNT_OVERFLOW);
                } else if let Some(v) = self.overflow.get_mut(&low_suffix) {
                    *v = v.saturating_add(1);
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn into_sorted_slots(
        mut self,
        scratch: &mut Vec<u64>,
        end_byte: usize,
    ) -> (Vec<u64>, HashMap<u64, u64>) {
        if self.len == 0 {
            return (Vec::new(), HashMap::new());
        }
        self.slots.retain(|&v| v != 0);
        radix_sort_packed_entries(&mut self.slots, scratch, end_byte);
        (self.slots, self.overflow)
    }

    #[allow(clippy::too_many_arguments)]
    fn drain_sorted_into_delta_varint(
        &mut self,
        sub_prefix: u64,
        end_byte: usize,
        scratch: &mut Vec<u64>,
        out: &mut Vec<u8>,
        prev: &mut u64,
        first: &mut bool,
    ) {
        if self.len == 0 {
            self.slots = Vec::new();
            self.grow_at = 0;
            self.overflow.clear();
            return;
        }
        let mut slots = std::mem::take(&mut self.slots);
        let overflow = std::mem::take(&mut self.overflow);
        self.len = 0;
        self.grow_at = 0;
        slots.retain(|&v| v != 0);
        radix_sort_packed_entries(&mut slots, scratch, end_byte);

        let mut kbuf = [0u8; 10];
        let mut cbuf = [0u8; 10];
        for &entry in &slots {
            let low_suffix = entry >> PACKED_COUNT_BITS;
            let kmer = sub_prefix | low_suffix;
            let raw_cnt = entry & PACKED_COUNT_MASK;
            let count = if raw_cnt == PACKED_COUNT_OVERFLOW {
                overflow[&low_suffix]
            } else {
                raw_cnt
            };
            let delta = if *first {
                *first = false;
                kmer
            } else {
                kmer - *prev
            };
            *prev = kmer;
            let kn = encode_varint_u64(delta, &mut kbuf);
            let cn = encode_varint_u64(count, &mut cbuf);
            out.extend_from_slice(&kbuf[..kn]);
            out.extend_from_slice(&cbuf[..cn]);
        }
    }
}

/// Per-bucket micro-partitioned hash table (16 L2-resident sub-tables when `bucket_shift >= 4`).
/// Sub-tables are ordered by the top 4 bits of `suffix`, so spilling or finalizing streams
/// sorted sub-tables sequentially without cross-sub-table merging.
struct PackedBucketTable {
    subs: Vec<PackedSubTable>,
    sub_shift: u32,
    low_suffix_mask: u64,
    end_byte: usize,
}

impl PackedBucketTable {
    fn new(bucket_shift: u32) -> Self {
        let (n_subs, sub_shift) = if bucket_shift >= SUB_BUCKET_BITS {
            (SUB_BUCKETS_MAX, bucket_shift - SUB_BUCKET_BITS)
        } else {
            (1, bucket_shift)
        };
        let low_suffix_mask = if sub_shift >= 64 {
            u64::MAX
        } else {
            (1u64 << sub_shift) - 1
        };
        let end_byte = ((sub_shift + PACKED_COUNT_BITS) as usize)
            .div_ceil(8)
            .clamp(3, 8);
        Self {
            subs: (0..n_subs).map(|_| PackedSubTable::new()).collect(),
            sub_shift,
            low_suffix_mask,
            end_byte,
        }
    }

    fn total_len(&self) -> usize {
        self.subs.iter().map(|s| s.len).sum()
    }

    #[cfg(test)]
    fn total_slots(&self) -> usize {
        self.subs.iter().map(PackedSubTable::slot_count).sum()
    }

    #[cfg(test)]
    fn insert_suffix(&mut self, suffix: u64) {
        if self.subs.len() == 1 {
            self.subs[0].insert_low_suffix(suffix);
        } else {
            let sub = (suffix >> self.sub_shift) as usize;
            self.subs[sub].insert_low_suffix(suffix & self.low_suffix_mask);
        }
    }

    /// Scatter one bucket's raw codes through bounded L1-hot sub-buffers (`SUB_SCATTER_CAP`
    /// entries = 32 KiB fixed per worker), flushing each sub-buffer into its L2-resident
    /// sub-table as soon as it fills so even extreme single-bucket skew uses O(1) scratch RAM.
    fn insert_batch_from_workers(
        &mut self,
        worker_raws: &[Vec<Vec<u64>>],
        bucket_id: usize,
        suffix_mask: u64,
        sub_bufs: &mut [Vec<u64>; SUB_BUCKETS_MAX],
    ) -> (usize, usize, usize) {
        if self.subs.len() == 1 {
            let sub = &mut self.subs[0];
            for w in worker_raws {
                for &code in &w[bucket_id] {
                    sub.insert_low_suffix(code & suffix_mask);
                }
            }
            return (sub.len, sub.slot_count(), sub.ram_bytes());
        }
        for buf in sub_bufs.iter_mut() {
            buf.clear();
        }
        let sub_shift = self.sub_shift;
        let low_mask = self.low_suffix_mask;
        for w in worker_raws {
            for &code in &w[bucket_id] {
                let suffix = code & suffix_mask;
                let sub_idx = (suffix >> sub_shift) as usize;
                let buf = &mut sub_bufs[sub_idx];
                buf.push(suffix & low_mask);
                if buf.len() == SUB_SCATTER_CAP {
                    let sub_table = &mut self.subs[sub_idx];
                    for &low_suffix in buf.iter() {
                        sub_table.insert_low_suffix(low_suffix);
                    }
                    buf.clear();
                }
            }
        }
        let mut total_len = 0usize;
        let mut total_slots = 0usize;
        let mut total_bytes = 0usize;
        for (sub_table, buf) in self.subs.iter_mut().zip(sub_bufs.iter_mut()) {
            for &low_suffix in buf.iter() {
                sub_table.insert_low_suffix(low_suffix);
            }
            buf.clear();
            total_len += sub_table.len;
            total_slots += sub_table.slot_count();
            total_bytes += sub_table.ram_bytes();
        }
        (total_len, total_slots, total_bytes)
    }

    /// Compact, sort, delta-varint encode, and immediately release slot RAM for spill.
    fn drain_into_delta_varint(&mut self, bucket_prefix: u64, scratch: &mut Vec<u64>) -> Vec<u8> {
        let total_entries = self.total_len();
        if total_entries == 0 {
            for sub in &mut self.subs {
                sub.slots = Vec::new();
                sub.grow_at = 0;
                sub.overflow.clear();
            }
            return Vec::new();
        }
        let mut out = Vec::with_capacity(total_entries.saturating_mul(3) + 16);
        let mut prev = 0u64;
        let mut first = true;
        for (sub_idx, sub) in self.subs.iter_mut().enumerate() {
            let sub_prefix = bucket_prefix | ((sub_idx as u64) << self.sub_shift);
            sub.drain_sorted_into_delta_varint(
                sub_prefix,
                self.end_byte,
                scratch,
                &mut out,
                &mut prev,
                &mut first,
            );
        }
        out
    }
}

enum MemBucket {
    Pairs(Vec<(u64, u64)>),
    Packed {
        table: PackedBucketTable,
        bucket_prefix: u64,
    },
}

impl Default for MemBucket {
    fn default() -> Self {
        Self::Pairs(Vec::new())
    }
}

enum SortedMemIter {
    Pairs(std::vec::IntoIter<(u64, u64)>),
    Packed {
        subs: Vec<PackedSubTable>,
        sub_idx: usize,
        cur_slots: std::vec::IntoIter<u64>,
        cur_overflow: HashMap<u64, u64>,
        cur_prefix: u64,
        bucket_prefix: u64,
        sub_shift: u32,
        end_byte: usize,
        scratch: Vec<u64>,
    },
}

impl Iterator for SortedMemIter {
    type Item = (u64, u64);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Pairs(iter) => iter.next(),
            Self::Packed {
                subs,
                sub_idx,
                cur_slots,
                cur_overflow,
                cur_prefix,
                bucket_prefix,
                sub_shift,
                end_byte,
                scratch,
            } => loop {
                if let Some(entry) = cur_slots.next() {
                    let low_suffix = entry >> PACKED_COUNT_BITS;
                    let raw_cnt = entry & PACKED_COUNT_MASK;
                    let count = if raw_cnt == PACKED_COUNT_OVERFLOW {
                        cur_overflow[&low_suffix]
                    } else {
                        raw_cnt
                    };
                    return Some((*cur_prefix | low_suffix, count));
                }
                while *sub_idx < subs.len() && subs[*sub_idx].len == 0 {
                    *sub_idx += 1;
                }
                if *sub_idx >= subs.len() {
                    return None;
                }
                let idx = *sub_idx;
                *sub_idx += 1;
                let sub = std::mem::replace(&mut subs[idx], PackedSubTable::new());
                let (slots, overflow) = sub.into_sorted_slots(scratch, *end_byte);
                *cur_prefix = *bucket_prefix | ((idx as u64) << *sub_shift);
                *cur_slots = slots.into_iter();
                *cur_overflow = overflow;
            },
        }
    }
}

fn radix_sort_u64(codes: &mut [u64], scratch: &mut Vec<u64>, varying_bytes: usize) {
    let n = codes.len();
    if n <= 1 {
        return;
    }
    if n <= RADIX_SORT_THRESHOLD || varying_bytes == 0 {
        codes.sort_unstable();
        return;
    }
    let n_passes = varying_bytes.min(8);
    let mut counts = [[0usize; 256]; 8];
    for &val in codes.iter() {
        for (p, hist) in counts.iter_mut().take(n_passes).enumerate() {
            hist[((val >> (p * 8)) & 0xFF) as usize] += 1;
        }
    }

    scratch.resize(n, 0);
    let mut from_codes = true;
    for (p, hist) in counts.iter().take(n_passes).enumerate() {
        if hist.iter().any(|&c| c == n) {
            continue;
        }
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for i in 0..256 {
            offsets[i] = sum;
            sum += hist[i];
        }
        let shift = p * 8;
        if from_codes {
            for &val in codes.iter() {
                let b = ((val >> shift) & 0xFF) as usize;
                scratch[offsets[b]] = val;
                offsets[b] += 1;
            }
        } else {
            for &val in scratch.iter() {
                let b = ((val >> shift) & 0xFF) as usize;
                codes[offsets[b]] = val;
                offsets[b] += 1;
            }
        }
        from_codes = !from_codes;
    }
    if !from_codes {
        codes.copy_from_slice(&scratch[..n]);
    }
}

struct TempRunDirGuard {
    path: PathBuf,
}

impl TempRunDirGuard {
    fn create_under(parent_tmp_dir: &Path) -> Result<Self> {
        fs::create_dir_all(parent_tmp_dir).with_context(|| {
            format!(
                "failed to create tmp parent dir: {}",
                parent_tmp_dir.display()
            )
        })?;
        let pid = std::process::id();
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..1024 {
            let seq = TEMP_RUN_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
            let candidate = parent_tmp_dir.join(format!(".jx_kmer_run_{pid}_{stamp}_{seq}"));
            match fs::create_dir(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "failed to create isolated kmer count tmp dir: {}",
                            candidate.display()
                        )
                    })
                }
            }
        }
        bail!(
            "failed to allocate unique kmer count tmp subdir under {}",
            parent_tmp_dir.display()
        )
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempRunDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct SharedMemBuckets {
    buckets: Vec<Vec<(u64, u64)>>,
    total_entries: usize,
    spilled: bool,
}

#[derive(Clone, Copy, Debug)]
struct SpillSlice {
    file_idx: usize,
    offset: u64,
    byte_len: u64,
}

struct SpillIndex {
    files: Vec<PathBuf>,
    bucket_slices: Vec<Vec<SpillSlice>>,
}

const MAX_OPEN_SPILL_FILES: usize = 64;
const RESERVED_PROCESS_FDS: usize = 32;
const BUCKET_READ_BUF_BUDGET: usize = 4 * 1024 * 1024;

fn effective_spill_fd_cap() -> usize {
    #[cfg(unix)]
    {
        let mut rl = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut rl) };
        if rc == 0 {
            let soft = usize::try_from(rl.rlim_cur).unwrap_or(usize::MAX);
            return soft
                .saturating_sub(RESERVED_PROCESS_FDS)
                .clamp(4, MAX_OPEN_SPILL_FILES);
        }
    }
    MAX_OPEN_SPILL_FILES
}

/// Packs all buckets of a spill flush into a single sequential file (`spill_XXXXXX.bin`)
/// with an in-memory per-bucket `(offset, len)` index, avoiding thousands of small-file
/// metadata RPCs on NAS/SMB filesystems.
struct SpillStore {
    dir: PathBuf,
    next_file_id: AtomicUsize,
    spilled_bytes: AtomicU64,
    writer_buf_bytes: usize,
    index: Mutex<SpillIndex>,
}

impl SpillStore {
    #[cfg(test)]
    fn new(dir: &Path, n_buckets: usize) -> Self {
        Self::with_writer_buf_bytes(dir, n_buckets, 4 << 20)
    }

    fn with_writer_buf_bytes(dir: &Path, n_buckets: usize, writer_buf_bytes: usize) -> Self {
        Self {
            dir: dir.to_path_buf(),
            next_file_id: AtomicUsize::new(0),
            spilled_bytes: AtomicU64::new(0),
            writer_buf_bytes: writer_buf_bytes.clamp(64 << 10, 4 << 20),
            index: Mutex::new(SpillIndex {
                files: Vec::new(),
                bucket_slices: vec![Vec::new(); n_buckets],
            }),
        }
    }

    fn commit_spill_file(
        &self,
        spill_path: PathBuf,
        mut writer: BufWriter<File>,
        cursor: u64,
        local_slices: Vec<(usize, u64, u64)>,
    ) -> Result<()> {
        writer
            .flush()
            .with_context(|| format!("failed to flush spill file: {}", spill_path.display()))?;
        drop(writer);
        self.spilled_bytes
            .fetch_add(cursor, AtomicOrdering::Relaxed);

        let mut idx = self.index.lock().unwrap();
        let file_idx = idx.files.len();
        idx.files.push(spill_path);
        for (b, offset, byte_len) in local_slices {
            idx.bucket_slices[b].push(SpillSlice {
                file_idx,
                offset,
                byte_len,
            });
        }
        Ok(())
    }

    /// Sort raw bucket codes in-place (optionally in parallel) and stream collapsed
    /// delta-varint records directly to disk without allocating intermediate pair Vecs.
    fn write_raw_buckets_spill_streaming(
        &self,
        raw_buckets: &mut [Vec<u64>],
        varying_bytes: usize,
        max_bucket_cap: usize,
        parallel_sort: bool,
    ) -> Result<()> {
        if parallel_sort {
            raw_buckets
                .par_iter_mut()
                .for_each_init(Vec::<u64>::new, |scratch, codes| {
                    radix_sort_u64(codes, scratch, varying_bytes);
                });
        } else {
            let mut scratch = Vec::<u64>::new();
            for codes in raw_buckets.iter_mut() {
                radix_sort_u64(codes, &mut scratch, varying_bytes);
            }
        }

        let mut writer_opt: Option<(PathBuf, BufWriter<File>)> = None;
        let mut cursor = 0u64;
        let mut local_slices = Vec::<(usize, u64, u64)>::new();

        for (b, codes) in raw_buckets.iter_mut().enumerate() {
            if codes.is_empty() {
                continue;
            }
            let (_, writer) = match writer_opt.as_mut() {
                Some(pair) => pair,
                None => {
                    let file_id = self.next_file_id.fetch_add(1, AtomicOrdering::SeqCst);
                    let spill_path = self.dir.join(format!("spill_{file_id:06}.bin"));
                    let file = File::create(&spill_path).with_context(|| {
                        format!("failed to create spill file: {}", spill_path.display())
                    })?;
                    writer_opt.insert((
                        spill_path,
                        BufWriter::with_capacity(self.writer_buf_bytes, file),
                    ))
                }
            };
            let offset = cursor;
            let byte_len = write_delta_varint_sorted_codes(writer, codes)?;
            codes.clear();
            if codes.capacity() > max_bucket_cap {
                codes.shrink_to(max_bucket_cap);
            }
            cursor = cursor
                .checked_add(byte_len)
                .ok_or_else(|| anyhow::anyhow!("spill file offset overflow"))?;
            local_slices.push((b, offset, byte_len));
        }

        let Some((spill_path, writer)) = writer_opt else {
            return Ok(());
        };
        self.commit_spill_file(spill_path, writer, cursor, local_slices)
    }

    fn write_buckets_spill(&self, buckets: &[Vec<(u64, u64)>]) -> Result<()> {
        let mut writer_opt: Option<(PathBuf, BufWriter<File>)> = None;
        let mut cursor = 0u64;
        let mut local_slices = Vec::<(usize, u64, u64)>::new();

        for (b, entries) in buckets.iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let (_, writer) = match writer_opt.as_mut() {
                Some(pair) => pair,
                None => {
                    let file_id = self.next_file_id.fetch_add(1, AtomicOrdering::SeqCst);
                    let spill_path = self.dir.join(format!("spill_{file_id:06}.bin"));
                    let file = File::create(&spill_path).with_context(|| {
                        format!("failed to create spill file: {}", spill_path.display())
                    })?;
                    writer_opt.insert((
                        spill_path,
                        BufWriter::with_capacity(self.writer_buf_bytes, file),
                    ))
                }
            };
            let offset = cursor;
            let byte_len = write_delta_varint_pairs(writer, entries)?;
            cursor = cursor
                .checked_add(byte_len)
                .ok_or_else(|| anyhow::anyhow!("spill file offset overflow"))?;
            local_slices.push((b, offset, byte_len));
        }

        let Some((spill_path, writer)) = writer_opt else {
            return Ok(());
        };
        self.commit_spill_file(spill_path, writer, cursor, local_slices)
    }

    #[cfg(test)]
    fn write_preencoded_buckets_spill(&self, encoded_buckets: &[Vec<u8>]) -> Result<()> {
        let mut stream = SpillStreamWriter::new(self);
        for (b, bytes) in encoded_buckets.iter().enumerate() {
            stream.write_bucket(b, bytes)?;
        }
        stream.finish()
    }

    fn begin_streaming_spill(&self) -> SpillStreamWriter<'_> {
        SpillStreamWriter::new(self)
    }

    fn into_reader_with_fd_cap(self, max_open_files: usize) -> Result<(SpillReader, u64)> {
        let spilled_bytes = self.spilled_bytes.into_inner();
        let index = self.index.into_inner().unwrap();
        let cap = max_open_files.max(1);
        let direct_files = if index.files.len() <= cap {
            let mut opened = Vec::with_capacity(index.files.len());
            for path in &index.files {
                let file = File::open(path)
                    .with_context(|| format!("failed to open spill file: {}", path.display()))?;
                opened.push(Arc::new(file));
            }
            Some(opened)
        } else {
            None
        };
        Ok((
            SpillReader {
                direct_files,
                fd_cache: Mutex::new(Vec::with_capacity(cap)),
                fd_cv: Condvar::new(),
                max_open_files: cap,
                paths: index.files,
                bucket_slices: index.bucket_slices,
            },
            spilled_bytes,
        ))
    }

    fn into_reader(self) -> Result<(SpillReader, u64)> {
        self.into_reader_with_fd_cap(effective_spill_fd_cap())
    }
}

struct SpillStreamWriter<'a> {
    store: &'a SpillStore,
    writer_opt: Option<(PathBuf, BufWriter<File>)>,
    cursor: u64,
    local_slices: Vec<(usize, u64, u64)>,
}

impl<'a> SpillStreamWriter<'a> {
    fn new(store: &'a SpillStore) -> Self {
        Self {
            store,
            writer_opt: None,
            cursor: 0,
            local_slices: Vec::new(),
        }
    }

    fn write_bucket(&mut self, bucket_id: usize, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let (_, writer) = match self.writer_opt.as_mut() {
            Some(pair) => pair,
            None => {
                let file_id = self.store.next_file_id.fetch_add(1, AtomicOrdering::SeqCst);
                let spill_path = self.store.dir.join(format!("spill_{file_id:06}.bin"));
                let file = File::create(&spill_path).with_context(|| {
                    format!("failed to create spill file: {}", spill_path.display())
                })?;
                self.writer_opt.insert((
                    spill_path,
                    BufWriter::with_capacity(self.store.writer_buf_bytes, file),
                ))
            }
        };
        let offset = self.cursor;
        let byte_len = bytes.len() as u64;
        writer.write_all(bytes)?;
        self.cursor = self
            .cursor
            .checked_add(byte_len)
            .ok_or_else(|| anyhow::anyhow!("spill file offset overflow"))?;
        self.local_slices.push((bucket_id, offset, byte_len));
        Ok(())
    }

    fn finish(self) -> Result<()> {
        let Some((spill_path, writer)) = self.writer_opt else {
            return Ok(());
        };
        self.store
            .commit_spill_file(spill_path, writer, self.cursor, self.local_slices)
    }
}

struct SpillReader {
    direct_files: Option<Vec<Arc<File>>>,
    fd_cache: Mutex<Vec<(usize, Arc<File>)>>,
    fd_cv: Condvar,
    max_open_files: usize,
    paths: Vec<PathBuf>,
    bucket_slices: Vec<Vec<SpillSlice>>,
}

impl SpillReader {
    fn read_exact_at(&self, file_idx: usize, offset: u64, buf: &mut [u8]) -> Result<()> {
        if let Some(direct) = &self.direct_files {
            return read_file_exact_at(&direct[file_idx], buf, offset).map_err(|err| {
                anyhow::anyhow!(
                    "failed to read spill file {} at offset {}: {err}",
                    self.paths[file_idx].display(),
                    offset
                )
            });
        }

        let file = {
            let mut cache = self.fd_cache.lock().unwrap();
            loop {
                if let Some(pos) = cache.iter().position(|(idx, _)| *idx == file_idx) {
                    let entry = cache.remove(pos);
                    let handle = Arc::clone(&entry.1);
                    cache.push(entry);
                    break handle;
                }
                if cache.len() < self.max_open_files {
                    let path = &self.paths[file_idx];
                    let opened = Arc::new(File::open(path).with_context(|| {
                        format!("failed to open spill file: {}", path.display())
                    })?);
                    cache.push((file_idx, Arc::clone(&opened)));
                    break opened;
                }
                if let Some(evict_pos) = cache.iter().position(|(_, f)| Arc::strong_count(f) == 1) {
                    // Dropping the sole Arc closes the OS FD before opening the replacement.
                    cache.remove(evict_pos);
                    let path = &self.paths[file_idx];
                    match File::open(path) {
                        Ok(f) => {
                            let opened = Arc::new(f);
                            cache.push((file_idx, Arc::clone(&opened)));
                            break opened;
                        }
                        Err(err) => {
                            self.fd_cv.notify_one();
                            return Err(err).with_context(|| {
                                format!("failed to open spill file: {}", path.display())
                            });
                        }
                    }
                }
                cache = self.fd_cv.wait(cache).unwrap();
            }
        };

        let read_res = read_file_exact_at(&file, buf, offset).map_err(|err| {
            anyhow::anyhow!(
                "failed to read spill file {} at offset {}: {err}",
                self.paths[file_idx].display(),
                offset
            )
        });
        // Release our Arc reference before waking a waiter so strong_count can return to 1.
        drop(file);
        let _guard = self.fd_cache.lock().unwrap();
        self.fd_cv.notify_one();
        drop(_guard);
        read_res
    }
}

struct SpillSliceReader<'a> {
    reader: &'a SpillReader,
    file_idx: usize,
    next_offset: u64,
    end_offset: u64,
    buf: Vec<u8>,
    pos: usize,
    cap: usize,
    prev_kmer: u64,
    has_prev: bool,
}

impl<'a> SpillSliceReader<'a> {
    fn new(reader: &'a SpillReader, slice: SpillSlice, max_buf_bytes: usize) -> Result<Self> {
        let end_offset = slice
            .offset
            .checked_add(slice.byte_len)
            .ok_or_else(|| anyhow::anyhow!("spill slice offset overflow"))?;
        let buf_len = max_buf_bytes
            .min(slice.byte_len as usize)
            .max(MAX_VARINT_REC_BYTES);
        Ok(Self {
            reader,
            file_idx: slice.file_idx,
            next_offset: slice.offset,
            end_offset,
            buf: vec![0u8; buf_len],
            pos: 0,
            cap: 0,
            prev_kmer: 0,
            has_prev: false,
        })
    }

    fn refill_if_needed(&mut self) -> Result<()> {
        let avail = self.cap - self.pos;
        if avail >= MAX_VARINT_REC_BYTES || self.next_offset >= self.end_offset {
            return Ok(());
        }
        if avail > 0 && self.pos > 0 {
            self.buf.copy_within(self.pos..self.cap, 0);
        }
        let remaining = usize::try_from(self.end_offset - self.next_offset).unwrap_or(usize::MAX);
        let to_read = remaining.min(self.buf.len() - avail);
        self.reader.read_exact_at(
            self.file_idx,
            self.next_offset,
            &mut self.buf[avail..avail + to_read],
        )?;
        self.next_offset += to_read as u64;
        self.pos = 0;
        self.cap = avail + to_read;
        Ok(())
    }

    fn read_next(&mut self) -> Result<Option<(u64, u64)>> {
        self.refill_if_needed()?;
        if self.pos == self.cap {
            return Ok(None);
        }
        let delta = decode_varint_u64(&self.buf[..self.cap], &mut self.pos)?;
        let count = decode_varint_u64(&self.buf[..self.cap], &mut self.pos)?;
        let kmer = if self.has_prev {
            if delta == 0 {
                bail!(
                    "corrupted spill slice in {}: duplicate k-mer delta=0",
                    self.reader.paths[self.file_idx].display()
                );
            }
            self.prev_kmer
                .checked_add(delta)
                .ok_or_else(|| anyhow::anyhow!("corrupted spill slice: k-mer delta overflow"))?
        } else {
            self.has_prev = true;
            delta
        };
        self.prev_kmer = kmer;
        Ok(Some((kmer, count)))
    }
}

/// Progress callback `(stage, item_idx, done, total)`:
/// - `stage == 1`: `item_idx` is the 0-based input file index; `done`/`total` are raw disk bytes.
/// - `stage == 2`: `item_idx == 0`; `done`/`total` are completed/total `.jxk` buckets.
pub type KmerCountProgressFn =
    Arc<dyn Fn(usize, usize, u64, u64) -> Result<()> + Send + Sync + 'static>;

#[derive(Clone)]
pub struct KmerCountArgs {
    pub input_files: Vec<String>,
    pub output_prefix: String,
    pub tmp_dir: String,
    pub kmer_len: u32,
    pub threads: usize,
    pub max_ram_gb: u32,
    pub max_ram_bytes: Option<u64>,
    pub cutoff_min: u64,
    pub cutoff_max: u64,
    pub counter_max: u64,
    pub canonical: bool,
    pub input_type: String,
    pub min_qual: u8,
    pub progress_callback: Option<KmerCountProgressFn>,
    pub cancel: Option<Arc<AtomicBool>>,
}

#[derive(Clone, Debug, Default)]
pub struct KmerCountStatsResult {
    pub output_path: PathBuf,
    pub stage1_time_s: f64,
    pub stage2_time_s: f64,
    pub n_sequences: u64,
    pub tmp_size_stage1: u64,
    pub n_total_kmers: u64,
    pub n_unique_kmers: u64,
    pub n_below_cutoff_min: u64,
    pub n_above_cutoff_max: u64,
    pub max_disk_usage: u64,
}

#[pyfunction(
    name = "kmer_count_run",
    signature = (
        input_files,
        output_prefix,
        tmp_dir = ".",
        kmer_len = 31,
        threads = 0,
        max_ram_gb = 8,
        cutoff_min = 2,
        cutoff_max = 1_000_000_000,
        counter_max = 65_535,
        canonical = true,
        input_type = "auto",
        min_qual = 0,
        progress_callback = None,
        max_ram_bytes = None
    )
)]
#[allow(clippy::too_many_arguments)]
pub fn kmer_count_run_py(
    py: Python<'_>,
    input_files: Vec<String>,
    output_prefix: &str,
    tmp_dir: &str,
    kmer_len: u32,
    threads: usize,
    max_ram_gb: u32,
    cutoff_min: u64,
    cutoff_max: u64,
    counter_max: u64,
    canonical: bool,
    input_type: &str,
    min_qual: u8,
    progress_callback: Option<Py<PyAny>>,
    max_ram_bytes: Option<u64>,
) -> PyResult<Py<PyDict>> {
    enum WorkerMsg {
        Progress(usize, usize, u64, u64),
        Finished(Result<KmerCountStatsResult>),
    }

    let cancelled = Arc::new(AtomicBool::new(false));
    let (tx, mut rx) = mpsc::channel::<WorkerMsg>();
    let progress_cb: Option<KmerCountProgressFn> = if progress_callback.is_some() {
        let cb_tx = tx.clone();
        let cb_cancelled = Arc::clone(&cancelled);
        Some(Arc::new(
            move |stage: usize, item_idx: usize, done: u64, total: u64| -> Result<()> {
                if cb_cancelled.load(AtomicOrdering::Relaxed) {
                    bail!("interrupted");
                }
                let _ = cb_tx.send(WorkerMsg::Progress(stage, item_idx, done, total));
                Ok(())
            },
        ) as KmerCountProgressFn)
    } else {
        None
    };

    let args = KmerCountArgs {
        input_files,
        output_prefix: output_prefix.to_string(),
        tmp_dir: tmp_dir.to_string(),
        kmer_len,
        threads,
        max_ram_gb,
        max_ram_bytes,
        cutoff_min,
        cutoff_max,
        counter_max,
        canonical,
        input_type: input_type.to_string(),
        min_qual,
        progress_callback: progress_cb,
        cancel: Some(Arc::clone(&cancelled)),
    };

    // Run Rust counting on a worker thread so the Python main thread stays free to call
    // `py.check_signals()` every 25 ms (CPython delivers SIGINT only on the main thread).
    let worker = std::thread::spawn(move || {
        let res = run_kmer_count_checked(args);
        let _ = tx.send(WorkerMsg::Finished(res));
    });

    let dispatch_progress =
        |py: Python<'_>, stage: usize, item_idx: usize, done: u64, total: u64| -> PyResult<()> {
            if let Some(cb) = progress_callback.as_ref() {
                cb.call1(py, (stage, item_idx, done, total))?;
            }
            Ok(())
        };

    let finish_with_error =
        |py: Python<'_>, err: PyErr, worker: std::thread::JoinHandle<()>| -> PyResult<Py<PyDict>> {
            cancelled.store(true, AtomicOrdering::Relaxed);
            py.detach(|| {
                let _ = worker.join();
            });
            Err(err)
        };

    let build_result_dict = |py: Python<'_>, stats: KmerCountStatsResult| -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        out.set_item("jxk", stats.output_path.to_string_lossy().as_ref())?;
        out.set_item("stage1_time_s", stats.stage1_time_s)?;
        out.set_item("stage2_time_s", stats.stage2_time_s)?;
        out.set_item("n_sequences", stats.n_sequences)?;
        out.set_item("tmp_size_stage1", stats.tmp_size_stage1)?;
        out.set_item("n_total_kmers", stats.n_total_kmers)?;
        out.set_item("n_unique_kmers", stats.n_unique_kmers)?;
        out.set_item("n_below_cutoff_min", stats.n_below_cutoff_min)?;
        out.set_item("n_above_cutoff_max", stats.n_above_cutoff_max)?;
        out.set_item("max_disk_usage", stats.max_disk_usage)?;
        Ok(out.unbind())
    };

    loop {
        let rx_ref = &mut rx;
        let msg = py.detach(move || rx_ref.recv_timeout(Duration::from_millis(25)));

        if let Err(sig_err) = py.check_signals() {
            return finish_with_error(py, sig_err, worker);
        }

        match msg {
            Ok(WorkerMsg::Progress(stage, item_idx, done, total)) => {
                if let Err(cb_err) = dispatch_progress(py, stage, item_idx, done, total) {
                    return finish_with_error(py, cb_err, worker);
                }
                loop {
                    match rx.try_recv() {
                        Ok(WorkerMsg::Progress(s, i, d, t)) => {
                            if let Err(sig_err) = py.check_signals() {
                                return finish_with_error(py, sig_err, worker);
                            }
                            if let Err(cb_err) = dispatch_progress(py, s, i, d, t) {
                                return finish_with_error(py, cb_err, worker);
                            }
                        }
                        Ok(WorkerMsg::Finished(run_res)) => {
                            py.detach(|| {
                                let _ = worker.join();
                            });
                            if let Err(sig_err) = py.check_signals() {
                                return Err(sig_err);
                            }
                            if cancelled.load(AtomicOrdering::Relaxed) {
                                return Err(PyKeyboardInterrupt::new_err("interrupted by user"));
                            }
                            let stats =
                                run_res.map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
                            return build_result_dict(py, stats);
                        }
                        Err(_) => break,
                    }
                }
            }
            Ok(WorkerMsg::Finished(run_res)) => {
                py.detach(|| {
                    let _ = worker.join();
                });
                if let Err(sig_err) = py.check_signals() {
                    return Err(sig_err);
                }
                if cancelled.load(AtomicOrdering::Relaxed) {
                    return Err(PyKeyboardInterrupt::new_err("interrupted by user"));
                }
                let stats = run_res.map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
                return build_result_dict(py, stats);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return finish_with_error(
                    py,
                    PyRuntimeError::new_err("kmer count worker thread terminated unexpectedly"),
                    worker,
                );
            }
        }
    }
}

pub fn run_kmer_count_checked(args: KmerCountArgs) -> Result<KmerCountStatsResult> {
    if args.input_files.is_empty() {
        bail!("input_files cannot be empty");
    }
    if args.output_prefix.trim().is_empty() {
        bail!("output_prefix cannot be empty");
    }
    if args.kmer_len == 0 {
        bail!("kmer_len must be > 0");
    }
    if args.kmer_len > 31 {
        bail!(
            "JanusX pure-Rust kmer counter supports k <= 31 (got {}); for large k (e.g. k >= 63), consider KFC (https://github.com/lrobidou/KFC)",
            args.kmer_len
        );
    }
    const KMER_MIN_RAM_BYTES: u64 = 64 * 1024 * 1024;
    if let Some(bytes) = args.max_ram_bytes {
        if bytes < KMER_MIN_RAM_BYTES {
            bail!(
                "kmer memory budget ({:.1} MiB) is below the minimum required 64.0 MiB",
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
    } else if args.max_ram_gb == 0 {
        bail!("max_ram_gb must be > 0");
    }
    if args.cutoff_min == 0 {
        bail!("cutoff_min must be >= 1");
    }
    if args.cutoff_max < args.cutoff_min {
        bail!(
            "cutoff_max ({}) must be >= cutoff_min ({})",
            args.cutoff_max,
            args.cutoff_min
        );
    }
    if args.counter_max == 0 || args.counter_max > u16::MAX as u64 {
        bail!(
            "counter_max must be within 1..={} (got {})",
            u16::MAX,
            args.counter_max
        );
    }
    if args.min_qual > 93 {
        bail!(
            "min_qual must be within 0..=93 (Phred+33, got {})",
            args.min_qual
        );
    }

    let threads = if args.threads == 0 {
        std::thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(1)
            .max(1)
    } else {
        args.threads.max(1)
    };
    let bucket_bits = JXK_DEFAULT_BUCKET_BITS;
    let n_buckets = 1usize << bucket_bits;
    let output_path = resolve_jxk_path(&args.output_prefix);
    let parent_tmp_dir = PathBuf::from(&args.tmp_dir);
    let run_tmp_guard = TempRunDirGuard::create_under(&parent_tmp_dir)?;
    let run_tmp_dir = run_tmp_guard.path();

    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .context("failed to build kmer count thread pool")?;

    // Split RAM budget proportionally across active workers, hash tables, I/O buffers,
    // and async spill queues (accounting for Vec capacity growth overhead).
    let total_ram_bytes = if let Some(bytes) = args.max_ram_bytes {
        (bytes as usize).max(KMER_MIN_RAM_BYTES as usize)
    } else {
        (args.max_ram_gb as usize)
            .saturating_mul(1024 * 1024 * 1024)
            .max(256 * 1024 * 1024)
    };
    let pipelined_budget =
        plan_pipelined_budget(total_ram_bytes, threads, args.input_files.len(), n_buckets);
    let active_workers = threads.min(args.input_files.len().max(1)).max(1);
    let worker_budget_bytes = (total_ram_bytes / 4 / active_workers).max(1024 * 1024);
    let flush_raw_codes_limit = (worker_budget_bytes / std::mem::size_of::<u64>()).max(65_536);
    let global_mem_entries_limit =
        (total_ram_bytes / 4 / std::mem::size_of::<(u64, u64)>()).max(65_536);

    let spill_store = SpillStore::with_writer_buf_bytes(
        run_tmp_dir,
        n_buckets,
        pipelined_budget.spill_writer_buf_bytes,
    );
    let n_sequences = AtomicU64::new(0);
    let file_totals: Vec<u64> = args
        .input_files
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .collect();
    let file_bytes: Vec<Arc<AtomicU64>> = (0..args.input_files.len())
        .map(|_| Arc::new(AtomicU64::new(0)))
        .collect();
    let stage1_cancel = args
        .cancel
        .clone()
        .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let mut stage1_reporter = Stage1ProgressReporter::start(
        args.progress_callback.as_ref(),
        &file_bytes,
        &file_totals,
        Arc::clone(&stage1_cancel),
    )?;
    let t1 = Instant::now();

    // Stage 1: parse FASTA/FASTQ files -> partition into bucketed sorted+aggregated runs.
    // When fewer files than threads (e.g. 1 genome or 2 paired-end/genome files on 16 cores),
    // run a 3-stage async pipeline (concurrent readers -> all-core Rayon extract/sort -> async spill writer)
    // so decompression, extraction/sorting, and disk I/O overlap across all cores.
    let stage1_res: Result<Vec<MemBucket>> = if args.input_files.len() >= threads
        && args.input_files.len() > 1
    {
        let shared = Mutex::new(SharedMemBuckets {
            buckets: vec![Vec::new(); n_buckets],
            total_entries: 0,
            spilled: false,
        });
        pool.install(|| {
            args.input_files
                .par_iter()
                .enumerate()
                .try_for_each(|(file_idx, path)| -> Result<()> {
                    if stage1_cancel.load(AtomicOrdering::Relaxed) {
                        return Ok(());
                    }
                    let maybe_mem = count_file_into_buckets(
                        Path::new(path),
                        &args.input_type,
                        args.kmer_len,
                        args.canonical,
                        args.min_qual,
                        bucket_bits,
                        flush_raw_codes_limit,
                        false,
                        &spill_store,
                        &n_sequences,
                        Some(Arc::clone(&file_bytes[file_idx])),
                        &stage1_cancel,
                    )?;
                    if !stage1_cancel.load(AtomicOrdering::Relaxed) {
                        file_bytes[file_idx].store(file_totals[file_idx], AtomicOrdering::Relaxed);
                    }
                    let Some(local_buckets) = maybe_mem else {
                        // Worker already spilled this file to disk; mark global state as spilled
                        // and flush any buffered in-memory entries to keep peak RAM bounded.
                        let to_spill = {
                            let mut guard = shared.lock().unwrap();
                            guard.spilled = true;
                            if guard.total_entries > 0 {
                                guard.total_entries = 0;
                                Some(std::mem::replace(
                                    &mut guard.buckets,
                                    vec![Vec::new(); n_buckets],
                                ))
                            } else {
                                None
                            }
                        };
                        if let Some(mut prev_buckets) = to_spill {
                            for entries in &mut prev_buckets {
                                collapse_sorted_pairs_in_place(entries);
                            }
                            spill_store.write_buckets_spill(&prev_buckets)?;
                        }
                        return Ok(());
                    };

                    let local_entries: usize = local_buckets.iter().map(Vec::len).sum();
                    if local_entries == 0 {
                        return Ok(());
                    }

                    let spill_now: Option<(Vec<Vec<(u64, u64)>>, Option<Vec<Vec<(u64, u64)>>>)> = {
                        let mut guard = shared.lock().unwrap();
                        if guard.spilled
                            || guard.total_entries.saturating_add(local_entries)
                                > global_mem_entries_limit
                        {
                            guard.spilled = true;
                            let prev = if guard.total_entries > 0 {
                                guard.total_entries = 0;
                                Some(std::mem::replace(
                                    &mut guard.buckets,
                                    vec![Vec::new(); n_buckets],
                                ))
                            } else {
                                None
                            };
                            Some((local_buckets, prev))
                        } else {
                            for (b, mut vec) in local_buckets.into_iter().enumerate() {
                                if !vec.is_empty() {
                                    if guard.buckets[b].is_empty() {
                                        guard.buckets[b] = vec;
                                    } else {
                                        guard.buckets[b].append(&mut vec);
                                    }
                                }
                            }
                            guard.total_entries = guard.total_entries.saturating_add(local_entries);
                            None
                        }
                    };

                    if let Some((local_to_spill, prev_to_spill)) = spill_now {
                        spill_store.write_buckets_spill(&local_to_spill)?;
                        if let Some(mut prev_buckets) = prev_to_spill {
                            for entries in &mut prev_buckets {
                                collapse_sorted_pairs_in_place(entries);
                            }
                            spill_store.write_buckets_spill(&prev_buckets)?;
                        }
                    }
                    Ok(())
                })
        })
        .map(|()| {
            shared
                .into_inner()
                .unwrap()
                .buckets
                .into_iter()
                .map(MemBucket::Pairs)
                .collect()
        })
    } else {
        count_files_pipelined(
            &args.input_files,
            &args.input_type,
            args.kmer_len,
            args.canonical,
            args.min_qual,
            bucket_bits,
            pipelined_budget,
            &spill_store,
            &n_sequences,
            &pool,
            &file_bytes,
            &file_totals,
            &stage1_cancel,
        )
    };
    let reporter_res =
        stage1_reporter.finish(stage1_res.is_ok() && !stage1_cancel.load(AtomicOrdering::Relaxed));
    reporter_res?;
    let in_memory_buckets = stage1_res?;
    if stage1_cancel.load(AtomicOrdering::Relaxed) {
        bail!("interrupted");
    }

    let stage1_time_s = t1.elapsed().as_secs_f64();
    let (spill_reader, tmp_size_stage1) = spill_store.into_reader()?;

    // Stage 2: barrier-free streaming merge & zstd compression across all threads -> ordered .jxk write.
    let t2 = Instant::now();
    if let Some(cb) = &args.progress_callback {
        cb(2, 0, 0, n_buckets as u64)?;
    }
    let mut writer = JxkWriter::create(
        &output_path,
        args.kmer_len,
        bucket_bits,
        args.canonical,
        u32::try_from(args.cutoff_min).unwrap_or(u32::MAX),
        u32::try_from(args.counter_max).unwrap_or(u16::MAX as u32),
    )?;

    let mut total_unique = 0u64;
    let mut total_kmers = 0u64;
    let mut total_below_min = 0u64;
    let mut total_above_max = 0u64;

    let mem_slots: Vec<Mutex<MemBucket>> = in_memory_buckets.into_iter().map(Mutex::new).collect();
    let next_bucket = AtomicUsize::new(0);
    let cancelled = AtomicBool::new(false);
    let external_cancel = stage1_cancel.as_ref();
    let max_in_flight_buckets = pipelined_budget.stage2_max_in_flight;
    let write_progress = (Mutex::new(0usize), Condvar::new());
    let (tx, rx) = mpsc::sync_channel::<Result<BucketEncodeResult>>(max_in_flight_buckets);
    let cutoff_min = args.cutoff_min;
    let cutoff_max = args.cutoff_max;
    let counter_max = args.counter_max;
    let stage2_cb = args.progress_callback.as_ref();

    std::thread::scope(|scope| -> Result<()> {
        let pool_ref = &pool;
        let mem_slots_ref = &mem_slots;
        let spill_reader_ref = &spill_reader;
        let next_bucket_ref = &next_bucket;
        let cancelled_ref = &cancelled;
        let write_progress_ref = &write_progress;
        scope.spawn(move || {
            pool_ref.broadcast(|_| {
                let (wp_mu, wp_cv) = write_progress_ref;
                let worker_tx = tx.clone();
                while !cancelled_ref.load(AtomicOrdering::Relaxed)
                    && !external_cancel.load(AtomicOrdering::Relaxed)
                {
                    let b = next_bucket_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if b >= n_buckets {
                        break;
                    }
                    {
                        let mut written = wp_mu.lock().unwrap();
                        while !cancelled_ref.load(AtomicOrdering::Relaxed)
                            && !external_cancel.load(AtomicOrdering::Relaxed)
                            && b.saturating_sub(*written) >= max_in_flight_buckets
                        {
                            let (guard, _) = wp_cv
                                .wait_timeout(written, Duration::from_millis(25))
                                .unwrap();
                            written = guard;
                        }
                        if cancelled_ref.load(AtomicOrdering::Relaxed)
                            || external_cancel.load(AtomicOrdering::Relaxed)
                        {
                            break;
                        }
                    }
                    let mem_entries = std::mem::take(&mut *mem_slots_ref[b].lock().unwrap());
                    let res = finalize_bucket(
                        b,
                        mem_entries,
                        spill_reader_ref,
                        cutoff_min,
                        cutoff_max,
                        counter_max,
                    );
                    let is_err = res.is_err();
                    if worker_tx.send(res).is_err() || is_err {
                        cancelled_ref.store(true, AtomicOrdering::Relaxed);
                        let _guard = wp_mu.lock().unwrap();
                        wp_cv.notify_all();
                        break;
                    }
                }
            });
            drop(tx);
        });

        let mut pending = BTreeMap::<usize, BucketEncodeResult>::new();
        let mut next_to_write = 0usize;
        let mut buckets_done = 0u64;
        let mut last_stage2_emit = Instant::now();
        for msg in rx {
            if external_cancel.load(AtomicOrdering::Relaxed) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                let _guard = write_progress.0.lock().unwrap();
                write_progress.1.notify_all();
                return Err(anyhow::anyhow!("interrupted"));
            }
            let res = match msg {
                Ok(res) => res,
                Err(err) => {
                    cancelled.store(true, AtomicOrdering::Relaxed);
                    let _guard = write_progress.0.lock().unwrap();
                    write_progress.1.notify_all();
                    return Err(err);
                }
            };
            pending.insert(res.bucket_id, res);
            buckets_done += 1;
            let mut advanced = false;
            while let Some(ready) = pending.remove(&next_to_write) {
                if let Err(err) =
                    writer.write_compressed_bucket(ready.bucket_id, ready.n_unique, &ready.payload)
                {
                    cancelled.store(true, AtomicOrdering::Relaxed);
                    let _guard = write_progress.0.lock().unwrap();
                    write_progress.1.notify_all();
                    return Err(err);
                }
                total_unique = total_unique.saturating_add(ready.n_unique);
                total_kmers = total_kmers.saturating_add(ready.n_total);
                total_below_min = total_below_min.saturating_add(ready.n_below_min);
                total_above_max = total_above_max.saturating_add(ready.n_above_max);
                next_to_write += 1;
                advanced = true;
            }
            if advanced {
                let mut written = write_progress.0.lock().unwrap();
                *written = next_to_write;
                write_progress.1.notify_all();
            }
            if let Some(cb) = stage2_cb {
                if buckets_done == n_buckets as u64
                    || last_stage2_emit.elapsed() >= Duration::from_millis(80)
                {
                    if let Err(err) = cb(2, 0, buckets_done, n_buckets as u64) {
                        cancelled.store(true, AtomicOrdering::Relaxed);
                        let _guard = write_progress.0.lock().unwrap();
                        write_progress.1.notify_all();
                        return Err(err);
                    }
                    last_stage2_emit = Instant::now();
                }
            }
        }
        Ok(())
    })?;

    if external_cancel.load(AtomicOrdering::Relaxed) {
        bail!("interrupted");
    }
    let final_path = writer.finish(total_unique, total_kmers)?;
    let stage2_time_s = t2.elapsed().as_secs_f64();

    // Release open spill handles before removing the isolated temporary subdirectory.
    drop(spill_reader);
    drop(run_tmp_guard);

    Ok(KmerCountStatsResult {
        output_path: final_path,
        stage1_time_s,
        stage2_time_s,
        n_sequences: n_sequences.load(AtomicOrdering::Relaxed),
        tmp_size_stage1,
        n_total_kmers: total_kmers,
        n_unique_kmers: total_unique,
        n_below_cutoff_min: total_below_min,
        n_above_cutoff_max: total_above_max,
        max_disk_usage: tmp_size_stage1,
    })
}

struct BucketEncodeResult {
    bucket_id: usize,
    n_unique: u64,
    n_total: u64,
    n_below_min: u64,
    n_above_max: u64,
    payload: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SeqFormat {
    Fastq,
    Fasta,
}

/// Parse a BGZF (SAMv1 block-gzip) header and return total compressed block size (`BSIZE + 1`).
/// Returns `None` for standard non-BGZF gzip streams.
fn parse_bgzf_block_size(header: &[u8]) -> Option<usize> {
    if header.len() < 18 {
        return None;
    }
    if header[0] != 0x1F || header[1] != 0x8B || header[2] != 0x08 || (header[3] & 0x04) == 0 {
        return None;
    }
    let xlen = usize::from(u16::from_le_bytes([header[10], header[11]]));
    if header.len() < 12 + xlen {
        return None;
    }
    let extra = &header[12..12 + xlen];
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let si1 = extra[pos];
        let si2 = extra[pos + 1];
        let slen = usize::from(u16::from_le_bytes([extra[pos + 2], extra[pos + 3]]));
        pos += 4;
        if pos + slen > extra.len() {
            return None;
        }
        if si1 == b'B' && si2 == b'C' && slen == 2 {
            let bsize = usize::from(u16::from_le_bytes([extra[pos], extra[pos + 1]]));
            let total = bsize + 1;
            if total >= 12 + xlen + 8 {
                return Some(total);
            }
            return None;
        }
        pos += slen;
    }
    None
}

struct Stage1ProgressReporter {
    stop: Arc<(Mutex<Option<bool>>, Condvar)>,
    handle: Option<std::thread::JoinHandle<Result<()>>>,
}

impl Stage1ProgressReporter {
    fn start(
        cb: Option<&KmerCountProgressFn>,
        file_bytes: &[Arc<AtomicU64>],
        file_totals: &[u64],
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        let stop = Arc::new((Mutex::new(None), Condvar::new()));
        let Some(cb) = cb else {
            return Ok(Self { stop, handle: None });
        };
        for (idx, &total) in file_totals.iter().enumerate() {
            cb(1, idx, 0, total)?;
        }
        let cb = Arc::clone(cb);
        let counters: Vec<Arc<AtomicU64>> = file_bytes.to_vec();
        let totals = file_totals.to_vec();
        let stop_clone = Arc::clone(&stop);
        let handle = std::thread::spawn(move || -> Result<()> {
            let mut last_sent = vec![0u64; totals.len()];
            let (mu, cv) = &*stop_clone;
            loop {
                let mut state = mu.lock().unwrap();
                if state.is_none() {
                    let (guard, _) = cv.wait_timeout(state, Duration::from_millis(100)).unwrap();
                    state = guard;
                }
                let finished_ok = *state;
                drop(state);
                let emit_now = finished_ok != Some(false);
                if emit_now {
                    for (idx, counter) in counters.iter().enumerate() {
                        let total = totals[idx];
                        let cur = counter.load(AtomicOrdering::Relaxed).min(total);
                        if cur != last_sent[idx] {
                            if let Err(err) = cb(1, idx, cur, total) {
                                cancel.store(true, AtomicOrdering::Relaxed);
                                return Err(err);
                            }
                            last_sent[idx] = cur;
                        }
                    }
                }
                if finished_ok.is_some() {
                    return Ok(());
                }
            }
        });
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }

    fn finish(&mut self, stage1_ok: bool) -> Result<()> {
        let (mu, cv) = &*self.stop;
        *mu.lock().unwrap() = Some(stage1_ok);
        cv.notify_all();
        if let Some(handle) = self.handle.take() {
            return handle
                .join()
                .map_err(|_| anyhow::anyhow!("kmer progress reporter thread panicked"))?;
        }
        Ok(())
    }
}

impl Drop for Stage1ProgressReporter {
    fn drop(&mut self) {
        let _ = self.finish(false);
    }
}

/// Thin wrapper around a raw `File` that atomically accumulates compressed/raw bytes read
/// for real-time Stage 1 progress reporting with negligible overhead.
struct CountingReader<R> {
    inner: R,
    bytes_read: Option<Arc<AtomicU64>>,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            if let Some(counter) = &self.bytes_read {
                counter.fetch_add(n as u64, AtomicOrdering::Relaxed);
            }
        }
        Ok(n)
    }
}

/// Multi-threaded block decompressor for BGZF (`.fa.gz` / `.fq.gz` compressed with `bgzip`).
/// Automatically falls back to `MultiGzDecoder` if a subsequent concatenated gzip member
/// is a standard non-BGZF gzip stream.
struct BgzfParallelReader<'a> {
    inner: Option<BufReader<CountingReader<File>>>,
    fallback: Option<
        MultiGzDecoder<std::io::Chain<std::io::Cursor<Vec<u8>>, BufReader<CountingReader<File>>>>,
    >,
    pool: &'a rayon::ThreadPool,
    batch_blocks: usize,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
}

impl<'a> BgzfParallelReader<'a> {
    fn new(file: CountingReader<File>, pool: &'a rayon::ThreadPool) -> Self {
        let batch_blocks = (pool.current_num_threads() * 4).clamp(16, 128);
        Self {
            inner: Some(BufReader::with_capacity(4 << 20, file)),
            fallback: None,
            pool,
            batch_blocks,
            buf: Vec::new(),
            pos: 0,
            eof: false,
        }
    }

    fn switch_to_fallback(&mut self, consumed_prefix: Vec<u8>) {
        if let Some(inner) = self.inner.take() {
            let chained = std::io::Cursor::new(consumed_prefix).chain(inner);
            self.fallback = Some(MultiGzDecoder::new(chained));
        }
    }

    fn read_one_block(&mut self) -> std::io::Result<Option<Vec<u8>>> {
        let Some(inner) = self.inner.as_mut() else {
            return Ok(None);
        };
        let mut hdr = [0u8; 12];
        let mut got = 0usize;
        while got < 12 {
            let n = inner.read(&mut hdr[got..])?;
            if n == 0 {
                if got == 0 {
                    return Ok(None);
                }
                self.switch_to_fallback(hdr[..got].to_vec());
                return Ok(None);
            }
            got += n;
        }
        if hdr[0] != 0x1F || hdr[1] != 0x8B || hdr[2] != 0x08 || (hdr[3] & 0x04) == 0 {
            self.switch_to_fallback(hdr.to_vec());
            return Ok(None);
        }
        let xlen = usize::from(u16::from_le_bytes([hdr[10], hdr[11]]));
        let mut prefix = vec![0u8; 12 + xlen];
        prefix[..12].copy_from_slice(&hdr);
        let mut extra_got = 0usize;
        while extra_got < xlen {
            let n = inner.read(&mut prefix[12 + extra_got..])?;
            if n == 0 {
                prefix.truncate(12 + extra_got);
                self.switch_to_fallback(prefix);
                return Ok(None);
            }
            extra_got += n;
        }
        let Some(total_size) = parse_bgzf_block_size(&prefix) else {
            self.switch_to_fallback(prefix);
            return Ok(None);
        };
        let mut block = vec![0u8; total_size];
        block[..prefix.len()].copy_from_slice(&prefix);
        inner.read_exact(&mut block[prefix.len()..])?;
        Ok(Some(block))
    }

    fn fill_next_batch(&mut self) -> std::io::Result<()> {
        let mut raw_blocks = Vec::with_capacity(self.batch_blocks);
        for _ in 0..self.batch_blocks {
            match self.read_one_block()? {
                Some(blk) => raw_blocks.push(blk),
                None => {
                    if self.fallback.is_none() {
                        self.eof = true;
                    }
                    break;
                }
            }
        }
        if raw_blocks.is_empty() {
            self.buf.clear();
            self.pos = 0;
            return Ok(());
        }
        const BGZF_MAX_BLOCK_SIZE: usize = 65_536;
        let decoded_blocks: Vec<Vec<u8>> = self.pool.install(|| {
            raw_blocks
                .par_iter()
                .map(|blk| -> std::io::Result<Vec<u8>> {
                    let mut dec = GzDecoder::new(&blk[..]).take((BGZF_MAX_BLOCK_SIZE + 1) as u64);
                    let mut out = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE);
                    dec.read_to_end(&mut out)?;
                    if out.len() > BGZF_MAX_BLOCK_SIZE {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "BGZF block uncompressed size exceeds {BGZF_MAX_BLOCK_SIZE} bytes"
                            ),
                        ));
                    }
                    Ok(out)
                })
                .collect::<std::io::Result<Vec<_>>>()
        })?;
        let total_len: usize = decoded_blocks.iter().map(Vec::len).sum();
        self.buf.clear();
        self.buf.reserve(total_len);
        for chunk in decoded_blocks {
            self.buf.extend_from_slice(&chunk);
        }
        self.pos = 0;
        Ok(())
    }
}

impl Read for BgzfParallelReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if self.pos < self.buf.len() {
                let avail = self.buf.len() - self.pos;
                let n = avail.min(out.len());
                out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
                self.pos += n;
                return Ok(n);
            }
            if let Some(fb) = self.fallback.as_mut() {
                return fb.read(out);
            }
            if self.eof {
                return Ok(0);
            }
            self.fill_next_batch()?;
        }
    }
}

fn open_sequence_reader<'a>(
    path: &Path,
    pool: Option<&'a rayon::ThreadPool>,
    bytes_read: Option<Arc<AtomicU64>>,
) -> Result<Box<dyn BufRead + 'a>> {
    open_sequence_reader_with_buf_bytes(path, pool, bytes_read, 4 << 20)
}

fn open_sequence_reader_with_buf_bytes<'a>(
    path: &Path,
    pool: Option<&'a rayon::ThreadPool>,
    bytes_read: Option<Arc<AtomicU64>>,
    reader_buf_bytes: usize,
) -> Result<Box<dyn BufRead + 'a>> {
    let raw_buf_cap = reader_buf_bytes.clamp(64 << 10, 4 << 20);
    let dec_buf_cap = (raw_buf_cap / 2).clamp(64 << 10, 1 << 20);
    let mut probe = File::open(path)
        .with_context(|| format!("failed to open input sequence file: {}", path.display()))?;
    let mut magic = [0u8; 64];
    let n = probe.read(&mut magic)?;
    drop(probe);

    let file = File::open(path)
        .with_context(|| format!("failed to open input sequence file: {}", path.display()))?;
    let counting = CountingReader {
        inner: file,
        bytes_read,
    };
    if n >= 2 && magic[0] == 0x1F && magic[1] == 0x8B {
        if let Some(pool) = pool {
            if pool.current_num_threads() > 1 && parse_bgzf_block_size(&magic[..n]).is_some() {
                let dec = BgzfParallelReader::new(counting, pool);
                return Ok(Box::new(BufReader::with_capacity(dec_buf_cap, dec)));
            }
        }
        let raw_buf = BufReader::with_capacity(raw_buf_cap, counting);
        let dec = MultiGzDecoder::new(raw_buf);
        Ok(Box::new(BufReader::with_capacity(dec_buf_cap, dec)))
    } else if n >= 4 && magic[..4] == [0x28, 0xB5, 0x2F, 0xFD] {
        let raw_buf = BufReader::with_capacity(raw_buf_cap, counting);
        let dec = zstd::stream::read::Decoder::with_buffer(raw_buf)
            .with_context(|| format!("failed to open zstd stream: {}", path.display()))?;
        Ok(Box::new(BufReader::with_capacity(dec_buf_cap, dec)))
    } else {
        Ok(Box::new(BufReader::with_capacity(raw_buf_cap, counting)))
    }
}

fn detect_seq_format(input_type: &str, reader: &mut dyn BufRead, path: &Path) -> Result<SeqFormat> {
    match input_type.trim().to_ascii_lowercase().as_str() {
        "fq" | "fastq" => return Ok(SeqFormat::Fastq),
        "fa" | "fasta" | "multiline-fasta" | "fm" => return Ok(SeqFormat::Fasta),
        _ => {}
    }
    let buf = reader.fill_buf()?;
    for &b in buf {
        if b.is_ascii_whitespace() {
            continue;
        }
        return match b {
            b'@' => Ok(SeqFormat::Fastq),
            b'>' => Ok(SeqFormat::Fasta),
            _ => bail!(
                "cannot infer FASTA/FASTQ format from leading byte 0x{b:02x} in {}",
                path.display()
            ),
        };
    }
    // Empty file: treat as FASTA (0 sequences).
    Ok(SeqFormat::Fasta)
}

/// Contiguous flat arena storing all sequences/segments of a chunk in a single allocation,
/// eliminating per-read heap allocations on large FASTQ inputs.
struct SeqChunk {
    data: Vec<u8>,
    offsets: Vec<usize>,
}

impl SeqChunk {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            offsets: vec![0],
        }
    }

    fn clear(&mut self) {
        self.data.clear();
        self.offsets.clear();
        self.offsets.push(0);
    }

    #[inline]
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn seq(&self, idx: usize) -> &[u8] {
        &self.data[self.offsets[idx]..self.offsets[idx + 1]]
    }

    #[inline]
    fn push_slice(&mut self, seq: &[u8]) {
        self.data.extend_from_slice(seq);
        self.offsets.push(self.data.len());
    }
}

impl Default for SeqChunk {
    fn default() -> Self {
        Self::new()
    }
}

/// Zero-copy line skipper for FASTQ `@header` and `+` lines directly over `BufRead::fill_buf()`.
/// Returns `Ok(false)` only on clean EOF when `skip_empty == true`.
fn skip_fastq_line_checking_first(
    reader: &mut dyn BufRead,
    expected_first: u8,
    skip_empty: bool,
    missing_msg: &str,
    bad_label: &str,
) -> Result<bool> {
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            if skip_empty {
                return Ok(false);
            }
            bail!("{missing_msg}");
        }
        if skip_empty {
            let mut skip = 0usize;
            while skip < buf.len() && (buf[skip] == b'\n' || buf[skip] == b'\r') {
                skip += 1;
            }
            if skip > 0 {
                reader.consume(skip);
                continue;
            }
        }
        if buf[0] != expected_first {
            let preview_end = buf
                .iter()
                .position(|&b| b == b'\n' || b == b'\r')
                .unwrap_or(buf.len())
                .min(32);
            bail!(
                "malformed FASTQ record: expected '{}' {bad_label}, got {:?}",
                expected_first as char,
                String::from_utf8_lossy(&buf[..preview_end])
            );
        }
        // Consume the rest of this line without copying.
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            reader.consume(pos + 1);
            return Ok(true);
        }
        let len = buf.len();
        reader.consume(len);
        loop {
            let rest = reader.fill_buf()?;
            if rest.is_empty() {
                return Ok(true);
            }
            if let Some(pos) = rest.iter().position(|&b| b == b'\n') {
                reader.consume(pos + 1);
                return Ok(true);
            }
            let rlen = rest.len();
            reader.consume(rlen);
        }
    }
}

/// Append one FASTQ sequence line directly into `out` from `BufRead::fill_buf()`.
fn read_fastq_seq_line(reader: &mut dyn BufRead, out: &mut Vec<u8>) -> Result<usize> {
    let start = out.len();
    let mut saw_any = false;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            if !saw_any {
                bail!("truncated FASTQ record: missing sequence line");
            }
            break;
        }
        saw_any = true;
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let end = if pos > 0 && buf[pos - 1] == b'\r' {
                pos - 1
            } else {
                pos
            };
            out.extend_from_slice(&buf[..end]);
            reader.consume(pos + 1);
            break;
        }
        out.extend_from_slice(buf);
        let len = buf.len();
        reader.consume(len);
    }
    while out.len() > start && out.last() == Some(&b'\r') {
        out.pop();
    }
    Ok(out.len() - start)
}

/// Validate one FASTQ quality line directly over `BufRead::fill_buf()` without copying,
/// optionally masking bases in `seq_slice` whose Phred+33 quality is below `min_qual_ascii`.
fn validate_and_filter_fastq_qual_line(
    reader: &mut dyn BufRead,
    seq_slice: &mut [u8],
    min_qual_ascii: Option<u8>,
) -> Result<()> {
    let seq_len = seq_slice.len();
    let mut qual_len = 0usize;
    let mut saw_any = false;
    let mut pending_cr = false;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            if !saw_any {
                bail!("truncated FASTQ record: missing quality line");
            }
            break;
        }
        saw_any = true;
        if pending_cr {
            if buf[0] == b'\n' {
                // '\r' at end of previous fill_buf paired with '\n' -> CRLF line end.
                reader.consume(1);
                break;
            }
            if qual_len >= seq_len {
                bail!("malformed FASTQ record: quality length exceeds sequence length ({seq_len})");
            }
            if let Some(thresh) = min_qual_ascii {
                if b'\r' < thresh {
                    seq_slice[qual_len] = b'N';
                }
            }
            qual_len += 1;
        }
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let end = if pos > 0 && buf[pos - 1] == b'\r' {
                pos - 1
            } else {
                pos
            };
            let next_len = qual_len.saturating_add(end);
            if next_len > seq_len {
                bail!(
                    "malformed FASTQ record: quality length ({next_len}) does not match sequence length ({seq_len})"
                );
            }
            if let Some(thresh) = min_qual_ascii {
                for (dst, &q) in seq_slice[qual_len..next_len].iter_mut().zip(&buf[..end]) {
                    if q < thresh {
                        *dst = b'N';
                    }
                }
            }
            qual_len = next_len;
            reader.consume(pos + 1);
            break;
        }
        let len = buf.len();
        let (chunk, had_cr) = if buf[len - 1] == b'\r' {
            (&buf[..len - 1], true)
        } else {
            (buf, false)
        };
        let next_len = qual_len.saturating_add(chunk.len());
        if next_len > seq_len {
            bail!("malformed FASTQ record: quality length exceeds sequence length ({seq_len})");
        }
        if let Some(thresh) = min_qual_ascii {
            for (dst, &q) in seq_slice[qual_len..next_len].iter_mut().zip(chunk) {
                if q < thresh {
                    *dst = b'N';
                }
            }
        }
        qual_len = next_len;
        pending_cr = had_cr;
        reader.consume(len);
    }
    if qual_len != seq_len {
        bail!(
            "malformed FASTQ record: quality length ({qual_len}) does not match sequence length ({seq_len})"
        );
    }
    Ok(())
}

struct FastaChunkCarry {
    in_record: bool,
    at_line_start: bool,
    in_header_line: bool,
    has_emitted_for_record: bool,
    overlap_tail: Vec<u8>,
}

impl Default for FastaChunkCarry {
    fn default() -> Self {
        Self {
            in_record: false,
            at_line_start: true,
            in_header_line: false,
            has_emitted_for_record: false,
            overlap_tail: Vec::new(),
        }
    }
}

/// Read up to `max_bytes` of sequence bases into flat arena `seqs_out`.
/// Long FASTA contigs (including single-line unwrapped chromosomes) and FASTQ reads are streamed
/// directly from `BufRead::fill_buf()` with zero per-read heap allocations.
/// Returns `Ok((has_data, n_new_sequences))`.
#[allow(clippy::too_many_arguments)]
fn read_sequence_chunk(
    reader: &mut dyn BufRead,
    fmt: SeqFormat,
    carry: &mut FastaChunkCarry,
    max_bytes: usize,
    max_segment_bytes: usize,
    overlap_len: usize,
    min_qual: u8,
    seqs_out: &mut SeqChunk,
) -> Result<(bool, u64)> {
    seqs_out.clear();
    let mut total_bytes = 0usize;
    let mut n_new_sequences = 0u64;

    match fmt {
        SeqFormat::Fastq => {
            let seg_limit = max_segment_bytes.max(overlap_len + 1);
            let min_qual_ascii = if min_qual > 0 {
                Some(33u8.saturating_add(min_qual))
            } else {
                None
            };
            while total_bytes < max_bytes {
                if !skip_fastq_line_checking_first(reader, b'@', true, "", "header")? {
                    break;
                }
                let seq_start = seqs_out.data.len();
                let seq_len = read_fastq_seq_line(reader, &mut seqs_out.data)?;
                skip_fastq_line_checking_first(
                    reader,
                    b'+',
                    false,
                    "truncated FASTQ record: missing '+' line",
                    "separator line",
                )?;
                validate_and_filter_fastq_qual_line(
                    reader,
                    &mut seqs_out.data[seq_start..seq_start + seq_len],
                    min_qual_ascii,
                )?;
                if seq_len <= seg_limit {
                    seqs_out.offsets.push(seqs_out.data.len());
                } else {
                    // Segment ultra-long FASTQ records with `overlap_len = k - 1` overlap so
                    // downstream raw-buffer extraction stays strictly bounded under `raw_flush_limit`.
                    let full_record = seqs_out.data.split_off(seq_start);
                    let stride = seg_limit.saturating_sub(overlap_len).max(1);
                    let mut pos = 0usize;
                    while pos < full_record.len() {
                        let end = (pos + seg_limit).min(full_record.len());
                        seqs_out.push_slice(&full_record[pos..end]);
                        if end == full_record.len() {
                            break;
                        }
                        pos = pos.saturating_add(stride);
                    }
                }
                total_bytes += seq_len;
                n_new_sequences += 1;
            }
        }
        SeqFormat::Fasta => {
            let seg_limit = max_segment_bytes.max(overlap_len + 1);
            let mut current_seq = std::mem::take(&mut carry.overlap_tail);
            let mut in_record = carry.in_record;
            let mut at_line_start = carry.at_line_start;
            let mut in_header_line = carry.in_header_line;
            let mut has_emitted_for_record = carry.has_emitted_for_record;
            carry.in_record = false;
            carry.at_line_start = true;
            carry.in_header_line = false;
            carry.has_emitted_for_record = false;

            while total_bytes < max_bytes {
                let buf = reader.fill_buf()?;
                if buf.is_empty() {
                    if in_record && (!has_emitted_for_record || current_seq.len() > overlap_len) {
                        seqs_out.push_slice(&current_seq);
                    }
                    break;
                }

                if in_header_line {
                    if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                        reader.consume(pos + 1);
                        in_header_line = false;
                        at_line_start = true;
                    } else {
                        let len = buf.len();
                        reader.consume(len);
                    }
                    continue;
                }

                if at_line_start {
                    let first = buf[0];
                    if first == b'\n' || first == b'\r' {
                        reader.consume(1);
                        continue;
                    }
                    if first == b'>' {
                        if in_record && (!has_emitted_for_record || current_seq.len() > overlap_len)
                        {
                            total_bytes += current_seq.len();
                            seqs_out.push_slice(&current_seq);
                        }
                        current_seq.clear();
                        in_record = true;
                        has_emitted_for_record = false;
                        n_new_sequences += 1;
                        reader.consume(1);
                        in_header_line = true;
                        at_line_start = false;
                        if total_bytes >= max_bytes {
                            carry.in_record = true;
                            carry.at_line_start = false;
                            carry.in_header_line = true;
                            carry.has_emitted_for_record = false;
                            break;
                        }
                        continue;
                    }
                    if !in_record {
                        bail!("malformed FASTA: sequence data appeared before '>' header");
                    }
                    at_line_start = false;
                }

                // Consume sequence bytes up to the next line ending or segment limit.
                let line_end = buf
                    .iter()
                    .position(|&b| b == b'\n' || b == b'\r')
                    .unwrap_or(buf.len());
                let space = seg_limit.saturating_sub(current_seq.len());
                let take = space.min(line_end);
                current_seq.extend_from_slice(&buf[..take]);

                if take < line_end {
                    reader.consume(take);
                } else if line_end < buf.len() {
                    reader.consume(line_end + 1);
                    at_line_start = true;
                } else {
                    reader.consume(line_end);
                }

                if current_seq.len() >= seg_limit {
                    let tail_start = current_seq.len().saturating_sub(overlap_len);
                    let next_tail = current_seq[tail_start..].to_vec();
                    total_bytes += current_seq.len();
                    seqs_out.push_slice(&current_seq);
                    current_seq = next_tail;
                    has_emitted_for_record = true;
                    if total_bytes >= max_bytes {
                        carry.in_record = in_record;
                        carry.at_line_start = at_line_start;
                        carry.in_header_line = in_header_line;
                        carry.has_emitted_for_record = has_emitted_for_record;
                        carry.overlap_tail = current_seq;
                        break;
                    }
                }
            }
        }
    }

    Ok((!seqs_out.is_empty() || n_new_sequences > 0, n_new_sequences))
}

#[inline]
fn extract_kmers_into_buckets_fast(
    seq: &[u8],
    k: u32,
    canonical: bool,
    bucket_shift: u32,
    bucket_mask: u64,
    raw_buckets: &mut [Vec<u64>],
) -> usize {
    if seq.len() < k as usize {
        return 0;
    }
    let mask = if k >= 32 {
        u64::MAX
    } else {
        (1u64 << (2 * k)) - 1
    };
    let rev_shift = 2 * (k - 1);
    let mut fwd = 0u64;
    let mut rev = 0u64;
    let mut valid_len = 0u32;
    let mut emitted = 0usize;

    for &byte in seq {
        if let Some(base) = encode_base_acgt(byte) {
            let b = u64::from(base);
            fwd = ((fwd << 2) | b) & mask;
            rev = (rev >> 2) | ((3u64 - b) << rev_shift);
            valid_len += 1;
            if valid_len >= k {
                let code = if canonical { fwd.min(rev) } else { fwd };
                let bucket_id = ((code >> bucket_shift) & bucket_mask) as usize;
                raw_buckets[bucket_id].push(code);
                emitted += 1;
            }
        } else {
            valid_len = 0;
            fwd = 0;
            rev = 0;
        }
    }
    emitted
}

#[cfg(test)]
#[inline]
fn extract_kmers_into_buckets(
    seq: &[u8],
    k: u32,
    canonical: bool,
    bucket_bits: u8,
    raw_buckets: &mut [Vec<u64>],
) -> usize {
    let (bucket_shift, bucket_mask) = bucket_shift_and_mask(k, bucket_bits);
    extract_kmers_into_buckets_fast(seq, k, canonical, bucket_shift, bucket_mask, raw_buckets)
}

fn aggregate_raw_codes_with_scratch(
    codes: &mut Vec<u64>,
    scratch: &mut Vec<u64>,
    varying_bytes: usize,
) -> Vec<(u64, u64)> {
    if codes.is_empty() {
        return Vec::new();
    }
    radix_sort_u64(codes, scratch, varying_bytes);
    let mut out = Vec::with_capacity(codes.len() / 2 + 1);
    let mut cur = codes[0];
    let mut cnt = 1u64;
    for &c in &codes[1..] {
        if c == cur {
            cnt = cnt.saturating_add(1);
        } else {
            out.push((cur, cnt));
            cur = c;
            cnt = 1;
        }
    }
    out.push((cur, cnt));
    codes.clear();
    out
}

#[cfg(test)]
fn aggregate_raw_codes(codes: &mut Vec<u64>) -> Vec<(u64, u64)> {
    let mut scratch = Vec::new();
    aggregate_raw_codes_with_scratch(codes, &mut scratch, 8)
}

#[allow(clippy::too_many_arguments)]
fn count_file_into_buckets(
    path: &Path,
    input_type: &str,
    k: u32,
    canonical: bool,
    min_qual: u8,
    bucket_bits: u8,
    flush_raw_codes_limit: usize,
    parallel_sort: bool,
    spill_store: &SpillStore,
    n_sequences: &AtomicU64,
    bytes_read: Option<Arc<AtomicU64>>,
    cancel: &AtomicBool,
) -> Result<Option<Vec<Vec<(u64, u64)>>>> {
    let n_buckets = 1usize << bucket_bits;
    let mut reader = open_sequence_reader(path, None, bytes_read)?;
    let fmt = detect_seq_format(input_type, reader.as_mut(), path)?;
    let mut carry = FastaChunkCarry::default();
    let mut seqs = SeqChunk::new();
    let mut raw_buckets: Vec<Vec<u64>> = (0..n_buckets).map(|_| Vec::new()).collect();
    let mut buffered = 0usize;
    let mut did_spill = false;
    let chunk_bytes = (flush_raw_codes_limit.min(4 << 20)).max(512 << 10);
    let overlap_len = (k as usize).saturating_sub(1);
    let max_bucket_cap = (flush_raw_codes_limit / n_buckets.max(1) * 2).max(256);
    let (bucket_shift, bucket_mask) = bucket_shift_and_mask(k, bucket_bits);
    let varying_bytes = (bucket_shift as usize).div_ceil(8);
    let mask = if k >= 32 {
        u64::MAX
    } else {
        (1u64 << (2 * k)) - 1
    };
    let rev_shift = 2 * (k - 1);

    loop {
        if cancel.load(AtomicOrdering::Relaxed) {
            return Ok(None);
        }
        let (has_data, n_new_seqs) = read_sequence_chunk(
            reader.as_mut(),
            fmt,
            &mut carry,
            chunk_bytes,
            chunk_bytes,
            overlap_len,
            min_qual,
            &mut seqs,
        )?;
        if !has_data {
            break;
        }
        n_sequences.fetch_add(n_new_seqs, AtomicOrdering::Relaxed);
        for seq_idx in 0..seqs.len() {
            let seq = seqs.seq(seq_idx);
            if seq.len() < k as usize {
                continue;
            }
            let max_emitted = seq.len() - overlap_len;
            if buffered.saturating_add(max_emitted) < flush_raw_codes_limit {
                buffered += extract_kmers_into_buckets_fast(
                    seq,
                    k,
                    canonical,
                    bucket_shift,
                    bucket_mask,
                    &mut raw_buckets,
                );
                continue;
            }
            let mut fwd = 0u64;
            let mut rev = 0u64;
            let mut valid_len = 0u32;
            for &byte in seq {
                if let Some(base) = encode_base_acgt(byte) {
                    let b = u64::from(base);
                    fwd = ((fwd << 2) | b) & mask;
                    rev = (rev >> 2) | ((3u64 - b) << rev_shift);
                    valid_len += 1;
                    if valid_len >= k {
                        let code = if canonical { fwd.min(rev) } else { fwd };
                        let bucket_id = ((code >> bucket_shift) & bucket_mask) as usize;
                        raw_buckets[bucket_id].push(code);
                        buffered += 1;
                        if buffered >= flush_raw_codes_limit {
                            spill_store.write_raw_buckets_spill_streaming(
                                &mut raw_buckets,
                                varying_bytes,
                                max_bucket_cap,
                                parallel_sort,
                            )?;
                            buffered = 0;
                            did_spill = true;
                        }
                    }
                } else {
                    valid_len = 0;
                    fwd = 0;
                    rev = 0;
                }
            }
        }
    }

    if did_spill {
        spill_store.write_raw_buckets_spill_streaming(
            &mut raw_buckets,
            varying_bytes,
            max_bucket_cap,
            parallel_sort,
        )?;
        Ok(None)
    } else if parallel_sort {
        Ok(Some(
            raw_buckets
                .par_iter_mut()
                .map_init(Vec::<u64>::new, |scratch, codes| {
                    aggregate_raw_codes_with_scratch(codes, scratch, varying_bytes)
                })
                .collect::<Vec<_>>(),
        ))
    } else {
        let mut scratch = Vec::new();
        Ok(Some(
            raw_buckets
                .iter_mut()
                .map(|codes| aggregate_raw_codes_with_scratch(codes, &mut scratch, varying_bytes))
                .collect::<Vec<_>>(),
        ))
    }
}

fn clear_worker_raws(
    worker_raws: &mut [Vec<Vec<u64>>],
    max_worker_bucket_cap: usize,
    pool: &rayon::ThreadPool,
) {
    pool.install(|| {
        worker_raws.par_iter_mut().for_each(|buckets| {
            for codes in buckets.iter_mut() {
                codes.clear();
                if codes.capacity() > max_worker_bucket_cap {
                    codes.shrink_to(max_worker_bucket_cap);
                }
            }
        });
    });
}

#[derive(Clone, Copy, Debug)]
struct KmerPipelinedBudget {
    table_ram_budget: usize,
    raw_flush_limit: usize,
    chunk_bytes: usize,
    reader_buf_bytes: usize,
    chunk_chan_cap: usize,
    spill_chunk_buckets: usize,
    spill_chan_cap: usize,
    spill_writer_buf_bytes: usize,
    max_worker_bucket_cap: usize,
    stage2_max_in_flight: usize,
}

/// Proportionally partition `total_ram_bytes` across pipelined k-mer counting components:
/// - 35% hash tables (`table_ram_budget`)
/// - 15% raw k-mer code buffers (`raw_flush_limit`, accounting for 2x Vec growth slack)
/// - 10% input pipeline (`chunk_bytes`, `chunk_chan_cap`, `reader_buf_bytes`)
/// - 15% async spill encoding/write queue (`spill_chunk_buckets`, `spill_chan_cap`, `spill_writer_buf_bytes`)
/// - remaining 25% covers sort/aggregation scratch and runtime headroom.
fn plan_pipelined_budget(
    total_ram_bytes: usize,
    n_threads: usize,
    n_files: usize,
    n_buckets: usize,
) -> KmerPipelinedBudget {
    let n_threads = n_threads.max(1);
    let n_files = n_files.max(1);
    let n_buckets = n_buckets.max(1);
    let tight = total_ram_bytes <= (256 << 20);

    let table_ram_budget = ((total_ram_bytes * 35) / 100).max(4 << 20);

    let raw_budget_bytes = (total_ram_bytes * 15) / 100;
    let raw_by_budget = raw_budget_bytes / (std::mem::size_of::<u64>() * 2);
    // Keep one flush batch <= 1/3 of table_ram_budget so a single batch cannot trigger
    // an unchecked global power-of-2 table doubling past the budget.
    let raw_by_table = table_ram_budget / (std::mem::size_of::<u64>() * 3);
    let raw_flush_limit = raw_by_budget.min(raw_by_table).clamp(65_536, 32_000_000);

    let chunk_chan_cap = if tight {
        1
    } else {
        (n_files * 2).clamp(2, 4)
    };
    let in_flight_chunks = chunk_chan_cap + n_files + 1;
    let input_budget_bytes = (total_ram_bytes * 10) / 100;
    // Bind chunk_bytes to raw_flush_limit so a single high-complexity input chunk cannot
    // emit more k-mers than one raw flush batch.
    let chunk_bytes = (input_budget_bytes / in_flight_chunks)
        .min(raw_flush_limit)
        .clamp(128 << 10, 8 << 20);
    let reader_buf_bytes = (chunk_bytes / 2).clamp(64 << 10, 4 << 20);

    let spill_budget_bytes = (total_ram_bytes * 15) / 100;
    let spill_chan_cap = if tight { 1 } else { 2 };
    let spill_chunk_buckets = if total_ram_bytes <= (128 << 20) {
        16usize.min(n_buckets)
    } else if tight {
        32usize.min(n_buckets)
    } else {
        64usize.min(n_buckets)
    };
    let spill_writer_buf_bytes = (spill_budget_bytes / 4).clamp(64 << 10, 4 << 20);

    let max_worker_bucket_cap = (raw_flush_limit / n_threads / n_buckets * 2).clamp(32, 4096);
    let stage2_max_in_flight = if tight {
        n_threads.clamp(2, 8)
    } else {
        (n_threads * 2).clamp(8, 64)
    };

    KmerPipelinedBudget {
        table_ram_budget,
        raw_flush_limit,
        chunk_bytes,
        reader_buf_bytes,
        chunk_chan_cap,
        spill_chunk_buckets,
        spill_chan_cap,
        spill_writer_buf_bytes,
        max_worker_bucket_cap,
        stage2_max_in_flight,
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)]
struct PipelinedHighWatermarks {
    peak_raw_buffered: usize,
    peak_table_bytes: usize,
    flush_count: usize,
    spill_count: usize,
}

#[allow(clippy::too_many_arguments)]
fn count_files_pipelined(
    paths: &[String],
    input_type: &str,
    k: u32,
    canonical: bool,
    min_qual: u8,
    bucket_bits: u8,
    budget: KmerPipelinedBudget,
    spill_store: &SpillStore,
    n_sequences: &AtomicU64,
    pool: &rayon::ThreadPool,
    file_bytes: &[Arc<AtomicU64>],
    file_totals: &[u64],
    external_cancel: &AtomicBool,
) -> Result<Vec<MemBucket>> {
    count_files_pipelined_inner(
        paths,
        input_type,
        k,
        canonical,
        min_qual,
        bucket_bits,
        budget,
        spill_store,
        n_sequences,
        pool,
        file_bytes,
        file_totals,
        external_cancel,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn count_files_pipelined_inner(
    paths: &[String],
    input_type: &str,
    k: u32,
    canonical: bool,
    min_qual: u8,
    bucket_bits: u8,
    budget: KmerPipelinedBudget,
    spill_store: &SpillStore,
    n_sequences: &AtomicU64,
    pool: &rayon::ThreadPool,
    file_bytes: &[Arc<AtomicU64>],
    file_totals: &[u64],
    external_cancel: &AtomicBool,
    mut high_watermarks: Option<&mut PipelinedHighWatermarks>,
) -> Result<Vec<MemBucket>> {
    let n_buckets = 1usize << bucket_bits;
    let table_ram_budget = budget.table_ram_budget;
    let raw_flush_limit = budget.raw_flush_limit;
    let chunk_bytes = budget.chunk_bytes;
    let reader_buf_bytes = budget.reader_buf_bytes;
    let spill_chunk_buckets = budget.spill_chunk_buckets.max(1);
    let overlap_len = (k as usize).saturating_sub(1);
    let n_threads = pool.current_num_threads().max(1);
    let max_worker_bucket_cap = budget.max_worker_bucket_cap;
    let max_segment_bytes = (chunk_bytes / n_threads)
        .min((raw_flush_limit / 2).max(64 << 10))
        .clamp(64 << 10, 4 << 20);
    let (bucket_shift, bucket_mask) = bucket_shift_and_mask(k, bucket_bits);
    let suffix_mask = if bucket_shift >= 64 {
        u64::MAX
    } else {
        (1u64 << bucket_shift) - 1
    };

    let cancelled = AtomicBool::new(false);
    std::thread::scope(|scope| -> Result<Vec<MemBucket>> {
        let (chunk_tx, chunk_rx) =
            mpsc::sync_channel::<Result<(SeqChunk, u64)>>(budget.chunk_chan_cap);
        enum SpillMsg {
            Chunk(Vec<(usize, Vec<u8>)>),
            FinishFile,
        }
        // Stream bounded delta-varint bucket chunks instead of buffering all 1,024 buckets
        // in RAM before writing, overlapping encoding and disk I/O within the RAM budget.
        let (spill_tx, spill_rx) = mpsc::sync_channel::<SpillMsg>(budget.spill_chan_cap);

        let cancelled_spill = &cancelled;
        let spill_handle = scope.spawn(move || -> Result<()> {
            let mut active: Option<SpillStreamWriter<'_>> = None;
            for msg in spill_rx {
                match msg {
                    SpillMsg::Chunk(chunk) => {
                        let stream =
                            active.get_or_insert_with(|| spill_store.begin_streaming_spill());
                        for (b, bytes) in chunk {
                            if let Err(err) = stream.write_bucket(b, &bytes) {
                                cancelled_spill.store(true, AtomicOrdering::Relaxed);
                                return Err(err);
                            }
                        }
                    }
                    SpillMsg::FinishFile => {
                        if let Some(stream) = active.take() {
                            if let Err(err) = stream.finish() {
                                cancelled_spill.store(true, AtomicOrdering::Relaxed);
                                return Err(err);
                            }
                        }
                    }
                }
            }
            if let Some(stream) = active.take() {
                if let Err(err) = stream.finish() {
                    cancelled_spill.store(true, AtomicOrdering::Relaxed);
                    return Err(err);
                }
            }
            Ok(())
        });

        for (file_idx, path_str) in paths.iter().enumerate() {
            let tx = chunk_tx.clone();
            let cancelled_reader = &cancelled;
            let path_ref = Path::new(path_str.as_str());
            let bytes_counter = Arc::clone(&file_bytes[file_idx]);
            let file_total = file_totals[file_idx];
            scope.spawn(move || {
                let res: Result<()> = (|| {
                    let mut reader = open_sequence_reader_with_buf_bytes(
                        path_ref,
                        Some(pool),
                        Some(Arc::clone(&bytes_counter)),
                        reader_buf_bytes,
                    )?;
                    let fmt = detect_seq_format(input_type, reader.as_mut(), path_ref)?;
                    let mut carry = FastaChunkCarry::default();
                    let mut seqs = SeqChunk::new();
                    while !cancelled_reader.load(AtomicOrdering::Relaxed)
                        && !external_cancel.load(AtomicOrdering::Relaxed)
                    {
                        let (has_data, n_new_seqs) = read_sequence_chunk(
                            reader.as_mut(),
                            fmt,
                            &mut carry,
                            chunk_bytes,
                            max_segment_bytes,
                            overlap_len,
                            min_qual,
                            &mut seqs,
                        )?;
                        if !has_data {
                            bytes_counter.store(file_total, AtomicOrdering::Relaxed);
                            break;
                        }
                        let batch = std::mem::take(&mut seqs);
                        if tx.send(Ok((batch, n_new_seqs))).is_err() {
                            break;
                        }
                    }
                    Ok(())
                })();
                if let Err(err) = res {
                    cancelled_reader.store(true, AtomicOrdering::Relaxed);
                    let _ = tx.send(Err(err));
                }
            });
        }
        drop(chunk_tx);

        // Persistent per-worker staging buffers + L2-resident 16-way micro-partitioned hash tables.
        let mut worker_raws: Vec<Vec<Vec<u64>>> = (0..n_threads)
            .map(|_| (0..n_buckets).map(|_| Vec::new()).collect())
            .collect();
        let mut raw_buffered = 0usize;
        let mut bucket_tables: Vec<PackedBucketTable> = (0..n_buckets)
            .map(|_| PackedBucketTable::new(bucket_shift))
            .collect();
        let mut spill_tx = Some(spill_tx);
        let mut read_err: Option<anyhow::Error> = None;
        let mut stop_pipeline = false;

        let flush_and_maybe_spill = |worker_raws: &mut [Vec<Vec<u64>>],
                                         raw_buffered: &mut usize,
                                         bucket_tables: &mut [PackedBucketTable],
                                         high_watermarks: &mut Option<
            &mut PipelinedHighWatermarks,
        >|
         -> bool {
            let (total_entries, total_slots, total_table_bytes) = pool.install(|| {
                bucket_tables
                    .par_iter_mut()
                    .enumerate()
                    .map_init(
                        || {
                            std::array::from_fn::<Vec<u64>, SUB_BUCKETS_MAX, _>(|_| {
                                Vec::with_capacity(SUB_SCATTER_CAP)
                            })
                        },
                        |sub_bufs, (b, table)| {
                            table.insert_batch_from_workers(worker_raws, b, suffix_mask, sub_bufs)
                        },
                    )
                    .reduce(
                        || (0usize, 0usize, 0usize),
                        |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
                    )
            });
            clear_worker_raws(worker_raws, max_worker_bucket_cap, pool);
            *raw_buffered = 0;
            if let Some(hw) = high_watermarks.as_deref_mut() {
                hw.flush_count += 1;
                hw.peak_table_bytes = hw.peak_table_bytes.max(total_table_bytes);
            }

            // Spill strictly within `table_ram_budget`, and proactively before a
            // power-of-2 doubling would push total table RAM over budget.
            let should_spill = total_table_bytes >= table_ram_budget
                || (total_table_bytes >= (table_ram_budget * 2) / 3
                    && total_entries.saturating_mul(100) >= total_slots.saturating_mul(50));
            if should_spill {
                if let Some(hw) = high_watermarks.as_deref_mut() {
                    hw.spill_count += 1;
                }
                for (chunk_idx, tables_chunk) in
                    bucket_tables.chunks_mut(spill_chunk_buckets).enumerate()
                {
                    if external_cancel.load(AtomicOrdering::Relaxed) {
                        cancelled.store(true, AtomicOrdering::Relaxed);
                        return false;
                    }
                    let base_b = chunk_idx * spill_chunk_buckets;
                    let encoded_chunk: Vec<(usize, Vec<u8>)> = pool.install(|| {
                        tables_chunk
                            .par_iter_mut()
                            .enumerate()
                            .map_init(Vec::<u64>::new, |scratch, (offset, table)| {
                                let b = base_b + offset;
                                let bytes = table.drain_into_delta_varint(
                                    (b as u64) << bucket_shift,
                                    scratch,
                                );
                                (b, bytes)
                            })
                            .collect()
                    });
                    if let Some(tx) = spill_tx.as_ref() {
                        if tx.send(SpillMsg::Chunk(encoded_chunk)).is_err() {
                            cancelled.store(true, AtomicOrdering::Relaxed);
                            return false;
                        }
                    }
                }
                if let Some(tx) = spill_tx.as_ref() {
                    if tx.send(SpillMsg::FinishFile).is_err() {
                        cancelled.store(true, AtomicOrdering::Relaxed);
                        return false;
                    }
                }
            }
            true
        };

        for msg in chunk_rx {
            if stop_pipeline || external_cancel.load(AtomicOrdering::Relaxed) {
                cancelled.store(true, AtomicOrdering::Relaxed);
                break;
            }
            let (seqs, n_new_seqs) = match msg {
                Ok(v) => v,
                Err(err) => {
                    cancelled.store(true, AtomicOrdering::Relaxed);
                    read_err = Some(err);
                    break;
                }
            };
            n_sequences.fetch_add(n_new_seqs, AtomicOrdering::Relaxed);
            if seqs.is_empty() {
                continue;
            }
            let n_seqs = seqs.len();
            let mut cursor = 0usize;
            while cursor < n_seqs {
                if external_cancel.load(AtomicOrdering::Relaxed) {
                    cancelled.store(true, AtomicOrdering::Relaxed);
                    stop_pipeline = true;
                    break;
                }
                // Enforce `raw_flush_limit` BEFORE extracting the next sub-batch so high-complexity
                // chunks never overshoot the raw buffer budget or batch-insert ceiling.
                let first_max_kmers = seqs.seq(cursor).len().saturating_sub(overlap_len);
                if raw_buffered > 0
                    && raw_buffered.saturating_add(first_max_kmers) > raw_flush_limit
                {
                    if !flush_and_maybe_spill(
                        &mut worker_raws,
                        &mut raw_buffered,
                        &mut bucket_tables,
                        &mut high_watermarks,
                    ) {
                        stop_pipeline = true;
                        break;
                    }
                }

                // Guard against any single sequence whose length exceeds `raw_flush_limit + overlap_len`:
                // slice it into overlapping windows bounded by remaining raw capacity so `peak_raw_buffered`
                // strictly never overshoots `raw_flush_limit`.
                let first_seq = seqs.seq(cursor);
                if first_seq.len().saturating_sub(overlap_len) > raw_flush_limit {
                    let mut pos = 0usize;
                    while pos < first_seq.len() {
                        if external_cancel.load(AtomicOrdering::Relaxed) {
                            cancelled.store(true, AtomicOrdering::Relaxed);
                            stop_pipeline = true;
                            break;
                        }
                        let rem = raw_flush_limit.saturating_sub(raw_buffered).max(1);
                        let win_end = (pos.saturating_add(rem).saturating_add(overlap_len))
                            .min(first_seq.len());
                        let sub_emitted = extract_kmers_into_buckets_fast(
                            &first_seq[pos..win_end],
                            k,
                            canonical,
                            bucket_shift,
                            bucket_mask,
                            &mut worker_raws[0],
                        );
                        raw_buffered = raw_buffered.saturating_add(sub_emitted);
                        if let Some(hw) = high_watermarks.as_deref_mut() {
                            hw.peak_raw_buffered = hw.peak_raw_buffered.max(raw_buffered);
                        }
                        if raw_buffered >= raw_flush_limit {
                            if !flush_and_maybe_spill(
                                &mut worker_raws,
                                &mut raw_buffered,
                                &mut bucket_tables,
                                &mut high_watermarks,
                            ) {
                                stop_pipeline = true;
                                break;
                            }
                        }
                        if win_end == first_seq.len() {
                            break;
                        }
                        pos = win_end.saturating_sub(overlap_len);
                    }
                    cursor += 1;
                    continue;
                }

                let remaining_raw = raw_flush_limit.saturating_sub(raw_buffered);
                let mut batch_end = cursor;
                let mut batch_max_kmers = 0usize;
                while batch_end < n_seqs {
                    let seq_max_kmers = seqs.seq(batch_end).len().saturating_sub(overlap_len);
                    if batch_end > cursor
                        && batch_max_kmers.saturating_add(seq_max_kmers) > remaining_raw
                    {
                        break;
                    }
                    batch_max_kmers = batch_max_kmers.saturating_add(seq_max_kmers);
                    batch_end += 1;
                    if batch_max_kmers >= remaining_raw {
                        break;
                    }
                }

                // Step 1: all-core parallel extraction for this budget-bounded sub-batch.
                let batch_n = batch_end - cursor;
                let n_parts = n_threads.min(batch_n.max(1));
                let part_size = batch_n.div_ceil(n_parts);
                let sub_emitted: usize = pool.install(|| {
                    worker_raws[..n_parts]
                        .par_iter_mut()
                        .enumerate()
                        .map(|(part, local_raw)| {
                            let mut emitted = 0usize;
                            let start = cursor + part * part_size;
                            let end = (start + part_size).min(batch_end);
                            for seq_idx in start..end {
                                emitted += extract_kmers_into_buckets_fast(
                                    seqs.seq(seq_idx),
                                    k,
                                    canonical,
                                    bucket_shift,
                                    bucket_mask,
                                    local_raw,
                                );
                            }
                            emitted
                        })
                        .sum()
                });
                raw_buffered = raw_buffered.saturating_add(sub_emitted);
                if let Some(hw) = high_watermarks.as_deref_mut() {
                    hw.peak_raw_buffered = hw.peak_raw_buffered.max(raw_buffered);
                }

                // Step 2: scatter into L1 sub-buffers and probe L2-resident sub-tables in parallel.
                if raw_buffered >= raw_flush_limit {
                    if !flush_and_maybe_spill(
                        &mut worker_raws,
                        &mut raw_buffered,
                        &mut bucket_tables,
                        &mut high_watermarks,
                    ) {
                        stop_pipeline = true;
                        break;
                    }
                }
                cursor = batch_end;
            }
        }

        if read_err.is_none() && !external_cancel.load(AtomicOrdering::Relaxed) && raw_buffered > 0
        {
            let _ = flush_and_maybe_spill(
                &mut worker_raws,
                &mut raw_buffered,
                &mut bucket_tables,
                &mut high_watermarks,
            );
        }

        drop(spill_tx.take());
        let spill_res = spill_handle.join().unwrap();
        if let Some(err) = read_err {
            return Err(err);
        }
        spill_res?;
        Ok(bucket_tables
            .into_iter()
            .enumerate()
            .map(|(b, table)| MemBucket::Packed {
                table,
                bucket_prefix: (b as u64) << bucket_shift,
            })
            .collect())
    })
}

fn collapse_sorted_pairs_in_place(entries: &mut Vec<(u64, u64)>) {
    if entries.len() <= 1 {
        return;
    }
    entries.sort_unstable_by_key(|&(k, _)| k);
    let mut write_idx = 0usize;
    for read_idx in 1..entries.len() {
        let (k, c) = entries[read_idx];
        if k == entries[write_idx].0 {
            entries[write_idx].1 = entries[write_idx].1.saturating_add(c);
        } else {
            write_idx += 1;
            entries[write_idx] = (k, c);
        }
    }
    entries.truncate(write_idx + 1);
}

fn collapse_sorted_pairs(entries: &mut Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    collapse_sorted_pairs_in_place(entries);
    std::mem::take(entries)
}

fn into_sorted_mem_iter(mem_bucket: MemBucket) -> (SortedMemIter, usize) {
    match mem_bucket {
        MemBucket::Pairs(mut entries) => {
            let collapsed = collapse_sorted_pairs(&mut entries);
            let len = collapsed.len();
            (SortedMemIter::Pairs(collapsed.into_iter()), len)
        }
        MemBucket::Packed {
            table,
            bucket_prefix,
        } => {
            let len = table.total_len();
            (
                SortedMemIter::Packed {
                    subs: table.subs,
                    sub_idx: 0,
                    cur_slots: Vec::new().into_iter(),
                    cur_overflow: HashMap::new(),
                    cur_prefix: bucket_prefix,
                    bucket_prefix,
                    sub_shift: table.sub_shift,
                    end_byte: table.end_byte,
                    scratch: Vec::new(),
                },
                len,
            )
        }
    }
}

fn finalize_bucket(
    bucket_id: usize,
    mem_bucket: MemBucket,
    spill_reader: &SpillReader,
    cutoff_min: u64,
    cutoff_max: u64,
    counter_max: u64,
) -> Result<BucketEncodeResult> {
    let slices = &spill_reader.bucket_slices[bucket_id];

    let mut kmers_out = Vec::<u64>::new();
    let mut counts_out = Vec::<u16>::new();
    let mut n_total = 0u64;
    let mut n_below_min = 0u64;
    let mut n_above_max = 0u64;
    let max_store = counter_max.min(u16::MAX as u64);

    if slices.is_empty() {
        let (mem_iter, mem_len) = into_sorted_mem_iter(mem_bucket);
        if mem_len > 0 {
            let reserve_hint = if cutoff_min <= 1 {
                mem_len
            } else {
                mem_len / 4 + 1
            };
            kmers_out.reserve(reserve_hint);
            counts_out.reserve(reserve_hint);
            for (kmer, cnt) in mem_iter {
                n_total = n_total.saturating_add(cnt);
                if cnt < cutoff_min {
                    n_below_min += 1;
                } else if cnt > cutoff_max {
                    n_above_max += 1;
                } else {
                    kmers_out.push(kmer);
                    counts_out.push(cnt.min(max_store) as u16);
                }
            }
        }
    } else {
        let per_slice_buf =
            (BUCKET_READ_BUF_BUDGET / slices.len().max(1)).clamp(4 * 1024, 48 * 1024);
        let mut readers: Vec<SpillSliceReader<'_>> = Vec::with_capacity(slices.len());
        let mut initial_keys = Vec::with_capacity(slices.len().next_power_of_two());
        let mut head_counts = vec![0u64; slices.len()];
        for (idx, &slice) in slices.iter().enumerate() {
            let mut r = SpillSliceReader::new(spill_reader, slice, per_slice_buf)?;
            if let Some((kmer, count)) = r.read_next()? {
                initial_keys.push(Some(kmer));
                head_counts[idx] = count;
            } else {
                initial_keys.push(None);
            }
            readers.push(r);
        }
        let mut tree = LoserTree::new(initial_keys);
        let (mem_sorted_iter, _) = into_sorted_mem_iter(mem_bucket);
        let mut mem_iter = mem_sorted_iter.peekable();

        loop {
            let next_kmer = match (tree.peek_winner(), mem_iter.peek()) {
                (Some((_, hk)), Some(&(mk, _))) => Some(hk.min(mk)),
                (Some((_, hk)), None) => Some(hk),
                (None, Some(&(mk, _))) => Some(mk),
                (None, None) => None,
            };
            let Some(cur_k) = next_kmer else {
                break;
            };
            let mut sum_cnt = 0u64;
            while let Some((run_idx, hk)) = tree.peek_winner() {
                if hk != cur_k {
                    break;
                }
                sum_cnt = sum_cnt.saturating_add(head_counts[run_idx]);
                if let Some((nk, nc)) = readers[run_idx].read_next()? {
                    head_counts[run_idx] = nc;
                    tree.replace_winner(Some(nk));
                } else {
                    tree.replace_winner(None);
                }
            }
            while let Some(&(mk, mc)) = mem_iter.peek() {
                if mk != cur_k {
                    break;
                }
                sum_cnt = sum_cnt.saturating_add(mc);
                mem_iter.next();
            }

            n_total = n_total.saturating_add(sum_cnt);
            if sum_cnt < cutoff_min {
                n_below_min += 1;
            } else if sum_cnt > cutoff_max {
                n_above_max += 1;
            } else {
                kmers_out.push(cur_k);
                counts_out.push(sum_cnt.min(max_store) as u16);
            }
        }
    }

    let n_unique = kmers_out.len() as u64;
    let payload = encode_jxk_bucket_u16(&kmers_out, &counts_out)?;
    Ok(BucketEncodeResult {
        bucket_id,
        n_unique,
        n_total,
        n_below_min,
        n_above_max,
        payload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kmer::encode::{canonical_code, encode_kmer_u64};
    use crate::kmer::jxk::JxkFile;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::collections::BTreeMap;

    #[test]
    fn pure_rust_count_matches_naive_on_fastq_gz_and_multiline_fasta() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_count_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let fq_path = dir.join("reads.fq.gz");
        let fq_content = "@r1\nACGTACGTNNACGT\n+\nIIIIIIIIIIIIII\n@r2\nACGTACGT\n+\nIIIIIIII\n";
        {
            let mut enc = GzEncoder::new(File::create(&fq_path).unwrap(), Compression::default());
            enc.write_all(fq_content.as_bytes()).unwrap();
            enc.finish().unwrap();
        }

        let out_prefix = dir.join("sample1");
        let tmp_dir = dir.join("tmp1");
        fs::create_dir_all(tmp_dir.join("bucket_0000")).unwrap();
        let sentinel = tmp_dir.join("keep_me.txt");
        fs::write(&sentinel, b"do not delete").unwrap();
        let stale_run = tmp_dir.join("bucket_0000").join("run_000000.bin");
        fs::write(&stale_run, [0u8; 12]).unwrap();

        let stats = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![fq_path.to_string_lossy().into_owned()],
            output_prefix: out_prefix.to_string_lossy().into_owned(),
            tmp_dir: tmp_dir.to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 2,
            max_ram_gb: 2,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
            min_qual: 0,
            progress_callback: None,
            cancel: None,
        })
        .unwrap();

        assert_eq!(stats.n_sequences, 2);
        let mut expected = BTreeMap::<u64, u32>::new();
        for seq in ["ACGTACGT", "ACGT", "ACGTACGT"] {
            if seq.len() >= 5 {
                for w in seq.as_bytes().windows(5) {
                    let c = canonical_code(
                        encode_kmer_u64(std::str::from_utf8(w).unwrap()).unwrap(),
                        5,
                    );
                    *expected.entry(c).or_insert(0) += 1;
                }
            }
        }

        let reader = JxkFile::open(&stats.output_path).unwrap();
        assert_eq!(reader.header.n_unique_kmers, expected.len() as u64);
        let mut observed = BTreeMap::<u64, u32>::new();
        let mut kmers = Vec::new();
        let mut counts = Vec::new();
        for b in 0..reader.header.n_buckets() {
            reader.read_bucket(b, &mut kmers, &mut counts).unwrap();
            for (&k, &c) in kmers.iter().zip(counts.iter()) {
                observed.insert(k, c);
            }
        }
        assert_eq!(observed, expected);
        assert!(
            sentinel.is_file(),
            "caller file in tmp_dir must be preserved"
        );
        assert!(
            stale_run.is_file(),
            "stale run outside isolated subdir must not be deleted or read"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn forced_spill_and_merge_across_buffer_boundaries_succeeds() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_spill_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        // Multi-bucket delta-varint spill files with non-zero offsets and >48 KiB slices,
        // read through bounded FD cache (max_open_files = 2 < 3 spill files).
        let entries_per_run = 30_000u64;
        let spill_store = SpillStore::new(&dir, 3);
        let b0_r0: Vec<(u64, u64)> = (0..entries_per_run).map(|i| (i * 2, 1)).collect();
        let b1_r0: Vec<(u64, u64)> = (0..200u64).map(|i| (100_000 + i, 4)).collect();
        let b2_r0: Vec<(u64, u64)> = (0..150u64).map(|i| (200_000 + i, 2)).collect();

        let b0_r1: Vec<(u64, u64)> = (0..entries_per_run).map(|i| (i * 2 + 1, 2)).collect();
        let b1_r1: Vec<(u64, u64)> = (0..200u64).map(|i| (100_000 + i, 5)).collect();
        let b2_r1: Vec<(u64, u64)> = Vec::new();

        let b0_r2: Vec<(u64, u64)> = (0..entries_per_run).map(|i| (i * 2, 3)).collect();
        let b1_r2: Vec<(u64, u64)> = Vec::new();
        let b2_r2: Vec<(u64, u64)> = (0..150u64).map(|i| (200_000 + i, 7)).collect();

        spill_store
            .write_buckets_spill(&[b0_r0, b1_r0, b2_r0])
            .unwrap();
        spill_store
            .write_buckets_spill(&[b0_r1, b1_r1, b2_r1])
            .unwrap();
        spill_store
            .write_buckets_spill(&[b0_r2, b1_r2, b2_r2])
            .unwrap();
        fs::write(dir.join("._spill_999999.bin"), [0u8; 4096]).unwrap();

        let (spill_reader, spilled_bytes) = spill_store.into_reader_with_fd_cap(2).unwrap();
        assert!(spill_reader.direct_files.is_none());
        assert_eq!(spill_reader.paths.len(), 3);
        // Verify delta-varint slices exceed the 48 KiB read buffer while staying far smaller than 12 B/entry.
        assert!(spill_reader.bucket_slices[0][0].byte_len > 48 * 1024);
        assert!(spilled_bytes < (3 * entries_per_run + 400 + 300) * 6);
        assert!(!dir.join("bucket_0000").exists());
        assert!(spill_reader.bucket_slices[1][0].offset > 0);
        assert!(spill_reader.bucket_slices[2][0].offset > spill_reader.bucket_slices[1][0].offset);

        let res0 =
            finalize_bucket(0, MemBucket::default(), &spill_reader, 1, 1_000_000, 65_535).unwrap();
        assert_eq!(res0.n_unique, 2 * entries_per_run);
        assert_eq!(res0.n_total, 6 * entries_per_run);

        let res1 =
            finalize_bucket(1, MemBucket::default(), &spill_reader, 1, 1_000_000, 65_535).unwrap();
        assert_eq!(res1.n_unique, 200);
        assert_eq!(res1.n_total, 200 * (4 + 5));

        let res2 =
            finalize_bucket(2, MemBucket::default(), &spill_reader, 1, 1_000_000, 65_535).unwrap();
        assert_eq!(res2.n_unique, 150);
        assert_eq!(res2.n_total, 150 * (2 + 7));

        drop(spill_reader);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn radix_sort_u64_matches_std_sort_across_sizes_and_bit_widths() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut scratch = Vec::new();
        for &(len, mask, varying_bytes) in &[
            (0usize, u64::MAX, 8usize),
            (1, u64::MAX, 8),
            (2048, (1u64 << 52) - 1, 7),
            (2049, (1u64 << 52) - 1, 7),
            (10_000, (1u64 << 32) - 1, 4),
            (10_000, (1u64 << 52) - 1, 7),
            (5_000, u64::MAX, 8),
        ] {
            let prefix = if mask < u64::MAX { (0x155u64) << 52 } else { 0 };
            let mut data: Vec<u64> = (0..len)
                .map(|i| {
                    if i % 7 == 0 {
                        prefix | (42 & mask)
                    } else {
                        prefix | (next_u64() & mask)
                    }
                })
                .collect();
            let mut expected = data.clone();
            expected.sort_unstable();
            radix_sort_u64(&mut data, &mut scratch, varying_bytes);
            assert_eq!(data, expected, "radix_sort_u64 mismatch for len={len}");
        }
    }

    #[test]
    fn spill_reader_enforces_strict_fd_cap_under_concurrency() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_fdcap_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let spill_store = SpillStore::new(&dir, 4);
        for run in 0..4u64 {
            let buckets: Vec<Vec<(u64, u64)>> = (0..4u64)
                .map(|b| (0..1_000u64).map(|i| (b * 100_000 + i, run + 1)).collect())
                .collect();
            spill_store.write_buckets_spill(&buckets).unwrap();
        }

        // Only 1 open FD slot shared across 4 spill files and 4 concurrent worker threads.
        let (spill_reader, _) = spill_store.into_reader_with_fd_cap(1).unwrap();
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let results: Vec<BucketEncodeResult> = pool
            .install(|| {
                (0..4usize)
                    .into_par_iter()
                    .map(|b| {
                        finalize_bucket(
                            b,
                            MemBucket::default(),
                            &spill_reader,
                            1,
                            1_000_000,
                            65_535,
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .unwrap();

        for res in results {
            assert_eq!(res.n_unique, 1_000);
            assert_eq!(res.n_total, 1_000 * (1 + 2 + 3 + 4));
        }

        drop(spill_reader);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn malformed_fastq_is_rejected() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_badfq_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let bad_plus = dir.join("bad_plus.fq");
        fs::write(&bad_plus, "@r1\nACGTACGT\nNOT_PLUS\nIIIIIIII\n").unwrap();
        let err1 = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![bad_plus.to_string_lossy().into_owned()],
            output_prefix: dir.join("out1").to_string_lossy().into_owned(),
            tmp_dir: dir.to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 1,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
            min_qual: 0,
            progress_callback: None,
            cancel: None,
        });
        assert!(err1.is_err(), "FASTQ without '+' line must fail");

        let bad_qual = dir.join("bad_qual.fq");
        fs::write(&bad_qual, "@r1\nACGTACGT\n+\nIII\n").unwrap();
        let err2 = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![bad_qual.to_string_lossy().into_owned()],
            output_prefix: dir.join("out2").to_string_lossy().into_owned(),
            tmp_dir: dir.to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 1,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
            min_qual: 0,
            progress_callback: None,
            cancel: None,
        });
        assert!(
            err2.is_err(),
            "FASTQ with mismatched quality length must fail"
        );

        let oversized_qual = dir.join("oversized_qual.fq");
        let mut oversized = Vec::with_capacity(2 * 1024 * 1024 + 32);
        oversized.extend_from_slice(b"@r1\nACGT\n+\n");
        oversized.resize(oversized.len() + 2 * 1024 * 1024, b'I');
        oversized.push(b'\n');
        fs::write(&oversized_qual, &oversized).unwrap();
        for &(threads, min_qual) in &[(1usize, 0u8), (1, 20), (4, 20)] {
            let err = run_kmer_count_checked(KmerCountArgs {
                input_files: vec![oversized_qual.to_string_lossy().into_owned()],
                output_prefix: dir
                    .join(format!("out_over_{threads}_{min_qual}"))
                    .to_string_lossy()
                    .into_owned(),
                tmp_dir: dir.to_string_lossy().into_owned(),
                kmer_len: 4,
                threads,
                max_ram_gb: 1,
            max_ram_bytes: None,
                cutoff_min: 1,
                cutoff_max: 1_000_000,
                counter_max: 65_535,
                canonical: true,
                input_type: "fastq".to_string(),
                min_qual,
                progress_callback: None,
                cancel: None,
            });
            assert!(
                err.is_err(),
                "oversized quality line must return Err without panicking (threads={threads}, min_qual={min_qual})"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fasta_overlap_split_preserves_exact_kmers_and_seq_count() {
        let fasta = b">chr1\nACGTACGTNN\nTTGGCCAACC\nGATTACA\n>chr2\nACGTACGT\n";
        let mut cursor = std::io::Cursor::new(&fasta[..]);
        let mut carry = FastaChunkCarry::default();
        let mut seqs = SeqChunk::new();
        let mut total_seqs = 0u64;
        let mut raw_buckets: Vec<Vec<u64>> = (0..16).map(|_| Vec::new()).collect();
        let k = 5u32;
        let overlap = (k - 1) as usize;
        loop {
            let (has_data, n_new) = read_sequence_chunk(
                &mut cursor,
                SeqFormat::Fasta,
                &mut carry,
                10,
                8,
                overlap,
                0,
                &mut seqs,
            )
            .unwrap();
            if !has_data {
                break;
            }
            total_seqs += n_new;
            for idx in 0..seqs.len() {
                let _ = extract_kmers_into_buckets(seqs.seq(idx), k, true, 4, &mut raw_buckets);
            }
        }
        assert_eq!(total_seqs, 2);

        let mut observed = BTreeMap::<u64, u64>::new();
        for bucket in &mut raw_buckets {
            for (code, cnt) in aggregate_raw_codes(bucket) {
                *observed.entry(code).or_insert(0) += cnt;
            }
        }

        let mut expected = BTreeMap::<u64, u64>::new();
        for seq in ["ACGTACGT", "TTGGCCAACCGATTACA", "ACGTACGT"] {
            for w in seq.as_bytes().windows(5) {
                let c =
                    canonical_code(encode_kmer_u64(std::str::from_utf8(w).unwrap()).unwrap(), 5);
                *expected.entry(c).or_insert(0) += 1;
            }
        }
        assert_eq!(observed, expected);
    }

    #[test]
    fn single_line_unwrapped_fasta_streams_with_bounded_segments() {
        let single_line = b">chr1\nACGTACGTNNTTGGCCAACCGATTACA\n";
        for k in [1u32, 5u32, 31u32] {
            let mut cursor = std::io::Cursor::new(&single_line[..]);
            let mut carry = FastaChunkCarry::default();
            let mut seqs = SeqChunk::new();
            let mut total_seqs = 0u64;
            let mut raw_buckets: Vec<Vec<u64>> = (0..16).map(|_| Vec::new()).collect();
            let overlap = (k - 1) as usize;
            loop {
                let (has_data, n_new) = read_sequence_chunk(
                    &mut cursor,
                    SeqFormat::Fasta,
                    &mut carry,
                    10,
                    8,
                    overlap,
                    0,
                    &mut seqs,
                )
                .unwrap();
                if !has_data {
                    break;
                }
                total_seqs += n_new;
                for idx in 0..seqs.len() {
                    let seg = seqs.seq(idx);
                    assert!(seg.len() <= (8usize).max(overlap + 1));
                    let _ = extract_kmers_into_buckets(seg, k, true, 4, &mut raw_buckets);
                }
            }
            assert_eq!(total_seqs, 1);

            let mut observed = BTreeMap::<u64, u64>::new();
            for bucket in &mut raw_buckets {
                for (code, cnt) in aggregate_raw_codes(bucket) {
                    *observed.entry(code).or_insert(0) += cnt;
                }
            }

            let mut expected = BTreeMap::<u64, u64>::new();
            for seq in ["ACGTACGT", "TTGGCCAACCGATTACA"] {
                if seq.len() >= k as usize {
                    for w in seq.as_bytes().windows(k as usize) {
                        let c = canonical_code(
                            encode_kmer_u64(std::str::from_utf8(w).unwrap()).unwrap(),
                            k,
                        );
                        *expected.entry(c).or_insert(0) += 1;
                    }
                }
            }
            assert_eq!(observed, expected, "mismatch for k={k}");
        }
    }

    #[test]
    fn bgzf_parallel_reader_matches_standard_gzip() {
        fn make_bgzf_block(payload: &[u8]) -> Vec<u8> {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(payload).unwrap();
            let raw = enc.finish().unwrap();
            assert!(raw.len() >= 18 && raw[0] == 0x1F && raw[1] == 0x8B && raw[3] == 0);
            let total_size = raw.len() + 8;
            let bsize = (total_size - 1) as u16;
            let mut out = Vec::with_capacity(total_size);
            out.extend_from_slice(&raw[..10]);
            out[3] |= 0x04; // FEXTRA
            out.extend_from_slice(&6u16.to_le_bytes()); // XLEN = 6
            out.extend_from_slice(&[b'B', b'C']);
            out.extend_from_slice(&2u16.to_le_bytes()); // SLEN = 2
            out.extend_from_slice(&bsize.to_le_bytes());
            out.extend_from_slice(&raw[10..]);
            assert_eq!(parse_bgzf_block_size(&out), Some(total_size));
            out
        }

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_bgzf_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let bgzf_path = dir.join("reads.bgzf.fq.gz");
        let mut bgzf_bytes = Vec::new();
        bgzf_bytes.extend_from_slice(&make_bgzf_block(b"@r1\nACGTACGTNN\n+\nIIIIIIIIII\n"));
        bgzf_bytes.extend_from_slice(&make_bgzf_block(b"@r2\nACGTACGT\n+\nIIIIIIII\n"));
        bgzf_bytes.extend_from_slice(&make_bgzf_block(b"")); // standard empty BGZF EOF block
        fs::write(&bgzf_path, &bgzf_bytes).unwrap();

        let stats = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![bgzf_path.to_string_lossy().into_owned()],
            output_prefix: dir.join("bgzf_out").to_string_lossy().into_owned(),
            tmp_dir: dir.join("tmp").to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 4,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
            min_qual: 0,
            progress_callback: None,
            cancel: None,
        })
        .unwrap();

        assert_eq!(stats.n_sequences, 2);
        assert_eq!(stats.n_total_kmers, 8);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concatenated_bgzf_and_plain_gzip_matches_across_thread_counts() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_mixed_gz_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        // Member 1: valid BGZF block
        let mut enc1 = GzEncoder::new(Vec::new(), Compression::default());
        enc1.write_all(b"@r1\nACGTACGTNN\n+\nIIIIIIIIII\n").unwrap();
        let raw1 = enc1.finish().unwrap();
        let total_size = raw1.len() + 8;
        let bsize = (total_size - 1) as u16;
        let mut mixed = Vec::with_capacity(total_size + 128);
        mixed.extend_from_slice(&raw1[..10]);
        mixed[3] |= 0x04;
        mixed.extend_from_slice(&6u16.to_le_bytes());
        mixed.extend_from_slice(&[b'B', b'C']);
        mixed.extend_from_slice(&2u16.to_le_bytes());
        mixed.extend_from_slice(&bsize.to_le_bytes());
        mixed.extend_from_slice(&raw1[10..]);

        // Member 2: standard non-BGZF gzip stream
        let mut enc2 = GzEncoder::new(Vec::new(), Compression::default());
        enc2.write_all(b"@r2\nACGTACGT\n+\nIIIIIIII\n").unwrap();
        mixed.extend_from_slice(&enc2.finish().unwrap());

        let mixed_path = dir.join("mixed.fq.gz");
        fs::write(&mixed_path, &mixed).unwrap();

        let s1 = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![mixed_path.to_string_lossy().into_owned()],
            output_prefix: dir.join("out_t1").to_string_lossy().into_owned(),
            tmp_dir: dir.join("tmp1").to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 1,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
            min_qual: 0,
            progress_callback: None,
            cancel: None,
        })
        .unwrap();

        let s4 = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![mixed_path.to_string_lossy().into_owned()],
            output_prefix: dir.join("out_t4").to_string_lossy().into_owned(),
            tmp_dir: dir.join("tmp4").to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 4,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
            min_qual: 0,
            progress_callback: None,
            cancel: None,
        })
        .unwrap();

        assert_eq!(s1.n_sequences, 2);
        assert_eq!(s1.n_total_kmers, 8);
        assert_eq!(s4.n_sequences, s1.n_sequences);
        assert_eq!(s4.n_total_kmers, s1.n_total_kmers);
        assert_eq!(
            fs::read(&s1.output_path).unwrap(),
            fs::read(&s4.output_path).unwrap()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fastq_min_qual_masks_low_quality_bases_and_preserves_high_quality_windows() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_minqual_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        // 'I' = Q40 (ASCII 73), '!' = Q0 (ASCII 33), '5' = Q20 (ASCII 53)
        // Read 1 (CRLF): ACGTACGT with Q40,Q40,Q40,Q40,Q40,Q0,Q40,Q40 -> splits into "ACGTA" (1 5-mer) + "GT" (0)
        // Read 2 (LF):   TTTTTCCC with Q20 everywhere -> 4 5-mers at min_qual=20, 0 at min_qual=21
        let fq_path = dir.join("qual.fq");
        fs::write(
            &fq_path,
            "@r1\r\nACGTACGT\r\n+\r\nIIIII!II\r\n@r2\nTTTTTCCC\n+\n55555555\n",
        )
        .unwrap();

        let s0 = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![fq_path.to_string_lossy().into_owned()],
            output_prefix: dir.join("q0").to_string_lossy().into_owned(),
            tmp_dir: dir.join("tmp0").to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 2,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "fastq".to_string(),
            min_qual: 0,
            progress_callback: None,
            cancel: None,
        })
        .unwrap();
        assert_eq!(s0.n_sequences, 2);
        assert_eq!(s0.n_total_kmers, 8);

        let s20 = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![fq_path.to_string_lossy().into_owned()],
            output_prefix: dir.join("q20").to_string_lossy().into_owned(),
            tmp_dir: dir.join("tmp20").to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 2,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "fastq".to_string(),
            min_qual: 20,
            progress_callback: None,
            cancel: None,
        })
        .unwrap();
        assert_eq!(s20.n_sequences, 2);
        assert_eq!(s20.n_total_kmers, 5); // 1 from r1 ("ACGTA") + 4 from r2

        let s21 = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![fq_path.to_string_lossy().into_owned()],
            output_prefix: dir.join("q21").to_string_lossy().into_owned(),
            tmp_dir: dir.join("tmp21").to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 2,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "fastq".to_string(),
            min_qual: 21,
            progress_callback: None,
            cancel: None,
        })
        .unwrap();
        assert_eq!(s21.n_sequences, 2);
        assert_eq!(s21.n_total_kmers, 1); // only "ACGTA" from r1

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn packed_bucket_table_handles_overflow_grow_and_delta_spill_exact() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_packed_table_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let bucket_bits = JXK_DEFAULT_BUCKET_BITS;
        let (bucket_shift, _) = bucket_shift_and_mask(31, bucket_bits);
        let bucket_id = 5usize;
        let bucket_prefix = (bucket_id as u64) << bucket_shift;
        let max_suffix = (1u64 << bucket_shift) - 1;

        // Round 1: insert 3,000 unique suffixes across all 16 sub-tables plus >65,535x
        // high-copy suffixes (suffix=0 and max_suffix) to exercise 16-bit -> u64 overflow.
        let mut table = PackedBucketTable::new(bucket_shift);
        let mut expected = BTreeMap::<u64, u64>::new();
        for _ in 0..70_000u64 {
            table.insert_suffix(0);
            *expected.entry(bucket_prefix).or_insert(0) += 1;
            table.insert_suffix(max_suffix);
            *expected.entry(bucket_prefix | max_suffix).or_insert(0) += 1;
        }
        // Directly push suffix=0 past u32::MAX to verify 64-bit overflow carries through spill.
        let extra_above_u32 = u64::from(u32::MAX) + 34 - 70_000;
        *table.subs[0].overflow.get_mut(&0).unwrap() += extra_above_u32;
        *expected.entry(bucket_prefix).or_insert(0) += extra_above_u32;
        for i in 1..=3_000u64 {
            let s = (i.wrapping_mul(2654435761) & max_suffix).max(1);
            let reps = (i % 7) + 1;
            for _ in 0..reps {
                table.insert_suffix(s);
            }
            *expected.entry(bucket_prefix | s).or_insert(0) += reps;
        }

        let mut scratch = Vec::new();
        let spill_bytes = table.drain_into_delta_varint(bucket_prefix, &mut scratch);
        assert_eq!(table.total_len(), 0);
        assert_eq!(table.total_slots(), 0);

        let spill_store = SpillStore::new(&dir, 1usize << bucket_bits);
        let mut encoded = vec![Vec::new(); 1usize << bucket_bits];
        encoded[bucket_id] = spill_bytes;
        spill_store
            .write_preencoded_buckets_spill(&encoded)
            .unwrap();
        let (spill_reader, _) = spill_store.into_reader().unwrap();

        // Round 2: keep a second batch in memory (overlapping with Round 1) and merge in Stage 2.
        for _ in 0..4_200u64 {
            table.insert_suffix(0);
            *expected.entry(bucket_prefix).or_insert(0) += 1;
        }
        for i in 2_500..=4_000u64 {
            let s = (i.wrapping_mul(2654435761) & max_suffix).max(1);
            table.insert_suffix(s);
            *expected.entry(bucket_prefix | s).or_insert(0) += 1;
        }

        let res = finalize_bucket(
            bucket_id,
            MemBucket::Packed {
                table,
                bucket_prefix,
            },
            &spill_reader,
            2,
            u64::MAX,
            65_535,
        )
        .unwrap();

        let expected_kept: u64 = expected.values().filter(|&&c| c >= 2).count() as u64;
        let expected_total: u64 = expected.values().copied().sum();
        assert_eq!(res.n_unique, expected_kept);
        assert_eq!(res.n_total, expected_total);

        drop(spill_reader);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kmer_count_reports_per_file_stage1_bytes_and_stage2_buckets() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmer_progress_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let fa_path = dir.join("genome.fa");
        fs::write(&fa_path, ">c1\nACGTACGTACGT\n").unwrap();
        let fq_path = dir.join("reads_R1.fq.gz");
        {
            let mut enc = GzEncoder::new(File::create(&fq_path).unwrap(), Compression::default());
            enc.write_all(b"@r1\nACGTACGTACGT\n+\nIIIIIIIIIIII\n")
                .unwrap();
            enc.finish().unwrap();
        }
        let fa_size = fs::metadata(&fa_path).unwrap().len();
        let fq_size = fs::metadata(&fq_path).unwrap().len();

        let events = Arc::new(Mutex::new(Vec::<(usize, usize, u64, u64)>::new()));
        let events_cb = Arc::clone(&events);
        let cb: KmerCountProgressFn = Arc::new(move |stage, item_idx, done, total| {
            events_cb
                .lock()
                .unwrap()
                .push((stage, item_idx, done, total));
            Ok(())
        });

        let stats = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![
                fa_path.to_string_lossy().into_owned(),
                fq_path.to_string_lossy().into_owned(),
            ],
            output_prefix: dir.join("out").to_string_lossy().into_owned(),
            tmp_dir: dir.join("tmp").to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 4,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
            min_qual: 0,
            progress_callback: Some(cb),
            cancel: None,
        })
        .unwrap();
        assert_eq!(stats.n_sequences, 2);

        let log = events.lock().unwrap();
        let s1_f0: Vec<(u64, u64)> = log
            .iter()
            .filter(|e| e.0 == 1 && e.1 == 0)
            .map(|e| (e.2, e.3))
            .collect();
        let s1_f1: Vec<(u64, u64)> = log
            .iter()
            .filter(|e| e.0 == 1 && e.1 == 1)
            .map(|e| (e.2, e.3))
            .collect();
        let s2: Vec<(u64, u64)> = log
            .iter()
            .filter(|e| e.0 == 2 && e.1 == 0)
            .map(|e| (e.2, e.3))
            .collect();
        assert_eq!(s1_f0.first().copied(), Some((0, fa_size)));
        assert_eq!(s1_f0.last().copied(), Some((fa_size, fa_size)));
        assert_eq!(s1_f1.first().copied(), Some((0, fq_size)));
        assert_eq!(s1_f1.last().copied(), Some((fq_size, fq_size)));
        let n_buckets = 1u64 << JXK_DEFAULT_BUCKET_BITS;
        assert_eq!(s2.first().copied(), Some((0, n_buckets)));
        assert_eq!(s2.last().copied(), Some((n_buckets, n_buckets)));

        // Pre-set cooperative cancel flag must abort before writing output and clean up temp dir.
        let cancel_tmp = dir.join("cancel_tmp");
        let cancel_out = dir.join("cancel_out");
        let cancel_flag = Arc::new(AtomicBool::new(true));
        let err = run_kmer_count_checked(KmerCountArgs {
            input_files: vec![fa_path.to_string_lossy().into_owned()],
            output_prefix: cancel_out.to_string_lossy().into_owned(),
            tmp_dir: cancel_tmp.to_string_lossy().into_owned(),
            kmer_len: 5,
            threads: 2,
            max_ram_gb: 1,
            max_ram_bytes: None,
            cutoff_min: 1,
            cutoff_max: 1_000_000,
            counter_max: 65_535,
            canonical: true,
            input_type: "auto".to_string(),
            min_qual: 0,
            progress_callback: None,
            cancel: Some(cancel_flag),
        })
        .unwrap_err();
        assert!(err.to_string().contains("interrupted"));
        assert!(!resolve_jxk_path(cancel_out.to_string_lossy().as_ref()).exists());
        assert!(fs::read_dir(&cancel_tmp).unwrap().next().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipelined_budget_scales_proportionally_under_tight_ram_limit() {
        let tight = plan_pipelined_budget(64 << 20, 2, 1, 1024);
        assert!(tight.table_ram_budget <= (24 << 20));
        assert!(tight.raw_flush_limit < 1_000_000);
        assert!(tight.chunk_bytes <= tight.raw_flush_limit);
        assert!(tight.reader_buf_bytes < (4 << 20));
        assert_eq!(tight.chunk_chan_cap, 1);
        assert_eq!(tight.spill_chan_cap, 1);
        assert!(tight.spill_chunk_buckets <= 16);
        assert!(tight.spill_writer_buf_bytes < (4 << 20));

        let large = plan_pipelined_budget(8usize << 30, 8, 1, 1024);
        assert!(large.table_ram_budget >= (2usize << 30));
        assert!(large.raw_flush_limit >= 10_000_000);
        assert_eq!(large.chunk_bytes, 8 << 20);
        assert_eq!(large.spill_chunk_buckets, 64);
        assert_eq!(large.spill_writer_buf_bytes, 4 << 20);
    }

    #[test]
    fn pipelined_tight_budget_enforces_raw_and_table_high_watermarks() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!(
            "jx_kmer_watermark_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        let fa_path = dir.join("rand_3mb.fa");
        {
            let mut f = BufWriter::new(File::create(&fa_path).unwrap());
            let bases = [b'A', b'C', b'G', b'T'];
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            let mut seq = vec![0u8; 100_000];
            for s in 0..30usize {
                writeln!(f, ">seq_{s}").unwrap();
                for b in &mut seq {
                    state ^= state >> 12;
                    state ^= state << 25;
                    state ^= state >> 27;
                    let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
                    *b = bases[(x >> 62) as usize];
                }
                f.write_all(&seq).unwrap();
                f.write_all(b"\n").unwrap();
            }
            f.flush().unwrap();
        }

        let bucket_bits = JXK_DEFAULT_BUCKET_BITS;
        let n_buckets = 1usize << bucket_bits;
        let budget = plan_pipelined_budget(64 << 20, 2, 1, n_buckets);
        let spill_store =
            SpillStore::with_writer_buf_bytes(&dir, n_buckets, budget.spill_writer_buf_bytes);
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let n_sequences = AtomicU64::new(0);
        let file_totals = vec![fs::metadata(&fa_path).unwrap().len()];
        let file_bytes = vec![Arc::new(AtomicU64::new(0))];
        let cancel = AtomicBool::new(false);
        let mut hw = PipelinedHighWatermarks::default();

        let _buckets = count_files_pipelined_inner(
            &[fa_path.to_string_lossy().into_owned()],
            "fa",
            29,
            true,
            0,
            bucket_bits,
            budget,
            &spill_store,
            &n_sequences,
            &pool,
            &file_bytes,
            &file_totals,
            &cancel,
            Some(&mut hw),
        )
        .unwrap();

        assert_eq!(n_sequences.load(AtomicOrdering::Relaxed), 30);
        assert!(hw.flush_count >= 4, "expected >=4 flushes, got {}", hw.flush_count);
        assert!(
            hw.peak_raw_buffered <= budget.raw_flush_limit,
            "peak_raw_buffered {} exceeded raw_flush_limit {}",
            hw.peak_raw_buffered,
            budget.raw_flush_limit
        );
        assert!(hw.spill_count >= 1, "expected >=1 spill under 64 MiB budget");
        assert!(
            hw.peak_table_bytes <= (budget.table_ram_budget * 3) / 2,
            "peak_table_bytes {} exceeded 1.5x table_ram_budget {}",
            hw.peak_table_bytes,
            budget.table_ram_budget
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
