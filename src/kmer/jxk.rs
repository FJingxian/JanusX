use crate::gload::read_file_exact_at;
use anyhow::{bail, Context, Result};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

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

#[inline]
fn read_varint_u64(data: &[u8], pos: &mut usize) -> Result<u64> {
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
    let mut raw = Vec::with_capacity(kmers.len().saturating_mul(6));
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
        write_varint_u64(delta, &mut raw);
        prev = code;
    }
    for &c in counts {
        raw.extend_from_slice(&c.to_le_bytes());
    }
    let compressed = zstd::bulk::compress(&raw, JXK_ZSTD_LEVEL)
        .context("failed to zstd-compress .jxk bucket")?;
    Ok(compressed)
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
    let owned_raw;
    let raw: &[u8] = if zstd_compressed {
        let mut decoder = zstd::stream::read::Decoder::new(payload)
            .context("failed to open zstd decoder for .jxk bucket")?;
        let mut buf = Vec::with_capacity(n_kmers.saturating_mul(6));
        decoder
            .read_to_end(&mut buf)
            .context("failed to decompress .jxk bucket")?;
        owned_raw = buf;
        &owned_raw
    } else {
        payload
    };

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
        let mut payload = vec![0u8; comp_len];
        read_file_exact_at(&self.file, &mut payload, entry.offset).map_err(|err| {
            anyhow::anyhow!(
                "failed to read bucket {bucket_id} from {}: {err}",
                self.path.display()
            )
        })?;
        decode_jxk_bucket(
            &payload,
            n_kmers,
            self.header.counter_bytes,
            self.header.is_zstd_buckets(),
            kmers_out,
            counts_out,
        )?;
        Ok(n_kmers)
    }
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
}
