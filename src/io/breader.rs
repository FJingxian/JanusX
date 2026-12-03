use crate::bincore::parse_bin01_header;
use crate::bstats::{apply_tail_mask, tail_mask, words_for_samples};
use crate::gload::{load_file_owned_range_exact, mmap_readonly_file};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

pub fn load_bin01_as_u64_words(
    path: &str,
    ctx: &str,
) -> Result<(Vec<u64>, usize, usize, usize), String> {
    let file = File::open(path).map_err(|e| format!("{ctx}: failed to open {path}: {e}"))?;
    let mmap = unsafe { Mmap::map(&file) }
        .map_err(|e| format!("{ctx}: failed to mmap {}: {}", path, e))?;
    let (n_rows, n_samples, row_bytes, data_offset) = parse_bin01_header(&mmap[..], ctx)?;

    let row_words = words_for_samples(n_samples);
    let total_words = n_rows
        .checked_mul(row_words)
        .ok_or_else(|| format!("{ctx}: n_rows * row_words overflow"))?;
    let mut bits_flat = vec![0u64; total_words];

    let mask = tail_mask(n_samples);
    for r in 0..n_rows {
        let src_start = data_offset
            .checked_add(
                r.checked_mul(row_bytes)
                    .ok_or_else(|| format!("{ctx}: row byte offset overflow"))?,
            )
            .ok_or_else(|| format!("{ctx}: row byte offset overflow"))?;
        let src_end = src_start
            .checked_add(row_bytes)
            .ok_or_else(|| format!("{ctx}: row byte end overflow"))?;
        let src = &mmap[src_start..src_end];

        let dst_start = r
            .checked_mul(row_words)
            .ok_or_else(|| format!("{ctx}: row word offset overflow"))?;
        let dst = &mut bits_flat[dst_start..dst_start + row_words];

        for w in 0..row_words {
            let b0 = w * 8;
            if b0 >= row_bytes {
                break;
            }
            let b1 = (b0 + 8).min(row_bytes);
            let mut buf = [0u8; 8];
            let n = b1 - b0;
            buf[..n].copy_from_slice(&src[b0..b1]);
            dst[w] = u64::from_le_bytes(buf);
        }
        apply_tail_mask(dst, mask);
    }

    Ok((bits_flat, row_words, n_rows, n_samples))
}

/// Read only the dimensions of a marker-major BIN01 file.
///
/// Candidate-only consumers use this instead of materializing every marker
/// row merely to learn the full marker count and packed row width.
pub fn gather_rows_by_indices(
    bits_flat: &[u64],
    row_words: usize,
    row_indices: &[usize],
    ctx: &str,
) -> Result<Vec<u64>, String> {
    if row_words == 0 {
        return Err(format!("{ctx}: row_words must be > 0"));
    }
    if row_indices.is_empty() {
        return Ok(Vec::new());
    }
    let n_rows_all = bits_flat.len() / row_words;
    let total_words = row_indices
        .len()
        .checked_mul(row_words)
        .ok_or_else(|| format!("{ctx}: output size overflow"))?;
    let mut out = vec![0u64; total_words];
    for (dst_r, &src_r) in row_indices.iter().enumerate() {
        if src_r >= n_rows_all {
            return Err(format!(
                "{ctx}: row index out of range: {} (n_rows={})",
                src_r, n_rows_all
            ));
        }
        let src_start = src_r
            .checked_mul(row_words)
            .ok_or_else(|| format!("{ctx}: source offset overflow"))?;
        let dst_start = dst_r
            .checked_mul(row_words)
            .ok_or_else(|| format!("{ctx}: target offset overflow"))?;
        out[dst_start..dst_start + row_words]
            .copy_from_slice(&bits_flat[src_start..src_start + row_words]);
    }
    Ok(out)
}

pub fn gather_rows_by_range(
    bits_flat: &[u64],
    row_words: usize,
    row_start: usize,
    row_end: usize,
    ctx: &str,
) -> Result<Vec<u64>, String> {
    if row_end <= row_start {
        return Ok(Vec::new());
    }
    let n_rows_all = bits_flat.len() / row_words;
    if row_end > n_rows_all {
        return Err(format!(
            "{ctx}: row range out of bounds: [{row_start}, {row_end}) vs n_rows={n_rows_all}"
        ));
    }
    let st = row_start
        .checked_mul(row_words)
        .ok_or_else(|| format!("{ctx}: row range start overflow"))?;
    let ed = row_end
        .checked_mul(row_words)
        .ok_or_else(|| format!("{ctx}: row range end overflow"))?;
    Ok(bits_flat[st..ed].to_vec())
}

pub fn load_bin01_packed_payload_owned(
    path: &str,
    ctx: &str,
) -> Result<(Vec<u8>, usize, usize, usize), String> {
    let path_ref = Path::new(path);
    let bytes =
        mmap_readonly_file(path_ref).map_err(|e| format!("{ctx}: failed to mmap {path}: {e}"))?;
    let (n_rows, n_samples, row_bytes, data_offset) = parse_bin01_header(&bytes, ctx)?;
    let payload_len = n_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("{ctx}: packed payload size overflow"))?;
    let _payload_end = data_offset
        .checked_add(payload_len)
        .ok_or_else(|| format!("{ctx}: packed payload end overflow"))?;
    Ok((
        load_file_owned_range_exact(path_ref, data_offset, payload_len)
            .map_err(|e| format!("{ctx}: {e}"))?,
        n_rows,
        n_samples,
        row_bytes,
    ))
}
