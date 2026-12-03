use crate::kmer::format::{BucketPartSummary, SampleEntry};
use crate::kmer::progress::ProgressFn;
use crate::pgen_writer::{assemble_pgen_fileset_from_parts, PgenBucketPart};
use anyhow::{bail, Context, Result};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

pub struct Stage3Config<'a> {
    pub out_dir: &'a Path,
    pub prefix: &'a str,
    pub tmp_dir: &'a Path,
    pub samples: &'a [SampleEntry],
    pub parts: &'a [BucketPartSummary],
    pub k: u32,
    pub progress_callback: Option<ProgressFn>,
    pub progress_total: u64,
}

#[derive(Clone, Debug)]
pub struct Stage3Summary {
    pub output_format: String,
    pub pgen_path: PathBuf,
    pub pvar_path: PathBuf,
    pub psam_path: PathBuf,
    pub n_samples: u64,
    pub n_kmers: u64,
    pub bytes_per_col: u64,
    pub k: u32,
}

pub fn run_stage3(config: &Stage3Config<'_>) -> Result<Stage3Summary> {
    let total_kmers = config.parts.iter().map(|part| part.n_kmers).sum::<u64>();
    if total_kmers == 0 {
        bail!("no k-mers survived filters; final matrix would be empty");
    }

    fs::create_dir_all(config.out_dir)
        .with_context(|| format!("failed to create output dir: {}", config.out_dir.display()))?;

    let prefix = config.out_dir.join(config.prefix);
    let sample_ids = config
        .samples
        .iter()
        .map(|sample| sample.sample_id.clone())
        .collect::<Vec<_>>();
    let bytes_per_col = config.samples.len().div_ceil(8);
    let mut progress_done = 0u64;

    let bucket_parts = config
        .parts
        .iter()
        .map(|part| PgenBucketPart {
            n_variants: part.n_kmers as usize,
            records_path: Path::new(&part.pgen_records_part),
            types_path: Path::new(&part.pgen_types_part),
            lengths_path: Path::new(&part.pgen_lengths_part),
            max_record_len: part.pgen_max_record_len,
            max_record_type: part.pgen_max_record_type,
        })
        .collect::<Vec<_>>();
    let mut row_idx = 0u64;
    let mut line_buf = Vec::with_capacity(64);
    let mut read_buf = vec![0u8; 64 * 1024];
    assemble_pgen_fileset_from_parts(&prefix, &sample_ids, &bucket_parts, false, |pvar| {
        for part in config.parts.iter() {
            let mut bkmer = BufReader::with_capacity(
                256 * 1024,
                File::open(&part.bkmer_part)
                    .map_err(|e| format!("failed to open {}: {e}", part.bkmer_part))?,
            );
            let mut rem = part.n_kmers as usize;
            while rem > 0 {
                let take = rem.min(read_buf.len() / 8);
                let byte_len = take * 8;
                bkmer
                    .read_exact(&mut read_buf[..byte_len])
                    .map_err(|e| format!("read {}: {e}", part.bkmer_part))?;
                for chunk in read_buf[..byte_len].chunks_exact(8) {
                    let code = u64::from_le_bytes(chunk.try_into().unwrap());
                    row_idx += 1;
                    line_buf.clear();
                    line_buf.extend_from_slice(b"0\t");
                    push_u64_ascii(&mut line_buf, row_idx);
                    line_buf.push(b'\t');
                    append_compact_kmer_id(&mut line_buf, config.k, code);
                    line_buf.extend_from_slice(b"\tA\tG\tPR\n");
                    pvar.write_all(&line_buf)
                        .map_err(|e| format!("write pvar row: {e}"))?;
                }
                rem -= take;
            }
            emit_progress_tick(config, &mut progress_done, 1).map_err(|e| e.to_string())?;
        }
        Ok(())
    })
    .map_err(anyhow::Error::msg)?;
    emit_progress_tick(config, &mut progress_done, 1)?;
    if row_idx != total_kmers {
        bail!(
            "pfile row count mismatch: wrote {}, expected {}",
            row_idx,
            total_kmers
        );
    }
    fs::write(config.tmp_dir.join("stage3.done"), b"done\n")
        .context("failed to write stage3 marker")?;
    let pgen_path = config.out_dir.join(format!("{}.pgen", config.prefix));
    let pvar_path = config.out_dir.join(format!("{}.pvar.zst", config.prefix));
    let psam_path = config.out_dir.join(format!("{}.psam", config.prefix));
    Ok(Stage3Summary {
        output_format: "pfile".to_string(),
        pgen_path,
        pvar_path,
        psam_path,
        n_samples: config.samples.len() as u64,
        n_kmers: total_kmers,
        bytes_per_col: bytes_per_col as u64,
        k: config.k,
    })
}

#[inline]
fn push_u64_ascii(out: &mut Vec<u8>, mut value: u64) {
    let mut tmp = [0u8; 20];
    let mut len = 0usize;
    loop {
        tmp[len] = b'0' + (value % 10) as u8;
        len += 1;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    for &b in tmp[..len].iter().rev() {
        out.push(b);
    }
}

#[inline]
fn append_compact_kmer_id(out: &mut Vec<u8>, k: u32, code: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push(b'k');
    if k >= 10 {
        out.push(b'0' + (k / 10) as u8);
    }
    out.push(b'0' + (k % 10) as u8);
    out.push(b'h');
    let width = (2 * k as usize).div_ceil(4);
    for idx in (0..width).rev() {
        out.push(HEX[((code >> (idx * 4)) & 0x0f) as usize]);
    }
}

fn emit_progress_tick(config: &Stage3Config<'_>, done: &mut u64, step: u64) -> Result<()> {
    *done = done.saturating_add(step).min(config.progress_total);
    if let Some(cb) = &config.progress_callback {
        cb(*done, config.progress_total)?;
    }
    Ok(())
}
