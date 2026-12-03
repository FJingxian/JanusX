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
    let mut id_buf = Vec::with_capacity(40);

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
    assemble_pgen_fileset_from_parts(&prefix, &sample_ids, &bucket_parts, false, |pvar| {
        let mut code_bytes = [0u8; 8];
        for part in config.parts.iter() {
            let mut bkmer = BufReader::new(
                File::open(&part.bkmer_part)
                    .map_err(|e| format!("failed to open {}: {e}", part.bkmer_part))?,
            );
            for _ in 0..part.n_kmers {
                bkmer
                    .read_exact(&mut code_bytes)
                    .map_err(|e| format!("read {}: {e}", part.bkmer_part))?;
                let code = u64::from_le_bytes(code_bytes);
                append_compact_kmer_id(&mut id_buf, config.k, code);
                row_idx += 1;
                write!(pvar, "0\t{row_idx}\t")
                    .and_then(|_| pvar.write_all(&id_buf))
                    .and_then(|_| pvar.write_all(b"\tA\tG\tPR\n"))
                    .map_err(|e| format!("write pvar row: {e}"))?;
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

fn append_compact_kmer_id(out: &mut Vec<u8>, k: u32, code: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.clear();
    out.extend_from_slice(b"k");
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
