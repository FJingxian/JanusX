use crate::kmer::format::{BucketPartSummary, SampleEntry};
use crate::kmer::progress::ProgressFn;
use crate::pgen_writer::{assemble_pgen_fileset_from_parts_zstd_frames, PgenBucketPart};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const PVAR_HEADER: &[u8] =
    b"##INFO=<ID=PR,Number=0,Type=Flag,Description=\"Provisional reference allele\">\n#CHROM\tPOS\tID\tREF\tALT\tINFO\n";
const PVAR_FRAME_MAX_ROWS: usize = 250_000;

pub type BeforePublishFn<'a> = Box<dyn FnMut(&Path, &Path, &Path) -> Result<()> + 'a>;
pub type AfterPublishFn<'a> = Box<dyn FnMut(&Stage3Summary) -> Result<()> + 'a>;

pub struct Stage3Config<'a> {
    pub out_dir: &'a Path,
    pub prefix: &'a str,
    pub tmp_dir: &'a Path,
    pub samples: &'a [SampleEntry],
    pub parts: &'a [BucketPartSummary],
    pub k: u32,
    pub threads: usize,
    pub overwrite: bool,
    pub before_publish: Option<BeforePublishFn<'a>>,
    pub after_publish: Option<AfterPublishFn<'a>>,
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

struct PvarChunkTask {
    part_idx: usize,
    byte_offset: u64,
    row_count: usize,
    start_row_idx: u64,
    is_last_of_part: bool,
}

fn compress_pvar_chunk_frame(
    bkmer_path: &str,
    byte_offset: u64,
    row_count: usize,
    start_row_idx: u64,
    k: u32,
) -> Result<(Vec<u8>, u64), String> {
    let mut file =
        File::open(bkmer_path).map_err(|e| format!("failed to open {bkmer_path}: {e}"))?;
    if byte_offset > 0 {
        file.seek(SeekFrom::Start(byte_offset))
            .map_err(|e| format!("seek {bkmer_path} to {byte_offset}: {e}"))?;
    }
    let mut bkmer = BufReader::with_capacity(256 * 1024, file);
    let mut text_buf = Vec::with_capacity(row_count.saturating_mul(32));
    let mut read_buf = vec![0u8; 64 * 1024];
    let mut row_idx = start_row_idx;
    let mut rem = row_count;

    while rem > 0 {
        let take = rem.min(read_buf.len() / 8);
        let byte_len = take * 8;
        bkmer
            .read_exact(&mut read_buf[..byte_len])
            .map_err(|e| format!("read {bkmer_path}: {e}"))?;
        for chunk in read_buf[..byte_len].chunks_exact(8) {
            let code = u64::from_le_bytes(chunk.try_into().unwrap());
            row_idx += 1;
            text_buf.extend_from_slice(b"0\t");
            push_u64_ascii(&mut text_buf, row_idx);
            text_buf.push(b'\t');
            append_compact_kmer_id(&mut text_buf, k, code);
            text_buf.extend_from_slice(b"\tA\tG\tPR\n");
        }
        rem -= take;
    }

    let compressed = zstd::bulk::compress(&text_buf, 3)
        .map_err(|e| format!("compress pvar frame for {bkmer_path}: {e}"))?;
    Ok((compressed, row_idx - start_row_idx))
}

pub fn run_stage3(config: &mut Stage3Config<'_>) -> Result<Stage3Summary> {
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

    let mut chunk_tasks = Vec::with_capacity(config.parts.len());
    let mut acc_rows = 0u64;
    for (part_idx, part) in config.parts.iter().enumerate() {
        let mut part_rem = part.n_kmers;
        let mut local_row_offset = 0u64;
        while part_rem > 0 {
            let take = part_rem.min(PVAR_FRAME_MAX_ROWS as u64) as usize;
            part_rem -= take as u64;
            chunk_tasks.push(PvarChunkTask {
                part_idx,
                byte_offset: local_row_offset.saturating_mul(8),
                row_count: take,
                start_row_idx: acc_rows,
                is_last_of_part: part_rem == 0,
            });
            local_row_offset += take as u64;
            acc_rows = acc_rows
                .checked_add(take as u64)
                .ok_or_else(|| anyhow::anyhow!("pfile total k-mer count overflow"))?;
        }
    }

    let pvar_threads = config.threads.max(1).min(chunk_tasks.len().max(1));
    let pvar_pool = if pvar_threads > 1 {
        Some(
            ThreadPoolBuilder::new()
                .num_threads(pvar_threads)
                .build()
                .context("failed to build stage3 pvar compression pool")?,
        )
    } else {
        None
    };

    let mut written_rows = 0u64;
    let batch_size = (pvar_threads * 2).clamp(4, 32);
    let mut before_publish = config.before_publish.take();
    let mut after_publish = config.after_publish.take();
    let pgen_path = config.out_dir.join(format!("{}.pgen", config.prefix));
    let pvar_path = config.out_dir.join(format!("{}.pvar.zst", config.prefix));
    let psam_path = config.out_dir.join(format!("{}.psam", config.prefix));
    let summary = Stage3Summary {
        output_format: "pfile".to_string(),
        pgen_path,
        pvar_path,
        psam_path,
        n_samples: config.samples.len() as u64,
        n_kmers: total_kmers,
        bytes_per_col: bytes_per_col as u64,
        k: config.k,
    };
    let tmp_dir = config.tmp_dir;
    assemble_pgen_fileset_from_parts_zstd_frames(
        &prefix,
        &sample_ids,
        &bucket_parts,
        config.overwrite,
        |pvar| {
            let header_frame = zstd::bulk::compress(PVAR_HEADER, 3)
                .map_err(|e| format!("compress pvar header frame: {e}"))?;
            pvar.write_all(&header_frame)
                .map_err(|e| format!("write pvar header frame: {e}"))?;

            let mut idx = 0usize;
            while idx < chunk_tasks.len() {
                let end = (idx + batch_size).min(chunk_tasks.len());
                let batch_results: Vec<(Vec<u8>, u64, bool)> = if let Some(pool) = &pvar_pool {
                    pool.install(|| {
                        chunk_tasks[idx..end]
                            .par_iter()
                            .map(|task| {
                                let (frame, rows) = compress_pvar_chunk_frame(
                                    &config.parts[task.part_idx].bkmer_part,
                                    task.byte_offset,
                                    task.row_count,
                                    task.start_row_idx,
                                    config.k,
                                )?;
                                Ok((frame, rows, task.is_last_of_part))
                            })
                            .collect::<Result<Vec<_>, String>>()
                    })?
                } else {
                    chunk_tasks[idx..end]
                        .iter()
                        .map(|task| {
                            let (frame, rows) = compress_pvar_chunk_frame(
                                &config.parts[task.part_idx].bkmer_part,
                                task.byte_offset,
                                task.row_count,
                                task.start_row_idx,
                                config.k,
                            )?;
                            Ok((frame, rows, task.is_last_of_part))
                        })
                        .collect::<Result<Vec<_>, String>>()?
                };

                for (frame, chunk_rows, is_last_of_part) in batch_results {
                    pvar.write_all(&frame)
                        .map_err(|e| format!("write pvar compressed frame: {e}"))?;
                    written_rows += chunk_rows;
                    if is_last_of_part {
                        emit_progress_tick(config, &mut progress_done, 1)
                            .map_err(|e| e.to_string())?;
                    }
                }
                idx = end;
            }
            if written_rows != total_kmers {
                return Err(format!(
                    "pfile row count mismatch: wrote {}, expected {}",
                    written_rows, total_kmers
                ));
            }
            Ok(())
        },
        |temp_pgen, temp_pvar, temp_psam| {
            if let Some(hook) = before_publish.as_mut() {
                hook(temp_pgen, temp_pvar, temp_psam).map_err(|e| e.to_string())?;
            }
            Ok(())
        },
        |_pgen, _pvar, _psam| {
            fs::write(tmp_dir.join("stage3.done"), b"done\n")
                .map_err(|e| format!("failed to write stage3 marker: {e}"))?;
            if let Some(hook) = after_publish.as_mut() {
                hook(&summary).map_err(|e| e.to_string())?;
            }
            Ok(())
        },
    )
    .map_err(anyhow::Error::msg)?;
    emit_progress_tick(config, &mut progress_done, 1)?;
    Ok(summary)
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
