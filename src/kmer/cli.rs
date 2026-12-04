use crate::kmer::format::SampleEntry;
use crate::kmer::inputs::{inspect_jxk_inputs, resolve_samples};
use crate::kmer::progress::ProgressFn;
use crate::kmer::stage1_bucket::{run_stage1, Stage1Config};
use crate::kmer::stage2_merge::{
    load_stage2_manifest, load_stage2_manifest_meta, run_stage2, run_stage2_from_jxk, Stage2Config,
    Stage2JxkConfig,
};
use crate::kmer::stage3_concat::{run_stage3, Stage3Config, Stage3Summary};
use crate::pgen::{count_pgen_variants, count_psam_samples};
use anyhow::{bail, Context, Result};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

#[derive(Debug)]
pub struct KmergeArgs {
    pub db_inputs: Vec<String>,
    pub sample_ids: Option<Vec<String>>,
    pub out_dir: PathBuf,
    pub prefix: String,
    pub threads: usize,
    pub memory_mb: usize,
    pub freq: f64,
    pub tmp_dir: Option<PathBuf>,
    pub max_run_size_mb: usize,
    pub bucket_bits: u8,
    pub min_count: u32,
    pub part: Option<(usize, usize)>,
    pub resume: bool,
    pub keep_tmp: bool,
    pub force: bool,
    pub log_path: Option<PathBuf>,
    pub progress_callback: Option<Arc<Py<PyAny>>>,
}

pub fn parse_part_spec(spec: &str) -> Result<(usize, usize)> {
    let trimmed = spec.trim();
    let Some((left, right)) = trimmed.split_once('/') else {
        bail!("invalid --part {spec:?}: expected I/N (e.g. 1/16)");
    };
    if right.contains('/') {
        bail!("invalid --part {spec:?}: expected I/N (e.g. 1/16)");
    }
    let part_idx: usize = left
        .trim()
        .parse()
        .with_context(|| format!("invalid --part index in {spec:?}"))?;
    let part_total: usize = right
        .trim()
        .parse()
        .with_context(|| format!("invalid --part total in {spec:?}"))?;
    if part_total == 0 || part_idx == 0 || part_idx > part_total {
        bail!("invalid --part {spec:?}: require 1 <= I <= N (N >= 1)");
    }
    Ok((part_idx, part_total))
}

fn part_bucket_range(bucket_bits: u8, part: Option<(usize, usize)>) -> Result<(usize, usize)> {
    let n_buckets = 1usize << bucket_bits;
    let Some((part_idx, part_total)) = part else {
        return Ok((0, n_buckets));
    };
    if part_total == 0 || part_idx == 0 || part_idx > part_total {
        bail!("invalid part {part_idx}/{part_total}: require 1 <= I <= N");
    }
    if part_total > n_buckets {
        bail!(
            "--part total ({part_total}) exceeds bucket count ({n_buckets} for bucket_bits={bucket_bits})"
        );
    }
    let start = (part_idx - 1) * n_buckets / part_total;
    let end = part_idx * n_buckets / part_total;
    Ok((start, end))
}

#[pyfunction(
    name = "kmerge_run",
    signature = (
        db_inputs,
        sample_ids = None,
        out = ".",
        prefix = "kmerge",
        thread = 8,
        memory = 2048,
        freq = 0.02,
        tmp_dir = None,
        max_run_size = 2048,
        bucket_bits = 10,
        batch_size = 1_048_576,
        min_count = 1,
        resume = false,
        keep_tmp = false,
        force = false,
        log_path = None,
        progress_callback = None,
        part = None
    )
)]
#[allow(clippy::too_many_arguments)]
pub fn kmerge_run_py(
    py: Python<'_>,
    db_inputs: Vec<String>,
    sample_ids: Option<Vec<String>>,
    out: &str,
    prefix: &str,
    thread: usize,
    memory: usize,
    freq: f64,
    tmp_dir: Option<String>,
    max_run_size: usize,
    bucket_bits: u8,
    batch_size: usize,
    min_count: u32,
    resume: bool,
    keep_tmp: bool,
    force: bool,
    log_path: Option<String>,
    progress_callback: Option<Py<PyAny>>,
    part: Option<String>,
) -> PyResult<Py<PyDict>> {
    let _ = batch_size;
    let parsed_part = match part.as_deref() {
        Some(spec) => {
            Some(parse_part_spec(spec).map_err(|e| PyRuntimeError::new_err(e.to_string()))?)
        }
        None => None,
    };
    let args = KmergeArgs {
        db_inputs,
        sample_ids,
        out_dir: PathBuf::from(out),
        prefix: prefix.to_string(),
        threads: thread.max(1),
        memory_mb: memory.max(1),
        freq,
        tmp_dir: tmp_dir.map(PathBuf::from),
        max_run_size_mb: max_run_size.max(1),
        bucket_bits,
        min_count: min_count.max(1),
        part: parsed_part,
        resume,
        keep_tmp,
        force,
        log_path: log_path.map(PathBuf::from),
        progress_callback: progress_callback.map(Arc::new),
    };

    let summary = py
        .detach(|| run_kmerge(args))
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("format", &summary.output_format)?;
    out.set_item("pgen", summary.pgen_path.to_string_lossy().as_ref())?;
    out.set_item("pvar", summary.pvar_path.to_string_lossy().as_ref())?;
    out.set_item("psam", summary.psam_path.to_string_lossy().as_ref())?;
    out.set_item("n_samples", summary.n_samples)?;
    out.set_item("n_kmers", summary.n_kmers)?;
    out.set_item("bytes_per_col", summary.bytes_per_col)?;
    out.set_item("k", summary.k)?;
    Ok(out.unbind())
}

pub fn run_kmerge(args: KmergeArgs) -> Result<Stage3Summary> {
    if args.db_inputs.is_empty() {
        bail!("no input .jxk database provided");
    }
    if args.prefix.trim().is_empty() {
        bail!("prefix cannot be empty");
    }
    if !(0.0..=0.5).contains(&args.freq) {
        bail!("freq must be within [0, 0.5]");
    }
    if args.bucket_bits == 0 {
        bail!("bucket_bits must be > 0");
    }

    let out_dir = args
        .out_dir
        .expanduser()
        .context("failed to normalize output dir")?;
    let canonical_out_dir = normalize_absolute_path(&out_dir)?;
    let tmp_dir = resolve_work_tmp_dir(&out_dir, &args)?;
    let samples = resolve_samples(&args.db_inputs, args.sample_ids.as_ref())?;
    if samples.len() == 1 && args.freq > 0.0 {
        bail!(
            "single-sample kmerge with freq > 0 filters out all present k-mers; use freq=0.0 or provide multiple samples"
        );
    }
    let inspect = inspect_jxk_inputs(&samples)?;
    let k = inspect.k;
    let direct_jxk_bits = if inspect.all_canonical {
        inspect.common_bucket_bits
    } else {
        None
    };
    let effective_bucket_bits = direct_jxk_bits.unwrap_or(args.bucket_bits);
    let (bucket_start, bucket_end) = part_bucket_range(effective_bucket_bits, args.part)?;
    let log_path = args.log_path.as_deref();
    let progress_callback = args.progress_callback.as_deref();
    let stage1_progress = build_progress_callback(args.progress_callback.as_ref(), 1);
    let stage2_progress = build_progress_callback(args.progress_callback.as_ref(), 2);
    let stage3_progress = build_progress_callback(args.progress_callback.as_ref(), 3);

    let sample_fingerprints = collect_sample_fingerprints(&samples)?;
    let mut current_job = KmergeJobRecord {
        out_dir: canonical_out_dir.to_string_lossy().into_owned(),
        prefix: args.prefix.clone(),
        part: args.part,
        k,
        effective_bucket_bits,
        bucket_start,
        bucket_end,
        min_count: args.min_count,
        freq_bits: args.freq.to_bits(),
        samples: sample_fingerprints,
        published_outputs: None,
        pending_published_outputs: None,
    };
    let previous_job = load_job_record(&tmp_dir);
    let inputs_match = previous_job
        .as_ref()
        .is_some_and(|prev| prev.matches_inputs(&current_job));
    let verified_disk_outputs = previous_job.as_ref().and_then(|prev| {
        if prev.matches_target(&current_job) {
            prev.verified_disk_outputs(&out_dir, &args.prefix)
        } else {
            None
        }
    });
    let owns_existing_outputs = verified_disk_outputs.is_some();
    if args.resume {
        if let Some(verified_disk) = verified_disk_outputs {
            // Consolidate the verified per-file on-disk fingerprints into published_outputs so a
            // subsequent before_publish updating pending_published_outputs never loses track of
            // partially published files if a retry fails before completing replacement.
            current_job.published_outputs = Some(verified_disk);
            current_job.pending_published_outputs = previous_job
                .as_ref()
                .and_then(|prev| prev.pending_published_outputs.clone());
        }
    }
    prepare_output_space(&out_dir, &tmp_dir, &args, &samples, owns_existing_outputs)?;

    let stage2_meta_matches = load_stage2_manifest_meta(&tmp_dir)
        .map(|meta| {
            meta.bucket_bits == effective_bucket_bits
                && meta.bucket_start == bucket_start
                && meta.bucket_end == bucket_end
        })
        .unwrap_or(false);

    let final_ready = out_dir.join(format!("{}.pgen", args.prefix)).is_file()
        && out_dir.join(format!("{}.psam", args.prefix)).is_file()
        && (out_dir.join(format!("{}.pvar", args.prefix)).is_file()
            || out_dir.join(format!("{}.pvar.zst", args.prefix)).is_file());
    if args.resume
        && inputs_match
        && owns_existing_outputs
        && is_stage_done(&tmp_dir.join("stage3.done"))
        && final_ready
        && stage2_meta_matches
    {
        emit_run_line(
            log_path,
            "Stage 3/3: resume hit, reusing existing final outputs",
        )?;
        return load_existing_summary(&out_dir, &args.prefix, k, samples.len() as u64);
    }
    // Invalidate any stale stage3 completion marker before rebuilding Stage 2 or Stage 3 so a
    // subsequent --resume can never treat stale output files as up-to-date.
    remove_file_if_exists(&tmp_dir.join("stage3.done"))?;
    if !inputs_match {
        remove_file_if_exists(&tmp_dir.join("stage1.done"))?;
        remove_file_if_exists(&tmp_dir.join("stage2.done"))?;
        remove_file_if_exists(&tmp_dir.join("stage2.meta.json"))?;
    }
    write_job_record(&tmp_dir, &current_job)?;

    let part_desc = match args.part {
        Some((idx, total)) => {
            format!(", part={idx}/{total} (buckets {bucket_start}..{bucket_end})")
        }
        None => String::new(),
    };

    emit_run_line(
        log_path,
        &format!(
            "Rust kmerge: samples={}, k={}, threads={}, memory={}MB, bucket_bits={}, mode={}{}",
            samples.len(),
            k,
            args.threads,
            args.memory_mb,
            effective_bucket_bits,
            if direct_jxk_bits.is_some() {
                "direct-jxk"
            } else {
                "repartition"
            },
            part_desc
        ),
    )?;

    let cached_parts = if args.resume && inputs_match && is_stage_done(&tmp_dir.join("stage2.done"))
    {
        if !stage2_meta_matches {
            emit_run_line(
                log_path,
                "Stage 2/3: cached bucket range does not match current shard; rebuilding Stage 2",
            )?;
            None
        } else {
            match load_stage2_manifest(&tmp_dir) {
                Ok(loaded)
                    if loaded.iter().all(|part| {
                        part.bucket_id >= bucket_start
                            && part.bucket_id < bucket_end
                            && !part.bkmer_part.is_empty()
                            && Path::new(&part.bkmer_part).is_file()
                            && !part.pgen_records_part.is_empty()
                            && Path::new(&part.pgen_records_part).is_file()
                            && !part.pgen_types_part.is_empty()
                            && Path::new(&part.pgen_types_part).is_file()
                            && !part.pgen_lengths_part.is_empty()
                            && Path::new(&part.pgen_lengths_part).is_file()
                    }) =>
                {
                    emit_run_line(
                        log_path,
                        "Stage 2/3: resume hit, reusing existing PGEN bucket parts",
                    )?;
                    Some(loaded)
                }
                _ => {
                    emit_run_line(
                        log_path,
                        "Stage 2/3: cached bucket parts are incomplete; rebuilding Stage 2",
                    )?;
                    None
                }
            }
        }
    } else {
        None
    };

    if cached_parts.is_none() {
        remove_file_if_exists(&tmp_dir.join("stage2.done"))?;
        remove_file_if_exists(&tmp_dir.join("stage2.meta.json"))?;
    }

    let parts = if let Some(parts) = cached_parts {
        parts
    } else if let Some(shared_bits) = direct_jxk_bits {
        emit_run_line(
            log_path,
            "Stage 1/3: skipped (pre-bucketed canonical .jxk inputs)",
        )?;
        emit_progress_callback(progress_callback, 1, 1, 1)?;
        emit_run_line(
            log_path,
            "Stage 2/3: direct .jxk bucket merge -> compressed PGEN part files",
        )?;
        let stage2_total = (bucket_end - bucket_start) as u64;
        emit_progress_callback(progress_callback, 2, 0, stage2_total as usize)?;
        run_stage2_from_jxk(&Stage2JxkConfig {
            tmp_dir: &tmp_dir,
            samples: &samples,
            min_count: args.min_count,
            freq: args.freq,
            bucket_bits: shared_bits,
            bucket_start,
            bucket_end,
            threads: args.threads,
            memory_mb: args.memory_mb,
            progress_callback: stage2_progress.clone(),
            progress_total: stage2_total.max(1),
        })?
    } else {
        let max_records_per_flush =
            max_records_per_flush(args.memory_mb, args.threads, args.max_run_size_mb)?;
        if !(args.resume && inputs_match && is_stage_done(&tmp_dir.join("stage1.done"))) {
            emit_run_line(log_path, "Stage 1/3: .jxk stream -> bucketed sorted runs")?;
            emit_progress_callback(
                progress_callback,
                1,
                0,
                inspect.total_records.max(1) as usize,
            )?;
            run_stage1(&Stage1Config {
                tmp_dir: &tmp_dir,
                samples: &samples,
                k,
                min_count: args.min_count,
                bucket_bits: args.bucket_bits,
                max_records_per_flush,
                threads: args.threads,
                progress_callback: stage1_progress.clone(),
                progress_total: inspect.total_records.max(1),
            })?;
        } else {
            emit_run_line(
                log_path,
                "Stage 1/3: resume hit, reusing existing sorted runs",
            )?;
        }

        emit_run_line(
            log_path,
            "Stage 2/3: bucket merge -> compressed PGEN part files",
        )?;
        let stage2_total = (bucket_end - bucket_start) as u64;
        emit_progress_callback(progress_callback, 2, 0, stage2_total as usize)?;
        run_stage2(&Stage2Config {
            tmp_dir: &tmp_dir,
            n_samples: samples.len(),
            freq: args.freq,
            bucket_bits: args.bucket_bits,
            bucket_start,
            bucket_end,
            threads: args.threads,
            progress_callback: stage2_progress.clone(),
            progress_total: stage2_total.max(1),
        })?
    };

    if parts.iter().map(|part| part.n_kmers).sum::<u64>() == 0 {
        bail!("no k-mers survived filters across buckets {bucket_start}..{bucket_end}");
    }

    emit_run_line(log_path, "Stage 3/3: assemble PGEN fileset")?;
    let stage3_total = (parts.len() as u64).saturating_add(1);
    emit_progress_callback(progress_callback, 3, 0, stage3_total as usize)?;
    let mut pending_job = current_job.clone();
    let tmp_dir_for_before = tmp_dir.clone();
    let tmp_dir_for_after = tmp_dir.clone();
    let out_dir_for_before = out_dir.clone();
    let prefix_for_before = args.prefix.clone();
    let force_for_before = args.force;
    let resume_for_before = args.resume;
    let mut final_job = current_job;
    let mut stage3_cfg = Stage3Config {
        out_dir: &out_dir,
        prefix: &args.prefix,
        tmp_dir: &tmp_dir,
        samples: &samples,
        parts: &parts,
        k,
        threads: args.threads,
        overwrite: args.force || (args.resume && owns_existing_outputs),
        before_publish: Some(Box::new(move |temp_pgen, temp_pvar, temp_psam| {
            verify_outputs_owned_before_publish(
                &out_dir_for_before,
                &prefix_for_before,
                force_for_before,
                resume_for_before,
                &mut pending_job,
            )?;
            pending_job.pending_published_outputs = Some(PublishedOutputFingerprints {
                pgen: Some(fingerprint_output_file(temp_pgen)?),
                pvar: Some(fingerprint_output_file(temp_pvar)?),
                psam: Some(fingerprint_output_file(temp_psam)?),
            });
            write_job_record(&tmp_dir_for_before, &pending_job)
        })),
        after_publish: Some(Box::new(move |summary| {
            final_job.published_outputs = Some(collect_published_output_fingerprints(summary)?);
            final_job.pending_published_outputs = None;
            write_job_record(&tmp_dir_for_after, &final_job)
        })),
        progress_callback: stage3_progress.clone(),
        progress_total: stage3_total.max(1),
    };
    let summary = run_stage3(&mut stage3_cfg)?;

    if !args.keep_tmp {
        fs::remove_dir_all(&tmp_dir)
            .with_context(|| format!("failed to remove tmp dir: {}", tmp_dir.display()))?;
    }

    Ok(summary)
}

fn emit_run_line(log_path: Option<&Path>, line: &str) -> Result<()> {
    println!("{line}");
    if let Some(path) = log_path {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("failed to open kmerge log file: {}", path.display()))?;
        writeln!(file, "{line}")
            .with_context(|| format!("failed to write kmerge log file: {}", path.display()))?;
    }
    Ok(())
}

fn build_progress_callback(cb: Option<&Arc<Py<PyAny>>>, stage: usize) -> Option<ProgressFn> {
    let cb = Arc::clone(cb?);
    Some(Arc::new(move |done: u64, total: u64| -> Result<()> {
        emit_progress_callback(Some(cb.as_ref()), stage, done as usize, total as usize)
    }))
}

fn emit_progress_callback(
    cb: Option<&Py<PyAny>>,
    stage: usize,
    done: usize,
    total: usize,
) -> Result<()> {
    let total_use = total.max(1);
    let done_use = done.min(total_use);
    if let Some(cb) = cb {
        Python::attach(|py| -> PyResult<()> {
            py.check_signals()?;
            cb.call1(py, (stage, done_use, total_use))?;
            Ok(())
        })
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    }
    Ok(())
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3u64);
    }
    hash
}

fn normalize_absolute_path(path: &Path) -> Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("failed to read current working directory")?
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    let mut existing = normalized.as_path();
    let mut suffix = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        suffix.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent;
    }
    let mut out = if existing.exists() {
        fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf())
    } else {
        existing.to_path_buf()
    };
    for part in suffix.into_iter().rev() {
        out.push(part);
    }
    Ok(out)
}

fn sanitize_tmp_component_base(prefix: &str, part: Option<(usize, usize)>) -> String {
    let safe_prefix: String = prefix
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let base = if safe_prefix.is_empty() {
        "kmerge".to_string()
    } else {
        safe_prefix
    };
    match part {
        Some((idx, total)) => {
            let width = total.to_string().len();
            let suffix = format!(".part{idx:0width$}of{total}");
            if base.ends_with(&suffix) {
                base
            } else {
                format!("{base}{suffix}")
            }
        }
        None => base,
    }
}

fn resolve_work_tmp_dir(out_dir: &Path, args: &KmergeArgs) -> Result<PathBuf> {
    let base_name = sanitize_tmp_component_base(&args.prefix, args.part);
    match &args.tmp_dir {
        Some(base) => {
            let canonical_out = normalize_absolute_path(out_dir)?;
            let key = format!(
                "{}\0{}\0{:?}",
                canonical_out.to_string_lossy(),
                args.prefix,
                args.part
            );
            let hash = fnv1a_64(key.as_bytes());
            Ok(base
                .expanduser()
                .context("failed to normalize tmp dir")?
                .join(format!("{base_name}.{hash:016x}.tmp")))
        }
        None => Ok(out_dir.join(format!("{base_name}.tmp"))),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct FileFingerprint {
    len: u64,
    mtime_nanos: u128,
    #[serde(default)]
    content_hash: [u64; 2],
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    #[serde(default)]
    ctime_secs: i64,
    #[cfg(unix)]
    #[serde(default)]
    ctime_nsec: i64,
}

impl FileFingerprint {
    fn same_fs_identity(&self, other: &Self) -> bool {
        #[cfg(unix)]
        {
            (self.ctime_secs != 0 || self.ctime_nsec != 0)
                && self.len == other.len
                && self.mtime_nanos == other.mtime_nanos
                && self.dev == other.dev
                && self.ino == other.ino
                && self.ctime_secs == other.ctime_secs
                && self.ctime_nsec == other.ctime_nsec
        }
        #[cfg(not(unix))]
        {
            let _ = other;
            false
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SampleFingerprint {
    sample_id: String,
    path: String,
    file: FileFingerprint,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PublishedOutputFingerprints {
    #[serde(default)]
    pgen: Option<FileFingerprint>,
    #[serde(default)]
    pvar: Option<FileFingerprint>,
    #[serde(default)]
    psam: Option<FileFingerprint>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct KmergeJobRecord {
    out_dir: String,
    prefix: String,
    part: Option<(usize, usize)>,
    k: u32,
    effective_bucket_bits: u8,
    bucket_start: usize,
    bucket_end: usize,
    min_count: u32,
    freq_bits: u64,
    samples: Vec<SampleFingerprint>,
    published_outputs: Option<PublishedOutputFingerprints>,
    #[serde(default)]
    pending_published_outputs: Option<PublishedOutputFingerprints>,
}

impl KmergeJobRecord {
    fn matches_target(&self, other: &Self) -> bool {
        self.out_dir == other.out_dir && self.prefix == other.prefix && self.part == other.part
    }

    fn matches_inputs(&self, other: &Self) -> bool {
        self.matches_target(other)
            && self.k == other.k
            && self.effective_bucket_bits == other.effective_bucket_bits
            && self.bucket_start == other.bucket_start
            && self.bucket_end == other.bucket_end
            && self.min_count == other.min_count
            && self.freq_bits == other.freq_bits
            && self.samples == other.samples
    }

    fn verified_disk_outputs(
        &self,
        out_dir: &Path,
        prefix: &str,
    ) -> Option<PublishedOutputFingerprints> {
        if self.published_outputs.is_none() && self.pending_published_outputs.is_none() {
            return None;
        }
        let pgen_path = out_dir.join(format!("{prefix}.pgen"));
        let pvar_zst_path = out_dir.join(format!("{prefix}.pvar.zst"));
        let pvar_plain_path = out_dir.join(format!("{prefix}.pvar"));
        let psam_path = out_dir.join(format!("{prefix}.psam"));
        if pvar_plain_path.exists() {
            return None;
        }
        let verify_member = |path: &Path,
                             get: fn(&PublishedOutputFingerprints) -> Option<&FileFingerprint>|
         -> Option<Option<FileFingerprint>> {
            if !path.exists() {
                return Some(None);
            }
            let mut fp = fingerprint_stat_only(path).ok()?;
            let candidates = [
                self.published_outputs.as_ref().and_then(get),
                self.pending_published_outputs.as_ref().and_then(get),
            ];
            // Fast path: exact same filesystem object (dev/ino/mtime/len) as recorded.
            for rec in candidates.into_iter().flatten() {
                if rec.same_fs_identity(&fp) {
                    fp.content_hash = rec.content_hash;
                    return Some(Some(fp));
                }
            }
            // Copy-fallback path (changed inode or mtime): verify full-file content digest.
            let has_len_match = candidates
                .into_iter()
                .flatten()
                .any(|rec| rec.len == fp.len && rec.content_hash != [0, 0]);
            if !has_len_match {
                return None;
            }
            let full_hash = hash_file_full_content(path, fp.len).ok()?;
            fp.content_hash = full_hash;
            let content_matched = candidates
                .into_iter()
                .flatten()
                .any(|rec| rec.len == fp.len && rec.content_hash == full_hash);
            if content_matched {
                Some(Some(fp))
            } else {
                None
            }
        };
        Some(PublishedOutputFingerprints {
            pgen: verify_member(&pgen_path, |r| r.pgen.as_ref())?,
            pvar: verify_member(&pvar_zst_path, |r| r.pvar.as_ref())?,
            psam: verify_member(&psam_path, |r| r.psam.as_ref())?,
        })
    }
}

fn verify_outputs_owned_before_publish(
    out_dir: &Path,
    prefix: &str,
    force: bool,
    resume: bool,
    job: &mut KmergeJobRecord,
) -> Result<()> {
    if force {
        return Ok(());
    }
    let outputs = [
        out_dir.join(format!("{prefix}.pgen")),
        out_dir.join(format!("{prefix}.pvar")),
        out_dir.join(format!("{prefix}.pvar.zst")),
        out_dir.join(format!("{prefix}.psam")),
    ];
    let any_exists = outputs.iter().any(|p| p.exists());
    if !any_exists {
        return Ok(());
    }
    if !resume {
        bail!(
            "output file appeared before publish for prefix {} (use --force to overwrite)",
            out_dir.join(prefix).display()
        );
    }
    let Some(verified) = job.verified_disk_outputs(out_dir, prefix) else {
        bail!(
            "output files for {} changed before publish and no longer match this job's recorded outputs (use --force to overwrite)",
            out_dir.join(prefix).display()
        );
    };
    job.published_outputs = Some(verified);
    Ok(())
}

fn hash_file_full_content(path: &Path, len: u64) -> Result<[u64; 2]> {
    let mut file =
        File::open(path).with_context(|| format!("failed to open file: {}", path.display()))?;
    let mut h1 = 0xcbf2_9ce4_8422_2325u64 ^ len;
    let mut h2 = 0x8422_2325_cbf2_9ce4u64 ^ len.rotate_left(17);
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0100_0000_01b3u64);
            h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15u64) ^ (b as u64).wrapping_add(1);
        }
    }
    Ok([h1 | 1, h2 | 1])
}

fn fingerprint_stat_only(path: &Path) -> Result<FileFingerprint> {
    let meta =
        fs::metadata(path).with_context(|| format!("failed to stat file: {}", path.display()))?;
    let len = meta.len();
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(FileFingerprint {
            len,
            mtime_nanos,
            content_hash: [0, 0],
            dev: meta.dev(),
            ino: meta.ino(),
            ctime_secs: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
        })
    }
    #[cfg(not(unix))]
    {
        Ok(FileFingerprint {
            len,
            mtime_nanos,
            content_hash: [0, 0],
        })
    }
}

fn fingerprint_output_file(path: &Path) -> Result<FileFingerprint> {
    let mut fp = fingerprint_stat_only(path)?;
    fp.content_hash = hash_file_full_content(path, fp.len)?;
    Ok(fp)
}

fn collect_sample_fingerprints(samples: &[SampleEntry]) -> Result<Vec<SampleFingerprint>> {
    samples
        .iter()
        .map(|sample| {
            let path = normalize_absolute_path(Path::new(&sample.jxk_path))?;
            let file = fingerprint_stat_only(&path)?;
            Ok(SampleFingerprint {
                sample_id: sample.sample_id.clone(),
                path: path.to_string_lossy().into_owned(),
                file,
            })
        })
        .collect()
}

fn collect_published_output_fingerprints(
    summary: &Stage3Summary,
) -> Result<PublishedOutputFingerprints> {
    Ok(PublishedOutputFingerprints {
        pgen: Some(fingerprint_output_file(&summary.pgen_path)?),
        pvar: Some(fingerprint_output_file(&summary.pvar_path)?),
        psam: Some(fingerprint_output_file(&summary.psam_path)?),
    })
}

fn load_job_record(tmp_dir: &Path) -> Option<KmergeJobRecord> {
    let record_path = tmp_dir.join("kmerge.job.json");
    let file = File::open(&record_path).ok()?;
    serde_json::from_reader(file).ok()
}

fn write_job_record(tmp_dir: &Path, record: &KmergeJobRecord) -> Result<()> {
    let record_path = tmp_dir.join("kmerge.job.json");
    let temp_path = tmp_dir.join(format!(".kmerge.job.{}.tmp", std::process::id()));
    let file = File::create(&temp_path)
        .with_context(|| format!("failed to create temp job record: {}", temp_path.display()))?;
    serde_json::to_writer_pretty(file, record)
        .with_context(|| format!("failed to write temp job record: {}", temp_path.display()))?;
    fs::rename(&temp_path, &record_path)
        .with_context(|| format!("failed to commit job record: {}", record_path.display()))?;
    Ok(())
}

fn remove_file_if_exists(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => {
            Err(err).with_context(|| format!("failed to remove stale marker: {}", path.display()))
        }
    }
}

fn prepare_output_space(
    out_dir: &Path,
    tmp_dir: &Path,
    args: &KmergeArgs,
    _samples: &[SampleEntry],
    owns_existing_outputs: bool,
) -> Result<()> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create output dir: {}", out_dir.display()))?;

    let outputs = [
        out_dir.join(format!("{}.pgen", args.prefix)),
        out_dir.join(format!("{}.pvar", args.prefix)),
        out_dir.join(format!("{}.pvar.zst", args.prefix)),
        out_dir.join(format!("{}.psam", args.prefix)),
    ];
    let published_targets = [
        out_dir.join(format!("{}.pgen", args.prefix)),
        out_dir.join(format!("{}.pvar.zst", args.prefix)),
        out_dir.join(format!("{}.psam", args.prefix)),
    ];
    for path in published_targets.iter() {
        if path.is_dir() {
            bail!("output path is a directory: {}", path.display());
        }
    }

    if args.resume && !args.force && !owns_existing_outputs {
        for path in outputs.iter() {
            if path.exists() {
                bail!(
                    "output file already exists: {} and does not match any published output recorded in {} (use --force to overwrite)",
                    path.display(),
                    tmp_dir.display()
                );
            }
        }
    }

    if !args.resume {
        for path in outputs.iter() {
            if path.exists() && !args.force {
                bail!(
                    "output file already exists: {} (use --force to overwrite)",
                    path.display()
                );
            }
        }
        // Note: when --force is set, keep existing final outputs intact until Stage 3
        // publish_fileset atomically replaces them with backup-and-rollback protection.
        if tmp_dir.exists() {
            if args.force {
                fs::remove_dir_all(tmp_dir).with_context(|| {
                    format!(
                        "failed to clear tmp dir before rerun: {}",
                        tmp_dir.display()
                    )
                })?;
            } else if tmp_dir.read_dir()?.next().is_some() {
                bail!(
                    "tmp dir already exists and is not empty: {} (use --resume or --force)",
                    tmp_dir.display()
                );
            }
        }
    }
    fs::create_dir_all(tmp_dir)
        .with_context(|| format!("failed to create tmp dir: {}", tmp_dir.display()))?;
    Ok(())
}

fn load_existing_summary(
    out_dir: &Path,
    prefix: &str,
    k: u32,
    n_samples: u64,
) -> Result<Stage3Summary> {
    let pgen_path = out_dir.join(format!("{prefix}.pgen"));
    let pvar_path = if out_dir.join(format!("{prefix}.pvar.zst")).is_file() {
        out_dir.join(format!("{prefix}.pvar.zst"))
    } else {
        out_dir.join(format!("{prefix}.pvar"))
    };
    let psam_path = out_dir.join(format!("{prefix}.psam"));
    let n_kmers = count_pgen_variants(pgen_path.to_string_lossy().as_ref(), n_samples as usize)
        .map_err(anyhow::Error::msg)? as u64;
    let psam_samples = count_psam_samples(psam_path.to_string_lossy().as_ref())
        .map_err(anyhow::Error::msg)? as u64;
    if psam_samples != n_samples {
        bail!(
            "pfile sample count mismatch: psam={}, expected={}",
            psam_samples,
            n_samples
        );
    }
    Ok(Stage3Summary {
        output_format: "pfile".to_string(),
        pgen_path,
        pvar_path,
        psam_path,
        n_samples,
        n_kmers,
        bytes_per_col: n_samples.div_ceil(8),
        k,
    })
}

fn max_records_per_flush(
    memory_mb: usize,
    threads: usize,
    max_run_size_mb: usize,
) -> Result<usize> {
    let memory_bytes = memory_mb
        .checked_mul(1024)
        .and_then(|x| x.checked_mul(1024))
        .ok_or_else(|| anyhow::anyhow!("memory size overflow"))?;
    let max_run_bytes = max_run_size_mb
        .checked_mul(1024)
        .and_then(|x| x.checked_mul(1024))
        .ok_or_else(|| anyhow::anyhow!("max-run-size overflow"))?;
    let per_worker = (memory_bytes / threads.max(1)).max(16 * 1024 * 1024);
    let usable_by_memory = (per_worker / 2).max(16 * 1024);
    let usable_bytes = usable_by_memory.min(max_run_bytes.max(16 * 1024));
    Ok((usable_bytes / 16).max(1))
}

fn is_stage_done(path: &Path) -> bool {
    path.is_file()
}

trait ExpandUser {
    fn expanduser(&self) -> Result<PathBuf>;
}

impl ExpandUser for PathBuf {
    fn expanduser(&self) -> Result<PathBuf> {
        let text = self.to_string_lossy();
        if text == "~" || text.starts_with("~/") {
            let home = std::env::var("HOME").context("HOME is not set")?;
            let suffix = text.strip_prefix('~').unwrap_or_default();
            return Ok(PathBuf::from(home).join(suffix.trim_start_matches('/')));
        }
        Ok(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kmer::jxk::{encode_jxk_bucket_u16, JxkWriter};
    use crate::pgen::PgenReader;
    use std::io::Read;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn read_pvar_zst_ids(path: &Path) -> Vec<String> {
        let file = fs::File::open(path).unwrap();
        let mut dec = zstd::stream::read::Decoder::new(file).unwrap();
        let mut text = String::new();
        dec.read_to_string(&mut text).unwrap();
        text.lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| line.split('\t').nth(2).unwrap().to_string())
            .collect()
    }

    #[test]
    fn kmerge_part_sharding_matches_full_pfile_and_multiframe_pvar_roundtrips() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmerge_part_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        let mut db_inputs = Vec::new();
        // k=8, bucket_bits=2 -> 4 buckets, shift=14.
        for s in 0..4usize {
            let path = dir.join(format!("S{s}.jxk"));
            let mut writer = JxkWriter::create(&path, 8, 2, true, 1, 65535).unwrap();
            let mut total_unique = 0u64;
            for b in 0..4usize {
                let base = (b as u64) << 14;
                let mut kmers = vec![base | 10, base | 20];
                if s < 2 {
                    kmers.push(base | 30);
                }
                if s % 2 == 0 {
                    kmers.push(base | 40);
                }
                kmers.sort_unstable();
                let counts = vec![2u16; kmers.len()];
                let payload = encode_jxk_bucket_u16(&kmers, &counts).unwrap();
                writer
                    .write_compressed_bucket(b, kmers.len() as u64, &payload)
                    .unwrap();
                total_unique += kmers.len() as u64;
            }
            writer.finish(total_unique, total_unique * 2).unwrap();
            db_inputs.push(path.to_string_lossy().into_owned());
        }

        let full = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "full".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: None,
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: None,
            resume: false,
            keep_tmp: false,
            force: true,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();

        let part1 = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "part1".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: None,
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some(parse_part_spec("1/2").unwrap()),
            resume: false,
            keep_tmp: false,
            force: true,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();

        let part2 = run_kmerge(KmergeArgs {
            db_inputs,
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "part2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: None,
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some(parse_part_spec("2/2").unwrap()),
            resume: false,
            keep_tmp: false,
            force: true,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();

        assert_eq!(part1.n_kmers + part2.n_kmers, full.n_kmers);
        let full_ids = read_pvar_zst_ids(&full.pvar_path);
        let mut sharded_ids = read_pvar_zst_ids(&part1.pvar_path);
        sharded_ids.extend(read_pvar_zst_ids(&part2.pvar_path));
        assert_eq!(sharded_ids, full_ids);

        let mut r_full = PgenReader::open(&full.pgen_path, 4, full.n_kmers as usize).unwrap();
        let mut r_p1 = PgenReader::open(&part1.pgen_path, 4, part1.n_kmers as usize).unwrap();
        let mut r_p2 = PgenReader::open(&part2.pgen_path, 4, part2.n_kmers as usize).unwrap();
        let mut g_full = vec![0.0f32; full.n_kmers as usize * 4];
        let mut g_p1 = vec![0.0f32; part1.n_kmers as usize * 4];
        let mut g_p2 = vec![0.0f32; part2.n_kmers as usize * 4];
        r_full
            .read_source_block_f32(0, full.n_kmers as usize, &mut g_full)
            .unwrap();
        r_p1.read_source_block_f32(0, part1.n_kmers as usize, &mut g_p1)
            .unwrap();
        r_p2.read_source_block_f32(0, part2.n_kmers as usize, &mut g_p2)
            .unwrap();
        let mut g_sharded = g_p1;
        g_sharded.extend(g_p2);
        assert_eq!(g_sharded, g_full);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kmerge_shared_tmp_dir_isolates_parts_and_validates_resume_range() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmerge_shared_tmp_test_{stamp}"));
        let shared_tmp = dir.join("shared_tmp");
        fs::create_dir_all(&shared_tmp).unwrap();
        let sentinel = shared_tmp.join("keep_sentinel.txt");
        fs::write(&sentinel, b"do-not-delete").unwrap();

        let mut db_inputs = Vec::new();
        for s in 0..4usize {
            let path = dir.join(format!("S{s}.jxk"));
            let mut writer = JxkWriter::create(&path, 8, 2, true, 1, 65535).unwrap();
            let mut total_unique = 0u64;
            for b in 0..4usize {
                let base = (b as u64) << 14;
                let mut kmers = vec![base | 10];
                if s < 2 {
                    kmers.push(base | 30);
                }
                kmers.sort_unstable();
                let counts = vec![2u16; kmers.len()];
                let payload = encode_jxk_bucket_u16(&kmers, &counts).unwrap();
                writer
                    .write_compressed_bucket(b, kmers.len() as u64, &payload)
                    .unwrap();
                total_unique += kmers.len() as u64;
            }
            writer.finish(total_unique, total_unique * 2).unwrap();
            db_inputs.push(path.to_string_lossy().into_owned());
        }

        // Invalid part with --force must fail BEFORE touching shared_tmp or its sentinel.
        let invalid = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "bad".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp.clone()),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((1, 5)),
            resume: false,
            keep_tmp: false,
            force: true,
            log_path: None,
            progress_callback: None,
        });
        assert!(invalid.is_err());
        assert!(sentinel.is_file(), "sentinel in tmp_dir must remain intact");

        // Run part 1/2 with --keep-tmp, then part 2/2 with --resume on the SAME --tmp-dir.
        let p1 = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "panel.part1of2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp.clone()),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((1, 2)),
            resume: false,
            keep_tmp: true,
            force: true,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();

        let p2 = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "panel.part2of2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp.clone()),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((2, 2)),
            resume: true,
            keep_tmp: true,
            force: false,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();

        let p1_ids = read_pvar_zst_ids(&p1.pvar_path);
        let p2_ids = read_pvar_zst_ids(&p2.pvar_path);
        assert_ne!(p1_ids, p2_ids);
        assert!(sentinel.is_file());

        // Two different output directories using the same prefix, part, and shared --tmp-dir
        // must not collide.
        let out_a = dir.join("out_a");
        let out_b = dir.join("out_b");
        let a_res = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: out_a.clone(),
            prefix: "same.part1of2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp.clone()),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((1, 2)),
            resume: false,
            keep_tmp: true,
            force: false,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();
        let b_res = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: out_b.clone(),
            prefix: "same.part1of2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp.clone()),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((1, 2)),
            resume: false,
            keep_tmp: true,
            force: false,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();
        assert_eq!(read_pvar_zst_ids(&a_res.pvar_path), p1_ids);
        assert_eq!(read_pvar_zst_ids(&b_res.pvar_path), p1_ids);

        // Even if someone poisons part 2's work dir with part 1's stage2 manifest/meta while
        // part 2's own published outputs are still on disk, --resume must detect the bucket-range
        // mismatch, invalidate stage3.done, rebuild Stage 2 + Stage 3, and replace its outputs.
        let p1_work = resolve_work_tmp_dir(
            &dir,
            &KmergeArgs {
                db_inputs: Vec::new(),
                sample_ids: None,
                out_dir: dir.clone(),
                prefix: "panel.part1of2".to_string(),
                threads: 1,
                memory_mb: 64,
                freq: 0.2,
                tmp_dir: Some(shared_tmp.clone()),
                max_run_size_mb: 64,
                bucket_bits: 2,
                min_count: 1,
                part: Some((1, 2)),
                resume: false,
                keep_tmp: false,
                force: false,
                log_path: None,
                progress_callback: None,
            },
        )
        .unwrap();
        let p2_work = resolve_work_tmp_dir(
            &dir,
            &KmergeArgs {
                db_inputs: Vec::new(),
                sample_ids: None,
                out_dir: dir.clone(),
                prefix: "panel.part2of2".to_string(),
                threads: 1,
                memory_mb: 64,
                freq: 0.2,
                tmp_dir: Some(shared_tmp.clone()),
                max_run_size_mb: 64,
                bucket_bits: 2,
                min_count: 1,
                part: Some((2, 2)),
                resume: false,
                keep_tmp: false,
                force: false,
                log_path: None,
                progress_callback: None,
            },
        )
        .unwrap();
        fs::copy(
            p1_work.join("stage2.parts.json"),
            p2_work.join("stage2.parts.json"),
        )
        .unwrap();
        fs::copy(
            p1_work.join("stage2.meta.json"),
            p2_work.join("stage2.meta.json"),
        )
        .unwrap();

        let p2_rebuilt = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "panel.part2of2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp.clone()),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((2, 2)),
            resume: true,
            keep_tmp: true,
            force: false,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();
        assert_eq!(read_pvar_zst_ids(&p2_rebuilt.pvar_path), p2_ids);

        // Changing input files (same k and n_samples, different k-mers) must NOT hit cached
        // Stage 2/3 outputs on --resume; it must rebuild and produce the new k-mer set.
        let mut alt_inputs = Vec::new();
        for s in 0..4usize {
            let path = dir.join(format!("ALT_S{s}.jxk"));
            let mut writer = JxkWriter::create(&path, 8, 2, true, 1, 65535).unwrap();
            let mut total_unique = 0u64;
            for b in 0..4usize {
                let base = (b as u64) << 14;
                let mut kmers = vec![base | 10];
                if s < 2 {
                    kmers.push(base | 30);
                    kmers.push(base | 50);
                }
                kmers.sort_unstable();
                let counts = vec![2u16; kmers.len()];
                let payload = encode_jxk_bucket_u16(&kmers, &counts).unwrap();
                writer
                    .write_compressed_bucket(b, kmers.len() as u64, &payload)
                    .unwrap();
                total_unique += kmers.len() as u64;
            }
            writer.finish(total_unique, total_unique * 2).unwrap();
            alt_inputs.push(path.to_string_lossy().into_owned());
        }
        let p2_alt = run_kmerge(KmergeArgs {
            db_inputs: alt_inputs,
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "panel.part2of2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((2, 2)),
            resume: true,
            keep_tmp: false,
            force: false,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();
        let p2_alt_ids = read_pvar_zst_ids(&p2_alt.pvar_path);
        assert_eq!(p2_alt_ids.len(), p2_ids.len() * 2);

        // A job whose kmerge.job.json has published_outputs=None (aborted before publishing)
        // must NOT be allowed to overwrite outputs published by another job on --resume.
        let aborted_tmp = dir.join("aborted_job_tmp");
        let aborted_work = resolve_work_tmp_dir(
            &dir,
            &KmergeArgs {
                db_inputs: Vec::new(),
                sample_ids: None,
                out_dir: dir.clone(),
                prefix: "panel.part2of2".to_string(),
                threads: 1,
                memory_mb: 64,
                freq: 0.2,
                tmp_dir: Some(aborted_tmp.clone()),
                max_run_size_mb: 64,
                bucket_bits: 2,
                min_count: 1,
                part: Some((2, 2)),
                resume: true,
                keep_tmp: false,
                force: false,
                log_path: None,
                progress_callback: None,
            },
        )
        .unwrap();
        fs::create_dir_all(&aborted_work).unwrap();
        let aborted_samples = resolve_samples(&db_inputs, None).unwrap();
        write_job_record(
            &aborted_work,
            &KmergeJobRecord {
                out_dir: normalize_absolute_path(&dir)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                prefix: "panel.part2of2".to_string(),
                part: Some((2, 2)),
                k: 8,
                effective_bucket_bits: 2,
                bucket_start: 2,
                bucket_end: 4,
                min_count: 1,
                freq_bits: 0.2f64.to_bits(),
                samples: collect_sample_fingerprints(&aborted_samples).unwrap(),
                published_outputs: None,
                pending_published_outputs: None,
            },
        )
        .unwrap();
        let aborted_resume_err = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "panel.part2of2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(aborted_tmp),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((2, 2)),
            resume: true,
            keep_tmp: false,
            force: false,
            log_path: None,
            progress_callback: None,
        });
        assert!(aborted_resume_err.is_err());
        assert_eq!(read_pvar_zst_ids(&p2_alt.pvar_path), p2_alt_ids);

        // Running --resume with a corrupt stage2.meta.json (without a verified job record)
        // and !force must refuse to overwrite existing outputs.
        let empty_tmp = dir.join("empty_resume_tmp");
        let corrupt_work = resolve_work_tmp_dir(
            &dir,
            &KmergeArgs {
                db_inputs: Vec::new(),
                sample_ids: None,
                out_dir: dir.clone(),
                prefix: "panel.part2of2".to_string(),
                threads: 1,
                memory_mb: 64,
                freq: 0.2,
                tmp_dir: Some(empty_tmp.clone()),
                max_run_size_mb: 64,
                bucket_bits: 2,
                min_count: 1,
                part: Some((2, 2)),
                resume: true,
                keep_tmp: false,
                force: false,
                log_path: None,
                progress_callback: None,
            },
        )
        .unwrap();
        fs::create_dir_all(&corrupt_work).unwrap();
        fs::write(corrupt_work.join("stage2.meta.json"), b"{not valid json").unwrap();
        let corrupt_ckpt_err = run_kmerge(KmergeArgs {
            db_inputs: db_inputs.clone(),
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "panel.part2of2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(empty_tmp),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((2, 2)),
            resume: true,
            keep_tmp: false,
            force: false,
            log_path: None,
            progress_callback: None,
        });
        assert!(corrupt_ckpt_err.is_err());
        assert_eq!(read_pvar_zst_ids(&p2_alt.pvar_path), p2_alt_ids);

        // Running --force when .psam destination is a directory must fail WITHOUT deleting
        // existing .pgen / .pvar.zst outputs.
        let old_pgen_bytes = fs::read(&p2_alt.pgen_path).unwrap();
        let old_pvar_bytes = fs::read(&p2_alt.pvar_path).unwrap();
        fs::remove_file(&p2_alt.psam_path).unwrap();
        fs::create_dir_all(&p2_alt.psam_path).unwrap();
        let force_blocked = run_kmerge(KmergeArgs {
            db_inputs,
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "panel.part2of2".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: None,
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: Some((2, 2)),
            resume: false,
            keep_tmp: false,
            force: true,
            log_path: None,
            progress_callback: None,
        });
        assert!(force_blocked.is_err());
        assert_eq!(fs::read(&p2_alt.pgen_path).unwrap(), old_pgen_bytes);
        assert_eq!(fs::read(&p2_alt.pvar_path).unwrap(), old_pvar_bytes);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kmerge_repartition_resume_clears_stale_stage1_runs_and_recovers_pending_publish() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_kmerge_repart_resume_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        let shared_tmp = dir.join("tmp");
        fs::create_dir_all(&shared_tmp).unwrap();

        // Non-canonical .jxk inputs force Stage 1 repartitioning.
        // Run 1: 2 surviving k-mers across buckets 0 and 2.
        let mut run1_inputs = Vec::new();
        for s in 0..4usize {
            let path = dir.join(format!("R1_S{s}.jxk"));
            let mut writer = JxkWriter::create(&path, 8, 2, false, 1, 65535).unwrap();
            let mut b0 = vec![10u64];
            let mut b2 = vec![(2u64 << 14) | 10];
            if s < 2 {
                b0.push(30);
                b2.push((2u64 << 14) | 30);
            }
            b0.sort_unstable();
            b2.sort_unstable();
            let c0 = vec![2u16; b0.len()];
            let c2 = vec![2u16; b2.len()];
            writer
                .write_compressed_bucket(
                    0,
                    b0.len() as u64,
                    &encode_jxk_bucket_u16(&b0, &c0).unwrap(),
                )
                .unwrap();
            writer
                .write_compressed_bucket(
                    2,
                    b2.len() as u64,
                    &encode_jxk_bucket_u16(&b2, &c2).unwrap(),
                )
                .unwrap();
            let total = (b0.len() + b2.len()) as u64;
            writer.finish(total, total * 2).unwrap();
            run1_inputs.push(path.to_string_lossy().into_owned());
        }
        let first = run_kmerge(KmergeArgs {
            db_inputs: run1_inputs,
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "repart".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp.clone()),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: None,
            resume: false,
            keep_tmp: true,
            force: true,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();
        assert_eq!(first.n_kmers, 2);

        // Run 2: new inputs with ONLY bucket 0 (1 surviving k-mer); bucket 2 is completely empty.
        // --resume must clear stale bucket_0002/run_*.bin and output exactly 1 row.
        let mut run2_inputs = Vec::new();
        for s in 0..4usize {
            let path = dir.join(format!("R2_S{s}.jxk"));
            let mut writer = JxkWriter::create(&path, 8, 2, false, 1, 65535).unwrap();
            let mut b0 = vec![10u64];
            if s < 2 {
                b0.push(30);
            }
            b0.sort_unstable();
            let c0 = vec![2u16; b0.len()];
            writer
                .write_compressed_bucket(
                    0,
                    b0.len() as u64,
                    &encode_jxk_bucket_u16(&b0, &c0).unwrap(),
                )
                .unwrap();
            writer
                .finish(b0.len() as u64, (b0.len() * 2) as u64)
                .unwrap();
            run2_inputs.push(path.to_string_lossy().into_owned());
        }
        let second = run_kmerge(KmergeArgs {
            db_inputs: run2_inputs.clone(),
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "repart".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp.clone()),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: None,
            resume: true,
            keep_tmp: true,
            force: false,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();
        assert_eq!(second.n_kmers, 1);
        assert_eq!(read_pvar_zst_ids(&second.pvar_path).len(), 1);

        // Simulate a crash right after publish_fileset (pending_published_outputs persisted,
        // published_outputs still None, stage3.done absent): --resume must recover without --force.
        let work_dir = resolve_work_tmp_dir(
            &dir,
            &KmergeArgs {
                db_inputs: Vec::new(),
                sample_ids: None,
                out_dir: dir.clone(),
                prefix: "repart".to_string(),
                threads: 1,
                memory_mb: 64,
                freq: 0.2,
                tmp_dir: Some(shared_tmp.clone()),
                max_run_size_mb: 64,
                bucket_bits: 2,
                min_count: 1,
                part: None,
                resume: true,
                keep_tmp: true,
                force: false,
                log_path: None,
                progress_callback: None,
            },
        )
        .unwrap();
        // Simulate a half-published state (.pvar.zst from pending_published_outputs, .pgen/.psam
        // from an earlier published_outputs) followed by a failed retry that overwrote
        // pending_published_outputs before failing, then a second --resume after clearing the
        // failure: the second --resume must still recognize all on-disk files without --force.
        let mut rec = load_job_record(&work_dir).unwrap();
        let disk_fps = rec.published_outputs.clone().unwrap();
        let old_pvar_fp = FileFingerprint {
            len: 999,
            mtime_nanos: 1,
            content_hash: [11, 22],
            #[cfg(unix)]
            dev: 0,
            #[cfg(unix)]
            ino: 0,
            #[cfg(unix)]
            ctime_secs: 0,
            #[cfg(unix)]
            ctime_nsec: 0,
        };
        rec.published_outputs = Some(PublishedOutputFingerprints {
            pgen: disk_fps.pgen.clone(),
            pvar: Some(old_pvar_fp),
            psam: disk_fps.psam.clone(),
        });
        rec.pending_published_outputs = Some(PublishedOutputFingerprints {
            pgen: None,
            pvar: disk_fps.pvar.clone(),
            psam: None,
        });
        write_job_record(&work_dir, &rec).unwrap();
        remove_file_if_exists(&work_dir.join("stage3.done")).unwrap();

        let consolidated = load_job_record(&work_dir)
            .unwrap()
            .verified_disk_outputs(&dir, "repart")
            .unwrap();
        assert_eq!(consolidated.pvar, disk_fps.pvar);
        assert_eq!(consolidated.pgen, disk_fps.pgen);
        assert_eq!(consolidated.psam, disk_fps.psam);

        // In-place 1-byte mutation with restored mtime (same len & inode) must be caught by
        // ctime mismatch + full-content digest check.
        let orig_psam_meta = fs::metadata(&second.psam_path).unwrap();
        let orig_psam_mtime = orig_psam_meta.modified().unwrap();
        let orig_psam_bytes = fs::read(&second.psam_path).unwrap();
        let mut mutated_psam = orig_psam_bytes.clone();
        let last_non_nl = mutated_psam.iter().rposition(|&b| b != b'\n').unwrap();
        mutated_psam[last_non_nl] = if mutated_psam[last_non_nl] == b'X' {
            b'Y'
        } else {
            b'X'
        };
        {
            let mut f = OpenOptions::new()
                .write(true)
                .open(&second.psam_path)
                .unwrap();
            f.write_all(&mutated_psam).unwrap();
            f.sync_all().unwrap();
            f.set_modified(orig_psam_mtime).unwrap();
        }
        assert!(load_job_record(&work_dir)
            .unwrap()
            .verified_disk_outputs(&dir, "repart")
            .is_none());
        {
            let mut f = OpenOptions::new()
                .write(true)
                .open(&second.psam_path)
                .unwrap();
            f.write_all(&orig_psam_bytes).unwrap();
            f.sync_all().unwrap();
            f.set_modified(orig_psam_mtime).unwrap();
        }

        // Simulate retry 1 failing in publish_fileset after before_publish overwrote
        // pending_published_outputs with new temp fingerprints.
        let mut failed_retry_rec = load_job_record(&work_dir).unwrap();
        failed_retry_rec.published_outputs = Some(consolidated);
        failed_retry_rec.pending_published_outputs = Some(PublishedOutputFingerprints {
            pgen: Some(FileFingerprint {
                len: 123,
                mtime_nanos: 2,
                content_hash: [33, 44],
                #[cfg(unix)]
                dev: 0,
                #[cfg(unix)]
                ino: 0,
                #[cfg(unix)]
                ctime_secs: 0,
                #[cfg(unix)]
                ctime_nsec: 0,
            }),
            pvar: Some(FileFingerprint {
                len: 456,
                mtime_nanos: 2,
                content_hash: [55, 66],
                #[cfg(unix)]
                dev: 0,
                #[cfg(unix)]
                ino: 0,
                #[cfg(unix)]
                ctime_secs: 0,
                #[cfg(unix)]
                ctime_nsec: 0,
            }),
            psam: Some(FileFingerprint {
                len: 789,
                mtime_nanos: 2,
                content_hash: [77, 88],
                #[cfg(unix)]
                dev: 0,
                #[cfg(unix)]
                ino: 0,
                #[cfg(unix)]
                ctime_secs: 0,
                #[cfg(unix)]
                ctime_nsec: 0,
            }),
        });
        write_job_record(&work_dir, &failed_retry_rec).unwrap();

        // Simulate copy-fallback publish (new inodes with byte-identical contents): --resume
        // must still recognize ownership via content signature.
        for path in [&second.pgen_path, &second.pvar_path, &second.psam_path] {
            let bytes = fs::read(path).unwrap();
            let copy_tmp = path.with_extension("copy_tmp");
            fs::write(&copy_tmp, &bytes).unwrap();
            fs::rename(&copy_tmp, path).unwrap();
        }

        // Full-content digest must reject a same-length, new-inode file with a 1-byte mutation
        // even if the mutation sits deep inside a >256 KiB file.
        let big_a = dir.join("big_a.psam");
        let big_b = dir.join("big_b.psam");
        let mut payload = vec![b'A'; 300 * 1024];
        fs::write(&big_a, &payload).unwrap();
        payload[100 * 1024] = b'B';
        fs::write(&big_b, &payload).unwrap();
        let fp_a = fingerprint_output_file(&big_a).unwrap();
        let fp_b = fingerprint_output_file(&big_b).unwrap();
        assert_eq!(fp_a.len, fp_b.len);
        assert_ne!(fp_a.content_hash, fp_b.content_hash);

        // Before-publish ownership re-verification must reject foreign files placed after startup.
        let mut foreign_check_job = load_job_record(&work_dir).unwrap();
        let backup_psam = fs::read(&second.psam_path).unwrap();
        fs::write(&second.psam_path, b"#FID\tIID\n0\tFOREIGN\n").unwrap();
        let pre_publish_err = verify_outputs_owned_before_publish(
            &dir,
            "repart",
            false,
            true,
            &mut foreign_check_job,
        );
        assert!(pre_publish_err.is_err());
        fs::write(&second.psam_path, &backup_psam).unwrap();

        let recovered = run_kmerge(KmergeArgs {
            db_inputs: run2_inputs,
            sample_ids: None,
            out_dir: dir.clone(),
            prefix: "repart".to_string(),
            threads: 2,
            memory_mb: 64,
            freq: 0.2,
            tmp_dir: Some(shared_tmp),
            max_run_size_mb: 64,
            bucket_bits: 2,
            min_count: 1,
            part: None,
            resume: true,
            keep_tmp: false,
            force: false,
            log_path: None,
            progress_callback: None,
        })
        .unwrap();
        assert_eq!(recovered.n_kmers, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
