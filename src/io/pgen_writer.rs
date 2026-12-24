//! Streaming writer for biallelic hard calls and deterministic presence rows.
//!
//! Hard-call records store the 2-bit genotype track plus phase information.
//! Presence rows use PGEN's constant or 1-bit encodings. Record lengths and
//! block offsets are written only at finish, after the input row count is
//! known; payloads are streamed to sibling scratch files. PVAR may be emitted
//! as plain text or zstd-compressed text.

use crate::imp::types::{DiploidCalls, VariantMeta};
use rayon::prelude::*;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const PGEN_BLOCK_VARIANTS: usize = 1 << 16;
const PGEN_MAX_LD_CHAIN: usize = 64;
const PGEN_DATA_BUF_CAP: usize = 4 << 20;
const PGEN_PVAR_BUF_CAP: usize = 2 << 20;
const PGEN_META_BUF_CAP: usize = 256 << 10;

struct TempPathGuard {
    paths: Vec<PathBuf>,
    armed: bool,
}

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if self.armed {
            for path in &self.paths {
                let _ = fs::remove_file(path);
            }
        }
    }
}

pub(crate) struct PgenWriter {
    pgen_path: PathBuf,
    pvar_path: PathBuf,
    psam_path: PathBuf,
    temp_pgen: PathBuf,
    temp_pvar: PathBuf,
    temp_psam: PathBuf,
    temp_data: PathBuf,
    temp_types: PathBuf,
    temp_lengths: PathBuf,
    data: BufWriter<File>,
    types: BufWriter<File>,
    lengths: BufWriter<File>,
    pvar: Option<PvarSink>,
    psam: BufWriter<File>,
    n_samples: usize,
    variant_count: usize,
    max_record_len: u32,
    max_record_type: u8,
    block_bytes: Vec<u64>,
    hardcall_state: HardcallEncodeState,
    overwrite_existing: bool,
    finished: bool,
}

enum PvarSink {
    Plain(BufWriter<File>),
    Zstd(BufWriter<zstd::stream::write::Encoder<'static, BufWriter<File>>>),
}

impl Write for PvarSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(writer) => writer.write(buf),
            Self::Zstd(writer) => writer.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(writer) => writer.flush(),
            Self::Zstd(writer) => writer.flush(),
        }
    }
}

impl PvarSink {
    fn finish(self) -> std::io::Result<()> {
        match self {
            Self::Plain(mut writer) => writer.flush(),
            Self::Zstd(writer) => {
                let encoder = writer
                    .into_inner()
                    .map_err(std::io::IntoInnerError::into_error)?;
                let mut writer = encoder.finish()?;
                writer.flush()
            }
        }
    }
}

impl PgenWriter {
    pub(crate) fn create(prefix: &Path, samples: &[String]) -> Result<Self, String> {
        Self::create_with_options(prefix, samples, false, false)
    }

    /// Create a native PGEN writer whose completed fileset replaces existing
    /// output members. This preserves the overwrite behavior of the generic
    /// `gformat` conversion path; kmerge and imputation continue to use the
    /// safer no-overwrite constructor above.
    pub(crate) fn create_overwrite(prefix: &Path, samples: &[String]) -> Result<Self, String> {
        Self::create_with_options(prefix, samples, false, true)
    }

    pub(crate) fn create_overwrite_with_options(
        prefix: &Path,
        samples: &[String],
        compress_pvar: bool,
    ) -> Result<Self, String> {
        Self::create_with_options(prefix, samples, compress_pvar, true)
    }

    fn create_with_options(
        prefix: &Path,
        samples: &[String],
        compress_pvar: bool,
        overwrite_existing: bool,
    ) -> Result<Self, String> {
        if samples.is_empty() {
            return Err("PGEN output requires at least one sample".to_owned());
        }
        if samples.len() > u32::MAX as usize {
            return Err("PGEN output sample count exceeds the format limit".to_owned());
        }
        for sample in samples {
            if sample.is_empty() || sample.chars().any(char::is_whitespace) {
                return Err(format!(
                    "PGEN sample IDs must be nonempty and contain no whitespace: {sample:?}"
                ));
            }
        }
        let prefix = normalize_prefix(prefix);
        let pgen_path = append_suffix(&prefix, ".pgen");
        let pvar_path = append_suffix(&prefix, if compress_pvar { ".pvar.zst" } else { ".pvar" });
        let psam_path = append_suffix(&prefix, ".psam");
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|err| format!("system clock cannot name temporary PGEN files: {err}"))?
            .as_nanos();
        let temp_stem = format!(".tmp.{}.{nonce}", std::process::id());
        let temp_pgen = append_suffix(&prefix, &format!("{temp_stem}.pgen"));
        let temp_pvar_suffix = if compress_pvar {
            format!("{temp_stem}.pvar.zst")
        } else {
            format!("{temp_stem}.pvar")
        };
        let temp_pvar = append_suffix(&prefix, &temp_pvar_suffix);
        let temp_psam = append_suffix(&prefix, &format!("{temp_stem}.psam"));
        let temp_data = append_suffix(&prefix, &format!("{temp_stem}.records"));
        let temp_types = append_suffix(&prefix, &format!("{temp_stem}.types"));
        let temp_lengths = append_suffix(&prefix, &format!("{temp_stem}.lengths"));
        let mut temp_guard = TempPathGuard {
            paths: vec![
                temp_pgen.clone(),
                temp_pvar.clone(),
                temp_psam.clone(),
                temp_data.clone(),
                temp_types.clone(),
                temp_lengths.clone(),
            ],
            armed: true,
        };
        let pvar_file = create_temp_file(&temp_pvar)
            .map_err(|err| format!("create {}: {err}", temp_pvar.display()))?;
        let mut pvar = if compress_pvar {
            PvarSink::Zstd(BufWriter::with_capacity(
                1 << 20,
                zstd::stream::write::Encoder::new(BufWriter::new(pvar_file), 3)
                    .map_err(|err| format!("create zstd encoder {}: {err}", temp_pvar.display()))?,
            ))
        } else {
            PvarSink::Plain(BufWriter::with_capacity(PGEN_PVAR_BUF_CAP, pvar_file))
        };
        writeln!(
            pvar,
            "##INFO=<ID=PR,Number=0,Type=Flag,Description=\"Provisional reference allele\">"
        )
        .and_then(|_| writeln!(pvar, "#CHROM\tPOS\tID\tREF\tALT\tINFO"))
        .map_err(|err| format!("write {}: {err}", temp_pvar.display()))?;
        let mut psam = BufWriter::with_capacity(
            PGEN_META_BUF_CAP,
            create_temp_file(&temp_psam)
                .map_err(|err| format!("create {}: {err}", temp_psam.display()))?,
        );
        writeln!(psam, "#FID\tIID")
            .map_err(|err| format!("write {}: {err}", temp_psam.display()))?;
        for sample in samples {
            writeln!(psam, "0\t{sample}")
                .map_err(|err| format!("write {}: {err}", temp_psam.display()))?;
        }
        let data = BufWriter::with_capacity(
            PGEN_DATA_BUF_CAP,
            create_temp_file(&temp_data)
                .map_err(|err| format!("create {}: {err}", temp_data.display()))?,
        );
        let types = BufWriter::with_capacity(
            PGEN_META_BUF_CAP,
            create_temp_file(&temp_types)
                .map_err(|err| format!("create {}: {err}", temp_types.display()))?,
        );
        let lengths = BufWriter::with_capacity(
            1 << 20,
            create_temp_file(&temp_lengths)
                .map_err(|err| format!("create {}: {err}", temp_lengths.display()))?,
        );
        let writer = Self {
            pgen_path,
            pvar_path,
            psam_path,
            temp_pgen,
            temp_pvar,
            temp_psam,
            temp_data,
            temp_types,
            temp_lengths,
            data,
            types,
            lengths,
            pvar: Some(pvar),
            psam,
            n_samples: samples.len(),
            variant_count: 0,
            max_record_len: 0,
            max_record_type: 0,
            block_bytes: Vec::new(),
            hardcall_state: HardcallEncodeState::default(),
            overwrite_existing,
            finished: false,
        };
        temp_guard.armed = false;
        Ok(writer)
    }

    pub(crate) fn write_row(
        &mut self,
        meta: &VariantMeta,
        calls: &DiploidCalls,
        dosage: Option<&[f32]>,
    ) -> Result<(), String> {
        if calls.len() != self.n_samples {
            return Err(format!(
                "{}:{} has {} calls; PGEN output expects {}",
                meta.chrom,
                meta.pos,
                calls.len(),
                self.n_samples
            ));
        }
        if dosage.is_some() {
            return Err(format!(
                "{}:{} has posterior dosage values; this PGEN writer currently stores phased hard calls only",
                meta.chrom, meta.pos
            ));
        }
        if meta.alt_alleles.len() != 1 {
            return Err(format!(
                "PGEN output supports biallelic variants only; {}:{} has {} ALT alleles",
                meta.chrom,
                meta.pos,
                meta.alt_alleles.len()
            ));
        }
        for (name, value) in [
            ("chromosome", meta.chrom.as_str()),
            ("variant ID", meta.id.as_str()),
            ("REF allele", meta.ref_allele.as_str()),
            ("ALT allele", meta.alt_alleles[0].as_str()),
        ] {
            if value.is_empty() || value.chars().any(char::is_whitespace) {
                return Err(format!(
                    "PGEN {name} at {}:{} must be nonempty and contain no whitespace",
                    meta.chrom, meta.pos
                ));
            }
        }
        if meta.pos == 0 || meta.pos > i32::MAX as u64 {
            return Err(format!(
                "PGEN position {}:{} is outside the supported positive 32-bit range",
                meta.chrom, meta.pos
            ));
        }

        let mut row = Vec::with_capacity(self.n_samples);
        for (sample, call) in calls.iter().enumerate() {
            call.validate_alleles(meta.allele_count())?;
            let g = match call.alleles {
                [Some(0), Some(0)] => 0i8,
                [Some(0), Some(1)] | [Some(1), Some(0)] => 1i8,
                [Some(1), Some(1)] => 2i8,
                [None, None] => -9i8,
                _ => {
                    return Err(format!(
                        "PGEN output requires complete biallelic hard calls at {}:{} sample {}",
                        meta.chrom,
                        meta.pos,
                        sample + 1
                    ));
                }
            };
            row.push(g);
        }

        let phase_info = encode_optional_phase_track(calls);
        let id = if meta.id.is_empty() {
            "."
        } else {
            meta.id.as_str()
        };
        self.write_hardcall_row_with_phase(
            meta.chrom.as_str(),
            meta.pos,
            id,
            meta.ref_allele.as_str(),
            meta.alt_alleles[0].as_str(),
            &row,
            phase_info.as_deref(),
        )
    }

    /// Write an unphased biallelic hard-call row from JanusX's compact
    /// genotype coding (0, 1, 2, and a negative value for missing).
    ///
    /// Emits PLINK 2 spec-compliant Mode `0x10` records (types `0..=7`:
    /// all-0, sparse difflist, 1-bit + difflist, LD-compressed
    /// direct/inverted, and uncompressed 2-bit fallback) with no phase
    /// auxiliary track.
    pub(crate) fn write_hardcall_row(
        &mut self,
        chrom: &str,
        pos: u64,
        id: &str,
        ref_allele: &str,
        alt_allele: &str,
        row: &[i8],
    ) -> Result<(), String> {
        self.write_hardcall_row_with_phase(chrom, pos, id, ref_allele, alt_allele, row, None)
    }

    /// Write a biallelic hard-call row with an optional PLINK 2 aux2 phase
    /// track. When `phase_track` is `Some(bytes)` and non-empty, bit `0x10` is
    /// set on the compressed record type and `bytes` are appended immediately
    /// after the compressed hard-call payload. When `None`, zero extra phase
    /// bytes are emitted so unphased files stay in 4-bit type table mode.
    pub(crate) fn write_hardcall_row_with_phase(
        &mut self,
        chrom: &str,
        pos: u64,
        id: &str,
        ref_allele: &str,
        alt_allele: &str,
        row: &[i8],
        phase_track: Option<&[u8]>,
    ) -> Result<(), String> {
        if row.len() != self.n_samples {
            return Err(format!(
                "{chrom}:{pos} has {} calls; PGEN output expects {}",
                row.len(),
                self.n_samples
            ));
        }
        if chrom.is_empty() || chrom.chars().any(char::is_whitespace) {
            return Err(format!(
                "PGEN chromosome at {chrom}:{pos} must be nonempty and contain no whitespace"
            ));
        }
        if pos == 0 || pos > i32::MAX as u64 {
            return Err(format!(
                "PGEN position {chrom}:{pos} is outside the supported positive 32-bit range"
            ));
        }
        for (name, value) in [
            ("variant ID", id),
            ("REF allele", ref_allele),
            ("ALT allele", alt_allele),
        ] {
            if value.is_empty() || value.chars().any(char::is_whitespace) {
                return Err(format!(
                    "PGEN {name} at {chrom}:{pos} must be nonempty and contain no whitespace"
                ));
            }
        }

        let allow_ld = (self.variant_count % PGEN_BLOCK_VARIANTS) != 0;
        let hc_type = encode_hardcall_row_compressed(row, allow_ld, &mut self.hardcall_state);
        let phase_opt = phase_track.filter(|b| !b.is_empty());
        let (record_type, record_len) = if let Some(phase_bytes) = phase_opt {
            (
                hc_type | 0x10,
                self.hardcall_state.best_record.len() + phase_bytes.len(),
            )
        } else {
            (hc_type, self.hardcall_state.best_record.len())
        };
        self.start_record(record_type, record_len)?;
        self.data
            .write_all(&self.hardcall_state.best_record)
            .map_err(|err| format!("write {}: {err}", self.temp_data.display()))?;
        if let Some(phase_bytes) = phase_opt {
            self.data
                .write_all(phase_bytes)
                .map_err(|err| format!("write {}: {err}", self.temp_data.display()))?;
        }
        self.write_pvar_row(
            chrom.as_bytes(),
            pos,
            id.as_bytes(),
            ref_allele.as_bytes(),
            alt_allele.as_bytes(),
        )
    }

    #[inline]
    pub(crate) fn variant_count(&self) -> usize {
        self.variant_count
    }

    /// Write a batch of pre-encoded unphased hard-call chunks produced by
    /// `encode_hardcall_rows_parallel` alongside their PVAR metadata.
    pub(crate) fn write_encoded_hardcall_chunks(
        &mut self,
        chunks: &[EncodedHardcallChunk],
        metas: &[HardcallRowMeta<'_>],
    ) -> Result<(), String> {
        let total_rows: usize = chunks.iter().map(|c| c.types.len()).sum();
        if total_rows != metas.len() {
            return Err(format!(
                "PGEN batch row count mismatch: encoded={total_rows}, metas={}",
                metas.len()
            ));
        }
        if total_rows == 0 {
            return Ok(());
        }
        for meta in metas {
            validate_hardcall_meta(meta)?;
        }
        // Reset streaming LD anchor so a subsequent single-row write cannot
        // reference a stale anchor from before this parallel batch.
        self.hardcall_state.has_anchor = false;
        self.hardcall_state.ld_chain_len = 0;

        let mut len_bytes_buf: Vec<u8> = Vec::new();
        for chunk in chunks {
            if chunk.types.len() != chunk.lengths.len() {
                return Err("PGEN encoded chunk types/lengths mismatch".to_owned());
            }
            self.data
                .write_all(&chunk.payload)
                .map_err(|err| format!("write {}: {err}", self.temp_data.display()))?;
            self.types
                .write_all(&chunk.types)
                .map_err(|err| format!("write {}: {err}", self.temp_types.display()))?;
            len_bytes_buf.clear();
            len_bytes_buf.reserve(chunk.lengths.len() * 4);
            for &len in &chunk.lengths {
                len_bytes_buf.extend_from_slice(&len.to_le_bytes());
                self.variant_count += 1;
                if self.variant_count % PGEN_BLOCK_VARIANTS == 1 {
                    self.block_bytes.push(0);
                }
                if let Some(block) = self.block_bytes.last_mut() {
                    *block = block.saturating_add(len as u64);
                }
            }
            self.lengths
                .write_all(&len_bytes_buf)
                .map_err(|err| format!("write {}: {err}", self.temp_lengths.display()))?;
            self.max_record_len = self.max_record_len.max(chunk.max_record_len);
            self.max_record_type = self.max_record_type.max(chunk.max_record_type);
        }

        for meta in metas {
            self.write_pvar_row(
                meta.chrom.as_bytes(),
                meta.pos,
                meta.id.as_bytes(),
                meta.ref_allele.as_bytes(),
                meta.alt_allele.as_bytes(),
            )?;
        }
        Ok(())
    }

    /// Encode and write a batch of unphased hard-call rows in parallel across
    /// the active Rayon thread pool.
    #[allow(dead_code)]
    pub(crate) fn write_hardcall_batch<'a, F>(
        &mut self,
        metas: &[HardcallRowMeta<'_>],
        get_row: F,
    ) -> Result<(), String>
    where
        F: Fn(usize) -> &'a [i8] + Sync,
    {
        if metas.is_empty() {
            return Ok(());
        }
        for meta in metas {
            validate_hardcall_meta(meta)?;
        }
        let chunks = encode_hardcall_rows_parallel(
            self.n_samples,
            self.variant_count,
            metas.len(),
            get_row,
        )?;
        self.write_encoded_hardcall_chunks(&chunks, metas)
    }

    /// Validate, encode, and write a batch of phased imputation rows in parallel
    /// across `worker_pool`, matching `write_row` semantics for biallelic hard
    /// calls and PLINK 2 aux2 phase tracks.
    pub(crate) fn write_phased_rows_parallel(
        &mut self,
        rows: &[&crate::imp::types::PhasedRow],
        worker_pool: &rayon::ThreadPool,
    ) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        let n_threads = worker_pool.current_num_threads().max(1);
        if n_threads <= 1 || rows.len() <= 32 {
            for row in rows {
                self.write_row(&row.meta, &row.calls, None)?;
            }
            return Ok(());
        }

        let n_samples = self.n_samples;
        let mut metas = Vec::with_capacity(rows.len());
        for row in rows {
            if row.calls.len() != n_samples {
                return Err(format!(
                    "{}:{} has {} calls; PGEN output expects {}",
                    row.meta.chrom,
                    row.meta.pos,
                    row.calls.len(),
                    n_samples
                ));
            }
            if row.meta.alt_alleles.len() != 1 {
                return Err(format!(
                    "PGEN output supports biallelic variants only; {}:{} has {} ALT alleles",
                    row.meta.chrom,
                    row.meta.pos,
                    row.meta.alt_alleles.len()
                ));
            }
            let id = if row.meta.id.is_empty() {
                "."
            } else {
                row.meta.id.as_str()
            };
            let meta = HardcallRowMeta {
                chrom: row.meta.chrom.as_str(),
                pos: row.meta.pos,
                id,
                ref_allele: row.meta.ref_allele.as_str(),
                alt_allele: row.meta.alt_alleles[0].as_str(),
            };
            validate_hardcall_meta(&meta)?;
            metas.push(meta);
        }

        let start_variant_idx = self.variant_count;
        let target_chunks = (n_threads * 2).min(rows.len().div_ceil(64)).max(1);
        let chunk_rows = rows.len().div_ceil(target_chunks).clamp(64, 512);
        let n_chunks = rows.len().div_ceil(chunk_rows);

        let chunks: Vec<EncodedHardcallChunk> = worker_pool.install(|| {
            (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let sub_start = chunk_idx * chunk_rows;
                    let sub_end = (sub_start + chunk_rows).min(rows.len());
                    let sub_len = sub_end - sub_start;
                    let mut state = HardcallEncodeState::default();
                    let mut row_i8 = vec![0i8; n_samples];
                    let mut het_states = Vec::with_capacity(n_samples);
                    let mut payload = Vec::with_capacity(sub_len * (n_samples.div_ceil(8) + 8));
                    let mut types = Vec::with_capacity(sub_len);
                    let mut lengths = Vec::with_capacity(sub_len);
                    let mut max_record_len = 0u32;
                    let mut max_record_type = 0u8;

                    for local_idx in 0..sub_len {
                        let row_idx = sub_start + local_idx;
                        let row = rows[row_idx];
                        let allele_count = row.meta.allele_count();
                        het_states.clear();
                        for (sample, call) in row.calls.iter().enumerate() {
                            call.validate_alleles(allele_count)?;
                            let g = match call.alleles {
                                [Some(0), Some(0)] => 0i8,
                                [Some(0), Some(1)] => {
                                    het_states.push(if call.phased { 1u8 } else { 0u8 });
                                    1i8
                                }
                                [Some(1), Some(0)] => {
                                    het_states.push(if call.phased { 2u8 } else { 0u8 });
                                    1i8
                                }
                                [Some(1), Some(1)] => 2i8,
                                [None, None] => -9i8,
                                _ => {
                                    return Err(format!(
                                        "PGEN output requires complete biallelic hard calls at {}:{} sample {}",
                                        row.meta.chrom,
                                        row.meta.pos,
                                        sample + 1
                                    ));
                                }
                            };
                            row_i8[sample] = g;
                        }
                        let global_idx = start_variant_idx + row_idx;
                        let allow_ld = local_idx > 0 && (global_idx % PGEN_BLOCK_VARIANTS) != 0;
                        let hc_type = encode_hardcall_row_compressed(&row_i8, allow_ld, &mut state);
                        let phase_opt = encode_phase_track_from_het_states(&het_states);
                        let (record_type, record_len) = match phase_opt.as_deref() {
                            Some(phase_bytes) if !phase_bytes.is_empty() => {
                                (hc_type | 0x10, state.best_record.len() + phase_bytes.len())
                            }
                            _ => (hc_type, state.best_record.len()),
                        };
                        if record_len > u32::MAX as usize {
                            return Err(
                                "PGEN record exceeds the 32-bit record-length limit".to_owned()
                            );
                        }
                        let encoded_len = record_len as u32;
                        payload.extend_from_slice(&state.best_record);
                        if let Some(phase_bytes) = phase_opt.as_deref() {
                            if !phase_bytes.is_empty() {
                                payload.extend_from_slice(phase_bytes);
                            }
                        }
                        types.push(record_type);
                        lengths.push(encoded_len);
                        max_record_len = max_record_len.max(encoded_len);
                        max_record_type = max_record_type.max(record_type);
                    }

                    Ok(EncodedHardcallChunk {
                        payload,
                        types,
                        lengths,
                        max_record_len,
                        max_record_type,
                    })
                })
                .collect::<Result<Vec<EncodedHardcallChunk>, String>>()
        })?;

        self.write_encoded_hardcall_chunks(&chunks, &metas)
    }

    /// Flush streaming buffers while keeping the temporary PGEN files
    /// unpublished. `finish` performs the final header/index assembly and
    /// publication.
    pub(crate) fn flush(&mut self) -> Result<(), String> {
        self.data
            .flush()
            .map_err(|err| format!("flush {}: {err}", self.temp_data.display()))?;
        self.types
            .flush()
            .map_err(|err| format!("flush {}: {err}", self.temp_types.display()))?;
        self.lengths
            .flush()
            .map_err(|err| format!("flush {}: {err}", self.temp_lengths.display()))?;
        self.pvar
            .as_mut()
            .ok_or_else(|| "PGEN PVAR writer is unavailable".to_owned())?
            .flush()
            .map_err(|err| format!("flush {}: {err}", self.temp_pvar.display()))?;
        self.psam
            .flush()
            .map_err(|err| format!("flush {}: {err}", self.temp_psam.display()))?;
        Ok(())
    }

    fn start_record(&mut self, record_type: u8, record_len: usize) -> Result<(), String> {
        if record_len > u32::MAX as usize {
            return Err("PGEN record exceeds the 32-bit record-length limit".to_owned());
        }
        let encoded_len = record_len as u32;
        self.types
            .write_all(&[record_type])
            .map_err(|err| format!("write {}: {err}", self.temp_types.display()))?;
        self.lengths
            .write_all(&encoded_len.to_le_bytes())
            .map_err(|err| format!("write {}: {err}", self.temp_lengths.display()))?;
        self.variant_count += 1;
        self.max_record_len = self.max_record_len.max(encoded_len);
        self.max_record_type = self.max_record_type.max(record_type);
        if self.variant_count % PGEN_BLOCK_VARIANTS == 1 {
            self.block_bytes.push(0);
        }
        if let Some(block) = self.block_bytes.last_mut() {
            *block = block.saturating_add(record_len as u64);
        }
        Ok(())
    }

    fn write_pvar_row(
        &mut self,
        chrom: &[u8],
        pos: u64,
        id: &[u8],
        ref_allele: &[u8],
        alt_allele: &[u8],
    ) -> Result<(), String> {
        let pvar = self
            .pvar
            .as_mut()
            .ok_or_else(|| "PGEN PVAR writer is unavailable".to_owned())?;
        let mut pos_buf = [0u8; 20];
        let pos_bytes = format_u64_ascii(pos, &mut pos_buf);
        pvar.write_all(chrom)
            .and_then(|_| pvar.write_all(b"\t"))
            .and_then(|_| pvar.write_all(pos_bytes))
            .and_then(|_| pvar.write_all(b"\t"))
            .and_then(|_| pvar.write_all(id))
            .and_then(|_| pvar.write_all(b"\t"))
            .and_then(|_| pvar.write_all(ref_allele))
            .and_then(|_| pvar.write_all(b"\t"))
            .and_then(|_| pvar.write_all(alt_allele))
            .and_then(|_| pvar.write_all(b"\tPR\n"))
            .map_err(|err| format!("write {}: {err}", self.temp_pvar.display()))
    }

    pub(crate) fn finish(mut self) -> Result<(), String> {
        self.flush()?;
        let pvar = self
            .pvar
            .take()
            .ok_or_else(|| "PGEN PVAR writer is unavailable".to_owned())?;
        pvar.finish()
            .map_err(|err| format!("finish {}: {err}", self.temp_pvar.display()))?;
        if self.variant_count == 0 {
            return Err("PGEN output contains zero variants".to_owned());
        }
        if self.variant_count > u32::MAX as usize {
            return Err("PGEN output variant count exceeds the format limit".to_owned());
        }

        let length_bytes = record_length_bytes(self.max_record_len);
        let use_4bit_types = self.max_record_type < 16;
        let format = if use_4bit_types {
            length_bytes - 1
        } else {
            4 + length_bytes - 1
        };
        let block_count = self.variant_count.div_ceil(PGEN_BLOCK_VARIANTS);
        let offsets_end = 12usize
            .checked_add(
                block_count
                    .checked_mul(8)
                    .ok_or_else(|| "PGEN offset table overflow".to_owned())?,
            )
            .ok_or_else(|| "PGEN header size overflow".to_owned())?;
        let type_table_bytes = total_type_table_bytes(self.variant_count, use_4bit_types)?;
        let length_table_bytes = self
            .variant_count
            .checked_mul(length_bytes)
            .ok_or_else(|| "PGEN record-length table overflow".to_owned())?;
        let data_start = offsets_end
            .checked_add(type_table_bytes)
            .and_then(|value| value.checked_add(length_table_bytes))
            .ok_or_else(|| "PGEN data offset overflow".to_owned())? as u64;
        let mut block_offsets = Vec::with_capacity(block_count);
        let mut offset = data_start;
        for bytes in &self.block_bytes {
            block_offsets.push(offset);
            offset = offset
                .checked_add(*bytes)
                .ok_or_else(|| "PGEN data offset overflow".to_owned())?;
        }

        let mut pgen = BufWriter::with_capacity(
            PGEN_DATA_BUF_CAP,
            create_temp_file(&self.temp_pgen)
                .map_err(|err| format!("create {}: {err}", self.temp_pgen.display()))?,
        );
        pgen.write_all(&[0x6c, 0x1b, 0x10])
            .and_then(|_| pgen.write_all(&(self.variant_count as u32).to_le_bytes()))
            .and_then(|_| pgen.write_all(&(self.n_samples as u32).to_le_bytes()))
            .and_then(|_| pgen.write_all(&[format as u8]))
            .map_err(|err| format!("write {} header: {err}", self.temp_pgen.display()))?;
        for block_offset in &block_offsets {
            pgen.write_all(&block_offset.to_le_bytes())
                .map_err(|err| format!("write {} offsets: {err}", self.temp_pgen.display()))?;
        }
        let mut lengths = BufReader::with_capacity(
            1 << 20,
            File::open(&self.temp_lengths)
                .map_err(|err| format!("open {}: {err}", self.temp_lengths.display()))?,
        );
        let mut types = BufReader::with_capacity(
            PGEN_META_BUF_CAP,
            File::open(&self.temp_types)
                .map_err(|err| format!("open {}: {err}", self.temp_types.display()))?,
        );
        let mut row_start = 0usize;
        let mut block_types = Vec::with_capacity(self.variant_count.min(PGEN_BLOCK_VARIANTS));
        let mut packed_types = Vec::new();
        let mut raw_len_buf = vec![0u8; 64 * 1024];
        let mut packed_lens = Vec::with_capacity(16 * 1024 * length_bytes);
        for _ in 0..block_count {
            let rows = (self.variant_count - row_start).min(PGEN_BLOCK_VARIANTS);
            block_types.resize(rows, 0);
            types
                .read_exact(&mut block_types)
                .map_err(|err| format!("read {}: {err}", self.temp_types.display()))?;
            write_block_record_types(&mut pgen, &block_types, use_4bit_types, &mut packed_types)
                .map_err(|err| format!("write {} record types: {err}", self.temp_pgen.display()))?;
            let mut rem = rows;
            while rem > 0 {
                let take = rem.min(raw_len_buf.len() / 4);
                let byte_len = take * 4;
                lengths
                    .read_exact(&mut raw_len_buf[..byte_len])
                    .map_err(|err| format!("read {}: {err}", self.temp_lengths.display()))?;
                if length_bytes == 4 {
                    pgen.write_all(&raw_len_buf[..byte_len]).map_err(|err| {
                        format!("write {} record lengths: {err}", self.temp_pgen.display())
                    })?;
                } else {
                    packed_lens.clear();
                    for chunk in raw_len_buf[..byte_len].chunks_exact(4) {
                        packed_lens.extend_from_slice(&chunk[..length_bytes]);
                    }
                    pgen.write_all(&packed_lens).map_err(|err| {
                        format!("write {} record lengths: {err}", self.temp_pgen.display())
                    })?;
                }
                rem -= take;
            }
            row_start += rows;
        }
        let mut records = BufReader::with_capacity(
            1 << 20,
            File::open(&self.temp_data)
                .map_err(|err| format!("open {}: {err}", self.temp_data.display()))?,
        );
        std::io::copy(&mut records, &mut pgen)
            .map_err(|err| format!("copy PGEN records: {err}"))?;
        pgen.flush()
            .map_err(|err| format!("flush {}: {err}", self.temp_pgen.display()))?;
        drop(pgen);

        // Publish each completed temporary file. The no-overwrite mode uses
        // hard links or create-new copies; overwrite mode backs up replaced
        // members and restores them if publishing a later member fails.
        let publications = [
            (self.temp_pvar.as_path(), self.pvar_path.as_path()),
            (self.temp_psam.as_path(), self.psam_path.as_path()),
            (self.temp_pgen.as_path(), self.pgen_path.as_path()),
        ];
        let backup_suffix = format!(".bak.{}", std::process::id());
        publish_fileset(&publications, self.overwrite_existing, &backup_suffix)?;
        self.finished = true;
        for path in [
            &self.temp_pgen,
            &self.temp_pvar,
            &self.temp_psam,
            &self.temp_data,
            &self.temp_types,
            &self.temp_lengths,
        ] {
            let _ = fs::remove_file(path);
        }
        Ok(())
    }
}

/// Publish a completed file without replacing an existing destination.
///
/// Some SMB implementations reject hard links with `ENOTSUP` (errno 45)
/// even when ordinary rename and copy operations are supported.  Fall back to
/// a create-new copy in that case so callers retain the no-overwrite contract
/// on those filesystems.
pub(crate) fn publish_without_overwrite(source: &Path, destination: &Path) -> std::io::Result<()> {
    match fs::hard_link(source, destination) {
        Ok(()) => Ok(()),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::Unsupported | std::io::ErrorKind::InvalidInput
            ) || error.raw_os_error() == Some(45) =>
        {
            copy_without_overwrite(source, destination)
        }
        Err(error) => Err(error),
    }
}

fn publish_fileset(
    publications: &[(&Path, &Path)],
    overwrite_existing: bool,
    backup_suffix: &str,
) -> Result<(), String> {
    if !overwrite_existing {
        let mut published: Vec<&Path> = Vec::with_capacity(publications.len());
        for &(source, destination) in publications {
            if let Err(err) = publish_without_overwrite(source, destination) {
                let mut rollback_errs = Vec::new();
                for path in published.iter().rev() {
                    if let Err(rb_err) = fs::remove_file(path) {
                        rollback_errs.push(format!("cleanup {} failed: {rb_err}", path.display()));
                    }
                }
                return Err(format_publish_error(destination, &err, &rollback_errs));
            }
            published.push(destination);
        }
        return Ok(());
    }

    for &(_, destination) in publications {
        if destination.is_dir() {
            return Err(format!(
                "publish PGEN fileset member {} failed: destination is a directory",
                destination.display()
            ));
        }
    }

    struct PublishedMember<'a> {
        destination: &'a Path,
        backup: Option<PathBuf>,
    }
    let rollback = |published: &[PublishedMember<'_>]| -> Vec<String> {
        let mut rollback_errs = Vec::new();
        for member in published.iter().rev() {
            if let Some(backup) = &member.backup {
                if let Err(rb_err) = fs::rename(backup, member.destination) {
                    rollback_errs.push(format!(
                        "restore {} from backup {} failed: {rb_err}",
                        member.destination.display(),
                        backup.display()
                    ));
                }
            } else if let Err(rb_err) = fs::remove_file(member.destination) {
                rollback_errs.push(format!(
                    "cleanup {} failed: {rb_err}",
                    member.destination.display()
                ));
            }
        }
        rollback_errs
    };

    let mut published: Vec<PublishedMember<'_>> = Vec::with_capacity(publications.len());
    for &(source, destination) in publications {
        let backup = if fs::symlink_metadata(destination).is_ok() {
            let bak_path = append_suffix(destination, backup_suffix);
            if let Err(err) = fs::rename(destination, &bak_path) {
                let rollback_errs = rollback(&published);
                return Err(format_publish_error(
                    destination,
                    &format!("backup existing failed: {err}"),
                    &rollback_errs,
                ));
            }
            Some(bak_path)
        } else {
            None
        };

        if let Err(err) = fs::rename(source, destination) {
            let mut rollback_errs = Vec::new();
            if let Some(bak_path) = &backup {
                if let Err(rb_err) = fs::rename(bak_path, destination) {
                    rollback_errs.push(format!(
                        "restore {} from backup {} failed: {rb_err}",
                        destination.display(),
                        bak_path.display()
                    ));
                }
            }
            rollback_errs.extend(rollback(&published));
            return Err(format_publish_error(destination, &err, &rollback_errs));
        }
        published.push(PublishedMember {
            destination,
            backup,
        });
    }

    for member in published {
        if let Some(bak_path) = member.backup {
            let _ = fs::remove_file(bak_path);
        }
    }
    Ok(())
}

fn format_publish_error(
    destination: &Path,
    cause: &dyn std::fmt::Display,
    rollback_errs: &[String],
) -> String {
    if rollback_errs.is_empty() {
        format!(
            "publish PGEN fileset member {} failed: {cause}",
            destination.display()
        )
    } else {
        format!(
            "publish PGEN fileset member {} failed: {cause}; rollback failures: {}",
            destination.display(),
            rollback_errs.join("; ")
        )
    }
}

fn copy_without_overwrite(source: &Path, destination: &Path) -> std::io::Result<()> {
    let mut input = File::open(source)?;
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    let result = std::io::copy(&mut input, &mut output).and_then(|_| output.flush());
    if let Err(error) = result {
        drop(output);
        let _ = fs::remove_file(destination);
        return Err(error);
    }
    Ok(())
}

impl Drop for PgenWriter {
    fn drop(&mut self) {
        if !self.finished {
            for path in [
                &self.temp_pgen,
                &self.temp_pvar,
                &self.temp_psam,
                &self.temp_data,
                &self.temp_types,
                &self.temp_lengths,
            ] {
                let _ = fs::remove_file(path);
            }
        }
    }
}

fn normalize_prefix(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    for suffix in [".pvar.zst", ".pgen", ".pvar", ".psam"] {
        if text.to_ascii_lowercase().ends_with(suffix) {
            return PathBuf::from(&text[..text.len() - suffix.len()]);
        }
    }
    path.to_path_buf()
}

fn append_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut output = prefix.as_os_str().to_os_string();
    output.push(suffix);
    PathBuf::from(output)
}

fn lock_path_for_prefix(prefix: &Path) -> PathBuf {
    let file_name = prefix
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "pfile".to_owned());
    prefix.with_file_name(format!(".{file_name}.pfile.lock"))
}

struct PublishPrefixLock {
    path: PathBuf,
    _file: File,
}

impl PublishPrefixLock {
    #[cfg(unix)]
    fn acquire(path: PathBuf) -> Result<Self, String> {
        use std::os::unix::fs::MetadataExt;
        use std::os::unix::io::AsRawFd;
        loop {
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .open(&path)
                .map_err(|err| format!("open publish lock {}: {err}", path.display()))?;
            loop {
                let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
                if rc == 0 {
                    break;
                }
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("acquire publish lock {}: {err}", path.display()));
            }
            let fd_meta = file
                .metadata()
                .map_err(|err| format!("stat publish lock fd {}: {err}", path.display()))?;
            if let Ok(path_meta) = fs::metadata(&path) {
                if fd_meta.dev() == path_meta.dev() && fd_meta.ino() == path_meta.ino() {
                    return Ok(Self { path, _file: file });
                }
            }
        }
    }

    #[cfg(not(unix))]
    fn acquire(path: PathBuf) -> Result<Self, String> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|err| format!("open publish lock {}: {err}", path.display()))?;
        Ok(Self { path, _file: file })
    }
}

impl Drop for PublishPrefixLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn create_temp_file(path: &Path) -> Result<File, std::io::Error> {
    OpenOptions::new().write(true).create_new(true).open(path)
}

#[inline]
fn record_length_bytes(max_record_len: u32) -> usize {
    if max_record_len <= u8::MAX as u32 {
        1
    } else if max_record_len <= u16::MAX as u32 {
        2
    } else if max_record_len <= 0x00ff_ffff {
        3
    } else {
        4
    }
}

fn total_type_table_bytes(variant_count: usize, use_4bit_types: bool) -> Result<usize, String> {
    if !use_4bit_types {
        return Ok(variant_count);
    }
    let block_count = variant_count.div_ceil(PGEN_BLOCK_VARIANTS);
    let mut total = 0usize;
    let mut row_start = 0usize;
    for _ in 0..block_count {
        let rows = (variant_count - row_start).min(PGEN_BLOCK_VARIANTS);
        total = total
            .checked_add(rows.div_ceil(2))
            .ok_or_else(|| "PGEN record-type table overflow".to_owned())?;
        row_start += rows;
    }
    Ok(total)
}

fn write_block_record_types<W: Write>(
    writer: &mut W,
    block_types: &[u8],
    use_4bit_types: bool,
    packed_scratch: &mut Vec<u8>,
) -> std::io::Result<()> {
    if !use_4bit_types {
        return writer.write_all(block_types);
    }
    packed_scratch.clear();
    packed_scratch.reserve(block_types.len().div_ceil(2));
    for pair in block_types.chunks(2) {
        let low = pair[0] & 0x0f;
        let high = pair.get(1).copied().unwrap_or(0) & 0x0f;
        packed_scratch.push(low | (high << 4));
    }
    writer.write_all(packed_scratch)
}

#[inline]
fn difflist_sample_id_width(n_samples: usize) -> usize {
    if n_samples < (1 << 8) {
        1
    } else if n_samples < (1 << 16) {
        2
    } else if n_samples < (1 << 24) {
        3
    } else {
        4
    }
}

#[inline]
fn push_varint(out: &mut Vec<u8>, mut value: u32) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

#[inline]
fn varint_len(mut value: u32) -> usize {
    let mut len = 1usize;
    while value >= 0x80 {
        value >>= 7;
        len += 1;
    }
    len
}

#[inline]
fn invert_pgen_category(cat: u8) -> u8 {
    match cat {
        0 => 2,
        2 => 0,
        other => other,
    }
}

#[inline]
fn one_bit_pair_code(c0: u8, c1: u8) -> Option<u8> {
    match (c0, c1) {
        (0, 1) => Some(1),
        (0, 2) => Some(2),
        (0, 3) => Some(3),
        (1, 2) => Some(5),
        (1, 3) => Some(6),
        (2, 3) => Some(9),
        _ => None,
    }
}

/// Reusable scratch buffers and LD anchor state for streaming unphased
/// hard-call compression in `PgenWriter::write_hardcall_row`.
#[derive(Default)]
struct HardcallEncodeState {
    cur_cats: Vec<u8>,
    anchor_cats: Vec<u8>,
    has_anchor: bool,
    ld_chain_len: usize,
    diff_samples: Vec<u32>,
    diff_cats: Vec<u8>,
    deltas: Vec<u8>,
    group_delta_lens: Vec<u8>,
    cand_record: Vec<u8>,
    best_record: Vec<u8>,
}

/// Encode a sorted list of `(sample_idx, category)` differences into a PLINK 2
/// PGEN difflist payload. Returns `false` if any 64-entry group's delta stream
/// exceeds `63 + 255` bytes or the encoded size is not strictly smaller than
/// `max_len`.
fn try_encode_general_difflist(
    n_samples: usize,
    diff_samples: &[u32],
    diff_cats: &[u8],
    max_len: usize,
    out: &mut Vec<u8>,
    deltas: &mut Vec<u8>,
    group_delta_lens: &mut Vec<u8>,
) -> bool {
    debug_assert_eq!(diff_samples.len(), diff_cats.len());
    let count = diff_samples.len();
    if count == 0 {
        out.clear();
        out.push(0);
        return out.len() < max_len;
    }
    // PLINK 2 PGEN spec caps difflist length at 2 * floor(N / 16) (<= N / 8)
    // so readers can decode into a fixed-size buffer.
    if count > 2 * (n_samples / 16) {
        return false;
    }
    let groups = count.div_ceil(64);
    let id_width = difflist_sample_id_width(n_samples);
    let values_len = count.div_ceil(4);
    let min_fixed =
        varint_len(count as u32) + groups * id_width + groups.saturating_sub(1) + values_len;
    if min_fixed >= max_len {
        return false;
    }
    deltas.clear();
    group_delta_lens.clear();
    for (group_idx, chunk) in diff_samples.chunks(64).enumerate() {
        let delta_start = deltas.len();
        for pair in chunk.windows(2) {
            let delta = pair[1].saturating_sub(pair[0]);
            push_varint(deltas, delta);
        }
        if group_idx + 1 < groups {
            let delta_len = deltas.len() - delta_start;
            let Some(stored_len) = delta_len.checked_sub(63) else {
                return false;
            };
            if stored_len > u8::MAX as usize {
                return false;
            }
            group_delta_lens.push(stored_len as u8);
        }
        if min_fixed + deltas.len() >= max_len {
            return false;
        }
    }
    out.clear();
    push_varint(out, count as u32);
    for chunk in diff_samples.chunks(64) {
        let first_id = chunk[0].to_le_bytes();
        out.extend_from_slice(&first_id[..id_width]);
    }
    out.extend_from_slice(group_delta_lens);
    let val_start = out.len();
    out.resize(val_start + values_len, 0);
    for (idx, &cat) in diff_cats.iter().enumerate() {
        out[val_start + (idx >> 2)] |= (cat & 0x03) << ((idx & 3) * 2);
    }
    out.extend_from_slice(deltas);
    out.len() < max_len
}

/// Encode an unphased biallelic hard-call row into the most compact PLINK 2
/// PGEN Mode `0x10` record (`types 0..=7`), writing the winning payload into
/// `state.best_record` and updating the LD base anchor when appropriate.
fn encode_hardcall_row_compressed(
    row: &[i8],
    allow_ld: bool,
    state: &mut HardcallEncodeState,
) -> u8 {
    let n_samples = row.len();
    state.cur_cats.resize(n_samples, 0);
    let mut counts = [0usize; 4];
    for (dst, &g) in state.cur_cats.iter_mut().zip(row.iter()) {
        let cat = match g {
            0 => 0u8,
            1 => 1u8,
            2 => 2u8,
            _ => 3u8,
        };
        *dst = cat;
        counts[cat as usize] += 1;
    }

    // 1) Constant all-0 -> type 5 (0 bytes). Always optimal.
    if counts[0] == n_samples {
        state.best_record.clear();
        std::mem::swap(&mut state.anchor_cats, &mut state.cur_cats);
        state.has_anchor = true;
        state.ld_chain_len = 0;
        return 5;
    }

    // Upper bound is uncompressed 2-bit (type 0): ceil(N / 4) bytes.
    let two_bit_len = n_samples.div_ceil(4);
    let mut best_type: Option<u8> = None;
    let mut best_len = two_bit_len;

    // 2) Constant all-2 (type 6) or all-3 (type 7) -> 1 byte ([0]).
    if counts[2] == n_samples && 1 < best_len {
        state.best_record.clear();
        state.best_record.push(0);
        best_type = Some(6);
        best_len = 1;
    } else if counts[3] == n_samples && 1 < best_len {
        state.best_record.clear();
        state.best_record.push(0);
        best_type = Some(7);
        best_len = 1;
    }

    // 3) Sparse common-category difflist: type 4 (common=0), 6 (common=2), 7 (common=3).
    if best_len > 1 {
        let mut best_common: Option<(u8, u8, usize)> = None;
        let max_difflist = 2 * (n_samples / 16);
        for (common_cat, rtype) in [(0u8, 4u8), (2u8, 6u8), (3u8, 7u8)] {
            let diff_count = n_samples - counts[common_cat as usize];
            if diff_count > 0 && diff_count <= max_difflist {
                if best_common.map_or(true, |(_, _, prev)| diff_count < prev) {
                    best_common = Some((common_cat, rtype, diff_count));
                }
            }
        }
        if let Some((common_cat, rtype, diff_count)) = best_common {
            state.diff_samples.clear();
            state.diff_cats.clear();
            state.diff_samples.reserve(diff_count);
            state.diff_cats.reserve(diff_count);
            for (i, &cat) in state.cur_cats.iter().enumerate() {
                if cat != common_cat {
                    state.diff_samples.push(i as u32);
                    state.diff_cats.push(cat);
                }
            }
            if try_encode_general_difflist(
                n_samples,
                &state.diff_samples,
                &state.diff_cats,
                best_len,
                &mut state.cand_record,
                &mut state.deltas,
                &mut state.group_delta_lens,
            ) {
                std::mem::swap(&mut state.best_record, &mut state.cand_record);
                best_type = Some(rtype);
                best_len = state.best_record.len();
            }
        }
    }

    // 4) 1-bit + difflist (type 1) using the two most frequent categories.
    let bit_bytes = n_samples.div_ceil(8);
    let one_bit_header_len = 1 + bit_bytes;
    if one_bit_header_len + 1 < best_len {
        let mut order = [0u8, 1, 2, 3];
        order.sort_unstable_by(|&a, &b| counts[b as usize].cmp(&counts[a as usize]));
        let (c0, c1) = if order[0] < order[1] {
            (order[0], order[1])
        } else {
            (order[1], order[0])
        };
        let other_count = n_samples - counts[c0 as usize] - counts[c1 as usize];
        if let Some(pair_code) = one_bit_pair_code(c0, c1) {
            if other_count == 0 {
                state.best_record.clear();
                state.best_record.resize(one_bit_header_len + 1, 0);
                state.best_record[0] = pair_code;
                for (i, &cat) in state.cur_cats.iter().enumerate() {
                    if cat == c1 {
                        state.best_record[1 + (i >> 3)] |= 1u8 << (i & 7);
                    }
                }
                // Trailing byte is already 0 (empty difflist).
                best_type = Some(1);
                best_len = state.best_record.len();
            } else if other_count <= 2 * (n_samples / 16) {
                state.diff_samples.clear();
                state.diff_cats.clear();
                state.diff_samples.reserve(other_count);
                state.diff_cats.reserve(other_count);
                for (i, &cat) in state.cur_cats.iter().enumerate() {
                    if cat != c0 && cat != c1 {
                        state.diff_samples.push(i as u32);
                        state.diff_cats.push(cat);
                    }
                }
                let max_diff_len = best_len - one_bit_header_len;
                if try_encode_general_difflist(
                    n_samples,
                    &state.diff_samples,
                    &state.diff_cats,
                    max_diff_len,
                    &mut state.cand_record,
                    &mut state.deltas,
                    &mut state.group_delta_lens,
                ) {
                    state.best_record.clear();
                    state.best_record.resize(one_bit_header_len, 0);
                    state.best_record[0] = pair_code;
                    for (i, &cat) in state.cur_cats.iter().enumerate() {
                        if cat == c1 {
                            state.best_record[1 + (i >> 3)] |= 1u8 << (i & 7);
                        }
                    }
                    state.best_record.extend_from_slice(&state.cand_record);
                    best_type = Some(1);
                    best_len = state.best_record.len();
                }
            }
        }
    }

    // 5) LD compression (type 2 direct, type 3 inverted) against the active anchor.
    if allow_ld && state.has_anchor && state.ld_chain_len < PGEN_MAX_LD_CHAIN && best_len > 1 {
        let mut diff_direct = 0usize;
        let mut diff_inv = 0usize;
        for (&cur, &anc) in state.cur_cats.iter().zip(state.anchor_cats.iter()) {
            if cur != anc {
                diff_direct += 1;
            }
            if cur != invert_pgen_category(anc) {
                diff_inv += 1;
            }
        }
        let (use_inv, diff_count) = if diff_direct <= diff_inv {
            (false, diff_direct)
        } else {
            (true, diff_inv)
        };
        if diff_count <= 2 * (n_samples / 16) {
            state.diff_samples.clear();
            state.diff_cats.clear();
            state.diff_samples.reserve(diff_count);
            state.diff_cats.reserve(diff_count);
            if !use_inv {
                for (i, (&cur, &anc)) in state
                    .cur_cats
                    .iter()
                    .zip(state.anchor_cats.iter())
                    .enumerate()
                {
                    if cur != anc {
                        state.diff_samples.push(i as u32);
                        state.diff_cats.push(cur);
                    }
                }
            } else {
                // Type 3 applies the difflist BEFORE inverting 0 <-> 2,
                // so store invert(cur) to land on `cur` after inversion.
                for (i, (&cur, &anc)) in state
                    .cur_cats
                    .iter()
                    .zip(state.anchor_cats.iter())
                    .enumerate()
                {
                    if cur != invert_pgen_category(anc) {
                        state.diff_samples.push(i as u32);
                        state.diff_cats.push(invert_pgen_category(cur));
                    }
                }
            }
            if try_encode_general_difflist(
                n_samples,
                &state.diff_samples,
                &state.diff_cats,
                best_len,
                &mut state.cand_record,
                &mut state.deltas,
                &mut state.group_delta_lens,
            ) {
                std::mem::swap(&mut state.best_record, &mut state.cand_record);
                best_type = Some(if use_inv { 3 } else { 2 });
            }
        }
    }

    // 6) Fallback: uncompressed 2-bit (type 0), no trailing phase byte.
    let final_type = match best_type {
        Some(t) => t,
        None => {
            state.best_record.clear();
            state.best_record.resize(two_bit_len, 0);
            for (i, &cat) in state.cur_cats.iter().enumerate() {
                state.best_record[i >> 2] |= (cat & 0x03) << ((i & 3) * 2);
            }
            0
        }
    };

    if matches!(final_type, 2 | 3) {
        state.ld_chain_len += 1;
    } else {
        std::mem::swap(&mut state.anchor_cats, &mut state.cur_cats);
        state.has_anchor = true;
        state.ld_chain_len = 0;
    }
    final_type
}

#[inline]
fn format_u64_ascii(mut value: u64, buf: &mut [u8; 20]) -> &[u8] {
    if value == 0 {
        buf[19] = b'0';
        return &buf[19..];
    }
    let mut idx = 20usize;
    while value > 0 {
        idx -= 1;
        buf[idx] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    &buf[idx..]
}

pub(crate) struct HardcallRowMeta<'a> {
    pub chrom: &'a str,
    pub pos: u64,
    pub id: &'a str,
    pub ref_allele: &'a str,
    pub alt_allele: &'a str,
}

pub(crate) struct EncodedHardcallChunk {
    pub payload: Vec<u8>,
    pub types: Vec<u8>,
    pub lengths: Vec<u32>,
    pub max_record_len: u32,
    pub max_record_type: u8,
}

fn validate_hardcall_meta(meta: &HardcallRowMeta<'_>) -> Result<(), String> {
    if meta.chrom.is_empty() || meta.chrom.chars().any(char::is_whitespace) {
        return Err(format!(
            "PGEN chromosome at {}:{} must be nonempty and contain no whitespace",
            meta.chrom, meta.pos
        ));
    }
    if meta.pos == 0 || meta.pos > i32::MAX as u64 {
        return Err(format!(
            "PGEN position {}:{} is outside the supported positive 32-bit range",
            meta.chrom, meta.pos
        ));
    }
    for (name, value) in [
        ("variant ID", meta.id),
        ("REF allele", meta.ref_allele),
        ("ALT allele", meta.alt_allele),
    ] {
        if value.is_empty() || value.chars().any(char::is_whitespace) {
            return Err(format!(
                "PGEN {name} at {}:{} must be nonempty and contain no whitespace",
                meta.chrom, meta.pos
            ));
        }
    }
    Ok(())
}

/// Encode a batch of unphased hard-call rows into PLINK 2 Mode `0x10` chunks
/// in parallel using the active Rayon thread pool.
///
/// Each parallel sub-chunk starts with a fresh non-LD anchor (`allow_ld = false`
/// on its first row) and also respects the `PGEN_BLOCK_VARIANTS` (65,536)
/// boundary so every emitted record is 100% PLINK 2 spec compliant.
pub(crate) fn encode_hardcall_rows_parallel<'a, F>(
    n_samples: usize,
    start_variant_idx: usize,
    n_rows: usize,
    get_row: F,
) -> Result<Vec<EncodedHardcallChunk>, String>
where
    F: Fn(usize) -> &'a [i8] + Sync,
{
    encode_hardcall_rows_with_phase_parallel(
        n_samples,
        start_variant_idx,
        n_rows,
        get_row,
        |_| None,
    )
}

/// Encode a batch of biallelic hard-call rows with optional per-row PLINK 2
/// aux2 phase tracks into compressed Mode `0x10` chunks in parallel.
///
/// Rows with `None` (or empty) phase tracks omit the aux2 track and keep
/// `record_type` in `0..=7`; rows with a non-empty phase track set bit `0x10`
/// and append the phase bytes immediately after the compressed hard-call track.
pub(crate) fn encode_hardcall_rows_with_phase_parallel<'a, F, P>(
    n_samples: usize,
    start_variant_idx: usize,
    n_rows: usize,
    get_row: F,
    get_phase: P,
) -> Result<Vec<EncodedHardcallChunk>, String>
where
    F: Fn(usize) -> &'a [i8] + Sync,
    P: Fn(usize) -> Option<&'a [u8]> + Sync,
{
    if n_rows == 0 {
        return Ok(Vec::new());
    }
    let n_threads = rayon::current_num_threads().max(1);
    let chunk_rows = if n_threads <= 1 || n_rows <= 64 {
        n_rows
    } else {
        let target_chunks = (n_threads * 2).min(n_rows.div_ceil(64)).max(1);
        n_rows.div_ceil(target_chunks).clamp(64, 512)
    };
    let n_chunks = n_rows.div_ceil(chunk_rows);

    (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let sub_start = chunk_idx * chunk_rows;
            let sub_end = (sub_start + chunk_rows).min(n_rows);
            let sub_len = sub_end - sub_start;
            let mut state = HardcallEncodeState::default();
            let mut payload = Vec::with_capacity(sub_len * (n_samples.div_ceil(8) + 8));
            let mut types = Vec::with_capacity(sub_len);
            let mut lengths = Vec::with_capacity(sub_len);
            let mut max_record_len = 0u32;
            let mut max_record_type = 0u8;

            for local_idx in 0..sub_len {
                let row_idx = sub_start + local_idx;
                let row = get_row(row_idx);
                if row.len() != n_samples {
                    return Err(format!(
                        "PGEN batch row {row_idx} has {} calls; expected {n_samples}",
                        row.len()
                    ));
                }
                let global_idx = start_variant_idx + row_idx;
                let allow_ld = local_idx > 0 && (global_idx % PGEN_BLOCK_VARIANTS) != 0;
                let hc_type = encode_hardcall_row_compressed(row, allow_ld, &mut state);
                let phase_opt = get_phase(row_idx).filter(|b| !b.is_empty());
                let (record_type, record_len) = if let Some(phase_bytes) = phase_opt {
                    (hc_type | 0x10, state.best_record.len() + phase_bytes.len())
                } else {
                    (hc_type, state.best_record.len())
                };
                if record_len > u32::MAX as usize {
                    return Err("PGEN record exceeds the 32-bit record-length limit".to_owned());
                }
                let encoded_len = record_len as u32;
                payload.extend_from_slice(&state.best_record);
                if let Some(phase_bytes) = phase_opt {
                    payload.extend_from_slice(phase_bytes);
                }
                types.push(record_type);
                lengths.push(encoded_len);
                max_record_len = max_record_len.max(encoded_len);
                max_record_type = max_record_type.max(record_type);
            }

            Ok(EncodedHardcallChunk {
                payload,
                types,
                lengths,
                max_record_len,
                max_record_type,
            })
        })
        .collect()
}

/// Reusable scratch buffers for zero-allocation presence-record encoding across millions of rows.
#[derive(Default)]
pub(crate) struct PresenceEncodeScratch {
    deltas: Vec<u8>,
    group_delta_lens: Vec<u8>,
    absent: Vec<u32>,
}

/// Encode a sorted list of differing sample indices (all sharing `diff_category` in `0..=3`)
/// into a PLINK 2 PGEN difflist payload. Returns `false` if any 64-entry group's delta stream
/// exceeds 255 bytes or the encoded size would exceed `max_len`.
fn try_encode_uniform_difflist(
    n_samples: usize,
    diff_samples: &[u32],
    diff_category: u8,
    max_len: usize,
    out: &mut Vec<u8>,
    deltas: &mut Vec<u8>,
    group_delta_lens: &mut Vec<u8>,
) -> bool {
    let count = diff_samples.len();
    if count == 0 {
        out.clear();
        out.push(0);
        return out.len() <= max_len;
    }
    let groups = count.div_ceil(64);
    let id_width = difflist_sample_id_width(n_samples);
    let values_len = count.div_ceil(4);
    let min_fixed = 1 + groups * id_width + groups.saturating_sub(1) + values_len;
    if min_fixed >= max_len {
        return false;
    }
    deltas.clear();
    group_delta_lens.clear();
    for (group_idx, chunk) in diff_samples.chunks(64).enumerate() {
        let delta_start = deltas.len();
        for pair in chunk.windows(2) {
            let delta = pair[1].saturating_sub(pair[0]);
            push_varint(deltas, delta);
        }
        if group_idx + 1 < groups {
            let delta_len = deltas.len() - delta_start;
            let Some(stored_len) = delta_len.checked_sub(63) else {
                return false;
            };
            if stored_len > u8::MAX as usize {
                return false;
            }
            group_delta_lens.push(stored_len as u8);
        }
        if min_fixed + deltas.len() >= max_len {
            return false;
        }
    }
    out.clear();
    push_varint(out, count as u32);
    for chunk in diff_samples.chunks(64) {
        let first_id = chunk[0].to_le_bytes();
        out.extend_from_slice(&first_id[..id_width]);
    }
    out.extend_from_slice(group_delta_lens);
    let fill_byte = (diff_category & 0x03) * 0x55;
    let full_value_bytes = count / 4;
    out.resize(out.len() + full_value_bytes, fill_byte);
    let rem = count & 3;
    if rem > 0 {
        let mask = ((1u16 << (rem * 2)) - 1) as u8;
        out.push(fill_byte & mask);
    }
    out.extend_from_slice(deltas);
    out.len() < max_len
}

/// Encode a 0/1 presence row (represented by strictly ascending present sample indices)
/// into the most compact valid PLINK 2 PGEN Mode `0x10` hard-call record using categories
/// `0` (absent) and `2` (present). Returns the PGEN record type (`1`, `4`, `5`, or `6`).
pub(crate) fn encode_presence_samples_record_with_scratch(
    n_samples: usize,
    present_samples: &[u32],
    out: &mut Vec<u8>,
    scratch: &mut PresenceEncodeScratch,
) -> Result<u8, String> {
    if n_samples == 0 {
        return Err("PGEN presence encoding requires n_samples > 0".to_owned());
    }
    let present_count = present_samples.len();
    if present_count == 0 {
        out.clear();
        return Ok(5);
    }
    if present_count == n_samples {
        out.clear();
        out.push(0);
        return Ok(6);
    }
    let byte_len = n_samples.div_ceil(8);
    let one_bit_len = byte_len
        .checked_add(2)
        .ok_or_else(|| "PGEN presence record length overflow".to_owned())?;
    // Sparse present -> type 4 (common=0, diffs=present with category 2).
    if present_count * 4 < n_samples
        && try_encode_uniform_difflist(
            n_samples,
            present_samples,
            2,
            one_bit_len,
            out,
            &mut scratch.deltas,
            &mut scratch.group_delta_lens,
        )
    {
        return Ok(4);
    }
    // Sparse absent -> type 6 (common=2, diffs=absent with category 0).
    let absent_count = n_samples.saturating_sub(present_count);
    if absent_count * 4 < n_samples {
        scratch.absent.clear();
        let mut p_idx = 0usize;
        for sample_idx in 0..n_samples as u32 {
            if p_idx < present_count && present_samples[p_idx] == sample_idx {
                p_idx += 1;
            } else {
                scratch.absent.push(sample_idx);
            }
        }
        if try_encode_uniform_difflist(
            n_samples,
            &scratch.absent,
            0,
            one_bit_len,
            out,
            &mut scratch.deltas,
            &mut scratch.group_delta_lens,
        ) {
            return Ok(6);
        }
    }
    // Dense binary -> type 1 (1-bit pair (0, 2) + empty difflist).
    out.clear();
    out.resize(one_bit_len, 0);
    out[0] = 2;
    for &sample_idx in present_samples {
        let idx = sample_idx as usize;
        if idx >= n_samples {
            return Err(format!(
                "present sample index {idx} out of range for {n_samples} samples"
            ));
        }
        out[1 + (idx >> 3)] |= 1u8 << (idx & 7);
    }
    Ok(1)
}

#[cfg(test)]
pub(crate) fn encode_presence_samples_record(
    n_samples: usize,
    present_samples: &[u32],
    out: &mut Vec<u8>,
) -> Result<u8, String> {
    let mut scratch = PresenceEncodeScratch::default();
    encode_presence_samples_record_with_scratch(n_samples, present_samples, out, &mut scratch)
}

pub(crate) struct PgenBucketPart<'a> {
    pub n_variants: usize,
    pub records_path: &'a Path,
    pub types_path: &'a Path,
    pub lengths_path: &'a Path,
    pub max_record_len: u32,
    pub max_record_type: u8,
}

/// Assemble a complete `.pgen` + `.pvar.zst` + `.psam` fileset directly from
/// pre-encoded per-bucket PGEN record/type/length files without re-encoding or
/// copying genotype payloads through an extra temporary file.
#[cfg(test)]
pub(crate) fn assemble_pgen_fileset_from_parts<F>(
    prefix: &Path,
    samples: &[String],
    parts: &[PgenBucketPart<'_>],
    overwrite_existing: bool,
    write_pvar_body: F,
) -> Result<(), String>
where
    F: FnMut(&mut dyn Write) -> Result<(), String>,
{
    assemble_pgen_fileset_from_parts_impl(
        prefix,
        samples,
        parts,
        overwrite_existing,
        false,
        write_pvar_body,
        |_, _, _| Ok(()),
        |_, _, _| Ok(()),
    )
}

/// Same as `assemble_pgen_fileset_from_parts`, except `write_pvar_frames` writes
/// pre-compressed concatenated Zstandard frames directly to `.pvar.zst` so callers
/// can compress per-bucket PVAR blocks in parallel across all cores.
pub(crate) fn assemble_pgen_fileset_from_parts_zstd_frames<F, B, A>(
    prefix: &Path,
    samples: &[String],
    parts: &[PgenBucketPart<'_>],
    overwrite_existing: bool,
    write_pvar_frames: F,
    before_publish: B,
    after_publish: A,
) -> Result<(), String>
where
    F: FnMut(&mut dyn Write) -> Result<(), String>,
    B: FnMut(&Path, &Path, &Path) -> Result<(), String>,
    A: FnMut(&Path, &Path, &Path) -> Result<(), String>,
{
    assemble_pgen_fileset_from_parts_impl(
        prefix,
        samples,
        parts,
        overwrite_existing,
        true,
        write_pvar_frames,
        before_publish,
        after_publish,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_pgen_fileset_from_parts_impl<F, B, A>(
    prefix: &Path,
    samples: &[String],
    parts: &[PgenBucketPart<'_>],
    overwrite_existing: bool,
    raw_zstd_frames: bool,
    mut write_pvar_body: F,
    mut before_publish: B,
    mut after_publish: A,
) -> Result<(), String>
where
    F: FnMut(&mut dyn Write) -> Result<(), String>,
    B: FnMut(&Path, &Path, &Path) -> Result<(), String>,
    A: FnMut(&Path, &Path, &Path) -> Result<(), String>,
{
    if samples.is_empty() {
        return Err("PGEN output requires at least one sample".to_owned());
    }
    if samples.len() > u32::MAX as usize {
        return Err("PGEN output sample count exceeds the format limit".to_owned());
    }
    for sample in samples {
        if sample.is_empty() || sample.chars().any(char::is_whitespace) {
            return Err(format!(
                "PGEN sample IDs must be nonempty and contain no whitespace: {sample:?}"
            ));
        }
    }
    let variant_count = parts
        .iter()
        .try_fold(0usize, |acc, part| acc.checked_add(part.n_variants))
        .ok_or_else(|| "PGEN variant count overflow".to_owned())?;
    if variant_count == 0 {
        return Err("PGEN output contains zero variants".to_owned());
    }
    if variant_count > u32::MAX as usize {
        return Err("PGEN output variant count exceeds the format limit".to_owned());
    }

    let prefix = normalize_prefix(prefix);
    let pgen_path = append_suffix(&prefix, ".pgen");
    let pvar_path = append_suffix(&prefix, ".pvar.zst");
    let psam_path = append_suffix(&prefix, ".psam");
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|err| format!("system clock cannot name temporary PGEN files: {err}"))?
        .as_nanos();
    let temp_stem = format!(".tmp.{}.{nonce}", std::process::id());
    let temp_pgen = append_suffix(&prefix, &format!("{temp_stem}.pgen"));
    let temp_pvar = append_suffix(&prefix, &format!("{temp_stem}.pvar.zst"));
    let temp_psam = append_suffix(&prefix, &format!("{temp_stem}.psam"));
    let mut temp_guard = TempPathGuard {
        paths: vec![temp_pgen.clone(), temp_pvar.clone(), temp_psam.clone()],
        armed: true,
    };

    {
        let mut psam = BufWriter::new(
            create_temp_file(&temp_psam)
                .map_err(|err| format!("create {}: {err}", temp_psam.display()))?,
        );
        writeln!(psam, "#FID\tIID")
            .map_err(|err| format!("write {}: {err}", temp_psam.display()))?;
        for sample in samples {
            writeln!(psam, "0\t{sample}")
                .map_err(|err| format!("write {}: {err}", temp_psam.display()))?;
        }
        psam.flush()
            .map_err(|err| format!("flush {}: {err}", temp_psam.display()))?;
    }

    let (pvar_res, pgen_res) = std::thread::scope(|scope| {
        let pgen_handle =
            scope.spawn(|| write_pgen_from_parts(&temp_pgen, samples.len(), variant_count, parts));
        let pvar_res = (|| -> Result<(), String> {
            let pvar_file = create_temp_file(&temp_pvar)
                .map_err(|err| format!("create {}: {err}", temp_pvar.display()))?;
            if raw_zstd_frames {
                let mut raw_pvar = BufWriter::with_capacity(1 << 20, pvar_file);
                write_pvar_body(&mut raw_pvar)?;
                return raw_pvar
                    .flush()
                    .map_err(|err| format!("flush {}: {err}", temp_pvar.display()));
            }
            let mut pvar = BufWriter::with_capacity(
                1 << 20,
                zstd::stream::write::Encoder::new(BufWriter::new(pvar_file), 3)
                    .map_err(|err| format!("create zstd encoder {}: {err}", temp_pvar.display()))?,
            );
            writeln!(
                pvar,
                "##INFO=<ID=PR,Number=0,Type=Flag,Description=\"Provisional reference allele\">"
            )
            .and_then(|_| writeln!(pvar, "#CHROM\tPOS\tID\tREF\tALT\tINFO"))
            .map_err(|err| format!("write {}: {err}", temp_pvar.display()))?;
            write_pvar_body(&mut pvar)?;
            let encoder = pvar
                .into_inner()
                .map_err(|err| format!("flush {}: {}", temp_pvar.display(), err.into_error()))?;
            let mut inner = encoder
                .finish()
                .map_err(|err| format!("finish {}: {err}", temp_pvar.display()))?;
            inner
                .flush()
                .map_err(|err| format!("flush {}: {err}", temp_pvar.display()))
        })();
        let pgen_res = pgen_handle
            .join()
            .map_err(|_| "PGEN assembly thread panicked".to_owned())
            .and_then(|result| result);
        (pvar_res, pgen_res)
    });
    pvar_res?;
    pgen_res?;
    let _publish_lock = PublishPrefixLock::acquire(lock_path_for_prefix(&prefix))?;
    before_publish(&temp_pgen, &temp_pvar, &temp_psam)?;

    let publications = [
        (temp_pvar.as_path(), pvar_path.as_path()),
        (temp_psam.as_path(), psam_path.as_path()),
        (temp_pgen.as_path(), pgen_path.as_path()),
    ];
    let backup_suffix = format!("{temp_stem}.bak");
    publish_fileset(&publications, overwrite_existing, &backup_suffix)?;
    temp_guard.armed = false;
    for path in [&temp_pgen, &temp_pvar, &temp_psam] {
        let _ = fs::remove_file(path);
    }
    after_publish(&pgen_path, &pvar_path, &psam_path)?;
    Ok(())
}

fn write_pgen_from_parts(
    temp_pgen: &Path,
    n_samples: usize,
    variant_count: usize,
    parts: &[PgenBucketPart<'_>],
) -> Result<(), String> {
    let max_record_len = parts
        .iter()
        .map(|part| part.max_record_len)
        .max()
        .unwrap_or(0);
    let max_record_type = parts
        .iter()
        .map(|part| part.max_record_type)
        .max()
        .unwrap_or(0);
    let length_bytes = record_length_bytes(max_record_len);
    let use_4bit_types = max_record_type < 16;
    let format = if use_4bit_types {
        length_bytes - 1
    } else {
        4 + length_bytes - 1
    };
    let block_count = variant_count.div_ceil(PGEN_BLOCK_VARIANTS);
    let mut block_bytes = vec![0u64; block_count];
    let mut raw_len_buf = vec![0u8; 64 * 1024];
    let mut global_row = 0usize;
    for part in parts {
        let mut lengths = BufReader::with_capacity(
            256 * 1024,
            File::open(part.lengths_path)
                .map_err(|err| format!("open {}: {err}", part.lengths_path.display()))?,
        );
        let mut rem = part.n_variants;
        while rem > 0 {
            let take = rem.min(raw_len_buf.len() / 4);
            let byte_len = take * 4;
            lengths
                .read_exact(&mut raw_len_buf[..byte_len])
                .map_err(|err| format!("read {}: {err}", part.lengths_path.display()))?;
            for chunk in raw_len_buf[..byte_len].chunks_exact(4) {
                let len = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u64;
                let block_idx = global_row / PGEN_BLOCK_VARIANTS;
                block_bytes[block_idx] = block_bytes[block_idx]
                    .checked_add(len)
                    .ok_or_else(|| "PGEN block size overflow".to_owned())?;
                global_row += 1;
            }
            rem -= take;
        }
    }

    let offsets_end = 12usize
        .checked_add(
            block_count
                .checked_mul(8)
                .ok_or_else(|| "PGEN offset table overflow".to_owned())?,
        )
        .ok_or_else(|| "PGEN header size overflow".to_owned())?;
    let type_table_bytes = total_type_table_bytes(variant_count, use_4bit_types)?;
    let length_table_bytes = variant_count
        .checked_mul(length_bytes)
        .ok_or_else(|| "PGEN record-length table overflow".to_owned())?;
    let data_start = offsets_end
        .checked_add(type_table_bytes)
        .and_then(|value| value.checked_add(length_table_bytes))
        .ok_or_else(|| "PGEN data offset overflow".to_owned())? as u64;
    let mut block_offsets = Vec::with_capacity(block_count);
    let mut offset = data_start;
    for bytes in &block_bytes {
        block_offsets.push(offset);
        offset = offset
            .checked_add(*bytes)
            .ok_or_else(|| "PGEN data offset overflow".to_owned())?;
    }

    let mut pgen = BufWriter::with_capacity(
        1 << 20,
        create_temp_file(temp_pgen)
            .map_err(|err| format!("create {}: {err}", temp_pgen.display()))?,
    );
    pgen.write_all(&[0x6c, 0x1b, 0x10])
        .and_then(|_| pgen.write_all(&(variant_count as u32).to_le_bytes()))
        .and_then(|_| pgen.write_all(&(n_samples as u32).to_le_bytes()))
        .and_then(|_| pgen.write_all(&[format as u8]))
        .map_err(|err| format!("write {} header: {err}", temp_pgen.display()))?;
    for block_offset in &block_offsets {
        pgen.write_all(&block_offset.to_le_bytes())
            .map_err(|err| format!("write {} offsets: {err}", temp_pgen.display()))?;
    }

    let mut type_part_idx = 0usize;
    let mut type_part_rem = 0usize;
    let mut type_reader: Option<BufReader<File>> = None;
    let mut len_part_idx = 0usize;
    let mut len_part_rem = 0usize;
    let mut len_reader: Option<BufReader<File>> = None;
    let mut block_types = Vec::with_capacity(PGEN_BLOCK_VARIANTS);
    let mut packed_types = Vec::new();
    let mut packed_lens = Vec::with_capacity(16 * 1024 * length_bytes);
    let mut row_start = 0usize;
    for _ in 0..block_count {
        let rows = (variant_count - row_start).min(PGEN_BLOCK_VARIANTS);
        block_types.clear();
        block_types.resize(rows, 0);
        let mut filled = 0usize;
        while filled < rows {
            if type_part_rem == 0 {
                let part = &parts[type_part_idx];
                drop(type_reader.take());
                type_reader = Some(BufReader::with_capacity(
                    256 * 1024,
                    File::open(part.types_path)
                        .map_err(|err| format!("open {}: {err}", part.types_path.display()))?,
                ));
                type_part_rem = part.n_variants;
                type_part_idx += 1;
            }
            let take = (rows - filled).min(type_part_rem);
            type_reader
                .as_mut()
                .unwrap()
                .read_exact(&mut block_types[filled..filled + take])
                .map_err(|err| format!("read PGEN part types: {err}"))?;
            filled += take;
            type_part_rem -= take;
        }
        write_block_record_types(&mut pgen, &block_types, use_4bit_types, &mut packed_types)
            .map_err(|err| format!("write {} record types: {err}", temp_pgen.display()))?;

        let mut len_written = 0usize;
        while len_written < rows {
            if len_part_rem == 0 {
                let part = &parts[len_part_idx];
                drop(len_reader.take());
                len_reader = Some(BufReader::with_capacity(
                    256 * 1024,
                    File::open(part.lengths_path)
                        .map_err(|err| format!("open {}: {err}", part.lengths_path.display()))?,
                ));
                len_part_rem = part.n_variants;
                len_part_idx += 1;
            }
            let take = (rows - len_written)
                .min(len_part_rem)
                .min(raw_len_buf.len() / 4);
            let byte_len = take * 4;
            len_reader
                .as_mut()
                .unwrap()
                .read_exact(&mut raw_len_buf[..byte_len])
                .map_err(|err| format!("read PGEN part lengths: {err}"))?;
            if length_bytes == 4 {
                pgen.write_all(&raw_len_buf[..byte_len]).map_err(|err| {
                    format!("write {} record lengths: {err}", temp_pgen.display())
                })?;
            } else {
                packed_lens.clear();
                for chunk in raw_len_buf[..byte_len].chunks_exact(4) {
                    packed_lens.extend_from_slice(&chunk[..length_bytes]);
                }
                pgen.write_all(&packed_lens).map_err(|err| {
                    format!("write {} record lengths: {err}", temp_pgen.display())
                })?;
            }
            len_written += take;
            len_part_rem -= take;
        }
        row_start += rows;
    }

    drop(type_reader);
    drop(len_reader);
    for part in parts {
        let mut records = BufReader::with_capacity(
            256 * 1024,
            File::open(part.records_path)
                .map_err(|err| format!("open {}: {err}", part.records_path.display()))?,
        );
        std::io::copy(&mut records, &mut pgen)
            .map_err(|err| format!("copy {}: {err}", part.records_path.display()))?;
    }
    pgen.flush()
        .map_err(|err| format!("flush {}: {err}", temp_pgen.display()))
}

/// Encode a PLINK 2 aux2 phase track from per-heterozygote state codes:
///   - `0`: unphased heterozygote (`0/1` or `1/0`)
///   - `1`: phased `0|1`
///   - `2`: phased `1|0`
///
/// Returns `None` when the row has zero phased heterozygotes so callers can
/// omit the aux2 track completely and keep 4-bit record types.
pub(crate) fn encode_phase_track_from_het_states(het_states: &[u8]) -> Option<Vec<u8>> {
    let heterozygote_count = het_states.len();
    if heterozygote_count == 0 {
        return None;
    }
    let phased_count = het_states.iter().filter(|&&st| st != 0).count();
    if phased_count == 0 {
        return None;
    }
    if phased_count == heterozygote_count {
        let mut bytes = vec![0u8; (heterozygote_count + 1).div_ceil(8)];
        for (index, &st) in het_states.iter().enumerate() {
            if st == 2 {
                set_bit(&mut bytes, index + 1);
            }
        }
        return Some(bytes);
    }

    let presence_bytes = (heterozygote_count + 1).div_ceil(8);
    let orientation_bytes = phased_count.div_ceil(8);
    let mut bytes = vec![0u8; presence_bytes + orientation_bytes];
    bytes[0] |= 1;
    let mut phase_index = 0usize;
    for (het_index, &st) in het_states.iter().enumerate() {
        if st == 0 {
            continue;
        }
        set_bit(&mut bytes, het_index + 1);
        if st == 2 {
            set_bit(&mut bytes[presence_bytes..], phase_index);
        }
        phase_index += 1;
    }
    Some(bytes)
}

fn encode_optional_phase_track(calls: &DiploidCalls) -> Option<Vec<u8>> {
    let mut het_states: Vec<u8> = Vec::new();
    for call in calls.iter() {
        if !call.is_heterozygous() {
            continue;
        }
        let st = if !call.phased {
            0u8
        } else if call.alleles == [Some(1), Some(0)] {
            2u8
        } else {
            1u8
        };
        het_states.push(st);
    }
    encode_phase_track_from_het_states(&het_states)
}

#[cfg(test)]
fn encode_phase_track(calls: &DiploidCalls) -> Result<Vec<u8>, String> {
    Ok(encode_optional_phase_track(calls).unwrap_or_else(|| vec![0]))
}

fn set_bit(bytes: &mut [u8], bit: usize) {
    if let Some(byte) = bytes.get_mut(bit >> 3) {
        *byte |= 1 << (bit & 7);
    }
}

#[cfg(test)]
mod tests {
    use super::{encode_phase_track, publish_without_overwrite};
    use crate::imp::types::{DiploidCall, DiploidCalls};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn phase_track_preserves_mixed_phased_and_unphased_heterozygotes() {
        let calls = DiploidCalls::from_calls(vec![
            DiploidCall {
                alleles: [Some(0), Some(0)],
                phased: false,
            },
            DiploidCall {
                alleles: [Some(1), Some(0)],
                phased: true,
            },
            DiploidCall {
                alleles: [Some(0), Some(1)],
                phased: false,
            },
            DiploidCall::missing(false),
        ]);

        assert_eq!(
            encode_phase_track(&calls).unwrap(),
            vec![0b0000_0011, 0b0000_0001]
        );
    }

    #[test]
    fn phase_track_uses_compact_orientation_bits_when_all_hets_are_phased() {
        let calls = DiploidCalls::from_calls(vec![
            DiploidCall {
                alleles: [Some(0), Some(1)],
                phased: true,
            },
            DiploidCall {
                alleles: [Some(1), Some(0)],
                phased: true,
            },
        ]);

        assert_eq!(encode_phase_track(&calls).unwrap(), vec![0b0000_0100]);
    }

    #[test]
    fn publish_without_overwrite_preserves_contents_and_rejects_existing_output() {
        let parent = std::env::var_os("JANUSX_PUBLISH_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before Unix epoch")
            .as_nanos();
        let root = parent.join(format!(
            "janusx-publish-without-overwrite-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let source = root.join("source");
        let destination = root.join("destination");
        fs::write(&source, b"VCF payload\n").unwrap();

        publish_without_overwrite(&source, &destination).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"VCF payload\n");
        let second = publish_without_overwrite(&source, &destination).unwrap_err();
        assert_eq!(second.kind(), std::io::ErrorKind::AlreadyExists);

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn publish_fileset_overwrite_restores_replaced_members_on_failure() {
        use super::publish_fileset;
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "janusx-publish-rollback-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();

        let dst_pvar = root.join("out.pvar.zst");
        let dst_psam_dir = root.join("out.psam");
        let dst_pgen = root.join("out.pgen");
        fs::write(&dst_pvar, b"old-pvar").unwrap();
        fs::create_dir_all(&dst_psam_dir).unwrap();
        fs::write(&dst_pgen, b"old-pgen").unwrap();

        let src_pvar = root.join("tmp.pvar.zst");
        let src_psam = root.join("tmp.psam");
        let src_pgen = root.join("tmp.pgen");
        fs::write(&src_pvar, b"new-pvar").unwrap();
        fs::write(&src_psam, b"new-psam").unwrap();
        fs::write(&src_pgen, b"new-pgen").unwrap();

        // Case 1: destination is a directory -> fails before corrupting any member.
        let err = publish_fileset(
            &[
                (src_pvar.as_path(), dst_pvar.as_path()),
                (src_psam.as_path(), dst_psam_dir.as_path()),
                (src_pgen.as_path(), dst_pgen.as_path()),
            ],
            true,
            ".test.bak",
        )
        .unwrap_err();
        assert!(err.contains("destination is a directory"));
        assert_eq!(fs::read(&dst_pvar).unwrap(), b"old-pvar");
        assert_eq!(fs::read(&dst_pgen).unwrap(), b"old-pgen");

        // Case 2: mid-transaction failure after member 0 was already replaced -> member 0 restored.
        let missing_parent_dst = root.join("nonexistent_dir").join("out.psam");
        let err2 = publish_fileset(
            &[
                (src_pvar.as_path(), dst_pvar.as_path()),
                (src_psam.as_path(), missing_parent_dst.as_path()),
                (src_pgen.as_path(), dst_pgen.as_path()),
            ],
            true,
            ".test.bak",
        )
        .unwrap_err();
        assert!(err2.contains("publish PGEN fileset member"));
        assert_eq!(fs::read(&dst_pvar).unwrap(), b"old-pvar");
        assert_eq!(fs::read(&dst_pgen).unwrap(), b"old-pgen");
        assert!(!root.join("out.pvar.zst.test.bak").exists());

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn presence_encoder_uses_sparse_difflists_and_roundtrips_through_pgen_reader() {
        use super::{
            assemble_pgen_fileset_from_parts, encode_presence_samples_record, PgenBucketPart,
        };
        use crate::pgen::PgenReader;
        use std::io::Write;

        let n_samples = 1_024usize;
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "janusx-pgen-presence-roundtrip-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();

        // 66 present samples (>64 -> 2 difflist groups) with one 2-byte delta (175) inside
        // group 0 so group_delta_lens[0] == (64 - 63) == 1, while total difflist bytes (88)
        // remain strictly smaller than 1-bit (130).
        let mut sparse_present: Vec<u32> = (0..63u32).map(|i| i * 2 + 1).collect();
        sparse_present.extend([300, 302, 304]);
        let dense_present: Vec<u32> = (0..n_samples as u32).filter(|i| i % 2 == 0).collect();
        let sparse_absent_present: Vec<u32> = (0..n_samples as u32)
            .filter(|i| !matches!(i, 3 | 100 | 1023))
            .collect();
        let all_present: Vec<u32> = (0..n_samples as u32).collect();
        let rows: Vec<Vec<u32>> = vec![
            Vec::new(),
            sparse_present,
            dense_present,
            sparse_absent_present,
            all_present,
        ];

        let records_path = root.join("part0.records");
        let types_path = root.join("part0.types");
        let lengths_path = root.join("part0.lengths");
        let mut rec_f = fs::File::create(&records_path).unwrap();
        let mut typ_f = fs::File::create(&types_path).unwrap();
        let mut len_f = fs::File::create(&lengths_path).unwrap();
        let mut buf = Vec::new();
        let mut observed_types = Vec::new();
        let mut max_len = 0u32;
        let mut max_type = 0u8;
        for (row_idx, present) in rows.iter().enumerate() {
            let rtype = encode_presence_samples_record(n_samples, present, &mut buf).unwrap();
            if row_idx == 1 {
                // Byte 0: count (66), bytes 1..5: 2x u16 group first IDs, byte 5: delta_len - 63.
                assert_eq!(
                    buf[5], 1,
                    "expected PLINK 2 group delta length offset by -63"
                );
            }
            observed_types.push(rtype);
            rec_f.write_all(&buf).unwrap();
            typ_f.write_all(&[rtype]).unwrap();
            len_f.write_all(&(buf.len() as u32).to_le_bytes()).unwrap();
            max_len = max_len.max(buf.len() as u32);
            max_type = max_type.max(rtype);
        }
        assert_eq!(observed_types, vec![5, 4, 1, 6, 6]);

        let samples: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let prefix = root.join("out");
        assemble_pgen_fileset_from_parts(
            &prefix,
            &samples,
            &[PgenBucketPart {
                n_variants: rows.len(),
                records_path: &records_path,
                types_path: &types_path,
                lengths_path: &lengths_path,
                max_record_len: max_len,
                max_record_type: max_type,
            }],
            false,
            |w| {
                for idx in 0..rows.len() {
                    writeln!(w, "0\t{}\tk31h{idx:016x}\tA\tG\tPR", idx + 1)
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            },
        )
        .unwrap();

        let mut reader =
            PgenReader::open(&prefix.with_extension("pgen"), n_samples, rows.len()).unwrap();
        let mut decoded = vec![0.0_f32; rows.len() * n_samples];
        assert_eq!(
            reader
                .read_source_block_f32(0, rows.len(), &mut decoded)
                .unwrap(),
            rows.len()
        );
        for (row_idx, present) in rows.iter().enumerate() {
            let mut expected = vec![0.0_f32; n_samples];
            for &s in present {
                expected[s as usize] = 2.0;
            }
            assert_eq!(
                &decoded[row_idx * n_samples..(row_idx + 1) * n_samples],
                expected.as_slice(),
                "row {row_idx} mismatch"
            );
        }

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn hardcall_writer_compresses_sparse_onebit_and_ld_rows_and_roundtrips() {
        use super::PgenWriter;
        use crate::pgen::PgenReader;

        let n_samples = 256usize;
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "janusx-pgen-hardcall-compress-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let prefix = root.join("compressed");
        let samples: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();

        // Row 0: all-0 (type 5)
        let row_all0 = vec![0i8; n_samples];
        // Row 1: sparse rare variant with hom-alt, het, and missing (type 4)
        let mut row_sparse0 = vec![0i8; n_samples];
        row_sparse0[3] = 2;
        row_sparse0[17] = 1;
        row_sparse0[200] = -9;
        // Row 2: 1-bit inbred (0/2) with 1% missingness -> type 1 (1-bit + difflist)
        let mut row_onebit: Vec<i8> = (0..n_samples)
            .map(|i| if i % 3 == 0 { 2 } else { 0 })
            .collect();
        row_onebit[5] = -9;
        row_onebit[199] = -9;
        // Row 3: direct LD copy of row 2 with 3 flips (type 2)
        let mut row_ld_direct = row_onebit.clone();
        row_ld_direct[10] = 2;
        row_ld_direct[20] = 1;
        row_ld_direct[250] = -9;
        // Row 4: inverted LD copy of row 2 with 2 flips (type 3)
        let mut row_ld_inv: Vec<i8> = row_onebit
            .iter()
            .map(|&g| match g {
                0 => 2,
                2 => 0,
                other => other,
            })
            .collect();
        row_ld_inv[42] = 1;
        row_ld_inv[128] = -9;
        // Row 5: dense 4-category row -> uncompressed 2-bit (type 0)
        let row_dense: Vec<i8> = (0..n_samples)
            .map(|i| match i % 4 {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => -9,
            })
            .collect();
        // Row 6: sparse common-2 (type 6)
        let mut row_sparse2 = vec![2i8; n_samples];
        row_sparse2[1] = 0;
        row_sparse2[255] = 1;
        // Row 7: sparse common-missing (type 7)
        let mut row_sparse3 = vec![-9i8; n_samples];
        row_sparse3[0] = 0;
        row_sparse3[77] = 2;

        let rows = vec![
            row_all0,
            row_sparse0,
            row_onebit,
            row_ld_direct,
            row_ld_inv,
            row_dense,
            row_sparse2,
            row_sparse3,
        ];

        let mut writer = PgenWriter::create_overwrite(&prefix, &samples).unwrap();
        for (idx, row) in rows.iter().enumerate() {
            writer
                .write_hardcall_row(
                    "1",
                    (idx + 1) as u64 * 100,
                    &format!("snp{idx}"),
                    "A",
                    "G",
                    row,
                )
                .unwrap();
        }
        writer.finish().unwrap();

        let pgen_path = prefix.with_extension("pgen");
        let pgen_bytes = fs::read(&pgen_path).unwrap();
        // Header must be Mode 0x10 with 4-bit record types (format < 4 -> max_record_type < 16).
        assert_eq!(&pgen_bytes[..3], &[0x6c, 0x1b, 0x10]);
        assert!(
            (pgen_bytes[11] & 0x0f) < 4,
            "expected 4-bit record types for unphased hard calls, got format={}",
            pgen_bytes[11]
        );
        // Uncompressed 2-bit would be 8 * 64 = 512 bytes of payload alone; compressed file
        // (including header + index) must be well below 300 bytes.
        assert!(
            pgen_bytes.len() < 300,
            "expected compressed PGEN < 300 bytes, got {}",
            pgen_bytes.len()
        );

        let mut reader = PgenReader::open(&pgen_path, n_samples, rows.len()).unwrap();
        let mut decoded = vec![0.0_f32; rows.len() * n_samples];
        assert_eq!(
            reader
                .read_source_block_f32(0, rows.len(), &mut decoded)
                .unwrap(),
            rows.len()
        );
        for (row_idx, row) in rows.iter().enumerate() {
            let expected: Vec<f32> = row
                .iter()
                .map(|&g| match g {
                    0 => 0.0,
                    1 => 1.0,
                    2 => 2.0,
                    _ => -9.0,
                })
                .collect();
            assert_eq!(
                &decoded[row_idx * n_samples..(row_idx + 1) * n_samples],
                expected.as_slice(),
                "hardcall compressed row {row_idx} mismatch"
            );
        }

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn hardcall_writer_parallel_batch_roundtrips_mixed_with_streaming() {
        use super::{HardcallRowMeta, PgenWriter};
        use crate::pgen::PgenReader;

        let n_samples = 192usize;
        let n_batch_rows = 300usize; // > 64 so Rayon splits into multiple chunks
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "janusx-pgen-parallel-batch-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let prefix = root.join("par_batch");
        let samples: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();

        let mut all_rows: Vec<Vec<i8>> = Vec::with_capacity(n_batch_rows + 2);
        // Leading single-row streaming write
        let lead_row: Vec<i8> = (0..n_samples).map(|i| (i % 3) as i8).collect();
        all_rows.push(lead_row);

        // Parallel batch rows: mix of all-0, sparse, 1-bit inbred, LD copies, dense
        for r in 0..n_batch_rows {
            let row = match r % 5 {
                0 => vec![0i8; n_samples],
                1 => {
                    let mut v = vec![0i8; n_samples];
                    v[(r * 7) % n_samples] = 2;
                    v[(r * 13 + 1) % n_samples] = 1;
                    v[(r * 19 + 3) % n_samples] = -9;
                    v
                }
                2 => (0..n_samples)
                    .map(|i| if (i + r) % 4 == 0 { 2 } else { 0 })
                    .collect(),
                3 => {
                    // Direct LD neighbor of previous row
                    let mut v = all_rows.last().unwrap().clone();
                    v[r % n_samples] = 1;
                    v[(r * 3 + 5) % n_samples] = -9;
                    v
                }
                _ => (0..n_samples)
                    .map(|i| match (i + r) % 4 {
                        0 => 0,
                        1 => 1,
                        2 => 2,
                        _ => -9,
                    })
                    .collect(),
            };
            all_rows.push(row);
        }

        // Trailing single-row streaming write after parallel batch
        let tail_row: Vec<i8> = (0..n_samples)
            .map(|i| if i % 2 == 0 { 2 } else { 0 })
            .collect();
        all_rows.push(tail_row);

        let mut writer = PgenWriter::create_overwrite(&prefix, &samples).unwrap();
        writer
            .write_hardcall_row("1", 100, "snp_lead", "A", "G", &all_rows[0])
            .unwrap();

        let ids: Vec<String> = (0..n_batch_rows).map(|i| format!("snp_{i}")).collect();
        let metas: Vec<HardcallRowMeta<'_>> = (0..n_batch_rows)
            .map(|i| HardcallRowMeta {
                chrom: "1",
                pos: (i as u64 + 2) * 100,
                id: ids[i].as_str(),
                ref_allele: "A",
                alt_allele: "G",
            })
            .collect();
        writer
            .write_hardcall_batch(&metas, |i| all_rows[i + 1].as_slice())
            .unwrap();

        writer
            .write_hardcall_row(
                "1",
                (n_batch_rows as u64 + 2) * 100,
                "snp_tail",
                "C",
                "T",
                all_rows.last().unwrap(),
            )
            .unwrap();
        writer.finish().unwrap();

        let pgen_path = prefix.with_extension("pgen");
        let mut reader = PgenReader::open(&pgen_path, n_samples, all_rows.len()).unwrap();
        let mut decoded = vec![0.0_f32; all_rows.len() * n_samples];
        assert_eq!(
            reader
                .read_source_block_f32(0, all_rows.len(), &mut decoded)
                .unwrap(),
            all_rows.len()
        );
        for (row_idx, row) in all_rows.iter().enumerate() {
            let expected: Vec<f32> = row
                .iter()
                .map(|&g| match g {
                    0 => 0.0,
                    1 => 1.0,
                    2 => 2.0,
                    _ => -9.0,
                })
                .collect();
            assert_eq!(
                &decoded[row_idx * n_samples..(row_idx + 1) * n_samples],
                expected.as_slice(),
                "parallel batch row {row_idx} mismatch"
            );
        }

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn compressed_hardcalls_with_phase_roundtrip_all_modes_including_ld_and_diploid_calls() {
        use super::{
            encode_phase_track_from_het_states, PgenWriter,
        };
        use crate::imp::types::{DiploidCall, DiploidCalls, VariantMeta};
        use crate::pgen::PgenReader;

        let n_samples = 128usize;
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "janusx-pgen-compressed-phase-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let prefix = root.join("phased_compressed");
        let samples: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();

        // Helper: compute expected (phase_present, phase_orient) bitvectors for a row
        // given per-sample het phase state (0=unphased, 1=0|1, 2=1|0; non-het ignored).
        let build_phase = |row: &[i8], per_sample_phase: &[u8]| -> Option<Vec<u8>> {
            let mut het_states = Vec::new();
            for (&g, &st) in row.iter().zip(per_sample_phase.iter()) {
                if g == 1 {
                    het_states.push(st);
                }
            }
            encode_phase_track_from_het_states(&het_states)
        };

        // Row 0: sparse common-0 (type 4 | 0x10) with all-phased hets
        let mut r0 = vec![0i8; n_samples];
        let mut p0 = vec![0u8; n_samples];
        r0[5] = 1;
        p0[5] = 1; // 0|1
        r0[19] = 1;
        p0[19] = 2; // 1|0
        r0[80] = 2;

        // Row 1: 1-bit + difflist (type 1 | 0x10) with mixed phased/unphased hets
        let mut r1: Vec<i8> = (0..n_samples).map(|i| if i % 3 == 0 { 2 } else { 0 }).collect();
        let mut p1 = vec![0u8; n_samples];
        r1[4] = 1;
        p1[4] = 2; // 1|0
        r1[17] = 1;
        p1[17] = 0; // 0/1 unphased
        r1[99] = 1;
        p1[99] = 1; // 0|1

        // Row 2: direct LD copy of Row 1 (type 2 | 0x10) with different phase orientations
        let mut r2 = r1.clone();
        let mut p2 = vec![0u8; n_samples];
        r2[10] = 1;
        p2[4] = 1; // 0|1
        p2[10] = 2; // 1|0
        p2[17] = 2; // 1|0
        p2[99] = 0; // unphased

        // Row 3: inverted LD copy of Row 1 (type 3 | 0x10) with all-phased hets
        let mut r3: Vec<i8> = r1
            .iter()
            .map(|&g| match g {
                0 => 2,
                2 => 0,
                other => other,
            })
            .collect();
        let mut p3 = vec![0u8; n_samples];
        r3[4] = 1;
        p3[4] = 2; // 1|0
        r3[17] = 1;
        p3[17] = 1; // 0|1
        r3[99] = 1;
        p3[99] = 2; // 1|0

        // Row 4: dense 2-bit (type 0 | 0x10) with mixed phase
        let r4: Vec<i8> = (0..n_samples)
            .map(|i| match i % 4 {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => -9,
            })
            .collect();
        let mut p4 = vec![0u8; n_samples];
        for i in (1..n_samples).step_by(4) {
            p4[i] = match (i / 4) % 3 {
                0 => 0,
                1 => 1,
                _ => 2,
            };
        }

        // Row 5: unphased hets (phase_track == None -> no 0x10 bit)
        let mut r5 = vec![0i8; n_samples];
        r5[2] = 1;
        r5[60] = 1;
        let p5 = vec![0u8; n_samples];

        // Row 6: via write_row (DiploidCalls) with phased hets
        let mut diploid_vec = Vec::with_capacity(n_samples);
        let mut r6 = vec![0i8; n_samples];
        let mut p6 = vec![0u8; n_samples];
        for i in 0..n_samples {
            if i == 7 {
                diploid_vec.push(DiploidCall { alleles: [Some(1), Some(0)], phased: true });
                r6[i] = 1;
                p6[i] = 2;
            } else if i == 33 {
                diploid_vec.push(DiploidCall { alleles: [Some(0), Some(1)], phased: true });
                r6[i] = 1;
                p6[i] = 1;
            } else if i == 90 {
                diploid_vec.push(DiploidCall { alleles: [Some(0), Some(1)], phased: false });
                r6[i] = 1;
                p6[i] = 0;
            } else if i % 5 == 0 {
                diploid_vec.push(DiploidCall { alleles: [Some(1), Some(1)], phased: true });
                r6[i] = 2;
            } else {
                diploid_vec.push(DiploidCall { alleles: [Some(0), Some(0)], phased: false });
                r6[i] = 0;
            }
        }

        let rows = vec![r0, r1, r2, r3, r4, r5, r6];
        let phases = vec![p0, p1, p2, p3, p4, p5, p6];

        let mut writer = PgenWriter::create_overwrite(&prefix, &samples).unwrap();
        for idx in 0..6 {
            let phase_bytes = build_phase(&rows[idx], &phases[idx]);
            writer
                .write_hardcall_row_with_phase(
                    "1",
                    (idx + 1) as u64 * 100,
                    &format!("snp{idx}"),
                    "A",
                    "G",
                    &rows[idx],
                    phase_bytes.as_deref(),
                )
                .unwrap();
        }
        let meta6 = VariantMeta {
            chrom: "1".to_owned(),
            pos: 700,
            id: "snp6".to_owned(),
            ref_allele: "C".to_owned(),
            alt_alleles: vec!["T".to_owned()],
        };
        writer
            .write_row(&meta6, &DiploidCalls::from_calls(diploid_vec), None)
            .unwrap();
        writer.finish().unwrap();

        let pgen_path = prefix.with_extension("pgen");
        let mut reader = PgenReader::open(&pgen_path, n_samples, rows.len()).unwrap();
        let mut decoded_f32 = vec![0.0_f32; rows.len() * n_samples];
        assert_eq!(
            reader
                .read_source_block_f32(0, rows.len(), &mut decoded_f32)
                .unwrap(),
            rows.len()
        );
        let bytes_per_var = n_samples.div_ceil(4);
        let mut packed_hc = vec![0u8; rows.len() * bytes_per_var];
        assert_eq!(
            reader
                .read_source_block(0, rows.len(), &mut packed_hc)
                .unwrap(),
            rows.len()
        );
        let words_per_row = n_samples.div_ceil(64);
        let mut phase_present = vec![0u64; rows.len() * words_per_row];
        let mut phase_orient = vec![0u64; rows.len() * words_per_row];
        assert_eq!(
            reader
                .read_source_block_phase_bits(
                    0,
                    rows.len(),
                    &packed_hc,
                    &mut phase_present,
                    &mut phase_orient,
                )
                .unwrap(),
            rows.len()
        );

        for row_idx in 0..rows.len() {
            let expected_hc: Vec<f32> = rows[row_idx]
                .iter()
                .map(|&g| match g {
                    0 => 0.0,
                    1 => 1.0,
                    2 => 2.0,
                    _ => -9.0,
                })
                .collect();
            assert_eq!(
                &decoded_f32[row_idx * n_samples..(row_idx + 1) * n_samples],
                expected_hc.as_slice(),
                "hardcall mismatch at row {row_idx}"
            );
            for s in 0..n_samples {
                let word = row_idx * words_per_row + (s >> 6);
                let bit = 1u64 << (s & 63);
                let got_present = (phase_present[word] & bit) != 0;
                let got_orient = (phase_orient[word] & bit) != 0;
                let st = if rows[row_idx][s] == 1 {
                    phases[row_idx][s]
                } else {
                    0
                };
                assert_eq!(
                    got_present,
                    st != 0,
                    "phase_present mismatch at row {row_idx} sample {s}"
                );
                assert_eq!(
                    got_orient,
                    st == 2,
                    "phase_orient mismatch at row {row_idx} sample {s}"
                );
            }
        }

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn parallel_batch_with_optional_phase_and_zstd_pvar_roundtrips() {
        use super::{
            encode_hardcall_rows_with_phase_parallel, encode_phase_track_from_het_states,
            HardcallRowMeta, PgenWriter,
        };
        use crate::pgen::PgenReader;

        let n_samples = 96usize;
        let n_rows = 140usize;
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "janusx-pgen-par-phase-zst-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let prefix = root.join("par_phased");
        let samples: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();

        let mut rows: Vec<Vec<i8>> = Vec::with_capacity(n_rows);
        let mut phase_states: Vec<Vec<u8>> = Vec::with_capacity(n_rows);
        let mut phase_tracks: Vec<Option<Vec<u8>>> = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let row: Vec<i8> = (0..n_samples)
                .map(|i| match (i + r) % 5 {
                    0 | 1 => 0,
                    2 => 1,
                    3 => 2,
                    _ => -9,
                })
                .collect();
            let mut st = vec![0u8; n_samples];
            let mut het_st = Vec::new();
            for i in 0..n_samples {
                if row[i] == 1 {
                    let code = if r % 3 == 0 {
                        0 // unphased row
                    } else if r % 3 == 1 {
                        if (i + r) % 2 == 0 { 1 } else { 2 } // all-phased row
                    } else {
                        ((i + r) % 3) as u8 // mixed row
                    };
                    st[i] = code;
                    het_st.push(code);
                }
            }
            phase_tracks.push(encode_phase_track_from_het_states(&het_st));
            rows.push(row);
            phase_states.push(st);
        }

        let ids: Vec<String> = (0..n_rows).map(|i| format!("rs{i}")).collect();
        let metas: Vec<HardcallRowMeta<'_>> = (0..n_rows)
            .map(|i| HardcallRowMeta {
                chrom: "1",
                pos: (i as u64 + 1) * 10,
                id: ids[i].as_str(),
                ref_allele: "A",
                alt_allele: "T",
            })
            .collect();

        let mut writer = PgenWriter::create_overwrite_with_options(&prefix, &samples, true).unwrap();
        let chunks = encode_hardcall_rows_with_phase_parallel(
            n_samples,
            0,
            n_rows,
            |i| rows[i].as_slice(),
            |i| phase_tracks[i].as_deref(),
        )
        .unwrap();
        writer.write_encoded_hardcall_chunks(&chunks, &metas).unwrap();
        writer.finish().unwrap();

        assert!(prefix.with_extension("pvar.zst").is_file());
        let pgen_path = prefix.with_extension("pgen");
        let mut reader = PgenReader::open(&pgen_path, n_samples, n_rows).unwrap();
        let bytes_per_var = n_samples.div_ceil(4);
        let mut packed_hc = vec![0u8; n_rows * bytes_per_var];
        assert_eq!(reader.read_source_block(0, n_rows, &mut packed_hc).unwrap(), n_rows);
        let words_per_row = n_samples.div_ceil(64);
        let mut phase_present = vec![0u64; n_rows * words_per_row];
        let mut phase_orient = vec![0u64; n_rows * words_per_row];
        assert_eq!(
            reader
                .read_source_block_phase_bits(
                    0,
                    n_rows,
                    &packed_hc,
                    &mut phase_present,
                    &mut phase_orient,
                )
                .unwrap(),
            n_rows
        );
        for r in 0..n_rows {
            for s in 0..n_samples {
                let word = r * words_per_row + (s >> 6);
                let bit = 1u64 << (s & 63);
                let st = if rows[r][s] == 1 { phase_states[r][s] } else { 0 };
                assert_eq!((phase_present[word] & bit) != 0, st != 0, "r={r} s={s}");
                assert_eq!((phase_orient[word] & bit) != 0, st == 2, "r={r} s={s}");
            }
        }

        fs::remove_dir_all(&root).unwrap();
    }
}
