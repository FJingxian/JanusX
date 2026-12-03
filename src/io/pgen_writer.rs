//! Streaming writer for biallelic hard calls and deterministic presence rows.
//!
//! Hard-call records store the 2-bit genotype track plus phase information.
//! Presence rows use PGEN's constant or 1-bit encodings. Record lengths and
//! block offsets are written only at finish, after the input row count is
//! known; payloads are streamed to sibling scratch files. PVAR may be emitted
//! as plain text or zstd-compressed text.

use crate::imp::types::{DiploidCalls, VariantMeta};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const PGEN_BLOCK_VARIANTS: usize = 1 << 16;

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

    pub(crate) fn create_with_pvar_compression(
        prefix: &Path,
        samples: &[String],
        compress_pvar: bool,
    ) -> Result<Self, String> {
        Self::create_with_options(prefix, samples, compress_pvar, false)
    }

    /// Create a native PGEN writer whose completed fileset replaces existing
    /// output members. This preserves the overwrite behavior of the generic
    /// `gformat` conversion path; kmerge and imputation continue to use the
    /// safer no-overwrite constructor above.
    pub(crate) fn create_overwrite(prefix: &Path, samples: &[String]) -> Result<Self, String> {
        Self::create_with_options(prefix, samples, false, true)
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
            PvarSink::Plain(BufWriter::new(pvar_file))
        };
        writeln!(
            pvar,
            "##INFO=<ID=PR,Number=0,Type=Flag,Description=\"Provisional reference allele\">"
        )
        .and_then(|_| writeln!(pvar, "#CHROM\tPOS\tID\tREF\tALT\tINFO"))
        .map_err(|err| format!("write {}: {err}", temp_pvar.display()))?;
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
        let data = BufWriter::new(
            create_temp_file(&temp_data)
                .map_err(|err| format!("create {}: {err}", temp_data.display()))?,
        );
        let types = BufWriter::new(
            create_temp_file(&temp_types)
                .map_err(|err| format!("create {}: {err}", temp_types.display()))?,
        );
        let lengths = BufWriter::new(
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

        let mut hardcalls = vec![0u8; self.n_samples.div_ceil(4)];
        let phase_info = encode_phase_track(calls)?;
        for (sample, call) in calls.iter().enumerate() {
            call.validate_alleles(meta.allele_count())?;
            let category = match call.alleles {
                [Some(0), Some(0)] => 0,
                [Some(0), Some(1)] | [Some(1), Some(0)] => 1,
                [Some(1), Some(1)] => 2,
                [None, None] => 3,
                _ => {
                    return Err(format!(
                        "PGEN output requires complete biallelic hard calls at {}:{} sample {}",
                        meta.chrom,
                        meta.pos,
                        sample + 1
                    ));
                }
            };
            let bit_offset = (sample & 3) * 2;
            hardcalls[sample >> 2] |= category << bit_offset;
        }

        // Aux2 header bit 0 clear means phase information is present for every
        // heterozygote; remaining bits encode the 1|0 orientation.
        let mut record = hardcalls;
        record.extend_from_slice(&phase_info);
        self.write_encoded_record(0x10, &record, meta)?;
        Ok(())
    }

    /// Write an unphased biallelic hard-call row from JanusX's compact
    /// genotype coding (0, 1, 2, and a negative value for missing).
    ///
    /// This is the streaming counterpart used by the generic Python
    /// genotype writer.  It deliberately emits the same native PGEN 0x10
    /// record layout as `write_row`, without constructing a `DiploidCalls`
    /// object for every marker.
    pub(crate) fn write_hardcall_row(
        &mut self,
        chrom: &str,
        pos: u64,
        id: &str,
        ref_allele: &str,
        alt_allele: &str,
        row: &[i8],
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

        // Native PGEN hard-call categories are 0=hom-ref, 1=het,
        // 2=hom-alt, and 3=missing.  This is intentionally different from
        // the PLINK BED two-bit ordering used by mode 0x01.
        let mut record = vec![0u8; self.n_samples.div_ceil(4) + 1];
        for (sample, &genotype) in row.iter().enumerate() {
            let category = match genotype {
                0 => 0u8,
                1 => 1u8,
                2 => 2u8,
                _ => 3u8,
            };
            record[sample >> 2] |= category << ((sample & 3) * 2);
        }
        // The final byte is the empty phase track used for unphased calls.
        record[self.n_samples.div_ceil(4)] = 0;

        self.write_record_payload(0x10, &record)?;
        self.write_pvar_row(
            chrom.as_bytes(),
            pos,
            id.as_bytes(),
            ref_allele.as_bytes(),
            alt_allele.as_bytes(),
        )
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

    pub(crate) fn write_presence_row(
        &mut self,
        chrom: &str,
        pos: u64,
        id: &[u8],
        present: &[u8],
    ) -> Result<(), String> {
        let expected = self.n_samples.div_ceil(8);
        if present.len() != expected {
            return Err(format!(
                "presence bitset length mismatch: got {}, expected {}",
                present.len(),
                expected
            ));
        }
        if pos == 0 || pos > i32::MAX as u64 {
            return Err(format!(
                "PGEN position {pos} is outside the supported positive 32-bit range"
            ));
        }
        if chrom.is_empty() || chrom.chars().any(char::is_whitespace) {
            return Err("PGEN chromosome must be nonempty and contain no whitespace".to_owned());
        }
        if id.is_empty() || id.iter().any(u8::is_ascii_whitespace) {
            return Err("PGEN variant ID must be nonempty and contain no whitespace".to_owned());
        }
        let mut encoded = Vec::new();
        let record_type = encode_presence_bitset_record(self.n_samples, present, &mut encoded)?;
        self.write_record_payload(record_type, &encoded)?;
        self.write_pvar_row(chrom.as_bytes(), pos, id, b"A", b"G")
    }

    fn write_encoded_record(
        &mut self,
        record_type: u8,
        record: &[u8],
        meta: &VariantMeta,
    ) -> Result<(), String> {
        self.write_record_payload(record_type, record)?;
        let id = if meta.id.is_empty() {
            b".".as_slice()
        } else {
            meta.id.as_bytes()
        };
        self.write_pvar_row(
            meta.chrom.as_bytes(),
            meta.pos,
            id,
            meta.ref_allele.as_bytes(),
            meta.alt_alleles[0].as_bytes(),
        )
    }

    fn write_record_payload(&mut self, record_type: u8, record: &[u8]) -> Result<(), String> {
        let record_len = record.len();
        self.start_record(record_type, record_len)?;
        self.data
            .write_all(record)
            .map_err(|err| format!("write {}: {err}", self.temp_data.display()))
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
        pvar.write_all(chrom)
            .and_then(|_| write!(pvar, "\t{pos}\t"))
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

        let mut pgen = BufWriter::new(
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
        let mut lengths = BufReader::new(
            File::open(&self.temp_lengths)
                .map_err(|err| format!("open {}: {err}", self.temp_lengths.display()))?,
        );
        let mut types = BufReader::new(
            File::open(&self.temp_types)
                .map_err(|err| format!("open {}: {err}", self.temp_types.display()))?,
        );
        let mut row_start = 0usize;
        let mut packed_types = Vec::new();
        for _ in 0..block_count {
            let rows = (self.variant_count - row_start).min(PGEN_BLOCK_VARIANTS);
            let mut block_types = vec![0u8; rows];
            types
                .read_exact(&mut block_types)
                .map_err(|err| format!("read {}: {err}", self.temp_types.display()))?;
            write_block_record_types(&mut pgen, &block_types, use_4bit_types, &mut packed_types)
                .map_err(|err| format!("write {} record types: {err}", self.temp_pgen.display()))?;
            for _ in 0..rows {
                let mut encoded_len = [0u8; 4];
                lengths
                    .read_exact(&mut encoded_len)
                    .map_err(|err| format!("read {}: {err}", self.temp_lengths.display()))?;
                let bytes = u32::from_le_bytes(encoded_len).to_le_bytes();
                pgen.write_all(&bytes[..length_bytes]).map_err(|err| {
                    format!("write {} record lengths: {err}", self.temp_pgen.display())
                })?;
            }
            row_start += rows;
        }
        let mut records = File::open(&self.temp_data)
            .map_err(|err| format!("open {}: {err}", self.temp_data.display()))?;
        std::io::copy(&mut records, &mut pgen)
            .map_err(|err| format!("copy PGEN records: {err}"))?;
        pgen.flush()
            .map_err(|err| format!("flush {}: {err}", self.temp_pgen.display()))?;
        drop(pgen);

        // Publish each completed temporary file. The no-overwrite mode uses
        // hard links or create-new copies; the generic gformat mode preserves
        // its historical replacement behavior.
        let publications = [
            (&self.temp_pvar, &self.pvar_path),
            (&self.temp_psam, &self.psam_path),
            (&self.temp_pgen, &self.pgen_path),
        ];
        let mut published = Vec::with_capacity(publications.len());
        for (source, destination) in publications {
            let result = if self.overwrite_existing {
                publish_replace(source, destination)
            } else {
                publish_without_overwrite(source, destination)
            };
            if let Err(err) = result {
                for path in &published {
                    let _ = fs::remove_file(path);
                }
                return Err(format!(
                    "publish PGEN fileset member {} failed: {err}",
                    destination.display()
                ));
            }
            published.push(destination);
        }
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

fn publish_replace(source: &Path, destination: &Path) -> std::io::Result<()> {
    match fs::rename(source, destination) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            fs::remove_file(destination)?;
            fs::rename(source, destination)
        }
        Err(error) => Err(error),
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

/// Encode a sorted list of differing sample indices (all sharing `diff_category` in `0..=3`)
/// into a PLINK 2 PGEN difflist payload. Returns `false` if any 64-entry group's delta stream
/// exceeds 255 bytes or the encoded size would exceed `max_len`.
fn try_encode_uniform_difflist(
    n_samples: usize,
    diff_samples: &[u32],
    diff_category: u8,
    max_len: usize,
    out: &mut Vec<u8>,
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
    let mut deltas = Vec::with_capacity(count.saturating_sub(groups));
    let mut group_delta_lens = Vec::with_capacity(groups.saturating_sub(1));
    for (group_idx, chunk) in diff_samples.chunks(64).enumerate() {
        let delta_start = deltas.len();
        for pair in chunk.windows(2) {
            let delta = pair[1].saturating_sub(pair[0]);
            push_varint(&mut deltas, delta);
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
    out.extend_from_slice(&group_delta_lens);
    let fill_byte = (diff_category & 0x03) * 0x55;
    let full_value_bytes = count / 4;
    out.resize(out.len() + full_value_bytes, fill_byte);
    let rem = count & 3;
    if rem > 0 {
        let mask = ((1u16 << (rem * 2)) - 1) as u8;
        out.push(fill_byte & mask);
    }
    out.extend_from_slice(&deltas);
    out.len() < max_len
}

/// Encode a 0/1 presence row (represented by strictly ascending present sample indices)
/// into the most compact valid PLINK 2 PGEN Mode `0x10` hard-call record using categories
/// `0` (absent) and `2` (present). Returns the PGEN record type (`1`, `4`, `5`, or `6`).
pub(crate) fn encode_presence_samples_record(
    n_samples: usize,
    present_samples: &[u32],
    out: &mut Vec<u8>,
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
        && try_encode_uniform_difflist(n_samples, present_samples, 2, one_bit_len, out)
    {
        return Ok(4);
    }
    // Sparse absent -> type 6 (common=2, diffs=absent with category 0).
    let absent_count = n_samples.saturating_sub(present_count);
    if absent_count * 4 < n_samples {
        let mut absent = Vec::with_capacity(absent_count);
        let mut p_idx = 0usize;
        for sample_idx in 0..n_samples as u32 {
            if p_idx < present_count && present_samples[p_idx] == sample_idx {
                p_idx += 1;
            } else {
                absent.push(sample_idx);
            }
        }
        if try_encode_uniform_difflist(n_samples, &absent, 0, one_bit_len, out) {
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

fn encode_presence_bitset_record(
    n_samples: usize,
    present: &[u8],
    out: &mut Vec<u8>,
) -> Result<u8, String> {
    let byte_len = n_samples.div_ceil(8);
    let used_bits = n_samples & 7;
    let last_mask = if used_bits == 0 {
        u8::MAX
    } else {
        (1u8 << used_bits) - 1
    };
    let present_count: usize = present[..byte_len]
        .iter()
        .enumerate()
        .map(|(idx, byte)| {
            let value = if idx + 1 == byte_len {
                byte & last_mask
            } else {
                *byte
            };
            value.count_ones() as usize
        })
        .sum();
    if present_count == 0 {
        out.clear();
        return Ok(5);
    }
    if present_count == n_samples {
        out.clear();
        out.push(0);
        return Ok(6);
    }
    let one_bit_len = byte_len
        .checked_add(2)
        .ok_or_else(|| "PGEN presence record length overflow".to_owned())?;
    if present_count * 4 < n_samples {
        let mut samples = Vec::with_capacity(present_count);
        for (byte_idx, &raw_byte) in present[..byte_len].iter().enumerate() {
            let mut bits = if byte_idx + 1 == byte_len {
                raw_byte & last_mask
            } else {
                raw_byte
            };
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                samples.push((byte_idx * 8 + tz) as u32);
                bits &= bits - 1;
            }
        }
        if try_encode_uniform_difflist(n_samples, &samples, 2, one_bit_len, out) {
            return Ok(4);
        }
    } else if (n_samples - present_count) * 4 < n_samples {
        let mut absent = Vec::with_capacity(n_samples - present_count);
        for (byte_idx, &raw_byte) in present[..byte_len].iter().enumerate() {
            let mut bits = if byte_idx + 1 == byte_len {
                (!raw_byte) & last_mask
            } else {
                !raw_byte
            };
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                absent.push((byte_idx * 8 + tz) as u32);
                bits &= bits - 1;
            }
        }
        if try_encode_uniform_difflist(n_samples, &absent, 0, one_bit_len, out) {
            return Ok(6);
        }
    }
    out.clear();
    out.reserve(one_bit_len);
    out.push(2);
    if byte_len > 1 {
        out.extend_from_slice(&present[..byte_len - 1]);
    }
    out.push(present[byte_len - 1] & last_mask);
    out.push(0);
    Ok(1)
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
pub(crate) fn assemble_pgen_fileset_from_parts<F>(
    prefix: &Path,
    samples: &[String],
    parts: &[PgenBucketPart<'_>],
    overwrite_existing: bool,
    mut write_pvar_body: F,
) -> Result<(), String>
where
    F: FnMut(&mut dyn Write) -> Result<(), String>,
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

    {
        let pvar_file = create_temp_file(&temp_pvar)
            .map_err(|err| format!("create {}: {err}", temp_pvar.display()))?;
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
            .map_err(|err| format!("flush {}: {err}", temp_pvar.display()))?;
    }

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
    let mut global_row = 0usize;
    for part in parts {
        let mut lengths = BufReader::new(
            File::open(part.lengths_path)
                .map_err(|err| format!("open {}: {err}", part.lengths_path.display()))?,
        );
        for _ in 0..part.n_variants {
            let mut raw = [0u8; 4];
            lengths
                .read_exact(&mut raw)
                .map_err(|err| format!("read {}: {err}", part.lengths_path.display()))?;
            let len = u32::from_le_bytes(raw) as u64;
            let block_idx = global_row / PGEN_BLOCK_VARIANTS;
            block_bytes[block_idx] = block_bytes[block_idx]
                .checked_add(len)
                .ok_or_else(|| "PGEN block size overflow".to_owned())?;
            global_row += 1;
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

    {
        let mut pgen = BufWriter::with_capacity(
            1 << 20,
            create_temp_file(&temp_pgen)
                .map_err(|err| format!("create {}: {err}", temp_pgen.display()))?,
        );
        pgen.write_all(&[0x6c, 0x1b, 0x10])
            .and_then(|_| pgen.write_all(&(variant_count as u32).to_le_bytes()))
            .and_then(|_| pgen.write_all(&(samples.len() as u32).to_le_bytes()))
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
        let mut row_start = 0usize;
        for _ in 0..block_count {
            let rows = (variant_count - row_start).min(PGEN_BLOCK_VARIANTS);
            block_types.clear();
            block_types.resize(rows, 0);
            let mut filled = 0usize;
            while filled < rows {
                if type_part_rem == 0 {
                    let part = &parts[type_part_idx];
                    type_reader = Some(BufReader::new(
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
                    len_reader =
                        Some(BufReader::new(File::open(part.lengths_path).map_err(
                            |err| format!("open {}: {err}", part.lengths_path.display()),
                        )?));
                    len_part_rem = part.n_variants;
                    len_part_idx += 1;
                }
                let take = (rows - len_written).min(len_part_rem);
                let reader = len_reader.as_mut().unwrap();
                for _ in 0..take {
                    let mut raw = [0u8; 4];
                    reader
                        .read_exact(&mut raw)
                        .map_err(|err| format!("read PGEN part lengths: {err}"))?;
                    pgen.write_all(&raw[..length_bytes]).map_err(|err| {
                        format!("write {} record lengths: {err}", temp_pgen.display())
                    })?;
                }
                len_written += take;
                len_part_rem -= take;
            }
            row_start += rows;
        }

        for part in parts {
            let mut records = File::open(part.records_path)
                .map_err(|err| format!("open {}: {err}", part.records_path.display()))?;
            std::io::copy(&mut records, &mut pgen)
                .map_err(|err| format!("copy {}: {err}", part.records_path.display()))?;
        }
        pgen.flush()
            .map_err(|err| format!("flush {}: {err}", temp_pgen.display()))?;
    }

    let publications = [
        (&temp_pvar, &pvar_path),
        (&temp_psam, &psam_path),
        (&temp_pgen, &pgen_path),
    ];
    let mut published = Vec::with_capacity(publications.len());
    for (source, destination) in publications {
        let result = if overwrite_existing {
            publish_replace(source, destination)
        } else {
            publish_without_overwrite(source, destination)
        };
        if let Err(err) = result {
            for path in &published {
                let _ = fs::remove_file(path);
            }
            return Err(format!(
                "publish PGEN fileset member {} failed: {err}",
                destination.display()
            ));
        }
        published.push(destination);
    }
    temp_guard.armed = false;
    for path in [&temp_pgen, &temp_pvar, &temp_psam] {
        let _ = fs::remove_file(path);
    }
    Ok(())
}

fn encode_phase_track(calls: &DiploidCalls) -> Result<Vec<u8>, String> {
    let heterozygote_count = calls.iter().filter(|call| call.is_heterozygous()).count();
    if heterozygote_count == 0 {
        return Ok(vec![0]);
    }
    let phased_count = calls
        .iter()
        .filter(|call| call.is_heterozygous() && call.phased)
        .count();
    let all_phased = phased_count == heterozygote_count;
    if all_phased {
        let mut bytes = vec![0u8; (heterozygote_count + 1).div_ceil(8)];
        for (index, call) in calls
            .iter()
            .filter(|call| call.is_heterozygous())
            .enumerate()
        {
            if call.alleles == [Some(1), Some(0)] {
                set_bit(&mut bytes, index + 1);
            }
        }
        return Ok(bytes);
    }

    let presence_bytes = (heterozygote_count + 1).div_ceil(8);
    let orientation_bytes = phased_count.div_ceil(8);
    let mut bytes = vec![0u8; presence_bytes + orientation_bytes];
    bytes[0] |= 1;
    let mut phase_index = 0usize;
    for (het_index, call) in calls
        .iter()
        .filter(|call| call.is_heterozygous())
        .enumerate()
    {
        if !call.phased {
            continue;
        }
        set_bit(&mut bytes, het_index + 1);
        if call.alleles == [Some(1), Some(0)] {
            set_bit(&mut bytes[presence_bytes..], phase_index);
        }
        phase_index += 1;
    }
    Ok(bytes)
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
}
