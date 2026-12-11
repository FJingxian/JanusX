use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use std::fmt::Write as _;

use crate::gfcore::SiteInfo as CoreSiteInfo;
use crate::gfreader::SiteInfo as PySiteInfo;
use crate::linalg::{chisq_from_beta_se_and_optional_plrt, sanitize_assoc_pvalue};
use crate::stats_common::AsyncTsvWriter;

pub(crate) type AssocTsvMetadata = (Vec<String>, Vec<i64>, Vec<String>, Vec<String>, Vec<String>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AssocResultCols {
    Basic3,
    Plrt4,
    Lmm2_6,
}

impl AssocResultCols {
    #[inline]
    pub(crate) fn from_usize(result_cols: usize) -> Result<Self, String> {
        match result_cols {
            3 => Ok(Self::Basic3),
            4 => Ok(Self::Plrt4),
            6 => Ok(Self::Lmm2_6),
            other => Err(format!(
                "unsupported GWAS result column count: {other} (expected 3, 4, or 6)"
            )),
        }
    }

    #[inline]
    pub(crate) fn as_usize(self) -> usize {
        match self {
            Self::Basic3 => 3,
            Self::Plrt4 => 4,
            Self::Lmm2_6 => 6,
        }
    }

    #[inline]
    pub(crate) fn header(self) -> &'static [u8] {
        match self {
            Self::Basic3 => {
                b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\n"
            }
            Self::Plrt4 => {
                b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\tplrt\n"
            }
            Self::Lmm2_6 => {
                b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\tlambda\tml\tplrt\n"
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum AssocMissBlock<'a> {
    #[allow(dead_code)] // Covered by count/rate compatibility tests.
    CountI64 {
        values: &'a [i64],
        n_samples: usize,
    },
    CountUsize {
        values: &'a [usize],
        n_samples: usize,
    },
    CountUsizeF32 {
        values: &'a [usize],
        n_samples: usize,
    },
    Rate(&'a [f32]),
}

impl AssocMissBlock<'_> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::CountI64 { values, .. } => values.len(),
            Self::CountUsize { values, .. } | Self::CountUsizeF32 { values, .. } => values.len(),
            Self::Rate(values) => values.len(),
        }
    }

    #[inline]
    fn has_valid_denominator(self) -> bool {
        match self {
            Self::CountI64 { n_samples, .. }
            | Self::CountUsize { n_samples, .. }
            | Self::CountUsizeF32 { n_samples, .. } => n_samples > 0,
            Self::Rate(_) => true,
        }
    }

    #[inline]
    fn rate_at(self, index: usize) -> f64 {
        match self {
            Self::CountI64 { values, n_samples } => values[index] as f64 / n_samples as f64,
            Self::CountUsize { values, n_samples } => values[index] as f64 / n_samples as f64,
            Self::CountUsizeF32 { values, n_samples } => {
                (values[index] as f32 / n_samples as f32) as f64
            }
            Self::Rate(values) => values[index] as f64,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AssocArraysBlock<'a> {
    pub(crate) chrom: &'a [String],
    pub(crate) pos: &'a [i64],
    pub(crate) snp: &'a [String],
    pub(crate) allele0: &'a [String],
    pub(crate) allele1: &'a [String],
    pub(crate) maf: &'a [f32],
    pub(crate) miss: AssocMissBlock<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AssocCoreSitesBlock<'a> {
    pub(crate) sites: &'a [CoreSiteInfo],
    pub(crate) maf: &'a [f32],
    pub(crate) miss: AssocMissBlock<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum AssocResultLayout {
    ResultCols {
        schema: AssocResultCols,
        row_stride: usize,
    },
    PrecomputedChisqBasic3 {
        row_stride: usize,
        beta_col: usize,
        se_col: usize,
        chisq_col: usize,
        raw_p_col: usize,
    },
}

impl AssocResultLayout {
    #[inline]
    fn row_stride(self) -> usize {
        match self {
            Self::ResultCols { row_stride, .. } => row_stride,
            Self::PrecomputedChisqBasic3 { row_stride, .. } => row_stride,
        }
    }
}

pub(crate) fn resolve_assoc_tsv_metadata(
    bed_prefix: Option<&str>,
    chrom: Vec<String>,
    pos: Vec<i64>,
    snp: Vec<String>,
    allele0: Vec<String>,
    allele1: Vec<String>,
    row_indices: Option<&[usize]>,
    expected_len: usize,
) -> Result<AssocTsvMetadata, String> {
    let all_empty = chrom.is_empty()
        && pos.is_empty()
        && snp.is_empty()
        && allele0.is_empty()
        && allele1.is_empty();
    if all_empty {
        let prefix = bed_prefix
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "empty TSV metadata requires non-empty bed_prefix".to_string())?;
        let (chrom2, pos2, snp2, allele02, allele12) =
            crate::gfcore::read_bim_columns(prefix, row_indices)?;
        if chrom2.len() != expected_len
            || pos2.len() != expected_len
            || snp2.len() != expected_len
            || allele02.len() != expected_len
            || allele12.len() != expected_len
        {
            return Err(format!(
                "BIM metadata length mismatch: expected={expected_len}, chrom={}, pos={}, snp={}, allele0={}, allele1={}",
                chrom2.len(),
                pos2.len(),
                snp2.len(),
                allele02.len(),
                allele12.len(),
            ));
        }
        let pos64 = pos2.into_iter().map(|v| v as i64).collect::<Vec<i64>>();
        return Ok((chrom2, pos64, snp2, allele02, allele12));
    }
    if chrom.len() != expected_len
        || pos.len() != expected_len
        || snp.len() != expected_len
        || allele0.len() != expected_len
        || allele1.len() != expected_len
    {
        return Err(format!(
            "TSV metadata length mismatch: rows={expected_len}, chrom={}, pos={}, snp={}, allele0={}, allele1={}",
            chrom.len(),
            pos.len(),
            snp.len(),
            allele0.len(),
            allele1.len()
        ));
    }
    Ok((chrom, pos, snp, allele0, allele1))
}

pub(crate) struct AssocTsvSink {
    path: String,
    result_cols: Option<AssocResultCols>,
    rows_written: usize,
    buffer_bytes: usize,
    queue_depth: usize,
    text_buf: String,
    writer: Option<AsyncTsvWriter>,
}

impl AssocTsvSink {
    #[inline]
    pub(crate) fn with_config(
        path: impl Into<String>,
        buffer_bytes: usize,
        queue_depth: usize,
    ) -> Self {
        let path = path.into();
        let cap = buffer_bytes.max(8 * 1024);
        Self {
            path,
            result_cols: None,
            rows_written: 0,
            buffer_bytes: cap,
            queue_depth: queue_depth.max(1),
            text_buf: String::with_capacity(cap),
            writer: None,
        }
    }

    #[inline]
    pub(crate) fn rows_written(&self) -> usize {
        self.rows_written
    }

    #[inline]
    pub(crate) fn text_buf_mut(&mut self) -> &mut String {
        &mut self.text_buf
    }

    #[inline]
    pub(crate) fn ensure_result_cols(
        &mut self,
        result_cols: usize,
    ) -> Result<AssocResultCols, String> {
        let schema = AssocResultCols::from_usize(result_cols)?;
        match self.result_cols {
            None => {
                self.result_cols = Some(schema);
                self.writer = Some(AsyncTsvWriter::with_config(
                    &self.path,
                    schema.header(),
                    64 * 1024 * 1024,
                    self.queue_depth,
                )?);
            }
            Some(prev) if prev != schema => {
                return Err(format!(
                    "inconsistent results columns across chunks: expected {}, got {}",
                    prev.as_usize(),
                    schema.as_usize()
                ));
            }
            Some(_) => {}
        }
        Ok(schema)
    }

    #[inline]
    pub(crate) fn add_rows(&mut self, rows: usize) {
        self.rows_written = self.rows_written.saturating_add(rows);
    }

    pub(crate) fn maybe_flush_text(&mut self) -> Result<(), String> {
        if self.text_buf.len() >= self.buffer_bytes {
            self.flush_text()?;
        }
        Ok(())
    }

    pub(crate) fn flush_text(&mut self) -> Result<(), String> {
        if self.text_buf.is_empty() {
            return Ok(());
        }
        let writer = self
            .writer
            .as_ref()
            .ok_or_else(|| "writer is closed".to_string())?;
        let payload =
            std::mem::replace(&mut self.text_buf, String::with_capacity(self.buffer_bytes))
                .into_bytes();
        writer.send(payload)
    }

    pub(crate) fn append_text(
        &mut self,
        text: String,
        result_cols: usize,
        rows: usize,
    ) -> Result<(), String> {
        if rows == 0 || text.is_empty() {
            return Ok(());
        }
        self.ensure_result_cols(result_cols)?;
        self.rows_written = self.rows_written.saturating_add(rows);
        let writer = self
            .writer
            .as_ref()
            .ok_or_else(|| "writer is closed".to_string())?;
        writer.send(text.into_bytes())
    }

    pub(crate) fn send_block(&mut self, data: Vec<u8>) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        let writer = self
            .writer
            .as_ref()
            .ok_or_else(|| "writer is closed".to_string())?;
        writer.send(data)
    }

    pub(crate) fn finish(&mut self) -> Result<(), String> {
        self.flush_text()?;
        if let Some(w) = self.writer.take() {
            w.finish()?;
        }
        Ok(())
    }
}

impl Drop for AssocTsvSink {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

const DIGIT_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
fn push_u64(buf: &mut String, mut v: u64) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        i -= 2;
        tmp[i] = DIGIT_PAIRS[rem];
        tmp[i + 1] = DIGIT_PAIRS[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        i -= 2;
        tmp[i] = DIGIT_PAIRS[rem];
        tmp[i + 1] = DIGIT_PAIRS[rem + 1];
    } else {
        i -= 1;
        tmp[i] = b'0' + (v as u8);
    }
    // SAFETY: `tmp[i..]` contains only ASCII digits '0'..='9'.
    buf.push_str(unsafe { std::str::from_utf8_unchecked(&tmp[i..]) });
}

#[inline]
fn push_i64(buf: &mut String, v: i64) {
    if v < 0 {
        buf.push('-');
    }
    push_u64(buf, v.unsigned_abs());
}

#[inline]
fn push_fixed_4(buf: &mut String, v: f64) {
    if v.is_finite() {
        let abs_v = v.abs();
        // Keep the scaled value below 2^52 so rounding midpoints are representable.
        if abs_v < 1e11 {
            let scaled = abs_v * 10_000.0;
            let frac = scaled - scaled.floor();
            if (frac - 0.5).abs() > 1e-4 {
                if v.is_sign_negative() {
                    buf.push('-');
                }
                let n = scaled.round_ties_even() as u64;
                push_u64(buf, n / 10_000);
                let rem = (n % 10_000) as usize;
                let hi = (rem / 100) * 2;
                let lo = (rem % 100) * 2;
                let frac_bytes = [
                    b'.',
                    DIGIT_PAIRS[hi],
                    DIGIT_PAIRS[hi + 1],
                    DIGIT_PAIRS[lo],
                    DIGIT_PAIRS[lo + 1],
                ];
                // SAFETY: `frac_bytes` contains '.' and ASCII digits.
                buf.push_str(unsafe { std::str::from_utf8_unchecked(&frac_bytes) });
                return;
            }
        }
    }
    let _ = write!(buf, "{v:.4}");
}

#[inline]
fn pow10_f64_fast(exp: i32) -> f64 {
    const POW10_POS_LO: [f64; 32] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18, 1e19, 1e20, 1e21, 1e22, 1e23, 1e24, 1e25, 1e26, 1e27, 1e28, 1e29, 1e30, 1e31,
    ];
    const POW10_POS_HI: [f64; 10] = [
        1e0, 1e32, 1e64, 1e96, 1e128, 1e160, 1e192, 1e224, 1e256, 1e288,
    ];
    const POW10_NEG_LO: [f64; 32] = [
        1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13,
        1e-14, 1e-15, 1e-16, 1e-17, 1e-18, 1e-19, 1e-20, 1e-21, 1e-22, 1e-23, 1e-24, 1e-25, 1e-26,
        1e-27, 1e-28, 1e-29, 1e-30, 1e-31,
    ];
    const POW10_NEG_HI: [f64; 10] = [
        1e0, 1e-32, 1e-64, 1e-96, 1e-128, 1e-160, 1e-192, 1e-224, 1e-256, 1e-288,
    ];
    if exp >= 0 {
        let u = exp as usize;
        POW10_POS_HI[u >> 5] * POW10_POS_LO[u & 31]
    } else {
        let u = (-exp) as usize;
        POW10_NEG_HI[u >> 5] * POW10_NEG_LO[u & 31]
    }
}

#[inline]
fn push_sci_4(buf: &mut String, v: f64) {
    if !v.is_finite() {
        let _ = write!(buf, "{v:.4e}");
        return;
    }
    if v == 0.0 {
        if v.is_sign_negative() {
            buf.push_str("-0.0000e0");
        } else {
            buf.push_str("0.0000e0");
        }
        return;
    }
    let abs_v = v.abs();
    if (1e-300..1e300).contains(&abs_v) {
        let mut exp = abs_v.log10().floor() as i32;
        let mut mant = abs_v * pow10_f64_fast(-exp);
        if mant < 1.0 {
            exp -= 1;
            mant = abs_v * pow10_f64_fast(-exp);
        } else if mant >= 10.0 {
            exp += 1;
            mant = abs_v * pow10_f64_fast(-exp);
        }
        let scaled = mant * 10_000.0;
        let frac = scaled - scaled.floor();
        if (frac - 0.5).abs() > 1e-3 {
            let n = scaled.round_ties_even() as u32;
            if (10_000..=99_999).contains(&n) {
                if v.is_sign_negative() {
                    buf.push('-');
                }
                let d0 = b'0' + (n / 10_000) as u8;
                let rem = (n % 10_000) as usize;
                let hi = (rem / 100) * 2;
                let lo = (rem % 100) * 2;
                let prefix = [
                    d0,
                    b'.',
                    DIGIT_PAIRS[hi],
                    DIGIT_PAIRS[hi + 1],
                    DIGIT_PAIRS[lo],
                    DIGIT_PAIRS[lo + 1],
                    b'e',
                ];
                // SAFETY: `prefix` contains only ASCII digits, '.', and 'e'.
                buf.push_str(unsafe { std::str::from_utf8_unchecked(&prefix) });
                push_i64(buf, exp as i64);
                return;
            }
        }
    }
    let _ = write!(buf, "{v:.4e}");
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_assoc_prefix_and_basic(
    text_buf: &mut String,
    chrom: &str,
    pos: i64,
    snp_name: &str,
    a0: &str,
    a1: &str,
    maf: f32,
    miss_rate: f64,
    beta: f64,
    se: f64,
    chisq: f64,
    pwald: f64,
) {
    text_buf.push_str(chrom);
    text_buf.push('\t');
    push_i64(text_buf, pos);
    text_buf.push('\t');
    text_buf.push_str(snp_name);
    text_buf.push('\t');
    text_buf.push_str(a0);
    text_buf.push('\t');
    text_buf.push_str(a1);
    text_buf.push('\t');
    push_fixed_4(text_buf, maf as f64);
    text_buf.push('\t');
    push_fixed_4(text_buf, miss_rate);
    text_buf.push('\t');
    push_fixed_4(text_buf, beta);
    text_buf.push('\t');
    push_fixed_4(text_buf, se);
    text_buf.push('\t');
    push_sci_4(text_buf, chisq);
    text_buf.push('\t');
    push_sci_4(text_buf, pwald);
}

#[inline]
fn append_assoc_row_text(
    text_buf: &mut String,
    result_cols: AssocResultCols,
    model_key: &str,
    site: &PySiteInfo,
    snp_name: &str,
    maf: f32,
    miss_rate: f32,
    row: &[f64],
) {
    let _ = model_key;
    let beta = row[0];
    let se = row[1];
    let pwald = sanitize_assoc_pvalue(beta, se, row[2]);
    let chisq = chisq_from_beta_se_and_optional_plrt(beta, se, None);
    push_assoc_prefix_and_basic(
        text_buf,
        &site.chrom,
        site.pos as i64,
        snp_name,
        &site.ref_allele,
        &site.alt_allele,
        maf,
        miss_rate as f64,
        beta,
        se,
        chisq,
        pwald,
    );
    match result_cols {
        AssocResultCols::Basic3 => text_buf.push('\n'),
        AssocResultCols::Plrt4 => {
            text_buf.push('\t');
            push_sci_4(text_buf, row[3]);
            text_buf.push('\n');
        }
        AssocResultCols::Lmm2_6 => {
            let _ = writeln!(text_buf, "\t{:.6e}\t{:.6e}\t{:.4e}", row[3], row[4], row[5]);
        }
    }
}

#[inline]
pub(crate) fn append_assoc_row_from_fields(
    text_buf: &mut String,
    layout: AssocResultLayout,
    model_key: &str,
    chrom: &str,
    pos: i64,
    snp_name: &str,
    allele0: &str,
    allele1: &str,
    maf: f32,
    miss_rate: f64,
    row: &[f64],
) {
    let _ = model_key;
    match layout {
        AssocResultLayout::ResultCols { schema, .. } => {
            let beta = row[0];
            let se = row[1];
            let pwald = sanitize_assoc_pvalue(beta, se, row[2]);
            let chisq = chisq_from_beta_se_and_optional_plrt(beta, se, None);
            push_assoc_prefix_and_basic(
                text_buf, chrom, pos, snp_name, allele0, allele1, maf, miss_rate, beta, se, chisq,
                pwald,
            );
            match schema {
                AssocResultCols::Basic3 => text_buf.push('\n'),
                AssocResultCols::Plrt4 => {
                    text_buf.push('\t');
                    push_sci_4(text_buf, row[3]);
                    text_buf.push('\n');
                }
                AssocResultCols::Lmm2_6 => {
                    let _ = writeln!(text_buf, "\t{:.6e}\t{:.6e}\t{:.4e}", row[3], row[4], row[5]);
                }
            }
        }
        AssocResultLayout::PrecomputedChisqBasic3 {
            beta_col,
            se_col,
            chisq_col,
            raw_p_col,
            ..
        } => {
            let beta = row[beta_col];
            let se = row[se_col];
            let pwald = sanitize_assoc_pvalue(beta, se, row[raw_p_col]);
            push_assoc_prefix_and_basic(
                text_buf,
                chrom,
                pos,
                snp_name,
                allele0,
                allele1,
                maf,
                miss_rate,
                beta,
                se,
                row[chisq_col],
                pwald,
            );
            text_buf.push('\n');
        }
    }
}

fn validate_assoc_arrays_block(meta: AssocArraysBlock<'_>, rows: usize) -> Result<(), String> {
    if meta.chrom.len() != rows
        || meta.pos.len() != rows
        || meta.snp.len() != rows
        || meta.allele0.len() != rows
        || meta.allele1.len() != rows
        || meta.maf.len() != rows
    {
        return Err(format!(
            "assoc TSV arrays length mismatch: rows={rows}, chrom={}, pos={}, snp={}, allele0={}, allele1={}, maf={}",
            meta.chrom.len(),
            meta.pos.len(),
            meta.snp.len(),
            meta.allele0.len(),
            meta.allele1.len(),
            meta.maf.len(),
        ));
    }
    let miss_len = meta.miss.len();
    if miss_len != rows {
        return Err(format!(
            "assoc TSV miss length mismatch: rows={rows}, miss={miss_len}"
        ));
    }
    if !meta.miss.has_valid_denominator() {
        return Err("assoc TSV miss count requires n_samples > 0".to_string());
    }
    Ok(())
}

fn validate_assoc_core_sites_block(
    meta: AssocCoreSitesBlock<'_>,
    rows: usize,
) -> Result<(), String> {
    if meta.sites.len() != rows || meta.maf.len() != rows {
        return Err(format!(
            "assoc TSV sites length mismatch: rows={rows}, sites={}, maf={}",
            meta.sites.len(),
            meta.maf.len(),
        ));
    }
    let miss_len = meta.miss.len();
    if miss_len != rows {
        return Err(format!(
            "assoc TSV miss length mismatch: rows={rows}, miss={miss_len}"
        ));
    }
    if !meta.miss.has_valid_denominator() {
        return Err("assoc TSV miss count requires n_samples > 0".to_string());
    }
    Ok(())
}

pub(crate) fn append_assoc_block_from_arrays(
    text_buf: &mut String,
    layout: AssocResultLayout,
    model_key: &str,
    meta: AssocArraysBlock<'_>,
    results: &[f64],
) -> Result<(), String> {
    let row_stride = layout.row_stride();
    if row_stride == 0 || results.len() % row_stride != 0 {
        return Err(format!(
            "assoc TSV result stride mismatch: len={}, row_stride={row_stride}",
            results.len()
        ));
    }
    let rows = results.len() / row_stride;
    validate_assoc_arrays_block(meta, rows)?;
    for row_idx in 0..rows {
        let base = row_idx * row_stride;
        append_assoc_row_from_fields(
            text_buf,
            layout,
            model_key,
            meta.chrom[row_idx].as_str(),
            meta.pos[row_idx],
            meta.snp[row_idx].as_str(),
            meta.allele0[row_idx].as_str(),
            meta.allele1[row_idx].as_str(),
            meta.maf[row_idx],
            meta.miss.rate_at(row_idx),
            &results[base..base + row_stride],
        );
    }
    Ok(())
}

pub(crate) fn append_assoc_block_from_core_sites(
    text_buf: &mut String,
    layout: AssocResultLayout,
    model_key: &str,
    meta: AssocCoreSitesBlock<'_>,
    results: &[f64],
) -> Result<(), String> {
    let row_stride = layout.row_stride();
    if row_stride == 0 || results.len() % row_stride != 0 {
        return Err(format!(
            "assoc TSV result stride mismatch: len={}, row_stride={row_stride}",
            results.len()
        ));
    }
    let rows = results.len() / row_stride;
    validate_assoc_core_sites_block(meta, rows)?;
    for row_idx in 0..rows {
        let base = row_idx * row_stride;
        let site = &meta.sites[row_idx];
        append_assoc_row_from_fields(
            text_buf,
            layout,
            model_key,
            site.chrom.as_str(),
            site.pos as i64,
            site.snp.as_str(),
            site.ref_allele.as_str(),
            site.alt_allele.as_str(),
            meta.maf[row_idx],
            meta.miss.rate_at(row_idx),
            &results[base..base + row_stride],
        );
    }
    Ok(())
}

#[inline]
pub(crate) fn send_text_buf(writer: &AsyncTsvWriter, text_buf: &mut String) -> Result<(), String> {
    if text_buf.is_empty() {
        return Ok(());
    }
    writer.send_text(text_buf)
}

#[pyclass]
pub struct GwasAssocTsvWriter {
    sink: AssocTsvSink,
    model_key: String,
}

#[pymethods]
impl GwasAssocTsvWriter {
    #[new]
    #[pyo3(signature = (path, genetic_model="add"))]
    fn new(path: String, genetic_model: &str) -> PyResult<Self> {
        let model_key = genetic_model.trim().to_ascii_lowercase();
        if model_key != "add" {
            return Err(PyValueError::new_err(
                "genetic_model must be 'add'; non-additive genotype coding is unsupported",
            ));
        }
        Ok(Self {
            sink: AssocTsvSink::with_config(path, 8 * 1024 * 1024, 16),
            model_key,
        })
    }

    fn write_chunk(
        &mut self,
        sites: Vec<PySiteInfo>,
        snp: Vec<String>,
        maf: PyReadonlyArray1<'_, f32>,
        miss: PyReadonlyArray1<'_, f32>,
        results: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<usize> {
        if sites.is_empty() {
            return Ok(0);
        }
        if snp.len() != sites.len() {
            return Err(PyValueError::new_err(format!(
                "snp length mismatch: snp={}, sites={}",
                snp.len(),
                sites.len()
            )));
        }

        let maf_arr = maf.as_slice()?;
        if maf_arr.len() != sites.len() {
            return Err(PyValueError::new_err(format!(
                "maf length mismatch: maf={}, sites={}",
                maf_arr.len(),
                sites.len()
            )));
        }
        let miss_arr = miss.as_slice()?;
        if miss_arr.len() != sites.len() {
            return Err(PyValueError::new_err(format!(
                "miss length mismatch: miss={}, sites={}",
                miss_arr.len(),
                sites.len()
            )));
        }

        let res = results.as_array();
        let shape = res.shape();
        if shape.len() != 2 {
            return Err(PyValueError::new_err("results must be 2D"));
        }
        if shape[0] != sites.len() {
            return Err(PyValueError::new_err(format!(
                "results row mismatch: results={}, sites={}",
                shape[0],
                sites.len()
            )));
        }
        if shape[1] < 3 {
            return Err(PyValueError::new_err(format!(
                "results must have at least 3 columns, got {}",
                shape[1]
            )));
        }

        let schema = self
            .sink
            .ensure_result_cols(shape[1])
            .map_err(PyValueError::new_err)?;
        let text_buf = self.sink.text_buf_mut();
        for i in 0..sites.len() {
            let row = res.row(i);
            let row_vec = row.as_slice().ok_or_else(|| {
                PyValueError::new_err("results must be row-major contiguous for write_chunk")
            })?;
            append_assoc_row_text(
                text_buf,
                schema,
                &self.model_key,
                &sites[i],
                &snp[i],
                maf_arr[i],
                miss_arr[i],
                row_vec,
            );
        }
        self.sink.add_rows(sites.len());
        self.sink.maybe_flush_text().map_err(PyIOError::new_err)?;
        Ok(sites.len())
    }

    fn append_text(&mut self, text: String, has_plrt: bool, rows: usize) -> PyResult<()> {
        let result_cols = if has_plrt { 4usize } else { 3usize };
        self.sink
            .append_text(text, result_cols, rows)
            .map_err(PyIOError::new_err)
    }

    fn send_block(&mut self, data: Vec<u8>) -> PyResult<()> {
        self.sink.send_block(data).map_err(PyIOError::new_err)
    }

    fn flush(&mut self) -> PyResult<()> {
        self.sink.flush_text().map_err(PyIOError::new_err)
    }

    fn close(&mut self) -> PyResult<()> {
        self.sink.finish().map_err(PyIOError::new_err)
    }

    #[getter]
    fn rows_written(&self) -> usize {
        self.sink.rows_written()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn format_one_row(miss: AssocMissBlock<'_>) -> String {
        let chrom = vec!["1".to_string()];
        let pos = [100_i64];
        let snp = vec!["rs1".to_string()];
        let allele0 = vec!["A".to_string()];
        let allele1 = vec!["G".to_string()];
        let maf = [0.25_f32];
        let results = [0.5_f64, 0.25_f64, 0.0455_f64];
        let mut text = String::new();
        append_assoc_block_from_arrays(
            &mut text,
            AssocResultLayout::ResultCols {
                schema: AssocResultCols::Basic3,
                row_stride: 3,
            },
            "lm",
            AssocArraysBlock {
                chrom: &chrom,
                pos: &pos,
                snp: &snp,
                allele0: &allele0,
                allele1: &allele1,
                maf: &maf,
                miss,
            },
            &results,
        )
        .unwrap();
        text
    }

    #[test]
    fn missing_count_is_written_as_rate() {
        let missing_count = [1_usize];
        let missing_count_i64 = [1_i64];
        let miss_rate = [0.0125_f32];
        let count_row = format_one_row(AssocMissBlock::CountUsize {
            values: &missing_count,
            n_samples: 80,
        });
        let count_i64_row = format_one_row(AssocMissBlock::CountI64 {
            values: &missing_count_i64,
            n_samples: 80,
        });
        let rate_row = format_one_row(AssocMissBlock::Rate(&miss_rate));

        assert_eq!(count_row.split('\t').nth(6), Some("0.0125"));
        assert_eq!(count_i64_row.split('\t').nth(6), Some("0.0125"));
        assert_eq!(rate_row.split('\t').nth(6), Some("0.0125"));

        let legacy_rate = [3.0_f32 / 160.0];
        let fvlmm_row = format_one_row(AssocMissBlock::CountUsizeF32 {
            values: &[3],
            n_samples: 160,
        });
        assert_eq!(
            fvlmm_row,
            format_one_row(AssocMissBlock::Rate(&legacy_rate))
        );
        assert_eq!(fvlmm_row.split('\t').nth(6), Some("0.0188"));
    }

    #[test]
    fn lmm2_columns_use_canonical_precision() {
        let chrom = vec!["1".to_string()];
        let pos = [100_i64];
        let snp = vec!["rs1".to_string()];
        let allele0 = vec!["A".to_string()];
        let allele1 = vec!["G".to_string()];
        let maf = [0.25_f32];
        let miss = [0.0125_f32];
        let results = [1.23456_f64, 0.012345_f64, 1e-20, 0.123456, 1.234567, 1e-30];
        let mut text = String::new();
        append_assoc_block_from_arrays(
            &mut text,
            AssocResultLayout::ResultCols {
                schema: AssocResultCols::Lmm2_6,
                row_stride: 6,
            },
            "lmm2",
            AssocArraysBlock {
                chrom: &chrom,
                pos: &pos,
                snp: &snp,
                allele0: &allele0,
                allele1: &allele1,
                maf: &maf,
                miss: AssocMissBlock::Rate(&miss),
            },
            &results,
        )
        .unwrap();

        let fields: Vec<_> = text.trim_end().split('\t').collect();
        assert_eq!(fields[5], "0.2500");
        assert_eq!(fields[6], "0.0125");
        assert_eq!(fields[7], "1.2346");
        assert_eq!(fields[8], "0.0123");
        assert_eq!(
            fields[9],
            format!("{:.4e}", (results[0] / results[1]).powi(2))
        );
        assert_eq!(fields[10], "1.0000e-20");
        assert_eq!(fields[11], "1.234560e-1");
        assert_eq!(fields[12], "1.234567e0");
        assert_eq!(fields[13], "1.0000e-30");
    }

    #[test]
    fn fast_formatters_match_std_fmt_byte_for_byte() {
        let ints = [
            i64::MIN,
            -10_000_000_000,
            -100,
            -10,
            -1,
            0,
            1,
            9,
            10,
            99,
            100,
            123_456_789,
            i64::MAX,
        ];
        for v in ints {
            let mut s = String::new();
            push_i64(&mut s, v);
            assert_eq!(s, format!("{v}"), "push_i64 mismatch for {v}");
        }

        let floats = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.00004,
            0.00005,
            0.00006,
            0.00015,
            0.00025,
            -0.00001,
            0.12345,
            0.99999,
            9.99995,
            9.99999,
            12345.6789,
            -987654.32109,
            1e-305,
            f64::MIN_POSITIVE,
            1e-20,
            1.23456e-8,
            9.99996e-8,
            999_999_999_999.0001,
            -999_999_999_999.0001,
            1e12,
            1e15,
            1e305,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for v in floats {
            let mut s_fix = String::new();
            push_fixed_4(&mut s_fix, v);
            assert_eq!(s_fix, format!("{v:.4}"), "push_fixed_4 mismatch for {v}");

            let mut s_sci = String::new();
            push_sci_4(&mut s_sci, v);
            assert_eq!(s_sci, format!("{v:.4e}"), "push_sci_4 mismatch for {v}");
        }

        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for i in 0..2000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            let exp = ((i % 41) as i32) - 20;
            let sign = if (state & 1) == 0 { 1.0 } else { -1.0 };
            let v = sign * (0.1 + 9.9 * u) * 10.0_f64.powi(exp);

            let mut s_fix = String::new();
            push_fixed_4(&mut s_fix, v);
            assert_eq!(
                s_fix,
                format!("{v:.4}"),
                "push_fixed_4 sweep mismatch for {v}"
            );

            let mut s_sci = String::new();
            push_sci_4(&mut s_sci, v);
            assert_eq!(
                s_sci,
                format!("{v:.4e}"),
                "push_sci_4 sweep mismatch for {v}"
            );
        }
    }
}
