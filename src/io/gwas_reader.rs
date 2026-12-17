use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use flate2::read::MultiGzDecoder;
use numpy::PyArray1;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rayon::prelude::*;

const STREAM_BUF_BYTES: usize = 4 * 1024 * 1024;
const PARSE_BLOCK_BYTES: usize = 16 * 1024 * 1024;
const PARALLEL_MIN_BLOCK_BYTES: usize = 1024 * 1024;
const MAX_PARSE_THREADS: usize = 8;
const MAX_PREALLOC_ROWS: usize = 16_000_000;

/// Dictionary-encoded string column with a last-seen fast path.
/// For sorted GWAS chromosome columns, >99.99% of rows hit the 1-entry cache
/// without touching the HashMap or allocating any heap memory.
struct DictColumn {
    codes: Vec<i32>,
    categories: Vec<String>,
    lookup: HashMap<Vec<u8>, i32>,
    last_bytes: Vec<u8>,
    last_code: i32,
    has_last: bool,
    treat_na_as_missing: bool,
}

impl DictColumn {
    fn with_capacity(cap: usize, treat_na_as_missing: bool) -> Self {
        Self {
            codes: Vec::with_capacity(cap),
            categories: Vec::new(),
            lookup: HashMap::new(),
            last_bytes: Vec::new(),
            last_code: -1,
            has_last: false,
            treat_na_as_missing,
        }
    }

    #[inline]
    fn intern_bytes(&mut self, raw: &[u8]) -> i32 {
        if self.has_last && self.last_bytes.as_slice() == raw {
            return self.last_code;
        }
        let code = if let Some(&existing) = self.lookup.get(raw) {
            existing
        } else {
            let new_code = self.categories.len() as i32;
            let text = String::from_utf8_lossy(raw).into_owned();
            self.categories.push(text);
            self.lookup.insert(raw.to_vec(), new_code);
            new_code
        };
        self.last_bytes.clear();
        self.last_bytes.extend_from_slice(raw);
        self.last_code = code;
        self.has_last = true;
        code
    }

    #[inline]
    fn push_bytes(&mut self, raw: &[u8]) {
        if raw.is_empty() || (self.treat_na_as_missing && is_missing_token(raw)) {
            self.codes.push(-1);
            return;
        }
        let code = self.intern_bytes(raw);
        self.codes.push(code);
    }

    fn merge_from(&mut self, other: DictColumn) {
        if other.codes.is_empty() {
            return;
        }
        let mut remap = Vec::with_capacity(other.categories.len());
        for cat in &other.categories {
            remap.push(self.intern_bytes(cat.as_bytes()));
        }
        self.codes.reserve(other.codes.len());
        for code in other.codes {
            if code < 0 {
                self.codes.push(-1);
            } else {
                self.codes.push(remap[code as usize]);
            }
        }
    }
}

enum PosStorage {
    Int(Vec<i64>),
    Float(Vec<f64>),
}

impl PosStorage {
    fn with_capacity(cap: usize) -> Self {
        Self::Int(Vec::with_capacity(cap))
    }

    #[inline]
    fn push_int(&mut self, value: i64) {
        match self {
            Self::Int(vec) => vec.push(value),
            Self::Float(vec) => vec.push(value as f64),
        }
    }

    #[inline]
    fn push_float(&mut self, value: f64) {
        match self {
            Self::Int(vec) => {
                let mut promoted = Vec::with_capacity(vec.len().saturating_add(1));
                for &v in vec.iter() {
                    promoted.push(v as f64);
                }
                promoted.push(value);
                *self = Self::Float(promoted);
            }
            Self::Float(vec) => vec.push(value),
        }
    }

    fn merge_from(&mut self, other: PosStorage) {
        match (self, other) {
            (Self::Int(dst), Self::Int(src)) => dst.extend_from_slice(&src),
            (Self::Float(dst), Self::Float(src)) => dst.extend_from_slice(&src),
            (Self::Float(dst), Self::Int(src)) => {
                dst.reserve(src.len());
                for v in src {
                    dst.push(v as f64);
                }
            }
            (slot @ Self::Int(_), Self::Float(src)) => {
                let mut promoted = if let Self::Int(dst) = slot {
                    let mut p = Vec::with_capacity(dst.len().saturating_add(src.len()));
                    for &v in dst.iter() {
                        p.push(v as f64);
                    }
                    p
                } else {
                    unreachable!()
                };
                promoted.extend_from_slice(&src);
                *slot = Self::Float(promoted);
            }
        }
    }
}

#[inline]
fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first == b' ' || first == b'\t' || first == b'\r' {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last == b' ' || last == b'\t' || last == b'\r' {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[inline]
fn is_missing_token(s: &[u8]) -> bool {
    matches!(
        s,
        b"" | b"NA" | b"na" | b"NaN" | b"nan" | b"NAN" | b"null" | b"NULL" | b"None" | b"."
    )
}

#[inline]
fn parse_ascii_i64(s: &[u8]) -> Option<i64> {
    if s.is_empty() {
        return None;
    }
    let (neg, digits) = match s[0] {
        b'+' => (false, &s[1..]),
        b'-' => (true, &s[1..]),
        _ => (false, s),
    };
    if digits.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    for &b in digits {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    if neg {
        if acc == (i64::MAX as u64) + 1 {
            Some(i64::MIN)
        } else if acc <= i64::MAX as u64 {
            Some(-(acc as i64))
        } else {
            None
        }
    } else if acc <= i64::MAX as u64 {
        Some(acc as i64)
    } else {
        None
    }
}

#[inline]
fn parse_ascii_f64(s: &[u8]) -> f64 {
    if s.is_empty() || is_missing_token(s) {
        return f64::NAN;
    }
    match std::str::from_utf8(s) {
        Ok(text) => text.parse::<f64>().unwrap_or(f64::NAN),
        Err(_) => f64::NAN,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompressionKind {
    Plain,
    Gzip,
    Zstd,
}

fn open_gwas_stream(path: &Path) -> Result<(Box<dyn BufRead + Send>, usize), std::io::Error> {
    let file = File::open(path)?;
    crate::gload::hint_file_sequential(&file);
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut buffered = BufReader::with_capacity(STREAM_BUF_BYTES, file);
    let kind = {
        let peek = buffered.fill_buf()?;
        if peek.len() >= 2 && peek[0] == 0x1f && peek[1] == 0x8b {
            CompressionKind::Gzip
        } else if peek.len() >= 4 && peek[..4] == [0x28, 0xb5, 0x2f, 0xfd] {
            CompressionKind::Zstd
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if ext.eq_ignore_ascii_case("gz") || ext.eq_ignore_ascii_case("bgz") {
                CompressionKind::Gzip
            } else if ext.eq_ignore_ascii_case("zst") || ext.eq_ignore_ascii_case("zstd") {
                CompressionKind::Zstd
            } else {
                CompressionKind::Plain
            }
        } else {
            CompressionKind::Plain
        }
    };
    let est_rows = match kind {
        CompressionKind::Plain => ((file_len / 64) as usize).min(MAX_PREALLOC_ROWS),
        CompressionKind::Gzip | CompressionKind::Zstd => {
            ((file_len / 16) as usize).min(MAX_PREALLOC_ROWS)
        }
    };
    let reader: Box<dyn BufRead + Send> = match kind {
        CompressionKind::Plain => Box::new(buffered),
        CompressionKind::Gzip => Box::new(BufReader::with_capacity(
            STREAM_BUF_BYTES,
            MultiGzDecoder::new(buffered),
        )),
        CompressionKind::Zstd => {
            let decoder = zstd::stream::read::Decoder::new(buffered)?;
            Box::new(BufReader::with_capacity(STREAM_BUF_BYTES, decoder))
        }
    };
    Ok((reader, est_rows))
}

#[derive(Clone, Copy)]
enum ExtraColType {
    Float,
    Cat,
    Str,
}

struct ExtraColPlan {
    name: String,
    col_idx: usize,
    kind: ExtraColType,
}

enum ExtraColKind {
    Float(Vec<f64>),
    Cat(DictColumn),
    Str(Vec<String>),
}

struct ExtraColSpec {
    name: String,
    storage: ExtraColKind,
}

struct ParsePlan {
    chr_idx: usize,
    pos_idx: usize,
    p_idx: usize,
    max_col_idx: usize,
    extra_plans: Vec<ExtraColPlan>,
    filter_valid_p: bool,
    pvalue_is_log10: bool,
    capture_sig_threshold: Option<f64>,
}

struct ChunkOut {
    chr_dict: DictColumn,
    pos: PosStorage,
    p: Vec<f64>,
    extra: Vec<ExtraColKind>,
    sig_lines: Vec<String>,
}

fn parse_lines_slice(block: &[u8], plan: &ParsePlan) -> ChunkOut {
    let est = (block.len() / 64).max(16);
    let mut chr_dict = DictColumn::with_capacity(est, false);
    let mut pos_storage = PosStorage::with_capacity(est);
    let mut p_vec: Vec<f64> = Vec::with_capacity(est);
    let mut sig_lines: Vec<String> = Vec::new();
    let mut extra: Vec<ExtraColKind> = plan
        .extra_plans
        .iter()
        .map(|p| match p.kind {
            ExtraColType::Float => ExtraColKind::Float(Vec::with_capacity(est)),
            ExtraColType::Cat => ExtraColKind::Cat(DictColumn::with_capacity(est, true)),
            ExtraColType::Str => ExtraColKind::Str(Vec::with_capacity(est)),
        })
        .collect();

    let max_col_idx = plan.max_col_idx;
    let mut field_spans: Vec<(usize, usize)> = vec![(0, 0); max_col_idx + 1];

    for raw_line in block.split(|&b| b == b'\n') {
        let line = match raw_line.last() {
            Some(b'\r') => &raw_line[..raw_line.len() - 1],
            _ => raw_line,
        };
        if line.is_empty() {
            continue;
        }

        // Split tab-delimited fields up to max_col_idx only.
        let mut col = 0usize;
        let mut start = 0usize;
        let len = line.len();
        let mut i = 0usize;
        while i < len {
            if line[i] == b'\t' {
                field_spans[col] = (start, i);
                col += 1;
                if col > max_col_idx {
                    break;
                }
                start = i + 1;
            }
            i += 1;
        }
        if col <= max_col_idx {
            field_spans[col] = (start, len);
            col += 1;
            while col <= max_col_idx {
                field_spans[col] = (len, len);
                col += 1;
            }
        }

        let (p_s, p_e) = field_spans[plan.p_idx];
        let p_raw = trim_ascii_bytes(&line[p_s..p_e]);
        let p_val = parse_ascii_f64(p_raw);

        if plan.filter_valid_p {
            let p_ok = p_val.is_finite()
                && if plan.pvalue_is_log10 {
                    p_val >= 0.0
                } else {
                    p_val > 0.0
                };
            if !p_ok {
                continue;
            }
            let (pos_s, pos_e) = field_spans[plan.pos_idx];
            let pos_raw = trim_ascii_bytes(&line[pos_s..pos_e]);
            let pos_i64 = if let Some(v) = parse_ascii_i64(pos_raw) {
                v
            } else {
                let f = parse_ascii_f64(pos_raw);
                if !f.is_finite() {
                    continue;
                }
                f as i64
            };
            let (chr_s, chr_e) = field_spans[plan.chr_idx];
            let chr_raw = trim_ascii_bytes(&line[chr_s..chr_e]);
            chr_dict.push_bytes(chr_raw);
            pos_storage.push_int(pos_i64);
            p_vec.push(p_val);
        } else {
            let (chr_s, chr_e) = field_spans[plan.chr_idx];
            let chr_raw = trim_ascii_bytes(&line[chr_s..chr_e]);
            chr_dict.push_bytes(chr_raw);

            let (pos_s, pos_e) = field_spans[plan.pos_idx];
            let pos_raw = trim_ascii_bytes(&line[pos_s..pos_e]);
            if let Some(v) = parse_ascii_i64(pos_raw) {
                pos_storage.push_int(v);
            } else {
                pos_storage.push_float(parse_ascii_f64(pos_raw));
            }
            p_vec.push(p_val);
        }

        if let Some(sig_thr) = plan.capture_sig_threshold {
            let is_sig = p_val.is_finite()
                && if plan.pvalue_is_log10 {
                    p_val >= sig_thr
                } else {
                    p_val > 0.0 && p_val <= sig_thr
                };
            if is_sig {
                sig_lines.push(String::from_utf8_lossy(line).into_owned());
            }
        }

        for (spec_plan, storage) in plan.extra_plans.iter().zip(extra.iter_mut()) {
            let (s, e) = field_spans[spec_plan.col_idx];
            let raw = trim_ascii_bytes(&line[s..e]);
            match storage {
                ExtraColKind::Float(vec) => vec.push(parse_ascii_f64(raw)),
                ExtraColKind::Cat(dict) => dict.push_bytes(raw),
                ExtraColKind::Str(vec) => {
                    if raw.is_empty() {
                        vec.push(String::new());
                    } else {
                        vec.push(String::from_utf8_lossy(raw).into_owned());
                    }
                }
            }
        }
    }

    ChunkOut {
        chr_dict,
        pos: pos_storage,
        p: p_vec,
        extra,
        sig_lines,
    }
}

fn split_newline_chunks<'a>(block: &'a [u8], n_chunks: usize) -> Vec<&'a [u8]> {
    if n_chunks <= 1 || block.is_empty() {
        return vec![block];
    }
    let total = block.len();
    let step = (total + n_chunks - 1) / n_chunks;
    let mut slices = Vec::with_capacity(n_chunks);
    let mut start = 0usize;
    while start < total {
        let target = (start + step).min(total);
        if target >= total {
            slices.push(&block[start..total]);
            break;
        }
        if let Some(rel_nl) = block[target..].iter().position(|&b| b == b'\n') {
            let end = target + rel_nl + 1;
            slices.push(&block[start..end]);
            start = end;
        } else {
            slices.push(&block[start..total]);
            break;
        }
    }
    slices
}

fn read_newline_aligned_block(
    reader: &mut dyn BufRead,
    buf: &mut Vec<u8>,
    target_bytes: usize,
) -> Result<usize, std::io::Error> {
    buf.clear();
    let mut taken = 0usize;
    while taken < target_bytes {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            break;
        }
        let want = (target_bytes - taken).min(avail.len());
        buf.extend_from_slice(&avail[..want]);
        reader.consume(want);
        taken += want;
    }
    if taken > 0 && buf.last() != Some(&b'\n') {
        let tail = reader.read_until(b'\n', buf)?;
        taken += tail;
    }
    Ok(taken)
}

struct GwasTableData {
    header_line: String,
    header_cols: Vec<String>,
    resolved_p_col: String,
    n_rows: usize,
    chr_codes: Vec<i32>,
    chr_categories: Vec<String>,
    pos: PosStorage,
    p: Vec<f64>,
    extra_cols: Vec<ExtraColSpec>,
    sig_lines: Vec<String>,
}

enum ReadError {
    Io(String),
    Value(String),
}

fn format_available_cols(header_cols: &[String]) -> String {
    let shown: Vec<&str> = header_cols.iter().take(20).map(|s| s.as_str()).collect();
    let base = shown.join(", ");
    if header_cols.len() > 20 {
        format!("{base} ... (+{} more)", header_cols.len() - 20)
    } else {
        base
    }
}

fn read_gwas_tsv_core(
    path: &Path,
    chr_col: &str,
    pos_col: &str,
    p_col_candidates: &[String],
    extra_float_cols: &[String],
    extra_cat_cols: &[String],
    extra_str_cols: &[String],
    filter_valid_p: bool,
    pvalue_is_log10: bool,
    capture_sig_threshold: Option<f64>,
) -> Result<GwasTableData, ReadError> {
    let (mut reader, est_rows) = open_gwas_stream(path).map_err(|e| ReadError::Io(e.to_string()))?;

    let mut line_buf: Vec<u8> = Vec::with_capacity(4096);
    let mut header_line = String::new();
    let mut header_cols: Vec<String> = Vec::new();
    loop {
        line_buf.clear();
        let n = reader
            .read_until(b'\n', &mut line_buf)
            .map_err(|e| ReadError::Io(e.to_string()))?;
        if n == 0 {
            break;
        }
        while matches!(line_buf.last(), Some(b'\n' | b'\r')) {
            line_buf.pop();
        }
        if line_buf.is_empty() {
            continue;
        }
        let header_slice = if line_buf.starts_with(&[0xEF, 0xBB, 0xBF]) {
            &line_buf[3..]
        } else {
            &line_buf[..]
        };
        header_line = String::from_utf8_lossy(header_slice).into_owned();
        header_cols = header_slice
            .split(|&b| b == b'\t')
            .map(|col| String::from_utf8_lossy(col).into_owned())
            .collect();
        break;
    }

    if header_cols.is_empty() {
        return Err(ReadError::Value(format!(
            "Input GWAS table '{}' is empty or has no header.",
            path.display()
        )));
    }

    let mut col_index: HashMap<&str, usize> = HashMap::with_capacity(header_cols.len());
    for (idx, name) in header_cols.iter().enumerate() {
        col_index.entry(name.as_str()).or_insert(idx);
    }

    let chr_idx = *col_index.get(chr_col).ok_or_else(|| {
        ReadError::Value(format!(
            "Chromosome column '{}' was not found in the input table. Available columns: {}",
            chr_col,
            format_available_cols(&header_cols)
        ))
    })?;
    let pos_idx = *col_index.get(pos_col).ok_or_else(|| {
        ReadError::Value(format!(
            "Position column '{}' was not found in the input table. Available columns: {}",
            pos_col,
            format_available_cols(&header_cols)
        ))
    })?;

    let mut resolved_p_col: Option<(String, usize)> = None;
    for cand in p_col_candidates {
        let trimmed = cand.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(&idx) = col_index.get(trimmed) {
            resolved_p_col = Some((trimmed.to_string(), idx));
            break;
        }
    }
    let (resolved_p_name, p_idx) = resolved_p_col.ok_or_else(|| {
        let requested = p_col_candidates
            .first()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("NA");
        ReadError::Value(format!(
            "P-value column '{}' was not found in the input table. Available columns: {}",
            requested,
            format_available_cols(&header_cols)
        ))
    })?;

    let mut seen_extra: HashSet<&str> = HashSet::new();
    seen_extra.insert(chr_col);
    seen_extra.insert(pos_col);
    seen_extra.insert(resolved_p_name.as_str());

    let mut extra_plans: Vec<ExtraColPlan> = Vec::new();
    for name in extra_float_cols {
        if let Some(&idx) = col_index.get(name.as_str()) {
            if seen_extra.insert(name.as_str()) {
                extra_plans.push(ExtraColPlan {
                    name: name.clone(),
                    col_idx: idx,
                    kind: ExtraColType::Float,
                });
            }
        }
    }
    for name in extra_cat_cols {
        if let Some(&idx) = col_index.get(name.as_str()) {
            if seen_extra.insert(name.as_str()) {
                extra_plans.push(ExtraColPlan {
                    name: name.clone(),
                    col_idx: idx,
                    kind: ExtraColType::Cat,
                });
            }
        }
    }
    for name in extra_str_cols {
        if let Some(&idx) = col_index.get(name.as_str()) {
            if seen_extra.insert(name.as_str()) {
                extra_plans.push(ExtraColPlan {
                    name: name.clone(),
                    col_idx: idx,
                    kind: ExtraColType::Str,
                });
            }
        }
    }

    let mut max_col_idx = chr_idx.max(pos_idx).max(p_idx);
    for spec in &extra_plans {
        max_col_idx = max_col_idx.max(spec.col_idx);
    }

    let plan = ParsePlan {
        chr_idx,
        pos_idx,
        p_idx,
        max_col_idx,
        extra_plans,
        filter_valid_p,
        pvalue_is_log10,
        capture_sig_threshold,
    };

    let mut chr_dict = DictColumn::with_capacity(est_rows, false);
    let mut pos_storage = PosStorage::with_capacity(est_rows);
    let mut p_vec: Vec<f64> = Vec::with_capacity(est_rows);
    let mut sig_lines: Vec<String> = Vec::new();
    let mut extra_cols: Vec<ExtraColSpec> = plan
        .extra_plans
        .iter()
        .map(|p| ExtraColSpec {
            name: p.name.clone(),
            storage: match p.kind {
                ExtraColType::Float => ExtraColKind::Float(Vec::with_capacity(est_rows)),
                ExtraColType::Cat => ExtraColKind::Cat(DictColumn::with_capacity(est_rows, true)),
                ExtraColType::Str => ExtraColKind::Str(Vec::with_capacity(est_rows)),
            },
        })
        .collect();

    let n_threads = rayon::current_num_threads().clamp(1, MAX_PARSE_THREADS);
    let mut block_buf: Vec<u8> = Vec::with_capacity(PARSE_BLOCK_BYTES + 4096);

    loop {
        let n_read = read_newline_aligned_block(reader.as_mut(), &mut block_buf, PARSE_BLOCK_BYTES)
            .map_err(|e| ReadError::Io(e.to_string()))?;
        if n_read == 0 {
            break;
        }

        let chunks: Vec<ChunkOut> =
            if block_buf.len() >= PARALLEL_MIN_BLOCK_BYTES && n_threads > 1 {
                let slices = split_newline_chunks(&block_buf, n_threads);
                slices
                    .par_iter()
                    .map(|slice| parse_lines_slice(slice, &plan))
                    .collect()
            } else {
                vec![parse_lines_slice(&block_buf, &plan)]
            };

        for chunk in chunks {
            chr_dict.merge_from(chunk.chr_dict);
            pos_storage.merge_from(chunk.pos);
            p_vec.extend_from_slice(&chunk.p);
            if !chunk.sig_lines.is_empty() {
                sig_lines.extend(chunk.sig_lines);
            }
            for (dst_spec, src_kind) in extra_cols.iter_mut().zip(chunk.extra.into_iter()) {
                match (&mut dst_spec.storage, src_kind) {
                    (ExtraColKind::Float(dst), ExtraColKind::Float(src)) => {
                        dst.extend_from_slice(&src)
                    }
                    (ExtraColKind::Cat(dst), ExtraColKind::Cat(src)) => dst.merge_from(src),
                    (ExtraColKind::Str(dst), ExtraColKind::Str(src)) => dst.extend(src),
                    _ => unreachable!(),
                }
            }
        }
    }

    let n_rows = p_vec.len();
    Ok(GwasTableData {
        header_line,
        header_cols,
        resolved_p_col: resolved_p_name,
        n_rows,
        chr_codes: chr_dict.codes,
        chr_categories: chr_dict.categories,
        pos: pos_storage,
        p: p_vec,
        extra_cols,
        sig_lines,
    })
}

/// Stream-read a tab-delimited GWAS table (plain text, `.gz`/`.bgz`, or `.zst`)
/// in Rust with 4 MiB buffered I/O and Rayon multi-core chunk parsing, returning
/// zero-copy NumPy arrays and dictionary-encoded chromosome/categorical columns.
#[pyfunction]
#[pyo3(signature = (
    path,
    chr_col,
    pos_col,
    p_col_candidates,
    extra_float_cols = None,
    extra_cat_cols = None,
    extra_str_cols = None,
    filter_valid_p = false,
    pvalue_is_log10 = false,
    capture_sig_threshold = None
))]
pub fn read_gwas_tsv_rust<'py>(
    py: Python<'py>,
    path: &str,
    chr_col: &str,
    pos_col: &str,
    p_col_candidates: Vec<String>,
    extra_float_cols: Option<Vec<String>>,
    extra_cat_cols: Option<Vec<String>>,
    extra_str_cols: Option<Vec<String>>,
    filter_valid_p: bool,
    pvalue_is_log10: bool,
    capture_sig_threshold: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let path_owned = path.to_string();
    let chr_owned = chr_col.to_string();
    let pos_owned = pos_col.to_string();
    let ef = extra_float_cols.unwrap_or_default();
    let ec = extra_cat_cols.unwrap_or_default();
    let es = extra_str_cols.unwrap_or_default();

    let data = py
        .detach(move || {
            read_gwas_tsv_core(
                Path::new(&path_owned),
                &chr_owned,
                &pos_owned,
                &p_col_candidates,
                &ef,
                &ec,
                &es,
                filter_valid_p,
                pvalue_is_log10,
                capture_sig_threshold,
            )
        })
        .map_err(|err| match err {
            ReadError::Io(msg) => PyIOError::new_err(msg),
            ReadError::Value(msg) => PyValueError::new_err(msg),
        })?;

    let out = PyDict::new(py);
    out.set_item("header_line", data.header_line)?;
    out.set_item("header_cols", data.header_cols)?;
    out.set_item("resolved_p_col", data.resolved_p_col)?;
    out.set_item("n_rows", data.n_rows)?;
    out.set_item("sig_lines", data.sig_lines)?;
    out.set_item("chr_codes", PyArray1::from_vec(py, data.chr_codes))?;
    out.set_item("chr_categories", data.chr_categories)?;
    match data.pos {
        PosStorage::Int(vec) => out.set_item("pos", PyArray1::from_vec(py, vec))?,
        PosStorage::Float(vec) => out.set_item("pos", PyArray1::from_vec(py, vec))?,
    }
    out.set_item("p", PyArray1::from_vec(py, data.p))?;

    let extra_float_dict = PyDict::new(py);
    let extra_cat_dict = PyDict::new(py);
    let extra_str_dict = PyDict::new(py);
    for spec in data.extra_cols {
        match spec.storage {
            ExtraColKind::Float(vec) => {
                extra_float_dict.set_item(spec.name, PyArray1::from_vec(py, vec))?;
            }
            ExtraColKind::Cat(dict) => {
                let tup = PyTuple::new(
                    py,
                    [
                        PyArray1::from_vec(py, dict.codes).into_any(),
                        dict.categories.into_pyobject(py)?.into_any(),
                    ],
                )?;
                extra_cat_dict.set_item(spec.name, tup)?;
            }
            ExtraColKind::Str(vec) => {
                extra_str_dict.set_item(spec.name, vec)?;
            }
        }
    }
    out.set_item("extra_float", extra_float_dict)?;
    out.set_item("extra_cat", extra_cat_dict)?;
    out.set_item("extra_str", extra_str_dict)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_path(suffix: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "jx_gwas_reader_test_{}_{}_{}",
            std::process::id(),
            nanos,
            suffix
        ))
    }

    #[test]
    fn parses_plain_and_gz_gwas_tables_with_extra_cols() {
        let content = "\u{feff}chrom\tpos\tsnp\tpwald\tpadj\trow_role\n\
                       chr1\t100\trs1\t1e-8\t0.01\tsingleton\n\
                       chr1\t200\trs2\t0.25\tNA\tcombo\n\
                       chr2\t300\trs3\t0.0\t0.5\t\n\
                       chr2\tNA\trs4\t0.05\t0.04\tsingleton\n";
        let plain = tmp_path("plain.tsv");
        std::fs::write(&plain, content).unwrap();

        let gz = tmp_path("compressed.tsv.gz");
        {
            let f = File::create(&gz).unwrap();
            let mut enc = GzEncoder::new(f, Compression::default());
            enc.write_all(content.as_bytes()).unwrap();
            enc.finish().unwrap();
        }

        for path in [&plain, &gz] {
            let data = read_gwas_tsv_core(
                path,
                "chrom",
                "pos",
                &["missing_p".to_string(), "pwald".to_string()],
                &["padj".to_string()],
                &["row_role".to_string()],
                &["snp".to_string()],
                false,
                false,
                Some(1e-6),
            )
            .ok()
            .expect("should parse");
            assert_eq!(data.resolved_p_col, "pwald");
            assert_eq!(data.n_rows, 4);
            assert_eq!(data.sig_lines.len(), 1);
            assert!(data.sig_lines[0].starts_with("chr1\t100\trs1"));
            assert_eq!(data.chr_categories, vec!["chr1", "chr2"]);
            assert_eq!(data.chr_codes, vec![0, 0, 1, 1]);
            match &data.pos {
                PosStorage::Float(v) => {
                    assert_eq!(v[0], 100.0);
                    assert_eq!(v[2], 300.0);
                    assert!(v[3].is_nan());
                }
                PosStorage::Int(_) => panic!("expected Float promotion due to NA pos"),
            }
            assert!((data.p[0] - 1e-8).abs() < 1e-18);
            assert_eq!(data.p[2], 0.0);

            let filtered = read_gwas_tsv_core(
                path,
                "chrom",
                "pos",
                &["pwald".to_string()],
                &[],
                &[],
                &[],
                true,
                false,
                None,
            )
            .ok()
            .expect("should parse filtered");
            assert_eq!(filtered.n_rows, 2);
            assert_eq!(filtered.chr_categories, vec!["chr1"]);
            assert_eq!(filtered.chr_codes, vec![0, 0]);
            match &filtered.pos {
                PosStorage::Int(v) => assert_eq!(v, &vec![100, 200]),
                PosStorage::Float(_) => panic!("expected Int pos when filtered"),
            }
        }

        let _ = std::fs::remove_file(&plain);
        let _ = std::fs::remove_file(&gz);
    }

    #[test]
    fn parses_log10_pvalue_filter_and_zstd() {
        let content = "chrom\tpos\tlogp\n1\t10\t0.0\n1\t20\t-1.5\n2\t30\t7.3\n";
        let zst_path = tmp_path("table.tsv.zst");
        {
            let f = File::create(&zst_path).unwrap();
            let mut enc = zstd::stream::write::Encoder::new(f, 1).unwrap();
            enc.write_all(content.as_bytes()).unwrap();
            enc.finish().unwrap();
        }
        let filtered = read_gwas_tsv_core(
            &zst_path,
            "chrom",
            "pos",
            &["logp".to_string()],
            &[],
            &[],
            &[],
            true,
            true,
            Some(5.0),
        )
        .ok()
        .expect("should parse zst");
        assert_eq!(filtered.n_rows, 2);
        assert_eq!(filtered.chr_categories, vec!["1", "2"]);
        assert_eq!(filtered.p, vec![0.0, 7.3]);
        assert_eq!(filtered.sig_lines.len(), 1);
        let _ = std::fs::remove_file(&zst_path);
    }

    #[test]
    fn parallel_chunk_merge_preserves_order_and_categories() {
        // Generate > 1.2 MiB so PARALLEL_MIN_BLOCK_BYTES triggers multi-chunk Rayon parsing.
        let path = tmp_path("parallel.tsv");
        {
            let f = File::create(&path).unwrap();
            let mut w = std::io::BufWriter::new(f);
            writeln!(w, "chrom\tpos\tpwald\trow_role").unwrap();
            for i in 0..50_000usize {
                let chr = format!("chr{}", (i / 10_000) + 1);
                let p = if i == 12_345 || i == 45_678 {
                    "1e-9"
                } else {
                    "0.25"
                };
                let role = if i % 2 == 0 { "singleton" } else { "combo" };
                writeln!(w, "{chr}\t{}\t{p}\t{role}", (i + 1) * 10).unwrap();
            }
        }
        let data = read_gwas_tsv_core(
            &path,
            "chrom",
            "pos",
            &["pwald".to_string()],
            &[],
            &["row_role".to_string()],
            &[],
            false,
            false,
            Some(1e-6),
        )
        .ok()
        .expect("should parse parallel");
        assert_eq!(data.n_rows, 50_000);
        assert_eq!(
            data.chr_categories,
            vec!["chr1", "chr2", "chr3", "chr4", "chr5"]
        );
        assert_eq!(data.chr_codes[0], 0);
        assert_eq!(data.chr_codes[10_000], 1);
        assert_eq!(data.chr_codes[49_999], 4);
        assert_eq!(data.sig_lines.len(), 2);
        match &data.pos {
            PosStorage::Int(v) => {
                assert_eq!(v[0], 10);
                assert_eq!(v[12_345], 123_460);
                assert_eq!(v[49_999], 500_000);
            }
            PosStorage::Float(_) => panic!("expected Int pos"),
        }
        let _ = std::fs::remove_file(&path);
    }
}
