use crate::kmer::format::SampleEntry;
use crate::kmer::jxk::JxkFile;
use anyhow::{bail, Context, Result};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct JxkInputInspect {
    pub k: u32,
    pub total_records: u64,
    pub sample_total_kmers: Vec<u64>,
    pub all_canonical: bool,
    pub common_bucket_bits: Option<u8>,
}

pub fn resolve_samples(
    db_inputs: &[String],
    sample_ids_override: Option<&Vec<String>>,
) -> Result<Vec<SampleEntry>> {
    let mut raw_pairs = if db_inputs.len() == 1 && looks_like_db_list_file(&db_inputs[0]) {
        parse_db_list_file(&db_inputs[0])?
    } else {
        expand_db_inputs(db_inputs)?
    };

    if let Some(overrides) = sample_ids_override {
        if overrides.len() != raw_pairs.len() {
            bail!(
                "sample-id count mismatch: got {}, expected {}",
                overrides.len(),
                raw_pairs.len()
            );
        }
        for (idx, sample_id) in overrides.iter().enumerate() {
            let sid = sample_id.trim();
            if sid.is_empty() {
                bail!("sample-id cannot contain empty values");
            }
            raw_pairs[idx].0 = sid.to_string();
        }
    }

    let mut samples = Vec::with_capacity(raw_pairs.len());
    for (idx, (sample_id, jxk_path)) in raw_pairs.into_iter().enumerate() {
        validate_jxk_path(&jxk_path)?;
        samples.push(SampleEntry {
            index: idx as u32,
            sample_id,
            jxk_path,
        });
    }
    Ok(samples)
}

pub fn inspect_jxk_inputs(samples: &[SampleEntry]) -> Result<JxkInputInspect> {
    let mut common_k = None::<u32>;
    let mut common_bucket_bits = None::<Option<u8>>;
    let mut total_records = 0u64;
    let mut sample_total_kmers = Vec::with_capacity(samples.len());
    let mut all_canonical = true;

    for sample in samples {
        let header = JxkFile::read_header_only(Path::new(&sample.jxk_path))
            .with_context(|| format!("failed to inspect .jxk file: {}", sample.jxk_path))?;
        total_records = total_records.saturating_add(header.n_unique_kmers);
        sample_total_kmers.push(header.n_unique_kmers);
        all_canonical &= header.is_canonical();
        let k = header.k;
        if k == 0 || k > 31 {
            bail!(
                "invalid .jxk k-mer length {k} in {} (supported: 1..=31)",
                sample.jxk_path
            );
        }
        if let Some(prev) = common_k {
            if prev != k {
                bail!(
                    "all .jxk databases must share one k-mer length, got {} and {}",
                    prev,
                    k
                );
            }
        } else {
            common_k = Some(k);
        }

        common_bucket_bits = match common_bucket_bits {
            None => Some(Some(header.bucket_bits)),
            Some(Some(prev)) if prev == header.bucket_bits => Some(Some(prev)),
            _ => Some(None),
        };
    }

    Ok(JxkInputInspect {
        k: common_k
            .ok_or_else(|| anyhow::anyhow!("no samples available after resolving .jxk inputs"))?,
        total_records,
        sample_total_kmers,
        all_canonical,
        common_bucket_bits: common_bucket_bits.flatten(),
    })
}

#[pyfunction(
    name = "kmer_resolve_inputs",
    signature = (db_inputs, sample_ids = None)
)]
pub fn kmer_resolve_inputs_py(
    py: Python<'_>,
    db_inputs: Vec<String>,
    sample_ids: Option<Vec<String>>,
) -> PyResult<Py<PyDict>> {
    let samples = resolve_samples(&db_inputs, sample_ids.as_ref())
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    let out = PyDict::new(py);
    out.set_item("n_samples", samples.len())?;
    out.set_item(
        "sample_ids",
        samples
            .iter()
            .map(|sample| sample.sample_id.clone())
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "prefixes",
        samples
            .iter()
            .map(|sample| sample.jxk_path.clone())
            .collect::<Vec<_>>(),
    )?;
    Ok(out.unbind())
}

fn parse_db_list_file(path: &str) -> Result<Vec<(String, String)>> {
    let file =
        File::open(path).with_context(|| format!("failed to open .jxk db list file: {path}"))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    let mut seen = HashSet::<String>::new();
    for line in reader.lines() {
        let line = line?;
        let text = line.trim();
        if text.is_empty() || text.starts_with('#') {
            continue;
        }
        let fields = text.split_whitespace().collect::<Vec<_>>();
        let expanded = if fields.len() == 1 {
            expand_raw_input(fields[0])?
        } else {
            expand_named_input(fields[0], fields[1])?
        };
        for (sample_id, jxk_path) in expanded {
            if seen.insert(jxk_path.clone()) {
                out.push((sample_id, jxk_path));
            }
        }
    }
    if out.is_empty() {
        bail!(".jxk db list file is empty: {path}");
    }
    Ok(out)
}

fn expand_db_inputs(db_inputs: &[String]) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    let mut seen = HashSet::<String>::new();
    for raw in db_inputs {
        for (sample_id, jxk_path) in expand_cli_input(raw)? {
            if seen.insert(jxk_path.clone()) {
                out.push((sample_id, jxk_path));
            }
        }
    }
    if out.is_empty() {
        bail!("no valid .jxk databases were resolved from input arguments");
    }
    Ok(out)
}

fn expand_cli_input(raw: &str) -> Result<Vec<(String, String)>> {
    let text = raw.trim();
    if text.is_empty() {
        return Ok(Vec::new());
    }

    if contains_glob_meta(text) {
        return expand_raw_input(text);
    }

    let path = Path::new(text);
    if path.is_dir() {
        return expand_directory_input(path);
    }

    let candidate = normalize_jxk_candidate(text)?;
    if Path::new(&candidate).is_file() {
        return Ok(vec![(default_sample_id(&candidate), candidate)]);
    }

    if path.exists() {
        return Ok(Vec::new());
    }

    bail!("JanusX k-mer database not found for `{text}`. Expected `{candidate}`")
}

fn is_jxk_database_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with("._") {
        return false;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jxk"))
}

fn expand_directory_input(path: &Path) -> Result<Vec<(String, String)>> {
    let mut items = Vec::new();
    let mut seen = HashSet::<String>::new();
    for entry in fs::read_dir(path)
        .with_context(|| format!("failed to read .jxk input directory: {}", path.display()))?
    {
        let entry = entry?;
        let entry_path = entry.path();
        if !is_jxk_database_file(&entry_path) {
            continue;
        }
        let jxk_text = entry_path.to_string_lossy().into_owned();
        if seen.insert(jxk_text.clone()) {
            items.push((default_sample_id(&jxk_text), jxk_text));
        }
    }
    items.sort_by(|a, b| a.1.cmp(&b.1));
    Ok(items)
}

fn expand_raw_input(raw: &str) -> Result<Vec<(String, String)>> {
    let paths = expand_jxk_candidates(raw)?;
    Ok(paths
        .into_iter()
        .map(|p| (default_sample_id(&p), p))
        .collect::<Vec<_>>())
}

fn expand_named_input(sample_id: &str, raw: &str) -> Result<Vec<(String, String)>> {
    let sid = sample_id.trim();
    if sid.is_empty() {
        bail!("sample-id cannot be empty in .jxk db list file");
    }
    let paths = expand_jxk_candidates(raw)?;
    if paths.len() > 1 {
        bail!(
            "sample-id `{sid}` maps to multiple .jxk databases via pattern `{raw}`; please expand them explicitly"
        );
    }
    Ok(paths
        .into_iter()
        .map(|p| (sid.to_string(), p))
        .collect::<Vec<_>>())
}

fn expand_jxk_candidates(raw: &str) -> Result<Vec<String>> {
    let text = raw.trim();
    if text.is_empty() {
        bail!(".jxk input path cannot be empty");
    }
    if !contains_glob_meta(text) {
        return Ok(vec![normalize_jxk_candidate(text)?]);
    }

    let matched_paths = expand_glob_paths(text)?;
    let mut seen = HashSet::<String>::new();
    let mut out = Vec::new();
    for path in matched_paths {
        if !is_jxk_database_file(&path) {
            continue;
        }
        let text_path = path.to_string_lossy().into_owned();
        if seen.insert(text_path.clone()) {
            out.push(text_path);
        }
    }
    out.sort();
    if out.is_empty() {
        bail!("glob input `{raw}` did not match any .jxk database");
    }
    Ok(out)
}

fn contains_glob_meta(text: &str) -> bool {
    text.chars().any(|ch| matches!(ch, '*' | '?'))
}

fn expand_glob_paths(pattern: &str) -> Result<Vec<PathBuf>> {
    let root = if pattern.starts_with('/') {
        PathBuf::from("/")
    } else {
        PathBuf::from(".")
    };
    let mut current = vec![root];
    for component in pattern.split('/') {
        if component.is_empty() || component == "." {
            continue;
        }
        if component == ".." {
            current = current
                .into_iter()
                .map(|path| path.parent().unwrap_or(Path::new("/")).to_path_buf())
                .collect::<Vec<_>>();
            continue;
        }

        if contains_glob_meta(component) {
            let mut next = Vec::new();
            for base in &current {
                let dir = if base.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    base.as_path()
                };
                if !dir.is_dir() {
                    continue;
                }
                for entry in fs::read_dir(dir).with_context(|| {
                    format!(
                        "failed to read directory for glob expansion: {}",
                        dir.display()
                    )
                })? {
                    let entry = entry?;
                    let file_name = entry.file_name();
                    let Some(name) = file_name.to_str() else {
                        continue;
                    };
                    if glob_component_matches(component, name) {
                        next.push(dir.join(name));
                    }
                }
            }
            current = next;
        } else {
            current = current
                .into_iter()
                .map(|path| path.join(component))
                .collect::<Vec<_>>();
        }
    }
    current.sort();
    current.dedup();
    Ok(current)
}

fn glob_component_matches(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let mut dp = vec![vec![false; t.len() + 1]; p.len() + 1];
    dp[0][0] = true;
    for i in 0..p.len() {
        match p[i] {
            b'*' => {
                dp[i + 1][0] = dp[i][0];
                for j in 0..t.len() {
                    dp[i + 1][j + 1] = dp[i][j + 1] || dp[i + 1][j];
                }
            }
            b'?' => {
                for j in 0..t.len() {
                    if dp[i][j] {
                        dp[i + 1][j + 1] = true;
                    }
                }
            }
            byte => {
                for j in 0..t.len() {
                    if dp[i][j] && byte == t[j] {
                        dp[i + 1][j + 1] = true;
                    }
                }
            }
        }
    }
    dp[p.len()][t.len()]
}

fn looks_like_db_list_file(raw: &str) -> bool {
    let raw = raw.trim();
    if raw.is_empty() {
        return false;
    }
    if raw.to_ascii_lowercase().ends_with(".jxk") {
        return false;
    }
    Path::new(raw).is_file()
}

fn normalize_jxk_candidate(path_or_prefix: &str) -> Result<String> {
    let value = path_or_prefix.trim();
    if value.is_empty() {
        bail!(".jxk input path cannot be empty");
    }
    if value.to_ascii_lowercase().ends_with(".jxk") {
        Ok(value.to_string())
    } else {
        Ok(format!("{value}.jxk"))
    }
}

fn validate_jxk_path(jxk_path: &str) -> Result<()> {
    let p = Path::new(jxk_path);
    if !p.is_file() {
        bail!("JanusX k-mer database not found: {}", p.display());
    }
    Ok(())
}

fn default_sample_id(jxk_path: &str) -> String {
    let path = Path::new(jxk_path);
    let stem = path
        .file_name()
        .and_then(|x| x.to_str())
        .unwrap_or("sample");
    let stripped = if stem.to_ascii_lowercase().ends_with(".jxk") {
        &stem[..stem.len() - 4]
    } else {
        stem
    };
    let mapped = stripped
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-') {
                ch
            } else {
                '_'
            }
        })
        .collect::<String>();
    let trimmed = mapped.trim_matches(|ch| matches!(ch, '.' | '_' | '-'));
    if trimmed.is_empty() {
        "sample".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn directory_and_glob_skip_macos_appledouble_jxk() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_jxk_inputs_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("A.jxk"), b"dummy").unwrap();
        fs::write(dir.join("B.jxk"), b"dummy").unwrap();
        fs::write(dir.join("._A.jxk"), [0u8; 4096]).unwrap();

        let dir_samples = resolve_samples(&[dir.to_string_lossy().into_owned()], None).unwrap();
        let dir_ids: Vec<&str> = dir_samples.iter().map(|s| s.sample_id.as_str()).collect();
        assert_eq!(dir_ids, vec!["A", "B"]);

        let glob_pattern = format!("{}/*.jxk", dir.display());
        let glob_samples = resolve_samples(&[glob_pattern], None).unwrap();
        let glob_ids: Vec<&str> = glob_samples.iter().map(|s| s.sample_id.as_str()).collect();
        assert_eq!(glob_ids, vec!["A", "B"]);

        let _ = fs::remove_dir_all(&dir);
    }
}
