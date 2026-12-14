//! Native Rust continuous-feature histogram Gradient Boosted Decision Trees (GBDT)
//! for non-packed Genomic Selection inputs (VCF, TSV, HapMap, `--hash-dim`, `--ldprune`,
//! and direct `GSapi` dense matrices).
//!
//! Design highlights:
//! - Preserves continuous `f32` dosage/feature precision via quantile histogram binning
//!   (default `max_bins = 64`, exact unique midpoints when a feature has <= `max_bins`
//!   distinct values such as `{0, 1, 2}`, plus dedicated `MISSING_BIN = 255` for `NaN`/`Inf`).
//! - Zero validation/test leakage:
//!   - Each inner-CV fold computes its own prescreening gradients, per-feature statistics,
//!     and quantile bin edges strictly from its own fold-training samples `f_tr`.
//!   - Final model quantile bin edges are computed strictly from `X_train`; test predictions
//!     compare raw `f32` test values directly against the learned split thresholds.
//! - Layout-safe: C-contiguous inputs are borrowed zero-copy; F-order / strided / negative-stride
//!   arrays are converted to logical row-major layout via `array_standard_slice` /
//!   `copy_array_standard_layout`.
//! - Memory-bounded: enforces `mem_budget_bytes` (`JX_GS_GBDT_MEM_MB`) across fold-binned
//!   candidate matrices and inner-CV concurrency.

use numpy::ndarray::Array1;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::BoundObject;
use rayon::prelude::*;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use crate::stats_common::get_cached_pool;

const DEFAULT_DENSE_GBDT_SCREEN_K: usize = 16_384usize;
const DEFAULT_DENSE_GBDT_MAX_BINS: usize = 64usize;
const DEFAULT_DENSE_GBDT_MEM_BUDGET_BYTES: usize = 256 * 1024 * 1024;
const MISSING_BIN: u8 = 255u8;

#[inline]
fn parse_env_mb_bytes(name: &str) -> Option<usize> {
    let raw = std::env::var(name).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mb = trimmed.parse::<f64>().ok()?;
    if !mb.is_finite() || mb <= 0.0 {
        return None;
    }
    Some(((mb * 1024.0 * 1024.0).round() as usize).max(1))
}

#[inline]
fn resolve_dense_gbdt_mem_budget_bytes(override_bytes: Option<usize>) -> Result<usize, String> {
    if let Some(b) = override_bytes {
        if b == 0 {
            return Err("mem_budget_bytes must be > 0 for dense GBDT".to_string());
        }
        return Ok(b);
    }
    Ok(parse_env_mb_bytes("JX_GS_GBDT_MEM_MB").unwrap_or(DEFAULT_DENSE_GBDT_MEM_BUDGET_BYTES))
}

#[inline]
fn resolve_dense_gbdt_screen_cap(
    requested_k: usize,
    n_samples: usize,
    m: usize,
    max_bins: usize,
    mem_budget_bytes: usize,
) -> Result<usize, String> {
    if m == 0 {
        return Ok(0);
    }
    // Each binned candidate feature stores 1 byte per sample + threshold edges + metadata.
    let row_bytes = n_samples
        .saturating_add(max_bins.saturating_mul(std::mem::size_of::<f32>()))
        .saturating_add(64);
    let mem_cap = mem_budget_bytes / row_bytes.max(1);
    let min_required = m.min(64);
    if mem_cap < min_required {
        return Err(format!(
            "Insufficient memory budget for dense GBDT binned candidates: n_samples={}, row_bytes={}, budget={} bytes, max_rows={} < min_required={} (increase JX_GS_GBDT_MEM_MB)",
            n_samples, row_bytes, mem_budget_bytes, mem_cap, min_required
        ));
    }
    let req = if requested_k == 0 {
        DEFAULT_DENSE_GBDT_SCREEN_K
    } else {
        requested_k
    };
    Ok(req.min(m).min(mem_cap).max(1))
}

#[inline]
fn run_with_pool<T: Send, F: FnOnce() -> T + Send>(
    pool: &Option<Arc<rayon::ThreadPool>>,
    f: F,
) -> T {
    if let Some(tp) = pool {
        tp.install(f)
    } else {
        f()
    }
}

#[inline]
fn validate_finite_y_train_gbdt(y_tr: &[f64]) -> PyResult<()> {
    if y_tr.is_empty() {
        return Err(PyValueError::new_err("y_train must not be empty"));
    }
    if let Some((idx, &v)) = y_tr.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "y_train contains non-finite value ({v}) at index {idx}"
        )));
    }
    Ok(())
}

#[inline]
fn borrow_or_copy_f32_2d_row_major<'a, 'py>(
    arr: &'a PyReadonlyArray2<'py, f32>,
) -> Cow<'a, [f32]> {
    match crate::stats_common::array_standard_slice(arr) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
            &arr.as_array(),
        )),
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn safe_pearson_f64(y_true: &[f64], y_pred: &[f64]) -> f64 {
    let n = y_true.len().min(y_pred.len());
    if n < 2 {
        return f64::NAN;
    }
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut cnt = 0usize;
    for i in 0..n {
        let a = y_true[i];
        let b = y_pred[i];
        if a.is_finite() && b.is_finite() {
            sx += a;
            sy += b;
            cnt += 1;
        }
    }
    if cnt < 2 {
        return f64::NAN;
    }
    let mx = sx / (cnt as f64);
    let my = sy / (cnt as f64);
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    let mut sxy = 0.0_f64;
    for i in 0..n {
        let a = y_true[i];
        let b = y_pred[i];
        if a.is_finite() && b.is_finite() {
            let dx = a - mx;
            let dy = b - my;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
    }
    let denom = (sxx * syy).sqrt();
    if denom > 1e-24 {
        (sxy / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn safe_r2_rmse_f64(y_true: &[f64], y_pred: &[f64]) -> (f64, f64) {
    let n = y_true.len().min(y_pred.len());
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mut sy = 0.0_f64;
    let mut cnt = 0usize;
    for i in 0..n {
        if y_true[i].is_finite() && y_pred[i].is_finite() {
            sy += y_true[i];
            cnt += 1;
        }
    }
    if cnt == 0 {
        return (f64::NAN, f64::NAN);
    }
    let my = sy / (cnt as f64);
    let mut sse = 0.0_f64;
    let mut sst = 0.0_f64;
    for i in 0..n {
        let a = y_true[i];
        let b = y_pred[i];
        if a.is_finite() && b.is_finite() {
            let e = a - b;
            sse += e * e;
            let d = a - my;
            sst += d * d;
        }
    }
    let r2 = if sst > 1e-24 { 1.0 - sse / sst } else { 0.0 };
    let rmse = (sse / (cnt as f64)).sqrt();
    (r2, rmse)
}

fn make_kfold_splits_dense_gbdt(
    n: usize,
    n_splits: usize,
    seed: u64,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let k = n_splits.max(2).min(n.max(2));
    let mut perm: Vec<usize> = (0..n).collect();
    let mut st = seed ^ 0xA5A5_5A5A_1234_5678;
    for i in (1..n).rev() {
        let j = (splitmix64(&mut st) as usize) % (i + 1);
        perm.swap(i, j);
    }
    let mut out = Vec::with_capacity(k);
    let base = n / k;
    let rem = n % k;
    let mut off = 0usize;
    for fi in 0..k {
        let sz = base + usize::from(fi < rem);
        let mut va = perm[off..off + sz].to_vec();
        va.sort_unstable();
        let mut tr = Vec::with_capacity(n - sz);
        tr.extend_from_slice(&perm[..off]);
        tr.extend_from_slice(&perm[off + sz..]);
        tr.sort_unstable();
        out.push((tr, va));
        off += sz;
    }
    out
}

fn sample_indices_deterministic(total: usize, frac: f64, seed: u64, out: &mut Vec<usize>) {
    out.clear();
    if total == 0 {
        return;
    }
    if frac >= 0.999999 {
        out.extend(0..total);
        return;
    }
    let take = ((total as f64) * frac.clamp(0.1, 1.0)).round() as usize;
    let take = take.clamp(1, total);
    let mut perm: Vec<usize> = (0..total).collect();
    let mut st = seed;
    for i in 0..take {
        let j = i + ((splitmix64(&mut st) as usize) % (total - i));
        perm.swap(i, j);
    }
    out.extend_from_slice(&perm[..take]);
    out.sort_unstable();
}

#[derive(Clone, Copy, Debug)]
struct ScreenTopKItem {
    idx: usize,
    score: f64,
}

impl PartialEq for ScreenTopKItem {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.score.to_bits() == other.score.to_bits()
    }
}

impl Eq for ScreenTopKItem {}

impl Ord for ScreenTopKItem {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap keeps the WORST candidate at peek(): smaller score, or larger idx on tie.
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for ScreenTopKItem {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn push_screen_topk(heap: &mut BinaryHeap<ScreenTopKItem>, cand: ScreenTopKItem, k_limit: usize) {
    if heap.len() < k_limit {
        heap.push(cand);
    } else if let Some(&worst) = heap.peek() {
        if cand < worst {
            heap.pop();
            heap.push(cand);
        }
    }
}

/// Strictly fold-isolated feature prescreening: computes marginal |corr(x_j, y)|
/// for `sample_idx` ONLY (using `sample_idx`'s own mean and std — zero leakage from
/// any validation or test sample!) using a bounded per-worker Top-K heap (`O(k_limit * threads)`
/// memory regardless of `m`) and returns up to `k_limit` sorted original marker indices.
fn screen_dense_features_for_subset(
    x_tr: &[f32],
    m: usize,
    n_tr: usize,
    sample_idx: &[usize],
    y_tr: &[f64],
    k_limit: usize,
) -> Vec<usize> {
    if m == 0 || sample_idx.len() < 2 || k_limit == 0 {
        return Vec::new();
    }
    let eff_k = k_limit.min(m);
    let n_sub = sample_idx.len();
    let inv_n = 1.0_f64 / (n_sub as f64);
    let y_mean = sample_idx.iter().map(|&i| y_tr[i]).sum::<f64>() * inv_n;
    let y_sub_c: Vec<f64> = sample_idx.iter().map(|&i| y_tr[i] - y_mean).collect();

    let top_heap = (0..m)
        .into_par_iter()
        .fold(
            || BinaryHeap::<ScreenTopKItem>::with_capacity(eff_k.min(1024).saturating_add(1)),
            |mut local_heap, j| {
                let row = &x_tr[j * n_tr..(j + 1) * n_tr];
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for &s in sample_idx {
                    let v = row[s];
                    if v.is_finite() {
                        sum += v as f64;
                        cnt += 1;
                    }
                }
                if cnt < 2 {
                    return local_heap;
                }
                let mean = sum / (cnt as f64);
                let mut ss = 0.0_f64;
                let mut dot = 0.0_f64;
                for (&s, &yc) in sample_idx.iter().zip(y_sub_c.iter()) {
                    let v = row[s];
                    if v.is_finite() {
                        let d = (v as f64) - mean;
                        ss += d * d;
                        dot += d * yc;
                    }
                }
                let var = ss * inv_n;
                if !var.is_finite() || var <= 1e-12 {
                    return local_heap;
                }
                let score = (dot.abs() / var.sqrt()) * inv_n;
                if score.is_finite() {
                    push_screen_topk(&mut local_heap, ScreenTopKItem { idx: j, score }, eff_k);
                }
                local_heap
            },
        )
        .reduce(BinaryHeap::new, |mut a, mut b| {
            if a.len() < b.len() {
                std::mem::swap(&mut a, &mut b);
            }
            for item in b.into_iter() {
                push_screen_topk(&mut a, item, eff_k);
            }
            a
        });

    let mut selected: Vec<usize> = top_heap.into_iter().map(|it| it.idx).collect();
    selected.sort_unstable();
    selected
}

/// Build strictly increasing quantile split thresholds from finite values in `fit_vals`.
/// - When distinct finite values <= `max_bins`, uses exact midpoints between consecutive
///   unique values (preserving exact splits for discrete genotypes `{0, 1, 2}`).
/// - Otherwise uses equal-frequency quantile thresholds up to `max_bins - 1` edges.
fn build_quantile_edges_f32(fit_vals: &mut Vec<f32>, max_bins: usize) -> Vec<f32> {
    let mb = max_bins.clamp(2, 254);
    if fit_vals.len() < 2 {
        return Vec::new();
    }
    fit_vals.sort_unstable_by(|a, b| a.total_cmp(b));
    if fit_vals[0] == fit_vals[fit_vals.len() - 1] {
        return Vec::new();
    }

    // Fast check if unique count <= mb
    let mut uniques: Vec<f32> = Vec::with_capacity(mb + 1);
    let mut prev = fit_vals[0];
    uniques.push(prev);
    let mut too_many = false;
    for &v in &fit_vals[1..] {
        if v != prev {
            prev = v;
            uniques.push(v);
            if uniques.len() > mb {
                too_many = true;
                break;
            }
        }
    }
    if !too_many {
        let mut edges = Vec::with_capacity(uniques.len().saturating_sub(1));
        for w in uniques.windows(2) {
            let mid = ((w[0] as f64 + w[1] as f64) * 0.5) as f32;
            let e = if mid.is_finite() && mid >= w[0] && mid < w[1] {
                mid
            } else {
                w[0]
            };
            if edges.last().map_or(true, |&p| e > p) {
                edges.push(e);
            }
        }
        return edges;
    }

    let n = fit_vals.len();
    let mut edges = Vec::with_capacity(mb - 1);
    for q in 1..mb {
        let pos = (q * n) / mb;
        if pos == 0 || pos >= n {
            continue;
        }
        let lo = fit_vals[pos - 1];
        let hi = fit_vals[pos];
        let e = if lo < hi {
            let mid = ((lo as f64 + hi as f64) * 0.5) as f32;
            if mid.is_finite() && mid >= lo && mid < hi {
                mid
            } else {
                lo
            }
        } else {
            hi
        };
        if e.is_finite() && edges.last().map_or(true, |&p| e > p) && e < fit_vals[n - 1] {
            edges.push(e);
        }
    }
    edges
}

#[inline]
fn bin_value_f32(v: f32, edges: &[f32]) -> u8 {
    if !v.is_finite() {
        return MISSING_BIN;
    }
    // Bin b holds values in (edges[b-1], edges[b]], so v <= edges[b] iff bin <= b.
    edges.partition_point(|&e| e < v) as u8
}

/// Quantile-binned candidate feature matrix built strictly from `fit_indices`.
struct QuantileBinnedDataset {
    orig_feat_idx: Vec<usize>,
    edges: Vec<Vec<f32>>,
    n_bins: Vec<usize>,
    /// Row-major `(k, n_fit)` bin indices (`0..n_bins[f]` or `MISSING_BIN`).
    bins_fit: Vec<u8>,
    n_fit: usize,
    /// Optional row-major `(k, n_val)` bin indices using the EXACT same `edges` from `fit_indices`.
    bins_val: Vec<u8>,
    n_val: usize,
}

impl QuantileBinnedDataset {
    fn from_dense_subset(
        x_tr: &[f32],
        n_tr: usize,
        feat_indices: &[usize],
        fit_indices: &[usize],
        val_indices: Option<&[usize]>,
        max_bins: usize,
    ) -> Self {
        let k = feat_indices.len();
        let n_fit = fit_indices.len();
        let n_val = val_indices.map_or(0, |v| v.len());
        if k == 0 || n_fit == 0 {
            return Self {
                orig_feat_idx: Vec::new(),
                edges: Vec::new(),
                n_bins: Vec::new(),
                bins_fit: Vec::new(),
                n_fit,
                bins_val: Vec::new(),
                n_val,
            };
        }

        // Pre-allocate contiguous binned matrices once and populate in-place per feature
        // (eliminating the temporary `per_feat` double residency).
        let orig_feat_idx = feat_indices.to_vec();
        let mut edges: Vec<Vec<f32>> = vec![Vec::new(); k];
        let mut n_bins: Vec<usize> = vec![1usize; k];
        let mut bins_fit: Vec<u8> = vec![0u8; k * n_fit];
        let mut bins_val: Vec<u8> = vec![0u8; k * n_val];

        if let Some(va) = val_indices.filter(|v| !v.is_empty()) {
            orig_feat_idx
                .par_iter()
                .zip(edges.par_iter_mut())
                .zip(n_bins.par_iter_mut())
                .zip(bins_fit.par_chunks_mut(n_fit))
                .zip(bins_val.par_chunks_mut(n_val))
                .for_each_init(
                    || Vec::<f32>::with_capacity(n_fit),
                    |fit_vals, ((((&j, edge_slot), nb_slot), fit_row), val_row)| {
                        let row = &x_tr[j * n_tr..(j + 1) * n_tr];
                        fit_vals.clear();
                        for &s in fit_indices {
                            let v = row[s];
                            if v.is_finite() {
                                fit_vals.push(v);
                            }
                        }
                        let e = build_quantile_edges_f32(fit_vals, max_bins);
                        for (pos, &s) in fit_indices.iter().enumerate() {
                            fit_row[pos] = bin_value_f32(row[s], &e);
                        }
                        for (pos, &s) in va.iter().enumerate() {
                            val_row[pos] = bin_value_f32(row[s], &e);
                        }
                        *nb_slot = e.len() + 1;
                        *edge_slot = e;
                    },
                );
        } else {
            orig_feat_idx
                .par_iter()
                .zip(edges.par_iter_mut())
                .zip(n_bins.par_iter_mut())
                .zip(bins_fit.par_chunks_mut(n_fit))
                .for_each_init(
                    || Vec::<f32>::with_capacity(n_fit),
                    |fit_vals, (((&j, edge_slot), nb_slot), fit_row)| {
                        let row = &x_tr[j * n_tr..(j + 1) * n_tr];
                        fit_vals.clear();
                        for &s in fit_indices {
                            let v = row[s];
                            if v.is_finite() {
                                fit_vals.push(v);
                            }
                        }
                        let e = build_quantile_edges_f32(fit_vals, max_bins);
                        for (pos, &s) in fit_indices.iter().enumerate() {
                            fit_row[pos] = bin_value_f32(row[s], &e);
                        }
                        *nb_slot = e.len() + 1;
                        *edge_slot = e;
                    },
                );
        }

        Self {
            orig_feat_idx,
            edges,
            n_bins,
            bins_fit,
            n_fit,
            bins_val,
            n_val,
        }
    }

    #[inline]
    fn k(&self) -> usize {
        self.orig_feat_idx.len()
    }
}

#[derive(Clone, Debug)]
struct DenseTreeNode {
    is_leaf: bool,
    value: f64,
    cand_feat: usize,
    orig_feat: usize,
    split_bin: u8,
    threshold: f32,
    missing_goes_left: bool,
    left: usize,
    right: usize,
    gain: f64,
}

#[derive(Clone, Debug)]
struct DenseGbdtTree {
    nodes: Vec<DenseTreeNode>,
}

impl DenseGbdtTree {
    #[inline]
    fn predict_binned(&self, bins: &[u8], n_samples: usize, sample_pos: usize) -> f64 {
        let mut idx = 0usize;
        loop {
            let nd = &self.nodes[idx];
            if nd.is_leaf {
                return nd.value;
            }
            let b = bins[nd.cand_feat * n_samples + sample_pos];
            let go_left = if b == MISSING_BIN {
                nd.missing_goes_left
            } else {
                b <= nd.split_bin
            };
            idx = if go_left { nd.left } else { nd.right };
        }
    }

    #[inline]
    fn predict_raw_f32(&self, x_mat: &[f32], n_samples: usize, sample_pos: usize) -> f64 {
        let mut idx = 0usize;
        loop {
            let nd = &self.nodes[idx];
            if nd.is_leaf {
                return nd.value;
            }
            let v = x_mat[nd.orig_feat * n_samples + sample_pos];
            let go_left = if !v.is_finite() {
                nd.missing_goes_left
            } else {
                v <= nd.threshold
            };
            idx = if go_left { nd.left } else { nd.right };
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DenseGbdtParams {
    n_trees: usize,
    learning_rate: f64,
    max_depth: usize,
    reg_lambda: f64,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    early_stopping_rounds: usize,
}

#[derive(Clone, Copy, Debug)]
struct DenseBestSplit {
    gain: f64,
    cand_feat: usize,
    orig_feat: usize,
    split_bin: u8,
    missing_goes_left: bool,
    left_g: f64,
    left_h: usize,
    right_g: f64,
    right_h: usize,
}

impl Default for DenseBestSplit {
    fn default() -> Self {
        Self {
            gain: 0.0,
            cand_feat: usize::MAX,
            orig_feat: usize::MAX,
            split_bin: u8::MAX,
            missing_goes_left: true,
            left_g: 0.0,
            left_h: 0,
            right_g: 0.0,
            right_h: 0,
        }
    }
}

#[inline]
fn is_better_dense_split(cand: &DenseBestSplit, cur: &DenseBestSplit) -> bool {
    if cand.gain > cur.gain + 1e-12 {
        return true;
    }
    if (cand.gain - cur.gain).abs() <= 1e-12 && cand.gain > 0.0 {
        return (cand.orig_feat, cand.split_bin, !cand.missing_goes_left)
            < (cur.orig_feat, cur.split_bin, !cur.missing_goes_left);
    }
    false
}

#[inline]
fn eval_hist_best_split(
    hist_g: &[f64],
    hist_h: &[usize],
    miss_g: f64,
    miss_h: usize,
    tot_g: f64,
    tot_h: usize,
    cand_feat: usize,
    orig_feat: usize,
    reg_lambda: f64,
    min_child: usize,
) -> DenseBestSplit {
    let nb = hist_g.len();
    if nb < 2 || tot_h < 2 * min_child {
        return DenseBestSplit::default();
    }
    let parent_score = (tot_g * tot_g) / ((tot_h as f64) + reg_lambda);
    let mut best = DenseBestSplit::default();
    let mut pref_g = 0.0_f64;
    let mut pref_h = 0usize;

    for b in 0..(nb - 1) {
        pref_g += hist_g[b];
        pref_h += hist_h[b];

        // Option 1: missing goes right
        if pref_h >= min_child && tot_h - pref_h >= min_child {
            let gl = pref_g;
            let hl = pref_h;
            let gr = tot_g - gl;
            let hr = tot_h - hl;
            let gain = 0.5
                * ((gl * gl) / ((hl as f64) + reg_lambda)
                    + (gr * gr) / ((hr as f64) + reg_lambda)
                    - parent_score);
            if gain > 1e-12 {
                let cand = DenseBestSplit {
                    gain,
                    cand_feat,
                    orig_feat,
                    split_bin: b as u8,
                    missing_goes_left: false,
                    left_g: gl,
                    left_h: hl,
                    right_g: gr,
                    right_h: hr,
                };
                if is_better_dense_split(&cand, &best) {
                    best = cand;
                }
            }
        }

        // Option 2: missing goes left (only distinct if miss_h > 0)
        if miss_h > 0 {
            let hl = pref_h + miss_h;
            if hl >= min_child && tot_h - hl >= min_child {
                let gl = pref_g + miss_g;
                let gr = tot_g - gl;
                let hr = tot_h - hl;
                let gain = 0.5
                    * ((gl * gl) / ((hl as f64) + reg_lambda)
                        + (gr * gr) / ((hr as f64) + reg_lambda)
                        - parent_score);
                if gain > 1e-12 {
                    let cand = DenseBestSplit {
                        gain,
                        cand_feat,
                        orig_feat,
                        split_bin: b as u8,
                        missing_goes_left: true,
                        left_g: gl,
                        left_h: hl,
                        right_g: gr,
                        right_h: hr,
                    };
                    if is_better_dense_split(&cand, &best) {
                        best = cand;
                    }
                }
            }
        }
    }
    best
}

fn build_one_dense_tree(
    ds: &QuantileBinnedDataset,
    grad: &[f64],
    row_subset: &[usize],
    col_subset: &[usize],
    params: DenseGbdtParams,
    allow_parallel: bool,
) -> DenseGbdtTree {
    let n_sub = row_subset.len();
    let root_g: f64 = row_subset.iter().map(|&i| grad[i]).sum();
    let root_val = -root_g / ((n_sub as f64) + params.reg_lambda);
    let mut nodes = vec![DenseTreeNode {
        is_leaf: true,
        value: root_val,
        cand_feat: 0,
        orig_feat: 0,
        split_bin: 0,
        threshold: 0.0,
        missing_goes_left: true,
        left: 0,
        right: 0,
        gain: 0.0,
    }];

    if ds.k() == 0
        || col_subset.is_empty()
        || params.max_depth == 0
        || n_sub < 2 * params.min_child_samples
    {
        return DenseGbdtTree { nodes };
    }

    // Track per-node sample slices inside a contiguous permutation buffer.
    let mut sample_buf: Vec<usize> = row_subset.to_vec();
    let mut level_nodes: Vec<(usize, usize, usize, f64)> = vec![(0, 0, n_sub, root_g)];
    let n_fit = ds.n_fit;

    for _depth in 0..params.max_depth {
        if level_nodes.is_empty() {
            break;
        }
        let mut next_level: Vec<(usize, usize, usize, f64)> = Vec::new();
        for &(node_idx, start, end, tot_g) in &level_nodes {
            let tot_h = end - start;
            if tot_h < 2 * params.min_child_samples {
                continue;
            }
            let node_samples = &sample_buf[start..end];

            let eval_feat = |&cf: &usize| -> DenseBestSplit {
                let nb = ds.n_bins[cf];
                if nb < 2 {
                    return DenseBestSplit::default();
                }
                let mut hist_g = vec![0.0_f64; nb];
                let mut hist_h = vec![0usize; nb];
                let mut miss_g = 0.0_f64;
                let mut miss_h = 0usize;
                let row_bins = &ds.bins_fit[cf * n_fit..(cf + 1) * n_fit];
                for &s in node_samples {
                    let b = row_bins[s];
                    let g = grad[s];
                    if b == MISSING_BIN {
                        miss_g += g;
                        miss_h += 1;
                    } else {
                        let bi = b as usize;
                        hist_g[bi] += g;
                        hist_h[bi] += 1;
                    }
                }
                eval_hist_best_split(
                    &hist_g,
                    &hist_h,
                    miss_g,
                    miss_h,
                    tot_g,
                    tot_h,
                    cf,
                    ds.orig_feat_idx[cf],
                    params.reg_lambda,
                    params.min_child_samples,
                )
            };

            let best = if allow_parallel && col_subset.len() >= 64 {
                col_subset
                    .par_iter()
                    .map(eval_feat)
                    .reduce(DenseBestSplit::default, |a, b| {
                        if is_better_dense_split(&b, &a) {
                            b
                        } else {
                            a
                        }
                    })
            } else {
                let mut cur = DenseBestSplit::default();
                for cf in col_subset {
                    let cand = eval_feat(cf);
                    if is_better_dense_split(&cand, &cur) {
                        cur = cand;
                    }
                }
                cur
            };

            if best.gain <= 1e-12 || best.cand_feat >= ds.k() {
                continue;
            }

            // Partition sample_buf[start..end] in-place into left and right children.
            let row_bins = &ds.bins_fit[best.cand_feat * n_fit..(best.cand_feat + 1) * n_fit];
            let mut left_end = start;
            for pos in start..end {
                let s = sample_buf[pos];
                let b = row_bins[s];
                let go_left = if b == MISSING_BIN {
                    best.missing_goes_left
                } else {
                    b <= best.split_bin
                };
                if go_left {
                    sample_buf.swap(left_end, pos);
                    left_end += 1;
                }
            }
            if left_end == start || left_end == end {
                continue;
            }

            let left_idx = nodes.len();
            let right_idx = left_idx + 1;
            let left_val = -best.left_g / ((best.left_h as f64) + params.reg_lambda);
            let right_val = -best.right_g / ((best.right_h as f64) + params.reg_lambda);
            let thresh = ds.edges[best.cand_feat][best.split_bin as usize];

            nodes[node_idx] = DenseTreeNode {
                is_leaf: false,
                value: nodes[node_idx].value,
                cand_feat: best.cand_feat,
                orig_feat: best.orig_feat,
                split_bin: best.split_bin,
                threshold: thresh,
                missing_goes_left: best.missing_goes_left,
                left: left_idx,
                right: right_idx,
                gain: best.gain,
            };
            nodes.push(DenseTreeNode {
                is_leaf: true,
                value: left_val,
                cand_feat: 0,
                orig_feat: 0,
                split_bin: 0,
                threshold: 0.0,
                missing_goes_left: true,
                left: 0,
                right: 0,
                gain: 0.0,
            });
            nodes.push(DenseTreeNode {
                is_leaf: true,
                value: right_val,
                cand_feat: 0,
                orig_feat: 0,
                split_bin: 0,
                threshold: 0.0,
                missing_goes_left: true,
                left: 0,
                right: 0,
                gain: 0.0,
            });

            next_level.push((left_idx, start, left_end, best.left_g));
            next_level.push((right_idx, left_end, end, best.right_g));
        }
        level_nodes = next_level;
    }

    DenseGbdtTree { nodes }
}

struct DenseEnsembleFit {
    y_mean: f64,
    trees: Vec<DenseGbdtTree>,
    yhat_fit: Vec<f64>,
    yhat_val: Vec<f64>,
    best_iter: usize,
}

fn fit_dense_gbdt_ensemble(
    ds: &QuantileBinnedDataset,
    y_fit: &[f64],
    y_val: Option<&[f64]>,
    params: DenseGbdtParams,
    seed: u64,
    allow_parallel: bool,
) -> DenseEnsembleFit {
    let n_fit = ds.n_fit;
    let n_val = ds.n_val;
    let y_mean = if n_fit > 0 {
        y_fit.iter().copied().sum::<f64>() / (n_fit as f64)
    } else {
        0.0
    };
    let mut yhat_fit = vec![y_mean; n_fit];
    let mut yhat_val = vec![y_mean; n_val];
    let mut trees = Vec::with_capacity(params.n_trees);

    if ds.k() == 0 || n_fit < 2 * params.min_child_samples || params.n_trees == 0 {
        return DenseEnsembleFit {
            y_mean,
            trees,
            yhat_fit,
            yhat_val,
            best_iter: 0,
        };
    }

    let mut grad = vec![0.0_f64; n_fit];
    let mut row_sub = Vec::with_capacity(n_fit);
    let mut col_sub = Vec::with_capacity(ds.k());
    let mut best_val_sse = f64::INFINITY;
    let mut best_val_pred = yhat_val.clone();
    let mut best_iter = 0usize;
    let mut stale_rounds = 0usize;

    for t in 0..params.n_trees {
        for i in 0..n_fit {
            grad[i] = yhat_fit[i] - y_fit[i];
        }
        let tree_seed = seed.wrapping_add((t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        sample_indices_deterministic(n_fit, params.subsample, tree_seed ^ 0x1111_2222, &mut row_sub);
        sample_indices_deterministic(
            ds.k(),
            params.colsample_bytree,
            tree_seed ^ 0x3333_4444,
            &mut col_sub,
        );

        let tree = build_one_dense_tree(ds, &grad, &row_sub, &col_sub, params, allow_parallel);
        let lr = params.learning_rate;
        for i in 0..n_fit {
            yhat_fit[i] += lr * tree.predict_binned(&ds.bins_fit, n_fit, i);
        }
        if n_val > 0 {
            for i in 0..n_val {
                yhat_val[i] += lr * tree.predict_binned(&ds.bins_val, n_val, i);
            }
        }
        trees.push(tree);

        if let Some(yv) = y_val {
            if n_val > 0 && params.early_stopping_rounds > 0 {
                let mut sse = 0.0_f64;
                for i in 0..n_val {
                    let e = yv[i] - yhat_val[i];
                    sse += e * e;
                }
                if sse + 1e-12 < best_val_sse {
                    best_val_sse = sse;
                    best_iter = t + 1;
                    best_val_pred.copy_from_slice(&yhat_val);
                    stale_rounds = 0;
                } else {
                    stale_rounds += 1;
                    if stale_rounds >= params.early_stopping_rounds {
                        break;
                    }
                }
            } else {
                best_iter = t + 1;
            }
        } else {
            best_iter = t + 1;
        }
    }

    if y_val.is_some() && params.early_stopping_rounds > 0 && best_iter > 0 {
        yhat_val = best_val_pred;
        trees.truncate(best_iter);
    }

    DenseEnsembleFit {
        y_mean,
        trees,
        yhat_fit,
        yhat_val,
        best_iter,
    }
}

fn summarize_used_features(trees: &[DenseGbdtTree]) -> (Vec<i64>, Vec<f64>) {
    let mut map: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
    for tr in trees {
        for nd in &tr.nodes {
            if !nd.is_leaf && nd.gain > 0.0 {
                *map.entry(nd.orig_feat).or_insert(0.0) += nd.gain;
            }
        }
    }
    let mut rows = Vec::with_capacity(map.len());
    let mut imps = Vec::with_capacity(map.len());
    for (r, g) in map {
        rows.push(r as i64);
        imps.push(g);
    }
    (rows, imps)
}

fn predict_dense_test(
    trees: &[DenseGbdtTree],
    y_mean: f64,
    lr: f64,
    x_te: Option<&[f32]>,
    n_te: usize,
) -> Vec<f64> {
    if n_te == 0 {
        return Vec::new();
    }
    let Some(xt) = x_te else {
        return vec![y_mean; n_te];
    };
    if trees.is_empty() {
        return vec![y_mean; n_te];
    }
    (0..n_te)
        .into_par_iter()
        .map(|i| {
            let mut acc = y_mean;
            for tr in trees {
                acc += lr * tr.predict_raw_f32(xt, n_te, i);
            }
            acc
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_dense_gbdt_inner_cv(
    x_tr: &[f32],
    m: usize,
    n_tr: usize,
    y_tr: &[f64],
    depths: &[usize],
    lrs: &[f64],
    l2s: &[f64],
    max_trees: usize,
    early_stopping_rounds: usize,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    cv_folds: usize,
    screen_k: usize,
    max_bins: usize,
    seed: u64,
    mem_budget_bytes: usize,
) -> Result<(usize, f64, usize, f64, f64, f64, f64), String> {
    let folds = make_kfold_splits_dense_gbdt(n_tr, cv_folds, seed);
    let n_folds = folds.len();
    // Budget binned candidate storage across all folds simultaneously.
    let per_fold_budget = (mem_budget_bytes / n_folds.max(1)).max(1);
    let k_per_fold = resolve_dense_gbdt_screen_cap(screen_k, n_tr, m, max_bins, per_fold_budget)?;

    // Build strictly fold-isolated binned datasets: each fold screens features AND computes
    // quantile bin edges exclusively from its own `f_tr`.
    let fold_datasets: Vec<(QuantileBinnedDataset, Vec<f64>, Vec<f64>)> = folds
        .iter()
        .map(|(f_tr, f_va)| {
            let feats = screen_dense_features_for_subset(x_tr, m, n_tr, f_tr, y_tr, k_per_fold);
            let ds = QuantileBinnedDataset::from_dense_subset(
                x_tr,
                n_tr,
                &feats,
                f_tr,
                Some(f_va),
                max_bins,
            );
            let y_f: Vec<f64> = f_tr.iter().map(|&i| y_tr[i]).collect();
            let y_v: Vec<f64> = f_va.iter().map(|&i| y_tr[i]).collect();
            (ds, y_f, y_v)
        })
        .collect();

    let mut configs: Vec<(usize, f64, f64)> = Vec::with_capacity(depths.len() * lrs.len() * l2s.len());
    for &d in depths {
        for &lr in lrs {
            for &l2 in l2s {
                configs.push((d, lr, l2));
            }
        }
    }

    let n_cfg = configs.len();
    let tasks: Vec<(usize, usize)> = (0..n_cfg)
        .flat_map(|ci| (0..n_folds).map(move |fi| (ci, fi)))
        .collect();

    let results: Vec<(usize, usize, Vec<f64>, usize)> = tasks
        .par_iter()
        .map(|&(ci, fi)| {
            let (depth, lr, l2) = configs[ci];
            let (ref ds, ref y_f, ref y_v) = fold_datasets[fi];
            let eff_min_child = min_child_samples.min((ds.n_fit / 4).max(1)).max(1);
            let params = DenseGbdtParams {
                n_trees: max_trees,
                learning_rate: lr,
                max_depth: depth,
                reg_lambda: l2,
                min_child_samples: eff_min_child,
                subsample,
                colsample_bytree,
                early_stopping_rounds,
            };
            let task_seed = seed
                .wrapping_add((ci as u64).wrapping_mul(0x517C_C1B7_2722_0A95))
                .wrapping_add((fi as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
            let fit = fit_dense_gbdt_ensemble(ds, y_f, Some(y_v), params, task_seed, false);
            (ci, fi, fit.yhat_val, fit.best_iter)
        })
        .collect();

    let mut oof = vec![vec![0.0_f64; n_tr]; n_cfg];
    let mut iter_sums = vec![0usize; n_cfg];
    let mut iter_cnts = vec![0usize; n_cfg];
    for (ci, fi, pred_va, best_it) in results {
        let f_va = &folds[fi].1;
        for (pos, &loc) in f_va.iter().enumerate() {
            oof[ci][loc] = pred_va[pos];
        }
        iter_sums[ci] += best_it;
        iter_cnts[ci] += 1;
    }

    let mut best_trees = max_trees.min(150).max(1);
    let mut best_lr = lrs[0];
    let mut best_depth = depths[0];
    let mut best_l2 = l2s[0];
    let mut best_r2 = f64::NEG_INFINITY;
    let mut best_pear = f64::NEG_INFINITY;
    let mut best_rmse = f64::INFINITY;

    for (ci, &(depth, lr, l2)) in configs.iter().enumerate() {
        let (r2, rmse) = safe_r2_rmse_f64(y_tr, &oof[ci]);
        let pear = safe_pearson_f64(y_tr, &oof[ci]);
        let sp = if pear.is_finite() {
            pear
        } else {
            f64::NEG_INFINITY
        };
        let sr2 = if r2.is_finite() {
            r2
        } else {
            f64::NEG_INFINITY
        };
        let better = (sp > best_pear + 1e-12)
            || ((sp - best_pear).abs() <= 1e-12 && sr2 > best_r2 + 1e-12)
            || ((sp - best_pear).abs() <= 1e-12
                && (sr2 - best_r2).abs() <= 1e-12
                && rmse < best_rmse);
        if better {
            let avg_trees = if iter_cnts[ci] > 0 {
                (iter_sums[ci] + iter_cnts[ci] / 2) / iter_cnts[ci]
            } else {
                max_trees.min(150)
            };
            best_trees = avg_trees.clamp(1, max_trees.max(1));
            best_lr = lr;
            best_depth = depth;
            best_l2 = l2;
            best_r2 = sr2;
            best_pear = sp;
            best_rmse = rmse;
        }
    }

    Ok((
        best_trees, best_lr, best_depth, best_l2, best_r2, best_pear, best_rmse,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    x_train,
    y_train,
    max_depth_grid=None,
    lr_grid=None,
    l2_grid=None,
    max_trees=300,
    early_stopping_rounds=25,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.5,
    cv_folds=5,
    screen_k=16384,
    max_bins=64,
    seed=42,
    threads=0,
    mem_budget_bytes=None
))]
#[allow(clippy::too_many_arguments)]
pub fn gs_gbdt_cv_tune_dense_f64<'py>(
    py: Python<'py>,
    x_train: PyReadonlyArray2<'py, f32>,
    y_train: PyReadonlyArray1<'py, f64>,
    max_depth_grid: Option<Vec<usize>>,
    lr_grid: Option<Vec<f64>>,
    l2_grid: Option<Vec<f64>>,
    max_trees: usize,
    early_stopping_rounds: usize,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    cv_folds: usize,
    screen_k: usize,
    max_bins: usize,
    seed: u64,
    threads: usize,
    mem_budget_bytes: Option<usize>,
) -> PyResult<(usize, f64, usize, f64, f64, f64, f64)> {
    let tr_shape = x_train.shape();
    if tr_shape.len() != 2 {
        return Err(PyValueError::new_err("x_train must be a 2D float32 array"));
    }
    let m = tr_shape[0];
    let n_tr = tr_shape[1];
    let x_tr_cow = borrow_or_copy_f32_2d_row_major(&x_train);
    let x_tr_slice: &[f32] = x_tr_cow.as_ref();
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    validate_finite_y_train_gbdt(y_tr)?;
    if y_tr.len() != n_tr || n_tr < 4 {
        return Err(PyValueError::new_err(
            "GBDT dense CV requires y_train length == x_train.shape[1] >= 4",
        ));
    }

    let depths: Vec<usize> = max_depth_grid
        .unwrap_or_else(|| vec![2, 3, 4])
        .into_iter()
        .filter(|&d| (1..=6).contains(&d))
        .collect();
    let lrs: Vec<f64> = lr_grid
        .unwrap_or_else(|| vec![0.03, 0.06])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .collect();
    let l2s: Vec<f64> = l2_grid
        .unwrap_or_else(|| vec![5.0, 20.0])
        .into_iter()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if depths.is_empty() || lrs.is_empty() || l2s.is_empty() {
        return Err(PyValueError::new_err("GBDT tuning grids must be non-empty"));
    }
    let budget = resolve_dense_gbdt_mem_budget_bytes(mem_budget_bytes)
        .map_err(PyValueError::new_err)?;
    let mb = if max_bins == 0 {
        DEFAULT_DENSE_GBDT_MAX_BINS
    } else {
        max_bins.clamp(2, 254)
    };

    let pool = get_cached_pool(threads)?;
    let res = py
        .detach(|| -> Result<(usize, f64, usize, f64, f64, f64, f64), String> {
            run_with_pool(&pool, || -> Result<(usize, f64, usize, f64, f64, f64, f64), String> {
                if m == 0 {
                    let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
                    let y_std = (y_tr.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>()
                        / (n_tr as f64))
                        .sqrt();
                    return Ok((max_trees.min(50).max(1), lrs[0], depths[0], l2s[0], 0.0, 0.0, y_std));
                }
                run_dense_gbdt_inner_cv(
                    x_tr_slice,
                    m,
                    n_tr,
                    y_tr,
                    &depths,
                    &lrs,
                    &l2s,
                    max_trees.max(1),
                    early_stopping_rounds,
                    min_child_samples.max(1),
                    subsample,
                    colsample_bytree,
                    cv_folds,
                    screen_k,
                    mb,
                    seed,
                    budget,
                )
            })
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(res)
}

#[pyfunction]
#[pyo3(signature = (
    x_train,
    x_test,
    y_train,
    n_trees=150,
    learning_rate=0.05,
    max_depth=3,
    reg_lambda=10.0,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.5,
    screen_k=16384,
    max_bins=64,
    seed=42,
    threads=0,
    mem_budget_bytes=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gs_gbdt_fit_predict_dense_f64<'py>(
    py: Python<'py>,
    x_train: PyReadonlyArray2<'py, f32>,
    x_test: Option<PyReadonlyArray2<'py, f32>>,
    y_train: PyReadonlyArray1<'py, f64>,
    n_trees: usize,
    learning_rate: f64,
    max_depth: usize,
    reg_lambda: f64,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    screen_k: usize,
    max_bins: usize,
    seed: u64,
    threads: usize,
    mem_budget_bytes: Option<usize>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    usize,
    String,
)> {
    let tr_shape = x_train.shape();
    if tr_shape.len() != 2 {
        return Err(PyValueError::new_err("x_train must be a 2D float32 array"));
    }
    let m = tr_shape[0];
    let n_tr = tr_shape[1];
    if n_tr == 0 {
        return Err(PyValueError::new_err(
            "x_train must have at least 1 training sample",
        ));
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 || learning_rate > 1.0 {
        return Err(PyValueError::new_err("learning_rate must be in (0, 1]"));
    }
    if !reg_lambda.is_finite() || reg_lambda < 0.0 {
        return Err(PyValueError::new_err("reg_lambda must be >= 0"));
    }

    let x_tr_cow = borrow_or_copy_f32_2d_row_major(&x_train);
    let x_tr_slice: &[f32] = x_tr_cow.as_ref();
    let (x_te_cow, n_te) = match x_test.as_ref() {
        Some(xt) => {
            let s = xt.shape();
            if s.len() != 2 {
                return Err(PyValueError::new_err("x_test must be a 2D float32 array"));
            }
            if s[1] == 0 {
                (None, 0usize)
            } else {
                if s[0] != m {
                    return Err(PyValueError::new_err(format!(
                        "x_test marker count ({}) != x_train marker count ({m})",
                        s[0]
                    )));
                }
                (Some(borrow_or_copy_f32_2d_row_major(xt)), s[1])
            }
        }
        None => (None, 0usize),
    };
    let x_te_slice: Option<&[f32]> = x_te_cow.as_deref();

    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    validate_finite_y_train_gbdt(y_tr)?;
    if y_tr.len() != n_tr {
        return Err(PyValueError::new_err(
            "y_train length must equal x_train.shape[1]",
        ));
    }
    let budget = resolve_dense_gbdt_mem_budget_bytes(mem_budget_bytes)
        .map_err(PyValueError::new_err)?;
    let mb = if max_bins == 0 {
        DEFAULT_DENSE_GBDT_MAX_BINS
    } else {
        max_bins.clamp(2, 254)
    };

    let pool = get_cached_pool(threads)?;
    let (yhat_tr, yhat_te, used_rows, used_imp, y_mean, trees_used, backend_tag) = py
        .detach(|| {
            run_with_pool(&pool, || -> Result<_, String> {
                let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
                if m == 0 || n_tr < 2 || n_trees == 0 {
                    return Ok((
                        vec![y_mean; n_tr],
                        vec![y_mean; n_te],
                        Vec::new(),
                        Vec::new(),
                        y_mean,
                        0usize,
                        "rust_dense_hist_gbdt".to_string(),
                    ));
                }
                let k_cap = resolve_dense_gbdt_screen_cap(screen_k, n_tr, m, mb, budget)?;
                let all_tr: Vec<usize> = (0..n_tr).collect();
                let feats = screen_dense_features_for_subset(x_tr_slice, m, n_tr, &all_tr, y_tr, k_cap);
                let ds = QuantileBinnedDataset::from_dense_subset(
                    x_tr_slice,
                    n_tr,
                    &feats,
                    &all_tr,
                    None,
                    mb,
                );
                let eff_min_child = min_child_samples.min((n_tr / 4).max(1)).max(1);
                let params = DenseGbdtParams {
                    n_trees,
                    learning_rate,
                    max_depth: max_depth.clamp(1, 6),
                    reg_lambda,
                    min_child_samples: eff_min_child,
                    subsample,
                    colsample_bytree,
                    early_stopping_rounds: 0,
                };
                let fit = fit_dense_gbdt_ensemble(&ds, y_tr, None, params, seed, true);
                let (used_rows, used_imp) = summarize_used_features(&fit.trees);
                let yhat_te = predict_dense_test(
                    &fit.trees,
                    fit.y_mean,
                    learning_rate,
                    x_te_slice,
                    n_te,
                );
                Ok((
                    fit.yhat_fit,
                    yhat_te,
                    used_rows,
                    used_imp,
                    fit.y_mean,
                    fit.trees.len(),
                    "rust_dense_hist_gbdt".to_string(),
                ))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(used_rows)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(used_imp)).into_bound(),
        y_mean,
        trees_used,
        backend_tag,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    x_train,
    x_test,
    y_train,
    max_depth_grid=None,
    lr_grid=None,
    l2_grid=None,
    max_trees=300,
    early_stopping_rounds=25,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.5,
    cv_folds=5,
    screen_k=16384,
    max_bins=64,
    seed=42,
    threads=0,
    mem_budget_bytes=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gs_gbdt_tune_and_fit_predict_dense_f64<'py>(
    py: Python<'py>,
    x_train: PyReadonlyArray2<'py, f32>,
    x_test: Option<PyReadonlyArray2<'py, f32>>,
    y_train: PyReadonlyArray1<'py, f64>,
    max_depth_grid: Option<Vec<usize>>,
    lr_grid: Option<Vec<f64>>,
    l2_grid: Option<Vec<f64>>,
    max_trees: usize,
    early_stopping_rounds: usize,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    cv_folds: usize,
    screen_k: usize,
    max_bins: usize,
    seed: u64,
    threads: usize,
    mem_budget_bytes: Option<usize>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    usize,
    f64,
    usize,
    f64,
    f64,
    String,
)> {
    let tr_shape = x_train.shape();
    if tr_shape.len() != 2 {
        return Err(PyValueError::new_err("x_train must be a 2D float32 array"));
    }
    let m = tr_shape[0];
    let n_tr = tr_shape[1];
    let x_tr_cow = borrow_or_copy_f32_2d_row_major(&x_train);
    let x_tr_slice: &[f32] = x_tr_cow.as_ref();
    let (x_te_cow, n_te) = match x_test.as_ref() {
        Some(xt) => {
            let s = xt.shape();
            if s.len() != 2 {
                return Err(PyValueError::new_err("x_test must be a 2D float32 array"));
            }
            if s[1] == 0 {
                (None, 0usize)
            } else {
                if s[0] != m {
                    return Err(PyValueError::new_err(format!(
                        "x_test marker count ({}) != x_train marker count ({m})",
                        s[0]
                    )));
                }
                (Some(borrow_or_copy_f32_2d_row_major(xt)), s[1])
            }
        }
        None => (None, 0usize),
    };
    let x_te_slice: Option<&[f32]> = x_te_cow.as_deref();

    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    validate_finite_y_train_gbdt(y_tr)?;
    if y_tr.len() != n_tr || n_tr < 4 {
        return Err(PyValueError::new_err(
            "GBDT dense tune+fit requires y_train length == x_train.shape[1] >= 4",
        ));
    }

    let depths: Vec<usize> = max_depth_grid
        .unwrap_or_else(|| vec![2, 3, 4])
        .into_iter()
        .filter(|&d| (1..=6).contains(&d))
        .collect();
    let lrs: Vec<f64> = lr_grid
        .unwrap_or_else(|| vec![0.03, 0.06])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .collect();
    let l2s: Vec<f64> = l2_grid
        .unwrap_or_else(|| vec![5.0, 20.0])
        .into_iter()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if depths.is_empty() || lrs.is_empty() || l2s.is_empty() {
        return Err(PyValueError::new_err("GBDT tuning grids must be non-empty"));
    }
    let budget = resolve_dense_gbdt_mem_budget_bytes(mem_budget_bytes)
        .map_err(PyValueError::new_err)?;
    let mb = if max_bins == 0 {
        DEFAULT_DENSE_GBDT_MAX_BINS
    } else {
        max_bins.clamp(2, 254)
    };

    let pool = get_cached_pool(threads)?;
    let (
        yhat_tr,
        yhat_te,
        used_rows,
        used_imp,
        y_mean,
        best_trees,
        best_lr,
        best_depth,
        best_l2,
        best_r2,
        backend_tag,
    ) = py
        .detach(|| {
            run_with_pool(&pool, || -> Result<_, String> {
                let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
                if m == 0 {
                    return Ok((
                        vec![y_mean; n_tr],
                        vec![y_mean; n_te],
                        Vec::new(),
                        Vec::new(),
                        y_mean,
                        max_trees.min(50).max(1),
                        lrs[0],
                        depths[0],
                        l2s[0],
                        0.0_f64,
                        "rust_dense_hist_gbdt".to_string(),
                    ));
                }

                let (best_trees, best_lr, best_depth, best_l2, best_r2, _best_p, _best_rmse) =
                    run_dense_gbdt_inner_cv(
                        x_tr_slice,
                        m,
                        n_tr,
                        y_tr,
                        &depths,
                        &lrs,
                        &l2s,
                        max_trees.max(1),
                        early_stopping_rounds,
                        min_child_samples.max(1),
                        subsample,
                        colsample_bytree,
                        cv_folds,
                        screen_k,
                        mb,
                        seed,
                        budget,
                    )?;

                let k_cap = resolve_dense_gbdt_screen_cap(screen_k, n_tr, m, mb, budget)?;
                let all_tr: Vec<usize> = (0..n_tr).collect();
                let feats = screen_dense_features_for_subset(x_tr_slice, m, n_tr, &all_tr, y_tr, k_cap);
                let ds = QuantileBinnedDataset::from_dense_subset(
                    x_tr_slice,
                    n_tr,
                    &feats,
                    &all_tr,
                    None,
                    mb,
                );
                let eff_min_child = min_child_samples.min((n_tr / 4).max(1)).max(1);
                let params = DenseGbdtParams {
                    n_trees: best_trees,
                    learning_rate: best_lr,
                    max_depth: best_depth,
                    reg_lambda: best_l2,
                    min_child_samples: eff_min_child,
                    subsample,
                    colsample_bytree,
                    early_stopping_rounds: 0,
                };
                let fit = fit_dense_gbdt_ensemble(&ds, y_tr, None, params, seed, true);
                let (used_rows, used_imp) = summarize_used_features(&fit.trees);
                let yhat_te =
                    predict_dense_test(&fit.trees, fit.y_mean, best_lr, x_te_slice, n_te);

                Ok((
                    fit.yhat_fit,
                    yhat_te,
                    used_rows,
                    used_imp,
                    fit.y_mean,
                    best_trees,
                    best_lr,
                    best_depth,
                    best_l2,
                    best_r2,
                    "rust_dense_hist_gbdt".to_string(),
                ))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(used_rows)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(used_imp)).into_bound(),
        y_mean,
        best_trees,
        best_lr,
        best_depth,
        best_l2,
        best_r2,
        backend_tag,
    ))
}

fn flatten_dense_gbdt_trees(
    trees: &[DenseGbdtTree],
) -> (
    Vec<i32>,
    Vec<u8>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<f64>,
    Vec<f32>,
    Vec<u8>,
) {
    let total_nodes: usize = trees.iter().map(|t| t.nodes.len()).sum();
    let mut tree_offsets = Vec::with_capacity(trees.len() + 1);
    let mut node_is_leaf = Vec::with_capacity(total_nodes);
    let mut node_feat = Vec::with_capacity(total_nodes);
    let mut node_left = Vec::with_capacity(total_nodes);
    let mut node_right = Vec::with_capacity(total_nodes);
    let mut node_value = Vec::with_capacity(total_nodes);
    let mut node_threshold = Vec::with_capacity(total_nodes);
    let mut node_missing_left = Vec::with_capacity(total_nodes);

    tree_offsets.push(0i32);
    for tr in trees {
        for nd in &tr.nodes {
            node_is_leaf.push(u8::from(nd.is_leaf));
            if nd.is_leaf {
                node_feat.push(-1i32);
                node_left.push(0i32);
                node_right.push(0i32);
                node_value.push(nd.value);
                node_threshold.push(0.0_f32);
                node_missing_left.push(0u8);
            } else {
                node_feat.push(nd.orig_feat as i32);
                node_left.push(nd.left as i32);
                node_right.push(nd.right as i32);
                node_value.push(0.0);
                node_threshold.push(nd.threshold);
                node_missing_left.push(u8::from(nd.missing_goes_left));
            }
        }
        tree_offsets.push(node_is_leaf.len() as i32);
    }
    (
        tree_offsets,
        node_is_leaf,
        node_feat,
        node_left,
        node_right,
        node_value,
        node_threshold,
        node_missing_left,
    )
}

#[pyfunction]
#[pyo3(signature = (
    x_train,
    x_test,
    y_train,
    n_trees=150,
    learning_rate=0.05,
    max_depth=3,
    reg_lambda=10.0,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.5,
    screen_k=16384,
    max_bins=64,
    seed=42,
    threads=0,
    mem_budget_bytes=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gs_gbdt_fit_export_dense_f64<'py>(
    py: Python<'py>,
    x_train: PyReadonlyArray2<'py, f32>,
    x_test: Option<PyReadonlyArray2<'py, f32>>,
    y_train: PyReadonlyArray1<'py, f64>,
    n_trees: usize,
    learning_rate: f64,
    max_depth: usize,
    reg_lambda: f64,
    min_child_samples: usize,
    subsample: f64,
    colsample_bytree: f64,
    screen_k: usize,
    max_bins: usize,
    seed: u64,
    threads: usize,
    mem_budget_bytes: Option<usize>,
) -> PyResult<(
    (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        f64,
        usize,
        String,
    ),
    (
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<u8>>,
    ),
)> {
    let tr_shape = x_train.shape();
    if tr_shape.len() != 2 {
        return Err(PyValueError::new_err("x_train must be a 2D float32 array"));
    }
    let m = tr_shape[0];
    let n_tr = tr_shape[1];
    if n_tr == 0 {
        return Err(PyValueError::new_err(
            "x_train must have at least 1 training sample",
        ));
    }
    if !learning_rate.is_finite() || learning_rate <= 0.0 || learning_rate > 1.0 {
        return Err(PyValueError::new_err("learning_rate must be in (0, 1]"));
    }
    if !reg_lambda.is_finite() || reg_lambda < 0.0 {
        return Err(PyValueError::new_err("reg_lambda must be >= 0"));
    }

    let x_tr_cow = borrow_or_copy_f32_2d_row_major(&x_train);
    let x_tr_slice: &[f32] = x_tr_cow.as_ref();
    let (x_te_cow, n_te) = match x_test.as_ref() {
        Some(xt) => {
            let s = xt.shape();
            if s.len() != 2 {
                return Err(PyValueError::new_err("x_test must be a 2D float32 array"));
            }
            if s[1] == 0 {
                (None, 0usize)
            } else {
                if s[0] != m {
                    return Err(PyValueError::new_err(format!(
                        "x_test marker count ({}) != x_train marker count ({m})",
                        s[0]
                    )));
                }
                (Some(borrow_or_copy_f32_2d_row_major(xt)), s[1])
            }
        }
        None => (None, 0usize),
    };
    let x_te_slice: Option<&[f32]> = x_te_cow.as_deref();

    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    validate_finite_y_train_gbdt(y_tr)?;
    if y_tr.len() != n_tr {
        return Err(PyValueError::new_err(
            "y_train length must equal x_train.shape[1]",
        ));
    }
    let budget =
        resolve_dense_gbdt_mem_budget_bytes(mem_budget_bytes).map_err(PyValueError::new_err)?;
    let mb = if max_bins == 0 {
        DEFAULT_DENSE_GBDT_MAX_BINS
    } else {
        max_bins.clamp(2, 254)
    };

    let pool = get_cached_pool(threads)?;
    let (
        yhat_tr,
        yhat_te,
        used_rows,
        used_imp,
        y_mean,
        trees_used,
        backend_tag,
        tree_offsets,
        node_is_leaf,
        node_feat,
        node_left,
        node_right,
        node_value,
        node_threshold,
        node_missing_left,
    ) = py
        .detach(|| {
            run_with_pool(&pool, || -> Result<_, String> {
                let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
                if m == 0 || n_tr < 2 || n_trees == 0 {
                    return Ok((
                        vec![y_mean; n_tr],
                        vec![y_mean; n_te],
                        Vec::new(),
                        Vec::new(),
                        y_mean,
                        0usize,
                        "rust_dense_hist_gbdt".to_string(),
                        vec![0i32],
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                    ));
                }
                let k_cap = resolve_dense_gbdt_screen_cap(screen_k, n_tr, m, mb, budget)?;
                let all_tr: Vec<usize> = (0..n_tr).collect();
                let feats =
                    screen_dense_features_for_subset(x_tr_slice, m, n_tr, &all_tr, y_tr, k_cap);
                let ds = QuantileBinnedDataset::from_dense_subset(
                    x_tr_slice,
                    n_tr,
                    &feats,
                    &all_tr,
                    None,
                    mb,
                );
                let eff_min_child = min_child_samples.min((n_tr / 4).max(1)).max(1);
                let params = DenseGbdtParams {
                    n_trees,
                    learning_rate,
                    max_depth: max_depth.clamp(1, 6),
                    reg_lambda,
                    min_child_samples: eff_min_child,
                    subsample,
                    colsample_bytree,
                    early_stopping_rounds: 0,
                };
                let fit = fit_dense_gbdt_ensemble(&ds, y_tr, None, params, seed, true);
                let (used_rows, used_imp) = summarize_used_features(&fit.trees);
                let yhat_te =
                    predict_dense_test(&fit.trees, fit.y_mean, learning_rate, x_te_slice, n_te);
                let (
                    tree_offsets,
                    node_is_leaf,
                    node_feat,
                    node_left,
                    node_right,
                    node_value,
                    node_threshold,
                    node_missing_left,
                ) = flatten_dense_gbdt_trees(&fit.trees);
                Ok((
                    fit.yhat_fit,
                    yhat_te,
                    used_rows,
                    used_imp,
                    fit.y_mean,
                    fit.trees.len(),
                    "rust_dense_hist_gbdt".to_string(),
                    tree_offsets,
                    node_is_leaf,
                    node_feat,
                    node_left,
                    node_right,
                    node_value,
                    node_threshold,
                    node_missing_left,
                ))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        (
            PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(used_rows)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(used_imp)).into_bound(),
            y_mean,
            trees_used,
            backend_tag,
        ),
        (
            PyArray1::from_owned_array(py, Array1::from_vec(tree_offsets)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_is_leaf)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_feat)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_left)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_right)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_value)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_threshold)).into_bound(),
            PyArray1::from_owned_array(py, Array1::from_vec(node_missing_left)).into_bound(),
        ),
    ))
}

#[allow(clippy::too_many_arguments)]
fn predict_exported_gbdt_trees_impl(
    x_new: &[f32],
    m: usize,
    n_new: usize,
    y_mean: f64,
    learning_rate: f64,
    is_packed_mask: bool,
    tree_offsets: &[i32],
    node_is_leaf: &[u8],
    node_feat: &[i32],
    node_left: &[i32],
    node_right: &[i32],
    node_value: &[f64],
    node_threshold: &[f32],
    node_missing_left: &[u8],
    node_dosage_mask: &[u8],
) -> Result<Vec<f64>, String> {
    if n_new == 0 {
        return Ok(Vec::new());
    }
    if tree_offsets.len() < 2 {
        return Ok(vec![y_mean; n_new]);
    }
    let total_nodes = node_is_leaf.len();
    if node_feat.len() != total_nodes
        || node_left.len() != total_nodes
        || node_right.len() != total_nodes
        || node_value.len() != total_nodes
    {
        return Err("Exported GBDT node arrays have inconsistent lengths".to_string());
    }
    if is_packed_mask {
        if node_dosage_mask.len() != total_nodes {
            return Err("Exported packed GBDT missing node_dosage_mask".to_string());
        }
    } else if node_threshold.len() != total_nodes || node_missing_left.len() != total_nodes {
        return Err(
            "Exported dense GBDT missing node_threshold or node_missing_left".to_string(),
        );
    }

    let n_trees = tree_offsets.len() - 1;
    for t in 0..n_trees {
        let s = tree_offsets[t];
        let e = tree_offsets[t + 1];
        if s < 0 || e < s || (e as usize) > total_nodes {
            return Err(format!(
                "Invalid exported GBDT tree_offsets[{t}] = ({s}, {e}) for total_nodes={total_nodes}"
            ));
        }
        let tree_len = (e - s) as usize;
        for local_i in 0..tree_len {
            let g = (s as usize) + local_i;
            if node_is_leaf[g] == 0 {
                let f = node_feat[g];
                let l = node_left[g];
                let r = node_right[g];
                if f < 0 || (f as usize) >= m {
                    return Err(format!(
                        "Exported GBDT split feature {f} out of bounds for n_markers={m}"
                    ));
                }
                if l < 0 || (l as usize) >= tree_len || r < 0 || (r as usize) >= tree_len {
                    return Err(format!(
                        "Exported GBDT child index out of bounds in tree {t}: left={l}, right={r}, tree_len={tree_len}"
                    ));
                }
                if (l as usize) <= local_i || (r as usize) <= local_i {
                    return Err(format!(
                        "Exported GBDT non-DAG child reference in tree {t} node {local_i}: left={l}, right={r}"
                    ));
                }
            }
        }
    }

    let preds: Vec<f64> = (0..n_new)
        .into_par_iter()
        .map(|i| {
            let mut acc = y_mean;
            for t in 0..n_trees {
                let base = tree_offsets[t] as usize;
                let end = tree_offsets[t + 1] as usize;
                let tree_len = end - base;
                if tree_len == 0 {
                    continue;
                }
                let mut local_idx = 0usize;
                for _step in 0..tree_len {
                    let g = base + local_idx;
                    if node_is_leaf[g] != 0 {
                        acc += learning_rate * node_value[g];
                        break;
                    }
                    let f = node_feat[g] as usize;
                    let v = x_new[f * n_new + i];
                    let go_left = if is_packed_mask {
                        let mask = node_dosage_mask[g];
                        let bit = if !v.is_finite() {
                            3u8
                        } else {
                            v.round().clamp(0.0, 2.0) as u8
                        };
                        ((mask >> bit) & 1) != 0
                    } else if !v.is_finite() {
                        node_missing_left[g] != 0
                    } else {
                        v <= node_threshold[g]
                    };
                    local_idx = if go_left {
                        node_left[g] as usize
                    } else {
                        node_right[g] as usize
                    };
                }
            }
            acc
        })
        .collect();
    Ok(preds)
}

/// Fast Rayon-parallel predictor for exported native `.jxmodel` GBDT trees
/// (supporting both `"dense_threshold"` and `"packed_dosage_mask"` modes).
#[pyfunction]
#[pyo3(signature = (
    x_new,
    y_mean,
    learning_rate,
    tree_mode,
    tree_offsets,
    node_is_leaf,
    node_feat,
    node_left,
    node_right,
    node_value,
    node_threshold=None,
    node_missing_left=None,
    node_dosage_mask=None,
    threads=0
))]
#[allow(clippy::too_many_arguments)]
pub fn gs_gbdt_predict_exported_f64<'py>(
    py: Python<'py>,
    x_new: PyReadonlyArray2<'py, f32>,
    y_mean: f64,
    learning_rate: f64,
    tree_mode: String,
    tree_offsets: PyReadonlyArray1<'py, i32>,
    node_is_leaf: PyReadonlyArray1<'py, u8>,
    node_feat: PyReadonlyArray1<'py, i32>,
    node_left: PyReadonlyArray1<'py, i32>,
    node_right: PyReadonlyArray1<'py, i32>,
    node_value: PyReadonlyArray1<'py, f64>,
    node_threshold: Option<PyReadonlyArray1<'py, f32>>,
    node_missing_left: Option<PyReadonlyArray1<'py, u8>>,
    node_dosage_mask: Option<PyReadonlyArray1<'py, u8>>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = x_new.shape();
    if shape.len() != 2 {
        return Err(PyValueError::new_err("x_new must be a 2D float32 array"));
    }
    let m = shape[0];
    let n_new = shape[1];
    let is_packed_mask = match tree_mode.trim() {
        "packed_dosage_mask" => true,
        "dense_threshold" => false,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unsupported GBDT tree_mode: {other:?}"
            )));
        }
    };
    let x_cow = borrow_or_copy_f32_2d_row_major(&x_new);
    let x_slice: &[f32] = x_cow.as_ref();
    let offsets = tree_offsets
        .as_slice()
        .map_err(|_| PyValueError::new_err("tree_offsets must be contiguous int32"))?;
    let is_leaf = node_is_leaf
        .as_slice()
        .map_err(|_| PyValueError::new_err("node_is_leaf must be contiguous uint8"))?;
    let feat = node_feat
        .as_slice()
        .map_err(|_| PyValueError::new_err("node_feat must be contiguous int32"))?;
    let left = node_left
        .as_slice()
        .map_err(|_| PyValueError::new_err("node_left must be contiguous int32"))?;
    let right = node_right
        .as_slice()
        .map_err(|_| PyValueError::new_err("node_right must be contiguous int32"))?;
    let val = node_value
        .as_slice()
        .map_err(|_| PyValueError::new_err("node_value must be contiguous float64"))?;
    let thresh: &[f32] = match node_threshold.as_ref() {
        Some(a) => a
            .as_slice()
            .map_err(|_| PyValueError::new_err("node_threshold must be contiguous float32"))?,
        None => &[],
    };
    let miss_l: &[u8] = match node_missing_left.as_ref() {
        Some(a) => a
            .as_slice()
            .map_err(|_| PyValueError::new_err("node_missing_left must be contiguous uint8"))?,
        None => &[],
    };
    let dmask: &[u8] = match node_dosage_mask.as_ref() {
        Some(a) => a
            .as_slice()
            .map_err(|_| PyValueError::new_err("node_dosage_mask must be contiguous uint8"))?,
        None => &[],
    };

    let pool = get_cached_pool(threads)?;
    let preds = py
        .detach(|| {
            run_with_pool(&pool, || {
                predict_exported_gbdt_trees_impl(
                    x_slice,
                    m,
                    n_new,
                    y_mean,
                    learning_rate,
                    is_packed_mask,
                    offsets,
                    is_leaf,
                    feat,
                    left,
                    right,
                    val,
                    thresh,
                    miss_l,
                    dmask,
                )
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok(PyArray1::from_owned_array(py, Array1::from_vec(preds)).into_bound())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_gbdt_quantile_edges_exact_for_discrete_and_continuous() {
        let mut discrete = vec![0.0_f32, 2.0, 1.0, 0.0, 2.0, 1.0];
        let e_disc = build_quantile_edges_f32(&mut discrete, 64);
        assert_eq!(e_disc, vec![0.5_f32, 1.5_f32]);
        assert_eq!(bin_value_f32(0.0, &e_disc), 0);
        assert_eq!(bin_value_f32(1.0, &e_disc), 1);
        assert_eq!(bin_value_f32(2.0, &e_disc), 2);
        assert_eq!(bin_value_f32(f32::NAN, &e_disc), MISSING_BIN);

        let mut cont: Vec<f32> = (0..500).map(|i| (i as f32) * 0.004).collect();
        let e_cont = build_quantile_edges_f32(&mut cont, 16);
        assert!(e_cont.len() <= 15 && e_cont.len() >= 10);
        for w in e_cont.windows(2) {
            assert!(w[1] > w[0]);
        }
    }

    #[test]
    fn dense_gbdt_recovers_continuous_nonlinear_signal_and_no_test_leakage() {
        let m = 40usize;
        let n_tr = 360usize;
        let n_te = 120usize;
        // Purely continuous sub-unit threshold + 2D step interaction (destroyed by 2-bit rounding).
        let signal = |x: &[f32], n: usize, i: usize| -> f64 {
            let a = x[i] as f64;
            let b = x[n + i] as f64;
            let s1 = if a > 0.35 && a < 1.35 { 2.0 } else { -1.5 };
            let s2 = if b > 0.75 { 1.8 } else { -1.2 };
            s1 * s2
        };

        let all_tr: Vec<usize> = (0..n_tr).collect();
        let feats: Vec<usize> = (0..m).collect();
        let params = DenseGbdtParams {
            n_trees: 140,
            learning_rate: 0.06,
            max_depth: 3,
            reg_lambda: 4.0,
            min_child_samples: 10,
            subsample: 0.85,
            colsample_bytree: 0.85,
            early_stopping_rounds: 0,
        };

        for seed_idx in 0u64..5u64 {
            let mut s = 20261214u64.wrapping_add(seed_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut next_u = || -> f32 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 11) as f64) * (2.0 / ((1u64 << 53) as f64))) as f32
            };
            let mut x_tr = vec![0.0_f32; m * n_tr];
            for v in &mut x_tr {
                *v = next_u();
            }
            x_tr[2 * n_tr + 7] = f32::NAN;
            let mut x_te_a = vec![0.0_f32; m * n_te];
            for v in &mut x_te_a {
                *v = next_u();
            }
            x_te_a[2 * n_te + 3] = f32::NAN;

            let y_tr: Vec<f64> = (0..n_tr).map(|i| signal(&x_tr, n_tr, i)).collect();
            let y_te: Vec<f64> = (0..n_te).map(|i| signal(&x_te_a, n_te, i)).collect();

            let ds = QuantileBinnedDataset::from_dense_subset(&x_tr, n_tr, &feats, &all_tr, None, 64);
            let fit = fit_dense_gbdt_ensemble(&ds, &y_tr, None, params, 42 + seed_idx, true);
            let yhat_te = predict_dense_test(
                &fit.trees,
                fit.y_mean,
                params.learning_rate,
                Some(&x_te_a),
                n_te,
            );
            let pear = safe_pearson_f64(&y_te, &yhat_te);
            assert!(
                pear > 0.85,
                "continuous nonlinear test Pearson too low on seed_idx={seed_idx}: {pear}"
            );
        }
    }

    #[test]
    fn dense_gbdt_screen_bounded_topk_matches_exact_full_sort() {
        let m = 256usize;
        let n = 48usize;
        let mut s = 135792468u64;
        let mut next_u = || -> f32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 11) as f64) * (2.0 / ((1u64 << 53) as f64))) as f32
        };
        let mut x = vec![0.0_f32; m * n];
        for v in &mut x {
            *v = next_u();
        }
        // Inject exact duplicate rows (tie-breaking by smaller idx), a constant row, and an all-NaN row.
        let row5: Vec<f32> = x[5 * n..6 * n].to_vec();
        x[17 * n..18 * n].copy_from_slice(&row5);
        x[91 * n..92 * n].copy_from_slice(&row5);
        for v in &mut x[10 * n..11 * n] {
            *v = 1.25;
        }
        for v in &mut x[11 * n..12 * n] {
            *v = f32::NAN;
        }

        let y: Vec<f64> = (0..n)
            .map(|i| 2.0 * (x[5 * n + i] as f64) - 1.5 * (x[20 * n + i] as f64) + 0.1 * (i as f64))
            .collect();
        let sub: Vec<usize> = (0..n).step_by(2).collect();
        let inv_n = 1.0_f64 / (sub.len() as f64);
        let y_mean = sub.iter().map(|&i| y[i]).sum::<f64>() * inv_n;
        let y_sub_c: Vec<f64> = sub.iter().map(|&i| y[i] - y_mean).collect();

        let mut ref_scores: Vec<(usize, f64)> = (0..m)
            .filter_map(|j| {
                let row = &x[j * n..(j + 1) * n];
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for &si in &sub {
                    let v = row[si];
                    if v.is_finite() {
                        sum += v as f64;
                        cnt += 1;
                    }
                }
                if cnt < 2 {
                    return None;
                }
                let mean = sum / (cnt as f64);
                let mut ss = 0.0_f64;
                let mut dot = 0.0_f64;
                for (&si, &yc) in sub.iter().zip(y_sub_c.iter()) {
                    let v = row[si];
                    if v.is_finite() {
                        let d = (v as f64) - mean;
                        ss += d * d;
                        dot += d * yc;
                    }
                }
                let var = ss * inv_n;
                if !var.is_finite() || var <= 1e-12 {
                    return None;
                }
                let score = (dot.abs() / var.sqrt()) * inv_n;
                if score.is_finite() {
                    Some((j, score))
                } else {
                    None
                }
            })
            .collect();
        ref_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        for k_limit in [1usize, 2, 7, 16, 64, m] {
            let mut expected: Vec<usize> = ref_scores
                .iter()
                .take(k_limit)
                .map(|&(j, _)| j)
                .collect();
            expected.sort_unstable();
            let got = screen_dense_features_for_subset(&x, m, n, &sub, &y, k_limit);
            assert_eq!(got, expected, "bounded Top-K mismatch for k_limit={k_limit}");
        }
    }

    #[test]
    fn dense_gbdt_inner_cv_fold_isolated_no_null_leakage() {
        let m = 2_000usize;
        let n = 80usize;
        let mut s = 98765u64;
        let mut next_g = || -> f64 {
            let mut acc = 0.0_f64;
            for _ in 0..6 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                acc += ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
            }
            acc
        };
        let x_tr: Vec<f32> = (0..m * n).map(|_| next_g() as f32).collect();
        let y_tr: Vec<f64> = (0..n).map(|_| next_g()).collect();
        let (_, _, _, _, best_r2, _, _) = run_dense_gbdt_inner_cv(
            &x_tr,
            m,
            n,
            &y_tr,
            &[3],
            &[0.05],
            &[10.0],
            40,
            10,
            10,
            0.8,
            0.5,
            5,
            64,
            32,
            42,
            64 * 1024 * 1024,
        )
        .expect("null inner CV must succeed");
        assert!(
            best_r2 < 0.10,
            "fold-isolated dense GBDT null CV R2 unexpectedly inflated: {best_r2}"
        );
    }

    #[test]
    fn dense_gbdt_fold_binning_and_screening_invariant_to_val_perturbation() {
        let m = 120usize;
        let n = 60usize;
        let mut s = 424242u64;
        let mut next_u = || -> f32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 11) as f64) * (2.0 / ((1u64 << 53) as f64))) as f32
        };
        let x_a: Vec<f32> = (0..m * n).map(|_| next_u()).collect();
        let y_a: Vec<f64> = (0..n).map(|_| next_u() as f64).collect();
        let folds = make_kfold_splits_dense_gbdt(n, 5, 42);
        let (ref f0_tr, ref f0_va) = folds[0];

        // Perturb BOTH X and y on fold 0's validation indices.
        let mut x_b = x_a.clone();
        let mut y_b = y_a.clone();
        for &va_i in f0_va {
            y_b[va_i] += 100.0;
            for j in 0..m {
                x_b[j * n + va_i] += 50.0;
            }
        }

        let feats_a = screen_dense_features_for_subset(&x_a, m, n, f0_tr, &y_a, 24);
        let feats_b = screen_dense_features_for_subset(&x_b, m, n, f0_tr, &y_b, 24);
        assert_eq!(feats_a, feats_b);

        let ds_a = QuantileBinnedDataset::from_dense_subset(&x_a, n, &feats_a, f0_tr, Some(f0_va), 32);
        let ds_b = QuantileBinnedDataset::from_dense_subset(&x_b, n, &feats_b, f0_tr, Some(f0_va), 32);
        assert_eq!(ds_a.edges, ds_b.edges);
        assert_eq!(ds_a.bins_fit, ds_b.bins_fit);
    }

    #[test]
    fn dense_gbdt_rejects_insufficient_memory_budget() {
        let err = resolve_dense_gbdt_screen_cap(1024, 500, 1000, 64, 1024);
        assert!(err.is_err(), "expected Err for 1 KiB budget");
    }

    #[test]
    fn exported_gbdt_predictor_matches_dense_and_packed_modes() {
        // Dense threshold mode: 2 features x 4 samples (row-major m x n)
        // f0: [0.0, 1.0, 2.0, NaN], f1: [0.5, 1.5, 0.2, 1.8]
        let x_dense = vec![0.0_f32, 1.0, 2.0, f32::NAN, 0.5, 1.5, 0.2, 1.8];
        // Single tree: root splits f0 <= 0.5 (missing_left = 1) -> leaf +1.0, else leaf -2.0
        let pred_dense = predict_exported_gbdt_trees_impl(
            &x_dense,
            2,
            4,
            10.0,
            0.5,
            false,
            &[0, 3],
            &[0, 1, 1],
            &[0, -1, -1],
            &[1, -1, -1],
            &[2, -1, -1],
            &[0.0, 1.0, -2.0],
            &[0.5, 0.0, 0.0],
            &[1, 0, 0],
            &[0, 0, 0],
        )
        .expect("dense exported predict");
        // Sample 0 (0.0 <= 0.5 -> +1.0): 10.5
        // Sample 1 (1.0 > 0.5 -> -2.0): 9.0
        // Sample 2 (2.0 > 0.5 -> -2.0): 9.0
        // Sample 3 (NaN -> missing_left=1 -> +1.0): 10.5
        let expected_dense = [10.5, 9.0, 9.0, 10.5];
        for (a, b) in pred_dense.iter().zip(expected_dense.iter()) {
            assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
        }

        // Packed dosage mask mode (bit0=dosage0, bit1=dosage1, bit2=dosage2, bit3=missing)
        // mask = 0b0101 (dosage 0 and dosage 2 go left; dosage 1 and missing go right)
        let pred_packed = predict_exported_gbdt_trees_impl(
            &x_dense,
            2,
            4,
            3.0,
            1.0,
            true,
            &[0, 3],
            &[0, 1, 1],
            &[0, -1, -1],
            &[1, -1, -1],
            &[2, -1, -1],
            &[0.0, 2.0, -1.0],
            &[0.0, 0.0, 0.0],
            &[0, 0, 0],
            &[0b0101, 0, 0],
        )
        .expect("packed exported predict");
        // Sample 0 (0 -> left): 5.0; Sample 1 (1 -> right): 2.0; Sample 2 (2 -> left): 5.0; Sample 3 (NaN -> right): 2.0
        let expected_packed = [5.0, 2.0, 5.0, 2.0];
        for (a, b) in pred_packed.iter().zip(expected_packed.iter()) {
            assert!((a - b).abs() < 1e-12, "got {a}, expected {b}");
        }
    }
}
