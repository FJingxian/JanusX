use nalgebra::{DMatrix, DVector, SymmetricEigen};
use numpy::ndarray::{Array1, Array2};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::BoundObject;
use rayon::prelude::*;

use crate::stats_common::get_cached_pool;

#[inline]
fn run_with_pool<T: Send, F: FnOnce() -> T + Send>(
    pool: &Option<std::sync::Arc<rayon::ThreadPool>>,
    f: F,
) -> T {
    if let Some(tp) = pool {
        tp.install(f)
    } else {
        f()
    }
}

#[inline]
fn check_square_gram(gram: &[f64], n_all: usize) -> Result<(), String> {
    if n_all == 0 {
        return Err("gram matrix must not be empty".to_string());
    }
    let expected = n_all
        .checked_mul(n_all)
        .ok_or_else(|| "gram matrix dimensions overflow".to_string())?;
    if gram.len() != expected {
        return Err(format!(
            "gram matrix size mismatch: len={}, expected {}x{}",
            gram.len(),
            n_all,
            n_all
        ));
    }
    Ok(())
}

#[inline]
fn validate_indices(indices: &[i64], n_all: usize, label: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::with_capacity(indices.len());
    for &idx in indices {
        if idx < 0 || (idx as usize) >= n_all {
            return Err(format!(
                "{label} contains out-of-range index {idx} for n_all={n_all}"
            ));
        }
        out.push(idx as usize);
    }
    Ok(out)
}

#[inline]
fn safe_pearson(y_true: &[f64], y_pred: &[f64]) -> f64 {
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
    let inv = 1.0_f64 / (cnt as f64);
    let mx = sx * inv;
    let my = sy * inv;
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
    if sxx <= 1e-24 || syy <= 1e-24 {
        return 0.0;
    }
    (sxy / (sxx * syy).sqrt()).clamp(-1.0, 1.0)
}

#[inline]
fn safe_r2_and_rmse(y_true: &[f64], y_pred: &[f64]) -> (f64, f64) {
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
            let err = a - b;
            sse += err * err;
            let dy = a - my;
            sst += dy * dy;
        }
    }
    let rmse = (sse / (cnt as f64)).sqrt();
    let r2 = if sst > 1e-24 { 1.0 - sse / sst } else { 0.0 };
    (r2, rmse)
}

/// Exact empirical variance of the standardized matrix Z on subset `tr`:
/// Var(Z_tr) = mean_i(G_ii) - mean_{i,j}(G_ij) since G_ij = (1/m) z_i^T z_j.
pub(crate) fn standardized_entry_variance_from_gram(
    gram: &[f64],
    n_all: usize,
    tr: &[usize],
) -> f64 {
    let n = tr.len();
    if n == 0 {
        return 1.0;
    }
    let mut diag_sum = 0.0_f64;
    let mut all_sum = 0.0_f64;
    for &i in tr {
        let row = &gram[i * n_all..(i + 1) * n_all];
        diag_sum += row[i];
        for &j in tr {
            all_sum += row[j];
        }
    }
    let nf = n as f64;
    let var = (diag_sum / nf) - (all_sum / (nf * nf));
    if var.is_finite() && var > 1e-12 {
        var
    } else {
        1.0
    }
}

/// Build RBF kernel K_tr (n_tr x n_tr) and K_te (n_te x n_tr) from standardized Gram G = (1/m) Z Z^T.
/// `gamma_scaled` = gamma * m, so K_ij = exp(-gamma_scaled * max(0, G_ii + G_jj - 2 G_ij)).
pub(crate) fn build_rbf_kernels_from_gram(
    gram: &[f64],
    n_all: usize,
    tr: &[usize],
    te: &[usize],
    gamma_scaled: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n_tr = tr.len();
    let n_te = te.len();
    let diag_tr: Vec<f64> = tr.iter().map(|&i| gram[i * n_all + i]).collect();
    let diag_te: Vec<f64> = te.iter().map(|&i| gram[i * n_all + i]).collect();

    let mut k_tr = vec![0.0_f64; n_tr * n_tr];
    k_tr.par_chunks_mut(n_tr).enumerate().for_each(|(r, out_row)| {
        let gi = tr[r];
        let g_row = &gram[gi * n_all..(gi + 1) * n_all];
        let di = diag_tr[r];
        for c in 0..n_tr {
            let d2 = (di + diag_tr[c] - 2.0 * g_row[tr[c]]).max(0.0);
            out_row[c] = (-gamma_scaled * d2).exp();
        }
        out_row[r] = 1.0;
    });

    let mut k_te = vec![0.0_f64; n_te * n_tr];
    if n_te > 0 && n_tr > 0 {
        k_te.par_chunks_mut(n_tr).enumerate().for_each(|(r, out_row)| {
            let gi = te[r];
            let g_row = &gram[gi * n_all..(gi + 1) * n_all];
            let di = diag_te[r];
            for c in 0..n_tr {
                let d2 = (di + diag_tr[c] - 2.0 * g_row[tr[c]]).max(0.0);
                out_row[c] = (-gamma_scaled * d2).exp();
            }
        });
    }

    (k_tr, k_te)
}

/// Fit exact Kernel Ridge Regression on precomputed RBF kernel K_tr and predict on K_te.
/// Returns (yhat_train, yhat_test, dual_coef, y_mean).
fn fit_predict_krr_from_kernels(
    k_tr: &[f64],
    k_te: &[f64],
    y_tr: &[f64],
    n_tr: usize,
    n_te: usize,
    alpha: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, f64), String> {
    if n_tr == 0 {
        return Err("KRR requires at least 1 training sample".to_string());
    }
    let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
    let mut y_c = DVector::from_fn(n_tr, |i, _| y_tr[i] - y_mean);

    // Solve (K_tr + alpha * I) c = y_c using Cholesky with SymmetricEigen fallback.
    let mut a_mat = DMatrix::from_row_slice(n_tr, n_tr, k_tr);
    let reg = alpha.max(1e-12);
    for i in 0..n_tr {
        a_mat[(i, i)] += reg;
    }

    let coef: DVector<f64> = if let Some(chol) = a_mat.clone().cholesky() {
        chol.solve(&y_c)
    } else {
        let k_sym = DMatrix::from_row_slice(n_tr, n_tr, k_tr);
        let eig = SymmetricEigen::new(k_sym);
        let qty = eig.eigenvectors.tr_mul(&y_c);
        let scaled = DVector::from_fn(n_tr, |i, _| {
            let ev = eig.eigenvalues[i].max(0.0);
            qty[i] / (ev + reg)
        });
        &eig.eigenvectors * scaled
    };
    let _ = &mut y_c;

    let coef_slice = coef.as_slice();
    let mut yhat_tr = vec![0.0_f64; n_tr];
    for r in 0..n_tr {
        let row = &k_tr[r * n_tr..(r + 1) * n_tr];
        let mut acc = y_mean;
        for c in 0..n_tr {
            acc += row[c] * coef_slice[c];
        }
        yhat_tr[r] = acc;
    }

    let mut yhat_te = vec![0.0_f64; n_te];
    for r in 0..n_te {
        let row = &k_te[r * n_tr..(r + 1) * n_tr];
        let mut acc = y_mean;
        for c in 0..n_tr {
            acc += row[c] * coef_slice[c];
        }
        yhat_te[r] = acc;
    }

    Ok((yhat_tr, yhat_te, coef_slice.to_vec(), y_mean))
}

/// Deterministic K-fold split (shuffled with LCG seeded by `seed`).
fn make_kfold_splits(n: usize, n_splits: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let k = n_splits.clamp(2, n.max(2));
    let mut order: Vec<usize> = (0..n).collect();
    // Fisher-Yates shuffle with splitmix64 PRNG for deterministic reproducibility
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let next_u64 = |s: &mut u64| -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..n).rev() {
        let j = (next_u64(&mut state) as usize) % (i + 1);
        order.swap(i, j);
    }

    let base = n / k;
    let rem = n % k;
    let mut folds = Vec::with_capacity(k);
    let mut start = 0usize;
    for f in 0..k {
        let sz = base + usize::from(f < rem);
        let end = start + sz;
        let va: Vec<usize> = order[start..end].to_vec();
        let mut tr = Vec::with_capacity(n - sz);
        tr.extend_from_slice(&order[..start]);
        tr.extend_from_slice(&order[end..]);
        folds.push((tr, va));
        start = end;
    }
    folds
}

/// Evaluate a list of (gamma_scaled, alphas) on K-fold inner CV using exact eigendecomposition
/// reused across all alphas for each (fold, gamma_scaled).
fn eval_krr_grid_cv(
    gram: &[f64],
    n_all: usize,
    tr_global: &[usize],
    y_tr: &[f64],
    folds: &[(Vec<usize>, Vec<usize>)],
    gammas: &[f64],
    alphas: &[f64],
) -> (f64, f64, f64, f64, f64) {
    let n_tr = tr_global.len();
    let n_gammas = gammas.len();
    let n_alphas = alphas.len();
    let n_folds = folds.len();

    // Flatten (gamma_idx, fold_idx) work items for parallel execution
    let tasks: Vec<(usize, usize)> = (0..n_gammas)
        .flat_map(|gi| (0..n_folds).map(move |fi| (gi, fi)))
        .collect();

    // For each (gamma_idx, fold_idx), compute validation predictions for every alpha
    let fold_preds: Vec<(usize, usize, Vec<Vec<f64>>)> = tasks
        .par_iter()
        .map(|&(gi, fi)| {
            let gamma_s = gammas[gi];
            let (ref f_tr_loc, ref f_va_loc) = folds[fi];
            let n_ftr = f_tr_loc.len();
            let n_fva = f_va_loc.len();
            let f_tr_glob: Vec<usize> = f_tr_loc.iter().map(|&i| tr_global[i]).collect();
            let f_va_glob: Vec<usize> = f_va_loc.iter().map(|&i| tr_global[i]).collect();

            let (k_ftr, k_fva) =
                build_rbf_kernels_from_gram(gram, n_all, &f_tr_glob, &f_va_glob, gamma_s);
            let y_mean = f_tr_loc.iter().map(|&i| y_tr[i]).sum::<f64>() / (n_ftr as f64);
            let y_c = DVector::from_fn(n_ftr, |i, _| y_tr[f_tr_loc[i]] - y_mean);

            let k_mat = DMatrix::from_row_slice(n_ftr, n_ftr, &k_ftr);
            let eig = SymmetricEigen::new(k_mat);
            let qty = eig.eigenvectors.tr_mul(&y_c);
            let k_va_mat = DMatrix::from_row_slice(n_fva, n_ftr, &k_fva);
            // Precompute K_va * Q once -> shape (n_fva x n_ftr)
            let k_va_q = &k_va_mat * &eig.eigenvectors;

            let mut preds_per_alpha = Vec::with_capacity(n_alphas);
            for &alpha in alphas {
                let reg = alpha.max(1e-12);
                let w = DVector::from_fn(n_ftr, |i, _| {
                    let ev = eig.eigenvalues[i].max(0.0);
                    qty[i] / (ev + reg)
                });
                let pred = &k_va_q * w;
                let mut v = Vec::with_capacity(n_fva);
                for r in 0..n_fva {
                    v.push(y_mean + pred[r]);
                }
                preds_per_alpha.push(v);
            }
            (gi, fi, preds_per_alpha)
        })
        .collect();

    // Aggregate out-of-fold predictions per (gamma_idx, alpha_idx)
    let mut oof = vec![vec![vec![0.0_f64; n_tr]; n_alphas]; n_gammas];
    for (gi, fi, preds_per_alpha) in fold_preds {
        let f_va_loc = &folds[fi].1;
        for ai in 0..n_alphas {
            let p = &preds_per_alpha[ai];
            for (k, &loc) in f_va_loc.iter().enumerate() {
                oof[gi][ai][loc] = p[k];
            }
        }
    }

    let mut best_gamma = gammas[0];
    let mut best_alpha = alphas[0];
    let mut best_r2 = f64::NEG_INFINITY;
    let mut best_pearson = f64::NEG_INFINITY;
    let mut best_rmse = f64::INFINITY;

    for gi in 0..n_gammas {
        for ai in 0..n_alphas {
            let pred = &oof[gi][ai];
            let (r2, rmse) = safe_r2_and_rmse(y_tr, pred);
            let pear = safe_pearson(y_tr, pred);
            let score_r2 = if r2.is_finite() { r2 } else { f64::NEG_INFINITY };
            let score_p = if pear.is_finite() { pear } else { f64::NEG_INFINITY };
            let better = (score_p > best_pearson + 1e-12)
                || ((score_p - best_pearson).abs() <= 1e-12 && score_r2 > best_r2 + 1e-12)
                || ((score_p - best_pearson).abs() <= 1e-12
                    && (score_r2 - best_r2).abs() <= 1e-12
                    && rmse < best_rmse);
            if better {
                best_gamma = gammas[gi];
                best_alpha = alphas[ai];
                best_r2 = score_r2;
                best_pearson = score_p;
                best_rmse = rmse;
            }
        }
    }

    (best_gamma, best_alpha, best_r2, best_pearson, best_rmse)
}

/// Center train Gram K_tr (n_tr x n_tr) and cross Gram K_te (n_te x n_tr) in feature space.
/// Returns (K_tr_centered, K_te_centered, r_tr, k_bar).
fn center_gram_train_test(
    gram: &[f64],
    n_all: usize,
    tr: &[usize],
    te: &[usize],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let n_tr = tr.len();
    let n_te = te.len();
    let inv_n = 1.0_f64 / (n_tr as f64);

    let mut k_tr = vec![0.0_f64; n_tr * n_tr];
    let mut r_tr = vec![0.0_f64; n_tr];
    for r in 0..n_tr {
        let g_row = &gram[tr[r] * n_all..(tr[r] + 1) * n_all];
        let mut s = 0.0_f64;
        for c in 0..n_tr {
            let v = g_row[tr[c]];
            k_tr[r * n_tr + c] = v;
            s += v;
        }
        r_tr[r] = s * inv_n;
    }
    let k_bar = r_tr.iter().copied().sum::<f64>() * inv_n;

    for r in 0..n_tr {
        let rr = r_tr[r];
        let row = &mut k_tr[r * n_tr..(r + 1) * n_tr];
        for c in 0..n_tr {
            row[c] = row[c] - rr - r_tr[c] + k_bar;
        }
    }

    let mut k_te = vec![0.0_f64; n_te * n_tr];
    for r in 0..n_te {
        let g_row = &gram[te[r] * n_all..(te[r] + 1) * n_all];
        let mut s = 0.0_f64;
        for c in 0..n_tr {
            let v = g_row[tr[c]];
            k_te[r * n_tr + c] = v;
            s += v;
        }
        let r_te_i = s * inv_n;
        let row = &mut k_te[r * n_tr..(r + 1) * n_tr];
        for c in 0..n_tr {
            row[c] = row[c] - r_te_i - r_tr[c] + k_bar;
        }
    }

    (k_tr, k_te, r_tr, k_bar)
}

/// Core Kernel PLS (Rosipal & Trejo 2001) on centered K_tr (n x n) and y_tr (n).
/// Computes dual coefficients alpha_k for every component count k in 1..=max_components
/// (or up to early stop when ||t|| is negligible).
/// Returns (alphas_by_k, y_mean) where each alpha_k has length n_tr.
fn kernel_pls_path_from_centered_gram(
    k_tr_centered: &[f64],
    y_tr: &[f64],
    n_tr: usize,
    max_components: usize,
) -> (Vec<Vec<f64>>, f64) {
    let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr.max(1) as f64);
    if n_tr == 0 || max_components == 0 {
        return (Vec::new(), y_mean);
    }

    let a_cap = max_components.min(n_tr);
    let y_c: Vec<f64> = y_tr.iter().map(|&v| v - y_mean).collect();
    let mut y_cur = y_c.clone();
    let mut k_cur = k_tr_centered.to_vec();

    // Store T (columns t_0..t_{k-1}) and U (columns u_0..u_{k-1})
    let mut t_cols: Vec<Vec<f64>> = Vec::with_capacity(a_cap);
    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(a_cap);
    // Also store K_orig * u_j for fast T^T K_orig U assembly
    let mut ku_cols: Vec<Vec<f64>> = Vec::with_capacity(a_cap);
    let mut ty_vals: Vec<f64> = Vec::with_capacity(a_cap);

    let mut alphas_by_k: Vec<Vec<f64>> = Vec::with_capacity(a_cap);

    for _comp in 0..a_cap {
        let u = y_cur.clone();
        let u_norm2: f64 = u.iter().map(|&v| v * v).sum();
        if !u_norm2.is_finite() || u_norm2 <= 1e-24 {
            break;
        }

        // t = K_cur * u
        let mut t = vec![0.0_f64; n_tr];
        for r in 0..n_tr {
            let row = &k_cur[r * n_tr..(r + 1) * n_tr];
            let mut acc = 0.0_f64;
            for c in 0..n_tr {
                acc += row[c] * u[c];
            }
            t[r] = acc;
        }
        let t_norm = t.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if !t_norm.is_finite() || t_norm <= 1e-12 {
            break;
        }
        let inv_t = 1.0_f64 / t_norm;
        for v in &mut t {
            *v *= inv_t;
        }

        // ku_orig = K_tr_centered * u
        let mut ku_orig = vec![0.0_f64; n_tr];
        for r in 0..n_tr {
            let row = &k_tr_centered[r * n_tr..(r + 1) * n_tr];
            let mut acc = 0.0_f64;
            for c in 0..n_tr {
                acc += row[c] * u[c];
            }
            ku_orig[r] = acc;
        }

        let ty_orig: f64 = t.iter().zip(y_c.iter()).map(|(&a, &b)| a * b).sum();
        t_cols.push(t.clone());
        u_cols.push(u);
        ku_cols.push(ku_orig);
        ty_vals.push(ty_orig);

        // Solve M z = T^T y_c where M_{ij} = t_i^T (K_orig u_j), k x k
        let k = t_cols.len();
        let mut m_mat = DMatrix::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let dot: f64 = t_cols[i]
                    .iter()
                    .zip(ku_cols[j].iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                m_mat[(i, j)] = dot;
            }
        }
        let rhs = DVector::from_column_slice(&ty_vals);
        let z_opt = m_mat.clone().lu().solve(&rhs).or_else(|| {
            let svd = m_mat.svd(true, true);
            svd.solve(&rhs, 1e-12).ok()
        });
        let Some(z) = z_opt else {
            break;
        };

        // alpha = U * z
        let mut alpha = vec![0.0_f64; n_tr];
        for j in 0..k {
            let zj = z[j];
            let uj = &u_cols[j];
            for i in 0..n_tr {
                alpha[i] += zj * uj[i];
            }
        }
        alphas_by_k.push(alpha);

        // Deflate K_cur and y_cur:
        // v = K_cur * t; s = t^T v;
        // K_cur <- K_cur - t v^T - v t^T + s t t^T
        let mut v = vec![0.0_f64; n_tr];
        for r in 0..n_tr {
            let row = &k_cur[r * n_tr..(r + 1) * n_tr];
            let mut acc = 0.0_f64;
            for c in 0..n_tr {
                acc += row[c] * t[c];
            }
            v[r] = acc;
        }
        let s: f64 = t.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
        for r in 0..n_tr {
            let tr_val = t[r];
            let vr_val = v[r];
            let row = &mut k_cur[r * n_tr..(r + 1) * n_tr];
            for c in 0..n_tr {
                row[c] += -tr_val * v[c] - vr_val * t[c] + s * tr_val * t[c];
            }
        }
        let ty_cur: f64 = t.iter().zip(y_cur.iter()).map(|(&a, &b)| a * b).sum();
        for i in 0..n_tr {
            y_cur[i] -= ty_cur * t[i];
        }
    }

    (alphas_by_k, y_mean)
}

#[pyfunction]
#[pyo3(signature = (
    gram,
    train_indices,
    test_indices,
    gamma_scaled,
    threads=0
))]
pub fn gs_rbf_kernel_from_gram_f64<'py>(
    py: Python<'py>,
    gram: PyReadonlyArray2<'py, f64>,
    train_indices: PyReadonlyArray1<'py, i64>,
    test_indices: PyReadonlyArray1<'py, i64>,
    gamma_scaled: f64,
    threads: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, f64)> {
    let shape = gram.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err("gram must be a square 2D float64 array"));
    }
    let n_all = shape[0];
    let gram_slice = gram
        .as_slice()
        .map_err(|_| PyValueError::new_err("gram must be C-contiguous float64"))?;
    check_square_gram(gram_slice, n_all).map_err(PyValueError::new_err)?;
    let tr = validate_indices(
        train_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("train_indices must be contiguous int64"))?,
        n_all,
        "train_indices",
    )
    .map_err(PyValueError::new_err)?;
    let te = validate_indices(
        test_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("test_indices must be contiguous int64"))?,
        n_all,
        "test_indices",
    )
    .map_err(PyValueError::new_err)?;
    if !gamma_scaled.is_finite() || gamma_scaled <= 0.0 {
        return Err(PyValueError::new_err("gamma_scaled must be positive and finite"));
    }

    let n_tr = tr.len();
    let n_te = te.len();
    let pool = get_cached_pool(threads)?;
    let (k_tr, k_te, z_var) = py.detach(|| {
        run_with_pool(&pool, || {
            let z_var = standardized_entry_variance_from_gram(gram_slice, n_all, &tr);
            let (k_tr, k_te) = build_rbf_kernels_from_gram(gram_slice, n_all, &tr, &te, gamma_scaled);
            (k_tr, k_te, z_var)
        })
    });

    let k_tr_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((n_tr, n_tr), k_tr)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    let k_te_arr = PyArray2::from_owned_array(
        py,
        Array2::from_shape_vec((n_te, n_tr), k_te)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )
    .into_bound();
    Ok((k_tr_arr, k_te_arr, z_var))
}

#[pyfunction]
#[pyo3(signature = (
    gram,
    train_indices,
    test_indices,
    y_train,
    gamma_scaled,
    alpha,
    threads=0
))]
pub fn gs_krr_fit_predict_from_gram_f64<'py>(
    py: Python<'py>,
    gram: PyReadonlyArray2<'py, f64>,
    train_indices: PyReadonlyArray1<'py, i64>,
    test_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    gamma_scaled: f64,
    alpha: f64,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
)> {
    let shape = gram.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err("gram must be a square 2D float64 array"));
    }
    let n_all = shape[0];
    let gram_slice = gram
        .as_slice()
        .map_err(|_| PyValueError::new_err("gram must be C-contiguous float64"))?;
    check_square_gram(gram_slice, n_all).map_err(PyValueError::new_err)?;
    let tr = validate_indices(
        train_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("train_indices must be contiguous int64"))?,
        n_all,
        "train_indices",
    )
    .map_err(PyValueError::new_err)?;
    let te = validate_indices(
        test_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("test_indices must be contiguous int64"))?,
        n_all,
        "test_indices",
    )
    .map_err(PyValueError::new_err)?;
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    if y_tr.len() != tr.len() {
        return Err(PyValueError::new_err(format!(
            "y_train length ({}) != train_indices length ({})",
            y_tr.len(),
            tr.len()
        )));
    }
    if !gamma_scaled.is_finite() || gamma_scaled <= 0.0 {
        return Err(PyValueError::new_err("gamma_scaled must be positive and finite"));
    }
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(PyValueError::new_err("alpha must be positive and finite"));
    }

    let pool = get_cached_pool(threads)?;
    let (yhat_tr, yhat_te, coef, y_mean) = py
        .detach(|| -> Result<_, String> {
            run_with_pool(&pool, || {
                let (k_tr, k_te) =
                    build_rbf_kernels_from_gram(gram_slice, n_all, &tr, &te, gamma_scaled);
                fit_predict_krr_from_kernels(&k_tr, &k_te, y_tr, tr.len(), te.len(), alpha)
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(coef)).into_bound(),
        y_mean,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    gram,
    train_indices,
    y_train,
    gamma_grid=None,
    alpha_grid=None,
    cv_folds=5,
    seed=42,
    refine=true,
    threads=0
))]
pub fn gs_krr_cv_tune_from_gram_f64<'py>(
    py: Python<'py>,
    gram: PyReadonlyArray2<'py, f64>,
    train_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    gamma_grid: Option<Vec<f64>>,
    alpha_grid: Option<Vec<f64>>,
    cv_folds: usize,
    seed: u64,
    refine: bool,
    threads: usize,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    let shape = gram.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err("gram must be a square 2D float64 array"));
    }
    let n_all = shape[0];
    let gram_slice = gram
        .as_slice()
        .map_err(|_| PyValueError::new_err("gram must be C-contiguous float64"))?;
    check_square_gram(gram_slice, n_all).map_err(PyValueError::new_err)?;
    let tr = validate_indices(
        train_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("train_indices must be contiguous int64"))?,
        n_all,
        "train_indices",
    )
    .map_err(PyValueError::new_err)?;
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    if y_tr.len() != tr.len() || tr.len() < 4 {
        return Err(PyValueError::new_err(
            "KRR CV tuning requires y_train length == train_indices length >= 4",
        ));
    }

    let gammas: Vec<f64> = gamma_grid
        .unwrap_or_else(|| vec![0.0625, 0.25, 0.5, 1.0, 2.0, 4.0, 16.0])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let alphas: Vec<f64> = alpha_grid
        .unwrap_or_else(|| vec![1e-3, 1e-2, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if gammas.is_empty() || alphas.is_empty() {
        return Err(PyValueError::new_err("gamma_grid and alpha_grid must be non-empty"));
    }

    let pool = get_cached_pool(threads)?;
    let res = py.detach(|| {
        run_with_pool(&pool, || {
            let folds = make_kfold_splits(tr.len(), cv_folds, seed);
            let (mut bg, mut ba, mut br2, mut bp, mut brmse) =
                eval_krr_grid_cv(gram_slice, n_all, &tr, y_tr, &folds, &gammas, &alphas);

            if refine {
                let fine_gammas = vec![
                    (bg * 0.5).max(1e-6),
                    (bg * 0.70710678).max(1e-6),
                    bg,
                    bg * 1.41421356,
                    bg * 2.0,
                ];
                let fine_alphas = vec![
                    (ba * 0.2).max(1e-6),
                    (ba * 0.5).max(1e-6),
                    ba,
                    ba * 2.0,
                    ba * 5.0,
                ];
                let (fg, fa, fr2, fp, frmse) = eval_krr_grid_cv(
                    gram_slice,
                    n_all,
                    &tr,
                    y_tr,
                    &folds,
                    &fine_gammas,
                    &fine_alphas,
                );
                if (fp > bp + 1e-12) || ((fp - bp).abs() <= 1e-12 && fr2 > br2 + 1e-12) {
                    bg = fg;
                    ba = fa;
                    br2 = fr2;
                    bp = fp;
                    brmse = frmse;
                }
            }
            (bg, ba, br2, bp, brmse)
        })
    });

    Ok(res)
}

#[pyfunction]
#[pyo3(signature = (
    gram,
    train_indices,
    test_indices,
    y_train,
    n_components,
    threads=0
))]
pub fn gs_kpls_fit_predict_from_gram_f64<'py>(
    py: Python<'py>,
    gram: PyReadonlyArray2<'py, f64>,
    train_indices: PyReadonlyArray1<'py, i64>,
    test_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    n_components: usize,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    usize,
)> {
    let shape = gram.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err("gram must be a square 2D float64 array"));
    }
    let n_all = shape[0];
    let gram_slice = gram
        .as_slice()
        .map_err(|_| PyValueError::new_err("gram must be C-contiguous float64"))?;
    check_square_gram(gram_slice, n_all).map_err(PyValueError::new_err)?;
    let tr = validate_indices(
        train_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("train_indices must be contiguous int64"))?,
        n_all,
        "train_indices",
    )
    .map_err(PyValueError::new_err)?;
    let te = validate_indices(
        test_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("test_indices must be contiguous int64"))?,
        n_all,
        "test_indices",
    )
    .map_err(PyValueError::new_err)?;
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    if y_tr.len() != tr.len() || tr.is_empty() {
        return Err(PyValueError::new_err(
            "KPLS requires non-empty y_train with length == train_indices length",
        ));
    }
    let n_tr = tr.len();
    let n_te = te.len();
    let n_comp_req = n_components.max(1).min(n_tr);

    let pool = get_cached_pool(threads)?;
    let (yhat_tr, yhat_te, alpha_c, intercept, used_k) = py.detach(|| {
        run_with_pool(&pool, || {
            let (k_tr_c, k_te_c, r_tr, _k_bar) =
                center_gram_train_test(gram_slice, n_all, &tr, &te);
            let (alphas, y_mean) =
                kernel_pls_path_from_centered_gram(&k_tr_c, y_tr, n_tr, n_comp_req);
            let used_k = alphas.len();
            if used_k == 0 {
                return (
                    vec![y_mean; n_tr],
                    vec![y_mean; n_te],
                    vec![0.0_f64; n_tr],
                    y_mean,
                    0usize,
                );
            }
            let alpha = &alphas[used_k - 1];
            let alpha_mean = alpha.iter().copied().sum::<f64>() / (n_tr as f64);
            let alpha_c: Vec<f64> = alpha.iter().map(|&v| v - alpha_mean).collect();
            let intercept =
                y_mean - r_tr.iter().zip(alpha_c.iter()).map(|(&a, &b)| a * b).sum::<f64>();

            let mut yhat_tr = vec![0.0_f64; n_tr];
            for r in 0..n_tr {
                let row = &k_tr_c[r * n_tr..(r + 1) * n_tr];
                let mut acc = y_mean;
                for c in 0..n_tr {
                    acc += row[c] * alpha[c];
                }
                yhat_tr[r] = acc;
            }
            let mut yhat_te = vec![0.0_f64; n_te];
            for r in 0..n_te {
                let row = &k_te_c[r * n_tr..(r + 1) * n_tr];
                let mut acc = y_mean;
                for c in 0..n_tr {
                    acc += row[c] * alpha[c];
                }
                yhat_te[r] = acc;
            }
            (yhat_tr, yhat_te, alpha_c, intercept, used_k)
        })
    });

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(alpha_c)).into_bound(),
        intercept,
        used_k,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    gram,
    train_indices,
    y_train,
    candidate_components=None,
    cv_folds=5,
    seed=42,
    threads=0
))]
pub fn gs_kpls_cv_tune_from_gram_f64<'py>(
    py: Python<'py>,
    gram: PyReadonlyArray2<'py, f64>,
    train_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    candidate_components: Option<Vec<usize>>,
    cv_folds: usize,
    seed: u64,
    threads: usize,
) -> PyResult<(usize, f64, f64, f64)> {
    let shape = gram.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err("gram must be a square 2D float64 array"));
    }
    let n_all = shape[0];
    let gram_slice = gram
        .as_slice()
        .map_err(|_| PyValueError::new_err("gram must be C-contiguous float64"))?;
    check_square_gram(gram_slice, n_all).map_err(PyValueError::new_err)?;
    let tr = validate_indices(
        train_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("train_indices must be contiguous int64"))?,
        n_all,
        "train_indices",
    )
    .map_err(PyValueError::new_err)?;
    let y_tr = y_train
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_train must be contiguous float64"))?;
    if y_tr.len() != tr.len() || tr.len() < 4 {
        return Err(PyValueError::new_err(
            "KPLS CV tuning requires y_train length == train_indices length >= 4",
        ));
    }

    let n_tr = tr.len();
    let pool = get_cached_pool(threads)?;
    let res = py.detach(|| {
        run_with_pool(&pool, || {
            let folds = make_kfold_splits(n_tr, cv_folds, seed);
            let min_fold_tr = folds.iter().map(|(ftr, _)| ftr.len()).min().unwrap_or(1);
            let mut cands: Vec<usize> = candidate_components
                .unwrap_or_else(|| {
                    (1..=64usize)
                        .filter(|&k| k <= min_fold_tr)
                        .collect()
                })
                .into_iter()
                .filter(|&k| k >= 1 && k <= min_fold_tr)
                .collect();
            cands.sort_unstable();
            cands.dedup();
            if cands.is_empty() {
                cands.push(1usize.min(min_fold_tr.max(1)));
            }
            let max_k = *cands.last().unwrap_or(&1);

            // Compute full path 1..=max_k once per fold in parallel
            let fold_results: Vec<(usize, Vec<Vec<f64>>)> = folds
                .par_iter()
                .enumerate()
                .map(|(fi, (f_tr_loc, f_va_loc))| {
                    let f_tr_glob: Vec<usize> = f_tr_loc.iter().map(|&i| tr[i]).collect();
                    let f_va_glob: Vec<usize> = f_va_loc.iter().map(|&i| tr[i]).collect();
                    let y_fold: Vec<f64> = f_tr_loc.iter().map(|&i| y_tr[i]).collect();
                    let n_ftr = f_tr_loc.len();
                    let n_fva = f_va_loc.len();

                    let (k_ftr_c, k_fva_c, _r_tr, _k_bar) =
                        center_gram_train_test(gram_slice, n_all, &f_tr_glob, &f_va_glob);
                    let (alphas, y_mean) =
                        kernel_pls_path_from_centered_gram(&k_ftr_c, &y_fold, n_ftr, max_k);

                    let mut preds_for_cands = Vec::with_capacity(cands.len());
                    for &k in &cands {
                        let mut pred = vec![y_mean; n_fva];
                        if !alphas.is_empty() {
                            let idx = (k - 1).min(alphas.len() - 1);
                            let alpha = &alphas[idx];
                            for r in 0..n_fva {
                                let row = &k_fva_c[r * n_ftr..(r + 1) * n_ftr];
                                let mut acc = y_mean;
                                for c in 0..n_ftr {
                                    acc += row[c] * alpha[c];
                                }
                                pred[r] = acc;
                            }
                        }
                        preds_for_cands.push(pred);
                    }
                    (fi, preds_for_cands)
                })
                .collect();

            let mut oof = vec![vec![0.0_f64; n_tr]; cands.len()];
            for (fi, preds_for_cands) in fold_results {
                let f_va_loc = &folds[fi].1;
                for ci in 0..cands.len() {
                    let p = &preds_for_cands[ci];
                    for (j, &loc) in f_va_loc.iter().enumerate() {
                        oof[ci][loc] = p[j];
                    }
                }
            }

            let mut best_k = cands[0];
            let mut best_r2 = f64::NEG_INFINITY;
            let mut best_pear = f64::NEG_INFINITY;
            let mut best_rmse = f64::INFINITY;

            for (ci, &k) in cands.iter().enumerate() {
                let (r2, rmse) = safe_r2_and_rmse(y_tr, &oof[ci]);
                let pear = safe_pearson(y_tr, &oof[ci]);
                let sr2 = if r2.is_finite() { r2 } else { f64::NEG_INFINITY };
                let sp = if pear.is_finite() { pear } else { f64::NEG_INFINITY };
                let better = (sp > best_pear + 1e-12)
                    || ((sp - best_pear).abs() <= 1e-12 && sr2 > best_r2 + 1e-12)
                    || ((sp - best_pear).abs() <= 1e-12
                        && (sr2 - best_r2).abs() <= 1e-12
                        && rmse < best_rmse);
                if better {
                    best_k = k;
                    best_r2 = sr2;
                    best_pear = sp;
                    best_rmse = rmse;
                }
            }
            (best_k, best_r2, best_pear, best_rmse)
        })
    });

    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_standardized_z_and_gram(n: usize, p: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut s = seed.wrapping_add(0x1234_5678_9ABC_DEF0);
        let mut next_f64 = || -> f64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5
        };
        let mut z = vec![0.0_f64; n * p];
        for j in 0..p {
            let mut mean = 0.0;
            for i in 0..n {
                let v = next_f64();
                z[i * p + j] = v;
                mean += v;
            }
            mean /= n as f64;
            let mut var = 0.0;
            for i in 0..n {
                let d = z[i * p + j] - mean;
                z[i * p + j] = d;
                var += d * d;
            }
            let sd = (var / (n as f64)).sqrt().max(1e-8);
            for i in 0..n {
                z[i * p + j] /= sd;
            }
        }
        let mut gram = vec![0.0_f64; n * n];
        let inv_p = 1.0 / (p as f64);
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for col in 0..p {
                    acc += z[i * p + col] * z[j * p + col];
                }
                gram[i * n + j] = acc * inv_p;
            }
        }
        (z, gram)
    }

    #[test]
    fn rbf_kernel_from_gram_matches_direct_euclidean() {
        let n = 18;
        let p = 60;
        let (z, gram) = synthetic_standardized_z_and_gram(n, p, 7);
        let tr: Vec<usize> = (0..12).collect();
        let te: Vec<usize> = (12..18).collect();
        let gamma_scaled = 1.5_f64;
        let gamma_raw = gamma_scaled / (p as f64);

        let (k_tr, k_te) = build_rbf_kernels_from_gram(&gram, n, &tr, &te, gamma_scaled);
        for (ri, &i) in tr.iter().enumerate() {
            for (ci, &j) in tr.iter().enumerate() {
                let mut d2 = 0.0;
                for col in 0..p {
                    let diff = z[i * p + col] - z[j * p + col];
                    d2 += diff * diff;
                }
                let expected = (-gamma_raw * d2).exp();
                assert!(
                    (k_tr[ri * tr.len() + ci] - expected).abs() < 1e-11,
                    "K_tr mismatch at ({ri},{ci})"
                );
            }
        }
        for (ri, &i) in te.iter().enumerate() {
            for (ci, &j) in tr.iter().enumerate() {
                let mut d2 = 0.0;
                for col in 0..p {
                    let diff = z[i * p + col] - z[j * p + col];
                    d2 += diff * diff;
                }
                let expected = (-gamma_raw * d2).exp();
                assert!(
                    (k_te[ri * tr.len() + ci] - expected).abs() < 1e-11,
                    "K_te mismatch at ({ri},{ci})"
                );
            }
        }
    }

    #[test]
    fn kpls_matches_primal_nipals_and_dual_beta_identity() {
        let n = 30;
        let p = 80;
        let (z, gram) = synthetic_standardized_z_and_gram(n, p, 123);
        let tr: Vec<usize> = (0..22).collect();
        let te: Vec<usize> = (22..30).collect();

        // Linear signal y = Z * beta_true
        let mut y_all = vec![0.0_f64; n];
        for i in 0..n {
            y_all[i] = 2.0 + 1.5 * z[i * p] - 0.8 * z[i * p + 5] + 0.6 * z[i * p + 12];
        }
        let y_tr: Vec<f64> = tr.iter().map(|&i| y_all[i]).collect();

        // Kernel PLS
        let n_comp = 5;
        let (k_tr_c, k_te_c, r_tr, _k_bar) = center_gram_train_test(&gram, n, &tr, &te);
        let (alphas, y_mean) = kernel_pls_path_from_centered_gram(&k_tr_c, &y_tr, tr.len(), n_comp);
        assert_eq!(alphas.len(), n_comp);
        let alpha = &alphas[n_comp - 1];

        let mut yhat_te_kpls = vec![0.0_f64; te.len()];
        for r in 0..te.len() {
            let mut acc = y_mean;
            for c in 0..tr.len() {
                acc += k_te_c[r * tr.len() + c] * alpha[c];
            }
            yhat_te_kpls[r] = acc;
        }

        // Verify dual-to-primal marker-effect identity:
        // beta = (1/p) Z_tr^T alpha_c, intercept = y_mean - r_tr^T alpha_c
        let alpha_mean = alpha.iter().copied().sum::<f64>() / (tr.len() as f64);
        let alpha_c: Vec<f64> = alpha.iter().map(|&v| v - alpha_mean).collect();
        let intercept = y_mean
            - r_tr
                .iter()
                .zip(alpha_c.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>();
        let mut beta = vec![0.0_f64; p];
        for (ri, &gi) in tr.iter().enumerate() {
            let ac = alpha_c[ri] / (p as f64);
            for col in 0..p {
                beta[col] += z[gi * p + col] * ac;
            }
        }
        for (ri, &gi) in te.iter().enumerate() {
            let mut pred = intercept;
            for col in 0..p {
                pred += z[gi * p + col] * beta[col];
            }
            assert!(
                (pred - yhat_te_kpls[ri]).abs() < 1e-10,
                "dual-to-primal identity mismatch at test {ri}: {pred} vs {}",
                yhat_te_kpls[ri]
            );
        }

        // Direct primal NIPALS PLS on centered Z_tr
        let n_tr = tr.len();
        let mut z_mean = vec![0.0_f64; p];
        for &gi in &tr {
            for col in 0..p {
                z_mean[col] += z[gi * p + col] / (n_tr as f64);
            }
        }
        let mut x_mat = DMatrix::from_fn(n_tr, p, |r, c| z[tr[r] * p + c] - z_mean[c]);
        let mut y_vec = DVector::from_fn(n_tr, |r, _| y_tr[r] - y_mean);
        let mut w_cols = Vec::new();
        let mut p_cols = Vec::new();
        let mut q_vals = Vec::new();
        for _ in 0..n_comp {
            let mut w = x_mat.tr_mul(&y_vec);
            w /= w.norm();
            let t = &x_mat * &w;
            let tt = t.dot(&t);
            let p_load = x_mat.tr_mul(&t) / tt;
            let q = y_vec.dot(&t) / tt;
            x_mat -= &t * p_load.transpose();
            y_vec -= &t * q;
            w_cols.push(w);
            p_cols.push(p_load);
            q_vals.push(q);
        }
        let w_mat = DMatrix::from_columns(&w_cols);
        let p_mat = DMatrix::from_columns(&p_cols);
        let q_vec = DVector::from_column_slice(&q_vals);
        let ptw_inv = (p_mat.transpose() * &w_mat).try_inverse().unwrap();
        let beta_primal = &w_mat * ptw_inv * q_vec;

        for (ri, &gi) in te.iter().enumerate() {
            let mut pred = y_mean;
            for col in 0..p {
                pred += (z[gi * p + col] - z_mean[col]) * beta_primal[col];
            }
            assert!(
                (pred - yhat_te_kpls[ri]).abs() < 1e-10,
                "primal NIPALS mismatch at test {ri}: {pred} vs {}",
                yhat_te_kpls[ri]
            );
        }
    }

    #[test]
    fn krr_cv_tune_recovers_high_accuracy() {
        let n = 40;
        let p = 50;
        let (z, gram) = synthetic_standardized_z_and_gram(n, p, 99);
        let tr: Vec<usize> = (0..n).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 1.2 * z[i * p] - 0.9 * z[i * p + 1] + 0.5 * z[i * p] * z[i * p + 1])
            .collect();
        let folds = make_kfold_splits(n, 4, 42);
        let (bg, ba, br2, bp, _rmse) = eval_krr_grid_cv(
            &gram,
            n,
            &tr,
            &y,
            &folds,
            &[0.1, 0.5, 1.0, 2.0],
            &[1e-2, 0.1, 1.0, 10.0],
        );
        assert!(bg > 0.0 && ba > 0.0);
        assert!(bp > 0.5, "expected positive pearson, got {bp}");
        assert!(br2 > 0.2, "expected positive r2, got {br2}");
    }
}
