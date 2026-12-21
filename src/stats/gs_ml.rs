use nalgebra::{DMatrix, DVector};
use numpy::ndarray::{Array1, Array2};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::BoundObject;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::blas::{
    cblas_dgemm_dispatch, BlasThreadGuard, CblasInt, CBLAS_NO_TRANS, CBLAS_ROW_MAJOR, CBLAS_TRANS,
};
use crate::cholesky::dense_cholesky_solve_col_major_vec;
use crate::eigh::{
    symmetric_eigh_f64_inplace_with_scratch, symmetric_eigh_f64_row_major, EighScratch,
};
use crate::gload::WindowedBedMatrix;
use crate::gfcore::read_fam;
use crate::stats_common::{get_cached_pool, parse_index_vec_i64};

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

#[allow(clippy::too_many_arguments)]
fn dgemm_row_major_f64(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
) {
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    let ta = if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS };
    let tb = if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS };
    let lda = (if trans_a { m } else { k }) as CblasInt;
    let ldb = (if trans_b { k } else { n }) as CblasInt;
    let ldc = n as CblasInt;
    debug_assert!(a.len() >= m * k);
    debug_assert!(b.len() >= k * n);
    debug_assert!(c.len() >= m * n);
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            ta,
            tb,
            m as CblasInt,
            n as CblasInt,
            k as CblasInt,
            1.0,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            0.0,
            c.as_mut_ptr(),
            ldc,
        );
    }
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
    pool: Option<&rayon::ThreadPool>,
    threads: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, f64), String> {
    if n_tr == 0 {
        return Err("KRR requires at least 1 training sample".to_string());
    }
    let y_mean = y_tr.iter().copied().sum::<f64>() / (n_tr as f64);
    let y_c: Vec<f64> = y_tr.iter().map(|&v| v - y_mean).collect();

    // Solve (K_tr + alpha * I) c = y_c using blocked BLAS Cholesky (K_tr is symmetric,
    // so row-major == col-major) with LAPACK symmetric_eigh_f64_row_major fallback.
    let mut a_mat = k_tr.to_vec();
    let reg = alpha.max(1e-12);
    for i in 0..n_tr {
        a_mat[i * n_tr + i] += reg;
    }

    let coef: Vec<f64> = match dense_cholesky_solve_col_major_vec(
        &mut a_mat,
        n_tr,
        &y_c,
        pool,
        threads.max(1),
    ) {
        Ok(c) => c,
        Err(_) => {
            let (evals, q_row, _backend) = symmetric_eigh_f64_row_major(k_tr, n_tr)?;
            let mut qty = vec![0.0_f64; n_tr];
            dgemm_row_major_f64(true, false, n_tr, 1, n_tr, &q_row, &y_c, &mut qty);
            let scaled: Vec<f64> = (0..n_tr)
                .map(|i| qty[i] / (evals[i].max(0.0) + reg))
                .collect();
            let mut c = vec![0.0_f64; n_tr];
            dgemm_row_major_f64(false, false, n_tr, 1, n_tr, &q_row, &scaled, &mut c);
            c
        }
    };

    let mut yhat_tr = vec![0.0_f64; n_tr];
    dgemm_row_major_f64(false, false, n_tr, 1, n_tr, k_tr, &coef, &mut yhat_tr);
    for v in &mut yhat_tr {
        *v += y_mean;
    }

    let mut yhat_te = vec![0.0_f64; n_te];
    if n_te > 0 {
        dgemm_row_major_f64(false, false, n_te, 1, n_tr, k_te, &coef, &mut yhat_te);
        for v in &mut yhat_te {
            *v += y_mean;
        }
    }

    Ok((yhat_tr, yhat_te, coef, y_mean))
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

#[allow(clippy::too_many_arguments)]
fn fill_rbf_kernels_from_gram_seq(
    gram: &[f64],
    n_all: usize,
    tr: &[usize],
    te: &[usize],
    gamma_scaled: f64,
    diag_tr: &mut Vec<f64>,
    diag_te: &mut Vec<f64>,
    k_tr: &mut Vec<f64>,
    k_te: &mut Vec<f64>,
) {
    let n_tr = tr.len();
    let n_te = te.len();
    diag_tr.clear();
    diag_tr.extend(tr.iter().map(|&i| gram[i * n_all + i]));
    diag_te.clear();
    diag_te.extend(te.iter().map(|&i| gram[i * n_all + i]));

    k_tr.resize(n_tr * n_tr, 0.0_f64);
    for r in 0..n_tr {
        let gi = tr[r];
        let g_row = &gram[gi * n_all..(gi + 1) * n_all];
        let di = diag_tr[r];
        let out_row = &mut k_tr[r * n_tr..(r + 1) * n_tr];
        for c in 0..n_tr {
            let d2 = (di + diag_tr[c] - 2.0 * g_row[tr[c]]).max(0.0);
            out_row[c] = (-gamma_scaled * d2).exp();
        }
        out_row[r] = 1.0;
    }

    k_te.resize(n_te * n_tr, 0.0_f64);
    if n_te > 0 && n_tr > 0 {
        for r in 0..n_te {
            let gi = te[r];
            let g_row = &gram[gi * n_all..(gi + 1) * n_all];
            let di = diag_te[r];
            let out_row = &mut k_te[r * n_tr..(r + 1) * n_tr];
            for c in 0..n_tr {
                let d2 = (di + diag_tr[c] - 2.0 * g_row[tr[c]]).max(0.0);
                out_row[c] = (-gamma_scaled * d2).exp();
            }
        }
    }
}

#[derive(Default)]
struct KrrCvScratch {
    f_tr_glob: Vec<usize>,
    f_va_glob: Vec<usize>,
    diag_tr: Vec<f64>,
    diag_te: Vec<f64>,
    k_ftr: Vec<f64>,
    k_fva: Vec<f64>,
    y_c: Vec<f64>,
    evals: Vec<f64>,
    qty: Vec<f64>,
    k_va_q: Vec<f64>,
    w_mat: Vec<f64>,
    pred_mat: Vec<f64>,
    eigh: EighScratch,
}

/// Evaluate a list of (gamma_scaled, alphas) on K-fold inner CV using exact eigendecomposition
/// reused across all alphas for each (fold, gamma_scaled), using a fixed pool of reusable
/// worker scratch buffers dispatched dynamically via an atomic task cursor.
#[allow(clippy::too_many_arguments)]
fn eval_krr_grid_cv_with_scratches(
    gram: &[f64],
    n_all: usize,
    tr_global: &[usize],
    y_tr: &[f64],
    folds: &[(Vec<usize>, Vec<usize>)],
    gammas: &[f64],
    alphas: &[f64],
    scratches: &mut [KrrCvScratch],
) -> (f64, f64, f64, f64, f64) {
    let n_tr = tr_global.len();
    let n_gammas = gammas.len();
    let n_alphas = alphas.len();
    let n_folds = folds.len();

    // Flatten (gamma_idx, fold_idx) work items for parallel execution
    let tasks: Vec<(usize, usize)> = (0..n_gammas)
        .flat_map(|gi| (0..n_folds).map(move |fi| (gi, fi)))
        .collect();

    // Guard BLAS/LAPACK to 1 thread per Rayon worker to avoid oversubscription across
    // parallel (gamma, fold) eigendecompositions.
    let active_workers = scratches.len().min(tasks.len()).max(1);
    let _blas_guard = if active_workers > 1 && rayon::current_num_threads() > 1 {
        Some(BlasThreadGuard::enter(1))
    } else {
        None
    };

    // Strictly bound working memory to `active_workers` pre-allocated scratch buffers
    // shared across all tasks (and across coarse + fine tuning stages).
    let next_task = AtomicUsize::new(0);
    let worker_batches: Vec<Vec<(usize, usize, Vec<Vec<f64>>)>> = scratches[..active_workers]
        .par_iter_mut()
        .map(|sc| {
            let mut local_preds: Vec<(usize, usize, Vec<Vec<f64>>)> = Vec::new();
            loop {
                let idx = next_task.fetch_add(1, Ordering::Relaxed);
                if idx >= tasks.len() {
                    break;
                }
                let (gi, fi) = tasks[idx];
                let gamma_s = gammas[gi];
                let (ref f_tr_loc, ref f_va_loc) = folds[fi];
                let n_ftr = f_tr_loc.len();
                let n_fva = f_va_loc.len();
                sc.f_tr_glob.clear();
                sc.f_tr_glob.extend(f_tr_loc.iter().map(|&i| tr_global[i]));
                sc.f_va_glob.clear();
                sc.f_va_glob.extend(f_va_loc.iter().map(|&i| tr_global[i]));

                fill_rbf_kernels_from_gram_seq(
                    gram,
                    n_all,
                    &sc.f_tr_glob,
                    &sc.f_va_glob,
                    gamma_s,
                    &mut sc.diag_tr,
                    &mut sc.diag_te,
                    &mut sc.k_ftr,
                    &mut sc.k_fva,
                );
                let y_mean = f_tr_loc.iter().map(|&i| y_tr[i]).sum::<f64>() / (n_ftr as f64);
                sc.y_c.clear();
                sc.y_c.extend(f_tr_loc.iter().map(|&i| y_tr[i] - y_mean));

                // In-place eigendecomposition overwrites `sc.k_ftr` with row-major `Q`.
                if symmetric_eigh_f64_inplace_with_scratch(
                    &mut sc.k_ftr,
                    n_ftr,
                    &mut sc.evals,
                    &mut sc.eigh,
                )
                .is_err()
                {
                    // Rare fallback if primary in-place dsyevd fails: rebuild k_ftr and run full fallback chain.
                    fill_rbf_kernels_from_gram_seq(
                        gram,
                        n_all,
                        &sc.f_tr_glob,
                        &sc.f_va_glob,
                        gamma_s,
                        &mut sc.diag_tr,
                        &mut sc.diag_te,
                        &mut sc.k_ftr,
                        &mut sc.k_fva,
                    );
                    let (evals_fb, q_fb, _backend) = symmetric_eigh_f64_row_major(&sc.k_ftr, n_ftr)
                        .expect("KRR symmetric_eigh_f64_row_major failed");
                    sc.evals.clear();
                    sc.evals.extend_from_slice(&evals_fb);
                    sc.k_ftr.copy_from_slice(&q_fb);
                }

                sc.qty.resize(n_ftr, 0.0_f64);
                dgemm_row_major_f64(true, false, n_ftr, 1, n_ftr, &sc.k_ftr, &sc.y_c, &mut sc.qty);
                // Precompute K_va * Q once -> shape (n_fva x n_ftr)
                sc.k_va_q.resize(n_fva * n_ftr, 0.0_f64);
                dgemm_row_major_f64(
                    false,
                    false,
                    n_fva,
                    n_ftr,
                    n_ftr,
                    &sc.k_fva,
                    &sc.k_ftr,
                    &mut sc.k_va_q,
                );

                // Batch all alphas into one BLAS-3 dgemm: (n_fva x n_ftr) * (n_ftr x n_alphas)
                sc.w_mat.resize(n_ftr * n_alphas, 0.0_f64);
                for i in 0..n_ftr {
                    let ev = sc.evals[i].max(0.0);
                    let qi = sc.qty[i];
                    let row = &mut sc.w_mat[i * n_alphas..(i + 1) * n_alphas];
                    for (ai, &alpha) in alphas.iter().enumerate() {
                        row[ai] = qi / (ev + alpha.max(1e-12));
                    }
                }
                sc.pred_mat.resize(n_fva * n_alphas, 0.0_f64);
                dgemm_row_major_f64(
                    false,
                    false,
                    n_fva,
                    n_alphas,
                    n_ftr,
                    &sc.k_va_q,
                    &sc.w_mat,
                    &mut sc.pred_mat,
                );
                let mut preds_per_alpha = vec![Vec::with_capacity(n_fva); n_alphas];
                for r in 0..n_fva {
                    let row = &sc.pred_mat[r * n_alphas..(r + 1) * n_alphas];
                    for ai in 0..n_alphas {
                        preds_per_alpha[ai].push(y_mean + row[ai]);
                    }
                }
                local_preds.push((gi, fi, preds_per_alpha));
            }
            local_preds
        })
        .collect();

    // Aggregate out-of-fold predictions per (gamma_idx, alpha_idx)
    let mut oof = vec![vec![vec![0.0_f64; n_tr]; n_alphas]; n_gammas];
    for batch in worker_batches {
        for (gi, fi, preds_per_alpha) in batch {
            let f_va_loc = &folds[fi].1;
            for ai in 0..n_alphas {
                let p = &preds_per_alpha[ai];
                for (k, &loc) in f_va_loc.iter().enumerate() {
                    oof[gi][ai][loc] = p[k];
                }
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

#[cfg(test)]
fn eval_krr_grid_cv(
    gram: &[f64],
    n_all: usize,
    tr_global: &[usize],
    y_tr: &[f64],
    folds: &[(Vec<usize>, Vec<usize>)],
    gammas: &[f64],
    alphas: &[f64],
) -> (f64, f64, f64, f64, f64) {
    let max_tasks = (gammas.len() * folds.len()).max(1);
    let n_workers = rayon::current_num_threads().max(1).min(max_tasks);
    let mut scratches: Vec<KrrCvScratch> =
        (0..n_workers).map(|_| KrrCvScratch::default()).collect();
    eval_krr_grid_cv_with_scratches(
        gram,
        n_all,
        tr_global,
        y_tr,
        folds,
        gammas,
        alphas,
        &mut scratches,
    )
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
    let eff_threads = pool.as_ref().map_or_else(rayon::current_num_threads, |p| p.current_num_threads());
    let (yhat_tr, yhat_te, coef, y_mean) = py
        .detach(|| -> Result<_, String> {
            run_with_pool(&pool, || {
                let (k_tr, k_te) =
                    build_rbf_kernels_from_gram(gram_slice, n_all, &tr, &te, gamma_scaled);
                fit_predict_krr_from_kernels(
                    &k_tr,
                    &k_te,
                    y_tr,
                    tr.len(),
                    te.len(),
                    alpha,
                    pool.as_deref(),
                    eff_threads,
                )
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
            let max_tasks = (gammas.len() * folds.len())
                .max(if refine { 5 * folds.len() } else { 0 })
                .max(1);
            let n_workers = rayon::current_num_threads().max(1).min(max_tasks);
            let mut scratches: Vec<KrrCvScratch> =
                (0..n_workers).map(|_| KrrCvScratch::default()).collect();
            let (mut bg, mut ba, mut br2, mut bp, mut brmse) = eval_krr_grid_cv_with_scratches(
                gram_slice,
                n_all,
                &tr,
                y_tr,
                &folds,
                &gammas,
                &alphas,
                &mut scratches,
            );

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
                let (fg, fa, fr2, fp, frmse) = eval_krr_grid_cv_with_scratches(
                    gram_slice,
                    n_all,
                    &tr,
                    y_tr,
                    &folds,
                    &fine_gammas,
                    &fine_alphas,
                    &mut scratches,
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

/// Solve exact epsilon-SVR dual QP via LIBSVM-style SMO with WSS3 second-order working-set selection:
///   min_{alpha, alpha* in [0, C]^n} 0.5 * (alpha - alpha*)^T K (alpha - alpha*)
///                                   + epsilon * sum(alpha_i + alpha*_i)
///                                   - sum(y_i * (alpha_i - alpha*_i))
///   s.t. sum(alpha_i - alpha*_i) = 0.
/// Returns `(dual_coef, intercept)` where `dual_coef[i] = alpha_i - alpha*_i` and
/// prediction is `f(x) = sum_i dual_coef[i] * K(x, x_i) + intercept`.
fn solve_epsilon_svr_precomputed(
    k_tr: &[f64],
    y_tr: &[f64],
    n_tr: usize,
    c_val: f64,
    epsilon: f64,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, f64), String> {
    if n_tr == 0 {
        return Err("SVR requires at least 1 training sample".to_string());
    }
    if k_tr.len() != n_tr * n_tr {
        return Err(format!(
            "SVR kernel size mismatch: len={}, expected {}x{}",
            k_tr.len(),
            n_tr,
            n_tr
        ));
    }
    if !c_val.is_finite() || c_val <= 0.0 {
        return Err("SVR C must be positive and finite".to_string());
    }
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err("SVR epsilon must be non-negative and finite".to_string());
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err("SVR tol must be positive and finite".to_string());
    }
    if y_tr.iter().any(|v| !v.is_finite()) {
        return Err("SVR y_train must contain only finite values".to_string());
    }
    if n_tr == 1 {
        return Ok((vec![0.0_f64], y_tr[0]));
    }

    const TAU: f64 = 1e-12;
    let n = n_tr;
    let iter_limit = if max_iter > 0 {
        max_iter
    } else {
        1_000_000usize.max(200usize.saturating_mul(n))
    };

    let mut alpha_pos = vec![0.0_f64; n];
    let mut alpha_neg = vec![0.0_f64; n];
    // f[k] = sum_m K[k, m] * (alpha_pos[m] - alpha_neg[m])
    let mut f = vec![0.0_f64; n];
    let diag: Vec<f64> = (0..n).map(|k| k_tr[k * n + k]).collect();
    let mut converged = false;
    let mut last_kkt_gap = f64::INFINITY;

    for _iter in 0..iter_limit {
        // 1. Select i in I_up maximizing -s_t * G_t
        let mut g_max = f64::NEG_INFINITY;
        let mut i_idx = usize::MAX;
        let mut i_is_pos = true;
        for k in 0..n {
            let r = y_tr[k] - f[k];
            if alpha_pos[k] < c_val {
                let v = r - epsilon;
                if v >= g_max {
                    g_max = v;
                    i_idx = k;
                    i_is_pos = true;
                }
            }
            if alpha_neg[k] > 0.0 {
                let v = r + epsilon;
                if v >= g_max {
                    g_max = v;
                    i_idx = k;
                    i_is_pos = false;
                }
            }
        }
        if i_idx == usize::MAX {
            converged = true;
            break;
        }

        // 2. Select j in I_low via WSS3 second-order decrease and compute g_max2 = max_{I_low} (s_t * G_t)
        let row_i = &k_tr[i_idx * n..(i_idx + 1) * n];
        let qd_i = diag[i_idx];
        let mut g_max2 = f64::NEG_INFINITY;
        let mut obj_diff_min = f64::INFINITY;
        let mut j_idx = usize::MAX;
        let mut j_is_pos = true;

        for k in 0..n {
            let r = y_tr[k] - f[k];
            if alpha_pos[k] > 0.0 {
                let sg = -r + epsilon;
                if sg >= g_max2 {
                    g_max2 = sg;
                }
                let grad_diff = g_max + sg;
                if grad_diff > 0.0 {
                    let mut quad_coef = qd_i + diag[k] - 2.0 * row_i[k];
                    if quad_coef <= 0.0 {
                        quad_coef = TAU;
                    }
                    let obj_diff = -(grad_diff * grad_diff) / quad_coef;
                    if obj_diff <= obj_diff_min {
                        obj_diff_min = obj_diff;
                        j_idx = k;
                        j_is_pos = true;
                    }
                }
            }
            if alpha_neg[k] < c_val {
                let sg = -r - epsilon;
                if sg >= g_max2 {
                    g_max2 = sg;
                }
                let grad_diff = g_max + sg;
                if grad_diff > 0.0 {
                    let mut quad_coef = qd_i + diag[k] - 2.0 * row_i[k];
                    if quad_coef <= 0.0 {
                        quad_coef = TAU;
                    }
                    let obj_diff = -(grad_diff * grad_diff) / quad_coef;
                    if obj_diff <= obj_diff_min {
                        obj_diff_min = obj_diff;
                        j_idx = k;
                        j_is_pos = false;
                    }
                }
            }
        }

        last_kkt_gap = g_max + g_max2;
        if last_kkt_gap < tol || j_idx == usize::MAX {
            converged = true;
            break;
        }

        // 3. Analytical 2-variable QP update
        let g_i = if i_is_pos {
            f[i_idx] + epsilon - y_tr[i_idx]
        } else {
            -f[i_idx] + epsilon + y_tr[i_idx]
        };
        let g_j = if j_is_pos {
            f[j_idx] + epsilon - y_tr[j_idx]
        } else {
            -f[j_idx] + epsilon + y_tr[j_idx]
        };
        let old_ai = if i_is_pos {
            alpha_pos[i_idx]
        } else {
            alpha_neg[i_idx]
        };
        let old_aj = if j_is_pos {
            alpha_pos[j_idx]
        } else {
            alpha_neg[j_idx]
        };
        let mut quad_coef = qd_i + diag[j_idx] - 2.0 * row_i[j_idx];
        if quad_coef <= 0.0 {
            quad_coef = TAU;
        }

        let (mut ai, mut aj) = if i_is_pos != j_is_pos {
            let delta = (-g_i - g_j) / quad_coef;
            let diff = old_ai - old_aj;
            let mut nai = old_ai + delta;
            let mut naj = old_aj + delta;
            if diff > 0.0 {
                if naj < 0.0 {
                    naj = 0.0;
                    nai = diff;
                }
                if nai > c_val {
                    nai = c_val;
                    naj = c_val - diff;
                }
            } else {
                if nai < 0.0 {
                    nai = 0.0;
                    naj = -diff;
                }
                if naj > c_val {
                    naj = c_val;
                    nai = c_val + diff;
                }
            }
            (nai, naj)
        } else {
            let delta = (g_i - g_j) / quad_coef;
            let sum = old_ai + old_aj;
            let mut nai = old_ai - delta;
            let mut naj = old_aj + delta;
            if sum > c_val {
                if nai > c_val {
                    nai = c_val;
                    naj = sum - c_val;
                }
                if naj > c_val {
                    naj = c_val;
                    nai = sum - c_val;
                }
            } else {
                if naj < 0.0 {
                    naj = 0.0;
                    nai = sum;
                }
                if nai < 0.0 {
                    nai = 0.0;
                    naj = sum;
                }
            }
            (nai, naj)
        };

        ai = ai.clamp(0.0, c_val);
        aj = aj.clamp(0.0, c_val);
        if i_is_pos {
            alpha_pos[i_idx] = ai;
        } else {
            alpha_neg[i_idx] = ai;
        }
        if j_is_pos {
            alpha_pos[j_idx] = aj;
        } else {
            alpha_neg[j_idx] = aj;
        }

        let di_signed = if i_is_pos { ai - old_ai } else { old_ai - ai };
        let dj_signed = if j_is_pos { aj - old_aj } else { old_aj - aj };
        if di_signed != 0.0 || dj_signed != 0.0 {
            let row_j = &k_tr[j_idx * n..(j_idx + 1) * n];
            for k in 0..n {
                f[k] += di_signed * row_i[k] + dj_signed * row_j[k];
            }
        }
    }

    if !converged {
        // Recompute exact KKT gap after the final update in case the last step achieved convergence
        let mut g_max = f64::NEG_INFINITY;
        let mut g_max2 = f64::NEG_INFINITY;
        for k in 0..n {
            let r = y_tr[k] - f[k];
            if alpha_pos[k] < c_val {
                g_max = g_max.max(r - epsilon);
            }
            if alpha_neg[k] > 0.0 {
                g_max = g_max.max(r + epsilon);
            }
            if alpha_pos[k] > 0.0 {
                g_max2 = g_max2.max(-r + epsilon);
            }
            if alpha_neg[k] < c_val {
                g_max2 = g_max2.max(-r - epsilon);
            }
        }
        let final_gap = if g_max.is_finite() && g_max2.is_finite() {
            g_max + g_max2
        } else {
            last_kkt_gap
        };
        if !(final_gap < tol) {
            return Err(format!(
                "SVR SMO did not converge within {iter_limit} iterations (kkt_gap={final_gap:.6e} >= tol={tol:.6e}, C={c_val}, epsilon={epsilon})"
            ));
        }
    }

    // 4. Compute rho (exact LIBSVM calculate_rho) and intercept = -rho
    let mut nr_free = 0usize;
    let mut sum_free = 0.0_f64;
    let mut ub = f64::INFINITY;
    let mut lb = f64::NEG_INFINITY;
    for k in 0..n {
        let yg_pos = f[k] + epsilon - y_tr[k];
        if alpha_pos[k] >= c_val {
            if yg_pos > lb {
                lb = yg_pos;
            }
        } else if alpha_pos[k] <= 0.0 {
            if yg_pos < ub {
                ub = yg_pos;
            }
        } else {
            nr_free += 1;
            sum_free += yg_pos;
        }

        let yg_neg = f[k] - epsilon - y_tr[k];
        if alpha_neg[k] >= c_val {
            if yg_neg < ub {
                ub = yg_neg;
            }
        } else if alpha_neg[k] <= 0.0 {
            if yg_neg > lb {
                lb = yg_neg;
            }
        } else {
            nr_free += 1;
            sum_free += yg_neg;
        }
    }
    let rho = if nr_free > 0 {
        sum_free / (nr_free as f64)
    } else if ub.is_finite() && lb.is_finite() {
        0.5 * (ub + lb)
    } else {
        -(y_tr.iter().copied().sum::<f64>() / (n as f64))
    };
    let intercept = -rho;
    let dual_coef: Vec<f64> = (0..n).map(|k| alpha_pos[k] - alpha_neg[k]).collect();
    Ok((dual_coef, intercept))
}

fn predict_svr_from_kernel(
    k_mat: &[f64],
    n_rows: usize,
    n_tr: usize,
    dual_coef: &[f64],
    intercept: f64,
) -> Vec<f64> {
    if n_rows == 0 {
        return Vec::new();
    }
    let sv: Vec<(usize, f64)> = dual_coef
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| if c != 0.0 { Some((i, c)) } else { None })
        .collect();
    let mut out = vec![intercept; n_rows];
    if sv.is_empty() {
        return out;
    }
    for r in 0..n_rows {
        let row = &k_mat[r * n_tr..(r + 1) * n_tr];
        let mut acc = intercept;
        for &(idx, coef) in &sv {
            acc += row[idx] * coef;
        }
        out[r] = acc;
    }
    out
}

fn fit_predict_svm_from_kernels(
    k_tr: &[f64],
    k_te: &[f64],
    y_tr: &[f64],
    n_tr: usize,
    n_te: usize,
    c_val: f64,
    epsilon: f64,
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, f64), String> {
    let (dual_coef, intercept) =
        solve_epsilon_svr_precomputed(k_tr, y_tr, n_tr, c_val, epsilon, tol, max_iter)?;
    let yhat_tr = predict_svr_from_kernel(k_tr, n_tr, n_tr, &dual_coef, intercept);
    let yhat_te = predict_svr_from_kernel(k_te, n_te, n_tr, &dual_coef, intercept);
    Ok((yhat_tr, yhat_te, dual_coef, intercept))
}

#[pyfunction]
#[pyo3(signature = (
    gram,
    train_indices,
    test_indices,
    y_train,
    gamma_scaled,
    c_val,
    epsilon,
    tol=1e-3,
    max_iter=0,
    threads=0
))]
pub fn gs_svm_fit_predict_from_gram_f64<'py>(
    py: Python<'py>,
    gram: PyReadonlyArray2<'py, f64>,
    train_indices: PyReadonlyArray1<'py, i64>,
    test_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    gamma_scaled: f64,
    c_val: f64,
    epsilon: f64,
    tol: f64,
    max_iter: usize,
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
    if y_tr.len() != tr.len() || tr.is_empty() {
        return Err(PyValueError::new_err(
            "SVM requires non-empty y_train with length == train_indices length",
        ));
    }
    if !gamma_scaled.is_finite() || gamma_scaled <= 0.0 {
        return Err(PyValueError::new_err("gamma_scaled must be positive and finite"));
    }
    if !c_val.is_finite() || c_val <= 0.0 {
        return Err(PyValueError::new_err("c_val must be positive and finite"));
    }
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(PyValueError::new_err("epsilon must be non-negative and finite"));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(PyValueError::new_err("tol must be positive and finite"));
    }

    let pool = get_cached_pool(threads)?;
    let (yhat_tr, yhat_te, dual_coef, intercept) = py
        .detach(|| -> Result<_, String> {
            run_with_pool(&pool, || {
                let (k_tr, k_te) =
                    build_rbf_kernels_from_gram(gram_slice, n_all, &tr, &te, gamma_scaled);
                fit_predict_svm_from_kernels(
                    &k_tr,
                    &k_te,
                    y_tr,
                    tr.len(),
                    te.len(),
                    c_val,
                    epsilon,
                    tol,
                    max_iter,
                )
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_tr)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(yhat_te)).into_bound(),
        PyArray1::from_owned_array(py, Array1::from_vec(dual_coef)).into_bound(),
        intercept,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    gram,
    train_indices,
    y_train,
    gamma_grid=None,
    c_grid=None,
    epsilon_grid=None,
    cv_folds=5,
    seed=42,
    tol=1e-3,
    threads=0
))]
pub fn gs_svm_cv_tune_from_gram_f64<'py>(
    py: Python<'py>,
    gram: PyReadonlyArray2<'py, f64>,
    train_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    gamma_grid: Option<Vec<f64>>,
    c_grid: Option<Vec<f64>>,
    epsilon_grid: Option<Vec<f64>>,
    cv_folds: usize,
    seed: u64,
    tol: f64,
    threads: usize,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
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
            "SVM CV tuning requires y_train length == train_indices length >= 4",
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(PyValueError::new_err("tol must be positive and finite"));
    }

    let c_cands: Vec<f64> = c_grid
        .unwrap_or_else(|| vec![0.5, 1.0, 2.0, 4.0, 8.0])
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let eps_cands: Vec<f64> = epsilon_grid
        .unwrap_or_else(|| vec![0.01, 0.05, 0.10, 0.20])
        .into_iter()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if c_cands.is_empty() || eps_cands.is_empty() {
        return Err(PyValueError::new_err(
            "c_grid and epsilon_grid must be non-empty",
        ));
    }

    let pool = get_cached_pool(threads)?;
    let res = py
        .detach(|| -> Result<_, String> {
            run_with_pool(&pool, || {
                let n_tr = tr.len();
                let gammas: Vec<f64> = if let Some(g_in) = gamma_grid {
                    g_in.into_iter()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .collect()
                } else {
                    let z_var = standardized_entry_variance_from_gram(gram_slice, n_all, &tr);
                    let gamma_scale = 1.0_f64 / z_var.max(1e-12);
                    let mut gs = vec![0.25, 1.0, gamma_scale, 4.0];
                    for v in &mut gs {
                        *v = (*v * 1_000_000.0).round() / 1_000_000.0;
                    }
                    gs.retain(|v| v.is_finite() && *v > 0.0);
                    gs.sort_by(|a, b| a.total_cmp(b));
                    gs.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
                    gs
                };
                if gammas.is_empty() {
                    return Err("gamma_grid must be non-empty".to_string());
                }

                let folds = make_kfold_splits(n_tr, cv_folds, seed);
                let n_folds = folds.len();
                let n_c = c_cands.len();
                let n_eps = eps_cands.len();
                let y_folds: Vec<Vec<f64>> = folds
                    .iter()
                    .map(|(f_tr_loc, _)| f_tr_loc.iter().map(|&i| y_tr[i]).collect())
                    .collect();
                let fold_globals: Vec<(Vec<usize>, Vec<usize>)> = folds
                    .iter()
                    .map(|(f_tr_loc, f_va_loc)| {
                        (
                            f_tr_loc.iter().map(|&i| tr[i]).collect(),
                            f_va_loc.iter().map(|&i| tr[i]).collect(),
                        )
                    })
                    .collect();

                let mut best_gamma = gammas[0];
                let mut best_c = c_cands[0];
                let mut best_eps = eps_cands[0];
                let mut best_r2 = f64::NEG_INFINITY;
                let mut best_pear = f64::NEG_INFINITY;
                let mut best_rmse = f64::INFINITY;

                let tasks: Vec<(usize, usize, usize)> = (0..n_c)
                    .flat_map(|ci| {
                        (0..n_eps).flat_map(move |ei| (0..n_folds).map(move |fi| (ci, ei, fi)))
                    })
                    .collect();

                for &gamma_s in &gammas {
                    // Build fold RBF kernels once for this gamma_s
                    let fold_kernels: Vec<(Vec<f64>, Vec<f64>)> = fold_globals
                        .iter()
                        .map(|(f_tr_g, f_va_g)| {
                            build_rbf_kernels_from_gram(gram_slice, n_all, f_tr_g, f_va_g, gamma_s)
                        })
                        .collect();

                    let fold_preds: Result<Vec<(usize, usize, usize, Vec<f64>)>, String> = tasks
                        .par_iter()
                        .map(|&(ci, ei, fi)| {
                            let (ref k_ftr, ref k_fva) = fold_kernels[fi];
                            let n_ftr = folds[fi].0.len();
                            let n_fva = folds[fi].1.len();
                            let (dual_coef, intercept) = solve_epsilon_svr_precomputed(
                                k_ftr,
                                &y_folds[fi],
                                n_ftr,
                                c_cands[ci],
                                eps_cands[ei],
                                tol,
                                0,
                            )?;
                            let pred =
                                predict_svr_from_kernel(k_fva, n_fva, n_ftr, &dual_coef, intercept);
                            Ok((ci, ei, fi, pred))
                        })
                        .collect();
                    let fold_preds = fold_preds?;

                    let mut oof = vec![vec![vec![0.0_f64; n_tr]; n_eps]; n_c];
                    for (ci, ei, fi, pred) in fold_preds {
                        let f_va_loc = &folds[fi].1;
                        for (k, &loc) in f_va_loc.iter().enumerate() {
                            oof[ci][ei][loc] = pred[k];
                        }
                    }

                    for (ci, &c_val) in c_cands.iter().enumerate() {
                        for (ei, &eps_val) in eps_cands.iter().enumerate() {
                            let (r2, rmse) = safe_r2_and_rmse(y_tr, &oof[ci][ei]);
                            let pear = safe_pearson(y_tr, &oof[ci][ei]);
                            let sr2 = if r2.is_finite() { r2 } else { f64::NEG_INFINITY };
                            let sp = if pear.is_finite() {
                                pear
                            } else {
                                f64::NEG_INFINITY
                            };
                            let better = (sp > best_pear + 1e-12)
                                || ((sp - best_pear).abs() <= 1e-12 && sr2 > best_r2 + 1e-12)
                                || ((sp - best_pear).abs() <= 1e-12
                                    && (sr2 - best_r2).abs() <= 1e-12
                                    && rmse < best_rmse);
                            if better {
                                best_gamma = gamma_s;
                                best_c = c_val;
                                best_eps = eps_val;
                                best_r2 = sr2;
                                best_pear = sp;
                                best_rmse = rmse;
                            }
                        }
                    }
                }

                Ok((best_gamma, best_c, best_eps, best_r2, best_pear, best_rmse))
            })
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok(res)
}

#[inline]
fn normalize_plink_prefix_ml(prefix: &str) -> String {
    let trimmed = prefix.trim();
    if crate::pgen::path_uses_pgen(trimmed) {
        return format!("{}.pgen", crate::pgen::normalize_pgen_prefix(trimmed));
    }
    for ext in [".bed", ".bim", ".fam"] {
        if let Some(stem) = trimmed.strip_suffix(ext) {
            return stem.to_string();
        }
    }
    trimmed.to_string()
}

/// Extract canonical (unflipped Convention A: 0->0, 1->missing, 2->1, 3->2)
/// 2-bit packed genotype bytes for `row_source_indices` x `sample_indices`,
/// together with Convention-A empirical (ddof=0) `row_mean` and `row_inv_sd`.
#[pyfunction]
#[pyo3(signature = (prefix, row_source_indices, row_flip, sample_indices, threads=0))]
pub(crate) fn gs_bed_extract_rows_stats_and_packed_u8<'py>(
    py: Python<'py>,
    prefix: String,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    sample_indices: PyReadonlyArray1<'py, i64>,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let bed_prefix = normalize_plink_prefix_ml(&prefix);
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples_full == 0 {
        return Err(PyRuntimeError::new_err("no samples found in PLINK input"));
    }
    let src_rows_i64 = row_source_indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("row_source_indices must be contiguous int64"))?;
    let flips_slice = row_flip
        .as_slice()
        .map_err(|_| PyValueError::new_err("row_flip must be contiguous bool"))?;
    let m = src_rows_i64.len();
    if flips_slice.len() != m {
        return Err(PyValueError::new_err(format!(
            "row_flip length {} != row_source_indices length {m}",
            flips_slice.len()
        )));
    }
    let sel = parse_index_vec_i64(
        sample_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("sample_indices must be contiguous int64"))?,
        n_samples_full,
        "sample_indices",
    )?;
    if sel.is_empty() {
        return Err(PyValueError::new_err("sample_indices must not be empty"));
    }

    let flips = flips_slice.to_vec();
    let src_rows_copy = src_rows_i64.to_vec();
    let pool = get_cached_pool(threads)?;

    let (packed_flat, row_mean, row_inv_sd, out_bps) = py
        .detach(move || -> Result<(Vec<u8>, Vec<f64>, Vec<f64>, usize), String> {
            let mut matrix = WindowedBedMatrix::open_pread(&bed_prefix, 64)?;
            let m_packed = matrix.n_source_snps();
            let bps_full = matrix.bytes_per_snp();
            let mut src_rows = Vec::with_capacity(m);
            for &r in &src_rows_copy {
                if r < 0 || (r as usize) >= m_packed {
                    return Err(format!(
                        "row_source_indices entry {r} out of range 0..{m_packed}"
                    ));
                }
                src_rows.push(r as usize);
            }

            let n_sel = sel.len();
            let out_bps = (n_sel + 3) / 4;
            let mut out_packed = vec![0u8; m.saturating_mul(out_bps)];
            let mut out_mean = vec![0.0_f64; m];
            let mut out_inv_sd = vec![0.0_f64; m];
            if m == 0 {
                return Ok((out_packed, out_mean, out_inv_sd, out_bps));
            }
            let slab_rows = 4096usize.min(m).max(1);
            let mut slab_buf: Vec<u8> = Vec::new();

            let mut start = 0usize;
            while start < m {
                let end = (start + slab_rows).min(m);
                let packed_slice =
                    matrix.read_packed_rows_contiguous(&src_rows[start..end], &mut slab_buf)?;
                let flips_chunk = &flips[start..end];
                let out_packed_chunk = &mut out_packed[start * out_bps..end * out_bps];
                let out_mean_chunk = &mut out_mean[start..end];
                let out_isd_chunk = &mut out_inv_sd[start..end];

                run_with_pool(&pool, || {
                    out_packed_chunk
                        .par_chunks_mut(out_bps)
                        .zip(out_mean_chunk.par_iter_mut())
                        .zip(out_isd_chunk.par_iter_mut())
                        .enumerate()
                        .for_each(|(r, ((dst_row, mean_out), isd_out))| {
                            let src_row = &packed_slice[r * bps_full..(r + 1) * bps_full];
                            let flip = flips_chunk[r];
                            let mut c0 = 0u64;
                            let mut c2 = 0u64;
                            let mut c3 = 0u64;
                            for (j, &s) in sel.iter().enumerate() {
                                let raw_c = (src_row[s >> 2] >> ((s & 3) * 2)) & 3u8;
                                let canon = if flip {
                                    match raw_c {
                                        0 => 3u8,
                                        3 => 0u8,
                                        other => other,
                                    }
                                } else {
                                    raw_c
                                };
                                dst_row[j >> 2] |= canon << ((j & 3) * 2);
                                match canon {
                                    0 => c0 += 1,
                                    2 => c2 += 1,
                                    3 => c3 += 1,
                                    _ => {}
                                }
                            }
                            let n_obs = c0 + c2 + c3;
                            if n_obs > 0 {
                                let mu = ((c2 as f64) + 2.0 * (c3 as f64)) / (n_obs as f64);
                                let d0 = 0.0 - mu;
                                let d2 = 1.0 - mu;
                                let d3 = 2.0 - mu;
                                // Missing entries are mean-imputed (contributing 0 to SS) with denominator n_sel.
                                let ss = (c0 as f64) * d0 * d0
                                    + (c2 as f64) * d2 * d2
                                    + (c3 as f64) * d3 * d3;
                                let var = ss / (n_sel as f64);
                                *mean_out = mu;
                                *isd_out = if var.is_finite() && var > 1e-12 {
                                    1.0 / var.sqrt()
                                } else {
                                    0.0
                                };
                            } else {
                                *mean_out = 0.0;
                                *isd_out = 0.0;
                            }
                        });
                });

                start = end;
            }
            Ok((out_packed, out_mean, out_inv_sd, out_bps))
        })
        .map_err(PyRuntimeError::new_err)?;

    let packed_arr = Array2::from_shape_vec((m, out_bps), packed_flat)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok((
        PyArray2::from_owned_array(py, packed_arr),
        PyArray1::from_vec(py, row_mean),
        PyArray1::from_vec(py, row_inv_sd),
    ))
}

/// Compute `beta_std = (1 / m) * Z_tr^T v` using the exact `gblup.rs`
/// `StreamKernelMode::StandardizedAdditive` Convention-A LUT from `row_maf`,
/// returning `(beta_std, row_mean, row_inv_sd)` so PLS primal weights match
/// the dual kernel-PLS prediction on new samples.
#[pyfunction]
#[pyo3(signature = (prefix, row_source_indices, row_flip, row_maf, sample_indices, v, threads=0))]
pub(crate) fn gs_bed_standardized_ztv_f64<'py>(
    py: Python<'py>,
    prefix: String,
    row_source_indices: PyReadonlyArray1<'py, i64>,
    row_flip: PyReadonlyArray1<'py, bool>,
    row_maf: PyReadonlyArray1<'py, f32>,
    sample_indices: PyReadonlyArray1<'py, i64>,
    v: PyReadonlyArray1<'py, f64>,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let bed_prefix = normalize_plink_prefix_ml(&prefix);
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples_full == 0 {
        return Err(PyRuntimeError::new_err("no samples found in PLINK input"));
    }
    let src_rows_i64 = row_source_indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("row_source_indices must be contiguous int64"))?;
    let flips_slice = row_flip
        .as_slice()
        .map_err(|_| PyValueError::new_err("row_flip must be contiguous bool"))?;
    let maf_slice = row_maf
        .as_slice()
        .map_err(|_| PyValueError::new_err("row_maf must be contiguous float32"))?;
    let m = src_rows_i64.len();
    if m == 0 {
        return Err(PyValueError::new_err("row_source_indices must not be empty"));
    }
    if flips_slice.len() != m || maf_slice.len() != m {
        return Err(PyValueError::new_err(
            "row_flip and row_maf must have the same length as row_source_indices",
        ));
    }
    let sel = parse_index_vec_i64(
        sample_indices
            .as_slice()
            .map_err(|_| PyValueError::new_err("sample_indices must be contiguous int64"))?,
        n_samples_full,
        "sample_indices",
    )?;
    if sel.is_empty() {
        return Err(PyValueError::new_err("sample_indices must not be empty"));
    }
    let v_slice = v
        .as_slice()
        .map_err(|_| PyValueError::new_err("v must be contiguous float64"))?;
    if v_slice.len() != sel.len() {
        return Err(PyValueError::new_err(format!(
            "v length {} != sample_indices length {}",
            v_slice.len(),
            sel.len()
        )));
    }
    if v_slice.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("v must contain only finite values"));
    }

    let flips = flips_slice.to_vec();
    let mafs = maf_slice.to_vec();
    let src_rows_copy = src_rows_i64.to_vec();
    let v_vec = v_slice.to_vec();
    let pool = get_cached_pool(threads)?;

    let (beta_std, row_mean, row_inv_sd) = py
        .detach(move || -> Result<(Vec<f64>, Vec<f32>, Vec<f32>), String> {
            let mut matrix = WindowedBedMatrix::open_pread(&bed_prefix, 64)?;
            let m_packed = matrix.n_source_snps();
            let bps_full = matrix.bytes_per_snp();
            let mut src_rows = Vec::with_capacity(m);
            for &r in &src_rows_copy {
                if r < 0 || (r as usize) >= m_packed {
                    return Err(format!(
                        "row_source_indices entry {r} out of range 0..{m_packed}"
                    ));
                }
                src_rows.push(r as usize);
            }

            let inv_m = 1.0_f64 / (m as f64);
            let mut out_beta = vec![0.0_f64; m];
            let mut out_mean = vec![0.0_f32; m];
            let mut out_inv_sd = vec![0.0_f32; m];
            let slab_rows = 4096usize.min(m).max(1);
            let mut slab_buf: Vec<u8> = Vec::new();

            let mut start = 0usize;
            while start < m {
                let end = (start + slab_rows).min(m);
                let packed_slice =
                    matrix.read_packed_rows_contiguous(&src_rows[start..end], &mut slab_buf)?;
                let flips_chunk = &flips[start..end];
                let mafs_chunk = &mafs[start..end];
                let out_beta_chunk = &mut out_beta[start..end];
                let out_mean_chunk = &mut out_mean[start..end];
                let out_isd_chunk = &mut out_inv_sd[start..end];

                run_with_pool(&pool, || {
                    out_beta_chunk
                        .par_iter_mut()
                        .zip(out_mean_chunk.par_iter_mut())
                        .zip(out_isd_chunk.par_iter_mut())
                        .enumerate()
                        .for_each(|(r, ((b_out, m_out), s_out))| {
                            let src_row = &packed_slice[r * bps_full..(r + 1) * bps_full];
                            let p_f32 = mafs_chunk[r].clamp(0.0_f32, 1.0_f32);
                            let mean_f32 = 2.0_f32 * p_f32;
                            let var_f32 = 2.0_f32 * p_f32 * (1.0_f32 - p_f32);
                            let s_f32 = if var_f32 > 1e-12_f32 {
                                1.0_f32 / var_f32.sqrt()
                            } else {
                                0.0_f32
                            };
                            *m_out = mean_f32;
                            *s_out = s_f32;
                            if s_f32 == 0.0_f32 {
                                *b_out = 0.0_f64;
                                return;
                            }
                            let lut = if flips_chunk[r] {
                                [
                                    (2.0_f32 - mean_f32) * s_f32,
                                    0.0_f32,
                                    (1.0_f32 - mean_f32) * s_f32,
                                    -mean_f32 * s_f32,
                                ]
                            } else {
                                [
                                    -mean_f32 * s_f32,
                                    0.0_f32,
                                    (1.0_f32 - mean_f32) * s_f32,
                                    (2.0_f32 - mean_f32) * s_f32,
                                ]
                            };
                            let mut acc = 0.0_f64;
                            for (j, &s) in sel.iter().enumerate() {
                                let code = ((src_row[s >> 2] >> ((s & 3) * 2)) & 3u8) as usize;
                                acc += (lut[code] as f64) * v_vec[j];
                            }
                            *b_out = acc * inv_m;
                        });
                });

                start = end;
            }
            Ok((out_beta, out_mean, out_inv_sd))
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok((
        PyArray1::from_vec(py, beta_std),
        PyArray1::from_vec(py, row_mean),
        PyArray1::from_vec(py, row_inv_sd),
    ))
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

    #[test]
    fn krr_fit_predict_blas_lapack_satisfies_exact_normal_equations() {
        let n = 44;
        let p = 50;
        let (z, gram) = synthetic_standardized_z_and_gram(n, p, 123);
        let tr: Vec<usize> = (0..32).collect();
        let te: Vec<usize> = (32..n).collect();
        let y_all: Vec<f64> = (0..n)
            .map(|i| 1.1 * z[i * p] - 0.8 * z[i * p + 1] + 0.4 * z[i * p + 2])
            .collect();
        let y_tr: Vec<f64> = tr.iter().map(|&i| y_all[i]).collect();
        let alpha = 0.25;
        let (k_tr, k_te) = build_rbf_kernels_from_gram(&gram, n, &tr, &te, 0.8);
        let (yhat_tr, yhat_te, coef, y_mean) =
            fit_predict_krr_from_kernels(&k_tr, &k_te, &y_tr, tr.len(), te.len(), alpha, None, 1)
                .expect("KRR fit_predict failed");

        for r in 0..tr.len() {
            let mut lhs = alpha * coef[r];
            let mut pred = y_mean;
            for c in 0..tr.len() {
                lhs += k_tr[r * tr.len() + c] * coef[c];
                pred += k_tr[r * tr.len() + c] * coef[c];
            }
            let rhs = y_tr[r] - y_mean;
            assert!(
                (lhs - rhs).abs() < 1e-10,
                "normal eq mismatch at {r}: lhs={lhs} rhs={rhs}"
            );
            assert!(
                (pred - yhat_tr[r]).abs() < 1e-10,
                "yhat_tr mismatch at {r}: expected={pred} got={}",
                yhat_tr[r]
            );
        }
        for r in 0..te.len() {
            let mut pred = y_mean;
            for c in 0..tr.len() {
                pred += k_te[r * tr.len() + c] * coef[c];
            }
            assert!(
                (pred - yhat_te[r]).abs() < 1e-10,
                "yhat_te mismatch at {r}: expected={pred} got={}",
                yhat_te[r]
            );
        }
    }

    #[test]
    fn svr_precomputed_satisfies_kkt_and_predicts_signal() {
        let n = 48;
        let p = 60;
        let (z, gram) = synthetic_standardized_z_and_gram(n, p, 314);
        let tr: Vec<usize> = (0..36).collect();
        let te: Vec<usize> = (36..48).collect();
        let y_all: Vec<f64> = (0..n)
            .map(|i| 1.5 * z[i * p] - 1.1 * z[i * p + 2] + 0.7 * z[i * p + 5])
            .collect();
        let y_tr: Vec<f64> = tr.iter().map(|&i| y_all[i]).collect();
        let y_te: Vec<f64> = te.iter().map(|&i| y_all[i]).collect();

        let gamma_s = 1.0;
        let c_val = 2.0;
        let eps = 0.05;
        let tol = 1e-6;
        let (k_tr, k_te) = build_rbf_kernels_from_gram(&gram, n, &tr, &te, gamma_s);
        let (yhat_tr, yhat_te, dual_coef, intercept) =
            fit_predict_svm_from_kernels(&k_tr, &k_te, &y_tr, tr.len(), te.len(), c_val, eps, tol, 0)
                .expect("SVR fit failed");
        assert!(intercept.is_finite(), "intercept must be finite");

        // Dual equality constraint sum(dual_coef) == 0
        let coef_sum: f64 = dual_coef.iter().copied().sum();
        assert!(coef_sum.abs() < 1e-9, "sum(dual_coef)={coef_sum}");

        // Verify KKT optimality conditions at every training sample
        for i in 0..tr.len() {
            let c = dual_coef[i];
            assert!(c >= -c_val - 1e-12 && c <= c_val + 1e-12);
            let err = y_tr[i] - yhat_tr[i];
            if c > 1e-8 && c < c_val - 1e-8 {
                assert!((err - eps).abs() < 1e-4, "free pos KKT err={err}, eps={eps}");
            } else if c < -1e-8 && c > -c_val + 1e-8 {
                assert!((err + eps).abs() < 1e-4, "free neg KKT err={err}, eps={eps}");
            } else if c.abs() <= 1e-8 {
                assert!(err.abs() <= eps + 1e-4, "inside tube KKT err={err}, eps={eps}");
            } else if c >= c_val - 1e-8 {
                assert!(err >= eps - 1e-4, "upper bound pos KKT err={err}, eps={eps}");
            } else {
                assert!(err <= -eps + 1e-4, "upper bound neg KKT err={err}, eps={eps}");
            }
        }

        let pear_te = safe_pearson(&y_te, &yhat_te);
        assert!(pear_te > 0.5, "expected positive test pearson, got {pear_te}");
    }

    #[test]
    fn svr_handles_constant_target_and_single_sample() {
        let k1 = vec![1.0_f64];
        let y1 = vec![3.25_f64];
        let (coef1, b1) = solve_epsilon_svr_precomputed(&k1, &y1, 1, 1.0, 0.1, 1e-4, 0).unwrap();
        assert_eq!(coef1, vec![0.0]);
        assert!((b1 - 3.25).abs() < 1e-12);

        let k4 = vec![
            1.0, 0.5, 0.3, 0.2,
            0.5, 1.0, 0.4, 0.3,
            0.3, 0.4, 1.0, 0.6,
            0.2, 0.3, 0.6, 1.0,
        ];
        let y4 = vec![7.5, 7.5, 7.5, 7.5];
        let (yhat, _, coef4, b4) =
            fit_predict_svm_from_kernels(&k4, &[], &y4, 4, 0, 1.0, 0.1, 1e-6, 0).unwrap();
        assert!(coef4.iter().all(|&v| v.abs() < 1e-12));
        assert!((b4 - 7.5).abs() < 1e-12);
        assert!(yhat.iter().all(|&v| (v - 7.5).abs() < 1e-12));
    }

    #[test]
    fn svr_errors_when_max_iter_exhausted_before_convergence() {
        let n = 32;
        let p = 40;
        let (z, gram) = synthetic_standardized_z_and_gram(n, p, 2026);
        let tr: Vec<usize> = (0..n).collect();
        let y_tr: Vec<f64> = (0..n)
            .map(|i| 2.0 * z[i * p] - 1.5 * z[i * p + 1])
            .collect();
        let (k_tr, _) = build_rbf_kernels_from_gram(&gram, n, &tr, &[], 1.0);
        let err = solve_epsilon_svr_precomputed(&k_tr, &y_tr, n, 2.0, 0.05, 1e-3, 1)
            .expect_err("expected non-convergence error for max_iter=1");
        assert!(
            err.contains("did not converge"),
            "unexpected error message: {err}"
        );
    }
}
