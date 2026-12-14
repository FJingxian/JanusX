# -*- coding: utf-8 -*-
"""
Low-memory Rust + GPU kernel ML routes for GS (KRR, SVM, PLS).

All three models share a single standardized Gram matrix G = (1/m) Z Z^T
computed directly from 2-bit packed PLINK BED/PGEN genotypes via Rust + GPU
(grm_bed_f64_from_meta with method=2), reducing peak memory from O(n * p)
to O(n^2).
"""
from __future__ import annotations

import logging
import os
import typing
import warnings
import numpy as np

KERNEL_ML_METHODS: frozenset[str] = frozenset({"KRR", "SVM", "PLS"})
PACKED_RUST_ML_METHODS: frozenset[str] = frozenset({"KRR", "SVM", "PLS", "ENET", "GBDT"})


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return bool(default)
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}


def rust_kernel_ml_available(method: str, jxrs: typing.Any) -> bool:
    m = str(method).strip().upper()
    if m == "ENET":
        if not _env_enabled("JX_GS_ML_ENET_RUST", default=True):
            return False
        return bool(
            jxrs is not None
            and hasattr(jxrs, "gs_enet_cv_tune_bed_f64")
            and hasattr(jxrs, "gs_enet_fit_predict_bed_f64")
        )
    if m == "GBDT":
        if not _env_enabled("JX_GS_ML_GBDT_RUST", default=True):
            return False
        return bool(
            jxrs is not None
            and hasattr(jxrs, "gs_gbdt_cv_tune_bed_f64")
            and hasattr(jxrs, "gs_gbdt_fit_predict_bed_f64")
        )
    if not rust_dense_kernel_ml_available(m, jxrs):
        return False
    return bool(jxrs is not None and hasattr(jxrs, "grm_bed_f64_from_meta"))


def rust_dense_kernel_ml_available(method: str, jxrs: typing.Any) -> bool:
    m = str(method).strip().upper()
    if m not in KERNEL_ML_METHODS:
        return False
    if not _env_enabled("JX_GS_ML_KERNEL_RUST", default=True):
        return False
    if jxrs is None:
        return False
    if m == "KRR":
        return bool(
            hasattr(jxrs, "gs_krr_fit_predict_from_gram_f64")
            and hasattr(jxrs, "gs_krr_cv_tune_from_gram_f64")
        )
    if m == "PLS":
        return bool(
            hasattr(jxrs, "gs_kpls_fit_predict_from_gram_f64")
            and hasattr(jxrs, "gs_kpls_cv_tune_from_gram_f64")
        )
    if m == "SVM":
        return bool(
            hasattr(jxrs, "gs_svm_fit_predict_from_gram_f64")
            and hasattr(jxrs, "gs_svm_cv_tune_from_gram_f64")
        )
    return False


def can_use_dense_kernel_ml(
    method: str,
    jxrs: typing.Any,
    *,
    save_model_artifact: bool = False,
) -> bool:
    if save_model_artifact:
        return False
    return rust_dense_kernel_ml_available(method, jxrs)


def rust_dense_enet_available(method: str, jxrs: typing.Any) -> bool:
    if str(method).strip().upper() != "ENET":
        return False
    if not _env_enabled("JX_GS_ML_ENET_RUST", default=True):
        return False
    return bool(
        jxrs is not None
        and hasattr(jxrs, "gs_enet_cv_tune_dense_f64")
        and hasattr(jxrs, "gs_enet_fit_predict_dense_f64")
    )


def can_use_dense_enet_ml(
    method: str,
    jxrs: typing.Any,
    *,
    save_model_artifact: bool = False,
) -> bool:
    if save_model_artifact:
        return False
    return rust_dense_enet_available(method, jxrs)


def rust_dense_gbdt_available(method: str, jxrs: typing.Any) -> bool:
    if str(method).strip().upper() != "GBDT":
        return False
    if not _env_enabled("JX_GS_ML_GBDT_RUST", default=True):
        return False
    return bool(
        jxrs is not None
        and hasattr(jxrs, "gs_gbdt_cv_tune_dense_f64")
        and hasattr(jxrs, "gs_gbdt_fit_predict_dense_f64")
    )


def can_use_dense_gbdt_ml(
    method: str,
    jxrs: typing.Any,
    *,
    save_model_artifact: bool = False,
) -> bool:
    if save_model_artifact:
        return False
    return rust_dense_gbdt_available(method, jxrs)


def can_use_packed_kernel_ml(
    method: str,
    packed_ctx: dict[str, typing.Any] | None,
    jxrs: typing.Any,
    *,
    save_model_artifact: bool = False,
) -> bool:
    if save_model_artifact:
        return False
    if str(method).strip().upper() not in PACKED_RUST_ML_METHODS:
        return False
    if not isinstance(packed_ctx, dict):
        return False
    if str(packed_ctx.get("source_prefix", "") or "").strip() == "":
        return False
    return rust_kernel_ml_available(method, jxrs)


def ensure_standardized_gram_for_packed_ctx(
    packed_ctx: dict[str, typing.Any],
    sample_indices: np.ndarray,
    *,
    n_jobs: int,
    jxrs: typing.Any,
    meta_helper: typing.Callable[..., tuple],
) -> tuple[np.ndarray, dict[int, int]]:
    """
    Build (or reuse cached) standardized Gram matrix G = (1/m) Z Z^T for
    `sample_indices` using Rust + GPU 2-bit streaming (`grm_bed_f64_from_meta`,
    method=2). Returns (gram_f64, global_idx_to_local_pos).
    """
    sidx = np.unique(np.ascontiguousarray(np.asarray(sample_indices, dtype=np.int64).reshape(-1)))
    if int(sidx.size) == 0:
        raise ValueError("sample_indices must not be empty for kernel ML Gram build.")

    cache = packed_ctx.get("__gs_ml_std_gram_cache__")
    if isinstance(cache, dict):
        cached_sidx = cache.get("sample_indices")
        cached_gram = cache.get("gram")
        cached_map = cache.get("idx_map")
        if (
            isinstance(cached_sidx, np.ndarray)
            and isinstance(cached_gram, np.ndarray)
            and isinstance(cached_map, dict)
            and int(cached_sidx.size) >= int(sidx.size)
            and all(int(x) in cached_map for x in sidx.tolist())
        ):
            return cached_gram, cached_map

    n_samples_total = int(packed_ctx.get("n_samples", 0) or 0)
    full_identity = bool(
        n_samples_total > 0
        and int(sidx.size) == n_samples_total
        and np.array_equal(sidx, np.arange(n_samples_total, dtype=np.int64))
    )
    block_cols = int(
        max(
            1,
            int(
                packed_ctx.get(
                    "__gblup_grm_block_rows__",
                    min(4096, int(sidx.size)),
                )
            ),
        )
    )
    (
        source_prefix,
        _site_keep_arg,
        row_source_indices_arg,
        row_flip_arg,
        row_maf_arg,
        mmap_window_mb,
    ) = meta_helper(packed_ctx, block_rows=int(block_cols))

    sidx_arg = None if full_identity else sidx
    gram_raw = jxrs.grm_bed_f64_from_meta(
        source_prefix,
        row_source_indices_arg,
        row_flip_arg,
        row_maf_arg,
        sample_indices=sidx_arg,
        method=2,  # StreamKernelMode::StandardizedAdditive: G = (1/m) Z Z^T
        block_cols=int(block_cols),
        threads=max(1, int(n_jobs)),
        progress_callback=None,
        progress_every=0,
        mmap_window_mb=int(mmap_window_mb),
    )
    gram = np.ascontiguousarray(np.asarray(gram_raw, dtype=np.float64), dtype=np.float64)
    gram = 0.5 * (gram + gram.T)
    idx_map = {int(g_idx): int(pos) for pos, g_idx in enumerate(sidx.tolist())}
    packed_ctx["__gs_ml_std_gram_cache__"] = {
        "sample_indices": sidx,
        "gram": gram,
        "idx_map": idx_map,
    }
    return gram, idx_map


def _map_global_to_local(
    global_indices: np.ndarray,
    idx_map: dict[int, int],
) -> np.ndarray:
    arr = np.asarray(global_indices, dtype=np.int64).reshape(-1)
    if int(arr.size) == 0:
        return np.zeros((0,), dtype=np.int64)
    return np.ascontiguousarray(
        np.fromiter((idx_map[int(x)] for x in arr.tolist()), dtype=np.int64, count=int(arr.size)),
        dtype=np.int64,
    )


def _safe_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if int(np.sum(mask)) < 2:
        return float("nan"), float("nan"), float("nan")
    yt = yt[mask]
    yp = yp[mask]
    err = yt - yp
    sse = float(np.dot(err, err))
    yc = yt - float(np.mean(yt))
    sst = float(np.dot(yc, yc))
    r2 = (1.0 - sse / sst) if sst > 1e-24 else 0.0
    rmse = float(np.sqrt(sse / float(yt.size)))
    ypc = yp - float(np.mean(yp))
    denom = float(np.sqrt(float(np.dot(yc, yc)) * float(np.dot(ypc, ypc))))
    pear = float(np.clip(float(np.dot(yc, ypc)) / denom, -1.0, 1.0)) if denom > 1e-24 else 0.0
    return r2, pear, rmse


def _validate_finite_y_train(y_train: np.ndarray) -> np.ndarray:
    y = np.ascontiguousarray(
        np.asarray(y_train, dtype=np.float64).reshape(-1), dtype=np.float64
    )
    if int(y.size) == 0:
        raise ValueError("Phenotype y_train must not be empty.")
    if not bool(np.isfinite(y).all()):
        bad = int(np.count_nonzero(~np.isfinite(y)))
        raise ValueError(
            f"Phenotype y_train contains {bad} non-finite value(s) (NaN or Inf)."
        )
    return y


def _resolve_dense_gram_budget_bytes() -> tuple[int | None, int | None]:
    """Return (budget_bytes, effective_available_bytes) for dense kernel Gram allocation."""
    raw_mb = str(os.getenv("JX_GS_ML_GRAM_MAX_MEM_MB", "")).strip()
    if raw_mb:
        try:
            mb = float(raw_mb)
            if np.isfinite(mb) and mb > 0.0:
                return max(1, int(round(mb * 1024.0 * 1024.0))), None
        except ValueError:
            pass

    effective_avail: int | None = None
    try:
        from janusx.script._common.memory import detect_available_host_memory_bytes

        avail_bytes, limit_bytes, rss_bytes = detect_available_host_memory_bytes()
        if avail_bytes is not None:
            effective_avail = max(0, int(avail_bytes))
        if limit_bytes is not None and int(limit_bytes) > 0:
            limit_avail = max(0, int(limit_bytes) - int(rss_bytes or 0))
            effective_avail = (
                limit_avail
                if effective_avail is None
                else min(effective_avail, limit_avail)
            )
    except Exception:
        effective_avail = None

    if effective_avail is None:
        return None, None
    budget_bytes = (effective_avail * 95) // 100
    return int(budget_bytes), int(effective_avail)


def _tune_svm_precomputed_from_gram(
    gram: np.ndarray,
    train_local: np.ndarray,
    y_train: np.ndarray,
    *,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
) -> dict[str, typing.Any]:
    y = _validate_finite_y_train(y_train)
    n_splits = max(2, min(int(cv_folds), max(2, int(train_local.size))))
    bg, bc, beps, br2, bp, brmse = jxrs.gs_svm_cv_tune_from_gram_f64(
        gram,
        train_local,
        y,
        gamma_grid=None,
        c_grid=None,
        epsilon_grid=None,
        cv_folds=int(n_splits),
        seed=int(seed),
        tol=1e-3,
        threads=max(1, int(n_jobs)),
    )
    return {
        "params": {
            "C": float(bc),
            "epsilon": float(beps),
            "gamma_scaled": float(bg),
        },
        "pve": float(br2),
        "best_metrics": {
            "pearson": float(bp),
            "r2": float(br2),
            "rmse": float(brmse),
        },
        "backend": "rust_gpu_kernel",
    }


def tune_kernel_ml_from_gram(
    method: str,
    gram: np.ndarray,
    idx_map: dict[int, int],
    train_global_indices: np.ndarray,
    y_train: np.ndarray,
    *,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
) -> dict[str, typing.Any]:
    m = str(method).strip().upper()
    tr_loc = _map_global_to_local(train_global_indices, idx_map)
    y = _validate_finite_y_train(y_train)
    folds = max(2, min(int(cv_folds), max(2, int(tr_loc.size))))

    if m == "KRR":
        bg, ba, br2, bp, brmse = jxrs.gs_krr_cv_tune_from_gram_f64(
            gram,
            tr_loc,
            y,
            gamma_grid=None,
            alpha_grid=None,
            cv_folds=int(folds),
            seed=int(seed),
            refine=True,
            threads=max(1, int(n_jobs)),
        )
        return {
            "params": {"gamma_scaled": float(bg), "alpha": float(ba)},
            "pve": float(br2),
            "best_metrics": {"r2": float(br2), "pearson": float(bp), "rmse": float(brmse)},
            "backend": "rust_gpu_kernel",
        }

    if m == "PLS":
        max_comp = min(64, max(1, int(tr_loc.size) - max(1, int(np.ceil(tr_loc.size / folds)))))
        cands = list(range(1, max_comp + 1))
        bk, br2, bp, brmse = jxrs.gs_kpls_cv_tune_from_gram_f64(
            gram,
            tr_loc,
            y,
            candidate_components=cands,
            cv_folds=int(folds),
            seed=int(seed),
            threads=max(1, int(n_jobs)),
        )
        return {
            "params": {"n_components": int(bk)},
            "pve": float(br2),
            "best_metrics": {"r2": float(br2), "pearson": float(bp), "rmse": float(brmse)},
            "backend": "rust_gpu_kernel",
        }

    if m == "SVM":
        return _tune_svm_precomputed_from_gram(
            gram,
            tr_loc,
            y,
            cv_folds=int(folds),
            seed=int(seed),
            n_jobs=max(1, int(n_jobs)),
            jxrs=jxrs,
        )

    raise ValueError(f"Unsupported kernel ML method: {method}")


def fit_predict_kernel_ml_from_gram(
    method: str,
    gram: np.ndarray,
    idx_map: dict[int, int],
    train_global_indices: np.ndarray,
    test_global_indices: np.ndarray,
    y_train: np.ndarray,
    *,
    params: dict[str, typing.Any] | None,
    need_train_pred: bool,
    train_pred_local_idx: np.ndarray | None,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
) -> tuple[np.ndarray, np.ndarray, float]:
    m = str(method).strip().upper()
    tr_loc = _map_global_to_local(train_global_indices, idx_map)
    te_loc = _map_global_to_local(test_global_indices, idx_map)
    y = _validate_finite_y_train(y_train)

    pve = float("nan")
    if params is None:
        tuned = tune_kernel_ml_from_gram(
            m,
            gram,
            idx_map,
            train_global_indices,
            y,
            cv_folds=int(cv_folds),
            seed=int(seed),
            n_jobs=max(1, int(n_jobs)),
            jxrs=jxrs,
        )
        params = dict(tuned["params"])
        pve = float(tuned.get("pve", float("nan")))

    if m == "KRR":
        gamma_s = float(params.get("gamma_scaled", 1.0))
        alpha = float(params.get("alpha", 1.0))
        yhat_tr_full, yhat_te, _coef, _y_mean = jxrs.gs_krr_fit_predict_from_gram_f64(
            gram,
            tr_loc,
            te_loc,
            y,
            gamma_scaled=gamma_s,
            alpha=alpha,
            threads=max(1, int(n_jobs)),
        )
    elif m == "PLS":
        n_comp = int(params.get("n_components", 4))
        yhat_tr_full, yhat_te, _alpha_c, _intercept, _used_k = jxrs.gs_kpls_fit_predict_from_gram_f64(
            gram,
            tr_loc,
            te_loc,
            y,
            n_components=max(1, n_comp),
            threads=max(1, int(n_jobs)),
        )
    elif m == "SVM":
        gamma_s = float(params.get("gamma_scaled", 1.0))
        c_val = float(params.get("C", 1.0))
        eps_val = float(params.get("epsilon", 0.1))
        yhat_tr_full, yhat_te, _dual_coef, _intercept = jxrs.gs_svm_fit_predict_from_gram_f64(
            gram,
            tr_loc,
            te_loc,
            y,
            gamma_scaled=gamma_s,
            c_val=c_val,
            epsilon=eps_val,
            tol=1e-3,
            max_iter=0,
            threads=max(1, int(n_jobs)),
        )
    else:
        raise ValueError(f"Unsupported kernel ML method: {method}")

    if need_train_pred:
        yhat_tr_arr = np.asarray(yhat_tr_full, dtype=np.float64).reshape(-1)
        if train_pred_local_idx is None:
            yhat_tr = yhat_tr_arr
        elif int(train_pred_local_idx.size) == 0:
            yhat_tr = np.zeros((0,), dtype=np.float64)
        else:
            yhat_tr = yhat_tr_arr[np.asarray(train_pred_local_idx, dtype=np.int64).reshape(-1)]
    else:
        yhat_tr = np.zeros((0,), dtype=np.float64)

    yhat_te_arr = (
        np.asarray(yhat_te, dtype=np.float64).reshape(-1)
        if int(te_loc.size) > 0
        else np.zeros((0,), dtype=np.float64)
    )
    if not np.isfinite(pve) and int(yhat_tr_full.size) == int(y.size) and int(y.size) >= 2:
        pve, _, _ = _safe_metrics(y, np.asarray(yhat_tr_full, dtype=np.float64))
    return yhat_tr.reshape(-1, 1), yhat_te_arr.reshape(-1, 1), float(pve)


def build_standardized_gram_from_dense(
    Xtrain: np.ndarray,
    Xtest: np.ndarray | None,
    *,
    chunk_rows: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build standardized Gram matrix G = (1 / m_valid) Z Z^T for dense marker-by-sample
    matrices `Xtrain` (m, n_train) and optional `Xtest` (m, n_test).

    Marker means and standard deviations are computed strictly from `Xtrain` (with
    mean imputation for non-finite values and monomorphic markers dropped) so there
    is zero test-set leakage.
    """
    x_tr = np.asarray(Xtrain)
    if x_tr.ndim != 2:
        raise ValueError(f"Xtrain must be 2D (markers x samples), got shape={x_tr.shape}")
    n_markers = int(x_tr.shape[0])
    n_train = int(x_tr.shape[1])
    if n_train <= 0:
        raise ValueError("Xtrain must have at least 1 training sample.")

    x_te: np.ndarray | None = None
    n_test = 0
    if Xtest is not None:
        arr_te = np.asarray(Xtest)
        if arr_te.ndim != 2:
            raise ValueError(f"Xtest must be 2D (markers x samples), got shape={arr_te.shape}")
        if int(arr_te.shape[1]) > 0:
            if int(arr_te.shape[0]) != n_markers:
                raise ValueError(
                    f"Xtest marker count ({arr_te.shape[0]}) != Xtrain marker count ({n_markers})"
                )
            x_te = arr_te
            n_test = int(arr_te.shape[1])

    n_total = n_train + n_test
    gram_bytes = int(n_total) * int(n_total) * np.dtype(np.float64).itemsize
    budget_bytes, effective_avail = _resolve_dense_gram_budget_bytes()
    if budget_bytes is not None and gram_bytes > budget_bytes:
        need_gib = float(gram_bytes) / float(1024 ** 3)
        budget_gib = float(budget_bytes) / float(1024 ** 3)
        avail_txt = (
            f" (available={float(effective_avail) / float(1024 ** 3):.2f} GiB)"
            if effective_avail is not None
            else ""
        )
        raise MemoryError(
            f"Dense kernel ML Gram matrix requires {need_gib:.2f} GiB "
            f"(n_total={n_total}, float64 {n_total}x{n_total}), exceeding memory budget "
            f"{budget_gib:.2f} GiB{avail_txt}. Use a linear/streaming model (-BLUP, -ENET, -GBDT) "
            "or set JX_GS_ML_GRAM_MAX_MEM_MB explicitly."
        )

    tr_idx = np.arange(n_train, dtype=np.int64)
    te_idx = np.arange(n_train, n_total, dtype=np.int64)
    if n_markers == 0:
        return np.zeros((n_total, n_total), dtype=np.float64), tr_idx, te_idx

    try:
        from scipy.linalg import blas as _scipy_blas

        dsyrk = _scipy_blas.dsyrk
    except Exception:
        dsyrk = None

    gram_f = np.zeros((n_total, n_total), dtype=np.float64, order="F")
    step = max(1, int(chunk_rows))
    m_valid = 0
    for st in range(0, n_markers, step):
        ed = min(st + step, n_markers)
        tr_blk = np.asarray(x_tr[st:ed], dtype=np.float64)
        tr_fin = np.isfinite(tr_blk)
        cnt = np.sum(tr_fin, axis=1, dtype=np.int64)
        tr_sum = np.sum(np.where(tr_fin, tr_blk, 0.0), axis=1, dtype=np.float64)
        mu = np.divide(
            tr_sum,
            cnt,
            out=np.zeros_like(tr_sum, dtype=np.float64),
            where=cnt > 0,
        )
        tr_c = np.where(tr_fin, tr_blk - mu[:, None], 0.0)
        var = np.mean(tr_c * tr_c, axis=1, dtype=np.float64)
        keep = (cnt > 0) & np.isfinite(var) & (var > 1e-12)
        n_keep = int(np.count_nonzero(keep))
        if n_keep == 0:
            continue
        inv_sd = 1.0 / np.sqrt(var[keep])
        z_tr = tr_c[keep] * inv_sd[:, None]
        if x_te is not None:
            te_blk = np.asarray(x_te[st:ed], dtype=np.float64)[keep]
            te_fin = np.isfinite(te_blk)
            mu_k = mu[keep][:, None]
            z_te = np.where(te_fin, te_blk - mu_k, 0.0) * inv_sd[:, None]
            z_all = np.concatenate([z_tr, z_te], axis=1)
        else:
            z_all = z_tr
        z_all_c = np.ascontiguousarray(z_all, dtype=np.float64)
        if dsyrk is not None:
            # z_all_c is C-contiguous (n_keep, n_total), so z_all_c.T is a zero-copy
            # F-contiguous (n_total, n_keep) view. dsyrk(trans=0, lower=0, overwrite_c=1)
            # updates the upper triangle of gram_f in-place: G += (z_all.T) @ (z_all.T).T.
            dsyrk(1.0, z_all_c.T, beta=1.0, c=gram_f, trans=0, lower=0, overwrite_c=1)
        else:
            gram_f += z_all_c.T @ z_all_c
        m_valid += n_keep

    if m_valid > 0:
        gram_f /= float(m_valid)
        if dsyrk is not None:
            for i in range(n_total - 1):
                gram_f[i + 1 :, i] = gram_f[i, i + 1 :]
        else:
            for i in range(n_total - 1):
                avg = 0.5 * (gram_f[i, i + 1 :] + gram_f[i + 1 :, i])
                gram_f[i, i + 1 :] = avg
                gram_f[i + 1 :, i] = avg

    # Since gram_f is symmetric and F-contiguous, gram_f.T is a zero-copy C-contiguous view.
    return gram_f.T, tr_idx, te_idx


def fit_predict_kernel_ml_from_dense(
    method: str,
    Xtrain: np.ndarray,
    Xtest: np.ndarray | None,
    y_train: np.ndarray,
    *,
    params: dict[str, typing.Any] | None,
    need_train_pred: bool,
    train_pred_local_idx: np.ndarray | None,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
) -> tuple[np.ndarray, np.ndarray, float]:
    m = str(method).strip().upper()
    y = _validate_finite_y_train(y_train)
    gram, tr_idx, te_idx = build_standardized_gram_from_dense(Xtrain, Xtest)
    n_total = int(gram.shape[0])
    idx_map = {i: i for i in range(n_total)}
    effective_params = params
    if effective_params is None and int(tr_idx.size) < 4:
        if m == "KRR":
            effective_params = {"gamma_scaled": 1.0, "alpha": 1.0}
        elif m == "PLS":
            effective_params = {"n_components": 1}
        elif m == "SVM":
            effective_params = {"gamma_scaled": 1.0, "C": 1.0, "epsilon": 0.1}
    return fit_predict_kernel_ml_from_gram(
        m,
        gram,
        idx_map,
        tr_idx,
        te_idx,
        y,
        params=effective_params,
        need_train_pred=need_train_pred,
        train_pred_local_idx=train_pred_local_idx,
        cv_folds=cv_folds,
        seed=seed,
        n_jobs=n_jobs,
        jxrs=jxrs,
    )


def tune_enet_packed(
    packed_ctx: dict[str, typing.Any],
    train_global_indices: np.ndarray,
    y_train: np.ndarray,
    *,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
    meta_helper: typing.Callable[..., tuple],
) -> dict[str, typing.Any]:
    tr_g = np.ascontiguousarray(np.asarray(train_global_indices, dtype=np.int64).reshape(-1), dtype=np.int64)
    y = np.ascontiguousarray(np.asarray(y_train, dtype=np.float64).reshape(-1), dtype=np.float64)
    (
        source_prefix,
        _site_keep_arg,
        row_source_indices_arg,
        row_flip_arg,
        _row_maf_arg,
        _mmap_window_mb,
    ) = meta_helper(packed_ctx, block_rows=4096)
    folds = max(2, min(int(cv_folds), max(2, int(tr_g.size))))
    n_markers_active = int(np.asarray(row_source_indices_arg).reshape(-1).size)
    active_cap, _ = _resolve_enet_active_set_limits(int(tr_g.size), n_markers_active)
    screen_k = min(8192, int(active_cap))
    ba, bl1, br2, bp, brmse = jxrs.gs_enet_cv_tune_bed_f64(
        source_prefix,
        row_source_indices_arg,
        row_flip_arg,
        tr_g,
        y,
        alpha_grid=None,
        l1_ratio_grid=None,
        cv_folds=int(folds),
        screen_k=int(screen_k),
        seed=int(seed),
        tol=1e-3,
        threads=max(1, int(n_jobs)),
    )
    return {
        "params": {"alpha": float(ba), "l1_ratio": float(bl1)},
        "pve": float(br2),
        "best_metrics": {"r2": float(br2), "pearson": float(bp), "rmse": float(brmse)},
        "backend": "rust_gpu_enet",
    }


def _resolve_enet_active_set_limits(n_train: int, n_markers: int) -> tuple[int, int]:
    """Compute memory-bounded (active_cap, max_outer) for Rust ENET active-set solver."""
    m = max(1, int(n_markers))
    n = max(1, int(n_train))

    raw_outer = str(os.getenv("JX_GS_ENET_MAX_OUTER", "")).strip()
    if raw_outer:
        try:
            max_outer = max(1, int(raw_outer))
        except ValueError:
            max_outer = 64
    else:
        max_outer = 64

    raw_cap = str(os.getenv("JX_GS_ENET_ACTIVE_CAP", "")).strip()
    if raw_cap:
        try:
            parsed_cap = int(raw_cap)
            if parsed_cap > 0:
                return min(m, parsed_cap), max_outer
        except ValueError:
            pass

    budget_bytes: int | None = None
    effective_avail: int | None = None
    raw_mem_mb = str(os.getenv("JX_GS_ENET_ACTIVE_MEM_MB", "")).strip()
    if raw_mem_mb:
        try:
            mb = float(raw_mem_mb)
            if np.isfinite(mb) and mb > 0.0:
                budget_bytes = int(mb * 1024.0 * 1024.0)
        except ValueError:
            budget_bytes = None

    if budget_bytes is None:
        try:
            from janusx.script._common.memory import detect_available_host_memory_bytes

            avail_bytes, limit_bytes, rss_bytes = detect_available_host_memory_bytes()
            if avail_bytes is not None:
                effective_avail = max(0, int(avail_bytes))
            if limit_bytes is not None and int(limit_bytes) > 0:
                limit_avail = max(0, int(limit_bytes) - int(rss_bytes or 0))
                effective_avail = (
                    limit_avail
                    if effective_avail is None
                    else min(effective_avail, limit_avail)
                )
        except Exception:
            effective_avail = None

        if effective_avail is None:
            budget_bytes = 512 * 1024 * 1024
        else:
            # Strictly respect 20% of available host RAM, capped at 1 GiB (no hard floor).
            budget_bytes = min(1024 * 1024 * 1024, int(effective_avail * 0.20))

    # Each active SNP stores n_train float32 values plus small f64/index metadata.
    row_bytes = max(1, n * 4 + 64)
    mem_cap = int(budget_bytes // row_bytes)
    min_required = min(m, 64)
    if mem_cap < min_required:
        avail_msg = (
            f"{effective_avail / (1024 ** 2):.1f} MiB available"
            if effective_avail is not None
            else "unknown available RAM"
        )
        raise MemoryError(
            f"Insufficient memory budget for ENET active set: n_train={n}, "
            f"row_bytes={row_bytes}, budget={budget_bytes / (1024 ** 2):.1f} MiB "
            f"({avail_msg}), max_rows={mem_cap} < min_required={min_required}. "
            "Reduce sample/marker size (--hash-dim / -maf / --ldprune) or set "
            "JX_GS_ENET_ACTIVE_MEM_MB explicitly."
        )
    upper = min(m, 131_072)
    active_cap = min(upper, mem_cap)
    return int(active_cap), int(max_outer)


def fit_predict_enet_packed(
    packed_ctx: dict[str, typing.Any],
    train_global_indices: np.ndarray,
    test_global_indices: np.ndarray,
    y_train: np.ndarray,
    *,
    params: dict[str, typing.Any] | None,
    need_train_pred: bool,
    train_pred_local_idx: np.ndarray | None,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
    meta_helper: typing.Callable[..., tuple],
) -> tuple[np.ndarray, np.ndarray, float]:
    tr_g = np.ascontiguousarray(np.asarray(train_global_indices, dtype=np.int64).reshape(-1), dtype=np.int64)
    te_g = np.ascontiguousarray(np.asarray(test_global_indices, dtype=np.int64).reshape(-1), dtype=np.int64)
    y = np.ascontiguousarray(np.asarray(y_train, dtype=np.float64).reshape(-1), dtype=np.float64)
    (
        source_prefix,
        _site_keep_arg,
        row_source_indices_arg,
        row_flip_arg,
        _row_maf_arg,
        _mmap_window_mb,
    ) = meta_helper(packed_ctx, block_rows=4096)
    n_markers_active = int(np.asarray(row_source_indices_arg).reshape(-1).size)
    active_cap, max_outer = _resolve_enet_active_set_limits(int(tr_g.size), n_markers_active)

    pve = float("nan")
    if params is None and hasattr(jxrs, "gs_enet_tune_and_fit_predict_bed_f64"):
        folds = max(2, min(int(cv_folds), max(2, int(tr_g.size))))
        screen_k = min(8192, int(active_cap))
        (
            yhat_tr_full,
            yhat_te,
            nz_rows,
            _nz_betas,
            _y_mean,
            conv,
            cd_conv,
            kkt_violators_left,
            max_kkt_violation,
            alpha_val,
            l1_val,
            pve_cv,
        ) = jxrs.gs_enet_tune_and_fit_predict_bed_f64(
            source_prefix,
            row_source_indices_arg,
            row_flip_arg,
            tr_g,
            te_g,
            y,
            alpha_grid=None,
            l1_ratio_grid=None,
            cv_folds=int(folds),
            screen_k=int(screen_k),
            seed=int(seed),
            tune_tol=1e-3,
            fit_tol=1e-4,
            max_outer=int(max_outer),
            active_cap=int(active_cap),
            threads=max(1, int(n_jobs)),
        )
        alpha_val = float(alpha_val)
        l1_val = float(l1_val)
        pve = float(pve_cv)
    else:
        if params is None:
            tuned = tune_enet_packed(
                packed_ctx,
                tr_g,
                y,
                cv_folds=int(cv_folds),
                seed=int(seed),
                n_jobs=max(1, int(n_jobs)),
                jxrs=jxrs,
                meta_helper=meta_helper,
            )
            params = dict(tuned["params"])
            pve = float(tuned.get("pve", float("nan")))

        alpha_val = float(params.get("alpha", params.get("enet__alpha", 0.05)))
        l1_val = float(params.get("l1_ratio", params.get("enet__l1_ratio", 0.5)))
        (
            yhat_tr_full,
            yhat_te,
            nz_rows,
            _nz_betas,
            _y_mean,
            conv,
            cd_conv,
            kkt_violators_left,
            max_kkt_violation,
        ) = jxrs.gs_enet_fit_predict_bed_f64(
            source_prefix,
            row_source_indices_arg,
            row_flip_arg,
            tr_g,
            te_g,
            y,
            alpha=alpha_val,
            l1_ratio=l1_val,
            tol=1e-4,
            max_outer=int(max_outer),
            active_cap=int(active_cap),
            threads=max(1, int(n_jobs)),
        )

    if not bool(conv):
        msg = (
            f"ENET did not fully converge (alpha={alpha_val:.6g}, l1_ratio={l1_val:.4g}, "
            f"nz={int(np.asarray(nz_rows).size)}, active_cap={int(active_cap)}, "
            f"max_outer={int(max_outer)}, cd_converged={bool(cd_conv)}, "
            f"kkt_violators_left={int(kkt_violators_left)}, "
            f"max_kkt_violation={float(max_kkt_violation):.6e})"
        )
        logging.getLogger("janusx.gs").warning(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if _env_enabled("JX_GS_ENET_STRICT_CONVERGENCE", default=False):
            raise RuntimeError(msg)
    if need_train_pred:
        yhat_tr_arr = np.asarray(yhat_tr_full, dtype=np.float64).reshape(-1)
        if train_pred_local_idx is None:
            yhat_tr = yhat_tr_arr
        elif int(train_pred_local_idx.size) == 0:
            yhat_tr = np.zeros((0,), dtype=np.float64)
        else:
            yhat_tr = yhat_tr_arr[np.asarray(train_pred_local_idx, dtype=np.int64).reshape(-1)]
    else:
        yhat_tr = np.zeros((0,), dtype=np.float64)

    yhat_te_arr = (
        np.asarray(yhat_te, dtype=np.float64).reshape(-1)
        if int(te_g.size) > 0
        else np.zeros((0,), dtype=np.float64)
    )
    if not np.isfinite(pve) and int(yhat_tr_full.size) == int(y.size) and int(y.size) >= 2:
        pve, _, _ = _safe_metrics(y, np.asarray(yhat_tr_full, dtype=np.float64))
    return yhat_tr.reshape(-1, 1), yhat_te_arr.reshape(-1, 1), float(pve)


def fit_predict_enet_from_dense(
    Xtrain: np.ndarray,
    Xtest: np.ndarray | None,
    y_train: np.ndarray,
    *,
    params: dict[str, typing.Any] | None,
    need_train_pred: bool,
    train_pred_local_idx: np.ndarray | None,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
) -> tuple[np.ndarray, np.ndarray, float]:
    x_tr = np.ascontiguousarray(np.asarray(Xtrain, dtype=np.float32), dtype=np.float32)
    if x_tr.ndim != 2:
        raise ValueError(f"Xtrain must be 2D (markers x samples), got shape={x_tr.shape}")
    n_markers = int(x_tr.shape[0])
    n_train = int(x_tr.shape[1])
    y = _validate_finite_y_train(y_train)
    if int(y.size) != n_train:
        raise ValueError(
            f"Phenotype y_train length ({y.size}) != Xtrain sample count ({n_train})"
        )

    x_te: np.ndarray | None = None
    n_test = 0
    if Xtest is not None:
        arr_te = np.asarray(Xtest, dtype=np.float32)
        if arr_te.ndim != 2:
            raise ValueError(f"Xtest must be 2D (markers x samples), got shape={arr_te.shape}")
        if int(arr_te.shape[1]) > 0:
            if int(arr_te.shape[0]) != n_markers:
                raise ValueError(
                    f"Xtest marker count ({arr_te.shape[0]}) != Xtrain marker count ({n_markers})"
                )
            x_te = np.ascontiguousarray(arr_te, dtype=np.float32)
            n_test = int(x_te.shape[1])

    active_cap, max_outer = _resolve_enet_active_set_limits(n_train, max(1, n_markers))
    effective_params = params
    if effective_params is None and n_train < 4:
        effective_params = {"alpha": 0.1, "l1_ratio": 0.5}

    pve = float("nan")
    if effective_params is None and hasattr(jxrs, "gs_enet_tune_and_fit_predict_dense_f64"):
        folds = max(2, min(int(cv_folds), max(2, n_train)))
        screen_k = min(8192, int(active_cap))
        (
            yhat_tr_full,
            yhat_te,
            nz_rows,
            _nz_betas,
            _y_mean,
            conv,
            cd_conv,
            kkt_violators_left,
            max_kkt_violation,
            alpha_val,
            l1_val,
            pve_cv,
        ) = jxrs.gs_enet_tune_and_fit_predict_dense_f64(
            x_tr,
            x_te,
            y,
            alpha_grid=None,
            l1_ratio_grid=None,
            cv_folds=int(folds),
            screen_k=int(screen_k),
            seed=int(seed),
            tune_tol=1e-3,
            fit_tol=1e-4,
            max_outer=int(max_outer),
            active_cap=int(active_cap),
            threads=max(1, int(n_jobs)),
        )
        alpha_val = float(alpha_val)
        l1_val = float(l1_val)
        pve = float(pve_cv)
    else:
        if effective_params is None:
            folds = max(2, min(int(cv_folds), max(2, n_train)))
            screen_k = min(8192, int(active_cap))
            ba, bl1, br2, _bp, _brmse = jxrs.gs_enet_cv_tune_dense_f64(
                x_tr,
                y,
                alpha_grid=None,
                l1_ratio_grid=None,
                cv_folds=int(folds),
                screen_k=int(screen_k),
                seed=int(seed),
                tol=1e-3,
                threads=max(1, int(n_jobs)),
            )
            effective_params = {"alpha": float(ba), "l1_ratio": float(bl1)}
            pve = float(br2)

        alpha_val = float(effective_params.get("alpha", effective_params.get("enet__alpha", 0.05)))
        l1_val = float(effective_params.get("l1_ratio", effective_params.get("enet__l1_ratio", 0.5)))
        (
            yhat_tr_full,
            yhat_te,
            nz_rows,
            _nz_betas,
            _y_mean,
            conv,
            cd_conv,
            kkt_violators_left,
            max_kkt_violation,
        ) = jxrs.gs_enet_fit_predict_dense_f64(
            x_tr,
            x_te,
            y,
            alpha=alpha_val,
            l1_ratio=l1_val,
            tol=1e-4,
            max_outer=int(max_outer),
            active_cap=int(active_cap),
            threads=max(1, int(n_jobs)),
        )

    if not bool(conv):
        msg = (
            f"ENET did not fully converge (alpha={alpha_val:.6g}, l1_ratio={l1_val:.4g}, "
            f"nz={int(np.asarray(nz_rows).size)}, active_cap={int(active_cap)}, "
            f"max_outer={int(max_outer)}, cd_converged={bool(cd_conv)}, "
            f"kkt_violators_left={int(kkt_violators_left)}, "
            f"max_kkt_violation={float(max_kkt_violation):.6e})"
        )
        logging.getLogger("janusx.gs").warning(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if _env_enabled("JX_GS_ENET_STRICT_CONVERGENCE", default=False):
            raise RuntimeError(msg)

    if need_train_pred:
        yhat_tr_arr = np.asarray(yhat_tr_full, dtype=np.float64).reshape(-1)
        if train_pred_local_idx is None:
            yhat_tr = yhat_tr_arr
        elif int(train_pred_local_idx.size) == 0:
            yhat_tr = np.zeros((0,), dtype=np.float64)
        else:
            yhat_tr = yhat_tr_arr[np.asarray(train_pred_local_idx, dtype=np.int64).reshape(-1)]
    else:
        yhat_tr = np.zeros((0,), dtype=np.float64)

    yhat_te_arr = (
        np.asarray(yhat_te, dtype=np.float64).reshape(-1)
        if n_test > 0
        else np.zeros((0,), dtype=np.float64)
    )
    if not np.isfinite(pve) and int(yhat_tr_full.size) == int(y.size) and int(y.size) >= 2:
        pve, _, _ = _safe_metrics(y, np.asarray(yhat_tr_full, dtype=np.float64))
    return yhat_tr.reshape(-1, 1), yhat_te_arr.reshape(-1, 1), float(pve)


def _resolve_gbdt_budget_and_screen_k(
    n_train: int,
    n_markers: int,
    *,
    n_rhs_cols: int = 1,
) -> tuple[int, int]:
    """Compute unified memory budget (bytes) and per-column 2-bit screen_k for Rust GBDT.

    Always enforces memory limits even when JX_GS_GBDT_SCREEN_K is explicitly set, and
    returns `(screen_k, budget_bytes)` so Rust enforces the exact same byte budget for
    multi-fold candidate unions and inner CV working memory.
    """
    m = max(1, int(n_markers))
    n = max(1, int(n_train))
    k_rhs = max(1, int(n_rhs_cols))

    budget_bytes: int | None = None
    effective_avail: int | None = None
    raw_mem_mb = str(os.getenv("JX_GS_GBDT_MEM_MB", "")).strip()
    if raw_mem_mb:
        try:
            mb = float(raw_mem_mb)
            if np.isfinite(mb) and mb > 0.0:
                budget_bytes = max(1, int(round(mb * 1024.0 * 1024.0)))
        except ValueError:
            budget_bytes = None

    if budget_bytes is None:
        try:
            from janusx.script._common.memory import detect_available_host_memory_bytes

            avail_bytes, limit_bytes, rss_bytes = detect_available_host_memory_bytes()
            if avail_bytes is not None:
                effective_avail = max(0, int(avail_bytes))
            if limit_bytes is not None and int(limit_bytes) > 0:
                limit_avail = max(0, int(limit_bytes) - int(rss_bytes or 0))
                effective_avail = (
                    limit_avail
                    if effective_avail is None
                    else min(effective_avail, limit_avail)
                )
        except Exception:
            effective_avail = None

        if effective_avail is None:
            budget_bytes = 128 * 1024 * 1024
        else:
            # Strictly respect 20% of available host RAM, capped at 256 MiB (no hard floor).
            budget_bytes = min(256 * 1024 * 1024, int(effective_avail * 0.20))

    # Each 2-bit packed SNP stores ((n_train + 3) // 4) bytes plus row metadata.
    row_bytes = max(1, ((n + 3) // 4) + 48)
    max_union_rows = min(m, int(budget_bytes // row_bytes))
    min_required = min(m, 64)
    if max_union_rows < min_required or (max_union_rows < m and max_union_rows < k_rhs):
        avail_msg = (
            f"{effective_avail / (1024 ** 2):.1f} MiB available"
            if effective_avail is not None
            else "unknown available RAM"
        )
        raise MemoryError(
            f"Insufficient memory budget for GBDT 2-bit candidate matrix: n_train={n}, "
            f"k_rhs={k_rhs}, row_bytes={row_bytes}, budget={budget_bytes / (1024 ** 2):.1f} MiB "
            f"({avail_msg}), max_rows={max_union_rows} < min_required={max(min_required, min(m, k_rhs))}. "
            "Reduce sample/marker size or set JX_GS_GBDT_MEM_MB explicitly."
        )

    per_col_mem_cap = m if max_union_rows >= m else (max_union_rows // k_rhs)

    requested_k = min(m, 16_384)
    raw_k = str(os.getenv("JX_GS_GBDT_SCREEN_K", "")).strip()
    if raw_k:
        try:
            parsed_k = int(raw_k)
            if parsed_k > 0:
                requested_k = min(m, parsed_k)
        except ValueError:
            pass

    screen_k = int(min(m, requested_k, per_col_mem_cap))
    return screen_k, int(budget_bytes)


def _resolve_gbdt_screen_k(n_train: int, n_markers: int, *, n_rhs_cols: int = 1) -> int:
    """Compute memory-bounded 2-bit candidate screening width for Rust GBDT."""
    screen_k, _ = _resolve_gbdt_budget_and_screen_k(
        n_train,
        n_markers,
        n_rhs_cols=n_rhs_cols,
    )
    return screen_k


def tune_gbdt_packed(
    packed_ctx: dict[str, typing.Any],
    train_global_indices: np.ndarray,
    y_train: np.ndarray,
    *,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
    meta_helper: typing.Callable[..., tuple],
) -> dict[str, typing.Any]:
    tr_g = np.ascontiguousarray(np.asarray(train_global_indices, dtype=np.int64).reshape(-1), dtype=np.int64)
    y = np.ascontiguousarray(np.asarray(y_train, dtype=np.float64).reshape(-1), dtype=np.float64)
    (
        source_prefix,
        _site_keep_arg,
        row_source_indices_arg,
        row_flip_arg,
        _row_maf_arg,
        _mmap_window_mb,
    ) = meta_helper(packed_ctx, block_rows=4096)
    folds = max(2, min(int(cv_folds), max(2, int(tr_g.size))))
    n_markers_active = int(np.asarray(row_source_indices_arg).reshape(-1).size)
    screen_k, mem_budget_bytes = _resolve_gbdt_budget_and_screen_k(
        int(tr_g.size),
        n_markers_active,
        n_rhs_cols=folds,
    )
    best_trees, best_lr, best_depth, best_l2, br2, bp, brmse = jxrs.gs_gbdt_cv_tune_bed_f64(
        source_prefix,
        row_source_indices_arg,
        row_flip_arg,
        tr_g,
        y,
        max_depth_grid=None,
        lr_grid=None,
        l2_grid=None,
        max_trees=300,
        early_stopping_rounds=25,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.5,
        cv_folds=int(folds),
        screen_k=int(screen_k),
        seed=int(seed),
        threads=max(1, int(n_jobs)),
        mem_budget_bytes=int(mem_budget_bytes),
    )
    return {
        "params": {
            "n_trees": int(best_trees),
            "learning_rate": float(best_lr),
            "max_depth": int(best_depth),
            "l2_regularization": float(best_l2),
        },
        "pve": float(br2),
        "best_metrics": {"r2": float(br2), "pearson": float(bp), "rmse": float(brmse)},
        "backend": "rust_gpu_gbdt",
    }


def fit_predict_gbdt_packed(
    packed_ctx: dict[str, typing.Any],
    train_global_indices: np.ndarray,
    test_global_indices: np.ndarray,
    y_train: np.ndarray,
    *,
    params: dict[str, typing.Any] | None,
    need_train_pred: bool,
    train_pred_local_idx: np.ndarray | None,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
    meta_helper: typing.Callable[..., tuple],
) -> tuple[np.ndarray, np.ndarray, float]:
    tr_g = np.ascontiguousarray(np.asarray(train_global_indices, dtype=np.int64).reshape(-1), dtype=np.int64)
    te_g = np.ascontiguousarray(np.asarray(test_global_indices, dtype=np.int64).reshape(-1), dtype=np.int64)
    y = np.ascontiguousarray(np.asarray(y_train, dtype=np.float64).reshape(-1), dtype=np.float64)
    (
        source_prefix,
        _site_keep_arg,
        row_source_indices_arg,
        row_flip_arg,
        _row_maf_arg,
        _mmap_window_mb,
    ) = meta_helper(packed_ctx, block_rows=4096)
    n_markers_active = int(np.asarray(row_source_indices_arg).reshape(-1).size)

    pve = float("nan")
    if params is None and hasattr(jxrs, "gs_gbdt_tune_and_fit_predict_bed_f64"):
        folds = max(2, min(int(cv_folds), max(2, int(tr_g.size))))
        screen_k, mem_budget_bytes = _resolve_gbdt_budget_and_screen_k(
            int(tr_g.size),
            n_markers_active,
            n_rhs_cols=folds + 1,
        )
        (
            yhat_tr_full,
            yhat_te,
            _used_rows,
            _used_imp,
            _y_mean,
            _best_trees,
            _best_lr,
            _best_depth,
            _best_l2,
            pve_cv,
            _backend_tag,
        ) = jxrs.gs_gbdt_tune_and_fit_predict_bed_f64(
            source_prefix,
            row_source_indices_arg,
            row_flip_arg,
            tr_g,
            te_g,
            y,
            max_depth_grid=None,
            lr_grid=None,
            l2_grid=None,
            max_trees=300,
            early_stopping_rounds=25,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.5,
            cv_folds=int(folds),
            screen_k=int(screen_k),
            seed=int(seed),
            threads=max(1, int(n_jobs)),
            mem_budget_bytes=int(mem_budget_bytes),
        )
        pve = float(pve_cv)
    else:
        if params is None:
            tuned = tune_gbdt_packed(
                packed_ctx,
                tr_g,
                y,
                cv_folds=int(cv_folds),
                seed=int(seed),
                n_jobs=max(1, int(n_jobs)),
                jxrs=jxrs,
                meta_helper=meta_helper,
            )
            params = dict(tuned["params"])
            pve = float(tuned.get("pve", float("nan")))

        screen_k, mem_budget_bytes = _resolve_gbdt_budget_and_screen_k(
            int(tr_g.size),
            n_markers_active,
            n_rhs_cols=1,
        )
        n_trees = int(params.get("n_trees", params.get("max_iter", 150)))
        lr_val = float(params.get("learning_rate", 0.05))
        max_depth = int(params.get("max_depth", 3))
        l2_val = float(params.get("l2_regularization", params.get("reg_lambda", 10.0)))
        (
            yhat_tr_full,
            yhat_te,
            _used_rows,
            _used_imp,
            _y_mean,
            _trees_used,
            _backend_tag,
        ) = jxrs.gs_gbdt_fit_predict_bed_f64(
            source_prefix,
            row_source_indices_arg,
            row_flip_arg,
            tr_g,
            te_g,
            y,
            n_trees=max(1, n_trees),
            learning_rate=lr_val,
            max_depth=max(1, max_depth),
            reg_lambda=max(0.0, l2_val),
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.5,
            screen_k=int(screen_k),
            seed=int(seed),
            threads=max(1, int(n_jobs)),
            mem_budget_bytes=int(mem_budget_bytes),
        )

    if need_train_pred:
        yhat_tr_arr = np.asarray(yhat_tr_full, dtype=np.float64).reshape(-1)
        if train_pred_local_idx is None:
            yhat_tr = yhat_tr_arr
        elif int(train_pred_local_idx.size) == 0:
            yhat_tr = np.zeros((0,), dtype=np.float64)
        else:
            yhat_tr = yhat_tr_arr[np.asarray(train_pred_local_idx, dtype=np.int64).reshape(-1)]
    else:
        yhat_tr = np.zeros((0,), dtype=np.float64)

    yhat_te_arr = (
        np.asarray(yhat_te, dtype=np.float64).reshape(-1)
        if int(te_g.size) > 0
        else np.zeros((0,), dtype=np.float64)
    )
    if not np.isfinite(pve) and int(yhat_tr_full.size) == int(y.size) and int(y.size) >= 2:
        pve, _, _ = _safe_metrics(y, np.asarray(yhat_tr_full, dtype=np.float64))
    return yhat_tr.reshape(-1, 1), yhat_te_arr.reshape(-1, 1), float(pve)


def _resolve_dense_gbdt_budget_and_screen_k(
    n_train: int,
    n_markers: int,
    *,
    n_folds: int = 1,
    max_bins: int = 64,
) -> tuple[int, int]:
    """Compute unified memory budget (bytes) and screening width for dense Rust GBDT."""
    m = max(1, int(n_markers))
    n = max(1, int(n_train))
    folds = max(1, int(n_folds))
    bins = max(2, min(254, int(max_bins)))

    budget_bytes: int | None = None
    effective_avail: int | None = None
    raw_mem_mb = str(os.getenv("JX_GS_GBDT_MEM_MB", "")).strip()
    if raw_mem_mb:
        try:
            mb = float(raw_mem_mb)
            if np.isfinite(mb) and mb > 0.0:
                budget_bytes = max(1, int(round(mb * 1024.0 * 1024.0)))
        except ValueError:
            budget_bytes = None

    if budget_bytes is None:
        try:
            from janusx.script._common.memory import detect_available_host_memory_bytes

            avail_bytes, limit_bytes, rss_bytes = detect_available_host_memory_bytes()
            if avail_bytes is not None:
                effective_avail = max(0, int(avail_bytes))
            if limit_bytes is not None and int(limit_bytes) > 0:
                limit_avail = max(0, int(limit_bytes) - int(rss_bytes or 0))
                effective_avail = (
                    limit_avail
                    if effective_avail is None
                    else min(effective_avail, limit_avail)
                )
        except Exception:
            effective_avail = None

        if effective_avail is None:
            budget_bytes = 256 * 1024 * 1024
        else:
            # Strictly respect 20% of available host RAM, capped at 256 MiB (no hard floor).
            budget_bytes = min(256 * 1024 * 1024, int(effective_avail * 0.20))

    # Each quantized feature stores n_train u8 bins + up to max_bins f32 thresholds + metadata.
    row_bytes = max(1, n + bins * 4 + 64)
    per_fold_budget = max(1, int(budget_bytes) // folds)
    mem_cap = int(per_fold_budget // row_bytes)
    min_required = min(m, 64)
    if mem_cap < min_required:
        avail_msg = (
            f"{effective_avail / (1024 ** 2):.1f} MiB available"
            if effective_avail is not None
            else "unknown available RAM"
        )
        raise MemoryError(
            f"Insufficient memory budget for dense GBDT quantized matrix: n_train={n}, "
            f"n_folds={folds}, row_bytes={row_bytes}, budget={budget_bytes / (1024 ** 2):.1f} MiB "
            f"({avail_msg}), max_features_per_fold={mem_cap} < min_required={min_required}. "
            "Reduce sample/marker size or set JX_GS_GBDT_MEM_MB explicitly."
        )

    requested_k = min(m, 16_384)
    raw_k = str(os.getenv("JX_GS_GBDT_SCREEN_K", "")).strip()
    if raw_k:
        try:
            parsed_k = int(raw_k)
            if parsed_k > 0:
                requested_k = min(m, parsed_k)
        except ValueError:
            pass

    screen_k = int(min(m, requested_k, mem_cap))
    return screen_k, int(budget_bytes)


def fit_predict_gbdt_from_dense(
    Xtrain: np.ndarray,
    Xtest: np.ndarray | None,
    y_train: np.ndarray,
    *,
    params: dict[str, typing.Any] | None,
    need_train_pred: bool,
    train_pred_local_idx: np.ndarray | None,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
) -> tuple[np.ndarray, np.ndarray, float]:
    x_tr = np.ascontiguousarray(np.asarray(Xtrain, dtype=np.float32), dtype=np.float32)
    if x_tr.ndim != 2:
        raise ValueError(f"Xtrain must be 2D (markers x samples), got shape={x_tr.shape}")
    n_markers = int(x_tr.shape[0])
    n_train = int(x_tr.shape[1])
    y = _validate_finite_y_train(y_train)
    if int(y.size) != n_train:
        raise ValueError(
            f"Phenotype y_train length ({y.size}) != Xtrain sample count ({n_train})"
        )

    x_te: np.ndarray | None = None
    n_test = 0
    if Xtest is not None:
        arr_te = np.asarray(Xtest, dtype=np.float32)
        if arr_te.ndim != 2:
            raise ValueError(f"Xtest must be 2D (markers x samples), got shape={arr_te.shape}")
        if int(arr_te.shape[1]) > 0:
            if int(arr_te.shape[0]) != n_markers:
                raise ValueError(
                    f"Xtest marker count ({arr_te.shape[0]}) != Xtrain marker count ({n_markers})"
                )
            x_te = np.ascontiguousarray(arr_te, dtype=np.float32)
            n_test = int(x_te.shape[1])

    raw_bins = str(os.getenv("JX_GS_GBDT_MAX_BINS", "")).strip()
    max_bins = 64
    if raw_bins:
        try:
            parsed_bins = int(raw_bins)
            if parsed_bins >= 2:
                max_bins = min(254, parsed_bins)
        except ValueError:
            pass

    effective_params = params
    if effective_params is None and n_train < 4:
        effective_params = {
            "n_trees": 50,
            "learning_rate": 0.05,
            "max_depth": 3,
            "l2_regularization": 10.0,
        }

    pve = float("nan")
    if effective_params is None and hasattr(jxrs, "gs_gbdt_tune_and_fit_predict_dense_f64"):
        folds = max(2, min(int(cv_folds), max(2, n_train)))
        screen_k, mem_budget_bytes = _resolve_dense_gbdt_budget_and_screen_k(
            n_train,
            max(1, n_markers),
            n_folds=folds,
            max_bins=max_bins,
        )
        (
            yhat_tr_full,
            yhat_te,
            _used_rows,
            _used_imp,
            _y_mean,
            _best_trees,
            _best_lr,
            _best_depth,
            _best_l2,
            pve_cv,
            _backend_tag,
        ) = jxrs.gs_gbdt_tune_and_fit_predict_dense_f64(
            x_tr,
            x_te,
            y,
            max_depth_grid=None,
            lr_grid=None,
            l2_grid=None,
            max_trees=300,
            early_stopping_rounds=25,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.5,
            cv_folds=int(folds),
            screen_k=int(screen_k),
            max_bins=int(max_bins),
            seed=int(seed),
            threads=max(1, int(n_jobs)),
            mem_budget_bytes=int(mem_budget_bytes),
        )
        pve = float(pve_cv)
    else:
        if effective_params is None:
            folds = max(2, min(int(cv_folds), max(2, n_train)))
            screen_k_cv, mem_budget_cv = _resolve_dense_gbdt_budget_and_screen_k(
                n_train,
                max(1, n_markers),
                n_folds=folds,
                max_bins=max_bins,
            )
            best_trees, best_lr, best_depth, best_l2, br2, _bp, _brmse = (
                jxrs.gs_gbdt_cv_tune_dense_f64(
                    x_tr,
                    y,
                    max_depth_grid=None,
                    lr_grid=None,
                    l2_grid=None,
                    max_trees=300,
                    early_stopping_rounds=25,
                    min_child_samples=20,
                    subsample=0.8,
                    colsample_bytree=0.5,
                    cv_folds=int(folds),
                    screen_k=int(screen_k_cv),
                    max_bins=int(max_bins),
                    seed=int(seed),
                    threads=max(1, int(n_jobs)),
                    mem_budget_bytes=int(mem_budget_cv),
                )
            )
            effective_params = {
                "n_trees": int(best_trees),
                "learning_rate": float(best_lr),
                "max_depth": int(best_depth),
                "l2_regularization": float(best_l2),
            }
            pve = float(br2)

        screen_k, mem_budget_bytes = _resolve_dense_gbdt_budget_and_screen_k(
            n_train,
            max(1, n_markers),
            n_folds=1,
            max_bins=max_bins,
        )
        n_trees = int(effective_params.get("n_trees", effective_params.get("max_iter", 150)))
        lr_val = float(effective_params.get("learning_rate", 0.05))
        max_depth = int(effective_params.get("max_depth", 3))
        l2_val = float(
            effective_params.get("l2_regularization", effective_params.get("reg_lambda", 10.0))
        )
        (
            yhat_tr_full,
            yhat_te,
            _used_rows,
            _used_imp,
            _y_mean,
            _trees_used,
            _backend_tag,
        ) = jxrs.gs_gbdt_fit_predict_dense_f64(
            x_tr,
            x_te,
            y,
            n_trees=max(1, n_trees),
            learning_rate=lr_val,
            max_depth=max(1, max_depth),
            reg_lambda=max(0.0, l2_val),
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.5,
            screen_k=int(screen_k),
            max_bins=int(max_bins),
            seed=int(seed),
            threads=max(1, int(n_jobs)),
            mem_budget_bytes=int(mem_budget_bytes),
        )

    if need_train_pred:
        yhat_tr_arr = np.asarray(yhat_tr_full, dtype=np.float64).reshape(-1)
        if train_pred_local_idx is None:
            yhat_tr = yhat_tr_arr
        elif int(train_pred_local_idx.size) == 0:
            yhat_tr = np.zeros((0,), dtype=np.float64)
        else:
            yhat_tr = yhat_tr_arr[np.asarray(train_pred_local_idx, dtype=np.int64).reshape(-1)]
    else:
        yhat_tr = np.zeros((0,), dtype=np.float64)

    yhat_te_arr = (
        np.asarray(yhat_te, dtype=np.float64).reshape(-1)
        if n_test > 0
        else np.zeros((0,), dtype=np.float64)
    )
    if not np.isfinite(pve) and int(yhat_tr_full.size) == int(y.size) and int(y.size) >= 2:
        pve, _, _ = _safe_metrics(y, np.asarray(yhat_tr_full, dtype=np.float64))
    return yhat_tr.reshape(-1, 1), yhat_te_arr.reshape(-1, 1), float(pve)
