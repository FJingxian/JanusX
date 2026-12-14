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
    if not _env_enabled("JX_GS_ML_KERNEL_RUST", default=True):
        return False
    if jxrs is None or not hasattr(jxrs, "grm_bed_f64_from_meta"):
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
        return bool(hasattr(jxrs, "gs_rbf_kernel_from_gram_f64"))
    return False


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
    from concurrent.futures import ThreadPoolExecutor
    from sklearn.model_selection import KFold
    from sklearn.svm import SVR

    n = int(train_local.size)
    y = np.ascontiguousarray(np.asarray(y_train, dtype=np.float64).reshape(-1), dtype=np.float64)
    n_splits = max(2, min(int(cv_folds), n))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    splits = [(np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)) for tr, va in kf.split(np.arange(n))]
    y_train_folds = [np.ascontiguousarray(y[f_tr], dtype=np.float64) for f_tr, _ in splits]

    # Probe z_var once to match sklearn gamma="scale" (1 / (p * Var(Z)) => gamma_scaled = 1 / Var(Z))
    _, _, z_var = jxrs.gs_rbf_kernel_from_gram_f64(
        gram,
        train_local,
        np.zeros((0,), dtype=np.int64),
        1.0,
        threads=max(1, int(n_jobs)),
    )
    gamma_scale = float(1.0 / max(float(z_var), 1e-12))
    gamma_candidates = sorted({round(g, 6) for g in (0.25, 1.0, gamma_scale, 4.0) if g > 0.0})
    c_candidates = [0.5, 1.0, 2.0, 4.0, 8.0]
    eps_candidates = [0.01, 0.05, 0.10, 0.20]

    best_params = {"C": 1.0, "epsilon": 0.1, "gamma_scaled": gamma_scale}
    best_score = (float("-inf"), float("-inf"), float("inf"))

    n_c = len(c_candidates)
    n_eps = len(eps_candidates)
    n_folds = len(splits)
    workers = max(1, min(int(n_jobs), n_c * n_eps * n_folds))
    svr_cache_mb = 128 if workers > 1 else 512

    def _fit_one(task: tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]) -> tuple[int, int, int, np.ndarray]:
        ci, ei, fi, k_tr, k_va, y_tr_f = task
        svr = SVR(
            kernel="precomputed",
            C=float(c_candidates[ci]),
            epsilon=float(eps_candidates[ei]),
            cache_size=svr_cache_mb,
        )
        svr.fit(k_tr, y_tr_f)
        return ci, ei, fi, svr.predict(k_va)

    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for gamma_s in gamma_candidates:
            # Build fold kernels once per gamma_s in Rust
            fold_kernels = []
            for fi, (f_tr, f_va) in enumerate(splits):
                k_tr, k_va, _ = jxrs.gs_rbf_kernel_from_gram_f64(
                    gram,
                    train_local[f_tr],
                    train_local[f_va],
                    float(gamma_s),
                    threads=max(1, int(n_jobs)),
                )
                fold_kernels.append((f_va, k_tr, k_va, y_train_folds[fi]))

            oof_grid = [
                [np.empty((n,), dtype=np.float64) for _ in range(n_eps)]
                for _ in range(n_c)
            ]
            tasks = (
                (ci, ei, fi, fold_kernels[fi][1], fold_kernels[fi][2], fold_kernels[fi][3])
                for ci in range(n_c)
                for ei in range(n_eps)
                for fi in range(n_folds)
            )
            results = executor.map(_fit_one, tasks) if executor is not None else map(_fit_one, tasks)
            for ci, ei, fi, pred in results:
                f_va = fold_kernels[fi][0]
                oof_grid[ci][ei][f_va] = pred

            for ci, c_val in enumerate(c_candidates):
                for ei, eps_val in enumerate(eps_candidates):
                    r2, pear, rmse = _safe_metrics(y, oof_grid[ci][ei])
                    sp = pear if np.isfinite(pear) else float("-inf")
                    sr2 = r2 if np.isfinite(r2) else float("-inf")
                    srmse = rmse if np.isfinite(rmse) else float("inf")
                    key = (sp, sr2, -srmse)
                    if key > (best_score[0], best_score[1], -best_score[2]):
                        best_score = (sp, sr2, srmse)
                        best_params = {
                            "C": float(c_val),
                            "epsilon": float(eps_val),
                            "gamma_scaled": float(gamma_s),
                        }
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    return {
        "params": best_params,
        "pve": float(best_score[1]),
        "best_metrics": {
            "pearson": float(best_score[0]),
            "r2": float(best_score[1]),
            "rmse": float(best_score[2]),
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
    y = np.ascontiguousarray(np.asarray(y_train, dtype=np.float64).reshape(-1), dtype=np.float64)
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
    y = np.ascontiguousarray(np.asarray(y_train, dtype=np.float64).reshape(-1), dtype=np.float64)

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
        from sklearn.svm import SVR

        gamma_s = float(params.get("gamma_scaled", 1.0))
        c_val = float(params.get("C", 1.0))
        eps_val = float(params.get("epsilon", 0.1))
        k_tr, k_te, _ = jxrs.gs_rbf_kernel_from_gram_f64(
            gram,
            tr_loc,
            te_loc,
            gamma_scaled=gamma_s,
            threads=max(1, int(n_jobs)),
        )
        svr = SVR(kernel="precomputed", C=c_val, epsilon=eps_val, cache_size=512)
        svr.fit(k_tr, y)
        yhat_tr_full = svr.predict(k_tr) if need_train_pred else np.zeros((0,), dtype=np.float64)
        yhat_te = svr.predict(k_te) if int(te_loc.size) > 0 else np.zeros((0,), dtype=np.float64)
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
