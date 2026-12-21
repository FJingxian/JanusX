# -*- coding: utf-8 -*-
"""
Low-memory Rust + GPU kernel ML routes for GS (KRR, SVM, PLS).

All three models share a single standardized Gram matrix G = (1/m) Z Z^T
computed directly from 2-bit packed PLINK BED/PGEN genotypes via Rust + GPU
(grm_bed_f64_from_meta with method=2), reducing peak memory from O(n * p)
to O(n^2).
"""
from __future__ import annotations

import hashlib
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


def symmetrize_square_inplace(mat: np.ndarray, *, block_size: int = 1024) -> np.ndarray:
    """Symmetrize a 2D square matrix in-place using O(block_size^2) scratch memory."""
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square 2D matrix for symmetrization, got shape={mat.shape}.")
    n = int(mat.shape[0])
    if n <= 1:
        return mat
    if not mat.flags.writeable:
        mat = np.array(mat, dtype=np.float64, order="C", copy=True)
    bs = max(64, int(block_size))
    for i in range(0, n, bs):
        ie = min(n, i + bs)
        diag = mat[i:ie, i:ie]
        diag[:] = 0.5 * (diag + diag.T)
        for j in range(ie, n, bs):
            je = min(n, j + bs)
            avg = 0.5 * (mat[i:ie, j:je] + mat[j:je, i:ie].T)
            mat[i:ie, j:je] = avg
            mat[j:je, i:ie] = avg.T
    return mat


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
    _ = save_model_artifact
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
    _ = save_model_artifact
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
    if not rust_dense_gbdt_available(method, jxrs):
        return False
    if save_model_artifact:
        return bool(
            jxrs is not None
            and hasattr(jxrs, "gs_gbdt_fit_export_dense_f64")
            and hasattr(jxrs, "gs_gbdt_predict_exported_f64")
        )
    return True


def can_use_packed_kernel_ml(
    method: str,
    packed_ctx: dict[str, typing.Any] | None,
    jxrs: typing.Any,
    *,
    save_model_artifact: bool = False,
) -> bool:
    m = str(method).strip().upper()
    if m not in PACKED_RUST_ML_METHODS:
        return False
    if not isinstance(packed_ctx, dict):
        return False
    # External GRM / preloaded Gram mode (e.g. `jx gs -k`): KRR/SVM/PLS run
    # directly from the supplied n x n kernel matrix without genotype files.
    if (
        m in KERNEL_ML_METHODS
        and (not save_model_artifact)
        and isinstance(packed_ctx.get("__gs_ml_std_gram_cache__"), dict)
        and isinstance(packed_ctx["__gs_ml_std_gram_cache__"].get("gram"), np.ndarray)
        and rust_dense_kernel_ml_available(m, jxrs)
    ):
        return True
    if str(packed_ctx.get("source_prefix", "") or "").strip() == "":
        return False
    if not rust_kernel_ml_available(m, jxrs):
        return False
    if save_model_artifact:
        if m in {"KRR", "SVM", "ENET"}:
            return bool(jxrs is not None and hasattr(jxrs, "gs_bed_extract_rows_stats_and_packed_u8"))
        if m == "PLS":
            return bool(jxrs is not None and hasattr(jxrs, "gs_bed_standardized_ztv_f64"))
        if m == "GBDT":
            return bool(
                jxrs is not None
                and hasattr(jxrs, "gs_gbdt_fit_export_bed_f64")
                and hasattr(jxrs, "gs_gbdt_predict_exported_f64")
            )
    return True


def compute_packed_gram_cache_signature(
    packed_ctx: dict[str, typing.Any],
    *,
    row_source_indices: np.ndarray,
    row_flip: np.ndarray,
    row_maf: np.ndarray,
    mgrm_tag: str = "2_hwe",
) -> str:
    """Compute a deterministic 16-hex SHA-256 signature for exact Gram disk cache matching."""
    h = hashlib.sha256()
    h.update(f"mgrm={str(mgrm_tag)}|".encode("utf-8"))
    h.update(f"n_samples={int(packed_ctx.get('n_samples', 0) or 0)}|".encode("utf-8"))
    for key in ("filter_maf", "filter_missing_rate", "filter_het_threshold"):
        raw = packed_ctx.get(key, None)
        if raw is None:
            h.update(f"{key}=None|".encode("utf-8"))
        else:
            try:
                h.update(f"{key}={float(raw).hex()}|".encode("utf-8"))
            except (TypeError, ValueError):
                h.update(f"{key}={raw!r}|".encode("utf-8"))
    idx_arr = np.ascontiguousarray(np.asarray(row_source_indices, dtype=np.int64).reshape(-1), dtype=np.int64)
    flip_arr = np.ascontiguousarray(np.asarray(row_flip, dtype=np.uint8).reshape(-1), dtype=np.uint8)
    maf_arr = np.ascontiguousarray(np.asarray(row_maf, dtype=np.float64).reshape(-1), dtype=np.float64)
    h.update(f"m={int(idx_arr.size)}|".encode("utf-8"))
    h.update(idx_arr.tobytes())
    h.update(flip_arr.tobytes())
    h.update(maf_arr.tobytes())
    return h.hexdigest()[:16]


def _kernel_ml_gram_disk_cache_paths(
    packed_ctx: dict[str, typing.Any],
    *,
    cache_sig: str | None = None,
) -> tuple[str, str, str] | None:
    """Resolve persistent disk cache paths `(source_prefix, grm_path, id_path)` for `method=2` Gram."""
    if not _env_enabled("JX_GS_ML_GRAM_DISK_CACHE", default=True):
        return None
    if bool(packed_ctx.get("__gs_external_grm_mode__", False)):
        return None
    source_prefix = str(packed_ctx.get("source_prefix", "") or "").strip()
    if source_prefix == "":
        return None
    maf_raw = packed_ctx.get("filter_maf", None)
    geno_raw = packed_ctx.get("filter_missing_rate", None)
    if maf_raw is None or geno_raw is None:
        return None
    try:
        maf_val = float(maf_raw)
        geno_val = float(geno_raw)
    except (TypeError, ValueError):
        return None
    from janusx.script._common.grmio import grm_cache_paths, grm_cache_prefix_with_params

    cache_prefix = grm_cache_prefix_with_params(
        source_prefix,
        maf=maf_val,
        geno=geno_val,
        snps_only=False,
    )
    het_raw = packed_ctx.get("filter_het_threshold", None)
    if het_raw is not None:
        try:
            het_val = float(het_raw)
            if np.isfinite(het_val) and het_val < 1.0:
                cache_prefix = f"{cache_prefix}.het{het_val:g}"
        except (TypeError, ValueError):
            pass
    if cache_sig:
        cache_prefix = f"{cache_prefix}.sig{str(cache_sig).strip()}"
    grm_path, id_path = grm_cache_paths(cache_prefix, mgrm="2_hwe")
    return source_prefix, grm_path, id_path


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
    method=2), backed by persistent disk GRM cache (`mgrm="2_hwe"`).
    Returns `(gram_f64, global_idx_to_local_pos)`.
    """
    sidx = np.unique(np.ascontiguousarray(np.asarray(sample_indices, dtype=np.int64).reshape(-1)))
    if int(sidx.size) == 0:
        raise ValueError("sample_indices must not be empty for kernel ML Gram build.")

    cache = packed_ctx.get("__gs_ml_std_gram_cache__")
    if isinstance(cache, dict):
        cached_sidx = cache.get("sample_indices")
        cached_gram = cache.get("gram")
        cached_map = cache.get("idx_map")
        if isinstance(cached_gram, np.ndarray) and cached_gram.ndim == 2 and cached_gram.shape[0] == cached_gram.shape[1]:
            if cached_sidx is None:
                cached_sidx = np.arange(int(cached_gram.shape[0]), dtype=np.int64)
                cache["sample_indices"] = cached_sidx
            if cached_map is None:
                cached_map = {int(g): int(i) for i, g in enumerate(cached_sidx.tolist())}
                cache["idx_map"] = cached_map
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
                    min(4096, max(1, n_samples_total or int(sidx.size))),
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

    # Persistent disk GRM cache (`mgrm="2_hwe"`): keyed with exact marker & filter
    # SHA-256 signature so near-boundary MAF/geno/het changes never falsely hit.
    cache_sig = compute_packed_gram_cache_signature(
        packed_ctx,
        row_source_indices=row_source_indices_arg,
        row_flip=row_flip_arg,
        row_maf=row_maf_arg,
        mgrm_tag="2_hwe",
    )
    disk_cache_info = _kernel_ml_gram_disk_cache_paths(packed_ctx, cache_sig=cache_sig)
    sample_ids_raw = packed_ctx.get("sample_ids") if disk_cache_info is not None else None
    sample_id_list = (
        np.asarray(sample_ids_raw, dtype=str).reshape(-1).tolist()
        if sample_ids_raw is not None
        else []
    )
    if disk_cache_info is not None and n_samples_total > 0 and len(sample_id_list) == n_samples_total:
        from janusx.script._common.genoio import write_id_file
        from janusx.script._common.grmio import (
            grm_cache_lock,
            latest_genotype_mtime,
            load_square_grm_npy_memmap,
            read_id_file,
        )
        from janusx.script._common.grmstable import save_grm_npy_blocked

        disk_source_prefix, cache_path, cache_id_path = disk_cache_info
        cache_dir = os.path.dirname(cache_path)
        if cache_dir != "":
            try:
                os.makedirs(cache_dir, exist_ok=True)
            except OSError:
                pass
        with grm_cache_lock(cache_path):
            full_gram: np.ndarray | None = None
            cache_source = "computed"
            try:
                g_mtime = latest_genotype_mtime(disk_source_prefix)
                if (
                    os.path.isfile(cache_path)
                    and os.path.isfile(cache_id_path)
                    and read_id_file(cache_id_path) == sample_id_list
                    and (g_mtime is None or g_mtime <= os.path.getmtime(cache_path))
                ):
                    mm = load_square_grm_npy_memmap(
                        cache_path,
                        expected_n=n_samples_total,
                        expected_dtype=np.float64,
                    )
                    if mm.flags.c_contiguous:
                        full_gram = mm
                    else:
                        full_gram = np.ascontiguousarray(mm, dtype=np.float64)
                        del mm
                    cache_source = "disk-cache"
            except (OSError, ValueError, EOFError):
                full_gram = None

            if full_gram is None:
                gram_raw = jxrs.grm_bed_f64_from_meta(
                    source_prefix,
                    row_source_indices_arg,
                    row_flip_arg,
                    row_maf_arg,
                    sample_indices=None,
                    method=2,  # StreamKernelMode::StandardizedAdditive: G = (1/m) Z Z^T
                    block_cols=int(block_cols),
                    threads=max(1, int(n_jobs)),
                    progress_callback=None,
                    progress_every=0,
                    mmap_window_mb=int(mmap_window_mb),
                )
                full_gram = np.ascontiguousarray(np.asarray(gram_raw, dtype=np.float64), dtype=np.float64)
                del gram_raw
                full_gram = symmetrize_square_inplace(full_gram)
                tmp_grm = f"{cache_path}.tmp.{os.getpid()}"
                tmp_ids = f"{cache_id_path}.tmp.{os.getpid()}"
                try:
                    save_grm_npy_blocked(
                        tmp_grm,
                        full_gram,
                        dtype=np.float64,
                        block_rows=int(max(256, min(2048, n_samples_total))),
                    )
                    write_id_file(tmp_ids, sample_id_list)
                    os.replace(tmp_grm, cache_path)
                    os.replace(tmp_ids, cache_id_path)
                except (OSError, ValueError):
                    pass
                finally:
                    for p_tmp in (tmp_grm, tmp_ids):
                        if os.path.exists(p_tmp):
                            try:
                                os.remove(p_tmp)
                            except OSError:
                                pass

            full_sidx = np.arange(n_samples_total, dtype=np.int64)
            full_map = {int(i): int(i) for i in range(n_samples_total)}
            packed_ctx["__gs_ml_std_gram_cache__"] = {
                "sample_indices": full_sidx,
                "gram": full_gram,
                "idx_map": full_map,
                "source": cache_source,
                "path": cache_path,
                "signature": cache_sig,
            }
            return full_gram, full_map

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
    del gram_raw
    gram = symmetrize_square_inplace(gram)
    idx_map = {int(g_idx): int(pos) for pos, g_idx in enumerate(sidx.tolist())}
    packed_ctx["__gs_ml_std_gram_cache__"] = {
        "sample_indices": sidx,
        "gram": gram,
        "idx_map": idx_map,
        "source": "computed",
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


def estimate_kernel_ml_cv_memory_bytes(
    method: str,
    n_train: int,
    cv_folds: int,
) -> tuple[int, int, int]:
    """
    Estimate `(shared_base_bytes, per_concurrent_task_bytes, final_fit_bytes)`
    for Rust kernel ML inner CV and final fit on `n_train` samples.

    Accounts for actual Rust working allocations plus allocator/LAPACK headroom:
    - KRR: each Rayon worker reuses a per-thread `KrrCvScratch` buffer with
      in-place `dsyevd` (`k_ftr` overwritten by `Q` + 2x LAPACK workspace =
      3 * n_ftr^2 * 8, plus `k_fva` & `k_va_q` = 2 * n_fva * n_ftr * 8) with
      a 1.5x allocator/Accelerate safety margin.
    - PLS: per `fold` task holds centered `k_ftr_c`, mutable deflation copy
      `k_cur` (~2 * n_ftr^2 * 8), plus `k_fva_c` (n_fva * n_ftr * 8) with a
      1.25x safety margin.
    - SVM: pre-builds all `cv_folds` fold RBF kernels per `gamma` as shared
      base (`cv_folds * (n_ftr^2 + n_fva * n_ftr) * 8`), while each SMO task
      only allocates O(n_ftr) vectors.
    """
    m = str(method).strip().upper()
    n = max(1, int(n_train))
    f = max(2, min(int(cv_folds), max(2, n)))
    n_fva = max(1, (n + f - 1) // f)
    n_ftr = max(1, n - (n // f))
    elem = 8  # float64

    if m == "KRR":
        base_bytes = 0
        raw_task = (3 * n_ftr * n_ftr + 2 * n_fva * n_ftr) * elem
        per_task_bytes = (raw_task * 3) // 2
        final_fit_bytes = (3 * n * n * elem * 5) // 4
        return int(base_bytes), int(per_task_bytes), int(final_fit_bytes)

    if m == "PLS":
        base_bytes = 0
        raw_task = (2 * n_ftr * n_ftr + n_fva * n_ftr) * elem
        per_task_bytes = (raw_task * 5) // 4
        final_fit_bytes = (2 * n * n * elem * 5) // 4
        return int(base_bytes), int(per_task_bytes), int(final_fit_bytes)

    if m == "SVM":
        raw_base = f * (n_ftr * n_ftr + n_fva * n_ftr) * elem
        base_bytes = (raw_base * 5) // 4
        per_task_bytes = max(1, 16 * n_ftr * elem)
        final_fit_bytes = (2 * n * n * elem * 5) // 4
        return int(base_bytes), int(per_task_bytes), int(final_fit_bytes)

    raw_task = 2 * n_ftr * n_ftr * elem
    return 0, int((raw_task * 5) // 4), int((2 * n * n * elem * 5) // 4)


def resolve_kernel_ml_cv_threads(
    method: str,
    n_train: int,
    cv_folds: int,
    requested_threads: int,
    *,
    budget_bytes: int | None = None,
) -> tuple[int, dict[str, int]]:
    """
    Dynamically cap inner-CV Rayon concurrency based on per-task workspace and
    remaining memory budget. Raises `MemoryError` only when even a single task
    exceeds the available budget.
    """
    m = str(method).strip().upper()
    req_t = max(1, int(requested_threads))
    base_bytes, per_task_bytes, final_fit_bytes = estimate_kernel_ml_cv_memory_bytes(
        m,
        int(n_train),
        int(cv_folds),
    )
    min_single_bytes = max(base_bytes + per_task_bytes, final_fit_bytes)

    eff_budget = budget_bytes
    if eff_budget is None:
        eff_budget, _ = _resolve_dense_gram_budget_bytes()

    if eff_budget is None:
        return req_t, {
            "effective_threads": req_t,
            "requested_threads": req_t,
            "base_bytes": base_bytes,
            "per_task_bytes": per_task_bytes,
            "final_fit_bytes": final_fit_bytes,
            "min_single_bytes": min_single_bytes,
        }

    budget_int = max(0, int(eff_budget))
    if min_single_bytes > budget_int:
        raise MemoryError(
            f"{m} inner CV single-task workspace requires "
            f"{min_single_bytes / (1024.0 ** 2):.2f} MiB "
            f"(n_train={int(n_train)}, cv_folds={int(cv_folds)}), "
            f"exceeding remaining memory budget {budget_int / (1024.0 ** 2):.2f} MiB. "
            "Reduce sample count, use -BLUP/-ENET/-GBDT, or increase available memory / -ram-limit."
        )

    avail_for_tasks = max(0, budget_int - base_bytes)
    max_conc = max(1, int(avail_for_tasks // max(1, per_task_bytes)))
    eff_t = max(1, min(req_t, max_conc))
    if eff_t < req_t:
        logging.getLogger("janusx.gs").info(
            "%s inner CV concurrency capped from %d to %d threads "
            "(per_task=%.2f MiB, base=%.2f MiB, budget=%.2f MiB).",
            m,
            req_t,
            eff_t,
            per_task_bytes / (1024.0 ** 2),
            base_bytes / (1024.0 ** 2),
            budget_int / (1024.0 ** 2),
        )
    return eff_t, {
        "effective_threads": eff_t,
        "requested_threads": req_t,
        "base_bytes": base_bytes,
        "per_task_bytes": per_task_bytes,
        "final_fit_bytes": final_fit_bytes,
        "min_single_bytes": min_single_bytes,
        "budget_bytes": budget_int,
    }


def _tune_svm_precomputed_from_gram(
    gram: np.ndarray,
    train_local: np.ndarray,
    y_train: np.ndarray,
    *,
    cv_folds: int,
    seed: int,
    n_jobs: int,
    jxrs: typing.Any,
    mem_budget_bytes: int | None = None,
) -> dict[str, typing.Any]:
    y = _validate_finite_y_train(y_train)
    n_splits = max(2, min(int(cv_folds), max(2, int(train_local.size))))
    eff_threads, _ = resolve_kernel_ml_cv_threads(
        "SVM",
        int(train_local.size),
        int(n_splits),
        int(n_jobs),
        budget_bytes=mem_budget_bytes,
    )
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
        threads=max(1, int(eff_threads)),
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
    mem_budget_bytes: int | None = None,
) -> dict[str, typing.Any]:
    m = str(method).strip().upper()
    tr_loc = _map_global_to_local(train_global_indices, idx_map)
    y = _validate_finite_y_train(y_train)
    folds = max(2, min(int(cv_folds), max(2, int(tr_loc.size))))

    if m == "KRR":
        eff_threads, _ = resolve_kernel_ml_cv_threads(
            "KRR",
            int(tr_loc.size),
            int(folds),
            int(n_jobs),
            budget_bytes=mem_budget_bytes,
        )
        bg, ba, br2, bp, brmse = jxrs.gs_krr_cv_tune_from_gram_f64(
            gram,
            tr_loc,
            y,
            gamma_grid=None,
            alpha_grid=None,
            cv_folds=int(folds),
            seed=int(seed),
            refine=True,
            threads=max(1, int(eff_threads)),
        )
        return {
            "params": {"gamma_scaled": float(bg), "alpha": float(ba)},
            "pve": float(br2),
            "best_metrics": {"r2": float(br2), "pearson": float(bp), "rmse": float(brmse)},
            "backend": "rust_gpu_kernel",
        }

    if m == "PLS":
        eff_threads, _ = resolve_kernel_ml_cv_threads(
            "PLS",
            int(tr_loc.size),
            int(folds),
            int(n_jobs),
            budget_bytes=mem_budget_bytes,
        )
        max_comp = min(64, max(1, int(tr_loc.size) - max(1, int(np.ceil(tr_loc.size / folds)))))
        cands = list(range(1, max_comp + 1))
        bk, br2, bp, brmse = jxrs.gs_kpls_cv_tune_from_gram_f64(
            gram,
            tr_loc,
            y,
            candidate_components=cands,
            cv_folds=int(folds),
            seed=int(seed),
            threads=max(1, int(eff_threads)),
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
            mem_budget_bytes=mem_budget_bytes,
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
    packed_ctx: dict[str, typing.Any] | None = None,
    meta_helper: typing.Callable[..., tuple] | None = None,
    model_state: dict[str, typing.Any] | None = None,
    _fit_out: dict[str, typing.Any] | None = None,
    mem_budget_bytes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    m = str(method).strip().upper()
    tr_loc = _map_global_to_local(train_global_indices, idx_map)
    te_loc = _map_global_to_local(test_global_indices, idx_map)
    y = _validate_finite_y_train(y_train)

    eff_mem_budget = mem_budget_bytes
    if eff_mem_budget is None and isinstance(packed_ctx, dict):
        raw_ctx_budget = packed_ctx.get("__gs_route_budget_bytes__", None)
        if raw_ctx_budget is not None:
            try:
                eff_mem_budget = int(raw_ctx_budget)
            except (TypeError, ValueError):
                eff_mem_budget = None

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
            mem_budget_bytes=eff_mem_budget,
        )
        params = dict(tuned["params"])
        pve = float(tuned.get("pve", float("nan")))

    fit_coef: np.ndarray
    fit_intercept: float
    fit_gamma_scaled: float | None = None
    fit_params: dict[str, typing.Any]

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
        fit_coef = np.asarray(_coef, dtype=np.float64).reshape(-1)
        fit_intercept = float(_y_mean)
        fit_gamma_scaled = float(gamma_s)
        fit_params = {"gamma_scaled": float(gamma_s), "alpha": float(alpha)}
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
        fit_coef = np.asarray(_alpha_c, dtype=np.float64).reshape(-1)
        fit_intercept = float(_intercept)
        fit_params = {"n_components": int(_used_k)}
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
        fit_coef = np.asarray(_dual_coef, dtype=np.float64).reshape(-1)
        fit_intercept = float(_intercept)
        fit_gamma_scaled = float(gamma_s)
        fit_params = {
            "gamma_scaled": float(gamma_s),
            "C": float(c_val),
            "epsilon": float(eps_val),
        }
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

    if _fit_out is not None:
        _fit_out.clear()
        _fit_out.update(
            {
                "coef": fit_coef,
                "intercept": float(fit_intercept),
                "gamma_scaled": fit_gamma_scaled,
                "params": dict(fit_params),
                "pve": float(pve),
                "tr_diag": np.asarray(gram[tr_loc, tr_loc], dtype=np.float64).reshape(-1),
            }
        )

    if model_state is not None and packed_ctx is not None and meta_helper is not None:
        (
            source_prefix,
            _site_keep_arg,
            row_source_indices_arg,
            row_flip_arg,
            row_maf_arg,
            _mmap_window_mb,
        ) = meta_helper(packed_ctx, block_rows=4096)
        n_markers_active = int(np.asarray(row_source_indices_arg).reshape(-1).size)
        tr_g = np.ascontiguousarray(
            np.asarray(train_global_indices, dtype=np.int64).reshape(-1),
            dtype=np.int64,
        )
        if m == "PLS":
            beta_std, row_mean_f32, row_inv_sd_f32 = jxrs.gs_bed_standardized_ztv_f64(
                source_prefix,
                row_source_indices_arg,
                row_flip_arg,
                row_maf_arg,
                tr_g,
                np.ascontiguousarray(fit_coef, dtype=np.float64),
                threads=max(1, int(n_jobs)),
            )
            beta_std_arr = np.asarray(beta_std, dtype=np.float64).reshape(-1)
            rm_f32 = np.asarray(row_mean_f32, dtype=np.float32).reshape(-1)
            rs_f32 = np.asarray(row_inv_sd_f32, dtype=np.float32).reshape(-1)
            beta_raw = beta_std_arr * rs_f32.astype(np.float64)
            model_state.clear()
            model_state.update(
                {
                    "kind": "rust_ml_native",
                    "subkind": "dense_linear",
                    "method": "PLS",
                    "format_version": 1,
                    "n_markers": int(n_markers_active),
                    "packed": True,
                    "standardized": False,
                    "pve": float(pve),
                    "params": dict(fit_params),
                    "alpha": float(fit_intercept),
                    "beta_std": beta_std_arr,
                    "row_mean": rm_f32,
                    "row_inv_sd": rs_f32,
                    "beta": beta_raw,
                    "effect_kind": "signed_beta",
                }
            )
        else:
            # KRR or SVM (RBF kernel)
            if m == "SVM":
                ref_mask = np.abs(fit_coef) > 0.0
            else:
                ref_mask = np.ones((int(fit_coef.size),), dtype=bool)
            ref_global = np.ascontiguousarray(tr_g[ref_mask], dtype=np.int64)
            ref_loc = tr_loc[ref_mask]
            ref_dual = np.ascontiguousarray(fit_coef[ref_mask], dtype=np.float64)
            ref_diag = np.ascontiguousarray(
                np.asarray(gram[ref_loc, ref_loc], dtype=np.float64).reshape(-1),
                dtype=np.float64,
            )
            p_f32 = np.clip(np.asarray(row_maf_arg, dtype=np.float32).reshape(-1), 0.0, 1.0)
            rm_f32 = (2.0 * p_f32).astype(np.float32)
            var_f32 = (2.0 * p_f32 * (1.0 - p_f32)).astype(np.float32)
            rs_f32 = np.where(
                var_f32 > np.float32(1e-12),
                np.float32(1.0) / np.sqrt(np.maximum(var_f32, np.float32(1e-12))),
                np.float32(0.0),
            ).astype(np.float32)
            if int(ref_global.size) > 0:
                ref_packed_2bit, _, _ = jxrs.gs_bed_extract_rows_stats_and_packed_u8(
                    source_prefix,
                    row_source_indices_arg,
                    row_flip_arg,
                    ref_global,
                    threads=max(1, int(n_jobs)),
                )
                ref_packed_arr = np.ascontiguousarray(
                    np.asarray(ref_packed_2bit, dtype=np.uint8)
                )
            else:
                ref_packed_arr = np.zeros((int(n_markers_active), 0), dtype=np.uint8)
            model_state.clear()
            model_state.update(
                {
                    "kind": "rust_ml_native",
                    "subkind": "rbf_kernel",
                    "method": m,
                    "format_version": 1,
                    "n_markers": int(n_markers_active),
                    "packed": True,
                    "standardized": False,
                    "pve": float(pve),
                    "params": dict(fit_params),
                    "gamma_scaled": float(fit_gamma_scaled if fit_gamma_scaled is not None else 1.0),
                    "intercept": float(fit_intercept),
                    "dual_coef": ref_dual,
                    "ref_diag": ref_diag,
                    "gram_scale": float(max(1, n_markers_active)),
                    "row_mean": rm_f32,
                    "row_inv_sd": rs_f32,
                    "ref_encoding": "packed_2bit",
                    "ref_packed_2bit": ref_packed_arr,
                    "n_ref": int(ref_global.size),
                    "beta": None,
                }
            )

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


def _capture_dense_kernel_ml_state(
    method: str,
    Xtrain: np.ndarray,
    fit_out: dict[str, typing.Any],
    model_state: dict[str, typing.Any],
    *,
    chunk_rows: int = 2048,
) -> None:
    m = str(method).strip().upper()
    x_tr = np.asarray(Xtrain)
    n_markers = int(x_tr.shape[0])
    n_train = int(x_tr.shape[1])
    fit_coef = np.asarray(fit_out["coef"], dtype=np.float64).reshape(-1)
    fit_intercept = float(fit_out["intercept"])
    fit_gamma_scaled = fit_out.get("gamma_scaled", None)
    fit_params = dict(fit_out.get("params", {}))
    pve = float(fit_out.get("pve", float("nan")))
    tr_diag = np.asarray(fit_out["tr_diag"], dtype=np.float64).reshape(-1)

    row_mean_f32 = np.zeros((n_markers,), dtype=np.float32)
    row_inv_sd_f32 = np.zeros((n_markers,), dtype=np.float32)
    valid_row_chunks: list[np.ndarray] = []

    if m == "PLS":
        beta_std = np.zeros((n_markers,), dtype=np.float64)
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
            row_mean_f32[st:ed] = mu.astype(np.float32)
            n_keep = int(np.count_nonzero(keep))
            if n_keep == 0:
                continue
            inv_sd = 1.0 / np.sqrt(var[keep])
            inv_full = np.zeros((ed - st,), dtype=np.float64)
            inv_full[keep] = inv_sd
            row_inv_sd_f32[st:ed] = inv_full.astype(np.float32)
            z_tr = tr_c[keep] * inv_sd[:, None]
            beta_keep = np.asarray(z_tr @ fit_coef, dtype=np.float64).reshape(-1)
            beta_full = np.zeros((ed - st,), dtype=np.float64)
            beta_full[keep] = beta_keep
            beta_std[st:ed] = beta_full
            m_valid += n_keep
        if m_valid > 0:
            beta_std /= float(m_valid)
        beta_raw = beta_std * row_inv_sd_f32.astype(np.float64)
        model_state.clear()
        model_state.update(
            {
                "kind": "rust_ml_native",
                "subkind": "dense_linear",
                "method": "PLS",
                "format_version": 1,
                "n_markers": int(n_markers),
                "packed": False,
                "standardized": False,
                "pve": float(pve),
                "params": fit_params,
                "alpha": float(fit_intercept),
                "beta_std": beta_std,
                "row_mean": row_mean_f32,
                "row_inv_sd": row_inv_sd_f32,
                "beta": beta_raw,
                "effect_kind": "signed_beta",
            }
        )
        return

    # KRR or SVM (RBF kernel)
    if m == "SVM":
        ref_mask = np.abs(fit_coef) > 0.0
    else:
        ref_mask = np.ones((n_train,), dtype=bool)
    ref_cols = np.flatnonzero(ref_mask).astype(np.int64, copy=False)
    n_ref = int(ref_cols.size)
    ref_dual = np.ascontiguousarray(fit_coef[ref_cols], dtype=np.float64)
    ref_diag = np.ascontiguousarray(tr_diag[ref_cols], dtype=np.float64)

    ref_z_chunks: list[np.ndarray] = []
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
        row_mean_f32[st:ed] = mu.astype(np.float32)
        n_keep = int(np.count_nonzero(keep))
        if n_keep == 0:
            continue
        inv_sd = 1.0 / np.sqrt(var[keep])
        inv_full = np.zeros((ed - st,), dtype=np.float64)
        inv_full[keep] = inv_sd
        row_inv_sd_f32[st:ed] = inv_full.astype(np.float32)
        valid_row_chunks.append(np.flatnonzero(keep).astype(np.int64) + int(st))
        if n_ref > 0:
            z_ref_blk = (tr_c[keep][:, ref_cols] * inv_sd[:, None]).astype(np.float32)
            ref_z_chunks.append(np.ascontiguousarray(z_ref_blk, dtype=np.float32))
        m_valid += n_keep

    valid_rows = (
        np.concatenate(valid_row_chunks, axis=0).astype(np.int64, copy=False)
        if len(valid_row_chunks) > 0
        else np.zeros((0,), dtype=np.int64)
    )
    ref_z = (
        np.ascontiguousarray(np.concatenate(ref_z_chunks, axis=0), dtype=np.float32)
        if len(ref_z_chunks) > 0
        else np.zeros((int(m_valid), int(n_ref)), dtype=np.float32)
    )
    model_state.clear()
    model_state.update(
        {
            "kind": "rust_ml_native",
            "subkind": "rbf_kernel",
            "method": m,
            "format_version": 1,
            "n_markers": int(n_markers),
            "packed": False,
            "standardized": False,
            "pve": float(pve),
            "params": fit_params,
            "gamma_scaled": float(fit_gamma_scaled if fit_gamma_scaled is not None else 1.0),
            "intercept": float(fit_intercept),
            "dual_coef": ref_dual,
            "ref_diag": ref_diag,
            "gram_scale": float(max(1, m_valid)),
            "row_mean": row_mean_f32,
            "row_inv_sd": row_inv_sd_f32,
            "ref_encoding": "dense_z_f32",
            "valid_rows": valid_rows,
            "ref_z": ref_z,
            "n_ref": int(n_ref),
            "beta": None,
        }
    )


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
    model_state: dict[str, typing.Any] | None = None,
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
    fit_out: dict[str, typing.Any] | None = {} if model_state is not None else None
    yhat_tr, yhat_te, pve = fit_predict_kernel_ml_from_gram(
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
        _fit_out=fit_out,
    )
    if model_state is not None and fit_out is not None:
        _capture_dense_kernel_ml_state(m, Xtrain, fit_out, model_state)
    return yhat_tr, yhat_te, pve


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
            "Reduce sample/marker size (--hash / -maf) or set "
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
    model_state: dict[str, typing.Any] | None = None,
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
            nz_betas,
            y_mean_val,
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
            nz_betas,
            y_mean_val,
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

    if model_state is not None:
        nz_src_raw = np.ascontiguousarray(np.asarray(nz_rows, dtype=np.int64).reshape(-1), dtype=np.int64)
        nz_beta_b = np.ascontiguousarray(np.asarray(nz_betas, dtype=np.float64).reshape(-1), dtype=np.float64)
        if int(nz_src_raw.size) > 0:
            src_arr = np.asarray(row_source_indices_arg, dtype=np.int64).reshape(-1)
            flip_arr = np.asarray(row_flip_arg, dtype=bool).reshape(-1)
            if int(src_arr.size) > 1 and bool(np.all(src_arr[:-1] < src_arr[1:])):
                pos = np.searchsorted(src_arr, nz_src_raw)
                valid = (pos >= 0) & (pos < int(src_arr.size))
                valid[valid] &= src_arr[pos[valid]] == nz_src_raw[valid]
                if not bool(np.all(valid)):
                    raise ValueError(
                        "Packed ENET returned non-zero source row index not present in active row_source_indices."
                    )
                nz_active = np.ascontiguousarray(pos, dtype=np.int64)
            else:
                src_to_active = {int(s): int(i) for i, s in enumerate(src_arr.tolist())}
                mapped = [src_to_active.get(int(s), -1) for s in nz_src_raw.tolist()]
                if any(idx < 0 for idx in mapped):
                    raise ValueError(
                        "Packed ENET returned non-zero source row index not present in active row_source_indices."
                    )
                nz_active = np.ascontiguousarray(np.asarray(mapped, dtype=np.int64), dtype=np.int64)
            nz_flips = np.ascontiguousarray(flip_arr[nz_active], dtype=bool)
            _, nz_mean_arr, nz_inv_sd_arr = jxrs.gs_bed_extract_rows_stats_and_packed_u8(
                source_prefix,
                nz_src_raw,
                nz_flips,
                tr_g,
                threads=max(1, int(n_jobs)),
            )
            nz_mean = np.ascontiguousarray(np.asarray(nz_mean_arr, dtype=np.float64).reshape(-1), dtype=np.float64)
            nz_inv_sd = np.ascontiguousarray(np.asarray(nz_inv_sd_arr, dtype=np.float64).reshape(-1), dtype=np.float64)
            # Packed ENET trains in Convention B (d_B = 2 - d_A); negate standardized beta for Convention A.
            nz_beta_std = np.ascontiguousarray(-nz_beta_b, dtype=np.float64)
        else:
            nz_active = np.zeros((0,), dtype=np.int64)
            nz_mean = np.zeros((0,), dtype=np.float64)
            nz_inv_sd = np.zeros((0,), dtype=np.float64)
            nz_beta_std = np.zeros((0,), dtype=np.float64)
        beta_full = np.zeros((int(n_markers_active),), dtype=np.float64)
        if int(nz_active.size) > 0:
            beta_full[nz_active] = nz_beta_std * nz_inv_sd
        model_state.clear()
        model_state.update(
            {
                "kind": "rust_ml_native",
                "subkind": "sparse_linear",
                "method": "ENET",
                "format_version": 1,
                "n_markers": int(n_markers_active),
                "packed": True,
                "standardized": False,
                "pve": float(pve),
                "params": {"alpha": float(alpha_val), "l1_ratio": float(l1_val)},
                "alpha": float(y_mean_val),
                "nz_indices": nz_active,
                "nz_beta_std": nz_beta_std,
                "nz_mean": nz_mean,
                "nz_inv_sd": nz_inv_sd,
                "beta": beta_full,
                "effect_kind": "signed_beta",
            }
        )

    return yhat_tr.reshape(-1, 1), yhat_te_arr.reshape(-1, 1), float(pve)


def _compute_dense_row_means_f32(
    x_tr: np.ndarray,
    *,
    chunk_rows: int = 4096,
) -> np.ndarray:
    n_markers = int(x_tr.shape[0])
    out = np.zeros((n_markers,), dtype=np.float32)
    step = max(1, int(chunk_rows))
    for st in range(0, n_markers, step):
        ed = min(st + step, n_markers)
        blk = np.asarray(x_tr[st:ed], dtype=np.float64)
        fin = np.isfinite(blk)
        cnt = np.sum(fin, axis=1, dtype=np.int64)
        blk_sum = np.sum(np.where(fin, blk, 0.0), axis=1, dtype=np.float64)
        mu = np.divide(
            blk_sum,
            cnt,
            out=np.zeros_like(blk_sum, dtype=np.float64),
            where=cnt > 0,
        )
        out[st:ed] = mu.astype(np.float32)
    return out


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
    model_state: dict[str, typing.Any] | None = None,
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
            nz_betas,
            y_mean_val,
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
            nz_betas,
            y_mean_val,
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

    if model_state is not None:
        nz_active = np.ascontiguousarray(np.asarray(nz_rows, dtype=np.int64).reshape(-1), dtype=np.int64)
        nz_beta_std = np.ascontiguousarray(np.asarray(nz_betas, dtype=np.float64).reshape(-1), dtype=np.float64)
        if int(nz_active.size) > 0:
            sub = np.asarray(x_tr[nz_active], dtype=np.float64)
            fin = np.isfinite(sub)
            cnt = np.sum(fin, axis=1, dtype=np.int64)
            sub_sum = np.sum(np.where(fin, sub, 0.0), axis=1, dtype=np.float64)
            nz_mean = np.divide(
                sub_sum,
                cnt,
                out=np.zeros_like(sub_sum, dtype=np.float64),
                where=cnt > 0,
            )
            sub_c = np.where(fin, sub - nz_mean[:, None], 0.0)
            var = np.mean(sub_c * sub_c, axis=1, dtype=np.float64)
            nz_inv_sd = np.where(
                (cnt > 0) & np.isfinite(var) & (var > 1e-12),
                1.0 / np.sqrt(np.maximum(var, 1e-12)),
                0.0,
            ).astype(np.float64)
        else:
            nz_mean = np.zeros((0,), dtype=np.float64)
            nz_inv_sd = np.zeros((0,), dtype=np.float64)
        beta_full = np.zeros((int(n_markers),), dtype=np.float64)
        if int(nz_active.size) > 0:
            beta_full[nz_active] = nz_beta_std * nz_inv_sd
        row_mean_f32 = _compute_dense_row_means_f32(x_tr)
        model_state.clear()
        model_state.update(
            {
                "kind": "rust_ml_native",
                "subkind": "sparse_linear",
                "method": "ENET",
                "format_version": 1,
                "n_markers": int(n_markers),
                "packed": False,
                "standardized": False,
                "pve": float(pve),
                "params": {"alpha": float(alpha_val), "l1_ratio": float(l1_val)},
                "alpha": float(y_mean_val),
                "nz_indices": nz_active,
                "nz_beta_std": nz_beta_std,
                "nz_mean": nz_mean,
                "nz_inv_sd": nz_inv_sd,
                "row_mean": row_mean_f32,
                "beta": beta_full,
                "effect_kind": "signed_beta",
            }
        )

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
    model_state: dict[str, typing.Any] | None = None,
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
    if (
        model_state is None
        and params is None
        and hasattr(jxrs, "gs_gbdt_tune_and_fit_predict_bed_f64")
    ):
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
        if model_state is not None:
            (
                (
                    yhat_tr_full,
                    yhat_te,
                    used_rows,
                    used_imp,
                    y_mean_val,
                    trees_used,
                    _backend_tag,
                ),
                (
                    tree_offsets,
                    node_is_leaf,
                    node_feat,
                    node_left,
                    node_right,
                    node_value,
                    node_dosage_mask,
                ),
            ) = jxrs.gs_gbdt_fit_export_bed_f64(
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
            imp_full = np.zeros((int(n_markers_active),), dtype=np.float64)
            u_rows = np.asarray(used_rows, dtype=np.int64).reshape(-1)
            u_imp = np.asarray(used_imp, dtype=np.float64).reshape(-1)
            if int(u_rows.size) > 0:
                valid_u = (u_rows >= 0) & (u_rows < int(n_markers_active))
                imp_full[u_rows[valid_u]] = u_imp[valid_u]
            if not np.isfinite(pve) and int(yhat_tr_full.size) == int(y.size) and int(y.size) >= 2:
                pve, _, _ = _safe_metrics(y, np.asarray(yhat_tr_full, dtype=np.float64))
            model_state.clear()
            model_state.update(
                {
                    "kind": "rust_ml_native",
                    "subkind": "gbdt_trees",
                    "method": "GBDT",
                    "format_version": 1,
                    "n_markers": int(n_markers_active),
                    "packed": True,
                    "standardized": False,
                    "pve": float(pve),
                    "params": {
                        "n_trees": int(trees_used),
                        "learning_rate": float(lr_val),
                        "max_depth": int(max_depth),
                        "l2_regularization": float(l2_val),
                    },
                    "y_mean": float(y_mean_val),
                    # Packed GBDT bakes learning_rate into leaf values.
                    "learning_rate": 1.0,
                    "tree_mode": "packed_dosage_mask",
                    "tree_offsets": np.ascontiguousarray(np.asarray(tree_offsets, dtype=np.int32)),
                    "node_is_leaf": np.ascontiguousarray(np.asarray(node_is_leaf, dtype=np.uint8)),
                    "node_feat": np.ascontiguousarray(np.asarray(node_feat, dtype=np.int32)),
                    "node_left": np.ascontiguousarray(np.asarray(node_left, dtype=np.int32)),
                    "node_right": np.ascontiguousarray(np.asarray(node_right, dtype=np.int32)),
                    "node_value": np.ascontiguousarray(np.asarray(node_value, dtype=np.float64)),
                    "node_dosage_mask": np.ascontiguousarray(np.asarray(node_dosage_mask, dtype=np.uint8)),
                    "importance": imp_full,
                    "effect_kind": "importance",
                }
            )
        else:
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
    model_state: dict[str, typing.Any] | None = None,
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
    if (
        model_state is None
        and effective_params is None
        and hasattr(jxrs, "gs_gbdt_tune_and_fit_predict_dense_f64")
    ):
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
        if model_state is not None:
            (
                (
                    yhat_tr_full,
                    yhat_te,
                    used_rows,
                    used_imp,
                    y_mean_val,
                    trees_used,
                    _backend_tag,
                ),
                (
                    tree_offsets,
                    node_is_leaf,
                    node_feat,
                    node_left,
                    node_right,
                    node_value,
                    node_threshold,
                    node_missing_left,
                ),
            ) = jxrs.gs_gbdt_fit_export_dense_f64(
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
            imp_full = np.zeros((int(n_markers),), dtype=np.float64)
            u_rows = np.asarray(used_rows, dtype=np.int64).reshape(-1)
            u_imp = np.asarray(used_imp, dtype=np.float64).reshape(-1)
            if int(u_rows.size) > 0:
                valid_u = (u_rows >= 0) & (u_rows < int(n_markers))
                imp_full[u_rows[valid_u]] = u_imp[valid_u]
            if not np.isfinite(pve) and int(yhat_tr_full.size) == int(y.size) and int(y.size) >= 2:
                pve, _, _ = _safe_metrics(y, np.asarray(yhat_tr_full, dtype=np.float64))
            row_mean_f32 = _compute_dense_row_means_f32(x_tr)
            model_state.clear()
            model_state.update(
                {
                    "kind": "rust_ml_native",
                    "subkind": "gbdt_trees",
                    "method": "GBDT",
                    "format_version": 1,
                    "n_markers": int(n_markers),
                    "packed": False,
                    "standardized": False,
                    "pve": float(pve),
                    "params": {
                        "n_trees": int(trees_used),
                        "learning_rate": float(lr_val),
                        "max_depth": int(max_depth),
                        "l2_regularization": float(l2_val),
                    },
                    "y_mean": float(y_mean_val),
                    "learning_rate": float(lr_val),
                    "tree_mode": "dense_threshold",
                    "tree_offsets": np.ascontiguousarray(np.asarray(tree_offsets, dtype=np.int32)),
                    "node_is_leaf": np.ascontiguousarray(np.asarray(node_is_leaf, dtype=np.uint8)),
                    "node_feat": np.ascontiguousarray(np.asarray(node_feat, dtype=np.int32)),
                    "node_left": np.ascontiguousarray(np.asarray(node_left, dtype=np.int32)),
                    "node_right": np.ascontiguousarray(np.asarray(node_right, dtype=np.int32)),
                    "node_value": np.ascontiguousarray(np.asarray(node_value, dtype=np.float64)),
                    "node_threshold": np.ascontiguousarray(np.asarray(node_threshold, dtype=np.float32)),
                    "node_missing_left": np.ascontiguousarray(np.asarray(node_missing_left, dtype=np.uint8)),
                    "row_mean": row_mean_f32,
                    "importance": imp_full,
                    "effect_kind": "importance",
                }
            )
        else:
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


def predict_native_ml_from_state(
    model_state: dict[str, typing.Any],
    dense_matrix: np.ndarray,
    *,
    jxrs: typing.Any = None,
    threads: int = 0,
    chunk_rows: int = 2048,
) -> np.ndarray:
    """Predict from a native `kind='rust_ml_native'` model_state with zero sklearn dependency."""
    x = np.asarray(dense_matrix)
    if x.ndim != 2:
        raise ValueError(f"Native ML predict expects 2D (markers x samples) matrix, got {x.shape}.")
    n_markers_mat = int(x.shape[0])
    n_new = int(x.shape[1])
    n_markers_expected = int(model_state.get("n_markers", n_markers_mat))
    if n_markers_mat != n_markers_expected:
        raise ValueError(
            f"Native ML marker mismatch: matrix m={n_markers_mat} vs model m={n_markers_expected}."
        )
    if n_new == 0:
        return np.zeros((0, 1), dtype=np.float64)

    subkind = str(model_state.get("subkind", "")).strip().lower()
    step = max(1, int(chunk_rows))

    if subkind == "sparse_linear":
        alpha = float(model_state.get("alpha", 0.0))
        nz_idx = np.asarray(model_state.get("nz_indices", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
        nz_beta_std = np.asarray(model_state.get("nz_beta_std", np.zeros((0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        nz_mean = np.asarray(model_state.get("nz_mean", np.zeros((0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        nz_inv_sd = np.asarray(model_state.get("nz_inv_sd", np.zeros((0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        pred = np.full((n_new,), alpha, dtype=np.float64)
        if int(nz_idx.size) > 0:
            x_sub = np.asarray(x[nz_idx], dtype=np.float64)
            fin = np.isfinite(x_sub)
            z_sub = np.where(fin, x_sub - nz_mean[:, None], 0.0) * nz_inv_sd[:, None]
            pred += np.asarray(z_sub.T @ nz_beta_std, dtype=np.float64).reshape(-1)
        return pred.reshape(-1, 1)

    if subkind == "dense_linear":
        alpha = float(model_state.get("alpha", 0.0))
        beta_std = np.asarray(model_state.get("beta_std", np.zeros((0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        row_mean = np.asarray(model_state.get("row_mean", np.zeros((0,), dtype=np.float32)), dtype=np.float64).reshape(-1)
        row_inv_sd = np.asarray(model_state.get("row_inv_sd", np.zeros((0,), dtype=np.float32)), dtype=np.float64).reshape(-1)
        if int(beta_std.size) != n_markers_expected:
            raise ValueError(
                f"Native dense_linear beta_std mismatch: {beta_std.size} vs {n_markers_expected}."
            )
        pred = np.full((n_new,), alpha, dtype=np.float64)
        for st in range(0, n_markers_expected, step):
            ed = min(st + step, n_markers_expected)
            x_blk = np.asarray(x[st:ed], dtype=np.float64)
            fin = np.isfinite(x_blk)
            z_blk = np.where(fin, x_blk - row_mean[st:ed, None], 0.0) * row_inv_sd[st:ed, None]
            pred += np.asarray(z_blk.T @ beta_std[st:ed], dtype=np.float64).reshape(-1)
        return pred.reshape(-1, 1)

    if subkind == "rbf_kernel":
        intercept = float(model_state.get("intercept", 0.0))
        gamma_scaled = float(model_state.get("gamma_scaled", 1.0))
        dual_coef = np.asarray(model_state.get("dual_coef", np.zeros((0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        ref_diag = np.asarray(model_state.get("ref_diag", np.zeros((0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        n_ref = int(model_state.get("n_ref", int(dual_coef.size)))
        gram_scale = float(model_state.get("gram_scale", float(max(1, n_markers_expected))))
        if n_ref == 0 or int(dual_coef.size) == 0 or gram_scale <= 0.0:
            return np.full((n_new, 1), intercept, dtype=np.float64)
        row_mean = np.asarray(model_state.get("row_mean", np.zeros((0,), dtype=np.float32)), dtype=np.float64).reshape(-1)
        row_inv_sd = np.asarray(model_state.get("row_inv_sd", np.zeros((0,), dtype=np.float32)), dtype=np.float64).reshape(-1)
        ref_encoding = str(model_state.get("ref_encoding", "")).strip().lower()

        new_diag = np.zeros((n_new,), dtype=np.float64)
        cross_gram = np.zeros((n_new, n_ref), dtype=np.float64)

        if ref_encoding == "packed_2bit":
            ref_packed = np.asarray(model_state["ref_packed_2bit"], dtype=np.uint8)
            if ref_packed.ndim != 2 or int(ref_packed.shape[0]) != n_markers_expected:
                raise ValueError(
                    f"Native rbf_kernel ref_packed_2bit shape mismatch: {ref_packed.shape} vs m={n_markers_expected}."
                )
            for st in range(0, n_markers_expected, step):
                ed = min(st + step, n_markers_expected)
                m_blk = row_mean[st:ed]
                s_blk = row_inv_sd[st:ed]
                x_blk = np.asarray(x[st:ed], dtype=np.float64)
                fin = np.isfinite(x_blk)
                z_new = np.where(fin, x_blk - m_blk[:, None], 0.0) * s_blk[:, None]

                p_blk = ref_packed[st:ed]
                b = int(ed - st)
                bps = int(p_blk.shape[1])
                codes = np.empty((b, bps * 4), dtype=np.uint8)
                codes[:, 0::4] = p_blk & np.uint8(3)
                codes[:, 1::4] = (p_blk >> np.uint8(2)) & np.uint8(3)
                codes[:, 2::4] = (p_blk >> np.uint8(4)) & np.uint8(3)
                codes[:, 3::4] = (p_blk >> np.uint8(6)) & np.uint8(3)
                codes = codes[:, :n_ref]

                lut = np.empty((b, 4), dtype=np.float64)
                lut[:, 0] = -m_blk * s_blk
                lut[:, 1] = 0.0
                lut[:, 2] = (1.0 - m_blk) * s_blk
                lut[:, 3] = (2.0 - m_blk) * s_blk
                z_ref = np.take_along_axis(lut, codes, axis=1)

                new_diag += np.sum(z_new * z_new, axis=0, dtype=np.float64)
                cross_gram += z_new.T @ z_ref
        elif ref_encoding == "dense_z_f32":
            valid_rows = np.asarray(model_state["valid_rows"], dtype=np.int64).reshape(-1)
            ref_z = np.asarray(model_state["ref_z"], dtype=np.float32)
            m_valid = int(valid_rows.size)
            if m_valid == 0:
                return np.full((n_new, 1), intercept, dtype=np.float64)
            if ref_z.ndim != 2 or int(ref_z.shape[0]) != m_valid or int(ref_z.shape[1]) != n_ref:
                raise ValueError(
                    f"Native rbf_kernel ref_z shape mismatch: {ref_z.shape} vs ({m_valid}, {n_ref})."
                )
            for st in range(0, m_valid, step):
                ed = min(st + step, m_valid)
                idx_blk = valid_rows[st:ed]
                m_blk = row_mean[idx_blk]
                s_blk = row_inv_sd[idx_blk]
                x_blk = np.asarray(x[idx_blk], dtype=np.float64)
                fin = np.isfinite(x_blk)
                z_new = np.where(fin, x_blk - m_blk[:, None], 0.0) * s_blk[:, None]
                z_ref = np.asarray(ref_z[st:ed], dtype=np.float64)
                new_diag += np.sum(z_new * z_new, axis=0, dtype=np.float64)
                cross_gram += z_new.T @ z_ref
        else:
            raise ValueError(f"Unsupported native rbf_kernel ref_encoding: {ref_encoding!r}")

        inv_scale = 1.0 / gram_scale
        new_diag *= inv_scale
        cross_gram *= inv_scale
        d2 = np.maximum(new_diag[:, None] + ref_diag[None, :] - 2.0 * cross_gram, 0.0)
        k_new = np.exp(-gamma_scaled * d2)
        pred = intercept + np.asarray(k_new @ dual_coef, dtype=np.float64).reshape(-1)
        return pred.reshape(-1, 1)

    if subkind == "gbdt_trees":
        if jxrs is None or not hasattr(jxrs, "gs_gbdt_predict_exported_f64"):
            raise RuntimeError(
                "Rust backend missing gs_gbdt_predict_exported_f64 export. Please rebuild JanusX."
            )
        x_f32 = np.ascontiguousarray(np.asarray(x, dtype=np.float32), dtype=np.float32)
        tree_mode = str(model_state.get("tree_mode", "")).strip()
        pred = jxrs.gs_gbdt_predict_exported_f64(
            x_f32,
            float(model_state.get("y_mean", 0.0)),
            float(model_state.get("learning_rate", 1.0)),
            tree_mode,
            np.ascontiguousarray(np.asarray(model_state["tree_offsets"], dtype=np.int32)),
            np.ascontiguousarray(np.asarray(model_state["node_is_leaf"], dtype=np.uint8)),
            np.ascontiguousarray(np.asarray(model_state["node_feat"], dtype=np.int32)),
            np.ascontiguousarray(np.asarray(model_state["node_left"], dtype=np.int32)),
            np.ascontiguousarray(np.asarray(model_state["node_right"], dtype=np.int32)),
            np.ascontiguousarray(np.asarray(model_state["node_value"], dtype=np.float64)),
            node_threshold=(
                np.ascontiguousarray(np.asarray(model_state["node_threshold"], dtype=np.float32))
                if model_state.get("node_threshold", None) is not None
                else None
            ),
            node_missing_left=(
                np.ascontiguousarray(np.asarray(model_state["node_missing_left"], dtype=np.uint8))
                if model_state.get("node_missing_left", None) is not None
                else None
            ),
            node_dosage_mask=(
                np.ascontiguousarray(np.asarray(model_state["node_dosage_mask"], dtype=np.uint8))
                if model_state.get("node_dosage_mask", None) is not None
                else None
            ),
            threads=max(0, int(threads)),
        )
        return np.asarray(pred, dtype=np.float64).reshape(-1, 1)

    raise ValueError(f"Unsupported native ML subkind: {subkind!r}")
