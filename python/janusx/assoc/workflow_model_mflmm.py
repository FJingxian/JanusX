# -*- coding: utf-8 -*-
"""Matrix-Free Full-Rank LORO-LMM (`-mflmm`) GWAS workflow adapter."""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import time
from typing import Any, Callable, Optional, Sequence

MFLMM_MIN_WINDOW_BP = 100_000
MFLMM_DEFAULT_MAX_REGIONS = 128
MFLMM_EXACT_VC_N_MAX = 15_000
_MFLMM_MAX_SPEC_INT = (1 << 63) - 1
_MFLMM_INT_RE = re.compile(r"^[+-]?\d+$")
_MFLMM_DIST_RE = re.compile(
    r"^(?P<num>(?:\d+(?:\.\d*)?|\.\d+))\s*(?P<unit>bp|kb|mb|gb)$",
    re.IGNORECASE,
)
_MFLMM_UNIT_MULT = {
    "bp": 1,
    "kb": 1_000,
    "mb": 1_000_000,
    "gb": 1_000_000_000,
}


def format_mflmm_bp_window(bp: int) -> str:
    """Format a positive physical window size in bp into a compact human label."""
    bp_i = int(bp)
    if bp_i >= 1_000_000_000:
        if bp_i % 1_000_000_000 == 0:
            return f"{bp_i // 1_000_000_000}Gb"
        return f"{bp_i / 1_000_000_000:g}Gb"
    if bp_i >= 1_000_000:
        if bp_i % 1_000_000 == 0:
            return f"{bp_i // 1_000_000}Mb"
        return f"{bp_i / 1_000_000:g}Mb"
    if bp_i >= 1_000:
        if bp_i % 1_000 == 0:
            return f"{bp_i // 1_000}kb"
        return f"{bp_i / 1_000:g}kb"
    return f"{bp_i}bp"


def parse_mflmm_region_spec(raw: Any) -> tuple[int, int, str]:
    """Parse `-mflmm [SPEC]` into `(regions_per_chr, region_window_bp, mode_label)`.

    - Omitted / None / "0" -> `(0, 0, "Global")`
    - Unitless positive int `k` -> `(k, 0, "LOCO" if k == 1 else f"LORO({k}/chr)")`
    - Distance with unit (`bp`, `kb`, `mb`, `gb`, >= 100kb) -> `(0, bp, f"LORO({label})")`
    """
    if raw is None or raw is False or raw is True:
        return 0, 0, "Global"
    text = str(raw).strip()
    if text == "":
        return 0, 0, "Global"

    if _MFLMM_INT_RE.match(text):
        k = int(text)
        if k < 0 or k > _MFLMM_MAX_SPEC_INT:
            raise ValueError(
                f"Invalid -mflmm spec '{raw}': chunk count must be between 0 and {_MFLMM_MAX_SPEC_INT} (0=Global, 1=LOCO, >=2=LORO chunks/chr)."
            )
        if k == 0:
            return 0, 0, "Global"
        if k == 1:
            return 1, 0, "LOCO"
        return k, 0, f"LORO({k}/chr)"

    m = _MFLMM_DIST_RE.match(text)
    if m is not None:
        val = float(m.group("num"))
        unit = m.group("unit").lower()
        if (not math.isfinite(val)) or val <= 0.0:
            raise ValueError(
                f"Invalid -mflmm physical window '{raw}': distance must be positive."
            )
        scaled = val * _MFLMM_UNIT_MULT[unit]
        if (not math.isfinite(scaled)) or scaled > float(_MFLMM_MAX_SPEC_INT):
            raise ValueError(
                f"Invalid -mflmm physical window '{raw}': distance exceeds maximum supported value ({_MFLMM_MAX_SPEC_INT} bp)."
            )
        bp = int(round(scaled))
        if bp > _MFLMM_MAX_SPEC_INT:
            raise ValueError(
                f"Invalid -mflmm physical window '{raw}': distance exceeds maximum supported value ({_MFLMM_MAX_SPEC_INT} bp)."
            )
        if bp < MFLMM_MIN_WINDOW_BP:
            raise ValueError(
                f"Invalid -mflmm physical window '{raw}' ({bp} bp): "
                f"minimum supported window is 100kb ({MFLMM_MIN_WINDOW_BP} bp)."
            )
        return 0, bp, f"LORO({format_mflmm_bp_window(bp)})"

    raise ValueError(
        f"Invalid -mflmm spec '{raw}': expected a non-negative integer chunk count "
        "(0=Global, 1=LOCO, >=2=LORO chunks/chr) or a physical distance >= 100kb "
        "with unit bp/kb/mb/gb (e.g., 100000bp, 100kb, 50mb)."
    )

import numpy as np
import pandas as pd

import janusx.janusx as jxrs
from janusx.gfreader.gfreader import (
    _read_plink_fam_sample_ids,
    detect_existing_plink_kind,
    inspect_genotype_file,
)
from janusx.script._common import sysinfo as psutil


def _resolve_plink_input(genofile: str) -> str:
    """Normalize PLINK1 BED/BIM/FAM or PLINK2 PGEN/PVAR/PSAM path while preserving format."""
    path = str(genofile).strip()
    low = path.lower()
    for ext in (".pgen", ".pvar.zst", ".pvar", ".psam"):
        if low.endswith(ext):
            return f"{path[: -len(ext)]}.pgen"
    for ext in (".bed", ".bim", ".fam"):
        if low.endswith(ext):
            return f"{path[: -len(ext)]}.bed"
    return path


def _read_plink_meta(geno_input: str) -> tuple[list[str], int]:
    """Read sample IDs and total variant count from PLINK1 (.fam/.bim) or PLINK2 (.psam/.pgen)."""
    resolved = detect_existing_plink_kind(geno_input)
    if resolved is None:
        raise FileNotFoundError(
            f"MFLMM requires PLINK BED/BIM/FAM or PLINK2 PGEN/PVAR/PSAM input; "
            f"could not resolve files for '{geno_input}'."
        )
    try:
        sample_ids, n_snps = inspect_genotype_file(geno_input, snps_only=False)
        return [str(s) for s in sample_ids], int(n_snps)
    except Exception:
        sample_ids = _read_plink_fam_sample_ids(geno_input)
        return [str(s) for s in sample_ids], 0


def _prepare_trait_samples_and_covariates(
    *,
    trait: str,
    base_valid_mask: np.ndarray,
    qmatrix: Optional[np.ndarray],
    cov_all: Optional[np.ndarray],
    logger: logging.Logger,
    warn_dropped: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate Q/covariate shapes, filter samples with missing/non-finite covariates
    (with explicit warning), and raise ValueError on mismatched dimensions or all-NA columns."""
    n_total = int(base_valid_mask.shape[0])
    extra_blocks: list[tuple[str, np.ndarray]] = []
    for label, raw in (("Q matrix", qmatrix), ("covariates", cov_all)):
        if raw is None:
            continue
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[0] != n_total:
            raise ValueError(
                f"[MFLMM] Trait {trait}: {label} shape {arr.shape} does not match sample count {n_total}."
            )
        if arr.shape[1] > 0:
            extra_blocks.append((label, arr))

    valid_mask = np.array(base_valid_mask, dtype=np.bool_, copy=True)
    if extra_blocks:
        # Fail fast if any covariate column is completely non-finite on the trait's valid samples.
        for label, arr in extra_blocks:
            sub = arr[valid_mask, :]
            if sub.shape[0] > 0:
                all_bad_cols = np.where(~np.any(np.isfinite(sub), axis=0))[0]
                if all_bad_cols.size > 0:
                    raise ValueError(
                        f"[MFLMM] Trait {trait}: {label} has all-non-finite column(s) "
                        f"{all_bad_cols.tolist()} on valid samples."
                    )
        # Complete-case sample filtering across all covariates (never silently drop a column).
        cov_row_ok = np.ones(n_total, dtype=np.bool_)
        for _, arr in extra_blocks:
            cov_row_ok &= np.all(np.isfinite(arr), axis=1)
        n_before = int(np.count_nonzero(valid_mask))
        valid_mask &= cov_row_ok
        n_dropped = n_before - int(np.count_nonzero(valid_mask))
        if n_dropped > 0 and warn_dropped:
            logger.warning(
                f"[MFLMM] Trait {trait}: dropped {n_dropped} sample(s) with non-finite Q/covariates."
            )

    n_valid = int(np.count_nonzero(valid_mask))
    cols: list[np.ndarray] = [np.ones((n_valid, 1), dtype=np.float64)]
    for _, arr in extra_blocks:
        cols.append(arr[valid_mask, :])
    x = np.hstack(cols) if n_valid > 0 else np.empty((0, 1), dtype=np.float64)
    if n_valid > 0 and not np.all(np.isfinite(x)):
        raise ValueError(f"[MFLMM] Trait {trait}: non-finite values remain in covariate design matrix.")
    return valid_mask, np.ascontiguousarray(x, dtype=np.float64)


def _mflmm_exact_vc_max_n() -> int:
    raw = os.environ.get("JANUSX_MFLMM_EXACT_VC_MAX_N", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return MFLMM_EXACT_VC_N_MAX


def _mflmm_allow_grm_reml_vc() -> bool:
    """Return True unless the user explicitly forced another Rust VC method via env."""
    override = os.environ.get("JANUSX_MFLMM_VC_METHOD", "").strip().lower()
    if override and override not in {"auto", "grm_reml"}:
        return False
    return True


def _mflmm_exact_vc_peak_bytes(n: int) -> int:
    """Estimate peak host RAM for dense n x n symmetric EVD (DSYEVD: ~4*n^2*f64; DSYEVR: ~3*n^2*f64)."""
    driver = (
        os.environ.get("JX_EIGH_DRIVER", "").strip().lower()
        or os.environ.get("JX_GWAS_EIGH_DRIVER", "").strip().lower()
    )
    mult = 3 if driver in {"dsyevr", "syevr", "evr"} else 4
    return int(n) * int(n) * 8 * mult


def _mflmm_exact_vc_budget_reason(n: int) -> Optional[str]:
    """Return None if dense exact EVD fits within explicit cap and 85% of live remaining RAM."""
    est = _mflmm_exact_vc_peak_bytes(n)
    gib = 1024.0 ** 3
    max_mb_raw = os.environ.get("JANUSX_MFLMM_EXACT_VC_MAX_MB", "").strip()
    if max_mb_raw:
        try:
            max_mb = int(max_mb_raw)
            if max_mb > 0 and est > max_mb * 1024 * 1024:
                return (
                    f"estimated EVD peak {est / gib:.2f} GiB exceeds "
                    f"JANUSX_MFLMM_EXACT_VC_MAX_MB ({max_mb / 1024.0:.2f} GiB)"
                )
        except ValueError:
            pass
    from janusx.script._common.memory import detect_available_host_memory_bytes

    avail_bytes, _, _ = detect_available_host_memory_bytes()
    if avail_bytes is not None:
        safe_budget = int(max(0, int(avail_bytes)) * 0.85)
        if est > safe_budget:
            return (
                f"estimated EVD peak {est / gib:.2f} GiB exceeds 85% of remaining RAM "
                f"budget ({safe_budget / gib:.2f} GiB)"
            )
    return None


def _estimate_mflmm_h2_from_grm_reml(
    *,
    grm: Optional[np.ndarray],
    keep_idx: Optional[np.ndarray],
    y_valid: np.ndarray,
    x_cov: np.ndarray,
    threads: int,
    logger: logging.Logger,
    trait: str,
    group_evd_cache: Optional[dict[str, tuple[np.ndarray, np.ndarray]]] = None,
) -> Optional[float]:
    """Reuse an already-loaded GRM (when N <= 15,000 and within RAM budget) for exact Profile REML PVE."""
    if grm is None or keep_idx is None:
        return None
    if not _mflmm_allow_grm_reml_vc():
        return None
    n_valid = int(y_valid.shape[0])
    max_n = _mflmm_exact_vc_max_n()
    if n_valid < 4 or n_valid > max_n:
        return None
    try:
        from janusx.assoc.workflow import LMM, _gwas_eigh_from_grm, _log_file_only

        t0 = time.monotonic()
        cached = group_evd_cache.get("evd") if group_evd_cache is not None else None
        if cached is not None:
            eigvals, eigvecs = cached
            evd_secs = 0.0
        else:
            budget_reason = _mflmm_exact_vc_budget_reason(n_valid)
            if budget_reason is not None:
                _log_file_only(
                    logger,
                    logging.INFO,
                    f"MFLMM[{trait}] skipping GRM REML VC reuse ({budget_reason}); "
                    f"falling back to memory-safe internal VC.",
                )
                return None
            eigvals, eigvecs, _evd_backend, evd_secs = _gwas_eigh_from_grm(
                grm,
                threads=int(threads),
                logger=logger,
                stage_label="MFLMM-VC",
                require_rust=True,
                diag_ridge=1e-6,
                subset_idx=keep_idx,
            )
            if group_evd_cache is not None:
                group_evd_cache["evd"] = (eigvals, eigvecs)
        x_no_intercept = x_cov[:, 1:] if (x_cov.ndim == 2 and x_cov.shape[1] > 1) else None
        base_lmm = LMM.from_spectral(
            y=np.asarray(y_valid, dtype=np.float64),
            X=x_no_intercept,
            eigvals=eigvals,
            eigvecs=eigvecs,
            evd_secs=float(evd_secs),
        )
        pve = float(getattr(base_lmm, "pve", float("nan")))
        if not math.isfinite(pve):
            return None
        pve = min(max(pve, 0.0), 1.0)
        elapsed = max(time.monotonic() - t0, 0.0)
        _log_file_only(
            logger,
            logging.INFO,
            f"MFLMM[{trait}] VC reused loaded GRM via exact Profile REML: "
            f"pve={pve:.4f} (N={n_valid}, {elapsed:.2f}s, cached_evd={cached is not None})",
        )
        return pve
    except Exception as exc:
        logger.warning(
            f"[MFLMM] Trait {trait}: GRM REML VC reuse failed ({exc}); "
            f"falling back to internal MFLMM VC estimation."
        )
        return None


def run_mflmm_bed_route(
    *,
    genofile: str,
    pheno: pd.DataFrame,
    ids: Sequence[str],
    outprefix: str,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    qmatrix: Optional[np.ndarray],
    cov_all: Optional[np.ndarray],
    grm: Optional[np.ndarray] = None,
    threads: int,
    logger: logging.Logger,
    max_panel_snps: int = 50000,
    regions_per_chr: int = 0,
    region_window_bp: int = 0,
    pcg_tol: float = 1e-5,
    pcg_max_iter: int = 200,
    genetic_model: str = "add",
    bimranges: Optional[Sequence[tuple[str, int, int]]] = None,
    snps_only: bool = False,
    plot: bool = True,
    use_spinner: bool = False,
    summary_rows: Optional[list[dict[str, Any]]] = None,
    saved_paths: Optional[list[str]] = None,
    trait_names: Optional[Sequence[str]] = None,
    emit_trait_header: bool = True,
    on_trait_start: Optional[Callable[[str], None]] = None,
    on_trait_finish: Optional[Callable[[str, int], None]] = None,
) -> None:
    """Runs Matrix-Free Full-Rank LMM (`-mflmm`) per trait on each trait's
    exact non-missing sample subset without allocating an N x N GRM."""
    if not hasattr(jxrs, "mflmm_assoc_bed_to_tsv"):
        raise RuntimeError(
            "Rust extension is missing `mflmm_assoc_bed_to_tsv`; rebuild with `maturin develop --release`."
        )

    gm_norm = str(genetic_model or "add").strip().lower()
    if gm_norm not in {"add", "additive"}:
        raise ValueError(
            f"MFLMM currently supports additive genetic model ('add') only; got '{genetic_model}'."
        )
    bimranges_arg = (
        [(str(c), int(s), int(e)) for (c, s, e) in bimranges]
        if bimranges
        else None
    )
    snps_only_flag = bool(snps_only)
    if int(pcg_max_iter) < 1:
        raise ValueError(f"MFLMM requires pcg_max_iter >= 1, got {pcg_max_iter}.")
    if not np.isfinite(float(pcg_tol)) or float(pcg_tol) <= 0.0 or float(pcg_tol) >= 1.0:
        raise ValueError(f"MFLMM requires finite 0 < pcg_tol < 1, got {pcg_tol}.")

    from janusx.assoc.workflow import (
        _ProgressAdapter,
        _align_pheno_to_sample_order,
        _cleanup_gwas_result_tmp,
        _emit_trait_header,
        _finalize_gwas_result_tsv,
        _gwas_result_tmp_path,
        _log_file_only,
        _progress_callback_step,
        _resolve_trait_iter,
        _rich_success,
        _run_fastplot_from_tsv_with_status,
        _safe_trait_file_label,
        _start_indeterminate_progress_bar,
        _stop_indeterminate_progress_bar,
        _trait_values_and_mask,
        format_elapsed,
    )

    geno_input = _resolve_plink_input(genofile)
    fam_ids, n_bim_snps = _read_plink_meta(geno_input)
    fam_id_to_idx = {sid: idx for idx, sid in enumerate(fam_ids)}
    regions_per_chr_i = int(regions_per_chr)
    region_window_bp_i = int(region_window_bp)
    if regions_per_chr_i < 0 or regions_per_chr_i > _MFLMM_MAX_SPEC_INT:
        raise ValueError(
            f"MFLMM requires 0 <= regions_per_chr <= {_MFLMM_MAX_SPEC_INT}, got {regions_per_chr}."
        )
    if region_window_bp_i < 0 or region_window_bp_i > _MFLMM_MAX_SPEC_INT:
        raise ValueError(
            f"MFLMM requires 0 <= region_window_bp <= {_MFLMM_MAX_SPEC_INT}, got {region_window_bp}."
        )
    if regions_per_chr_i > 0 and region_window_bp_i > 0:
        raise ValueError(
            "MFLMM cannot specify both regions_per_chr and region_window_bp simultaneously."
        )
    if region_window_bp_i > 0:
        if region_window_bp_i < MFLMM_MIN_WINDOW_BP:
            raise ValueError(
                f"MFLMM physical window ({region_window_bp_i} bp) is below minimum {MFLMM_MIN_WINDOW_BP} bp (100kb)."
            )
        mflmm_mode_label = f"LORO({format_mflmm_bp_window(region_window_bp_i)})"
    elif regions_per_chr_i == 0:
        mflmm_mode_label = "Global"
    elif regions_per_chr_i == 1:
        mflmm_mode_label = "LOCO"
    else:
        mflmm_mode_label = f"LORO({regions_per_chr_i}/chr)"

    pheno_aligned, ids_aligned = _align_pheno_to_sample_order(pheno, ids)
    ids_arr = [str(s) for s in ids_aligned]
    aligned_fam_idx = np.full(len(ids_arr), -1, dtype=np.int64)
    for i, sid in enumerate(ids_arr):
        pos = fam_id_to_idx.get(sid)
        if pos is not None:
            aligned_fam_idx[i] = pos

    trait_iter = _resolve_trait_iter(
        pheno_aligned,
        list(trait_names) if trait_names is not None else None,
    )
    multi_trait_mode = len(trait_iter) > 1
    process = psutil.Process(os.getpid())
    n_cores = max(1, int(os.cpu_count() or 1))

    def _run_one_trait(
        *,
        trait: str,
        n_valid: int,
        sample_indices: np.ndarray,
        y_valid: np.ndarray,
        x_cov: np.ndarray,
        keep_idx: Optional[np.ndarray] = None,
        group_evd_cache: Optional[dict[str, tuple[np.ndarray, np.ndarray]]] = None,
        shared_model: Any = None,
        amortized_prep_secs: float = 0.0,
    ) -> None:
        row_start = len(summary_rows) if summary_rows is not None else 0
        if on_trait_start is not None:
            on_trait_start(trait)
        t0 = time.monotonic()
        cpu_t0 = process.cpu_times()
        peak_rss = process.memory_info().rss

        pname_tag = _safe_trait_file_label(trait)
        out_tsv = f"{outprefix}.{pname_tag}.mflmm.tsv"
        tmp_tsv = _gwas_result_tmp_path(out_tsv)
        if emit_trait_header:
            _emit_trait_header(
                logger,
                trait,
                int(n_valid),
                pve=None,
                use_spinner=bool(use_spinner),
                width=60,
            )

        gwas_total = max(1, int(n_bim_snps))
        progress_every = int(max(1, _progress_callback_step(gwas_total)))
        spin_handle = (
            _start_indeterminate_progress_bar("PCG")
            if bool(use_spinner)
            else None
        )
        gwas_pbar: Optional[_ProgressAdapter] = None
        gwas_last_done = 0
        gwas_ok = False
        _mflmm_rep = getattr(logger, "_janusx_run_reporter", None)
        def _pcg_progress(
            it: int, max_it: int, conv: int, total_reg: int, max_res: float
        ) -> None:
            msg = (
                f"PCG (iter {int(it)}/{int(max_it)}, "
                f"reg {int(conv)}/{int(total_reg)}, res={float(max_res):.2e})"
            )
            if spin_handle is not None and hasattr(spin_handle, "set_desc"):
                try:
                    spin_handle.set_desc(msg)
                except Exception:
                    pass
            if _mflmm_rep is not None:
                try:
                    _mflmm_rep.live_stage_progress(
                        int(it),
                        int(max_it),
                        stage="PCG",
                        trait=str(trait),
                        kind="bounded",
                    )
                except Exception:
                    pass
            elif conv >= total_reg or it in (1, max_it) or it % 5 == 0:
                _log_file_only(logger, logging.INFO, f"[{trait}] {msg}")

        def _scan_progress(done: int, total: int) -> None:
            nonlocal spin_handle, gwas_pbar, gwas_last_done, gwas_total
            if total > 0:
                gwas_total = int(total)
            if spin_handle is not None:
                try:
                    _stop_indeterminate_progress_bar(spin_handle)
                except Exception:
                    pass
                spin_handle = None
            if gwas_pbar is None:
                gwas_pbar = _ProgressAdapter(
                    total=max(1, gwas_total),
                    desc="Scan",
                    force_animate=True,
                    logger=logger,
                    trait=str(trait),
                )
                gwas_last_done = 0
            d = int(max(0, min(int(done), max(1, gwas_total))))
            step = int(max(0, d - gwas_last_done))
            if step > 0 and gwas_pbar is not None:
                gwas_pbar.update(step)
                gwas_last_done = d

        fixed_h2_arg = _estimate_mflmm_h2_from_grm_reml(
            grm=grm,
            keep_idx=keep_idx,
            y_valid=y_valid,
            x_cov=x_cov,
            threads=int(threads),
            logger=logger,
            trait=trait,
            group_evd_cache=group_evd_cache,
        )
        try:
            if shared_model is not None:
                stats = shared_model.run_trait(
                    y_valid,
                    tmp_tsv,
                    float(pcg_tol),
                    int(pcg_max_iter),
                    progress_callback=_scan_progress,
                    progress_every=progress_every,
                    pcg_progress_callback=_pcg_progress,
                    snps_only=snps_only_flag,
                    bimranges=bimranges_arg,
                    fixed_h2=fixed_h2_arg,
                )
            else:
                stats = jxrs.mflmm_assoc_bed_to_tsv(
                    geno_input,
                    sample_indices,
                    y_valid,
                    x_cov,
                    tmp_tsv,
                    float(maf_threshold),
                    float(max_missing_rate),
                    float(het_threshold),
                    int(max_panel_snps),
                    regions_per_chr_i,
                    float(pcg_tol),
                    int(pcg_max_iter),
                    int(threads),
                    progress_callback=_scan_progress,
                    progress_every=progress_every,
                    pcg_progress_callback=_pcg_progress,
                    region_window_bp=region_window_bp_i,
                    snps_only=snps_only_flag,
                    bimranges=bimranges_arg,
                    fixed_h2=fixed_h2_arg,
                )
            gwas_ok = True
        finally:
            if spin_handle is not None:
                try:
                    _stop_indeterminate_progress_bar(spin_handle)
                except Exception:
                    pass
                spin_handle = None
            if gwas_pbar is not None:
                try:
                    if gwas_ok and int(gwas_last_done) < int(max(1, gwas_total)):
                        gwas_pbar.update(int(max(1, gwas_total)) - int(gwas_last_done))
                    if gwas_ok:
                        gwas_pbar.finish()
                except Exception:
                    pass
                gwas_pbar.close(show_done=False)
            if not gwas_ok:
                _cleanup_gwas_result_tmp(tmp_tsv)

        _finalize_gwas_result_tsv(tmp_tsv, out_tsv, geno_input, logger=logger)

        gwas_secs = max(time.monotonic() - t0, 0.0) + max(0.0, float(amortized_prep_secs))
        scan_secs = float(stats.get("scan_secs", 0.0))
        fit_secs = max(0.0, gwas_secs - scan_secs)
        refine_req = int(stats.get("refine_requested", 0))
        refine_ok = int(stats.get("refine_succeeded", 0))
        refine_fail = int(stats.get("refine_failed", 0))
        refine_avg_it = float(stats.get("refine_avg_iters", 0.0))
        refine_secs = float(stats.get("refine_secs", 0.0))

        _log_file_only(
            logger,
            (logging.DEBUG if _mflmm_rep is not None else logging.INFO),
            (
                f"MFLMM[{trait}] ({mflmm_mode_label}) done in {gwas_secs:.2f}s | "
                f"N={int(stats['n_samples'])}, SNPs={int(stats['n_snps_tested'])}, "
                f"panel={int(stats['n_panel_snps'])}, regions={int(stats['n_regions'])}, "
                f"vc={stats.get('vc_method', 'unknown')}, "
                f"h2={float(stats['h2_hat']):.3f}, "
                + (
                    f"delta_pcg={float(stats['delta']):.4g} (clamped from reml={float(stats.get('delta_reml', stats['delta'])):.4g}), "
                    if bool(stats.get("delta_clamped", False))
                    else ""
                )
                + f"nystrom_r={int(stats['nystrom_rank'])} "
                f"({float(stats['nystrom_build_ms']):.1f}ms), "
                f"pcg_avg={float(stats['pcg_avg_iters']):.1f} it ({float(stats['pcg_solve_secs']):.2f}s), "
                f"refine={refine_ok}/{refine_req} (fail={refine_fail}, {refine_avg_it:.1f}it, {refine_secs:.2f}s), "
                f"cal_trim={float(stats['cal_trim']):.3f} "
                f"(lam_GC={float(stats['lambda_gc_raw']):.3f} -> {float(stats['lambda_gc_cal']):.3f})"
            ),
        )
        if refine_fail > 0:
            logger.warning(
                f"[MFLMM] Trait {trait}: {refine_fail}/{refine_req} significant candidates "
                f"failed exact PCG refinement and retained spectral approximations."
            )

        if saved_paths is not None:
            saved_paths.append(out_tsv)

        viz_secs = 0.0
        if plot:
            viz_secs = _run_fastplot_from_tsv_with_status(
                out_tsv,
                y_valid,
                xlabel=trait,
                outpdf=f"{os.path.splitext(out_tsv)[0]}.svg",
                use_spinner=bool(use_spinner),
                emit_done_line=False,
            )

        peak_rss = max(peak_rss, process.memory_info().rss)
        cpu_t1 = process.cpu_times()
        wall = max(time.monotonic() - t0, 1e-12)
        cpu_used = (cpu_t1.user - cpu_t0.user) + (cpu_t1.system - cpu_t0.system)
        avg_cpu = 100.0 * cpu_used / (wall * n_cores)
        peak_rss_gb = float(peak_rss) / (1024.0**3)
        h2_hat = float(stats["h2_hat"])
        delta_reml_val = stats.get("delta_reml", stats.get("delta", None))

        if summary_rows is not None:
            summary_rows.append(
                {
                    "phenotype": trait,
                    "model": "mflmm",
                    "nidv": int(stats["n_samples"]),
                    "input_snp": int(n_bim_snps),
                    "eff_snp": int(stats["n_snps_tested"]),
                    "output_snp": int(stats["n_snps_tested"]),
                    "pve": h2_hat,
                    "h2_hat": h2_hat,
                    "sigma_g2": float(stats.get("sigma_g2", float("nan"))) if stats.get("sigma_g2") is not None else None,
                    "sigma_e2": float(stats.get("sigma_e2", float("nan"))) if stats.get("sigma_e2") is not None else None,
                    "lambda_ve_vg": float(delta_reml_val) if delta_reml_val is not None else None,
                    "association_test": "Score/Wald (spectral + exact PCG refine)",
                    "mflmm_mode_label": str(mflmm_mode_label),
                    "n_panel_snps": int(stats["n_panel_snps"]),
                    "n_regions": int(stats["n_regions"]),
                    "vc_method": str(stats.get("vc_method", "unknown")),
                    "nystrom_rank": int(stats["nystrom_rank"]),
                    "nystrom_build_ms": float(stats["nystrom_build_ms"]),
                    "pcg_tol": float(pcg_tol),
                    "pcg_max_iters": int(stats.get("pcg_max_iters", 0)),
                    "pcg_max_iter_limit": int(pcg_max_iter),
                    "pcg_avg_iters": float(stats["pcg_avg_iters"]),
                    "pcg_solve_secs": float(stats["pcg_solve_secs"]),
                    "cal_trim": float(stats["cal_trim"]),
                    "lambda_gc_raw": float(stats["lambda_gc_raw"]),
                    "lambda_gc_cal": float(stats["lambda_gc_cal"]),
                    "fit_time_s": float(fit_secs),
                    "scan_time_s": float(scan_secs),
                    "avg_cpu": float(avg_cpu),
                    "peak_rss_gb": peak_rss_gb,
                    "gwas_time_s": float(gwas_secs),
                    "viz_time_s": float(viz_secs),
                    "refine_req": refine_req,
                    "refine_ok": refine_ok,
                    "refine_fail": refine_fail,
                    "refine_avg_it": f"{refine_avg_it:.1f}",
                    "refine_secs": f"{refine_secs:.2f}",
                    "refine_requested": refine_req,
                    "refine_succeeded": refine_ok,
                    "refine_failed": refine_fail,
                    "refine_avg_iters": refine_avg_it,
                    "result_file": str(out_tsv),
                }
            )

        done_times: list[str] = [
            f"Fit {format_elapsed(fit_secs)}",
            f"Scan {format_elapsed(scan_secs)}",
        ]
        if refine_req > 0:
            ref_tag = f"Refine {refine_ok}/{refine_req}"
            if refine_fail > 0:
                ref_tag += f" (fail={refine_fail})"
            done_times.append(ref_tag)
        if plot:
            done_times.append(f"Plot {format_elapsed(viz_secs)}")
        _rich_success(
            logger,
            (
                f"MFLMM ...pve {h2_hat:.3f} [{'/'.join(done_times)}]"
                if np.isfinite(h2_hat)
                else f"MFLMM ...Finished [{'/'.join(done_times)}]"
            ),
            use_spinner=bool(use_spinner),
        )
        if on_trait_finish is not None:
            on_trait_finish(trait, row_start)
        elif multi_trait_mode and getattr(logger, "_janusx_run_reporter", None) is None:
            logger.info("")

    use_shared_multi = multi_trait_mode and hasattr(jxrs, "MflmmSharedModel")
    if not use_shared_multi:
        for pname in trait_iter:
            trait = str(pname)
            y_raw, sameidx = _trait_values_and_mask(pheno_aligned, pname)
            base_valid_mask = (
                np.asarray(sameidx, dtype=np.bool_)
                & np.isfinite(y_raw)
                & (aligned_fam_idx >= 0)
            )
            valid_mask, x_cov = _prepare_trait_samples_and_covariates(
                trait=trait,
                base_valid_mask=base_valid_mask,
                qmatrix=qmatrix,
                cov_all=cov_all,
                logger=logger,
            )
            n_valid = int(np.count_nonzero(valid_mask))
            if n_valid < 4:
                logger.warning(
                    f"[MFLMM] Trait {trait}: skipped (only {n_valid} valid samples)."
                )
                continue
            sample_indices = np.ascontiguousarray(
                aligned_fam_idx[valid_mask], dtype=np.int64
            )
            keep_idx = np.flatnonzero(valid_mask).astype(np.int64, copy=False)
            y_valid = np.ascontiguousarray(y_raw[valid_mask], dtype=np.float64)
            _run_one_trait(
                trait=trait,
                n_valid=n_valid,
                sample_indices=sample_indices,
                y_valid=y_valid,
                x_cov=x_cov,
                keep_idx=keep_idx,
            )
        return

    # Multi-trait zero-imputation scheduler: group traits by identical non-missing sample
    # mask + covariate matrix so each group shares one genotype panel, GRM EVD, and Nyström
    # basis; distinct groups build independent Nyström bases (no cross-group warm-start) so
    # multi-trait results match single-trait runs bit-for-bit.
    groups: dict[tuple[bytes, bytes], dict[str, Any]] = {}
    n_valid_traits = 0
    for order_idx, pname in enumerate(trait_iter):
        trait = str(pname)
        y_raw, sameidx = _trait_values_and_mask(pheno_aligned, pname)
        base_valid_mask = (
            np.asarray(sameidx, dtype=np.bool_)
            & np.isfinite(y_raw)
            & (aligned_fam_idx >= 0)
        )
        valid_mask, x_cov = _prepare_trait_samples_and_covariates(
            trait=trait,
            base_valid_mask=base_valid_mask,
            qmatrix=qmatrix,
            cov_all=cov_all,
            logger=logger,
            warn_dropped=True,
        )
        n_valid = int(np.count_nonzero(valid_mask))
        if n_valid < 4:
            logger.warning(
                f"[MFLMM] Trait {trait}: skipped (only {n_valid} valid samples)."
            )
            continue
        n_valid_traits += 1
        sample_indices = np.ascontiguousarray(
            aligned_fam_idx[valid_mask], dtype=np.int64
        )
        mask_hasher = hashlib.blake2b(digest_size=16)
        mask_hasher.update(sample_indices.tobytes())
        mask_hasher.update(np.packbits(valid_mask).tobytes())
        cov_digest = hashlib.blake2b(x_cov.tobytes(), digest_size=16).digest()
        gkey = (mask_hasher.digest(), cov_digest)
        grp = groups.get(gkey)
        if grp is None:
            groups[gkey] = {
                "order": order_idx,
                "n_valid": n_valid,
                "traits": [pname],
            }
        else:
            grp["traits"].append(pname)

    if not groups:
        return

    ordered_groups = sorted(
        groups.values(),
        key=lambda g: (-int(g["n_valid"]), int(g["order"])),
    )
    _log_file_only(
        logger,
        logging.INFO,
        (
            f"MFLMM multi-trait scheduler: {n_valid_traits} trait(s) grouped into "
            f"{len(ordered_groups)} missingness/covariate group(s) "
            f"(zero phenotype imputation)."
        ),
    )

    shared_model: Any = None
    try:
        for grp_idx, grp in enumerate(ordered_groups):
            first_pname = grp["traits"][0]
            y0_raw, s0_mask = _trait_values_and_mask(pheno_aligned, first_pname)
            base0 = (
                np.asarray(s0_mask, dtype=np.bool_)
                & np.isfinite(y0_raw)
                & (aligned_fam_idx >= 0)
            )
            valid0, x_cov0 = _prepare_trait_samples_and_covariates(
                trait=str(first_pname),
                base_valid_mask=base0,
                qmatrix=qmatrix,
                cov_all=cov_all,
                logger=logger,
                warn_dropped=False,
            )
            sample_indices0 = np.ascontiguousarray(
                aligned_fam_idx[valid0], dtype=np.int64
            )
            t_prep0 = time.monotonic()
            prep_spin = (
                _start_indeterminate_progress_bar("MFLMM")
                if bool(use_spinner)
                else None
            )
            try:
                shared_model = jxrs.MflmmSharedModel.prepare(
                    geno_input,
                    sample_indices0,
                    x_cov0,
                    float(maf_threshold),
                    float(max_missing_rate),
                    float(het_threshold),
                    int(max_panel_snps),
                    regions_per_chr_i,
                    int(threads),
                    warm_from=None,
                    region_window_bp=region_window_bp_i,
                )
            finally:
                if prep_spin is not None:
                    try:
                        _stop_indeterminate_progress_bar(prep_spin)
                    except Exception:
                        pass
            prep_secs = max(time.monotonic() - t_prep0, 0.0)
            _log_file_only(
                logger,
                logging.INFO,
                (
                    f"MFLMM group {grp_idx + 1}/{len(ordered_groups)} prepared in {prep_secs:.2f}s | "
                    f"traits={len(grp['traits'])}, N={int(shared_model.n_samples)}, "
                    f"nystrom_r={int(shared_model.nystrom_rank)} "
                    f"({float(shared_model.nystrom_build_ms):.1f}ms, "
                    f"warm_start={bool(shared_model.warm_started)})"
                ),
            )
            keep_idx0 = np.flatnonzero(valid0).astype(np.int64, copy=False)
            group_evd_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            try:
                for local_idx, pname in enumerate(grp["traits"]):
                    y_raw, _ = _trait_values_and_mask(pheno_aligned, pname)
                    y_valid = np.ascontiguousarray(y_raw[valid0], dtype=np.float64)
                    _run_one_trait(
                        trait=str(pname),
                        n_valid=int(grp["n_valid"]),
                        sample_indices=sample_indices0,
                        y_valid=y_valid,
                        x_cov=x_cov0,
                        keep_idx=keep_idx0,
                        group_evd_cache=group_evd_cache,
                        shared_model=shared_model,
                        amortized_prep_secs=(prep_secs if local_idx == 0 else 0.0),
                    )
            finally:
                group_evd_cache.clear()
                if shared_model is not None:
                    try:
                        shared_model.close()
                    except Exception:
                        pass
                    shared_model = None
    finally:
        if shared_model is not None:
            try:
                shared_model.close()
            except Exception:
                pass
