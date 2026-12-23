# -*- coding: utf-8 -*-
"""Unified `-pg` / `--preload-genotypes` estimation, budget check, and release helpers.

Shared by GWAS (`janusx.assoc.workflow`), GS (`janusx.gs.workflow`), and GARFIELD
(`janusx.script.garfield`) so all modules enforce the same explicit-`-pg` contract:

- No implicit auto-preloading when `-pg` / `--preload-genotypes` is not passed.
- Resident footprint is estimated from the input BED/PGEN payload plus companion
  variant metadata (`.bim` / `.pvar` / `.pvar.zst`).
- Preload is allowed only when the estimated footprint fits within 95% of the
  effective host memory budget (fail-closed if memory budget cannot be determined
  or is exhausted).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

from . import memory as _common_memory
from . import sysinfo as psutil


@dataclass(frozen=True)
class PreloadBudgetDecision:
    """Result of evaluating whether `-pg` resident preloading fits host RAM."""

    allowed: bool
    est_total_bytes: Optional[int]
    budget_base_bytes: Optional[int]
    max_preload_bytes: int
    budget_label: str
    skip_reason: Optional[str] = None


def estimate_resident_genotype_bytes(
    genotype_input: str,
    *,
    kind: Optional[str] = None,
    prefix: Optional[str] = None,
    n_samples: Optional[int] = None,
    n_snps: Optional[int] = None,
) -> tuple[Optional[str], Optional[int]]:
    """Return ``(src_path, estimated_resident_bytes)`` for a PLINK BED or PGEN input.

    Returns ``(None, None)`` when ``genotype_input`` is not an existing PLINK
    ``bfile`` or ``pfile``.
    """
    if kind is None or prefix is None:
        from janusx._plink import detect_existing_plink_kind

        resolved = detect_existing_plink_kind(str(genotype_input))
        if resolved is None or resolved[0] not in {"bfile", "pfile"}:
            return None, None
        ml_kind, ml_prefix = str(resolved[0]), str(resolved[1])
    else:
        ml_kind = str(kind).strip().lower()
        ml_prefix = str(prefix)
        if ml_kind not in {"bfile", "pfile"}:
            return None, None

    src_path = f"{ml_prefix}.pgen" if ml_kind == "pfile" else f"{ml_prefix}.bed"
    est_packed_bytes: Optional[int] = None
    if ml_kind == "pfile":
        if os.path.isfile(src_path):
            try:
                with open(src_path, "rb") as fh:
                    hdr = fh.read(3)
                if len(hdr) >= 3 and hdr[0:2] == b"\x6c\x1b":
                    if hdr[2] == 0x01:
                        est_packed_bytes = max(0, int(os.path.getsize(src_path)) - 3)
                    elif hdr[2] in (0x02, 0x10):
                        est_packed_bytes = int(os.path.getsize(src_path))
            except OSError:
                est_packed_bytes = None
    else:
        if n_samples is not None and n_snps is not None:
            est_packed_bytes = ((int(n_samples) + 3) // 4) * int(n_snps)
        elif os.path.isfile(src_path):
            try:
                est_packed_bytes = max(0, int(os.path.getsize(src_path)) - 3)
            except OSError:
                est_packed_bytes = None

    est_meta_bytes = 0
    if ml_kind == "pfile":
        for meta_cand in (f"{ml_prefix}.pvar.zst", f"{ml_prefix}.pvar"):
            if os.path.isfile(meta_cand):
                try:
                    est_meta_bytes = int(os.path.getsize(meta_cand))
                except OSError:
                    est_meta_bytes = 0
                break
    else:
        bim_path = f"{ml_prefix}.bim"
        if os.path.isfile(bim_path):
            try:
                est_meta_bytes = int(os.path.getsize(bim_path))
            except OSError:
                est_meta_bytes = 0

    est_total_bytes = (
        int(est_packed_bytes) + int(est_meta_bytes)
        if est_packed_bytes is not None
        else None
    )
    return src_path, est_total_bytes


def evaluate_resident_preload_budget(
    est_total_bytes: Optional[int],
    *,
    detect_available_fn: Optional[
        Callable[[], tuple[Optional[int], Optional[int], Optional[int]]]
    ] = None,
    detect_limit_fn: Optional[Callable[[], Optional[int]]] = None,
    get_total_ram_fn: Optional[Callable[[], Optional[int]]] = None,
    allow_total_ram_fallback: bool = True,
    fraction_num: int = 95,
    fraction_den: int = 100,
) -> PreloadBudgetDecision:
    """Evaluate whether ``est_total_bytes`` fits within the host `-pg` RAM budget."""
    avail_fn = (
        detect_available_fn
        if detect_available_fn is not None
        else _common_memory.detect_available_host_memory_bytes
    )
    try:
        avail_ram_bytes, eff_limit_bytes, _rss_bytes = avail_fn()
    except Exception:
        avail_ram_bytes, eff_limit_bytes = None, None

    extra_limit_bytes: Optional[int] = None
    if detect_limit_fn is not None:
        try:
            extra_limit_bytes = detect_limit_fn()
        except Exception:
            extra_limit_bytes = None

    total_ram_bytes: Optional[int] = None
    if allow_total_ram_fallback:
        try:
            if get_total_ram_fn is not None:
                total_ram_bytes = get_total_ram_fn()
            else:
                total_ram_bytes = int(psutil.virtual_memory().total)
        except Exception:
            total_ram_bytes = None

    budget_candidates: list[int] = []
    if avail_ram_bytes is not None:
        budget_candidates.append(max(0, int(avail_ram_bytes)))
    if extra_limit_bytes is not None:
        budget_candidates.append(max(0, int(extra_limit_bytes)))

    if budget_candidates:
        budget_base_bytes: Optional[int] = min(budget_candidates)
        budget_label = "available/limited host memory"
    elif allow_total_ram_fallback and total_ram_bytes is not None and int(total_ram_bytes) > 0:
        budget_base_bytes = int(total_ram_bytes)
        budget_label = "physical memory"
    else:
        budget_base_bytes = None
        budget_label = (
            "available/limited host memory"
            if eff_limit_bytes is not None
            else "physical memory"
        )

    max_preload_bytes = (
        max(0, (int(budget_base_bytes) * int(fraction_num)) // int(fraction_den))
        if budget_base_bytes is not None
        else 0
    )

    if budget_base_bytes is None:
        return PreloadBudgetDecision(
            allowed=False,
            est_total_bytes=est_total_bytes,
            budget_base_bytes=None,
            max_preload_bytes=0,
            budget_label=budget_label,
            skip_reason=(
                "Skipping -pg/--preload-genotypes: host memory budget could not be "
                "determined; falling back to streaming from disk."
            ),
        )

    if max_preload_bytes <= 0:
        if est_total_bytes is not None and int(est_total_bytes) > 0:
            skip_reason = (
                f"Skipping -pg/--preload-genotypes: estimated RAM "
                f"({int(est_total_bytes) / (1024 ** 3):.2f} GiB) exceeds "
                f"{int(fraction_num)}% of {budget_label} "
                f"(0.00 / {int(budget_base_bytes) / (1024 ** 3):.2f} GiB); "
                "falling back to streaming from disk."
            )
        else:
            skip_reason = (
                f"Skipping -pg/--preload-genotypes: no {budget_label} budget "
                "remaining (0.00 GiB); falling back to streaming from disk."
            )
        return PreloadBudgetDecision(
            allowed=False,
            est_total_bytes=est_total_bytes,
            budget_base_bytes=int(budget_base_bytes),
            max_preload_bytes=0,
            budget_label=budget_label,
            skip_reason=skip_reason,
        )

    if est_total_bytes is None or int(est_total_bytes) <= 0:
        return PreloadBudgetDecision(
            allowed=False,
            est_total_bytes=est_total_bytes,
            budget_base_bytes=int(budget_base_bytes),
            max_preload_bytes=int(max_preload_bytes),
            budget_label=budget_label,
            skip_reason=(
                "Skipping -pg/--preload-genotypes: genotype resident size could not "
                "be estimated; falling back to streaming from disk."
            ),
        )

    if int(est_total_bytes) > max_preload_bytes:
        return PreloadBudgetDecision(
            allowed=False,
            est_total_bytes=int(est_total_bytes),
            budget_base_bytes=int(budget_base_bytes),
            max_preload_bytes=int(max_preload_bytes),
            budget_label=budget_label,
            skip_reason=(
                f"Skipping -pg/--preload-genotypes: estimated RAM "
                f"({int(est_total_bytes) / (1024 ** 3):.2f} GiB) exceeds "
                f"{int(fraction_num)}% of {budget_label} "
                f"({max_preload_bytes / (1024 ** 3):.2f} / "
                f"{int(budget_base_bytes) / (1024 ** 3):.2f} GiB); "
                "falling back to streaming from disk."
            ),
        )

    return PreloadBudgetDecision(
        allowed=True,
        est_total_bytes=int(est_total_bytes),
        budget_base_bytes=int(budget_base_bytes),
        max_preload_bytes=int(max_preload_bytes),
        budget_label=budget_label,
        skip_reason=None,
    )


def release_resident_genotypes(
    token: Optional[int],
    *,
    clear_fn: Optional[Callable[[Optional[int]], object]] = None,
) -> None:
    """Release a registered resident genotype preload token safely."""
    if token is None:
        return
    fn = clear_fn
    if fn is None:
        try:
            from janusx import janusx as _jxrs

            fn = getattr(_jxrs, "gwas_memload_clear", None)
        except Exception:
            fn = None
    if fn is None:
        return
    try:
        fn(int(token))
    except Exception:
        pass
