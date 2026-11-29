# -*- coding: utf-8 -*-
"""
JanusX: Efficient Genetic Relationship Matrix (GRM) Calculator

Design overview
---------------
Input:
  - VCF   : genotype in VCF/VCF.GZ format
  - BFILE : genotype in PLINK binary format (.bed/.bim/.fam prefix)
  - PFILE : genotype in PLINK 2 format (.pgen/.pvar/.psam prefix)
  - FILE  : genotype numeric matrix (.txt/.tsv/.csv/.npy) with sibling prefix.id

Implementation:
  - GRM construction is executed by Rust kernels:
      * `grm_stream_bed_f32` (streamed packed PLINK genotypes)
      * `grm_packed_bed_f32` (packed PLINK genotypes)
  - For VCF/HMP/TXT-like input, CLI materializes a PLINK BED cache first.
  - SNPs are filtered by MAF and missing rate inside Rust kernels.

Output:
  - {prefix}.cGRM.npy / {prefix}.sGRM.npy       : binary GRM (default)
  - {prefix}.cGRM.npy.id / {prefix}.sGRM.npy.id : sample IDs for NPY GRM
  - {prefix}.cGRM.txt / {prefix}.sGRM.txt       : GRM as plain text (if --txt is used)
  - {prefix}.cGRM.txt.id / {prefix}.sGRM.txt.id : sample IDs for text GRM
"""

import os
import sys
import time
import uuid
import shutil
import socket
import argparse
import logging
import json
from contextlib import contextmanager
from typing import Union

import numpy as np
from janusx._plink import canonical_plink_input_path, detect_existing_plink_kind
from janusx.gfreader import (
    inspect_genotype_file,
    prepare_cli_input_cache,
)
from ._common.log import setup_logging
from ._common.cli_args import (
    add_common_genotype_source_args,
    add_common_memory_arg,
    add_common_out_arg,
    add_common_prefix_arg,
    add_common_thread_arg,
    add_common_variant_filter_args,
)
from ._common.config_render import emit_cli_configuration
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.pathcheck import (
    ensure_all_true,
    ensure_file_exists,
    ensure_file_input_exists,
    format_path_for_display,
    ensure_plink_prefix_exists,
)
from ._common.progress import CliStatus, ProgressAdapter, format_elapsed, log_success
from ._common.genocache import configure_genotype_cache_from_out
from ._common.outprefix import apply_output_prefix_compat
from ._common.genoio import (
    build_packed_meta_basic_uncached,
    determine_genotype_source as _determine_genotype_source,
    genotype_load_status_done,
    genotype_load_status_fail,
    genotype_load_status_open,
    packed_meta_active_row_idx,
)
from ._common.threads import (
    apply_blas_thread_env,
    detect_rust_blas_backend,
    detect_effective_threads,
    format_requested_thread_usage,
    get_rust_blas_threads,
    maybe_warn_non_openblas,
    require_openblas_by_default,
    set_rust_blas_threads,
)
from ._common.grmstable import (
    save_grm_npy_blocked,
)
from ._common.grmio import read_id_file, resolve_grm_id_path
from ._common.memory import (
    bed_block_target_env as _common_bed_block_target_env,
    decode_memory_gb_to_mb as _common_decode_memory_gb_to_mb,
    normalize_decode_memory_gb as _common_normalize_decode_memory_gb,
    resolve_decode_block_rows as _common_resolve_decode_block_rows,
    resolve_decode_mmap_window_mb as _common_resolve_decode_mmap_window_mb,
)

try:
    from janusx.janusx import (
        gblup_grm_from_meta_to_npy as _gblup_grm_from_meta_to_npy,
        grm_bed_f32_row_band_from_meta as _grm_bed_f32_row_band_from_meta,
        grm_bed_f32_row_band_from_meta_to_npy as _grm_bed_f32_row_band_from_meta_to_npy,
        grm_bed_f32_tiled_from_meta_to_npy as _grm_bed_f32_tiled_from_meta_to_npy,
        grm_bed_f64_from_meta as _grm_bed_f64_from_meta,
        grm_packed_bed_f32 as _grm_packed_bed_f32,
        grm_stream_bed_f32 as _grm_stream_bed_f32,
        grm_stream_bed_f32_to_npy as _grm_stream_bed_f32_to_npy,
    )
except Exception:
    _gblup_grm_from_meta_to_npy = None
    _grm_bed_f32_row_band_from_meta = None
    _grm_bed_f32_row_band_from_meta_to_npy = None
    _grm_bed_f32_tiled_from_meta_to_npy = None
    _grm_bed_f64_from_meta = None
    _grm_packed_bed_f32 = None
    _grm_stream_bed_f32 = None
    _grm_stream_bed_f32_to_npy = None

try:
    from janusx.janusx import (
        spgrm_bed_to_jxgrm as _spgrm_bed_to_jxgrm,
        spgrm_bed_to_jxgrm_from_meta as _spgrm_bed_to_jxgrm_from_meta,
        spgrm_dense_f32_to_jxgrm as _spgrm_dense_f32_to_jxgrm,
        spgrm_dense_npy_to_jxgrm as _spgrm_dense_npy_to_jxgrm,
    )
except Exception:
    _spgrm_bed_to_jxgrm = None
    _spgrm_bed_to_jxgrm_from_meta = None
    _spgrm_dense_f32_to_jxgrm = None
    _spgrm_dense_npy_to_jxgrm = None

try:
    from janusx.janusx import (
        grm_kfile_f32 as _grm_kfile_f32,
        grm_kfile_f32_to_npy as _grm_kfile_f32_to_npy,
        kfile_inspect as _kfile_inspect,
    )
except Exception:
    _grm_kfile_f32 = None
    _grm_kfile_f32_to_npy = None
    _kfile_inspect = None

try:
    from janusx.janusx import spgrm_kfile_to_jxgrm as _spgrm_kfile_to_jxgrm
except Exception:
    _spgrm_kfile_to_jxgrm = None

try:
    from janusx.janusx import (
        grm_jhibd_f32 as _grm_jhibd_f32,
        grm_jhibd_f32_to_npy as _grm_jhibd_f32_to_npy,
        hgwas_inspect_jhibd as _hgwas_inspect_jhibd,
    )
except Exception:
    _grm_jhibd_f32 = None
    _grm_jhibd_f32_to_npy = None
    _hgwas_inspect_jhibd = None


DEFAULT_BED_MEMORY_GB = 1.0
_GRM_AUTO_MEM_DENSE_BLOCK_ROWS = 4096
_GRM_AUTO_MEM_SPARSE_BLOCK_ROWS = 4096
_GRM_AUTO_MEM_PACKED_BLOCK_ROWS = 4096
_GRM_AUTO_MEM_MIN_GB = 0.125
_GRM_WORKING_BUFFERS_DENSE = 2
_GRM_WORKING_BUFFERS_SPARSE = 2


def _normalize_plink_prefix_path(path_or_prefix: str) -> str:
    p = str(path_or_prefix).strip()
    low = p.lower()
    for suffix in (".bed", ".bim", ".fam", ".pgen", ".pvar.zst", ".pvar", ".psam"):
        if low.endswith(suffix):
            return p[: -len(suffix)]
    return p


def _is_plink_prefix_path(path_or_prefix: str) -> bool:
    return detect_existing_plink_kind(str(path_or_prefix)) is not None


def _log_file_only(
    logger: logging.Logger,
    level: int,
    msg: str,
    *args: object,
) -> None:
    if logger is None:
        return
    record = logger.makeRecord(
        logger.name,
        int(level),
        fn="",
        lno=0,
        msg=str(msg),
        args=args,
        exc_info=None,
    )
    for handler in list(getattr(logger, "handlers", [])):
        if isinstance(handler, logging.FileHandler):
            handler.handle(record)


def _log_verbose_or_file_only(
    logger: logging.Logger,
    *,
    verbose: bool,
    msg: str,
    args: tuple[object, ...] = (),
) -> None:
    if bool(verbose):
        logger.info(str(msg), *args)
    else:
        _log_file_only(logger, logging.INFO, str(msg), *args)


def _normalize_memory_gb(memory_gb: Union[int, float, None]) -> float | None:
    if memory_gb is None:
        return None
    return float(
        _common_normalize_decode_memory_gb(
            memory_gb,
            default_gb=float(DEFAULT_BED_MEMORY_GB),
        )
    )


def _memory_gb_to_mb(memory_gb: Union[int, float, None]) -> float:
    return float(
        _common_decode_memory_gb_to_mb(
            memory_gb,
            default_gb=float(DEFAULT_BED_MEMORY_GB),
        )
    )


def _memory_gb_for_target_decode_shape(
    row_width: int,
    target_rows: int,
    *,
    elem_bytes: int = 4,
    buffers: int = 1,
    min_gb: float = _GRM_AUTO_MEM_MIN_GB,
) -> float:
    width = int(max(1, int(row_width)))
    rows = int(max(1, int(target_rows)))
    bytes_need = (
        width
        * rows
        * int(max(1, int(elem_bytes)))
        * int(max(1, int(buffers)))
    )
    gb_need = float(bytes_need) / float(1024 ** 3)
    return float(max(float(min_gb), gb_need))


def _resolve_grm_auto_decode_memory_gb(
    *,
    n_samples_total: int,
    n_markers_total: int,
    sparse: bool,
) -> tuple[float, str]:
    n_total = int(max(1, int(n_samples_total)))
    m_total = int(max(1, int(n_markers_total)))
    if bool(sparse):
        block_rows = min(int(_GRM_AUTO_MEM_SPARSE_BLOCK_ROWS), m_total)
        return (
            _memory_gb_for_target_decode_shape(
                n_total,
                block_rows,
                elem_bytes=4,
                buffers=_GRM_WORKING_BUFFERS_SPARSE,
            ),
            (
                f"sparse-GRM stream-bed block_rows={int(block_rows)} "
                f"x{int(_GRM_WORKING_BUFFERS_SPARSE)}"
            ),
        )
    dense_block_rows = min(
        m_total,
        max(
            int(_GRM_AUTO_MEM_DENSE_BLOCK_ROWS),
            int(_GRM_AUTO_MEM_PACKED_BLOCK_ROWS),
        ),
    )
    return (
        _memory_gb_for_target_decode_shape(
            n_total,
            dense_block_rows,
            elem_bytes=4,
            buffers=_GRM_WORKING_BUFFERS_DENSE,
        ),
        (
            "dense-GRM memmap/packed block_rows="
            f"{int(dense_block_rows)} "
            f"x{int(_GRM_WORKING_BUFFERS_DENSE)}"
        ),
    )


def _format_grm_memory_cfg(
    memory_gb: Union[int, float, None],
    *,
    auto_requested: bool,
    resolved: bool,
) -> str:
    if memory_gb is None:
        return "auto (route-aware; pending inspect)"
    suffix = " (auto)" if bool(auto_requested and resolved) else ""
    return f"{float(memory_gb):.2f} GB{suffix}"


def _format_memory_budget_gb(memory_gb: Union[int, float, None]) -> str:
    if memory_gb is None:
        return "default"
    return f"{float(memory_gb):.2f}"


def _emit_grm_configuration(
    *,
    logger,
    gfile: str,
    args: argparse.Namespace,
    requested_threads: int,
    detected_threads: int,
    outprefix: str,
    auto_memory_requested: bool,
    memory_resolved: bool,
) -> None:
    spgrm_timing_env = str(os.environ.get("JANUSX_SPGRM_TIMING", "")).strip().lower()
    spgrm_timing_enabled = bool(
        spgrm_timing_env and spgrm_timing_env not in {"0", "false", "no", "off"}
    )
    memory_cfg = _format_grm_memory_cfg(
        getattr(args, "memory", None),
        auto_requested=bool(auto_memory_requested),
        resolved=bool(memory_resolved),
    )
    plink_backend_policy = "auto: streaming primary, packed fallback"
    if getattr(args, "dense_grm", None):
        general_rows = [
            ("Dense GRM file", gfile),
            ("Sparse GRM cutoff", "disabled" if args.sparse is None else args.sparse),
            (
                "Threads",
                format_requested_thread_usage(
                    requested_threads=int(requested_threads),
                    using_threads=int(args.thread),
                    detected_threads=int(detected_threads),
                ),
            ),
            ("Save as text", args.txt),
        ]
    elif getattr(args, "ibd", None):
        general_rows = [
            ("IBD ancestry file", gfile),
            (
                "GRM method",
                "Centered (span-weighted)" if args.method == 1 else "Standardized (span-weighted)",
            ),
            ("Weighting", "physical_span_bp"),
            ("Sparse GRM cutoff", "disabled" if args.sparse is None else args.sparse),
            ("Memory", memory_cfg),
            ("Stage timing", bool(args.stage_timing or spgrm_timing_enabled)),
            (
                "Threads",
                format_requested_thread_usage(
                    requested_threads=int(requested_threads),
                    using_threads=int(args.thread),
                    detected_threads=int(detected_threads),
                ),
            ),
            ("Save as text", args.txt),
        ]
    else:
        general_rows = [
            ("Genotype file", gfile),
            ("GRM method", "Centered" if args.method == 1 else "Standardized/weighted"),
            ("Sparse GRM cutoff", "disabled" if args.sparse is None else args.sparse),
            ("MAF threshold", args.maf),
            ("Missing rate", args.geno),
            ("Het threshold", args.het),
            ("Memory", memory_cfg),
            (
                "Experimental part",
                getattr(args, "part_display", None) or "disabled",
            ),
            ("Stage timing", bool(args.stage_timing or spgrm_timing_enabled)),
            (
                "Threads",
                format_requested_thread_usage(
                    requested_threads=int(requested_threads),
                    using_threads=int(args.thread),
                    detected_threads=int(detected_threads),
                ),
            ),
            ("PLINK backend", plink_backend_policy),
            ("Save as text", args.txt),
        ]
    emit_cli_configuration(
        logger,
        app_title="JanusX - GRM",
        config_title="GRM CONFIG",
        host=socket.gethostname(),
        sections=[
            (
                "General",
                general_rows,
            )
        ],
        footer_rows=[("Output prefix", outprefix)],
        line_max_chars=60,
    )


def _decode_block_rows_from_memory_mb(
    n_samples: int,
    n_snps: int,
    memory_mb: Union[int, float],
    *,
    streaming: bool,
) -> int:
    _ = streaming
    return int(
        _common_resolve_decode_block_rows(
            int(n_samples),
            float(memory_mb),
            max_rows=max(1, int(n_snps)),
            buffers=(
                _GRM_WORKING_BUFFERS_SPARSE
                if bool(streaming)
                else _GRM_WORKING_BUFFERS_DENSE
            ),
        )
    )


@contextmanager
def _bed_block_target_env(memory_mb: Union[int, float, None]) -> None:
    with _common_bed_block_target_env(
        memory_mb,
        needs_copy=False,
        buffers=_GRM_WORKING_BUFFERS_DENSE,
    ):
        yield


@contextmanager
def _spgrm_memory_budget_env(memory_mb: Union[int, float, None]) -> None:
    keys = ("JX_SPGRM_DECODE_TARGET_MB", "JANUSX_SPGRM_DECODE_TARGET_MB")
    prev = {key: os.environ.get(key) for key in keys}
    try:
        if memory_mb is not None:
            mb = float(memory_mb)
            target = f"{(mb / float(_GRM_WORKING_BUFFERS_SPARSE)):.6g}"
            os.environ["JX_SPGRM_DECODE_TARGET_MB"] = target
            os.environ["JANUSX_SPGRM_DECODE_TARGET_MB"] = target
        yield
    finally:
        for key, old in prev.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def _resolve_rust_grm_input(
    genofile: str,
    *,
    from_vcf: bool,
    from_hmp: bool,
    from_file: bool,
    snps_only: bool,
    threads: int = 0,
) -> str:
    resolved_plink = detect_existing_plink_kind(str(genofile))
    if resolved_plink is not None:
        return canonical_plink_input_path(str(genofile), resolved_plink[0])

    if not bool(from_vcf or from_hmp or from_file):
        raise RuntimeError(
            f"Rust GRM backend requires PLINK BED/PGEN input, got: {genofile}"
        )

    delim = "," if (from_file and str(genofile).lower().endswith(".csv")) else None
    cached = prepare_cli_input_cache(
        str(genofile),
        snps_only=bool(snps_only),
        delimiter=delim,
        prefer_plink_for_txt=True,
        threads=int(threads),
    )
    if not _is_plink_prefix_path(str(cached)):
        raise RuntimeError(
            "Rust GRM backend requires PLINK BED/PGEN-compatible input. "
            f"Failed to materialize BED cache from: {genofile}"
    )
    return str(cached)


def _packed_ctx_is_lazy_full(packed_ctx: dict) -> bool:
    return str(packed_ctx.get("packed_filter_mode", "")).strip().lower() == "lazy_full"


def _packed_ctx_prefers_metadata_stream(packed_ctx: dict) -> bool:
    if not _packed_ctx_is_lazy_full(packed_ctx):
        return False
    source_prefix = str(packed_ctx.get("source_prefix", "") or "").strip()
    return source_prefix != ""


def _grm_stream_meta_payload(
    packed_ctx: dict,
    *,
    block_rows: int,
    mmap_window_mb: Union[int, None],
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, int]:
    source_prefix_raw = packed_ctx.get("source_prefix", None)
    if source_prefix_raw is None or str(source_prefix_raw).strip() == "":
        raise ValueError("GRM meta stream route requires source_prefix in packed metadata.")
    source_prefix = str(source_prefix_raw).strip()
    active_row_idx = np.ascontiguousarray(
        np.asarray(packed_meta_active_row_idx(packed_ctx), dtype=np.int64).reshape(-1),
        dtype=np.int64,
    )
    if int(active_row_idx.size) <= 0:
        raise ValueError("GRM meta stream route resolved zero active rows.")

    maf_full = np.ascontiguousarray(
        np.asarray(packed_ctx["maf"], dtype=np.float32).reshape(-1),
        dtype=np.float32,
    )
    row_flip_full = np.ascontiguousarray(
        np.asarray(packed_ctx["row_flip"], dtype=np.bool_).reshape(-1),
        dtype=np.bool_,
    )
    packed_raw = packed_ctx.get("packed", None)
    compact_from_active = bool(
        _packed_ctx_is_lazy_full(packed_ctx)
        or ((packed_raw is None) and (int(maf_full.shape[0]) != int(active_row_idx.shape[0])))
    )
    if compact_from_active:
        row_flip_arg = np.ascontiguousarray(row_flip_full[active_row_idx], dtype=np.bool_)
        row_maf_arg = np.ascontiguousarray(maf_full[active_row_idx], dtype=np.float32)
    else:
        row_flip_arg = row_flip_full
        row_maf_arg = maf_full

    if mmap_window_mb is None:
        n_samples = int(packed_ctx["n_samples"])
        bytes_per_snp = max(1, (n_samples + 3) // 4)
        mmap_window_mb_resolved = int(
            max(
                1,
                (int(max(1, int(block_rows))) * bytes_per_snp + (1024 * 1024 - 1))
                // (1024 * 1024),
            )
        )
    else:
        mmap_window_mb_resolved = int(max(1, int(mmap_window_mb)))
    return (
        source_prefix,
        active_row_idx,
        row_flip_arg,
        row_maf_arg,
        mmap_window_mb_resolved,
    )


def _parse_grm_part_cli(
    raw_part: object,
    raw_part_group: object,
) -> tuple[tuple[int, int | None] | None, tuple[str, int] | None, str | None]:
    part_spec: tuple[int, int | None] | None = None
    part_group_spec: tuple[str, int] | None = None
    display: str | None = None

    if raw_part is not None:
        vals = [str(x).strip() for x in list(raw_part)]
        if len(vals) <= 0 or len(vals) > 2:
            raise ValueError("`-part/--part` expects `N` or `N IDX`.")
        try:
            n_parts = int(vals[0])
        except Exception as ex:
            raise ValueError(f"Invalid `-part` count: {vals[0]!r}") from ex
        if n_parts <= 0:
            raise ValueError("`-part` count must be positive.")
        idx: int | None = None
        if len(vals) >= 2:
            try:
                idx = int(vals[1])
            except Exception as ex:
                raise ValueError(f"Invalid `-part` index: {vals[1]!r}") from ex
            if idx <= 0:
                raise ValueError("`-part` index must be positive.")
        part_spec = (n_parts, idx)
        display = f"{n_parts}/{idx}" if idx is not None else f"{n_parts}/all"

    if raw_part_group is not None:
        vals = [str(x).strip() for x in list(raw_part_group)]
        if len(vals) != 2:
            raise ValueError("`-part-group/--part-group` expects `GROUPS.txt IDX`.")
        group_path = vals[0]
        if group_path == "":
            raise ValueError("`-part-group` group file path must not be empty.")
        try:
            group_idx = int(vals[1])
        except Exception as ex:
            raise ValueError(f"Invalid `-part-group` index: {vals[1]!r}") from ex
        if group_idx <= 0:
            raise ValueError("`-part-group` index must be positive.")
        part_group_spec = (group_path, group_idx)
        display_group = f"{os.path.basename(group_path)}#{group_idx}"
        if display is not None:
            raise ValueError("Please provide only one of `-part` or `-part-group`.")
        display = display_group

    return part_spec, part_group_spec, display


def _triangular_work_prefix(row_count: int) -> int:
    n = int(max(0, int(row_count)))
    return (n * (n + 1)) // 2


def _equal_work_row_ranges(n_samples: int, n_parts: int) -> list[tuple[int, int]]:
    n = int(n_samples)
    p = int(n_parts)
    if n <= 0:
        raise ValueError("Sample count must be positive for GRM part partitioning.")
    if p <= 0:
        raise ValueError("Part count must be positive.")
    if p > n:
        raise ValueError(f"Part count {p} exceeds sample count {n}.")

    total = _triangular_work_prefix(n)
    out: list[tuple[int, int]] = []
    start = 0
    for part_idx in range(1, p + 1):
        min_end = start + 1
        max_end = n - (p - part_idx)
        if part_idx == p:
            end = n
        else:
            target = (part_idx * total) / float(p)
            lo = min_end
            hi = max_end
            while lo < hi:
                mid = (lo + hi) // 2
                if _triangular_work_prefix(mid) < target:
                    lo = mid + 1
                else:
                    hi = mid
            end_hi = max(min_end, min(max_end, lo))
            end_lo = max(min_end, min(max_end, end_hi - 1))
            diff_hi = abs(_triangular_work_prefix(end_hi) - target)
            diff_lo = abs(_triangular_work_prefix(end_lo) - target)
            end = end_lo if diff_lo <= diff_hi else end_hi
        out.append((start, end))
        start = end
    if start != n:
        out[-1] = (out[-1][0], n)
    return out


def _load_group_part_order(
    groups_path: str,
    sample_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], list[str]]:
    sample_ids_arr = np.asarray(sample_ids, dtype=str).reshape(-1)
    if int(sample_ids_arr.shape[0]) <= 0:
        raise ValueError("Sample IDs are empty; cannot resolve `-part-group`.")
    if not os.path.isfile(str(groups_path)):
        raise FileNotFoundError(f"Group file not found: {groups_path}")

    group_by_sample: dict[str, str] = {}
    with open(str(groups_path), "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            text = str(raw_line).strip()
            if text == "" or text.startswith("#"):
                continue
            parts = text.split()
            if len(parts) < 2:
                raise ValueError(
                    f"{groups_path}:{line_no}: expected at least 2 columns: sample_id group_id"
                )
            sample_id = str(parts[0]).strip()
            group_id = str(parts[1]).strip()
            if sample_id == "" or group_id == "":
                raise ValueError(
                    f"{groups_path}:{line_no}: sample_id/group_id must not be empty."
                )
            if sample_id in group_by_sample:
                raise ValueError(f"{groups_path}:{line_no}: duplicate sample_id: {sample_id}")
            group_by_sample[sample_id] = group_id

    sample_to_idx = {str(sid): i for i, sid in enumerate(sample_ids_arr.tolist())}
    unknown = sorted([sid for sid in group_by_sample.keys() if sid not in sample_to_idx])
    if len(unknown) > 0:
        preview = ", ".join(unknown[:5])
        raise ValueError(
            f"`-part-group` file contains samples absent from genotype IDs: {preview}"
        )
    missing = [str(sid) for sid in sample_ids_arr.tolist() if str(sid) not in group_by_sample]
    if len(missing) > 0:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"`-part-group` file is missing genotype samples: {preview}"
        )

    group_to_indices: dict[str, list[int]] = {}
    for idx, sid in enumerate(sample_ids_arr.tolist()):
        gid = group_by_sample[str(sid)]
        group_to_indices.setdefault(gid, []).append(int(idx))

    sorted_groups = sorted(
        group_to_indices.keys(),
        key=lambda gid: (
            -len(group_to_indices[gid]),
            min(group_to_indices[gid]),
            str(gid),
        ),
    )
    ordered_indices: list[int] = []
    row_ranges: list[tuple[int, int]] = []
    start = 0
    for gid in sorted_groups:
        idxs = list(group_to_indices[gid])
        ordered_indices.extend(idxs)
        end = start + len(idxs)
        row_ranges.append((start, end))
        start = end

    ordered_idx_arr = np.ascontiguousarray(np.asarray(ordered_indices, dtype=np.int64))
    ordered_ids = np.asarray(sample_ids_arr[ordered_idx_arr], dtype=str)
    return ordered_ids, ordered_idx_arr, row_ranges, [str(gid) for gid in sorted_groups]


def _prepare_grm_part_meta_payload(
    *,
    genofile: str,
    n_samples: int,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    block_rows: int,
    mmap_window_mb: Union[int, None],
    threads: int,
) -> dict[str, object]:
    packed_meta_ctx = _prepare_grm_stats_meta_ctx(
        genofile=str(genofile),
        n_samples=int(n_samples),
        maf_threshold=float(maf_threshold),
        max_missing_rate=float(max_missing_rate),
        het_threshold=float(het_threshold),
        snps_only=bool(snps_only),
        mmap_window_mb=mmap_window_mb,
        threads=int(threads),
    )
    (
        source_prefix,
        row_source_indices,
        row_flip,
        row_maf,
        mmap_window_mb_resolved,
    ) = _grm_stream_meta_payload(
        packed_meta_ctx,
        block_rows=int(block_rows),
        mmap_window_mb=mmap_window_mb,
    )
    n_total_sites = int(packed_meta_ctx.get("n_total_sites", 0) or 0)
    if n_total_sites <= 0:
        raise RuntimeError("GRM part meta route resolved invalid n_total_sites.")
    return {
        "source_prefix": str(source_prefix),
        "row_source_indices": row_source_indices,
        "row_flip": row_flip,
        "row_maf": row_maf,
        "mmap_window_mb": int(mmap_window_mb_resolved),
        "n_total_sites": int(n_total_sites),
        "eff_m_hint": int(row_source_indices.shape[0]),
    }


def _prepare_grm_stats_meta_ctx(
    *,
    genofile: str,
    n_samples: int,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    mmap_window_mb: Union[int, None],
    threads: int,
) -> dict[str, object]:
    status_desc = "Computing GRM row statistics..."
    with CliStatus(status_desc, enabled=True, use_process=True) as task:
        try:
            _sample_ids_meta, packed_meta_ctx = build_packed_meta_basic_uncached(
                str(genofile),
                maf=float(maf_threshold),
                missing_rate=float(max_missing_rate),
                het_threshold=float(het_threshold),
                snps_only=bool(snps_only),
                expected_n_samples=int(n_samples),
                mmap_window_mb=mmap_window_mb,
                threads=max(1, int(threads)),
            )
        except Exception:
            task.fail(status_desc)
            raise
        task.complete(status_desc)
    return packed_meta_ctx


@contextmanager
def _spgrm_timing_env(enabled: bool):
    prev = os.environ.get("JANUSX_SPGRM_TIMING")
    if bool(enabled):
        os.environ["JANUSX_SPGRM_TIMING"] = "1"
    try:
        yield
    finally:
        if bool(enabled):
            if prev is None:
                os.environ.pop("JANUSX_SPGRM_TIMING", None)
            else:
                os.environ["JANUSX_SPGRM_TIMING"] = prev


def build_grm_row_band_from_meta_payload(
    *,
    payload: dict[str, object],
    row_start: int,
    row_end: int,
    sample_indices: np.ndarray | None,
    method: int,
    block_rows: int,
    threads: int,
    stage_timing: bool,
    desc: str,
    logger,
) -> tuple[np.ndarray, int]:
    if _grm_bed_f32_row_band_from_meta is None:
        raise RuntimeError(
            "Rust GRM part meta kernel is unavailable. Rebuild JanusX extension to export "
            "`grm_bed_f32_row_band_from_meta`."
        )
    eff_m_hint = int(payload["eff_m_hint"])
    pbar = ProgressAdapter(
        total=max(1, eff_m_hint),
        desc=str(desc),
        emit_done=False,
        force_animate=True,
    )
    build_t0 = time.monotonic()
    last_done = 0
    last_total = max(1, eff_m_hint)

    def _progress_cb(done: int, total: int) -> None:
        nonlocal last_done, last_total
        d = max(0, int(done))
        t = max(1, int(total))
        if t != last_total:
            pbar.set_total(t)
            last_total = t
        d = min(d, t)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d

    try:
        with _spgrm_timing_env(bool(stage_timing)):
            part_raw, eff_m_raw, n_use = _grm_bed_f32_row_band_from_meta(
                str(payload["source_prefix"]),
                np.asarray(payload["row_source_indices"], dtype=np.int64),
                np.asarray(payload["row_flip"], dtype=np.bool_),
                np.asarray(payload["row_maf"], dtype=np.float32),
                int(payload["n_total_sites"]),
                int(row_start),
                int(row_end),
                sample_indices=(
                    None
                    if sample_indices is None
                    else np.ascontiguousarray(
                        np.asarray(sample_indices, dtype=np.int64).reshape(-1),
                        dtype=np.int64,
                    )
                ),
                method=int(method),
                block_rows=max(1, int(block_rows)),
                sample_block=0,
                threads=max(1, int(threads)),
                mmap_window_mb=int(payload["mmap_window_mb"]),
                progress_callback=_progress_cb,
                progress_every=max(1, int(block_rows)),
            )
    finally:
        pbar.finish()
        pbar.close()
    build_elapsed = max(0.0, time.monotonic() - build_t0)
    part_arr = np.ascontiguousarray(np.asarray(part_raw, dtype=np.float32))
    eff_m = int(eff_m_raw)
    log_success(
        logger,
        f"{str(desc)} (Effective SNPs: {eff_m}, n={int(n_use)}) ...Finished "
        f"[{format_elapsed(build_elapsed)}]",
        force_color=True,
    )
    return part_arr, eff_m


def build_grm_row_band_to_npy_from_meta_payload(
    *,
    payload: dict[str, object],
    out_npy_path: str,
    row_start: int,
    row_end: int,
    sample_indices: np.ndarray | None,
    method: int,
    block_rows: int,
    sample_block: int,
    threads: int,
    stage_timing: bool,
    desc: str,
    logger,
) -> int:
    if _grm_bed_f32_row_band_from_meta_to_npy is None:
        raise RuntimeError(
            "Rust GRM part NPY kernel is unavailable. Rebuild JanusX extension to export "
            "`grm_bed_f32_row_band_from_meta_to_npy`."
        )
    eff_m_hint = int(payload["eff_m_hint"])
    pbar = ProgressAdapter(
        total=max(1, eff_m_hint),
        desc=str(desc),
        emit_done=False,
        force_animate=True,
    )
    build_t0 = time.monotonic()
    last_done = 0
    last_total = max(1, eff_m_hint)

    def _progress_cb(done: int, total: int) -> None:
        nonlocal last_done, last_total
        d = max(0, int(done))
        t = max(1, int(total))
        if t != last_total:
            pbar.set_total(t)
            last_total = t
        d = min(d, t)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d

    try:
        with _spgrm_timing_env(bool(stage_timing)):
            eff_m_raw, n_use = _grm_bed_f32_row_band_from_meta_to_npy(
                str(payload["source_prefix"]),
                str(out_npy_path),
                np.asarray(payload["row_source_indices"], dtype=np.int64),
                np.asarray(payload["row_flip"], dtype=np.bool_),
                np.asarray(payload["row_maf"], dtype=np.float32),
                int(payload["n_total_sites"]),
                int(row_start),
                int(row_end),
                sample_indices=(
                    None
                    if sample_indices is None
                    else np.ascontiguousarray(
                        np.asarray(sample_indices, dtype=np.int64).reshape(-1),
                        dtype=np.int64,
                    )
                ),
                method=int(method),
                block_rows=max(1, int(block_rows)),
                sample_block=max(1, int(sample_block)),
                threads=max(1, int(threads)),
                mmap_window_mb=int(payload["mmap_window_mb"]),
                progress_callback=_progress_cb,
                progress_every=max(1, int(block_rows)),
            )
    finally:
        pbar.finish()
        pbar.close()
    build_elapsed = max(0.0, time.monotonic() - build_t0)
    eff_m = int(eff_m_raw)
    log_success(
        logger,
        f"{str(desc)} (Effective SNPs: {eff_m}, n={int(n_use)}) ...Finished "
        f"[{format_elapsed(build_elapsed)}]",
        force_color=True,
    )
    return eff_m


def build_grm_tiled_to_npy_from_meta_payload(
    *,
    payload: dict[str, object],
    out_npy_path: str,
    sample_indices: np.ndarray | None,
    method: int,
    block_rows: int,
    sample_block: int,
    threads: int,
    stage_timing: bool,
    desc: str,
    logger,
) -> int:
    if _grm_bed_f32_tiled_from_meta_to_npy is None:
        raise RuntimeError(
            "Rust GRM tiled NPY kernel is unavailable. Rebuild JanusX extension to export "
            "`grm_bed_f32_tiled_from_meta_to_npy`."
        )
    eff_m_hint = int(payload["eff_m_hint"])
    pbar = ProgressAdapter(
        total=max(1, eff_m_hint),
        desc=str(desc),
        emit_done=False,
        force_animate=True,
    )
    build_t0 = time.monotonic()
    last_done = 0
    last_total = max(1, eff_m_hint)

    def _progress_cb(done: int, total: int) -> None:
        nonlocal last_done, last_total
        d = max(0, int(done))
        t = max(1, int(total))
        if t != last_total:
            pbar.set_total(t)
            last_total = t
        d = min(d, t)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d

    try:
        with _spgrm_timing_env(bool(stage_timing)):
            eff_m_raw, n_use = _grm_bed_f32_tiled_from_meta_to_npy(
                str(payload["source_prefix"]),
                str(out_npy_path),
                np.asarray(payload["row_source_indices"], dtype=np.int64),
                np.asarray(payload["row_flip"], dtype=np.bool_),
                np.asarray(payload["row_maf"], dtype=np.float32),
                int(payload["n_total_sites"]),
                sample_indices=(
                    None
                    if sample_indices is None
                    else np.ascontiguousarray(
                        np.asarray(sample_indices, dtype=np.int64).reshape(-1),
                        dtype=np.int64,
                    )
                ),
                method=int(method),
                block_rows=max(1, int(block_rows)),
                sample_block=max(1, int(sample_block)),
                threads=max(1, int(threads)),
                mmap_window_mb=int(payload["mmap_window_mb"]),
                progress_callback=_progress_cb,
                progress_every=max(1, int(block_rows)),
            )
    finally:
        pbar.finish()
        pbar.close()
    build_elapsed = max(0.0, time.monotonic() - build_t0)
    eff_m = int(eff_m_raw)
    log_success(
        logger,
        f"{str(desc)} (Effective SNPs: {eff_m}, n={int(n_use)}) ...Finished "
        f"[{format_elapsed(build_elapsed)}]",
        force_color=True,
    )
    return eff_m


def _grm_method_tag(method: int) -> str:
    return "cGRM" if int(method) == 1 else "sGRM"


def _dense_grm_auto_prefix(path: str) -> str:
    base = os.path.basename(str(path).rstrip("/\\"))
    low = base.lower()
    if low.endswith(".npy"):
        base = base[:-4]
    if base.startswith("~"):
        base = base[1:]
    return base


def _infer_dense_grm_method_tag(path: str, fallback_method: int) -> str:
    base = os.path.basename(str(path))
    if ".cGRM" in base or base.endswith("cGRM.npy"):
        return "cGRM"
    if ".sGRM" in base or base.endswith("sGRM.npy"):
        return "sGRM"
    return _grm_method_tag(fallback_method)


def _write_sparse_grm_meta(
    sparse_path: str,
    *,
    cutoff: float,
    source: str,
    method: Union[int, None],
    maf_threshold: Union[float, None],
    max_missing_rate: Union[float, None],
    het_threshold: Union[float, None],
    snps_only: bool,
    dense_grm_path: Union[str, None] = None,
    extra_meta: dict[str, object] | None = None,
) -> None:
    meta = {
        "abs_threshold": False,
        "cutoff": float(cutoff),
        "dense_grm_path": (
            os.path.normpath(str(dense_grm_path))
            if dense_grm_path is not None and str(dense_grm_path).strip() != ""
            else None
        ),
        "het_threshold": (
            None if het_threshold is None else float(het_threshold)
        ),
        "maf_threshold": (
            None if maf_threshold is None else float(maf_threshold)
        ),
        "max_missing_rate": (
            None if max_missing_rate is None else float(max_missing_rate)
        ),
        "method": None if method is None else int(method),
        "sample_hash": "all",
        "sample_n": None,
        "snps_only": bool(snps_only),
        "source": str(source),
    }
    if extra_meta:
        collisions = sorted(set(meta).intersection(extra_meta))
        if collisions:
            raise ValueError(
                "Sparse GRM metadata extension collides with reserved keys: "
                + ", ".join(collisions)
            )
        meta.update(dict(extra_meta))
    with open(f"{sparse_path}.meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=True, sort_keys=True)


def _resolve_kfile_grm_prefix(path: str) -> str:
    value = str(path).strip()
    if value.lower().endswith(".meta.json"):
        return value[: -len(".meta.json")]
    return value


def _remove_kfile_grm_outputs(paths: list[str]) -> None:
    for raw_path in paths:
        path = str(raw_path)
        for candidate in (path, f"{path}.id", f"{path}.meta.json"):
            try:
                if os.path.isfile(candidate):
                    os.remove(candidate)
            except OSError:
                pass


def _kfile_progress_adapter(total: int, desc: str):
    pbar = ProgressAdapter(
        total=max(1, int(total)),
        desc=str(desc),
        emit_done=False,
        force_animate=True,
    )
    state = {"done": 0, "total": max(1, int(total))}

    def callback(done: int, callback_total: int) -> None:
        new_total = max(1, int(callback_total))
        if new_total != state["total"]:
            pbar.set_total(new_total)
            state["total"] = new_total
        current = min(max(0, int(done)), new_total)
        if current > state["done"]:
            pbar.update(current - state["done"])
            state["done"] = current

    return pbar, callback


def _jhibd_auto_prefix(path: str) -> str:
    base = os.path.basename(str(path).rstrip("/\\"))
    if base.lower().endswith(".jhibd"):
        base = base[:-6]
    return base or "ibd"


def _resolve_ibd_block_cols(n_samples: int, memory_mb: float | None) -> int:
    default_cols = 4096
    if memory_mb is None:
        return default_cols
    budget_bytes = int(max(1.0, float(memory_mb)) * 1024.0 * 1024.0)
    col_bytes = max(1, int(n_samples)) * 4
    max_cols = max(64, budget_bytes // col_bytes)
    return int(min(default_cols, max_cols))


def _find_explicit_cli_flags(argv: list[str], flag_names: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for token in argv:
        raw = str(token)
        if raw == "--":
            break
        opt = raw.split("=", 1)[0]
        if opt in flag_names and opt not in found:
            found.append(opt)
    return found


def _stage_temp_path_beside(target_path: str, tag: str) -> str:
    parent = os.path.dirname(target_path) or "."
    base = os.path.basename(target_path)
    return os.path.join(parent, f".{base}.{tag}.{os.getpid()}.{uuid.uuid4().hex[:8]}")


def _cleanup_temp_files(paths: list[str]) -> None:
    for path in paths:
        try:
            if path and os.path.isfile(path):
                os.remove(path)
        except OSError:
            pass


def _backup_existing_file(final_path: str) -> str | None:
    if not os.path.exists(final_path):
        return None
    backup_path = _stage_temp_path_beside(final_path, "bak")
    try:
        os.link(final_path, backup_path)
    except OSError:
        try:
            shutil.copy2(final_path, backup_path)
        except Exception:
            _cleanup_temp_files([backup_path])
            raise
    return backup_path


def _commit_staged_files(pairs: list[tuple[str, str]]) -> None:
    """Publish multiple staged files and roll back already-replaced files on error."""
    committed: list[tuple[str, str | None]] = []
    backups_to_clean: list[str] = []
    try:
        for staged_path, final_path in pairs:
            backup_path = _backup_existing_file(final_path)
            if backup_path is not None:
                backups_to_clean.append(backup_path)
            os.replace(staged_path, final_path)
            committed.append((final_path, backup_path))
    except Exception as commit_err:
        preserved_backups: set[str] = set()
        rollback_errors: list[str] = []
        for final_path, backup_path in reversed(committed):
            try:
                if backup_path is not None and os.path.exists(backup_path):
                    os.replace(backup_path, final_path)
                elif os.path.isfile(final_path):
                    os.remove(final_path)
            except OSError as rb_err:
                if backup_path is not None and os.path.exists(backup_path):
                    preserved_backups.add(backup_path)
                    rollback_errors.append(
                        f"failed to restore {final_path} from backup {backup_path}: {rb_err}"
                    )
                else:
                    rollback_errors.append(
                        f"failed to remove partially published {final_path}: {rb_err}"
                    )
        _cleanup_temp_files([p for p in backups_to_clean if p not in preserved_backups])
        if rollback_errors:
            raise RuntimeError(
                f"Failed to publish GRM outputs ({commit_err}); "
                f"rollback incomplete: {'; '.join(rollback_errors)}"
            ) from commit_err
        raise
    _cleanup_temp_files(backups_to_clean)


def _build_grm_from_jhibd(
    *,
    ibd_path: str,
    outprefix: str,
    method: int,
    sparse_cutoff: float | None,
    txt: bool,
    block_cols: int,
    threads: int,
    stage_timing: bool,
    logger,
) -> tuple[str, np.ndarray, int, int | None]:
    """Build a physical-span-weighted dense or sparse ancestry GRM from `.jhibd`."""
    if _hgwas_inspect_jhibd is None:
        raise RuntimeError(
            "Native .jhibd inspection is unavailable. Rebuild/reinstall JanusX."
        )
    info = dict(_hgwas_inspect_jhibd(str(ibd_path)))
    sample_ids = np.asarray(info.get("sample_ids", []), dtype=str).reshape(-1)
    n_bins = int(info.get("n_bins", 0))
    if sample_ids.size <= 0:
        raise RuntimeError(".jhibd archive contains no target samples")
    if n_bins <= 0:
        raise RuntimeError(".jhibd archive contains no ancestry bins")
    if int(method) not in (1, 2):
        raise ValueError(f"GRM method must be 1 or 2, got {method}")

    method_tag = _grm_method_tag(int(method))
    output_base = f"{outprefix}.{method_tag}"
    created_temps: list[str] = []

    if sparse_cutoff is not None:
        if not np.isfinite(float(sparse_cutoff)):
            raise ValueError(f"Sparse GRM cutoff must be finite, got {sparse_cutoff}")
        if _grm_jhibd_f32 is None or _spgrm_dense_f32_to_jxgrm is None:
            raise RuntimeError(
                "Native .jhibd sparse GRM conversion is unavailable. Rebuild/reinstall JanusX."
            )
        if bool(txt):
            logger.warning("`--txt` is ignored for sparse GRM output; writing `.spgrm` CSC.")
        final_spgrm_path = f"{output_base}.spgrm"
        final_meta_path = f"{final_spgrm_path}.meta.json"
        final_id_path = f"{final_spgrm_path}.id"
        tmp_sparse_prefix = _stage_temp_path_beside(output_base, "stage")
        tmp_spgrm_path = f"{tmp_sparse_prefix}.spgrm"
        tmp_meta_path = f"{tmp_spgrm_path}.meta.json"
        tmp_id_path = f"{tmp_spgrm_path}.id"
        created_temps.extend([tmp_spgrm_path, tmp_meta_path, tmp_id_path])

        pbar, progress_cb = _kfile_progress_adapter(n_bins, "Sparse GRM (jhibd span-weighted)")
        started = time.monotonic()
        try:
            matrix, effective_bins, native_ids = _grm_jhibd_f32(
                str(ibd_path),
                method=int(method),
                block_cols=max(1, int(block_cols)),
                threads=max(1, int(threads)),
                stage_timing=bool(stage_timing),
                progress_callback=progress_cb,
            )
            native_ids = np.asarray(native_ids, dtype=str).reshape(-1)
            if native_ids.tolist() != sample_ids.tolist():
                raise RuntimeError(".jhibd GRM sample IDs do not match archive inspection")
            matrix_array = np.ascontiguousarray(np.asarray(matrix, dtype=np.float32))
            expected_shape = (int(sample_ids.size), int(sample_ids.size))
            if matrix_array.shape != expected_shape:
                raise RuntimeError(
                    f".jhibd dense GRM shape mismatch: got {matrix_array.shape}, "
                    f"expected {expected_shape}"
                )
            written_tmp_path, sparse_n, sparse_nnz = _spgrm_dense_f32_to_jxgrm(
                matrix_array,
                str(tmp_sparse_prefix),
                float(sparse_cutoff),
                False,
                None,
                1,
            )
            written_tmp_path = str(written_tmp_path)
            if written_tmp_path not in created_temps:
                created_temps.append(written_tmp_path)
            if int(sparse_n) != int(sample_ids.size):
                raise RuntimeError(
                    f"Sparse GRM sample count mismatch: sparse={int(sparse_n)}, "
                    f"expected={int(sample_ids.size)}"
                )
            _write_sparse_grm_meta(
                written_tmp_path,
                cutoff=float(sparse_cutoff),
                source="jhibd_span_weighted",
                method=int(method),
                maf_threshold=None,
                max_missing_rate=None,
                het_threshold=None,
                snps_only=False,
                extra_meta={
                    "source_path": str(ibd_path),
                    "weighting": "physical_span_bp",
                    "input_bins": int(n_bins),
                    "effective_bins": int(effective_bins),
                    "selected_samples": int(sample_ids.size),
                },
            )
            np.savetxt(tmp_id_path, sample_ids, fmt="%s")
            _commit_staged_files([
                (written_tmp_path, final_spgrm_path),
                (f"{written_tmp_path}.meta.json", final_meta_path),
                (tmp_id_path, final_id_path),
            ])
            log_success(
                logger,
                f"Sparse GRM (jhibd, weighting=physical_span_bp, Effective bins: {int(effective_bins)}, "
                f"NNZ: {int(sparse_nnz)}) ...Finished "
                f"[{format_elapsed(max(0.0, time.monotonic() - started))}]",
                force_color=True,
            )
            log_success(
                logger,
                f"Saved sparse GRM in CSC format (NNZ={int(sparse_nnz)}):\n"
                f"  {format_path_for_display(final_id_path)}\n"
                f"  {format_path_for_display(final_spgrm_path)}\n"
                f"  {format_path_for_display(final_meta_path)}",
            )
            return final_spgrm_path, sample_ids, int(effective_bins), int(sparse_nnz)
        except Exception:
            _cleanup_temp_files(created_temps)
            raise
        finally:
            pbar.finish()
            pbar.close()

    if _grm_jhibd_f32 is None or _grm_jhibd_f32_to_npy is None:
        raise RuntimeError(
            "Native .jhibd dense GRM is unavailable. Rebuild/reinstall JanusX."
        )
    matrix_path = f"{output_base}.txt" if bool(txt) else f"{output_base}.npy"
    id_path = f"{matrix_path}.id"
    tmp_matrix_path = _stage_temp_path_beside(matrix_path, "stage")
    tmp_id_path = _stage_temp_path_beside(id_path, "stage")
    created_temps.extend([tmp_matrix_path, tmp_id_path])

    pbar, progress_cb = _kfile_progress_adapter(n_bins, "GRM (jhibd span-weighted)")
    started = time.monotonic()
    try:
        if bool(txt):
            matrix, effective_bins, native_ids = _grm_jhibd_f32(
                str(ibd_path),
                method=int(method),
                block_cols=max(1, int(block_cols)),
                threads=max(1, int(threads)),
                stage_timing=bool(stage_timing),
                progress_callback=progress_cb,
            )
            native_ids = np.asarray(native_ids, dtype=str).reshape(-1)
            matrix_array = np.ascontiguousarray(np.asarray(matrix, dtype=np.float32))
            expected_shape = (int(sample_ids.size), int(sample_ids.size))
            if matrix_array.shape != expected_shape:
                raise RuntimeError(
                    f".jhibd dense GRM shape mismatch: got {matrix_array.shape}, "
                    f"expected {expected_shape}"
                )
            if native_ids.tolist() != sample_ids.tolist():
                raise RuntimeError(".jhibd dense GRM sample IDs do not match archive inspection")
            np.savetxt(tmp_matrix_path, matrix_array, fmt="%.6f")
        else:
            effective_bins, n_samples, native_ids = _grm_jhibd_f32_to_npy(
                str(ibd_path),
                tmp_matrix_path,
                method=int(method),
                block_cols=max(1, int(block_cols)),
                threads=max(1, int(threads)),
                stage_timing=bool(stage_timing),
                progress_callback=progress_cb,
            )
            native_ids = np.asarray(native_ids, dtype=str).reshape(-1)
            if int(n_samples) != int(sample_ids.size) or native_ids.tolist() != sample_ids.tolist():
                raise RuntimeError(".jhibd dense GRM sample IDs do not match archive inspection")
        np.savetxt(tmp_id_path, sample_ids, fmt="%s")
        _commit_staged_files([
            (tmp_matrix_path, matrix_path),
            (tmp_id_path, id_path),
        ])
    except Exception:
        _cleanup_temp_files(created_temps)
        raise
    finally:
        pbar.finish()
        pbar.close()
    log_success(
        logger,
        f"GRM (jhibd, weighting=physical_span_bp, Effective bins: {int(effective_bins)}) ...Finished "
        f"[{format_elapsed(max(0.0, time.monotonic() - started))}]",
        force_color=True,
    )
    fmt_label = "text" if bool(txt) else "NPY"
    log_success(
        logger,
        f"Saved GRM in {fmt_label} format (weighting=physical_span_bp):\n"
        f"  {format_path_for_display(id_path)}\n"
        f"  {format_path_for_display(matrix_path)}",
    )
    return str(matrix_path), sample_ids, int(effective_bins), None


def _build_grm_from_kfile(
    *,
    kfile: str,
    outprefix: str,
    method: int,
    maf_threshold: float,
    sparse_cutoff: float | None,
    txt: bool,
    block_rows: int,
    threads: int,
    stage_timing: bool,
    logger,
) -> tuple[str, np.ndarray, int, int | None]:
    """Build a dense or sparse GRM directly from a native JanusX kfile."""
    prefix = _resolve_kfile_grm_prefix(kfile)
    if _kfile_inspect is None:
        raise RuntimeError(
            "Native kfile inspection is unavailable. Rebuild/reinstall JanusX."
        )
    info = dict(_kfile_inspect(prefix))
    sample_ids = np.asarray(info.get("sample_ids", []), dtype=str).reshape(-1)
    n_kmers = int(info.get("n_kmers", 0))
    if sample_ids.size <= 0:
        raise RuntimeError("kfile contains no samples")
    if n_kmers <= 0:
        raise RuntimeError("kfile contains no k-mer rows")
    if int(method) not in (1, 2):
        raise ValueError(f"GRM method must be 1 or 2, got {method}")
    if not np.isfinite(float(maf_threshold)) or not (0.0 <= float(maf_threshold) <= 0.5):
        raise ValueError(
            f"GRM MAF threshold must be finite and within 0..=0.5, got {maf_threshold}"
        )

    method_tag = _grm_method_tag(int(method))
    output_base = f"{outprefix}.{method_tag}"
    output_paths = [
        output_base,
        f"{output_base}.spgrm",
        f"{output_base}.npy",
        f"{output_base}.txt",
    ]

    if sparse_cutoff is not None:
        if not np.isfinite(float(sparse_cutoff)):
            raise ValueError(f"Sparse GRM cutoff must be finite, got {sparse_cutoff}")
        if _spgrm_kfile_to_jxgrm is None:
            raise RuntimeError(
                "Native kfile sparse GRM is unavailable. Rebuild/reinstall JanusX."
            )
        pbar, progress_cb = _kfile_progress_adapter(n_kmers, "Sparse GRM (kfile)")
        started = time.monotonic()
        try:
            with _spgrm_timing_env(bool(stage_timing)):
                written_path, sparse_n, sparse_nnz, effective_kmers = _spgrm_kfile_to_jxgrm(
                    prefix,
                    out_prefix=output_base,
                    method=int(method),
                    threshold=float(sparse_cutoff),
                    maf_threshold=float(maf_threshold),
                    block_rows=max(1, int(block_rows)),
                    sample_block=0,
                    threads=max(1, int(threads)),
                    progress_callback=progress_cb,
                    progress_every=max(1, int(block_rows)),
                )
            written_path = str(written_path)
            if int(sparse_n) != int(sample_ids.size):
                raise RuntimeError(
                    f"Sparse GRM sample count mismatch: sparse={int(sparse_n)}, "
                    f"expected={int(sample_ids.size)}"
                )
            _write_sparse_grm_meta(
                written_path,
                cutoff=float(sparse_cutoff),
                source="kfile",
                method=int(method),
                maf_threshold=float(maf_threshold),
                max_missing_rate=None,
                het_threshold=None,
                snps_only=False,
                extra_meta={
                    "source_path": str(kfile),
                    "dosage_encoding": "0/2",
                    "input_kmers": int(n_kmers),
                    "effective_kmers": int(effective_kmers),
                    "selected_samples": int(sample_ids.size),
                },
            )
            np.savetxt(f"{written_path}.id", sample_ids, fmt="%s")
            log_success(
                logger,
                f"Sparse GRM (kfile, NNZ: {int(sparse_nnz)}) ...Finished "
                f"[{format_elapsed(max(0.0, time.monotonic() - started))}]",
                force_color=True,
            )
            return written_path, sample_ids, int(effective_kmers), int(sparse_nnz)
        except Exception:
            _remove_kfile_grm_outputs(output_paths)
            raise
        finally:
            pbar.finish()
            pbar.close()

    if _grm_kfile_f32 is None or _grm_kfile_f32_to_npy is None:
        raise RuntimeError(
            "Native kfile dense GRM is unavailable. Rebuild/reinstall JanusX."
        )
    pbar, progress_cb = _kfile_progress_adapter(n_kmers, "GRM (kfile)")
    started = time.monotonic()
    try:
        if bool(txt):
            matrix, effective_kmers, native_ids = _grm_kfile_f32(
                prefix,
                method=int(method),
                maf_threshold=float(maf_threshold),
                block_rows=max(1, int(block_rows)),
                threads=max(1, int(threads)),
                stage_timing=bool(stage_timing),
                progress_callback=progress_cb,
                progress_every=max(1, int(block_rows)),
            )
            matrix_path = f"{output_base}.txt"
            matrix_array = np.ascontiguousarray(np.asarray(matrix, dtype=np.float32))
            n_samples = int(matrix_array.shape[0]) if matrix_array.ndim == 2 else 0
            if matrix_array.shape != (n_samples, n_samples):
                raise RuntimeError(
                    f"kfile dense GRM shape mismatch: got {matrix_array.shape}, "
                    f"expected {(int(n_samples), int(n_samples))}"
                )
            np.savetxt(matrix_path, matrix_array, fmt="%.6f")
        else:
            matrix_path = f"{output_base}.npy"
            effective_kmers, n_samples, native_ids = _grm_kfile_f32_to_npy(
                prefix,
                matrix_path,
                method=int(method),
                maf_threshold=float(maf_threshold),
                block_rows=max(1, int(block_rows)),
                threads=max(1, int(threads)),
                stage_timing=bool(stage_timing),
                progress_callback=progress_cb,
                progress_every=max(1, int(block_rows)),
            )
    except Exception:
        _remove_kfile_grm_outputs(output_paths)
        raise
    finally:
        pbar.finish()
        pbar.close()
    native_ids = np.asarray(native_ids, dtype=str).reshape(-1)
    if int(n_samples) != int(sample_ids.size) or native_ids.tolist() != sample_ids.tolist():
        _remove_kfile_grm_outputs(output_paths)
        raise RuntimeError("kfile dense GRM sample IDs do not match kfile inspection")
    np.savetxt(f"{matrix_path}.id", sample_ids, fmt="%s")
    log_success(
        logger,
        f"GRM (kfile, Effective k-mers: {int(effective_kmers)}) ...Finished "
        f"[{format_elapsed(max(0.0, time.monotonic() - started))}]",
        force_color=True,
    )
    return str(matrix_path), sample_ids, int(effective_kmers), None


def _select_cli_grm_backend() -> tuple[str, str]:
    if _grm_stream_bed_f32 is not None:
        return ("memmap-bed", "full-sample GRM build")
    if _grm_packed_bed_f32 is not None:
        return ("packed-bed", "memmap GRM kernel unavailable")
    raise RuntimeError(
        "No Rust BED GRM kernel is available. Rebuild JanusX extension to export "
        "`grm_stream_bed_f32` or `grm_packed_bed_f32`."
    )


def build_grm_streaming(
    genofile: str,
    n_samples: int,
    n_snps: int,
    method: int,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    block_rows: int,
    mmap_window_mb: Union[int , None],
    threads: int,
    memory_mb: Union[float, None],
    stage_timing: bool,
    logger,
) -> tuple[np.ndarray, int]:
    """
    Build the GRM in memmap mode using Rust single-entry BED kernel.

    Parameters
    ----------
    genofile : str
        Path or prefix to the genotype file (VCF or PLINK bfile).
    n_samples : int
        Number of samples.
    n_snps : int
        Total SNP count reported by inspect_genotype_file.
    method : int
        GRM method:
          - 1: centered GRM
          - 2: standardized/weighted GRM
    maf_threshold : float
        MAF filter threshold passed to the Rust reader.
    max_missing_rate : float
        Missing-rate filter threshold passed to the Rust reader.
    block_rows : int
        Number of SNP rows per decode block.
    logger : logging.Logger
        Logger for progress messages.

    Returns
    -------
    grm : np.ndarray
        GRM matrix of shape (n_samples, n_samples).
    eff_m : int
        Effective number of SNPs after filtering.
    """
    if _grm_stream_bed_f32 is None:
        raise RuntimeError(
            "Rust memmap GRM kernel is unavailable. Rebuild JanusX extension to export "
            "`grm_stream_bed_f32`."
        )
    pbar = ProgressAdapter(
        total=n_snps,
        desc="GRM (rust-memmap)",
        emit_done=False,
        force_animate=True,
    )
    stream_t0 = time.monotonic()
    last_done = 0

    def _progress_cb(done: int, _total: int) -> None:
        nonlocal last_done
        d = int(done)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d
    prev_stage_timing = os.environ.get("JX_GRM_STREAM_STAGE_TIMING")
    stage_timing_set = False
    if bool(stage_timing):
        os.environ["JX_GRM_STREAM_STAGE_TIMING"] = "1"
        stage_timing_set = True

    try:
        try:
            with _bed_block_target_env(memory_mb):
                grm_raw, eff_m, stream_n = _grm_stream_bed_f32(
                    str(genofile),
                    method=int(method),
                    maf_threshold=float(maf_threshold),
                    max_missing_rate=float(max_missing_rate),
                    het_threshold=float(het_threshold),
                    snps_only=bool(snps_only),
                    block_cols=max(1, int(block_rows)),
                    threads=max(1, int(threads)),
                    progress_callback=_progress_cb,
                    progress_every=max(1, int(block_rows)),
                    mmap_window_mb=(int(mmap_window_mb) if mmap_window_mb is not None else None),
                )
        finally:
            if stage_timing_set:
                if prev_stage_timing is None:
                    os.environ.pop("JX_GRM_STREAM_STAGE_TIMING", None)
                else:
                    os.environ["JX_GRM_STREAM_STAGE_TIMING"] = prev_stage_timing
    finally:
        pbar.finish()
        pbar.close()
    stream_elapsed = max(0.0, time.monotonic() - stream_t0)
    if int(stream_n) != int(n_samples):
        raise RuntimeError(
            f"Memmap sample count mismatch: memmap={int(stream_n)}, expected={int(n_samples)}"
        )
    grm = np.ascontiguousarray(np.asarray(grm_raw, dtype=np.float32))
    eff_m = int(eff_m)

    log_success(
        logger,
        f"GRM (Effective SNPs: {eff_m}, rust-memmap kernel) ...Finished [{format_elapsed(stream_elapsed)}]",
        force_color=True,
    )
    return grm, eff_m


def build_grm_streaming_to_npy(
    genofile: str,
    out_npy_path: str,
    n_samples: int,
    n_snps: int,
    method: int,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    block_rows: int,
    mmap_window_mb: Union[int, None],
    threads: int,
    memory_mb: Union[float, None],
    stage_timing: bool,
    logger,
) -> int:
    """
    Build the GRM in memmap mode and stream the final dense matrix directly to NPY.

    This avoids materializing the full GRM again in Python just to write the file.
    """
    if _grm_stream_bed_f32_to_npy is None:
        raise RuntimeError(
            "Rust memmap GRM->NPY kernel is unavailable. Rebuild JanusX extension to export "
            "`grm_stream_bed_f32_to_npy`."
        )

    pbar = ProgressAdapter(
        total=n_snps,
        desc="GRM (rust-memmap)",
        emit_done=False,
        force_animate=True,
    )
    stream_t0 = time.monotonic()
    last_done = 0

    def _progress_cb(done: int, _total: int) -> None:
        nonlocal last_done
        d = int(done)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d
    prev_stage_timing = os.environ.get("JX_GRM_STREAM_STAGE_TIMING")
    stage_timing_set = False
    if bool(stage_timing):
        os.environ["JX_GRM_STREAM_STAGE_TIMING"] = "1"
        stage_timing_set = True

    try:
        try:
            with _bed_block_target_env(memory_mb):
                eff_m, stream_n = _grm_stream_bed_f32_to_npy(
                    str(genofile),
                    str(out_npy_path),
                    method=int(method),
                    maf_threshold=float(maf_threshold),
                    max_missing_rate=float(max_missing_rate),
                    het_threshold=float(het_threshold),
                    snps_only=bool(snps_only),
                    block_cols=max(1, int(block_rows)),
                    threads=max(1, int(threads)),
                    progress_callback=_progress_cb,
                    progress_every=max(1, int(block_rows)),
                    mmap_window_mb=(int(mmap_window_mb) if mmap_window_mb is not None else None),
                )
        finally:
            if stage_timing_set:
                if prev_stage_timing is None:
                    os.environ.pop("JX_GRM_STREAM_STAGE_TIMING", None)
                else:
                    os.environ["JX_GRM_STREAM_STAGE_TIMING"] = prev_stage_timing
    finally:
        pbar.finish()
        pbar.close()
    stream_elapsed = max(0.0, time.monotonic() - stream_t0)
    if int(stream_n) != int(n_samples):
        raise RuntimeError(
            f"Memmap sample count mismatch: memmap={int(stream_n)}, expected={int(n_samples)}"
        )
    eff_m = int(eff_m)

    log_success(
        logger,
        f"GRM (Effective SNPs: {eff_m}, rust-memmap kernel -> npy) ...Finished [{format_elapsed(stream_elapsed)}]",
        force_color=True,
    )
    return eff_m


def build_grm_streaming_from_meta(
    genofile: str,
    n_samples: int,
    method: int,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    block_rows: int,
    mmap_window_mb: Union[int, None],
    threads: int,
    logger,
) -> tuple[np.ndarray, int]:
    if int(method) not in (1, 2):
        raise RuntimeError(
            "GRM meta-stream ndarray route currently supports methods 1 and 2 only."
        )
    if _grm_bed_f64_from_meta is None:
        raise RuntimeError(
            "Rust GRM meta kernel is unavailable. Rebuild JanusX extension to export "
            "`grm_bed_f64_from_meta`."
        )
    packed_meta_ctx = _prepare_grm_stats_meta_ctx(
        genofile=str(genofile),
        n_samples=int(n_samples),
        maf_threshold=float(maf_threshold),
        max_missing_rate=float(max_missing_rate),
        het_threshold=float(het_threshold),
        snps_only=bool(snps_only),
        mmap_window_mb=mmap_window_mb,
        threads=int(threads),
    )
    (
        source_prefix,
        row_source_indices,
        row_flip,
        row_maf,
        mmap_window_mb_resolved,
    ) = _grm_stream_meta_payload(
        packed_meta_ctx,
        block_rows=int(block_rows),
        mmap_window_mb=mmap_window_mb,
    )
    eff_m_hint = int(row_source_indices.shape[0])
    pbar = ProgressAdapter(
        total=max(1, eff_m_hint),
        desc="GRM (rust-meta)",
        emit_done=False,
        force_animate=True,
    )
    stream_t0 = time.monotonic()
    last_done = 0
    last_total = max(1, eff_m_hint)

    def _progress_cb(done: int, total: int) -> None:
        nonlocal last_done, last_total
        d = max(0, int(done))
        t = max(1, int(total))
        if t != last_total:
            pbar.set_total(t)
            last_total = t
        d = min(d, t)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d
    try:
        grm_raw = _grm_bed_f64_from_meta(
            str(source_prefix),
            row_source_indices,
            row_flip,
            row_maf,
            sample_indices=None,
            method=int(method),
            block_cols=max(1, int(block_rows)),
            threads=max(1, int(threads)),
            progress_callback=_progress_cb,
            progress_every=max(1, int(block_rows)),
            mmap_window_mb=int(mmap_window_mb_resolved),
        )
    finally:
        pbar.finish()
        pbar.close()
    stream_elapsed = max(0.0, time.monotonic() - stream_t0)
    grm = np.ascontiguousarray(np.asarray(grm_raw, dtype=np.float32))
    log_success(
        logger,
        f"GRM (Effective SNPs: {eff_m_hint}, rust-meta kernel) ...Finished "
        f"[{format_elapsed(stream_elapsed)}]",
        force_color=True,
    )
    return grm, eff_m_hint


def build_grm_streaming_from_meta_to_npy(
    genofile: str,
    out_npy_path: str,
    n_samples: int,
    method: int,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    block_rows: int,
    mmap_window_mb: Union[int, None],
    threads: int,
    logger,
) -> int:
    if int(method) not in (1, 2):
        raise RuntimeError(
            "GRM meta-stream NPY route currently supports methods 1 and 2 only."
        )
    if _gblup_grm_from_meta_to_npy is None:
        raise RuntimeError(
            "Rust GRM meta->NPY kernel is unavailable. Rebuild JanusX extension to export "
            "`gblup_grm_from_meta_to_npy`."
        )
    packed_meta_ctx = _prepare_grm_stats_meta_ctx(
        genofile=str(genofile),
        n_samples=int(n_samples),
        maf_threshold=float(maf_threshold),
        max_missing_rate=float(max_missing_rate),
        het_threshold=float(het_threshold),
        snps_only=bool(snps_only),
        mmap_window_mb=mmap_window_mb,
        threads=int(threads),
    )
    (
        source_prefix,
        row_source_indices,
        row_flip,
        row_maf,
        mmap_window_mb_resolved,
    ) = _grm_stream_meta_payload(
        packed_meta_ctx,
        block_rows=int(block_rows),
        mmap_window_mb=mmap_window_mb,
    )
    eff_m_hint = int(row_source_indices.shape[0])
    pbar = ProgressAdapter(
        total=max(1, eff_m_hint),
        desc="GRM (rust-meta)",
        emit_done=False,
        force_animate=True,
    )
    stream_t0 = time.monotonic()
    last_done = 0
    last_total = max(1, eff_m_hint)

    def _progress_cb(done: int, total: int) -> None:
        nonlocal last_done, last_total
        d = max(0, int(done))
        t = max(1, int(total))
        if t != last_total:
            pbar.set_total(t)
            last_total = t
        d = min(d, t)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d
    try:
        eff_m_raw, meta_n = _gblup_grm_from_meta_to_npy(
            str(source_prefix),
            str(out_npy_path),
            row_source_indices,
            row_flip,
            row_maf,
            sample_indices=None,
            method=int(method),
            block_rows=max(1, int(block_rows)),
            threads=max(1, int(threads)),
            progress_callback=_progress_cb,
            progress_every=max(1, int(block_rows)),
            mmap_window_mb=int(mmap_window_mb_resolved),
        )
    finally:
        pbar.finish()
        pbar.close()
    stream_elapsed = max(0.0, time.monotonic() - stream_t0)
    if int(meta_n) != int(n_samples):
        raise RuntimeError(
            f"Meta GRM sample count mismatch: meta={int(meta_n)}, expected={int(n_samples)}"
        )
    eff_m = int(eff_m_raw)
    log_success(
        logger,
        f"GRM (Effective SNPs: {eff_m}, rust-meta kernel -> npy) ...Finished "
        f"[{format_elapsed(stream_elapsed)}]",
        force_color=True,
    )
    return eff_m


def build_grm_packed_bed(
    genofile: str,
    n_samples: int,
    n_snps: int,
    method: int,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    block_rows: int,
    threads: int,
    memory_mb: Union[float, None],
    stage_timing: bool,
    logger,
) -> tuple[np.ndarray, int]:
    if _grm_packed_bed_f32 is None:
        raise RuntimeError(
            "Packed BED GRM kernel is unavailable. Rebuild JanusX extension to export "
            "`grm_packed_bed_f32`."
        )

    pbar = ProgressAdapter(
        total=n_snps,
        desc="GRM (packed-bed)",
        emit_done=False,
        force_animate=True,
    )
    stream_t0 = time.monotonic()
    last_done = 0

    def _progress_cb(done: int, _total: int) -> None:
        nonlocal last_done
        d = int(done)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d
    prev_stage_timing = os.environ.get("JX_GRM_PACKED_STAGE_TIMING")
    stage_timing_set = False
    if bool(stage_timing):
        os.environ["JX_GRM_PACKED_STAGE_TIMING"] = "1"
        stage_timing_set = True

    try:
        try:
            with _bed_block_target_env(memory_mb):
                grm_raw, eff_m, packed_n = _grm_packed_bed_f32(
                    str(genofile),
                    method=int(method),
                    maf_threshold=float(maf_threshold),
                    max_missing_rate=float(max_missing_rate),
                    het_threshold=float(het_threshold),
                    snps_only=bool(snps_only),
                    block_cols=max(1, int(block_rows)),
                    threads=max(1, int(threads)),
                    progress_callback=_progress_cb,
                    progress_every=max(1, int(block_rows)),
                )
            if int(packed_n) != int(n_samples):
                raise RuntimeError(
                    f"Packed sample count mismatch: packed={int(packed_n)}, expected={int(n_samples)}"
                )
            grm = np.ascontiguousarray(np.asarray(grm_raw, dtype=np.float32))
            eff_m = int(eff_m)
        finally:
            if stage_timing_set:
                if prev_stage_timing is None:
                    os.environ.pop("JX_GRM_PACKED_STAGE_TIMING", None)
                else:
                    os.environ["JX_GRM_PACKED_STAGE_TIMING"] = prev_stage_timing
    finally:
        pbar.finish()
        pbar.close()

    stream_elapsed = max(0.0, time.monotonic() - stream_t0)
    log_success(
        logger,
        f"GRM (Effective SNPs: {eff_m}) ...Finished "
        f"[{format_elapsed(stream_elapsed)}]",
        force_color=True,
    )
    return grm, eff_m


def build_sparse_grm_packed_bed(
    genofile: str,
    out_prefix: str,
    n_samples: int,
    n_snps: int,
    method: int,
    kinship_cutoff: float,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    chunk_size: int,
    mmap_window_mb: Union[int, None],
    threads: int,
    block_target_mb: Union[float, None],
    stage_timing: bool,
    verbose: bool,
    logger,
) -> tuple[str, int, int]:
    if _spgrm_bed_to_jxgrm is None:
        raise RuntimeError(
            "Sparse GRM BED kernel is unavailable. Rebuild JanusX extension to export "
            "`spgrm_bed_to_jxgrm`."
        )
    _log_verbose_or_file_only(
        logger,
        verbose=bool(verbose),
        msg=(
            "Sparse GRM route selected stream-bed: "
            f"n={n_samples}, m={n_snps}, sample-blocked sparse CSC writer."
        ),
    )
    _log_verbose_or_file_only(
        logger,
        verbose=bool(verbose),
        msg=(
            "Sparse GRM decode budget: target_mem_gb=%s, mmap_window_mb=%s, "
            "row/sample blocks resolved in Rust."
        ),
        args=(
            _format_memory_budget_gb(
                None if block_target_mb is None else (float(block_target_mb) / 1024.0)
            ),
            ("auto" if mmap_window_mb is None else int(mmap_window_mb)),
        ),
    )
    pbar = ProgressAdapter(
        total=1,
        desc="Sparse GRM (stream-bed)",
        emit_done=False,
        force_animate=True,
    )
    build_t0 = time.monotonic()
    last_done = 0
    last_total = 1

    def _progress_cb(done: int, total: int) -> None:
        nonlocal last_done, last_total
        d = max(0, int(done))
        t = max(1, int(total))
        if t != last_total:
            pbar.set_total(t)
            last_total = t
        d = min(d, t)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d
    try:
        with _bed_block_target_env(block_target_mb):
            with _spgrm_memory_budget_env(block_target_mb):
                sparse_path, sparse_n, sparse_nnz = _spgrm_bed_to_jxgrm(
                    str(genofile),
                    out_prefix=str(out_prefix),
                    method=int(method),
                    threshold=float(kinship_cutoff),
                    maf_threshold=float(maf_threshold),
                    max_missing_rate=float(max_missing_rate),
                    het_threshold=float(het_threshold),
                    snps_only=bool(snps_only),
                    block_rows=0,
                    sample_block=0,
                    threads=max(1, int(threads)),
                    mmap_window_mb=(int(mmap_window_mb) if mmap_window_mb is not None else None),
                    progress_callback=_progress_cb,
                    progress_every=1,
                )
    finally:
        pbar.finish()
        pbar.close()

    build_elapsed = max(0.0, time.monotonic() - build_t0)
    if int(sparse_n) != int(n_samples):
        raise RuntimeError(
            f"Sparse GRM sample count mismatch: sparse={int(sparse_n)}, expected={int(n_samples)}"
        )
    log_success(
        logger,
        f"Sparse GRM (NNZ: {int(sparse_nnz)}) ...Finished "
        f"[{format_elapsed(build_elapsed)}]",
        force_color=True,
    )
    return str(sparse_path), int(sparse_n), int(sparse_nnz)


def _sparse_fused_dense_estimate_bytes(n_samples: int) -> int:
    """Conservative peak estimate for fused dense accumulation + CSC conversion."""
    n = max(0, int(n_samples))
    return n * n * 4 * 4


def _sparse_fused_stream_eligible(
    *,
    n_samples: int,
    method: int,
    het_threshold: float,
    snps_only: bool,
    block_target_mb: Union[float, None],
) -> bool:
    forced_two_stage = any(
        os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
        for name in ("JX_GRM_STREAM_TWO_STAGE", "JX_GRM_STREAM_PRESTAT_CORE")
    )
    if (
        method not in (1, 2)
        or bool(snps_only)
        or (0.0 < float(het_threshold) < 1.0)
        or forced_two_stage
        or block_target_mb is None
        or _grm_stream_bed_f32 is None
        or _spgrm_dense_f32_to_jxgrm is None
    ):
        return False
    dense_peak_bytes = _sparse_fused_dense_estimate_bytes(n_samples)
    decode_budget_bytes = max(0.0, float(block_target_mb)) * 1024.0 * 1024.0
    # The fused stream holds an n x n accumulator/result while scanning BED.
    # Bound that extra dense state against both a fixed cap and the user's
    # decode-memory budget; larger cohorts keep the sample-blocked sparse path.
    dense_limit_bytes = min(128 * 1024 * 1024, decode_budget_bytes * 0.5)
    return dense_peak_bytes > 0 and dense_peak_bytes <= dense_limit_bytes


def build_sparse_grm_fused_stream_bed(
    genofile: str,
    out_prefix: str,
    n_samples: int,
    n_snps: int,
    method: int,
    kinship_cutoff: float,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    chunk_size: int,
    mmap_window_mb: Union[int, None],
    threads: int,
    block_target_mb: Union[float, None],
    stage_timing: bool,
    verbose: bool,
    logger,
) -> tuple[str, int, int]:
    if _grm_stream_bed_f32 is None:
        raise RuntimeError("Fused BED GRM kernel is unavailable.")
    if _spgrm_dense_f32_to_jxgrm is None:
        raise RuntimeError("Sparse GRM dense-to-CSC writer is unavailable.")

    _log_verbose_or_file_only(
        logger,
        verbose=bool(verbose),
        msg=(
            "Sparse GRM route selected fused-bed-stream: single-pass BED QC + "
            "dense accumulation + CSC output; estimated dense working set=%s."
        ),
        args=(
            _format_memory_budget_gb(
                _sparse_fused_dense_estimate_bytes(n_samples) / (1024.0 * 1024.0 * 1024.0)
            ),
        ),
    )
    scan_t0 = time.monotonic()
    dense, eff_m = build_grm_streaming(
        genofile=str(genofile),
        n_samples=int(n_samples),
        n_snps=int(n_snps),
        method=int(method),
        maf_threshold=float(maf_threshold),
        max_missing_rate=float(max_missing_rate),
        het_threshold=float(het_threshold),
        snps_only=bool(snps_only),
        block_rows=max(1, int(chunk_size)),
        mmap_window_mb=mmap_window_mb,
        threads=max(1, int(threads)),
        memory_mb=block_target_mb,
        stage_timing=bool(stage_timing),
        logger=logger,
    )
    if dense.shape != (int(n_samples), int(n_samples)):
        raise RuntimeError(
            f"Fused dense GRM has unexpected shape {dense.shape}; "
            f"expected ({int(n_samples)}, {int(n_samples)})"
        )

    write_pbar = ProgressAdapter(
        total=max(1, int(n_samples)),
        desc="Sparse GRM (CSC write)",
        emit_done=False,
        force_animate=True,
    )
    last_write_done = 0

    def _write_progress_cb(done: int, _total: int) -> None:
        nonlocal last_write_done
        d = max(0, min(int(done), max(1, int(n_samples))))
        if d > last_write_done:
            write_pbar.update(d - last_write_done)
            last_write_done = d

    try:
        sparse_path, sparse_n, sparse_nnz = _spgrm_dense_f32_to_jxgrm(
            dense,
            str(out_prefix),
            float(kinship_cutoff),
            False,
            _write_progress_cb,
            1,
        )
    finally:
        write_pbar.finish()
        write_pbar.close()

    if int(sparse_n) != int(n_samples):
        raise RuntimeError(
            f"Fused sparse GRM writer sample count mismatch: got {int(sparse_n)}, "
            f"expected {int(n_samples)}"
        )
    elapsed = max(0.0, time.monotonic() - scan_t0)
    log_success(
        logger,
        f"Sparse GRM fused scan (Effective SNPs: {int(eff_m)}, NNZ: {int(sparse_nnz)}) "
        f"...Finished [{format_elapsed(elapsed)}]",
        force_color=True,
    )
    return str(sparse_path), int(sparse_n), int(sparse_nnz)


def build_sparse_grm_from_meta(
    genofile: str,
    out_prefix: str,
    n_samples: int,
    method: int,
    kinship_cutoff: float,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    chunk_size: int,
    mmap_window_mb: Union[int, None],
    threads: int,
    block_target_mb: Union[float, None],
    verbose: bool,
    logger,
) -> tuple[str, int, int]:
    if _spgrm_bed_to_jxgrm_from_meta is None:
        raise RuntimeError(
            "Sparse GRM meta kernel is unavailable. Rebuild JanusX extension to export "
            "`spgrm_bed_to_jxgrm_from_meta`."
        )
    packed_meta_ctx = _prepare_grm_stats_meta_ctx(
        genofile=str(genofile),
        n_samples=int(n_samples),
        maf_threshold=float(maf_threshold),
        max_missing_rate=float(max_missing_rate),
        het_threshold=float(het_threshold),
        snps_only=bool(snps_only),
        mmap_window_mb=mmap_window_mb,
        threads=int(threads),
    )
    (
        source_prefix,
        row_source_indices,
        row_flip,
        row_maf,
        mmap_window_mb_resolved,
    ) = _grm_stream_meta_payload(
        packed_meta_ctx,
        block_rows=int(chunk_size),
        mmap_window_mb=mmap_window_mb,
    )
    n_total_sites = int(packed_meta_ctx.get("n_total_sites", 0) or 0)
    if n_total_sites <= 0:
        raise RuntimeError("Sparse GRM meta route resolved invalid n_total_sites.")

    _log_verbose_or_file_only(
        logger,
        verbose=bool(verbose),
        msg=(
            "Sparse GRM route selected meta-stream: "
            f"n={n_samples}, m={int(row_source_indices.shape[0])}, in-memory row statistics + prepared BED decode."
        ),
    )
    _log_verbose_or_file_only(
        logger,
        verbose=bool(verbose),
        msg=(
            "Sparse GRM decode budget: target_mem_gb=%s, mmap_window_mb=%s, "
            "row/sample blocks resolved in Rust."
        ),
        args=(
            _format_memory_budget_gb(
                None if block_target_mb is None else (float(block_target_mb) / 1024.0)
            ),
            int(mmap_window_mb_resolved),
        ),
    )
    pbar = ProgressAdapter(
        total=max(1, int(row_source_indices.shape[0])),
        desc="Sparse GRM (meta-stream)",
        emit_done=False,
        force_animate=True,
    )
    build_t0 = time.monotonic()
    last_done = 0
    last_total = max(1, int(row_source_indices.shape[0]))

    def _progress_cb(done: int, total: int) -> None:
        nonlocal last_done, last_total
        d = max(0, int(done))
        t = max(1, int(total))
        if t != last_total:
            pbar.set_total(t)
            last_total = t
        d = min(d, t)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d
    try:
        with _bed_block_target_env(block_target_mb):
            with _spgrm_memory_budget_env(block_target_mb):
                sparse_path, sparse_n, sparse_nnz = _spgrm_bed_to_jxgrm_from_meta(
                    str(source_prefix),
                    row_source_indices,
                    row_flip,
                    row_maf,
                    int(n_total_sites),
                    out_prefix=str(out_prefix),
                    sample_indices=None,
                    method=int(method),
                    threshold=float(kinship_cutoff),
                    abs_threshold=False,
                    block_rows=max(1, int(chunk_size)),
                    sample_block=0,
                    threads=max(1, int(threads)),
                    mmap_window_mb=int(mmap_window_mb_resolved),
                    progress_callback=_progress_cb,
                    progress_every=max(1, int(chunk_size)),
                )
    finally:
        pbar.finish()
        pbar.close()

    build_elapsed = max(0.0, time.monotonic() - build_t0)
    if int(sparse_n) != int(n_samples):
        raise RuntimeError(
            f"Sparse GRM sample count mismatch: sparse={int(sparse_n)}, expected={int(n_samples)}"
        )
    log_success(
        logger,
        f"Sparse GRM (NNZ: {int(sparse_nnz)}, rust-meta kernel) ...Finished "
        f"[{format_elapsed(build_elapsed)}]",
        force_color=True,
    )
    return str(sparse_path), int(sparse_n), int(sparse_nnz)


def build_sparse_grm_dense_npy(
    dense_grm_path: str,
    out_prefix: str,
    n_samples: int,
    kinship_cutoff: float,
    logger,
) -> tuple[str, int, int]:
    if _spgrm_dense_npy_to_jxgrm is None:
        raise RuntimeError(
            "Sparse GRM dense-NPY kernel is unavailable. Rebuild JanusX extension to export "
            "`spgrm_dense_npy_to_jxgrm`."
        )
    logger.info(
        "Sparse GRM route selected dense-grm-npy: "
        f"n={n_samples}, threshold-only extraction from precomputed dense GRM."
    )
    pbar = ProgressAdapter(
        total=1,
        desc="Sparse GRM (dense-grm-npy)",
        emit_done=False,
        force_animate=True,
    )
    build_t0 = time.monotonic()
    last_done = 0
    last_total = 1

    def _progress_cb(done: int, total: int) -> None:
        nonlocal last_done, last_total
        d = max(0, int(done))
        t = max(1, int(total))
        if t != last_total:
            pbar.set_total(t)
            last_total = t
        d = min(d, t)
        if d > last_done:
            pbar.update(d - last_done)
            last_done = d
    try:
        sparse_path, sparse_n, sparse_nnz = _spgrm_dense_npy_to_jxgrm(
            str(dense_grm_path),
            out_prefix=str(out_prefix),
            threshold=float(kinship_cutoff),
            abs_threshold=False,
            progress_callback=_progress_cb,
            progress_every=1,
        )
    finally:
        pbar.finish()
        pbar.close()

    build_elapsed = max(0.0, time.monotonic() - build_t0)
    if int(sparse_n) != int(n_samples):
        raise RuntimeError(
            f"Sparse GRM sample count mismatch: sparse={int(sparse_n)}, expected={int(n_samples)}"
        )
    log_success(
        logger,
        f"Sparse GRM (NNZ: {int(sparse_nnz)}) ...Finished "
        f"[{format_elapsed(build_elapsed)}]",
        force_color=True,
    )
    return str(sparse_path), int(sparse_n), int(sparse_nnz)


def main(log: bool = True):
    t_start = time.time()

    parser = CliArgumentParser(
        prog="jx grm",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog([
            "jx grm -vcf geno.vcf.gz -o outdir/demo",
            "jx grm -hmp geno.hmp.gz -o outdir/demo",
            "jx grm -bfile geno_prefix -m 1",
            "jx grm -bfile geno_prefix -m 1 --txt",
        ]),
    )
    parser.set_defaults(snps_only=False)

    # ------------------------------------------------------------------
    # Required arguments
    # ------------------------------------------------------------------
    required_group = parser.add_argument_group("Required Arguments")
    geno_group = required_group.add_mutually_exclusive_group(required=True)
    add_common_genotype_source_args(geno_group, include_file=True, help_profile="default")
    geno_group.add_argument(
        "-k", "--dense-grm", type=str, dest="dense_grm",
        help=(
            "Input precomputed dense GRM in `.npy` format. "
            "Requires sibling `<grm>.id` and must be used with `-sparse` to emit `.spgrm`."
        ),
    )
    geno_group.add_argument(
        "-kfile", "--kfile", type=str,
        help="Input JanusX kfile prefix (.meta.json/.bkmer/.bsite/.idv).",
    )
    geno_group.add_argument(
        "-ibd", "--ibd", type=str,
        help="Input JanusX multi-parent ancestry `.jhibd` archive (physical-span-weighted GRM).",
    )

    # ------------------------------------------------------------------
    # Optional arguments
    # ------------------------------------------------------------------
    optional_group = parser.add_argument_group("Optional Arguments")
    add_common_thread_arg(optional_group, default_threads=detect_effective_threads())
    add_common_out_arg(optional_group, default=".", help_profile="current_dir")
    add_common_prefix_arg(optional_group, default=None, help_profile="inferred_input_filename")
    optional_group.add_argument(
        "-m", "--method", type=int, default=1,
        help=(
            "GRM calculation method: 1=centered (default), "
            "2=standardized/weighted (default: %(default)s)."
        ),
    )
    optional_group.add_argument(
        "-sparse", "--sparse", nargs="?", const=0.05, default=None, type=float,
        help=(
            "Build sparse GRM in CSC `.spgrm` format and keep only off-diagonal "
            "kinship entries >= cutoff. Negative cutoff disables off-diagonal "
            "thresholding and keeps all entries (default cutoff when flag is present: %(const)s)."
        ),
    )
    add_common_variant_filter_args(
        optional_group,
        help_profile="default",
        include_maf=True,
        include_geno=True,
        include_het=True,
        maf_default=0.02,
        geno_default=0.05,
        het_default=1.0,
    )
    add_common_memory_arg(
        optional_group,
        default=None,
        help_text=(
            "Working memory budget in GB for BED GRM kernels. "
            "When omitted, GRM chooses a route-aware default from loaded sample counts; "
            "explicit -mem keeps the requested fixed budget."
        ),
        dest="memory",
        include_hidden_legacy_single_dash_alias=True,
    )
    optional_group.add_argument(
        "-v", "--verbose", action="store_true", default=False,
        help="Show advanced backend and thread diagnostics.",
    )
    optional_group.add_argument(
        "--stage-timing", action="store_true", default=False,
        help=(
            "Print stage timing breakdown (decode/GEMM/other) from the selected "
            "Rust BED GRM backend."
        ),
    )
    optional_group.add_argument(
        "-txt", "--txt", action="store_true", default=False,
        help="Write dense GRM as plain text instead of the default NPY output.",
    )
    optional_group.add_argument(
        "-part", "--part", nargs="+", default=None,
        help=(
            "Experimental dense lower-triangle partitioning. "
            "Use `-part N IDX` to build only part IDX of N GCTA-like work-balanced parts, "
            "or `-part N` to build all N parts sequentially and materialize the final `.npy`."
        ),
    )
    optional_group.add_argument(
        "-part-group", "--part-group", nargs=2, default=None,
        help=(
            "Experimental dense lower-triangle group strip build. "
            "Input file must contain two whitespace-delimited columns: sample_id and group_id. "
            "Groups are sorted by descending size and `IDX` selects the 1-based strip to build."
        ),
    )

    args = parser.parse_args()
    if getattr(args, "ibd", None):
        bad_filter_flags = _find_explicit_cli_flags(
            sys.argv[1:],
            ("-maf", "--maf", "-geno", "--geno", "-het", "--het", "-snps-only", "--snps-only"),
        )
        if bad_filter_flags:
            parser.error(
                "Variant QC filter options (" + ", ".join(bad_filter_flags) + ") are not supported with -ibd/--ibd."
            )
    try:
        part_spec, part_group_spec, part_display = _parse_grm_part_cli(
            getattr(args, "part", None),
            getattr(args, "part_group", None),
        )
    except Exception as ex:
        parser.error(str(ex))
    args.part = part_spec
    args.part_group = part_group_spec
    args.part_display = part_display
    detected_threads = detect_effective_threads()
    requested_threads = int(args.thread)
    memory_auto_requested = bool(args.memory is None)
    thread_capped = False
    if int(args.thread) <= 0:
        args.thread = int(detected_threads)
    if int(args.thread) > int(detected_threads):
        thread_capped = True
        args.thread = int(detected_threads)

    # ------------------------------------------------------------------
    # Determine genotype file and output prefix
    # ------------------------------------------------------------------
    if getattr(args, "dense_grm", None):
        gfile = str(args.dense_grm)
        auto_prefix = _dense_grm_auto_prefix(gfile)
    elif getattr(args, "ibd", None):
        gfile = str(args.ibd)
        auto_prefix = _jhibd_auto_prefix(gfile)
    else:
        gfile, auto_prefix = _determine_genotype_source(
            vcf=getattr(args, "vcf", None),
            hmp=getattr(args, "hmp", None),
            file=getattr(args, "file", None),
            bfile=getattr(args, "bfile", None),
            pfile=getattr(args, "pfile", None),
            kfile=getattr(args, "kfile", None),
            prefix=None,
        )
    out_dir, outprefix, out_stem = apply_output_prefix_compat(args, auto_prefix)

    if args.part is not None or args.part_group is not None:
        if getattr(args, "dense_grm", None):
            raise RuntimeError("`-part`/`-part-group` is only supported for genotype-driven GRM builds, not `-k/--dense-grm` input.")
        if getattr(args, "kfile", None):
            raise RuntimeError("`-part`/`-part-group` is not supported with `-kfile/--kfile`.")
        if getattr(args, "ibd", None):
            raise RuntimeError("`-part`/`-part-group` is not supported with `-ibd/--ibd`.")
        if args.sparse is not None:
            raise RuntimeError("`-part`/`-part-group` cannot be combined with `-sparse/--sparse`.")
        if bool(args.txt):
            raise RuntimeError("`-part`/`-part-group` currently writes binary `.npy` output only; `--txt` is not supported.")

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    os.makedirs(out_dir, 0o755, exist_ok=True)
    configure_genotype_cache_from_out(out_dir)
    log_path = f"{outprefix}.grm.log"
    logger = setup_logging(log_path)
    if thread_capped:
        logger.warning(
            f"Requested threads={requested_threads} exceeds detected available={detected_threads}; "
            f"using {int(args.thread)}."
        )
    apply_blas_thread_env(int(args.thread))
    rust_blas_set_ok = set_rust_blas_threads(int(args.thread))
    rust_blas_backend = str(detect_rust_blas_backend()).strip().lower() or "unknown"
    rust_blas_threads = get_rust_blas_threads()
    rust_blas_threads_text = (
        "NA" if rust_blas_threads is None else str(int(rust_blas_threads))
    )
    if bool(getattr(args, "verbose", False)):
        logger.info(
            "Rust SGEMM backend: %s; requested_threads=%s; rust_blas_threads=%s; direct_set=%s.",
            rust_blas_backend,
            int(args.thread),
            rust_blas_threads_text,
            "ok" if rust_blas_set_ok else "no",
        )
    if require_openblas_by_default() and rust_blas_backend not in {"openblas"}:
        logger.warning(
            "Rust SGEMM backend is '%s', not openblas. Dense GRM build may underutilize threads.",
            rust_blas_backend,
        )
    # maybe_warn_non_openblas(
    #     logger=logger,
    #     strict=require_openblas_by_default(),
    # )

    preconfig_terminal_successes: list[str] = []

    def _queue_preconfig_success(message: str) -> None:
        text = str(message).strip()
        if text != "":
            preconfig_terminal_successes.append(text)

    def _flush_preconfig_successes() -> None:
        if len(preconfig_terminal_successes) <= 0:
            return
        pending = list(preconfig_terminal_successes)
        preconfig_terminal_successes.clear()
        for msg in pending:
            log_success(logger, msg, force_color=True)

    defer_config_emit = bool(
        log
        and (not bool(getattr(args, "dense_grm", None)))
        and bool(memory_auto_requested)
    )
    if log and (not defer_config_emit):
        _emit_grm_configuration(
            logger=logger,
            gfile=gfile,
            args=args,
            requested_threads=int(requested_threads),
            detected_threads=int(detected_threads),
            outprefix=outprefix,
            auto_memory_requested=bool(memory_auto_requested),
            memory_resolved=True,
        )

    checks: list[bool] = []
    if getattr(args, "dense_grm", None):
        checks.append(ensure_file_exists(logger, gfile, "Dense GRM file"))
    elif args.bfile or args.pfile:
        checks.append(ensure_plink_prefix_exists(logger, gfile, "Genotype PLINK prefix"))
    elif args.file:
        checks.append(ensure_file_input_exists(logger, gfile, "Genotype FILE input"))
    elif getattr(args, "kfile", None):
        # Native kfile inspection validates the complete prefix and gives a
        # precise error for missing sidecars; the prefix itself is not a file.
        checks.append(True)
    else:
        checks.append(ensure_file_exists(logger, gfile, "Genotype file"))
    if not ensure_all_true(checks):
        raise SystemExit(1)

    if getattr(args, "dense_grm", None):
        if args.sparse is None:
            raise RuntimeError("Dense GRM input requires `-sparse <cutoff>` to emit `.spgrm`.")
        sparse_cutoff = float(args.sparse)
        if not np.isfinite(sparse_cutoff):
            raise RuntimeError(
                f"Sparse GRM cutoff must be finite; negative disables off-diagonal thresholding, got {args.sparse}"
            )
        if args.txt:
            logger.warning("`--txt` is ignored for sparse GRM output; writing `.spgrm` CSC.")
        dense_id_path = resolve_grm_id_path(gfile)
        if dense_id_path is None:
            raise RuntimeError(
                "Dense GRM input requires sibling sample IDs in `<grm>.id`."
            )
        sample_ids = np.asarray(read_id_file(dense_id_path), dtype=str)
        if int(sample_ids.shape[0]) <= 0:
            raise RuntimeError("Dense GRM ID file is empty.")
        dense_arr = np.load(gfile, mmap_mode="r")
        if np.asarray(dense_arr).ndim != 2 or int(dense_arr.shape[0]) != int(dense_arr.shape[1]):
            raise RuntimeError(
                f"Dense GRM must be a square `.npy` matrix, got shape={np.asarray(dense_arr).shape}"
            )
        n_samples = int(dense_arr.shape[0])
        if n_samples != int(sample_ids.shape[0]):
            raise RuntimeError(
                f"Dense GRM ID count mismatch: matrix n={n_samples}, id={int(sample_ids.shape[0])}"
            )
        method_tag = _infer_dense_grm_method_tag(gfile, args.method)
        sparse_prefix = f"{outprefix}.{method_tag}"
        grm_path, sparse_n, sparse_nnz = build_sparse_grm_dense_npy(
            dense_grm_path=gfile,
            out_prefix=sparse_prefix,
            n_samples=n_samples,
            kinship_cutoff=sparse_cutoff,
            logger=logger,
        )
        _write_sparse_grm_meta(
            grm_path,
            cutoff=sparse_cutoff,
            source="dense_grm_npy",
            method=None,
            maf_threshold=None,
            max_missing_rate=None,
            het_threshold=None,
            snps_only=False,
            dense_grm_path=gfile,
        )
        id_path = f"{grm_path}.id"
        np.savetxt(id_path, sample_ids, fmt="%s")
        log_success(
            logger,
            f"Saved sparse GRM in CSC format (NNZ={int(sparse_nnz)}):\n"
            f"  {format_path_for_display(id_path)}\n"
            f"  {format_path_for_display(grm_path)}\n"
            f"  {format_path_for_display(f'{grm_path}.meta.json')}",
        )
        lt = time.localtime()
        endinfo = (
            f"\nFinished GRM calculation. Total wall time: "
            f"{round(time.time() - t_start, 2)} seconds\n"
            f"{lt.tm_year}-{lt.tm_mon}-{lt.tm_mday} "
            f"{lt.tm_hour}:{lt.tm_min}:{lt.tm_sec}"
        )
        log_success(logger, endinfo)
        return

    # ------------------------------------------------------------------
    # Native .jhibd ancestry GRM route (physical-span-weighted dense/sparse)
    # ------------------------------------------------------------------
    if getattr(args, "ibd", None):
        if int(args.method) not in (1, 2):
            raise RuntimeError(f"GRM method must be 1 or 2, got {args.method}")
        if _hgwas_inspect_jhibd is None:
            raise RuntimeError(
                "Native .jhibd inspection is unavailable. Rebuild/reinstall JanusX."
            )
        ibd_info = dict(_hgwas_inspect_jhibd(str(gfile)))
        n_samples_ibd = len(ibd_info.get("sample_ids", []))
        n_bins_ibd = int(ibd_info.get("n_bins", 0))
        if n_samples_ibd <= 0 or n_bins_ibd <= 0:
            raise RuntimeError(".jhibd archive contains no target samples or ancestry bins")
        if args.memory is None:
            auto_memory_gb = _memory_gb_for_target_decode_shape(
                n_samples_ibd,
                4096,
                elem_bytes=4,
                buffers=1,
            )
            args.memory = float(auto_memory_gb)
            if defer_config_emit:
                _emit_grm_configuration(
                    logger=logger,
                    gfile=gfile,
                    args=args,
                    requested_threads=int(requested_threads),
                    detected_threads=int(detected_threads),
                    outprefix=outprefix,
                    auto_memory_requested=bool(memory_auto_requested),
                    memory_resolved=True,
                )
        args.memory = _normalize_memory_gb(args.memory)
        memory_mb = _memory_gb_to_mb(args.memory)
        ibd_block_cols = _resolve_ibd_block_cols(n_samples_ibd, memory_mb)
        _log_verbose_or_file_only(
            logger,
            verbose=bool(getattr(args, "verbose", False)),
            msg=(
                "Resolved .jhibd GRM plan: block_cols=%s, n_samples=%s, "
                "n_bins=%s, weighting=physical_span_bp."
            ),
            args=(int(ibd_block_cols), int(n_samples_ibd), int(n_bins_ibd)),
        )
        _build_grm_from_jhibd(
            ibd_path=str(gfile),
            outprefix=str(outprefix),
            method=int(args.method),
            sparse_cutoff=(None if args.sparse is None else float(args.sparse)),
            txt=bool(args.txt),
            block_cols=int(ibd_block_cols),
            threads=int(args.thread),
            stage_timing=bool(args.stage_timing),
            logger=logger,
        )
        lt = time.localtime()
        log_success(
            logger,
            f"\nFinished GRM calculation. Total wall time: {round(time.time() - t_start, 2)} seconds\n"
            f"{lt.tm_year}-{lt.tm_mon}-{lt.tm_mday} {lt.tm_hour}:{lt.tm_min}:{lt.tm_sec}",
        )
        return

    # ------------------------------------------------------------------
    # Native kfile GRM route (no BED materialization or Python fallback)
    # ------------------------------------------------------------------
    if getattr(args, "kfile", None):
        if int(args.method) not in (1, 2):
            raise RuntimeError(f"GRM method must be 1 or 2, got {args.method}")
        if not np.isfinite(float(args.maf)) or not (0.0 <= float(args.maf) <= 0.5):
            raise RuntimeError(
                f"GRM MAF threshold must be finite and within 0..=0.5, got {args.maf}"
            )
        kfile_prefix = _resolve_kfile_grm_prefix(str(gfile))
        kfile_info = dict(_kfile_inspect(kfile_prefix)) if _kfile_inspect is not None else None
        if kfile_info is None:
            raise RuntimeError(
                "Native kfile inspection is unavailable. Rebuild/reinstall JanusX."
            )
        n_kmers = int(kfile_info.get("n_kmers", 0))
        n_samples_kfile = int(kfile_info.get("n_samples", 0))
        if n_kmers <= 0 or n_samples_kfile <= 0:
            raise RuntimeError("kfile metadata contains no k-mer rows or samples")
        if args.memory is None:
            auto_memory_gb, auto_memory_reason = _resolve_grm_auto_decode_memory_gb(
                n_samples_total=n_samples_kfile,
                n_markers_total=n_kmers,
                sparse=(args.sparse is not None),
            )
            args.memory = float(auto_memory_gb)
            if defer_config_emit:
                _emit_grm_configuration(
                    logger=logger,
                    gfile=gfile,
                    args=args,
                    requested_threads=int(requested_threads),
                    detected_threads=int(detected_threads),
                    outprefix=outprefix,
                    auto_memory_requested=bool(memory_auto_requested),
                    memory_resolved=True,
                )
            _log_verbose_or_file_only(
                logger,
                verbose=bool(getattr(args, "verbose", False)),
                msg=(
                    "Kfile GRM decode memory auto: "
                    f"{float(args.memory):.2f} GB (reason: {str(auto_memory_reason).strip() or 'route-aware default'})."
                ),
            )
        args.memory = _normalize_memory_gb(args.memory)
        memory_mb = _memory_gb_to_mb(args.memory)
        kfile_block_rows = _decode_block_rows_from_memory_mb(
            n_samples_kfile,
            n_kmers,
            memory_mb,
            streaming=(args.sparse is not None),
        )
        _log_verbose_or_file_only(
            logger,
            verbose=bool(getattr(args, "verbose", False)),
            msg="Resolved kfile GRM decode plan: block_rows=%s, n_samples=%s, n_kmers=%s.",
            args=(int(kfile_block_rows), int(n_samples_kfile), int(n_kmers)),
        )
        _build_grm_from_kfile(
            kfile=str(gfile),
            outprefix=str(outprefix),
            method=int(args.method),
            maf_threshold=float(args.maf),
            sparse_cutoff=(None if args.sparse is None else float(args.sparse)),
            txt=bool(args.txt),
            block_rows=int(kfile_block_rows),
            threads=int(args.thread),
            stage_timing=bool(args.stage_timing),
            logger=logger,
        )
        lt = time.localtime()
        log_success(
            logger,
            f"\nFinished GRM calculation. Total wall time: {round(time.time() - t_start, 2)} seconds\n"
            f"{lt.tm_year}-{lt.tm_mon}-{lt.tm_mday} {lt.tm_hour}:{lt.tm_min}:{lt.tm_sec}",
        )
        return

    # ------------------------------------------------------------------
    # Resolve Rust GRM input (PLINK BED/PGEN or cache-converted BED)
    # ------------------------------------------------------------------
    grm_input = str(gfile)
    if (_grm_stream_bed_f32 is not None) or (_grm_packed_bed_f32 is not None):
        try:
            grm_input = _resolve_rust_grm_input(
                str(gfile),
                from_vcf=bool(args.vcf),
                from_hmp=bool(args.hmp),
                from_file=bool(args.file),
                snps_only=bool(args.snps_only),
                threads=int(args.thread),
            )
            if str(grm_input) != str(gfile):
                logger.info(
                    f"GRM backend input switched to cache BED prefix: "
                    f"{format_path_for_display(str(grm_input))}"
                )
        except Exception as ex:
            raise RuntimeError(
                "Unable to route GRM build to Rust PLINK backend. "
                f"source={gfile}; reason={ex}"
            ) from ex

    # ------------------------------------------------------------------
    # Inspect genotype and build GRM
    # ------------------------------------------------------------------
    genotype_src = format_path_for_display(str(gfile))
    preconfig_inspect_deferred = bool(defer_config_emit)
    inspect_t0 = time.monotonic()
    with CliStatus(
        genotype_load_status_open(genotype_src),
        enabled=(not bool(preconfig_inspect_deferred)),
        use_process=True,
    ) as task:
        try:
            sample_ids, n_snps = inspect_genotype_file(
                grm_input,
                snps_only=bool(args.snps_only),
                maf=float(args.maf),
                missing_rate=float(args.geno),
                het=float(args.het),
            )
        except Exception:
            task.fail(genotype_load_status_fail(genotype_src))
            raise
        sample_ids = np.array(sample_ids, dtype=str)
        n_samples = len(sample_ids)
        inspect_done_msg = genotype_load_status_done(
            genotype_src,
            n_samples=n_samples,
            n_snps=int(n_snps),
        )
        if bool(preconfig_inspect_deferred):
            _queue_preconfig_success(
                f"{inspect_done_msg} [{format_elapsed(time.monotonic() - inspect_t0)}]"
            )
        else:
            task.complete(inspect_done_msg)

    # Defaults match GWAS; can be overridden via CLI.
    maf_threshold = args.maf
    max_missing_rate = args.geno
    het_threshold = float(args.het)
    if args.memory is None:
        auto_memory_gb, auto_memory_reason = _resolve_grm_auto_decode_memory_gb(
            n_samples_total=int(n_samples),
            n_markers_total=int(n_snps),
            sparse=(args.sparse is not None),
        )
        args.memory = float(auto_memory_gb)
        if defer_config_emit:
            _emit_grm_configuration(
                logger=logger,
                gfile=gfile,
                args=args,
                requested_threads=int(requested_threads),
                detected_threads=int(detected_threads),
                outprefix=outprefix,
                auto_memory_requested=bool(memory_auto_requested),
                memory_resolved=True,
            )
            _flush_preconfig_successes()
        _log_verbose_or_file_only(
            logger,
            verbose=bool(getattr(args, "verbose", False)),
            msg=(
                "GRM decode memory auto: "
                f"{float(args.memory):.2f} GB "
                f"(reason: {str(auto_memory_reason).strip() or 'route-aware default'}). "
                "Override with -mem/--memory to keep a fixed working-memory budget."
            ),
        )
    _flush_preconfig_successes()
    args.memory = _normalize_memory_gb(args.memory)
    memory_mb = _memory_gb_to_mb(args.memory)
    stream_block_rows = _decode_block_rows_from_memory_mb(
        n_samples,
        n_snps,
        memory_mb,
        streaming=True,
    )
    packed_block_rows = _decode_block_rows_from_memory_mb(
        n_samples,
        n_snps,
        memory_mb,
        streaming=False,
    )
    mmap_window_mb = _common_resolve_decode_mmap_window_mb(
        grm_input,
        n_samples,
        n_snps,
        memory_mb,
        needs_copy=False,
        buffers=_GRM_WORKING_BUFFERS_DENSE,
    )
    _log_verbose_or_file_only(
        logger,
        verbose=bool(getattr(args, "verbose", False)),
        msg="Resolved GRM decode plan: stream_block_rows=%s, packed_block_rows=%s, mmap_window_mb=%s.",
        args=(
            int(stream_block_rows),
            int(packed_block_rows),
            ("auto" if mmap_window_mb is None else int(mmap_window_mb)),
        ),
    )

    if args.part_group is not None or args.part is not None:
        _log_verbose_or_file_only(
            logger,
            verbose=bool(getattr(args, "verbose", False)),
            msg=(
                "GRM experimental part route selected backend: dense-meta-row-band "
                "(in-memory row statistics + stream-batch/tile lower-triangle rows)."
            ),
        )
        payload = _prepare_grm_part_meta_payload(
            genofile=grm_input,
            n_samples=n_samples,
            maf_threshold=maf_threshold,
            max_missing_rate=max_missing_rate,
            het_threshold=het_threshold,
            snps_only=bool(args.snps_only),
            block_rows=stream_block_rows,
            mmap_window_mb=mmap_window_mb,
            threads=int(args.thread),
        )
        method_tag = _grm_method_tag(args.method)

        if args.part_group is not None:
            groups_path, group_part_idx = args.part_group
            ordered_ids, sample_perm, row_ranges, sorted_groups = _load_group_part_order(
                str(groups_path),
                sample_ids,
            )
            if group_part_idx > len(row_ranges):
                raise RuntimeError(
                    f"`-part-group` index {group_part_idx} exceeds group strip count {len(row_ranges)}."
                )
            row_start, row_end = row_ranges[group_part_idx - 1]
            part_path = (
                f"{outprefix}.{method_tag}.partgroup{len(row_ranges)}.{group_part_idx}.lower.npy"
            )
            part_desc = f"GRM group-part {group_part_idx}/{len(row_ranges)}"
            eff_m = build_grm_row_band_to_npy_from_meta_payload(
                payload=payload,
                out_npy_path=part_path,
                row_start=row_start,
                row_end=row_end,
                sample_indices=sample_perm,
                method=args.method,
                block_rows=stream_block_rows,
                sample_block=(row_end - row_start),
                threads=int(args.thread),
                stage_timing=bool(args.stage_timing),
                desc=part_desc,
                logger=logger,
            )
            np.savetxt(f"{part_path}.id", ordered_ids, fmt="%s")
            log_success(
                logger,
                f"Saved dense GRM lower-row part (Effective SNPs: {int(eff_m)}):\n"
                f"  {format_path_for_display(f'{part_path}.id')}\n"
                f"  {format_path_for_display(part_path)}",
            )
            lt = time.localtime()
            endinfo = (
                f"\nFinished GRM calculation. Total wall time: "
                f"{round(time.time() - t_start, 2)} seconds\n"
                f"{lt.tm_year}-{lt.tm_mon}-{lt.tm_mday} "
                f"{lt.tm_hour}:{lt.tm_min}:{lt.tm_sec}"
            )
            log_success(logger, endinfo)
            return

        n_parts, selected_part_idx = args.part
        row_ranges = _equal_work_row_ranges(n_samples, n_parts)
        if selected_part_idx is not None and selected_part_idx > len(row_ranges):
            raise RuntimeError(
                f"`-part` index {selected_part_idx} exceeds part count {len(row_ranges)}."
            )

        if selected_part_idx is not None:
            row_start, row_end = row_ranges[selected_part_idx - 1]
            part_path = f"{outprefix}.{method_tag}.part{n_parts}.{selected_part_idx}.lower.npy"
            part_desc = f"GRM part {selected_part_idx}/{n_parts}"
            eff_m = build_grm_row_band_to_npy_from_meta_payload(
                payload=payload,
                out_npy_path=part_path,
                row_start=row_start,
                row_end=row_end,
                sample_indices=None,
                method=args.method,
                block_rows=stream_block_rows,
                sample_block=(row_end - row_start),
                threads=int(args.thread),
                stage_timing=bool(args.stage_timing),
                desc=part_desc,
                logger=logger,
            )
            np.savetxt(f"{part_path}.id", sample_ids, fmt="%s")
            log_success(
                logger,
                f"Saved dense GRM lower-row part (Effective SNPs: {int(eff_m)}):\n"
                f"  {format_path_for_display(f'{part_path}.id')}\n"
                f"  {format_path_for_display(part_path)}",
            )
            lt = time.localtime()
            endinfo = (
                f"\nFinished GRM calculation. Total wall time: "
                f"{round(time.time() - t_start, 2)} seconds\n"
                f"{lt.tm_year}-{lt.tm_mon}-{lt.tm_mday} "
                f"{lt.tm_hour}:{lt.tm_min}:{lt.tm_sec}"
            )
            log_success(logger, endinfo)
            return

        grm_path = f"{outprefix}.{method_tag}.npy"
        eff_m_final = build_grm_tiled_to_npy_from_meta_payload(
            payload=payload,
            out_npy_path=grm_path,
            sample_indices=None,
            method=args.method,
            block_rows=stream_block_rows,
            sample_block=0,
            threads=int(args.thread),
            stage_timing=bool(args.stage_timing),
            desc=f"GRM part 1..{n_parts} (single-pass)",
            logger=logger,
        )
        np.savetxt(f"{grm_path}.id", sample_ids, fmt="%s")
        log_success(
            logger,
            f"Saved GRM in NPY format (single-pass streamed `-part {int(n_parts)}` merge; Effective SNPs: {int(eff_m_final or 0)}):\n"
            f"  {format_path_for_display(f'{grm_path}.id')}\n"
            f"  {format_path_for_display(grm_path)}",
        )
        lt = time.localtime()
        endinfo = (
            f"\nFinished GRM calculation. Total wall time: "
            f"{round(time.time() - t_start, 2)} seconds\n"
            f"{lt.tm_year}-{lt.tm_mon}-{lt.tm_mday} "
            f"{lt.tm_hour}:{lt.tm_min}:{lt.tm_sec}"
        )
        log_success(logger, endinfo)
        return

    if args.sparse is not None:
        sparse_cutoff = float(args.sparse)
        if not np.isfinite(sparse_cutoff):
            raise RuntimeError(
                f"Sparse GRM cutoff must be finite; negative disables off-diagonal thresholding, got {args.sparse}"
            )
        if args.txt:
            logger.warning("`--txt` is ignored for sparse GRM output; writing `.spgrm` CSC.")
        sparse_prefix = f"{outprefix}.{_grm_method_tag(args.method)}"
        sparse_meta_source = "bed"
        sparse_built = False
        use_sparse_fused_stream = _sparse_fused_stream_eligible(
            n_samples=int(n_samples),
            method=int(args.method),
            het_threshold=float(het_threshold),
            snps_only=bool(args.snps_only),
            block_target_mb=float(memory_mb),
        )
        if use_sparse_fused_stream:
            try:
                grm_path, sparse_n, sparse_nnz = build_sparse_grm_fused_stream_bed(
                    genofile=grm_input,
                    out_prefix=sparse_prefix,
                    n_samples=n_samples,
                    n_snps=n_snps,
                    method=args.method,
                    kinship_cutoff=sparse_cutoff,
                    maf_threshold=maf_threshold,
                    max_missing_rate=max_missing_rate,
                    het_threshold=het_threshold,
                    snps_only=bool(args.snps_only),
                    chunk_size=stream_block_rows,
                    mmap_window_mb=mmap_window_mb,
                    threads=int(args.thread),
                    block_target_mb=memory_mb,
                    stage_timing=bool(args.stage_timing),
                    verbose=bool(getattr(args, "verbose", False)),
                    logger=logger,
                )
                sparse_meta_source = "bed_fused_stream"
                sparse_built = True
            except Exception as ex:
                logger.warning(
                    "Sparse GRM fused stream failed; falling back to metadata route. "
                    f"reason={ex}"
                )

        if not sparse_built:
            _log_verbose_or_file_only(
                logger,
                verbose=bool(getattr(args, "verbose", False)),
                msg=(
                    "GRM auto route selected backend: sparse-meta-stream "
                    "(in-memory row statistics + blockwise streaming sparse CSC writer)."
                ),
            )
            try:
                grm_path, sparse_n, sparse_nnz = build_sparse_grm_from_meta(
                    genofile=grm_input,
                    out_prefix=sparse_prefix,
                    n_samples=n_samples,
                    method=args.method,
                    kinship_cutoff=sparse_cutoff,
                    maf_threshold=maf_threshold,
                    max_missing_rate=max_missing_rate,
                    het_threshold=het_threshold,
                    snps_only=bool(args.snps_only),
                    chunk_size=stream_block_rows,
                    mmap_window_mb=mmap_window_mb,
                    threads=int(args.thread),
                    block_target_mb=memory_mb,
                    verbose=bool(getattr(args, "verbose", False)),
                    logger=logger,
                )
                sparse_meta_source = "bed_meta"
            except Exception as ex:
                logger.warning(
                    "Sparse GRM meta kernel failed; fallback to BED prepare route. "
                    f"reason={ex}"
                )
                grm_path, sparse_n, sparse_nnz = build_sparse_grm_packed_bed(
                    genofile=grm_input,
                    out_prefix=sparse_prefix,
                    n_samples=n_samples,
                    n_snps=n_snps,
                    method=args.method,
                    kinship_cutoff=sparse_cutoff,
                    maf_threshold=maf_threshold,
                    max_missing_rate=max_missing_rate,
                    het_threshold=het_threshold,
                    snps_only=bool(args.snps_only),
                    chunk_size=stream_block_rows,
                    mmap_window_mb=mmap_window_mb,
                    threads=int(args.thread),
                    block_target_mb=memory_mb,
                    stage_timing=bool(args.stage_timing),
                    verbose=bool(getattr(args, "verbose", False)),
                    logger=logger,
                )
        _write_sparse_grm_meta(
            grm_path,
            cutoff=sparse_cutoff,
            source=str(sparse_meta_source),
            method=int(args.method),
            maf_threshold=maf_threshold,
            max_missing_rate=max_missing_rate,
            het_threshold=het_threshold,
            snps_only=bool(args.snps_only),
            dense_grm_path=None,
        )
        id_path = f"{grm_path}.id"
        np.savetxt(id_path, sample_ids, fmt="%s")
        log_success(
            logger,
            f"Saved sparse GRM in CSC format (NNZ={int(sparse_nnz)}):\n"
            f"  {format_path_for_display(id_path)}\n"
            f"  {format_path_for_display(grm_path)}\n"
            f"  {format_path_for_display(f'{grm_path}.meta.json')}",
        )
    else:
        selected_backend, backend_reason = _select_cli_grm_backend()
        _log_verbose_or_file_only(
            logger,
            verbose=bool(getattr(args, "verbose", False)),
            msg=f"GRM auto route selected backend: {selected_backend} ({backend_reason}).",
        )
        method_tag = _grm_method_tag(args.method)
        direct_npy_path = (
            f"{outprefix}.{method_tag}.npy"
            if ((not args.txt) and selected_backend == "memmap-bed")
            else None
        )
        grm = None
        grm_path = None
        dense_saved_direct = False
        # Keep the established metadata route for explicit SNP-only or strict
        # heterozygosity filters. The default het=1.0 is a no-op and can use
        # the fused streaming route without materializing per-row statistics.
        requires_extra_filter_metadata = bool(args.snps_only) or (
            0.0 < het_threshold < 1.0
        )
        prefer_meta_stream = bool(
            int(args.method) in (1, 2)
            and not bool(args.stage_timing)
            and requires_extra_filter_metadata
        )

        if prefer_meta_stream:
            try:
                if not args.txt:
                    direct_npy_path = f"{outprefix}.{method_tag}.npy"
                    eff_m = build_grm_streaming_from_meta_to_npy(
                        genofile=grm_input,
                        out_npy_path=direct_npy_path,
                        n_samples=n_samples,
                        method=args.method,
                        maf_threshold=maf_threshold,
                        max_missing_rate=max_missing_rate,
                        het_threshold=het_threshold,
                        snps_only=bool(args.snps_only),
                        block_rows=stream_block_rows,
                        mmap_window_mb=mmap_window_mb,
                        threads=int(args.thread),
                        logger=logger,
                    )
                    grm_path = direct_npy_path
                    dense_saved_direct = True
                else:
                    grm, eff_m = build_grm_streaming_from_meta(
                        genofile=grm_input,
                        n_samples=n_samples,
                        method=args.method,
                        maf_threshold=maf_threshold,
                        max_missing_rate=max_missing_rate,
                        het_threshold=het_threshold,
                        snps_only=bool(args.snps_only),
                        block_rows=stream_block_rows,
                        mmap_window_mb=mmap_window_mb,
                        threads=int(args.thread),
                        logger=logger,
                    )
            except Exception as ex:
                logger.warning(
                    "GRM meta kernel failed; fallback to existing memmap/packed backends. "
                    f"reason={ex}"
                )
                grm = None
                grm_path = None
                dense_saved_direct = False

        if (grm is None) and (grm_path is None) and selected_backend == "memmap-bed":
            if bool(args.stage_timing):
                logger.info("Memmap GRM stage timing is enabled (decode/GEMM/other).")
            try:
                if direct_npy_path is not None:
                    eff_m = build_grm_streaming_to_npy(
                        genofile=grm_input,
                        out_npy_path=direct_npy_path,
                        n_samples=n_samples,
                        n_snps=n_snps,
                        method=args.method,
                        maf_threshold=maf_threshold,
                        max_missing_rate=max_missing_rate,
                        het_threshold=het_threshold,
                        snps_only=bool(args.snps_only),
                        block_rows=stream_block_rows,
                        mmap_window_mb=mmap_window_mb,
                        threads=int(args.thread),
                        memory_mb=memory_mb,
                        stage_timing=bool(args.stage_timing),
                        logger=logger,
                    )
                    grm_path = direct_npy_path
                    dense_saved_direct = True
                else:
                    grm, eff_m = build_grm_streaming(
                        genofile=grm_input,
                        n_samples=n_samples,
                        n_snps=n_snps,
                        method=args.method,
                        maf_threshold=maf_threshold,
                        max_missing_rate=max_missing_rate,
                        het_threshold=het_threshold,
                        snps_only=bool(args.snps_only),
                        block_rows=stream_block_rows,
                        mmap_window_mb=mmap_window_mb,
                        threads=int(args.thread),
                        memory_mb=memory_mb,
                        stage_timing=bool(args.stage_timing),
                        logger=logger,
                    )
            except Exception as ex:
                logger.warning(
                    "Memmap GRM kernel failed; fallback to Packed backend. "
                    f"reason={ex}"
                )
                grm, eff_m = build_grm_packed_bed(
                    genofile=grm_input,
                    n_samples=n_samples,
                    n_snps=n_snps,
                    method=args.method,
                    maf_threshold=maf_threshold,
                    max_missing_rate=max_missing_rate,
                    het_threshold=het_threshold,
                    snps_only=bool(args.snps_only),
                    block_rows=packed_block_rows,
                    threads=int(args.thread),
                    memory_mb=memory_mb,
                    stage_timing=bool(args.stage_timing),
                    logger=logger,
                )
        elif (grm is None) and (grm_path is None):
            logger.info("Memmap GRM kernel unavailable; using Rust packed PLINK backend.")
            grm, eff_m = build_grm_packed_bed(
                genofile=grm_input,
                n_samples=n_samples,
                n_snps=n_snps,
                method=args.method,
                maf_threshold=maf_threshold,
                max_missing_rate=max_missing_rate,
                het_threshold=het_threshold,
                snps_only=bool(args.snps_only),
                block_rows=packed_block_rows,
                threads=int(args.thread),
                memory_mb=memory_mb,
                stage_timing=bool(args.stage_timing),
                logger=logger,
            )

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    if args.sparse is None:
        method_tag = _grm_method_tag(args.method)
        if not args.txt:
            if grm_path is None:
                grm_path = f"{outprefix}.{method_tag}.npy"
            if not dense_saved_direct:
                if grm is None:
                    raise RuntimeError("Dense GRM is missing before NPY save.")
                save_grm_npy_blocked(
                    grm_path,
                    grm,
                    dtype=np.float32,
                )
            id_path = f"{grm_path}.id"
            np.savetxt(id_path, sample_ids, fmt="%s")
            log_success(
                logger,
                f"Saved GRM in NPY format:\n"
                f"  {format_path_for_display(id_path)}\n"
                f"  {format_path_for_display(grm_path)}",
            )
        else:
            grm_path = f"{outprefix}.{method_tag}.txt"
            if grm is None:
                raise RuntimeError("Dense GRM is missing before text save.")
            np.savetxt(grm_path, grm, fmt="%.6f")
            id_path = f"{grm_path}.id"
            np.savetxt(id_path, sample_ids, fmt="%s")
            log_success(
                logger,
                f"Saved GRM in text format:\n"
                f"  {format_path_for_display(id_path)}\n"
                f"  {format_path_for_display(grm_path)}",
            )

    # ------------------------------------------------------------------
    # Final logging
    # ------------------------------------------------------------------
    lt = time.localtime()
    endinfo = (
        f"\nFinished GRM calculation. Total wall time: "
        f"{round(time.time() - t_start, 2)} seconds\n"
        f"{lt.tm_year}-{lt.tm_mon}-{lt.tm_mday} "
        f"{lt.tm_hour}:{lt.tm_min}:{lt.tm_sec}"
    )
    log_success(logger, endinfo)


if __name__ == "__main__":
    from janusx.script._common.interrupt import install_interrupt_handlers
    install_interrupt_handlers()
    main()
