# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import re
import socket
import time
import warnings
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import pandas as pd

from janusx.gfreader import prepare_cli_input_cache
from janusx._plink import (
    canonical_plink_input_path,
    detect_existing_plink_kind,
    explicit_plink_kind,
    normalize_plink_prefix,
    open_text_auto,
    pvar_path_for_prefix,
)
from ._common.cli_args import (
    add_common_genotype_source_args,
    add_common_prefix_arg,
    add_common_runtime_args,
    resolve_common_runtime,
)
from ._common.config_render import emit_cli_config_and_log
from ._common.genoio import determine_genotype_source
from ._common.outprefix import apply_output_prefix_compat
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.log import get_log_path, setup_logging
from ._common.pathcheck import (
    ensure_all_true,
    ensure_file_exists,
    ensure_file_input_exists,
    ensure_file_input_site_metadata_exists,
    ensure_plink_prefix_exists,
)
from ._common.progress import format_elapsed
from ._common.reporting import (
    Column,
    RunReporter,
    build_rss_stats,
    get_process_rss_bytes,
)
from ._common.threads import detect_effective_threads

try:
    from janusx import janusx as jxrs
except Exception:
    jxrs = None


@dataclass(frozen=True)
class LdscWindowSpec:
    kind: str
    value: float
    label: str


@dataclass(frozen=True)
class GstatsFilterSelection:
    sample_indices: np.ndarray | None
    site_indices: np.ndarray | None
    selected_fam: pd.DataFrame | None
    selected_bim: pd.DataFrame | None
    n_samples_total: int
    n_sites_total: int

    @property
    def n_samples_selected(self) -> int:
        return self.n_samples_total if self.selected_fam is None else int(len(self.selected_fam))

    @property
    def n_sites_selected(self) -> int:
        return self.n_sites_total if self.selected_bim is None else int(len(self.selected_bim))


# Keep dense LD-score point clouds out of the PDF vector layer.  The axes,
# labels, annotations, and summary line remain vector elements.
_LDSC_RASTERIZE_THRESHOLD = 50_000
_LDSC_RASTER_DPI = 200


def _require_rust_backend() -> None:
    if jxrs is None:
        raise RuntimeError(
            "JanusX Rust extension is unavailable. Please rebuild/install the extension first."
        )
    for name in (
        "gstats_bed_site_stats",
        "gstats_bed_joint_stats",
        "gstats_bed_individual_stats",
        "gstats_bed_ldscore",
    ):
        if not hasattr(jxrs, name):
            raise RuntimeError(
                f"Rust extension is missing `{name}`. Please rebuild JanusX so gstats kernels are exported."
            )


def _normalize_plink_prefix(path_or_prefix: str) -> str:
    return normalize_plink_prefix(path_or_prefix)


def _gstats_plink_kind(path_or_prefix: str) -> str:
    explicit_kind = explicit_plink_kind(path_or_prefix)
    if explicit_kind is not None:
        return explicit_kind
    resolved = detect_existing_plink_kind(path_or_prefix)
    if resolved is None:
        raise FileNotFoundError(f"Cannot resolve PLINK input family for {path_or_prefix}")
    return resolved[0]


def _histogram_edges(values: np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        return np.asarray([-0.5, 0.5], dtype=np.float64)
    lo = float(np.min(data))
    hi = float(np.max(data))
    if data.size == 1 or np.isclose(lo, hi):
        pad = max(1e-6, abs(lo) * 0.1 + 1e-6)
        return np.asarray([lo - pad, hi + pad], dtype=np.float64)
    try:
        edges = np.histogram_bin_edges(data, bins="fd")
    except ValueError:
        edges = np.histogram_bin_edges(data, bins="auto")
    if np.asarray(edges).size < 2:
        pad = max(1e-6, (hi - lo) * 0.1)
        return np.asarray([lo - pad, hi + pad], dtype=np.float64)
    return np.asarray(edges, dtype=np.float64)


def _parse_ldsc_window(text: str | None) -> LdscWindowSpec:
    raw = "100kb" if text is None or str(text).strip() == "" else str(text).strip().lower()
    compact = raw.replace(" ", "")
    import re

    m = re.fullmatch(r"([0-9]*\.?[0-9]+)([a-z]*)", compact)
    if m is None:
        raise ValueError(
            f"Invalid -ldsc window: {text!r}. Use forms like 100, 100kb, 0.1mb, 100000b, or 10cm."
        )
    value = float(m.group(1))
    unit = str(m.group(2) or "")
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"-ldsc window must be > 0, got {text!r}.")

    if unit == "":
        if not float(value).is_integer():
            raise ValueError(f"SNP-count LD-score window must be an integer, got {text!r}.")
        v = int(round(value))
        return LdscWindowSpec(kind="variants", value=float(v), label=f"{v}snp")
    if unit in {"snp", "snps"}:
        if not float(value).is_integer():
            raise ValueError(f"SNP-count LD-score window must be an integer, got {text!r}.")
        v = int(round(value))
        return LdscWindowSpec(kind="variants", value=float(v), label=f"{v}snp")
    if unit in {"b", "bp"}:
        bp = int(round(value))
        return LdscWindowSpec(kind="bp", value=float(bp), label=f"{bp}b")
    if unit == "kb":
        bp = int(round(value * 1000.0))
        return LdscWindowSpec(kind="bp", value=float(bp), label=compact)
    if unit == "mb":
        bp = int(round(value * 1_000_000.0))
        return LdscWindowSpec(kind="bp", value=float(bp), label=compact)
    if unit == "cm":
        return LdscWindowSpec(kind="cm", value=float(value), label=compact)
    raise ValueError(
        f"Unsupported -ldsc unit in {text!r}. Use forms like 100, 100kb, 0.1mb, 100000b, or 10cm."
    )


def _read_fam_table(prefix: str) -> pd.DataFrame:
    if _gstats_plink_kind(prefix) == "pfile":
        rows = list(_iter_psam_rows(prefix))
        out = pd.DataFrame(rows, columns=["fid", "iid"])
        out["fid"] = out["fid"].astype(str).str.strip()
        out["iid"] = out["iid"].astype(str).str.strip()
        return out
    fam_path = f"{normalize_plink_prefix(prefix)}.fam"
    fam = pd.read_csv(
        fam_path,
        sep=r"\s+",
        header=None,
        engine="python",
        dtype=str,
        keep_default_na=False,
    )
    if fam.shape[1] < 2:
        raise ValueError(f"Malformed FAM file: {fam_path}")
    out = fam.iloc[:, [0, 1]].copy()
    out.columns = ["fid", "iid"]
    out["fid"] = out["fid"].astype(str).str.strip()
    out["iid"] = out["iid"].astype(str).str.strip()
    return out


def _read_bim_table(prefix: str) -> pd.DataFrame:
    if _gstats_plink_kind(prefix) == "pfile":
        rows = list(_iter_pvar_rows(prefix))
        out = pd.DataFrame(rows, columns=["chr", "pos"])
        out["chr"] = out["chr"].astype(str).str.strip()
        out["pos"] = pd.to_numeric(out["pos"], errors="raise").astype(np.int64)
        return out
    bim_path = f"{normalize_plink_prefix(prefix)}.bim"
    bim = pd.read_csv(
        bim_path,
        sep=r"\s+",
        header=None,
        engine="python",
        dtype={0: str},
        keep_default_na=False,
    )
    if bim.shape[1] < 4:
        raise ValueError(f"Malformed BIM file: {bim_path}")
    out = bim.iloc[:, [0, 3]].copy()
    out.columns = ["chr", "pos"]
    out["chr"] = out["chr"].astype(str).str.strip()
    out["pos"] = pd.to_numeric(out["pos"], errors="raise").astype(np.int64)
    return out


def _normalize_gstats_chrom(value: object) -> str:
    token = str(value).strip()
    if token[:3].lower() == "chr":
        token = token[3:]
    if not token:
        raise ValueError("empty chromosome token")
    return token.upper()


def _parse_gstats_chr_filter(values: list[str] | None) -> set[str] | None:
    if values is None:
        return None
    result: set[str] = set()
    for raw in values:
        for token in re.split(r"[\s,]+", str(raw).strip()):
            if not token:
                continue
            normalized = _normalize_gstats_chrom(token)
            match = re.fullmatch(r"([0-9]+)-([0-9]+)", normalized)
            if match is None:
                result.add(normalized)
                continue
            start, end = (int(match.group(1)), int(match.group(2)))
            if start > end:
                raise ValueError(f"invalid chromosome range: {token!r}")
            result.update(str(chrom) for chrom in range(start, end + 1))
    if not result:
        raise ValueError("--chr did not contain any chromosome")
    return result


def _parse_gstats_extract(tokens: list[str] | None) -> tuple[str, list[str]] | None:
    if tokens is None:
        return None
    values = [str(value).strip() for value in tokens if str(value).strip()]
    if not values:
        raise ValueError("--extract requires a site file or 'range <file>'")
    if values[0].lower() == "range":
        if len(values) == 1:
            raise ValueError("--extract range requires at least one file")
        return "range", values[1:]
    return "site", values


def _iter_filter_rows(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            content = line.split("#", 1)[0].strip()
            if content:
                yield line_no, content.split()


def _read_keep_iids(path: str) -> set[str]:
    result: set[str] = set()
    for line_no, fields in _iter_filter_rows(path):
        if len(fields) != 1:
            raise ValueError(f"{path}:{line_no}: --keep expects one IID per line")
        result.add(fields[0])
    if not result:
        raise ValueError(f"{path}: --keep file contains no sample IDs")
    return result


def _parse_site_key(path: str, line_no: int, fields: list[str]) -> tuple[str, int]:
    if len(fields) == 2:
        chrom, pos_text = fields
    elif len(fields) == 1:
        token = fields[0]
        if ":" in token:
            chrom, pos_text = token.rsplit(":", 1)
        elif "_" in token:
            chrom, pos_text = token.rsplit("_", 1)
        else:
            raise ValueError(
                f"{path}:{line_no}: site must be CHR POS, CHR:POS, or CHR_POS"
            )
    else:
        raise ValueError(f"{path}:{line_no}: malformed site row")
    try:
        pos = int(pos_text)
    except ValueError as exc:
        raise ValueError(f"{path}:{line_no}: invalid position {pos_text!r}") from exc
    if pos < 0:
        raise ValueError(f"{path}:{line_no}: position must be >= 0")
    return _normalize_gstats_chrom(chrom), pos


def _read_extract_sites(paths: list[str]) -> set[tuple[str, int]]:
    sites: set[tuple[str, int]] = set()
    for path in paths:
        for line_no, fields in _iter_filter_rows(path):
            sites.add(_parse_site_key(path, line_no, fields))
    if not sites:
        raise ValueError("--extract site files contain no variants")
    return sites


def _read_extract_ranges(paths: list[str]) -> list[tuple[str, int, int]]:
    ranges: list[tuple[str, int, int]] = []
    for path in paths:
        for line_no, fields in _iter_filter_rows(path):
            if len(fields) != 3:
                raise ValueError(f"{path}:{line_no}: range expects CHR START END")
            chrom = _normalize_gstats_chrom(fields[0])
            try:
                start, end = int(fields[1]), int(fields[2])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid range coordinates") from exc
            if start < 0 or end < start:
                raise ValueError(f"{path}:{line_no}: invalid inclusive range {start}..{end}")
            ranges.append((chrom, start, end))
    if not ranges:
        raise ValueError("--extract range files contain no ranges")
    return ranges


def _resolve_gstats_selection(
    prefix: str,
    *,
    keep_path: str | None,
    extract_tokens: list[str] | None,
    chr_values: list[str] | None,
    from_bp: int | None,
    to_bp: int | None,
) -> GstatsFilterSelection:
    has_sample_filter = keep_path is not None
    has_site_filter = (
        extract_tokens is not None
        or chr_values is not None
        or from_bp is not None
        or to_bp is not None
    )
    if not has_sample_filter and not has_site_filter:
        return GstatsFilterSelection(
            sample_indices=None,
            site_indices=None,
            selected_fam=None,
            selected_bim=None,
            n_samples_total=0,
            n_sites_total=0,
        )

    fam = _read_fam_table(prefix) if has_sample_filter else None
    bim = _read_bim_table(prefix) if has_site_filter else None
    n_samples_total = 0 if fam is None else int(len(fam))
    n_sites_total = 0 if bim is None else int(len(bim))
    if fam is not None and n_samples_total == 0:
        raise ValueError("gstats input must contain at least one sample")
    if bim is not None and n_sites_total == 0:
        raise ValueError("gstats input must contain at least one variant")

    chrom_filter = _parse_gstats_chr_filter(chr_values)
    if from_bp is not None and int(from_bp) < 0:
        raise ValueError("--from-bp must be >= 0")
    if to_bp is not None and int(to_bp) < 0:
        raise ValueError("--to-bp must be >= 0")
    if from_bp is not None and to_bp is not None and int(from_bp) > int(to_bp):
        raise ValueError("--from-bp must be <= --to-bp")
    if (from_bp is not None or to_bp is not None) and (
        chrom_filter is None or len(chrom_filter) != 1
    ):
        raise ValueError("--from-bp/--to-bp require a single chromosome in --chr")

    sample_indices_raw: np.ndarray | None = None
    selected_fam: pd.DataFrame | None = None
    if has_sample_filter:
        assert fam is not None and keep_path is not None
        sample_mask = np.ones(n_samples_total, dtype=bool)
        requested_iids = _read_keep_iids(str(keep_path))
        observed_iids = set(fam["iid"].astype(str))
        missing = requested_iids - observed_iids
        if missing:
            warnings.warn(
                f"--keep: {len(missing)} sample ID(s) were not found",
                RuntimeWarning,
                stacklevel=2,
            )
        sample_mask &= fam["iid"].isin(requested_iids).to_numpy(dtype=bool)
        sample_indices_raw = np.flatnonzero(sample_mask).astype(np.int64, copy=False)
        if sample_indices_raw.size == 0:
            raise ValueError("no samples remain after applying --keep")
        selected_fam = fam.iloc[sample_indices_raw].reset_index(drop=True)

    site_indices_raw: np.ndarray | None = None
    selected_bim: pd.DataFrame | None = None
    if has_site_filter:
        assert bim is not None
        site_mask = np.ones(n_sites_total, dtype=bool)
        bim_chrom = bim["chr"].map(_normalize_gstats_chrom).to_numpy(dtype=object)
        bim_pos = bim["pos"].to_numpy(dtype=np.int64)
        if chrom_filter is not None:
            site_mask &= np.isin(bim_chrom, list(chrom_filter))
        if from_bp is not None:
            site_mask &= bim_pos >= int(from_bp)
        if to_bp is not None:
            site_mask &= bim_pos <= int(to_bp)

        extract = _parse_gstats_extract(extract_tokens)
        if extract is not None:
            mode, paths = extract
            extract_mask = np.zeros(n_sites_total, dtype=bool)
            if mode == "site":
                requested_sites = _read_extract_sites(paths)
                observed_sites = set(zip(bim_chrom.tolist(), bim_pos.tolist()))
                missing = requested_sites - observed_sites
                if missing:
                    warnings.warn(
                        f"--extract: {len(missing)} variant(s) were not found",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                extract_mask = np.fromiter(
                    (
                        (chrom, int(pos)) in requested_sites
                        for chrom, pos in zip(bim_chrom, bim_pos)
                    ),
                    dtype=bool,
                    count=n_sites_total,
                )
            else:
                ranges = _read_extract_ranges(paths)
                for chrom, start, end in ranges:
                    extract_mask |= (
                        (bim_chrom == chrom) & (bim_pos >= start) & (bim_pos <= end)
                    )
                if not bool(np.any(extract_mask)):
                    warnings.warn(
                        "--extract range: no input variant overlapped the requested ranges",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            site_mask &= extract_mask

        site_indices_raw = np.flatnonzero(site_mask).astype(np.int64, copy=False)
        if site_indices_raw.size == 0:
            raise ValueError("no variants remain after applying gstats filters")
        selected_bim = bim.iloc[site_indices_raw].reset_index(drop=True)

    return GstatsFilterSelection(
        sample_indices=sample_indices_raw,
        site_indices=site_indices_raw,
        selected_fam=selected_fam,
        selected_bim=selected_bim,
        n_samples_total=n_samples_total,
        n_sites_total=n_sites_total,
    )


def _open_text_writer(path: str):
    return open(path, "w", encoding="utf-8", buffering=8 * 1024 * 1024)


def _iter_pvar_rows(prefix: str):
    pvar_path = pvar_path_for_prefix(normalize_plink_prefix(prefix))
    columns: list[str] | None = None
    try:
        with open_text_auto(pvar_path, buffering=8 * 1024 * 1024) as handle:
            for line_no, line in enumerate(handle, start=1):
                content = line.strip()
                if not content or content.startswith("##"):
                    continue
                if content.startswith("#"):
                    columns = [token.lstrip("#").upper() for token in content.split()]
                    for required in ("CHROM", "POS"):
                        if required not in columns:
                            raise ValueError(f"PVAR header is missing {required}: {pvar_path}:{line_no}")
                    continue
                if columns is None:
                    raise ValueError(f"PVAR header is missing: {pvar_path}:{line_no}")
                fields = content.split()
                try:
                    chrom = fields[columns.index("CHROM")]
                    pos = int(fields[columns.index("POS")])
                except (IndexError, ValueError) as exc:
                    raise ValueError(f"Malformed PVAR row: {pvar_path}:{line_no}") from exc
                yield str(chrom).strip(), pos
    except OSError as exc:
        raise OSError(f"Cannot read PVAR file {pvar_path}: {exc}") from exc


def _iter_psam_rows(prefix: str):
    psam_path = f"{normalize_plink_prefix(prefix)}.psam"
    columns: list[str] | None = None
    try:
        with open(psam_path, "r", encoding="utf-8", buffering=8 * 1024 * 1024) as handle:
            for line_no, line in enumerate(handle, start=1):
                content = line.strip()
                if not content or content.startswith("##"):
                    continue
                if content.startswith("#"):
                    columns = [token.lstrip("#").upper() for token in content.split()]
                    if "IID" not in columns and "ID" not in columns:
                        raise ValueError(f"PSAM header is missing IID: {psam_path}:{line_no}")
                    continue
                fields = content.split()
                if columns is None:
                    fid_index, iid_index = (0, 1) if len(fields) >= 6 else (None, 0)
                else:
                    iid_name = "IID" if "IID" in columns else "ID"
                    fid_index = columns.index("FID") if "FID" in columns else None
                    iid_index = columns.index(iid_name)
                try:
                    iid = fields[iid_index]
                    fid = fields[fid_index] if fid_index is not None else "0"
                except IndexError as exc:
                    raise ValueError(f"Malformed PSAM row: {psam_path}:{line_no}") from exc
                yield str(fid).strip(), str(iid).strip()
    except OSError as exc:
        raise OSError(f"Cannot read PSAM file {psam_path}: {exc}") from exc


def _iter_bim_output_rows(source: str | pd.DataFrame):
    if isinstance(source, pd.DataFrame):
        for row in source.itertuples(index=False):
            yield str(row.chr).strip(), int(row.pos)
        return
    if _gstats_plink_kind(str(source)) == "pfile":
        yield from _iter_pvar_rows(str(source))
        return
    path = f"{normalize_plink_prefix(str(source))}.bim"
    with open(path, "r", encoding="utf-8", buffering=8 * 1024 * 1024) as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) < 4:
                raise ValueError(f"Malformed BIM file: {path}:{line_no}")
            yield fields[0].strip(), int(fields[3])


def _iter_fam_output_rows(source: str | pd.DataFrame):
    if isinstance(source, pd.DataFrame):
        for row in source.itertuples(index=False):
            yield str(row.fid).strip(), str(row.iid).strip()
        return
    if _gstats_plink_kind(str(source)) == "pfile":
        yield from _iter_psam_rows(str(source))
        return
    path = f"{normalize_plink_prefix(str(source))}.fam"
    with open(path, "r", encoding="utf-8", buffering=8 * 1024 * 1024) as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) < 2:
                raise ValueError(f"Malformed FAM file: {path}:{line_no}")
            yield fields[0].strip(), fields[1].strip()


def _write_site_tables_from_bim(
    bim: str | pd.DataFrame,
    *,
    outprefix: str,
    freq: np.ndarray | None = None,
    miss: np.ndarray | None = None,
    het: np.ndarray | None = None,
    progress_callback=None,
) -> list[str]:
    freq_arr = None if freq is None else np.asarray(freq, dtype=np.float32).reshape(-1)
    miss_arr = None if miss is None else np.asarray(miss, dtype=np.float32).reshape(-1)
    het_arr = None if het is None else np.asarray(het, dtype=np.float32).reshape(-1)
    expected = next(
        arr.shape[0] for arr in (freq_arr, miss_arr, het_arr) if arr is not None
    )
    for arr in (freq_arr, miss_arr, het_arr):
        if arr is not None and int(arr.shape[0]) != int(expected):
            raise ValueError("site-stat arrays have inconsistent lengths")

    if isinstance(bim, pd.DataFrame) and len(bim) != int(expected):
        raise ValueError(f"BIM/site-stat length mismatch: bim={len(bim)}, stats={expected}")
    outputs: list[str] = []
    with ExitStack() as stack:
        freq_fh = None
        miss_fh = None
        het_fh = None
        if freq_arr is not None:
            freq_path = f"{outprefix}.freq"
            freq_fh = stack.enter_context(_open_text_writer(freq_path))
            freq_fh.write("chr\tpos\tfreq\n")
            outputs.append(freq_path)
        if miss_arr is not None:
            miss_path = f"{outprefix}.lmiss"
            miss_fh = stack.enter_context(_open_text_writer(miss_path))
            miss_fh.write("chr\tpos\tmiss\n")
            outputs.append(miss_path)
        if het_arr is not None:
            het_path = f"{outprefix}.lhet"
            het_fh = stack.enter_context(_open_text_writer(het_path))
            het_fh.write("chr\tpos\thet\n")
            outputs.append(het_path)

        row_count = 0
        prog_step = 65536
        total_rows = max(1, int(expected))
        for row_idx, (chrom, pos) in enumerate(_iter_bim_output_rows(bim)):
            if row_idx >= int(expected):
                raise ValueError("BIM/site-stat length mismatch: BIM has more rows than stats")
            if freq_fh is not None:
                freq_fh.write(f"{chrom}\t{pos}\t{float(freq_arr[row_idx]):.6f}\n")
            if miss_fh is not None:
                miss_fh.write(f"{chrom}\t{pos}\t{float(miss_arr[row_idx]):.6f}\n")
            if het_fh is not None:
                het_fh.write(f"{chrom}\t{pos}\t{float(het_arr[row_idx]):.6f}\n")
            row_count += 1
            if progress_callback is not None and (row_count % prog_step == 0):
                try:
                    progress_callback(row_count, total_rows)
                except Exception:
                    pass
        if row_count != int(expected):
            raise ValueError(f"BIM/site-stat length mismatch: bim={row_count}, stats={expected}")
        if progress_callback is not None:
            try:
                progress_callback(row_count, total_rows)
            except Exception:
                pass

    return outputs


def _write_individual_tables_from_fam(
    fam: str | pd.DataFrame,
    *,
    outprefix: str,
    miss: np.ndarray | None = None,
    het: np.ndarray | None = None,
) -> list[str]:
    miss_arr = None if miss is None else np.asarray(miss, dtype=np.float32).reshape(-1)
    het_arr = None if het is None else np.asarray(het, dtype=np.float32).reshape(-1)
    expected = next(arr.shape[0] for arr in (miss_arr, het_arr) if arr is not None)
    for arr in (miss_arr, het_arr):
        if arr is not None and int(arr.shape[0]) != int(expected):
            raise ValueError("individual-stat arrays have inconsistent lengths")

    if isinstance(fam, pd.DataFrame) and len(fam) != int(expected):
        raise ValueError(f"FAM/individual-stat length mismatch: fam={len(fam)}, stats={expected}")
    outputs: list[str] = []
    with ExitStack() as stack:
        miss_fh = None
        het_fh = None
        if miss_arr is not None:
            miss_path = f"{outprefix}.imiss"
            miss_fh = stack.enter_context(_open_text_writer(miss_path))
            miss_fh.write("fid\tiid\tmiss\n")
            outputs.append(miss_path)
        if het_arr is not None:
            het_path = f"{outprefix}.ihet"
            het_fh = stack.enter_context(_open_text_writer(het_path))
            het_fh.write("fid\tiid\thet\n")
            outputs.append(het_path)

        row_count = 0
        for row_idx, (fid, iid) in enumerate(_iter_fam_output_rows(fam)):
            if row_idx >= int(expected):
                raise ValueError("FAM/individual-stat length mismatch: FAM has more rows than stats")
            if miss_fh is not None:
                miss_fh.write(f"{fid}\t{iid}\t{float(miss_arr[row_idx]):.6f}\n")
            if het_fh is not None:
                het_fh.write(f"{fid}\t{iid}\t{float(het_arr[row_idx]):.6f}\n")
            row_count += 1
        if row_count != int(expected):
            raise ValueError(f"FAM/individual-stat length mismatch: fam={row_count}, stats={expected}")

    return outputs


def _setup_pdf_matplotlib():
    import matplotlib

    matplotlib.use("Agg", force=True)
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["pdf.compression"] = 9
    import matplotlib.pyplot as plt

    return plt


def _draw_rate_hist(ax, values: np.ndarray, *, title: str, color: str, xlabel: str) -> None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    bins = np.linspace(0.0, 1.0, 31, dtype=np.float64)
    ax.hist(
        arr,
        bins=bins,
        color=color,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.8,
    )
    if arr.size > 0:
        ax.axvline(float(np.mean(arr)), color="#111827", linestyle="--", linewidth=1.1, alpha=0.9)
        txt = f"n={arr.size:,}\nmean={float(np.mean(arr)):.4f}"
    else:
        txt = "n=0"
    ax.text(
        0.98,
        0.96,
        txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color="#374151",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_title(title, fontsize=11.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(axis="y", color="#D1D5DB", alpha=0.55, linewidth=0.8)


def _plot_freq_pdf(values: np.ndarray, out_pdf: str) -> None:
    plt = _setup_pdf_matplotlib()
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    edges = _histogram_edges(arr)
    fig, ax = plt.subplots(1, 1, figsize=(7.8, 5.0))
    fig.patch.set_facecolor("white")
    ax.hist(
        arr,
        bins=edges,
        color="#4C78A8",
        alpha=0.88,
        edgecolor="white",
        linewidth=0.8,
    )
    if arr.size > 0:
        ax.axvline(float(np.mean(arr)), color="#111827", linestyle="--", linewidth=1.1, alpha=0.9)
        ax.text(
            0.98,
            0.96,
            f"site={arr.size:,}\nmean={float(np.mean(arr)):.4f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="#374151",
        )
    ax.set_title("Minor allele frequency distribution", fontsize=12)
    ax.set_xlabel("MAF")
    ax.set_ylabel("Count")
    ax.grid(axis="y", color="#D1D5DB", alpha=0.55, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_dual_rate_pdf(
    left_values: np.ndarray,
    right_values: np.ndarray,
    *,
    left_title: str,
    right_title: str,
    xlabel: str,
    out_pdf: str,
) -> None:
    plt = _setup_pdf_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.patch.set_facecolor("white")
    _draw_rate_hist(axes[0], left_values, title=left_title, color="#4C78A8", xlabel=xlabel)
    _draw_rate_hist(axes[1], right_values, title=right_title, color="#F58518", xlabel=xlabel)
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_ldsc_pdf(df: pd.DataFrame, out_pdf: str, *, window_label: str, n_samples: int) -> None:
    plt = _setup_pdf_matplotlib()
    chr_labels = df["chr"].astype(str).tolist()
    pos = pd.to_numeric(df["pos"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
    ldsc = pd.to_numeric(df["ldsc"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
    finite = np.isfinite(pos) & np.isfinite(ldsc)
    if finite.sum() == 0:
        raise ValueError("No finite LD score values found for plotting.")

    uniq_chr: list[str] = []
    seen: set[str] = set()
    for chrom in chr_labels:
        if chrom not in seen:
            seen.add(chrom)
            uniq_chr.append(chrom)

    offsets: dict[str, float] = {}
    centers: list[tuple[float, str]] = []
    cur = 0.0
    gap = 1_000_000.0
    x = np.zeros((len(df),), dtype=np.float64)
    palette = ("#4C78A8", "#E45756")
    colors = np.empty((len(df),), dtype=object)
    for chr_idx, chrom in enumerate(uniq_chr):
        idx = np.where(df["chr"].astype(str).to_numpy(dtype=object) == chrom)[0]
        if idx.size == 0:
            continue
        chr_pos = pos[idx]
        chr_min = float(np.nanmin(chr_pos))
        chr_max = float(np.nanmax(chr_pos))
        offsets[chrom] = cur - chr_min
        x[idx] = chr_pos + offsets[chrom]
        centers.append(((float(np.nanmin(x[idx])) + float(np.nanmax(x[idx]))) * 0.5, chrom))
        colors[idx] = palette[chr_idx % len(palette)]
        cur = float(np.nanmax(x[idx])) + gap

    fig, ax = plt.subplots(1, 1, figsize=(12.0, 5.2))
    fig.patch.set_facecolor("white")
    n_plot_points = int(finite.sum())
    rasterize_points = n_plot_points >= _LDSC_RASTERIZE_THRESHOLD
    ax.scatter(
        x[finite],
        ldsc[finite],
        c=np.asarray(colors[finite], dtype=object),
        s=8,
        linewidths=0.0,
        alpha=0.85,
        rasterized=rasterize_points,
    )
    ax.axhline(float(np.nanmean(ldsc[finite])), color="#111827", linestyle="--", linewidth=1.1, alpha=0.9)
    ax.set_title(f"LD score Manhattan plot ({window_label}, N={int(n_samples):,})", fontsize=12)
    ax.set_xlabel("Chromosome")
    ax.set_ylabel("LD score")
    ax.grid(axis="y", color="#D1D5DB", alpha=0.55, linewidth=0.8)
    if centers:
        ax.set_xticks([c for c, _ in centers], [lab for _, lab in centers])
    ax.text(
        0.99,
        0.97,
        f"site={n_plot_points:,}\nmean={float(np.nanmean(ldsc[finite])):.4f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color="#374151",
    )
    fig.tight_layout()
    save_kwargs = {"format": "pdf", "bbox_inches": "tight"}
    if rasterize_points:
        save_kwargs["dpi"] = _LDSC_RASTER_DPI
    fig.savefig(out_pdf, **save_kwargs)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = CliArgumentParser(
        prog="jx gstats",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx gstats -bfile geno_prefix -freq -o outdir/demo",
                "jx gstats -vcf cohort.vcf.gz -miss -het -o outdir/cohort",
                "jx gstats -file geno_prefix -ldsc 100kb -o outdir/panel",
                "jx gstats -bfile geno_prefix -ldsc 100",
            ]
        ),
        description="Genotype basic statistics: MAF / missing / heterozygosity / LD score (BED-cache first).",
    )

    geno = parser.add_argument_group("Genotype input")
    add_common_genotype_source_args(
        geno,
        include_file=True,
        include_pfile=True,
        help_profile="gstats",
    )

    stats = parser.add_argument_group("Statistics")
    stats.add_argument("-freq", action="store_true", help="Write site MAF table: <prefix>.freq and a PDF histogram.")
    stats.add_argument(
        "-miss",
        action="store_true",
        help="Write missing-rate tables: <prefix>.imiss / <prefix>.lmiss and a PDF distribution plot.",
    )

    filters = parser.add_argument_group("Input filters")
    filters.add_argument(
        "-keep", "--keep", metavar="KEEP", default=None,
        help="Keep only samples listed in file (one sample ID per line, no header).",
    )
    filters.add_argument(
        "-extract", "--extract", nargs="+", metavar="MODE_OR_FILE", default=None,
        help=(
            "Keep only listed variants. Use '--extract <file>' for site list "
            "(CHR POS or CHR:POS/CHR_POS), or '--extract range <file>' for range list "
            "(CHR START END). No header."
        ),
    )
    filters.add_argument(
        "-chr", "--chr", dest="chr_filter", nargs="+", metavar="CHR_FILTER", default=None,
        help=(
            "Keep only variants on selected chromosome(s). Supports spaces/commas and "
            "numeric ranges, e.g. '--chr 1-4,22,XY'."
        ),
    )
    filters.add_argument(
        "-from-bp", "--from-bp", dest="from_bp", type=int, default=None,
        help=(
            "Physical position range filter. Must be used with a single chromosome in --chr. "
            "Both --from-bp and --to-bp are inclusive."
        ),
    )
    filters.add_argument(
        "-to-bp", "--to-bp", dest="to_bp", type=int, default=None,
        help=(
            "Physical position range filter. Must be used with a single chromosome in --chr. "
            "Both --from-bp and --to-bp are inclusive."
        ),
    )
    stats.add_argument(
        "-het",
        action="store_true",
        help="Write heterozygosity tables: <prefix>.ihet / <prefix>.lhet and a PDF distribution plot.",
    )
    stats.add_argument(
        "-ldsc",
        nargs="?",
        const="100kb",
        default=None,
        metavar="WINDOW",
        help=(
            "Write site LD scores: <prefix>.<N>.<window>.ldsc and a Manhattan PDF. "
            "WINDOW accepts SNP count (e.g. 100), physical distance (100kb/0.1mb/100000b), "
            "or genetic distance (10cm). Default when -ldsc is given without a value: 100kb."
        ),
    )

    out = parser.add_argument_group("Output / runtime")
    add_common_runtime_args(
        out,
        out=True,
        out_default=".",
        out_help_profile="current_dir",
        thread=True,
        default_threads=max(1, int(detect_effective_threads())),
        thread_dest="threads",
        thread_help_profile="rust_auto",
        thread_aliases=("--threads", "-threads"),
        memory=True,
    )
    add_common_prefix_arg(out, default=None, help_profile="inferred_input")
    return parser


def main() -> None:
    _require_rust_backend()
    parser = build_parser()
    args = parser.parse_args()
    resolve_common_runtime(args, parser, apply_device=False)

    if not any((args.bfile, args.pfile, args.vcf, args.hmp, args.file)):
        parser.error("one genotype input is required: -bfile / -vcf / -hmp / -file")
    if sum(bool(x) for x in (args.bfile, args.pfile, args.vcf, args.hmp, args.file)) != 1:
        parser.error("provide exactly one genotype input among -bfile / -pfile / -vcf / -hmp / -file")
    if not any((bool(args.freq), bool(args.miss), bool(args.het), args.ldsc is not None)):
        parser.error("select at least one statistic: -freq / -miss / -het / -ldsc")
    if int(args.threads) <= 0:
        parser.error("--threads must be > 0")
    detected_threads = int(detect_effective_threads())
    requested_threads = int(args.threads)

    gfile, auto_prefix = determine_genotype_source(
        vcf=getattr(args, "vcf", None),
        hmp=getattr(args, "hmp", None),
        file=getattr(args, "file", None),
        bfile=getattr(args, "bfile", None),
        pfile=getattr(args, "pfile", None),
        prefix=None,
        apply_cache=False,
    )
    out_dir, outprefix, out_stem = apply_output_prefix_compat(args, auto_prefix)
    os.makedirs(out_dir, exist_ok=True)
    log_path = f"{outprefix}.gstats.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    checks: list[bool] = []
    if args.bfile or args.pfile:
        checks.append(ensure_plink_prefix_exists(logger, gfile, "Genotype PLINK prefix"))
    elif args.vcf:
        checks.append(ensure_file_exists(logger, gfile, "Genotype VCF input"))
    elif args.hmp:
        checks.append(ensure_file_exists(logger, gfile, "Genotype HMP input"))
    elif args.file:
        checks.append(ensure_file_input_exists(logger, gfile, "Genotype FILE input"))
        checks.append(ensure_file_input_site_metadata_exists(logger, gfile, "Genotype FILE site metadata"))
    if not ensure_all_true(checks):
        raise FileNotFoundError(gfile)

    ldsc_spec = _parse_ldsc_window(args.ldsc) if args.ldsc is not None else None
    run_start_ts = time.monotonic()

    if args.bfile:
        input_format = "bfile"
    elif args.pfile:
        input_format = "pfile"
    elif args.vcf:
        input_format = "vcf"
    elif args.hmp:
        input_format = "hmp"
    else:
        input_format = "file"

    config_sections: list[tuple[str, list[tuple[str, object]]]] = [
        (
            "Input",
            [
                ("Genotype", gfile),
                ("Format", input_format),
            ],
        ),
        (
            "Statistics",
            [
                ("MAF (-freq)", bool(args.freq)),
                ("Missing (-miss)", bool(args.miss)),
                ("Heterozygosity (-het)", bool(args.het)),
                ("LD score (-ldsc)", ldsc_spec.label if ldsc_spec is not None else "off"),
            ],
        ),
    ]
    filter_rows: list[tuple[str, object]] = []
    if args.keep:
        filter_rows.append(("Keep", args.keep))
    if args.extract:
        filter_rows.append(("Extract", " ".join(args.extract)))
    if args.chr_filter:
        filter_rows.append(("Chromosome", " ".join(args.chr_filter)))
    if args.from_bp is not None:
        filter_rows.append(("From BP", args.from_bp))
    if args.to_bp is not None:
        filter_rows.append(("To BP", args.to_bp))
    if filter_rows:
        config_sections.append(("Input filters", filter_rows))

    emit_cli_config_and_log(
        logger,
        module_name="GStats",
        sections=config_sections,
        args=args,
        requested_threads=int(requested_threads),
        using_threads=int(args.threads),
        detected_threads=int(detected_threads),
        include_device=False,
        include_vram_limit=False,
        output_prefix=outprefix,
        default_prog="jx gstats",
        line_max_chars=60,
    )

    has_basic_stats = bool(args.freq or args.miss or args.het)
    has_ldsc = ldsc_spec is not None
    total_tasks = int(has_basic_stats) + int(has_ldsc)

    columns = [
        Column("task", "Task", align="left", fmt="str", min_width=14, max_width=24),
        Column("samples", "Samples", align="left", fmt="int", min_width=9),
        Column("sites", "Sites", align="left", fmt="int", min_width=11),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=8, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]

    reporter = RunReporter(
        module="GStats",
        logger=logger,
        columns=columns,
        total_tasks=total_tasks,
        output_dir=out_dir,
        output_prefix=out_stem,
        log_path=log_path,
        task_unit="tasks",
        suppress_legacy_file_info=True,
        run_start_ts=run_start_ts,
        progress_mode=getattr(args, "progress", None),
    )

    task_sampled_peak_bytes: int | None = None
    run_status: str | None = None
    run_error: str | None = None

    def _sample_rss() -> int | None:
        nonlocal task_sampled_peak_bytes
        cur_rss, _ = get_process_rss_bytes()
        if cur_rss is not None:
            task_sampled_peak_bytes = (
                cur_rss if task_sampled_peak_bytes is None else max(task_sampled_peak_bytes, cur_rss)
            )
        return cur_rss

    try:
        reporter.begin_preparation()
        plink_input_path = str(gfile)
        if not (args.bfile or args.pfile):
            delim = "," if (args.file and str(gfile).lower().endswith(".csv")) else None
            t_cache = time.monotonic()
            with reporter.prep_stage("Caching genotype"):
                cache_path = prepare_cli_input_cache(
                    str(gfile),
                    snps_only=False,
                    delimiter=delim,
                    prefer_plink_for_txt=True,
                    threads=int(args.threads),
                )
            resolved_cache = detect_existing_plink_kind(str(cache_path))
            cache_kind = (
                resolved_cache[0]
                if resolved_cache is not None
                else ("pfile" if str(cache_path).lower().endswith(".pgen") else "bfile")
            )
            plink_input_path = canonical_plink_input_path(str(cache_path), cache_kind)
            cache_label = "PLINK 2 PGEN" if cache_kind == "pfile" else "PLINK BED"
            reporter.prep(
                f"Cached genotype as {cache_label}: {os.path.basename(plink_input_path)} "
                f"[{format_elapsed(time.monotonic() - t_cache)}]"
            )
        else:
            reporter.prep(f"Input ready: {os.path.basename(plink_input_path)}")

        if not ensure_plink_prefix_exists(logger, plink_input_path, "Statistics PLINK input"):
            raise FileNotFoundError(plink_input_path)

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            selection = _resolve_gstats_selection(
                plink_input_path,
                keep_path=args.keep,
                extract_tokens=args.extract,
                chr_values=args.chr_filter,
                from_bp=args.from_bp,
                to_bp=args.to_bp,
            )
        for w in caught_warnings:
            reporter.warn(str(w.message))

        if selection.selected_fam is not None:
            reporter.prep_info(
                f"Sample selection: {selection.n_samples_selected:,}/{selection.n_samples_total:,}"
            )
        if selection.selected_bim is not None:
            reporter.prep_info(
                f"Variant selection: {selection.n_sites_selected:,}/{selection.n_sites_total:,}"
            )
        selection_kwargs = {
            "sample_indices": selection.sample_indices,
            "site_indices": selection.site_indices,
        }

        basic_parts = [
            name
            for flag, name in ((args.freq, "freq"), (args.miss, "miss"), (args.het, "het"))
            if flag
        ]
        hint_tasks: list[str] = []
        if has_basic_stats:
            hint_tasks.append("+".join(basic_parts))
        if ldsc_spec is not None:
            hint_tasks.append(f"ldsc ({ldsc_spec.label})")
        if hint_tasks:
            reporter.set_column_hints({"task": hint_tasks})
        reporter.begin_tasks()

        if has_basic_stats:
            task_name = "+".join(basic_parts)
            with reporter.task(task_name) as task:
                t_task = time.monotonic()
                with task.stage("Computing genotype statistics"):
                    if args.freq and not args.miss and not args.het:
                        maf_raw, lmiss_raw, lhet_raw, n_samples = jxrs.gstats_bed_site_stats(
                            plink_input_path,
                            threads=int(args.threads),
                            **selection_kwargs,
                        )
                        imiss_raw = None
                        ihet_raw = None
                        n_sites = int(np.asarray(maf_raw).size)
                    else:
                        maf_raw, lmiss_raw, lhet_raw, imiss_raw, ihet_raw, n_samples, n_sites = (
                            jxrs.gstats_bed_joint_stats(
                                plink_input_path,
                                site_maf=bool(args.freq),
                                site_miss=bool(args.miss),
                                site_het=bool(args.het),
                                individual_miss=bool(args.miss),
                                individual_het=bool(args.het),
                                threads=int(args.threads),
                                **selection_kwargs,
                            )
                        )
                site_stats = {
                    "maf": None if maf_raw is None else np.asarray(maf_raw, dtype=np.float32).reshape(-1),
                    "miss": None if lmiss_raw is None else np.asarray(lmiss_raw, dtype=np.float32).reshape(-1),
                    "het": None if lhet_raw is None else np.asarray(lhet_raw, dtype=np.float32).reshape(-1),
                    "n_samples": int(n_samples),
                }
                individual_stats = {
                    "miss": None if imiss_raw is None else np.asarray(imiss_raw, dtype=np.float32).reshape(-1),
                    "het": None if ihet_raw is None else np.asarray(ihet_raw, dtype=np.float32).reshape(-1),
                    "n_sites": int(n_sites),
                }

                with task.stage("Writing tables"):
                    _write_site_tables_from_bim(
                        selection.selected_bim
                        if selection.selected_bim is not None
                        else plink_input_path,
                        outprefix=outprefix,
                        freq=site_stats["maf"] if args.freq else None,
                        miss=site_stats["miss"] if args.miss else None,
                        het=site_stats["het"] if args.het else None,
                        progress_callback=lambda d, t: task.progress(d, t, stage="Writing tables"),
                    )
                    if args.miss or args.het:
                        _write_individual_tables_from_fam(
                            selection.selected_fam
                            if selection.selected_fam is not None
                            else plink_input_path,
                            outprefix=outprefix,
                            miss=individual_stats["miss"] if args.miss else None,
                            het=individual_stats["het"] if args.het else None,
                        )
                with task.stage("Plotting"):
                    if args.freq:
                        assert site_stats["maf"] is not None
                        freq_path = f"{outprefix}.freq"
                        freq_pdf = f"{outprefix}.freq.pdf"
                        _plot_freq_pdf(np.asarray(site_stats["maf"], dtype=np.float64), freq_pdf)
                        task.artifact(freq_path, "MAF table")
                        task.artifact(freq_pdf, "MAF plot")
                    if args.miss:
                        miss_pdf = f"{outprefix}.miss.pdf"
                        _plot_dual_rate_pdf(
                            np.asarray(individual_stats["miss"], dtype=np.float64),
                            np.asarray(site_stats["miss"], dtype=np.float64),
                            left_title="Individual missing rate",
                            right_title="Locus missing rate",
                            xlabel="Missing rate",
                            out_pdf=miss_pdf,
                        )
                        task.artifact(f"{outprefix}.imiss", "Missing table")
                        task.artifact(f"{outprefix}.lmiss", "Missing table")
                        task.artifact(miss_pdf, "Missing plot")
                    if args.het:
                        het_pdf = f"{outprefix}.het.pdf"
                        _plot_dual_rate_pdf(
                            np.asarray(individual_stats["het"], dtype=np.float64),
                            np.asarray(site_stats["het"], dtype=np.float64),
                            left_title="Individual heterozygosity rate",
                            right_title="Locus heterozygosity rate",
                            xlabel="Heterozygosity rate",
                            out_pdf=het_pdf,
                        )
                        task.artifact(f"{outprefix}.ihet", "Heterozygosity table")
                        task.artifact(f"{outprefix}.lhet", "Heterozygosity table")
                        task.artifact(het_pdf, "Heterozygosity plot")

                rss_now = _sample_rss()
                task.result(
                    task=task_name,
                    samples=int(n_samples),
                    sites=int(n_sites),
                    time_s=max(0.0, time.monotonic() - t_task),
                    rss_bytes=rss_now,
                )

        if ldsc_spec is not None:
            ld_task_name = f"ldsc ({ldsc_spec.label})"
            with reporter.task(ld_task_name) as task:
                t_task = time.monotonic()
                bim_df = (
                    selection.selected_bim
                    if selection.selected_bim is not None
                    else _read_bim_table(plink_input_path)
                )
                with task.stage("Computing LD scores"):
                    m_raw, ld_raw, ld_n_samples = jxrs.gstats_bed_ldscore(
                        plink_input_path,
                        str(ldsc_spec.kind),
                        float(ldsc_spec.value),
                        threads=int(args.threads),
                        **selection_kwargs,
                    )
                ld_df = bim_df.copy()
                m_arr = np.asarray(m_raw, dtype=np.int64).reshape(-1)
                ld_arr = np.asarray(ld_raw, dtype=np.float64).reshape(-1)
                if len(ld_df) != int(m_arr.shape[0]) or len(ld_df) != int(ld_arr.shape[0]):
                    raise ValueError(
                        f"BIM/ldscore length mismatch: bim={len(ld_df)}, M={int(m_arr.shape[0])}, ldsc={int(ld_arr.shape[0])}"
                    )
                ld_df["M"] = m_arr
                ld_df["ldsc"] = ld_arr
                ld_path = f"{outprefix}.{int(ld_n_samples)}.{ldsc_spec.label}.ldsc"
                ld_pdf = f"{ld_path}.pdf"
                with task.stage("Writing LD-score table"):
                    ld_df.to_csv(ld_path, sep="\t", index=False, float_format="%.6f")
                with task.stage("Plotting LD scores"):
                    _plot_ldsc_pdf(ld_df, ld_pdf, window_label=ldsc_spec.label, n_samples=int(ld_n_samples))
                task.artifact(ld_path, "LD-score table")
                task.artifact(ld_pdf, "LD-score plot")
                rss_now = _sample_rss()
                task.result(
                    task=ld_task_name,
                    samples=int(ld_n_samples),
                    sites=int(len(ld_df)),
                    time_s=max(0.0, time.monotonic() - t_task),
                    rss_bytes=rss_now,
                )
    except KeyboardInterrupt:
        run_status = "CANCELLED"
        run_error = "Interrupted by user (Ctrl+C)"
        raise
    except Exception as exc:
        run_status = "FAILED"
        run_error = str(exc) or exc.__class__.__name__
        raise
    finally:
        reporter.finish(
            status=run_status,
            error=run_error,
            extra_stats=build_rss_stats(task_sampled_peak_bytes=task_sampled_peak_bytes),
        )


if __name__ == "__main__":
    from janusx.script._common.interrupt import install_interrupt_handlers

    install_interrupt_handlers()
    main()
