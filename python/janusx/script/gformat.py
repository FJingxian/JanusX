# -*- coding: utf-8 -*-
"""
JanusX: Genotype format converter (gformat)

Supported inputs
----------------
- `-vcf/--vcf`    : VCF / VCF.GZ genotype file
- `-hmp/--hmp`    : HMP / HMP.GZ genotype file
- `-bfile/--bfile`: PLINK BED prefix (.bed/.bim/.fam)
- `-pfile/--pfile`: PLINK 2 PGEN prefix (.pgen/.pvar/.psam)
- `-file/--file`  : text / npy genotype matrix or prefix

Supported outputs
-----------------
- `-fmt bfile` : PLINK BED/BIM/FAM
- `-fmt pfile` : PLINK 2 PGEN/PVAR/PSAM (native hard-call mode 0x10)
- `-fmt vcf`   : bgzipped VCF
- `-fmt hmp`   : gzipped HapMap text (.hmp.gz)
- `-fmt txt`   : `prefix.txt` + `prefix.id` + `prefix.site`
- `-fmt npy`   : `prefix.npy` + `prefix.id` + `prefix.site`

Default output format is BED (`-fmt bfile`) when `-fmt` is omitted.

Notes
-----
- `-file` inputs must carry sibling `prefix.id`.
- `-file -> vcf/hmp/bfile/pfile` requires real site metadata via `prefix.bsite`/`prefix.site` or `prefix.bim`.
- `txt/npy` outputs always write headerless `prefix.site` as four columns:
  `CHR POS REF ALT`.
"""

from __future__ import annotations

import argparse
import os
import socket
import time
import re
import gzip
import shutil
import itertools
from threading import Lock
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from janusx.gfreader import (
    convert_genotypes,
    inspect_genotype_file,
    load_bed_2bit_packed,
    load_genotype_chunks,
    prepare_bed_logic_keep_mask,
    prepare_bed_logic_meta_selected,
    SiteInfo,
)
from janusx.janusx import (
    VcfChunkReader,
    HmpChunkReader,
    TxtChunkReader,
    count_vcf_snps,
    count_hmp_snps,
)
from ._common.outprefix import apply_output_prefix_compat
from janusx._plink import (
    is_pgen_source,
    normalize_plink_prefix,
    open_text_auto,
    pvar_path_for_prefix,
)
from janusx.gfreader.gfreader import (
    HmpStreamWriter,
    PgenStreamWriter,
    PlinkStreamWriter,
    VcfStreamWriter,
    _infer_format_from_out,
    _is_pgen_prefix,
    _resolve_input,
    _to_i8_snp_major,
)

try:
    from janusx.janusx import bed_packed_ld_prune_maf_priority as _bed_packed_ld_prune_maf_priority
except Exception:
    _bed_packed_ld_prune_maf_priority = None

try:
    from janusx.janusx import bed_fam_founder_indices as _bed_fam_founder_indices
except Exception:
    _bed_fam_founder_indices = None

try:
    from janusx.janusx import bed_prune_to_plink_rust as _bed_prune_to_plink_rust
except Exception:
    _bed_prune_to_plink_rust = None

try:
    from janusx.janusx import bed_prune_mask_to_plink_rust as _bed_prune_mask_to_plink_rust
except Exception:
    _bed_prune_mask_to_plink_rust = None

try:
    from janusx.janusx import bed_prune_selected_to_plink_rust as _bed_prune_selected_to_plink_rust
except Exception:
    _bed_prune_selected_to_plink_rust = None

try:
    from janusx.janusx import scan_plink_selected_snp_indices_from_bim_rust as _scan_plink_selected_snp_indices_from_bim_rust
except Exception:
    _scan_plink_selected_snp_indices_from_bim_rust = None

try:
    from janusx.janusx import bed_filter_to_plink_rust as _bed_filter_to_plink_rust
except Exception:
    _bed_filter_to_plink_rust = None

try:
    from janusx.janusx import packed_prune_kernel_stats as _packed_prune_kernel_stats
except Exception:
    _packed_prune_kernel_stats = None

from ._common.config_render import emit_cli_config_and_log
from ._common.cli_args import (
    add_common_genotype_source_args,
    add_common_prefix_arg,
    add_common_runtime_args,
    resolve_common_runtime,
)
from ._common.genoio import (
    GENOTYPE_TEXT_SUFFIXES,
    build_prefix_candidates,
    determine_genotype_source_from_args as determine_genotype_source,
    discover_id_sidecar_path,
    discover_site_path,
    output_prefix_from_path,
    write_id_file,
    write_site_file,
)
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.log import get_log_path, setup_logging
from ._common.pathcheck import (
    ensure_all_true,
    ensure_file_exists,
    ensure_file_input_exists,
    format_output_display,
    format_path_for_display,
    ensure_plink_prefix_exists,
)
from ._common.progress import _emit_to_file_handlers
from ._common.reporting import (
    Column,
    RunReporter,
    build_rss_stats,
    get_process_rss_bytes,
)
from ._common.genocache import configure_genotype_cache_from_out
from ._common.threads import (
    apply_blas_thread_env,
    detect_effective_threads,
    format_requested_thread_usage,
)


def _normalize_chr_key(chrom: str) -> str:
    s = str(chrom).strip()
    if s.lower().startswith("chr"):
        s = s[3:]
    s = s.strip().upper()
    if s == "M":
        return "MT"
    return s


def _split_tokens(line: str) -> list[str]:
    return [x for x in re.split(r"[,\s]+", line.strip()) if x]


_SIMPLE_SNP_ALLELES = frozenset({"A", "C", "G", "T"})


def _normalize_site_allele(value: object) -> str:
    return str(value).strip().upper()


def _normalize_snp_name_template(value: object | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        raise ValueError("--snp-name cannot be empty.")
    if any(ch.isspace() for ch in text):
        raise ValueError("--snp-name cannot contain whitespace.")
    has_brace_chr = "{chr}" in text
    has_brace_pos = "{pos}" in text
    if has_brace_chr or has_brace_pos:
        if not (has_brace_chr and has_brace_pos):
            raise ValueError("--snp-name must contain both {chr} and {pos}.")
        return text
    if "chr" not in text or "pos" not in text:
        raise ValueError("--snp-name must contain both chr and pos placeholders.")
    return text


def _format_snp_name(template: str, chrom: object, pos: object) -> str:
    chrom_s = str(chrom).strip()
    try:
        pos_s = str(int(pos))
    except Exception:
        pos_s = str(pos).strip()
    if "{chr}" in template or "{pos}" in template:
        return template.replace("{chr}", chrom_s).replace("{pos}", pos_s)
    return template.replace("chr", chrom_s).replace("pos", pos_s)


def _rename_sites_for_snp_name(
    sites: Sequence[SiteInfo],
    snp_name_template: str | None,
) -> list[SiteInfo]:
    if snp_name_template is None:
        return list(sites)
    out: list[SiteInfo] = []
    for site in sites:
        try:
            pos_i = int(site.pos)
        except Exception:
            pos_i = int(float(site.pos))
        out.append(
            SiteInfo(
                str(site.chrom),
                pos_i,
                _format_snp_name(snp_name_template, site.chrom, pos_i),
                str(site.ref_allele),
                str(site.alt_allele),
            )
        )
    return out


def _iter_snp_named_chunks(
    chunks: Iterator[tuple[np.ndarray, list[SiteInfo]]],
    snp_name_template: str | None,
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    if snp_name_template is None:
        yield from chunks
        return
    for geno, sites in chunks:
        yield geno, _rename_sites_for_snp_name(sites, snp_name_template)


def _rewrite_plink_bim_snp_names(prefix: str, snp_name_template: str | None) -> None:
    if snp_name_template is None:
        return
    bim_path = f"{normalize_plink_prefix(str(prefix))}.bim"
    tmp_path = f"{bim_path}.jxsnprename.tmp"
    with open(bim_path, "r", encoding="utf-8", errors="replace") as fr, open(
        tmp_path, "w", encoding="utf-8"
    ) as fw:
        for line_no, line in enumerate(fr, start=1):
            tok = _split_tokens(line)
            if len(tok) < 6:
                raise ValueError(
                    f"Invalid BIM row at {bim_path}:{line_no} while applying --snp-name."
                )
            chrom = str(tok[0])
            pos = int(float(tok[3]))
            tok[1] = _format_snp_name(snp_name_template, chrom, pos)
            fw.write("\t".join(tok) + "\n")
    os.replace(tmp_path, bim_path)


def _simple_snp_only_requested(*, snps_only: bool, biallelic_only: bool) -> bool:
    # `--biallelic-only` is a historical flag name. The intended behavior here is
    # to keep only simple single-base A/C/G/T sites.
    return bool(snps_only) or bool(biallelic_only)


def _site_is_biallelic(site: SiteInfo) -> bool:
    ref_allele = _normalize_site_allele(site.ref_allele)
    alt_allele = _normalize_site_allele(site.alt_allele)
    if (
        not ref_allele
        or not alt_allele
        or ref_allele == "."
        or alt_allele == "."
        or "," in ref_allele
        or "," in alt_allele
    ):
        return False
    return ref_allele != alt_allele


def _site_is_simple_snp(site: SiteInfo) -> bool:
    if not _site_is_biallelic(site):
        return False
    ref_allele = _normalize_site_allele(site.ref_allele)
    alt_allele = _normalize_site_allele(site.alt_allele)
    return (
        len(ref_allele) == 1
        and len(alt_allele) == 1
        and ref_allele in _SIMPLE_SNP_ALLELES
        and alt_allele in _SIMPLE_SNP_ALLELES
    )


def _apply_site_type_filters(
    geno: np.ndarray,
    sites: Sequence[SiteInfo],
    *,
    snps_only: bool,
    biallelic_only: bool,
) -> tuple[np.ndarray, list[SiteInfo]]:
    if not _simple_snp_only_requested(
        snps_only=bool(snps_only),
        biallelic_only=bool(biallelic_only),
    ):
        return np.asarray(geno), list(sites)

    keep_idx: list[int] = []
    keep_sites: list[SiteInfo] = []
    for i, site in enumerate(sites):
        if _site_is_simple_snp(site):
            keep_idx.append(i)
            keep_sites.append(site)

    arr = np.asarray(geno)
    if len(keep_idx) == len(sites):
        return arr, list(sites)
    if len(keep_idx) == 0:
        if arr.ndim == 2:
            return np.empty((0, arr.shape[1]), dtype=arr.dtype), []
        return np.empty((0, 0), dtype=np.float32), []
    return np.ascontiguousarray(arr[keep_idx]), keep_sites


def _log_status_file_only(logger, message: str) -> None:
    if not _emit_to_file_handlers(logger, 20, str(message)):
        logger.info(str(message))


class _ChromPruneTaskBridge:
    """Thread-safe aggregator mapping per-chromosome LD prune callbacks to a single RunReporter task."""

    def __init__(self, task, total_hint: int | None = None) -> None:
        self._task = task
        self._lock = Lock()
        self._states: dict[int, tuple[int, int]] = {}
        self._total_hint = int(total_hint) if (total_hint is not None and int(total_hint) > 0) else 0

    @staticmethod
    def _label(chrom: str) -> str:
        c = str(chrom).strip()
        if not c:
            return "LD prune"
        if c.lower().startswith("chr"):
            return f"LD prune ({c})"
        return f"LD prune (chr{c})"

    def update(
        self,
        block_idx: int,
        chrom: str,
        done: int,
        total: int,
        finished: bool,
    ) -> None:
        bidx = int(block_idx)
        tot = int(max(1, total))
        d = int(tot if finished else min(max(0, done), tot))
        with self._lock:
            self._states[bidx] = (d, tot)
            sum_done = sum(v[0] for v in self._states.values())
            sum_tot = max(self._total_hint, sum(v[1] for v in self._states.values()), 1)
            self._task.progress(
                min(sum_done, sum_tot),
                sum_tot,
                stage=self._label(chrom),
                kind="determinate",
            )


def _save_genotype_streaming_reported(
    out: str,
    sample_ids: Sequence[str],
    chunks,
    *,
    fmt: str = "auto",
    flush_every_chunks: int = 20,
    total_snps: int | None = None,
    task=None,
    stage: str = "Writing",
) -> int:
    if fmt not in ("auto", "vcf", "hmp", "plink", "pgen"):
        raise ValueError("fmt must be one of: auto, vcf, hmp, plink, pgen")
    sids = [str(s) for s in sample_ids]
    if not sids:
        raise ValueError("sample_ids is empty")
    eff_fmt = _infer_format_from_out(out) if fmt == "auto" else fmt
    if eff_fmt == "plink":
        writer = PlinkStreamWriter(str(out), sids, None)
    elif eff_fmt == "pgen":
        writer = PgenStreamWriter(str(out), sids)
    elif eff_fmt == "hmp":
        writer = HmpStreamWriter(str(out), sids)
    else:
        writer = VcfStreamWriter(str(out), sids)

    written = 0
    chunk_idx = 0
    if task is not None:
        if total_snps is not None and int(total_snps) > 0:
            task.progress(0, int(total_snps), stage=stage, kind="determinate")
        else:
            task.begin_stage(stage)
    try:
        for geno_chunk, sites in chunks:
            gi8 = _to_i8_snp_major(geno_chunk)
            sites_list = list(sites)
            writer.write_chunk(gi8, sites_list)
            written += len(sites_list)
            if task is not None and total_snps is not None and int(total_snps) > 0:
                task.progress(
                    min(written, int(total_snps)),
                    int(total_snps),
                    stage=stage,
                    kind="determinate",
                )
            chunk_idx += 1
            if flush_every_chunks > 0 and (chunk_idx % flush_every_chunks == 0):
                writer.flush()
    finally:
        writer.close()
    return written


def _write_text_output_reported(
    out_path: str,
    sample_ids: Sequence[str],
    chunks: Iterator[tuple[np.ndarray, Sequence[SiteInfo]]],
    *,
    total_sites: int | None,
    task=None,
    reporter=None,
) -> int:
    prefix = output_prefix_from_path(out_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    write_id_file(f"{prefix}.id", sample_ids)
    written = 0
    if task is not None:
        if total_sites is not None and int(total_sites) > 0:
            task.progress(0, int(total_sites), stage="Writing TXT", kind="determinate")
        else:
            task.begin_stage("Writing TXT")
    with open(out_path, "w", encoding="utf-8") as fw, open(
        f"{prefix}.site", "w", encoding="utf-8"
    ) as fsite:
        for block, sites in chunks:
            arr = np.asarray(block, dtype=np.float32)
            np.savetxt(fw, arr, fmt="%.6g", delimiter="\t")
            write_site_file(fsite, sites)
            written += int(arr.shape[0])
            if task is not None and total_sites is not None and int(total_sites) > 0:
                task.progress(
                    min(written, int(total_sites)),
                    int(total_sites),
                    stage="Writing TXT",
                    kind="determinate",
                )
    if total_sites is not None and written != int(total_sites) and reporter is not None:
        reporter.warn(
            f"Written site count mismatch for text output: {written} vs {total_sites}. "
            f"Kept written rows={written}."
        )
    return written


def _write_npy_output_reported(
    out_path: str,
    sample_ids: Sequence[str],
    chunks: Iterable[tuple[np.ndarray, Sequence[SiteInfo]]],
    *,
    total_sites: int,
    task=None,
    reporter=None,
) -> int:
    prefix = output_prefix_from_path(out_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out_mm = np.lib.format.open_memmap(
        out_path,
        mode="w+",
        dtype=np.float32,
        shape=(int(total_sites), len(sample_ids)),
    )
    offset = 0
    write_id_file(f"{prefix}.id", sample_ids)
    if task is not None:
        if int(total_sites) > 0:
            task.progress(0, int(total_sites), stage="Writing NPY", kind="determinate")
        else:
            task.begin_stage("Writing NPY")
    with open(f"{prefix}.site", "w", encoding="utf-8") as fsite:
        for block, sites in chunks:
            arr = np.asarray(block, dtype=np.float32)
            n_rows = int(arr.shape[0])
            out_mm[offset : offset + n_rows, :] = arr
            write_site_file(fsite, sites)
            offset += n_rows
            if task is not None and int(total_sites) > 0:
                task.progress(
                    min(offset, int(total_sites)),
                    int(total_sites),
                    stage="Writing NPY",
                    kind="determinate",
                )
    out_mm.flush()
    expected = int(total_sites)
    if offset != expected:
        if offset < expected:
            if reporter is not None:
                reporter.warn(
                    f"Written site count mismatch for npy output: {offset} vs {total_sites}. "
                    f"Adjusting output shape to written rows={offset}."
                )
            tmp_out = f"{out_path}.tmp"
            fixed_mm = np.lib.format.open_memmap(
                tmp_out,
                mode="w+",
                dtype=np.float32,
                shape=(int(offset), len(sample_ids)),
            )
            if offset > 0:
                fixed_mm[:, :] = out_mm[:offset, :]
            fixed_mm.flush()
            del fixed_mm
            del out_mm
            os.replace(tmp_out, out_path)
        else:
            raise RuntimeError(
                f"Written site count exceeded allocated NPY shape: {offset} > {expected}"
            )
    return offset


def _register_gformat_artifacts(task, out_fmt: str, out_prefix: str, out_path: str) -> None:
    if out_fmt == "bfile":
        paths = [f"{out_prefix}.bed", f"{out_prefix}.bim", f"{out_prefix}.fam"]
    elif out_fmt == "pfile":
        paths = [f"{out_prefix}.pgen", f"{out_prefix}.pvar", f"{out_prefix}.psam"]
    elif out_fmt in {"vcf", "hmp"}:
        paths = [out_path]
    else:
        base = output_prefix_from_path(out_path)
        paths = [out_path, f"{base}.id", f"{base}.site"]
    for p in paths:
        if os.path.exists(p):
            task.artifact(p, kind="genotype")


def _parse_int_token(token: str, name: str) -> int:
    t = str(token).strip()
    if t == "":
        raise ValueError(f"Empty integer token for {name}.")
    try:
        return int(float(t))
    except Exception as e:
        raise ValueError(f"Invalid integer token for {name}: {token}") from e


def _parse_site_token(token: str) -> tuple[str, int]:
    t = str(token).strip()
    if t == "":
        raise ValueError("Empty site token in --extract file.")
    if ":" in t:
        c, p = t.split(":", 1)
        return _normalize_chr_key(c), _parse_int_token(p, "site position")
    if "_" in t:
        c, p = t.split("_", 1)
        return _normalize_chr_key(c), _parse_int_token(p, "site position")
    raise ValueError(
        f"Unsupported site token '{token}'. Use CHR:POS / CHR_POS, or two columns: CHR POS."
    )


def _read_keep_samples(path: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            tok = _split_tokens(s)
            if not tok:
                continue
            sid = str(tok[0]).strip()
            if sid and sid not in seen:
                seen.add(sid)
                out.append(sid)
    if not out:
        raise ValueError(f"--keep file is empty or invalid: {path}")
    return out


def _select_keep_samples_from_fam(prefix: str, keep_file: str) -> list[str]:
    """
    Build keep-sample IDs in FAM/PSAM order (PLINK-compatible ordering).
    """
    keep_list = _read_keep_samples(str(keep_file))
    keep_set = set(keep_list)
    if _is_pgen_prefix(str(prefix)):
        sample_ids, _ = inspect_genotype_file(str(prefix))
        out = [str(sid) for sid in sample_ids if str(sid) in keep_set]
        if not out:
            miss_preview = ", ".join(keep_list[:10])
            raise ValueError(f"--keep selected 0 samples. Missing examples: {miss_preview}")
        return out

    out: list[str] = []
    fam_path = f"{normalize_plink_prefix(str(prefix))}.fam"
    with open(fam_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            tok = s.split()
            if len(tok) < 2:
                continue
            sid = str(tok[1]).strip()
            if sid and sid in keep_set:
                out.append(sid)
    if len(out) == 0:
        miss_preview = ", ".join(keep_list[:10])
        raise ValueError(f"--keep selected 0 samples. Missing examples: {miss_preview}")
    return out


def _read_extract_sites(path: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            tok = _split_tokens(s)
            if not tok:
                continue
            if len(tok) == 1:
                key = _parse_site_token(tok[0])
            else:
                key = (_normalize_chr_key(tok[0]), _parse_int_token(tok[1], "site position"))
            if key not in seen:
                seen.add(key)
                out.append(key)
    if not out:
        raise ValueError(f"--extract file is empty or invalid: {path}")
    return out


def _read_extract_ranges(path: str) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            tok = _split_tokens(s)
            if not tok:
                continue
            if len(tok) == 1:
                c, p = _parse_site_token(tok[0])
                out.append((c, p, p))
                continue
            if len(tok) == 2:
                c = _normalize_chr_key(tok[0])
                p = _parse_int_token(tok[1], "range position")
                out.append((c, p, p))
                continue
            c = _normalize_chr_key(tok[0])
            a = _parse_int_token(tok[1], "range start")
            b = _parse_int_token(tok[2], "range end")
            start, end = (a, b) if a <= b else (b, a)
            out.append((c, start, end))
    if not out:
        raise ValueError(f"--extract range file is empty or invalid: {path}")
    return out


def _parse_extract_arg(values: list[str] | None) -> tuple[str | None, str | None]:
    if not values:
        return None, None
    parts = [str(v).strip() for v in values if str(v).strip()]
    if len(parts) == 1:
        return "sites", parts[0]
    if len(parts) == 2 and parts[0].lower() == "range":
        return "range", parts[1]
    raise ValueError("Invalid --extract usage. Use '--extract <file>' or '--extract range <file>'.")


def _expand_chr_selector(tokens: list[str] | None) -> set[str]:
    if not tokens:
        return set()
    out: set[str] = set()
    for tok in tokens:
        for part in str(tok).split(","):
            p = part.strip()
            if not p:
                continue
            if "-" in p:
                left, right = p.split("-", 1)
                left = left.strip()
                right = right.strip()
                if left.isdigit() and right.isdigit():
                    a = int(left)
                    b = int(right)
                    if a > b:
                        raise ValueError(f"Invalid --chr range: {p}")
                    for k in range(a, b + 1):
                        out.add(_normalize_chr_key(str(k)))
                    continue
            out.add(_normalize_chr_key(p))
    return out


@dataclass
class SiteFilterSpec:
    chr_keys: set[str] | None = None
    bp_min: int | None = None
    bp_max: int | None = None
    exact_sites: set[tuple[str, int]] | None = None
    ranges: list[tuple[str, int, int]] | None = None

    def active(self) -> bool:
        return bool(self.chr_keys) or self.bp_min is not None or self.bp_max is not None or bool(self.exact_sites) or bool(self.ranges)


@dataclass
class PruneSpec:
    window_variants: int | None
    window_bp: int | None
    step_variants: int
    r2_threshold: float

    def label(self) -> str:
        if self.window_bp is not None:
            return (
                f"window={int(self.window_bp)}bp, "
                f"step={int(self.step_variants)}, r2={float(self.r2_threshold):.4f}"
            )
        return (
            f"window={int(self.window_variants or 0)} variants, "
            f"step={int(self.step_variants)}, r2={float(self.r2_threshold):.4f}"
        )


def _parse_prune_window(token: str) -> tuple[int | None, int | None]:
    t = str(token).strip().lower()
    if t == "":
        raise ValueError("Empty prune window token.")
    # PLINK-compatible syntax: a bare number is a variant-count window.
    # Use explicit kb/bp suffixes for physical-position windows.
    if t.endswith("kb"):
        v = float(t[:-2].strip())
        if not np.isfinite(v) or v <= 0:
            raise ValueError(f"Invalid prune window (kb): {token}")
        return None, int(max(1, round(v * 1000.0)))
    if t.endswith("bp"):
        v = float(t[:-2].strip())
        if not np.isfinite(v) or v <= 0:
            raise ValueError(f"Invalid prune window (bp): {token}")
        return None, int(max(1, round(v)))
    v = float(t)
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f"Invalid prune window: {token}")
    if abs(v - round(v)) > 1e-9:
        raise ValueError(
            f"Invalid prune window: {token}. Use an integer variant count, "
            "or add kb/bp suffix for a physical window."
        )
    return int(max(1, round(v))), None


def _parse_prune_args(values: list[str] | None) -> PruneSpec | None:
    if values is None:
        return None
    if len(values) != 3:
        raise ValueError(
            "Invalid --prune usage. Expected 3 values: "
            "--prune <window size['kb']> <step size (variant ct)> <r^2 threshold>"
        )
    w_var, w_bp = _parse_prune_window(values[0])
    step = int(float(str(values[1]).strip()))
    if step <= 0:
        raise ValueError(f"--prune step must be > 0, got {values[1]!r}")
    r2 = float(str(values[2]).strip())
    if (not np.isfinite(r2)) or (r2 <= 0.0) or (r2 > 1.0):
        raise ValueError(f"--prune r^2 threshold must be in (0, 1], got {values[2]!r}")
    return PruneSpec(
        window_variants=w_var,
        window_bp=w_bp,
        step_variants=int(step),
        r2_threshold=float(r2),
    )


def _env_truthy(name: str, default: str = "0") -> bool:
    v = str(os.getenv(name, default)).strip().lower()
    return v in {"1", "true", "yes", "y", "on"}


def _rust_convert_fastpath_enabled() -> bool:
    raw = str(os.getenv("JANUSX_GFORMAT_CONVERT_DIRECT", "1")).strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _resolve_max_output_sites_env() -> int | None:
    raw = os.getenv("JX_GFORMAT_MAX_OUTPUT_SITES")
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in {"", "none", "off", "false", "disable", "disabled"}:
        return None
    try:
        value = int(text)
    except Exception as e:
        raise ValueError(
            "JX_GFORMAT_MAX_OUTPUT_SITES must be a non-negative integer "
            "(0 disables variant-row output)."
        ) from e
    if value < 0:
        raise ValueError("JX_GFORMAT_MAX_OUTPUT_SITES must be >= 0.")
    return int(value)


def _resolve_prune_mask_mmap_window_mb() -> int | None:
    raw = os.getenv("JX_GFORMAT_PRUNE_MASK_MMAP_WINDOW_MB")
    if raw is None:
        return 128
    text = str(raw).strip().lower()
    if text in {"", "none", "off", "false", "disable", "disabled", "full"}:
        return None
    try:
        value = int(text)
    except Exception as e:
        raise ValueError(
            "JX_GFORMAT_PRUNE_MASK_MMAP_WINDOW_MB must be a positive integer "
            "or one of none/off/full."
        ) from e
    if value <= 0:
        raise ValueError("JX_GFORMAT_PRUNE_MASK_MMAP_WINDOW_MB must be > 0 when set.")
    return int(value)


def _inspect_plink_prefix_light(prefix: str) -> tuple[list[str], int]:
    p = str(prefix)
    is_pgen = _is_pgen_prefix(p)
    p = normalize_plink_prefix(p)
    if is_pgen:
        sample_ids, n_sites = inspect_genotype_file(f"{p}.pgen")
        return [str(sid) for sid in sample_ids], int(n_sites)

    fam_path = f"{p}.fam"
    bim_path = f"{p}.bim"

    sample_ids: list[str] = []
    with open(fam_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            tok = _split_tokens(s)
            if not tok:
                continue
            sample_ids.append(str(tok[1] if len(tok) >= 2 else tok[0]))
    if not sample_ids:
        raise ValueError(f"No samples found in FAM: {fam_path}")

    n_sites = 0
    last = b""
    with open(bim_path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            n_sites += chunk.count(b"\n")
            last = chunk[-1:]
    if last and last != b"\n":
        n_sites += 1
    if n_sites <= 0:
        raise ValueError(f"No variants found in BIM: {bim_path}")
    return sample_ids, int(n_sites)


def _site_passes(site: SiteInfo, flt: SiteFilterSpec) -> bool:
    c = _normalize_chr_key(str(site.chrom))
    p = int(site.pos)
    if flt.chr_keys and c not in flt.chr_keys:
        return False
    if flt.bp_min is not None and p < int(flt.bp_min):
        return False
    if flt.bp_max is not None and p > int(flt.bp_max):
        return False
    if flt.exact_sites and (c, p) not in flt.exact_sites:
        return False
    if flt.ranges:
        matched = False
        for rc, rs, re in flt.ranges:
            if c == rc and int(rs) <= p <= int(re):
                matched = True
                break
        if not matched:
            return False
    return True


def _prepare_direct_filter_expr(
    *,
    snp_sites: list[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    chr_keys: set[str] | None,
    bp_min: int | None,
    bp_max: int | None,
    ranges: list[tuple[str, int, int]] | None,
) -> tuple[
    set[tuple[str, int]] | None,
    tuple[str, int, int] | None,
    set[str] | None,
    int | None,
    int | None,
    list[tuple[str, int, int]] | None,
]:
    site_set: set[tuple[str, int]] | None = None
    if snp_sites:
        site_set = set((_normalize_chr_key(c), int(p)) for c, p in snp_sites)

    bim_norm: tuple[str, int, int] | None = None
    if bim_range is not None:
        bim_norm = (_normalize_chr_key(str(bim_range[0])), int(bim_range[1]), int(bim_range[2]))

    chr_set: set[str] | None = None
    if chr_keys:
        chr_set = set(_normalize_chr_key(c) for c in chr_keys)

    ranges_norm: list[tuple[str, int, int]] | None = None
    if ranges:
        ranges_norm = [(_normalize_chr_key(c), int(s), int(e)) for c, s, e in ranges]

    return site_set, bim_norm, chr_set, bp_min, bp_max, ranges_norm


def _site_passes_direct_expr(
    site: SiteInfo,
    *,
    site_set: set[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    chr_set: set[str] | None,
    bp_min: int | None,
    bp_max: int | None,
    ranges: list[tuple[str, int, int]] | None,
) -> bool:
    c = _normalize_chr_key(str(site.chrom))
    p = int(site.pos)
    if site_set and (c, p) not in site_set:
        return False
    if bim_range is not None:
        bc, bs, be = bim_range
        if not (c == bc and bs <= p <= be):
            return False
    if chr_set and c not in chr_set:
        return False
    if bp_min is not None and p < int(bp_min):
        return False
    if bp_max is not None and p > int(bp_max):
        return False
    if ranges:
        hit = False
        for rc, rs, re in ranges:
            if c == rc and rs <= p <= re:
                hit = True
                break
        if not hit:
            return False
    return True


def _refine_plink_source_keep_mask(
    prefix: str,
    keep_mask: np.ndarray,
    *,
    snp_sites: list[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    chr_keys: list[str] | set[str] | None,
    bp_min: int | None,
    bp_max: int | None,
    ranges: list[tuple[str, int, int]] | None,
    require_simple_snp: bool = False,
) -> np.ndarray:
    keep = np.ascontiguousarray(
        np.asarray(keep_mask, dtype=np.bool_).reshape(-1),
        dtype=np.bool_,
    )
    n_sites = int(keep.shape[0])
    if n_sites <= 0:
        return np.zeros((0,), dtype=np.bool_)
    if (
        not snp_sites
        and bim_range is None
        and not chr_keys
        and bp_min is None
        and bp_max is None
        and not ranges
        and (not require_simple_snp)
    ):
        return keep

    site_set, bim_norm, chr_set, bp_lo, bp_hi, ranges_norm = _prepare_direct_filter_expr(
        snp_sites=snp_sites,
        bim_range=bim_range,
        chr_keys=(set(chr_keys) if chr_keys is not None else None),
        bp_min=bp_min,
        bp_max=bp_max,
        ranges=ranges,
    )
    bim_path = f"{normalize_plink_prefix(str(prefix))}.bim"
    resolved_rows = 0
    with open(bim_path, "r", encoding="utf-8", errors="replace") as f:
        for row_idx, line in enumerate(f):
            if row_idx >= n_sites:
                break
            resolved_rows = row_idx + 1
            if not bool(keep[row_idx]):
                continue
            s = line.strip()
            tok = _split_tokens(s)
            if len(tok) < 6:
                raise ValueError(
                    f"Invalid BIM row at {bim_path}:{row_idx + 1} (need >=6 columns)."
                )
            chrom = str(tok[0])
            pos = int(float(tok[3]))
            snp = str(tok[1]).strip()
            if snp == "" or snp == ".":
                snp = f"{chrom}_{pos}"
            site = SiteInfo(chrom, int(pos), snp, str(tok[4]), str(tok[5]))
            ok = _site_passes_direct_expr(
                site,
                site_set=site_set,
                bim_range=bim_norm,
                chr_set=chr_set,
                bp_min=bp_lo,
                bp_max=bp_hi,
                ranges=ranges_norm,
            )
            if ok and require_simple_snp:
                ok = _site_is_simple_snp(site)
            if not ok:
                keep[row_idx] = False
    if resolved_rows != n_sites:
        raise ValueError(
            f"BIM row count mismatch while refining source keep mask: resolved={resolved_rows}, expected={n_sites}"
        )
    return keep


def _scan_plink_selected_snp_indices_from_bim(
    prefix: str,
    *,
    snp_sites: list[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    chr_keys: list[str] | set[str] | None,
    bp_min: int | None,
    bp_max: int | None,
    ranges: list[tuple[str, int, int]] | None,
    require_simple_snp: bool = False,
) -> np.ndarray:
    if _scan_plink_selected_snp_indices_from_bim_rust is not None:
        return np.ascontiguousarray(
            np.asarray(
                _scan_plink_selected_snp_indices_from_bim_rust(
                    str(prefix),
                    snp_sites=snp_sites,
                    bim_range=bim_range,
                    chr_keys=(sorted(set(chr_keys)) if chr_keys is not None else None),
                    bp_min=(int(bp_min) if bp_min is not None else None),
                    bp_max=(int(bp_max) if bp_max is not None else None),
                    ranges=ranges,
                    require_simple_snp=bool(require_simple_snp),
                ),
                dtype=np.int64,
            ).reshape(-1),
            dtype=np.int64,
        )

    site_set, bim_norm, chr_set, bp_lo, bp_hi, ranges_norm = _prepare_direct_filter_expr(
        snp_sites=snp_sites,
        bim_range=bim_range,
        chr_keys=(set(chr_keys) if chr_keys is not None else None),
        bp_min=bp_min,
        bp_max=bp_max,
        ranges=ranges,
    )
    out_idx: list[int] = []
    if is_pgen_source(str(prefix)):
        pvar_path = pvar_path_for_prefix(str(prefix))
        col_idx: dict[str, int] | None = None
        variant_idx = 0
        with open_text_auto(pvar_path, encoding="utf-8", errors="replace") as f:
            for line_no, line in enumerate(f, start=1):
                s = line.strip()
                if not s or s.startswith("##"):
                    continue
                if s.startswith("#"):
                    fields = [tok.lstrip("#").upper() for tok in _split_tokens(s)]
                    col_idx = {name: i for i, name in enumerate(fields)}
                    continue
                if col_idx is None or not {"CHROM", "POS", "REF", "ALT"}.issubset(col_idx):
                    raise ValueError(
                        f"Invalid PVAR header in {pvar_path}:{line_no} (need #CHROM POS REF ALT)."
                    )
                tok = _split_tokens(s)
                chrom = str(tok[col_idx["CHROM"]])
                pos = int(float(tok[col_idx["POS"]]))
                id_col = col_idx.get("ID")
                snp = str(tok[id_col]).strip() if (id_col is not None and id_col < len(tok)) else ""
                if snp == "" or snp == ".":
                    snp = f"{chrom}_{pos}"
                site = SiteInfo(
                    chrom,
                    int(pos),
                    snp,
                    str(tok[col_idx["REF"]]),
                    str(tok[col_idx["ALT"]]),
                )
                row_idx = variant_idx
                variant_idx += 1
                ok = _site_passes_direct_expr(
                    site,
                    site_set=site_set,
                    bim_range=bim_norm,
                    chr_set=chr_set,
                    bp_min=bp_lo,
                    bp_max=bp_hi,
                    ranges=ranges_norm,
                )
                if ok and require_simple_snp:
                    ok = _site_is_simple_snp(site)
                if ok:
                    out_idx.append(int(row_idx))
        return np.ascontiguousarray(np.asarray(out_idx, dtype=np.int64), dtype=np.int64)

    bim_path = f"{normalize_plink_prefix(str(prefix))}.bim"
    with open(bim_path, "r", encoding="utf-8", errors="replace") as f:
        for row_idx, line in enumerate(f):
            tok = _split_tokens(line.strip())
            if len(tok) < 6:
                raise ValueError(
                    f"Invalid BIM row at {bim_path}:{row_idx + 1} (need >=6 columns)."
                )
            chrom = str(tok[0])
            pos = int(float(tok[3]))
            snp = str(tok[1]).strip()
            if snp == "" or snp == ".":
                snp = f"{chrom}_{pos}"
            site = SiteInfo(chrom, int(pos), snp, str(tok[4]), str(tok[5]))
            ok = _site_passes_direct_expr(
                site,
                site_set=site_set,
                bim_range=bim_norm,
                chr_set=chr_set,
                bp_min=bp_lo,
                bp_max=bp_hi,
                ranges=ranges_norm,
            )
            if ok and require_simple_snp:
                ok = _site_is_simple_snp(site)
            if ok:
                out_idx.append(int(row_idx))
    return np.ascontiguousarray(np.asarray(out_idx, dtype=np.int64), dtype=np.int64)


def _refine_plink_selected_snp_indices(
    prefix: str,
    selected_snp_indices: np.ndarray,
    *,
    snp_sites: list[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    chr_keys: list[str] | set[str] | None,
    bp_min: int | None,
    bp_max: int | None,
    ranges: list[tuple[str, int, int]] | None,
    require_simple_snp: bool = False,
) -> np.ndarray:
    selected = np.ascontiguousarray(
        np.asarray(selected_snp_indices, dtype=np.int64).reshape(-1),
        dtype=np.int64,
    )
    n_selected = int(selected.shape[0])
    if n_selected <= 0:
        return np.zeros((0,), dtype=np.int64)
    if np.any(selected < 0):
        raise ValueError("Selected PLINK source rows must be non-negative.")
    if n_selected > 1 and bool(np.any(selected[1:] <= selected[:-1])):
        raise ValueError("Selected PLINK source rows must be strictly increasing.")
    if (
        not snp_sites
        and bim_range is None
        and not chr_keys
        and bp_min is None
        and bp_max is None
        and not ranges
        and (not require_simple_snp)
    ):
        return selected

    site_set, bim_norm, chr_set, bp_lo, bp_hi, ranges_norm = _prepare_direct_filter_expr(
        snp_sites=snp_sites,
        bim_range=bim_range,
        chr_keys=(set(chr_keys) if chr_keys is not None else None),
        bp_min=bp_min,
        bp_max=bp_max,
        ranges=ranges,
    )
    out_idx: list[int] = []
    row_ptr = 0
    bim_path = f"{normalize_plink_prefix(str(prefix))}.bim"
    with open(bim_path, "r", encoding="utf-8", errors="replace") as f:
        for row_idx, line in enumerate(f):
            if row_ptr >= n_selected:
                break
            target_idx = int(selected[row_ptr])
            if row_idx < target_idx:
                continue
            if row_idx > target_idx:
                raise ValueError(
                    "BIM row count mismatch while refining selected SNP rows: "
                    f"missing source row {target_idx} before {row_idx}."
                )
            tok = _split_tokens(line.strip())
            if len(tok) < 6:
                raise ValueError(
                    f"Invalid BIM row at {bim_path}:{row_idx + 1} (need >=6 columns)."
                )
            chrom = str(tok[0])
            pos = int(float(tok[3]))
            snp = str(tok[1]).strip()
            if snp == "" or snp == ".":
                snp = f"{chrom}_{pos}"
            site = SiteInfo(chrom, int(pos), snp, str(tok[4]), str(tok[5]))
            ok = _site_passes_direct_expr(
                site,
                site_set=site_set,
                bim_range=bim_norm,
                chr_set=chr_set,
                bp_min=bp_lo,
                bp_max=bp_hi,
                ranges=ranges_norm,
            )
            if ok and require_simple_snp:
                ok = _site_is_simple_snp(site)
            if ok:
                out_idx.append(target_idx)
            row_ptr += 1
    if row_ptr != n_selected:
        raise ValueError(
            "BIM row count mismatch while refining selected SNP rows: "
            f"resolved={row_ptr}, expected={n_selected}."
        )
    return np.ascontiguousarray(np.asarray(out_idx, dtype=np.int64), dtype=np.int64)


def _resolve_plink_selected_snp_indices_for_prune(
    *,
    src_prefix: str,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    biallelic_only: bool,
    snp_sites: list[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    chr_keys: list[str] | None,
    bp_min: int | None,
    bp_max: int | None,
    ranges: list[tuple[str, int, int]] | None,
    threads: int,
) -> np.ndarray:
    require_simple_snp = _simple_snp_only_requested(
        snps_only=bool(snps_only),
        biallelic_only=bool(biallelic_only),
    )
    needs_bed_stats = bool(
        float(maf_threshold) > 0.0
        or float(max_missing_rate) < 1.0
        or float(het_threshold) < 1.0
    )
    if not needs_bed_stats:
        return _scan_plink_selected_snp_indices_from_bim(
            str(src_prefix),
            snp_sites=snp_sites,
            bim_range=bim_range,
            chr_keys=chr_keys,
            bp_min=bp_min,
            bp_max=bp_max,
            ranges=ranges,
            require_simple_snp=require_simple_snp,
        )

    mmap_window_mb = _resolve_prune_mask_mmap_window_mb()
    row_idx_raw, _miss, _maf, _row_flip, _site_keep, _n_samples, _n_total_sites = prepare_bed_logic_meta_selected(
        str(src_prefix),
        sample_indices=None,
        maf_threshold=float(maf_threshold),
        max_missing_rate=float(max_missing_rate),
        het_threshold=float(het_threshold),
        snps_only=bool(require_simple_snp),
        mmap_window_mb=mmap_window_mb,
        threads=max(1, int(threads)),
    )
    selected = np.ascontiguousarray(
        np.asarray(row_idx_raw, dtype=np.int64).reshape(-1),
        dtype=np.int64,
    )
    return _refine_plink_selected_snp_indices(
        str(src_prefix),
        selected,
        snp_sites=snp_sites,
        bim_range=bim_range,
        chr_keys=chr_keys,
        bp_min=bp_min,
        bp_max=bp_max,
        ranges=ranges,
        require_simple_snp=False,
    )


def _filter_chunk_by_site(
    geno: np.ndarray,
    sites: list[SiteInfo],
    flt: SiteFilterSpec,
) -> tuple[np.ndarray, list[SiteInfo]]:
    if not flt.active():
        return geno, sites
    keep_idx: list[int] = []
    keep_sites: list[SiteInfo] = []
    for i, s in enumerate(sites):
        if _site_passes(s, flt):
            keep_idx.append(i)
            keep_sites.append(s)
    if len(keep_idx) == len(sites):
        return geno, sites
    if not keep_idx:
        return np.empty((0, geno.shape[1]), dtype=np.float32), []
    return np.asarray(geno[keep_idx, :], dtype=np.float32), keep_sites


def _heter_keep_mask(geno: np.ndarray, het_threshold: float) -> np.ndarray:
    """
    Keep SNP rows whose heterozygosity rate is at most `het`.

    - Heterozygous call is defined as genotype == 1 (within tolerance).
    - Missing calls (NaN/Inf/<0) are ignored in the denominator.
    - Rows with no observed calls are dropped.
    """
    g = np.asarray(geno, dtype=np.float32)
    if g.ndim != 2:
        raise ValueError(f"Invalid genotype matrix shape for het filter: {g.shape}")
    m = int(g.shape[0])
    keep = np.ones(m, dtype=bool)
    h = float(het_threshold)
    if m == 0 or h <= 0.0:
        return keep

    valid = np.isfinite(g) & (g >= 0.0)
    non_missing = np.sum(valid, axis=1, dtype=np.int64)
    has_obs = non_missing > 0

    het_count = np.sum(np.isclose(g, 1.0, atol=1e-6) & valid, axis=1, dtype=np.int64)
    het_rate = np.zeros(m, dtype=np.float64)
    het_rate[has_obs] = (
        het_count[has_obs].astype(np.float64) / non_missing[has_obs].astype(np.float64)
    )

    max_het = float(h)
    keep &= has_obs & (het_rate <= max_het)
    return keep


def _has_real_file_sites(file_arg: str) -> bool:
    raw_prefix, _ = build_prefix_candidates(file_arg, text_suffixes=GENOTYPE_TEXT_SUFFIXES)
    prefixes = [raw_prefix]
    return discover_site_path(prefixes) is not None


def _resolve_output_target(args) -> tuple[str, str, str]:
    _, prefix = determine_genotype_source(args)
    outdir = os.path.normpath(str(args.out or "."))
    fmt = str(args.format).lower()
    base = os.path.join(outdir, prefix)
    if fmt == "vcf":
        return fmt, base, f"{base}.vcf.gz"
    if fmt == "hmp":
        return fmt, base, f"{base}.hmp.gz"
    if fmt == "txt":
        return fmt, base, f"{base}.txt"
    if fmt == "npy":
        return fmt, base, f"{base}.npy"
    if fmt in {"bfile", "pfile"}:
        return fmt, base, base
    raise ValueError(
        "Unsupported output format. Use one of: bfile, pfile, vcf, hmp, txt, npy."
    )

def _iter_filtered_chunks(
    chunks: Iterator[tuple[np.ndarray, list[SiteInfo]]],
    flt: SiteFilterSpec,
    *,
    het_threshold: float = 1.0,
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    for geno, sites in chunks:
        g2 = np.asarray(geno, dtype=np.float32)
        s2 = list(sites)

        if flt.active():
            g2, s2 = _filter_chunk_by_site(g2, s2, flt)
        if len(s2) == 0:
            continue

        if float(het_threshold) < 1.0:
            keep_mask = _heter_keep_mask(g2, float(het_threshold))
            if not np.any(keep_mask):
                continue
            if not np.all(keep_mask):
                keep_idx = np.flatnonzero(keep_mask).astype(int).tolist()
                g2 = np.asarray(g2[keep_idx, :], dtype=np.float32)
                s2 = [s2[i] for i in keep_idx]

        yield g2, s2


def _count_sites_from_chunks(
    chunks: Iterator[tuple[np.ndarray, list[SiteInfo]]],
) -> int:
    cnt = 0
    for block, _sites in chunks:
        cnt += int(np.asarray(block).shape[0])
    return int(cnt)


def _peek_chunk_iterator(
    chunks: Iterator[tuple[np.ndarray, list[SiteInfo]]],
) -> tuple[
    tuple[np.ndarray, list[SiteInfo]] | None,
    Iterator[tuple[np.ndarray, list[SiteInfo]]],
]:
    it = iter(chunks)
    first = next(it, None)
    if first is None:
        return None, iter(())
    return first, itertools.chain([first], it)


def _iter_counted_chunks(
    chunks: Iterator[tuple[np.ndarray, list[SiteInfo]]],
    counter: list[int],
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    for block, sites in chunks:
        counter[0] += int(np.asarray(block).shape[0])
        yield block, sites


def _stack_chunks(
    chunks: Iterator[tuple[np.ndarray, list[SiteInfo]]],
) -> tuple[np.ndarray, list[SiteInfo]]:
    mats: list[np.ndarray] = []
    sites_all: list[SiteInfo] = []
    for geno, sites in chunks:
        gg = np.asarray(geno, dtype=np.float32)
        if gg.ndim != 2:
            raise ValueError(f"Invalid genotype block shape: {gg.shape}")
        if gg.shape[0] != len(sites):
            raise ValueError(
                f"Genotype/sites length mismatch: rows={gg.shape[0]}, sites={len(sites)}"
            )
        if gg.shape[0] == 0:
            continue
        mats.append(gg)
        sites_all.extend(list(sites))
    if len(mats) == 0:
        return np.empty((0, 0), dtype=np.float32), []
    mat = np.concatenate(mats, axis=0).astype(np.float32, copy=False)
    return np.ascontiguousarray(mat, dtype=np.float32), sites_all


def _read_plink_bim_sites(prefix: str) -> list[SiteInfo]:
    bim_path = f"{normalize_plink_prefix(str(prefix))}.bim"
    if not Path(bim_path).is_file():
        raise ValueError(f"Cannot find BIM file for PLINK prefix: {prefix}")
    out: list[SiteInfo] = []
    with open(bim_path, "r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            tok = _split_tokens(s)
            if len(tok) < 6:
                raise ValueError(
                    f"Invalid BIM row at {bim_path}:{line_no} (need >=6 columns)."
                )
            chrom = str(tok[0])
            pos = int(float(tok[3]))
            snp = str(tok[1]).strip()
            if snp == "" or snp == ".":
                snp = f"{chrom}_{pos}"
            ref = str(tok[4])
            alt = str(tok[5])
            out.append(SiteInfo(chrom, int(pos), snp, ref, alt))
    if len(out) == 0:
        raise ValueError(f"No variants found in BIM: {bim_path}")
    return out


def _ld_prune_with_maf_priority_packed_plink(
    prefix: str,
    spec: PruneSpec,
    *,
    threads: int = 0,
) -> tuple[np.ndarray, list[SiteInfo], np.ndarray, int]:
    if _bed_packed_ld_prune_maf_priority is None:
        raise RuntimeError(
            "Rust packed LD prune kernel is unavailable. Rebuild JanusX extension."
        )
    if _bed_fam_founder_indices is None:
        raise RuntimeError(
            "Rust FAM founder-index helper is unavailable. Rebuild JanusX extension."
        )
    packed_raw, _miss_raw, _maf_raw, _std_raw, n_samples = load_bed_2bit_packed(str(prefix))
    packed = np.ascontiguousarray(packed_raw, dtype=np.uint8)
    if packed.ndim != 2:
        raise ValueError(f"Invalid packed BED matrix shape: {packed.shape}")
    sites_all = _read_plink_bim_sites(str(prefix))
    if int(packed.shape[0]) != len(sites_all):
        raise ValueError(
            "BED/BIM row count mismatch for prune: "
            f"packed_rows={packed.shape[0]}, bim_rows={len(sites_all)}"
        )

    keep = _ld_prune_with_maf_priority_packed_sites(
        packed=packed,
        sites=sites_all,
        n_samples=int(n_samples),
        spec=spec,
        threads=int(threads),
        founder_indices=np.asarray(
            _bed_fam_founder_indices(str(prefix)), dtype=np.int64
        ),
    )
    return keep, sites_all, packed, int(n_samples)


def _ld_prune_with_maf_priority_packed_sites(
    *,
    packed: np.ndarray,
    sites: Sequence[SiteInfo],
    n_samples: int,
    spec: PruneSpec,
    threads: int = 0,
    founder_indices: np.ndarray | None = None,
) -> np.ndarray:
    if _bed_packed_ld_prune_maf_priority is None:
        raise RuntimeError(
            "Rust packed LD prune kernel is unavailable. Rebuild JanusX extension."
        )
    packed_arr = np.ascontiguousarray(np.asarray(packed, dtype=np.uint8))
    if packed_arr.ndim != 2:
        raise ValueError(f"Invalid packed BED matrix shape: {packed_arr.shape}")
    site_list = list(sites)
    if int(packed_arr.shape[0]) != len(site_list):
        raise ValueError(
            "Packed prune input mismatch: "
            f"packed_rows={packed_arr.shape[0]}, sites={len(site_list)}"
        )

    chrom_code_map: dict[str, int] = {}
    chrom_codes = np.zeros((len(site_list),), dtype=np.int32)
    positions = np.zeros((len(site_list),), dtype=np.int64)
    next_code = 0
    for i, s in enumerate(site_list):
        c = str(s.chrom)
        if c not in chrom_code_map:
            chrom_code_map[c] = int(next_code)
            next_code += 1
        chrom_codes[i] = int(chrom_code_map[c])
        positions[i] = int(s.pos)

    keep = np.asarray(
        _bed_packed_ld_prune_maf_priority(
            packed=packed_arr,
            n_samples=int(n_samples),
            chrom_codes=chrom_codes,
            positions=positions,
            window_bp=(
                int(spec.window_bp)
                if spec.window_bp is not None
                else None
            ),
            window_variants=(
                int(spec.window_variants)
                if spec.window_variants is not None
                else None
            ),
            step_variants=int(spec.step_variants),
            r2_threshold=float(spec.r2_threshold),
            threads=int(max(0, int(threads))),
            founder_indices=(
                np.ascontiguousarray(np.asarray(founder_indices, dtype=np.int64))
                if founder_indices is not None
                else None
            ),
        ),
        dtype=bool,
    ).reshape(-1)
    if int(keep.size) != len(site_list):
        raise ValueError(
            f"Rust prune keep-mask mismatch: got {keep.size}, expected {len(site_list)}"
        )
    return keep


def _write_plink_subset_from_packed(
    *,
    src_prefix: str,
    out_prefix: str,
    packed: np.ndarray,
    keep_mask: np.ndarray,
    source_row_idx: np.ndarray | None = None,
    max_output_sites: int | None = None,
) -> None:
    src = normalize_plink_prefix(str(src_prefix))
    out = normalize_plink_prefix(str(out_prefix))
    src_bed = f"{src}.bed"
    src_bim = f"{src}.bim"
    src_fam = f"{src}.fam"
    out_bed = f"{out}.bed"
    out_bim = f"{out}.bim"
    out_fam = f"{out}.fam"

    if not Path(src_bed).is_file() or not Path(src_bim).is_file() or not Path(src_fam).is_file():
        raise ValueError(f"PLINK source prefix is incomplete: {src_prefix}")

    keep = np.asarray(keep_mask, dtype=bool).reshape(-1)
    x = np.ascontiguousarray(np.asarray(packed, dtype=np.uint8))
    if x.ndim != 2:
        raise ValueError(f"Packed BED matrix must be 2D, got {x.shape}")
    if int(x.shape[0]) != int(keep.size):
        raise ValueError(
            f"Packed rows/keep mask mismatch: rows={x.shape[0]}, keep={keep.size}"
        )
    if source_row_idx is None:
        selected_source_idx = np.flatnonzero(keep).astype(np.int64, copy=False)
    else:
        source_idx = np.ascontiguousarray(
            np.asarray(source_row_idx, dtype=np.int64).reshape(-1),
            dtype=np.int64,
        )
        if int(source_idx.shape[0]) != int(keep.size):
            raise ValueError(
                "Packed rows/source row index mismatch: "
                f"rows={x.shape[0]}, source_idx={source_idx.shape[0]}"
            )
        selected_source_idx = source_idx[np.flatnonzero(keep).astype(np.int64, copy=False)]
        if selected_source_idx.size > 1 and bool(
            np.any(selected_source_idx[1:] < selected_source_idx[:-1])
        ):
            raise ValueError("Selected PLINK source rows must remain in ascending order.")
    if max_output_sites is not None:
        selected_source_idx = selected_source_idx[: max(0, int(max_output_sites))]
    keep_idx = np.flatnonzero(keep).astype(np.int64, copy=False)
    if max_output_sites is not None:
        keep_idx = keep_idx[: max(0, int(max_output_sites))]

    Path(out_bed).parent.mkdir(parents=True, exist_ok=True)

    # Write SNP-major BED directly from packed rows.
    with open(out_bed, "wb") as fw:
        fw.write(bytes([0x6C, 0x1B, 0x01]))
        for i in keep_idx.tolist():
            fw.write(memoryview(x[int(i)]))

    # Keep original BIM lines for kept variants.
    with open(src_bim, "r", encoding="utf-8", errors="replace") as fr, open(
        out_bim, "w", encoding="utf-8"
    ) as fw:
        row_ptr = 0
        n_selected = int(selected_source_idx.shape[0])
        for i, line in enumerate(fr):
            if row_ptr >= n_selected:
                break
            if int(selected_source_idx[row_ptr]) == int(i):
                fw.write(line)
                row_ptr += 1

    # FAM is unchanged when sample filtering is absent.
    shutil.copyfile(src_fam, out_fam)


def _ld_prune_with_mask_first_streaming_pipeline(
    *,
    src_prefix: str,
    out_prefix: str,
    spec: PruneSpec,
    threads: int,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    biallelic_only: bool,
    snp_sites: list[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    chr_keys: list[str] | None,
    bp_min: int | None,
    bp_max: int | None,
    ranges: list[tuple[str, int, int]] | None,
    max_output_sites: int | None = None,
) -> tuple[int, int, float]:
    if _bed_prune_mask_to_plink_rust is None:
        raise RuntimeError(
            "Rust mask-stream prune backend is unavailable. Rebuild JanusX extension."
        )
    t0 = time.monotonic()
    mmap_window_mb = _resolve_prune_mask_mmap_window_mb()
    site_keep_raw, _n_samples, total_sites = prepare_bed_logic_keep_mask(
        str(src_prefix),
        sample_indices=None,
        maf_threshold=float(maf_threshold),
        max_missing_rate=float(max_missing_rate),
        het_threshold=float(het_threshold),
        snps_only=_simple_snp_only_requested(
            snps_only=bool(snps_only),
            biallelic_only=bool(biallelic_only),
        ),
        mmap_window_mb=mmap_window_mb,
        threads=max(1, int(threads)),
    )
    site_keep = np.ascontiguousarray(
        np.asarray(site_keep_raw, dtype=np.bool_).reshape(-1),
        dtype=np.bool_,
    )
    total_sites_i = int(total_sites)
    if int(site_keep.shape[0]) != total_sites_i:
        raise ValueError(
            "BED logic site-keep mask mismatch: "
            f"mask={site_keep.shape[0]}, total_sites={total_sites_i}"
        )
    site_keep = _refine_plink_source_keep_mask(
        str(src_prefix),
        site_keep,
        snp_sites=snp_sites,
        bim_range=bim_range,
        chr_keys=chr_keys,
        bp_min=bp_min,
        bp_max=bp_max,
        ranges=ranges,
        require_simple_snp=False,
    )
    pre_n = int(np.sum(site_keep, dtype=np.int64))
    if pre_n <= 0:
        raise ValueError(
            "All variants were filtered out before LD prune "
            "(-extract/-chr/-from-bp/-to-bp/-maf/-geno/-het/--snps-only/--biallelic-only)."
        )
    keep_n, total_n = _bed_prune_mask_to_plink_rust(
        src_prefix=str(src_prefix),
        out_prefix=str(out_prefix),
        keep_mask=np.ascontiguousarray(site_keep, dtype=np.bool_),
        window_bp=(int(spec.window_bp) if spec.window_bp is not None else None),
        window_variants=(
            int(spec.window_variants) if spec.window_variants is not None else None
        ),
        step_variants=int(spec.step_variants),
        r2_threshold=float(spec.r2_threshold),
        threads=int(threads),
        max_output_sites=max_output_sites,
    )
    keep_n = int(keep_n)
    total_n = int(total_n)
    if total_n != pre_n:
        raise ValueError(
            f"Rust mask-stream prune pre-count mismatch: got {total_n}, expected {pre_n}"
        )
    if keep_n <= 0:
        raise ValueError(
            "All variants were filtered out by LD prune; "
            "try a looser --prune r^2 threshold or larger window."
        )
    return keep_n, pre_n, float(time.monotonic() - t0)


def _ld_prune_with_selected_first_streaming_pipeline(
    *,
    src_prefix: str,
    out_prefix: str,
    spec: PruneSpec,
    threads: int,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
    snps_only: bool,
    biallelic_only: bool,
    snp_sites: list[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    chr_keys: list[str] | None,
    bp_min: int | None,
    bp_max: int | None,
    ranges: list[tuple[str, int, int]] | None,
    max_output_sites: int | None = None,
) -> tuple[int, int, float]:
    if _bed_prune_selected_to_plink_rust is None:
        raise RuntimeError(
            "Rust selected-stream prune backend is unavailable. Rebuild JanusX extension."
        )
    t0 = time.monotonic()
    selected_snp_indices = _resolve_plink_selected_snp_indices_for_prune(
        src_prefix=str(src_prefix),
        maf_threshold=float(maf_threshold),
        max_missing_rate=float(max_missing_rate),
        het_threshold=float(het_threshold),
        snps_only=bool(snps_only),
        biallelic_only=bool(biallelic_only),
        snp_sites=snp_sites,
        bim_range=bim_range,
        chr_keys=chr_keys,
        bp_min=bp_min,
        bp_max=bp_max,
        ranges=ranges,
        threads=max(1, int(threads)),
    )
    pre_n = int(selected_snp_indices.shape[0])
    if pre_n <= 0:
        raise ValueError(
            "All variants were filtered out before LD prune "
            "(-extract/-chr/-from-bp/-to-bp/-maf/-geno/-het/--snps-only/--biallelic-only)."
        )
    keep_n, total_n = _bed_prune_selected_to_plink_rust(
        src_prefix=str(src_prefix),
        out_prefix=str(out_prefix),
        selected_snp_indices=np.ascontiguousarray(selected_snp_indices, dtype=np.int64),
        window_bp=(int(spec.window_bp) if spec.window_bp is not None else None),
        window_variants=(
            int(spec.window_variants) if spec.window_variants is not None else None
        ),
        step_variants=int(spec.step_variants),
        r2_threshold=float(spec.r2_threshold),
        threads=int(threads),
        max_output_sites=max_output_sites,
    )
    keep_n = int(keep_n)
    total_n = int(total_n)
    if total_n != pre_n:
        raise ValueError(
            f"Rust selected-stream prune pre-count mismatch: got {total_n}, expected {pre_n}"
        )
    if keep_n <= 0:
        raise ValueError(
            "All variants were filtered out by LD prune; "
            "try a looser --prune r^2 threshold or larger window."
        )
    return keep_n, pre_n, float(time.monotonic() - t0)


def _copy_prune_fam_with_source_pedigree(
    *,
    src_prefix: str,
    filtered_prefix: str,
    sample_ids: list[str] | None,
) -> None:
    """Restore source pedigree metadata after the packed QC writer normalizes FAM rows."""
    source_fam = f"{normalize_plink_prefix(str(src_prefix))}.fam"
    filtered_fam = f"{normalize_plink_prefix(str(filtered_prefix))}.fam"
    if sample_ids is None:
        shutil.copyfile(source_fam, filtered_fam)
        return

    wanted_counts: dict[str, int] = {}
    for sample_id in sample_ids:
        sid = str(sample_id)
        wanted_counts[sid] = wanted_counts.get(sid, 0) + 1
    source_rows: list[str] = []
    with open(source_fam, "r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, start=1):
            fields = line.split()
            if len(fields) < 2:
                raise ValueError(
                    f"Malformed FAM line {source_fam}:{line_no} while preserving prune pedigree."
                )
            iid = str(fields[1])
            remaining = wanted_counts.get(iid, 0)
            if remaining > 0:
                source_rows.append(
                    line if line.endswith(("\n", "\r")) else f"{line}\n"
                )
                wanted_counts[iid] = remaining - 1

    missing = [sid for sid, count in wanted_counts.items() if count > 0]
    if missing:
        raise ValueError(
            "Unable to preserve pedigree for selected prune samples; missing FAM IDs: "
            + ", ".join(missing[:10])
        )
    with open(filtered_fam, "w", encoding="utf-8", newline="") as fw:
        fw.writelines(source_rows)


def _ld_prune_with_rust_filtered_pipeline(
    *,
    src_prefix: str,
    out_prefix: str,
    spec: PruneSpec,
    threads: int,
    maf_threshold: float,
    max_missing_rate: float,
    model: str,
    het_threshold: float,
    sample_ids: list[str] | None,
    snp_sites: list[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    chr_keys: list[str] | None,
    bp_min: int | None,
    bp_max: int | None,
    ranges: list[tuple[str, int, int]] | None,
    logger,
    filter_progress_callback=None,
    filter_progress_every: int = 0,
    prune_progress_callback=None,
    prune_progress_every: int = 0,
    max_output_sites: int | None = None,
) -> tuple[int, int, int, float, int]:
    if _bed_filter_to_plink_rust is None or _bed_prune_to_plink_rust is None:
        raise RuntimeError(
            "Rust prune/filter backend is unavailable. Rebuild JanusX extension."
        )

    tmp_prefix = (
        f"{str(out_prefix)}.jxpruneflt_tmp_{int(os.getpid())}_{int(time.monotonic_ns() // 1_000_000)}"
    )
    keep_tmp = _env_truthy("JX_KEEP_RUST_TMP", "0")
    tmp_paths = [
        f"{tmp_prefix}.bed",
        f"{tmp_prefix}.bim",
        f"{tmp_prefix}.fam",
    ]
    t0 = time.monotonic()
    try:
        filter_args = dict(
            src_prefix=str(src_prefix),
            out_prefix=str(tmp_prefix),
            maf_threshold=float(maf_threshold),
            max_missing_rate=float(max_missing_rate),
            fill_missing=False,
            model=str(model),
            het_threshold=float(het_threshold),
            sample_ids=sample_ids,
            snp_sites=snp_sites,
            bim_range=bim_range,
            chr_keys=chr_keys,
            bp_min=bp_min,
            bp_max=bp_max,
            ranges=ranges,
        )
        if filter_progress_callback is not None:
            try:
                filt_keep, _filt_scanned, out_n = _bed_filter_to_plink_rust(
                    **filter_args,
                    progress_callback=filter_progress_callback,
                    progress_every=max(0, int(filter_progress_every)),
                )
            except TypeError as ex:
                emsg = str(ex).lower()
                if ("keyword" not in emsg) and ("argument" not in emsg) and ("positional" not in emsg):
                    raise
                filt_keep, _filt_scanned, out_n = _bed_filter_to_plink_rust(**filter_args)
        else:
            filt_keep, _filt_scanned, out_n = _bed_filter_to_plink_rust(**filter_args)
        filt_keep = int(filt_keep)
        out_n = int(out_n)
        if filt_keep <= 0:
            raise ValueError(
                "All variants were filtered out before LD prune "
                "(-extract/-chr/-from-bp/-to-bp/-maf/-geno/-het)."
            )

        # The packed filter writer emits simplified founder FAM rows. Pruning
        # must use the pedigree from the source so its founder-only LD scope
        # remains unchanged after QC or sample selection.
        _copy_prune_fam_with_source_pedigree(
            src_prefix=str(src_prefix),
            filtered_prefix=str(tmp_prefix),
            sample_ids=sample_ids,
        )

        prune_args = dict(
            src_prefix=str(tmp_prefix),
            out_prefix=str(out_prefix),
            window_bp=(
                int(spec.window_bp)
                if spec.window_bp is not None
                else None
            ),
            window_variants=(
                int(spec.window_variants)
                if spec.window_variants is not None
                else None
            ),
            step_variants=int(spec.step_variants),
            r2_threshold=float(spec.r2_threshold),
            threads=int(threads),
            max_output_sites=(
                int(max_output_sites) if max_output_sites is not None else None
            ),
        )
        if prune_progress_callback is not None:
            try:
                keep_n, total_n = _bed_prune_to_plink_rust(
                    **prune_args,
                    progress_callback=prune_progress_callback,
                    progress_every=max(0, int(prune_progress_every)),
                )
            except TypeError as ex:
                emsg = str(ex).lower()
                if ("keyword" not in emsg) and ("argument" not in emsg) and ("positional" not in emsg):
                    raise
                legacy_prune_args = dict(prune_args)
                legacy_prune_args.pop("max_output_sites", None)
                keep_n, total_n = _bed_prune_to_plink_rust(**legacy_prune_args)
        else:
            try:
                keep_n, total_n = _bed_prune_to_plink_rust(**prune_args)
            except TypeError as ex:
                emsg = str(ex).lower()
                if ("keyword" not in emsg) and ("argument" not in emsg) and ("positional" not in emsg):
                    raise
                legacy_prune_args = dict(prune_args)
                legacy_prune_args.pop("max_output_sites", None)
                keep_n, total_n = _bed_prune_to_plink_rust(**legacy_prune_args)
        keep_n = int(keep_n)
        total_n = int(total_n)
        if total_n != filt_keep:
            logger.warning(
                "Rust prune total mismatch after filtered stage: "
                f"filter_kept={filt_keep}, prune_total={total_n}"
            )
        return keep_n, total_n, filt_keep, float(time.monotonic() - t0), out_n
    finally:
        if not keep_tmp:
            for p in tmp_paths:
                try:
                    if Path(p).exists():
                        Path(p).unlink()
                except Exception:
                    pass


def _compute_maf(geno: np.ndarray) -> np.ndarray:
    x = np.asarray(geno, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Genotype matrix must be 2D, got {x.shape}")
    m, n = x.shape
    maf = np.zeros((m,), dtype=np.float64)
    # Bound temporary validity-mask memory for large dense inputs.
    rows_per_block = max(1, min(m or 1, 1_000_000 // max(1, n)))
    for start in range(0, m, rows_per_block):
        end = min(m, start + rows_per_block)
        block = x[start:end, :]
        valid = np.isfinite(block) & (block >= 0.0)
        cnt = np.sum(valid, axis=1, dtype=np.int64)
        allele_sum = np.sum(block, axis=1, dtype=np.float64, where=valid)
        allele_freq = np.divide(
            allele_sum,
            2.0 * cnt,
            out=np.zeros_like(allele_sum),
            where=cnt > 0,
        )
        maf[start:end] = np.minimum(allele_freq, 1.0 - allele_freq)
    return maf


def _pairwise_complete_r2_against_row(
    row: np.ndarray,
    candidate_rows: np.ndarray,
) -> np.ndarray:
    """Compute pairwise-complete genotype r² for one row against a row block."""
    x_i = np.asarray(row, dtype=np.float32).reshape(-1)
    x_j = np.asarray(candidate_rows, dtype=np.float32)
    if x_j.ndim != 2 or x_j.shape[1] != x_i.size:
        raise ValueError(
            f"Pairwise LD shape mismatch: row={x_i.shape}, candidates={x_j.shape}"
        )
    valid_i = np.isfinite(x_i) & (x_i >= 0.0)
    valid_j = np.isfinite(x_j) & (x_j >= 0.0)
    joint = valid_j & valid_i[None, :]
    n_obs = np.sum(joint, axis=1, dtype=np.float64)

    x_i64 = np.where(valid_i, x_i, 0.0).astype(np.float64, copy=False)
    x_j64 = np.where(valid_j, x_j, 0.0).astype(np.float64, copy=False)
    sum_i = joint @ x_i64
    sum_i2 = joint @ (x_i64 * x_i64)
    sum_j = np.sum(x_j64 * joint, axis=1, dtype=np.float64)
    sum_j2 = np.sum((x_j64 * x_j64) * joint, axis=1, dtype=np.float64)
    sum_ij = np.sum((x_j64 * x_i64[None, :]) * joint, axis=1, dtype=np.float64)

    cov_num = sum_ij * n_obs - sum_i * sum_j
    var_i_num = sum_i2 * n_obs - sum_i * sum_i
    var_j_num = sum_j2 * n_obs - sum_j * sum_j
    denominator = var_i_num * var_j_num
    r2 = np.zeros((x_j.shape[0],), dtype=np.float64)
    valid_pair = (n_obs > 1.0) & np.isfinite(denominator) & (denominator > 0.0)
    r2[valid_pair] = (
        cov_num[valid_pair] * cov_num[valid_pair] / denominator[valid_pair]
    )
    return r2


def _window_end_by_bp(pos: np.ndarray, start_idx: int, win_bp: int) -> int:
    if pos.size <= 0:
        return 0
    s = int(start_idx)
    if s >= int(pos.size):
        return int(pos.size)
    p0 = int(pos[s])
    target = p0 + int(win_bp)
    if np.all(pos[1:] >= pos[:-1]):
        e = int(np.searchsorted(pos, target, side="right"))
        return max(s + 1, e)
    e2 = s + 1
    n = int(pos.size)
    while e2 < n and int(pos[e2]) <= target:
        e2 += 1
    return e2


def _ld_prune_with_maf_priority(
    geno: np.ndarray,
    sites: list[SiteInfo],
    spec: PruneSpec,
) -> np.ndarray:
    """
    Greedy LD prune (windowed) with MAF-priority conflict rule:
    Scan pairs in window order and prune the first pair above the strict r²
    threshold. Drop the lower-MAF site (ties drop the later site), then repeat
    each window until no correlated pair remains.
    """
    x = np.asarray(geno, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Invalid genotype matrix shape: {x.shape}")
    m, n = x.shape
    if m == 0:
        return np.zeros((0,), dtype=bool)
    if len(sites) != int(m):
        raise ValueError(f"sites length mismatch: rows={m}, sites={len(sites)}")

    maf = _compute_maf(x)
    keep = np.ones((m,), dtype=bool)
    eps = 1e-12
    if n >= 2:
        keep[maf <= 0.0] = False
    by_chr: dict[str, list[int]] = {}
    for i, s in enumerate(sites):
        c = _normalize_chr_key(str(s.chrom))
        by_chr.setdefault(c, []).append(int(i))

    for _chrom, idx_list in by_chr.items():
        if len(idx_list) <= 1:
            continue
        idx_arr = np.asarray(idx_list, dtype=np.int64)
        pos = np.asarray([int(sites[int(i)].pos) for i in idx_arr], dtype=np.int64)
        dropped = ~keep[idx_arr].copy()
        l = int(idx_arr.size)
        first_unchecked = np.arange(l, dtype=np.int64) + 1
        pair_rows_per_block = max(1, min(64, 1_000_000 // max(1, n)))
        start = 0
        while start < l:
            if spec.window_bp is not None:
                end = _window_end_by_bp(pos, start, int(spec.window_bp))
            else:
                end = min(l, start + int(spec.window_variants or 1))
            if end <= start:
                end = start + 1
            if end > start + 1:
                while True:
                    at_least_one_prune = False
                    for li in range(start, end - 1):
                        if dropped[li]:
                            continue
                        scan_min = max(int(first_unchecked[li]), start + 1)
                        if scan_min >= end:
                            first_unchecked[li] = end
                            continue

                        gi = int(idx_arr[li])
                        maf_i = float(maf[gi])
                        pruned_this_round = False
                        for block_start in range(
                            scan_min, end, pair_rows_per_block
                        ):
                            right_block = np.arange(
                                block_start,
                                min(end, block_start + pair_rows_per_block),
                                dtype=np.int64,
                            )
                            right_block = right_block[~dropped[right_block]]
                            if right_block.size == 0:
                                continue
                            gj = idx_arr[right_block].astype(np.int64, copy=False)
                            r2 = _pairwise_complete_r2_against_row(x[gi, :], x[gj, :])
                            hit = np.flatnonzero(
                                r2 > float(spec.r2_threshold) * (1.0 + eps)
                            )
                            if hit.size == 0:
                                continue

                            lj = int(right_block[int(hit[0])])
                            at_least_one_prune = True
                            pruned_this_round = True
                            if maf_i < (1.0 - eps) * float(maf[int(idx_arr[lj])]):
                                dropped[li] = True
                            else:
                                dropped[lj] = True
                                nxt = lj + 1
                                while nxt < end and dropped[nxt]:
                                    nxt += 1
                                first_unchecked[li] = nxt
                            break

                        if not pruned_this_round and not dropped[li]:
                            first_unchecked[li] = end

                    if not at_least_one_prune:
                        break

            start += int(spec.step_variants)

        keep[idx_arr[dropped]] = False
    return keep


def _iter_chunks_from_matrix(
    geno: np.ndarray,
    sites: list[SiteInfo],
    *,
    chunk_size: int = 50000,
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    x = np.asarray(geno, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Invalid genotype matrix shape: {x.shape}")
    if int(x.shape[0]) != len(sites):
        raise ValueError(
            f"Genotype/sites length mismatch: rows={x.shape[0]}, sites={len(sites)}"
        )
    m = int(x.shape[0])
    step = max(1000, int(chunk_size))
    for s in range(0, m, step):
        e = min(m, s + step)
        yield np.asarray(x[s:e, :], dtype=np.float32), list(sites[s:e])


def _open_text_auto(path: str):
    low = str(path).lower()
    if low.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _read_id_sidecar(id_path: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    with open(id_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            tok = _split_tokens(s)
            if not tok:
                continue
            sid = str(tok[0]).strip()
            if sid and sid not in seen:
                seen.add(sid)
                out.append(sid)
    if len(out) == 0:
        raise ValueError(f"ID sidecar is empty or invalid: {id_path}")
    return out


def _count_text_matrix_rows(matrix_path: str) -> int:
    n = 0
    with _open_text_auto(matrix_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            n += 1
    return int(n)


def _resolve_txt_direct_paths(file_arg: str) -> tuple[str, str, str | None]:
    raw_prefix, _ = build_prefix_candidates(file_arg, text_suffixes=GENOTYPE_TEXT_SUFFIXES)
    p = str(file_arg)
    low = p.lower()

    matrix_path = None
    if low.endswith((".txt", ".tsv", ".csv")) and Path(p).is_file():
        matrix_path = p
    else:
        for ext in (".txt", ".tsv", ".csv"):
            cand = f"{raw_prefix}{ext}"
            if Path(cand).is_file():
                matrix_path = cand
                break
    if matrix_path is None:
        raise ValueError(
            f"Cannot find FILE text matrix for direct conversion: {file_arg}"
        )

    id_path = discover_id_sidecar_path(matrix_path, [raw_prefix])
    if id_path is None:
        raise ValueError(
            f"Cannot find ID sidecar for text matrix: {matrix_path} (expected {raw_prefix}.id or {matrix_path}.id)"
        )
    site_path = discover_site_path([raw_prefix])
    return matrix_path, id_path, site_path


def _require_additive_model(model: str) -> None:
    if str(model).strip().lower() != "add":
        raise ValueError(
            "model must be 'add'; non-additive genotype coding is unsupported"
        )


def _iter_vcf_direct_chunks(
    vcf_path: str,
    *,
    chunk_size: int,
    sample_ids: list[str] | None,
    maf_threshold: float,
    max_missing_rate: float,
    model: str = "add",
    het_threshold: float = 1.0,
    snp_sites: list[tuple[str, int]] | None = None,
    bim_range: tuple[str, int, int] | None = None,
    chr_keys: set[str] | None = None,
    bp_min: int | None = None,
    bp_max: int | None = None,
    ranges: list[tuple[str, int, int]] | None = None,
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    _require_additive_model(model)
    het_val = float(het_threshold)
    if not (0.0 <= het_val <= 1.0):
        raise ValueError("het_threshold must be within [0, 1.0]")

    chr_list = sorted(list(chr_keys)) if chr_keys else None
    try:
        reader = VcfChunkReader(
            str(vcf_path),
            float(maf_threshold),
            float(max_missing_rate),
            False,
            sample_ids,
            None,
            "add",
            het_val,
            snp_sites=snp_sites,
            bim_range=bim_range,
            chr_keys=chr_list,
            bp_min=bp_min,
            bp_max=bp_max,
            ranges=ranges,
        )
    except TypeError:
        raise RuntimeError(
            "VcfChunkReader extension does not support full Rust-side filter arguments "
            "(model/het/snp_sites/bim_range/chr/bp/ranges). "
            "Please rebuild/reinstall janusx Rust extension."
        )
    while True:
        out = reader.next_chunk(int(chunk_size))
        if out is None:
            break
        geno, sites = out
        yield np.asarray(geno, dtype=np.float32), list(sites)


def _iter_hmp_direct_chunks(
    hmp_path: str,
    *,
    chunk_size: int,
    sample_ids: list[str] | None,
    maf_threshold: float,
    max_missing_rate: float,
    model: str = "add",
    het_threshold: float = 1.0,
    snp_sites: list[tuple[str, int]] | None = None,
    bim_range: tuple[str, int, int] | None = None,
    chr_keys: set[str] | None = None,
    bp_min: int | None = None,
    bp_max: int | None = None,
    ranges: list[tuple[str, int, int]] | None = None,
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    _require_additive_model(model)
    het_val = float(het_threshold)
    if not (0.0 <= het_val <= 1.0):
        raise ValueError("het_threshold must be within [0, 1.0]")

    chr_list = sorted(list(chr_keys)) if chr_keys else None
    try:
        reader = HmpChunkReader(
            str(hmp_path),
            float(maf_threshold),
            float(max_missing_rate),
            False,
            sample_ids,
            None,
            "add",
            het_val,
            snp_sites=snp_sites,
            bim_range=bim_range,
            chr_keys=chr_list,
            bp_min=bp_min,
            bp_max=bp_max,
            ranges=ranges,
        )
    except TypeError:
        raise RuntimeError(
            "HmpChunkReader extension does not support full Rust-side filter arguments "
            "(model/het/snp_sites/bim_range/chr/bp/ranges). "
            "Please rebuild/reinstall janusx Rust extension."
        )
    while True:
        out = reader.next_chunk(int(chunk_size))
        if out is None:
            break
        geno, sites = out
        yield np.asarray(geno, dtype=np.float32), list(sites)


def _iter_txt_direct_chunks(
    matrix_path: str,
    *,
    id_path: str,
    site_path: str | None,
    chunk_size: int,
    sample_ids: list[str] | None,
    maf_threshold: float,
    max_missing_rate: float,
    model: str = "add",
    het_threshold: float = 1.0,
    snp_sites: list[tuple[str, int]] | None = None,
    bim_range: tuple[str, int, int] | None = None,
    chr_keys: set[str] | None = None,
    bp_min: int | None = None,
    bp_max: int | None = None,
    ranges: list[tuple[str, int, int]] | None = None,
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    _require_additive_model(model)
    het_val = float(het_threshold)
    if not (0.0 <= het_val <= 1.0):
        raise ValueError("het_threshold must be within [0, 1.0]")

    # Keep explicit sidecar resolution in caller for early validation,
    # but sink per-site filtering into the unified Rust kernel.
    _ = (id_path, site_path)
    chr_list = sorted(list(chr_keys)) if chr_keys else None
    try:
        reader = TxtChunkReader(
            str(matrix_path),
            None,
            None,
            None,
            bim_range,
            snp_sites,
            sample_ids,
            None,
            float(maf_threshold),
            float(max_missing_rate),
            False,
            "add",
            het_val,
            chr_keys=chr_list,
            bp_min=bp_min,
            bp_max=bp_max,
            ranges=ranges,
        )
    except TypeError:
        raise RuntimeError(
            "TxtChunkReader extension does not support full Rust-side filter arguments "
            "(model/het/snp_sites/bim_range/chr/bp/ranges). "
            "Please rebuild/reinstall janusx Rust extension."
        )
    while True:
        out = reader.next_chunk(int(chunk_size))
        if out is None:
            break
        geno, sites = out
        yield np.asarray(geno, dtype=np.float32), list(sites)


def _count_selected_sites(
    gfile: str,
    *,
    sample_ids: list[str] | None,
    snp_sites: list[tuple[str, int]] | None,
    bim_range: tuple[str, int, int] | None,
    site_filter: SiteFilterSpec,
    maf_threshold: float,
    max_missing_rate: float,
    het_threshold: float,
) -> int:
    cnt = 0
    reader_model = "add"
    reader_het = float(het_threshold)
    chunks = load_genotype_chunks(
        gfile,
        chunk_size=50_000,
        maf=float(maf_threshold),
        missing_rate=float(max_missing_rate),
        impute=False,
        model=reader_model,
        het=reader_het,
        sample_ids=sample_ids,
        snp_sites=snp_sites,
        bim_range=bim_range,
        chr_keys=(
            sorted(list(site_filter.chr_keys))
            if site_filter.chr_keys
            else None
        ),
        bp_min=(int(site_filter.bp_min) if site_filter.bp_min is not None else None),
        bp_max=(int(site_filter.bp_max) if site_filter.bp_max is not None else None),
        ranges=(
            [(str(c), int(s), int(e)) for c, s, e in site_filter.ranges]
            if site_filter.ranges
            else None
        ),
    )
    for block, _sites in chunks:
        cnt += int(np.asarray(block).shape[0])
    return int(cnt)


def build_parser() -> CliArgumentParser:
    parser = CliArgumentParser(
        prog="jx gformat",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx gformat -vcf geno.vcf.gz",
                "jx gformat -hmp geno.hmp.gz -fmt bfile",
                "jx gformat -bfile geno_prefix -fmt txt -o outdir/panel",
                "jx gformat -file geno_prefix -fmt vcf",
                "jx gformat -bfile geno_prefix -fmt pfile",
                "jx gformat -bfile geno_prefix --prune 500 50 0.2",
                "jx gformat -bfile geno_prefix --prune 500kb 10 0.2",
            ]
        ),
    )

    req = parser.add_argument_group("Input Arguments")
    src = req.add_mutually_exclusive_group(required=True)
    # Keep PGEN as a distinct parser destination. gformat can write a BED set
    # beside the input prefix, so the source format must not be rediscovered
    # after the writer has created the output .bed file.
    add_common_genotype_source_args(
        src,
        pfile_dest="pfile",
        help_profile="gformat",
    )

    opt = parser.add_argument_group("Optional Arguments")
    add_common_runtime_args(
        opt,
        out=True,
        out_default=".",
        out_help_profile="converted_results",
        thread=True,
        default_threads=detect_effective_threads(),
        thread_help_profile="packed_rust",
        thread_aliases=("--threads",),
        memory=True,
        verbose=True,
    )
    add_common_prefix_arg(opt, default=None, help_profile="input_basename")
    opt.add_argument(
        "-fmt",
        "--fmt",
        dest="format",
        choices=["bfile", "pfile", "vcf", "hmp", "txt", "npy"],
        default="bfile",
        help="Output genotype format: bfile (BED), pfile (PGEN), vcf, hmp (.hmp.gz), txt, npy (default: bfile).",
    )
    opt.add_argument(
        "-maf",
        "--maf",
        type=float,
        default=0.0,
        help=(
            "Exclude variants with minor allele frequency lower than a threshold "
            "(default: %(default)s; no filtering)."
        ),
    )
    opt.add_argument(
        "-geno",
        "--geno",
        type=float,
        default=1.0,
        help=(
            "Exclude variants with missing call frequencies greater than a threshold "
            "(default: %(default)s; no filtering)."
        ),
    )
    opt.add_argument(
        "-het",
        "--het",
        type=float,
        default=1.0,
        help=(
            "Filter variants by maximum heterozygosity rate. Drop variants with het rate "
            "greater than this threshold (default: %(default)s; keep all sites by het)."
        ),
    )
    opt.add_argument(
        "-keep",
        "--keep",
        type=str,
        default=None,
        help="Keep only samples listed in file (one sample ID per line, no header).",
    )
    opt.add_argument(
        "-extract",
        "--extract",
        nargs="+",
        default=None,
        metavar=("MODE_OR_FILE", "FILE"),
        help=(
            "Keep only listed variants. Use '--extract <file>' for site list "
            "(CHR POS or CHR:POS/CHR_POS), or '--extract range <file>' "
            "for range list (CHR START END). No header."
        ),
    )
    opt.add_argument(
        "-snps-only",
        "--snps-only",
        action="store_true",
        default=False,
        help=(
            "Keep only simple A/C/G/T single-base SNP sites. "
            "Retained as a compatibility alias of --biallelic-only."
        ),
    )
    opt.add_argument(
        "-biallelic-only",
        "--biallelic-only",
        action="store_true",
        default=False,
        help=(
            "Keep only simple A/C/G/T single-base SNP sites. "
            "Despite the historical flag name, indels and other non-ATCG alleles are removed."
        ),
    )
    opt.add_argument(
        "-snp-name",
        "--snp-name",
        type=str,
        default=None,
        help=(
            "Override output SNP names with a CHR/POS template. "
            "Examples: 'chr_pos', 'chr*pos', '{chr}_{pos}', 'chr{chr}_{pos}'. "
            "Omit to inherit source names."
        ),
    )
    opt.add_argument(
        "-prune",
        "--prune",
        nargs=3,
        default=None,
        metavar=("WINDOW", "STEP", "R2"),
        help=(
            "LD prune with MAF-priority rule. Usage: "
            "--prune <window size[kb|bp]> <step size (variant ct)> <r^2 threshold>. "
            "Native Rust uses strict sliding-window + greedy semantics and "
            "founder-only LD calculations. "
            "Bare numeric windows are variant counts; use kb/bp suffixes for physical windows. "
            "Examples: --prune 500 50 0.2, --prune 500kb 50 0.2, --prune 100bp 5 0.2."
        ),
    )
    opt.add_argument(
        "-chr",
        "--chr",
        dest="chr_filter",
        nargs="+",
        default=None,
        help=(
            "Keep only variants on selected chromosome(s). Supports spaces/commas "
            "and numeric ranges, e.g. '--chr 1-4,22,XY'."
        ),
    )
    bp_help = (
        "Physical position range filter. Must be used with a single chromosome in --chr. "
        "Both --from-bp and --to-bp are inclusive."
    )
    opt.add_argument("-from-bp", "--from-bp", type=int, default=None, help=bp_help)
    opt.add_argument("-to-bp", "--to-bp", type=int, default=None, help=bp_help)
    return parser


def main() -> int:
    t_wall_start = time.monotonic()
    parser = build_parser()
    args, extras = parser.parse_known_args()
    if extras:
        parser.error("unrecognized arguments: " + " ".join(extras))
    resolve_common_runtime(args, parser, apply_device=False)
    pgen_input = bool(getattr(args, "pfile", None))
    if not (0.0 <= float(args.maf) <= 0.5):
        parser.error("-maf must be within [0, 0.5].")
    if not (0.0 <= float(args.geno) <= 1.0):
        parser.error("-geno must be within [0, 1.0].")
    if not (0.0 <= float(args.het) <= 1.0):
        parser.error("-het must be within [0, 1.0].")
    detected_threads = int(detect_effective_threads())
    requested_threads = int(args.thread)
    if requested_threads <= 0:
        args.thread = int(detected_threads)
        thread_capped = False
    else:
        args.thread = int(min(requested_threads, detected_threads))
        thread_capped = bool(requested_threads > detected_threads)
    apply_blas_thread_env(int(args.thread))
    try:
        prune_spec = _parse_prune_args(args.prune)
    except Exception as e:
        parser.error(str(e))
    try:
        output_site_limit = _resolve_max_output_sites_env()
    except ValueError as e:
        parser.error(str(e))
    try:
        snp_name_template = _normalize_snp_name_template(args.snp_name)
    except ValueError as e:
        parser.error(str(e))
    prune_streaming_io = _env_truthy("JX_GFORMAT_PRUNE_STREAMING_IO", "1")
    print_prune_kernel_stats = _env_truthy("JX_GFORMAT_PRINT_PRUNE_KERNEL_STATS", "0")

    gfile, default_prefix = determine_genotype_source(args)
    out_dir, outprefix, out_stem = apply_output_prefix_compat(args, default_prefix)
    out_fmt, out_prefix, out_path = _resolve_output_target(args)
    output_display = format_output_display(out_fmt, out_prefix, out_path)

    os.makedirs(str(out_dir), exist_ok=True, mode=0o755)
    configure_genotype_cache_from_out(str(out_dir))
    log_path = f"{out_prefix}.gformat.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path
    if thread_capped:
        logger.warning(
            f"Requested threads={requested_threads} exceeds detected available={detected_threads}; "
            f"using {int(args.thread)}."
        )
    extract_mode, extract_file = _parse_extract_arg(args.extract)
    chr_keys = _expand_chr_selector(args.chr_filter)

    emit_cli_config_and_log(
        logger,
        module_name="gformat",
        config_title="GFORMAT CONFIG",
        args=args,
        sections=[
            (
                "General",
                [
                    ("Genotype file", gfile),
                    ("Output format", out_fmt),
                    ("Keep samples", str(args.keep or "None")),
                    ("Extract", f"{extract_mode or 'None'}:{extract_file or 'None'}"),
                    ("Prune", (prune_spec.label() if prune_spec is not None else "None")),
                    (
                        "Output site limit",
                        (
                            str(output_site_limit)
                            if output_site_limit is not None
                            else "None"
                        ),
                    ),
                    ("Prune backend", "Rust (native, founder-aware)"),
                    (
                        "Prune PLINK I/O",
                        (
                            "streaming-low-memory"
                            if prune_streaming_io
                            else "packed-speed"
                        ),
                    ),
                    ("Chr filter", ",".join(sorted(chr_keys)) if chr_keys else "None"),
                    ("BP range", f"{args.from_bp if args.from_bp is not None else '-'}..{args.to_bp if args.to_bp is not None else '-'}"),
                    ("SNP name template", snp_name_template or "inherit"),
                    ("ATCG SNP only (--snps-only)", bool(args.snps_only)),
                    ("ATCG SNP only alias (--biallelic-only)", bool(args.biallelic_only)),
                    ("MAF threshold", float(args.maf)),
                    ("Miss threshold", float(args.geno)),
                    ("Het threshold", float(args.het)),
                ],
            )
        ],
        requested_threads=int(requested_threads),
        using_threads=int(args.thread),
        detected_threads=int(detected_threads),
        output_path=output_display,
        default_prog="jx gformat",
        line_max_chars=60,
    )

    columns = [
        Column("task", "Task", align="left", min_width=14, max_width=24),
        Column("samples", "Samples", align="right", fmt="int", min_width=8, optional=True),
        Column("kept", "Kept", align="right", fmt="int", min_width=7, optional=True),
        Column("dropped", "Dropped", align="right", fmt="int", min_width=7, optional=True),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    reporter = RunReporter(
        module="gformat",
        logger=logger,
        columns=columns,
        total_tasks=1,
        output_dir=str(out_dir),
        output_prefix=str(out_prefix),
        log_path=log_path,
        task_unit="step",
        suppress_legacy_file_info=True,
        run_start_ts=t_wall_start,
        progress_mode=getattr(args, "progress", None),
    )

    peak_rss_bytes: int | None = None
    run_status = "SUCCESS"
    run_error: str | None = None
    exit_code = 0
    prep_ended = False

    def _ensure_prep_ended() -> None:
        nonlocal prep_ended
        if not prep_ended:
            reporter.begin_tasks()
            prep_ended = True

    def _track_rss() -> int | None:
        nonlocal peak_rss_bytes
        cur, _peak = get_process_rss_bytes()
        if cur is not None:
            peak_rss_bytes = cur if peak_rss_bytes is None else max(peak_rss_bytes, cur)
        return cur

    def _run_body() -> None:
        if args.from_bp is not None and args.to_bp is not None and int(args.from_bp) > int(args.to_bp):
            raise ValueError("--from-bp cannot be greater than --to-bp.")
        if (args.from_bp is not None or args.to_bp is not None) and len(chr_keys) != 1:
            raise ValueError("--from-bp/--to-bp requires a single chromosome in --chr.")

        reporter.prep_stage("Validating inputs")
        checks: list[bool] = []
        if args.bfile or args.pfile:
            checks.append(ensure_plink_prefix_exists(logger, gfile, "Genotype PLINK prefix"))
        elif args.file:
            checks.append(ensure_file_input_exists(logger, gfile, "Genotype FILE input"))
        else:
            checks.append(ensure_file_exists(logger, gfile, "Genotype file"))
        if args.keep:
            checks.append(ensure_file_exists(logger, str(args.keep), "--keep file"))
        if extract_file:
            checks.append(ensure_file_exists(logger, str(extract_file), "--extract file"))
        if not ensure_all_true(checks):
            raise FileNotFoundError("Required input file(s) not found; see log for details.")

        if args.file and out_fmt in {"vcf", "hmp", "bfile", "pfile"} and (not _has_real_file_sites(gfile)):
            raise ValueError(
                f"{out_fmt.upper()} output from -file input requires real site metadata. "
                "Please provide a matching prefix.bsite/prefix.site or prefix.bim sidecar."
            )
        if snp_name_template is not None and out_fmt in {"txt", "npy"}:
            reporter.warn(
                f"--snp-name only affects outputs carrying SNP IDs (PLINK/VCF/HMP); "
                f"it has no effect for {out_fmt.upper()} output."
            )

        source_force_kind = "pgen" if pgen_input else None
        source_kind, _source_prefix, source_path = _resolve_input(
            gfile,
            force_kind=source_force_kind,
        )
        source_is_pgen = bool(
            source_kind == "plink"
            and (pgen_input or _is_pgen_prefix(str(_source_prefix)))
        )
        source_reader_input = (
            f"{_source_prefix}.pgen"
            if source_is_pgen and not str(_source_prefix).lower().endswith(".pgen")
            else str(_source_prefix)
        )
        use_direct_no_cache = bool(source_kind in {"vcf", "hmp", "txt"})
        txt_matrix_path: str | None = None
        txt_id_path: str | None = None
        txt_site_path: str | None = None

        extract_sites: list[tuple[str, int]] | None = None
        extract_ranges: list[tuple[str, int, int]] | None = None
        if extract_mode == "sites":
            extract_sites = _read_extract_sites(str(extract_file))
        elif extract_mode == "range":
            extract_ranges = _read_extract_ranges(str(extract_file))

        # Reader-side pushdown filters when possible.
        push_snp_sites: list[tuple[str, int]] | None = None
        push_bim_range: tuple[str, int, int] | None = None
        post_filter = SiteFilterSpec()

        if chr_keys:
            post_filter.chr_keys = set(chr_keys)
        if args.from_bp is not None:
            post_filter.bp_min = int(args.from_bp)
        if args.to_bp is not None:
            post_filter.bp_max = int(args.to_bp)

        if extract_sites:
            push_snp_sites = extract_sites
        if extract_ranges:
            if len(extract_ranges) == 1 and not post_filter.active():
                push_bim_range = extract_ranges[0]
            else:
                post_filter.ranges = extract_ranges

        # Optimize simple --chr + --from-bp/--to-bp into a direct bim_range pushdown.
        if (
            push_snp_sites is None
            and push_bim_range is None
            and extract_ranges is None
            and post_filter.chr_keys
            and len(post_filter.chr_keys) == 1
            and (post_filter.bp_min is not None or post_filter.bp_max is not None)
        ):
            c = next(iter(post_filter.chr_keys))
            start = int(post_filter.bp_min) if post_filter.bp_min is not None else 0
            end = int(post_filter.bp_max) if post_filter.bp_max is not None else 2_147_483_647
            push_bim_range = (c, start, end)
            post_filter = SiteFilterSpec()

        reader_model = "add"
        reader_het = float(args.het)
        reader_maf = float(args.maf)
        reader_missing = float(args.geno)
        reader_het_for_input = reader_het
        site_type_snps_only = _simple_snp_only_requested(
            snps_only=bool(args.snps_only),
            biallelic_only=bool(args.biallelic_only),
        )

        # Direct Rust packed path for PLINK -> PLINK conversion with all non-prune filters.
        # This keeps Python-side object construction minimal and sinks filtering/writing into Rust.
        if (
            prune_spec is None
            and source_kind == "plink"
            and (not source_is_pgen)
            and out_fmt == "bfile"
            and (not bool(args.snps_only))
            and (not bool(args.biallelic_only))
            and _bed_filter_to_plink_rust is not None
        ):
            direct_keep_sample_ids: list[str] | None = None
            if args.keep:
                direct_keep_sample_ids = _select_keep_samples_from_fam(
                    str(gfile),
                    str(args.keep),
                )

            reporter.prep(f"Genotype source: {format_path_for_display(gfile)}")
            reporter.prep(f"Output format: {out_fmt.upper()}")
            _ensure_prep_ended()

            call_args = dict(
                src_prefix=str(gfile),
                out_prefix=str(out_prefix),
                maf_threshold=float(args.maf),
                max_missing_rate=float(args.geno),
                fill_missing=False,
                model=reader_model,
                het_threshold=reader_het,
                sample_ids=direct_keep_sample_ids,
                snp_sites=push_snp_sites,
                bim_range=push_bim_range,
                chr_keys=(
                    sorted(list(post_filter.chr_keys))
                    if post_filter.chr_keys
                    else None
                ),
                bp_min=(int(post_filter.bp_min) if post_filter.bp_min is not None else None),
                bp_max=(int(post_filter.bp_max) if post_filter.bp_max is not None else None),
                ranges=post_filter.ranges,
                max_output_sites=output_site_limit,
            )

            with reporter.task("Filter & export") as task:
                direct_done = 0
                direct_total = 0
                task.begin_stage("Filtering")

                def _on_direct_filter_progress(done: int, total: int) -> None:
                    nonlocal direct_done, direct_total
                    try:
                        d = int(done)
                        t = int(total)
                    except Exception:
                        return
                    if t > 0:
                        direct_total = max(direct_total, t)
                    if direct_total > 0:
                        d = max(0, min(d, direct_total))
                        if d >= direct_done:
                            direct_done = d
                            task.progress(
                                direct_done,
                                direct_total,
                                stage="Filtering",
                                kind="determinate",
                            )

                t_direct = time.monotonic()
                try:
                    keep_n, scanned_n, out_n = _bed_filter_to_plink_rust(
                        **call_args,
                        progress_callback=_on_direct_filter_progress,
                        progress_every=0,
                    )
                except TypeError as ex:
                    emsg = str(ex).lower()
                    if ("keyword" not in emsg) and ("argument" not in emsg) and ("positional" not in emsg):
                        raise
                    legacy_call_args = dict(call_args)
                    legacy_call_args.pop("max_output_sites", None)
                    keep_n, scanned_n, out_n = _bed_filter_to_plink_rust(**legacy_call_args)
                scanned_n = int(scanned_n)
                if scanned_n > 0:
                    task.progress(
                        scanned_n,
                        scanned_n,
                        stage="Filtering",
                        kind="determinate",
                    )
                selected_n_sites = int(keep_n)
                dropped_n = int(max(0, scanned_n - selected_n_sites))
                if selected_n_sites <= 0:
                    raise ValueError(
                        "All variants were filtered out by filters (-extract/-chr/-from-bp/-to-bp/-maf/-geno/-het)."
                    )
                _rewrite_plink_bim_snp_names(str(out_prefix), snp_name_template)
                rss = _track_rss()
                elapsed = max(time.monotonic() - t_direct, 0.0)
                _register_gformat_artifacts(task, out_fmt, str(out_prefix), str(out_path))
                task.result(
                    status="SUCCESS",
                    task="Filter & export",
                    samples=int(out_n),
                    kept=selected_n_sites,
                    dropped=dropped_n,
                    time_s=elapsed,
                    rss_bytes=rss,
                )
            return

        reporter.prep_stage("Inspecting genotype metadata")
        n_sites: int | None = None
        if use_direct_no_cache and source_kind == "vcf":
            if source_path is None:
                raise ValueError(f"VCF source path not found: {gfile}")
            vcf_reader = VcfChunkReader(
                str(source_path),
                0.0,
                1.0,
                False,
                None,
                None,
                "add",
                0.02,
            )
            sample_ids = [str(x) for x in vcf_reader.sample_ids]
            # Avoid redundant full-file decompression/line-count pre-scan for
            # VCF/VCF.GZ; streaming conversion counts sites in a single pass.
            n_sites = None
        elif use_direct_no_cache and source_kind == "hmp":
            if source_path is None:
                raise ValueError(f"HMP source path not found: {gfile}")
            hmp_reader = HmpChunkReader(
                str(source_path),
                0.0,
                1.0,
                False,
                None,
                None,
                "add",
                0.02,
            )
            sample_ids = [str(x) for x in hmp_reader.sample_ids]
            # Avoid redundant full-file decompression/line-count pre-scan for
            # HMP/HMP.GZ; streaming conversion counts sites in a single pass.
            n_sites = None
        elif use_direct_no_cache and source_kind == "txt":
            txt_arg = str(args.file or gfile)
            txt_matrix_path, txt_id_path, txt_site_path = _resolve_txt_direct_paths(txt_arg)
            _ = (txt_matrix_path, txt_id_path, txt_site_path)
            sample_ids, n_sites = inspect_genotype_file(gfile)
        elif source_kind == "plink":
            if source_is_pgen:
                sample_ids, n_sites = inspect_genotype_file(
                    source_reader_input,
                    force_kind="pgen",
                )
            else:
                sample_ids, n_sites = _inspect_plink_prefix_light(str(_source_prefix))
        else:
            sample_ids, n_sites = inspect_genotype_file(gfile)

        keep_sample_ids: list[str] | None = None
        if args.keep:
            keep_list = _read_keep_samples(str(args.keep))
            keep_set = set(keep_list)
            keep_sample_ids = [str(s) for s in sample_ids if str(s) in keep_set]
            if len(keep_sample_ids) == 0:
                miss_preview = ", ".join(keep_list[:10])
                raise ValueError(f"--keep selected 0 samples. Missing examples: {miss_preview}")

        reporter.prep(f"Genotype source: {format_path_for_display(gfile)}")
        if keep_sample_ids is not None:
            reporter.prep(f"Samples: {len(keep_sample_ids):,} (kept from {len(sample_ids):,})")
        else:
            reporter.prep(f"Samples: {len(sample_ids):,}")
        reporter.prep(f"Input sites: {int(n_sites):,}" if n_sites is not None else "Input sites: streaming")
        reporter.prep(f"Output format: {out_fmt.upper()}")
        _track_rss()

        decode_chunk_size = 50_000

        use_rust_convert_direct = bool(
            _rust_convert_fastpath_enabled()
            and prune_spec is None
            and source_kind in {"plink", "vcf", "hmp"}
            and out_fmt in {"bfile", "pfile", "vcf", "hmp"}
            and push_snp_sites is None
            and push_bim_range is None
            and (not post_filter.active())
            and output_site_limit is None
        )
        if use_rust_convert_direct:
            direct_input = str(
                source_reader_input
                if source_is_pgen
                else (gfile if source_kind == "plink" else (source_path or gfile))
            )
            direct_output = str(
                out_prefix if out_fmt in {"bfile", "pfile"} else out_path
            )
            direct_out_fmt = (
                "plink"
                if out_fmt == "bfile"
                else ("pgen" if out_fmt == "pfile" else str(out_fmt))
            )
            out_n = int(len(keep_sample_ids) if keep_sample_ids is not None else len(sample_ids))
            known_total_sites = int(n_sites) if n_sites is not None else None
            progress_every = (
                max(1000, int(max(1, known_total_sites) // 200))
                if known_total_sites is not None
                else 10_000
            )
            _ensure_prep_ended()

            with reporter.task("Convert formats") as task:
                convert_done = 0
                convert_total: int | None = (
                    max(1, known_total_sites) if known_total_sites is not None else None
                )
                if convert_total is not None:
                    task.progress(0, convert_total, stage="Converting", kind="determinate")
                else:
                    task.begin_stage("Converting")

                def _on_convert_progress(done: int, total: int) -> None:
                    nonlocal convert_done, convert_total
                    try:
                        d = int(done)
                        t = int(total)
                    except Exception:
                        return
                    d = int(max(0, d))
                    if convert_total is None:
                        if t > 0:
                            convert_total = t
                            d = min(d, convert_total)
                            convert_done = d
                            task.progress(convert_done, convert_total, stage="Converting", kind="determinate")
                        return
                    if t > 0 and t != convert_total and convert_done == 0:
                        convert_total = t
                    d = int(min(d, max(1, convert_total)))
                    if d > convert_done:
                        convert_done = d
                        task.progress(convert_done, convert_total, stage="Converting", kind="determinate")

                t_direct = time.monotonic()
                convert_stats = convert_genotypes(
                    direct_input,
                    direct_output,
                    out_fmt=direct_out_fmt,
                    progress_callback=_on_convert_progress,
                    progress_every=int(progress_every),
                    threads=int(args.thread),
                    snps_only=bool(site_type_snps_only),
                    maf=float(args.maf),
                    geno=float(args.geno),
                    impute=False,
                    model=reader_model,
                    het=reader_het,
                    sample_ids=keep_sample_ids,
                    snp_name_template=snp_name_template,
                )
                kept_n = int(getattr(convert_stats, "n_sites_written", 0))
                seen_n = int(getattr(convert_stats, "n_sites_seen", 0))
                dropped_n = int(max(0, seen_n - kept_n))
                if seen_n > 0 and convert_total is not None:
                    final_tot = max(convert_total, seen_n)
                    task.progress(seen_n, final_tot, stage="Converting", kind="determinate")
                rss = _track_rss()
                elapsed = max(time.monotonic() - t_direct, 0.0)
                _register_gformat_artifacts(task, out_fmt, str(out_prefix), str(out_path))
                task.result(
                    status="SUCCESS",
                    task="Convert formats",
                    samples=out_n,
                    kept=kept_n,
                    dropped=dropped_n,
                    time_s=elapsed,
                    rss_bytes=rss,
                )
            return

        def _make_chunks() -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
            if use_direct_no_cache and source_kind == "vcf":
                if source_path is None:
                    raise ValueError(f"VCF source path not found: {gfile}")
                c = _iter_vcf_direct_chunks(
                    str(source_path),
                    chunk_size=decode_chunk_size,
                    sample_ids=keep_sample_ids,
                    maf_threshold=reader_maf,
                    max_missing_rate=reader_missing,
                    model=reader_model,
                    het_threshold=reader_het_for_input,
                    snp_sites=push_snp_sites,
                    bim_range=push_bim_range,
                    chr_keys=post_filter.chr_keys,
                    bp_min=post_filter.bp_min,
                    bp_max=post_filter.bp_max,
                    ranges=post_filter.ranges,
                )
            elif use_direct_no_cache and source_kind == "hmp":
                if source_path is None:
                    raise ValueError(f"HMP source path not found: {gfile}")
                c = _iter_hmp_direct_chunks(
                    str(source_path),
                    chunk_size=decode_chunk_size,
                    sample_ids=keep_sample_ids,
                    maf_threshold=reader_maf,
                    max_missing_rate=reader_missing,
                    model=reader_model,
                    het_threshold=reader_het_for_input,
                    snp_sites=push_snp_sites,
                    bim_range=push_bim_range,
                    chr_keys=post_filter.chr_keys,
                    bp_min=post_filter.bp_min,
                    bp_max=post_filter.bp_max,
                    ranges=post_filter.ranges,
                )
            elif use_direct_no_cache and source_kind == "txt":
                if txt_matrix_path is None or txt_id_path is None:
                    raise ValueError("Internal error: text input paths are unresolved.")
                c = _iter_txt_direct_chunks(
                    str(txt_matrix_path),
                    id_path=str(txt_id_path),
                    site_path=txt_site_path,
                    chunk_size=decode_chunk_size,
                    sample_ids=keep_sample_ids,
                    maf_threshold=reader_maf,
                    max_missing_rate=reader_missing,
                    model=reader_model,
                    het_threshold=reader_het_for_input,
                    snp_sites=push_snp_sites,
                    bim_range=push_bim_range,
                    chr_keys=post_filter.chr_keys,
                    bp_min=post_filter.bp_min,
                    bp_max=post_filter.bp_max,
                    ranges=post_filter.ranges,
                )
            else:
                c = load_genotype_chunks(
                    source_reader_input if source_is_pgen else gfile,
                    chunk_size=decode_chunk_size,
                    maf=reader_maf,
                    missing_rate=reader_missing,
                    impute=False,
                    model=reader_model,
                    het=reader_het_for_input,
                    snps_only=bool(site_type_snps_only),
                    sample_ids=keep_sample_ids,
                    snp_sites=push_snp_sites,
                    bim_range=push_bim_range,
                    chr_keys=(
                        sorted(list(post_filter.chr_keys))
                        if post_filter.chr_keys
                        else None
                    ),
                    bp_min=(int(post_filter.bp_min) if post_filter.bp_min is not None else None),
                    bp_max=(int(post_filter.bp_max) if post_filter.bp_max is not None else None),
                    ranges=(
                        [(str(c), int(s), int(e)) for c, s, e in post_filter.ranges]
                        if post_filter.ranges
                        else None
                    ),
                    force_kind=("pgen" if source_is_pgen else None),
                )
            for geno, sites in c:
                filtered_geno, filtered_sites = _apply_site_type_filters(
                    geno,
                    sites,
                    snps_only=bool(args.snps_only),
                    biallelic_only=bool(args.biallelic_only),
                )
                if len(filtered_sites) == 0:
                    continue
                yield filtered_geno, filtered_sites

        need_selected_count = (
            bool(push_snp_sites)
            or (push_bim_range is not None)
            or post_filter.active()
            or bool(args.snps_only)
            or bool(args.biallelic_only)
            or (float(args.maf) > 0.0)
            or (float(args.geno) < 1.0)
            or (float(args.het) < 1.0)
            or (use_direct_no_cache and out_fmt in {"npy", "txt"})
            or (prune_spec is not None)
        )
        selected_n_sites: int | None = int(n_sites) if n_sites is not None else None
        pruned_geno: np.ndarray | None = None
        pruned_sites: list[SiteInfo] | None = None
        packed_prune_keep_mask: np.ndarray | None = None
        packed_prune_packed: np.ndarray | None = None
        packed_prune_source_prefix: str | None = None
        rust_prune_direct_done = False
        out_sample_ids = keep_sample_ids if keep_sample_ids is not None else [str(s) for s in sample_ids]

        if prune_spec is not None:
            prune_pre_sites = 0
            has_prune_prefilters = bool(
                keep_sample_ids is not None
                or push_snp_sites is not None
                or push_bim_range is not None
                or post_filter.active()
                or bool(site_type_snps_only)
                or float(args.maf) > 0.0
                or float(args.geno) < 1.0
                or float(args.het) < 1.0
            )
            use_packed_prune_fastpath = bool(
                source_kind == "plink"
                and (not source_is_pgen)
                and out_fmt == "bfile"
                and _bed_packed_ld_prune_maf_priority is not None
                and keep_sample_ids is None
                and push_snp_sites is None
                and push_bim_range is None
                and (not post_filter.active())
                and (not bool(site_type_snps_only))
                and float(args.maf) <= 0.0
                and float(args.geno) >= 1.0
                and float(args.het) >= 1.0
            )
            use_selected_stream_prune_direct = bool(
                source_kind == "plink"
                and (not source_is_pgen)
                and out_fmt == "bfile"
                and keep_sample_ids is None
                and has_prune_prefilters
                and _bed_prune_selected_to_plink_rust is not None
                and prune_streaming_io
            )
            use_masked_stream_prune_direct = bool(
                source_kind == "plink"
                and (not source_is_pgen)
                and out_fmt == "bfile"
                and keep_sample_ids is None
                and has_prune_prefilters
                and (not use_selected_stream_prune_direct)
                and _bed_prune_mask_to_plink_rust is not None
                and prune_streaming_io
            )
            if (
                use_packed_prune_fastpath
                and _packed_prune_kernel_stats is not None
            ):
                try:
                    _packed_prune_kernel_stats(reset=True)
                except Exception:
                    pass
            use_rust_prune_direct = bool(
                use_packed_prune_fastpath
                and out_fmt == "bfile"
                and keep_sample_ids is None
                and _bed_prune_to_plink_rust is not None
                and prune_streaming_io
            )
            use_rust_prune_filtered_direct = bool(
                source_kind == "plink"
                and (not source_is_pgen)
                and out_fmt == "bfile"
                and has_prune_prefilters
                and (not bool(site_type_snps_only))
                and (
                    keep_sample_ids is not None
                    or (
                        (not use_selected_stream_prune_direct)
                        and (not use_masked_stream_prune_direct)
                    )
                )
                and _bed_filter_to_plink_rust is not None
                and _bed_prune_to_plink_rust is not None
            )

            will_direct_write = bool(
                use_rust_prune_direct
                or use_rust_prune_filtered_direct
                or use_selected_stream_prune_direct
                or use_masked_stream_prune_direct
            )
            reporter.total_tasks = 1 if will_direct_write else 2
            _ensure_prep_ended()

            prune_label = "LD prune & export" if will_direct_write else "LD prune"
            with reporter.task(prune_label) as task:
                t_prune = time.monotonic()
                if use_rust_prune_direct:
                    chrom_bridge = _ChromPruneTaskBridge(task, total_hint=n_sites)
                    task.begin_stage("LD pruning")
                    call_args = dict(
                        src_prefix=str(gfile),
                        out_prefix=str(out_prefix),
                        window_bp=(
                            int(prune_spec.window_bp)
                            if prune_spec.window_bp is not None
                            else None
                        ),
                        window_variants=(
                            int(prune_spec.window_variants)
                            if prune_spec.window_variants is not None
                            else None
                        ),
                        step_variants=int(prune_spec.step_variants),
                        r2_threshold=float(prune_spec.r2_threshold),
                        threads=int(args.thread),
                        max_output_sites=output_site_limit,
                    )
                    try:
                        keep_n, total_n = _bed_prune_to_plink_rust(
                            **call_args,
                            chrom_progress_callback=chrom_bridge.update,
                            progress_every=0,
                        )
                    except TypeError as ex:
                        emsg = str(ex).lower()
                        if ("keyword" not in emsg) and ("argument" not in emsg) and ("positional" not in emsg):
                            raise
                        legacy_call_args = dict(call_args)
                        legacy_call_args.pop("max_output_sites", None)
                        keep_n, total_n = _bed_prune_to_plink_rust(**legacy_call_args)
                    total_n = int(total_n)
                    keep_n = int(keep_n)
                    prune_pre_sites = total_n
                    selected_n_sites = keep_n
                    rust_prune_direct_done = True
                elif use_rust_prune_filtered_direct:
                    filter_done = 0
                    filter_total = max(1, int(n_sites or 1))
                    prune_done = 0
                    prune_total = 0
                    phase_offset = 0
                    task.progress(0, filter_total, stage="Filtering", kind="determinate")

                    def _on_filter_progress(done: int, total: int) -> None:
                        nonlocal filter_done, filter_total
                        try:
                            d = int(done)
                            t = int(total)
                        except Exception:
                            return
                        t = int(max(1, t))
                        if filter_done == 0 and t != filter_total:
                            filter_total = t
                        d = int(max(0, min(d, filter_total)))
                        if d > filter_done:
                            filter_done = d
                            task.progress(filter_done, filter_total, stage="Filtering", kind="determinate")

                    def _on_prune_progress(done: int, total: int) -> None:
                        nonlocal filter_done, prune_done, prune_total, phase_offset
                        try:
                            d = int(done)
                            t = int(total)
                        except Exception:
                            return
                        if phase_offset <= 0:
                            filter_done = max(filter_done, filter_total)
                            phase_offset = int(filter_done)
                        prune_total = int(max(1, t))
                        d = int(max(0, min(d, prune_total)))
                        if d >= prune_done:
                            prune_done = d
                            task.progress(
                                phase_offset + prune_done,
                                phase_offset + prune_total,
                                stage="LD pruning",
                                kind="determinate",
                            )

                    keep_n, total_n, pre_n, _wall, out_n = _ld_prune_with_rust_filtered_pipeline(
                        src_prefix=str(gfile),
                        out_prefix=str(out_prefix),
                        spec=prune_spec,
                        threads=int(args.thread),
                        maf_threshold=float(args.maf),
                        max_missing_rate=float(args.geno),
                        model=reader_model,
                        het_threshold=reader_het,
                        sample_ids=keep_sample_ids,
                        snp_sites=push_snp_sites,
                        bim_range=push_bim_range,
                        chr_keys=(
                            sorted(list(post_filter.chr_keys))
                            if post_filter.chr_keys
                            else None
                        ),
                        bp_min=(int(post_filter.bp_min) if post_filter.bp_min is not None else None),
                        bp_max=(int(post_filter.bp_max) if post_filter.bp_max is not None else None),
                        ranges=post_filter.ranges,
                        logger=logger,
                        filter_progress_callback=_on_filter_progress,
                        filter_progress_every=0,
                        prune_progress_callback=_on_prune_progress,
                        prune_progress_every=max(1000, int(max(1, int(n_sites or 1) // 200))),
                        max_output_sites=output_site_limit,
                    )
                    prune_pre_sites = int(pre_n)
                    selected_n_sites = int(keep_n)
                    rust_prune_direct_done = True
                    if keep_sample_ids is not None and int(out_n) != int(len(keep_sample_ids)):
                        reporter.warn(
                            f"Rust filtered-prune sample count mismatch: "
                            f"writer={int(out_n)}, expected={int(len(keep_sample_ids))}"
                        )
                    final_tot = max(1, phase_offset + max(1, int(total_n)))
                    task.progress(final_tot, final_tot, stage="LD pruning", kind="determinate")
                elif use_selected_stream_prune_direct:
                    task.begin_stage("LD pruning")
                    keep_n, pre_n, _wall = _ld_prune_with_selected_first_streaming_pipeline(
                        src_prefix=str(gfile),
                        out_prefix=str(out_prefix),
                        spec=prune_spec,
                        threads=int(args.thread),
                        maf_threshold=float(args.maf),
                        max_missing_rate=float(args.geno),
                        het_threshold=float(args.het),
                        snps_only=bool(args.snps_only),
                        biallelic_only=bool(args.biallelic_only),
                        snp_sites=push_snp_sites,
                        bim_range=push_bim_range,
                        chr_keys=(
                            sorted(list(post_filter.chr_keys))
                            if post_filter.chr_keys
                            else None
                        ),
                        bp_min=(int(post_filter.bp_min) if post_filter.bp_min is not None else None),
                        bp_max=(int(post_filter.bp_max) if post_filter.bp_max is not None else None),
                        ranges=post_filter.ranges,
                        max_output_sites=output_site_limit,
                    )
                    prune_pre_sites = int(pre_n)
                    selected_n_sites = int(keep_n)
                    rust_prune_direct_done = True
                elif use_masked_stream_prune_direct:
                    task.begin_stage("LD pruning")
                    keep_n, pre_n, _wall = _ld_prune_with_mask_first_streaming_pipeline(
                        src_prefix=str(gfile),
                        out_prefix=str(out_prefix),
                        spec=prune_spec,
                        threads=int(args.thread),
                        maf_threshold=float(args.maf),
                        max_missing_rate=float(args.geno),
                        het_threshold=float(args.het),
                        snps_only=bool(args.snps_only),
                        biallelic_only=bool(args.biallelic_only),
                        snp_sites=push_snp_sites,
                        bim_range=push_bim_range,
                        chr_keys=(
                            sorted(list(post_filter.chr_keys))
                            if post_filter.chr_keys
                            else None
                        ),
                        bp_min=(int(post_filter.bp_min) if post_filter.bp_min is not None else None),
                        bp_max=(int(post_filter.bp_max) if post_filter.bp_max is not None else None),
                        ranges=post_filter.ranges,
                        max_output_sites=output_site_limit,
                    )
                    prune_pre_sites = int(pre_n)
                    selected_n_sites = int(keep_n)
                    rust_prune_direct_done = True
                elif use_packed_prune_fastpath:
                    task.begin_stage("LD pruning")
                    keep_mask, sites_all, packed_raw, _packed_n = _ld_prune_with_maf_priority_packed_plink(
                        gfile,
                        prune_spec,
                        threads=int(args.thread),
                    )
                    packed_prune_keep_mask = np.asarray(keep_mask, dtype=bool).reshape(-1)
                    packed_prune_packed = np.ascontiguousarray(
                        np.asarray(packed_raw, dtype=np.uint8)
                    )
                    packed_prune_source_prefix = str(gfile)
                    prune_pre_sites = int(len(sites_all))
                    keep_n = int(np.sum(keep_mask))
                else:
                    task.begin_stage("LD pruning")
                    geno_all, sites_all = _stack_chunks(_make_chunks())
                    if geno_all.shape[0] <= 0 or len(sites_all) == 0:
                        raise ValueError(
                            "All variants were filtered out before LD prune "
                            "(-extract/-chr/-from-bp/-to-bp/-maf/-geno/-het)."
                        )
                    keep_mask = _ld_prune_with_maf_priority(
                        geno_all,
                        sites_all,
                        prune_spec,
                    )
                    prune_pre_sites = int(len(sites_all))
                    keep_n = int(np.sum(keep_mask))

                if int(keep_n) <= 0:
                    raise ValueError(
                        "All variants were filtered out by LD prune; "
                        "try a looser --prune r^2 threshold or larger window."
                    )

                if not rust_prune_direct_done:
                    if use_packed_prune_fastpath:
                        kept_sites = [sites_all[i] for i in np.flatnonzero(keep_mask)]
                        push_snp_sites = [(str(s.chrom), int(s.pos)) for s in kept_sites]
                        pruned_geno = None
                        pruned_sites = None
                    else:
                        pruned_geno = np.asarray(geno_all[keep_mask, :], dtype=np.float32)
                        pruned_sites = [sites_all[i] for i in np.flatnonzero(keep_mask)]
                    selected_n_sites = int(keep_n)

                if (
                    use_packed_prune_fastpath
                    and _packed_prune_kernel_stats is not None
                ):
                    try:
                        (
                            k_backend,
                            avx2_available,
                            neon_available,
                            force_scalar,
                            total_calls,
                            avx2_calls,
                            neon_calls,
                            scalar_calls,
                            avx2_hit_rate,
                        ) = _packed_prune_kernel_stats(reset=False)
                        stats_msg = (
                            "Prune kernel stats: "
                            f"backend={k_backend}, "
                            f"avx2_available={int(bool(avx2_available))}, "
                            f"neon_available={int(bool(neon_available))}, "
                            f"force_scalar={int(bool(force_scalar))}, "
                            f"dot_calls={int(total_calls)}, "
                            f"avx2_calls={int(avx2_calls)}, "
                            f"neon_calls={int(neon_calls)}, "
                            f"scalar_calls={int(scalar_calls)}, "
                            f"avx2_hit_rate={float(avx2_hit_rate):.4f}"
                        )
                        if print_prune_kernel_stats:
                            logger.info(stats_msg)
                        else:
                            _log_status_file_only(logger, stats_msg)
                    except Exception:
                        pass

                dropped_n = int(max(0, int(prune_pre_sites) - int(selected_n_sites or 0)))
                if rust_prune_direct_done:
                    _rewrite_plink_bim_snp_names(str(out_prefix), snp_name_template)
                    _register_gformat_artifacts(task, out_fmt, str(out_prefix), str(out_path))
                rss = _track_rss()
                elapsed = max(time.monotonic() - t_prune, 0.0)
                task.result(
                    status="SUCCESS",
                    task=prune_label,
                    samples=len(out_sample_ids),
                    kept=int(selected_n_sites or 0),
                    dropped=dropped_n,
                    time_s=elapsed,
                    rss_bytes=rss,
                )
            if rust_prune_direct_done:
                return
        elif need_selected_count and out_fmt == "npy":
            # NPY memmap requires known target shape; keep pre-count only for this path.
            reporter.prep_stage("Counting filtered sites for NPY")
            selected_n_sites = _count_sites_from_chunks(_make_chunks())
            if selected_n_sites <= 0:
                raise ValueError("All variants were filtered out by filters (-extract/-chr/-from-bp/-to-bp/-maf/-geno/-het).")
        elif need_selected_count:
            # Single-pass mode: write and count simultaneously, then backfill site count.
            selected_n_sites = None

        _ensure_prep_ended()

        def _make_output_chunks() -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
            if pruned_geno is not None and pruned_sites is not None:
                return _iter_snp_named_chunks(
                    _iter_chunks_from_matrix(
                        pruned_geno,
                        pruned_sites,
                        chunk_size=decode_chunk_size,
                    ),
                    snp_name_template,
                )
            return _iter_snp_named_chunks(_make_chunks(), snp_name_template)

        write_label = f"Write {out_fmt.upper()}"
        with reporter.task(write_label) as task:
            t_write = time.monotonic()
            # Fast path for PLINK->PLINK when prune was done on packed BED:
            # avoid decode/re-encode by writing BED subset directly.
            if (
                out_fmt == "bfile"
                and packed_prune_keep_mask is not None
                and packed_prune_packed is not None
                and packed_prune_source_prefix is not None
                and keep_sample_ids is None
            ):
                task.begin_stage("Writing PLINK")
                _write_plink_subset_from_packed(
                    src_prefix=str(packed_prune_source_prefix),
                    out_prefix=str(out_prefix),
                    packed=np.asarray(packed_prune_packed, dtype=np.uint8),
                    keep_mask=np.asarray(packed_prune_keep_mask, dtype=bool),
                    max_output_sites=output_site_limit,
                )
                _rewrite_plink_bim_snp_names(str(out_prefix), snp_name_template)
                written_sites = int(selected_n_sites or int(np.sum(packed_prune_keep_mask)))
            else:
                write_counted_sites = [0]
                output_chunks: Iterator[tuple[np.ndarray, list[SiteInfo]]] = _make_output_chunks()
                if selected_n_sites is None:
                    first_chunk, output_chunks = _peek_chunk_iterator(output_chunks)
                    if first_chunk is None:
                        raise ValueError("All variants were filtered out by filters (-extract/-chr/-from-bp/-to-bp/-maf/-geno/-het).")
                    output_chunks = _iter_counted_chunks(output_chunks, write_counted_sites)

                if out_fmt == "vcf":
                    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                    written_sites = _save_genotype_streaming_reported(
                        out_path,
                        out_sample_ids,
                        output_chunks,
                        fmt="vcf",
                        total_snps=(int(selected_n_sites) if selected_n_sites is not None else None),
                        task=task,
                        stage="Writing VCF",
                    )
                elif out_fmt == "hmp":
                    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                    written_sites = _save_genotype_streaming_reported(
                        out_path,
                        out_sample_ids,
                        output_chunks,
                        fmt="hmp",
                        total_snps=(int(selected_n_sites) if selected_n_sites is not None else None),
                        task=task,
                        stage="Writing HMP",
                    )
                elif out_fmt == "bfile":
                    Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
                    written_sites = _save_genotype_streaming_reported(
                        out_prefix,
                        out_sample_ids,
                        output_chunks,
                        fmt="plink",
                        total_snps=(int(selected_n_sites) if selected_n_sites is not None else None),
                        task=task,
                        stage="Writing PLINK",
                    )
                elif out_fmt == "pfile":
                    Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
                    written_sites = _save_genotype_streaming_reported(
                        out_prefix,
                        out_sample_ids,
                        output_chunks,
                        fmt="pgen",
                        total_snps=(int(selected_n_sites) if selected_n_sites is not None else None),
                        task=task,
                        stage="Writing PGEN",
                    )
                elif out_fmt == "txt":
                    written_sites = _write_text_output_reported(
                        out_path,
                        out_sample_ids,
                        output_chunks,
                        total_sites=(int(selected_n_sites) if selected_n_sites is not None else None),
                        task=task,
                        reporter=reporter,
                    )
                else:
                    if selected_n_sites is None:
                        raise RuntimeError("Internal error: selected_n_sites must be known for NPY output.")
                    written_sites = _write_npy_output_reported(
                        out_path,
                        out_sample_ids,
                        output_chunks,
                        total_sites=int(selected_n_sites),
                        task=task,
                        reporter=reporter,
                    )

                if selected_n_sites is None:
                    selected_n_sites = int(write_counted_sites[0] or written_sites)
                    if selected_n_sites <= 0:
                        raise ValueError("All variants were filtered out by filters (-extract/-chr/-from-bp/-to-bp/-maf/-geno/-het).")
                else:
                    written_sites = int(written_sites or selected_n_sites)

            rss = _track_rss()
            elapsed = max(time.monotonic() - t_write, 0.0)
            _register_gformat_artifacts(task, out_fmt, str(out_prefix), str(out_path))
            task.result(
                status="SUCCESS",
                task=write_label,
                samples=len(out_sample_ids),
                kept=int(written_sites),
                dropped=None,
                time_s=elapsed,
                rss_bytes=rss,
            )

    try:
        _run_body()
    except KeyboardInterrupt:
        run_status = "CANCELLED"
        run_error = "Interrupted by user (Ctrl+C)."
        exit_code = 130
    except Exception as exc:
        run_status = "FAILED"
        run_error = str(exc)
        exit_code = 1
    finally:
        _track_rss()
        reporter.finish(
            status=run_status,
            error=run_error,
            extra_stats=build_rss_stats(task_sampled_peak_bytes=peak_rss_bytes),
        )
    return exit_code


if __name__ == "__main__":
    from janusx.script._common.interrupt import force_exit, install_interrupt_handlers
    install_interrupt_handlers()
    try:
        rc = main()
    except BrokenPipeError:
        raise SystemExit(1)
    except KeyboardInterrupt:
        force_exit(130, "Interrupted by user (Ctrl+C).")
    raise SystemExit(rc)
