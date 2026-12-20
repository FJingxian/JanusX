# -*- coding: utf-8 -*-
"""
JanusX: Efficient Genotype Merger (gmerge)

Supported inputs
----------------
- `-vcf/--vcf`   : one or more VCF / VCF.GZ files
- `-hmp/--hmp`   : one or more HMP / HMP.GZ files
- `-bfile/--bfile`: one or more PLINK prefixes
- `-file/--file` : one or more text / npy genotype matrices

Notes
-----
- `-file` inputs must carry `prefix.id`.
- `-file` inputs accept site metadata via `prefix.site` or `prefix.bim`.
- Output can be written as PLINK, VCF.GZ, text matrix, or NPY matrix.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import socket
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

import numpy as np
import pandas as pd

from janusx._plink import normalize_plink_prefix

from ._common.cli_args import (
    add_common_prefix_arg,
    add_common_runtime_args,
    resolve_common_runtime,
)
from ._common.config_render import emit_cli_config_and_log
from ._common.genoio import (
    GENOTYPE_TEXT_SUFFIXES,
    build_prefix_candidates,
    discover_id_sidecar_path,
    discover_site_path,
    find_duplicates,
    strip_known_suffix,
    write_npy_output,
    write_text_output,
)
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.genocache import configure_genotype_cache_from_out
from ._common.log import get_log_path, setup_logging
from ._common.outprefix import apply_output_prefix_compat
from ._common.pathcheck import (
    ensure_all_true,
    ensure_file_exists,
    ensure_plink_prefix_exists,
    format_path_for_display,
    safe_expanduser,
)
from ._common.reporting import (
    Column,
    RunReporter,
    build_rss_stats,
    get_process_rss_bytes,
)
from janusx.gfreader import (
    SiteInfo,
    inspect_genotype_file,
    load_genotype_chunks,
    prepare_cli_input_cache,
)
from janusx.gfreader.gfreader import PlinkStreamWriter, _to_i8_snp_major
from janusx.gfreader.gmerge import merge


@dataclass
class SiteProvider:
    chrom: np.ndarray
    pos: np.ndarray
    ref: np.ndarray
    alt: np.ndarray

    @classmethod
    def from_table(cls, path: str, n_sites: int) -> "SiteProvider":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Site table not found: {p}")

        if p.suffix.lower() == ".bim":
            df = pd.read_csv(p, sep=r"\s+", header=None, dtype=str)
            if df.shape[1] < 6:
                raise ValueError(f"Invalid BIM file: {p}")
            chrom = df.iloc[:, 0].astype(str).to_numpy(dtype=object)
            pos = pd.to_numeric(df.iloc[:, 3], errors="raise").astype(np.int64).to_numpy()
            ref = df.iloc[:, 4].astype(str).to_numpy(dtype=object)
            alt = df.iloc[:, 5].astype(str).to_numpy(dtype=object)
        else:
            raw = pd.read_csv(p, sep=None, engine="python", header=None, dtype=str)
            if raw.shape[1] < 4:
                raise ValueError(f"Invalid site table: {p}")
            first_row = [str(x).strip().lower() for x in raw.iloc[0].tolist()]
            has_header = any(
                token in {"#chrom", "chrom", "chr", "chromosome", "pos", "bp", "position", "ps", "ref", "alt", "a0", "a1"}
                for token in first_row
            )

            if not has_header:
                chrom = raw.iloc[:, 0].astype(str).to_numpy(dtype=object)
                pos = pd.to_numeric(raw.iloc[:, 1], errors="raise").astype(np.int64).to_numpy()
                ref = raw.iloc[:, 2].astype(str).to_numpy(dtype=object)
                alt = raw.iloc[:, 3].astype(str).to_numpy(dtype=object)
            else:
                df = pd.read_csv(p, sep=None, engine="python")
                col_map = {str(c).strip().lower(): c for c in df.columns}

                def pick(cands: Sequence[str], label: str) -> str:
                    for cand in cands:
                        hit = col_map.get(str(cand).strip().lower())
                        if hit is not None:
                            return str(hit)
                    raise ValueError(
                        f"Unable to find {label} column in {p}. Available columns: {list(df.columns)}"
                    )

                chr_col = pick(
                    ["#CHROM", "CHROM", "chrom", "CHR", "chr", "chromosome"],
                    "chromosome",
                )
                pos_col = pick(
                    ["POS", "pos", "BP", "bp", "Position", "position", "PS", "ps"],
                    "position",
                )
                ref_col = pick(
                    ["REF", "ref", "A0", "a0", "ref_allele", "REF_ALLELE"],
                    "REF/A0",
                )
                alt_col = pick(
                    ["ALT", "alt", "A1", "a1", "alt_allele", "ALT_ALLELE"],
                    "ALT/A1",
                )

                chrom = df[chr_col].astype(str).to_numpy(dtype=object)
                pos = pd.to_numeric(df[pos_col], errors="raise").astype(np.int64).to_numpy()
                ref = df[ref_col].astype(str).to_numpy(dtype=object)
                alt = df[alt_col].astype(str).to_numpy(dtype=object)

        if len(pos) != int(n_sites):
            raise ValueError(
                f"Site row count mismatch: {p} has {len(pos)} rows, expected {n_sites}"
            )
        return cls(chrom=chrom, pos=pos, ref=ref, alt=alt)

    def is_dummy(self) -> bool:
        n = len(self.pos)
        if n == 0:
            return True
        chrom_dummy = bool(np.all(self.chrom.astype(str) == "N"))
        ref_dummy = bool(np.all(self.ref.astype(str) == "N"))
        alt_dummy = bool(np.all(self.alt.astype(str) == "N"))
        pos_dummy = bool(
            np.array_equal(self.pos.astype(np.int64), np.arange(1, n + 1, dtype=np.int64))
        )
        return chrom_dummy and ref_dummy and alt_dummy and pos_dummy

    def slice(self, start: int, end: int) -> list[SiteInfo]:
        return [
            SiteInfo(
                str(self.chrom[i]),
                int(self.pos[i]),
                f"{self.chrom[i]}_{self.pos[i]}",
                str(self.ref[i]),
                str(self.alt[i]),
            )
            for i in range(start, end)
        ]


@dataclass
class PreparedInput:
    original: str
    merge_path: str
    display_kind: str
    n_sites: int


@dataclass
class FileInputSource:
    matrix_kind: str
    matrix_path: str
    sample_ids: list[str]
    n_sites: int
    site_provider: SiteProvider
    iter_selected_chunks: Callable[[int], Iterator[tuple[np.ndarray, list[SiteInfo]]]]


def _basename_no_suffix(path: str) -> str:
    return os.path.basename(strip_known_suffix(path.rstrip("/")))


def _read_id_sidecar(path: str) -> list[str]:
    ids: list[str] = []
    with open(path, "r", encoding="utf-8") as fr:
        for lineno, raw in enumerate(fr, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 1:
                raise ValueError(f"{path}:{lineno}: expected 1 sample ID per line")
            ids.append(parts[0])
    if not ids:
        raise ValueError(f"Empty sample ID sidecar: {path}")
    dup = find_duplicates(ids)
    if dup:
        raise ValueError(f"Duplicate sample IDs in sidecar: {', '.join(dup[:10])}")
    return ids


def _discover_file_matrix(file_arg: str) -> tuple[str, str, list[str]]:
    raw_prefix, prefixes = build_prefix_candidates(file_arg, text_suffixes=GENOTYPE_TEXT_SUFFIXES)

    npy_candidates = []
    raw = safe_expanduser(file_arg)
    if raw.suffix.lower() == ".npy":
        npy_candidates.append(str(raw))
    npy_candidates.extend([f"{p}.npy" for p in prefixes])

    seen: set[str] = set()
    for cand in npy_candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if Path(cand).exists():
            return "npy", cand, prefixes

    text_candidates = []
    if raw.suffix.lower() in GENOTYPE_TEXT_SUFFIXES:
        text_candidates.append(str(raw))
    for prefix in prefixes:
        for ext in GENOTYPE_TEXT_SUFFIXES:
            text_candidates.append(f"{prefix}{ext}")

    seen.clear()
    for cand in text_candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if Path(cand).exists():
            return "text", cand, prefixes

    raise FileNotFoundError(
        f"Unable to resolve -file input: {file_arg}. "
        f"Checked prefix candidates: {', '.join(prefixes)}"
    )


def _discover_id_path(matrix_path: str, prefixes: Sequence[str]) -> list[str]:
    id_path = discover_id_sidecar_path(matrix_path, prefixes)
    if id_path is not None:
        return _read_id_sidecar(id_path)
    raise FileNotFoundError(
        f"Unable to find sample IDs for matrix {matrix_path}. "
        "Provide a matching prefix.id sidecar."
    )


def _build_file_source(file_arg: str, delimiter: str | None = None) -> FileInputSource:
    matrix_kind, matrix_path, prefixes = _discover_file_matrix(file_arg)
    site_path = discover_site_path(prefixes)
    if site_path is None:
        raise ValueError(
            f"-file input requires real site metadata (.site or .bim): {file_arg}"
        )
    sample_ids = _discover_id_path(matrix_path, prefixes)

    if matrix_kind == "npy":
        matrix = np.load(matrix_path, mmap_mode="r")
        if matrix.ndim != 2:
            raise ValueError(
                f"NumPy genotype matrix must be 2D (n_sites, n_samples); got {matrix.shape}"
            )
        if int(matrix.shape[1]) != len(sample_ids):
            raise ValueError(
                f"Sample ID count mismatch for {matrix_path}: "
                f"matrix columns={int(matrix.shape[1])}, sample IDs={len(sample_ids)}"
            )
        provider = SiteProvider.from_table(site_path, int(matrix.shape[0]))
        if provider.is_dummy():
            raise ValueError(f"Detected dummy site metadata for -file input: {site_path}")
        sample_index = {sid: i for i, sid in enumerate(sample_ids)}

        def iter_chunks(chunk_size: int):
            total = int(matrix.shape[0])
            selected_idx = list(range(len(sample_ids)))
            for start in range(0, total, int(chunk_size)):
                end = min(total, start + int(chunk_size))
                block = np.asarray(matrix[start:end, :][:, selected_idx], dtype=np.float32)
                yield block, provider.slice(start, end)

        return FileInputSource(
            matrix_kind="npy",
            matrix_path=matrix_path,
            sample_ids=list(sample_ids),
            n_sites=int(matrix.shape[0]),
            site_provider=provider,
            iter_selected_chunks=iter_chunks,
        )

    sample_ids2, n_sites = inspect_genotype_file(matrix_path, delimiter=delimiter)
    if list(sample_ids2) != list(sample_ids):
        raise ValueError(
            f"Sample ID sidecar mismatch for {matrix_path}: "
            "prefix.id does not match detected sample order."
        )
    provider = SiteProvider.from_table(site_path, int(n_sites))
    if provider.is_dummy():
        raise ValueError(f"Detected dummy site metadata for -file input: {site_path}")

    def iter_chunks(chunk_size: int):
        offset = 0
        for block, _ in load_genotype_chunks(
            matrix_path,
            chunk_size=int(chunk_size),
            maf=0.0,
            missing_rate=1.0,
            impute=False,
            delimiter=delimiter,
        ):
            n_rows = int(block.shape[0])
            yield np.asarray(block, dtype=np.float32), provider.slice(offset, offset + n_rows)
            offset += n_rows

    return FileInputSource(
        matrix_kind="text",
        matrix_path=matrix_path,
        sample_ids=list(sample_ids),
        n_sites=int(n_sites),
        site_provider=provider,
        iter_selected_chunks=iter_chunks,
    )


def _check_file_input_resolvable(logger, src: str) -> bool:
    try:
        _build_file_source(src)
        return True
    except Exception as exc:
        logger.error(f"Input FILE not found or unresolved: {src}")
        logger.error(str(exc))
        return False


def _infer_default_prefix(
    vcf_inputs: Sequence[str],
    hmp_inputs: Sequence[str],
    bfile_inputs: Sequence[str],
    file_inputs: Sequence[str],
) -> str:
    all_inputs = list(vcf_inputs) + list(hmp_inputs) + list(bfile_inputs) + list(file_inputs)
    if not all_inputs:
        return "merged"
    return f"{_basename_no_suffix(all_inputs[0])}.merge"


def _resolve_output(format_name: str, outdir: str, prefix: str) -> tuple[str, str]:
    fmt = str(format_name).lower()
    base = os.path.join(outdir, prefix)
    if fmt == "plink":
        return fmt, base
    if fmt == "vcf":
        return fmt, f"{base}.vcf.gz"
    if fmt == "txt":
        return fmt, f"{base}.txt"
    if fmt == "npy":
        return fmt, f"{base}.npy"
    raise ValueError(f"Unsupported format: {format_name}")


def _read_fam_sample_names(prefix: str) -> list[str]:
    fam = f"{normalize_plink_prefix(str(prefix))}.fam"
    out: list[str] = []
    with open(fam, "r", encoding="utf-8") as fr:
        for lineno, raw in enumerate(fr, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"{fam}:{lineno}: malformed FAM line")
            fid, iid = parts[0], parts[1]
            out.append(f"{fid}_{iid}" if fid not in {"", "0"} else iid)
    return out


def _write_plink_streaming_quiet(
    out_prefix: str,
    sample_ids: Sequence[str],
    chunks,
    *,
    flush_every_chunks: int = 20,
) -> int:
    sids = [str(s) for s in sample_ids]
    if not sids:
        raise ValueError("sample_ids is empty")
    writer = PlinkStreamWriter(str(out_prefix), sids, None)
    written = 0
    chunk_idx = 0
    try:
        for geno_chunk, sites in chunks:
            gi8 = _to_i8_snp_major(geno_chunk)
            sites_list = list(sites)
            writer.write_chunk(gi8, sites_list)
            written += len(sites_list)
            chunk_idx += 1
            if flush_every_chunks > 0 and (chunk_idx % flush_every_chunks == 0):
                writer.flush()
    finally:
        writer.close()
    return written


def _prepare_file_inputs(
    file_inputs: Sequence[str],
    cache_dir: str,
    logger,
    reporter: RunReporter | None = None,
) -> list[PreparedInput]:
    def _plink_prefix_complete(prefix: str) -> bool:
        return all(Path(f"{prefix}.{ext}").is_file() for ext in ("bed", "bim", "fam"))

    def _remove_plink_prefix(prefix: str) -> None:
        for ext in ("bed", "bim", "fam"):
            path = Path(f"{prefix}.{ext}")
            if path.exists():
                path.unlink()

    def _file_cache_prefix(
        src: str,
        matrix_path: str,
        site_path: str,
        id_path: str,
    ) -> str:
        base = _basename_no_suffix(src) or "file"
        key = "||".join(
            os.path.abspath(p)
            for p in (matrix_path, site_path, id_path)
        )
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
        return os.path.join(cache_dir, f"~{base}.gmergefile.{digest}")

    prepared: list[PreparedInput] = []
    for idx, src in enumerate(file_inputs, start=1):
        if reporter is not None:
            reporter.prep_stage(f"Preparing FILE input {idx}/{len(file_inputs)}")
        logger.info(f"Preparing -file input {idx}/{len(file_inputs)}: {src}")
        file_source = _build_file_source(src)
        _matrix_kind, matrix_path, prefixes = _discover_file_matrix(src)
        site_path = discover_site_path(prefixes)
        if site_path is None:
            raise ValueError(f"-file input requires real site metadata (.site or .bim): {src}")
        id_path = discover_id_sidecar_path(matrix_path, prefixes)
        if id_path is None:
            raise FileNotFoundError(
                f"Unable to find sample IDs for matrix {matrix_path}. "
                "Provide a matching prefix.id sidecar."
            )

        cache_prefix = _file_cache_prefix(src, matrix_path, site_path, id_path)
        source_mtime = max(
            os.path.getmtime(path)
            for path in (matrix_path, site_path, id_path)
        )
        cache_files = [f"{cache_prefix}.bed", f"{cache_prefix}.bim", f"{cache_prefix}.fam"]
        cache_exists = any(Path(path).exists() for path in cache_files)
        cache_ready = _plink_prefix_complete(cache_prefix)
        cache_fresh = cache_ready and min(os.path.getmtime(path) for path in cache_files) >= source_mtime

        if cache_fresh:
            logger.info(
                "Reusing FILE PLINK cache: "
                f"{format_path_for_display(src)} -> {format_path_for_display(cache_prefix)}"
            )
        else:
            if cache_exists:
                logger.info(
                    "Rebuilding stale/incomplete FILE PLINK cache: "
                    f"{format_path_for_display(cache_prefix)}"
                )
                _remove_plink_prefix(cache_prefix)
            desc = f"Caching FILE input {idx}/{len(file_inputs)} as PLINK"
            if reporter is not None:
                reporter.prep_stage(desc)
            _write_plink_streaming_quiet(
                cache_prefix,
                file_source.sample_ids,
                file_source.iter_selected_chunks(50_000),
            )
            logger.info(f"{desc} finished.")
        prepared.append(
            PreparedInput(
                original=src,
                merge_path=cache_prefix,
                display_kind=f"file:{file_source.matrix_kind}:cache",
                n_sites=int(file_source.n_sites),
            )
        )
    return prepared


def _prepare_cache_backed_inputs(
    inputs: Sequence[str],
    *,
    force_kind: str,
    label: str,
    threads: int,
    logger,
    reporter: RunReporter | None = None,
) -> list[PreparedInput]:
    prepared: list[PreparedInput] = []
    for idx, src in enumerate(inputs, start=1):
        desc = f"Preparing {label} input {idx}/{len(inputs)}"
        if reporter is not None:
            reporter.prep_stage(desc)
        cache_prefix = str(
            prepare_cli_input_cache(
                src,
                force_kind=force_kind,
                snps_only=False,
                threads=int(max(0, threads)),
            )
        )
        _, n_sites = inspect_genotype_file(cache_prefix)
        logger.info(
            f"{label} input normalized to PLINK cache: "
            f"{format_path_for_display(src)} -> {format_path_for_display(cache_prefix)}"
        )
        prepared.append(
            PreparedInput(
                original=src,
                merge_path=cache_prefix,
                display_kind=f"{force_kind}:cache",
                n_sites=int(n_sites),
            )
        )
    return prepared


def _prepare_bfile_inputs(inputs: Sequence[str]) -> list[PreparedInput]:
    prepared: list[PreparedInput] = []
    for src in inputs:
        _, n_sites = inspect_genotype_file(src)
        prepared.append(
            PreparedInput(
                original=src,
                merge_path=src,
                display_kind="bfile",
                n_sites=int(n_sites),
            )
        )
    return prepared


def _merge_progress_every(total_sites: int) -> int:
    return int(max(1, max(1, int(total_sites)) // 200))


def _run_merge_with_task(
    *,
    merge_inputs: Sequence[str],
    merge_out: str,
    merge_fmt: str,
    sample_prefix: bool,
    maf: float,
    geno: float,
    task,
    progress_total: int,
):
    if progress_total <= 0:
        task.begin_stage("Merging")
        return merge(
            inputs=merge_inputs,
            out=merge_out,
            out_fmt=merge_fmt,
            sample_prefix=bool(sample_prefix),
            maf=float(maf),
            geno=float(geno),
            check_exists=True,
            return_dict=True,
        )

    merge_total = max(1, int(progress_total))
    task.progress(0, merge_total, stage="Merging", kind="determinate")

    def _on_merge_progress(done: int, total: int) -> None:
        nonlocal merge_total
        try:
            d = int(done)
            t = int(total)
        except Exception:
            return
        if t > 0:
            merge_total = max(1, t)
        d = max(0, min(d, merge_total))
        task.progress(d, merge_total, stage="Merging", kind="determinate")

    stats, d = merge(
        inputs=merge_inputs,
        out=merge_out,
        out_fmt=merge_fmt,
        sample_prefix=bool(sample_prefix),
        maf=float(maf),
        geno=float(geno),
        progress_callback=_on_merge_progress,
        progress_total=int(progress_total),
        progress_every=_merge_progress_every(progress_total),
        check_exists=True,
        return_dict=True,
    )
    task.progress(merge_total, merge_total, stage="Merging", kind="determinate")
    return stats, d


def build_parser() -> CliArgumentParser:
    parser = CliArgumentParser(
        prog="jx gmerge",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx gmerge -vcf a.vcf.gz b.vcf.gz -fmt vcf",
                "jx gmerge -hmp a.hmp.gz b.hmp.gz -fmt plink",
                "jx gmerge -bfile A B -o merged_dir/panel -fmt plink",
                "jx gmerge -vcf a.vcf.gz -file matrix_prefix -fmt txt",
            ]
        ),
    )

    req = parser.add_argument_group("Input Arguments")
    req.add_argument(
        "-vcf",
        "--vcf",
        nargs="+",
        action="extend",
        default=None,
        help="Input VCF / VCF.GZ files (repeatable).",
    )
    req.add_argument(
        "-hmp",
        "--hmp",
        nargs="+",
        action="extend",
        default=None,
        help="Input HMP / HMP.GZ files (repeatable).",
    )
    req.add_argument(
        "-bfile",
        "--bfile",
        nargs="+",
        action="extend",
        default=None,
        help="Input PLINK prefixes (repeatable).",
    )
    req.add_argument(
        "-file",
        "--file",
        nargs="+",
        action="extend",
        default=None,
        help=(
            "Input genotype text/NumPy matrices or prefixes (repeatable). "
            "If prefix-matched .npy exists, it is preferred. "
            "Requires prefix.id. Site metadata: prefix.site or prefix.bim."
        ),
    )

    opt = parser.add_argument_group("Optional Arguments")
    opt.add_argument(
        "-fmt",
        "--fmt",
        dest="format_name",
        choices=["plink", "vcf", "txt", "npy"],
        default="vcf",
        help="Output genotype format: plink, vcf, txt, npy (default: vcf.gz).",
    )
    add_common_runtime_args(
        opt,
        out=True,
        out_default=".",
        out_help_profile="default",
        thread=True,
        default_threads=0,
        thread_help_text=(
            "Threads used while preparing reusable PLINK caches for VCF/HMP inputs "
            "(default: %(default)s)."
        ),
        thread_aliases=("-thread",),
        memory=True,
        verbose=True,
    )
    add_common_prefix_arg(opt, default=None, help_profile="first_input")
    opt.add_argument(
        "-sample-prefix",
        "--sample-prefix",
        action="store_true",
        default=False,
        help="Prefix sample IDs by dataset index (D1_, D2_, ...). Default: off.",
    )
    opt.add_argument(
        "-maf",
        "--maf",
        type=float,
        default=0.0,
        help="Drop merged sites with MAF below this threshold (range: 0-0.5; default: %(default)s).",
    )
    opt.add_argument(
        "-geno",
        "--geno",
        type=float,
        default=1.0,
        help="Drop merged sites with missing rate above this threshold (range: 0-1; default: %(default)s).",
    )
    return parser


def _validate_gmerge_args(args: argparse.Namespace) -> None:
    if args.thread is not None and int(args.thread) < 0:
        raise ValueError("-t/--thread must be >= 0 (0 = auto).")
    if not (0.0 <= float(args.maf) <= 0.5):
        raise ValueError("--maf must be within [0, 0.5].")
    if not (0.0 <= float(args.geno) <= 1.0):
        raise ValueError("--geno must be within [0, 1.0].")


def main(log: bool = True) -> int:
    t_wall_start = time.monotonic()
    parser = build_parser()
    args = parser.parse_args()
    resolve_common_runtime(args, parser, apply_device=False)
    try:
        _validate_gmerge_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    vcf_inputs = [str(x) for x in (args.vcf or [])]
    hmp_inputs = [str(x) for x in (args.hmp or [])]
    bfile_inputs = [str(x) for x in (args.bfile or [])]
    file_inputs = [str(x) for x in (args.file or [])]
    threads = int(max(0, int(args.thread or 0)))

    total_inputs = len(vcf_inputs) + len(hmp_inputs) + len(bfile_inputs) + len(file_inputs)
    if total_inputs < 2:
        raise ValueError(
            "At least 2 inputs are required across -vcf/-hmp/-bfile/-file."
        )

    outdir, outprefix, prefix = apply_output_prefix_compat(
        args,
        _infer_default_prefix(vcf_inputs, hmp_inputs, bfile_inputs, file_inputs),
        fallback_prefix="gmerge",
    )
    os.makedirs(outdir, mode=0o755, exist_ok=True)
    configure_genotype_cache_from_out(outdir)

    log_path = f"{outprefix}.merge.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    final_format, final_output = _resolve_output(args.format_name, outdir, prefix)

    if log:
        input_rows: list[tuple[str, str]] = []
        for idx, src in enumerate(vcf_inputs, start=1):
            input_rows.append((f"VCF {idx}", src))
        for idx, src in enumerate(hmp_inputs, start=1):
            input_rows.append((f"HMP {idx}", src))
        for idx, src in enumerate(bfile_inputs, start=1):
            input_rows.append((f"BFILE {idx}", src))
        for idx, src in enumerate(file_inputs, start=1):
            input_rows.append((f"FILE {idx}", src))
        emit_cli_config_and_log(
            logger,
            module_name="gmerge",
            config_title="GMERGE CONFIG",
            args=args,
            sections=[
                ("Inputs", input_rows),
                (
                    "General",
                    [
                        ("Format", final_format),
                        ("Sample prefix", bool(args.sample_prefix)),
                        ("MAF", args.maf),
                        ("GENO", args.geno),
                        ("Log file", log_path),
                    ],
                ),
            ],
            using_threads=int(threads),
            output_prefix=outprefix,
            output_path=final_output,
            default_prog="jx gmerge",
            line_max_chars=60,
        )

    columns = [
        Column("task", "Task", align="left", min_width=14, max_width=24),
        Column("samples", "Samples", align="right", fmt="int", min_width=8, optional=True),
        Column("sites", "Sites", align="right", fmt="int", min_width=8, optional=True),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    total_tasks = 2 if final_format in {"txt", "npy"} else 1
    reporter = RunReporter(
        module="gmerge",
        logger=logger,
        columns=columns,
        total_tasks=total_tasks,
        output_dir=outdir,
        output_prefix=outprefix,
        log_path=log_path,
        task_unit="step",
        suppress_legacy_file_info=True,
        run_start_ts=t_wall_start,
        progress_mode=getattr(args, "progress", None),
    )

    peak_rss_bytes: int | None = None

    def _sample_rss_bytes() -> int | None:
        nonlocal peak_rss_bytes
        cur, _peak = get_process_rss_bytes()
        if cur is not None:
            peak_rss_bytes = cur if peak_rss_bytes is None else max(peak_rss_bytes, cur)
        return cur

    run_status = "SUCCESS"
    run_error: str | None = None
    exit_code = 0

    try:
        reporter.prep_stage("Validating inputs")
        checks: list[bool] = []
        for src in vcf_inputs:
            checks.append(ensure_file_exists(logger, src, "Input VCF file"))
        for src in hmp_inputs:
            checks.append(ensure_file_exists(logger, src, "Input HMP file"))
        for src in bfile_inputs:
            checks.append(ensure_plink_prefix_exists(logger, src, "Input PLINK prefix"))
        for src in file_inputs:
            checks.append(_check_file_input_resolvable(logger, src))
        if not ensure_all_true(checks):
            raise FileNotFoundError("One or more input genotype files are missing or invalid.")

        needs_tmpdir = final_format in {"txt", "npy"}
        tmp_ctx = (
            tempfile.TemporaryDirectory(prefix=f".janusx_gmerge_{prefix}_", dir=outdir)
            if needs_tmpdir
            else nullcontext(None)
        )

        with tmp_ctx as tmpdir:
            prepared_inputs: list[PreparedInput] = []
            prepared_inputs.extend(
                _prepare_cache_backed_inputs(
                    vcf_inputs,
                    force_kind="vcf",
                    label="VCF",
                    threads=threads,
                    logger=logger,
                    reporter=reporter,
                )
            )
            prepared_inputs.extend(
                _prepare_cache_backed_inputs(
                    hmp_inputs,
                    force_kind="hmp",
                    label="HMP",
                    threads=threads,
                    logger=logger,
                    reporter=reporter,
                )
            )
            if bfile_inputs:
                reporter.prep_stage(f"Inspecting {len(bfile_inputs)} PLINK input(s)")
            prepared_inputs.extend(_prepare_bfile_inputs(bfile_inputs))
            prepared_inputs.extend(
                _prepare_file_inputs(
                    file_inputs,
                    outdir,
                    logger,
                    reporter=reporter,
                )
            )

            merge_inputs = [item.merge_path for item in prepared_inputs]
            merge_progress_total = int(sum(int(item.n_sites) for item in prepared_inputs))

            reporter.prep(f"Inputs: {len(prepared_inputs)} dataset(s), {merge_progress_total:,} total sites")
            reporter.prep(f"Output: {final_format} ({format_path_for_display(final_output)})")
            reporter.begin_tasks()

            merge_out = final_output
            merge_fmt = final_format
            postconvert_source: str | None = None
            if final_format in {"txt", "npy"}:
                if tmpdir is None:
                    raise RuntimeError("Temporary directory is required for text/npy merge output.")
                merge_out = os.path.join(tmpdir, "merged_tmp")
                merge_fmt = "plink"
                postconvert_source = merge_out

            with reporter.task("Merge genotypes") as task:
                t0 = time.monotonic()
                stats, d = _run_merge_with_task(
                    merge_inputs=merge_inputs,
                    merge_out=merge_out,
                    merge_fmt=merge_fmt,
                    sample_prefix=bool(args.sample_prefix),
                    maf=float(args.maf),
                    geno=float(args.geno),
                    task=task,
                    progress_total=merge_progress_total,
                )
                rss = _sample_rss_bytes()
                elapsed = max(time.monotonic() - t0, 0.0)
                n_samples_total = int(d.get("n_samples_total", 0) or 0)
                n_sites_written = int(d.get("n_sites_written", 0) or 0)
                task.diagnostic_section(
                    "Merge Summary",
                    [
                        ("Final output", format_path_for_display(final_output)),
                        ("Final format", final_format),
                        ("Total inputs", len(prepared_inputs)),
                        ("Sample counts per input", d.get("sample_counts")),
                        ("Total samples", n_samples_total),
                        ("Sites written", n_sites_written),
                        ("Union sites seen", d.get("n_sites_union_seen")),
                        ("Dropped multiallelic", d.get("n_sites_dropped_multiallelic")),
                        ("Dropped non-SNP", d.get("n_sites_dropped_non_snp")),
                        ("Dropped by MAF", d.get("n_sites_dropped_maf")),
                        ("Dropped by GENO", d.get("n_sites_dropped_geno")),
                        ("Per-input present sites", d.get("per_input_present_sites")),
                        ("Per-input unaligned sites", d.get("per_input_unaligned_sites")),
                        ("Per-input absent sites", d.get("per_input_absent_sites")),
                    ],
                )
                if final_format == "plink":
                    for ext in ("bed", "bim", "fam"):
                        p = f"{final_output}.{ext}"
                        if os.path.exists(p):
                            task.artifact(p, kind="genotype")
                elif final_format == "vcf":
                    if os.path.exists(final_output):
                        task.artifact(final_output, kind="genotype")
                task.result(
                    status="SUCCESS",
                    task="Merge genotypes",
                    samples=n_samples_total,
                    sites=n_sites_written,
                    time_s=elapsed,
                    rss_bytes=rss,
                )

            if final_format in {"txt", "npy"}:
                export_label = f"Export {final_format.upper()}"
                with reporter.task(export_label) as task:
                    t0 = time.monotonic()
                    task.begin_stage(f"Writing {final_format}")
                    sample_ids = _read_fam_sample_names(postconvert_source)
                    _, n_sites = inspect_genotype_file(postconvert_source)
                    chunks = load_genotype_chunks(
                        postconvert_source,
                        chunk_size=50_000,
                        maf=0.0,
                        missing_rate=1.0,
                        impute=False,
                    )
                    if final_format == "txt":
                        write_text_output(
                            final_output,
                            sample_ids,
                            chunks,
                            total_sites=int(n_sites),
                        )
                    else:
                        write_npy_output(
                            final_output,
                            sample_ids,
                            chunks,
                            total_sites=int(n_sites),
                        )
                    rss = _sample_rss_bytes()
                    elapsed = max(time.monotonic() - t0, 0.0)
                    base = strip_known_suffix(final_output)
                    for p in (final_output, f"{base}.id", f"{base}.site"):
                        if os.path.exists(p):
                            task.artifact(p, kind="genotype")
                    task.result(
                        status="SUCCESS",
                        task=export_label,
                        samples=len(sample_ids),
                        sites=int(n_sites),
                        time_s=elapsed,
                        rss_bytes=rss,
                    )
    except KeyboardInterrupt:
        run_status = "CANCELLED"
        run_error = "Interrupted by user (Ctrl+C)."
        exit_code = 130
    except Exception as exc:
        run_status = "FAILED"
        run_error = str(exc)
        exit_code = 1
    finally:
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
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(rc)
