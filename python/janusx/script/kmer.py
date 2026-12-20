from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import logging
import os
import re
import signal
import threading
import time
from pathlib import Path

try:
    from janusx import janusx as jxrs
except Exception:
    jxrs = None

from ._common.cli_args import (
    add_common_prefix_arg,
    add_common_runtime_args,
    cap_working_budget_gb,
    resolve_common_runtime,
    validate_mem_decode_gb,
)
from ._common.config_render import emit_cli_config_and_log
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.interrupt import force_exit
from ._common.log import get_log_path, setup_logging
from ._common.outprefix import apply_output_prefix_compat
from ._common.pathcheck import safe_expanduser
from ._common.progress import _emit_to_file_handlers
from ._common.reporting import (
    Column,
    RunReporter,
    build_rss_stats,
    get_process_rss_bytes,
)
from ._common.threads import detect_effective_threads

KFC_URL = "https://github.com/lrobidou/KFC"


def _require_rust_backend() -> None:
    if jxrs is None or not hasattr(jxrs, "kmer_count_run"):
        raise RuntimeError(
            "JanusX Rust extension is unavailable or missing `kmer_count_run`. "
            "Please rebuild/install the extension first."
        )


def _infer_single_input_type(path: str) -> str:
    low = str(path).lower()
    if low.endswith((".fq", ".fastq", ".fq.gz", ".fastq.gz", ".fq.zst", ".fastq.zst")):
        return "fastq"
    if low.endswith(
        (
            ".fa",
            ".fasta",
            ".fna",
            ".fa.gz",
            ".fasta.gz",
            ".fna.gz",
            ".fa.zst",
            ".fasta.zst",
            ".fna.zst",
        )
    ):
        return "multiline-fasta"

    if low.endswith(".zst"):
        return "auto"

    opener = gzip.open if low.endswith(".gz") else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = str(line).strip()
                if s == "":
                    continue
                if s.startswith(">"):
                    return "multiline-fasta"
                if s.startswith("@"):
                    return "fastq"
                break
    except Exception:
        pass
    return "auto"


def _infer_input_type(paths: list[str]) -> str:
    if not paths:
        raise ValueError("No input file provided.")
    kinds = {_infer_single_input_type(p) for p in paths}
    if len(kinds) == 1:
        return next(iter(kinds))
    return "auto"


def _env_flag(name: str, default: bool = False) -> bool:
    raw = str(os.environ.get(name, "")).strip().lower()
    if raw == "":
        return bool(default)
    return raw in {"1", "true", "yes", "on"}


def _default_prefix_from_input(paths: list[str]) -> str:
    if not paths:
        return "kmer"
    name = Path(str(paths[0])).name
    lower = name.lower()
    for comp_ext in (".gz", ".zst"):
        if lower.endswith(comp_ext):
            name = name[: -len(comp_ext)]
            lower = name.lower()
            break
    for ext in (".fastq", ".fq", ".fasta", ".fa", ".fna"):
        if lower.endswith(ext):
            name = name[: -len(ext)]
            break
    name = re.sub(r"[^\w.\-]+", "_", str(name)).strip("._-")
    return name if name else "kmer"


def _normalize_prefix(path_or_prefix: str) -> str:
    p = str(path_or_prefix).strip()
    if p == "":
        raise ValueError("Output prefix cannot be empty.")
    low = p.lower()
    if low.endswith(".jxk"):
        return p[: -len(".jxk")]
    return p


@contextmanager
def _cooperative_sigint_scope():
    """Temporarily deliver the first SIGINT as KeyboardInterrupt so Rust cleans up temp files."""
    sigint = getattr(signal, "SIGINT", None)
    if sigint is None:
        yield
        return
    prev_handler = signal.getsignal(sigint)
    interrupted_once = False

    def _cooperative_handler(signum, frame) -> None:
        nonlocal interrupted_once
        if not interrupted_once:
            interrupted_once = True
            raise KeyboardInterrupt
        if callable(prev_handler):
            prev_handler(signum, frame)
        else:
            force_exit(130, "Interrupted by user (Ctrl+C).", signum=int(signum))

    installed = False
    try:
        signal.signal(sigint, _cooperative_handler)
        installed = True
    except Exception:
        installed = False
    try:
        yield
    finally:
        if installed:
            try:
                signal.signal(sigint, prev_handler)
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = CliArgumentParser(
        prog="jx kmer",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx kmer -fa genome.fa.gz -o out/sample_k19 -k 19 -t 8",
                "jx kmer -fq sample.fastq.gz -o out/sample_k19 -k 19 -t 8",
                "jx kmer -fq read_1.fq.gz read_2.fq.gz -o out/sample_pe -k 31 -ci 1",
                "Common params: -fa/-fq/-t/-o/-k/-mem",
                "Count params: -ci/-cx/-q/--counter-max/--tmp-dir",
            ]
        ),
        description=(
            "Native Rust k-mer counting workflow for a single genome FASTA (-fa) or "
            "single/paired-end FASTQ reads (-fq, up to 2 files) (1 <= k <= 31). "
            "Generates a single-sample JanusX k-mer database (<prefix>.jxk) with u16 counts and <prefix>.kmer.log. "
            f"For k > 31, use KFC ({KFC_URL})."
        ),
    )
    common_group = parser.add_argument_group("Common arguments")
    count_group = parser.add_argument_group("Kmer count optional arguments")

    input_group = common_group.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "-fa",
        "--fa",
        type=str,
        action="append",
        default=None,
        metavar="FASTA",
        help="Single genome FASTA(.gz/.zst) file to count into one .jxk database.",
    )
    input_group.add_argument(
        "-fq",
        "--fq",
        nargs="+",
        action="append",
        default=None,
        metavar="FASTQ",
        help="Single-end or paired-end FASTQ(.gz/.zst) reads (1 or 2 files max) to count into one .jxk database.",
    )

    add_common_runtime_args(
        common_group,
        out=True,
        out_default=".",
        out_help_profile="default",
        thread=True,
        default_threads=8,
        thread_help_profile="default",
        memory=True,
        vram=False,
        decode=True,
        decode_default=8,
        decode_dest="limit_mem_gb",
        decode_metavar="MEMORY",
        decode_help_text=(
            "Advanced runtime spill memory budget in GB before spilling bucket runs to disk "
            "(default: %(default)s)."
        ),
    )
    add_common_prefix_arg(common_group, default=None, help_profile="first_input")
    common_group.add_argument(
        "-k",
        "--kmer-len",
        type=int,
        default=19,
        help=f"K-mer length (1..31, default: 19). For k > 31, use KFC ({KFC_URL}).",
    )
    common_group.add_argument(
        "-limit-mem",
        "--limit-mem",
        dest="limit_mem_gb",
        metavar="MEMORY",
        type=float,
        help=argparse.SUPPRESS,
    )
    common_group.add_argument(
        "-m",
        "--max-ram-gb",
        dest="limit_mem_gb",
        type=float,
        help=argparse.SUPPRESS,
    )

    count_group.add_argument(
        "-ci",
        "--cutoff-min",
        type=int,
        default=2,
        help="Minimal k-mer count cutoff (default: 2).",
    )
    count_group.add_argument(
        "-cx",
        "--cutoff-max",
        type=int,
        default=1_000_000_000,
        help="Maximal k-mer count cutoff (default: 1000000000).",
    )
    count_group.add_argument(
        "-q",
        "--min-qual",
        type=int,
        default=0,
        help=(
            "Minimum Phred+33 base quality for FASTQ inputs; bases below this threshold "
            "break k-mer windows (0..93, 0 disables filtering, default: 0)."
        ),
    )
    count_group.add_argument(
        "--counter-max",
        type=int,
        default=65_535,
        help="Maximum stored u16 counter value in .jxk (1..65535, default: 65535).",
    )
    count_group.add_argument(
        "--tmp-dir",
        type=str,
        default=None,
        help="Temporary directory for spill runs when exceeding -mem (default: <out>.jxk_tmp).",
    )

    parser.add_argument(
        "-count",
        "--count",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    return parser


def main() -> int:
    t_wall_start = time.monotonic()
    parser = build_parser()
    args = parser.parse_args()
    rt = resolve_common_runtime(args, parser, apply_device=False)

    validate_mem_decode_gb(float(args.limit_mem_gb), parser)
    eff_mem_gb, _capped = cap_working_budget_gb(
        float(args.limit_mem_gb),
        available_bytes=rt.available_host_bytes,
        fraction=0.85,
    )
    max_ram_bytes = int(max(0.0, float(eff_mem_gb)) * float(1024**3))
    min_kmer_bytes = 64 * 1024 * 1024
    if max_ram_bytes < min_kmer_bytes:
        parser.error(
            f"Effective memory budget ({max_ram_bytes / (1024**2):.1f} MiB) is below the "
            "minimum 64.0 MiB required by jx kmer."
        )
    args.limit_mem_gb = float(max_ram_bytes) / float(1024**3)
    args._max_ram_bytes = int(max_ram_bytes)
    if int(args.kmer_len) <= 0:
        parser.error("-k/--kmer-len must be within [1, 31].")
    if int(args.kmer_len) > 31:
        parser.error(
            f"-k/--kmer-len={int(args.kmer_len)} exceeds the native JanusX limit (k <= 31). "
            f"For large-k counting (k > 31), use KFC ({KFC_URL})."
        )
    if not (1 <= int(args.counter_max) <= 65_535):
        parser.error("--counter-max must be within [1, 65535] (u16 storage).")
    if int(args.cutoff_min) < 1:
        parser.error("-ci/--cutoff-min must be >= 1.")
    if int(args.cutoff_max) < int(args.cutoff_min):
        parser.error("-cx/--cutoff-max must be >= -ci/--cutoff-min.")
    if not (0 <= int(args.min_qual) <= 93):
        parser.error("-q/--min-qual must be within [0, 93] (Phred+33).")

    if args.fa is not None:
        fa_list = [str(x) for x in args.fa]
        if len(fa_list) != 1:
            parser.error(
                f"-fa/--fa accepts exactly 1 genome FASTA file, got {len(fa_list)}."
            )
        input_files = [str(safe_expanduser(fa_list[0]))]
        input_type = "multiline-fasta"
    else:
        fq_list = [str(x) for group in (args.fq or []) for x in group]
        if not (1 <= len(fq_list) <= 2):
            parser.error(
                f"-fq/--fq accepts 1 (single-end) or 2 (paired-end) FASTQ files, got {len(fq_list)}."
            )
        input_files = [str(safe_expanduser(x)) for x in fq_list]
        input_type = "fastq"

    auto_prefix = _default_prefix_from_input(input_files)
    _out_dir_str, outprefix_raw, _out_stem = apply_output_prefix_compat(
        args,
        auto_prefix,
        fallback_prefix="kmer",
    )
    output_prefix = _normalize_prefix(outprefix_raw)
    out_dir = safe_expanduser(Path(output_prefix).parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parent = Path(output_prefix).parent
    if str(out_parent) not in {"", "."}:
        out_parent.mkdir(parents=True, exist_ok=True)
    log_path = f"{output_prefix}.kmer.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    detected_threads = max(1, int(detect_effective_threads()))
    requested_threads = max(1, int(args.thread))
    threads = min(requested_threads, detected_threads)
    canonical = _env_flag("JANUSX_KMER_CANONICAL", default=True)
    tmp_dir = str(safe_expanduser(args.tmp_dir)) if args.tmp_dir else f"{output_prefix}.jxk_tmp"
    auto_tmp_dir = not bool(args.tmp_dir)

    emit_cli_config_and_log(
        logger,
        module_name="KMER",
        sections=[
            (
                "Input",
                [
                    ("Files", len(input_files)),
                    ("Input type", input_type),
                    ("Canonical", bool(canonical)),
                ],
            ),
            (
                "Counting",
                [
                    ("K", int(args.kmer_len)),
                    ("Cutoff min", int(args.cutoff_min)),
                    ("Cutoff max", int(args.cutoff_max)),
                    ("Counter max", int(args.counter_max)),
                    ("Min qual (FASTQ)", int(args.min_qual)),
                ],
            ),
        ],
        args=args,
        requested_threads=requested_threads,
        using_threads=threads,
        detected_threads=detected_threads,
        working_budget=float(args.limit_mem_gb),
        runtime_extra_rows=[("Tmp dir", tmp_dir)],
        output_prefix=output_prefix,
        output_extra_rows=[("Log file", log_path)],
        default_prog="jx kmer",
    )

    columns = [
        Column("task", "Sample", align="left", min_width=12, max_width=22),
        Column("sequences", "Seqs", align="left", fmt="int", min_width=8, optional=True, agg="sum"),
        Column("unique", "Unique", align="left", fmt="int", min_width=9, optional=True, agg="sum"),
        Column("total", "Total", align="left", fmt="int", min_width=9, optional=True, agg="sum"),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    reporter = RunReporter(
        module="KMER",
        logger=logger,
        columns=columns,
        total_tasks=1,
        output_dir=os.path.dirname(output_prefix) or ".",
        output_prefix=os.path.basename(output_prefix),
        log_path=log_path,
        task_unit="samples",
        suppress_legacy_file_info=True,
        run_start_ts=t_wall_start,
        progress_mode=getattr(args, "progress", None),
    )

    run_status = "SUCCESS"
    run_error: str | None = None
    exit_code = 0
    peak_rss_bytes: int | None = None

    def _sample_rss_bytes() -> int | None:
        nonlocal peak_rss_bytes
        cur, _peak = get_process_rss_bytes()
        if cur is not None:
            peak_rss_bytes = cur if peak_rss_bytes is None else max(peak_rss_bytes, cur)
        return cur

    try:
        reporter.begin_preparation()
        if requested_threads > detected_threads:
            reporter.warn(
                f"Requested threads={requested_threads} exceeds detected available={detected_threads}; "
                f"using {threads}."
            )
        _require_rust_backend()
        for p in input_files:
            if not Path(p).is_file():
                raise FileNotFoundError(f"Input file not found: {p}")
        resolved_inputs = [str(Path(p).resolve()) for p in input_files]
        _emit_to_file_handlers(logger, logging.INFO, "Input FASTA/FASTQ files:")
        for idx, path in enumerate(resolved_inputs, start=1):
            _emit_to_file_handlers(logger, logging.INFO, f"  [{idx}] {path}")
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        sample_label = Path(output_prefix).name or "sample"
        reporter.prep(
            f"Input ready: {len(resolved_inputs)} {input_type} file(s), k={int(args.kmer_len)}"
        )

        max_ram_gb = max(1, int(max_ram_bytes // (1024**3)))
        file_totals = [0] * len(resolved_inputs)
        file_done = [0] * len(resolved_inputs)
        for idx, p in enumerate(resolved_inputs):
            try:
                file_totals[idx] = max(0, int(os.path.getsize(p)))
            except OSError:
                file_totals[idx] = 0
        progress_lock = threading.Lock()

        t_task = time.monotonic()
        with reporter.task(sample_label) as task:
            def _on_progress(stage: int, item_idx: int, done: int, total: int) -> None:
                stage_i = int(stage)
                item_i = int(item_idx)
                done_i = max(0, int(done))
                total_i = max(0, int(total))
                with progress_lock:
                    try:
                        if stage_i == 1:
                            if 0 <= item_i < len(file_done):
                                if total_i > 0:
                                    file_totals[item_i] = total_i
                                file_done[item_i] = (
                                    min(done_i, file_totals[item_i])
                                    if file_totals[item_i] > 0
                                    else done_i
                                )
                            agg_total = sum(file_totals)
                            agg_done = sum(file_done)
                            if agg_total > 0:
                                task.progress(
                                    min(agg_done, agg_total),
                                    agg_total,
                                    stage="Counting",
                                    kind="determinate",
                                )
                        elif stage_i == 2:
                            task.progress(
                                min(done_i, max(1, total_i)),
                                max(1, total_i),
                                stage="Finalizing .jxk",
                                kind="determinate",
                            )
                    except Exception:
                        pass

            try:
                with _cooperative_sigint_scope():
                    stats = dict(
                        jxrs.kmer_count_run(
                            input_files=resolved_inputs,
                            output_prefix=output_prefix,
                            tmp_dir=tmp_dir,
                            kmer_len=int(args.kmer_len),
                            threads=threads,
                            max_ram_gb=max_ram_gb,
                            max_ram_bytes=max_ram_bytes,
                            cutoff_min=int(args.cutoff_min),
                            cutoff_max=int(args.cutoff_max),
                            counter_max=int(args.counter_max),
                            canonical=canonical,
                            input_type=input_type,
                            min_qual=int(args.min_qual),
                            progress_callback=_on_progress,
                        )
                    )
            finally:
                if auto_tmp_dir:
                    try:
                        Path(tmp_dir).rmdir()
                    except OSError:
                        pass

            n_seq = int(stats.get("n_sequences", 0))
            n_unique = int(stats.get("n_unique_kmers", 0))
            n_total = int(stats.get("n_total_kmers", 0))
            stage1_s = float(stats.get("stage1_time_s", 0.0))
            stage2_s = float(stats.get("stage2_time_s", 0.0))
            jxk_path = str(stats.get("jxk") or f"{output_prefix}.jxk")
            logger.info(
                "K-mer count summary: sequences=%d, unique=%d, total=%d, stage1=%.2fs, stage2=%.2fs",
                n_seq,
                n_unique,
                n_total,
                stage1_s,
                stage2_s,
            )
            if n_unique == 0 or n_total == 0:
                reporter.warn(
                    f"Output .jxk is empty (unique_kmers={n_unique}, total_kmers={n_total}). "
                    "Try smaller -k and/or lower -ci (e.g. -ci 1), or provide longer input sequences."
                )
            task.artifact(jxk_path, "K-mer DB")
            task.result(
                task=sample_label,
                sequences=n_seq,
                unique=n_unique,
                total=n_total,
                time_s=max(0.0, time.monotonic() - t_task),
                rss_bytes=_sample_rss_bytes(),
            )
    except KeyboardInterrupt:
        run_status = "CANCELLED"
        run_error = "Interrupted by user (Ctrl+C)."
        exit_code = 130
    except Exception as exc:
        run_status = "FAILED"
        run_error = str(exc)
        exit_code = 1
        logger.error("KMER failed: %s", exc)
    finally:
        reporter.finish(
            status=run_status,
            error=run_error,
            extra_stats=build_rss_stats(task_sampled_peak_bytes=peak_rss_bytes),
        )
    return exit_code


if __name__ == "__main__":
    from janusx.script._common.interrupt import install_interrupt_handlers

    install_interrupt_handlers()
    raise SystemExit(main())
