from __future__ import annotations

from contextlib import contextmanager
import logging
import os
import sys
import threading
import time
from pathlib import Path

from janusx import janusx as jxrs

from ._common.cli_args import (
    MEM_DECODE_FLAGS,
    add_common_prefix_arg,
    add_common_runtime_args,
    cap_working_budget_gb,
    resolve_common_runtime,
)
from ._common.config_render import emit_cli_config_and_log
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.log import get_log_path, get_log_spool_path, setup_logging
from ._common.outprefix import apply_output_prefix_compat
from ._common.pathcheck import format_path_for_display, safe_expanduser
from ._common.progress import _emit_to_file_handlers
from ._common.reporting import (
    Column,
    RunReporter,
    build_rss_stats,
    get_process_rss_bytes,
)
from ._common.threads import detect_effective_threads

DEFAULT_MEMORY_GB = 8.0


def _normalize_memory_gb(memory_gb: float | int | None) -> float:
    if memory_gb is None:
        return float(DEFAULT_MEMORY_GB)
    gb = float(memory_gb)
    if gb <= 0.0:
        raise ValueError(f"{MEM_DECODE_FLAGS[1]} must be > 0 GB, got {memory_gb}")
    return gb


def _memory_gb_to_mb(memory_gb: float | int | None) -> int:
    return max(1, int(round(_normalize_memory_gb(memory_gb) * 1024.0)))


def _parse_part_spec(raw: str | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text.count("/") != 1:
        raise ValueError(f"-part/--part must have format I/N (e.g. 1/16), got {raw!r}")
    left, right = text.split("/", 1)
    try:
        part_idx = int(left.strip())
        part_total = int(right.strip())
    except ValueError as exc:
        raise ValueError(f"-part/--part must contain integers I/N, got {raw!r}") from exc
    if part_total <= 0 or part_idx <= 0 or part_idx > part_total:
        raise ValueError(f"-part/--part requires 1 <= I <= N (N >= 1), got {raw!r}")
    return part_idx, part_total



@contextmanager
def _silence_native_stdout_for_reporter(reporter: RunReporter):
    """Redirect OS fd 1 to /dev/null during native Rust calls while keeping RunReporter on the real stdout fd."""
    try:
        saved_fd = os.dup(1)
    except OSError:
        yield
        return
    saved_stream = None
    devnull_fd = None
    old_reporter_stream = reporter._console_stream
    old_spinner_stream = reporter._spinner._stream
    old_columns = os.environ.get("COLUMNS")
    set_columns = False
    try:
        sys.stdout.flush()
        if not old_columns and os.isatty(saved_fd):
            try:
                os.environ["COLUMNS"] = str(os.get_terminal_size(saved_fd).columns)
                set_columns = True
            except OSError:
                pass
        saved_stream = os.fdopen(
            saved_fd,
            "w",
            encoding=getattr(sys.stdout, "encoding", "utf-8") or "utf-8",
            buffering=1,
        )
        reporter._console_stream = saved_stream
        reporter._spinner._stream = saved_stream
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 1)
        yield
    finally:
        try:
            os.dup2(saved_fd, 1)
        except OSError:
            pass
        if set_columns:
            if old_columns is None:
                os.environ.pop("COLUMNS", None)
            else:
                os.environ["COLUMNS"] = old_columns
        reporter._console_stream = old_reporter_stream
        reporter._spinner._stream = old_spinner_stream
        if devnull_fd is not None:
            try:
                os.close(devnull_fd)
            except OSError:
                pass
        if saved_stream is not None:
            try:
                saved_stream.flush()
                saved_stream.close()
            except OSError:
                pass
        else:
            try:
                os.close(saved_fd)
            except OSError:
                pass


def build_parser():
    parser = CliArgumentParser(
        prog="jx kmerge",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx kmerge -db /data/jxk/S001.jxk /data/jxk/S002.jxk -o out/maize_k31",
                "jx kmerge -db '/data/jxk/*.jxk' -o out/maize_k31",
                "jx kmerge -db samples.jxk.tsv -o out/maize_k31 -t 32 -mem 128",
                "jx kmerge -db samples.jxk.tsv -o out/maize_k31 -part 1/16 -t 16 -mem 64",
                "jx kmerge -db sampleA sampleB -o out/panel --resume",
            ]
        ),
        description=(
            "Merge multi-sample JanusX .jxk k-mer databases directly into a compressed PLINK 2 pfile "
            "(.pgen/.pvar.zst/.psam, IDs use reversible k{K}h<hex>; PLINK command: "
            "--pfile PREFIX vzs) and write <prefix>.kmerge.log."
        ),
    )

    required = parser.add_argument_group("Required arguments")
    basic = parser.add_argument_group("Basic arguments")
    advanced = parser.add_argument_group("Advanced arguments")

    required.add_argument(
        "-db",
        "--db",
        nargs="+",
        action="append",
        required=True,
        help=(
            "Input JanusX .jxk k-mer databases. Supports .jxk file path or prefix, "
            "directory/glob auto-discovery, or a one/two-column text file."
        ),
    )

    basic.add_argument(
        "-sid",
        "--sample-id",
        nargs="+",
        default=None,
        help="Optional sample IDs in the same order as -db.",
    )
    add_common_runtime_args(
        basic,
        out=True,
        out_default=".",
        out_help_profile="default",
        thread=True,
        default_threads=8,
        thread_help_text="Number of worker threads (default: %(default)s).",
        memory=True,
        vram=False,
        decode=True,
        decode_default=DEFAULT_MEMORY_GB,
        decode_dest="memory",
        decode_metavar="MEMORY",
        decode_help_text=(
            "Advanced runtime memory budget in GB for merge and sorted-run stages. "
            "Larger values reduce temp-run fragmentation (default: %(default)s)."
        ),
    )
    add_common_prefix_arg(basic, default="kmerge", help_profile="simple")
    basic.add_argument(
        "-freq",
        "--freq",
        type=float,
        default=0.02,
        help="Keep k-mers with presence rate between freq and 1-freq (default: 0.02).",
    )
    basic.add_argument(
        "-part",
        "--part",
        type=str,
        default=None,
        metavar="I/N",
        help=(
            "Process only shard I/N of the k-mer bucket space (1-based, e.g. 1/16) for "
            "multi-node parallel pfile generation; outputs are auto-suffixed with .part{I}of{N}."
        ),
    )

    advanced.add_argument(
        "--tmp-dir",
        type=str,
        default=None,
        help="Temporary working directory (default: OUT/PREFIX.tmp).",
    )
    advanced.add_argument(
        "--max-run-size",
        type=int,
        default=2048,
        help="Maximum sorted-run size in MB (default: 2048).",
    )
    advanced.add_argument(
        "--bucket-bits",
        type=int,
        default=10,
        help="Number of high bits used for bucketing (default: 10).",
    )
    advanced.add_argument(
        "--batch-size",
        type=int,
        default=1_048_576,
        help="Batch size hint for Stage 1 fallback re-bucketing (default: 1048576).",
    )
    advanced.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Minimum within-sample .jxk k-mer count to keep (default: 1).",
    )
    advanced.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing tmp-dir stage markers.",
    )
    advanced.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Keep temporary sorted runs and part files after success.",
    )
    advanced.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files and tmp-dir.",
    )
    return parser


def main() -> int:
    t_wall_start = time.monotonic()
    parser = build_parser()
    args = parser.parse_args()
    rt = resolve_common_runtime(args, parser, apply_device=False)
    try:
        args.memory = _normalize_memory_gb(args.memory)
        part_spec = _parse_part_spec(args.part)
    except ValueError as exc:
        parser.error(str(exc))
    eff_mem_gb, _capped = cap_working_budget_gb(
        float(args.memory),
        available_bytes=rt.available_host_bytes,
        fraction=0.85,
    )
    if eff_mem_gb > 0.0:
        args.memory = float(eff_mem_gb)
    memory_mb = _memory_gb_to_mb(args.memory)

    db_inputs = [str(item) for group in args.db for item in group]
    if len(db_inputs) == 0:
        parser.error("-db/--db cannot be empty.")
    if args.thread <= 0:
        parser.error("-t/--thread must be > 0.")
    if args.max_run_size <= 0:
        parser.error("--max-run-size must be > 0.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be > 0.")
    if args.min_count <= 0:
        parser.error("--min-count must be > 0.")
    if not (0.0 <= float(args.freq) <= 0.5):
        parser.error("-freq/--freq must be within [0, 0.5].")
    if not (1 <= int(args.bucket_bits) <= 20):
        parser.error("--bucket-bits must be within [1, 20].")

    detected_threads = max(1, int(detect_effective_threads()))
    requested_threads = int(args.thread)
    threads = min(requested_threads, detected_threads)

    out_dir_str, outprefix, output_prefix = apply_output_prefix_compat(
        args,
        "kmerge",
        fallback_prefix="kmerge",
    )
    part_arg: str | None = None
    if part_spec is not None:
        part_idx, part_total = part_spec
        part_arg = f"{part_idx}/{part_total}"
        width = len(str(part_total))
        part_suffix = f".part{part_idx:0{width}d}of{part_total}"
        output_prefix = f"{output_prefix}{part_suffix}"
        outprefix = f"{outprefix}{part_suffix}"
    out_dir = str(safe_expanduser(out_dir_str).resolve())
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    log_path = f"{outprefix}.kmerge.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    emit_cli_config_and_log(
        logger,
        module_name="KMERGE",
        sections=[
            (
                "Input",
                [
                    ("Input specs", len(db_inputs)),
                    ("Sample IDs", len(args.sample_id) if args.sample_id is not None else "auto"),
                ],
            ),
            (
                "Data filters",
                [
                    ("Min count", int(args.min_count)),
                    ("Freq", float(args.freq)),
                ],
            ),
        ],
        args=args,
        requested_threads=requested_threads,
        using_threads=threads,
        detected_threads=detected_threads,
        working_budget=float(args.memory),
        runtime_extra_rows=[
            ("Bucket bits", int(args.bucket_bits)),
            ("Part", "all" if part_arg is None else part_arg),
            ("Batch size", int(args.batch_size)),
            ("Keep tmp", bool(args.keep_tmp)),
            ("Resume", bool(args.resume)),
            ("Force", bool(args.force)),
        ],
        output_prefix=outprefix,
        output_extra_rows=[
            ("Output format", "pfile"),
            ("Log file", log_path),
        ],
        default_prog="jx kmerge",
    )

    columns = [
        Column("task", "Task", align="left", min_width=14, max_width=22),
        Column("samples", "Samples", align="left", fmt="int", min_width=8, optional=True, agg="max"),
        Column("kmers", "K-mers", align="left", fmt="int", min_width=9, optional=True, agg="sum"),
        Column("k", "K", align="left", fmt="int", min_width=4, optional=True, agg="max"),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    reporter = RunReporter(
        module="KMERGE",
        logger=logger,
        columns=columns,
        total_tasks=1,
        output_dir=str(Path(outprefix).parent),
        output_prefix=Path(outprefix).name,
        log_path=log_path,
        task_unit="tasks",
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
        resolved = jxrs.kmer_resolve_inputs(
            db_inputs=db_inputs,
            sample_ids=None if args.sample_id is None else [str(x).strip() for x in args.sample_id],
        )
        resolved_n_samples = int(resolved["n_samples"])
        resolved_sample_ids = [str(x) for x in resolved["sample_ids"]]
        resolved_paths = [str(x) for x in resolved["prefixes"]]

        if resolved_n_samples == 1 and float(args.freq) > 0.0:
            raise ValueError(
                "single-sample kmerge with -freq > 0 filters out all present k-mers; "
                "use -freq 0.0 or provide multiple resolved .jxk databases."
            )

        _emit_to_file_handlers(logger, logging.INFO, "Resolved .jxk databases:")
        for idx, (sample_id, resolved_path) in enumerate(
            zip(resolved_sample_ids, resolved_paths), start=1
        ):
            _emit_to_file_handlers(
                logger, logging.INFO, f"  [{idx}] {sample_id}\t{format_path_for_display(resolved_path)}"
            )
        reporter.prep(f"Resolved {resolved_n_samples} .jxk database(s)")

        task_name = "Merge k-mers" if part_arg is None else f"Merge ({part_arg})"
        progress_lock = threading.Lock()
        t_task = time.monotonic()
        with reporter.task(task_name) as task:
            def _on_progress(stage: int, done: int, total: int) -> None:
                with progress_lock:
                    try:
                        stage_i = int(stage)
                        task.progress(
                            max(0, int(done)),
                            max(1, int(total)),
                            stage=f"Stage {stage_i}/3",
                            kind="determinate",
                        )
                    except Exception:
                        pass

            with _silence_native_stdout_for_reporter(reporter):
                summary = jxrs.kmerge_run(
                    db_inputs=db_inputs,
                    sample_ids=None if args.sample_id is None else [str(x).strip() for x in args.sample_id],
                    out=out_dir,
                    prefix=output_prefix,
                    thread=threads,
                    memory=memory_mb,
                    freq=float(args.freq),
                    tmp_dir=None if args.tmp_dir is None else str(safe_expanduser(args.tmp_dir).resolve()),
                    max_run_size=int(args.max_run_size),
                    bucket_bits=int(args.bucket_bits),
                    batch_size=int(args.batch_size),
                    min_count=int(args.min_count),
                    part=part_arg,
                    resume=bool(args.resume),
                    keep_tmp=bool(args.keep_tmp),
                    force=bool(args.force),
                    log_path=get_log_spool_path(logger) or None,
                    progress_callback=_on_progress,
                )
            task.artifact(summary["pgen"], "PLINK2 PGEN")
            task.artifact(summary["pvar"], "PLINK2 PVAR")
            task.artifact(summary["psam"], "PLINK2 PSAM")
            task.result(
                task=task_name,
                samples=int(summary["n_samples"]),
                kmers=int(summary["n_kmers"]),
                k=int(summary["k"]),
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
        logger.error("KMERGE failed: %s", exc)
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
