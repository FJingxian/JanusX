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
        prog="jx kstats",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx kstats -db sample_A.jxk sample_B.jxk -pair both -o out/kstats",
                "jx kstats -db sample_A -db sample_B -venn -o out/pairAB",
                "jx kstats -db './panel/*.jxk' -venn -o out/panel_venn",
                "jx kstats -db panel.jxk.tsv -pair intersection -sid A B C -o out/kstats -t 8 -mem 8",
            ]
        ),
        description="Compute k-mer pairwise and Venn statistics from JanusX .jxk databases using Rust backends.",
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

    mode = required.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "-pair",
        "--pair",
        choices=["union", "intersection", "both"],
        default=None,
        help="Write pairwise lower-triangle matrix statistics.",
    )
    mode.add_argument(
        "-venn",
        "--venn",
        action="store_true",
        help=(
            "Write venn-style presence statistics. For 2 samples, outputs the classic "
            "summary row; for >2 samples, outputs one row per observed presence pattern."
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
        thread_help_text="Number of worker threads for bucket-parallel stages (default: 8).",
        memory=True,
        vram=False,
        decode=True,
        decode_default=DEFAULT_MEMORY_GB,
        decode_dest="memory",
        decode_metavar="MEMORY",
        decode_help_text=(
            "Advanced runtime memory budget in GB for bucket and sorted-run stages. "
            "Larger values reduce temp-run fragmentation (default: %(default)s)."
        ),
    )
    add_common_prefix_arg(basic, default="kstats", help_profile="simple")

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
        default=65_536,
        help="Batch size hint for Stage 1 fallback re-bucketing (default: 65536).",
    )
    advanced.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Minimum within-sample .jxk k-mer count to keep after opening DB (default: 1).",
    )
    advanced.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Keep temporary bucket/run files after success.",
    )
    advanced.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser


def main() -> int:
    t_wall_start = time.monotonic()
    parser = build_parser()
    args = parser.parse_args()
    rt = resolve_common_runtime(args, parser, apply_device=False)
    try:
        args.memory = _normalize_memory_gb(args.memory)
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

    db_inputs = [str(item) for group in (args.db or []) for item in group]
    if len(db_inputs) == 0:
        parser.error("-db/--db cannot be empty.")
    if args.thread <= 0:
        parser.error("-t/--thread must be > 0.")
    if args.max_run_size <= 0:
        parser.error("--max-run-size must be > 0.")
    if not (1 <= int(args.bucket_bits) <= 20):
        parser.error("--bucket-bits must be within [1, 20].")
    if args.batch_size <= 0:
        parser.error("--batch-size must be > 0.")
    if args.min_count <= 0:
        parser.error("--min-count must be > 0.")

    detected_threads = max(1, int(detect_effective_threads()))
    requested_threads = int(args.thread)
    using_threads = min(requested_threads, detected_threads)
    out_dir_str, outprefix, output_prefix = apply_output_prefix_compat(
        args,
        "kstats",
        fallback_prefix="kstats",
    )
    out_dir = safe_expanduser(out_dir_str).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = f"{outprefix}.kstats.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    emit_cli_config_and_log(
        logger,
        module_name="KSTATS",
        sections=[
            (
                "Input",
                [
                    ("Input specs", len(db_inputs)),
                    ("Sample IDs", len(args.sample_id) if args.sample_id is not None else "auto"),
                ],
            ),
            (
                "Analysis",
                [
                    ("Operation", f"pair:{args.pair}" if args.pair is not None else "venn"),
                    ("Backend", "bucket-parallel"),
                    ("Min count", int(args.min_count)),
                ],
            ),
        ],
        args=args,
        requested_threads=requested_threads,
        using_threads=using_threads,
        detected_threads=detected_threads,
        working_budget=float(args.memory),
        runtime_extra_rows=[
            ("Bucket bits", int(args.bucket_bits)),
            ("Max run MB", int(args.max_run_size)),
            ("Batch size", int(args.batch_size)),
            ("Keep tmp", bool(args.keep_tmp)),
            ("Force", bool(args.force)),
        ],
        output_prefix=outprefix,
        output_extra_rows=[("Log file", log_path)],
        default_prog="jx kstats",
    )

    columns = [
        Column("task", "Task", align="left", min_width=14, max_width=22),
        Column("samples", "Samples", align="left", fmt="int", min_width=8, optional=True, agg="max"),
        Column("k", "K", align="left", fmt="int", min_width=4, optional=True, agg="max"),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    reporter = RunReporter(
        module="KSTATS",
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
                f"using {using_threads}."
            )
        resolved = jxrs.kmer_resolve_inputs(
            db_inputs=db_inputs,
            sample_ids=None if args.sample_id is None else [str(x).strip() for x in args.sample_id],
        )
        resolved_n_samples = int(resolved["n_samples"])
        resolved_sample_ids = [str(x) for x in resolved["sample_ids"]]
        resolved_paths = [str(x) for x in resolved["prefixes"]]

        _emit_to_file_handlers(logger, logging.INFO, "Resolved .jxk databases:")
        for idx, (sample_id, resolved_path) in enumerate(
            zip(resolved_sample_ids, resolved_paths), start=1
        ):
            _emit_to_file_handlers(
                logger, logging.INFO, f"  [{idx}] {sample_id}\t{format_path_for_display(resolved_path)}"
            )
        reporter.prep(f"Resolved {resolved_n_samples} .jxk database(s)")

        task_name = f"Pairwise ({args.pair})" if args.pair is not None else "Venn stats"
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
                summary = jxrs.kstats_run(
                    db_inputs=db_inputs,
                    sample_ids=None if args.sample_id is None else [str(x).strip() for x in args.sample_id],
                    out=str(out_dir),
                    prefix=output_prefix,
                    pair=(None if args.pair is None else str(args.pair)),
                    venn=bool(args.venn),
                    thread=using_threads,
                    memory=memory_mb,
                    tmp_dir=(None if args.tmp_dir is None else str(safe_expanduser(args.tmp_dir).resolve())),
                    max_run_size=int(args.max_run_size),
                    bucket_bits=int(args.bucket_bits),
                    batch_size=int(args.batch_size),
                    min_count=int(args.min_count),
                    keep_tmp=bool(args.keep_tmp),
                    force=bool(args.force),
                    log_path=get_log_spool_path(logger) or None,
                    progress_callback=_on_progress,
                )
            if summary["pair_intersection"] is not None:
                task.artifact(summary["pair_intersection"], "Pair intersection")
            if summary["pair_union"] is not None:
                task.artifact(summary["pair_union"], "Pair union")
            if summary["venn"] is not None:
                task.artifact(summary["venn"], "Venn table")
            task.result(
                task=task_name,
                samples=int(summary["n_samples"]),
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
        logger.error("KSTATS failed: %s", exc)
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
