from __future__ import annotations

import socket
import threading
from pathlib import Path

from janusx import janusx as jxrs

from ._common.cli_args import (
    add_common_runtime_args,
    cap_working_budget_gb,
    resolve_common_runtime,
    add_common_out_arg,
    add_common_prefix_arg,
    add_common_thread_arg,
)
from ._common.config_render import emit_cli_config_and_log
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.log import get_log_spool_path, setup_logging
from ._common.outprefix import apply_output_prefix_compat
from ._common.pathcheck import format_path_for_display, safe_expanduser
from ._common.progress import ProgressAdapter, log_success
from ._common.threads import detect_effective_threads, format_requested_thread_usage

DEFAULT_MEMORY_GB = 8.0


def _normalize_memory_gb(memory_gb: float | int | None) -> float:
    if memory_gb is None:
        return float(DEFAULT_MEMORY_GB)
    gb = float(memory_gb)
    if gb <= 0.0:
        raise ValueError(f"--mem-decode must be > 0 GB, got {memory_gb}")
    return gb


def _memory_gb_to_mb(memory_gb: float | int | None) -> int:
    return max(1, int(round(_normalize_memory_gb(memory_gb) * 1024.0)))


class _KstatsCliProgress:
    _STAGE_LABELS = {
        1: "kstats Stage 1/3",
        2: "kstats Stage 2/3",
        3: "kstats Stage 3/3",
    }

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stage = None
        self._done = 0
        self._total = 0
        self._bar = None
        self._completed_stage = None

    def callback(self, stage: int, done: int, total: int) -> None:
        stage_i = int(stage)
        done_i = max(0, int(done))
        total_i = max(1, int(total))
        with self._lock:
            if (
                self._bar is None
                and self._stage is None
                and self._completed_stage == stage_i
                and done_i >= total_i
            ):
                return
            if self._stage != stage_i or self._bar is None:
                self._close_locked()
                self._stage = stage_i
                self._done = 0
                self._total = total_i
                self._bar = ProgressAdapter(
                    total=total_i,
                    desc=self._stage_desc(stage_i),
                    show_postfix=False,
                    keep_display=False,
                    emit_done=False,
                    force_animate=True,
                )
            elif self._total != total_i:
                self._total = total_i
                self._bar.set_total(total_i)

            if done_i < self._done:
                self._close_locked()
                self._stage = stage_i
                self._done = 0
                self._total = total_i
                self._bar = ProgressAdapter(
                    total=total_i,
                    desc=self._stage_desc(stage_i),
                    show_postfix=False,
                    keep_display=False,
                    emit_done=False,
                    force_animate=True,
                )

            if self._bar is not None and done_i > self._done:
                self._bar.update(done_i - self._done)
            self._done = done_i

            if self._bar is not None and done_i >= total_i:
                self._bar.finish()
                self._bar.close()
                self._bar = None
                self._completed_stage = stage_i
                self._stage = None
                self._done = 0
                self._total = 0

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        self._stage = None
        self._done = 0
        self._total = 0

    @classmethod
    def _stage_desc(cls, stage: int) -> str:
        return cls._STAGE_LABELS.get(int(stage), f"kstats Stage {int(stage)}")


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
    add_common_out_arg(basic, default=".", help_profile="default")
    add_common_prefix_arg(basic, default="kstats", help_profile="simple")
    add_common_thread_arg(
        basic,
        default_threads=8,
        help_text="Number of worker threads for bucket-parallel stages (default: 8).",
    )
    add_common_runtime_args(
        basic,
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
    import time
    t_wall_start = time.monotonic()
    parser = build_parser()
    args = parser.parse_args()
    rt = resolve_common_runtime(args, parser, apply_device=False)
    try:
        args.memory = _normalize_memory_gb(args.memory)
    except ValueError as exc:
        parser.error(str(exc))
    if rt.available_host_bytes == 0:
        parser.error("Available host memory budget is exhausted under -mem-limit.")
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
    detected_threads = int(detect_effective_threads())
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

    if requested_threads > detected_threads:
        logger.warning(
            f"Requested threads={requested_threads} exceeds detected available={detected_threads}; using {using_threads}."
        )

    try:
        resolved = jxrs.kmer_resolve_inputs(
            db_inputs=db_inputs,
            sample_ids=None if args.sample_id is None else [str(x).strip() for x in args.sample_id],
        )
    except Exception as exc:
        logger.error(str(exc))
        return 1
    resolved_n_samples = int(resolved["n_samples"])
    resolved_sample_ids = [str(x) for x in resolved["sample_ids"]]
    resolved_paths = [str(x) for x in resolved["prefixes"]]
    emit_cli_config_and_log(
        logger,
        module_name="KSTATS",
        sections=[
            (
                "Input",
                [
                    ("Resolved DBs", resolved_n_samples),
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
    logger.info("Resolved .jxk databases:")
    for idx, (sample_id, resolved_path) in enumerate(
        zip(resolved_sample_ids, resolved_paths), start=1
    ):
        logger.info(f"  [{idx}] {sample_id}\t{format_path_for_display(resolved_path)}")
    progress_ui = _KstatsCliProgress()
    try:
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
            progress_callback=progress_ui.callback,
        )
    except Exception as exc:
        progress_ui.close()
        logger.error(str(exc))
        return 1
    finally:
        progress_ui.close()

    log_success(
        logger,
        f"kstats finished: samples={int(summary['n_samples'])}, k={int(summary['k'])}, matrix_bytes={int(summary['matrix_bytes'])}",
    )
    logger.info("Output files:")
    if summary["pair_intersection"] is not None:
        logger.info(f"  {format_path_for_display(summary['pair_intersection'])}")
    if summary["pair_union"] is not None:
        logger.info(f"  {format_path_for_display(summary['pair_union'])}")
    if summary["venn"] is not None:
        logger.info(f"  {format_path_for_display(summary['venn'])}")
    logger.info(f"Log file: {format_path_for_display(log_path)}")
    from ._common.config_render import format_cli_finished_message
    log_success(logger, format_cli_finished_message(time.monotonic() - t_wall_start))
    return 0


if __name__ == "__main__":
    from janusx.script._common.interrupt import install_interrupt_handlers

    install_interrupt_handlers()
    raise SystemExit(main())
