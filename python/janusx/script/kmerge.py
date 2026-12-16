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


class _KmergeCliProgress:
    _STAGE_LABELS = {
        1: "kmerge Stage 1/3",
        2: "kmerge Stage 2/3",
        3: "kmerge Stage 3/3",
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
        return cls._STAGE_LABELS.get(int(stage), f"kmerge Stage {int(stage)}")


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
    add_common_out_arg(basic, default=".", help_profile="default")
    add_common_prefix_arg(basic, default="kmerge", help_profile="simple")
    add_common_thread_arg(
        basic,
        default_threads=8,
        help_text="Number of worker threads (default: %(default)s).",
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
            "Advanced runtime memory budget in GB for merge and sorted-run stages. "
            "Larger values reduce temp-run fragmentation (default: %(default)s)."
        ),
    )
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
    import time
    t_wall_start = time.monotonic()
    parser = build_parser()
    args = parser.parse_args()
    rt = resolve_common_runtime(args, parser, apply_device=False)
    try:
        args.memory = _normalize_memory_gb(args.memory)
        part_spec = _parse_part_spec(args.part)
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
    detected_threads = int(detect_effective_threads())
    threads = int(args.thread)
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

    if resolved_n_samples == 1 and float(args.freq) > 0.0:
        parser.error(
            "single-sample kmerge with -freq > 0 filters out all present k-mers; "
            "use -freq 0.0 or provide multiple resolved .jxk databases."
        )

    if threads > detected_threads:
        logger.warning(
            f"Requested threads={threads} exceeds detected available={detected_threads}; "
            f"using {detected_threads}."
        )
        threads = detected_threads

    emit_cli_config_and_log(
        logger,
        module_name="KMERGE",
        sections=[
            (
                "Input",
                [
                    ("Resolved DBs", resolved_n_samples),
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
        requested_threads=args.thread,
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
    logger.info("Resolved .jxk databases:")
    for idx, (sample_id, resolved_path) in enumerate(
        zip(resolved_sample_ids, resolved_paths), start=1
    ):
        logger.info(f"  [{idx}] {sample_id}\t{format_path_for_display(resolved_path)}")
    progress_ui = _KmergeCliProgress()

    try:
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
        f"Merged {int(summary['n_kmers'])} k-mers across {int(summary['n_samples'])} samples (k={int(summary['k'])}).",
    )
    logger.info("Output files:")
    logger.info(f"  {format_path_for_display(summary['pgen'])}")
    logger.info(f"  {format_path_for_display(summary['pvar'])}")
    logger.info(f"  {format_path_for_display(summary['psam'])}")
    logger.info(f"Log file: {format_path_for_display(log_path)}")
    from ._common.config_render import format_cli_finished_message
    log_success(logger, format_cli_finished_message(time.monotonic() - t_wall_start))
    return 0


if __name__ == "__main__":
    from janusx.script._common.interrupt import install_interrupt_handlers

    install_interrupt_handlers()
    raise SystemExit(main())
