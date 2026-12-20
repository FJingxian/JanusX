"""Windowed FST command exposed as ``jx fst``."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from janusx._plink import normalize_plink_prefix, pvar_path_for_prefix

from ._common.cli_args import add_common_prefix_arg, add_common_runtime_args, resolve_common_runtime
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.config_render import emit_cli_config_and_log
from ._common.log import get_log_path, setup_logging
from ._common.outprefix import apply_output_prefix_compat
from ._common.reporting import (
    Column,
    RunReporter,
    build_rss_stats,
    get_process_rss_bytes,
)
from ._common.threads import detect_effective_threads, runtime_thread_stage

try:
    from janusx import janusx as jxrs
except Exception:
    jxrs = None


def _require_backend() -> None:
    if jxrs is None or not hasattr(jxrs, "fst_bed_window_to_tsv"):
        raise RuntimeError(
            "Rust windowed FST backend is unavailable. Rebuild/install JanusX before running "
            "jx fst."
        )


def _render_population_manhattan_quiet(
    out_tsv: str,
    *,
    outsvg: str,
    score_col: str,
    score_label: str,
    group_cols: tuple[str, ...] = (),
) -> tuple[int, list[str]]:
    """Render population-scan Manhattan SVG(s) without legacy terminal status output."""
    from janusx.assoc.workflow_ui import (
        _fast_population_manhattan,
        _read_population_manhattan_tsv,
        _safe_population_plot_token,
    )

    plot_df, resolved_groups = _read_population_manhattan_tsv(
        out_tsv,
        chrom_col="chrom",
        start_col="start",
        end_col="end",
        score_col=score_col,
        group_cols=group_cols,
    )
    group_columns = tuple(resolved_groups)
    base_svg = str(outsvg)
    base_stem = base_svg[:-4] if base_svg.lower().endswith(".svg") else base_svg

    jobs: list[tuple[object, str, str]] = []
    if group_columns:
        if plot_df.empty:
            jobs.append((plot_df, base_svg, ""))
        else:
            for key, group in plot_df.groupby(list(group_columns), sort=False, dropna=False):
                key_values = key if isinstance(key, tuple) else (key,)
                tokens = [_safe_population_plot_token(value) for value in key_values]
                path = f"{base_stem}.{'_vs_'.join(tokens)}.svg"
                title = " vs ".join(str(value) for value in key_values)
                jobs.append((group, path, title))
    else:
        jobs.append((plot_df, base_svg, ""))

    with runtime_thread_stage(blas_threads=1, rayon_threads=1):
        for group, path, title in jobs:
            _fast_population_manhattan(
                group,
                outsvg=path,
                score_label=str(score_label),
                title=title,
            )
    return int(len(plot_df)), [path for _group, path, _title in jobs]


def build_parser() -> argparse.ArgumentParser:
    parser = CliArgumentParser(
        prog="jx fst",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx fst -bfile cohort -p1 pop1.txt -p2 pop2.txt -window 50000 -step 50000 -o results/cohort_fst",
                "jx fst -pfile cohort -p1 pop1.txt -p2 pop2.txt -window 50000 -step 50000 -o results/cohort_fst",
                "jx fst -bfile cohort -within groups.tsv -matrix -window 50000 -step 50000 -o results/cohort_fst",
            ]
        ),
        description=(
            "Windowed population differentiation from PLINK BED or PLINK 2 PGEN. "
            "The default estimator is Weir & Cockerham (wc)."
        ),
    )
    data = parser.add_argument_group("Input")
    geno = data.add_mutually_exclusive_group(required=True)
    geno.add_argument("-bfile", "--bfile", default=None, help="PLINK BED/BIM/FAM prefix.")
    geno.add_argument("-pfile", "--pfile", default=None, help="PLINK 2 PGEN/PVAR(.zst)/PSAM prefix.")
    data.add_argument("-p1", "--p1", default=None, help="Population 1 sample list (IID or FID IID).")
    data.add_argument("-p2", "--p2", default=None, help="Population 2 sample list (IID or FID IID).")
    data.add_argument(
        "-within",
        "--within",
        default=None,
        help="FID IID GROUP file; required with -matrix for all population pairs.",
    )
    data.add_argument("-chr", "--chr", dest="chrom", default=None, help="Restrict scan to one chromosome.")

    scan = parser.add_argument_group("Window")
    scan.add_argument("-window", "--window", type=int, required=True, help="Window size in bp.")
    scan.add_argument("-step", "--step", type=int, required=True, help="Window step in bp.")
    advanced = parser.add_argument_group("Advanced Options")
    advanced.add_argument(
        "-method",
        "--method",
        choices=("wc", "hudson"),
        default="wc",
        help="Estimator: wc or hudson (default: wc).",
    )
    advanced.add_argument(
        "-matrix",
        "--matrix",
        action="store_true",
        help="With -within, emit every pairwise population comparison.",
    )

    output = parser.add_argument_group("Output / runtime")
    add_common_runtime_args(
        output,
        out=True,
        out_default=".",
        out_help_profile="current_dir",
        thread=True,
        default_threads=max(1, int(detect_effective_threads())),
        thread_help_profile="rust_auto",
        memory=True,
    )
    add_common_prefix_arg(output, default=None, help_profile="input_basename")
    return parser


def main() -> int:
    t_wall_start = time.monotonic()
    parser = build_parser()
    args = parser.parse_args()
    resolve_common_runtime(args, parser, apply_device=False)
    if int(args.window) <= 0 or int(args.step) <= 0:
        parser.error("-window and -step must be positive")
    if int(args.thread) <= 0:
        parser.error("-t/--thread must be positive")
    if bool(args.matrix):
        if not args.within:
            parser.error("-matrix requires -within groups.tsv")
    elif not args.p1 or not args.p2:
        parser.error("-p1 and -p2 are required unless -matrix is used")

    if args.pfile:
        geno_prefix = normalize_plink_prefix(args.pfile)
        required_files = [
            f"{geno_prefix}.pgen",
            pvar_path_for_prefix(geno_prefix),
            f"{geno_prefix}.psam",
        ]
        rust_input = f"{geno_prefix}.pgen"
        input_label = "PFILE"
    else:
        geno_prefix = normalize_plink_prefix(args.bfile)
        required_files = [f"{geno_prefix}{suffix}" for suffix in (".bed", ".bim", ".fam")]
        rust_input = f"{geno_prefix}.bed"
        input_label = "BFILE"

    stem = os.path.basename(os.path.normpath(geno_prefix))
    out_dir, output_prefix, _out_stem = apply_output_prefix_compat(
        args,
        stem,
        fallback_prefix="fst",
    )
    os.makedirs(out_dir, exist_ok=True)
    output_path = f"{output_prefix}.windowed.fst"
    log_path = f"{output_prefix}.fst.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    detected_threads = max(1, int(detect_effective_threads()))
    using_threads = int(args.thread)

    emit_cli_config_and_log(
        logger,
        module_name="FST",
        sections=[
            (
                "Input",
                [
                    (input_label, geno_prefix),
                    ("Population 1", args.p1 or "—"),
                    ("Population 2", args.p2 or "—"),
                    ("Within", args.within or "—"),
                ],
            ),
            (
                "Scan",
                [
                    ("Window", f"{int(args.window):,} bp"),
                    ("Step", f"{int(args.step):,} bp"),
                    ("Method", str(args.method)),
                    ("Matrix", "yes" if bool(args.matrix) else "no"),
                    ("Chromosome", args.chrom or "all"),
                ],
            ),
        ],
        args=args,
        requested_threads=using_threads,
        using_threads=using_threads,
        detected_threads=detected_threads,
        output_prefix=output_prefix,
        output_extra_rows=[("Output table", output_path), ("Log file", log_path)],
        default_prog="jx fst",
    )

    columns = [
        Column("task", "Task", align="left", min_width=14, max_width=22),
        Column("windows", "Windows", align="left", fmt="int", min_width=8, optional=True, agg="max"),
        Column("pairs", "Pairs", align="left", fmt="int", min_width=6, optional=True, agg="max"),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    reporter = RunReporter(
        module="FST",
        logger=logger,
        columns=columns,
        total_tasks=2,
        output_dir=os.path.dirname(output_prefix) or ".",
        output_prefix=os.path.basename(output_prefix),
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
        _require_backend()
        missing = [path for path in required_files if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(
                "incomplete PLINK input prefix; missing: " + ", ".join(missing)
            )
        for sample_file in (args.p1, args.p2, args.within):
            if sample_file and not os.path.isfile(sample_file):
                raise FileNotFoundError(sample_file)
        reporter.prep(f"Input ready ({input_label}: {os.path.basename(geno_prefix)})")

        t_task = time.monotonic()
        with reporter.task("Windowed FST") as task:
            def _on_progress(_stage: int, done: int, total: int) -> None:
                try:
                    task.progress(
                        max(0, int(done)),
                        max(1, int(total)),
                        stage="FST scan",
                        kind="determinate",
                    )
                except Exception:
                    pass

            n_rows, n_pairs = jxrs.fst_bed_window_to_tsv(
                rust_input,
                args.p1 or "",
                args.p2 or "",
                args.within or "",
                output_path,
                window=int(args.window),
                step=int(args.step),
                method=args.method,
                matrix=bool(args.matrix),
                chrom=args.chrom,
                threads=using_threads,
                progress_callback=_on_progress,
                progress_every=0,
            )
            task.artifact(output_path, "FST table")
            task.result(
                task="Windowed FST",
                windows=int(n_rows),
                pairs=int(n_pairs),
                time_s=max(0.0, time.monotonic() - t_task),
                rss_bytes=_sample_rss_bytes(),
            )

        t_plot = time.monotonic()
        with reporter.task("Manhattan plot") as task:
            plot_svg = f"{output_path}.svg"
            n_plotted, plot_paths = _render_population_manhattan_quiet(
                output_path,
                outsvg=plot_svg,
                score_col="weightedFst",
                score_label=f"{str(args.method).upper()} weighted FST",
                group_cols=("pop1", "pop2") if bool(args.matrix) else (),
            )
            for path in plot_paths:
                task.artifact(path, "Manhattan plot")
            task.result(
                task="Manhattan plot",
                windows=int(n_plotted),
                pairs=int(len(plot_paths)),
                time_s=max(0.0, time.monotonic() - t_plot),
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
        logger.error("FST failed: %s", exc)
    finally:
        reporter.finish(
            status=run_status,
            error=run_error,
            extra_stats=build_rss_stats(task_sampled_peak_bytes=peak_rss_bytes),
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
