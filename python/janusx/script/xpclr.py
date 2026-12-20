"""XP-CLR command exposed as ``jx xpclr``."""

from __future__ import annotations

import argparse
import json
import math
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
    if jxrs is None or not hasattr(jxrs, "xpclr_bed_to_tsv"):
        raise RuntimeError(
            "Rust XP-CLR backend is unavailable. Rebuild/install JanusX before running "
            "jx xpclr."
        )


def _render_population_manhattan_quiet(
    out_tsv: str,
    *,
    outsvg: str,
    score_col: str,
    score_label: str,
) -> tuple[int, list[str]]:
    """Render population-scan Manhattan SVG without legacy terminal status output."""
    from janusx.assoc.workflow_ui import (
        _fast_population_manhattan,
        _read_population_manhattan_tsv,
    )

    plot_df, _resolved_groups = _read_population_manhattan_tsv(
        out_tsv,
        chrom_col="chrom",
        start_col="start",
        end_col="end",
        score_col=score_col,
        group_cols=(),
    )
    with runtime_thread_stage(blas_threads=1, rayon_threads=1):
        _fast_population_manhattan(
            plot_df,
            outsvg=str(outsvg),
            score_label=str(score_label),
            title="",
        )
    return int(len(plot_df)), [str(outsvg)]


def build_parser() -> argparse.ArgumentParser:
    parser = CliArgumentParser(
        prog="jx xpclr",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx xpclr -bfile cohort -p1 pop1.txt -p2 pop2.txt -window 50000 -step 50000 -o results/cohort_xpclr",
                "jx xpclr -pfile cohort -p1 pop1.txt -p2 pop2.txt -window 50000 -step 50000 -o results/cohort_xpclr",
                "jx xpclr -bfile cohort -p1 pop1.txt -p2 pop2.txt -map mapfile.snp -ld 0.95",
            ]
        ),
        description=(
            "Windowed XP-CLR selection scan from PLINK BED or PLINK 2 PGEN, following "
            "hardingnj/xpclr v1.1.2."
        ),
    )
    data = parser.add_argument_group("Input")
    geno = data.add_mutually_exclusive_group(required=True)
    geno.add_argument("-bfile", "--bfile", default=None, help="PLINK BED/BIM/FAM prefix.")
    geno.add_argument("-pfile", "--pfile", default=None, help="PLINK 2 PGEN/PVAR(.zst)/PSAM prefix.")
    data.add_argument("-p1", "--p1", required=True, help="Population 1 sample list (IID or FID IID).")
    data.add_argument("-p2", "--p2", required=True, help="Population 2 sample list (IID or FID IID).")
    data.add_argument(
        "-map",
        "--map",
        dest="map_path",
        default=None,
        help=(
            "Optional genetic map file (standard PLINK .map or XP-CLR .snp; "
            "supports sparse anchor interpolation and controlled boundary extrapolation). "
            "Omit to use physical position * -rrate."
        ),
    )
    data.add_argument(
        "-map-unit",
        "--map-unit",
        dest="map_unit",
        choices=("auto", "cm", "morgan"),
        default="auto",
        help="Genetic distance unit in -map: auto (default), cm, or morgan.",
    )
    data.add_argument("-chr", "--chr", dest="chrom", default=None, help="Restrict scan to one chromosome.")

    scan = parser.add_argument_group("Window")
    scan.add_argument("-window", "--window", type=int, required=True, help="Window size in bp.")
    scan.add_argument("-step", "--step", type=int, required=True, help="Window step in bp.")
    advanced = parser.add_argument_group("Advanced Options")
    advanced.add_argument("-maxsnps", "--maxsnps", type=int, default=600, help="Maximum SNPs per window (default: 600).")
    advanced.add_argument("-minsnps", "--minsnps", type=int, default=10, help="Minimum SNPs per window (default: 10).")
    advanced.add_argument("-ld", "--ld", dest="ld", type=float, default=0.95, help="LD r² pruning threshold (default: 0.95).")
    advanced.add_argument("-rrate", "--rrate", type=float, default=1e-8, help="Physical-to-genetic distance rate (default: 1e-8).")
    advanced.add_argument("-ne", "--ne", type=float, default=20000.0, help="Effective population size Ne used in recombination decay (default: 20000).")
    advanced.add_argument("-seed", "--seed", type=int, default=42, help="Seed for max-SNP window sampling (default: 42).")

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
    if int(args.maxsnps) <= 0 or int(args.minsnps) < 2:
        parser.error("-maxsnps must be positive and -minsnps must be at least 2")
    if int(args.minsnps) > int(args.maxsnps):
        parser.error("-minsnps cannot exceed -maxsnps")
    if not 0.0 <= float(args.ld) <= 1.0:
        parser.error("-ld must be within [0, 1]")
    if float(args.rrate) < 0.0:
        parser.error("-rrate must be non-negative")
    if not math.isfinite(float(args.ne)) or float(args.ne) < 1.0:
        parser.error("-ne must be finite and at least 1")
    if int(args.thread) <= 0:
        parser.error("-t/--thread must be positive")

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
        fallback_prefix="xpclr",
    )
    os.makedirs(out_dir, exist_ok=True)
    output_path = f"{output_prefix}.xpclr.tsv"
    log_path = f"{output_prefix}.xpclr.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    detected_threads = max(1, int(detect_effective_threads()))
    using_threads = int(args.thread)

    emit_cli_config_and_log(
        logger,
        module_name="XP-CLR",
        sections=[
            (
                "Input",
                [
                    (input_label, geno_prefix),
                    ("Population 1", args.p1),
                    ("Population 2", args.p2),
                    (
                        "Map",
                        f"{args.map_path} (unit={args.map_unit})"
                        if args.map_path
                        else "physical-distance fallback",
                    ),
                    ("Chromosome", args.chrom or "all"),
                ],
            ),
            (
                "Scan",
                [
                    ("Window", f"{int(args.window):,} bp"),
                    ("Step", f"{int(args.step):,} bp"),
                    ("Max SNPs", int(args.maxsnps)),
                    ("Min SNPs", int(args.minsnps)),
                    ("LD cutoff", float(args.ld)),
                    ("Recombination rate", float(args.rrate)),
                    ("Effective size (Ne)", float(args.ne)),
                ],
            ),
        ],
        args=args,
        requested_threads=using_threads,
        using_threads=using_threads,
        detected_threads=detected_threads,
        output_prefix=output_prefix,
        output_extra_rows=[("Output table", output_path), ("Log file", log_path)],
        default_prog="jx xpclr",
    )

    columns = [
        Column("task", "Task", align="left", min_width=15, max_width=22),
        Column("windows", "Windows", align="left", fmt="int", min_width=8, optional=True, agg="max"),
        Column("valid", "Valid", align="left", fmt="int", min_width=7, optional=True, agg="max"),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    reporter = RunReporter(
        module="XP-CLR",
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

    map_report: dict[str, object] | None = None

    def _on_map_report(payload: str) -> None:
        nonlocal map_report
        try:
            parsed = json.loads(payload)
            if isinstance(parsed, dict):
                map_report = parsed
        except Exception:
            pass

    try:
        reporter.begin_preparation()
        _require_backend()
        missing = [path for path in required_files if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(
                "incomplete PLINK input prefix; missing: " + ", ".join(missing)
            )
        for path in (args.p1, args.p2, args.map_path):
            if path and not os.path.isfile(path):
                raise FileNotFoundError(path)
        reporter.prep(f"Input ready ({input_label}: {os.path.basename(geno_prefix)})")

        t_task = time.monotonic()
        with reporter.task("Windowed XP-CLR") as task:
            stage_labels = ("XP-CLR omega", "XP-CLR windows")

            def _on_progress(stage: int, done: int, total: int) -> None:
                try:
                    s_idx = min(max(0, int(stage)), len(stage_labels) - 1)
                    task.progress(
                        max(0, int(done)),
                        max(1, int(total)),
                        stage=stage_labels[s_idx],
                        kind="determinate",
                    )
                except Exception:
                    pass

            n_windows, n_valid = jxrs.xpclr_bed_to_tsv(
                rust_input,
                args.p1,
                args.p2,
                output_path,
                map_path=args.map_path,
                chrom=args.chrom,
                window=int(args.window),
                step=int(args.step),
                maxsnps=int(args.maxsnps),
                minsnps=int(args.minsnps),
                ld_cutoff=float(args.ld),
                rrate=float(args.rrate),
                seed=int(args.seed),
                threads=using_threads,
                progress_callback=_on_progress,
                progress_every=0,
                map_unit=str(args.map_unit),
                report_callback=(_on_map_report if args.map_path else None),
                ne=float(args.ne),
            )
            if map_report is not None:
                extrap_left = int(map_report.get("extrapolated_left", 0) or 0)
                extrap_right = int(map_report.get("extrapolated_right", 0) or 0)
                extrap_total = extrap_left + extrap_right
                logger.info(
                    "Genetic map: format=%s, unit=%s->Morgan, anchors=%d (%d chroms), "
                    "sites[exact=%d, interpolated=%d, extrapolated=%d (left=%d, right=%d)]",
                    str(map_report.get("format", "unknown")),
                    str(map_report.get("unit", "unknown")),
                    int(map_report.get("n_anchors", 0) or 0),
                    int(map_report.get("n_chroms", 0) or 0),
                    int(map_report.get("exact_sites", 0) or 0),
                    int(map_report.get("interpolated_sites", 0) or 0),
                    extrap_total,
                    extrap_left,
                    extrap_right,
                )
                for warning_msg in map_report.get("warnings", []) or []:
                    reporter.warn(f"Genetic map: {warning_msg}")
            task.artifact(output_path, "XP-CLR table")
            task.result(
                task="Windowed XP-CLR",
                windows=int(n_windows),
                valid=int(n_valid),
                time_s=max(0.0, time.monotonic() - t_task),
                rss_bytes=_sample_rss_bytes(),
            )

        t_plot = time.monotonic()
        with reporter.task("Manhattan plot") as task:
            plot_svg = f"{output_prefix}.xpclr.svg"
            n_plotted, plot_paths = _render_population_manhattan_quiet(
                output_path,
                outsvg=plot_svg,
                score_col="XPCLR",
                score_label="XP-CLR",
            )
            for path in plot_paths:
                task.artifact(path, "Manhattan plot")
            task.result(
                task="Manhattan plot",
                windows=int(n_plotted),
                valid=int(n_plotted),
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
        logger.error("XP-CLR failed: %s", exc)
    finally:
        reporter.finish(
            status=run_status,
            error=run_error,
            extra_stats=build_rss_stats(task_sampled_peak_bytes=peak_rss_bytes),
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
