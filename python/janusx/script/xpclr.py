"""XP-CLR command exposed as ``jx xpclr``."""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import time
from pathlib import Path

from janusx._plink import normalize_plink_prefix, pvar_path_for_prefix

from ._common.cli_args import add_common_prefix_arg, add_common_runtime_args, resolve_common_runtime
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.config_render import emit_cli_configuration
from ._common.log import setup_logging
from ._common.outprefix import apply_output_prefix_compat
from ._common.pathcheck import format_path_for_display
from ._common.config_render import format_cli_finished_message
from ._common.progress import CliStatus, log_success
from ._common.threads import detect_effective_threads
from .population_progress import PopulationScanProgress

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
    parser = build_parser()
    args = parser.parse_args()
    resolve_common_runtime(args, parser, apply_device=False)
    _require_backend()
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
    missing = [path for path in required_files if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("incomplete PLINK input prefix; missing: " + ", ".join(missing))
    for path in (args.p1, args.p2, args.map_path):
        if path and not os.path.isfile(path):
            raise FileNotFoundError(path)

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
    emit_cli_configuration(
        logger,
        app_title="JanusX - XP-CLR",
        config_title="Windowed XP-CLR",
        host=socket.gethostname(),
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
                    ("Window", int(args.window)),
                    ("Step", int(args.step)),
                    ("Max SNPs", int(args.maxsnps)),
                    ("Min SNPs", int(args.minsnps)),
                    ("LD cutoff", float(args.ld)),
                    ("Recombination rate", float(args.rrate)),
                    ("Effective size (Ne)", float(args.ne)),
                ],
            ),
            ("Runtime", [("Threads", int(args.thread)), ("Output", output_path)]),
        ],
    )

    start = time.monotonic()
    progress = PopulationScanProgress(
        description="Computing windowed XP-CLR",
        stages=2,
        stage_labels=("XP-CLR omega", "XP-CLR windows"),
        log_unit="site",
        stage_weights=(0.2, 0.8),
    )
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
        with CliStatus(
            "Computing windowed XP-CLR...",
            enabled=not progress.enabled,
        ) as task:
            try:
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
                    threads=int(args.thread),
                    progress_callback=(progress.callback if progress.enabled else None),
                    progress_every=0,
                    map_unit=str(args.map_unit),
                    report_callback=(_on_map_report if args.map_path else None),
                    ne=float(args.ne),
                )
            except Exception:
                progress.close()
                task.fail("Computing windowed XP-CLR ...Failed")
                raise
            progress.finish()
            task.complete("Computing windowed XP-CLR ...Finished")
    finally:
        progress.close()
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
            logger.warning("Genetic map: %s", str(warning_msg))
    # Import the plotting stack only after the Rust scan completes.  This
    # keeps ``jx xpclr -h`` and the population scan startup path lightweight.
    from janusx.assoc.workflow_ui import _run_fast_manhattan_from_tsv_with_status

    plot_svg = f"{output_prefix}.xpclr.svg"
    _plot_elapsed, plot_paths = _run_fast_manhattan_from_tsv_with_status(
        output_path,
        outsvg=plot_svg,
        score_col="XPCLR",
        score_label="XP-CLR",
    )
    log_success(logger, f"XP-CLR table saved: {format_path_for_display(output_path)}")
    for path in plot_paths:
        log_success(logger, f"XP-CLR Manhattan plot saved: {format_path_for_display(path)}")
    elapsed = max(0.0, time.monotonic() - start)
    log_success(logger, format_cli_finished_message(elapsed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
