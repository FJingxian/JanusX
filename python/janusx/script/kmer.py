from __future__ import annotations

import argparse
import gzip
import math
import os
import re
import socket
import time
from pathlib import Path

try:
    from janusx import janusx as jxrs
except Exception:
    jxrs = None

from ._common.cli_args import (
    add_common_memory_arg,
    add_common_out_arg,
    add_common_prefix_arg,
    add_common_thread_arg,
)
from ._common.config_render import emit_cli_configuration
from ._common.cli_core import CliArgumentParser, cli_help_formatter, minimal_help_epilog
from ._common.log import setup_logging
from ._common.outprefix import apply_output_prefix_compat
from ._common.pathcheck import format_path_for_display, safe_expanduser
from ._common.progress import CliStatus, format_elapsed, log_success, stdout_is_tty
from ._common.threads import detect_effective_threads, format_requested_thread_usage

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


def build_parser() -> argparse.ArgumentParser:
    parser = CliArgumentParser(
        prog="jx kmer",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx kmer -fa sample.fastq.gz -o out/sample_k19 -k 19 -t 8",
                "jx kmer -fa read_1.fq.gz read_2.fq.gz -o out/sample_pe -k 31 -ci 1",
                "Common params: -fa/-t/-o/-k/-mem",
                "Count params: -ci/-cx/-q/--counter-max/--tmp-dir",
            ]
        ),
        description=(
            "Native Rust k-mer counting workflow for FASTA/FASTQ(.gz/.zst) input (1 <= k <= 31). "
            "Generates a single-sample JanusX k-mer database (<prefix>.jxk) with u16 counts and <prefix>.kmer.log. "
            f"For k > 31, use KFC ({KFC_URL})."
        ),
    )
    common_group = parser.add_argument_group("Common arguments")
    count_group = parser.add_argument_group("Kmer count optional arguments")

    common_group.add_argument(
        "-fa",
        "--fa",
        nargs="+",
        action="append",
        required=True,
        help="Input FASTQ/FASTA(.gz/.zst) files (supports multiple paths or repeated -fa). Multiple files are counted into one .jxk database.",
    )

    add_common_thread_arg(common_group, default_threads=8, help_profile="default")
    add_common_out_arg(common_group, default=".", help_profile="default")
    add_common_prefix_arg(common_group, default=None, help_profile="first_input")
    common_group.add_argument(
        "-k",
        "--kmer-len",
        type=int,
        default=19,
        help=f"K-mer length (1..31, default: 19). For k > 31, use KFC ({KFC_URL}).",
    )
    add_common_memory_arg(
        common_group,
        default=8,
        dest="limit_mem_gb",
        metavar="MEMORY",
        help_text=(
            "Runtime memory budget in GB before spilling bucket runs to disk "
            "(default: %(default)s)."
        ),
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
    parser = build_parser()
    args = parser.parse_args()

    if float(args.limit_mem_gb) < 1.0:
        parser.error("-mem/--memory must be >= 1 GB.")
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
    _require_rust_backend()

    input_files = [str(safe_expanduser(x)) for group in args.fa for x in group]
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

    detected_threads = int(detect_effective_threads())
    requested_threads = int(args.thread)
    threads = max(1, int(requested_threads))
    if threads > detected_threads:
        logger.warning(
            f"Requested threads={threads} exceeds detected available={detected_threads}; "
            f"using {detected_threads}."
        )
        threads = int(detected_threads)

    use_spinner = bool(stdout_is_tty())
    canonical = _env_flag("JANUSX_KMER_CANONICAL", default=True)

    try:
        for p in input_files:
            if not Path(p).is_file():
                raise FileNotFoundError(f"Input file not found: {p}")
        input_files = [str(Path(p).resolve()) for p in input_files]

        tmp_dir = str(safe_expanduser(args.tmp_dir)) if args.tmp_dir else f"{output_prefix}.jxk_tmp"
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        input_type = _infer_input_type(input_files)

        emit_cli_configuration(
            logger,
            app_title="JanusX kmer",
            config_title="Native Rust k-mer counting (.jxk)",
            host=socket.gethostname(),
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
                (
                    "Runtime",
                    [
                        (
                            "Threads",
                            format_requested_thread_usage(
                                requested_threads=requested_threads,
                                using_threads=threads,
                                detected_threads=detected_threads,
                            ),
                        ),
                        ("Memory budget GB", float(args.limit_mem_gb)),
                        ("Tmp dir", tmp_dir),
                        ("Log file", log_path),
                    ],
                ),
            ],
            footer_rows=[("Output prefix", output_prefix)],
        )
        logger.info("Input FASTA/FASTQ files:")
        for idx, path in enumerate(input_files, start=1):
            logger.info(f"  [{idx}] {path}")

        t0 = time.monotonic()
        logger.info(
            f"Running k-mer count: inputs={len(input_files)}, k={int(args.kmer_len)}, "
            f"threads={threads}, limit_mem_gb={float(args.limit_mem_gb):.2f}, input_type={input_type}"
        )

        max_ram_gb = max(1, int(math.ceil(float(args.limit_mem_gb))))
        if use_spinner:
            with CliStatus("Counting k-mers...", enabled=True, use_process=True) as task:
                try:
                    stats = dict(
                        jxrs.kmer_count_run(
                            input_files=input_files,
                            output_prefix=output_prefix,
                            tmp_dir=tmp_dir,
                            kmer_len=int(args.kmer_len),
                            threads=threads,
                            max_ram_gb=max_ram_gb,
                            cutoff_min=int(args.cutoff_min),
                            cutoff_max=int(args.cutoff_max),
                            counter_max=int(args.counter_max),
                            canonical=canonical,
                            input_type="auto",
                            min_qual=int(args.min_qual),
                        )
                    )
                except Exception:
                    task.fail("Counting k-mers ...Failed")
                    raise
        else:
            stats = dict(
                jxrs.kmer_count_run(
                    input_files=input_files,
                    output_prefix=output_prefix,
                    tmp_dir=tmp_dir,
                    kmer_len=int(args.kmer_len),
                    threads=threads,
                    max_ram_gb=max_ram_gb,
                    cutoff_min=int(args.cutoff_min),
                    cutoff_max=int(args.cutoff_max),
                    counter_max=int(args.counter_max),
                    canonical=canonical,
                    input_type="auto",
                    min_qual=int(args.min_qual),
                )
            )

        logger.info(
            f"Count finished: stage1={float(stats.get('stage1_time_s', 0.0)):.3f}s, "
            f"stage2={float(stats.get('stage2_time_s', 0.0)):.3f}s, "
            f"sequences={int(stats.get('n_sequences', 0))}, "
            f"unique={int(stats.get('n_unique_kmers', 0))}, total={int(stats.get('n_total_kmers', 0))}"
        )
        if int(stats.get("n_total_kmers", 0)) == 0:
            logger.warning(
                "Output .jxk is empty (total_kmers=0). Try smaller -k and/or lower -ci "
                "(e.g. -ci 1), or provide longer input sequences."
            )

        jxk_path = str(stats.get("jxk") or f"{output_prefix}.jxk")
        log_success(logger, f"kmer finished [{format_elapsed(time.monotonic() - t0)}]")
        logger.info("Output files:")
        logger.info(f"  {format_path_for_display(jxk_path)}")
        logger.info(f"Log file: {format_path_for_display(log_path)}")
        return 0
    except Exception as exc:
        logger.error(str(exc))
        return 1


if __name__ == "__main__":
    from janusx.script._common.interrupt import install_interrupt_handlers

    install_interrupt_handlers()
    raise SystemExit(main())
