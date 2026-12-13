from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import math
import os
import re
import signal
import socket
import threading
import time
from pathlib import Path

try:
    from janusx import janusx as jxrs
except Exception:
    jxrs = None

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
from ._common.interrupt import force_exit
from ._common.log import setup_logging
from ._common.outprefix import apply_output_prefix_compat
from ._common.pathcheck import format_path_for_display, safe_expanduser
from ._common.progress import (
    CliStatus,
    build_rich_progress,
    format_elapsed,
    log_success,
    rich_progress_available,
    stdout_is_tty,
)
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


_FASTQ_EXTS = (".fastq.gz", ".fq.gz", ".fastq.zst", ".fq.zst", ".fastq", ".fq")
_FASTQ_PAIR_RE = re.compile(
    r"^(?P<prefix>.+?)(?P<sep>[._-])(?P<r>[Rr]?)(?P<mate>[12])(?P<tail>(?:[._-]001)?)$"
)


@dataclass(frozen=True)
class _ProgressFileGroup:
    label: str
    file_indices: tuple[int, ...]
    total_bytes: int


def _parse_fastq_pair_key(
    path: str,
) -> tuple[tuple[str, str, str, bool, str, str], int, str] | None:
    p = Path(path)
    name = p.name
    low = name.lower()
    matched_ext = None
    for ext in _FASTQ_EXTS:
        if low.endswith(ext):
            matched_ext = ext
            break
    if matched_ext is None:
        return None
    stem = name[: -len(matched_ext)]
    m = _FASTQ_PAIR_RE.match(stem)
    if m is None:
        return None
    prefix = m.group("prefix")
    sep = m.group("sep")
    has_r = bool(m.group("r"))
    mate = int(m.group("mate"))
    tail = m.group("tail") or ""
    key = (str(p.parent), prefix, sep, has_r, tail, matched_ext)
    label_base = f"{prefix}{tail}"
    return key, mate, label_base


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


def _truncate_progress_label(label: str, max_len: int = 38) -> str:
    s = str(label)
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


def _group_input_files_for_progress(input_files: list[str]) -> list[_ProgressFileGroup]:
    sizes: list[int] = []
    for p in input_files:
        try:
            sizes.append(max(0, int(os.path.getsize(p))))
        except OSError:
            sizes.append(0)

    candidates: dict[tuple[str, str, str, bool, str, str], dict[int, list[int]]] = {}
    label_bases: dict[tuple[str, str, str, bool, str, str], str] = {}
    parsed_by_idx: dict[int, tuple[tuple[str, str, str, bool, str, str], int, str]] = {}
    for idx, p in enumerate(input_files):
        parsed = _parse_fastq_pair_key(p)
        if parsed is None:
            continue
        key, mate, label_base = parsed
        parsed_by_idx[idx] = parsed
        label_bases[key] = label_base
        candidates.setdefault(key, {1: [], 2: []})[mate].append(idx)

    paired_partner: dict[int, tuple[int, int, str]] = {}
    for key, mates in candidates.items():
        if len(mates[1]) == 1 and len(mates[2]) == 1:
            i1 = mates[1][0]
            i2 = mates[2][0]
            lbl = f"{label_bases[key]} (R1+R2)"
            paired_partner[i1] = (i1, i2, lbl)
            paired_partner[i2] = (i1, i2, lbl)

    groups: list[_ProgressFileGroup] = []
    consumed: set[int] = set()
    for idx, p in enumerate(input_files):
        if idx in consumed:
            continue
        if idx in paired_partner:
            i1, i2, lbl = paired_partner[idx]
            consumed.add(i1)
            consumed.add(i2)
            groups.append(
                _ProgressFileGroup(
                    label=lbl,
                    file_indices=(i1, i2),
                    total_bytes=sizes[i1] + sizes[i2],
                )
            )
        else:
            consumed.add(idx)
            groups.append(
                _ProgressFileGroup(
                    label=Path(p).name,
                    file_indices=(idx,),
                    total_bytes=sizes[idx],
                )
            )
    return groups


class _KmerCountCliProgress:
    """Multi-bar rich.progress renderer for `jx kmer` (per-FASTA / paired-FASTQ + Stage 2 buckets)."""

    def __init__(self, input_files: list[str]) -> None:
        self._lock = threading.Lock()
        self._groups = _group_input_files_for_progress(input_files)
        self._file_to_group: dict[int, int] = {}
        self._file_totals: list[int] = [0] * len(input_files)
        self._file_done: list[int] = [0] * len(input_files)
        for idx, p in enumerate(input_files):
            try:
                self._file_totals[idx] = max(0, int(os.path.getsize(p)))
            except OSError:
                self._file_totals[idx] = 0
        for g_idx, grp in enumerate(self._groups):
            for f_idx in grp.file_indices:
                self._file_to_group[f_idx] = g_idx

        self._progress = None
        self._group_task_ids: list[object] = []
        self._stage2_task_id = None
        self._stage2_total = 0
        self._closed = False

        progress = build_rich_progress(
            description_template="[green]{task.description}",
            show_spinner=True,
            show_bar=True,
            show_percentage=True,
            show_elapsed=True,
            show_remaining=True,
            finished_text=" ",
            transient=True,
        )
        if progress is not None:
            try:
                progress.start()
                for grp in self._groups:
                    desc = f"Counting {_truncate_progress_label(grp.label)}"
                    total_use = max(1, grp.total_bytes)
                    tid = progress.add_task(desc, total=total_use)
                    self._group_task_ids.append(tid)
                self._progress = progress
            except Exception:
                try:
                    progress.stop()
                except Exception:
                    pass
                self._progress = None
                self._group_task_ids = []

    @property
    def active(self) -> bool:
        return self._progress is not None

    def callback(self, stage: int, item_idx: int, done: int, total: int) -> None:
        stage_i = int(stage)
        item_i = int(item_idx)
        done_i = max(0, int(done))
        total_i = max(0, int(total))
        with self._lock:
            if self._closed or self._progress is None:
                return
            if stage_i == 1:
                if not (0 <= item_i < len(self._file_done)):
                    return
                if total_i > 0:
                    self._file_totals[item_i] = total_i
                self._file_done[item_i] = (
                    min(done_i, self._file_totals[item_i])
                    if self._file_totals[item_i] > 0
                    else done_i
                )
                g_idx = self._file_to_group.get(item_i)
                if g_idx is None or g_idx >= len(self._group_task_ids):
                    return
                grp = self._groups[g_idx]
                grp_total = sum(self._file_totals[i] for i in grp.file_indices)
                grp_done = sum(self._file_done[i] for i in grp.file_indices)
                if grp_total == 0:
                    completed = 1 if done_i >= total_i else 0
                    total_use = 1
                else:
                    completed = min(grp_done, grp_total)
                    total_use = grp_total
                self._progress.update(
                    self._group_task_ids[g_idx],
                    completed=completed,
                    total=total_use,
                )
            elif stage_i == 2:
                total_use = max(1, total_i)
                completed = min(done_i, total_use)
                if self._stage2_task_id is None:
                    self._stage2_total = total_use
                    self._stage2_task_id = self._progress.add_task(
                        "Finalizing .jxk buckets",
                        total=total_use,
                        completed=completed,
                    )
                else:
                    if self._stage2_total != total_use:
                        self._stage2_total = total_use
                    self._progress.update(
                        self._stage2_task_id,
                        completed=completed,
                        total=total_use,
                    )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._progress is not None:
                try:
                    self._progress.stop()
                finally:
                    self._progress = None
                    self._group_task_ids = []
                    self._stage2_task_id = None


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
    add_common_runtime_args(
        common_group,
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
    rt = resolve_common_runtime(args, parser, apply_device=False)

    if float(args.limit_mem_gb) <= 0.0:
        parser.error("-mem-decode/--mem-decode must be > 0 GB.")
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
    _require_rust_backend()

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
        logger.info("Input FASTA/FASTQ files:")
        for idx, path in enumerate(input_files, start=1):
            logger.info(f"  [{idx}] {path}")

        auto_tmp_dir = not bool(args.tmp_dir)
        t0 = time.monotonic()
        max_ram_bytes = int(getattr(args, "_max_ram_bytes", int(float(args.limit_mem_gb) * (1024**3))))
        max_ram_gb = max(1, int(max_ram_bytes // (1024**3)))
        progress_ui = _KmerCountCliProgress(input_files) if rich_progress_available() else None
        try:
            with _cooperative_sigint_scope():
                if progress_ui is not None and progress_ui.active:
                    try:
                        stats = dict(
                            jxrs.kmer_count_run(
                                input_files=input_files,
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
                                progress_callback=progress_ui.callback,
                            )
                        )
                    finally:
                        progress_ui.close()
                else:
                    if progress_ui is not None:
                        progress_ui.close()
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
                                        max_ram_bytes=max_ram_bytes,
                                        cutoff_min=int(args.cutoff_min),
                                        cutoff_max=int(args.cutoff_max),
                                        counter_max=int(args.counter_max),
                                        canonical=canonical,
                                        input_type=input_type,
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
                                max_ram_bytes=max_ram_bytes,
                                cutoff_min=int(args.cutoff_min),
                                cutoff_max=int(args.cutoff_max),
                                counter_max=int(args.counter_max),
                                canonical=canonical,
                                input_type=input_type,
                                min_qual=int(args.min_qual),
                            )
                        )
        finally:
            if auto_tmp_dir:
                try:
                    Path(tmp_dir).rmdir()
                except OSError:
                    pass

        stage1_s = float(stats.get("stage1_time_s", 0.0))
        stage2_s = float(stats.get("stage2_time_s", 0.0))
        n_seq = int(stats.get("n_sequences", 0))
        n_unique = int(stats.get("n_unique_kmers", 0))
        n_total = int(stats.get("n_total_kmers", 0))
        log_success(
            logger,
            f"Counting k-mers (sequences={n_seq}, unique={n_unique}, total={n_total}) "
            f"...Finished [stage1 {format_elapsed(stage1_s)}/stage2 {format_elapsed(stage2_s)}]",
        )
        if n_total == 0:
            logger.warning(
                "Output .jxk is empty (total_kmers=0). Try smaller -k and/or lower -ci "
                "(e.g. -ci 1), or provide longer input sequences."
            )

        jxk_path = str(stats.get("jxk") or f"{output_prefix}.jxk")
        log_success(
            logger,
            f"Saved k-mer database (.jxk):\n"
            f"  {format_path_for_display(jxk_path)}",
        )
        lt = time.localtime()
        endinfo = (
            f"\nFinished k-mer counting. Total wall time: "
            f"{round(time.monotonic() - t0, 2)} seconds\n"
            f"{lt.tm_year}-{lt.tm_mon}-{lt.tm_mday} "
            f"{lt.tm_hour}:{lt.tm_min}:{lt.tm_sec}"
        )
        log_success(logger, endinfo)
        return 0
    except KeyboardInterrupt:
        force_exit(
            130,
            "Interrupted by user (Ctrl+C).",
            signum=int(getattr(signal, "SIGINT", 2)),
        )
        return 130
    except Exception as exc:
        logger.error(str(exc))
        return 1


if __name__ == "__main__":
    from janusx.script._common.interrupt import install_interrupt_handlers

    install_interrupt_handlers()
    raise SystemExit(main())
