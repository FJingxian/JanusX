"""Unified CLI + Log reporting framework for JanusX modules.

Provides a single structured event/lifecycle API (`RunReporter`, `TaskReporter`,
`StageReporter`, `Column`, `ArtifactRegistry`) so analysis modules emit structured
metrics and artifacts once while Console and Log render independently:

- Console: concise Preparation lines, a single-header streaming `TaskTable` with
  live TTY spinner and width-aware optional columns, and a compact `Results`
  summary (exact paths for single-file runs, counts by kind for batch runs).
- Log file: structured plain-text sections (`[ Preparation ]`, `[ Task Execution ]`,
  `[ Summary ]`, `[ Outputs Generated ]`, `[ Run Statistics ]`) with full stage
  timings and every generated artifact path, free of ANSI/spinner noise.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
import warnings
import weakref
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Optional, Sequence

try:
    import resource
except Exception:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

from .cli_theme import colors_enabled
from .pathcheck import format_path_for_display
from .progress import (
    _emit_to_file_handlers,
    format_elapsed,
    format_progress_bar,
    format_progress_indicator,
    print_failure,
    print_success,
    stdout_is_tty,
)

_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_ANSI_RESET = "\033[0m"
_ANSI_DIM = "\033[2m"
_ANSI_BOLD = "\033[1m"
_ANSI_GREEN = "\033[32m"
_ANSI_RED = "\033[31m"
_ANSI_CYAN = "\033[36m"
_ANSI_YELLOW = "\033[33m"


BYTES_PER_GIB: float = float(1024 ** 3)

_CANONICAL_MODULES: dict[str, str] = {
    "gwas": "GWAS",
    "postgwas": "PostGWAS",
    "post-gwas": "PostGWAS",
    "post_gwas": "PostGWAS",
    "gs": "GS",
    "grm": "GRM",
    "pca": "PCA",
    "reml": "REML",
    "gstats": "GStats",
    "ibd": "IBD",
    "phasing": "Phasing",
    "imputation": "Imputation",
    "imp": "Imputation",
}


_CANONICAL_MODELS: dict[str, str] = {
    "lm": "lm",
    "lmm": "lmm",
    "lmm2": "lmm2",
    "fvlmm": "fvlmm",
    "splmm": "splmm",
    "sparselmm": "splmm",
    "splmm2": "splmm2",
    "sparselmm2": "splmm2",
    "splmm-exact": "splmm-exact",
    "mflmm": "mflmm",
    "farm": "farmcpu",
    "farmcpu": "farmcpu",
    "algwas": "algwas",
    "hgwas": "hgwas",
}


def canonical_module_name(name: str) -> str:
    """Return canonical JanusX module display name for Config, Tasks, and Footer."""
    raw = str(name or "").strip()
    if not raw:
        return "JanusX"
    return _CANONICAL_MODULES.get(raw.lower(), raw)


def canonical_model_name(name: Any) -> str:
    """Return canonical CLI model name (e.g. fvlmm, splmm, mflmm, farmcpu)."""
    raw = str(name or "").strip()
    if not raw:
        return ""
    if "(" in raw:
        head, tail = raw.split("(", 1)
        canon_head = _CANONICAL_MODELS.get(head.strip().lower(), head.strip())
        return f"{canon_head}({tail}"
    return _CANONICAL_MODELS.get(raw.lower(), raw)


def build_rss_stats(
    *,
    task_sampled_peak_bytes: Optional[int] = None,
    current_rss_bytes: Optional[int] = None,
    process_peak_rss_bytes: Optional[int] = None,
) -> list[tuple[str, str]]:
    """Return clearly distinguished Current RSS, Task Sampled Peak RSS, and Process Peak RSS."""
    if current_rss_bytes is None or process_peak_rss_bytes is None:
        cur_b, peak_b = get_process_rss_bytes()
        if current_rss_bytes is None:
            current_rss_bytes = cur_b
        if process_peak_rss_bytes is None:
            process_peak_rss_bytes = peak_b
    stats: list[tuple[str, str]] = []
    cur_gib = bytes_to_gib(current_rss_bytes)
    if cur_gib is not None:
        stats.append(("Current RSS", f"{cur_gib:.2f} GiB"))
    task_gib = bytes_to_gib(task_sampled_peak_bytes)
    if task_gib is not None:
        stats.append(("Task Sampled Peak RSS", f"{task_gib:.2f} GiB"))
    proc_gib = bytes_to_gib(process_peak_rss_bytes)
    if proc_gib is not None:
        stats.append(("Process Peak RSS", f"{proc_gib:.2f} GiB"))
    return stats


def bytes_to_gib(nbytes: Any) -> Optional[float]:
    """Convert raw memory bytes to binary GiB, returning None for invalid values."""
    if nbytes is None:
        return None
    try:
        val = float(nbytes)
    except (TypeError, ValueError):
        return None
    if not (val == val) or val < 0.0:  # NaN or negative
        return None
    return val / BYTES_PER_GIB


def get_process_rss_bytes() -> tuple[Optional[int], Optional[int]]:
    """Return ``(current_rss_bytes, peak_rss_bytes)`` for the current process."""
    current_rss: Optional[int] = None
    try:
        import psutil  # type: ignore

        current_rss = int(psutil.Process().memory_info().rss)
    except Exception:
        current_rss = None
    if current_rss is None or current_rss <= 0:
        try:
            from . import sysinfo

            val = int(sysinfo.Process(os.getpid()).memory_info().rss)
            if val > 0:
                current_rss = val
        except Exception:
            pass

    peak_rss: Optional[int] = None
    if resource is not None:
        try:
            ru_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if ru_max > 0:
                # macOS reports bytes; Linux/BSD report KiB.
                peak_rss = ru_max if sys.platform == "darwin" else (ru_max * 1024)
        except Exception:
            peak_rss = None
    if current_rss is not None:
        peak_rss = current_rss if peak_rss is None else max(peak_rss, current_rss)
    return current_rss, peak_rss


def format_timezone_label(dt: Optional[datetime] = None) -> str:
    """Format local timezone name and UTC offset, e.g. ``JST (UTC+09:00)``."""
    local_dt = (dt if dt is not None else datetime.now().astimezone()).astimezone()
    offset = local_dt.utcoffset()
    if offset is None:
        utc_str = "UTC+00:00"
    else:
        total_min = int(round(offset.total_seconds() / 60.0))
        sign = "+" if total_min >= 0 else "-"
        hh, mm = divmod(abs(total_min), 60)
        utc_str = f"UTC{sign}{hh:02d}:{mm:02d}"
    tz_name = (local_dt.tzname() or "").strip()
    if tz_name and tz_name != utc_str:
        return f"{tz_name} ({utc_str})"
    return utc_str


def format_timestamp_with_tz(dt: Optional[datetime] = None) -> str:
    """Format local timestamp uniformly as YYYY-MM-DD HH:MM:SS."""
    local_dt = (dt if dt is not None else datetime.now().astimezone()).astimezone()
    return local_dt.strftime("%Y-%m-%d %H:%M:%S")


def format_timestamp_console(dt: Optional[datetime] = None) -> str:
    """Format local timestamp uniformly as YYYY-MM-DD HH:MM:SS."""
    local_dt = (dt if dt is not None else datetime.now().astimezone()).astimezone()
    return local_dt.strftime("%Y-%m-%d %H:%M:%S")


def _format_relative_path(path: str | os.PathLike[str]) -> str:
    """Prefer a relative path under cwd; fall back to format_path_for_display."""
    raw = str(os.fspath(path)).strip()
    if not raw:
        return ""
    try:
        rel = os.path.relpath(os.path.abspath(raw), os.getcwd())
        if rel and not rel.startswith("..") and not os.path.isabs(rel):
            return rel
    except Exception:
        pass
    return format_path_for_display(raw)


@dataclass(frozen=True)
class OutputSpec:
    """Canonical single-source output directory and filename prefix."""

    directory: Optional[str] = None
    prefix: Optional[str] = None

    def combined_prefix(self) -> Optional[str]:
        """Return a single unified output prefix path combining directory and prefix."""
        d = (self.directory or "").strip()
        p = (self.prefix or "").strip()
        if d and p:
            if d in {".", "./"}:
                return p
            return os.path.join(d, p)
        return d or p or None


def resolve_output_spec(
    output_dir: Optional[object] = None,
    output_prefix: Optional[object] = None,
    output_path: Optional[object] = None,
) -> OutputSpec:
    """Normalize `(output_dir, output_prefix, output_path)` into `(directory, prefix)` without double-joining."""
    raw_dir = str(output_dir).strip() if (output_dir is not None and str(output_dir).strip() != "") else None
    raw_path = str(output_path).strip() if (output_path is not None and str(output_path).strip() != "") else None
    raw_pref = str(output_prefix).strip() if (output_prefix is not None and str(output_prefix).strip() != "") else None

    base_dir = raw_dir or raw_path
    prefix_stem = raw_pref

    if raw_pref:
        pref_dir, pref_base = os.path.split(raw_pref)
        if pref_dir:
            if not base_dir:
                base_dir = pref_dir
            else:
                try:
                    if os.path.abspath(pref_dir) == os.path.abspath(base_dir):
                        pass
                    elif os.path.isabs(raw_pref):
                        base_dir = pref_dir
                    else:
                        norm_base = os.path.normpath(base_dir)
                        norm_pref_dir = os.path.normpath(pref_dir)
                        if norm_pref_dir == norm_base or norm_pref_dir.startswith(norm_base + os.sep):
                            base_dir = norm_pref_dir
                        else:
                            base_dir = os.path.join(base_dir, pref_dir)
                except Exception:
                    pass
            prefix_stem = pref_base or None

    norm_dir = _format_relative_path(base_dir) if base_dir else None
    norm_pref = prefix_stem.strip() if (prefix_stem and prefix_stem.strip()) else None
    return OutputSpec(directory=norm_dir, prefix=norm_pref)


def normalize_task_status(status: Any) -> str:
    """Normalize task status to SUCCESS | FAILED | SKIPPED | CANCELLED."""
    raw = str(status or "SUCCESS").strip().upper()
    if raw in {"OK", "DONE", "SUCCESS", "SUCCEEDED"}:
        return "SUCCESS"
    if raw in {"FAIL", "FAILED", "ERROR", "ERR"}:
        return "FAILED"
    if raw in {"SKIP", "SKIPPED"}:
        return "SKIPPED"
    if raw in {"CANCEL", "CANCELLED", "CANCELED", "INTERRUPTED"}:
        return "CANCELLED"
    return raw or "SUCCESS"


def normalize_run_status(status: Any) -> str:
    """Normalize run status to SUCCESS | PARTIAL_FAILURE | FAILED | CANCELLED."""
    raw = str(status or "SUCCESS").strip().upper()
    if raw in {"PARTIAL", "PARTIAL_FAILURE", "PARTIAL_FAILED"}:
        return "PARTIAL_FAILURE"
    return normalize_task_status(raw)


def format_status_console(status: Any) -> str:
    """Format task status identically across Console TaskTable and Log."""
    return normalize_task_status(status)


def _singularize_unit(unit: str, count: int) -> str:
    u = str(unit or "").strip()
    if count == 1 and u.endswith("s") and len(u) > 1:
        return u[:-1]
    return u


def emit_run_footer(
    *,
    module: str,
    final_status: str,
    total_wall_s: float,
    started_at: datetime,
    finished_at: datetime,
    n_total: int,
    n_done: int,
    n_failed: int = 0,
    n_skipped: int = 0,
    cum_task_s: Optional[float] = None,
    phase_timings: Optional[dict[str, float]] = None,
    error: Optional[str] = None,
    summary_rows: Optional[Sequence[tuple[str, str]]] = None,
    extra_stats: Optional[Sequence[tuple[str, Any]]] = None,
    interactive: bool = False,
    use_color: Optional[bool] = None,
    write_console=None,
    write_log=None,
    loggers: Sequence[logging.Logger] = (),
) -> None:
    """Emit the unified JanusX Run Footer to Console and Log."""
    status_norm = normalize_run_status(final_status)
    if n_failed > 0 and status_norm == "SUCCESS":
        status_norm = "PARTIAL_FAILURE" if n_done > 0 else "FAILED"

    rows: list[tuple[str, str]] = list(summary_rows or [])
    rows.append(("Total time", format_elapsed(max(0.0, float(total_wall_s)))))
    rows.append(("Finished at", format_timestamp_with_tz(finished_at)))

    resolved_color = bool(interactive and colors_enabled()) if use_color is None else bool(use_color)

    if write_console is not None:
        res_title = f"{_ANSI_BOLD}Results{_ANSI_RESET}" if resolved_color else "Results"
        term_cols = max(20, shutil.get_terminal_size((110, 24)).columns)
        rule_w = min(term_cols, 56) if interactive else 56
        write_console(f"\n{res_title}")
        write_console(("─" * rule_w) if interactive else ("-" * rule_w))
        label_w = max((display_width(k) for k, _ in rows), default=16) + 2
        max_val_w = max(10, term_cols - label_w) if interactive else 0
        for k, v in rows:
            val_str = str(v)
            if interactive and max_val_w > 0 and display_width(val_str) > max_val_w:
                val_str = RunReporter._abbreviate_prep_message(val_str, max_val_w)
            write_console(f"{ljust_display(k, label_w)}{val_str}")

        if status_norm != "SUCCESS":
            write_console("")
            if status_norm == "PARTIAL_FAILURE":
                detail = f" ({error})" if error else ""
                status_line = f"{module} completed with {n_failed} failed task(s){detail}"
            elif status_norm == "CANCELLED":
                status_line = f"{module} cancelled by user"
            else:
                detail = f" ({error})" if error else ""
                status_line = f"{module} failed{detail}"
            if interactive:
                print_failure(status_line, force_color=resolved_color)
            else:
                write_console(f"FAIL  {status_line}")

    if write_log is not None:
        stat_rows: list[tuple[str, Any]] = [
            ("Status", status_norm),
            ("Tasks Completed", f"{n_done}/{n_total}"),
        ]
        if n_skipped > 0:
            stat_rows.append(("Tasks Skipped", n_skipped))
        if n_failed > 0:
            stat_rows.append(("Tasks Failed", n_failed))
        if error:
            stat_rows.append(("Error", error))
        if extra_stats:
            for k, v in extra_stats:
                if str(k).strip().lower() == "peak footprint":
                    continue
                stat_rows.append((str(k), v))
        if phase_timings:
            for phase_key in ("Startup", "Preparation", "Task Execution"):
                if phase_key in phase_timings and phase_timings[phase_key] is not None:
                    pv = max(0.0, float(phase_timings[phase_key]))
                    stat_rows.append((phase_key, f"{pv:.2f}s"))
        if cum_task_s is not None:
            stat_rows.append(("Cumulative Task Time", f"{max(0.0, float(cum_task_s)):.2f}s"))
        stat_rows.append(("Total Wall Time", f"{max(0.0, float(total_wall_s)):.2f}s"))
        stat_rows.append(("Started At", format_timestamp_with_tz(started_at)))
        stat_rows.append(("Finished At", format_timestamp_with_tz(finished_at)))
        key_w = max(20, max((display_width(k) for k, _ in stat_rows), default=20))
        stat_lines = ["\n[ Run Statistics ]"]
        for k, v in stat_rows:
            stat_lines.append(f"  {ljust_display(k, key_w)} : {v}")
        stat_lines.append("=" * 80)
        write_log("\n".join(stat_lines))

    for lg in loggers:
        for handler in list(getattr(lg, "handlers", [])):
            if hasattr(handler, "_janusx_footer_emitted"):
                try:
                    setattr(handler, "_janusx_footer_emitted", True)
                except Exception:
                    pass
            try:
                handler.flush()
                if hasattr(handler, "publish_now"):
                    handler.publish_now()
            except Exception:
                pass


@dataclass(frozen=True)
class Column:
    """Declarative column definition for `TaskTable`."""

    key: str
    header: str
    align: str = "left"  # "left" | "right" (all columns render left-aligned)
    fmt: str = "str"  # "str" | "int" | ".1f" | ".2f" | ".3f" | ".4f" | "gib" | "status"
    min_width: int = 4
    max_width: Optional[int] = None
    optional: bool = False  # auto-hidden on narrow terminals; always kept in log
    verbose_only: bool = False  # console-visible only when verbose=True; always in log
    log_only: bool = False  # never shown on console; always kept in log
    missing: str = "—"
    unit: Optional[str] = None
    agg: str = "none"  # "none" | "sum" | "max" | "count"
    sum_in_total: bool = False  # legacy alias for agg="sum"

    @property
    def display_header(self) -> str:
        if self.unit and f"({self.unit})" not in self.header:
            return f"{self.header}({self.unit})"
        return self.header

    @property
    def effective_agg(self) -> str:
        a = str(self.agg or "none").strip().lower()
        if a in {"sum", "max", "count"}:
            return a
        if self.sum_in_total:
            return "sum"
        return "none"


@dataclass
class StageRecord:
    name: str
    elapsed_s: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)
    status: str = "OK"


@dataclass(frozen=True)
class DiagnosticSection:
    """Structured key-value diagnostic block for `.log` output."""

    title: str
    fields: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class TaskResult:
    """Immutable single source of truth for DONE, Summary, and Log rendering."""

    elapsed_s: float
    status: str
    metrics: dict[str, Any]
    resource_usage: dict[str, Any] = field(default_factory=dict)
    artifacts: tuple[tuple[str, str], ...] = ()
    stages: tuple[StageRecord, ...] = ()
    diagnostics: tuple[tuple[str, Any], ...] = ()
    diagnostic_sections: tuple[DiagnosticSection, ...] = ()
    error: Optional[str] = None


@dataclass
class TaskRecord:
    index: int
    name: str
    status: str = "OK"
    elapsed_s: float = 0.0
    stages: list[StageRecord] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    subrows: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[tuple[str, str]] = field(default_factory=list)
    diagnostics: list[tuple[str, Any]] = field(default_factory=list)
    diagnostic_sections: list[DiagnosticSection] = field(default_factory=list)
    resource_usage: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    task_result: Optional[TaskResult] = None


class ArtifactRegistry:
    """Collects generated output files across a run and groups them by kind."""

    def __init__(self) -> None:
        self._items: list[tuple[str, str, Optional[str]]] = []
        self._seen_paths: set[str] = set()

    def add(
        self,
        path: str | os.PathLike[str],
        kind: str,
        *,
        task: Optional[str] = None,
    ) -> None:
        if path is None:
            return
        text = os.fspath(path)
        if str(text).strip() == "":
            return
        norm = str(text)
        if norm in self._seen_paths:
            return
        self._seen_paths.add(norm)
        self._items.append((str(kind).strip() or "Output", norm, task))

    def __len__(self) -> int:
        return len(self._items)

    def counts_by_kind(self) -> list[tuple[str, int]]:
        order: list[str] = []
        counts: dict[str, int] = {}
        for kind, _path, _task in self._items:
            if kind not in counts:
                order.append(kind)
                counts[kind] = 0
            counts[kind] += 1
        return [(k, counts[k]) for k in order]

    def items(self) -> list[tuple[str, str, Optional[str]]]:
        return list(self._items)

    def for_task(self, task: str) -> list[tuple[str, str]]:
        """Return ``(kind, path)`` pairs registered for a specific task."""
        target = str(task or "").strip()
        if not target:
            return []
        return [(kind, path) for kind, path, t in self._items if t == target]


def _format_cell(value: Any, fmt: str, *, missing: str = "—") -> str:
    if value is None:
        return missing
    if isinstance(value, float) and (value != value):  # NaN
        return missing
    if fmt == "int":
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return str(value)
    if fmt == "gib":
        gib = bytes_to_gib(value)
        return missing if gib is None else f"{gib:.2f}"
    if fmt.startswith(".") and fmt.endswith("f"):
        try:
            fval = float(value)
            if fval != fval:
                return missing
            return format(fval, fmt)
        except (TypeError, ValueError):
            return str(value)
    if fmt == "status":
        return format_status_console(value)
    return str(value)


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _strip_ansi(text: object) -> str:
    return _ANSI_ESCAPE_RE.sub("", str(text))


def _char_display_width(ch: str) -> int:
    if not ch:
        return 0
    if unicodedata.combining(ch) or unicodedata.category(ch) in {"Cf", "Mn", "Me"}:
        return 0
    if unicodedata.east_asian_width(ch) in {"W", "F"}:
        return 2
    return 1


def display_width(text: object) -> int:
    """Return terminal cell width of `text`, ignoring ANSI escapes and handling wide Unicode."""
    plain = _strip_ansi(text)
    return sum(_char_display_width(ch) for ch in plain)


def ljust_display(text: str, width: int) -> str:
    pad = max(0, int(width) - display_width(text))
    return f"{text}{' ' * pad}"


def rjust_display(text: str, width: int) -> str:
    pad = max(0, int(width) - display_width(text))
    return f"{' ' * pad}{text}"


def truncate_display(text: str, max_width: Optional[int]) -> str:
    if max_width is None:
        return text
    limit = int(max_width)
    if limit <= 0:
        return ""
    if display_width(text) <= limit:
        return text
    if limit <= 3:
        out_chars: list[str] = []
        used = 0
        for ch in text:
            cw = _char_display_width(ch)
            if used + cw > limit:
                break
            out_chars.append(ch)
            used += cw
        return "".join(out_chars)
    out_chars = []
    used = 0
    target = limit - 1
    for ch in text:
        cw = _char_display_width(ch)
        if used + cw > target:
            break
        out_chars.append(ch)
        used += cw
    return "".join(out_chars) + "…"


def _truncate_text(text: str, max_width: Optional[int]) -> str:
    return truncate_display(text, max_width)


def _pluralize_kind(kind: str, count: int) -> str:
    if count == 1 or kind.endswith("s"):
        return kind
    return f"{kind}s"


VALID_PROGRESS_MODES: tuple[str, ...] = ("auto", "live", "plain", "off")


def stream_is_tty(stream: Any = None) -> bool:
    """Return True when the target console stream is an interactive TTY."""
    target = sys.stdout if stream is None else stream
    try:
        return bool(target is not None and hasattr(target, "isatty") and target.isatty())
    except Exception:
        return False


def resolve_progress_mode(
    mode: Optional[str] = None,
    *,
    stream: Any = None,
    interactive: Optional[bool] = None,
) -> str:
    """Resolve effective progress mode (`live`, `plain`, or `off`).

    Precedence: explicit `mode` argument -> `JANUSX_PROGRESS` env var -> `"auto"`.
    In `"auto"` mode, uses `interactive` if explicitly provided, otherwise
    checks `stream_is_tty(stream)`. In `"live"` mode, safely degrades to
    `"plain"` when the stream is not TTY-capable (unless `interactive=True`).
    """
    raw = mode if (mode is not None and str(mode).strip() != "") else os.environ.get("JANUSX_PROGRESS", "auto")
    norm = str(raw or "auto").strip().lower()
    if norm not in VALID_PROGRESS_MODES:
        norm = "auto"

    tty_ok = bool(interactive) if interactive is not None else (
        stream_is_tty(stream) if stream is not None else stdout_is_tty()
    )
    if norm == "off":
        return "off"
    if norm == "plain":
        return "plain"
    if norm == "live":
        return "live" if tty_ok else "plain"
    # norm == "auto"
    return "live" if tty_ok else "plain"


VALID_PROGRESS_KINDS: tuple[str, ...] = ("determinate", "bounded", "indeterminate")


def _is_redundant_stage_name(task_name: str, stage_name: str) -> bool:
    """Return True when stage_name merely repeats the task's model or full name."""
    s = str(stage_name or "").strip().lower()
    if not s:
        return True
    t = str(task_name or "").strip().lower()
    if s == t:
        return True
    for sep in (" / ", " · ", "/"):
        if sep in t:
            tail = t.rsplit(sep, 1)[-1].strip()
            if s == tail or canonical_model_name(s).lower() == canonical_model_name(tail).lower():
                return True
    return canonical_model_name(s).lower() == canonical_model_name(t).lower()


@dataclass
class _StageProgressState:
    stage_id: str
    start_ts: float
    last_emit_ts: float
    last_emit_pct: Optional[float] = None
    last_emit_done: int = -1
    emitted_any_prog: bool = False
    last_done: int = 0
    last_total: Optional[int] = None
    kind: str = "determinate"
    closed: bool = False


@dataclass
class _TaskProgressState:
    task_id: str
    name: str
    start_ts: float
    last_activity_ts: float
    active_stage: Optional[str] = None
    closed: bool = False
    stages: dict[str, _StageProgressState] = field(default_factory=dict)


class ProgressManager:
    """Thread-safe non-TTY progress & heartbeat manager shared across all tasks.

    Supports three progress semantics:
    - `determinate`: known total -> `%` and `ETA` (plus `cur/total` when `verbose=True`).
    - `bounded`: max iteration cap (e.g. FarmCPU Stage1, PCG, EM) -> `iter=cur/max`
      with elapsed time, never misleading `%` or `ETA`.
    - `indeterminate`: unknown total (e.g. EVD) -> elapsed and `HEARTBEAT` only.

    Implements P0 non-TTY throttling and heartbeat rules without per-task threads:
    - `START`, `DONE`, `FAILED`, `CANCELLED`, `SKIPPED`, and `STAGE` switches are
      never throttled.
    - Determinate `PROG` requires BOTH time interval (`first_delay_s` / `min_interval_s`)
      and progress delta (`min_delta_pct`).
    - Bounded `PROG` requires time interval and advancing iteration count.
    - A single shared lazy daemon monitor thread emits `HEARTBEAT` after `max_silence_s`.
    - Late progress events arriving after `end_stage` or `end_task` are ignored.
    - Output is strictly plain ASCII and flushes immediately.
    """

    def __init__(
        self,
        *,
        mode: str,
        emit_fn,
        verbose: bool = False,
        first_delay_s: float = 3.0,
        min_interval_s: float = 3.0,
        min_delta_pct: float = 10.0,
        max_silence_s: float = 30.0,
        poll_interval_s: Optional[float] = None,
    ) -> None:
        self.mode = str(mode)
        self._emit_fn = emit_fn
        self.verbose = bool(verbose)
        self.first_delay_s = max(0.0, float(first_delay_s))
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.min_delta_pct = max(0.0, float(min_delta_pct))
        self.max_silence_s = max(0.0, float(max_silence_s))
        self._poll_interval_s = (
            max(0.02, float(poll_interval_s))
            if poll_interval_s is not None
            else min(1.0, max(0.05, self.max_silence_s / 4.0 if self.max_silence_s > 0 else 1.0))
        )
        self._lock = threading.RLock()
        self._tasks: dict[str, _TaskProgressState] = {}
        self._stop_evt = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._stopped = False

    def _emit_line(self, line: str) -> None:
        try:
            self._emit_fn(line)
        except Exception:
            pass

    def _ensure_monitor_started(self) -> None:
        if self.mode != "plain" or self.max_silence_s <= 0.0 or self._stopped:
            return
        if self._monitor_thread is None or not self._monitor_thread.is_alive():
            self._stop_evt.clear()
            self._monitor_thread = threading.Thread(
                target=self._monitor_loop,
                name="janusx-progress-heartbeat",
                daemon=True,
            )
            self._monitor_thread.start()

    def _monitor_loop(self) -> None:
        while not self._stop_evt.wait(timeout=self._poll_interval_s):
            now = time.monotonic()
            lines_to_emit: list[str] = []
            with self._lock:
                if self._stopped or self.mode != "plain":
                    break
                for st in self._tasks.values():
                    if st.closed:
                        continue
                    if (now - st.last_activity_ts) >= self.max_silence_s:
                        st.last_activity_ts = now
                        elapsed = format_elapsed(max(0.0, now - st.start_ts))
                        if st.name and st.active_stage:
                            label_part = f"{st.name} / {st.active_stage}"
                        else:
                            label_part = st.active_stage or st.name
                        prefix = f"{st.task_id} " if (st.task_id and st.task_id != "[1/1]") else ""
                        lines_to_emit.append(
                            f"  HEARTBEAT {prefix}{label_part} [{elapsed}]"
                        )
            for line in lines_to_emit:
                self._emit_line(line)

    def start_task(self, task_id: str, name: str) -> None:
        if self.mode not in ("plain", "off"):
            return
        tid = str(task_id)
        tname = str(name)
        now = time.monotonic()
        with self._lock:
            if self._stopped:
                return
            self._tasks[tid] = _TaskProgressState(
                task_id=tid,
                name=tname,
                start_ts=now,
                last_activity_ts=now,
            )
            self._ensure_monitor_started()
        prefix = f"{tid} " if (tid and tid != "[1/1]") else ""
        self._emit_line(f"  START  {prefix}{tname}")

    def start_stage(self, task_id: str, stage_name: str) -> None:
        if self.mode not in ("plain", "off"):
            return
        tid = str(task_id)
        sname = str(stage_name or "").strip()
        if not sname:
            return
        now = time.monotonic()
        emit_stage = False
        with self._lock:
            task = self._tasks.get(tid)
            if task is None or task.closed:
                return
            if _is_redundant_stage_name(task.name, sname):
                task.active_stage = None
                task.stages[""] = _StageProgressState(
                    stage_id="",
                    start_ts=now,
                    last_emit_ts=now,
                )
                return
            task.active_stage = sname
            task.last_activity_ts = now
            task.stages[sname] = _StageProgressState(
                stage_id=sname,
                start_ts=now,
                last_emit_ts=now,
            )
            tname = task.name
            emit_stage = (self.mode == "plain")
        if emit_stage:
            label_part = f"{tname} / {sname}" if tname else sname
            prefix = f"{tid} " if (tid and tid != "[1/1]") else ""
            self._emit_line(f"  STAGE  {prefix}{label_part}")

    def end_stage(
        self,
        task_id: str,
        stage_name: Optional[str] = None,
        *,
        status: str = "SUCCESS",
        elapsed_s: Optional[float] = None,
        detail: Optional[str] = None,
    ) -> None:
        if self.mode not in ("plain", "off"):
            return
        tid = str(task_id)
        norm_status = normalize_task_status(status)
        detail_str = str(detail).strip() if detail else ""
        line: Optional[str] = None
        with self._lock:
            task = self._tasks.get(tid)
            if task is None or task.closed:
                return
            sname = str(stage_name).strip() if stage_name else (task.active_stage or "")
            stage_elapsed = elapsed_s
            if sname:
                st = task.stages.get(sname)
                if st is not None:
                    st.closed = True
                    if stage_elapsed is None:
                        stage_elapsed = max(0.0, time.monotonic() - st.start_ts)
                if task.active_stage == sname:
                    task.active_stage = None
            if sname and (norm_status in ("FAILED", "CANCELLED") or (detail_str and self.mode == "plain")):
                el = format_elapsed(max(0.0, float(stage_elapsed or 0.0)))
                status_tok = "DONE" if norm_status == "SUCCESS" else norm_status
                detail_part = f" ({detail_str})" if detail_str else ""
                label_part = f"{task.name} / {sname}" if task.name else sname
                prefix = f"{tid} " if (tid and tid != "[1/1]") else ""
                line = f"  STAGE  {prefix}{label_part} {status_tok}{detail_part} [{el}]"
                task.last_activity_ts = time.monotonic()
        if line is not None:
            self._emit_line(line)

    def update_progress(
        self,
        task_id: str,
        done: int,
        total: Optional[int] = None,
        *,
        stage: Optional[str] = None,
        kind: str = "determinate",
    ) -> None:
        if self.mode != "plain":
            return
        tid = str(task_id)
        norm_kind = str(kind or "determinate").strip().lower()
        if norm_kind not in VALID_PROGRESS_KINDS:
            norm_kind = "determinate"
        now = time.monotonic()
        line: Optional[str] = None
        with self._lock:
            task = self._tasks.get(tid)
            if task is None or task.closed:
                return
            raw_stage = str(stage).strip() if stage else (task.active_stage or "")
            stage_key = "" if _is_redundant_stage_name(task.name, raw_stage) else raw_stage
            if stage_key:
                task.active_stage = stage_key
            st = task.stages.get(stage_key)
            if st is None:
                st = _StageProgressState(
                    stage_id=stage_key,
                    start_ts=task.start_ts if stage_key == "" else now,
                    last_emit_ts=task.start_ts if stage_key == "" else now,
                    kind=norm_kind,
                )
                task.stages[stage_key] = st
            if st.closed:
                return

            cur_done = max(0, int(done))
            tot_val = int(total) if (total is not None and int(total) > 0) else None
            st.last_done = cur_done
            st.last_total = tot_val
            st.kind = norm_kind

            if norm_kind == "indeterminate" or tot_val is None:
                return

            elapsed_s = max(0.0, now - st.start_ts)
            if not st.emitted_any_prog and elapsed_s < self.first_delay_s:
                return
            if st.emitted_any_prog and (now - st.last_emit_ts) < self.min_interval_s:
                return

            stage_part = f" / {stage_key}" if stage_key else ""
            label_part = f"{task.name}{stage_part}" if task.name else (stage_key or raw_stage or "")

            if norm_kind == "bounded":
                if cur_done <= 0 or cur_done <= st.last_emit_done:
                    return
                st.emitted_any_prog = True
                st.last_emit_ts = now
                st.last_emit_done = cur_done
                task.last_activity_ts = now
                prefix = f"{tid} " if (tid and tid != "[1/1]") else ""
                line = (
                    f"  PROG   {prefix}{label_part}  "
                    f"iter={cur_done}/{tot_val} [{format_elapsed(elapsed_s)}]"
                )
            else:
                cur_clamped = min(cur_done, tot_val)
                pct = min(100.0, max(0.0, (cur_clamped * 100.0) / float(tot_val)))
                if st.last_emit_pct is None:
                    if pct < self.min_delta_pct:
                        return
                else:
                    if (pct - st.last_emit_pct) < self.min_delta_pct:
                        return

                st.emitted_any_prog = True
                st.last_emit_ts = now
                st.last_emit_pct = pct
                st.last_emit_done = cur_clamped
                task.last_activity_ts = now

                count_part = f" ({cur_clamped}/{tot_val})" if self.verbose else ""
                eta_part = ""
                if 0 < cur_clamped < tot_val and elapsed_s > 0.0:
                    rate = float(cur_clamped) / elapsed_s
                    if rate > 0.0:
                        eta_s = float(tot_val - cur_clamped) / rate
                        eta_part = f", ETA {format_elapsed(eta_s)}"
                prefix = f"{tid} " if (tid and tid != "[1/1]") else ""
                line = (
                    f"  PROG   {prefix}{label_part}  "
                    f"{pct:.1f}%{count_part} [{format_elapsed(elapsed_s)}{eta_part}]"
                )
        if line is not None:
            self._emit_line(line)

    def end_task(
        self,
        task_id: str,
        *,
        name: Optional[str] = None,
        status: str = "SUCCESS",
        elapsed_s: float = 0.0,
        error: Optional[str] = None,
    ) -> None:
        if self.mode not in ("plain", "off"):
            return
        tid = str(task_id)
        norm = normalize_task_status(status)
        tag_map = {
            "SUCCESS": "DONE",
            "FAILED": "FAILED",
            "CANCELLED": "CANCELLED",
            "SKIPPED": "SKIPPED",
        }
        tag = tag_map.get(norm, norm)
        thread_to_join: Optional[threading.Thread] = None
        with self._lock:
            task = self._tasks.get(tid)
            if task is not None:
                if task.closed:
                    return
                task.closed = True
                for st in task.stages.values():
                    st.closed = True
                tname = task.name
            else:
                tname = str(name or tid)
            if not any(not t.closed for t in self._tasks.values()):
                self._stop_evt.set()
                thread_to_join = self._monitor_thread
                self._monitor_thread = None
        err_part = f" error={error}" if error else ""
        prefix = f"{tid} " if (tid and tid != "[1/1]") else ""
        self._emit_line(
            f"  {tag:<6s} {prefix}{tname} [{format_elapsed(max(0.0, float(elapsed_s)))}]{err_part}"
        )
        if thread_to_join is not None and thread_to_join.is_alive() and thread_to_join is not threading.current_thread():
            thread_to_join.join(timeout=max(0.2, self._poll_interval_s * 2.0))

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            for task in self._tasks.values():
                task.closed = True
                for st in task.stages.values():
                    st.closed = True
            self._stop_evt.set()
            thread = self._monitor_thread
            self._monitor_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.5, self._poll_interval_s * 3.0))


class _InlineSpinner:
    """Lightweight single-line stderr/stdout TTY spinner cleared before printing rows."""

    def __init__(self, *, enabled: bool, color: bool, stream: Any = None) -> None:
        self._enabled = bool(enabled)
        self._color = bool(color)
        self._stream = stream
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._text = ""
        self._start_ts = 0.0
        self._stage_start_ts = 0.0
        self._last_len = 0
        self._prog_done: int = 0
        self._prog_total: int = 0
        self._prog_kind: str = "determinate"

    def _target_stream(self) -> Any:
        return self._stream if self._stream is not None else sys.stdout

    def start(self, text: str) -> None:
        if not self._enabled:
            return
        now = time.monotonic()
        with self._lock:
            self._text = str(text)
            self._start_ts = now
            self._stage_start_ts = now
            self._prog_done = 0
            self._prog_total = 0
            self._prog_kind = "determinate"
            self._stop_evt.clear()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def update(self, text: str) -> None:
        if not self._enabled:
            return
        now = time.monotonic()
        with self._lock:
            self._text = str(text)
            self._stage_start_ts = now
            self._prog_done = 0
            self._prog_total = 0
            self._prog_kind = "determinate"

    def set_progress(
        self,
        done: int,
        total: Optional[int],
        text: Optional[str] = None,
        kind: Optional[str] = None,
    ) -> None:
        """Low-overhead progress update (rendered on throttled 10Hz spinner tick)."""
        if not self._enabled:
            return
        new_done = max(0, int(done))
        new_total = max(0, int(total or 0))
        with self._lock:
            if text is not None:
                self._text = str(text)
            progress_reset = (
                (self._prog_total == 0 and new_total > 0)
                or (self._prog_total > 0 and new_total != self._prog_total)
                or (new_done < self._prog_done)
            )
            if progress_reset:
                self._stage_start_ts = time.monotonic()
            self._prog_done = new_done
            self._prog_total = new_total
            if kind is not None:
                self._prog_kind = str(kind)

    def is_running(self) -> bool:
        return bool(
            self._enabled
            and self._thread is not None
            and self._thread.is_alive()
            and not self._stop_evt.is_set()
        )

    def stop(self) -> None:
        if not self._enabled:
            return
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.3)
        self._thread = None
        self._clear_line()

    def clear_line(self) -> None:
        """Clear the active spinner line so external console output starts cleanly."""
        if not self._enabled:
            return
        self._clear_line()

    def write_above(self, line: str) -> None:
        """Clear the active spinner line and emit a static line atomically."""
        stream = self._target_stream()
        with self._lock:
            if self._enabled and self._last_len > 0:
                width = max(self._last_len, 1)
                self._last_len = 0
                try:
                    stream.write("\r" + (" " * width) + "\r")
                except Exception:
                    pass
            try:
                stream.write(str(line) + "\n")
                stream.flush()
            except Exception:
                pass

    def _clear_line(self) -> None:
        stream = self._target_stream()
        with self._lock:
            width = max(self._last_len, 1)
            self._last_len = 0
            try:
                stream.write("\r" + (" " * width) + "\r")
                stream.flush()
            except Exception:
                pass

    def _format_spinner_line(
        self,
        frame: str,
        cols: int,
        *,
        now_ts: Optional[float] = None,
    ) -> str:
        """Format a single-line TTY spinner string within `cols - 1` display cells.

        Preserves trailing percentage, elapsed time, and ETA by shrinking the
        progress bar and truncating the task description before ever clipping
        the right-hand timing/progress suffix.
        """
        now = time.monotonic() if now_ts is None else float(now_ts)
        elapsed_s = max(0.0, now - self._start_ts)
        stage_base = self._stage_start_ts if self._stage_start_ts > 0.0 else self._start_ts
        stage_elapsed_s = max(0.0, now - stage_base)
        elapsed = format_elapsed(elapsed_s)
        done = self._prog_done
        total = self._prog_total
        prog_kind = self._prog_kind
        max_w = max(1, int(cols) - 1)
        frame_w = display_width(frame)

        if total > 0:
            if prog_kind != "bounded" and 0 < done < total and stage_elapsed_s > 0.0:
                eta_s = float(total - done) / (float(done) / stage_elapsed_s)
                time_str = f"[{elapsed}/{format_elapsed(eta_s)}]"
            else:
                time_str = f"[{elapsed}]"
            pct = min(100.0, max(0.0, 100.0 * float(done) / float(total)))
            candidates: list[tuple[str, str, int]] = [
                ("  ", format_progress_bar(done, total, bar_width=16), 8),
                ("  ", format_progress_bar(done, total, bar_width=10), 8),
                (" ", format_progress_bar(done, total, bar_width=6), 6),
                (" ", f"{pct:.0f}% {done}/{total}", 4),
                (" ", f"{pct:.0f}%", 0),
            ]
            for gap_str, prog_str, min_text_w in candidates:
                suffix = f"{gap_str}{prog_str} {time_str}"
                suffix_w = display_width(suffix)
                avail = max_w - frame_w - 1 - suffix_w
                if avail >= min_text_w:
                    if avail > 0 and self._text:
                        text_part = truncate_display(self._text, avail)
                        return f"{frame} {text_part}{suffix}"
                    compact = f"{frame} {prog_str} {time_str}"
                    if display_width(compact) <= max_w:
                        return compact
            fallback = f"{frame} {pct:.0f}% {time_str}"
            return truncate_display(fallback, max_w)

        suffix = f" [{elapsed}]"
        avail = max_w - frame_w - 1 - display_width(suffix)
        if avail >= 1 and self._text:
            text_part = truncate_display(self._text, avail)
            return f"{frame} {text_part}{suffix}"
        return truncate_display(f"{frame}{suffix}", max_w)

    def _run(self) -> None:
        idx = 0
        while not self._stop_evt.is_set():
            stream = self._target_stream()
            with self._lock:
                frame = _SPINNER_FRAMES[idx % len(_SPINNER_FRAMES)]
                cols = max(20, shutil.get_terminal_size((100, 24)).columns)
                raw = self._format_spinner_line(frame, cols)
                raw_w = display_width(raw)
                pad = max(0, self._last_len - raw_w)
                self._last_len = raw_w
                rendered = f"{_ANSI_CYAN}{raw}{_ANSI_RESET}" if self._color else raw
                try:
                    stream.write("\r" + rendered + (" " * pad))
                    stream.flush()
                except Exception:
                    break
            idx += 1
            self._stop_evt.wait(0.1)


class _ConsoleLogGuard(logging.Filter):
    """Suppress noisy INFO/DEBUG console logs during active task execution.

    FileHandlers are untouched so `.log` retains full traceability. WARNING
    records are buffered into the reporter's deferred `Warnings` block so they
    never break the live TaskTable; ERROR/CRITICAL still print immediately.
    """

    def __init__(self, spinner: _InlineSpinner, on_warning: Any = None) -> None:
        super().__init__()
        self._spinner = spinner
        self._on_warning = on_warning

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno < logging.WARNING:
            return False
        if record.levelno < logging.ERROR and self._on_warning is not None:
            try:
                self._on_warning(record.getMessage())
            except Exception:
                pass
            return False
        self._spinner.clear_line()
        return True


_LEGACY_NOISE_PATTERNS: tuple[str, ...] = (
    "...Finished",
    "Results saved to",
    "avg CPU ~",
    "...pve",
    "...Found ",
    "Phenotypes to be analyzed:",
    "Genotype and phenotype loaded in",
    "Packed route resolved:",
    "No covariate input provided",
    "Loading BED genotype of trait-subset",
    "SparseLMM sparse GRM reused:",
)


class _StructuredFileLogGuard(logging.Filter):
    """Suppress redundant legacy status echoes in `.log` while preserving algorithm diagnostics."""

    def __init__(self, flag: threading.local) -> None:
        super().__init__()
        self._flag = flag

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        if bool(getattr(self._flag, "active", False)):
            return True
        if record.levelno < logging.INFO:
            return False
        msg = str(record.getMessage() or "").strip()
        if not msg:
            return False
        for pat in _LEGACY_NOISE_PATTERNS:
            if pat in msg:
                return False
        return True


class StageReporter:
    """Context manager for a single computational stage inside a task."""

    def __init__(
        self,
        task: "TaskReporter",
        name: str,
        *,
        metric_key: Optional[str] = None,
    ) -> None:
        self._task = task
        self.name = str(name)
        self._metric_key = metric_key
        self._metrics: dict[str, Any] = {}
        self._start_ts = 0.0
        self.elapsed_s = 0.0
        self._closed = False

    def metric(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            self._metrics[str(k)] = v

    def progress(
        self,
        done: int,
        total: Optional[int] = None,
        *,
        kind: str = "determinate",
    ) -> None:
        if self._closed:
            return
        self._task.progress(done, total, stage=self.name, kind=kind)

    def __enter__(self) -> "StageReporter":
        self._start_ts = time.monotonic()
        self._closed = False
        self._task._on_stage_start(self.name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self._closed = True
        self.elapsed_s = max(0.0, time.monotonic() - self._start_ts)
        if exc_type is not None:
            status = "CANCELLED" if issubclass(exc_type, KeyboardInterrupt) else "FAILED"
        else:
            status = "SUCCESS"
        rec = StageRecord(
            name=self.name,
            elapsed_s=self.elapsed_s,
            metrics=dict(self._metrics),
            status=status,
        )
        self._task._on_stage_end(rec, metric_key=self._metric_key)
        return False


class _PrepStageHost:
    """Minimal adapter allowing `StageReporter` to drive Preparation progress & heartbeat."""

    def __init__(self, run: "RunReporter", *, total: Optional[int] = None, kind: str = "indeterminate") -> None:
        self._run = run
        self._total = total
        self._kind = kind

    def _on_stage_start(self, stage_name: str) -> None:
        self._run._ensure_prep_header()
        clean_name = self._run._clean_stage_name(stage_name)
        if self._run.interactive and self._run._spinner._enabled:
            self._run._spinner.start(clean_name)
            if self._total is not None:
                self._run._spinner.set_progress(0, int(self._total), kind=self._kind)
        elif not self._run.interactive:
            with self._run._progress_mgr._lock:
                if "PREP" not in self._run._progress_mgr._tasks or self._run._progress_mgr._tasks["PREP"].closed:
                    now = time.monotonic()
                    self._run._progress_mgr._tasks["PREP"] = _TaskProgressState(
                        task_id="PREP",
                        name="",
                        start_ts=now,
                        last_activity_ts=now,
                    )
                    self._run._progress_mgr._ensure_monitor_started()
            self._run._progress_mgr.start_stage("PREP", stage_name)

    def progress(
        self,
        done: int,
        total: Optional[int] = None,
        *,
        stage: Optional[str] = None,
        kind: str = "determinate",
    ) -> None:
        t = total if total is not None else self._total
        if self._run.interactive and self._run._spinner._enabled:
            self._run._spinner.set_progress(int(done), int(t) if t is not None else None, kind=kind)
        elif not self._run.interactive:
            self._run._progress_mgr.update_progress(
                "PREP",
                int(done),
                int(t) if t is not None else None,
                stage=stage,
                kind=kind,
            )

    def _on_stage_end(self, rec: StageRecord, *, metric_key: Optional[str] = None) -> None:
        if self._run.interactive and self._run._spinner._enabled:
            self._run._spinner.stop()
        elif not self._run.interactive:
            self._run._progress_mgr.end_stage("PREP", rec.name, status=rec.status)
            with self._run._progress_mgr._lock:
                st = self._run._progress_mgr._tasks.get("PREP")
                if st is not None and st.active_stage is None:
                    st.closed = True


class TaskReporter:
    """Context manager for a single unit of work (file, trait, chromosome, etc.)."""

    def __init__(
        self,
        run: "RunReporter",
        *,
        name: str,
        index: int,
        total: int,
    ) -> None:
        self._run = run
        self.name = str(name)
        self.index = int(index)
        self.total = int(total)
        self._start_ts = 0.0
        self._record = TaskRecord(index=self.index, name=self.name)
        self._stage_elapsed: dict[str, float] = {}
        self._active_stage: Optional[str] = None
        self._closed = False

    @property
    def progress_mode(self) -> str:
        return str(self._run.progress_mode)

    def stage(self, name: str, *, metric_key: Optional[str] = None) -> StageReporter:
        return StageReporter(self, name, metric_key=metric_key)

    def begin_stage(self, name: str) -> None:
        """Update live progress indicator to reflect entry into a sub-stage."""
        if self._closed:
            return
        self._on_stage_start(str(name))

    def record_stage(
        self,
        name: str,
        elapsed_s: float,
        *,
        status: str = "SUCCESS",
        metrics: Optional[dict[str, Any]] = None,
        metric_key: Optional[str] = None,
    ) -> None:
        """Record a completed/skipped/failed sub-stage for callback-driven pipelines."""
        rec = StageRecord(
            name=str(name),
            elapsed_s=float(max(0.0, elapsed_s)),
            metrics=dict(metrics or {}),
            status=normalize_task_status(status),
        )
        self._on_stage_end(rec, metric_key=metric_key)

    def progress(
        self,
        done: int,
        total: Optional[int] = None,
        *,
        stage: Optional[str] = None,
        kind: str = "determinate",
    ) -> None:
        if self._closed:
            return
        eff_stage = stage if stage is not None else self._active_stage
        self._run._on_task_progress(self, done, total, stage=eff_stage, kind=kind)

    def diagnostic(self, key: str, value: Any) -> None:
        if value is not None:
            self._record.diagnostics.append((str(key), value))

    def diagnostic_section(self, title: str, fields: Sequence[tuple[str, Any]]) -> None:
        clean_fields = tuple(
            (str(k).strip(), v) for k, v in (fields or []) if v is not None and str(v).strip() != ""
        )
        if clean_fields:
            self._record.diagnostic_sections.append(DiagnosticSection(title=str(title).strip(), fields=clean_fields))

    def artifact(self, path: str | os.PathLike[str], kind: str) -> None:
        if path is None or str(os.fspath(path)).strip() == "":
            return
        p_str = str(os.fspath(path))
        self._record.artifacts.append((str(kind), p_str))
        self._run.artifacts.add(p_str, kind, task=self.name)

    def result(self, **metrics: Any) -> None:
        for k, v in metrics.items():
            self._record.metrics[str(k)] = v

    def emit_subrow(self, **metrics: Any) -> None:
        """Emit a live intermediate TaskTable row (e.g. per-CV fold) while keeping task active."""
        row = dict(metrics)
        self._record.subrows.append(row)
        self._run._emit_subrow(self, row)

    def _tag(self) -> str:
        return f"[{int(self.index)}/{max(1, int(self.total))}]"

    def _display_tag(self) -> str:
        tot = max(1, int(self.total))
        if tot <= 1:
            return ""
        return f"[{int(self.index)}/{tot}]"

    def _on_stage_start(self, stage_name: str) -> None:
        if self._closed:
            return
        self._active_stage = str(stage_name)
        self._run._on_stage_start(self, self._active_stage)

    def _on_stage_end(self, rec: StageRecord, *, metric_key: Optional[str]) -> None:
        self._record.stages.append(rec)
        key = metric_key or f"{rec.name.strip().lower().replace(' ', '_')}_s"
        self._stage_elapsed[key] = rec.elapsed_s
        if self._active_stage == rec.name:
            self._active_stage = None
        self._run._on_stage_end(self, rec)

    def __enter__(self) -> "TaskReporter":
        self._start_ts = time.monotonic()
        self._closed = False
        self._run._on_task_start(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self._closed = True
        wall_elapsed = max(0.0, time.monotonic() - self._start_ts)
        explicit_t = self._record.metrics.get("time_s")
        if isinstance(explicit_t, (int, float)) and (explicit_t == explicit_t) and float(explicit_t) >= 0.0:
            self._record.elapsed_s = float(explicit_t)
        else:
            self._record.elapsed_s = wall_elapsed
        for k, v in self._stage_elapsed.items():
            self._record.metrics.setdefault(k, v)
        self._record.metrics.setdefault("elapsed", self._record.elapsed_s)
        if exc_type is not None:
            if issubclass(exc_type, KeyboardInterrupt):
                self._record.status = "CANCELLED"
                self._record.error = "Interrupted by user (Ctrl+C)"
            else:
                self._record.status = "FAILED"
                self._record.error = str(exc_val) if exc_val is not None else exc_type.__name__
            self._record.metrics["status"] = self._record.status
        else:
            self._record.status = normalize_task_status(self._record.metrics.get("status", "SUCCESS"))
            self._record.metrics["status"] = self._record.status
        self._run._on_task_end(self._record, task_id=self._tag())
        return False


_ACTIVE_RUN_REPORTERS_LOCK = threading.Lock()
_ACTIVE_RUN_REPORTERS: list[weakref.ref["RunReporter"]] = []

_WARNINGS_HOOK_LOCK = threading.RLock()
_WARNINGS_HOOK_DEPTH: int = 0
_WARNINGS_ORIG_SHOWWARNING: Any = None


def _janusx_shared_showwarning(
    message: Any,
    category: Any,
    filename: str,
    lineno: int,
    file: Any = None,
    line: Optional[str] = None,
) -> None:
    if file is None:
        rep = get_any_active_run_reporter()
        if rep is not None and not rep._finished:
            cat_name = getattr(category, "__name__", "") if category is not None else ""
            msg_text = str(message or "").strip()
            if msg_text:
                formatted = (
                    f"{cat_name}: {msg_text}"
                    if (cat_name and cat_name != "UserWarning")
                    else msg_text
                )
                rep.warn(formatted)
                return
    orig = _WARNINGS_ORIG_SHOWWARNING
    if callable(orig):
        try:
            orig(message, category, filename, lineno, file=file, line=line)
        except Exception:
            pass


def has_active_run_reporter() -> bool:
    """Return True if any unfinished RunReporter is active (prep or task phase)."""
    with _ACTIVE_RUN_REPORTERS_LOCK:
        for ref in _ACTIVE_RUN_REPORTERS:
            rep = ref()
            if rep is not None and not rep._finished:
                return True
        return False


def get_active_run_reporter() -> Optional["RunReporter"]:
    """Return the innermost RunReporter currently active in task-execution phase."""
    with _ACTIVE_RUN_REPORTERS_LOCK:
        alive: list[weakref.ref[RunReporter]] = []
        found: Optional[RunReporter] = None
        for ref in _ACTIVE_RUN_REPORTERS:
            rep = ref()
            if rep is not None and not rep._finished:
                alive.append(ref)
                if rep._task_phase_active or rep._table_header_printed:
                    found = rep
        _ACTIVE_RUN_REPORTERS[:] = alive
        return found


def get_any_active_run_reporter() -> Optional["RunReporter"]:
    """Return the innermost unfinished RunReporter (prep or task phase)."""
    with _ACTIVE_RUN_REPORTERS_LOCK:
        alive: list[weakref.ref[RunReporter]] = []
        found: Optional[RunReporter] = None
        for ref in _ACTIVE_RUN_REPORTERS:
            rep = ref()
            if rep is not None and not rep._finished:
                alive.append(ref)
                found = rep
        _ACTIVE_RUN_REPORTERS[:] = alive
        return found


def emit_warning_or_stderr(message: Any, *, stderr_prefix: str = "Warning: ") -> bool:
    """Route a runtime warning into the active RunReporter, or fall back to stderr.

    Returns True when captured by an active RunReporter, False when written to stderr.
    """
    text = str(message or "").strip()
    if not text:
        return False
    rep = get_any_active_run_reporter()
    if rep is not None:
        rep.warn(text)
        return True
    prefix = str(stderr_prefix or "")
    if prefix and text.lower().startswith(prefix.strip().lower()):
        out = f"{text}\n"
    else:
        out = f"{prefix}{text}\n"
    try:
        sys.stderr.write(out)
        sys.stderr.flush()
    except Exception:
        pass
    return False


class RunReporter:
    """Unified console + log lifecycle reporter for a JanusX CLI run."""

    def __init__(
        self,
        *,
        module: str,
        logger: logging.Logger,
        columns: Sequence[Column],
        total_tasks: int = 1,
        output_dir: Optional[str] = None,
        output_prefix: Optional[str] = None,
        log_path: Optional[str] = None,
        table_title: Optional[str] = None,
        table_subtitle: Optional[str] = None,
        task_unit: str = "tasks",
        show_total_row: bool = False,
        show_artifacts_in_results: bool = True,
        show_row_numbers: bool = False,
        suppress_legacy_file_info: bool = False,
        interactive: Optional[bool] = None,
        progress_mode: Optional[str] = None,
        console_stream: Any = None,
        progress_first_delay_s: float = 3.0,
        progress_min_interval_s: float = 3.0,
        progress_min_delta_pct: float = 10.0,
        progress_max_silence_s: float = 30.0,
        progress_poll_interval_s: Optional[float] = None,
        verbose: bool = False,
        log_logger: Optional[logging.Logger] = None,
        run_start_ts: Optional[float] = None,
        started_at: Optional[datetime] = None,
    ) -> None:
        self.module = canonical_module_name(module)
        self.logger = logger
        self.log_logger = log_logger if log_logger is not None else logger
        raw_cols = list(columns)
        self.show_row_numbers = bool(show_row_numbers)
        if self.show_row_numbers and raw_cols and not any(c.key == "_row_num" for c in raw_cols):
            raw_cols.insert(0, Column("_row_num", "#", align="left", fmt="str", min_width=2))
        self.columns = raw_cols
        self.total_tasks = max(0, int(total_tasks))
        self.output_spec = resolve_output_spec(output_dir=output_dir, output_prefix=output_prefix)
        self.output_dir = self.output_spec.directory
        self.output_prefix = self.output_spec.prefix
        from .log import get_log_path as _get_log_path
        _resolved_log_path = _get_log_path(logger) if logger is not None else ""
        self.log_path = _resolved_log_path or log_path
        if self.logger is not None:
            setattr(self.logger, "_janusx_cancelled_reported", False)
            setattr(self.logger, "_janusx_finished_reported", False)
            setattr(self.logger, "_janusx_verbose_reported", bool(verbose))
        self.table_title = table_title or f"{self.module} tasks"
        self.table_subtitle = table_subtitle
        self.task_unit = str(task_unit or "tasks")
        self.show_total_row = bool(show_total_row)
        self.show_artifacts_in_results = bool(show_artifacts_in_results)
        self.suppress_legacy_file_info = bool(suppress_legacy_file_info)
        self.verbose = bool(verbose)
        self._console_stream = console_stream
        self.progress_mode = resolve_progress_mode(
            progress_mode,
            stream=self._console_stream,
            interactive=interactive,
        )
        self.interactive = (self.progress_mode == "live")
        self.use_color = colors_enabled(self._target_console_stream())
        self.artifacts = ArtifactRegistry()
        self.tasks: list[TaskRecord] = []

        self._reporter_init_ts = time.monotonic()
        self._start_ts = self._reporter_init_ts if run_start_ts is None else float(run_start_ts)
        self._prep_start_ts: Optional[float] = None
        self._task_start_ts: Optional[float] = None
        self._finish_start_ts: Optional[float] = None
        self._started_at = (
            started_at.astimezone()
            if started_at is not None
            else datetime.now().astimezone()
        )
        self._prep_started = False
        self._task_phase_active = False
        self._table_header_printed = False
        self._log_exec_header_written = False
        self._pending_task_log_header = False
        self._finished = False
        self._live_task_context: str = ""
        self._current_task_id: Optional[str] = None
        self._current_task_name: str = ""
        self._current_stage_name: Optional[str] = None
        self._pending_diagnostics: list[tuple[str, Any]] = []
        self._pending_diagnostic_sections: list[DiagnosticSection] = []
        self._warnings: list[str] = []
        self._warnings_seen: set[str] = set()
        self._tasks_lock = threading.RLock()
        self._column_hints: dict[str, list[Any]] = {}
        self._console_sep: str = "  "
        self._spinner = _InlineSpinner(
            enabled=self.interactive,
            color=self.use_color,
            stream=self._console_stream,
        )
        _self_ref = weakref.ref(self)

        def _emit_progress_line(line: str) -> None:
            rep = _self_ref()
            if rep is not None:
                rep._write_console(line)

        self._progress_mgr = ProgressManager(
            mode=self.progress_mode,
            emit_fn=_emit_progress_line,
            verbose=self.verbose,
            first_delay_s=progress_first_delay_s,
            min_interval_s=progress_min_interval_s,
            min_delta_pct=progress_min_delta_pct,
            max_silence_s=progress_max_silence_s,
            poll_interval_s=progress_poll_interval_s,
        )
        self._console_columns, self._console_widths = self._resolve_console_layout()
        self._console_guard = _ConsoleLogGuard(self._spinner, on_warning=self._record_console_warning)
        self._guarded_handlers: list[logging.Handler] = []
        self._structured_log_flag = threading.local()
        self._file_guard = _StructuredFileLogGuard(self._structured_log_flag)
        self._guarded_file_handlers: list[logging.Handler] = []
        self._native_capture_enabled = False
        self._native_notice_scope_id: Optional[int] = None
        self._warnings_hook_attached = False

    def _write_log(self, text: str, *, level: int = logging.INFO) -> None:
        """Write plain-text lines exclusively to file log handlers (no stdout echo)."""
        prev = getattr(self._structured_log_flag, "active", False)
        self._structured_log_flag.active = True
        try:
            _emit_to_file_handlers(self.log_logger, level, text)
        finally:
            self._structured_log_flag.active = prev

    def log_info(self, message: str) -> None:
        """Write a structured INFO note to the log file only (no console echo)."""
        text = str(message or "").strip()
        if text:
            self._write_log(f"  INFO  {text}")

    @staticmethod
    def _normalize_warning_text(message: Any) -> str:
        text = str(message or "").strip()
        if not text:
            return ""
        if text.startswith("! "):
            text = text[2:].strip()
        if text.lower().startswith("warning:"):
            text = text[len("warning:"):].strip()
        return text

    def _record_console_warning(self, message: Any) -> None:
        text = self._normalize_warning_text(message)
        if not text:
            return
        with self._tasks_lock:
            if text not in self._warnings_seen:
                self._warnings_seen.add(text)
                self._warnings.append(text)

    def warn(self, message: str) -> None:
        """Record a deferred warning for the end-of-run Warnings block and write to log."""
        text = self._normalize_warning_text(message)
        if not text:
            return
        self._record_console_warning(text)
        self._write_log(f"  WARN  {text}", level=logging.WARNING)

    def _enable_native_warning_capture(self) -> None:
        if self._native_capture_enabled:
            return
        try:
            from janusx import janusx as _jx_core  # type: ignore[attr-defined]

            begin_scope = getattr(_jx_core, "begin_native_warning_capture_scope", None)
            if callable(begin_scope):
                self._native_notice_scope_id = int(begin_scope())
                self._native_capture_enabled = True
                return
            fn = getattr(_jx_core, "set_native_warning_capture", None)
            if callable(fn):
                fn(True)
                self._native_capture_enabled = True
        except Exception:
            pass

    def _dispatch_native_notices(self, items: Iterable[Any]) -> int:
        drained = 0
        for item in items:
            try:
                level, msg = item
            except Exception:
                level, msg = "warning", item
            text = str(msg or "").strip()
            if not text:
                continue
            drained += 1
            if str(level or "").strip().lower() == "info":
                self.log_info(text)
            else:
                self.warn(text)
        return drained

    def _disable_native_warning_capture(self) -> None:
        if not self._native_capture_enabled:
            return
        self._native_capture_enabled = False
        scope_id = self._native_notice_scope_id
        self._native_notice_scope_id = None
        try:
            from janusx import janusx as _jx_core  # type: ignore[attr-defined]

            if scope_id is not None:
                end_scope = getattr(_jx_core, "end_native_warning_capture_scope", None)
                if callable(end_scope):
                    end_scope(scope_id)
                    return
            fn = getattr(_jx_core, "set_native_warning_capture", None)
            if callable(fn):
                fn(False)
        except Exception:
            pass

    def _drain_and_disable_native_warning_capture(self) -> int:
        """Atomically close native capture and drain any remaining buffered notices."""
        if not self._native_capture_enabled:
            return self.drain_native_warnings()
        self._native_capture_enabled = False
        scope_id = self._native_notice_scope_id
        self._native_notice_scope_id = None
        try:
            from janusx import janusx as _jx_core  # type: ignore[attr-defined]

            if scope_id is not None:
                end_scope = getattr(_jx_core, "end_native_warning_capture_scope", None)
                if callable(end_scope):
                    items = end_scope(scope_id) or ()
                    return self._dispatch_native_notices(items)
            atomic_fn = getattr(_jx_core, "end_native_warning_capture_and_drain", None)
            if callable(atomic_fn):
                items = atomic_fn() or ()
                return self._dispatch_native_notices(items)
            drain_fn = getattr(_jx_core, "drain_native_warnings", None)
            items = drain_fn() or () if callable(drain_fn) else ()
            set_fn = getattr(_jx_core, "set_native_warning_capture", None)
            if callable(set_fn):
                set_fn(False)
            return self._dispatch_native_notices(items)
        except Exception:
            return 0

    def drain_native_warnings(self) -> int:
        """Drain buffered Rust/C++ native notices into deferred Warnings or .log."""
        try:
            from janusx import janusx as _jx_core  # type: ignore[attr-defined]

            if self._native_notice_scope_id is not None:
                scope_drain = getattr(_jx_core, "drain_native_warnings_for_scope", None)
                if callable(scope_drain):
                    items = scope_drain(self._native_notice_scope_id) or ()
                    return self._dispatch_native_notices(items)
            fn = getattr(_jx_core, "drain_native_warnings", None)
            if not callable(fn):
                return 0
            items = fn() or ()
        except Exception:
            return 0
        return self._dispatch_native_notices(items)

    def _attach_warnings_hook(self) -> None:
        global _WARNINGS_HOOK_DEPTH, _WARNINGS_ORIG_SHOWWARNING
        with _WARNINGS_HOOK_LOCK:
            if self._warnings_hook_attached:
                return
            self._warnings_hook_attached = True
            if _WARNINGS_HOOK_DEPTH == 0:
                _WARNINGS_ORIG_SHOWWARNING = warnings.showwarning
                warnings.showwarning = _janusx_shared_showwarning  # type: ignore[assignment]
            _WARNINGS_HOOK_DEPTH += 1

    def _detach_warnings_hook(self) -> None:
        global _WARNINGS_HOOK_DEPTH, _WARNINGS_ORIG_SHOWWARNING
        with _WARNINGS_HOOK_LOCK:
            if not self._warnings_hook_attached:
                return
            self._warnings_hook_attached = False
            _WARNINGS_HOOK_DEPTH = max(0, _WARNINGS_HOOK_DEPTH - 1)
            if _WARNINGS_HOOK_DEPTH == 0 and _WARNINGS_ORIG_SHOWWARNING is not None:
                try:
                    warnings.showwarning = _WARNINGS_ORIG_SHOWWARNING
                except Exception:
                    pass
                _WARNINGS_ORIG_SHOWWARNING = None

    def _target_console_stream(self) -> Any:
        if self._console_stream is not None:
            return self._console_stream
        if str(os.environ.get("JANUSX_CONSOLE_STREAM", "")).strip().lower() == "stderr":
            return sys.stderr
        return sys.stdout

    def _write_console(self, text: str) -> None:
        stream = self._target_console_stream()
        try:
            stream.write(text + "\n")
            stream.flush()
        except Exception:
            pass

    def set_column_hints(self, hints: dict[str, Sequence[Any]]) -> None:
        """Provide known column values before begin_tasks() for compact adaptive widths."""
        if self._table_header_printed:
            return
        for k, vals in (hints or {}).items():
            self._column_hints[str(k)] = list(vals)
        self._console_columns, self._console_widths = self._resolve_console_layout()

    @staticmethod
    def _is_numeric_column(col: Column) -> bool:
        fmt = str(col.fmt or "").strip()
        if fmt in {"int", "gib", "status"}:
            return True
        return fmt.startswith(".") and fmt.endswith("f")

    @staticmethod
    def _numeric_fmt_floor(col: Column) -> int:
        fmt = str(col.fmt or "").strip()
        if fmt == "gib":
            return 6
        if fmt.startswith(".") and fmt.endswith("f"):
            try:
                prec = int(fmt[1:-1])
                return max(4, prec + 3)
            except ValueError:
                return 0
        return 0

    def _console_rule_width(self, min_w: int = 56, table_w: int = 0) -> int:
        if not self.interactive:
            return max(min_w, table_w)
        term_cols = max(20, shutil.get_terminal_size((110, 24)).columns)
        return min(term_cols, max(min(min_w, term_cols), table_w))

    def _resolve_console_layout(self) -> tuple[list[Column], list[int]]:
        term_cols = max(20, shutil.get_terminal_size((110, 24)).columns)

        def _widths_for(cols: list[Column]) -> list[int]:
            out: list[int] = []
            for c in cols:
                hdr_w = display_width(c.display_header)
                hint_vals = self._column_hints.get(c.key)
                if hint_vals:
                    hint_w = max(
                        (
                            display_width(_format_cell(v, c.fmt, missing=c.missing))
                            for v in hint_vals
                        ),
                        default=0,
                    )
                    if c.fmt == "int":
                        # Numeric cells are never truncated, so actual hinted int widths
                        # avoid reserving excess padding on narrow terminals.
                        w = max(hdr_w, hint_w)
                    else:
                        floor_w = max(c.min_width, hdr_w, self._numeric_fmt_floor(c))
                        w = max(floor_w, hint_w)
                else:
                    w = max(c.min_width, hdr_w, self._numeric_fmt_floor(c))
                if c.max_width is not None:
                    w = min(w, c.max_width)
                out.append(w)
            return out

        def _total_width(ws: list[int], gap: int) -> int:
            return sum(ws) + gap * max(0, len(ws) - 1)

        def _compact_priority(idx: int, col: Column, cols: list[Column]) -> int:
            if idx == 0 or (idx == 1 and cols[0].key == "_row_num"):
                return 100
            if col.key in {"time_s", "elapsed", "status"}:
                return 80
            if col.key in {"model", "fold"}:
                return 70
            if col.key in {"rss_bytes", "mem_gib"}:
                return 30
            if col.key in {"snps", "n_snp", "sites", "nnz", "pcs"}:
                return 55
            if col.fmt == "int":
                return 40
            if self._is_numeric_column(col):
                return 65
            return 45

        def _text_shrink_floor(col: Column) -> int:
            if col.key == "model":
                return max(6, min(col.min_width, 6))
            if col.key == "fold":
                return 5
            return min(6, max(4, display_width(col.display_header)))

        base_cols = [
            c for c in self.columns if (not c.log_only) and (self.verbose or not c.verbose_only)
        ]
        chosen = list(base_cols)
        widths = _widths_for(chosen)
        gap = 2
        if _total_width(widths, gap) > term_cols:
            gap = 1

        if _total_width(widths, gap) > term_cols:
            # 1. Compress text columns first so core statistical/count columns stay visible,
            #    while protecting Model (>=6) and Fold (>=5) from unreadable truncation.
            while _total_width(widths, gap) > term_cols:
                shrinkable = [
                    i
                    for i, c in enumerate(chosen)
                    if c.fmt == "str"
                    and c.key != "_row_num"
                    and widths[i] > _text_shrink_floor(c)
                ]
                if not shrinkable:
                    break
                widest = max(shrinkable, key=lambda i: widths[i])
                widths[widest] -= 1

            # 2. Drop optional=True columns one by one (lowest priority / rightmost first),
            #    stopping as soon as the table fits within term_cols.
            while len(chosen) > 2 and _total_width(widths, gap) > term_cols:
                opt_indices = [
                    (i, _compact_priority(i, c, chosen))
                    for i, c in enumerate(chosen)
                    if c.optional and _compact_priority(i, c, chosen) < 100
                ]
                if not opt_indices:
                    break
                min_prio = min(p for _, p in opt_indices)
                drop_idx = max(i for i, p in opt_indices if p == min_prio)
                chosen.pop(drop_idx)
                widths.pop(drop_idx)

            # 3. If still overflowing, drop lowest-priority interior columns one by one.
            while len(chosen) > 2 and _total_width(widths, gap) > term_cols:
                droppable = [
                    (i, _compact_priority(i, c, chosen))
                    for i, c in enumerate(chosen)
                    if _compact_priority(i, c, chosen) < 100
                ]
                if not droppable:
                    break
                min_prio = min(p for _, p in droppable)
                drop_idx = max(i for i, p in droppable if p == min_prio)
                chosen.pop(drop_idx)
                widths.pop(drop_idx)

        # Dynamically expand text columns when spare terminal width is available.
        spare = term_cols - _total_width(widths, gap)
        if spare > 0:
            expandable = [
                (i, c.max_width if c.max_width is not None else max(widths[i], 28))
                for i, c in enumerate(chosen)
                if c.fmt == "str" and c.key != "_row_num"
            ]
            while spare > 0:
                grew = False
                for i, cap in expandable:
                    if widths[i] < cap and spare > 0:
                        widths[i] += 1
                        spare -= 1
                        grew = True
                if not grew:
                    break

        self._console_sep = " " * gap
        return chosen, widths

    def _format_header_row(
        self,
        cols: list[Column],
        widths: list[int],
        *,
        sep: Optional[str] = None,
        truncate: bool = True,
    ) -> str:
        use_sep = self._console_sep if sep is None else sep
        parts: list[str] = []
        last_idx = len(cols) - 1
        for idx, (col, width) in enumerate(zip(cols, widths)):
            if truncate:
                eff_limit = width if idx != last_idx else col.max_width
                raw = truncate_display(col.display_header, eff_limit)
            else:
                raw = col.display_header
            parts.append(raw if idx == last_idx else ljust_display(raw, width))
        return use_sep.join(parts)

    @staticmethod
    def _compact_fold_label(cell_str: str, limit: Optional[int]) -> str:
        """Abbreviate `Fold N` -> `FN` on narrow terminals while preserving `Final`."""
        if limit is None or display_width(cell_str) <= limit:
            return cell_str
        m = re.match(r"^[Ff]old\s+(\d+)(.*)$", cell_str.strip())
        if m:
            compact = f"F{m.group(1)}{m.group(2)}"
            if display_width(compact) <= limit:
                return compact
            return truncate_display(compact, limit)
        return truncate_display(cell_str, limit)

    def _format_row(
        self,
        values: dict[str, Any],
        cols: list[Column],
        widths: list[int],
        *,
        colorize: bool = False,
        sep: Optional[str] = None,
        truncate: bool = True,
    ) -> str:
        use_sep = self._console_sep if sep is None else sep
        parts: list[str] = []
        last_idx = len(cols) - 1
        for idx, (col, width) in enumerate(zip(cols, widths)):
            cell_str = _format_cell(values.get(col.key), col.fmt, missing=col.missing)
            if truncate and not self._is_numeric_column(col):
                eff_limit = width if idx != last_idx else col.max_width
                if col.max_width is not None and (eff_limit is None or col.max_width < eff_limit):
                    eff_limit = col.max_width
                if col.key == "fold":
                    raw = self._compact_fold_label(cell_str, eff_limit)
                else:
                    raw = truncate_display(cell_str, eff_limit)
            else:
                raw = cell_str
            padded = raw if idx == last_idx else ljust_display(raw, width)
            if colorize and col.fmt == "status":
                if raw in {"OK", "SUCCESS"}:
                    padded = f"{_ANSI_GREEN}{padded}{_ANSI_RESET}"
                elif raw in {"FAIL", "FAILED", "PARTIAL_FAILURE"} or raw.endswith("ERR"):
                    padded = f"{_ANSI_RED}{padded}{_ANSI_RESET}"
                elif raw in {"SKIP", "SKIPPED", "CANCEL", "CANCELLED"}:
                    padded = f"{_ANSI_YELLOW}{padded}{_ANSI_RESET}"
            parts.append(padded)
        return use_sep.join(parts)

    def begin_preparation(self) -> None:
        """Explicitly open the Preparation section before initialization begins."""
        self._ensure_prep_header()

    def begin_tasks(self) -> None:
        """Explicitly print the TaskTable header immediately after Preparation."""
        self._ensure_table_header()

    def set_table_subtitle(self, subtitle: Optional[str]) -> None:
        """Set or update the TaskTable header parenthetical subtitle before rendering."""
        self.table_subtitle = subtitle

    def _ensure_prep_header(self) -> None:
        if self._prep_started:
            return
        self._prep_started = True
        if self._prep_start_ts is None:
            self._prep_start_ts = time.monotonic()
        self._attach_file_guard()
        self._register_active()
        self._enable_native_warning_capture()
        self._attach_warnings_hook()
        self._write_log("\n[ Preparation ]")
        title = f"{_ANSI_BOLD}Preparation{_ANSI_RESET}" if self.use_color else "Preparation"
        self._write_console(f"\n{title}")
        self._write_console(("─" * self._console_rule_width(56)) if self.interactive else ("-" * 56))

    @staticmethod
    def _abbreviate_prep_message(message: str, max_w: int) -> str:
        """Fit a console Preparation line within `max_w` cells via path/filename abbreviation."""
        msg = str(message)
        if max_w <= 0 or display_width(msg) <= max_w:
            return msg

        def _short_token(token: str, target_len: int) -> str:
            if display_width(token) <= target_len:
                return token
            if "/" in token or "\\" in token:
                sep = "/" if "/" in token else "\\"
                base = token.rsplit(sep, 1)[-1]
                cand = f"…{sep}{base}"
                if display_width(cand) <= target_len:
                    return cand
                token = cand
            if target_len <= 4:
                return truncate_display(token, target_len)
            keep_tail = max(4, min(10, target_len // 2))
            keep_head = max(2, target_len - keep_tail - 1)
            if len(token) > keep_head + keep_tail + 1:
                return token[:keep_head] + "…" + token[-keep_tail:]
            return truncate_display(token, target_len)

        # Step 1: Shorten path-like or filename tokens (e.g. `/dir/sub/file.tsv` or `long_name.tsv`).
        def _repl_path(match: re.Match[str]) -> str:
            tok = match.group(0)
            if "/" in tok or "\\" in tok:
                sep = "/" if "/" in tok else "\\"
                return f"…{sep}{tok.rsplit(sep, 1)[-1]}"
            return tok

        msg = re.sub(r"(?:~|\.{1,2}|[A-Za-z]:)?(?:[/\\][^/\s()\[\],;]+){2,}", _repl_path, msg)
        if display_width(msg) <= max_w:
            return msg

        # Step 2: Middle-elide long filename-like tokens (with an extension) before final truncation.
        excess = display_width(msg) - max_w
        if excess > 0:
            def _repl_filename(match: re.Match[str]) -> str:
                nonlocal excess
                tok = match.group(0)
                if excess <= 0 or display_width(tok) <= 14:
                    return tok
                new_len = max(12, display_width(tok) - excess)
                shortened = _short_token(tok, new_len)
                excess -= max(0, display_width(tok) - display_width(shortened))
                return shortened

            msg = re.sub(r"[^\s()\[\],;]+\.[A-Za-z0-9_]{1,8}", _repl_filename, msg)
        if display_width(msg) <= max_w:
            return msg
        return truncate_display(msg, max_w)

    def prep(
        self,
        message: str,
        *,
        detail: Optional[str] = None,
        log_message: Optional[str] = None,
    ) -> None:
        """Emit a one-time preparation completion item to console and log."""
        self._ensure_prep_header()
        if self.interactive:
            if self._spinner.is_running():
                self._spinner.stop()
            term_cols = max(20, shutil.get_terminal_size((110, 24)).columns)
            disp_msg = self._abbreviate_prep_message(message, max(10, term_cols - 2))
            mark = f"{_ANSI_GREEN}✔{_ANSI_RESET}" if self.use_color else "✔"
            self._write_console(f"{mark} {disp_msg}")
        else:
            self._write_console(f"  INFO  {message}")
        self._write_log(f"  INFO  {log_message if log_message else message}")
        if detail:
            self._write_log(f"        {detail}")

    def prep_info(self, message: str, *, detail: Optional[str] = None) -> None:
        """Emit a one-time preparation info note (detail goes to log only)."""
        self._ensure_prep_header()
        if self.interactive:
            if self._spinner.is_running():
                self._spinner.stop()
            term_cols = max(20, shutil.get_terminal_size((110, 24)).columns)
            disp_msg = self._abbreviate_prep_message(message, max(10, term_cols - 2))
            mark = f"{_ANSI_CYAN}ℹ{_ANSI_RESET}" if self.use_color else "ℹ"
            self._write_console(f"{mark} {disp_msg}")
        else:
            self._write_console(f"  INFO  {message}")
        self._write_log(f"  INFO  {message}")
        if detail:
            self._write_log(f"        {detail}")

    def prep_stage(
        self,
        name: str,
        *,
        kind: str = "indeterminate",
        total: Optional[int] = None,
    ) -> StageReporter:
        """Return a `StageReporter` for a long-running Preparation step (supports progress & heartbeat)."""
        host = _PrepStageHost(self, total=total, kind=kind)
        return StageReporter(host, name)  # type: ignore[arg-type]

    def _register_active(self) -> None:
        with _ACTIVE_RUN_REPORTERS_LOCK:
            alive: list[weakref.ref[RunReporter]] = []
            present = False
            for ref in _ACTIVE_RUN_REPORTERS:
                rep = ref()
                if rep is None or rep._finished:
                    continue
                if rep is self:
                    present = True
                alive.append(ref)
            if not present:
                alive.append(weakref.ref(self))
            _ACTIVE_RUN_REPORTERS[:] = alive

    def _unregister_active(self) -> None:
        with _ACTIVE_RUN_REPORTERS_LOCK:
            _ACTIVE_RUN_REPORTERS[:] = [
                ref
                for ref in _ACTIVE_RUN_REPORTERS
                if (rep := ref()) is not None and rep is not self and not rep._finished
            ]

    def set_live_task_context(self, label: str) -> None:
        """Set the current task label (e.g. trait name) for routed progress bars."""
        self._live_task_context = str(label or "").strip()

    def clear_live_task_context(self) -> None:
        self._live_task_context = ""

    def _format_live_label(self, stage: Optional[str] = None, *, trait: Optional[str] = None) -> str:
        stage_clean = str(stage or "").strip()
        while stage_clean.endswith("."):
            stage_clean = stage_clean[:-1].rstrip()
        trait_str = str(trait or "").strip()
        task_name = str(self._current_task_name or "").strip()
        if task_name and (not trait_str or task_name == trait_str or task_name.startswith(f"{trait_str} / ")):
            ctx = task_name
        else:
            ctx = trait_str or self._live_task_context
        parts: list[str] = []
        if self.total_tasks > 1:
            next_idx = min(len(self.tasks) + 1, self.total_tasks)
            tot = max(self.total_tasks, next_idx)
            parts.append(f"[{next_idx}/{tot}]")
        body_parts: list[str] = []
        if ctx and (not stage_clean or not stage_clean.startswith(ctx)):
            body_parts.append(ctx)
        omit_stage = False
        if stage_clean and ctx:
            if _is_redundant_stage_name(ctx, stage_clean):
                omit_stage = True
            elif " / " in ctx and stage_clean.lower() == "scan":
                omit_stage = True
        if stage_clean and not omit_stage:
            body_parts.append(stage_clean)
        body = " / ".join(body_parts)
        if parts and body:
            return f"{parts[0]} {body}"
        return parts[0] if parts else body

    def _active_routed_task_id(self, *, trait: Optional[str] = None) -> Optional[str]:
        if self._current_task_id is not None:
            return self._current_task_id
        # Fallback when a stage is routed without begin_task_log / task().
        if self.total_tasks > 0:
            next_idx = min(len(self.tasks) + 1, self.total_tasks)
            tot = max(self.total_tasks, next_idx)
            return f"[{next_idx}/{tot}]"
        ctx = str(trait or "").strip() or self._live_task_context
        return f"[{ctx}]" if ctx else "[task]"

    def _clean_stage_name(self, stage: Optional[str]) -> str:
        s = str(stage or "").strip()
        while s.endswith("."):
            s = s[:-1].rstrip()
        return s

    def live_stage_start(self, stage: str, *, trait: Optional[str] = None) -> None:
        """Start or switch the unified single-line spinner / non-TTY stage event."""
        if self._finished:
            return
        self._ensure_table_header()
        sname = self._clean_stage_name(stage)
        self._current_stage_name = sname or None
        if self.interactive or self._spinner._enabled:
            self._attach_console_guard()
            label = self._format_live_label(stage, trait=trait)
            self._spinner.start(label)
            return
        tid = self._active_routed_task_id(trait=trait)
        if tid is not None and sname:
            self._progress_mgr.start_stage(tid, sname)

    def live_stage_update(
        self,
        stage: str,
        *,
        done: Optional[int] = None,
        total: Optional[int] = None,
        trait: Optional[str] = None,
    ) -> None:
        """Update routed stage text (and optional progress) without resetting elapsed."""
        if self._finished:
            return
        self._ensure_table_header()
        sname = self._clean_stage_name(stage)
        if self.interactive or self._spinner._enabled:
            label = self._format_live_label(stage, trait=trait)
            if not self._spinner.is_running():
                self._attach_console_guard()
                self._spinner.start(label)
            if total is not None and int(total) > 0:
                self._spinner.set_progress(max(0, int(done or 0)), int(total), text=label)
            else:
                self._spinner.update(label)
            return
        tid = self._active_routed_task_id(trait=trait)
        if tid is None:
            return
        if sname and sname != self._current_stage_name:
            self._current_stage_name = sname
            self._progress_mgr.start_stage(tid, sname)
        if done is not None:
            self._progress_mgr.update_progress(
                tid,
                int(done),
                (int(total) if total is not None else None),
                stage=(sname or self._current_stage_name),
            )

    def record_diagnostic(self, key: str, value: Any) -> None:
        """Record a log-only diagnostic item for the active task (never printed to Console)."""
        if value is None or str(value).strip() == "":
            return
        item = (str(key).strip(), value)
        with self._tasks_lock:
            if self._current_task_id is not None:
                if item not in self._pending_diagnostics:
                    self._pending_diagnostics.append(item)
                return
        self._write_log(f"  {item[0]:<18}: {item[1]}")

    def record_diagnostic_section(self, title: str, fields: Sequence[tuple[str, Any]]) -> None:
        """Record a structured log-only diagnostic section for the active task."""
        clean_fields = tuple(
            (str(k).strip(), v)
            for k, v in (fields or [])
            if v is not None and str(v).strip() != ""
        )
        if not clean_fields:
            return
        sec = DiagnosticSection(title=str(title).strip(), fields=clean_fields)
        with self._tasks_lock:
            if self._current_task_id is not None:
                self._pending_diagnostic_sections.append(sec)
                return
        self._write_log(self._format_diagnostic_sections((sec,)))

    def live_stage_progress(
        self,
        done: int,
        total: Optional[int],
        *,
        stage: Optional[str] = None,
        trait: Optional[str] = None,
        kind: str = "determinate",
    ) -> None:
        """Update the unified single-line compact progress bar or non-TTY throttled progress."""
        if self._finished:
            return
        self._ensure_table_header()
        sname = self._clean_stage_name(stage) if stage is not None else (self._current_stage_name or "")
        if self.interactive or self._spinner._enabled:
            label = self._format_live_label(stage, trait=trait) if stage is not None else None
            eff_label = label if label is not None else self._format_live_label("")
            if not self._spinner.is_running():
                self._attach_console_guard()
                self._spinner.start(eff_label)
            self._spinner.set_progress(max(0, int(done)), max(0, int(total or 0)), text=label, kind=kind)
            return
        tid = self._active_routed_task_id(trait=trait)
        if tid is not None:
            self._progress_mgr.update_progress(
                tid,
                int(done),
                (int(total) if total is not None else None),
                stage=(sname or None),
                kind=kind,
            )

    def live_stage_end(
        self,
        *,
        stage: Optional[str] = None,
        status: str = "SUCCESS",
        detail: Optional[str] = None,
    ) -> None:
        """Stop and clear the routed single-line spinner or close the active non-TTY stage."""
        eff_stage = self._clean_stage_name(stage) if stage is not None else self._current_stage_name
        if self.interactive or self._spinner._enabled:
            self._spinner.stop()
        elif self._current_task_id is not None and eff_stage:
            self._progress_mgr.end_stage(
                self._current_task_id,
                eff_stage,
                status=status,
                detail=detail,
            )
        self._current_stage_name = None

    def _table_header_label(self) -> str:
        if self.table_subtitle:
            return f"{self.table_title} ({self.table_subtitle})"
        if self.total_tasks > 0 and self.task_unit:
            unit_str = _singularize_unit(self.task_unit, self.total_tasks)
            return f"{self.table_title} ({self.total_tasks} {unit_str})"
        return self.table_title

    def _ensure_table_header(self) -> None:
        if self._task_phase_active:
            return
        self._task_phase_active = True
        if self._task_start_ts is None:
            self._task_start_ts = time.monotonic()
        self._attach_file_guard()
        self._attach_console_guard()
        self._register_active()
        self._enable_native_warning_capture()
        self._attach_warnings_hook()
        if self.interactive:
            self._table_header_printed = True
            header_label = self._table_header_label()
            title = f"{_ANSI_BOLD}{header_label}{_ANSI_RESET}" if self.use_color else header_label
            self._write_console(f"\n{title}")
            line_w = sum(self._console_widths) + len(self._console_sep) * max(0, len(self._console_widths) - 1)
            rule = "─" * self._console_rule_width(56, line_w)
            self._write_console(rule)
            hdr_row = self._format_header_row(self._console_columns, self._console_widths)
            self._write_console(f"{_ANSI_DIM}{hdr_row}{_ANSI_RESET}" if self.use_color else hdr_row)
            self._write_console(rule)
        else:
            self._write_console("\nTask Execution")
            self._write_console("-" * 56)

    def _attach_console_guard(self) -> None:
        if self._guarded_handlers:
            return
        cur: Optional[logging.Logger] = self.logger
        seen: set[int] = set()
        while cur is not None:
            for handler in list(cur.handlers):
                hid = id(handler)
                if hid in seen:
                    continue
                seen.add(hid)
                if isinstance(handler, logging.StreamHandler) and not isinstance(
                    handler, logging.FileHandler
                ):
                    handler.addFilter(self._console_guard)
                    self._guarded_handlers.append(handler)
            if not cur.propagate:
                break
            cur = cur.parent

    def _detach_console_guard(self) -> None:
        for handler in self._guarded_handlers:
            try:
                handler.removeFilter(self._console_guard)
            except Exception:
                pass
        self._guarded_handlers.clear()

    def _attach_file_guard(self) -> None:
        if not self.suppress_legacy_file_info or self.verbose or self._guarded_file_handlers:
            return
        seen: set[int] = set()
        for lg in (self.log_logger, self.logger):
            cur: Optional[logging.Logger] = lg
            while cur is not None:
                for handler in list(cur.handlers):
                    hid = id(handler)
                    if hid in seen:
                        continue
                    seen.add(hid)
                    if isinstance(handler, logging.FileHandler):
                        handler.addFilter(self._file_guard)
                        self._guarded_file_handlers.append(handler)
                if not cur.propagate:
                    break
                cur = cur.parent

    def _detach_file_guard(self) -> None:
        for handler in self._guarded_file_handlers:
            try:
                handler.removeFilter(self._file_guard)
            except Exception:
                pass
        self._guarded_file_handlers.clear()

    def _update_spinner(self, text: str) -> None:
        self._spinner.update(text)

    def _emit_subrow(self, task: TaskReporter, metrics: dict[str, Any]) -> None:
        self._ensure_table_header()
        if not self.interactive:
            return
        vals = dict(metrics)
        vals.setdefault("_row_num", "")
        vals.setdefault("dataset", task.name)
        vals.setdefault("trait", task.name)
        vals.setdefault("name", task.name)
        line = self._format_row(
            vals,
            self._console_columns,
            self._console_widths,
            colorize=self.use_color,
        )
        self._spinner.write_above(line)

    def _on_task_start(self, task: TaskReporter) -> None:
        self._ensure_table_header()
        tag = task._tag()
        disp_tag = task._display_tag()
        with self._tasks_lock:
            if not self._log_exec_header_written:
                self._log_exec_header_written = True
                self._write_log("\n[ Task Execution ]")
            tot_disp = max(1, self.total_tasks, task.total)
            log_prefix = f"[{task.index}/{tot_disp}] " if tot_disp > 1 else ""
            self._write_log(
                "\n".join(
                    [
                        "-" * 80,
                        f"{log_prefix}{task.name}",
                        "-" * 80,
                    ]
                )
            )
            self._current_task_id = tag
            self._current_task_name = task.name
            self._pending_diagnostics.clear()
            self._pending_diagnostic_sections.clear()
            self._attach_console_guard()
        if self.interactive:
            start_label = f"{disp_tag} {task.name}" if disp_tag else task.name
            self._spinner.start(start_label)
        else:
            self._progress_mgr.start_task(tag, task.name)

    def _on_stage_start(self, task: TaskReporter, stage_name: str) -> None:
        clean_stage = self._clean_stage_name(stage_name)
        if self.interactive:
            disp_tag = task._display_tag()
            show_stage = bool(clean_stage and not _is_redundant_stage_name(task.name, clean_stage))
            body = f"{task.name} / {clean_stage}" if show_stage else task.name
            self._update_spinner(f"{disp_tag} {body}" if disp_tag else body)
        else:
            self._progress_mgr.start_stage(task._tag(), clean_stage)

    def _on_stage_end(self, task: TaskReporter, rec: StageRecord) -> None:
        if not self.interactive:
            self._progress_mgr.end_stage(
                task._tag(),
                rec.name,
                status=rec.status,
                elapsed_s=rec.elapsed_s,
            )

    def _on_task_progress(
        self,
        task: TaskReporter,
        done: int,
        total: Optional[int],
        *,
        stage: Optional[str] = None,
        kind: str = "determinate",
    ) -> None:
        if self.interactive:
            disp_tag = task._display_tag()
            clean_stage = self._clean_stage_name(stage) if stage else ""
            show_stage = bool(clean_stage and not _is_redundant_stage_name(task.name, clean_stage))
            body = f"{task.name} / {clean_stage}" if show_stage else task.name
            label = f"{disp_tag} {body}" if disp_tag else body
            self._spinner.set_progress(max(0, int(done)), max(0, int(total or 0)), text=label, kind=kind)
        else:
            self._progress_mgr.update_progress(
                task._tag(), done, total, stage=stage, kind=kind
            )

    def _task_row_values(self, rec: TaskRecord) -> dict[str, Any]:
        res = rec.task_result
        if res is not None:
            vals = dict(res.metrics)
            elapsed_val = res.elapsed_s
            status_val = res.status
        else:
            vals = dict(rec.metrics)
            elapsed_val = rec.elapsed_s
            status_val = rec.status
        vals.setdefault("_row_num", str(rec.index))
        vals.setdefault("dataset", rec.name)
        vals.setdefault("trait", rec.name)
        vals.setdefault("name", rec.name)
        vals["elapsed"] = elapsed_val
        if "time_s" in vals or any(c.key == "time_s" for c in self.columns):
            vals["time_s"] = elapsed_val
        vals["status"] = status_val
        return vals

    def _compute_total_row(self, cols: list[Column], *, n_failed: int) -> dict[str, Any]:
        """Single source of truth for Summary aggregation across Console and Log."""
        tot_vals: dict[str, Any] = {
            "_row_num": "",
            "dataset": "Total",
            "trait": "Total",
            "name": "Total",
        }
        for c in cols:
            agg = c.effective_agg
            if agg == "none":
                continue
            vals: list[float] = []
            for t in self.tasks:
                v = self._task_row_values(t).get(c.key)
                if isinstance(v, (int, float)) and (v == v):
                    vals.append(float(v))
            if not vals:
                continue
            if agg == "sum":
                tot_vals[c.key] = int(sum(vals)) if c.fmt == "int" else sum(vals)
            elif agg == "max":
                tot_vals[c.key] = int(max(vals)) if c.fmt == "int" else max(vals)
            elif agg == "count":
                tot_vals[c.key] = len(vals)
        n_done_tot = sum(1 for t in self.tasks if normalize_task_status(t.status) == "SUCCESS")
        if n_failed == 0:
            tot_vals["status"] = "SUCCESS"
        elif n_done_tot > 0:
            tot_vals["status"] = "PARTIAL_FAILURE"
        else:
            tot_vals["status"] = "FAILED"
        return tot_vals

    def _on_task_end(self, rec: TaskRecord, *, task_id: Optional[str] = None) -> None:
        self.drain_native_warnings()
        norm_status = normalize_task_status(rec.status)
        with self._tasks_lock:
            # Build single immutable TaskResult consumed by DONE, Summary, and Log.
            auth_elapsed = float(max(0.0, rec.elapsed_s))
            if auth_elapsed <= 0.0:
                m_time = rec.metrics.get("time_s", rec.metrics.get("elapsed"))
                if isinstance(m_time, (int, float)) and (m_time == m_time) and float(m_time) > 0.0:
                    auth_elapsed = float(m_time)
            merged_metrics = dict(rec.metrics)
            merged_metrics["elapsed"] = auth_elapsed
            if "time_s" in merged_metrics or any(c.key == "time_s" for c in self.columns):
                merged_metrics["time_s"] = auth_elapsed
            merged_metrics["status"] = norm_status

            merged_diags: list[tuple[str, Any]] = list(rec.diagnostics)
            for item in self._pending_diagnostics:
                if item not in merged_diags:
                    merged_diags.append(item)
            self._pending_diagnostics.clear()

            merged_sections: list[DiagnosticSection] = list(rec.diagnostic_sections)
            for sec in self._pending_diagnostic_sections:
                merged_sections.append(sec)
            self._pending_diagnostic_sections.clear()

            result = TaskResult(
                elapsed_s=auth_elapsed,
                status=norm_status,
                metrics=merged_metrics,
                resource_usage=dict(rec.resource_usage),
                artifacts=tuple(rec.artifacts),
                stages=tuple(rec.stages),
                diagnostics=tuple(merged_diags),
                diagnostic_sections=tuple(merged_sections),
                error=rec.error,
            )
            rec.elapsed_s = result.elapsed_s
            rec.status = result.status
            rec.metrics = dict(result.metrics)
            rec.diagnostics = list(result.diagnostics)
            rec.diagnostic_sections = list(result.diagnostic_sections)
            rec.task_result = result

            self.tasks.append(rec)
            tot_disp = max(1, self.total_tasks, rec.index)
            eff_tag = task_id or f"[{rec.index}/{tot_disp}]"
            if self._current_task_id == eff_tag:
                self._current_task_id = None
                self._current_task_name = ""
                self._current_stage_name = None

            if self.interactive:
                self._spinner.stop()
                row_vals = self._task_row_values(rec)
                line = self._format_row(
                    row_vals,
                    self._console_columns,
                    self._console_widths,
                    colorize=self.use_color,
                )
                self._write_console(line)
            else:
                self._progress_mgr.end_task(
                    eff_tag,
                    name=rec.name,
                    status=result.status,
                    elapsed_s=result.elapsed_s,
                    error=result.error,
                )

            # Write structured diagnostics/artifact summary to log file from TaskResult.
            # Stage START/PROG/DONE lifecycle events drive live Console progress only;
            # default Task Log omits duplicate INFO <stage> (SUCCESS) blocks and logs
            # failed stages only when an error occurs.
            lines: list[str] = []
            for st in result.stages:
                if normalize_task_status(st.status) == "FAILED":
                    lines.append(f"  ERROR {st.name} ({st.status}, {st.elapsed_s:.2f}s)")
            if result.diagnostic_sections:
                rendered_sec = self._format_diagnostic_sections(result.diagnostic_sections)
                if rendered_sec:
                    lines.append(rendered_sec)
                existing_keys = {
                    str(fk).strip().lower()
                    for sec in result.diagnostic_sections
                    for fk, _ in sec.fields
                    if str(fk).strip()
                }
                extra_diags = [
                    (dk, dv)
                    for dk, dv in result.diagnostics
                    if str(dk).strip().lower() not in existing_keys
                ]
                if extra_diags:
                    lines.append(self._format_diagnostic_sections((DiagnosticSection("Diagnostics", tuple(extra_diags)),)))
                has_outputs_sec = any(
                    sec.title.strip().lower() == "outputs" for sec in result.diagnostic_sections
                )
                if result.artifacts and not has_outputs_sec:
                    out_fields = tuple(
                        (kind, str(path)) for kind, path in result.artifacts
                    )
                    lines.append(self._format_diagnostic_sections((DiagnosticSection("Outputs", out_fields),)))
            else:
                if result.diagnostics:
                    diag_w = max(18, max(display_width(str(dk)) for dk, _ in result.diagnostics))
                    for dk, dv in result.diagnostics:
                        lines.append(f"  {ljust_display(str(dk), diag_w)} : {dv}")
                if result.artifacts:
                    out_fields = tuple((kind, str(path)) for kind, path in result.artifacts)
                    lines.append(self._format_diagnostic_sections((DiagnosticSection("Outputs", out_fields),)))
            if result.error:
                lines.append(f"  ERROR {result.error}")
            lines.append(f"  Status            : {result.status}")
            lines.append(f"  Elapsed           : {result.elapsed_s:.2f}s")
            self._write_log(
                "\n".join(lines),
                level=(logging.ERROR if result.status == "FAILED" else logging.INFO),
            )

    @staticmethod
    def _format_diagnostic_sections(sections: Sequence[DiagnosticSection]) -> str:
        blocks: list[str] = []
        for sec in sections:
            valid = [(str(k).strip(), v) for k, v in sec.fields if v is not None and str(v).strip() != ""]
            if not valid:
                continue
            kv_keys = [k for k, _ in valid if k]
            key_w = max(20, max((display_width(k) for k in kv_keys), default=20))
            sec_lines = [f"  [{sec.title}]"]
            for k, v in valid:
                v_str = str(v)
                if not k:
                    for subline in v_str.splitlines():
                        sec_lines.append(f"    {subline}")
                elif "\n" in v_str:
                    v_lines = v_str.splitlines()
                    sec_lines.append(f"    {ljust_display(k, key_w)} : {v_lines[0]}")
                    for subline in v_lines[1:]:
                        sec_lines.append(f"    {subline}")
                else:
                    sec_lines.append(f"    {ljust_display(k, key_w)} : {v_str}")
            blocks.append("\n".join(sec_lines))
        return "\n".join(blocks)

    def begin_task_log(
        self,
        name: str,
        *,
        index: Optional[int] = None,
        total: Optional[int] = None,
    ) -> None:
        """Open a structured `[idx/total] name` section in `.log` and emit non-TTY START."""
        self._ensure_table_header()
        with self._tasks_lock:
            next_idx = len(self.tasks) + 1 if index is None else int(index)
            tot = max(self.total_tasks, next_idx) if total is None else int(total)
            if tot > self.total_tasks:
                self.total_tasks = tot
            if not self._log_exec_header_written:
                self._log_exec_header_written = True
                self._write_log("\n[ Task Execution ]")
            tot_disp = max(1, tot)
            tag = f"[{next_idx}/{tot_disp}]"
            log_prefix = f"{tag} " if tot_disp > 1 else ""
            self._write_log(
                "\n".join(
                    [
                        "-" * 80,
                        f"{log_prefix}{name}",
                        "-" * 80,
                    ]
                )
            )
            self._pending_task_log_header = True
            self._current_task_id = tag
            self._current_task_name = str(name)
            self._current_stage_name = None
            self._pending_diagnostics.clear()
            self._pending_diagnostic_sections.clear()
        if not self.interactive:
            self._progress_mgr.start_task(tag, str(name))

    def record_task(
        self,
        name: str,
        *,
        metrics: dict[str, Any],
        elapsed_s: float = 0.0,
        status: str = "SUCCESS",
        index: Optional[int] = None,
        total: Optional[int] = None,
        stages: Optional[Sequence[StageRecord]] = None,
        artifacts: Optional[Sequence[tuple[str, str]]] = None,
        diagnostics: Optional[Sequence[tuple[str, Any]]] = None,
        diagnostic_sections: Optional[Sequence[DiagnosticSection]] = None,
        subrows: Optional[Sequence[dict[str, Any]]] = None,
        error: Optional[str] = None,
    ) -> TaskRecord:
        """Record a completed/failed/skipped task directly into Console table/events and Log."""
        self._ensure_table_header()
        with self._tasks_lock:
            next_idx = len(self.tasks) + 1 if index is None else int(index)
            tot = max(self.total_tasks, next_idx) if total is None else int(total)
            if tot > self.total_tasks:
                self.total_tasks = tot
            tag = f"[{next_idx}/{max(1, tot)}]"
            had_pending = self._pending_task_log_header
            if had_pending:
                self._pending_task_log_header = False
                eff_tag = self._current_task_id or tag
            else:
                if not self._log_exec_header_written:
                    self._log_exec_header_written = True
                    self._write_log("\n[ Task Execution ]")
                self._write_log(
                    "\n".join(
                        [
                            "-" * 80,
                            f"{tag} {name}",
                            "-" * 80,
                        ]
                    )
                )
                eff_tag = tag
                if not self.interactive:
                    self._progress_mgr.start_task(eff_tag, str(name))
        art_list: list[tuple[str, str]] = []
        for kind, path in (artifacts or []):
            if path is None or str(path).strip() == "":
                continue
            art_list.append((str(kind), str(path)))
            self.artifacts.add(str(path), str(kind), task=name)
        subrow_list = [dict(sr) for sr in (subrows or [])]
        if self.interactive and subrow_list:
            self._spinner.stop()
            for sr in subrow_list:
                svals = dict(sr)
                svals.setdefault("_row_num", "")
                svals.setdefault("dataset", str(name))
                svals.setdefault("trait", str(name))
                svals.setdefault("name", str(name))
                sline = self._format_row(
                    svals,
                    self._console_columns,
                    self._console_widths,
                    colorize=self.use_color,
                )
                self._write_console(sline)
        rec = TaskRecord(
            index=next_idx,
            name=str(name),
            status=normalize_task_status(status),
            elapsed_s=float(max(0.0, elapsed_s)),
            stages=list(stages or []),
            metrics=dict(metrics),
            subrows=subrow_list,
            artifacts=art_list,
            diagnostics=[(str(k), v) for k, v in (diagnostics or []) if v is not None],
            diagnostic_sections=list(diagnostic_sections or []),
            error=error,
        )
        self._on_task_end(rec, task_id=eff_tag)
        return rec

    def task(
        self,
        name: str,
        *,
        index: Optional[int] = None,
        total: Optional[int] = None,
    ) -> TaskReporter:
        with self._tasks_lock:
            next_idx = len(self.tasks) + 1 if index is None else int(index)
            tot = max(self.total_tasks, next_idx) if total is None else int(total)
            if tot > self.total_tasks:
                self.total_tasks = tot
        return TaskReporter(self, name=name, index=next_idx, total=tot)

    def _render_plain_table(
        self,
        cols: list[Column],
        *,
        include_total: bool = False,
        widths_override: Optional[Sequence[int]] = None,
        sep_override: Optional[str] = None,
        truncate: bool = True,
    ) -> str:
        if widths_override is not None and len(widths_override) == len(cols):
            widths = list(widths_override)
        else:
            widths = [max(c.min_width, display_width(c.display_header)) for c in cols]
        rows_data: list[dict[str, Any]] = []
        for rec in self.tasks:
            for sub in rec.subrows:
                svals = dict(sub)
                svals.setdefault("_row_num", "")
                svals.setdefault("dataset", rec.name)
                svals.setdefault("trait", rec.name)
                svals.setdefault("name", rec.name)
                for i, c in enumerate(cols):
                    raw_cell = _format_cell(svals.get(c.key), c.fmt, missing=c.missing)
                    cell = truncate_display(raw_cell, c.max_width) if truncate else raw_cell
                    widths[i] = max(widths[i], display_width(cell))
                rows_data.append(svals)
            vals = self._task_row_values(rec)
            for i, c in enumerate(cols):
                raw_cell = _format_cell(vals.get(c.key), c.fmt, missing=c.missing)
                cell = truncate_display(raw_cell, c.max_width) if truncate else raw_cell
                widths[i] = max(widths[i], display_width(cell))
            rows_data.append(vals)

        total_row: Optional[dict[str, Any]] = None
        if include_total and len(self.tasks) > 1:
            n_failed = sum(1 for t in self.tasks if normalize_task_status(t.status) == "FAILED")
            total_row = self._compute_total_row(cols, n_failed=n_failed)
            for i, c in enumerate(cols):
                raw_cell = _format_cell(total_row.get(c.key), c.fmt, missing=c.missing)
                cell = truncate_display(raw_cell, c.max_width) if truncate else raw_cell
                widths[i] = max(widths[i], display_width(cell))

        hdr = self._format_header_row(cols, widths, sep=sep_override, truncate=truncate)
        rule = "-" * max(56, display_width(hdr))
        out = [hdr, rule]
        for vals in rows_data:
            out.append(self._format_row(vals, cols, widths, sep=sep_override, truncate=truncate))
        if total_row is not None:
            out.append(rule)
            out.append(self._format_row(total_row, cols, widths, sep=sep_override, truncate=truncate))
        return "\n".join(out)

    def finish(
        self,
        *,
        status: Optional[str] = None,
        error: Optional[str] = None,
        extra_summary_rows: Optional[Sequence[tuple[str, Any]]] = None,
        extra_stats: Optional[Sequence[tuple[str, Any]]] = None,
    ) -> None:
        if self._finished:
            return
        self._finished = True
        if self.logger is not None:
            setattr(self.logger, "_janusx_finished_reported", True)
            if str(status).upper() == "CANCELLED":
                setattr(self.logger, "_janusx_cancelled_reported", True)
        self._finish_start_ts = time.monotonic()
        self._drain_and_disable_native_warning_capture()
        self._unregister_active()
        self._detach_warnings_hook()
        self._progress_mgr.stop()
        self._spinner.stop()
        self._detach_console_guard()
        self._detach_file_guard()

        cum_task_s = sum(max(0.0, float(t.elapsed_s)) for t in self.tasks)
        n_done = sum(1 for t in self.tasks if normalize_task_status(t.status) == "SUCCESS")
        n_failed = sum(1 for t in self.tasks if normalize_task_status(t.status) == "FAILED")
        n_skipped = sum(1 for t in self.tasks if normalize_task_status(t.status) == "SKIPPED")
        n_cancelled = sum(1 for t in self.tasks if normalize_task_status(t.status) == "CANCELLED")
        n_total = max(self.total_tasks, len(self.tasks))

        if status is not None:
            final_status = normalize_run_status(status)
        elif n_failed > 0:
            final_status = "PARTIAL_FAILURE" if n_done > 0 else "FAILED"
        elif n_cancelled > 0:
            final_status = "CANCELLED"
        else:
            final_status = "SUCCESS"
        # Never report SUCCESS if any task failed or was cancelled.
        if final_status == "SUCCESS" and n_failed > 0:
            final_status = "PARTIAL_FAILURE" if n_done > 0 else "FAILED"
        elif final_status == "SUCCESS" and n_cancelled > 0:
            final_status = "CANCELLED"

        # Close TTY streaming TaskTable or render full non-TTY Summary TaskTable.
        if self.interactive:
            if self._table_header_printed:
                line_w = sum(self._console_widths) + len(self._console_sep) * max(0, len(self._console_widths) - 1)
                rule = "─" * self._console_rule_width(56, line_w)
                self._write_console(rule)
        elif self.tasks or self._task_phase_active:
            header_label = self._table_header_label()
            self._write_console("\nSummary")
            self._write_console("-" * 56)
            self._write_console(header_label)
            if self.tasks:
                console_summary_cols = [
                    c
                    for c in self.columns
                    if (not c.log_only) and (self.verbose or not c.verbose_only)
                ]
                table_text = self._render_plain_table(
                    console_summary_cols,
                    include_total=False,
                    widths_override=None,
                    sep_override=self._console_sep,
                    truncate=False,
                )
                self._write_console(table_text)
                rule_w = max(56, display_width(table_text.splitlines()[0]))
                self._write_console("-" * rule_w)

        if self._warnings:
            if self.interactive:
                warn_title = f"{_ANSI_BOLD}Warnings{_ANSI_RESET}" if self.use_color else "Warnings"
                warn_mark = f"{_ANSI_YELLOW}!{_ANSI_RESET}" if self.use_color else "!"
                self._write_console(f"\n{warn_title}")
                self._write_console("─" * self._console_rule_width(56))
                for wmsg in self._warnings:
                    self._write_console(f"{warn_mark} {wmsg}")
            else:
                self._write_console("\nWarnings")
                self._write_console("-" * 56)
                for wmsg in self._warnings:
                    self._write_console(f"  WARN  {wmsg}")

        # Build Console summary rows.
        summary_rows: list[tuple[str, str]] = [
            ("Tasks", f"{n_done}/{n_total}"),
        ]
        if n_skipped > 0:
            summary_rows.append(("Tasks skipped", str(n_skipped)))
        if n_failed > 0:
            summary_rows.append(("Tasks failed", str(n_failed)))
        if extra_summary_rows:
            for k, v in extra_summary_rows:
                summary_rows.append((str(k), str(v)))

        if self.show_artifacts_in_results:
            for kind, count in self.artifacts.counts_by_kind():
                summary_rows.append((_pluralize_kind(kind, count), str(count)))

        out_spec = resolve_output_spec(output_dir=self.output_dir, output_prefix=self.output_prefix)
        combined_out = out_spec.combined_prefix()
        if combined_out:
            summary_rows.append(("Output prefix", combined_out))
        if self.log_path:
            summary_rows.append(("Log file", _format_relative_path(self.log_path)))

        # Structured Log tail: [ Summary ], [ Outputs Generated ], then unified Run Footer.
        if self.tasks:
            summary_block = (
                "\n[ Summary ]\n"
                + self._render_plain_table(
                    self.columns,
                    include_total=False,
                    truncate=False,
                )
            )
            self._write_log(summary_block)

        if len(self.artifacts) > 0:
            out_lines = ["\n[ Outputs Generated ]"]
            counts = self.artifacts.counts_by_kind()
            out_key_w = max(20, max((display_width(_pluralize_kind(k, c)) for k, c in counts), default=20))
            for kind, count in counts:
                out_lines.append(f"  {ljust_display(_pluralize_kind(kind, count), out_key_w)} : {count}")
            out_lines.append("")
            for _kind, path, _task in self.artifacts.items():
                out_lines.append(f"  {str(path)}")
            self._write_log("\n".join(out_lines))

        finish_end_ts = time.monotonic()
        finished_at = datetime.now().astimezone()
        t0 = self._start_ts
        t_prep = max(t0, min(self._prep_start_ts if self._prep_start_ts is not None else self._reporter_init_ts, finish_end_ts))
        t_task = max(t_prep, min(self._task_start_ts if self._task_start_ts is not None else self._finish_start_ts, finish_end_ts))
        t_fin = max(t_task, min(self._finish_start_ts, finish_end_ts))
        fin_dur = max(0.0, finish_end_ts - t_fin) if self._finish_start_ts is not None else None
        phase_timings = {
            "Startup": max(0.0, t_prep - t0),
            "Preparation": max(0.0, t_task - t_prep),
            "Task Execution": max(0.0, t_fin - t_task),
            "Finalization": fin_dur,
        }
        total_wall_s = max(0.0, finish_end_ts - t0)

        resolved_extra_stats = extra_stats if extra_stats is not None else extra_summary_rows
        loggers_to_flush = [self.logger]
        if self.log_logger is not self.logger:
            loggers_to_flush.append(self.log_logger)
        emit_run_footer(
            module=self.module,
            final_status=final_status,
            total_wall_s=total_wall_s,
            started_at=self._started_at,
            finished_at=finished_at,
            n_total=n_total,
            n_done=n_done,
            n_failed=n_failed,
            n_skipped=n_skipped,
            cum_task_s=(cum_task_s if self.tasks else None),
            phase_timings=phase_timings,
            error=error,
            summary_rows=summary_rows,
            extra_stats=resolved_extra_stats,
            interactive=self.interactive,
            use_color=self.use_color,
            write_console=self._write_console,
            write_log=self._write_log,
            loggers=loggers_to_flush,
        )

    def __enter__(self) -> "RunReporter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self._drain_and_disable_native_warning_capture()
        self._unregister_active()
        self._detach_warnings_hook()
        self._progress_mgr.stop()
        self._spinner.stop()
        self._detach_console_guard()
        self._detach_file_guard()
        return False
