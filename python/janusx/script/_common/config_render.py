import importlib.metadata
import logging
import os
import platform
import re
import shlex
import socket
import sys
import textwrap
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .memory import format_memory_limit_display
from .progress import print_success, stdout_is_tty
from .reporting import canonical_module_name
from .threads import format_requested_thread_usage

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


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


def _display_width(text: object) -> int:
    return sum(_char_display_width(ch) for ch in _strip_ansi(text))

try:
    from rich.console import Console, Group
    from rich.measure import Measurement
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import box

    _HAS_RICH = True
except Exception:
    Console = None  # type: ignore[assignment]
    Group = None  # type: ignore[assignment]
    Measurement = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    Text = None  # type: ignore[assignment]
    box = None  # type: ignore[assignment]
    _HAS_RICH = False


_VERBOSE_DEBUG_ENABLED: bool = False


def set_verbose_debug(enabled: bool) -> bool:
    """Enable or disable process-wide verbose debug output (triggered by `-v`)."""
    global _VERBOSE_DEBUG_ENABLED
    _VERBOSE_DEBUG_ENABLED = bool(enabled)
    return _VERBOSE_DEBUG_ENABLED


def is_verbose_debug() -> bool:
    """Return True when `-v` / `--verbose` debug output is active."""
    return bool(_VERBOSE_DEBUG_ENABLED)


def _is_light_terminal() -> bool:
    """
    Best-effort light-background terminal detection.

    Priority:
    1) Explicit override via JANUSX_TERM_BG=light|dark
    2) COLORFGBG (use last numeric token as background index)
    """
    forced = str(os.environ.get("JANUSX_TERM_BG", "")).strip().lower()
    if forced in {"light", "white", "1", "true", "yes", "on"}:
        return True
    if forced in {"dark", "black", "0", "false", "no", "off"}:
        return False

    cfgbg = str(os.environ.get("COLORFGBG", "")).strip()
    if cfgbg != "":
        tokens = (
            cfgbg.replace(";", " ")
            .replace(":", " ")
            .replace(",", " ")
            .split()
        )
        ints: list[int] = []
        for tok in tokens:
            try:
                ints.append(int(tok))
            except Exception:
                continue
        if len(ints) > 0:
            bg = int(ints[-1])
            # ANSI palette convention: 0-7 dark, 8-15 bright.
            # Treat bright backgrounds as light terminals.
            return bool(bg >= 7)

    # Conservative default: dark theme keeps existing CLI look.
    return False


def get_config_color_styles() -> dict[str, str]:
    """
    Return high-contrast style tokens for config panels.
    """
    if _is_light_terminal():
        return {
            "title": "bold",
            "key": "bold blue",
            "value": "default",
            "section": "bold blue",
            "border": "blue",
        }
    return {
        "title": "bold",
        "key": "bold cyan",
        "value": "default",
        "section": "bold cyan",
        "border": "green",
    }


def _emit_info_to_file_handlers(logger: logging.Logger, message: str) -> None:
    record = logger.makeRecord(
        logger.name,
        logging.INFO,
        __file__,
        0,
        message,
        args=(),
        exc_info=None,
    )
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.handle(record)


def _emit_info_to_stream_handlers(logger: logging.Logger, message: str) -> None:
    record = logger.makeRecord(
        logger.name,
        logging.INFO,
        __file__,
        0,
        message,
        args=(),
        exc_info=None,
    )
    emitted = False
    for handler in logger.handlers:
        if not isinstance(handler, logging.FileHandler):
            handler.handle(record)
            emitted = True
    if not emitted:
        try:
            sys.stdout.write(str(message) + "\n")
            sys.stdout.flush()
        except Exception:
            pass


def truncate_line(
    text: object,
    *,
    max_chars: int = 60,
    overflow_mark: str = "***",
) -> str:
    s = str(text)
    if max_chars <= 0:
        return ""
    if len(s) <= max_chars:
        return s
    mark = str(overflow_mark)
    if mark == "":
        return s[:max_chars]
    if max_chars <= len(mark):
        return mark[:max_chars]
    return s[: (max_chars - len(mark))] + mark


def _wrap_line_display_width(line: str, max_width: int) -> list[str]:
    """Wrap a single line by Unicode display width, splitting long paths cleanly."""
    clean = _strip_ansi(line)
    if clean == "":
        return [""]
    if _display_width(clean) <= max_width:
        return [clean]
    out: list[str] = []
    cur: list[str] = []
    cur_w = 0
    for token in re.findall(r"\S+|\s+", clean):
        tok_w = _display_width(token)
        if token.isspace():
            if cur and cur_w + tok_w <= max_width:
                cur.append(token)
                cur_w += tok_w
            continue
        if cur and cur_w + tok_w > max_width:
            out.append("".join(cur).rstrip())
            cur = []
            cur_w = 0
        if tok_w <= max_width:
            cur.append(token)
            cur_w += tok_w
        else:
            for ch in token:
                cw = _char_display_width(ch)
                if cur and cur_w + cw > max_width:
                    out.append("".join(cur))
                    cur = [ch]
                    cur_w = cw
                else:
                    cur.append(ch)
                    cur_w += cw
    if cur:
        out.append("".join(cur).rstrip())
    return out or [""]


def _wrap_config_value(value: object, *, width: int) -> list[str]:
    """Wrap a config value by Unicode display width without ANSI leakage."""
    max_width = max(1, int(width))
    text = _strip_ansi(value)
    raw_lines = text.splitlines()
    if len(raw_lines) == 0:
        raw_lines = [""]

    wrapped: list[str] = []
    for raw_line in raw_lines:
        wrapped.extend(_wrap_line_display_width(raw_line, max_width))

    if text.endswith(("\n", "\r")):
        wrapped.append("")
    return wrapped


def _is_path_like_key(key: str) -> bool:
    k = str(key).strip().lower()
    if k in {
        "output format",
        "input format",
        "input type",
        "output pcs",
        "grm method",
        "grm n",
        "sparse grm cutoff",
        "sparse grm n",
        "keep tmp",
        "files",
        "input tables",
        "background pve",
        "background dist",
        "background chr|pos|p",
        "causal gff ext",
        "causal gff mode",
        "variant annotation",
        "ancestry model",
        "phenotype cols",
        "phenotype transform",
        "model mode",
    }:
        return False
    exact_markers = (
        "output",
        "source",
        "keep",
        "extract",
        "reference",
        "reference map",
        "genetic map",
        "map",
        "within",
        "ancestry group",
        "log",
        "loaded model",
        "population 1",
        "population 2",
        "qtn stage1 input",
        "gwas background",
        "annotation",
        "annotation source",
    )
    if k in exact_markers:
        return True
    prefix_markers = ("vcf ", "hmp ", "bfile ", "pfile ", "file ")
    if any(k.startswith(p) for p in prefix_markers):
        return True
    markers = (
        "file",
        "path",
        "prefix",
        "dir",
        "folder",
        "genotype",
        "phenotype",
        "stem",
        "archive",
        "executable",
        "covariate",
        "grm",
        "gff",
        "ld-score",
        "maf table",
    )
    return any(m in k for m in markers)


def _looks_like_unambiguous_path(text: str) -> bool:
    s = str(text).strip()
    if s == "" or "://" in s or " / " in s:
        return False
    head = s
    if head.endswith(")"):
        idx = head.find(" (")
        if idx > 0:
            head = head[:idx].strip()
    if head == "" or " " in head:
        return False
    norm = head.replace("\\", "/")
    if norm.startswith(("/", "~/", "./", "../")):
        return True
    if len(norm) >= 3 and norm[0].isalpha() and norm[1] == ":" and norm[2] == "/":
        return True
    if norm.count("/") >= 2 and not norm.startswith("."):
        return True
    return False


def _strip_single_path_dir(token: str) -> str:
    s = str(token).strip()
    if s == "" or "://" in s or " / " in s:
        return s

    suffix = ""
    if s.endswith(")"):
        idx = s.find(" (")
        if idx > 0:
            suffix = s[idx:]
            s = s[:idx].strip()

    prefix = ""
    colon_idx = s.find(":")
    if colon_idx > 0:
        head = s[:colon_idx]
        tail = s[colon_idx + 1 :]
        if (
            len(head) > 1
            and "/" not in head
            and "\\" not in head
            and " " not in head
            and ("/" in tail or "\\" in tail)
        ):
            prefix = head + ":"
            s = tail

    if "/" not in s and "\\" not in s:
        return prefix + s + suffix

    norm = s.replace("\\", "/").rstrip("/")
    if norm == "":
        return prefix + s + suffix
    base = os.path.basename(norm) or norm
    return prefix + base + suffix


def _strip_path_dirs_in_value(value: str) -> str:
    s = str(value).strip()
    if s == "" or "://" in s or " / " in s:
        return s
    for sep in ("; ", ", "):
        if sep in s:
            parts = s.split(sep)
            return sep.join(_strip_single_path_dir(p) for p in parts)
    if " " in s and not s.endswith(")"):
        tokens = s.split()
        if len(tokens) > 1 and all(
            t.replace("\\", "/").startswith(("/", "~/", "./", "../"))
            or (len(t) >= 3 and t[0].isalpha() and t[1] == ":" and t[2] in ("/", "\\"))
            for t in tokens[1:]
        ):
            return " ".join(_strip_single_path_dir(t) for t in tokens)
    return _strip_single_path_dir(s)


def _is_memory_budget_key(key: str) -> bool:
    k = str(key).strip().lower()
    if k == "memory":
        return True
    if "memory budget" in k or "memory limit" in k:
        return True
    if "limit_mem_gb" in k or "mem_gb" in k:
        return True
    return ("memory" in k) and ("gb" in k)


def _format_sequence_config_value(key: str, value: object) -> Optional[str]:
    if isinstance(value, (list, tuple)):
        items = list(value)
    elif isinstance(value, set):
        items = sorted(value, key=lambda x: str(x))
    else:
        return None
    if len(items) == 0:
        return "None"
    return ", ".join(format_config_value_for_display(key, item) for item in items)


def _abs_single_path(token: str) -> str:
    s = str(token).strip()
    if s == "" or s.lower() in {"none", "auto", "off", "on", "-", "na"}:
        return s
    suffix = ""
    if s.endswith(")"):
        idx = s.rfind(" (")
        if idx > 0:
            suffix = s[idx:]
            s = s[:idx]
    prefix = ""
    colon_idx = s.find(":")
    if colon_idx > 0:
        head = s[:colon_idx]
        tail = s[colon_idx + 1 :]
        if (
            len(head) > 1
            and "/" not in head
            and "\\" not in head
            and " " not in head
            and ("/" in tail or "\\" in tail or tail.strip() != "")
        ):
            prefix = head + ":"
            s = tail.strip()
    if s == "" or "://" in s:
        return prefix + s + suffix
    if "/" in s or "\\" in s or os.path.exists(os.path.expanduser(s)):
        return prefix + os.path.abspath(os.path.expanduser(s)) + suffix
    return prefix + s + suffix


def _abs_paths_in_value(value: str) -> str:
    s = str(value).strip()
    if s == "" or "://" in s or " / " in s:
        return s
    for sep in ("; ", ", "):
        if sep in s:
            parts = s.split(sep)
            return sep.join(_abs_single_path(p) for p in parts)
    return _abs_single_path(s)


def format_config_value_for_display(
    key: str,
    value: object,
    *,
    strip_paths: bool = True,
    resolve_abs_paths: bool = False,
) -> str:
    if isinstance(value, (list, tuple, set)):
        items = sorted(value, key=lambda x: str(x)) if isinstance(value, set) else list(value)
        if len(items) == 0:
            return "None"
        return ", ".join(
            format_config_value_for_display(
                key,
                item,
                strip_paths=strip_paths,
                resolve_abs_paths=resolve_abs_paths,
            )
            for item in items
        )
    if _is_memory_budget_key(key) and isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return f"{float(value):.2f}"
        except Exception:
            pass
    s = str(value)
    key_low = str(key).strip().lower()
    if not strip_paths:
        if resolve_abs_paths and key_low != "prefix" and (
            key_low in {"directory", "output directory", "working dir", "output prefix"}
            or _is_path_like_key(key)
            or _looks_like_unambiguous_path(s)
        ):
            return _abs_paths_in_value(s)
        return s
    if key_low in {"directory", "output directory", "working dir", "prefix", "output prefix"}:
        return s
    if key_low == "log file":
        from .reporting import _format_relative_path
        return _format_relative_path(s)
    if _is_path_like_key(key) or _looks_like_unambiguous_path(s):
        return _strip_path_dirs_in_value(s)
    return s


def _format_config_value_for_display(
    key: str,
    value: object,
    *,
    strip_paths: bool = True,
    resolve_abs_paths: bool = False,
) -> str:
    return format_config_value_for_display(
        key,
        value,
        strip_paths=strip_paths,
        resolve_abs_paths=resolve_abs_paths,
    )


def _resolve_console_stream(logger: logging.Logger) -> tuple[Any, bool]:
    for handler in getattr(logger, "handlers", ()):
        if isinstance(handler, logging.FileHandler):
            continue
        stream = getattr(handler, "stream", None)
        if stream is not None:
            return stream, bool(getattr(stream, "isatty", lambda: False)())
    return sys.stdout, stdout_is_tty()


def _render_rich_panel(
    *,
    app_title: str,
    config_title: str,
    host: str,
    version_text: Optional[str] = None,
    sections: Sequence[tuple[str, Sequence[tuple[str, str]]]],
    footer_rows: Sequence[tuple[str, str]],
    key_width: int,
    line_max_chars: int,
    overflow_mark: str,
    stream: Any = None,
) -> int:
    target_stream = stream if stream is not None else sys.stdout
    if not (_HAS_RICH and bool(getattr(target_stream, "isatty", lambda: False)())):
        return 0

    try:
        assert Console is not None
        assert Group is not None
        assert Measurement is not None
        assert Panel is not None
        assert Table is not None
        assert Text is not None
        assert box is not None

        styles = get_config_color_styles()
        console = Console(markup=False, file=target_stream)
        # Keep panel strictly inside the actual terminal width so right borders
        # never wrap or misalign.
        effective_max = min(max(40, int(line_max_chars)), max(40, int(console.width) - 4))

        def _kv_table(rows: Sequence[tuple[str, str]]) -> Any:
            table = Table(
                show_header=False,
                box=None,
                pad_edge=False,
                padding=(0, 1, 0, 0),
                expand=False,
            )
            key_w = max(8, int(key_width))
            table.add_column(style=styles["key"], no_wrap=True, width=key_w, justify="left")
            val_max = max(12, effective_max - key_w - 3)
            table.add_column(
                style=styles["value"],
                no_wrap=False,
                overflow="fold",
                max_width=val_max,
                justify="left",
            )
            for key, val in rows:
                key_txt = _strip_ansi(key)
                table.add_row(Text(key_txt), Text(_strip_ansi(val)))
            return table

        # Rich handles wrapping of these text elements itself.  Do not inject
        # the historical ``***`` overflow marker into the visible config.
        app_title_txt = str(app_title)
        host_txt = f"Host: {host}"
        panel_title_txt = str(config_title)
        parts: list[Any] = [
            Text(app_title_txt, style=styles["title"]),
        ]
        if version_text and str(version_text).strip() and str(version_text).strip().lower() != "unknown":
            parts.append(Text(f"Version: {version_text}"))
        parts.append(Text(host_txt))
        parts.append(Text(""))
        for sec_name, sec_rows in sections:
            parts.append(Text(str(sec_name), style=styles["section"]))
            parts.append(_kv_table(sec_rows))
            parts.append(Text(""))

        if len(footer_rows) > 0:
            parts.append(Text("Output", style=styles["section"]))
            parts.append(_kv_table(footer_rows))

        panel = Panel(
            Group(*parts),
            title=Text(panel_title_txt),
            box=box.ROUNDED,
            padding=(0, 1),
            border_style=styles["border"],
            expand=False,
        )
        panel_width = int(max(1, min(console.width, Measurement.get(console, console.options, panel).maximum)))
        console.print(panel)
        return panel_width
    except Exception:
        return 0


@dataclass(frozen=True)
class ConfigField:
    """Declarative config row with optional console/log visibility."""

    key: str
    value: object
    visibility: str = "both"  # "both" | "console" | "log"


def _normalize_config_row(item: object) -> Optional[tuple[str, object, str]]:
    if isinstance(item, ConfigField):
        vis = str(item.visibility or "both").strip().lower()
        return (str(item.key), item.value, vis if vis in {"both", "console", "log"} else "both")
    if isinstance(item, tuple):
        if len(item) == 2:
            return (str(item[0]), item[1], "both")
        if len(item) >= 3:
            vis = str(item[2] or "both").strip().lower()
            return (str(item[0]), item[1], vis if vis in {"both", "console", "log"} else "both")
    return None


def emit_cli_configuration(
    logger: logging.Logger,
    *,
    app_title: str,
    config_title: str,
    host: str,
    sections: Sequence[tuple[str, Sequence[object]]],
    footer_rows: Optional[Sequence[object]] = None,
    emit_to_stdout: bool = True,
    line_max_chars: int = 60,
    overflow_mark: str = "***",
    log_logger: Optional[logging.Logger] = None,
) -> None:
    def _dedupe_rows(rows: Sequence[object], *, target: str) -> list[tuple[str, object]]:
        out: list[tuple[str, object]] = []
        seen: set[tuple[str, str]] = set()
        for raw in rows:
            parsed = _normalize_config_row(raw)
            if parsed is None:
                continue
            key, val, vis = parsed
            if val is None:
                continue
            if target == "console" and vis == "log":
                continue
            if target == "log" and vis == "console":
                continue
            pair = (str(key), str(val))
            if pair in seen:
                continue
            seen.add(pair)
            out.append((str(key), val))
        return out

    _, console_is_tty = _resolve_console_stream(logger)
    console_sec_norm: list[tuple[str, list[tuple[str, str]]]] = []
    log_sec_norm: list[tuple[str, list[tuple[str, str]]]] = []
    for sec_name, sec_rows in sections:
        c_rows = [
            (str(k), _format_config_value_for_display(str(k), v, strip_paths=True))
            for k, v in _dedupe_rows(sec_rows, target="console")
        ]
        l_rows = [
            (str(k), _format_config_value_for_display(str(k), v, strip_paths=False, resolve_abs_paths=True))
            for k, v in _dedupe_rows(sec_rows, target="log")
        ]
        if len(c_rows) > 0:
            console_sec_norm.append((str(sec_name), c_rows))
        if len(l_rows) > 0:
            log_sec_norm.append((str(sec_name), l_rows))

    console_footer_norm = [
        (str(k), _format_config_value_for_display(str(k), v, strip_paths=True))
        for k, v in _dedupe_rows(footer_rows or [], target="console")
    ]
    log_footer_norm = [
        (str(k), _format_config_value_for_display(str(k), v, strip_paths=False, resolve_abs_paths=True))
        for k, v in _dedupe_rows(footer_rows or [], target="log")
    ]

    console_key_width = 8
    for _, rows in console_sec_norm:
        for k, _ in rows:
            console_key_width = max(console_key_width, _display_width(str(k)))
    for k, _ in console_footer_norm:
        console_key_width = max(console_key_width, _display_width(str(k)))

    log_key_width = 16
    for _, rows in log_sec_norm:
        for k, _ in rows:
            log_key_width = max(log_key_width, _display_width(str(k)))
    for k, _ in log_footer_norm:
        log_key_width = max(log_key_width, _display_width(str(k)))

    def _fmt_kv(key: str, val: str, *, width: int, truncate: bool, style: str = "log") -> list[str]:
        key_w = _display_width(key)
        if style == "log":
            pad_log = max(0, width - key_w)
            return [f"  {key}{' ' * pad_log} : {val}"]

        pad = max(1, width - key_w + 1)
        prefix = f"  {key}:{' ' * pad}"
        if (not truncate) or (str(key).strip().lower() in {"directory", "prefix", "output prefix", "log file"}):
            return [f"{prefix}{val}"]
        prefix_w = _display_width(prefix)
        value_width = max(1, int(line_max_chars) - prefix_w)
        value_lines = _wrap_config_value(val, width=value_width)
        continuation_prefix = " " * prefix_w
        return [
            (prefix if index == 0 else continuation_prefix) + value_line
            for index, value_line in enumerate(value_lines)
        ]

    divider_terminal = "-" * 56

    version_text = detect_janusx_version()
    show_version = bool(version_text and version_text.strip() and version_text.strip().lower() != "unknown")

    full_lines: list[str] = [
        "=" * 80,
        str(app_title),
        "=" * 80,
        "",
        "[ Configuration ]",
    ]
    if show_version:
        full_lines.append(f"  {'Version':<{log_key_width}} : {version_text}")
    full_lines.append(f"  {'Host':<{log_key_width}} : {host}")
    for sec_name, sec_rows in log_sec_norm:
        full_lines.append(f"  -- {sec_name} --")
        for key, val in sec_rows:
            full_lines.extend(_fmt_kv(key, val, width=log_key_width, truncate=False, style="log"))
    if len(log_footer_norm) > 0:
        full_lines.append("  -- Output --")
        for key, val in log_footer_norm:
            full_lines.extend(_fmt_kv(key, val, width=log_key_width, truncate=False, style="log"))
    full_lines.append("")

    terminal_lines: list[str] = [str(config_title), divider_terminal]
    for sec_name, sec_rows in console_sec_norm:
        terminal_lines.append(f"{sec_name}:")
        for key, val in sec_rows:
            terminal_lines.extend(
                _fmt_kv(key, val, width=console_key_width, truncate=bool(console_is_tty), style="console")
            )
    if len(console_footer_norm) > 0:
        terminal_lines.append("Output:")
        for key, val in console_footer_norm:
            terminal_lines.extend(
                _fmt_kv(key, val, width=console_key_width, truncate=bool(console_is_tty), style="console")
            )
    terminal_lines.append("")

    if bool(emit_to_stdout):
        console_stream, _ = _resolve_console_stream(logger)
        rich_panel_width = _render_rich_panel(
            app_title=str(app_title),
            config_title=str(config_title),
            host=str(host),
            version_text=(version_text if show_version else None),
            sections=console_sec_norm,
            footer_rows=console_footer_norm,
            key_width=console_key_width,
            line_max_chars=line_max_chars,
            overflow_mark=overflow_mark,
            stream=console_stream,
        )
        if int(rich_panel_width) > 0:
            try:
                setattr(logger, "_janusx_cli_config_panel_width", int(rich_panel_width))
            except Exception:
                pass

        if int(rich_panel_width) <= 0:
            try:
                setattr(logger, "_janusx_cli_config_panel_width", int(len(divider_terminal)))
            except Exception:
                pass
            _emit_info_to_stream_handlers(logger, str(app_title))
            if show_version:
                _emit_info_to_stream_handlers(logger, f"Version: {version_text}")
            _emit_info_to_stream_handlers(logger, f"Host: {host}\n")
            for line in terminal_lines:
                _emit_info_to_stream_handlers(logger, line)

    file_target = log_logger if log_logger is not None else logger
    for line in full_lines:
        _emit_info_to_file_handlers(file_target, line)


REPORT_SECTION_WIDTH = 80
REPORT_RULE = "=" * REPORT_SECTION_WIDTH
REPORT_SUBRULE = "-" * REPORT_SECTION_WIDTH


def format_cli_invocation_command(
    default_prog: str,
    argv: Optional[Sequence[str]] = None,
) -> str:
    """Format a shell-escaped, copy-pasteable CLI command line for `.log` headers."""
    prog_raw = str(default_prog).strip()
    if prog_raw == "" and len(sys.argv) > 0:
        prog_raw = str(sys.argv[0]).strip()
    if prog_raw == "":
        prog_raw = "jx"
    try:
        prog_parts = [tok for tok in shlex.split(prog_raw) if tok != ""]
    except Exception:
        prog_parts = [prog_raw]
    if len(prog_parts) == 0:
        prog_parts = ["jx"]
    raw_args = sys.argv[1:] if argv is None else argv
    arg_tokens = [str(tok) for tok in raw_args if str(tok) != ""]
    return shlex.join(prog_parts + arg_tokens)


def emit_report_banner(logger: logging.Logger, title: str) -> None:
    logger.info(REPORT_RULE)
    logger.info(str(title))
    logger.info(REPORT_RULE)
    logger.info("")


def emit_report_block(logger: logging.Logger, title: str) -> None:
    logger.info(f"[ {str(title)} ]")


def emit_report_major_section(logger: logging.Logger, title: str) -> None:
    logger.info("")
    logger.info(REPORT_RULE)
    logger.info(f"[ {str(title)} ]")
    logger.info(REPORT_SUBRULE)


def emit_report_kv(
    logger: logging.Logger,
    key: str,
    value: object,
    *,
    key_width: int = 16,
) -> None:
    if isinstance(value, (list, tuple)):
        val_text = ", ".join(str(x) for x in value) if len(value) > 0 else "None"
    elif isinstance(value, set):
        val_text = ", ".join(sorted(str(x) for x in value)) if len(value) > 0 else "None"
    else:
        val_text = str(value)
    logger.info(f"  {str(key):<{int(key_width)}} : {val_text}")


_REPRO_ENV_WHITELIST: tuple[str, ...] = (
    "JX_ALGWAS_STAGE1_SELECT",
    "JX_RRBLUP_CPU_BATCH_MAX_K",
    "JX_RRBLUP_MULTI_TRAIT_BATCH",
    "JX_RRBLUP_MULTI_TRAIT_WAVE_SIZE",
    "JANUSX_BLUP_NYSTROM_RANK",
    "JANUSX_MFLMM_REFINE_THRESH",
    "JX_DEVICE",
    "JX_BED2BIT_GPU",
    "JX_RAM_LIMIT_BYTES",
    "JX_VRAM_LIMIT_BYTES",
    "JX_THREAD_POLICY",
    "JX_GS_HE_THREAD_POLICY",
    "JX_RRBLUP_HE_THREAD_POLICY",
    "JX_GS_PCG_THREAD_POLICY",
    "JX_RRBLUP_PCG_THREAD_POLICY",
    "JX_RRBLUP_OPERATOR_MODE",
    "JX_RRBLUP_STANDARDIZED_MODE",
    "JX_FVLMM_SCAN_STAGE",
    "JX_GWAS_EIGH_DRIVER",
    "JX_GWAS_EIGH_IMPL",
)


def should_display_device(device_spec: Optional[object]) -> bool:
    """Return True only when an explicit non-auto device is requested."""
    if device_spec is None:
        return False
    txt = str(device_spec).strip()
    return txt != "" and txt.lower() != "auto"


def should_display_vram(
    device_spec: Optional[object],
    vram_disp: Optional[object],
) -> bool:
    """Return False in CPU-only mode or when VRAM is explicitly disabled/unavailable."""
    dev_txt = "" if device_spec is None else str(device_spec).strip().lower()
    if dev_txt == "cpu" or dev_txt.startswith("cpu"):
        return False
    vram_txt = "" if vram_disp is None else str(vram_disp).strip().lower()
    if (
        vram_txt == ""
        or vram_txt.startswith(("off", "none", "no gpu", "n/a"))
        or "no gpu" in vram_txt
    ):
        return False
    return True


def collect_effective_env_overrides(
    env: Optional[dict[str, str]] = None,
) -> list[tuple[str, str]]:
    """Return whitelisted algorithm/runtime env overrides that are currently set."""
    src = os.environ if env is None else env
    out: list[tuple[str, str]] = []
    for key in _REPRO_ENV_WHITELIST:
        val = src.get(key)
        if val is None:
            continue
        txt = str(val).strip()
        if txt != "":
            out.append((key, txt))
    return out


def _detect_git_short_commit() -> Optional[str]:
    """Best-effort short git SHA when running from a source checkout (no subprocess)."""
    try:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
        git_entry = os.path.join(repo_root, ".git")
        if os.path.isfile(git_entry):
            with open(git_entry, "r", encoding="utf-8", errors="ignore") as f:
                line = f.readline().strip()
            if line.startswith("gitdir:"):
                git_dir = line.split(":", 1)[1].strip()
                if not os.path.isabs(git_dir):
                    git_dir = os.path.normpath(os.path.join(repo_root, git_dir))
            else:
                return None
        elif os.path.isdir(git_entry):
            git_dir = git_entry
        else:
            return None
        head_path = os.path.join(git_dir, "HEAD")
        if not os.path.isfile(head_path):
            return None
        with open(head_path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.readline().strip()
        sha = ""
        if head.startswith("ref:"):
            ref_name = head.split(":", 1)[1].strip()
            ref_file = os.path.join(git_dir, ref_name)
            if os.path.isfile(ref_file):
                with open(ref_file, "r", encoding="utf-8", errors="ignore") as f:
                    sha = f.readline().strip()
            else:
                packed = os.path.join(git_dir, "packed-refs")
                if os.path.isfile(packed):
                    with open(packed, "r", encoding="utf-8", errors="ignore") as f:
                        for pline in f:
                            pline = pline.strip()
                            if not pline or pline.startswith(("#", "^")):
                                continue
                            parts = pline.split()
                            if len(parts) >= 2 and parts[1] == ref_name:
                                sha = parts[0]
                                break
        else:
            sha = head
        if len(sha) >= 7 and all(c in "0123456789abcdefABCDEF" for c in sha[:7]):
            return sha[:8].lower()
    except Exception:
        pass
    return None


_JANUSX_BUILD_INFO_CACHE: Optional[tuple[Optional[str], Optional[str]]] = None


def detect_janusx_build_info() -> tuple[Optional[str], Optional[str]]:
    """Return ``(build_date, git_short_hash)`` from native extension or git metadata."""
    global _JANUSX_BUILD_INFO_CACHE
    if _JANUSX_BUILD_INFO_CACHE is not None:
        return _JANUSX_BUILD_INFO_CACHE

    build_date: Optional[str] = None
    git_hash: Optional[str] = None
    try:
        from janusx import janusx as _native_jx  # type: ignore

        probe = getattr(_native_jx, "build_info", None)
        if callable(probe):
            native_date, native_hash = probe()
            if native_date and str(native_date).strip():
                build_date = str(native_date).strip()
            if native_hash and str(native_hash).strip():
                git_hash = str(native_hash).strip()
    except Exception:
        pass

    if not git_hash:
        git_hash = _detect_git_short_commit()

    if not build_date:
        try:
            import subprocess
            from pathlib import Path

            repo_root = Path(__file__).resolve().parents[4]
            if (repo_root / ".git").exists():
                out = subprocess.check_output(
                    ["git", "-C", str(repo_root), "log", "-1", "--date=format:%Y-%m-%d", "--format=%cd"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                ).strip()
                if out:
                    build_date = out
        except Exception:
            pass

    _JANUSX_BUILD_INFO_CACHE = (build_date, git_hash)
    return _JANUSX_BUILD_INFO_CACHE


def _detect_pyproject_version() -> Optional[str]:
    try:
        from pathlib import Path

        pyproject = Path(__file__).resolve().parents[4] / "pyproject.toml"
        if pyproject.is_file():
            for line in pyproject.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]:
                s = line.strip()
                if s.startswith("version") and "=" in s:
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    except Exception:
        pass
    return None


def detect_janusx_version() -> str:
    """Return unified JanusX version string with build date and short git hash if available."""
    ver_str = "unknown"
    try:
        import janusx  # type: ignore

        ver = getattr(janusx, "__version__", None)
        if ver is not None and str(ver).strip() != "":
            ver_str = str(ver).strip()
    except Exception:
        pass
    if ver_str == "unknown":
        try:
            ver = importlib.metadata.version("janusx")
            if ver and str(ver).strip() != "":
                ver_str = str(ver).strip()
        except Exception:
            pass
    if ver_str == "unknown":
        pyproj_ver = _detect_pyproject_version()
        if pyproj_ver:
            ver_str = pyproj_ver

    build_date, sha = detect_janusx_build_info()
    meta_parts = [p for p in (build_date, sha) if p and p not in ver_str]
    if ver_str != "unknown":
        base = ver_str if ver_str.startswith("v") else f"v{ver_str}"
        if meta_parts:
            return f"{base} ({', '.join(meta_parts)})"
        return base
    if meta_parts:
        return ", ".join(meta_parts)
    return "unknown"


def detect_platform_label() -> str:
    """Return concise OS / architecture label for `.log` reproducibility."""
    sys_name = platform.system() or "unknown"
    machine = platform.machine() or "unknown"
    if sys_name == "Darwin":
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            return f"macOS {mac_ver} ({machine})"
        return f"Darwin {platform.release()} ({machine})"
    rel = platform.release()
    if rel:
        return f"{sys_name} {rel} ({machine})"
    return f"{sys_name} ({machine})"


def detect_blas_backend() -> str:
    """Return best-effort BLAS backend name without failing in minimal envs."""
    try:
        import numpy as _np  # type: ignore

        show_cfg = getattr(_np, "show_config", None)
        if callable(show_cfg):
            try:
                cfg = show_cfg(mode="dicts")
            except TypeError:
                cfg = None
            if isinstance(cfg, dict):
                bd = cfg.get("Build Dependencies", {})
                if isinstance(bd, dict):
                    blas = bd.get("blas", {})
                    if isinstance(blas, dict):
                        name = str(blas.get("name", "") or "").strip()
                        if name:
                            return name
    except Exception:
        pass
    if platform.system() == "Darwin":
        return "Accelerate"
    return "unknown"


def build_repro_log_rows(
    env: Optional[dict[str, str]] = None,
) -> list[tuple[str, str]]:
    """Build reproducible system context rows for `.log` headers."""
    rows: list[tuple[str, str]] = [
        ("Platform", detect_platform_label()),
        ("BLAS Backend", detect_blas_backend()),
    ]
    try:
        cwd = os.getcwd()
        if cwd:
            rows.append(("Working Dir", cwd))
    except Exception:
        pass
    overrides = collect_effective_env_overrides(env=env)
    if len(overrides) > 0:
        rows.append(("Env Overrides", ", ".join(f"{k}={v}" for k, v in overrides)))
    return rows


def emit_repro_context_to_log(
    logger: logging.Logger,
    *,
    key_width: int = 16,
    env: Optional[dict[str, str]] = None,
) -> None:
    """Write reproducible runtime metadata to FileHandler(s) only."""
    rows = build_repro_log_rows(env=env)
    if len(rows) == 0:
        return
    eff_w = max(int(key_width), max((_display_width(str(k)) for k, _ in rows), default=int(key_width)))
    _emit_info_to_file_handlers(logger, "[ Environment ]")
    for k, v in rows:
        _emit_info_to_file_handlers(logger, f"  {str(k):<{eff_w}} : {v}")


def emit_command_to_log(
    logger: logging.Logger,
    *,
    default_prog: str,
    argv: Optional[Sequence[str]] = None,
) -> str:
    """Write the invocation command block to FileHandler(s) only."""
    cmd_text = format_cli_invocation_command(default_prog, argv=argv)
    _emit_info_to_file_handlers(logger, "")
    _emit_info_to_file_handlers(logger, "[ Command ]")
    _emit_info_to_file_handlers(logger, f"  {cmd_text}")
    return cmd_text


def resolve_runtime_limit_displays(
    args: Any = None,
) -> tuple[str, str, Optional[str]]:
    """Return ``(ram_limit_display, vram_limit_display, device_spec)``."""
    runtime = getattr(args, "_common_runtime", None) if args is not None else None
    if runtime is not None:
        ram_disp = str(getattr(runtime, "ram_limit_display", "auto") or "auto")
        vram_disp = str(getattr(runtime, "vram_limit_display", "auto") or "auto")
        dev_raw = getattr(runtime, "device_spec", None)
        dev_disp = None if dev_raw is None or str(dev_raw).strip() == "" else str(dev_raw).strip()
        return ram_disp, vram_disp, dev_disp

    ram_raw = getattr(args, "ram_limit", None) if args is not None else None
    vram_raw = getattr(args, "vram_limit", None) if args is not None else None
    dev_raw = getattr(args, "device", None) if args is not None else None
    ram_disp = format_memory_limit_display(ram_raw, kind="ram")
    vram_disp = format_memory_limit_display(vram_raw, kind="vram")
    dev_disp = None if dev_raw is None or str(dev_raw).strip() == "" else str(dev_raw).strip()
    return ram_disp, vram_disp, dev_disp


def build_common_runtime_rows(
    args: Any = None,
    *,
    requested_threads: Optional[int] = None,
    using_threads: Optional[int] = None,
    detected_threads: Optional[int] = None,
    threads_text: Optional[str] = None,
    device: Optional[object] = None,
    include_device: bool = False,
    include_ram_limit: bool = True,
    include_vram_limit: Optional[bool] = None,
    decode_memory: Optional[object] = None,
    working_budget: Optional[object] = None,
    extra_rows: Optional[Sequence[object]] = None,
) -> list[object]:
    """Build standardized ``Runtime`` section rows for CLI CONFIG panels."""
    rows: list[object] = []
    if threads_text is not None and str(threads_text).strip() != "":
        rows.append(("Threads", str(threads_text)))
    elif using_threads is not None:
        req = int(requested_threads) if requested_threads is not None else int(using_threads)
        det = int(detected_threads) if detected_threads is not None else int(using_threads)
        rows.append(
            (
                "Threads",
                format_requested_thread_usage(
                    requested_threads=req,
                    using_threads=int(using_threads),
                    detected_threads=det,
                ),
            )
        )

    ram_disp, vram_disp, runtime_dev = resolve_runtime_limit_displays(args)
    effective_device = device if device is not None else runtime_dev
    if should_display_device(effective_device):
        rows.append(("Device", str(effective_device).strip()))

    if include_ram_limit:
        rows.append(("RAM limit", ram_disp))

    show_vram = (
        bool(include_vram_limit)
        if include_vram_limit is not None
        else bool(include_device or (effective_device is not None))
    )
    if show_vram and should_display_vram(effective_device, vram_disp):
        rows.append(("VRAM limit", str(vram_disp)))

    _ = decode_memory

    if working_budget is not None and str(working_budget).strip() != "":
        if isinstance(working_budget, (int, float)) and not isinstance(working_budget, bool):
            rows.append(("Working budget", f"{float(working_budget):.2f} GiB"))
        else:
            rows.append(("Working budget", str(working_budget).replace(" GB", " GiB")))

    if extra_rows:
        for item in extra_rows:
            parsed = _normalize_config_row(item)
            if parsed is None or parsed[1] is None:
                continue
            rows.append(item)
    return rows


def build_common_output_rows(
    *,
    output_dir: Optional[object] = None,
    output_prefix: Optional[object] = None,
    output_path: Optional[object] = None,
    extra_rows: Optional[Sequence[object]] = None,
) -> list[object]:
    """Build standardized ``Output`` footer rows (unified Output prefix) via shared OutputSpec."""
    from .reporting import resolve_output_spec

    rows: list[object] = []
    spec = resolve_output_spec(
        output_dir=output_dir,
        output_prefix=output_prefix,
        output_path=output_path,
    )
    combined = spec.combined_prefix()
    if combined:
        rows.append(("Output prefix", combined))
    if extra_rows:
        for item in extra_rows:
            parsed = _normalize_config_row(item)
            if parsed is None or parsed[1] is None:
                continue
            rows.append(item)
    return rows


def _resolve_output_extra_log_rows(
    logger: logging.Logger,
    extra_rows: Optional[Sequence[object]],
) -> Optional[Sequence[object]]:
    if not extra_rows:
        return extra_rows
    from .log import get_log_path

    actual_log_path = get_log_path(logger)
    if not actual_log_path:
        return extra_rows
    resolved: list[object] = []
    for row in extra_rows:
        if (
            isinstance(row, tuple)
            and len(row) == 2
            and str(row[0]).strip().lower() == "log file"
        ):
            resolved.append((row[0], actual_log_path))
        else:
            resolved.append(row)
    return resolved


def emit_cli_config_and_log(
    logger: logging.Logger,
    *,
    module_name: str,
    sections: Sequence[tuple[str, Sequence[object]]],
    args: Any = None,
    runtime_rows: Optional[Sequence[object]] = None,
    output_dir: Optional[object] = None,
    output_prefix: Optional[object] = None,
    output_path: Optional[object] = None,
    output_extra_rows: Optional[Sequence[object]] = None,
    requested_threads: Optional[int] = None,
    using_threads: Optional[int] = None,
    detected_threads: Optional[int] = None,
    threads_text: Optional[str] = None,
    device: Optional[object] = None,
    include_device: bool = False,
    include_ram_limit: bool = True,
    include_vram_limit: Optional[bool] = None,
    decode_memory: Optional[object] = None,
    working_budget: Optional[object] = None,
    runtime_extra_rows: Optional[Sequence[object]] = None,
    command_argv: Optional[Sequence[str]] = None,
    default_prog: Optional[str] = None,
    emit_command_to_log_file: bool = True,
    emit_to_stdout: bool = True,
    line_max_chars: int = 60,
    overflow_mark: str = "***",
    app_title: Optional[str] = None,
    config_title: Optional[str] = None,
    host: Optional[str] = None,
    log_logger: Optional[logging.Logger] = None,
) -> None:
    """Unified entry point for CLI CONFIG panel + `.log` command header."""
    if args is not None and hasattr(args, "verbose"):
        set_verbose_debug(bool(getattr(args, "verbose", False)))
    mod_label = canonical_module_name(module_name)
    resolved_app_title = str(app_title) if app_title else f"JanusX - {mod_label}"
    resolved_config_title = str(config_title) if config_title else f"{mod_label} CONFIG"
    resolved_host = str(host) if host else socket.gethostname()

    built_runtime: list[object] = (
        list(runtime_rows)
        if runtime_rows is not None
        else list(
            build_common_runtime_rows(
                args,
                requested_threads=requested_threads,
                using_threads=using_threads,
                detected_threads=detected_threads,
                threads_text=threads_text,
                device=device,
                include_device=include_device,
                include_ram_limit=include_ram_limit,
                include_vram_limit=include_vram_limit,
                decode_memory=decode_memory,
                working_budget=working_budget,
                extra_rows=runtime_extra_rows,
            )
        )
    )

    merged_sections: list[tuple[str, list[object]]] = []
    runtime_inserted = False
    for sec_name, sec_rows in sections:
        sec_title = str(sec_name)
        filtered_rows: list[object] = []
        for item in sec_rows:
            parsed = _normalize_config_row(item)
            if parsed is not None and parsed[1] is not None:
                filtered_rows.append(item)
        if sec_title.strip().lower() == "runtime":
            combined = list(built_runtime) + filtered_rows
            if len(combined) > 0:
                merged_sections.append(("Runtime", combined))
            runtime_inserted = True
        elif len(filtered_rows) > 0:
            merged_sections.append((sec_title, filtered_rows))

    if not runtime_inserted and len(built_runtime) > 0:
        merged_sections.append(("Runtime", built_runtime))

    footer_rows = build_common_output_rows(
        output_dir=output_dir,
        output_prefix=output_prefix,
        output_path=output_path,
        extra_rows=_resolve_output_extra_log_rows(logger, output_extra_rows),
    )

    emit_cli_configuration(
        logger,
        app_title=resolved_app_title,
        config_title=resolved_config_title,
        host=resolved_host,
        sections=merged_sections,
        footer_rows=footer_rows if len(footer_rows) > 0 else None,
        emit_to_stdout=emit_to_stdout,
        line_max_chars=line_max_chars,
        overflow_mark=overflow_mark,
        log_logger=log_logger,
    )

    file_target = log_logger if log_logger is not None else logger
    if emit_command_to_log_file:
        emit_repro_context_to_log(file_target)
        prog_name = default_prog or f"jx {mod_label.lower().replace('-', '')}"
        emit_command_to_log(
            file_target,
            default_prog=prog_name,
            argv=command_argv,
        )


def format_cli_finished_message(
    elapsed_sec: float,
    finished_unix: Optional[float] = None,
) -> str:
    """Format the canonical GWAS-style end-of-run wall time and timestamp text."""
    elapsed = max(float(elapsed_sec), 0.0)
    ts = time.time() if finished_unix is None else float(finished_unix)
    lt = time.localtime(ts)
    ts_str = (
        f"{lt.tm_year}-{lt.tm_mon}-{lt.tm_mday} "
        f"{lt.tm_hour}:{lt.tm_min}:{lt.tm_sec}"
    )
    return f"\nFinished. Total wall time: {elapsed:.2f} seconds\n{ts_str}"


def format_cli_finished_footer(
    *,
    elapsed_sec: float,
    finished_unix: Optional[float] = None,
) -> list[str]:
    """Format the standard end-of-run wall time and finish timestamp footer."""
    elapsed = max(float(elapsed_sec), 0.0)
    ts = time.time() if finished_unix is None else float(finished_unix)
    ts_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
    return [
        "",
        f"  {'Total Wall Time':<16} : {elapsed:.2f}s",
        f"  {'Finished At':<16} : {ts_str}",
        REPORT_RULE,
    ]


def emit_cli_finished_footer(
    logger: logging.Logger,
    *,
    elapsed_sec: float,
    finished_unix: Optional[float] = None,
    emit_to_stdout: bool = True,
) -> list[str]:
    """Write the standard wall-time/timestamp footer to log file (and optional stdout)."""
    lines = format_cli_finished_footer(
        elapsed_sec=elapsed_sec,
        finished_unix=finished_unix,
    )
    for line in lines:
        _emit_info_to_file_handlers(logger, line)
    if emit_to_stdout:
        msg = format_cli_finished_message(elapsed_sec, finished_unix=finished_unix)
        if stdout_is_tty():
            print_success(msg, force_color=True)
        else:
            for line in msg.split("\n"):
                _emit_info_to_stream_handlers(logger, line)
    for handler in getattr(logger, "handlers", []):
        if hasattr(handler, "_janusx_footer_emitted"):
            try:
                setattr(handler, "_janusx_footer_emitted", True)
            except Exception:
                pass
    return lines
