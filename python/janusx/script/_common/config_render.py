import logging
import os
import sys
import textwrap
from typing import Any, Optional, Sequence

from .progress import stdout_is_tty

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
    for handler in logger.handlers:
        if not isinstance(handler, logging.FileHandler):
            handler.handle(record)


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


def _wrap_config_value(value: object, *, width: int) -> list[str]:
    """Wrap a config value without losing long path-like tokens.

    Config values are displayed in a fixed-width value column.  ``textwrap``
    normally keeps long words intact, which is not useful for paths and other
    identifier-like values, so long words are deliberately split at the
    display boundary.  Existing newlines are kept as separate visual lines.
    """
    max_width = max(1, int(width))
    text = str(value)
    raw_lines = text.splitlines()
    if len(raw_lines) == 0:
        raw_lines = [""]

    wrapped: list[str] = []
    for raw_line in raw_lines:
        if raw_line == "":
            wrapped.append("")
            continue
        parts = textwrap.wrap(
            raw_line,
            width=max_width,
            break_long_words=True,
            break_on_hyphens=False,
            replace_whitespace=False,
            drop_whitespace=True,
        )
        wrapped.extend(parts or [""])

    # ``splitlines`` omits a trailing newline; retain the corresponding blank
    # continuation line so an explicitly multiline value is not silently
    # collapsed.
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


def format_config_value_for_display(key: str, value: object) -> str:
    seq_text = _format_sequence_config_value(key, value)
    if seq_text is not None:
        return seq_text
    if _is_memory_budget_key(key) and isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return f"{float(value):.2f}"
        except Exception:
            pass
    s = str(value)
    if _is_path_like_key(key) or _looks_like_unambiguous_path(s):
        return _strip_path_dirs_in_value(s)
    return s


def _format_config_value_for_display(key: str, value: object) -> str:
    return format_config_value_for_display(key, value)


def _render_rich_panel(
    *,
    app_title: str,
    config_title: str,
    host: str,
    sections: Sequence[tuple[str, Sequence[tuple[str, str]]]],
    footer_rows: Sequence[tuple[str, str]],
    key_width: int,
    line_max_chars: int,
    overflow_mark: str,
) -> int:
    if not (_HAS_RICH and stdout_is_tty()):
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

        def _kv_table(rows: Sequence[tuple[str, str]]) -> Any:
            table = Table(
                show_header=False,
                box=None,
                pad_edge=False,
                expand=False,
            )
            key_w = max(8, int(key_width))
            table.add_column(style=styles["key"], no_wrap=True, width=key_w, justify="left")
            val_max = max(1, int(line_max_chars) - key_w - 2)
            table.add_column(
                style=styles["value"],
                no_wrap=False,
                overflow="fold",
                max_width=val_max,
                justify="left",
            )
            for key, val in rows:
                key_txt = str(key)
                table.add_row(Text(key_txt), Text(str(val)))
            return table

        # Rich handles wrapping of these text elements itself.  Do not inject
        # the historical ``***`` overflow marker into the visible config.
        app_title_txt = str(app_title)
        host_txt = f"Host: {host}"
        panel_title_txt = str(config_title)
        parts: list[Any] = [
            Text(app_title_txt, style=styles["title"]),
            Text(host_txt),
            Text(""),
        ]
        for sec_name, sec_rows in sections:
            parts.append(Text(str(sec_name), style=styles["section"]))
            parts.append(_kv_table(sec_rows))
            parts.append(Text(""))

        if len(footer_rows) > 0:
            parts.append(Text("Output", style=styles["section"]))
            parts.append(_kv_table(footer_rows))

        console = Console(markup=False)
        panel = Panel(
            Group(*parts),
            title=Text(panel_title_txt),
            border_style=styles["border"],
            expand=False,
        )
        panel_width = int(max(1, Measurement.get(console, console.options, panel).maximum))
        console.print(panel)
        return panel_width
    except Exception:
        return 0


def emit_cli_configuration(
    logger: logging.Logger,
    *,
    app_title: str,
    config_title: str,
    host: str,
    sections: Sequence[tuple[str, Sequence[tuple[str, object]]]],
    footer_rows: Optional[Sequence[tuple[str, object]]] = None,
    emit_to_stdout: bool = True,
    line_max_chars: int = 60,
    overflow_mark: str = "***",
) -> None:
    def _dedupe_rows(rows: Sequence[tuple[str, object]]) -> list[tuple[str, object]]:
        out: list[tuple[str, object]] = []
        seen: set[tuple[str, str]] = set()
        for key, val in rows:
            pair = (str(key), str(val))
            if pair in seen:
                continue
            seen.add(pair)
            out.append((str(key), val))
        return out

    sec_norm: list[tuple[str, list[tuple[str, str]]]] = []
    for sec_name, sec_rows in sections:
        sec_rows = _dedupe_rows(sec_rows)
        rows_str = [
            (str(k), _format_config_value_for_display(str(k), v))
            for k, v in sec_rows
        ]
        if len(rows_str) > 0:
            sec_norm.append((str(sec_name), rows_str))

    footer_norm = [
        (str(k), _format_config_value_for_display(str(k), v))
        for k, v in (footer_rows or [])
    ]
    key_width = 8
    for _, rows in sec_norm:
        for k, _ in rows:
            key_width = max(key_width, len(str(k)))
    for k, _ in footer_norm:
        key_width = max(key_width, len(str(k)))

    def _fmt_kv(key: str, val: str, *, truncate: bool) -> list[str]:
        pad = max(1, key_width - len(key))
        prefix = f"  {key}:{' ' * pad}"
        if not truncate:
            return [prefix + val]

        value_width = max(1, int(line_max_chars) - len(prefix))
        value_lines = _wrap_config_value(val, width=value_width)
        continuation_prefix = " " * len(prefix)
        return [
            (prefix if index == 0 else continuation_prefix) + value_line
            for index, value_line in enumerate(value_lines)
        ]

    divider_full = "*" * 60
    divider_terminal = "*" * max(1, int(line_max_chars))

    full_lines: list[str] = [divider_full, str(config_title), divider_full]
    terminal_lines: list[str] = [divider_terminal, str(config_title), divider_terminal]
    for sec_name, sec_rows in sec_norm:
        full_lines.append(f"{sec_name}:")
        terminal_lines.append(f"{sec_name}:")
        for key, val in sec_rows:
            full_lines.extend(_fmt_kv(key, val, truncate=False))
            terminal_lines.extend(_fmt_kv(key, val, truncate=True))
    if len(footer_norm) > 0:
        full_lines.append("Output:")
        terminal_lines.append("Output:")
        for key, val in footer_norm:
            full_lines.extend(_fmt_kv(key, val, truncate=False))
            terminal_lines.extend(_fmt_kv(key, val, truncate=True))
    full_lines.append(divider_full + "\n")
    terminal_lines.append(divider_terminal + "\n")

    if bool(emit_to_stdout):
        rich_panel_width = _render_rich_panel(
            app_title=str(app_title),
            config_title=str(config_title),
            host=str(host),
            sections=sec_norm,
            footer_rows=footer_norm,
            key_width=key_width,
            line_max_chars=line_max_chars,
            overflow_mark=overflow_mark,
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
            _emit_info_to_stream_handlers(logger, f"Host: {host}\n")
            for line in terminal_lines:
                _emit_info_to_stream_handlers(logger, line)

    _emit_info_to_file_handlers(logger, str(app_title))
    _emit_info_to_file_handlers(logger, f"Host: {host}\n")
    for line in full_lines:
        _emit_info_to_file_handlers(logger, line)
