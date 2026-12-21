"""
Unified CLI color theme and terminal background detection for JanusX.

Provides a single source of truth for Rich styles and ANSI escape sequences
across top-level ``jx`` help/flags, per-module ``jx <module> -h`` help, and
configuration panels so dark and light terminals remain legible without
per-module color drift.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any

_ANSI_RESET = "\033[0m"

__all__ = [
    "CliTheme",
    "colors_enabled",
    "get_cli_theme",
    "is_light_terminal",
    "make_rich_console",
    "style_ansi",
]


def is_light_terminal() -> bool:
    """
    Best-effort light-background terminal detection.

    Priority:
    1) Explicit override via ``JANUSX_TERM_BG=light|dark``
    2) ``COLORFGBG`` (last numeric token >= 7 treated as light background)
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
            return bool(bg >= 7)

    return False


def colors_enabled(stream: Any = None) -> bool:
    """Return True when ANSI color output is appropriate for *stream*."""
    if os.environ.get("NO_COLOR"):
        return False
    if str(os.environ.get("TERM", "")).strip().lower() == "dumb":
        return False
    target = sys.stdout if stream is None else stream
    return bool(getattr(target, "isatty", lambda: False)())


@dataclass(frozen=True)
class CliTheme:
    """Semantic Rich style tokens and matching ANSI prefixes for CLI rendering."""

    # Rich style names use 256-color mid-tone palettes (immune to terminals'
    # "bold uses bright colors" neon shift) so both dark and white backgrounds
    # remain legible even when COLORFGBG is unset. Body text always uses
    # "default" to inherit the terminal foreground.
    text: str
    title: str
    brand: str
    brand_border: str
    accent: str
    accent_border: str
    group: str
    group_border: str
    key: str
    section: str
    error: str
    warning: str
    # Matching ANSI escape prefixes for non-Rich renderers (e.g. argparse).
    ansi_accent: str
    ansi_brand: str
    ansi_key: str
    ansi_error: str
    ansi_warning: str


_DARK_THEME = CliTheme(
    text="default",
    title="bold",
    brand="bold spring_green4",
    brand_border="spring_green4",
    accent="bold orange3",
    accent_border="orange3",
    group="bold dodger_blue2",
    group_border="dodger_blue2",
    key="bold dark_cyan",
    section="bold dark_cyan",
    error="bold red3",
    warning="bold orange3",
    ansi_accent="\033[1;38;5;172m",
    ansi_brand="\033[1;38;5;29m",
    ansi_key="\033[1;38;5;36m",
    ansi_error="\033[1;38;5;160m",
    ansi_warning="\033[1;38;5;172m",
)

_LIGHT_THEME = CliTheme(
    text="default",
    title="bold",
    brand="bold green4",
    brand_border="dodger_blue3",
    accent="bold dark_orange3",
    accent_border="dark_orange3",
    group="bold dodger_blue3",
    group_border="dodger_blue3",
    key="bold dodger_blue3",
    section="bold dodger_blue3",
    error="bold red3",
    warning="bold dark_orange3",
    ansi_accent="\033[1;38;5;166m",
    ansi_brand="\033[1;38;5;28m",
    ansi_key="\033[1;38;5;26m",
    ansi_error="\033[1;38;5;160m",
    ansi_warning="\033[1;38;5;166m",
)


def get_cli_theme(*, light: bool | None = None) -> CliTheme:
    """Return the active semantic CLI theme for dark or light terminals."""
    use_light = is_light_terminal() if light is None else bool(light)
    return _LIGHT_THEME if use_light else _DARK_THEME


def make_rich_console(*, file: Any = None, markup: bool = True) -> Any:
    """Create a Rich Console that strictly honors ``NO_COLOR`` and ``TERM=dumb``."""
    from rich.console import Console

    class _JanusXConsole(Console):
        def on_broken_pipe(self) -> None:
            if self.file is sys.stdout:
                try:
                    devnull = os.open(os.devnull, os.O_WRONLY)
                    os.dup2(devnull, sys.stdout.fileno())
                    os.close(devnull)
                except Exception:
                    pass
            raise SystemExit(0)

    target = sys.stdout if file is None else file
    if not colors_enabled(target):
        return _JanusXConsole(
            file=target,
            markup=markup,
            no_color=True,
            highlight=False,
            force_terminal=False,
        )
    return _JanusXConsole(file=target, markup=markup)


def style_ansi(
    role: str,
    text: str,
    *,
    stream: Any = None,
    light: bool | None = None,
) -> str:
    """Wrap *text* in the ANSI sequence for *role* when *stream* supports color."""
    if not colors_enabled(stream):
        return text
    theme = get_cli_theme(light=light)
    prefix = getattr(theme, f"ansi_{role}", "")
    if not prefix:
        return text
    return f"{prefix}{text}{_ANSI_RESET}"
