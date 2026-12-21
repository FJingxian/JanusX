"""
Core CLI parser and help-formatting utilities for JanusX entrypoints.
"""

from __future__ import annotations

import argparse
import inspect
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path
from typing import Any, Sequence

from .cli_theme import colors_enabled, style_ansi

_CITATION_URL = "https://github.com/FJingxian/JanusX/"
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_USAGE_FLAG_RE = re.compile(r"(?<=[\[\s|(])(?:--[A-Za-z0-9][A-Za-z0-9_-]*|-[A-Za-z][A-Za-z0-9_-]*)(?=$|[\]\s|)=,])")
_EXAMPLE_CMD_RE = re.compile(r"^(\s*)(jx(?:\s+[A-Za-z0-9_-]+)?)(?=$|\s)")
_EXAMPLE_FLAG_RE = re.compile(r"(?<=\s)(?:--[A-Za-z0-9][A-Za-z0-9_-]*|-[A-Za-z][A-Za-z0-9_-]*)(?=$|\s|=)")

__all__ = [
    "CliArgumentParser",
    "cli_help_formatter",
    "format_cli_error",
    "minimal_help_epilog",
    "print_cli_error",
    "silence_broken_pipe",
]


def format_cli_error(
    message: str,
    *,
    hint: str | None = None,
    stream: Any = None,
) -> str:
    """Format a standardized CLI error (and optional hint) using the active theme."""
    target = sys.stderr if stream is None else stream
    prefix = style_ansi("error", "Error:", stream=target)
    lines = [f"{prefix} {str(message).strip()}"]
    if hint and str(hint).strip():
        hint_prefix = style_ansi("warning", "Hint:", stream=target)
        lines.append(f"{hint_prefix}  {str(hint).strip()}")
    return "\n".join(lines)


def print_cli_error(
    message: str,
    *,
    hint: str | None = None,
    stream: Any = None,
) -> None:
    """Print a standardized CLI error (and optional hint) to stderr."""
    target = sys.stderr if stream is None else stream
    try:
        print(format_cli_error(message, hint=hint, stream=target), file=target, flush=True)
    except BrokenPipeError:
        pass


def silence_broken_pipe() -> None:
    """Redirect stdout to /dev/null so interpreter shutdown does not exit 120."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except Exception:
        pass


def _heading_orange(text: str) -> str:
    return style_ansi("accent", text)


def _format_help_group_name(text: str) -> str:
    """
    Title-case plain argparse headings while preserving acronym-heavy tokens.

    Examples:
      required gwas input -> Required Gwas Input
      Required GWAS Input -> Required GWAS Input
      LDBlock Plot -> LDBlock Plot
      Q-Q Plot -> Q-Q Plot
    """

    def _format_token(token: str) -> str:
        if token == "":
            return token
        if any(ch.isupper() for ch in token[1:]) or token.isupper() or any(ch.isdigit() for ch in token):
            return token
        if "-" in token:
            return "-".join(_format_token(part) for part in token.split("-"))
        return token[:1].upper() + token[1:]

    return " ".join(_format_token(part) for part in str(text).split(" "))


def _colorize_action_header(action: argparse.Action, plain_header: str) -> str:
    if not plain_header or not colors_enabled():
        return plain_header
    option_strings = getattr(action, "option_strings", None)
    if not option_strings:
        return style_ansi("key", plain_header)
    ordered = sorted((str(opt) for opt in option_strings if opt), key=len, reverse=True)
    if not ordered:
        return plain_header
    pattern = re.compile(
        r"(?:(?<=^)|(?<=[\s,]))(?:" + "|".join(re.escape(opt) for opt in ordered) + r")(?:(?=$)|(?=[\s,=]))"
    )
    return pattern.sub(lambda m: style_ansi("key", m.group(0)), plain_header)


def _colorize_example_line(line: str) -> str:
    if not line.strip() or "\x1b[" in line or not colors_enabled():
        return line
    m = _EXAMPLE_CMD_RE.match(line)
    if m:
        lead, cmd = m.group(1), m.group(2)
        rest = _EXAMPLE_FLAG_RE.sub(lambda fm: style_ansi("key", fm.group(0)), line[m.end():])
        return f"{lead}{style_ansi('brand', cmd)}{rest}"
    return _EXAMPLE_FLAG_RE.sub(lambda fm: style_ansi("key", fm.group(0)), line)


def cli_help_formatter() -> type[argparse.HelpFormatter]:
    term_width = max(40, int(shutil.get_terminal_size((100, 20)).columns))
    help_pos = min(32, max(20, term_width // 3))

    class _Formatter(argparse.RawDescriptionHelpFormatter):
        def __init__(self, prog: str) -> None:
            super().__init__(prog, width=term_width, max_help_position=help_pos)

        def start_section(self, heading: str | None) -> None:
            if heading is not None and heading is not argparse.SUPPRESS:
                heading = _heading_orange(_format_help_group_name(heading))
            super().start_section(heading)

        def _format_usage(
            self,
            usage: str | None,
            actions: Sequence[argparse.Action],
            groups: Sequence[argparse._MutuallyExclusiveGroup],
            prefix: str | None,
        ) -> str:
            formatted = super()._format_usage(usage, actions, groups, prefix)
            if not colors_enabled() or "\x1b[" in formatted:
                return formatted
            usage_prefix = "usage: " if prefix is None else str(prefix)
            if not formatted.startswith(usage_prefix):
                return formatted
            body = formatted[len(usage_prefix):]
            label = usage_prefix.rstrip()
            trail = usage_prefix[len(label):]
            styled_prefix = f"{style_ansi('accent', label)}{trail}" if label else usage_prefix
            prog = str(self._prog)
            if prog and body.startswith(prog):
                rest = _USAGE_FLAG_RE.sub(lambda m: style_ansi("key", m.group(0)), body[len(prog):])
                return f"{styled_prefix}{style_ansi('brand', prog)}{rest}"
            rest = _USAGE_FLAG_RE.sub(lambda m: style_ansi("key", m.group(0)), body)
            return f"{styled_prefix}{rest}"

        def _format_action(self, action: argparse.Action) -> str:
            formatted = super()._format_action(action)
            if not colors_enabled():
                return formatted
            plain_header = self._format_action_invocation(action)
            if not plain_header or "\x1b[" in plain_header:
                return formatted
            colored_header = _colorize_action_header(action, plain_header)
            if colored_header != plain_header:
                formatted = formatted.replace(plain_header, colored_header, 1)
            return formatted

        def _fill_text(self, text: str, width: int, indent: str) -> str:
            max_w = max(20, int(width))
            out_lines: list[str] = []
            in_examples = False
            for raw_line in text.splitlines():
                plain_stripped = _ANSI_RE.sub("", raw_line).strip()
                if not plain_stripped:
                    in_examples = False
                    out_lines.append("")
                    continue
                if plain_stripped == "Examples:":
                    in_examples = True
                    out_lines.append(f"{indent}{raw_line}")
                    continue
                if plain_stripped.endswith(":") and not raw_line.startswith(" "):
                    in_examples = False
                plain = _ANSI_RE.sub("", raw_line)
                if len(indent) + len(plain) <= max_w or "\x1b[" in raw_line:
                    line = f"{indent}{raw_line}"
                    out_lines.append(_colorize_example_line(line) if in_examples else line)
                    continue
                lead_len = len(raw_line) - len(raw_line.lstrip(" "))
                lead_ws = raw_line[:lead_len]
                body = raw_line[lead_len:]
                initial = f"{indent}{lead_ws}"
                if body.startswith("jx ") or body.startswith(("- ", "* ", "• ")):
                    subsequent = initial + "  "
                else:
                    subsequent = initial
                wrapped = textwrap.wrap(
                    body,
                    width=max_w,
                    initial_indent=initial,
                    subsequent_indent=subsequent,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
                lines_to_add = wrapped if wrapped else [f"{indent}{raw_line}"]
                if in_examples:
                    lines_to_add = [_colorize_example_line(item) for item in lines_to_add]
                out_lines.extend(lines_to_add)
            return "\n".join(out_lines)

    return _Formatter


def _is_tilde_home_path(text: str) -> bool:
    return text == "~" or text.startswith("~/") or text.startswith("~\\")


def _expand_tilde_value(value: Any) -> Any:
    """Expand leading ``~``/``~/`` home paths while preserving ``~cache`` filenames."""
    if isinstance(value, str):
        if _is_tilde_home_path(value):
            from .pathcheck import safe_expanduser
            return str(safe_expanduser(value))
        return value
    if isinstance(value, Path):
        if _is_tilde_home_path(str(value)):
            from .pathcheck import safe_expanduser
            return safe_expanduser(value)
        return value
    if isinstance(value, list):
        expanded_list = [_expand_tilde_value(item) for item in value]
        if any(a is not b for a, b in zip(expanded_list, value)):
            return expanded_list
        return value
    if isinstance(value, tuple):
        expanded_tuple = tuple(_expand_tilde_value(item) for item in value)
        if any(a is not b for a, b in zip(expanded_tuple, value)):
            return expanded_tuple
        return value
    return value


class CliArgumentParser(argparse.ArgumentParser):
    """
    Keep argparse usage formatting, standardize error line as ``Error: <message>``,
    expand leading ``~`` / ``~/`` home paths across parsed CLI arguments, and
    enforce unified ``-o/--out`` output-prefix semantics at parse time.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        kwargs.setdefault("formatter_class", cli_help_formatter())
        if "color" in inspect.signature(argparse.ArgumentParser.__init__).parameters:
            kwargs.setdefault("color", False)
        super().__init__(*args, **kwargs)

    def _get_option_tuples(self, option_string):
        options = super()._get_option_tuples(option_string)
        if self.allow_abbrev or option_string.startswith("--"):
            return options
        # argparse's allow_abbrev=False only covers double-dash options.
        # Reject a prefix of a long single-dash option even if argparse could
        # reinterpret it as a short option with an attached value (-pre as
        # -p ref). Keep unambiguous short forms such as -t8.
        if any(len(item[1]) > 2 and item[1].startswith(option_string) for item in options):
            return []
        return [
            item for item in options
            if len(item[1]) <= 2 or option_string.startswith(item[1] + "=")
        ]

    def parse_known_args(self, args=None, namespace=None):
        raw_argv = list(sys.argv[1:] if args is None else args)
        parsed, extras = super().parse_known_args(args, namespace)
        for key, val in vars(parsed).items():
            expanded = _expand_tilde_value(val)
            if expanded is not val:
                setattr(parsed, key, expanded)
        out_val = getattr(parsed, "out", None)
        if isinstance(out_val, str):
            from .outprefix import option_present, validate_output_prefix_arg

            # argparse accepts compact short options such as -oresults.  Do
            # not confuse them with registered single-dash options such as
            # -only-phase or -overlap.
            before_separator = raw_argv[:raw_argv.index("--")] if "--" in raw_argv else raw_argv
            short_out = self._option_string_actions.get("-o")
            compact_out = bool(short_out and short_out.dest == "out") and any(
                isinstance(tok, str)
                and tok.startswith("-o")
                and len(tok) > 2
                and tok.split("=", 1)[0] not in self._option_string_actions
                for tok in before_separator
            )
            parsed._out_was_explicit = option_present(before_separator, "-o", "--out") or compact_out
            parsed._prefix_was_explicit = option_present(before_separator, "-prefix", "--prefix")
            if parsed._out_was_explicit and not parsed._prefix_was_explicit:
                try:
                    validate_output_prefix_arg(out_val)
                except ValueError as exc:
                    self.error(str(exc))
        return parsed, extras

    def print_help(self, file=None):
        target = sys.stdout if file is None else file
        try:
            super().print_help(target)
            target.flush()
        except BrokenPipeError:
            if target is sys.stdout:
                silence_broken_pipe()
            raise SystemExit(0)

    def error(self, message):
        prog = str(self.prog or "jx").strip()
        help_flag = "-help" if prog == "jx view" else "-h"
        msg = format_cli_error(
            str(message),
            hint=f"Run '{prog} {help_flag}' for usage and available options.",
            stream=sys.stderr,
        )
        self.exit(2, f"{msg}\n")


def minimal_help_epilog(examples: Sequence[str]) -> str:
    lines = [_heading_orange("Examples:")]
    for ex in examples:
        lines.append(f"  {str(ex)}")
    lines.append("")
    lines.append(_heading_orange("Citation:"))
    lines.append(f"  {_CITATION_URL}")
    return "\n".join(lines)
