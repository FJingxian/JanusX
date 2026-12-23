#!/user/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

'''
Usage:
    jx <module> [options]

Options:
    -h, --help             Show this help message
    -v, --version          Show version/build information
    -device, --device      Inspect available CPU / GPU / NPU compute devices

Modules:
    Genome-wide Association Studies (GWAS):
    gwas          Run genome-wide association analysis
    postgwas      Post-process GWAS results and downstream plots

    Genomic Selection (GS):
    gs            Genomic prediction and model-based selection
    postgs        Summarize and visualize GS results

    Epistasis Association:
    garfield      Random-forest based marker-trait association
    postgarfield  Post-process GARFIELD results and downstream plots
    ct            Test cis/trans effects for nearby phased variant pairs

    K-mer:
    kmer          Native Rust k-mer counting (k <= 31) into .jxk
    kmerge        Merge multi-sample .jxk databases into PLINK 2 pfile
    kstats        Compute pairwise .jxk k-mer statistics

    Population Analysis:
    adamixture    Population structure inference via ADAMIXTURE
    fst           Compute windowed population FST
    xpclr         Compute windowed XP-CLR selection scan

    Utility:
    grm           Build genomic relationship matrix
    pca           Principal component analysis for population structure
    gstats        Genotype basic statistics and LD score
    reml          Estimate broad/narrow heritability and BLUE by REML
    gformat       Convert genotype files across plink/vcf/txt/npy
    gmerge        Merge genotype/variant tables
    imp           Windowed genotype phasing and reference imputation
    ibd           Whole-chromosome PBWT IBD segmentation and ancestry painting
    postibd       Post-process .jhibd ancestry archives and render diagnostic plots
'''
import sys
import subprocess
import importlib
import logging
import os
import re
import shutil
import difflib
import textwrap
from datetime import date
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
from rich import box
from rich.console import Group
from rich.markup import escape as _rich_escape
from rich.panel import Panel
from rich.text import Text
from janusx._optional_deps import format_missing_dependency_for_module
import traceback
from ._common.cli_core import print_cli_error, silence_broken_pipe
from ._common.cli_theme import get_cli_theme, make_rich_console
from ._common.interrupt import install_interrupt_handlers, force_exit
from ._common.threads import apply_outer_thread_cap, detect_effective_threads
try:
    v = version("janusx")
except PackageNotFoundError:
    v = "0.0.0"


def _get_console():
    return make_rich_console()


def _handle_broken_pipe() -> None:
    silence_broken_pipe()
    raise SystemExit(0)


def _flush_stdout_safely() -> None:
    try:
        sys.stdout.flush()
    except BrokenPipeError:
        _handle_broken_pipe()
_CLI_HELP_MAX_WIDTH = 100
_CLI_HELP_KEY_WIDTH = 18
_CLI_HELP_GAP = 2

__BUILD_DATE_FALLBACK__ = "2026-12-16"
_BUILD_INFO_CACHE: tuple[str, str] | None = None


def _git_stdout(repo_root: Path, args: list[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def _is_valid_build_field(value: str) -> bool:
    s = str(value or "").strip()
    return bool(s) and s.lower() != "unknown"


def _resolve_build_info() -> tuple[str, str]:
    """
    Resolve (build_date, git_short_hash) as an atomic pair from a single source.
    Preference order:
      1) compile-time metadata embedded in the native Rust extension
      2) own local git repository HEAD (only when show-toplevel == repo_root)
      3) explicit ("unknown", "unknown") marker
    """
    global _BUILD_INFO_CACHE
    if _BUILD_INFO_CACHE is not None:
        return _BUILD_INFO_CACHE

    try:
        from janusx import janusx as _native_jx

        probe = getattr(_native_jx, "build_info", None)
        if callable(probe):
            native_date, native_hash = probe()
            nd = str(native_date or "").strip()
            nh = str(native_hash or "").strip().lower()
            if _is_valid_build_field(nd) and _is_valid_build_field(nh):
                _BUILD_INFO_CACHE = (nd, nh[:7])
                return _BUILD_INFO_CACHE
    except Exception:
        pass

    repo_root = Path(__file__).resolve().parents[3]
    top = _git_stdout(repo_root, ["rev-parse", "--show-toplevel"])
    if top and Path(top).resolve() == repo_root.resolve():
        git_date = _git_stdout(repo_root, ["log", "-1", "--format=%cs"])
        git_full = _git_stdout(repo_root, ["rev-parse", "HEAD"])
        if git_date and git_full and len(git_full) >= 7:
            _BUILD_INFO_CACHE = (git_date, git_full[:7].lower())
            return _BUILD_INFO_CACHE

    _BUILD_INFO_CACHE = ("unknown", "unknown")
    return _BUILD_INFO_CACHE


def _format_version_text() -> str:
    build_date, git_hash = _resolve_build_info()
    build_line = f"Build: {build_date} ({git_hash})" if git_hash else f"Build: {build_date}"
    return (
        f"JanusX v{v} by Jingxian FU, Huazhong Agricultural University\n"
        "Please report issues to <fujingxian@webmail.hzau.edu.cn>\n"
        f"{build_line}\n"
    )


def __getattr__(name: str) -> str:
    if name == "__version__":
        return _format_version_text()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__logo__ = r'''
       _                      __   __
      | |                     \ \ / /
      | | __ _ _ __  _   _ ___ \ V / 
  _   | |/ _` | '_ \| | | / __| > <  
 | |__| | (_| | | | | |_| \__ \/ . \ 
  \____/ \__,_|_| |_|\__,_|___/_/ \_\ Tools for GWAS and GS
  ---------------------------------------------------------
'''
_CLI_FLAGS = [
    ("-h, --help", "Show this help message"),
    ("-v, --version", "Show version/build information"),
    ("-device, --device", "Inspect available CPU / GPU / NPU compute devices"),
]
_CLI_MODULE_SECTIONS = [
    (
        "Genome-wide Association Studies (GWAS)",
        [
            ("gwas", "Run genome-wide association analysis"),
            ("postgwas", "Post-process GWAS results and downstream plots"),
        ],
    ),
    (
        "Genomic Selection (GS)",
        [
            ("gs", "Genomic prediction and model-based selection"),
            ("postgs", "Summarize and visualize GS results"),
        ],
    ),
    (
        "Epistasis Association",
        [
            ("garfield", "Random-forest based marker-trait association"),
            ("postgarfield", "Post-process GARFIELD results and downstream plots"),
            ("ct", "Test cis/trans effects for nearby phased variant pairs"),
        ],
    ),
    (
        "K-mer",
        [
            ("kmer", "Native Rust k-mer counting (k <= 31) into .jxk"),
            ("kmerge", "Merge multi-sample .jxk databases into PLINK 2 pfile"),
            ("kstats", "Compute pairwise .jxk k-mer statistics"),
        ],
    ),
    (
        "Population Analysis",
        [
            ("adamixture", "Population structure inference via ADAMIXTURE"),
            ("fst", "Compute windowed population FST"),
            ("xpclr", "Compute windowed XP-CLR selection scan"),
        ],
    ),
    (
        "Utility",
        [
            ("grm", "Build genomic relationship matrix"),
            ("pca", "Principal component analysis for population structure"),
            ("gstats", "Genotype basic statistics and LD score"),
            ("reml", "Estimate broad/narrow heritability and BLUE by REML"),
            ("gformat", "Convert genotype files across plink/vcf/txt/npy"),
            ("gmerge", "Merge genotype/variant tables"),
            ("imp", "Windowed genotype phasing and reference imputation"),
            ("ibd", "Whole-chromosome PBWT IBD segmentation and ancestry painting"),
            ("postibd", "Post-process .jhibd ancestry archives and render diagnostic plots"),
            ("hybrid", "Generate hybrid genotypes from parent samples"),
            ("postbsa", "Process and plot bulked-segregant analysis results"),
            ("refcheck", "Check reference citations"),
            ("sim", "Simulate genotype and phenotype datasets"),
            ("simulation", "Simulate phenotypes from existing genotypes"),
            ("view", "Inspect genotype matrix files"),
        ],
    ),
]

_MODULE_NAMES = [
    "gwas", "ct", "postgwas", "postgarfield", "postbsa", "postibd",
    "garfield", "grm", "pca", "gstats", "gs", "reml", "postgs",
    "sim", "simulation", "adamixture", "fst", "xpclr", "gformat", "gmerge", "imp", "ibd", "hybrid",
    "kmer", "kmerge", "kstats", "view", "refcheck",
]
_SCRIPT_MODULE_ALIASES = {
    # Keep CLI surface stable (`jx gwas` / `jx gs`) while routing heavy
    # implementations to workflow modules.
    "gwas": "janusx.assoc.workflow",
    "gs": "janusx.gs.workflow",
}
_LAUNCHER_ONLY_FLAGS = {
    "-update", "--update",
    "-clean", "--clean",
    "-list", "--list",
    "-upgrade", "--upgrade",
    "-uninstall", "--uninstall",
}
_LAUNCHER_ONLY_MODULES = set()

_THREAD_FLAG_ALIASES = ("-t", "--thread", "--threads", "-threads")
_DEVICE_FLAG_ALIASES = ("-device", "--device")


def _parse_cli_device_value(argv_tail: list[str]) -> str | None:
    """
    Best-effort parse for `-device` / `--device` before heavy module imports.
    """
    if len(argv_tail) == 0:
        return None

    value = None
    for i, tok in enumerate(argv_tail):
        t = str(tok).strip()
        if t == "--":
            break
        for alias in _DEVICE_FLAG_ALIASES:
            prefix = f"{alias}="
            if t.startswith(prefix):
                raw = t[len(prefix):].strip()
                value = raw
        if t in _DEVICE_FLAG_ALIASES:
            if i + 1 >= len(argv_tail):
                return None
            raw = str(argv_tail[i + 1]).strip()
            value = raw
    return value


def _apply_early_device_env_from_cli(argv_tail: list[str]) -> None:
    """
    Pre-apply device env vars before importing Rust/NumPy modules so
    OnceLock GPU initialization sees the requested device.
    """
    raw = _parse_cli_device_value(argv_tail)
    if raw is None:
        return
    from ._common.cli_args import apply_device_env

    try:
        apply_device_env(raw, validate=False)
    except ValueError:
        # Let target module's argparse/validation surface the user-facing error.
        pass


def _parse_cli_thread_value(argv_tail: list[str]) -> int | None:
    """
    Best-effort parse for common thread flags before heavy module imports.

    Supported forms:
      - `-t 16`
      - `--thread 16`
      - `--threads=16`
      - `-threads=16`
    """
    if len(argv_tail) == 0:
        return None

    for i, tok in enumerate(argv_tail):
        t = str(tok).strip()
        if t == "":
            continue

        # key=value forms
        for alias in _THREAD_FLAG_ALIASES:
            prefix = f"{alias}="
            if t.startswith(prefix):
                raw = t[len(prefix):].strip()
                try:
                    v = int(raw)
                except Exception:
                    return None
                return v if v > 0 else None

        # separated forms: --thread 16
        if t in _THREAD_FLAG_ALIASES:
            if i + 1 >= len(argv_tail):
                return None
            raw = str(argv_tail[i + 1]).strip()
            # Accept plain positive integer only for early env config.
            if re.fullmatch(r"[+]?\d+", raw) is None:
                return None
            v = int(raw)
            return v if v > 0 else None
    return None


_BAYES_GS_FLAGS = {
    "-bayesa",
    "--bayesa",
    "-bayesb",
    "--bayesb",
    "-bayesc",
    "--bayesc",
    "-bayesr",
    "--bayesr",
}


def _argv_requests_bayesian_gs(argv_tail: list[str]) -> bool:
    for tok in argv_tail:
        low = str(tok).strip().lower()
        if low in _BAYES_GS_FLAGS:
            return True
        if "=" in low and low.split("=", 1)[0] in _BAYES_GS_FLAGS:
            return True
    return False


def _apply_early_thread_env_from_cli(module_name: str, argv_tail: list[str]) -> None:
    """
    Pre-apply thread env vars before loading target submodule.

    This helps BLAS backends (especially Accelerate on macOS) pick up user
    thread limits before NumPy/SciPy are imported in submodule top-level code.
    """
    t = _parse_cli_thread_value(argv_tail)
    if t is None:
        # Important for macOS Accelerate: set thread env before NumPy/SciPy import
        # even when user does not pass -t explicitly.
        try:
            t = int(detect_effective_threads())
        except Exception:
            t = 1
    t = max(1, int(t))
    if (
        str(module_name).strip().lower() == "gs"
        and _argv_requests_bayesian_gs(argv_tail)
    ):
        # Bayesian GS kernels already parallelize across markers with Rayon.
        # Letting OpenMP/BLAS also fan out to `-t` threads oversubscribes the
        # process (and can trip login-node CPU guards or slow sampling down).
        # Keep the marker-level worker count at -t, but cap BLAS/OpenMP at 1.
        from ._common.threads import apply_blas_thread_env

        apply_blas_thread_env(1, set_jx_threads=False, set_max_keys=True)
        text = str(int(t))
        os.environ["JX_THREADS"] = text
        os.environ["RAYON_NUM_THREADS"] = text
        os.environ["JX_MLM_RUST_THREADS"] = text
        return
    _ = apply_outer_thread_cap(
        t,
        set_jx_threads=True,
        set_max_keys=True,
        sync_rust_blas=False,
    )

def _load_script_module(name: str):
    target = _SCRIPT_MODULE_ALIASES.get(str(name), str(name))
    if str(target).startswith("janusx."):
        return importlib.import_module(str(target))
    return importlib.import_module(f"janusx.script.{target}")


def _suggest_module_names(name: str, limit: int = 1) -> list[str]:
    query = str(name).strip().lower()
    if query == "":
        return []

    candidates = sorted(set(_MODULE_NAMES))
    lowered = {candidate.lower(): candidate for candidate in candidates}
    matches = difflib.get_close_matches(query, list(lowered.keys()), n=max(1, int(limit)), cutoff=0.5)
    return [lowered[match] for match in matches]


def _print_unknown_module_error(module_name: str) -> None:
    suggestions = _suggest_module_names(module_name)
    hint = (
        f"Did you mean 'jx {suggestions[0]}'? Run 'jx -h' to list all modules."
        if len(suggestions) == 1
        else "Run 'jx -h' to list all available modules."
    )
    print_cli_error(
        f"'{module_name}' is not a recognized JanusX module.",
        hint=hint,
    )


def _render_logo() -> Panel:
    theme = get_cli_theme()
    logo = Text(__logo__.strip("\n"), style=theme.brand)
    return Panel.fit(logo, border_style=theme.brand_border, padding=(0, 1))


def _help_panel_width() -> int:
    try:
        width = int(_get_console().size.width)
    except Exception:
        width = _CLI_HELP_MAX_WIDTH
    if width <= 0:
        return _CLI_HELP_MAX_WIDTH
    return min(width, _CLI_HELP_MAX_WIDTH)


def _help_content_width() -> int:
    return max(20, _help_panel_width() - 4)


def _render_help_header() -> Panel:
    theme = get_cli_theme()
    build_date, _ = _resolve_build_info()
    title = Text(f"JanusX (v{v}  {build_date})", style=theme.brand, justify="center")
    return Panel(
        title,
        border_style=theme.brand_border,
        box=box.ROUNDED,
        padding=(0, 1),
        width=_help_panel_width(),
    )


def _render_help_text(
    rows: list[tuple[str, str]],
    *,
    key_style: str | None = None,
    desc_style: str | None = None,
    first_key_style: str | None = None,
    first_desc_style: str | None = None,
) -> Text:
    theme = get_cli_theme()
    resolved_key_style = theme.key if key_style is None else key_style
    resolved_desc_style = theme.text if desc_style is None else desc_style
    text = Text()
    content_width = _help_content_width()
    key_width = int(_CLI_HELP_KEY_WIDTH)
    gap = " " * int(_CLI_HELP_GAP)
    desc_width = max(10, content_width - key_width - len(gap))
    for idx, (key_raw, desc_raw) in enumerate(rows):
        key = str(key_raw)
        desc = str(desc_raw)
        key_row_style = first_key_style if idx == 0 and first_key_style is not None else resolved_key_style
        desc_row_style = first_desc_style if idx == 0 and first_desc_style is not None else resolved_desc_style
        wrapped = textwrap.wrap(
            desc,
            width=desc_width,
            break_long_words=False,
            break_on_hyphens=False,
        ) or [""]
        for line_idx, line in enumerate(wrapped):
            line_key = key if line_idx == 0 else ""
            text.append(f"{line_key:<{key_width}}", style=key_row_style if line_idx == 0 else "")
            text.append(gap)
            text.append(line, style=desc_row_style)
            if not (idx == len(rows) - 1 and line_idx == len(wrapped) - 1):
                text.append("\n")
    return text


def _render_module_section(title: str, rows: list[tuple[str, str]]) -> Panel:
    theme = get_cli_theme()
    return Panel(
        _render_help_text([(str(key), str(desc)) for key, desc in rows]),
        title=f"[{theme.group}]{title}[/{theme.group}]",
        title_align="left",
        border_style=theme.group_border,
        box=box.ROUNDED,
        padding=(0, 1),
        width=_help_panel_width(),
    )


def _print_cli_help() -> None:
    theme = get_cli_theme()
    parts: list[object] = [
        _render_help_header(),
        Panel(
            Group(
                _render_help_text(
                    [
                        ("Usage", "jx [flags]"),
                        ("", "jx [module] -h"),
                    ],
                    first_key_style=theme.accent,
                    first_desc_style=theme.key,
                    desc_style=theme.key,
                ),
                Text(""),
                _render_help_text([(str(key), str(desc)) for key, desc in _CLI_FLAGS]),
            ),
            title=f"[{theme.accent}]CLI[/{theme.accent}]",
            title_align="left",
            border_style=theme.accent_border,
            box=box.ROUNDED,
            padding=(0, 1),
            width=_help_panel_width(),
        ),
    ]
    for title, rows in _CLI_MODULE_SECTIONS:
        parts.append(_render_module_section(title, rows))
    try:
        _get_console().print(Group(*parts))
        _flush_stdout_safely()
    except BrokenPipeError:
        _handle_broken_pipe()


def _print_help() -> None:
    _print_cli_help()


def _resolve_launcher_executable() -> str:
    argv0 = str(sys.argv[0] if len(sys.argv) > 0 else "").strip()
    if argv0 == "":
        return ""
    prog = Path(argv0).name.strip()
    if prog == "":
        return ""
    prog_lower = prog.lower()
    if not (prog_lower == "jx" or prog_lower.startswith("jxpy")):
        return ""
    which = shutil.which(prog)
    if which:
        return str(Path(which).resolve())
    from ._common.pathcheck import safe_expanduser
    cand = safe_expanduser(argv0)
    if cand.exists() and cand.is_file():
        return str(cand.resolve())
    return ""


def _configure_stdio_utf8() -> None:
    """Avoid UnicodeEncodeError on legacy Windows console code pages."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        encoding = str(getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding in {"utf8", "utf8mb4"}:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main():
    from janusx import mark_cli_entrypoint

    mark_cli_entrypoint()
    _configure_stdio_utf8()
    install_interrupt_handlers()
    console = _get_console()
    if sys.version_info < (3, 10):
        print_cli_error(
            f"Python {sys.version_info.major}.{sys.version_info.minor} is not supported. "
            "JanusX requires Python >= 3.10."
        )
        raise SystemExit(1)
    if str(os.environ.get("JANUSX_ENTRYPOINT", "")).strip() == "":
        prog = Path(sys.argv[0]).name.lower() if len(sys.argv) > 0 else ""
        if prog.startswith("jxpy"):
            os.environ["JANUSX_ENTRYPOINT"] = "jxpy"
    if str(os.environ.get("JANUSX_EXECUTABLE", "")).strip() == "":
        launcher_exe = _resolve_launcher_executable()
        if launcher_exe:
            os.environ["JANUSX_EXECUTABLE"] = launcher_exe
    if len(sys.argv) > 1:
        if sys.argv[1] in ('-h', '--help', '-help'):
            _print_help()
        elif sys.argv[1] == '-v' or sys.argv[1] == '--version':
            try:
                console.print(_render_logo())
                console.print(_format_version_text().rstrip())
                _flush_stdout_safely()
            except BrokenPipeError:
                _handle_broken_pipe()
        elif sys.argv[1] in ('-device', '--device', 'device'):
            from . import device as _device_mod

            raise SystemExit(_device_mod.main(sys.argv[2:]))
        elif sys.argv[1] in _LAUNCHER_ONLY_FLAGS:
            launcher_cmd = "jx " + " ".join(sys.argv[1:])
            print_cli_error(
                f"`{sys.argv[1]}` is launcher-only and not available in `jxpy`.",
                hint=f"Run `{launcher_cmd}` instead.",
            )
            raise SystemExit(2)
        else:
            module_name = sys.argv[1]
            if module_name in _LAUNCHER_ONLY_MODULES:
                launcher_cmd = "jx " + " ".join(sys.argv[1:])
                print_cli_error(
                    f"module `{module_name}` is launcher-only and not available in `jxpy`.",
                    hint=f"Run `{launcher_cmd}` instead.",
                )
                raise SystemExit(2)
            if module_name in _MODULE_NAMES:
                _apply_early_device_env_from_cli(sys.argv[2:])
                _apply_early_thread_env_from_cli(module_name, sys.argv[2:])
                # Keep argparse usage as "jx <module> ..."
                sys.argv[0] = f"jx {module_name}"
                del sys.argv[1]
                try:
                    result = _load_script_module(module_name).main()  # Process of target module
                except BrokenPipeError:
                    from janusx.script._common.log import finalize_logging

                    finalize_logging(success=True)
                    _handle_broken_pipe()
                except ModuleNotFoundError as exc:
                    from janusx.script._common.log import finalize_logging

                    finalize_logging(success=False)
                    msg = format_missing_dependency_for_module(
                        exc.name,
                        f"Missing optional dependency required by `jx {module_name}`.",
                        original_error=exc,
                    )
                    if msg is None:
                        raise
                    print_cli_error(str(msg))
                    raise SystemExit(1)
                except SystemExit as exc:
                    from janusx.script._common.log import finalize_logging
                    from janusx.script._common.progress import _emit_to_file_handlers

                    if exc.code in (None, 0):
                        _flush_stdout_safely()
                        finalize_logging(success=True)
                        raise
                    # Record non-usage exits to active file logs only; never
                    # spam stderr after argparse (status=2) or module errors.
                    if exc.code != 2 and not getattr(
                        logging.getLogger(), "_janusx_finished_reported", False
                    ):
                        try:
                            _emit_to_file_handlers(
                                logging.getLogger(),
                                logging.ERROR,
                                f"JanusX module exited before completion (status={exc.code}).",
                            )
                        except Exception:
                            pass
                    finalize_logging(success=False)
                    raise
                except KeyboardInterrupt:
                    from janusx.script._common.log import finalize_logging

                    if getattr(logging.getLogger(), "_janusx_cancelled_reported", False):
                        finalize_logging(success=False)
                        raise SystemExit(130)
                    # force_exit() records the reason before closing the
                    # active spool; finalizing first would discard that log
                    # handler and leave only stderr output.
                    force_exit(130, "Interrupted by user (Ctrl+C).")
                except BaseException as exc:
                    from janusx.script._common.log import finalize_logging
                    from janusx.script._common.progress import _emit_to_file_handlers

                    root_logger = logging.getLogger()
                    debug_mode = bool(
                        getattr(root_logger, "_janusx_verbose_reported", False)
                        or str(os.environ.get("JANUSX_DEBUG", "")).strip().lower() in {"1", "true", "yes"}
                    )
                    tb_text = traceback.format_exc()
                    try:
                        _emit_to_file_handlers(root_logger, logging.ERROR, tb_text.rstrip())
                    except Exception:
                        pass
                    if not getattr(root_logger, "_janusx_finished_reported", False):
                        print_cli_error(
                            str(exc) or exc.__class__.__name__,
                            hint=(None if debug_mode else "Re-run with -v or JANUSX_DEBUG=1 for full traceback."),
                        )
                    if debug_mode:
                        try:
                            sys.stderr.write(tb_text)
                            sys.stderr.flush()
                        except Exception:
                            pass
                    finalize_logging(success=False)
                    raise SystemExit(1)
                else:
                    from janusx.script._common.log import finalize_logging

                    _flush_stdout_safely()
                    finalize_logging(
                        success=not (isinstance(result, int) and result != 0)
                    )
                    if isinstance(result, int):
                        raise SystemExit(result)
            elif module_name not in _MODULE_NAMES:
                _print_unknown_module_error(module_name)
                raise SystemExit(2)
    else:
        _print_help()

if __name__ == "__main__":
    install_interrupt_handlers()
    main()
