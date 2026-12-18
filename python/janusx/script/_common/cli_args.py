"""
Shared CLI argument builders for JanusX Python entrypoints.

This module centralizes command-line flags whose semantics are intentionally
kept aligned across multiple frontends such as GWAS, GS, GARFIELD, simulation,
and benchmarking scripts.

Organization
------------
1. Input selectors
   - genotype source
   - phenotype file
   - trait selectors
2. Variant QC / decode-budget controls
   - MAF / missing / heterozygosity filters
   - SNP-only toggle
   - decode-memory budget
3. Model-side auxiliary inputs
   - GRM / kernel inputs
   - external covariates
4. Common execution / output controls
   - threads
   - output directory
   - output prefix

Only arguments with stable cross-command meaning should live here. Command-
specific wrappers may still override help text, defaults, destinations, or
option aliases without reimplementing parser boilerplate.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import re
import sys
from typing import Sequence

from .memory import (
    MEM_DECODE_FLAG,
    MEM_DECODE_FLAGS,
    RAM_LIMIT_FLAG,
    RAM_LIMIT_FLAGS,
    VRAM_LIMIT_FLAG,
    VRAM_LIMIT_FLAGS,
    apply_memory_limit_env,
    cap_working_budget_gb,
    detect_available_host_memory_bytes,
    format_memory_limit_display,
    memory_limit_scope,
    parse_memory_limit_bytes,
)

_TRAIT_RANGE_RE = re.compile(r"^\s*(\d+)\s*([:-])\s*(\d+)\s*$")

__all__ = [
    "CommonRuntimeConfig",
    "MEM_DECODE_FLAG",
    "MEM_DECODE_FLAGS",
    "RAM_LIMIT_FLAG",
    "RAM_LIMIT_FLAGS",
    "VRAM_LIMIT_FLAG",
    "VRAM_LIMIT_FLAGS",
    "add_common_covariate_file_arg",
    "add_common_covariate_file_or_site_arg",
    "add_common_device_arg",
    "add_common_geno_arg",
    "add_common_genotype_source_args",
    "add_common_grm_file_arg",
    "add_common_grm_option_arg",
    "add_common_het_arg",
    "add_common_input_args",
    "add_common_maf_arg",
    "add_common_mem_decode_arg",
    "add_common_memory_arg",
    "add_common_ram_limit_arg",
    "add_common_out_arg",
    "add_common_pheno_arg",
    "add_common_prefix_arg",
    "add_common_runtime_args",
    "add_common_snps_only_arg",
    "add_common_thread_arg",
    "add_common_trait_selector_args",
    "add_common_variant_filter_args",
    "add_common_verbose_arg",
    "add_common_vram_limit_arg",
    "apply_device_env",
    "apply_memory_limit_env",
    "cap_working_budget_gb",
    "collect_device_env_overrides",
    "decode_budget_override_hint",
    "describe_compute_device_status",
    "dev_help_requested",
    "format_decode_budget_tightened_message",
    "format_decode_help",
    "format_gpu_device_tag",
    "is_explicit_accelerator_device",
    "mem_decode_option_present",
    "memory_limit_scope",
    "normalize_device_spec",
    "parse_memory_limit_bytes",
    "resolve_active_gpu_device_tag",
    "resolve_common_runtime",
    "validate_mem_decode_gb",
    "covariate_file_help_text",
    "covariate_file_or_site_help_text",
    "grm_option_help_text",
    "het_filter_help_text",
    "maf_filter_help_text",
    "missing_rate_filter_help_text",
    "parse_trait_selector_specs",
    "resolve_trait_selectors",
    "snps_only_help_text",
    "trait_selector_help_text",
]


def dev_help_requested(argv: Sequence[str] | None = None) -> bool:
    """Return True when ``-dev`` or ``--dev`` is present in CLI arguments."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    return any(str(token).strip() in {"-dev", "--dev"} for token in tokens)


# ---------------------------------------------------------------------------
# Input selectors
# ---------------------------------------------------------------------------
def _resolve_genotype_source_help(
    *,
    kind: str,
    profile: str,
) -> str:
    if str(kind) == "pfile":
        return "PLINK 2 PGEN prefix (.pgen/.pvar(.zst)/.psam)."
    key = str(profile).strip().lower()
    table: dict[str, dict[str, str]] = {
        "default": {
            "vcf": "Input genotype file in VCF format (.vcf or .vcf.gz).",
            "hmp": "Input genotype file in HMP format (.hmp or .hmp.gz).",
            "file": (
                "Input genotype numeric matrix (.txt/.tsv/.csv/.npy) or prefix. "
                "Requires sibling prefix.id. Optional site metadata: prefix.site or prefix.bim."
            ),
            "bfile": "PLINK BED prefix (.bed/.bim/.fam).",
        },
        "gstats": {
            "vcf": "Input VCF/VCF.GZ; will be cached as BED before statistics.",
            "hmp": "Input HapMap/HMP(.gz); will be cached as BED before statistics.",
            "file": (
                "Input genotype numeric matrix (.txt/.tsv/.csv/.npy/.bin) or prefix. "
                "Requires sibling prefix.id; BED caching also requires prefix.site or prefix.bim."
            ),
            "bfile": "PLINK BED prefix (.bed/.bim/.fam).",
        },
        "admixture": {
            "vcf": "VCF/VCF.GZ genotype file.",
            "hmp": "HMP/HMP.GZ genotype file.",
            "file": "Text/NumPy genotype matrix prefix (requires sidecar .id).",
            "bfile": "PLINK BED prefix (.bed/.bim/.fam).",
        },
        "gformat": {
            "vcf": "Input genotype file in VCF format (.vcf or .vcf.gz).",
            "hmp": "Input genotype file in HMP format (.hmp or .hmp.gz).",
            "file": (
                "Input genotype numeric matrix (.txt/.tsv/.csv/.npy) or prefix. "
                "Requires sibling prefix.id. Optional site metadata: prefix.bsite/prefix.site or prefix.bim."
            ),
            "bfile": "Input PLINK BED prefix (.bed/.bim/.fam).",
        },
        "hybrid": {
            "vcf": "Input genotype file in VCF format (.vcf or .vcf.gz).",
            "file": (
                "Input genotype matrix (.txt/.tsv/.csv/.npy) or prefix. "
                "Requires sibling prefix.id. Optional site metadata: prefix.site or prefix.bim. "
                "When prefix-matched .npy exists, it is preferred."
            ),
            "bfile": "Input PLINK BED prefix (.bed/.bim/.fam).",
        },
        "plink_prefix_short": {
            "bfile": "PLINK BED prefix (.bed/.bim/.fam).",
        },
    }
    selected = table.get(key, table["default"])
    if str(kind) in selected:
        return str(selected[str(kind)])
    return _resolve_genotype_source_help(kind=str(kind), profile="default")


def add_common_genotype_source_args(
    group: argparse._MutuallyExclusiveGroup | argparse._ArgumentGroup,
    *,
    include_vcf: bool = True,
    include_hmp: bool = True,
    include_file: bool = True,
    include_bfile: bool = True,
    include_pfile: bool = True,
    pfile_dest: str | None = None,
    help_profile: str = "default",
) -> None:
    if bool(include_vcf):
        group.add_argument(
            "-vcf",
            "--vcf",
            type=str,
            help=_resolve_genotype_source_help(kind="vcf", profile=help_profile),
        )
    if bool(include_hmp):
        group.add_argument(
            "-hmp",
            "--hmp",
            type=str,
            help=_resolve_genotype_source_help(kind="hmp", profile=help_profile),
        )
    if include_file:
        group.add_argument(
            "-file",
            "--file",
            type=str,
            help=_resolve_genotype_source_help(kind="file", profile=help_profile),
        )
    if bool(include_bfile):
        group.add_argument(
            "-bfile",
            "--bfile",
            type=str,
            help=_resolve_genotype_source_help(kind="bfile", profile=help_profile),
        )
    if bool(include_pfile):
        group.add_argument(
            "-pfile",
            "--pfile",
            dest=(str(pfile_dest) if pfile_dest else "pfile"),
            type=str,
            metavar="PFILE",
            help=_resolve_genotype_source_help(kind="pfile", profile=help_profile),
        )


def add_common_pheno_arg(
    group: argparse._ArgumentGroup,
    *,
    required: bool = False,
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-p",
        "--pheno",
        type=str,
        required=bool(required),
        help=(
            str(help_text)
            if help_text is not None
            else "Phenotype file (tab-delimited, sample IDs in the first column)."
        ),
    )


# ---------------------------------------------------------------------------
# Variant QC / decode-budget controls
# ---------------------------------------------------------------------------
def maf_filter_help_text() -> str:
    return (
        "Exclude variants with minor allele frequency lower than a threshold "
        "(default: %(default)s)."
    )


def missing_rate_filter_help_text() -> str:
    return (
        "Exclude variants with missing call frequencies greater than a threshold "
        "(default: %(default)s)."
    )


def het_filter_help_text() -> str:
    return (
        "Maximum allowed heterozygosity rate threshold. "
        "Sites with het rate greater than this threshold are removed; 1 keeps all sites by het "
        "(default: %(default)s)."
    )


def snps_only_help_text() -> str:
    return "Keep only simple single-base A/C/G/T SNP sites."


def _resolve_variant_filter_help(
    *,
    kind: str,
    profile: str,
) -> str:
    key = str(profile).strip().lower()
    table: dict[str, dict[str, str]] = {
        "default": {
            "maf": maf_filter_help_text(),
            "geno": missing_rate_filter_help_text(),
            "het": het_filter_help_text(),
        },
        "short": {
            "maf": "MAF filter (default: %(default)s).",
            "geno": "Missing-rate filter (default: %(default)s).",
        },
        "pureline": {
            "maf": "Minor allele frequency threshold.",
            "geno": "Maximum true-missing rate threshold under pure-line GARFIELD.",
            "het": "Maximum heterozygosity rate threshold under pure-line GARFIELD.",
        },
        "packed_filter": {
            "maf": "MAF threshold for packed filtering.",
            "geno": "Missing-rate threshold for packed filtering.",
        },
        "loading_stage": {
            "maf": "Minor allele frequency threshold in loading stage (default: 0.02).",
            "geno": "Missing-rate threshold in loading stage (default: 0.05).",
        },
        "gwas_threshold": {
            "maf": "MAF threshold for GWAS (default: %(default)s).",
            "geno": "Missing rate threshold for GWAS (default: %(default)s).",
        },
        "simulation": {
            "maf": "Exclude variants with minor allele frequency lower than a threshold (default: 0.02).",
            "geno": "Exclude variants with missing call frequencies greater than a threshold (default: 0.05).",
            "het": (
                "Maximum heterozygosity rate per variant in [0,1]. "
                "Sites with het rate above this threshold are removed."
            ),
        },
    }
    selected = table.get(key, table["default"])
    if str(kind) in selected:
        return str(selected[str(kind)])
    return _resolve_variant_filter_help(kind=str(kind), profile="default")


def _resolve_snps_only_help(profile: str) -> str:
    key = str(profile).strip().lower()
    table = {
        "default": snps_only_help_text(),
        "benchmark": "Use SNPs only.",
        "packed_filter": "Restrict to SNP sites when caching text/VCF input.",
        "loading_stage": "Input VCF/HMP: keep SNP variants only during loading.",
    }
    return str(table.get(key, table["default"]))


def _resolve_thread_help(profile: str) -> str:
    key = str(profile).strip().lower()
    table = {
        "default": "Number of CPU threads (default: %(default)s).",
        "short": "Threads.",
        "cpu_short": "CPU threads.",
        "rust_auto": "Thread count for Rust kernels (default: auto-detected).",
        "packed_rust": "Number of CPU threads for packed Rust kernels (default: %(default)s).",
        "glob_jobs": (
            "Number of CPU threads (default: %(default)s). "
            "For glob input, this is also the max parallel chromosome jobs."
        ),
        "tree_auto": "Thread count for tree inference (0=auto; default: %(default)s).",
    }
    return str(table.get(key, table["default"]))


def _resolve_out_help(profile: str) -> str:
    key = str(profile).strip().lower()
    table = {
        "default": "Output prefix. Use PREFIX or DIR/PREFIX.",
        "current_dir": "Output prefix. Use PREFIX or DIR/PREFIX.",
        "simple": "Output prefix.",
        "converted_results": "Output prefix for converted results. Use PREFIX or DIR/PREFIX.",
        "plot_annotation": "Output prefix for plots and annotation. Use PREFIX or DIR/PREFIX.",
        "pca_results": "Output prefix for PCA results. Use PREFIX or DIR/PREFIX.",
    }
    return str(table.get(key, table["default"]))


def _resolve_prefix_help(profile: str) -> str:
    key = str(profile).strip().lower()
    table = {
        "default": "Prefix for output files (default: %(default)s).",
        "simple": "Output prefix.",
        "inferred_input": "Output prefix (default: inferred from input).",
        "inferred_input_filename": "Prefix of output files (default: inferred from input file name).",
        "genotype_basename": "Prefix of output files (default: genotype basename).",
        "input_basename": "Output prefix (default: input basename).",
        "inferred_genotype_input": "Output prefix (default: inferred from genotype input).",
        "input_filename_stem": "Output prefix. Defaults to the input filename stem.",
        "janusx_log": "Prefix of the log file (default: JanusX).",
        "tree_inferred_genotype": "Output file prefix (default: inferred from genotype file name).",
        "first_input": "Prefix for output files (default: inferred from first input).",
    }
    return str(table.get(key, table["default"]))


def _resolve_memory_help(profile: str) -> str:
    key = str(profile).strip().lower()
    table = {
        "gwas_decode": (
            "Target BED decode block size in GB for memmap/packed kernels. "
            "This only controls per-block decode/window sizing, not global process memory "
            "(default: %(default)s)."
        ),
        "gs_decode": (
            "Decode block memory budget in GB for Bayesian packed/streamed BED "
            "kernels in GS. Applied to BLUP-routed GBLUP/rrBLUP and BayesA/B/C/R "
            "paths; it controls reusable single/double decode buffers and promotes "
            "a block covering all markers to dense. "
            "(default: %(default)s)."
        ),
    }
    if key not in table:
        raise ValueError(f"Unsupported memory help profile: {profile!r}")
    return str(table[key])


def _resolve_grm_file_help(profile: str) -> str:
    key = str(profile).strip().lower()
    table = {
        "required_lmm": "Required GRM file path for LMM (no auto-build).",
        "garfield_residualization": (
            "Optional precomputed GRM/kernel (.npy or text). Supplying it defaults GARFIELD "
            "to exact LMM residualization; omitting it defaults to LM/OLS. Use "
            "--residual-method exact without -k to build an additive GRM from BED."
        ),
        "background_kernel": (
            "Optional precomputed GRM/kernel (.npy or text). If set, background breeding values "
            "are drawn directly from this sample-space covariance instead of rebuilding it from genotype."
        ),
    }
    if key not in table:
        raise ValueError(f"Unsupported GRM file help profile: {profile!r}")
    return str(table[key])


def _resolve_covariate_file_or_site_help(profile: str) -> str:
    key = str(profile).strip().lower()
    table = {
        "default": covariate_file_or_site_help_text(),
        "benchmark": "Additional covariates (JanusX only).",
    }
    return str(table.get(key, table["default"]))


def add_common_maf_arg(
    group: argparse._ArgumentGroup,
    *,
    default: float = 0.02,
    help_profile: str = "default",
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-maf",
        "--maf",
        type=float,
        default=float(default),
        help=(
            str(help_text)
            if help_text is not None
            else _resolve_variant_filter_help(kind="maf", profile=help_profile)
        ),
    )


def add_common_geno_arg(
    group: argparse._ArgumentGroup,
    *,
    default: float = 0.05,
    help_profile: str = "default",
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-geno",
        "--geno",
        type=float,
        default=float(default),
        help=(
            str(help_text)
            if help_text is not None
            else _resolve_variant_filter_help(kind="geno", profile=help_profile)
        ),
    )


def add_common_het_arg(
    group: argparse._ArgumentGroup,
    *,
    default: float | None = 1.0,
    help_profile: str = "default",
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-het",
        "--het",
        type=float,
        default=default,
        help=(
            str(help_text)
            if help_text is not None
            else _resolve_variant_filter_help(kind="het", profile=help_profile)
        ),
    )


def add_common_variant_filter_args(
    group: argparse._ArgumentGroup,
    *,
    help_profile: str = "default",
    include_maf: bool = True,
    include_geno: bool = True,
    include_het: bool = False,
    maf_default: float = 0.02,
    geno_default: float = 0.05,
    het_default: float | None = 1.0,
    maf_help_text: str | None = None,
    geno_help_text: str | None = None,
    het_help_text: str | None = None,
) -> None:
    if bool(include_maf):
        add_common_maf_arg(
            group,
            default=float(maf_default),
            help_profile=help_profile,
            help_text=maf_help_text,
        )
    if bool(include_geno):
        add_common_geno_arg(
            group,
            default=float(geno_default),
            help_profile=help_profile,
            help_text=geno_help_text,
        )
    if bool(include_het):
        add_common_het_arg(
            group,
            default=het_default,
            help_profile=help_profile,
            help_text=het_help_text,
        )


def add_common_snps_only_arg(
    group: argparse._ArgumentGroup,
    *,
    dest: str = "snps_only",
    default: bool = False,
    help_profile: str = "default",
    help_text: str | None = None,
    include_legacy_only_snps_aliases: bool = False,
) -> None:
    option_strings = ["-snps-only", "--snps-only"]
    if bool(include_legacy_only_snps_aliases):
        option_strings.extend(["-only-snps", "--only-snps"])
    group.add_argument(
        *option_strings,
        action="store_true",
        default=bool(default),
        dest=str(dest),
        help=(
            str(help_text)
            if help_text is not None
            else _resolve_snps_only_help(help_profile)
        ),
    )


def add_common_mem_decode_arg(
    group: argparse._ArgumentGroup,
    *,
    default: float | None,
    help_profile: str | None = None,
    help_text: str | None = None,
    dest: str = "memory",
    metavar: str | None = None,
    show_dev_help: bool | None = None,
    include_hidden_legacy_single_dash_alias: bool = False,
) -> None:
    """Register ``-mem-decode`` / ``--mem-decode`` as an advanced (dev-help) option."""
    del include_hidden_legacy_single_dash_alias  # retained in signature for caller compatibility
    show = dev_help_requested() if show_dev_help is None else bool(show_dev_help)
    resolved_help = (
        str(help_text)
        if help_text is not None
        else _resolve_memory_help(
            "gwas_decode" if help_profile is None else str(help_profile)
        )
    )
    group.add_argument(
        *MEM_DECODE_FLAGS,
        type=float,
        default=(None if default is None else float(default)),
        dest=str(dest),
        metavar=metavar,
        help=(resolved_help if show else argparse.SUPPRESS),
    )


def format_decode_help(base_text: str, *, include_caps_note: bool = True) -> str:
    """Format decode-budget help text using the canonical RAM/VRAM limit flags."""
    text = str(base_text).strip()
    if not include_caps_note:
        return text
    if text and text[-1] not in ".!?;:":
        text += "."
    return (
        f"{text} Overall RAM/VRAM caps are governed by "
        f"{RAM_LIMIT_FLAG} and {VRAM_LIMIT_FLAG}."
    ).strip()


def decode_budget_override_hint() -> str:
    """Return canonical user hint for overriding decode/RAM budget."""
    return (
        f"Override with {'/'.join(MEM_DECODE_FLAGS)} (dev) "
        f"or {'/'.join(RAM_LIMIT_FLAGS)}."
    )


def format_decode_budget_tightened_message(requested_gb: float, effective_gb: float) -> str:
    """Return canonical warning when decode budget is tightened to host budget."""
    return (
        f"Requested {MEM_DECODE_FLAG} {float(requested_gb):.2f} GB exceeds "
        f"effective host memory budget; tightened to {float(effective_gb):.2f} GB."
    )


def validate_mem_decode_gb(
    value: float,
    parser: argparse.ArgumentParser | None = None,
    *,
    allow_zero: bool = False,
) -> float:
    """Validate a ``-mem-decode`` value (GB) using canonical flag names."""
    import math

    val = float(value)
    label = "/".join(MEM_DECODE_FLAGS)
    ok = math.isfinite(val) and (val >= 0.0 if allow_zero else val > 0.0)
    if not ok:
        cond = ">= 0" if allow_zero else "> 0"
        msg = f"{label} must be a finite number {cond} (GB)."
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)
    return val


def mem_decode_option_present(argv: Sequence[str] | None) -> bool:
    """Return True when any canonical decode-budget flag appears in ``argv``."""
    if not argv:
        return False
    for raw in argv:
        tok = str(raw).strip()
        for opt in MEM_DECODE_FLAGS:
            if tok == opt or tok.startswith(f"{opt}="):
                return True
    return False


def add_common_memory_arg(
    group: argparse._ArgumentGroup,
    *,
    default: float | None,
    help_profile: str | None = None,
    help_text: str | None = None,
    dest: str = "memory",
    metavar: str | None = None,
    show_dev_help: bool | None = None,
    include_hidden_legacy_single_dash_alias: bool = False,
) -> None:
    """Alias for :func:`add_common_mem_decode_arg`."""
    add_common_mem_decode_arg(
        group,
        default=default,
        help_profile=help_profile,
        help_text=help_text,
        dest=dest,
        metavar=metavar,
        show_dev_help=show_dev_help,
        include_hidden_legacy_single_dash_alias=include_hidden_legacy_single_dash_alias,
    )


def add_common_ram_limit_arg(
    group: argparse._ArgumentGroup,
    *,
    default: str = "auto",
    dest: str = "ram_limit",
    help_text: str | None = None,
) -> None:
    """Register ``-ram-limit`` / ``--ram-limit`` (host RAM cap; default: ``auto``)."""
    group.add_argument(
        *RAM_LIMIT_FLAGS,
        type=str,
        default=str(default),
        dest=str(dest),
        metavar="{auto,GB}",
        help=(
            str(help_text)
            if help_text is not None
            else (
                "Host memory limit in GB (e.g. 16, 16G, 8192M) or 'auto' to use "
                "detected available system/container memory (default: %(default)s)."
            )
        ),
    )


def add_common_vram_limit_arg(
    group: argparse._ArgumentGroup,
    *,
    default: str = "auto",
    dest: str = "vram_limit",
    help_text: str | None = None,
) -> None:
    """Register ``-vram-limit`` / ``--vram-limit`` (GPU/NPU VRAM cap; default: ``auto``)."""
    group.add_argument(
        *VRAM_LIMIT_FLAGS,
        type=str,
        default=str(default),
        dest=str(dest),
        metavar="{auto,GB}",
        help=(
            str(help_text)
            if help_text is not None
            else (
                "GPU/NPU VRAM limit in GB (e.g. 8, 8G, 4096M) or 'auto' to use "
                "detected available device memory (default: %(default)s)."
            )
        ),
    )


# ---------------------------------------------------------------------------
# Model-side auxiliary inputs
# ---------------------------------------------------------------------------
def grm_option_help_text() -> str:
    return (
        "GRM option: 1 (centering), 2 (standardization), "
        "or a path to a precomputed GRM file (default: %(default)s)."
    )


def covariate_file_or_site_help_text() -> str:
    return (
        "Additional covariate input (repeatable). Each -c accepts either: "
        "(1) covariate file path, or "
        "    covariate file format: first column sample ID, remaining columns numeric covariates; or "
        "(2) single-site token chr:pos / chr:start:end (start must equal end, "
        "supports full-width colon). "
        "Examples: -c cov.tsv -c 1:1000 -c 1:1000:1000."
    )


def covariate_file_help_text() -> str:
    return "Optional covariate file (first column is sample ID)."


def add_common_grm_option_arg(
    group: argparse._ArgumentGroup,
    *,
    default: str = "1",
    dest: str = "grm",
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-k",
        "--grm",
        type=str,
        default=str(default),
        dest=str(dest),
        help=str(help_text) if help_text is not None else grm_option_help_text(),
    )


def add_common_grm_file_arg(
    group: argparse._ArgumentGroup,
    *,
    default: str | None = None,
    required: bool = False,
    dest: str = "grm",
    help_profile: str | None = None,
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-k",
        "--grm",
        type=str,
        default=default,
        required=bool(required),
        dest=str(dest),
        help=(
            str(help_text)
            if help_text is not None
            else _resolve_grm_file_help(
                "required_lmm" if help_profile is None else str(help_profile)
            )
        ),
    )


def add_common_covariate_file_or_site_arg(
    group: argparse._ArgumentGroup,
    *,
    dest: str = "cov",
    default: list[str] | None = None,
    help_profile: str = "default",
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-c",
        "--cov",
        action="append",
        type=str,
        default=default,
        dest=str(dest),
        help=(
            str(help_text)
            if help_text is not None
            else _resolve_covariate_file_or_site_help(help_profile)
        ),
    )


def add_common_covariate_file_arg(
    group: argparse._ArgumentGroup,
    *,
    dest: str = "cov",
    default: str | None = None,
    help_text: str | None = None,
    option_strings: Sequence[str] = ("-cov", "--cov"),
) -> None:
    group.add_argument(
        *tuple(str(x) for x in option_strings),
        type=str,
        default=default,
        dest=str(dest),
        help=(
            str(help_text)
            if help_text is not None
            else covariate_file_help_text()
        ),
    )


# ---------------------------------------------------------------------------
# Trait selectors
# ---------------------------------------------------------------------------
def trait_selector_help_text() -> str:
    return (
        "Phenotype column(s), accepted as zero-based index (excluding sample ID), "
        "column name, comma list (e.g. 0,2 or TraitA,TraitB), "
        "or inclusive numeric range (e.g. 0:2, 11: to the last trait, :5, or : for all). "
        "Repeat this flag for multiple traits."
    )


class _RemovedTraitSelectorAction(argparse.Action):
    """Reject the removed ``--n`` spelling instead of treating it as ``--ncol``."""

    def __call__(self, parser, namespace, values, option_string=None):  # type: ignore[no-untyped-def]
        raise argparse.ArgumentError(
            self,
            "--n was removed; use -n/--ncol",
        )


def add_common_trait_selector_args(
    group: argparse._ArgumentGroup,
    *,
    dest: str = "ncol",
    label: str = "COL",
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-n",
        "--ncol",
        action="extend",
        nargs="+",
        metavar=str(label),
        type=str,
        default=None,
        dest=str(dest),
        help=str(help_text) if help_text is not None else trait_selector_help_text(),
    )
    group.add_argument(
        "--n",
        nargs="+",
        action=_RemovedTraitSelectorAction,
        metavar=str(label),
        help=argparse.SUPPRESS,
    )


# ---------------------------------------------------------------------------
# Common execution / output controls
# ---------------------------------------------------------------------------
_DEVICE_INDEXED_RE = re.compile(r"^(gpu|npu|cuda|metal|ascend):?(\d+)$")


def normalize_device_spec(raw: str | None) -> str:
    """Validate and normalize a ``-device`` value (e.g. ``auto``, ``cpu``, ``gpu0``, ``gpu1``)."""
    if raw is None:
        return "auto"
    val = str(raw).strip().lower()
    if val == "" or val == "auto":
        return "auto"
    if val in {"cpu", "off", "none"}:
        return "cpu"
    if val in {"gpu", "metal", "cuda", "ascend", "npu", "cann"}:
        return val
    m = _DEVICE_INDEXED_RE.match(val)
    if m is not None:
        prefix, idx = m.group(1), int(m.group(2))
        return f"{prefix}{idx}"
    raise ValueError(
        f"Invalid -device value '{raw}'. Expected 'auto', 'cpu', 'gpu0', 'gpu1', ... "
        "(run `jx -device` to inspect available devices)."
    )


def is_explicit_accelerator_device(device_spec: str | None = None) -> bool:
    """Return True when an explicit GPU/NPU device is requested via CLI or environment."""
    import os

    candidates: list[str] = []
    if device_spec is not None and str(device_spec).strip():
        candidates.append(str(device_spec).strip())
    for var in ("JX_BED2BIT_GPU", "JX_DEVICE"):
        val = str(os.environ.get(var, "")).strip()
        if val:
            candidates.append(val)
            break

    for raw in candidates:
        low = raw.lower()
        if low in _DEVICE_DISABLE_TOKENS or low in {"auto", "none"}:
            return False
        if low in _TRUTHY_ENV_TOKENS or low == "force":
            return True
        try:
            spec = normalize_device_spec(raw)
        except ValueError:
            continue
        if spec not in {"auto", "cpu"}:
            return True
    return False


_DEVICE_DISABLE_TOKENS = frozenset({"off", "0", "false", "no", "cpu"})
_GARFIELD_GPU_DISABLE_TOKENS = frozenset({"0", "false", "off", "no"})
_TRUTHY_ENV_TOKENS = frozenset({"1", "true", "yes", "on"})
_DEVICE_ENV_KEYS = (
    "JX_BED2BIT_GPU",
    "JX_DEVICE",
    "JX_GARFIELD_GPU",
    "JX_GARFIELD_DISABLE_GRM_INT_GPU",
    "JX_GPU_DEVICE_ID",
    "JX_CUDA_DEVICE_ID",
    "JX_METAL_DEVICE_ID",
    "JX_ASCEND_DEVICE_ID",
)


def collect_device_env_overrides() -> dict[str, str]:
    """Return active non-empty JanusX GPU/device environment variables."""
    import os

    overrides: dict[str, str] = {}
    for key in _DEVICE_ENV_KEYS:
        raw = str(os.environ.get(key, "")).strip()
        if raw:
            overrides[key] = raw
    return overrides


def apply_device_env(device: str | None, *, validate: bool = True) -> str:
    """Apply a validated ``-device`` setting to ``JX_BED2BIT_GPU``."""
    import os

    spec = normalize_device_spec(device)
    if device is None:
        return spec
    if validate and spec not in {"auto", "cpu"}:
        try:
            from janusx import janusx as core

            devices = core.bed2bit_gpu_list_devices()
        except Exception as exc:
            raise ValueError(f"Could not verify device '{device}': {exc}. Run 'jx -device'.") from exc
        valid = set()
        for device_id, backend, local_index, *_ in devices:
            valid.update((device_id, backend, f"{backend}{local_index}"))
            if backend == "ascend":
                valid.update(("npu", "cann", f"npu{local_index}"))
        if devices:
            valid.add("gpu")
        if spec not in valid:
            available = ", ".join(["cpu", *(d[0] for d in devices)])
            raise ValueError(
                f"Requested device '{device}' is not available (available: {available}). "
                "Run 'jx -device' to inspect available devices."
            )
    if spec != "cpu":
        # Clear stale shell selector/index overrides so explicit `-device auto`
        # or `-device gpu0` takes precedence over leftover session variables.
        for key in (
            "JX_DEVICE",
            "JX_GPU_DEVICE_ID",
            "JX_METAL_DEVICE_ID",
            "JX_CUDA_DEVICE_ID",
            "JX_ASCEND_DEVICE_ID",
        ):
            os.environ.pop(key, None)
        if str(os.environ.get("JX_GARFIELD_GPU", "")).strip().lower() in _GARFIELD_GPU_DISABLE_TOKENS:
            os.environ.pop("JX_GARFIELD_GPU", None)
    if spec == "cpu":
        os.environ["JX_BED2BIT_GPU"] = "off"
    else:
        os.environ["JX_BED2BIT_GPU"] = spec
    if validate and spec not in {"auto", "cpu"}:
        info = core.bed2bit_gpu_backend_info()
        if info.startswith("cpu"):
            raise ValueError(
                f"Could not initialize requested device '{device}': {info}. "
                "Run 'jx -device' to inspect available devices."
            )
    return spec


_BACKEND_DEVICE_ID_ENV: dict[str, str] = {
    "metal": "JX_METAL_DEVICE_ID",
    "cuda": "JX_CUDA_DEVICE_ID",
    "ascend": "JX_ASCEND_DEVICE_ID",
}


def _parse_optional_nonneg_int_env(var_name: str) -> tuple[int | None, str | None]:
    import os

    raw = str(os.environ.get(var_name, "")).strip()
    if not raw:
        return None, None
    try:
        idx = int(raw)
    except ValueError:
        return None, f"{var_name}={raw}"
    if idx < 0:
        return None, f"{var_name}={raw}"
    return idx, f"{var_name}={raw}"


def _pick_device_by_id_env(
    devices: Sequence[tuple],
    *,
    backend_filter: str | None = None,
) -> tuple[tuple | None, str | None]:
    if not devices:
        return None, None
    if backend_filter is not None:
        backends = [str(backend_filter).lower()]
    else:
        backends = list(dict.fromkeys(str(dev[1]).lower() for dev in devices))

    last_note: str | None = None
    for backend in backends:
        backend_env = _BACKEND_DEVICE_ID_ENV.get(backend)
        idx: int | None = None
        note: str | None = None
        if backend_env:
            idx, note = _parse_optional_nonneg_int_env(backend_env)
        if note is None:
            idx, note = _parse_optional_nonneg_int_env("JX_GPU_DEVICE_ID")

        if note is not None:
            last_note = note
            if idx is not None:
                for dev in devices:
                    if str(dev[1]).lower() == backend and int(dev[2]) == idx:
                        return dev, note
            # Native backend falls through to the next backend if this local index is out of range.
            continue

        for dev in devices:
            if str(dev[1]).lower() == backend:
                return dev, None
    return None, last_note


def _select_device_from_list(
    devices: Sequence[tuple],
    *,
    opt_in: bool = False,
) -> tuple[tuple | None, str | None]:
    """Select the active GPU/NPU tuple from ``bed2bit_gpu_list_devices()``."""
    import os

    if not devices:
        return None, None

    raw = ""
    for var in ("JX_BED2BIT_GPU", "JX_DEVICE"):
        val = str(os.environ.get(var, "")).strip().lower()
        if val:
            raw = val
            break
    if raw in _DEVICE_DISABLE_TOKENS:
        return None, None
    if raw in {"", "auto"}:
        if opt_in:
            return None, None
        return _pick_device_by_id_env(devices, backend_filter=None)

    if raw in {"gpu", "on", "1", "true", "yes", "force"}:
        return _pick_device_by_id_env(devices, backend_filter=None)

    m = _DEVICE_INDEXED_RE.match(raw)
    if m is not None:
        prefix, idx = m.group(1), int(m.group(2))
        if prefix == "gpu":
            target = f"gpu{idx}"
            for dev in devices:
                if str(dev[0]).lower() == target:
                    return dev, None
            return None, None
        backend_target = "ascend" if prefix == "npu" else prefix
        for dev in devices:
            if str(dev[1]).lower() == backend_target and int(dev[2]) == idx:
                return dev, None
        return None, None

    backend_target = "ascend" if raw in {"npu", "cann"} else raw
    return _pick_device_by_id_env(devices, backend_filter=backend_target)


def describe_compute_device_status(
    *,
    requested_device: str | None = None,
    garfield: bool = False,
) -> tuple[str, str | None]:
    """Return ``(config_display, optional_warning)`` without initializing a GPU context."""
    import os

    req_spec = normalize_device_spec(requested_device) if requested_device is not None else None
    if req_spec == "cpu":
        return "cpu (requested via -device cpu)", None

    # Honor explicit disable switches before probing devices so disabled runs
    # never touch CUDA/Metal/Ascend drivers (e.g. Ascend temporary ACL context).
    for var in ("JX_BED2BIT_GPU", "JX_DEVICE"):
        raw = str(os.environ.get(var, "")).strip()
        if raw:
            if raw.lower() in _DEVICE_DISABLE_TOKENS:
                warn = (
                    f"GPU acceleration is disabled by environment variable {var}={raw}. "
                    f"Clear {var} or pass `-device auto` to enable GPU."
                )
                return f"cpu (disabled by env {var}={raw})", warn
            break

    if garfield:
        raw_gf = str(os.environ.get("JX_GARFIELD_GPU", "")).strip()
        if raw_gf.lower() in _GARFIELD_GPU_DISABLE_TOKENS:
            warn = (
                f"GARFIELD GPU acceleration is disabled by environment variable "
                f"JX_GARFIELD_GPU={raw_gf}. Clear JX_GARFIELD_GPU or pass `-device auto` to enable GPU."
            )
            return f"cpu (disabled by env JX_GARFIELD_GPU={raw_gf})", warn

    devices: list[tuple] = []
    try:
        from janusx import janusx as core

        if hasattr(core, "bed2bit_gpu_list_devices"):
            devices = list(core.bed2bit_gpu_list_devices())
    except Exception:
        devices = []

    if not devices:
        return "cpu (no GPU/NPU detected)", None

    selected, id_env_note = _select_device_from_list(devices, opt_in=False)
    if selected is None:
        reason = f"no matching device ({id_env_note})" if id_env_note else "no matching device"
        warn = (
            f"Accelerator devices were detected ({', '.join(str(d[0]) for d in devices)}), "
            f"but the current device selector did not match any device ({reason})."
        )
        return f"cpu ({reason})", warn

    dev_id, backend, _local_idx, dev_name = (
        str(selected[0]),
        str(selected[1]),
        int(selected[2]),
        str(selected[3]),
    )
    notes: list[str] = []
    if req_spec is not None:
        if req_spec == "auto":
            notes.append("-device auto")
        else:
            notes.append(f"-device {req_spec}")
    else:
        env_mode = ""
        for var in ("JX_BED2BIT_GPU", "JX_DEVICE"):
            val = str(os.environ.get(var, "")).strip()
            if val and val.lower() != "auto":
                env_mode = f"env {var}={val}"
                break
        notes.append(env_mode or "auto")
    if id_env_note:
        notes.append(f"env {id_env_note}")
    if garfield and str(os.environ.get("JX_GARFIELD_DISABLE_GRM_INT_GPU", "")).strip().lower() in _TRUTHY_ENV_TOKENS:
        notes.append("grm_int CPU override via JX_GARFIELD_DISABLE_GRM_INT_GPU")
    return f"{dev_id} ({backend}: {dev_name}; {', '.join(notes)})", None


def resolve_active_gpu_device_tag(*, opt_in: bool = False) -> str | None:
    """Return the GPU candidate selected by device policy, if available."""
    import os

    raw = ""
    for var in ("JX_BED2BIT_GPU", "JX_DEVICE"):
        val = str(os.environ.get(var, "")).strip().lower()
        if val:
            raw = val
            break
    if raw in _DEVICE_DISABLE_TOKENS:
        return None
    if raw in {"", "auto"} and opt_in:
        return None

    try:
        from janusx import janusx as core

        if not hasattr(core, "bed2bit_gpu_list_devices"):
            return None
        devices = core.bed2bit_gpu_list_devices()
    except Exception:
        return None
    selected, _ = _select_device_from_list(devices, opt_in=opt_in)
    return str(selected[0]) if selected is not None else None


def format_gpu_device_tag(label: str, *, opt_in: bool = False, enabled: bool = True) -> str:
    """Return the configuration label without appending a ``[gpuN]`` suffix."""
    _ = (opt_in, enabled)
    return str(label)


def add_common_device_arg(
    group: argparse._ArgumentGroup,
    *,
    default: str | None = None,
    dest: str = "device",
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-device",
        "--device",
        type=str,
        default=default,
        dest=str(dest),
        metavar="{auto,cpu,gpu0,gpu1,...}",
        help=(
            str(help_text)
            if help_text is not None
            else (
                "Compute device selector: auto, cpu, gpu0, gpu1, ... "
                "(run `jx -device` to list available devices; default: auto unless set in the environment)."
            )
        ),
    )


def add_common_thread_arg(
    group: argparse._ArgumentGroup,
    *,
    default_threads: int | None,
    dest: str = "thread",
    help_profile: str = "default",
    help_text: str | None = None,
    extra_aliases: Sequence[str] = (),
) -> None:
    group.add_argument(
        "-t",
        "--thread",
        type=int,
        default=(None if default_threads is None else int(default_threads)),
        dest=str(dest),
        help=(
            str(help_text)
            if help_text is not None
            else _resolve_thread_help(help_profile)
        ),
    )
    if extra_aliases:
        group.add_argument(
            *tuple(str(alias) for alias in extra_aliases),
            dest=str(dest),
            type=int,
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )


def add_common_out_arg(
    group: argparse._ArgumentGroup,
    *,
    default: str | None = ".",
    help_profile: str = "default",
    help_text: str | None = None,
) -> None:
    group.add_argument(
        "-o",
        "--out",
        type=str,
        default=(None if default is None else str(default)),
        help=(
            str(help_text)
            if help_text is not None
            else _resolve_out_help(help_profile)
        ),
    )


def add_common_prefix_arg(
    group: argparse._ArgumentGroup,
    *,
    default: str | None = None,
    help_profile: str = "default",
    help_text: str | None = None,
    hidden: bool = True,
) -> None:
    group.add_argument(
        "-prefix",
        "--prefix",
        type=str,
        default=default,
        help=(
            argparse.SUPPRESS
            if bool(hidden)
            else (
                str(help_text)
                if help_text is not None
                else _resolve_prefix_help(help_profile)
            )
        ),
    )


def add_common_verbose_arg(
    group: argparse._ArgumentGroup,
    *,
    default: bool = False,
    dest: str = "verbose",
    help_text: str | None = None,
) -> None:
    """Register ``-v`` / ``--verbose`` diagnostics toggle."""
    group.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=bool(default),
        dest=str(dest),
        help=(
            str(help_text)
            if help_text is not None
            else "Show advanced backend, memory, and thread diagnostics."
        ),
    )


def add_common_progress_arg(
    group: argparse._ArgumentGroup,
    *,
    default: str = "auto",
    dest: str = "progress",
    help_text: str | None = None,
) -> None:
    """Register ``--progress {auto,live,plain,off}`` console progress control."""
    group.add_argument(
        "--progress",
        choices=("auto", "live", "plain", "off"),
        default=str(default),
        dest=str(dest),
        help=(
            str(help_text)
            if help_text is not None
            else (
                "Console progress mode: auto (TTY-aware, default), live (TTY spinner), "
                "plain (throttled newline events), or off (start/done/error only)."
            )
        ),
    )


def add_common_input_args(
    group: argparse._MutuallyExclusiveGroup | argparse._ArgumentGroup,
    *,
    vcf: bool = True,
    hmp: bool = True,
    file: bool = True,
    bfile: bool = True,
    pfile: bool = True,
    pfile_dest: str | None = None,
    help_profile: str = "default",
) -> None:
    """Register shared genotype input source flags (``-vcf/-hmp/-file/-bfile/-pfile``)."""
    add_common_genotype_source_args(
        group,
        include_vcf=vcf,
        include_hmp=hmp,
        include_file=file,
        include_bfile=bfile,
        include_pfile=pfile,
        pfile_dest=pfile_dest,
        help_profile=help_profile,
    )


def add_common_runtime_args(
    group: argparse._ArgumentGroup,
    *,
    out: bool = False,
    out_default: str | None = ".",
    out_help_profile: str = "default",
    out_help_text: str | None = None,
    thread: bool = False,
    default_threads: int | None = 1,
    thread_dest: str = "thread",
    thread_help_profile: str = "default",
    thread_help_text: str | None = None,
    thread_aliases: Sequence[str] = (),
    device: bool = False,
    device_default: str | None = None,
    device_dest: str = "device",
    device_help_text: str | None = None,
    memory: bool = True,
    vram: bool = False,
    decode: bool = False,
    decode_default: float | None = None,
    decode_dest: str = "memory",
    decode_metavar: str | None = None,
    decode_help_profile: str | None = None,
    decode_help_text: str | None = None,
    decode_append_caps_note: bool = False,
    verbose: bool = False,
    verbose_help_text: str | None = None,
    progress: bool = True,
    progress_help_text: str | None = None,
    show_dev_help: bool | None = None,
) -> None:
    """Register shared runtime execution and memory-control CLI flags."""
    if bool(out):
        add_common_out_arg(
            group,
            default=out_default,
            help_profile=out_help_profile,
            help_text=out_help_text,
        )
    if bool(thread):
        add_common_thread_arg(
            group,
            default_threads=default_threads,
            dest=thread_dest,
            help_profile=thread_help_profile,
            help_text=thread_help_text,
            extra_aliases=thread_aliases,
        )
    if bool(device):
        add_common_device_arg(
            group,
            default=device_default,
            dest=device_dest,
            help_text=device_help_text,
        )
    if bool(memory):
        add_common_ram_limit_arg(group)
    if bool(vram):
        add_common_vram_limit_arg(group)
    if bool(decode):
        resolved_decode_help = (
            format_decode_help(decode_help_text, include_caps_note=True)
            if (decode_help_text is not None and bool(decode_append_caps_note))
            else decode_help_text
        )
        add_common_mem_decode_arg(
            group,
            default=decode_default,
            help_profile=decode_help_profile,
            help_text=resolved_decode_help,
            dest=decode_dest,
            metavar=decode_metavar,
            show_dev_help=show_dev_help,
        )
    if bool(verbose):
        add_common_verbose_arg(group, help_text=verbose_help_text)
    if bool(progress):
        add_common_progress_arg(group, help_text=progress_help_text)


@dataclass(frozen=True)
class CommonRuntimeConfig:
    """Resolved runtime device and memory/VRAM budget settings for a CLI invocation."""

    device_spec: str
    ram_limit_bytes: int | None
    vram_limit_bytes: int | None
    available_host_bytes: int | None
    effective_host_limit_bytes: int | None
    current_rss_bytes: int | None
    ram_limit_display: str
    vram_limit_display: str


def resolve_common_runtime(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser | None = None,
    *,
    apply_device: bool = True,
    apply_memory: bool = True,
    validate_device: bool = True,
) -> CommonRuntimeConfig:
    """Validate and apply shared ``-device``, ``-ram-limit``, and ``-vram-limit`` settings.

    Raises ``ValueError`` (or calls ``parser.error(...)`` when ``parser`` is provided)
    on invalid values, synchronizes ``JX_BED2BIT_GPU`` / ``JX_RAM_LIMIT_BYTES`` /
    ``JX_VRAM_LIMIT_BYTES``, and returns a :class:`CommonRuntimeConfig` snapshot.
    """
    raw_device = getattr(args, "device", None)
    raw_ram = getattr(args, "ram_limit", None)
    raw_vram = getattr(args, "vram_limit", None)
    try:
        device_spec = (
            apply_device_env(raw_device, validate=validate_device)
            if bool(apply_device)
            else "auto"
        )
        if bool(apply_memory):
            ram_bytes, vram_bytes = apply_memory_limit_env(raw_ram, raw_vram)
        else:
            ram_bytes = parse_memory_limit_bytes(
                raw_ram, default_unit="gb", arg_name="/".join(RAM_LIMIT_FLAGS)
            )
            vram_bytes = parse_memory_limit_bytes(
                raw_vram, default_unit="gb", arg_name="/".join(VRAM_LIMIT_FLAGS)
            )
    except ValueError as exc:
        if parser is not None:
            parser.error(str(exc))
        raise

    avail_bytes, eff_limit_bytes, rss_bytes = detect_available_host_memory_bytes()
    if bool(apply_memory) and avail_bytes is not None and int(avail_bytes) <= 0:
        msg = (
            "Host memory budget exhausted before computation "
            f"(limit={format_memory_limit_display(raw_ram, kind='ram')}, "
            f"rss={(rss_bytes or 0) / (1024.0 ** 3):.2f} GiB)."
        )
        if parser is not None:
            parser.error(msg)
        raise MemoryError(msg)
    cfg = CommonRuntimeConfig(
        device_spec=device_spec,
        ram_limit_bytes=ram_bytes,
        vram_limit_bytes=vram_bytes,
        available_host_bytes=avail_bytes,
        effective_host_limit_bytes=eff_limit_bytes,
        current_rss_bytes=rss_bytes,
        ram_limit_display=format_memory_limit_display(raw_ram, kind="ram"),
        vram_limit_display=format_memory_limit_display(raw_vram, kind="vram"),
    )
    setattr(args, "_common_runtime", cfg)
    return cfg


def parse_trait_selector_specs(
    values: Sequence[object] | None,
    *,
    label: str = "-n/--ncol",
) -> list[object] | None:
    """
    Parse mixed phenotype selectors from CLI.

    Supported forms:
      - zero-based column index: 0
      - inclusive numeric range: 0:3 / 0-3
      - open inclusive range: 11: / :5 / : (resolved after loading columns)
      - column name: TraitA
      - mixed use across repeated flags / comma-separated tokens
    """
    if values is None:
        return None

    tokens: list[str] = []
    for raw in values:
        s = str(raw).strip()
        if s == "":
            continue
        for part in s.split(","):
            p = str(part).strip()
            if p != "":
                tokens.append(p)

    if len(tokens) == 0:
        return []

    parsed: list[object] = []
    for tk in tokens:
        m = _TRAIT_RANGE_RE.match(tk)
        if m is not None:
            left = int(m.group(1))
            right = int(m.group(3))
            step = 1 if right >= left else -1
            parsed.extend(int(i) for i in range(left, right + step, step))
            continue
        if tk.isdigit():
            parsed.append(int(tk))
            continue
        parsed.append(tk)

    out: list[object] = []
    seen: set[tuple[str, str]] = set()
    for item in parsed:
        if isinstance(item, int):
            if item < 0:
                raise ValueError(
                    f"Invalid {label} index: {item}. Indices must be >= 0 (zero-based)."
                )
            key = ("i", str(int(item)))
            val: object = int(item)
        else:
            text = str(item).strip()
            if text == "":
                continue
            key = ("s", text)
            val = text
        if key not in seen:
            out.append(val)
            seen.add(key)
    return out


def resolve_trait_selectors(
    columns: Sequence[object],
    selectors: Sequence[object] | None,
    *,
    label: str = "-n/--ncol",
) -> tuple[list[int], list[str]]:
    """
    Resolve mixed phenotype selectors against a column list.

    Returns
    -------
    selected_indices, invalid_specs
    """
    if selectors is None:
        return list(range(len(columns))), []

    cols = list(columns)
    if len(selectors) == 0:
        return [], []

    by_str: dict[str, list[int]] = {}
    for i, col in enumerate(cols):
        by_str.setdefault(str(col), []).append(i)

    def _resolve_name_to_index(name: object) -> int | None:
        exact = [i for i, col in enumerate(cols) if col == name]
        if len(exact) == 1:
            return int(exact[0])
        if len(exact) > 1:
            raise ValueError(
                f"Ambiguous phenotype selector '{name}' in {label}: multiple columns match exactly."
            )
        matched = by_str.get(str(name), [])
        if len(matched) == 1:
            return int(matched[0])
        if len(matched) > 1:
            raise ValueError(
                f"Ambiguous phenotype selector '{name}' in {label}: multiple columns share this string form."
            )
        return None

    selected: list[int] = []
    invalid: list[str] = []
    seen: set[int] = set()
    for spec in selectors:
        if isinstance(spec, str):
            open_range = re.fullmatch(r"\s*(\d*)\s*:\s*(\d*)\s*", spec)
            if open_range and (not open_range.group(1) or not open_range.group(2)):
                start = int(open_range.group(1)) if open_range.group(1) else 0
                stop = int(open_range.group(2)) if open_range.group(2) else len(cols) - 1
                if not (0 <= start <= stop < len(cols)):
                    invalid.append(spec)
                    continue
                for idx in range(start, stop + 1):
                    if idx not in seen:
                        selected.append(idx)
                        seen.add(idx)
                continue
        local_idx: int | None = None
        if isinstance(spec, int):
            idx = int(spec)
            if 0 <= idx < len(cols):
                local_idx = idx
            else:
                fallback_idx = _resolve_name_to_index(str(spec))
                if fallback_idx is not None:
                    local_idx = int(fallback_idx)
        else:
            local_idx = _resolve_name_to_index(spec)

        if local_idx is None:
            invalid.append(str(spec))
            continue
        if local_idx in seen:
            continue
        selected.append(int(local_idx))
        seen.add(int(local_idx))
    return selected, invalid
