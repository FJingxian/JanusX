# -*- coding: utf-8 -*-
"""
JanusX: Post-GARFIELD interaction annotation and circular plotting.

Examples
--------
  jx postgarfield -i trait.garfield.fvlmm.tsv -gff genes.gff3.gz
  jx postgarfield -i trait.garfield.fvlmm.tsv -gff genes.gff3.gz -gwasfile trait.gwas.tsv --circle 6 0.4
  jx postgarfield -i trait.garfield.fvlmm.tsv -bed genes.txt
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from functools import lru_cache
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from janusx.assoc.workflow import _gwas_terminal_config_line_max_chars
from janusx.script._common.cli_args import (
    add_common_prefix_arg,
    add_common_runtime_args,
    resolve_common_runtime,
)
from janusx.script._common.cli_core import (
    CliArgumentParser,
    cli_help_formatter,
    minimal_help_epilog,
)
from janusx.script._common.config_render import emit_cli_config_and_log
from janusx.script._common.log import get_log_path, setup_logging
from janusx.script._common.outprefix import apply_output_prefix_compat
from janusx.script._common.pathcheck import (
    ensure_all_true,
    ensure_file_exists,
)
from janusx.script._common.progress import warn_deprecated_alias_usage
from janusx.script._common.reporting import (
    Column,
    RunReporter,
    build_rss_stats,
    get_process_rss_bytes,
)
from janusx.script._common.threads import (
    apply_blas_thread_env,
    detect_effective_threads,
)
from janusx.script.postgwas import (
    GWASPLOT,
    _ANNO_DESC_KEY,
    _DEFAULT_CIRCLE_INTERVAL,
    _DEFAULT_CIRCLE_LW,
    _DEFAULT_CIRCLE_SIZE_IN,
    _DEFAULT_CIRCLE_TRACK_RATIO,
    _DEFAULT_SCATTER_SIZE,
    _POSTGWAS_DEFAULT_FONT_SIZE,
    _apply_postgwas_matplotlib_style,
    _build_postgwas_bed_annotation_context,
    _chrom_sort_key,
    _format_postgwas_bed_site_desc_many,
    _format_postgwas_gff_site_desc_direct,
    _format_postgwas_gff_site_desc_many_rust,
    _load_postgwas_input_table,
    _manhattan_colors_for_subset,
    _parse_alpha_spec,
    _parse_marker_spec,
    _parse_palette_spec,
    _parse_scatter_size_spec,
    _parse_ylim_spec,
    _postgwas_annotation_is_gff,
    _postgwas_build_circle_link_table_from_groups,
    _postgwas_get_gff_query,
    _postgwas_get_gff_rust_index,
    _resolve_postgwas_annotation_kind,
    _postgwas_resolve_input_pvalue_column,
    _resolve_postgwas_annotation_file,
    _postgwas_should_rasterize_dense_layers,
    _resolve_postgwas_fontstyle,
    _resolve_postgwas_output_stem,
    _resolve_single_marker,
    _resolve_single_series_value,
    _safe_neglog10_p,
    _save_figure,
    _save_figure_and_close,
    _strip_postgwas_input_suffix,
)
from janusx.gtools.reader import readanno

_GARFIELD_GROUP_COL = "snp"
_GARFIELD_CHR_COL = "chrom"
_GARFIELD_POS_COL = "pos"
_GARFIELD_P_COL = "pwald"
_GARFIELD_PADJ_COL = "padj"
_GARFIELD_ROW_ROLE_COL = "row_role"
_GARFIELD_COMBO_ROLE = "combo"
_GARFIELD_SIG_PADJ_DEFAULT = 0.05
_GARFIELD_LABEL_ORDER = {
    "CDS": 0,
    "FivePrimeUTR": 1,
    "ThreePrimeUTR": 2,
    "Exon": 3,
    "Gene": 4,
    "Intron": 5,
    "Upstream2kb": 6,
    "Downstream2kb": 7,
    "Intergenic": 8,
}
_GARFIELD_CATEGORY_SPECS = (
    ("all", "all significant interactions"),
    ("cds", "all interaction endpoints include CDS"),
    ("cds_upstream2kb", "all interaction endpoints are CDS/Upstream2kb and include both labels"),
)


def _postgarfield_split_desc_labels(desc: object) -> tuple[str, ...]:
    text = str(desc).strip()
    if text == "" or text == "NA":
        return tuple()
    out: list[str] = []
    seen: set[str] = set()
    for token in re.split(r"\s+\|\s+", text):
        label = str(token).split(";", 1)[0].strip()
        if label == "" or label in seen:
            continue
        seen.add(label)
        out.append(label)
    return tuple(out)


def _postgarfield_join_labels(labels: set[str]) -> str:
    if labels is None or len(labels) == 0:
        return "Intergenic"
    return "|".join(
        sorted(
            [str(x) for x in labels if str(x).strip() != ""],
            key=lambda x: (_GARFIELD_LABEL_ORDER.get(str(x), 999), str(x)),
        )
    )


def _postgarfield_format_decimal_text(value: object) -> str:
    try:
        value_f = float(value)
    except Exception:
        return "NA"
    if not np.isfinite(value_f):
        return "NA"
    return f"{value_f:.4f}"


def _postgarfield_format_sci_text(value: object) -> str:
    try:
        value_f = float(value)
    except Exception:
        return "NA"
    if not np.isfinite(value_f):
        return "NA"
    text = f"{value_f:.4e}"
    return text.replace("e+0", "e").replace("e-0", "e-").replace("e+", "e")


def _postgarfield_format_output_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in [x for x in out.columns if str(x).startswith("_")]:
        out = out.drop(columns=[col])
    for col in ("af", "miss", "beta", "se"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").map(_postgarfield_format_decimal_text)
    for col in ("chisq", "pwald", "padj"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").map(_postgarfield_format_sci_text)
    return out





def _postgarfield_expand_optional_files(
    files: Optional[list[str]],
    n_inputs: int,
    *,
    label: str,
) -> list[Optional[str]]:
    if files is None or len(files) == 0:
        return [None] * int(n_inputs)
    if len(files) == 1:
        return [str(files[0])] * int(n_inputs)
    if len(files) != int(n_inputs):
        raise ValueError(
            f"{label} expects either 1 file or exactly {int(n_inputs)} files to match -i."
        )
    return [str(x) for x in files]


def _postgarfield_parse_circle(args, logger: logging.Logger) -> None:
    if args.circle is None:
        args.circle_size = float(_DEFAULT_CIRCLE_SIZE_IN)
        args.circle_track_ratio = float(_DEFAULT_CIRCLE_TRACK_RATIO)
        return
    circle_items = list(args.circle)
    if len(circle_items) > 2:
        logger.error("circle accepts at most two values: <size_in> <track_ratio>.")
        raise SystemExit(1)
    if len(circle_items) == 0:
        args.circle_size = float(_DEFAULT_CIRCLE_SIZE_IN)
        args.circle_track_ratio = float(_DEFAULT_CIRCLE_TRACK_RATIO)
        return
    try:
        args.circle_size = float(circle_items[0])
    except Exception:
        logger.error("circle size must be a finite number > 0.")
        raise SystemExit(1)
    if (not np.isfinite(args.circle_size)) or float(args.circle_size) <= 0.0:
        logger.error("circle size must be > 0.")
        raise SystemExit(1)
    if len(circle_items) >= 2:
        try:
            args.circle_track_ratio = float(circle_items[1])
        except Exception:
            logger.error("circle track ratio must be a finite number in [0,1].")
            raise SystemExit(1)
    else:
        args.circle_track_ratio = float(_DEFAULT_CIRCLE_TRACK_RATIO)
    if (
        (not np.isfinite(args.circle_track_ratio))
        or float(args.circle_track_ratio) < 0.0
        or float(args.circle_track_ratio) > 1.0
    ):
        logger.error("circle track ratio must be in [0,1].")
        raise SystemExit(1)


def _postgarfield_prepare_plot_args(args, logger: logging.Logger) -> None:
    try:
        args.palette_spec = _parse_palette_spec(args.palette)
    except ValueError as e:
        logger.error(str(e))
        raise SystemExit(1)

    try:
        args.scatter_size_spec = _parse_scatter_size_spec(args.scatter_size)
    except ValueError as e:
        logger.error(str(e))
        raise SystemExit(1)
    args._postgwas_single_scatter_size = _resolve_single_series_value(
        args.scatter_size_spec,
        default=float(_DEFAULT_SCATTER_SIZE),
    )

    try:
        args.alpha_spec = _parse_alpha_spec(args.alpha)
    except ValueError as e:
        logger.error(str(e))
        raise SystemExit(1)
    args._postgwas_single_alpha = (
        float(args.alpha_spec[0])
        if args.alpha_spec is not None and len(args.alpha_spec) > 0
        else None
    )

    try:
        args.marker_spec = _parse_marker_spec(args.marker)
    except ValueError as e:
        logger.error(str(e))
        raise SystemExit(1)
    args._postgwas_single_marker = _resolve_single_marker(args.marker_spec)

    if args.fontsize is not None:
        try:
            args.fontsize = float(args.fontsize)
        except Exception:
            logger.error("fontsize must be a finite number > 0.")
            raise SystemExit(1)
        if (not np.isfinite(args.fontsize)) or float(args.fontsize) <= 0.0:
            logger.error("fontsize must be > 0.")
            raise SystemExit(1)
    args._postgwas_base_fontsize = (
        float(args.fontsize)
        if args.fontsize is not None
        else float(_POSTGWAS_DEFAULT_FONT_SIZE)
    )

    if args.fontstyle is not None:
        try:
            font_family, font_display, _match_mode = _resolve_postgwas_fontstyle(args.fontstyle)
        except ValueError as e:
            logger.error(str(e))
            raise SystemExit(1)
        args._postgwas_font_family = font_family
        args._postgwas_font_display = font_display
    else:
        args._postgwas_font_family = ""
        args._postgwas_font_display = "auto"

    if args.ylim is not None:
        try:
            args.ylim_min, args.ylim_max = _parse_ylim_spec(args.ylim)
        except ValueError as e:
            logger.error(str(e))
            raise SystemExit(1)
    else:
        args.ylim_min, args.ylim_max = (None, None)

    if args.circle_interval is None:
        args.circle_interval = float(_DEFAULT_CIRCLE_INTERVAL)
    try:
        args.circle_interval = float(args.circle_interval)
    except Exception:
        logger.error("circle-interval must be a finite number in [0,1].")
        raise SystemExit(1)
    if (
        (not np.isfinite(args.circle_interval))
        or float(args.circle_interval) < 0.0
        or float(args.circle_interval) > 1.0
    ):
        logger.error("circle-interval must be in [0,1].")
        raise SystemExit(1)

    if args.circle_lw is None:
        args.circle_lw = float(_DEFAULT_CIRCLE_LW)
    try:
        args.circle_lw = float(args.circle_lw)
    except Exception:
        logger.error("circle-lw must be a finite number > 0.")
        raise SystemExit(1)
    if (not np.isfinite(args.circle_lw)) or float(args.circle_lw) <= 0.0:
        logger.error("circle-lw must be > 0.")
        raise SystemExit(1)
    args.circle_direction = str(getattr(args, "circle_direction", "out") or "out").strip().lower()
    if args.circle_direction not in {"in", "out"}:
        logger.error("circle direction must be either circle-in or circle-out.")
        raise SystemExit(1)

    args.fullscatter = bool(args.fullscatter)


def _postgarfield_extract_combo_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.shape[0] == 0:
        return df.iloc[0:0].copy()
    if _GARFIELD_ROW_ROLE_COL in df.columns:
        role = df[_GARFIELD_ROW_ROLE_COL].astype(str).str.strip().str.lower()
        combo_mask = role.eq(_GARFIELD_COMBO_ROLE)
        if bool(combo_mask.any()):
            return df.loc[combo_mask].copy()
    if _GARFIELD_GROUP_COL not in df.columns:
        return df.iloc[0:0].copy()
    group_sizes = df.groupby(_GARFIELD_GROUP_COL, sort=False).size()
    multi_groups = set(group_sizes[group_sizes >= 2].index.tolist())
    if len(multi_groups) == 0:
        return df.iloc[0:0].copy()
    group_series = df[_GARFIELD_GROUP_COL].astype(str)
    token_mask = group_series.str.contains(r"[|&*!]", regex=True)
    return df.loc[group_series.isin(multi_groups) & token_mask].copy()


def _postgarfield_build_combo_summary(
    combo_df: pd.DataFrame,
    *,
    requested_p_col: str,
) -> pd.DataFrame:
    work = combo_df.copy()
    work[_GARFIELD_GROUP_COL] = work[_GARFIELD_GROUP_COL].astype(str)
    work[_GARFIELD_P_COL] = pd.to_numeric(work[_GARFIELD_P_COL], errors="coerce")
    has_padj = _GARFIELD_PADJ_COL in work.columns
    if has_padj:
        work[_GARFIELD_PADJ_COL] = pd.to_numeric(work[_GARFIELD_PADJ_COL], errors="coerce")
    else:
        work[_GARFIELD_PADJ_COL] = np.nan
    resolved_requested_p = _postgwas_resolve_input_pvalue_column(
        work.columns,
        requested_p_col,
    )
    work[resolved_requested_p] = pd.to_numeric(work[resolved_requested_p], errors="coerce")
    summary = work.groupby(_GARFIELD_GROUP_COL, sort=False).agg(
        combo_pwald=(_GARFIELD_P_COL, "min"),
        combo_padj=(_GARFIELD_PADJ_COL, "min"),
        combo_requested_p=(resolved_requested_p, "min"),
        combo_n_loci=(_GARFIELD_POS_COL, "size"),
    )
    summary.attrs["requested_p_col"] = str(requested_p_col)
    summary.attrs["resolved_requested_p_col"] = str(resolved_requested_p)
    summary.attrs["has_padj"] = bool(has_padj)
    return summary


def _postgarfield_resolve_sig_groups(
    summary_df: pd.DataFrame,
    *,
    thr: Optional[float],
    requested_p_col: str,
) -> tuple[set[str], Optional[float], str]:
    if summary_df.shape[0] == 0:
        return set(), None, "no combo rows"
    requested_label = str(requested_p_col).strip() or _GARFIELD_P_COL
    resolved_requested_p = str(
        summary_df.attrs.get("resolved_requested_p_col", requested_label)
    ).strip() or requested_label
    requested_vals = pd.to_numeric(summary_df["combo_requested_p"], errors="coerce")
    pwald = pd.to_numeric(summary_df["combo_pwald"], errors="coerce")
    if thr is not None:
        sig_mask = requested_vals <= float(thr)
        return (
            set(summary_df.index[sig_mask].tolist()),
            float(thr),
            f"combo_{resolved_requested_p}<={float(thr):.4g}",
        )

    if bool(summary_df.attrs.get("has_padj", False)):
        padj = pd.to_numeric(summary_df["combo_padj"], errors="coerce")
        sig_mask = padj <= float(_GARFIELD_SIG_PADJ_DEFAULT)
        sig_groups = set(summary_df.index[sig_mask].tolist())
        if len(sig_groups) == 0:
            return set(), None, f"combo_padj<={float(_GARFIELD_SIG_PADJ_DEFAULT):.4g} (none)"
        if resolved_requested_p == _GARFIELD_PADJ_COL:
            thr_p = float(_GARFIELD_SIG_PADJ_DEFAULT)
        else:
            thr_p = float(
                pd.to_numeric(summary_df.loc[list(sig_groups), "combo_pwald"], errors="coerce").max()
            )
        return sig_groups, thr_p, f"combo_padj<={float(_GARFIELD_SIG_PADJ_DEFAULT):.4g}"

    pvals = pd.to_numeric(summary_df["combo_pwald"], errors="coerce")
    n_tests = int(pvals.notna().sum())
    bonferroni = 1.0 / float(max(1, n_tests))
    sig_mask = pvals <= bonferroni
    sig_groups = set(summary_df.index[sig_mask].tolist())
    return sig_groups, bonferroni, f"combo_pwald<=Bonferroni(1/{max(1, n_tests)})"


def _postgarfield_annotate_sig_rows(
    sig_rows: pd.DataFrame,
    *,
    gff_query,
    gff_rust_index,
    bed_annotation_ctx: Optional[dict[str, object]],
    summary_df: pd.DataFrame,
    sig_rule: str,
    sig_thr_p: Optional[float],
) -> pd.DataFrame:
    out = sig_rows.copy()
    out[_GARFIELD_CHR_COL] = out[_GARFIELD_CHR_COL].astype(str)
    out[_GARFIELD_POS_COL] = pd.to_numeric(out[_GARFIELD_POS_COL], errors="coerce")
    out = out.dropna(subset=[_GARFIELD_POS_COL]).copy()
    out[_GARFIELD_POS_COL] = out[_GARFIELD_POS_COL].astype(int)

    desc_values = ["Intergenic;NA;NA"] * int(out.shape[0])
    if out.shape[0] > 0 and gff_rust_index is not None:
        site_index = pd.MultiIndex.from_arrays(
            [
                out[_GARFIELD_CHR_COL].astype(str).tolist(),
                out[_GARFIELD_POS_COL].astype(int).tolist(),
            ]
        )
        desc_values = _format_postgwas_gff_site_desc_many_rust(
            site_index,
            gff_rust_index=gff_rust_index,
            flank_bp=2_000,
        )
    elif out.shape[0] > 0 and gff_query is not None:
        @lru_cache(maxsize=None)
        def _site_desc(chrom: str, pos: int) -> str:
            return str(
                _format_postgwas_gff_site_desc_direct(
                    chrom=chrom,
                    pos=int(pos),
                    gff_query=gff_query,
                    flank_bp=2_000,
                )
            )

        desc_values = [
            _site_desc(str(chrom), int(pos))
            for chrom, pos in zip(
                out[_GARFIELD_CHR_COL].astype(str).tolist(),
                out[_GARFIELD_POS_COL].astype(int).tolist(),
            )
        ]
    elif out.shape[0] > 0 and bed_annotation_ctx is not None:
        site_index = pd.MultiIndex.from_arrays(
            [
                out[_GARFIELD_CHR_COL].astype(str).tolist(),
                out[_GARFIELD_POS_COL].astype(int).tolist(),
            ]
        )
        desc_values = _format_postgwas_bed_site_desc_many(
            site_index,
            annotation_ctx=bed_annotation_ctx,
            flank_bp=2_000,
        )
    out["desc"] = [str(x) for x in desc_values]

    row_label_sets = [set(_postgarfield_split_desc_labels(x)) for x in out["desc"].tolist()]
    group_endpoint_has_cds: dict[str, list[bool]] = {}
    group_endpoint_has_upstream2kb: dict[str, list[bool]] = {}
    for group_id, labels in zip(out[_GARFIELD_GROUP_COL].astype(str).tolist(), row_label_sets):
        group_key = str(group_id)
        group_endpoint_has_cds.setdefault(group_key, []).append("CDS" in labels)
        group_endpoint_has_upstream2kb.setdefault(group_key, []).append("Upstream2kb" in labels)

    group_all_cds: dict[str, bool] = {}
    group_cds_upstream2kb: dict[str, bool] = {}
    for group_id, cds_flags in group_endpoint_has_cds.items():
        up_flags = group_endpoint_has_upstream2kb.get(group_id, [False] * int(len(cds_flags)))
        endpoint_n = int(len(cds_flags))
        all_cds = endpoint_n >= 2 and all(bool(x) for x in cds_flags)
        all_cds_or_up = endpoint_n >= 2 and all(bool(c) or bool(u) for c, u in zip(cds_flags, up_flags))
        any_cds = any(bool(x) for x in cds_flags)
        any_up = any(bool(x) for x in up_flags)
        group_all_cds[group_id] = bool(all_cds)
        group_cds_upstream2kb[group_id] = bool(all_cds_or_up and any_cds and any_up)

    summary_work = summary_df.copy()
    out["_group_all_cds"] = out[_GARFIELD_GROUP_COL].map(group_all_cds).fillna(False).astype(bool)
    out["_group_cds_upstream2kb"] = (
        out[_GARFIELD_GROUP_COL].map(group_cds_upstream2kb).fillna(False).astype(bool)
    )
    out["_combo_pwald_sort"] = (
        out[_GARFIELD_GROUP_COL].map(summary_work["combo_pwald"].to_dict())
    )
    out["_combo_pwald_sort"] = pd.to_numeric(out["_combo_pwald_sort"], errors="coerce").fillna(np.inf)
    out["_chr_sort_key"] = out[_GARFIELD_CHR_COL].map(_chrom_sort_key)
    out = out.sort_values(
        by=["_combo_pwald_sort", _GARFIELD_GROUP_COL, "_chr_sort_key", _GARFIELD_POS_COL],
        ascending=[True, True, True, True],
        kind="mergesort",
    ).drop(columns=["_combo_pwald_sort", "_chr_sort_key"])
    return out


def _postgarfield_build_category_frames(annotated_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "all": annotated_df.copy(),
        "cds": annotated_df.loc[annotated_df["_group_all_cds"]].copy(),
        "cds_upstream2kb": annotated_df.loc[
            annotated_df["_group_cds_upstream2kb"]
        ].copy(),
    }


def _postgarfield_background_from_garfield(
    df: pd.DataFrame,
    *,
    p_col: str,
) -> tuple[pd.DataFrame, list[object]]:
    work = df.copy()
    if _GARFIELD_ROW_ROLE_COL in work.columns:
        role = work[_GARFIELD_ROW_ROLE_COL].astype(str).str.strip().str.lower()
        non_combo = work.loc[~role.eq(_GARFIELD_COMBO_ROLE)].copy()
        if non_combo.shape[0] > 0:
            work = non_combo
    work[_GARFIELD_CHR_COL] = work[_GARFIELD_CHR_COL].astype(str)
    work[_GARFIELD_POS_COL] = pd.to_numeric(work[_GARFIELD_POS_COL], errors="coerce")
    resolved_p_col = _postgwas_resolve_input_pvalue_column(
        work.columns,
        p_col,
    )
    work[resolved_p_col] = pd.to_numeric(work[resolved_p_col], errors="coerce")
    work = work.dropna(subset=[_GARFIELD_POS_COL, resolved_p_col]).copy()
    if work.shape[0] == 0:
        return pd.DataFrame(columns=[_GARFIELD_CHR_COL, _GARFIELD_POS_COL, str(p_col)]), []
    work[_GARFIELD_POS_COL] = work[_GARFIELD_POS_COL].astype(int)
    full_chr_labels = work[_GARFIELD_CHR_COL].drop_duplicates().tolist()
    work = (
        work.groupby([_GARFIELD_CHR_COL, _GARFIELD_POS_COL], as_index=False)[resolved_p_col]
        .min()
        .copy()
    )
    requested_p_col = str(p_col).strip()
    if (
        requested_p_col != ""
        and requested_p_col not in work.columns
        and resolved_p_col in work.columns
    ):
        work[requested_p_col] = work[resolved_p_col]
    return work, full_chr_labels


def _postgarfield_load_background_table(
    garfield_df: pd.DataFrame,
    *,
    gwasfile: Optional[str],
    chr_col: str,
    pos_col: str,
    p_col: str,
) -> tuple[pd.DataFrame, list[object], str]:
    if gwasfile is None:
        bg_df, full_chr_labels = _postgarfield_background_from_garfield(
            garfield_df,
            p_col=p_col,
        )
        return bg_df, full_chr_labels, "GARFIELD singleton/background"
    bg_df, full_chr_labels = _load_postgwas_input_table(
        str(gwasfile),
        chr_col=chr_col,
        pos_col=pos_col,
        p_col=p_col,
        keep_all_columns=False,
    )
    return bg_df, full_chr_labels, os.path.basename(str(gwasfile))


def _postgarfield_build_circle_links_df(
    links_source_df: pd.DataFrame,
    *,
    thr_p: Optional[float],
) -> pd.DataFrame:
    links_df, _meta = _postgwas_build_circle_link_table_from_groups(
        links_source_df,
        group_col=_GARFIELD_GROUP_COL,
        chr_col=_GARFIELD_CHR_COL,
        pos_col=_GARFIELD_POS_COL,
        p_col=_GARFIELD_P_COL,
        type_col=_GARFIELD_GROUP_COL,
        group_tokens=["|", "&", "*"],
    )
    if (
        links_df is not None
        and links_df.shape[0] > 0
        and thr_p is not None
        and np.isfinite(float(thr_p))
        and float(thr_p) > 0.0
        and "link_pvalue" in links_df.columns
    ):
        links_df = links_df.loc[
            pd.to_numeric(links_df["link_pvalue"], errors="coerce") <= float(thr_p)
        ].copy()
    if links_df is None:
        return pd.DataFrame()
    return links_df


def _postgarfield_clear_circle_overlay(ax: plt.Axes) -> None:
    for artist in list(getattr(ax, "_janusx_circle_dynamic_artists", []) or []):
        try:
            artist.remove()
        except Exception:
            pass
    for child_ax in list(getattr(ax, "_janusx_circle_dynamic_axes", []) or []):
        try:
            child_ax.remove()
        except Exception:
            pass
    ax._janusx_circle_dynamic_artists = []
    ax._janusx_circle_dynamic_axes = []


def _postgarfield_create_circle_background(
    *,
    background_df: pd.DataFrame,
    full_chr_labels: list[object],
    chr_col: str,
    pos_col: str,
    p_col: str,
    thr_p: Optional[float],
    args,
) -> tuple[plt.Figure, plt.Axes, GWASPLOT]:
    plotmodel = GWASPLOT(
        background_df,
        chr_col,
        pos_col,
        p_col,
        float(args.interval),
        compression=(not bool(args.fullscatter)),
    )
    plot_colors = _manhattan_colors_for_subset(
        args.palette_spec,
        full_chr_labels,
        background_df[chr_col].drop_duplicates().tolist(),
    )

    circle_threshold = (
        float(_safe_neglog10_p([thr_p])[0])
        if thr_p is not None and np.isfinite(float(thr_p)) and float(thr_p) > 0.0
        else None
    )
    min_logp = float(args.ylim_min) if args.ylim_min is not None else 0.0
    max_logp = float(args.ylim_max) if args.ylim_max is not None else None
    rasterized = _postgwas_should_rasterize_dense_layers(
        args.format,
        n_points=int(background_df.shape[0]),
    )

    fig_circle, ax_circle = plt.subplots(
        figsize=(float(args.circle_size), float(args.circle_size)),
        dpi=300,
    )
    plotmodel.circle_manhattan(
        threshold=circle_threshold,
        color_set=plot_colors,
        ax=ax_circle,
        links_df=None,
        link_type_col="link_type",
        link_pvalue_col="link_pvalue",
        marker=str(args._postgwas_single_marker),
        scatter_size=float(args._postgwas_single_scatter_size),
        scatter_alpha=(
            float(args._postgwas_single_alpha)
            if args._postgwas_single_alpha is not None
            else 0.76
        ),
        track_ratio=float(args.circle_track_ratio),
        link_interval=float(args.circle_interval),
        link_linewidth=float(args.circle_lw),
        min_logp=min_logp,
        max_logp=max_logp,
        y_min=min_logp,
        circle_direction=str(args.circle_direction),
        rasterized=rasterized,
        draw_links=False,
        show_link_colorbar=False,
    )
    return fig_circle, ax_circle, plotmodel


def _postgarfield_snapshot_circle_background(
    *,
    background_df: pd.DataFrame,
    full_chr_labels: list[object],
    chr_col: str,
    pos_col: str,
    p_col: str,
    thr_p: Optional[float],
    args,
) -> tuple[dict[str, object], GWASPLOT]:
    fig_circle, ax_circle, plotmodel = _postgarfield_create_circle_background(
        background_df=background_df,
        full_chr_labels=full_chr_labels,
        chr_col=chr_col,
        pos_col=pos_col,
        p_col=p_col,
        thr_p=thr_p,
        args=args,
    )
    fig_circle.canvas.draw()
    snapshot = {
        "rgba": np.asarray(fig_circle.canvas.buffer_rgba()).copy(),
        "figsize": tuple(float(x) for x in fig_circle.get_size_inches()),
        "dpi": float(fig_circle.dpi),
        "ax_bounds": tuple(float(x) for x in ax_circle.get_position().bounds),
        "xlim": tuple(float(x) for x in ax_circle.get_xlim()),
        "ylim": tuple(float(x) for x in ax_circle.get_ylim()),
    }
    plt.close(fig_circle)
    return snapshot, plotmodel


def _postgarfield_create_circle_overlay_figure(
    background_snapshot: dict[str, object],
) -> tuple[plt.Figure, plt.Axes]:
    fig_circle = plt.figure(
        figsize=tuple(background_snapshot["figsize"]),
        dpi=float(background_snapshot["dpi"]),
    )
    bg_ax = fig_circle.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    bg_ax.imshow(
        np.asarray(background_snapshot["rgba"]),
        origin="upper",
        aspect="auto",
    )
    bg_ax.axis("off")
    ax_circle = fig_circle.add_axes(list(background_snapshot["ax_bounds"]))
    ax_circle.set_zorder(1)
    ax_circle.set_facecolor("none")
    ax_circle.patch.set_alpha(0.0)
    ax_circle.set_xlim(*tuple(background_snapshot["xlim"]))
    ax_circle.set_ylim(*tuple(background_snapshot["ylim"]))
    ax_circle.set_aspect("equal")
    ax_circle.axis("off")
    return fig_circle, ax_circle


def _postgarfield_write_category_outputs(
    category_frames: dict[str, pd.DataFrame],
    *,
    output_stem: str,
    outdir: str,
    fmt: str,
    background_df: pd.DataFrame,
    full_chr_labels: list[object],
    chr_col: str,
    pos_col: str,
    p_col: str,
    thr_p: Optional[float],
    args,
    logger: logging.Logger,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> list[tuple[str, str]]:
    saved_items: list[tuple[str, str]] = []
    n_cats = len(_GARFIELD_CATEGORY_SPECS)
    background_snapshot, plotmodel = _postgarfield_snapshot_circle_background(
        background_df=background_df,
        full_chr_labels=full_chr_labels,
        chr_col=chr_col,
        pos_col=pos_col,
        p_col=p_col,
        thr_p=thr_p,
        args=args,
    )
    plot_colors = _manhattan_colors_for_subset(
        args.palette_spec,
        full_chr_labels,
        background_df[chr_col].drop_duplicates().tolist(),
    )
    circle_threshold = (
        float(_safe_neglog10_p([thr_p])[0])
        if thr_p is not None and np.isfinite(float(thr_p)) and float(thr_p) > 0.0
        else None
    )
    min_logp = float(args.ylim_min) if args.ylim_min is not None else 0.0
    max_logp = float(args.ylim_max) if args.ylim_max is not None else None
    rasterized = _postgwas_should_rasterize_dense_layers(
        args.format,
        n_points=int(background_df.shape[0]),
    )
    for cat_idx, (category, category_desc) in enumerate(_GARFIELD_CATEGORY_SPECS, start=1):
        if progress_callback is not None:
            progress_callback(cat_idx - 1, n_cats, f"Plotting {category}")
        df_cat = category_frames.get(category, pd.DataFrame()).copy()
        out_tsv = os.path.join(outdir, f"{output_stem}.sig.{category}.tsv")
        circle_path = os.path.join(outdir, f"{output_stem}.sig.{category}.circle.{fmt}")
        df_cat_out = _postgarfield_format_output_frame(df_cat)
        df_cat_out.to_csv(out_tsv, sep="\t", index=False)
        saved_items.append((out_tsv, "Summary TSV"))
        logger.info(
            f"{os.path.basename(out_tsv)}: wrote {int(df_cat_out.shape[0])} row(s) for {category_desc}."
        )
        fig_circle, ax_circle = _postgarfield_create_circle_overlay_figure(
            background_snapshot,
        )
        links_df = _postgarfield_build_circle_links_df(
            df_cat,
            thr_p=thr_p,
        )
        plotmodel.circle_manhattan(
            threshold=circle_threshold,
            color_set=plot_colors,
            ax=ax_circle,
            links_df=links_df,
            link_type_col="link_type",
            link_pvalue_col="link_pvalue",
            marker=str(args._postgwas_single_marker),
            scatter_size=float(args._postgwas_single_scatter_size),
            scatter_alpha=(
                float(args._postgwas_single_alpha)
                if args._postgwas_single_alpha is not None
                else 0.76
            ),
            track_ratio=float(args.circle_track_ratio),
            link_interval=float(args.circle_interval),
            link_linewidth=float(args.circle_lw),
            min_logp=min_logp,
            max_logp=max_logp,
            y_min=min_logp,
            circle_direction=str(args.circle_direction),
            rasterized=rasterized,
            draw_background=False,
            draw_scatter=False,
            draw_links=True,
            show_link_legend=False,
            show_link_colorbar=True,
        )
        _save_figure(fig_circle, circle_path)
        saved_items.append((circle_path, "Circle plot"))
        _postgarfield_clear_circle_overlay(ax_circle)
        plt.close(fig_circle)
        logger.info(f"{os.path.basename(circle_path)}: circle plot saved.")
        if progress_callback is not None:
            progress_callback(cat_idx, n_cats, f"Saved {category}")
    return saved_items


def main(argv: Optional[list[str]] = None) -> None:
    warn_deprecated_alias_usage(("-threshold", "--threshold"), replacement="-thr/--thr")
    t_start = time.monotonic()

    parser = CliArgumentParser(
        prog="jx postgarfield",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog([
            "jx postgarfield -i trait.garfield.fvlmm.tsv -gff genes.gff3.gz",
            "jx postgarfield -i trait.garfield.fvlmm.tsv -gff genes.gff3.gz -gwasfile trait.gwas.tsv --circle 6 0.4",
            "jx postgarfield -i trait.garfield.fvlmm.tsv -bed genes.txt",
        ]),
    )
    required_group = parser.add_argument_group("Required Arguments")
    required_group.add_argument(
        "-i", "--input", dest="garfield", nargs="+", required=True,
        help="GARFIELD interaction result file(s), typically *.fvlmm.tsv.",
    )
    anno_group = required_group.add_mutually_exclusive_group(required=True)
    anno_group.add_argument(
        "-gff", "--gff", dest="gff", default=None,
        help="GFF/GFF3 annotation file for interaction endpoint annotation.",
    )
    anno_group.add_argument(
        "-bed", "--bed", dest="bed", default=None,
        help="BED-like annotation text file for interaction endpoint annotation. Delimiter auto-detects tab/comma/space.",
    )

    optional_group = parser.add_argument_group("Optional Arguments")
    optional_group.add_argument(
        "-gwasfile", "--gwasfile", nargs="+", default=None,
        help=(
            "Optional GWAS result file(s) used only as circular Manhattan scatter background. "
            "Provide either 1 file for all inputs or one file per -i input."
        ),
    )
    optional_group.add_argument(
        "-thr", "--thr", dest="thr", type=float, default=None,
        help=(
            "Interaction p-value threshold for GARFIELD links. "
            "If omitted, new GARFIELD files use a group-level Bonferroni threshold "
            "(1/number of interaction groups); legacy files with padj retain padj<=0.05 compatibility."
        ),
    )
    optional_group.add_argument(
        "-threshold", "--threshold", dest="thr", type=float, default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    optional_group.add_argument(
        "-chr", "--chr", dest="chr", type=str, default="chrom",
        help="Background GWAS chromosome column (default: %(default)s).",
    )
    optional_group.add_argument(
        "-pos", "--pos", dest="pos", type=str, default="pos",
        help="Background GWAS position column (default: %(default)s).",
    )
    optional_group.add_argument(
        "-pvalue", "--pvalue", dest="pvalue", type=str, default="pwald",
        help="Background GWAS p-value column (default: %(default)s).",
    )
    optional_group.add_argument(
        "-interval", "--interval", type=float, default=0.5,
        help="Chromosome-gap ratio for circular Manhattan x-axis spacing in [0,1]. Default: %(default)s.",
    )
    optional_group.add_argument(
        "-circle", "--circle", dest="circle", type=float, nargs="*", default=None,
        help=(
            "Enable circular Manhattan plotting. Accepts 0, 1, or 2 values: "
            "--circle, --circle <size_in>, or --circle <size_in> <track_ratio>. "
            "Defaults: size=8.5 in, track_ratio=0.5."
        ),
    )
    optional_group.add_argument(
        "-circle-interval", "--circle-interval", dest="circle_interval", type=float,
        default=_DEFAULT_CIRCLE_INTERVAL,
        help="Relative gap between the scatter ring and interaction links in [0,1]. Default: %(default)s.",
    )
    optional_group.add_argument(
        "-circle-lw", "--circle-lw", dest="circle_lw", type=float,
        default=_DEFAULT_CIRCLE_LW,
        help="Interaction curve line width for circular Manhattan. Default: %(default)s.",
    )
    circle_dir_group = optional_group.add_mutually_exclusive_group(required=False)
    circle_dir_group.add_argument(
        "-circle-in", "--circle-in",
        dest="circle_direction",
        action="store_const",
        const="in",
        help="Draw circular Manhattan values toward the center (0 at the outer ring edge).",
    )
    circle_dir_group.add_argument(
        "-circle-out", "--circle-out",
        dest="circle_direction",
        action="store_const",
        const="out",
        help="Draw circular Manhattan values away from the center (current default).",
    )
    optional_group.add_argument(
        "-palette", "--palette", dest="palette", type=str, default=None,
        help="Circle Manhattan palette, compatible with postgwas --palette.",
    )
    optional_group.add_argument(
        "-scatter-size", "--scatter-size", nargs="+", default=[str(_DEFAULT_SCATTER_SIZE)],
        help="Scatter marker size, compatible with postgwas --scatter-size.",
    )
    optional_group.add_argument(
        "-alpha", "--alpha", nargs="+", default=None,
        help="Scatter alpha in [0,1], compatible with postgwas --alpha.",
    )
    optional_group.add_argument(
        "-marker", "--marker", type=str, default="o",
        help="Scatter marker, compatible with postgwas --marker.",
    )
    optional_group.add_argument(
        "-ylim", "--ylim", nargs="+", default=None,
        help="Shared y-range for circle Manhattan, compatible with postgwas --ylim.",
    )
    optional_group.add_argument(
        "-fontsize", "--fontsize", type=float, default=None,
        help="Unified plot font size, compatible with postgwas --fontsize.",
    )
    optional_group.add_argument(
        "-fontstyle", "--fontstyle", "-fontstype", "--fontstype",
        dest="fontstyle", type=str, default=None,
        help="Unified plot font family or font file path, compatible with postgwas.",
    )
    optional_group.add_argument(
        "-full", "--full", "-fullscatter", "--fullscatter",
        dest="fullscatter", action="store_true", default=False,
        help="Disable scatter compression for the circle background.",
    )
    optional_group.add_argument(
        "-fmt", "--fmt", dest="format", type=str, default="png",
        help="Output figure format: pdf, png, svg, tif (default: %(default)s).",
    )
    add_common_runtime_args(
        optional_group,
        out=True,
        out_default=".",
        out_help_profile="plot_annotation",
        thread=True,
        default_threads=detect_effective_threads(),
        memory=True,
        verbose=True,
    )
    add_common_prefix_arg(optional_group, default=None, help_profile="inferred_input")

    args = parser.parse_args(argv)
    resolve_common_runtime(args, parser, apply_device=False)
    args.anno_file = _resolve_postgwas_annotation_file(args)
    args._postgarfield_annotation_kind = _resolve_postgwas_annotation_kind(
        gff=getattr(args, "gff", None),
        bed=getattr(args, "bed", None),
        anno_file=args.anno_file,
    )
    auto_prefix = (
        _strip_postgwas_input_suffix(args.garfield[0])
        if len(args.garfield) == 1 else "postgarfield"
    )
    out_dir, outprefix, out_stem = apply_output_prefix_compat(
        args,
        auto_prefix,
        argv=argv,
        fallback_prefix="postgarfield",
    )
    os.makedirs(out_dir, mode=0o755, exist_ok=True)
    log_path = f"{outprefix}.postGARFIELD.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    detected_threads = detect_effective_threads()
    requested_threads = int(args.thread)
    if int(args.thread) <= 0:
        args.thread = int(detected_threads)
    if int(args.thread) > int(detected_threads):
        logger.warning(
            f"Warning: Requested threads={requested_threads} exceeds detected available={detected_threads}; "
            f"using {int(detected_threads)}."
        )
        args.thread = int(detected_threads)
    apply_blas_thread_env(int(args.thread))

    if (not np.isfinite(float(args.interval))) or float(args.interval) < 0.0 or float(args.interval) > 1.0:
        logger.error("interval must be in [0,1].")
        raise SystemExit(1)

    _postgarfield_parse_circle(args, logger)
    _postgarfield_prepare_plot_args(args, logger)

    try:
        bg_files = _postgarfield_expand_optional_files(
            args.gwasfile,
            len(args.garfield),
            label="-gwasfile/--gwasfile",
        )
    except ValueError as e:
        logger.error(str(e))
        raise SystemExit(1)

    checks: list[bool] = [
        ensure_file_exists(logger, str(path), "GARFIELD result file")
        for path in list(args.garfield)
    ]
    checks.append(ensure_file_exists(logger, str(args.anno_file), "Annotation file"))
    for bg in bg_files:
        if bg is not None:
            checks.append(ensure_file_exists(logger, str(bg), "GWAS background file"))
    if not ensure_all_true(checks):
        raise SystemExit(1)

    emit_cli_config_and_log(
        logger,
        module_name="Post-GARFIELD",
        config_title="POST-GARFIELD CONFIG",
        args=args,
        sections=[
            (
                "General",
                [
                    ("GARFIELD files", ", ".join([os.path.basename(str(x)) for x in list(args.garfield)])),
                    ("Annotation", str(args.anno_file)),
                    ("GWAS background", "auto(singleton fallback)" if args.gwasfile is None else ", ".join([os.path.basename(str(x)) for x in list(args.gwasfile)])),
                    ("Background Chr|Pos|P", f"{args.chr}|{args.pos}|{args.pvalue}"),
                    ("Threshold", str(args.thr) if args.thr is not None else "auto Bonferroni(1/n_combo)"),
                    ("Circle", f"size={float(args.circle_size):g}, track_ratio={float(args.circle_track_ratio):g}, gap={float(args.circle_interval):g}, lw={float(args.circle_lw):g}, dir={str(args.circle_direction)}"),
                    ("Output format", str(args.format)),
                ],
            )
        ],
        requested_threads=int(requested_threads),
        using_threads=int(args.thread),
        detected_threads=int(detected_threads),
        output_extra_rows=[("Output dir", args.out)],
        command_argv=argv,
        default_prog="jx postgarfield",
        line_max_chars=_gwas_terminal_config_line_max_chars(60),
    )

    total_datasets = len(args.garfield)
    columns = [
        Column("dataset", "Dataset", align="left", min_width=14, max_width=24),
        Column("groups", "Groups", align="left", fmt="int", min_width=7, optional=True, agg="sum"),
        Column("sig", "Sig", align="left", fmt="int", min_width=5, agg="sum"),
        Column("plots", "Plots", align="left", fmt="int", min_width=6, optional=True, agg="sum"),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    reporter = RunReporter(
        module="Post-GARFIELD",
        logger=logger,
        columns=columns,
        total_tasks=max(1, total_datasets),
        output_dir=out_dir,
        output_prefix=out_stem,
        log_path=log_path,
        task_unit="datasets",
        suppress_legacy_file_info=True,
        run_start_ts=t_start,
        progress_mode=getattr(args, "progress", None),
    )

    peak_rss_bytes: int | None = None
    run_status: str | None = None
    run_error: str | None = None
    failed_datasets = 0

    def _sample_rss() -> int | None:
        nonlocal peak_rss_bytes
        cur_rss, _ = get_process_rss_bytes()
        if cur_rss is not None:
            peak_rss_bytes = cur_rss if peak_rss_bytes is None else max(peak_rss_bytes, cur_rss)
        return cur_rss

    try:
        _apply_postgwas_matplotlib_style(args)
        reporter.begin_preparation()
        with reporter.prep_stage("Building annotation index"):
            anno_is_gff = _postgwas_annotation_is_gff(
                args.anno_file,
                annotation_kind=getattr(args, "_postgarfield_annotation_kind", None),
            )
            gff_rust_index = (
                _postgwas_get_gff_rust_index(str(args.anno_file), use_shared=True)
                if anno_is_gff
                else None
            )
            gff_query = (
                None
                if not anno_is_gff
                else (
                    None
                    if gff_rust_index is not None
                    else _postgwas_get_gff_query(str(args.anno_file), use_shared=True)
                )
            )
            bed_annotation_ctx = (
                None
                if anno_is_gff
                else _build_postgwas_bed_annotation_context(
                    readanno(
                        str(args.anno_file),
                        _ANNO_DESC_KEY,
                        annotation_kind=getattr(args, "_postgarfield_annotation_kind", None),
                    )
                )
            )
            if anno_is_gff and gff_rust_index is None and gff_query is None:
                err_msg = f"Failed to build GFF annotation index: {args.anno_file}"
                logger.error(err_msg)
                run_status = "FAILED"
                run_error = err_msg
                raise SystemExit(1)
        reporter.prep(f"Annotation ready: {os.path.basename(str(args.anno_file))}")

        reporter.set_column_hints(
            {"dataset": [os.path.basename(str(p)) for p in list(args.garfield)]}
        )
        reporter.begin_tasks()

        n_steps = 1 + len(_GARFIELD_CATEGORY_SPECS)
        for idx, garfield_file in enumerate(list(args.garfield), start=1):
            background_file = bg_files[idx - 1]
            output_stem = _resolve_postgwas_output_stem(str(garfield_file), args.prefix)
            ds_label = os.path.basename(str(garfield_file))
            task_t0 = time.monotonic()
            with reporter.task(ds_label) as task:
                try:
                    logger.info(f"[{idx}/{total_datasets}] Processing {ds_label} ...")
                    with task.stage("Loading & annotating"):
                        task.progress(0, n_steps, stage="Loading & annotating")
                        garfield_df = pd.read_csv(str(garfield_file), sep="\t")
                        required_cols = {
                            _GARFIELD_GROUP_COL,
                            _GARFIELD_CHR_COL,
                            _GARFIELD_POS_COL,
                            _GARFIELD_P_COL,
                        }
                        missing_cols = [col for col in required_cols if col not in garfield_df.columns]
                        if len(missing_cols) > 0:
                            raise ValueError(
                                f"{ds_label}: missing required GARFIELD columns: " + ", ".join(missing_cols)
                            )

                        combo_df = _postgarfield_extract_combo_rows(garfield_df)
                        summary_df = _postgarfield_build_combo_summary(
                            combo_df,
                            requested_p_col=str(args.pvalue),
                        )
                        sig_groups, sig_thr_p, sig_rule = _postgarfield_resolve_sig_groups(
                            summary_df,
                            thr=args.thr,
                            requested_p_col=str(args.pvalue),
                        )
                        sig_rows = combo_df.loc[
                            combo_df[_GARFIELD_GROUP_COL].astype(str).isin(sig_groups)
                        ].copy()
                        annotated_df = _postgarfield_annotate_sig_rows(
                            sig_rows,
                            gff_query=gff_query,
                            gff_rust_index=gff_rust_index,
                            bed_annotation_ctx=bed_annotation_ctx,
                            summary_df=summary_df,
                            sig_rule=sig_rule,
                            sig_thr_p=sig_thr_p,
                        )
                        category_frames = _postgarfield_build_category_frames(annotated_df)

                        background_df, full_chr_labels, bg_desc = _postgarfield_load_background_table(
                            garfield_df,
                            gwasfile=background_file,
                            chr_col=str(args.chr),
                            pos_col=str(args.pos),
                            p_col=str(args.pvalue),
                        )
                        if background_df.shape[0] == 0:
                            raise ValueError(
                                f"{ds_label}: background scatter table is empty (source={bg_desc})."
                            )

                        logger.info(
                            f"{ds_label}: "
                            f"combo groups={int(summary_df.shape[0])}, "
                            f"significant groups={int(len(sig_groups))}, "
                            f"sig_rule={sig_rule}, "
                            f"sig_pthr={f'{float(sig_thr_p):.4g}' if sig_thr_p is not None else 'NA'}, "
                            f"background={bg_desc}."
                        )

                    with task.stage("Writing tables & circle plots"):
                        task.progress(1, n_steps, stage="Writing tables & circle plots")
                        written_items = _postgarfield_write_category_outputs(
                            category_frames,
                            output_stem=output_stem,
                            outdir=args.out,
                            fmt=str(args.format),
                            background_df=background_df,
                            full_chr_labels=full_chr_labels,
                            chr_col=str(args.chr),
                            pos_col=str(args.pos),
                            p_col=str(args.pvalue),
                            thr_p=sig_thr_p,
                            args=args,
                            logger=logger,
                            progress_callback=lambda done, total, st, _t=task: _t.progress(
                                1 + done, 1 + total, stage=st
                            ),
                        )
                    for path, kind in written_items:
                        task.artifact(path, kind)
                    n_plots = sum(1 for _p, k in written_items if k == "Circle plot")
                    task.result(
                        dataset=ds_label,
                        groups=int(summary_df.shape[0]),
                        sig=int(len(sig_groups)),
                        plots=int(n_plots),
                        time_s=max(0.0, time.monotonic() - task_t0),
                        rss_bytes=_sample_rss(),
                    )
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    failed_datasets += 1
                    task.result(
                        status="FAILED",
                        error=str(exc) or exc.__class__.__name__,
                        dataset=ds_label,
                        groups=None,
                        sig=None,
                        plots=0,
                        time_s=max(0.0, time.monotonic() - task_t0),
                        rss_bytes=_sample_rss(),
                    )
                    reporter.warn(f"{ds_label} failed: {exc}")
                    logger.error(f"{ds_label} failed: {exc}")

        if failed_datasets > 0:
            run_status = "FAILED" if failed_datasets == total_datasets else "PARTIAL"
            run_error = f"{failed_datasets}/{total_datasets} dataset(s) failed"
            raise SystemExit(1)
    except KeyboardInterrupt:
        run_status = "CANCELLED"
        run_error = "Interrupted by user (Ctrl+C)"
        raise
    except SystemExit as exc:
        if exc.code not in (None, 0) and run_status is None:
            run_status = "FAILED"
        raise
    except Exception as exc:
        run_status = "FAILED"
        run_error = str(exc) or exc.__class__.__name__
        logger.error(f"Post-GARFIELD failed: {exc}")
        raise
    finally:
        reporter.finish(
            status=run_status,
            error=run_error,
            extra_stats=build_rss_stats(task_sampled_peak_bytes=peak_rss_bytes),
        )


if __name__ == "__main__":
    from janusx.script._common.interrupt import install_interrupt_handlers

    install_interrupt_handlers()
    main()
