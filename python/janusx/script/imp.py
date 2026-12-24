"""Stream genotype windows through the native Rust Beagle-style imp module."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import logging
import math
import os
import sys
import time
from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from janusx import janusx as jxrs
from janusx._plink import open_text_auto, pvar_path_for_prefix
from ._common import interrupt as _interrupt_mod
from ._common.cli_args import add_common_runtime_args, resolve_common_runtime
from ._common.cli_core import (
    CliArgumentParser,
    cli_help_formatter,
    minimal_help_epilog,
)
from ._common.cli_ranges import (
    format_normalized_range,
    format_normalized_ranges,
    normalize_chromosome_key,
    parse_cli_range,
    parse_cli_ranges,
)
from ._common.config_render import (
    emit_cli_config_and_log,
    set_verbose_debug,
)
from ._common.grmio import genotype_cache_prefix
from ._common.log import get_log_path, setup_logging
from ._common.pathcheck import format_path_for_display, safe_expanduser
from ._common.reporting import (
    Column,
    RunReporter,
    StageReporter,
    TaskReporter,
    build_rss_stats,
    get_process_rss_bytes,
)
from ._common.threads import detect_effective_threads


_IMP_PREFLIGHT_RSS_NUMERATOR = 5
_IMP_PREFLIGHT_RSS_DENOMINATOR = 3


def _format_mode(mode: str) -> str:
    return {
        "phase": "Phasing",
        "phasing-imputation": "Phasing&Imputing",
        "reference-imputation": "Reference imputation",
    }.get(str(mode), str(mode).replace("-", " ").title())


def _open_text_input(path: Path):
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    if str(path).lower().endswith(".zst"):
        return open_text_auto(str(path))
    return path.open(mode="rt", encoding="utf-8", newline="")


class _GeneticMap:
    def __init__(
        self,
        by_chromosome: dict[str, list[tuple[int, float]]] | None = None,
        *,
        use_fallback: bool = False,
    ) -> None:
        self.by_chromosome = by_chromosome or {}
        self.use_fallback = use_fallback

    @classmethod
    def from_plink(cls, path: Path) -> "_GeneticMap":
        by_chromosome: dict[str, list[tuple[int, float]]] = {}
        with path.open(mode="rt", encoding="utf-8") as handle:
            for line_idx, raw in enumerate(handle):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split()
                if len(fields) < 4:
                    if line_idx == 0 and any(field.lower() == "chr" for field in fields):
                        continue
                    raise ValueError(
                        f"{path}:{line_idx + 1}: expected PLINK map columns CHR SNP CM BP"
                    )
                try:
                    cm = float(fields[2])
                    position = int(fields[3])
                except ValueError as exc:
                    raise ValueError(
                        f"{path}:{line_idx + 1}: invalid genetic-map row"
                    ) from exc
                if position <= 0 or not math.isfinite(cm) or cm < 0.0:
                    raise ValueError(
                        f"{path}:{line_idx + 1}: map positions must be positive "
                        "bp and finite nonnegative cM"
                    )
                points = by_chromosome.setdefault(str(fields[0]), [])
                if points and (position < points[-1][0] or cm < points[-1][1]):
                    raise ValueError(
                        f"{path}:{line_idx + 1}: map positions must be "
                        "nondecreasing within each chromosome"
                    )
                points.append((position, cm))
        if not by_chromosome:
            raise ValueError(f"{path}: genetic map contains no data rows")
        return cls(by_chromosome)

    @classmethod
    def fallback(cls) -> "_GeneticMap":
        return cls(use_fallback=True)

    def cm_at(self, chrom: str, position: int) -> float:
        points = self.by_chromosome.get(chrom)
        if points is None:
            if self.use_fallback:
                return float(position) / 1_000_000.0
            raise ValueError(f"genetic map has no chromosome {chrom}")
        if len(points) == 1:
            return points[0][1] + (position - points[0][0]) / 1_000_000.0
        upper = bisect_left(points, position, key=lambda point: point[0])
        if upper == 0:
            min_cm = points[0][1] + 5.0
            right = bisect_left(points, min_cm, key=lambda point: point[1])
            left, right = points[0], points[min(right, len(points) - 1)]
        elif upper >= len(points):
            last = len(points) - 1
            min_cm = points[last][1] - 5.0
            lower = bisect_left(points, min_cm, key=lambda point: point[1])
            left_index = (
                lower
                if lower < len(points) and points[lower][1] == min_cm
                else lower - 1
            )
            left, right = points[min(left_index, last - 1)], points[last]
        elif points[upper][0] == position:
            return points[upper][1]
        else:
            left, right = points[upper - 1], points[upper]
        if left[0] == right[0]:
            return left[1]
        fraction = (position - left[0]) / (right[0] - left[0])
        return left[1] + fraction * (right[1] - left[1])

    def base_pos_at(self, chrom: str, cm: float) -> int:
        if not math.isfinite(cm):
            raise ValueError("genetic map boundary must be finite")
        if self.use_fallback:
            rounded = cm * 1_000_000.0
        else:
            points = self.by_chromosome.get(chrom)
            if not points:
                raise ValueError(f"genetic map has no positions for chromosome {chrom}")
            if len(points) == 1:
                rounded = points[0][0] + (cm - points[0][1]) * 1_000_000.0
            else:
                last = len(points) - 1
                upper = bisect_left(points, cm, key=lambda point: point[1])
                if upper < len(points) and points[upper][1] == cm:
                    return points[upper][0]
                if cm < points[0][1]:
                    threshold = points[0][1] + 5.0
                    upper_boundary = bisect_left(
                        points, threshold, key=lambda point: point[1]
                    )
                    left, right = 0, min(upper_boundary, last)
                elif cm > points[last][1]:
                    threshold = points[last][1] - 5.0
                    upper_boundary = bisect_left(
                        points, threshold, key=lambda point: point[1]
                    )
                    left = min(max(upper_boundary - 1, 0), last - 1)
                    right = last
                else:
                    left = min(max(upper - 1, 0), last - 1)
                    right = min(upper, last)
                left_bp, left_cm = points[left]
                right_bp, right_cm = points[right]
                if left_cm == right_cm:
                    rounded = float(left_bp)
                else:
                    rounded = left_bp + (
                        (cm - left_cm) / (right_cm - left_cm)
                    ) * (right_bp - left_bp)
        if not math.isfinite(rounded) or rounded < 0.0 or rounded > 2**64 - 1:
            raise ValueError(f"genetic position {cm} cM has no valid base position")
        return math.floor(rounded + 0.5)


def _initial_pbwt_max_chunk_markers(
    cm_positions: array,
    threads: int,
) -> int:
    marker_count = len(cm_positions)
    if marker_count == 0:
        return 0
    logical_chunks = max(int(threads), 1)
    total_cm = float(cm_positions[-1] - cm_positions[0])
    advance_cm = max(total_cm / logical_chunks, 2.0)
    maximum = 0
    start = 0
    end = bisect_right(cm_positions, cm_positions[0] + advance_cm)
    while end < marker_count:
        maximum = max(maximum, end - start)
        start = bisect_left(cm_positions, cm_positions[end] - 0.5)
        next_end = bisect_right(cm_positions, cm_positions[end] + advance_cm)
        if next_end <= end:
            raise ValueError("initial PBWT window partition did not advance")
        end = next_end
    return max(maximum, marker_count - start)


def _build_region_intervals(
    region,
) -> dict[str, list[tuple[int | None, int | None]]] | None:
    if not region:
        return None
    regions = region if isinstance(region, (list, tuple)) else (region,)
    grouped: dict[str, list[tuple[int | None, int | None]]] = {}
    for item in regions:
        grouped.setdefault(item.chrom_key, []).append(
            (
                None if item.start is None else int(item.start),
                None if item.end is None else int(item.end),
            )
        )
    merged_by_chrom: dict[str, list[tuple[int | None, int | None]]] = {}
    for chrom_key, intervals in grouped.items():
        if any(start is None and end is None for start, end in intervals):
            merged_by_chrom[chrom_key] = [(None, None)]
            continue
        concrete = sorted(
            (
                0 if start is None else start,
                sys.maxsize if end is None else end,
            )
            for start, end in intervals
        )
        merged: list[tuple[int | None, int | None]] = []
        for start, end in concrete:
            if merged and merged[-1][1] is not None and start <= merged[-1][1] + 1:
                prev_start, prev_end = merged[-1]
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))
        merged_by_chrom[chrom_key] = merged
    return merged_by_chrom


def _region_interval_index(
    intervals_by_chrom: dict[str, list[tuple[int | None, int | None]]] | None,
    chrom: str,
    position: int,
) -> int | None:
    if intervals_by_chrom is None:
        return None
    intervals = intervals_by_chrom.get(normalize_chromosome_key(chrom))
    if not intervals:
        return None
    for idx, (start, end) in enumerate(intervals):
        if (start is None or position >= start) and (end is None or position <= end):
            return idx
    return None


class _MetadataWindowCursor:
    def __init__(
        self,
        records: Iterator[tuple[str, int]],
        map_data: _GeneticMap,
        window_cm: float,
        overlap_cm: float,
        window_markers: int,
        threads: int,
        region=None,
    ) -> None:
        self.records = records
        self.map = map_data
        self.window_cm = window_cm
        self.overlap_cm = overlap_cm
        self.window_markers = window_markers
        self.threads = threads
        self.region_intervals = _build_region_intervals(region)
        self.pending: tuple[str, int, float] | None = None
        self.carry_positions = array("Q")
        self.carry_cm = array("d")
        self.carry_chromosome: str | None = None
        self.last_chromosome: str | None = None
        self.last_position = 0
        self.last_cm = -math.inf
        self.exhausted = False
        self.seen_chromosomes: set[str] = set()

    def next_window(self) -> tuple[int, int, float] | None:
        if self.exhausted and not self.carry_positions and self.pending is None:
            return None
        window_positions = self.carry_positions
        window_cm = self.carry_cm
        carry_chromosome = self.carry_chromosome
        self.carry_positions = array("Q")
        self.carry_cm = array("d")
        self.carry_chromosome = None
        retained_overlap_rows = len(window_positions)
        if retained_overlap_rows and self.pending is None and not self.exhausted:
            self.pending = self._read_next()
            self.exhausted = self.pending is None

        if self.pending is not None:
            pending_chrom, position, cm = self.pending
            self.pending = None
            if not window_positions:
                chrom = pending_chrom
                window_positions.append(position)
                window_cm.append(cm)
            else:
                chrom = carry_chromosome or ""
                self.pending = (pending_chrom, position, cm)
        elif window_positions:
            chrom = carry_chromosome or ""
        else:
            first = self._read_next()
            if first is None:
                self.exhausted = True
                return None
            chrom, position, cm = first
            window_positions.append(position)
            window_cm.append(cm)
        if not window_positions:
            return None

        active_interval = _region_interval_index(
            self.region_intervals, chrom, int(window_positions[0])
        )
        start_cm = window_cm[0]
        if retained_overlap_rows:
            pending_same_interval = (
                self.pending is not None
                and self.pending[0] == chrom
                and _region_interval_index(
                    self.region_intervals, self.pending[0], int(self.pending[1])
                )
                == active_interval
            )
            end_cm = (
                self.pending[2] + self.window_cm - self.overlap_cm
                if pending_same_interval
                else start_cm + self.window_cm
            )
        else:
            end_cm = start_cm + self.window_cm
        end_position = self.map.base_pos_at(chrom, end_cm)
        hit_chromosome_boundary = False
        hit_cm_boundary = False
        while len(window_positions) < self.window_markers and not self.exhausted:
            record = self._read_next()
            if record is None:
                self.exhausted = True
                break
            next_chrom, next_position, next_cm = record
            if next_chrom != chrom or (
                self.region_intervals is not None
                and _region_interval_index(
                    self.region_intervals, next_chrom, int(next_position)
                )
                != active_interval
            ):
                self.pending = record
                hit_chromosome_boundary = True
                break
            if next_position >= end_position:
                self.pending = record
                hit_cm_boundary = True
                break
            window_positions.append(next_position)
            window_cm.append(next_cm)

        marker_cap_reached = len(window_positions) >= self.window_markers
        no_new_rows_after_overlap = len(window_positions) == retained_overlap_rows
        terminal = self.exhausted or hit_chromosome_boundary or (
            hit_cm_boundary and no_new_rows_after_overlap
        )
        if terminal:
            carry_start = len(window_positions)
            outgoing_phase_carry_len = 0
        else:
            overlap_start_cm = max(
                window_cm[-1] - self.overlap_cm,
                window_cm[0],
            )
            overlap_start_position = self.map.base_pos_at(chrom, overlap_start_cm)
            low = max(
                len(window_positions) - max(self.window_markers >> 2, 1),
                0,
            )
            insertion = bisect_left(
                window_positions,
                overlap_start_position,
                lo=low,
            )
            candidate = (
                insertion
                if insertion < len(window_positions)
                and window_positions[insertion] == overlap_start_position
                else max(insertion - 1, 0)
            )
            candidate_position = window_positions[candidate]
            overlap_start = bisect_left(window_positions, candidate_position)
            splice = (len(window_positions) + overlap_start) >> 1
            carry_start = overlap_start
            outgoing_phase_carry_len = splice - overlap_start

        retained_positions = window_positions[carry_start:]
        retained_cm = window_cm[carry_start:]
        if marker_cap_reached and len(retained_positions) >= self.window_markers:
            removed = len(retained_positions) - (self.window_markers - 1)
            retained_positions = retained_positions[removed:]
            retained_cm = retained_cm[removed:]
            outgoing_phase_carry_len = max(
                outgoing_phase_carry_len - removed,
                0,
            )
        self.carry_positions = retained_positions
        self.carry_cm = retained_cm
        self.carry_chromosome = chrom if retained_positions else None
        return (
            len(window_positions),
            _initial_pbwt_max_chunk_markers(window_cm, self.threads),
            float(window_cm[-1] - window_cm[0]),
        )

    def _read_next(self) -> tuple[str, int, float] | None:
        if self.pending is not None:
            record = self.pending
            self.pending = None
            return record
        try:
            chrom, position = next(self.records)
        except StopIteration:
            return None
        if self.last_chromosome is not None:
            if chrom == self.last_chromosome:
                if position < self.last_position:
                    raise ValueError(
                        f"input positions are not sorted: {chrom}:{position} "
                        f"follows {self.last_chromosome}:{self.last_position}"
                    )
            else:
                self.seen_chromosomes.add(self.last_chromosome)
                if chrom in self.seen_chromosomes:
                    raise ValueError(
                        f"input chromosome {chrom} reappears after another chromosome"
                    )
                self.last_cm = -math.inf
        cm = self.map.cm_at(chrom, position)
        if cm + sys.float_info.epsilon < self.last_cm:
            raise ValueError(
                f"genetic positions decrease at {chrom}:{position} "
                f"({cm} cM after {self.last_cm} cM)"
            )
        self.last_chromosome = chrom
        self.last_position = position
        self.last_cm = cm
        return chrom, position, cm


@dataclass(frozen=True)
class _WindowInspection:
    samples: int
    markers: int
    windows: int
    max_window_markers: int
    max_initial_pbwt_chunk_markers: int = 0
    max_window_cm_span: float = 0.0
    estimated_peak_rss_bytes: int = 0
    estimated: bool = False
    mode: str = "exact"
    index_status: str | None = None


def _marker_in_region(
    chrom: object,
    position: object,
    region,
) -> bool:
    if not region:
        return True
    regions = region if isinstance(region, (list, tuple)) else (region,)
    chrom_key = normalize_chromosome_key(chrom)
    parsed_position = int(position)
    for item in regions:
        if chrom_key != item.chrom_key:
            continue
        if (item.start is None or parsed_position >= int(item.start)) and (
            item.end is None or parsed_position <= int(item.end)
        ):
            return True
    return False


def _plain_marker_records(
    path: Path,
    *,
    chrom_index: int,
    position_index: int,
    region,
) -> Iterator[tuple[str, int]]:
    with _open_text_input(path) as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) <= max(chrom_index, position_index):
                raise ValueError(f"{path}: malformed marker row")
            chrom = str(fields[chrom_index])
            position = int(fields[position_index])
            if _marker_in_region(chrom, position, region):
                yield chrom, position


def _count_sample_rows(path: Path) -> int:
    count = 0
    with _open_text_input(path) as handle:
        for raw in handle:
            line = raw.strip()
            if line and not line.startswith("#"):
                count += 1
    return count


def _window_layout(
    records: Iterable[tuple[str, int]],
    *,
    map_data: _GeneticMap,
    window_cm: float,
    overlap_cm: float,
    window_markers: int,
    threads: int,
    region=None,
) -> tuple[int, int, int, int, float]:
    marker_count = 0

    def counted_records() -> Iterator[tuple[str, int]]:
        nonlocal marker_count
        for record in records:
            marker_count += 1
            yield record

    cursor = _MetadataWindowCursor(
        counted_records(),
        map_data,
        window_cm,
        overlap_cm,
        window_markers,
        threads,
        region=region,
    )
    windows = 0
    max_window_markers = 0
    max_initial_pbwt_chunk_markers = 0
    max_window_cm_span = 0.0
    while True:
        layout = cursor.next_window()
        if layout is None:
            break
        observed, initial_pbwt_markers, window_cm_span = layout
        windows += 1
        max_window_markers = max(max_window_markers, observed)
        max_initial_pbwt_chunk_markers = max(
            max_initial_pbwt_chunk_markers,
            initial_pbwt_markers,
        )
        max_window_cm_span = max(max_window_cm_span, window_cm_span)
    return (
        marker_count,
        windows,
        max_window_markers,
        max_initial_pbwt_chunk_markers,
        max_window_cm_span,
    )


def _inspect_target_dimensions(
    target_kind: str,
    target: Path,
    region,
    *,
    map_path: Path | None,
    window_cm: float,
    overlap_cm: float,
    window_markers: int,
    threads: int,
) -> _WindowInspection:
    map_data = (
        _GeneticMap.fallback()
        if map_path is None
        else _GeneticMap.from_plink(map_path)
    )
    if target_kind == "bfile":
        samples = _count_sample_rows(Path(f"{target}.fam"))
        (
            markers,
            windows,
            max_window_markers,
            max_initial_pbwt_chunk_markers,
            max_window_cm_span,
        ) = _window_layout(
            _plain_marker_records(
                Path(f"{target}.bim"),
                chrom_index=0,
                position_index=3,
                region=region,
            ),
            map_data=map_data,
            window_cm=window_cm,
            overlap_cm=overlap_cm,
            window_markers=window_markers,
            threads=threads,
            region=region,
        )
        return _WindowInspection(
            samples,
            markers,
            windows,
            max_window_markers,
            max_initial_pbwt_chunk_markers,
            max_window_cm_span,
        )
    if target_kind == "pfile":
        samples = _count_sample_rows(Path(f"{target}.psam"))
        (
            markers,
            windows,
            max_window_markers,
            max_initial_pbwt_chunk_markers,
            max_window_cm_span,
        ) = _window_layout(
            _plain_marker_records(
                Path(pvar_path_for_prefix(str(target))),
                chrom_index=0,
                position_index=1,
                region=region,
            ),
            map_data=map_data,
            window_cm=window_cm,
            overlap_cm=overlap_cm,
            window_markers=window_markers,
            threads=threads,
            region=region,
        )
        return _WindowInspection(
            samples,
            markers,
            windows,
            max_window_markers,
            max_initial_pbwt_chunk_markers,
            max_window_cm_span,
        )
    if target_kind == "vcf":
        if hasattr(jxrs, "imp_inspect_vcf"):
            regions_payload = [
                {
                    "chrom": item.chrom_key,
                    "start": item.start,
                    "end": item.end,
                }
                for item in (
                    region
                    if isinstance(region, (list, tuple))
                    else ((region,) if region else ())
                )
            ]
            sample_threshold_bytes: int | None = None
            exact_env = str(os.environ.get("JX_IMP_PREFLIGHT_EXACT", "")).strip().lower()
            if exact_env in {"1", "true", "yes", "on"}:
                sample_threshold_bytes = 0
            else:
                mb_env = str(os.environ.get("JX_IMP_PREFLIGHT_SAMPLE_MB", "")).strip()
                if mb_env:
                    try:
                        sample_threshold_bytes = max(0, int(mb_env)) * 1024 * 1024
                    except ValueError:
                        sample_threshold_bytes = None
            raw_json = jxrs.imp_inspect_vcf(
                str(target),
                json.dumps(regions_payload),
                None if map_path is None else str(map_path),
                float(window_cm),
                float(overlap_cm),
                int(window_markers),
                int(max(1, threads)),
                sample_threshold_bytes,
            )
            info = json.loads(raw_json)
            return _WindowInspection(
                samples=int(info["samples"]),
                markers=int(info["markers"]),
                windows=int(info["windows"]),
                max_window_markers=int(info["max_window_markers"]),
                max_initial_pbwt_chunk_markers=int(
                    info["max_initial_pbwt_chunk_markers"]
                ),
                max_window_cm_span=float(info["max_window_cm_span"]),
                estimated=bool(info.get("estimated", False)),
                mode=str(info.get("mode", "exact")),
                index_status=(
                    None
                    if info.get("index_status") is None
                    else str(info["index_status"])
                ),
            )

        samples = 0

        def records() -> Iterator[tuple[str, int]]:
            nonlocal samples
            is_gz = str(target).lower().endswith(".gz")
            opener = gzip.open if is_gz else open
            with opener(target, mode="rb") as handle:
                for raw in handle:
                    if not raw or raw.isspace():
                        continue
                    if raw.startswith(b"#"):
                        if raw.startswith(b"#CHROM"):
                            samples = max(0, len(raw.rstrip(b"\r\n").split(b"\t")) - 9)
                        continue
                    # Only split the first two columns (CHROM, POS) instead of all sample genotypes.
                    fields = raw.split(b"\t", 2)
                    if len(fields) < 2:
                        raise ValueError(f"{target}: malformed VCF marker row")
                    chrom = fields[0].decode("utf-8", errors="replace").strip()
                    position = int(fields[1])
                    if _marker_in_region(chrom, position, region):
                        yield chrom, position

        (
            markers,
            windows,
            max_window_markers,
            max_initial_pbwt_chunk_markers,
            max_window_cm_span,
        ) = _window_layout(
            records(),
            map_data=map_data,
            window_cm=window_cm,
            overlap_cm=overlap_cm,
            window_markers=window_markers,
            threads=threads,
            region=region,
        )
        return _WindowInspection(
            samples,
            markers,
            windows,
            max_window_markers,
            max_initial_pbwt_chunk_markers,
            max_window_cm_span,
        )
    if target_kind == "hmp":
        samples = 0
        header_seen = False

        def records() -> Iterator[tuple[str, int]]:
            nonlocal samples, header_seen
            with _open_text_input(target) as handle:
                for raw in handle:
                    line = raw.strip()
                    if not line or line.startswith("#"):
                        continue
                    fields = line.split()
                    if not header_seen:
                        samples = max(0, len(fields) - 11)
                        header_seen = True
                        continue
                    if len(fields) < 4:
                        raise ValueError(f"{target}: malformed HapMap marker row")
                    chrom = str(fields[2])
                    position = int(fields[3])
                    if _marker_in_region(chrom, position, region):
                        yield chrom, position

        (
            markers,
            windows,
            max_window_markers,
            max_initial_pbwt_chunk_markers,
            max_window_cm_span,
        ) = _window_layout(
            records(),
            map_data=map_data,
            window_cm=window_cm,
            overlap_cm=overlap_cm,
            window_markers=window_markers,
            threads=threads,
            region=region,
        )
        return _WindowInspection(
            samples,
            markers,
            windows,
            max_window_markers,
            max_initial_pbwt_chunk_markers,
            max_window_cm_span,
        )
    raise ValueError(f"unsupported target kind for progress inspection: {target_kind}")


def _inspect_reference_dimensions(
    reference: Path | None,
    region,
    *,
    map_path: Path | None,
    window_cm: float,
    overlap_cm: float,
    window_markers: int,
    threads: int,
) -> _WindowInspection | None:
    if reference is None:
        return None
    lower = str(reference).lower()
    reference_kind = (
        "vcf"
        if lower.endswith(".vcf") or lower.endswith(".vcf.gz")
        else "pfile"
    )
    return _inspect_target_dimensions(
        reference_kind,
        reference,
        region,
        map_path=map_path,
        window_cm=window_cm,
        overlap_cm=overlap_cm,
        window_markers=window_markers,
        threads=threads,
    )


def _process_rss_bytes() -> int:
    cur, peak = get_process_rss_bytes()
    return int(max(cur or 0, peak or 0))


def _set_preflight_estimate(
    inspection: _WindowInspection,
    *,
    options: dict[str, object],
    reference_inspection: _WindowInspection | None,
) -> _WindowInspection:
    reference_samples = (
        0 if reference_inspection is None else reference_inspection.samples
    )
    reference_markers = (
        0 if reference_inspection is None else reference_inspection.max_window_markers
    )
    union_markers = min(
        int(options["window_markers"]),
        max(inspection.max_window_markers, reference_markers),
    )
    window_cm_span = max(
        inspection.max_window_cm_span,
        0.0
        if reference_inspection is None
        else reference_inspection.max_window_cm_span,
    )
    window_bytes = int(
        jxrs.imp_estimate_window_bytes(
            json.dumps(options),
            inspection.samples,
            reference_samples,
            max(inspection.max_window_markers, 1),
            max(reference_markers, 0),
            max(union_markers, 1),
            max(inspection.max_initial_pbwt_chunk_markers, 1),
            max(float(window_cm_span), 0.0),
        )
    )
    # The active-window model does not include resident allocator, reader, and
    # streaming-pipeline retention. Calibrate only that dynamic component
    # against observed HPC peaks; the process baseline is already included.
    window_bytes = (
        window_bytes * _IMP_PREFLIGHT_RSS_NUMERATOR
        + _IMP_PREFLIGHT_RSS_DENOMINATOR
        - 1
    ) // _IMP_PREFLIGHT_RSS_DENOMINATOR
    return _WindowInspection(
        samples=inspection.samples,
        markers=inspection.markers,
        windows=inspection.windows,
        max_window_markers=inspection.max_window_markers,
        max_initial_pbwt_chunk_markers=(
            inspection.max_initial_pbwt_chunk_markers
        ),
        max_window_cm_span=inspection.max_window_cm_span,
        estimated_peak_rss_bytes=max(_process_rss_bytes(), 0) + window_bytes,
        estimated=bool(inspection.estimated or (reference_inspection is not None and reference_inspection.estimated)),
        mode=inspection.mode,
        index_status=inspection.index_status,
    )

def _output_destination(prefix: Path, output_format: str) -> Path:
    prefix = safe_expanduser(prefix)
    lower = str(prefix).lower()
    if output_format == "vcf":
        if lower.endswith(".vcf.gz") or lower.endswith(".vcf"):
            return prefix
        return Path(f"{prefix}.vcf.gz")
    for suffix in (".pgen", ".pvar.zst", ".pvar", ".psam"):
        if lower.endswith(suffix):
            return Path(str(prefix)[: -len(suffix)])
    return prefix


def _output_prefix(value: Path) -> Path:
    """Return the user-facing run prefix without a genotype output suffix."""
    path = safe_expanduser(value)
    lower = str(path).lower()
    for suffix in (".vcf.gz", ".vcf", ".pgen", ".pvar.zst", ".pvar", ".psam"):
        if lower.endswith(suffix):
            return Path(str(path)[: -len(suffix)])
    return path


def _resolve_reference_arg(value: str | None) -> Path | None:
    if value is None:
        return None
    path = safe_expanduser(value)
    lower = str(path).lower()
    if lower.endswith(".vcf") or lower.endswith(".vcf.gz"):
        if not path.is_file():
            raise ValueError(f"reference VCF not found: {path}")
        return path
    for suffix in (".pgen", ".pvar.zst", ".pvar", ".psam"):
        if lower.endswith(suffix):
            path = Path(str(path)[: -len(suffix)])
            break
    members = [
        Path(f"{path}.pgen"),
        Path(pvar_path_for_prefix(str(path))),
        Path(f"{path}.psam"),
    ]
    if not all(member.is_file() for member in members):
        raise ValueError(
            "reference must be a complete pfile prefix with .pgen/.pvar/.psam "
            f"or a VCF file: {value}"
        )
    return path


def _hmp_cache_prefix(hmp: Path, cache_dir: str | Path | None = None) -> Path:
    hmp = safe_expanduser(hmp)
    stat = hmp.stat()
    resolved = str(hmp.resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]
    base = Path(
        genotype_cache_prefix(
            str(hmp),
            cache_dir=None if cache_dir is None else str(cache_dir),
        )
    )
    version = f"v{int(stat.st_size)}-{int(stat.st_mtime_ns)}"
    return Path(f"{base}.{digest}.{version}.imp")


def _strip_input_suffix(path: Path, suffixes: tuple[str, ...]) -> Path:
    lower = str(path).lower()
    for suffix in suffixes:
        if lower.endswith(suffix):
            return Path(str(path)[: -len(suffix)])
    return path


def _selected_target(args: argparse.Namespace) -> tuple[str, Path]:
    for kind in ("bfile", "pfile", "vcf", "hmp"):
        value = getattr(args, kind)
        if value is not None:
            path = safe_expanduser(value)
            if kind == "bfile":
                return kind, _strip_input_suffix(path, (".bed", ".bim", ".fam"))
            if kind == "pfile":
                return kind, _strip_input_suffix(
                    path, (".pgen", ".pvar.zst", ".pvar", ".psam")
                )
            if not path.is_file():
                raise ValueError(f"{kind} input not found: {path}")
            lower = str(path).lower()
            if kind == "vcf" and not (
                lower.endswith(".vcf") or lower.endswith(".vcf.gz")
            ):
                raise ValueError(f"-vcf expects a .vcf or .vcf.gz filename: {path}")
            if kind == "hmp" and not (
                lower.endswith(".hmp") or lower.endswith(".hmp.gz")
            ):
                raise ValueError(f"-hmp expects a .hmp or .hmp.gz filename: {path}")
            return kind, path
    raise ValueError("one target input is required")


def _pfile_cache_complete(prefix: Path) -> bool:
    return (
        Path(f"{prefix}.pgen").is_file()
        and Path(pvar_path_for_prefix(str(prefix))).is_file()
        and Path(f"{prefix}.psam").is_file()
    )




def _diagnostic_site(value: str | None) -> dict[str, object] | None:
    if value is None:
        return None
    try:
        chrom, position, sample = value.split(":", 2)
        parsed_position = int(position)
    except (ValueError, TypeError) as exc:
        raise ValueError("--trace-site expects CHROM:POS:SAMPLE") from exc
    if not chrom or not sample or parsed_position <= 0:
        raise ValueError("--trace-site expects nonempty CHROM/SAMPLE and a positive POS")
    return {"chrom": chrom, "position": parsed_position, "sample": sample}


def _validate_modes(
    *,
    reference: str | Path | None,
    only_phase: bool,
    ap: bool,
    gp: bool,
    output_format: str,
) -> str:
    if only_phase:
        if ap or gp:
            raise ValueError("--ap and --gp require reference imputation and cannot be used with -only-phase")
        return "phase"
    if (ap or gp) and reference is None:
        raise ValueError("--ap and --gp require -ref")
    if (ap or gp) and str(output_format).lower() != "vcf":
        raise ValueError("--ap and --gp require VCF output")
    if reference is not None:
        return "reference-imputation"
    return "phasing-imputation"


def _is_interrupt_exception(exc: BaseException) -> bool:
    """Return True if `exc` represents a user SIGINT/KeyboardInterrupt (including PyO3-wrapped)."""
    if isinstance(exc, KeyboardInterrupt):
        return True
    if bool(getattr(_interrupt_mod, "_SIGINT_RECEIVED", False)):
        return True
    if isinstance(exc, RuntimeError) and "KeyboardInterrupt" in str(exc):
        return True
    return False


class _ImpPrepProgressBridge:
    """Bridge Rust HMP->PFILE conversion callbacks into a Preparation StageReporter."""

    def __init__(
        self,
        stage: StageReporter,
        *,
        total: int | None = None,
        sample_rss=None,
    ) -> None:
        self._stage = stage
        self._total = None if total is None or total <= 0 else int(total)
        self._sample_rss = sample_rss

    def __call__(
        self,
        stage: str,
        chrom: str,
        window_index: int,
        markers: int,
        variants_written: int,
        samples: int,
    ) -> None:
        if self._sample_rss is not None:
            self._sample_rss()
        if self._total is not None and str(stage) not in {"prepare"}:
            done_val = (
                self._total
                if str(stage) in {"cache_done", "complete"}
                else min(self._total, int(max(0, variants_written)))
            )
            self._stage.progress(done_val, self._total)


def _resolve_task_progress_plan(
    mode: str,
    inspection: _WindowInspection | None,
    reference_inspection: _WindowInspection | None,
) -> tuple[int | None, str, int | None]:
    """Choose (total, unit, total_windows) for the live IMP task progress bar."""
    total_windows = (
        int(inspection.windows)
        if (inspection is not None and int(inspection.windows) > 0)
        else None
    )
    target_markers = (
        int(inspection.markers)
        if (inspection is not None and int(inspection.markers) > 0)
        else 0
    )
    ref_markers = (
        int(reference_inspection.markers)
        if (reference_inspection is not None and int(reference_inspection.markers) > 0)
        else 0
    )
    if mode == "reference-imputation":
        if ref_markers > 0:
            return max(target_markers, ref_markers), "variants", total_windows
        if total_windows is not None:
            return total_windows * 4, "windows", total_windows
        if target_markers > 0:
            return target_markers, "variants", total_windows
        return None, "none", None
    if target_markers > 0:
        return target_markers, "variants", total_windows
    if total_windows is not None:
        return total_windows * 4, "windows", total_windows
    return None, "none", None


class _ImpProgressReporter:
    """Bridge Rust IMP progress callbacks into RunReporter/TaskReporter."""

    _WINDOW_SUBSTEPS = {
        "read": 0,
        "reference": 1,
        "direct": 1,
        "phase": 1,
        "impute": 2,
        "write": 3,
        "window_done": 4,
    }
    _STAGE_TOKENS = {
        "read": "read",
        "reference": "ref",
        "direct": "direct",
        "phase": "phase",
        "impute": "impute",
        "write": "write",
    }

    def __init__(
        self,
        task: TaskReporter,
        *,
        total: int | None = None,
        unit: str = "variants",
        total_windows: int | None = None,
        task_label: str = "IMP",
        imputation_mode: bool = False,
        reporter: RunReporter | None = None,
        sample_rss=None,
    ) -> None:
        self._task = task
        self._total = None if total is None or total <= 0 else int(total)
        self._unit = str(unit or "variants")
        self._total_windows = (
            None if total_windows is None or total_windows <= 0 else int(total_windows)
        )
        self._task_label = str(task_label).strip() or "IMP"
        self._imputation_mode = bool(imputation_mode)
        self._reporter = reporter
        self._sample_rss = sample_rss
        self._interactive = bool(getattr(getattr(task, "_run", None), "interactive", False))
        self._last_stage: str | None = None
        self._last_done = 0
        self._last_logged_window: int | None = None
        if self._total is not None:
            self._task.progress(
                0,
                self._total,
                stage=("preparing" if self._interactive else None),
            )

    def _format_stage_label(self, stage: str, chrom: str, window_index: int) -> str:
        if stage == "prepare":
            return "preparing"
        if stage in {"cache", "cache_done"}:
            return "caching"
        if stage == "complete":
            return "done"
        chrom_disp = (
            f"chr{chrom}"
            if chrom and not chrom.lower().startswith("chr")
            else chrom
        )
        if self._total_windows == 1:
            tok = self._STAGE_TOKENS.get(stage)
            if chrom_disp and tok:
                return f"{chrom_disp} {tok}"
            return chrom_disp or (tok or "")
        return chrom_disp or (self._STAGE_TOKENS.get(stage) or "")

    def _compute_done(self, stage: str, window_index: int, variants_written: int) -> int:
        assert self._total is not None
        if stage == "complete":
            return self._total
        if stage in {"prepare", "cache", "cache_done"}:
            return self._last_done
        cap = max(0, self._total - 1)
        if self._unit == "windows":
            offset = self._WINDOW_SUBSTEPS.get(stage, 0)
            raw_done = window_index * 4 + offset
            return min(cap, max(0, raw_done))
        raw_done = variants_written
        if raw_done <= 0 and self._total_windows is not None and self._total_windows > 0:
            completed_wins = window_index + (1 if stage == "window_done" else 0)
            if completed_wins > 0:
                raw_done = int(self._total * min(completed_wins, self._total_windows) // self._total_windows)
        return min(cap, max(0, raw_done))

    def __call__(
        self,
        stage: str,
        chrom: str,
        window_index: int,
        markers: int,
        variants_written: int,
        samples: int,
    ) -> None:
        stage = str(stage)
        chrom = str(chrom)
        window_index = int(max(0, window_index))
        markers = int(max(0, markers))
        variants_written = int(max(0, variants_written))
        if self._sample_rss is not None:
            self._sample_rss()

        desc = self._format_stage_label(stage, chrom, window_index)
        if self._total is not None:
            done_val = max(self._last_done, self._compute_done(stage, window_index, variants_written))
            self._last_done = done_val
            self._task.progress(
                done_val,
                self._total,
                stage=(desc if self._interactive else None),
            )
        elif desc != self._last_stage and stage != "complete":
            self._last_stage = desc
            self._task.begin_stage(desc)

        if self._reporter is not None:
            if stage == "window_done" and window_index != self._last_logged_window:
                self._last_logged_window = window_index
                win_no = window_index + 1
                win_str = (
                    f"{win_no}/{self._total_windows}"
                    if self._total_windows is not None
                    else str(win_no)
                )
                chrom_part = f" ({chrom})" if chrom else ""
                self._reporter.log_info(
                    f"Window {win_str}{chrom_part}: {markers:,} target markers, "
                    f"{variants_written:,} variants written"
                )


def build_parser(argv: Sequence[str] | None = None) -> CliArgumentParser:
    argv_tokens = list(sys.argv[1:] if argv is None else argv)
    show_dev_help = "-dev" in argv_tokens or "--dev" in argv_tokens

    def help_text(text: str, *, advanced: bool = False):
        return (str(text), argparse.SUPPRESS)[bool(advanced and not show_dev_help)]

    parser = CliArgumentParser(
        prog="jx imp",
        formatter_class=cli_help_formatter(),
        epilog=minimal_help_epilog(
            [
                "jx imp -vcf target.vcf.gz -cpute -o phased -fmt vcf",
                "jx imp -pfile target -ref reference -gpute -fmt pfile -o imputed",
                "jx imp -hmp target.hmp.gz -cpute -fmt pfile -o phased",
                "jx imp -bfile target -ref reference.vcf.gz -cpute -o imputed",
                "jx imp -h -dev",
            ]
        ),
    )
    parser.add_argument(
        "-dev",
        "--dev",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )

    engine_group = parser.add_argument_group(
        "Engine Arguments (Required: Select exactly one)"
    )
    engine_choice = engine_group.add_mutually_exclusive_group(required=True)
    engine_choice.add_argument(
        "-cpute",
        "--cpute",
        action="store_true",
        default=False,
        help="Run Beagle-aligned CPU phasing and imputation engine.",
    )
    engine_choice.add_argument(
        "-gpute",
        "--gpute",
        action="store_true",
        default=False,
        help="Run GPU-native phasing and imputation engine (Metal/CUDA).",
    )

    genotype = parser.add_argument_group(
        "Genotype Arguments (Required: Select exactly one)"
    )
    target = genotype.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "-bfile",
        "--bfile",
        help="Input PLINK BED prefix (.bed/.bim/.fam).",
    )
    target.add_argument(
        "-pfile",
        "--pfile",
        help="Input PLINK 2 PGEN prefix (.pgen/.pvar/.psam).",
    )
    target.add_argument(
        "-vcf",
        "--vcf",
        help="Input genotype file in VCF format (.vcf or .vcf.gz).",
    )
    target.add_argument(
        "-hmp",
        "--hmp",
        help=(
            "Input genotype file in HMP format (.hmp or .hmp.gz). "
            "HMP is converted to a reusable PFILE cache before processing."
        ),
    )

    reference = parser.add_argument_group("Reference Arguments")
    reference.add_argument(
        "-ref",
        "--reference",
        help=(
            "Fully phased reference as a VCF filename or PGEN prefix. "
            "The format is detected automatically."
        ),
    )
    reference.add_argument(
        "-map",
        "--map",
        help="PLINK genetic map with CHR, SNP, CM, and BP columns.",
    )
    reference.add_argument(
        "-bimrange",
        "--bimrange",
        type=str,
        action="append",
        default=None,
        metavar="CHR[:START:END]",
        help=(
            "Restrict output to one or more chromosomes or inclusive physical "
            "intervals. Repeat the flag for multiple entries (e.g. "
            "-bimrange 1 -bimrange 2 -bimrange 3:0:100); comma-separated items "
            "are also accepted. Use bp or Mb suffixes when units would be "
            "ambiguous."
        ),
    )

    model = parser.add_argument_group("Phasing / Imputation Arguments")
    model.add_argument(
        "-w",
        "--window",
        type=float,
        default=40.0,
        help="Window length in cM (default: %(default)s).",
    )
    model.add_argument(
        "-overlap",
        "--overlap",
        type=float,
        default=2.0,
        help="Window overlap in cM (default: %(default)s).",
    )
    model.add_argument(
        "-window-markers",
        type=int,
        default=4_000_000,
        help="Maximum target markers per window (default: %(default)s).",
    )
    model.add_argument(
        "-phase-states",
        type=int,
        default=280,
        help=help_text(
            "Number of phasing HMM states (default: %(default)s).",
            advanced=True,
        ),
    )
    model.add_argument(
        "-imp-states",
        type=int,
        default=1_600,
        help=help_text(
            (
                "Maximum imputation states. Adaptive sizing uses fewer states when "
                "the reference panel is smaller (default: %(default)s)."
            ),
            advanced=True,
        ),
    )
    model.add_argument(
        "--no-adaptive-states",
        dest="adaptive_states",
        action="store_false",
        default=True,
        help=help_text("Use the fixed -imp-states value.", advanced=True),
    )
    model.add_argument(
        "-burnin",
        type=int,
        default=3,
        help=help_text(
            "Number of EM burn-in rounds per window (default: %(default)s).",
            advanced=True,
        ),
    )
    model.add_argument(
        "-iterations",
        type=int,
        default=12,
        help=help_text(
            "Number of EM parameter-update rounds per window (default: %(default)s).",
            advanced=True,
        ),
    )
    model.add_argument(
        "-initial-lr",
        type=float,
        default=100_000.0,
        help=help_text(
            "Initial phasing likelihood-ratio threshold (default: %(default)s).",
            advanced=True,
        ),
    )
    model.add_argument(
        "-ne",
        type=int,
        default=100_000,
        help=help_text(
            (
                "Effective population size used by phasing transitions "
                "(default: %(default)s)."
            ),
        ),
    )
    model.add_argument(
        "-err",
        type=float,
        default=None,
        help=(
            "Allele error-rate override (default: auto, "
            "1/[2+2H(0.5+ln H)], where H is the total target+reference "
            "haplotype count)."
        ),
    )
    model.add_argument(
        "--no-em",
        dest="em",
        action="store_false",
        default=True,
        help=help_text("Disable EM parameter updates.", advanced=True),
    )
    model.add_argument(
        "-only-phase",
        "--only-phase",
        dest="only_phase",
        action="store_true",
        help="Phase target genotypes without reference-marker imputation; -ref may still assist phasing.",
    )
    parser.set_defaults(only_phase=False)
    model.add_argument(
        "-imp-segment",
        type=float,
        default=6.0,
        help=help_text(
            (
                "Genetic length in cM of each local PBWT donor segment "
                "(default: %(default)s)."
            ),
            advanced=True,
        ),
    )
    model.add_argument(
        "-imp-step",
        type=float,
        default=0.1,
        help=help_text(
            (
                "Beagle compatibility value (default: %(default)s). "
                "Custom matching steps are not implemented."
            ),
            advanced=True,
        ),
    )
    model.add_argument(
        "-imp-nsteps",
        type=int,
        default=7,
        help=help_text(
            (
                "Beagle compatibility value (default: %(default)s). "
                "Custom matching steps are not implemented."
            ),
            advanced=True,
        ),
    )
    model.add_argument(
        "-cluster",
        type=float,
        default=0.005,
        help=help_text(
            "Maximum genetic distance (cM) within an HMM marker cluster "
            "(default: %(default)s; use 0 to disable clustering).",
            advanced=True,
        ),
    )
    model.add_argument(
        "--assume-global-phase",
        dest="assume_global_phase",
        action="store_true",
        help=help_text(
            (
                "Allow a fully phased PGEN target to bypass phasing when global "
                "phase continuity is known externally."
            ),
            advanced=True,
        ),
    )
    parser.set_defaults(assume_global_phase=False)

    output = parser.add_argument_group("Output Arguments")
    output.add_argument(
        "-o",
        "--out",
        required=True,
        help=(
            "Output prefix. VCF output appends .vcf.gz; PFILE output creates "
            ".pgen, .pvar, and .psam."
        ),
    )
    output.add_argument(
        "-fmt",
        "--format",
        choices=("vcf", "pfile"),
        default="vcf",
        help="Output genotype format (default: %(default)s).",
    )
    output.add_argument(
        "--ap",
        action="store_true",
        help=help_text(
            "Write AP1/AP2 haplotype probabilities when imputing.",
            advanced=True,
        ),
    )
    output.add_argument(
        "--gp",
        action="store_true",
        help=help_text(
            "Write GP genotype probabilities when imputing.",
            advanced=True,
        ),
    )

    runtime = parser.add_argument_group("Runtime Arguments")
    add_common_runtime_args(
        runtime,
        thread=True,
        default_threads=None,
        thread_dest="threads",
        thread_help_text="Number of CPU threads (default: auto-detected).",
        memory=True,
        verbose=True,
    )
    runtime.add_argument(
        "-seed",
        type=int,
        default=-99_999,
        help=help_text("Random seed (default: %(default)s).", advanced=True),
    )
    diagnostics = parser.add_argument_group("Diagnostics")
    diagnostics.add_argument(
        "--trace-site",
        default=None,
        metavar="CHROM:POS:SAMPLE",
        help=help_text(
            (
                "Write per-round PhaseBaum forward/backward state vectors for one "
                "target site."
            ),
            advanced=True,
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    wall_started = time.monotonic()
    argv_tokens = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser(argv_tokens)
    args = parser.parse_args(argv_tokens)
    resolve_common_runtime(args, parser, apply_device=False)
    set_verbose_debug(bool(getattr(args, "verbose", False)))
    if args.threads is None:
        args.threads = max(1, int(detect_effective_threads()))
    if args.threads <= 0:
        parser.error("-t/--thread must be positive")
    use_gpu_engine = bool(getattr(args, "gpute", False))
    if use_gpu_engine:
        probe = getattr(jxrs, "bed2bit_gpu_backend_info", None)
        if not callable(probe):
            parser.error("-gpute requires a JanusX extension with GPU backend detection")
        gpu_info = str(probe()).strip()
        if not gpu_info.lower().startswith(("metal:", "cuda:")):
            parser.error(
                "-gpute requires an available Metal or CUDA GPU backend; "
                "use -cpute for the Beagle-aligned CPU engine."
            )
    try:
        target_kind, target = _selected_target(args)
        reference = _resolve_reference_arg(args.reference)
        mode = _validate_modes(
            reference=reference,
            only_phase=bool(args.only_phase),
            ap=bool(args.ap),
            gp=bool(args.gp),
            output_format=args.format,
        )
        regions = (
            None
            if not args.bimrange
            else parse_cli_ranges(args.bimrange, allow_chrom_only=True)
        )
        diagnostic_site = _diagnostic_site(args.trace_site)
        from ._common.outprefix import validate_output_prefix_arg

        args.out = validate_output_prefix_arg(str(args.out), auto_prefix="imp")
    except ValueError as exc:
        parser.error(str(exc))

    output_prefix = _output_prefix(Path(args.out))
    output = _output_destination(output_prefix, args.format)
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = str(output_prefix) + ".log"
    logger: logging.Logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    target_display = format_path_for_display(str(target))
    progress_target_label = (
        target_display
        if len(target_display) <= 56
        else os.path.basename(str(target).rstrip("/\\"))
    )
    input_format = {
        "bfile": "PLINK BED",
        "pfile": "PLINK 2 PGEN",
        "vcf": "VCF",
        "hmp": "HapMap",
    }.get(target_kind, target_kind.upper())
    reference_label = (
        "None" if reference is None else format_path_for_display(str(reference))
    )
    region_label = (
        "Whole input" if not regions else format_normalized_ranges(regions)
    )
    mode_label = _format_mode(mode)
    progress_label = (
        "Phasing"
        if bool(args.only_phase)
        else "Phasing&Imputing"
    )
    engine_label = "GPU (-gpute)" if use_gpu_engine else "CPU (-cpute)"
    general_config_rows: list[tuple[str, object]] = [
        ("Engine", engine_label),
        ("Genotype file", target_display),
        ("Input format", input_format),
        ("Reference", reference_label),
        ("Region", region_label),
        ("Mode", mode_label),
        ("Output format", str(args.format).upper()),
        ("Window", f"{float(args.window):g} cM"),
        ("Overlap", f"{float(args.overlap):g} cM"),
        ("Marker cap", f"{int(args.window_markers):,}"),
        ("Phase states", f"{int(args.phase_states):,}"),
        ("Imputation states", f"{int(args.imp_states):,}"),
        ("Seed", int(args.seed)),
    ]

    emit_cli_config_and_log(
        logger,
        module_name="imp",
        config_title="IMP CONFIG",
        args=args,
        sections=[("General", general_config_rows)],
        using_threads=int(args.threads),
        output_prefix=str(output_prefix),
        command_argv=argv_tokens,
        default_prog="jx imp",
        line_max_chars=60,
        include_vram_limit=False,
    )

    columns = [
        Column("task", "Task", align="left", min_width=12, max_width=24),
        Column("samples", "Samples", align="right", fmt="int", min_width=8, optional=True),
        Column("variants", "Variants", align="right", fmt="int", min_width=11, optional=True),
        Column("windows", "Windows", align="right", fmt="int", min_width=8, optional=True),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    reporter = RunReporter(
        module="imp",
        logger=logger,
        columns=columns,
        total_tasks=1,
        output_dir=str(output_prefix.parent),
        output_prefix=str(output_prefix),
        log_path=log_path,
        table_title="Imputation tasks",
        task_unit="task",
        suppress_legacy_file_info=True,
        run_start_ts=wall_started,
        progress_mode=getattr(args, "progress", None),
        verbose=bool(getattr(args, "verbose", False)),
    )

    peak_rss_bytes: int | None = None

    def _sample_rss_bytes() -> int | None:
        nonlocal peak_rss_bytes
        cur, _peak = get_process_rss_bytes()
        if cur is not None:
            peak_rss_bytes = cur if peak_rss_bytes is None else max(peak_rss_bytes, cur)
        return cur

    options = {
        "target": str(target),
        "reference": None if reference is None else str(reference),
        "map": None if args.map is None else str(safe_expanduser(args.map)),
        "region": (
            {
                "chrom": regions[0].chrom_key,
                "start": regions[0].start,
                "end": regions[0].end,
            }
            if regions and len(regions) == 1
            else None
        ),
        "regions": (
            [
                {
                    "chrom": item.chrom_key,
                    "start": item.start,
                    "end": item.end,
                }
                for item in regions
            ]
            if regions
            else []
        ),
        "output": str(output),
        "format": "pgen" if args.format == "pfile" else "vcf",
        "threads": int(args.threads),
        "seed": int(args.seed),
        "window": float(args.window),
        "overlap": float(args.overlap),
        "window_markers": int(args.window_markers),
        "phase_states": int(args.phase_states),
        "imp_states": int(args.imp_states),
        "adaptive_states": bool(args.adaptive_states),
        "burnin": int(args.burnin),
        "iterations": int(args.iterations),
        "initial_lr": float(args.initial_lr),
        "ne": int(args.ne),
        "err": args.err,
        "em": bool(args.em),
        "impute": not bool(args.only_phase),
        "imp_segment": float(args.imp_segment),
        "imp_step": float(args.imp_step),
        "imp_nsteps": int(args.imp_nsteps),
        "cluster": float(args.cluster),
        "ap": bool(args.ap),
        "gp": bool(args.gp),
        "assume_global_phase": bool(args.assume_global_phase),
        "diagnostic_site": diagnostic_site,
    }

    run_status = "SUCCESS"
    run_error: str | None = None
    exit_code = 0
    _gpu_env_keys = ("JX_IMP_GPU", "JX_IMP_PHASE_GPU", "JX_IMP_IMPUTE_GPU")
    _saved_gpu_env = {k: os.environ.get(k) for k in _gpu_env_keys}
    _target_gpu_flag = "1" if use_gpu_engine else "0"
    for _k in _gpu_env_keys:
        os.environ[_k] = _target_gpu_flag

    try:
        cache_progress_total: int | None = None
        inspection: _WindowInspection | None = None
        reference_inspection: _WindowInspection | None = None
        prep_notes: list[str] = []
        prep_warnings: list[str] = []

        def _record_index_status(label: str, status: str | None) -> None:
            if not status:
                return
            msg = f"{label} {status}"
            if status.startswith("not created:"):
                prep_warnings.append(msg)
            else:
                prep_notes.append(msg)

        prep_target_name = os.path.basename(str(target).rstrip("/\\")) or progress_target_label
        with reporter.prep_stage(f"Loading {prep_target_name}"):
            try:
                inspection = _inspect_target_dimensions(
                    target_kind,
                    target,
                    regions,
                    map_path=None
                    if args.map is None
                    else safe_expanduser(args.map),
                    window_cm=float(args.window),
                    overlap_cm=float(args.overlap),
                    window_markers=int(args.window_markers),
                    threads=int(args.threads),
                )
                _record_index_status("VCF coordinate index", inspection.index_status)
                cache_progress_total = (
                    None
                    if inspection.estimated
                    else (int(inspection.markers) if inspection.markers > 0 else None)
                )
                try:
                    if inspection.markers == 0 and not inspection.estimated:
                        raise ValueError(
                            "no markers remain inside the requested -bimrange"
                        )
                    if inspection.estimated and inspection.max_window_markers == 0:
                        prep_notes.append(
                            f"Peak-memory preflight skipped for large sampled .vcf.gz ({inspection.mode}); "
                            "set JX_IMP_PREFLIGHT_EXACT=1 for exact window and peak-RSS preflight."
                        )
                    else:
                        reference_inspection = _inspect_reference_dimensions(
                            reference,
                            regions,
                            map_path=None
                            if args.map is None
                            else safe_expanduser(args.map),
                            window_cm=float(args.window),
                            overlap_cm=float(args.overlap),
                            window_markers=int(args.window_markers),
                            threads=int(args.threads),
                        )
                        if reference_inspection is not None:
                            _record_index_status(
                                "Reference VCF coordinate index",
                                reference_inspection.index_status,
                            )
                        if (
                            reference_inspection is not None
                            and reference_inspection.estimated
                            and reference_inspection.max_window_markers == 0
                        ):
                            prep_notes.append(
                                f"Peak-memory preflight skipped for large sampled reference .vcf.gz "
                                f"({reference_inspection.mode}); set JX_IMP_PREFLIGHT_EXACT=1 for exact preflight."
                            )
                        else:
                            inspection = _set_preflight_estimate(
                                inspection,
                                options=options,
                                reference_inspection=reference_inspection,
                            )
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    if _is_interrupt_exception(exc):
                        raise KeyboardInterrupt("Interrupted by user (Ctrl+C).") from exc
                    prep_warnings.append(f"Peak-memory preflight unavailable: {exc}")
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if _is_interrupt_exception(exc):
                    raise KeyboardInterrupt("Interrupted by user (Ctrl+C).") from exc
                prep_warnings.append(
                    f"Genotype dimensions unavailable for startup planning. {exc}"
                )

        if inspection is not None:
            if inspection.markers > 0:
                snp_label = (
                    f"~{inspection.markers:,}"
                    if inspection.estimated
                    else f"{inspection.markers:,}"
                )
                reporter.prep(
                    f"Target {progress_target_label} ({input_format}): "
                    f"{inspection.samples:,} samples, {snp_label} markers"
                )
            else:
                reporter.prep(
                    f"Target {progress_target_label} ({input_format}): "
                    f"{inspection.samples:,} samples"
                )
            if inspection.estimated_peak_rss_bytes:
                suffix = " (sampled)" if inspection.estimated else ""
                win_prefix = "~" if inspection.estimated else ""
                if inspection.windows > 0:
                    reporter.prep(
                        f"Preflight: {win_prefix}{inspection.windows:,} windows{suffix}, "
                        f"estimated peak RSS {inspection.estimated_peak_rss_bytes / (1024.0**3):.1f} GiB{suffix}"
                    )
                else:
                    reporter.prep(
                        f"Preflight: estimated peak RSS "
                        f"{inspection.estimated_peak_rss_bytes / (1024.0**3):.1f} GiB{suffix}"
                    )
        else:
            reporter.prep(f"Target {progress_target_label} ({input_format})")

        for note in prep_notes:
            reporter.log_info(note)
        for warning in prep_warnings:
            reporter.warn(warning)

        if target_kind == "hmp":
            cache_prefix = _hmp_cache_prefix(target)
            cache_prefix.parent.mkdir(parents=True, exist_ok=True)
            if _pfile_cache_complete(cache_prefix):
                reporter.prep(
                    f"Using HMP PFILE cache: {format_path_for_display(str(cache_prefix))}"
                )
            else:
                with reporter.prep_stage(
                    "Converting HMP to PFILE cache",
                    kind=("determinate" if cache_progress_total else "indeterminate"),
                    total=cache_progress_total,
                ) as cache_stage:
                    cache_cb = _ImpPrepProgressBridge(
                        cache_stage,
                        total=cache_progress_total,
                        sample_rss=_sample_rss_bytes,
                    )
                    try:
                        jxrs.imp_convert_to_pgen(
                            str(target),
                            str(cache_prefix),
                            cache_cb,
                        )
                    except KeyboardInterrupt:
                        raise
                    except Exception as exc:
                        if _is_interrupt_exception(exc):
                            raise KeyboardInterrupt("Interrupted by user (Ctrl+C).") from exc
                        raise
                reporter.prep(
                    f"Created HMP PFILE cache: {format_path_for_display(str(cache_prefix))}"
                )
            target = cache_prefix
            options["target"] = str(target)

        _sample_rss_bytes()
        column_hints: dict[str, list[object]] = {"task": [mode_label]}
        if inspection is not None:
            if inspection.samples > 0:
                column_hints["samples"] = [inspection.samples]
            variant_hint = inspection.markers
            if (
                reference_inspection is not None
                and reference_inspection.markers > variant_hint
            ):
                variant_hint = reference_inspection.markers
            if variant_hint > 0:
                column_hints["variants"] = [variant_hint]
            if inspection.windows > 0:
                column_hints["windows"] = [inspection.windows]
        reporter.set_column_hints(column_hints)
        reporter.begin_tasks()

        task_progress_total, task_progress_unit, task_total_windows = (
            _resolve_task_progress_plan(mode, inspection, reference_inspection)
        )
        with reporter.task(mode_label) as task:
            t0 = time.monotonic()
            progress_cb = _ImpProgressReporter(
                task,
                total=task_progress_total,
                unit=task_progress_unit,
                total_windows=task_total_windows,
                task_label=progress_label,
                imputation_mode=(not bool(args.only_phase)),
                reporter=reporter,
                sample_rss=_sample_rss_bytes,
            )
            try:
                summary = json.loads(jxrs.imp_run(json.dumps(options), progress_cb))
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if _is_interrupt_exception(exc):
                    raise KeyboardInterrupt("Interrupted by user (Ctrl+C).") from exc
                raise
            elapsed = max(time.monotonic() - t0, 0.0)
            rss = _sample_rss_bytes()

            harmonized_mono = int(summary.get("harmonized_monomorphic_markers") or 0)
            if harmonized_mono > 0:
                reporter.log_info(
                    f"Harmonized {harmonized_mono:,} monomorphic target marker(s) "
                    "(missing allele placeholder e.g. 0/.) against reference alleles."
                )

            skipped_mismatch = int(summary.get("skipped_allele_mismatch_markers") or 0)
            if skipped_mismatch > 0:
                examples = list(summary.get("skipped_allele_mismatch_examples") or [])
                example_suffix = f" (e.g. {', '.join(examples)})" if examples else ""
                action_note = (
                    "excluded from reference phasing"
                    if bool(args.only_phase)
                    else "imputed from reference panel"
                )
                reporter.warn(
                    f"Skipped {skipped_mismatch:,} target/reference allele-mismatched marker(s)"
                    f"{example_suffix}; {action_note}."
                )

            skipped_dup_target = int(summary.get("skipped_duplicate_target_markers") or 0)
            if skipped_dup_target > 0:
                examples = list(summary.get("skipped_duplicate_target_examples") or [])
                example_suffix = f" (e.g. {', '.join(examples)})" if examples else ""
                reporter.warn(
                    f"Skipped {skipped_dup_target:,} duplicate-position target marker(s)"
                    f"{example_suffix}; kept highest-call-rate record."
                )

            skipped_dup_ref = int(summary.get("skipped_duplicate_reference_markers") or 0)
            if skipped_dup_ref > 0:
                examples = list(summary.get("skipped_duplicate_reference_examples") or [])
                example_suffix = f" (e.g. {', '.join(examples)})" if examples else ""
                reporter.warn(
                    f"Skipped {skipped_dup_ref:,} duplicate-position reference marker(s)"
                    f"{example_suffix}; kept first record."
                )

            skipped_inv_ref = int(summary.get("skipped_invalid_reference_markers") or 0)
            if skipped_inv_ref > 0:
                examples = list(summary.get("skipped_invalid_reference_examples") or [])
                example_suffix = f" (e.g. {', '.join(examples)})" if examples else ""
                reporter.warn(
                    f"Skipped {skipped_inv_ref:,} invalid reference marker(s)"
                    f"{example_suffix}; reference requires phased nonmissing biallelic variants."
                )

            skipped_multi_target = int(summary.get("skipped_multiallelic_target_markers") or 0)
            if skipped_multi_target > 0:
                examples = list(summary.get("skipped_multiallelic_target_examples") or [])
                example_suffix = f" (e.g. {', '.join(examples)})" if examples else ""
                reporter.warn(
                    f"Skipped {skipped_multi_target:,} target-only multiallelic marker(s)"
                    f"{example_suffix}; imputation requires biallelic variants."
                )

            if str(args.format).lower() == "pfile":
                for geno_path in (
                    Path(f"{output}.pgen"),
                    Path(f"{output}.pvar"),
                    Path(f"{output}.psam"),
                ):
                    task.artifact(str(geno_path), kind="genotype")
            else:
                task.artifact(str(output), kind="genotype")

            if summary.get("hmm_trace"):
                hmm_trace_path = Path(f"{output}.imp.hmm.tsv")
                with hmm_trace_path.open("w", newline="") as handle:
                    trace_writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
                    trace_writer.writerow(
                        (
                            "CHROM",
                            "POS",
                            "SAMPLE",
                            "WINDOW",
                            "ROUND",
                            "TRANSITION",
                            "STATE_ALLELES",
                            "EMISSION",
                            "FORWARD",
                            "BACKWARD",
                            "POSTERIOR_NORM",
                            "PHASE_SWAP",
                            "PHASE_LOG_ODDS",
                            "PHASE_THRESHOLD",
                            "SELECTED_ALLELES",
                        )
                    )
                    for row in summary["hmm_trace"]:
                        trace_writer.writerow(
                            (
                                row["chrom"],
                                row["position"],
                                row["sample"],
                                row["window_index"],
                                row["round"],
                                row["transition_probability"],
                                json.dumps(row["state_alleles"], separators=(",", ":")),
                                json.dumps(row["emission_probabilities"], separators=(",", ":")),
                                json.dumps(row["forward_probabilities"], separators=(",", ":")),
                                json.dumps(row["backward_probabilities"], separators=(",", ":")),
                                json.dumps(row["posterior_normalization"], separators=(",", ":")),
                                row["phase_swap"],
                                row["phase_log_odds"],
                                row["phase_threshold"],
                                json.dumps(row["selected_alleles"], separators=(",", ":")),
                            )
                        )
                task.artifact(str(hmm_trace_path), kind="diagnostics")

            task.diagnostic_section(
                "Advanced Parameters",
                [
                    ("Seed", int(args.seed)),
                    ("Window cM", float(args.window)),
                    ("Overlap cM", float(args.overlap)),
                    ("Window markers", int(args.window_markers)),
                    ("Phase states", int(args.phase_states)),
                    ("Imputation states", int(args.imp_states)),
                    ("Adaptive states", bool(args.adaptive_states)),
                    ("EM", bool(args.em)),
                    ("Assume global phase", bool(args.assume_global_phase)),
                    ("Peak active bytes", int(summary["peak_window_bytes"])),
                ],
            )

            parameter_trace = summary.get("parameter_trace", [])
            if parameter_trace:
                trace_lines = ["CHROM\tWINDOW\tSTAGE\tROUND\tNE\tERR"]
                for row in parameter_trace:
                    trace_lines.append(
                        f"{row['chrom']}\t{int(row['window_index'])}\t{row['stage']}"
                        f"\t{int(row['round'])}\t{int(row['ne'])}\t{float(row['err']):.6g}"
                    )
                task.diagnostic_section(
                    "EM Parameter Trace",
                    [("", "\n".join(trace_lines))],
                )

            exec_rows: list[tuple[str, object]] = [
                ("Variants written", f"{int(summary['variants_written']):,}"),
                ("Samples", f"{int(summary['samples_written']):,}"),
                ("Total windows", f"{int(summary['total_target_windows']):,}"),
                ("Direct-imputation", f"{int(summary['direct_imputation_windows']):,}"),
                ("Normal phasing", f"{int(summary['normal_phasing_windows']):,}"),
                (
                    "Reference-assisted phasing",
                    f"{int(summary.get('reference_phasing_windows', 0)):,}",
                ),
                ("Imputation windows", f"{int(summary['imputation_windows']):,}"),
                (
                    "Direct bypass",
                    f"{100.0 * float(summary['direct_bypass_fraction']):.1f}%",
                ),
            ]
            if harmonized_mono > 0:
                exec_rows.append(("Harmonized monomorphic", f"{harmonized_mono:,}"))
            if summary.get("direct_fallback_reasons"):
                exec_rows.append(
                    (
                        "Fallback reasons",
                        json.dumps(summary["direct_fallback_reasons"], sort_keys=True),
                    )
                )
            task.diagnostic_section("Execution Summary", exec_rows)

            # The last window may still have pending writes. Only the final
            # summary confirms that the output pipeline has finished.
            progress_cb(
                "complete", "", int(summary["total_target_windows"]), 0,
                int(summary["variants_written"]), int(summary["samples_written"]),
            )
            task.result(
                status="SUCCESS",
                task=mode_label,
                samples=int(summary["samples_written"]),
                variants=int(summary["variants_written"]),
                windows=int(summary["total_target_windows"]),
                time_s=elapsed,
                rss_bytes=rss,
            )
    except KeyboardInterrupt:
        run_status = "CANCELLED"
        run_error = "Interrupted by user (Ctrl+C)."
        exit_code = 130
    except Exception as exc:
        if _is_interrupt_exception(exc):
            run_status = "CANCELLED"
            run_error = "Interrupted by user (Ctrl+C)."
            exit_code = 130
        else:
            run_status = "FAILED"
            run_error = str(exc)
            exit_code = 1
    finally:
        for _k, _v in _saved_gpu_env.items():
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v
        _sample_rss_bytes()
        reporter.finish(
            status=run_status,
            error=run_error,
            extra_stats=build_rss_stats(task_sampled_peak_bytes=peak_rss_bytes),
        )
    return exit_code


if __name__ == "__main__":
    from janusx.script._common.interrupt import force_exit, install_interrupt_handlers

    install_interrupt_handlers()
    try:
        rc = main()
    except BrokenPipeError:
        raise SystemExit(1)
    except KeyboardInterrupt:
        force_exit(130, "Interrupted by user (Ctrl+C).")
    raise SystemExit(rc)
