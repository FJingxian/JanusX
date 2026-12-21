#!/usr/bin/env python3
"""Verify macOS wheel platform tags, binary architectures, and Mach-O minos."""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

_VERSION_RE = re.compile(r"^\d+(?:\.\d+){0,2}$")
_CMD_RE = re.compile(r"^\s*cmd\s+(\S+)\s*$", re.MULTILINE)
_MINOS_RE = re.compile(r"^\s*minos\s+(\d+(?:\.\d+)*)\s*$", re.MULTILINE)
_LEGACY_VER_RE = re.compile(r"^\s*version\s+(\d+(?:\.\d+)*)\s*$", re.MULTILINE)


def _parse_version(raw: str) -> tuple[int, int, int]:
    text = raw.strip()
    if not _VERSION_RE.match(text):
        raise ValueError(f"Invalid version string: {raw!r}")
    parts = [int(p) for p in text.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def _run(*args: str) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def _extract_minos_versions(otool_output: str) -> list[str]:
    versions: list[str] = []
    blocks = re.split(r"(?m)^Load command\s+\d+\s*$", otool_output)
    for block in blocks:
        cmd_match = _CMD_RE.search(block)
        if not cmd_match:
            continue
        cmd = cmd_match.group(1)
        if cmd == "LC_BUILD_VERSION":
            m = _MINOS_RE.search(block)
            if m:
                versions.append(m.group(1))
        elif cmd == "LC_VERSION_MIN_MACOSX":
            m = _LEGACY_VER_RE.search(block)
            if m:
                versions.append(m.group(1))
    return versions


def _parse_wheel_filename_platforms(filename: str) -> set[str]:
    try:
        from packaging.utils import parse_wheel_filename

        _name, _ver, _build, tags = parse_wheel_filename(filename)
        return {tag.platform for tag in tags}
    except ImportError:
        if not filename.endswith(".whl"):
            raise ValueError(f"Not a .whl filename: {filename!r}")
        stem = filename[:-4]
        parts = stem.split("-")
        if len(parts) not in (5, 6):
            raise ValueError(f"Invalid wheel filename format: {filename!r}")
        plat_field = parts[-1]
        platforms = {p for p in plat_field.split(".") if p}
        if not platforms:
            raise ValueError(f"Empty platform tag in wheel filename: {filename!r}")
        return platforms


def _check_wheel_tags(wheel: Path, zf: zipfile.ZipFile, expected_tag: str) -> list[str]:
    errors: list[str] = []
    expected_platforms = {expected_tag}

    filename_platforms: set[str] | None = None
    try:
        filename_platforms = _parse_wheel_filename_platforms(wheel.name)
    except Exception as exc:
        errors.append(f"failed to parse wheel filename {wheel.name!r}: {exc}")

    if filename_platforms is not None and filename_platforms != expected_platforms:
        errors.append(
            f"wheel filename platform tags {sorted(filename_platforms)} != expected {sorted(expected_platforms)}"
        )

    wheel_meta_members = [
        name for name in zf.namelist() if name.endswith(".dist-info/WHEEL")
    ]
    if len(wheel_meta_members) != 1:
        errors.append(
            f"expected exactly one .dist-info/WHEEL metadata file, found {wheel_meta_members}"
        )
        return errors

    meta_text = zf.read(wheel_meta_members[0]).decode("utf-8", errors="replace")
    raw_tags = [
        line.split(":", 1)[1].strip()
        for line in meta_text.splitlines()
        if line.startswith("Tag:")
    ]
    if not raw_tags:
        errors.append(f"{wheel_meta_members[0]} contains no Tag entries")
        return errors

    meta_platforms: set[str] = set()
    for tag in raw_tags:
        parts = tag.split("-")
        if len(parts) != 3 or not parts[2]:
            errors.append(f"{wheel_meta_members[0]} has malformed Tag entry: {tag!r}")
            continue
        meta_platforms.add(parts[2])

    if meta_platforms != expected_platforms:
        errors.append(
            f"{wheel_meta_members[0]} platform tags {sorted(meta_platforms)} != expected {sorted(expected_platforms)}"
        )
    if filename_platforms is not None and filename_platforms != meta_platforms:
        errors.append(
            f"wheel filename platform tags {sorted(filename_platforms)} != "
            f"{wheel_meta_members[0]} platform tags {sorted(meta_platforms)}"
        )
    return errors


def _check_macho_binary(
    path: Path,
    member: str,
    required_arch: str,
    max_minos_str: str,
    max_minos: tuple[int, int, int],
) -> tuple[list[str], list[str]]:
    description = _run("file", "-b", str(path)).strip()
    if "Mach-O" not in description:
        return [], [f"{member}: expected valid Mach-O binary, got {description!r}"]

    try:
        architectures = _run("lipo", "-archs", str(path)).split()
    except subprocess.CalledProcessError as exc:
        out = (exc.output or "").strip()
        return [], [f"{member}: failed to inspect architectures with lipo ({out})"]

    if not architectures:
        return [], [f"{member}: lipo -archs returned no architectures"]

    errors: list[str] = []
    reports: list[str] = []
    if required_arch not in architectures:
        errors.append(
            f"{member}: missing required architecture {required_arch!r} "
            f"(actual architectures: {architectures})"
        )

    for arch in architectures:
        load_commands = _run("otool", "-arch", arch, "-l", str(path))
        minos_list = _extract_minos_versions(load_commands)
        if not minos_list:
            errors.append(
                f"{member} ({arch}): missing LC_BUILD_VERSION / LC_VERSION_MIN_MACOSX minos"
            )
            continue
        for ver_str in minos_list:
            reports.append(f"{member} ({arch}): minos={ver_str}")
            try:
                ver_tuple = _parse_version(ver_str)
            except ValueError:
                errors.append(f"{member} ({arch}): unparseable minos={ver_str!r}")
                continue
            if ver_tuple > max_minos:
                errors.append(
                    f"{member} ({arch}): minos={ver_str} exceeds max allowed {max_minos_str}"
                )
    return reports, errors


def _resolve_wheels(patterns: list[str], exactly_one: bool) -> list[Path]:
    matched: list[str] = []
    for pat in patterns:
        hits = glob.glob(pat)
        if hits:
            matched.extend(hits)
        elif os.path.isfile(pat):
            matched.append(pat)
    wheels = sorted(set(Path(p).resolve() for p in matched))
    if not wheels:
        raise SystemExit(f"[macos-compat] no wheel matched pattern(s): {patterns}")
    if exactly_one and len(wheels) != 1:
        raise SystemExit(
            f"[macos-compat] expected exactly one wheel, got {len(wheels)}: {wheels}"
        )
    return wheels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "wheels",
        nargs="+",
        help="macOS wheel path(s) or glob pattern(s) to inspect",
    )
    parser.add_argument(
        "--expected-tag",
        default="macosx_11_0_arm64",
        help="Exact required macOS platform tag in wheel filename and WHEEL metadata (default: macosx_11_0_arm64)",
    )
    parser.add_argument(
        "--required-arch",
        default="arm64",
        help="Required Mach-O architecture slice in every bundled binary (default: arm64)",
    )
    parser.add_argument(
        "--max-minos",
        default="11.0",
        help="Maximum allowed Mach-O minos version (default: 11.0)",
    )
    parser.add_argument(
        "--exactly-one",
        action="store_true",
        default=False,
        help="Require exactly one matched wheel",
    )
    args = parser.parse_args()

    max_minos = _parse_version(args.max_minos)
    wheels = _resolve_wheels(args.wheels, args.exactly_one)

    overall_errors: list[str] = []
    for wheel in wheels:
        print(f"[macos-compat] inspecting wheel: {wheel.name}", flush=True)
        wheel_errors: list[str] = []
        checked_binaries = 0

        with zipfile.ZipFile(wheel, "r") as zf:
            wheel_errors.extend(_check_wheel_tags(wheel, zf, args.expected_tag))
            binary_members = [
                info
                for info in zf.infolist()
                if info.filename.endswith((".so", ".dylib", ".bundle"))
            ]
            with tempfile.TemporaryDirectory(prefix="janusx-macos-compat-") as temp:
                root = Path(temp)
                for info in binary_members:
                    checked_binaries += 1
                    out_path = root / info.filename.replace("/", "__")
                    out_path.write_bytes(zf.read(info))
                    reports, errors = _check_macho_binary(
                        out_path,
                        info.filename,
                        args.required_arch,
                        args.max_minos,
                        max_minos,
                    )
                    for line in reports:
                        print(f"[macos-compat]   {line}", flush=True)
                    wheel_errors.extend(errors)

        if checked_binaries == 0:
            wheel_errors.append(
                f"no .so/.dylib/.bundle binaries found in {wheel.name}"
            )

        if wheel_errors:
            overall_errors.extend(f"{wheel.name}: {err}" for err in wheel_errors)
        else:
            print(
                f"[macos-compat] OK: {wheel.name} matches {{{args.expected_tag}}} "
                f"and all {checked_binaries} Mach-O file(s) include {args.required_arch} "
                f"with minos <= {args.max_minos}",
                flush=True,
            )

    if overall_errors:
        print("[macos-compat] FAILED: macOS compatibility check failed:", file=sys.stderr)
        for err in overall_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
