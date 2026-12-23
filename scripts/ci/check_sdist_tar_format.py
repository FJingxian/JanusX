#!/usr/bin/env python3
"""Verify that built Python sdist (.tar.gz) archives use valid POSIX.1-2001 pax tar headers.

PyPI / TestPyPI rejects legacy V7 tar headers and is deprecating GNU-style tar
headers (`ustar  \\0`, GNU longname/longlink/sparse typeflags, base-256 numeric
fields) in favor of the standard POSIX.1-2001 pax format. This script also
verifies per-header checksums, UID/GID octal encoding, end-of-archive zero
blocks, and member-count parity with Python's `tarfile`.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import sys
import tarfile
from pathlib import Path

POSIX_MAGIC = b"ustar\x00"
POSIX_VERSION = b"00"
GNU_MAGIC = b"ustar "
GNU_VERSION = b" \x00"
GNU_TYPEFLAGS = {b"L", b"K", b"S", b"D", b"M", b"N", b"V"}
ALLOWED_TYPEFLAGS = {b"0", b"\x00", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"x", b"g"}


def _parse_posix_octal(raw: bytes, *, allow_trailing_space_after_nul: bool = False) -> int | None:
    """Parse a strict POSIX ASCII octal field (rejecting empty, base-256, or garbage after NUL)."""
    if not raw or (raw[0] & 0x80):
        # Empty or GNU base-256 binary encoding is not valid POSIX.1-2001 header syntax
        return None
    head, sep, tail = raw.partition(b"\x00")
    if sep:
        allowed_tail = (0, 32) if allow_trailing_space_after_nul else (0,)
        if any(b not in allowed_tail for b in tail):
            return None
    text = head.strip(b" ")
    if not text:
        return None
    if not all(48 <= b <= 55 for b in text):  # '0'..'7'
        return None
    return int(text.decode("ascii"), 8)


def _verify_header_checksum(block: bytes) -> tuple[bool, int | None, int]:
    """Validate POSIX unsigned tar header checksum."""
    stored = _parse_posix_octal(block[148:156], allow_trailing_space_after_nul=True)
    computed = sum(block[:148]) + (8 * 32) + sum(block[156:512])
    return (stored is not None and stored == computed), stored, computed


def _parse_pax_records(payload: bytes) -> dict[str, str]:
    records: dict[str, str] = {}
    pos = 0
    n = len(payload)
    while pos < n:
        sp = payload.find(b" ", pos)
        if sp < 0:
            break
        try:
            rec_len = int(payload[pos:sp].decode("ascii"))
        except ValueError:
            break
        if rec_len <= 0 or pos + rec_len > n:
            break
        body = payload[sp + 1 : pos + rec_len]
        if body.endswith(b"\n"):
            body = body[:-1]
        if b"=" in body:
            k, v = body.split(b"=", 1)
            records[k.decode("utf-8", errors="replace")] = v.decode("utf-8", errors="replace")
        pos += rec_len
    return records


def inspect_sdist_tar_headers(sdist_path: Path) -> tuple[int, list[str]]:
    """Return (member_header_count, issues) for raw 512-byte tar headers in a .tar.gz."""
    issues: list[str] = []
    header_count = 0
    member_header_count = 0
    zero_blocks = 0
    seen_eof = False
    pending_pax_size: int | None = None

    with gzip.open(sdist_path, "rb") as gz:
        while True:
            block = gz.read(512)
            if not block:
                break
            if len(block) < 512:
                issues.append(f"truncated tar block ({len(block)} bytes)")
                break
            if block == b"\x00" * 512:
                seen_eof = True
                zero_blocks += 1
                continue
            if seen_eof:
                issues.append(
                    f"unexpected non-zero block after {zero_blocks} end-of-archive zero block(s)"
                )
                break

            header_count += 1
            raw_name = block[0:100].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            typeflag = block[156:157]
            magic = block[257:263]
            version = block[263:265]

            chk_ok, stored_chk, computed_chk = _verify_header_checksum(block)
            if not chk_ok:
                issues.append(
                    f"header #{header_count} ({raw_name!r}): invalid tar checksum "
                    f"(stored={stored_chk!r}, computed={computed_chk})"
                )

            uid_val = _parse_posix_octal(block[108:116])
            if uid_val is None:
                issues.append(
                    f"header #{header_count} ({raw_name!r}): invalid POSIX octal UID field "
                    f"{block[108:116]!r}"
                )
            gid_val = _parse_posix_octal(block[116:124])
            if gid_val is None:
                issues.append(
                    f"header #{header_count} ({raw_name!r}): invalid POSIX octal GID field "
                    f"{block[116:124]!r}"
                )

            size = _parse_posix_octal(block[124:136])
            if size is None:
                issues.append(
                    f"header #{header_count} ({raw_name!r}): invalid POSIX octal size field "
                    f"{block[124:136]!r}"
                )
                break
            if pending_pax_size is not None and typeflag not in {b"x", b"g"}:
                size = pending_pax_size
                pending_pax_size = None

            if magic == GNU_MAGIC and version == GNU_VERSION:
                issues.append(
                    f"header #{header_count} ({raw_name!r}): GNU tar header detected "
                    f"(magic={magic!r}, version={version!r})"
                )
            elif magic != POSIX_MAGIC or version != POSIX_VERSION:
                issues.append(
                    f"header #{header_count} ({raw_name!r}): non-POSIX tar header "
                    f"(magic={magic!r}, version={version!r})"
                )

            if typeflag in GNU_TYPEFLAGS:
                issues.append(
                    f"header #{header_count} ({raw_name!r}): GNU-specific typeflag {typeflag!r}"
                )
            elif typeflag not in ALLOWED_TYPEFLAGS:
                issues.append(
                    f"header #{header_count} ({raw_name!r}): unsupported typeflag {typeflag!r}"
                )

            if typeflag not in {b"x", b"g"}:
                member_header_count += 1

            padded = ((size + 511) // 512) * 512
            if padded > 0:
                payload = gz.read(padded)
                if len(payload) < padded:
                    issues.append(
                        f"header #{header_count} ({raw_name!r}): truncated payload "
                        f"({len(payload)} < {padded} bytes)"
                    )
                    break
                if typeflag == b"x":
                    pax = _parse_pax_records(payload[:size])
                    if "size" in pax:
                        try:
                            pending_pax_size = int(pax["size"])
                        except ValueError:
                            issues.append(
                                f"header #{header_count} ({raw_name!r}): invalid pax size {pax['size']!r}"
                            )

    if header_count == 0:
        issues.append("archive contains no tar headers")
    if zero_blocks < 2:
        issues.append(
            f"missing standard tar end-of-archive marker (found {zero_blocks} zero block(s), expected >= 2)"
        )

    # Verify Python's tarfile parser reads every member cleanly and matches raw header count.
    try:
        with tarfile.open(sdist_path, "r:gz") as tf:
            members = tf.getmembers()
        if len(members) != member_header_count:
            issues.append(
                f"tarfile member count mismatch: tarfile read {len(members)}, "
                f"raw tar stream had {member_header_count}"
            )
        if not any(m.name.endswith("/PKG-INFO") or m.name == "PKG-INFO" for m in members):
            issues.append("archive is missing PKG-INFO")
    except Exception as exc:
        issues.append(f"tarfile failed to read archive: {exc}")

    return member_header_count, issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify sdist .tar.gz archives use valid POSIX.1-2001 pax tar headers "
            "(valid checksums, POSIX octal UID/GID/size, EOF markers, no GNU/V7 headers)."
        )
    )
    parser.add_argument(
        "--exactly-one",
        action="store_true",
        help="Require exactly one sdist archive after glob expansion.",
    )
    parser.add_argument(
        "--expect-build-date",
        default="",
        help="Require BUILD_INFO inside the sdist to contain this exact JX_BUILD_DATE.",
    )
    parser.add_argument(
        "--expect-build-git-hash",
        default="",
        help="Require BUILD_INFO inside the sdist to contain this exact JX_BUILD_GIT_HASH.",
    )
    parser.add_argument(
        "sdists",
        nargs="+",
        help="Paths or glob patterns for sdist .tar.gz files.",
    )
    args = parser.parse_args(argv)

    paths: list[Path] = []
    for raw in args.sdists:
        matches = sorted(glob.glob(raw))
        if matches:
            paths.extend(Path(m) for m in matches)
        else:
            paths.append(Path(raw))

    if args.exactly_one and len(paths) != 1:
        print(
            f"[sdist-tar-check] FAILED: expected exactly 1 sdist archive, got {len(paths)}: "
            f"{[str(p) for p in paths]}",
            file=sys.stderr,
        )
        return 1

    expect_date = str(args.expect_build_date or "").strip()
    expect_hash = str(args.expect_build_git_hash or "").strip().lower()

    failed = False
    for path in paths:
        if not path.is_file():
            print(f"[sdist-tar-check] FAILED: file not found: {path}", file=sys.stderr)
            failed = True
            continue
        member_count, issues = inspect_sdist_tar_headers(path)
        if expect_date or expect_hash:
            import tarfile as _tarfile

            found_cargo = False
            got_date = ""
            got_hash = ""
            with _tarfile.open(path, "r:gz") as tf:
                for member in tf.getmembers():
                    parts = member.name.split("/")
                    is_root_cargo = member.isfile() and (
                        member.name == "Cargo.toml" or (len(parts) == 2 and parts[1] == "Cargo.toml")
                    )
                    if is_root_cargo:
                        found_cargo = True
                        fobj = tf.extractfile(member)
                        if fobj is not None:
                            text = fobj.read().decode("utf-8", errors="replace")
                            in_section = False
                            for raw_line in text.splitlines():
                                line = raw_line.strip()
                                if not line or line.startswith("#"):
                                    continue
                                if line.startswith("[") and line.endswith("]"):
                                    in_section = line == "[package.metadata.janusx]"
                                    continue
                                if not in_section or "=" not in line:
                                    continue
                                k, v_raw = line.split("=", 1)
                                val = v_raw.split("#", 1)[0].strip()
                                if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                                    val = val[1:-1]
                                if k.strip() == "build_date":
                                    got_date = val.strip()
                                elif k.strip() == "git_hash":
                                    got_hash = val.strip().lower()
                        break
            if not found_cargo:
                issues.append("missing Cargo.toml inside sdist archive")
            else:
                if expect_date and (not got_date or "$Format:" in got_date or got_date != expect_date):
                    issues.append(
                        f"Cargo.toml [package.metadata.janusx] build_date mismatch: "
                        f"expected {expect_date!r}, got {got_date!r}"
                    )
                if expect_hash and (not got_hash or "$Format:" in got_hash or got_hash[:7] != expect_hash[:7]):
                    issues.append(
                        f"Cargo.toml [package.metadata.janusx] git_hash mismatch: "
                        f"expected {expect_hash!r}, got {got_hash!r}"
                    )
        if issues:
            failed = True
            print(
                f"[sdist-tar-check] FAILED: {path.name} ({member_count} members, {len(issues)} issue(s)):",
                file=sys.stderr,
            )
            for issue in issues[:20]:
                print(f"  - {issue}", file=sys.stderr)
            if len(issues) > 20:
                print(f"  ... and {len(issues) - 20} more issue(s)", file=sys.stderr)
        else:
            meta_msg = f", Cargo.toml metadata=({expect_date}, {expect_hash})" if (expect_date or expect_hash) else ""
            print(
                f"[sdist-tar-check] OK: {path.name} ({member_count} POSIX/pax members, checksums & EOF valid{meta_msg})"
            )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
