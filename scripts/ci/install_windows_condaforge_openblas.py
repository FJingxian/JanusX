#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import re
import tarfile
import tempfile
import urllib.request
import zipfile


def _parse_ver_tuple(v: str) -> tuple[int, ...]:
    nums = []
    for tok in str(v).split("."):
        m = re.match(r"^(\d+)", tok)
        if m is None:
            nums.append(0)
        else:
            nums.append(int(m.group(1)))
    return tuple(nums)


def _iter_repodata_records(repodata: dict) -> list[tuple[str, dict]]:
    rows: list[tuple[str, dict]] = []
    for sec in ("packages.conda", "packages"):
        sec_map = repodata.get(sec, {})
        if isinstance(sec_map, dict):
            for fn, meta in sec_map.items():
                if isinstance(meta, dict):
                    rows.append((str(fn), meta))
    return rows


def _pick_openblas_package(repodata: dict, flavor: str) -> tuple[str, dict]:
    cands: list[tuple[tuple[int, ...], int, str, dict]] = []
    for fn, meta in _iter_repodata_records(repodata):
        if meta.get("name") != "openblas":
            continue
        build = str(meta.get("build", ""))
        if flavor and (flavor not in build):
            continue
        ver = _parse_ver_tuple(str(meta.get("version", "0")))
        bn = int(meta.get("build_number", 0))
        cands.append((ver, bn, fn, meta))
    if not cands:
        raise RuntimeError(f"No conda-forge openblas package found for flavor={flavor!r}.")
    cands.sort()
    _, _, fn, meta = cands[-1]
    return fn, meta


def _pick_matching_libopenblas(
    repodata: dict,
    *,
    version: str,
    flavor: str,
    dep_hint: str | None,
) -> tuple[str, dict]:
    dep_build_hint = None
    if dep_hint:
        # dependency format usually: "libopenblas 0.3.33 pthreads_h877e47f_0"
        parts = dep_hint.strip().split()
        if len(parts) >= 3 and parts[0] == "libopenblas":
            dep_build_hint = parts[2]
    cands: list[tuple[tuple[int, ...], int, str, dict]] = []
    for fn, meta in _iter_repodata_records(repodata):
        if meta.get("name") != "libopenblas":
            continue
        if str(meta.get("version", "")) != str(version):
            continue
        build = str(meta.get("build", ""))
        if flavor and (flavor not in build):
            continue
        if dep_build_hint and (build != dep_build_hint):
            continue
        ver = _parse_ver_tuple(str(meta.get("version", "0")))
        bn = int(meta.get("build_number", 0))
        cands.append((ver, bn, fn, meta))
    if not cands:
        hint = f", dep_hint={dep_hint!r}" if dep_hint else ""
        raise RuntimeError(
            "No matching conda-forge libopenblas package found "
            f"for version={version!r}, flavor={flavor!r}{hint}."
        )
    cands.sort()
    _, _, fn, meta = cands[-1]
    return fn, meta


def _download(url: str, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    out_path.write_bytes(data)


def _extract_conda_or_tar(pkg_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    lower = pkg_path.name.lower()
    if lower.endswith(".conda"):
        try:
            import zstandard as zstd
        except Exception as ex:  # pragma: no cover
            raise RuntimeError(
                "zstandard is required to extract .conda archives. "
                "Install it first: python -m pip install zstandard"
            ) from ex
        with zipfile.ZipFile(pkg_path, "r") as zf:
            members = [n for n in zf.namelist() if n.startswith("pkg-") and n.endswith(".tar.zst")]
            if len(members) == 0:
                raise RuntimeError(f"No pkg-*.tar.zst found in {pkg_path}")
            member = members[0]
            zst_bytes = zf.read(member)
        dctx = zstd.ZstdDecompressor()
        tar_bytes = dctx.decompress(zst_bytes)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
            tf.extractall(dest_dir)
        return

    with tarfile.open(pkg_path, mode="r:*") as tf:
        tf.extractall(dest_dir)


def _find_openblas_dependency_hint(openblas_meta: dict) -> str | None:
    deps = openblas_meta.get("depends", [])
    if not isinstance(deps, list):
        return None
    for d in deps:
        s = str(d).strip()
        if s.startswith("libopenblas "):
            return s
    return None


_RUNTIME_DEP_PREFIXES = (
    "libflang",
    "flang-rt",
    "libflang-rt",
    "libwinpthread",
    "winpthreads",
    "pthreads-win32",
)

_PE_MACHINE_BY_SUBDIR = {
    "win-64": 0x8664,
    "win-arm64": 0xAA64,
}


def _pe_machine_from_bytes(blob: bytes) -> int | None:
    if len(blob) < 0x40 or blob[:2] != b"MZ":
        return None
    pe_off = int.from_bytes(blob[0x3C:0x40], "little")
    if pe_off + 6 > len(blob) or blob[pe_off : pe_off + 4] != b"PE\x00\x00":
        return None
    return int.from_bytes(blob[pe_off + 4 : pe_off + 6], "little")


def _compare_ver_tuples(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    n = max(len(a), len(b))
    pa = a + (0,) * (n - len(a))
    pb = b + (0,) * (n - len(b))
    return (pa > pb) - (pa < pb)


def _version_matches_clause(version: str, clause: str) -> bool:
    c = clause.strip()
    if not c or c == "*":
        return True
    m = re.match(r"^(>=|<=|!=|==|>|<|=)\s*(.+)$", c)
    if m is None:
        op, rhs = "==", c
    else:
        op, rhs = m.group(1), m.group(2).strip()
    if rhs.endswith(".*"):
        prefix_tuple = _parse_ver_tuple(rhs[:-2])
        ver_tuple = _parse_ver_tuple(version)
        matched = ver_tuple[: len(prefix_tuple)] == prefix_tuple
        return (not matched) if op == "!=" else matched
    cmp = _compare_ver_tuples(_parse_ver_tuple(version), _parse_ver_tuple(rhs))
    if op in ("==", "="):
        return cmp == 0
    if op == "!=":
        return cmp != 0
    if op == ">=":
        return cmp >= 0
    if op == "<=":
        return cmp <= 0
    if op == ">":
        return cmp > 0
    if op == "<":
        return cmp < 0
    return True


def _version_matches_spec(version: str, spec: str) -> bool:
    s = spec.strip()
    if not s:
        return True
    return all(_version_matches_clause(version, part) for part in s.split(",") if part.strip())


def _pick_latest_package(
    repodata: dict,
    pkg_name: str,
    ver_spec: str = "",
) -> tuple[str, dict] | None:
    cands: list[tuple[tuple[int, ...], int, str, dict]] = []
    for fn, meta in _iter_repodata_records(repodata):
        if meta.get("name") != pkg_name:
            continue
        ver_str = str(meta.get("version", "0"))
        if ver_spec and not _version_matches_spec(ver_str, ver_spec):
            continue
        ver = _parse_ver_tuple(ver_str)
        bn = int(meta.get("build_number", 0))
        cands.append((ver, bn, fn, meta))
    if not cands:
        return None
    cands.sort()
    _, _, fn, meta = cands[-1]
    return fn, meta


def _collect_companion_runtime_packages(
    repodata: dict,
    libopenblas_meta: dict,
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    queue: list[dict] = [libopenblas_meta]
    while queue:
        current = queue.pop(0)
        deps = current.get("depends", [])
        if not isinstance(deps, list):
            continue
        for raw in deps:
            parts = str(raw).strip().split()
            if not parts:
                continue
            pkg_name = parts[0]
            ver_spec = parts[1] if len(parts) >= 2 else ""
            if not pkg_name or pkg_name in seen:
                continue
            low = pkg_name.lower()
            if "openmp" in low or "omp" in low:
                continue
            if not any(low == pfx or low.startswith(pfx) for pfx in _RUNTIME_DEP_PREFIXES):
                continue
            picked = _pick_latest_package(repodata, pkg_name, ver_spec)
            if picked is not None:
                seen.add(pkg_name)
                out.append(picked[0])
                queue.append(picked[1])
    return out


def _verify_layout(root: pathlib.Path, subdir: str) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    lib_dir = root / "Library" / "lib"
    bin_dir = root / "Library" / "bin"
    include_dir = root / "Library" / "include"
    openblas_lib = lib_dir / "openblas.lib"
    openblas_dll = bin_dir / "openblas.dll"
    cblas_h = include_dir / "openblas" / "cblas.h"
    if not openblas_lib.is_file():
        raise RuntimeError(f"missing import library: {openblas_lib}")
    if not openblas_dll.is_file():
        raise RuntimeError(f"missing runtime DLL: {openblas_dll}")
    if not cblas_h.is_file():
        raise RuntimeError(f"missing header: {cblas_h}")

    expected_machine = _PE_MACHINE_BY_SUBDIR.get(subdir.lower())
    if expected_machine is not None:
        for dll_path in sorted(p for p in bin_dir.glob("*.dll") if p.is_file()):
            actual_machine = _pe_machine_from_bytes(dll_path.read_bytes())
            if actual_machine != expected_machine:
                raise RuntimeError(
                    f"{dll_path.name} PE machine mismatch for {subdir}: "
                    f"expected 0x{expected_machine:04X}, got {actual_machine!r}"
                )
    blob = openblas_dll.read_bytes()
    required_tokens = [b"openblas_set_num_threads", b"openblas_get_num_threads", b"dsyevd_", b"dsyevr_"]
    missing = [tok.decode("ascii", "ignore") for tok in required_tokens if tok not in blob]
    if missing:
        raise RuntimeError(
            "openblas.dll missing required symbols/tokens: " + ", ".join(missing)
        )
    return lib_dir, bin_dir, include_dir


def _append_github_env(path: str, items: dict[str, str]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for k, v in items.items():
            f.write(f"{k}={v}\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Install threaded OpenBLAS for Windows wheels from conda-forge archives."
    )
    ap.add_argument("--subdir", default="win-64", help="Conda subdir (default: win-64)")
    ap.add_argument(
        "--flavor",
        default="pthreads",
        choices=["pthreads", "openmp"],
        help="OpenBLAS flavor (default: pthreads)",
    )
    ap.add_argument(
        "--dest",
        required=True,
        help="Destination root to extract conda archives into (e.g. $RUNNER_TEMP/cf-openblas).",
    )
    ap.add_argument(
        "--github-env",
        default="",
        help="Path to GITHUB_ENV file; when set, exports OPENBLAS_* and JANUSX_FORCE_OPENBLAS_LAPACK.",
    )
    ap.add_argument("--verbose", action="store_true", default=False)
    args = ap.parse_args()

    subdir = str(args.subdir).strip()
    flavor = str(args.flavor).strip()
    dest_root = pathlib.Path(str(args.dest)).resolve()
    dl_dir = pathlib.Path(tempfile.mkdtemp(prefix="janusx_cf_openblas_dl_"))

    repodata_url = f"https://conda.anaconda.org/conda-forge/{subdir}/repodata.json"
    with urllib.request.urlopen(repodata_url, timeout=120) as r:
        repodata = json.load(r)

    openblas_fn, openblas_meta = _pick_openblas_package(repodata, flavor)
    dep_hint = _find_openblas_dependency_hint(openblas_meta)
    libopenblas_fn, libopenblas_meta = _pick_matching_libopenblas(
        repodata,
        version=str(openblas_meta.get("version", "")),
        flavor=flavor,
        dep_hint=dep_hint,
    )
    companion_fns = _collect_companion_runtime_packages(repodata, libopenblas_meta)

    for fn in (openblas_fn, libopenblas_fn, *companion_fns):
        url = f"https://conda.anaconda.org/conda-forge/{subdir}/{fn}"
        out = dl_dir / fn
        _download(url, out)
        if args.verbose:
            print(f"[condaforge-openblas] downloaded: {url}")
        _extract_conda_or_tar(out, dest_root)
        if args.verbose:
            print(f"[condaforge-openblas] extracted: {out.name}")

    lib_dir, bin_dir, include_dir = _verify_layout(dest_root, subdir)
    dlls = sorted(p.name for p in bin_dir.glob("*.dll") if p.is_file())

    env_items = {
        "OPENBLAS_LIB_DIR": str(lib_dir),
        "OPENBLAS_BIN_DIR": str(bin_dir),
        "OPENBLAS_INCLUDE_DIR": str(include_dir),
        # conda-forge libopenblas bundles LAPACK symbols (dsyevd_/dsyevr_),
        # but build.rs cannot detect this from lib names on Windows.
        "JANUSX_FORCE_OPENBLAS_LAPACK": "1",
    }
    if args.github_env:
        _append_github_env(str(args.github_env), env_items)

    print("[condaforge-openblas] selected:")
    print(f"  subdir       : {subdir}")
    print(f"  openblas     : {openblas_fn}")
    print(f"  libopenblas  : {libopenblas_fn}")
    if companion_fns:
        print(f"  companions   : {', '.join(companion_fns)}")
    if args.verbose:
        print(f"  depends      : {libopenblas_meta.get('depends', [])}")
        print(f"  dlls         : {', '.join(dlls)}")
    print("[condaforge-openblas] exports:")
    for k, v in env_items.items():
        print(f"  {k}={v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
