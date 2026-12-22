#!/usr/bin/env python3
"""Install pthreads OpenBLAS + Fortran runtime for macOS wheels from conda-forge."""

from __future__ import annotations

import argparse
import ctypes
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

_VERSION_RE = re.compile(r"^\d+(?:\.\d+){0,2}$")
_CMD_RE = re.compile(r"^\s*cmd\s+(\S+)\s*$", re.MULTILINE)
_MINOS_RE = re.compile(r"^\s*minos\s+(\d+(?:\.\d+)*)\s*$", re.MULTILINE)
_LEGACY_VER_RE = re.compile(r"^\s*version\s+(\d+(?:\.\d+)*)\s*$", re.MULTILINE)

_RUNTIME_DEP_PREFIXES = (
    "libgfortran",
    "libquadmath",
    "libgcc",
)


def _parse_ver_tuple(v: str) -> tuple[int, ...]:
    nums = []
    for tok in str(v).split("."):
        m = re.match(r"^(\d+)", tok)
        nums.append(int(m.group(1)) if m is not None else 0)
    return tuple(nums)


def _parse_minos_tuple(raw: str) -> tuple[int, int, int]:
    text = raw.strip()
    if not _VERSION_RE.match(text):
        raise ValueError(f"Invalid version string: {raw!r}")
    parts = [int(p) for p in text.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def _iter_repodata_records(repodata: dict) -> list[tuple[str, dict]]:
    rows: list[tuple[str, dict]] = []
    for sec in ("packages.conda", "packages"):
        sec_map = repodata.get(sec, {})
        if isinstance(sec_map, dict):
            for fn, meta in sec_map.items():
                if isinstance(meta, dict):
                    rows.append((str(fn), meta))
    return rows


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
    return all(
        _version_matches_clause(version, part)
        for part in s.split(",")
        if part.strip()
    )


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
        raise RuntimeError(
            f"No conda-forge openblas package found for flavor={flavor!r}."
        )
    cands.sort()
    _, _, fn, meta = cands[-1]
    return fn, meta


def _find_openblas_dependency_hint(openblas_meta: dict) -> str | None:
    deps = openblas_meta.get("depends", [])
    if not isinstance(deps, list):
        return None
    for d in deps:
        s = str(d).strip()
        if s.startswith("libopenblas "):
            return s
    return None


def _pick_matching_libopenblas(
    repodata: dict,
    *,
    version: str,
    flavor: str,
    dep_hint: str | None,
) -> tuple[str, dict]:
    dep_build_hint = None
    if dep_hint:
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
            if not any(
                low == pfx or low.startswith(pfx) for pfx in _RUNTIME_DEP_PREFIXES
            ):
                continue
            picked = _pick_latest_package(repodata, pkg_name, ver_spec)
            if picked is not None:
                seen.add(pkg_name)
                out.append(picked[0])
                queue.append(picked[1])
    return out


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
            members = [
                n
                for n in zf.namelist()
                if n.startswith("pkg-") and n.endswith(".tar.zst")
            ]
            if not members:
                raise RuntimeError(f"No pkg-*.tar.zst found in {pkg_path}")
            zst_bytes = zf.read(members[0])
        dctx = zstd.ZstdDecompressor()
        tar_bytes = dctx.decompress(zst_bytes)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
            tf.extractall(dest_dir)
        return

    with tarfile.open(pkg_path, mode="r:*") as tf:
        tf.extractall(dest_dir)


def _run(*args: str) -> str:
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def _otool_deps(path: pathlib.Path) -> list[str]:
    out = _run("otool", "-L", str(path))
    deps: list[str] = []
    for line in out.splitlines()[1:]:
        s = line.strip()
        if not s:
            continue
        dep = s.split(" (", 1)[0].strip()
        if dep:
            deps.append(dep)
    return deps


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


def _is_system_lib(dep: str) -> bool:
    return dep.startswith("/usr/lib/") or dep.startswith("/System/Library/")


def _verify_macos_layout(
    root: pathlib.Path,
    *,
    required_arch: str,
    max_minos_str: str,
) -> tuple[pathlib.Path, pathlib.Path, list[pathlib.Path]]:
    lib_dir = root / "lib"
    include_dir = root / "include"
    if not lib_dir.is_dir():
        raise RuntimeError(f"missing lib directory: {lib_dir}")
    if not include_dir.is_dir():
        raise RuntimeError(f"missing include directory: {include_dir}")

    # Ensure both libopenblas.dylib and libopenblas.0.dylib aliases exist.
    candidates = sorted(
        p for p in lib_dir.glob("libopenblas*.dylib") if p.is_file()
    )
    if not candidates:
        raise RuntimeError(f"no libopenblas*.dylib found in {lib_dir}")
    primary = candidates[0].resolve()
    for alias in ("libopenblas.dylib", "libopenblas.0.dylib"):
        alias_path = lib_dir / alias
        if not alias_path.exists():
            alias_path.symlink_to(primary.name)

    max_minos = _parse_minos_tuple(max_minos_str)
    visited: dict[str, pathlib.Path] = {}
    queue: list[pathlib.Path] = [(lib_dir / "libopenblas.dylib").resolve()]

    while queue:
        cur = queue.pop(0)
        key = cur.name.lower()
        if key in visited:
            continue
        visited[key] = cur

        desc = _run("file", "-b", str(cur)).strip()
        if "Mach-O" not in desc:
            raise RuntimeError(f"{cur.name}: expected Mach-O binary, got {desc!r}")

        archs = _run("lipo", "-archs", str(cur)).split()
        if required_arch not in archs:
            raise RuntimeError(
                f"{cur.name}: missing required arch {required_arch!r} (got {archs})"
            )
        for arch in archs:
            load_cmds = _run("otool", "-arch", arch, "-l", str(cur))
            minos_list = _extract_minos_versions(load_cmds)
            if not minos_list:
                raise RuntimeError(f"{cur.name} ({arch}): missing minos load command")
            for ver_str in minos_list:
                if _parse_minos_tuple(ver_str) > max_minos:
                    raise RuntimeError(
                        f"{cur.name} ({arch}): minos={ver_str} exceeds max allowed {max_minos_str}"
                    )

        for dep in _otool_deps(cur):
            dep_name = pathlib.Path(dep).name
            low_name = dep_name.lower()
            if low_name.startswith(("libomp", "libgomp", "libiomp")):
                raise RuntimeError(
                    f"{cur.name} unexpectedly links OpenMP runtime: {dep}"
                )
            if _is_system_lib(dep):
                continue
            cand = lib_dir / dep_name
            if not cand.is_file():
                raise RuntimeError(
                    f"{cur.name} depends on {dep!r}, which was not found in {lib_dir}"
                )
            resolved = cand.resolve()
            if resolved.name.lower() not in visited:
                queue.append(resolved)

    # Runtime load + pthreads + LAPACK symbol probe on native macOS host.
    if sys.platform == "darwin":
        openblas_path = (lib_dir / "libopenblas.dylib").resolve()
        lib = ctypes.CDLL(str(openblas_path))
        lib.openblas_get_config.restype = ctypes.c_char_p
        lib.openblas_get_parallel.restype = ctypes.c_int
        cfg = (lib.openblas_get_config() or b"").decode("utf-8", "ignore")
        parallel = int(lib.openblas_get_parallel())
        print(f"[condaforge-macos-openblas] config={cfg}")
        print(f"[condaforge-macos-openblas] parallel={parallel}")
        if parallel != 1:
            raise RuntimeError(
                f"Expected pthreads OpenBLAS (parallel=1), got parallel={parallel} (config={cfg!r})"
            )
        for sym in (
            "openblas_set_num_threads",
            "openblas_get_num_threads",
            "dsyevd_",
            "dsyevr_",
        ):
            if getattr(lib, sym, None) is None:
                raise RuntimeError(f"{openblas_path.name} missing required symbol {sym!r}")

    return lib_dir, include_dir, sorted(visited.values(), key=lambda p: p.name.lower())


def _append_github_env(path: str, items: dict[str, str]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for k, v in items.items():
            f.write(f"{k}={v}\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Install pthreads OpenBLAS + Fortran runtime for macOS wheels from conda-forge."
    )
    ap.add_argument(
        "--subdir",
        default="osx-arm64",
        help="Conda subdir (default: osx-arm64)",
    )
    ap.add_argument(
        "--flavor",
        default="pthreads",
        choices=["pthreads", "openmp"],
        help="OpenBLAS flavor (default: pthreads)",
    )
    ap.add_argument(
        "--required-arch",
        default="arm64",
        help="Required Mach-O architecture slice (default: arm64)",
    )
    ap.add_argument(
        "--max-minos",
        default="11.0",
        help="Maximum allowed Mach-O minos version (default: 11.0)",
    )
    ap.add_argument(
        "--dest",
        required=True,
        help="Destination directory (must be absent or empty, not a symlink).",
    )
    ap.add_argument(
        "--github-env",
        default="",
        help="Path to GITHUB_ENV file to export OPENBLAS_LIB_DIR / OPENBLAS_INCLUDE_DIR / PKG_CONFIG_PATH.",
    )
    ap.add_argument("--verbose", action="store_true", default=False)
    args = ap.parse_args()

    subdir = str(args.subdir).strip()
    flavor = str(args.flavor).strip()
    dest_root = pathlib.Path(args.dest).absolute()
    if dest_root.is_symlink() or (
        dest_root.exists() and (not dest_root.is_dir() or any(dest_root.iterdir()))
    ):
        raise FileExistsError(f"Refusing to overwrite existing destination: {dest_root}")
    dest_root.parent.mkdir(parents=True, exist_ok=True)

    # Stage on the same filesystem so a failed download or validation cannot
    # leave a partially installed prefix that the workflow treats as a cache hit.
    with tempfile.TemporaryDirectory(dir=dest_root.parent, prefix=".janusx-openblas-") as tmp:
        dl_dir = pathlib.Path(tmp)
        staged_root = dl_dir / "prefix"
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
                print(f"[condaforge-macos-openblas] downloaded: {url}")
            _extract_conda_or_tar(out, staged_root)
            if args.verbose:
                print(f"[condaforge-macos-openblas] extracted: {out.name}")

        _, _, closure_dylibs = _verify_macos_layout(
            staged_root,
            required_arch=str(args.required_arch).strip(),
            max_minos_str=str(args.max_minos).strip(),
        )

        # POSIX rename also refuses a destination populated during the install.
        os.replace(staged_root, dest_root)
        lib_dir = dest_root / "lib"
        include_dir = dest_root / "include"
        env_items = {
            "OPENBLAS_LIB_DIR": str(lib_dir),
            "OPENBLAS_INCLUDE_DIR": str(include_dir),
        }
        pkgconfig_dir = lib_dir / "pkgconfig"
        if pkgconfig_dir.is_dir():
            prev_pc = os.environ.get("PKG_CONFIG_PATH", "")
            env_items["PKG_CONFIG_PATH"] = (
                f"{pkgconfig_dir}:{prev_pc}" if prev_pc else str(pkgconfig_dir)
            )

        if args.github_env:
            _append_github_env(str(args.github_env), env_items)

        print("[condaforge-macos-openblas] selected:")
        print(f"  subdir       : {subdir}")
        print(f"  openblas     : {openblas_fn}")
        print(f"  libopenblas  : {libopenblas_fn}")
        if companion_fns:
            print(f"  companions   : {', '.join(companion_fns)}")
        print(
            "  closure      : "
            + ", ".join(p.name for p in closure_dylibs)
        )
        print("[condaforge-macos-openblas] exports:")
        for k, v in env_items.items():
            print(f"  {k}={v}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
