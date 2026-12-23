#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import glob
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def _janusx_pkg_dir() -> str:
    spec = importlib.util.find_spec("janusx")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("cannot locate installed janusx package directory")
    for p in spec.submodule_search_locations:
        if p:
            return str(p)
    raise RuntimeError("cannot locate installed janusx package directory")


def _find_bundled_openblas() -> str:
    pkg_dir = _janusx_pkg_dir()
    root_parent = os.path.dirname(pkg_dir)
    cands = sorted(
        glob.glob(os.path.join(root_parent, "janusx.libs", "libopenblas*.so*"))
        + glob.glob(os.path.join(root_parent, "janusx.libs", "libopenblas*.dylib"))
        + glob.glob(os.path.join(pkg_dir, "openblas*.dll"))
        + glob.glob(os.path.join(pkg_dir, "libopenblas*.dll"))
    )
    if not cands:
        raise RuntimeError("bundled libopenblas not found in janusx.libs")
    return cands[0]


def _load_openblas_cdll(libpath: str) -> ctypes.CDLL:
    # On Windows, ensure package-local dependent DLLs (libgfortran, etc.)
    # are discoverable before loading openblas.dll.
    if sys.platform == "win32":
        pkg_dir = _janusx_pkg_dir()
        add_dir = getattr(os, "add_dll_directory", None)
        if callable(add_dir):
            add_dir(pkg_dir)
    return ctypes.CDLL(libpath)


def _check_no_bundled_openmp_runtime() -> None:
    """Fail if the wheel bundled any OpenMP runtime alongside OpenBLAS."""
    pkg_dir = Path(_janusx_pkg_dir())
    libs_dir = pkg_dir.parent / "janusx.libs"
    bad: list[str] = []
    omp_prefixes = ("libomp", "libgomp", "libiomp", "vcomp")
    if libs_dir.is_dir():
        for p in sorted(libs_dir.iterdir()):
            if p.is_file() and p.name.lower().startswith(omp_prefixes):
                bad.append(f"janusx.libs/{p.name}")
    # On Windows, runtime DLLs sit directly under janusx/ (scan non-recursively).
    if pkg_dir.is_dir():
        for p in sorted(pkg_dir.iterdir()):
            if (
                p.is_file()
                and p.suffix.lower() in {".dll", ".dylib", ".so"}
                and p.name.lower().startswith(omp_prefixes)
            ):
                bad.append(f"janusx/{p.name}")
    if bad:
        raise SystemExit(
            "Strict mode failed: wheel must bundle pthreads OpenBLAS without OpenMP "
            "runtime libraries in the Python package/libs directory; found: "
            + ", ".join(bad)
        )


def _validate_macos_extension_bundle_links(
    extension: str,
    deps: list[str],
    libs_dir: str,
    dylib_names: set[str],
) -> bool:
    relative_bundle_dir = Path(
        os.path.relpath(libs_dir, os.path.dirname(extension))
    ).as_posix()
    bundled_dep_prefix = f"@loader_path/{relative_bundle_dir}/"
    has_bundled_dependency = False
    for dep in deps:
        if Path(dep).name == os.path.basename(extension):
            # `otool -L` also prints the extension's own LC_ID_DYLIB entry.
            continue
        if dep.startswith("/usr/lib/") or dep.startswith("/System/Library/"):
            continue
        dep_name = Path(dep).name
        if dep_name not in dylib_names:
            raise RuntimeError(
                f"JanusX extension {os.path.basename(extension)} references "
                f"non-system dylib not bundled in the wheel: {dep}"
            )
        expected = f"{bundled_dep_prefix}{dep_name}"
        if dep != expected:
            raise RuntimeError(
                f"JanusX extension {os.path.basename(extension)} must load "
                f"{dep_name} from the wheel bundle ({expected}), got {dep}"
            )
        has_bundled_dependency = True
    return has_bundled_dependency


def _otool_deps(path: str) -> list[str]:
    proc = subprocess.run(
        ["otool", "-L", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines()[1:]]
    out: list[str] = []
    for ln in lines:
        if ln:
            out.append(ln.split(" (", 1)[0].strip())
    id_proc = subprocess.run(
        ["otool", "-D", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    id_lines = [ln.strip() for ln in (id_proc.stdout or "").splitlines()[1:] if ln.strip()]
    if id_lines and out and out[0] == id_lines[0]:
        out.pop(0)
    return out


def _check_macos_bundled_openblas_signature_and_probe_load() -> None:
    if sys.platform != "darwin":
        raise RuntimeError("--check-macos-bundled-openblas only supports macOS runners")

    pkg_dir = _janusx_pkg_dir()
    libs_dir = os.path.join(os.path.dirname(pkg_dir), "janusx.libs")
    dylibs = sorted(glob.glob(os.path.join(libs_dir, "*.dylib")))
    if not dylibs:
        raise RuntimeError(f"no bundled dylibs found under {libs_dir}")
    dylib_names = {os.path.basename(p) for p in dylibs}

    codesign_bin = "/usr/bin/codesign" if os.path.isfile("/usr/bin/codesign") else "codesign"
    for dylib in dylibs:
        proc = subprocess.run(
            [codesign_bin, "--verify", "--verbose=2", dylib],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        print(
            f"[check_installed_runtime] codesign_verify={os.path.basename(dylib)} rc={proc.returncode}"
        )
        if proc.returncode != 0:
            detail = (proc.stdout or "").strip()
            raise RuntimeError(
                f"codesign verification failed for {dylib}: {detail}"
            )

    extension_paths = sorted(str(path) for path in Path(pkg_dir).rglob("*.so"))
    if not extension_paths:
        raise RuntimeError(f"no JanusX extension modules found under {pkg_dir}")
    for extension in extension_paths:
        has_bundled_dependency = _validate_macos_extension_bundle_links(
            extension,
            _otool_deps(extension),
            libs_dir,
            dylib_names,
        )
        if has_bundled_dependency:
            proc = subprocess.run(
                [codesign_bin, "--verify", "--verbose=2", extension],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            print(
                "[check_installed_runtime] codesign_verify="
                f"{os.path.basename(extension)} rc={proc.returncode}"
            )
            if proc.returncode != 0:
                detail = (proc.stdout or "").strip()
                raise RuntimeError(
                    f"codesign verification failed for {extension}: {detail}"
                )

    bundled_openmp = sorted(
        name
        for name in dylib_names
        if name.lower().startswith(("libomp", "libgomp", "libiomp"))
    )
    if bundled_openmp:
        raise RuntimeError(
            "macOS wheel must bundle pthreads OpenBLAS without OpenMP runtime dylibs; found: "
            + ", ".join(bundled_openmp)
        )

    libopenblas_path = _find_bundled_openblas()
    if os.path.basename(libopenblas_path) not in dylib_names:
        raise RuntimeError(
            f"bundled OpenBLAS path is not present under janusx.libs: {libopenblas_path}"
        )

    # Require a self-contained wheel-local dependency graph. If bundled
    # OpenBLAS still references host-specific @rpath libs, runtime may silently
    # pick up Homebrew/Conda copies and reintroduce mixed-BLAS crashes.
    openblas_deps = _otool_deps(libopenblas_path)
    expected_bundle_dep_names = {
        Path(dep).name
        for dep in openblas_deps
        if not dep.startswith("/usr/lib/") and not dep.startswith("/System/Library/")
    }
    missing = sorted(name for name in expected_bundle_dep_names if name not in dylib_names)
    if missing:
        raise RuntimeError(
            "bundled macOS OpenBLAS closure is incomplete; missing "
            + ", ".join(missing)
        )

    for dylib in dylibs:
        deps = _otool_deps(dylib)
        for dep in deps:
            if dep.startswith("/usr/lib/") or dep.startswith("/System/Library/"):
                continue
            dep_name = Path(dep).name
            if dep_name.lower().startswith(("libomp", "libgomp", "libiomp")):
                raise RuntimeError(
                    f"bundled dylib {os.path.basename(dylib)} must not link OpenMP runtime: {dep}"
                )
            if dep_name not in dylib_names:
                raise RuntimeError(
                    f"bundled dylib {os.path.basename(dylib)} references non-bundled dependency {dep}"
                )
            expected = f"@loader_path/{dep_name}"
            if dep != expected:
                raise RuntimeError(
                    f"bundled dylib {os.path.basename(dylib)} should reference {expected}, got {dep}"
                )

    libpath = str(os.environ.get("JX_OPENBLAS_LIB_PATH", "")).strip()
    if not libpath:
        libpath = _find_bundled_openblas()
    if not os.path.isfile(libpath):
        raise RuntimeError(f"JX_OPENBLAS_LIB_PATH does not exist: {libpath}")

    print(f"[check_installed_runtime] probing_cdll={libpath}")
    lib = ctypes.CDLL(libpath)
    if not hasattr(lib, "openblas_get_parallel"):
        raise RuntimeError(
            "bundled macOS OpenBLAS lacks the required openblas_get_parallel symbol"
        )
    lib.openblas_get_parallel.restype = ctypes.c_int
    parallel = int(lib.openblas_get_parallel())
    print(f"[check_installed_runtime] macos_openblas_parallel={parallel}")
    if parallel != 1:
        raise RuntimeError(
            "bundled macOS OpenBLAS must use pthreads (openblas_get_parallel=1), "
            f"got {parallel}"
        )
    print("[check_installed_runtime] macOS bundled OpenBLAS load probe passed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify installed janusx runtime backend and Rust KMC entrypoints.")
    parser.add_argument(
        "--require-openblas",
        action="store_true",
        default=False,
        help="Require rust_sgemm_backend() == openblas.",
    )
    parser.add_argument(
        "--require-threaded-openblas",
        action="store_true",
        default=False,
        help="Require bundled OpenBLAS to be threaded (not SINGLE_THREADED).",
    )
    parser.add_argument(
        "--require-pthreads-openblas",
        action="store_true",
        default=False,
        help="Require bundled OpenBLAS to use pthreads (openblas_get_parallel() == 1, not OpenMP).",
    )
    parser.add_argument(
        "--check-kmc-load",
        "--check-kmer-count-run",
        action="store_true",
        default=False,
        help="Require janusx.janusx to export kmer_count_run().",
    )
    parser.add_argument(
        "--check-macos-bundled-openblas",
        action="store_true",
        default=False,
        help=(
            "On macOS, verify wheel-local extension dylib links, codesign for "
            "bundled dylibs, and probe ctypes.CDLL load for bundled OpenBLAS."
        ),
    )
    parser.add_argument(
        "--expect-build-date",
        default="",
        help="Require janusx.janusx.build_info()[0] to exactly match this YYYY-MM-DD date.",
    )
    parser.add_argument(
        "--expect-build-git-hash",
        default="",
        help="Require janusx.janusx.build_info()[1] to exactly match this 7-char git hash.",
    )
    args = parser.parse_args()

    expect_build_date = str(args.expect_build_date or "").strip()
    expect_build_git_hash = str(args.expect_build_git_hash or "").strip().lower()

    need_native_import = (
        args.require_openblas
        or args.require_threaded_openblas
        or args.require_pthreads_openblas
        or args.check_kmc_load
        or bool(expect_build_date)
        or bool(expect_build_git_hash)
    )
    if need_native_import:
        import janusx.janusx as jx

        backend = jx.rust_sgemm_backend()
        print(f"[check_installed_runtime] rust_sgemm_backend={backend}")
        if args.require_openblas and backend != "openblas":
            raise SystemExit(f"Strict mode failed: expected openblas backend, got {backend!r}")

        if expect_build_date or expect_build_git_hash:
            probe = getattr(jx, "build_info", None)
            if not callable(probe):
                raise SystemExit("Strict mode failed: janusx.janusx lacks build_info()")
            got_date, got_hash = probe()
            got_date = str(got_date or "").strip()
            got_hash = str(got_hash or "").strip().lower()
            print(f"[check_installed_runtime] build_info=({got_date!r}, {got_hash!r})")
            if expect_build_date and (not got_date or got_date == "unknown" or got_date != expect_build_date):
                raise SystemExit(
                    f"Strict mode failed: build_info() date mismatch: "
                    f"expected {expect_build_date!r}, got {got_date!r}"
                )
            if expect_build_git_hash and (not got_hash or got_hash == "unknown" or got_hash != expect_build_git_hash):
                raise SystemExit(
                    f"Strict mode failed: build_info() git hash mismatch: "
                    f"expected {expect_build_git_hash!r}, got {got_hash!r}"
                )

    if args.require_threaded_openblas or args.require_pthreads_openblas:
        if args.require_pthreads_openblas:
            _check_no_bundled_openmp_runtime()
        libpath = _find_bundled_openblas()
        lib = _load_openblas_cdll(libpath)
        print(f"[check_installed_runtime] bundled_openblas={libpath}")
        if not hasattr(lib, "openblas_get_config") or not hasattr(lib, "openblas_get_parallel"):
            raise SystemExit(
                "Strict mode failed: missing openblas_get_config/openblas_get_parallel symbols"
            )
        lib.openblas_get_config.restype = ctypes.c_char_p
        lib.openblas_get_parallel.restype = ctypes.c_int
        cfg_raw = lib.openblas_get_config()
        cfg = cfg_raw.decode("utf-8", "ignore") if cfg_raw else ""
        parallel = int(lib.openblas_get_parallel())
        print(f"[check_installed_runtime] openblas_config={cfg}")
        print(f"[check_installed_runtime] openblas_parallel={parallel}")
        # Prefer runtime parallel flag as the decisive signal:
        #   0 => no threading, 1 => pthreads, 2 => OpenMP.
        # Some binaries may still contain "SINGLE_THREADED" text in their
        # string table, so treat it as advisory unless runtime reports
        # non-parallel behavior.
        if args.require_pthreads_openblas and parallel != 1:
            raise SystemExit(
                "Strict mode failed: OpenBLAS runtime must use pthreads (parallel=1), "
                f"got openblas_get_parallel={parallel} (config={cfg!r})."
            )
        if parallel == 0:
            raise SystemExit(
                "Strict mode failed: OpenBLAS runtime reports no threading "
                f"(openblas_get_parallel={parallel}, config={cfg!r})."
            )

    if args.check_kmc_load:
        has_symbol = hasattr(jx, "kmer_count_run")
        print(f"[check_installed_runtime] kmer_count_run={has_symbol}")
        if not has_symbol:
            raise SystemExit("Strict mode failed: janusx.janusx lacks kmer_count_run()")

    if args.check_macos_bundled_openblas:
        _check_macos_bundled_openblas_signature_and_probe_load()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
