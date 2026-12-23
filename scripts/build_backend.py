from __future__ import annotations

import base64
import csv
import ctypes
import hashlib
import http.client
import importlib
import io
import json
import os
import platform
import re
import shutil
import ssl
import stat
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import fnmatch
import subprocess
import sysconfig
from pathlib import Path
from typing import Any

# We intentionally use a custom PEP517 backend (this file) to wrap maturin
# and inject optional native artifacts into wheels. Silence maturin's
# informational warning about non-`maturin` build-backend to reduce noise.
os.environ.setdefault("MATURIN_NO_MISSING_BUILD_BACKEND_WARNING", "1")

_MATURIN = importlib.import_module("maturin")


def _filter_optional_linux_build_requires(requires: list[str]) -> list[str]:
    # Linux wheel builds in this project are repaired later with auditwheel, so
    # `patchelf` must not be treated as a hard PEP517 build dependency.
    if not sys.platform.startswith("linux"):
        return requires
    filtered: list[str] = []
    skipped = False
    for req in requires:
        if str(req).strip().lower().startswith("patchelf"):
            skipped = True
            continue
        filtered.append(req)
    if skipped:
        print(
            "[build-backend] linux build: skipping optional `patchelf` PEP517 dependency.",
            flush=True,
        )
    return filtered


def _prepend_path_entry(path_entry: str) -> None:
    entry = str(path_entry).strip()
    if not entry:
        return
    current = str(os.environ.get("PATH", ""))
    parts = current.split(os.pathsep) if current else []
    norm_entry = os.path.normcase(os.path.normpath(entry))
    for p in parts:
        if os.path.normcase(os.path.normpath(p)) == norm_entry:
            return
    os.environ["PATH"] = entry + (os.pathsep + current if current else "")


def _ensure_maturin_on_path() -> None:
    # Build frontends may invoke this backend with a sanitized PATH that does
    # not include the active interpreter's scripts directory. Maturin's own
    # PEP517 shim shells out to `maturin ...`, so ensure both candidate
    # locations are visible.
    try:
        _prepend_path_entry(str(Path(sys.executable).resolve().parent))
    except Exception:
        pass
    try:
        scripts_dir = sysconfig.get_path("scripts")
    except Exception:
        scripts_dir = None
    if scripts_dir:
        _prepend_path_entry(str(scripts_dir))


def _build_wheel_via_python_module(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    options: list[str] = []
    add_args_fn = getattr(_MATURIN, "_additional_pep517_args", None)
    if callable(add_args_fn):
        try:
            options.extend(list(add_args_fn()))
        except Exception:
            pass
    get_args_fn = getattr(_MATURIN, "get_maturin_pep517_args", None)
    if callable(get_args_fn):
        try:
            options.extend(list(get_args_fn(config_settings)))
        except Exception:
            pass

    if "--compatibility" not in options and "--manylinux" not in options:
        options = ["--compatibility", "off", *options]

    command = [
        sys.executable,
        "-m",
        "maturin",
        "pep517",
        "build-wheel",
        "-i",
        sys.executable,
        *options,
    ]
    print(
        "[build-backend] fallback: running `" + " ".join(command) + "`",
        flush=True,
    )
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
    )
    output_bytes = result.stdout or b""
    if output_bytes:
        sys.stdout.buffer.write(output_bytes)
        sys.stdout.flush()
    if result.returncode != 0:
        raise RuntimeError(
            f"`python -m maturin` fallback failed with exit status {result.returncode}"
        )
    output = output_bytes.decode(errors="replace")
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    if len(lines) == 0:
        raise RuntimeError("maturin fallback produced empty output; cannot locate wheel path.")
    wheel_path = lines[-1]
    filename = os.path.basename(wheel_path)
    shutil.copy2(wheel_path, os.path.join(wheel_directory, filename))
    return filename


def _env_flag(name: str) -> bool:
    raw = str(os.environ.get(name, "")).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _env_flag_default_true(name: str) -> bool:
    raw = str(os.environ.get(name, "")).strip().lower()
    if not raw:
        return True
    return raw not in {"0", "false", "no", "off"}

def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return here.parent


def _sha256_record(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
    digest = base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode("ascii")
    return f"sha256={digest}", int(size)


def _is_macos_metadata_path(path: Path, root: Path | None = None) -> bool:
    rel = path.relative_to(root) if root is not None else path
    for part in rel.parts:
        if part == "__MACOSX" or part == ".DS_Store" or part.startswith("._"):
            return True
    return False


def _rewrite_record(extract_root: Path) -> None:
    dist_infos = [p for p in extract_root.glob("*.dist-info") if p.is_dir()]
    if len(dist_infos) != 1:
        raise RuntimeError(f"Expected one *.dist-info directory, got {len(dist_infos)}")
    dist = dist_infos[0]
    record = dist / "RECORD"

    rows: list[list[str]] = []
    files = sorted([
        p
        for p in extract_root.rglob("*")
        if p.is_file() and not _is_macos_metadata_path(p, extract_root)
    ])
    for p in files:
        rel = p.relative_to(extract_root).as_posix()
        if rel == f"{dist.name}/RECORD":
            continue
        h, sz = _sha256_record(p)
        rows.append([rel, h, str(sz)])
    rows.append([f"{dist.name}/RECORD", "", ""])

    with record.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)


def _iter_unique_existing_dirs(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for p in paths:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        key = str(rp).lower()
        if key in seen:
            continue
        seen.add(key)
        if rp.exists() and rp.is_dir():
            out.append(rp)
    return out


def _matching_conda_prefix() -> Path | None:
    raw = str(os.environ.get("CONDA_PREFIX", "")).strip()
    if not raw:
        return None
    try:
        prefix = Path(raw).resolve()
        runtime_prefixes = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}
        return prefix if prefix in runtime_prefixes else None
    except OSError:
        return None


def _windows_runtime_dirs() -> list[Path]:
    dirs: list[Path] = []
    for var in ("OPENBLAS_BIN_DIR", "OPENBLAS_LIB_DIR", "LIBRARY_BIN", "LIBRARY_LIB"):
        raw = str(os.environ.get(var, "")).strip()
        if raw:
            dirs.append(Path(raw))

    # Prefer libraries shipped with the interpreter running this build. A
    # build frontend may invoke an environment's Python directly while
    # inheriting a stale CONDA_PREFIX from another shell/environment.
    for prefix in dict.fromkeys((Path(sys.prefix), Path(sys.base_prefix))):
        dirs.extend(
            [
                prefix / "Library" / "bin",
                prefix / "Library" / "lib",
                prefix / "DLLs",
                prefix / "bin",
            ]
        )

    conda_prefix = _matching_conda_prefix()
    if conda_prefix is not None:
        cp = conda_prefix
        dirs.extend(
            [
                cp / "Library" / "bin",
                cp / "Library" / "lib",
                cp / "DLLs",
                cp / "bin",
            ]
        )
    return _iter_unique_existing_dirs(dirs)


def _collect_windows_runtime_dlls() -> list[Path]:
    if not sys.platform.startswith("win"):
        return []

    # Keep this list tight to avoid wheel bloat while covering pthreads
    # OpenBLAS + MinGW runtime dependencies. Deliberately exclude OpenMP DLLs
    # (libomp/libgomp/libiomp/vcomp) from the Python package root so we never
    # collide with XGBoost/scikit-learn OpenMP runtimes.
    patterns = [
        "libopenblas*.dll",
        "openblas*.dll",
        "liblapack*.dll",
        "lapack*.dll",
        "libblas*.dll",
        "blas*.dll",
        "libflang*.dll",
        "flang*.dll",
        "libgfortran*.dll",
        "libquadmath*.dll",
        "libgcc_s*.dll",
        "libwinpthread*.dll",
        "pthread*.dll",
        "libstdc++*.dll",
    ]
    picked: dict[str, Path] = {}
    for d in _windows_runtime_dirs():
        try:
            names = sorted(os.listdir(d))
        except Exception:
            continue
        for name in names:
            lname = name.lower()
            if not lname.endswith(".dll"):
                continue
            if not any(fnmatch.fnmatch(lname, pat) for pat in patterns):
                continue
            full = d / name
            if not full.is_file():
                continue
            key = name.lower()
            # Prefer the first match by search priority.
            picked.setdefault(key, full)
    return sorted(picked.values(), key=lambda p: p.name.lower())


def _macos_runtime_dirs() -> list[Path]:
    dirs: list[Path] = []

    for var in ("OPENBLAS_LIB_DIR", "OPENBLAS_INCLUDE_DIR"):
        raw = str(os.environ.get(var, "")).strip()
        if not raw:
            continue
        p = Path(raw)
        # OPENBLAS_INCLUDE_DIR may point to include/, so also try sibling lib/.
        dirs.append(p)
        if p.name.lower() == "include":
            dirs.append(p.parent / "lib")
        else:
            dirs.append(p.parent)

    # Match the runtime chooser: the active build interpreter's own prefix
    # wins over CONDA_PREFIX, which may be inherited from a different shell.
    for prefix in dict.fromkeys((Path(sys.prefix), Path(sys.base_prefix))):
        dirs.extend(
            [
                prefix / "lib",
                prefix / "Library" / "lib",
            ]
        )

    conda_prefix = _matching_conda_prefix()
    if conda_prefix is not None:
        cp = conda_prefix
        dirs.extend([cp / "lib", cp / "Library" / "lib"])

    # Common Homebrew prefixes (excluding libomp; macOS wheels bundle pthreads OpenBLAS).
    dirs.extend(
        [
            Path("/opt/homebrew/opt/openblas/lib"),
            Path("/usr/local/opt/openblas/lib"),
            Path("/opt/homebrew/opt/gcc/lib/gcc/current"),
            Path("/usr/local/opt/gcc/lib/gcc/current"),
        ]
    )
    return _iter_unique_existing_dirs(dirs)


def _otool_libraries(path: Path) -> list[str]:
    try:
        out = subprocess.check_output(
            ["otool", "-L", str(path)],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except Exception:
        return []

    lines = [ln.rstrip() for ln in out.splitlines()]
    if len(lines) <= 1:
        return []

    deps: list[str] = []
    for ln in lines[1:]:
        s = ln.strip()
        if not s:
            continue
        dep = s.split(" (", 1)[0].strip()
        if dep:
            deps.append(dep)
    return deps


def _is_macos_system_lib(dep: str) -> bool:
    return dep.startswith("/usr/lib/") or dep.startswith("/System/Library/")


def _run_macos_install_name_tool(args: list[str]) -> None:
    try:
        subprocess.run(
            ["install_name_tool", *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        out = str(exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(f"install_name_tool failed: {' '.join(args)}; {out}") from exc


def _codesign_macos_binary(path: Path) -> None:
    # install_name_tool mutates Mach-O load commands and invalidates signatures.
    cmd = ["/usr/bin/codesign", "--force", "--sign", "-", str(path)]
    if not Path(cmd[0]).is_file():
        cmd[0] = "codesign"
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        out = str(exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(f"codesign failed for {path.name}: {out}") from exc


def _resolve_macos_otool_dep(
    dep: str,
    *,
    origin_dir: Path,
    extra_dirs: list[Path],
) -> Path | None:
    s = str(dep).strip()
    if s == "":
        return None
    if _is_macos_system_lib(s):
        return None

    # Absolute dependency recorded by install name.
    if s.startswith("/"):
        p = Path(s)
        return p if p.is_file() else None

    dep_name = Path(s).name
    search_dirs: list[Path] = [origin_dir, *extra_dirs]
    seen: set[str] = set()
    for d in search_dirs:
        try:
            rd = d.resolve()
        except Exception:
            rd = d
        key = str(rd)
        if key in seen:
            continue
        seen.add(key)
        cand = rd / dep_name
        if cand.is_file():
            return cand.resolve()
    return None


def _collect_macos_openblas_dylibs() -> list[Path]:
    if sys.platform != "darwin":
        return []

    if str(os.environ.get("JANUSX_BUNDLE_OPENBLAS_DYLIB", "1")).strip().lower() in {"0", "false", "no", "off"}:
        return []

    strict = _env_flag("JANUSX_STRICT_OPENBLAS_BUNDLE")
    allow_openmp = _env_flag("JANUSX_ALLOW_OPENMP_OPENBLAS_BUNDLE")
    prefer = [
        "libopenblas.dylib",
        "libopenblas.0.dylib",
    ]
    runtime_dirs = _macos_runtime_dirs()
    skipped_openmp: list[tuple[Path, list[str]]] = []

    for d in runtime_dirs:
        cands: list[Path] = []
        for name in prefer:
            p = d / name
            if p.is_file():
                cands.append(p)
        if len(cands) == 0:
            cands.extend(sorted(p for p in d.glob("libopenblas*.dylib") if p.is_file()))
        if len(cands) == 0:
            continue

        # Keep all OpenBLAS aliases from the selected source directory so loader
        # can resolve both libopenblas.dylib and libopenblas.0.dylib references.
        seed: list[Path] = []
        seen_seed: set[str] = set()
        for p in sorted(d.glob("libopenblas*.dylib")):
            if not p.is_file():
                continue
            key = p.name.lower()
            if key in seen_seed:
                continue
            seen_seed.add(key)
            seed.append(p.resolve())
        if len(seed) == 0:
            seed.append(cands[0].resolve())

        # Recursive dependency closure for non-system absolute dylibs.
        search_dirs: list[Path] = [d, *runtime_dirs]
        picked: dict[str, Path] = {}
        queue: list[Path] = list(seed)
        openmp_deps: list[str] = []
        unresolved_non_sys: list[tuple[str, str]] = []
        while len(queue) > 0:
            cur = queue.pop(0)
            key = cur.name.lower()
            if key in picked:
                continue
            picked[key] = cur
            for dep in _otool_libraries(cur):
                dep_name = Path(dep).name.lower()
                if dep_name.startswith(("libomp", "libgomp", "libiomp")):
                    openmp_deps.append(dep)
                dep_path = _resolve_macos_otool_dep(
                    dep,
                    origin_dir=cur.parent,
                    extra_dirs=search_dirs,
                )
                if dep_path is None:
                    if not _is_macos_system_lib(dep):
                        unresolved_non_sys.append((cur.name, dep))
                    continue
                if dep_path.name.lower() not in picked:
                    queue.append(dep_path)

        if openmp_deps and not allow_openmp:
            skipped_openmp.append((d, sorted(set(openmp_deps))))
            continue
        if unresolved_non_sys and strict:
            cur_name, dep = unresolved_non_sys[0]
            raise RuntimeError(
                "JANUSX_STRICT_OPENBLAS_BUNDLE=1 but failed to resolve "
                f"macOS dylib dependency {dep!r} for {cur_name}."
            )
        return sorted(picked.values(), key=lambda p: p.name.lower())

    if skipped_openmp:
        details = ", ".join(f"{d} -> {deps}" for d, deps in skipped_openmp)
        msg = (
            f"Skipped OpenMP-linked macOS OpenBLAS candidate(s) ({details}) to avoid "
            "multi-libomp segfaults with XGBoost/scikit-learn. Install/build a pthreads "
            "OpenBLAS (e.g. `scripts/ci/build_macos_openblas.sh`) and point OPENBLAS_LIB_DIR to it."
        )
        if strict:
            raise RuntimeError(msg)
        print(f"[janusx build_backend] WARNING: {msg}", file=sys.stderr)
        return []

    if strict:
        raise RuntimeError(
            "JANUSX_STRICT_OPENBLAS_BUNDLE=1 but no macOS OpenBLAS dylib was found. "
            "Set OPENBLAS_LIB_DIR to a directory containing libopenblas*.dylib."
        )
    return []



def _rewrite_macos_dylib_install_names(extract_root: Path, rel_paths: list[Path]) -> None:
    if sys.platform != "darwin" or len(rel_paths) == 0:
        return

    dylibs: list[Path] = []
    by_name: dict[str, Path] = {}
    for rel in rel_paths:
        p = extract_root / rel
        if not p.is_file():
            continue
        if p.suffix.lower() != ".dylib":
            continue
        dylibs.append(p)
        by_name[p.name] = p

    if len(dylibs) == 0:
        return

    def _is_omp_family(name: str) -> bool:
        low = name.lower()
        return low.startswith("libomp") or low.startswith("libgomp")

    omp_canonical_name: str | None = None
    if "libomp.dylib" in by_name:
        omp_canonical_name = "libomp.dylib"
    else:
        omp_candidates = sorted(n for n in by_name.keys() if _is_omp_family(n))
        if len(omp_candidates) > 0:
            omp_canonical_name = omp_candidates[0]

    # Normalize dylib id so dependencies can resolve from wheel-local directory.
    for lib in dylibs:
        id_name = lib.name
        # Keep one logical OpenMP runtime id across libomp/libgomp aliases.
        # This prevents accidental double-loading of the same runtime family.
        if omp_canonical_name is not None and _is_omp_family(lib.name):
            id_name = omp_canonical_name
        _run_macos_install_name_tool(["-id", f"@loader_path/{id_name}", str(lib)])

    # Rewrite intra-bundle references to @loader_path/<name>.
    for lib in dylibs:
        for dep in _otool_libraries(lib):
            dep_name = Path(dep).name
            if omp_canonical_name is not None and _is_omp_family(dep_name):
                replacement = f"@loader_path/{omp_canonical_name}"
                if dep != replacement:
                    _run_macos_install_name_tool(["-change", dep, replacement, str(lib)])
                continue
            if dep_name not in by_name:
                continue
            replacement = f"@loader_path/{dep_name}"
            if dep == replacement:
                continue
            _run_macos_install_name_tool(["-change", dep, replacement, str(lib)])

    for lib in dylibs:
        _codesign_macos_binary(lib)


def _rewrite_macos_extension_install_names(
    extract_root: Path,
    bundled_rel_paths: list[Path],
) -> None:
    if sys.platform != "darwin" or len(bundled_rel_paths) == 0:
        return

    bundled_by_name = {
        rel.name: rel
        for rel in bundled_rel_paths
        if rel.suffix.lower() == ".dylib"
    }
    if not bundled_by_name:
        return

    package_dir = extract_root / "janusx"
    extensions = (
        sorted(
            p
            for p in package_dir.rglob("*.so")
            if p.is_file() and not _is_macos_metadata_path(p, extract_root)
        )
        if package_dir.is_dir()
        else []
    )
    if not extensions:
        raise RuntimeError("macOS wheel contains bundled dylibs but no JanusX extension module")

    for extension in extensions:
        changed = False
        for dep in _otool_libraries(extension):
            bundled_rel = bundled_by_name.get(Path(dep).name)
            if bundled_rel is None:
                continue
            bundled_path = extract_root / bundled_rel
            relative_dep = Path(os.path.relpath(bundled_path, extension.parent)).as_posix()
            replacement = f"@loader_path/{relative_dep}"
            if dep == replacement:
                continue
            _run_macos_install_name_tool(
                ["-change", dep, replacement, str(extension)]
            )
            changed = True
        if changed:
            _codesign_macos_binary(extension)


def _strip_macos_extensions(extract_root: Path) -> None:
    if sys.platform != "darwin" or not _env_flag("JANUSX_STRIP_MACOS_EXTENSION"):
        return
    package_dir = extract_root / "janusx"
    if not package_dir.is_dir():
        return
    for ext in sorted(
        p
        for p in package_dir.rglob("*.so")
        if p.is_file() and not _is_macos_metadata_path(p, extract_root)
    ):
        before = ext.stat().st_size
        subprocess.run(["strip", "-x", str(ext)], check=True)
        _codesign_macos_binary(ext)
        after = ext.stat().st_size
        print(
            f"[build-backend] stripped macOS extension {ext.name}: "
            f"{before / 1e6:.2f} MB -> {after / 1e6:.2f} MB",
            flush=True,
        )


def _inject_artifacts_into_wheel(
    wheel_path: Path,
    artifacts: list[tuple[Path, Path]],
    *,
    require_bundled_extension: bool,
) -> None:
    should_strip_macos = (
        sys.platform == "darwin"
        and require_bundled_extension
        and _env_flag("JANUSX_STRIP_MACOS_EXTENSION")
    )
    if len(artifacts) == 0 and not should_strip_macos:
        return

    with tempfile.TemporaryDirectory(prefix="janusx_wheel_edit_") as td:
        root = Path(td) / "wheel"
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(wheel_path, "r") as zf:
            zf.extractall(root)

        for src, rel in artifacts:
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)

        if should_strip_macos:
            _strip_macos_extensions(root)

        # For macOS wheel-local dylibs, fix install names to avoid dependence
        # on host-specific Homebrew/Conda absolute paths.
        mac_rel = [
            rel for _src, rel in artifacts
            if rel.as_posix().startswith("janusx.libs/")
        ]
        _rewrite_macos_dylib_install_names(root, mac_rel)
        if require_bundled_extension:
            _rewrite_macos_extension_install_names(root, mac_rel)

        _rewrite_record(root)

        rebuilt = wheel_path.with_suffix(".tmp.whl")
        with zipfile.ZipFile(
            rebuilt, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as zf:
            for p in sorted(root.rglob("*")):
                if p.is_file() and not _is_macos_metadata_path(p, root):
                    arc = p.relative_to(root).as_posix()
                    zf.write(p, arcname=arc)
        rebuilt.replace(wheel_path)


def _find_linux_ascend_toolkit() -> Path | None:
    if not sys.platform.startswith("linux"):
        return None
    candidates: list[Path] = []
    for var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        raw = str(os.environ.get(var, "")).strip()
        if raw:
            candidates.append(Path(raw).expanduser())
    home = Path.home()
    candidates.extend(
        [
            Path("/usr/local/Ascend/ascend-toolkit/latest"),
            home / "Ascend" / "ascend-toolkit" / "latest",
            Path("/usr/local/Ascend/cann"),
            home / "Ascend" / "cann",
        ]
    )
    for cand in candidates:
        if not cand.is_dir():
            continue
        has_cmake = any(
            (cand / sub / "ascendc.cmake").is_file()
            for sub in (
                "compiler/tikcpp/ascendc_kernel_cmake",
                "tools/tikcpp/ascendc_kernel_cmake",
                "atc/tikcpp/ascendc_kernel_cmake",
            )
        )
        has_compiler = (
            shutil.which("bisheng") is not None
            or shutil.which("ccec") is not None
            or (cand / "compiler" / "ccec_compiler" / "bin" / "bisheng").is_file()
            or (cand / "compiler" / "ccec_compiler" / "bin" / "ccec").is_file()
        )
        if has_cmake or has_compiler:
            return cand
    return None


def _normalize_ascend_soc_name(raw: str) -> str | None:
    token = str(raw or "").strip()
    if not token or token.lower() in {"unknown", "none", "n/a"}:
        return None
    if re.fullmatch(r"Ascend[A-Za-z0-9_]+", token):
        return token
    m = re.fullmatch(r"(?:Ascend)?((?:910|310)[A-Za-z0-9_-]*)", token, flags=re.IGNORECASE)
    if m is not None:
        suffix = m.group(1).replace("-", "_")
        return f"Ascend{suffix}"
    return None


def _parse_npu_smi_soc_version(output: str) -> str | None:
    for line in (output or "").splitlines():
        m = re.match(r"^\|\s*\d+\s+([A-Za-z0-9_-]+)\s*\|", line.strip())
        if m is None:
            continue
        soc = _normalize_ascend_soc_name(m.group(1))
        if soc is not None:
            return soc
    return None


def _detect_linux_ascend_soc_version(toolkit: Path) -> str | None:
    """Detect local Huawei Ascend NPU SoC (e.g. Ascend910B3) via AscendCL or npu-smi."""
    if not sys.platform.startswith("linux"):
        return None

    home = Path.home()
    lib_candidates: list[str] = ["libascendcl.so"]
    for base in (
        toolkit,
        Path("/usr/local/Ascend/nnrt/latest"),
        home / "Ascend" / "nnrt" / "latest",
    ):
        for sub in ("lib64", "runtime/lib64", "acllib/lib64"):
            cand = base / sub / "libascendcl.so"
            if cand.is_file():
                lib_candidates.append(str(cand))

    for lib_path in lib_candidates:
        try:
            lib = ctypes.CDLL(lib_path)
        except OSError:
            continue
        try:
            fn_soc = getattr(lib, "aclrtGetSocName", None)
            if fn_soc is None:
                continue
            fn_soc.argtypes = []
            fn_soc.restype = ctypes.c_char_p
            raw = fn_soc()
            if not raw:
                fn_init = getattr(lib, "aclInit", None)
                if fn_init is not None:
                    fn_init.argtypes = [ctypes.c_char_p]
                    fn_init.restype = ctypes.c_int32
                    rc = int(fn_init(None))
                    if rc in (0, 100002):
                        raw = fn_soc()
            if raw:
                soc = _normalize_ascend_soc_name(raw.decode("utf-8", errors="ignore"))
                if soc is not None:
                    return soc
        except Exception:
            continue

    npu_smi = shutil.which("npu-smi")
    if npu_smi:
        try:
            proc = subprocess.run(
                [npu_smi, "info"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                soc = _parse_npu_smi_soc_version(proc.stdout or "")
                if soc is not None:
                    return soc
        except Exception:
            pass

    return None


_ASCEND_OPS_REQUIRED_SYMBOL = "jx_ascendc_unpack_bed2bit_f32"


def _verify_ascend_ops_so(so_path: Path) -> None:
    if not so_path.is_file() or so_path.stat().st_size == 0:
        raise RuntimeError(f"Ascend C ops library is missing or empty: {so_path}")
    with so_path.open("rb") as fh:
        magic = fh.read(4)
    if magic != b"\x7fELF":
        raise RuntimeError(f"Ascend C ops library is not a valid ELF binary: {so_path}")

    nm_bin = shutil.which("nm")
    if nm_bin:
        proc = subprocess.run(
            [nm_bin, "-D", "--defined-only", str(so_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode == 0:
            found = any(
                line.strip().split()[-1] == _ASCEND_OPS_REQUIRED_SYMBOL
                for line in (proc.stdout or "").splitlines()
                if line.strip()
            )
            if not found:
                raise RuntimeError(
                    f"Ascend C ops library {so_path} does not export required symbol "
                    f"{_ASCEND_OPS_REQUIRED_SYMBOL!r}"
                )
            return

    readelf_bin = shutil.which("readelf")
    if readelf_bin:
        proc = subprocess.run(
            [readelf_bin, "--dyn-syms", "-W", str(so_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode == 0:
            found = any(
                (_ASCEND_OPS_REQUIRED_SYMBOL in line.split()) and ("UND" not in line.split())
                for line in (proc.stdout or "").splitlines()
            )
            if not found:
                raise RuntimeError(
                    f"Ascend C ops library {so_path} does not export required symbol "
                    f"{_ASCEND_OPS_REQUIRED_SYMBOL!r}"
                )
            return

    raise RuntimeError(
        f"Cannot verify dynamic export {_ASCEND_OPS_REQUIRED_SYMBOL!r} for {so_path}: "
        "neither `nm` nor `readelf` succeeded on this host."
    )


def _collect_linux_ascend_ops() -> tuple[list[Path], tempfile.TemporaryDirectory[str] | None]:
    if not sys.platform.startswith("linux"):
        return [], None
    if _env_flag("JANUSX_DISABLE_ASCEND_OPS") or _env_flag("JANUSX_DISABLE_ASCEND_BED2BIT"):
        return [], None

    require_ops = _env_flag("JANUSX_REQUIRE_ASCEND_OPS")
    root = _project_root()
    prebuilt = root / "python" / "janusx" / "libjx_ascend_bed2bit_ops.so"
    if prebuilt.is_file():
        try:
            _verify_ascend_ops_so(prebuilt)
            return [prebuilt], None
        except Exception as exc:
            if require_ops:
                raise RuntimeError(f"Prebuilt Ascend C ops validation failed: {exc}") from exc
            print(
                f"[build-backend] warning: ignoring invalid prebuilt Ascend C ops ({exc}).",
                file=sys.stderr,
                flush=True,
            )

    toolkit = _find_linux_ascend_toolkit()
    script = root / "scripts" / "build_ascend_ops.sh"
    if toolkit is None or not script.is_file():
        if require_ops:
            raise RuntimeError(
                "JANUSX_REQUIRE_ASCEND_OPS=1 but Ascend CANN Ascend C compiler was not found."
            )
        return [], None

    td = tempfile.TemporaryDirectory(prefix="janusx_ascend_ops_")
    out_dir = Path(td.name)
    env = os.environ.copy()
    env.setdefault("ASCEND_TOOLKIT_HOME", str(toolkit))
    if not str(env.get("SOC_VERSION", "")).strip():
        detected_soc = _detect_linux_ascend_soc_version(toolkit)
        if detected_soc:
            env["SOC_VERSION"] = detected_soc
            print(
                f"[build-backend] detected Ascend NPU SoC: {detected_soc}",
                flush=True,
            )
    ccec_bin = toolkit / "compiler" / "ccec_compiler" / "bin"
    if ccec_bin.is_dir():
        env["PATH"] = str(ccec_bin) + os.pathsep + env.get("PATH", "")
    extra_ld_dirs = [
        str(d)
        for d in (toolkit / "lib64", toolkit / "runtime" / "lib64")
        if d.is_dir()
    ]
    if extra_ld_dirs:
        prev_ld = str(env.get("LD_LIBRARY_PATH", "")).strip()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [*extra_ld_dirs, *([prev_ld] if prev_ld else [])]
        )
    try:
        subprocess.run(
            ["bash", str(script), str(out_dir)],
            check=True,
            env=env,
        )
        built = out_dir / "libjx_ascend_bed2bit_ops.so"
        _verify_ascend_ops_so(built)
    except Exception as exc:
        td.cleanup()
        if require_ops:
            raise RuntimeError(f"Failed to build/verify Ascend C unpack ops: {exc}") from exc
        print(
            f"[build-backend] warning: optional Ascend C ops build/validation failed ({exc}); "
            "continuing with runtime dlopen Ascend NPU backend.",
            file=sys.stderr,
            flush=True,
        )
        return [], None

    return [built], td


def _collect_linux_ascend_ops_sources() -> list[tuple[Path, Path]]:
    """Bundle Ascend C kernel sources and build script into Linux wheels.

    Allows runtime auto-compilation for the host's exact Ascend NPU SoC
    (e.g. Ascend910B1/B2/B3/B4) on first use without requiring a git checkout.
    """
    if not sys.platform.startswith("linux"):
        return []
    if _env_flag("JANUSX_DISABLE_ASCEND_OPS") or _env_flag("JANUSX_DISABLE_ASCEND_BED2BIT"):
        return []

    root = _project_root()
    candidates = [
        (
            root / "src" / "bed2bit_gpu" / "ascend_bed2bit_unpack.cpp",
            Path("janusx") / "_ascend_ops_src" / "ascend_bed2bit_unpack.cpp",
        ),
        (
            root / "src" / "bed2bit_gpu" / "ascend_max6_bitset.cpp",
            Path("janusx") / "_ascend_ops_src" / "ascend_max6_bitset.cpp",
        ),
        (
            root / "scripts" / "build_ascend_ops.sh",
            Path("janusx") / "_ascend_ops_src" / "build_ascend_ops.sh",
        ),
    ]
    if not all(src.is_file() for src, _rel in candidates):
        return []
    return candidates


_CUDA_REDIST_BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist"
_CUDA_REDIST_COMPONENTS = ("cuda_nvcc", "cuda_cudart", "cuda_cccl", "libcublas")
_CUDA_REDIST_REQUIRED_HEADERS = ("cuda_runtime.h", "cuda_fp16.h", "cublas_v2.h")


def _cuda_host_platform() -> str | None:
    if _env_flag("PYO3_CROSS"):
        return None
    machine = platform.machine().strip().lower()
    if sys.platform.startswith("win"):
        if machine in {"amd64", "x86_64"}:
            return "windows-x86_64"
        return None
    if sys.platform.startswith("linux"):
        if machine in {"x86_64", "amd64"}:
            return "linux-x86_64"
        if machine in {"aarch64", "arm64"}:
            return "linux-sbsa"
        return None
    return None


def _cuda_find_lib_dir(root: Path, plat: str) -> Path | None:
    is_win = plat.startswith("windows-")
    if is_win:
        cands = [
            root / "lib" / "x64",
            root / "targets" / "x64" / "lib",
            root / "lib",
        ]
        markers = ("cudart_static.lib", "cudart.lib")
    else:
        arch_target = "sbsa-linux" if plat == "linux-sbsa" else "x86_64-linux"
        cands = [
            root / "lib64",
            root / "targets" / arch_target / "lib",
            root / "lib",
        ]
        markers = ("libcudart_static.a", "libcudart.so")
    for cand in cands:
        if cand.is_dir() and any((cand / m).is_file() for m in markers):
            return cand
    return None


def _cuda_find_include_dirs(root: Path, plat: str) -> list[Path]:
    is_win = plat.startswith("windows-")
    cands = [root / "include", root / "include" / "cccl"]
    if is_win:
        cands.append(root / "targets" / "x64" / "include")
    else:
        arch_target = "sbsa-linux" if plat == "linux-sbsa" else "x86_64-linux"
        cands.append(root / "targets" / arch_target / "include")
    return [p for p in cands if p.is_dir()]


def _is_valid_cuda_root(root: Path, plat: str, *, require_static_cudart: bool = False) -> bool:
    is_win = plat.startswith("windows-")
    nvcc = root / "bin" / ("nvcc.exe" if is_win else "nvcc")
    if not nvcc.is_file():
        return False
    lib_dir = _cuda_find_lib_dir(root, plat)
    if lib_dir is None:
        return False
    if require_static_cudart:
        static_lib = "cudart_static.lib" if is_win else "libcudart_static.a"
        if not (lib_dir / static_lib).is_file():
            return False
    inc_dirs = _cuda_find_include_dirs(root, plat)
    if not inc_dirs:
        return False
    return all(
        any((d / hdr).is_file() for d in inc_dirs)
        for hdr in _CUDA_REDIST_REQUIRED_HEADERS
    )


def _cuda_root_from_nvcc(nvcc_path: Path, plat: str) -> Path | None:
    if not nvcc_path.is_file():
        return None
    cands = [nvcc_path]
    try:
        resolved = nvcc_path.resolve()
        if resolved not in cands:
            cands.append(resolved)
    except OSError:
        pass
    for cand in cands:
        root = cand.parent.parent
        if root and _is_valid_cuda_root(root, plat):
            return root
    return None


def _find_existing_cuda_root(plat: str) -> tuple[Path, bool] | None:
    """Return (cuda_root, needs_cuda_path_export) if a complete local CUDA Toolkit exists."""
    is_win = plat.startswith("windows-")
    nvcc_name = "nvcc.exe" if is_win else "nvcc"

    # 1. Explicit CUDA root environment variables.
    for var in ("CUDA_PATH", "CUDA_HOME", "CUDAToolkit_ROOT"):
        raw = str(os.environ.get(var, "")).strip()
        if raw:
            root = Path(raw)
            if _is_valid_cuda_root(root, plat):
                return root, False

    # 2. Explicit NVCC environment variable.
    raw_nvcc = str(os.environ.get("NVCC", "")).strip()
    if raw_nvcc:
        found = _cuda_root_from_nvcc(Path(raw_nvcc), plat)
        if found is not None:
            return found, False

    # 3. Standard OS installation locations.
    if is_win:
        bases: list[Path] = []
        pf = str(os.environ.get("ProgramFiles", "")).strip()
        if pf:
            bases.append(Path(pf) / "NVIDIA GPU Computing Toolkit" / "CUDA")
        default_base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if default_base not in bases:
            bases.append(default_base)
        for base in bases:
            if not base.is_dir():
                continue
            try:
                entries = sorted(base.iterdir(), reverse=True)
            except OSError:
                continue
            for entry in entries:
                if entry.is_dir() and _is_valid_cuda_root(entry, plat):
                    return entry, False
    else:
        default_link = Path("/usr/local/cuda")
        if _is_valid_cuda_root(default_link, plat):
            return default_link, False
        usr_local = Path("/usr/local")
        if usr_local.is_dir():
            try:
                entries = sorted(usr_local.iterdir(), reverse=True)
            except OSError:
                entries = []
            for entry in entries:
                if entry.is_dir() and entry.name.startswith("cuda-") and _is_valid_cuda_root(entry, plat):
                    return entry, False

    # 4. Active Python / Conda environments (including sys.base_prefix during pip isolated builds).
    env_prefixes: list[tuple[Path, bool]] = []
    seen_prefixes: set[str] = set()
    raw_conda = str(os.environ.get("CONDA_PREFIX", "")).strip()
    prefix_candidates: list[tuple[Path, bool]] = [
        (Path(sys.prefix), False),
        (Path(sys.base_prefix), True),
    ]
    if raw_conda:
        prefix_candidates.append((Path(raw_conda), False))
    for pref, needs_export in prefix_candidates:
        try:
            resolved = pref.resolve()
        except OSError:
            resolved = pref
        key = str(resolved).lower() if is_win else str(resolved)
        if key in seen_prefixes:
            continue
        seen_prefixes.add(key)
        env_prefixes.append((resolved, needs_export))
    for pref, needs_export in env_prefixes:
        cand = (pref / "Library") if is_win else pref
        if _is_valid_cuda_root(cand, plat):
            # In pip isolated builds, build.rs only sees the temp venv's PYO3_PYTHON,
            # not sys.base_prefix, so export CUDA_PATH when found via sys.base_prefix.
            return cand, needs_export

    # 5. Any complete nvcc on PATH.
    for raw_dir in str(os.environ.get("PATH", "")).split(os.pathsep):
        d = raw_dir.strip()
        if not d:
            continue
        found = _cuda_root_from_nvcc(Path(d) / nvcc_name, plat)
        if found is not None:
            return found, False

    return None


def _probe_nvidia_cuda_driver() -> tuple[int, int] | None:
    """Probe installed NVIDIA CUDA driver via nvcuda.dll / libcuda.so.1.

    Returns `(driver_cuda_version, device_count)` (for example `(13000, 1)`),
    or `None` when no NVIDIA CUDA driver library is present.
    """
    lib = None
    if sys.platform.startswith("win"):
        try:
            lib = ctypes.WinDLL("nvcuda.dll")
        except OSError:
            return None
    elif sys.platform.startswith("linux"):
        for name in ("libcuda.so.1", "libcuda.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            return None
    else:
        return None

    try:
        fn_drv = getattr(lib, "cuDriverGetVersion", None)
        if fn_drv is None:
            return None
        fn_drv.argtypes = [ctypes.POINTER(ctypes.c_int)]
        fn_drv.restype = ctypes.c_int
        drv_ver = ctypes.c_int(0)
        if int(fn_drv(ctypes.byref(drv_ver))) != 0 or int(drv_ver.value) <= 0:
            return None
    except Exception:
        return None

    dev_count = 0
    try:
        fn_init = getattr(lib, "cuInit", None)
        fn_cnt = getattr(lib, "cuDeviceGetCount", None)
        if fn_init is not None and fn_cnt is not None:
            fn_init.argtypes = [ctypes.c_uint]
            fn_init.restype = ctypes.c_int
            fn_cnt.argtypes = [ctypes.POINTER(ctypes.c_int)]
            fn_cnt.restype = ctypes.c_int
            if int(fn_init(0)) == 0:
                cnt = ctypes.c_int(0)
                if int(fn_cnt(ctypes.byref(cnt))) == 0 and int(cnt.value) > 0:
                    dev_count = int(cnt.value)
    except Exception:
        dev_count = 0

    return int(drv_ver.value), dev_count


def _select_auto_cuda_redist_version(plat: str, driver_ver: int | None) -> str | None:
    explicit = str(os.environ.get("JANUSX_AUTO_FETCH_CUDA_VERSION", "")).strip()
    if explicit:
        return explicit
    if driver_ver is not None:
        if driver_ver < 12000:
            return None
        if driver_ver >= 12080:
            return "12.8.1"
        return "12.4.1"
    return "12.8.1" if plat.startswith("windows-") else "12.4.1"


def _cuda_redist_cache_base() -> Path:
    explicit = str(os.environ.get("JANUSX_CUDA_CACHE_DIR", "")).strip()
    if explicit:
        return Path(explicit).expanduser()
    if sys.platform.startswith("win"):
        local_app = str(os.environ.get("LOCALAPPDATA", "")).strip()
        if local_app:
            return Path(local_app) / "janusx" / "cuda-redist"
    else:
        xdg = str(os.environ.get("XDG_CACHE_HOME", "")).strip()
        if xdg:
            return Path(xdg).expanduser() / "janusx" / "cuda-redist"
    return Path.home() / ".cache" / "janusx" / "cuda-redist"


def _cuda_safe_rel_after_strip_top(member_name: str) -> Path | None:
    norm = member_name.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if len(parts) <= 1:
        return None
    rel_parts = parts[1:]
    if any(p == ".." for p in rel_parts):
        raise RuntimeError(f"Unsafe CUDA redist archive member path: {member_name!r}")
    return Path(*rel_parts)


_RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}


def _is_retryable_download_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return int(getattr(exc, "code", 0) or 0) in _RETRYABLE_HTTP_STATUS
    return isinstance(
        exc,
        (
            urllib.error.URLError,
            http.client.HTTPException,
            ssl.SSLError,
            TimeoutError,
            ConnectionError,
            OSError,
        ),
    )


def _cuda_download_max_retries() -> int:
    raw = str(os.environ.get("JANUSX_CUDA_DOWNLOAD_RETRIES", "")).strip()
    if raw:
        try:
            return max(1, min(30, int(raw)))
        except ValueError:
            pass
    return 8


def _cuda_download_bytes(url: str, *, timeout: int = 20, max_attempts: int = 4) -> bytes:
    last_exc: BaseException | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "JanusX-BuildBackend/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not _is_retryable_download_error(exc):
                raise
            delay = min(16, 2 ** (attempt - 1))
            print(
                f"[build-backend] transient error fetching {Path(url).name} ({exc}); "
                f"retrying in {delay}s ({attempt}/{max_attempts})...",
                flush=True,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _cuda_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _cuda_download_file(
    url: str,
    out_path: Path,
    expected_sha256: str,
    *,
    timeout: int = 60,
    label: str = "",
    expected_size: int | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tag = label or out_path.name
    mib = 1024.0 * 1024.0
    expected_hash = expected_sha256.lower() if expected_sha256 else ""

    if out_path.is_file():
        try:
            if expected_hash and _cuda_file_sha256(out_path) == expected_hash:
                sz = out_path.stat().st_size
                print(
                    f"[build-backend]   {tag}: reusing cached archive ({sz / mib:.1f} MB)",
                    flush=True,
                )
                return
            out_path.unlink(missing_ok=True)
        except OSError:
            pass

    part_path = out_path.with_name(out_path.name + ".part")

    def _open_stream(offset: int):
        headers = {"User-Agent": "JanusX-BuildBackend/1.0"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(url, headers=headers)
        return urllib.request.urlopen(req, timeout=timeout)

    max_stalls = _cuda_download_max_retries()
    max_total_attempts = max(max_stalls * 3, 24)
    consecutive_stalls = 0
    total_attempts = 0

    while True:
        total_attempts += 1
        existing = 0
        if part_path.is_file():
            try:
                existing = part_path.stat().st_size
            except OSError:
                existing = 0
            if existing > 0 and expected_size and existing >= expected_size:
                if expected_hash and _cuda_file_sha256(part_path) == expected_hash:
                    part_path.replace(out_path)
                    print(
                        f"[build-backend]   {tag}: reusing completed partial archive ({existing / mib:.1f} MB)",
                        flush=True,
                    )
                    return
                part_path.unlink(missing_ok=True)
                existing = 0

        session_bytes = 0
        try:
            try:
                resp = _open_stream(existing)
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and existing > 0 and part_path.is_file():
                    if expected_hash and _cuda_file_sha256(part_path) == expected_hash:
                        part_path.replace(out_path)
                        print(
                            f"[build-backend]   {tag}: reusing completed partial archive ({existing / mib:.1f} MB)",
                            flush=True,
                        )
                        return
                    part_path.unlink(missing_ok=True)
                    existing = 0
                    resp = _open_stream(0)
                else:
                    raise

            t0 = time.monotonic()
            last_report_t = t0
            last_report_pct = -1
            total_bytes: int | None = (
                expected_size if (expected_size and expected_size > 0) else None
            )
            with resp:
                status_code = getattr(resp, "status", None)
                resuming = existing > 0 and status_code == 206
                if resuming:
                    downloaded = existing
                    open_mode = "ab"
                    raw_cr = resp.headers.get("Content-Range", "")
                    if "/" in raw_cr:
                        try:
                            cr_total = int(raw_cr.rsplit("/", 1)[1].strip())
                            if cr_total > 0:
                                total_bytes = cr_total
                        except ValueError:
                            pass
                    elif resp.headers.get("Content-Length"):
                        try:
                            cl_val = int(resp.headers["Content-Length"])
                            if cl_val > 0:
                                total_bytes = existing + cl_val
                        except ValueError:
                            pass
                    print(
                        f"[build-backend]   {tag}: resuming from {existing / mib:.1f} MB",
                        flush=True,
                    )
                else:
                    existing = 0
                    downloaded = 0
                    open_mode = "wb"
                    raw_cl = resp.headers.get("Content-Length")
                    if raw_cl:
                        try:
                            cl_val = int(raw_cl)
                            if cl_val > 0:
                                total_bytes = cl_val
                        except ValueError:
                            pass

                with part_path.open(open_mode) as fh:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        downloaded += len(chunk)
                        session_bytes += len(chunk)
                        now = time.monotonic()
                        elapsed = max(now - t0, 1e-6)
                        pct = int((downloaded * 100) // total_bytes) if total_bytes else -1
                        pct_step = (
                            total_bytes is not None
                            and pct >= last_report_pct + 10
                            and pct < 100
                        )
                        if (now - last_report_t) >= 2.0 or pct_step:
                            speed = (session_bytes / mib) / elapsed
                            if total_bytes:
                                pct_f = min(100.0, (downloaded * 100.0) / total_bytes)
                                print(
                                    f"[build-backend]   {tag}: {downloaded / mib:.1f} / {total_bytes / mib:.1f} MB "
                                    f"({pct_f:.1f}%, {speed:.2f} MB/s)",
                                    flush=True,
                                )
                                last_report_pct = pct
                            else:
                                print(
                                    f"[build-backend]   {tag}: {downloaded / mib:.1f} MB ({speed:.2f} MB/s)",
                                    flush=True,
                                )
                            last_report_t = now

            elapsed = max(time.monotonic() - t0, 1e-6)
            speed = (session_bytes / mib) / elapsed
            if total_bytes:
                pct_f = min(100.0, (downloaded * 100.0) / total_bytes)
                print(
                    f"[build-backend]   {tag}: {downloaded / mib:.1f} / {total_bytes / mib:.1f} MB "
                    f"({pct_f:.1f}%, {speed:.2f} MB/s, {elapsed:.1f}s)",
                    flush=True,
                )
            else:
                print(
                    f"[build-backend]   {tag}: {downloaded / mib:.1f} MB ({speed:.2f} MB/s, {elapsed:.1f}s)",
                    flush=True,
                )
            if total_bytes and downloaded < total_bytes:
                raise http.client.IncompleteRead(b"", total_bytes - downloaded)
            actual = _cuda_file_sha256(part_path)
            if expected_hash and actual != expected_hash:
                part_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}"
                )
            part_path.replace(out_path)
            return
        except Exception as exc:
            if not _is_retryable_download_error(exc):
                raise
            if session_bytes > 0:
                consecutive_stalls = 0
                delay = 2
            else:
                consecutive_stalls += 1
                delay = min(16, 2 ** (consecutive_stalls - 1))
            if consecutive_stalls >= max_stalls or total_attempts >= max_total_attempts:
                raise
            cached_mb = (
                (part_path.stat().st_size / mib) if part_path.is_file() else 0.0
            )
            print(
                f"[build-backend]   {tag}: connection interrupted ({exc}); "
                f"retrying in {delay}s (cached {cached_mb:.1f} MB, "
                f"attempt {total_attempts + 1}/{max_total_attempts})...",
                flush=True,
            )
            time.sleep(delay)


def _cuda_extract_archive_strip_top(archive_path: Path, dest_root: Path) -> None:
    dest_resolved = dest_root.resolve()
    lower = archive_path.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                rel = _cuda_safe_rel_after_strip_top(info.filename)
                if rel is None:
                    continue
                target = dest_root / rel
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
        return

    with tarfile.open(archive_path, mode="r:*") as tf:
        for member in tf.getmembers():
            rel = _cuda_safe_rel_after_strip_top(member.name)
            if rel is None:
                continue
            target = dest_root / rel
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if member.issym():
                if os.path.isabs(member.linkname):
                    raise RuntimeError(f"Unsafe absolute symlink in CUDA redist: {member.linkname!r}")
                link_resolved = (target.parent / member.linkname).resolve()
                try:
                    link_resolved.relative_to(dest_resolved)
                except ValueError as exc:
                    raise RuntimeError(
                        f"Symlink escapes CUDA redist root: {member.name!r} -> {member.linkname!r}"
                    ) from exc
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(member.linkname, target)
                continue
            if member.isreg():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                mode = stat.S_IMODE(member.mode)
                if mode:
                    os.chmod(target, mode)


def _ensure_cached_cuda_redist(version: str, plat: str) -> Path:
    cache_base = _cuda_redist_cache_base()
    dest_root = cache_base / f"{version}-{plat}"
    marker_path = dest_root / ".janusx-cuda-redist-ready"
    marker_expected = f"{version}:{plat}\n"

    if marker_path.is_file():
        try:
            if marker_path.read_text(encoding="utf-8") == marker_expected and _is_valid_cuda_root(
                dest_root, plat, require_static_cudart=True
            ):
                print(
                    f"[build-backend] reusing cached minimal CUDA {version} ({plat}) at {dest_root}",
                    flush=True,
                )
                return dest_root
        except OSError:
            pass

    cache_base.mkdir(parents=True, exist_ok=True)
    dl_dir = cache_base / "archives" / f"{version}-{plat}"
    dl_dir.mkdir(parents=True, exist_ok=True)
    manifest_url = f"{_CUDA_REDIST_BASE_URL}/redistrib_{version}.json"
    manifest_cache = dl_dir / f"redistrib_{version}.json"
    manifest = None
    if manifest_cache.is_file():
        try:
            manifest = json.loads(manifest_cache.read_text(encoding="utf-8"))
            print(
                f"[build-backend] reusing cached CUDA {version} ({plat}) redist manifest",
                flush=True,
            )
        except (OSError, ValueError):
            manifest = None
    if not isinstance(manifest, dict):
        print(
            f"[build-backend] fetching minimal CUDA {version} ({plat}) redist manifest...",
            flush=True,
        )
        raw_manifest = _cuda_download_bytes(manifest_url, timeout=20)
        manifest = json.loads(raw_manifest.decode("utf-8"))
        try:
            manifest_cache.write_bytes(raw_manifest)
        except OSError:
            pass

    staging_dir = Path(tempfile.mkdtemp(prefix=f".staging-{version}-{plat}-", dir=str(cache_base)))
    try:
        for comp in _CUDA_REDIST_COMPONENTS:
            comp_entry = manifest.get(comp)
            if not isinstance(comp_entry, dict):
                raise RuntimeError(f"Component {comp!r} missing from {manifest_url}")
            plat_entry = comp_entry.get(plat)
            if not isinstance(plat_entry, dict):
                raise RuntimeError(
                    f"Platform {plat!r} missing for {comp!r} in {manifest_url}"
                )
            rel_path = str(plat_entry["relative_path"]).lstrip("/")
            sha256 = str(plat_entry.get("sha256", ""))
            raw_size = plat_entry.get("size")
            try:
                expected_size = int(raw_size) if raw_size is not None else None
            except (TypeError, ValueError):
                expected_size = None
            url = f"{_CUDA_REDIST_BASE_URL}/{rel_path}"
            out_file = dl_dir / Path(rel_path).name
            print(
                f"[build-backend] downloading CUDA {version} component {comp}: {out_file.name}",
                flush=True,
            )
            _cuda_download_file(
                url,
                out_file,
                sha256,
                timeout=60,
                label=comp,
                expected_size=expected_size,
            )
            _cuda_extract_archive_strip_top(out_file, staging_dir)

        if not _is_valid_cuda_root(staging_dir, plat, require_static_cudart=True):
            raise RuntimeError(
                f"Extracted minimal CUDA {version} ({plat}) failed layout validation in {staging_dir}"
            )
        (staging_dir / ".janusx-cuda-redist-ready").write_text(marker_expected, encoding="utf-8")

        # Atomically promote staging_dir -> dest_root; tolerate a concurrent build finishing first.
        if marker_path.is_file() and _is_valid_cuda_root(dest_root, plat, require_static_cudart=True):
            shutil.rmtree(staging_dir, ignore_errors=True)
            shutil.rmtree(dl_dir, ignore_errors=True)
            return dest_root
        if dest_root.exists():
            shutil.rmtree(dest_root, ignore_errors=True)
        try:
            staging_dir.rename(dest_root)
        except OSError:
            if marker_path.is_file() and _is_valid_cuda_root(dest_root, plat, require_static_cudart=True):
                shutil.rmtree(staging_dir, ignore_errors=True)
                shutil.rmtree(dl_dir, ignore_errors=True)
                return dest_root
            raise
        shutil.rmtree(dl_dir, ignore_errors=True)
        print(
            f"[build-backend] cached minimal CUDA {version} ({plat}) at {dest_root}",
            flush=True,
        )
        return dest_root
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _maybe_prepare_cuda_toolchain() -> Path | None:
    """Best-effort ensure a complete CUDA Toolkit is visible to build.rs.

    - If a complete local CUDA Toolkit already exists, reuse it (exporting
      `CUDA_PATH` only when needed across pip isolated build envs).
    - Otherwise, when an NVIDIA CUDA >= 12.0 GPU driver is detected (or
      explicitly forced), best-effort download and cache minimal official
      NVIDIA CUDA redistributable components; on offline/network errors,
      log a warning and fall back cleanly to CPU.
    """
    if _env_flag("JANUSX_DISABLE_CUDA_BED2BIT"):
        return None
    plat = _cuda_host_platform()
    if plat is None:
        return None

    try:
        existing = _find_existing_cuda_root(plat)
        if existing is not None:
            root, needs_export = existing
            return root if needs_export else None

        if not _env_flag_default_true("JANUSX_AUTO_FETCH_CUDA"):
            return None

        raw_auto = str(os.environ.get("JANUSX_AUTO_FETCH_CUDA", "")).strip().lower()
        explicit_fetch = raw_auto in {"1", "true", "yes", "on", "force"} or _env_flag(
            "JANUSX_REQUIRE_CUDA_BED2BIT"
        )
        probed = _probe_nvidia_cuda_driver()
        if probed is None:
            if not explicit_fetch:
                return None
            driver_ver = None
        else:
            driver_ver, dev_count = probed
            if dev_count <= 0 and not explicit_fetch:
                return None

        version = _select_auto_cuda_redist_version(plat, driver_ver)
        if version is None:
            drv_major = (driver_ver or 0) // 1000
            drv_minor = ((driver_ver or 0) % 1000) // 10
            print(
                f"[build-backend] note: detected NVIDIA driver CUDA {drv_major}.{drv_minor} (< 12.0); "
                "skipping automatic CUDA 12.x toolkit fetch (update driver or install matching CUDA Toolkit).",
                file=sys.stderr,
                flush=True,
            )
            return None

        return _ensure_cached_cuda_redist(version, plat)
    except Exception as exc:
        if _env_flag("JANUSX_REQUIRE_CUDA_BED2BIT"):
            raise RuntimeError(
                f"JANUSX_REQUIRE_CUDA_BED2BIT=1 and automatic minimal CUDA toolkit setup failed: {exc}"
            ) from exc
        print(
            f"[build-backend] warning: automatic minimal CUDA toolkit setup failed after retries ({exc}); "
            "falling back to CPU build (partial downloads are kept in cache for the next run). "
            "Set JANUSX_REQUIRE_CUDA_BED2BIT=1 to fail instead of falling back, or JANUSX_AUTO_FETCH_CUDA=0 to disable auto-fetch.",
            file=sys.stderr,
            flush=True,
        )
        return None


def _inject_runtime_artifacts(
    wheel_directory: str,
    wheel_name: str,
    win_dlls: list[Path],
    mac_dylibs: list[Path],
    linux_pkg_libs: list[Path] | None = None,
    linux_extra_files: list[tuple[Path, Path]] | None = None,
    *,
    require_bundled_extension: bool,
) -> None:
    artifacts: list[tuple[Path, Path]] = []
    for dll in win_dlls:
        artifacts.append((dll, Path("janusx") / dll.name))
    for dylib in mac_dylibs:
        artifacts.append((dylib, Path("janusx.libs") / dylib.name))
    for so_lib in (linux_pkg_libs or []):
        artifacts.append((so_lib, Path("janusx") / so_lib.name))
    for src_path, rel_path in (linux_extra_files or []):
        artifacts.append((src_path, rel_path))

    should_strip_macos = (
        sys.platform == "darwin"
        and require_bundled_extension
        and _env_flag("JANUSX_STRIP_MACOS_EXTENSION")
    )
    if len(artifacts) == 0 and not should_strip_macos:
        return

    wheel_path = Path(wheel_directory).resolve() / wheel_name
    _inject_artifacts_into_wheel(
        wheel_path,
        artifacts,
        require_bundled_extension=require_bundled_extension,
    )
    if win_dlls:
        joined = ", ".join(sorted(d.name for d in win_dlls))
        print(f"[build-backend] injected runtime DLLs: {joined}", flush=True)
    if mac_dylibs:
        joined = ", ".join(sorted(d.name for d in mac_dylibs))
        print(f"[build-backend] injected macOS dylibs: {joined}", flush=True)
    if linux_pkg_libs:
        joined = ", ".join(sorted(d.name for d in linux_pkg_libs))
        print(f"[build-backend] injected Linux package libs: {joined}", flush=True)
    if linux_extra_files:
        joined = ", ".join(sorted(rel.as_posix() for _src, rel in linux_extra_files))
        print(f"[build-backend] injected Linux Ascend ops sources: {joined}", flush=True)


def get_requires_for_build_wheel(config_settings: dict[str, Any] | None = None) -> list[str]:
    return _filter_optional_linux_build_requires(
        list(_MATURIN.get_requires_for_build_wheel(config_settings))
    )


def get_requires_for_build_sdist(config_settings: dict[str, Any] | None = None) -> list[str]:
    return _MATURIN.get_requires_for_build_sdist(config_settings)


def repair_corrupted_cargo_registry_src(*, dry_run: bool = False) -> int:
    """Diagnostic helper (never run automatically during PEP 517 hooks).

    Removes unpacked Cargo registry crate directories that still have `.cargo-ok`
    but are missing `Cargo.toml`, ONLY when a matching `.crate` archive exists
    under `$CARGO_HOME/registry/cache/<index>/<crate>.crate` so Cargo can safely
    re-unpack it.
    """
    raw_home = str(os.environ.get("CARGO_HOME", "")).strip()
    try:
        cargo_home = Path(raw_home) if raw_home else (Path.home() / ".cargo")
        src_root = cargo_home / "registry" / "src"
        cache_root = cargo_home / "registry" / "cache"
        if not src_root.is_dir():
            return 0
    except OSError:
        return 0

    repaired = 0
    try:
        index_dirs = list(src_root.iterdir())
    except OSError:
        return 0

    for index_dir in index_dirs:
        try:
            if index_dir.is_symlink() or not index_dir.is_dir():
                continue
            crate_dirs = list(index_dir.iterdir())
        except OSError:
            continue
        cache_index_dir = cache_root / index_dir.name
        for crate_dir in crate_dirs:
            try:
                if crate_dir.is_symlink() or not crate_dir.is_dir():
                    continue
                ok_marker = crate_dir / ".cargo-ok"
                manifest = crate_dir / "Cargo.toml"
                archive = cache_index_dir / f"{crate_dir.name}.crate"
                if ok_marker.is_file() and not manifest.is_file() and archive.is_file():
                    if not dry_run:
                        try:
                            shutil.rmtree(crate_dir)
                        except OSError:
                            ok_marker.unlink(missing_ok=True)
                    repaired += 1
            except OSError:
                continue

    if repaired > 0:
        verb = "found" if dry_run else "repaired"
        print(
            f"[build-backend] {verb} {repaired} corrupted Cargo registry src "
            f"dir(s) missing Cargo.toml under {src_root}",
            flush=True,
        )
    return repaired


def prepare_metadata_for_build_wheel(
    metadata_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    _ensure_maturin_on_path()
    return _MATURIN.prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def get_requires_for_build_editable(config_settings: dict[str, Any] | None = None) -> list[str]:
    fn = getattr(_MATURIN, "get_requires_for_build_editable", None)
    if fn is None:
        return get_requires_for_build_wheel(config_settings)
    return _filter_optional_linux_build_requires(list(fn(config_settings)))


def prepare_metadata_for_build_editable(
    metadata_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    _ensure_maturin_on_path()
    fn = getattr(_MATURIN, "prepare_metadata_for_build_editable", None)
    if fn is None:
        return prepare_metadata_for_build_wheel(metadata_directory, config_settings)
    return fn(metadata_directory, config_settings)


def _parse_posix_octal(raw: bytes, *, allow_trailing_space_after_nul: bool = False) -> int | None:
    """Parse a strict POSIX ASCII octal field (matching scripts/ci/check_sdist_tar_format.py)."""
    if not raw or (raw[0] & 0x80):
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


def _scan_sdist_tar_stream(sdist_path: Path) -> tuple[bool, int]:
    """Scan raw 512-byte tar blocks, validating checksums, POSIX octal fields, and EOF markers.

    Returns `(needs_pax_repack, raw_member_count)`. Raises `RuntimeError` if the
    tar stream is corrupted (bad checksum, invalid octal UID/GID/size, truncated
    block/payload, missing EOF marker, or trailing non-zero blocks after EOF) so
    repacking never silently drops members or accepts invalid POSIX headers.
    """
    import gzip

    posix_magic = b"ustar\x00"
    posix_version = b"00"
    gnu_typeflags = {b"L", b"K", b"S", b"D", b"M", b"N", b"V"}
    meta_typeflags = {b"x", b"g", b"L", b"K"}
    needs_repack = False
    header_count = 0
    member_count = 0
    zero_blocks = 0
    seen_eof = False
    pending_pax_size: int | None = None

    with gzip.open(sdist_path, "rb") as gz:
        while True:
            block = gz.read(512)
            if not block:
                break
            if len(block) < 512:
                raise RuntimeError(
                    f"Corrupted sdist {sdist_path.name}: truncated tar block ({len(block)} bytes)"
                )
            if block == b"\x00" * 512:
                seen_eof = True
                zero_blocks += 1
                continue
            if seen_eof:
                raise RuntimeError(
                    f"Corrupted sdist {sdist_path.name}: non-zero block after EOF zero blocks"
                )

            header_count += 1
            raw_name = block[0:100].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            stored_chk = _parse_posix_octal(block[148:156], allow_trailing_space_after_nul=True)
            if stored_chk is None:
                raise RuntimeError(
                    f"Corrupted sdist {sdist_path.name}: invalid checksum field on header #{header_count} ({raw_name!r})"
                )
            computed_chk = sum(block[:148]) + (8 * 32) + sum(block[156:512])
            if stored_chk != computed_chk:
                raise RuntimeError(
                    f"Corrupted sdist {sdist_path.name}: tar header checksum mismatch on "
                    f"header #{header_count} ({raw_name!r}): stored={stored_chk}, computed={computed_chk}"
                )

            typeflag = block[156:157]
            magic = block[257:263]
            version = block[263:265]
            is_posix_header = (magic == posix_magic) and (version == posix_version)
            if not is_posix_header or typeflag in gnu_typeflags:
                needs_repack = True

            # Validate UID/GID with the same strict POSIX octal rule as CI
            for field_name, field_bytes in (("UID", block[108:116]), ("GID", block[116:124])):
                if field_bytes[0] & 0x80:
                    if is_posix_header:
                        raise RuntimeError(
                            f"Corrupted sdist {sdist_path.name}: GNU base-256 {field_name} in POSIX header #{header_count} ({raw_name!r})"
                        )
                    needs_repack = True
                elif _parse_posix_octal(field_bytes) is None:
                    if not is_posix_header and field_bytes == b"\x00" * 8:
                        needs_repack = True
                    else:
                        raise RuntimeError(
                            f"Corrupted sdist {sdist_path.name}: invalid POSIX octal {field_name} field "
                            f"{field_bytes!r} on header #{header_count} ({raw_name!r})"
                        )

            raw_size = block[124:136]
            if raw_size[0] & 0x80:
                if is_posix_header:
                    raise RuntimeError(
                        f"Corrupted sdist {sdist_path.name}: GNU base-256 size in POSIX header #{header_count} ({raw_name!r})"
                    )
                needs_repack = True
                size = raw_size[0] & 0x7F
                for b in raw_size[1:]:
                    size = (size << 8) | b
            else:
                parsed_size = _parse_posix_octal(raw_size)
                if parsed_size is None:
                    raise RuntimeError(
                        f"Corrupted sdist {sdist_path.name}: invalid POSIX octal size field "
                        f"{raw_size!r} on header #{header_count} ({raw_name!r})"
                    )
                size = parsed_size
            if pending_pax_size is not None and typeflag not in {b"x", b"g"}:
                size = pending_pax_size
                pending_pax_size = None

            if typeflag not in meta_typeflags:
                member_count += 1

            padded = ((size + 511) // 512) * 512
            if padded > 0:
                payload = gz.read(padded)
                if len(payload) < padded:
                    raise RuntimeError(
                        f"Corrupted sdist {sdist_path.name}: truncated payload on header #{header_count} ({raw_name!r})"
                    )
                if typeflag == b"x":
                    pax_payload = payload[:size]
                    pos = 0
                    while pos < len(pax_payload):
                        sp = pax_payload.find(b" ", pos)
                        if sp < 0:
                            break
                        try:
                            rec_len = int(pax_payload[pos:sp].decode("ascii"))
                        except ValueError:
                            break
                        if rec_len <= 0 or pos + rec_len > len(pax_payload):
                            break
                        body = pax_payload[sp + 1 : pos + rec_len].rstrip(b"\n")
                        if body.startswith(b"size="):
                            try:
                                pending_pax_size = int(body[5:].decode("ascii"))
                            except ValueError:
                                pass
                        pos += rec_len

    if header_count == 0:
        raise RuntimeError(f"Corrupted sdist {sdist_path.name}: archive contains no tar headers")
    if zero_blocks < 2:
        raise RuntimeError(
            f"Corrupted sdist {sdist_path.name}: missing tar end-of-archive zero blocks (found {zero_blocks})"
        )
    return needs_repack, member_count


def _sdist_member_manifest(sdist_path: Path) -> list[tuple[str, bytes, int, str, str]]:
    """Return ordered `(name, type, size, linkname, sha256)` manifest for all members."""
    manifest: list[tuple[str, bytes, int, str, str]] = []
    with tarfile.open(sdist_path, "r:gz") as tf:
        for member in tf.getmembers():
            digest = ""
            if member.isreg():
                h = hashlib.sha256()
                fobj = tf.extractfile(member)
                if fobj is None:
                    raise RuntimeError(
                        f"Failed to read regular member {member.name!r} from {sdist_path.name}"
                    )
                with fobj:
                    while True:
                        chunk = fobj.read(1 << 20)
                        if not chunk:
                            break
                        h.update(chunk)
                digest = h.hexdigest()
            manifest.append((member.name, member.type, member.size, member.linkname, digest))
    return manifest


def _ensure_pax_sdist(sdist_path: Path) -> None:
    """Ensure sdist .tar.gz uses POSIX.1-2001 pax format (no GNU/V7 headers).

    maturin>=1.14 emits pax headers natively (zero-touch fast path). When an
    older maturin (<1.14) builds a local sdist, validate source archive
    integrity first, repack in-place with PAX_FORMAT, and verify full member
    and content parity before atomic replacement.
    """
    if not sdist_path.is_file():
        return
    needs_repack, raw_member_count = _scan_sdist_tar_stream(sdist_path)
    if not needs_repack:
        return

    src_manifest = _sdist_member_manifest(sdist_path)
    if len(src_manifest) != raw_member_count:
        raise RuntimeError(
            f"Corrupted sdist {sdist_path.name}: tarfile read {len(src_manifest)} members "
            f"but raw tar stream contains {raw_member_count} members"
        )

    repacked = sdist_path.with_name(f".{sdist_path.name}.pax.tmp")
    try:
        with (
            tarfile.open(sdist_path, "r:gz") as zin,
            tarfile.open(repacked, "w:gz", format=tarfile.PAX_FORMAT, compresslevel=9) as zout,
        ):
            for member in zin.getmembers():
                info = tarfile.TarInfo(name=member.name)
                info.size = member.size
                info.mtime = member.mtime
                info.mode = member.mode
                info.type = member.type
                info.linkname = member.linkname
                info.uid = member.uid
                info.gid = member.gid
                info.uname = member.uname
                info.gname = member.gname
                if member.isreg():
                    fileobj = zin.extractfile(member)
                    zout.addfile(info, fileobj)
                else:
                    zout.addfile(info)

        still_needs_repack, dst_raw_count = _scan_sdist_tar_stream(repacked)
        if still_needs_repack:
            raise RuntimeError(
                f"Repacked sdist still contains non-PAX tar headers: {sdist_path.name}"
            )
        dst_manifest = _sdist_member_manifest(repacked)
        if dst_raw_count != len(dst_manifest) or dst_manifest != src_manifest:
            raise RuntimeError(
                f"Repacked sdist member/content mismatch for {sdist_path.name}: "
                f"source={len(src_manifest)} members, repacked={len(dst_manifest)} members"
            )

        repacked.replace(sdist_path)
        print(
            f"[build-backend] normalized sdist tar headers to POSIX pax format: "
            f"{sdist_path.name} ({len(dst_manifest)} members verified)",
            flush=True,
        )
    except Exception:
        repacked.unlink(missing_ok=True)
        raise


def _normalize_build_date(raw: str | None) -> str | None:
    s = str(raw or "").strip()
    if not s or "$Format:" in s or s.lower() == "unknown":
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return None
    try:
        from datetime import date as _date

        _date.fromisoformat(s)
    except ValueError:
        return None
    return s


def _normalize_git_hash(raw: str | None) -> str | None:
    s = str(raw or "").strip()
    if not s or "$Format:" in s or s.lower() == "unknown":
        return None
    if re.fullmatch(r"[0-9a-fA-F]{7,40}", s):
        return s[:7].lower()
    return None


def _is_own_git_repo(project_root: Path) -> bool:
    try:
        top = subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "--show-toplevel"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        ).strip()
        if not top:
            return False
        return Path(top).resolve() == project_root.resolve()
    except Exception:
        return False


def _read_cargo_metadata_build_info(cargo_text: str) -> tuple[str, str] | None:
    in_section = False
    build_date: str | None = None
    git_hash: str | None = None
    for raw_line in cargo_text.splitlines():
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
        key = k.strip()
        if key == "build_date":
            build_date = _normalize_build_date(val)
        elif key == "git_hash":
            git_hash = _normalize_git_hash(val)
    if build_date and git_hash:
        return build_date, git_hash
    return None


def _stamp_cargo_toml_metadata(cargo_text: str, build_date: str, git_hash: str) -> str:
    """Replace build_date and git_hash under [package.metadata.janusx] in Cargo.toml."""
    lines = cargo_text.splitlines(keepends=True)
    in_section = False
    found_section = False
    replaced_date = False
    replaced_hash = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_section:
                if not replaced_date:
                    out.append(f'build_date = "{build_date}"\n')
                    replaced_date = True
                if not replaced_hash:
                    out.append(f'git_hash = "{git_hash}"\n')
                    replaced_hash = True
            in_section = stripped == "[package.metadata.janusx]"
            if in_section:
                found_section = True
            out.append(line)
            continue
        if in_section:
            if re.match(r"^\s*build_date\s*=", line):
                out.append(f'build_date = "{build_date}"\n')
                replaced_date = True
                continue
            if re.match(r"^\s*git_hash\s*=", line):
                out.append(f'git_hash = "{git_hash}"\n')
                replaced_hash = True
                continue
        out.append(line)
    if found_section:
        if not replaced_date:
            out.append(f'build_date = "{build_date}"\n')
        if not replaced_hash:
            out.append(f'git_hash = "{git_hash}"\n')
    else:
        if out and not out[-1].endswith("\n"):
            out[-1] = out[-1] + "\n"
        out.append(
            "\n[package.metadata.janusx]\n"
            f'build_date = "{build_date}"\n'
            f'git_hash = "{git_hash}"\n'
        )
    return "".join(out)


def _resolve_source_build_info(project_root: Path) -> tuple[str, str]:
    """Resolve atomic (build_date, git_hash) pair: env -> own git HEAD -> Cargo.toml -> unknown."""
    env_date_raw = os.environ.get("JX_BUILD_DATE")
    env_hash_raw = os.environ.get("JX_BUILD_GIT_HASH")
    if (env_date_raw and env_date_raw.strip()) or (env_hash_raw and env_hash_raw.strip()):
        d = _normalize_build_date(env_date_raw)
        h = _normalize_git_hash(env_hash_raw)
        if d and h:
            return d, h

    if _is_own_git_repo(project_root):
        try:
            d_raw = subprocess.check_output(
                ["git", "-C", str(project_root), "log", "-1", "--format=%cs"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            ).strip()
            h_raw = subprocess.check_output(
                ["git", "-C", str(project_root), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            ).strip()
            d = _normalize_build_date(d_raw)
            h = _normalize_git_hash(h_raw)
            if d and h:
                return d, h
        except Exception:
            pass

    cargo_path = project_root / "Cargo.toml"
    if cargo_path.is_file():
        emb = _read_cargo_metadata_build_info(cargo_path.read_text(encoding="utf-8", errors="ignore"))
        if emb is not None:
            return emb

    return "unknown", "unknown"


def _finalize_sdist_with_build_info(sdist_path: Path, project_root: Path) -> None:
    """Validate raw sdist integrity, stamp Cargo.toml [package.metadata.janusx],
    normalize to POSIX pax format, and verify full member/content parity before replacing.
    """
    if not sdist_path.is_file():
        return

    # 1. Validate raw source archive integrity BEFORE any repacking.
    _needs_repack, raw_member_count = _scan_sdist_tar_stream(sdist_path)
    src_manifest = _sdist_member_manifest(sdist_path)
    if len(src_manifest) != raw_member_count:
        raise RuntimeError(
            f"Corrupted sdist {sdist_path.name}: tarfile read {len(src_manifest)} members "
            f"but raw tar stream contains {raw_member_count} members"
        )

    build_date, git_hash = _resolve_source_build_info(project_root)

    top_prefix: str | None = None
    for name, *_ in src_manifest:
        if "/" in name:
            top_prefix = name.split("/", 1)[0]
            break
    target_cargo = f"{top_prefix}/Cargo.toml" if top_prefix else "Cargo.toml"

    repacked = sdist_path.with_name(f".{sdist_path.name}.final.tmp")
    try:
        expected_manifest: list[tuple[str, bytes, int, str, str]] = []
        stamped_cargo = False
        with (
            tarfile.open(sdist_path, "r:gz") as zin,
            tarfile.open(repacked, "w:gz", format=tarfile.PAX_FORMAT, compresslevel=9) as zout,
        ):
            src_by_name = {entry[0]: entry for entry in src_manifest}
            for member in zin.getmembers():
                info = tarfile.TarInfo(name=member.name)
                info.size = member.size
                info.mtime = member.mtime
                info.mode = member.mode
                info.type = member.type
                info.linkname = member.linkname
                info.uid = member.uid
                info.gid = member.gid
                info.uname = member.uname
                info.gname = member.gname
                if member.isreg() and member.name == target_cargo:
                    fobj = zin.extractfile(member)
                    assert fobj is not None
                    raw_text = fobj.read().decode("utf-8")
                    fobj.close()
                    stamped_bytes = _stamp_cargo_toml_metadata(raw_text, build_date, git_hash).encode("utf-8")
                    info.size = len(stamped_bytes)
                    zout.addfile(info, io.BytesIO(stamped_bytes))
                    expected_manifest.append((
                        member.name,
                        member.type,
                        len(stamped_bytes),
                        member.linkname,
                        hashlib.sha256(stamped_bytes).hexdigest(),
                    ))
                    stamped_cargo = True
                elif member.isreg():
                    fileobj = zin.extractfile(member)
                    try:
                        zout.addfile(info, fileobj)
                    finally:
                        if fileobj is not None:
                            fileobj.close()
                    expected_manifest.append(src_by_name[member.name])
                else:
                    zout.addfile(info)
                    expected_manifest.append(src_by_name[member.name])

        if not stamped_cargo:
            raise RuntimeError(f"Expected {target_cargo} inside sdist {sdist_path.name}")

        still_needs_repack, dst_raw_count = _scan_sdist_tar_stream(repacked)
        if still_needs_repack:
            raise RuntimeError(
                f"Repacked sdist still contains non-PAX tar headers: {sdist_path.name}"
            )
        dst_manifest = _sdist_member_manifest(repacked)
        if dst_raw_count != len(dst_manifest) or dst_manifest != expected_manifest:
            raise RuntimeError(
                f"Repacked sdist member/content mismatch for {sdist_path.name}: "
                f"expected={len(expected_manifest)} members, repacked={len(dst_manifest)} members"
            )

        repacked.replace(sdist_path)
        print(
            f"[build-backend] finalized POSIX pax sdist with Cargo.toml metadata: "
            f"{sdist_path.name} ({len(dst_manifest)} members verified, "
            f"build_date={build_date}, git_hash={git_hash})",
            flush=True,
        )
    except Exception:
        repacked.unlink(missing_ok=True)
        raise


def build_sdist(
    sdist_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    _ensure_maturin_on_path()
    sdist_name = _MATURIN.build_sdist(sdist_directory, config_settings)
    sdist_path = Path(sdist_directory).resolve() / sdist_name
    _finalize_sdist_with_build_info(sdist_path, _project_root())
    return sdist_name


def _default_macos_deployment_target() -> str | None:
    if sys.platform != "darwin":
        return None
    if str(os.environ.get("MACOSX_DEPLOYMENT_TARGET", "")).strip():
        return None
    if platform.machine().strip().lower() in {"arm64", "aarch64"}:
        return "11.0"
    return None


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    win_dlls = _collect_windows_runtime_dlls()
    mac_dylibs = _collect_macos_openblas_dylibs()
    linux_ascend_ops, ascend_td = _collect_linux_ascend_ops()
    linux_ascend_ops_sources = _collect_linux_ascend_ops_sources()
    prev_cuda_path = os.environ.get("CUDA_PATH")
    auto_cuda_root = _maybe_prepare_cuda_toolchain()
    prev_macos_target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
    auto_macos_target = _default_macos_deployment_target()
    try:
        if auto_cuda_root is not None:
            os.environ["CUDA_PATH"] = str(auto_cuda_root)
        if auto_macos_target is not None:
            os.environ["MACOSX_DEPLOYMENT_TARGET"] = auto_macos_target
        if sys.platform.startswith("win") and _env_flag("JANUSX_REQUIRE_OPENBLAS"):
            has_openblas_dll = any("openblas" in p.name.lower() for p in win_dlls)
            if not has_openblas_dll:
                raise RuntimeError(
                    "JANUSX_REQUIRE_OPENBLAS=1 but no OpenBLAS runtime DLL was found for wheel bundling. "
                    "Set OPENBLAS_BIN_DIR/OPENBLAS_LIB_DIR or use a conda env with OpenBLAS in Library/bin."
                )
        _ensure_maturin_on_path()
        fn = getattr(_MATURIN, "build_editable", None)
        if fn is None:
            return build_wheel(wheel_directory, config_settings, metadata_directory)
        wheel_name = fn(wheel_directory, config_settings, metadata_directory)
        _inject_runtime_artifacts(
            wheel_directory,
            wheel_name,
            win_dlls,
            mac_dylibs,
            linux_ascend_ops,
            linux_ascend_ops_sources,
            require_bundled_extension=False,
        )
        return wheel_name
    finally:
        if auto_macos_target is not None:
            if prev_macos_target is None:
                os.environ.pop("MACOSX_DEPLOYMENT_TARGET", None)
            else:
                os.environ["MACOSX_DEPLOYMENT_TARGET"] = prev_macos_target
        if auto_cuda_root is not None:
            if prev_cuda_path is None:
                os.environ.pop("CUDA_PATH", None)
            else:
                os.environ["CUDA_PATH"] = prev_cuda_path
        if ascend_td is not None:
            ascend_td.cleanup()


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    win_dlls = _collect_windows_runtime_dlls()
    mac_dylibs = _collect_macos_openblas_dylibs()
    linux_ascend_ops, ascend_td = _collect_linux_ascend_ops()
    linux_ascend_ops_sources = _collect_linux_ascend_ops_sources()
    prev_cuda_path = os.environ.get("CUDA_PATH")
    auto_cuda_root = _maybe_prepare_cuda_toolchain()
    prev_macos_target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
    auto_macos_target = _default_macos_deployment_target()
    try:
        if auto_cuda_root is not None:
            os.environ["CUDA_PATH"] = str(auto_cuda_root)
        if auto_macos_target is not None:
            os.environ["MACOSX_DEPLOYMENT_TARGET"] = auto_macos_target
        if sys.platform.startswith("win") and _env_flag("JANUSX_REQUIRE_OPENBLAS"):
            has_openblas_dll = any("openblas" in p.name.lower() for p in win_dlls)
            if not has_openblas_dll:
                raise RuntimeError(
                    "JANUSX_REQUIRE_OPENBLAS=1 but no OpenBLAS runtime DLL was found for wheel bundling. "
                    "Set OPENBLAS_BIN_DIR/OPENBLAS_LIB_DIR or use a conda env with OpenBLAS in Library/bin."
                )
        _ensure_maturin_on_path()
        try:
            wheel_name = _MATURIN.build_wheel(
                wheel_directory,
                config_settings,
                metadata_directory,
            )
        except FileNotFoundError as exc:
            missing = str(getattr(exc, "filename", "")).strip().lower()
            if missing != "maturin":
                raise
            print(
                "[build-backend] warning: `maturin` executable not found on PATH; "
                "falling back to `python -m maturin`.",
                flush=True,
            )
            wheel_name = _build_wheel_via_python_module(
                wheel_directory,
                config_settings,
            )

        _inject_runtime_artifacts(
            wheel_directory,
            wheel_name,
            win_dlls,
            mac_dylibs,
            linux_ascend_ops,
            linux_ascend_ops_sources,
            require_bundled_extension=True,
        )
        return wheel_name
    finally:
        if auto_macos_target is not None:
            if prev_macos_target is None:
                os.environ.pop("MACOSX_DEPLOYMENT_TARGET", None)
            else:
                os.environ["MACOSX_DEPLOYMENT_TARGET"] = prev_macos_target
        if auto_cuda_root is not None:
            if prev_cuda_path is None:
                os.environ.pop("CUDA_PATH", None)
            else:
                os.environ["CUDA_PATH"] = prev_cuda_path
        if ascend_td is not None:
            ascend_td.cleanup()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="JanusX build backend diagnostic utilities.")
    ap.add_argument(
        "--repair-cargo-cache",
        action="store_true",
        help="Repair corrupted Cargo registry/src dirs that have a matching .crate archive.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Report corrupted Cargo registry/src dirs without deleting them.",
    )
    cli_args = ap.parse_args()
    if cli_args.repair_cargo_cache:
        repair_corrupted_cargo_registry_src(dry_run=cli_args.dry_run)
    else:
        ap.print_help()
