from __future__ import annotations

import base64
import csv
import hashlib
import importlib
import os
import shutil
import sys
import tempfile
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


def _rewrite_record(extract_root: Path) -> None:
    dist_infos = [p for p in extract_root.glob("*.dist-info") if p.is_dir()]
    if len(dist_infos) != 1:
        raise RuntimeError(f"Expected one *.dist-info directory, got {len(dist_infos)}")
    dist = dist_infos[0]
    record = dist / "RECORD"

    rows: list[list[str]] = []
    files = sorted([p for p in extract_root.rglob("*") if p.is_file()])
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
    extensions = sorted(package_dir.rglob("*.so")) if package_dir.is_dir() else []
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


def _inject_artifacts_into_wheel(
    wheel_path: Path,
    artifacts: list[tuple[Path, Path]],
    *,
    require_bundled_extension: bool,
) -> None:
    if len(artifacts) == 0:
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
        with zipfile.ZipFile(rebuilt, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(root.rglob("*")):
                if p.is_file():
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
            candidates.append(Path(raw))
    candidates.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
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
    ccec_bin = toolkit / "compiler" / "ccec_compiler" / "bin"
    if ccec_bin.is_dir():
        env["PATH"] = str(ccec_bin) + os.pathsep + env.get("PATH", "")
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


def _inject_runtime_artifacts(
    wheel_directory: str,
    wheel_name: str,
    win_dlls: list[Path],
    mac_dylibs: list[Path],
    linux_pkg_libs: list[Path] | None = None,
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

    if len(artifacts) == 0:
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


def build_sdist(
    sdist_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    return _MATURIN.build_sdist(sdist_directory, config_settings)


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    win_dlls = _collect_windows_runtime_dlls()
    mac_dylibs = _collect_macos_openblas_dylibs()
    linux_ascend_ops, ascend_td = _collect_linux_ascend_ops()
    try:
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
            require_bundled_extension=False,
        )
        return wheel_name
    finally:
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
    try:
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
            require_bundled_extension=True,
        )
        return wheel_name
    finally:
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
