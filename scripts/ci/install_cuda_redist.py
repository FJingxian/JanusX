#!/usr/bin/env python3
"""Download minimal official NVIDIA CUDA redistributable archives for CI builds.

Fetches only the compile-time components needed by build.rs (cuda_nvcc,
cuda_cudart, cuda_cccl, libcublas) from NVIDIA's official redistrib JSON
manifest, verifies SHA-256 digests, and extracts them into a single standard
CUDA toolkit directory suitable for caching in GitHub Actions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import stat
import tarfile
import tempfile
import urllib.request
import zipfile

REDIST_BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist"
COMPONENTS = ("cuda_nvcc", "cuda_cudart", "cuda_cccl", "libcublas")


def _download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "JanusX-CI/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


def _download_file(url: str, out_path: pathlib.Path, expected_sha256: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "JanusX-CI/1.0"})
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=300) as resp, out_path.open("wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            h.update(chunk)
    actual = h.hexdigest().lower()
    if expected_sha256 and actual != expected_sha256.lower():
        raise RuntimeError(
            f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}"
        )


def _safe_rel_after_strip_top(member_name: str) -> pathlib.Path | None:
    norm = member_name.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if len(parts) <= 1:
        return None
    rel_parts = parts[1:]
    if any(p == ".." for p in rel_parts):
        raise RuntimeError(f"Unsafe archive member path: {member_name!r}")
    return pathlib.Path(*rel_parts)


def _extract_archive_strip_top(archive_path: pathlib.Path, dest_root: pathlib.Path) -> None:
    lower = archive_path.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                rel = _safe_rel_after_strip_top(info.filename)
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
            rel = _safe_rel_after_strip_top(member.name)
            if rel is None:
                continue
            target = dest_root / rel
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if member.issym():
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


def _verify_layout(dest_root: pathlib.Path, platform: str) -> None:
    is_win = platform.startswith("windows-")
    nvcc = dest_root / "bin" / ("nvcc.exe" if is_win else "nvcc")
    if not nvcc.is_file():
        raise RuntimeError(f"Missing nvcc after extraction: {nvcc}")

    if is_win:
        static_cands = [
            dest_root / "lib" / "x64" / "cudart_static.lib",
            dest_root / "lib" / "cudart_static.lib",
        ]
    else:
        static_cands = [
            dest_root / "lib" / "libcudart_static.a",
            dest_root / "lib64" / "libcudart_static.a",
        ]
    if not any(p.is_file() for p in static_cands):
        raise RuntimeError(
            "Missing static cudart library after extraction; checked: "
            + ", ".join(str(p) for p in static_cands)
        )

    for hdr in ("cuda_runtime.h", "cublas_v2.h"):
        if not (dest_root / "include" / hdr).is_file():
            raise RuntimeError(f"Missing required CUDA header: {dest_root / 'include' / hdr}")


def _append_github_env(path: str, items: dict[str, str]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for k, v in items.items():
            fh.write(f"{k}={v}\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Install minimal NVIDIA CUDA redistributable components for CI."
    )
    ap.add_argument("--version", required=True, help="CUDA redistrib version (e.g. 12.4.1, 12.8.1)")
    ap.add_argument(
        "--platform",
        required=True,
        choices=["linux-x86_64", "linux-sbsa", "windows-x86_64"],
        help="NVIDIA redistrib platform key",
    )
    ap.add_argument("--dest", required=True, help="Destination CUDA toolkit root directory")
    ap.add_argument(
        "--github-env",
        default="",
        help="Optional path to GITHUB_ENV to export CUDA_PATH and JANUSX_REQUIRE_CUDA_BED2BIT=1",
    )
    ap.add_argument("--verbose", action="store_true", default=False)
    args = ap.parse_args()

    dest_root = pathlib.Path(args.dest).resolve()
    marker_path = dest_root / ".janusx-cuda-redist-ready"
    marker_expected = f"{args.version}:{args.platform}\n"

    cache_valid = False
    if marker_path.is_file():
        try:
            if marker_path.read_text(encoding="utf-8") == marker_expected:
                _verify_layout(dest_root, args.platform)
                cache_valid = True
                print(
                    f"[cuda-redist] reusing cached CUDA {args.version} ({args.platform}) at {dest_root}",
                    flush=True,
                )
        except Exception:
            cache_valid = False
        if not cache_valid:
            marker_path.unlink(missing_ok=True)

    if not cache_valid:
        manifest_url = f"{REDIST_BASE_URL}/redistrib_{args.version}.json"
        if args.verbose:
            print(f"[cuda-redist] fetching {manifest_url}", flush=True)
        manifest = json.loads(_download_bytes(manifest_url).decode("utf-8"))

        if dest_root.exists():
            shutil.rmtree(dest_root)
        dest_root.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="janusx_cuda_redist_") as td:
            dl_dir = pathlib.Path(td)
            for comp in COMPONENTS:
                comp_entry = manifest.get(comp)
                if not isinstance(comp_entry, dict):
                    raise RuntimeError(f"Component {comp!r} missing from {manifest_url}")
                plat_entry = comp_entry.get(args.platform)
                if not isinstance(plat_entry, dict):
                    raise RuntimeError(
                        f"Platform {args.platform!r} missing for {comp!r} in {manifest_url}"
                    )
                rel_path = str(plat_entry["relative_path"]).lstrip("/")
                sha256 = str(plat_entry.get("sha256", ""))
                url = f"{REDIST_BASE_URL}/{rel_path}"
                out_file = dl_dir / pathlib.Path(rel_path).name
                print(f"[cuda-redist] downloading {comp}: {out_file.name}", flush=True)
                _download_file(url, out_file, sha256)
                _extract_archive_strip_top(out_file, dest_root)

        _verify_layout(dest_root, args.platform)
        marker_path.write_text(marker_expected, encoding="utf-8")
        print(
            f"[cuda-redist] installed CUDA {args.version} ({args.platform}) into {dest_root}",
            flush=True,
        )

    env_items = {
        "CUDA_PATH": str(dest_root),
        "JANUSX_REQUIRE_CUDA_BED2BIT": "1",
    }
    if args.github_env:
        _append_github_env(args.github_env, env_items)
    for k, v in env_items.items():
        print(f"  {k}={v}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
