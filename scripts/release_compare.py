#!/usr/bin/env python3
"""
Cross-platform (macOS / Linux / Windows) pre-release comparison suite for JanusX.

Compares a candidate build (e.g. current `main`) against a baseline release
(e.g. latest public PyPI release) across ALL `jx` CLI subcommands on:
  1. Runtime (wall-clock seconds & speedup ratio)
  2. Peak memory (Peak RSS / Working Set in MiB & delta)
  3. Result consistency (exit codes, mandatory output artifact assertions,
     deep numeric/VCF-phase/PLINK/JSON/.jxmodel-weight diffs)

Release gating is presented in the comprehensive Markdown & JSON report
(`Release Readiness Assessment: PASS | REVIEW_REQUIRED | BLOCKED`) rather than
relying solely on process exit code 0. Pass `--strict-exit` if CI exit-code
enforcement is also desired.

Example usage:
  # Self-check (same jx as baseline and candidate) before comparing two releases:
  python scripts/release_compare.py --baseline "jx" --candidate "jx" --profile quick

  # Auto-install public latest janusx in an isolated venv and compare against `jx`:
  python scripts/release_compare.py --candidate "jx" --install-public-latest --profile standard

  # Compare two explicit environments (macOS / Linux / Windows):
  python scripts/release_compare.py \
      --baseline "/path/to/pub_env/bin/jx" \
      --candidate "/path/to/main_env/bin/jx" \
      --profile standard --threads 4 --repeats 3 --out-dir release_compare_out
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import fnmatch
import gzip
import hashlib
import itertools
import json
import math
import os
import pickletools
import platform
import re
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time
import venv
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import psutil  # type: ignore
except Exception:
    psutil = None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class RunMetrics:
    cmd: list[str]
    exit_code: int
    wall_sec: float
    peak_rss_mb: float
    stdout_tail: str
    stderr_tail: str
    timed_out: bool = False


@dataclass
class FileDiffDetail:
    rel_path: str
    kind: str
    status: str  # IDENTICAL | NUMERIC_DIFF | TEXT_DIFF | BINARY_DIFF | COMPARE_ERROR
    max_abs_diff: Optional[float] = None
    max_rel_diff: Optional[float] = None
    pearson_r: Optional[float] = None
    gt_concordance: Optional[float] = None
    note: str = ""


@dataclass
class CaseComparison:
    case_id: str
    module: str
    difficulty: str  # standard | hard
    stochastic: bool
    description: str
    status: str
    # Status values:
    #   IDENTICAL | EXPECTED_DIFF | IMPROVED_FIX | DIFF_FILES | DIFF_NUMERIC |
    #   ASSERTION_FAILED | REGRESSION | BOTH_FAILED | SKIPPED_OPT_DEP | SKIPPED
    baseline: Optional[RunMetrics] = None
    candidate: Optional[RunMetrics] = None
    speedup: Optional[float] = None  # base_time / cand_time (>1 means candidate faster)
    rss_ratio: Optional[float] = None  # cand_rss / base_rss (<1 means candidate uses less RAM)
    only_in_baseline: list[str] = field(default_factory=list)
    only_in_candidate: list[str] = field(default_factory=list)
    file_diffs: list[FileDiffDetail] = field(default_factory=list)
    assertion_errors: list[str] = field(default_factory=list)
    triage_hint: str = ""


@dataclass
class CaseSpec:
    case_id: str
    module: str
    difficulty: str  # standard | hard
    description: str
    build_args: Callable[[Path, Path, dict[str, Path], int], Optional[list[str]]]
    expected_globs: list[str] = field(default_factory=list)
    min_stdout_chars: int = 0
    custom_validator: Optional[Callable[[Path, RunMetrics], list[str]]] = None
    optional_dep: Optional[str] = None
    stochastic: bool = False
    atol: float = 1e-4
    rtol: float = 1e-3
    timeout_sec: int = 600
    shared_out_subdir: Optional[str] = None
    depends_on: list[str] = field(default_factory=list)
    capture_stdout_file: Optional[str] = None


# ---------------------------------------------------------------------------
# Cross-platform process runner with accurate Peak RSS measurement
# ---------------------------------------------------------------------------


def _win32_peak_working_set_bytes(handle: int) -> int:
    if os.name != "nt":
        return 0

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        ok = psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(handle),
            ctypes.byref(counters),
            counters.cb,
        )
        if ok:
            return int(counters.PeakWorkingSetSize)
    except Exception:
        pass
    return 0


def _decode_tail(data: bytes, max_chars: int = 1400) -> str:
    txt = data.decode("utf-8", errors="replace").strip()
    if len(txt) <= max_chars:
        return txt
    return "...[truncated]...\n" + txt[-max_chars:]


def _build_subproc_env(
    cmd_prefix: list[str],
    env_extra: Optional[dict[str, str]] = None,
) -> dict[str, str]:
    """Build a consistent subprocess environment (prepending executable's bin dir to PATH)."""
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("MPLBACKEND", "Agg")
    if cmd_prefix:
        exe = cmd_prefix[0]
        exe_path: Optional[Path] = None
        if os.path.sep in exe or (os.path.altsep and os.path.altsep in exe):
            exe_path = Path(exe).expanduser()
        else:
            resolved = shutil.which(exe, path=env.get("PATH", ""))
            if resolved:
                exe_path = Path(resolved)
        if exe_path is not None:
            bin_dir = str(exe_path.parent)
            cur_path = env.get("PATH", "")
            parts = cur_path.split(os.pathsep) if cur_path else []
            if bin_dir and bin_dir not in parts:
                env["PATH"] = os.pathsep.join([bin_dir] + parts) if parts else bin_dir
    if env_extra:
        env.update(env_extra)
    return env


def run_measured(
    cmd: list[str],
    *,
    cwd: Path,
    timeout_sec: int = 600,
    env_extra: Optional[dict[str, str]] = None,
    stdout_file: Optional[Path] = None,
) -> RunMetrics:
    """Run a command and measure wall-clock time and Peak RSS across macOS/Linux/Windows."""
    env = _build_subproc_env(cmd, env_extra=env_extra)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain(stream, bucket: list[bytes]) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                bucket.append(chunk)
        except Exception:
            pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    peak_tree_bytes = 0
    stop_poll = threading.Event()

    def _poll_psutil() -> None:
        nonlocal peak_tree_bytes
        if psutil is None:
            return
        try:
            root_p = psutil.Process(proc.pid)
        except Exception:
            return
        while not stop_poll.is_set():
            try:
                total = root_p.memory_info().rss
                for child in root_p.children(recursive=True):
                    try:
                        total += child.memory_info().rss
                    except Exception:
                        pass
                if total > peak_tree_bytes:
                    peak_tree_bytes = total
            except Exception:
                break
            stop_poll.wait(0.025)

    t_poll = threading.Thread(target=_poll_psutil, daemon=True)
    if psutil is not None:
        t_poll.start()

    timed_out = False
    exit_code = -1
    os_peak_bytes = 0

    try:
        if os.name == "posix":
            deadline = t0 + max(1, int(timeout_sec))
            while True:
                pid_done, status, rusage = os.wait4(proc.pid, os.WNOHANG)
                if pid_done != 0:
                    if os.WIFEXITED(status):
                        exit_code = os.WEXITSTATUS(status)
                    elif os.WIFSIGNALED(status):
                        exit_code = -os.WTERMSIG(status)
                    else:
                        exit_code = int(status)
                    # macOS ru_maxrss is in bytes; Linux ru_maxrss is in KiB.
                    raw_rss = int(getattr(rusage, "ru_maxrss", 0))
                    os_peak_bytes = raw_rss if sys.platform == "darwin" else raw_rss * 1024
                    proc.returncode = exit_code
                    break
                if time.perf_counter() > deadline:
                    timed_out = True
                    proc.kill()
                    _, status, rusage = os.wait4(proc.pid, 0)
                    raw_rss = int(getattr(rusage, "ru_maxrss", 0))
                    os_peak_bytes = raw_rss if sys.platform == "darwin" else raw_rss * 1024
                    exit_code = -9
                    proc.returncode = exit_code
                    break
                time.sleep(0.015)
        else:
            try:
                exit_code = proc.wait(timeout=max(1, int(timeout_sec)))
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                exit_code = proc.wait()
            handle = getattr(proc, "_handle", None)
            if handle is not None:
                os_peak_bytes = _win32_peak_working_set_bytes(int(handle))
    finally:
        stop_poll.set()
        if psutil is not None:
            t_poll.join(timeout=1.0)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    wall_sec = max(0.0, time.perf_counter() - t0)
    peak_bytes = max(os_peak_bytes, peak_tree_bytes)
    stdout_raw = b"".join(stdout_chunks)
    if stdout_file is not None and int(exit_code) == 0:
        stdout_file.parent.mkdir(parents=True, exist_ok=True)
        stdout_file.write_bytes(stdout_raw)
    return RunMetrics(
        cmd=cmd,
        exit_code=int(exit_code),
        wall_sec=wall_sec,
        peak_rss_mb=peak_bytes / (1024.0 * 1024.0),
        stdout_tail=_decode_tail(stdout_raw),
        stderr_tail=_decode_tail(b"".join(stderr_chunks)),
        timed_out=timed_out,
    )


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def run_measured_repeats(
    cmd: list[str],
    *,
    cwd: Path,
    repeats: int,
    timeout_sec: int,
    clean_before_each: bool = True,
    stdout_file: Optional[Path] = None,
) -> RunMetrics:
    runs: list[RunMetrics] = []
    n = max(1, int(repeats))
    for _ in range(n):
        if clean_before_each:
            _reset_dir(cwd)
        m = run_measured(cmd, cwd=cwd, timeout_sec=timeout_sec, stdout_file=stdout_file)
        runs.append(m)
        if m.exit_code != 0:
            break
    if len(runs) == 1:
        return runs[0]
    last = runs[-1]
    return RunMetrics(
        cmd=last.cmd,
        exit_code=last.exit_code,
        wall_sec=statistics.median(r.wall_sec for r in runs),
        peak_rss_mb=max(r.peak_rss_mb for r in runs),
        stdout_tail=last.stdout_tail,
        stderr_tail=last.stderr_tail,
        timed_out=any(r.timed_out for r in runs),
    )


# ---------------------------------------------------------------------------
# Command parsing (Windows-safe quoting) & optional public-latest venv bootstrap
# ---------------------------------------------------------------------------


def parse_cmd_prefix(raw: str) -> list[str]:
    is_win = os.name == "nt"
    parts = shlex.split(raw.strip(), posix=(not is_win))
    if is_win:
        cleaned: list[str] = []
        for tok in parts:
            if len(tok) >= 2 and ((tok[0] == '"' and tok[-1] == '"') or (tok[0] == "'" and tok[-1] == "'")):
                tok = tok[1:-1]
            cleaned.append(tok)
        parts = cleaned
    if not parts:
        raise ValueError("Command prefix cannot be empty.")
    return parts


def bootstrap_public_baseline(workdir: Path, public_version: str = "latest") -> list[str]:
    """Create an isolated venv and install the public PyPI release of janusx."""
    venv_dir = workdir / "_baseline_venv"
    scripts_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    jx_bin = scripts_dir / ("jx.exe" if os.name == "nt" else "jx")
    py_bin = scripts_dir / ("python.exe" if os.name == "nt" else "python")

    if not jx_bin.is_file():
        print(f"[bootstrap] Creating isolated baseline venv at {venv_dir} ...")
        venv.EnvBuilder(with_pip=True, clear=False).create(str(venv_dir))
        pkg_spec = "janusx" if public_version in ("", "latest") else f"janusx=={public_version}"
        print(f"[bootstrap] Installing {pkg_spec} from PyPI ...")
        install_cmd = [str(py_bin), "-m", "pip", "install", "--upgrade", pkg_spec]
        res = subprocess.run(install_cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to install {pkg_spec} into {venv_dir} (exit={res.returncode}). "
                "You can pass --baseline explicitly with an existing jx executable instead."
            )
    if not jx_bin.is_file():
        return [str(py_bin), "-m", "janusx.script.JanusX"]
    return [str(jx_bin)]


def query_version_string(cmd_prefix: list[str], cwd: Path) -> str:
    m = run_measured(cmd_prefix + ["-v"], cwd=cwd, timeout_sec=60)
    txt = (m.stdout_tail + "\n" + m.stderr_tail).strip()
    for line in txt.splitlines():
        if "JanusX v" in line or "version" in line.lower():
            return line.strip()
    return f"exit={m.exit_code}"


# ---------------------------------------------------------------------------
# Synthetic dataset & challenging fixture generation (pure Python + jx sim)
# ---------------------------------------------------------------------------


PROFILE_SIZES: dict[str, dict[str, int]] = {
    "quick": {"nsnp_k": 2, "n_ind": 120, "n_chr": 3, "imp_snps": 240, "imp_ref": 40, "imp_tgt": 16},
    "standard": {"nsnp_k": 5, "n_ind": 240, "n_chr": 3, "imp_snps": 450, "imp_ref": 60, "imp_tgt": 24},
    "stress": {"nsnp_k": 20, "n_ind": 800, "n_chr": 5, "imp_snps": 1200, "imp_ref": 120, "imp_tgt": 48},
}


def _open_text_maybe_gz(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _rewrite_bim_multi_chrom(src_bim: Path, dst_bim: Path, n_chr: int) -> list[tuple[str, str, int]]:
    """Distribute simulated SNPs evenly across n_chr chromosomes with 20 kb spacing."""
    lines = src_bim.read_text(encoding="utf-8").splitlines()
    total = len(lines)
    per_chr = max(1, (total + n_chr - 1) // n_chr)
    out_lines: list[str] = []
    meta: list[tuple[str, str, int]] = []
    for i, line in enumerate(lines):
        cols = line.split()
        if len(cols) < 6:
            continue
        chrom = str(min(n_chr, (i // per_chr) + 1))
        local_idx = (i % per_chr) + 1
        pos = local_idx * 20_000
        cm = pos / 1_000_000.0
        snp_id = f"chr{chrom}_{pos}"
        out_lines.append(f"{chrom}\t{snp_id}\t{cm:.6f}\t{pos}\t{cols[4]}\t{cols[5]}")
        meta.append((chrom, snp_id, pos))
    dst_bim.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return meta


def _write_phased_and_imputation_vcfs(
    *,
    fixtures_dir: Path,
    n_snps: int,
    n_ref: int,
    n_tgt: int,
    seed: int = 2026,
) -> dict[str, Path]:
    """Generate deterministic phased VCF, clean ref/target imputation VCFs, and dirty target VCF."""
    import random

    rng = random.Random(seed)
    paths: dict[str, Path] = {}

    ref_samples = [f"REF_{i:03d}" for i in range(1, n_ref + 1)]
    tgt_samples = [f"TGT_{i:03d}" for i in range(1, n_tgt + 1)]
    all_samples = ref_samples + tgt_samples

    n_founders = 8
    founders: list[list[int]] = [
        [1 if rng.random() < 0.35 else 0 for _ in range(n_snps)]
        for _ in range(n_founders)
    ]

    def _make_mosaic_hap() -> list[int]:
        hap: list[int] = []
        cur = rng.randrange(n_founders)
        for s in range(n_snps):
            if s > 0 and s % 45 == 0 and rng.random() < 0.6:
                cur = rng.randrange(n_founders)
            allele = founders[cur][s]
            if rng.random() < 0.01:
                allele = 1 - allele
            hap.append(allele)
        return hap

    ref_haps = [(_make_mosaic_hap(), _make_mosaic_hap()) for _ in range(n_ref)]
    tgt_haps = [(_make_mosaic_hap(), _make_mosaic_hap()) for _ in range(n_tgt)]

    header_common = [
        "##fileformat=VCFv4.2",
        "##contig=<ID=1,length=50000000>",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
    ]

    # 1. Phased VCF (all samples) for `jx ct` and `jx ibd`
    phased_vcf = fixtures_dir / "phased_cohort.vcf.gz"
    with gzip.open(phased_vcf, "wt", encoding="utf-8", newline="\n") as fh:
        for h in header_common:
            fh.write(h + "\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(all_samples) + "\n")
        for s in range(n_snps):
            pos = (s + 1) * 25_000
            gts = [f"{ha[s]}|{hb[s]}" for (ha, hb) in (ref_haps + tgt_haps)]
            if len(set(gts)) == 1:
                gts[0] = "0|1"
            fh.write(f"1\t{pos}\tsnp_{s+1}\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(gts) + "\n")
    paths["phased_vcf"] = phased_vcf

    # Matching phenotype for phased_cohort (`jx ct`)
    phased_pheno = fixtures_dir / "phased_cohort.pheno.tsv"
    with open(phased_pheno, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("IID\ttrait_ct\n")
        for idx, sid in enumerate(all_samples):
            h1, h2 = (ref_haps + tgt_haps)[idx]
            val = 10.0 + 1.2 * (h1[10] + h2[10]) + 0.8 * (h1[11] + h2[11]) + rng.gauss(0.0, 0.7)
            fh.write(f"{sid}\t{val:.6f}\n")
    paths["phased_pheno"] = phased_pheno

    # 2. Clean reference panel VCF (phased) for `jx imp` and `jx ibd --mode ancestry`
    imp_ref_vcf = fixtures_dir / "imp_ref.vcf.gz"
    with gzip.open(imp_ref_vcf, "wt", encoding="utf-8", newline="\n") as fh:
        for h in header_common:
            fh.write(h + "\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ref_samples) + "\n")
        for s in range(n_snps):
            pos = (s + 1) * 25_000
            gts = [f"{ha[s]}|{hb[s]}" for (ha, hb) in ref_haps]
            if len(set(gts)) == 1:
                gts[0] = "0|1"
            fh.write(f"1\t{pos}\tref_{s+1}\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(gts) + "\n")
    paths["imp_ref_vcf"] = imp_ref_vcf

    # 2b. Full-density phased target VCF for `jx ibd --mode ancestry` & `postibd`
    ibd_tgt_vcf = fixtures_dir / "ibd_ancestry_target.vcf.gz"
    with gzip.open(ibd_tgt_vcf, "wt", encoding="utf-8", newline="\n") as fh:
        for h in header_common:
            fh.write(h + "\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(tgt_samples) + "\n")
        for s in range(n_snps):
            pos = (s + 1) * 25_000
            gts = [f"{ha[s]}|{hb[s]}" for (ha, hb) in tgt_haps]
            fh.write(f"1\t{pos}\ttgt_{s+1}\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(gts) + "\n")
    paths["ibd_tgt_vcf"] = ibd_tgt_vcf

    # 3. Clean target VCF (every 3rd SNP kept, unphased, ~5% missing) for `jx imp`
    imp_tgt_vcf = fixtures_dir / "imp_target.vcf.gz"
    with gzip.open(imp_tgt_vcf, "wt", encoding="utf-8", newline="\n") as fh:
        for h in header_common:
            fh.write(h + "\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(tgt_samples) + "\n")
        for s in range(0, n_snps, 3):
            pos = (s + 1) * 25_000
            gts: list[str] = []
            for ha, hb in tgt_haps:
                if rng.random() < 0.05:
                    gts.append("./.")
                else:
                    a, b = sorted((ha[s], hb[s]))
                    gts.append(f"{a}/{b}")
            fh.write(f"1\t{pos}\ttgt_{s+1}\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(gts) + "\n")
    paths["imp_target_vcf"] = imp_tgt_vcf

    # 4. HARD dirty target VCF: `chr1` naming (vs `1` in ref), monomorphic `ALT=.`, duplicate POS
    imp_dirty_vcf = fixtures_dir / "imp_dirty_target.vcf.gz"
    with gzip.open(imp_dirty_vcf, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write("##contig=<ID=chr1,length=50000000>\n")
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(tgt_samples) + "\n")
        for s in range(0, n_snps, 3):
            pos = (s + 1) * 25_000
            if s == 6:
                gts = ["0/0" if i % 4 != 0 else "./." for i in range(n_tgt)]
                fh.write(f"chr1\t{pos}\tmono_{s+1}\tA\t.\t.\tPASS\t.\tGT\t" + "\t".join(gts) + "\n")
                continue
            gts = [f"{min(ha[s], hb[s])}/{max(ha[s], hb[s])}" for ha, hb in tgt_haps]
            fh.write(f"chr1\t{pos}\tdirt_{s+1}\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(gts) + "\n")
            if s == 15:
                dup_gts = ["./." if i % 2 == 0 else g for i, g in enumerate(gts)]
                fh.write(f"chr1\t{pos}\tdirt_{s+1}_dup\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(dup_gts) + "\n")
    paths["imp_dirty_target_vcf"] = imp_dirty_vcf

    # Genetic map for `imp`, `ibd`, `xpclr`
    gmap = fixtures_dir / "chr1.map"
    with open(gmap, "w", encoding="utf-8", newline="\n") as fh:
        for s in range(0, n_snps, 10):
            pos = (s + 1) * 25_000
            cm = pos / 1_000_000.0
            fh.write(f"1\tmap_{s+1}\t{cm:.6f}\t{pos}\n")
    paths["gmap"] = gmap
    return paths


def _write_specialized_fixtures(
    *,
    fixtures_dir: Path,
    sample_ids: list[str],
    bim_meta: list[tuple[str, str, int]],
    base_pheno_values: list[float],
) -> dict[str, Path]:
    """Generate deterministic auxiliary fixtures for all remaining CLI modules."""
    import random

    rng = random.Random(9001)
    out: dict[str, Path] = {}
    n = len(sample_ids)
    half = n // 2

    pop1 = fixtures_dir / "pop1.txt"
    pop2 = fixtures_dir / "pop2.txt"
    within = fixtures_dir / "within.tsv"
    pop1.write_text("\n".join(sample_ids[:half]) + "\n", encoding="utf-8")
    pop2.write_text("\n".join(sample_ids[half:]) + "\n", encoding="utf-8")
    within.write_text(
        "\n".join([f"{s}\tP1" for s in sample_ids[:half]] + [f"{s}\tP2" for s in sample_ids[half:]]) + "\n",
        encoding="utf-8",
    )
    out["pop1"] = pop1
    out["pop2"] = pop2
    out["within"] = within

    p1_hyb = fixtures_dir / "hybrid_p1.txt"
    p2_hyb = fixtures_dir / "hybrid_p2.txt"
    p1_hyb.write_text("\n".join(sample_ids[:6]) + "\n", encoding="utf-8")
    p2_hyb.write_text("\n".join(sample_ids[half : half + 6]) + "\n", encoding="utf-8")
    out["hybrid_p1"] = p1_hyb
    out["hybrid_p2"] = p2_hyb

    # External covariates (`-c`): headerless PLINK-style IID cov1 cov2
    cov_path = fixtures_dir / "covariates.tsv"
    with open(cov_path, "w", encoding="utf-8", newline="\n") as fh:
        for i, sid in enumerate(sample_ids):
            fh.write(f"{sid}\t{rng.gauss(0.0, 1.0):.5f}\t{1 if i < half else 2}\n")
    out["cov"] = cov_path

    gwas_multi = fixtures_dir / "gwas_multi.pheno.tsv"
    with open(gwas_multi, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("IID\ttrait1\ttrait2\n")
        for i, (sid, y) in enumerate(zip(sample_ids, base_pheno_values)):
            v1 = "NA" if i % 11 == 0 else f"{y:.6f}"
            v2 = "NA" if i % 13 == 0 else f"{(y * 0.8 + rng.gauss(0.0, 0.5) + 5.0):.6f}"
            fh.write(f"{sid}\t{v1}\t{v2}\n")
    out["gwas_multi_pheno"] = gwas_multi

    # HARD GWAS FarmCPU trailing-NA regression fixture (last 10% samples have NA)
    gwas_tail_na = fixtures_dir / "gwas_farmcpu_tail_na.pheno.tsv"
    tail_cut = max(10, int(n * 0.85))
    with open(gwas_tail_na, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("IID\ttrait_tail_na\n")
        for i, (sid, y) in enumerate(zip(sample_ids, base_pheno_values)):
            v = "NA" if i >= tail_cut else f"{y:.6f}"
            fh.write(f"{sid}\t{v}\n")
    out["gwas_tail_na_pheno"] = gwas_tail_na

    # HARD GS phenotype #1: colliding special / case / Unicode NFC vs NFD trait names
    gs_hard_traits = fixtures_dir / "gs_hard_traits.pheno.tsv"
    hard_names = ["yield_ha", "yield\\ha", "yield/ha", "Yield", "yield", "caf\u00e9", "cafe\u0301"]
    with open(gs_hard_traits, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("IID\t" + "\t".join(hard_names) + "\n")
        for i, (sid, y) in enumerate(zip(sample_ids, base_pheno_values)):
            if i % 15 == 0:
                vals = ["NA"] * len(hard_names)
            else:
                vals = [f"{(y + 50.0 * k):.6f}" for k in range(len(hard_names))]
            fh.write(f"{sid}\t" + "\t".join(vals) + "\n")
    out["gs_hard_traits_pheno"] = gs_hard_traits

    # HARD GS phenotype #2: duplicate sample ID header & duplicate trait header
    gs_dup_hdr = fixtures_dir / "gs_hard_dup_header.pheno.tsv"
    with open(gs_dup_hdr, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("IID\tIID\tT1\tT1\n")
        for i, (sid, y) in enumerate(zip(sample_ids, base_pheno_values)):
            v0 = "NA" if i % 12 == 0 else f"{(y + 1.0):.6f}"
            v1 = "NA" if i % 10 == 0 else f"{(y + 10.0):.6f}"
            v2 = "NA" if i % 14 == 0 else f"{(y + 20.0):.6f}"
            fh.write(f"{sid}\t{v0}\t{v1}\t{v2}\n")
    out["gs_dup_header_pheno"] = gs_dup_hdr

    # Synthetic GFF3 + BED for `postgwas` & `postgarfield`
    gff_path = fixtures_dir / "genes.gff3"
    bed_path = fixtures_dir / "genes.bed"
    gff_lines = ["##gff-version 3"]
    bed_lines: list[str] = []
    seen_chr: dict[str, int] = {}
    for chrom, _snp, pos in bim_meta:
        cnt = seen_chr.get(chrom, 0)
        if cnt < 10 and pos % 100_000 == 0:
            g_id = f"GENE_{chrom}_{cnt+1}"
            start = max(1, pos - 5_000)
            end = pos + 5_000
            gff_lines.append(f"{chrom}\tsim\tgene\t{start}\t{end}\t.\t+\t.\tID={g_id};Name={g_id}")
            bed_lines.append(f"{chrom}\t{start}\t{end}\t{g_id}")
            seen_chr[chrom] = cnt + 1
    gff_path.write_text("\n".join(gff_lines) + "\n", encoding="utf-8")
    bed_path.write_text("\n".join(bed_lines) + "\n", encoding="utf-8")
    out["gff"] = gff_path
    out["bed"] = bed_path

    # Synthetic FASTA files for `kmer` -> `kmerge` -> `kstats`
    alphabet = "ACGT"
    shared_core = "".join(rng.choice(alphabet) for _ in range(4000))
    fa_a = fixtures_dir / "sampleA.fa"
    fa_b = fixtures_dir / "sampleB.fa"
    seq_a = shared_core + "".join(rng.choice(alphabet) for _ in range(1500))
    seq_b = shared_core + "".join(rng.choice(alphabet) for _ in range(1500))
    fa_a.write_text(f">seqA1\n{seq_a}\n", encoding="utf-8")
    fa_b.write_text(f">seqB1\n{seq_b}\n", encoding="utf-8")
    out["fa_a"] = fa_a
    out["fa_b"] = fa_b

    # Synthetic BSA table for `postbsa`
    bsa_path = fixtures_dir / "bsa.tsv"
    with open(bsa_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("CHROM\tPOS\tREF\tALT\tBulk1.AD\tBulk1.DP\tBulk1.GQ\tBulk2.AD\tBulk2.DP\tBulk2.GQ\n")
        for chrom in ("1", "2"):
            for i in range(1, 201):
                pos = i * 50_000
                if chrom == "1" and 80 <= i <= 120:
                    ad1 = f"{rng.randint(2, 6)},{rng.randint(24, 34)}"
                    ad2 = f"{rng.randint(24, 34)},{rng.randint(2, 6)}"
                else:
                    r1, a1 = rng.randint(12, 20), rng.randint(12, 20)
                    r2, a2 = rng.randint(12, 20), rng.randint(12, 20)
                    ad1 = f"{r1},{a1}"
                    ad2 = f"{r2},{a2}"
                dp1 = sum(int(x) for x in ad1.split(","))
                dp2 = sum(int(x) for x in ad2.split(","))
                fh.write(f"{chrom}\t{pos}\tA\tG\t{ad1}\t{dp1}\t99\t{ad2}\t{dp2}\t99\n")
    out["bsa"] = bsa_path

    # Complete valid RIS file for `refcheck` offline mode (T2, VL, SP, PY, AU, TI, DO)
    ris_path = fixtures_dir / "refs.ris"
    ris_path.write_text(
        "TY  - JOUR\n"
        "AU  - Doe, Jane\n"
        "TI  - Benchmarking Genomic Selection Pipelines\n"
        "T2  - Bioinformatics\n"
        "PY  - 2025\n"
        "VL  - 41\n"
        "SP  - 100\n"
        "DO  - 10.1093/bioinformatics/btz001\n"
        "ER  - \n",
        encoding="utf-8",
    )
    out["ris"] = ris_path

    # Synthetic FVLMM-style association table for `postgarfield` (singleton + multi-locus combo rows)
    gf_assoc = fixtures_dir / "garfield_assoc.fvlmm.tsv"
    with open(gf_assoc, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("chrom\tpos\tsnp\tpwald\trow_role\n")
        prev_by_chr: dict[str, tuple[str, int]] = {}
        combo_count = 0
        for i, (chrom, snp_id, pos) in enumerate(bim_meta[:300]):
            pval = 1e-6 if (i % 25 == 0) else 0.25
            fh.write(f"{chrom}\t{pos}\t{snp_id}\t{pval:.6e}\tsingleton\n")
            if chrom in prev_by_chr and i % 40 == 5 and combo_count < 6:
                p_snp, p_pos = prev_by_chr[chrom]
                combo_id = f"{p_snp}|{snp_id}"
                fh.write(f"{chrom}\t{p_pos}\t{combo_id}\t1.000000e-08\tcombo\n")
                fh.write(f"{chrom}\t{pos}\t{combo_id}\t1.000000e-08\tcombo\n")
                combo_count += 1
            prev_by_chr[chrom] = (snp_id, pos)
    out["garfield_assoc_tsv"] = gf_assoc
    return out


def prepare_shared_fixtures(
    *,
    fixtures_dir: Path,
    sim_cmd_prefix: list[str],
    profile: str,
    threads: int,
) -> dict[str, Path]:
    """Generate all shared input fixtures once so baseline and candidate see identical inputs."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    cfg = PROFILE_SIZES[profile]
    paths: dict[str, Path] = {}

    base_prefix = fixtures_dir / "base"
    if not (fixtures_dir / "base.bed").is_file():
        print(
            f"[fixtures] Generating base genotype & phenotype via `jx sim` "
            f"(profile={profile}, nsnp={cfg['nsnp_k']}k, n={cfg['n_ind']}) ..."
        )
        m = run_measured(
            sim_cmd_prefix
            + [
                "sim",
                str(cfg["nsnp_k"]),
                str(cfg["n_ind"]),
                str(base_prefix),
                "-structure",
                "mixed",
                "-seed",
                "42",
                "-pve",
                "0.6",
            ],
            cwd=fixtures_dir,
            timeout_sec=600,
        )
        if m.exit_code != 0:
            raise RuntimeError(
                f"Failed to generate base fixture with `jx sim` (exit={m.exit_code}):\n{m.stderr_tail}"
            )

    multi_prefix = fixtures_dir / "multi"
    shutil.copy2(fixtures_dir / "base.bed", fixtures_dir / "multi.bed")
    shutil.copy2(fixtures_dir / "base.fam", fixtures_dir / "multi.fam")
    bim_meta = _rewrite_bim_multi_chrom(
        fixtures_dir / "base.bim",
        fixtures_dir / "multi.bim",
        n_chr=cfg["n_chr"],
    )
    paths["base_bfile"] = base_prefix
    paths["multi_bfile"] = multi_prefix
    paths["base_pheno_txt"] = fixtures_dir / "base.pheno.txt"
    paths["base_pheno_na"] = fixtures_dir / "base.pheno.NA.txt"

    sample_ids: list[str] = []
    base_y: list[float] = []
    with open(paths["base_pheno_txt"], "r", encoding="utf-8") as fh:
        _hdr = fh.readline()
        for line in fh:
            cols = line.strip().split()
            if len(cols) >= 2:
                sample_ids.append(cols[0])
                base_y.append(float(cols[1]))

    # Split cohortA / cohortB for `gmerge` using `jx gformat -fmt bfile`
    keep_a = fixtures_dir / "keep_a.txt"
    keep_b = fixtures_dir / "keep_b.txt"
    half = len(sample_ids) // 2
    keep_a.write_text("\n".join(sample_ids[:half]) + "\n", encoding="utf-8")
    keep_b.write_text("\n".join(sample_ids[half:]) + "\n", encoding="utf-8")
    cohort_a = fixtures_dir / "cohortA"
    cohort_b = fixtures_dir / "cohortB"
    for keep_f, out_p in ((keep_a, cohort_a), (keep_b, cohort_b)):
        if not Path(f"{out_p}.bed").is_file():
            m = run_measured(
                sim_cmd_prefix
                + [
                    "gformat",
                    "-bfile",
                    str(multi_prefix),
                    "-keep",
                    str(keep_f),
                    "-fmt",
                    "bfile",
                    "-o",
                    str(out_p),
                    "-t",
                    str(threads),
                ],
                cwd=fixtures_dir,
                timeout_sec=300,
            )
            if m.exit_code != 0:
                print(f"[warn] Could not split {out_p.name} via gformat: {m.stderr_tail[:240]}")
    paths["cohort_a"] = cohort_a
    paths["cohort_b"] = cohort_b

    # Pure-line homozygous fixture for GARFIELD (`-homo` so heterozygosity is 0)
    pureline_prefix = fixtures_dir / "pureline"
    if not (fixtures_dir / "pureline.bed").is_file():
        m_pl = run_measured(
            sim_cmd_prefix
            + [
                "sim",
                str(cfg["nsnp_k"]),
                str(cfg["n_ind"]),
                str(pureline_prefix),
                "-structure",
                "family",
                "-homo",
                "-seed",
                "303",
                "-pve",
                "0.6",
            ],
            cwd=fixtures_dir,
            timeout_sec=600,
        )
        if m_pl.exit_code != 0:
            print(f"[warn] Could not generate pureline fixture: {m_pl.stderr_tail[:240]}")
    if (fixtures_dir / "pureline.bim").is_file():
        _rewrite_bim_multi_chrom(
            fixtures_dir / "pureline.bim",
            fixtures_dir / "pureline.bim",
            n_chr=cfg["n_chr"],
        )
    paths["pureline_bfile"] = pureline_prefix
    paths["pureline_pheno_txt"] = fixtures_dir / "pureline.pheno.txt"

    paths.update(
        _write_phased_and_imputation_vcfs(
            fixtures_dir=fixtures_dir,
            n_snps=cfg["imp_snps"],
            n_ref=cfg["imp_ref"],
            n_tgt=cfg["imp_tgt"],
        )
    )
    paths.update(
        _write_specialized_fixtures(
            fixtures_dir=fixtures_dir,
            sample_ids=sample_ids,
            bim_meta=bim_meta,
            base_pheno_values=base_y,
        )
    )
    return paths


# ---------------------------------------------------------------------------
# Artifact Validators & Full CLI Test Case Suite (All 28 jx subcommands)
# ---------------------------------------------------------------------------


def _first_match(directory: Path, patterns: list[str]) -> Optional[Path]:
    for pat in patterns:
        hits = [
            p for p in sorted(directory.rglob(pat))
            if p.is_file() and not p.name.startswith("._")
        ]
        if hits:
            return hits[0]
    return None


def _validate_jhibd_archive(out_dir: Path, _metrics: RunMetrics) -> list[str]:
    errs: list[str] = []
    jhibd = _first_match(out_dir, ["*.jhibd"])
    if jhibd is None:
        return ["Missing .jhibd archive"]
    data = jhibd.read_bytes()
    if len(data) < 16 or not data.startswith(b"JHIBD"):
        errs.append(f"Invalid JHIBD header in {jhibd.name} (bytes={len(data)})")
    return errs


def _validate_jhibd05_archive(out_dir: Path, _metrics: RunMetrics) -> list[str]:
    errs: list[str] = []
    jhibd = _first_match(out_dir, ["*.jhibd"])
    if jhibd is None:
        return ["Missing .jhibd archive"]
    data = jhibd.read_bytes()
    if len(data) < 16 or not data.startswith(b"JHIBD05\x00"):
        errs.append(f"Expected JHIBD05\\x00 magic in {jhibd.name}, got {data[:8]!r}")
    return errs


def _validate_subset_rerun_outputs(out_dir: Path, _metrics: RunMetrics) -> list[str]:
    errs: list[str] = []
    mdir = out_dir / "hard.gs.model"
    if not mdir.is_dir():
        return ["Missing hard.gs.model directory"]
    jxmodels = [p for p in sorted(mdir.glob("*.BLUP.jxmodel")) if not p.name.startswith("._")]
    if len(jxmodels) != 7:
        errs.append(f"Expected 7 distinct .BLUP.jxmodel archives after subset rerun, got {len(jxmodels)}")
    return errs


def verify_case_outputs(spec: CaseSpec, out_dir: Path, metrics: RunMetrics) -> list[str]:
    """Verify mandatory artifacts, stdout length, and custom invariants."""
    errors: list[str] = []
    if metrics.exit_code != 0:
        return errors
    if spec.min_stdout_chars > 0 and len(metrics.stdout_tail.strip()) < spec.min_stdout_chars:
        errors.append(
            f"stdout too short ({len(metrics.stdout_tail.strip())} < {spec.min_stdout_chars} chars)"
        )
    for pat in spec.expected_globs:
        hits = [
            p for p in sorted(out_dir.rglob(pat))
            if p.is_file() and not p.name.startswith("._") and p.stat().st_size > 0
        ]
        if not hits:
            errors.append(f"Missing non-empty expected output matching `{pat}`")
    if spec.custom_validator is not None:
        try:
            errors.extend(spec.custom_validator(out_dir, metrics))
        except Exception as exc:
            errors.append(f"Custom validator error: {exc}")
    return errors


def build_test_cases(profile: str) -> list[CaseSpec]:
    cfg = PROFILE_SIZES[profile]
    sim_k = max(1, cfg["nsnp_k"] // 2)
    sim_n = max(80, cfg["n_ind"] // 2)

    cases: list[CaseSpec] = [
        # --- Top-level CLI ---
        CaseSpec(
            case_id="cli_version",
            module="cli",
            difficulty="standard",
            description="Top-level `jx -v` version banner",
            build_args=lambda out, root, fx, t: ["-v"],
            min_stdout_chars=10,
        ),
        CaseSpec(
            case_id="cli_device_json",
            module="device",
            difficulty="standard",
            description="Compute device probe `jx -device -json`",
            build_args=lambda out, root, fx, t: ["-device", "-json"],
            min_stdout_chars=5,
        ),
        # --- Simulation (`sim`, `simulation`) ---
        CaseSpec(
            case_id="sim_mixed",
            module="sim",
            difficulty="standard",
            description=f"Simulate {sim_k}k SNPs x {sim_n} samples (mixed structure)",
            build_args=lambda out, root, fx, t: [
                "sim", str(sim_k), str(sim_n), str(out / "sim_out"),
                "-structure", "mixed", "-seed", "101", "-pve", "0.5",
            ],
            expected_globs=["sim_out.bed", "sim_out.bim", "sim_out.fam", "sim_out.pheno.txt"],
        ),
        CaseSpec(
            case_id="sim_hard_homo_family",
            module="sim",
            difficulty="hard",
            description=f"Simulate {sim_k}k SNPs x {sim_n} pure homozygous family structure",
            build_args=lambda out, root, fx, t: [
                "sim", str(sim_k), str(sim_n), str(out / "sim_homo"),
                "-structure", "family", "-homo", "-seed", "202", "-pve", "0.7",
            ],
            expected_globs=["sim_homo.bed", "sim_homo.bim", "sim_homo.fam", "sim_homo.family.tsv"],
        ),
        CaseSpec(
            case_id="simulation_pheno",
            module="simulation",
            difficulty="standard",
            description="Simulate oligogenic + background phenotype from existing PLINK",
            build_args=lambda out, root, fx, t: [
                "simulation", "-bfile", str(fx["multi_bfile"]),
                "-causal", "5", "-cs-pve", "0.25", "-bg-pve", "0.35",
                "--seed", "42", "-o", str(out / "simpheno"),
            ],
            expected_globs=["*simpheno*"],
            stochastic=True,
            atol=1e-3,
            rtol=1e-2,
        ),
        # --- Format / Merge / Stats / Hybrid ---
        CaseSpec(
            case_id="gformat_bed2vcf",
            module="gformat",
            difficulty="standard",
            description="Convert PLINK BED to VCF via `jx gformat`",
            build_args=lambda out, root, fx, t: [
                "gformat", "-bfile", str(fx["multi_bfile"]),
                "-fmt", "vcf", "-o", str(out / "conv"), "-t", str(t),
            ],
            expected_globs=["conv.vcf*"],
        ),
        CaseSpec(
            case_id="gformat_hard_qc",
            module="gformat",
            difficulty="hard",
            description="Strict QC filtering (-maf -geno -het -biallelic-only -fmt bfile)",
            build_args=lambda out, root, fx, t: [
                "gformat", "-bfile", str(fx["multi_bfile"]),
                "-maf", "0.05", "-geno", "0.05", "-het", "0.6", "-biallelic-only",
                "-fmt", "bfile", "-o", str(out / "qc"), "-t", str(t),
            ],
            expected_globs=["qc.bed", "qc.bim", "qc.fam"],
        ),
        CaseSpec(
            case_id="gmerge_cohorts",
            module="gmerge",
            difficulty="standard",
            description="Merge two split PLINK cohorts via `jx gmerge`",
            build_args=lambda out, root, fx, t: (
                [
                    "gmerge", "-bfile", str(fx["cohort_a"]), str(fx["cohort_b"]),
                    "-fmt", "plink", "-o", str(out / "merged"), "-t", str(t),
                ]
                if Path(f"{fx['cohort_a']}.bed").is_file() and Path(f"{fx['cohort_b']}.bed").is_file()
                else None
            ),
            expected_globs=["merged.bed", "merged.bim", "merged.fam"],
        ),
        CaseSpec(
            case_id="gstats_basic",
            module="gstats",
            difficulty="standard",
            description="Allele frequency, missingness & heterozygosity via `jx gstats`",
            build_args=lambda out, root, fx, t: [
                "gstats", "-bfile", str(fx["multi_bfile"]),
                "-freq", "-miss", "-het", "-o", str(out / "stats"), "--threads", str(t),
            ],
            expected_globs=["stats*"],
        ),
        CaseSpec(
            case_id="hybrid_f1",
            module="hybrid",
            difficulty="standard",
            description="Generate F1 hybrid genotypes from two parent lists via `jx hybrid`",
            build_args=lambda out, root, fx, t: [
                "hybrid", "-bfile", str(fx["multi_bfile"]),
                "-p1", str(fx["hybrid_p1"]), "-p2", str(fx["hybrid_p2"]),
                "-fmt", "vcf", "-o", str(out / "hyb"),
            ],
            expected_globs=["hyb*.vcf*"],
        ),
        # --- GRM / PCA / REML ---
        CaseSpec(
            case_id="grm_dense",
            module="grm",
            difficulty="standard",
            description="Compute dense VanRaden GRM via `jx grm`",
            build_args=lambda out, root, fx, t: [
                "grm", "-bfile", str(fx["multi_bfile"]),
                "-o", str(out / "panel"), "-t", str(t),
            ],
            expected_globs=["*.npy"],
        ),
        CaseSpec(
            case_id="grm_sparse",
            module="grm",
            difficulty="standard",
            description="Compute sparse GRM via `jx grm -sparse 0.05`",
            build_args=lambda out, root, fx, t: [
                "grm", "-bfile", str(fx["multi_bfile"]),
                "-sparse", "0.05", "-o", str(out / "sp"), "-t", str(t),
            ],
            expected_globs=["sp*"],
        ),
        CaseSpec(
            case_id="pca_bfile",
            module="pca",
            difficulty="standard",
            description="Top-5 PCA from PLINK via `jx pca`",
            build_args=lambda out, root, fx, t: [
                "pca", "-bfile", str(fx["multi_bfile"]),
                "-dim", "5", "-o", str(out / "pca"), "-t", str(t),
            ],
            expected_globs=["*eigenvec*", "*eigenval*"],
            atol=1e-3,
            rtol=1e-2,
        ),
        CaseSpec(
            case_id="reml_grm",
            module="reml",
            difficulty="standard",
            description="Narrow-sense heritability estimation via `jx reml`",
            depends_on=["grm_dense"],
            build_args=lambda out, root, fx, t: (
                [
                    "reml", "-p", str(fx["base_pheno_txt"]), "-n", "0",
                    "-k", str(grm_f), "-o", str(out / "reml"),
                ]
                if (grm_f := _first_match(root / "grm_dense", ["*.grm.npy", "*.npy"])) is not None
                else None
            ),
            expected_globs=["*reml*"],
            atol=1e-3,
            rtol=1e-2,
        ),
        # --- GWAS & Post-GWAS ---
        CaseSpec(
            case_id="gwas_lm",
            module="gwas",
            difficulty="standard",
            description="Linear model GWAS (`jx gwas -lm`)",
            build_args=lambda out, root, fx, t: [
                "gwas", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["base_pheno_txt"]), "-lm",
                "-o", str(out / "lm"), "-t", str(t),
            ],
            expected_globs=["*.lm.tsv"],
        ),
        CaseSpec(
            case_id="gwas_lmm",
            module="gwas",
            difficulty="standard",
            description="Linear mixed model GWAS (`jx gwas -lmm`)",
            build_args=lambda out, root, fx, t: [
                "gwas", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["base_pheno_txt"]), "-lmm",
                "-o", str(out / "lmm"), "-t", str(t),
            ],
            expected_globs=["*.lmm.tsv"],
        ),
        CaseSpec(
            case_id="gwas_fvlmm",
            module="gwas",
            difficulty="standard",
            description="Fast vector LMM GWAS (`jx gwas -fvlmm`)",
            build_args=lambda out, root, fx, t: [
                "gwas", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["base_pheno_txt"]), "-fvlmm",
                "-o", str(out / "fvlmm"), "-t", str(t),
            ],
            expected_globs=["*.fvlmm.tsv"],
        ),
        CaseSpec(
            case_id="gwas_hard_cov_na",
            module="gwas",
            difficulty="hard",
            description="Multi-trait GWAS with external covariates (`-c`) and missing phenotypes",
            build_args=lambda out, root, fx, t: [
                "gwas", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["gwas_multi_pheno"]), "-c", str(fx["cov"]),
                "-lmm", "-o", str(out / "gwas_hard"), "-t", str(t),
            ],
            expected_globs=["*.lmm.tsv"],
        ),
        CaseSpec(
            case_id="gwas_hard_farmcpu_tail_na",
            module="gwas",
            difficulty="hard",
            description="FarmCPU GWAS with trailing-NA phenotype block (P0 regression)",
            build_args=lambda out, root, fx, t: [
                "gwas", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["gwas_tail_na_pheno"]), "-farmcpu",
                "-o", str(out / "farmcpu_tail"), "-t", str(t),
            ],
            expected_globs=["*.farmcpu.tsv"],
        ),
        CaseSpec(
            case_id="postgwas_manh_qq",
            module="postgwas",
            difficulty="standard",
            description="Post-GWAS Manhattan & QQ plots (`jx postgwas`)",
            depends_on=["gwas_lmm"],
            build_args=lambda out, root, fx, t: (
                [
                    "postgwas", "-gwasfile", str(gw_f),
                    "-gff", str(fx["gff"]), "-manh", "-qq",
                    "-o", str(out / "postgwas"),
                ]
                if (gw_f := _first_match(root / "gwas_lmm", ["*.lmm.tsv", "*.tsv"])) is not None
                else None
            ),
            expected_globs=["*.png"],
        ),
        # --- GS & Post-GS (including hard edge cases) ---
        CaseSpec(
            case_id="gs_blup_cv_save",
            module="gs",
            difficulty="standard",
            description="GS BLUP with 3-fold CV & model save (`jx gs -BLUP -cv 3 -save-model`)",
            build_args=lambda out, root, fx, t: [
                "gs", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["base_pheno_na"]),
                "-BLUP", "-cv", "3", "-save-model",
                "-o", str(out / "gs_blup"), "-t", str(t),
            ],
            expected_globs=["*.gebv.tsv", "*.jxmodel", "summary.json"],
        ),
        CaseSpec(
            case_id="gs_blup_model_reload",
            module="gs",
            difficulty="standard",
            description="Reload saved BLUP `.jxmodel` directory for prediction (`jx gs -model`)",
            depends_on=["gs_blup_cv_save"],
            build_args=lambda out, root, fx, t: (
                [
                    "gs", "-bfile", str(fx["multi_bfile"]),
                    "-p", str(fx["base_pheno_na"]),
                    "-model", str(mdir),
                    "-o", str(out / "gs_blup_reload"), "-t", str(t),
                ]
                if (mdir := root / "gs_blup_cv_save" / "gs_blup.gs.model").is_dir()
                else None
            ),
            expected_globs=["*.gebv.tsv", "summary.json"],
        ),
        CaseSpec(
            case_id="gs_bayesa",
            module="gs",
            difficulty="standard",
            description="GS Bayesian BayesA 2-chain seeded (`jx gs -BayesA -chains 2 -seed 42`)",
            build_args=lambda out, root, fx, t: [
                "gs", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["base_pheno_na"]),
                "-BayesA", "-chains", "2", "-seed", "42",
                "-o", str(out / "gs_bayesa"), "-t", str(max(4, t)),
            ],
            expected_globs=["*.gebv.tsv", "summary.json"],
            stochastic=True,
            atol=5e-2,
            rtol=5e-2,
        ),
        CaseSpec(
            case_id="gs_gbdt",
            module="gs",
            difficulty="standard",
            description="GS Histogram GBDT (`jx gs -GBDT -seed 42`)",
            build_args=lambda out, root, fx, t: [
                "gs", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["base_pheno_na"]),
                "-GBDT", "-seed", "42", "-o", str(out / "gs_gbdt"), "-t", str(t),
            ],
            expected_globs=["*.gebv.tsv", "summary.json"],
            stochastic=True,
            atol=5e-2,
            rtol=5e-2,
        ),
        CaseSpec(
            case_id="gs_hard_traits_save",
            module="gs",
            difficulty="hard",
            description="GS 7 colliding/slash/case/Unicode (NFC vs NFD) traits + CV + save-model",
            build_args=lambda out, root, fx, t: [
                "gs", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["gs_hard_traits_pheno"]),
                "-BLUP", "-cv", "2", "-save-model",
                "-o", str(out / "hard"), "-t", str(t),
            ],
            expected_globs=["*.gebv.tsv", "*.jxmodel", "summary.json"],
        ),
        CaseSpec(
            case_id="gs_hard_subset_rerun",
            module="gs",
            difficulty="hard",
            description="GS same-prefix `-n 2` subset rerun (CV off) checking non-overwrite & stale fold cleanup",
            depends_on=["gs_hard_traits_save"],
            shared_out_subdir="gs_hard_traits_save",
            build_args=lambda out, root, fx, t: [
                "gs", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["gs_hard_traits_pheno"]),
                "-n", "2", "-BLUP", "-save-model",
                "-o", str(out / "hard"), "-t", str(t),
            ],
            expected_globs=["*.jxmodel", "summary.json"],
            custom_validator=_validate_subset_rerun_outputs,
        ),
        CaseSpec(
            case_id="gs_hard_model_reload",
            module="gs",
            difficulty="hard",
            description="GS directory model reload (`-p <7-traits> -model <gs.model>`)",
            depends_on=["gs_hard_subset_rerun"],
            build_args=lambda out, root, fx, t: (
                [
                    "gs", "-bfile", str(fx["multi_bfile"]),
                    "-p", str(fx["gs_hard_traits_pheno"]),
                    "-model", str(mdir),
                    "-o", str(out / "reload"), "-t", str(t),
                ]
                if (mdir := (root / "gs_hard_traits_save" / "hard.gs.model")).is_dir()
                else None
            ),
            expected_globs=["*.gebv.tsv", "summary.json"],
        ),
        CaseSpec(
            case_id="gs_hard_dup_header",
            module="gs",
            difficulty="hard",
            description="GS duplicate sample ID & trait headers (`IID\\tIID\\tT1\\tT1`)",
            build_args=lambda out, root, fx, t: [
                "gs", "-bfile", str(fx["multi_bfile"]),
                "-p", str(fx["gs_dup_header_pheno"]),
                "-BLUP", "-cv", "2",
                "-o", str(out / "dup_hdr"), "-t", str(t),
            ],
            expected_globs=["*.gebv.tsv", "summary.json"],
        ),
        CaseSpec(
            case_id="postgs_summary",
            module="postgs",
            difficulty="standard",
            description="Post-GS visualization from `summary.json` (`jx postgs`)",
            depends_on=["gs_blup_cv_save"],
            build_args=lambda out, root, fx, t: (
                [
                    "postgs", "-json", str(sj), "-o", str(out / "postgs"),
                ]
                if (sj := _first_match(root / "gs_blup_cv_save", ["summary.json"])) is not None
                else None
            ),
            expected_globs=["*postgs*"],
        ),
        # --- Epistasis (`garfield`, `postgarfield`, `ct`) ---
        CaseSpec(
            case_id="garfield_window",
            module="garfield",
            difficulty="standard",
            description="Windowed epistasis scan on pure-line genotypes (`jx garfield -w 100000 50000`)",
            build_args=lambda out, root, fx, t: (
                [
                    "garfield", "-bfile", str(fx["pureline_bfile"]),
                    "-p", str(fx["pureline_pheno_txt"]), "-w", "100000", "50000",
                    "-o", str(out / "garfield"), "-t", str(t),
                ]
                if Path(f"{fx['pureline_bfile']}.bed").is_file()
                else None
            ),
            expected_globs=["*.tsv"],
            stochastic=True,
            atol=5e-2,
            rtol=5e-2,
        ),
        CaseSpec(
            case_id="postgarfield_plot",
            module="postgarfield",
            difficulty="standard",
            description="Post-GARFIELD annotation & plot (`jx postgarfield`)",
            depends_on=["garfield_window"],
            build_args=lambda out, root, fx, t: (
                [
                    "postgarfield", "-i", str(gf), "-gff", str(fx["gff"]),
                    "-o", str(out / "postgarfield"),
                ]
                if (
                    gf := (
                        _first_match(root / "garfield_window", ["*.garfield.fvlmm.tsv", "*.fvlmm.tsv"])
                        or fx.get("garfield_assoc_tsv")
                    )
                ) is not None
                else None
            ),
            expected_globs=["*postgarfield*"],
        ),
        CaseSpec(
            case_id="ct_lm",
            module="ct",
            difficulty="standard",
            description="Cis/trans phased variant pair test (`jx ct -n 0 -lm`)",
            build_args=lambda out, root, fx, t: [
                "ct", "-vcf", str(fx["phased_vcf"]),
                "-p", str(fx["phased_pheno"]), "-n", "0", "-lm",
                "-o", str(out / "ct"), "-t", str(t),
            ],
            expected_globs=["*ct*"],
        ),
        # --- Population Analysis (`adamixture`, `fst`, `xpclr`) ---
        CaseSpec(
            case_id="adamixture_k2",
            module="adamixture",
            difficulty="standard",
            description="Population structure inference (`jx adamixture -k 2 --no-plot`)",
            build_args=lambda out, root, fx, t: [
                "adamixture", "-bfile", str(fx["multi_bfile"]),
                "-k", "2", "--no-plot", "-seed", "42",
                "-o", str(out / "admx"), "-t", str(t),
            ],
            expected_globs=["*admx*"],
            optional_dep="adamixture",
            stochastic=True,
            atol=2e-2,
            rtol=5e-2,
        ),
        CaseSpec(
            case_id="fst_window",
            module="fst",
            difficulty="standard",
            description="Windowed FST scan (`jx fst -p1 -p2 -window 100000 -step 50000`)",
            build_args=lambda out, root, fx, t: [
                "fst", "-bfile", str(fx["multi_bfile"]),
                "-p1", str(fx["pop1"]), "-p2", str(fx["pop2"]),
                "-window", "100000", "-step", "50000",
                "-o", str(out / "fst"), "-t", str(t),
            ],
            expected_globs=["*fst*"],
        ),
        CaseSpec(
            case_id="xpclr_window",
            module="xpclr",
            difficulty="standard",
            description="Windowed XP-CLR selection scan (`jx xpclr`)",
            build_args=lambda out, root, fx, t: [
                "xpclr", "-bfile", str(fx["multi_bfile"]),
                "-p1", str(fx["pop1"]), "-p2", str(fx["pop2"]),
                "-window", "100000", "-step", "50000", "-seed", "42",
                "-o", str(out / "xpclr"), "-t", str(t),
            ],
            expected_globs=["*xpclr*"],
            stochastic=True,
            atol=1e-2,
            rtol=2e-2,
        ),
        # --- Phasing, Imputation, IBD & View (`imp`, `ibd`, `postibd`, `view`) ---
        CaseSpec(
            case_id="imp_clean_ref",
            module="imp",
            difficulty="standard",
            description="Reference-panel genotype imputation (`jx imp -vcf -ref`)",
            build_args=lambda out, root, fx, t: [
                "imp", "-cpute", "-vcf", str(fx["imp_target_vcf"]),
                "-ref", str(fx["imp_ref_vcf"]),
                "-map", str(fx["gmap"]),
                "-fmt", "vcf", "-o", str(out / "imp_clean"), "-t", str(t),
            ],
            expected_globs=["imp_clean*.vcf*"],
            stochastic=True,
            atol=2e-2,
            rtol=5e-2,
        ),
        CaseSpec(
            case_id="imp_hard_dirty_vcf",
            module="imp",
            difficulty="hard",
            description="Dirty target VCF with ALT=., duplicate POS & chr1/1 mismatch (`jx imp`)",
            build_args=lambda out, root, fx, t: [
                "imp", "-cpute", "-vcf", str(fx["imp_dirty_target_vcf"]),
                "-ref", str(fx["imp_ref_vcf"]),
                "-map", str(fx["gmap"]),
                "-fmt", "vcf", "-o", str(out / "imp_dirty"), "-t", str(t),
            ],
            expected_globs=["imp_dirty*.vcf*"],
            stochastic=True,
            atol=2e-2,
            rtol=5e-2,
        ),
        CaseSpec(
            case_id="ibd_pairwise",
            module="ibd",
            difficulty="standard",
            description="PBWT pairwise IBD segmentation (`jx ibd -vcf --write-tsv`)",
            build_args=lambda out, root, fx, t: [
                "ibd", "-vcf", str(fx["phased_vcf"]),
                "-map", str(fx["gmap"]), "--min-cm", "0.5", "--write-tsv",
                "-o", str(out / "ibd_pair"), "-t", str(t),
            ],
            expected_globs=["*.jhibd"],
            custom_validator=_validate_jhibd_archive,
        ),
        CaseSpec(
            case_id="ibd_ancestry",
            module="ibd",
            difficulty="hard",
            description="PBWT multi-parent ancestry painting (`jx ibd -ref --mode ancestry`)",
            build_args=lambda out, root, fx, t: [
                "ibd", "-vcf", str(fx["ibd_tgt_vcf"]),
                "-ref", str(fx["imp_ref_vcf"]),
                "-map", str(fx["gmap"]), "--mode", "ancestry", "--min-cm", "0.2",
                "-o", str(out / "ibd_anc"), "-t", str(t),
            ],
            expected_globs=["*.jhibd"],
            custom_validator=_validate_jhibd_archive,
        ),
        CaseSpec(
            case_id="postibd_plot",
            module="postibd",
            difficulty="standard",
            description="Post-IBD ancestry diagnostics & plots (`jx postibd`)",
            depends_on=["ibd_ancestry"],
            build_args=lambda out, root, fx, t: (
                [
                    "postibd", "-i", str(ibd_f), "-o", str(out / "postibd"), "-fmt", "png",
                ]
                if (ibd_f := _first_match(root / "ibd_ancestry", ["*.jhibd"])) is not None
                else None
            ),
            expected_globs=["*postibd*"],
        ),
        CaseSpec(
            case_id="view_jxmodel",
            module="view",
            difficulty="standard",
            description="Inspect v2 `.jxmodel` container via `jx view -H`",
            depends_on=["gs_blup_cv_save"],
            build_args=lambda out, root, fx, t: (
                ["view", "-H", str(mf)]
                if (mf := _first_match(root / "gs_blup_cv_save", ["*.jxmodel"])) is not None
                else None
            ),
            min_stdout_chars=10,
        ),
        CaseSpec(
            case_id="view_jhibd",
            module="view",
            difficulty="hard",
            description="Decode `.jhibd` ancestry archive via `jx view`",
            depends_on=["ibd_ancestry"],
            build_args=lambda out, root, fx, t: (
                ["view", str(ibd_f)]
                if (ibd_f := _first_match(root / "ibd_ancestry", ["*.jhibd"])) is not None
                else None
            ),
            min_stdout_chars=40,
        ),
        CaseSpec(
            case_id="ibd_ancestry_u8",
            module="ibd",
            difficulty="hard",
            description="PBWT ancestry painting with JHIBD05 U8 soft-dosage posterior (`--fb-dosage-encoding u8`)",
            build_args=lambda out, root, fx, t: [
                "ibd", "-vcf", str(fx["ibd_tgt_vcf"]),
                "-ref", str(fx["imp_ref_vcf"]),
                "-map", str(fx["gmap"]), "--mode", "ancestry", "--min-cm", "0.2",
                "--viterbi-emit-posterior", "--fb-dosage-encoding", "u8",
                "-o", str(out / "ibd_anc_u8"), "-t", str(t),
            ],
            expected_globs=["*.jhibd"],
            custom_validator=_validate_jhibd05_archive,
        ),
        CaseSpec(
            case_id="view_jhibd_u8_posterior",
            module="view",
            difficulty="hard",
            description="Decode JHIBD05 U8 soft-dosage posterior matrix (`jx view -m posterior`)",
            depends_on=["ibd_ancestry_u8"],
            build_args=lambda out, root, fx, t: (
                ["view", "-m", "posterior", str(ibd_f)]
                if (ibd_f := _first_match(root / "ibd_ancestry_u8", ["*.jhibd"])) is not None
                else None
            ),
            expected_globs=["view_posterior.tsv"],
            min_stdout_chars=40,
            capture_stdout_file="view_posterior.tsv",
        ),
        CaseSpec(
            case_id="view_jhibd_u8_mass",
            module="view",
            difficulty="hard",
            description="Decode JHIBD05 U8 ancestry mass table (`jx view -m mass`)",
            depends_on=["ibd_ancestry_u8"],
            build_args=lambda out, root, fx, t: (
                ["view", "-m", "mass", str(ibd_f)]
                if (ibd_f := _first_match(root / "ibd_ancestry_u8", ["*.jhibd"])) is not None
                else None
            ),
            expected_globs=["view_mass.tsv"],
            min_stdout_chars=40,
            capture_stdout_file="view_mass.tsv",
        ),
        # --- K-mer (`kmer`, `kmerge`, `kstats`) ---
        CaseSpec(
            case_id="kmer_count_a",
            module="kmer",
            difficulty="standard",
            description="Native Rust k-mer counting sample A (`jx kmer -k 17`)",
            build_args=lambda out, root, fx, t: [
                "kmer", "-fa", str(fx["fa_a"]), "-k", "17", "-ci", "1",
                "-o", str(out / "sampleA"), "-t", str(t),
            ],
            expected_globs=["*.jxk"],
        ),
        CaseSpec(
            case_id="kmer_count_b",
            module="kmer",
            difficulty="standard",
            description="Native Rust k-mer counting sample B (`jx kmer -k 17`)",
            build_args=lambda out, root, fx, t: [
                "kmer", "-fa", str(fx["fa_b"]), "-k", "17", "-ci", "1",
                "-o", str(out / "sampleB"), "-t", str(t),
            ],
            expected_globs=["*.jxk"],
        ),
        CaseSpec(
            case_id="kmerge_pair",
            module="kmerge",
            difficulty="standard",
            description="Merge two `.jxk` k-mer databases into PLINK2 pfile (`jx kmerge`)",
            depends_on=["kmer_count_a", "kmer_count_b"],
            build_args=lambda out, root, fx, t: (
                [
                    "kmerge", "-db", str(fa), str(fb),
                    "-o", str(out / "kmerged"), "-t", str(t),
                ]
                if (
                    (fa := _first_match(root / "kmer_count_a", ["*.jxk"])) is not None
                    and (fb := _first_match(root / "kmer_count_b", ["*.jxk"])) is not None
                )
                else None
            ),
            expected_globs=["kmerged*"],
        ),
        CaseSpec(
            case_id="kstats_pair",
            module="kstats",
            difficulty="standard",
            description="Pairwise `.jxk` k-mer statistics (`jx kstats -pair both`)",
            depends_on=["kmer_count_a", "kmer_count_b"],
            build_args=lambda out, root, fx, t: (
                [
                    "kstats", "-db", str(fa), str(fb), "-pair", "both",
                    "-o", str(out / "kstats"), "-t", str(t),
                ]
                if (
                    (fa := _first_match(root / "kmer_count_a", ["*.jxk"])) is not None
                    and (fb := _first_match(root / "kmer_count_b", ["*.jxk"])) is not None
                )
                else None
            ),
            expected_globs=["kstats*"],
        ),
        # --- Misc (`postbsa`, `refcheck`) ---
        CaseSpec(
            case_id="postbsa_scan",
            module="postbsa",
            difficulty="standard",
            description="BSA sliding-window scan & plot (`jx postbsa`)",
            build_args=lambda out, root, fx, t: [
                "postbsa", "-file", str(fx["bsa"]),
                "-b1", "Bulk1", "-b2", "Bulk2",
                "-window", "1", "-step", "0.5", "-fmt", "png",
                "-o", str(out / "bsa"),
            ],
            expected_globs=["bsa*"],
        ),
        CaseSpec(
            case_id="refcheck_offline",
            module="refcheck",
            difficulty="standard",
            description="Offline RIS reference check (`jx refcheck -i refs.ris`)",
            build_args=lambda out, root, fx, t: [
                "refcheck", "-i", str(fx["ris"]),
            ],
            min_stdout_chars=1,
        ),
    ]
    return cases


# ---------------------------------------------------------------------------
# Deep Result Consistency Comparator (Zero Blind Spots, Crash-Safe)
# ---------------------------------------------------------------------------


_IGNORED_EXTENSIONS = {".log", ".pyc"}
_PLOT_EXTENSIONS = {".png", ".svg", ".pdf", ".jpg", ".jpeg"}
_EXACT_TEXT_EXTENSIONS = {".bim", ".fam", ".pvar", ".psam", ".map"}
_EXACT_ID_COL_NAMES = {
    "", "id", "iid", "fid", "sample", "sample_id", "sampleid", "ind",
    "snp", "snp1", "snp2", "rs", "rsid", "marker", "variant", "variant_id",
    "chr", "chr1", "chr2", "chrom", "chromosome", "pos", "pos1", "pos2", "bp",
    "start", "end", "start_bp", "end_bp", "start_pos", "end_pos",
    "bin", "bin_id", "bin_index", "hap", "haplotype", "ancestor", "parent", "target",
    "sample1", "sample2", "id1", "id2",
    "a1", "a2", "ref", "alt", "allele0", "allele1",
    "trait", "method", "model", "fold", "gene", "gene_id", "block", "window",
    "family", "role", "sire", "dam", "pop", "group",
}
_VOLATILE_JSON_KEYS = {
    "elapsed", "elapsed_sec", "elapsed_seconds", "elapsed_s", "runtime_sec", "duration_sec",
    "time_s", "time_sec", "time(s)", "wall_sec", "wall_s", "wall_seconds",
    "created_at_unix", "created_at_local", "started_at_local", "finished_at_local",
    "timestamp", "generated_at", "build_date", "version",
    "command", "argv", "log_path", "log_file", "outprefix", "output_dir",
    "gs_model_dir", "model_dir", "resource", "rayon_workers_used",
}
_VOLATILE_TABLE_COLS = {
    "elapsed", "elapsed_sec", "elapsed_seconds", "elapsed_s",
    "runtime_sec", "duration_sec", "time_s", "time_sec", "time(s)",
    "wall_sec", "wall_s", "wall_seconds",
}


def _floats_close(a: float, b: float, *, atol: float, rtol: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isnan(a) or math.isnan(b):
        return False
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def _should_ignore_file(rel: str) -> bool:
    p = Path(rel)
    name = p.name
    low = rel.lower()
    # Ignore macOS AppleDouble resource forks (`._*`), Finder metadata, Windows Thumbs.db
    if name.startswith("._") or name in {".DS_Store", "Thumbs.db"}:
        return True
    if any(low.endswith(ext) for ext in _IGNORED_EXTENSIONS):
        return True
    if "__pycache__" in p.parts:
        return True
    return False


def _try_float(val: str) -> Optional[float]:
    s = val.strip()
    if s == "" or s.upper() in {"NA", "NAN", "NULL", "."}:
        return math.nan
    try:
        return float(s)
    except ValueError:
        return None


def _pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    if dx == 0.0 or dy == 0.0:
        return 1.0 if (dx == 0.0 and dy == 0.0 and abs(mx - my) <= 1e-9) else None
    return max(-1.0, min(1.0, num / (dx * dy)))


_PVAL_COL_NAMES = {
    "p", "pval", "p_val", "p_value", "pvalue",
    "p_wald", "pwald", "p_lrt", "plrt", "p_score", "pscore",
    "padj", "p_adj", "qval", "q_val", "qvalue", "fdr",
}
_GWAS_SIG_THRESHOLDS = (5e-8, 1e-5, 0.05)
# Explicit exact-key column indices for known headerless formats (ordered longest-suffix first)
_HEADERLESS_EXACT_COLS_BY_SUFFIX: tuple[tuple[str, frozenset[int]], ...] = (
    (".q.txt", frozenset({0})),
    (".p.txt", frozenset()),
    (".eigenval", frozenset()),
    (".fam", frozenset({0, 1, 2, 3, 4, 5})),
    (".bim", frozenset({0, 1, 2, 3, 4, 5})),
    (".q", frozenset()),
    (".p", frozenset()),
)


def _is_float_literal_token(tok: str) -> bool:
    s = tok.strip()
    if not s or not any(ch in s for ch in (".", "e", "E")):
        return False
    v = _try_float(s)
    return v is not None and math.isfinite(v)


def _detect_headerless_schema(rel: str, row0_a: list[str], row0_b: list[str]) -> tuple[bool, set[int]]:
    """Return (is_headerless, exact_key_cols) using explicit per-format rules before fallback heuristics."""
    low = rel.lower()
    for suf, cols in _HEADERLESS_EXACT_COLS_BY_SUFFIX:
        if low.endswith(suf):
            return True, set(cols)
    if low.endswith(".eigenvec") and (
        any(_is_float_literal_token(tok) for tok in row0_a)
        or any(_is_float_literal_token(tok) for tok in row0_b)
    ):
        cols_ev = {0}
        if len(row0_a) > 1 and not _is_float_literal_token(row0_a[1]):
            cols_ev.add(1)
        return True, cols_ev
    if any(_is_float_literal_token(tok) for tok in row0_a) or any(_is_float_literal_token(tok) for tok in row0_b):
        cols_fb: set[int] = set()
        if row0_a and not _is_float_literal_token(row0_a[0]):
            cols_fb.add(0)
        return True, cols_fb
    return False, set()


def _compare_tabular_lines(
    lines1: list[str],
    lines2: list[str],
    rel: str,
    *,
    atol: float,
    rtol: float,
    force_exact_all: bool = False,
) -> FileDiffDetail:
    if len(lines1) != len(lines2):
        return FileDiffDetail(
            rel_path=rel,
            kind="table",
            status="TEXT_DIFF",
            note=f"Row count differs: baseline={len(lines1)}, candidate={len(lines2)}",
        )
    if len(lines1) == 0:
        return FileDiffDetail(rel_path=rel, kind="table", status="IDENTICAL")

    sep = "\t" if ("\t" in lines1[0]) else ("," if "," in lines1[0] and " " not in lines1[0] else None)
    hdr1 = lines1[0].split(sep) if sep is not None else lines1[0].split()
    hdr2 = lines2[0].split(sep) if sep is not None else lines2[0].split()
    headerless, headerless_exact_cols = _detect_headerless_schema(rel, hdr1, hdr2)

    # Determine exact-key columns (IDs, keys, coordinates), P-value columns, and volatile timing columns
    exact_cols: set[int] = set()
    volatile_cols: set[int] = set()
    pval_cols: set[int] = set()
    if headerless:
        exact_cols.update(headerless_exact_cols)
    else:
        exact_cols.add(0)
        for ci, col_name in enumerate(hdr1):
            cl = col_name.strip().lower()
            if cl in _EXACT_ID_COL_NAMES:
                exact_cols.add(ci)
            elif (
                cl in _VOLATILE_TABLE_COLS
                or cl.endswith("_sec")
                or cl.endswith("_seconds")
            ):
                volatile_cols.add(ci)
            elif cl in _PVAL_COL_NAMES:
                pval_cols.add(ci)
        if hdr1 != hdr2:
            return FileDiffDetail(
                rel_path=rel,
                kind="table",
                status="TEXT_DIFF",
                note=f"Header differs: baseline={hdr1[:6]} vs candidate={hdr2[:6]}",
            )

    max_abs = 0.0
    max_rel = 0.0
    xs: list[float] = []
    ys: list[float] = []
    text_mismatches = 0
    nan_mismatches = 0
    inf_mismatches = 0
    pval_threshold_crossings = 0
    any_numeric_exceeded = False
    first_mismatch = ""

    for r_idx, (l1, l2) in enumerate(zip(lines1, lines2)):
        if l1 == l2:
            continue
        c1 = l1.split(sep) if sep is not None else l1.split()
        c2 = l2.split(sep) if sep is not None else l2.split()
        if len(c1) != len(c2):
            return FileDiffDetail(
                rel_path=rel,
                kind="table",
                status="TEXT_DIFF",
                note=f"Column count differs at row {r_idx+1}: baseline={len(c1)}, candidate={len(c2)}",
            )
        for col_idx, (v1, v2) in enumerate(zip(c1, c2)):
            if v1 == v2:
                continue
            if not force_exact_all and r_idx > 0 and col_idx in volatile_cols:
                continue
            if force_exact_all or col_idx in exact_cols:
                text_mismatches += 1
                if not first_mismatch:
                    first_mismatch = f"row {r_idx+1} col {col_idx+1} (exact key): {v1!r} vs {v2!r}"
                continue
            f1_v = _try_float(v1)
            f2_v = _try_float(v2)
            if f1_v is not None and f2_v is not None:
                if math.isnan(f1_v) and math.isnan(f2_v):
                    continue
                if math.isnan(f1_v) != math.isnan(f2_v):
                    nan_mismatches += 1
                    if not first_mismatch:
                        first_mismatch = f"row {r_idx+1} col {col_idx+1}: {v1} vs {v2}"
                    continue
                if math.isinf(f1_v) or math.isinf(f2_v):
                    if f1_v == f2_v:
                        continue
                    inf_mismatches += 1
                    any_numeric_exceeded = True
                    if not first_mismatch:
                        first_mismatch = f"row {r_idx+1} col {col_idx+1} (inf): {v1} vs {v2}"
                    continue
                ad = abs(f1_v - f2_v)
                rd = ad / max(abs(f1_v), abs(f2_v), 1e-12)
                if ad > max_abs:
                    max_abs = ad
                if rd > max_rel:
                    max_rel = rd
                if len(xs) < 200_000:
                    xs.append(f1_v)
                    ys.append(f2_v)
                if not force_exact_all and r_idx > 0 and col_idx in pval_cols:
                    if not (0.0 <= f1_v <= 1.0 and 0.0 <= f2_v <= 1.0):
                        any_numeric_exceeded = True
                        if not first_mismatch:
                            first_mismatch = f"row {r_idx+1} col {col_idx+1} (invalid p-value): {v1} vs {v2}"
                        continue
                    lp1 = -math.log10(max(f1_v, 1e-300))
                    lp2 = -math.log10(max(f2_v, 1e-300))
                    lp_atol = max(1e-3, atol) if atol >= 1e-4 else atol
                    crossed = any(
                        (f1_v <= thr) != (f2_v <= thr) for thr in _GWAS_SIG_THRESHOLDS
                    )
                    if crossed:
                        pval_threshold_crossings += 1
                        any_numeric_exceeded = True
                        if not first_mismatch:
                            first_mismatch = (
                                f"row {r_idx+1} col {col_idx+1} (p-value threshold crossing, "
                                f"-log10p {lp1:.3f} vs {lp2:.3f}): {v1} vs {v2}"
                            )
                    elif not _floats_close(lp1, lp2, atol=lp_atol, rtol=rtol):
                        any_numeric_exceeded = True
                        if not first_mismatch:
                            first_mismatch = (
                                f"row {r_idx+1} col {col_idx+1} (-log10p {lp1:.3f} vs {lp2:.3f}): "
                                f"{v1} vs {v2}"
                            )
                    continue
                if not _floats_close(f1_v, f2_v, atol=atol, rtol=rtol):
                    any_numeric_exceeded = True
                    if not first_mismatch:
                        first_mismatch = f"row {r_idx+1} col {col_idx+1}: {v1} vs {v2}"
            else:
                text_mismatches += 1
                if not first_mismatch:
                    first_mismatch = f"row {r_idx+1} col {col_idx+1}: {v1!r} vs {v2!r}"

    r_val = _pearson(xs, ys) if xs else None
    if text_mismatches == 0 and nan_mismatches == 0 and inf_mismatches == 0 and not any_numeric_exceeded:
        return FileDiffDetail(
            rel_path=rel,
            kind="table",
            status="IDENTICAL",
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            pearson_r=r_val,
        )
    notes: list[str] = []
    if text_mismatches:
        notes.append(f"text_mismatches={text_mismatches}")
    if nan_mismatches:
        notes.append(f"nan_mismatches={nan_mismatches}")
    if inf_mismatches:
        notes.append(f"inf_mismatches={inf_mismatches}")
    if pval_threshold_crossings:
        notes.append(f"pval_threshold_crossings={pval_threshold_crossings}")
    if first_mismatch:
        notes.append(f"first={first_mismatch}")
    return FileDiffDetail(
        rel_path=rel,
        kind="table",
        status=(
            "TEXT_DIFF"
            if (text_mismatches > 0 and max_abs == 0.0 and nan_mismatches == 0 and inf_mismatches == 0)
            else "NUMERIC_DIFF"
        ),
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        pearson_r=r_val,
        note="; ".join(notes),
    )


def _compare_tabular_files(
    base_p: Path,
    cand_p: Path,
    rel: str,
    *,
    atol: float,
    rtol: float,
) -> FileDiffDetail:
    with _open_text_maybe_gz(base_p) as f1, _open_text_maybe_gz(cand_p) as f2:
        lines1 = [l.rstrip("\r\n") for l in f1 if l.strip() != ""]
        lines2 = [l.rstrip("\r\n") for l in f2 if l.strip() != ""]
    low_rel = rel.lower()
    force_exact_all = any(low_rel.endswith(ext) for ext in _EXACT_TEXT_EXTENSIONS)
    return _compare_tabular_lines(
        lines1,
        lines2,
        rel,
        atol=atol,
        rtol=rtol,
        force_exact_all=force_exact_all,
    )


def _norm_gt_unphased(gt_token: str) -> str:
    g = gt_token.split(":", 1)[0]
    if g in {"./.", ".|.", "."}:
        return "./."
    alleles = g.replace("|", "/").split("/")
    if len(alleles) == 2:
        a, b = sorted(alleles)
        return f"{a}/{b}"
    return g


def _compare_vcf_files(
    base_p: Path,
    cand_p: Path,
    rel: str,
) -> FileDiffDetail:
    with _open_text_maybe_gz(base_p) as f1, _open_text_maybe_gz(cand_p) as f2:
        recs1 = [l.rstrip("\r\n") for l in f1 if not l.startswith("##") and l.strip() != ""]
        recs2 = [l.rstrip("\r\n") for l in f2 if not l.startswith("##") and l.strip() != ""]

    if len(recs1) != len(recs2):
        return FileDiffDetail(
            rel_path=rel,
            kind="vcf",
            status="TEXT_DIFF",
            note=f"VCF record count differs: baseline={len(recs1)}, candidate={len(recs2)}",
        )
    if len(recs1) == 0:
        return FileDiffDetail(rel_path=rel, kind="vcf", status="IDENTICAL")
    if recs1[0] != recs2[0]:
        return FileDiffDetail(
            rel_path=rel,
            kind="vcf",
            status="TEXT_DIFF",
            note="VCF #CHROM sample header differs",
        )

    expected_cols = len(recs1[0].split("\t"))
    site_mismatch = 0
    col_count_mismatch = 0
    phase_mismatch = 0
    total_gt = 0
    match_gt = 0
    for l1, l2 in zip(recs1[1:], recs2[1:]):
        c1 = l1.split("\t")
        c2 = l2.split("\t")
        if len(c1) != len(c2) or len(c1) != expected_cols or len(c1) < 9:
            col_count_mismatch += 1
            continue
        if (c1[0], c1[1], c1[3], c1[4]) != (c2[0], c2[1], c2[3], c2[4]):
            site_mismatch += 1
        for g1, g2 in zip(c1[9:], c2[9:]):
            total_gt += 1
            gt1 = g1.split(":", 1)[0]
            gt2 = g2.split(":", 1)[0]
            if _norm_gt_unphased(gt1) == _norm_gt_unphased(gt2):
                match_gt += 1
            if ("|" in gt1 or "|" in gt2) and gt1 != gt2:
                phase_mismatch += 1
    conc = (match_gt / total_gt) if total_gt > 0 else 1.0
    if col_count_mismatch == 0 and site_mismatch == 0 and phase_mismatch == 0 and conc >= 0.9999:
        return FileDiffDetail(rel_path=rel, kind="vcf", status="IDENTICAL", gt_concordance=conc)
    notes: list[str] = []
    if col_count_mismatch:
        notes.append(f"col_count_mismatch={col_count_mismatch}")
    if site_mismatch:
        notes.append(f"site_mismatch={site_mismatch}")
    if phase_mismatch:
        notes.append(f"phase_mismatch={phase_mismatch}")
    notes.append(f"gt_concordance={conc:.4f} ({match_gt}/{total_gt})")
    return FileDiffDetail(
        rel_path=rel,
        kind="vcf",
        status="TEXT_DIFF" if col_count_mismatch > 0 else "NUMERIC_DIFF",
        gt_concordance=conc,
        note=", ".join(notes),
    )


def _normalize_json_paths_and_volatiles(obj: Any, root_dir: Path) -> Any:
    raw_candidates = (
        str(root_dir.resolve()).rstrip("\\/"),
        root_dir.resolve().as_posix().rstrip("/"),
        str(root_dir).rstrip("\\/"),
        root_dir.as_posix().rstrip("/"),
    )
    prefixes = sorted({p for p in raw_candidates if p}, key=len, reverse=True)

    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if (
                kl in _VOLATILE_JSON_KEYS
                or kl.endswith("_sec")
                or kl.endswith("_seconds")
                or kl.endswith("_unix")
                or kl.endswith("_local")
                or kl.endswith("_time")
            ):
                continue
            if kl == "result_files" and isinstance(v, list):
                cleaned[k] = sorted(Path(str(x)).name for x in v)
                continue
            cleaned[k] = _normalize_json_paths_and_volatiles(v, root_dir)
        return cleaned
    if isinstance(obj, list):
        return [_normalize_json_paths_and_volatiles(x, root_dir) for x in obj]
    if isinstance(obj, str):
        s = obj
        for pref in prefixes:
            if pref in s:
                s = s.replace(pref, "<RUN_ROOT>")
        s = s.replace("\\", "/")
        return s
    return obj


def _json_values_close(a: Any, b: Any, *, atol: float, rtol: float) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return _floats_close(float(a), float(b), atol=atol, rtol=rtol)
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(_json_values_close(a[k], b[k], atol=atol, rtol=rtol) for k in a.keys())
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_json_values_close(x, y, atol=atol, rtol=rtol) for x, y in zip(a, b))
    return a == b


def _compare_json_files(
    base_p: Path,
    cand_p: Path,
    rel: str,
    *,
    base_root: Path,
    cand_root: Path,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> FileDiffDetail:
    try:
        j1 = _normalize_json_paths_and_volatiles(json.loads(base_p.read_text(encoding="utf-8")), base_root)
        j2 = _normalize_json_paths_and_volatiles(json.loads(cand_p.read_text(encoding="utf-8")), cand_root)
    except Exception as exc:
        return FileDiffDetail(rel_path=rel, kind="json", status="COMPARE_ERROR", note=f"JSON parse error: {exc}")
    if _json_values_close(j1, j2, atol=atol, rtol=rtol):
        return FileDiffDetail(rel_path=rel, kind="json", status="IDENTICAL")
    keys1 = set(j1.keys()) if isinstance(j1, dict) else set()
    keys2 = set(j2.keys()) if isinstance(j2, dict) else set()
    diff_keys = sorted(
        (keys1 ^ keys2)
        | {k for k in (keys1 & keys2) if not _json_values_close(j1[k], j2[k], atol=atol, rtol=rtol)}
    )
    return FileDiffDetail(
        rel_path=rel,
        kind="json",
        status="TEXT_DIFF",
        note="JSON keys differ: " + ", ".join(diff_keys[:10]),
    )


_SUPPORTED_JXMODEL_FORMATS = frozenset({"janusx.gs.jxmodel.v2", "janusx.gs.jxmodel.v1"})
_JXMODEL_VOLATILE_PAYLOAD_KEYS = frozenset({
    "created_at_unix",
    "created_at_local",
    "started_at_local",
    "finished_at_local",
    "timestamp",
    "generated_at",
})
_PICKLE_MEMO_OPS = frozenset({"MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT"})
_PICKLE_SCALAR_OPS = frozenset({
    "BINFLOAT", "FLOAT", "INT", "BININT", "BININT1", "BININT2",
    "LONG", "LONG1", "LONG4", "NONE",
    "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
    "SHORT_BINSTRING", "BINSTRING", "STRING",
})


def _validate_pickle_stack_and_memo(raw_ops: list[tuple[Any, Any, Optional[int]]]) -> Optional[str]:
    """Statically validate pickle stack depth, MARK pairing, and memo references without executing."""
    stack: list[str] = []  # "V" (value) or "M" (MARK)
    memo: set[int] = set()
    mark_obj = pickletools.markobject
    for op, arg, pos in raw_ops:
        name = op.name
        if name == "STOP":
            if len(stack) != 1 or stack[0] != "V":
                return f"payload.pkl invalid stack at STOP (depth={len(stack)}, has_mark={'M' in stack})"
            return None
        if name == "MARK":
            stack.append("M")
            continue
        if name in ("PUT", "BINPUT", "LONG_BINPUT"):
            if not stack or stack[-1] == "M":
                return f"payload.pkl {name} at pos {pos} requires a value on stack"
            memo.add(int(arg))
            continue
        if name == "MEMOIZE":
            if not stack or stack[-1] == "M":
                return f"payload.pkl MEMOIZE at pos {pos} requires a value on stack"
            memo.add(len(memo))
            continue
        if name in ("GET", "BINGET", "LONG_BINGET"):
            key = int(arg)
            if key not in memo:
                return f"payload.pkl {name}({key}) at pos {pos} references undefined memo slot"
            stack.append("V")
            continue

        before = list(op.stack_before)
        after = list(op.stack_after)
        if mark_obj in before:
            try:
                m_idx = len(stack) - 1 - stack[::-1].index("M")
            except ValueError:
                return f"payload.pkl {name} at pos {pos} requires MARK on stack"
            need_below_mark = before.index(mark_obj)
            if m_idx < need_below_mark:
                return f"payload.pkl {name} at pos {pos} stack underflow below MARK"
            if name == "SETITEMS" and (len(stack) - 1 - m_idx) % 2 != 0:
                return f"payload.pkl SETITEMS at pos {pos} has odd number of key/value items"
            del stack[m_idx - need_below_mark :]
            for item in after:
                stack.append("M" if item is mark_obj else "V")
        else:
            need = len(before)
            if len(stack) < need:
                return f"payload.pkl {name} at pos {pos} stack underflow (need {need}, have {len(stack)})"
            if need > 0 and "M" in stack[-need:]:
                return f"payload.pkl {name} at pos {pos} popped MARK unexpectedly"
            if need > 0:
                del stack[-need:]
            for item in after:
                stack.append("M" if item is mark_obj else "V")
    return "payload.pkl missing STOP opcode"


def _parse_and_normalize_pickle_ops(data: bytes) -> tuple[Optional[list[tuple[str, Any]]], Optional[str]]:
    """Parse and statically validate the full pickle opcode stream via pickletools.genops."""
    if not data:
        return None, "payload.pkl is empty"
    try:
        raw_ops = list(pickletools.genops(data))
    except Exception as exc:
        return None, f"payload.pkl invalid pickle opcode stream: {exc}"
    if not raw_ops:
        return None, "payload.pkl contains no pickle opcodes"
    last_op, _last_arg, last_pos = raw_ops[-1]
    if last_op.name != "STOP":
        return None, f"payload.pkl does not terminate with STOP opcode (got {last_op.name})"
    if last_pos + 1 != len(data):
        return None, f"payload.pkl has trailing bytes after STOP ({len(data) - (last_pos + 1)} extra byte(s))"
    stack_err = _validate_pickle_stack_and_memo(raw_ops)
    if stack_err is not None:
        return None, stack_err

    norm: list[tuple[str, Any]] = []
    mask_next_value = False
    for op, arg, _pos in raw_ops:
        name = op.name
        if mask_next_value:
            if name in _PICKLE_MEMO_OPS:
                norm.append((name, arg))
                continue
            if name in _PICKLE_SCALAR_OPS:
                norm.append((name, "<VOLATILE>"))
                mask_next_value = False
                continue
            mask_next_value = False
        if isinstance(arg, str) and arg in _JXMODEL_VOLATILE_PAYLOAD_KEYS:
            mask_next_value = True
        norm.append((name, arg))
    return norm, None


def _inspect_jxmodel_archive(
    p: Path,
) -> tuple[Optional[dict[str, Any]], Optional[list[tuple[str, Any]]], Optional[bytes], Optional[str]]:
    """Safely inspect a .jxmodel zip container without ever calling pickle.loads."""
    if not zipfile.is_zipfile(p):
        return None, None, None, "Not a valid zip archive"
    try:
        with zipfile.ZipFile(p, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return None, None, None, f"Corrupt zip member: {bad}"
            names = set(zf.namelist())
            if "manifest.json" not in names:
                return None, None, None, "Missing manifest.json"
            try:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            except Exception as exc:
                return None, None, None, f"Invalid manifest.json: {exc}"
            if not isinstance(manifest, dict):
                return None, None, None, "manifest.json root is not a JSON object"
            fmt = str(manifest.get("format") or "").strip()
            if fmt not in _SUPPORTED_JXMODEL_FORMATS:
                return None, None, None, f"Unsupported jxmodel format: {fmt!r}"
            if "payload.pkl" not in names:
                return None, None, None, "Missing payload.pkl"
            payload_bytes = zf.read("payload.pkl")

            # Verify manifest entry SHA-256 checksums if present
            entries = manifest.get("entries")
            if isinstance(entries, dict):
                for member_name, meta in entries.items():
                    if not isinstance(meta, dict):
                        continue
                    expected_sha = meta.get("sha256")
                    if expected_sha:
                        if member_name not in names:
                            return None, None, None, f"Manifest entry missing from archive: {member_name}"
                        actual_sha = hashlib.sha256(zf.read(member_name)).hexdigest()
                        if actual_sha.lower() != str(expected_sha).lower():
                            return None, None, None, f"SHA-256 mismatch for {member_name}"
            elif isinstance(entries, list):
                for meta in entries:
                    if not isinstance(meta, dict):
                        continue
                    member_name = meta.get("name") or meta.get("path")
                    expected_sha = meta.get("sha256")
                    if member_name and expected_sha:
                        if member_name not in names:
                            return None, None, None, f"Manifest entry missing from archive: {member_name}"
                        actual_sha = hashlib.sha256(zf.read(member_name)).hexdigest()
                        if actual_sha.lower() != str(expected_sha).lower():
                            return None, None, None, f"SHA-256 mismatch for {member_name}"

            norm_ops, pkl_err = _parse_and_normalize_pickle_ops(payload_bytes)
            if pkl_err is not None or norm_ops is None:
                return None, None, None, pkl_err or "Invalid payload.pkl"

            markers_bytes = zf.read("markers.tsv") if "markers.tsv" in names else None
            return manifest, norm_ops, markers_bytes, None
    except Exception as exc:
        return None, None, None, f"Failed to read .jxmodel archive: {exc}"


def _compare_jxmodel_archives(
    base_p: Path,
    cand_p: Path,
    rel: str,
    *,
    atol: float,
    rtol: float,
) -> FileDiffDetail:
    m1, ops1, mk1, err1 = _inspect_jxmodel_archive(base_p)
    m2, ops2, mk2, err2 = _inspect_jxmodel_archive(cand_p)
    if err1 is not None or err2 is not None or m1 is None or m2 is None or ops1 is None or ops2 is None:
        notes: list[str] = []
        if err1:
            notes.append(f"baseline: {err1}")
        if err2:
            notes.append(f"candidate: {err2}")
        return FileDiffDetail(
            rel_path=rel,
            kind="jxmodel",
            status="COMPARE_ERROR",
            note="; ".join(notes) or "Corrupt .jxmodel archive",
        )

    keys = ("format", "method", "trait", "model_state_kind", "n_markers")
    diffs = [f"{k}: {m1.get(k)!r} vs {m2.get(k)!r}" for k in keys if m1.get(k) != m2.get(k)]
    if diffs:
        return FileDiffDetail(rel_path=rel, kind="jxmodel", status="TEXT_DIFF", note="; ".join(diffs))

    if (mk1 is None) != (mk2 is None):
        return FileDiffDetail(
            rel_path=rel,
            kind="jxmodel",
            status="TEXT_DIFF",
            note="markers.tsv presence differs between baseline and candidate",
        )
    if mk1 is not None and mk2 is not None:
        lines1 = [l.rstrip("\r\n") for l in mk1.decode("utf-8", errors="replace").splitlines() if l.strip() != ""]
        lines2 = [l.rstrip("\r\n") for l in mk2.decode("utf-8", errors="replace").splitlines() if l.strip() != ""]
        mk_diff = _compare_tabular_lines(lines1, lines2, f"{rel}::markers.tsv", atol=atol, rtol=rtol)
        if mk_diff.status != "IDENTICAL":
            return FileDiffDetail(
                rel_path=rel,
                kind="jxmodel",
                status=mk_diff.status,
                max_abs_diff=mk_diff.max_abs_diff,
                max_rel_diff=mk_diff.max_rel_diff,
                pearson_r=mk_diff.pearson_r,
                note=f"markers.tsv: {mk_diff.note}",
            )

    if len(ops1) != len(ops2):
        return FileDiffDetail(
            rel_path=rel,
            kind="jxmodel",
            status="BINARY_DIFF",
            note=f"payload.pkl opcode count differs: baseline={len(ops1)}, candidate={len(ops2)}",
        )

    max_abs = 0.0
    max_rel = 0.0
    for idx, ((op1, a1), (op2, a2)) in enumerate(zip(ops1, ops2)):
        if op1 != op2:
            return FileDiffDetail(
                rel_path=rel,
                kind="jxmodel",
                status="BINARY_DIFF",
                note=f"payload.pkl opcode[{idx}] differs: {op1} vs {op2}",
            )
        if a1 == a2:
            continue
        if isinstance(a1, float) and isinstance(a2, float):
            if not _floats_close(a1, a2, atol=atol, rtol=rtol):
                ad = abs(a1 - a2) if (math.isfinite(a1) and math.isfinite(a2)) else math.inf
                rd = ad / max(abs(a1), abs(a2), 1e-12) if math.isfinite(ad) else math.inf
                return FileDiffDetail(
                    rel_path=rel,
                    kind="jxmodel",
                    status="NUMERIC_DIFF",
                    max_abs_diff=ad if math.isfinite(ad) else None,
                    max_rel_diff=rd if math.isfinite(rd) else None,
                    note=f"payload.pkl float arg[{idx}] differs: {a1!r} vs {a2!r}",
                )
            if math.isfinite(a1) and math.isfinite(a2):
                ad = abs(a1 - a2)
                rd = ad / max(abs(a1), abs(a2), 1e-12)
                max_abs = max(max_abs, ad)
                max_rel = max(max_rel, rd)
            continue
        return FileDiffDetail(
            rel_path=rel,
            kind="jxmodel",
            status="BINARY_DIFF",
            note=f"payload.pkl arg[{idx}] ({op1}) differs",
        )

    return FileDiffDetail(
        rel_path=rel,
        kind="jxmodel",
        status="IDENTICAL",
        max_abs_diff=max_abs if max_abs > 0.0 else None,
        max_rel_diff=max_rel if max_rel > 0.0 else None,
    )


_NPY_INT_KINDS = frozenset({"i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "b1"})


def _read_npy_pure_python(
    path: Path,
) -> tuple[Optional[tuple[int, ...]], Optional[str], Optional[list[Any]], Optional[str]]:
    """Read a numeric .npy file in pure Python in logical C-order (preserving exact ints)."""
    data = path.read_bytes()
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        return None, None, None, "Invalid NPY magic header"
    major, minor = data[6], data[7]
    if major == 1:
        hlen = struct.unpack("<H", data[8:10])[0]
        hstart = 10
    elif major in (2, 3):
        if len(data) < 12:
            return None, None, None, "Truncated NPY v2/v3 header"
        hlen = struct.unpack("<I", data[8:12])[0]
        hstart = 12
    else:
        return None, None, None, f"Unsupported NPY version {major}.{minor}"
    hend = hstart + hlen
    if hend > len(data):
        return None, None, None, "Truncated NPY header payload"
    try:
        hdr = ast.literal_eval(data[hstart:hend].decode("latin1").strip())
    except Exception as exc:
        return None, None, None, f"Failed to parse NPY header: {exc}"
    if not isinstance(hdr, dict) or "descr" not in hdr or "shape" not in hdr:
        return None, None, None, "Malformed NPY header dict"
    descr = str(hdr["descr"])
    fortran_order = bool(hdr.get("fortran_order", False))
    shape = tuple(int(x) for x in hdr["shape"])
    n_elem = 1
    for dim in shape:
        n_elem *= dim
    endian = "<" if descr[0] in ("<", "|", "=") else (">" if descr[0] == ">" else "<")
    kind_code = descr[1:]
    fmt_map = {
        "f4": ("f", 4), "f8": ("d", 8),
        "i1": ("b", 1), "i2": ("h", 2), "i4": ("i", 4), "i8": ("q", 8),
        "u1": ("B", 1), "u2": ("H", 2), "u4": ("I", 4), "u8": ("Q", 8),
        "b1": ("?", 1),
    }
    if kind_code not in fmt_map:
        return shape, descr, None, f"Unsupported NPY dtype {descr!r}"
    sc, itemsize = fmt_map[kind_code]
    body = data[hend:]
    expected_bytes = n_elem * itemsize
    if len(body) != expected_bytes:
        return shape, descr, None, f"NPY payload size mismatch ({len(body)} != {expected_bytes})"
    raw_vals = struct.unpack(f"{endian}{n_elem}{sc}", body)
    if fortran_order and len(shape) > 1 and n_elem > 0:
        if len(shape) == 2:
            d0, d1 = shape
            vals: list[Any] = [raw_vals[r + c * d0] for r in range(d0) for c in range(d1)]
        else:
            f_strides = [1] * len(shape)
            for ax in range(1, len(shape)):
                f_strides[ax] = f_strides[ax - 1] * shape[ax - 1]
            vals = [
                raw_vals[sum(idx_i * st for idx_i, st in zip(midx, f_strides))]
                for midx in itertools.product(*(range(d) for d in shape))
            ]
    else:
        vals = list(raw_vals)
    return shape, descr, vals, None


def _compare_npy_files(
    base_p: Path,
    cand_p: Path,
    rel: str,
    *,
    atol: float,
    rtol: float,
) -> FileDiffDetail:
    s1, d1, v1, e1 = _read_npy_pure_python(base_p)
    s2, d2, v2, e2 = _read_npy_pure_python(cand_p)
    if e1 or e2 or v1 is None or v2 is None or d1 is None or d2 is None:
        return FileDiffDetail(
            rel_path=rel,
            kind="npy",
            status="COMPARE_ERROR",
            note="; ".join(x for x in (f"base: {e1}" if e1 else "", f"cand: {e2}" if e2 else "") if x),
        )
    if s1 != s2 or d1 != d2:
        return FileDiffDetail(
            rel_path=rel,
            kind="npy",
            status="TEXT_DIFF",
            note=f"NPY shape/dtype differs: base=({s1}, {d1}) vs cand=({s2}, {d2})",
        )
    is_int_dtype = d1[1:] in _NPY_INT_KINDS
    if is_int_dtype:
        int_mismatches = 0
        max_int_diff = 0
        first_mismatch = ""
        for idx, (a, b) in enumerate(zip(v1, v2)):
            if a != b:
                int_mismatches += 1
                diff = abs(int(a) - int(b))
                if diff > max_int_diff:
                    max_int_diff = diff
                if not first_mismatch:
                    first_mismatch = f"idx {idx} (exact {d1}): {a} vs {b}"
        if int_mismatches == 0:
            return FileDiffDetail(rel_path=rel, kind="npy", status="IDENTICAL", max_abs_diff=0.0, max_rel_diff=0.0)
        return FileDiffDetail(
            rel_path=rel,
            kind="npy",
            status="NUMERIC_DIFF",
            max_abs_diff=float(max_int_diff),
            note=f"exact_int_mismatches={int_mismatches}, first={first_mismatch}",
        )

    max_abs = 0.0
    max_rel = 0.0
    nan_mismatches = 0
    inf_mismatches = 0
    any_exceeded = False
    first_mismatch = ""
    xs: list[float] = []
    ys: list[float] = []
    for idx, (a, b) in enumerate(zip(v1, v2)):
        if math.isnan(a) and math.isnan(b):
            continue
        if math.isnan(a) != math.isnan(b):
            nan_mismatches += 1
            any_exceeded = True
            if not first_mismatch:
                first_mismatch = f"idx {idx}: {a} vs {b}"
            continue
        if math.isinf(a) or math.isinf(b):
            if a == b:
                continue
            inf_mismatches += 1
            any_exceeded = True
            if not first_mismatch:
                first_mismatch = f"idx {idx} (inf): {a} vs {b}"
            continue
        ad = abs(a - b)
        rd = ad / max(abs(a), abs(b), 1e-12)
        if ad > max_abs:
            max_abs = ad
        if rd > max_rel:
            max_rel = rd
        if len(xs) < 200_000:
            xs.append(a)
            ys.append(b)
        if not _floats_close(a, b, atol=atol, rtol=rtol):
            any_exceeded = True
            if not first_mismatch:
                first_mismatch = f"idx {idx}: {a:.6g} vs {b:.6g}"

    r_val = _pearson(xs, ys) if xs else None
    if not any_exceeded:
        return FileDiffDetail(
            rel_path=rel,
            kind="npy",
            status="IDENTICAL",
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            pearson_r=r_val,
        )
    notes: list[str] = []
    if nan_mismatches:
        notes.append(f"nan_mismatches={nan_mismatches}")
    if inf_mismatches:
        notes.append(f"inf_mismatches={inf_mismatches}")
    if first_mismatch:
        notes.append(f"first={first_mismatch}")
    return FileDiffDetail(
        rel_path=rel,
        kind="npy",
        status="NUMERIC_DIFF",
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        pearson_r=r_val,
        note="; ".join(notes),
    )


def compare_output_directories(
    base_dir: Path,
    cand_dir: Path,
    *,
    base_root: Path,
    cand_root: Path,
    atol: float,
    rtol: float,
) -> tuple[list[str], list[str], list[FileDiffDetail]]:
    def _collect(root: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        if not root.is_dir():
            return out
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if not _should_ignore_file(rel):
                    out[rel] = p
        return out

    f_base = _collect(base_dir)
    f_cand = _collect(cand_dir)
    only_base = sorted(set(f_base.keys()) - set(f_cand.keys()))
    only_cand = sorted(set(f_cand.keys()) - set(f_base.keys()))
    common = sorted(set(f_base.keys()) & set(f_cand.keys()))

    diffs: list[FileDiffDetail] = []
    for rel in common:
        bp, cp = f_base[rel], f_cand[rel]
        low = rel.lower()
        try:
            if any(low.endswith(ext) for ext in _PLOT_EXTENSIONS):
                ok = bp.stat().st_size > 0 and cp.stat().st_size > 0
                diffs.append(
                    FileDiffDetail(
                        rel_path=rel,
                        kind="plot",
                        status="IDENTICAL" if ok else "BINARY_DIFF",
                        note=f"plot bytes: base={bp.stat().st_size}, cand={cp.stat().st_size}",
                    )
                )
            elif low.endswith(".json"):
                diffs.append(
                    _compare_json_files(
                        bp,
                        cp,
                        rel,
                        base_root=base_root,
                        cand_root=cand_root,
                        atol=atol,
                        rtol=rtol,
                    )
                )
            elif low.endswith(".vcf") or low.endswith(".vcf.gz"):
                diffs.append(_compare_vcf_files(bp, cp, rel))
            elif low.endswith(".jxmodel"):
                diffs.append(_compare_jxmodel_archives(bp, cp, rel, atol=atol, rtol=rtol))
            elif low.endswith(".npy"):
                diffs.append(_compare_npy_files(bp, cp, rel, atol=atol, rtol=rtol))
            elif any(
                low.endswith(ext)
                for ext in (
                    ".tsv", ".txt", ".csv", ".bim", ".fam", ".eigenvec", ".eigenval",
                    ".frq", ".imiss", ".lmiss", ".het", ".assoc", ".fst", ".xpclr",
                    ".tsv.gz", ".txt.gz", ".pvar", ".psam", ".map",
                )
            ):
                diffs.append(_compare_tabular_files(bp, cp, rel, atol=atol, rtol=rtol))
            else:
                same = bp.read_bytes() == cp.read_bytes()
                diffs.append(
                    FileDiffDetail(
                        rel_path=rel,
                        kind="binary",
                        status="IDENTICAL" if same else "BINARY_DIFF",
                        note="" if same else f"bytes: base={bp.stat().st_size}, cand={cp.stat().st_size}",
                    )
                )
        except Exception as exc:
            diffs.append(
                FileDiffDetail(
                    rel_path=rel,
                    kind="error",
                    status="COMPARE_ERROR",
                    note=f"Comparator exception: {exc}",
                )
            )
    return only_base, only_cand, diffs


# ---------------------------------------------------------------------------
# Classification, Release Readiness Assessment & Report Rendering
# ---------------------------------------------------------------------------


def _probe_optional_dep(dep_name: str, cmd_prefix: list[str]) -> bool:
    """Independently probe whether an optional external executable is installed
    using the exact same PATH environment passed to subprocesses.
    """
    dep = dep_name.strip().lower()
    env = _build_subproc_env(cmd_prefix)
    if dep == "adamixture":
        env_bin = env.get("JANUSX_ADMIXTURE_BIN", "").strip()
        if env_bin and Path(env_bin).is_file() and os.access(env_bin, os.X_OK):
            return True

    search_path = env.get("PATH", "")
    exe_names = [dep_name, f"{dep_name}.exe"] if os.name == "nt" else [dep_name]
    for name in exe_names:
        if shutil.which(name, path=search_path) is not None:
            return True
    return False


def _matches_expected_diff_rule(
    rule: Any,
    *,
    only_base: list[str],
    only_cand: list[str],
    non_ident: list[FileDiffDetail],
) -> Optional[str]:
    """Validate that EVERY diff is explicitly covered by a scoped exemption rule.

    COMPARE_ERROR is NEVER exemptible. Blanket string rules are rejected.
    """
    if not isinstance(rule, dict):
        return None
    if any(d.status == "COMPARE_ERROR" for d in non_ident):
        return None

    allow_base = [str(p) for p in (rule.get("allow_only_in_baseline") or [])]
    allow_cand = [str(p) for p in (rule.get("allow_only_in_candidate") or [])]
    allow_files_raw = rule.get("allow_file_diffs") or {}
    if not isinstance(allow_files_raw, dict):
        return None

    for rel in only_base:
        if not any(fnmatch.fnmatch(rel, pat) for pat in allow_base):
            return None
    for rel in only_cand:
        if not any(fnmatch.fnmatch(rel, pat) for pat in allow_cand):
            return None

    for d in non_ident:
        covered = False
        for pat, statuses in allow_files_raw.items():
            if not fnmatch.fnmatch(d.rel_path, str(pat)):
                continue
            allowed_set = (
                {str(s).upper() for s in statuses}
                if isinstance(statuses, list)
                else {str(statuses).upper()}
            )
            allowed_set.discard("COMPARE_ERROR")
            if d.status.upper() in allowed_set:
                covered = True
                break
        if not covered:
            return None

    reason = str(rule.get("reason") or "").strip()
    return reason or "scoped expected diff"


def _classify_case(
    spec: CaseSpec,
    base_m: RunMetrics,
    cand_m: RunMetrics,
    only_base: list[str],
    only_cand: list[str],
    file_diffs: list[FileDiffDetail],
    cand_assert_errors: list[str],
    expected_diff_rule: Any,
    *,
    base_cmd: Optional[list[str]] = None,
    cand_cmd: Optional[list[str]] = None,
) -> tuple[str, str]:
    if spec.optional_dep and base_m.exit_code != 0 and cand_m.exit_code != 0:
        base_has = _probe_optional_dep(spec.optional_dep, base_cmd or [])
        cand_has = _probe_optional_dep(spec.optional_dep, cand_cmd or [])
        if not base_has and not cand_has:
            return (
                "SKIPPED_OPT_DEP",
                f"Optional external dependency `{spec.optional_dep}` not installed in either environment.",
            )

    if base_m.exit_code != 0 and cand_m.exit_code == 0:
        if cand_assert_errors:
            return (
                "ASSERTION_FAILED",
                "Candidate exited 0 but failed mandatory output assertions: " + "; ".join(cand_assert_errors),
            )
        return (
            "IMPROVED_FIX",
            "Baseline failed while candidate succeeded with verified outputs (likely a bug fix or new feature).",
        )
    if base_m.exit_code == 0 and cand_m.exit_code != 0:
        return (
            "REGRESSION",
            "Candidate failed where baseline succeeded! Inspect candidate stderr immediately.",
        )
    if base_m.exit_code != 0 and cand_m.exit_code != 0:
        return (
            "BOTH_FAILED",
            f"Both exited non-zero (base={base_m.exit_code}, cand={cand_m.exit_code}).",
        )

    # Both exited 0: enforce mandatory output assertions before any IDENTICAL judgment.
    if cand_assert_errors:
        return (
            "ASSERTION_FAILED",
            "Mandatory output assertion failed: " + "; ".join(cand_assert_errors),
        )

    compare_errors = [d for d in file_diffs if d.status == "COMPARE_ERROR"]
    if compare_errors:
        summary = "; ".join(f"{d.rel_path}: {d.note}" for d in compare_errors[:4])
        return "COMPARE_ERROR", f"Comparator error (blocking): {summary}"

    non_ident = [d for d in file_diffs if d.status != "IDENTICAL"]
    if not non_ident and not only_base and not only_cand:
        return "IDENTICAL", ""

    matched_reason = _matches_expected_diff_rule(
        expected_diff_rule,
        only_base=only_base,
        only_cand=only_cand,
        non_ident=non_ident,
    )
    if matched_reason:
        return "EXPECTED_DIFF", f"Registered expected diff: {matched_reason}"

    if non_ident:
        hint = (
            "Stochastic/MCMC/heuristic method; check correlation & drift."
            if spec.stochastic
            else "Deterministic output changed; verify whether caused by an intentional fix."
        )
        return "DIFF_NUMERIC", hint

    hint = "Output file set changed"
    if only_cand and not only_base:
        hint = f"Candidate emits {len(only_cand)} additional file(s) (e.g. new CV fold tables or outputs)."
    return "DIFF_FILES", hint


def compute_release_verdict(results: list[CaseComparison]) -> tuple[str, list[str], list[str]]:
    """Compute overall release readiness assessment for the comprehensive report."""
    blockers: list[str] = []
    reviews: list[str] = []

    if len(results) == 0:
        return "BLOCKED", ["No test cases were selected or executed."], []

    for r in results:
        if r.status in {"REGRESSION", "ASSERTION_FAILED", "COMPARE_ERROR", "BOTH_FAILED", "SKIPPED"}:
            blockers.append(f"`{r.case_id}` ({r.status}): {r.triage_hint}")
        elif r.status in {"DIFF_NUMERIC", "DIFF_FILES", "IMPROVED_FIX"}:
            reviews.append(f"`{r.case_id}` ({r.status}): {r.triage_hint}")

    if blockers:
        return "BLOCKED", blockers, reviews
    if reviews:
        return "REVIEW_REQUIRED", blockers, reviews
    return "PASS", blockers, reviews


def render_markdown_report(
    *,
    baseline_label: str,
    candidate_label: str,
    baseline_ver: str,
    candidate_ver: str,
    profile: str,
    threads: int,
    repeats: int,
    results: list[CaseComparison],
) -> str:
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1

    verdict, blockers, reviews = compute_release_verdict(results)
    speedups = [r.speedup for r in results if r.speedup is not None and r.speedup > 0]
    rss_ratios = [r.rss_ratio for r in results if r.rss_ratio is not None and r.rss_ratio > 0]
    med_speedup = statistics.median(speedups) if speedups else float("nan")
    med_rss = statistics.median(rss_ratios) if rss_ratios else float("nan")

    lines: list[str] = [
        "# JanusX Pre-Release Comparison Report",
        "",
        f"- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Platform**: {platform.system()} {platform.release()} ({platform.machine()}), Python {platform.python_version()}",
        f"- **Profile**: `{profile}` | **Threads**: `{threads}` | **Repeats**: `{repeats}` | **psutil**: `{psutil is not None}`",
        f"- **Baseline**: `{baseline_label}` — {baseline_ver}",
        f"- **Candidate**: `{candidate_label}` — {candidate_ver}",
        "",
        f"## Release Readiness Assessment: **{verdict}**",
        "",
    ]
    if verdict == "PASS":
        lines.append("- All mandatory cases executed, passed artifact assertions, and matched baseline (or registered expected diffs).")
    else:
        if blockers:
            lines.append(f"- **Blocking Issues ({len(blockers)})**:")
            for b in blockers:
                lines.append(f"  - {b}")
        if reviews:
            lines.append(f"- **Items Requiring Manual Review ({len(reviews)})** (verify whether caused by intentional fixes):")
            for rv in reviews:
                lines.append(f"  - {rv}")

    lines.extend(
        [
            "",
            "## Summary",
            "",
            "| Total | IDENTICAL | EXPECTED_DIFF | IMPROVED_FIX | DIFF_FILES | DIFF_NUMERIC | ASSERTION_FAILED | COMPARE_ERROR | REGRESSION | BOTH_FAILED | SKIPPED_OPT_DEP | SKIPPED | Median Speedup | Median RSS Ratio |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| {len(results)} | {counts.get('IDENTICAL', 0)} | {counts.get('EXPECTED_DIFF', 0)} | "
            f"{counts.get('IMPROVED_FIX', 0)} | {counts.get('DIFF_FILES', 0)} | {counts.get('DIFF_NUMERIC', 0)} | "
            f"{counts.get('ASSERTION_FAILED', 0)} | {counts.get('COMPARE_ERROR', 0)} | {counts.get('REGRESSION', 0)} | {counts.get('BOTH_FAILED', 0)} | "
            f"{counts.get('SKIPPED_OPT_DEP', 0)} | {counts.get('SKIPPED', 0)} | "
            f"{med_speedup:.2f}x | {med_rss:.2f}x |",
            "",
            "> **Legend**: `Speedup = Baseline Time / Candidate Time` (`>1.00x` = faster). "
            "`RSS Ratio = Candidate Peak RSS / Baseline Peak RSS` (`<1.00x` = lower memory).",
            "",
            "## All Cases",
            "",
            "| Case | Module | Diff | Status | Base (s) | Cand (s) | Speedup | Base RSS (MiB) | Cand RSS (MiB) | RSS Ratio | Notes |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for r in results:
        bt = f"{r.baseline.wall_sec:.2f}" if r.baseline else "-"
        ct = f"{r.candidate.wall_sec:.2f}" if r.candidate else "-"
        sp = f"{r.speedup:.2f}x" if r.speedup is not None else "-"
        br = f"{r.baseline.peak_rss_mb:.1f}" if r.baseline else "-"
        cr = f"{r.candidate.peak_rss_mb:.1f}" if r.candidate else "-"
        rr = f"{r.rss_ratio:.2f}x" if r.rss_ratio is not None else "-"
        note = r.triage_hint.replace("|", "/")
        lines.append(
            f"| `{r.case_id}` | `{r.module}` | {r.difficulty} | **{r.status}** | {bt} | {ct} | {sp} | {br} | {cr} | {rr} | {note} |"
        )

    non_ident = [r for r in results if r.status != "IDENTICAL"]
    if non_ident:
        lines.extend(["", "## Detailed Triage (Non-Identical Cases)", ""])
        for r in non_ident:
            lines.append(f"### `{r.case_id}` (`{r.module}` — **{r.status}**)")
            lines.append(f"- **Description**: {r.description}")
            if r.triage_hint:
                lines.append(f"- **Triage Hint**: {r.triage_hint}")
            if r.assertion_errors:
                lines.append(f"- **Assertion Errors**: {'; '.join(r.assertion_errors)}")
            if r.baseline:
                lines.append(
                    f"- **Baseline**: exit=`{r.baseline.exit_code}`, time=`{r.baseline.wall_sec:.3f}s`, "
                    f"peak_rss=`{r.baseline.peak_rss_mb:.1f} MiB`"
                )
            if r.candidate:
                lines.append(
                    f"- **Candidate**: exit=`{r.candidate.exit_code}`, time=`{r.candidate.wall_sec:.3f}s`, "
                    f"peak_rss=`{r.candidate.peak_rss_mb:.1f} MiB`"
                )
            if r.only_in_baseline:
                lines.append(f"- **Only in Baseline ({len(r.only_in_baseline)})**: `{', '.join(r.only_in_baseline[:8])}`")
            if r.only_in_candidate:
                lines.append(f"- **Only in Candidate ({len(r.only_in_candidate)})**: `{', '.join(r.only_in_candidate[:8])}`")
            changed = [d for d in r.file_diffs if d.status != "IDENTICAL"]
            if changed:
                lines.append("- **Changed Files**:")
                for d in changed[:12]:
                    parts = [f"`{d.rel_path}` ({d.status})"]
                    if d.max_abs_diff is not None:
                        parts.append(f"max_abs={d.max_abs_diff:.3e}")
                    if d.max_rel_diff is not None:
                        parts.append(f"max_rel={d.max_rel_diff:.3e}")
                    if d.pearson_r is not None:
                        parts.append(f"r={d.pearson_r:.5f}")
                    if d.gt_concordance is not None:
                        parts.append(f"GT_conc={d.gt_concordance:.4f}")
                    if d.note:
                        parts.append(d.note)
                    lines.append("  - " + ", ".join(parts))
            if r.baseline and r.baseline.exit_code != 0 and r.baseline.stderr_tail:
                lines.append("- **Baseline stderr (tail)**:")
                lines.append("```text\n" + r.baseline.stderr_tail + "\n```")
            if r.candidate and r.candidate.exit_code != 0 and r.candidate.stderr_tail:
                lines.append("- **Candidate stderr (tail)**:")
                lines.append("```text\n" + r.candidate.stderr_tail + "\n```")
            lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cross-platform pre-release comparison suite for JanusX CLI (main vs public latest)."
    )
    p.add_argument(
        "--candidate",
        type=str,
        default="jx",
        help="Command prefix for candidate build (e.g. 'jx', '/path/to/main/bin/jx').",
    )
    p.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Command prefix for baseline release (e.g. '/path/to/pub/bin/jx').",
    )
    p.add_argument(
        "--install-public-latest",
        action="store_true",
        help="Auto-create an isolated venv under <out-dir>/_baseline_venv and install public PyPI janusx as baseline.",
    )
    p.add_argument(
        "--public-version",
        type=str,
        default="latest",
        help="PyPI version to install when --install-public-latest is set (default: latest).",
    )
    p.add_argument(
        "--profile",
        type=str,
        choices=["quick", "standard", "stress"],
        default="standard",
        help="Dataset size profile (default: standard).",
    )
    p.add_argument(
        "--modules",
        type=str,
        default=None,
        help="Comma-separated list of modules to run (e.g. 'gwas,gs,imp,sim'). Default: all 28 modules.",
    )
    p.add_argument("--only-hard", action="store_true", help="Run only challenging edge-case tests (plus dependencies).")
    p.add_argument("--skip-hard", action="store_true", help="Skip challenging edge-case tests.")
    p.add_argument("--threads", type=int, default=4, help="Thread count passed to both versions (default: 4).")
    p.add_argument("--repeats", type=int, default=1, help="Repeats per case for median timing (default: 1).")
    p.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Override numeric absolute tolerance for all cases (default: per-case tolerance).",
    )
    p.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="Override numeric relative tolerance for all cases (default: per-case tolerance).",
    )
    p.add_argument(
        "--expected-diffs",
        type=str,
        default=None,
        help=(
            "Optional JSON file mapping case_id -> scoped exemption object "
            "{reason, allow_only_in_baseline, allow_only_in_candidate, allow_file_diffs}."
        ),
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="release_compare_out",
        help="Working directory for simulated fixtures, outputs, and reports.",
    )
    p.add_argument(
        "--strict-exit",
        action="store_true",
        help="Return non-zero exit code if Release Readiness Assessment is not PASS (default: always 0 after report generation).",
    )
    p.add_argument(
        "--list-cases",
        action="store_true",
        help="Print all registered CLI test cases and exit.",
    )
    return p.parse_args(argv)


def _select_cases(
    all_cases: list[CaseSpec],
    *,
    modules_csv: Optional[str],
    only_hard: bool,
    skip_hard: bool,
) -> list[CaseSpec]:
    by_id = {c.case_id: c for c in all_cases}
    wanted: set[str] = set()
    mod_filter = (
        {m.strip().lower() for m in modules_csv.split(",") if m.strip()}
        if modules_csv
        else None
    )
    for c in all_cases:
        if mod_filter is not None and c.module.lower() not in mod_filter:
            continue
        if only_hard and c.difficulty != "hard":
            continue
        if skip_hard and c.difficulty == "hard":
            continue
        wanted.add(c.case_id)

    changed = True
    while changed:
        changed = False
        for cid in list(wanted):
            for dep in by_id[cid].depends_on:
                if dep not in wanted:
                    wanted.add(dep)
                    changed = True

    return [c for c in all_cases if c.case_id in wanted]


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    all_cases = build_test_cases(args.profile)
    selected = _select_cases(
        all_cases,
        modules_csv=args.modules,
        only_hard=bool(args.only_hard),
        skip_hard=bool(args.skip_hard),
    )

    if args.list_cases:
        print(f"Registered cases ({len(selected)}/{len(all_cases)}):")
        for c in selected:
            opt = f" [opt:{c.optional_dep}]" if c.optional_dep else ""
            print(f"  {c.case_id:28s} [{c.module:12s}] ({c.difficulty:8s}){opt} {c.description}")
        return 0

    expected_diffs: dict[str, str] = {}
    if args.expected_diffs:
        expected_diffs = json.loads(Path(args.expected_diffs).read_text(encoding="utf-8"))

    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cand_cmd = parse_cmd_prefix(args.candidate)
    if args.baseline:
        base_cmd = parse_cmd_prefix(args.baseline)
        base_label = args.baseline
    elif args.install_public_latest:
        base_cmd = bootstrap_public_baseline(out_root, public_version=args.public_version)
        base_label = f"PyPI janusx ({args.public_version})"
    else:
        raise SystemExit(
            "Error: provide --baseline <cmd> or pass --install-public-latest to auto-install public janusx."
        )

    base_ver = query_version_string(base_cmd, out_root)
    cand_ver = query_version_string(cand_cmd, out_root)
    print(f"[info] Baseline : {base_label} -> {base_ver}")
    print(f"[info] Candidate: {args.candidate} -> {cand_ver}")

    fixtures = prepare_shared_fixtures(
        fixtures_dir=out_root / "fixtures",
        sim_cmd_prefix=cand_cmd,
        profile=args.profile,
        threads=max(1, int(args.threads)),
    )

    # Always clean runs_baseline / runs_candidate so stale outputs from prior runs never leak.
    base_runs_root = out_root / "runs_baseline"
    cand_runs_root = out_root / "runs_candidate"
    _reset_dir(base_runs_root)
    _reset_dir(cand_runs_root)

    results: list[CaseComparison] = []
    for idx, spec in enumerate(selected, start=1):
        is_shared = spec.shared_out_subdir is not None
        subdir_name = spec.shared_out_subdir or spec.case_id
        base_out = base_runs_root / subdir_name
        cand_out = cand_runs_root / subdir_name
        if not is_shared:
            _reset_dir(base_out)
            _reset_dir(cand_out)
        else:
            base_out.mkdir(parents=True, exist_ok=True)
            cand_out.mkdir(parents=True, exist_ok=True)

        base_cli_args = spec.build_args(base_out, base_runs_root, fixtures, max(1, int(args.threads)))
        cand_cli_args = spec.build_args(cand_out, cand_runs_root, fixtures, max(1, int(args.threads)))

        if base_cli_args is None and cand_cli_args is None:
            print(f"[{idx:02d}/{len(selected):02d}] {spec.case_id:28s} SKIPPED (upstream missing)")
            results.append(
                CaseComparison(
                    case_id=spec.case_id,
                    module=spec.module,
                    difficulty=spec.difficulty,
                    stochastic=spec.stochastic,
                    description=spec.description,
                    status="SKIPPED",
                    triage_hint="Required upstream output not available.",
                )
            )
            continue

        effective_repeats = 1 if is_shared else max(1, int(args.repeats))
        clean_each = not is_shared

        base_stdout_file = (base_out / spec.capture_stdout_file) if spec.capture_stdout_file else None
        cand_stdout_file = (cand_out / spec.capture_stdout_file) if spec.capture_stdout_file else None

        if base_cli_args is None and cand_cli_args is not None:
            cand_m = run_measured_repeats(
                cand_cmd + cand_cli_args,
                cwd=cand_out,
                repeats=effective_repeats,
                timeout_sec=spec.timeout_sec,
                clean_before_each=clean_each,
                stdout_file=cand_stdout_file,
            )
            cand_errs = verify_case_outputs(spec, cand_out, cand_m)
            if cand_m.exit_code != 0:
                status = "BOTH_FAILED"
            elif cand_errs:
                status = "ASSERTION_FAILED"
            else:
                status = "IMPROVED_FIX"
            print(f"[{idx:02d}/{len(selected):02d}] {spec.case_id:28s} {status} (baseline upstream missing)")
            results.append(
                CaseComparison(
                    case_id=spec.case_id,
                    module=spec.module,
                    difficulty=spec.difficulty,
                    stochastic=spec.stochastic,
                    description=spec.description,
                    status=status,
                    candidate=cand_m,
                    assertion_errors=cand_errs,
                    triage_hint="Baseline upstream failed/missing; candidate ran independently.",
                )
            )
            continue

        if cand_cli_args is None and base_cli_args is not None:
            base_m = run_measured_repeats(
                base_cmd + base_cli_args,
                cwd=base_out,
                repeats=effective_repeats,
                timeout_sec=spec.timeout_sec,
                clean_before_each=clean_each,
                stdout_file=base_stdout_file,
            )
            print(f"[{idx:02d}/{len(selected):02d}] {spec.case_id:28s} REGRESSION (candidate upstream missing)")
            results.append(
                CaseComparison(
                    case_id=spec.case_id,
                    module=spec.module,
                    difficulty=spec.difficulty,
                    stochastic=spec.stochastic,
                    description=spec.description,
                    status="REGRESSION",
                    baseline=base_m,
                    triage_hint="Candidate upstream failed/missing while baseline succeeded.",
                )
            )
            continue

        assert base_cli_args is not None and cand_cli_args is not None
        base_m = run_measured_repeats(
            base_cmd + base_cli_args,
            cwd=base_out,
            repeats=effective_repeats,
            timeout_sec=spec.timeout_sec,
            clean_before_each=clean_each,
            stdout_file=base_stdout_file,
        )
        cand_m = run_measured_repeats(
            cand_cmd + cand_cli_args,
            cwd=cand_out,
            repeats=effective_repeats,
            timeout_sec=spec.timeout_sec,
            clean_before_each=clean_each,
            stdout_file=cand_stdout_file,
        )

        cand_assert_errors = verify_case_outputs(spec, cand_out, cand_m)
        atol = float(args.atol) if args.atol is not None else float(spec.atol)
        rtol = float(args.rtol) if args.rtol is not None else float(spec.rtol)
        only_base, only_cand, file_diffs = compare_output_directories(
            base_out,
            cand_out,
            base_root=base_runs_root,
            cand_root=cand_runs_root,
            atol=atol,
            rtol=rtol,
        )
        status, hint = _classify_case(
            spec,
            base_m,
            cand_m,
            only_base,
            only_cand,
            file_diffs,
            cand_assert_errors,
            expected_diffs.get(spec.case_id),
            base_cmd=base_cmd,
            cand_cmd=cand_cmd,
        )
        speedup = (base_m.wall_sec / cand_m.wall_sec) if (base_m.wall_sec > 0 and cand_m.wall_sec > 0) else None
        rss_ratio = (
            (cand_m.peak_rss_mb / base_m.peak_rss_mb)
            if (base_m.peak_rss_mb > 0 and cand_m.peak_rss_mb > 0)
            else None
        )

        sp_txt = f"{speedup:.2f}x" if speedup is not None else "-"
        rr_txt = f"{rss_ratio:.2f}x" if rss_ratio is not None else "-"
        print(
            f"[{idx:02d}/{len(selected):02d}] {spec.case_id:28s} {status:16s} "
            f"time={base_m.wall_sec:6.2f}s->{cand_m.wall_sec:6.2f}s ({sp_txt}) "
            f"rss={base_m.peak_rss_mb:6.1f}->{cand_m.peak_rss_mb:6.1f}MiB ({rr_txt})"
        )
        results.append(
            CaseComparison(
                case_id=spec.case_id,
                module=spec.module,
                difficulty=spec.difficulty,
                stochastic=spec.stochastic,
                description=spec.description,
                status=status,
                baseline=base_m,
                candidate=cand_m,
                speedup=speedup,
                rss_ratio=rss_ratio,
                only_in_baseline=only_base,
                only_in_candidate=only_cand,
                file_diffs=file_diffs,
                assertion_errors=cand_assert_errors,
                triage_hint=hint,
            )
        )

    verdict, blockers, reviews = compute_release_verdict(results)
    report_md = render_markdown_report(
        baseline_label=base_label,
        candidate_label=args.candidate,
        baseline_ver=base_ver,
        candidate_ver=cand_ver,
        profile=args.profile,
        threads=max(1, int(args.threads)),
        repeats=max(1, int(args.repeats)),
        results=results,
    )
    md_path = out_root / "report.md"
    json_path = out_root / "report.json"
    md_path.write_text(report_md, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(),
                "platform": platform.platform(),
                "verdict": verdict,
                "blockers": blockers,
                "reviews": reviews,
                "baseline": {"label": base_label, "version": base_ver},
                "candidate": {"label": args.candidate, "version": cand_ver},
                "profile": args.profile,
                "threads": max(1, int(args.threads)),
                "repeats": max(1, int(args.repeats)),
                "cases": [asdict(r) for r in results],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\n[done] Release Readiness Assessment: {verdict}")
    print(f"  - Markdown report: {md_path}")
    print(f"  - JSON report    : {json_path}")
    if args.strict_exit and verdict != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
