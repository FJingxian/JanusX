#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Inspect available CPU/GPU/NPU compute devices in an nvidia-smi-style table."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from janusx.script._common.interrupt import readonly_cli

from janusx.script._common.cli_args import (
    _DEVICE_DISABLE_TOKENS,
    _GARFIELD_GPU_DISABLE_TOKENS,
    _TRUTHY_ENV_TOKENS,
    collect_device_env_overrides,
)


def _janusx_version() -> str:
    try:
        return version("janusx")
    except PackageNotFoundError:
        return "2.0.2"


def _host_total_memory_bytes() -> int:
    try:
        if sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return int(parts[1]) * 1024
        elif sys.platform == "darwin":
            import subprocess

            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out.isdigit():
                return int(out)
        elif os.name == "nt":
            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatusEx()
            stat.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return int(stat.ullTotalPhys)
    except Exception:
        pass
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if isinstance(page_size, int) and isinstance(phys_pages, int) and page_size > 0 and phys_pages > 0:
            return int(page_size * phys_pages)
    except Exception:
        pass
    return 0


def _host_available_memory_bytes() -> int | None:
    try:
        from ._common import sysinfo as _sysinfo

        vm = _sysinfo.virtual_memory()
        if vm.total > 0 and vm.available > 0 and vm.available < vm.total:
            return int(vm.available)
    except Exception:
        pass
    try:
        if sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return int(parts[1]) * 1024
        elif sys.platform == "darwin":
            import re
            import subprocess

            page_out = subprocess.check_output(
                ["sysctl", "-n", "hw.pagesize"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            vm_out = subprocess.check_output(
                ["vm_stat"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            page_size = int(page_out) if page_out.isdigit() else 16384
            pages = {}
            for line in vm_out.splitlines():
                m = re.match(r"^([^:]+):\s+(\d+)\.", line.strip())
                if m:
                    pages[m.group(1).strip()] = int(m.group(2))
            # Mach's free-page count already includes speculative pages.
            avail_pages = pages.get("Pages free", 0) + pages.get("Pages inactive", 0)
            if avail_pages > 0:
                return int(avail_pages * page_size)
        elif os.name == "nt":
            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatusEx()
            stat.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return int(stat.ullAvailPhys)
    except Exception:
        pass
    return None


def _fmt_mib(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "N/A"
    mib = int(round(num_bytes / (1024.0 * 1024.0)))
    return f"{mib}MiB"


def _query_devices() -> dict[str, Any]:
    blas_backend = "unknown"
    devices: list[dict[str, Any]] = []
    probe_note = ""

    try:
        from janusx import janusx as _jx_core  # type: ignore[attr-defined]

        if hasattr(_jx_core, "rust_sgemm_backend"):
            try:
                blas_backend = str(_jx_core.rust_sgemm_backend())
            except Exception:
                pass
        if hasattr(_jx_core, "bed2bit_gpu_list_devices"):
            raw_list = _jx_core.bed2bit_gpu_list_devices()
            for dev_id, backend, local_idx, name, free_b, total_b in raw_list:
                total_i = int(total_b) or None
                free_i = int(free_b) if total_i is not None else None
                used_i = max(0, total_i - free_i) if total_i is not None and free_i is not None else None
                devices.append(
                    {
                        "id": str(dev_id),
                        "backend": str(backend),
                        "local_index": int(local_idx),
                        "name": str(name),
                        "used_bytes": used_i,
                        "free_bytes": free_i,
                        "total_bytes": total_i,
                        "status": "OK",
                        **({"memory_scope": "metal_working_set_process_est"} if backend == "metal" else {}),
                    }
                )
        elif hasattr(_jx_core, "bed2bit_gpu_backend_info"):
            info = str(_jx_core.bed2bit_gpu_backend_info())
            if ":" in info and not info.startswith("cpu"):
                backend, name = info.split(":", 1)
                devices.append(
                    {
                        "id": "gpu0",
                        "backend": backend.strip(),
                        "local_index": 0,
                        "name": name.strip(),
                        "used_bytes": None,
                        "free_bytes": None,
                        "total_bytes": None,
                        **({"memory_scope": "metal_working_set_process_est"} if backend.strip() == "metal" else {}),
                        "status": "OK",
                    }
                )
            else:
                probe_note = info
    except Exception as exc:
        probe_note = f"native extension unavailable ({exc})"

    cpu_threads = int(os.cpu_count() or 1)
    host_total = _host_total_memory_bytes() or None
    host_avail = _host_available_memory_bytes()
    host_used = max(0, host_total - host_avail) if host_total is not None and host_avail is not None else None

    return {
        "version": _janusx_version(),
        "os": f"{platform.system()} {platform.machine()}",
        "blas": blas_backend,
        "cpu": {
            "id": "cpu",
            "backend": "cpu",
            "name": f"Host CPU ({cpu_threads} threads)",
            "threads": cpu_threads,
            "used_bytes": host_used,
            "free_bytes": host_avail,
            "total_bytes": host_total,
            "status": "OK",
        },
        "devices": devices,
        "note": probe_note,
        "env_overrides": collect_device_env_overrides(),
    }


def _truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    return text[: width - 3] + "..."


def _format_nvidia_smi_table(payload: dict[str, Any], *, width: int | None = None) -> str:
    c_id = 6
    c_name = 32
    c_backend = 8
    c_mem = 23
    c_free = 10
    c_state = 6

    col1_w = c_id + 1 + c_name  # " gpu0   Apple M1 Pro..."
    col2_w = c_backend + 1 + c_mem
    col3_w = c_free + 1 + c_state
    # Total inner width between outer '|' chars:
    # " " + col1 + " | " + col2 + " | " + col3 + " "
    inner_w = (1 + col1_w + 1) + 1 + (1 + col2_w + 1) + 1 + (1 + col3_w + 1)

    border_top = "+" + "-" * inner_w + "+"
    border_mid = (
        "|"
        + "-" * (col1_w + 2)
        + "+"
        + "-" * (col2_w + 2)
        + "+"
        + "-" * (col3_w + 2)
        + "|"
    )
    border_hdr = (
        "|"
        + "=" * (col1_w + 2)
        + "+"
        + "=" * (col2_w + 2)
        + "+"
        + "=" * (col3_w + 2)
        + "|"
    )
    border_bot = (
        "+"
        + "-" * (col1_w + 2)
        + "+"
        + "-" * (col2_w + 2)
        + "+"
        + "-" * (col3_w + 2)
        + "+"
    )

    left_hdr = f"JanusX {payload['version']}   Device Query"
    right_hdr = f"{payload['os']}   BLAS: {payload['blas']}"
    pad = max(2, inner_w - 2 - len(left_hdr) - len(right_hdr))
    header_line = f"| {left_hdr}{' ' * pad}{right_hdr} |"
    if len(header_line) > inner_w + 2:
        header_line = f"| {_truncate(left_hdr + '  ' + right_hdr, inner_w - 2):<{inner_w - 2}} |"

    def _row(dev_id: str, name: str, backend: str, mem_usage: str, free_s: str, state: str) -> str:
        p1 = f"{_truncate(dev_id, c_id):<{c_id}} {_truncate(name, c_name):<{c_name}}"
        p2 = f"{_truncate(backend, c_backend):<{c_backend}} {_truncate(mem_usage, c_mem):>{c_mem}}"
        p3 = f"{_truncate(free_s, c_free):>{c_free}} {_truncate(state, c_state):>{c_state}}"
        return f"| {p1} | {p2} | {p3} |"

    lines = [
        border_top,
        header_line,
        border_mid,
        _row("ID", "Name", "Backend", "Memory-Usage", "Free", "State"),
        border_hdr,
    ]

    devices = payload["devices"]
    if devices:
        for dev in devices:
            mem_usage = f"{_fmt_mib(dev['used_bytes'])} / {_fmt_mib(dev['total_bytes'])}"
            free_s = _fmt_mib(dev["free_bytes"])
            lines.append(_row(dev["id"], dev["name"], dev["backend"], mem_usage, free_s, dev["status"]))
    else:
        lines.append(_row("--", "No GPU/NPU device detected", "none", "N/A / N/A", "N/A", "N/A"))

    lines.append(border_mid)
    cpu = payload["cpu"]
    cpu_mem = f"{_fmt_mib(cpu['used_bytes'])} / {_fmt_mib(cpu['total_bytes'])}"
    cpu_free_s = _fmt_mib(cpu["free_bytes"])
    lines.append(_row(cpu["id"], cpu["name"], cpu["backend"], cpu_mem, cpu_free_s, cpu["status"]))
    lines.append(border_bot)
    if width is not None and width < len(border_top):
        lines = [left_hdr, right_hdr]
        if not devices:
            lines.append("No GPU/NPU device detected")
        for dev in [*devices, cpu]:
            lines.extend([
                "",
                f"{dev['id']}: {dev['name']}",
                f"Backend: {dev['backend']}    State: {dev['status']}",
                f"Memory-Usage: {_fmt_mib(dev['used_bytes'])} / {_fmt_mib(dev['total_bytes'])}",
                f"Free: {_fmt_mib(dev['free_bytes'])}",
            ])
        lines.append("")
    if not devices and payload.get("note"):
        lines.append(f"Note: {payload['note']}")
    if any(dev["backend"] == "metal" for dev in devices):
        lines.append(
            "Note: Metal free memory is capped by live host available memory on unified-memory Apple Silicon."
        )

    env_overrides = payload.get("env_overrides") or {}
    if env_overrides:
        override_str = ", ".join(f"{k}={v}" for k, v in env_overrides.items())
        disabled_global = None
        for var in ("JX_BED2BIT_GPU", "JX_DEVICE"):
            val = str(env_overrides.get(var, "")).strip()
            if val:
                if val.lower() in _DEVICE_DISABLE_TOKENS:
                    disabled_global = f"{var}={val}"
                break
        disabled_garfield = None
        raw_gf = str(env_overrides.get("JX_GARFIELD_GPU", "")).strip()
        if raw_gf.lower() in _GARFIELD_GPU_DISABLE_TOKENS:
            disabled_garfield = f"JX_GARFIELD_GPU={raw_gf}"
        disabled_grm_int = (
            str(env_overrides.get("JX_GARFIELD_DISABLE_GRM_INT_GPU", "")).strip().lower()
            in _TRUTHY_ENV_TOKENS
        )
        if devices and disabled_global:
            lines.append(
                f"Warning: GPU acceleration is currently disabled in this shell by {disabled_global} "
                f"(clear it or pass `-device {devices[0]['id']}` to use GPU)."
            )
        elif devices and disabled_garfield:
            lines.append(
                f"Warning: GARFIELD GPU acceleration is currently disabled in this shell by {disabled_garfield} "
                f"(clear it or pass `-device {devices[0]['id']}` to use GPU)."
            )
        elif devices and disabled_grm_int:
            lines.append(
                "Warning: GARFIELD dense GRM-INT GPU offload is disabled in this shell by "
                "JX_GARFIELD_DISABLE_GRM_INT_GPU."
            )
        else:
            lines.append(f"Env override: {override_str}")

    choices = ["cpu"] + [d["id"] for d in devices]
    lines.append(
        f"Available -device values: {', '.join(choices)} (or 'auto'; e.g. `jx grm -bfile data -device {choices[-1]}`)"
    )
    if width is not None:
        from janusx.script._common.config_render import _wrap_line_display_width

        lines = [part for line in lines for part in _wrap_line_display_width(line, width)]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    from janusx.script._common.cli_core import CliArgumentParser, cli_help_formatter

    parser = CliArgumentParser(
        prog="jx -device",
        description="Inspect available CPU/GPU/NPU compute devices (nvidia-smi-style summary).",
        formatter_class=cli_help_formatter(),
    )
    parser.add_argument(
        "-show",
        "--show",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "-json",
        "--json",
        action="store_true",
        default=False,
        help="Print device information in JSON format.",
    )
    return parser


@readonly_cli
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    payload = _query_devices()
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        width = shutil.get_terminal_size().columns if sys.stdout.isatty() else None
        print(_format_nvidia_smi_table(payload, width=width))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
