# -*- coding: utf-8 -*-
"""Process memory helpers used by Python-side workflow reporting."""

from __future__ import annotations

import ctypes
import gc
import math
import os
import sys
from contextlib import contextmanager
from typing import Optional
from typing import Union

from . import sysinfo as psutil

try:
    import resource
except Exception:  # pragma: no cover - platform dependent
    resource = None  # type: ignore[assignment]


_MAC_PROC_PID_RUSAGE = None
_MAC_RUSAGE_INFO_V4 = None
DEFAULT_DECODE_MEMORY_GB = 1.0


def process_memory_info_bytes(
    process: Optional[psutil.Process] = None,
) -> tuple[Optional[int], Optional[int]]:
    proc = process if process is not None else psutil.Process(os.getpid())
    try:
        info = proc.memory_info()
    except Exception:
        return None, None
    rss = int(getattr(info, "rss", 0) or 0)
    vms = int(getattr(info, "vms", 0) or 0)
    return (rss if rss > 0 else None), (vms if vms > 0 else None)


def process_ru_maxrss_bytes() -> Optional[int]:
    if resource is None:
        return None
    try:
        raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    if raw <= 0:
        return None
    if sys.platform == "darwin":
        return raw
    return raw * 1024


def _read_mac_rusage_info_v4():
    if sys.platform != "darwin":
        return None
    global _MAC_PROC_PID_RUSAGE, _MAC_RUSAGE_INFO_V4
    try:
        if _MAC_PROC_PID_RUSAGE is None or _MAC_RUSAGE_INFO_V4 is None:
            class RUsageInfoV4(ctypes.Structure):
                _fields_ = [
                    ("ri_uuid", ctypes.c_uint8 * 16),
                    ("ri_user_time", ctypes.c_uint64),
                    ("ri_system_time", ctypes.c_uint64),
                    ("ri_pkg_idle_wkups", ctypes.c_uint64),
                    ("ri_interrupt_wkups", ctypes.c_uint64),
                    ("ri_pageins", ctypes.c_uint64),
                    ("ri_wired_size", ctypes.c_uint64),
                    ("ri_resident_size", ctypes.c_uint64),
                    ("ri_phys_footprint", ctypes.c_uint64),
                    ("ri_proc_start_abstime", ctypes.c_uint64),
                    ("ri_proc_exit_abstime", ctypes.c_uint64),
                    ("ri_child_user_time", ctypes.c_uint64),
                    ("ri_child_system_time", ctypes.c_uint64),
                    ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
                    ("ri_child_interrupt_wkups", ctypes.c_uint64),
                    ("ri_child_pageins", ctypes.c_uint64),
                    ("ri_child_elapsed_abstime", ctypes.c_uint64),
                    ("ri_diskio_bytesread", ctypes.c_uint64),
                    ("ri_diskio_byteswritten", ctypes.c_uint64),
                    ("ri_cpu_time_qos_default", ctypes.c_uint64),
                    ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
                    ("ri_cpu_time_qos_background", ctypes.c_uint64),
                    ("ri_cpu_time_qos_utility", ctypes.c_uint64),
                    ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
                    ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
                    ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
                    ("ri_billed_system_time", ctypes.c_uint64),
                    ("ri_serviced_system_time", ctypes.c_uint64),
                    ("ri_logical_writes", ctypes.c_uint64),
                    ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
                    ("ri_instructions", ctypes.c_uint64),
                    ("ri_cycles", ctypes.c_uint64),
                    ("ri_billed_energy", ctypes.c_uint64),
                    ("ri_serviced_energy", ctypes.c_uint64),
                    ("ri_interval_max_phys_footprint", ctypes.c_uint64),
                    ("ri_runnable_time", ctypes.c_uint64),
                ]

            lib = ctypes.CDLL(None)
            fn = lib.proc_pid_rusage
            fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            fn.restype = ctypes.c_int
            _MAC_PROC_PID_RUSAGE = fn
            _MAC_RUSAGE_INFO_V4 = RUsageInfoV4

        info = _MAC_RUSAGE_INFO_V4()
        rc = int(_MAC_PROC_PID_RUSAGE(int(os.getpid()), 4, ctypes.byref(info)))
        if rc != 0:
            return None
        return info
    except Exception:
        return None


def process_current_footprint_bytes() -> Optional[int]:
    """Return current live physical memory footprint on macOS (ri_phys_footprint)."""
    info = _read_mac_rusage_info_v4()
    if info is None:
        return None
    val = int(getattr(info, "ri_phys_footprint", 0) or 0)
    return val if val > 0 else None


def process_peak_footprint_bytes() -> Optional[int]:
    info = _read_mac_rusage_info_v4()
    if info is None:
        return None
    for name in (
        "ri_lifetime_max_phys_footprint",
        "ri_interval_max_phys_footprint",
        "ri_phys_footprint",
    ):
        value = int(getattr(info, name, 0) or 0)
        if value > 0:
            return value
    return None


def finalize_peak_memory_metrics(
    process: Optional[psutil.Process] = None,
    *,
    sampled_peak_rss_bytes: Optional[int] = None,
    sampled_peak_vms_bytes: Optional[int] = None,
) -> dict[str, Optional[int]]:
    rss_now, vms_now = process_memory_info_bytes(process)
    peak_rss = max(
        int(sampled_peak_rss_bytes or 0),
        int(rss_now or 0),
        int(process_ru_maxrss_bytes() or 0),
    )
    peak_vms = max(int(sampled_peak_vms_bytes or 0), int(vms_now or 0))
    peak_footprint = process_peak_footprint_bytes()
    return {
        "rss_bytes": rss_now,
        "vms_bytes": vms_now,
        "peak_rss_bytes": peak_rss if peak_rss > 0 else None,
        "peak_vms_bytes": peak_vms if peak_vms > 0 else None,
        "peak_footprint_bytes": peak_footprint if (peak_footprint or 0) > 0 else None,
    }


import re

_MEM_LIMIT_TOKEN_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_MEM_UNIT_FACTORS: dict[str, int] = {
    "b": 1,
    "byte": 1,
    "bytes": 1,
    "k": 1024,
    "kb": 1024,
    "ki": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mi": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gi": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "ti": 1024**4,
    "tib": 1024**4,
}
RAM_LIMIT_FLAG = "-ram-limit"
RAM_LIMIT_FLAGS = ("-ram-limit", "--ram-limit")
VRAM_LIMIT_FLAG = "-vram-limit"
VRAM_LIMIT_FLAGS = ("-vram-limit", "--vram-limit")
MEM_DECODE_FLAG = "-mem-decode"
MEM_DECODE_FLAGS = ("-mem-decode", "--mem-decode")
_RAM_LIMIT_ENV_KEY = "JX_RAM_LIMIT_BYTES"
_VRAM_LIMIT_ENV_KEY = "JX_VRAM_LIMIT_BYTES"


def parse_memory_limit_bytes(
    raw: Union[str, int, float, None],
    *,
    default_unit: str = "gb",
    arg_name: str = RAM_LIMIT_FLAG,
) -> Optional[int]:
    """Parse a memory/VRAM limit string (e.g. ``auto``, ``16``, ``16G``, ``8192M``) into bytes.

    Returns ``None`` when ``raw`` is ``None``, empty, or ``auto`` (case-insensitive).
    Raises ``ValueError`` for invalid or non-positive values.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if (not math.isfinite(val)) or val <= 0.0:
            raise ValueError(f"{arg_name} must be 'auto' or a positive size (got {raw!r}).")
        factor = _MEM_UNIT_FACTORS.get(str(default_unit).strip().lower(), 1024**3)
        parsed = int(val * float(factor))
        if parsed <= 0 or parsed >= (1 << 60):
            raise ValueError(f"{arg_name} is out of valid range (got {raw!r}).")
        return parsed

    text = str(raw).strip()
    if text == "" or text.lower() in {"auto", "default"}:
        return None
    m = _MEM_LIMIT_TOKEN_RE.match(text)
    if m is None:
        raise ValueError(
            f"Invalid {arg_name} value {raw!r}. Expected 'auto' or a positive size "
            "(e.g. 16, 16G, 16GB, 8192M)."
        )
    val = float(m.group(1))
    suffix = m.group(2).strip().lower()
    if (not math.isfinite(val)) or val <= 0.0:
        raise ValueError(f"{arg_name} must be > 0 (got {raw!r}).")
    if suffix:
        factor = _MEM_UNIT_FACTORS.get(suffix)
        if factor is None:
            raise ValueError(
                f"Unknown unit {m.group(2)!r} in {arg_name}={raw!r}. "
                "Supported units: B, K/KB/KiB, M/MB/MiB, G/GB/GiB, T/TB/TiB."
            )
    else:
        factor = _MEM_UNIT_FACTORS.get(str(default_unit).strip().lower(), 1024**3)
    parsed = int(val * float(factor))
    if parsed <= 0 or parsed >= (1 << 60):
        raise ValueError(f"{arg_name} is out of valid range (got {raw!r}).")
    return parsed


def _parse_optional_env_bytes(raw: Optional[str], *, default_unit: str = "bytes") -> Optional[int]:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() in {"max", "unlimited", "none", "auto"}:
        return None
    try:
        return parse_memory_limit_bytes(text, default_unit=default_unit)
    except ValueError:
        return None


_MANAGED_ENV_UNSET = object()
_MANAGED_MEM_LIMIT_ORIG: object = _MANAGED_ENV_UNSET
_MANAGED_VRAM_LIMIT_ORIG: object = _MANAGED_ENV_UNSET


def _restore_or_set_managed_env(key: str, new_value: Optional[str], is_vram: bool) -> None:
    global _MANAGED_MEM_LIMIT_ORIG, _MANAGED_VRAM_LIMIT_ORIG
    if is_vram:
        if _MANAGED_VRAM_LIMIT_ORIG is _MANAGED_ENV_UNSET:
            _MANAGED_VRAM_LIMIT_ORIG = os.environ.get(key)
        orig = _MANAGED_VRAM_LIMIT_ORIG
    else:
        if _MANAGED_MEM_LIMIT_ORIG is _MANAGED_ENV_UNSET:
            _MANAGED_MEM_LIMIT_ORIG = os.environ.get(key)
        orig = _MANAGED_MEM_LIMIT_ORIG

    if new_value is not None:
        os.environ[key] = str(new_value)
    elif orig is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = str(orig)


def _detect_cgroup_limit_and_usage_bytes() -> tuple[Optional[int], Optional[int]]:
    """Return ``(cgroup_limit_bytes, cgroup_current_bytes)`` via shared Rust/nested cgroup helper."""
    try:
        lim, cur = psutil.cgroup_memory_bytes()
    except Exception:
        return None, None
    if int(lim) > 0:
        return int(lim), max(0, int(cur))
    return None, None


def _detect_scheduler_and_cgroup_limit_bytes() -> Optional[int]:
    """Return the tightest scheduler (SLURM/LSF/PBS) or cgroup memory limit in bytes."""
    candidates: list[int] = []
    for name in (
        "SLURM_MEM_PER_NODE",
        "SBATCH_MEM_PER_NODE",
        "LSB_MAX_MEM",
        "MEMORY_LIMIT_IN_MB",
        "PBS_RESOURCE_LIST_MEM",
        "PBS_RESOURCE_LIST_PMEM",
        "PBS_RESOURCE_LIST_VMEM",
    ):
        parsed = _parse_optional_env_bytes(os.environ.get(name), default_unit="mb")
        if parsed is not None:
            candidates.append(int(parsed))

    mem_per_cpu = _parse_optional_env_bytes(os.environ.get("SLURM_MEM_PER_CPU"), default_unit="mb")
    if mem_per_cpu is not None:
        raw_cpus = (
            os.environ.get("SLURM_CPUS_PER_TASK", "").strip()
            or os.environ.get("OMP_NUM_THREADS", "").strip()
            or os.environ.get("SLURM_CPUS_ON_NODE", "").strip()
        )
        try:
            cpu_count = max(1, int(raw_cpus))
        except Exception:
            cpu_count = 1
        candidates.append(int(mem_per_cpu) * int(cpu_count))

    cg_limit, _cg_cur = _detect_cgroup_limit_and_usage_bytes()
    if cg_limit is not None:
        candidates.append(int(cg_limit))

    return min(candidates) if candidates else None


def apply_memory_limit_env(
    ram_limit: Union[str, int, float, None] = None,
    vram_limit: Union[str, int, float, None] = None,
) -> tuple[Optional[int], Optional[int]]:
    """Validate and export ``-ram-limit`` / ``-vram-limit`` to ``JX_RAM_LIMIT_BYTES`` / ``JX_VRAM_LIMIT_BYTES``.

    - Explicit values write the limit into the environment.
    - ``auto`` / ``None`` restores any pre-existing external environment value (clearing
      previous in-process overrides so repeated runs do not pollute each other) and,
      when a scheduler/cgroup host limit is detected, exports that tightest limit to
      ``JX_RAM_LIMIT_BYTES`` so Rust kernels honor container/scheduler ceilings too.
    """
    ram_bytes = parse_memory_limit_bytes(
        ram_limit,
        default_unit="gb",
        arg_name="/".join(RAM_LIMIT_FLAGS),
    )
    vram_bytes = parse_memory_limit_bytes(
        vram_limit,
        default_unit="gb",
        arg_name="/".join(VRAM_LIMIT_FLAGS),
    )

    if ram_bytes is not None:
        sched_limit = _detect_scheduler_and_cgroup_limit_bytes()
        effective_ram = min(ram_bytes, sched_limit) if sched_limit is not None else ram_bytes
        _restore_or_set_managed_env(_RAM_LIMIT_ENV_KEY, str(int(effective_ram)), is_vram=False)
    else:
        _restore_or_set_managed_env(_RAM_LIMIT_ENV_KEY, None, is_vram=False)
        # Propagate detected scheduler/cgroup limit to Rust when no tighter env override exists.
        sched_limit = _detect_scheduler_and_cgroup_limit_bytes()
        if sched_limit is not None:
            existing = _parse_optional_env_bytes(os.environ.get(_RAM_LIMIT_ENV_KEY), default_unit="bytes")
            if existing is None or sched_limit < existing:
                os.environ[_RAM_LIMIT_ENV_KEY] = str(int(sched_limit))

    if vram_bytes is not None:
        _restore_or_set_managed_env(_VRAM_LIMIT_ENV_KEY, str(int(vram_bytes)), is_vram=True)
    else:
        _restore_or_set_managed_env(_VRAM_LIMIT_ENV_KEY, None, is_vram=True)

    return ram_bytes, vram_bytes


@contextmanager
def memory_limit_scope(
    ram_limit: Union[str, int, float, None] = None,
    vram_limit: Union[str, int, float, None] = None,
):
    """Context manager applying ``-ram-limit`` / ``-vram-limit`` and restoring prior env on exit."""
    prev_mem = os.environ.get(_RAM_LIMIT_ENV_KEY)
    prev_vram = os.environ.get(_VRAM_LIMIT_ENV_KEY)
    try:
        yield apply_memory_limit_env(ram_limit=ram_limit, vram_limit=vram_limit)
    finally:
        if prev_mem is None:
            os.environ.pop(_RAM_LIMIT_ENV_KEY, None)
        else:
            os.environ[_RAM_LIMIT_ENV_KEY] = prev_mem
        if prev_vram is None:
            os.environ.pop(_VRAM_LIMIT_ENV_KEY, None)
        else:
            os.environ[_VRAM_LIMIT_ENV_KEY] = prev_vram


def detect_host_memory_limit_bytes() -> Optional[int]:
    """Return the tightest explicit/scheduler/container host memory limit in bytes."""
    candidates: list[int] = []

    explicit = _parse_optional_env_bytes(os.environ.get(_RAM_LIMIT_ENV_KEY), default_unit="bytes")
    if explicit is not None:
        candidates.append(int(explicit))

    sched_cg = _detect_scheduler_and_cgroup_limit_bytes()
    if sched_cg is not None:
        candidates.append(int(sched_cg))

    return min(candidates) if candidates else None


def detect_vram_limit_bytes() -> Optional[int]:
    """Return the explicit VRAM limit in bytes from ``JX_VRAM_LIMIT_BYTES`` if set."""
    return _parse_optional_env_bytes(os.environ.get(_VRAM_LIMIT_ENV_KEY), default_unit="bytes")


def detect_available_host_memory_bytes() -> tuple[Optional[int], Optional[int], Optional[int]]:
    """Return ``(available_bytes, effective_limit_bytes, current_rss_bytes)``.

    Strictly distinguishes ``None`` (undetectable) from ``0`` (explicitly exhausted).
    Accounts for cgroup ``memory.current`` / ``memory.usage_in_bytes`` when present.
    """
    try:
        vm = psutil.virtual_memory()
        raw_total = int(vm.total)
        raw_avail = int(vm.available)
        if raw_avail > 0:
            available: Optional[int] = raw_avail
        elif raw_avail == 0 and raw_total > 0:
            available = 0
        else:
            available = None
    except Exception:
        available = None

    limit = detect_host_memory_limit_bytes()
    rss, _ = process_memory_info_bytes()

    if limit is not None:
        limit_available = max(0, int(limit) - int(rss or 0))
        available = (
            limit_available
            if available is None
            else min(int(available), int(limit_available))
        )

    cg_limit, cg_current = _detect_cgroup_limit_and_usage_bytes()
    if cg_limit is not None and cg_current is not None:
        cg_available = max(0, int(cg_limit) - int(cg_current))
        available = (
            cg_available
            if available is None
            else min(int(available), int(cg_available))
        )

    return available, limit, rss


def cap_working_budget_gb(
    requested_gb: float,
    *,
    available_bytes: Optional[int] = None,
    fraction: float = 0.85,
) -> tuple[float, bool]:
    """Cap a requested working/spill/decode budget (GB) to the effective host budget.

    Returns ``(effective_gb, was_capped)``.
    """
    if available_bytes is None:
        avail, _limit, _rss = detect_available_host_memory_bytes()
    else:
        avail = int(available_bytes)
    if avail is None:
        return float(requested_gb), False
    avail_gb = max(0.0, (float(avail) * float(fraction)) / float(1024**3))
    if float(requested_gb) > avail_gb:
        return avail_gb, True
    return float(requested_gb), False


_GPU_DISABLE_TOKENS = frozenset({"off", "0", "false", "no", "cpu"})


def _detect_active_gpu_memory_info() -> tuple[
    str, Optional[tuple[str, str, Optional[str], int, int]]
]:
    """Inspect the active GPU's ``(dev_id, backend, clean_name, free_bytes, total_bytes)``.

    Returns ``("disabled", None)`` without touching GPU drivers when GPU is disabled
    via ``JX_BED2BIT_GPU`` or ``JX_DEVICE``, ``("ok", tuple)`` when a matching GPU is
    available, or ``("none", None)`` when no GPU is detected or matched.
    """
    for var in ("JX_BED2BIT_GPU", "JX_DEVICE"):
        raw = str(os.environ.get(var, "")).strip().lower()
        if raw:
            if raw in _GPU_DISABLE_TOKENS:
                return "disabled", None
            break

    try:
        from janusx import janusx as core

        if not hasattr(core, "bed2bit_gpu_list_devices"):
            return "none", None
        devices = list(core.bed2bit_gpu_list_devices())
    except Exception:
        return "none", None

    if not devices:
        return "none", None

    try:
        from .cli_args import _select_device_from_list

        selected, _ = _select_device_from_list(devices, opt_in=False)
    except Exception:
        selected = devices[0]

    if selected is None or len(selected) < 6:
        return "none", None

    dev_id = str(selected[0])
    backend = str(selected[1]).lower()
    dev_name = psutil.clean_hardware_model_name(str(selected[3]), is_cpu=False)
    free_bytes = max(0, int(selected[4] or 0))
    total_bytes = max(0, int(selected[5] or 0))
    return "ok", (dev_id, backend, dev_name, free_bytes, total_bytes)


def _compute_auto_vram_budget_bytes(
    backend: str,
    free_bytes: int,
    total_bytes: int,
) -> int:
    """Estimate the effective auto VRAM working-set budget matching Rust ``gpu_budget_bytes()``."""
    base_avail = free_bytes if free_bytes > 0 else total_bytes
    if base_avail <= 0:
        return 0
    budget = (base_avail * 95) // 100
    if backend == "metal":
        host_lim = detect_host_memory_limit_bytes()
        if host_lim is not None:
            rss, _ = process_memory_info_bytes()
            host_rem = max(0, int(host_lim) - int(rss or 0))
            budget = min(budget, host_rem)
    return max(0, int(budget))


def format_memory_limit_display(
    raw_limit: Union[str, int, float, None],
    *,
    kind: str = "ram",
) -> str:
    """Format a concise config-table display string for ``-ram-limit`` / ``-vram-limit``."""
    arg_name = VRAM_LIMIT_FLAG if kind == "vram" else RAM_LIMIT_FLAG
    try:
        explicit_bytes = parse_memory_limit_bytes(raw_limit, default_unit="gb", arg_name=arg_name)
    except ValueError:
        return str(raw_limit)

    gib = 1024.0**3
    if kind == "vram":
        gpu_status, gpu_info = _detect_active_gpu_memory_info()
        auto_budget = 0
        total_bytes = 0
        if gpu_status == "ok" and gpu_info is not None:
            dev_id, backend, dev_name, free_bytes, total_bytes = gpu_info
            gpu_label = dev_name if dev_name else dev_id
            auto_budget = _compute_auto_vram_budget_bytes(backend, free_bytes, total_bytes)
        elif gpu_status == "disabled":
            gpu_label = "cpu"
        else:
            gpu_label = "no GPU"

        req_bytes = explicit_bytes if explicit_bytes is not None else detect_vram_limit_bytes()
        if req_bytes is not None:
            req_gib = req_bytes / gib
            if gpu_status == "ok":
                if auto_budget > 0 and req_bytes > auto_budget:
                    if total_bytes > 0:
                        return (
                            f"{auto_budget / gib:.1f} / {total_bytes / gib:.1f} GiB "
                            f"({gpu_label}; req {req_gib:.1f} GiB)"
                        )
                    return f"{auto_budget / gib:.1f} GiB ({gpu_label}; req {req_gib:.1f} GiB)"
                if total_bytes > 0:
                    return f"{req_gib:.1f} / {total_bytes / gib:.1f} GiB ({gpu_label})"
                return f"{req_gib:.1f} GiB ({gpu_label})"
            return f"{req_gib:.1f} GiB ({gpu_label})"

        if gpu_status == "disabled":
            return "off (cpu)"
        if gpu_status == "ok":
            if auto_budget > 0 and total_bytes > 0:
                return f"{auto_budget / gib:.1f} / {total_bytes / gib:.1f} GiB ({gpu_label})"
            if auto_budget > 0:
                return f"{auto_budget / gib:.1f} GiB ({gpu_label})"
            return f"auto ({gpu_label})"
        return "none (no GPU)"

    cpu_label = psutil.cpu_model_name()
    cpu_suffix = f" ({cpu_label})" if cpu_label else ""
    try:
        total_bytes = max(0, int(psutil.virtual_memory().total))
    except Exception:
        total_bytes = 0

    if explicit_bytes is not None:
        exp_gib = explicit_bytes / gib
        if total_bytes > 0:
            return f"{exp_gib:.1f} / {total_bytes / gib:.1f} GiB{cpu_suffix}"
        return f"{exp_gib:.1f} GiB{cpu_suffix}"

    avail, limit, _rss = detect_available_host_memory_bytes()
    denom = (
        int(limit)
        if (limit is not None and (total_bytes <= 0 or int(limit) < total_bytes))
        else total_bytes
    )
    if avail is not None and denom > 0:
        return f"{avail / gib:.1f} / {denom / gib:.1f} GiB{cpu_suffix}"
    if avail is not None:
        return f"{avail / gib:.1f} GiB{cpu_suffix}"
    if denom > 0:
        return f"{denom / gib:.1f} GiB{cpu_suffix}"
    return f"auto{cpu_suffix}" if cpu_label else "auto"


def normalize_decode_memory_gb(
    memory_gb: Union[int, float, None],
    *,
    default_gb: float = DEFAULT_DECODE_MEMORY_GB,
    arg_name: str = MEM_DECODE_FLAGS[1],
) -> float:
    if memory_gb is None:
        return float(default_gb)
    gb = float(memory_gb)
    if (not math.isfinite(gb)) or gb <= 0.0:
        raise ValueError(f"{arg_name} must be a finite value > 0 GB, got {memory_gb}")
    return float(gb)


def decode_memory_gb_to_mb(
    memory_gb: Union[int, float, None],
    *,
    default_gb: float = DEFAULT_DECODE_MEMORY_GB,
    arg_name: str = MEM_DECODE_FLAGS[1],
) -> float:
    return float(
        normalize_decode_memory_gb(
            memory_gb,
            default_gb=float(default_gb),
            arg_name=str(arg_name),
        )
        * 1024.0
    )


def effective_decode_memory_mb(
    memory_mb: Union[int, float],
    *,
    needs_copy: bool = False,
    buffers: int = 1,
) -> float:
    mb = float(memory_mb)
    if (not math.isfinite(mb)) or mb <= 0.0:
        raise ValueError(f"decode memory must be finite and > 0 MB, got {memory_mb}")
    working_buffers = resolve_decode_working_buffers(
        buffers=int(max(1, int(buffers))),
        needs_copy=bool(needs_copy),
    )
    return float(mb / float(working_buffers))


def resolve_decode_working_buffers(
    *,
    buffers: int = 1,
    needs_copy: bool = False,
) -> int:
    base = max(1, int(buffers))
    if bool(needs_copy):
        base = max(base, 2)
    return base


def scale_decode_rows_for_copy(
    rows: int,
    *,
    needs_copy: bool = False,
    buffers: int = 1,
) -> int:
    base = max(1, int(rows))
    working_buffers = resolve_decode_working_buffers(
        buffers=int(max(1, int(buffers))),
        needs_copy=bool(needs_copy),
    )
    return max(1, int(base // working_buffers))


def resolve_decode_block_rows(
    row_width: int,
    memory_mb: Union[int, float],
    *,
    max_rows: Union[int, None] = None,
    elem_bytes: int = 4,
    needs_copy: bool = False,
    buffers: int = 1,
    min_rows: int = 1,
) -> int:
    from janusx.gfreader import calc_decode_block_rows_from_memory_mb

    working_buffers = resolve_decode_working_buffers(
        buffers=int(max(1, int(buffers))),
        needs_copy=bool(needs_copy),
    )
    rows = calc_decode_block_rows_from_memory_mb(
        int(max(1, int(row_width))),
        float(memory_mb),
        elem_bytes=int(max(1, int(elem_bytes))),
        buffers=int(working_buffers),
        min_rows=int(max(1, int(min_rows))),
        max_rows=(None if max_rows is None else max(1, int(max_rows))),
    )
    return max(1, int(rows if rows is not None else 1))


def resolve_decode_mmap_window_mb(
    path_or_prefix: str,
    n_samples: int,
    n_snps: int,
    memory_mb: Union[int, float],
    *,
    elem_bytes: int = 4,
    needs_copy: bool = False,
    buffers: int = 1,
    min_rows: int = 1,
    max_rows: Union[int, None] = None,
    min_chunks: int = 2,
) -> Optional[int]:
    from janusx.gfreader import auto_mmap_window_mb

    working_buffers = resolve_decode_working_buffers(
        buffers=int(max(1, int(buffers))),
        needs_copy=bool(needs_copy),
    )
    return auto_mmap_window_mb(
        str(path_or_prefix),
        int(n_samples),
        int(n_snps),
        float(memory_mb),
        elem_bytes=int(max(1, int(elem_bytes))),
        buffers=int(working_buffers),
        min_rows=int(max(1, int(min_rows))),
        max_rows=(None if max_rows is None else max(1, int(max_rows))),
        min_chunks=int(max(1, int(min_chunks))),
    )


@contextmanager
def bed_block_target_env(
    memory_mb: Union[int, float, None],
    *,
    needs_copy: bool = False,
    buffers: int = 1,
):
    prev = os.environ.get("JX_BED_BLOCK_TARGET_MB")
    if memory_mb is not None:
        target_mb = effective_decode_memory_mb(
            float(memory_mb),
            needs_copy=bool(needs_copy),
            buffers=int(max(1, int(buffers))),
        )
        os.environ["JX_BED_BLOCK_TARGET_MB"] = f"{float(target_mb):.6g}"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("JX_BED_BLOCK_TARGET_MB", None)
        else:
            os.environ["JX_BED_BLOCK_TARGET_MB"] = prev


def bytes_to_gib(value: Optional[int]) -> Optional[float]:
    if value is None:
        return None
    return float(value) / (1024.0 ** 3)


_MALLOC_RELIEF_FN = None
_MALLOC_RELIEF_INITIALIZED = False


def reclaim_process_memory() -> None:
    """Best-effort release of Python objects and freed C/Rust heap arenas back to the OS.

    On macOS, ``libmalloc`` retains freed small/medium magazines across GWAS models unless
    ``malloc_zone_pressure_relief(NULL, 0)`` is invoked; on glibc Linux, ``malloc_trim(0)``
    returns freed heap pages. Safe no-op on other platforms or if symbols are absent.
    """
    global _MALLOC_RELIEF_FN, _MALLOC_RELIEF_INITIALIZED
    try:
        gc.collect()
    except Exception:
        pass
    try:
        if not _MALLOC_RELIEF_INITIALIZED:
            _MALLOC_RELIEF_INITIALIZED = True
            if sys.platform == "darwin":
                lib = ctypes.CDLL(None)
                fn = getattr(lib, "malloc_zone_pressure_relief", None)
                if fn is not None:
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                    fn.restype = ctypes.c_size_t
                    _MALLOC_RELIEF_FN = ("darwin", fn)
            elif sys.platform.startswith("linux"):
                lib = ctypes.CDLL("libc.so.6")
                fn = getattr(lib, "malloc_trim", None)
                if fn is not None:
                    fn.argtypes = [ctypes.c_size_t]
                    fn.restype = ctypes.c_int
                    _MALLOC_RELIEF_FN = ("linux", fn)
        if _MALLOC_RELIEF_FN is not None:
            kind, fn = _MALLOC_RELIEF_FN
            if kind == "darwin":
                fn(None, 0)
            elif kind == "linux":
                fn(0)
    except Exception:
        pass
