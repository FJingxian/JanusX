"""Lightweight process & system-memory helpers backed by Rust (`src/io/sysinfo.rs`).

Replaces the external ``psutil`` C-extension dependency while keeping a
compatible surface (``Process``, ``virtual_memory``, ``pid_exists``) so
existing workflow modules can migrate cleanly.
"""

from __future__ import annotations

import ctypes
import functools
import os
import platform
import re
import subprocess
import sys
import time
from typing import NamedTuple, Optional

try:
    from janusx import janusx as _jxrs
except Exception:  # pragma: no cover - extension unavailable during pure-Python tests
    _jxrs = None


class MemoryInfo(NamedTuple):
    rss: int
    vms: int


class CpuTimes(NamedTuple):
    user: float
    system: float


class VirtualMemory(NamedTuple):
    total: int
    available: int


def _fallback_virtual_memory() -> tuple[int, int]:
    if os.path.isfile("/proc/meminfo"):
        total_kb = 0
        avail_kb: Optional[int] = None
        free_kb = buffers_kb = cached_kb = 0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 2:
                        continue
                    key = parts[0]
                    try:
                        val = int(parts[1])
                    except ValueError:
                        continue
                    if key == "MemTotal:":
                        total_kb = val
                    elif key == "MemAvailable:":
                        avail_kb = val
                    elif key == "MemFree:":
                        free_kb = val
                    elif key == "Buffers:":
                        buffers_kb = val
                    elif key == "Cached:":
                        cached_kb = val
            avail = avail_kb if avail_kb is not None else (free_kb + buffers_kb + cached_kb)
            return total_kb * 1024, avail * 1024
        except OSError:
            pass
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            total = page_size * phys_pages
            return total, total
    except (AttributeError, OSError, ValueError):
        pass
    return 0, 0


def _fallback_process_memory(pid: int) -> tuple[int, int]:
    statm = f"/proc/{int(pid)}/statm"
    if os.path.isfile(statm):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            with open(statm, "r", encoding="utf-8", errors="ignore") as fh:
                parts = fh.read().split()
            if len(parts) >= 2:
                return int(parts[1]) * page_size, int(parts[0]) * page_size
        except Exception:
            pass
    if int(pid) == os.getpid():
        try:
            import resource
            import sys

            raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if raw > 0:
                rss = raw if sys.platform == "darwin" else raw * 1024
                return rss, 0
        except Exception:
            pass
    return 0, 0


def _fallback_process_cpu_times(pid: int) -> tuple[float, float]:
    if int(pid) == os.getpid():
        try:
            t = os.times()
            return float(t.user), float(t.system)
        except Exception:
            pass
    return 0.0, 0.0


def _fallback_windows_pid_exists(pid: int) -> bool:
    import ctypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    ERROR_ACCESS_DENIED = 5
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return int(kernel32.GetLastError()) == ERROR_ACCESS_DENIED
    try:
        code = ctypes.c_ulong(0)
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        return bool(ok and code.value == STILL_ACTIVE)
    finally:
        kernel32.CloseHandle(handle)


def pid_exists(pid: int) -> bool:
    pid_i = int(pid)
    if pid_i <= 0:
        return False
    fn = getattr(_jxrs, "sysinfo_pid_exists", None) if _jxrs is not None else None
    if callable(fn):
        try:
            return bool(fn(pid_i))
        except Exception:
            pass
    if os.name == "nt":
        try:
            return _fallback_windows_pid_exists(pid_i)
        except Exception:
            return False
    try:
        os.kill(pid_i, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def virtual_memory() -> VirtualMemory:
    fn = getattr(_jxrs, "sysinfo_virtual_memory_bytes", None) if _jxrs is not None else None
    if callable(fn):
        try:
            total, avail = fn()
            return VirtualMemory(int(total), int(avail))
        except Exception:
            pass
    total, avail = _fallback_virtual_memory()
    return VirtualMemory(int(total), int(avail))


def _fallback_cgroup_memory_bytes() -> tuple[int, int]:
    """Pure-Python fallback matching ``src/io/sysinfo.rs::sysinfo_cgroup_memory_bytes``."""
    if not os.path.isfile("/proc/self/cgroup"):
        return 0, 0
    v2_rel: Optional[str] = None
    v1_rel: Optional[str] = None
    try:
        with open("/proc/self/cgroup", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.rstrip("\n").split(":", 2)
                if len(parts) != 3:
                    continue
                hier, controllers, rel = parts
                if hier == "0" and controllers == "":
                    v2_rel = rel.strip()
                elif "memory" in controllers.split(","):
                    v1_rel = rel.strip()
    except OSError:
        return 0, 0

    def _read_u64(path: str) -> Optional[int]:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                raw = fh.read().strip()
            if not raw or raw.lower() == "max":
                return None
            val = int(raw)
            return val if 0 < val < (1 << 58) else None
        except Exception:
            return None

    def _walk_pair(root: str, rel: Optional[str], lim_name: str, cur_name: str) -> tuple[int, int]:
        if rel is None:
            return 0, 0
        rel_clean = rel.strip("/")
        parts = [p for p in rel_clean.split("/") if p] if rel_clean else []
        best_lim = 0
        best_cur = 0
        best_rem: Optional[int] = None
        for depth in range(len(parts), -1, -1):
            cur_dir = os.path.join(root, *parts[:depth]) if depth > 0 else root
            lim = _read_u64(os.path.join(cur_dir, lim_name))
            if lim is None:
                continue
            cur = int(_read_u64(os.path.join(cur_dir, cur_name)) or 0)
            rem = max(0, lim - cur)
            if best_rem is None or rem < best_rem or (rem == best_rem and lim < best_lim):
                best_rem = rem
                best_lim = lim
                best_cur = cur
        return best_lim, best_cur

    lim, cur = _walk_pair("/sys/fs/cgroup", v2_rel, "memory.max", "memory.current")
    if lim > 0:
        return lim, cur
    lim, cur = _walk_pair(
        "/sys/fs/cgroup/memory",
        v1_rel,
        "memory.limit_in_bytes",
        "memory.usage_in_bytes",
    )
    return lim, cur


def cgroup_memory_bytes() -> tuple[int, int]:
    """Return ``(limit_bytes, current_bytes)`` for the current process cgroup (0 if unlimited)."""
    fn = getattr(_jxrs, "sysinfo_cgroup_memory_bytes", None) if _jxrs is not None else None
    if callable(fn):
        try:
            lim, cur = fn()
            return int(lim), int(cur)
        except Exception:
            pass
    return _fallback_cgroup_memory_bytes()


def path_is_remote_fs(path: str) -> bool:
    fn = getattr(_jxrs, "sysinfo_path_is_remote_fs", None) if _jxrs is not None else None
    if callable(fn):
        try:
            return bool(fn(str(path)))
        except Exception:
            pass
    if os.name == "nt":
        return str(path).startswith("\\\\")
    return False


def terminate_descendants(pid: Optional[int] = None, timeout_s: float = 0.5) -> int:
    fn = getattr(_jxrs, "sysinfo_terminate_descendants", None) if _jxrs is not None else None
    if callable(fn):
        try:
            target = os.getpid() if pid is None else int(pid)
            return int(fn(target, int(max(0.0, float(timeout_s)) * 1000.0)))
        except Exception:
            pass
    return 0


class Process:
    """Minimal drop-in replacement for ``psutil.Process``."""

    def __init__(self, pid: Optional[int] = None) -> None:
        self.pid = os.getpid() if pid is None else int(pid)
        self._last_cpu_time: Optional[float] = None
        self._last_wall_time: Optional[float] = None

    def memory_info(self) -> MemoryInfo:
        fn = getattr(_jxrs, "sysinfo_process_memory_bytes", None) if _jxrs is not None else None
        if callable(fn):
            try:
                rss, vms = fn(int(self.pid))
                return MemoryInfo(int(rss), int(vms))
            except Exception:
                pass
        rss, vms = _fallback_process_memory(self.pid)
        return MemoryInfo(int(rss), int(vms))

    def cpu_times(self) -> CpuTimes:
        fn = getattr(_jxrs, "sysinfo_process_cpu_times", None) if _jxrs is not None else None
        if callable(fn):
            try:
                user_s, sys_s = fn(int(self.pid))
                return CpuTimes(float(user_s), float(sys_s))
            except Exception:
                pass
        user_s, sys_s = _fallback_process_cpu_times(self.pid)
        return CpuTimes(float(user_s), float(sys_s))

    def cpu_percent(self, interval: Optional[float] = None) -> float:
        if interval is not None and float(interval) > 0.0:
            t0 = self.cpu_times()
            w0 = time.monotonic()
            time.sleep(float(interval))
            t1 = self.cpu_times()
            w1 = time.monotonic()
            dt = w1 - w0
            self._last_cpu_time = t1.user + t1.system
            self._last_wall_time = w1
            if dt <= 0.0:
                return 0.0
            return max(0.0, 100.0 * ((t1.user + t1.system) - (t0.user + t0.system)) / dt)

        now_cpu = self.cpu_times()
        total_cpu = now_cpu.user + now_cpu.system
        now_wall = time.monotonic()
        prev_cpu = self._last_cpu_time
        prev_wall = self._last_wall_time
        self._last_cpu_time = total_cpu
        self._last_wall_time = now_wall
        if prev_cpu is None or prev_wall is None:
            return 0.0
        dt = now_wall - prev_wall
        if dt <= 0.0:
            return 0.0
        return max(0.0, 100.0 * (total_cpu - prev_cpu) / dt)

    def create_time(self) -> float:
        fn = getattr(_jxrs, "sysinfo_process_create_time", None) if _jxrs is not None else None
        if callable(fn):
            ts = fn(int(self.pid))
            if ts is None:
                raise ProcessLookupError(f"process {self.pid} does not exist")
            return float(ts)
        if not pid_exists(self.pid):
            raise ProcessLookupError(f"process {self.pid} does not exist")
        raise OSError("process create_time unavailable without native sysinfo extension")


_HW_TRADEMARK_RE = re.compile(r"\((?:r|tm|c)\)|[®™©]", re.IGNORECASE)
_CPU_IGPU_SUFFIX_RE = re.compile(
    r"\s+(?:w/|with)\s+radeon\b.*$",
    re.IGNORECASE,
)
_CPU_CLOCK_SUFFIX_RE = re.compile(
    r"\s*(?:cpu\s*)?@\s*[0-9]+(?:\.[0-9]+)?\s*[gm]hz\b.*$",
    re.IGNORECASE,
)
_CPU_CORE_SUFFIX_RE = re.compile(
    r"\s+\d+-core(?:\s+processor)?\s*$",
    re.IGNORECASE,
)
_CPU_TRAILING_WORD_RE = re.compile(
    r"\s+(?:processor|cpu)\s*$",
    re.IGNORECASE,
)


def clean_hardware_model_name(raw: Optional[str], *, is_cpu: bool = False) -> Optional[str]:
    """Normalize a raw OS/driver CPU or GPU model string into a concise display label."""
    if raw is None:
        return None
    text = str(raw).replace("\x00", " ").strip()
    if not text:
        return None
    text = _HW_TRADEMARK_RE.sub("", text)
    if is_cpu:
        text = _CPU_IGPU_SUFFIX_RE.sub("", text)
        text = _CPU_CLOCK_SUFFIX_RE.sub("", text)
        text = _CPU_CORE_SUFFIX_RE.sub("", text)
        text = _CPU_TRAILING_WORD_RE.sub("", text)
    text = " ".join(text.split()).strip(" ,;-")
    return text or None


def _detect_macos_cpu_brand() -> Optional[str]:
    try:
        libc = ctypes.CDLL(None)
        sysctlbyname = libc.sysctlbyname
        sysctlbyname.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        sysctlbyname.restype = ctypes.c_int
        key = b"machdep.cpu.brand_string"
        size = ctypes.c_size_t(0)
        if sysctlbyname(key, None, ctypes.byref(size), None, 0) == 0 and size.value > 0:
            buf = ctypes.create_string_buffer(size.value)
            if sysctlbyname(key, buf, ctypes.byref(size), None, 0) == 0:
                val = buf.value.decode("utf-8", errors="ignore").strip()
                if val:
                    return val
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        )
        val = out.decode("utf-8", errors="ignore").strip()
        if val:
            return val
    except Exception:
        pass
    return None


def _detect_linux_cpu_brand() -> Optional[str]:
    if os.path.isfile("/proc/cpuinfo"):
        fallback_label: Optional[str] = None
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if ":" not in line:
                        continue
                    key, val = line.split(":", 1)
                    k = key.strip().lower()
                    v = val.strip()
                    if not v:
                        continue
                    if k in {"model name", "model"}:
                        return v
                    if k in {"hardware", "processor"} and fallback_label is None:
                        if not v.isdigit():
                            fallback_label = v
        except OSError:
            pass
        if fallback_label:
            return fallback_label
    dt_model = "/sys/firmware/devicetree/base/model"
    if os.path.isfile(dt_model):
        try:
            with open(dt_model, "rb") as fh:
                val = fh.read().replace(b"\x00", b"").decode("utf-8", errors="ignore").strip()
            if val:
                return val
        except OSError:
            pass
    return None


def _detect_windows_cpu_brand() -> Optional[str]:
    try:
        import winreg  # type: ignore[import-not-found]

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            text = str(val).strip()
            if text:
                return text
    except Exception:
        pass
    return None


@functools.lru_cache(maxsize=1)
def cpu_model_name() -> Optional[str]:
    """Return a concise, cached CPU model name (e.g. ``Apple M1 Pro``, ``AMD Ryzen 7 7840H``)."""
    raw: Optional[str] = None
    if sys.platform == "darwin":
        raw = _detect_macos_cpu_brand()
    elif os.name == "nt":
        raw = _detect_windows_cpu_brand()
    else:
        raw = _detect_linux_cpu_brand()
    if not raw:
        cand = str(platform.processor() or "").strip()
        if cand and cand.lower() not in {"arm", "arm64", "aarch64", "x86_64", "amd64", "i386"}:
            raw = cand
    return clean_hardware_model_name(raw, is_cpu=True)


__all__ = [
    "CpuTimes",
    "MemoryInfo",
    "Process",
    "VirtualMemory",
    "cgroup_memory_bytes",
    "clean_hardware_model_name",
    "cpu_model_name",
    "path_is_remote_fs",
    "pid_exists",
    "terminate_descendants",
    "virtual_memory",
]
