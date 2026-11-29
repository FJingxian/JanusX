"""Lightweight process & system-memory helpers backed by Rust (`src/io/sysinfo.rs`).

Replaces the external ``psutil`` C-extension dependency while keeping a
compatible surface (``Process``, ``virtual_memory``, ``pid_exists``) so
existing workflow modules can migrate cleanly.
"""

from __future__ import annotations

import os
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


__all__ = [
    "CpuTimes",
    "MemoryInfo",
    "Process",
    "VirtualMemory",
    "path_is_remote_fs",
    "pid_exists",
    "terminate_descendants",
    "virtual_memory",
]
