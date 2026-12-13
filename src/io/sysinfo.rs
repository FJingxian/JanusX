//! Lightweight cross-platform process and memory inspection exposed to Python.
//!
//! Replaces the external `psutil` C-extension dependency using OS-native
//! primitives (`procfs` on Linux, `libproc`/`sysctl`/`statfs` on macOS,
//! `kernel32` FFI on Windows).

use pyo3::exceptions::{PyOSError, PyPermissionError};
use pyo3::prelude::*;

const REMOTE_FS_TOKENS: &[&str] = &[
    "nfs",
    "cifs",
    "smb",
    "afp",
    "sshfs",
    "9p",
    "lustre",
    "gpfs",
    "ceph",
    "glusterfs",
    "beegfs",
    "panfs",
];

fn is_remote_fs_strings(fstype: &str, device: &str) -> bool {
    let fs_low = fstype.to_ascii_lowercase();
    if REMOTE_FS_TOKENS.iter().any(|tok| fs_low.contains(tok)) {
        return true;
    }
    let dev_low = device.to_ascii_lowercase();
    #[cfg(windows)]
    {
        dev_low.starts_with("\\\\")
    }
    #[cfg(not(windows))]
    {
        dev_low.contains(':') && !dev_low.starts_with("/dev/")
    }
}

// =========================================================================
// Linux implementation
// =========================================================================

#[cfg(target_os = "linux")]
mod platform {
    use super::is_remote_fs_strings;
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::fs;
    use std::io::ErrorKind;
    use std::path::Path;
    use std::thread;
    use std::time::{Duration, Instant};

    fn page_size() -> u64 {
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps > 0 {
            ps as u64
        } else {
            4096
        }
    }

    fn clk_tck() -> f64 {
        let tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        if tck > 0 {
            tck as f64
        } else {
            100.0
        }
    }

    fn boot_time_secs() -> Option<f64> {
        let text = fs::read_to_string("/proc/stat").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("btime ") {
                if let Ok(val) = rest.trim().parse::<u64>() {
                    return Some(val as f64);
                }
            }
        }
        None
    }

    pub fn process_memory_bytes(pid: Option<u32>) -> (u64, u64) {
        let path = match pid {
            Some(p) if p > 0 => format!("/proc/{p}/statm"),
            _ => "/proc/self/statm".to_string(),
        };
        let Ok(text) = fs::read_to_string(path) else {
            return (0, 0);
        };
        let mut parts = text.split_whitespace();
        let vms_pages = parts
            .next()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let rss_pages = parts
            .next()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let ps = page_size();
        (rss_pages.saturating_mul(ps), vms_pages.saturating_mul(ps))
    }

    pub fn process_cpu_times(pid: Option<u32>) -> (f64, f64) {
        let path = match pid {
            Some(p) if p > 0 => format!("/proc/{p}/stat"),
            _ => "/proc/self/stat".to_string(),
        };
        let Ok(text) = fs::read_to_string(path) else {
            return (0.0, 0.0);
        };
        let Some(rparen) = text.rfind(')') else {
            return (0.0, 0.0);
        };
        let after = text.get(rparen + 1..).unwrap_or("");
        let fields: Vec<&str> = after.split_whitespace().collect();
        // Field 3 (state) is index 0; field 14 (utime) is index 11, field 15 (stime) is index 12.
        let utime = fields
            .get(11)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let stime = fields
            .get(12)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let tck = clk_tck();
        ((utime as f64) / tck, (stime as f64) / tck)
    }

    pub fn virtual_memory_bytes() -> (u64, u64) {
        let Ok(text) = fs::read_to_string("/proc/meminfo") else {
            return (0, 0);
        };
        let mut total_kb: u64 = 0;
        let mut avail_kb: Option<u64> = None;
        let mut free_kb: u64 = 0;
        let mut buffers_kb: u64 = 0;
        let mut cached_kb: u64 = 0;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            match key {
                "MemTotal:" => total_kb = val,
                "MemAvailable:" => avail_kb = Some(val),
                "MemFree:" => free_kb = val,
                "Buffers:" => buffers_kb = val,
                "Cached:" => cached_kb = val,
                _ => {}
            }
        }
        let avail = avail_kb
            .unwrap_or_else(|| free_kb.saturating_add(buffers_kb).saturating_add(cached_kb));
        (total_kb.saturating_mul(1024), avail.saturating_mul(1024))
    }

    pub fn pid_exists(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }

    pub enum CreateTimeOutcome {
        Alive(f64),
        NotFound,
        PermissionDenied,
        Unavailable,
    }

    pub fn process_create_time(pid: u32) -> CreateTimeOutcome {
        if pid == 0 {
            return CreateTimeOutcome::NotFound;
        }
        let path = format!("/proc/{pid}/stat");
        let text = match fs::read_to_string(path) {
            Ok(t) => t,
            Err(err) => {
                return match err.kind() {
                    ErrorKind::NotFound => CreateTimeOutcome::NotFound,
                    ErrorKind::PermissionDenied => CreateTimeOutcome::PermissionDenied,
                    _ => CreateTimeOutcome::Unavailable,
                };
            }
        };
        let Some(rparen) = text.rfind(')') else {
            return CreateTimeOutcome::Unavailable;
        };
        let after = text.get(rparen + 1..).unwrap_or("");
        let fields: Vec<&str> = after.split_whitespace().collect();
        // Field 3 (state) is index 0; field 22 (starttime) is index 19.
        let Some(start_ticks) = fields.get(19).and_then(|s| s.parse::<u64>().ok()) else {
            return CreateTimeOutcome::Unavailable;
        };
        let Some(btime) = boot_time_secs() else {
            return CreateTimeOutcome::Unavailable;
        };
        CreateTimeOutcome::Alive(btime + (start_ticks as f64) / clk_tck())
    }

    pub fn path_is_remote_fs(path: &str) -> bool {
        let target = fs::canonicalize(path).unwrap_or_else(|_| Path::new(path).to_path_buf());
        let Ok(mounts) = fs::read_to_string("/proc/mounts") else {
            return false;
        };
        let mut best_len: usize = 0;
        let mut best_match: Option<(String, String)> = None;
        for line in mounts.lines() {
            let mut parts = line.split_whitespace();
            let (Some(dev), Some(mnt), Some(fstype)) = (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let mnt_unescaped = mnt.replace("\\040", " ");
            let mnt_path = Path::new(&mnt_unescaped);
            if target.starts_with(mnt_path) {
                let len = mnt_unescaped.len();
                if len >= best_len {
                    best_len = len;
                    best_match = Some((fstype.to_string(), dev.to_string()));
                }
            }
        }
        match best_match {
            Some((fstype, dev)) => is_remote_fs_strings(&fstype, &dev),
            None => false,
        }
    }

    fn list_descendants(root_pid: u32) -> Vec<u32> {
        let mut children_map: HashMap<u32, Vec<u32>> = HashMap::new();
        let Ok(entries) = fs::read_dir("/proc") else {
            return Vec::new();
        };
        for entry in entries.flatten() {
            let Some(name) = entry.file_name().to_str().map(|s| s.to_string()) else {
                continue;
            };
            let Ok(pid) = name.parse::<u32>() else {
                continue;
            };
            let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
                continue;
            };
            let Some(rparen) = stat.rfind(')') else {
                continue;
            };
            let after = stat.get(rparen + 1..).unwrap_or("");
            // Field 4 (ppid) is index 1 after ')'.
            if let Some(ppid) = after
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u32>().ok())
            {
                children_map.entry(ppid).or_default().push(pid);
            }
        }
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(root_pid);
        seen.insert(root_pid);
        while let Some(cur) = queue.pop_front() {
            if let Some(kids) = children_map.get(&cur) {
                for &kid in kids {
                    if seen.insert(kid) {
                        out.push(kid);
                        queue.push_back(kid);
                    }
                }
            }
        }
        out
    }

    pub fn terminate_descendants(root_pid: u32, timeout_ms: u64) -> usize {
        let kids = list_descendants(root_pid);
        if kids.is_empty() {
            return 0;
        }
        for &pid in &kids {
            unsafe {
                let _ = libc::kill(pid as libc::pid_t, libc::SIGTERM);
            }
        }
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        while Instant::now() < deadline {
            if kids.iter().all(|&p| !pid_exists(p)) {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        for &pid in &kids {
            if pid_exists(pid) {
                unsafe {
                    let _ = libc::kill(pid as libc::pid_t, libc::SIGKILL);
                }
            }
        }
        kids.len()
    }
}

// =========================================================================
// macOS implementation
// =========================================================================

#[cfg(target_os = "macos")]
mod platform {
    use super::is_remote_fs_strings;
    use std::collections::{HashSet, VecDeque};
    use std::ffi::{CStr, CString};
    use std::mem::{size_of, MaybeUninit};
    use std::thread;
    use std::time::{Duration, Instant};

    #[repr(C)]
    struct MachTimebaseInfo {
        numer: u32,
        denom: u32,
    }

    extern "C" {
        static mach_task_self_: libc::mach_port_t;
        fn mach_host_self() -> libc::mach_port_t;
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            name: libc::mach_port_t,
        ) -> libc::kern_return_t;
        fn proc_listchildpids(
            ppid: libc::c_int,
            buffer: *mut libc::c_void,
            buffersize: libc::c_int,
        ) -> libc::c_int;
        fn mach_timebase_info(info: *mut MachTimebaseInfo) -> libc::c_int;
    }

    pub fn process_memory_bytes(pid: Option<u32>) -> (u64, u64) {
        let target_pid = match pid {
            Some(p) if p > 0 => p as libc::c_int,
            _ => unsafe { libc::getpid() },
        };
        let mut info = MaybeUninit::<libc::proc_taskinfo>::zeroed();
        let ret = unsafe {
            libc::proc_pidinfo(
                target_pid,
                libc::PROC_PIDTASKINFO,
                0,
                info.as_mut_ptr() as *mut libc::c_void,
                size_of::<libc::proc_taskinfo>() as libc::c_int,
            )
        };
        if ret as usize == size_of::<libc::proc_taskinfo>() {
            let info = unsafe { info.assume_init() };
            return (info.pti_resident_size, info.pti_virtual_size);
        }
        (0, 0)
    }

    pub fn process_cpu_times(pid: Option<u32>) -> (f64, f64) {
        let cur = unsafe { libc::getpid() };
        let target_pid = match pid {
            Some(p) if p > 0 => p as libc::c_int,
            _ => cur,
        };
        if target_pid == cur {
            let mut ru = MaybeUninit::<libc::rusage>::zeroed();
            let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
            if rc == 0 {
                let ru = unsafe { ru.assume_init() };
                let user = (ru.ru_utime.tv_sec as f64) + (ru.ru_utime.tv_usec as f64) * 1e-6;
                let sys = (ru.ru_stime.tv_sec as f64) + (ru.ru_stime.tv_usec as f64) * 1e-6;
                return (user, sys);
            }
        }
        let mut info = MaybeUninit::<libc::proc_taskinfo>::zeroed();
        let ret = unsafe {
            libc::proc_pidinfo(
                target_pid,
                libc::PROC_PIDTASKINFO,
                0,
                info.as_mut_ptr() as *mut libc::c_void,
                size_of::<libc::proc_taskinfo>() as libc::c_int,
            )
        };
        if ret as usize == size_of::<libc::proc_taskinfo>() {
            let info = unsafe { info.assume_init() };
            let mut tb = MachTimebaseInfo { numer: 1, denom: 1 };
            unsafe {
                let _ = mach_timebase_info(&mut tb);
            }
            let scale = if tb.denom > 0 {
                (tb.numer as f64) / (tb.denom as f64) * 1e-9
            } else {
                1e-9
            };
            return (
                (info.pti_total_user as f64) * scale,
                (info.pti_total_system as f64) * scale,
            );
        }
        (0.0, 0.0)
    }

    fn sysctl_u64(name: &[u8]) -> Option<u64> {
        let mut val: u64 = 0;
        let mut size = size_of::<u64>();
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr() as *const libc::c_char,
                &mut val as *mut u64 as *mut libc::c_void,
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 {
            Some(val)
        } else {
            None
        }
    }

    fn sysctl_u32(name: &[u8]) -> Option<u32> {
        let mut val: u32 = 0;
        let mut size = size_of::<u32>();
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr() as *const libc::c_char,
                &mut val as *mut u32 as *mut libc::c_void,
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 {
            Some(val)
        } else {
            None
        }
    }

    pub fn virtual_memory_bytes() -> (u64, u64) {
        let total = sysctl_u64(b"hw.memsize\0").unwrap_or(0);
        let page_size = unsafe {
            let ps = libc::sysconf(libc::_SC_PAGESIZE);
            if ps > 0 {
                ps as u64
            } else {
                4096
            }
        };
        // Match psutil on macOS: query Mach vm_statistics64 first so inactive
        // reclaimable pages are included (free_count already includes speculative).
        let mut avail: u64;
        let mut vm_stat = MaybeUninit::<libc::vm_statistics64>::zeroed();
        let mut count = (size_of::<libc::vm_statistics64>() / size_of::<libc::natural_t>())
            as libc::mach_msg_type_number_t;
        let host_port = unsafe { mach_host_self() };
        let rc = if host_port != 0 {
            let r = unsafe {
                libc::host_statistics64(
                    host_port,
                    libc::HOST_VM_INFO64,
                    vm_stat.as_mut_ptr() as libc::host_info64_t,
                    &mut count,
                )
            };
            unsafe {
                let _ = mach_port_deallocate(mach_task_self_, host_port);
            }
            r
        } else {
            -1
        };
        if rc == libc::KERN_SUCCESS {
            let s = unsafe { vm_stat.assume_init() };
            avail = (s.free_count as u64)
                .saturating_add(s.inactive_count as u64)
                .saturating_mul(page_size);
        } else {
            let free_pages = sysctl_u32(b"vm.page_free_count\0").unwrap_or(0) as u64;
            let speculative_pages = sysctl_u32(b"vm.page_speculative_count\0").unwrap_or(0) as u64;
            avail = free_pages
                .saturating_add(speculative_pages)
                .saturating_mul(page_size);
        }
        if total > 0 && avail > total {
            avail = total;
        }
        (total, avail)
    }

    pub fn pid_exists(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }

    pub enum CreateTimeOutcome {
        Alive(f64),
        NotFound,
        PermissionDenied,
        Unavailable,
    }

    pub fn process_create_time(pid: u32) -> CreateTimeOutcome {
        if pid == 0 {
            return CreateTimeOutcome::NotFound;
        }
        let mut info = MaybeUninit::<libc::proc_bsdinfo>::zeroed();
        let ret = unsafe {
            libc::proc_pidinfo(
                pid as libc::c_int,
                libc::PROC_PIDTBSDINFO,
                0,
                info.as_mut_ptr() as *mut libc::c_void,
                size_of::<libc::proc_bsdinfo>() as libc::c_int,
            )
        };
        if ret as usize == size_of::<libc::proc_bsdinfo>() {
            let info = unsafe { info.assume_init() };
            return CreateTimeOutcome::Alive(
                (info.pbi_start_tvsec as f64) + (info.pbi_start_tvusec as f64) * 1e-6,
            );
        }
        let err = std::io::Error::last_os_error().raw_os_error();
        if err == Some(libc::EPERM) || err == Some(libc::EACCES) {
            return CreateTimeOutcome::PermissionDenied;
        }
        if !pid_exists(pid) {
            return CreateTimeOutcome::NotFound;
        }
        CreateTimeOutcome::Unavailable
    }

    pub fn path_is_remote_fs(path: &str) -> bool {
        let Ok(cpath) = CString::new(path) else {
            return false;
        };
        let mut st = MaybeUninit::<libc::statfs>::zeroed();
        let rc = unsafe { libc::statfs(cpath.as_ptr(), st.as_mut_ptr()) };
        if rc != 0 {
            return false;
        }
        let st = unsafe { st.assume_init() };
        let fstype = unsafe { CStr::from_ptr(st.f_fstypename.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let device = unsafe { CStr::from_ptr(st.f_mntfromname.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        is_remote_fs_strings(&fstype, &device)
    }

    fn direct_children(ppid: u32) -> Vec<u32> {
        // Apple's proc_listchildpids returns the number of PIDs (not bytes).
        let needed = unsafe { proc_listchildpids(ppid as libc::c_int, std::ptr::null_mut(), 0) };
        if needed <= 0 {
            return Vec::new();
        }
        let cap = (needed as usize).saturating_add(16);
        let mut buf = vec![0 as libc::pid_t; cap];
        let written = unsafe {
            proc_listchildpids(
                ppid as libc::c_int,
                buf.as_mut_ptr() as *mut libc::c_void,
                (buf.len() * size_of::<libc::pid_t>()) as libc::c_int,
            )
        };
        if written <= 0 {
            return Vec::new();
        }
        let count = (written as usize).min(buf.len());
        buf.into_iter()
            .take(count)
            .filter(|&p| p > 0)
            .map(|p| p as u32)
            .collect()
    }

    pub fn terminate_descendants(root_pid: u32, timeout_ms: u64) -> usize {
        let mut kids = Vec::new();
        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(root_pid);
        seen.insert(root_pid);
        while let Some(cur) = queue.pop_front() {
            for kid in direct_children(cur) {
                if seen.insert(kid) {
                    kids.push(kid);
                    queue.push_back(kid);
                }
            }
        }
        if kids.is_empty() {
            return 0;
        }
        for &pid in &kids {
            unsafe {
                let _ = libc::kill(pid as libc::pid_t, libc::SIGTERM);
            }
        }
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        while Instant::now() < deadline {
            if kids.iter().all(|&p| !pid_exists(p)) {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        for &pid in &kids {
            if pid_exists(pid) {
                unsafe {
                    let _ = libc::kill(pid as libc::pid_t, libc::SIGKILL);
                }
            }
        }
        kids.len()
    }
}

// =========================================================================
// Windows implementation
// =========================================================================

#[cfg(target_os = "windows")]
mod platform {
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::ffi::c_void;
    use std::mem::{size_of, MaybeUninit};

    const PROCESS_TERMINATE: u32 = 0x0001;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const WINDOWS_TO_UNIX_EPOCH_100NS: u64 = 116_444_736_000_000_000;

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FileTime {
        dw_low_date_time: u32,
        dw_high_date_time: u32,
    }

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn TerminateProcess(handle: *mut c_void, exit_code: u32) -> i32;
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut c_void;
        fn Process32FirstW(snapshot: *mut c_void, entry: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(snapshot: *mut c_void, entry: *mut ProcessEntry32W) -> i32;
        fn GetExitCodeProcess(handle: *mut c_void, exit_code: *mut u32) -> i32;
        fn GetProcessTimes(
            handle: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetSystemTimePreciseAsFileTime(system_time_as_file_time: *mut FileTime);
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        fn K32GetProcessMemoryInfo(
            handle: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
        fn GetLastError() -> u32;
    }

    pub fn process_memory_bytes(pid: Option<u32>) -> (u64, u64) {
        let cur = std::process::id();
        let (handle, owned) = match pid {
            Some(p) if p > 0 && p != cur => {
                let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, p) };
                if h.is_null() {
                    return (0, 0);
                }
                (h, true)
            }
            _ => (unsafe { GetCurrentProcess() }, false),
        };
        let mut counters = MaybeUninit::<ProcessMemoryCounters>::zeroed();
        unsafe {
            (*counters.as_mut_ptr()).cb = size_of::<ProcessMemoryCounters>() as u32;
        }
        let ok = unsafe {
            K32GetProcessMemoryInfo(
                handle,
                counters.as_mut_ptr(),
                size_of::<ProcessMemoryCounters>() as u32,
            )
        };
        if owned {
            unsafe {
                let _ = CloseHandle(handle);
            }
        }
        if ok != 0 {
            let c = unsafe { counters.assume_init() };
            return (c.working_set_size as u64, c.pagefile_usage as u64);
        }
        (0, 0)
    }

    pub fn process_cpu_times(pid: Option<u32>) -> (f64, f64) {
        let cur = std::process::id();
        let (handle, owned) = match pid {
            Some(p) if p > 0 && p != cur => {
                let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, p) };
                if h.is_null() {
                    return (0.0, 0.0);
                }
                (h, true)
            }
            _ => (unsafe { GetCurrentProcess() }, false),
        };
        let mut creation = FileTime {
            dw_low_date_time: 0,
            dw_high_date_time: 0,
        };
        let mut exit_t = creation;
        let mut kernel_t = creation;
        let mut user_t = creation;
        let ok = unsafe {
            GetProcessTimes(
                handle,
                &mut creation,
                &mut exit_t,
                &mut kernel_t,
                &mut user_t,
            )
        };
        if owned {
            unsafe {
                let _ = CloseHandle(handle);
            }
        }
        if ok == 0 {
            return (0.0, 0.0);
        }
        let user_100ns =
            ((user_t.dw_high_date_time as u64) << 32) | (user_t.dw_low_date_time as u64);
        let kern_100ns =
            ((kernel_t.dw_high_date_time as u64) << 32) | (kernel_t.dw_low_date_time as u64);
        ((user_100ns as f64) * 1e-7, (kern_100ns as f64) * 1e-7)
    }

    pub fn virtual_memory_bytes() -> (u64, u64) {
        let mut status = MaybeUninit::<MemoryStatusEx>::zeroed();
        unsafe {
            (*status.as_mut_ptr()).dw_length = size_of::<MemoryStatusEx>() as u32;
        }
        let ok = unsafe { GlobalMemoryStatusEx(status.as_mut_ptr()) };
        if ok != 0 {
            let s = unsafe { status.assume_init() };
            return (s.ull_total_phys, s.ull_avail_phys);
        }
        (0, 0)
    }

    pub fn pid_exists(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
        }
        let mut code: u32 = 0;
        let ok = unsafe { GetExitCodeProcess(handle, &mut code) };
        unsafe {
            let _ = CloseHandle(handle);
        }
        ok != 0 && code == STILL_ACTIVE
    }

    pub enum CreateTimeOutcome {
        Alive(f64),
        NotFound,
        PermissionDenied,
        Unavailable,
    }

    pub fn process_create_time(pid: u32) -> CreateTimeOutcome {
        if pid == 0 {
            return CreateTimeOutcome::NotFound;
        }
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return if unsafe { GetLastError() } == ERROR_ACCESS_DENIED {
                CreateTimeOutcome::PermissionDenied
            } else {
                CreateTimeOutcome::NotFound
            };
        }
        let mut creation = FileTime {
            dw_low_date_time: 0,
            dw_high_date_time: 0,
        };
        let mut exit_t = creation;
        let mut kernel_t = creation;
        let mut user_t = creation;
        let mut exit_code: u32 = 0;
        let active_ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
        let times_ok = unsafe {
            GetProcessTimes(
                handle,
                &mut creation,
                &mut exit_t,
                &mut kernel_t,
                &mut user_t,
            )
        };
        unsafe {
            let _ = CloseHandle(handle);
        }
        if active_ok != 0 && exit_code != STILL_ACTIVE {
            return CreateTimeOutcome::NotFound;
        }
        if times_ok == 0 {
            return CreateTimeOutcome::Unavailable;
        }
        let ticks =
            ((creation.dw_high_date_time as u64) << 32) | (creation.dw_low_date_time as u64);
        if ticks < WINDOWS_TO_UNIX_EPOCH_100NS {
            return CreateTimeOutcome::Unavailable;
        }
        let unix_100ns = ticks - WINDOWS_TO_UNIX_EPOCH_100NS;
        CreateTimeOutcome::Alive((unix_100ns as f64) * 1e-7)
    }

    pub fn path_is_remote_fs(path: &str) -> bool {
        path.starts_with("\\\\")
    }

    struct OwnedHandle(*mut c_void);

    impl OwnedHandle {
        fn new(raw: *mut c_void) -> Option<Self> {
            if raw.is_null() || raw == (-1isize as *mut c_void) {
                None
            } else {
                Some(Self(raw))
            }
        }
    }

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    fn active_creation_ticks(handle: *mut c_void) -> Option<u64> {
        let mut exit_code: u32 = 0;
        let active_ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
        if active_ok == 0 || exit_code != STILL_ACTIVE {
            return None;
        }
        let mut creation = FileTime {
            dw_low_date_time: 0,
            dw_high_date_time: 0,
        };
        let mut exit_t = creation;
        let mut kernel_t = creation;
        let mut user_t = creation;
        let times_ok = unsafe {
            GetProcessTimes(
                handle,
                &mut creation,
                &mut exit_t,
                &mut kernel_t,
                &mut user_t,
            )
        };
        if times_ok == 0 {
            return None;
        }
        Some(((creation.dw_high_date_time as u64) << 32) | (creation.dw_low_date_time as u64))
    }

    pub fn terminate_descendants(root_pid: u32, _timeout_ms: u64) -> usize {
        if root_pid == 0 {
            return 0;
        }
        // Hold a handle to root_pid (or use GetCurrentProcess) while querying its
        // creation time so parent-child ancestry can be verified against PID reuse.
        let _root_guard: Option<OwnedHandle>;
        let root_creation = if root_pid == std::process::id() {
            _root_guard = None;
            match active_creation_ticks(unsafe { GetCurrentProcess() }) {
                Some(t) => t,
                None => return 0,
            }
        } else {
            let Some(h) = OwnedHandle::new(unsafe {
                OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, root_pid)
            }) else {
                return 0;
            };
            let Some(t) = active_creation_ticks(h.0) else {
                return 0;
            };
            _root_guard = Some(h);
            t
        };

        // Sample before the snapshot so a replacement created during or after
        // capture cannot pass the cutoff. Reject equal timestamps as ambiguous.
        let mut snap_ft = FileTime {
            dw_low_date_time: 0,
            dw_high_date_time: 0,
        };
        unsafe {
            GetSystemTimePreciseAsFileTime(&mut snap_ft);
        }
        let snap_ticks =
            ((snap_ft.dw_high_date_time as u64) << 32) | (snap_ft.dw_low_date_time as u64);
        let Some(snap) =
            OwnedHandle::new(unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) })
        else {
            return 0;
        };

        let mut children_map: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut entry = MaybeUninit::<ProcessEntry32W>::zeroed();
        unsafe {
            (*entry.as_mut_ptr()).dw_size = size_of::<ProcessEntry32W>() as u32;
        }
        if unsafe { Process32FirstW(snap.0, entry.as_mut_ptr()) } != 0 {
            loop {
                let e = unsafe { &*entry.as_ptr() };
                if e.th32_process_id != 0 && e.th32_process_id != e.th32_parent_process_id {
                    children_map
                        .entry(e.th32_parent_process_id)
                        .or_default()
                        .push(e.th32_process_id);
                }
                if unsafe { Process32NextW(snap.0, entry.as_mut_ptr()) } == 0 {
                    break;
                }
            }
        }
        drop(snap);

        // Verify each candidate child was created no earlier than its parent and
        // strictly before snapshot capture, then retain the verified handle until
        // TerminateProcess is invoked on it.
        let mut verified_handles: Vec<OwnedHandle> = Vec::new();
        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back((root_pid, root_creation));
        seen.insert(root_pid);
        while let Some((cur_pid, cur_creation)) = queue.pop_front() {
            if let Some(list) = children_map.get(&cur_pid) {
                for &kid_pid in list {
                    if !seen.insert(kid_pid) {
                        continue;
                    }
                    let Some(kid_handle) = OwnedHandle::new(unsafe {
                        OpenProcess(
                            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE,
                            0,
                            kid_pid,
                        )
                    }) else {
                        continue;
                    };
                    let Some(kid_creation) = active_creation_ticks(kid_handle.0) else {
                        continue;
                    };
                    if kid_creation < cur_creation || kid_creation >= snap_ticks {
                        continue;
                    }
                    verified_handles.push(kid_handle);
                    queue.push_back((kid_pid, kid_creation));
                }
            }
        }
        for h in &verified_handles {
            unsafe {
                let _ = TerminateProcess(h.0, 1);
            }
        }
        verified_handles.len()
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
mod platform {
    pub fn process_memory_bytes(_pid: Option<u32>) -> (u64, u64) {
        (0, 0)
    }
    pub fn process_cpu_times(_pid: Option<u32>) -> (f64, f64) {
        (0.0, 0.0)
    }
    pub fn virtual_memory_bytes() -> (u64, u64) {
        (0, 0)
    }
    pub fn pid_exists(_pid: u32) -> bool {
        false
    }
    pub enum CreateTimeOutcome {
        Alive(f64),
        NotFound,
        PermissionDenied,
        Unavailable,
    }
    pub fn process_create_time(_pid: u32) -> CreateTimeOutcome {
        CreateTimeOutcome::Unavailable
    }
    pub fn path_is_remote_fs(_path: &str) -> bool {
        false
    }
    pub fn terminate_descendants(_root_pid: u32, _timeout_ms: u64) -> usize {
        0
    }
}

/// Return `(rss_bytes, vms_bytes)` for `pid` (or current process when `None`).
#[pyfunction]
#[pyo3(signature = (pid = None))]
pub fn sysinfo_process_memory_bytes(pid: Option<u32>) -> (u64, u64) {
    platform::process_memory_bytes(pid)
}

/// Return `(user_secs, system_secs)` CPU times for `pid` (or current process when `None`).
#[pyfunction]
#[pyo3(signature = (pid = None))]
pub fn sysinfo_process_cpu_times(pid: Option<u32>) -> (f64, f64) {
    platform::process_cpu_times(pid)
}

/// Return `(total_bytes, available_bytes)` of system physical memory.
#[pyfunction]
pub fn sysinfo_virtual_memory_bytes() -> (u64, u64) {
    platform::virtual_memory_bytes()
}

/// Parse a finite positive byte limit from a cgroup file (ignoring `"max"` or sentinel values).
#[cfg(target_os = "linux")]
fn parse_cgroup_u64(path: &std::path::Path) -> Option<u64> {
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    let val = trimmed.parse::<u64>().ok()?;
    if val == 0 || val >= (1u64 << 60) {
        return None;
    }
    Some(val)
}

/// Return `(cgroup_limit_bytes, cgroup_current_bytes)` for the current process's nested cgroup.
///
/// Inspects `/proc/self/cgroup` on Linux to locate the process's actual nested cgroup v2 or v1
/// memory hierarchy (falling back to `/sys/fs/cgroup`), returning `(0, 0)` when no finite
/// cgroup memory limit is active or on non-Linux platforms.
#[pyfunction]
pub fn sysinfo_cgroup_memory_bytes() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        use std::path::PathBuf;
        let mut v2_dirs: Vec<PathBuf> = Vec::new();
        let mut v1_dirs: Vec<PathBuf> = Vec::new();
        if let Ok(content) = std::fs::read_to_string("/proc/self/cgroup") {
            for line in content.lines() {
                let mut parts = line.splitn(3, ':');
                let Some(hid) = parts.next() else { continue };
                let Some(subsys) = parts.next() else { continue };
                let Some(rel) = parts.next() else { continue };
                let rel_trimmed = rel.trim().trim_start_matches('/');
                if hid == "0" && subsys.is_empty() {
                    let mut p = PathBuf::from("/sys/fs/cgroup");
                    if !rel_trimmed.is_empty() {
                        p.push(rel_trimmed);
                    }
                    v2_dirs.push(p);
                } else if subsys.split(',').any(|s| s == "memory") {
                    let mut p = PathBuf::from("/sys/fs/cgroup/memory");
                    if !rel_trimmed.is_empty() {
                        p.push(rel_trimmed);
                    }
                    v1_dirs.push(p);
                }
            }
        }
        v2_dirs.push(PathBuf::from("/sys/fs/cgroup"));
        v1_dirs.push(PathBuf::from("/sys/fs/cgroup/memory"));

        // Walk from the process's nested cgroup up to the mount root and pick the tightest
        // finite limit with its paired usage so both nested job cgroups and parent slices apply.
        let mut best: Option<(u64, u64)> = None;
        let mut consider = |limit: u64, current: u64| {
            let rem = limit.saturating_sub(current);
            best = match best {
                None => Some((limit, current)),
                Some((b_lim, b_cur)) if rem < b_lim.saturating_sub(b_cur) => Some((limit, current)),
                Some(prev) => Some(prev),
            };
        };

        for dir in v2_dirs {
            let mut cur = dir.as_path();
            loop {
                if let Some(lim) = parse_cgroup_u64(&cur.join("memory.max")) {
                    let used = parse_cgroup_u64(&cur.join("memory.current")).unwrap_or(0);
                    consider(lim, used);
                }
                if cur == std::path::Path::new("/sys/fs/cgroup") {
                    break;
                }
                match cur.parent() {
                    Some(parent) if parent.starts_with("/sys/fs/cgroup") => cur = parent,
                    _ => break,
                }
            }
        }

        for dir in v1_dirs {
            let mut cur = dir.as_path();
            loop {
                if let Some(lim) = parse_cgroup_u64(&cur.join("memory.limit_in_bytes")) {
                    let used = parse_cgroup_u64(&cur.join("memory.usage_in_bytes")).unwrap_or(0);
                    consider(lim, used);
                }
                if cur == std::path::Path::new("/sys/fs/cgroup/memory") {
                    break;
                }
                match cur.parent() {
                    Some(parent) if parent.starts_with("/sys/fs/cgroup/memory") => cur = parent,
                    _ => break,
                }
            }
        }

        if let Some((lim, used)) = best {
            return (lim, used);
        }
    }
    (0, 0)
}

/// Return whether a process with `pid` currently exists.
#[pyfunction]
pub fn sysinfo_pid_exists(pid: u32) -> bool {
    platform::pid_exists(pid)
}

/// Return process creation time in UNIX epoch seconds.
///
/// Returns `Ok(None)` ONLY when the process does not exist; raises
/// `PermissionError` when access is denied and `OSError` when process
/// start time is unavailable (so callers treat the lock conservatively as
/// unverifiable rather than stale).
#[pyfunction]
pub fn sysinfo_process_create_time(pid: u32) -> PyResult<Option<f64>> {
    match platform::process_create_time(pid) {
        platform::CreateTimeOutcome::Alive(ts) => Ok(Some(ts)),
        platform::CreateTimeOutcome::NotFound => Ok(None),
        platform::CreateTimeOutcome::PermissionDenied => Err(PyPermissionError::new_err(format!(
            "permission denied inspecting pid {pid}"
        ))),
        platform::CreateTimeOutcome::Unavailable => Err(PyOSError::new_err(format!(
            "create_time unavailable for pid {pid}"
        ))),
    }
}

/// Return whether `path` resides on a remote/network filesystem.
#[pyfunction]
pub fn sysinfo_path_is_remote_fs(path: &str) -> bool {
    platform::path_is_remote_fs(path)
}

/// Terminate descendant processes of `pid` (SIGTERM, wait `timeout_ms`, then SIGKILL).
#[pyfunction]
#[pyo3(signature = (pid = None, timeout_ms = 500))]
pub fn sysinfo_terminate_descendants(pid: Option<u32>, timeout_ms: u64) -> usize {
    let root = pid.unwrap_or_else(std::process::id);
    platform::terminate_descendants(root, timeout_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_memory_and_pid_queries_succeed() {
        let pid = std::process::id();
        assert!(platform::pid_exists(pid));
        let (rss, _vms) = platform::process_memory_bytes(Some(pid));
        assert!(rss > 0, "expected positive RSS for current process");
        let (user_s, sys_s) = platform::process_cpu_times(Some(pid));
        assert!(user_s >= 0.0 && sys_s >= 0.0);
        let (total, avail) = platform::virtual_memory_bytes();
        assert!(total > 0, "expected positive total RAM");
        assert!(avail <= total);
        match platform::process_create_time(pid) {
            platform::CreateTimeOutcome::Alive(ts) => assert!(ts > 1_000_000_000.0),
            _ => panic!("expected valid create_time for current process"),
        }
    }
}
