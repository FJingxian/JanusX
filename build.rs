use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn env_flag(name: &str) -> bool {
    match env::var(name) {
        Ok(v) => {
            let s = v.trim().to_ascii_lowercase();
            matches!(s.as_str(), "1" | "true" | "yes" | "on")
        }
        Err(_) => false,
    }
}

fn env_flag_default_true(name: &str) -> bool {
    match env::var(name) {
        Ok(v) => {
            let s = v.trim().to_ascii_lowercase();
            !matches!(s.as_str(), "0" | "false" | "no" | "off")
        }
        Err(_) => true,
    }
}

fn env_value(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn parse_boolish(value: &str) -> Option<bool> {
    let key = value.trim().to_ascii_lowercase();
    match key.as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn should_prefer_accelerate_on_macos(require_openblas: bool) -> bool {
    if !cfg!(target_os = "macos") {
        return false;
    }
    if require_openblas {
        return false;
    }
    // Default policy on macOS: prefer Accelerate unless explicitly disabled.
    env_flag_default_true("JANUSX_MACOS_PREFER_ACCELERATE")
}

fn emit_verbose_note(msg: impl AsRef<str>) {
    if env_flag("JANUSX_BUILD_VERBOSE") {
        println!("cargo:warning={}", msg.as_ref());
    }
}

fn configure_macos_deployment_target() {
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");

    // When building from source on Apple Silicon, cc-rs may derive the C/C++
    // deployment target from the installed SDK if this variable is unset.
    // That can produce an SDK-version target (for example 27.2), which is not
    // a valid minimum target and breaks conda clang's libc++ headers. Keep the
    // native build aligned with JanusX's macOS arm64 wheel minimum while
    // preserving any explicit user choice.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("aarch64")
        || env::var_os("MACOSX_DEPLOYMENT_TARGET").is_some()
    {
        return;
    }

    env::set_var("MACOSX_DEPLOYMENT_TARGET", "11.0");
}

fn has_library_with_prefix(lib_dir_s: &str, prefix: &str) -> bool {
    let Ok(entries) = fs::read_dir(lib_dir_s) else {
        return false;
    };
    let pfx = prefix.to_ascii_lowercase();
    for entry in entries.flatten() {
        let Some(name_raw) = entry.file_name().to_str().map(|s| s.to_ascii_lowercase()) else {
            continue;
        };
        if !name_raw.starts_with(&pfx) {
            continue;
        }
        let is_lib = name_raw.ends_with(".dylib")
            || name_raw.contains(".dylib.")
            || name_raw.ends_with(".so")
            || name_raw.contains(".so.")
            || name_raw.ends_with(".a")
            || name_raw.ends_with(".lib")
            || name_raw.ends_with(".dll")
            || name_raw.ends_with(".dll.a");
        if is_lib {
            return true;
        }
    }
    false
}

fn has_windows_openblas_runtime_dll(lib_dir_s: &str) -> bool {
    if !cfg!(target_os = "windows") {
        return false;
    }
    let lib_dir = Path::new(lib_dir_s);
    let mut probe_dirs: Vec<std::path::PathBuf> = vec![lib_dir.to_path_buf()];
    if let Some(parent) = lib_dir.parent() {
        probe_dirs.push(parent.join("bin"));
        probe_dirs.push(parent.join("Library").join("bin"));
    }
    for d in probe_dirs {
        if !(d.exists() && d.is_dir()) {
            continue;
        }
        let Ok(entries) = fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let Some(name_raw) = entry.file_name().to_str().map(|s| s.to_ascii_lowercase()) else {
                continue;
            };
            if !name_raw.ends_with(".dll") {
                continue;
            }
            if name_raw.starts_with("openblas") || name_raw.starts_with("libopenblas") {
                return true;
            }
        }
    }
    false
}

fn file_contains_all_ascii_markers(path: &Path, markers: &[&[u8]]) -> bool {
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    markers.iter().all(|marker| {
        if marker.is_empty() {
            return true;
        }
        bytes.windows(marker.len()).any(|w| w == *marker)
    })
}

fn windows_openblas_candidate_files(lib_dir_s: &str) -> Vec<std::path::PathBuf> {
    if !cfg!(target_os = "windows") {
        return Vec::new();
    }
    let lib_dir = Path::new(lib_dir_s);
    let mut probe_dirs: Vec<std::path::PathBuf> = vec![lib_dir.to_path_buf()];
    if let Some(parent) = lib_dir.parent() {
        probe_dirs.push(parent.join("bin"));
        probe_dirs.push(parent.join("DLLs"));
        probe_dirs.push(parent.join("Library").join("bin"));
        if let Some(grand) = parent.parent() {
            probe_dirs.push(grand.join("bin"));
            probe_dirs.push(grand.join("DLLs"));
            probe_dirs.push(grand.join("Library").join("bin"));
        }
    }

    let mut out: Vec<std::path::PathBuf> = Vec::new();
    for d in probe_dirs {
        if !(d.exists() && d.is_dir()) {
            continue;
        }
        let Ok(entries) = fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name_raw) = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
            else {
                continue;
            };
            if !(name_raw.starts_with("openblas") || name_raw.starts_with("libopenblas")) {
                continue;
            }
            let is_candidate = name_raw.ends_with(".dll")
                || name_raw.ends_with(".lib")
                || name_raw.ends_with(".a")
                || name_raw.ends_with(".dll.a");
            if is_candidate {
                out.push(path);
            }
        }
    }
    out
}

fn windows_openblas_has_lapack_symbols(lib_dir_s: &str) -> bool {
    if !cfg!(target_os = "windows") {
        return false;
    }
    let markers: [&[u8]; 2] = [b"dsyevd_", b"dsyevr_"];
    for path in windows_openblas_candidate_files(lib_dir_s) {
        if file_contains_all_ascii_markers(&path, &markers) {
            emit_verbose_note(format!(
                "OpenBLAS LAPACK symbols detected directly from {}",
                path.to_string_lossy()
            ));
            return true;
        }
    }
    false
}

fn maybe_link_blas_family_from_dir(lib_dir_s: &str, source_label: &str) {
    // Explicitly link liblapack/libblas when available in the same prefix
    // (typically conda's lib directory). OpenBLAS itself is still linked by
    // the Rust extern blocks, including versioned-soname handling.
    if !env_flag_default_true("JANUSX_LINK_BLAS_FAMILY") {
        return;
    }
    let has_lapack = has_library_with_prefix(lib_dir_s, "liblapack")
        || has_library_with_prefix(lib_dir_s, "lapack");
    let has_blas =
        has_library_with_prefix(lib_dir_s, "libblas") || has_library_with_prefix(lib_dir_s, "blas");

    let mut linked: Vec<&str> = Vec::new();
    if has_lapack {
        println!("cargo:rustc-link-lib=dylib=lapack");
        linked.push("lapack");
    }
    if has_blas {
        println!("cargo:rustc-link-lib=dylib=blas");
        linked.push("blas");
    }
    if !linked.is_empty() {
        emit_verbose_note(format!(
            "BLAS family linkage via {source_label}: openblas + {}.",
            linked.join(" + ")
        ));
    }
}

fn python_prefix_from_executable(raw: &str) -> Option<PathBuf> {
    let executable = Path::new(raw);
    let bin_dir = executable.parent()?;
    let dir_name = bin_dir.file_name()?.to_string_lossy().to_ascii_lowercase();
    if matches!(dir_name.as_str(), "bin" | "scripts") {
        Some(bin_dir.parent()?.to_path_buf())
    } else {
        // Windows conda Python is commonly <prefix>/python.exe, while venv
        // Python can be <prefix>/Scripts/python.exe.
        Some(bin_dir.to_path_buf())
    }
}

fn configure_openblas_from_python_env() -> bool {
    for variable in ["PYO3_PYTHON", "PYTHON_SYS_EXECUTABLE"] {
        let Some(raw) = env_value(variable) else {
            continue;
        };
        let Some(prefix) = python_prefix_from_executable(&raw) else {
            continue;
        };
        let lib_dir = prefix.join("lib");
        let lib_dir_s = lib_dir.to_string_lossy().to_string();
        if configure_openblas_from_dir(&lib_dir_s, variable) {
            let include_dir = prefix.join("include");
            if include_dir.exists() {
                println!("cargo:include={}", include_dir.to_string_lossy());
            }
            return true;
        }
    }
    false
}

fn build_python_prefixes() -> Vec<PathBuf> {
    let mut prefixes = Vec::<PathBuf>::new();
    for variable in ["PYO3_PYTHON", "PYTHON_SYS_EXECUTABLE"] {
        let Some(raw) = env_value(variable) else {
            continue;
        };
        let Some(prefix) = python_prefix_from_executable(&raw) else {
            continue;
        };
        let resolved = fs::canonicalize(&prefix).unwrap_or(prefix);
        if !prefixes.iter().any(|candidate| candidate == &resolved) {
            prefixes.push(resolved);
        }
    }
    prefixes
}

fn conda_prefix_matches_build_python(prefix: &Path) -> bool {
    let python_prefixes = build_python_prefixes();
    if python_prefixes.is_empty() {
        // Plain Cargo/conda builds may not have a PyO3 interpreter variable;
        // in that case CONDA_PREFIX is the only available build environment.
        return true;
    }
    let resolved = fs::canonicalize(prefix).unwrap_or_else(|_| prefix.to_path_buf());
    python_prefixes
        .iter()
        .any(|candidate| candidate == &resolved)
}

fn emit_bed_decode_simd_defaults() {
    println!("cargo:rerun-if-env-changed=JANUSX_BED_DECODE_SIMD_DEFAULT");
    println!("cargo:rerun-if-env-changed=JANUSX_BED_SUBSET_SIMD_DEFAULT");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let simd_cap = match target_arch.as_str() {
        "x86" | "x86_64" => Some("AVX2"),
        "aarch64" => Some("NEON"),
        _ => None,
    };

    let full_default = env_value("JANUSX_BED_DECODE_SIMD_DEFAULT")
        .as_deref()
        .and_then(parse_boolish)
        .unwrap_or(simd_cap.is_some());
    let subset_default = env_value("JANUSX_BED_SUBSET_SIMD_DEFAULT")
        .as_deref()
        .and_then(parse_boolish)
        .unwrap_or(simd_cap.is_some());

    println!(
        "cargo:rustc-env=JANUSX_BED_DECODE_SIMD_DEFAULT={}",
        if full_default { "1" } else { "0" }
    );
    println!(
        "cargo:rustc-env=JANUSX_BED_SUBSET_SIMD_DEFAULT={}",
        if subset_default { "1" } else { "0" }
    );

    if let Some(kind) = simd_cap {
        emit_verbose_note(format!(
            "JanusX BED decode runtime SIMD compiled in ({kind}); full-row default={}, subset default={}. Override with JX_BED_DECODE_SIMD / JX_BED_SUBSET_SIMD.",
            if full_default { "on" } else { "off" },
            if subset_default { "on" } else { "off" }
        ));
    }
}

fn configure_openblas_from_dir(lib_dir_s: &str, source_label: &str) -> bool {
    if lib_dir_s.trim().is_empty() || !Path::new(lib_dir_s).exists() {
        return false;
    }

    let has_win_libopenblas = Path::new(lib_dir_s).join("libopenblas.lib").exists()
        || Path::new(lib_dir_s).join("libopenblas.dll.a").exists()
        || Path::new(lib_dir_s).join("libopenblas.a").exists()
        || Path::new(lib_dir_s).join("libopenblas.dll").exists();
    let has_win_openblas = Path::new(lib_dir_s).join("openblas.lib").exists()
        || Path::new(lib_dir_s).join("openblas.dll.a").exists()
        || Path::new(lib_dir_s).join("openblas.a").exists()
        || Path::new(lib_dir_s).join("openblas.dll").exists();

    // Conda/macOS can expose versioned soname only (e.g. libopenblas.0.dylib)
    // without a generic libopenblas.dylib symlink.
    let has_generic = Path::new(lib_dir_s).join("libopenblas.dylib").exists()
        || Path::new(lib_dir_s).join("libopenblas.so").exists()
        || Path::new(lib_dir_s).join("libopenblas.a").exists()
        // Windows (vcpkg/conda) layouts.
        || has_win_libopenblas
        || has_win_openblas;
    let has_versioned = Path::new(lib_dir_s).join("libopenblas.0.dylib").exists()
        || Path::new(lib_dir_s).join("libopenblas.so.0").exists();
    if !has_generic && !has_versioned {
        return false;
    }
    println!("cargo:rustc-link-search=native={lib_dir_s}");
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        // Ensure wheel-repair tools can resolve @rpath-linked dependencies
        // (e.g. libopenblas.0.dylib -> libiconv.2.dylib in conda environments).
        emit_rpath(lib_dir_s);
    }
    maybe_link_blas_family_from_dir(lib_dir_s, source_label);
    println!("cargo:rustc-cfg=jx_openblas_available");
    let has_win_lapack = has_library_with_prefix(lib_dir_s, "liblapack")
        || has_library_with_prefix(lib_dir_s, "lapack")
        || has_library_with_prefix(lib_dir_s, "lapacke");
    let has_win_openblas_lapack = windows_openblas_has_lapack_symbols(lib_dir_s);
    let mut lapack_available = !cfg!(target_os = "windows");
    if cfg!(target_os = "windows") {
        // Windows packages are heterogeneous:
        // - some ship separate lapack/lapacke import libs
        // - others embed dsyevd_/dsyevr_ directly inside openblas/libopenblas
        //   import libs / DLLs.
        // Treat either case as LAPACK-capable.
        lapack_available = has_win_lapack || has_win_openblas_lapack;
    }
    if env_flag("JANUSX_FORCE_OPENBLAS_LAPACK") {
        lapack_available = true;
    }
    if env_flag("JANUSX_DISABLE_OPENBLAS_LAPACK") {
        lapack_available = false;
    }
    if lapack_available {
        println!("cargo:rustc-cfg=jx_openblas_lapack_available");
    } else {
        emit_verbose_note(format!(
            "OpenBLAS detected via {source_label}, but LAPACK symbols are treated as unavailable."
        ));
    }
    if cfg!(target_os = "windows") && !has_windows_openblas_runtime_dll(lib_dir_s) {
        // Static-only layout (e.g. vcpkg *-windows-static-md): use static link kind
        // in Rust extern blocks to avoid unresolved __imp_* imports.
        println!("cargo:rustc-cfg=jx_openblas_static_link");
    }
    if cfg!(target_os = "windows") && has_win_openblas && !has_win_libopenblas {
        println!("cargo:rustc-cfg=jx_openblas_link_openblas_plain");
    }
    if !has_generic && has_versioned {
        println!("cargo:rustc-cfg=jx_openblas_link_openblas0");
        emit_verbose_note(format!(
            "OpenBLAS detected via {source_label} with versioned soname only; linking as openblas.0."
        ));
    } else {
        emit_verbose_note(format!(
            "OpenBLAS enabled via {source_label}; backend auto can use openblas."
        ));
    }
    true
}

fn emit_rpath(lib_dir_s: &str) {
    if !lib_dir_s.trim().is_empty() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_s}");
    }
}

fn configure_metal_bed2bit_backend() {
    println!("cargo:rustc-check-cfg=cfg(jx_metal_bed2bit)");
    println!("cargo:rerun-if-env-changed=JANUSX_DISABLE_METAL_BED2BIT");
    println!("cargo:rerun-if-changed=src/bed2bit_gpu/metal_bridge.mm");
    println!("cargo:rerun-if-changed=src/bed2bit_gpu/kernels.metal");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    if env_flag("JANUSX_DISABLE_METAL_BED2BIT") {
        emit_verbose_note("Metal bed2bit_gpu backend disabled by JANUSX_DISABLE_METAL_BED2BIT.");
        return;
    }

    cc::Build::new()
        .cpp(true)
        .file("src/bed2bit_gpu/metal_bridge.mm")
        .flag("-ObjC++")
        .flag("-std=c++17")
        .flag("-O3")
        .flag("-fobjc-arc")
        .compile("jx_metal_bed2bit");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Accelerate");
    println!("cargo:rustc-cfg=jx_metal_bed2bit");
    emit_verbose_note("Metal bed2bit_gpu backend compiled and linked.");
}

fn parse_cuda_version_dir_name(name: &str) -> Option<(u32, u32)> {
    let trimmed = name
        .trim()
        .trim_start_matches("cuda-")
        .trim_start_matches("CUDA-")
        .trim_start_matches('v')
        .trim_start_matches('V');
    let mut parts = trimmed.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts
        .next()
        .and_then(|p| {
            let digits: String = p.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u32>().ok()
        })
        .unwrap_or(0);
    Some((major, minor))
}

fn nvcc_exe_name(target_os: &str) -> &'static str {
    if target_os == "windows" {
        "nvcc.exe"
    } else {
        "nvcc"
    }
}

fn find_cuda_lib_dir(root: &Path, target_os: &str) -> Option<PathBuf> {
    let cands: Vec<PathBuf> = if target_os == "windows" {
        vec![
            root.join("lib").join("x64"),
            root.join("targets").join("x64").join("lib"),
            root.join("lib"),
        ]
    } else {
        let arch_target = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
            Ok("aarch64") => "sbsa-linux",
            _ => "x86_64-linux",
        };
        vec![
            root.join("lib64"),
            root.join("targets").join(arch_target).join("lib"),
            root.join("lib"),
        ]
    };
    let lib_markers: &[&str] = if target_os == "windows" {
        &["cudart_static.lib", "cudart.lib"]
    } else {
        &["libcudart_static.a", "libcudart.so"]
    };
    for cand in &cands {
        if cand.is_dir() && lib_markers.iter().any(|m| cand.join(m).is_file()) {
            return Some(cand.clone());
        }
    }
    None
}

fn find_cuda_include_dirs(root: &Path, target_os: &str) -> Vec<PathBuf> {
    let mut cands = vec![root.join("include"), root.join("include").join("cccl")];
    if target_os == "windows" {
        cands.push(root.join("targets").join("x64").join("include"));
    } else {
        let arch_target = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
            Ok("aarch64") => "sbsa-linux",
            _ => "x86_64-linux",
        };
        cands.push(root.join("targets").join(arch_target).join("include"));
    }
    let mut out = Vec::new();
    for p in cands {
        if p.is_dir() && !out.iter().any(|existing| existing == &p) {
            out.push(p);
        }
    }
    out
}

fn has_required_cuda_headers(root: &Path, target_os: &str) -> bool {
    let inc_dirs = find_cuda_include_dirs(root, target_os);
    if inc_dirs.is_empty() {
        return false;
    }
    ["cuda_runtime.h", "cuda_fp16.h", "cublas_v2.h"]
        .iter()
        .all(|hdr| inc_dirs.iter().any(|dir| dir.join(hdr).is_file()))
}

fn is_valid_cuda_root(root: &Path, target_os: &str) -> bool {
    root.join("bin").join(nvcc_exe_name(target_os)).is_file()
        && find_cuda_lib_dir(root, target_os).is_some()
        && has_required_cuda_headers(root, target_os)
}

fn find_all_nvcc_on_path(target_os: &str) -> Vec<PathBuf> {
    let exe = nvcc_exe_name(target_os);
    let mut out = Vec::new();
    let Some(path_var) = env::var_os("PATH") else {
        return out;
    };
    for dir in env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let cand = dir.join(exe);
        if cand.is_file() && !out.iter().any(|p| p == &cand) {
            out.push(cand);
        }
    }
    out
}

fn cuda_root_from_nvcc_path(nvcc: &Path) -> Option<PathBuf> {
    let bin_dir = nvcc.parent()?;
    let root = bin_dir.parent()?;
    if root.as_os_str().is_empty() {
        None
    } else {
        Some(root.to_path_buf())
    }
}

fn toolchain_from_nvcc_path(nvcc: &Path, target_os: &str) -> Option<(PathBuf, PathBuf)> {
    if !nvcc.is_file() {
        return None;
    }
    let mut cands = vec![nvcc.to_path_buf()];
    if let Ok(canon) = fs::canonicalize(nvcc) {
        if !cands.iter().any(|p| p == &canon) {
            cands.push(canon);
        }
    }
    for cand_nvcc in cands {
        if let Some(root) = cuda_root_from_nvcc_path(&cand_nvcc) {
            if find_cuda_lib_dir(&root, target_os).is_some()
                && has_required_cuda_headers(&root, target_os)
            {
                return Some((root, cand_nvcc));
            }
        }
    }
    None
}

fn find_cuda_toolchain(target_os: &str) -> Option<(PathBuf, PathBuf)> {
    let exe = nvcc_exe_name(target_os);
    // 1. Explicit CUDA root environment variables.
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDAToolkit_ROOT"] {
        if let Some(raw) = env_value(var) {
            let root = PathBuf::from(raw);
            if is_valid_cuda_root(&root, target_os) {
                let nvcc = root.join("bin").join(exe);
                return Some((root, nvcc));
            }
        }
    }
    // 2. Explicit NVCC environment variable (only if its derived toolkit root
    //    has both cudart and required headers).
    if let Some(raw) = env_value("NVCC") {
        let p = PathBuf::from(raw);
        if let Some(pair) = toolchain_from_nvcc_path(&p, target_os) {
            return Some(pair);
        }
    }
    // 3. Standard OS installation locations (sorted numerically descending,
    //    filtering out incomplete/uninstalled version directories).
    if target_os == "windows" {
        let mut bases = Vec::<PathBuf>::new();
        if let Some(pf) = env_value("ProgramFiles") {
            bases.push(
                PathBuf::from(pf)
                    .join("NVIDIA GPU Computing Toolkit")
                    .join("CUDA"),
            );
        }
        let default_base = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if !bases.iter().any(|b| b == &default_base) {
            bases.push(default_base);
        }
        let mut versioned: Vec<((u32, u32), PathBuf)> = Vec::new();
        for base in bases {
            let Ok(entries) = fs::read_dir(&base) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() || !is_valid_cuda_root(&path, target_os) {
                    continue;
                }
                let ver = entry
                    .file_name()
                    .to_str()
                    .and_then(parse_cuda_version_dir_name)
                    .unwrap_or((0, 0));
                versioned.push((ver, path));
            }
        }
        versioned.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        if let Some((_, latest)) = versioned.pop() {
            let nvcc = latest.join("bin").join(exe);
            return Some((latest, nvcc));
        }
    } else if target_os == "linux" {
        let default_link = PathBuf::from("/usr/local/cuda");
        if is_valid_cuda_root(&default_link, target_os) {
            let nvcc = default_link.join("bin").join(exe);
            return Some((default_link, nvcc));
        }
        if let Ok(entries) = fs::read_dir("/usr/local") {
            let mut versioned: Vec<((u32, u32), PathBuf)> = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                    continue;
                };
                if !name.starts_with("cuda-") {
                    continue;
                }
                if !is_valid_cuda_root(&path, target_os) {
                    continue;
                }
                let ver = parse_cuda_version_dir_name(&name).unwrap_or((0, 0));
                versioned.push((ver, path));
            }
            versioned.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            if let Some((_, latest)) = versioned.pop() {
                let nvcc = latest.join("bin").join(exe);
                return Some((latest, nvcc));
            }
        }
    }
    // 4. Active Python / Conda environments (e.g. conda-forge cuda-nvcc).
    let mut prefixes = build_python_prefixes();
    if let Some(conda_prefix) = env_value("CONDA_PREFIX").map(PathBuf::from) {
        let resolved = fs::canonicalize(&conda_prefix).unwrap_or(conda_prefix);
        if !prefixes.iter().any(|p| p == &resolved) {
            prefixes.push(resolved);
        }
    }
    for prefix in prefixes {
        let cand = if target_os == "windows" {
            prefix.join("Library")
        } else {
            prefix
        };
        if is_valid_cuda_root(&cand, target_os) {
            let nvcc = cand.join("bin").join(exe);
            return Some((cand, nvcc));
        }
    }
    // 5. Inspect every `nvcc` on PATH in order; skip incomplete installations
    //    and return the first complete (root, nvcc) pair.
    for nvcc_path in find_all_nvcc_on_path(target_os) {
        if let Some(pair) = toolchain_from_nvcc_path(&nvcc_path, target_os) {
            return Some(pair);
        }
    }
    None
}

fn parse_nvcc_version(nvcc: &Path) -> Option<(u32, u32)> {
    let out = std::process::Command::new(nvcc)
        .arg("--version")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let idx = text.find("release ")?;
    let rest = &text[idx + "release ".len()..];
    let ver = rest
        .split(|c: char| !c.is_ascii_digit() && c != '.')
        .next()?;
    let mut parts = ver.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    Some((major, minor))
}

fn find_windows_cuda_dll(cuda_root: Option<&Path>, prefix: &str) -> Option<String> {
    let root = cuda_root?;
    let pfx = prefix.to_ascii_lowercase();
    for dir in [root.join("bin"), root.join("bin").join("x64")] {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut matches: Vec<String> = entries
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|name| {
                let lower = name.to_ascii_lowercase();
                lower.starts_with(&pfx) && lower.ends_with(".dll")
            })
            .collect();
        matches.sort();
        if let Some(found) = matches.pop() {
            return Some(found);
        }
    }
    None
}

fn parse_msvc_toolset_version(name: &str) -> Option<(u32, u32, u32)> {
    let mut parts = name.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    let build = parts
        .next()
        .and_then(|p| p.parse::<u32>().ok())
        .unwrap_or(0);
    Some((major, minor, build))
}

fn msvc_toolset_from_cl_path(ccbin: &Path) -> Option<String> {
    let mut saw_msvc = false;
    for comp in ccbin.components() {
        let Some(name) = comp.as_os_str().to_str() else {
            continue;
        };
        if saw_msvc {
            if parse_msvc_toolset_version(name).is_some() {
                return Some(name.to_string());
            }
            return None;
        }
        if name.eq_ignore_ascii_case("MSVC") {
            saw_msvc = true;
        }
    }
    None
}

fn select_msvc_toolset_in_vs_install(
    install_path: &Path,
    requested_prefix: Option<&str>,
) -> Option<String> {
    let msvc_root = install_path.join("VC").join("Tools").join("MSVC");
    let Ok(entries) = fs::read_dir(&msvc_root) else {
        return None;
    };
    let mut candidates: Vec<((u32, u32, u32), String)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Some(ver) = parse_msvc_toolset_version(&name) else {
            continue;
        };
        let cl_exe = path.join("bin").join("Hostx64").join("x64").join("cl.exe");
        if !cl_exe.is_file() {
            continue;
        }
        if let Some(req) = requested_prefix {
            if name == req || name.starts_with(&format!("{req}.")) || name.starts_with(req) {
                candidates.push((ver, name));
            }
        } else {
            // Prefer CUDA 12.x-supported v143/v142 toolsets (14.2x..14.4x)
            // over VS 2026 v145 (14.50+) when installed side-by-side.
            if ver.0 == 14 && ver.1 < 50 {
                candidates.push((ver, name));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    candidates.pop().map(|(_, name)| name)
}

#[cfg(windows)]
fn capture_vcvars64_env(
    vcvars: &Path,
    vcvars_ver: Option<&str>,
) -> Option<(PathBuf, Vec<(String, String)>)> {
    use std::os::windows::process::CommandExt;

    if !vcvars.exists() {
        return None;
    }
    // `cmd.exe /C` strips the outer quotes when the command string contains
    // spaces or shell metacharacters, preserving the inner quotes around
    // `vcvars64.bat`. `raw_arg` prevents Rust from backslash-escaping quotes.
    let ver_arg = vcvars_ver
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| format!(" -vcvars_ver={v}"))
        .unwrap_or_default();
    let raw_cmd = format!(
        "\"call \"{}\"{} >NUL 2>&1 && set\"",
        vcvars.display(),
        ver_arg
    );
    let out = std::process::Command::new("cmd.exe")
        .args(["/D", "/E:ON", "/V:OFF", "/C"])
        .raw_arg(&raw_cmd)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut env_pairs: Vec<(String, String)> = Vec::new();
    let mut vc_tools_dir: Option<PathBuf> = None;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        if k.eq_ignore_ascii_case("PATH")
            || k.eq_ignore_ascii_case("INCLUDE")
            || k.eq_ignore_ascii_case("LIB")
            || k.eq_ignore_ascii_case("LIBPATH")
            || k.eq_ignore_ascii_case("VCToolsInstallDir")
            || k.eq_ignore_ascii_case("VCToolsVersion")
            || k.eq_ignore_ascii_case("WindowsSdkDir")
        {
            if k.eq_ignore_ascii_case("VCToolsInstallDir") {
                vc_tools_dir = Some(PathBuf::from(v.trim()));
            }
            env_pairs.push((k.to_string(), v.to_string()));
        }
    }
    let cl_exe = vc_tools_dir?
        .join("bin")
        .join("Hostx64")
        .join("x64")
        .join("cl.exe");
    if cl_exe.exists() {
        Some((cl_exe, env_pairs))
    } else {
        None
    }
}

#[cfg(not(windows))]
fn capture_vcvars64_env(
    _vcvars: &Path,
    _vcvars_ver: Option<&str>,
) -> Option<(PathBuf, Vec<(String, String)>)> {
    None
}

fn find_windows_vs_cuda_host(
    version_range: &str,
    requested_toolset: Option<&str>,
    allow_default_toolset: bool,
) -> Option<(PathBuf, Vec<(String, String)>)> {
    let vswhere =
        Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if !vswhere.exists() {
        return None;
    }
    let out = std::process::Command::new(vswhere)
        .args([
            "-version",
            version_range,
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let install_path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if install_path.is_empty() {
        return None;
    }
    let install_dir = PathBuf::from(&install_path);
    let vcvars = install_dir
        .join("VC")
        .join("Auxiliary")
        .join("Build")
        .join("vcvars64.bat");

    if let Some(toolset) = select_msvc_toolset_in_vs_install(&install_dir, requested_toolset) {
        if let Some(found) = capture_vcvars64_env(&vcvars, Some(&toolset)) {
            return Some(found);
        }
    }
    if requested_toolset.is_none() && allow_default_toolset {
        return capture_vcvars64_env(&vcvars, None);
    }
    None
}

fn find_vcvars_for_explicit_msvc(ccbin: &Path) -> Option<Vec<(String, String)>> {
    let explicit_ver = msvc_toolset_from_cl_path(ccbin);
    for ancestor in ccbin.ancestors() {
        if ancestor
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("VC"))
        {
            let vcvars = ancestor
                .join("Auxiliary")
                .join("Build")
                .join("vcvars64.bat");
            if let Some((_, env_pairs)) = capture_vcvars64_env(&vcvars, explicit_ver.as_deref()) {
                return Some(env_pairs);
            }
        }
    }
    None
}

fn configure_cuda_bed2bit_backend() {
    println!("cargo:rustc-check-cfg=cfg(jx_cuda_bed2bit)");
    println!("cargo:rerun-if-env-changed=JANUSX_DISABLE_CUDA_BED2BIT");
    println!("cargo:rerun-if-env-changed=JANUSX_REQUIRE_CUDA_BED2BIT");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDAToolkit_ROOT");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=JANUSX_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=JANUSX_CUDA_HOST_COMPILER");
    println!("cargo:rerun-if-env-changed=JANUSX_CUDA_MSVC_TOOLSET");
    println!("cargo:rerun-if-env-changed=CUDAHOSTCXX");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-changed=src/bed2bit_gpu/cuda_bridge.cu");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_os != "windows" && target_os != "linux" {
        return;
    }
    if target_os == "windows" && target_arch != "x86_64" {
        return;
    }
    if env_flag("JANUSX_DISABLE_CUDA_BED2BIT") {
        emit_verbose_note("CUDA bed2bit_gpu backend disabled by JANUSX_DISABLE_CUDA_BED2BIT.");
        return;
    }

    let require_cuda = env_flag("JANUSX_REQUIRE_CUDA_BED2BIT");
    let Some((cuda_root, nvcc)) = find_cuda_toolchain(&target_os) else {
        if require_cuda {
            panic!(
                "JANUSX_REQUIRE_CUDA_BED2BIT=1 but no complete CUDA Toolkit \
(nvcc + cudart + cuda_runtime.h/cuda_fp16.h/cublas_v2.h) was found. \
Install CUDA Toolkit or set CUDA_PATH / NVCC."
            );
        }
        emit_verbose_note("No complete CUDA Toolkit found; skipping CUDA bed2bit_gpu backend.");
        return;
    };

    let Some(cuda_lib_dir) = find_cuda_lib_dir(&cuda_root, &target_os) else {
        if require_cuda {
            panic!(
                "JANUSX_REQUIRE_CUDA_BED2BIT=1 but CUDA library directory (with cudart) \
was not found under {}.",
                cuda_root.display()
            );
        }
        emit_verbose_note(format!(
            "CUDA library directory (with cudart) not found under {}; \
skipping CUDA bed2bit_gpu backend.",
            cuda_root.display()
        ));
        return;
    };
    let cuda_root = Some(cuda_root);

    let has_cudart_static = if target_os == "windows" {
        cuda_lib_dir.join("cudart_static.lib").exists()
    } else {
        cuda_lib_dir.join("libcudart_static.a").exists()
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join(if target_os == "windows" {
        "jx_cuda_bed2bit.obj"
    } else {
        "jx_cuda_bed2bit.o"
    });

    let mut cmd = std::process::Command::new(&nvcc);
    cmd.arg("-c")
        .arg("src/bed2bit_gpu/cuda_bridge.cu")
        .arg("-o")
        .arg(&obj_path)
        .arg("-std=c++17")
        .arg("-O3")
        .arg("--use_fast_math");

    if has_cudart_static {
        cmd.arg("--cudart=static");
    }

    if let Some(root) = cuda_root.as_ref() {
        for inc in find_cuda_include_dirs(root, &target_os) {
            cmd.arg(format!("-I{}", inc.display()));
        }
    }

    if target_os == "windows" {
        if let Some(cublas_dll) = find_windows_cuda_dll(cuda_root.as_deref(), "cublas64_") {
            cmd.arg(format!("-DJX_CUDA_CUBLAS_DLL=\"{cublas_dll}\""));
        }
    }

    let nvcc_ver = parse_nvcc_version(&nvcc).unwrap_or((12, 0));
    if let Some(raw_archs) = env_value("JANUSX_CUDA_ARCHS") {
        if raw_archs.eq_ignore_ascii_case("native") {
            cmd.arg("-arch=native");
        } else {
            let mut last_arch: Option<String> = None;
            for tok in raw_archs.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
                let a = tok
                    .trim()
                    .trim_start_matches("sm_")
                    .trim_start_matches("compute_");
                if !a.is_empty() && a.chars().all(|c| c.is_ascii_digit()) {
                    cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
                    last_arch = Some(a.to_string());
                }
            }
            if let Some(a) = last_arch {
                cmd.arg(format!("-gencode=arch=compute_{a},code=compute_{a}"));
            }
        }
    } else if nvcc_ver >= (12, 8) {
        for a in ["75", "80", "86", "89", "90", "120"] {
            cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
        }
        cmd.arg("-gencode=arch=compute_120,code=compute_120");
    } else if nvcc_ver >= (12, 0) {
        for a in ["75", "80", "86", "89", "90"] {
            cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
        }
        cmd.arg("-gencode=arch=compute_90,code=compute_90");
    } else if nvcc_ver >= (11, 8) {
        for a in ["75", "80", "86", "89"] {
            cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
        }
        cmd.arg("-gencode=arch=compute_89,code=compute_89");
    } else if nvcc_ver >= (11, 1) {
        for a in ["75", "80", "86"] {
            cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
        }
        cmd.arg("-gencode=arch=compute_86,code=compute_86");
    } else {
        cmd.arg("-gencode=arch=compute_70,code=sm_70");
        cmd.arg("-gencode=arch=compute_70,code=compute_70");
    }

    let explicit_host_compiler = env_value("JANUSX_CUDA_HOST_COMPILER")
        .or_else(|| env_value("CUDAHOSTCXX"))
        .or_else(|| env_value("NVCC_CCBIN"));
    let requested_msvc_toolset = env_value("JANUSX_CUDA_MSVC_TOOLSET");
    let mut selected_host_compiler: Option<String> = None;
    let mut passed_allow_unsupported = false;

    if target_os == "windows" {
        cmd.arg("-Xcompiler").arg("/MD,/O2,/EHsc");
        if let Some(explicit) = explicit_host_compiler {
            let explicit_path = PathBuf::from(&explicit);
            selected_host_compiler = Some(explicit.clone());
            cmd.arg("-ccbin").arg(&explicit);
            if let Some(env_pairs) = find_vcvars_for_explicit_msvc(&explicit_path) {
                for (k, v) in env_pairs {
                    cmd.env(k, v);
                }
            }
        } else if let Some((cl_path, env_pairs)) = {
            let req = requested_msvc_toolset.as_deref();
            // Pass 1: prefer a CUDA-supported v143/v142 toolset (14.2x..14.4x,
            // or explicitly requested JANUSX_CUDA_MSVC_TOOLSET) across VS 2022,
            // VS 2026 side-by-side v143 components, and VS 2019.
            let pinned = find_windows_vs_cuda_host("[17.0,18.0)", req, false)
                .or_else(|| find_windows_vs_cuda_host("[18.0,19.0)", req, false))
                .or_else(|| find_windows_vs_cuda_host("[16.0,17.0)", req, false));
            // Pass 2: if no toolset was explicitly pinned, fall back to the
            // default VS toolset.
            if pinned.is_some() || req.is_some() {
                pinned
            } else {
                find_windows_vs_cuda_host("[17.0,18.0)", None, true)
                    .or_else(|| find_windows_vs_cuda_host("[18.0,19.0)", None, true))
                    .or_else(|| find_windows_vs_cuda_host("[16.0,17.0)", None, true))
            }
        } {
            selected_host_compiler = Some(cl_path.display().to_string());
            cmd.arg("-ccbin").arg(&cl_path);
            for (k, v) in env_pairs {
                cmd.env(k, v);
            }
        } else if let Some(req) = requested_msvc_toolset.as_deref() {
            if require_cuda {
                panic!(
                    "JANUSX_CUDA_MSVC_TOOLSET={req} was requested but no matching MSVC toolset was found via vswhere."
                );
            }
            println!(
                "cargo:warning=JANUSX_CUDA_MSVC_TOOLSET={req} not found; skipping CUDA bed2bit_gpu backend."
            );
            return;
        } else {
            let target =
                env::var("TARGET").unwrap_or_else(|_| "x86_64-pc-windows-msvc".to_string());
            if let Some(tool) = cc::windows_registry::find_tool(&target, "cl.exe") {
                selected_host_compiler = Some(tool.path().display().to_string());
                cmd.arg("-ccbin").arg(tool.path());
                for (k, v) in tool.env() {
                    cmd.env(k, v);
                }
            }
        }
        // Match MSVC toolset minor ceilings in CUDA crt/host_config.h:
        // CUDA 11.6..12.4 rejects MSVC 14.40+ (_MSC_VER >= 1940),
        // CUDA 12.5..13.1 rejects MSVC 14.50+ (_MSC_VER >= 1950),
        // CUDA 13.2+ supports MSVC 14.5x.
        let max_supported_msvc_minor = if nvcc_ver >= (13, 2) {
            60
        } else if nvcc_ver >= (12, 5) {
            50
        } else if nvcc_ver >= (11, 6) {
            40
        } else {
            0
        };
        let is_supported_msvc = selected_host_compiler
            .as_deref()
            .and_then(|p| msvc_toolset_from_cl_path(Path::new(p)))
            .and_then(|v| parse_msvc_toolset_version(&v))
            .is_some_and(|(maj, min, _)| maj == 14 && min < max_supported_msvc_minor);
        if !is_supported_msvc {
            cmd.arg("-allow-unsupported-compiler");
            passed_allow_unsupported = true;
        }
    } else {
        cmd.arg("-Xcompiler").arg("-fPIC,-O3");
        if let Some(explicit) = explicit_host_compiler {
            selected_host_compiler = Some(explicit.clone());
            cmd.arg("-ccbin").arg(&explicit);
        }
    }

    let host_compiler_desc = selected_host_compiler
        .as_deref()
        .unwrap_or("<nvcc default>");
    let mut output = cmd.output().unwrap_or_else(|e| {
        panic!(
            "Failed to execute nvcc ({}, host compiler {}): {e}",
            nvcc.display(),
            host_compiler_desc
        );
    });
    if target_os == "windows" && !output.status.success() && !passed_allow_unsupported {
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
        .to_ascii_lowercase();
        if combined.contains("unsupported microsoft visual studio") {
            cmd.arg("-allow-unsupported-compiler");
            output = cmd.output().unwrap_or_else(|e| {
                panic!(
                    "Failed to execute nvcc ({}, host compiler {}): {e}",
                    nvcc.display(),
                    host_compiler_desc
                );
            });
        }
    }
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if require_cuda {
            panic!(
                "nvcc failed to compile src/bed2bit_gpu/cuda_bridge.cu (status {:?}, nvcc={}, host_compiler={}). \
Set JANUSX_CUDA_HOST_COMPILER to a CUDA-supported compiler (e.g. VS 2022 cl.exe).\nstdout:\n{stdout}\nstderr:\n{stderr}",
                output.status.code(),
                nvcc.display(),
                host_compiler_desc
            );
        }
        let err_summary = stderr
            .lines()
            .chain(stdout.lines())
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("unknown nvcc error");
        println!(
            "cargo:warning=nvcc failed to compile CUDA bed2bit_gpu backend (nvcc={}, host_compiler={}, falling back to CPU; set JANUSX_CUDA_HOST_COMPILER to override): {}",
            nvcc.display(),
            host_compiler_desc,
            err_summary
        );
        return;
    }

    cc::Build::new()
        .object(&obj_path)
        .compile("jx_cuda_bed2bit");

    let lib_dir_s = cuda_lib_dir.to_string_lossy().to_string();
    println!("cargo:rustc-link-search=native={lib_dir_s}");
    if target_os == "linux" {
        if !has_cudart_static {
            emit_rpath(&lib_dir_s);
        }
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    if has_cudart_static {
        println!("cargo:rustc-link-lib=static=cudart_static");
        if target_os == "linux" {
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=rt");
            println!("cargo:rustc-link-lib=dylib=pthread");
        }
    } else {
        println!("cargo:rustc-link-lib=dylib=cudart");
    }
    // cuBLAS is loaded dynamically at runtime inside cuda_bridge.cu so wheels
    // remain importable and fall back to CPU cleanly when CUDA Toolkit DLLs/.so
    // are absent from the runtime environment.
    println!("cargo:rustc-cfg=jx_cuda_bed2bit");
    emit_verbose_note(format!(
        "CUDA bed2bit_gpu backend compiled with {} (host_compiler={}, cudart_static={}) and linked from {}.",
        nvcc.display(),
        host_compiler_desc,
        has_cudart_static,
        lib_dir_s
    ));
}

fn configure_ascend_bed2bit_backend() {
    println!("cargo:rustc-check-cfg=cfg(jx_ascend_bed2bit)");
    println!("cargo:rerun-if-env-changed=JANUSX_DISABLE_ASCEND_BED2BIT");
    println!("cargo:rerun-if-changed=src/bed2bit_gpu/ascend_bridge.cpp");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    if env_flag("JANUSX_DISABLE_ASCEND_BED2BIT") {
        emit_verbose_note(
            "Ascend NPU bed2bit_gpu backend disabled by JANUSX_DISABLE_ASCEND_BED2BIT.",
        );
        return;
    }

    // Zero compile-time CANN dependency: ascend_bridge.cpp dynamically loads
    // libascendcl.so + libnnopbase.so + libopapi.so via dlopen at runtime.
    cc::Build::new()
        .cpp(true)
        .file("src/bed2bit_gpu/ascend_bridge.cpp")
        .flag("-std=c++17")
        .flag("-O3")
        .flag("-fPIC")
        .compile("jx_ascend_bed2bit");

    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-cfg=jx_ascend_bed2bit");
    emit_verbose_note(
        "Ascend NPU bed2bit_gpu backend compiled (runtime dlopen for CANN/AscendCL/aclnn).",
    );
}

fn git_output_in(dir: &Path, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn is_own_git_repo(manifest_dir: &Path) -> bool {
    let Some(top) = git_output_in(manifest_dir, &["rev-parse", "--show-toplevel"]) else {
        return false;
    };
    match (fs::canonicalize(manifest_dir), fs::canonicalize(Path::new(&top))) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn is_valid_calendar_date(year: u32, month: u32, day: u32) -> bool {
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) || day == 0 {
        return false;
    }
    let leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    day <= max_day
}

fn normalize_build_date(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains("$Format:")
        || trimmed.eq_ignore_ascii_case("unknown")
    {
        return None;
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() != 10 {
        return None;
    }
    if !(bytes[0..4].iter().all(|b| b.is_ascii_digit())
        && bytes[4] == b'-'
        && bytes[5..7].iter().all(|b| b.is_ascii_digit())
        && bytes[7] == b'-'
        && bytes[8..10].iter().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let year: u32 = trimmed[0..4].parse().ok()?;
    let month: u32 = trimmed[5..7].parse().ok()?;
    let day: u32 = trimmed[8..10].parse().ok()?;
    if !is_valid_calendar_date(year, month, day) {
        return None;
    }
    Some(trimmed.to_string())
}

fn normalize_git_hash(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains("$Format:")
        || trimmed.eq_ignore_ascii_case("unknown")
    {
        return None;
    }
    if (7..=40).contains(&trimmed.len()) && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trimmed[..7].to_ascii_lowercase())
    } else {
        None
    }
}

fn read_cargo_metadata_build_info(manifest_dir: &Path) -> Option<(String, String)> {
    let path = manifest_dir.join("Cargo.toml");
    let content = fs::read_to_string(&path).ok()?;
    let mut in_section = false;
    let mut date: Option<String> = None;
    let mut hash: Option<String> = None;
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_section = line == "[package.metadata.janusx]";
            continue;
        }
        if !in_section {
            continue;
        }
        let Some((key, val_raw)) = line.split_once('=') else {
            continue;
        };
        let val = val_raw.split('#').next().unwrap_or("").trim();
        let unquoted = val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(val);
        match key.trim() {
            "build_date" => date = normalize_build_date(unquoted),
            "git_hash" => hash = normalize_git_hash(unquoted),
            _ => {}
        }
    }
    match (date, hash) {
        (Some(d), Some(h)) => Some((d, h)),
        _ => None,
    }
}

fn resolve_git_head_build_info(manifest_dir: &Path) -> Option<(String, String)> {
    if !is_own_git_repo(manifest_dir) {
        return None;
    }
    let date = git_output_in(manifest_dir, &["log", "-1", "--format=%cs"])
        .and_then(|v| normalize_build_date(&v))?;
    let hash = git_output_in(manifest_dir, &["rev-parse", "HEAD"])
        .and_then(|v| normalize_git_hash(&v))?;
    Some((date, hash))
}

fn emit_git_rerun_hints(manifest_dir: &Path) {
    if !is_own_git_repo(manifest_dir) {
        return;
    }
    let git_dir = manifest_dir.join(".git");
    let head = git_dir.join("HEAD");
    if !head.is_file() {
        return;
    }
    println!("cargo:rerun-if-changed={}", head.display());
    if let Ok(content) = fs::read_to_string(&head) {
        if let Some(rel_ref) = content.trim().strip_prefix("ref:") {
            let rel_ref = rel_ref.trim();
            if !rel_ref.is_empty() {
                let ref_path = git_dir.join(rel_ref);
                if ref_path.is_file() {
                    println!("cargo:rerun-if-changed={}", ref_path.display());
                }
            }
        }
    }
    let packed_refs = git_dir.join("packed-refs");
    if packed_refs.is_file() {
        println!("cargo:rerun-if-changed={}", packed_refs.display());
    }
}

fn emit_build_metadata() {
    println!("cargo:rerun-if-env-changed=JX_BUILD_DATE");
    println!("cargo:rerun-if-env-changed=JX_BUILD_GIT_HASH");
    println!("cargo:rerun-if-changed=Cargo.toml");

    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    emit_git_rerun_hints(&manifest_dir);

    // Atomic source-pair priority (never mixes date from one source with hash from another):
    //   1) Explicit env vars (both JX_BUILD_DATE and JX_BUILD_GIT_HASH must be valid)
    //   2) Valid own Git repository HEAD (rev-parse --show-toplevel == CARGO_MANIFEST_DIR)
    //   3) Embedded [package.metadata.janusx] in Cargo.toml (git archive export-subst / sdist)
    //   4) Explicit ("unknown", "unknown") marker with cargo:warning
    let env_date_raw = env_value("JX_BUILD_DATE");
    let env_hash_raw = env_value("JX_BUILD_GIT_HASH");
    let resolved = if env_date_raw.is_some() || env_hash_raw.is_some() {
        match (
            env_date_raw.as_deref().and_then(normalize_build_date),
            env_hash_raw.as_deref().and_then(normalize_git_hash),
        ) {
            (Some(d), Some(h)) => Some((d, h)),
            _ => {
                println!(
                    "cargo:warning=Partial or invalid JX_BUILD_DATE/JX_BUILD_GIT_HASH env override; \
                     ignoring env override to avoid mixing metadata sources"
                );
                None
            }
        }
    } else {
        None
    }
    .or_else(|| resolve_git_head_build_info(&manifest_dir))
    .or_else(|| read_cargo_metadata_build_info(&manifest_dir));

    let (build_date, git_hash) = match resolved {
        Some(pair) => pair,
        None => {
            println!(
                "cargo:warning=Build metadata could not be resolved from env, own git HEAD, \
                 or Cargo.toml [package.metadata.janusx]; embedding 'unknown'"
            );
            ("unknown".to_string(), "unknown".to_string())
        }
    };

    println!("cargo:rustc-env=JX_BUILD_DATE={build_date}");
    println!("cargo:rustc-env=JX_BUILD_GIT_HASH={git_hash}");
}

fn main() {
    emit_build_metadata();
    println!("cargo:rerun-if-env-changed=PYO3_BUILD_EXTENSION_MODULE");
    println!("cargo:rerun-if-env-changed=JANUSX_BUILD_VERBOSE");
    configure_macos_deployment_target();
    let build_extension_module = env_value("PYO3_BUILD_EXTENSION_MODULE")
        .as_deref()
        .and_then(parse_boolish)
        .unwrap_or(false);
    if build_extension_module {
        pyo3_build_config::add_extension_module_link_args();
    } else if pyo3_build_config::get()
        .python_framework_prefix
        .as_deref()
        .is_some_and(|prefix| !prefix.trim().is_empty())
    {
        pyo3_build_config::add_python_framework_link_args();
    }

    emit_bed_decode_simd_defaults();
    configure_metal_bed2bit_backend();
    configure_cuda_bed2bit_backend();
    configure_ascend_bed2bit_backend();

    // Allow conditional compilation checks for our custom cfg.
    println!("cargo:rustc-check-cfg=cfg(jx_openblas_available)");
    println!("cargo:rustc-check-cfg=cfg(jx_openblas_link_openblas0)");
    println!("cargo:rustc-check-cfg=cfg(jx_openblas_link_openblas_plain)");
    println!("cargo:rustc-check-cfg=cfg(jx_openblas_static_link)");
    println!("cargo:rustc-check-cfg=cfg(jx_openblas_lapack_available)");
    println!("cargo:rustc-check-cfg=cfg(jx_blas_available)");
    println!("cargo:rerun-if-env-changed=JANUSX_REQUIRE_OPENBLAS");
    println!("cargo:rerun-if-env-changed=OPENBLAS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=OPENBLAS_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=BLAS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    println!("cargo:rerun-if-env-changed=PYTHON_SYS_EXECUTABLE");
    println!("cargo:rerun-if-env-changed=LIBRARY_LIB");
    println!("cargo:rerun-if-env-changed=LIBRARY_PREFIX");
    println!("cargo:rerun-if-env-changed=JANUSX_LINK_BLAS_FAMILY");
    println!("cargo:rerun-if-env-changed=JANUSX_ALLOW_RUST_BLAS_FALLBACK");
    println!("cargo:rerun-if-env-changed=JANUSX_FORCE_OPENBLAS_LAPACK");
    println!("cargo:rerun-if-env-changed=JANUSX_DISABLE_OPENBLAS_LAPACK");
    println!("cargo:rerun-if-env-changed=JANUSX_MACOS_PREFER_ACCELERATE");
    let openblas_feature_enabled = env::var_os("CARGO_FEATURE_BLAS_OPENBLAS").is_some();
    let allow_rust_fallback = env_flag("JANUSX_ALLOW_RUST_BLAS_FALLBACK");
    let require_openblas = env_flag("JANUSX_REQUIRE_OPENBLAS")
        || (cfg!(target_os = "linux") && openblas_feature_enabled && !allow_rust_fallback);

    // Only probe OpenBLAS when user explicitly enabled the feature.
    if env::var_os("CARGO_FEATURE_BLAS_OPENBLAS").is_none() {
        if require_openblas {
            panic!(
                "JANUSX_REQUIRE_OPENBLAS=1 but feature `blas-openblas` is not enabled. \
Enable default features or pass --features blas-openblas."
            );
        }
        if cfg!(target_os = "linux") {
            if let Some(lib_dir) = env::var_os("BLAS_LIB_DIR") {
                let lib_dir_s = lib_dir.to_string_lossy().to_string();
                if !lib_dir_s.trim().is_empty() && Path::new(&lib_dir_s).exists() {
                    println!("cargo:rustc-link-search=native={lib_dir_s}");
                    emit_rpath(&lib_dir_s);
                    println!("cargo:rustc-cfg=jx_blas_available");
                    emit_verbose_note("BLAS enabled via BLAS_LIB_DIR.");
                    return;
                }
            }
            if pkg_config::Config::new()
                .cargo_metadata(true)
                .probe("blas")
                .is_ok()
            {
                println!("cargo:rustc-cfg=jx_blas_available");
                emit_verbose_note("BLAS detected by pkg-config.");
            } else {
                println!(
                    "cargo:warning=No BLAS/OpenBLAS detected on Linux; falling back to pure Rust SGEMM."
                );
            }
        }
        return;
    }

    if should_prefer_accelerate_on_macos(require_openblas) {
        emit_verbose_note(
            "macOS build: prefer Accelerate backend by default (set JANUSX_MACOS_PREFER_ACCELERATE=0 or JANUSX_REQUIRE_OPENBLAS=1 to enable OpenBLAS probing).",
        );
        return;
    }

    // Manual override via environment (useful for conda/local installs).
    // - OPENBLAS_LIB_DIR: directory containing libopenblas.*
    // - OPENBLAS_INCLUDE_DIR: optional include dir
    if let Some(lib_dir) = env::var_os("OPENBLAS_LIB_DIR") {
        let lib_dir_s = lib_dir.to_string_lossy().to_string();
        if configure_openblas_from_dir(&lib_dir_s, "OPENBLAS_LIB_DIR") {
            if let Some(include_dir) = env::var_os("OPENBLAS_INCLUDE_DIR") {
                let include_dir_s = include_dir.to_string_lossy().to_string();
                if Path::new(&include_dir_s).exists() {
                    println!("cargo:include={include_dir_s}");
                }
            }
            return;
        }
    }

    // Prefer the Python interpreter selected by maturin/PyO3 before consulting
    // CONDA_PREFIX, which a caller can inherit from a different environment.
    if configure_openblas_from_python_env() {
        return;
    }

    // Conda environments may provide OpenBLAS without pkg-config metadata.
    // On Windows, libraries are usually in %CONDA_PREFIX%/Library/lib.
    if let Some(conda_prefix) = env::var_os("CONDA_PREFIX")
        .map(PathBuf::from)
        .filter(|prefix| conda_prefix_matches_build_python(prefix))
    {
        let mut candidates: Vec<(String, String)> = Vec::new();
        let p = conda_prefix.as_path();
        candidates.push((
            p.join("lib").to_string_lossy().to_string(),
            "CONDA_PREFIX/lib".to_string(),
        ));
        candidates.push((
            p.join("Library").join("lib").to_string_lossy().to_string(),
            "CONDA_PREFIX/Library/lib".to_string(),
        ));
        for (lib_dir_s, label) in candidates {
            if configure_openblas_from_dir(&lib_dir_s, &label) {
                let conda_inc = if label.contains("Library") {
                    Path::new(&conda_prefix).join("Library").join("include")
                } else {
                    Path::new(&conda_prefix).join("include")
                };
                if conda_inc.exists() {
                    println!("cargo:include={}", conda_inc.to_string_lossy());
                }
                return;
            }
        }
    }

    // Windows conda-build style helper envs.
    if let Some(library_lib) = env::var_os("LIBRARY_LIB") {
        let library_lib_s = library_lib.to_string_lossy().to_string();
        if configure_openblas_from_dir(&library_lib_s, "LIBRARY_LIB") {
            if let Some(library_prefix) = env::var_os("LIBRARY_PREFIX") {
                let inc = Path::new(&library_prefix).join("include");
                if inc.exists() {
                    println!("cargo:include={}", inc.to_string_lossy());
                }
            }
            return;
        }
    }

    // Try pkg-config discovery.
    match pkg_config::Config::new()
        .cargo_metadata(true)
        .probe("openblas")
    {
        Ok(_) => {
            println!("cargo:rustc-cfg=jx_openblas_available");
            let mut lapack_available = !cfg!(target_os = "windows");
            if env_flag("JANUSX_FORCE_OPENBLAS_LAPACK") {
                lapack_available = true;
            }
            if env_flag("JANUSX_DISABLE_OPENBLAS_LAPACK") {
                lapack_available = false;
            }
            if lapack_available {
                println!("cargo:rustc-cfg=jx_openblas_lapack_available");
            } else {
                emit_verbose_note(
                    "OpenBLAS detected by pkg-config, but LAPACK symbols are treated as unavailable.",
                );
            }
            emit_verbose_note("OpenBLAS detected by pkg-config.");
        }
        Err(err) => {
            if require_openblas {
                panic!(
                    "JANUSX_REQUIRE_OPENBLAS=1 but OpenBLAS was not detected ({err}). \
Set OPENBLAS_LIB_DIR/OPENBLAS_INCLUDE_DIR or install OpenBLAS + pkg-config metadata."
                );
            }
            if cfg!(target_os = "linux") {
                if let Some(lib_dir) = env::var_os("BLAS_LIB_DIR") {
                    let lib_dir_s = lib_dir.to_string_lossy().to_string();
                    if !lib_dir_s.trim().is_empty() && Path::new(&lib_dir_s).exists() {
                        println!("cargo:rustc-link-search=native={lib_dir_s}");
                        emit_rpath(&lib_dir_s);
                        println!("cargo:rustc-cfg=jx_blas_available");
                        println!(
                            "cargo:warning=OpenBLAS feature requested but library not found ({err}); \
falling back to BLAS via BLAS_LIB_DIR."
                        );
                        return;
                    }
                }
                match pkg_config::Config::new().cargo_metadata(true).probe("blas") {
                    Ok(_) => {
                        println!("cargo:rustc-cfg=jx_blas_available");
                        println!(
                            "cargo:warning=OpenBLAS feature requested but library not found ({err}); \
falling back to pkg-config BLAS."
                        );
                    }
                    Err(blas_err) => {
                        println!(
                            "cargo:warning=OpenBLAS feature requested but library not found ({err}); \
BLAS also unavailable ({blas_err}); falling back to pure Rust SGEMM."
                        );
                    }
                }
            } else {
                println!(
                    "cargo:warning=OpenBLAS feature requested but library not found ({err}); \
falling back to platform backend."
                );
            }
        }
    }
}
