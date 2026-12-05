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
    println!("cargo:rustc-cfg=jx_metal_bed2bit");
    emit_verbose_note("Metal bed2bit_gpu backend compiled and linked.");
}

fn find_cuda_root(target_os: &str) -> Option<PathBuf> {
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDAToolkit_ROOT"] {
        if let Some(raw) = env_value(var) {
            let p = PathBuf::from(raw);
            if p.exists() {
                return Some(p);
            }
        }
    }
    if target_os == "windows" {
        let base = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = fs::read_dir(base) {
            let mut versions: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            versions.sort();
            if let Some(latest) = versions.pop() {
                return Some(latest);
            }
        }
    } else if target_os == "linux" {
        let p = PathBuf::from("/usr/local/cuda");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn find_nvcc(cuda_root: Option<&Path>, target_os: &str) -> Option<PathBuf> {
    if let Some(raw) = env_value("NVCC") {
        let p = PathBuf::from(raw);
        if p.exists() {
            return Some(p);
        }
    }
    let exe = if target_os == "windows" {
        "nvcc.exe"
    } else {
        "nvcc"
    };
    if let Some(root) = cuda_root {
        let cand = root.join("bin").join(exe);
        if cand.exists() {
            return Some(cand);
        }
    }
    if std::process::Command::new(exe)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return Some(PathBuf::from(exe));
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

#[cfg(windows)]
fn capture_vcvars64_env(vcvars: &Path) -> Option<(PathBuf, Vec<(String, String)>)> {
    use std::os::windows::process::CommandExt;

    if !vcvars.exists() {
        return None;
    }
    // `cmd.exe /C` strips the outer quotes when the command string contains
    // spaces or shell metacharacters, preserving the inner quotes around
    // `vcvars64.bat`. `raw_arg` prevents Rust from backslash-escaping quotes.
    let raw_cmd = format!("\"call \"{}\" >NUL 2>&1 && set\"", vcvars.display());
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
fn capture_vcvars64_env(_vcvars: &Path) -> Option<(PathBuf, Vec<(String, String)>)> {
    None
}

fn find_windows_vs_cuda_host(version_range: &str) -> Option<(PathBuf, Vec<(String, String)>)> {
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
    let vcvars = PathBuf::from(&install_path)
        .join("VC")
        .join("Auxiliary")
        .join("Build")
        .join("vcvars64.bat");
    capture_vcvars64_env(&vcvars)
}

fn find_vcvars_for_explicit_msvc(ccbin: &Path) -> Option<Vec<(String, String)>> {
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
            if let Some((_, env_pairs)) = capture_vcvars64_env(&vcvars) {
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
    println!("cargo:rerun-if-env-changed=CUDAHOSTCXX");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
    println!("cargo:rerun-if-changed=src/bed2bit_gpu/cuda_bridge.cu");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" && target_os != "linux" {
        return;
    }
    if env_flag("JANUSX_DISABLE_CUDA_BED2BIT") {
        emit_verbose_note("CUDA bed2bit_gpu backend disabled by JANUSX_DISABLE_CUDA_BED2BIT.");
        return;
    }

    let require_cuda = env_flag("JANUSX_REQUIRE_CUDA_BED2BIT");
    let cuda_root = find_cuda_root(&target_os);
    let Some(nvcc) = find_nvcc(cuda_root.as_deref(), &target_os) else {
        if require_cuda {
            panic!(
                "JANUSX_REQUIRE_CUDA_BED2BIT=1 but `nvcc` was not found. \
Install CUDA Toolkit or set CUDA_PATH / NVCC."
            );
        }
        emit_verbose_note("nvcc not found; skipping CUDA bed2bit_gpu backend.");
        return;
    };

    let cuda_root = cuda_root.or_else(|| {
        nvcc.parent()
            .and_then(|bin| bin.parent())
            .map(Path::to_path_buf)
    });
    let cuda_lib_dir = cuda_root.as_ref().and_then(|root| {
        let cands: Vec<PathBuf> = if target_os == "windows" {
            vec![root.join("lib").join("x64"), root.join("lib")]
        } else {
            vec![root.join("lib64"), root.join("lib")]
        };
        cands.into_iter().find(|p| p.exists())
    });
    let Some(cuda_lib_dir) = cuda_lib_dir else {
        if require_cuda {
            panic!("JANUSX_REQUIRE_CUDA_BED2BIT=1 but CUDA library directory was not found.");
        }
        emit_verbose_note("CUDA library directory not found; skipping CUDA bed2bit_gpu backend.");
        return;
    };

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
        let inc = root.join("include");
        if inc.exists() {
            cmd.arg(format!("-I{}", inc.display()));
        }
    }

    if target_os == "windows" {
        if let Some(cublas_dll) = find_windows_cuda_dll(cuda_root.as_deref(), "cublas64_") {
            cmd.arg(format!("-DJX_CUDA_CUBLAS_DLL=\"{cublas_dll}\""));
        }
    }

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
    } else {
        let ver = parse_nvcc_version(&nvcc).unwrap_or((12, 0));
        if ver >= (12, 8) {
            for a in ["75", "80", "86", "89", "120"] {
                cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
            }
            cmd.arg("-gencode=arch=compute_120,code=compute_120");
        } else if ver >= (11, 8) {
            for a in ["75", "80", "86", "89"] {
                cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
            }
            cmd.arg("-gencode=arch=compute_89,code=compute_89");
        } else if ver >= (11, 1) {
            for a in ["75", "80", "86"] {
                cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
            }
            cmd.arg("-gencode=arch=compute_86,code=compute_86");
        } else {
            cmd.arg("-gencode=arch=compute_70,code=sm_70");
            cmd.arg("-gencode=arch=compute_70,code=compute_70");
        }
    }

    let explicit_host_compiler = env_value("JANUSX_CUDA_HOST_COMPILER")
        .or_else(|| env_value("CUDAHOSTCXX"))
        .or_else(|| env_value("NVCC_CCBIN"));
    let mut selected_host_compiler: Option<String> = None;

    if target_os == "windows" {
        cmd.arg("-allow-unsupported-compiler");
        cmd.arg("-Xcompiler").arg("/MD,/O2,/EHsc");
        if let Some(explicit) = explicit_host_compiler {
            let explicit_path = PathBuf::from(&explicit);
            selected_host_compiler = Some(explicit.clone());
            cmd.arg("-ccbin").arg(&explicit);
            if env::var_os("INCLUDE").is_none() {
                if let Some(env_pairs) = find_vcvars_for_explicit_msvc(&explicit_path) {
                    for (k, v) in env_pairs {
                        cmd.env(k, v);
                    }
                }
            }
        } else if let Some((cl_path, env_pairs)) = find_windows_vs_cuda_host("[17.0,18.0)")
            .or_else(|| find_windows_vs_cuda_host("[16.0,17.0)"))
        {
            selected_host_compiler = Some(cl_path.display().to_string());
            cmd.arg("-ccbin").arg(&cl_path);
            for (k, v) in env_pairs {
                cmd.env(k, v);
            }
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
    let output = cmd.output().unwrap_or_else(|e| {
        panic!(
            "Failed to execute nvcc ({}, host compiler {}): {e}",
            nvcc.display(),
            host_compiler_desc
        );
    });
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
        println!(
            "cargo:warning=nvcc failed to compile CUDA bed2bit_gpu backend (nvcc={}, host_compiler={}, falling back to CPU; set JANUSX_CUDA_HOST_COMPILER to override): {}",
            nvcc.display(),
            host_compiler_desc,
            stderr.lines().next().unwrap_or("unknown nvcc error")
        );
        return;
    }

    cc::Build::new()
        .object(&obj_path)
        .compile("jx_cuda_bed2bit");

    let lib_dir_s = cuda_lib_dir.to_string_lossy().to_string();
    println!("cargo:rustc-link-search=native={lib_dir_s}");
    if target_os == "linux" {
        emit_rpath(&lib_dir_s);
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

fn main() {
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
