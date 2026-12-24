//! Cross-platform 2-bit PLINK BED GPU/NPU acceleration abstraction.
//!
//! Computes:
//! - Forward: `Y(M, K) = Z_2bit(M, N) * V(N, K)`
//! - Fused Gram action: `Y(N, K) = Z_2bit(M, N)^T * (Z_2bit(M, N) * V(N, K))`
//!
//! directly from 2-bit packed PLINK BED bytes using per-SNP 4-entry float LUTs
//! (zero dense float genotype materialization on Metal/CUDA; pinned-slab Cube offload on Ascend).
//!
//! Backends:
//! - macOS (`cfg(jx_metal_bed2bit)`): Native Metal backend with `simdgroup_matrix` 8x8
//!   hardware matrix multiply + threadgroup SRAM tiling (`kernels.metal` + `metal_bridge.mm`).
//! - Windows/Linux (`cfg(jx_cuda_bed2bit)`): Native CUDA + cuBLAS backend with shared-memory
//!   register-tiled 2-bit kernels and Tensor Core GRM (`cuda_bridge.cu`).
//! - Linux (`cfg(jx_ascend_bed2bit)`): Runtime-dlopen Huawei Ascend NPU backend via AscendCL +
//!   `aclnn` Cube operators (`ascend_bridge.cpp`, zero compile-time CANN dependency).
//! - Other platforms: Clean no-op fallback.
//!
//! Runtime control via `JX_BED2BIT_GPU`:
//! - `auto` (default): use GPU/NPU when available and workload exceeds launch threshold.
//! - `metal` / `cuda` / `ascend` / `npu` / `cann`: force a specific backend (ignores size threshold).
//! - `gpu` / `on` / `1` / `force`: force any available backend (ignores size threshold).
//! - `off` / `0` / `cpu` / `false`: disable GPU/NPU and stay on CPU.

use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::{Arc, Mutex, OnceLock};

pyo3::create_exception!(
    janusx,
    Bed2BitGpuInitError,
    pyo3::exceptions::PyRuntimeError
);

/// Runtime selection mode for the 2-bit BED GPU/NPU backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Bed2BitGpuMode {
    Auto,
    Force,
    Off,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
enum PreferredBackend {
    Any,
    GlobalIndex(u32),
    Metal(Option<u32>),
    Cuda(Option<u32>),
    Ascend(Option<u32>),
}

fn raw_device_env() -> Option<String> {
    for var in ["JX_BED2BIT_GPU", "JX_DEVICE"] {
        if let Ok(raw) = std::env::var(var) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_ascii_lowercase());
            }
        }
    }
    None
}

fn parse_indexed_prefix(s: &str, prefix: &str) -> Option<u32> {
    let rest = s.strip_prefix(prefix)?;
    let rest = rest.strip_prefix(':').unwrap_or(rest);
    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
        rest.parse::<u32>().ok()
    } else {
        None
    }
}

// Keep backend comparisons local to the test thread, including during unwinding.
#[cfg(test)]
thread_local! {
    static TEST_GPU_MODE: std::cell::Cell<Option<Bed2BitGpuMode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn test_gpu_mode(mode: Bed2BitGpuMode) -> impl Drop {
    struct Restore(Option<Bed2BitGpuMode>, std::marker::PhantomData<*mut ()>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_GPU_MODE.set(self.0);
        }
    }
    Restore(TEST_GPU_MODE.replace(Some(mode)), std::marker::PhantomData)
}

impl Bed2BitGpuMode {
    pub(crate) fn from_env() -> Self {
        #[cfg(test)]
        if let Some(mode) = TEST_GPU_MODE.get() {
            return mode;
        }
        let Some(raw) = raw_device_env() else {
            return Self::Auto;
        };
        match raw.as_str() {
            "off" | "0" | "false" | "no" | "cpu" => Self::Off,
            "auto" => Self::Auto,
            "metal" | "cuda" | "ascend" | "npu" | "cann" | "gpu" | "on" | "1" | "true" | "yes"
            | "force" => Self::Force,
            _ => {
                if parse_indexed_prefix(&raw, "gpu").is_some()
                    || parse_indexed_prefix(&raw, "npu").is_some()
                    || parse_indexed_prefix(&raw, "cuda").is_some()
                    || parse_indexed_prefix(&raw, "metal").is_some()
                    || parse_indexed_prefix(&raw, "ascend").is_some()
                {
                    Self::Force
                } else {
                    Self::Auto
                }
            }
        }
    }

    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    fn preferred_backend_from_env() -> PreferredBackend {
        let Some(raw) = raw_device_env() else {
            return PreferredBackend::Any;
        };
        if let Some(idx) = parse_indexed_prefix(&raw, "gpu") {
            return PreferredBackend::GlobalIndex(idx);
        }
        if let Some(idx) = parse_indexed_prefix(&raw, "metal") {
            return PreferredBackend::Metal(Some(idx));
        }
        if let Some(idx) = parse_indexed_prefix(&raw, "cuda") {
            return PreferredBackend::Cuda(Some(idx));
        }
        if let Some(idx) =
            parse_indexed_prefix(&raw, "ascend").or_else(|| parse_indexed_prefix(&raw, "npu"))
        {
            return PreferredBackend::Ascend(Some(idx));
        }
        match raw.as_str() {
            "metal" => PreferredBackend::Metal(None),
            "cuda" => PreferredBackend::Cuda(None),
            "ascend" | "npu" | "cann" => PreferredBackend::Ascend(None),
            _ => PreferredBackend::Any,
        }
    }
}

/// Formats an accurate execution-status tag distinguishing actual GPU execution from CPU fallback.
pub(crate) fn format_gpu_exec_tag(
    base: Option<&str>,
    gpu_ok_chunks: u64,
    gpu_fallback_chunks: u64,
) -> String {
    let Some(tag) = base else {
        return "off".to_string();
    };
    match (gpu_ok_chunks, gpu_fallback_chunks) {
        (0, 0) => format!("{tag}(idle)"),
        (ok, 0) => format!("{tag}(ok={ok})"),
        (0, fb) => format!("cpu({tag}_fallback={fb})"),
        (ok, fb) => format!("{tag}(ok={ok},fallback={fb})"),
    }
}

/// Formats an accurate execution-status tag for PCG where resident Metal, streaming Metal,
/// and CPU fallback can occur independently across iterations.
pub(crate) fn format_pcg_gpu_exec_tag(
    backend: Option<&str>,
    resident_planned: bool,
    resident_ok: u64,
    stream_ok: u64,
    cpu_fallback: u64,
) -> String {
    let Some(tag) = backend else {
        return "off".to_string();
    };
    match (resident_ok, stream_ok, cpu_fallback) {
        (0, 0, 0) => {
            if resident_planned {
                format!("{tag}:resident(idle)")
            } else {
                format!("{tag}:stream(idle)")
            }
        }
        (r, 0, 0) => format!("{tag}:resident(ok={r})"),
        (0, s, 0) => format!("{tag}:stream(ok={s})"),
        (r, s, 0) => format!("{tag}:resident(ok={r})+stream(ok={s})"),
        (0, 0, fb) => format!("cpu({tag}_fallback={fb})"),
        (r, 0, fb) => format!("{tag}:resident(ok={r},cpu_fallback={fb})"),
        (0, s, fb) => format!("{tag}:stream(ok={s},cpu_fallback={fb})"),
        (r, s, fb) => format!("{tag}:resident(ok={r})+stream(ok={s},cpu_fallback={fb})"),
    }
}

/// Whether hybrid partial-resident + streaming-tail mode is enabled (default: on).
/// Set `JX_BED2BIT_GPU_PARTIAL_RESIDENT=0` to force all-or-nothing resident vs. streaming.
pub(crate) fn partial_resident_enabled() -> bool {
    !matches!(
        std::env::var("JX_BED2BIT_GPU_PARTIAL_RESIDENT")
            .unwrap_or_else(|_| "1".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Optional cap on GPU-resident SNP rows (`JX_BED2BIT_GPU_RESIDENT_MAX_ROWS=<R>`).
/// When set to `0 < R < total_rows`, forces hybrid partial-resident mode with at most `R` rows
/// resident on GPU and the remaining tail streamed.
pub(crate) fn resident_max_rows_override() -> Option<usize> {
    std::env::var("JX_BED2BIT_GPU_RESIDENT_MAX_ROWS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
}

/// Whether cross-fold / cross-trait reuse of a windowed GPU-resident 2-bit packed matrix is
/// enabled (default: on). Set `JX_BED2BIT_GPU_RESIDENT_CACHE=0` to disable.
pub(crate) fn resident_cache_enabled() -> bool {
    !matches!(
        std::env::var("JX_BED2BIT_GPU_RESIDENT_CACHE")
            .unwrap_or_else(|_| "1".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Plans the largest partial-resident prefix row count `0 < r < total_rows` that satisfies
/// `fits(r)` under the caller's device and host memory budgets.
///
/// Returns `None` if fewer than `min_rows` fit (unless `max_rows_override` is explicitly set,
/// in which case any `1 <= r <= min(override, total_rows - 1)` that fits is accepted).
pub(crate) fn plan_partial_resident_rows<F>(
    total_rows: usize,
    min_rows: usize,
    align_rows: usize,
    max_rows_override: Option<usize>,
    fits: F,
) -> Option<usize>
where
    F: Fn(usize) -> bool,
{
    if total_rows <= 1 {
        return None;
    }
    let upper = max_rows_override
        .map(|cap| cap.min(total_rows - 1))
        .unwrap_or(total_rows - 1);
    let min_r = if max_rows_override.is_some() {
        1
    } else {
        min_rows.max(1)
    };
    if upper < min_r || !fits(min_r) {
        return None;
    }
    let best = if fits(upper) {
        upper
    } else {
        let mut lo = min_r;
        let mut hi = upper;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    if align_rows > 1 && max_rows_override.is_none() {
        let aligned = (best / align_rows) * align_rows;
        if aligned >= min_r && fits(aligned) {
            return Some(aligned);
        }
    }
    Some(best)
}

/// Minimum FLOP-equivalent (`rows * n * k`) for `Auto` mode to offload a chunk to GPU.
/// Below this threshold, CPU BLAS is typically faster than GPU command submission overhead.
const AUTO_MIN_WORK_ELEMENTS: u64 = 4_000_000;

/// Precomputed 256-entry lookup table counting occurrences of each 2-bit code
/// (`00`, `01`, `10`, `11`) in a single PLINK BED byte.
static BYTE_CODE_COUNTS: OnceLock<[[u8; 4]; 256]> = OnceLock::new();

#[inline]
fn byte_code_counts() -> &'static [[u8; 4]; 256] {
    BYTE_CODE_COUNTS.get_or_init(|| {
        let mut lut = [[0u8; 4]; 256];
        for byte_val in 0..256usize {
            let mut c = [0u8; 4];
            for lane in 0..4usize {
                let code = (byte_val >> (lane * 2)) & 0b11;
                c[code] += 1;
            }
            lut[byte_val] = c;
        }
        lut
    })
}

/// 256-entry LUT packing `(c0, c2, c3)` counts per BED byte into a single `u64`:
/// `c0 | (c2 << 20) | (c3 << 40)`. Code `0b01` (missing) contributes 0 to all three.
/// Safe without overflow up to `2^20 - 1 = 1,048,575` samples.
static BYTE_PACKED_C023: OnceLock<[u64; 256]> = OnceLock::new();

#[inline]
fn byte_packed_c023() -> &'static [u64; 256] {
    BYTE_PACKED_C023.get_or_init(|| {
        let mut lut = [0u64; 256];
        for byte_val in 0..256usize {
            let mut c0 = 0u64;
            let mut c2 = 0u64;
            let mut c3 = 0u64;
            for lane in 0..4usize {
                match (byte_val >> (lane * 2)) & 0b11 {
                    0b00 => c0 += 1,
                    0b10 => c2 += 1,
                    0b11 => c3 += 1,
                    _ => {}
                }
            }
            lut[byte_val] = c0 | (c2 << 20) | (c3 << 40);
        }
        lut
    })
}

/// Branchless byte-level 2-bit genotype counter for any unique sample subset (`< 1M` samples).
/// Excluded sample lanes are masked to `0b01` (missing), contributing 0 to `(c0, c2, c3)`.
pub(crate) struct Bit2SubsetCountPlan {
    keep_mask: Vec<u8>,
    excl_miss: Vec<u8>,
    all_full_except_last: bool,
}

impl Bit2SubsetCountPlan {
    pub(crate) fn new(bytes_per_snp: usize, sample_idx: &[usize]) -> Option<Self> {
        if bytes_per_snp == 0 || sample_idx.len() >= (1usize << 20) {
            return None;
        }
        let max_sid = bytes_per_snp.saturating_mul(4);
        let mut keep_mask = vec![0u8; bytes_per_snp];
        let mut excl_miss = vec![0x55u8; bytes_per_snp]; // 0b01_01_01_01 (all missing)
        for &sid in sample_idx {
            if sid >= max_sid {
                return None;
            }
            let b = sid >> 2;
            let shift = (sid & 3) * 2;
            let bits = 0b11u8 << shift;
            if (keep_mask[b] & bits) != 0 {
                // Duplicate sample index: caller falls back to exact scalar loop.
                return None;
            }
            keep_mask[b] |= bits;
            excl_miss[b] &= !bits;
        }
        let all_full_except_last = keep_mask[..bytes_per_snp.saturating_sub(1)]
            .iter()
            .all(|&m| m == 0xFF);
        Some(Self {
            keep_mask,
            excl_miss,
            all_full_except_last,
        })
    }

    #[inline]
    pub(crate) fn count_c023(&self, row: &[u8]) -> (u64, u64, u64) {
        let lut = byte_packed_c023();
        let n = self.keep_mask.len();
        let mut acc0 = 0u64;
        let mut acc1 = 0u64;
        let mut acc2 = 0u64;
        let mut acc3 = 0u64;
        let mut b = 0usize;
        if self.all_full_except_last && n > 0 {
            let body = n - 1;
            while b + 4 <= body {
                acc0 += lut[row[b] as usize];
                acc1 += lut[row[b + 1] as usize];
                acc2 += lut[row[b + 2] as usize];
                acc3 += lut[row[b + 3] as usize];
                b += 4;
            }
            while b < body {
                acc0 += lut[row[b] as usize];
                b += 1;
            }
            let last = (row[body] & self.keep_mask[body]) | self.excl_miss[body];
            acc0 += lut[last as usize];
        } else {
            while b + 4 <= n {
                let m0 = (row[b] & self.keep_mask[b]) | self.excl_miss[b];
                let m1 = (row[b + 1] & self.keep_mask[b + 1]) | self.excl_miss[b + 1];
                let m2 = (row[b + 2] & self.keep_mask[b + 2]) | self.excl_miss[b + 2];
                let m3 = (row[b + 3] & self.keep_mask[b + 3]) | self.excl_miss[b + 3];
                acc0 += lut[m0 as usize];
                acc1 += lut[m1 as usize];
                acc2 += lut[m2 as usize];
                acc3 += lut[m3 as usize];
                b += 4;
            }
            while b < n {
                let m = (row[b] & self.keep_mask[b]) | self.excl_miss[b];
                acc0 += lut[m as usize];
                b += 1;
            }
        }
        let acc = (acc0 + acc1) + (acc2 + acc3);
        const MASK20: u64 = (1u64 << 20) - 1;
        (acc & MASK20, (acc >> 20) & MASK20, (acc >> 40) & MASK20)
    }
}

/// Computes exact 2-bit code counts `[c0, c1, c2, c3]` over all `n_samples_full` samples.
#[inline]
fn count_2bit_codes_full(packed_row: &[u8], n_samples_full: usize) -> [u64; 4] {
    let full_bytes = n_samples_full >> 2;
    let rem = n_samples_full & 3;
    let table = byte_code_counts();
    let mut c = [0u64; 4];
    for &b in &packed_row[..full_bytes] {
        let cnt = table[b as usize];
        c[0] += cnt[0] as u64;
        c[1] += cnt[1] as u64;
        c[2] += cnt[2] as u64;
        c[3] += cnt[3] as u64;
    }
    if rem > 0 {
        let last = packed_row[full_bytes];
        for lane in 0..rem {
            c[((last >> (lane * 2)) & 0b11) as usize] += 1;
        }
    }
    c
}

/// Computes exact 2-bit code counts `[c0, c1, c2, c3]` over the active sample subset.
#[inline]
fn count_2bit_codes_subset(
    packed_row: &[u8],
    n_samples_full: usize,
    sample_identity: bool,
    sample_idx: &[usize],
    excluded_sample_idx: Option<&[usize]>,
) -> [u64; 4] {
    if sample_identity {
        count_2bit_codes_full(packed_row, n_samples_full)
    } else if let Some(excluded) = excluded_sample_idx {
        let mut counts = count_2bit_codes_full(packed_row, n_samples_full);
        for &sid in excluded {
            let code = ((packed_row[sid >> 2] >> ((sid & 3) * 2)) & 0b11) as usize;
            counts[code] = counts[code].saturating_sub(1);
        }
        counts
    } else {
        let mut counts = [0u64; 4];
        for &sid in sample_idx {
            let code = ((packed_row[sid >> 2] >> ((sid & 3) * 2)) & 0b11) as usize;
            counts[code] += 1;
        }
        counts
    }
}

/// Computes the exact centered additive 4-entry LUT `[v00, v01, v10, v11]` and its exact
/// `f64` sum-of-squares `sum_j (g_j)^2` for a single 2-bit packed PLINK BED row.
#[inline]
pub(crate) fn compute_centered_additive_lut_and_sumsq_f32(
    packed_row: &[u8],
    n_samples_full: usize,
    sample_identity: bool,
    sample_idx: &[usize],
    excluded_sample_idx: Option<&[usize]>,
    flip: bool,
    row_maf: f32,
) -> ([f32; 4], f64) {
    let n = if sample_identity {
        n_samples_full
    } else {
        sample_idx.len()
    };
    if n == 0 {
        return ([0.0; 4], 0.0);
    }
    let mean_g = ((2.0_f64 * (row_maf as f64)).max(0.0)) as f32;
    let raw = if flip {
        [2.0_f32, mean_g, 1.0_f32, 0.0_f32]
    } else {
        [0.0_f32, mean_g, 1.0_f32, 2.0_f32]
    };

    let c = count_2bit_codes_subset(
        packed_row,
        n_samples_full,
        sample_identity,
        sample_idx,
        excluded_sample_idx,
    );

    let sum_g = (c[0] as f64) * (raw[0] as f64)
        + (c[1] as f64) * (raw[1] as f64)
        + (c[2] as f64) * (raw[2] as f64)
        + (c[3] as f64) * (raw[3] as f64);
    let g_bar = (sum_g / (n as f64)) as f32;

    let lut = [
        raw[0] - g_bar,
        raw[1] - g_bar,
        raw[2] - g_bar,
        raw[3] - g_bar,
    ];
    let sumsq = (c[0] as f64) * (lut[0] as f64) * (lut[0] as f64)
        + (c[1] as f64) * (lut[1] as f64) * (lut[1] as f64)
        + (c[2] as f64) * (lut[2] as f64) * (lut[2] as f64)
        + (c[3] as f64) * (lut[3] as f64) * (lut[3] as f64);
    (lut, sumsq)
}

/// Computes the exact centered additive 4-entry LUT `[v00, v01, v10, v11]` for a single
/// 2-bit packed PLINK BED row over either all samples (`sample_identity == true`) or
/// an arbitrary sample subset (`sample_idx`, optionally accelerated via `excluded_sample_idx`).
#[inline]
pub(crate) fn compute_centered_additive_lut_f32(
    packed_row: &[u8],
    n_samples_full: usize,
    sample_identity: bool,
    sample_idx: &[usize],
    excluded_sample_idx: Option<&[usize]>,
    flip: bool,
    row_maf: f32,
) -> [f32; 4] {
    compute_centered_additive_lut_and_sumsq_f32(
        packed_row,
        n_samples_full,
        sample_identity,
        sample_idx,
        excluded_sample_idx,
        flip,
        row_maf,
    )
    .0
}

/// Computes both the exact centered additive 4-entry LUT `[v00, v01, v10, v11]` and
/// exact `f64` sum-of-squares `sum_j (g_j)^2` directly from precomputed genotype counts
/// (`missing`, `het`, `hom_alt`) over `n` selected samples without rescanning the 2-bit row.
#[inline]
pub(crate) fn centered_additive_lut_and_sumsq_from_counts_f32(
    n: usize,
    missing: usize,
    het: usize,
    hom_alt: usize,
    flip: bool,
    row_maf: f32,
) -> ([f32; 4], f64) {
    if n == 0 {
        return ([0.0; 4], 0.0);
    }
    let c1 = missing.min(n);
    let c2 = het.min(n.saturating_sub(c1));
    let c3 = hom_alt.min(n.saturating_sub(c1 + c2));
    let c0 = n - c1 - c2 - c3;
    let mean_g = ((2.0_f64 * (row_maf as f64)).max(0.0)) as f32;
    let raw = if flip {
        [2.0_f32, mean_g, 1.0_f32, 0.0_f32]
    } else {
        [0.0_f32, mean_g, 1.0_f32, 2.0_f32]
    };
    let sum_g = (c0 as f64) * (raw[0] as f64)
        + (c1 as f64) * (raw[1] as f64)
        + (c2 as f64) * (raw[2] as f64)
        + (c3 as f64) * (raw[3] as f64);
    let g_bar = (sum_g / (n as f64)) as f32;
    let lut = [
        raw[0] - g_bar,
        raw[1] - g_bar,
        raw[2] - g_bar,
        raw[3] - g_bar,
    ];
    let sumsq = (c0 as f64) * (lut[0] as f64) * (lut[0] as f64)
        + (c1 as f64) * (lut[1] as f64) * (lut[1] as f64)
        + (c2 as f64) * (lut[2] as f64) * (lut[2] as f64)
        + (c3 as f64) * (lut[3] as f64) * (lut[3] as f64);
    (lut, sumsq)
}

/// Computes the exact centered additive 4-entry LUT `[v00, v01, v10, v11]` directly
/// from precomputed genotype counts (`missing`, `het`, `hom_alt`) over `n` selected
/// samples without rescanning the 2-bit packed row.
#[inline]
pub(crate) fn centered_additive_lut_from_counts_f32(
    n: usize,
    missing: usize,
    het: usize,
    hom_alt: usize,
    flip: bool,
    row_maf: f32,
) -> [f32; 4] {
    centered_additive_lut_and_sumsq_from_counts_f32(n, missing, het, hom_alt, flip, row_maf).0
}

/// Builds per-row centered additive LUTs (`rows * 4` floats) for a chunk of packed BED rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_centered_additive_luts_f32(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_indices: Option<&[usize]>,
    row_start: usize,
    rows: usize,
    n_samples_full: usize,
    sample_identity: bool,
    sample_idx: &[usize],
    excluded_sample_idx: Option<&[usize]>,
    out_luts: &mut Vec<f32>,
    out_row_indices_u32: &mut Vec<u32>,
) -> Result<(), String> {
    out_luts.resize(rows.saturating_mul(4), 0.0_f32);
    if let Some(indices) = row_indices {
        out_row_indices_u32.resize(rows, 0u32);
        for off in 0..rows {
            let src = indices[row_start + off];
            let src_u32 = u32::try_from(src)
                .map_err(|_| format!("row index {src} exceeds u32::MAX for GPU kernel"))?;
            out_row_indices_u32[off] = src_u32;
        }
    } else {
        out_row_indices_u32.clear();
    }

    if rows >= 256 {
        out_luts
            .par_chunks_mut(4)
            .enumerate()
            .for_each(|(off, dst)| {
                let idx = row_start + off;
                let src_row = row_indices.map(|v| v[idx]).unwrap_or(idx);
                let row = &packed_flat[src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
                let lut = compute_centered_additive_lut_f32(
                    row,
                    n_samples_full,
                    sample_identity,
                    sample_idx,
                    excluded_sample_idx,
                    row_flip[idx],
                    row_maf[idx],
                );
                dst.copy_from_slice(&lut);
            });
    } else {
        for (off, dst) in out_luts.chunks_mut(4).enumerate() {
            let idx = row_start + off;
            let src_row = row_indices.map(|v| v[idx]).unwrap_or(idx);
            let row = &packed_flat[src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
            let lut = compute_centered_additive_lut_f32(
                row,
                n_samples_full,
                sample_identity,
                sample_idx,
                excluded_sample_idx,
                row_flip[idx],
                row_maf[idx],
            );
            dst.copy_from_slice(&lut);
        }
    }
    Ok(())
}

/// Builds per-row centered additive LUTs (`rows * 4` floats) AND exact per-row `sumsq` (`rows` f64s)
/// in a single 2-bit pass (used by GLM to eliminate float genotype materialization completely).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_centered_additive_luts_and_sumsq_f32(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    row_indices: Option<&[usize]>,
    row_start: usize,
    rows: usize,
    n_samples_full: usize,
    sample_identity: bool,
    sample_idx: &[usize],
    excluded_sample_idx: Option<&[usize]>,
    out_luts: &mut Vec<f32>,
    out_sumsq: &mut Vec<f64>,
    out_row_indices_u32: &mut Vec<u32>,
) -> Result<(), String> {
    out_luts.resize(rows.saturating_mul(4), 0.0_f32);
    out_sumsq.resize(rows, 0.0_f64);
    if let Some(indices) = row_indices {
        out_row_indices_u32.resize(rows, 0u32);
        for off in 0..rows {
            let src = indices[row_start + off];
            let src_u32 = u32::try_from(src)
                .map_err(|_| format!("row index {src} exceeds u32::MAX for GPU kernel"))?;
            out_row_indices_u32[off] = src_u32;
        }
    } else {
        out_row_indices_u32.clear();
    }

    if rows >= 256 {
        out_luts
            .par_chunks_mut(4)
            .zip(out_sumsq.par_iter_mut())
            .enumerate()
            .for_each(|(off, (dst_lut, dst_ss))| {
                let idx = row_start + off;
                let src_row = row_indices.map(|v| v[idx]).unwrap_or(idx);
                let row = &packed_flat[src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
                let (lut, ss) = compute_centered_additive_lut_and_sumsq_f32(
                    row,
                    n_samples_full,
                    sample_identity,
                    sample_idx,
                    excluded_sample_idx,
                    row_flip[idx],
                    row_maf[idx],
                );
                dst_lut.copy_from_slice(&lut);
                *dst_ss = ss;
            });
    } else {
        for (off, (dst_lut, dst_ss)) in out_luts.chunks_mut(4).zip(out_sumsq.iter_mut()).enumerate()
        {
            let idx = row_start + off;
            let src_row = row_indices.map(|v| v[idx]).unwrap_or(idx);
            let row = &packed_flat[src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
            let (lut, ss) = compute_centered_additive_lut_and_sumsq_f32(
                row,
                n_samples_full,
                sample_identity,
                sample_idx,
                excluded_sample_idx,
                row_flip[idx],
                row_maf[idx],
            );
            dst_lut.copy_from_slice(&lut);
            *dst_ss = ss;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuPcgStopReason {
    Converged,
    MaxIterReached,
    ResidualStagnation,
    RestartLimitReached,
}

impl GpuPcgStopReason {
    #[inline]
    pub(crate) fn from_u8(code: u8) -> Self {
        match code {
            1 => Self::Converged,
            2 => Self::ResidualStagnation,
            3 => Self::RestartLimitReached,
            _ => Self::MaxIterReached,
        }
    }

    #[inline]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::MaxIterReached => "max_iter_reached",
            Self::ResidualStagnation => "residual_stagnation",
            Self::RestartLimitReached => "restart_limit_reached",
        }
    }
}

/// Builds per-SNP standardized LUTs (`rows * 4` floats) matching `he.rs` and `rrblup.rs`:
/// - `inv_sd == 0.0` (or non-finite) -> `[0.0; 4]`
/// - `flip == false`: `[(0 - mean)*inv_sd, 0.0, (1 - mean)*inv_sd, (2 - mean)*inv_sd]`
/// - `flip == true`:  `[(2 - mean)*inv_sd, 0.0, (1 - mean)*inv_sd, (0 - mean)*inv_sd]`
pub(crate) fn build_standardized_luts_f32(
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    out_luts: &mut Vec<f32>,
) {
    let rows = row_flip.len();
    debug_assert_eq!(row_mean.len(), rows);
    debug_assert_eq!(row_inv_sd.len(), rows);
    out_luts.resize(rows.saturating_mul(4), 0.0_f32);
    for (r, dst) in out_luts.chunks_mut(4).enumerate() {
        let inv_sd = row_inv_sd[r];
        if inv_sd == 0.0 || !inv_sd.is_finite() {
            dst.copy_from_slice(&[0.0; 4]);
            continue;
        }
        let mean_g = row_mean[r];
        let v0 = -mean_g * inv_sd;
        let v1 = (1.0_f32 - mean_g) * inv_sd;
        let v2 = (2.0_f32 - mean_g) * inv_sd;
        if row_flip[r] {
            dst.copy_from_slice(&[v2, 0.0, v1, v0]);
        } else {
            dst.copy_from_slice(&[v0, 0.0, v1, v2]);
        }
    }
}

// =============================================================================
// Native GPU/NPU FFI backend (macOS Metal / Windows & Linux CUDA / Linux Ascend)
// =============================================================================
/// 48-byte device-reduced summary for a single 16x16 block in Garfield Max6 block-sparse screening.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Max6BlockSummary {
    pub(crate) max1_score: f32,
    pub(crate) max2_score: f32,
    pub(crate) max1_cell: u16,
    pub(crate) scored_count: u16,
    pub(crate) anomaly: u32,
    pub(crate) valid_rows: [u16; 16],
}

const _: () = assert!(std::mem::size_of::<Max6BlockSummary>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MetalMax6ReduceProfile {
    pub(crate) calls: u64,
    pub(crate) total_blocks: u64,
    pub(crate) total_bits_bytes: u64,
    pub(crate) total_meta_bytes: u64,
    pub(crate) total_out_bytes: u64,
    pub(crate) validate_s: f64,
    pub(crate) lock_alloc_s: f64,
    pub(crate) h2d_memcpy_s: f64,
    pub(crate) encode_commit_s: f64,
    pub(crate) wait_wall_s: f64,
    pub(crate) gpu_exec_s: f64,
    pub(crate) kernel_exec_s: f64,
    pub(crate) d2h_memcpy_s: f64,
    pub(crate) total_wall_s: f64,
}

pub(crate) fn take_metal_max6_reduce_profile() -> Option<MetalMax6ReduceProfile> {
    #[cfg(jx_metal_bed2bit)]
    {
        let mut prof = MetalMax6ReduceProfile::default();
        unsafe {
            gpu_ffi::jx_metal_bed2bit_max6_reduce_profile_take(&mut prof);
        }
        if prof.calls > 0 {
            return Some(prof);
        }
    }
    None
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImpEmTrackDesc {
    pub(crate) words_offset: u64,
    pub(crate) ckpt_offset: u64,
    pub(crate) scratch_offset: u64,
    pub(crate) state_count: u32,
    pub(crate) state_major: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ImpPhaseBaumSampleDesc {
    pub(crate) cluster_offset: u64,
    pub(crate) panel_chunk_offset: u64,
    pub(crate) target_chunk_offset: u64,
    pub(crate) beta_cache_offset: u64,
    pub(crate) out_event_offset: u64,
    pub(crate) cluster_count: u32,
    pub(crate) state_count: u32,
    pub(crate) event_count: u32,
    pub(crate) n_chunks: u32,
    pub(crate) flags: u32,
    pub(crate) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ImpPhaseBaumClusterDesc {
    pub(crate) switch_prob: f32,
    pub(crate) match_prob: f32,
    pub(crate) mismatch_prob: f32,
    pub(crate) marker_start: u32,
    pub(crate) marker_end: u32,
    pub(crate) event_slot: u32,
    pub(crate) kind: u32,
    pub(crate) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ImpPhaseBaumEventOut {
    pub(crate) v0: f32,
    pub(crate) v1: f32,
    pub(crate) v2: f32,
    pub(crate) v3: f32,
    pub(crate) swap_flag: u32,
    pub(crate) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ImpImputeClusterDesc {
    pub(crate) first_union_marker: u32,
    pub(crate) last_union_marker: u32,
    pub(crate) switch_prob: f32,
    pub(crate) match_prob: f32,
    pub(crate) mismatch_prob: f32,
    pub(crate) member_offset: u32,
    pub(crate) member_count: u32,
    pub(crate) _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ImpImputeDonorSeg {
    pub(crate) end_marker: u32,
    pub(crate) donor_haplotype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ImpImputeHapDesc {
    pub(crate) seg_state_offset: u64,
    pub(crate) query_code_offset: u64,
    pub(crate) out_post_offset: u64,
    pub(crate) state_count: u32,
    pub(crate) _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<ImpImputeClusterDesc>() == 32);
const _: () = assert!(std::mem::size_of::<ImpImputeDonorSeg>() == 8);
const _: () = assert!(std::mem::size_of::<ImpImputeHapDesc>() == 32);

#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
mod gpu_ffi {
    use super::Max6BlockSummary;
    #[cfg(jx_metal_bed2bit)]
    use super::MetalMax6ReduceProfile;
    #[cfg(jx_metal_bed2bit)]
    use std::ffi::CString;
    use std::ffi::{c_char, c_void, CStr};

    pub(crate) struct BackendVtable {
        pub(super) destroy: unsafe extern "C" fn(*mut c_void),
        pub(super) device_name: unsafe extern "C" fn(*const c_void, *mut c_char, usize) -> i32,
        pub(super) max_working_set_bytes: unsafe extern "C" fn(*const c_void) -> u64,
        pub(super) current_staging_bytes: unsafe extern "C" fn(*mut c_void) -> u64,
        pub(super) rsvd_scratch_peaks:
            unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, *mut u64, *mut u64),
        pub(super) prepare_rhs: unsafe extern "C" fn(
            *mut c_void,
            *const f32,
            u32,
            u32,
            u32,
            *mut c_char,
            usize,
        ) -> *mut c_void,
        pub(super) destroy_rhs: unsafe extern "C" fn(*mut c_void),
        pub(super) create_packed_matrix: unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            u32,
            *const u32,
            *const f32,
            u32,
            u32,
            *mut c_char,
            usize,
        ) -> *mut c_void,
        pub(super) create_packed_matrix_uninit: unsafe extern "C" fn(
            *mut c_void,
            u32,
            *const f32,
            u32,
            u32,
            *mut c_char,
            usize,
        ) -> *mut c_void,
        pub(super) packed_matrix_write_rows: unsafe extern "C" fn(
            *mut c_void,
            u32,
            u32,
            *const u8,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) packed_matrix_write_luts: unsafe extern "C" fn(
            *mut c_void,
            u32,
            u32,
            *const f32,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) destroy_packed_matrix: unsafe extern "C" fn(*mut c_void),
        pub(super) resident_ss: unsafe extern "C" fn(
            *mut c_void,
            *const c_void,
            *const u32,
            u32,
            u32,
            *mut f64,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) resident_ss_batch: unsafe extern "C" fn(
            *mut c_void,
            *const c_void,
            *const u32,
            u32,
            u32,
            u32,
            *mut f64,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) ztz_resident: unsafe extern "C" fn(
            *mut c_void,
            *const c_void,
            *const f32,
            u32,
            *mut f64,
            u32,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) ztz_chunk: unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            u32,
            *const u32,
            *const f32,
            u32,
            u32,
            *const f32,
            u32,
            *mut f64,
            u32,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) gemm_fwd: unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            u32,
            *const u32,
            *const f32,
            u32,
            u32,
            *const c_void,
            *mut f32,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) gemm_fwd_resident_slice: unsafe extern "C" fn(
            *mut c_void,
            *const c_void,
            u32,
            u32,
            *const c_void,
            *mut f32,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) fvlmm_fused_stats: unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            u32,
            *const u32,
            *const f32,
            u32,
            u32,
            *const c_void,
            *const c_void,
            *mut f64,
            *mut f32,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) fvlmm_async_create: unsafe extern "C" fn() -> *mut c_void,
        pub(super) fvlmm_async_destroy: unsafe extern "C" fn(*mut c_void),
        pub(super) fvlmm_async_submit: unsafe extern "C" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *const u8,
            usize,
            u32,
            *const u32,
            *const f32,
            u32,
            u32,
            *const c_void,
            *const c_void,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) fvlmm_async_wait: unsafe extern "C" fn(
            *mut c_void,
            u32,
            *mut f64,
            usize,
            *mut f32,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) grm_can_hold: unsafe extern "C" fn(*const c_void, u32) -> i32,
        #[cfg(test)]
        pub(super) grm_syrk_chunk: unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            u32,
            *const f32,
            u32,
            u32,
            *mut f64,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) grm_accum_create: unsafe extern "C" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut c_char,
            usize,
        ) -> *mut c_void,
        pub(super) grm_accum_destroy: unsafe extern "C" fn(*mut c_void),
        pub(super) grm_accum_push: unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            *const f32,
            u32,
            *mut f64,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) grm_accum_finish:
            unsafe extern "C" fn(*mut c_void, *mut f64, usize, *mut c_char, usize) -> i32,
        pub(super) gemm_adj_resident_slice: unsafe extern "C" fn(
            *mut c_void,
            *const c_void,
            u32,
            u32,
            *const f32,
            usize,
            u32,
            *mut f64,
            usize,
            u32,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) gemm_adj_chunk: unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            u32,
            *const u32,
            *const f32,
            u32,
            u32,
            *const f32,
            usize,
            u32,
            *mut f64,
            usize,
            u32,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) ld_syrk_f32: unsafe extern "C" fn(
            *mut c_void,
            *const u8,
            usize,
            u32,
            *const f32,
            u32,
            u32,
            *mut f32,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) max6_pair_tile_f32: unsafe extern "C" fn(
            *mut c_void,
            *const u64,
            *const u32,
            *const f32,
            *const u32,
            u32,
            *const u64,
            *const u32,
            *const f32,
            *const u32,
            u32,
            u32,
            *const f32,
            u32,
            f32,
            u32,
            u32,
            u32,
            *mut f32,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) max6_pair_tile_filter_f32: unsafe extern "C" fn(
            *mut c_void,
            *const u64,
            *const u32,
            *const f32,
            *const u32,
            u32,
            *const u64,
            *const u32,
            *const f32,
            *const u32,
            u32,
            u32,
            *const f32,
            u32,
            f32,
            u32,
            u32,
            u32,
            f32,
            *mut u32,
            *mut f32,
            usize,
            *mut u64,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) max6_pair_blocks_f32: unsafe extern "C" fn(
            *mut c_void,
            *const u64,
            *const u32,
            *const f32,
            u32,
            u32,
            *const f32,
            u32,
            f32,
            u32,
            u32,
            *const u32,
            u32,
            *mut f32,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) max6_pair_blocks_reduce_f32: unsafe extern "C" fn(
            *mut c_void,
            *const u64,
            *const u32,
            *const f32,
            u32,
            u32,
            *const f32,
            u32,
            f32,
            u32,
            u32,
            *const u32,
            u32,
            *mut Max6BlockSummary,
            usize,
            *mut c_char,
            usize,
        ) -> i32,
        pub(super) grm_int_create: unsafe extern "C" fn(
            *mut c_void,
            *const f64,
            *const f64,
            *const f64,
            *const f64,
            u32,
            f64,
            f64,
            f64,
            *mut c_char,
            usize,
        ) -> *mut c_void,
        pub(super) grm_int_destroy: unsafe extern "C" fn(*mut c_void),
        pub(super) grm_int_score_batch: unsafe extern "C" fn(
            *mut c_void,
            *const u64,
            u32,
            *const u32,
            u32,
            f64,
            *mut f64,
            *mut u8,
            *mut c_char,
            usize,
        ) -> i32,
    }

    macro_rules! declare_backend_vtable {
        ($mod_name:ident, $vtable_name:ident, $prefix:literal) => {
            mod $mod_name {
                use super::{BackendVtable, Max6BlockSummary};
                use std::ffi::{c_char, c_void};

                extern "C" {
                    #[link_name = concat!($prefix, "_destroy")]
                    fn destroy(ctx: *mut c_void);
                    #[link_name = concat!($prefix, "_device_name")]
                    fn device_name(ctx: *const c_void, out_buf: *mut c_char, out_cap: usize)
                        -> i32;
                    #[link_name = concat!($prefix, "_max_working_set_bytes")]
                    fn max_working_set_bytes(ctx: *const c_void) -> u64;
                    #[link_name = concat!($prefix, "_current_staging_bytes")]
                    fn current_staging_bytes(ctx: *mut c_void) -> u64;
                    #[link_name = concat!($prefix, "_rsvd_scratch_peaks")]
                    fn rsvd_scratch_peaks(
                        ctx: *mut c_void,
                        init_rows: u32,
                        ztz_rows: u32,
                        n: u32,
                        k: u32,
                        include_streaming_staging: u32,
                        out_init_peak: *mut u64,
                        out_ztz_peak: *mut u64,
                    );
                    #[link_name = concat!($prefix, "_prepare_rhs")]
                    fn prepare_rhs(
                        ctx: *mut c_void,
                        rhs_data: *const f32,
                        n: u32,
                        k: u32,
                        rhs_is_transposed: u32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> *mut c_void;
                    #[link_name = concat!($prefix, "_destroy_rhs")]
                    fn destroy_rhs(rhs: *mut c_void);
                    #[link_name = concat!($prefix, "_create_packed_matrix")]
                    fn create_packed_matrix(
                        ctx: *mut c_void,
                        packed: *const u8,
                        packed_bytes: usize,
                        bytes_per_snp: u32,
                        row_indices: *const u32,
                        lut4: *const f32,
                        m_rows: u32,
                        n: u32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> *mut c_void;
                    #[link_name = concat!($prefix, "_create_packed_matrix_uninit")]
                    fn create_packed_matrix_uninit(
                        ctx: *mut c_void,
                        bytes_per_snp: u32,
                        lut4: *const f32,
                        m_rows: u32,
                        n: u32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> *mut c_void;
                    #[link_name = concat!($prefix, "_packed_matrix_write_rows")]
                    fn packed_matrix_write_rows(
                        mat: *mut c_void,
                        row_start: u32,
                        row_count: u32,
                        src_packed: *const u8,
                        src_bytes: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_packed_matrix_write_luts")]
                    fn packed_matrix_write_luts(
                        mat: *mut c_void,
                        row_start: u32,
                        row_count: u32,
                        src_lut4: *const f32,
                        src_floats: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_destroy_packed_matrix")]
                    fn destroy_packed_matrix(mat: *mut c_void);
                    #[link_name = concat!($prefix, "_resident_ss")]
                    fn resident_ss(
                        ctx: *mut c_void,
                        mat: *const c_void,
                        sample_mult: *const u32,
                        padded_n: u32,
                        centered: u32,
                        out_sum_ss_f64: *mut f64,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_resident_ss_batch")]
                    fn resident_ss_batch(
                        ctx: *mut c_void,
                        mat: *const c_void,
                        sample_mults_rm: *const u32,
                        padded_n: u32,
                        k: u32,
                        centered: u32,
                        out_sum_ss_f64: *mut f64,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_ztz_resident")]
                    fn ztz_resident(
                        ctx: *mut c_void,
                        mat: *const c_void,
                        v_rm: *const f32,
                        k: u32,
                        out_y_f64: *mut f64,
                        accumulate_into_out: u32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_ztz_chunk")]
                    fn ztz_chunk(
                        ctx: *mut c_void,
                        packed: *const u8,
                        packed_bytes: usize,
                        bytes_per_snp: u32,
                        row_indices: *const u32,
                        lut4: *const f32,
                        m_rows: u32,
                        n: u32,
                        v_rm: *const f32,
                        k: u32,
                        out_y_f64: *mut f64,
                        accumulate_into_out: u32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_gemm_fwd")]
                    fn gemm_fwd(
                        ctx: *mut c_void,
                        packed: *const u8,
                        packed_bytes: usize,
                        bytes_per_snp: u32,
                        row_indices: *const u32,
                        lut4: *const f32,
                        m_rows: u32,
                        n: u32,
                        rhs: *const c_void,
                        out_y: *mut f32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_gemm_fwd_resident_slice")]
                    fn gemm_fwd_resident_slice(
                        ctx: *mut c_void,
                        mat: *const c_void,
                        row_start: u32,
                        row_count: u32,
                        rhs: *const c_void,
                        out_y: *mut f32,
                        out_y_len: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_fvlmm_fused_stats")]
                    fn fvlmm_fused_stats(
                        ctx: *mut c_void,
                        packed: *const u8,
                        packed_bytes: usize,
                        bytes_per_snp: u32,
                        row_indices: *const u32,
                        lut4: *const f32,
                        m_rows: u32,
                        n: u32,
                        rhs_u_sqrtw: *const c_void,
                        rhs_proj: *const c_void,
                        out_d_f64: *mut f64,
                        out_proj_f32: *mut f32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_fvlmm_async_create")]
                    fn fvlmm_async_create() -> *mut c_void;
                    #[link_name = concat!($prefix, "_fvlmm_async_destroy")]
                    fn fvlmm_async_destroy(st: *mut c_void);
                    #[link_name = concat!($prefix, "_fvlmm_async_submit")]
                    fn fvlmm_async_submit(
                        ctx: *mut c_void,
                        st: *mut c_void,
                        slot_idx: u32,
                        packed: *const u8,
                        packed_bytes: usize,
                        bytes_per_snp: u32,
                        row_indices: *const u32,
                        lut4: *const f32,
                        m_rows: u32,
                        n: u32,
                        rhs_u_sqrtw: *const c_void,
                        rhs_proj: *const c_void,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_fvlmm_async_wait")]
                    fn fvlmm_async_wait(
                        st: *mut c_void,
                        slot_idx: u32,
                        out_d_f64: *mut f64,
                        out_d_len: usize,
                        out_proj_f32: *mut f32,
                        out_proj_len: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_grm_can_hold")]
                    fn grm_can_hold(ctx: *const c_void, n: u32) -> i32;
                    #[cfg(test)]
                    #[link_name = concat!($prefix, "_grm_syrk_chunk")]
                    fn grm_syrk_chunk(
                        ctx: *mut c_void,
                        packed_ptr: *const u8,
                        packed_len: usize,
                        bytes_per_snp: u32,
                        lut4_ptr: *const f32,
                        m_rows: u32,
                        n: u32,
                        out_grm_f64: *mut f64,
                        out_grm_len: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_grm_accum_create")]
                    fn grm_accum_create(
                        ctx: *mut c_void,
                        n: u32,
                        max_chunk_rows: u32,
                        bytes_per_snp: u32,
                        use_fp16: u32,
                        flush_every: u32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> *mut c_void;
                    #[link_name = concat!($prefix, "_grm_accum_destroy")]
                    fn grm_accum_destroy(acc: *mut c_void);
                    #[link_name = concat!($prefix, "_grm_accum_push")]
                    fn grm_accum_push(
                        acc: *mut c_void,
                        packed_ptr: *const u8,
                        packed_len: usize,
                        lut4_ptr: *const f32,
                        m_rows: u32,
                        out_grm_f64: *mut f64,
                        out_grm_len: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_grm_accum_finish")]
                    fn grm_accum_finish(
                        acc: *mut c_void,
                        out_grm_f64: *mut f64,
                        out_grm_len: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_gemm_adj_resident_slice")]
                    fn gemm_adj_resident_slice(
                        ctx: *mut c_void,
                        mat: *const c_void,
                        row_start: u32,
                        row_count: u32,
                        t_rm: *const f32,
                        t_len: usize,
                        k: u32,
                        out_y_f64: *mut f64,
                        out_y_len: usize,
                        accumulate_into_out: u32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_gemm_adj_chunk")]
                    fn gemm_adj_chunk(
                        ctx: *mut c_void,
                        packed_ptr: *const u8,
                        packed_len: usize,
                        bytes_per_snp: u32,
                        row_indices_u32: *const u32,
                        lut4_ptr: *const f32,
                        m_rows: u32,
                        n: u32,
                        t_rm: *const f32,
                        t_len: usize,
                        k: u32,
                        out_y_f64: *mut f64,
                        out_y_len: usize,
                        accumulate_into_out: u32,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_ld_syrk_f32")]
                    fn ld_syrk_f32(
                        ctx: *mut c_void,
                        packed_ptr: *const u8,
                        packed_len: usize,
                        bytes_per_snp: u32,
                        lut4_ptr: *const f32,
                        m_rows: u32,
                        n: u32,
                        out_gram_f32: *mut f32,
                        out_gram_len: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_max6_pair_tile_f32")]
                    fn max6_pair_tile_f32(
                        ctx: *mut c_void,
                        bits_a: *const u64,
                        n1_a: *const u32,
                        y1_a: *const f32,
                        groups_a: *const u32,
                        m_a: u32,
                        bits_b: *const u64,
                        n1_b: *const u32,
                        y1_b: *const f32,
                        groups_b: *const u32,
                        m_b: u32,
                        row_words: u32,
                        y_f32: *const f32,
                        n: u32,
                        total_y: f32,
                        min_cell: u32,
                        include_xor: u32,
                        same_ab: u32,
                        out_scores_f32: *mut f32,
                        out_scores_len: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_max6_pair_tile_filter_f32")]
                    fn max6_pair_tile_filter_f32(
                        ctx: *mut c_void,
                        bits_a: *const u64,
                        n1_a: *const u32,
                        y1_a: *const f32,
                        groups_a: *const u32,
                        m_a: u32,
                        bits_b: *const u64,
                        n1_b: *const u32,
                        y1_b: *const f32,
                        groups_b: *const u32,
                        m_b: u32,
                        row_words: u32,
                        y_f32: *const f32,
                        n: u32,
                        total_y: f32,
                        min_cell: u32,
                        include_xor: u32,
                        same_ab: u32,
                        min_score: f32,
                        out_pairs_ij: *mut u32,
                        out_scores_f32: *mut f32,
                        max_out: usize,
                        out_meta: *mut u64,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_max6_pair_blocks_f32")]
                    fn max6_pair_blocks_f32(
                        ctx: *mut c_void,
                        bits: *const u64,
                        n1: *const u32,
                        y1: *const f32,
                        m_rows: u32,
                        row_words: u32,
                        y_f32: *const f32,
                        n: u32,
                        total_y: f32,
                        min_cell: u32,
                        include_xor: u32,
                        block_list: *const u32,
                        num_blocks: u32,
                        out_scores_f32: *mut f32,
                        out_scores_len: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_max6_pair_blocks_reduce_f32")]
                    fn max6_pair_blocks_reduce_f32(
                        ctx: *mut c_void,
                        bits: *const u64,
                        n1: *const u32,
                        y1: *const f32,
                        m_rows: u32,
                        row_words: u32,
                        y_f32: *const f32,
                        n: u32,
                        total_y: f32,
                        min_cell: u32,
                        include_xor: u32,
                        block_list: *const u32,
                        num_blocks: u32,
                        out_summaries: *mut Max6BlockSummary,
                        out_summaries_len: usize,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                    #[link_name = concat!($prefix, "_grm_int_create")]
                    fn grm_int_create(
                        ctx: *mut c_void,
                        p_c: *const f64,
                        projected_y: *const f64,
                        metric_diag: *const f64,
                        z_ones: *const f64,
                        n: u32,
                        ones_z_ones: f64,
                        py_sum: f64,
                        d_tot: f64,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> *mut c_void;
                    #[link_name = concat!($prefix, "_grm_int_destroy")]
                    fn grm_int_destroy(g: *mut c_void);
                    #[link_name = concat!($prefix, "_grm_int_score_batch")]
                    fn grm_int_score_batch(
                        g: *mut c_void,
                        ep_bits: *const u64,
                        ep_count: u32,
                        pairs_ij: *const u32,
                        n_pairs: u32,
                        score_scale: f64,
                        out_chisq: *mut f64,
                        out_status: *mut u8,
                        err_buf: *mut c_char,
                        err_cap: usize,
                    ) -> i32;
                }

                pub(crate) static $vtable_name: BackendVtable = BackendVtable {
                    destroy,
                    device_name,
                    max_working_set_bytes,
                    current_staging_bytes,
                    rsvd_scratch_peaks,
                    prepare_rhs,
                    destroy_rhs,
                    create_packed_matrix,
                    create_packed_matrix_uninit,
                    packed_matrix_write_rows,
                    packed_matrix_write_luts,
                    destroy_packed_matrix,
                    resident_ss,
                    resident_ss_batch,
                    ztz_resident,
                    ztz_chunk,
                    gemm_fwd,
                    gemm_fwd_resident_slice,
                    fvlmm_fused_stats,
                    fvlmm_async_create,
                    fvlmm_async_destroy,
                    fvlmm_async_submit,
                    fvlmm_async_wait,
                    grm_can_hold,
                    #[cfg(test)]
                    grm_syrk_chunk,
                    grm_accum_create,
                    grm_accum_destroy,
                    grm_accum_push,
                    grm_accum_finish,
                    gemm_adj_resident_slice,
                    gemm_adj_chunk,
                    ld_syrk_f32,
                    max6_pair_tile_f32,
                    max6_pair_tile_filter_f32,
                    max6_pair_blocks_f32,
                    max6_pair_blocks_reduce_f32,
                    grm_int_create,
                    grm_int_destroy,
                    grm_int_score_batch,
                };
            }
            pub(super) use $mod_name::$vtable_name;
        };
    }

    #[cfg(jx_metal_bed2bit)]
    declare_backend_vtable!(metal_syms, METAL_VTABLE, "jx_metal_bed2bit");
    #[cfg(jx_cuda_bed2bit)]
    declare_backend_vtable!(cuda_syms, CUDA_VTABLE, "jx_cuda_bed2bit");
    #[cfg(jx_ascend_bed2bit)]
    declare_backend_vtable!(ascend_syms, ASCEND_VTABLE, "jx_ascend_bed2bit");

    extern "C" {
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_device_count() -> u32;
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_device_info(
            idx: u32,
            name_buf: *mut c_char,
            name_cap: usize,
            out_free_bytes: *mut u64,
            out_total_bytes: *mut u64,
        ) -> i32;
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_create(
            msl_source: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_max6_reduce_profile_take(out: *mut MetalMax6ReduceProfile);
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_create_packed_matrix_nocopy(
            ctx: *mut c_void,
            packed_aligned: *const u8,
            packed_aligned_bytes: usize,
            bytes_per_snp: u32,
            row_indices: *const u32,
            lut4: *const f32,
            m_rows: u32,
            n: u32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_pcg_resident_batch(
            ctx: *mut c_void,
            mat: *const c_void,
            mask_rm: *const u8,
            b_rm: *const f32,
            lambdas: *const f32,
            n_train_arr: *const u32,
            k: u32,
            max_iter: u32,
            tol: f64,
            tiny: f64,
            step_iters: u32,
            progress_cb: Option<unsafe extern "C" fn(*mut c_void, u32, f64, u32) -> i32>,
            progress_user: *mut c_void,
            out_x_rm: *mut f32,
            out_iters: *mut u32,
            out_converged: *mut u8,
            out_rel_res: *mut f64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_imp_em_hmm_batch(
            ctx: *mut c_void,
            packed_mismatches: *const u64,
            packed_words_len: usize,
            tracks: *const super::ImpEmTrackDesc,
            track_count: u32,
            recomb_prob: *const f32,
            genetic_dist_cm: *const f32,
            marker_count: u32,
            error_prob: f32,
            match_prob: f32,
            out_stats_f64: *mut f64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_imp_em_hmm_tiled_batch(
            ctx: *mut c_void,
            packed_mismatches: *const u64,
            packed_words_len: usize,
            tracks: *const super::ImpEmTrackDesc,
            track_count: u32,
            recomb_prob: *const f32,
            genetic_dist_cm: *const f32,
            marker_count: u32,
            tile_halo: u32,
            error_prob: f32,
            match_prob: f32,
            out_stats_f64: *mut f64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_imp_phase_baum_batch(
            ctx: *mut c_void,
            samples: *const super::ImpPhaseBaumSampleDesc,
            sample_count: u32,
            clusters: *const super::ImpPhaseBaumClusterDesc,
            clusters_len: usize,
            panel_chunks: *const u64,
            panel_chunks_len: usize,
            target_chunks: *const u64,
            target_chunks_len: usize,
            out_events: *mut super::ImpPhaseBaumEventOut,
            out_events_len: usize,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_imp_impute_upload_window(
            ctx: *mut c_void,
            clusters: *const super::ImpImputeClusterDesc,
            n_clusters: u32,
            cluster_codes: *const u32,
            cluster_codes_len: usize,
            cluster_members: *const u32,
            cluster_members_len: usize,
            ref_bits: *const u64,
            ref_bits_len: usize,
            union_to_out: *const u32,
            n_union_markers: usize,
            union_alpha: *const f32,
            n_ref_haps: u32,
            n_out_markers: u32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_metal_bed2bit)]
        pub(super) fn jx_metal_bed2bit_imp_impute_batch(
            ctx: *mut c_void,
            haps: *const super::ImpImputeHapDesc,
            hap_count: u32,
            seg_state_offsets: *const u32,
            seg_state_offsets_len: usize,
            donor_segs: *const super::ImpImputeDonorSeg,
            donor_segs_len: usize,
            query_codes: *const u32,
            query_codes_len: usize,
            out_posteriors: *mut f32,
            out_posteriors_len: usize,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        #[cfg(jx_cuda_bed2bit)]
        pub(super) fn jx_cuda_bed2bit_device_count() -> u32;
        #[cfg(jx_cuda_bed2bit)]
        pub(super) fn jx_cuda_bed2bit_device_info(
            idx: u32,
            name_buf: *mut c_char,
            name_cap: usize,
            out_free_bytes: *mut u64,
            out_total_bytes: *mut u64,
        ) -> i32;
        #[cfg(jx_cuda_bed2bit)]
        pub(super) fn jx_cuda_bed2bit_create(err_buf: *mut c_char, err_cap: usize) -> *mut c_void;
        #[cfg(jx_cuda_bed2bit)]
        pub(super) fn jx_cuda_bed2bit_pcg_resident_batch(
            ctx: *mut c_void,
            mat: *const c_void,
            mask_rm: *const u8,
            b_rm: *const f32,
            lambdas: *const f32,
            n_train_arr: *const u32,
            k: u32,
            max_iter: u32,
            tol: f64,
            tiny: f64,
            step_iters: u32,
            progress_cb: Option<unsafe extern "C" fn(*mut c_void, u32, f64, u32) -> i32>,
            progress_user: *mut c_void,
            out_x_rm: *mut f32,
            out_iters: *mut u32,
            out_converged: *mut u8,
            out_rel_res: *mut f64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_cuda_bed2bit)]
        pub(super) fn jx_cuda_bed2bit_imp_em_hmm_batch(
            ctx: *mut c_void,
            packed_mismatches: *const u64,
            packed_words_len: usize,
            tracks: *const super::ImpEmTrackDesc,
            track_count: u32,
            recomb_prob: *const f32,
            genetic_dist_cm: *const f32,
            marker_count: u32,
            error_prob: f32,
            match_prob: f32,
            out_stats_f64: *mut f64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_cuda_bed2bit)]
        pub(super) fn jx_cuda_bed2bit_imp_em_hmm_tiled_batch(
            ctx: *mut c_void,
            packed_mismatches: *const u64,
            packed_words_len: usize,
            tracks: *const super::ImpEmTrackDesc,
            track_count: u32,
            recomb_prob: *const f32,
            genetic_dist_cm: *const f32,
            marker_count: u32,
            tile_halo: u32,
            error_prob: f32,
            match_prob: f32,
            out_stats_f64: *mut f64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_cuda_bed2bit)]
        pub(super) fn jx_cuda_bed2bit_imp_phase_baum_batch(
            ctx: *mut c_void,
            samples: *const super::ImpPhaseBaumSampleDesc,
            sample_count: u32,
            clusters: *const super::ImpPhaseBaumClusterDesc,
            clusters_len: usize,
            panel_chunks: *const u64,
            panel_chunks_len: usize,
            target_chunks: *const u64,
            target_chunks_len: usize,
            out_events: *mut super::ImpPhaseBaumEventOut,
            out_events_len: usize,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_cuda_bed2bit)]
        pub(super) fn jx_cuda_bed2bit_imp_impute_upload_window(
            ctx: *mut c_void,
            clusters: *const super::ImpImputeClusterDesc,
            n_clusters: u32,
            cluster_codes: *const u32,
            cluster_codes_len: usize,
            cluster_members: *const u32,
            cluster_members_len: usize,
            ref_bits: *const u64,
            ref_bits_len: usize,
            union_to_out: *const u32,
            n_union_markers: usize,
            union_alpha: *const f32,
            n_ref_haps: u32,
            n_out_markers: u32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_cuda_bed2bit)]
        pub(super) fn jx_cuda_bed2bit_imp_impute_batch(
            ctx: *mut c_void,
            haps: *const super::ImpImputeHapDesc,
            hap_count: u32,
            seg_state_offsets: *const u32,
            seg_state_offsets_len: usize,
            donor_segs: *const super::ImpImputeDonorSeg,
            donor_segs_len: usize,
            query_codes: *const u32,
            query_codes_len: usize,
            out_posteriors: *mut f32,
            out_posteriors_len: usize,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_set_notice_callback(
            cb: Option<unsafe extern "C" fn(i32, *const c_char)>,
        );
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_device_count() -> u32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_device_info(
            idx: u32,
            name_buf: *mut c_char,
            name_cap: usize,
            out_free_bytes: *mut u64,
            out_total_bytes: *mut u64,
        ) -> i32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_create(err_buf: *mut c_char, err_cap: usize)
            -> *mut c_void;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_rsvd_host_scratch_peaks(
            ctx: *mut c_void,
            init_rows: u32,
            ztz_rows: u32,
            n: u32,
            k: u32,
            include_streaming_staging: u32,
            out_init_peak: *mut u64,
            out_ztz_peak: *mut u64,
        );
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_can_materialize_dense_f32(
            ctx: *const c_void,
            m_rows: u32,
            n: u32,
        ) -> i32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_rsvd_resident_peaks(
            ctx: *mut c_void,
            init_rows: u32,
            ztz_rows: u32,
            n: u32,
            k: u32,
            allow_dense_materialize: u32,
            out_init_dev: *mut u64,
            out_ztz_dev: *mut u64,
            out_init_host: *mut u64,
            out_ztz_host: *mut u64,
        );
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_packed_matrix_needs_stream_staging(
            mat: *const c_void,
        ) -> i32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_packed_matrix_is_device_resident(mat: *const c_void)
            -> i32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_packed_matrix_set_dense_materialize(
            mat: *mut c_void,
            allow: u32,
        );
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_ztz_resident_capped(
            ctx: *mut c_void,
            mat: *const c_void,
            v_rm: *const f32,
            k: u32,
            out_y_f64: *mut f64,
            accumulate_into_out: u32,
            staging_budget_cap_bytes: u64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_ztz_chunk_capped(
            ctx: *mut c_void,
            packed: *const u8,
            packed_bytes: usize,
            bytes_per_snp: u32,
            row_indices: *const u32,
            lut4: *const f32,
            m_rows: u32,
            n: u32,
            v_rm: *const f32,
            k: u32,
            out_y_f64: *mut f64,
            accumulate_into_out: u32,
            staging_budget_cap_bytes: u64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_pcg_resident_batch(
            ctx: *mut c_void,
            mat: *const c_void,
            mask_rm: *const u8,
            b_rm: *const f32,
            lambdas: *const f32,
            n_train_arr: *const u32,
            k: u32,
            max_iter: u32,
            tol: f64,
            tiny: f64,
            step_iters: u32,
            progress_cb: Option<unsafe extern "C" fn(*mut c_void, u32, f64, u32) -> i32>,
            progress_user: *mut c_void,
            out_x_rm: *mut f32,
            out_iters: *mut u32,
            out_converged: *mut u8,
            out_rel_res: *mut f64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_gemm_adj_resident_slice_capped(
            ctx: *mut c_void,
            mat: *const c_void,
            row_start: u32,
            row_count: u32,
            t_rm: *const f32,
            t_len: usize,
            k: u32,
            out_y_f64: *mut f64,
            out_y_len: usize,
            accumulate_into_out: u32,
            staging_budget_cap_bytes: u64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        #[cfg(jx_ascend_bed2bit)]
        pub(super) fn jx_ascend_bed2bit_gemm_adj_chunk_capped(
            ctx: *mut c_void,
            packed_ptr: *const u8,
            packed_len: usize,
            bytes_per_snp: u32,
            row_indices_u32: *const u32,
            lut4_ptr: *const f32,
            m_rows: u32,
            n: u32,
            t_rm: *const f32,
            t_len: usize,
            k: u32,
            out_y_f64: *mut f64,
            out_y_len: usize,
            accumulate_into_out: u32,
            staging_budget_cap_bytes: u64,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
    }

    #[cfg(jx_metal_bed2bit)]
    pub(super) const METAL_KERNELS_SRC: &str = include_str!("kernels.metal");

    pub(super) fn c_err_to_string(buf: &[c_char]) -> String {
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    #[cfg(jx_metal_bed2bit)]
    pub(super) fn make_c_string(s: &str) -> Result<CString, String> {
        CString::new(s).map_err(|_| "MSL source contains interior NUL byte".to_string())
    }
}

/// Process-wide GPU/NPU context for 2-bit PLINK BED linear algebra.
pub(crate) struct Bed2BitGpuContext {
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    raw: *mut std::ffi::c_void,
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    vtable: &'static gpu_ffi::BackendVtable,
    backend_tag: String,
    device_name: String,
}

#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Send for Bed2BitGpuContext {}
#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Sync for Bed2BitGpuContext {}

impl Drop for Bed2BitGpuContext {
    fn drop(&mut self) {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        unsafe {
            if !self.raw.is_null() {
                (self.vtable.destroy)(self.raw);
                self.raw = std::ptr::null_mut();
            }
        }
    }
}

/// Pre-uploaded, padded RHS matrix `V(N, K)` residing in GPU/NPU memory.
pub(crate) struct Bed2BitRhsMatrix {
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    raw: *mut std::ffi::c_void,
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    vtable: &'static gpu_ffi::BackendVtable,
    n: usize,
    k: usize,
}

#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Send for Bed2BitRhsMatrix {}
#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Sync for Bed2BitRhsMatrix {}

impl Drop for Bed2BitRhsMatrix {
    fn drop(&mut self) {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        unsafe {
            if !self.raw.is_null() {
                (self.vtable.destroy_rhs)(self.raw);
                self.raw = std::ptr::null_mut();
            }
        }
    }
}

/// Persistent 2-bit packed PLINK BED matrix + per-SNP LUTs residing in GPU/NPU memory.
/// Amortizes upload cost across repeated `Z^T(Z V)` calls (e.g. 20–100+ PCG iterations).
static LIVE_GPU_RESIDENT_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(crate) struct Bed2BitPackedMatrix {
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    raw: *mut std::ffi::c_void,
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    vtable: &'static gpu_ffi::BackendVtable,
    m_rows: usize,
    n: usize,
    resident_bytes: u64,
    _pinned_host_owner: Option<Arc<dyn std::any::Any + Send + Sync>>,
    created_epoch: u64,
}

#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Send for Bed2BitPackedMatrix {}
#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Sync for Bed2BitPackedMatrix {}

impl Bed2BitPackedMatrix {
    #[inline]
    pub(crate) fn is_nocopy_pinned(&self) -> bool {
        self._pinned_host_owner.is_some()
    }

    /// Writes a contiguous block of `row_count` packed 2-bit SNP rows starting at `row_start`
    /// into a matrix allocated by `Bed2BitGpuContext::create_packed_matrix_streaming`.
    pub(crate) fn write_rows(
        &mut self,
        row_start: usize,
        row_count: usize,
        src_packed: &[u8],
    ) -> Result<(), String> {
        if row_count == 0 {
            return Ok(());
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let st_u32 = u32::try_from(row_start).map_err(|_| "row_start exceeds u32::MAX")?;
            let cnt_u32 = u32::try_from(row_count).map_err(|_| "row_count exceeds u32::MAX")?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.packed_matrix_write_rows)(
                    self.raw,
                    st_u32,
                    cnt_u32,
                    src_packed.as_ptr(),
                    src_packed.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (row_start, src_packed);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Writes a contiguous block of `row_count * 4` LUT floats starting at `row_start`.
    pub(crate) fn write_luts(
        &mut self,
        row_start: usize,
        row_count: usize,
        src_lut4: &[f32],
    ) -> Result<(), String> {
        if row_count == 0 {
            return Ok(());
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let st_u32 = u32::try_from(row_start).map_err(|_| "row_start exceeds u32::MAX")?;
            let cnt_u32 = u32::try_from(row_count).map_err(|_| "row_count exceeds u32::MAX")?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.packed_matrix_write_luts)(
                    self.raw,
                    st_u32,
                    cnt_u32,
                    src_lut4.as_ptr(),
                    src_lut4.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (row_start, src_lut4);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }
}

impl Drop for Bed2BitPackedMatrix {
    fn drop(&mut self) {
        if self.resident_bytes > 0 {
            let mut cur = LIVE_GPU_RESIDENT_BYTES.load(std::sync::atomic::Ordering::Relaxed);
            while let Err(next) = LIVE_GPU_RESIDENT_BYTES.compare_exchange_weak(
                cur,
                cur.saturating_sub(self.resident_bytes),
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                cur = next;
            }
            self.resident_bytes = 0;
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        unsafe {
            if !self.raw.is_null() {
                (self.vtable.destroy_packed_matrix)(self.raw);
                self.raw = std::ptr::null_mut();
            }
        }
        self._pinned_host_owner = None;
    }
}

static GLOBAL_GPU_CTX: OnceLock<Result<Arc<Bed2BitGpuContext>, String>> = OnceLock::new();

struct NativeNoticeScope {
    id: u64,
    queue: Vec<(String, String)>,
}

struct NativeNoticeState {
    next_scope_id: u64,
    scopes: Vec<NativeNoticeScope>,
}

static NATIVE_NOTICE_STATE: OnceLock<Mutex<NativeNoticeState>> = OnceLock::new();

thread_local! {
    static THREAD_NATIVE_NOTICE_SCOPES: std::cell::RefCell<Vec<u64>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static THREAD_LEGACY_NOTICE_SCOPES: std::cell::RefCell<Vec<u64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn lock_native_notice_state() -> std::sync::MutexGuard<'static, NativeNoticeState> {
    let mutex = NATIVE_NOTICE_STATE.get_or_init(|| {
        Mutex::new(NativeNoticeState {
            next_scope_id: 1,
            scopes: Vec::new(),
        })
    });
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn push_thread_notice_scope(scope_id: u64) {
    THREAD_NATIVE_NOTICE_SCOPES.with(|cell| {
        cell.borrow_mut().push(scope_id);
    });
}

fn remove_thread_notice_scope(scope_id: u64) {
    THREAD_NATIVE_NOTICE_SCOPES.with(|cell| {
        let mut stack = cell.borrow_mut();
        if let Some(pos) = stack.iter().rposition(|&id| id == scope_id) {
            stack.remove(pos);
        }
    });
}

fn push_thread_legacy_scope(scope_id: u64) {
    THREAD_LEGACY_NOTICE_SCOPES.with(|cell| {
        cell.borrow_mut().push(scope_id);
    });
}

fn remove_thread_legacy_scope(scope_id: u64) {
    THREAD_LEGACY_NOTICE_SCOPES.with(|cell| {
        let mut stack = cell.borrow_mut();
        if let Some(pos) = stack.iter().rposition(|&id| id == scope_id) {
            stack.remove(pos);
        }
    });
}

fn find_live_thread_scope_id(state: &NativeNoticeState) -> Option<u64> {
    THREAD_NATIVE_NOTICE_SCOPES.with(|cell| {
        let mut stack = cell.borrow_mut();
        stack.retain(|id| state.scopes.iter().any(|s| s.id == *id));
        stack.last().copied()
    })
}

fn find_live_thread_legacy_scope_id(state: &NativeNoticeState) -> Option<u64> {
    THREAD_LEGACY_NOTICE_SCOPES.with(|cell| {
        let mut stack = cell.borrow_mut();
        stack.retain(|id| state.scopes.iter().any(|s| s.id == *id));
        stack.last().copied()
    })
}

fn pop_live_thread_legacy_scope_id(state: &NativeNoticeState) -> Option<u64> {
    THREAD_LEGACY_NOTICE_SCOPES.with(|cell| {
        let mut stack = cell.borrow_mut();
        stack.retain(|id| state.scopes.iter().any(|s| s.id == *id));
        stack.pop()
    })
}

pub(crate) fn current_native_notice_scope_id() -> Option<u64> {
    let state = lock_native_notice_state();
    find_live_thread_scope_id(&state)
}

pub(crate) struct NativeNoticeScopeGuard {
    pushed_id: Option<u64>,
}

impl Drop for NativeNoticeScopeGuard {
    fn drop(&mut self) {
        if let Some(scope_id) = self.pushed_id.take() {
            remove_thread_notice_scope(scope_id);
        }
    }
}

pub(crate) fn enter_native_notice_scope(scope_id: Option<u64>) -> NativeNoticeScopeGuard {
    if let Some(id) = scope_id {
        push_thread_notice_scope(id);
    }
    NativeNoticeScopeGuard {
        pushed_id: scope_id,
    }
}

fn push_native_notice_scope(state: &mut NativeNoticeState) -> u64 {
    let scope_id = state.next_scope_id;
    state.next_scope_id = state.next_scope_id.saturating_add(1).max(1);
    state.scopes.push(NativeNoticeScope {
        id: scope_id,
        queue: Vec::new(),
    });
    scope_id
}

fn drain_scope_queue(state: &mut NativeNoticeState, scope_id: u64) -> Vec<(String, String)> {
    if let Some(scope) = state.scopes.iter_mut().find(|s| s.id == scope_id) {
        std::mem::take(&mut scope.queue)
    } else {
        Vec::new()
    }
}

fn remove_scope_and_drain(state: &mut NativeNoticeState, scope_id: u64) -> Vec<(String, String)> {
    if let Some(idx) = state.scopes.iter().position(|s| s.id == scope_id) {
        state.scopes.remove(idx).queue
    } else {
        Vec::new()
    }
}

/// Buffer a native info/warning notice when a Python `RunReporter` is active,
/// routing to the current thread's active scope first to isolate concurrent
/// reporters across threads, and falling back to the latest active scope for
/// unmanaged background threads or stderr for standalone invocations.
pub(crate) fn emit_native_notice(level: &str, message: &str) {
    let text = message.trim();
    if text.is_empty() {
        return;
    }
    {
        let mut state = lock_native_notice_state();
        let target_scope = match find_live_thread_scope_id(&state) {
            Some(scope_id) => state.scopes.iter_mut().find(|s| s.id == scope_id),
            None => state.scopes.last_mut(),
        };
        if let Some(active_scope) = target_scope {
            active_scope
                .queue
                .push((level.to_ascii_lowercase(), text.to_string()));
            return;
        }
    }
    if level.eq_ignore_ascii_case("info") {
        eprintln!("{text}");
    } else if text.starts_with("Warning:") || text.starts_with("warning:") {
        eprintln!("{text}");
    } else {
        eprintln!("Warning: {text}");
    }
}

#[pyfunction]
pub fn begin_native_warning_capture_scope() -> u64 {
    let mut state = lock_native_notice_state();
    let scope_id = push_native_notice_scope(&mut state);
    push_thread_notice_scope(scope_id);
    scope_id
}

#[pyfunction]
pub fn drain_native_warnings_for_scope(scope_id: u64) -> Vec<(String, String)> {
    let mut state = lock_native_notice_state();
    drain_scope_queue(&mut state, scope_id)
}

/// Atomically close a specific capture scope and return only its buffered notices
/// under a single lock so overlapping `RunReporter` instances remain isolated.
#[pyfunction]
pub fn end_native_warning_capture_scope(scope_id: u64) -> Vec<(String, String)> {
    let mut state = lock_native_notice_state();
    remove_thread_notice_scope(scope_id);
    remove_thread_legacy_scope(scope_id);
    remove_scope_and_drain(&mut state, scope_id)
}

#[pyfunction]
pub fn set_native_warning_capture(enabled: bool) {
    let mut state = lock_native_notice_state();
    if enabled {
        let scope_id = push_native_notice_scope(&mut state);
        push_thread_notice_scope(scope_id);
        push_thread_legacy_scope(scope_id);
    } else if let Some(scope_id) = pop_live_thread_legacy_scope_id(&state) {
        remove_thread_notice_scope(scope_id);
        let _ = remove_scope_and_drain(&mut state, scope_id);
    }
}

#[pyfunction]
pub fn drain_native_warnings() -> Vec<(String, String)> {
    let mut state = lock_native_notice_state();
    if let Some(scope_id) = find_live_thread_legacy_scope_id(&state) {
        drain_scope_queue(&mut state, scope_id)
    } else {
        Vec::new()
    }
}

/// Atomically close the current thread's legacy capture scope and drain its
/// buffered notices under a single lock without touching any other thread's scope.
#[pyfunction]
pub fn end_native_warning_capture_and_drain() -> Vec<(String, String)> {
    let mut state = lock_native_notice_state();
    if let Some(scope_id) = pop_live_thread_legacy_scope_id(&state) {
        remove_thread_notice_scope(scope_id);
        remove_scope_and_drain(&mut state, scope_id)
    } else {
        Vec::new()
    }
}

#[cfg(jx_ascend_bed2bit)]
unsafe extern "C" fn jx_rust_ascend_notice_cb(level: i32, msg: *const std::ffi::c_char) {
    if msg.is_null() {
        return;
    }
    if let Ok(text) = unsafe { std::ffi::CStr::from_ptr(msg) }.to_str() {
        let lvl = if level == 0 { "info" } else { "warning" };
        emit_native_notice(lvl, text);
    }
}

/// Emit a one-time fallback warning (matching the macOS LAPACK fallback hint style)
/// when an initialized GPU/NPU backend cannot run a stage and JanusX falls back to CPU.
pub(crate) fn emit_gpu_fallback_warning(stage: &str, backend: &str, reason: &str) {
    static WARNED: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let key = format!("{stage}:{backend}:{reason}");
    let set = WARNED.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if let Ok(mut guard) = set.lock() {
        if !guard.insert(key) {
            return;
        }
    }
    emit_native_notice(
        "warning",
        &format!(
            "{backend} acceleration in {stage} was unavailable or skipped ({reason}); JanusX used CPU instead (pass -device cpu or set JX_BED2BIT_GPU=off to silence)."
        ),
    );
}

impl Bed2BitGpuContext {
    /// Returns the process-wide cached GPU/NPU context, or an error if unavailable.
    pub(crate) fn global() -> Result<Arc<Self>, String> {
        GLOBAL_GPU_CTX
            .get_or_init(Self::try_init)
            .as_ref()
            .map(Arc::clone)
            .map_err(Clone::clone)
    }

    /// Returns a GPU/NPU context if enabled by `JX_BED2BIT_GPU` (`auto` or forced) and available
    /// for the given workload. Used for verified high-speedup paths (rrBLUP-PCG, HE).
    pub(crate) fn maybe_for_workload(
        rows: usize,
        n: usize,
        k: usize,
    ) -> Result<Option<Arc<Self>>, String> {
        let mode = Bed2BitGpuMode::from_env();
        if mode == Bed2BitGpuMode::Off {
            return Ok(None);
        }
        if mode == Bed2BitGpuMode::Auto {
            let work = (rows as u64)
                .saturating_mul(n as u64)
                .saturating_mul(k as u64);
            if work < AUTO_MIN_WORK_ELEMENTS {
                return Ok(None);
            }
        }
        if mode == Bed2BitGpuMode::Force {
            return Self::maybe_for_opt_in_workload();
        }
        Ok(Self::global().ok())
    }

    /// Returns a GPU/NPU context bypassing `AUTO_MIN_WORK_ELEMENTS` (used by explicit
    /// `force_enable` callers and unit tests), while still honoring `JX_BED2BIT_GPU=off`.
    pub(crate) fn maybe_for_forced_workload() -> Result<Option<Arc<Self>>, String> {
        let mode = Bed2BitGpuMode::from_env();
        if mode == Bed2BitGpuMode::Off {
            return Ok(None);
        }
        if mode == Bed2BitGpuMode::Force {
            return Self::maybe_for_opt_in_workload();
        }
        Ok(Self::global().ok())
    }

    /// Returns a GPU/NPU context ONLY when explicitly requested (`JX_BED2BIT_GPU=metal|cuda|ascend|on|1|force`).
    /// Used for opt-in paths (FvLMM, GLM/LM) whose default auto-enablement is not yet warranted.
    pub(crate) fn maybe_for_opt_in_workload() -> Result<Option<Arc<Self>>, String> {
        if Bed2BitGpuMode::from_env() != Bed2BitGpuMode::Force {
            return Ok(None);
        }
        Self::global().map(Some).map_err(|reason| {
            format!("Could not initialize the requested accelerator: {reason}. Run 'jx -device' to inspect available devices.")
        })
    }

    #[cfg(jx_metal_bed2bit)]
    fn try_init_metal() -> Result<Arc<Self>, String> {
        let c_src = gpu_ffi::make_c_string(gpu_ffi::METAL_KERNELS_SRC)?;
        let mut err_buf = [0 as std::ffi::c_char; 1024];
        let raw = unsafe {
            gpu_ffi::jx_metal_bed2bit_create(c_src.as_ptr(), err_buf.as_mut_ptr(), err_buf.len())
        };
        if raw.is_null() {
            return Err(gpu_ffi::c_err_to_string(&err_buf));
        }
        let vtable = &gpu_ffi::METAL_VTABLE;
        let mut name_buf = [0 as std::ffi::c_char; 256];
        let name_len = unsafe { (vtable.device_name)(raw, name_buf.as_mut_ptr(), name_buf.len()) };
        let device_name = if name_len > 0 {
            gpu_ffi::c_err_to_string(&name_buf)
        } else {
            "Apple Metal GPU".to_string()
        };
        Ok(Arc::new(Self {
            raw,
            vtable,
            backend_tag: "metal".to_string(),
            device_name,
        }))
    }

    #[cfg(jx_cuda_bed2bit)]
    fn try_init_cuda() -> Result<Arc<Self>, String> {
        let mut err_buf = [0 as std::ffi::c_char; 1024];
        let raw = unsafe { gpu_ffi::jx_cuda_bed2bit_create(err_buf.as_mut_ptr(), err_buf.len()) };
        if raw.is_null() {
            return Err(gpu_ffi::c_err_to_string(&err_buf));
        }
        let vtable = &gpu_ffi::CUDA_VTABLE;
        let mut name_buf = [0 as std::ffi::c_char; 256];
        let name_len = unsafe { (vtable.device_name)(raw, name_buf.as_mut_ptr(), name_buf.len()) };
        let device_name = if name_len > 0 {
            gpu_ffi::c_err_to_string(&name_buf)
        } else {
            "NVIDIA CUDA GPU".to_string()
        };
        Ok(Arc::new(Self {
            raw,
            vtable,
            backend_tag: "cuda".to_string(),
            device_name,
        }))
    }

    #[cfg(jx_ascend_bed2bit)]
    fn try_init_ascend() -> Result<Arc<Self>, String> {
        unsafe {
            gpu_ffi::jx_ascend_set_notice_callback(Some(jx_rust_ascend_notice_cb));
        }
        let mut err_buf = [0 as std::ffi::c_char; 1024];
        let raw = unsafe { gpu_ffi::jx_ascend_bed2bit_create(err_buf.as_mut_ptr(), err_buf.len()) };
        if raw.is_null() {
            return Err(gpu_ffi::c_err_to_string(&err_buf));
        }
        let vtable = &gpu_ffi::ASCEND_VTABLE;
        let mut name_buf = [0 as std::ffi::c_char; 256];
        let name_len = unsafe { (vtable.device_name)(raw, name_buf.as_mut_ptr(), name_buf.len()) };
        let device_name = if name_len > 0 {
            gpu_ffi::c_err_to_string(&name_buf)
        } else {
            "Huawei Ascend NPU".to_string()
        };
        Ok(Arc::new(Self {
            raw,
            vtable,
            backend_tag: "ascend".to_string(),
            device_name,
        }))
    }

    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    fn try_init() -> Result<Arc<Self>, String> {
        let pref = Bed2BitGpuMode::preferred_backend_from_env();
        let mut errors: Vec<String> = Vec::new();

        if let PreferredBackend::GlobalIndex(global_idx) = pref {
            let devices = enumerate_gpu_devices();
            let Some(dev) = devices.get(global_idx as usize) else {
                return Err(format!(
                    "requested device 'gpu{global_idx}' not found (detected {} GPU/NPU device(s))",
                    devices.len()
                ));
            };
            let local_str = dev.local_index.to_string();
            match dev.backend.as_str() {
                "metal" => {
                    #[cfg(jx_metal_bed2bit)]
                    {
                        std::env::set_var("JX_METAL_DEVICE_ID", &local_str);
                        return Self::try_init_metal();
                    }
                }
                "cuda" => {
                    #[cfg(jx_cuda_bed2bit)]
                    {
                        std::env::set_var("JX_CUDA_DEVICE_ID", &local_str);
                        return Self::try_init_cuda();
                    }
                }
                "ascend" => {
                    #[cfg(jx_ascend_bed2bit)]
                    {
                        std::env::set_var("JX_ASCEND_DEVICE_ID", &local_str);
                        return Self::try_init_ascend();
                    }
                }
                _ => {}
            }
            return Err(format!(
                "requested device 'gpu{global_idx}' backend '{}' is unavailable",
                dev.backend
            ));
        }

        if matches!(pref, PreferredBackend::Any | PreferredBackend::Metal(_)) {
            #[cfg(jx_metal_bed2bit)]
            {
                if let PreferredBackend::Metal(Some(idx)) = pref {
                    std::env::set_var("JX_METAL_DEVICE_ID", idx.to_string());
                }
                match Self::try_init_metal() {
                    Ok(ctx) => return Ok(ctx),
                    Err(e) => errors.push(format!("metal: {e}")),
                }
            }
            #[cfg(not(jx_metal_bed2bit))]
            if matches!(pref, PreferredBackend::Metal(_)) {
                errors.push("metal backend is not enabled on this target platform".to_string());
            }
        }

        if matches!(pref, PreferredBackend::Any | PreferredBackend::Cuda(_)) {
            #[cfg(jx_cuda_bed2bit)]
            {
                if let PreferredBackend::Cuda(Some(idx)) = pref {
                    std::env::set_var("JX_CUDA_DEVICE_ID", idx.to_string());
                }
                match Self::try_init_cuda() {
                    Ok(ctx) => return Ok(ctx),
                    Err(e) => errors.push(format!("cuda: {e}")),
                }
            }
            #[cfg(not(jx_cuda_bed2bit))]
            if matches!(pref, PreferredBackend::Cuda(_)) {
                errors.push("cuda backend is not enabled on this target platform".to_string());
            }
        }

        if matches!(pref, PreferredBackend::Any | PreferredBackend::Ascend(_)) {
            #[cfg(jx_ascend_bed2bit)]
            {
                if let PreferredBackend::Ascend(Some(idx)) = pref {
                    std::env::set_var("JX_ASCEND_DEVICE_ID", idx.to_string());
                }
                match Self::try_init_ascend() {
                    Ok(ctx) => return Ok(ctx),
                    Err(e) => errors.push(format!("ascend: {e}")),
                }
            }
            #[cfg(not(jx_ascend_bed2bit))]
            if matches!(pref, PreferredBackend::Ascend(_)) {
                errors.push("ascend backend is not enabled on this target platform".to_string());
            }
        }

        if errors.is_empty() {
            Err("no GPU/NPU backend available on this target platform".to_string())
        } else {
            Err(errors.join("; "))
        }
    }

    #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
    fn try_init() -> Result<Arc<Self>, String> {
        Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
    }

    pub(crate) fn backend_tag(&self) -> &str {
        &self.backend_tag
    }

    pub(crate) fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Upper-bound estimate of Metal + host scratch memory (bytes) required for
    /// `Z^T(Z V)` / `Z^T T` with slab row count `m_rows`, sample count `n`, and block width `k`.
    /// Matches `metal_bridge.mm`'s `choose_k_tile`, `choose_n_strips` (up to 64 strips),
    /// `MAX_T_BYTES = 128 MiB` intermediate `T` buffer, and up to 3 live host `f64` accumulators.
    #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
    pub(crate) fn estimate_ztz_scratch_bytes(m_rows: usize, n: usize, k: usize) -> u64 {
        if m_rows == 0 || n == 0 || k == 0 {
            return 0;
        }
        let bps = (n as u64).saturating_add(3) / 4;
        let padded_n = bps.saturating_mul(4);
        let k_u64 = k as u64;
        let k_tile = if k_u64 <= 1 {
            1u64
        } else if k_u64 <= 8 {
            8u64
        } else if k_u64 <= 16 {
            16u64
        } else {
            32u64
        };
        let k_pad = if k_tile == 1 {
            1u64
        } else {
            ((k_u64.saturating_add(k_tile - 1)) / k_tile).saturating_mul(k_tile)
        };
        const MAX_T_BYTES: u64 = 128 * 1024 * 1024;
        let row_t_bytes = k_pad.saturating_mul(4).max(4);
        let max_slab_rows = ((MAX_T_BYTES / row_t_bytes) & !31u64).max(32);
        let slab_rows_cap = (m_rows as u64).min(max_slab_rows);
        let n_strips = if slab_rows_cap >= 8192 {
            64u64
        } else if slab_rows_cap >= 2048 {
            32u64
        } else if slab_rows_cap >= 512 {
            16u64
        } else if slab_rows_cap >= 128 {
            8u64
        } else {
            1u64
        };
        let v_bytes = padded_n.saturating_mul(k_pad).saturating_mul(4);
        let y_bytes = v_bytes;
        let t_bytes = slab_rows_cap.saturating_mul(k_pad).saturating_mul(4);
        let partials_bytes = n_strips
            .saturating_mul(padded_n)
            .saturating_mul(k_pad)
            .saturating_mul(4);
        // Up to 3 simultaneous host f64 accumulators (caller scratch + Rust streaming acc + C++ chunk_acc).
        let host_f64 = 3u64
            .saturating_mul(n as u64)
            .saturating_mul(k_u64)
            .saturating_mul(8);
        v_bytes
            .saturating_add(y_bytes)
            .saturating_add(t_bytes)
            .saturating_add(partials_bytes)
            .saturating_add(host_f64)
    }

    /// Returns the total bytes currently retained across reusable Metal staging buffers.
    pub(crate) fn current_staging_bytes(&self) -> u64 {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            unsafe { (self.vtable.current_staging_bytes)(self.raw) }
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            0
        }
    }

    /// Simulates the two-stage RSVD Metal execution sequence (`init_proj` with `init_rows`
    /// followed by `ztz` with `ztz_rows`) on the actual retained Metal staging capacities.
    /// Returns `(init_gpu_peak_bytes, ztz_gpu_peak_bytes)` including 25% growth headroom
    /// and transient old+new buffer overlap when Stage 2 expands Stage 1 buffers.
    pub(crate) fn rsvd_gpu_scratch_peaks(
        &self,
        init_rows: usize,
        ztz_rows: usize,
        n: usize,
        k: usize,
        include_streaming_staging: bool,
    ) -> (u64, u64) {
        if n == 0 || k == 0 {
            return (0, 0);
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let init_u32 = u32::try_from(init_rows).unwrap_or(u32::MAX);
            let ztz_u32 = u32::try_from(ztz_rows).unwrap_or(u32::MAX);
            let n_u32 = u32::try_from(n).unwrap_or(u32::MAX);
            let k_u32 = u32::try_from(k).unwrap_or(u32::MAX);
            let mut init_peak = 0u64;
            let mut ztz_peak = 0u64;
            unsafe {
                (self.vtable.rsvd_scratch_peaks)(
                    self.raw,
                    init_u32,
                    ztz_u32,
                    n_u32,
                    k_u32,
                    if include_streaming_staging { 1 } else { 0 },
                    &mut init_peak,
                    &mut ztz_peak,
                );
            }
            (init_peak, ztz_peak)
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let extra = |rows: usize| -> u64 {
                if include_streaming_staging {
                    let bps = (n as u64).saturating_add(3) / 4;
                    (rows as u64).saturating_mul(bps.saturating_add(16))
                } else {
                    0
                }
            };
            let init_peak =
                Self::estimate_ztz_scratch_bytes(init_rows, n, k).saturating_add(extra(init_rows));
            let ztz_peak =
                Self::estimate_ztz_scratch_bytes(ztz_rows, n, k).saturating_add(extra(ztz_rows));
            (init_peak, ztz_peak)
        }
    }

    /// Simulates retained + grown pinned host staging buffers used during RSVD
    /// (`init_proj` followed by `ztz`) according to the bridge's active unpack path.
    /// Returns `(init_host_pinned_bytes, ztz_host_pinned_bytes)` (`(0, 0)` on backends
    /// that do not allocate separate pinned host panel staging).
    pub(crate) fn rsvd_host_scratch_peaks(
        &self,
        init_rows: usize,
        ztz_rows: usize,
        n: usize,
        k: usize,
        include_streaming_staging: bool,
    ) -> (u64, u64) {
        if n == 0 || k == 0 {
            return (0, 0);
        }
        #[cfg(jx_ascend_bed2bit)]
        {
            if self.backend_tag == "ascend" {
                let init_u32 = u32::try_from(init_rows).unwrap_or(u32::MAX);
                let ztz_u32 = u32::try_from(ztz_rows).unwrap_or(u32::MAX);
                let n_u32 = u32::try_from(n).unwrap_or(u32::MAX);
                let k_u32 = u32::try_from(k).unwrap_or(u32::MAX);
                let mut init_peak = 0u64;
                let mut ztz_peak = 0u64;
                unsafe {
                    gpu_ffi::jx_ascend_bed2bit_rsvd_host_scratch_peaks(
                        self.raw,
                        init_u32,
                        ztz_u32,
                        n_u32,
                        k_u32,
                        if include_streaming_staging { 1 } else { 0 },
                        &mut init_peak,
                        &mut ztz_peak,
                    );
                }
                return (init_peak, ztz_peak);
            }
        }
        let _ = (init_rows, ztz_rows, include_streaming_staging);
        (0, 0)
    }

    /// Returns `true` if a created `Bed2BitPackedMatrix` fell back to host RAM while
    /// the on-device unpack kernel is active (meaning resident operations will allocate
    /// compact streaming staging buffers on both device and pinned host memory).
    /// Returns `true` if the Ascend bridge would currently materialize a full dense FP32
    /// copy for a resident matrix of shape `(m_rows, n)` (only possible when the on-device
    /// unpack kernel is disabled).
    pub(crate) fn can_materialize_dense_f32(&self, m_rows: usize, n: usize) -> bool {
        #[cfg(jx_ascend_bed2bit)]
        {
            if self.backend_tag == "ascend" {
                let m_u32 = u32::try_from(m_rows).unwrap_or(u32::MAX);
                let n_u32 = u32::try_from(n).unwrap_or(u32::MAX);
                return unsafe {
                    gpu_ffi::jx_ascend_bed2bit_can_materialize_dense_f32(self.raw, m_u32, n_u32)
                        != 0
                };
            }
        }
        let _ = (m_rows, n);
        false
    }

    /// Simulates resident `(init_dev, ztz_dev, init_host, ztz_host)` peaks under an explicit
    /// `allow_dense_materialize` policy so device & host accounting share one atomic decision.
    pub(crate) fn rsvd_resident_peaks(
        &self,
        init_rows: usize,
        ztz_rows: usize,
        n: usize,
        k: usize,
        allow_dense_materialize: bool,
    ) -> (u64, u64, u64, u64) {
        if n == 0 || k == 0 {
            return (0, 0, 0, 0);
        }
        #[cfg(jx_ascend_bed2bit)]
        {
            if self.backend_tag == "ascend" {
                let init_u32 = u32::try_from(init_rows).unwrap_or(u32::MAX);
                let ztz_u32 = u32::try_from(ztz_rows).unwrap_or(u32::MAX);
                let n_u32 = u32::try_from(n).unwrap_or(u32::MAX);
                let k_u32 = u32::try_from(k).unwrap_or(u32::MAX);
                let mut init_dev = 0u64;
                let mut ztz_dev = 0u64;
                let mut init_host = 0u64;
                let mut ztz_host = 0u64;
                unsafe {
                    gpu_ffi::jx_ascend_bed2bit_rsvd_resident_peaks(
                        self.raw,
                        init_u32,
                        ztz_u32,
                        n_u32,
                        k_u32,
                        if allow_dense_materialize { 1 } else { 0 },
                        &mut init_dev,
                        &mut ztz_dev,
                        &mut init_host,
                        &mut ztz_host,
                    );
                }
                return (init_dev, ztz_dev, init_host, ztz_host);
            }
        }
        let _ = allow_dense_materialize;
        let (init_dev, ztz_dev) = self.rsvd_gpu_scratch_peaks(init_rows, ztz_rows, n, k, false);
        (init_dev, ztz_dev, 0, 0)
    }

    pub(crate) fn packed_matrix_needs_stream_staging(&self, mat: &Bed2BitPackedMatrix) -> bool {
        #[cfg(jx_ascend_bed2bit)]
        {
            if self.backend_tag == "ascend" {
                return unsafe {
                    gpu_ffi::jx_ascend_bed2bit_packed_matrix_needs_stream_staging(mat.raw) != 0
                };
            }
        }
        let _ = mat;
        false
    }

    /// Returns whether `mat` actually resides in GPU/NPU device memory (false when Ascend fell
    /// back to host RAM due to unpack kernel disabled or HBM allocation failure).
    pub(crate) fn packed_matrix_is_device_resident(&self, mat: &Bed2BitPackedMatrix) -> bool {
        #[cfg(jx_ascend_bed2bit)]
        {
            if self.backend_tag == "ascend" {
                return unsafe {
                    gpu_ffi::jx_ascend_bed2bit_packed_matrix_is_device_resident(mat.raw) != 0
                };
            }
        }
        let _ = mat;
        true
    }

    /// Locks the approved dense FP32 materialization policy onto a resident matrix so
    /// execution can downgrade to single-slab on tighter HBM but never silently upgrade
    /// past the budget approved by the caller.
    pub(crate) fn set_packed_matrix_dense_materialize(
        &self,
        mat: &Bed2BitPackedMatrix,
        allow: bool,
    ) {
        #[cfg(jx_ascend_bed2bit)]
        {
            if self.backend_tag == "ascend" {
                unsafe {
                    gpu_ffi::jx_ascend_bed2bit_packed_matrix_set_dense_materialize(
                        mat.raw,
                        if allow { 1 } else { 0 },
                    );
                }
            }
        }
        let _ = (mat, allow);
    }

    /// Returns the live GPU-resident packed matrix footprint tracked by JanusX.
    pub(crate) fn current_resident_bytes(&self) -> u64 {
        LIVE_GPU_RESIDENT_BYTES.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Returns the usable remaining GPU memory budget in bytes (including reusable
    /// staging buffers) under the 95% live available memory ceiling, subtracting
    /// already-allocated JanusX resident matrices from explicit `JX_VRAM_LIMIT_BYTES`
    /// (`-vram-limit`) and, on unified-memory Metal devices, accounting for live
    /// host RSS against `JX_RAM_LIMIT_BYTES` (`-ram-limit`) without double-counting
    /// shared resident buffers.
    pub(crate) fn gpu_budget_bytes(&self) -> u64 {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        let max_ws = unsafe { (self.vtable.max_working_set_bytes)(self.raw) };
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        let max_ws = 0u64;
        if max_ws == 0 {
            return 0;
        }
        let resident_now = self.current_resident_bytes();
        let mut budget = max_ws;
        if let Some(vram_lim) = std::env::var("JX_VRAM_LIMIT_BYTES")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
        {
            let vram_remaining = vram_lim.saturating_sub(resident_now);
            budget = budget.min(vram_remaining);
        }
        if self.backend_tag().eq_ignore_ascii_case("metal") {
            if let Some(host_lim) = std::env::var("JX_RAM_LIMIT_BYTES")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .filter(|&v| v > 0)
            {
                let (rss, _vms) = crate::sysinfo::sysinfo_process_memory_bytes(None);
                // On Apple Silicon unified memory, shared Metal buffers are reflected in
                // process footprint/RSS; taking `rss.max(resident_now)` avoids both
                // under-counting CPU RAM and double-counting shared GPU buffers.
                let unified_used = rss.max(resident_now);
                let host_remaining = host_lim.saturating_sub(unified_used);
                budget = budget.min(host_remaining);
            }
        }
        budget
    }

    /// Plans a chunk row count for 2-slot double-buffered GPU streaming within the
    /// 95% live available working-set budget.
    ///
    /// Automatically accounts for `self.current_staging_bytes()` (which all GPU
    /// backends include in `max_working_set_bytes()`), subtracts `reserved_bytes`,
    /// divides the remainder across 2 live ping-pong slots capped to
    /// `slot_cap_bytes`, and aligns down to 32 rows when >= 32. Returns `None` if
    /// the remaining budget cannot accommodate even `min_rows` per slot.
    pub(crate) fn plan_double_buffer_chunk_rows(
        &self,
        reserved_bytes: u64,
        bytes_per_row: u64,
        slot_cap_bytes: u64,
        min_rows: usize,
        max_rows: usize,
        total_rows: usize,
    ) -> Option<usize> {
        plan_double_buffer_chunk_rows_from_budget(
            self.gpu_budget_bytes(),
            self.current_staging_bytes(),
            reserved_bytes,
            bytes_per_row,
            slot_cap_bytes,
            min_rows,
            max_rows,
            total_rows,
        )
    }

    /// Returns whether a total peak GPU memory footprint fits within 95% of the
    /// GPU's currently available working set (leaving 5% headroom).
    pub(crate) fn can_hold_peak_bytes(&self, peak_bytes: u64) -> bool {
        let budget = self.gpu_budget_bytes();
        budget > 0 && peak_bytes <= budget
    }

    /// Returns whether a resident packed matrix of `(packed_bytes + lut_bytes)` fits safely
    /// within the GPU's 95% live available memory budget (leaving 5% headroom plus scratch space).
    pub(crate) fn can_hold_resident(&self, packed_bytes: usize, m_rows: usize) -> bool {
        let scratch = self.current_staging_bytes().max(256 * 1024 * 1024);
        self.can_hold_resident_with_scratch(packed_bytes, m_rows, scratch)
    }

    /// Returns whether a resident packed matrix plus explicit `extra_scratch_bytes` fits
    /// within 95% of the GPU's live available working set.
    pub(crate) fn can_hold_resident_with_scratch(
        &self,
        packed_bytes: usize,
        m_rows: usize,
        extra_scratch_bytes: u64,
    ) -> bool {
        let need = (packed_bytes as u64)
            .saturating_add((m_rows as u64).saturating_mul(16))
            .saturating_add(extra_scratch_bytes);
        self.can_hold_peak_bytes(need)
    }

    /// Uploads `U_sub(n, n)` (passed as row-major `u_t_sub = U_sub^T`) expanded to
    /// `U_full(n_samples_full, n)` where excluded BED sample rows are zero-filled.
    /// This enables zero-decode 2-bit GPU rotation for arbitrary unique sample subsets/orders.
    pub(crate) fn prepare_ut_with_sample_idx_f32(
        &self,
        u_t_sub: &[f32],
        n_samples_full: usize,
        sample_identity: bool,
        sample_idx: &[usize],
    ) -> Result<Bed2BitRhsMatrix, String> {
        let n = sample_idx.len();
        if n == 0 || n_samples_full == 0 {
            return Err("prepare_ut_with_sample_idx_f32: empty dimensions".to_string());
        }
        if u_t_sub.len() < n.saturating_mul(n) {
            return Err("prepare_ut_with_sample_idx_f32: u_t_sub too small".to_string());
        }
        if sample_identity {
            return self.prepare_rhs_f32(u_t_sub, n, n, true);
        }
        let mut seen = vec![false; n_samples_full];
        for &sid in sample_idx {
            if sid >= n_samples_full || seen[sid] {
                return Err(
                    "prepare_ut_with_sample_idx_f32: invalid or duplicate sample index".to_string(),
                );
            }
            seen[sid] = true;
        }
        let mut u_full = vec![0.0_f32; n_samples_full.saturating_mul(n)];
        for (out_j, &sid) in sample_idx.iter().enumerate() {
            let dst_row = &mut u_full[sid * n..(sid + 1) * n];
            for col in 0..n {
                dst_row[col] = u_t_sub[col * n + out_j];
            }
        }
        self.prepare_rhs_f32(&u_full, n_samples_full, n, false)
    }

    /// Uploads a row-major `rhs_sub(n, k)` expanded to `rhs_full(n_samples_full, k)` where
    /// excluded BED sample rows are zero-filled (used by GLM for `[y, Q]`).
    pub(crate) fn prepare_rhs_with_sample_idx_f32(
        &self,
        rhs_sub: &[f32],
        n_samples_full: usize,
        k: usize,
        sample_identity: bool,
        sample_idx: &[usize],
    ) -> Result<Bed2BitRhsMatrix, String> {
        let n = sample_idx.len();
        if n == 0 || k == 0 || n_samples_full == 0 {
            return Err("prepare_rhs_with_sample_idx_f32: empty dimensions".to_string());
        }
        if rhs_sub.len() < n.saturating_mul(k) {
            return Err("prepare_rhs_with_sample_idx_f32: rhs_sub too small".to_string());
        }
        if sample_identity {
            return self.prepare_rhs_f32(rhs_sub, n, k, false);
        }
        let mut seen = vec![false; n_samples_full];
        for &sid in sample_idx {
            if sid >= n_samples_full || seen[sid] {
                return Err(
                    "prepare_rhs_with_sample_idx_f32: invalid or duplicate sample index"
                        .to_string(),
                );
            }
            seen[sid] = true;
        }
        let mut rhs_full = vec![0.0_f32; n_samples_full.saturating_mul(k)];
        for (out_j, &sid) in sample_idx.iter().enumerate() {
            let src_row = &rhs_sub[out_j * k..(out_j + 1) * k];
            let dst_row = &mut rhs_full[sid * k..(sid + 1) * k];
            dst_row.copy_from_slice(src_row);
        }
        self.prepare_rhs_f32(&rhs_full, n_samples_full, k, false)
    }

    /// Uploads a row-major RHS matrix `V(n, k)` (or `V^T(k, n)` when `rhs_is_transposed = true`)
    /// into GPU shared memory, padded for `simdgroup_matrix` tiling.
    pub(crate) fn prepare_rhs_f32(
        &self,
        rhs_data: &[f32],
        n: usize,
        k: usize,
        rhs_is_transposed: bool,
    ) -> Result<Bed2BitRhsMatrix, String> {
        if n == 0 || k == 0 {
            return Err("prepare_rhs_f32: n and k must be > 0".to_string());
        }
        if rhs_data.len() < n.saturating_mul(k) {
            return Err(format!(
                "prepare_rhs_f32: rhs_data too small (got {}, need {})",
                rhs_data.len(),
                n.saturating_mul(k)
            ));
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32::MAX".to_string())?;
            let k_u32 = u32::try_from(k).map_err(|_| "k exceeds u32::MAX".to_string())?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let raw = unsafe {
                (self.vtable.prepare_rhs)(
                    self.raw,
                    rhs_data.as_ptr(),
                    n_u32,
                    k_u32,
                    if rhs_is_transposed { 1 } else { 0 },
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(Bed2BitRhsMatrix {
                raw,
                vtable: self.vtable,
                n,
                k,
            })
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = rhs_is_transposed;
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Uploads a persistent 2-bit packed BED matrix + LUTs into GPU shared memory
    /// for repeated `ztz_resident_f64` calls (e.g. rrBLUP-PCG iterations or HE probe batches).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_packed_matrix(
        &self,
        packed_flat: &[u8],
        bytes_per_snp: usize,
        row_indices_u32: Option<&[u32]>,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
    ) -> Result<Bed2BitPackedMatrix, String> {
        if m_rows == 0 || n == 0 {
            return Err("create_packed_matrix: m_rows and n must be > 0".to_string());
        }
        if lut4.len() < m_rows.saturating_mul(4) {
            return Err("create_packed_matrix: lut4 too small".to_string());
        }
        if let Some(ridx) = row_indices_u32 {
            if ridx.len() < m_rows {
                return Err("create_packed_matrix: row_indices_u32 too small".to_string());
            }
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let bps_u32 =
                u32::try_from(bytes_per_snp).map_err(|_| "bytes_per_snp exceeds u32::MAX")?;
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX")?;
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32::MAX")?;
            let ridx_ptr = row_indices_u32
                .map(|s| s.as_ptr())
                .unwrap_or(std::ptr::null());
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let raw = unsafe {
                (self.vtable.create_packed_matrix)(
                    self.raw,
                    packed_flat.as_ptr(),
                    packed_flat.len(),
                    bps_u32,
                    ridx_ptr,
                    lut4.as_ptr(),
                    m_u32,
                    n_u32,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            let resident_bytes = (m_rows as u64)
                .saturating_mul(bytes_per_snp as u64)
                .saturating_add((m_rows as u64).saturating_mul(16));
            LIVE_GPU_RESIDENT_BYTES
                .fetch_add(resident_bytes, std::sync::atomic::Ordering::Relaxed);
            Ok(Bed2BitPackedMatrix {
                raw,
                vtable: self.vtable,
                m_rows,
                n,
                resident_bytes,
                _pinned_host_owner: None,
                created_epoch: shared_gpu_resident_cache_epoch(),
            })
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (packed_flat, bytes_per_snp, row_indices_u32);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Allocates a contiguous resident 2-bit GPU matrix (`m_rows * bytes_per_snp`) whose packed
    /// rows will be streamed in chunks via `Bed2BitPackedMatrix::write_rows`.
    /// Avoids allocating an extra multi-GB host copy when preloading a `WindowedBedMatrix`.
    pub(crate) fn create_packed_matrix_streaming(
        &self,
        bytes_per_snp: usize,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
    ) -> Result<Bed2BitPackedMatrix, String> {
        if m_rows == 0 || n == 0 {
            return Err("create_packed_matrix_streaming: m_rows and n must be > 0".to_string());
        }
        if !lut4.is_empty() && lut4.len() < m_rows.saturating_mul(4) {
            return Err("create_packed_matrix_streaming: lut4 too small".to_string());
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let bps_u32 =
                u32::try_from(bytes_per_snp).map_err(|_| "bytes_per_snp exceeds u32::MAX")?;
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX")?;
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32::MAX")?;
            let lut_ptr = if lut4.is_empty() {
                std::ptr::null()
            } else {
                lut4.as_ptr()
            };
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let raw = unsafe {
                (self.vtable.create_packed_matrix_uninit)(
                    self.raw,
                    bps_u32,
                    lut_ptr,
                    m_u32,
                    n_u32,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            let resident_bytes = (m_rows as u64)
                .saturating_mul(bytes_per_snp as u64)
                .saturating_add((m_rows as u64).saturating_mul(16));
            LIVE_GPU_RESIDENT_BYTES
                .fetch_add(resident_bytes, std::sync::atomic::Ordering::Relaxed);
            Ok(Bed2BitPackedMatrix {
                raw,
                vtable: self.vtable,
                m_rows,
                n,
                resident_bytes,
                _pinned_host_owner: None,
                created_epoch: shared_gpu_resident_cache_epoch(),
            })
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = bytes_per_snp;
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Wraps a page-aligned host packed BED buffer into a Metal `MTLBuffer` with
    /// `newBufferWithBytesNoCopy` (zero extra packed allocation) while keeping `host_owner` alive.
    pub(crate) fn create_packed_matrix_nocopy(
        &self,
        host_owner: Arc<dyn std::any::Any + Send + Sync>,
        packed_aligned_ptr: *const u8,
        packed_aligned_bytes: usize,
        bytes_per_snp: usize,
        row_indices_u32: Option<&[u32]>,
        lut4: Option<&[f32]>,
        m_rows: usize,
        n: usize,
    ) -> Result<Bed2BitPackedMatrix, String> {
        #[cfg(jx_metal_bed2bit)]
        {
            if self.backend_tag() != "metal" {
                return Err("create_packed_matrix_nocopy is only supported on Metal backend".to_string());
            }
            if m_rows == 0 || n == 0 || packed_aligned_ptr.is_null() || packed_aligned_bytes == 0 {
                return Err("create_packed_matrix_nocopy: invalid dimensions or null pointer".to_string());
            }
            if let Some(ridx) = row_indices_u32 {
                if ridx.len() < m_rows {
                    return Err("create_packed_matrix_nocopy: row_indices_u32 too small".to_string());
                }
            }
            if let Some(luts) = lut4 {
                if luts.len() < m_rows.saturating_mul(4) {
                    return Err("create_packed_matrix_nocopy: lut4 too small".to_string());
                }
            }
            let bps_u32 = u32::try_from(bytes_per_snp).map_err(|_| "bytes_per_snp exceeds u32::MAX")?;
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX")?;
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32::MAX")?;
            let ridx_ptr = row_indices_u32.map_or(std::ptr::null(), |s| s.as_ptr());
            let lut_ptr = lut4.map_or(std::ptr::null(), |s| s.as_ptr());
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let raw = unsafe {
                gpu_ffi::jx_metal_bed2bit_create_packed_matrix_nocopy(
                    self.raw,
                    packed_aligned_ptr,
                    packed_aligned_bytes,
                    bps_u32,
                    ridx_ptr,
                    lut_ptr,
                    m_u32,
                    n_u32,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            let resident_bytes = (m_rows as u64)
                .saturating_mul(16)
                .saturating_add(row_indices_u32.map_or(0, |r| (r.len() as u64).saturating_mul(4)));
            LIVE_GPU_RESIDENT_BYTES
                .fetch_add(resident_bytes, std::sync::atomic::Ordering::Relaxed);
            Ok(Bed2BitPackedMatrix {
                raw,
                vtable: self.vtable,
                m_rows,
                n,
                resident_bytes,
                _pinned_host_owner: Some(host_owner),
                created_epoch: shared_gpu_resident_cache_epoch(),
            })
        }
        #[cfg(not(jx_metal_bed2bit))]
        {
            let _ = (
                host_owner,
                packed_aligned_ptr,
                packed_aligned_bytes,
                bytes_per_snp,
                row_indices_u32,
                lut4,
                m_rows,
                n,
            );
            Err("create_packed_matrix_nocopy is only supported on Metal backend".to_string())
        }
    }

    /// Wraps a `-pg` `ResidentPackedBed` directly into a Metal `MTLBuffer`
    /// with `newBufferWithBytesNoCopy` (zero packed-BED memory duplication),
    /// returning a descriptive error on any precondition or Metal allocation failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_packed_matrix_from_resident_nocopy(
        &self,
        res_bed: &Arc<crate::gload::ResidentPackedBed>,
        bytes_per_snp: usize,
        row_indices: Option<&[usize]>,
        lut4: Option<&[f32]>,
        m_rows: usize,
        n: usize,
        extra_peak_bytes: u64,
    ) -> Result<Bed2BitPackedMatrix, String> {
        if !self.backend_tag().eq_ignore_ascii_case("metal") {
            return Err(format!(
                "resident nocopy is only supported on metal backend (got {})",
                self.backend_tag()
            ));
        }
        if m_rows == 0 || n == 0 {
            return Err(format!(
                "invalid resident nocopy matrix dimensions (m_rows={m_rows}, n={n})"
            ));
        }
        // Capture cache epoch BEFORE checking res_bed.is_active() so any concurrent
        // clear_resident_packed_bed() (which sets active=false then bumps epoch)
        // guarantees created_epoch < new_epoch and blocks stale publish.
        let created_epoch = shared_gpu_resident_cache_epoch();
        if !res_bed.is_active() {
            return Err("resident packed BED is no longer active".to_string());
        }
        if res_bed.bytes_per_snp != bytes_per_snp {
            return Err(format!(
                "resident packed BED bytes_per_snp mismatch: resident={} expected={bytes_per_snp}",
                res_bed.bytes_per_snp
            ));
        }
        let Some((packed_ptr, packed_aligned_bytes)) = res_bed.packed_bed_page_aligned() else {
            return Err(format!(
                "resident packed BED is not page-aligned or unavailable (n_snps={}, bytes_per_snp={})",
                res_bed.n_snps, res_bed.bytes_per_snp
            ));
        };
        let row_indices_u32: Option<Vec<u32>> = if let Some(ridx) = row_indices {
            if ridx.len() < m_rows {
                return Err(format!(
                    "row_indices length {} < m_rows {m_rows}",
                    ridx.len()
                ));
            }
            let ridx = &ridx[..m_rows];
            if m_rows <= res_bed.n_snps && ridx.iter().enumerate().all(|(i, &r)| r == i) {
                None
            } else {
                let mut mapped = Vec::with_capacity(m_rows);
                for &r in ridx {
                    if r >= res_bed.n_snps {
                        return Err(format!(
                            "row index {r} out of range for resident packed BED (n_snps={})",
                            res_bed.n_snps
                        ));
                    }
                    let r_u32 = u32::try_from(r).map_err(|_| {
                        format!("row index {r} exceeds u32::MAX for resident nocopy")
                    })?;
                    mapped.push(r_u32);
                }
                Some(mapped)
            }
        } else if m_rows <= res_bed.n_snps {
            None
        } else {
            return Err(format!(
                "m_rows {m_rows} exceeds resident packed BED n_snps {}",
                res_bed.n_snps
            ));
        };
        let lut_bytes = (m_rows as u64).saturating_mul(16);
        let ridx_bytes = row_indices_u32
            .as_ref()
            .map_or(0, |v| (v.len() as u64).saturating_mul(4));
        let need_bytes = lut_bytes
            .saturating_add(ridx_bytes)
            .saturating_add(extra_peak_bytes);
        if !self.can_hold_peak_bytes(need_bytes) {
            return Err(format!(
                "GPU peak memory budget check failed for resident nocopy: need_bytes={need_bytes} (lut_bytes={lut_bytes}, ridx_bytes={ridx_bytes}, extra_peak_bytes={extra_peak_bytes}, m_rows={m_rows}, n={n}, packed_aligned_bytes={packed_aligned_bytes})"
            ));
        }
        let mut mat = self
            .create_packed_matrix_nocopy(
                Arc::clone(res_bed) as Arc<dyn std::any::Any + Send + Sync>,
                packed_ptr,
                packed_aligned_bytes,
                bytes_per_snp,
                row_indices_u32.as_deref(),
                lut4,
                m_rows,
                n,
            )
            .map_err(|e| {
                format!(
                    "create_packed_matrix_nocopy failed (m_rows={m_rows}, n={n}, bytes_per_snp={bytes_per_snp}, packed_aligned_bytes={packed_aligned_bytes}, has_row_indices={}): {e}",
                    row_indices_u32.is_some()
                )
            })?;
        mat.created_epoch = created_epoch;
        Ok(mat)
    }

    /// Attempts to wrap a `-pg` `ResidentPackedBed` directly into a Metal `MTLBuffer`
    /// with `newBufferWithBytesNoCopy` (zero packed-BED memory duplication).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_create_packed_matrix_from_resident_nocopy(
        &self,
        res_bed: &Arc<crate::gload::ResidentPackedBed>,
        bytes_per_snp: usize,
        row_indices: Option<&[usize]>,
        lut4: Option<&[f32]>,
        m_rows: usize,
        n: usize,
        extra_peak_bytes: u64,
    ) -> Option<Bed2BitPackedMatrix> {
        self.create_packed_matrix_from_resident_nocopy(
            res_bed,
            bytes_per_snp,
            row_indices,
            lut4,
            m_rows,
            n,
            extra_peak_bytes,
        )
        .ok()
    }

    /// Computes the total sum-of-squares across all rows of a resident 2-bit GPU matrix
    /// weighted by per-sample multiplicities `sample_mult` (length `padded_n = ((n + 3) / 4) * 4`).
    /// - `centered = true`: per-row centered sum-of-squares (rrBLUP `iter0_ss` / trace).
    /// - `centered = false`: per-row raw sum-of-squares (HE `k_diag_sum_squares`).
    pub(crate) fn resident_ss_f64(
        &self,
        mat: &Bed2BitPackedMatrix,
        sample_mult: &[u32],
        centered: bool,
    ) -> Result<f64, String> {
        if mat.m_rows == 0 || mat.n == 0 {
            return Ok(0.0);
        }
        let padded_n = ((mat.n + 3) / 4) * 4;
        if sample_mult.len() < padded_n {
            return Err(format!(
                "resident_ss_f64: sample_mult too small (got {}, need {})",
                sample_mult.len(),
                padded_n
            ));
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let padded_n_u32 =
                u32::try_from(padded_n).map_err(|_| "padded_n exceeds u32::MAX".to_string())?;
            let mut out_ss = 0.0_f64;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.resident_ss)(
                    self.raw,
                    mat.raw,
                    sample_mult.as_ptr(),
                    padded_n_u32,
                    if centered { 1 } else { 0 },
                    &mut out_ss,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            if !out_ss.is_finite() || out_ss < 0.0 {
                return Err(format!(
                    "resident_ss_f64: backend {} returned non-finite or negative sum-of-squares ({out_ss})",
                    self.backend_tag
                ));
            }
            Ok(out_ss)
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (mat, sample_mult, centered);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Batched single-pass sum-of-squares for `k` sample-multiplicity vectors packed
    /// contiguously as `[k, padded_n]` in `sample_mults_rm`.
    pub(crate) fn resident_ss_batch_f64(
        &self,
        mat: &Bed2BitPackedMatrix,
        sample_mults_rm: &[u32],
        k: usize,
        centered: bool,
    ) -> Result<Vec<f64>, String> {
        if k == 0 {
            return Ok(Vec::new());
        }
        if mat.m_rows == 0 || mat.n == 0 {
            return Ok(vec![0.0_f64; k]);
        }
        let padded_n = ((mat.n + 3) / 4) * 4;
        let need_len = k.saturating_mul(padded_n);
        if sample_mults_rm.len() < need_len {
            return Err(format!(
                "resident_ss_batch_f64: sample_mults_rm too small (got {}, need {})",
                sample_mults_rm.len(),
                need_len
            ));
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let padded_n_u32 =
                u32::try_from(padded_n).map_err(|_| "padded_n exceeds u32::MAX".to_string())?;
            let k_u32 = u32::try_from(k).map_err(|_| "k exceeds u32::MAX".to_string())?;
            let mut out_ss = vec![0.0_f64; k];
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.resident_ss_batch)(
                    self.raw,
                    mat.raw,
                    sample_mults_rm.as_ptr(),
                    padded_n_u32,
                    k_u32,
                    if centered { 1 } else { 0 },
                    out_ss.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            for (c, &v) in out_ss.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    return Err(format!(
                        "resident_ss_batch_f64: backend {} returned non-finite or negative sum-of-squares at col {c} ({v})",
                        self.backend_tag
                    ));
                }
            }
            Ok(out_ss)
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (mat, sample_mults_rm, k, centered);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Computes `out_y_f64(n, k) [+]= Z_2bit^T * (Z_2bit * v_rm(n, k))` against a resident GPU matrix.
    pub(crate) fn ztz_resident_f64(
        &self,
        mat: &Bed2BitPackedMatrix,
        v_rm: &[f32],
        k: usize,
        out_y_f64: &mut [f64],
        accumulate: bool,
    ) -> Result<(), String> {
        self.ztz_resident_f64_capped(mat, v_rm, k, out_y_f64, accumulate, 0)
    }

    pub(crate) fn ztz_resident_f64_capped(
        &self,
        mat: &Bed2BitPackedMatrix,
        v_rm: &[f32],
        k: usize,
        out_y_f64: &mut [f64],
        accumulate: bool,
        staging_budget_cap_bytes: u64,
    ) -> Result<(), String> {
        if mat.m_rows == 0 || mat.n == 0 || k == 0 {
            return Ok(());
        }
        let need = mat.n.saturating_mul(k);
        if v_rm.len() < need || out_y_f64.len() < need {
            return Err("ztz_resident_f64: v_rm or out_y_f64 buffer too small".to_string());
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let k_u32 = u32::try_from(k).map_err(|_| "k exceeds u32::MAX".to_string())?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            #[cfg(jx_ascend_bed2bit)]
            if self.backend_tag == "ascend" && staging_budget_cap_bytes > 0 {
                let rc = unsafe {
                    gpu_ffi::jx_ascend_bed2bit_ztz_resident_capped(
                        self.raw,
                        mat.raw,
                        v_rm.as_ptr(),
                        k_u32,
                        out_y_f64.as_mut_ptr(),
                        if accumulate { 1 } else { 0 },
                        staging_budget_cap_bytes,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                if rc != 0 {
                    return Err(gpu_ffi::c_err_to_string(&err_buf));
                }
                return Ok(());
            }
            let _ = staging_budget_cap_bytes;
            let rc = unsafe {
                (self.vtable.ztz_resident)(
                    self.raw,
                    mat.raw,
                    v_rm.as_ptr(),
                    k_u32,
                    out_y_f64.as_mut_ptr(),
                    if accumulate { 1 } else { 0 },
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (mat, v_rm, out_y_f64, accumulate, staging_budget_cap_bytes);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Runs the entire dual-space PCG loop on GPU for a full-resident 2-bit matrix (CUDA / Metal / Ascend).
    /// Controlled by `JX_RRBLUP_PCG_GPU_LOOP` (`1`/`0`); when unset, defaults ON for Ascend and
    /// for CUDA when `allow_cuda_default` is true (e.g. full-resident Identity 5-fold batch PCG).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pcg_resident_batch_f32<F>(
        &self,
        mat: &Bed2BitPackedMatrix,
        mask_rm: &[u8],
        b_rm: &[f32],
        lambdas: &[f32],
        n_train_arr: &[u32],
        k: usize,
        max_iter: usize,
        tol: f64,
        tiny: f64,
        step_iters: usize,
        allow_cuda_default: bool,
        mut on_progress: F,
    ) -> Option<Result<(Vec<f32>, Vec<usize>, Vec<bool>, Vec<f64>, Vec<GpuPcgStopReason>), String>>
    where
        F: FnMut(usize, f64, bool) -> Result<(), String>,
    {
        let default_enabled =
            self.backend_tag() == "ascend" || (self.backend_tag() == "cuda" && allow_cuda_default);
        let enabled = match std::env::var("JX_RRBLUP_PCG_GPU_LOOP") {
            Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => true,
                "0" | "false" | "off" | "no" => false,
                "" => default_enabled,
                _ => default_enabled,
            },
            Err(_) => default_enabled,
        };
        if !enabled {
            return None;
        }
        #[cfg(any(jx_cuda_bed2bit, jx_metal_bed2bit, jx_ascend_bed2bit))]
        {
            use std::ffi::{c_char, c_void};

            let tag = self.backend_tag();
            let supported = matches!(tag, "cuda" | "metal" | "ascend");
            if !supported {
                return None;
            }
            let n = mat.n;
            let need = n.saturating_mul(k);
            if k == 0
                || mask_rm.len() < need
                || b_rm.len() < need
                || lambdas.len() < k
                || n_train_arr.len() < k
            {
                return Some(Err(
                    "pcg_resident_batch_f32: input buffer length mismatch".to_string()
                ));
            }
            let k_u32 = match u32::try_from(k) {
                Ok(v) => v,
                Err(_) => return Some(Err("pcg_resident_batch_f32: k exceeds u32".to_string())),
            };
            let max_iter_u32 = match u32::try_from(max_iter) {
                Ok(v) => v,
                Err(_) => {
                    return Some(Err(
                        "pcg_resident_batch_f32: max_iter exceeds u32".to_string()
                    ))
                }
            };
            let step_u32 = u32::try_from(step_iters.max(1)).unwrap_or(u32::MAX);

            struct ProgressBridge<'a, G> {
                cb: &'a mut G,
                err: Option<String>,
            }
            unsafe extern "C" fn trampoline<G: FnMut(usize, f64, bool) -> Result<(), String>>(
                user_data: *mut c_void,
                iters_now: u32,
                max_rel_res: f64,
                all_done: u32,
            ) -> i32 {
                let bridge = &mut *(user_data as *mut ProgressBridge<'_, G>);
                match (bridge.cb)(iters_now as usize, max_rel_res, all_done != 0) {
                    Ok(()) => 0,
                    Err(e) => {
                        bridge.err = Some(e);
                        1
                    }
                }
            }
            let mut bridge = ProgressBridge {
                cb: &mut on_progress,
                err: None,
            };
            let mut out_x_rm = vec![0.0_f32; need];
            let mut out_iters_u32 = vec![0u32; k];
            let mut out_conv_u8 = vec![0u8; k];
            let mut out_rel_res = vec![0.0_f64; k];
            let mut err_buf = [0 as c_char; 512];
            let rc = match tag {
                #[cfg(jx_cuda_bed2bit)]
                "cuda" => unsafe {
                    gpu_ffi::jx_cuda_bed2bit_pcg_resident_batch(
                        self.raw,
                        mat.raw,
                        mask_rm.as_ptr(),
                        b_rm.as_ptr(),
                        lambdas.as_ptr(),
                        n_train_arr.as_ptr(),
                        k_u32,
                        max_iter_u32,
                        tol,
                        tiny,
                        step_u32,
                        Some(trampoline::<F>),
                        (&mut bridge as *mut ProgressBridge<'_, F>) as *mut c_void,
                        out_x_rm.as_mut_ptr(),
                        out_iters_u32.as_mut_ptr(),
                        out_conv_u8.as_mut_ptr(),
                        out_rel_res.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                #[cfg(jx_metal_bed2bit)]
                "metal" => unsafe {
                    gpu_ffi::jx_metal_bed2bit_pcg_resident_batch(
                        self.raw,
                        mat.raw,
                        mask_rm.as_ptr(),
                        b_rm.as_ptr(),
                        lambdas.as_ptr(),
                        n_train_arr.as_ptr(),
                        k_u32,
                        max_iter_u32,
                        tol,
                        tiny,
                        step_u32,
                        Some(trampoline::<F>),
                        (&mut bridge as *mut ProgressBridge<'_, F>) as *mut c_void,
                        out_x_rm.as_mut_ptr(),
                        out_iters_u32.as_mut_ptr(),
                        out_conv_u8.as_mut_ptr(),
                        out_rel_res.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                #[cfg(jx_ascend_bed2bit)]
                "ascend" => unsafe {
                    gpu_ffi::jx_ascend_bed2bit_pcg_resident_batch(
                        self.raw,
                        mat.raw,
                        mask_rm.as_ptr(),
                        b_rm.as_ptr(),
                        lambdas.as_ptr(),
                        n_train_arr.as_ptr(),
                        k_u32,
                        max_iter_u32,
                        tol,
                        tiny,
                        step_u32,
                        Some(trampoline::<F>),
                        (&mut bridge as *mut ProgressBridge<'_, F>) as *mut c_void,
                        out_x_rm.as_mut_ptr(),
                        out_iters_u32.as_mut_ptr(),
                        out_conv_u8.as_mut_ptr(),
                        out_rel_res.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                _ => return None,
            };
            if let Some(cb_err) = bridge.err {
                return Some(Err(cb_err));
            }
            if rc != 0 {
                return Some(Err(gpu_ffi::c_err_to_string(&err_buf)));
            }
            let out_iters: Vec<usize> = out_iters_u32.into_iter().map(|v| v as usize).collect();
            let out_stop: Vec<GpuPcgStopReason> = out_conv_u8
                .iter()
                .map(|&v| GpuPcgStopReason::from_u8(v))
                .collect();
            let out_conv: Vec<bool> = out_conv_u8.into_iter().map(|v| v == 1).collect();
            return Some(Ok((out_x_rm, out_iters, out_conv, out_rel_res, out_stop)));
        }
        #[cfg(not(any(jx_cuda_bed2bit, jx_metal_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                mat,
                mask_rm,
                b_rm,
                lambdas,
                n_train_arr,
                k,
                max_iter,
                tol,
                tiny,
                step_iters,
                &mut on_progress,
            );
            None
        }
    }

    /// Executes batched Beagle EM-HMM parameter estimation on GPU (Metal or CUDA).
    /// Returns `None` if the active backend does not implement this kernel.
    /// Each returned `[f64; 3]` is `[mismatch_probability_sum, switch_distance_cm_sum, switch_probability_sum]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn imp_em_hmm_batch_f32(
        &self,
        packed_mismatches: &[u64],
        tracks: &[ImpEmTrackDesc],
        recomb_prob: &[f32],
        genetic_dist_cm: &[f32],
        error_prob: f32,
        match_prob: f32,
    ) -> Option<Result<Vec<[f64; 3]>, String>> {
        #[cfg(any(jx_cuda_bed2bit, jx_metal_bed2bit))]
        {
            let tag = self.backend_tag();
            if tag != "cuda" && tag != "metal" {
                return None;
            }
            if tracks.is_empty() {
                return Some(Ok(Vec::new()));
            }
            if recomb_prob.is_empty() || recomb_prob.len() != genetic_dist_cm.len() {
                return Some(Err(
                    "imp_em_hmm_batch_f32: recomb_prob and genetic_dist_cm must be non-empty and equal length"
                        .to_string(),
                ));
            }
            let track_count_u32 = match u32::try_from(tracks.len()) {
                Ok(v) => v,
                Err(_) => return Some(Err("imp_em_hmm_batch_f32: track_count overflows u32".to_string())),
            };
            let marker_count_u32 = match u32::try_from(recomb_prob.len()) {
                Ok(v) => v,
                Err(_) => return Some(Err("imp_em_hmm_batch_f32: marker_count overflows u32".to_string())),
            };
            let mut out_flat = vec![0.0_f64; tracks.len() * 3];
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = match tag {
                #[cfg(jx_cuda_bed2bit)]
                "cuda" => unsafe {
                    gpu_ffi::jx_cuda_bed2bit_imp_em_hmm_batch(
                        self.raw,
                        packed_mismatches.as_ptr(),
                        packed_mismatches.len(),
                        tracks.as_ptr(),
                        track_count_u32,
                        recomb_prob.as_ptr(),
                        genetic_dist_cm.as_ptr(),
                        marker_count_u32,
                        error_prob,
                        match_prob,
                        out_flat.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                #[cfg(jx_metal_bed2bit)]
                "metal" => unsafe {
                    gpu_ffi::jx_metal_bed2bit_imp_em_hmm_batch(
                        self.raw,
                        packed_mismatches.as_ptr(),
                        packed_mismatches.len(),
                        tracks.as_ptr(),
                        track_count_u32,
                        recomb_prob.as_ptr(),
                        genetic_dist_cm.as_ptr(),
                        marker_count_u32,
                        error_prob,
                        match_prob,
                        out_flat.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                _ => return None,
            };
            if rc != 0 {
                return Some(Err(gpu_ffi::c_err_to_string(&err_buf)));
            }
            let mut out = Vec::with_capacity(tracks.len());
            for chunk in out_flat.chunks_exact(3) {
                out.push([chunk[0], chunk[1], chunk[2]]);
            }
            return Some(Ok(out));
        }
        #[cfg(not(any(jx_cuda_bed2bit, jx_metal_bed2bit)))]
        {
            let _ = (
                packed_mismatches,
                tracks,
                recomb_prob,
                genetic_dist_cm,
                error_prob,
                match_prob,
            );
            None
        }
    }

    /// Executes Overlap-Tile parallel EM-HMM (TILE_CORE=256, dynamic TILE_HALO, Option-C
    /// non-negative switch numerator) on Metal or CUDA. Returns `None` if unsupported.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn imp_em_hmm_tiled_batch_f32(
        &self,
        packed_mismatches: &[u64],
        tracks: &[ImpEmTrackDesc],
        recomb_prob: &[f32],
        genetic_dist_cm: &[f32],
        tile_halo: u32,
        error_prob: f32,
        match_prob: f32,
    ) -> Option<Result<Vec<[f64; 3]>, String>> {
        #[cfg(any(jx_cuda_bed2bit, jx_metal_bed2bit))]
        {
            let tag = self.backend_tag();
            if tag != "cuda" && tag != "metal" {
                return None;
            }
            if tracks.is_empty() {
                return Some(Ok(Vec::new()));
            }
            if recomb_prob.is_empty() || recomb_prob.len() != genetic_dist_cm.len() {
                return Some(Err(
                    "imp_em_hmm_tiled_batch_f32: recomb_prob and genetic_dist_cm must be non-empty and equal length"
                        .to_string(),
                ));
            }
            let track_count_u32 = match u32::try_from(tracks.len()) {
                Ok(v) => v,
                Err(_) => {
                    return Some(Err(
                        "imp_em_hmm_tiled_batch_f32: track_count overflows u32".to_string(),
                    ))
                }
            };
            let marker_count_u32 = match u32::try_from(recomb_prob.len()) {
                Ok(v) => v,
                Err(_) => {
                    return Some(Err(
                        "imp_em_hmm_tiled_batch_f32: marker_count overflows u32".to_string(),
                    ))
                }
            };
            let mut out_flat = vec![0.0_f64; tracks.len() * 3];
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = match tag {
                #[cfg(jx_cuda_bed2bit)]
                "cuda" => unsafe {
                    gpu_ffi::jx_cuda_bed2bit_imp_em_hmm_tiled_batch(
                        self.raw,
                        packed_mismatches.as_ptr(),
                        packed_mismatches.len(),
                        tracks.as_ptr(),
                        track_count_u32,
                        recomb_prob.as_ptr(),
                        genetic_dist_cm.as_ptr(),
                        marker_count_u32,
                        tile_halo,
                        error_prob,
                        match_prob,
                        out_flat.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                #[cfg(jx_metal_bed2bit)]
                "metal" => unsafe {
                    gpu_ffi::jx_metal_bed2bit_imp_em_hmm_tiled_batch(
                        self.raw,
                        packed_mismatches.as_ptr(),
                        packed_mismatches.len(),
                        tracks.as_ptr(),
                        track_count_u32,
                        recomb_prob.as_ptr(),
                        genetic_dist_cm.as_ptr(),
                        marker_count_u32,
                        tile_halo,
                        error_prob,
                        match_prob,
                        out_flat.as_mut_ptr(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                _ => return None,
            };
            if rc != 0 {
                return Some(Err(gpu_ffi::c_err_to_string(&err_buf)));
            }
            let mut out = Vec::with_capacity(tracks.len());
            for chunk in out_flat.chunks_exact(3) {
                out.push([chunk[0], chunk[1], chunk[2]]);
            }
            return Some(Ok(out));
        }
        #[cfg(not(any(jx_cuda_bed2bit, jx_metal_bed2bit)))]
        {
            let _ = (
                packed_mismatches,
                tracks,
                recomb_prob,
                genetic_dist_cm,
                tile_halo,
                error_prob,
                match_prob,
            );
            None
        }
    }

    /// Executes exact 3-track event-coded PhaseBaum (Backward + Forward + swap/biallelic
    /// posteriors) across a batch of target samples on Metal or CUDA. Returns `None` if unsupported.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn imp_phase_baum_batch_f32(
        &self,
        samples: &[ImpPhaseBaumSampleDesc],
        clusters: &[ImpPhaseBaumClusterDesc],
        panel_chunks: &[u64],
        target_chunks: &[u64],
        out_events_len: usize,
    ) -> Option<Result<Vec<ImpPhaseBaumEventOut>, String>> {
        #[cfg(any(jx_cuda_bed2bit, jx_metal_bed2bit))]
        {
            let tag = self.backend_tag();
            if tag != "cuda" && tag != "metal" {
                return None;
            }
            if samples.is_empty() {
                return Some(Ok(Vec::new()));
            }
            let sample_count_u32 = match u32::try_from(samples.len()) {
                Ok(v) => v,
                Err(_) => {
                    return Some(Err(
                        "imp_phase_baum_batch_f32: sample_count overflows u32".to_string(),
                    ))
                }
            };
            let mut out_events = vec![ImpPhaseBaumEventOut::default(); out_events_len];
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = match tag {
                #[cfg(jx_cuda_bed2bit)]
                "cuda" => unsafe {
                    gpu_ffi::jx_cuda_bed2bit_imp_phase_baum_batch(
                        self.raw,
                        samples.as_ptr(),
                        sample_count_u32,
                        clusters.as_ptr(),
                        clusters.len(),
                        panel_chunks.as_ptr(),
                        panel_chunks.len(),
                        target_chunks.as_ptr(),
                        target_chunks.len(),
                        out_events.as_mut_ptr(),
                        out_events.len(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                #[cfg(jx_metal_bed2bit)]
                "metal" => unsafe {
                    gpu_ffi::jx_metal_bed2bit_imp_phase_baum_batch(
                        self.raw,
                        samples.as_ptr(),
                        sample_count_u32,
                        clusters.as_ptr(),
                        clusters.len(),
                        panel_chunks.as_ptr(),
                        panel_chunks.len(),
                        target_chunks.as_ptr(),
                        target_chunks.len(),
                        out_events.as_mut_ptr(),
                        out_events.len(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                _ => return None,
            };
            if rc != 0 {
                return Some(Err(gpu_ffi::c_err_to_string(&err_buf)));
            }
            return Some(Ok(out_events));
        }
        #[cfg(not(any(jx_cuda_bed2bit, jx_metal_bed2bit)))]
        {
            let _ = (samples, clusters, panel_chunks, target_chunks, out_events_len);
            None
        }
    }

    /// Uploads window-resident imputation cluster tables and 1-bit reference panel to Metal or CUDA.
    /// Returns `None` if the active GPU backend does not support fused imputation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn imp_impute_upload_window(
        &self,
        clusters: &[ImpImputeClusterDesc],
        cluster_codes: &[u32],
        cluster_members: &[u32],
        ref_bits: &[u64],
        union_to_out: &[u32],
        union_alpha: &[f32],
        n_ref_haps: usize,
        n_out_markers: usize,
    ) -> Option<Result<(), String>> {
        #[cfg(any(jx_cuda_bed2bit, jx_metal_bed2bit))]
        {
            let tag = self.backend_tag();
            if tag != "cuda" && tag != "metal" {
                return None;
            }
            if clusters.is_empty() || union_to_out.len() != union_alpha.len() {
                return Some(Err(
                    "imp_impute_upload_window: empty clusters or mismatched union tables"
                        .to_string(),
                ));
            }
            let n_clusters_u32 = match u32::try_from(clusters.len()) {
                Ok(v) => v,
                Err(_) => {
                    return Some(Err(
                        "imp_impute_upload_window: n_clusters overflows u32".to_string(),
                    ))
                }
            };
            let n_ref_haps_u32 = match u32::try_from(n_ref_haps) {
                Ok(v) => v,
                Err(_) => {
                    return Some(Err(
                        "imp_impute_upload_window: n_ref_haps overflows u32".to_string(),
                    ))
                }
            };
            let n_out_markers_u32 = match u32::try_from(n_out_markers) {
                Ok(v) => v,
                Err(_) => {
                    return Some(Err(
                        "imp_impute_upload_window: n_out_markers overflows u32".to_string(),
                    ))
                }
            };
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let members_ptr = if cluster_members.is_empty() {
                std::ptr::null()
            } else {
                cluster_members.as_ptr()
            };
            let rc = match tag {
                #[cfg(jx_cuda_bed2bit)]
                "cuda" => unsafe {
                    gpu_ffi::jx_cuda_bed2bit_imp_impute_upload_window(
                        self.raw,
                        clusters.as_ptr(),
                        n_clusters_u32,
                        cluster_codes.as_ptr(),
                        cluster_codes.len(),
                        members_ptr,
                        cluster_members.len(),
                        ref_bits.as_ptr(),
                        ref_bits.len(),
                        union_to_out.as_ptr(),
                        union_to_out.len(),
                        union_alpha.as_ptr(),
                        n_ref_haps_u32,
                        n_out_markers_u32,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                #[cfg(jx_metal_bed2bit)]
                "metal" => unsafe {
                    gpu_ffi::jx_metal_bed2bit_imp_impute_upload_window(
                        self.raw,
                        clusters.as_ptr(),
                        n_clusters_u32,
                        cluster_codes.as_ptr(),
                        cluster_codes.len(),
                        members_ptr,
                        cluster_members.len(),
                        ref_bits.as_ptr(),
                        ref_bits.len(),
                        union_to_out.as_ptr(),
                        union_to_out.len(),
                        union_alpha.as_ptr(),
                        n_ref_haps_u32,
                        n_out_markers_u32,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                _ => return None,
            };
            if rc != 0 {
                return Some(Err(gpu_ffi::c_err_to_string(&err_buf)));
            }
            return Some(Ok(()));
        }
        #[cfg(not(any(jx_cuda_bed2bit, jx_metal_bed2bit)))]
        {
            let _ = (
                clusters,
                cluster_codes,
                cluster_members,
                ref_bits,
                union_to_out,
                union_alpha,
                n_ref_haps,
                n_out_markers,
            );
            None
        }
    }

    /// Executes fused checkpointed Forward-Backward HMM + 1-bit linear interpolation projection
    /// for a batch of target haplotypes against the currently uploaded imputation window.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn imp_impute_batch_f32(
        &self,
        haps: &[ImpImputeHapDesc],
        seg_state_offsets: &[u32],
        donor_segs: &[ImpImputeDonorSeg],
        query_codes: &[u32],
        out_posteriors: &mut [f32],
    ) -> Option<Result<(), String>> {
        #[cfg(any(jx_cuda_bed2bit, jx_metal_bed2bit))]
        {
            let tag = self.backend_tag();
            if tag != "cuda" && tag != "metal" {
                return None;
            }
            if haps.is_empty() {
                return Some(Ok(()));
            }
            let hap_count_u32 = match u32::try_from(haps.len()) {
                Ok(v) => v,
                Err(_) => {
                    return Some(Err(
                        "imp_impute_batch_f32: hap_count overflows u32".to_string(),
                    ))
                }
            };
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = match tag {
                #[cfg(jx_cuda_bed2bit)]
                "cuda" => unsafe {
                    gpu_ffi::jx_cuda_bed2bit_imp_impute_batch(
                        self.raw,
                        haps.as_ptr(),
                        hap_count_u32,
                        seg_state_offsets.as_ptr(),
                        seg_state_offsets.len(),
                        donor_segs.as_ptr(),
                        donor_segs.len(),
                        query_codes.as_ptr(),
                        query_codes.len(),
                        out_posteriors.as_mut_ptr(),
                        out_posteriors.len(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                #[cfg(jx_metal_bed2bit)]
                "metal" => unsafe {
                    gpu_ffi::jx_metal_bed2bit_imp_impute_batch(
                        self.raw,
                        haps.as_ptr(),
                        hap_count_u32,
                        seg_state_offsets.as_ptr(),
                        seg_state_offsets.len(),
                        donor_segs.as_ptr(),
                        donor_segs.len(),
                        query_codes.as_ptr(),
                        query_codes.len(),
                        out_posteriors.as_mut_ptr(),
                        out_posteriors.len(),
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                },
                _ => return None,
            };
            if rc != 0 {
                return Some(Err(gpu_ffi::c_err_to_string(&err_buf)));
            }
            return Some(Ok(()));
        }
        #[cfg(not(any(jx_cuda_bed2bit, jx_metal_bed2bit)))]
        {
            let _ = (
                haps,
                seg_state_offsets,
                donor_segs,
                query_codes,
                out_posteriors,
            );
            None
        }
    }

    /// Computes `out_y_f64(n, k) [+]= Z_chunk^T * (Z_chunk * v_rm(n, k))` for a streamed 2-bit chunk.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ztz_chunk_f64(
        &self,
        packed_flat: &[u8],
        bytes_per_snp: usize,
        row_indices_u32: Option<&[u32]>,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
        v_rm: &[f32],
        k: usize,
        out_y_f64: &mut [f64],
        accumulate: bool,
    ) -> Result<(), String> {
        self.ztz_chunk_f64_capped(
            packed_flat,
            bytes_per_snp,
            row_indices_u32,
            lut4,
            m_rows,
            n,
            v_rm,
            k,
            out_y_f64,
            accumulate,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ztz_chunk_f64_capped(
        &self,
        packed_flat: &[u8],
        bytes_per_snp: usize,
        row_indices_u32: Option<&[u32]>,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
        v_rm: &[f32],
        k: usize,
        out_y_f64: &mut [f64],
        accumulate: bool,
        staging_budget_cap_bytes: u64,
    ) -> Result<(), String> {
        if m_rows == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let need = n.saturating_mul(k);
        if lut4.len() < m_rows.saturating_mul(4) || v_rm.len() < need || out_y_f64.len() < need {
            return Err("ztz_chunk_f64: buffer too small".to_string());
        }
        if let Some(ridx) = row_indices_u32 {
            if ridx.len() < m_rows {
                return Err("ztz_chunk_f64: row_indices_u32 too small".to_string());
            }
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let bps_u32 =
                u32::try_from(bytes_per_snp).map_err(|_| "bytes_per_snp exceeds u32::MAX")?;
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX")?;
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32::MAX")?;
            let k_u32 = u32::try_from(k).map_err(|_| "k exceeds u32::MAX")?;
            let ridx_ptr = row_indices_u32
                .map(|s| s.as_ptr())
                .unwrap_or(std::ptr::null());
            let mut err_buf = [0 as std::ffi::c_char; 512];
            #[cfg(jx_ascend_bed2bit)]
            if self.backend_tag == "ascend" && staging_budget_cap_bytes > 0 {
                let rc = unsafe {
                    gpu_ffi::jx_ascend_bed2bit_ztz_chunk_capped(
                        self.raw,
                        packed_flat.as_ptr(),
                        packed_flat.len(),
                        bps_u32,
                        ridx_ptr,
                        lut4.as_ptr(),
                        m_u32,
                        n_u32,
                        v_rm.as_ptr(),
                        k_u32,
                        out_y_f64.as_mut_ptr(),
                        if accumulate { 1 } else { 0 },
                        staging_budget_cap_bytes,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                if rc != 0 {
                    return Err(gpu_ffi::c_err_to_string(&err_buf));
                }
                return Ok(());
            }
            let _ = staging_budget_cap_bytes;
            let rc = unsafe {
                (self.vtable.ztz_chunk)(
                    self.raw,
                    packed_flat.as_ptr(),
                    packed_flat.len(),
                    bps_u32,
                    ridx_ptr,
                    lut4.as_ptr(),
                    m_u32,
                    n_u32,
                    v_rm.as_ptr(),
                    k_u32,
                    out_y_f64.as_mut_ptr(),
                    if accumulate { 1 } else { 0 },
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                packed_flat,
                bytes_per_snp,
                row_indices_u32,
                lut4,
                v_rm,
                out_y_f64,
                accumulate,
            );
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Computes `out_y(m_rows, rhs.k) = Z_2bit(m_rows, n) * V(n, rhs.k)` directly from
    /// 2-bit packed PLINK BED bytes and per-row 4-entry float LUTs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_fwd_f32(
        &self,
        packed_flat: &[u8],
        bytes_per_snp: usize,
        row_indices_u32: Option<&[u32]>,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
        rhs: &Bed2BitRhsMatrix,
        out_y: &mut [f32],
    ) -> Result<(), String> {
        if m_rows == 0 || n == 0 {
            return Ok(());
        }
        if rhs.n != n {
            return Err(format!(
                "gemm_fwd_f32: RHS sample mismatch (rhs.n={}, n={})",
                rhs.n, n
            ));
        }
        if lut4.len() < m_rows.saturating_mul(4) {
            return Err("gemm_fwd_f32: lut4 buffer too small".to_string());
        }
        if out_y.len() < m_rows.saturating_mul(rhs.k) {
            return Err("gemm_fwd_f32: out_y buffer too small".to_string());
        }
        if let Some(ridx) = row_indices_u32 {
            if ridx.len() < m_rows {
                return Err("gemm_fwd_f32: row_indices_u32 too small".to_string());
            }
        }

        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let bps_u32 =
                u32::try_from(bytes_per_snp).map_err(|_| "bytes_per_snp exceeds u32::MAX")?;
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX")?;
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32::MAX")?;
            let ridx_ptr = row_indices_u32
                .map(|s| s.as_ptr())
                .unwrap_or(std::ptr::null());
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.gemm_fwd)(
                    self.raw,
                    packed_flat.as_ptr(),
                    packed_flat.len(),
                    bps_u32,
                    ridx_ptr,
                    lut4.as_ptr(),
                    m_u32,
                    n_u32,
                    rhs.raw,
                    out_y.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (packed_flat, bytes_per_snp, row_indices_u32);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Computes `out_y(row_count, rhs.k) = Z_resident[row_start..row_start+row_count, :] * V(n, rhs.k)`
    /// directly from a resident GPU 2-bit packed matrix with zero host-to-GPU genotype copy.
    pub(crate) fn gemm_fwd_resident_slice_f32(
        &self,
        mat: &Bed2BitPackedMatrix,
        row_start: usize,
        row_count: usize,
        rhs: &Bed2BitRhsMatrix,
        out_y: &mut [f32],
    ) -> Result<(), String> {
        if row_count == 0 {
            return Ok(());
        }
        if rhs.n != mat.n {
            return Err(format!(
                "gemm_fwd_resident_slice_f32: RHS sample mismatch (rhs.n={}, mat.n={})",
                rhs.n, mat.n
            ));
        }
        if row_start.saturating_add(row_count) > mat.m_rows {
            return Err(format!(
                "gemm_fwd_resident_slice_f32: row range {}..{} out of bounds (m_rows={})",
                row_start,
                row_start.saturating_add(row_count),
                mat.m_rows
            ));
        }
        let need_elems = row_count.saturating_mul(rhs.k);
        if out_y.len() < need_elems {
            return Err(format!(
                "gemm_fwd_resident_slice_f32: out_y too small (got {}, need {})",
                out_y.len(),
                need_elems
            ));
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let st_u32 = u32::try_from(row_start).map_err(|_| "row_start exceeds u32::MAX")?;
            let cnt_u32 = u32::try_from(row_count).map_err(|_| "row_count exceeds u32::MAX")?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.gemm_fwd_resident_slice)(
                    self.raw,
                    mat.raw,
                    st_u32,
                    cnt_u32,
                    rhs.raw,
                    out_y.as_mut_ptr(),
                    out_y.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (mat, row_start, rhs, out_y);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Fused FvLMM GPU kernel: in a single command buffer, computes:
    /// - `out_d_f64[r] = sum_c (Z[r, :] @ rhs_u_sqrtw[:, c])^2` (without materializing `(M, N)`)
    /// - `out_proj_f32[r, :] = Z[r, :] @ rhs_proj` (`1 + p` columns: `[num, c_0..c_{p-1}]`)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fvlmm_fused_stats_f32(
        &self,
        packed_flat: &[u8],
        bytes_per_snp: usize,
        row_indices_u32: Option<&[u32]>,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
        rhs_u_sqrtw: &Bed2BitRhsMatrix,
        rhs_proj: &Bed2BitRhsMatrix,
        out_d_f64: &mut [f64],
        out_proj_f32: &mut [f32],
    ) -> Result<(), String> {
        if m_rows == 0 || n == 0 {
            return Ok(());
        }
        if rhs_u_sqrtw.n != n || rhs_proj.n != n {
            return Err("fvlmm_fused_stats_f32: RHS sample dimension mismatch".to_string());
        }
        if lut4.len() < m_rows.saturating_mul(4) {
            return Err("fvlmm_fused_stats_f32: lut4 buffer too small".to_string());
        }
        if out_d_f64.len() < m_rows {
            return Err("fvlmm_fused_stats_f32: out_d_f64 buffer too small".to_string());
        }
        if out_proj_f32.len() < m_rows.saturating_mul(rhs_proj.k) {
            return Err("fvlmm_fused_stats_f32: out_proj_f32 buffer too small".to_string());
        }
        if let Some(ridx) = row_indices_u32 {
            if ridx.len() < m_rows {
                return Err("fvlmm_fused_stats_f32: row_indices_u32 too small".to_string());
            }
        }

        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let bps_u32 =
                u32::try_from(bytes_per_snp).map_err(|_| "bytes_per_snp exceeds u32::MAX")?;
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX")?;
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32::MAX")?;
            let ridx_ptr = row_indices_u32
                .map(|s| s.as_ptr())
                .unwrap_or(std::ptr::null());
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.fvlmm_fused_stats)(
                    self.raw,
                    packed_flat.as_ptr(),
                    packed_flat.len(),
                    bps_u32,
                    ridx_ptr,
                    lut4.as_ptr(),
                    m_u32,
                    n_u32,
                    rhs_u_sqrtw.raw,
                    rhs_proj.raw,
                    out_d_f64.as_mut_ptr(),
                    out_proj_f32.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                packed_flat,
                bytes_per_snp,
                row_indices_u32,
                rhs_u_sqrtw,
                rhs_proj,
                out_d_f64,
                out_proj_f32,
            );
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Computes `out_y_f64(n, k) [+]= Z_resident[row_start..row_start+row_count, :]^T * t_rm(row_count, k)`.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn gemm_adj_resident_slice_f64(
        &self,
        mat: &Bed2BitPackedMatrix,
        row_start: usize,
        row_count: usize,
        t_rm: &[f32],
        k: usize,
        out_y_f64: &mut [f64],
        accumulate: bool,
    ) -> Result<(), String> {
        self.gemm_adj_resident_slice_f64_capped(
            mat, row_start, row_count, t_rm, k, out_y_f64, accumulate, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_adj_resident_slice_f64_capped(
        &self,
        mat: &Bed2BitPackedMatrix,
        row_start: usize,
        row_count: usize,
        t_rm: &[f32],
        k: usize,
        out_y_f64: &mut [f64],
        accumulate: bool,
        staging_budget_cap_bytes: u64,
    ) -> Result<(), String> {
        if row_count == 0 || mat.n == 0 || k == 0 {
            return Ok(());
        }
        if row_start.saturating_add(row_count) > mat.m_rows {
            return Err(format!(
                "gemm_adj_resident_slice_f64: row range {}..{} out of bounds (m_rows={})",
                row_start,
                row_start.saturating_add(row_count),
                mat.m_rows
            ));
        }
        let need_t = row_count.saturating_mul(k);
        let need_y = mat.n.saturating_mul(k);
        if t_rm.len() < need_t || out_y_f64.len() < need_y {
            return Err("gemm_adj_resident_slice_f64: buffer too small".to_string());
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let st_u32 = u32::try_from(row_start).map_err(|_| "row_start exceeds u32::MAX")?;
            let cnt_u32 = u32::try_from(row_count).map_err(|_| "row_count exceeds u32::MAX")?;
            let k_u32 = u32::try_from(k).map_err(|_| "k exceeds u32::MAX")?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            #[cfg(jx_ascend_bed2bit)]
            if self.backend_tag == "ascend" && staging_budget_cap_bytes > 0 {
                let rc = unsafe {
                    gpu_ffi::jx_ascend_bed2bit_gemm_adj_resident_slice_capped(
                        self.raw,
                        mat.raw,
                        st_u32,
                        cnt_u32,
                        t_rm.as_ptr(),
                        t_rm.len(),
                        k_u32,
                        out_y_f64.as_mut_ptr(),
                        out_y_f64.len(),
                        if accumulate { 1 } else { 0 },
                        staging_budget_cap_bytes,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                if rc != 0 {
                    return Err(gpu_ffi::c_err_to_string(&err_buf));
                }
                return Ok(());
            }
            let _ = staging_budget_cap_bytes;
            let rc = unsafe {
                (self.vtable.gemm_adj_resident_slice)(
                    self.raw,
                    mat.raw,
                    st_u32,
                    cnt_u32,
                    t_rm.as_ptr(),
                    t_rm.len(),
                    k_u32,
                    out_y_f64.as_mut_ptr(),
                    out_y_f64.len(),
                    if accumulate { 1 } else { 0 },
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                mat,
                row_start,
                t_rm,
                out_y_f64,
                accumulate,
                staging_budget_cap_bytes,
            );
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Computes `out_y_f64(n, k) [+]= Z_chunk(m_rows, n)^T * t_rm(m_rows, k)` for a streamed 2-bit chunk.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn gemm_adj_chunk_f64(
        &self,
        packed_flat: &[u8],
        bytes_per_snp: usize,
        row_indices_u32: Option<&[u32]>,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
        t_rm: &[f32],
        k: usize,
        out_y_f64: &mut [f64],
        accumulate: bool,
    ) -> Result<(), String> {
        self.gemm_adj_chunk_f64_capped(
            packed_flat,
            bytes_per_snp,
            row_indices_u32,
            lut4,
            m_rows,
            n,
            t_rm,
            k,
            out_y_f64,
            accumulate,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_adj_chunk_f64_capped(
        &self,
        packed_flat: &[u8],
        bytes_per_snp: usize,
        row_indices_u32: Option<&[u32]>,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
        t_rm: &[f32],
        k: usize,
        out_y_f64: &mut [f64],
        accumulate: bool,
        staging_budget_cap_bytes: u64,
    ) -> Result<(), String> {
        if m_rows == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let expected_bps = (n + 3) / 4;
        if bytes_per_snp != expected_bps {
            return Err(format!(
                "gemm_adj_chunk_f64: bytes_per_snp mismatch (got {bytes_per_snp}, expected {expected_bps})"
            ));
        }
        let need_t = m_rows.saturating_mul(k);
        let need_y = n.saturating_mul(k);
        if lut4.len() < m_rows.saturating_mul(4) || t_rm.len() < need_t || out_y_f64.len() < need_y
        {
            return Err("gemm_adj_chunk_f64: buffer too small".to_string());
        }
        if let Some(ridx) = row_indices_u32 {
            if ridx.len() < m_rows {
                return Err("gemm_adj_chunk_f64: row_indices_u32 too small".to_string());
            }
            let total_rows = packed_flat.len() / bytes_per_snp;
            if ridx[..m_rows].iter().any(|&r| (r as usize) >= total_rows) {
                return Err("gemm_adj_chunk_f64: row_indices_u32 out of bounds".to_string());
            }
        } else {
            let need_packed = m_rows
                .checked_mul(bytes_per_snp)
                .ok_or_else(|| "gemm_adj_chunk_f64: packed size overflow".to_string())?;
            if packed_flat.len() < need_packed {
                return Err("gemm_adj_chunk_f64: packed_flat too small".to_string());
            }
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let bps_u32 =
                u32::try_from(bytes_per_snp).map_err(|_| "bytes_per_snp exceeds u32::MAX")?;
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX")?;
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32::MAX")?;
            let k_u32 = u32::try_from(k).map_err(|_| "k exceeds u32::MAX")?;
            let ridx_ptr = row_indices_u32
                .map(|s| s.as_ptr())
                .unwrap_or(std::ptr::null());
            let mut err_buf = [0 as std::ffi::c_char; 512];
            #[cfg(jx_ascend_bed2bit)]
            if self.backend_tag == "ascend" && staging_budget_cap_bytes > 0 {
                let rc = unsafe {
                    gpu_ffi::jx_ascend_bed2bit_gemm_adj_chunk_capped(
                        self.raw,
                        packed_flat.as_ptr(),
                        packed_flat.len(),
                        bps_u32,
                        ridx_ptr,
                        lut4.as_ptr(),
                        m_u32,
                        n_u32,
                        t_rm.as_ptr(),
                        t_rm.len(),
                        k_u32,
                        out_y_f64.as_mut_ptr(),
                        out_y_f64.len(),
                        if accumulate { 1 } else { 0 },
                        staging_budget_cap_bytes,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                if rc != 0 {
                    return Err(gpu_ffi::c_err_to_string(&err_buf));
                }
                return Ok(());
            }
            let _ = staging_budget_cap_bytes;
            let rc = unsafe {
                (self.vtable.gemm_adj_chunk)(
                    self.raw,
                    packed_flat.as_ptr(),
                    packed_flat.len(),
                    bps_u32,
                    ridx_ptr,
                    lut4.as_ptr(),
                    m_u32,
                    n_u32,
                    t_rm.as_ptr(),
                    t_rm.len(),
                    k_u32,
                    out_y_f64.as_mut_ptr(),
                    out_y_f64.len(),
                    if accumulate { 1 } else { 0 },
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                packed_flat,
                bytes_per_snp,
                row_indices_u32,
                lut4,
                t_rm,
                out_y_f64,
                accumulate,
            );
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Returns true if an `n × n` f32 GRM output buffer (with exact backend alignment)
    /// fits within the GPU's working-set budget.
    pub(crate) fn can_hold_grm_f32(&self, n: usize) -> bool {
        if n == 0 {
            return false;
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let Ok(n_u32) = u32::try_from(n) else {
                return false;
            };
            unsafe { (self.vtable.grm_can_hold)(self.raw, n_u32) != 0 }
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = n;
            false
        }
    }

    /// Creates a stateful GPU GRM accumulator that caches MPS kernels, computes lower-triangle
    /// tiles, and accumulates across `flush_every` chunks before flushing to host f64.
    pub(crate) fn create_grm_accum(
        &self,
        n: usize,
        max_chunk_rows: usize,
        bytes_per_snp: usize,
        use_fp16: bool,
        flush_every: usize,
    ) -> Result<Bed2BitGrmAccum, String> {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32".to_string())?;
            let chunk_u32 = u32::try_from(max_chunk_rows)
                .map_err(|_| "max_chunk_rows exceeds u32".to_string())?;
            let bps_u32 = u32::try_from(bytes_per_snp)
                .map_err(|_| "bytes_per_snp exceeds u32".to_string())?;
            let flush_u32 = u32::try_from(flush_every.max(1)).unwrap_or(16u32);
            let mut err_buf = [0 as std::os::raw::c_char; 512];
            let raw = unsafe {
                (self.vtable.grm_accum_create)(
                    self.raw,
                    n_u32,
                    chunk_u32,
                    bps_u32,
                    if use_fp16 { 1u32 } else { 0u32 },
                    flush_u32,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(Bed2BitGrmAccum {
                raw,
                vtable: self.vtable,
                n,
            })
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (n, max_chunk_rows, bytes_per_snp, use_fp16, flush_every);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Accumulates `G(n, n) += Z_2bit(m_rows, n)^T * Z_2bit(m_rows, n)` in-VRAM
    /// directly from packed 2-bit PLINK BED bytes + per-SNP 4-entry float LUTs,
    /// adding the resulting `f32` Gram block into caller-owned row-major `f64` `grm_out_f64`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grm_syrk_chunk_f32_to_f64(
        &self,
        packed_block: &[u8],
        bytes_per_snp: usize,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
        grm_out_f64: &mut [f64],
    ) -> Result<(), String> {
        if m_rows == 0 || n == 0 {
            return Ok(());
        }
        let need_packed = m_rows
            .checked_mul(bytes_per_snp)
            .ok_or_else(|| "packed_block size overflow in grm_syrk_chunk".to_string())?;
        let need_out = n
            .checked_mul(n)
            .ok_or_else(|| "grm_out_f64 size overflow in grm_syrk_chunk".to_string())?;
        if packed_block.len() < need_packed {
            return Err(format!(
                "grm_syrk_chunk packed_block too small: {} < {}",
                packed_block.len(),
                need_packed
            ));
        }
        if lut4.len() < m_rows.saturating_mul(4) {
            return Err("grm_syrk_chunk lut4 too small".to_string());
        }
        if grm_out_f64.len() < need_out {
            return Err(format!(
                "grm_syrk_chunk grm_out_f64 too small: {} < {}",
                grm_out_f64.len(),
                need_out
            ));
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32".to_string())?;
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32".to_string())?;
            let bps_u32 = u32::try_from(bytes_per_snp)
                .map_err(|_| "bytes_per_snp exceeds u32".to_string())?;
            let mut err_buf = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                (self.vtable.grm_syrk_chunk)(
                    self.raw,
                    packed_block.as_ptr(),
                    packed_block.len(),
                    bps_u32,
                    lut4.as_ptr(),
                    m_u32,
                    n_u32,
                    grm_out_f64.as_mut_ptr(),
                    grm_out_f64.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (packed_block, bytes_per_snp, lut4, m_rows, n, grm_out_f64);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Computes the SNP-by-SNP Gram / LD `r^2` matrix from
    /// `G(m_rows, m_rows) = X_2bit(m_rows, n_samples) * X_2bit(m_rows, n_samples)^T` in `f32`
    /// directly from 2-bit packed PLINK BED rows and per-SNP 4-entry float LUTs.
    ///
    /// Returns:
    /// - `Ok(true)`: `out_gram_f32` is already normalized on-device to symmetric `r^2` (`rc == 1`).
    /// - `Ok(false)`: `out_gram_f32` holds at least the row-major lower triangle of raw `G` (`rc == 0`).
    pub(crate) fn ld_syrk_f32(
        &self,
        packed_rows: &[u8],
        bytes_per_snp: usize,
        lut4: &[f32],
        m_rows: usize,
        n_samples: usize,
        out_gram_f32: &mut [f32],
    ) -> Result<bool, String> {
        if m_rows == 0 || n_samples == 0 {
            return Ok(false);
        }
        let expected_bps = (n_samples / 4) + usize::from((n_samples & 3) != 0);
        if bytes_per_snp != expected_bps {
            return Err(format!(
                "ld_syrk_f32: bytes_per_snp mismatch (got {bytes_per_snp}, expected {expected_bps})"
            ));
        }
        let need_packed = m_rows
            .checked_mul(bytes_per_snp)
            .ok_or_else(|| "packed_rows size overflow in ld_syrk_f32".to_string())?;
        let need_lut4 = m_rows
            .checked_mul(4)
            .ok_or_else(|| "lut4 size overflow in ld_syrk_f32".to_string())?;
        let need_out = m_rows
            .checked_mul(m_rows)
            .ok_or_else(|| "out_gram_f32 size overflow in ld_syrk_f32".to_string())?;
        if packed_rows.len() < need_packed {
            return Err(format!(
                "ld_syrk_f32 packed_rows too small: {} < {}",
                packed_rows.len(),
                need_packed
            ));
        }
        if lut4.len() < need_lut4 {
            return Err("ld_syrk_f32 lut4 too small".to_string());
        }
        if out_gram_f32.len() < need_out {
            return Err(format!(
                "ld_syrk_f32 out_gram_f32 too small: {} < {}",
                out_gram_f32.len(),
                need_out
            ));
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32".to_string())?;
            let n_u32 =
                u32::try_from(n_samples).map_err(|_| "n_samples exceeds u32".to_string())?;
            let bps_u32 = u32::try_from(bytes_per_snp)
                .map_err(|_| "bytes_per_snp exceeds u32".to_string())?;
            let mut err_buf = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                (self.vtable.ld_syrk_f32)(
                    self.raw,
                    packed_rows.as_ptr(),
                    packed_rows.len(),
                    bps_u32,
                    lut4.as_ptr(),
                    m_u32,
                    n_u32,
                    out_gram_f32.as_mut_ptr(),
                    out_gram_f32.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc < 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(rc == 1)
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                packed_rows,
                bytes_per_snp,
                lut4,
                m_rows,
                n_samples,
                out_gram_f32,
            );
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Whether `max6_pair_tile_f32` uses exact fixed-point `i64` 4-bit LUT
    /// accumulation (`true` on Metal and CUDA) rather than FP32 GEMM (`ascend`).
    pub(crate) fn max6_uses_fixed_point_lut(&self) -> bool {
        matches!(self.backend_tag.as_str(), "metal" | "cuda")
    }

    /// Whether the backend implements the 16x16 block-sparse Max6 reduce and
    /// refinement kernels (`max6_pair_blocks_reduce_f32` / `max6_pair_blocks_f32`).
    pub(crate) fn max6_supports_block_sparse(&self) -> bool {
        matches!(self.backend_tag.as_str(), "metal" | "cuda" | "ascend")
    }

    /// Computes Garfield Max6 scores for a rectangular tile of binary marker bitsets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn max6_pair_tile_f32(
        &self,
        bits_a: &[u64],
        n1_a: &[u32],
        y1_a: &[f32],
        groups_a: Option<&[u32]>,
        m_a: usize,
        bits_b: &[u64],
        n1_b: &[u32],
        y1_b: &[f32],
        groups_b: Option<&[u32]>,
        m_b: usize,
        row_words: usize,
        y_f32: &[f32],
        n_samples: usize,
        total_y: f32,
        min_cell: usize,
        include_xor: bool,
        same_ab: bool,
        out_scores_f32: &mut [f32],
    ) -> Result<(), String> {
        if m_a == 0 || m_b == 0 || n_samples == 0 {
            return Ok(());
        }
        let need_a = m_a
            .checked_mul(row_words)
            .ok_or_else(|| "bits_a size overflow in max6_pair_tile_f32".to_string())?;
        let need_b = m_b
            .checked_mul(row_words)
            .ok_or_else(|| "bits_b size overflow in max6_pair_tile_f32".to_string())?;
        let need_out = m_a
            .checked_mul(m_b)
            .ok_or_else(|| "out_scores size overflow in max6_pair_tile_f32".to_string())?;
        if bits_a.len() < need_a || n1_a.len() < m_a || y1_a.len() < m_a {
            return Err("max6_pair_tile_f32 A input buffer too small".to_string());
        }
        if !same_ab && (bits_b.len() < need_b || n1_b.len() < m_b || y1_b.len() < m_b) {
            return Err("max6_pair_tile_f32 B input buffer too small".to_string());
        }
        if y_f32.len() < n_samples || out_scores_f32.len() < need_out {
            return Err("max6_pair_tile_f32 y or out buffer too small".to_string());
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            static MAX6_GPU_LOCK: Mutex<()> = Mutex::new(());
            let _guard = MAX6_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let ma_u32 = u32::try_from(m_a).map_err(|_| "m_a exceeds u32".to_string())?;
            let mb_u32 = u32::try_from(m_b).map_err(|_| "m_b exceeds u32".to_string())?;
            let rw_u32 =
                u32::try_from(row_words).map_err(|_| "row_words exceeds u32".to_string())?;
            let n_u32 =
                u32::try_from(n_samples).map_err(|_| "n_samples exceeds u32".to_string())?;
            let mc_u32 = u32::try_from(min_cell).map_err(|_| "min_cell exceeds u32".to_string())?;
            let ga_ptr = groups_a.map_or(std::ptr::null(), |s| s.as_ptr());
            let gb_ptr = groups_b.map_or(std::ptr::null(), |s| s.as_ptr());
            let mut err_buf = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                (self.vtable.max6_pair_tile_f32)(
                    self.raw,
                    bits_a.as_ptr(),
                    n1_a.as_ptr(),
                    y1_a.as_ptr(),
                    ga_ptr,
                    ma_u32,
                    bits_b.as_ptr(),
                    n1_b.as_ptr(),
                    y1_b.as_ptr(),
                    gb_ptr,
                    mb_u32,
                    rw_u32,
                    y_f32.as_ptr(),
                    n_u32,
                    total_y,
                    mc_u32,
                    if include_xor { 1u32 } else { 0u32 },
                    if same_ab { 1u32 } else { 0u32 },
                    out_scores_f32.as_mut_ptr(),
                    out_scores_f32.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc < 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (groups_a, groups_b, total_y, min_cell, include_xor, same_ab);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Computes Garfield Max6 scores for a tile and emits only pairs with `score >= min_score`.
    /// Returns `(pairs_scored, emitted_count, anomaly_count)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn max6_pair_tile_filter_f32(
        &self,
        bits_a: &[u64],
        n1_a: &[u32],
        y1_a: &[f32],
        groups_a: Option<&[u32]>,
        m_a: usize,
        bits_b: &[u64],
        n1_b: &[u32],
        y1_b: &[f32],
        groups_b: Option<&[u32]>,
        m_b: usize,
        row_words: usize,
        y_f32: &[f32],
        n_samples: usize,
        total_y: f32,
        min_cell: usize,
        include_xor: bool,
        same_ab: bool,
        min_score: f32,
        out_pairs_ij: &mut [u32],
        out_scores_f32: &mut [f32],
    ) -> Result<(usize, usize, usize), String> {
        if m_a == 0 || m_b == 0 || n_samples == 0 || row_words == 0 {
            return Ok((0, 0, 0));
        }
        let max_out = out_scores_f32.len().min(out_pairs_ij.len() / 2);
        if max_out == 0 {
            return Err("max6_pair_tile_filter_f32 output buffer too small".to_string());
        }
        let need_a = m_a
            .checked_mul(row_words)
            .ok_or_else(|| "bits_a size overflow in max6_pair_tile_filter_f32".to_string())?;
        let need_b = m_b
            .checked_mul(row_words)
            .ok_or_else(|| "bits_b size overflow in max6_pair_tile_filter_f32".to_string())?;
        if bits_a.len() < need_a || n1_a.len() < m_a || y1_a.len() < m_a {
            return Err("max6_pair_tile_filter_f32 A input buffer too small".to_string());
        }
        if bits_b.len() < need_b || n1_b.len() < m_b || y1_b.len() < m_b {
            return Err("max6_pair_tile_filter_f32 B input buffer too small".to_string());
        }
        if y_f32.len() < n_samples {
            return Err("max6_pair_tile_filter_f32 y buffer too small".to_string());
        }
        let m_a_u32 = u32::try_from(m_a).map_err(|_| "m_a exceeds u32::MAX".to_string())?;
        let m_b_u32 = u32::try_from(m_b).map_err(|_| "m_b exceeds u32::MAX".to_string())?;
        let rw_u32 =
            u32::try_from(row_words).map_err(|_| "row_words exceeds u32::MAX".to_string())?;
        let n_u32 =
            u32::try_from(n_samples).map_err(|_| "n_samples exceeds u32::MAX".to_string())?;
        let mc_u32 =
            u32::try_from(min_cell).map_err(|_| "min_cell exceeds u32::MAX".to_string())?;
        let ga_ptr = groups_a.map_or(std::ptr::null(), |g| g.as_ptr());
        let gb_ptr = groups_b.map_or(std::ptr::null(), |g| g.as_ptr());
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let mut out_meta = [0u64; 3];
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.max6_pair_tile_filter_f32)(
                    self.raw,
                    bits_a.as_ptr(),
                    n1_a.as_ptr(),
                    y1_a.as_ptr(),
                    ga_ptr,
                    m_a_u32,
                    bits_b.as_ptr(),
                    n1_b.as_ptr(),
                    y1_b.as_ptr(),
                    gb_ptr,
                    m_b_u32,
                    rw_u32,
                    y_f32.as_ptr(),
                    n_u32,
                    total_y,
                    mc_u32,
                    u32::from(include_xor),
                    u32::from(same_ab),
                    min_score,
                    out_pairs_ij.as_mut_ptr(),
                    out_scores_f32.as_mut_ptr(),
                    max_out,
                    out_meta.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc < 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok((
                out_meta[0] as usize,
                out_meta[1] as usize,
                out_meta[2] as usize,
            ))
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                ga_ptr,
                gb_ptr,
                m_a_u32,
                m_b_u32,
                rw_u32,
                n_u32,
                mc_u32,
                total_y,
                include_xor,
                same_ab,
                min_score,
            );
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Computes Garfield Max6 scores for a sparse list of 16x16 `(bi, bj)` blocks.
    /// `block_list` has length `2 * num_blocks`; `out_scores_f32` has length `>= 256 * num_blocks`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn max6_pair_blocks_f32(
        &self,
        bits: &[u64],
        n1: &[u32],
        y1: &[f32],
        m_rows: usize,
        row_words: usize,
        y_f32: &[f32],
        n_samples: usize,
        total_y: f32,
        min_cell: usize,
        include_xor: bool,
        block_list: &[u32],
        num_blocks: usize,
        out_scores_f32: &mut [f32],
    ) -> Result<(), String> {
        if m_rows == 0 || n_samples == 0 || row_words == 0 || num_blocks == 0 {
            return Ok(());
        }
        let need_bits = m_rows
            .checked_mul(row_words)
            .ok_or_else(|| "bits size overflow in max6_pair_blocks_f32".to_string())?;
        let need_blks = num_blocks
            .checked_mul(2)
            .ok_or_else(|| "block_list size overflow in max6_pair_blocks_f32".to_string())?;
        let need_out = num_blocks
            .checked_mul(256)
            .ok_or_else(|| "out_scores size overflow in max6_pair_blocks_f32".to_string())?;
        if bits.len() < need_bits || n1.len() < m_rows || y1.len() < m_rows {
            return Err("max6_pair_blocks_f32 input buffer too small".to_string());
        }
        if y_f32.len() < n_samples
            || block_list.len() < need_blks
            || out_scores_f32.len() < need_out
        {
            return Err("max6_pair_blocks_f32 y/block/out buffer too small".to_string());
        }
        let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX".to_string())?;
        let rw_u32 =
            u32::try_from(row_words).map_err(|_| "row_words exceeds u32::MAX".to_string())?;
        let n_u32 =
            u32::try_from(n_samples).map_err(|_| "n_samples exceeds u32::MAX".to_string())?;
        let mc_u32 =
            u32::try_from(min_cell).map_err(|_| "min_cell exceeds u32::MAX".to_string())?;
        let nb_u32 =
            u32::try_from(num_blocks).map_err(|_| "num_blocks exceeds u32::MAX".to_string())?;
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.max6_pair_blocks_f32)(
                    self.raw,
                    bits.as_ptr(),
                    n1.as_ptr(),
                    y1.as_ptr(),
                    m_u32,
                    rw_u32,
                    y_f32.as_ptr(),
                    n_u32,
                    total_y,
                    mc_u32,
                    u32::from(include_xor),
                    block_list.as_ptr(),
                    nb_u32,
                    out_scores_f32.as_mut_ptr(),
                    out_scores_f32.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc < 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (m_u32, rw_u32, n_u32, mc_u32, nb_u32, total_y, include_xor);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Computes device-reduced 48-byte summaries for a sparse list of 16x16 `(bi, bj)` blocks.
    /// `block_list` has length `2 * num_blocks`; `out_summaries` has length `>= num_blocks`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn max6_pair_blocks_reduce_f32(
        &self,
        bits: &[u64],
        n1: &[u32],
        y1: &[f32],
        m_rows: usize,
        row_words: usize,
        y_f32: &[f32],
        n_samples: usize,
        total_y: f32,
        min_cell: usize,
        include_xor: bool,
        block_list: &[u32],
        num_blocks: usize,
        out_summaries: &mut [Max6BlockSummary],
    ) -> Result<(), String> {
        if m_rows == 0 || n_samples == 0 || row_words == 0 || num_blocks == 0 {
            return Ok(());
        }
        let need_bits = m_rows
            .checked_mul(row_words)
            .ok_or_else(|| "bits size overflow in max6_pair_blocks_reduce_f32".to_string())?;
        let need_blks = num_blocks
            .checked_mul(2)
            .ok_or_else(|| "block_list size overflow in max6_pair_blocks_reduce_f32".to_string())?;
        if bits.len() < need_bits || n1.len() < m_rows || y1.len() < m_rows {
            return Err("max6_pair_blocks_reduce_f32 input buffer too small".to_string());
        }
        if y_f32.len() < n_samples
            || block_list.len() < need_blks
            || out_summaries.len() < num_blocks
        {
            return Err("max6_pair_blocks_reduce_f32 y/block/out buffer too small".to_string());
        }
        let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX".to_string())?;
        let rw_u32 =
            u32::try_from(row_words).map_err(|_| "row_words exceeds u32::MAX".to_string())?;
        let n_u32 =
            u32::try_from(n_samples).map_err(|_| "n_samples exceeds u32::MAX".to_string())?;
        let mc_u32 =
            u32::try_from(min_cell).map_err(|_| "min_cell exceeds u32::MAX".to_string())?;
        let nb_u32 =
            u32::try_from(num_blocks).map_err(|_| "num_blocks exceeds u32::MAX".to_string())?;
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.max6_pair_blocks_reduce_f32)(
                    self.raw,
                    bits.as_ptr(),
                    n1.as_ptr(),
                    y1.as_ptr(),
                    m_u32,
                    rw_u32,
                    y_f32.as_ptr(),
                    n_u32,
                    total_y,
                    mc_u32,
                    u32::from(include_xor),
                    block_list.as_ptr(),
                    nb_u32,
                    out_summaries.as_mut_ptr(),
                    out_summaries.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc < 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (m_u32, rw_u32, n_u32, mc_u32, nb_u32, total_y, include_xor);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Allocates a 2-slot asynchronous ping-pong handle for overlapping FvLMM GPU execution
    /// with CPU LUT building, association statistics, and TSV enqueueing.
    pub(crate) fn create_fvlmm_async(&self) -> Result<Bed2BitFvlmmAsync, String> {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let raw = unsafe { (self.vtable.fvlmm_async_create)() };
            if raw.is_null() {
                return Err("failed to allocate GPU/NPU FvLMM async handle".to_string());
            }
            Ok(Bed2BitFvlmmAsync {
                raw,
                vtable: self.vtable,
            })
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    /// Uploads trait-level dense `P_C` and projected phenotype vectors into a dedicated
    /// non-blocking GPU/NPU stream/queue context for GARFIELD `grm_int` scoring
    /// (CUDA / Metal / Ascend NPU).
    /// Returns `Ok(None)` when disabled via `JX_GARFIELD_DISABLE_GRM_INT_GPU=1`,
    /// when `n_samples == 0 || n_samples > 65535`, or on non-GPU builds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_grm_int_dense_ctx(
        &self,
        p_c: &[f64],
        projected_y: &[f64],
        metric_diag: &[f64],
        z_ones: &[f64],
        n_samples: usize,
        ones_z_ones: f64,
        py_sum: f64,
        d_tot: f64,
    ) -> Result<Option<Bed2BitGrmIntDenseCtx>, String> {
        let disabled = matches!(
            std::env::var("JX_GARFIELD_DISABLE_GRM_INT_GPU")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "on" | "yes"
        );
        if disabled || n_samples == 0 || n_samples > 65_535 {
            return Ok(None);
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let expected_pc = n_samples
                .checked_mul(n_samples)
                .ok_or_else(|| "grm_int P_C length overflow".to_string())?;
            if p_c.len() < expected_pc
                || projected_y.len() < n_samples
                || metric_diag.len() < n_samples
                || z_ones.len() < n_samples
            {
                return Err("create_grm_int_dense_ctx: input buffer too small".to_string());
            }
            let n_u32 =
                u32::try_from(n_samples).map_err(|_| "n_samples exceeds u32".to_string())?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let raw = unsafe {
                (self.vtable.grm_int_create)(
                    self.raw,
                    p_c.as_ptr(),
                    projected_y.as_ptr(),
                    metric_diag.as_ptr(),
                    z_ones.as_ptr(),
                    n_u32,
                    ones_z_ones,
                    py_sum,
                    d_tot,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if raw.is_null() {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            return Ok(Some(Bed2BitGrmIntDenseCtx {
                raw,
                vtable: self.vtable,
                words: n_samples.div_ceil(64),
            }));
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                p_c,
                projected_y,
                metric_diag,
                z_ones,
                ones_z_ones,
                py_sum,
                d_tot,
            );
            Ok(None)
        }
    }
}

/// Trait-resident GPU/NPU context for GARFIELD `grm_int` exact dense-`P_C` FWL scoring.
/// Uses its own dedicated stream/queue and mutex so it runs concurrently with Max6 screening.
pub(crate) struct Bed2BitGrmIntDenseCtx {
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    raw: *mut std::ffi::c_void,
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    vtable: &'static gpu_ffi::BackendVtable,
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    words: usize,
}

#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Send for Bed2BitGrmIntDenseCtx {}
#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Sync for Bed2BitGrmIntDenseCtx {}

impl Drop for Bed2BitGrmIntDenseCtx {
    fn drop(&mut self) {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        unsafe {
            if !self.raw.is_null() {
                (self.vtable.grm_int_destroy)(self.raw);
                self.raw = std::ptr::null_mut();
            }
        }
    }
}

impl Bed2BitGrmIntDenseCtx {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_batch(
        &self,
        ep_bits: &[u64],
        ep_count: usize,
        pairs_ij: &[u32],
        n_pairs: usize,
        score_scale: f64,
        out_chisq: &mut [f64],
        out_status: &mut [u8],
    ) -> Result<(), String> {
        if n_pairs == 0 {
            return Ok(());
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let need_bits = ep_count
                .checked_mul(self.words)
                .ok_or_else(|| "grm_int ep_bits size overflow".to_string())?;
            let need_pairs = n_pairs
                .checked_mul(2)
                .ok_or_else(|| "grm_int pairs_ij size overflow".to_string())?;
            if ep_bits.len() < need_bits
                || pairs_ij.len() < need_pairs
                || out_chisq.len() < n_pairs
                || out_status.len() < n_pairs
            {
                return Err("Bed2BitGrmIntDenseCtx::score_batch buffer too small".to_string());
            }
            let ep_u32 = u32::try_from(ep_count).map_err(|_| "ep_count exceeds u32".to_string())?;
            let pairs_u32 =
                u32::try_from(n_pairs).map_err(|_| "n_pairs exceeds u32".to_string())?;
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.grm_int_score_batch)(
                    self.raw,
                    ep_bits.as_ptr(),
                    ep_u32,
                    pairs_ij.as_ptr(),
                    pairs_u32,
                    score_scale,
                    out_chisq.as_mut_ptr(),
                    out_status.as_mut_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                ep_bits,
                ep_count,
                pairs_ij,
                score_scale,
                out_chisq,
                out_status,
            );
            Err("bed2bit_gpu grm_int backend is not enabled on this target platform".to_string())
        }
    }
}

/// Stateful GPU/NPU GRM accumulator that computes lower-triangle tiles
/// and accumulates across multiple SNP chunks before flushing to host f64.
pub(crate) struct Bed2BitGrmAccum {
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    raw: *mut std::ffi::c_void,
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    vtable: &'static gpu_ffi::BackendVtable,
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    n: usize,
}

#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Send for Bed2BitGrmAccum {}

impl Drop for Bed2BitGrmAccum {
    fn drop(&mut self) {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        unsafe {
            if !self.raw.is_null() {
                (self.vtable.grm_accum_destroy)(self.raw);
                self.raw = std::ptr::null_mut();
            }
        }
    }
}

impl Bed2BitGrmAccum {
    pub(crate) fn push_chunk(
        &mut self,
        packed_block: &[u8],
        lut4: &[f32],
        m_rows: usize,
        grm_out_f64: &mut [f64],
    ) -> Result<(), String> {
        if m_rows == 0 {
            return Ok(());
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32".to_string())?;
            let need_out = self
                .n
                .checked_mul(self.n)
                .ok_or_else(|| "grm_out_f64 size overflow".to_string())?;
            if lut4.len() < m_rows.saturating_mul(4) || grm_out_f64.len() < need_out {
                return Err("Bed2BitGrmAccum::push_chunk buffer too small".to_string());
            }
            let mut err_buf = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                (self.vtable.grm_accum_push)(
                    self.raw,
                    packed_block.as_ptr(),
                    packed_block.len(),
                    lut4.as_ptr(),
                    m_u32,
                    grm_out_f64.as_mut_ptr(),
                    grm_out_f64.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (packed_block, lut4, m_rows, grm_out_f64);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    pub(crate) fn finish(&mut self, grm_out_f64: &mut [f64]) -> Result<(), String> {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let need_out = self
                .n
                .checked_mul(self.n)
                .ok_or_else(|| "grm_out_f64 size overflow".to_string())?;
            if grm_out_f64.len() < need_out {
                return Err("Bed2BitGrmAccum::finish buffer too small".to_string());
            }
            let mut err_buf = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                (self.vtable.grm_accum_finish)(
                    self.raw,
                    grm_out_f64.as_mut_ptr(),
                    grm_out_f64.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = grm_out_f64;
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }
}

/// Two-slot asynchronous GPU/NPU stream handle for FvLMM fused stats.
pub(crate) struct Bed2BitFvlmmAsync {
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    raw: *mut std::ffi::c_void,
    #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
    vtable: &'static gpu_ffi::BackendVtable,
}

#[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
unsafe impl Send for Bed2BitFvlmmAsync {}

impl Drop for Bed2BitFvlmmAsync {
    fn drop(&mut self) {
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        unsafe {
            if !self.raw.is_null() {
                (self.vtable.fvlmm_async_destroy)(self.raw);
                self.raw = std::ptr::null_mut();
            }
        }
    }
}

impl Bed2BitFvlmmAsync {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit(
        &mut self,
        ctx: &Bed2BitGpuContext,
        slot: usize,
        packed_flat: &[u8],
        bytes_per_snp: usize,
        row_indices_u32: Option<&[u32]>,
        lut4: &[f32],
        m_rows: usize,
        n: usize,
        rhs_u_sqrtw: &Bed2BitRhsMatrix,
        rhs_proj: &Bed2BitRhsMatrix,
    ) -> Result<(), String> {
        if m_rows == 0 || n == 0 {
            return Ok(());
        }
        if rhs_u_sqrtw.n != n || rhs_proj.n != n {
            return Err("fvlmm_async::submit: RHS sample dimension mismatch".to_string());
        }
        if lut4.len() < m_rows.saturating_mul(4) {
            return Err("fvlmm_async::submit: lut4 buffer too small".to_string());
        }
        if let Some(ridx) = row_indices_u32 {
            if ridx.len() < m_rows {
                return Err("fvlmm_async::submit: row_indices_u32 too small".to_string());
            }
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let bps_u32 =
                u32::try_from(bytes_per_snp).map_err(|_| "bytes_per_snp exceeds u32::MAX")?;
            let m_u32 = u32::try_from(m_rows).map_err(|_| "m_rows exceeds u32::MAX")?;
            let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32::MAX")?;
            let ridx_ptr = row_indices_u32
                .map(|s| s.as_ptr())
                .unwrap_or(std::ptr::null());
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.fvlmm_async_submit)(
                    ctx.raw,
                    self.raw,
                    (slot & 1) as u32,
                    packed_flat.as_ptr(),
                    packed_flat.len(),
                    bps_u32,
                    ridx_ptr,
                    lut4.as_ptr(),
                    m_u32,
                    n_u32,
                    rhs_u_sqrtw.raw,
                    rhs_proj.raw,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (
                ctx,
                slot,
                packed_flat,
                bytes_per_snp,
                row_indices_u32,
                rhs_u_sqrtw,
                rhs_proj,
            );
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }

    pub(crate) fn wait(
        &mut self,
        slot: usize,
        m_rows: usize,
        proj_cols: usize,
        out_d_f64: &mut [f64],
        out_proj_f32: &mut [f32],
    ) -> Result<(), String> {
        if m_rows == 0 {
            return Ok(());
        }
        if out_d_f64.len() < m_rows || out_proj_f32.len() < m_rows.saturating_mul(proj_cols) {
            return Err("fvlmm_async::wait: output buffer too small".to_string());
        }
        #[cfg(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit))]
        {
            let mut err_buf = [0 as std::ffi::c_char; 512];
            let rc = unsafe {
                (self.vtable.fvlmm_async_wait)(
                    self.raw,
                    (slot & 1) as u32,
                    out_d_f64.as_mut_ptr(),
                    out_d_f64.len(),
                    out_proj_f32.as_mut_ptr(),
                    out_proj_f32.len(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(gpu_ffi::c_err_to_string(&err_buf));
            }
            Ok(())
        }
        #[cfg(not(any(jx_metal_bed2bit, jx_cuda_bed2bit, jx_ascend_bed2bit)))]
        {
            let _ = (slot, out_d_f64, out_proj_f32);
            Err("bed2bit_gpu backend is not enabled on this target platform".to_string())
        }
    }
}

/// Metadata for an enumerated GPU/NPU compute device.
#[derive(Clone, Debug)]
pub(crate) struct GpuDeviceInfo {
    pub(crate) id: String,
    pub(crate) backend: String,
    pub(crate) local_index: u32,
    pub(crate) name: String,
    pub(crate) free_bytes: u64,
    pub(crate) total_bytes: u64,
}

/// Enumerates all visible GPU/NPU compute devices in unified global order (`gpu0`, `gpu1`, ...).
pub(crate) fn enumerate_gpu_devices() -> Vec<GpuDeviceInfo> {
    let mut out = Vec::<GpuDeviceInfo>::new();
    let mut global_idx = 0u32;

    #[cfg(jx_metal_bed2bit)]
    {
        let count = unsafe { gpu_ffi::jx_metal_bed2bit_device_count() };
        for local in 0..count {
            let mut name_buf = [0 as std::ffi::c_char; 256];
            let mut free_b = 0u64;
            let mut total_b = 0u64;
            let rc = unsafe {
                gpu_ffi::jx_metal_bed2bit_device_info(
                    local,
                    name_buf.as_mut_ptr(),
                    name_buf.len(),
                    &mut free_b,
                    &mut total_b,
                )
            };
            if rc == 0 {
                out.push(GpuDeviceInfo {
                    id: format!("gpu{global_idx}"),
                    backend: "metal".to_string(),
                    local_index: local,
                    name: gpu_ffi::c_err_to_string(&name_buf),
                    free_bytes: free_b,
                    total_bytes: total_b,
                });
                global_idx += 1;
            }
        }
    }

    #[cfg(jx_cuda_bed2bit)]
    {
        let count = unsafe { gpu_ffi::jx_cuda_bed2bit_device_count() };
        for local in 0..count {
            let mut name_buf = [0 as std::ffi::c_char; 256];
            let mut free_b = 0u64;
            let mut total_b = 0u64;
            let rc = unsafe {
                gpu_ffi::jx_cuda_bed2bit_device_info(
                    local,
                    name_buf.as_mut_ptr(),
                    name_buf.len(),
                    &mut free_b,
                    &mut total_b,
                )
            };
            if rc == 0 {
                out.push(GpuDeviceInfo {
                    id: format!("gpu{global_idx}"),
                    backend: "cuda".to_string(),
                    local_index: local,
                    name: gpu_ffi::c_err_to_string(&name_buf),
                    free_bytes: free_b,
                    total_bytes: total_b,
                });
                global_idx += 1;
            }
        }
    }

    #[cfg(jx_ascend_bed2bit)]
    {
        let count = unsafe { gpu_ffi::jx_ascend_bed2bit_device_count() };
        for local in 0..count {
            let mut name_buf = [0 as std::ffi::c_char; 256];
            let mut free_b = 0u64;
            let mut total_b = 0u64;
            let rc = unsafe {
                gpu_ffi::jx_ascend_bed2bit_device_info(
                    local,
                    name_buf.as_mut_ptr(),
                    name_buf.len(),
                    &mut free_b,
                    &mut total_b,
                )
            };
            if rc == 0 {
                out.push(GpuDeviceInfo {
                    id: format!("gpu{global_idx}"),
                    backend: "ascend".to_string(),
                    local_index: local,
                    name: gpu_ffi::c_err_to_string(&name_buf),
                    free_bytes: free_b,
                    total_bytes: total_b,
                });
                global_idx += 1;
            }
        }
    }

    let _ = global_idx;
    out
}

/// Returns a list of `(id, backend, local_index, name, free_bytes, total_bytes)` tuples
/// for all available GPU/NPU compute devices.
#[pyfunction]
pub fn bed2bit_gpu_list_devices() -> Vec<(String, String, u32, String, u64, u64)> {
    enumerate_gpu_devices()
        .into_iter()
        .map(|d| {
            (
                d.id,
                d.backend,
                d.local_index,
                d.name,
                d.free_bytes,
                d.total_bytes,
            )
        })
        .collect()
}

/// Returns a human-readable descriptor of the active `bed2bit_gpu` backend,
/// e.g. `"metal:Apple M1 Pro"` or `"cpu (disabled)"` / `"cpu (unavailable)"`.
#[pyfunction]
pub fn bed2bit_gpu_backend_info() -> String {
    if Bed2BitGpuMode::from_env() == Bed2BitGpuMode::Off {
        return "cpu (disabled by JX_BED2BIT_GPU)".to_string();
    }
    match Bed2BitGpuContext::global() {
        Ok(ctx) => format!("{}:{}", ctx.backend_tag(), ctx.device_name()),
        Err(reason) => format!("cpu ({reason})"),
    }
}

/// Pure helper for `Bed2BitGpuContext::plan_double_buffer_chunk_rows`.
/// Accounts for `retained_staging_bytes + reserved_bytes` before splitting the
/// remaining budget across 2 live ping-pong slots. Returns `None` when the
/// remaining budget cannot hold even `min_rows` per slot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_double_buffer_chunk_rows_from_budget(
    budget_bytes: u64,
    retained_staging_bytes: u64,
    reserved_bytes: u64,
    bytes_per_row: u64,
    slot_cap_bytes: u64,
    min_rows: usize,
    max_rows: usize,
    total_rows: usize,
) -> Option<usize> {
    if total_rows == 0 || budget_bytes == 0 || bytes_per_row == 0 {
        return None;
    }
    let cap_max = max_rows.max(1).min(total_rows);
    let cap_min = min_rows.max(1).min(cap_max);
    let total_reserved = retained_staging_bytes.saturating_add(reserved_bytes);
    let avail = budget_bytes.checked_sub(total_reserved)?;
    let per_slot = (avail / 2).min(slot_cap_bytes);
    let raw_rows = (per_slot / bytes_per_row).min(usize::MAX as u64) as usize;
    if raw_rows < cap_min {
        return None;
    }
    let clamped = raw_rows.min(cap_max);
    let aligned = if clamped >= 32 {
        (clamped & !31usize).max(cap_min)
    } else {
        clamped.max(1)
    };
    Some(aligned)
}

/// Cache key identifying a windowed GPU-resident 2-bit packed BED matrix shared across
/// HE variance-component estimation and rrBLUP-PCG CV folds / final refit.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct SharedGpuResidentCacheKey {
    pub(crate) backend_tag: String,
    pub(crate) source_fingerprint: String,
    pub(crate) bytes_per_snp: usize,
    pub(crate) padded_n: usize,
    pub(crate) m_total: usize,
    pub(crate) resident_rows: usize,
    pub(crate) row_indices_digest: (u64, u64),
    pub(crate) luts_digest: (u64, u64),
}

struct CachedSharedGpuResident {
    key: SharedGpuResidentCacheKey,
    matrix: Arc<Bed2BitPackedMatrix>,
}

type SharedGpuResidentCacheSlot = Arc<Mutex<Option<CachedSharedGpuResident>>>;
type SharedGpuResidentCacheWeakSlot =
    std::sync::Weak<Mutex<Option<CachedSharedGpuResident>>>;

static NEXT_SHARED_GPU_CACHE_SCOPE_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

static ALL_SHARED_GPU_RESIDENT_SLOTS: OnceLock<Mutex<Vec<SharedGpuResidentCacheWeakSlot>>> =
    OnceLock::new();

static SHARED_GPU_CACHE_EPOCH_LOCK: OnceLock<std::sync::RwLock<u64>> = OnceLock::new();

fn all_shared_gpu_resident_slots() -> &'static Mutex<Vec<SharedGpuResidentCacheWeakSlot>> {
    ALL_SHARED_GPU_RESIDENT_SLOTS.get_or_init(|| Mutex::new(Vec::new()))
}

fn shared_gpu_cache_epoch_lock() -> &'static std::sync::RwLock<u64> {
    SHARED_GPU_CACHE_EPOCH_LOCK.get_or_init(|| std::sync::RwLock::new(1))
}

#[inline]
pub(crate) fn shared_gpu_resident_cache_epoch() -> u64 {
    shared_gpu_cache_epoch_lock()
        .read()
        .map(|g| *g)
        .unwrap_or_else(|e| *e.into_inner())
}

thread_local! {
    static SCOPED_GPU_RESIDENT_CACHE: std::cell::RefCell<Vec<(u64, SharedGpuResidentCacheSlot)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn active_shared_gpu_resident_cache_slot() -> Option<SharedGpuResidentCacheSlot> {
    SCOPED_GPU_RESIDENT_CACHE.with(|cell| cell.borrow().last().map(|(_, slot)| Arc::clone(slot)))
}

/// Enters a fresh isolated GPU-resident cache scope on the current thread (e.g. one GS run).
/// Must be paired with `exit_shared_gpu_resident_cache_scope`.
pub(crate) fn enter_shared_gpu_resident_cache_scope() -> u64 {
    let scope_id =
        NEXT_SHARED_GPU_CACHE_SCOPE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let slot = Arc::new(Mutex::new(None));
    if let Ok(mut reg) = all_shared_gpu_resident_slots().lock() {
        reg.retain(|w| w.strong_count() > 0);
        reg.push(Arc::downgrade(&slot));
    }
    SCOPED_GPU_RESIDENT_CACHE.with(|cell| {
        cell.borrow_mut().push((scope_id, slot));
    });
    scope_id
}

/// Exits `scope_id` on the current thread and immediately drops any GPU matrix cached in it.
pub(crate) fn exit_shared_gpu_resident_cache_scope(scope_id: u64) {
    let removed = SCOPED_GPU_RESIDENT_CACHE.with(|cell| {
        let mut stack = cell.borrow_mut();
        if let Some(pos) = stack.iter().rposition(|(id, _)| *id == scope_id) {
            Some(stack.remove(pos).1)
        } else {
            None
        }
    });
    if let Some(slot) = removed {
        if let Ok(mut guard) = slot.lock() {
            *guard = None;
        }
    }
}

/// Returns whether an isolated GPU-resident cache scope is active on the current thread.
#[inline]
pub(crate) fn has_active_shared_gpu_resident_cache_scope() -> bool {
    SCOPED_GPU_RESIDENT_CACHE.with(|cell| !cell.borrow().is_empty())
}

/// RAII guard for a scoped GPU-resident cache on the current thread.
pub(crate) struct SharedGpuResidentCacheScope {
    scope_id: Option<u64>,
}

impl SharedGpuResidentCacheScope {
    pub(crate) fn enter() -> Self {
        Self {
            scope_id: Some(enter_shared_gpu_resident_cache_scope()),
        }
    }

    /// Reuses an existing outer scope (e.g. GS pipeline) if active; otherwise opens a local
    /// scope that is automatically cleared and popped on drop (e.g. standalone HE call).
    pub(crate) fn enter_if_none() -> Self {
        if has_active_shared_gpu_resident_cache_scope() {
            Self { scope_id: None }
        } else {
            Self {
                scope_id: Some(enter_shared_gpu_resident_cache_scope()),
            }
        }
    }
}

impl Drop for SharedGpuResidentCacheScope {
    fn drop(&mut self) {
        if let Some(id) = self.scope_id.take() {
            exit_shared_gpu_resident_cache_scope(id);
        }
    }
}

#[inline]
pub(crate) fn digest_u64_pair_f32(vals: &[f32]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (vals.len() as u64);
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15 ^ ((vals.len() as u64).rotate_left(17));
    for &v in vals {
        let bits = v.to_bits() as u64;
        h1 ^= bits;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.wrapping_add(bits.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        h2 = (h2 ^ (h2 >> 29)).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    (h1, h2)
}

#[inline]
pub(crate) fn digest_u64_pair_opt_usize(vals: Option<&[usize]>) -> (u64, u64) {
    match vals {
        None => (0u64, 0u64),
        Some(slice) => {
            let mut h1: u64 = 0x517c_c1b7_2722_0a95 ^ (slice.len() as u64);
            let mut h2: u64 = 0xd6e8_feb8_6659_fd93 ^ ((slice.len() as u64).rotate_left(23));
            for &v in slice {
                let x = v as u64;
                h1 ^= x;
                h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
                h2 = h2.wrapping_add(x.wrapping_mul(0xbf58_476d_1ce4_e5b9));
                h2 = (h2 ^ (h2 >> 31)).wrapping_mul(0x94d0_49bb_1331_11eb);
            }
            (h1, h2)
        }
    }
}

/// Peeks the active thread-local GPU-resident cache for a matching dataset prefix without
/// evicting it, so planners on live-free-memory backends (CUDA/Ascend) can reuse an already
/// resident prefix without double-counting its footprint against `gpu_budget_bytes()`.
pub(crate) fn peek_shared_gpu_resident_matching<F>(
    backend_tag: &str,
    source_fingerprint: &str,
    bytes_per_snp: usize,
    padded_n: usize,
    m_total: usize,
    max_resident_rows: usize,
    allow_partial: bool,
    verify_prefix: F,
) -> Option<(usize, Arc<Bed2BitPackedMatrix>)>
where
    F: FnOnce(usize) -> ((u64, u64), (u64, u64)),
{
    let slot = active_shared_gpu_resident_cache_slot()?;
    slot.lock().ok().and_then(|guard| {
        let entry = guard.as_ref()?;
        let k = &entry.key;
        if k.backend_tag != backend_tag
            || k.source_fingerprint != source_fingerprint
            || k.bytes_per_snp != bytes_per_snp
            || k.padded_n != padded_n
            || k.m_total != m_total
            || k.resident_rows == 0
            || k.resident_rows > max_resident_rows
            || (k.resident_rows < m_total && !allow_partial)
        {
            return None;
        }
        let (row_indices_digest, luts_digest) = verify_prefix(k.resident_rows);
        if k.row_indices_digest == row_indices_digest && k.luts_digest == luts_digest {
            Some((k.resident_rows, Arc::clone(&entry.matrix)))
        } else {
            None
        }
    })
}

/// Stores a newly uploaded GPU-resident matrix in the active thread-local cache scope.
/// Rejects stale publishes if a global invalidation occurred after the matrix was built.
pub(crate) fn store_shared_gpu_resident(
    key: SharedGpuResidentCacheKey,
    matrix: Arc<Bed2BitPackedMatrix>,
) {
    let Some(slot) = active_shared_gpu_resident_cache_slot() else {
        return;
    };
    let Ok(epoch_guard) = shared_gpu_cache_epoch_lock().read() else {
        return;
    };
    if *epoch_guard != matrix.created_epoch {
        return;
    }
    if let Ok(mut guard) = slot.lock() {
        *guard = Some(CachedSharedGpuResident { key, matrix });
    };
}

/// Drops any cached GPU-resident packed matrix in the active thread-local cache scope.
pub(crate) fn clear_shared_gpu_resident_cache() {
    if let Some(slot) = active_shared_gpu_resident_cache_slot() {
        if let Ok(mut guard) = slot.lock() {
            *guard = None;
        }
    }
}

/// Drops all cached GPU-resident packed matrices across every thread and nested scope
/// and advances the global epoch so in-flight stale builds cannot re-publish.
pub(crate) fn clear_all_shared_gpu_resident_caches() {
    let Ok(mut epoch_guard) = shared_gpu_cache_epoch_lock().write() else {
        return;
    };
    *epoch_guard = epoch_guard.wrapping_add(1);
    let live_slots: Vec<SharedGpuResidentCacheSlot> = {
        let Ok(mut reg) = all_shared_gpu_resident_slots().lock() else {
            return;
        };
        let mut slots = Vec::with_capacity(reg.len());
        reg.retain(|w| {
            if let Some(s) = w.upgrade() {
                slots.push(s);
                true
            } else {
                false
            }
        });
        slots
    };
    for slot in live_slots {
        if let Ok(mut guard) = slot.lock() {
            *guard = None;
        }
    }
}

#[cfg(test)]
pub(crate) fn shared_gpu_resident_cache_is_populated() -> bool {
    active_shared_gpu_resident_cache_slot()
        .and_then(|slot| slot.lock().ok().map(|guard| guard.is_some()))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::{
        build_centered_additive_luts_f32, compute_centered_additive_lut_f32, Bed2BitGpuContext,
    };
    use crate::decode::decode_centered_block_packed_f32;
    use crate::lmm_common::rotate_snp_block_with_ut;

    static NATIVE_NOTICE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn lock_native_notice_test() -> std::sync::MutexGuard<'static, ()> {
        NATIVE_NOTICE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn native_notice_capture_buffers_and_drains_when_enabled() {
        let _test_guard = lock_native_notice_test();
        let _ = super::drain_native_warnings();
        super::set_native_warning_capture(true);
        super::emit_native_notice("info", "[janusx] First-time Ascend NPU setup");
        super::emit_native_notice("warning", "Ascend C kernel auto-build failed");
        let drained = super::end_native_warning_capture_and_drain();
        assert_eq!(
            drained,
            vec![
                (
                    "info".to_string(),
                    "[janusx] First-time Ascend NPU setup".to_string()
                ),
                (
                    "warning".to_string(),
                    "Ascend C kernel auto-build failed".to_string()
                ),
            ]
        );
        // Capture depth is now 0, so subsequent notices are not buffered.
        super::emit_native_notice("info", "standalone notice after capture closed");
        assert!(super::drain_native_warnings().is_empty());
    }

    #[test]
    fn native_notice_overlapping_scopes_isolate_queues() {
        let _test_guard = lock_native_notice_test();
        let s1 = super::begin_native_warning_capture_scope();
        super::emit_native_notice("info", "scope-1-info");

        let s2 = super::begin_native_warning_capture_scope();
        super::emit_native_notice("warning", "scope-2-warn");

        // Closing outer scope s1 must drain only s1 and leave s2 intact.
        let drained_s1 = super::end_native_warning_capture_scope(s1);
        assert_eq!(
            drained_s1,
            vec![("info".to_string(), "scope-1-info".to_string())]
        );

        // Subsequent notices still route to the remaining active scope s2.
        super::emit_native_notice("info", "scope-2-after-s1-closed");
        let drained_s2 = super::end_native_warning_capture_scope(s2);
        assert_eq!(
            drained_s2,
            vec![
                ("warning".to_string(), "scope-2-warn".to_string()),
                ("info".to_string(), "scope-2-after-s1-closed".to_string()),
            ]
        );

        // No active scopes remain, so new notices are not buffered.
        super::emit_native_notice("info", "standalone after scopes closed");
        assert!(super::drain_native_warnings().is_empty());
    }

    #[test]
    fn native_notice_cross_thread_scopes_isolate_and_propagate() {
        use std::sync::{Arc, Barrier};

        let _test_guard = lock_native_notice_test();
        let open_barrier = Arc::new(Barrier::new(2));
        let emit_barrier = Arc::new(Barrier::new(2));

        let ob_a = Arc::clone(&open_barrier);
        let eb_a = Arc::clone(&emit_barrier);
        let handle_a = std::thread::spawn(move || {
            let scope_a = super::begin_native_warning_capture_scope();
            ob_a.wait();
            super::emit_native_notice("info", "thread-a-info");
            let inherited = super::current_native_notice_scope_id();
            let worker = std::thread::spawn(move || {
                let _guard = super::enter_native_notice_scope(inherited);
                super::emit_native_notice("info", "thread-a-worker-info");
            });
            worker.join().expect("worker thread should finish");
            eb_a.wait();
            super::end_native_warning_capture_scope(scope_a)
        });

        let ob_b = Arc::clone(&open_barrier);
        let eb_b = Arc::clone(&emit_barrier);
        let handle_b = std::thread::spawn(move || {
            let scope_b = super::begin_native_warning_capture_scope();
            ob_b.wait();
            super::emit_native_notice("warning", "thread-b-warn");
            eb_b.wait();
            super::end_native_warning_capture_scope(scope_b)
        });

        let drained_a = handle_a.join().expect("thread A should finish");
        let drained_b = handle_b.join().expect("thread B should finish");
        assert_eq!(
            drained_a,
            vec![
                ("info".to_string(), "thread-a-info".to_string()),
                ("info".to_string(), "thread-a-worker-info".to_string()),
            ]
        );
        assert_eq!(
            drained_b,
            vec![("warning".to_string(), "thread-b-warn".to_string())]
        );
    }

    #[test]
    fn native_notice_legacy_api_cannot_steal_other_thread_scope() {
        use std::sync::{Arc, Barrier};

        let _test_guard = lock_native_notice_test();
        for use_legacy_on_a in [false, true] {
            let emitted_barrier = Arc::new(Barrier::new(2));
            let stolen_attempt_done = Arc::new(Barrier::new(2));

            let eb_a = Arc::clone(&emitted_barrier);
            let sd_a = Arc::clone(&stolen_attempt_done);
            let handle_a = std::thread::spawn(move || {
                let scope_id = if use_legacy_on_a {
                    super::set_native_warning_capture(true);
                    None
                } else {
                    Some(super::begin_native_warning_capture_scope())
                };
                for i in 0..11 {
                    super::emit_native_notice("info", &format!("[RSVD-TIME] step={i}"));
                }
                eb_a.wait();
                sd_a.wait();
                if let Some(sid) = scope_id {
                    super::end_native_warning_capture_scope(sid)
                } else {
                    super::end_native_warning_capture_and_drain()
                }
            });

            let eb_b = Arc::clone(&emitted_barrier);
            let sd_b = Arc::clone(&stolen_attempt_done);
            let handle_b = std::thread::spawn(move || {
                eb_b.wait();
                // Thread B never enabled capture; legacy APIs must not steal or close Thread A's scope.
                let stolen_drain = super::drain_native_warnings();
                let stolen_end = super::end_native_warning_capture_and_drain();
                super::set_native_warning_capture(false);
                sd_b.wait();
                (stolen_drain, stolen_end)
            });

            let (stolen_drain, stolen_end) = handle_b.join().expect("thread B should finish");
            let drained_a = handle_a.join().expect("thread A should finish");
            assert!(stolen_drain.is_empty(), "legacy drain stole another thread's notices");
            assert!(stolen_end.is_empty(), "legacy end stole/closed another thread's scope");
            assert_eq!(drained_a.len(), 11);
        }
    }

    #[test]
    fn centered_additive_lut_matches_cpu_decode_exactly() {
        let n = 13usize;
        let bps = (n + 3) / 4;
        let packed: Vec<u8> = vec![
            0b11_10_01_00,
            0b00_11_10_01,
            0b10_01_00_11,
            0b11_01_10_11,
            0b00_00_00_00,
            0b10_10_10_10,
            0b11_11_11_11,
            0b00_00_00_01,
            0b01_01_01_01,
            0b11_00_10_01,
            0b00_10_11_00,
            0b10_10_10_10,
            0b10_11_00_01,
            0b01_10_11_00,
            0b11_00_01_10,
            0b01_00_11_00,
            0b11_11_10_10,
            0b00_00_01_01,
            0b10_10_11_11,
            0b11_11_11_00,
        ];
        let flip = [false, true, false, true, false];
        let maf = [0.25_f32, 0.42_f32, 0.15_f32, 0.50_f32, 0.08_f32];

        let mut cpu_decoded = vec![0.0_f32; 5 * n];
        decode_centered_block_packed_f32(
            &packed,
            bps,
            &flip,
            &maf,
            None,
            0,
            5,
            n,
            true,
            None,
            None,
            &mut cpu_decoded,
        );

        let identity_idx: Vec<usize> = (0..n).collect();
        for r in 0..5 {
            let row = &packed[r * bps..(r + 1) * bps];
            let lut = compute_centered_additive_lut_f32(
                row,
                n,
                true,
                &identity_idx,
                None,
                flip[r],
                maf[r],
            );
            let (lut_ref, sumsq_ref) = super::compute_centered_additive_lut_and_sumsq_f32(
                row,
                n,
                true,
                &identity_idx,
                None,
                flip[r],
                maf[r],
            );
            let (missing, het, hom_alt) = crate::gfreader::count_packed_row_counts(row, n);
            let (lut_from_counts, sumsq_from_counts) =
                super::centered_additive_lut_and_sumsq_from_counts_f32(
                    n, missing, het, hom_alt, flip[r], maf[r],
                );
            assert_eq!(lut_from_counts, lut, "row={r}: count-based LUT mismatch");
            assert_eq!(lut_from_counts, lut_ref, "row={r}: ref LUT mismatch");
            assert_eq!(
                sumsq_from_counts, sumsq_ref,
                "row={r}: count-based sumsq mismatch"
            );
            for j in 0..n {
                let code = ((row[j >> 2] >> ((j & 3) * 2)) & 0b11) as usize;
                let got = lut[code];
                let expected = cpu_decoded[r * n + j];
                assert!(
                    (got - expected).abs() <= 1e-6,
                    "row={r} j={j}: got={got}, expected={expected}"
                );
            }
        }
    }

    #[test]
    fn gpu_gemm_fwd_matches_cpu_rotate_when_metal_available() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };

        let n = 67usize;
        let m_total = 80usize;
        let bps = (n + 3) / 4;
        let mut packed = vec![0u8; m_total * bps];
        for (i, b) in packed.iter_mut().enumerate() {
            *b = ((i * 73 + 19) % 251) as u8;
        }
        let row_indices: Vec<usize> = (0..m_total).step_by(2).collect();
        let rows = row_indices.len();
        let flip: Vec<bool> = (0..rows).map(|i| i % 3 == 0).collect();
        let maf: Vec<f32> = (0..rows).map(|i| 0.05 + 0.01 * (i as f32 % 40.0)).collect();

        let mut u_t = vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                u_t[r * n + c] = (((r * 31 + c * 17) % 97) as f32 - 48.0) * 0.01;
            }
        }

        let mut g_cpu = vec![0.0_f32; rows * n];
        decode_centered_block_packed_f32(
            &packed,
            bps,
            &flip,
            &maf,
            Some(&row_indices),
            0,
            rows,
            n,
            true,
            None,
            None,
            &mut g_cpu,
        );
        let mut rot_cpu = vec![0.0_f32; rows * n];
        rotate_snp_block_with_ut(&g_cpu, rows, n, &u_t, &mut rot_cpu);

        let rhs = ctx
            .prepare_rhs_f32(&u_t, n, n, true)
            .expect("prepare transposed U on Metal");
        let mut luts = Vec::new();
        let mut ridx_u32 = Vec::new();
        let identity_idx: Vec<usize> = (0..n).collect();
        build_centered_additive_luts_f32(
            &packed,
            bps,
            &flip,
            &maf,
            Some(&row_indices),
            0,
            rows,
            n,
            true,
            &identity_idx,
            None,
            &mut luts,
            &mut ridx_u32,
        )
        .expect("build LUTs");

        let mut rot_gpu = vec![0.0_f32; rows * n];
        ctx.gemm_fwd_f32(
            &packed,
            bps,
            Some(&ridx_u32),
            &luts,
            rows,
            n,
            &rhs,
            &mut rot_gpu,
        )
        .expect("Metal gemm_fwd_f32");

        let mut max_abs = 0.0_f32;
        let mut diff_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (&a, &b) in rot_gpu.iter().zip(rot_cpu.iter()) {
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            diff_sq += (d as f64) * (d as f64);
            ref_sq += (b as f64) * (b as f64);
        }
        let rel_l2 = (diff_sq / ref_sq.max(1e-30)).sqrt();
        assert!(
            rel_l2 < 1e-5 && max_abs < 1e-4,
            "Metal vs CPU mismatch: rel_l2={rel_l2:.3e}, max_abs={max_abs:.3e}"
        );
    }

    #[test]
    fn bit2_subset_count_plan_matches_scalar_and_rejects_dups() {
        let n_samples = 29usize;
        let bps = (n_samples + 3) / 4;
        let row: Vec<u8> = (0..bps).map(|i| ((i * 67 + 13) % 256) as u8).collect();
        let scalar_c023 = |indices: &[usize]| -> (u64, u64, u64) {
            let (mut c0, mut c2, mut c3) = (0u64, 0u64, 0u64);
            for &sid in indices {
                match (row[sid >> 2] >> ((sid & 3) * 2)) & 0b11 {
                    0b00 => c0 += 1,
                    0b10 => c2 += 1,
                    0b11 => c3 += 1,
                    _ => {}
                }
            }
            (c0, c2, c3)
        };

        // Full samples (hits all_full_except_last fast path)
        let full: Vec<usize> = (0..n_samples).collect();
        let plan_full = super::Bit2SubsetCountPlan::new(bps, &full).expect("full plan");
        assert!(plan_full.all_full_except_last);
        assert_eq!(plan_full.count_c023(&row), scalar_c023(&full));

        // Arbitrary shuffled subset (missing 1 sample + CV-like gaps)
        let subset: Vec<usize> = vec![28, 0, 3, 4, 5, 7, 11, 14, 15, 19, 20, 22, 25];
        let plan_sub = super::Bit2SubsetCountPlan::new(bps, &subset).expect("subset plan");
        assert_eq!(plan_sub.count_c023(&row), scalar_c023(&subset));

        // Duplicate index must return None so callers fall back to scalar loop
        assert!(super::Bit2SubsetCountPlan::new(bps, &[0, 3, 3, 5]).is_none());
    }

    #[test]
    fn format_pcg_gpu_exec_tag_distinguishes_resident_stream_and_cpu_fallback() {
        assert_eq!(super::format_pcg_gpu_exec_tag(None, false, 0, 0, 0), "off");
        assert_eq!(
            super::format_pcg_gpu_exec_tag(Some("metal"), true, 40, 0, 0),
            "metal:resident(ok=40)"
        );
        assert_eq!(
            super::format_pcg_gpu_exec_tag(Some("metal"), true, 0, 12, 0),
            "metal:stream(ok=12)"
        );
        assert_eq!(
            super::format_pcg_gpu_exec_tag(Some("metal"), true, 5, 10, 0),
            "metal:resident(ok=5)+stream(ok=10)"
        );
        assert_eq!(
            super::format_pcg_gpu_exec_tag(Some("metal"), true, 0, 0, 8),
            "cpu(metal_fallback=8)"
        );
    }

    #[test]
    fn double_buffer_chunk_planner_respects_budget_slot_cap_and_alignment() {
        const MIB: u64 = 1024 * 1024;
        let budget = 12u64 * 1024 * MIB;
        let reserved = 512u64 * MIB;
        let slot_cap = 256u64 * MIB;
        // 256 MiB / 8192 B = 32,768 rows (multiple of 32)
        let rows = super::plan_double_buffer_chunk_rows_from_budget(
            budget, 0, reserved, 8192, slot_cap, 256, 65_536, 1_000_000,
        );
        assert_eq!(rows, Some(32_768));
        assert_eq!(rows.unwrap() % 32, 0);

        // Tight budget: (1 GiB - 128 MiB staging - 640 MiB reserved) / 2 = 128 MiB -> 16,384 rows
        let tight = super::plan_double_buffer_chunk_rows_from_budget(
            1024u64 * MIB,
            128u64 * MIB,
            640u64 * MIB,
            8192,
            slot_cap,
            256,
            65_536,
            1_000_000,
        );
        assert_eq!(tight, Some(16_384));
        assert_eq!(tight.unwrap() % 32, 0);

        // Exhausted budget returns None instead of exceeding the 80% cap
        let exhausted = super::plan_double_buffer_chunk_rows_from_budget(
            512u64 * MIB,
            0,
            1024u64 * MIB,
            8192,
            slot_cap,
            256,
            65_536,
            10_000,
        );
        assert_eq!(exhausted, None);

        // Ascend FP16 GRM counterexample: 224 MiB free + 384 MiB retained staging -> 80% = 486.4 MiB;
        // staging(384) + grm_out(16) + fp32_panel(128) + fp16_panel(64) + workspace(64) = 656 MiB -> None
        let ascend_budget = (608u64 * MIB).saturating_mul(4) / 5;
        let ascend_reserved = (16 + 128 + 64 + 64) * MIB;
        let ascend_fp16 = super::plan_double_buffer_chunk_rows_from_budget(
            ascend_budget,
            384u64 * MIB,
            ascend_reserved,
            512 + 16,
            128u64 * MIB,
            256,
            32_768,
            100_000,
        );
        assert_eq!(ascend_fp16, None);

        // Positive remainder smaller than 2 * min_rows * bytes_per_row also returns None
        let under_min = super::plan_double_buffer_chunk_rows_from_budget(
            1024u64 * MIB,
            0,
            1024u64 * MIB - MIB,
            8192,
            slot_cap,
            256,
            65_536,
            10_000,
        );
        assert_eq!(under_min, None);
    }

    #[test]
    fn partial_resident_planner_respects_budget_min_threshold_alignment_and_override() {
        // Total 100,000 rows, budget fits up to 37,500 rows, min 10,000, align 1,024 -> 36,864
        let planned =
            super::plan_partial_resident_rows(100_000, 10_000, 1024, None, |r| r <= 37_500);
        assert_eq!(planned, Some(36_864));
        assert_eq!(planned.unwrap() % 1024, 0);

        // Budget fits fewer than min_rows -> None (stay pure streaming)
        let too_small =
            super::plan_partial_resident_rows(100_000, 10_000, 1024, None, |r| r <= 9_999);
        assert_eq!(too_small, None);

        // Explicit override clamps upper bound and allows small prefixes for testing
        let overridden =
            super::plan_partial_resident_rows(2_000, 1_000, 1024, Some(300), |r| r <= 1_500);
        assert_eq!(overridden, Some(300));

        // Override still respects fits()
        let overridden_tight =
            super::plan_partial_resident_rows(2_000, 1_000, 1024, Some(300), |r| r <= 180);
        assert_eq!(overridden_tight, Some(180));

        // total_rows <= 1 cannot split into resident + tail
        assert_eq!(
            super::plan_partial_resident_rows(1, 1, 1, None, |_| true),
            None
        );
    }

    #[test]
    fn gpu_resident_ss_matches_cpu_centered_and_raw_with_subset_and_dups() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };

        let n = 67usize;
        let bps = (n + 3) / 4;
        let padded_n = bps * 4;
        let m_total = 48usize;
        let mut packed = vec![0u8; m_total * bps];
        for (i, b) in packed.iter_mut().enumerate() {
            *b = ((i * 53 + 29) % 251) as u8;
        }
        let row_indices_u32: Vec<u32> = (0..m_total as u32).step_by(2).collect();
        let rows = row_indices_u32.len();
        let mut luts = Vec::with_capacity(rows * 4);
        for r in 0..rows {
            let base = (r as f32) * 0.1 - 1.2;
            luts.extend_from_slice(&[base, 0.0, base + 0.7, base + 1.4]);
        }

        // Subset with gaps, non-zero tail samples, and a duplicate sample index.
        let mut sample_mult = vec![0u32; padded_n];
        let mut n_train = 0usize;
        for s in (0..n).step_by(2) {
            let mult = if s % 6 == 0 { 2u32 } else { 1u32 };
            sample_mult[s] = mult;
            n_train += mult as usize;
        }
        // Put non-zero garbage in padding lanes [n..padded_n) to verify bridge clamps tail.
        for slot in &mut sample_mult[n..padded_n] {
            *slot = 7;
        }

        let mut cpu_centered = 0.0_f64;
        let mut cpu_raw = 0.0_f64;
        for (r, &src_u32) in row_indices_u32.iter().enumerate() {
            let row = &packed[(src_u32 as usize) * bps..(src_u32 as usize + 1) * bps];
            let lut = &luts[r * 4..(r + 1) * 4];
            let mut sum = 0.0_f64;
            let mut sumsq = 0.0_f64;
            for s in 0..n {
                let mult = sample_mult[s] as f64;
                if mult == 0.0 {
                    continue;
                }
                let code = ((row[s >> 2] >> ((s & 3) * 2)) & 0b11) as usize;
                let v = lut[code] as f64;
                sum += mult * v;
                sumsq += mult * v * v;
            }
            cpu_raw += sumsq;
            cpu_centered += (sumsq - (sum * sum) / (n_train as f64)).max(0.0);
        }

        let mat = ctx
            .create_packed_matrix(
                &packed,
                bps,
                Some(row_indices_u32.as_slice()),
                &luts,
                rows,
                n,
            )
            .expect("create_packed_matrix");

        let gpu_centered = ctx
            .resident_ss_f64(&mat, &sample_mult, true)
            .expect("resident_ss_f64 centered");
        let gpu_raw = ctx
            .resident_ss_f64(&mat, &sample_mult, false)
            .expect("resident_ss_f64 raw");

        let rel_c = (gpu_centered - cpu_centered).abs() / cpu_centered.abs().max(1e-12);
        let rel_r = (gpu_raw - cpu_raw).abs() / cpu_raw.abs().max(1e-12);
        assert!(
            rel_c < 1e-5,
            "resident_ss centered mismatch: gpu={gpu_centered}, cpu={cpu_centered}, rel={rel_c:.3e}"
        );
        assert!(
            rel_r < 1e-5,
            "resident_ss raw mismatch: gpu={gpu_raw}, cpu={cpu_raw}, rel={rel_r:.3e}"
        );
    }

    #[test]
    fn gpu_resident_ss_batch_matches_cpu_binary_and_dups_across_k_tiles() {
        let Ok(ctx) = Bed2BitGpuContext::global() else {
            return;
        };

        // Test both bps % 4 != 0 (n=67, bps=17) and bps % 4 == 0 (n=144, bps=36),
        // and both k=6 (<= 8 tile) and k=10 (> 8 tile boundary), for binary masks and duplicates.
        for &(n, k, with_dups) in &[
            (67usize, 6usize, false),
            (144usize, 10usize, false),
            (67usize, 10usize, true),
        ] {
            let bps = (n + 3) / 4;
            let padded_n = bps * 4;
            let m_total = 64usize;
            let mut packed = vec![0u8; m_total * bps];
            for (i, b) in packed.iter_mut().enumerate() {
                *b = ((i * 71 + 17) % 251) as u8;
            }
            let row_indices_u32: Vec<u32> = (0..m_total as u32).step_by(2).collect();
            let rows = row_indices_u32.len();
            let mut luts = Vec::with_capacity(rows * 4);
            for r in 0..rows {
                let base = (r as f32) * 0.13 - 1.5;
                luts.extend_from_slice(&[base, 0.25, base + 0.65, base + 1.35]);
            }

            let mut sample_mults_rm = vec![0u32; k * padded_n];
            let mut n_trains = vec![0usize; k];
            for c in 0..k {
                let col = &mut sample_mults_rm[c * padded_n..(c + 1) * padded_n];
                for s in 0..n {
                    // Leave column k-1 as all-zero in one case to verify empty-column guard.
                    let m = if c + 1 == k && with_dups {
                        0u32
                    } else if (s + c) % 5 == 0 {
                        0u32
                    } else if with_dups && (s + c) % 7 == 0 {
                        2u32
                    } else {
                        1u32
                    };
                    col[s] = m;
                    n_trains[c] += m as usize;
                }
                // Non-zero garbage in padding tail [n..padded_n) must be ignored.
                for slot in &mut col[n..padded_n] {
                    *slot = 5;
                }
            }

            let mut cpu_centered = vec![0.0_f64; k];
            let mut cpu_raw = vec![0.0_f64; k];
            for (r, &src_u32) in row_indices_u32.iter().enumerate() {
                let row = &packed[(src_u32 as usize) * bps..(src_u32 as usize + 1) * bps];
                let lut = &luts[r * 4..(r + 1) * 4];
                for c in 0..k {
                    let col = &sample_mults_rm[c * padded_n..(c + 1) * padded_n];
                    let mut sum = 0.0_f64;
                    let mut sumsq = 0.0_f64;
                    for s in 0..n {
                        let mult = col[s] as f64;
                        if mult == 0.0 {
                            continue;
                        }
                        let code = ((row[s >> 2] >> ((s & 3) * 2)) & 0b11) as usize;
                        let v = lut[code] as f64;
                        sum += mult * v;
                        sumsq += mult * v * v;
                    }
                    cpu_raw[c] += sumsq;
                    if n_trains[c] > 0 {
                        cpu_centered[c] += (sumsq - (sum * sum) / (n_trains[c] as f64)).max(0.0);
                    }
                }
            }

            let mat = ctx
                .create_packed_matrix(
                    &packed,
                    bps,
                    Some(row_indices_u32.as_slice()),
                    &luts,
                    rows,
                    n,
                )
                .expect("create_packed_matrix");

            let gpu_centered = ctx
                .resident_ss_batch_f64(&mat, &sample_mults_rm, k, true)
                .expect("resident_ss_batch_f64 centered");
            let gpu_raw = ctx
                .resident_ss_batch_f64(&mat, &sample_mults_rm, k, false)
                .expect("resident_ss_batch_f64 raw");

            for c in 0..k {
                let rel_c =
                    (gpu_centered[c] - cpu_centered[c]).abs() / cpu_centered[c].abs().max(1e-12);
                let rel_r = (gpu_raw[c] - cpu_raw[c]).abs() / cpu_raw[c].abs().max(1e-12);
                assert!(
                    rel_c < 1e-5,
                    "resident_ss_batch centered mismatch (n={n}, k={k}, dups={with_dups}, c={c}): gpu={}, cpu={}, rel={rel_c:.3e}",
                    gpu_centered[c],
                    cpu_centered[c]
                );
                assert!(
                    rel_r < 1e-5,
                    "resident_ss_batch raw mismatch (n={n}, k={k}, dups={with_dups}, c={c}): gpu={}, cpu={}, rel={rel_r:.3e}",
                    gpu_raw[c],
                    cpu_raw[c]
                );
            }
        }
    }
}
