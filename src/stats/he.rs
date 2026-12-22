use numpy::{PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::bedmath::{
    decode_standardized_packed_block_rows_f32, is_identity_indices, packed_byte_lut,
};
use crate::blas::{
    cblas_sgemm_dispatch, CblasInt, OpenBlasThreadGuard, CBLAS_NO_TRANS, CBLAS_ROW_MAJOR,
    CBLAS_TRANS,
};
use crate::gload::WindowedBedMatrix;
use crate::linalg::{cholesky_inplace, cholesky_solve_into};
use crate::packed::bed_packed_row_flip_mask;
use crate::pipeline::run_double_buffer;
use crate::rrblup::compact_packed_chunk_for_gpu;
use crate::stats_common::{env_truthy, get_cached_pool, map_err_string_to_py, parse_index_vec_i64};

pub const HE_BOUNDARY_INTERIOR: u8 = 0;
pub const HE_BOUNDARY_SIGMA_G_ZERO: u8 = 1;
pub const HE_BOUNDARY_SIGMA_E_ZERO: u8 = 2;
pub const HE_BOUNDARY_ORIGIN: u8 = 3;

#[derive(Clone, Debug)]
pub struct HePcgResult {
    pub sigma_g2: f64,
    pub sigma_e2: f64,
    pub h2: f64,
    pub lambda: f64,
    pub converged: bool,
    pub iters: usize,
    pub rel_res: f64,
    pub m_effective: usize,
    pub tr_k: f64,
    pub tr_p: f64,
    pub tr_k2: f64,
    pub tr_k2_solve: f64,
    pub y_ky: f64,
    pub y_y: f64,
    pub nnls_projected: bool,
    pub boundary_status: u8,
    pub exact_trace_used: bool,
}

#[derive(Clone, Debug)]
pub struct RowStdStats {
    pub row_mean: Vec<f32>,
    pub row_inv_sd: Vec<f32>,
    pub m_effective: usize,
    pub sample_diag_sum: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
struct CovariateProjector {
    n: usize,
    p: usize,
    x: Vec<f64>,
    chol_xtx: Vec<f64>,
}

#[derive(Clone, Debug)]
struct ProjectionWorkspace {
    xtv: Vec<f64>,
    beta: Vec<f64>,
}

impl ProjectionWorkspace {
    fn new(p: usize) -> Self {
        Self {
            xtv: vec![0.0_f64; p],
            beta: vec![0.0_f64; p],
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct GrmApplyWorkspace {
    block: Vec<f32>,
    tmp: Vec<f32>,
}

impl GrmApplyWorkspace {
    pub(crate) fn new() -> Self {
        Self {
            block: Vec::new(),
            tmp: Vec::new(),
        }
    }

    fn ensure(&mut self, row_step: usize, n_out: usize, rhs_cols: usize) {
        let need_block = row_step.saturating_mul(n_out);
        if self.block.len() < need_block {
            self.block.resize(need_block, 0.0_f32);
        }
        let need_tmp = row_step.saturating_mul(rhs_cols);
        if self.tmp.len() < need_tmp {
            self.tmp.resize(need_tmp, 0.0_f32);
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HeApplyTiming {
    decode_secs: f64,
    xmul_secs: f64,
    xtmul_secs: f64,
    gpu_attempted: bool,
    gpu_ok_chunks: u64,
    gpu_fallback_chunks: u64,
}

impl HeApplyTiming {
    #[inline]
    fn gemm_secs(&self) -> f64 {
        self.xmul_secs + self.xtmul_secs
    }

    fn combined_gpu_tag(&self, other: &Self) -> String {
        let attempted = self.gpu_attempted || other.gpu_attempted;
        let ok = self.gpu_ok_chunks.saturating_add(other.gpu_ok_chunks);
        let fb = self
            .gpu_fallback_chunks
            .saturating_add(other.gpu_fallback_chunks);
        let base = if attempted {
            crate::bed2bit_gpu::Bed2BitGpuContext::global()
                .ok()
                .map(|c| c.backend_tag().to_string())
        } else {
            None
        };
        crate::bed2bit_gpu::format_gpu_exec_tag(base.as_deref(), ok, fb)
    }
}

const SMALL_RHS_PAR_ROW_BLOCK: usize = 64;
const SMALL_RHS_PAR_COL_BLOCK: usize = 256;

enum HeGrmSource<'a> {
    Resident {
        packed_flat: &'a [u8],
        bytes_per_snp: usize,
    },
    Windowed {
        matrix: WindowedBedMatrix,
        bytes_per_snp: usize,
    },
}

impl HeGrmSource<'_> {
    #[inline]
    fn bytes_per_snp(&self) -> usize {
        match self {
            Self::Resident { bytes_per_snp, .. } | Self::Windowed { bytes_per_snp, .. } => {
                *bytes_per_snp
            }
        }
    }

    #[inline]
    fn total_rows(&self) -> usize {
        match self {
            Self::Resident {
                packed_flat,
                bytes_per_snp,
            } => packed_flat.len() / (*bytes_per_snp).max(1),
            Self::Windowed { matrix, .. } => matrix.n_source_snps(),
        }
    }
}

#[inline]
fn he_stream_window_mb(
    block_rows: usize,
    bytes_per_snp: usize,
    mmap_window_mb: Option<usize>,
) -> usize {
    let need_bytes = block_rows
        .max(1)
        .saturating_mul(bytes_per_snp.max(1))
        .max(1);
    let need_mb = need_bytes.div_ceil(1024 * 1024).max(1);
    mmap_window_mb
        .map(|v| v.max(need_mb))
        .unwrap_or(need_mb)
        .max(1)
}

fn emit_he_stage_timing(
    label: &str,
    batch_done: usize,
    batch_total: usize,
    train_maf_secs: f64,
    decode_secs: f64,
    xmul_secs: f64,
    xtmul_secs: f64,
    trace_secs: f64,
    total_secs: f64,
    gpu_tag: &str,
) {
    let total = total_secs.max(1e-12_f64);
    let other_secs =
        (total_secs - train_maf_secs - decode_secs - xmul_secs - xtmul_secs - trace_secs).max(0.0);
    let pct = |x: f64| -> f64 { (x * 100.0) / total };
    crate::bed2bit_gpu::emit_native_notice("info", &format!(
        "HE stage timing {} batch={}/{} train_maf={:.3}s ({:.1}%) decode={:.3}s ({:.1}%) xmul={:.3}s ({:.1}%) xtmul={:.3}s ({:.1}%) trace={:.3}s ({:.1}%) other={:.3}s ({:.1}%) total={:.3}s bed2bit_gpu={}",
        label,
        batch_done,
        batch_total,
        train_maf_secs,
        pct(train_maf_secs),
        decode_secs,
        pct(decode_secs),
        xmul_secs,
        pct(xmul_secs),
        xtmul_secs,
        pct(xtmul_secs),
        trace_secs,
        pct(trace_secs),
        other_secs,
        pct(other_secs),
        total_secs,
        gpu_tag,
    ));
}

impl CovariateProjector {
    fn from_optional_covariates(
        y_len: usize,
        x_cov: Option<&[f64]>,
        p_cov: usize,
    ) -> Result<Self, String> {
        let n = y_len;
        if n == 0 {
            return Err("CovariateProjector requires n > 0".to_string());
        }
        if let Some(x) = x_cov {
            if p_cov == 0 {
                return Err("x_cov provided but p_cov == 0".to_string());
            }
            if x.len() != n.saturating_mul(p_cov) {
                return Err(format!(
                    "x_cov length mismatch: got {}, expected {}",
                    x.len(),
                    n.saturating_mul(p_cov)
                ));
            }
            if x.iter().any(|v| !v.is_finite()) {
                return Err("x_cov contains non-finite values".to_string());
            }
        } else if p_cov != 0 {
            return Err("p_cov > 0 but x_cov is None".to_string());
        }

        let p = 1usize.saturating_add(p_cov);
        if n <= p {
            return Err(format!(
                "HE projection requires n > rank(X): n={n}, p(with intercept)={p}"
            ));
        }

        let mut x = vec![0.0_f64; n * p];
        for i in 0..n {
            x[i * p] = 1.0_f64;
        }
        if let Some(x_cov_flat) = x_cov {
            for i in 0..n {
                let src = &x_cov_flat[i * p_cov..(i + 1) * p_cov];
                let dst = &mut x[i * p + 1..(i + 1) * p];
                dst.copy_from_slice(src);
            }
        }

        let mut xtx = vec![0.0_f64; p * p];
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            for a in 0..p {
                let va = row[a];
                for b in 0..=a {
                    xtx[a * p + b] += va * row[b];
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                xtx[b * p + a] = xtx[a * p + b];
            }
        }

        cholesky_inplace(&mut xtx, p).ok_or_else(|| {
            format!("HE covariate projection failed: X'X is singular or ill-conditioned (p={p})")
        })?;

        Ok(Self {
            n,
            p,
            x,
            chol_xtx: xtx,
        })
    }

    #[inline]
    fn tr_p(&self) -> f64 {
        ((self.n as f64) - (self.p as f64)).max(1.0_f64)
    }

    fn project_vec_f64_in_place(
        &self,
        v: &mut [f64],
        ws: &mut ProjectionWorkspace,
    ) -> Result<(), String> {
        if v.len() != self.n {
            return Err(format!(
                "project_vec_f64_in_place length mismatch: got {}, expected {}",
                v.len(),
                self.n
            ));
        }
        ws.xtv.fill(0.0_f64);
        for i in 0..self.n {
            let vi = v[i];
            let row = &self.x[i * self.p..(i + 1) * self.p];
            for (a, &x_ia) in row.iter().enumerate() {
                ws.xtv[a] += x_ia * vi;
            }
        }
        cholesky_solve_into(&self.chol_xtx, self.p, &ws.xtv, &mut ws.beta);
        for i in 0..self.n {
            let row = &self.x[i * self.p..(i + 1) * self.p];
            let mut xb = 0.0_f64;
            for (a, &x_ia) in row.iter().enumerate() {
                xb += x_ia * ws.beta[a];
            }
            v[i] -= xb;
        }
        Ok(())
    }

    fn project_mat_f32_in_place(
        &self,
        mat: &mut [f32],
        n_cols: usize,
        ws: &mut ProjectionWorkspace,
    ) -> Result<(), String> {
        if mat.len() != self.n.saturating_mul(n_cols) {
            return Err(format!(
                "project_mat_f32_in_place length mismatch: got {}, expected {}",
                mat.len(),
                self.n.saturating_mul(n_cols)
            ));
        }
        if n_cols == 0 {
            return Ok(());
        }
        for c in 0..n_cols {
            ws.xtv.fill(0.0_f64);
            for i in 0..self.n {
                let vi = mat[i * n_cols + c] as f64;
                let row = &self.x[i * self.p..(i + 1) * self.p];
                for (a, &x_ia) in row.iter().enumerate() {
                    ws.xtv[a] += x_ia * vi;
                }
            }
            cholesky_solve_into(&self.chol_xtx, self.p, &ws.xtv, &mut ws.beta);
            for i in 0..self.n {
                let row = &self.x[i * self.p..(i + 1) * self.p];
                let mut xb = 0.0_f64;
                for (a, &x_ia) in row.iter().enumerate() {
                    xb += x_ia * ws.beta[a];
                }
                let idx = i * n_cols + c;
                mat[idx] -= xb as f32;
            }
        }
        Ok(())
    }
}

#[inline]
fn dot_f32_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum()
}

#[inline]
fn oriented_minor_freq_from_input(raw_freq: f32, flip: bool) -> Result<f32, String> {
    if !raw_freq.is_finite() {
        return Err("row_maf contains non-finite values".to_string());
    }
    let af = raw_freq.clamp(0.0_f32, 1.0_f32);
    // Backward-compatible interpretation:
    // - <=0.5 is assumed to already be MAF.
    // - >0.5 is treated as allele-frequency input; when flip=true we convert to
    //   minor-allele frequency, otherwise keep orientation consistent with decode.
    let p = if af <= 0.5_f32 {
        af
    } else if flip {
        1.0_f32 - af
    } else {
        af
    };
    Ok(p.clamp(0.0_f32, 1.0_f32))
}

#[inline]
fn prefer_parallel_small_rhs(
    rows: usize,
    cols: usize,
    n_rhs: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> bool {
    if n_rhs == 0 {
        return false;
    }
    let Some(tp) = pool else {
        return false;
    };
    if tp.current_num_threads() <= 1 {
        return false;
    }
    let work = rows.saturating_mul(cols).saturating_mul(n_rhs);
    n_rhs <= 64 && work >= 262_144
}

#[inline(always)]
fn accum_scaled_rhs_f32(out_row: &mut [f32], rhs_row: &[f32], a: f32) {
    debug_assert_eq!(out_row.len(), rhs_row.len());
    let len = out_row.len();
    let mut t = 0usize;
    while t + 16 <= len {
        out_row[t] += a * rhs_row[t];
        out_row[t + 1] += a * rhs_row[t + 1];
        out_row[t + 2] += a * rhs_row[t + 2];
        out_row[t + 3] += a * rhs_row[t + 3];
        out_row[t + 4] += a * rhs_row[t + 4];
        out_row[t + 5] += a * rhs_row[t + 5];
        out_row[t + 6] += a * rhs_row[t + 6];
        out_row[t + 7] += a * rhs_row[t + 7];
        out_row[t + 8] += a * rhs_row[t + 8];
        out_row[t + 9] += a * rhs_row[t + 9];
        out_row[t + 10] += a * rhs_row[t + 10];
        out_row[t + 11] += a * rhs_row[t + 11];
        out_row[t + 12] += a * rhs_row[t + 12];
        out_row[t + 13] += a * rhs_row[t + 13];
        out_row[t + 14] += a * rhs_row[t + 14];
        out_row[t + 15] += a * rhs_row[t + 15];
        t += 16;
    }
    while t + 8 <= len {
        out_row[t] += a * rhs_row[t];
        out_row[t + 1] += a * rhs_row[t + 1];
        out_row[t + 2] += a * rhs_row[t + 2];
        out_row[t + 3] += a * rhs_row[t + 3];
        out_row[t + 4] += a * rhs_row[t + 4];
        out_row[t + 5] += a * rhs_row[t + 5];
        out_row[t + 6] += a * rhs_row[t + 6];
        out_row[t + 7] += a * rhs_row[t + 7];
        t += 8;
    }
    while t + 4 <= len {
        out_row[t] += a * rhs_row[t];
        out_row[t + 1] += a * rhs_row[t + 1];
        out_row[t + 2] += a * rhs_row[t + 2];
        out_row[t + 3] += a * rhs_row[t + 3];
        t += 4;
    }
    while t < len {
        out_row[t] += a * rhs_row[t];
        t += 1;
    }
}

pub fn build_row_standardization_stats_with_options<F>(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    sample_idx: &[usize],
    packed_row_indices: Option<&[usize]>,
    std_eps32: f32,
    use_train_maf: bool,
    compute_sample_diag: bool,
    pool: Option<&Arc<rayon::ThreadPool>>,
    mut progress_callback: Option<&mut F>,
    progress_every_rows: usize,
) -> Result<RowStdStats, String>
where
    F: FnMut(usize, usize) -> Result<(), String>,
{
    let m = row_flip.len();
    if row_maf.len() != m {
        return Err("build_row_standardization_stats: length mismatch".to_string());
    }
    if bytes_per_snp == 0 || (packed_flat.len() % bytes_per_snp) != 0 {
        return Err("build_row_standardization_stats: packed length mismatch".to_string());
    }
    let m_packed = packed_flat.len() / bytes_per_snp;
    if let Some(row_idx) = packed_row_indices {
        if row_idx.len() != m {
            return Err("build_row_standardization_stats: row index length mismatch".to_string());
        }
        if row_idx.iter().any(|&idx| idx >= m_packed) {
            return Err("build_row_standardization_stats: row index out of bounds".to_string());
        }
    } else if m_packed != m {
        return Err("build_row_standardization_stats: packed length mismatch".to_string());
    }
    let n_out = sample_idx.len();
    let mut row_mean = vec![0.0_f32; m];
    let mut row_inv_sd = vec![0.0_f32; m];
    let mut sample_diag_sum = if compute_sample_diag {
        Some(vec![0.0_f32; n_out])
    } else {
        None
    };
    let subset_count_plan = if use_train_maf {
        crate::bed2bit_gpu::Bit2SubsetCountPlan::new(bytes_per_snp, sample_idx)
    } else {
        None
    };
    let compute_row = |j: usize,
                       mean_slot: &mut f32,
                       inv_sd_slot: &mut f32,
                       mut diag_slot: Option<&mut [f32]>|
     -> Result<usize, String> {
        let flip = row_flip[j];
        let mut p = oriented_minor_freq_from_input(row_maf[j], flip)?;
        let src_row = packed_row_indices.map(|idx| idx[j]).unwrap_or(j);
        let row = &packed_flat[src_row * bytes_per_snp..(src_row + 1) * bytes_per_snp];
        if use_train_maf {
            let (non_missing, alt_sum) = if let Some(ref plan) = subset_count_plan {
                let (c0, c2, c3) = plan.count_c023(row);
                ((c0 + c2 + c3) as usize, (c2 + 2 * c3) as usize)
            } else {
                let mut nm = 0usize;
                let mut alt = 0usize;
                for &sid in sample_idx {
                    let code = (row[sid >> 2] >> ((sid & 3) * 2)) & 0b11;
                    match code {
                        0b00 => {
                            nm += 1;
                        }
                        0b10 => {
                            nm += 1;
                            alt += 1;
                        }
                        0b11 => {
                            nm += 1;
                            alt += 2;
                        }
                        _ => {}
                    }
                }
                (nm, alt)
            };
            if non_missing > 0 {
                let dosage_sum = if flip {
                    2usize.saturating_mul(non_missing).saturating_sub(alt_sum)
                } else {
                    alt_sum
                };
                p = (dosage_sum as f32) / (2.0_f32 * non_missing as f32);
            }
        }

        let p = p.clamp(0.0_f32, 1.0_f32);
        let mean = 2.0_f32 * p;
        let var = (2.0_f32 * p * (1.0_f32 - p)).max(0.0_f32);
        *mean_slot = mean;
        if var > std_eps32 {
            let inv_sd = 1.0_f32 / var.sqrt();
            *inv_sd_slot = inv_sd;
            if let Some(diag) = diag_slot.as_deref_mut() {
                for (k, &sid) in sample_idx.iter().enumerate() {
                    let code = (row[sid >> 2] >> ((sid & 3) * 2)) & 0b11;
                    let mut gv = match code {
                        0b00 => 0.0_f32,
                        0b10 => 1.0_f32,
                        0b11 => 2.0_f32,
                        _ => mean,
                    };
                    if flip && code != 0b01 {
                        gv = 2.0_f32 - gv;
                    }
                    let z = (gv - mean) * inv_sd;
                    diag[k] += z * z;
                }
            }
            Ok(1usize)
        } else {
            *inv_sd_slot = 0.0_f32;
            Ok(0usize)
        }
    };
    if let Some(cb) = progress_callback.as_deref_mut() {
        cb(0, m.max(1))?;
    }
    let chunk_rows = if progress_callback.is_some() || compute_sample_diag {
        progress_every_rows.max(1).min(m.max(1))
    } else {
        m.max(1)
    };
    let mut m_effective = 0usize;
    for st in (0..m).step_by(chunk_rows) {
        let ed = (st + chunk_rows).min(m);
        let mean_chunk = &mut row_mean[st..ed];
        let inv_chunk = &mut row_inv_sd[st..ed];
        if let Some(tp) = pool {
            if compute_sample_diag {
                let (eff_chunk, diag_chunk) = tp.install(|| {
                    mean_chunk
                        .par_iter_mut()
                        .zip(inv_chunk.par_iter_mut())
                        .enumerate()
                        .try_fold(
                            || (0usize, vec![0.0_f32; n_out]),
                            |(mut acc, mut diag), (off, (mean_slot, inv_sd_slot))| {
                                let j = st + off;
                                acc += compute_row(
                                    j,
                                    mean_slot,
                                    inv_sd_slot,
                                    Some(diag.as_mut_slice()),
                                )?;
                                Ok::<(usize, Vec<f32>), String>((acc, diag))
                            },
                        )
                        .try_reduce(
                            || (0usize, vec![0.0_f32; n_out]),
                            |(acc_a, mut diag_a), (acc_b, diag_b)| {
                                for (dst, src) in diag_a.iter_mut().zip(diag_b.into_iter()) {
                                    *dst += src;
                                }
                                Ok::<(usize, Vec<f32>), String>((acc_a + acc_b, diag_a))
                            },
                        )
                })?;
                m_effective += eff_chunk;
                if let Some(diag_all) = sample_diag_sum.as_mut() {
                    for (dst, src) in diag_all.iter_mut().zip(diag_chunk.into_iter()) {
                        *dst += src;
                    }
                }
            } else {
                let eff_chunk = tp.install(|| {
                    mean_chunk
                        .par_iter_mut()
                        .zip(inv_chunk.par_iter_mut())
                        .enumerate()
                        .map(|(off, (mean_slot, inv_sd_slot))| {
                            compute_row(st + off, mean_slot, inv_sd_slot, None)
                        })
                        .try_reduce(|| 0usize, |acc, v| Ok::<usize, String>(acc + v))
                })?;
                m_effective += eff_chunk;
            }
        } else if compute_sample_diag {
            let diag_all = sample_diag_sum.as_mut().ok_or_else(|| {
                "build_row_standardization_stats: missing diag accumulator".to_string()
            })?;
            for off in 0..(ed - st) {
                m_effective += compute_row(
                    st + off,
                    &mut mean_chunk[off],
                    &mut inv_chunk[off],
                    Some(diag_all.as_mut_slice()),
                )?;
            }
        } else {
            for off in 0..(ed - st) {
                m_effective +=
                    compute_row(st + off, &mut mean_chunk[off], &mut inv_chunk[off], None)?;
            }
        }
        if let Some(cb) = progress_callback.as_deref_mut() {
            cb(ed, m.max(1))?;
        }
    }
    Ok(RowStdStats {
        row_mean,
        row_inv_sd,
        m_effective,
        sample_diag_sum,
    })
}

pub fn build_row_standardization_stats(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    sample_idx: &[usize],
    packed_row_indices: Option<&[usize]>,
    std_eps32: f32,
    use_train_maf: bool,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<RowStdStats, String> {
    build_row_standardization_stats_with_options(
        packed_flat,
        bytes_per_snp,
        row_flip,
        row_maf,
        sample_idx,
        packed_row_indices,
        std_eps32,
        use_train_maf,
        false,
        pool,
        None::<&mut fn(usize, usize) -> Result<(), String>>,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_row_standardization_stats_from_source(
    source: &mut HeGrmSource<'_>,
    row_flip: &[bool],
    row_maf: &[f32],
    sample_idx: &[usize],
    row_source_indices: Option<&[usize]>,
    block_rows: usize,
    std_eps32: f32,
    use_train_maf: bool,
    compute_sample_diag: bool,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<RowStdStats, String> {
    let m = row_flip.len();
    if row_maf.len() != m {
        return Err(
            "build_row_standardization_stats_from_source: row metadata length mismatch".to_string(),
        );
    }
    if let Some(row_idx) = row_source_indices {
        if row_idx.len() != m {
            return Err(
                "build_row_standardization_stats_from_source: row source index length mismatch"
                    .to_string(),
            );
        }
        if row_idx.iter().any(|&idx| idx >= source.total_rows()) {
            return Err(
                "build_row_standardization_stats_from_source: row source index out of bounds"
                    .to_string(),
            );
        }
    } else if source.total_rows() < m {
        return Err(
            "build_row_standardization_stats_from_source: source has fewer rows than row metadata"
                .to_string(),
        );
    } else if matches!(source, HeGrmSource::Resident { .. }) && source.total_rows() != m {
        return Err(
            "build_row_standardization_stats_from_source: resident packed row count mismatch"
                .to_string(),
        );
    }

    let row_step = block_rows.max(1).min(m.max(1));
    let bytes_per_snp = source.bytes_per_snp();
    let mut row_mean = vec![0.0_f32; m];
    let mut row_inv_sd = vec![0.0_f32; m];
    let mut sample_diag_sum = if compute_sample_diag {
        Some(vec![0.0_f32; sample_idx.len()])
    } else {
        None
    };
    let mut m_effective = 0usize;
    let mut rel_indices = Vec::<usize>::with_capacity(row_step);
    let mut source_rows_tmp = Vec::<usize>::with_capacity(row_step);

    for st in (0..m).step_by(row_step) {
        let ed = (st + row_step).min(m);
        let cur_rows = ed - st;
        let chunk = match source {
            HeGrmSource::Resident { packed_flat, .. } => {
                let (packed_chunk, row_idx_chunk) = if let Some(idx) = row_source_indices {
                    (*packed_flat, Some(&idx[st..ed]))
                } else {
                    (&packed_flat[st * bytes_per_snp..ed * bytes_per_snp], None)
                };
                build_row_standardization_stats_with_options(
                    packed_chunk,
                    bytes_per_snp,
                    &row_flip[st..ed],
                    &row_maf[st..ed],
                    sample_idx,
                    row_idx_chunk,
                    std_eps32,
                    use_train_maf,
                    compute_sample_diag,
                    pool,
                    None::<&mut fn(usize, usize) -> Result<(), String>>,
                    0,
                )?
            }
            HeGrmSource::Windowed { matrix, .. } => {
                let source_rows = if let Some(idx) = row_source_indices {
                    &idx[st..ed]
                } else {
                    source_rows_tmp.clear();
                    source_rows_tmp.extend(st..ed);
                    source_rows_tmp.as_slice()
                };
                let packed_slice = matrix.prepare_source_rows(source_rows, &mut rel_indices)?;
                build_row_standardization_stats_with_options(
                    packed_slice,
                    bytes_per_snp,
                    &row_flip[st..ed],
                    &row_maf[st..ed],
                    sample_idx,
                    Some(rel_indices.as_slice()),
                    std_eps32,
                    use_train_maf,
                    compute_sample_diag,
                    pool,
                    None::<&mut fn(usize, usize) -> Result<(), String>>,
                    0,
                )?
            }
        };
        row_mean[st..ed].copy_from_slice(chunk.row_mean.as_slice());
        row_inv_sd[st..ed].copy_from_slice(chunk.row_inv_sd.as_slice());
        m_effective += chunk.m_effective;
        if let (Some(dst), Some(src)) = (sample_diag_sum.as_mut(), chunk.sample_diag_sum.as_ref()) {
            for (dst_v, src_v) in dst.iter_mut().zip(src.iter()) {
                *dst_v += *src_v;
            }
        }
        if cur_rows == 0 {
            break;
        }
    }

    Ok(RowStdStats {
        row_mean,
        row_inv_sd,
        m_effective,
        sample_diag_sum,
    })
}

#[inline]
fn he_residual_sq_2x2(a00: f64, a01: f64, a11: f64, b0: f64, b1: f64, x0: f64, x1: f64) -> f64 {
    let r0 = a00.mul_add(x0, a01 * x1) - b0;
    let r1 = a01.mul_add(x0, a11 * x1) - b1;
    r0 * r0 + r1 * r1
}

#[inline]
fn he_project_nnls_2x2(
    a00: f64,
    a01: f64,
    a11: f64,
    b0: f64,
    b1: f64,
    x0_unconstrained: f64,
    x1_unconstrained: f64,
) -> (f64, f64, bool, u8) {
    let mut best = (0.0_f64, 0.0_f64, f64::INFINITY, HE_BOUNDARY_ORIGIN);
    let mut consider = |x0: f64, x1: f64, status: u8| {
        if !x0.is_finite() || !x1.is_finite() {
            return;
        }
        if x0 < 0.0_f64 || x1 < 0.0_f64 {
            return;
        }
        let obj = he_residual_sq_2x2(a00, a01, a11, b0, b1, x0, x1);
        if obj.is_finite() && obj < best.2 {
            best = (x0, x1, obj, status);
        }
    };

    // Candidate A: unconstrained HE solution (if already feasible).
    consider(x0_unconstrained, x1_unconstrained, HE_BOUNDARY_INTERIOR);

    // Candidate B: sigma_g2 = 0 boundary, solve least-squares for sigma_e2 >= 0.
    let col1_norm2 = a01 * a01 + a11 * a11;
    if col1_norm2.is_finite() && col1_norm2 > 0.0_f64 {
        let x1 = ((a01 * b0 + a11 * b1) / col1_norm2).max(0.0_f64);
        consider(0.0_f64, x1, HE_BOUNDARY_SIGMA_G_ZERO);
    }

    // Candidate C: sigma_e2 = 0 boundary, solve least-squares for sigma_g2 >= 0.
    let col0_norm2 = a00 * a00 + a01 * a01;
    if col0_norm2.is_finite() && col0_norm2 > 0.0_f64 {
        let x0 = ((a00 * b0 + a01 * b1) / col0_norm2).max(0.0_f64);
        consider(x0, 0.0_f64, HE_BOUNDARY_SIGMA_E_ZERO);
    }

    // Candidate D: origin.
    consider(0.0_f64, 0.0_f64, HE_BOUNDARY_ORIGIN);

    if best.2.is_finite() {
        let scale = x0_unconstrained
            .abs()
            .max(x1_unconstrained.abs())
            .max(1.0_f64);
        let proj_tol = 1e-10_f64 * scale;
        let projected = best.3 != HE_BOUNDARY_INTERIOR
            || (best.0 - x0_unconstrained).abs() > proj_tol
            || (best.1 - x1_unconstrained).abs() > proj_tol;
        (best.0, best.1, projected, best.3)
    } else {
        (0.0_f64, 0.0_f64, true, HE_BOUNDARY_ORIGIN)
    }
}

#[inline]
fn he_solve_2x2(a00: f64, a01: f64, a11: f64, b0: f64, b1: f64) -> Result<(f64, f64), String> {
    if !a00.is_finite()
        || !a01.is_finite()
        || !a11.is_finite()
        || !b0.is_finite()
        || !b1.is_finite()
    {
        return Err("HE 2x2 solve received non-finite inputs".to_string());
    }
    let det = a00.mul_add(a11, -(a01 * a01));
    let det_scale = (a00.abs() + a11.abs() + 2.0_f64 * a01.abs()).max(1.0_f64);
    let det_floor = det_scale * det_scale * f64::EPSILON;
    if !det.is_finite() || det.abs() <= det_floor {
        return Err(format!(
            "HE 2x2 solve is singular/ill-conditioned: det={det}, floor={det_floor}"
        ));
    }
    let x0 = (b0.mul_add(a11, -(b1 * a01))) / det;
    let x1 = (a00.mul_add(b1, -(a01 * b0))) / det;
    if !x0.is_finite() || !x1.is_finite() {
        return Err("HE 2x2 solve produced non-finite outputs".to_string());
    }
    Ok((x0, x1))
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Keep the four scalar accumulation lanes and their final reduction order.
/// Separate multiply/add instructions avoid changing rounding through FMA.
#[cfg(target_arch = "aarch64")]
#[inline]
fn dot_sum_intercept_f32_neon(row: &[f32], score: &[f32]) -> (f32, f32) {
    use std::arch::aarch64::*;
    debug_assert_eq!(row.len(), score.len());
    // AArch64 guarantees NEON. Each load stays within the complete four-value
    // prefix; the tail is accumulated into its original scalar lane.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mut dots = zero;
        let mut sums = zero;
        let mut c = 0;
        while c + 4 <= row.len() {
            let g = vld1q_f32(row.as_ptr().add(c));
            let y = vld1q_f32(score.as_ptr().add(c));
            // Preserve the scalar zero-skip behavior even for non-finite RHS.
            let product = vbslq_f32(vceqq_f32(g, zero), zero, vmulq_f32(g, y));
            dots = vaddq_f32(dots, product);
            sums = vaddq_f32(sums, g);
            c += 4;
        }
        let mut dot_lanes = [0.0_f32; 4];
        let mut sum_lanes = [0.0_f32; 4];
        vst1q_f32(dot_lanes.as_mut_ptr(), dots);
        vst1q_f32(sum_lanes.as_mut_ptr(), sums);
        while c < row.len() {
            let g = row[c];
            if g != 0.0 {
                dot_lanes[c & 3] += g * score[c];
                sum_lanes[c & 3] += g;
            }
            c += 1;
        }
        (
            (dot_lanes[0] + dot_lanes[1]) + (dot_lanes[2] + dot_lanes[3]),
            (sum_lanes[0] + sum_lanes[1]) + (sum_lanes[2] + sum_lanes[3]),
        )
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn dot_sum_intercept_f32_row(row: &[f32], score: &[f32]) -> (f32, f32) {
    debug_assert_eq!(row.len(), score.len());
    #[cfg(target_arch = "aarch64")]
    {
        dot_sum_intercept_f32_neon(row, score)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut dot_lanes = [0.0_f32; 4];
        let mut sum_lanes = [0.0_f32; 4];
        for (idx, (&g, &y)) in row.iter().zip(score.iter()).enumerate() {
            if g != 0.0 {
                dot_lanes[idx & 3] += g * y;
                sum_lanes[idx & 3] += g;
            }
        }
        (
            (dot_lanes[0] + dot_lanes[1]) + (dot_lanes[2] + dot_lanes[3]),
            (sum_lanes[0] + sum_lanes[1]) + (sum_lanes[2] + sum_lanes[3]),
        )
    }
}

/// Compute g' score, g' 1, and g' g in one pass for intercept-only scans.
/// The reduction order matches the existing paired dot/sum and sum-of-squares
/// kernels so callers can fuse memory reads without changing marker results.
#[inline]
pub(crate) fn dot_sum_sumsq_intercept_f32_row(row: &[f32], score: &[f32]) -> (f32, f32, f64) {
    debug_assert_eq!(row.len(), score.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let mut dots = zero;
            let mut sums = zero;
            let mut sumsq_low = vdupq_n_f64(0.0);
            let mut sumsq_high = vdupq_n_f64(0.0);
            let mut c = 0usize;
            while c + 4 <= row.len() {
                let g = vld1q_f32(row.as_ptr().add(c));
                let y = vld1q_f32(score.as_ptr().add(c));
                let product = vbslq_f32(vceqq_f32(g, zero), zero, vmulq_f32(g, y));
                dots = vaddq_f32(dots, product);
                sums = vaddq_f32(sums, g);

                let low = vcvt_f64_f32(vget_low_f32(g));
                let high = vcvt_f64_f32(vget_high_f32(g));
                sumsq_low = vaddq_f64(sumsq_low, vmulq_f64(low, low));
                sumsq_high = vaddq_f64(sumsq_high, vmulq_f64(high, high));
                c += 4;
            }

            let mut dot_lanes = [0.0_f32; 4];
            let mut sum_lanes = [0.0_f32; 4];
            vst1q_f32(dot_lanes.as_mut_ptr(), dots);
            vst1q_f32(sum_lanes.as_mut_ptr(), sums);
            let mut sumsq_lanes = [0.0_f64; 2];
            vst1q_f64(sumsq_lanes.as_mut_ptr(), vaddq_f64(sumsq_low, sumsq_high));
            let mut sumsq = sumsq_lanes[0] + sumsq_lanes[1];
            while c < row.len() {
                let g = row[c];
                if g != 0.0 {
                    dot_lanes[c & 3] += g * score[c];
                    sum_lanes[c & 3] += g;
                }
                let g64 = g as f64;
                sumsq += g64 * g64;
                c += 1;
            }

            (
                (dot_lanes[0] + dot_lanes[1]) + (dot_lanes[2] + dot_lanes[3]),
                (sum_lanes[0] + sum_lanes[1]) + (sum_lanes[2] + sum_lanes[3]),
                sumsq,
            )
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut dot_lanes = [0.0_f32; 4];
        let mut sum_lanes = [0.0_f32; 4];
        let mut sumsq = 0.0_f64;
        for (idx, (&g, &y)) in row.iter().zip(score.iter()).enumerate() {
            if g != 0.0 {
                dot_lanes[idx & 3] += g * y;
                sum_lanes[idx & 3] += g;
            }
            let g64 = g as f64;
            sumsq += g64 * g64;
        }
        (
            (dot_lanes[0] + dot_lanes[1]) + (dot_lanes[2] + dot_lanes[3]),
            (sum_lanes[0] + sum_lanes[1]) + (sum_lanes[2] + sum_lanes[3]),
            sumsq,
        )
    }
}

#[inline]
fn row_major_block_mul_intercept_rhs_f32(
    block: &[f32],
    rows: usize,
    cols: usize,
    score_rhs: &[f32],
    score_stride: usize,
    out: &mut [f32], // row-major (rows, [g'Py, g'1])
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(out.len(), rows.saturating_mul(2));
    debug_assert!(score_stride > 0);
    debug_assert!(cols == 0 || score_rhs.len() >= (cols - 1) * score_stride + 1);
    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(0.0_f32);
        return;
    }

    let row_block = SMALL_RHS_PAR_ROW_BLOCK.max(1);
    let mut run = || {
        out.par_chunks_mut(2 * row_block)
            .enumerate()
            .for_each(|(chunk_id, out_chunk)| {
                out_chunk.fill(0.0_f32);
                let row_start = chunk_id * row_block;
                let rows_here = out_chunk.len() / 2;
                for local_r in 0..rows_here {
                    let r = row_start + local_r;
                    let row = &block[r * cols..(r + 1) * cols];
                    #[cfg(target_arch = "aarch64")]
                    if score_stride == 1 {
                        let (dot, sum) = dot_sum_intercept_f32_neon(row, &score_rhs[..cols]);
                        out_chunk[local_r * 2] = dot;
                        out_chunk[local_r * 2 + 1] = sum;
                        continue;
                    }
                    let mut score0 = 0.0_f32;
                    let mut score1 = 0.0_f32;
                    let mut score2 = 0.0_f32;
                    let mut score3 = 0.0_f32;
                    let mut sum0 = 0.0_f32;
                    let mut sum1 = 0.0_f32;
                    let mut sum2 = 0.0_f32;
                    let mut sum3 = 0.0_f32;
                    let mut c = 0usize;
                    while c + 4 <= cols {
                        let a0 = row[c];
                        if a0 != 0.0_f32 {
                            score0 += a0 * score_rhs[c * score_stride];
                            sum0 += a0;
                        }
                        let a1 = row[c + 1];
                        if a1 != 0.0_f32 {
                            score1 += a1 * score_rhs[(c + 1) * score_stride];
                            sum1 += a1;
                        }
                        let a2 = row[c + 2];
                        if a2 != 0.0_f32 {
                            score2 += a2 * score_rhs[(c + 2) * score_stride];
                            sum2 += a2;
                        }
                        let a3 = row[c + 3];
                        if a3 != 0.0_f32 {
                            score3 += a3 * score_rhs[(c + 3) * score_stride];
                            sum3 += a3;
                        }
                        c += 4;
                    }
                    while c < cols {
                        let a = row[c];
                        if a != 0.0_f32 {
                            let score = a * score_rhs[c * score_stride];
                            match c & 3 {
                                0 => {
                                    score0 += score;
                                    sum0 += a;
                                }
                                1 => {
                                    score1 += score;
                                    sum1 += a;
                                }
                                2 => {
                                    score2 += score;
                                    sum2 += a;
                                }
                                _ => {
                                    score3 += score;
                                    sum3 += a;
                                }
                            }
                        }
                        c += 1;
                    }
                    let out_row = &mut out_chunk[local_r * 2..local_r * 2 + 2];
                    out_row[0] = (score0 + score1) + (score2 + score3);
                    out_row[1] = (sum0 + sum1) + (sum2 + sum3);
                }
            });
    };
    if let Some(tp) = pool {
        tp.install(run);
    } else {
        run();
    }
}

#[inline]
pub(crate) fn row_major_block_mul_vec_intercept_f32(
    block: &[f32],
    rows: usize,
    cols: usize,
    score: &[f32],
    out: &mut [f32], // row-major (rows, [g'Py, g'1])
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(score.len(), cols);
    row_major_block_mul_intercept_rhs_f32(block, rows, cols, score, 1, out, pool);
}

#[inline]
pub(crate) fn row_major_block_mul_mat_f32_small_rhs(
    block: &[f32],
    rows: usize,
    cols: usize,
    rhs: &[f32], // row-major (cols, n_rhs)
    n_rhs: usize,
    out: &mut [f32], // row-major (rows, n_rhs)
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(rhs.len(), cols.saturating_mul(n_rhs));
    debug_assert_eq!(out.len(), rows.saturating_mul(n_rhs));
    if n_rhs == 0 {
        return;
    }
    if n_rhs == 2 && rhs.chunks_exact(2).all(|rhs_row| rhs_row[1] == 1.0_f32) {
        row_major_block_mul_intercept_rhs_f32(block, rows, cols, rhs, 2, out, pool);
        return;
    }
    let row_block = SMALL_RHS_PAR_ROW_BLOCK.max(1);
    let mut run = || {
        out.par_chunks_mut(n_rhs * row_block)
            .enumerate()
            .for_each(|(chunk_id, out_chunk)| {
                out_chunk.fill(0.0_f32);
                let row_start = chunk_id * row_block;
                let rows_here = out_chunk.len() / n_rhs;
                for local_r in 0..rows_here {
                    let r = row_start + local_r;
                    let out_row = &mut out_chunk[local_r * n_rhs..(local_r + 1) * n_rhs];
                    let row = &block[r * cols..(r + 1) * cols];
                    for c in 0..cols {
                        let a = row[c];
                        if a == 0.0_f32 {
                            continue;
                        }
                        let rhs_row = &rhs[c * n_rhs..(c + 1) * n_rhs];
                        accum_scaled_rhs_f32(out_row, rhs_row, a);
                    }
                }
            });
    };
    if let Some(tp) = pool {
        tp.install(run);
    } else {
        run();
    }
}

#[inline]
pub(crate) fn row_major_block_mul_mat_f32(
    block: &[f32],
    rows: usize,
    cols: usize,
    rhs: &[f32], // row-major (cols, n_rhs)
    n_rhs: usize,
    out: &mut [f32], // row-major (rows, n_rhs)
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(rhs.len(), cols.saturating_mul(n_rhs));
    debug_assert_eq!(out.len(), rows.saturating_mul(n_rhs));
    if n_rhs == 0 {
        return;
    }
    if prefer_parallel_small_rhs(rows, cols, n_rhs, pool) {
        row_major_block_mul_mat_f32_small_rhs(block, rows, cols, rhs, n_rhs, out, pool);
        return;
    }

    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    unsafe {
        // Use the natural row-major layout directly so the BLAS backend sees
        // the same memory order we already decode into.
        cblas_sgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            rows as CblasInt,
            n_rhs as CblasInt,
            cols as CblasInt,
            1.0,
            block.as_ptr(),
            cols as CblasInt,
            rhs.as_ptr(),
            n_rhs as CblasInt,
            0.0,
            out.as_mut_ptr(),
            n_rhs as CblasInt,
        );
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let row_block = SMALL_RHS_PAR_ROW_BLOCK.max(1);
        out.par_chunks_mut(n_rhs * row_block)
            .enumerate()
            .for_each(|(chunk_id, out_chunk)| {
                out_chunk.fill(0.0_f32);
                let row_start = chunk_id * row_block;
                let rows_here = out_chunk.len() / n_rhs;
                for local_r in 0..rows_here {
                    let r = row_start + local_r;
                    let out_row = &mut out_chunk[local_r * n_rhs..(local_r + 1) * n_rhs];
                    let row = &block[r * cols..(r + 1) * cols];
                    for c in 0..cols {
                        let a = row[c];
                        if a == 0.0_f32 {
                            continue;
                        }
                        let rhs_row = &rhs[c * n_rhs..(c + 1) * n_rhs];
                        accum_scaled_rhs_f32(out_row, rhs_row, a);
                    }
                }
            });
    }
}

#[inline]
pub(crate) fn row_major_block_t_mul_mat_accum_f32(
    block: &[f32],
    rows: usize,
    cols: usize,
    rhs: &[f32], // row-major (rows, n_rhs)
    n_rhs: usize,
    out: &mut [f32], // row-major (cols, n_rhs)
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(rhs.len(), rows.saturating_mul(n_rhs));
    debug_assert_eq!(out.len(), cols.saturating_mul(n_rhs));
    if n_rhs == 0 {
        return;
    }
    if prefer_parallel_small_rhs(rows, cols, n_rhs, pool) {
        #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
        {
            let col_block = SMALL_RHS_PAR_COL_BLOCK.max(1);
            let mut run = || {
                out.par_chunks_mut(n_rhs * col_block).enumerate().for_each(
                    |(chunk_id, out_chunk)| {
                        let col_start = chunk_id * col_block;
                        let cols_here = out_chunk.len() / n_rhs;
                        if cols_here == 0 {
                            return;
                        }
                        unsafe {
                            cblas_sgemm_dispatch(
                                CBLAS_ROW_MAJOR,
                                CBLAS_TRANS,
                                CBLAS_NO_TRANS,
                                cols_here as CblasInt,
                                n_rhs as CblasInt,
                                rows as CblasInt,
                                1.0,
                                block.as_ptr().add(col_start),
                                cols as CblasInt,
                                rhs.as_ptr(),
                                n_rhs as CblasInt,
                                1.0,
                                out_chunk.as_mut_ptr(),
                                n_rhs as CblasInt,
                            );
                        }
                    },
                );
            };
            if let Some(tp) = pool {
                tp.install(run);
            } else {
                run();
            }
            return;
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            let col_block = SMALL_RHS_PAR_COL_BLOCK.max(1);
            let mut run = || {
                out.par_chunks_mut(n_rhs * col_block).enumerate().for_each(
                    |(chunk_id, out_chunk)| {
                        let col_start = chunk_id * col_block;
                        let cols_here = out_chunk.len() / n_rhs;
                        for r in 0..rows {
                            let rhs_row = &rhs[r * n_rhs..(r + 1) * n_rhs];
                            let row =
                                &block[r * cols + col_start..r * cols + col_start + cols_here];
                            for local_c in 0..cols_here {
                                let a = row[local_c];
                                if a == 0.0_f32 {
                                    continue;
                                }
                                let out_row =
                                    &mut out_chunk[local_c * n_rhs..(local_c + 1) * n_rhs];
                                accum_scaled_rhs_f32(out_row, rhs_row, a);
                            }
                        }
                    },
                );
            };
            if let Some(tp) = pool {
                tp.install(run);
            } else {
                run();
            }
            return;
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    unsafe {
        // Use the natural row-major layout directly for C += A^T * B.
        cblas_sgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            cols as CblasInt,
            n_rhs as CblasInt,
            rows as CblasInt,
            1.0,
            block.as_ptr(),
            cols as CblasInt,
            rhs.as_ptr(),
            n_rhs as CblasInt,
            1.0,
            out.as_mut_ptr(),
            n_rhs as CblasInt,
        );
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let col_block = SMALL_RHS_PAR_COL_BLOCK.max(1);
        out.par_chunks_mut(n_rhs * col_block)
            .enumerate()
            .for_each(|(chunk_id, out_chunk)| {
                let col_start = chunk_id * col_block;
                let cols_here = out_chunk.len() / n_rhs;
                for r in 0..rows {
                    let rhs_row = &rhs[r * n_rhs..(r + 1) * n_rhs];
                    let row = &block[r * cols + col_start..r * cols + col_start + cols_here];
                    for local_c in 0..cols_here {
                        let a = row[local_c];
                        if a == 0.0_f32 {
                            continue;
                        }
                        let out_row = &mut out_chunk[local_c * n_rhs..(local_c + 1) * n_rhs];
                        accum_scaled_rhs_f32(out_row, rhs_row, a);
                    }
                }
            });
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn decode_standardized_block_f32(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&[usize]>,
    row_start: usize,
    out: &mut [f32],
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<(), String> {
    decode_standardized_packed_block_rows_f32(
        packed_flat,
        bytes_per_snp,
        n_samples,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_idx,
        full_sample_fast,
        packed_row_indices,
        row_start,
        out,
        code4_lut,
        pool,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_grm_to_mat_f32_with_workspace_from_source(
    source: &mut HeGrmSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    row_source_indices: Option<&[usize]>,
    block_rows: usize,
    rhs: &[f32], // row-major (n_out, n_rhs)
    n_rhs: usize,
    m_scale: f32,
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
    workspace: &mut GrmApplyWorkspace,
    timing: Option<&mut HeApplyTiming>,
    mut trace_sum_squares: Option<&mut f64>,
    out: &mut [f32], // row-major (n_out, n_rhs)
) -> Result<(), String> {
    let m = row_flip.len();
    let n_out = sample_idx.len();
    if row_mean.len() != m || row_inv_sd.len() != m {
        return Err(
            "apply_grm_to_mat_f32_with_workspace_from_source row stats length mismatch".to_string(),
        );
    }
    if let Some(row_idx) = row_source_indices {
        if row_idx.len() != m {
            return Err(
                "apply_grm_to_mat_f32_with_workspace_from_source row source index length mismatch"
                    .to_string(),
            );
        }
        if row_idx.iter().any(|&idx| idx >= source.total_rows()) {
            return Err(
                "apply_grm_to_mat_f32_with_workspace_from_source row source index out of bounds"
                    .to_string(),
            );
        }
    } else if source.total_rows() < m {
        return Err(
            "apply_grm_to_mat_f32_with_workspace_from_source source row count mismatch".to_string(),
        );
    } else if matches!(source, HeGrmSource::Resident { .. }) && source.total_rows() != m {
        return Err(
            "apply_grm_to_mat_f32_with_workspace_from_source resident packed row count mismatch"
                .to_string(),
        );
    }
    if rhs.len() != n_out.saturating_mul(n_rhs) {
        return Err(format!(
            "apply_grm_to_mat_f32_with_workspace RHS length mismatch: got {}, expected {}",
            rhs.len(),
            n_out.saturating_mul(n_rhs)
        ));
    }
    if out.len() != n_out.saturating_mul(n_rhs) {
        return Err(format!(
            "apply_grm_to_mat_f32_with_workspace out length mismatch: got {}, expected {}",
            out.len(),
            n_out.saturating_mul(n_rhs)
        ));
    }
    out.fill(0.0_f32);
    if n_rhs == 0 {
        return Ok(());
    }
    if m == 0 || n_out == 0 {
        return Ok(());
    }
    let row_step = block_rows.max(1).min(m.max(1));
    let bytes_per_snp = source.bytes_per_snp();
    workspace.ensure(row_step, n_out, n_rhs);
    let mut decode_acc = 0.0_f64;
    let mut xmul_acc = 0.0_f64;
    let mut xtmul_acc = 0.0_f64;
    let mut rel_indices = Vec::<usize>::with_capacity(row_step);
    let mut source_rows_tmp = Vec::<usize>::with_capacity(row_step);

    for st in (0..m).step_by(row_step) {
        let ed = (st + row_step).min(m);
        let cur_rows = ed - st;
        let blk_slice = &mut workspace.block[..cur_rows * n_out];
        let t_decode = Instant::now();
        match source {
            HeGrmSource::Resident { packed_flat, .. } => {
                let (packed_chunk, row_idx_chunk) = if let Some(idx) = row_source_indices {
                    (*packed_flat, Some(&idx[st..ed]))
                } else {
                    (&packed_flat[st * bytes_per_snp..ed * bytes_per_snp], None)
                };
                decode_standardized_packed_block_rows_f32(
                    packed_chunk,
                    bytes_per_snp,
                    n_samples,
                    &row_flip[st..ed],
                    &row_mean[st..ed],
                    &row_inv_sd[st..ed],
                    sample_idx,
                    full_sample_fast,
                    row_idx_chunk,
                    0,
                    blk_slice,
                    code4_lut,
                    pool,
                )?
            }
            HeGrmSource::Windowed { matrix, .. } => {
                let source_rows = if let Some(idx) = row_source_indices {
                    &idx[st..ed]
                } else {
                    source_rows_tmp.clear();
                    source_rows_tmp.extend(st..ed);
                    source_rows_tmp.as_slice()
                };
                let packed_slice = matrix.prepare_source_rows(source_rows, &mut rel_indices)?;
                decode_standardized_packed_block_rows_f32(
                    packed_slice,
                    bytes_per_snp,
                    n_samples,
                    &row_flip[st..ed],
                    &row_mean[st..ed],
                    &row_inv_sd[st..ed],
                    sample_idx,
                    full_sample_fast,
                    Some(rel_indices.as_slice()),
                    0,
                    blk_slice,
                    code4_lut,
                    pool,
                )?;
            }
        }
        decode_acc += t_decode.elapsed().as_secs_f64();
        if let Some(trace_sum) = trace_sum_squares.as_mut() {
            **trace_sum += blk_slice
                .iter()
                .map(|&value| (value as f64) * (value as f64))
                .sum::<f64>();
        }
        let tmp_slice = &mut workspace.tmp[..cur_rows * n_rhs];
        let t_xmul = Instant::now();
        row_major_block_mul_mat_f32(blk_slice, cur_rows, n_out, rhs, n_rhs, tmp_slice, pool);
        xmul_acc += t_xmul.elapsed().as_secs_f64();
        let t_xtmul = Instant::now();
        row_major_block_t_mul_mat_accum_f32(
            blk_slice, cur_rows, n_out, tmp_slice, n_rhs, out, pool,
        );
        xtmul_acc += t_xtmul.elapsed().as_secs_f64();
    }
    let inv_m = 1.0_f32 / m_scale.max(1.0_f32);
    out.iter_mut().for_each(|v| *v *= inv_m);
    if let Some(t) = timing {
        t.decode_secs += decode_acc;
        t.xmul_secs += xmul_acc;
        t.xtmul_secs += xtmul_acc;
    }
    Ok(())
}

#[inline]
fn he_fused_2bit_enabled() -> bool {
    !matches!(
        std::env::var("JX_GS_HE_FUSED_2BIT")
            .unwrap_or_else(|_| "1".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

#[inline]
fn he_row_2bit_value_lut(flip: bool, mean_g: f32, inv_sd: f32) -> [f32; 4] {
    if flip {
        [
            (2.0_f32 - mean_g) * inv_sd,
            0.0_f32,
            (1.0_f32 - mean_g) * inv_sd,
            (0.0_f32 - mean_g) * inv_sd,
        ]
    } else {
        [
            (0.0_f32 - mean_g) * inv_sd,
            0.0_f32,
            (1.0_f32 - mean_g) * inv_sd,
            (2.0_f32 - mean_g) * inv_sd,
        ]
    }
}

#[inline(always)]
fn he_add_slice_f32(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

const HE_FUSED_2BIT_TARGET_CHUNK_BYTES: usize = 32 * 1024 * 1024;

#[inline]
fn he_fused_2bit_packed_row_step(base_block_rows: usize, bytes_per_snp: usize, m: usize) -> usize {
    let base = base_block_rows.clamp(1, 512).min(m.max(1));
    let total_bytes = m.saturating_mul(bytes_per_snp.max(1));
    if total_bytes <= HE_FUSED_2BIT_TARGET_CHUNK_BYTES.saturating_mul(2) {
        return base;
    }
    let target_rows = (HE_FUSED_2BIT_TARGET_CHUNK_BYTES / bytes_per_snp.max(1)).clamp(1, 4096);
    base.max(target_rows).min(m.max(1)).max(1)
}

#[inline]
fn he_fused_2bit_bounded_chunk_end(
    st: usize,
    m: usize,
    row_step: usize,
    bytes_per_snp: usize,
    row_source_indices: Option<&[usize]>,
) -> usize {
    let ed = st.saturating_add(row_step.max(1)).min(m);
    if let Some(indices) = row_source_indices {
        let cur_rows = ed.saturating_sub(st);
        if cur_rows > 1 {
            let src_start = indices[st];
            let src_end = indices[ed - 1].saturating_add(1);
            if src_end > src_start {
                let span = src_end - src_start;
                let max_span_bytes = HE_FUSED_2BIT_TARGET_CHUNK_BYTES.saturating_mul(2);
                let max_span_rows = (max_span_bytes / bytes_per_snp.max(1)).max(row_step.max(1));
                if span <= cur_rows.saturating_mul(8) && span > max_span_rows {
                    let limit = src_start.saturating_add(max_span_rows);
                    let keep = indices[st..ed].partition_point(|&r| r < limit).max(1);
                    return st + keep;
                }
            }
        }
    }
    ed
}

struct HePackedChunkBuffer {
    row_start: usize,
    row_end: usize,
    io_secs: f64,
    packed: Vec<u8>,
    rel_indices: Vec<usize>,
    has_rel_indices: bool,
}

/// Two-phase 2-bit fused GRM matmul `out = (1 / m_scale) * W^T (W R)` with
/// majority-allele skipping (`0x00` for unflipped rows, `0xFF` for flipped
/// rows). Eliminates `f32` decoded block allocation and per-thread `out`
/// duplication by parallelizing Phase 1 over SNPs and Phase 2 over disjoint
/// sample-byte slices.
#[allow(clippy::too_many_arguments)]
fn apply_grm_to_mat_f32_fused_2bit_from_source(
    source: &mut HeGrmSource<'_>,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    row_source_indices: Option<&[usize]>,
    block_rows: usize,
    rhs: &[f32],
    n_rhs: usize,
    m_scale: f32,
    pool: Option<&Arc<rayon::ThreadPool>>,
    timing: Option<&mut HeApplyTiming>,
    trace_sum_squares: Option<&mut f64>,
    out: &mut [f32],
) -> Result<(), String> {
    apply_grm_to_mat_f32_fused_2bit_from_source_with_cap(
        source,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_idx,
        row_source_indices,
        block_rows,
        rhs,
        n_rhs,
        m_scale,
        pool,
        timing,
        trace_sum_squares,
        crate::bed2bit_gpu::resident_max_rows_override(),
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_grm_to_mat_f32_fused_2bit_from_source_with_cap(
    source: &mut HeGrmSource<'_>,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    row_source_indices: Option<&[usize]>,
    block_rows: usize,
    rhs: &[f32],
    n_rhs: usize,
    m_scale: f32,
    pool: Option<&Arc<rayon::ThreadPool>>,
    timing: Option<&mut HeApplyTiming>,
    mut trace_sum_squares: Option<&mut f64>,
    resident_rows_cap_override: Option<usize>,
    out: &mut [f32],
) -> Result<(), String> {
    let m = row_flip.len();
    let n_out = sample_idx.len();
    if row_mean.len() != m || row_inv_sd.len() != m {
        return Err(
            "apply_grm_to_mat_f32_fused_2bit_from_source row stats length mismatch".to_string(),
        );
    }
    if let Some(row_idx) = row_source_indices {
        if row_idx.len() != m {
            return Err(
                "apply_grm_to_mat_f32_fused_2bit_from_source row source index length mismatch"
                    .to_string(),
            );
        }
        if row_idx.iter().any(|&idx| idx >= source.total_rows()) {
            return Err(
                "apply_grm_to_mat_f32_fused_2bit_from_source row source index out of bounds"
                    .to_string(),
            );
        }
    } else if source.total_rows() < m {
        return Err(
            "apply_grm_to_mat_f32_fused_2bit_from_source source row count mismatch".to_string(),
        );
    } else if matches!(source, HeGrmSource::Resident { .. }) && source.total_rows() != m {
        return Err(
            "apply_grm_to_mat_f32_fused_2bit_from_source resident packed row count mismatch"
                .to_string(),
        );
    }
    if rhs.len() != n_out.saturating_mul(n_rhs) {
        return Err(format!(
            "apply_grm_to_mat_f32_fused_2bit RHS length mismatch: got {}, expected {}",
            rhs.len(),
            n_out.saturating_mul(n_rhs)
        ));
    }
    if out.len() != n_out.saturating_mul(n_rhs) {
        return Err(format!(
            "apply_grm_to_mat_f32_fused_2bit out length mismatch: got {}, expected {}",
            out.len(),
            n_out.saturating_mul(n_rhs)
        ));
    }
    out.fill(0.0_f32);
    if n_rhs == 0 || m == 0 || n_out == 0 {
        return Ok(());
    }

    let bps = source.bytes_per_snp();
    let padded_n = bps.saturating_mul(4);
    let mut rhs_full = vec![0.0_f32; padded_n.saturating_mul(n_rhs)];
    let mut col_sum_r = vec![0.0_f64; n_rhs];
    for (i, &sid) in sample_idx.iter().enumerate() {
        let src_row = &rhs[i * n_rhs..(i + 1) * n_rhs];
        let dst_row = &mut rhs_full[sid * n_rhs..(sid + 1) * n_rhs];
        for col in 0..n_rhs {
            let v = src_row[col];
            dst_row[col] += v;
            col_sum_r[col] += v as f64;
        }
    }

    let want_ss = trace_sum_squares.is_some();
    let (sample_mult, byte_mult_sum): (Vec<u32>, Vec<u64>) = if want_ss {
        let mut mult = vec![0u32; padded_n];
        for &sid in sample_idx {
            mult[sid] = mult[sid].saturating_add(1);
        }
        let bsum: Vec<u64> = (0..bps)
            .map(|b| {
                (mult[b * 4] as u64)
                    + (mult[b * 4 + 1] as u64)
                    + (mult[b * 4 + 2] as u64)
                    + (mult[b * 4 + 3] as u64)
            })
            .collect();
        (mult, bsum)
    } else {
        (Vec::new(), Vec::new())
    };

    let row_step = he_fused_2bit_packed_row_step(block_rows, bps, m);
    let n_threads = pool
        .map(|tp| tp.current_num_threads().max(1))
        .unwrap_or(1usize);
    let use_double_buffer = matches!(source, HeGrmSource::Windowed { .. }) && m > row_step;

    // Metal 2-bit GPU fused Z^T(Z R) fast path (resident or double-buffered windowed).
    let mut gpu_replay_on_cpu = false;
    if let Some(gpu_ctx) =
        crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(m, padded_n, n_rhs)?
    {
        let mut gpu_luts = Vec::new();
        crate::bed2bit_gpu::build_standardized_luts_f32(
            row_flip,
            row_mean,
            row_inv_sd,
            &mut gpu_luts,
        );
        let gpu_ss_plan = if want_ss {
            crate::bed2bit_gpu::Bit2SubsetCountPlan::new(bps, sample_idx)
        } else {
            None
        };
        let mut out_full_f64 = vec![0.0_f64; padded_n.saturating_mul(n_rhs)];
        let mut gpu_compact_buf = Vec::<u8>::new();
        let mut gpu_decode_acc = 0.0_f64;
        let mut gpu_exec_acc = 0.0_f64;
        let mut gpu_ss_total = 0.0_f64;
        let mut gpu_ok = true;
        let mut gpu_ok_chunks_local: u64 = 0;
        let mut gpu_resident_done = false;

        // Shared GPU-resident 2-bit matrix fast path (full or hybrid partial-resident prefix,
        // reused across HE probe batches AND subsequent rrBLUP-PCG CV folds / final refit so
        // the resident BED prefix is read and uploaded only once).
        let allow_resident = !matches!(
            std::env::var("JX_BED2BIT_GPU_RESIDENT")
                .unwrap_or_else(|_| "1".to_string())
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "off" | "no"
        );
        let cache_enabled = crate::bed2bit_gpu::resident_cache_enabled()
            && crate::bed2bit_gpu::has_active_shared_gpu_resident_cache_scope();
        let allow_full = allow_resident
            && cache_enabled
            && resident_rows_cap_override.map_or(true, |cap| cap >= m);
        let allow_partial = allow_resident
            && cache_enabled
            && crate::bed2bit_gpu::partial_resident_enabled()
            && m > 1
            && resident_rows_cap_override != Some(0);
        let max_res_rows = if allow_resident && cache_enabled {
            resident_rows_cap_override.unwrap_or(m).min(m)
        } else {
            0
        };
        let tail_chunk = row_step.min(m).max(1);
        let source_fp_owned = if max_res_rows > 0 && m > 0 {
            match &*source {
                HeGrmSource::Windowed { matrix, .. } => {
                    matrix.source_fingerprint().map(str::to_string)
                }
                HeGrmSource::Resident { .. } => None,
            }
        } else {
            None
        };

        let mut resident_mat: Option<Arc<crate::bed2bit_gpu::Bed2BitPackedMatrix>> = None;
        let mut resident_rows = 0usize;

        // 1. Cache-first reuse: check if a matching full or partial prefix is already resident
        //    without double-counting its footprint against live CUDA/Ascend free memory.
        if let Some(ref fp) = source_fp_owned {
            if let Some((cached_rows, cached_mat)) =
                crate::bed2bit_gpu::peek_shared_gpu_resident_matching(
                    gpu_ctx.backend_tag(),
                    fp,
                    bps,
                    padded_n,
                    m,
                    max_res_rows,
                    allow_partial,
                    |r| {
                        (
                            crate::bed2bit_gpu::digest_u64_pair_opt_usize(
                                row_source_indices.map(|idx| &idx[..r]),
                            ),
                            crate::bed2bit_gpu::digest_u64_pair_f32(
                                &gpu_luts[..r.saturating_mul(4)],
                            ),
                        )
                    },
                )
            {
                // All GPU backends (CUDA, Ascend, and Metal via `metal_live_budget_bytes`)
                // already reflect live free memory after this cached matrix's allocation,
                // so do not double-count `cached_res_bytes` when checking reuse.
                let fit_approve_dense = if cached_rows == m {
                    let (_, dense_ztz_gpu, _, _) =
                        gpu_ctx.rsvd_resident_peaks(0, m, padded_n, n_rhs, true);
                    let (_, compact_ztz_gpu, _, _) =
                        gpu_ctx.rsvd_resident_peaks(0, m, padded_n, n_rhs, false);
                    if gpu_ctx.can_materialize_dense_f32(m, padded_n)
                        && gpu_ctx.can_hold_peak_bytes(dense_ztz_gpu)
                    {
                        Some(true)
                    } else if gpu_ctx.can_hold_peak_bytes(compact_ztz_gpu) {
                        Some(false)
                    } else {
                        None
                    }
                } else {
                    let (_, ztz_gpu_peak) = gpu_ctx.rsvd_gpu_scratch_peaks(
                        0,
                        cached_rows.max(tail_chunk),
                        padded_n,
                        n_rhs,
                        true,
                    );
                    if gpu_ctx.can_hold_peak_bytes(ztz_gpu_peak) {
                        Some(false)
                    } else {
                        None
                    }
                };
                if let Some(approve_dense) = fit_approve_dense {
                    gpu_ctx.set_packed_matrix_dense_materialize(&cached_mat, approve_dense);
                    resident_mat = Some(cached_mat);
                    resident_rows = cached_rows;
                }
            }
        }

        // 2. Fresh 2-tier resident planning (Full -> Hybrid) on cache miss.
        if resident_mat.is_none() {
            // Evict any stale or non-reusable cached GPU matrix before querying live free
            // VRAM/HBM on CUDA/Ascend or falling back to pure streaming.
            crate::bed2bit_gpu::clear_shared_gpu_resident_cache();

            if let Some(ref fp) = source_fp_owned {
                if allow_full {
                    if let HeGrmSource::Windowed { matrix, .. } = source {
                        if let Some(res_bed) = matrix.resident_packed_bed() {
                            let (_, compact_ztz_gpu, _, _) =
                                gpu_ctx.rsvd_resident_peaks(0, m, padded_n, n_rhs, false);
                            let full_luts = &gpu_luts[..m.saturating_mul(4)];
                            if let Some(mat) = gpu_ctx.try_create_packed_matrix_from_resident_nocopy(
                                &res_bed,
                                bps,
                                row_source_indices,
                                Some(full_luts),
                                m,
                                padded_n,
                                compact_ztz_gpu,
                            ) {
                                let key = crate::bed2bit_gpu::SharedGpuResidentCacheKey {
                                    backend_tag: gpu_ctx.backend_tag().to_string(),
                                    source_fingerprint: fp.clone(),
                                    bytes_per_snp: bps,
                                    padded_n,
                                    m_total: m,
                                    resident_rows: m,
                                    row_indices_digest:
                                        crate::bed2bit_gpu::digest_u64_pair_opt_usize(
                                            row_source_indices,
                                        ),
                                    luts_digest: crate::bed2bit_gpu::digest_u64_pair_f32(full_luts),
                                };
                                gpu_ctx.set_packed_matrix_dense_materialize(&mat, false);
                                let mat_arc = Arc::new(mat);
                                crate::bed2bit_gpu::store_shared_gpu_resident(
                                    key,
                                    Arc::clone(&mat_arc),
                                );
                                resident_mat = Some(mat_arc);
                                resident_rows = m;
                            }
                        }
                    }
                }
            }
            if resident_mat.is_none() {
            if let Some(ref fp) = source_fp_owned {
                let full_packed_bytes = m.saturating_mul(bps);
                let full_res_bytes =
                    (full_packed_bytes as u64).saturating_add((m as u64).saturating_mul(16));
                let (target_rows, approve_dense) = if allow_full {
                    let (_, dense_ztz_gpu, _, _) =
                        gpu_ctx.rsvd_resident_peaks(0, m, padded_n, n_rhs, true);
                    let (_, compact_ztz_gpu, _, _) =
                        gpu_ctx.rsvd_resident_peaks(0, m, padded_n, n_rhs, false);
                    if gpu_ctx.can_materialize_dense_f32(m, padded_n)
                        && gpu_ctx.can_hold_peak_bytes(full_res_bytes.saturating_add(dense_ztz_gpu))
                    {
                        (m, true)
                    } else if gpu_ctx
                        .can_hold_peak_bytes(full_res_bytes.saturating_add(compact_ztz_gpu))
                        && gpu_ctx.can_hold_resident(full_packed_bytes, m)
                    {
                        (m, false)
                    } else {
                        (0, false)
                    }
                } else {
                    (0, false)
                };
                let (target_rows, approve_dense) = if target_rows > 0 {
                    (target_rows, approve_dense)
                } else if allow_partial {
                    let min_hybrid_rows = (m / 10)
                        .max(tail_chunk.min(m.saturating_sub(1)))
                        .min(resident_rows_cap_override.unwrap_or(m))
                        .max(1);
                    let align_rows = if resident_rows_cap_override.is_some() {
                        1usize
                    } else {
                        1024usize
                    };
                    let planned = crate::bed2bit_gpu::plan_partial_resident_rows(
                        m,
                        min_hybrid_rows,
                        align_rows,
                        resident_rows_cap_override,
                        |r| {
                            let res_mat_bytes =
                                (r as u64).saturating_mul((bps as u64).saturating_add(16));
                            let (_, ztz_gpu_peak) = gpu_ctx.rsvd_gpu_scratch_peaks(
                                0,
                                r.max(tail_chunk),
                                padded_n,
                                n_rhs,
                                true,
                            );
                            gpu_ctx.can_hold_peak_bytes(res_mat_bytes.saturating_add(ztz_gpu_peak))
                        },
                    );
                    (planned.unwrap_or(0), false)
                } else {
                    (0, false)
                };

                if target_rows > 0 {
                    let prefix_luts = &gpu_luts[..target_rows.saturating_mul(4)];
                    let key = crate::bed2bit_gpu::SharedGpuResidentCacheKey {
                        backend_tag: gpu_ctx.backend_tag().to_string(),
                        source_fingerprint: fp.clone(),
                        bytes_per_snp: bps,
                        padded_n,
                        m_total: m,
                        resident_rows: target_rows,
                        row_indices_digest: crate::bed2bit_gpu::digest_u64_pair_opt_usize(
                            row_source_indices.map(|idx| &idx[..target_rows]),
                        ),
                        luts_digest: crate::bed2bit_gpu::digest_u64_pair_f32(prefix_luts),
                    };
                    let t_load = Instant::now();
                    if let HeGrmSource::Windowed { matrix, .. } = source {
                        if let Ok(mut mat) = gpu_ctx.create_packed_matrix_streaming(
                            bps,
                            prefix_luts,
                            target_rows,
                            padded_n,
                        ) {
                            let preload_step =
                                ((64 * 1024 * 1024) / bps.max(1)).clamp(row_step, target_rows);
                            let mut rel_tmp = Vec::<usize>::new();
                            let mut compact_buf = Vec::<u8>::new();
                            let mut load_ok = true;
                            let mut st = 0usize;
                            while st < target_rows {
                                let ed = he_fused_2bit_bounded_chunk_end(
                                    st,
                                    target_rows,
                                    preload_step,
                                    bps,
                                    row_source_indices,
                                );
                                let cur_rows = ed - st;
                                let res = if let Some(indices) = row_source_indices {
                                    rel_tmp.clear();
                                    matrix.prepare_source_rows(&indices[st..ed], &mut rel_tmp)
                                } else {
                                    matrix.read_source_range(st, ed)
                                };
                                match res {
                                    Ok(slice) => {
                                        let write_res = if row_source_indices.is_some() {
                                            let need = cur_rows.saturating_mul(bps);
                                            compact_buf.clear();
                                            compact_buf.reserve(need);
                                            for &rel_r in &rel_tmp {
                                                let off = rel_r * bps;
                                                compact_buf
                                                    .extend_from_slice(&slice[off..off + bps]);
                                            }
                                            mat.write_rows(st, cur_rows, &compact_buf)
                                        } else {
                                            mat.write_rows(st, cur_rows, slice)
                                        };
                                        if write_res.is_err() {
                                            load_ok = false;
                                            break;
                                        }
                                    }
                                    Err(_) => {
                                        load_ok = false;
                                        break;
                                    }
                                }
                                st = ed;
                            }
                            if load_ok {
                                if target_rows < m
                                    && !gpu_ctx.packed_matrix_is_device_resident(&mat)
                                {
                                    // Ascend fell back to host RAM in hybrid mode; drop and run
                                    // pure streaming so we never cache host RAM as device-resident.
                                } else {
                                    gpu_ctx
                                        .set_packed_matrix_dense_materialize(&mat, approve_dense);
                                    let mat_arc = Arc::new(mat);
                                    crate::bed2bit_gpu::store_shared_gpu_resident(
                                        key,
                                        Arc::clone(&mat_arc),
                                    );
                                    resident_mat = Some(mat_arc);
                                    resident_rows = target_rows;
                                    gpu_decode_acc += t_load.elapsed().as_secs_f64();
                                }
                            }
                        }
                    }
                }
            }
            }
        }

        // 3. Execute resident prefix [0..resident_rows) on GPU; any remaining rows
        //    [resident_rows..m) are accumulated by the streaming tail below.
        let mut stream_start_row = 0usize;
        if let Some(mat_arc) = resident_mat.take() {
            let t_gpu = Instant::now();
            let ztz_res =
                gpu_ctx.ztz_resident_f64(&mat_arc, &rhs_full, n_rhs, &mut out_full_f64, false);
            let ss_res = if ztz_res.is_ok() && want_ss {
                gpu_ctx.resident_ss_f64(&mat_arc, &sample_mult, false)
            } else {
                Ok(0.0_f64)
            };
            match (ztz_res, ss_res) {
                (Ok(()), Ok(ss_val)) => {
                    gpu_ss_total = ss_val;
                    gpu_ok_chunks_local = gpu_ok_chunks_local.saturating_add(1);
                    gpu_exec_acc += t_gpu.elapsed().as_secs_f64();
                    stream_start_row = resident_rows;
                    if resident_rows == m {
                        gpu_resident_done = true;
                    }
                }
                _ => {
                    drop(mat_arc);
                    crate::bed2bit_gpu::clear_shared_gpu_resident_cache();
                    out_full_f64.fill(0.0_f64);
                    gpu_ss_total = 0.0_f64;
                }
            }
        }

        let mut run_gpu_chunk = |st: usize,
                                 cur_rows: usize,
                                 packed_slice: &[u8],
                                 rel_map: Option<&[usize]>,
                                 base_offset: usize|
         -> bool {
            if !gpu_ok {
                return false;
            }
            let t_gpu = Instant::now();
            let Some(packed_for_gpu) = compact_packed_chunk_for_gpu(
                packed_slice,
                bps,
                cur_rows,
                rel_map,
                base_offset,
                &mut gpu_compact_buf,
            ) else {
                gpu_ok = false;
                return false;
            };
            let res = gpu_ctx.ztz_chunk_f64(
                packed_for_gpu,
                bps,
                None,
                &gpu_luts[st * 4..(st + cur_rows) * 4],
                cur_rows,
                padded_n,
                &rhs_full,
                n_rhs,
                &mut out_full_f64,
                true,
            );
            if res.is_err() {
                gpu_ok = false;
                return false;
            }
            gpu_ok_chunks_local = gpu_ok_chunks_local.saturating_add(1);
            if want_ss {
                let lut_chunk = &gpu_luts[st * 4..(st + cur_rows) * 4];
                let compute_ss = || -> f64 {
                    (0..cur_rows)
                        .into_par_iter()
                        .map(|local_r| {
                            let l = &lut_chunk[local_r * 4..(local_r + 1) * 4];
                            if l[0] == 0.0 && l[2] == 0.0 && l[3] == 0.0 {
                                return 0.0_f64;
                            }
                            let src_r = rel_map
                                .map(|mp| mp[local_r])
                                .unwrap_or(base_offset + local_r);
                            let row = &packed_slice[src_r * bps..(src_r + 1) * bps];
                            let lsq = [
                                (l[0] as f64) * (l[0] as f64),
                                (l[1] as f64) * (l[1] as f64),
                                (l[2] as f64) * (l[2] as f64),
                                (l[3] as f64) * (l[3] as f64),
                            ];
                            if let Some(ref plan) = gpu_ss_plan {
                                let (c0, c2, c3) = plan.count_c023(row);
                                (c0 as f64) * lsq[0] + (c2 as f64) * lsq[2] + (c3 as f64) * lsq[3]
                            } else {
                                let mut acc = 0.0_f64;
                                for &sid in sample_idx {
                                    let code = ((row[sid >> 2] >> ((sid & 3) * 2)) & 0b11) as usize;
                                    acc += lsq[code];
                                }
                                acc
                            }
                        })
                        .sum()
                };
                gpu_ss_total += if let Some(tp) = pool {
                    tp.install(compute_ss)
                } else {
                    compute_ss()
                };
            }
            gpu_exec_acc += t_gpu.elapsed().as_secs_f64();
            true
        };

        let use_double_buffer_tail = matches!(source, HeGrmSource::Windowed { .. })
            && m.saturating_sub(stream_start_row) > row_step;
        if gpu_resident_done {
            // Resident GPU execution already populated `out_full_f64` (and `gpu_ss_total`).
        } else if use_double_buffer_tail {
            let mut next_row = stream_start_row;
            let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
            let producer_err_bg = Arc::clone(&producer_err);
            let init_cap = row_step.saturating_mul(bps);
            run_double_buffer(
                2usize,
                || HePackedChunkBuffer {
                    row_start: 0,
                    row_end: 0,
                    io_secs: 0.0,
                    packed: Vec::with_capacity(init_cap),
                    rel_indices: Vec::with_capacity(row_step),
                    has_rel_indices: false,
                },
                |buf| {
                    if next_row >= m {
                        return false;
                    }
                    let st = next_row;
                    let ed =
                        he_fused_2bit_bounded_chunk_end(st, m, row_step, bps, row_source_indices);
                    buf.row_start = st;
                    buf.row_end = ed;
                    let t_io = Instant::now();
                    let res = match source {
                        HeGrmSource::Windowed { matrix, .. } => {
                            if let Some(indices) = row_source_indices {
                                buf.rel_indices.clear();
                                buf.has_rel_indices = true;
                                matrix.prepare_source_rows(&indices[st..ed], &mut buf.rel_indices)
                            } else {
                                buf.has_rel_indices = false;
                                matrix.read_source_range(st, ed)
                            }
                        }
                        HeGrmSource::Resident { .. } => unreachable!(),
                    };
                    match res {
                        Ok(slice) => {
                            let cur_rows = ed - st;
                            let need_bytes = cur_rows.saturating_mul(bps);
                            buf.packed.clear();
                            if buf.has_rel_indices && slice.len() > need_bytes {
                                buf.packed.reserve(need_bytes);
                                for &rel_r in &buf.rel_indices {
                                    let off = rel_r * bps;
                                    buf.packed.extend_from_slice(&slice[off..off + bps]);
                                }
                                buf.has_rel_indices = false;
                            } else {
                                buf.packed.extend_from_slice(slice);
                            }
                        }
                        Err(err) => {
                            if let Ok(mut slot) = producer_err_bg.lock() {
                                *slot = Some(err);
                            }
                            buf.row_end = buf.row_start;
                            next_row = m;
                            return false;
                        }
                    }
                    buf.io_secs = t_io.elapsed().as_secs_f64();
                    next_row = ed;
                    next_row < m
                },
                |buf| {
                    if let Ok(slot) = producer_err.lock() {
                        if let Some(err) = slot.as_ref() {
                            return Err(err.clone());
                        }
                    }
                    let cur_rows = buf.row_end.saturating_sub(buf.row_start);
                    if cur_rows == 0 {
                        return Ok(());
                    }
                    gpu_decode_acc += buf.io_secs;
                    let rel_map = if buf.has_rel_indices {
                        Some(buf.rel_indices.as_slice())
                    } else {
                        None
                    };
                    run_gpu_chunk(buf.row_start, cur_rows, buf.packed.as_slice(), rel_map, 0);
                    Ok::<(), String>(())
                },
            )?;
            let final_err = producer_err.lock().ok().and_then(|slot| slot.clone());
            if let Some(err) = final_err {
                return Err(err);
            }
        } else {
            let gpu_row_step = ((64 * 1024 * 1024) / bps.max(1)).clamp(row_step, m.max(1));
            let mut rel_indices = Vec::<usize>::with_capacity(gpu_row_step);
            let mut source_rows_tmp = Vec::<usize>::with_capacity(gpu_row_step);
            for st in (stream_start_row..m).step_by(gpu_row_step) {
                let ed = (st + gpu_row_step).min(m);
                let cur_rows = ed - st;
                let t_io = Instant::now();
                let (packed_slice, rel_map, base_offset): (&[u8], Option<&[usize]>, usize) =
                    match source {
                        HeGrmSource::Resident { packed_flat, .. } => {
                            if let Some(indices) = row_source_indices {
                                (*packed_flat, Some(&indices[st..ed]), 0usize)
                            } else {
                                (*packed_flat, None, st)
                            }
                        }
                        HeGrmSource::Windowed { matrix, .. } => {
                            if let Some(indices) = row_source_indices {
                                rel_indices.clear();
                                let slice = matrix
                                    .prepare_source_rows(&indices[st..ed], &mut rel_indices)?;
                                (slice, Some(rel_indices.as_slice()), 0usize)
                            } else {
                                source_rows_tmp.clear();
                                source_rows_tmp.extend(st..ed);
                                rel_indices.clear();
                                let slice = matrix.prepare_source_rows(
                                    source_rows_tmp.as_slice(),
                                    &mut rel_indices,
                                )?;
                                (slice, Some(rel_indices.as_slice()), 0usize)
                            }
                        }
                    };
                gpu_decode_acc += t_io.elapsed().as_secs_f64();
                if !run_gpu_chunk(st, cur_rows, packed_slice, rel_map, base_offset) {
                    break;
                }
            }
        }

        if gpu_ok {
            let inv_m = 1.0_f32 / m_scale.max(1.0_f32);
            for (i, &sid) in sample_idx.iter().enumerate() {
                let src = &out_full_f64[sid * n_rhs..(sid + 1) * n_rhs];
                let dst = &mut out[i * n_rhs..(i + 1) * n_rhs];
                for col in 0..n_rhs {
                    dst[col] = (src[col] as f32) * inv_m;
                }
            }
            if let Some(trace_sum) = trace_sum_squares.as_mut() {
                **trace_sum += gpu_ss_total;
            }
            if let Some(t) = timing {
                t.decode_secs += gpu_decode_acc;
                t.xmul_secs += gpu_exec_acc;
                t.gpu_attempted = true;
                t.gpu_ok_chunks = t.gpu_ok_chunks.saturating_add(gpu_ok_chunks_local);
            }
            return Ok(());
        }
        // A failed GPU apply discards every partial result, releases any cached GPU matrix,
        // and replays all rows on CPU.
        crate::bed2bit_gpu::clear_shared_gpu_resident_cache();
        gpu_replay_on_cpu = true;
    }

    let mut tmp = vec![0.0_f32; row_step.saturating_mul(n_rhs)];
    let mut out_full = vec![0.0_f32; padded_n.saturating_mul(n_rhs)];
    let mut global_shift = vec![0.0_f64; n_rhs];
    let mut ss_total = 0.0_f64;
    let mut decode_acc = 0.0_f64;
    let mut xmul_acc = 0.0_f64;
    let mut xtmul_acc = 0.0_f64;
    let mut cpu_chunks = 0_u64;

    let mut process_chunk = |st: usize,
                             cur_rows: usize,
                             packed_slice: &[u8],
                             rel_map: Option<&[usize]>,
                             base_offset: usize| {
        cpu_chunks += 1;
        // Phase 1: parallel over SNPs in this block -> compute tmp (cur_rows x n_rhs).
        let t_p1 = Instant::now();
        let tmp_slice = &mut tmp[..cur_rows * n_rhs];
        let phase1_row = |local_r: usize,
                          tmp_row: &mut [f32],
                          acc_buf: &mut [f32],
                          shift_acc: &mut [f64],
                          ss_acc: &mut f64| {
            let global_r = st + local_r;
            let inv_sd = row_inv_sd[global_r];
            if inv_sd == 0.0_f32 {
                tmp_row.fill(0.0_f32);
                return;
            }
            let flip = row_flip[global_r];
            let v_lut = he_row_2bit_value_lut(flip, row_mean[global_r], inv_sd);
            let (maj_code, skip_byte) = if flip {
                (3usize, 0xFF_u8)
            } else {
                (0usize, 0x00_u8)
            };
            let v_maj = v_lut[maj_code];
            let src_r = rel_map
                .map(|mp| mp[local_r])
                .unwrap_or(base_offset + local_r);
            let row = &packed_slice[src_r * bps..(src_r + 1) * bps];
            acc_buf.fill(0.0_f32);
            let mut cnt = [0u64; 4];

            for (b, &byte_u8) in row.iter().enumerate() {
                if byte_u8 == skip_byte {
                    if want_ss {
                        cnt[maj_code] += byte_mult_sum[b];
                    }
                    continue;
                }
                let byte = byte_u8 as usize;
                let base_s = b * 4;
                for k in 0..4 {
                    let c = (byte >> (2 * k)) & 3;
                    if want_ss {
                        cnt[c] += sample_mult[base_s + k] as u64;
                    }
                    if c != maj_code {
                        let r_row = &rhs_full[(base_s + k) * n_rhs..(base_s + k + 1) * n_rhs];
                        let dst_c = &mut acc_buf[c * n_rhs..(c + 1) * n_rhs];
                        he_add_slice_f32(dst_c, r_row);
                    }
                }
            }

            let d0 = (v_lut[0] - v_maj) as f64;
            let d1 = (v_lut[1] - v_maj) as f64;
            let d2 = (v_lut[2] - v_maj) as f64;
            let d3 = (v_lut[3] - v_maj) as f64;
            let v_maj_f64 = v_maj as f64;
            for col in 0..n_rhs {
                let val = v_maj_f64 * col_sum_r[col]
                    + d0 * (acc_buf[col] as f64)
                    + d1 * (acc_buf[n_rhs + col] as f64)
                    + d2 * (acc_buf[2 * n_rhs + col] as f64)
                    + d3 * (acc_buf[3 * n_rhs + col] as f64);
                let val_f32 = val as f32;
                tmp_row[col] = val_f32;
                shift_acc[col] += v_maj_f64 * (val_f32 as f64);
            }
            if want_ss {
                let v0 = v_lut[0] as f64;
                let v2 = v_lut[2] as f64;
                let v3 = v_lut[3] as f64;
                *ss_acc += (cnt[0] as f64) * v0 * v0
                    + (cnt[2] as f64) * v2 * v2
                    + (cnt[3] as f64) * v3 * v3;
            }
        };

        if let Some(tp) = pool.filter(|_| n_threads > 1 && cur_rows > 1) {
            let (blk_shift, blk_ss) = tp.install(|| {
                tmp_slice
                    .par_chunks_mut(n_rhs)
                    .enumerate()
                    .fold(
                        || (vec![0.0_f32; 4 * n_rhs], vec![0.0_f64; n_rhs], 0.0_f64),
                        |(mut acc_buf, mut sh_acc, mut ss_acc), (local_r, tmp_row)| {
                            phase1_row(local_r, tmp_row, &mut acc_buf, &mut sh_acc, &mut ss_acc);
                            (acc_buf, sh_acc, ss_acc)
                        },
                    )
                    .map(|(_, sh, ss)| (sh, ss))
                    .reduce(
                        || (vec![0.0_f64; n_rhs], 0.0_f64),
                        |(mut sh_a, ss_a), (sh_b, ss_b)| {
                            for (a, b) in sh_a.iter_mut().zip(sh_b.iter()) {
                                *a += *b;
                            }
                            (sh_a, ss_a + ss_b)
                        },
                    )
            });
            for (g, b) in global_shift.iter_mut().zip(blk_shift.iter()) {
                *g += *b;
            }
            ss_total += blk_ss;
        } else {
            let mut acc_buf = vec![0.0_f32; 4 * n_rhs];
            for (local_r, tmp_row) in tmp_slice.chunks_mut(n_rhs).enumerate() {
                phase1_row(
                    local_r,
                    tmp_row,
                    &mut acc_buf,
                    &mut global_shift,
                    &mut ss_total,
                );
            }
        }
        xmul_acc += t_p1.elapsed().as_secs_f64();

        // Phase 2: parallel over disjoint sample-byte ranges -> accumulate directly into out_full.
        let t_p2 = Instant::now();
        let p2_threads = n_threads.min(bps.max(1));
        let base_b = bps / p2_threads;
        let rem_b = bps % p2_threads;
        let mut out_parts: Vec<(usize, usize, &mut [f32])> = Vec::with_capacity(p2_threads);
        let mut tail = out_full.as_mut_slice();
        let mut b_off = 0usize;
        for tid in 0..p2_threads {
            let b_len = base_b + usize::from(tid < rem_b);
            let elem_len = b_len * 4 * n_rhs;
            let (head, rest) = tail.split_at_mut(elem_len);
            out_parts.push((b_off, b_off + b_len, head));
            b_off += b_len;
            tail = rest;
        }

        let phase2_part = |b_lo: usize, b_hi: usize, out_slice: &mut [f32]| {
            let mut dt_buf = vec![0.0_f32; 4 * n_rhs];
            for local_r in 0..cur_rows {
                let global_r = st + local_r;
                let inv_sd = row_inv_sd[global_r];
                if inv_sd == 0.0_f32 {
                    continue;
                }
                let flip = row_flip[global_r];
                let v_lut = he_row_2bit_value_lut(flip, row_mean[global_r], inv_sd);
                let (maj_code, skip_byte) = if flip {
                    (3usize, 0xFF_u8)
                } else {
                    (0usize, 0x00_u8)
                };
                let v_maj = v_lut[maj_code];
                let tmp_row = &tmp_slice[local_r * n_rhs..(local_r + 1) * n_rhs];
                for c in 0..4 {
                    if c == maj_code {
                        continue;
                    }
                    let dc = v_lut[c] - v_maj;
                    let dst_dt = &mut dt_buf[c * n_rhs..(c + 1) * n_rhs];
                    for col in 0..n_rhs {
                        dst_dt[col] = dc * tmp_row[col];
                    }
                }
                let src_r = rel_map
                    .map(|mp| mp[local_r])
                    .unwrap_or(base_offset + local_r);
                let row_slice = &packed_slice[src_r * bps + b_lo..src_r * bps + b_hi];
                for (local_b, &byte_u8) in row_slice.iter().enumerate() {
                    if byte_u8 == skip_byte {
                        continue;
                    }
                    let byte = byte_u8 as usize;
                    let base_s = local_b * 4;
                    for k in 0..4 {
                        let c = (byte >> (2 * k)) & 3;
                        if c != maj_code {
                            let src_dt = &dt_buf[c * n_rhs..(c + 1) * n_rhs];
                            let dst_o =
                                &mut out_slice[(base_s + k) * n_rhs..(base_s + k + 1) * n_rhs];
                            he_add_slice_f32(dst_o, src_dt);
                        }
                    }
                }
            }
        };

        if let Some(tp) = pool.filter(|_| p2_threads > 1) {
            tp.install(|| {
                out_parts
                    .into_par_iter()
                    .for_each(|(b_lo, b_hi, out_slice)| phase2_part(b_lo, b_hi, out_slice));
            });
        } else {
            for (b_lo, b_hi, out_slice) in out_parts {
                phase2_part(b_lo, b_hi, out_slice);
            }
        }
        xtmul_acc += t_p2.elapsed().as_secs_f64();
    };

    if use_double_buffer {
        let mut next_row = 0usize;
        let producer_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let producer_err_bg = Arc::clone(&producer_err);
        let init_cap = row_step.saturating_mul(bps);
        run_double_buffer(
            2usize,
            || HePackedChunkBuffer {
                row_start: 0,
                row_end: 0,
                io_secs: 0.0,
                packed: Vec::with_capacity(init_cap),
                rel_indices: Vec::with_capacity(row_step),
                has_rel_indices: false,
            },
            |buf| {
                if next_row >= m {
                    return false;
                }
                let st = next_row;
                let ed = he_fused_2bit_bounded_chunk_end(st, m, row_step, bps, row_source_indices);
                buf.row_start = st;
                buf.row_end = ed;
                let t_io = Instant::now();
                let res = match source {
                    HeGrmSource::Windowed { matrix, .. } => {
                        if let Some(indices) = row_source_indices {
                            buf.rel_indices.clear();
                            buf.has_rel_indices = true;
                            matrix.prepare_source_rows(&indices[st..ed], &mut buf.rel_indices)
                        } else {
                            buf.has_rel_indices = false;
                            matrix.read_source_range(st, ed)
                        }
                    }
                    HeGrmSource::Resident { .. } => unreachable!(),
                };
                match res {
                    Ok(slice) => {
                        let cur_rows = ed - st;
                        let need_bytes = cur_rows.saturating_mul(bps);
                        buf.packed.clear();
                        if buf.has_rel_indices && slice.len() > need_bytes {
                            buf.packed.reserve(need_bytes);
                            for &rel_r in &buf.rel_indices {
                                let off = rel_r * bps;
                                buf.packed.extend_from_slice(&slice[off..off + bps]);
                            }
                            buf.has_rel_indices = false;
                        } else {
                            buf.packed.extend_from_slice(slice);
                        }
                    }
                    Err(err) => {
                        if let Ok(mut slot) = producer_err_bg.lock() {
                            *slot = Some(err);
                        }
                        buf.row_end = buf.row_start;
                        next_row = m;
                        return false;
                    }
                }
                buf.io_secs = t_io.elapsed().as_secs_f64();
                next_row = ed;
                next_row < m
            },
            |buf| {
                if let Ok(slot) = producer_err.lock() {
                    if let Some(err) = slot.as_ref() {
                        return Err(err.clone());
                    }
                }
                let cur_rows = buf.row_end.saturating_sub(buf.row_start);
                if cur_rows == 0 {
                    return Ok(());
                }
                decode_acc += buf.io_secs;
                let rel_map = if buf.has_rel_indices {
                    Some(buf.rel_indices.as_slice())
                } else {
                    None
                };
                process_chunk(buf.row_start, cur_rows, buf.packed.as_slice(), rel_map, 0);
                Ok::<(), String>(())
            },
        )?;
        let final_err = producer_err.lock().ok().and_then(|slot| slot.clone());
        if let Some(err) = final_err {
            return Err(err);
        }
    } else {
        let mut rel_indices = Vec::<usize>::with_capacity(row_step);
        let mut source_rows_tmp = Vec::<usize>::with_capacity(row_step);
        for st in (0..m).step_by(row_step) {
            let ed = (st + row_step).min(m);
            let cur_rows = ed - st;
            let t_io = Instant::now();
            let (packed_slice, rel_map, base_offset): (&[u8], Option<&[usize]>, usize) =
                match source {
                    HeGrmSource::Resident { packed_flat, .. } => {
                        if let Some(indices) = row_source_indices {
                            (*packed_flat, Some(&indices[st..ed]), 0usize)
                        } else {
                            (*packed_flat, None, st)
                        }
                    }
                    HeGrmSource::Windowed { matrix, .. } => {
                        if let Some(indices) = row_source_indices {
                            rel_indices.clear();
                            let src_rows = &indices[st..ed];
                            let slice = matrix.prepare_source_rows(src_rows, &mut rel_indices)?;
                            (slice, Some(rel_indices.as_slice()), 0usize)
                        } else {
                            source_rows_tmp.clear();
                            source_rows_tmp.extend(st..ed);
                            rel_indices.clear();
                            let src_rows = source_rows_tmp.as_slice();
                            let slice = matrix.prepare_source_rows(src_rows, &mut rel_indices)?;
                            (slice, Some(rel_indices.as_slice()), 0usize)
                        }
                    }
                };
            decode_acc += t_io.elapsed().as_secs_f64();
            process_chunk(st, cur_rows, packed_slice, rel_map, base_offset);
        }
    }

    let inv_m = 1.0_f32 / m_scale.max(1.0_f32);
    for (i, &sid) in sample_idx.iter().enumerate() {
        let src = &out_full[sid * n_rhs..(sid + 1) * n_rhs];
        let dst = &mut out[i * n_rhs..(i + 1) * n_rhs];
        for col in 0..n_rhs {
            dst[col] = ((src[col] as f64 + global_shift[col]) as f32) * inv_m;
        }
    }
    if let Some(trace_sum) = trace_sum_squares.as_mut() {
        **trace_sum += ss_total;
    }
    if let Some(t) = timing {
        t.decode_secs += decode_acc;
        t.xmul_secs += xmul_acc;
        t.xtmul_secs += xtmul_acc;
        if gpu_replay_on_cpu {
            t.gpu_attempted = true;
            t.gpu_fallback_chunks = t.gpu_fallback_chunks.saturating_add(cpu_chunks);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn apply_grm_to_mat_f32_with_workspace(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&[usize]>,
    block_rows: usize,
    rhs: &[f32], // row-major (n_out, n_rhs)
    n_rhs: usize,
    m_scale: f32,
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
    workspace: &mut GrmApplyWorkspace,
    timing: Option<&mut HeApplyTiming>,
    out: &mut [f32], // row-major (n_out, n_rhs)
) -> Result<(), String> {
    let mut source = HeGrmSource::Resident {
        packed_flat,
        bytes_per_snp,
    };
    apply_grm_to_mat_f32_with_workspace_from_source(
        &mut source,
        n_samples,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_idx,
        full_sample_fast,
        packed_row_indices,
        block_rows,
        rhs,
        n_rhs,
        m_scale,
        code4_lut,
        pool,
        workspace,
        timing,
        None,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_grm_to_vec_f32_with_workspace_from_source(
    source: &mut HeGrmSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    row_source_indices: Option<&[usize]>,
    block_rows: usize,
    vec_in: &[f32],
    m_scale: f32,
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
    workspace: &mut GrmApplyWorkspace,
    timing: Option<&mut HeApplyTiming>,
    trace_sum_squares: Option<&mut f64>,
) -> Result<Vec<f32>, String> {
    let n_out = sample_idx.len();
    if vec_in.len() != n_out {
        return Err(format!(
            "apply_grm_to_vec_f32_with_workspace length mismatch: len(vec_in)={} != n_samples_subset={n_out}",
            vec_in.len()
        ));
    }
    let mut out = vec![0.0_f32; n_out];
    apply_grm_to_mat_f32_with_workspace_from_source(
        source,
        n_samples,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_idx,
        full_sample_fast,
        row_source_indices,
        block_rows,
        vec_in,
        1,
        m_scale,
        code4_lut,
        pool,
        workspace,
        timing,
        trace_sum_squares,
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn apply_grm_to_vec_f32_with_workspace(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    row_flip: &[bool],
    row_mean: &[f32],
    row_inv_sd: &[f32],
    sample_idx: &[usize],
    full_sample_fast: bool,
    packed_row_indices: Option<&[usize]>,
    block_rows: usize,
    vec_in: &[f32],
    m_scale: f32,
    code4_lut: &[[u8; 4]; 256],
    pool: Option<&Arc<rayon::ThreadPool>>,
    workspace: &mut GrmApplyWorkspace,
    timing: Option<&mut HeApplyTiming>,
) -> Result<Vec<f32>, String> {
    let mut source = HeGrmSource::Resident {
        packed_flat,
        bytes_per_snp,
    };
    apply_grm_to_vec_f32_with_workspace_from_source(
        &mut source,
        n_samples,
        row_flip,
        row_mean,
        row_inv_sd,
        sample_idx,
        full_sample_fast,
        packed_row_indices,
        block_rows,
        vec_in,
        m_scale,
        code4_lut,
        pool,
        workspace,
        timing,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn he_variance_components_packed(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    sample_idx: &[usize],
    packed_row_indices: Option<&[usize]>,
    y: &[f64],
    trace_samples: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    max_iter: usize,
    tol: f64,
    seed: u64,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<HePcgResult, String> {
    he_variance_components_packed_with_covariates(
        packed_flat,
        bytes_per_snp,
        n_samples,
        row_flip,
        row_maf,
        sample_idx,
        packed_row_indices,
        y,
        None,
        0,
        trace_samples,
        8,
        block_rows,
        std_eps,
        use_train_maf,
        max_iter,
        tol,
        seed,
        false,
        256,
        pool,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn he_variance_components_packed_with_covariates(
    packed_flat: &[u8],
    bytes_per_snp: usize,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    sample_idx: &[usize],
    packed_row_indices: Option<&[usize]>,
    y: &[f64],
    x_cov: Option<&[f64]>,
    p_cov: usize,
    trace_samples: usize,
    trace_probe_batch: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    max_iter: usize,
    tol: f64,
    seed: u64,
    exact_trace_debug: bool,
    exact_trace_max_n: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Result<HePcgResult, String> {
    let mut source = HeGrmSource::Resident {
        packed_flat,
        bytes_per_snp,
    };
    he_variance_components_with_source(
        &mut source,
        n_samples,
        row_flip,
        row_maf,
        sample_idx,
        packed_row_indices,
        y,
        x_cov,
        p_cov,
        trace_samples,
        trace_probe_batch,
        block_rows,
        std_eps,
        use_train_maf,
        max_iter,
        tol,
        seed,
        exact_trace_debug,
        exact_trace_max_n,
        pool,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn he_variance_components_meta_stream_with_covariates(
    prefix: &str,
    row_source_indices: &[usize],
    row_flip: &[bool],
    row_maf: &[f32],
    sample_idx: &[usize],
    y: &[f64],
    x_cov: Option<&[f64]>,
    p_cov: usize,
    trace_samples: usize,
    trace_probe_batch: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    max_iter: usize,
    tol: f64,
    seed: u64,
    exact_trace_debug: bool,
    exact_trace_max_n: usize,
    mmap_window_mb: Option<usize>,
    pool: Option<&Arc<rayon::ThreadPool>>,
    row_mean_override: Option<&[f32]>,
    row_inv_sd_override: Option<&[f32]>,
    grm_scale_override: Option<f64>,
) -> Result<HePcgResult, String> {
    let n_samples = crate::gfcore::read_fam(prefix)?.len();
    if n_samples == 0 {
        return Err("No samples found in BED input.".to_string());
    }
    let bytes_per_snp = n_samples.div_ceil(4);
    let window_rows = if he_fused_2bit_enabled() {
        he_fused_2bit_packed_row_step(block_rows, bytes_per_snp, row_source_indices.len())
    } else {
        block_rows
    };
    let window_mb = he_stream_window_mb(window_rows, bytes_per_snp, mmap_window_mb);
    let matrix = WindowedBedMatrix::open_pread(prefix, window_mb)?;
    let mut source = HeGrmSource::Windowed {
        matrix,
        bytes_per_snp,
    };
    he_variance_components_with_source(
        &mut source,
        n_samples,
        row_flip,
        row_maf,
        sample_idx,
        Some(row_source_indices),
        y,
        x_cov,
        p_cov,
        trace_samples,
        trace_probe_batch,
        block_rows,
        std_eps,
        use_train_maf,
        max_iter,
        tol,
        seed,
        exact_trace_debug,
        exact_trace_max_n,
        pool,
        row_mean_override,
        row_inv_sd_override,
        grm_scale_override,
    )
}

#[allow(clippy::too_many_arguments)]
fn he_variance_components_with_source(
    source: &mut HeGrmSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    sample_idx: &[usize],
    row_source_indices: Option<&[usize]>,
    y: &[f64],
    x_cov: Option<&[f64]>,
    p_cov: usize,
    trace_samples: usize,
    trace_probe_batch: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    max_iter: usize,
    tol: f64,
    seed: u64,
    exact_trace_debug: bool,
    exact_trace_max_n: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
    row_mean_override: Option<&[f32]>,
    row_inv_sd_override: Option<&[f32]>,
    grm_scale_override: Option<f64>,
) -> Result<HePcgResult, String> {
    he_variance_components_with_source_mode(
        source,
        n_samples,
        row_flip,
        row_maf,
        sample_idx,
        row_source_indices,
        y,
        x_cov,
        p_cov,
        trace_samples,
        trace_probe_batch,
        block_rows,
        std_eps,
        use_train_maf,
        max_iter,
        tol,
        seed,
        exact_trace_debug,
        exact_trace_max_n,
        pool,
        row_mean_override,
        row_inv_sd_override,
        grm_scale_override,
        he_fused_2bit_enabled(),
    )
}

#[allow(clippy::too_many_arguments)]
fn he_variance_components_with_source_mode(
    source: &mut HeGrmSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    sample_idx: &[usize],
    row_source_indices: Option<&[usize]>,
    y: &[f64],
    x_cov: Option<&[f64]>,
    p_cov: usize,
    trace_samples: usize,
    trace_probe_batch: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    max_iter: usize,
    tol: f64,
    seed: u64,
    exact_trace_debug: bool,
    exact_trace_max_n: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
    row_mean_override: Option<&[f32]>,
    row_inv_sd_override: Option<&[f32]>,
    grm_scale_override: Option<f64>,
    use_fused_2bit: bool,
) -> Result<HePcgResult, String> {
    let _he_cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter_if_none();
    let stage_timing = env_truthy("JX_GS_HE_STAGE_TIMING");
    let stage_log_every = std::env::var("JX_GS_HE_STAGE_LOG_EVERY")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(8usize);
    let total_t0 = Instant::now();
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }
    let m = row_flip.len();
    if m == 0 {
        return Err("SNP row count must be > 0".to_string());
    }
    if row_maf.len() != m {
        return Err(format!(
            "row_maf length mismatch: got {}, expected {m}",
            row_maf.len()
        ));
    }
    if let Some(row_idx) = row_source_indices {
        if row_idx.len() != m {
            return Err(format!(
                "row source index length mismatch: got {}, expected {m}",
                row_idx.len()
            ));
        }
        if row_idx.iter().any(|&idx| idx >= source.total_rows()) {
            return Err("row source index out of bounds".to_string());
        }
    } else if source.total_rows() < m {
        return Err("source row count mismatch".to_string());
    } else if matches!(source, HeGrmSource::Resident { .. }) && source.total_rows() != m {
        return Err("resident packed payload size mismatch".to_string());
    }
    if sample_idx.is_empty() {
        return Err("sample_idx must not be empty".to_string());
    }
    if y.len() != sample_idx.len() {
        return Err(format!(
            "y length mismatch: got {}, expected {}",
            y.len(),
            sample_idx.len()
        ));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err("y contains non-finite values".to_string());
    }
    if x_cov.is_none() && p_cov != 0 {
        return Err("p_cov > 0 but x_cov is None".to_string());
    }
    if x_cov.is_some() && p_cov == 0 {
        return Err("x_cov provided but p_cov == 0".to_string());
    }
    if trace_samples == 0 {
        return Err("trace_samples must be > 0".to_string());
    }
    if trace_probe_batch == 0 {
        return Err("trace_probe_batch must be > 0".to_string());
    }
    if !(std_eps.is_finite() && std_eps > 0.0_f64) {
        return Err("std_eps must be finite and > 0".to_string());
    }
    if row_mean_override.is_some() != row_inv_sd_override.is_some() {
        return Err("row_mean and row_inv_sd overrides must be provided together".to_string());
    }
    if let Some(scale) = grm_scale_override {
        if !(scale.is_finite() && scale > 0.0) {
            return Err("grm_scale override must be finite and > 0".to_string());
        }
        if row_mean_override.is_none() {
            return Err("grm_scale override requires row_mean/row_inv_sd overrides".to_string());
        }
    }
    if max_iter == 0 {
        return Err("max_iter must be > 0".to_string());
    }
    if !(tol.is_finite() && tol > 0.0_f64) {
        return Err("tol must be finite and > 0".to_string());
    }

    let std_eps32 = std_eps.max(1e-12_f64) as f32;
    let train_maf_t0 = Instant::now();
    let row_stats = if let (Some(mean), Some(inv_sd)) = (row_mean_override, row_inv_sd_override) {
        if mean.len() != m || inv_sd.len() != m {
            return Err(format!(
                "external row stats length mismatch: row_mean={}, row_inv_sd={}, expected={m}",
                mean.len(),
                inv_sd.len()
            ));
        }
        if mean.iter().any(|value| !value.is_finite())
            || inv_sd
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0_f32)
        {
            return Err(
                "external row stats must be finite and row_inv_sd non-negative".to_string(),
            );
        }
        RowStdStats {
            row_mean: mean.to_vec(),
            row_inv_sd: inv_sd.to_vec(),
            m_effective: inv_sd.iter().filter(|&&value| value > 0.0_f32).count(),
            sample_diag_sum: None,
        }
    } else {
        build_row_standardization_stats_from_source(
            source,
            row_flip,
            row_maf,
            sample_idx,
            row_source_indices,
            block_rows,
            std_eps32,
            use_train_maf,
            false,
            pool,
        )?
    };
    let train_maf_secs = train_maf_t0.elapsed().as_secs_f64();
    if stage_timing {
        emit_he_stage_timing(
            "stage=train_maf",
            0,
            0,
            train_maf_secs,
            0.0,
            0.0,
            0.0,
            0.0,
            total_t0.elapsed().as_secs_f64(),
            "idle",
        );
    }
    let m_effective = row_stats.m_effective;
    if m_effective == 0 {
        return Err("No effective SNPs after std_eps filtering".to_string());
    }

    let n = sample_idx.len();
    let full_sample_fast = is_identity_indices(sample_idx, n_samples);
    let m_scale = grm_scale_override.unwrap_or(m_effective as f64) as f32;
    let projector = CovariateProjector::from_optional_covariates(n, x_cov, p_cov)?;
    let mut proj_ws = ProjectionWorkspace::new(projector.p);
    let mut y_proj = y.to_vec();
    projector.project_vec_f64_in_place(&mut y_proj, &mut proj_ws)?;
    let y_f32: Vec<f32> = y_proj.iter().map(|v| *v as f32).collect();
    let code4_lut = &packed_byte_lut().code4;
    let mut grm_ws = GrmApplyWorkspace::new();
    let mut ky_apply_t = HeApplyTiming::default();
    let mut k_diag_sum_squares = 0.0_f64;
    let y_y = dot_f32_f64(&y_f32, &y_f32);
    let exact_trace_used = exact_trace_debug && n <= exact_trace_max_n.max(1);
    let fuse_y_with_probes = use_fused_2bit && !exact_trace_used;

    let mut y_ky = 0.0_f64;
    if !fuse_y_with_probes {
        let k_y = if use_fused_2bit {
            let mut k_y_out = vec![0.0_f32; n];
            apply_grm_to_mat_f32_fused_2bit_from_source(
                source,
                row_flip,
                &row_stats.row_mean,
                &row_stats.row_inv_sd,
                sample_idx,
                row_source_indices,
                block_rows,
                &y_f32,
                1,
                m_scale,
                pool,
                if stage_timing {
                    Some(&mut ky_apply_t)
                } else {
                    None
                },
                Some(&mut k_diag_sum_squares),
                &mut k_y_out,
            )?;
            k_y_out
        } else {
            apply_grm_to_vec_f32_with_workspace_from_source(
                source,
                n_samples,
                row_flip,
                &row_stats.row_mean,
                &row_stats.row_inv_sd,
                sample_idx,
                full_sample_fast,
                row_source_indices,
                block_rows,
                &y_f32,
                m_scale,
                code4_lut,
                pool,
                &mut grm_ws,
                if stage_timing {
                    Some(&mut ky_apply_t)
                } else {
                    None
                },
                Some(&mut k_diag_sum_squares),
            )?
        };
        y_ky = dot_f32_f64(&y_f32, &k_y);
    }

    let batch_cols = trace_probe_batch.max(1);
    let max_buf_cols = if fuse_y_with_probes {
        batch_cols.saturating_add(1)
    } else {
        batch_cols
    };
    let mut probe_batch = vec![0.0_f32; n.saturating_mul(max_buf_cols)];
    let mut kv_batch = vec![0.0_f32; n.saturating_mul(max_buf_cols)];
    let mut tr_k_acc = 0.0_f64;
    let mut tr_k2_acc = 0.0_f64;
    let total_trace_batches = if exact_trace_used {
        n.div_ceil(batch_cols)
    } else {
        trace_samples.div_ceil(batch_cols)
    };
    let trace_t0 = Instant::now();
    let mut trace_apply_t = HeApplyTiming::default();
    let mut trace_batches_done = 0usize;

    if exact_trace_used {
        let mut col_start = 0usize;
        while col_start < n {
            let cur = (n - col_start).min(batch_cols);
            probe_batch.fill(0.0_f32);
            for t in 0..cur {
                let i = col_start + t;
                probe_batch[i * batch_cols + t] = 1.0_f32;
            }
            projector.project_mat_f32_in_place(&mut probe_batch, batch_cols, &mut proj_ws)?;
            kv_batch.fill(0.0_f32);
            if use_fused_2bit {
                apply_grm_to_mat_f32_fused_2bit_from_source(
                    source,
                    row_flip,
                    &row_stats.row_mean,
                    &row_stats.row_inv_sd,
                    sample_idx,
                    row_source_indices,
                    block_rows,
                    &probe_batch,
                    batch_cols,
                    m_scale,
                    pool,
                    if stage_timing {
                        Some(&mut trace_apply_t)
                    } else {
                        None
                    },
                    None,
                    &mut kv_batch,
                )?;
            } else {
                apply_grm_to_mat_f32_with_workspace_from_source(
                    source,
                    n_samples,
                    row_flip,
                    &row_stats.row_mean,
                    &row_stats.row_inv_sd,
                    sample_idx,
                    full_sample_fast,
                    row_source_indices,
                    block_rows,
                    &probe_batch,
                    batch_cols,
                    m_scale,
                    code4_lut,
                    pool,
                    &mut grm_ws,
                    if stage_timing {
                        Some(&mut trace_apply_t)
                    } else {
                        None
                    },
                    None,
                    &mut kv_batch,
                )?;
            }
            projector.project_mat_f32_in_place(&mut kv_batch, batch_cols, &mut proj_ws)?;

            for t in 0..cur {
                let i = col_start + t;
                tr_k_acc += kv_batch[i * batch_cols + t] as f64;
                let mut col_norm2 = 0.0_f64;
                for r in 0..n {
                    let v = kv_batch[r * batch_cols + t] as f64;
                    col_norm2 += v * v;
                }
                tr_k2_acc += col_norm2;
            }
            col_start += cur;
            trace_batches_done += 1;
            if stage_timing
                && ((trace_batches_done % stage_log_every) == 0
                    || trace_batches_done == total_trace_batches)
            {
                let trace_secs = (trace_t0.elapsed().as_secs_f64()
                    - trace_apply_t.decode_secs
                    - trace_apply_t.gemm_secs())
                .max(0.0_f64);
                let gpu_tag = ky_apply_t.combined_gpu_tag(&trace_apply_t);
                emit_he_stage_timing(
                    "stage=trace",
                    trace_batches_done,
                    total_trace_batches,
                    train_maf_secs,
                    ky_apply_t.decode_secs + trace_apply_t.decode_secs,
                    ky_apply_t.xmul_secs + trace_apply_t.xmul_secs,
                    ky_apply_t.xtmul_secs + trace_apply_t.xtmul_secs,
                    trace_secs,
                    total_t0.elapsed().as_secs_f64(),
                    &gpu_tag,
                );
            }
        }
    } else {
        let mut b_start = 0usize;
        while b_start < trace_samples {
            let cur = (trace_samples - b_start).min(batch_cols);
            let include_y = fuse_y_with_probes && b_start == 0;
            let y_offset = usize::from(include_y);
            let cols_use = if use_fused_2bit {
                cur + y_offset
            } else {
                batch_cols
            };
            let probe_slice = &mut probe_batch[..n * cols_use];
            let kv_slice = &mut kv_batch[..n * cols_use];
            probe_slice.fill(0.0_f32);
            if include_y {
                for i in 0..n {
                    probe_slice[i * cols_use] = y_f32[i];
                }
            }
            for t in 0..cur {
                let probe_idx = b_start + t;
                let mut state =
                    splitmix64(seed ^ ((probe_idx as u64).wrapping_mul(0x517CC1B727220A95)));
                for i in 0..n {
                    state = splitmix64(state);
                    probe_slice[i * cols_use + (t + y_offset)] =
                        if (state & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                }
            }
            projector.project_mat_f32_in_place(probe_slice, cols_use, &mut proj_ws)?;
            kv_slice.fill(0.0_f32);
            if use_fused_2bit {
                apply_grm_to_mat_f32_fused_2bit_from_source(
                    source,
                    row_flip,
                    &row_stats.row_mean,
                    &row_stats.row_inv_sd,
                    sample_idx,
                    row_source_indices,
                    block_rows,
                    probe_slice,
                    cols_use,
                    m_scale,
                    pool,
                    if stage_timing {
                        Some(&mut trace_apply_t)
                    } else {
                        None
                    },
                    if include_y {
                        Some(&mut k_diag_sum_squares)
                    } else {
                        None
                    },
                    kv_slice,
                )?;
            } else {
                apply_grm_to_mat_f32_with_workspace_from_source(
                    source,
                    n_samples,
                    row_flip,
                    &row_stats.row_mean,
                    &row_stats.row_inv_sd,
                    sample_idx,
                    full_sample_fast,
                    row_source_indices,
                    block_rows,
                    probe_slice,
                    cols_use,
                    m_scale,
                    code4_lut,
                    pool,
                    &mut grm_ws,
                    if stage_timing {
                        Some(&mut trace_apply_t)
                    } else {
                        None
                    },
                    None,
                    kv_slice,
                )?;
            }
            if include_y {
                let mut y_ky_acc = 0.0_f64;
                for i in 0..n {
                    y_ky_acc += (y_f32[i] as f64) * (kv_slice[i * cols_use] as f64);
                }
                y_ky = y_ky_acc;
            }
            projector.project_mat_f32_in_place(kv_slice, cols_use, &mut proj_ws)?;

            for t in 0..cur {
                let col = t + y_offset;
                let mut trk_one = 0.0_f64;
                let mut trk2_one = 0.0_f64;
                for i in 0..n {
                    let z = probe_slice[i * cols_use + col] as f64;
                    let v = kv_slice[i * cols_use + col] as f64;
                    trk_one += z * v;
                    trk2_one += v * v;
                }
                tr_k_acc += trk_one;
                tr_k2_acc += trk2_one;
            }
            b_start += cur;
            trace_batches_done += 1;
            if stage_timing
                && ((trace_batches_done % stage_log_every) == 0
                    || trace_batches_done == total_trace_batches)
            {
                let trace_secs = (trace_t0.elapsed().as_secs_f64()
                    - trace_apply_t.decode_secs
                    - trace_apply_t.gemm_secs())
                .max(0.0_f64);
                let gpu_tag = ky_apply_t.combined_gpu_tag(&trace_apply_t);
                emit_he_stage_timing(
                    "stage=trace",
                    trace_batches_done,
                    total_trace_batches,
                    train_maf_secs,
                    ky_apply_t.decode_secs + trace_apply_t.decode_secs,
                    ky_apply_t.xmul_secs + trace_apply_t.xmul_secs,
                    ky_apply_t.xtmul_secs + trace_apply_t.xtmul_secs,
                    trace_secs,
                    total_t0.elapsed().as_secs_f64(),
                    &gpu_tag,
                );
            }
        }
    }
    if stage_timing && total_trace_batches == 0 {
        let gpu_tag = ky_apply_t.combined_gpu_tag(&trace_apply_t);
        emit_he_stage_timing(
            "stage=trace",
            0,
            0,
            train_maf_secs,
            ky_apply_t.decode_secs,
            ky_apply_t.xmul_secs,
            ky_apply_t.xtmul_secs,
            0.0,
            total_t0.elapsed().as_secs_f64(),
            &gpu_tag,
        );
    }
    let tr_k = if exact_trace_used {
        tr_k_acc
    } else {
        tr_k_acc / (trace_samples as f64)
    };
    let tr_k2 = if exact_trace_used {
        tr_k2_acc
    } else {
        tr_k2_acc / (trace_samples as f64)
    };
    if !(tr_k.is_finite() && tr_k > 0.0_f64) {
        return Err(format!(
            "estimated Tr(PKP) is invalid: {tr_k}. Try increasing trace_samples."
        ));
    }
    if !(tr_k2.is_finite() && tr_k2 > 0.0_f64) {
        return Err(format!(
            "estimated Tr((PKP)^2) is invalid: {tr_k2}. Try increasing trace_samples."
        ));
    }

    let tr_p = projector.tr_p();
    // Stochastic trace estimation can slightly undershoot the PSD lower bound.
    // Add a tiny floor to keep the 2x2 normal matrix strictly SPD for direct solve.
    let tr_k2_floor = (tr_k * tr_k) / tr_p + tr_p * 1e-6_f64;
    let tr_k2_solve = tr_k2.max(tr_k2_floor);
    if tr_k2_solve > tr_k2 * 1.05_f64 {
        return Err(format!(
            "Tr((PKP)^2) stochastic estimate violates PSD bound too much: raw={tr_k2}, adjusted={tr_k2_solve}. Increase trace_samples."
        ));
    }
    let a00 = tr_k2_solve;
    let a01 = tr_k;
    let a11 = tr_p;
    let b0 = y_ky;
    let b1 = y_y;
    let (sigma_unconstrained_g2, sigma_unconstrained_e2) = he_solve_2x2(a00, a01, a11, b0, b1)?;
    let (sigma_g2, sigma_e2, nnls_projected, boundary_status) = he_project_nnls_2x2(
        a00,
        a01,
        a11,
        b0,
        b1,
        sigma_unconstrained_g2,
        sigma_unconstrained_e2,
    );
    let rel_res = {
        let res0 = a00.mul_add(sigma_g2, a01 * sigma_e2) - b0;
        let res1 = a01.mul_add(sigma_g2, a11 * sigma_e2) - b1;
        let rhs_norm = (b0 * b0 + b1 * b1).sqrt().max(1e-20_f64);
        ((res0 * res0 + res1 * res1).sqrt()) / rhs_norm
    };
    let converged = rel_res.is_finite() && rel_res <= tol.max(1e-12_f64);
    // `sigma_g2` multiplies the actual GRM, whose mean diagonal need not be
    // exactly one after genotype filtering, missing-value imputation, or
    // non-HWE genotype frequencies. Convert its variance contribution to
    // phenotype scale before reporting PVE.
    let mean_k_diag = if m_scale.is_finite() && m_scale > 0.0_f32 && n > 0 {
        k_diag_sum_squares / (m_scale as f64 * n as f64)
    } else {
        f64::NAN
    };
    let h2 = {
        let var_g_pheno = sigma_g2 * mean_k_diag;
        let denom = var_g_pheno + sigma_e2;
        if var_g_pheno.is_finite() && var_g_pheno >= 0.0_f64 && denom.is_finite() && denom > 0.0_f64
        {
            var_g_pheno / denom
        } else {
            f64::NAN
        }
    };
    let lambda = if sigma_g2.is_finite() && sigma_g2 > 0.0_f64 {
        sigma_e2 / sigma_g2
    } else {
        f64::INFINITY
    };
    if stage_timing {
        let trace_secs = (trace_t0.elapsed().as_secs_f64()
            - trace_apply_t.decode_secs
            - trace_apply_t.gemm_secs())
        .max(0.0_f64);
        let gpu_tag = ky_apply_t.combined_gpu_tag(&trace_apply_t);
        emit_he_stage_timing(
            "final",
            trace_batches_done,
            total_trace_batches,
            train_maf_secs,
            ky_apply_t.decode_secs + trace_apply_t.decode_secs,
            ky_apply_t.xmul_secs + trace_apply_t.xmul_secs,
            ky_apply_t.xtmul_secs + trace_apply_t.xtmul_secs,
            trace_secs,
            total_t0.elapsed().as_secs_f64(),
            &gpu_tag,
        );
    }

    Ok(HePcgResult {
        sigma_g2,
        sigma_e2,
        h2,
        lambda,
        converged,
        iters: 1,
        rel_res,
        m_effective,
        tr_k,
        tr_p,
        tr_k2,
        tr_k2_solve,
        y_ky,
        y_y,
        nnls_projected,
        boundary_status,
        exact_trace_used,
    })
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    train_sample_indices,
    y_train,
    site_keep=None,
    trace_samples=32,
    trace_probe_batch=64,
    tol=1e-6_f64,
    max_iter=32,
    block_rows=4096,
    std_eps=1e-12_f64,
    use_train_maf=true,
    exact_trace_debug=false,
    exact_trace_max_n=256,
    threads=0,
    seed=20260512_u64,
    packed=None,
    packed_n_samples=0,
    maf=None,
    row_flip=None,
    row_source_indices=None,
    row_mean=None,
    row_inv_sd=None,
    grm_scale=None,
    x_cov=None,
    blas_threads=0,
    mmap_window_mb=None
))]
#[allow(unused_assignments)]
pub fn he_pcg_bed<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    y_train: PyReadonlyArray1<'py, f64>,
    site_keep: Option<PyReadonlyArray1<'py, bool>>,
    trace_samples: usize,
    trace_probe_batch: usize,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    exact_trace_debug: bool,
    exact_trace_max_n: usize,
    threads: usize,
    seed: u64,
    packed: Option<PyReadonlyArray2<'py, u8>>,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    grm_scale: Option<f64>,
    x_cov: Option<PyReadonlyArray2<'py, f64>>,
    blas_threads: usize,
    mmap_window_mb: Option<usize>,
) -> PyResult<(
    f64,
    f64,
    f64,
    bool,
    usize,
    f64,
    usize,
    f64,
    f64,
    f64,
    f64,
    f64,
)> {
    if trace_samples == 0 {
        return Err(PyRuntimeError::new_err("trace_samples must be > 0"));
    }
    if trace_probe_batch == 0 {
        return Err(PyRuntimeError::new_err("trace_probe_batch must be > 0"));
    }
    if max_iter == 0 {
        return Err(PyRuntimeError::new_err("max_iter must be > 0"));
    }
    if !(tol.is_finite() && tol > 0.0_f64) {
        return Err(PyRuntimeError::new_err("tol must be finite and > 0"));
    }
    if !(std_eps.is_finite() && std_eps > 0.0_f64) {
        return Err(PyRuntimeError::new_err("std_eps must be finite and > 0"));
    }

    let external_packed_requested = packed.is_some() || packed_n_samples > 0;
    let metadata_stream_requested = row_source_indices.is_some();
    let (row_mean_override, row_inv_sd_override): (Option<Vec<f32>>, Option<Vec<f32>>) =
        match (row_mean.as_ref(), row_inv_sd.as_ref()) {
            (Some(mean), Some(inv_sd)) => (
                Some(match crate::stats_common::array_standard_slice(mean) {
                    Ok(values) => values.to_vec(),
                    Err(_) => crate::stats_common::copy_array_standard_layout(&mean.as_array()),
                }),
                Some(match crate::stats_common::array_standard_slice(inv_sd) {
                    Ok(values) => values.to_vec(),
                    Err(_) => crate::stats_common::copy_array_standard_layout(&inv_sd.as_array()),
                }),
            ),
            (None, None) => (None, None),
            _ => {
                return Err(PyRuntimeError::new_err(
                    "row_mean and row_inv_sd must be provided together.",
                ));
            }
        };
    if grm_scale.is_some() && row_mean_override.is_none() {
        return Err(PyRuntimeError::new_err(
            "grm_scale requires row_mean and row_inv_sd overrides.",
        ));
    }
    if (row_mean_override.is_some() || grm_scale.is_some()) && !metadata_stream_requested {
        return Err(PyRuntimeError::new_err(
            "external row stats and grm_scale are supported only with metadata streaming inputs.",
        ));
    }
    if external_packed_requested && metadata_stream_requested {
        return Err(PyRuntimeError::new_err(
            "he_pcg_bed: provide either packed payload inputs or row_source_indices metadata streaming inputs, not both.",
        ));
    }
    if !external_packed_requested
        && !metadata_stream_requested
        && (maf.is_some() || row_flip.is_some())
    {
        return Err(PyRuntimeError::new_err(
            "he_pcg_bed: external maf/row_flip without packed payload requires row_source_indices for metadata streaming.",
        ));
    }

    let n_samples: usize;
    let mut eff_m = 0usize;
    let mut resident_bytes_per_snp = 0usize;
    let mut resident_packed_ro_opt: Option<PyReadonlyArray2<'py, u8>> = None;
    let mut resident_maf_full: Option<Vec<f32>> = None;
    let mut resident_row_flip_full: Option<Vec<bool>> = None;
    let mut packed_row_indices: Option<Vec<usize>> = None;
    let mut stream_row_source_indices: Option<Vec<usize>> = None;
    let mut stream_maf: Option<Vec<f32>> = None;
    let mut stream_row_flip: Option<Vec<bool>> = None;
    let mut loaded_packed_arr: Option<pyo3::Bound<'py, numpy::PyArray2<u8>>> = None;
    let mut loaded_maf_arr: Option<pyo3::Bound<'py, numpy::PyArray1<f32>>> = None;

    if external_packed_requested {
        let packed_ro = packed.ok_or_else(|| {
            PyRuntimeError::new_err("he_pcg_bed: packed payload path requires `packed` argument.")
        })?;
        let maf_ro = maf.ok_or_else(|| {
            PyRuntimeError::new_err("he_pcg_bed: packed payload path requires `maf` argument.")
        })?;
        let row_flip_ro = row_flip.ok_or_else(|| {
            PyRuntimeError::new_err("he_pcg_bed: packed payload path requires `row_flip` argument.")
        })?;
        if packed_n_samples == 0 {
            return Err(PyRuntimeError::new_err(
                "he_pcg_bed: packed payload path requires packed_n_samples > 0.",
            ));
        }
        n_samples = packed_n_samples;

        let packed_view = packed_ro.as_array();
        if packed_view.ndim() != 2 {
            return Err(PyRuntimeError::new_err(
                "packed BED payload must be 2D (m, bytes_per_snp).",
            ));
        }
        let m_total = packed_view.shape()[0];
        if m_total == 0 {
            return Err(PyRuntimeError::new_err("No SNP rows found in BED input."));
        }
        resident_bytes_per_snp = packed_view.shape()[1];
        let expected_bps = n_samples.div_ceil(4);
        if resident_bytes_per_snp != expected_bps {
            return Err(PyRuntimeError::new_err(format!(
                "packed second dimension mismatch: got {resident_bytes_per_snp}, expected {expected_bps}"
            )));
        }

        let maf_full: Vec<f32> = match crate::stats_common::array_standard_slice(&maf_ro) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&maf_ro.as_array()),
        };
        if maf_full.len() != m_total {
            return Err(PyRuntimeError::new_err(format!(
                "maf length mismatch: got {}, expected {m_total}",
                maf_full.len()
            )));
        }
        let row_flip_full: Vec<bool> = match crate::stats_common::array_standard_slice(&row_flip_ro)
        {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip_ro.as_array()),
        };
        if row_flip_full.len() != m_total {
            return Err(PyRuntimeError::new_err(format!(
                "row_flip length mismatch: got {}, expected {m_total}",
                row_flip_full.len()
            )));
        }

        eff_m = m_total;
        if let Some(mask) = site_keep {
            let mask_vec: Vec<bool> = match crate::stats_common::array_standard_slice(&mask) {
                Ok(s) => s.to_vec(),
                Err(_) => crate::stats_common::copy_array_standard_layout(&mask.as_array()),
            };
            if mask_vec.len() != m_total {
                return Err(PyRuntimeError::new_err(format!(
                    "site_keep length mismatch: got {}, expected {m_total}",
                    mask_vec.len()
                )));
            }
            let keep_idx: Vec<usize> = mask_vec
                .iter()
                .enumerate()
                .filter_map(|(i, &k)| if k { Some(i) } else { None })
                .collect();
            if keep_idx.is_empty() {
                return Err(PyRuntimeError::new_err(
                    "No SNPs remained after applying site_keep mask.",
                ));
            }
            let keep_is_identity = (keep_idx.len() == m_total)
                && keep_idx
                    .iter()
                    .enumerate()
                    .all(|(dst_row, &src_row)| dst_row == src_row);
            if !keep_is_identity {
                eff_m = keep_idx.len();
                let mut maf_subset = vec![0.0_f32; eff_m];
                let mut row_flip_subset = vec![false; eff_m];
                for (dst_row, &src_row) in keep_idx.iter().enumerate() {
                    maf_subset[dst_row] = maf_full[src_row];
                    row_flip_subset[dst_row] = row_flip_full[src_row];
                }
                resident_maf_full = Some(maf_subset);
                resident_row_flip_full = Some(row_flip_subset);
                packed_row_indices = Some(keep_idx);
            }
        }
        if resident_maf_full.is_none() {
            resident_maf_full = Some(maf_full);
            resident_row_flip_full = Some(row_flip_full);
        }
        resident_packed_ro_opt = Some(packed_ro);
    } else if metadata_stream_requested {
        if site_keep.is_some() {
            return Err(PyRuntimeError::new_err(
                "he_pcg_bed: metadata streaming path does not accept site_keep; subset rows via row_source_indices instead.",
            ));
        }
        n_samples = crate::gfcore::read_fam(&prefix)
            .map_err(map_err_string_to_py)?
            .len();
        if n_samples == 0 {
            return Err(PyRuntimeError::new_err("No samples found in BED input."));
        }

        let row_source_ro = row_source_indices
            .as_ref()
            .expect("row_source_indices must exist for metadata stream path");
        let row_source_vec_i64: Vec<i64> =
            match crate::stats_common::array_standard_slice(&row_source_ro) {
                Ok(s) => s.to_vec(),
                Err(_) => {
                    crate::stats_common::copy_array_standard_layout(&row_source_ro.as_array())
                }
            };
        if row_source_vec_i64.is_empty() {
            return Err(PyRuntimeError::new_err(
                "row_source_indices must not be empty for metadata streaming path.",
            ));
        }
        let mut row_source_vec = Vec::<usize>::with_capacity(row_source_vec_i64.len());
        for &idx in row_source_vec_i64.iter() {
            if idx < 0 {
                return Err(PyRuntimeError::new_err(
                    "row_source_indices must be non-negative.",
                ));
            }
            row_source_vec.push(idx as usize);
        }

        let maf_ro = maf.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("he_pcg_bed: metadata streaming path requires `maf` argument.")
        })?;
        let row_flip_ro = row_flip.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err(
                "he_pcg_bed: metadata streaming path requires `row_flip` argument.",
            )
        })?;
        let maf_vec: Vec<f32> = match crate::stats_common::array_standard_slice(&maf_ro) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&maf_ro.as_array()),
        };
        let row_flip_vec: Vec<bool> = match crate::stats_common::array_standard_slice(&row_flip_ro)
        {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip_ro.as_array()),
        };
        if maf_vec.len() != row_source_vec.len() || row_flip_vec.len() != row_source_vec.len() {
            return Err(PyRuntimeError::new_err(format!(
                "metadata length mismatch: row_source_indices={}, row_flip={}, row_maf={}",
                row_source_vec.len(),
                row_flip_vec.len(),
                maf_vec.len(),
            )));
        }
        eff_m = row_source_vec.len();
        stream_row_source_indices = Some(row_source_vec);
        stream_maf = Some(maf_vec);
        stream_row_flip = Some(row_flip_vec);
        if let (Some(mean), Some(inv_sd)) = (&row_mean_override, &row_inv_sd_override) {
            if mean.len() != eff_m || inv_sd.len() != eff_m {
                return Err(PyRuntimeError::new_err(format!(
                    "external row stats length mismatch: row_mean={}, row_inv_sd={}, expected={eff_m}",
                    mean.len(),
                    inv_sd.len(),
                )));
            }
        }
    } else {
        let (packed_arr, _miss_arr, maf_arr, _std_arr, n_samples_loaded) =
            crate::gfreader::load_bed_2bit_packed(py, prefix.clone())?;
        if n_samples_loaded == 0 {
            return Err(PyRuntimeError::new_err("No samples found in BED input."));
        }
        n_samples = n_samples_loaded;
        loaded_packed_arr = Some(packed_arr);
        loaded_maf_arr = Some(maf_arr);

        let packed_ro = loaded_packed_arr
            .as_ref()
            .expect("packed array must exist")
            .readonly();
        let packed_view = packed_ro.as_array();
        if packed_view.ndim() != 2 {
            return Err(PyRuntimeError::new_err(
                "packed BED payload must be 2D (m, bytes_per_snp).",
            ));
        }
        let m_total = packed_view.shape()[0];
        if m_total == 0 {
            return Err(PyRuntimeError::new_err("No SNP rows found in BED input."));
        }
        resident_bytes_per_snp = packed_view.shape()[1];
        let expected_bps = n_samples.div_ceil(4);
        if resident_bytes_per_snp != expected_bps {
            return Err(PyRuntimeError::new_err(format!(
                "packed second dimension mismatch: got {resident_bytes_per_snp}, expected {expected_bps}"
            )));
        }

        let maf_full: Vec<f32> = loaded_maf_arr
            .as_ref()
            .expect("maf array must exist")
            .readonly()
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|_| {
                loaded_maf_arr
                    .as_ref()
                    .expect("maf array must exist")
                    .readonly()
                    .as_array()
                    .iter()
                    .copied()
                    .collect()
            });
        let row_flip_full_arr = bed_packed_row_flip_mask(
            py,
            loaded_packed_arr
                .as_ref()
                .expect("packed array must exist")
                .readonly(),
            n_samples,
        )?;
        let row_flip_full: Vec<bool> = row_flip_full_arr
            .readonly()
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|_| {
                row_flip_full_arr
                    .readonly()
                    .as_array()
                    .iter()
                    .copied()
                    .collect()
            });

        eff_m = m_total;
        if let Some(mask) = site_keep {
            let mask_vec: Vec<bool> = match crate::stats_common::array_standard_slice(&mask) {
                Ok(s) => s.to_vec(),
                Err(_) => crate::stats_common::copy_array_standard_layout(&mask.as_array()),
            };
            if mask_vec.len() != m_total {
                return Err(PyRuntimeError::new_err(format!(
                    "site_keep length mismatch: got {}, expected {m_total}",
                    mask_vec.len()
                )));
            }
            let keep_idx: Vec<usize> = mask_vec
                .iter()
                .enumerate()
                .filter_map(|(i, &k)| if k { Some(i) } else { None })
                .collect();
            if keep_idx.is_empty() {
                return Err(PyRuntimeError::new_err(
                    "No SNPs remained after applying site_keep mask.",
                ));
            }
            let keep_is_identity = (keep_idx.len() == m_total)
                && keep_idx
                    .iter()
                    .enumerate()
                    .all(|(dst_row, &src_row)| dst_row == src_row);
            if !keep_is_identity {
                eff_m = keep_idx.len();
                let mut maf_subset = vec![0.0_f32; eff_m];
                let mut row_flip_subset = vec![false; eff_m];
                for (dst_row, &src_row) in keep_idx.iter().enumerate() {
                    maf_subset[dst_row] = maf_full[src_row];
                    row_flip_subset[dst_row] = row_flip_full[src_row];
                }
                resident_maf_full = Some(maf_subset);
                resident_row_flip_full = Some(row_flip_subset);
                packed_row_indices = Some(keep_idx);
            }
        }
        if resident_maf_full.is_none() {
            resident_maf_full = Some(maf_full);
            resident_row_flip_full = Some(row_flip_full);
        }
        resident_packed_ro_opt = Some(packed_ro);
    }

    let train_idx = parse_index_vec_i64(
        train_sample_indices.as_slice()?,
        n_samples,
        "train_sample_indices",
    )?;
    if train_idx.is_empty() {
        return Err(PyRuntimeError::new_err(
            "train_sample_indices must not be empty.",
        ));
    }
    let y_vec_f64: Vec<f64> = match crate::stats_common::array_standard_slice(&y_train) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&y_train.as_array()),
    };
    if y_vec_f64.len() != train_idx.len() {
        return Err(PyRuntimeError::new_err(format!(
            "y_train length mismatch: got {}, expected {}",
            y_vec_f64.len(),
            train_idx.len()
        )));
    }
    if y_vec_f64.iter().any(|v| !v.is_finite()) {
        return Err(PyRuntimeError::new_err(
            "y_train contains non-finite values.",
        ));
    }

    let (x_cov_train, p_cov): (Option<Vec<f64>>, usize) = if let Some(x_cov_ro) = x_cov {
        let x_arr = x_cov_ro.as_array();
        if x_arr.ndim() != 2 {
            return Err(PyRuntimeError::new_err("x_cov must be 2D (n, p_cov)"));
        }
        let rows = x_arr.shape()[0];
        let p = x_arr.shape()[1];
        if p == 0 {
            return Err(PyRuntimeError::new_err(
                "x_cov must have at least one column",
            ));
        }
        let x_flat: Cow<[f64]> = match crate::stats_common::array_standard_slice(&x_cov_ro) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&x_arr)),
        };
        if rows == n_samples {
            let mut out = vec![0.0_f64; train_idx.len() * p];
            for (ri, &sid) in train_idx.iter().enumerate() {
                let src = &x_flat[sid * p..(sid + 1) * p];
                out[ri * p..(ri + 1) * p].copy_from_slice(src);
            }
            (Some(out), p)
        } else if rows == train_idx.len() {
            (Some(x_flat.as_ref().to_vec()), p)
        } else {
            return Err(PyRuntimeError::new_err(format!(
                "x_cov rows mismatch: got {rows}, expected either n_samples={n_samples} or n_train={}",
                train_idx.len()
            )));
        }
    } else {
        (None, 0usize)
    };

    let pool_owned = get_cached_pool(threads)?;
    let pool_ref = pool_owned.as_ref();
    let he_res = if metadata_stream_requested {
        let prefix_owned = prefix;
        let row_source_keep = stream_row_source_indices
            .take()
            .expect("stream row source indices must exist");
        let maf_keep = stream_maf.take().expect("stream maf must exist");
        let row_flip_keep = stream_row_flip.take().expect("stream row_flip must exist");
        let row_mean_keep = row_mean_override;
        let row_inv_sd_keep = row_inv_sd_override;
        let grm_scale_keep = grm_scale;
        py.detach(move || {
            let blas_threads_effective = if blas_threads > 0 {
                blas_threads.max(1)
            } else if threads > 0 {
                threads.max(1)
            } else {
                0
            };
            let _blas_guard = if blas_threads_effective > 0 {
                Some(OpenBlasThreadGuard::enter(blas_threads_effective))
            } else {
                None
            };
            he_variance_components_meta_stream_with_covariates(
                &prefix_owned,
                row_source_keep.as_slice(),
                row_flip_keep.as_slice(),
                maf_keep.as_slice(),
                &train_idx,
                &y_vec_f64,
                x_cov_train.as_deref(),
                p_cov,
                trace_samples,
                trace_probe_batch,
                block_rows,
                std_eps,
                use_train_maf,
                max_iter,
                tol,
                seed,
                exact_trace_debug,
                exact_trace_max_n,
                mmap_window_mb,
                pool_ref,
                row_mean_keep.as_deref(),
                row_inv_sd_keep.as_deref(),
                grm_scale_keep,
            )
        })
    } else {
        let resident_packed_ro = resident_packed_ro_opt
            .take()
            .expect("packed payload must exist");
        let packed_view = resident_packed_ro.as_array();
        let packed_flat: Cow<[u8]> =
            match crate::stats_common::array_standard_slice(&resident_packed_ro) {
                Ok(s) => Cow::Borrowed(s),
                Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(
                    &packed_view,
                )),
            };
        let maf_keep = resident_maf_full.take().expect("maf metadata must exist");
        let row_flip_keep = resident_row_flip_full
            .take()
            .expect("row_flip metadata must exist");
        py.detach(move || {
            let blas_threads_effective = if blas_threads > 0 {
                blas_threads.max(1)
            } else if threads > 0 {
                threads.max(1)
            } else {
                0
            };
            let _blas_guard = if blas_threads_effective > 0 {
                Some(OpenBlasThreadGuard::enter(blas_threads_effective))
            } else {
                None
            };
            he_variance_components_packed_with_covariates(
                packed_flat.as_ref(),
                resident_bytes_per_snp,
                n_samples,
                row_flip_keep.as_slice(),
                maf_keep.as_slice(),
                &train_idx,
                packed_row_indices.as_deref(),
                &y_vec_f64,
                x_cov_train.as_deref(),
                p_cov,
                trace_samples,
                trace_probe_batch,
                block_rows,
                std_eps,
                use_train_maf,
                max_iter,
                tol,
                seed,
                exact_trace_debug,
                exact_trace_max_n,
                pool_ref,
            )
        })
    }
    .map_err(map_err_string_to_py)?;

    Ok((
        he_res.sigma_g2,
        he_res.sigma_e2,
        he_res.h2,
        he_res.converged,
        he_res.iters,
        he_res.rel_res,
        he_res.m_effective.min(eff_m),
        he_res.tr_k2,
        he_res.y_ky,
        he_res.y_y,
        he_res.lambda,
        he_res.tr_k2_solve,
    ))
}

/// Multi-trait shared Haseman-Elston variance component estimator.
///
/// All traits in `y_traits` MUST share the exact same `sample_idx`, genotype standardization,
/// covariates, and kernel definition. Random probes (`Tr(PKP)` and `Tr((PKP)^2)`) and genotype
/// streaming passes are shared across all traits, while each trait solves its own 2x2 HE system.
#[allow(clippy::too_many_arguments)]
fn he_variance_components_batch_with_source_mode(
    source: &mut HeGrmSource<'_>,
    n_samples: usize,
    row_flip: &[bool],
    row_maf: &[f32],
    sample_idx: &[usize],
    row_source_indices: Option<&[usize]>,
    y_traits: &[&[f64]],
    x_cov: Option<&[f64]>,
    p_cov: usize,
    trace_samples: usize,
    trace_probe_batch: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    max_iter: usize,
    tol: f64,
    seed: u64,
    exact_trace_debug: bool,
    exact_trace_max_n: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
    row_mean_override: Option<&[f32]>,
    row_inv_sd_override: Option<&[f32]>,
    grm_scale_override: Option<f64>,
    use_fused_2bit: bool,
) -> Result<Vec<HePcgResult>, String> {
    if y_traits.is_empty() {
        return Ok(Vec::new());
    }
    if y_traits.len() == 1 {
        return Ok(vec![he_variance_components_with_source_mode(
            source,
            n_samples,
            row_flip,
            row_maf,
            sample_idx,
            row_source_indices,
            y_traits[0],
            x_cov,
            p_cov,
            trace_samples,
            trace_probe_batch,
            block_rows,
            std_eps,
            use_train_maf,
            max_iter,
            tol,
            seed,
            exact_trace_debug,
            exact_trace_max_n,
            pool,
            row_mean_override,
            row_inv_sd_override,
            grm_scale_override,
            use_fused_2bit,
        )?]);
    }
    let _he_cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter_if_none();
    if n_samples == 0 {
        return Err("n_samples must be > 0".to_string());
    }
    let m = row_flip.len();
    if m == 0 {
        return Err("SNP row count must be > 0".to_string());
    }
    if row_maf.len() != m {
        return Err(format!(
            "row_maf length mismatch: got {}, expected {m}",
            row_maf.len()
        ));
    }
    if let Some(row_idx) = row_source_indices {
        if row_idx.len() != m {
            return Err(format!(
                "row source index length mismatch: got {}, expected {m}",
                row_idx.len()
            ));
        }
        if row_idx.iter().any(|&idx| idx >= source.total_rows()) {
            return Err("row source index out of bounds".to_string());
        }
    } else if source.total_rows() < m {
        return Err("source row count mismatch".to_string());
    } else if matches!(source, HeGrmSource::Resident { .. }) && source.total_rows() != m {
        return Err("resident packed payload size mismatch".to_string());
    }
    if sample_idx.is_empty() {
        return Err("sample_idx must not be empty".to_string());
    }
    let n = sample_idx.len();
    let n_traits = y_traits.len();
    for (ti, y) in y_traits.iter().enumerate() {
        if y.len() != n {
            return Err(format!(
                "y_traits[{ti}] length mismatch: got {}, expected {n}",
                y.len()
            ));
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(format!("y_traits[{ti}] contains non-finite values"));
        }
    }
    if x_cov.is_none() && p_cov != 0 {
        return Err("p_cov > 0 but x_cov is None".to_string());
    }
    if x_cov.is_some() && p_cov == 0 {
        return Err("x_cov provided but p_cov == 0".to_string());
    }
    if trace_samples == 0 {
        return Err("trace_samples must be > 0".to_string());
    }
    if trace_probe_batch == 0 {
        return Err("trace_probe_batch must be > 0".to_string());
    }
    if !(std_eps.is_finite() && std_eps > 0.0_f64) {
        return Err("std_eps must be finite and > 0".to_string());
    }
    if row_mean_override.is_some() != row_inv_sd_override.is_some() {
        return Err("row_mean and row_inv_sd overrides must be provided together".to_string());
    }
    if let Some(scale) = grm_scale_override {
        if !(scale.is_finite() && scale > 0.0) {
            return Err("grm_scale override must be finite and > 0".to_string());
        }
        if row_mean_override.is_none() {
            return Err("grm_scale override requires row_mean/row_inv_sd overrides".to_string());
        }
    }
    if max_iter == 0 {
        return Err("max_iter must be > 0".to_string());
    }
    if !(tol.is_finite() && tol > 0.0_f64) {
        return Err("tol must be finite and > 0".to_string());
    }

    let std_eps32 = std_eps.max(1e-12_f64) as f32;
    let row_stats = if let (Some(mean), Some(inv_sd)) = (row_mean_override, row_inv_sd_override) {
        if mean.len() != m || inv_sd.len() != m {
            return Err(format!(
                "external row stats length mismatch: row_mean={}, row_inv_sd={}, expected={m}",
                mean.len(),
                inv_sd.len()
            ));
        }
        if mean.iter().any(|value| !value.is_finite())
            || inv_sd
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0_f32)
        {
            return Err(
                "external row stats must be finite and row_inv_sd non-negative".to_string(),
            );
        }
        RowStdStats {
            row_mean: mean.to_vec(),
            row_inv_sd: inv_sd.to_vec(),
            m_effective: inv_sd.iter().filter(|&&value| value > 0.0_f32).count(),
            sample_diag_sum: None,
        }
    } else {
        build_row_standardization_stats_from_source(
            source,
            row_flip,
            row_maf,
            sample_idx,
            row_source_indices,
            block_rows,
            std_eps32,
            use_train_maf,
            false,
            pool,
        )?
    };
    let m_effective = row_stats.m_effective;
    if m_effective == 0 {
        return Err("No effective SNPs after std_eps filtering".to_string());
    }

    let full_sample_fast = is_identity_indices(sample_idx, n_samples);
    let m_scale = grm_scale_override.unwrap_or(m_effective as f64) as f32;
    let projector = CovariateProjector::from_optional_covariates(n, x_cov, p_cov)?;
    let mut proj_ws = ProjectionWorkspace::new(projector.p);
    let mut y_f32_list: Vec<Vec<f32>> = Vec::with_capacity(n_traits);
    let mut y_y_list: Vec<f64> = Vec::with_capacity(n_traits);
    for y in y_traits {
        let mut y_proj = y.to_vec();
        projector.project_vec_f64_in_place(&mut y_proj, &mut proj_ws)?;
        let y_f32: Vec<f32> = y_proj.iter().map(|v| *v as f32).collect();
        let y_y = dot_f32_f64(&y_f32, &y_f32);
        y_f32_list.push(y_f32);
        y_y_list.push(y_y);
    }

    let code4_lut = &packed_byte_lut().code4;
    let mut grm_ws = GrmApplyWorkspace::new();
    let mut k_diag_sum_squares = 0.0_f64;
    let mut k_diag_computed = false;
    let exact_trace_used = exact_trace_debug && n <= exact_trace_max_n.max(1);
    let batch_cols = trace_probe_batch.max(1);
    let mut probe_batch = vec![0.0_f32; n.saturating_mul(batch_cols)];
    let mut kv_batch = vec![0.0_f32; n.saturating_mul(batch_cols)];
    let mut y_ky_list = vec![0.0_f64; n_traits];
    let mut tr_k_acc = 0.0_f64;
    let mut tr_k2_acc = 0.0_f64;

    if use_fused_2bit && !exact_trace_used {
        // Unified streaming queue: pack trait phenotypes + random probes into `<= batch_cols`
        // column batches so phenotypes and Hutchinson probes share the exact same BED passes.
        let mut y_cursor = 0usize;
        let mut p_cursor = 0usize;
        while y_cursor < n_traits || p_cursor < trace_samples {
            let y_take = (n_traits - y_cursor).min(batch_cols);
            let p_take = (trace_samples - p_cursor).min(batch_cols.saturating_sub(y_take));
            let cols_use = y_take + p_take;
            let probe_slice = &mut probe_batch[..n * cols_use];
            let kv_slice = &mut kv_batch[..n * cols_use];
            probe_slice.fill(0.0_f32);
            for yt in 0..y_take {
                let src = &y_f32_list[y_cursor + yt];
                for i in 0..n {
                    probe_slice[i * cols_use + yt] = src[i];
                }
            }
            for pt in 0..p_take {
                let probe_idx = p_cursor + pt;
                let mut state =
                    splitmix64(seed ^ ((probe_idx as u64).wrapping_mul(0x517CC1B727220A95)));
                for i in 0..n {
                    state = splitmix64(state);
                    probe_slice[i * cols_use + (y_take + pt)] =
                        if (state & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                }
            }
            projector.project_mat_f32_in_place(probe_slice, cols_use, &mut proj_ws)?;
            kv_slice.fill(0.0_f32);
            let diag_target = if !k_diag_computed {
                k_diag_computed = true;
                Some(&mut k_diag_sum_squares)
            } else {
                None
            };
            apply_grm_to_mat_f32_fused_2bit_from_source(
                source,
                row_flip,
                &row_stats.row_mean,
                &row_stats.row_inv_sd,
                sample_idx,
                row_source_indices,
                block_rows,
                probe_slice,
                cols_use,
                m_scale,
                pool,
                None,
                diag_target,
                kv_slice,
            )?;
            for yt in 0..y_take {
                let src = &y_f32_list[y_cursor + yt];
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += (src[i] as f64) * (kv_slice[i * cols_use + yt] as f64);
                }
                y_ky_list[y_cursor + yt] = acc;
            }
            if p_take > 0 {
                projector.project_mat_f32_in_place(kv_slice, cols_use, &mut proj_ws)?;
                for pt in 0..p_take {
                    let col = y_take + pt;
                    let mut trk_one = 0.0_f64;
                    let mut trk2_one = 0.0_f64;
                    for i in 0..n {
                        let z = probe_slice[i * cols_use + col] as f64;
                        let v = kv_slice[i * cols_use + col] as f64;
                        trk_one += z * v;
                        trk2_one += v * v;
                    }
                    tr_k_acc += trk_one;
                    tr_k2_acc += trk2_one;
                }
            }
            y_cursor += y_take;
            p_cursor += p_take;
        }
    } else {
        // Step A: batch-apply K to all trait phenotypes.
        let mut y_cursor = 0usize;
        while y_cursor < n_traits {
            let y_take = (n_traits - y_cursor).min(batch_cols);
            let cols_use = if use_fused_2bit { y_take } else { batch_cols };
            let probe_slice = &mut probe_batch[..n * cols_use];
            let kv_slice = &mut kv_batch[..n * cols_use];
            probe_slice.fill(0.0_f32);
            for yt in 0..y_take {
                let src = &y_f32_list[y_cursor + yt];
                for i in 0..n {
                    probe_slice[i * cols_use + yt] = src[i];
                }
            }
            kv_slice.fill(0.0_f32);
            let diag_target = if !k_diag_computed {
                k_diag_computed = true;
                Some(&mut k_diag_sum_squares)
            } else {
                None
            };
            if use_fused_2bit {
                apply_grm_to_mat_f32_fused_2bit_from_source(
                    source,
                    row_flip,
                    &row_stats.row_mean,
                    &row_stats.row_inv_sd,
                    sample_idx,
                    row_source_indices,
                    block_rows,
                    probe_slice,
                    cols_use,
                    m_scale,
                    pool,
                    None,
                    diag_target,
                    kv_slice,
                )?;
            } else {
                apply_grm_to_mat_f32_with_workspace_from_source(
                    source,
                    n_samples,
                    row_flip,
                    &row_stats.row_mean,
                    &row_stats.row_inv_sd,
                    sample_idx,
                    full_sample_fast,
                    row_source_indices,
                    block_rows,
                    probe_slice,
                    cols_use,
                    m_scale,
                    code4_lut,
                    pool,
                    &mut grm_ws,
                    None,
                    diag_target,
                    kv_slice,
                )?;
            }
            for yt in 0..y_take {
                let src = &y_f32_list[y_cursor + yt];
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += (src[i] as f64) * (kv_slice[i * cols_use + yt] as f64);
                }
                y_ky_list[y_cursor + yt] = acc;
            }
            y_cursor += y_take;
        }
        // Step B: shared trace estimation (exact or random probes).
        if exact_trace_used {
            let mut col_start = 0usize;
            while col_start < n {
                let cur = (n - col_start).min(batch_cols);
                probe_batch.fill(0.0_f32);
                for t in 0..cur {
                    probe_batch[(col_start + t) * batch_cols + t] = 1.0_f32;
                }
                projector.project_mat_f32_in_place(&mut probe_batch, batch_cols, &mut proj_ws)?;
                kv_batch.fill(0.0_f32);
                if use_fused_2bit {
                    apply_grm_to_mat_f32_fused_2bit_from_source(
                        source,
                        row_flip,
                        &row_stats.row_mean,
                        &row_stats.row_inv_sd,
                        sample_idx,
                        row_source_indices,
                        block_rows,
                        &probe_batch,
                        batch_cols,
                        m_scale,
                        pool,
                        None,
                        None,
                        &mut kv_batch,
                    )?;
                } else {
                    apply_grm_to_mat_f32_with_workspace_from_source(
                        source,
                        n_samples,
                        row_flip,
                        &row_stats.row_mean,
                        &row_stats.row_inv_sd,
                        sample_idx,
                        full_sample_fast,
                        row_source_indices,
                        block_rows,
                        &probe_batch,
                        batch_cols,
                        m_scale,
                        code4_lut,
                        pool,
                        &mut grm_ws,
                        None,
                        None,
                        &mut kv_batch,
                    )?;
                }
                projector.project_mat_f32_in_place(&mut kv_batch, batch_cols, &mut proj_ws)?;
                for t in 0..cur {
                    let mut trk_one = 0.0_f64;
                    let mut trk2_one = 0.0_f64;
                    for i in 0..n {
                        let z = probe_batch[i * batch_cols + t] as f64;
                        let v = kv_batch[i * batch_cols + t] as f64;
                        trk_one += z * v;
                        trk2_one += v * v;
                    }
                    tr_k_acc += trk_one;
                    tr_k2_acc += trk2_one;
                }
                col_start += cur;
            }
        } else {
            let mut b_start = 0usize;
            while b_start < trace_samples {
                let cur = (trace_samples - b_start).min(batch_cols);
                probe_batch.fill(0.0_f32);
                for t in 0..cur {
                    let probe_idx = b_start + t;
                    let mut state =
                        splitmix64(seed ^ ((probe_idx as u64).wrapping_mul(0x517CC1B727220A95)));
                    for i in 0..n {
                        state = splitmix64(state);
                        probe_batch[i * batch_cols + t] =
                            if (state & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                    }
                }
                projector.project_mat_f32_in_place(&mut probe_batch, batch_cols, &mut proj_ws)?;
                kv_batch.fill(0.0_f32);
                apply_grm_to_mat_f32_with_workspace_from_source(
                    source,
                    n_samples,
                    row_flip,
                    &row_stats.row_mean,
                    &row_stats.row_inv_sd,
                    sample_idx,
                    full_sample_fast,
                    row_source_indices,
                    block_rows,
                    &probe_batch,
                    batch_cols,
                    m_scale,
                    code4_lut,
                    pool,
                    &mut grm_ws,
                    None,
                    None,
                    &mut kv_batch,
                )?;
                projector.project_mat_f32_in_place(&mut kv_batch, batch_cols, &mut proj_ws)?;
                for t in 0..cur {
                    let mut trk_one = 0.0_f64;
                    let mut trk2_one = 0.0_f64;
                    for i in 0..n {
                        let z = probe_batch[i * batch_cols + t] as f64;
                        let v = kv_batch[i * batch_cols + t] as f64;
                        trk_one += z * v;
                        trk2_one += v * v;
                    }
                    tr_k_acc += trk_one;
                    tr_k2_acc += trk2_one;
                }
                b_start += cur;
            }
        }
    }

    let tr_k = if exact_trace_used {
        tr_k_acc
    } else {
        tr_k_acc / (trace_samples as f64)
    };
    let tr_k2 = if exact_trace_used {
        tr_k2_acc
    } else {
        tr_k2_acc / (trace_samples as f64)
    };
    if !(tr_k.is_finite() && tr_k > 0.0_f64) {
        return Err(format!(
            "estimated Tr(PKP) is invalid: {tr_k}. Try increasing trace_samples."
        ));
    }
    if !(tr_k2.is_finite() && tr_k2 > 0.0_f64) {
        return Err(format!(
            "estimated Tr((PKP)^2) is invalid: {tr_k2}. Try increasing trace_samples."
        ));
    }
    let tr_p = projector.tr_p();
    let tr_k2_floor = (tr_k * tr_k) / tr_p + tr_p * 1e-6_f64;
    let tr_k2_solve = tr_k2.max(tr_k2_floor);
    if tr_k2_solve > tr_k2 * 1.05_f64 {
        return Err(format!(
            "Tr((PKP)^2) stochastic estimate violates PSD bound too much: raw={tr_k2}, adjusted={tr_k2_solve}. Increase trace_samples."
        ));
    }
    let a00 = tr_k2_solve;
    let a01 = tr_k;
    let a11 = tr_p;
    let mean_k_diag = if m_scale.is_finite() && m_scale > 0.0_f32 && n > 0 {
        k_diag_sum_squares / (m_scale as f64 * n as f64)
    } else {
        f64::NAN
    };

    let mut results = Vec::with_capacity(n_traits);
    for ti in 0..n_traits {
        let b0 = y_ky_list[ti];
        let b1 = y_y_list[ti];
        let (sigma_unconstrained_g2, sigma_unconstrained_e2) = he_solve_2x2(a00, a01, a11, b0, b1)?;
        let (sigma_g2, sigma_e2, nnls_projected, boundary_status) = he_project_nnls_2x2(
            a00,
            a01,
            a11,
            b0,
            b1,
            sigma_unconstrained_g2,
            sigma_unconstrained_e2,
        );
        let rel_res = {
            let res0 = a00.mul_add(sigma_g2, a01 * sigma_e2) - b0;
            let res1 = a01.mul_add(sigma_g2, a11 * sigma_e2) - b1;
            let rhs_norm = (b0 * b0 + b1 * b1).sqrt().max(1e-20_f64);
            ((res0 * res0 + res1 * res1).sqrt()) / rhs_norm
        };
        let converged = rel_res.is_finite() && rel_res <= tol.max(1e-12_f64);
        let h2 = {
            let var_g_pheno = sigma_g2 * mean_k_diag;
            let denom = var_g_pheno + sigma_e2;
            if var_g_pheno.is_finite()
                && var_g_pheno >= 0.0_f64
                && denom.is_finite()
                && denom > 0.0_f64
            {
                var_g_pheno / denom
            } else {
                f64::NAN
            }
        };
        let lambda = if sigma_g2.is_finite() && sigma_g2 > 0.0_f64 {
            sigma_e2 / sigma_g2
        } else {
            f64::INFINITY
        };
        results.push(HePcgResult {
            tr_k,
            tr_p,
            exact_trace_used,
            sigma_g2,
            sigma_e2,
            h2,
            converged,
            iters: 1,
            rel_res,
            m_effective,
            tr_k2,
            y_ky: b0,
            y_y: b1,
            lambda,
            tr_k2_solve,
            nnls_projected,
            boundary_status,
        });
    }
    Ok(results)
}


#[pyfunction]
#[pyo3(signature = (
    prefix,
    train_sample_indices,
    y_trains,
    trace_samples=32,
    trace_probe_batch=64,
    tol=1e-6_f64,
    max_iter=32,
    block_rows=4096,
    std_eps=1e-12_f64,
    use_train_maf=true,
    exact_trace_debug=false,
    exact_trace_max_n=256,
    threads=0,
    seed=20260512_u64,
    maf=None,
    row_flip=None,
    row_source_indices=None,
    row_mean=None,
    row_inv_sd=None,
    grm_scale=None,
    x_cov=None,
    blas_threads=0,
    mmap_window_mb=None
))]
#[allow(clippy::too_many_arguments)]
pub fn he_pcg_bed_batch<'py>(
    py: Python<'py>,
    prefix: String,
    train_sample_indices: PyReadonlyArray1<'py, i64>,
    y_trains: PyReadonlyArray2<'py, f64>,
    trace_samples: usize,
    trace_probe_batch: usize,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    exact_trace_debug: bool,
    exact_trace_max_n: usize,
    threads: usize,
    seed: u64,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_source_indices: Option<PyReadonlyArray1<'py, i64>>,
    row_mean: Option<PyReadonlyArray1<'py, f32>>,
    row_inv_sd: Option<PyReadonlyArray1<'py, f32>>,
    grm_scale: Option<f64>,
    x_cov: Option<PyReadonlyArray2<'py, f64>>,
    blas_threads: usize,
    mmap_window_mb: Option<usize>,
) -> PyResult<Vec<(
    f64,
    f64,
    f64,
    bool,
    usize,
    f64,
    usize,
    f64,
    f64,
    f64,
    f64,
    f64,
)>> {
    let y_view = y_trains.as_array();
    let (n_traits, n_y_cols) = (y_view.nrows(), y_view.ncols());
    if n_traits == 0 {
        return Ok(Vec::new());
    }
    let train_idx_i64: Vec<i64> = match crate::stats_common::array_standard_slice(&train_sample_indices) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&train_sample_indices.as_array()),
    };
    if train_idx_i64.len() != n_y_cols {
        return Err(PyRuntimeError::new_err(format!(
            "he_pcg_bed_batch: y_trains ncols={} does not match train_sample_indices len={}",
            n_y_cols,
            train_idx_i64.len()
        )));
    }
    let n_samples = crate::gfcore::read_fam(&prefix)
        .map_err(map_err_string_to_py)?
        .len();
    if n_samples == 0 {
        return Err(PyRuntimeError::new_err("No samples found in BED input."));
    }
    let mut train_idx = Vec::<usize>::with_capacity(train_idx_i64.len());
    for &sid in &train_idx_i64 {
        if sid < 0 || (sid as usize) >= n_samples {
            return Err(PyRuntimeError::new_err(format!(
                "he_pcg_bed_batch: train_sample_indices out of range: {sid} (n_samples={n_samples})"
            )));
        }
        train_idx.push(sid as usize);
    }
    let row_source_ro = row_source_indices.as_ref().ok_or_else(|| {
        PyRuntimeError::new_err("he_pcg_bed_batch requires row_source_indices.")
    })?;
    let row_source_i64: Vec<i64> = match crate::stats_common::array_standard_slice(row_source_ro) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_source_ro.as_array()),
    };
    let mut row_source_vec = Vec::<usize>::with_capacity(row_source_i64.len());
    for &idx in &row_source_i64 {
        if idx < 0 {
            return Err(PyRuntimeError::new_err("row_source_indices must be non-negative."));
        }
        row_source_vec.push(idx as usize);
    }
    let eff_m = row_source_vec.len();
    let maf_ro = maf.as_ref().ok_or_else(|| PyRuntimeError::new_err("he_pcg_bed_batch requires maf."))?;
    let row_flip_ro = row_flip.as_ref().ok_or_else(|| PyRuntimeError::new_err("he_pcg_bed_batch requires row_flip."))?;
    let maf_vec: Vec<f32> = match crate::stats_common::array_standard_slice(maf_ro) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&maf_ro.as_array()),
    };
    let row_flip_vec: Vec<bool> = match crate::stats_common::array_standard_slice(row_flip_ro) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip_ro.as_array()),
    };
    let (row_mean_override, row_inv_sd_override): (Option<Vec<f32>>, Option<Vec<f32>>) =
        match (row_mean.as_ref(), row_inv_sd.as_ref()) {
            (Some(mean), Some(inv_sd)) => (
                Some(match crate::stats_common::array_standard_slice(mean) {
                    Ok(v) => v.to_vec(),
                    Err(_) => crate::stats_common::copy_array_standard_layout(&mean.as_array()),
                }),
                Some(match crate::stats_common::array_standard_slice(inv_sd) {
                    Ok(v) => v.to_vec(),
                    Err(_) => crate::stats_common::copy_array_standard_layout(&inv_sd.as_array()),
                }),
            ),
            (None, None) => (None, None),
            _ => {
                return Err(PyRuntimeError::new_err(
                    "he_pcg_bed_batch: row_mean and row_inv_sd must be provided together.",
                ));
            }
        };
    let y_flat: Vec<f64> = match crate::stats_common::array_standard_slice(&y_trains) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&y_view),
    };
    let (x_cov_train, p_cov): (Option<Vec<f64>>, usize) = if let Some(x_ro) = x_cov {
        let xv = x_ro.as_array();
        let (rows, p) = (xv.nrows(), xv.ncols());
        let xf: Cow<[f64]> = match crate::stats_common::array_standard_slice(&x_ro) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => Cow::Owned(crate::stats_common::copy_array_standard_layout(&xv)),
        };
        if rows == n_samples {
            let mut out = vec![0.0_f64; train_idx.len() * p];
            for (ri, &sid) in train_idx.iter().enumerate() {
                out[ri * p..(ri + 1) * p].copy_from_slice(&xf[sid * p..(sid + 1) * p]);
            }
            (Some(out), p)
        } else if rows == train_idx.len() {
            (Some(xf.as_ref().to_vec()), p)
        } else {
            return Err(PyRuntimeError::new_err(format!(
                "x_cov rows mismatch: got {rows}, expected n_samples={n_samples} or n_train={}",
                train_idx.len()
            )));
        }
    } else {
        (None, 0usize)
    };

    let pool_owned = get_cached_pool(threads)?;
    let pool_ref = pool_owned.as_ref();
    let he_results = py
        .detach(move || {
            let blas_threads_effective = if blas_threads > 0 {
                blas_threads.max(1)
            } else if threads > 0 {
                threads.max(1)
            } else {
                0
            };
            let _blas_guard = if blas_threads_effective > 0 {
                Some(OpenBlasThreadGuard::enter(blas_threads_effective))
            } else {
                None
            };
            let bytes_per_snp = n_samples.div_ceil(4);
            let window_rows = if he_fused_2bit_enabled() {
                he_fused_2bit_packed_row_step(block_rows, bytes_per_snp, row_source_vec.len())
            } else {
                block_rows
            };
            let window_mb = he_stream_window_mb(window_rows, bytes_per_snp, mmap_window_mb);
            let matrix = WindowedBedMatrix::open_pread(&prefix, window_mb)?;
            let mut source = HeGrmSource::Windowed {
                matrix,
                bytes_per_snp,
            };
            let y_slices: Vec<&[f64]> = (0..n_traits)
                .map(|t| &y_flat[t * n_y_cols..(t + 1) * n_y_cols])
                .collect();
            he_variance_components_batch_with_source_mode(
                &mut source,
                n_samples,
                row_flip_vec.as_slice(),
                maf_vec.as_slice(),
                &train_idx,
                Some(row_source_vec.as_slice()),
                &y_slices,
                x_cov_train.as_deref(),
                p_cov,
                trace_samples,
                trace_probe_batch,
                block_rows,
                std_eps,
                use_train_maf,
                max_iter,
                tol,
                seed,
                exact_trace_debug,
                exact_trace_max_n,
                pool_ref,
                row_mean_override.as_deref(),
                row_inv_sd_override.as_deref(),
                grm_scale,
                he_fused_2bit_enabled(),
            )
        })
        .map_err(map_err_string_to_py)?;

    Ok(he_results
        .into_iter()
        .map(|he_res| {
            (
                he_res.sigma_g2,
                he_res.sigma_e2,
                he_res.h2,
                he_res.converged,
                he_res.iters,
                he_res.rel_res,
                he_res.m_effective.min(eff_m),
                he_res.tr_k2,
                he_res.y_ky,
                he_res.y_y,
                he_res.lambda,
                he_res.tr_k2_solve,
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_packed_bed(n_samples: usize, m_total: usize) -> (Vec<u8>, usize) {
        let bps = n_samples.div_ceil(4);
        let mut packed = vec![0u8; m_total * bps];
        for m in 0..m_total {
            let flip_bias = (m % 3) == 0;
            for b in 0..bps {
                let mut byte = 0u8;
                for k in 0..4 {
                    let s = b * 4 + k;
                    let code = if s < n_samples {
                        let h = (m * 29 + s * 13 + (m ^ s)) % 10;
                        if flip_bias {
                            match h {
                                0..=5 => 0b11,
                                6 | 7 => 0b10,
                                8 => 0b00,
                                _ => 0b01,
                            }
                        } else {
                            match h {
                                0..=5 => 0b00,
                                6 | 7 => 0b10,
                                8 => 0b11,
                                _ => 0b01,
                            }
                        }
                    } else {
                        0b11
                    };
                    byte |= code << (2 * k);
                }
                packed[m * bps + b] = byte;
            }
        }
        (packed, bps)
    }

    #[test]
    fn he_fused_2bit_apply_grm_matches_block_path() {
        let n_samples = 27usize;
        let m_total = 96usize;
        let (packed, bps) = make_synthetic_packed_bed(n_samples, m_total);
        let row_source_indices: Vec<usize> = (0..m_total).filter(|&i| i % 5 != 0).collect();
        let m = row_source_indices.len();
        let row_flip: Vec<bool> = (0..m).map(|i| (i % 3) == 0).collect();
        let row_mean: Vec<f32> = (0..m)
            .map(|i| 0.25 + 0.6 * (((i * 17) % 100) as f32 / 100.0))
            .collect();
        let mut row_inv_sd: Vec<f32> = (0..m)
            .map(|i| 1.2 + 0.5 * (((i * 11) % 100) as f32 / 100.0))
            .collect();
        row_inv_sd[0] = 0.0_f32;
        row_inv_sd[m / 2] = 0.0_f32;

        // Shuffled subset with duplicate sample indices.
        let sample_idx: Vec<usize> = vec![
            25, 2, 2, 18, 0, 14, 7, 26, 5, 11, 20, 3, 16, 9, 23, 1, 13, 6, 22, 11, 8, 17, 4,
        ];
        let n_out = sample_idx.len();
        let m_scale = (m - 2) as f32;
        let code4_lut = &packed_byte_lut().code4;

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_he_fused_{stamp}"));
        std::fs::create_dir_all(&dir).expect("create temp BED dir");
        let prefix = dir.join("tiny");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(prefix.with_extension("bed"), &bed_bytes).expect("write BED");
        let fam_text: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write FAM");
        let prefix_str = prefix.to_string_lossy().into_owned();

        for n_rhs in [1usize, 33usize] {
            let rhs: Vec<f32> = (0..n_out * n_rhs)
                .map(|idx| ((idx as f32) * 0.23).sin() - 0.3 * ((idx as f32) * 0.11).cos())
                .collect();
            let mut out_block = vec![0.0_f32; n_out * n_rhs];
            let mut ss_block = 0.0_f64;
            let mut ws = GrmApplyWorkspace::new();
            let mut src_block = HeGrmSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            apply_grm_to_mat_f32_with_workspace_from_source(
                &mut src_block,
                n_samples,
                &row_flip,
                &row_mean,
                &row_inv_sd,
                &sample_idx,
                false,
                Some(&row_source_indices),
                24,
                &rhs,
                n_rhs,
                m_scale,
                code4_lut,
                None,
                &mut ws,
                None,
                Some(&mut ss_block),
                &mut out_block,
            )
            .expect("block apply_grm");

            let par_pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .expect("build test rayon pool"),
            );
            for use_windowed in [false, true] {
                let pool_arg = if use_windowed { Some(&par_pool) } else { None };
                let mut src_fused = if use_windowed {
                    HeGrmSource::Windowed {
                        matrix: WindowedBedMatrix::open(&prefix_str, 1).expect("open windowed"),
                        bytes_per_snp: bps,
                    }
                } else {
                    HeGrmSource::Resident {
                        packed_flat: &packed,
                        bytes_per_snp: bps,
                    }
                };
                let mut out_fused = vec![0.0_f32; n_out * n_rhs];
                let mut ss_fused = 0.0_f64;
                apply_grm_to_mat_f32_fused_2bit_from_source(
                    &mut src_fused,
                    &row_flip,
                    &row_mean,
                    &row_inv_sd,
                    &sample_idx,
                    Some(&row_source_indices),
                    24,
                    &rhs,
                    n_rhs,
                    m_scale,
                    pool_arg,
                    None,
                    Some(&mut ss_fused),
                    &mut out_fused,
                )
                .expect("fused apply_grm");
                assert!(
                    (ss_fused - ss_block).abs() < 1e-3,
                    "ss mismatch (n_rhs={n_rhs}, windowed={use_windowed}): fused={ss_fused}, block={ss_block}"
                );
                let max_diff = out_fused
                    .iter()
                    .zip(out_block.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "out mismatch (n_rhs={n_rhs}, windowed={use_windowed}): max_diff={max_diff}"
                );
            }
        }

        // Verify out-of-bounds row index error propagates cleanly on Windowed fused path.
        let mut bad_rows = row_source_indices.clone();
        bad_rows[m - 1] = m_total + 4;
        let mut src_err = HeGrmSource::Windowed {
            matrix: WindowedBedMatrix::open(&prefix_str, 1).expect("open windowed err"),
            bytes_per_snp: bps,
        };
        let rhs_one = vec![1.0_f32; n_out];
        let mut out_err = vec![0.0_f32; n_out];
        let err_msg = apply_grm_to_mat_f32_fused_2bit_from_source(
            &mut src_err,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            Some(&bad_rows),
            24,
            &rhs_one,
            1,
            m_scale,
            None,
            None,
            None,
            &mut out_err,
        )
        .expect_err("expected out-of-bounds error");
        assert!(
            err_msg.contains("out of bounds"),
            "unexpected he fused error: {err_msg}"
        );
        drop(src_err);
        std::fs::remove_dir_all(dir).expect("remove temp BED dir");
    }

    #[test]
    fn he_variance_components_fused_single_pass_matches_block_two_pass() {
        let n_samples = 36usize;
        let m = 128usize;
        let (packed, bps) = make_synthetic_packed_bed(n_samples, m);
        let row_flip: Vec<bool> = (0..m).map(|i| (i % 3) == 0).collect();
        let row_maf: Vec<f32> = (0..m)
            .map(|i| 0.1 + 0.3 * (((i * 19) % 100) as f32 / 100.0))
            .collect();
        let sample_idx: Vec<usize> = (0..n_samples).collect();
        let y: Vec<f64> = (0..n_samples)
            .map(|i| ((i as f64) * 0.37).sin() + 0.4 * ((i as f64) * 0.17).cos())
            .collect();
        let x_cov: Vec<f64> = (0..n_samples).map(|i| ((i as f64) * 0.29).cos()).collect();

        let mut src_fused = HeGrmSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let res_fused = he_variance_components_with_source_mode(
            &mut src_fused,
            n_samples,
            &row_flip,
            &row_maf,
            &sample_idx,
            None,
            &y,
            Some(&x_cov),
            1,
            16,
            32,
            32,
            1e-12,
            false,
            32,
            1e-6,
            20260512,
            false,
            256,
            None,
            None,
            None,
            None,
            true,
        )
        .expect("fused HE");
        let mut src_block = HeGrmSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let res_block = he_variance_components_with_source_mode(
            &mut src_block,
            n_samples,
            &row_flip,
            &row_maf,
            &sample_idx,
            None,
            &y,
            Some(&x_cov),
            1,
            16,
            32,
            32,
            1e-12,
            false,
            32,
            1e-6,
            20260512,
            false,
            256,
            None,
            None,
            None,
            None,
            false,
        )
        .expect("block HE");
        assert!((res_fused.y_y - res_block.y_y).abs() < 1e-10);
        assert!((res_fused.y_ky - res_block.y_ky).abs() < 1e-4);
        assert!((res_fused.tr_k - res_block.tr_k).abs() < 1e-3);
        assert!((res_fused.tr_k2 - res_block.tr_k2).abs() < 1e-3);
        assert!((res_fused.sigma_g2 - res_block.sigma_g2).abs() < 1e-4);
        assert!((res_fused.sigma_e2 - res_block.sigma_e2).abs() < 1e-4);
        assert!((res_fused.h2 - res_block.h2).abs() < 1e-4);
    }

    #[test]
    fn he_fused_2bit_chunk_step_window_mb_and_sparse_span_bounds() {
        // Below 64 MiB total packed size: keep base_block_rows (clamped to 512).
        assert_eq!(he_fused_2bit_packed_row_step(256, 12_500, 4_000), 256);
        assert_eq!(he_fused_2bit_packed_row_step(1024, 12_500, 4_000), 512);
        // 50k samples (12,500 B/SNP) x 500k SNPs (~5.9 GiB): ~32 MiB chunk (~2684 SNPs).
        let step_50k = he_fused_2bit_packed_row_step(256, 12_500, 500_000);
        assert_eq!(step_50k, 2684);
        // Small bytes_per_snp caps at 4096 rows per chunk.
        assert_eq!(he_fused_2bit_packed_row_step(256, 512, 500_000), 4096);

        // Window MB must never shrink below required chunk bytes even with explicit override.
        let need_mb = he_stream_window_mb(step_50k, 12_500, None);
        assert_eq!(need_mb, 32);
        assert_eq!(he_stream_window_mb(step_50k, 12_500, Some(8)), 32);
        assert_eq!(he_stream_window_mb(step_50k, 12_500, Some(64)), 64);

        // Dense indices: full row_step preserved.
        let dense: Vec<usize> = (0..10_000).collect();
        assert_eq!(
            he_fused_2bit_bounded_chunk_end(0, dense.len(), step_50k, 12_500, Some(&dense)),
            step_50k
        );

        // 1/8-density sparse indices: shrink chunk so contiguous span stays <= 64 MiB.
        let sparse_8x: Vec<usize> = (0..10_000).map(|i| i * 8).collect();
        let ed_8x =
            he_fused_2bit_bounded_chunk_end(0, sparse_8x.len(), step_50k, 12_500, Some(&sparse_8x));
        assert!(ed_8x > 0 && ed_8x < step_50k);
        let span_bytes_8x = (sparse_8x[ed_8x - 1] - sparse_8x[0] + 1) * 12_500;
        assert!(span_bytes_8x <= HE_FUSED_2BIT_TARGET_CHUNK_BYTES * 2);

        // Very sparse (1/20-density): prepare_source_rows already uses per-row scratch.
        let sparse_20x: Vec<usize> = (0..10_000).map(|i| i * 20).collect();
        let ed_20x = he_fused_2bit_bounded_chunk_end(
            0,
            sparse_20x.len(),
            step_50k,
            12_500,
            Some(&sparse_20x),
        );
        assert_eq!(ed_20x, step_50k);
    }

    #[test]
    fn he_fused_2bit_windowed_double_buffer_producer_error_propagates() {
        let n_samples = 32usize;
        let m_total = 96usize;
        let bps = n_samples.div_ceil(4);
        let packed = vec![0xAAu8; m_total * bps];

        let tag = format!("janusx_he_fused_prod_err_{}", std::process::id());
        let dir = std::env::temp_dir().join(tag);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let prefix = dir.join("toy");
        let prefix_str = prefix.to_string_lossy().to_string();
        let mut fam = String::new();
        for i in 0..n_samples {
            fam.push_str(&format!("F{i} I{i} 0 0 0 -9\n"));
        }
        std::fs::write(format!("{prefix_str}.fam"), fam).expect("write fam");
        let mut bim = String::new();
        for j in 0..m_total {
            bim.push_str(&format!("1 rs{j} 0 {} A G\n", (j + 1) * 100));
        }
        std::fs::write(format!("{prefix_str}.bim"), bim).expect("write bim");
        let mut bed = Vec::with_capacity(3 + packed.len());
        bed.extend_from_slice(&[0x6C, 0x1B, 0x01]);
        bed.extend_from_slice(&packed);
        let bed_path = format!("{prefix_str}.bed");
        std::fs::write(&bed_path, &bed).expect("write bed");

        // Open via pread while BED is intact so total_rows() == 96 passes upfront validation.
        let matrix = WindowedBedMatrix::open_pread(&prefix_str, 1).expect("open pread");
        // Truncate BED mid-file so chunk 0 succeeds and chunk 1 fails inside async producer.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&bed_path)
            .expect("open bed for truncate")
            .set_len((3 + 30 * bps) as u64)
            .expect("truncate bed");

        let mut src_err = HeGrmSource::Windowed {
            matrix,
            bytes_per_snp: bps,
        };
        let row_flip = vec![false; m_total];
        let row_mean = vec![0.5_f32; m_total];
        let row_inv_sd = vec![1.0_f32; m_total];
        let sample_idx: Vec<usize> = (0..n_samples).collect();
        let rhs = vec![1.0_f32; n_samples];
        let mut out = vec![0.0_f32; n_samples];
        let err_msg = apply_grm_to_mat_f32_fused_2bit_from_source(
            &mut src_err,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            None,
            24,
            &rhs,
            1,
            m_total as f32,
            None,
            None,
            None,
            &mut out,
        )
        .expect_err("expected async producer read error");
        assert!(
            err_msg.contains("read BED") || err_msg.contains("failed to fill whole buffer"),
            "unexpected producer error: {err_msg}"
        );
        drop(src_err);
        std::fs::remove_dir_all(dir).expect("remove temp BED dir");
    }

    #[test]
    fn he_fused_2bit_shared_gpu_resident_cache_reuses_and_evicts() {
        let n_samples = 512usize;
        let m = 256usize;
        let (packed, bps) = make_synthetic_packed_bed(n_samples, m);
        let row_flip: Vec<bool> = (0..m).map(|i| (i % 3) == 0).collect();
        let row_mean: Vec<f32> = (0..m)
            .map(|i| 0.25 + 0.5 * (((i * 17) % 100) as f32 / 100.0))
            .collect();
        let mut row_inv_sd: Vec<f32> = (0..m)
            .map(|i| 1.1 + 0.4 * (((i * 11) % 100) as f32 / 100.0))
            .collect();
        row_inv_sd[0] = 0.0_f32;
        let sample_idx: Vec<usize> = (0..n_samples).filter(|&i| i % 5 != 0).collect();
        let n_out = sample_idx.len();
        let n_rhs = 8usize;
        let m_scale = (m - 1) as f32;
        let rhs: Vec<f32> = (0..n_out * n_rhs)
            .map(|idx| ((idx as f32) * 0.19).sin() - 0.25 * ((idx as f32) * 0.07).cos())
            .collect();

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_he_gpu_cache_{stamp}"));
        std::fs::create_dir_all(&dir).expect("create temp BED dir");
        let prefix = dir.join("tiny");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(prefix.with_extension("bed"), &bed_bytes).expect("write BED");
        let fam_text: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write FAM");
        let prefix_str = prefix.to_string_lossy().into_owned();

        // CPU reference via block path.
        let code4_lut = &packed_byte_lut().code4;
        let mut ws = GrmApplyWorkspace::new();
        let mut src_ref = HeGrmSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let mut out_ref = vec![0.0_f32; n_out * n_rhs];
        let mut ss_ref = 0.0_f64;
        apply_grm_to_mat_f32_with_workspace_from_source(
            &mut src_ref,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            false,
            None,
            64,
            &rhs,
            n_rhs,
            m_scale,
            code4_lut,
            None,
            &mut ws,
            None,
            Some(&mut ss_ref),
            &mut out_ref,
        )
        .expect("block ref");

        let cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter();
        crate::bed2bit_gpu::clear_shared_gpu_resident_cache();
        let padded_n = bps * 4;
        let gpu_available =
            crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(m, padded_n, n_rhs)
                .ok()
                .flatten()
                .is_some();

        // First windowed call populates shared GPU-resident cache when a GPU backend is active.
        let mut src_win1 = HeGrmSource::Windowed {
            matrix: WindowedBedMatrix::open_pread(&prefix_str, 1).expect("open pread 1"),
            bytes_per_snp: bps,
        };
        let mut out_win1 = vec![0.0_f32; n_out * n_rhs];
        let mut ss_win1 = 0.0_f64;
        apply_grm_to_mat_f32_fused_2bit_from_source(
            &mut src_win1,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            None,
            64,
            &rhs,
            n_rhs,
            m_scale,
            None,
            None,
            Some(&mut ss_win1),
            &mut out_win1,
        )
        .expect("windowed call 1");

        if gpu_available && crate::bed2bit_gpu::resident_cache_enabled() {
            assert!(
                crate::bed2bit_gpu::shared_gpu_resident_cache_is_populated(),
                "expected windowed HE call to populate shared GPU-resident cache"
            );
        }

        // Second windowed call reuses cached GPU matrix and produces matching results.
        let mut src_win2 = HeGrmSource::Windowed {
            matrix: WindowedBedMatrix::open_pread(&prefix_str, 1).expect("open pread 2"),
            bytes_per_snp: bps,
        };
        let mut out_win2 = vec![0.0_f32; n_out * n_rhs];
        let mut ss_win2 = 0.0_f64;
        apply_grm_to_mat_f32_fused_2bit_from_source(
            &mut src_win2,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            None,
            64,
            &rhs,
            n_rhs,
            m_scale,
            None,
            None,
            Some(&mut ss_win2),
            &mut out_win2,
        )
        .expect("windowed call 2");

        let ss_rel1 = (ss_win1 - ss_ref).abs() / ss_ref.abs().max(1.0);
        let ss_rel2 = (ss_win2 - ss_ref).abs() / ss_ref.abs().max(1.0);
        assert!(
            ss_rel1 < 1e-5 && ss_rel2 < 1e-5,
            "HE GPU resident SS mismatch: ref={ss_ref}, win1={ss_win1}, win2={ss_win2}"
        );
        let max_diff = out_win2
            .iter()
            .zip(out_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-4, "HE GPU resident out max_diff={max_diff}");

        // Switching to an unkeyed in-memory Resident source must evict the shared cache slot.
        let mut src_mem = HeGrmSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let mut out_mem = vec![0.0_f32; n_out * n_rhs];
        apply_grm_to_mat_f32_fused_2bit_from_source(
            &mut src_mem,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            None,
            64,
            &rhs,
            n_rhs,
            m_scale,
            None,
            None,
            None,
            &mut out_mem,
        )
        .expect("resident call");
        assert!(
            !crate::bed2bit_gpu::shared_gpu_resident_cache_is_populated(),
            "expected unkeyed Resident source in HE to evict shared GPU-resident cache"
        );

        crate::bed2bit_gpu::clear_shared_gpu_resident_cache();
        drop(cache_scope);
        assert!(
            !crate::bed2bit_gpu::has_active_shared_gpu_resident_cache_scope(),
            "expected dropping scope to exit active GPU-resident cache scope"
        );

        // Standalone HE call outside any outer GS scope must release its temporary GPU cache on return.
        let mut src_standalone = HeGrmSource::Windowed {
            matrix: WindowedBedMatrix::open_pread(&prefix_str, 1).expect("open pread standalone"),
            bytes_per_snp: bps,
        };
        let row_maf: Vec<f32> = row_mean
            .iter()
            .map(|&mu| (mu * 0.5).clamp(0.01, 0.49))
            .collect();
        let y_standalone: Vec<f64> = (0..n_out)
            .map(|i| ((i as f64) * 0.23).sin() + 0.3 * ((i as f64) * 0.11).cos())
            .collect();
        let _ = he_variance_components_with_source_mode(
            &mut src_standalone,
            n_samples,
            &row_flip,
            &row_maf,
            &sample_idx,
            None,
            &y_standalone,
            None,
            0,
            16,
            8,
            64,
            1e-12,
            false,
            16,
            1e-6,
            20260512,
            false,
            256,
            None,
            Some(&row_mean),
            Some(&row_inv_sd),
            Some(m_scale as f64),
            true,
        )
        .expect("standalone windowed HE");
        assert!(
            !crate::bed2bit_gpu::shared_gpu_resident_cache_is_populated()
                && !crate::bed2bit_gpu::has_active_shared_gpu_resident_cache_scope(),
            "expected standalone HE call to release GPU-resident cache before returning"
        );

        drop(src_standalone);
        drop(src_win1);
        drop(src_win2);
        std::fs::remove_dir_all(dir).expect("remove temp BED dir");
    }

    #[test]
    fn he_gpu_hybrid_partial_resident_caches_and_matches_reference() {
        let n_samples = 256usize;
        let m = 256usize;
        let bps = n_samples.div_ceil(4);
        let mut packed = vec![0u8; m * bps];
        for r in 0..m {
            for b in 0..bps {
                let mut byte = 0u8;
                for k in 0..4 {
                    let s = b * 4 + k;
                    let code = match (r * 29 + s * 13 + (r ^ s)) % 10 {
                        0..=5 => 0b00,
                        6 | 7 => 0b10,
                        8 => 0b11,
                        _ => 0b01,
                    };
                    byte |= code << (2 * k);
                }
                packed[r * bps + b] = byte;
            }
        }
        let row_flip: Vec<bool> = (0..m).map(|i| (i % 3) == 0).collect();
        let row_mean: Vec<f32> = (0..m)
            .map(|i| 0.25 + 0.5 * (((i * 19) % 100) as f32 / 100.0))
            .collect();
        let mut row_inv_sd: Vec<f32> = (0..m)
            .map(|i| 1.0 + 0.4 * (((i * 11) % 100) as f32 / 100.0))
            .collect();
        row_inv_sd[0] = 0.0_f32;
        let sample_idx: Vec<usize> = (0..200).collect();
        let n_out = sample_idx.len();
        let n_rhs = 8usize;
        let rhs: Vec<f32> = (0..n_out * n_rhs)
            .map(|i| ((i as f32) * 0.17).sin() - 0.25 * ((i as f32) * 0.09).cos())
            .collect();
        let m_scale = (m - 1) as f32;

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_he_hybrid_cache_{stamp}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let prefix = dir.join("he_hybrid");
        let mut bed_bytes = Vec::with_capacity(3 + packed.len());
        bed_bytes.extend_from_slice(&[0x6c, 0x1b, 0x01]);
        bed_bytes.extend_from_slice(&packed);
        std::fs::write(prefix.with_extension("bed"), &bed_bytes).expect("write bed");
        let fam_text: String = (0..n_samples)
            .map(|i| format!("F{i} I{i} 0 0 1 -9\n"))
            .collect();
        std::fs::write(prefix.with_extension("fam"), fam_text).expect("write fam");
        let prefix_str = prefix.to_string_lossy().into_owned();

        // CPU block reference
        let code4_lut = packed_byte_lut().code4;
        let mut src_ref = HeGrmSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let mut ws = GrmApplyWorkspace::new();
        let mut out_ref = vec![0.0_f32; n_out * n_rhs];
        let mut ss_ref = 0.0_f64;
        apply_grm_to_mat_f32_with_workspace_from_source(
            &mut src_ref,
            n_samples,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            false,
            None,
            64,
            &rhs,
            n_rhs,
            m_scale,
            &code4_lut,
            None,
            &mut ws,
            None,
            Some(&mut ss_ref),
            &mut out_ref,
        )
        .expect("block ref");

        let cache_scope = crate::bed2bit_gpu::SharedGpuResidentCacheScope::enter();
        crate::bed2bit_gpu::clear_shared_gpu_resident_cache();
        let padded_n = bps * 4;
        let gpu_ctx_opt =
            crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(m, padded_n, n_rhs)
                .ok()
                .flatten();

        // 1. Hybrid partial-resident (128/256): populates cache on call 1, reuses exact Arc on call 2.
        let mut src_hyb1 = HeGrmSource::Windowed {
            matrix: WindowedBedMatrix::open_pread(&prefix_str, 1).expect("open pread hyb1"),
            bytes_per_snp: bps,
        };
        let mut out_hyb1 = vec![0.0_f32; n_out * n_rhs];
        let mut ss_hyb1 = 0.0_f64;
        apply_grm_to_mat_f32_fused_2bit_from_source_with_cap(
            &mut src_hyb1,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            None,
            64,
            &rhs,
            n_rhs,
            m_scale,
            None,
            None,
            Some(&mut ss_hyb1),
            Some(128),
            &mut out_hyb1,
        )
        .expect("hybrid call 1");

        let mut cached_arc_1 = None;
        if let Some(ref gpu_ctx) = gpu_ctx_opt {
            if crate::bed2bit_gpu::resident_cache_enabled()
                && crate::bed2bit_gpu::partial_resident_enabled()
            {
                let mut luts = Vec::new();
                crate::bed2bit_gpu::build_standardized_luts_f32(
                    &row_flip,
                    &row_mean,
                    &row_inv_sd,
                    &mut luts,
                );
                let fp = match &src_hyb1 {
                    HeGrmSource::Windowed { matrix, .. } => {
                        matrix.source_fingerprint().expect("fp").to_string()
                    }
                    HeGrmSource::Resident { .. } => unreachable!(),
                };
                let hit = crate::bed2bit_gpu::peek_shared_gpu_resident_matching(
                    gpu_ctx.backend_tag(),
                    &fp,
                    bps,
                    padded_n,
                    m,
                    128,
                    true,
                    |r| {
                        (
                            crate::bed2bit_gpu::digest_u64_pair_opt_usize(None),
                            crate::bed2bit_gpu::digest_u64_pair_f32(&luts[..r * 4]),
                        )
                    },
                );
                if let Some((rows, arc)) = hit {
                    assert_eq!(rows, 128);
                    cached_arc_1 = Some((fp, luts, arc));
                }
            }
        }

        let mut src_hyb2 = HeGrmSource::Windowed {
            matrix: WindowedBedMatrix::open_pread(&prefix_str, 1).expect("open pread hyb2"),
            bytes_per_snp: bps,
        };
        let mut out_hyb2 = vec![0.0_f32; n_out * n_rhs];
        let mut ss_hyb2 = 0.0_f64;
        apply_grm_to_mat_f32_fused_2bit_from_source_with_cap(
            &mut src_hyb2,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            None,
            64,
            &rhs,
            n_rhs,
            m_scale,
            None,
            None,
            Some(&mut ss_hyb2),
            Some(128),
            &mut out_hyb2,
        )
        .expect("hybrid call 2");

        if let (Some(ref gpu_ctx), Some((fp, luts, arc1))) = (&gpu_ctx_opt, cached_arc_1) {
            let (rows2, arc2) = crate::bed2bit_gpu::peek_shared_gpu_resident_matching(
                gpu_ctx.backend_tag(),
                &fp,
                bps,
                padded_n,
                m,
                128,
                true,
                |r| {
                    (
                        crate::bed2bit_gpu::digest_u64_pair_opt_usize(None),
                        crate::bed2bit_gpu::digest_u64_pair_f32(&luts[..r * 4]),
                    )
                },
            )
            .expect("expected hybrid cache hit on call 2");
            assert_eq!(rows2, 128);
            assert!(
                Arc::ptr_eq(&arc1, &arc2),
                "expected second hybrid HE call to reuse the exact cached GPU prefix"
            );
        }

        for (tag, out_got, ss_got) in [("hyb1", &out_hyb1, ss_hyb1), ("hyb2", &out_hyb2, ss_hyb2)] {
            let ss_rel = (ss_got - ss_ref).abs() / ss_ref.abs().max(1.0);
            assert!(
                ss_rel < 1e-5,
                "{tag} ss mismatch: ref={ss_ref}, got={ss_got}"
            );
            let max_diff = out_got
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-4, "{tag} out max_diff={max_diff}");
        }

        // 2. Pure streaming (cap=Some(0)) must evict cached prefix and match reference.
        let mut src_stream = HeGrmSource::Windowed {
            matrix: WindowedBedMatrix::open_pread(&prefix_str, 1).expect("open pread stream"),
            bytes_per_snp: bps,
        };
        let mut out_stream = vec![0.0_f32; n_out * n_rhs];
        let mut ss_stream = 0.0_f64;
        apply_grm_to_mat_f32_fused_2bit_from_source_with_cap(
            &mut src_stream,
            &row_flip,
            &row_mean,
            &row_inv_sd,
            &sample_idx,
            None,
            64,
            &rhs,
            n_rhs,
            m_scale,
            None,
            None,
            Some(&mut ss_stream),
            Some(0),
            &mut out_stream,
        )
        .expect("stream call");
        assert!(
            !crate::bed2bit_gpu::shared_gpu_resident_cache_is_populated(),
            "expected pure streaming HE call to evict cached prefix"
        );
        let ss_rel_s = (ss_stream - ss_ref).abs() / ss_ref.abs().max(1.0);
        assert!(ss_rel_s < 1e-5, "stream ss mismatch: rel={ss_rel_s}");
        let max_diff_s = out_stream
            .iter()
            .zip(out_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff_s < 1e-4, "stream out max_diff={max_diff_s}");

        crate::bed2bit_gpu::clear_shared_gpu_resident_cache();
        drop(cache_scope);
        drop(src_stream);
        drop(src_hyb1);
        drop(src_hyb2);
        std::fs::remove_dir_all(dir).expect("remove temp BED dir");
    }

    #[test]
    fn he_variance_components_batch_matches_single_trait_per_trait() {
        let n_samples = 64usize;
        let m_total = 128usize;
        let (packed, bps) = make_synthetic_packed_bed(n_samples, m_total);
        let row_flip: Vec<bool> = (0..m_total).map(|i| (i % 5) == 0).collect();
        let row_maf: Vec<f32> = (0..m_total)
            .map(|i| 0.08 + 0.35 * ((i % 7) as f32 / 6.0))
            .collect();
        let sample_idx: Vec<usize> = (0..n_samples).step_by(2).collect();
        let n_tr = sample_idx.len();
        let y0: Vec<f64> = (0..n_tr).map(|i| ((i as f64) * 0.21).sin() + 0.1).collect();
        let y1: Vec<f64> = (0..n_tr).map(|i| ((i as f64) * 0.37).cos() - 0.2).collect();
        let y2: Vec<f64> = (0..n_tr)
            .map(|i| ((i as f64) * 0.13).sin() * 2.0 + ((i as f64) * 0.5).cos())
            .collect();
        let ys: [&[f64]; 3] = [&y0, &y1, &y2];

        let mut src_batch = HeGrmSource::Resident {
            packed_flat: &packed,
            bytes_per_snp: bps,
        };
        let batch_out = he_variance_components_batch_with_source_mode(
            &mut src_batch,
            n_samples,
            &row_flip,
            &row_maf,
            &sample_idx,
            None,
            &ys,
            None,
            0,
            16,
            16,
            64,
            1e-12,
            true,
            32,
            1e-6,
            20260512,
            false,
            256,
            None,
            None,
            None,
            None,
            true,
        )
        .expect("batch HE should succeed");
        assert_eq!(batch_out.len(), 3);

        for (ti, &y) in ys.iter().enumerate() {
            let mut src_single = HeGrmSource::Resident {
                packed_flat: &packed,
                bytes_per_snp: bps,
            };
            let single_out = he_variance_components_with_source_mode(
                &mut src_single,
                n_samples,
                &row_flip,
                &row_maf,
                &sample_idx,
                None,
                y,
                None,
                0,
                16,
                16,
                64,
                1e-12,
                true,
                32,
                1e-6,
                20260512,
                false,
                256,
                None,
                None,
                None,
                None,
                true,
            )
            .expect("single HE should succeed");
            assert!(
                (batch_out[ti].tr_k2 - single_out.tr_k2).abs() <= 1e-4,
                "trait {ti} tr_k2 mismatch: batch={} single={}",
                batch_out[ti].tr_k2,
                single_out.tr_k2
            );
            assert!(
                (batch_out[ti].y_ky - single_out.y_ky).abs() <= 1e-4,
                "trait {ti} y_ky mismatch: batch={} single={}",
                batch_out[ti].y_ky,
                single_out.y_ky
            );
            assert!(
                (batch_out[ti].sigma_g2 - single_out.sigma_g2).abs() <= 1e-4,
                "trait {ti} sigma_g2 mismatch: batch={} single={}",
                batch_out[ti].sigma_g2,
                single_out.sigma_g2
            );
            assert!(
                (batch_out[ti].sigma_e2 - single_out.sigma_e2).abs() <= 1e-4,
                "trait {ti} sigma_e2 mismatch: batch={} single={}",
                batch_out[ti].sigma_e2,
                single_out.sigma_e2
            );
        }
    }
}
