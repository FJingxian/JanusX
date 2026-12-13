use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::Arc;

use crate::bedmath::{adaptive_grm_block_rows, is_identity_indices, packed_byte_lut};
use crate::blas::{cblas_dgemm_dispatch, CblasInt, CBLAS_NO_TRANS, CBLAS_ROW_MAJOR, CBLAS_TRANS};
use crate::eigh::symmetric_eigh_f64_row_major;
use crate::gfcore::{read_bim, read_fam};
use crate::he::{
    apply_grm_to_mat_f32_with_workspace, build_row_standardization_stats_with_options,
    GrmApplyWorkspace,
};
use crate::stats_common::get_cached_pool;

#[derive(Clone, Debug)]
pub(crate) struct PcgResult<T> {
    pub(crate) x: Vec<T>,
    pub(crate) converged: bool,
    pub(crate) iters: usize,
    pub(crate) rel_res: f64,
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct PcgSolveInfo {
    pub(crate) converged: bool,
    pub(crate) iters: usize,
    pub(crate) rel_res: f64,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct PcgMatrixResult<T> {
    pub(crate) x: Vec<T>,
    pub(crate) n_rows: usize,
    pub(crate) n_cols: usize,
    pub(crate) converged_all: bool,
    pub(crate) max_iters: usize,
    pub(crate) max_rel_res: f64,
    pub(crate) column_info: Vec<PcgSolveInfo>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct PcgMatrixSolveInfo {
    pub(crate) n_rows: usize,
    pub(crate) n_cols: usize,
    pub(crate) converged_all: bool,
    pub(crate) max_iters: usize,
    pub(crate) max_rel_res: f64,
    pub(crate) column_info: Vec<PcgSolveInfo>,
}

const PCG_PAR_THRESHOLD: usize = 16_384;
const PCG_BED_BLOCK_ROWS_BASE: usize = 1024;

pub(crate) trait PcgScalar: Copy + Default + Send + Sync {
    fn dot_to_f64(lhs: Self, rhs: Self) -> f64;
    fn mul(lhs: Self, rhs: Self) -> Self;
    fn add_scaled_in_place(dst: &mut Self, alpha: f64, value: Self);
    fn sub_scaled_in_place(dst: &mut Self, alpha: f64, value: Self);
    fn update_direction(z: Self, beta: f64, prev_p: Self) -> Self;
}

impl PcgScalar for f32 {
    #[inline]
    fn dot_to_f64(lhs: Self, rhs: Self) -> f64 {
        (lhs as f64) * (rhs as f64)
    }

    #[inline]
    fn mul(lhs: Self, rhs: Self) -> Self {
        lhs * rhs
    }

    #[inline]
    fn add_scaled_in_place(dst: &mut Self, alpha: f64, value: Self) {
        *dst += (alpha as f32) * value;
    }

    #[inline]
    fn sub_scaled_in_place(dst: &mut Self, alpha: f64, value: Self) {
        *dst -= (alpha as f32) * value;
    }

    #[inline]
    fn update_direction(z: Self, beta: f64, prev_p: Self) -> Self {
        z + (beta as f32) * prev_p
    }
}

impl PcgScalar for f64 {
    #[inline]
    fn dot_to_f64(lhs: Self, rhs: Self) -> f64 {
        lhs * rhs
    }

    #[inline]
    fn mul(lhs: Self, rhs: Self) -> Self {
        lhs * rhs
    }

    #[inline]
    fn add_scaled_in_place(dst: &mut Self, alpha: f64, value: Self) {
        *dst += alpha * value;
    }

    #[inline]
    fn sub_scaled_in_place(dst: &mut Self, alpha: f64, value: Self) {
        *dst -= alpha * value;
    }

    #[inline]
    fn update_direction(z: Self, beta: f64, prev_p: Self) -> Self {
        z + beta * prev_p
    }
}

pub(crate) trait PcgOperator<T: PcgScalar> {
    fn apply(&mut self, input: &[T], output: &mut [T]) -> Result<(), String>;
}

#[allow(dead_code)]
pub(crate) struct PcgFnOperator<F> {
    inner: F,
}

#[inline]
#[allow(dead_code)]
pub(crate) fn pcg_operator_fn<F>(inner: F) -> PcgFnOperator<F> {
    PcgFnOperator { inner }
}

impl<T, F> PcgOperator<T> for PcgFnOperator<F>
where
    T: PcgScalar,
    F: FnMut(&[T], &mut [T]) -> Result<(), String>,
{
    #[inline]
    fn apply(&mut self, input: &[T], output: &mut [T]) -> Result<(), String> {
        (self.inner)(input, output)
    }
}

impl<T, O> PcgOperator<T> for &mut O
where
    T: PcgScalar,
    O: PcgOperator<T> + ?Sized,
{
    #[inline]
    fn apply(&mut self, input: &[T], output: &mut [T]) -> Result<(), String> {
        (**self).apply(input, output)
    }
}

pub(crate) trait PcgPreconditioner<T: PcgScalar> {
    fn apply(&mut self, rhs: &[T], output: &mut [T]) -> Result<(), String>;
}

#[allow(dead_code)]
pub(crate) struct PcgFnPreconditioner<F> {
    inner: F,
}

#[inline]
#[allow(dead_code)]
pub(crate) fn pcg_preconditioner_fn<F>(inner: F) -> PcgFnPreconditioner<F> {
    PcgFnPreconditioner { inner }
}

impl<T, F> PcgPreconditioner<T> for PcgFnPreconditioner<F>
where
    T: PcgScalar,
    F: FnMut(&[T], &mut [T]) -> Result<(), String>,
{
    #[inline]
    fn apply(&mut self, rhs: &[T], output: &mut [T]) -> Result<(), String> {
        (self.inner)(rhs, output)
    }
}

impl<T, M> PcgPreconditioner<T> for &mut M
where
    T: PcgScalar,
    M: PcgPreconditioner<T> + ?Sized,
{
    #[inline]
    fn apply(&mut self, rhs: &[T], output: &mut [T]) -> Result<(), String> {
        (**self).apply(rhs, output)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct IdentityPreconditioner;

impl<T: PcgScalar> PcgPreconditioner<T> for IdentityPreconditioner {
    #[inline]
    fn apply(&mut self, rhs: &[T], output: &mut [T]) -> Result<(), String> {
        if rhs.len() != output.len() {
            return Err(format!(
                "PCG identity preconditioner length mismatch: rhs={}, out={}",
                rhs.len(),
                output.len()
            ));
        }
        output.copy_from_slice(rhs);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DiagonalPreconditioner<'a, T> {
    inv_diag: &'a [T],
}

impl<'a, T> DiagonalPreconditioner<'a, T> {
    #[inline]
    pub(crate) fn new(inv_diag: &'a [T]) -> Self {
        Self { inv_diag }
    }
}

impl<T: PcgScalar> PcgPreconditioner<T> for DiagonalPreconditioner<'_, T> {
    #[inline]
    fn apply(&mut self, rhs: &[T], output: &mut [T]) -> Result<(), String> {
        if rhs.len() != output.len() || rhs.len() != self.inv_diag.len() {
            return Err(format!(
                "PCG diagonal preconditioner length mismatch: rhs={}, out={}, diag={}",
                rhs.len(),
                output.len(),
                self.inv_diag.len()
            ));
        }
        if rhs.len() >= PCG_PAR_THRESHOLD {
            output
                .par_iter_mut()
                .zip(rhs.par_iter())
                .zip(self.inv_diag.par_iter())
                .for_each(|((outj, rhsj), dj)| *outj = T::mul(*rhsj, *dj));
        } else {
            for j in 0..rhs.len() {
                output[j] = T::mul(rhs[j], self.inv_diag[j]);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct PcgGrmBedConfig {
    pub(crate) sample_idx: Vec<usize>,
    pub(crate) row_flip: Vec<bool>,
    pub(crate) row_maf: Vec<f32>,
    pub(crate) row_indices: Option<Vec<usize>>,
    pub(crate) threads: usize,
    pub(crate) block_rows: usize,
    pub(crate) std_eps: f32,
    pub(crate) use_train_maf: bool,
}

impl PcgGrmBedConfig {
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn new(row_flip: Vec<bool>, row_maf: Vec<f32>) -> Self {
        Self {
            sample_idx: Vec::new(),
            row_flip,
            row_maf,
            row_indices: None,
            threads: 0,
            block_rows: 0,
            std_eps: 1e-12_f32,
            use_train_maf: false,
        }
    }
}

enum PcgBedPayload<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl PcgBedPayload<'_> {
    #[inline]
    fn as_packed_bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Owned(bytes) => bytes.as_slice(),
        }
    }
}

#[allow(dead_code)]
pub(crate) struct PcgGrmBedOperator<'a> {
    payload: PcgBedPayload<'a>,
    bytes_per_snp: usize,
    n_samples_full: usize,
    n_samples_used: usize,
    sample_idx: Vec<usize>,
    full_sample_fast: bool,
    row_flip: Vec<bool>,
    row_mean: Vec<f32>,
    row_inv_sd: Vec<f32>,
    row_indices: Option<Vec<usize>>,
    block_rows: usize,
    m_scale: f32,
    pool: Option<Arc<rayon::ThreadPool>>,
    workspace: GrmApplyWorkspace,
    rhs_f32: Vec<f32>,
    out_f32: Vec<f32>,
}

impl<'a> PcgGrmBedOperator<'a> {
    #[allow(dead_code)]
    pub(crate) fn from_packed_rows(
        packed: Cow<'a, [u8]>,
        n_samples_full: usize,
        cfg: PcgGrmBedConfig,
    ) -> Result<Self, String> {
        let payload = match packed {
            Cow::Borrowed(bytes) => PcgBedPayload::Borrowed(bytes),
            Cow::Owned(bytes) => PcgBedPayload::Owned(bytes),
        };
        Self::from_payload(payload, n_samples_full, cfg)
    }

    #[allow(dead_code)]
    pub(crate) fn from_bed_mmap_prefix(prefix: &str, cfg: PcgGrmBedConfig) -> Result<Self, String> {
        Self::from_bed_mmap_prefix_with_progress(
            prefix,
            cfg,
            None::<&mut fn(usize, usize) -> Result<(), String>>,
            0,
        )
    }

    pub(crate) fn from_bed_mmap_prefix_with_progress<F>(
        prefix: &str,
        cfg: PcgGrmBedConfig,
        progress_callback: Option<&mut F>,
        progress_every_rows: usize,
    ) -> Result<Self, String>
    where
        F: FnMut(usize, usize) -> Result<(), String>,
    {
        let bed_prefix = pcg_normalize_plink_prefix(prefix);
        if bed_prefix.is_empty() {
            return Err("PCG BED mmap prefix must not be empty".to_string());
        }
        let n_samples_full = read_fam(&bed_prefix)
            .map_err(|e| format!("failed to read {bed_prefix}.fam: {e}"))?
            .len();
        if n_samples_full == 0 {
            return Err("PCG BED mmap requires at least one sample".to_string());
        }
        let n_snps_bim = read_bim(&bed_prefix)
            .map_err(|e| format!("failed to read {bed_prefix}.bim: {e}"))?
            .len();
        let bed_path = format!("{bed_prefix}.bed");
        let mut bytes =
            std::fs::read(&bed_path).map_err(|e| format!("failed to read {bed_path}: {e}"))?;
        if bytes.len() < 3 {
            return Err(format!("{bed_path}: file too small for BED header"));
        }
        if bytes[0] != 0x6C || bytes[1] != 0x1B || bytes[2] != 0x01 {
            return Err(format!(
                "{bed_path}: only SNP-major BED (0x6C 0x1B 0x01) is supported"
            ));
        }
        let bytes_per_snp = n_samples_full.div_ceil(4);
        if bytes_per_snp == 0 {
            return Err("PCG BED bytes_per_snp resolved to zero".to_string());
        }
        let payload_len = bytes.len() - 3;
        if payload_len % bytes_per_snp != 0 {
            return Err(format!(
                "{bed_path}: invalid BED payload length {}, bytes_per_snp={}",
                payload_len, bytes_per_snp
            ));
        }
        let n_snps = payload_len / bytes_per_snp;
        if n_snps != n_snps_bim {
            return Err(format!(
                "{bed_path}: BED/BIM SNP count mismatch: bed={n_snps}, bim={n_snps_bim}"
            ));
        }
        bytes.drain(..3);
        Self::from_payload_with_progress(
            PcgBedPayload::Owned(bytes),
            n_samples_full,
            cfg,
            progress_callback,
            progress_every_rows,
        )
    }

    fn from_payload(
        payload: PcgBedPayload<'a>,
        n_samples_full: usize,
        cfg: PcgGrmBedConfig,
    ) -> Result<Self, String> {
        Self::from_payload_with_progress(
            payload,
            n_samples_full,
            cfg,
            None::<&mut fn(usize, usize) -> Result<(), String>>,
            0,
        )
    }

    fn from_payload_with_progress<F>(
        payload: PcgBedPayload<'a>,
        n_samples_full: usize,
        cfg: PcgGrmBedConfig,
        progress_callback: Option<&mut F>,
        progress_every_rows: usize,
    ) -> Result<Self, String>
    where
        F: FnMut(usize, usize) -> Result<(), String>,
    {
        let PcgGrmBedConfig {
            sample_idx,
            row_flip,
            row_maf,
            row_indices,
            threads,
            block_rows,
            std_eps,
            use_train_maf,
        } = cfg;
        if n_samples_full == 0 {
            return Err("PCG GRM BED operator requires n_samples_full > 0".to_string());
        }
        let bytes_per_snp = n_samples_full.div_ceil(4);
        if bytes_per_snp == 0 {
            return Err("PCG GRM BED operator bytes_per_snp resolved to zero".to_string());
        }
        let packed = payload.as_packed_bytes();
        if packed.len() % bytes_per_snp != 0 {
            return Err(format!(
                "PCG GRM BED packed length mismatch: packed_bytes={}, bytes_per_snp={bytes_per_snp}",
                packed.len()
            ));
        }
        let n_rows_total = packed.len() / bytes_per_snp;
        if row_flip.len() != row_maf.len() {
            return Err(format!(
                "PCG GRM BED row metadata mismatch: row_flip={}, row_maf={}",
                row_flip.len(),
                row_maf.len()
            ));
        }
        if let Some(indices) = row_indices.as_ref() {
            if indices.len() != row_flip.len() {
                return Err(format!(
                    "PCG GRM BED row_indices length mismatch: row_indices={}, row_meta={}",
                    indices.len(),
                    row_flip.len()
                ));
            }
            if indices.iter().any(|&idx| idx >= n_rows_total) {
                return Err("PCG GRM BED row_indices contains out-of-range SNP index".to_string());
            }
        } else if row_flip.len() != n_rows_total {
            return Err(format!(
                "PCG GRM BED row count mismatch: row_meta={}, packed_rows={n_rows_total}",
                row_flip.len()
            ));
        }
        let sample_idx = pcg_normalize_sample_idx(sample_idx, n_samples_full)?;
        if sample_idx.is_empty() {
            return Err("PCG GRM BED operator sample_idx must not be empty".to_string());
        }
        let n_samples_used = sample_idx.len();
        let full_sample_fast = is_identity_indices(&sample_idx, n_samples_full);
        let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
        let row_stats = build_row_standardization_stats_with_options(
            packed,
            bytes_per_snp,
            &row_flip,
            &row_maf,
            &sample_idx,
            row_indices.as_deref(),
            std_eps.max(1e-12_f32),
            use_train_maf,
            true,
            pool.as_ref(),
            progress_callback,
            progress_every_rows,
        )?;
        if row_stats.m_effective == 0 {
            return Err(
                "PCG GRM BED operator found zero effective SNPs after standardization".to_string(),
            );
        }
        let base_rows = if block_rows == 0 {
            PCG_BED_BLOCK_ROWS_BASE
        } else {
            block_rows
        };
        let block_rows =
            adaptive_grm_block_rows(base_rows, row_flip.len(), n_samples_used, 0usize, threads)
                .max(1);
        Ok(Self {
            payload,
            bytes_per_snp,
            n_samples_full,
            n_samples_used,
            sample_idx,
            full_sample_fast,
            row_flip,
            row_mean: row_stats.row_mean,
            row_inv_sd: row_stats.row_inv_sd,
            row_indices,
            block_rows,
            m_scale: row_stats.m_effective as f32,
            pool,
            workspace: GrmApplyWorkspace::new(),
            rhs_f32: vec![0.0_f32; n_samples_used],
            out_f32: vec![0.0_f32; n_samples_used],
        })
    }
}

impl PcgOperator<f64> for PcgGrmBedOperator<'_> {
    fn apply(&mut self, input: &[f64], output: &mut [f64]) -> Result<(), String> {
        if input.len() != self.n_samples_used || output.len() != self.n_samples_used {
            return Err(format!(
                "PCG GRM BED operator length mismatch: input={}, out={}, expected={}",
                input.len(),
                output.len(),
                self.n_samples_used
            ));
        }
        for (dst, &src) in self.rhs_f32.iter_mut().zip(input.iter()) {
            if !src.is_finite() {
                return Err("PCG GRM BED operator received non-finite input vector".to_string());
            }
            *dst = src as f32;
        }
        apply_grm_to_mat_f32_with_workspace(
            self.payload.as_packed_bytes(),
            self.bytes_per_snp,
            self.n_samples_full,
            &self.row_flip,
            &self.row_mean,
            &self.row_inv_sd,
            &self.sample_idx,
            self.full_sample_fast,
            self.row_indices.as_deref(),
            self.block_rows,
            &self.rhs_f32,
            1usize,
            self.m_scale,
            &packed_byte_lut().code4,
            self.pool.as_ref(),
            &mut self.workspace,
            None,
            &mut self.out_f32,
        )?;
        for (dst, &src) in output.iter_mut().zip(self.out_f32.iter()) {
            *dst = src as f64;
        }
        Ok(())
    }
}

#[allow(dead_code)]
pub(crate) struct VarianceComponentOperator<K, T> {
    k_operator: K,
    sigma_g2: f64,
    sigma_e2: f64,
    kx: Vec<T>,
}

impl<K, T> VarianceComponentOperator<K, T> {
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn new(k_operator: K, sigma_g2: f64, sigma_e2: f64) -> Self {
        Self {
            k_operator,
            sigma_g2,
            sigma_e2,
            kx: Vec::new(),
        }
    }
}

impl<K, T> PcgOperator<T> for VarianceComponentOperator<K, T>
where
    K: PcgOperator<T>,
    T: PcgScalar,
{
    fn apply(&mut self, input: &[T], output: &mut [T]) -> Result<(), String> {
        if input.len() != output.len() {
            return Err(format!(
                "PCG variance-component operator length mismatch: input={}, out={}",
                input.len(),
                output.len()
            ));
        }
        if !self.sigma_g2.is_finite() || !self.sigma_e2.is_finite() {
            return Err(
                "PCG variance-component operator requires finite sigma_g2/sigma_e2.".to_string(),
            );
        }
        if self.kx.len() != input.len() {
            self.kx.resize(input.len(), T::default());
        }
        self.k_operator.apply(input, &mut self.kx)?;
        if output.len() >= PCG_PAR_THRESHOLD {
            output
                .par_iter_mut()
                .zip(input.par_iter())
                .zip(self.kx.par_iter())
                .for_each(|((outj, xj), kxj)| {
                    let mut value = T::default();
                    T::add_scaled_in_place(&mut value, self.sigma_g2, *kxj);
                    T::add_scaled_in_place(&mut value, self.sigma_e2, *xj);
                    *outj = value;
                });
        } else {
            for j in 0..output.len() {
                let mut value = T::default();
                T::add_scaled_in_place(&mut value, self.sigma_g2, self.kx[j]);
                T::add_scaled_in_place(&mut value, self.sigma_e2, input[j]);
                output[j] = value;
            }
        }
        Ok(())
    }
}

#[inline]
fn pcg_dot<T: PcgScalar>(a: &[T], b: &[T]) -> f64 {
    if a.len() >= PCG_PAR_THRESHOLD {
        a.par_iter()
            .zip(b.par_iter())
            .map(|(x, y)| T::dot_to_f64(*x, *y))
            .sum()
    } else {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| T::dot_to_f64(*x, *y))
            .sum()
    }
}

#[inline]
fn pcg_sub_assign<T: PcgScalar>(dst: &mut [T], src: &[T]) {
    if dst.len() >= PCG_PAR_THRESHOLD {
        dst.par_iter_mut()
            .zip(src.par_iter())
            .for_each(|(dstj, srcj)| T::sub_scaled_in_place(dstj, 1.0_f64, *srcj));
    } else {
        for j in 0..dst.len() {
            T::sub_scaled_in_place(&mut dst[j], 1.0_f64, src[j]);
        }
    }
}

#[inline]
fn pcg_update_solution_and_residual<T: PcgScalar>(
    x: &mut [T],
    r: &mut [T],
    p: &[T],
    ap: &[T],
    alpha: f64,
) {
    if x.len() >= PCG_PAR_THRESHOLD {
        x.par_iter_mut()
            .zip(r.par_iter_mut())
            .zip(p.par_iter().zip(ap.par_iter()))
            .for_each(|((xj, rj), (pj, apj))| {
                T::add_scaled_in_place(xj, alpha, *pj);
                T::sub_scaled_in_place(rj, alpha, *apj);
            });
    } else {
        for j in 0..x.len() {
            T::add_scaled_in_place(&mut x[j], alpha, p[j]);
            T::sub_scaled_in_place(&mut r[j], alpha, ap[j]);
        }
    }
}

#[inline]
fn pcg_update_direction<T: PcgScalar>(p: &mut [T], z: &[T], beta: f64) {
    if p.len() >= PCG_PAR_THRESHOLD {
        p.par_iter_mut()
            .zip(z.par_iter())
            .for_each(|(pj, zj)| *pj = T::update_direction(*zj, beta, *pj));
    } else {
        for j in 0..p.len() {
            p[j] = T::update_direction(z[j], beta, p[j]);
        }
    }
}

#[inline]
fn pcg_init_solution_buffer<T: PcgScalar>(
    x_out: &mut [T],
    b_len: usize,
    x0: Option<&[T]>,
) -> Result<(), String> {
    if x_out.len() != b_len {
        return Err(format!(
            "PCG output length mismatch: got {}, expected {}",
            x_out.len(),
            b_len
        ));
    }
    if let Some(guess) = x0 {
        if guess.len() != b_len {
            return Err(format!(
                "PCG initial guess length mismatch: got {}, expected {}",
                guess.len(),
                b_len
            ));
        }
        x_out.copy_from_slice(guess);
    } else {
        x_out.fill(T::default());
    }
    Ok(())
}

#[inline]
fn pcg_validate_matrix_shape<T>(
    name: &str,
    values: &[T],
    n_rows: usize,
    n_cols: usize,
) -> Result<(), String> {
    let expected = n_rows
        .checked_mul(n_cols)
        .ok_or_else(|| format!("PCG {name} shape overflow: rows={n_rows}, cols={n_cols}"))?;
    if values.len() != expected {
        return Err(format!(
            "PCG {name} length mismatch: got {}, expected {} (rows={} cols={})",
            values.len(),
            expected,
            n_rows,
            n_cols
        ));
    }
    Ok(())
}

#[inline]
fn pcg_copy_matrix_column<T: Copy>(
    matrix: &[T],
    n_rows: usize,
    n_cols: usize,
    col: usize,
    out: &mut [T],
) {
    if n_cols == 1 {
        out.copy_from_slice(matrix);
        return;
    }
    for row in 0..n_rows {
        out[row] = matrix[row * n_cols + col];
    }
}

#[inline]
fn pcg_store_matrix_column<T: Copy>(
    matrix: &mut [T],
    n_rows: usize,
    n_cols: usize,
    col: usize,
    values: &[T],
) {
    if n_cols == 1 {
        matrix.copy_from_slice(values);
        return;
    }
    for row in 0..n_rows {
        matrix[row * n_cols + col] = values[row];
    }
}

#[inline]
fn pcg_validate_variance_components(sigma_g2: f64, sigma_e2: f64) -> Result<(), String> {
    if !sigma_g2.is_finite() || sigma_g2 < 0.0 {
        return Err(format!(
            "PCG sigma_g2 must be finite and >= 0, got {sigma_g2}"
        ));
    }
    if !sigma_e2.is_finite() || sigma_e2 < 0.0 {
        return Err(format!(
            "PCG sigma_e2 must be finite and >= 0, got {sigma_e2}"
        ));
    }
    if sigma_g2 <= 0.0 && sigma_e2 <= 0.0 {
        return Err("PCG requires sigma_g2 > 0 or sigma_e2 > 0.".to_string());
    }
    Ok(())
}

#[inline]
fn pcg_normalize_plink_prefix(prefix: &str) -> String {
    let mut out = prefix.trim().to_string();
    let lower = out.to_ascii_lowercase();
    if lower.ends_with(".bed") || lower.ends_with(".bim") || lower.ends_with(".fam") {
        out.truncate(out.len().saturating_sub(4));
    }
    out
}

#[inline]
fn pcg_normalize_sample_idx(
    sample_idx: Vec<usize>,
    n_samples_full: usize,
) -> Result<Vec<usize>, String> {
    if n_samples_full == 0 {
        return Err("PCG sample index normalization requires n_samples_full > 0".to_string());
    }
    if sample_idx.is_empty() {
        return Ok((0..n_samples_full).collect());
    }
    if sample_idx.iter().any(|&idx| idx >= n_samples_full) {
        return Err("PCG sample_idx contains out-of-range sample index".to_string());
    }
    Ok(sample_idx)
}

#[derive(Clone, Debug)]
pub(crate) struct PcgSplmmNullModel {
    pub(crate) df: f64,
    pub(crate) ypy: f64,
    #[cfg(test)]
    pub(crate) sigma2: f64,
    pub(crate) py: Vec<f64>,
    pub(crate) xt_w_x_chol: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct PcgSplmmNullModelInfo {
    pub(crate) v_inv_y: PcgSolveInfo,
    pub(crate) v_inv_x: PcgMatrixSolveInfo,
}

#[derive(Clone, Debug)]
pub(crate) struct PcgSplmmRHatResult {
    pub(crate) n_markers_requested: usize,
    pub(crate) n_markers_used: usize,
    #[allow(dead_code)]
    pub(crate) solve_info: PcgMatrixSolveInfo,
}

#[inline]
fn pcg_solve_info(converged: bool, iters: usize, rel_res: f64) -> PcgSolveInfo {
    PcgSolveInfo {
        converged,
        iters,
        rel_res,
    }
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_into<T, FA, FM, FO>(
    x_out: &mut [T],
    b: &[T],
    x0: Option<&[T]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    mut apply_a: FA,
    mut apply_m_inv: FM,
    mut on_iteration: FO,
) -> Result<PcgSolveInfo, String>
where
    T: PcgScalar,
    FA: PcgOperator<T>,
    FM: PcgPreconditioner<T>,
    FO: FnMut(usize, usize, f64) -> Result<(), String>,
{
    let m = b.len();
    pcg_init_solution_buffer(x_out, m, x0)?;
    if m == 0 || max_iter == 0 {
        return Ok(pcg_solve_info(m == 0, 0, 0.0_f64));
    }

    let bnorm = pcg_dot(b, b).sqrt();
    if !bnorm.is_finite() {
        return Err("PCG invalid RHS norm.".to_string());
    }
    let denom_b = bnorm.max(1e-12_f64);

    let mut r = b.to_vec();
    let mut ap = vec![T::default(); m];
    if x0.is_some() {
        apply_a.apply(x_out, &mut ap)?;
        pcg_sub_assign(&mut r, &ap);
    }

    let mut z = vec![T::default(); m];
    apply_m_inv.apply(&r, &mut z)?;
    let mut p = z.clone();
    let mut rz_old = pcg_dot(&r, &z);
    let mut converged = false;
    let mut rel_res = (pcg_dot(&r, &r).sqrt() / denom_b).max(0.0_f64);
    let mut iters_done = 0usize;
    let tiny_use = tiny.max(1e-30_f64);
    let tol_use = tol.max(0.0_f64);

    on_iteration(0usize, max_iter, rel_res)?;
    if rel_res.is_finite() && rel_res <= tol_use {
        converged = true;
        return Ok(pcg_solve_info(converged, 0, rel_res));
    }

    for it in 0..max_iter {
        apply_a.apply(&p, &mut ap)?;
        let denom = pcg_dot(&p, &ap);
        if !denom.is_finite() || denom <= tiny_use {
            break;
        }
        let alpha = rz_old / denom;
        pcg_update_solution_and_residual(x_out, &mut r, &p, &ap, alpha);
        rel_res = (pcg_dot(&r, &r).sqrt() / denom_b).max(0.0_f64);
        iters_done = it + 1;
        on_iteration(iters_done, max_iter, rel_res)?;
        if rel_res.is_finite() && rel_res <= tol_use {
            converged = true;
            break;
        }

        apply_m_inv.apply(&r, &mut z)?;
        let rz_new = pcg_dot(&r, &z);
        if !rz_new.is_finite() || rz_new <= tiny_use {
            break;
        }
        let beta = rz_new / rz_old.max(tiny_use);
        pcg_update_direction(&mut p, &z, beta);
        rz_old = rz_new;
    }

    Ok(pcg_solve_info(converged, iters_done, rel_res))
}

pub(crate) fn pcg_solve<T, FA, FM, FO>(
    b: &[T],
    x0: Option<&[T]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    apply_a: FA,
    apply_m_inv: FM,
    on_iteration: FO,
) -> Result<PcgResult<T>, String>
where
    T: PcgScalar,
    FA: PcgOperator<T>,
    FM: PcgPreconditioner<T>,
    FO: FnMut(usize, usize, f64) -> Result<(), String>,
{
    let mut x = vec![T::default(); b.len()];
    let info = pcg_solve_into(
        &mut x,
        b,
        x0,
        max_iter,
        tol,
        tiny,
        apply_a,
        apply_m_inv,
        on_iteration,
    )?;
    Ok(PcgResult {
        x,
        converged: info.converged,
        iters: info.iters,
        rel_res: info.rel_res,
    })
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_matrix_into<T, FA, FM, FO>(
    x_out_row_major: &mut [T],
    rhs_row_major: &[T],
    n_rows: usize,
    n_cols: usize,
    x0_row_major: Option<&[T]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    apply_a: &mut FA,
    apply_m_inv: &mut FM,
    mut on_column_iteration: FO,
) -> Result<PcgMatrixSolveInfo, String>
where
    T: PcgScalar,
    FA: PcgOperator<T> + ?Sized,
    FM: PcgPreconditioner<T> + ?Sized,
    FO: FnMut(usize, usize, usize, f64) -> Result<(), String>,
{
    pcg_validate_matrix_shape("output matrix", x_out_row_major, n_rows, n_cols)?;
    pcg_validate_matrix_shape("RHS matrix", rhs_row_major, n_rows, n_cols)?;
    if let Some(guess) = x0_row_major {
        pcg_validate_matrix_shape("initial-guess matrix", guess, n_rows, n_cols)?;
    }

    let mut rhs_col = vec![T::default(); n_rows];
    let mut x_col = vec![T::default(); n_rows];
    let mut guess_col = x0_row_major.map(|_| vec![T::default(); n_rows]);
    let mut converged_all = true;
    let mut max_iters = 0usize;
    let mut max_rel_res = 0.0_f64;
    let mut column_info = Vec::with_capacity(n_cols);

    for col in 0..n_cols {
        pcg_copy_matrix_column(rhs_row_major, n_rows, n_cols, col, &mut rhs_col);
        let guess_slice = if let (Some(guess), Some(buf)) = (x0_row_major, guess_col.as_mut()) {
            pcg_copy_matrix_column(guess, n_rows, n_cols, col, buf);
            Some(buf.as_slice())
        } else {
            None
        };

        let info = pcg_solve_into(
            &mut x_col,
            &rhs_col,
            guess_slice,
            max_iter,
            tol,
            tiny,
            &mut *apply_a,
            &mut *apply_m_inv,
            |iter, iter_max, rel_res| on_column_iteration(col, iter, iter_max, rel_res),
        )?;
        pcg_store_matrix_column(x_out_row_major, n_rows, n_cols, col, &x_col);
        converged_all &= info.converged;
        max_iters = max_iters.max(info.iters);
        max_rel_res = if info.rel_res.is_finite() {
            max_rel_res.max(info.rel_res)
        } else {
            f64::INFINITY
        };
        column_info.push(info);
    }

    Ok(PcgMatrixSolveInfo {
        n_rows,
        n_cols,
        converged_all,
        max_iters,
        max_rel_res,
        column_info,
    })
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_matrix<T, FA, FM, FO>(
    rhs_row_major: &[T],
    n_rows: usize,
    n_cols: usize,
    x0_row_major: Option<&[T]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    apply_a: &mut FA,
    apply_m_inv: &mut FM,
    on_column_iteration: FO,
) -> Result<PcgMatrixResult<T>, String>
where
    T: PcgScalar,
    FA: PcgOperator<T> + ?Sized,
    FM: PcgPreconditioner<T> + ?Sized,
    FO: FnMut(usize, usize, usize, f64) -> Result<(), String>,
{
    let total = n_rows
        .checked_mul(n_cols)
        .ok_or_else(|| format!("PCG output shape overflow: rows={n_rows}, cols={n_cols}"))?;
    let mut x = vec![T::default(); total];
    let info = pcg_solve_matrix_into(
        &mut x,
        rhs_row_major,
        n_rows,
        n_cols,
        x0_row_major,
        max_iter,
        tol,
        tiny,
        apply_a,
        apply_m_inv,
        on_column_iteration,
    )?;
    Ok(PcgMatrixResult {
        x,
        n_rows: info.n_rows,
        n_cols: info.n_cols,
        converged_all: info.converged_all,
        max_iters: info.max_iters,
        max_rel_res: info.max_rel_res,
        column_info: info.column_info,
    })
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_v_inv_y_into<K, M, FO>(
    y_out: &mut [f64],
    y: &[f64],
    x0: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    k_operator: K,
    sigma_g2: f64,
    sigma_e2: f64,
    apply_m_inv: M,
    on_iteration: FO,
) -> Result<PcgSolveInfo, String>
where
    K: PcgOperator<f64>,
    M: PcgPreconditioner<f64>,
    FO: FnMut(usize, usize, f64) -> Result<(), String>,
{
    pcg_validate_variance_components(sigma_g2, sigma_e2)?;
    let v_operator = VarianceComponentOperator::new(k_operator, sigma_g2, sigma_e2);
    pcg_solve_into(
        y_out,
        y,
        x0,
        max_iter,
        tol,
        tiny,
        v_operator,
        apply_m_inv,
        on_iteration,
    )
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_v_inv_y<K, M, FO>(
    y: &[f64],
    x0: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    k_operator: K,
    sigma_g2: f64,
    sigma_e2: f64,
    apply_m_inv: M,
    on_iteration: FO,
) -> Result<PcgResult<f64>, String>
where
    K: PcgOperator<f64>,
    M: PcgPreconditioner<f64>,
    FO: FnMut(usize, usize, f64) -> Result<(), String>,
{
    let mut y_out = vec![0.0_f64; y.len()];
    let info = pcg_solve_v_inv_y_into(
        &mut y_out,
        y,
        x0,
        max_iter,
        tol,
        tiny,
        k_operator,
        sigma_g2,
        sigma_e2,
        apply_m_inv,
        on_iteration,
    )?;
    Ok(PcgResult {
        x: y_out,
        converged: info.converged,
        iters: info.iters,
        rel_res: info.rel_res,
    })
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_v_inv_x_into<K, M, FO>(
    x_out_row_major: &mut [f64],
    x_row_major: &[f64],
    n_rows: usize,
    n_cols: usize,
    x0_row_major: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    k_operator: K,
    sigma_g2: f64,
    sigma_e2: f64,
    apply_m_inv: M,
    on_column_iteration: FO,
) -> Result<PcgMatrixSolveInfo, String>
where
    K: PcgOperator<f64>,
    M: PcgPreconditioner<f64>,
    FO: FnMut(usize, usize, usize, f64) -> Result<(), String>,
{
    pcg_validate_variance_components(sigma_g2, sigma_e2)?;
    let mut v_operator = VarianceComponentOperator::new(k_operator, sigma_g2, sigma_e2);
    let mut preconditioner = apply_m_inv;
    pcg_solve_matrix_into(
        x_out_row_major,
        x_row_major,
        n_rows,
        n_cols,
        x0_row_major,
        max_iter,
        tol,
        tiny,
        &mut v_operator,
        &mut preconditioner,
        on_column_iteration,
    )
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_v_inv_x<K, M, FO>(
    x_row_major: &[f64],
    n_rows: usize,
    n_cols: usize,
    x0_row_major: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    k_operator: K,
    sigma_g2: f64,
    sigma_e2: f64,
    apply_m_inv: M,
    on_column_iteration: FO,
) -> Result<PcgMatrixResult<f64>, String>
where
    K: PcgOperator<f64>,
    M: PcgPreconditioner<f64>,
    FO: FnMut(usize, usize, usize, f64) -> Result<(), String>,
{
    let total = n_rows
        .checked_mul(n_cols)
        .ok_or_else(|| format!("PCG output shape overflow: rows={n_rows}, cols={n_cols}"))?;
    let mut x_out = vec![0.0_f64; total];
    let info = pcg_solve_v_inv_x_into(
        &mut x_out,
        x_row_major,
        n_rows,
        n_cols,
        x0_row_major,
        max_iter,
        tol,
        tiny,
        k_operator,
        sigma_g2,
        sigma_e2,
        apply_m_inv,
        on_column_iteration,
    )?;
    Ok(PcgMatrixResult {
        x: x_out,
        n_rows: info.n_rows,
        n_cols: info.n_cols,
        converged_all: info.converged_all,
        max_iters: info.max_iters,
        max_rel_res: info.max_rel_res,
        column_info: info.column_info,
    })
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_v_inv_y_packed_bed<'a, M, FO>(
    packed: Cow<'a, [u8]>,
    n_samples_full: usize,
    bed_cfg: PcgGrmBedConfig,
    y: &[f64],
    x0: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    sigma_g2: f64,
    sigma_e2: f64,
    apply_m_inv: M,
    on_iteration: FO,
) -> Result<PcgResult<f64>, String>
where
    M: PcgPreconditioner<f64>,
    FO: FnMut(usize, usize, f64) -> Result<(), String>,
{
    let operator = PcgGrmBedOperator::from_packed_rows(packed, n_samples_full, bed_cfg)?;
    pcg_solve_v_inv_y(
        y,
        x0,
        max_iter,
        tol,
        tiny,
        operator,
        sigma_g2,
        sigma_e2,
        apply_m_inv,
        on_iteration,
    )
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_v_inv_x_packed_bed<'a, M, FO>(
    packed: Cow<'a, [u8]>,
    n_samples_full: usize,
    bed_cfg: PcgGrmBedConfig,
    x_row_major: &[f64],
    n_rows: usize,
    n_cols: usize,
    x0_row_major: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    sigma_g2: f64,
    sigma_e2: f64,
    apply_m_inv: M,
    on_column_iteration: FO,
) -> Result<PcgMatrixResult<f64>, String>
where
    M: PcgPreconditioner<f64>,
    FO: FnMut(usize, usize, usize, f64) -> Result<(), String>,
{
    let operator = PcgGrmBedOperator::from_packed_rows(packed, n_samples_full, bed_cfg)?;
    pcg_solve_v_inv_x(
        x_row_major,
        n_rows,
        n_cols,
        x0_row_major,
        max_iter,
        tol,
        tiny,
        operator,
        sigma_g2,
        sigma_e2,
        apply_m_inv,
        on_column_iteration,
    )
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_v_inv_y_mmap_bed<M, FO>(
    prefix: &str,
    bed_cfg: PcgGrmBedConfig,
    y: &[f64],
    x0: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    sigma_g2: f64,
    sigma_e2: f64,
    apply_m_inv: M,
    on_iteration: FO,
) -> Result<PcgResult<f64>, String>
where
    M: PcgPreconditioner<f64>,
    FO: FnMut(usize, usize, f64) -> Result<(), String>,
{
    let operator = PcgGrmBedOperator::from_bed_mmap_prefix(prefix, bed_cfg)?;
    pcg_solve_v_inv_y(
        y,
        x0,
        max_iter,
        tol,
        tiny,
        operator,
        sigma_g2,
        sigma_e2,
        apply_m_inv,
        on_iteration,
    )
}

#[allow(dead_code)]
pub(crate) fn pcg_solve_v_inv_x_mmap_bed<M, FO>(
    prefix: &str,
    bed_cfg: PcgGrmBedConfig,
    x_row_major: &[f64],
    n_rows: usize,
    n_cols: usize,
    x0_row_major: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
    tiny: f64,
    sigma_g2: f64,
    sigma_e2: f64,
    apply_m_inv: M,
    on_column_iteration: FO,
) -> Result<PcgMatrixResult<f64>, String>
where
    M: PcgPreconditioner<f64>,
    FO: FnMut(usize, usize, usize, f64) -> Result<(), String>,
{
    let operator = PcgGrmBedOperator::from_bed_mmap_prefix(prefix, bed_cfg)?;
    pcg_solve_v_inv_x(
        x_row_major,
        n_rows,
        n_cols,
        x0_row_major,
        max_iter,
        tol,
        tiny,
        operator,
        sigma_g2,
        sigma_e2,
        apply_m_inv,
        on_column_iteration,
    )
}

/// Deterministic SplitMix64 PRNG for reproducible Nyström random test matrices.
#[cfg(test)]
#[inline]
fn nystrom_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
#[inline]
fn nystrom_uniform01(state: &mut u64) -> f64 {
    let bits = nystrom_splitmix64(state) >> 11;
    ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
}

/// Generates a deterministic `r x n` row-major matrix `Omega^T` whose `r` rows
/// are orthonormal (`Omega^T Omega = I_r`), suitable for randomized Nyström sketching.
#[cfg(test)]
pub(crate) fn generate_orthonormal_omega_t(n: usize, r: usize, seed: u64) -> Vec<f64> {
    let eff_r = r.min(n);
    if n == 0 || eff_r == 0 {
        return Vec::new();
    }
    let mut omega_t = vec![0.0_f64; eff_r * n];
    let mut state = seed ^ 0x517c_c1b7_2722_0a95;
    let two_pi = std::f64::consts::TAU;
    for k in 0..eff_r {
        let row = &mut omega_t[k * n..(k + 1) * n];
        let mut i = 0usize;
        while i < n {
            let u1 = nystrom_uniform01(&mut state).max(1e-15);
            let u2 = nystrom_uniform01(&mut state);
            let mag = (-2.0 * u1.ln()).sqrt();
            row[i] = mag * (two_pi * u2).cos();
            if i + 1 < n {
                row[i + 1] = mag * (two_pi * u2).sin();
            }
            i += 2;
        }
    }
    // BLAS-3 Gram orthonormalization: G = Omega^T Omega = V diag(d) V^T,
    // Q^T = diag(d^{-1/2}) V^T Omega^T (O(n * r^2) via multi-threaded DGEMM instead of
    // single-threaded scalar MGS which stalls for minutes at N=500k, r=512).
    let mut gram = vec![0.0_f64; eff_r * eff_r];
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            eff_r as CblasInt,
            eff_r as CblasInt,
            n as CblasInt,
            1.0,
            omega_t.as_ptr(),
            n as CblasInt,
            omega_t.as_ptr(),
            n as CblasInt,
            0.0,
            gram.as_mut_ptr(),
            eff_r as CblasInt,
        );
    }
    for i in 0..eff_r {
        for j in (i + 1)..eff_r {
            let avg = 0.5 * (gram[i * eff_r + j] + gram[j * eff_r + i]);
            gram[i * eff_r + j] = avg;
            gram[j * eff_r + i] = avg;
        }
    }
    if let Ok((evals, evecs, _)) = symmetric_eigh_f64_row_major(&gram, eff_r) {
        let max_ev = evals.last().copied().unwrap_or(0.0).max(0.0);
        let ev_cut = (max_ev * 1e-12).max(1e-24);
        let mut t_mat = vec![0.0_f64; eff_r * eff_r];
        for j in 0..eff_r {
            let ev = evals[j];
            let inv_sq = if ev > ev_cut { 1.0 / ev.sqrt() } else { 0.0 };
            let row_off = j * eff_r;
            for i in 0..eff_r {
                t_mat[row_off + i] = inv_sq * evecs[i * eff_r + j];
            }
        }
        let mut out = vec![0.0_f64; eff_r * n];
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                eff_r as CblasInt,
                n as CblasInt,
                eff_r as CblasInt,
                1.0,
                t_mat.as_ptr(),
                eff_r as CblasInt,
                omega_t.as_ptr(),
                n as CblasInt,
                0.0,
                out.as_mut_ptr(),
                n as CblasInt,
            );
        }
        return out;
    }
    omega_t
}

/// Computes a sub-linear adaptive Nyström sketch rank `min(n/6, 6*sqrt(n)).clamp(32, 512)`
/// for sample size `n` and marker count `m` (returns `None` when `n < 128` or `m < 64`).
#[inline]
pub(crate) fn adaptive_nystrom_rank(n: usize, m: usize) -> Option<usize> {
    if n < 128 || m < 64 {
        return None;
    }
    let linear = n / 6;
    let sublinear = (6.0 * (n as f64).sqrt()).round() as usize;
    let r = linear
        .min(sublinear)
        .clamp(32, 512)
        .min(n.saturating_sub(1));
    if r == 0 {
        None
    } else {
        Some(r)
    }
}

/// Randomized Nyström spectral preconditioner for `A = K + lambda * I_n` (`K >= 0`, `lambda > 0`).
///
/// Approximates `K ~ U diag(mu) U^T` from a single sketch `Y = K Omega` and applies
/// `(U diag(mu) U^T + lambda I)^{-1} v = (1/lambda) * (v - U diag(mu / (mu + lambda)) U^T v)`
/// in `O(n * eff_r)` per PCG iteration.
#[derive(Clone, Debug)]
pub(crate) struct NystromPreconditioner {
    n: usize,
    eff_r: usize,
    #[allow(dead_code)]
    lambda: f64,
    inv_lambda_f64: f64,
    inv_lambda_f32: f32,
    /// Descending Nyström eigenvalues `mu_k > 0`, length `eff_r` (shared across traits with same basis).
    mu: std::sync::Arc<Vec<f64>>,
    /// `mu_k / (mu_k + lambda)` in f64/f32, length `eff_r`.
    weights_f64: Vec<f64>,
    weights_f32: Vec<f32>,
    /// Orthonormal eigenvectors stored row-major as `eff_r x n` (`U^T`), shared via `Arc`.
    u_t_f64: std::sync::Arc<Vec<f64>>,
    u_t_f32: std::sync::Arc<Vec<f32>>,
    /// Reusable scratch buffer of length `eff_r`.
    work_f64: Vec<f64>,
    work_f32: Vec<f32>,
}

impl NystromPreconditioner {
    /// Builds a Nyström preconditioner from `omega_t` (`r x n`, orthonormal rows) and
    /// `y_t` (`r x n`, where row `k` is `K * omega_k`), for `A = K + lambda * I_n`.
    #[cfg(test)]
    pub(crate) fn from_sketch(
        omega_t: &[f64],
        y_t: &[f64],
        n: usize,
        r: usize,
        lambda: f64,
    ) -> Result<Self, String> {
        Self::from_sketch_owned(omega_t.to_vec(), y_t.to_vec(), n, r, lambda)
    }

    /// Owned variant of [`Self::from_sketch`] that reuses `omega_t` and `y_t` in-place
    /// so peak memory stays at 2 `r x n` f64 buffers instead of 5.
    pub(crate) fn from_sketch_owned(
        mut omega_t: Vec<f64>,
        mut y_t: Vec<f64>,
        n: usize,
        r: usize,
        lambda: f64,
    ) -> Result<Self, String> {
        if n == 0 || r == 0 {
            return Err("NystromPreconditioner::from_sketch requires n > 0 and r > 0".to_string());
        }
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(format!(
                "NystromPreconditioner::from_sketch requires finite lambda > 0, got {lambda}"
            ));
        }
        let expected = r
            .checked_mul(n)
            .ok_or_else(|| "NystromPreconditioner::from_sketch dimension overflow".to_string())?;
        if omega_t.len() != expected || y_t.len() != expected {
            return Err(format!(
                "NystromPreconditioner::from_sketch length mismatch: omega_t={}, y_t={}, expected={}",
                omega_t.len(),
                y_t.len(),
                expected
            ));
        }

        // Shift nu = 1e-10 * ||Y||_F for numerical stability on near-singular sketches.
        let y_frob = y_t.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if !y_frob.is_finite() || y_frob <= 1e-30 {
            return Ok(Self {
                n,
                eff_r: 0,
                lambda,
                inv_lambda_f64: 1.0 / lambda,
                inv_lambda_f32: (1.0 / lambda) as f32,
                mu: std::sync::Arc::new(Vec::new()),
                weights_f64: Vec::new(),
                weights_f32: Vec::new(),
                u_t_f64: std::sync::Arc::new(Vec::new()),
                u_t_f32: std::sync::Arc::new(Vec::new()),
                work_f64: Vec::new(),
                work_f32: Vec::new(),
            });
        }
        let nu = (1e-10 * y_frob).max(1e-15);
        // Compute Y_nu = Y + nu * Omega in-place inside `y_t`.
        for i in 0..expected {
            y_t[i] += nu * omega_t[i];
        }

        // B = Omega^T Y_nu (r x r) = omega_t (r x n) * y_nu_t^T (n x r)
        let mut b_mat = vec![0.0_f64; r * r];
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                r as CblasInt,
                r as CblasInt,
                n as CblasInt,
                1.0,
                omega_t.as_ptr(),
                n as CblasInt,
                y_t.as_ptr(),
                n as CblasInt,
                0.0,
                b_mat.as_mut_ptr(),
                r as CblasInt,
            );
        }
        for i in 0..r {
            for j in (i + 1)..r {
                let avg = 0.5 * (b_mat[i * r + j] + b_mat[j * r + i]);
                b_mat[i * r + j] = avg;
                b_mat[j * r + i] = avg;
            }
        }

        // Eigendecompose B = V diag(d) V^T (evals ascending; evecs columns of v_mat).
        let (b_evals, b_evecs, _) = symmetric_eigh_f64_row_major(&b_mat, r)?;
        let d_max = b_evals.iter().copied().fold(0.0_f64, f64::max);
        let d_thresh = (1e-12 * d_max).max(1e-15);
        let kept_b: Vec<usize> = (0..r).filter(|&j| b_evals[j] > d_thresh).collect();
        let r1 = kept_b.len();
        if r1 == 0 {
            return Ok(Self {
                n,
                eff_r: 0,
                lambda,
                inv_lambda_f64: 1.0 / lambda,
                inv_lambda_f32: (1.0 / lambda) as f32,
                mu: std::sync::Arc::new(Vec::new()),
                weights_f64: Vec::new(),
                weights_f32: Vec::new(),
                u_t_f64: std::sync::Arc::new(Vec::new()),
                u_t_f32: std::sync::Arc::new(Vec::new()),
                work_f64: Vec::new(),
                work_f32: Vec::new(),
            });
        }

        // Form S = D_1^{-1/2} V_1^T (r1 x r), then reuse `omega_t` to store C^T = S * Y_nu^T (r1 x n).
        let mut s_mat = vec![0.0_f64; r1 * r];
        for (row_idx, &col_old) in kept_b.iter().enumerate() {
            let inv_sqrt_d = 1.0 / b_evals[col_old].sqrt();
            for j in 0..r {
                s_mat[row_idx * r + j] = b_evecs[j * r + col_old] * inv_sqrt_d;
            }
        }
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                r1 as CblasInt,
                n as CblasInt,
                r as CblasInt,
                1.0,
                s_mat.as_ptr(),
                r as CblasInt,
                y_t.as_ptr(),
                n as CblasInt,
                0.0,
                omega_t.as_mut_ptr(),
                n as CblasInt,
            );
        }
        omega_t.truncate(r1 * n);
        let c_t = omega_t;

        // Gram matrix G = C^T C (r1 x r1) = c_t * c_t^T
        let mut g_mat = vec![0.0_f64; r1 * r1];
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                r1 as CblasInt,
                r1 as CblasInt,
                n as CblasInt,
                1.0,
                c_t.as_ptr(),
                n as CblasInt,
                c_t.as_ptr(),
                n as CblasInt,
                0.0,
                g_mat.as_mut_ptr(),
                r1 as CblasInt,
            );
        }
        for i in 0..r1 {
            for j in (i + 1)..r1 {
                let avg = 0.5 * (g_mat[i * r1 + j] + g_mat[j * r1 + i]);
                g_mat[i * r1 + j] = avg;
                g_mat[j * r1 + i] = avg;
            }
        }

        // Eigendecompose G = W diag(s) W^T; Nyström eigenvalues mu_k = max(s_k - nu, 0).
        let (g_evals, g_evecs, _) = symmetric_eigh_f64_row_major(&g_mat, r1)?;
        let mu_max = g_evals
            .iter()
            .map(|&s| (s - nu).max(0.0))
            .fold(0.0_f64, f64::max);
        let mu_thresh = (1e-12 * mu_max).max(0.0);

        // Keep modes in descending order of mu_k.
        let mut kept_g: Vec<(usize, f64, f64)> = Vec::with_capacity(r1);
        for j in (0..r1).rev() {
            let s_val = g_evals[j];
            let mu_val = (s_val - nu).max(0.0);
            if s_val > 1e-15 && mu_val > mu_thresh {
                kept_g.push((j, s_val, mu_val));
            }
        }
        let eff_r = kept_g.len();
        if eff_r == 0 {
            return Ok(Self {
                n,
                eff_r: 0,
                lambda,
                inv_lambda_f64: 1.0 / lambda,
                inv_lambda_f32: (1.0 / lambda) as f32,
                mu: std::sync::Arc::new(Vec::new()),
                weights_f64: Vec::new(),
                weights_f32: Vec::new(),
                u_t_f64: std::sync::Arc::new(Vec::new()),
                u_t_f32: std::sync::Arc::new(Vec::new()),
                work_f64: Vec::new(),
                work_f32: Vec::new(),
            });
        }

        // Form T = diag(s_k^{-1/2}) W_keep^T (eff_r x r1), then reuse `y_t` to store U^T = T * C^T (eff_r x n).
        let mut t_mat = vec![0.0_f64; eff_r * r1];
        let mut mu = Vec::with_capacity(eff_r);
        for (row_idx, &(col_old, s_val, mu_val)) in kept_g.iter().enumerate() {
            mu.push(mu_val);
            let inv_sigma = 1.0 / s_val.sqrt();
            for j in 0..r1 {
                t_mat[row_idx * r1 + j] = g_evecs[j * r1 + col_old] * inv_sigma;
            }
        }
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                eff_r as CblasInt,
                n as CblasInt,
                r1 as CblasInt,
                1.0,
                t_mat.as_ptr(),
                r1 as CblasInt,
                c_t.as_ptr(),
                n as CblasInt,
                0.0,
                y_t.as_mut_ptr(),
                n as CblasInt,
            );
        }
        drop(c_t);
        y_t.truncate(eff_r * n);
        y_t.shrink_to_fit();
        let u_t_f64 = y_t;
        let u_t_f32: Vec<f32> = u_t_f64.iter().map(|&v| v as f32).collect();
        let weights_f64: Vec<f64> = mu.iter().map(|&m| m / (m + lambda)).collect();
        let weights_f32: Vec<f32> = weights_f64.iter().map(|&w| w as f32).collect();

        Ok(Self {
            n,
            eff_r,
            lambda,
            inv_lambda_f64: 1.0 / lambda,
            inv_lambda_f32: (1.0 / lambda) as f32,
            mu: std::sync::Arc::new(mu),
            weights_f64,
            weights_f32,
            u_t_f64: std::sync::Arc::new(u_t_f64),
            u_t_f32: std::sync::Arc::new(u_t_f32),
            work_f64: vec![0.0_f64; eff_r],
            work_f32: vec![0.0_f32; eff_r],
        })
    }

    /// Owned variant that performs orthogonalization and small-matrix eigendecomposition
    /// in `f64`, then drops `u_t_f64` and retains only the `f32` eigenvector basis (~66.7%
    /// lower resident memory for `f32` PCG operators).
    pub(crate) fn from_sketch_owned_f32_only(
        omega_t: Vec<f64>,
        y_t: Vec<f64>,
        n: usize,
        r: usize,
        lambda: f64,
    ) -> Result<Self, String> {
        let mut precond = Self::from_sketch_owned(omega_t, y_t, n, r, lambda)?;
        precond.u_t_f64 = std::sync::Arc::new(Vec::new());
        Ok(precond)
    }

    /// Creates a lightweight sibling preconditioner sharing the exact same `Arc` eigenvector
    /// basis (`U^T` and `mu`) with a different `lambda` in `O(eff_r)` time and zero basis copy.
    pub(crate) fn with_lambda(&self, lambda: f64) -> Result<Self, String> {
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(format!(
                "NystromPreconditioner::with_lambda requires finite lambda > 0, got {lambda}"
            ));
        }
        let weights_f64: Vec<f64> = self.mu.iter().map(|&m| m / (m + lambda)).collect();
        let weights_f32: Vec<f32> = weights_f64.iter().map(|&w| w as f32).collect();
        Ok(Self {
            n: self.n,
            eff_r: self.eff_r,
            lambda,
            inv_lambda_f64: 1.0 / lambda,
            inv_lambda_f32: (1.0 / lambda) as f32,
            mu: std::sync::Arc::clone(&self.mu),
            weights_f64,
            weights_f32,
            u_t_f64: std::sync::Arc::clone(&self.u_t_f64),
            u_t_f32: std::sync::Arc::clone(&self.u_t_f32),
            work_f64: vec![0.0_f64; self.eff_r],
            work_f32: vec![0.0_f32; self.eff_r],
        })
    }

    #[cfg(test)]
    pub(crate) fn shares_basis_with(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.u_t_f32, &other.u_t_f32)
            && std::sync::Arc::ptr_eq(&self.mu, &other.mu)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn eff_rank(&self) -> usize {
        self.eff_r
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn top_eigenvalue(&self) -> f64 {
        self.mu.first().copied().unwrap_or(0.0)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn min_eigenvalue(&self) -> f64 {
        self.mu.last().copied().unwrap_or(0.0)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn eigenvalues(&self) -> &[f64] {
        &self.mu
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn eigenvectors_t_f32(&self) -> &[f32] {
        &self.u_t_f32
    }

    /// Updates `lambda` in `O(eff_r)` without rebuilding the Nyström eigenspace.
    #[allow(dead_code)]
    pub(crate) fn update_lambda(&mut self, lambda: f64) -> Result<(), String> {
        if !lambda.is_finite() || lambda <= 0.0 {
            return Err(format!(
                "NystromPreconditioner::update_lambda requires finite lambda > 0, got {lambda}"
            ));
        }
        self.lambda = lambda;
        self.inv_lambda_f64 = 1.0 / lambda;
        self.inv_lambda_f32 = (1.0 / lambda) as f32;
        for (k, &m) in self.mu.iter().enumerate() {
            let w = m / (m + lambda);
            self.weights_f64[k] = w;
            self.weights_f32[k] = w as f32;
        }
        Ok(())
    }
}

impl PcgPreconditioner<f64> for NystromPreconditioner {
    fn apply(&mut self, rhs: &[f64], output: &mut [f64]) -> Result<(), String> {
        if rhs.len() != self.n || output.len() != self.n {
            return Err(format!(
                "NystromPreconditioner<f64> length mismatch: rhs={}, out={}, n={}",
                rhs.len(),
                output.len(),
                self.n
            ));
        }
        let inv_lam = self.inv_lambda_f64;
        if self.eff_r == 0 {
            for i in 0..self.n {
                output[i] = rhs[i] * inv_lam;
            }
            return Ok(());
        }
        let n = self.n;
        let r = self.eff_r;
        let has_f64_basis = self.u_t_f64.len() >= r * n;
        if has_f64_basis {
            for k in 0..r {
                let row = &self.u_t_f64[k * n..(k + 1) * n];
                let mut dot = 0.0_f64;
                for i in 0..n {
                    dot += row[i] * rhs[i];
                }
                self.work_f64[k] = dot * self.weights_f64[k];
            }
            output.copy_from_slice(rhs);
            for k in 0..r {
                let w = self.work_f64[k];
                let row = &self.u_t_f64[k * n..(k + 1) * n];
                for i in 0..n {
                    output[i] -= w * row[i];
                }
            }
        } else {
            for k in 0..r {
                let row = &self.u_t_f32[k * n..(k + 1) * n];
                let mut dot = 0.0_f64;
                for i in 0..n {
                    dot += (row[i] as f64) * rhs[i];
                }
                self.work_f64[k] = dot * self.weights_f64[k];
            }
            output.copy_from_slice(rhs);
            for k in 0..r {
                let w = self.work_f64[k];
                let row = &self.u_t_f32[k * n..(k + 1) * n];
                for i in 0..n {
                    output[i] -= w * (row[i] as f64);
                }
            }
        }
        for v in output.iter_mut() {
            *v *= inv_lam;
        }
        Ok(())
    }
}

impl PcgPreconditioner<f32> for NystromPreconditioner {
    fn apply(&mut self, rhs: &[f32], output: &mut [f32]) -> Result<(), String> {
        if rhs.len() != self.n || output.len() != self.n {
            return Err(format!(
                "NystromPreconditioner<f32> length mismatch: rhs={}, out={}, n={}",
                rhs.len(),
                output.len(),
                self.n
            ));
        }
        let inv_lam = self.inv_lambda_f32;
        if self.eff_r == 0 {
            for i in 0..self.n {
                output[i] = rhs[i] * inv_lam;
            }
            return Ok(());
        }
        let n = self.n;
        let r = self.eff_r;
        for k in 0..r {
            let row = &self.u_t_f32[k * n..(k + 1) * n];
            let mut dot = 0.0_f64;
            for i in 0..n {
                dot += (row[i] as f64) * (rhs[i] as f64);
            }
            self.work_f32[k] = (dot * self.weights_f64[k]) as f32;
        }
        output.copy_from_slice(rhs);
        for k in 0..r {
            let w = self.work_f32[k];
            let row = &self.u_t_f32[k * n..(k + 1) * n];
            for i in 0..n {
                output[i] -= w * row[i];
            }
        }
        for v in output.iter_mut() {
            *v *= inv_lam;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nystrom_preconditioner_accelerates_ill_conditioned_spd_pcg() {
        // Construct a dense SPD kinship-like matrix K = Z Z^T / m with strong low-rank structure.
        let n = 128usize;
        let m = 256usize;
        let lambda = 0.08_f64; // high heritability (h2 ~ 0.93)

        // Generate synthetic structured genotype matrix Z (n x m) with 8 strong population factors.
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut z = vec![0.0_f64; n * m];
        let mut factors = vec![0.0_f64; n * 8];
        for v in factors.iter_mut() {
            *v = nystrom_uniform01(&mut state) * 2.0 - 1.0;
        }
        for j in 0..m {
            let f_idx = j % 8;
            let strength = 2.5 / ((f_idx + 1) as f64).sqrt();
            for i in 0..n {
                let noise = (nystrom_uniform01(&mut state) - 0.5) * 0.8;
                z[i * m + j] = strength * factors[i * 8 + f_idx] + noise;
            }
        }
        // Build K = Z Z^T / m (n x n).
        let mut k_mat = vec![0.0_f64; n * n];
        let inv_m = 1.0 / (m as f64);
        for i in 0..n {
            for j in i..n {
                let mut s = 0.0;
                for col in 0..m {
                    s += z[i * m + col] * z[j * m + col];
                }
                let val = s * inv_m;
                k_mat[i * n + j] = val;
                k_mat[j * n + i] = val;
            }
        }

        // RHS vector b.
        let mut b = vec![0.0_f64; n];
        for v in b.iter_mut() {
            *v = nystrom_uniform01(&mut state) * 2.0 - 1.0;
        }

        let make_op = || {
            let k_ref = &k_mat;
            pcg_operator_fn(move |x: &[f64], out: &mut [f64]| {
                for i in 0..n {
                    let mut s = lambda * x[i];
                    let row = &k_ref[i * n..(i + 1) * n];
                    for j in 0..n {
                        s += row[j] * x[j];
                    }
                    out[i] = s;
                }
                Ok(())
            })
        };

        let res_cg = pcg_solve(&b, None, 300, 1e-8, 1e-20, make_op(), IdentityPreconditioner, |_, _, _| Ok(()))
            .expect("CG should succeed");
        assert!(res_cg.converged, "CG should converge");

        // Build Nyström sketch Y = K Omega (rank r = 24).
        let r = 24usize;
        let omega_t = generate_orthonormal_omega_t(n, r, 42);
        let mut y_t = vec![0.0_f64; r * n];
        for k in 0..r {
            let om = &omega_t[k * n..(k + 1) * n];
            let y_row = &mut y_t[k * n..(k + 1) * n];
            for i in 0..n {
                let mut s = 0.0;
                let row = &k_mat[i * n..(i + 1) * n];
                for j in 0..n {
                    s += row[j] * om[j];
                }
                y_row[i] = s;
            }
        }
        let mut precond =
            NystromPreconditioner::from_sketch(&omega_t, &y_t, n, r, lambda).expect("Nystrom build");
        assert!(precond.eff_rank() >= 8);

        let res_pcg = pcg_solve(&b, None, 300, 1e-8, 1e-20, make_op(), &mut precond, |_, _, _| Ok(()))
            .expect("Nystrom PCG should succeed");
        assert!(res_pcg.converged, "Nystrom PCG should converge");
        assert!(
            res_pcg.iters * 2 <= res_cg.iters,
            "Expected Nystrom PCG ({} iters) to cut iterations by >=2x vs CG ({} iters)",
            res_pcg.iters,
            res_cg.iters
        );

        // Solutions must match to high accuracy.
        let max_diff = res_cg
            .x
            .iter()
            .zip(res_pcg.x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-5,
            "Solutions differ too much: max_diff={max_diff}"
        );
    }

    #[test]
    fn nystrom_with_lambda_shares_arc_basis_and_matches_fresh_build() {
        let n = 48usize;
        let rank_k = 8usize;
        let r = 12usize;
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0_f64;
                for c in 0..rank_k {
                    let wi = (((i + 1) * (c + 3)) as f64 * 0.23).sin();
                    let wj = (((j + 1) * (c + 3)) as f64 * 0.23).sin();
                    s += ((rank_k - c) as f64 * 10.0) * wi * wj;
                }
                a[i * n + j] = s;
            }
        }
        let mut omega_t = vec![0.0_f64; r * n];
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        for v in omega_t.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (((state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        }
        let mut y_t = vec![0.0_f64; r * n];
        for k in 0..r {
            for i in 0..n {
                let mut acc = 0.0_f64;
                for j in 0..n {
                    acc += a[i * n + j] * omega_t[k * n + j];
                }
                y_t[k * n + i] = acc;
            }
        }
        let base = NystromPreconditioner::from_sketch_owned_f32_only(
            omega_t.clone(),
            y_t.clone(),
            n,
            r,
            0.25,
        )
        .expect("base build");
        let mut sibling = base.with_lambda(3.5).expect("sibling with_lambda");
        assert!(base.shares_basis_with(&sibling), "sibling must share Arc basis");
        let mut fresh = NystromPreconditioner::from_sketch_owned_f32_only(omega_t, y_t, n, r, 3.5)
            .expect("fresh build");

        let rhs: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).cos()).collect();
        let mut out_sib = vec![0.0_f32; n];
        let mut out_fresh = vec![0.0_f32; n];
        sibling.apply(&rhs, &mut out_sib).expect("sibling apply");
        fresh.apply(&rhs, &mut out_fresh).expect("fresh apply");
        let max_diff = out_sib
            .iter()
            .zip(out_fresh.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-6, "with_lambda mismatch: max_diff={max_diff}");
    }
}
