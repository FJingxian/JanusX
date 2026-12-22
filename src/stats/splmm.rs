// SparseLMM exact scan on the lambda-only sparse-Cholesky scale:
// V_lambda = K_sparse + lambda I
// P_lambda = V_lambda^{-1} - V_lambda^{-1}X(X'V_lambda^{-1}X)^{-1}X'V_lambda^{-1}
// beta_hat = (g' P_lambda y) / (g' P_lambda g)
// sigma2_hat = (y' P_lambda y) / (n - rank(X) - 1)
// se(beta_hat) = sqrt(sigma2_hat / (g' P_lambda g))
//
// Exact SparseLMM keeps lambda, P_lambda, and sigma2 on one internal scale from null fit
// through the per-SNP sparse solve, without a separate external variance rescaling chain.

use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::Bound;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;
use rand::SeedableRng;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::assoc2tsv::{
    append_assoc_block_from_arrays, append_assoc_block_from_core_sites, AssocArraysBlock,
    AssocCoreSitesBlock, AssocMissBlock, AssocResultCols, AssocResultLayout,
};
use crate::bedmath::adaptive_grm_block_rows;
use crate::bedmath::{
    decode_mean_imputed_additive_packed_block_rows_f32,
    decode_mean_imputed_additive_packed_row_f32, packed_byte_lut,
};
use crate::blas::{cblas_dgemm_dispatch, CblasInt, CBLAS_COL_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS};
use crate::cholesky::{
    sparse_cholesky_analyze_subset_jxgrm_path_cached_with_progress, sparse_jxgrm_header_n_samples,
    subset_sparse_grm_csc, MmapSparseGrmCsc, SparseGrmCscView, SparseJxgrmAnalyzeProgressStage,
    SparseJxgrmCholesky, SparseJxgrmCholeskyAnalysis, SparseJxgrmSolveWorkspace,
};
use crate::decode::{
    decode_indexed_row_model_into_f64, decode_packed_row_model_enum_into_f64, AdditiveDecodePlan,
    PackedGeneticModel, PackedRowDecodeSource,
};
use crate::gfcore::{
    block_rows_from_memory_target_mb, parse_positive_env_f64, read_fam, BimChunkReader,
};
use crate::gfreader::{
    count_packed_row_counts, count_packed_row_counts_selected_prevalidated,
    count_packed_row_counts_selected_with_excluded, evaluate_packed_snp_qc, is_simple_snp_allele,
    precompute_excluded_sample_indices,
    prepare_bed_logic_meta_owned_for_stats_samples_with_mmap_window, sample_indices_are_identity,
};
use crate::gload::{
    GenotypeMatrix, GlobalStats, PackedBedSourceReader, UnifiedInput, WindowedBedMatrix,
};
use crate::he::{
    dot_sum_sumsq_intercept_f32_row, row_major_block_mul_mat_f32,
    row_major_block_mul_vec_intercept_f32,
};
use crate::linalg::{chi2_sf_df1, cholesky_inplace, cholesky_solve_into};
use crate::pcg::{
    PcgMatrixSolveInfo, PcgSolveInfo, PcgSplmmNullModel, PcgSplmmNullModelInfo, PcgSplmmRHatResult,
};
use crate::spgrm::resolve_sparse_grm_input_path;
use crate::splmm_approx::{
    build_residualized_approx_scan_null_from_lambda_and_factor,
    estimate_residualized_approx_scan_sparse, estimate_residualized_approx_scan_to_tsv_sparse,
    fit_sparse_reml_on_residualized_response, ResidualizedApproxNullFit,
};
use crate::stats_common::{env_truthy, get_cached_pool, parse_index_vec_i64};

const SPLMM_TINY: f64 = 1e-30_f64;
// Association denominators below the public scan `std_eps` default are
// numerical residue, not usable marker information.  In particular, an
// all-heterozygous marker has MAF=0.5 but zero genotype variance; subtracting
// the fixed-effect projection can leave a tiny positive g'Pg (~1e-14).
const SPLMM_ASSOC_DENOM_EPS: f64 = 1e-12_f64;
const SPLMM_RESIDUAL_SSQ_REL_EPS: f64 = 1e-12_f64;
const SPLMM_RESIDUAL_SSQ_ABS_EPS: f64 = 1e-10_f64;
const SPLMM_DEFAULT_RHAT_MARKERS: usize = 30;
const SPLMM_DEFAULT_RHAT_SEED: u64 = 20260527;
const SPLMM_DEFAULT_SPARSE_CHOLESKY_MAX_L_NNZ: usize = 100_000_000;
#[derive(Clone, Copy, Debug, Default)]
struct SplmmPackedScanTiming {
    qc_secs: f64,
    decode_secs: f64,
    gpu_secs: f64,
    gpy_secs: f64,
    gx_secs: f64,
    assoc_secs: f64,
    row_sumsq_secs: f64,
    repack_secs: f64,
    solve_secs: f64,
    xtz_secs: f64,
    denom_secs: f64,
    sink_secs: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SplmmTsvTiming {
    pub(crate) bim_secs: f64,
    pub(crate) format_secs: f64,
    pub(crate) write_secs: f64,
    pub(crate) send_secs: f64,
    pub(crate) finish_secs: f64,
    pub(crate) producer_secs: f64,
    pub(crate) total_wall_secs: f64,
    pub(crate) blocks: usize,
    pub(crate) bytes: usize,
    pub(crate) format_threads: usize,
}

impl SplmmTsvTiming {
    #[inline]
    pub(crate) fn scan_compute_secs(&self) -> f64 {
        (self.producer_secs - self.send_secs).max(0.0)
    }

    #[inline]
    pub(crate) fn writer_wait_secs(&self) -> f64 {
        self.send_secs + self.finish_secs
    }
}

fn send_tsv_payload_with_wait<T>(tx: &SyncSender<T>, payload: T) -> Result<f64, ()> {
    match tx.try_send(payload) {
        Ok(()) => Ok(0.0),
        Err(TrySendError::Full(payload)) => {
            let wait_t0 = Instant::now();
            tx.send(payload).map_err(|_| ())?;
            Ok(wait_t0.elapsed().as_secs_f64())
        }
        Err(TrySendError::Disconnected(_)) => Err(()),
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SplmmAssocTopLevelTiming {
    prepare_inputs_secs: f64,
    bim_meta_secs: f64,
    null_scan_core_secs: f64,
    writer_wait_secs: f64,
    detach_wall_secs: f64,
    other_secs: f64,
    total_secs: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct SplmmNullStateTiming {
    solve_y_secs: f64,
    solve_x_secs: f64,
    xt_v_inv_y_secs: f64,
    xt_v_inv_x_secs: f64,
    chol_secs: f64,
    beta_py_secs: f64,
    scale_secs: f64,
    total_secs: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct SplmmPrepareTiming {
    workspace_secs: f64,
    xtx_chol_secs: f64,
    null_state_secs: f64,
    rhat_decode_secs: f64,
    rhat_solve_secs: f64,
    rhat_mx_secs: f64,
    rhat_p0_secs: f64,
    rhat_reduce_secs: f64,
    total_secs: f64,
    n_rhat_requested: usize,
    n_rhat_used: usize,
    null_state: SplmmNullStateTiming,
}

struct SplmmTsvBlockPayload {
    row_start: usize,
    rows_here: usize,
    results: Vec<f64>,
}

pub(crate) enum SplmmTsvMetaInput {
    External {
        chrom: Vec<String>,
        pos: Vec<i64>,
        snp: Vec<String>,
        allele0: Vec<String>,
        allele1: Vec<String>,
    },
    BimSelected {
        bed_prefix: String,
        row_source_indices: Arc<[usize]>,
    },
}

impl SplmmTsvMetaInput {
    #[inline]
    fn n_rows(&self) -> usize {
        match self {
            Self::External { chrom, .. } => chrom.len(),
            Self::BimSelected {
                row_source_indices, ..
            } => row_source_indices.len(),
        }
    }
}

pub(crate) struct SplmmScanToTsvResult {
    pub(crate) r_hat: f64,
    pub(crate) written_rows: usize,
    pub(crate) factor_nnz: usize,
    pub(crate) null_info: PcgSplmmNullModelInfo,
    pub(crate) rhat_info: PcgSplmmRHatResult,
    pub(crate) factor_load_secs: f64,
    pub(crate) scan_prepare_secs: f64,
    pub(crate) scan_exec_secs: f64,
    pub(crate) writer_wait_secs: f64,
}

pub(crate) type SplmmScanResult = (
    f64,
    Vec<f64>,
    PcgSplmmNullModelInfo,
    PcgSplmmRHatResult,
    usize,
);

#[inline]
fn splmm_packed_stage_timing_enabled() -> bool {
    env_truthy("JX_SPLMM_PACKED_STAGE_TIMING")
}

#[inline]
pub(crate) fn splmm_top_level_timing_enabled() -> bool {
    env_truthy("JX_SPLMM_TOP_LEVEL_TIMING")
        || env_truthy("JX_SPLMM_TOPLEVEL_TIMING")
        || splmm_packed_stage_timing_enabled()
}

#[inline]
fn splmm_prepare_stage_timing_enabled() -> bool {
    env_truthy("JX_SPLMM_PREPARE_STAGE_TIMING") || splmm_packed_stage_timing_enabled()
}

fn emit_splmm_packed_scan_timing(
    mode: &str,
    timing: &SplmmPackedScanTiming,
    total_secs: f64,
    rows: usize,
    n: usize,
    p: usize,
    threads: usize,
) {
    emit_splmm_packed_scan_timing_with_gpu(mode, timing, total_secs, rows, n, p, threads, None);
}

#[allow(clippy::too_many_arguments)]
fn emit_splmm_packed_scan_timing_with_gpu(
    mode: &str,
    timing: &SplmmPackedScanTiming,
    total_secs: f64,
    rows: usize,
    n: usize,
    p: usize,
    threads: usize,
    gpu_tag: Option<&str>,
) {
    let accounted_secs = timing.qc_secs
        + timing.decode_secs
        + timing.gpu_secs
        + timing.gpy_secs
        + timing.gx_secs
        + timing.assoc_secs
        + timing.row_sumsq_secs
        + timing.repack_secs
        + timing.solve_secs
        + timing.xtz_secs
        + timing.denom_secs
        + timing.sink_secs;
    let other_secs = (total_secs - accounted_secs).max(0.0_f64);
    let to_pct = |x: f64| -> f64 {
        if total_secs > 0.0 {
            x * 100.0 / total_secs
        } else {
            0.0
        }
    };
    let eff_threads = if threads > 0 {
        threads
    } else {
        rayon::current_num_threads()
    };
    if let Some(tag) = gpu_tag {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "SparseLMM packed timing mode={mode}: qc={:.3}s ({:.1}%), decode={:.3}s ({:.1}%), gpu={:.3}s ({:.1}%), gpy={:.3}s ({:.1}%), gx={:.3}s ({:.1}%), assoc={:.3}s ({:.1}%), row_sumsq={:.3}s ({:.1}%), repack={:.3}s ({:.1}%), solve={:.3}s ({:.1}%), xtz={:.3}s ({:.1}%), denom={:.3}s ({:.1}%), sink={:.3}s ({:.1}%), other={:.3}s ({:.1}%), total={:.3}s, rows={}, n={}, p={}, bed2bit_gpu={tag}, threads={eff_threads}",
            timing.qc_secs,
            to_pct(timing.qc_secs),
            timing.decode_secs,
            to_pct(timing.decode_secs),
            timing.gpu_secs,
            to_pct(timing.gpu_secs),
            timing.gpy_secs,
            to_pct(timing.gpy_secs),
            timing.gx_secs,
            to_pct(timing.gx_secs),
            timing.assoc_secs,
            to_pct(timing.assoc_secs),
            timing.row_sumsq_secs,
            to_pct(timing.row_sumsq_secs),
            timing.repack_secs,
            to_pct(timing.repack_secs),
            timing.solve_secs,
            to_pct(timing.solve_secs),
            timing.xtz_secs,
            to_pct(timing.xtz_secs),
            timing.denom_secs,
            to_pct(timing.denom_secs),
            timing.sink_secs,
            to_pct(timing.sink_secs),
            other_secs,
            to_pct(other_secs),
            total_secs,
            rows,
            n,
            p,
        ));
    } else {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "SparseLMM packed timing mode={mode}: qc={:.3}s ({:.1}%), decode={:.3}s ({:.1}%), gpy={:.3}s ({:.1}%), gx={:.3}s ({:.1}%), assoc={:.3}s ({:.1}%), row_sumsq={:.3}s ({:.1}%), repack={:.3}s ({:.1}%), solve={:.3}s ({:.1}%), xtz={:.3}s ({:.1}%), denom={:.3}s ({:.1}%), sink={:.3}s ({:.1}%), other={:.3}s ({:.1}%), total={:.3}s, rows={}, n={}, p={}, threads={eff_threads}",
            timing.qc_secs,
            to_pct(timing.qc_secs),
            timing.decode_secs,
            to_pct(timing.decode_secs),
            timing.gpy_secs,
            to_pct(timing.gpy_secs),
            timing.gx_secs,
            to_pct(timing.gx_secs),
            timing.assoc_secs,
            to_pct(timing.assoc_secs),
            timing.row_sumsq_secs,
            to_pct(timing.row_sumsq_secs),
            timing.repack_secs,
            to_pct(timing.repack_secs),
            timing.solve_secs,
            to_pct(timing.solve_secs),
            timing.xtz_secs,
            to_pct(timing.xtz_secs),
            timing.denom_secs,
            to_pct(timing.denom_secs),
            timing.sink_secs,
            to_pct(timing.sink_secs),
            other_secs,
            to_pct(other_secs),
            total_secs,
            rows,
            n,
            p,
        ));
    }
}

fn emit_splmm_prepare_timing(
    mode: &str,
    timing: &SplmmPrepareTiming,
    rows: usize,
    n: usize,
    p: usize,
) {
    let accounted_secs = timing.workspace_secs
        + timing.xtx_chol_secs
        + timing.null_state_secs
        + timing.rhat_decode_secs
        + timing.rhat_solve_secs
        + timing.rhat_mx_secs
        + timing.rhat_p0_secs
        + timing.rhat_reduce_secs;
    let other_secs = (timing.total_secs - accounted_secs).max(0.0_f64);
    let to_pct = |x: f64| -> f64 {
        if timing.total_secs > 0.0 {
            x * 100.0 / timing.total_secs
        } else {
            0.0
        }
    };
    crate::bed2bit_gpu::emit_native_notice("info", &format!(
        "SparseLMM prepare timing mode={mode}: workspace={:.3}s ({:.1}%), xtx_chol={:.3}s ({:.1}%), null_state={:.3}s ({:.1}%), rhat_decode={:.3}s ({:.1}%), rhat_solve={:.3}s ({:.1}%), rhat_mx={:.3}s ({:.1}%), rhat_p0={:.3}s ({:.1}%), rhat_reduce={:.3}s ({:.1}%), other={:.3}s ({:.1}%), total={:.3}s, rows={}, n={}, p={}, rhat_requested={}, rhat_used={}",
        timing.workspace_secs,
        to_pct(timing.workspace_secs),
        timing.xtx_chol_secs,
        to_pct(timing.xtx_chol_secs),
        timing.null_state_secs,
        to_pct(timing.null_state_secs),
        timing.rhat_decode_secs,
        to_pct(timing.rhat_decode_secs),
        timing.rhat_solve_secs,
        to_pct(timing.rhat_solve_secs),
        timing.rhat_mx_secs,
        to_pct(timing.rhat_mx_secs),
        timing.rhat_p0_secs,
        to_pct(timing.rhat_p0_secs),
        timing.rhat_reduce_secs,
        to_pct(timing.rhat_reduce_secs),
        other_secs,
        to_pct(other_secs),
        timing.total_secs,
        rows,
        n,
        p,
        timing.n_rhat_requested,
        timing.n_rhat_used,
    ));

    let null_total = timing.null_state.total_secs;
    let null_to_pct = |x: f64| -> f64 {
        if null_total > 0.0 {
            x * 100.0 / null_total
        } else {
            0.0
        }
    };
    crate::bed2bit_gpu::emit_native_notice("info", &format!(
        "SparseLMM null-state timing: solve_y={:.3}s ({:.1}%), solve_x={:.3}s ({:.1}%), xt_v_inv_y={:.3}s ({:.1}%), xt_v_inv_x={:.3}s ({:.1}%), chol={:.3}s ({:.1}%), beta_py={:.3}s ({:.1}%), scale={:.3}s ({:.1}%), total={:.3}s, n={}, p={}",
        timing.null_state.solve_y_secs,
        null_to_pct(timing.null_state.solve_y_secs),
        timing.null_state.solve_x_secs,
        null_to_pct(timing.null_state.solve_x_secs),
        timing.null_state.xt_v_inv_y_secs,
        null_to_pct(timing.null_state.xt_v_inv_y_secs),
        timing.null_state.xt_v_inv_x_secs,
        null_to_pct(timing.null_state.xt_v_inv_x_secs),
        timing.null_state.chol_secs,
        null_to_pct(timing.null_state.chol_secs),
        timing.null_state.beta_py_secs,
        null_to_pct(timing.null_state.beta_py_secs),
        timing.null_state.scale_secs,
        null_to_pct(timing.null_state.scale_secs),
        null_total,
        n,
        p,
    ));
}

fn emit_splmm_tsv_timing(mode: &str, timing: &SplmmTsvTiming, rows: usize) {
    crate::bed2bit_gpu::emit_native_notice("info", &format!(
        "SparseLMM TSV timing mode={mode}: scan_compute={:.3}s, send_wait={:.3}s, writer_tail_wait={:.3}s, producer_wall={:.3}s, bim_read_wall={:.3}s, format_wall={:.3}s, write_wall={:.3}s, total_wall={:.3}s, rows={}, blocks={}, bytes={}, format_threads={}",
        timing.scan_compute_secs(),
        timing.send_secs,
        timing.finish_secs,
        timing.producer_secs,
        timing.bim_secs,
        timing.format_secs,
        timing.write_secs,
        timing.total_wall_secs,
        rows,
        timing.blocks,
        timing.bytes,
        timing.format_threads,
    ));
}

fn emit_splmm_assoc_top_level_timing(
    mode: &str,
    timing: &SplmmAssocTopLevelTiming,
    rows: usize,
    n: usize,
    p: usize,
    threads: usize,
) {
    let to_pct = |x: f64| -> f64 {
        if timing.total_secs > 0.0 {
            x * 100.0 / timing.total_secs
        } else {
            0.0
        }
    };
    crate::bed2bit_gpu::emit_native_notice("info", &format!(
        "SparseLMM top-level timing mode={mode}: prepare_inputs={:.3}s ({:.1}%), bim_meta={:.3}s ({:.1}%), null_scan_core={:.3}s ({:.1}%), writer_wait={:.3}s ({:.1}%), detach_wall={:.3}s ({:.1}%), other={:.3}s ({:.1}%), total={:.3}s, rows={}, n={}, p={}, threads={}",
        timing.prepare_inputs_secs,
        to_pct(timing.prepare_inputs_secs),
        timing.bim_meta_secs,
        to_pct(timing.bim_meta_secs),
        timing.null_scan_core_secs,
        to_pct(timing.null_scan_core_secs),
        timing.writer_wait_secs,
        to_pct(timing.writer_wait_secs),
        timing.detach_wall_secs,
        to_pct(timing.detach_wall_secs),
        timing.other_secs,
        to_pct(timing.other_secs),
        timing.total_secs,
        rows,
        n,
        p,
        threads,
    ));
}

pub(crate) fn emit_splmm_null_scan_core_timing(
    mode: &str,
    factor_load_secs: f64,
    scan_prepare_secs: f64,
    tsv_timing: &SplmmTsvTiming,
    rows: usize,
    n: usize,
    p: usize,
    threads: usize,
) {
    let scan_exec_secs = tsv_timing.scan_compute_secs();
    let total_secs = factor_load_secs + scan_prepare_secs + tsv_timing.total_wall_secs;
    let to_pct = |x: f64| -> f64 {
        if total_secs > 0.0 {
            x * 100.0 / total_secs
        } else {
            0.0
        }
    };
    crate::bed2bit_gpu::emit_native_notice("info", &format!(
        "SparseLMM null-scan-core timing mode={mode}: factor_load={:.3}s ({:.1}%), scan_prepare={:.3}s ({:.1}%), scan_compute={:.3}s ({:.1}%), writer_send_wait={:.3}s ({:.1}%), writer_tail_wait={:.3}s ({:.1}%), writer_bim_read={:.3}s, writer_format={:.3}s, writer_write={:.3}s, writer_format_threads={}, writer_blocks={}, scan_wall={:.3}s, total={:.3}s, rows={}, n={}, p={}, threads={}",
        factor_load_secs,
        to_pct(factor_load_secs),
        scan_prepare_secs,
        to_pct(scan_prepare_secs),
        scan_exec_secs,
        to_pct(scan_exec_secs),
        tsv_timing.send_secs,
        to_pct(tsv_timing.send_secs),
        tsv_timing.finish_secs,
        to_pct(tsv_timing.finish_secs),
        tsv_timing.bim_secs,
        tsv_timing.format_secs,
        tsv_timing.write_secs,
        tsv_timing.format_threads,
        tsv_timing.blocks,
        tsv_timing.total_wall_secs,
        total_secs,
        rows,
        n,
        p,
        threads,
    ));
}

#[inline]
fn splmm_tsv_format_threads(scan_threads: usize) -> usize {
    if let Ok(raw) = std::env::var("JX_SPLMM_TSV_THREADS") {
        if let Ok(val) = raw.trim().parse::<usize>() {
            if val > 0 {
                return val;
            }
        }
    }
    if scan_threads <= 2 {
        1
    } else {
        scan_threads.min(4)
    }
}

#[inline]
fn splmm_raw_tsv_format_threads(scan_threads: usize) -> usize {
    if let Ok(raw) = std::env::var("JX_SPLMM_TSV_THREADS") {
        if let Ok(val) = raw.trim().parse::<usize>() {
            if val > 0 {
                return val.min(scan_threads.max(1));
            }
        }
    }
    if scan_threads > 1 {
        scan_threads.min(4)
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn run_splmm_async_tsv_writer<R, F>(
    out_tsv: &str,
    _row_capacity_hint: usize,
    scan_threads: usize,
    meta_input: SplmmTsvMetaInput,
    row_maf: &[f32],
    row_missing: &[f32],
    gm: PackedGeneticModel,
    mode: &str,
    stage_timing: bool,
    run_scan: F,
) -> Result<(R, SplmmTsvTiming), String>
where
    F: FnOnce(&mut dyn FnMut(usize, usize, &[f64]) -> Result<(), String>) -> Result<R, String>,
{
    let stage_timing = stage_timing || splmm_top_level_timing_enabled();
    const HEADER: &[u8] = b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\n";
    const WRITER_CAPACITY: usize = 64 * 1024 * 1024;
    const QUEUE_DEPTH_HINT: usize = 4;
    const MIN_FLUSH_BYTES: usize = 8 * 1024 * 1024;
    const MAX_FLUSH_BYTES: usize = 64 * 1024 * 1024;
    const MIN_QUEUE_DEPTH: usize = 16;
    const MAX_QUEUE_DEPTH: usize = 64;

    let queue_depth_eff = QUEUE_DEPTH_HINT
        .max((WRITER_CAPACITY / (4 * 1024 * 1024)).max(1))
        .clamp(MIN_QUEUE_DEPTH, MAX_QUEUE_DEPTH);
    let rows_total = meta_input.n_rows();
    let format_threads = splmm_tsv_format_threads(scan_threads.max(1));
    let total_t0 = Instant::now();

    let (scan_out, mut tsv_timing) = std::thread::scope(
        |scope| -> Result<(R, SplmmTsvTiming), String> {
            let (tx, rx) = sync_channel::<SplmmTsvBlockPayload>(queue_depth_eff);
            let handle = scope.spawn(move || -> Result<SplmmTsvTiming, String> {
                let out_file =
                    File::create(out_tsv).map_err(|e| format!("create {out_tsv}: {e}"))?;
                let mut writer = BufWriter::with_capacity(WRITER_CAPACITY.max(1), out_file);
                let mut bim_reader = match &meta_input {
                    SplmmTsvMetaInput::BimSelected { bed_prefix, .. } => {
                        Some(BimChunkReader::open(bed_prefix)?)
                    }
                    SplmmTsvMetaInput::External { .. } => None,
                };
                let mut timing = SplmmTsvTiming::default();
                timing.format_threads = format_threads;
                let t0 = stage_timing.then(Instant::now);
                writer
                    .write_all(HEADER)
                    .map_err(|e| format!("write header {out_tsv}: {e}"))?;
                writer
                    .flush()
                    .map_err(|e| format!("flush header {out_tsv}: {e}"))?;
                if let Some(t0) = t0 {
                    timing.write_secs += t0.elapsed().as_secs_f64();
                }
                let flush_threshold = WRITER_CAPACITY.clamp(MIN_FLUSH_BYTES, MAX_FLUSH_BYTES);
                let mut pending_bytes = 0usize;
                let format_pool = if format_threads > 1 {
                    Some(
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(format_threads)
                            .build()
                            .map_err(|e| format!("SparseLMM TSV format pool: {e}"))?,
                    )
                } else {
                    None
                };
                let model_key = splmm_model_key(gm);
                for payload in rx {
                    let t0 = stage_timing.then(Instant::now);
                    let row_end = payload.row_start + payload.rows_here;
                    let row_maf_block = &row_maf[payload.row_start..row_end];
                    let row_missing_block = &row_missing[payload.row_start..row_end];
                    let formatted_blocks: Vec<String> = match &meta_input {
                        SplmmTsvMetaInput::External {
                            chrom,
                            pos,
                            snp,
                            allele0,
                            allele1,
                        } => {
                            let chrom_block = &chrom[payload.row_start..row_end];
                            let pos_block = &pos[payload.row_start..row_end];
                            let snp_block = &snp[payload.row_start..row_end];
                            let allele0_block = &allele0[payload.row_start..row_end];
                            let allele1_block = &allele1[payload.row_start..row_end];
                            if payload.rows_here >= 1024 && format_threads > 1 {
                                let rows_per_chunk = payload
                                    .rows_here
                                    .div_ceil(format_threads.saturating_mul(2))
                                    .clamp(256, 4096);
                                let n_chunks = payload.rows_here.div_ceil(rows_per_chunk);
                                format_pool
                                    .as_ref()
                                    .expect("format pool must exist when format_threads > 1")
                                    .install(|| {
                                        (0..n_chunks)
                                            .into_par_iter()
                                            .map(|chunk_idx| {
                                                let local_row_start = chunk_idx * rows_per_chunk;
                                                let rows_here = (payload.rows_here
                                                    - local_row_start)
                                                    .min(rows_per_chunk);
                                                let local_row_end = local_row_start + rows_here;
                                                let mut out = String::with_capacity(
                                                    rows_here.saturating_mul(96),
                                                );
                                                append_assoc_block_from_arrays(
                                                    &mut out,
                                                    AssocResultLayout::ResultCols {
                                                        schema: AssocResultCols::Basic3,
                                                        row_stride: 3,
                                                    },
                                                    model_key,
                                                    AssocArraysBlock {
                                                        chrom: &chrom_block
                                                            [local_row_start..local_row_end],
                                                        pos: &pos_block
                                                            [local_row_start..local_row_end],
                                                        snp: &snp_block
                                                            [local_row_start..local_row_end],
                                                        allele0: &allele0_block
                                                            [local_row_start..local_row_end],
                                                        allele1: &allele1_block
                                                            [local_row_start..local_row_end],
                                                        maf: &row_maf_block
                                                            [local_row_start..local_row_end],
                                                        miss: AssocMissBlock::Rate(
                                                            &row_missing_block
                                                                [local_row_start..local_row_end],
                                                        ),
                                                    },
                                                    &payload.results
                                                        [local_row_start * 3..local_row_end * 3],
                                                )
                                                .expect(
                                                    "SparseLMM external TSV formatting should be length-consistent",
                                                );
                                                out
                                            })
                                            .collect()
                                    })
                            } else {
                                let mut out =
                                    String::with_capacity(payload.rows_here.saturating_mul(96));
                                append_assoc_block_from_arrays(
                                    &mut out,
                                    AssocResultLayout::ResultCols {
                                        schema: AssocResultCols::Basic3,
                                        row_stride: 3,
                                    },
                                    model_key,
                                    AssocArraysBlock {
                                        chrom: chrom_block,
                                        pos: pos_block,
                                        snp: snp_block,
                                        allele0: allele0_block,
                                        allele1: allele1_block,
                                        maf: row_maf_block,
                                        miss: AssocMissBlock::Rate(row_missing_block),
                                    },
                                    payload.results.as_slice(),
                                )
                                .expect(
                                    "SparseLMM external TSV formatting should be length-consistent",
                                );
                                vec![out]
                            }
                        }
                        SplmmTsvMetaInput::BimSelected {
                            row_source_indices, ..
                        } => {
                            let row_source_block = &row_source_indices[payload.row_start..row_end];
                            let block_sites = bim_reader
                                .as_mut()
                                .ok_or_else(|| {
                                    "internal error: missing BIM reader for SparseLMM TSV writer"
                                        .to_string()
                                })?
                                .read_selected_rows(row_source_block)?;
                            if payload.rows_here >= 1024 && format_threads > 1 {
                                let rows_per_chunk = payload
                                    .rows_here
                                    .div_ceil(format_threads.saturating_mul(2))
                                    .clamp(256, 4096);
                                let n_chunks = payload.rows_here.div_ceil(rows_per_chunk);
                                format_pool
                                    .as_ref()
                                    .expect("format pool must exist when format_threads > 1")
                                    .install(|| {
                                        (0..n_chunks)
                                            .into_par_iter()
                                            .map(|chunk_idx| {
                                                let local_row_start = chunk_idx * rows_per_chunk;
                                                let rows_here = (payload.rows_here
                                                    - local_row_start)
                                                    .min(rows_per_chunk);
                                                let local_row_end = local_row_start + rows_here;
                                                let mut out = String::with_capacity(
                                                    rows_here.saturating_mul(96),
                                                );
                                                append_assoc_block_from_core_sites(
                                                    &mut out,
                                                    AssocResultLayout::ResultCols {
                                                        schema: AssocResultCols::Basic3,
                                                        row_stride: 3,
                                                    },
                                                    model_key,
                                                    AssocCoreSitesBlock {
                                                        sites: &block_sites
                                                            [local_row_start..local_row_end],
                                                        maf: &row_maf_block
                                                            [local_row_start..local_row_end],
                                                        miss: AssocMissBlock::Rate(
                                                            &row_missing_block
                                                                [local_row_start..local_row_end],
                                                        ),
                                                    },
                                                    &payload.results
                                                        [local_row_start * 3..local_row_end * 3],
                                                )
                                                .expect(
                                                    "SparseLMM BIM TSV formatting should be length-consistent",
                                                );
                                                out
                                            })
                                            .collect()
                                    })
                            } else {
                                let mut out =
                                    String::with_capacity(payload.rows_here.saturating_mul(96));
                                append_assoc_block_from_core_sites(
                                    &mut out,
                                    AssocResultLayout::ResultCols {
                                        schema: AssocResultCols::Basic3,
                                        row_stride: 3,
                                    },
                                    model_key,
                                    AssocCoreSitesBlock {
                                        sites: block_sites.as_slice(),
                                        maf: row_maf_block,
                                        miss: AssocMissBlock::Rate(row_missing_block),
                                    },
                                    payload.results.as_slice(),
                                )
                                .expect(
                                    "SparseLMM BIM TSV formatting should be length-consistent",
                                );
                                vec![out]
                            }
                        }
                    };
                    if let Some(t0) = t0 {
                        timing.format_secs += t0.elapsed().as_secs_f64();
                    }
                    let mut bytes_now = 0usize;
                    for block in formatted_blocks {
                        bytes_now = bytes_now.saturating_add(block.len());
                        let t0 = stage_timing.then(Instant::now);
                        writer
                            .write_all(block.as_bytes())
                            .map_err(|e| format!("write {out_tsv}: {e}"))?;
                        if let Some(t0) = t0 {
                            timing.write_secs += t0.elapsed().as_secs_f64();
                        }
                    }
                    pending_bytes = pending_bytes.saturating_add(bytes_now);
                    if pending_bytes >= flush_threshold {
                        let t0 = stage_timing.then(Instant::now);
                        writer
                            .flush()
                            .map_err(|e| format!("flush {out_tsv}: {e}"))?;
                        if let Some(t0) = t0 {
                            timing.write_secs += t0.elapsed().as_secs_f64();
                        }
                        pending_bytes = 0usize;
                    }
                    timing.blocks = timing.blocks.saturating_add(1);
                    timing.bytes = timing.bytes.saturating_add(bytes_now);
                }
                let t0 = stage_timing.then(Instant::now);
                writer
                    .flush()
                    .map_err(|e| format!("flush {out_tsv}: {e}"))?;
                if let Some(t0) = t0 {
                    timing.write_secs += t0.elapsed().as_secs_f64();
                }
                Ok(timing)
            });

            let mut send_secs = 0.0_f64;
            let mut sink = |row_start: usize, rows_here: usize, block: &[f64]| {
                let send_wait_secs = send_tsv_payload_with_wait(
                    &tx,
                    SplmmTsvBlockPayload {
                        row_start,
                        rows_here,
                        results: block.to_vec(),
                    },
                )
                .map_err(|_| format!("send {out_tsv}: writer receiver disconnected"))?;
                send_secs += send_wait_secs;
                Ok(())
            };

            let producer_t0 = Instant::now();
            let run_res = run_scan(&mut sink);
            let producer_secs = producer_t0.elapsed().as_secs_f64();
            drop(tx);
            let finish_t0 = Instant::now();
            let mut timing = handle
                .join()
                .map_err(|_| format!("writer thread panicked for {out_tsv}"))??;
            timing.finish_secs = finish_t0.elapsed().as_secs_f64();
            timing.send_secs = send_secs;
            timing.producer_secs = producer_secs;
            let out = run_res?;
            Ok((out, timing))
        },
    )?;
    tsv_timing.total_wall_secs = total_t0.elapsed().as_secs_f64();

    if stage_timing {
        emit_splmm_tsv_timing(mode, &tsv_timing, rows_total);
    }
    Ok((scan_out, tsv_timing))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplmmScanMode {
    Approx,
    Exact,
}

impl SplmmScanMode {
    fn parse(text: &str) -> PyResult<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "approx" => Ok(Self::Approx),
            "exact" => Ok(Self::Exact),
            _ => Err(PyRuntimeError::new_err(
                "scan_mode must be one of: approx, exact",
            )),
        }
    }

    #[inline]
    fn needs_rhat(self) -> bool {
        matches!(self, Self::Approx)
    }

    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            Self::Approx => "approx",
            Self::Exact => "exact",
        }
    }
}

#[derive(Clone)]
enum SplmmPreparedPayload {
    Packed(Arc<[u8]>),
    Resident(Arc<crate::gload::ResidentPackedBed>),
}

impl SplmmPreparedPayload {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Packed(bytes) => bytes.as_ref(),
            Self::Resident(resident) => resident
                .packed_bed_bytes()
                .expect("SplmmPreparedPayload::Resident requires PackedBed"),
        }
    }
}

#[derive(Clone)]
pub(crate) struct SplmmPreparedInput {
    bed_prefix: Option<String>,
    payload: Option<SplmmPreparedPayload>,
    n_samples_full: usize,
    bytes_per_snp: usize,
    row_flip: Arc<[bool]>,
    row_maf: Arc<[f32]>,
    #[allow(dead_code)]
    row_missing: Arc<[f32]>,
    row_source_indices: Option<Arc<[usize]>>,
}

impl SplmmPreparedInput {
    #[inline]
    pub(crate) fn n_rows(&self) -> usize {
        self.row_flip.len()
    }

    #[inline]
    pub(crate) fn bed_prefix(&self) -> Option<&str> {
        self.bed_prefix.as_deref()
    }

    #[inline]
    fn payload_bytes(&self) -> Result<&[u8], String> {
        self.payload
            .as_ref()
            .map(SplmmPreparedPayload::as_bytes)
            .ok_or_else(|| {
                "SparseLMM prepared input has no resident BED payload; windowed access is required."
                    .to_string()
            })
    }

    #[cfg(test)]
    #[inline]
    fn row_bytes(&self, row_idx: usize) -> Result<&[u8], String> {
        let src =
            crate::decode::resolve_source_row_index(self.row_source_indices.as_deref(), row_idx);
        let packed = self.payload_bytes()?;
        Ok(&packed[src * self.bytes_per_snp..(src + 1) * self.bytes_per_snp])
    }
}

struct PreparedSplmmAssoc {
    gm: PackedGeneticModel,
    y_vec: Vec<f64>,
    x_design: Vec<f64>,
    scan_prepared: SplmmPreparedInput,
    operator_prepared: SplmmPreparedInput,
    scan_sample_idx: Vec<usize>,
    operator_sample_idx: Vec<usize>,
}

#[inline]
fn normalize_plink_prefix_local(prefix: &str) -> String {
    let mut out = prefix.trim().to_string();
    let lower = out.to_ascii_lowercase();
    if lower.ends_with(".bed") || lower.ends_with(".bim") || lower.ends_with(".fam") {
        out.truncate(out.len().saturating_sub(4));
    }
    out
}

fn inspect_plink_bed_shape_local(
    bed_prefix: &str,
    n_samples_full: usize,
) -> Result<(usize, usize), String> {
    if n_samples_full == 0 {
        return Err("No samples found in BED input.".to_string());
    }
    let bytes_per_snp = n_samples_full.div_ceil(4);
    let bed_path = format!("{bed_prefix}.bed");
    let mut bed_file = File::open(&bed_path).map_err(|e| format!("open {bed_path}: {e}"))?;
    let mut header = [0u8; 3];
    bed_file
        .read_exact(&mut header)
        .map_err(|e| format!("read {bed_path} header: {e}"))?;
    if header != [0x6C, 0x1B, 0x01] {
        return Err("Only SNP-major BED supported".to_string());
    }
    let bed_len = bed_file
        .metadata()
        .map_err(|e| format!("metadata {bed_path}: {e}"))?
        .len() as usize;
    if bed_len < 3 {
        return Err("BED too small".to_string());
    }
    let payload_len = bed_len - 3;
    if bytes_per_snp == 0 || payload_len % bytes_per_snp != 0 {
        return Err(format!(
            "invalid BED payload length: data_len={payload_len}, bytes_per_snp={bytes_per_snp}"
        ));
    }
    Ok((bytes_per_snp, payload_len / bytes_per_snp))
}

#[inline]
fn splmm_model_key(gm: PackedGeneticModel) -> &'static str {
    let _ = gm;
    "add"
}

#[inline]
fn build_design_with_intercept(x_cov: Option<&[f64]>, n: usize, p_cov: usize) -> Vec<f64> {
    let p = p_cov + 1;
    let mut x = vec![0.0_f64; n * p];
    for i in 0..n {
        x[i * p] = 1.0;
        if let Some(x_cov) = x_cov {
            let src = &x_cov[i * p_cov..(i + 1) * p_cov];
            x[i * p + 1..(i + 1) * p].copy_from_slice(src);
        }
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn build_splmm_tsv_meta_input(
    prefix: &str,
    scan_prepared: &SplmmPreparedInput,
    chrom: Vec<String>,
    pos: Vec<i64>,
    snp: Vec<String>,
    allele0: Vec<String>,
    allele1: Vec<String>,
) -> Result<SplmmTsvMetaInput, String> {
    if chrom.is_empty()
        && pos.is_empty()
        && snp.is_empty()
        && allele0.is_empty()
        && allele1.is_empty()
    {
        let bed_prefix = if let Some(bed_prefix) = scan_prepared.bed_prefix.as_deref() {
            bed_prefix.to_string()
        } else {
            normalize_plink_prefix_local(prefix)
        };
        let row_source_indices = scan_prepared
            .row_source_indices
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(|| "auto-populate requires row_source_indices".to_string())?;
        return Ok(SplmmTsvMetaInput::BimSelected {
            bed_prefix,
            row_source_indices,
        });
    }
    let rows = scan_prepared.n_rows();
    if chrom.len() != rows
        || pos.len() != rows
        || snp.len() != rows
        || allele0.len() != rows
        || allele1.len() != rows
    {
        return Err(format!(
            "SparseLMM TSV metadata length mismatch: rows={rows}, chrom={}, pos={}, snp={}, allele0={}, allele1={}",
            chrom.len(),
            pos.len(),
            snp.len(),
            allele0.len(),
            allele1.len()
        ));
    }
    Ok(SplmmTsvMetaInput::External {
        chrom,
        pos,
        snp,
        allele0,
        allele1,
    })
}

#[derive(Clone, Debug)]
pub(crate) struct SplmmRawBimRange {
    pub(crate) chrom: String,
    pub(crate) start: i64,
    pub(crate) end: i64,
}

struct SplmmRawBedAssocBlock {
    source_rows: Vec<usize>,
    alt_freq: Vec<f32>,
    missing_rate: Vec<f32>,
    results: Vec<f64>,
}

struct SplmmRawGammaInfo {
    gamma: f64,
    n_requested: usize,
    n_used: usize,
    n_static: usize,
    n_candidates: usize,
    n_qc_valid: usize,
    n_attempts: usize,
}

fn splmm_raw_gamma_error(error: String) -> String {
    if error.contains("found no valid sampled markers") {
        format!("SPLMM_FUSED_FALLBACK: {error}")
    } else {
        error
    }
}

#[inline]
fn splmm_raw_bim_chrom_norm(chrom: &str) -> String {
    let mut out = chrom.trim().to_ascii_uppercase();
    if out.starts_with("CHR") {
        out.drain(..3);
    }
    out
}

#[inline]
fn splmm_raw_bim_static_eligible(
    site: &crate::gfcore::SiteInfo,
    snps_only: bool,
    ranges: &[SplmmRawBimRange],
) -> bool {
    if snps_only
        && (!is_simple_snp_allele(&site.ref_allele) || !is_simple_snp_allele(&site.alt_allele))
    {
        return false;
    }
    ranges.is_empty()
        || ranges.iter().any(|range| {
            splmm_raw_bim_chrom_norm(&site.chrom) == range.chrom
                && (range.start..=range.end).contains(&(site.pos as i64))
        })
}

#[derive(Clone, Copy, Debug)]
struct SplmmRawQcRow {
    alt_freq: f32,
    missing_rate: f32,
}

#[allow(clippy::too_many_arguments)]
fn splmm_raw_qc_block_parallel(
    packed_block: &[u8],
    rows_here: usize,
    n_samples_full: usize,
    sample_indices: &[usize],
    sample_identity: bool,
    excluded_sample_indices: Option<&[usize]>,
    n_selected: usize,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    ranges: &[SplmmRawBimRange],
    block_sites: Option<&[crate::gfcore::SiteInfo]>,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Vec<Option<SplmmRawQcRow>> {
    let bytes_per_snp = n_samples_full.div_ceil(4);
    let mut qc_rows = vec![None; rows_here];
    let mut run = || {
        qc_rows
            .par_iter_mut()
            .enumerate()
            .for_each(|(local_row, output)| {
                if let Some(sites) = block_sites {
                    if !splmm_raw_bim_static_eligible(&sites[local_row], snps_only, ranges) {
                        return;
                    }
                }
                let row_start = local_row * bytes_per_snp;
                let packed_row = &packed_block[row_start..row_start + bytes_per_snp];
                let (missing, het, hom_alt) = count_packed_row_counts_selected_prevalidated(
                    packed_row,
                    n_samples_full,
                    sample_indices,
                    excluded_sample_indices,
                    sample_identity,
                );
                let qc = evaluate_packed_snp_qc(
                    missing,
                    het,
                    hom_alt,
                    n_selected,
                    maf_threshold,
                    max_missing_rate,
                    het_threshold,
                );
                if qc.keep {
                    *output = Some(SplmmRawQcRow {
                        alt_freq: qc.alt_freq,
                        missing_rate: qc.missing_rate,
                    });
                }
            });
    };
    if let Some(pool) = pool {
        pool.install(run);
    } else {
        run();
    }
    qc_rows
}

/// Sample a bounded, deterministic reservoir from rows passing static BIM
/// filters. With no static filters, sample BED rows directly without scanning
/// the BIM. Genotype QC is deferred to the selected rows.
pub(crate) fn splmm_raw_static_candidate_rows(
    prefix: &str,
    n_snps: usize,
    capacity: usize,
    seed: u64,
    snps_only: bool,
    ranges: &[SplmmRawBimRange],
) -> Result<(Vec<usize>, usize), String> {
    if !snps_only && ranges.is_empty() {
        let sample_count = capacity.min(n_snps);
        let mut rng = StdRng::seed_from_u64(seed);
        if sample_count == n_snps {
            let mut rows = (0..n_snps).collect::<Vec<_>>();
            rows.shuffle(&mut rng);
            return Ok((rows, n_snps));
        }
        let mut selected = std::collections::HashSet::<usize>::with_capacity(sample_count);
        let mut rows = Vec::<usize>::with_capacity(sample_count);
        for upper in n_snps.saturating_sub(sample_count)..n_snps {
            let candidate = rng.random_range(0..=upper);
            let row = if !selected.insert(candidate) {
                selected.insert(upper);
                upper
            } else {
                candidate
            };
            rows.push(row);
        }
        rows.shuffle(&mut rng);
        return Ok((rows, n_snps));
    }

    let mut reader = BimChunkReader::open(prefix)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut rows = Vec::<usize>::with_capacity(capacity.min(n_snps));
    let mut n_static = 0usize;
    let chunk_rows = 65_536usize;
    let mut base = 0usize;
    while base < n_snps {
        let end = (base + chunk_rows).min(n_snps);
        for (offset, site) in reader.read_range(base, end)?.into_iter().enumerate() {
            if !splmm_raw_bim_static_eligible(&site, snps_only, ranges) {
                continue;
            }
            let row = base + offset;
            n_static = n_static.saturating_add(1);
            if rows.len() < capacity {
                rows.push(row);
            } else if capacity > 0 {
                let slot = rng.random_range(0..n_static);
                if slot < capacity {
                    rows[slot] = row;
                }
            }
        }
        base = end;
    }
    reader.ensure_exhausted(n_snps)?;
    rows.shuffle(&mut rng);
    Ok((rows, n_static))
}

fn splmm_prepared_rows_for_source_candidates(
    row_source_indices: Option<&[usize]>,
    n_rows: usize,
    candidate_source_rows: &[usize],
    limit: usize,
) -> Vec<usize> {
    if n_rows == 0 || candidate_source_rows.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut candidate_rank =
        std::collections::HashMap::<usize, usize>::with_capacity(candidate_source_rows.len());
    for (rank, &source_row) in candidate_source_rows.iter().enumerate() {
        candidate_rank.entry(source_row).or_insert(rank);
    }
    let mut local_rows_by_rank = vec![usize::MAX; candidate_source_rows.len()];
    if let Some(source_rows) = row_source_indices {
        for (local_row, &source_row) in source_rows.iter().take(n_rows).enumerate() {
            if let Some(&rank) = candidate_rank.get(&source_row) {
                local_rows_by_rank[rank] = local_row;
            }
        }
    } else {
        for local_row in 0..n_rows {
            if let Some(&rank) = candidate_rank.get(&local_row) {
                local_rows_by_rank[rank] = local_row;
            }
        }
    }
    local_rows_by_rank
        .into_iter()
        .filter(|&local_row| local_row != usize::MAX)
        .take(limit)
        .collect()
}

/// Select the same bounded raw-BED gamma candidates as the fused path, then
/// map them to the locally prepared rows that passed genotype QC. The map is
/// bounded by the candidate pool, not by the number of genome-wide markers.
pub(crate) fn splmm_approx_gamma_candidate_rows(
    scan_prepared: &SplmmPreparedInput,
    rhat_markers: usize,
    seed: u64,
    snps_only: bool,
    ranges: &[SplmmRawBimRange],
) -> Result<Option<Vec<usize>>, String> {
    let Some(prefix) = scan_prepared.bed_prefix() else {
        return Ok(None);
    };
    let reader = PackedBedSourceReader::open(prefix, scan_prepared.n_samples_full)?;
    let n_snps = reader.n_snps();
    let target = rhat_markers.min(n_snps);
    if target == 0 {
        return Ok(Some(Vec::new()));
    }
    let attempt_cap = n_snps.min(1024usize.max(rhat_markers.saturating_mul(32)));
    let (candidate_source_rows, n_static) =
        splmm_raw_static_candidate_rows(prefix, n_snps, attempt_cap, seed, snps_only, ranges)?;
    let qc_target = target.min(n_static);
    if qc_target < rhat_markers {
        return Ok(None);
    }
    let candidate_rows = splmm_prepared_rows_for_source_candidates(
        scan_prepared.row_source_indices.as_deref(),
        scan_prepared.n_rows(),
        &candidate_source_rows,
        qc_target,
    );
    if candidate_rows.len() < qc_target {
        return Ok(None);
    }
    Ok(Some(candidate_rows))
}

pub(crate) fn choose_rhat_rows_uniform(m: usize, count: usize, seed: u64) -> Vec<usize> {
    let sample_count = count.min(m);
    if sample_count == 0 {
        return Vec::new();
    }
    if sample_count == m {
        let mut rows = (0..m).collect::<Vec<_>>();
        rows.shuffle(&mut StdRng::seed_from_u64(seed));
        return rows;
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut rows = (0..sample_count).collect::<Vec<_>>();
    for upper in sample_count..m {
        let slot = rng.random_range(0..=upper);
        if slot < sample_count {
            rows[slot] = upper;
        }
    }
    rows.shuffle(&mut rng);
    rows
}

#[allow(clippy::too_many_arguments)]
fn splmm_raw_estimate_gamma(
    reader: &mut PackedBedSourceReader,
    prefix: &str,
    fit: &ResidualizedApproxNullFit,
    x_design: &[f64],
    sample_indices: &[usize],
    sample_identity: bool,
    excluded_sample_indices: Option<&[usize]>,
    n_selected: usize,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    rhat_markers: usize,
    seed: u64,
    snps_only: bool,
    ranges: &[SplmmRawBimRange],
    threads: usize,
    pool: Option<&rayon::ThreadPool>,
    progress_callback: Option<&Py<PyAny>>,
) -> Result<SplmmRawGammaInfo, String> {
    if rhat_markers == 0 {
        return Err("SPLMM_FUSED_FALLBACK: rhat_markers must be > 0".to_string());
    }
    let target = rhat_markers.min(reader.n_snps());
    let attempt_cap = reader
        .n_snps()
        .min(1024usize.max(rhat_markers.saturating_mul(32)));
    let static_t0 = Instant::now();
    // Stage 8 is shared with the regular approximate path.  The first
    // callback lets the Python side replace the indeterminate preparation
    // indicator before candidate selection, while the second callback
    // installs the final candidate-based total once the bounded candidate
    // list is known.
    emit_progress_callback(progress_callback, 8, 0, 1)?;
    let (candidates, n_static) = splmm_raw_static_candidate_rows(
        prefix,
        reader.n_snps(),
        attempt_cap,
        seed,
        snps_only,
        ranges,
    )?;
    let qc_target = target.min(n_static);
    if qc_target < rhat_markers {
        return Err(format!(
            "SPLMM_FUSED_FALLBACK: only {n_static} statically eligible BIM rows for requested rhat_markers={rhat_markers}"
        ));
    }
    let static_select_secs = static_t0.elapsed().as_secs_f64();
    let mut gamma_progress_total = candidates.len().saturating_add(1).max(1);
    emit_progress_callback(progress_callback, 8, 0, gamma_progress_total)?;
    let n = sample_indices.len();
    let decode_plan =
        AdditiveDecodePlan::from_sample_indices(reader.n_samples_full(), sample_indices);
    const CANDIDATE_READ_BATCH_ROWS: usize = 256;
    let bytes_per_snp = reader.bytes_per_snp();
    let candidate_batch_size = CANDIDATE_READ_BATCH_ROWS.min(candidates.len().max(1));
    let mut packed_batch = vec![0u8; candidate_batch_size.saturating_mul(bytes_per_snp)];
    let mut marker = vec![0.0_f64; n];
    let mut markers_col_major = Vec::<f64>::with_capacity(n.saturating_mul(qc_target));
    let mut qc_valid = 0usize;
    let mut attempts = 0usize;
    let qc_t0 = Instant::now();
    for candidate_start in (0..candidates.len()).step_by(candidate_batch_size) {
        if qc_valid >= qc_target {
            break;
        }
        let candidate_end = (candidate_start + candidate_batch_size).min(candidates.len());
        let candidate_batch = &candidates[candidate_start..candidate_end];
        let batch_bytes = candidate_batch.len() * bytes_per_snp;
        reader.read_source_rows_sparse(candidate_batch, &mut packed_batch[..batch_bytes])?;
        for batch_row in 0..candidate_batch.len() {
            if qc_valid >= qc_target {
                break;
            }
            attempts += 1;
            if progress_callback.is_some() && (attempts % 256 == 0 || attempts == candidates.len())
            {
                emit_progress_callback(progress_callback, 8, attempts, gamma_progress_total)?;
            }
            let row_start = batch_row * bytes_per_snp;
            let row = &packed_batch[row_start..row_start + bytes_per_snp];
            let (missing, het, hom_alt) = count_packed_row_counts_selected_prevalidated(
                row,
                reader.n_samples_full(),
                sample_indices,
                excluded_sample_indices,
                sample_identity,
            );
            let qc = evaluate_packed_snp_qc(
                missing,
                het,
                hom_alt,
                n_selected,
                maf_threshold,
                max_missing_rate,
                het_threshold,
            );
            if !qc.keep {
                continue;
            }
            decode_packed_row_model_enum_into_f64(
                row,
                qc.row_flip,
                qc.alt_freq,
                n,
                PackedGeneticModel::Add,
                sample_identity,
                decode_plan.sample_byte_idx(),
                decode_plan.sample_bit_shift(),
                &mut marker,
            );
            markers_col_major.extend_from_slice(&marker);
            qc_valid += 1;
        }
    }
    // Most runs stop as soon as enough QC-valid markers have been collected,
    // so replace the bounded candidate-list estimate with the number of
    // rows actually attempted before entering the sparse fit.  The final
    // extra slot remains reserved for that fit.
    gamma_progress_total = attempts.saturating_add(1).max(1);
    if progress_callback.is_some() {
        emit_progress_callback(progress_callback, 8, attempts, gamma_progress_total)?;
    }
    if qc_valid < qc_target {
        return Err(format!(
            "SPLMM_FUSED_FALLBACK: Gamma candidates passed QC {qc_valid}/{qc_target} after {attempts}/{} bounded attempts",
            candidates.len()
        ));
    }
    let candidate_qc_secs = qc_t0.elapsed().as_secs_f64();
    let gamma_fit_t0 = Instant::now();
    let (gamma, n_used) = fit
        .estimate_gamma_from_markers_with_parallelism(
            x_design,
            &markers_col_major,
            qc_valid,
            rhat_markers,
            threads,
            pool,
        )
        .map_err(splmm_raw_gamma_error)?;
    // Reserve the final progress slot for the sparse Gamma fit itself.  This
    // keeps slow external-storage solves visible instead of appearing to
    // stall after candidate decoding reaches its last reported row.
    emit_progress_callback(
        progress_callback,
        8,
        gamma_progress_total,
        gamma_progress_total,
    )?;
    if splmm_top_level_timing_enabled() {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "SparseLMM approx gamma timing: static_select={:.3}s, candidate_qc_decode={:.3}s, sparse_solve_reduce={:.3}s, requested={}, candidates={}, qc_valid={}, used={}",
            static_select_secs,
            candidate_qc_secs,
            gamma_fit_t0.elapsed().as_secs_f64(),
            rhat_markers,
            candidates.len(),
            qc_valid,
            n_used,
        ));
    }
    Ok(SplmmRawGammaInfo {
        gamma,
        n_requested: rhat_markers,
        n_used,
        n_static,
        n_candidates: candidates.len(),
        n_qc_valid: qc_valid,
        n_attempts: attempts,
    })
}

#[allow(clippy::too_many_arguments)]
fn splmm_raw_process_assoc_block_single_buffer(
    packed_block: &[u8],
    source_start: usize,
    rows_here: usize,
    n_samples_full: usize,
    sample_indices: &[usize],
    sample_identity: bool,
    excluded_sample_indices: Option<&[usize]>,
    n_selected: usize,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    ranges: &[SplmmRawBimRange],
    block_sites: Option<&[crate::gfcore::SiteInfo]>,
    model: &crate::splmm_approx::ResidualizedApproxScanModel,
    score_f32: &[f32],
    x_design_f32: Option<&[f32]>,
    code4_lut: &[[u8; 4]; 256],
    decode_plan: &AdditiveDecodePlan,
    pool: Option<&Arc<rayon::ThreadPool>>,
    timing: &mut SplmmPackedScanTiming,
    stage_timing: bool,
) -> Result<SplmmRawBedAssocBlock, String> {
    let bytes_per_snp = n_samples_full.div_ceil(4);
    if packed_block.len() < rows_here.saturating_mul(bytes_per_snp) {
        return Err("fused SparseLMM BED block is shorter than its row count".to_string());
    }
    if (snps_only || !ranges.is_empty())
        && block_sites.map_or(true, |sites| sites.len() != rows_here)
    {
        return Err("fused SparseLMM BIM metadata block length mismatch".to_string());
    }
    let qc_t0 = stage_timing.then(Instant::now);
    let mut packed_rel_rows = Vec::<usize>::with_capacity(rows_here);
    let mut source_rows = Vec::<usize>::with_capacity(rows_here);
    let mut alt_freq = Vec::<f32>::with_capacity(rows_here);
    let mut missing_rate = Vec::<f32>::with_capacity(rows_here);
    let qc_rows = splmm_raw_qc_block_parallel(
        packed_block,
        rows_here,
        n_samples_full,
        sample_indices,
        sample_identity,
        excluded_sample_indices,
        n_selected,
        maf_threshold,
        max_missing_rate,
        het_threshold,
        snps_only,
        ranges,
        block_sites,
        pool,
    );
    for (local_row, qc) in qc_rows.into_iter().enumerate() {
        let Some(qc) = qc else {
            continue;
        };
        packed_rel_rows.push(local_row);
        source_rows.push(source_start + local_row);
        alt_freq.push(qc.alt_freq);
        missing_rate.push(qc.missing_rate);
    }
    if let Some(t0) = qc_t0 {
        timing.qc_secs += t0.elapsed().as_secs_f64();
    }

    let n = sample_indices.len();
    let p = model.design_cols();
    if p == 0 || score_f32.len() != n {
        return Err("fused approx SparseLMM design and score dimensions do not match".to_string());
    }
    let rhs_cols = p
        .checked_add(1)
        .ok_or_else(|| "fused approx SparseLMM RHS column overflow".to_string())?;
    if p > 1 && x_design_f32.map_or(true, |design| design.len() != n.saturating_mul(p)) {
        return Err("fused approx SparseLMM covariate design dimensions do not match".to_string());
    }
    let xtx00_inv = if p == 1 {
        Some(
            scalar_spd_inv_from_chol(model.xtx_chol(), 1).ok_or_else(|| {
                "fused SparseLMM intercept design has invalid X'X factor".to_string()
            })?,
        )
    } else {
        None
    };
    // fastGWA's approximate score uses the centered marker against the
    // phenotype residual from the null fit.  Keep the score sum once so the
    // packed kernel can apply g'a - mean(g)1'a without another pass.
    let score_sum = model.score_vec().iter().map(|&v| v as f64).sum::<f64>();
    let mut results = vec![0.0_f64; source_rows.len().saturating_mul(3)];
    let assoc_t0 = stage_timing.then(Instant::now);
    let mut run = || {
        results.par_chunks_mut(3).enumerate().for_each_init(
            || {
                (
                    vec![0.0_f32; n],
                    vec![0.0_f32; n_samples_full],
                    vec![0.0_f32; rhs_cols],
                    vec![0.0_f64; p],
                    vec![0.0_f64; p],
                )
            },
            |(genotype, full_scratch, rhs_products, xtg, alpha), (kept_idx, out)| {
                let local_row = packed_rel_rows[kept_idx];
                let packed_row =
                    &packed_block[local_row * bytes_per_snp..(local_row + 1) * bytes_per_snp];
                decode_mean_imputed_additive_packed_row_f32(
                    packed_row,
                    n_samples_full,
                    alt_freq[kept_idx],
                    sample_indices,
                    sample_identity,
                    decode_plan.subset_decode_plan(),
                    code4_lut,
                    full_scratch,
                    genotype,
                )
                .expect("prevalidated fused BED row must decode");
                let (score, residual_sumsq, sumsq) = if let Some(xtx00_inv) = xtx00_inv {
                    let (score, sum_g, sumsq) =
                        dot_sum_sumsq_intercept_f32_row(genotype, score_f32);
                    (
                        score as f64 - (sum_g as f64 / n as f64) * score_sum,
                        residualized_sumsq_scalar(xtx00_inv, sum_g as f64, sumsq),
                        sumsq,
                    )
                } else {
                    let sumsq = additive_row_sumsq_f64(genotype);
                    let x_design = x_design_f32
                        .expect("covariate design was validated before fused approx scan");
                    rhs_products.fill(0.0_f32);
                    for (sample, &g) in genotype.iter().enumerate() {
                        if g == 0.0_f32 {
                            continue;
                        }
                        rhs_products[0] += g * score_f32[sample];
                        let x_row = &x_design[sample * p..(sample + 1) * p];
                        for (product, &value) in rhs_products[1..].iter_mut().zip(x_row.iter()) {
                            *product += g * value;
                        }
                    }
                    for (dst, &value) in xtg.iter_mut().zip(rhs_products[1..].iter()) {
                        *dst = value as f64;
                    }
                    let residual_sumsq =
                        residualized_sumsq_from_xtx_chol(model.xtx_chol(), p, xtg, alpha, sumsq);
                    (rhs_products[0] as f64, residual_sumsq, sumsq)
                };
                if splmm_residual_sumsq_is_effectively_zero(residual_sumsq, sumsq) {
                    out[0] = f64::NAN;
                    out[1] = f64::NAN;
                    out[2] = 1.0_f64;
                } else if let Some((beta, se, pwald)) =
                    splmm_wald_from_score_denom(score, model.gamma() * residual_sumsq, 1.0_f64)
                {
                    out[0] = beta;
                    out[1] = se;
                    out[2] = pwald;
                } else {
                    out[0] = f64::NAN;
                    out[1] = f64::NAN;
                    out[2] = 1.0_f64;
                }
            },
        );
    };
    if let Some(pool) = pool {
        pool.install(run);
    } else {
        run();
    }
    if let Some(t0) = assoc_t0 {
        timing.assoc_secs += t0.elapsed().as_secs_f64();
    }
    Ok(SplmmRawBedAssocBlock {
        source_rows,
        alt_freq,
        missing_rate,
        results,
    })
}

#[derive(Clone, Copy, Debug)]
struct SplmmRawQcGpuRow {
    alt_freq: f32,
    missing_rate: f32,
    lut4: [f32; 4],
    centered_ss: f64,
    raw_ss: f64,
}

struct SplmmApproxGpuChunk {
    source_start: usize,
    rows_read: usize,
    raw_scratch: Vec<u8>,
    kept_local_rows: Vec<u32>,
    source_rows: Vec<usize>,
    alt_freq: Vec<f32>,
    missing_rate: Vec<f32>,
    lut4: Vec<f32>,
    centered_ss: Vec<f64>,
    raw_ss: Vec<f64>,
    qc_secs: f64,
    repack_secs: f64,
}

impl SplmmApproxGpuChunk {
    fn with_capacity(max_rows: usize, bytes_per_snp: usize) -> Self {
        let max_bytes = max_rows.max(1).saturating_mul(bytes_per_snp);
        Self {
            source_start: 0,
            rows_read: 0,
            raw_scratch: vec![0u8; max_bytes],
            kept_local_rows: Vec::with_capacity(max_rows),
            source_rows: Vec::with_capacity(max_rows),
            alt_freq: Vec::with_capacity(max_rows),
            missing_rate: Vec::with_capacity(max_rows),
            lut4: Vec::with_capacity(max_rows.saturating_mul(4)),
            centered_ss: Vec::with_capacity(max_rows),
            raw_ss: Vec::with_capacity(max_rows),
            qc_secs: 0.0,
            repack_secs: 0.0,
        }
    }

    fn clear_kept(&mut self) {
        self.kept_local_rows.clear();
        self.source_rows.clear();
        self.alt_freq.clear();
        self.missing_rate.clear();
        self.lut4.clear();
        self.centered_ss.clear();
        self.raw_ss.clear();
        self.qc_secs = 0.0;
        self.repack_secs = 0.0;
    }
}

#[allow(clippy::too_many_arguments)]
fn splmm_raw_qc_and_pack_for_gpu(
    packed_block: &[u8],
    source_start: usize,
    rows_here: usize,
    n_samples_full: usize,
    sample_indices: &[usize],
    sample_identity: bool,
    excluded_sample_indices: Option<&[usize]>,
    n_selected: usize,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    ranges: &[SplmmRawBimRange],
    block_sites: Option<&[crate::gfcore::SiteInfo]>,
    pool: Option<&Arc<rayon::ThreadPool>>,
    stage_timing: bool,
    chunk: &mut SplmmApproxGpuChunk,
) -> Result<(), String> {
    let bytes_per_snp = n_samples_full.div_ceil(4);
    if packed_block.len() < rows_here.saturating_mul(bytes_per_snp) {
        return Err("fused SparseLMM BED block is shorter than its row count".to_string());
    }
    if (snps_only || !ranges.is_empty())
        && block_sites.map_or(true, |sites| sites.len() != rows_here)
    {
        return Err("fused SparseLMM BIM metadata block length mismatch".to_string());
    }
    chunk.clear_kept();
    chunk.source_start = source_start;
    chunk.rows_read = rows_here;
    if rows_here == 0 {
        return Ok(());
    }

    let qc_t0 = stage_timing.then(Instant::now);
    let mut qc_rows: Vec<Option<SplmmRawQcGpuRow>> = vec![None; rows_here];
    let mut run_qc = || {
        qc_rows
            .par_iter_mut()
            .enumerate()
            .for_each(|(local_row, output)| {
                if let Some(sites) = block_sites {
                    if !splmm_raw_bim_static_eligible(&sites[local_row], snps_only, ranges) {
                        return;
                    }
                }
                let row_start = local_row * bytes_per_snp;
                let packed_row = &packed_block[row_start..row_start + bytes_per_snp];
                let (missing, het, hom_alt) = count_packed_row_counts_selected_prevalidated(
                    packed_row,
                    n_samples_full,
                    sample_indices,
                    excluded_sample_indices,
                    sample_identity,
                );
                let qc = evaluate_packed_snp_qc(
                    missing,
                    het,
                    hom_alt,
                    n_selected,
                    maf_threshold,
                    max_missing_rate,
                    het_threshold,
                );
                if qc.keep {
                    let (lut4, centered_ss) =
                        crate::bed2bit_gpu::centered_additive_lut_and_sumsq_from_counts_f32(
                            n_selected,
                            missing,
                            het,
                            hom_alt,
                            false,
                            qc.alt_freq,
                        );
                    let miss_val = 2.0_f64 * (qc.alt_freq as f64);
                    let raw_ss = (missing as f64) * miss_val * miss_val
                        + (het as f64)
                        + 4.0_f64 * (hom_alt as f64);
                    *output = Some(SplmmRawQcGpuRow {
                        alt_freq: qc.alt_freq,
                        missing_rate: qc.missing_rate,
                        lut4,
                        centered_ss,
                        raw_ss,
                    });
                }
            });
    };
    if let Some(pool) = pool {
        pool.install(run_qc);
    } else {
        run_qc();
    }
    if let Some(t0) = qc_t0 {
        chunk.qc_secs = t0.elapsed().as_secs_f64();
    }

    let pack_t0 = stage_timing.then(Instant::now);
    for (local_row, maybe_qc) in qc_rows.into_iter().enumerate() {
        let Some(qc) = maybe_qc else {
            continue;
        };
        chunk.kept_local_rows.push(local_row as u32);
        chunk.source_rows.push(source_start + local_row);
        chunk.alt_freq.push(qc.alt_freq);
        chunk.missing_rate.push(qc.missing_rate);
        chunk.lut4.extend_from_slice(&qc.lut4);
        chunk.centered_ss.push(qc.centered_ss);
        chunk.raw_ss.push(qc.raw_ss);
    }
    if let Some(t0) = pack_t0 {
        chunk.repack_secs = t0.elapsed().as_secs_f64();
    }
    Ok(())
}

fn splmm_raw_assoc_from_gpu_dots(
    dot_block: &[f32],
    centered_ss: &[f64],
    raw_ss: &[f64],
    gamma: f64,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Vec<f64> {
    let kept_rows = centered_ss.len();
    let mut results = vec![0.0_f64; kept_rows.saturating_mul(3)];
    let mut run = || {
        results
            .par_chunks_mut(3)
            .enumerate()
            .for_each(|(idx, out)| {
                let score = dot_block[idx] as f64;
                let residual_sumsq = centered_ss[idx];
                let sumsq = raw_ss[idx];
                if splmm_residual_sumsq_is_effectively_zero(residual_sumsq, sumsq) {
                    out[0] = f64::NAN;
                    out[1] = f64::NAN;
                    out[2] = 1.0_f64;
                } else if let Some((beta, se, pwald)) =
                    splmm_wald_from_score_denom(score, gamma * residual_sumsq, 1.0_f64)
                {
                    out[0] = beta;
                    out[1] = se;
                    out[2] = pwald;
                } else {
                    out[0] = f64::NAN;
                    out[1] = f64::NAN;
                    out[2] = 1.0_f64;
                }
            });
    };
    if let Some(pool) = pool {
        pool.install(run);
    } else {
        run();
    }
    results
}

#[allow(clippy::too_many_arguments)]
fn splmm_raw_assoc_cpu_fallback_from_packed_source(
    packed_source: &[u8],
    kept_local_rows: &[u32],
    alt_freq: &[f32],
    n_samples_full: usize,
    sample_indices: &[usize],
    sample_identity: bool,
    model: &crate::splmm_approx::ResidualizedApproxScanModel,
    score_f32: &[f32],
    code4_lut: &[[u8; 4]; 256],
    decode_plan: &AdditiveDecodePlan,
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Vec<f64> {
    let bytes_per_snp = n_samples_full.div_ceil(4);
    let kept_rows = kept_local_rows.len();
    let n = sample_indices.len();
    let xtx00_inv = 1.0_f64 / (n as f64);
    let score_sum = model.score_vec().iter().copied().sum::<f64>();
    let mut results = vec![0.0_f64; kept_rows.saturating_mul(3)];
    let mut run = || {
        results.par_chunks_mut(3).enumerate().for_each_init(
            || (vec![0.0_f32; n], vec![0.0_f32; n_samples_full]),
            |(genotype, full_scratch), (kept_idx, out)| {
                let local_row = kept_local_rows[kept_idx] as usize;
                let packed_row =
                    &packed_source[local_row * bytes_per_snp..(local_row + 1) * bytes_per_snp];
                decode_mean_imputed_additive_packed_row_f32(
                    packed_row,
                    n_samples_full,
                    alt_freq[kept_idx],
                    sample_indices,
                    sample_identity,
                    decode_plan.subset_decode_plan(),
                    code4_lut,
                    full_scratch,
                    genotype,
                )
                .expect("prevalidated fused BED row must decode");
                let (score_raw, sum_g, sumsq) =
                    dot_sum_sumsq_intercept_f32_row(genotype, score_f32);
                let score = score_raw as f64 - (sum_g as f64 / n as f64) * score_sum;
                let residual_sumsq = residualized_sumsq_scalar(xtx00_inv, sum_g as f64, sumsq);
                if splmm_residual_sumsq_is_effectively_zero(residual_sumsq, sumsq) {
                    out[0] = f64::NAN;
                    out[1] = f64::NAN;
                    out[2] = 1.0_f64;
                } else if let Some((beta, se, pwald)) =
                    splmm_wald_from_score_denom(score, model.gamma() * residual_sumsq, 1.0_f64)
                {
                    out[0] = beta;
                    out[1] = se;
                    out[2] = pwald;
                } else {
                    out[0] = f64::NAN;
                    out[1] = f64::NAN;
                    out[2] = 1.0_f64;
                }
            },
        );
    };
    if let Some(pool) = pool {
        pool.install(run);
    } else {
        run();
    }
    results
}

#[allow(clippy::too_many_arguments)]
fn splmm_raw_eval_approx_gpu_chunk(
    gpu_ctx: &crate::bed2bit_gpu::Bed2BitGpuContext,
    gpu_rhs: &crate::bed2bit_gpu::Bed2BitRhsMatrix,
    packed_source: &[u8],
    chunk: &SplmmApproxGpuChunk,
    n_samples_full: usize,
    bytes_per_snp: usize,
    sample_indices: &[usize],
    sample_identity: bool,
    model: &crate::splmm_approx::ResidualizedApproxScanModel,
    score_f32: &[f32],
    code4_lut: &[[u8; 4]; 256],
    decode_plan: &AdditiveDecodePlan,
    pool: Option<&Arc<rayon::ThreadPool>>,
    dot_block: &mut Vec<f32>,
    timing: &mut SplmmPackedScanTiming,
    stage_timing: bool,
    gpu_ok_chunks: &mut u64,
    gpu_fallback_chunks: &mut u64,
    gpu_fallback_warned: &mut bool,
) -> Vec<f64> {
    let kept_rows = chunk.source_rows.len();
    if kept_rows == 0 {
        return Vec::new();
    }
    if dot_block.len() < kept_rows {
        dot_block.resize(kept_rows, 0.0_f32);
    }
    let source_bytes = chunk.rows_read.saturating_mul(bytes_per_snp);
    let row_indices = (kept_rows != chunk.rows_read).then_some(chunk.kept_local_rows.as_slice());
    let gpu_t0 = stage_timing.then(Instant::now);
    let gpu_res = gpu_ctx.gemm_fwd_f32(
        &packed_source[..source_bytes],
        bytes_per_snp,
        row_indices,
        &chunk.lut4[..kept_rows * 4],
        kept_rows,
        n_samples_full,
        gpu_rhs,
        &mut dot_block[..kept_rows],
    );
    if let Some(t0) = gpu_t0 {
        timing.gpu_secs += t0.elapsed().as_secs_f64();
    }
    match gpu_res {
        Ok(()) => {
            *gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
            let assoc_t0 = stage_timing.then(Instant::now);
            let results = splmm_raw_assoc_from_gpu_dots(
                &dot_block[..kept_rows],
                &chunk.centered_ss,
                &chunk.raw_ss,
                model.gamma(),
                pool,
            );
            if let Some(t0) = assoc_t0 {
                timing.assoc_secs += t0.elapsed().as_secs_f64();
            }
            results
        }
        Err(err) => {
            if !*gpu_fallback_warned {
                crate::bed2bit_gpu::emit_gpu_fallback_warning(
                    "SPLMM-approx",
                    gpu_ctx.backend_tag(),
                    &err,
                );
                *gpu_fallback_warned = true;
            }
            *gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
            let assoc_t0 = stage_timing.then(Instant::now);
            let results = splmm_raw_assoc_cpu_fallback_from_packed_source(
                &packed_source[..source_bytes],
                &chunk.kept_local_rows,
                &chunk.alt_freq,
                n_samples_full,
                sample_indices,
                sample_identity,
                model,
                score_f32,
                code4_lut,
                decode_plan,
                pool,
            );
            if let Some(t0) = assoc_t0 {
                timing.assoc_secs += t0.elapsed().as_secs_f64();
            }
            results
        }
    }
}

/// Fallback sample-size cap for materializing the dense `n x n` `V^-1`
/// Cholesky factor `W_inv` (`4 * n^2` bytes in `f32`) when GPU memory budget
/// cannot be queried.
const EXACT_DENSE_GPU_FALLBACK_MAX_N: usize = 6_144;
/// Upper bound on `n` for dense `W_inv` GPU exact scan on unified-memory
/// backends (Metal) to bound one-time host Cholesky + `8 * n^2` `f64` setup.
const EXACT_DENSE_GPU_METAL_CAP_N: usize = 12_288;
/// Upper bound on `n` for dense `W_inv` GPU exact scan on discrete high-HBM
/// backends (CUDA / Ascend; `n = 16384` -> ~1.0 GB `W_inv` in `f32`).
const EXACT_DENSE_GPU_DISCRETE_CAP_N: usize = 16_384;

/// Decide whether the fused GPU exact SparseLMM scan should materialize the
/// dense `n x n` `W_inv` factor for this backend and live GPU memory budget.
///
/// Respects `JX_SPLMM_EXACT_GPU_MAX_N` when set (`0` disables GPU exact scan).
fn exact_dense_gpu_eligible(
    gpu_ctx: &crate::bed2bit_gpu::Bed2BitGpuContext,
    n_snps: usize,
    n_samples_full: usize,
    n: usize,
    p: usize,
) -> bool {
    if let Ok(raw) = std::env::var("JX_SPLMM_EXACT_GPU_MAX_N") {
        if let Ok(val) = raw.trim().parse::<usize>() {
            return n <= val;
        }
    }
    // Building `V^-1` performs `n` sparse solves; for large `n` with fewer
    // SNPs than samples, direct CPU sparse-solve does less total work.
    if n > 4_096 && n_snps < n {
        return false;
    }
    let backend = gpu_ctx.backend_tag();
    let backend_cap = match backend {
        "cuda" | "ascend" => EXACT_DENSE_GPU_DISCRETE_CAP_N,
        "metal" => EXACT_DENSE_GPU_METAL_CAP_N,
        _ => EXACT_DENSE_GPU_FALLBACK_MAX_N,
    };
    if n > backend_cap {
        return false;
    }
    let budget = gpu_ctx.gpu_budget_bytes();
    if budget == 0 {
        return n <= EXACT_DENSE_GPU_FALLBACK_MAX_N;
    }
    // On unified memory (Metal), host `v_inv` (`8 * n^2`) + `W_inv` (`4 * n^2`)
    // share the same pool as GPU buffers, so keep `rhs_u_sqrtw` within 25% of
    // live budget; on discrete VRAM/HBM (CUDA/Ascend), allow up to 50% while
    // reserving at least 512 MiB for GEMM tiles and runtime scratch.
    let reserve_bytes: u64 = 512 * 1024 * 1024;
    let frac_cap = if backend == "metal" {
        budget / 4
    } else {
        budget / 2
    };
    let usable_for_rhs = budget.saturating_sub(reserve_bytes).min(frac_cap);
    let bytes_per_col = (n_samples_full.max(1) as u64).saturating_mul(4);
    let rhs_w_bytes = bytes_per_col.saturating_mul(n as u64);
    let rhs_proj_bytes = bytes_per_col.saturating_mul((1 + p) as u64);
    rhs_w_bytes.saturating_add(rhs_proj_bytes) <= usable_for_rhs
}

fn splmm_raw_assoc_from_exact_gpu_fused(
    d_f64: &[f64],
    proj_f32: &[f32],
    p: usize,
    sigma2: f64,
    xt_w_x_chol: &[f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> Vec<f64> {
    let rows = d_f64.len();
    if rows == 0 {
        return Vec::new();
    }
    let proj_cols = 1 + p;
    let mut out = vec![0.0_f64; rows.saturating_mul(3)];
    let mut compute = || {
        if p == 1 {
            let l00 = xt_w_x_chol[0];
            let xtden00_inv = if l00.is_finite() && l00 > 0.0 {
                1.0 / (l00 * l00)
            } else {
                0.0
            };
            out.par_chunks_mut(3)
                .enumerate()
                .for_each(|(r, out_row)| {
                    let base = r * 2;
                    let score = proj_f32[base] as f64;
                    let c0 = proj_f32[base + 1] as f64;
                    let schur = (d_f64[r] - c0 * c0 * xtden00_inv).max(0.0);
                    if let Some((beta, se, pwald)) =
                        splmm_wald_from_score_denom(score, schur, sigma2)
                    {
                        out_row.copy_from_slice(&[beta, se, pwald]);
                    } else {
                        out_row.copy_from_slice(&[f64::NAN, f64::NAN, 1.0]);
                    }
                });
        } else {
            out.par_chunks_mut(3).enumerate().for_each_init(
                || (vec![0.0_f64; p], vec![0.0_f64; p]),
                |(c_buf, alpha_buf), (r, out_row)| {
                    let base = r * proj_cols;
                    let score = proj_f32[base] as f64;
                    for j in 0..p {
                        c_buf[j] = proj_f32[base + 1 + j] as f64;
                    }
                    cholesky_solve_into(xt_w_x_chol, p, c_buf, alpha_buf);
                    let x_quad: f64 = c_buf.iter().zip(alpha_buf.iter()).map(|(a, b)| a * b).sum();
                    let schur = (d_f64[r] - x_quad).max(0.0);
                    if let Some((beta, se, pwald)) =
                        splmm_wald_from_score_denom(score, schur, sigma2)
                    {
                        out_row.copy_from_slice(&[beta, se, pwald]);
                    } else {
                        out_row.copy_from_slice(&[f64::NAN, f64::NAN, 1.0]);
                    }
                },
            );
        }
    };
    if let Some(pool) = pool {
        pool.install(compute);
    } else {
        compute();
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn splmm_raw_eval_exact_gpu_chunk(
    gpu_ctx: &crate::bed2bit_gpu::Bed2BitGpuContext,
    rhs_u_sqrtw: &crate::bed2bit_gpu::Bed2BitRhsMatrix,
    rhs_proj: &crate::bed2bit_gpu::Bed2BitRhsMatrix,
    packed_source: &[u8],
    chunk: &SplmmApproxGpuChunk,
    n_samples_full: usize,
    bytes_per_snp: usize,
    sample_indices: &[usize],
    sample_identity: bool,
    factor: &SparseJxgrmCholesky,
    exact_workspace: &mut Option<ExactScanBlockWorkspace>,
    exact_capacity: usize,
    solve_workspace: &mut SparseJxgrmSolveWorkspace,
    x_design: &[f64],
    x_design_col_major: &[f64],
    score_f32: &[f32],
    sigma2: f64,
    xt_w_x_chol: &[f64],
    p: usize,
    decode_plan: &AdditiveDecodePlan,
    threads: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
    d_block: &mut Vec<f64>,
    proj_block: &mut Vec<f32>,
    timing: &mut SplmmPackedScanTiming,
    stage_timing: bool,
    gpu_ok_chunks: &mut u64,
    gpu_fallback_chunks: &mut u64,
    gpu_fallback_warned: &mut bool,
) -> Result<Vec<f64>, String> {
    let kept_rows = chunk.source_rows.len();
    if kept_rows == 0 {
        return Ok(Vec::new());
    }
    let proj_cols = 1 + p;
    if d_block.len() < kept_rows {
        d_block.resize(kept_rows, 0.0_f64);
    }
    let need_proj = kept_rows.saturating_mul(proj_cols);
    if proj_block.len() < need_proj {
        proj_block.resize(need_proj, 0.0_f32);
    }
    let source_bytes = chunk.rows_read.saturating_mul(bytes_per_snp);
    let row_indices = (kept_rows != chunk.rows_read).then_some(chunk.kept_local_rows.as_slice());
    let gpu_t0 = stage_timing.then(Instant::now);
    let gpu_res = gpu_ctx.fvlmm_fused_stats_f32(
        &packed_source[..source_bytes],
        bytes_per_snp,
        row_indices,
        &chunk.lut4[..kept_rows * 4],
        kept_rows,
        n_samples_full,
        rhs_u_sqrtw,
        rhs_proj,
        &mut d_block[..kept_rows],
        &mut proj_block[..need_proj],
    );
    if let Some(t0) = gpu_t0 {
        timing.gpu_secs += t0.elapsed().as_secs_f64();
    }
    match gpu_res {
        Ok(()) => {
            *gpu_ok_chunks = gpu_ok_chunks.saturating_add(1);
            let assoc_t0 = stage_timing.then(Instant::now);
            let results = splmm_raw_assoc_from_exact_gpu_fused(
                &d_block[..kept_rows],
                &proj_block[..need_proj],
                p,
                sigma2,
                xt_w_x_chol,
                pool,
            );
            if let Some(t0) = assoc_t0 {
                timing.assoc_secs += t0.elapsed().as_secs_f64();
            }
            Ok(results)
        }
        Err(err) => {
            if !*gpu_fallback_warned {
                crate::bed2bit_gpu::emit_gpu_fallback_warning(
                    "SPLMM-exact",
                    gpu_ctx.backend_tag(),
                    &err,
                );
                *gpu_fallback_warned = true;
            }
            *gpu_fallback_chunks = gpu_fallback_chunks.saturating_add(1);
            let n = sample_indices.len();
            if exact_workspace.is_none() {
                *exact_workspace = Some(ExactScanBlockWorkspace::new(
                    factor,
                    n,
                    p,
                    exact_capacity,
                    threads,
                    xt_w_x_chol,
                )?);
            }
            let ws = exact_workspace.as_mut().unwrap();
            let mut results = Vec::<f64>::with_capacity(kept_rows.saturating_mul(3));
            let packed_slice = &packed_source[..source_bytes];
            for batch_start in (0..kept_rows).step_by(ws.capacity_rows) {
                let batch_end = (batch_start + ws.capacity_rows).min(kept_rows);
                let batch_rows = batch_end - batch_start;
                let batch_genotypes = &mut ws.block[..batch_rows * n];
                let decode_t0 = stage_timing.then(Instant::now);
                let mut run = || {
                    batch_genotypes
                        .par_chunks_mut(n)
                        .enumerate()
                        .for_each_init(
                            || vec![0.0_f32; n_samples_full],
                            |full_scratch, (batch_idx, genotype)| {
                                let kept_idx = batch_start + batch_idx;
                                let local_row = chunk.kept_local_rows[kept_idx] as usize;
                                let packed_row = &packed_slice
                                    [local_row * bytes_per_snp..(local_row + 1) * bytes_per_snp];
                                decode_mean_imputed_additive_packed_row_f32(
                                    packed_row,
                                    n_samples_full,
                                    chunk.alt_freq[kept_idx],
                                    sample_indices,
                                    sample_identity,
                                    decode_plan.subset_decode_plan(),
                                    &packed_byte_lut().code4,
                                    full_scratch,
                                    genotype,
                                )
                                .expect("QC-validated BED row must decode");
                            },
                        );
                };
                if let Some(pool) = pool {
                    pool.install(run);
                } else {
                    run();
                }
                if let Some(t0) = decode_t0 {
                    timing.decode_secs += t0.elapsed().as_secs_f64();
                }
                ws.scan_decoded_block(
                    factor,
                    x_design,
                    x_design_col_major,
                    score_f32,
                    sigma2,
                    xt_w_x_chol,
                    batch_rows,
                    solve_workspace,
                    pool,
                    threads,
                    timing,
                    stage_timing,
                )?;
                results.extend_from_slice(&ws.out_block[..batch_rows * 3]);
            }
            Ok(results)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn splmm_raw_scan_exact_block_single_buffer(
    factor: &SparseJxgrmCholesky,
    exact_workspace: &mut ExactScanBlockWorkspace,
    solve_workspace: &mut SparseJxgrmSolveWorkspace,
    x_design: &[f64],
    x_design_col_major: &[f64],
    score_vec: &[f64],
    score_f32: &[f32],
    ypy: f64,
    df: f64,
    xt_w_x_chol: &[f64],
    packed_block: &[u8],
    source_start: usize,
    rows_here: usize,
    n_samples_full: usize,
    sample_indices: &[usize],
    sample_identity: bool,
    excluded_sample_indices: Option<&[usize]>,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    ranges: &[SplmmRawBimRange],
    block_sites: Option<&[crate::gfcore::SiteInfo]>,
    decode_plan: &AdditiveDecodePlan,
    threads: usize,
    pool: Option<&Arc<rayon::ThreadPool>>,
    timing: &mut SplmmPackedScanTiming,
    stage_timing: bool,
    sink: &mut dyn FnMut(SplmmRawTsvBlockPayload) -> Result<(), String>,
) -> Result<usize, String> {
    let bytes_per_snp = n_samples_full.div_ceil(4);
    if packed_block.len() < rows_here.saturating_mul(bytes_per_snp) {
        return Err("fused SparseLMM BED block is shorter than its row count".to_string());
    }
    if (snps_only || !ranges.is_empty())
        && block_sites.map_or(true, |sites| sites.len() != rows_here)
    {
        return Err("fused SparseLMM BIM metadata block length mismatch".to_string());
    }
    if sample_indices.len() != score_vec.len() || score_f32.len() != score_vec.len() {
        return Err("fused exact SparseLMM sample and score dimensions do not match".to_string());
    }
    if !(ypy.is_finite() && ypy > 0.0 && df.is_finite() && df > 0.0) {
        return Err("fused exact SparseLMM requires finite positive yPy and df".to_string());
    }
    if exact_workspace.n != score_vec.len()
        || exact_workspace.capacity_rows == 0
        || x_design.len() != exact_workspace.n.saturating_mul(exact_workspace.p)
        || x_design_col_major.len() != x_design.len()
        || xt_w_x_chol.len() != exact_workspace.p.saturating_mul(exact_workspace.p)
    {
        return Err("fused exact SparseLMM model dimensions do not match workspace".to_string());
    }

    let qc_t0 = stage_timing.then(Instant::now);
    let mut packed_rel_rows = Vec::<usize>::with_capacity(rows_here);
    let mut source_rows = Vec::<usize>::with_capacity(rows_here);
    let mut alt_freq = Vec::<f32>::with_capacity(rows_here);
    let mut missing_rate = Vec::<f32>::with_capacity(rows_here);
    let qc_rows = splmm_raw_qc_block_parallel(
        packed_block,
        rows_here,
        n_samples_full,
        sample_indices,
        sample_identity,
        excluded_sample_indices,
        sample_indices.len(),
        maf_threshold,
        max_missing_rate,
        het_threshold,
        snps_only,
        ranges,
        block_sites,
        pool,
    );
    for (local_row, qc) in qc_rows.into_iter().enumerate() {
        let Some(qc) = qc else {
            continue;
        };
        packed_rel_rows.push(local_row);
        source_rows.push(source_start + local_row);
        alt_freq.push(qc.alt_freq);
        missing_rate.push(qc.missing_rate);
    }
    if let Some(t0) = qc_t0 {
        timing.qc_secs += t0.elapsed().as_secs_f64();
    }

    let sigma2 = ypy / df;
    let mut total_kept = 0usize;
    for batch_start in (0..packed_rel_rows.len()).step_by(exact_workspace.capacity_rows) {
        let batch_end = (batch_start + exact_workspace.capacity_rows).min(packed_rel_rows.len());
        let batch_rows = batch_end - batch_start;
        let batch_genotypes = &mut exact_workspace.block[..batch_rows * score_vec.len()];
        let decode_t0 = stage_timing.then(Instant::now);
        let mut run = || {
            batch_genotypes
                .par_chunks_mut(score_vec.len())
                .enumerate()
                .for_each_init(
                    || vec![0.0_f32; n_samples_full],
                    |full_scratch, (batch_idx, genotype)| {
                        let kept_idx = batch_start + batch_idx;
                        let local_row = packed_rel_rows[kept_idx];
                        let packed_row = &packed_block
                            [local_row * bytes_per_snp..(local_row + 1) * bytes_per_snp];
                        decode_mean_imputed_additive_packed_row_f32(
                            packed_row,
                            n_samples_full,
                            alt_freq[kept_idx],
                            sample_indices,
                            sample_identity,
                            decode_plan.subset_decode_plan(),
                            &packed_byte_lut().code4,
                            full_scratch,
                            genotype,
                        )
                        .expect("QC-validated BED row must decode");
                    },
                );
        };
        if let Some(pool) = pool {
            pool.install(run);
        } else {
            run();
        }
        if let Some(t0) = decode_t0 {
            timing.decode_secs += t0.elapsed().as_secs_f64();
        }
        exact_workspace.scan_decoded_block(
            factor,
            x_design,
            x_design_col_major,
            score_f32,
            sigma2,
            xt_w_x_chol,
            batch_rows,
            solve_workspace,
            pool,
            threads,
            timing,
            stage_timing,
        )?;
        let sink_t0 = stage_timing.then(Instant::now);
        let payload = SplmmRawTsvBlockPayload {
            source_rows: source_rows[batch_start..batch_end].to_vec(),
            alt_freq: alt_freq[batch_start..batch_end].to_vec(),
            missing_rate: missing_rate[batch_start..batch_end].to_vec(),
            results: exact_workspace.out_block[..batch_rows * 3].to_vec(),
        };
        sink(payload)?;
        if let Some(t0) = sink_t0 {
            timing.sink_secs += t0.elapsed().as_secs_f64();
        }
        total_kept = total_kept.saturating_add(batch_rows);
    }
    Ok(total_kept)
}

#[derive(Default)]
struct SplmmRawTsvBlockPayload {
    source_rows: Vec<usize>,
    alt_freq: Vec<f32>,
    missing_rate: Vec<f32>,
    results: Vec<f64>,
}

impl SplmmRawTsvBlockPayload {
    fn rows(&self) -> usize {
        self.source_rows.len()
    }

    fn append_range(&mut self, other: &Self, start: usize, end: usize) {
        self.source_rows
            .extend_from_slice(&other.source_rows[start..end]);
        self.alt_freq.extend_from_slice(&other.alt_freq[start..end]);
        self.missing_rate
            .extend_from_slice(&other.missing_rate[start..end]);
        self.results
            .extend_from_slice(&other.results[start * 3..end * 3]);
    }
}

struct SplmmRawTsvPayloadBatcher<'a> {
    tx: &'a SyncSender<SplmmRawTsvBlockPayload>,
    max_rows: usize,
    pending: SplmmRawTsvBlockPayload,
    send_secs: &'a mut f64,
}

impl SplmmRawTsvPayloadBatcher<'_> {
    fn send(&mut self, payload: SplmmRawTsvBlockPayload) -> Result<(), String> {
        *self.send_secs += send_tsv_payload_with_wait(self.tx, payload)
            .map_err(|_| "send raw SparseLMM TSV block: writer receiver disconnected")?;
        Ok(())
    }

    fn push(&mut self, payload: SplmmRawTsvBlockPayload) -> Result<(), String> {
        let rows = payload.rows();
        if rows == 0
            || payload.alt_freq.len() != rows
            || payload.missing_rate.len() != rows
            || payload.results.len() != rows.saturating_mul(3)
        {
            return Err(format!(
                "raw SparseLMM TSV payload length mismatch: rows={rows}, af={}, miss={}, results={}",
                payload.alt_freq.len(),
                payload.missing_rate.len(),
                payload.results.len()
            ));
        }
        if self.pending.rows() == 0 && rows == self.max_rows {
            return self.send(payload);
        }
        let mut offset = 0usize;
        while offset < rows {
            let room = self.max_rows.saturating_sub(self.pending.rows());
            let take = room.min(rows - offset);
            if take == 0 {
                let batch = std::mem::take(&mut self.pending);
                self.send(batch)?;
                continue;
            }
            self.pending.append_range(&payload, offset, offset + take);
            offset += take;
            if self.pending.rows() == self.max_rows {
                let batch = std::mem::take(&mut self.pending);
                self.send(batch)?;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), String> {
        if self.pending.rows() > 0 {
            let batch = std::mem::take(&mut self.pending);
            self.send(batch)?;
        }
        Ok(())
    }
}

struct SplmmRawPrefetchedBedBlock {
    source_start: usize,
    rows: usize,
    packed: Vec<u8>,
}

/// Read source-ordered BED blocks on a producer thread using exactly two
/// reusable packed buffers. The consumer returns a buffer only after its QC,
/// decode, association and writer handoff are complete.
fn run_splmm_raw_bed_prefetch<F>(
    mut reader: PackedBedSourceReader,
    n_snps: usize,
    block_rows: usize,
    bytes_per_snp: usize,
    mut consume: F,
) -> Result<usize, String>
where
    F: FnMut(usize, usize, &[u8]) -> Result<(), String>,
{
    let buffer_bytes = block_rows.max(1).saturating_mul(bytes_per_snp);
    let first_buffer = vec![0u8; buffer_bytes];
    // A spare is useful only when there is another block to prefetch.
    let second_buffer = (block_rows < n_snps).then(|| vec![0u8; buffer_bytes]);
    std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = sync_channel::<Result<SplmmRawPrefetchedBedBlock, String>>(1);
        let (recycle_tx, recycle_rx) = sync_channel::<Vec<u8>>(1);
        let worker = scope.spawn(move || -> Result<(), String> {
            let mut source_start = 0usize;
            let mut next_buffer = Some(first_buffer);
            let mut spare_buffer = second_buffer;
            while source_start < n_snps {
                let mut packed = if let Some(buffer) = next_buffer.take() {
                    buffer
                } else if let Some(buffer) = spare_buffer.take() {
                    buffer
                } else {
                    match recycle_rx.recv() {
                        Ok(buffer) => buffer,
                        Err(_) => return Ok(()),
                    }
                };
                let rows = block_rows.min(n_snps - source_start);
                match reader.read_source_block(source_start, rows, &mut packed) {
                    Ok(got) if got == rows => {}
                    Ok(got) => {
                        let error =
                            format!("BED source block length mismatch: got {got}, expected {rows}");
                        let _ = ready_tx.send(Err(error));
                        return Ok(());
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return Ok(());
                    }
                }
                let block_start = source_start;
                source_start = source_start.saturating_add(rows);
                if ready_tx
                    .send(Ok(SplmmRawPrefetchedBedBlock {
                        source_start: block_start,
                        rows,
                        packed,
                    }))
                    .is_err()
                {
                    return Ok(());
                }
                if source_start < n_snps && next_buffer.is_none() {
                    if let Some(buffer) = spare_buffer.take() {
                        next_buffer = Some(buffer);
                    } else {
                        match recycle_rx.recv() {
                            Ok(buffer) => next_buffer = Some(buffer),
                            Err(_) => return Ok(()),
                        }
                    }
                }
            }
            Ok(())
        });

        let mut scanned = 0usize;
        loop {
            let block = match ready_rx.recv() {
                Ok(Ok(block)) => block,
                Ok(Err(error)) => return Err(error),
                Err(_) => break,
            };
            if block.source_start != scanned {
                return Err(format!(
                    "BED prefetch source order mismatch: got {}, expected {scanned}",
                    block.source_start
                ));
            }
            consume(block.source_start, block.rows, &block.packed)?;
            scanned = scanned.saturating_add(block.rows);
            if scanned < n_snps {
                // The producer can already have queued the final block and
                // exited while this block was being consumed. In that case
                // recycling is unnecessary; the queued final block remains
                // available to the consumer.
                let _ = recycle_tx.send(block.packed);
            }
        }
        worker
            .join()
            .map_err(|_| "BED prefetch worker panicked".to_string())??;
        if scanned != n_snps {
            return Err(format!(
                "BED prefetch ended after {scanned} source rows, expected {n_snps}"
            ));
        }
        Ok(scanned)
    })
}

#[cfg(test)]
fn format_splmm_raw_tsv_block(
    sites: &[crate::gfcore::SiteInfo],
    alt_freq: &[f32],
    missing_rate: &[f32],
    results: &[f64],
    model_key: &'static str,
    format_threads: usize,
    format_pool: Option<&rayon::ThreadPool>,
) -> Result<Vec<String>, String> {
    let rows = sites.len();
    if alt_freq.len() != rows
        || missing_rate.len() != rows
        || results.len() != rows.saturating_mul(3)
    {
        return Err(format!(
            "raw SparseLMM TSV formatting length mismatch: sites={rows}, af={}, miss={}, results={}",
            alt_freq.len(),
            missing_rate.len(),
            results.len()
        ));
    }
    if rows == 0 {
        return Ok(Vec::new());
    }

    let format_range = |start: usize, end: usize| -> Result<String, String> {
        let mut text = String::with_capacity((end - start).saturating_mul(96));
        append_assoc_block_from_core_sites(
            &mut text,
            AssocResultLayout::ResultCols {
                schema: AssocResultCols::Basic3,
                row_stride: 3,
            },
            model_key,
            AssocCoreSitesBlock {
                sites: &sites[start..end],
                maf: &alt_freq[start..end],
                miss: AssocMissBlock::Rate(&missing_rate[start..end]),
            },
            &results[start * 3..end * 3],
        )?;
        Ok(text)
    };

    let n_chunks = format_threads.max(1).min(rows);
    if n_chunks <= 1 || rows < 1024 {
        return Ok(vec![format_range(0, rows)?]);
    }
    let Some(format_pool) = format_pool else {
        return Ok(vec![format_range(0, rows)?]);
    };
    let rows_per_chunk = rows.div_ceil(n_chunks);
    let n_chunks = rows.div_ceil(rows_per_chunk);
    format_pool.install(|| {
        (0..n_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start = chunk_idx * rows_per_chunk;
                let end = (start + rows_per_chunk).min(rows);
                format_range(start, end)
            })
            .collect::<Result<Vec<_>, _>>()
    })
}

struct SplmmFormattedTsvBatch {
    parts: Vec<String>,
    used_parts: usize,
    rows: usize,
}

#[allow(clippy::too_many_arguments)]
fn format_splmm_raw_tsv_block_into_parts(
    raw_bim: &crate::gfcore::RawBimChunk,
    parser: &crate::gfcore::RawBimLineParser,
    alt_freq: &[f32],
    missing_rate: &[f32],
    results: &[f64],
    model_key: &'static str,
    format_threads: usize,
    format_pool: Option<&rayon::ThreadPool>,
    parts: &mut [String],
) -> Result<usize, String> {
    let rows = raw_bim.lines.len();
    if alt_freq.len() != rows
        || missing_rate.len() != rows
        || results.len() != rows.saturating_mul(3)
    {
        return Err(format!(
            "raw SparseLMM TSV formatting length mismatch: sites={rows}, af={}, miss={}, results={}",
            alt_freq.len(),
            missing_rate.len(),
            results.len()
        ));
    }
    if rows == 0 {
        return Ok(0);
    }
    let layout = AssocResultLayout::ResultCols {
        schema: AssocResultCols::Basic3,
        row_stride: 3,
    };
    let format_range_into = |start: usize, end: usize, text: &mut String| -> Result<(), String> {
        text.clear();
        let need = (end - start).saturating_mul(96);
        if text.capacity() < need {
            text.reserve(need - text.capacity());
        }
        for row_idx in start..end {
            let (chrom, pos, snp, allele0, allele1) = parser.parse_line_fields(raw_bim, row_idx)?;
            let base = row_idx * 3;
            crate::assoc2tsv::append_assoc_row_from_fields(
                text,
                layout,
                model_key,
                chrom,
                pos as i64,
                snp,
                allele0,
                allele1,
                alt_freq[row_idx],
                missing_rate[row_idx] as f64,
                &results[base..base + 3],
            );
        }
        Ok(())
    };

    let n_chunks = format_threads.max(1).min(parts.len()).min(rows);
    if n_chunks <= 1 || rows < 1024 || format_pool.is_none() {
        format_range_into(0, rows, &mut parts[0])?;
        return Ok(1);
    }
    let rows_per_chunk = rows.div_ceil(n_chunks);
    let active_chunks = rows.div_ceil(rows_per_chunk).min(parts.len());
    let format_pool = format_pool.expect("checked format_pool.is_some()");
    format_pool.install(|| {
        parts[..active_chunks]
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(chunk_idx, text)| {
                let start = chunk_idx * rows_per_chunk;
                let end = (start + rows_per_chunk).min(rows);
                format_range_into(start, end, text)
            })
    })?;
    Ok(active_chunks)
}

#[cfg(test)]
fn run_splmm_raw_bed_tsv_writer<R, F>(
    out_tsv: &str,
    bed_prefix: &str,
    gm: PackedGeneticModel,
    format_pool: Option<Arc<rayon::ThreadPool>>,
    format_threads: usize,
    run_scan: F,
) -> Result<(R, usize, SplmmTsvTiming), String>
where
    F: FnOnce(&mut dyn FnMut(SplmmRawTsvBlockPayload) -> Result<(), String>) -> Result<R, String>,
{
    run_splmm_raw_bed_tsv_writer_bounded(
        out_tsv,
        bed_prefix,
        gm,
        format_pool,
        format_threads,
        16_384,
        run_scan,
    )
}

fn run_splmm_raw_bed_tsv_writer_bounded<R, F>(
    out_tsv: &str,
    bed_prefix: &str,
    gm: PackedGeneticModel,
    format_pool: Option<Arc<rayon::ThreadPool>>,
    format_threads: usize,
    writer_block_rows: usize,
    run_scan: F,
) -> Result<(R, usize, SplmmTsvTiming), String>
where
    F: FnOnce(&mut dyn FnMut(SplmmRawTsvBlockPayload) -> Result<(), String>) -> Result<R, String>,
{
    const HEADER: &[u8] = b"chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\tbeta\tse\tchisq\tpwald\n";
    const WRITER_CAPACITY: usize = 16 * 1024 * 1024;
    const TEXT_POOL_DEPTH: usize = 3;
    const MAX_RETAINED_PART_CAP: usize = 16 * 1024 * 1024;
    let start_t0 = Instant::now();
    let format_threads = format_threads.max(1).min(
        format_pool
            .as_ref()
            .map_or(1, |pool| pool.current_num_threads()),
    );
    let (scan_result, writer_result, producer_secs, send_secs, finish_secs) = std::thread::scope(
        |scope| {
            let (tx, rx) = sync_channel::<SplmmRawTsvBlockPayload>(2);
            let (text_free_tx, text_free_rx) = sync_channel::<SplmmFormattedTsvBatch>(TEXT_POOL_DEPTH);
            let (write_tx, write_rx) = sync_channel::<SplmmFormattedTsvBatch>(2);
            let init_part_cap = writer_block_rows
                .max(1024)
                .div_ceil(format_threads)
                .saturating_mul(96);
            for _ in 0..TEXT_POOL_DEPTH {
                let parts = (0..format_threads)
                    .map(|_| String::with_capacity(init_part_cap))
                    .collect();
                let _ = text_free_tx.send(SplmmFormattedTsvBatch {
                    parts,
                    used_parts: 0,
                    rows: 0,
                });
            }

            let out_tsv = out_tsv.to_string();
            let bed_prefix = bed_prefix.to_string();
            let text_free_tx_io = text_free_tx.clone();
            drop(text_free_tx);

            // Stage 2: Dedicated disk I/O writer thread decoupled from BIM read & formatting.
            let io_writer = scope.spawn(move || -> Result<(usize, f64, usize, usize), String> {
                let mut error: Option<String> = None;
                let mut writer = match File::create(&out_tsv) {
                    Ok(file) => Some(BufWriter::with_capacity(WRITER_CAPACITY, file)),
                    Err(e) => {
                        error = Some(format!("create {out_tsv}: {e}"));
                        None
                    }
                };
                let mut write_secs = 0.0_f64;
                let mut total_bytes = 0usize;
                let mut total_blocks = 0usize;
                let mut rows_written = 0usize;
                if let Some(output) = writer.as_mut() {
                    if let Err(e) = output.write_all(HEADER) {
                        error = Some(format!("write header {out_tsv}: {e}"));
                    }
                }
                for mut batch in write_rx {
                    if error.is_none() {
                        if let Some(output) = writer.as_mut() {
                            let write_t0 = Instant::now();
                            let used = batch.used_parts.min(batch.parts.len());
                            let mut bytes_now = 0usize;
                            for text in &batch.parts[..used] {
                                if !text.is_empty() {
                                    if let Err(e) = output.write_all(text.as_bytes()) {
                                        error = Some(format!("write {out_tsv}: {e}"));
                                        break;
                                    }
                                    bytes_now = bytes_now.saturating_add(text.len());
                                }
                            }
                            write_secs += write_t0.elapsed().as_secs_f64();
                            if error.is_none() {
                                total_bytes = total_bytes.saturating_add(bytes_now);
                                total_blocks = total_blocks.saturating_add(1);
                                rows_written = rows_written.saturating_add(batch.rows);
                            }
                        }
                    }
                    for text in &mut batch.parts {
                        if text.capacity() > MAX_RETAINED_PART_CAP {
                            *text = String::new();
                        } else {
                            text.clear();
                        }
                    }
                    batch.used_parts = 0;
                    batch.rows = 0;
                    let _ = text_free_tx_io.send(batch);
                }
                if error.is_none() {
                    if let Some(output) = writer.as_mut() {
                        let write_t0 = Instant::now();
                        if let Err(e) = output.flush() {
                            error = Some(format!("flush {out_tsv}: {e}"));
                        }
                        write_secs += write_t0.elapsed().as_secs_f64();
                    }
                }
                match error {
                    Some(err) => Err(err),
                    None => Ok((rows_written, write_secs, total_bytes, total_blocks)),
                }
            });

            // Stage 1: Zero-allocation raw BIM reader + parallel TSV formatter.
            let format_worker = scope.spawn(move || -> Result<SplmmTsvTiming, String> {
                let mut timing = SplmmTsvTiming {
                    format_threads,
                    ..SplmmTsvTiming::default()
                };
                let bim_t0 = Instant::now();
                let mut bim = BimChunkReader::open(&bed_prefix)?;
                let parser = bim.line_parser();
                let mut raw_bim = crate::gfcore::RawBimChunk::default();
                timing.bim_secs += bim_t0.elapsed().as_secs_f64();
                let mut last_source_row = None::<usize>;
                let model_key = splmm_model_key(gm);
                for payload in rx {
                    let n_rows = payload.source_rows.len();
                    if n_rows == 0 {
                        return Err("raw SparseLMM TSV payload must not be empty".to_string());
                    }
                    if payload.alt_freq.len() != n_rows
                        || payload.missing_rate.len() != n_rows
                        || payload.results.len() != n_rows.saturating_mul(3)
                    {
                        return Err(format!(
                            "raw SparseLMM TSV payload length mismatch: rows={n_rows}, af={}, miss={}, results={}",
                            payload.alt_freq.len(),
                            payload.missing_rate.len(),
                            payload.results.len()
                        ));
                    }
                    if payload.source_rows.windows(2).any(|pair| pair[0] >= pair[1])
                        || last_source_row.is_some_and(|last| payload.source_rows[0] <= last)
                    {
                        return Err(
                            "raw SparseLMM TSV source rows must be strictly increasing".to_string(),
                        );
                    }
                    let bim_t0 = Instant::now();
                    bim.read_selected_raw_rows(payload.source_rows.as_slice(), &mut raw_bim)?;
                    timing.bim_secs += bim_t0.elapsed().as_secs_f64();
                    if raw_bim.lines.len() != n_rows {
                        return Err(format!(
                            "BIM selected row count mismatch: got {}, expected {n_rows}",
                            raw_bim.lines.len()
                        ));
                    }
                    let Ok(mut batch) = text_free_rx.recv() else {
                        return Err("raw SparseLMM TSV I/O writer exited early".to_string());
                    };
                    let format_t0 = Instant::now();
                    let used_parts = format_splmm_raw_tsv_block_into_parts(
                        &raw_bim,
                        &parser,
                        &payload.alt_freq,
                        &payload.missing_rate,
                        &payload.results,
                        model_key,
                        format_threads,
                        format_pool.as_deref(),
                        &mut batch.parts,
                    )?;
                    timing.format_secs += format_t0.elapsed().as_secs_f64();
                    batch.used_parts = used_parts;
                    batch.rows = n_rows;
                    last_source_row = payload.source_rows.last().copied();
                    if write_tx.send(batch).is_err() {
                        return Err("raw SparseLMM TSV I/O writer channel closed".to_string());
                    }
                }
                drop(write_tx);
                Ok(timing)
            });

            let mut send_secs = 0.0_f64;
            let mut payload_batcher = SplmmRawTsvPayloadBatcher {
                tx: &tx,
                max_rows: writer_block_rows.max(1),
                pending: SplmmRawTsvBlockPayload {
                    source_rows: Vec::new(),
                    alt_freq: Vec::new(),
                    missing_rate: Vec::new(),
                    results: Vec::new(),
                },
                send_secs: &mut send_secs,
            };
            let mut sink = |payload| payload_batcher.push(payload);
            let producer_t0 = Instant::now();
            let scan_result = run_scan(&mut sink);
            drop(sink);
            let scan_result = match scan_result {
                Ok(result) => payload_batcher.flush().map(|()| result),
                Err(error) => Err(error),
            };
            let producer_secs = producer_t0.elapsed().as_secs_f64();
            drop(payload_batcher);
            drop(tx);
            let finish_t0 = Instant::now();
            let format_result = match format_worker.join() {
                Ok(result) => result,
                Err(_) => Err("raw SparseLMM TSV format thread panicked".to_string()),
            };
            let io_result = match io_writer.join() {
                Ok(result) => result,
                Err(_) => Err("raw SparseLMM TSV writer thread panicked".to_string()),
            };
            let finish_secs = finish_t0.elapsed().as_secs_f64();
            let writer_result = match (format_result, io_result) {
                (Ok(mut timing), Ok((rows_written, write_secs, bytes, blocks))) => {
                    timing.write_secs = write_secs;
                    timing.bytes = bytes;
                    timing.blocks = blocks;
                    Ok((rows_written, timing))
                }
                (Err(err), _) => Err(err),
                (_, Err(err)) => Err(err),
            };
            (
                scan_result,
                writer_result,
                producer_secs,
                send_secs,
                finish_secs,
            )
        },
    );
    let mut timing = writer_result
        .as_ref()
        .map(|(_, timing)| *timing)
        .unwrap_or_default();
    timing.producer_secs = producer_secs;
    timing.send_secs = send_secs;
    timing.finish_secs = finish_secs;
    timing.total_wall_secs = start_t0.elapsed().as_secs_f64();
    let scan_out = scan_result?;
    let rows_written = writer_result?.0;
    if rows_written == 0 {
        return Err(
            "SPLMM_FUSED_FALLBACK: no SNPs left after fused SparseLMM BED filtering.".to_string(),
        );
    }
    Ok((scan_out, rows_written, timing))
}

fn filter_meta_with_site_keep(
    meta: crate::gfreader::PreparedBedLogicMetaOwned,
    site_keep_full: Option<&[bool]>,
) -> Result<crate::gfreader::PreparedBedLogicMetaOwned, String> {
    let Some(site_keep_full) = site_keep_full else {
        return Ok(meta);
    };
    if site_keep_full.len() != meta.n_snps_total {
        return Err(format!(
            "site_keep length mismatch: got {}, expected {}",
            site_keep_full.len(),
            meta.n_snps_total
        ));
    }
    let mut row_flip = Vec::with_capacity(meta.row_flip.len());
    let mut row_source_indices = Vec::with_capacity(meta.row_source_indices.len());
    let mut missing_rate = Vec::with_capacity(meta.missing_rate.len());
    let mut maf = Vec::with_capacity(meta.maf.len());
    let mut sites = Vec::with_capacity(meta.sites.len());
    let mut site_keep = vec![false; meta.n_snps_total];
    for idx in 0..meta.row_source_indices.len() {
        let src = meta.row_source_indices[idx];
        if site_keep_full[src] {
            row_flip.push(meta.row_flip[idx]);
            row_source_indices.push(src);
            missing_rate.push(meta.missing_rate[idx]);
            maf.push(meta.maf[idx]);
            sites.push(meta.sites[idx].clone());
            site_keep[src] = true;
        }
    }
    if row_flip.is_empty() {
        return Err("No SNPs left after applying site_keep".to_string());
    }
    Ok(crate::gfreader::PreparedBedLogicMetaOwned {
        site_keep,
        row_flip,
        row_source_indices,
        missing_rate,
        maf,
        sites,
        n_samples: meta.n_samples,
        n_snps_total: meta.n_snps_total,
        bytes_per_snp: meta.bytes_per_snp,
    })
}

fn prepare_external_packed_input<'py>(
    packed: Option<PyReadonlyArray2<'py, u8>>,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_missing: Option<PyReadonlyArray1<'py, f32>>,
    row_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<SplmmPreparedInput> {
    let packed_ro = packed.ok_or_else(|| {
        PyRuntimeError::new_err(
            "splmm_assoc_pcg_bed: packed payload path requires `packed` argument.",
        )
    })?;
    let maf_ro = maf.ok_or_else(|| {
        PyRuntimeError::new_err("splmm_assoc_pcg_bed: packed payload path requires `maf` argument.")
    })?;
    let row_flip_ro = row_flip.ok_or_else(|| {
        PyRuntimeError::new_err(
            "splmm_assoc_pcg_bed: packed payload path requires `row_flip` argument.",
        )
    })?;
    if packed_n_samples == 0 {
        return Err(PyRuntimeError::new_err(
            "splmm_assoc_pcg_bed: packed payload path requires packed_n_samples > 0",
        ));
    }

    let packed_arr = packed_ro.as_array();
    if packed_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err(
            "packed must be 2D (m, bytes_per_snp).",
        ));
    }
    let m_packed = packed_arr.shape()[0];
    let bytes_per_snp = packed_arr.shape()[1];
    let expected_bps = packed_n_samples.div_ceil(4);
    if bytes_per_snp != expected_bps {
        return Err(PyRuntimeError::new_err(format!(
            "packed second dimension mismatch: got {bytes_per_snp}, expected {expected_bps}"
        )));
    }

    let row_source_indices = if let Some(row_indices) = row_indices {
        Some(parse_index_vec_i64(
            row_indices.as_slice()?,
            m_packed,
            "row_indices",
        )?)
    } else {
        None
    };
    let m = row_source_indices
        .as_ref()
        .map(|v| v.len())
        .unwrap_or(m_packed);
    let row_maf = match crate::stats_common::array_standard_slice(&maf_ro) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&maf_ro.as_array()),
    };
    let row_flip = match crate::stats_common::array_standard_slice(&row_flip_ro) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip_ro.as_array()),
    };
    let row_missing = if let Some(row_missing_ro) = row_missing {
        match crate::stats_common::array_standard_slice(&row_missing_ro) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&row_missing_ro.as_array()),
        }
    } else {
        vec![f32::NAN; m]
    };
    if row_maf.len() != m || row_flip.len() != m || row_missing.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "packed metadata length mismatch: rows={m}, row_maf={}, row_flip={}, row_missing={}",
            row_maf.len(),
            row_flip.len(),
            row_missing.len()
        )));
    }
    let packed_arc: Arc<[u8]> = match packed_ro.as_slice() {
        Ok(s) => Arc::from(s),
        Err(_) => Arc::from(
            packed_arr
                .as_standard_layout()
                .iter()
                .copied()
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        ),
    };
    Ok(SplmmPreparedInput {
        bed_prefix: None,
        payload: Some(SplmmPreparedPayload::Packed(packed_arc)),
        n_samples_full: packed_n_samples,
        bytes_per_snp,
        row_flip: Arc::from(row_flip),
        row_maf: Arc::from(row_maf),
        row_missing: Arc::from(row_missing),
        row_source_indices: row_source_indices.map(Arc::from),
    })
}

fn prepare_prefix_input_from_external_meta<'py>(
    prefix: &str,
    n_samples_full: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_missing: Option<PyReadonlyArray1<'py, f32>>,
    row_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<SplmmPreparedInput> {
    let bed_prefix = normalize_plink_prefix_local(prefix);
    if bed_prefix.is_empty() {
        return Err(PyRuntimeError::new_err(
            "BED-prefix mode requires a non-empty prefix",
        ));
    }
    if n_samples_full == 0 {
        return Err(PyRuntimeError::new_err("No samples found in BED input."));
    }
    let maf_ro = maf.ok_or_else(|| {
        PyRuntimeError::new_err("splmm_assoc_pcg_bed: mmap metadata path requires `maf` argument.")
    })?;
    let row_flip_ro = row_flip.ok_or_else(|| {
        PyRuntimeError::new_err(
            "splmm_assoc_pcg_bed: mmap metadata path requires `row_flip` argument.",
        )
    })?;
    let row_indices_ro = row_indices.ok_or_else(|| {
        PyRuntimeError::new_err(
            "splmm_assoc_pcg_bed: mmap metadata path requires `row_indices` argument.",
        )
    })?;
    let pgen_source = crate::pgen::path_uses_pgen(&bed_prefix);
    let resident_entry = crate::gload::lookup_resident_packed_bed(&bed_prefix)
        .filter(|entry| entry.n_samples_full == n_samples_full);
    let (bytes_per_snp, n_snps_bed) = if let Some(resident) = resident_entry.as_ref() {
        (resident.bytes_per_snp, resident.n_snps)
    } else if pgen_source {
        (
            n_samples_full.div_ceil(4),
            crate::pgen::count_pgen_variants(&bed_prefix, n_samples_full)
                .map_err(PyRuntimeError::new_err)?,
        )
    } else {
        inspect_plink_bed_shape_local(&bed_prefix, n_samples_full)
            .map_err(PyRuntimeError::new_err)?
    };
    let payload = resident_entry
        .filter(|entry| entry.packed_bed_bytes().is_some())
        .map(SplmmPreparedPayload::Resident);
    let row_source_indices =
        parse_index_vec_i64(row_indices_ro.as_slice()?, n_snps_bed, "row_indices")?;
    let m = row_source_indices.len();
    let row_maf = match crate::stats_common::array_standard_slice(&maf_ro) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&maf_ro.as_array()),
    };
    let row_flip = match crate::stats_common::array_standard_slice(&row_flip_ro) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&row_flip_ro.as_array()),
    };
    let row_missing = if let Some(row_missing_ro) = row_missing {
        match crate::stats_common::array_standard_slice(&row_missing_ro) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&row_missing_ro.as_array()),
        }
    } else {
        vec![f32::NAN; m]
    };
    if row_maf.len() != m || row_flip.len() != m || row_missing.len() != m {
        return Err(PyRuntimeError::new_err(format!(
            "mmap metadata length mismatch: rows={m}, row_maf={}, row_flip={}, row_missing={}",
            row_maf.len(),
            row_flip.len(),
            row_missing.len()
        )));
    }
    Ok(SplmmPreparedInput {
        bed_prefix: Some(bed_prefix),
        payload,
        n_samples_full,
        bytes_per_snp,
        row_flip: Arc::from(row_flip),
        row_maf: Arc::from(row_maf),
        row_missing: Arc::from(row_missing),
        row_source_indices: Some(Arc::from(row_source_indices)),
    })
}

fn prepare_prefix_input(
    prefix: &str,
    n_samples_full: usize,
    site_keep: Option<&[bool]>,
    sample_idx_probe: Option<&[usize]>,
    mmap_window_mb: Option<usize>,
) -> Result<SplmmPreparedInput, String> {
    let bed_prefix = normalize_plink_prefix_local(prefix);
    if bed_prefix.is_empty() {
        return Err("BED-prefix mode requires a non-empty prefix".to_string());
    }
    if n_samples_full == 0 {
        return Err("No samples found in BED input.".to_string());
    }
    let resident_entry = crate::gload::lookup_resident_packed_bed(&bed_prefix)
        .filter(|entry| entry.n_samples_full == n_samples_full);
    let window_mb = mmap_window_mb.filter(|&v| v > 0).unwrap_or(64);
    let meta = prepare_bed_logic_meta_owned_for_stats_samples_with_mmap_window(
        &bed_prefix,
        0.0_f32,
        1.0_f32,
        0.0_f32,
        false,
        sample_idx_probe,
        true,
        Some(window_mb),
        rayon::current_num_threads().max(1),
    )?;
    let meta = filter_meta_with_site_keep(meta, site_keep)?;
    let payload = resident_entry
        .filter(|entry| entry.packed_bed_bytes().is_some())
        .map(SplmmPreparedPayload::Resident);
    Ok(SplmmPreparedInput {
        bed_prefix: Some(bed_prefix),
        payload,
        n_samples_full,
        bytes_per_snp: meta.bytes_per_snp,
        row_flip: Arc::from(meta.row_flip),
        row_maf: Arc::from(meta.maf),
        row_missing: Arc::from(meta.missing_rate),
        row_source_indices: Some(Arc::from(meta.row_source_indices)),
    })
}

#[inline]
fn parse_optional_index_array<'py>(
    raw: Option<&PyReadonlyArray1<'py, i64>>,
    limit: usize,
    label: &str,
) -> PyResult<Option<Vec<usize>>> {
    raw.map(|arr| parse_index_vec_i64(arr.as_slice()?, limit, label))
        .transpose()
}

#[allow(clippy::too_many_arguments)]
fn prepare_splmm_assoc_inputs<'py>(
    prefix: &str,
    y: PyReadonlyArray1<'py, f64>,
    x_cov: Option<PyReadonlyArray2<'py, f64>>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    operator_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_keep: Option<PyReadonlyArray1<'py, bool>>,
    packed: Option<PyReadonlyArray2<'py, u8>>,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_missing: Option<PyReadonlyArray1<'py, f32>>,
    row_indices: Option<PyReadonlyArray1<'py, i64>>,
    model: &str,
    mmap_window_mb: Option<usize>,
) -> PyResult<PreparedSplmmAssoc> {
    let gm = PackedGeneticModel::parse(model)?;
    let bed_prefix = normalize_plink_prefix_local(prefix);
    if bed_prefix.is_empty() {
        return Err(PyRuntimeError::new_err(
            "BED-prefix mode requires a non-empty prefix",
        ));
    }
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    if n_samples_full == 0 {
        return Err(PyRuntimeError::new_err("No samples found in BED input."));
    }

    let y_vec = y.as_slice()?.to_vec();
    let n = y_vec.len();
    if n == 0 {
        return Err(PyRuntimeError::new_err("y must not be empty"));
    }

    let (x_cov_owned, p_cov) = if let Some(x_cov) = &x_cov {
        let x_arr = x_cov.as_array();
        if x_arr.ndim() != 2 {
            return Err(PyRuntimeError::new_err("x_cov must be 2D (n, p_cov)"));
        }
        let (xn, xp) = (x_arr.shape()[0], x_arr.shape()[1]);
        if xn != n {
            return Err(PyRuntimeError::new_err(format!(
                "x_cov row count mismatch: got {xn}, expected {n}"
            )));
        }
        let owned = match crate::stats_common::array_standard_slice(&x_cov) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&x_arr),
        };
        (Some(owned), xp)
    } else {
        (None, 0usize)
    };
    let x_design = build_design_with_intercept(x_cov_owned.as_deref(), n, p_cov);
    let p = p_cov + 1;
    if n <= p {
        return Err(PyRuntimeError::new_err(format!(
            "n must be > p for SparseLMM: n={n}, p={p}"
        )));
    }

    let use_external_packed = packed.is_some() || packed_n_samples > 0;
    let use_external_mmap_meta = !use_external_packed
        && (maf.is_some() || row_flip.is_some() || row_missing.is_some() || row_indices.is_some());
    let site_keep_full = if let Some(site_keep) = site_keep {
        Some(
            match crate::stats_common::array_standard_slice(&site_keep) {
                Ok(s) => s.to_vec(),
                Err(_) => crate::stats_common::copy_array_standard_layout(&site_keep.as_array()),
            },
        )
    } else {
        None
    };
    let scan_sample_probe =
        parse_optional_index_array(sample_indices.as_ref(), n_samples_full, "sample_indices")?;
    let operator_sample_probe = parse_optional_index_array(
        operator_sample_indices.as_ref(),
        n_samples_full,
        "operator_sample_indices",
    )?
    .or_else(|| scan_sample_probe.clone());
    let scan_prepared = if use_external_packed {
        prepare_external_packed_input(
            packed,
            packed_n_samples,
            maf,
            row_flip,
            row_missing,
            row_indices,
        )?
    } else if use_external_mmap_meta {
        prepare_prefix_input_from_external_meta(
            &bed_prefix,
            n_samples_full,
            maf,
            row_flip,
            row_missing,
            row_indices,
        )?
    } else {
        prepare_prefix_input(
            &bed_prefix,
            n_samples_full,
            site_keep_full.as_deref(),
            scan_sample_probe.as_deref(),
            mmap_window_mb,
        )
        .map_err(PyRuntimeError::new_err)?
    };
    let operator_prepared = if use_external_packed || use_external_mmap_meta {
        scan_prepared.clone()
    } else if operator_sample_probe.as_deref() == scan_sample_probe.as_deref() {
        scan_prepared.clone()
    } else {
        prepare_prefix_input(
            &bed_prefix,
            n_samples_full,
            site_keep_full.as_deref(),
            operator_sample_probe.as_deref(),
            mmap_window_mb,
        )
        .map_err(PyRuntimeError::new_err)?
    };

    let scan_sample_idx: Vec<usize> = if let Some(parsed) = scan_sample_probe {
        if parsed.len() != n {
            return Err(PyRuntimeError::new_err(format!(
                "sample_indices length mismatch: got {}, expected {n}",
                parsed.len()
            )));
        }
        parsed
    } else {
        if n != scan_prepared.n_samples_full {
            return Err(PyRuntimeError::new_err(format!(
                "len(y)={} must equal scan n_samples={} when sample_indices is not provided",
                n, scan_prepared.n_samples_full
            )));
        }
        (0..n).collect()
    };

    let operator_sample_idx: Vec<usize> = if let Some(parsed) = operator_sample_probe {
        if parsed.len() != n {
            return Err(PyRuntimeError::new_err(format!(
                "operator_sample_indices length mismatch: got {}, expected {n}",
                parsed.len()
            )));
        }
        parsed
    } else {
        if n != operator_prepared.n_samples_full {
            return Err(PyRuntimeError::new_err(format!(
                "len(y)={} must equal operator n_samples={} when operator_sample_indices is not provided",
                n, operator_prepared.n_samples_full
            )));
        }
        (0..n).collect()
    };

    Ok(PreparedSplmmAssoc {
        gm,
        y_vec,
        x_design,
        scan_prepared,
        operator_prepared,
        scan_sample_idx,
        operator_sample_idx,
    })
}

#[inline]
pub(crate) fn n_rhat_progress_total(m: usize, count: usize) -> usize {
    count.min(m).saturating_add(1).max(1)
}

pub(crate) fn decode_rhat_markers_col_major(
    scan_prepared: &SplmmPreparedInput,
    scan_sample_idx: &[usize],
    gm: PackedGeneticModel,
    rhat_rows: &[usize],
    progress_callback: Option<&Py<PyAny>>,
    progress_stage: usize,
    progress_total: usize,
    mmap_window_mb: Option<usize>,
) -> Result<Vec<f64>, String> {
    let n = scan_sample_idx.len();
    let n_rhat = rhat_rows.len();
    let decode_plan =
        AdditiveDecodePlan::from_sample_indices(scan_prepared.n_samples_full, scan_sample_idx);
    let pgen_source = scan_prepared.payload.is_none()
        && scan_prepared
            .bed_prefix
            .as_deref()
            .is_some_and(crate::pgen::path_uses_pgen);
    let mut pgen_reader = if pgen_source {
        let prefix = scan_prepared
            .bed_prefix
            .as_deref()
            .ok_or_else(|| "SparseLMM PGEN row decode is missing its source path".to_string())?;
        Some(PackedBedSourceReader::open(
            prefix,
            scan_prepared.n_samples_full,
        )?)
    } else {
        None
    };
    let pgen_sampled_rows = if let Some(reader) = pgen_reader.as_mut() {
        let rhat_source_rows: Vec<usize> = rhat_rows
            .iter()
            .map(|&row_idx| {
                scan_prepared
                    .row_source_indices
                    .as_ref()
                    .map_or(row_idx, |indices| indices[row_idx])
            })
            .collect();
        let total_bytes = rhat_source_rows
            .len()
            .checked_mul(scan_prepared.bytes_per_snp)
            .ok_or_else(|| "SparseLMM PGEN gamma sample buffer overflow".to_string())?;
        let mut buf = vec![0u8; total_bytes];
        reader.read_source_rows_sparse(&rhat_source_rows, &mut buf)?;
        Some(buf)
    } else {
        None
    };
    let mut row_source = if let Some(payload) = scan_prepared.payload.as_ref() {
        Some(PackedRowDecodeSource::Resident {
            packed_flat: payload.as_bytes(),
            bytes_per_snp: scan_prepared.bytes_per_snp,
        })
    } else if pgen_source {
        None
    } else {
        let prefix = scan_prepared.bed_prefix.as_deref().ok_or_else(|| {
            "SparseLMM requires a PLINK input path for windowed row decode.".to_string()
        })?;
        let window_mb = mmap_window_mb.filter(|&v| v > 0).unwrap_or(64);
        Some(PackedRowDecodeSource::Windowed(WindowedBedMatrix::open(
            prefix, window_mb,
        )?))
    };
    let mut sampled_markers = vec![0.0_f64; n * n_rhat];
    let mut tmp_snp = vec![0.0_f64; n];
    for (col, &row_idx) in rhat_rows.iter().enumerate() {
        if let Some(sampled_buf) = pgen_sampled_rows.as_deref() {
            let row_start = col * scan_prepared.bytes_per_snp;
            let pgen_row = &sampled_buf[row_start..row_start + scan_prepared.bytes_per_snp];
            decode_packed_row_model_enum_into_f64(
                pgen_row,
                scan_prepared.row_flip[row_idx],
                scan_prepared.row_maf[row_idx],
                n,
                gm,
                decode_plan.sample_identity(),
                decode_plan.sample_byte_idx(),
                decode_plan.sample_bit_shift(),
                &mut tmp_snp,
            );
        } else {
            decode_indexed_row_model_into_f64(
                row_source.as_mut().ok_or_else(|| {
                    "SparseLMM row decoder is missing its PLINK source".to_string()
                })?,
                scan_prepared.row_flip.as_ref(),
                scan_prepared.row_maf.as_ref(),
                scan_prepared.row_source_indices.as_deref(),
                row_idx,
                n,
                gm,
                decode_plan.sample_identity(),
                decode_plan.sample_byte_idx(),
                decode_plan.sample_bit_shift(),
                &mut tmp_snp,
            )?;
        }
        for i in 0..n {
            sampled_markers[col * n + i] = tmp_snp[i];
        }
        if progress_callback.is_some() {
            emit_progress_callback(progress_callback, progress_stage, col + 1, progress_total)?;
        }
    }
    Ok(sampled_markers)
}

#[inline]
fn trivial_pcg_solve_info() -> PcgSolveInfo {
    PcgSolveInfo {
        converged: true,
        iters: 1,
        rel_res: 0.0,
    }
}

#[inline]
pub(crate) fn trivial_pcg_null_info(n: usize, p: usize) -> PcgSplmmNullModelInfo {
    PcgSplmmNullModelInfo {
        v_inv_y: trivial_pcg_solve_info(),
        v_inv_x: PcgMatrixSolveInfo {
            n_rows: n,
            n_cols: p,
            converged_all: true,
            max_iters: 1,
            max_rel_res: 0.0,
            column_info: vec![trivial_pcg_solve_info(); p],
        },
    }
}

#[inline]
pub(crate) fn trivial_pcg_rhat_info(
    n: usize,
    n_markers_requested: usize,
    n_markers_used: usize,
) -> PcgSplmmRHatResult {
    PcgSplmmRHatResult {
        n_markers_requested,
        n_markers_used,
        solve_info: PcgMatrixSolveInfo {
            n_rows: n,
            n_cols: n_markers_requested,
            converged_all: true,
            max_iters: 1,
            max_rel_res: 0.0,
            column_info: vec![trivial_pcg_solve_info(); n_markers_requested],
        },
    }
}

#[inline]
pub(crate) fn emit_progress_callback(
    cb: Option<&Py<PyAny>>,
    stage: usize,
    done: usize,
    total: usize,
) -> Result<(), String> {
    let total_use = total.max(1);
    let done_use = done.min(total_use);
    if let Some(cb) = cb {
        Python::attach(|py| -> PyResult<()> {
            py.check_signals()?;
            cb.call1(py, (stage, done_use, total_use))?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
fn xtx_chol_from_design(x_design: &[f64], n: usize, p: usize) -> Result<Vec<f64>, String> {
    if n == 0 || p == 0 {
        return Err("SparseLMM XtX chol requires n > 0 and p > 0".to_string());
    }
    if x_design.len() != n * p {
        return Err(format!(
            "SparseLMM XtX design length mismatch: got {}, expected {}",
            x_design.len(),
            n * p
        ));
    }
    // XtX via dsyrk: X is n×p row-major ≡ p×n column-major with lda=p.
    let mut xtx = vec![0.0_f64; p * p];
    {
        use crate::blas::{
            cblas_dsyrk_dispatch, CblasInt, CBLAS_COL_MAJOR, CBLAS_NO_TRANS, CBLAS_UPPER,
        };
        unsafe {
            cblas_dsyrk_dispatch(
                CBLAS_COL_MAJOR,
                CBLAS_UPPER,
                CBLAS_NO_TRANS,
                p as CblasInt,
                n as CblasInt,
                1.0_f64,
                x_design.as_ptr(),
                p as CblasInt,
                0.0_f64,
                xtx.as_mut_ptr(),
                p as CblasInt,
            );
        }
    }
    for a in 0..p {
        for b in 0..a {
            xtx[b * p + a] = xtx[a * p + b];
        }
    }
    spd_cholesky_with_jitter(&xtx, p, "SparseLMM XtX")
}

#[inline]
fn residualized_sumsq_from_xtx_chol(
    xtx_chol: &[f64],
    p: usize,
    xts: &[f64],
    alpha: &mut [f64],
    s_sq: f64,
) -> f64 {
    cholesky_solve_into(xtx_chol, p, xts, alpha);
    let x_quad = xts
        .iter()
        .zip(alpha.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>();
    (s_sq - x_quad).max(0.0_f64)
}

#[inline]
fn scalar_spd_inv_from_chol(chol: &[f64], p: usize) -> Option<f64> {
    if p != 1 || chol.len() != 1 {
        return None;
    }
    let x00 = chol[0] * chol[0];
    if x00.is_finite() && x00 > SPLMM_TINY {
        Some(1.0_f64 / x00)
    } else {
        None
    }
}

#[inline]
fn residualized_sumsq_scalar(xtx00_inv: f64, xts0: f64, s_sq: f64) -> f64 {
    (s_sq - xts0 * xts0 * xtx00_inv).max(0.0_f64)
}

#[inline]
pub(crate) fn splmm_residual_sumsq_is_effectively_zero(resid_s_sq: f64, raw_s_sq: f64) -> bool {
    if !(resid_s_sq.is_finite() && raw_s_sq.is_finite()) {
        return true;
    }
    let raw_scale = raw_s_sq.abs().max(1.0_f64);
    let tol = SPLMM_RESIDUAL_SSQ_ABS_EPS.max(SPLMM_RESIDUAL_SSQ_REL_EPS * raw_scale);
    resid_s_sq <= tol
}

#[inline]
fn cast_f64_slice_to_f32(input: &[f64]) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(input.len());
    for &value in input {
        if !value.is_finite() {
            return Err("SparseLMM scan received non-finite dense operand".to_string());
        }
        out.push(value as f32);
    }
    Ok(out)
}

#[inline]
fn pack_score_design_rhs_f32(
    score: &[f64],
    x_design: &[f64],
    p: usize,
) -> Result<Vec<f32>, String> {
    let n = score.len();
    if x_design.len() != n.saturating_mul(p) {
        return Err(format!(
            "SparseLMM scan RHS length mismatch: len(x_design)={}, expected {}",
            x_design.len(),
            n.saturating_mul(p)
        ));
    }
    let score_f32 = cast_f64_slice_to_f32(score)?;
    let x_design_f32 = cast_f64_slice_to_f32(x_design)?;
    let rhs_cols = p
        .checked_add(1)
        .ok_or_else(|| "SparseLMM scan RHS column overflow".to_string())?;
    let mut rhs = vec![0.0_f32; n.saturating_mul(rhs_cols)];
    for i in 0..n {
        let dst = &mut rhs[i * rhs_cols..(i + 1) * rhs_cols];
        dst[0] = score_f32[i];
        dst[1..].copy_from_slice(&x_design_f32[i * p..(i + 1) * p]);
    }
    Ok(rhs)
}

#[inline]
fn additive_row_sumsq_f64(row: &[f32]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // Widen before multiplication, as in the scalar reference. No FMA or
        // fast-math; only the reduction order changes for imputed values.
        unsafe {
            let mut low = vdupq_n_f64(0.0);
            let mut high = vdupq_n_f64(0.0);
            let mut c = 0;
            while c + 4 <= row.len() {
                let g = vld1q_f32(row.as_ptr().add(c));
                let lo = vcvt_f64_f32(vget_low_f32(g));
                let hi = vcvt_f64_f32(vget_high_f32(g));
                low = vaddq_f64(low, vmulq_f64(lo, lo));
                high = vaddq_f64(high, vmulq_f64(hi, hi));
                c += 4;
            }
            let mut lanes = [0.0_f64; 2];
            vst1q_f64(lanes.as_mut_ptr(), vaddq_f64(low, high));
            let mut ss = lanes[0] + lanes[1];
            for &value in &row[c..] {
                let vf = value as f64;
                ss += vf * vf;
            }
            ss
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut ss = 0.0_f64;
        for &value in row {
            let vf = value as f64;
            ss += vf * vf;
        }
        ss
    }
}

fn row_major_block_sumsq_f64(
    block: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(out.len(), rows);
    let use_parallel = pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && rows.saturating_mul(cols) >= 16_384usize;
    if use_parallel {
        let mut run = || {
            out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                let row = &block[r * cols..(r + 1) * cols];
                *dst = additive_row_sumsq_f64(row);
            });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
        return;
    }
    for r in 0..rows {
        let row = &block[r * cols..(r + 1) * cols];
        out[r] = additive_row_sumsq_f64(row);
    }
}

#[inline]
fn additive_row_sumsq_from_counts(
    missing: usize,
    het: usize,
    hom_alt: usize,
    n_selected: usize,
    row_flip: bool,
    row_maf: f32,
) -> f64 {
    let non_missing = n_selected.saturating_sub(missing);
    let hom_two = if row_flip {
        non_missing.saturating_sub(het).saturating_sub(hom_alt)
    } else {
        hom_alt
    };
    let mean_g = (2.0_f64 * row_maf as f64).clamp(0.0_f64, 2.0_f64);
    4.0_f64.mul_add(
        hom_two as f64,
        (het as f64) + (missing as f64) * mean_g * mean_g,
    )
}

fn packed_block_additive_sumsq_from_counts<G: GenotypeMatrix>(
    input: &UnifiedInput<G>,
    row_start: usize,
    rows_here: usize,
    scan_sample_idx: &[usize],
    sample_identity: bool,
    selected_excluded_sample_idx: Option<&[usize]>,
    out: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) -> bool {
    if rows_here == 0 || out.len() != rows_here {
        return rows_here == 0;
    }
    if !sample_identity && selected_excluded_sample_idx.is_none() {
        return false;
    }
    let row_end = match row_start.checked_add(rows_here) {
        Some(value) => value,
        None => return false,
    };
    if row_end > input.stats.maf.len()
        || row_end > input.stats.row_flip.len()
        || row_end > input.stats.row_source_indices.len()
    {
        return false;
    }
    let first_src_idx = input.stats.row_source_indices[row_start];
    if input.matrix.source_row_bytes(first_src_idx).len() != input.stats.bytes_per_snp {
        return false;
    }
    let n_selected = scan_sample_idx.len();
    let n_samples_full = input.stats.n_samples_full;
    let use_parallel = pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && rows_here.saturating_mul(input.stats.bytes_per_snp) >= 16_384usize;
    let mut run = || {
        out.par_iter_mut().enumerate().for_each(|(local_idx, dst)| {
            let row_idx = row_start + local_idx;
            let src_idx = input.stats.row_source_indices[row_idx];
            let row = input.matrix.source_row_bytes(src_idx);
            let (missing, het, hom_alt) = if sample_identity {
                count_packed_row_counts(row, n_selected)
            } else {
                count_packed_row_counts_selected_with_excluded(
                    row,
                    n_samples_full,
                    scan_sample_idx,
                    selected_excluded_sample_idx,
                )
            };
            *dst = additive_row_sumsq_from_counts(
                missing,
                het,
                hom_alt,
                n_selected,
                input.stats.row_flip[row_idx],
                input.stats.maf[row_idx],
            );
        });
    };
    if use_parallel {
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
    } else {
        for (local_idx, dst) in out.iter_mut().enumerate() {
            let row_idx = row_start + local_idx;
            let src_idx = input.stats.row_source_indices[row_idx];
            let row = input.matrix.source_row_bytes(src_idx);
            let (missing, het, hom_alt) = if sample_identity {
                count_packed_row_counts(row, n_selected)
            } else {
                count_packed_row_counts_selected_with_excluded(
                    row,
                    n_samples_full,
                    scan_sample_idx,
                    selected_excluded_sample_idx,
                )
            };
            *dst = additive_row_sumsq_from_counts(
                missing,
                het,
                hom_alt,
                n_selected,
                input.stats.row_flip[row_idx],
                input.stats.maf[row_idx],
            );
        }
    }
    true
}

#[inline]
fn row_major_to_col_major_f64(
    input: &[f64],
    n_rows: usize,
    n_cols: usize,
) -> Result<Vec<f64>, String> {
    if input.len() != n_rows.saturating_mul(n_cols) {
        return Err(format!(
            "row-major matrix length mismatch: got {}, expected {}",
            input.len(),
            n_rows.saturating_mul(n_cols)
        ));
    }
    let mut out = vec![0.0_f64; n_rows.saturating_mul(n_cols)];
    for row in 0..n_rows {
        let src = &input[row * n_cols..(row + 1) * n_cols];
        for col in 0..n_cols {
            out[col * n_rows + row] = src[col];
        }
    }
    Ok(out)
}

#[inline]
fn xt_vec_row_major(
    x_row_major: &[f64],
    n_samples: usize,
    n_covariates: usize,
    vec_in: &[f64],
    out: &mut [f64],
) {
    out.fill(0.0);
    for i in 0..n_samples {
        let yi = vec_in[i];
        let row = &x_row_major[i * n_covariates..(i + 1) * n_covariates];
        for j in 0..n_covariates {
            out[j] += row[j] * yi;
        }
    }
}

#[inline]
fn spd_cholesky_with_jitter(matrix: &[f64], dim: usize, label: &str) -> Result<Vec<f64>, String> {
    if dim == 0 {
        return Err(format!("{label} requires dim > 0"));
    }
    if matrix.len() != dim * dim {
        return Err(format!(
            "{label} matrix length mismatch: got {}, expected {}",
            matrix.len(),
            dim * dim
        ));
    }
    let mut chol = matrix.to_vec();
    if cholesky_inplace(&mut chol, dim).is_some() {
        return Ok(chol);
    }
    let trace = (0..dim).map(|i| matrix[i * dim + i].abs()).sum::<f64>();
    let base = (trace / (dim.max(1) as f64)).max(1.0) * 1e-10_f64;
    for k in 0..8 {
        chol.copy_from_slice(matrix);
        let jitter = base * 10.0_f64.powi(k);
        for i in 0..dim {
            chol[i * dim + i] += jitter;
        }
        if cholesky_inplace(&mut chol, dim).is_some() {
            return Ok(chol);
        }
    }
    Err(format!("{label} is not SPD even after diagonal jitter"))
}

#[inline]
fn sparse_diag_stats<V: crate::cholesky::SparseGrmCscView + ?Sized>(
    csc: &V,
    scale: f64,
    diag_add: f64,
) -> Result<(f64, f64, f64), String> {
    if csc.n_samples() == 0 {
        return Err("SparseLMM diagonal stats require n_samples > 0".to_string());
    }
    let mut sum_abs = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    let mut max_diag = 0.0_f64;
    for col in 0..csc.n_samples() {
        let start = csc.col_ptr()[col] as usize;
        let end = csc.col_ptr()[col + 1] as usize;
        let mut found_diag = false;
        for idx in start..end {
            if csc.row_indices()[idx] as usize == col {
                let diag = csc.values()[idx] * scale + diag_add;
                if !diag.is_finite() {
                    return Err(format!(
                        "SparseLMM diagonal contains non-finite value at column {col}"
                    ));
                }
                let abs_diag = diag.abs();
                sum_abs += abs_diag;
                if diag < min_diag {
                    min_diag = diag;
                }
                if diag > max_diag {
                    max_diag = diag;
                }
                found_diag = true;
                break;
            }
        }
        if !found_diag {
            return Err(format!("SparseLMM diagonal is missing at column {col}"));
        }
    }
    Ok((
        (sum_abs / (csc.n_samples() as f64)).max(SPLMM_TINY),
        min_diag,
        max_diag,
    ))
}

fn sparse_grm_to_dense<V: crate::cholesky::SparseGrmCscView + ?Sized>(csc: &V) -> Vec<f64> {
    let n = csc.n_samples();
    let mut dense = vec![0.0_f64; n.saturating_mul(n)];
    for col in 0..n {
        let start = csc.col_ptr()[col] as usize;
        let end = csc.col_ptr()[col + 1] as usize;
        for idx in start..end {
            let row = csc.row_indices()[idx] as usize;
            let value = csc.values()[idx];
            dense[row * n + col] = value;
            dense[col * n + row] = value;
        }
    }
    dense
}

#[inline]
fn sparse_cholesky_max_l_nnz() -> usize {
    std::env::var("JX_SPARSE_CHOLESKY_MAX_L_NNZ")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(SPLMM_DEFAULT_SPARSE_CHOLESKY_MAX_L_NNZ)
}

#[inline]
fn normalize_sparse_subset_request<'a>(
    sample_idx: &'a [usize],
    full_n: usize,
) -> Result<Option<&'a [usize]>, String> {
    if sample_idx.iter().any(|&sid| sid >= full_n) {
        return Err(format!(
            "SparseLMM sample index out of bounds for sparse n_samples={full_n}"
        ));
    }
    if sample_idx.len() == full_n && sample_idx.iter().enumerate().all(|(i, &sid)| sid == i) {
        Ok(None)
    } else {
        Ok(Some(sample_idx))
    }
}

#[inline]
fn sparse_splmm_resolve_path(
    prefix: &str,
    sparse_jxgrm_path: Option<&str>,
) -> Result<String, String> {
    let raw_path = sparse_jxgrm_path.map(|s| s.to_string()).unwrap_or_else(|| {
        let spgrm_path = format!("{prefix}.spgrm");
        let jxgrm_path = format!("{prefix}.jxgrm");
        if std::path::Path::new(&jxgrm_path).exists() && !std::path::Path::new(&spgrm_path).exists()
        {
            jxgrm_path
        } else {
            spgrm_path
        }
    });
    let path = resolve_sparse_grm_input_path(&raw_path)?;
    if !Path::new(&path).exists() {
        return Err(format!(
            "SparseLMM requires a sparse kinship file, but none was found at: {path}"
        ));
    }
    Ok(path)
}

#[inline]
fn sparse_splmm_load_analysis(
    path: &str,
    expected_n: usize,
    sample_idx: &[usize],
    progress_callback: Option<&Py<PyAny>>,
) -> Result<Arc<SparseJxgrmCholeskyAnalysis>, String> {
    let sparse_n = sparse_jxgrm_header_n_samples(&path)?;
    let subset_request = normalize_sparse_subset_request(sample_idx, sparse_n)?;
    let target_n = subset_request.map(|idx| idx.len()).unwrap_or(sparse_n);
    if target_n != expected_n {
        return Err(format!(
            "SparseLMM kinship size mismatch: sparse target n={}, expected {} from {path}",
            target_n, expected_n
        ));
    }
    let analysis = sparse_cholesky_analyze_subset_jxgrm_path_cached_with_progress(
        &path,
        subset_request,
        |stage, done, total| {
            let stage_idx = match stage {
                SparseJxgrmAnalyzeProgressStage::OpenFile => 1usize,
                SparseJxgrmAnalyzeProgressStage::ValidateCsc => 2usize,
                SparseJxgrmAnalyzeProgressStage::DirectSamples => 3usize,
                SparseJxgrmAnalyzeProgressStage::SymbolicAnalyze => 4usize,
            };
            emit_progress_callback(progress_callback, stage_idx, done, total)
        },
    )?;
    if analysis.dim() != expected_n {
        return Err(format!(
            "SparseLMM analyzed dim mismatch: analyzed {}, expected {} from {path}",
            analysis.dim(),
            expected_n
        ));
    }
    Ok(analysis)
}

#[inline]
fn sparse_splmm_factorize_analysis(
    analysis: &SparseJxgrmCholeskyAnalysis,
    lbd: f64,
    threads: usize,
    progress_callback: Option<&Py<PyAny>>,
) -> Result<SparseJxgrmCholesky, String> {
    if !lbd.is_finite() || lbd < 0.0 {
        return Err(format!(
            "SparseLMM requires finite non-negative lambda, got lambda={lbd}"
        ));
    }
    let (diag_mean_abs, diag_min, diag_max) = analysis.diag_stats_scaled(1.0_f64, lbd)?;
    let max_l_nnz = sparse_cholesky_max_l_nnz();
    let estimated_l_nnz = analysis.factor_nnz_estimate();
    if estimated_l_nnz > max_l_nnz {
        return Err(format!(
            "SparseLMM symbolic factor is too large for direct Cholesky: estimated L nnz={} exceeds limit {}. \
Set `JX_SPARSE_CHOLESKY_MAX_L_NNZ` to override.",
            estimated_l_nnz, max_l_nnz
        ));
    }
    let rel_shifts = [
        0.0_f64, 1e-12_f64, 1e-10_f64, 1e-8_f64, 1e-6_f64, 1e-5_f64, 1e-4_f64, 1e-3_f64, 1e-2_f64,
        1e-1_f64,
    ];
    emit_progress_callback(progress_callback, 5, 0, rel_shifts.len().max(1))?;
    let mut last_err = None::<String>;
    for (attempt_idx, &rel) in rel_shifts.iter().enumerate() {
        let diag_shift = diag_mean_abs * rel;
        match analysis.factorize_sigma_g2_k_plus_sigma_e2_i_with_diag_shift_parallel(
            1.0_f64,
            lbd,
            diag_shift,
            threads.max(1),
        ) {
            Ok(factor) => {
                emit_progress_callback(
                    progress_callback,
                    5,
                    rel_shifts.len().max(1),
                    rel_shifts.len().max(1),
                )?;
                return Ok(factor);
            }
            Err(err) => {
                last_err = Some(err);
                emit_progress_callback(
                    progress_callback,
                    5,
                    (attempt_idx + 1).min(rel_shifts.len().max(1)),
                    rel_shifts.len().max(1),
                )?;
            }
        }
    }
    let last_msg = last_err.unwrap_or_else(|| "unknown sparse Cholesky failure".to_string());
    let lambda_near_boundary = lbd <= diag_mean_abs * 1e-8_f64;
    let hint = if lambda_near_boundary {
        "lambda is near zero, so sparse thresholding can make K + lambda I indefinite; auto-ridge failed. Try a smaller sparse cutoff such as `-splmm 0.01` or `-splmm 0.001`."
    } else {
        "hard-thresholded sparse GRM is not numerically SPD enough for LLT; try a smaller sparse cutoff such as `-splmm 0.01` or `-splmm 0.001`."
    };
    let msg = format!(
        "SparseLMM factorization failed after adaptive diagonal ridge escalation; \
lambda={lbd:.6e}, mean_diag={diag_mean_abs:.6e}, \
min_diag={diag_min:.6e}, max_diag={diag_max:.6e}. Last error: {last_msg}. Hint: {hint}"
    );
    Err(msg)
}

#[inline]
fn sparse_splmm_load_factor(
    prefix: &str,
    sparse_jxgrm_path: Option<&str>,
    expected_n: usize,
    sample_idx: &[usize],
    lbd: f64,
    threads: usize,
    progress_callback: Option<&Py<PyAny>>,
) -> Result<SparseJxgrmCholesky, String> {
    let path = sparse_splmm_resolve_path(prefix, sparse_jxgrm_path)?;
    let analysis = sparse_splmm_load_analysis(&path, expected_n, sample_idx, progress_callback)?;
    sparse_splmm_factorize_analysis(&analysis, lbd, threads, progress_callback)
}

#[inline]
fn sparse_solve_rhs_with_workspace(
    factor: &SparseJxgrmCholesky,
    rhs_col_major: &[f64],
    n_rhs: usize,
    workspace: &mut SparseJxgrmSolveWorkspace,
) -> Result<Vec<f64>, String> {
    let mut out = rhs_col_major.to_vec();
    factor.solve_in_place_with_workspace(&mut out, n_rhs, workspace)?;
    Ok(out)
}

#[inline]
fn row_major_snp_block_f32_to_col_major_f64(
    block: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(block.len(), rows * cols);
    debug_assert_eq!(out.len(), rows * cols);
    let use_parallel = pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && rows.saturating_mul(cols) >= 16_384usize;
    if use_parallel {
        let mut run = || {
            out.par_chunks_mut(cols).enumerate().for_each(|(snp, dst)| {
                let src = &block[snp * cols..(snp + 1) * cols];
                for sample in 0..cols {
                    dst[sample] = src[sample] as f64;
                }
            });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
        return;
    }
    // `block` is laid out as rows SNPs × cols samples, row-major:
    //   block[snp * cols + sample]
    // The sparse solver expects a column-major RHS matrix with cols samples as
    // matrix rows and rows SNPs as RHS columns. In column-major storage, each
    // RHS column is contiguous with length `cols`, so the required layout is:
    //   out[snp * cols + sample]
    // Therefore this conversion is a widening copy, not a mathematical transpose.
    for snp in 0..rows {
        let src = &block[snp * cols..(snp + 1) * cols];
        let dst = &mut out[snp * cols..(snp + 1) * cols];
        for sample in 0..cols {
            dst[sample] = src[sample] as f64;
        }
    }
}

#[inline]
fn pairwise_block_dot_f32_f64(
    lhs_block: &[f32],
    rhs_block: &[f64],
    rows: usize,
    cols: usize,
    out: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(lhs_block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(rhs_block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(out.len(), rows);

    #[inline]
    fn dot_row(lhs: &[f32], rhs: &[f64]) -> f64 {
        let mut i = 0usize;
        let mut acc0 = 0.0_f64;
        let mut acc1 = 0.0_f64;
        let mut acc2 = 0.0_f64;
        let mut acc3 = 0.0_f64;
        while i + 4 <= lhs.len() {
            acc0 += (lhs[i] as f64) * rhs[i];
            acc1 += (lhs[i + 1] as f64) * rhs[i + 1];
            acc2 += (lhs[i + 2] as f64) * rhs[i + 2];
            acc3 += (lhs[i + 3] as f64) * rhs[i + 3];
            i += 4;
        }
        let mut dot = (acc0 + acc1) + (acc2 + acc3);
        while i < lhs.len() {
            dot += (lhs[i] as f64) * rhs[i];
            i += 1;
        }
        dot
    }

    let use_parallel = pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && rows.saturating_mul(cols) >= 16_384usize;
    if use_parallel {
        let mut run = || {
            out.par_iter_mut().enumerate().for_each(|(row_idx, dst)| {
                let lhs = &lhs_block[row_idx * cols..(row_idx + 1) * cols];
                let rhs = &rhs_block[row_idx * cols..(row_idx + 1) * cols];
                *dst = dot_row(lhs, rhs);
            });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
        return;
    }
    for row_idx in 0..rows {
        let lhs = &lhs_block[row_idx * cols..(row_idx + 1) * cols];
        let rhs = &rhs_block[row_idx * cols..(row_idx + 1) * cols];
        out[row_idx] = dot_row(lhs, rhs);
    }
}

#[inline]
fn fused_block_sv_xtz_scalar_p1(
    g_block: &[f32],
    z_block: &[f64],
    x0: &[f64],
    rows: usize,
    cols: usize,
    sv_out: &mut [f64],
    xtz_out: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    debug_assert_eq!(g_block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(z_block.len(), rows.saturating_mul(cols));
    debug_assert_eq!(x0.len(), cols);
    debug_assert_eq!(sv_out.len(), rows);
    debug_assert_eq!(xtz_out.len(), rows);

    #[inline]
    fn fused_row(g: &[f32], z: &[f64], x0: &[f64]) -> (f64, f64) {
        let mut i = 0usize;
        let mut sv0 = 0.0_f64;
        let mut sv1 = 0.0_f64;
        let mut sv2 = 0.0_f64;
        let mut sv3 = 0.0_f64;
        let mut xtz0 = 0.0_f64;
        let mut xtz1 = 0.0_f64;
        let mut xtz2 = 0.0_f64;
        let mut xtz3 = 0.0_f64;
        while i + 4 <= g.len() {
            let z0 = z[i];
            let z1 = z[i + 1];
            let z2 = z[i + 2];
            let z3 = z[i + 3];
            sv0 += (g[i] as f64) * z0;
            sv1 += (g[i + 1] as f64) * z1;
            sv2 += (g[i + 2] as f64) * z2;
            sv3 += (g[i + 3] as f64) * z3;
            xtz0 += x0[i] * z0;
            xtz1 += x0[i + 1] * z1;
            xtz2 += x0[i + 2] * z2;
            xtz3 += x0[i + 3] * z3;
            i += 4;
        }
        let mut sv = (sv0 + sv1) + (sv2 + sv3);
        let mut xtz = (xtz0 + xtz1) + (xtz2 + xtz3);
        while i < g.len() {
            let z_i = z[i];
            sv += (g[i] as f64) * z_i;
            xtz += x0[i] * z_i;
            i += 1;
        }
        (sv, xtz)
    }

    let use_parallel = pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && rows.saturating_mul(cols) >= 16_384usize;
    if use_parallel {
        let mut run = || {
            sv_out
                .par_iter_mut()
                .zip(xtz_out.par_iter_mut())
                .enumerate()
                .for_each(|(row_idx, (sv_dst, xtz_dst))| {
                    let g = &g_block[row_idx * cols..(row_idx + 1) * cols];
                    let z = &z_block[row_idx * cols..(row_idx + 1) * cols];
                    let (sv, xtz) = fused_row(g, z, x0);
                    *sv_dst = sv;
                    *xtz_dst = xtz;
                });
        };
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
        return;
    }

    for row_idx in 0..rows {
        let g = &g_block[row_idx * cols..(row_idx + 1) * cols];
        let z = &z_block[row_idx * cols..(row_idx + 1) * cols];
        let (sv, xtz) = fused_row(g, z, x0);
        sv_out[row_idx] = sv;
        xtz_out[row_idx] = xtz;
    }
}

#[inline]
fn adaptive_exact_block_rows(requested: usize, n: usize) -> usize {
    let target_mb =
        parse_positive_env_f64(&["JX_BED_BLOCK_TARGET_MB", "JANUSX_BED_BLOCK_TARGET_MB"])
            .unwrap_or(1024.0);
    adaptive_exact_block_rows_for_target(requested, n, target_mb)
}

#[inline]
fn adaptive_exact_block_rows_for_target(requested: usize, n: usize, target_mb: f64) -> usize {
    block_rows_from_memory_target_mb(
        target_mb,
        splmm_exact_scan_bytes_per_row(n),
        requested.max(1),
        1,
        1,
        0,
    )
}

fn splmm_exact_scan_bytes_per_row(n: usize) -> usize {
    // Genotypes (4n), solved RHS (8n), tiled permutation/solve scratch
    // (at most 16n), fixed-effect products (p <= n), and row metadata.
    // Include alignment slack; this is a working-set estimate, not an RSS cap.
    n.max(1).saturating_mul(40).saturating_add(512)
}

#[derive(Debug)]
struct SplmmFusedBlockPlan {
    read_rows: usize,
    compute_rows: usize,
    write_rows: usize,
    estimated_bytes: usize,
    prefetch_buffers: usize,
}

fn splmm_fused_block_plan(
    memory_mb: Option<f64>,
    requested_rows: usize,
    n_snps: usize,
    n_samples_full: usize,
    n_selected: usize,
    threads: usize,
    exact: bool,
) -> Result<SplmmFusedBlockPlan, String> {
    let bytes_per_snp = n_samples_full.div_ceil(4);
    let reserve_bytes = n_samples_full
        .saturating_add(n_selected)
        .saturating_mul(4)
        .saturating_mul(threads.max(1))
        .saturating_add(8 * 1024 * 1024);
    let compute_bytes_per_row = if exact {
        splmm_exact_scan_bytes_per_row(n_selected).saturating_add(32)
    } else {
        // QC indices/statistics, packed row references, and three result values.
        // Per-thread genotype/decode scratch is covered by reserve_bytes.
        128
    };
    let (read_rows, compute_rows, write_rows, estimated_bytes) = if let Some(target_mb) = memory_mb
    {
        if !(target_mb.is_finite() && target_mb > 0.0) {
            return Err("SparseLMM scan memory_mb must be finite and > 0".to_string());
        }
        const READ_BUFFER_TOTAL_TARGET_BYTES: usize = 64 * 1024 * 1024;
        const WRITER_QUEUE_TARGET_BYTES: usize = 24 * 1024 * 1024;
        const EXACT_READ_BUFFER_TOTAL_TARGET_BYTES: usize = 4 * 1024 * 1024;
        const EXACT_WRITER_QUEUE_TARGET_BYTES: usize = 4 * 1024 * 1024;
        const WRITER_BYTES_PER_ROW_IN_FLIGHT: usize = 3 * 160;
        const APPROX_MAX_COMPUTE_ROWS: usize = 65_536;
        const EXACT_MAX_COMPUTE_ROWS: usize = 8_192;

        let budget_bytes = (target_mb * 1024.0 * 1024.0).min(usize::MAX as f64).floor() as usize;
        let working_bytes = budget_bytes.saturating_sub(reserve_bytes);
        let (read_target_bytes, writer_target_bytes) = if exact {
            (
                EXACT_READ_BUFFER_TOTAL_TARGET_BYTES,
                EXACT_WRITER_QUEUE_TARGET_BYTES,
            )
        } else {
            (READ_BUFFER_TOTAL_TARGET_BYTES, WRITER_QUEUE_TARGET_BYTES)
        };
        // Reserve at most a quarter of the available budget for both packed
        // BED buffers. Exact scans use a smaller cap because sparse solves
        // benefit more from compute workspace than from larger I/O blocks.
        let read_bytes = (working_bytes / 4).min(read_target_bytes);
        let mut read_rows = (read_bytes / 2 / bytes_per_snp.max(1))
            .max(1)
            .min(n_snps.max(1));
        let mut prefetch_buffers = if read_rows < n_snps { 2 } else { 1 };
        let mut read_working_bytes = read_rows
            .saturating_mul(bytes_per_snp)
            .saturating_mul(prefetch_buffers);

        // A writer batch accounts for its payload, formatted strings, and a
        // second queued/in-progress payload. Keep the queue bounded by bytes.
        let writer_bytes = (working_bytes / 4).min(writer_target_bytes);
        let max_write_rows = if exact { 16_384 } else { APPROX_MAX_COMPUTE_ROWS };
        let write_rows = (writer_bytes / WRITER_BYTES_PER_ROW_IN_FLIGHT)
            .max(1)
            .min(max_write_rows)
            .min(n_snps.max(1));
        let writer_working_bytes = write_rows.saturating_mul(WRITER_BYTES_PER_ROW_IN_FLIGHT);
        let max_compute_rows = if exact {
            EXACT_MAX_COMPUTE_ROWS
        } else {
            APPROX_MAX_COMPUTE_ROWS
        };
        let compute_budget = working_bytes
            .saturating_sub(read_working_bytes)
            .saturating_sub(writer_working_bytes);
        let mut compute_rows = (compute_budget / compute_bytes_per_row)
            .max(1)
            .min(max_compute_rows)
            .min(n_snps.max(1));
        if exact && read_rows < compute_rows {
            // A read block smaller than the solve block would silently shrink
            // every effective exact solve batch. Grow it to fit one compute
            // batch, then account for that buffer before finalizing the plan.
            read_rows = compute_rows;
            prefetch_buffers = if read_rows < n_snps { 2 } else { 1 };
            read_working_bytes = read_rows
                .saturating_mul(bytes_per_snp)
                .saturating_mul(prefetch_buffers);
            let compute_budget = working_bytes
                .saturating_sub(read_working_bytes)
                .saturating_sub(writer_working_bytes);
            compute_rows = (compute_budget / compute_bytes_per_row)
                .max(1)
                .min(max_compute_rows)
                .min(n_snps.max(1));
        }
        // Compute chunks are sliced from one decoded read block; they cannot
        // be larger than the rows currently available in that block.
        compute_rows = compute_rows.min(read_rows);
        let estimated_bytes = reserve_bytes
            .saturating_add(read_working_bytes)
            .saturating_add(writer_working_bytes)
            .saturating_add(compute_rows.saturating_mul(compute_bytes_per_row));
        (read_rows, compute_rows, write_rows, estimated_bytes)
    } else {
        let read_rows = requested_rows.max(1).min(n_snps.max(1));
        let compute_rows = if exact {
            adaptive_exact_block_rows(read_rows, n_selected)
        } else {
            read_rows.min(65_536)
        };
        let write_rows = read_rows.min(16_384).max(1);
        let prefetch_buffers = if read_rows < n_snps { 2 } else { 1 };
        let estimated_bytes = reserve_bytes
            .saturating_add(
                read_rows
                    .saturating_mul(bytes_per_snp)
                    .saturating_mul(prefetch_buffers),
            )
            .saturating_add(compute_rows.saturating_mul(compute_bytes_per_row))
            .saturating_add(write_rows.saturating_mul(3 * 160));
        (read_rows, compute_rows, write_rows, estimated_bytes)
    };
    let prefetch_buffers = if read_rows < n_snps { 2 } else { 1 };
    Ok(SplmmFusedBlockPlan {
        read_rows,
        compute_rows,
        write_rows,
        estimated_bytes,
        prefetch_buffers,
    })
}

fn emit_splmm_fused_block_plan(mode: &str, memory_mb: Option<f64>, plan: &SplmmFusedBlockPlan) {
    if splmm_top_level_timing_enabled() || splmm_packed_stage_timing_enabled() {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "SparseLMM BED buffers: mode={mode}, target_mb={memory_mb:?}, read_block_rows={}, compute_block_rows={}, write_block_rows={}, estimated_working_bytes={}, prefetch_buffers={}",
            plan.read_rows,
            plan.compute_rows,
            plan.write_rows,
            plan.estimated_bytes,
            plan.prefetch_buffers,
        ));
    }
}

#[inline]
fn splmm_scan_block_hint_and_progress_step(
    block_rows: usize,
    progress_every: usize,
) -> (usize, usize) {
    let scan_block_hint = block_rows.max(512).max(1);
    let progress_step = if progress_every == 0 {
        scan_block_hint
    } else {
        progress_every.max(1)
    };
    (scan_block_hint, progress_step)
}

#[inline]
fn xt_mat_rhs_block(
    x_design: &[f64],
    _x_design_col_major: Option<&[f64]>,
    z_col_major: &[f64],
    n: usize,
    p: usize,
    rows_here: usize,
    c_block: &mut [f64],
    pool: Option<&Arc<rayon::ThreadPool>>,
) {
    let use_parallel = pool.map(|tp| tp.current_num_threads() > 1).unwrap_or(false)
        && rows_here.saturating_mul(n).saturating_mul(p.max(1)) >= 262_144usize;
    let mut run = || {
        c_block.par_chunks_mut(p).enumerate().for_each(|(j, c_j)| {
            c_j.fill(0.0_f64);
            let z_col = &z_col_major[j * n..(j + 1) * n];
            for i in 0..n {
                let z_ji = z_col[i];
                if z_ji == 0.0 {
                    continue;
                }
                let xi = &x_design[i * p..(i + 1) * p];
                for k in 0..p {
                    c_j[k] += xi[k] * z_ji;
                }
            }
        });
    };
    if use_parallel {
        if let Some(tp) = pool {
            tp.install(run);
        } else {
            run();
        }
        return;
    }

    for j in 0..rows_here {
        let c_j = &mut c_block[j * p..(j + 1) * p];
        c_j.fill(0.0_f64);
        let z_col = &z_col_major[j * n..(j + 1) * n];
        for i in 0..n {
            let z_ji = z_col[i];
            if z_ji == 0.0 {
                continue;
            }
            let xi = &x_design[i * p..(i + 1) * p];
            for k in 0..p {
                c_j[k] += xi[k] * z_ji;
            }
        }
    }
}

#[inline]
fn splmm_wald_from_score_denom(score: f64, denom: f64, sigma2: f64) -> Option<(f64, f64, f64)> {
    if !(score.is_finite()
        && denom.is_finite()
        && denom > SPLMM_ASSOC_DENOM_EPS
        && sigma2.is_finite()
        && sigma2 > 0.0)
    {
        return None;
    }
    let beta = score / denom;
    let var_beta = sigma2 / denom;
    if !(beta.is_finite() && var_beta.is_finite() && var_beta > 0.0) {
        return None;
    }
    let se = var_beta.sqrt();
    let chisq = (score * score) / (sigma2 * denom);
    if !(se.is_finite() && se > 0.0 && chisq.is_finite() && chisq >= 0.0) {
        return None;
    }
    Some((beta, se, chi2_sf_df1(chisq)))
}

/// Tiled sparse solve using JanusX's cached thread pool (when available).
/// `workspaces` are pre-allocated once and reused across blocks.
///
/// We intentionally do not use faer's internal Rayon parallelism here.
/// On SparseLMM exact benchmarks this caused severe regressions
/// (solve time jumping from tens of seconds to several minutes), so the
/// stable default remains outer tiled parallelism only.
#[inline]
fn sparse_solve_rhs_tiled(
    factor: &SparseJxgrmCholesky,
    rhs_col_major: &mut [f64],
    n_rhs: usize,
    _full_workspace: &mut SparseJxgrmSolveWorkspace,
    workspaces: &mut [SparseJxgrmSolveWorkspace],
    pool: Option<&rayon::ThreadPool>,
    _threads: usize,
) -> Result<(), String> {
    factor.solve_in_place_tiled(rhs_col_major, n_rhs, workspaces, pool)
}

// Core block-scan loop for exact g'Pg denominator.
// Works with any GenotypeMatrix backend via UnifiedInput.
//
// The scan uses the null-model sigma2 = y'P0y / df on the same K + lambda I
// scale used to construct P0. This matches the full-P Wald form
//   Var(beta_hat) = sigma2 / (g'P0g)
// and avoids SNP-specific sigma2 shrinkage that would make strong signals
// systematically over-significant.
struct ExactScanBlockWorkspace {
    capacity_rows: usize,
    n: usize,
    p: usize,
    block: Vec<f32>,
    spy_block: Vec<f32>,
    z_col_major: Vec<f64>,
    sv_block: Vec<f64>,
    exact_scalar_p1: Option<f64>,
    c_block: Vec<f64>,
    alpha: Vec<f64>,
    out_block: Vec<f64>,
    tiled_workspaces: Vec<SparseJxgrmSolveWorkspace>,
}

impl ExactScanBlockWorkspace {
    fn new(
        factor: &SparseJxgrmCholesky,
        n: usize,
        p: usize,
        capacity_rows: usize,
        threads: usize,
        xt_w_x_chol: &[f64],
    ) -> Result<Self, String> {
        if n == 0 || p == 0 || capacity_rows == 0 {
            return Err("SparseLMM exact block workspace dimensions must be positive".to_string());
        }
        if xt_w_x_chol.len() != p.saturating_mul(p) {
            return Err(format!(
                "SparseLMM exact block workspace XtWX chol length mismatch: got {}, expected {}",
                xt_w_x_chol.len(),
                p.saturating_mul(p)
            ));
        }
        let exact_scalar_p1 = scalar_spd_inv_from_chol(xt_w_x_chol, p);
        const MIN_TILE_COLS: usize = 32;
        let solve_tiles = if threads > 1 && capacity_rows >= MIN_TILE_COLS {
            threads.min(capacity_rows.div_ceil(MIN_TILE_COLS).max(1))
        } else {
            1
        };
        let tile_cols_capacity = capacity_rows.div_ceil(solve_tiles);
        let tiled_workspaces = (0..solve_tiles)
            .map(|_| factor.make_solve_workspace(tile_cols_capacity.max(1)))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            capacity_rows,
            n,
            p,
            block: vec![0.0_f32; capacity_rows.saturating_mul(n)],
            spy_block: vec![0.0_f32; capacity_rows],
            z_col_major: vec![0.0_f64; capacity_rows.saturating_mul(n)],
            sv_block: vec![0.0_f64; capacity_rows],
            exact_scalar_p1,
            c_block: vec![0.0_f64; capacity_rows.saturating_mul(p)],
            alpha: if exact_scalar_p1.is_some() {
                Vec::new()
            } else {
                vec![0.0_f64; p]
            },
            out_block: vec![0.0_f64; capacity_rows.saturating_mul(3)],
            tiled_workspaces,
        })
    }

    fn scan_decoded_block(
        &mut self,
        factor: &SparseJxgrmCholesky,
        x_design: &[f64],
        x_design_col_major: &[f64],
        score_f32: &[f32],
        sigma2: f64,
        xt_w_x_chol: &[f64],
        rows_here: usize,
        solve_workspace: &mut SparseJxgrmSolveWorkspace,
        pool: Option<&Arc<rayon::ThreadPool>>,
        threads: usize,
        timing: &mut SplmmPackedScanTiming,
        stage_timing: bool,
    ) -> Result<(), String> {
        if rows_here == 0 || rows_here > self.capacity_rows {
            return Err(format!(
                "SparseLMM exact block rows out of range: rows={rows_here}, capacity={}",
                self.capacity_rows
            ));
        }
        if x_design.len() != self.n.saturating_mul(self.p)
            || x_design_col_major.len() != self.n.saturating_mul(self.p)
            || score_f32.len() != self.n
        {
            return Err(
                "SparseLMM exact block model dimensions do not match workspace".to_string(),
            );
        }
        let n = self.n;
        let p = self.p;
        let block_slice = &self.block[..rows_here * n];
        let spy_slice = &mut self.spy_block[..rows_here];
        let sv_slice = &mut self.sv_block[..rows_here];

        let t0 = stage_timing.then(Instant::now);
        row_major_block_mul_mat_f32(block_slice, rows_here, n, score_f32, 1, spy_slice, pool);
        if let Some(t0) = t0 {
            timing.gpy_secs += t0.elapsed().as_secs_f64();
        }

        let z_slice = &mut self.z_col_major[..rows_here * n];
        let t0 = stage_timing.then(Instant::now);
        row_major_snp_block_f32_to_col_major_f64(block_slice, rows_here, n, z_slice, pool);
        if let Some(t0) = t0 {
            timing.repack_secs += t0.elapsed().as_secs_f64();
        }

        let t0 = stage_timing.then(Instant::now);
        sparse_solve_rhs_tiled(
            factor,
            z_slice,
            rows_here,
            solve_workspace,
            &mut self.tiled_workspaces,
            pool.map(Arc::as_ref),
            threads.max(1),
        )?;
        if let Some(t0) = t0 {
            timing.solve_secs += t0.elapsed().as_secs_f64();
        }

        let c_slice = &mut self.c_block[..rows_here * p];
        let t0 = stage_timing.then(Instant::now);
        if self.exact_scalar_p1.is_some() {
            fused_block_sv_xtz_scalar_p1(
                block_slice,
                z_slice,
                &x_design[..n],
                rows_here,
                n,
                sv_slice,
                &mut c_slice[..rows_here],
                pool,
            );
        } else {
            xt_mat_rhs_block(
                x_design,
                Some(x_design_col_major),
                z_slice,
                n,
                p,
                rows_here,
                c_slice,
                pool,
            );
        }
        if let Some(t0) = t0 {
            timing.xtz_secs += t0.elapsed().as_secs_f64();
        }

        if self.exact_scalar_p1.is_none() {
            let t0 = stage_timing.then(Instant::now);
            pairwise_block_dot_f32_f64(block_slice, z_slice, rows_here, n, sv_slice, pool);
            if let Some(t0) = t0 {
                timing.denom_secs += t0.elapsed().as_secs_f64();
            }
        }

        let out_slice = &mut self.out_block[..rows_here * 3];
        let t0 = stage_timing.then(Instant::now);
        if let Some(xtden00_inv) = self.exact_scalar_p1 {
            for local_idx in 0..rows_here {
                let schur = (sv_slice[local_idx]
                    - c_slice[local_idx] * c_slice[local_idx] * xtden00_inv)
                    .max(0.0);
                let score = spy_slice[local_idx] as f64;
                let out_row = &mut out_slice[local_idx * 3..(local_idx + 1) * 3];
                if let Some((beta, se, pwald)) = splmm_wald_from_score_denom(score, schur, sigma2) {
                    out_row.copy_from_slice(&[beta, se, pwald]);
                } else {
                    out_row.copy_from_slice(&[f64::NAN, f64::NAN, 1.0]);
                }
            }
        } else {
            for local_idx in 0..rows_here {
                let c_j = &c_slice[local_idx * p..(local_idx + 1) * p];
                cholesky_solve_into(xt_w_x_chol, p, c_j, &mut self.alpha);
                let x_quad = c_j
                    .iter()
                    .zip(self.alpha.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                let schur = (sv_slice[local_idx] - x_quad).max(0.0);
                let score = spy_slice[local_idx] as f64;
                let out_row = &mut out_slice[local_idx * 3..(local_idx + 1) * 3];
                if let Some((beta, se, pwald)) = splmm_wald_from_score_denom(score, schur, sigma2) {
                    out_row.copy_from_slice(&[beta, se, pwald]);
                } else {
                    out_row.copy_from_slice(&[f64::NAN, f64::NAN, 1.0]);
                }
            }
        }
        if let Some(t0) = t0 {
            timing.denom_secs += t0.elapsed().as_secs_f64();
        }
        Ok(())
    }
}

fn exact_scan_blocks_core<G: GenotypeMatrix>(
    factor: &SparseJxgrmCholesky,
    input: &mut UnifiedInput<G>,
    x_design: &[f64],
    x_design_col_major: &[f64],
    score_vec: &[f64],
    ypy: f64,
    df: f64,
    xt_w_x_chol: &[f64],
    scan_sample_idx: &[usize],
    gm: PackedGeneticModel,
    threads: usize,
    block_rows: usize,
    scan_progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    progress_stage: usize,
    progress_done_offset: usize,
    progress_total_override: usize,
    _solve_workspace: &mut SparseJxgrmSolveWorkspace,
    sink: &mut dyn FnMut(usize, usize, &[f64]) -> Result<(), String>,
) -> Result<(), String> {
    let stage_timing = splmm_packed_stage_timing_enabled();
    let total_t0 = stage_timing.then(Instant::now);
    let mut timing = SplmmPackedScanTiming::default();
    if !(ypy.is_finite() && ypy > 0.0) {
        return Err(format!(
            "SparseLMM exact scan requires finite positive yPy on K + lambda I scale, got {ypy}"
        ));
    }
    if !(df.is_finite() && df > 0.0) {
        return Err(format!(
            "SparseLMM exact scan requires finite positive df, got {df}"
        ));
    }
    let sigma2 = ypy / df;
    if !(sigma2.is_finite() && sigma2 > 0.0) {
        return Err(format!(
            "SparseLMM exact scan requires finite positive null sigma2 on K + lambda I scale, got {sigma2}"
        ));
    }
    let n = score_vec.len();
    if n == 0 {
        return Err("SparseLMM exact scan requires non-empty score vector".to_string());
    }
    if x_design.len() % n != 0 {
        return Err(format!(
            "SparseLMM exact scan design length mismatch: len(x_design)={} is not divisible by n={n}",
            x_design.len()
        ));
    }
    let p = x_design.len() / n;
    if p == 0 {
        return Err("SparseLMM exact scan requires at least one design column".to_string());
    }
    if xt_w_x_chol.len() != p * p {
        return Err(format!(
            "SparseLMM exact scan XtWX chol length mismatch: got {}, expected {}",
            xt_w_x_chol.len(),
            p * p
        ));
    }
    if x_design_col_major.len() != p * n {
        return Err(format!(
            "SparseLMM exact scan X_col_major length mismatch: got {}, expected {}",
            x_design_col_major.len(),
            p * n
        ));
    }
    if scan_sample_idx.len() != n {
        return Err(format!(
            "SparseLMM exact scan sample length mismatch: sample_idx={}, expected {n}",
            scan_sample_idx.len()
        ));
    }
    let decode_plan =
        AdditiveDecodePlan::from_sample_indices(input.stats.n_samples_full, scan_sample_idx);
    let sample_identity = decode_plan.sample_identity();
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let m = input.n_markers();
    let progress_total = if progress_total_override == 0 {
        m.max(1)
    } else {
        progress_total_override.max(1)
    };
    let (scan_block_hint, progress_step) =
        splmm_scan_block_hint_and_progress_step(block_rows, progress_every);
    if scan_progress_callback.is_some() {
        emit_progress_callback(
            scan_progress_callback,
            progress_stage,
            progress_done_offset.min(progress_total),
            progress_total,
        )?;
    }
    if !matches!(gm, PackedGeneticModel::Add) {
        return Err("SparseLMM exact denominator mode requires additive model".to_string());
    }

    let scan_block_rows = adaptive_exact_block_rows(
        adaptive_grm_block_rows(scan_block_hint, m, n, 0usize, threads).max(1),
        n,
    );
    let score_f32 = cast_f64_slice_to_f32(score_vec)?;
    let mut workspace =
        ExactScanBlockWorkspace::new(factor, n, p, scan_block_rows, threads, xt_w_x_chol)?;

    let mut row_start = 0usize;
    let mut next_progress_done = progress_done_offset.saturating_add(progress_step);
    while row_start < m {
        let row_end = (row_start + scan_block_rows).min(m);
        let rows_here = row_end - row_start;
        let block_slice = &mut workspace.block[..rows_here * n];

        // Step 1: decode genotype block via UnifiedInput
        let t0 = stage_timing.then(Instant::now);
        input.matrix.decode_additive_block(
            &input.stats,
            row_start,
            block_slice,
            scan_sample_idx,
            sample_identity,
            pool.as_ref(),
        )?;
        if let Some(t0) = t0 {
            timing.decode_secs += t0.elapsed().as_secs_f64();
        }

        workspace.scan_decoded_block(
            factor,
            x_design,
            x_design_col_major,
            score_f32.as_slice(),
            sigma2,
            xt_w_x_chol,
            rows_here,
            _solve_workspace,
            pool.as_ref(),
            threads,
            &mut timing,
            stage_timing,
        )?;
        let t0 = stage_timing.then(Instant::now);
        sink(row_start, rows_here, &workspace.out_block[..rows_here * 3])?;
        if let Some(t0) = t0 {
            timing.sink_secs += t0.elapsed().as_secs_f64();
        }
        let done_abs = progress_done_offset.saturating_add(row_end);
        if scan_progress_callback.is_some() && (row_end == m || done_abs >= next_progress_done) {
            emit_progress_callback(
                scan_progress_callback,
                progress_stage,
                done_abs.min(progress_total),
                progress_total,
            )?;
            while next_progress_done <= done_abs {
                let advanced = next_progress_done.saturating_add(progress_step);
                if advanced == next_progress_done {
                    break;
                }
                next_progress_done = advanced;
            }
        }
        row_start = row_end;
    }
    if let Some(total_t0) = total_t0 {
        emit_splmm_packed_scan_timing(
            "exact",
            &timing,
            total_t0.elapsed().as_secs_f64(),
            m,
            n,
            p,
            threads,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scan_with_py_and_exact_p_sparse(
    factor: &SparseJxgrmCholesky,
    scan_prepared: &SplmmPreparedInput,
    x_design: &[f64],
    x_design_col_major: &[f64],
    py_vec: &[f64],
    ypy: f64,
    df: f64,
    xt_w_x_chol: &[f64],
    scan_sample_idx: &[usize],
    gm: PackedGeneticModel,
    threads: usize,
    block_rows: usize,
    scan_progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    progress_stage: usize,
    progress_done_offset: usize,
    progress_total_override: usize,
    mmap_window_mb: Option<usize>,
    solve_workspace: &mut SparseJxgrmSolveWorkspace,
) -> Result<Vec<f64>, String> {
    let m = scan_prepared.n_rows();
    let mut out = vec![0.0_f64; m * 3];
    let mut memory_sink = |row_start: usize, rows_here: usize, block: &[f64]| {
        out[row_start * 3..][..rows_here * 3].copy_from_slice(block);
        Ok(())
    };
    let mut input = unified_input_from_splmm_prepared(scan_prepared, mmap_window_mb)?;
    exact_scan_blocks_core(
        factor,
        &mut input,
        x_design,
        x_design_col_major,
        py_vec,
        ypy,
        df,
        xt_w_x_chol,
        scan_sample_idx,
        gm,
        threads,
        block_rows,
        scan_progress_callback,
        progress_every,
        progress_stage,
        progress_done_offset,
        progress_total_override,
        solve_workspace,
        &mut memory_sink,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn grammar_scan_blocks_core<G: GenotypeMatrix>(
    input: &mut UnifiedInput<G>,
    x_design: &[f64],
    score_vec: &[f64],
    score_scale: f64,
    xtx_chol: &[f64],
    scan_sample_idx: &[usize],
    gm: PackedGeneticModel,
    denom_scale: f64,
    wald_sigma2: f64,
    threads: usize,
    block_rows: usize,
    scan_progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    progress_stage: usize,
    progress_done_offset: usize,
    progress_total_override: usize,
    sink: &mut dyn FnMut(usize, usize, &[f64]) -> Result<(), String>,
) -> Result<(), String> {
    let stage_timing = splmm_packed_stage_timing_enabled();
    let total_t0 = stage_timing.then(Instant::now);
    let mut timing = SplmmPackedScanTiming::default();
    if !(score_scale.is_finite() && score_scale > 0.0) {
        return Err(format!(
            "SparseLMM scan requires finite positive score scale, got {score_scale}"
        ));
    }
    if !(denom_scale.is_finite() && denom_scale > 0.0) {
        return Err(format!(
            "SparseLMM scan requires finite positive denominator scale, got {denom_scale}"
        ));
    }
    if !(wald_sigma2.is_finite() && wald_sigma2 > 0.0) {
        return Err(format!(
            "SparseLMM scan requires finite positive Wald sigma2, got {wald_sigma2}"
        ));
    }
    let n = score_vec.len();
    if n == 0 {
        return Err("SparseLMM scan requires non-empty score vector".to_string());
    }
    if x_design.len() % n != 0 {
        return Err(format!(
            "SparseLMM scan design length mismatch: len(x_design)={} is not divisible by n={n}",
            x_design.len()
        ));
    }
    let p = x_design.len() / n;
    if p == 0 {
        return Err("SparseLMM scan requires at least one design column".to_string());
    }
    if xtx_chol.len() != p * p {
        return Err(format!(
            "SparseLMM scan XtX chol length mismatch: got {}, expected {}",
            xtx_chol.len(),
            p * p
        ));
    }
    if scan_sample_idx.len() != n {
        return Err(format!(
            "SparseLMM scan sample length mismatch: sample_idx={}, expected {n}",
            scan_sample_idx.len()
        ));
    }
    let score_sum = score_vec.iter().sum::<f64>();

    let decode_plan =
        AdditiveDecodePlan::from_sample_indices(input.stats.n_samples_full, scan_sample_idx);
    let sample_identity = decode_plan.sample_identity();
    let sample_byte_idx = decode_plan.sample_byte_idx();
    let sample_bit_shift = decode_plan.sample_bit_shift();
    let selected_excluded_sample_idx = decode_plan.selected_excluded_sample_indices();

    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let m = input.n_markers();
    let progress_total = if progress_total_override == 0 {
        m.max(1)
    } else {
        progress_total_override.max(1)
    };
    let (scan_block_hint, progress_step) =
        splmm_scan_block_hint_and_progress_step(block_rows, progress_every);
    if scan_progress_callback.is_some() {
        emit_progress_callback(
            scan_progress_callback,
            progress_stage,
            progress_done_offset.min(progress_total),
            progress_total,
        )?;
    }

    let scan_block_rows = adaptive_grm_block_rows(scan_block_hint, m, n, 0usize, threads).max(1);
    let mut next_progress_done = progress_done_offset.saturating_add(progress_step);

    if matches!(gm, PackedGeneticModel::Add) {
        let intercept_only = p == 1 && x_design.iter().all(|&value| value == 1.0_f64);
        let score_f32 = if intercept_only {
            Some(cast_f64_slice_to_f32(score_vec)?)
        } else {
            None
        };
        let rhs_f32 = if intercept_only {
            None
        } else {
            Some(pack_score_design_rhs_f32(score_vec, x_design, p)?)
        };
        let rhs_cols = p + 1;
        let mut block = vec![0.0_f32; scan_block_rows * n];
        let mut row_ss = vec![0.0_f64; scan_block_rows];
        let mut dot_block = vec![0.0_f32; scan_block_rows * rhs_cols];
        let mut out_block = vec![0.0_f64; scan_block_rows * 3];
        let thread_hint = threads.max(1);
        let row_tile = scan_block_rows.div_ceil(thread_hint).clamp(32, 1024);
        let scalar_xtx00_inv = scalar_spd_inv_from_chol(xtx_chol, p);
        let mut row_start = 0usize;
        while row_start < m {
            let row_end = (row_start + scan_block_rows).min(m);
            let rows_here = row_end - row_start;
            let block_slice = &mut block[..rows_here * n];
            let ss_slice = &mut row_ss[..rows_here];
            // Decode via UnifiedInput
            let t0 = stage_timing.then(Instant::now);
            input.matrix.decode_additive_block(
                &input.stats,
                row_start,
                block_slice,
                scan_sample_idx,
                sample_identity,
                pool.as_ref(),
            )?;
            if let Some(t0) = t0 {
                timing.decode_secs += t0.elapsed().as_secs_f64();
            }
            let t0 = stage_timing.then(Instant::now);
            let packed_ss_ok = packed_block_additive_sumsq_from_counts(
                input,
                row_start,
                rows_here,
                scan_sample_idx,
                sample_identity,
                selected_excluded_sample_idx,
                ss_slice,
                pool.as_ref(),
            );
            if !packed_ss_ok {
                row_major_block_sumsq_f64(block_slice, rows_here, n, ss_slice, pool.as_ref());
            }
            if let Some(t0) = t0 {
                timing.row_sumsq_secs += t0.elapsed().as_secs_f64();
            }
            let dot_slice = &mut dot_block[..rows_here * rhs_cols];
            let t0 = stage_timing.then(Instant::now);
            // The intercept-only route avoids packing [Py, 1] and uses
            // independent accumulators for g'Py and g'1. Other designs keep
            // the generic matrix-vector kernel.
            if let Some(score) = score_f32.as_deref() {
                row_major_block_mul_vec_intercept_f32(
                    block_slice,
                    rows_here,
                    n,
                    score,
                    dot_slice,
                    pool.as_ref(),
                );
            } else {
                row_major_block_mul_mat_f32(
                    block_slice,
                    rows_here,
                    n,
                    rhs_f32
                        .as_deref()
                        .expect("non-intercept scan must have packed RHS"),
                    rhs_cols,
                    dot_slice,
                    pool.as_ref(),
                );
            }
            if let Some(t0) = t0 {
                timing.gx_secs += t0.elapsed().as_secs_f64();
            }
            let out_slice = &mut out_block[..rows_here * 3];
            let t0 = stage_timing.then(Instant::now);
            let mut run_assoc = || {
                if let Some(xtx00_inv) = scalar_xtx00_inv {
                    out_slice.par_chunks_mut(row_tile * 3).enumerate().for_each(
                        |(tile_idx, out_tile)| {
                            let tile_row_start = tile_idx * row_tile;
                            for (local_off, out_row) in out_tile.chunks_mut(3).enumerate() {
                                let local_idx = tile_row_start + local_off;
                                let dot_row =
                                    &dot_slice[local_idx * rhs_cols..(local_idx + 1) * rhs_cols];
                                let score = score_scale
                                    * ((dot_row[0] as f64)
                                        - (dot_row[1] as f64 / n as f64) * score_sum);
                                let xts0 = dot_row[1] as f64;
                                let s_m_s =
                                    residualized_sumsq_scalar(xtx00_inv, xts0, ss_slice[local_idx]);
                                if splmm_residual_sumsq_is_effectively_zero(
                                    s_m_s,
                                    ss_slice[local_idx],
                                ) {
                                    out_row[0] = f64::NAN;
                                    out_row[1] = f64::NAN;
                                    out_row[2] = 1.0_f64;
                                    continue;
                                }
                                let denom_scaled = denom_scale * s_m_s;
                                if let Some((beta, se, pwald)) =
                                    splmm_wald_from_score_denom(score, denom_scaled, wald_sigma2)
                                {
                                    out_row[0] = beta;
                                    out_row[1] = se;
                                    out_row[2] = pwald;
                                } else {
                                    out_row[0] = f64::NAN;
                                    out_row[1] = f64::NAN;
                                    out_row[2] = 1.0_f64;
                                }
                            }
                        },
                    );
                } else {
                    out_slice
                        .par_chunks_mut(row_tile * 3)
                        .enumerate()
                        .for_each_init(
                            || (vec![0.0_f64; p], vec![0.0_f64; p]),
                            |(xts, alpha), (tile_idx, out_tile)| {
                                let tile_row_start = tile_idx * row_tile;
                                for (local_off, out_row) in out_tile.chunks_mut(3).enumerate() {
                                    let local_idx = tile_row_start + local_off;
                                    let dot_row = &dot_slice
                                        [local_idx * rhs_cols..(local_idx + 1) * rhs_cols];
                                    for j in 0..p {
                                        xts[j] = dot_row[j + 1] as f64;
                                    }
                                    let s_m_s = residualized_sumsq_from_xtx_chol(
                                        xtx_chol,
                                        p,
                                        xts,
                                        alpha,
                                        ss_slice[local_idx],
                                    );
                                    if splmm_residual_sumsq_is_effectively_zero(
                                        s_m_s,
                                        ss_slice[local_idx],
                                    ) {
                                        out_row[0] = f64::NAN;
                                        out_row[1] = f64::NAN;
                                        out_row[2] = 1.0_f64;
                                        continue;
                                    }
                                    let score = score_scale * (dot_row[0] as f64);
                                    let denom_scaled = denom_scale * s_m_s;
                                    if let Some((beta, se, pwald)) = splmm_wald_from_score_denom(
                                        score,
                                        denom_scaled,
                                        wald_sigma2,
                                    ) {
                                        out_row[0] = beta;
                                        out_row[1] = se;
                                        out_row[2] = pwald;
                                    } else {
                                        out_row[0] = f64::NAN;
                                        out_row[1] = f64::NAN;
                                        out_row[2] = 1.0_f64;
                                    }
                                }
                            },
                        );
                }
            };
            if let Some(tp) = &pool {
                tp.install(run_assoc);
            } else {
                run_assoc();
            }
            if let Some(t0) = t0 {
                timing.assoc_secs += t0.elapsed().as_secs_f64();
            }
            let t0 = stage_timing.then(Instant::now);
            sink(row_start, rows_here, out_slice)?;
            if let Some(t0) = t0 {
                timing.sink_secs += t0.elapsed().as_secs_f64();
            }
            let done_abs = progress_done_offset.saturating_add(row_end);
            if scan_progress_callback.is_some() && (row_end == m || done_abs >= next_progress_done)
            {
                emit_progress_callback(
                    scan_progress_callback,
                    progress_stage,
                    done_abs.min(progress_total),
                    progress_total,
                )?;
                while next_progress_done <= done_abs {
                    let advanced = next_progress_done.saturating_add(progress_step);
                    if advanced == next_progress_done {
                        break;
                    }
                    next_progress_done = advanced;
                }
            }
            row_start = row_end;
        }
    } else {
        let thread_hint = threads.max(1);
        let row_tile = scan_block_rows.div_ceil(thread_hint).clamp(32, 1024);
        let mut out_block = vec![0.0_f64; scan_block_rows * 3];
        let mut row_start = 0usize;
        while row_start < m {
            let row_end = (row_start + scan_block_rows).min(m);
            let rows_here = row_end - row_start;
            let out_slice = &mut out_block[..rows_here * 3];
            input
                .matrix
                .prepare_source_rows(&input.stats, row_start, rows_here)?;
            let mut run_block = || {
                out_slice
                    .par_chunks_mut(row_tile * 3)
                    .enumerate()
                    .for_each_init(
                        || (vec![0.0_f64; n], vec![0.0_f64; p], vec![0.0_f64; p]),
                        |(snp, xts, alpha), (tile_idx, out_tile)| {
                            let tile_row_start = row_start + tile_idx * row_tile;
                            for (local_idx, out_row) in out_tile.chunks_mut(3).enumerate() {
                                let row_idx = tile_row_start + local_idx;
                                let src_idx = input.stats.row_source_indices[row_idx];
                                let row = input.matrix.source_row_bytes(src_idx);
                                decode_packed_row_model_enum_into_f64(
                                    row,
                                    input.stats.row_flip[row_idx],
                                    input.stats.maf[row_idx],
                                    n,
                                    gm,
                                    sample_identity,
                                    sample_byte_idx,
                                    sample_bit_shift,
                                    snp,
                                );
                                xts.fill(0.0);
                                let mut score = 0.0_f64;
                                let mut s_sq = 0.0_f64;
                                for i in 0..n {
                                    let s_i = snp[i];
                                    score += s_i * score_vec[i];
                                    s_sq += s_i * s_i;
                                    let x_row = &x_design[i * p..(i + 1) * p];
                                    for j in 0..p {
                                        xts[j] += x_row[j] * s_i;
                                    }
                                }
                                let s_m_s =
                                    residualized_sumsq_from_xtx_chol(xtx_chol, p, xts, alpha, s_sq);
                                let denom_scaled = denom_scale * s_m_s;
                                let score = score_scale * score;
                                if let Some((beta, se, pwald)) =
                                    splmm_wald_from_score_denom(score, denom_scaled, wald_sigma2)
                                {
                                    out_row[0] = beta;
                                    out_row[1] = se;
                                    out_row[2] = pwald;
                                } else {
                                    out_row[0] = f64::NAN;
                                    out_row[1] = f64::NAN;
                                    out_row[2] = 1.0;
                                }
                            }
                        },
                    );
            };
            if let Some(tp) = &pool {
                tp.install(run_block);
            } else {
                run_block();
            }
            sink(row_start, rows_here, &out_block[..rows_here * 3])?;
            let done_abs = progress_done_offset.saturating_add(row_end);
            if scan_progress_callback.is_some() && (row_end == m || done_abs >= next_progress_done)
            {
                emit_progress_callback(
                    scan_progress_callback,
                    progress_stage,
                    done_abs.min(progress_total),
                    progress_total,
                )?;
                while next_progress_done <= done_abs {
                    let advanced = next_progress_done.saturating_add(progress_step);
                    if advanced == next_progress_done {
                        break;
                    }
                    next_progress_done = advanced;
                }
            }
            row_start = row_end;
        }
    }

    if let Some(total_t0) = total_t0 {
        emit_splmm_packed_scan_timing(
            "approx",
            &timing,
            total_t0.elapsed().as_secs_f64(),
            m,
            n,
            p,
            threads,
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
// GRAMMAR-gamma scan — in-memory sink writes into pre-allocated Vec<f64>.
pub(crate) fn scan_with_py_and_rhat(
    scan_prepared: &SplmmPreparedInput,
    x_design: &[f64],
    py_vec: &[f64],
    xtx_chol: &[f64],
    scan_sample_idx: &[usize],
    gm: PackedGeneticModel,
    r_hat: f64,
    threads: usize,
    block_rows: usize,
    scan_progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    progress_stage: usize,
    progress_done_offset: usize,
    progress_total_override: usize,
    mmap_window_mb: Option<usize>,
) -> Result<Vec<f64>, String> {
    let mut input = unified_input_from_splmm_prepared(scan_prepared, mmap_window_mb)?;
    let m = input.n_markers();
    let mut out = vec![0.0_f64; m * 3];
    let mut memory_sink = |row_start: usize, rows_here: usize, block: &[f64]| {
        out[row_start * 3..][..rows_here * 3].copy_from_slice(block);
        Ok(())
    };
    grammar_scan_blocks_core(
        &mut input,
        x_design,
        py_vec,
        1.0_f64,
        xtx_chol,
        scan_sample_idx,
        gm,
        r_hat,
        1.0_f64,
        threads,
        block_rows,
        scan_progress_callback,
        progress_every,
        progress_stage,
        progress_done_offset,
        progress_total_override,
        &mut memory_sink,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_to_tsv_with_py_and_rhat(
    scan_prepared: &SplmmPreparedInput,
    x_design: &[f64],
    py_vec: &[f64],
    xtx_chol: &[f64],
    scan_sample_idx: &[usize],
    gm: PackedGeneticModel,
    r_hat: f64,
    threads: usize,
    block_rows: usize,
    meta_input: SplmmTsvMetaInput,
    out_tsv: &str,
    scan_progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    progress_stage: usize,
    mmap_window_mb: Option<usize>,
) -> Result<(usize, SplmmTsvTiming), String> {
    let stage_timing = splmm_packed_stage_timing_enabled();
    let mut input = unified_input_from_splmm_prepared(scan_prepared, mmap_window_mb)?;
    let m = input.n_markers();
    run_splmm_async_tsv_writer(
        out_tsv,
        block_rows,
        threads,
        meta_input,
        scan_prepared.row_maf.as_ref(),
        scan_prepared.row_missing.as_ref(),
        gm,
        "approx",
        stage_timing,
        |tsv_sink| {
            grammar_scan_blocks_core(
                &mut input,
                x_design,
                py_vec,
                1.0_f64,
                xtx_chol,
                scan_sample_idx,
                gm,
                r_hat,
                1.0_f64,
                threads,
                block_rows,
                scan_progress_callback,
                progress_every,
                progress_stage,
                0,
                0,
                tsv_sink,
            )?;
            Ok(m)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn scan_to_tsv_with_py_and_exact_p_sparse(
    factor: &SparseJxgrmCholesky,
    scan_prepared: &SplmmPreparedInput,
    x_design: &[f64],
    x_design_col_major: &[f64],
    py_vec: &[f64],
    ypy: f64,
    df: f64,
    xt_w_x_chol: &[f64],
    scan_sample_idx: &[usize],
    gm: PackedGeneticModel,
    threads: usize,
    block_rows: usize,
    meta_input: SplmmTsvMetaInput,
    out_tsv: &str,
    scan_progress_callback: Option<&Py<PyAny>>,
    progress_every: usize,
    progress_stage: usize,
    mmap_window_mb: Option<usize>,
    solve_workspace: &mut SparseJxgrmSolveWorkspace,
) -> Result<(usize, SplmmTsvTiming), String> {
    let stage_timing = splmm_packed_stage_timing_enabled();
    let m = scan_prepared.n_rows();
    let mut input = unified_input_from_splmm_prepared(scan_prepared, mmap_window_mb)?;
    run_splmm_async_tsv_writer(
        out_tsv,
        block_rows,
        threads,
        meta_input,
        scan_prepared.row_maf.as_ref(),
        scan_prepared.row_missing.as_ref(),
        gm,
        "exact",
        stage_timing,
        |tsv_sink| {
            exact_scan_blocks_core(
                factor,
                &mut input,
                x_design,
                x_design_col_major,
                py_vec,
                ypy,
                df,
                xt_w_x_chol,
                scan_sample_idx,
                gm,
                threads,
                block_rows,
                scan_progress_callback,
                progress_every,
                progress_stage,
                0,
                0,
                solve_workspace,
                tsv_sink,
            )?;
            Ok(m)
        },
    )
}

struct SplmmPreparedScanState {
    factor: SparseJxgrmCholesky,
    solve_workspace: SparseJxgrmSolveWorkspace,
    x_design_col_major: Vec<f64>,
    null_model: PcgSplmmNullModel,
    null_info: PcgSplmmNullModelInfo,
    prepare_timing: SplmmPrepareTiming,
}

struct SplmmBuiltNullState {
    x_design_col_major: Vec<f64>,
    x_vinv_col: Vec<f64>,
    #[cfg(test)]
    py: Vec<f64>,
    #[cfg(test)]
    beta_hat: Vec<f64>,
    null_model: PcgSplmmNullModel,
    null_info: PcgSplmmNullModelInfo,
    timing: SplmmNullStateTiming,
}

fn build_sparse_splmm_null_state(
    factor: &SparseJxgrmCholesky,
    x_design: &[f64],
    y_vec: &[f64],
    solve_workspace: &mut SparseJxgrmSolveWorkspace,
    stage1_cb: Option<&Py<PyAny>>,
) -> Result<SplmmBuiltNullState, String> {
    let total_t0 = Instant::now();
    let mut timing = SplmmNullStateTiming::default();
    let n = y_vec.len();
    if n == 0 {
        return Err("SparseLMM null-state build requires non-empty y".to_string());
    }
    if x_design.len() % n != 0 {
        return Err(format!(
            "SparseLMM null-state design length mismatch: len(x_design)={} is not divisible by n={n}",
            x_design.len()
        ));
    }
    let p = x_design.len() / n;
    if p == 0 {
        return Err("SparseLMM null-state build requires at least one design column".to_string());
    }
    if n <= p {
        return Err(format!(
            "SparseLMM null-state build requires n > p, got n={n}, p={p}"
        ));
    }
    let df = (n - p) as f64;

    if stage1_cb.is_some() {
        emit_progress_callback(stage1_cb, 6, 0, 1)?;
    }
    let solve_y_t0 = Instant::now();
    let y_vinv_col = sparse_solve_rhs_with_workspace(factor, y_vec, 1, solve_workspace)?;
    timing.solve_y_secs = solve_y_t0.elapsed().as_secs_f64();
    if stage1_cb.is_some() {
        emit_progress_callback(stage1_cb, 6, 1, 1)?;
    }

    let x_design_col_major = row_major_to_col_major_f64(&x_design, n, p)?;
    if stage1_cb.is_some() {
        emit_progress_callback(stage1_cb, 7, 0, p.max(1))?;
    }
    let solve_x_t0 = Instant::now();
    let x_vinv_col =
        sparse_solve_rhs_with_workspace(factor, &x_design_col_major, p, solve_workspace)?;
    timing.solve_x_secs = solve_x_t0.elapsed().as_secs_f64();
    if stage1_cb.is_some() {
        emit_progress_callback(stage1_cb, 7, p.max(1), p.max(1))?;
    }

    let mut xt_v_inv_y = vec![0.0_f64; p];
    let xt_v_inv_y_t0 = Instant::now();
    xt_vec_row_major(&x_design, n, p, &y_vinv_col, &mut xt_v_inv_y);
    timing.xt_v_inv_y_secs = xt_v_inv_y_t0.elapsed().as_secs_f64();

    let mut xt_v_inv_x = vec![0.0_f64; p * p];
    let xt_v_inv_x_t0 = Instant::now();
    unsafe {
        cblas_dgemm_dispatch(
            CBLAS_COL_MAJOR,
            CBLAS_TRANS,
            CBLAS_NO_TRANS,
            p as CblasInt,
            p as CblasInt,
            n as CblasInt,
            1.0_f64,
            x_design_col_major.as_ptr(),
            n as CblasInt,
            x_vinv_col.as_ptr(),
            n as CblasInt,
            0.0_f64,
            xt_v_inv_x.as_mut_ptr(),
            p as CblasInt,
        );
    }
    timing.xt_v_inv_x_secs = xt_v_inv_x_t0.elapsed().as_secs_f64();
    let chol_t0 = Instant::now();
    let xt_v_inv_x_chol = spd_cholesky_with_jitter(&xt_v_inv_x, p, "SparseLMM XtVinvX")?;
    timing.chol_secs = chol_t0.elapsed().as_secs_f64();
    drop(xt_v_inv_x);

    let mut beta_hat = vec![0.0_f64; p];
    let beta_py_t0 = Instant::now();
    cholesky_solve_into(&xt_v_inv_x_chol, p, &xt_v_inv_y, &mut beta_hat);
    drop(xt_v_inv_y);

    let mut py = y_vinv_col;
    for (cov_idx, beta) in beta_hat.iter().copied().enumerate() {
        if beta == 0.0_f64 {
            continue;
        }
        let vinvx_col = &x_vinv_col[cov_idx * n..(cov_idx + 1) * n];
        for i in 0..n {
            py[i] -= vinvx_col[i] * beta;
        }
    }
    timing.beta_py_secs = beta_py_t0.elapsed().as_secs_f64();

    let scale_t0 = Instant::now();
    let ypy = y_vec
        .iter()
        .zip(py.iter())
        .map(|(y, py_i)| y * py_i)
        .sum::<f64>()
        .max(0.0_f64);
    if !(ypy.is_finite() && ypy > 0.0_f64) {
        return Err(format!(
            "SparseLMM null-state build produced invalid yPy on K + lambda I scale: {ypy}"
        ));
    }
    let sigma2 = ypy / df;
    if !(sigma2.is_finite() && sigma2 > 0.0_f64) {
        return Err(format!(
            "SparseLMM null-state build produced invalid sigma2 on K + lambda I scale: {sigma2}"
        ));
    }
    timing.scale_secs = scale_t0.elapsed().as_secs_f64();
    timing.total_secs = total_t0.elapsed().as_secs_f64();

    let null_model = PcgSplmmNullModel {
        df,
        ypy,
        #[cfg(test)]
        sigma2,
        py: py.clone(),
        xt_w_x_chol: xt_v_inv_x_chol,
    };
    let null_info = PcgSplmmNullModelInfo {
        v_inv_y: crate::pcg::PcgSolveInfo {
            converged: true,
            iters: 1,
            rel_res: 0.0,
        },
        v_inv_x: crate::pcg::PcgMatrixSolveInfo {
            n_rows: n,
            n_cols: p,
            converged_all: true,
            max_iters: 1,
            max_rel_res: 0.0,
            column_info: vec![
                crate::pcg::PcgSolveInfo {
                    converged: true,
                    iters: 1,
                    rel_res: 0.0,
                };
                p
            ],
        },
    };
    Ok(SplmmBuiltNullState {
        x_design_col_major,
        x_vinv_col,
        #[cfg(test)]
        py,
        #[cfg(test)]
        beta_hat,
        null_model,
        null_info,
        timing,
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_splmm_scan_state(
    factor: SparseJxgrmCholesky,
    _scan_prepared: &SplmmPreparedInput,
    x_design: &[f64],
    y_vec: &[f64],
    _threads: usize,
    _block_rows: usize,
    stage1_cb: Option<&Py<PyAny>>,
    scan_mode: SplmmScanMode,
) -> Result<SplmmPreparedScanState, String> {
    let total_t0 = Instant::now();
    let mut prepare_timing = SplmmPrepareTiming::default();
    if scan_mode != SplmmScanMode::Exact {
        return Err(format!(
            "SparseLMM internal error: prepare_splmm_scan_state only supports exact mode, got {}",
            scan_mode.as_str()
        ));
    }
    let n = y_vec.len();
    let p = x_design.len() / n;
    let workspace_t0 = Instant::now();
    let mut solve_workspace = factor.make_solve_workspace(p.max(1))?;
    prepare_timing.workspace_secs = workspace_t0.elapsed().as_secs_f64();
    let null_state =
        build_sparse_splmm_null_state(&factor, x_design, y_vec, &mut solve_workspace, stage1_cb)?;
    prepare_timing.null_state_secs = null_state.timing.total_secs;
    let x_design_col_major = null_state.x_design_col_major;
    let null_model = null_state.null_model;
    let null_info = null_state.null_info;
    prepare_timing.null_state = null_state.timing;
    prepare_timing.total_secs = total_t0.elapsed().as_secs_f64();
    Ok(SplmmPreparedScanState {
        factor,
        solve_workspace,
        x_design_col_major,
        null_model,
        null_info,
        prepare_timing,
    })
}

#[allow(clippy::too_many_arguments)]
fn estimate_rhat_and_scan_sparse(
    factor: SparseJxgrmCholesky,
    scan_prepared: SplmmPreparedInput,
    x_design: Vec<f64>,
    y_vec: Vec<f64>,
    scan_sample_idx: Vec<usize>,
    gm: PackedGeneticModel,
    _lbd: f64,
    threads: usize,
    block_rows: usize,
    _rhat_markers: usize,
    _rhat_seed: u64,
    stage1_progress_callback: Option<Py<PyAny>>,
    scan_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    scan_mode: SplmmScanMode,
    mmap_window_mb: Option<usize>,
) -> Result<SplmmScanResult, String> {
    if scan_mode != SplmmScanMode::Exact {
        return Err(format!(
            "SparseLMM internal error: estimate_rhat_and_scan_sparse only supports exact mode, got {}",
            scan_mode.as_str()
        ));
    }
    let stage1_cb = stage1_progress_callback.as_ref();
    let factor_nnz = factor.factor_nnz();
    let mut state = prepare_splmm_scan_state(
        factor,
        &scan_prepared,
        &x_design,
        &y_vec,
        threads,
        block_rows,
        stage1_cb,
        scan_mode,
    )?;
    if splmm_prepare_stage_timing_enabled() {
        emit_splmm_prepare_timing(
            scan_mode.as_str(),
            &state.prepare_timing,
            scan_prepared.n_rows(),
            y_vec.len(),
            x_design.len() / y_vec.len(),
        );
    }
    let out = scan_with_py_and_exact_p_sparse(
        &state.factor,
        &scan_prepared,
        &x_design,
        &state.x_design_col_major,
        &state.null_model.py,
        state.null_model.ypy,
        state.null_model.df,
        &state.null_model.xt_w_x_chol,
        &scan_sample_idx,
        gm,
        threads,
        block_rows,
        scan_progress_callback.as_ref(),
        progress_every,
        9,
        0,
        0,
        mmap_window_mb,
        &mut state.solve_workspace,
    )?;
    Ok((
        f64::NAN,
        out,
        state.null_info,
        trivial_pcg_rhat_info(y_vec.len(), 0, 0),
        factor_nnz,
    ))
}

fn estimate_rhat_and_scan(
    operator_prepared: SplmmPreparedInput,
    scan_prepared: SplmmPreparedInput,
    x_design: Vec<f64>,
    y_vec: Vec<f64>,
    operator_sample_idx: Vec<usize>,
    scan_sample_idx: Vec<usize>,
    sparse_factor_sample_idx: Option<Vec<usize>>,
    gm: PackedGeneticModel,
    lbd: f64,
    block_rows: usize,
    threads: usize,
    rhat_markers: usize,
    rhat_seed: u64,
    stage1_progress_callback: Option<Py<PyAny>>,
    scan_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    sparse_jxgrm_path: Option<String>,
    scan_mode: SplmmScanMode,
    approx_fit_tol: f64,
    approx_fit_max_iter: usize,
    mmap_window_mb: Option<usize>,
    snps_only: bool,
    bimranges: Vec<SplmmRawBimRange>,
) -> Result<SplmmScanResult, String> {
    let stage1_cb = stage1_progress_callback.as_ref();
    let prefix = operator_prepared
        .bed_prefix
        .as_deref()
        .ok_or_else(|| "SparseLMM requires operator input with a PLINK BED prefix.".to_string())?;
    let sparse_factor_sample_idx_ref = sparse_factor_sample_idx
        .as_deref()
        .unwrap_or(operator_sample_idx.as_slice());
    let sparse_expected_n = if sparse_jxgrm_path.is_some() {
        sparse_factor_sample_idx_ref.len()
    } else {
        operator_prepared.n_samples_full
    };
    let factor = sparse_splmm_load_factor(
        prefix,
        sparse_jxgrm_path.as_deref(),
        sparse_expected_n,
        sparse_factor_sample_idx_ref,
        lbd,
        threads,
        stage1_cb,
    )?;
    if scan_mode == SplmmScanMode::Approx {
        return estimate_residualized_approx_scan_sparse(
            factor,
            scan_prepared,
            x_design,
            y_vec,
            scan_sample_idx,
            gm,
            lbd,
            threads,
            block_rows,
            rhat_markers,
            rhat_seed,
            stage1_progress_callback,
            scan_progress_callback,
            progress_every,
            approx_fit_tol,
            approx_fit_max_iter,
            mmap_window_mb,
            snps_only,
            bimranges,
        );
    }
    estimate_rhat_and_scan_sparse(
        factor,
        scan_prepared,
        x_design,
        y_vec,
        scan_sample_idx,
        gm,
        lbd,
        threads,
        block_rows,
        rhat_markers,
        rhat_seed,
        stage1_progress_callback,
        scan_progress_callback,
        progress_every,
        scan_mode,
        mmap_window_mb,
    )
}

#[allow(clippy::too_many_arguments)]
fn estimate_rhat_and_scan_to_tsv(
    operator_prepared: SplmmPreparedInput,
    scan_prepared: SplmmPreparedInput,
    x_design: Vec<f64>,
    y_vec: Vec<f64>,
    operator_sample_idx: Vec<usize>,
    scan_sample_idx: Vec<usize>,
    sparse_factor_sample_idx: Option<Vec<usize>>,
    gm: PackedGeneticModel,
    lbd: f64,
    threads: usize,
    block_rows: usize,
    rhat_markers: usize,
    rhat_seed: u64,
    meta_input: SplmmTsvMetaInput,
    out_tsv: String,
    stage1_progress_callback: Option<Py<PyAny>>,
    scan_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    sparse_jxgrm_path: Option<String>,
    scan_mode: SplmmScanMode,
    approx_fit_tol: f64,
    approx_fit_max_iter: usize,
    mmap_window_mb: Option<usize>,
    snps_only: bool,
    bimranges: Vec<SplmmRawBimRange>,
) -> Result<SplmmScanToTsvResult, String> {
    let stage1_cb = stage1_progress_callback.as_ref();
    let prefix = operator_prepared
        .bed_prefix
        .as_deref()
        .ok_or_else(|| "SparseLMM requires operator input with a PLINK BED prefix.".to_string())?;
    let sparse_factor_sample_idx_ref = sparse_factor_sample_idx
        .as_deref()
        .unwrap_or(operator_sample_idx.as_slice());
    let sparse_expected_n = if sparse_jxgrm_path.is_some() {
        sparse_factor_sample_idx_ref.len()
    } else {
        operator_prepared.n_samples_full
    };
    let factor_load_t0 = Instant::now();
    let factor = sparse_splmm_load_factor(
        prefix,
        sparse_jxgrm_path.as_deref(),
        sparse_expected_n,
        sparse_factor_sample_idx_ref,
        lbd,
        threads,
        stage1_cb,
    )?;
    let factor_load_secs = factor_load_t0.elapsed().as_secs_f64();
    if scan_mode == SplmmScanMode::Approx {
        return estimate_residualized_approx_scan_to_tsv_sparse(
            factor,
            scan_prepared,
            x_design,
            y_vec,
            scan_sample_idx,
            gm,
            lbd,
            threads,
            block_rows,
            rhat_markers,
            rhat_seed,
            meta_input,
            out_tsv,
            stage1_progress_callback,
            scan_progress_callback,
            progress_every,
            approx_fit_tol,
            approx_fit_max_iter,
            factor_load_secs,
            mmap_window_mb,
            snps_only,
            bimranges,
        );
    }
    if scan_mode != SplmmScanMode::Exact {
        return Err(format!(
            "SparseLMM internal error: estimate_rhat_and_scan_to_tsv only supports exact mode here, got {}",
            scan_mode.as_str()
        ));
    }
    let prepare_t0 = Instant::now();
    let mut state = prepare_splmm_scan_state(
        factor,
        &scan_prepared,
        &x_design,
        &y_vec,
        threads,
        block_rows,
        stage1_cb,
        scan_mode,
    )?;
    let scan_prepare_secs = prepare_t0.elapsed().as_secs_f64();
    if splmm_prepare_stage_timing_enabled() {
        emit_splmm_prepare_timing(
            scan_mode.as_str(),
            &state.prepare_timing,
            scan_prepared.n_rows(),
            y_vec.len(),
            x_design.len() / y_vec.len(),
        );
    }
    let total_rows = scan_prepared.n_rows();
    let (written_rows, tsv_timing) = scan_to_tsv_with_py_and_exact_p_sparse(
        &state.factor,
        &scan_prepared,
        &x_design,
        &state.x_design_col_major,
        &state.null_model.py,
        state.null_model.ypy,
        state.null_model.df,
        &state.null_model.xt_w_x_chol,
        &scan_sample_idx,
        gm,
        threads,
        block_rows,
        meta_input,
        &out_tsv,
        scan_progress_callback.as_ref(),
        progress_every,
        9,
        mmap_window_mb,
        &mut state.solve_workspace,
    )?;
    let scan_exec_secs = tsv_timing.scan_compute_secs();
    if splmm_top_level_timing_enabled() {
        emit_splmm_null_scan_core_timing(
            scan_mode.as_str(),
            factor_load_secs,
            scan_prepare_secs,
            &tsv_timing,
            total_rows,
            y_vec.len(),
            x_design.len() / y_vec.len(),
            threads.max(1),
        );
    }
    Ok(SplmmScanToTsvResult {
        r_hat: f64::NAN,
        written_rows,
        factor_nnz: state.factor.factor_nnz(),
        null_info: state.null_info,
        rhat_info: trivial_pcg_rhat_info(y_vec.len(), 0, 0),
        factor_load_secs,
        scan_prepare_secs,
        scan_exec_secs,
        writer_wait_secs: tsv_timing.writer_wait_secs(),
    })
}

#[pyfunction]
#[pyo3(signature = (
    jxgrm_path,
    sample_indices=None
))]
pub fn splmm_load_sparse_grm_subset_dense<'py>(
    py: Python<'py>,
    jxgrm_path: String,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let sample_idx_raw = if let Some(sidx) = sample_indices {
        Some(sidx.as_slice()?.to_vec())
    } else {
        None
    };

    let (n, dense_flat) = py
        .detach(move || -> Result<(usize, Vec<f64>), String> {
            let csc = MmapSparseGrmCsc::open(&jxgrm_path)?;
            if let Some(raw) = sample_idx_raw.as_deref() {
                let sample_idx = parse_index_vec_i64(raw, csc.n_samples(), "sample_indices")
                    .map_err(|e| e.to_string())?;
                let subset = subset_sparse_grm_csc(&csc, sample_idx.as_slice())?;
                Ok((subset.n_samples, sparse_grm_to_dense(&subset)))
            } else {
                Ok((csc.n_samples(), sparse_grm_to_dense(&csc)))
            }
        })
        .map_err(PyRuntimeError::new_err)?;

    let arr = numpy::ndarray::Array2::from_shape_vec((n, n), dense_flat)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, arr))
}

#[pyfunction]
#[pyo3(signature = (
    jxgrm_path,
    sample_indices=None
))]
pub fn splmm_sparse_grm_diag_stats<'py>(
    py: Python<'py>,
    jxgrm_path: String,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<(f64, f64, f64, usize, usize)> {
    let sample_idx_raw = if let Some(sidx) = sample_indices {
        Some(sidx.as_slice()?.to_vec())
    } else {
        None
    };

    py.detach(move || {
        let csc = MmapSparseGrmCsc::open(&jxgrm_path)?;
        let sample_idx_vec = if let Some(raw) = sample_idx_raw.as_deref() {
            Some(
                parse_index_vec_i64(raw, csc.n_samples(), "sample_indices")
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };

        if let Some(sample_idx) = sample_idx_vec.as_deref() {
            let is_identity_subset = sample_idx.len() == csc.n_samples()
                && sample_idx.iter().enumerate().all(|(i, &sid)| sid == i);
            if is_identity_subset {
                let (mean_diag, min_diag, max_diag) = sparse_diag_stats(&csc, 1.0_f64, 0.0_f64)?;
                Ok((mean_diag, min_diag, max_diag, csc.n_samples(), csc.nnz()))
            } else {
                let subset = subset_sparse_grm_csc(&csc, sample_idx)?;
                let (mean_diag, min_diag, max_diag) = sparse_diag_stats(&subset, 1.0_f64, 0.0_f64)?;
                Ok((mean_diag, min_diag, max_diag, subset.n_samples, subset.nnz))
            }
        } else {
            let (mean_diag, min_diag, max_diag) = sparse_diag_stats(&csc, 1.0_f64, 0.0_f64)?;
            Ok((mean_diag, min_diag, max_diag, csc.n_samples(), csc.nnz()))
        }
    })
    .map_err(|e: String| PyRuntimeError::new_err(e))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    y,
    lbd,
    out_tsv,
    sample_indices,
    sparse_jxgrm_path,
    sparse_sample_indices=None,
    x_cov=None,
    maf_threshold=0.0,
    max_missing_rate=1.0,
    het_threshold=1.0,
    snps_only=false,
    bimranges=Vec::new(),
    threads=0,
    block_rows=4096,
    stage1_progress_callback=None,
    scan_progress_callback=None,
    progress_every=0,
    memory_mb=None
))]
#[allow(clippy::too_many_arguments)]
pub fn splmm_assoc_pcg_bed_to_tsv_fused_exact<'py>(
    py: Python<'py>,
    prefix: String,
    y: PyReadonlyArray1<'py, f64>,
    lbd: f64,
    out_tsv: String,
    sample_indices: PyReadonlyArray1<'py, i64>,
    sparse_jxgrm_path: String,
    sparse_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    x_cov: Option<PyReadonlyArray2<'py, f64>>,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    bimranges: Vec<(String, i64, i64)>,
    threads: usize,
    block_rows: usize,
    stage1_progress_callback: Option<Py<PyAny>>,
    scan_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    memory_mb: Option<f64>,
) -> PyResult<(
    f64,
    bool,
    usize,
    f64,
    bool,
    usize,
    f64,
    usize,
    usize,
    usize,
    (f64, f64, f64, f64, f64, f64, f64),
    usize,
)> {
    if !(lbd.is_finite() && lbd >= 0.0) {
        return Err(PyRuntimeError::new_err("lbd must be finite and >= 0"));
    }
    let _input_kind_override =
        crate::pgen::scoped_input_kind_override(&prefix).map_err(PyRuntimeError::new_err)?;
    let bed_prefix = normalize_plink_prefix_local(&prefix);
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    let scan_sample_idx =
        parse_index_vec_i64(sample_indices.as_slice()?, n_samples_full, "sample_indices")?;
    let sparse_sample_idx = if let Some(indices) = sparse_sample_indices {
        parse_index_vec_i64(indices.as_slice()?, n_samples_full, "sparse_sample_indices")?
    } else {
        scan_sample_idx.clone()
    };
    let y_vec = y.as_slice()?.to_vec();
    let (x_cov_owned, p_cov) = if let Some(x_cov) = x_cov {
        let x_arr = x_cov.as_array();
        if x_arr.ndim() != 2 {
            return Err(PyRuntimeError::new_err("x_cov must be 2D (n, p_cov)"));
        }
        let (xn, xp) = (x_arr.shape()[0], x_arr.shape()[1]);
        if xn != y_vec.len() {
            return Err(PyRuntimeError::new_err(format!(
                "x_cov row count mismatch: got {xn}, expected {}",
                y_vec.len()
            )));
        }
        let owned = match crate::stats_common::array_standard_slice(&x_cov) {
            Ok(slice) => slice.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&x_arr),
        };
        (Some(owned), xp)
    } else {
        (None, 0usize)
    };
    let regions = bimranges
        .into_iter()
        .map(|(chrom, start, end)| SplmmRawBimRange {
            chrom: splmm_raw_bim_chrom_norm(&chrom),
            start,
            end,
        })
        .collect::<Vec<_>>();
    let threads = threads.max(1);
    py.detach(move || {
        splmm_fused_exact_assoc_to_tsv(
            bed_prefix,
            y_vec,
            x_cov_owned,
            p_cov,
            lbd,
            out_tsv,
            scan_sample_idx,
            sparse_sample_idx,
            sparse_jxgrm_path,
            maf_threshold,
            max_missing_rate,
            het_threshold,
            snps_only,
            regions,
            threads,
            block_rows,
            stage1_progress_callback,
            scan_progress_callback,
            progress_every,
            memory_mb,
        )
    })
    .map_err(PyRuntimeError::new_err)
}

#[pyfunction]
#[pyo3(signature = (
    jxgrm_path,
    y,
    x_cov=None,
    sample_indices=None,
    low=-5.0,
    high=5.0,
    grid_size=7,
    tol=1e-3,
    max_iter=200,
    threads=1
))]
pub fn splmm_residualized_approx_null_fit_from_jxgrm<'py>(
    py: Python<'py>,
    jxgrm_path: String,
    y: PyReadonlyArray1<'py, f64>,
    x_cov: Option<PyReadonlyArray2<'py, f64>>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    low: f64,
    high: f64,
    grid_size: usize,
    tol: f64,
    max_iter: usize,
    threads: usize,
) -> PyResult<(f64, f64, f64, f64, f64, f64, f64)> {
    let y_vec = y.as_slice()?.to_vec();
    let n = y_vec.len();
    if n == 0 {
        return Err(PyRuntimeError::new_err("y must not be empty"));
    }
    let sparse_n = sparse_jxgrm_header_n_samples(&jxgrm_path).map_err(PyRuntimeError::new_err)?;
    let sample_idx = if let Some(raw) = sample_indices.as_ref() {
        parse_index_vec_i64(raw.as_slice()?, sparse_n, "sample_indices")
            .map_err(PyRuntimeError::new_err)?
    } else {
        if n != sparse_n {
            return Err(PyRuntimeError::new_err(format!(
                "SparseLMM residualized approx null fit requires y length to match sparse n when sample_indices is omitted: y={n}, sparse_n={sparse_n}"
            )));
        }
        (0..sparse_n).collect::<Vec<_>>()
    };
    if sample_idx.len() != n {
        return Err(PyRuntimeError::new_err(format!(
            "SparseLMM residualized approx null fit sample/y mismatch: sample_indices={}, y={n}",
            sample_idx.len()
        )));
    }

    let (x_cov_owned, p_cov) = if let Some(x_cov) = &x_cov {
        let x_arr = x_cov.as_array();
        if x_arr.ndim() != 2 {
            return Err(PyRuntimeError::new_err("x_cov must be 2D (n, p_cov)"));
        }
        let (xn, xp) = (x_arr.shape()[0], x_arr.shape()[1]);
        if xn != n {
            return Err(PyRuntimeError::new_err(format!(
                "x_cov row count mismatch: got {xn}, expected {n}"
            )));
        }
        let owned = match crate::stats_common::array_standard_slice(&x_cov) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&x_arr),
        };
        (Some(owned), xp)
    } else {
        (None, 0usize)
    };
    let x_design = build_design_with_intercept(x_cov_owned.as_deref(), n, p_cov);
    let p = p_cov + 1;
    if n <= p {
        return Err(PyRuntimeError::new_err(format!(
            "n must be > p for SparseLMM residualized approx null fit: n={n}, p={p}"
        )));
    }
    let df_reml = (n - p) as f64;

    let sample_idx_for_fit = sample_idx.clone();
    let x_design_for_fit = x_design.clone();
    let y_vec_for_fit = y_vec.clone();
    let jxgrm_path_for_fit = jxgrm_path.clone();
    py.detach(move || {
        let analysis = sparse_splmm_load_analysis(
            &jxgrm_path_for_fit,
            n,
            sample_idx_for_fit.as_slice(),
            None,
        )?;
        let fit = fit_sparse_reml_on_residualized_response(
            analysis.as_ref(),
            x_design_for_fit.as_slice(),
            y_vec_for_fit.as_slice(),
            low,
            high,
            grid_size,
            tol,
            max_iter,
            threads.max(1),
        )?;
        let log10_lambda = fit.lambda.log10();
        Ok((
            fit.lambda,
            fit.sigma_g2,
            fit.sigma_e2,
            fit.ml,
            fit.reml,
            log10_lambda,
            df_reml,
        ))
    })
    .map_err(|e: String| PyRuntimeError::new_err(e))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    y,
    lbd,
    x_cov=None,
    sample_indices=None,
    operator_sample_indices=None,
    site_keep=None,
    tol=1e-5,
    max_iter=200,
    block_rows=0,
    std_eps=1e-12,
    use_train_maf=true,
    threads=0,
    model="add",
    rhat_markers=SPLMM_DEFAULT_RHAT_MARKERS,
    rhat_seed=SPLMM_DEFAULT_RHAT_SEED,
    packed=None,
    packed_n_samples=0,
    maf=None,
    row_flip=None,
    row_missing=None,
    row_indices=None,
    sparse_sample_indices=None,
    sparse_jxgrm_path=None,
    stage1_progress_callback=None,
    scan_progress_callback=None,
    progress_every=0,
    rhat_tol=1e-3,
    scan_mode="exact",
    mmap_window_mb=None,
    snps_only=false,
    bimranges=Vec::new()
))]
pub fn splmm_assoc_pcg_bed<'py>(
    py: Python<'py>,
    prefix: String,
    y: PyReadonlyArray1<'py, f64>,
    lbd: f64,
    x_cov: Option<PyReadonlyArray2<'py, f64>>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    operator_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_keep: Option<PyReadonlyArray1<'py, bool>>,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    threads: usize,
    model: &str,
    rhat_markers: usize,
    rhat_seed: u64,
    packed: Option<PyReadonlyArray2<'py, u8>>,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_missing: Option<PyReadonlyArray1<'py, f32>>,
    row_indices: Option<PyReadonlyArray1<'py, i64>>,
    sparse_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    sparse_jxgrm_path: Option<String>,
    stage1_progress_callback: Option<Py<PyAny>>,
    scan_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    rhat_tol: f64,
    scan_mode: &str,
    mmap_window_mb: Option<usize>,
    snps_only: bool,
    bimranges: Vec<(String, i64, i64)>,
) -> PyResult<(
    f64,
    bool,
    usize,
    f64,
    bool,
    usize,
    f64,
    usize,
    usize,
    Bound<'py, PyArray2<f64>>,
    usize,
)> {
    if max_iter == 0 {
        return Err(PyRuntimeError::new_err("max_iter must be > 0"));
    }
    if !(tol.is_finite() && tol > 0.0) {
        return Err(PyRuntimeError::new_err("tol must be finite and > 0"));
    }
    if !(std_eps.is_finite() && std_eps > 0.0) {
        return Err(PyRuntimeError::new_err("std_eps must be finite and > 0"));
    }
    if !(lbd.is_finite() && lbd >= 0.0) {
        return Err(PyRuntimeError::new_err("lbd must be finite and >= 0"));
    }
    let scan_mode = SplmmScanMode::parse(scan_mode)?;
    if scan_mode.needs_rhat() && rhat_markers == 0 {
        return Err(PyRuntimeError::new_err("rhat_markers must be > 0"));
    }
    let bimranges = bimranges
        .into_iter()
        .map(|(chrom, start, end)| SplmmRawBimRange {
            chrom: splmm_raw_bim_chrom_norm(&chrom),
            start,
            end,
        })
        .collect::<Vec<_>>();
    let _ = (std_eps, use_train_maf, rhat_tol);
    let _input_kind_override =
        crate::pgen::scoped_input_kind_override(&prefix).map_err(PyRuntimeError::new_err)?;
    emit_progress_callback(stage1_progress_callback.as_ref(), 0, 0, 1)
        .map_err(PyRuntimeError::new_err)?;
    let prepared = prepare_splmm_assoc_inputs(
        &prefix,
        y,
        x_cov,
        sample_indices,
        operator_sample_indices,
        site_keep,
        packed,
        packed_n_samples,
        maf,
        row_flip,
        row_missing,
        row_indices,
        model,
        mmap_window_mb,
    )?;
    let sparse_factor_sample_idx = parse_optional_index_array(
        sparse_sample_indices.as_ref(),
        prepared.operator_prepared.n_samples_full,
        "sparse_sample_indices",
    )?;
    emit_progress_callback(stage1_progress_callback.as_ref(), 0, 1, 1)
        .map_err(PyRuntimeError::new_err)?;

    let (r_hat, out, null_info, rhat_info, factor_nnz) = py
        .detach(move || {
            estimate_rhat_and_scan(
                prepared.operator_prepared,
                prepared.scan_prepared,
                prepared.x_design,
                prepared.y_vec,
                prepared.operator_sample_idx,
                prepared.scan_sample_idx,
                sparse_factor_sample_idx,
                prepared.gm,
                lbd,
                block_rows,
                threads,
                rhat_markers,
                rhat_seed,
                stage1_progress_callback,
                scan_progress_callback,
                progress_every,
                sparse_jxgrm_path,
                scan_mode,
                tol,
                max_iter,
                mmap_window_mb,
                snps_only,
                bimranges,
            )
        })
        .map_err(PyRuntimeError::new_err)?;

    let m = out.len() / 3;
    let out_arr = numpy::ndarray::Array2::from_shape_vec((m, 3), out)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok((
        r_hat,
        null_info.v_inv_y.converged,
        null_info.v_inv_y.iters,
        null_info.v_inv_y.rel_res,
        null_info.v_inv_x.converged_all,
        null_info.v_inv_x.max_iters,
        null_info.v_inv_x.max_rel_res,
        rhat_info.n_markers_requested,
        rhat_info.n_markers_used,
        PyArray2::from_owned_array(py, out_arr),
        factor_nnz,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    y,
    lbd,
    chrom,
    pos,
    snp,
    allele0,
    allele1,
    out_tsv,
    x_cov=None,
    sample_indices=None,
    operator_sample_indices=None,
    site_keep=None,
    tol=1e-5,
    max_iter=200,
    block_rows=0,
    std_eps=1e-12,
    use_train_maf=true,
    threads=0,
    model="add",
    rhat_markers=SPLMM_DEFAULT_RHAT_MARKERS,
    rhat_seed=SPLMM_DEFAULT_RHAT_SEED,
    packed=None,
    packed_n_samples=0,
    maf=None,
    row_flip=None,
    row_missing=None,
    row_indices=None,
    sparse_sample_indices=None,
    sparse_jxgrm_path=None,
    stage1_progress_callback=None,
    scan_progress_callback=None,
    progress_every=0,
    rhat_tol=1e-3,
    scan_mode="exact",
    mmap_window_mb=None,
    snps_only=false,
    bimranges=Vec::new()
))]
pub fn splmm_assoc_pcg_bed_to_tsv<'py>(
    py: Python<'py>,
    prefix: String,
    y: PyReadonlyArray1<'py, f64>,
    lbd: f64,
    chrom: Vec<String>,
    pos: Vec<i64>,
    snp: Vec<String>,
    allele0: Vec<String>,
    allele1: Vec<String>,
    out_tsv: String,
    x_cov: Option<PyReadonlyArray2<'py, f64>>,
    sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    operator_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    site_keep: Option<PyReadonlyArray1<'py, bool>>,
    tol: f64,
    max_iter: usize,
    block_rows: usize,
    std_eps: f64,
    use_train_maf: bool,
    threads: usize,
    model: &str,
    rhat_markers: usize,
    rhat_seed: u64,
    packed: Option<PyReadonlyArray2<'py, u8>>,
    packed_n_samples: usize,
    maf: Option<PyReadonlyArray1<'py, f32>>,
    row_flip: Option<PyReadonlyArray1<'py, bool>>,
    row_missing: Option<PyReadonlyArray1<'py, f32>>,
    row_indices: Option<PyReadonlyArray1<'py, i64>>,
    sparse_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    sparse_jxgrm_path: Option<String>,
    stage1_progress_callback: Option<Py<PyAny>>,
    scan_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    rhat_tol: f64,
    scan_mode: &str,
    mmap_window_mb: Option<usize>,
    snps_only: bool,
    bimranges: Vec<(String, i64, i64)>,
) -> PyResult<(
    f64,
    bool,
    usize,
    f64,
    bool,
    usize,
    f64,
    usize,
    usize,
    usize,
    (f64, f64, f64, f64, f64, f64, f64),
    usize,
)> {
    let top_level_timing = splmm_top_level_timing_enabled();
    let total_t0 = top_level_timing.then(Instant::now);
    let mut top_timing = SplmmAssocTopLevelTiming::default();
    if max_iter == 0 {
        return Err(PyRuntimeError::new_err("max_iter must be > 0"));
    }
    if !(tol.is_finite() && tol > 0.0) {
        return Err(PyRuntimeError::new_err("tol must be finite and > 0"));
    }
    if !(std_eps.is_finite() && std_eps > 0.0) {
        return Err(PyRuntimeError::new_err("std_eps must be finite and > 0"));
    }
    if !(lbd.is_finite() && lbd >= 0.0) {
        return Err(PyRuntimeError::new_err("lbd must be finite and >= 0"));
    }
    let scan_mode = SplmmScanMode::parse(scan_mode)?;
    if scan_mode.needs_rhat() && rhat_markers == 0 {
        return Err(PyRuntimeError::new_err("rhat_markers must be > 0"));
    }
    let bimranges = bimranges
        .into_iter()
        .map(|(chrom, start, end)| SplmmRawBimRange {
            chrom: splmm_raw_bim_chrom_norm(&chrom),
            start,
            end,
        })
        .collect::<Vec<_>>();
    let _ = (std_eps, use_train_maf, rhat_tol);
    let _input_kind_override =
        crate::pgen::scoped_input_kind_override(&prefix).map_err(PyRuntimeError::new_err)?;

    emit_progress_callback(stage1_progress_callback.as_ref(), 0, 0, 1)
        .map_err(PyRuntimeError::new_err)?;
    let t0 = top_level_timing.then(Instant::now);
    let prepared = prepare_splmm_assoc_inputs(
        &prefix,
        y,
        x_cov,
        sample_indices,
        operator_sample_indices,
        site_keep,
        packed,
        packed_n_samples,
        maf,
        row_flip,
        row_missing,
        row_indices,
        model,
        mmap_window_mb,
    )?;
    let sparse_factor_sample_idx = parse_optional_index_array(
        sparse_sample_indices.as_ref(),
        prepared.operator_prepared.n_samples_full,
        "sparse_sample_indices",
    )?;
    if let Some(t0) = t0 {
        top_timing.prepare_inputs_secs += t0.elapsed().as_secs_f64();
    }
    emit_progress_callback(stage1_progress_callback.as_ref(), 0, 1, 1)
        .map_err(PyRuntimeError::new_err)?;
    let scan_rows = prepared.scan_prepared.n_rows();
    let n = prepared.y_vec.len();
    let p = prepared.x_design.len() / n;

    // Auto-populate chrom/pos/snp/allele from BIM sequentially when the caller
    // passes empty arrays, so we do not allocate full per-row String vectors.
    let t0 = top_level_timing.then(Instant::now);
    let meta_input = build_splmm_tsv_meta_input(
        &prefix,
        &prepared.scan_prepared,
        chrom,
        pos,
        snp,
        allele0,
        allele1,
    )
    .map_err(PyRuntimeError::new_err)?;
    if let Some(t0) = t0 {
        top_timing.bim_meta_secs += t0.elapsed().as_secs_f64();
    }

    let t0 = top_level_timing.then(Instant::now);
    let scan_out = py
        .detach(move || {
            estimate_rhat_and_scan_to_tsv(
                prepared.operator_prepared,
                prepared.scan_prepared,
                prepared.x_design,
                prepared.y_vec,
                prepared.operator_sample_idx,
                prepared.scan_sample_idx,
                sparse_factor_sample_idx,
                prepared.gm,
                lbd,
                threads,
                block_rows,
                rhat_markers,
                rhat_seed,
                meta_input,
                out_tsv,
                stage1_progress_callback,
                scan_progress_callback,
                progress_every,
                sparse_jxgrm_path,
                scan_mode,
                tol,
                max_iter,
                mmap_window_mb,
                snps_only,
                bimranges,
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    let detach_secs = t0.map(|t0| t0.elapsed().as_secs_f64()).unwrap_or(0.0_f64);
    top_timing.writer_wait_secs = scan_out.writer_wait_secs;
    top_timing.null_scan_core_secs =
        scan_out.factor_load_secs + scan_out.scan_prepare_secs + scan_out.scan_exec_secs;
    top_timing.detach_wall_secs = detach_secs;
    top_timing.total_secs = total_t0
        .map(|t0| t0.elapsed().as_secs_f64())
        .unwrap_or_else(|| {
            top_timing.prepare_inputs_secs
                + top_timing.bim_meta_secs
                + top_timing.null_scan_core_secs
                + top_timing.writer_wait_secs
        });
    let accounted_secs = top_timing.prepare_inputs_secs
        + top_timing.bim_meta_secs
        + top_timing.null_scan_core_secs
        + top_timing.writer_wait_secs;
    top_timing.other_secs = (top_timing.total_secs - accounted_secs).max(0.0_f64);
    if top_level_timing {
        emit_splmm_assoc_top_level_timing(
            scan_mode.as_str(),
            &top_timing,
            scan_rows,
            n,
            p,
            threads.max(1),
        );
    }
    let SplmmScanToTsvResult {
        r_hat,
        written_rows,
        factor_nnz,
        null_info,
        rhat_info,
        ..
    } = scan_out;

    Ok((
        r_hat,
        null_info.v_inv_y.converged,
        null_info.v_inv_y.iters,
        null_info.v_inv_y.rel_res,
        null_info.v_inv_x.converged_all,
        null_info.v_inv_x.max_iters,
        null_info.v_inv_x.max_rel_res,
        rhat_info.n_markers_requested,
        rhat_info.n_markers_used,
        written_rows,
        (
            top_timing.prepare_inputs_secs,
            top_timing.bim_meta_secs,
            top_timing.null_scan_core_secs,
            top_timing.writer_wait_secs,
            top_timing.detach_wall_secs,
            top_timing.other_secs,
            top_timing.total_secs,
        ),
        factor_nnz,
    ))
}

#[allow(clippy::too_many_arguments)]
fn splmm_fused_approx_assoc_to_tsv(
    prefix: String,
    y_vec: Vec<f64>,
    x_cov: Option<Vec<f64>>,
    p_cov: usize,
    lbd: f64,
    out_tsv: String,
    scan_sample_idx: Vec<usize>,
    sparse_sample_idx: Vec<usize>,
    sparse_jxgrm_path: String,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    bimranges: Vec<SplmmRawBimRange>,
    threads: usize,
    block_rows: usize,
    rhat_markers: usize,
    rhat_seed: u64,
    stage1_progress_callback: Option<Py<PyAny>>,
    scan_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    memory_mb: Option<f64>,
) -> Result<
    (
        f64,
        bool,
        usize,
        f64,
        bool,
        usize,
        f64,
        usize,
        usize,
        usize,
        (f64, f64, f64, f64, f64, f64, f64),
        usize,
    ),
    String,
> {
    let total_t0 = Instant::now();
    let bed_prefix = normalize_plink_prefix_local(&prefix);
    if y_vec.is_empty() {
        return Err("SparseLMM fused approx requires non-empty phenotype".to_string());
    }
    if scan_sample_idx.len() != y_vec.len() || sparse_sample_idx.len() != y_vec.len() {
        return Err(format!(
            "SparseLMM fused approx sample alignment mismatch: y={}, scan={}, sparse={}",
            y_vec.len(),
            scan_sample_idx.len(),
            sparse_sample_idx.len()
        ));
    }
    if scan_sample_idx
        .iter()
        .copied()
        .collect::<std::collections::HashSet<_>>()
        .len()
        != scan_sample_idx.len()
        || sparse_sample_idx
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != sparse_sample_idx.len()
    {
        return Err("SparseLMM fused approx sample indices must be unique".to_string());
    }
    if !(lbd.is_finite() && lbd >= 0.0) {
        return Err("SparseLMM fused approx lambda must be finite and >= 0".to_string());
    }
    if x_cov
        .as_ref()
        .is_some_and(|values| values.len() != y_vec.len().saturating_mul(p_cov))
    {
        return Err(
            "SparseLMM fused approx covariate dimensions do not match phenotype".to_string(),
        );
    }
    if !(0.0..=0.5).contains(&maf_threshold)
        || !(0.0..=1.0).contains(&max_missing_rate)
        || !(0.0..=1.0).contains(&het_threshold)
    {
        return Err("SparseLMM fused approx QC thresholds are out of range".to_string());
    }
    if bimranges.iter().any(|range| range.start > range.end) {
        return Err("SparseLMM fused approx BIM range has start > end".to_string());
    }
    let samples = read_fam(&bed_prefix).map_err(|e| e.to_string())?;
    if samples.is_empty() {
        return Err("No samples found in BED input.".to_string());
    }
    let n_samples_full = samples.len();
    if scan_sample_idx.iter().any(|&idx| idx >= n_samples_full)
        || sparse_sample_idx.iter().any(|&idx| idx >= n_samples_full)
    {
        return Err("SparseLMM fused approx sample index is outside FAM order".to_string());
    }
    let sample_identity =
        scan_sample_idx.len() == n_samples_full && sample_indices_are_identity(&scan_sample_idx);
    let excluded_sample_indices = if sample_identity {
        None
    } else {
        precompute_excluded_sample_indices(n_samples_full, &scan_sample_idx)
    };
    let input_prepare_secs = total_t0.elapsed().as_secs_f64();
    emit_progress_callback(stage1_progress_callback.as_ref(), 0, 0, 1)?;

    // Include PGEN header/reader initialization in the visible Gamma phase.
    // On a remote filesystem this used to sit between the null-model status
    // and the first stage-8 callback, which looked like a silent stall.
    emit_progress_callback(stage1_progress_callback.as_ref(), 8, 0, 1)?;
    let mut reader = PackedBedSourceReader::open(&bed_prefix, n_samples_full)?;
    let factor_t0 = Instant::now();
    let factor = sparse_splmm_load_factor(
        &bed_prefix,
        Some(&sparse_jxgrm_path),
        sparse_sample_idx.len(),
        &sparse_sample_idx,
        lbd,
        threads,
        stage1_progress_callback.as_ref(),
    )?;
    let factor_load_secs = factor_t0.elapsed().as_secs_f64();
    let factor_nnz = factor.factor_nnz();
    let n = y_vec.len();
    let x_design = build_design_with_intercept(x_cov.as_deref(), n, p_cov);
    let scan_prepare_t0 = Instant::now();
    let fit =
        build_residualized_approx_scan_null_from_lambda_and_factor(factor, &x_design, &y_vec, lbd)?;
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let gamma_info = splmm_raw_estimate_gamma(
        &mut reader,
        &bed_prefix,
        &fit,
        &x_design,
        &scan_sample_idx,
        sample_identity,
        excluded_sample_indices.as_deref(),
        n,
        maf_threshold,
        max_missing_rate,
        het_threshold,
        rhat_markers,
        rhat_seed,
        snps_only,
        &bimranges,
        threads,
        pool.as_deref(),
        stage1_progress_callback.as_ref(),
    )?;
    let model = fit.build_scan_model(&x_design, gamma_info.gamma)?;
    let score_f32 = cast_f64_slice_to_f32(model.score_vec())?;
    let p = model.design_cols();
    let x_design_f32 = if p > 1 {
        Some(cast_f64_slice_to_f32(&x_design)?)
    } else {
        None
    };
    let decode_plan = AdditiveDecodePlan::from_sample_indices(n_samples_full, &scan_sample_idx);
    let scan_prepare_secs = scan_prepare_t0.elapsed().as_secs_f64();
    if env_truthy("JX_SPLMM_APPROX_GAMMA_DEBUG") {
        crate::bed2bit_gpu::emit_native_notice("info", &format!(
            "SparseLMM fused approx gamma: gamma={:.9e}, requested={}, used={}, static={}, candidates={}, QC-valid={}, attempts={}, branch={}",
            gamma_info.gamma,
            gamma_info.n_requested,
            gamma_info.n_used,
            gamma_info.n_static,
            gamma_info.n_candidates,
            gamma_info.n_qc_valid,
            gamma_info.n_attempts,
            if gamma_info.n_used >= 100 {
                "null-filtered"
            } else {
                "all-valid-raw-centered"
            },
        ));
    }
    let n_snps = reader.n_snps();
    let block_plan = splmm_fused_block_plan(
        memory_mb,
        block_rows,
        n_snps,
        n_samples_full,
        n,
        threads,
        false,
    )?;
    emit_splmm_fused_block_plan("approx", memory_mb, &block_plan);
    let read_block_rows = block_plan.read_rows;
    let compute_block_rows = block_plan.compute_rows;
    let bytes_per_snp = reader.bytes_per_snp();
    let n_samples_full = reader.n_samples_full();
    let packed_stage_timing = splmm_packed_stage_timing_enabled();
    let mut raw_scan_timing = SplmmPackedScanTiming::default();
    let intercept_only_std_chol = p == 1
        && model.xtx_chol().len() == 1
        && (model.xtx_chol()[0] - (n as f64).sqrt()).abs() <= 1e-9 * (n as f64).sqrt().max(1.0);
    let gpu_state = if intercept_only_std_chol {
        match crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(n_snps, n_samples_full, 1)?
        {
            Some(ctx) => {
                let rhs = ctx.prepare_rhs_with_sample_idx_f32(
                    &score_f32,
                    n_samples_full,
                    1,
                    sample_identity,
                    &scan_sample_idx,
                )?;
                Some((ctx, rhs))
            }
            None => None,
        }
    } else {
        None
    };
    let gpu_backend_tag = gpu_state
        .as_ref()
        .map(|(ctx, _)| ctx.backend_tag().to_string());
    let mut gpu_ok_chunks = 0u64;
    let mut gpu_fallback_chunks = 0u64;
    let mut gpu_fallback_warned = false;
    let mut source_bim = if snps_only || !bimranges.is_empty() {
        Some(BimChunkReader::open(&bed_prefix)?)
    } else {
        None
    };
    let (_n_scanned, written_rows, tsv_timing) = run_splmm_raw_bed_tsv_writer_bounded(
        &out_tsv,
        &bed_prefix,
        PackedGeneticModel::Add,
        pool.clone(),
        splmm_raw_tsv_format_threads(threads.max(1)),
        block_plan.write_rows,
        |sink| {
            let progress_step = if progress_every == 0 {
                (n_snps / 200).max(1)
            } else {
                progress_every.max(1)
            };
            let mut next_progress = progress_step;
            if !bimranges.is_empty() {
                // Filter BIM/PVAR coordinates BEFORE reading genotype rows so
                // out-of-range PGEN/BED records are never decoded.
                let bim = source_bim.as_mut().ok_or_else(|| {
                    "internal error: missing BIM reader for bimranges".to_string()
                })?;
                let mut ranged_packed = Vec::<u8>::new();
                let mut gpu_ranged_chunk = gpu_state
                    .as_ref()
                    .map(|_| SplmmApproxGpuChunk::with_capacity(compute_block_rows, bytes_per_snp));
                let mut gpu_dot_block = Vec::<f32>::new();
                let mut chunk_start = 0usize;
                while chunk_start < n_snps {
                    let chunk_end = (chunk_start + compute_block_rows).min(n_snps);
                    let (ranged_sites, _) =
                        bim.read_range_filtered(chunk_start, chunk_end, |_, chrom, pos| {
                            let norm = splmm_raw_bim_chrom_norm(chrom);
                            let pos_i64 = i64::from(pos);
                            Ok(
                                if bimranges.iter().any(|r| {
                                    r.chrom == norm && pos_i64 >= r.start && pos_i64 <= r.end
                                }) {
                                    crate::gfcore::BimRangeSelection::Keep
                                } else {
                                    crate::gfcore::BimRangeSelection::Skip
                                },
                            )
                        })?;
                    if !ranged_sites.is_empty() {
                        let (matched_rows, matched_sites): (
                            Vec<usize>,
                            Vec<crate::gfcore::SiteInfo>,
                        ) = ranged_sites.into_iter().unzip();
                        let byte_len = matched_rows.len().saturating_mul(bytes_per_snp);
                        if ranged_packed.len() < byte_len {
                            ranged_packed.resize(byte_len, 0);
                        }
                        reader.read_source_rows_sparse(
                            matched_rows.as_slice(),
                            &mut ranged_packed[..byte_len],
                        )?;
                        if let (Some((gpu_ctx, gpu_rhs)), Some(chunk)) =
                            (gpu_state.as_ref(), gpu_ranged_chunk.as_mut())
                        {
                            splmm_raw_qc_and_pack_for_gpu(
                                &ranged_packed[..byte_len],
                                0,
                                matched_rows.len(),
                                n_samples_full,
                                &scan_sample_idx,
                                sample_identity,
                                excluded_sample_indices.as_deref(),
                                n,
                                maf_threshold,
                                max_missing_rate,
                                het_threshold,
                                snps_only,
                                &[],
                                Some(matched_sites.as_slice()),
                                pool.as_ref(),
                                packed_stage_timing,
                                chunk,
                            )?;
                            raw_scan_timing.qc_secs += chunk.qc_secs;
                            raw_scan_timing.repack_secs += chunk.repack_secs;
                            if !chunk.source_rows.is_empty() {
                                let results = splmm_raw_eval_approx_gpu_chunk(
                                    gpu_ctx,
                                    gpu_rhs,
                                    &ranged_packed[..byte_len],
                                    chunk,
                                    n_samples_full,
                                    bytes_per_snp,
                                    &scan_sample_idx,
                                    sample_identity,
                                    &model,
                                    &score_f32,
                                    &packed_byte_lut().code4,
                                    &decode_plan,
                                    pool.as_ref(),
                                    &mut gpu_dot_block,
                                    &mut raw_scan_timing,
                                    packed_stage_timing,
                                    &mut gpu_ok_chunks,
                                    &mut gpu_fallback_chunks,
                                    &mut gpu_fallback_warned,
                                );
                                let mut remapped_rows = std::mem::take(&mut chunk.source_rows);
                                for r in &mut remapped_rows {
                                    *r = matched_rows[*r];
                                }
                                let sink_t0 = packed_stage_timing.then(Instant::now);
                                sink(SplmmRawTsvBlockPayload {
                                    source_rows: remapped_rows,
                                    alt_freq: std::mem::take(&mut chunk.alt_freq),
                                    missing_rate: std::mem::take(&mut chunk.missing_rate),
                                    results,
                                })?;
                                if let Some(t0) = sink_t0 {
                                    raw_scan_timing.sink_secs += t0.elapsed().as_secs_f64();
                                }
                            }
                        } else {
                            let mut block = splmm_raw_process_assoc_block_single_buffer(
                                &ranged_packed[..byte_len],
                                0,
                                matched_rows.len(),
                                n_samples_full,
                                &scan_sample_idx,
                                sample_identity,
                                excluded_sample_indices.as_deref(),
                                n,
                                maf_threshold,
                                max_missing_rate,
                                het_threshold,
                                snps_only,
                                &[],
                                Some(matched_sites.as_slice()),
                                &model,
                                &score_f32,
                                x_design_f32.as_deref(),
                                &packed_byte_lut().code4,
                                &decode_plan,
                                pool.as_ref(),
                                &mut raw_scan_timing,
                                packed_stage_timing,
                            )?;
                            for r in &mut block.source_rows {
                                *r = matched_rows[*r];
                            }
                            if !block.source_rows.is_empty() {
                                let sink_t0 = packed_stage_timing.then(Instant::now);
                                sink(SplmmRawTsvBlockPayload {
                                    source_rows: block.source_rows,
                                    alt_freq: block.alt_freq,
                                    missing_rate: block.missing_rate,
                                    results: block.results,
                                })?;
                                if let Some(t0) = sink_t0 {
                                    raw_scan_timing.sink_secs += t0.elapsed().as_secs_f64();
                                }
                            }
                        }
                    }
                    if scan_progress_callback.is_some()
                        && (chunk_end == n_snps || chunk_end >= next_progress)
                    {
                        emit_progress_callback(
                            scan_progress_callback.as_ref(),
                            9,
                            chunk_end,
                            n_snps.max(1),
                        )?;
                        while next_progress <= chunk_end {
                            next_progress = next_progress.saturating_add(progress_step);
                            if next_progress == usize::MAX {
                                break;
                            }
                        }
                    }
                    chunk_start = chunk_end;
                }
                bim.ensure_exhausted(n_snps)?;
            } else if let Some((gpu_ctx, gpu_rhs)) = gpu_state.as_ref() {
                // 3-buffer packed GPU streaming pipeline (modeled on glm.rs):
                // Producer overlaps BED/PGEN I/O + parallel QC + LUT4/sumsq +
                // kept-row compaction while consumer runs GPU gemm_fwd_f32 +
                // Wald assoc + bounded TSV writer handoff.
                let producer_err = std::sync::OnceLock::<String>::new();
                let mut next_source_start = 0usize;
                let mut gpu_dot_block = Vec::<f32>::with_capacity(compute_block_rows);
                let producer = |chunk: &mut SplmmApproxGpuChunk| -> bool {
                    if producer_err.get().is_some() || next_source_start >= n_snps {
                        chunk.rows_read = 0;
                        chunk.clear_kept();
                        return false;
                    }
                    let source_start = next_source_start;
                    let rows_here = compute_block_rows.min(n_snps - source_start);
                    let need_bytes = rows_here.saturating_mul(bytes_per_snp);
                    if chunk.raw_scratch.len() < need_bytes {
                        chunk.raw_scratch.resize(need_bytes, 0);
                    }
                    match reader.read_source_block(
                        source_start,
                        rows_here,
                        &mut chunk.raw_scratch[..need_bytes],
                    ) {
                        Ok(got) if got == rows_here => {}
                        Ok(got) => {
                            let _ = producer_err.set(format!(
                                "BED source block length mismatch: got {got}, expected {rows_here}"
                            ));
                            chunk.rows_read = 0;
                            chunk.clear_kept();
                            return false;
                        }
                        Err(err) => {
                            let _ = producer_err.set(err);
                            chunk.rows_read = 0;
                            chunk.clear_kept();
                            return false;
                        }
                    }
                    let block_sites = match source_bim
                        .as_mut()
                        .map(|bim| bim.read_range(source_start, source_start + rows_here))
                        .transpose()
                    {
                        Ok(sites) => sites,
                        Err(err) => {
                            let _ = producer_err.set(err);
                            chunk.rows_read = 0;
                            chunk.clear_kept();
                            return false;
                        }
                    };
                    // Split borrow: copy slice length via raw_scratch before mutating chunk fields.
                    let raw_slice = std::mem::take(&mut chunk.raw_scratch);
                    let pack_res = splmm_raw_qc_and_pack_for_gpu(
                        &raw_slice[..need_bytes],
                        source_start,
                        rows_here,
                        n_samples_full,
                        &scan_sample_idx,
                        sample_identity,
                        excluded_sample_indices.as_deref(),
                        n,
                        maf_threshold,
                        max_missing_rate,
                        het_threshold,
                        snps_only,
                        &bimranges,
                        block_sites.as_deref(),
                        pool.as_ref(),
                        packed_stage_timing,
                        chunk,
                    );
                    chunk.raw_scratch = raw_slice;
                    if let Err(err) = pack_res {
                        let _ = producer_err.set(err);
                        chunk.rows_read = 0;
                        chunk.clear_kept();
                        return false;
                    }
                    next_source_start = source_start + rows_here;
                    if next_source_start >= n_snps {
                        if let Some(bim) = source_bim.as_mut() {
                            if let Err(err) = bim.ensure_exhausted(n_snps) {
                                let _ = producer_err.set(err);
                                return false;
                            }
                        }
                    }
                    next_source_start < n_snps
                };
                let consumer = |chunk: &mut SplmmApproxGpuChunk| -> Result<(), String> {
                    if let Some(err) = producer_err.get() {
                        return Err(err.clone());
                    }
                    if chunk.rows_read == 0 {
                        return Ok(());
                    }
                    raw_scan_timing.qc_secs += chunk.qc_secs;
                    raw_scan_timing.repack_secs += chunk.repack_secs;
                    if !chunk.source_rows.is_empty() {
                        let results = splmm_raw_eval_approx_gpu_chunk(
                            gpu_ctx,
                            gpu_rhs,
                            &chunk.raw_scratch,
                            chunk,
                            n_samples_full,
                            bytes_per_snp,
                            &scan_sample_idx,
                            sample_identity,
                            &model,
                            &score_f32,
                            &packed_byte_lut().code4,
                            &decode_plan,
                            pool.as_ref(),
                            &mut gpu_dot_block,
                            &mut raw_scan_timing,
                            packed_stage_timing,
                            &mut gpu_ok_chunks,
                            &mut gpu_fallback_chunks,
                            &mut gpu_fallback_warned,
                        );
                        let sink_t0 = packed_stage_timing.then(Instant::now);
                        sink(SplmmRawTsvBlockPayload {
                            source_rows: std::mem::take(&mut chunk.source_rows),
                            alt_freq: std::mem::take(&mut chunk.alt_freq),
                            missing_rate: std::mem::take(&mut chunk.missing_rate),
                            results,
                        })?;
                        if let Some(t0) = sink_t0 {
                            raw_scan_timing.sink_secs += t0.elapsed().as_secs_f64();
                        }
                    }
                    let compute_end = chunk.source_start + chunk.rows_read;
                    if scan_progress_callback.is_some()
                        && (compute_end == n_snps || compute_end >= next_progress)
                    {
                        emit_progress_callback(
                            scan_progress_callback.as_ref(),
                            9,
                            compute_end,
                            n_snps.max(1),
                        )?;
                        while next_progress <= compute_end {
                            next_progress = next_progress.saturating_add(progress_step);
                            if next_progress == usize::MAX {
                                break;
                            }
                        }
                    }
                    Ok(())
                };
                crate::pipeline::run_double_buffer(
                    3,
                    || SplmmApproxGpuChunk::with_capacity(compute_block_rows, bytes_per_snp),
                    producer,
                    consumer,
                )?;
                if let Some(err) = producer_err.get() {
                    return Err(err.clone());
                }
            } else {
                run_splmm_raw_bed_prefetch(
                    reader,
                    n_snps,
                    read_block_rows,
                    bytes_per_snp,
                    |source_start, rows_here, packed_block| {
                        for compute_offset in (0..rows_here).step_by(compute_block_rows) {
                            let compute_rows = compute_block_rows.min(rows_here - compute_offset);
                            let compute_start = source_start + compute_offset;
                            let compute_end = compute_start + compute_rows;
                            let packed_start = compute_offset * bytes_per_snp;
                            let packed_end = packed_start + compute_rows * bytes_per_snp;
                            let compute_block = &packed_block[packed_start..packed_end];
                            let block_sites = source_bim
                                .as_mut()
                                .map(|bim| bim.read_range(compute_start, compute_end))
                                .transpose()?;
                            let block = splmm_raw_process_assoc_block_single_buffer(
                                compute_block,
                                compute_start,
                                compute_rows,
                                n_samples_full,
                                &scan_sample_idx,
                                sample_identity,
                                excluded_sample_indices.as_deref(),
                                n,
                                maf_threshold,
                                max_missing_rate,
                                het_threshold,
                                snps_only,
                                &bimranges,
                                block_sites.as_deref(),
                                &model,
                                &score_f32,
                                x_design_f32.as_deref(),
                                &packed_byte_lut().code4,
                                &decode_plan,
                                pool.as_ref(),
                                &mut raw_scan_timing,
                                packed_stage_timing,
                            )?;
                            if !block.source_rows.is_empty() {
                                let sink_t0 = packed_stage_timing.then(Instant::now);
                                sink(SplmmRawTsvBlockPayload {
                                    source_rows: block.source_rows,
                                    alt_freq: block.alt_freq,
                                    missing_rate: block.missing_rate,
                                    results: block.results,
                                })?;
                                if let Some(t0) = sink_t0 {
                                    raw_scan_timing.sink_secs += t0.elapsed().as_secs_f64();
                                }
                            }
                            if scan_progress_callback.is_some()
                                && (compute_end == n_snps || compute_end >= next_progress)
                            {
                                emit_progress_callback(
                                    scan_progress_callback.as_ref(),
                                    9,
                                    compute_end,
                                    n_snps.max(1),
                                )?;
                                while next_progress <= compute_end {
                                    next_progress = next_progress.saturating_add(progress_step);
                                    if next_progress == usize::MAX {
                                        break;
                                    }
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
                if let Some(bim) = source_bim.as_mut() {
                    bim.ensure_exhausted(n_snps)?;
                }
            }
            Ok(n_snps)
        },
    )?;
    let scan_exec_secs = tsv_timing.scan_compute_secs();
    let writer_wait_secs = tsv_timing.writer_wait_secs();
    if packed_stage_timing {
        let gpu_tag = crate::bed2bit_gpu::format_gpu_exec_tag(
            gpu_backend_tag.as_deref(),
            gpu_ok_chunks,
            gpu_fallback_chunks,
        );
        emit_splmm_packed_scan_timing_with_gpu(
            "approx-fused",
            &raw_scan_timing,
            scan_exec_secs,
            written_rows,
            n,
            p,
            threads.max(1),
            Some(gpu_tag.as_str()),
        );
    }
    if splmm_top_level_timing_enabled() {
        emit_splmm_null_scan_core_timing(
            "approx-fused",
            factor_load_secs,
            scan_prepare_secs,
            &tsv_timing,
            written_rows,
            n,
            p,
            threads.max(1),
        );
    }
    let total_secs = total_t0.elapsed().as_secs_f64();
    let accounted = input_prepare_secs
        + factor_load_secs
        + scan_prepare_secs
        + scan_exec_secs
        + writer_wait_secs;
    Ok((
        gamma_info.gamma,
        true,
        0,
        0.0,
        true,
        0,
        0.0,
        gamma_info.n_requested,
        gamma_info.n_used,
        written_rows,
        (
            input_prepare_secs,
            0.0,
            factor_load_secs + scan_prepare_secs + scan_exec_secs,
            writer_wait_secs,
            0.0,
            (total_secs - accounted).max(0.0),
            total_secs,
        ),
        factor_nnz,
    ))
}

#[allow(clippy::too_many_arguments)]
fn splmm_fused_exact_assoc_to_tsv(
    prefix: String,
    y_vec: Vec<f64>,
    x_cov: Option<Vec<f64>>,
    p_cov: usize,
    lbd: f64,
    out_tsv: String,
    scan_sample_idx: Vec<usize>,
    sparse_sample_idx: Vec<usize>,
    sparse_jxgrm_path: String,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    bimranges: Vec<SplmmRawBimRange>,
    threads: usize,
    block_rows: usize,
    stage1_progress_callback: Option<Py<PyAny>>,
    scan_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    memory_mb: Option<f64>,
) -> Result<
    (
        f64,
        bool,
        usize,
        f64,
        bool,
        usize,
        f64,
        usize,
        usize,
        usize,
        (f64, f64, f64, f64, f64, f64, f64),
        usize,
    ),
    String,
> {
    let total_t0 = Instant::now();
    let bed_prefix = normalize_plink_prefix_local(&prefix);
    let n = y_vec.len();
    if n == 0 {
        return Err("SparseLMM fused exact requires non-empty phenotype".to_string());
    }
    if scan_sample_idx.len() != n || sparse_sample_idx.len() != n {
        return Err(format!(
            "SparseLMM fused exact sample alignment mismatch: y={}, scan={}, sparse={}",
            n,
            scan_sample_idx.len(),
            sparse_sample_idx.len()
        ));
    }
    if scan_sample_idx
        .iter()
        .copied()
        .collect::<std::collections::HashSet<_>>()
        .len()
        != n
        || sparse_sample_idx
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != n
    {
        return Err("SparseLMM fused exact sample indices must be unique".to_string());
    }
    if !(lbd.is_finite() && lbd >= 0.0) {
        return Err("SparseLMM fused exact lambda must be finite and >= 0".to_string());
    }
    if !(0.0..=0.5).contains(&maf_threshold)
        || !(0.0..=1.0).contains(&max_missing_rate)
        || !(0.0..=1.0).contains(&het_threshold)
    {
        return Err("SparseLMM fused exact QC thresholds are out of range".to_string());
    }
    if bimranges.iter().any(|range| range.start > range.end) {
        return Err("SparseLMM fused exact BIM range has start > end".to_string());
    }
    if x_cov
        .as_ref()
        .is_some_and(|values| values.len() != n.saturating_mul(p_cov))
    {
        return Err(
            "SparseLMM fused exact covariate dimensions do not match phenotype".to_string(),
        );
    }
    let samples = read_fam(&bed_prefix).map_err(|e| e.to_string())?;
    if samples.is_empty() {
        return Err("No samples found in BED input.".to_string());
    }
    let n_samples_full = samples.len();
    if scan_sample_idx.iter().any(|&idx| idx >= n_samples_full)
        || sparse_sample_idx.iter().any(|&idx| idx >= n_samples_full)
    {
        return Err("SparseLMM fused exact sample index is outside FAM order".to_string());
    }
    let p = p_cov + 1;
    if n <= p {
        return Err(format!(
            "SparseLMM fused exact null model requires n > p, got n={n}, p={p}"
        ));
    }
    let x_design = build_design_with_intercept(x_cov.as_deref(), n, p_cov);
    let scan_sample_identity =
        scan_sample_idx.len() == n_samples_full && sample_indices_are_identity(&scan_sample_idx);
    let excluded_sample_indices = if scan_sample_identity {
        None
    } else {
        precompute_excluded_sample_indices(n_samples_full, &scan_sample_idx)
    };
    let input_prepare_secs = total_t0.elapsed().as_secs_f64();
    emit_progress_callback(stage1_progress_callback.as_ref(), 0, 0, 1)?;

    let mut reader = PackedBedSourceReader::open(&bed_prefix, n_samples_full)?;
    let n_snps = reader.n_snps();
    if n_snps == 0 {
        return Err("no SNP sites found in PLINK BED input".to_string());
    }
    let bytes_per_snp = reader.bytes_per_snp();
    let factor_t0 = Instant::now();
    let factor = sparse_splmm_load_factor(
        &bed_prefix,
        Some(&sparse_jxgrm_path),
        sparse_sample_idx.len(),
        &sparse_sample_idx,
        lbd,
        threads,
        stage1_progress_callback.as_ref(),
    )?;
    let factor_load_secs = factor_t0.elapsed().as_secs_f64();
    let factor_nnz = factor.factor_nnz();

    let (scan_block_hint, progress_step) =
        splmm_scan_block_hint_and_progress_step(block_rows, progress_every);
    let block_plan = splmm_fused_block_plan(
        memory_mb,
        scan_block_hint,
        n_snps,
        n_samples_full,
        n,
        threads,
        true,
    )?;
    emit_splmm_fused_block_plan("exact", memory_mb, &block_plan);
    let exact_capacity = block_plan.compute_rows;
    // Scan solves use ExactScanBlockWorkspace's tiled workspaces. This one
    // is only used to prepare V^-1 y and V^-1 X for the null model.
    let mut solve_workspace = factor.make_solve_workspace(p.max(1))?;
    let null_state = build_sparse_splmm_null_state(
        &factor,
        &x_design,
        &y_vec,
        &mut solve_workspace,
        stage1_progress_callback.as_ref(),
    )?;
    let score_f32 = cast_f64_slice_to_f32(&null_state.null_model.py)?;
    let sigma2 = null_state.null_model.ypy / null_state.null_model.df;
    let pool = get_cached_pool(threads).map_err(|e| e.to_string())?;
    let mut gpu_backend_tag: Option<String> = None;
    let mut gpu_ok_chunks: u64 = 0;
    let mut gpu_fallback_chunks: u64 = 0;
    let mut gpu_fallback_warned = false;
    let gpu_state = if let Some(gpu_ctx) =
        crate::bed2bit_gpu::Bed2BitGpuContext::maybe_for_workload(n_snps, n_samples_full, n)?
    {
        if exact_dense_gpu_eligible(&gpu_ctx, n_snps, n_samples_full, n, p) {
            let w_inv_f32 =
                factor.dense_inv_sqrt_row_major_f32(pool.as_ref().map(Arc::as_ref), threads)?;
            let rhs_u_sqrtw = gpu_ctx.prepare_rhs_with_sample_idx_f32(
                &w_inv_f32,
                n_samples_full,
                n,
                scan_sample_identity,
                &scan_sample_idx,
            )?;
            drop(w_inv_f32);
            let proj_cols = 1 + p;
            let mut proj_sub = vec![0.0_f32; n.saturating_mul(proj_cols)];
            for i in 0..n {
                let row = &mut proj_sub[i * proj_cols..(i + 1) * proj_cols];
                row[0] = score_f32[i];
                for j in 0..p {
                    row[1 + j] = null_state.x_vinv_col[j * n + i] as f32;
                }
            }
            let rhs_proj = gpu_ctx.prepare_rhs_with_sample_idx_f32(
                &proj_sub,
                n_samples_full,
                proj_cols,
                scan_sample_identity,
                &scan_sample_idx,
            )?;
            drop(proj_sub);
            gpu_backend_tag = Some(gpu_ctx.backend_tag().to_string());
            Some((gpu_ctx, rhs_u_sqrtw, rhs_proj))
        } else {
            None
        }
    } else {
        None
    };
    // Allocate CPU ExactScanBlockWorkspace lazily so GPU runs skip ~480 MB of
    // dense decode + tiled sparse-solve scratch.
    let mut exact_workspace: Option<ExactScanBlockWorkspace> = if gpu_state.is_none() {
        Some(ExactScanBlockWorkspace::new(
            &factor,
            n,
            p,
            exact_capacity,
            threads,
            &null_state.null_model.xt_w_x_chol,
        )?)
    } else {
        None
    };
    let decode_plan = AdditiveDecodePlan::from_sample_indices(n_samples_full, &scan_sample_idx);
    let scan_prepare_secs =
        total_t0.elapsed().as_secs_f64() - input_prepare_secs - factor_load_secs;
    let read_block_rows = block_plan.read_rows;
    let exact_gpu_block_rows = block_plan
        .read_rows
        .max(16_384)
        .min(32_768)
        .min(n_snps.max(1));
    let mut source_bim = if snps_only || !bimranges.is_empty() {
        Some(BimChunkReader::open(&bed_prefix)?)
    } else {
        None
    };
    let packed_stage_timing = splmm_packed_stage_timing_enabled();
    let mut raw_scan_timing = SplmmPackedScanTiming::default();
    let (_n_scanned, written_rows, tsv_timing) = run_splmm_raw_bed_tsv_writer_bounded(
        &out_tsv,
        &bed_prefix,
        PackedGeneticModel::Add,
        pool.clone(),
        splmm_raw_tsv_format_threads(threads.max(1)),
        block_plan.write_rows,
        |sink| {
            let mut next_progress = progress_step.max(1);
            if !bimranges.is_empty() {
                // Filter BIM/PVAR coordinates BEFORE reading genotype rows so
                // out-of-range PGEN/BED records are never decoded.
                let bim = source_bim.as_mut().ok_or_else(|| {
                    "internal error: missing BIM reader for bimranges".to_string()
                })?;
                let mut ranged_packed = Vec::<u8>::new();
                let mut ranged_gpu_chunk = gpu_state
                    .as_ref()
                    .map(|_| SplmmApproxGpuChunk::with_capacity(exact_capacity, 0));
                let mut gpu_d_block = Vec::<f64>::new();
                let mut gpu_proj_block = Vec::<f32>::new();
                let mut chunk_start = 0usize;
                while chunk_start < n_snps {
                    let chunk_end = (chunk_start + exact_capacity).min(n_snps);
                    let (ranged_sites, _) =
                        bim.read_range_filtered(chunk_start, chunk_end, |_, chrom, pos| {
                            let norm = splmm_raw_bim_chrom_norm(chrom);
                            let pos_i64 = i64::from(pos);
                            Ok(
                                if bimranges.iter().any(|r| {
                                    r.chrom == norm && pos_i64 >= r.start && pos_i64 <= r.end
                                }) {
                                    crate::gfcore::BimRangeSelection::Keep
                                } else {
                                    crate::gfcore::BimRangeSelection::Skip
                                },
                            )
                        })?;
                    if !ranged_sites.is_empty() {
                        let (matched_rows, matched_sites): (
                            Vec<usize>,
                            Vec<crate::gfcore::SiteInfo>,
                        ) = ranged_sites.into_iter().unzip();
                        let byte_len = matched_rows.len().saturating_mul(bytes_per_snp);
                        if ranged_packed.len() < byte_len {
                            ranged_packed.resize(byte_len, 0);
                        }
                        reader.read_source_rows_sparse(
                            matched_rows.as_slice(),
                            &mut ranged_packed[..byte_len],
                        )?;
                        if let (Some((gpu_ctx, rhs_u_sqrtw, rhs_proj)), Some(chunk)) =
                            (gpu_state.as_ref(), ranged_gpu_chunk.as_mut())
                        {
                            splmm_raw_qc_and_pack_for_gpu(
                                &ranged_packed[..byte_len],
                                0,
                                matched_rows.len(),
                                n_samples_full,
                                &scan_sample_idx,
                                scan_sample_identity,
                                excluded_sample_indices.as_deref(),
                                n,
                                maf_threshold,
                                max_missing_rate,
                                het_threshold,
                                snps_only,
                                &[],
                                Some(matched_sites.as_slice()),
                                pool.as_ref(),
                                packed_stage_timing,
                                chunk,
                            )?;
                            raw_scan_timing.qc_secs += chunk.qc_secs;
                            raw_scan_timing.repack_secs += chunk.repack_secs;
                            for r in &mut chunk.source_rows {
                                *r = matched_rows[*r];
                            }
                            if !chunk.source_rows.is_empty() {
                                let results = splmm_raw_eval_exact_gpu_chunk(
                                    gpu_ctx,
                                    rhs_u_sqrtw,
                                    rhs_proj,
                                    &ranged_packed[..byte_len],
                                    chunk,
                                    n_samples_full,
                                    bytes_per_snp,
                                    &scan_sample_idx,
                                    scan_sample_identity,
                                    &factor,
                                    &mut exact_workspace,
                                    exact_capacity,
                                    &mut solve_workspace,
                                    &x_design,
                                    &null_state.x_design_col_major,
                                    &score_f32,
                                    sigma2,
                                    &null_state.null_model.xt_w_x_chol,
                                    p,
                                    &decode_plan,
                                    threads,
                                    pool.as_ref(),
                                    &mut gpu_d_block,
                                    &mut gpu_proj_block,
                                    &mut raw_scan_timing,
                                    packed_stage_timing,
                                    &mut gpu_ok_chunks,
                                    &mut gpu_fallback_chunks,
                                    &mut gpu_fallback_warned,
                                )?;
                                let sink_t0 = packed_stage_timing.then(Instant::now);
                                sink(SplmmRawTsvBlockPayload {
                                    source_rows: std::mem::take(&mut chunk.source_rows),
                                    alt_freq: std::mem::take(&mut chunk.alt_freq),
                                    missing_rate: std::mem::take(&mut chunk.missing_rate),
                                    results,
                                })?;
                                if let Some(t0) = sink_t0 {
                                    raw_scan_timing.sink_secs += t0.elapsed().as_secs_f64();
                                }
                            }
                        } else {
                            let ws = exact_workspace.as_mut().ok_or_else(|| {
                                "internal error: missing exact scan workspace".to_string()
                            })?;
                            let mut mapped_sink =
                                |mut payload: SplmmRawTsvBlockPayload| -> Result<(), String> {
                                    for r in &mut payload.source_rows {
                                        *r = matched_rows[*r];
                                    }
                                    sink(payload)
                                };
                            splmm_raw_scan_exact_block_single_buffer(
                                &factor,
                                ws,
                                &mut solve_workspace,
                                &x_design,
                                &null_state.x_design_col_major,
                                &null_state.null_model.py,
                                &score_f32,
                                null_state.null_model.ypy,
                                null_state.null_model.df,
                                &null_state.null_model.xt_w_x_chol,
                                &ranged_packed[..byte_len],
                                0,
                                matched_rows.len(),
                                n_samples_full,
                                &scan_sample_idx,
                                scan_sample_identity,
                                excluded_sample_indices.as_deref(),
                                maf_threshold,
                                max_missing_rate,
                                het_threshold,
                                snps_only,
                                &[],
                                Some(matched_sites.as_slice()),
                                &decode_plan,
                                threads,
                                pool.as_ref(),
                                &mut raw_scan_timing,
                                packed_stage_timing,
                                &mut mapped_sink,
                            )?;
                        }
                    }
                    if scan_progress_callback.is_some()
                        && (chunk_end == n_snps || chunk_end >= next_progress)
                    {
                        emit_progress_callback(
                            scan_progress_callback.as_ref(),
                            9,
                            chunk_end,
                            n_snps.max(1),
                        )?;
                        while next_progress <= chunk_end {
                            next_progress = next_progress.saturating_add(progress_step.max(1));
                            if next_progress == usize::MAX {
                                break;
                            }
                        }
                    }
                    chunk_start = chunk_end;
                }
                bim.ensure_exhausted(n_snps)?;
            } else if let Some((gpu_ctx, rhs_u_sqrtw, rhs_proj)) = gpu_state.as_ref() {
                // 3-buffer packed GPU streaming pipeline for exact SparseLMM:
                // Producer overlaps BED/PGEN I/O + parallel QC + centered LUT4 +
                // kept-row compaction while consumer runs fused GPU
                // `fvlmm_fused_stats_f32` (`W_inv` quadratic form + `[Py, V^-1 X]`
                // projections) + parallel Schur Wald stats + bounded TSV handoff.
                let producer_err = std::sync::OnceLock::<String>::new();
                let mut next_source_start = 0usize;
                let mut gpu_d_block = Vec::<f64>::with_capacity(exact_gpu_block_rows);
                let mut gpu_proj_block =
                    Vec::<f32>::with_capacity(exact_gpu_block_rows.saturating_mul(1 + p));
                let producer = |chunk: &mut SplmmApproxGpuChunk| -> bool {
                    if producer_err.get().is_some() || next_source_start >= n_snps {
                        chunk.rows_read = 0;
                        chunk.clear_kept();
                        return false;
                    }
                    let source_start = next_source_start;
                    let rows_here = exact_gpu_block_rows.min(n_snps - source_start);
                    let need_bytes = rows_here.saturating_mul(bytes_per_snp);
                    if chunk.raw_scratch.len() < need_bytes {
                        chunk.raw_scratch.resize(need_bytes, 0);
                    }
                    match reader.read_source_block(
                        source_start,
                        rows_here,
                        &mut chunk.raw_scratch[..need_bytes],
                    ) {
                        Ok(got) if got == rows_here => {}
                        Ok(got) => {
                            let _ = producer_err.set(format!(
                                "BED source block length mismatch: got {got}, expected {rows_here}"
                            ));
                            chunk.rows_read = 0;
                            chunk.clear_kept();
                            return false;
                        }
                        Err(err) => {
                            let _ = producer_err.set(err);
                            chunk.rows_read = 0;
                            chunk.clear_kept();
                            return false;
                        }
                    }
                    let block_sites = match source_bim
                        .as_mut()
                        .map(|bim| bim.read_range(source_start, source_start + rows_here))
                        .transpose()
                    {
                        Ok(sites) => sites,
                        Err(err) => {
                            let _ = producer_err.set(err);
                            chunk.rows_read = 0;
                            chunk.clear_kept();
                            return false;
                        }
                    };
                    let raw_slice = std::mem::take(&mut chunk.raw_scratch);
                    let pack_res = splmm_raw_qc_and_pack_for_gpu(
                        &raw_slice[..need_bytes],
                        source_start,
                        rows_here,
                        n_samples_full,
                        &scan_sample_idx,
                        scan_sample_identity,
                        excluded_sample_indices.as_deref(),
                        n,
                        maf_threshold,
                        max_missing_rate,
                        het_threshold,
                        snps_only,
                        &bimranges,
                        block_sites.as_deref(),
                        pool.as_ref(),
                        packed_stage_timing,
                        chunk,
                    );
                    chunk.raw_scratch = raw_slice;
                    if let Err(err) = pack_res {
                        let _ = producer_err.set(err);
                        chunk.rows_read = 0;
                        chunk.clear_kept();
                        return false;
                    }
                    next_source_start = source_start + rows_here;
                    if next_source_start >= n_snps {
                        if let Some(bim) = source_bim.as_mut() {
                            if let Err(err) = bim.ensure_exhausted(n_snps) {
                                let _ = producer_err.set(err);
                                return false;
                            }
                        }
                    }
                    next_source_start < n_snps
                };
                let consumer = |chunk: &mut SplmmApproxGpuChunk| -> Result<(), String> {
                    if let Some(err) = producer_err.get() {
                        return Err(err.clone());
                    }
                    if chunk.rows_read == 0 {
                        return Ok(());
                    }
                    raw_scan_timing.qc_secs += chunk.qc_secs;
                    raw_scan_timing.repack_secs += chunk.repack_secs;
                    if !chunk.source_rows.is_empty() {
                        let results = splmm_raw_eval_exact_gpu_chunk(
                            gpu_ctx,
                            rhs_u_sqrtw,
                            rhs_proj,
                            &chunk.raw_scratch,
                            chunk,
                            n_samples_full,
                            bytes_per_snp,
                            &scan_sample_idx,
                            scan_sample_identity,
                            &factor,
                            &mut exact_workspace,
                            exact_capacity,
                            &mut solve_workspace,
                            &x_design,
                            &null_state.x_design_col_major,
                            &score_f32,
                            sigma2,
                            &null_state.null_model.xt_w_x_chol,
                            p,
                            &decode_plan,
                            threads,
                            pool.as_ref(),
                            &mut gpu_d_block,
                            &mut gpu_proj_block,
                            &mut raw_scan_timing,
                            packed_stage_timing,
                            &mut gpu_ok_chunks,
                            &mut gpu_fallback_chunks,
                            &mut gpu_fallback_warned,
                        )?;
                        let sink_t0 = packed_stage_timing.then(Instant::now);
                        sink(SplmmRawTsvBlockPayload {
                            source_rows: std::mem::take(&mut chunk.source_rows),
                            alt_freq: std::mem::take(&mut chunk.alt_freq),
                            missing_rate: std::mem::take(&mut chunk.missing_rate),
                            results,
                        })?;
                        if let Some(t0) = sink_t0 {
                            raw_scan_timing.sink_secs += t0.elapsed().as_secs_f64();
                        }
                    }
                    let compute_end = chunk.source_start + chunk.rows_read;
                    if scan_progress_callback.is_some()
                        && (compute_end == n_snps || compute_end >= next_progress)
                    {
                        emit_progress_callback(
                            scan_progress_callback.as_ref(),
                            9,
                            compute_end,
                            n_snps.max(1),
                        )?;
                        while next_progress <= compute_end {
                            next_progress = next_progress.saturating_add(progress_step.max(1));
                            if next_progress == usize::MAX {
                                break;
                            }
                        }
                    }
                    Ok(())
                };
                crate::pipeline::run_double_buffer(
                    3,
                    || SplmmApproxGpuChunk::with_capacity(exact_gpu_block_rows, bytes_per_snp),
                    producer,
                    consumer,
                )?;
                if let Some(err) = producer_err.get() {
                    return Err(err.clone());
                }
            } else {
                let ws = exact_workspace
                    .as_mut()
                    .ok_or_else(|| "internal error: missing exact scan workspace".to_string())?;
                run_splmm_raw_bed_prefetch(
                    reader,
                    n_snps,
                    read_block_rows,
                    bytes_per_snp,
                    |source_start, rows_here, packed_block| {
                        for compute_offset in (0..rows_here).step_by(exact_capacity) {
                            let compute_rows = exact_capacity.min(rows_here - compute_offset);
                            let compute_start = source_start + compute_offset;
                            let compute_end = compute_start + compute_rows;
                            let packed_start = compute_offset * bytes_per_snp;
                            let packed_end = packed_start + compute_rows * bytes_per_snp;
                            let compute_block = &packed_block[packed_start..packed_end];
                            let block_sites = source_bim
                                .as_mut()
                                .map(|bim| bim.read_range(compute_start, compute_end))
                                .transpose()?;
                            splmm_raw_scan_exact_block_single_buffer(
                                &factor,
                                ws,
                                &mut solve_workspace,
                                &x_design,
                                &null_state.x_design_col_major,
                                &null_state.null_model.py,
                                &score_f32,
                                null_state.null_model.ypy,
                                null_state.null_model.df,
                                &null_state.null_model.xt_w_x_chol,
                                compute_block,
                                compute_start,
                                compute_rows,
                                n_samples_full,
                                &scan_sample_idx,
                                scan_sample_identity,
                                excluded_sample_indices.as_deref(),
                                maf_threshold,
                                max_missing_rate,
                                het_threshold,
                                snps_only,
                                &bimranges,
                                block_sites.as_deref(),
                                &decode_plan,
                                threads,
                                pool.as_ref(),
                                &mut raw_scan_timing,
                                packed_stage_timing,
                                sink,
                            )?;
                            if scan_progress_callback.is_some()
                                && (compute_end == n_snps || compute_end >= next_progress)
                            {
                                emit_progress_callback(
                                    scan_progress_callback.as_ref(),
                                    9,
                                    compute_end,
                                    n_snps.max(1),
                                )?;
                                while next_progress <= compute_end {
                                    next_progress =
                                        next_progress.saturating_add(progress_step.max(1));
                                    if next_progress == usize::MAX {
                                        break;
                                    }
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
                if let Some(bim) = source_bim.as_mut() {
                    bim.ensure_exhausted(n_snps)?;
                }
            }
            Ok(n_snps)
        },
    )?;
    let scan_exec_secs = tsv_timing.scan_compute_secs();
    let writer_wait_secs = tsv_timing.writer_wait_secs();
    if packed_stage_timing {
        let gpu_tag = crate::bed2bit_gpu::format_gpu_exec_tag(
            gpu_backend_tag.as_deref(),
            gpu_ok_chunks,
            gpu_fallback_chunks,
        );
        emit_splmm_packed_scan_timing_with_gpu(
            "exact-fused",
            &raw_scan_timing,
            scan_exec_secs,
            written_rows,
            n,
            p,
            threads.max(1),
            Some(gpu_tag.as_str()),
        );
    }
    if splmm_top_level_timing_enabled() {
        emit_splmm_null_scan_core_timing(
            "exact-fused",
            factor_load_secs,
            scan_prepare_secs,
            &tsv_timing,
            written_rows,
            n,
            p,
            threads.max(1),
        );
    }
    let total_secs = total_t0.elapsed().as_secs_f64();
    let null_scan_core_secs = factor_load_secs + scan_prepare_secs + scan_exec_secs;
    Ok((
        f64::NAN,
        null_state.null_info.v_inv_y.converged,
        null_state.null_info.v_inv_y.iters,
        null_state.null_info.v_inv_y.rel_res,
        null_state.null_info.v_inv_x.converged_all,
        null_state.null_info.v_inv_x.max_iters,
        null_state.null_info.v_inv_x.max_rel_res,
        0,
        0,
        written_rows,
        (
            input_prepare_secs,
            0.0,
            null_scan_core_secs,
            writer_wait_secs,
            0.0,
            0.0,
            total_secs,
        ),
        factor_nnz,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    prefix,
    y,
    lbd,
    out_tsv,
    sample_indices,
    sparse_jxgrm_path,
    sparse_sample_indices=None,
    maf_threshold=0.0,
    max_missing_rate=1.0,
    het_threshold=1.0,
    snps_only=false,
    bimranges=Vec::new(),
    threads=0,
    block_rows=4096,
    rhat_markers=SPLMM_DEFAULT_RHAT_MARKERS,
    rhat_seed=SPLMM_DEFAULT_RHAT_SEED,
    stage1_progress_callback=None,
    scan_progress_callback=None,
    progress_every=0,
    x_cov=None,
    memory_mb=None
))]
#[allow(clippy::too_many_arguments)]
pub fn splmm_assoc_pcg_bed_to_tsv_fused_approx<'py>(
    py: Python<'py>,
    prefix: String,
    y: PyReadonlyArray1<'py, f64>,
    lbd: f64,
    out_tsv: String,
    sample_indices: PyReadonlyArray1<'py, i64>,
    sparse_jxgrm_path: String,
    sparse_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    bimranges: Vec<(String, i64, i64)>,
    threads: usize,
    block_rows: usize,
    rhat_markers: usize,
    rhat_seed: u64,
    stage1_progress_callback: Option<Py<PyAny>>,
    scan_progress_callback: Option<Py<PyAny>>,
    progress_every: usize,
    x_cov: Option<PyReadonlyArray2<'py, f64>>,
    memory_mb: Option<f64>,
) -> PyResult<(
    f64,
    bool,
    usize,
    f64,
    bool,
    usize,
    f64,
    usize,
    usize,
    usize,
    (f64, f64, f64, f64, f64, f64, f64),
    usize,
)> {
    if !(lbd.is_finite() && lbd >= 0.0) {
        return Err(PyRuntimeError::new_err("lbd must be finite and >= 0"));
    }
    let _input_kind_override =
        crate::pgen::scoped_input_kind_override(&prefix).map_err(PyRuntimeError::new_err)?;
    let bed_prefix = normalize_plink_prefix_local(&prefix);
    let n_samples_full = read_fam(&bed_prefix)
        .map_err(PyRuntimeError::new_err)?
        .len();
    let scan_sample_idx =
        parse_index_vec_i64(sample_indices.as_slice()?, n_samples_full, "sample_indices")?;
    let sparse_sample_idx = if let Some(indices) = sparse_sample_indices {
        parse_index_vec_i64(indices.as_slice()?, n_samples_full, "sparse_sample_indices")?
    } else {
        scan_sample_idx.clone()
    };
    let y_vec = y.as_slice()?.to_vec();
    let (x_cov_owned, p_cov) = if let Some(x_cov) = x_cov {
        let x_arr = x_cov.as_array();
        let (xn, xp) = (x_arr.shape()[0], x_arr.shape()[1]);
        if xn != y_vec.len() {
            return Err(PyRuntimeError::new_err(format!(
                "x_cov row count mismatch: got {xn}, expected {}",
                y_vec.len()
            )));
        }
        let owned = match crate::stats_common::array_standard_slice(&x_cov) {
            Ok(slice) => slice.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&x_arr),
        };
        (Some(owned), xp)
    } else {
        (None, 0usize)
    };
    let regions = bimranges
        .into_iter()
        .map(|(chrom, start, end)| SplmmRawBimRange {
            chrom: splmm_raw_bim_chrom_norm(&chrom),
            start,
            end,
        })
        .collect::<Vec<_>>();
    let threads = threads.max(1);
    py.detach(move || {
        splmm_fused_approx_assoc_to_tsv(
            bed_prefix,
            y_vec,
            x_cov_owned,
            p_cov,
            lbd,
            out_tsv,
            scan_sample_idx,
            sparse_sample_idx,
            sparse_jxgrm_path,
            maf_threshold,
            max_missing_rate,
            het_threshold,
            snps_only,
            regions,
            threads,
            block_rows,
            rhat_markers,
            rhat_seed,
            stage1_progress_callback,
            scan_progress_callback,
            progress_every,
            memory_mb,
        )
    })
    .map_err(PyRuntimeError::new_err)
}

// ---------------------------------------------------------------------------
// gload::GenotypeMatrix adapter for SplmmPreparedInput
// ---------------------------------------------------------------------------
// Zero-copy bridge: lets existing code paths call functions that expect a
// UnifiedInput<G> without cloning the metadata vectors.  New modules should
// construct a UnifiedInput<BedMmapMatrix> or UnifiedInput<PackedBedMatrix>
// directly via gload::open_bed_mmap_unified() and pass that to
// block-decode helpers.  Long-term SplmmPreparedInput should be retired.

/// Build a GlobalStats from a SplmmPreparedInput (clones vectors once).
fn unified_stats_from_splmm_prepared(p: &SplmmPreparedInput) -> crate::gload::GlobalStats {
    let row_source_indices = p
        .row_source_indices
        .as_ref()
        .map(|idx| idx.as_ref().to_vec())
        .unwrap_or_else(|| (0..p.row_maf.len()).collect());
    crate::gload::GlobalStats {
        maf: p.row_maf.as_ref().to_vec(),
        miss: p.row_missing.as_ref().to_vec(),
        row_flip: p.row_flip.as_ref().to_vec(),
        row_source_indices,
        site_keep: Vec::new(),
        n_samples_full: p.n_samples_full,
        n_markers_total: 0,
        bytes_per_snp: p.bytes_per_snp,
    }
}

#[inline]
fn unified_input_from_splmm_prepared(
    prepared: &SplmmPreparedInput,
    mmap_window_mb: Option<usize>,
) -> Result<UnifiedInput<SplmmPreparedMatrixAdapter<'_>>, String> {
    let pgen_source = prepared.payload.is_none()
        && prepared
            .bed_prefix
            .as_deref()
            .is_some_and(crate::pgen::path_uses_pgen);
    let matrix = if pgen_source {
        let prefix = prepared
            .bed_prefix
            .as_deref()
            .ok_or_else(|| "SparseLMM PGEN stream is missing its source path".to_string())?;
        SplmmPreparedMatrixAdapter::PgenStream {
            reader: Mutex::new(PackedBedSourceReader::open(
                prefix,
                prepared.n_samples_full,
            )?),
            source_rows: Vec::new(),
            packed_rows: Vec::new(),
            span_scratch: Vec::new(),
            local_rows: Vec::new(),
            n_samples_full: prepared.n_samples_full,
            bytes_per_snp: prepared.bytes_per_snp,
        }
    } else if matches!(prepared.payload, Some(SplmmPreparedPayload::Resident(_))) {
        SplmmPreparedMatrixAdapter::Direct { inner: prepared }
    } else if let Some(window_mb) = mmap_window_mb.filter(|&v| v > 0) {
        if let Some(prefix) = prepared.bed_prefix.as_deref() {
            SplmmPreparedMatrixAdapter::Windowed {
                matrix: WindowedBedMatrix::open(prefix, window_mb)?,
            }
        } else {
            SplmmPreparedMatrixAdapter::Direct { inner: prepared }
        }
    } else {
        if prepared.payload.is_none() {
            return Err(
                "SparseLMM direct BED scan requires a resident BED payload; provide mmap_window_mb to use windowed scanning."
                    .to_string(),
            );
        }
        SplmmPreparedMatrixAdapter::Direct { inner: prepared }
    };
    Ok(UnifiedInput {
        matrix,
        stats: unified_stats_from_splmm_prepared(prepared),
    })
}

/// Wraps a SparseLMM prepared input as a [`GenotypeMatrix`].
enum SplmmPreparedMatrixAdapter<'a> {
    Direct {
        inner: &'a SplmmPreparedInput,
    },
    Windowed {
        matrix: WindowedBedMatrix,
    },
    PgenStream {
        reader: Mutex<PackedBedSourceReader>,
        source_rows: Vec<usize>,
        packed_rows: Vec<u8>,
        span_scratch: Vec<u8>,
        local_rows: Vec<usize>,
        n_samples_full: usize,
        bytes_per_snp: usize,
    },
}

impl GenotypeMatrix for SplmmPreparedMatrixAdapter<'_> {
    fn n_samples_full(&self) -> usize {
        match self {
            Self::Direct { inner } => inner.n_samples_full,
            Self::Windowed { matrix } => matrix.n_samples_full(),
            Self::PgenStream { n_samples_full, .. } => *n_samples_full,
        }
    }
    fn bytes_per_snp(&self) -> usize {
        match self {
            Self::Direct { inner } => inner.bytes_per_snp,
            Self::Windowed { matrix } => matrix.bytes_per_snp(),
            Self::PgenStream { bytes_per_snp, .. } => *bytes_per_snp,
        }
    }
    fn packed_flat(&self) -> &[u8] {
        match self {
            Self::Direct { inner } => inner
                .payload_bytes()
                .expect("direct SparseLMM matrix adapter requires resident BED payload"),
            Self::Windowed { matrix } => matrix.packed_flat(),
            Self::PgenStream { packed_rows, .. } => packed_rows.as_slice(),
        }
    }
    fn source_row_bytes(&self, source_idx: usize) -> &[u8] {
        match self {
            Self::Direct { inner } => {
                let offset = source_idx.saturating_mul(inner.bytes_per_snp);
                &inner
                    .payload_bytes()
                    .expect("direct SparseLMM matrix adapter requires resident BED payload")
                    [offset..][..inner.bytes_per_snp]
            }
            Self::Windowed { matrix } => matrix.source_row_bytes(source_idx),
            Self::PgenStream {
                source_rows,
                packed_rows,
                bytes_per_snp,
                ..
            } => source_rows
                .binary_search(&source_idx)
                .ok()
                .map_or(&[], |local_idx| {
                    let offset = local_idx * bytes_per_snp;
                    &packed_rows[offset..offset + bytes_per_snp]
                }),
        }
    }

    fn prepare_source_rows(
        &mut self,
        stats: &crate::gload::GlobalStats,
        row_start: usize,
        rows_here: usize,
    ) -> Result<(), String> {
        let Self::PgenStream {
            reader,
            source_rows,
            packed_rows,
            span_scratch,
            local_rows,
            bytes_per_snp,
            ..
        } = self
        else {
            return Ok(());
        };
        if rows_here == 0 {
            source_rows.clear();
            packed_rows.clear();
            local_rows.clear();
            return Ok(());
        }
        if row_start.checked_add(rows_here).is_none() || row_start + rows_here > stats.n_markers() {
            return Err("SparseLMM PGEN block is outside the prepared marker range".to_string());
        }
        let selected_source_rows = stats.row_source_slice(row_start, rows_here);
        if selected_source_rows
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
        {
            return Err(
                "SparseLMM PGEN prepared source rows must be strictly increasing".to_string(),
            );
        }
        let row_bytes = *bytes_per_snp;
        let packed_len = rows_here
            .checked_mul(row_bytes)
            .ok_or_else(|| "SparseLMM PGEN packed block size overflow".to_string())?;
        packed_rows.resize(packed_len, 0);
        source_rows.clear();
        source_rows.extend_from_slice(selected_source_rows);
        local_rows.clear();
        local_rows.extend(0..rows_here);
        let mut source = reader
            .lock()
            .map_err(|_| "SparseLMM PGEN reader lock is poisoned".to_string())?;
        let first_src = selected_source_rows[0];
        let last_src = selected_source_rows[rows_here - 1];
        let span_rows = last_src - first_src + 1;
        const MAX_SPAN_SCRATCH_BYTES: usize = 64 * 1024 * 1024;
        let span_bytes = span_rows.checked_mul(row_bytes);
        if span_rows == rows_here {
            if source.read_source_block(first_src, rows_here, &mut packed_rows[..packed_len])?
                != rows_here
            {
                return Err(format!(
                    "PGEN ended while reading SparseLMM scan rows [{first_src}..{})",
                    first_src + rows_here
                ));
            }
        } else if let Some(sb) = span_bytes
            .filter(|&sb| span_rows <= rows_here.saturating_mul(4) && sb <= MAX_SPAN_SCRATCH_BYTES)
        {
            span_scratch.resize(sb, 0);
            if source.read_source_block(first_src, span_rows, &mut span_scratch[..sb])? != span_rows
            {
                return Err(format!(
                    "PGEN ended while reading SparseLMM scan span [{first_src}..{})",
                    first_src + span_rows
                ));
            }
            for (local_idx, &source_idx) in selected_source_rows.iter().enumerate() {
                let src_off = (source_idx - first_src) * row_bytes;
                let dst_off = local_idx * row_bytes;
                packed_rows[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&span_scratch[src_off..src_off + row_bytes]);
            }
        } else {
            source.read_source_rows_sparse(selected_source_rows, &mut packed_rows[..packed_len])?;
        }
        Ok(())
    }

    fn decode_additive_block(
        &mut self,
        stats: &crate::gload::GlobalStats,
        row_start: usize,
        out: &mut [f32],
        sample_idx: &[usize],
        sample_identity: bool,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) -> Result<(), String> {
        if let Self::PgenStream { .. } = self {
            let cols = if sample_identity {
                stats.n_samples_full
            } else {
                sample_idx.len()
            };
            let rows_here = out.len().saturating_div(cols.max(1));
            self.prepare_source_rows(stats, row_start, rows_here)?;
        }
        match self {
            Self::Direct { inner } => {
                let payload = inner
                    .payload_bytes()
                    .expect("direct SparseLMM matrix adapter requires resident BED payload");
                let cols = if sample_identity {
                    stats.n_samples_full
                } else {
                    sample_idx.len()
                };
                let rows_here = out.len().saturating_div(cols.max(1));
                if rows_here == 0 {
                    return Ok(());
                }
                let code4_lut = &packed_byte_lut().code4;
                decode_mean_imputed_additive_packed_block_rows_f32(
                    payload,
                    stats.bytes_per_snp,
                    stats.n_samples_full,
                    stats.row_flip_slice(row_start, rows_here),
                    stats.row_maf_slice(row_start, rows_here),
                    sample_idx,
                    sample_identity,
                    Some(stats.row_source_slice(row_start, rows_here)),
                    0,
                    out,
                    code4_lut,
                    pool,
                )
            }
            Self::Windowed { matrix } => matrix.decode_additive_block(
                stats,
                row_start,
                out,
                sample_idx,
                sample_identity,
                pool,
            ),
            Self::PgenStream {
                packed_rows,
                local_rows,
                bytes_per_snp,
                ..
            } => {
                let cols = if sample_identity {
                    stats.n_samples_full
                } else {
                    sample_idx.len()
                };
                let rows_here = out.len().saturating_div(cols.max(1));
                if rows_here == 0 {
                    return Ok(());
                }
                if row_start.checked_add(rows_here).is_none()
                    || row_start + rows_here > stats.n_markers()
                {
                    return Err(
                        "SparseLMM PGEN block is outside the prepared marker range".to_string()
                    );
                }
                decode_mean_imputed_additive_packed_block_rows_f32(
                    packed_rows,
                    *bytes_per_snp,
                    stats.n_samples_full,
                    stats.row_flip_slice(row_start, rows_here),
                    stats.row_maf_slice(row_start, rows_here),
                    sample_idx,
                    sample_identity,
                    Some(local_rows.as_slice()),
                    0,
                    out,
                    &packed_byte_lut().code4,
                    pool,
                )
            }
        }
    }
}

/// Dense SNP-major matrix adapter for exact SparseLMM scans.
///
/// This is intentionally additive-only and exists purely as a thin wrapper so
/// Python-facing APIs can reuse the exact sparse-factor scan core on arbitrary
/// dense floating-point matrices without routing through BED decode.
struct DenseRowMajorF32Matrix {
    data: Vec<f32>,
    n_rows: usize,
    n_cols: usize,
}

impl DenseRowMajorF32Matrix {
    #[inline]
    fn row_slice(&self, row_idx: usize) -> &[f32] {
        let start = row_idx.saturating_mul(self.n_cols);
        &self.data[start..start + self.n_cols]
    }
}

impl GenotypeMatrix for DenseRowMajorF32Matrix {
    fn n_samples_full(&self) -> usize {
        self.n_cols
    }

    fn bytes_per_snp(&self) -> usize {
        0usize
    }

    fn packed_flat(&self) -> &[u8] {
        &[]
    }

    fn source_row_bytes(&self, _source_idx: usize) -> &[u8] {
        &[]
    }

    fn decode_additive_block(
        &mut self,
        _stats: &GlobalStats,
        row_start: usize,
        out: &mut [f32],
        sample_idx: &[usize],
        sample_identity: bool,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) -> Result<(), String> {
        let cols = if sample_identity {
            self.n_cols
        } else {
            sample_idx.len()
        };
        let rows_here = out.len().saturating_div(cols.max(1));
        if rows_here == 0 {
            return Ok(());
        }
        if row_start.saturating_add(rows_here) > self.n_rows {
            return Err(format!(
                "Dense SparseLMM block out of bounds: row_start={row_start}, rows_here={rows_here}, n_rows={}",
                self.n_rows
            ));
        }
        if sample_identity {
            let mut run_copy = || {
                out.par_chunks_mut(cols)
                    .enumerate()
                    .for_each(|(local_row, dst)| {
                        dst.copy_from_slice(self.row_slice(row_start + local_row))
                    });
            };
            if let Some(tp) = pool {
                tp.install(run_copy);
            } else {
                run_copy();
            }
            return Ok(());
        }
        if sample_idx.iter().any(|&idx| idx >= self.n_cols) {
            return Err(format!(
                "Dense SparseLMM sample index exceeds matrix width: n_cols={}",
                self.n_cols
            ));
        }
        let mut run_gather = || {
            out.par_chunks_mut(cols)
                .enumerate()
                .for_each(|(local_row, dst)| {
                    let src = self.row_slice(row_start + local_row);
                    for (j, &sample_col) in sample_idx.iter().enumerate() {
                        dst[j] = src[sample_col];
                    }
                });
        };
        if let Some(tp) = pool {
            tp.install(run_gather);
        } else {
            run_gather();
        }
        Ok(())
    }
}

#[pyfunction]
#[pyo3(signature = (
    g,
    y,
    lbd,
    sparse_jxgrm_path,
    x_cov=None,
    sparse_sample_indices=None,
    threads=0,
    block_rows=0
))]
pub fn splmm_assoc_pcg_dense_f32<'py>(
    py: Python<'py>,
    g: PyReadonlyArray2<'py, f32>,
    y: PyReadonlyArray1<'py, f64>,
    lbd: f64,
    sparse_jxgrm_path: String,
    x_cov: Option<PyReadonlyArray2<'py, f64>>,
    sparse_sample_indices: Option<PyReadonlyArray1<'py, i64>>,
    threads: usize,
    block_rows: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if !(lbd.is_finite() && lbd >= 0.0) {
        return Err(PyRuntimeError::new_err("lbd must be finite and >= 0"));
    }

    let g_arr = g.as_array();
    if g_arr.ndim() != 2 {
        return Err(PyRuntimeError::new_err("g must be 2D SNP-major (m, n)"));
    }
    let (m, n) = (g_arr.shape()[0], g_arr.shape()[1]);
    if n == 0 || m == 0 {
        return Err(PyRuntimeError::new_err(
            "g must have positive shape (m > 0, n > 0)",
        ));
    }

    let y_vec = y.as_slice()?.to_vec();
    if y_vec.len() != n {
        return Err(PyRuntimeError::new_err(format!(
            "Dense SparseLMM requires len(y) to equal g.shape[1], got len(y)={} and n={n}",
            y_vec.len()
        )));
    }

    let (x_cov_owned, p_cov) = if let Some(x_cov) = &x_cov {
        let x_arr = x_cov.as_array();
        if x_arr.ndim() != 2 {
            return Err(PyRuntimeError::new_err("x_cov must be 2D (n, p_cov)"));
        }
        let (xn, xp) = (x_arr.shape()[0], x_arr.shape()[1]);
        if xn != n {
            return Err(PyRuntimeError::new_err(format!(
                "x_cov row count mismatch: got {xn}, expected {n}"
            )));
        }
        let owned = match crate::stats_common::array_standard_slice(&x_cov) {
            Ok(s) => s.to_vec(),
            Err(_) => crate::stats_common::copy_array_standard_layout(&x_arr),
        };
        (Some(owned), xp)
    } else {
        (None, 0usize)
    };
    let x_design = build_design_with_intercept(x_cov_owned.as_deref(), n, p_cov);
    let p = p_cov + 1;
    if n <= p {
        return Err(PyRuntimeError::new_err(format!(
            "Dense SparseLMM requires n > p, got n={n}, p={p}"
        )));
    }

    let g_owned = match crate::stats_common::array_standard_slice(&g) {
        Ok(s) => s.to_vec(),
        Err(_) => crate::stats_common::copy_array_standard_layout(&g_arr),
    };

    let sparse_n =
        sparse_jxgrm_header_n_samples(&sparse_jxgrm_path).map_err(PyRuntimeError::new_err)?;
    let sparse_factor_sample_idx = parse_optional_index_array(
        sparse_sample_indices.as_ref(),
        sparse_n,
        "sparse_sample_indices",
    )?;
    let sparse_expected_n = sparse_factor_sample_idx
        .as_ref()
        .map(|idx| idx.len())
        .unwrap_or(n);
    if sparse_expected_n != n {
        return Err(PyRuntimeError::new_err(format!(
            "Dense SparseLMM scan requires factor subset n to match g/y n; factor_n={}, y_n={n}",
            sparse_expected_n
        )));
    }

    let threads_use = threads.max(1);
    let scan_sample_idx: Vec<usize> = (0..n).collect();
    let row_source_indices: Vec<usize> = (0..m).collect();
    let row_zeros_f32 = vec![0.0_f32; m];
    let row_false = vec![false; m];
    let g_stats = GlobalStats {
        maf: row_zeros_f32.clone(),
        miss: row_zeros_f32,
        row_flip: row_false,
        row_source_indices,
        site_keep: Vec::new(),
        n_samples_full: n,
        n_markers_total: m,
        bytes_per_snp: 0usize,
    };

    let out = py
        .detach(move || {
            let factor = sparse_splmm_load_factor(
                "",
                Some(&sparse_jxgrm_path),
                sparse_expected_n,
                sparse_factor_sample_idx
                    .as_deref()
                    .unwrap_or(scan_sample_idx.as_slice()),
                lbd,
                threads_use,
                None,
            )?;

            let mut solve_workspace = factor.make_solve_workspace(p.max(1))?;
            let null_state = build_sparse_splmm_null_state(
                &factor,
                x_design.as_slice(),
                y_vec.as_slice(),
                &mut solve_workspace,
                None,
            )?;

            let mut input = UnifiedInput {
                matrix: DenseRowMajorF32Matrix {
                    data: g_owned,
                    n_rows: m,
                    n_cols: n,
                },
                stats: g_stats,
            };
            let mut out = vec![0.0_f64; m.saturating_mul(3)];
            let mut sink = |row_start: usize, rows_here: usize, block: &[f64]| {
                out[row_start * 3..][..rows_here * 3].copy_from_slice(block);
                Ok(())
            };
            exact_scan_blocks_core(
                &factor,
                &mut input,
                x_design.as_slice(),
                null_state.x_design_col_major.as_slice(),
                null_state.null_model.py.as_slice(),
                null_state.null_model.ypy,
                null_state.null_model.df,
                null_state.null_model.xt_w_x_chol.as_slice(),
                scan_sample_idx.as_slice(),
                PackedGeneticModel::Add,
                threads_use,
                block_rows,
                None,
                0usize,
                9usize,
                0usize,
                0usize,
                &mut solve_workspace,
                &mut sink,
            )?;
            Ok::<Vec<f64>, String>(out)
        })
        .map_err(PyRuntimeError::new_err)?;

    let out_arr = numpy::ndarray::Array2::from_shape_vec((m, 3), out)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, out_arr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cholesky::sparse_cholesky_analyze_jxgrm_csc;
    use crate::spgrm::SparseGrmCsc;
    use crate::splmm_approx::ResidualizedApproxScanModel;

    fn assert_close(lhs: &[f64], rhs: &[f64], tol: f64) {
        assert_eq!(lhs.len(), rhs.len());
        for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            if a.is_nan() || b.is_nan() {
                assert!(
                    a.is_nan() && b.is_nan(),
                    "mismatch at {idx}: lhs={a:?}, rhs={b:?}"
                );
            } else {
                assert!(
                    (a - b).abs() <= tol,
                    "mismatch at {idx}: lhs={a:.12e}, rhs={b:.12e}, diff={:.12e}, tol={tol:.12e}",
                    (a - b).abs()
                );
            }
        }
    }

    #[test]
    fn raw_tsv_parallel_formatting_preserves_serial_bytes_and_row_order() {
        let rows = 1201usize;
        let sites = (0..rows)
            .map(|row| crate::gfcore::SiteInfo {
                chrom: "1".to_string(),
                pos: row as i32 + 1,
                snp: format!("rs{row}"),
                ref_allele: "A".to_string(),
                alt_allele: "G".to_string(),
            })
            .collect::<Vec<_>>();
        let alt_freq = (0..rows)
            .map(|row| 0.1_f32 + (row % 401) as f32 / 1000.0)
            .collect::<Vec<_>>();
        let missing_rate = (0..rows)
            .map(|row| (row % 17) as f32 / 1000.0)
            .collect::<Vec<_>>();
        let results = (0..rows)
            .flat_map(|row| {
                let value = row as f64 / 1000.0;
                [value, value + 0.25, value + 0.5]
            })
            .collect::<Vec<_>>();

        let serial = format_splmm_raw_tsv_block(
            &sites,
            &alt_freq,
            &missing_rate,
            &results,
            splmm_model_key(PackedGeneticModel::Add),
            1,
            None,
        )
        .expect("format raw TSV block serially")
        .concat();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("build test TSV formatter pool");
        let parallel = format_splmm_raw_tsv_block(
            &sites,
            &alt_freq,
            &missing_rate,
            &results,
            splmm_model_key(PackedGeneticModel::Add),
            3,
            Some(&pool),
        )
        .expect("format raw TSV block in parallel")
        .concat();

        assert_eq!(parallel, serial);
        assert_eq!(parallel.lines().count(), rows);
        assert!(parallel.lines().next().unwrap().contains("\trs0\t"));
        assert!(parallel
            .lines()
            .last()
            .unwrap()
            .contains(&format!("\trs{}\t", rows - 1)));
    }

    fn pack_plink_codes(codes: &[u8]) -> Vec<u8> {
        let mut row = vec![0u8; codes.len().div_ceil(4)];
        for (sample_idx, &code) in codes.iter().enumerate() {
            row[sample_idx >> 2] |= (code & 0b11) << ((sample_idx & 3) * 2);
        }
        row
    }

    #[test]
    fn splmm_raw_parallel_qc_matches_serial_counts_and_keeps_source_order() {
        let codes = [
            [0b00, 0b10, 0b11, 0b00],
            [0b10, 0b10, 0b00, 0b11],
            [0b01, 0b01, 0b11, 0b00],
            [0b00, 0b10, 0b11, 0b00],
        ];
        let packed_rows = codes.map(|row| pack_plink_codes(&row));
        let packed_block = packed_rows.concat();
        let sample_indices = [0usize, 1, 2, 3];
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(3)
                .build()
                .expect("build test QC pool"),
        );
        let observed = splmm_raw_qc_block_parallel(
            &packed_block,
            packed_rows.len(),
            4,
            &sample_indices,
            true,
            None,
            sample_indices.len(),
            0.1,
            0.25,
            1.0,
            false,
            &[],
            None,
            Some(&pool),
        );

        let kept_rows = observed
            .iter()
            .enumerate()
            .filter_map(|(row, qc)| qc.map(|_| row))
            .collect::<Vec<_>>();
        assert_eq!(kept_rows, vec![0, 1, 3]);
        for (row, qc) in observed.iter().enumerate() {
            let (missing, het, hom_alt) = count_packed_row_counts(&packed_rows[row], 4);
            let expected = evaluate_packed_snp_qc(missing, het, hom_alt, 4, 0.1, 0.25, 1.0);
            assert_eq!(qc.is_some(), expected.keep, "QC keep mismatch at row {row}");
            if let Some(qc) = qc {
                assert_eq!(qc.alt_freq, expected.alt_freq, "AF mismatch at row {row}");
                assert_eq!(
                    qc.missing_rate, expected.missing_rate,
                    "missingness mismatch at row {row}"
                );
            }
        }
    }

    fn write_fixed_pgen(prefix: &std::path::Path, bed_rows: &[Vec<u8>], n_samples: usize) {
        let bytes_per_variant = n_samples.div_ceil(4);
        let mut pgen = vec![0x6c, 0x1b, 0x02];
        pgen.extend_from_slice(&(bed_rows.len() as u32).to_le_bytes());
        pgen.extend_from_slice(&(n_samples as u32).to_le_bytes());
        pgen.push(0); // fixed hard-call storage
        for bed_row in bed_rows {
            assert_eq!(bed_row.len(), bytes_per_variant);
            let mut category_row = vec![0u8; bytes_per_variant];
            for sample_idx in 0..n_samples {
                let bed_code = (bed_row[sample_idx >> 2] >> ((sample_idx & 3) * 2)) & 3;
                let category = match bed_code {
                    0b00 => 0b00,
                    0b10 => 0b01,
                    0b11 => 0b10,
                    0b01 => 0b11,
                    _ => unreachable!(),
                };
                category_row[sample_idx >> 2] |= category << ((sample_idx & 3) * 2);
            }
            pgen.extend_from_slice(&category_row);
        }
        std::fs::write(prefix.with_extension("pgen"), pgen).unwrap();
        std::fs::write(
            prefix.with_extension("psam"),
            format!(
                "#FID IID\n{}",
                (0..n_samples)
                    .map(|i| format!("F{i} I{i}\n"))
                    .collect::<String>()
            ),
        )
        .unwrap();
        std::fs::write(
            prefix.with_extension("pvar"),
            format!(
                "#CHROM POS ID REF ALT\n{}",
                (0..bed_rows.len())
                    .map(|i| format!("1 {} v{} A C\n", i + 1, i + 1))
                    .collect::<String>()
            ),
        )
        .unwrap();
    }

    #[test]
    fn raw_writer_finish_timing_excludes_scan_producer_time() {
        use std::fs;
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("janusx_splmm_writer_timing_{stamp}"));
        fs::create_dir_all(&dir).expect("create temporary output directory");
        let prefix = dir.join("tiny");
        fs::write(prefix.with_extension("bim"), "1 rs1 0 10 A G\n").expect("write BIM");
        fs::write(
            prefix.with_extension("fam"),
            "f1 s1 0 0 1 -9\nf2 s2 0 0 1 -9\nf3 s3 0 0 1 -9\nf4 s4 0 0 1 -9\n",
        )
        .expect("write FAM");
        let mut bed = vec![0x6c, 0x1b, 0x01];
        bed.extend(pack_plink_codes(&[0b00, 0b10, 0b01, 0b11]));
        fs::write(prefix.with_extension("bed"), bed).expect("write BED");

        let output = dir.join("assoc.tsv");
        let (_, rows, timing) = run_splmm_raw_bed_tsv_writer(
            output.to_str().unwrap(),
            prefix.to_str().unwrap(),
            PackedGeneticModel::Add,
            None,
            1,
            |sink| {
                std::thread::sleep(Duration::from_millis(80));
                sink(SplmmRawTsvBlockPayload {
                    source_rows: vec![0],
                    alt_freq: vec![0.5],
                    missing_rate: vec![0.0],
                    results: vec![0.1, 0.2, 0.4],
                })?;
                Ok(1usize)
            },
        )
        .expect("write raw TSV and capture phase timings");

        assert_eq!(rows, 1);
        assert!(
            timing.total_wall_secs + 1e-6 >= timing.producer_secs + timing.finish_secs,
            "total wall time must cover the producer and writer tail: {timing:?}"
        );
        assert!(
            timing.producer_secs >= 0.07,
            "producer timing lost its delay: {timing:?}"
        );
        assert!(timing.total_wall_secs >= timing.producer_secs);
        assert!(timing.scan_compute_secs() >= 0.07);
        fs::remove_dir_all(dir).expect("remove temporary output directory");
    }

    #[test]
    fn raw_candidate_sampling_skips_bim_and_is_deterministic_without_static_filters() {
        let first =
            splmm_raw_static_candidate_rows("missing-prefix", 100, 20, 17, false, &[]).unwrap();
        let second =
            splmm_raw_static_candidate_rows("missing-prefix", 100, 20, 17, false, &[]).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.1, 100);
        assert_eq!(first.0.len(), 20);
        assert!(first.0.iter().all(|&row| row < 100));
        assert_eq!(
            first
                .0
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            20
        );
    }

    #[test]
    fn gamma_fallback_sampling_is_uniform_without_replacement() {
        let first = choose_rhat_rows_uniform(100, 20, 117);
        let second = choose_rhat_rows_uniform(100, 20, 117);
        assert_eq!(first, second);
        assert_eq!(first.len(), 20);
        assert_eq!(
            first
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            20
        );
        assert!(first.iter().all(|&row| row < 100));
        assert_eq!(choose_rhat_rows_uniform(4, 10, 117).len(), 4);
        assert!(choose_rhat_rows_uniform(4, 0, 117).is_empty());
    }

    #[test]
    fn raw_gamma_candidates_map_to_qc_rows_in_the_same_source_order() {
        let candidate_source_rows = [8usize, 1, 5, 2, 9];
        let prepared_source_rows = [2usize, 5, 8];
        let prepared_rows = splmm_prepared_rows_for_source_candidates(
            Some(&prepared_source_rows),
            prepared_source_rows.len(),
            &candidate_source_rows,
            3,
        );

        // The legacy route must use the same candidate order as the fused
        // reader, after implicitly filtering candidates that fail QC.
        assert_eq!(prepared_rows, vec![2, 1, 0]);
        assert_eq!(
            prepared_rows
                .iter()
                .map(|&row| prepared_source_rows[row])
                .collect::<Vec<_>>(),
            vec![8, 5, 2]
        );
    }

    #[test]
    fn splmm_approx_metadata_gamma_uses_the_fused_candidate_sequence() {
        use crate::gfreader::prepare_bed_logic_meta_owned_for_stats_samples;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_splmm_approx_gamma_candidates_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("tiny");
        let prefix_str = prefix.to_string_lossy().into_owned();
        std::fs::write(
            prefix.with_extension("fam"),
            "F1 I1 0 0 1 1\nF1 I2 0 0 1 1\nF1 I3 0 0 1 1\nF1 I4 0 0 1 1\n",
        )
        .unwrap();
        let codes = [
            [0b00, 0b10, 0b11, 0b00],
            [0b10, 0b10, 0b00, 0b11],
            [0b01, 0b01, 0b11, 0b00],
            [0b00, 0b10, 0b11, 0b00],
        ];
        let packed_rows = codes.map(|row| pack_plink_codes(&row));
        let mut bed = vec![0x6c, 0x1b, 0x01];
        for row in &packed_rows {
            bed.extend_from_slice(row);
        }
        std::fs::write(prefix.with_extension("bed"), bed).unwrap();
        std::fs::write(
            prefix.with_extension("bim"),
            (0..codes.len())
                .map(|idx| format!("1 rs{idx} 0 {} A G\n", idx + 1))
                .collect::<String>(),
        )
        .unwrap();

        let sample_idx = [0usize, 1, 2, 3];
        let maf_threshold = 0.1_f32;
        let max_missing_rate = 0.25_f32;
        let het_threshold = 1.0_f32;
        let meta = prepare_bed_logic_meta_owned_for_stats_samples(
            &prefix_str,
            maf_threshold,
            max_missing_rate,
            het_threshold,
            false,
            Some(&sample_idx),
            false,
        )
        .unwrap();
        let bed_bytes = std::fs::read(prefix.with_extension("bed")).unwrap();
        let scan_prepared = SplmmPreparedInput {
            bed_prefix: Some(prefix_str.clone()),
            payload: Some(SplmmPreparedPayload::Packed(Arc::from(&bed_bytes[3..]))),
            n_samples_full: sample_idx.len(),
            bytes_per_snp: meta.bytes_per_snp,
            row_flip: Arc::from(meta.row_flip),
            row_maf: Arc::from(meta.maf),
            row_missing: Arc::from(meta.missing_rate),
            row_source_indices: Some(Arc::from(meta.row_source_indices)),
        };

        let requested = 2usize;
        let seed = 20261019_u64;
        let prepared_rows =
            splmm_approx_gamma_candidate_rows(&scan_prepared, requested, seed, false, &[])
                .unwrap()
                .expect("candidate metadata should be available");
        let (candidate_source_rows, _) = splmm_raw_static_candidate_rows(
            &prefix_str,
            codes.len(),
            codes.len(),
            seed,
            false,
            &[],
        )
        .unwrap();
        let prepared_source_rows = scan_prepared.row_source_indices.as_deref().unwrap();
        let expected_source_rows = candidate_source_rows
            .into_iter()
            .filter(|source_row| prepared_source_rows.contains(source_row))
            .take(requested)
            .collect::<Vec<_>>();
        assert_eq!(
            prepared_rows
                .iter()
                .map(|&row| prepared_source_rows[row])
                .collect::<Vec<_>>(),
            expected_source_rows
        );

        let x_design = vec![1.0_f64; sample_idx.len()];
        let y = [1.0_f64, -0.5, 0.25, 2.0];
        let fit = build_residualized_approx_scan_null_from_lambda_and_factor(
            make_diag_factor(&[1.0_f64; 4]),
            &x_design,
            &y,
            0.7,
        )
        .unwrap();
        let mut reader = PackedBedSourceReader::open(&prefix_str, sample_idx.len()).unwrap();
        let raw_gamma = splmm_raw_estimate_gamma(
            &mut reader,
            &prefix_str,
            &fit,
            &x_design,
            &sample_idx,
            true,
            None,
            sample_idx.len(),
            maf_threshold,
            max_missing_rate,
            het_threshold,
            requested,
            seed,
            false,
            &[],
            1,
            None,
            None,
        )
        .unwrap();
        let prepared_markers = decode_rhat_markers_col_major(
            &scan_prepared,
            &sample_idx,
            PackedGeneticModel::Add,
            &prepared_rows,
            None,
            8,
            requested,
            None,
        )
        .unwrap();
        let (prepared_gamma, prepared_used) = fit
            .estimate_gamma_from_markers(
                &x_design,
                &prepared_markers,
                prepared_rows.len(),
                requested,
            )
            .unwrap();
        assert_eq!(raw_gamma.n_qc_valid, prepared_rows.len());
        assert_eq!(raw_gamma.n_used, prepared_used);
        assert!((raw_gamma.gamma - prepared_gamma).abs() <= 1e-12);

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn raw_gamma_no_valid_markers_requests_legacy_fallback() {
        let error = "SparseLMM residualized approx gamma estimation found no valid sampled markers";
        assert_eq!(
            splmm_raw_gamma_error(error.to_string()),
            format!("SPLMM_FUSED_FALLBACK: {error}")
        );
        assert_eq!(
            splmm_raw_gamma_error("marker matrix length mismatch".to_string()),
            "marker matrix length mismatch"
        );
    }

    #[test]
    fn fused_approx_assoc_block_matches_residualized_reference() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_splmm_fused_assoc_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("tiny");
        std::fs::write(
            prefix.with_extension("fam"),
            "F1 I1 0 0 1 1\nF1 I2 0 0 1 1\nF1 I3 0 0 1 1\nF1 I4 0 0 1 1\n",
        )
        .unwrap();
        let codes = [
            [0b00, 0b10, 0b11, 0b00],
            [0b10, 0b10, 0b00, 0b11],
            [0b01, 0b01, 0b11, 0b00],
            [0b00, 0b10, 0b11, 0b00],
        ];
        let packed_rows = codes.map(|row| pack_plink_codes(&row));
        let mut bed = vec![0x6c, 0x1b, 0x01];
        for row in packed_rows.iter() {
            bed.extend_from_slice(row);
        }
        std::fs::write(prefix.with_extension("bed"), bed).unwrap();

        let reader = PackedBedSourceReader::open(prefix.to_str().unwrap(), 4).unwrap();
        let sample_indices = [0usize, 1, 2, 3];
        let x_design = [1.0_f64; 4];
        let a_vec = [0.6_f64, -0.4, 0.1, -0.3];
        let model = ResidualizedApproxScanModel::from_a_vec(&x_design, &a_vec, 0.85).unwrap();
        let score_f32 = cast_f64_slice_to_f32(model.score_vec()).unwrap();
        let decode_plan = AdditiveDecodePlan::from_sample_indices(4, &sample_indices);
        let block = splmm_raw_process_assoc_block_single_buffer(
            &packed_rows.concat(),
            0,
            packed_rows.len(),
            4,
            &sample_indices,
            true,
            None,
            sample_indices.len(),
            0.1,
            0.25,
            1.0,
            false,
            &[],
            None,
            &model,
            &score_f32,
            None,
            &packed_byte_lut().code4,
            &decode_plan,
            None,
            &mut SplmmPackedScanTiming::default(),
            false,
        )
        .unwrap();

        assert_eq!(block.source_rows, vec![0, 1, 3]);
        let mut expected_results = Vec::new();
        let mut expected_af = Vec::new();
        let mut expected_missing = Vec::new();
        for source_idx in block.source_rows.iter().copied() {
            let (missing, het, hom_alt) = count_packed_row_counts(&packed_rows[source_idx], 4);
            let qc = evaluate_packed_snp_qc(missing, het, hom_alt, 4, 0.1, 0.25, 1.0);
            assert!(qc.keep);
            expected_af.push(qc.alt_freq);
            expected_missing.push(qc.missing_rate);
            let mut genotype = vec![0.0_f64; 4];
            decode_packed_row_model_enum_into_f64(
                &packed_rows[source_idx],
                qc.row_flip,
                qc.alt_freq,
                4,
                PackedGeneticModel::Add,
                true,
                None,
                None,
                &mut genotype,
            );
            let expected = model.assoc_from_marker(&genotype).unwrap();
            expected_results.extend_from_slice(&[expected.0, expected.1, expected.2]);
        }
        assert_eq!(block.alt_freq, expected_af);
        assert_eq!(block.missing_rate, expected_missing);
        assert_close(&block.results, &expected_results, 2e-6);

        let x_design_cov = vec![
            1.0_f64, -1.0, // sample 0
            1.0, 0.0, // sample 1
            1.0, 1.0, // sample 2
            1.0, 2.0, // sample 3
        ];
        let model_cov =
            ResidualizedApproxScanModel::from_a_vec(&x_design_cov, &a_vec, 0.85).unwrap();
        let score_cov_f32 = cast_f64_slice_to_f32(model_cov.score_vec()).unwrap();
        let x_design_cov_f32 = cast_f64_slice_to_f32(&x_design_cov).unwrap();
        let cov_block = splmm_raw_process_assoc_block_single_buffer(
            &packed_rows.concat(),
            0,
            packed_rows.len(),
            4,
            &sample_indices,
            true,
            None,
            sample_indices.len(),
            0.1,
            0.25,
            1.0,
            false,
            &[],
            None,
            &model_cov,
            &score_cov_f32,
            Some(&x_design_cov_f32),
            &packed_byte_lut().code4,
            &decode_plan,
            None,
            &mut SplmmPackedScanTiming::default(),
            false,
        )
        .unwrap();
        assert_eq!(cov_block.source_rows, block.source_rows);
        assert_eq!(cov_block.alt_freq, block.alt_freq);
        assert_eq!(cov_block.missing_rate, block.missing_rate);
        let mut expected_cov_results = Vec::new();
        for source_idx in cov_block.source_rows.iter().copied() {
            let (missing, het, hom_alt) = count_packed_row_counts(&packed_rows[source_idx], 4);
            let qc = evaluate_packed_snp_qc(missing, het, hom_alt, 4, 0.1, 0.25, 1.0);
            assert!(qc.keep);
            let mut genotype = vec![0.0_f64; 4];
            decode_packed_row_model_enum_into_f64(
                &packed_rows[source_idx],
                qc.row_flip,
                qc.alt_freq,
                4,
                PackedGeneticModel::Add,
                true,
                None,
                None,
                &mut genotype,
            );
            let expected = model_cov.assoc_from_marker(&genotype).unwrap();
            expected_cov_results.extend_from_slice(&[expected.0, expected.1, expected.2]);
        }
        assert_close(&cov_block.results, &expected_cov_results, 2e-6);

        drop(reader);
        let prefetched_reader = PackedBedSourceReader::open(prefix.to_str().unwrap(), 4).unwrap();
        let mut observed_blocks = Vec::<(usize, usize, Vec<u8>)>::new();
        let scanned = run_splmm_raw_bed_prefetch(
            prefetched_reader,
            packed_rows.len(),
            3,
            1,
            |source_start, rows, packed| {
                observed_blocks.push((source_start, rows, packed[..rows].to_vec()));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(scanned, packed_rows.len());
        assert_eq!(
            observed_blocks
                .iter()
                .map(|(source_start, rows, _)| (*source_start, *rows))
                .collect::<Vec<_>>(),
            vec![(0, 3), (3, 1)]
        );
        let observed_bed = observed_blocks
            .into_iter()
            .flat_map(|(_, _, packed)| packed)
            .collect::<Vec<_>>();
        assert_eq!(observed_bed, packed_rows.concat());

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fused_intercept_dot_sum_sumsq_matches_separate_reductions() {
        for n in [0usize, 1, 3, 4, 5, 8, 9, 17] {
            let genotype = (0..n)
                .map(|idx| match idx % 6 {
                    0 => 0.0_f32,
                    1 => 1.0_f32,
                    2 => 2.0_f32,
                    3 => 0.6666667_f32,
                    4 => 1.3333333_f32,
                    _ => 0.0_f32,
                })
                .collect::<Vec<_>>();
            let score = (0..n)
                .map(|idx| (idx as f32 * 0.17_f32).sin())
                .collect::<Vec<_>>();
            let expected_dot = crate::he::dot_sum_intercept_f32_row(&genotype, &score);
            let expected_sumsq = additive_row_sumsq_f64(&genotype);
            let observed = crate::he::dot_sum_sumsq_intercept_f32_row(&genotype, &score);
            assert_eq!(observed.0.to_bits(), expected_dot.0.to_bits(), "n={n}");
            assert_eq!(observed.1.to_bits(), expected_dot.1.to_bits(), "n={n}");
            assert_eq!(observed.2.to_bits(), expected_sumsq.to_bits(), "n={n}");
        }
    }

    #[test]
    fn fused_exact_assoc_block_matches_exact_reference_with_subset_and_qc_boundaries() {
        let codes = [
            [0b00, 0b10, 0b11, 0b00, 0b10],
            [0b00, 0b11, 0b00, 0b10, 0b11],
            [0b01, 0b01, 0b11, 0b00, 0b00],
            [0b00, 0b00, 0b00, 0b00, 0b00],
            [0b01, 0b10, 0b01, 0b01, 0b00],
        ];
        let packed_rows = codes.map(|row| pack_plink_codes(&row));
        let packed_block = packed_rows.concat();
        let sample_indices = [0usize, 2, 3, 4];
        let excluded = precompute_excluded_sample_indices(5, &sample_indices);
        let decode_plan = AdditiveDecodePlan::from_sample_indices(5, &sample_indices);
        let n = sample_indices.len();
        let x_design = vec![
            1.0_f64, -1.0, // sample 0
            1.0, 0.5, // sample 2
            1.0, 1.5, // sample 3
            1.0, 2.0, // sample 4
        ];
        let p = 2usize;
        let x_design_col_major = row_major_to_col_major_f64(&x_design, n, p).unwrap();
        let py = [0.4_f64, -0.7, 0.2, 0.8];
        let ypy = 2.3_f64;
        let df = 2.0_f64;
        let factor = make_diag_factor(&[1.0_f64, 1.5, 2.0, 3.0]);
        let xt_w_x_chol = compute_xt_v_inv_x_chol(&factor, &x_design, n, p);
        let score_f32 = cast_f64_slice_to_f32(&py).unwrap();
        let mut solve_workspace = factor.make_solve_workspace(2).unwrap();
        let mut exact_workspace =
            ExactScanBlockWorkspace::new(&factor, n, p, 2, 1, &xt_w_x_chol).unwrap();
        let mut payloads = Vec::<SplmmRawTsvBlockPayload>::new();
        let mut sink = |payload| {
            payloads.push(payload);
            Ok(())
        };

        let kept = splmm_raw_scan_exact_block_single_buffer(
            &factor,
            &mut exact_workspace,
            &mut solve_workspace,
            &x_design,
            &x_design_col_major,
            &py,
            &score_f32,
            ypy,
            df,
            &xt_w_x_chol,
            &packed_block,
            0,
            codes.len(),
            5,
            &sample_indices,
            false,
            excluded.as_deref(),
            0.1,
            0.25,
            1.0,
            false,
            &[],
            None,
            &decode_plan,
            1,
            None,
            &mut SplmmPackedScanTiming::default(),
            false,
            &mut sink,
        )
        .unwrap();

        let observed_source_rows = payloads
            .iter()
            .flat_map(|payload| payload.source_rows.iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(kept, 3);
        assert_eq!(observed_source_rows, vec![0, 1, 2]);
        assert_eq!(
            payloads
                .iter()
                .flat_map(|payload| payload.missing_rate.iter().copied())
                .collect::<Vec<_>>(),
            vec![0.0_f32, 0.0, 0.25]
        );

        let mut expected = Vec::<f64>::new();
        for source_row in [0usize, 1, 2] {
            let packed = &packed_rows[source_row];
            let (missing, het, hom_alt) = count_packed_row_counts_selected_prevalidated(
                packed,
                5,
                &sample_indices,
                excluded.as_deref(),
                false,
            );
            let qc = evaluate_packed_snp_qc(missing, het, hom_alt, n, 0.1, 0.25, 1.0);
            assert!(qc.keep);
            let (identity, sample_byte_idx, sample_bit_shift) = sample_mapping(&sample_indices);
            let mut genotype = vec![0.0_f64; n];
            decode_packed_row_model_enum_into_f64(
                packed,
                qc.row_flip,
                qc.alt_freq,
                n,
                PackedGeneticModel::Add,
                identity,
                sample_byte_idx.as_deref(),
                sample_bit_shift.as_deref(),
                &mut genotype,
            );
            let z = factor.solve_vec(&genotype).unwrap();
            let score = genotype
                .iter()
                .zip(py.iter())
                .map(|(g, py)| g * py)
                .sum::<f64>();
            let s_v_s = genotype
                .iter()
                .zip(z.iter())
                .map(|(g, z)| g * z)
                .sum::<f64>();
            let mut c = vec![0.0_f64; p];
            xt_vec_row_major(&x_design, n, p, &z, &mut c);
            let mut alpha = vec![0.0_f64; p];
            cholesky_solve_into(&xt_w_x_chol, p, &c, &mut alpha);
            let x_quad = c.iter().zip(alpha.iter()).map(|(a, b)| a * b).sum::<f64>();
            let denom = (s_v_s - x_quad).max(0.0);
            let (beta, se, pwald) = splmm_wald_from_score_denom(score, denom, ypy / df).unwrap();
            expected.extend_from_slice(&[beta, se, pwald]);
        }
        let observed = payloads
            .iter()
            .flat_map(|payload| payload.results.iter().copied())
            .collect::<Vec<_>>();
        assert_close(&observed, &expected, 2e-6);
    }

    #[test]
    fn fused_approx_tsv_runs_end_to_end_with_fused_qc_and_gamma() {
        use crate::spgrm::{write_sparse_grm_csc, SparseGrmCsc};
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_splmm_fused_tsv_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("tiny");
        std::fs::write(
            prefix.with_extension("fam"),
            "F1 I1 0 0 1 1\nF1 I2 0 0 1 1\nF1 I3 0 0 1 1\nF1 I4 0 0 1 1\n",
        )
        .unwrap();
        let codes = [
            [0b00, 0b10, 0b11, 0b00],
            [0b10, 0b10, 0b00, 0b11],
            [0b01, 0b01, 0b11, 0b00],
            [0b00, 0b10, 0b11, 0b00],
        ];
        let packed_rows = codes.map(|row| pack_plink_codes(&row));
        let mut bed = vec![0x6c, 0x1b, 0x01];
        for row in packed_rows.iter() {
            bed.extend_from_slice(row);
        }
        std::fs::write(prefix.with_extension("bed"), bed).unwrap();
        std::fs::write(
            prefix.with_extension("bim"),
            (0..codes.len())
                .map(|idx| format!("1 rs{idx} 0 {} A G\n", idx + 1))
                .collect::<String>(),
        )
        .unwrap();

        let grm_path = dir.join("tiny.jxgrm");
        let grm = SparseGrmCsc {
            n_samples: 4,
            nnz: 4,
            col_ptr: vec![0, 1, 2, 3, 4],
            row_indices: vec![0, 1, 2, 3],
            values: vec![1.0; 4],
        };
        write_sparse_grm_csc(grm_path.to_str().unwrap(), &grm).unwrap();

        let out_tsv = dir.join("fused.tsv");
        let out_large_tsv = dir.join("fused_large.tsv");
        let baseline_tsv = dir.join("fused_intercept.tsv");
        let y = vec![1.0, -0.5, 0.25, 2.0];
        let x_cov = vec![0.0_f64, 0.5, 1.0, 1.5];
        let result = splmm_fused_approx_assoc_to_tsv(
            prefix.to_string_lossy().into_owned(),
            y.clone(),
            Some(x_cov.clone()),
            1,
            1.0,
            out_tsv.to_string_lossy().into_owned(),
            vec![0, 1, 2, 3],
            vec![0, 1, 2, 3],
            grm_path.to_string_lossy().into_owned(),
            0.1,
            0.25,
            1.0,
            false,
            Vec::new(),
            1,
            2,
            2,
            20261004,
            None,
            None,
            1,
            Some(0.001),
        )
        .unwrap();
        assert_eq!(result.9, 3);
        let tsv = std::fs::read_to_string(&out_tsv).unwrap();
        let lines = tsv.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 4);
        assert!(lines[0].starts_with("chrom\tpos\tsnp\tallele0\tallele1\taf\tmiss\t"));
        assert!(lines[1].contains("\trs0\t"));
        assert!(lines[2].contains("\trs1\t"));
        assert!(lines[3].contains("\trs3\t"));

        let result_large = splmm_fused_approx_assoc_to_tsv(
            prefix.to_string_lossy().into_owned(),
            y.clone(),
            Some(x_cov.clone()),
            1,
            1.0,
            out_large_tsv.to_string_lossy().into_owned(),
            vec![0, 1, 2, 3],
            vec![0, 1, 2, 3],
            grm_path.to_string_lossy().into_owned(),
            0.1,
            0.25,
            1.0,
            false,
            Vec::new(),
            1,
            2,
            2,
            20261004,
            None,
            None,
            1,
            Some(8192.0),
        )
        .unwrap();
        assert_eq!(result_large.9, 3);
        assert_eq!(std::fs::read_to_string(&out_large_tsv).unwrap(), tsv);

        let baseline = splmm_fused_approx_assoc_to_tsv(
            prefix.to_string_lossy().into_owned(),
            y,
            None,
            0,
            1.0,
            baseline_tsv.to_string_lossy().into_owned(),
            vec![0, 1, 2, 3],
            vec![0, 1, 2, 3],
            grm_path.to_string_lossy().into_owned(),
            0.1,
            0.25,
            1.0,
            false,
            Vec::new(),
            1,
            2,
            2,
            20261004,
            None,
            None,
            1,
            None,
        )
        .unwrap();
        assert_eq!(baseline.9, 3);
        let baseline_lines = std::fs::read_to_string(&baseline_tsv)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let observed = lines[1..]
            .iter()
            .flat_map(|line| {
                line.split('\t')
                    .skip(7)
                    .take(4)
                    .map(|value| value.parse::<f64>().unwrap())
            })
            .collect::<Vec<_>>();
        let baseline_values = baseline_lines[1..]
            .iter()
            .flat_map(|line| {
                line.split('\t')
                    .skip(7)
                    .take(4)
                    .map(|value| value.parse::<f64>().unwrap())
            })
            .collect::<Vec<_>>();
        assert!(observed
            .iter()
            .zip(baseline_values.iter())
            .any(|(with_cov, intercept)| (with_cov - intercept).abs() > 1e-6));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fused_exact_tsv_matches_legacy_precomputed_qc_exact_scan() {
        use crate::gfreader::prepare_bed_logic_meta_owned_for_stats_samples;
        use crate::spgrm::{write_sparse_grm_csc, SparseGrmCsc};
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_splmm_fused_exact_tsv_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("tiny");
        let prefix_str = prefix.to_string_lossy().into_owned();
        std::fs::write(
            prefix.with_extension("fam"),
            "F1 I1 0 0 1 1\nF1 I2 0 0 1 1\nF1 I3 0 0 1 1\nF1 I4 0 0 1 1\n",
        )
        .unwrap();
        let codes = [
            [0b00, 0b10, 0b11, 0b00],
            [0b00, 0b11, 0b00, 0b10],
            [0b01, 0b11, 0b00, 0b00],
            [0b00, 0b00, 0b00, 0b00],
            [0b01, 0b01, 0b01, 0b00],
        ];
        let packed_rows = codes.map(|row| pack_plink_codes(&row));
        let mut bed = vec![0x6c, 0x1b, 0x01];
        for row in packed_rows.iter() {
            bed.extend_from_slice(row);
        }
        std::fs::write(prefix.with_extension("bed"), bed).unwrap();
        std::fs::write(
            prefix.with_extension("bim"),
            (0..codes.len())
                .map(|idx| format!("1 rs{idx} 0 {} A G\n", idx + 1))
                .collect::<String>(),
        )
        .unwrap();

        let grm_path = dir.join("tiny.jxgrm");
        let grm = SparseGrmCsc {
            n_samples: 4,
            nnz: 4,
            col_ptr: vec![0, 1, 2, 3, 4],
            row_indices: vec![0, 1, 2, 3],
            values: vec![1.0; 4],
        };
        write_sparse_grm_csc(grm_path.to_str().unwrap(), &grm).unwrap();
        let y = vec![1.0_f64, -0.5, 0.25, 2.0];
        let x_cov = vec![0.0_f64, 1.0, 0.0, 2.0];
        let x_design = build_design_with_intercept(Some(&x_cov), 4, 1);
        let sample_idx = vec![0usize, 1, 2, 3];
        let maf_threshold = 0.1_f32;
        let max_missing_rate = 0.25_f32;
        let het_threshold = 1.0_f32;
        let meta = prepare_bed_logic_meta_owned_for_stats_samples(
            &prefix_str,
            maf_threshold,
            max_missing_rate,
            het_threshold,
            false,
            Some(&sample_idx),
            false,
        )
        .unwrap();
        assert_eq!(meta.row_source_indices, vec![0, 1, 2]);
        let bed_bytes = std::fs::read(prefix.with_extension("bed")).unwrap();
        let scan_prepared = SplmmPreparedInput {
            bed_prefix: Some(prefix_str.clone()),
            payload: Some(SplmmPreparedPayload::Packed(Arc::from(&bed_bytes[3..]))),
            n_samples_full: 4,
            bytes_per_snp: meta.bytes_per_snp,
            row_flip: Arc::from(meta.row_flip),
            row_maf: Arc::from(meta.maf),
            row_missing: Arc::from(meta.missing_rate),
            row_source_indices: Some(Arc::from(meta.row_source_indices)),
        };
        let factor = sparse_splmm_load_factor(
            &prefix_str,
            Some(grm_path.to_str().unwrap()),
            4,
            &sample_idx,
            0.7,
            1,
            None,
        )
        .unwrap();
        let mut state = prepare_splmm_scan_state(
            factor,
            &scan_prepared,
            &x_design,
            &y,
            1,
            2,
            None,
            SplmmScanMode::Exact,
        )
        .unwrap();
        let expected = scan_with_py_and_exact_p_sparse(
            &state.factor,
            &scan_prepared,
            &x_design,
            &state.x_design_col_major,
            &state.null_model.py,
            state.null_model.ypy,
            state.null_model.df,
            &state.null_model.xt_w_x_chol,
            &sample_idx,
            PackedGeneticModel::Add,
            1,
            2,
            None,
            0,
            9,
            0,
            0,
            None,
            &mut state.solve_workspace,
        )
        .unwrap();

        let out_tsv = dir.join("fused.tsv");
        let out_large_tsv = dir.join("fused_large.tsv");
        let fused = splmm_fused_exact_assoc_to_tsv(
            prefix_str.clone(),
            y.clone(),
            Some(x_cov.clone()),
            1,
            0.7,
            out_tsv.to_string_lossy().into_owned(),
            sample_idx.clone(),
            sample_idx.clone(),
            grm_path.to_string_lossy().into_owned(),
            maf_threshold,
            max_missing_rate,
            het_threshold,
            false,
            Vec::new(),
            1,
            2,
            None,
            None,
            1,
            Some(0.001),
        )
        .unwrap();
        assert_eq!(fused.9, 3);
        let tsv = std::fs::read_to_string(&out_tsv).unwrap();
        let lines = tsv.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 4);
        let source_snps = lines[1..]
            .iter()
            .map(|line| line.split('\t').nth(2).unwrap().to_string())
            .collect::<Vec<_>>();
        assert_eq!(source_snps, vec!["rs0", "rs1", "rs2"]);
        let observed = lines[1..]
            .iter()
            .flat_map(|line| {
                let cols = line.split('\t').collect::<Vec<_>>();
                [
                    cols[7].parse::<f64>().unwrap(),
                    cols[8].parse::<f64>().unwrap(),
                    cols[10].parse::<f64>().unwrap(),
                ]
            })
            .collect::<Vec<_>>();
        let expected_tsv = expected
            .chunks_exact(3)
            .flat_map(|row| {
                [
                    format!("{:.4}", row[0]).parse::<f64>().unwrap(),
                    format!("{:.4}", row[1]).parse::<f64>().unwrap(),
                    format!("{:.4e}", row[2]).parse::<f64>().unwrap(),
                ]
            })
            .collect::<Vec<_>>();
        assert_close(&observed, &expected_tsv, 1e-12);

        let fused_large = splmm_fused_exact_assoc_to_tsv(
            prefix_str,
            y,
            Some(x_cov),
            1,
            0.7,
            out_large_tsv.to_string_lossy().into_owned(),
            sample_idx.clone(),
            sample_idx,
            grm_path.to_string_lossy().into_owned(),
            maf_threshold,
            max_missing_rate,
            het_threshold,
            false,
            Vec::new(),
            1,
            2,
            None,
            None,
            1,
            Some(8192.0),
        )
        .unwrap();
        assert_eq!(fused_large.9, 3);
        assert_eq!(std::fs::read_to_string(&out_large_tsv).unwrap(), tsv);

        std::fs::remove_dir_all(dir).unwrap();
    }

    fn make_test_scan_prepared() -> (SplmmPreparedInput, Vec<usize>) {
        let source_rows = [
            pack_plink_codes(&[0b00, 0b10, 0b11, 0b01]),
            pack_plink_codes(&[0b10, 0b10, 0b00, 0b11]),
            pack_plink_codes(&[0b11, 0b00, 0b10, 0b00]),
        ];
        let mut packed_flat = Vec::<u8>::new();
        for row in source_rows.iter() {
            packed_flat.extend_from_slice(row);
        }
        let prepared = SplmmPreparedInput {
            bed_prefix: None,
            payload: Some(SplmmPreparedPayload::Packed(Arc::<[u8]>::from(packed_flat))),
            n_samples_full: 4,
            bytes_per_snp: 1,
            row_flip: Arc::from(vec![false, false, false]),
            row_maf: Arc::from(vec![0.375, 0.5, 0.5]),
            row_missing: Arc::from(vec![0.0, 0.25, 0.0]),
            row_source_indices: Some(Arc::from(vec![2, 0, 1])),
        };
        let scan_sample_idx = vec![3usize, 1usize, 0usize];
        (prepared, scan_sample_idx)
    }

    #[test]
    fn windowed_scan_is_selected_when_memory_window_is_requested() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_splmm_windowed_route_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("case");
        std::fs::write(
            prefix.with_extension("fam"),
            "F1 I1 0 0 1 1\nF1 I2 0 0 1 1\nF1 I3 0 0 1 1\nF1 I4 0 0 1 1\n",
        )
        .unwrap();
        std::fs::write(prefix.with_extension("bed"), [0x6c, 0x1b, 0x01, 0x00]).unwrap();

        let prepared = SplmmPreparedInput {
            bed_prefix: Some(prefix.to_string_lossy().into_owned()),
            payload: Some(SplmmPreparedPayload::Packed(Arc::from(vec![0u8]))),
            n_samples_full: 4,
            bytes_per_snp: 1,
            row_flip: Arc::from(vec![false]),
            row_maf: Arc::from(vec![0.5_f32]),
            row_missing: Arc::from(vec![0.0_f32]),
            row_source_indices: Some(Arc::from(vec![0usize])),
        };

        let input = unified_input_from_splmm_prepared(&prepared, Some(1)).unwrap();
        assert!(matches!(
            &input.matrix,
            SplmmPreparedMatrixAdapter::Windowed { .. }
        ));

        drop(input);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn windowed_prefix_preparation_does_not_retain_resident_payload() {
        pyo3::Python::initialize();
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_splmm_windowed_prepare_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("case");
        std::fs::write(
            prefix.with_extension("fam"),
            "F1 I1 0 0 1 1\nF1 I2 0 0 1 1\nF1 I3 0 0 1 1\nF1 I4 0 0 1 1\n",
        )
        .unwrap();
        std::fs::write(prefix.with_extension("bed"), [0x6c, 0x1b, 0x01, 0x00]).unwrap();

        let prepared =
            prepare_prefix_input(&prefix.to_string_lossy(), 4, None, None, Some(1)).unwrap();
        assert!(prepared.payload.is_none());
        assert_eq!(prepared.n_rows(), 1);
        assert_eq!(prepared.row_source_indices.as_deref(), Some(&[0usize][..]));

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pgen_prefix_preparation_and_rhat_decode_match_bed_rows() {
        pyo3::Python::initialize();
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janusx_splmm_pgen_decode_{}_{}",
            std::process::id(),
            stamp
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let prefix = dir.join("case");
        let bed_rows = vec![
            pack_plink_codes(&[0b00, 0b10, 0b11, 0b01]),
            pack_plink_codes(&[0b10, 0b10, 0b00, 0b11]),
            pack_plink_codes(&[0b11, 0b00, 0b10, 0b00]),
        ];
        write_fixed_pgen(&prefix, &bed_rows, 4);
        let mut bed = vec![0x6c, 0x1b, 0x01];
        bed.extend(bed_rows.iter().flatten().copied());
        std::fs::write(prefix.with_extension("bed"), bed).unwrap();
        std::fs::write(
            prefix.with_extension("fam"),
            "F0 I0 0 0 1 1\nF1 I1 0 0 1 1\nF2 I2 0 0 1 1\nF3 I3 0 0 1 1\n",
        )
        .unwrap();
        std::fs::write(
            prefix.with_extension("bim"),
            (0..bed_rows.len())
                .map(|idx| format!("1 rs{idx} 0 {} A G\n", idx + 1))
                .collect::<String>(),
        )
        .unwrap();

        let pgen_path = format!("{}.pgen", prefix.to_string_lossy());
        let prepared = prepare_prefix_input(&pgen_path, 4, None, None, None).unwrap();
        assert_eq!(
            crate::gfcore::read_fam(&pgen_path).unwrap(),
            vec!["I0", "I1", "I2", "I3"]
        );
        let mut pvar_reader = BimChunkReader::open(&pgen_path).unwrap();
        let pvar_sites = pvar_reader.read_range(0, bed_rows.len()).unwrap();
        assert_eq!(
            pvar_sites
                .iter()
                .map(|site| site.snp.as_str())
                .collect::<Vec<_>>(),
            vec!["v1", "v2", "v3"]
        );
        assert!(prepared.payload.is_none());
        assert_eq!(prepared.n_rows(), 3);
        assert_eq!(
            prepared.row_source_indices.as_deref(),
            Some(&[0usize, 1, 2][..])
        );
        let prepared_bed = prepare_prefix_input(
            &format!("{}.bed", prefix.to_string_lossy()),
            4,
            None,
            None,
            Some(1),
        )
        .unwrap();

        let sample_idx = [3usize, 1, 0];
        let rhat_rows = [2usize, 0]; // exercise out-of-order PGEN source access
        let actual = decode_rhat_markers_col_major(
            &prepared,
            &sample_idx,
            PackedGeneticModel::Add,
            &rhat_rows,
            None,
            0,
            rhat_rows.len(),
            None,
        )
        .unwrap();

        let decode_plan = AdditiveDecodePlan::from_sample_indices(4, &sample_idx);
        let mut expected = vec![0.0_f64; sample_idx.len() * rhat_rows.len()];
        let mut row = vec![0.0_f64; sample_idx.len()];
        for (col, &row_idx) in rhat_rows.iter().enumerate() {
            decode_packed_row_model_enum_into_f64(
                &bed_rows[row_idx],
                prepared.row_flip[row_idx],
                prepared.row_maf[row_idx],
                sample_idx.len(),
                PackedGeneticModel::Add,
                decode_plan.sample_identity(),
                decode_plan.sample_byte_idx(),
                decode_plan.sample_bit_shift(),
                &mut row,
            );
            expected[col * sample_idx.len()..(col + 1) * sample_idx.len()].copy_from_slice(&row);
        }
        assert_close(&actual, &expected, 1e-12);

        // The association scan uses the GenotypeMatrix adapter, which must
        // also stream an explicit PGEN source when the caller requests a
        // bounded/windowed input. Compare that block decode to the same BED
        // rows used above, including the selected-sample order.
        let mut scan_input = unified_input_from_splmm_prepared(&prepared, Some(1)).unwrap();
        assert!(matches!(
            &scan_input.matrix,
            SplmmPreparedMatrixAdapter::PgenStream { .. }
        ));
        let mut scan_actual = vec![0.0_f32; bed_rows.len() * sample_idx.len()];
        scan_input
            .matrix
            .decode_additive_block(
                &scan_input.stats,
                0,
                &mut scan_actual,
                &sample_idx,
                false,
                None,
            )
            .unwrap();
        let mut scan_expected = vec![0.0_f64; scan_actual.len()];
        for row_idx in 0..bed_rows.len() {
            let mut decoded_row = vec![0.0_f64; sample_idx.len()];
            decode_packed_row_model_enum_into_f64(
                &bed_rows[row_idx],
                prepared.row_flip[row_idx],
                prepared.row_maf[row_idx],
                sample_idx.len(),
                PackedGeneticModel::Add,
                decode_plan.sample_identity(),
                decode_plan.sample_byte_idx(),
                decode_plan.sample_bit_shift(),
                &mut decoded_row,
            );
            let start = row_idx * sample_idx.len();
            scan_expected[start..start + sample_idx.len()].copy_from_slice(&decoded_row);
        }
        assert_close(
            &scan_actual
                .iter()
                .map(|&value| value as f64)
                .collect::<Vec<_>>(),
            &scan_expected,
            1e-6,
        );
        for (row_idx, &source_idx) in scan_input.stats.row_source_indices.iter().enumerate() {
            assert_eq!(
                scan_input.matrix.source_row_bytes(source_idx).len(),
                prepared.bytes_per_snp,
                "PGEN association scan cache missing source row {row_idx}"
            );
        }

        let mut pgen_nonadd_input = unified_input_from_splmm_prepared(&prepared, Some(1)).unwrap();
        let mut bed_nonadd_input =
            unified_input_from_splmm_prepared(&prepared_bed, Some(1)).unwrap();
        let x_design = vec![1.0_f64; 4];
        let score_vec = [0.25_f64, -0.5, 1.0, 0.75];
        let mut pgen_nonadd_out = vec![0.0_f64; bed_rows.len() * 3];
        let mut bed_nonadd_out = vec![0.0_f64; bed_rows.len() * 3];
        let mut pgen_sink = |row_start: usize, rows_here: usize, block: &[f64]| {
            pgen_nonadd_out[row_start * 3..][..rows_here * 3].copy_from_slice(block);
            Ok(())
        };
        grammar_scan_blocks_core(
            &mut pgen_nonadd_input,
            &x_design,
            &score_vec,
            1.0,
            &[2.0],
            &[0, 1, 2, 3],
            PackedGeneticModel::Add,
            1.0,
            1.0,
            1,
            1,
            None,
            0,
            0,
            0,
            0,
            &mut pgen_sink,
        )
        .unwrap();
        drop(pgen_sink);
        let mut bed_sink = |row_start: usize, rows_here: usize, block: &[f64]| {
            bed_nonadd_out[row_start * 3..][..rows_here * 3].copy_from_slice(block);
            Ok(())
        };
        grammar_scan_blocks_core(
            &mut bed_nonadd_input,
            &x_design,
            &score_vec,
            1.0,
            &[2.0],
            &[0, 1, 2, 3],
            PackedGeneticModel::Add,
            1.0,
            1.0,
            1,
            1,
            None,
            0,
            0,
            0,
            0,
            &mut bed_sink,
        )
        .unwrap();
        assert_close(&pgen_nonadd_out, &bed_nonadd_out, 1e-12);

        std::fs::remove_dir_all(dir).unwrap();
    }

    fn make_test_design() -> Vec<f64> {
        let x_cov = vec![0.0_f64, 1.0_f64, 2.0_f64];
        build_design_with_intercept(Some(&x_cov), 3, 1)
    }

    fn make_diag_analysis(diag: &[f64]) -> SparseJxgrmCholeskyAnalysis {
        let n = diag.len();
        let csc = SparseGrmCsc {
            n_samples: n,
            nnz: n,
            col_ptr: (0..=n).map(|v| v as u64).collect(),
            row_indices: (0..n).map(|v| v as u32).collect(),
            values: diag.to_vec(),
        };
        sparse_cholesky_analyze_jxgrm_csc(&csc).unwrap()
    }

    fn make_diag_factor(diag: &[f64]) -> SparseJxgrmCholesky {
        make_diag_analysis(diag)
            .factorize_diag_shifted(0.0)
            .unwrap()
    }

    fn sample_mapping(scan_sample_idx: &[usize]) -> (bool, Option<Vec<usize>>, Option<Vec<u8>>) {
        let sample_identity = scan_sample_idx.iter().enumerate().all(|(i, &sid)| sid == i);
        if sample_identity {
            (true, None, None)
        } else {
            (
                false,
                Some(scan_sample_idx.iter().map(|&sid| sid >> 2).collect()),
                Some(
                    scan_sample_idx
                        .iter()
                        .map(|&sid| ((sid & 3) << 1) as u8)
                        .collect(),
                ),
            )
        }
    }

    fn decode_test_row(
        prepared: &SplmmPreparedInput,
        row_idx: usize,
        scan_sample_idx: &[usize],
        gm: PackedGeneticModel,
    ) -> Vec<f64> {
        let n = scan_sample_idx.len();
        let (sample_identity, sample_byte_idx, sample_bit_shift) = sample_mapping(scan_sample_idx);
        let mut out = vec![0.0_f64; n];
        decode_packed_row_model_enum_into_f64(
            prepared
                .row_bytes(row_idx)
                .expect("test prepared input should retain resident payload"),
            prepared.row_flip[row_idx],
            prepared.row_maf[row_idx],
            n,
            gm,
            sample_identity,
            sample_byte_idx.as_deref(),
            sample_bit_shift.as_deref(),
            &mut out,
        );
        out
    }

    fn manual_grammar_scan(
        prepared: &SplmmPreparedInput,
        x_design: &[f64],
        py_vec: &[f64],
        xtx_chol: &[f64],
        scan_sample_idx: &[usize],
        gm: PackedGeneticModel,
        r_hat: f64,
    ) -> Vec<f64> {
        let n = py_vec.len();
        let p = x_design.len() / n;
        let mut out = vec![0.0_f64; prepared.n_rows() * 3];
        let mut xts = vec![0.0_f64; p];
        let mut alpha = vec![0.0_f64; p];
        let intercept_only = p == 1 && x_design.iter().all(|&value| value == 1.0_f64);
        let score_sum = py_vec.iter().sum::<f64>();
        for row_idx in 0..prepared.n_rows() {
            let g = decode_test_row(prepared, row_idx, scan_sample_idx, gm);
            xts.fill(0.0);
            let mut spy = 0.0_f64;
            let mut s_sq = 0.0_f64;
            for i in 0..n {
                let gi = g[i];
                spy += gi * py_vec[i];
                s_sq += gi * gi;
                let x_row = &x_design[i * p..(i + 1) * p];
                for j in 0..p {
                    xts[j] += x_row[j] * gi;
                }
            }
            if intercept_only {
                spy -= (xts[0] / n as f64) * score_sum;
            }
            let s_m_s = residualized_sumsq_from_xtx_chol(xtx_chol, p, &xts, &mut alpha, s_sq);
            let denom = r_hat * s_m_s;
            let out_row = &mut out[row_idx * 3..(row_idx + 1) * 3];
            if denom.is_finite() && denom > SPLMM_TINY {
                out_row[0] = spy / denom;
                out_row[1] = 1.0_f64 / denom.sqrt();
                out_row[2] = chi2_sf_df1((spy * spy) / denom);
            } else {
                out_row[0] = f64::NAN;
                out_row[1] = f64::NAN;
                out_row[2] = 1.0_f64;
            }
        }
        out
    }

    fn compute_xt_v_inv_x_chol(
        factor: &SparseJxgrmCholesky,
        x_design: &[f64],
        n: usize,
        p: usize,
    ) -> Vec<f64> {
        let x_col = row_major_to_col_major_f64(x_design, n, p).unwrap();
        let mut workspace = factor.make_solve_workspace(p.max(1)).unwrap();
        let x_v_inv_col =
            sparse_solve_rhs_with_workspace(factor, &x_col, p, &mut workspace).unwrap();
        let mut xt_v_inv_x = vec![0.0_f64; p * p];
        unsafe {
            cblas_dgemm_dispatch(
                CBLAS_COL_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                p as CblasInt,
                p as CblasInt,
                n as CblasInt,
                1.0_f64,
                x_col.as_ptr(),
                n as CblasInt,
                x_v_inv_col.as_ptr(),
                n as CblasInt,
                0.0_f64,
                xt_v_inv_x.as_mut_ptr(),
                p as CblasInt,
            );
        }
        spd_cholesky_with_jitter(&xt_v_inv_x, p, "test XtVinvX").unwrap()
    }

    fn manual_exact_scan(
        factor: &SparseJxgrmCholesky,
        prepared: &SplmmPreparedInput,
        x_design: &[f64],
        py_vec: &[f64],
        ypy: f64,
        df: f64,
        xt_v_inv_x_chol: &[f64],
        scan_sample_idx: &[usize],
        gm: PackedGeneticModel,
    ) -> Vec<f64> {
        let n = py_vec.len();
        let p = x_design.len() / n;
        let sigma2 = ypy / df;
        let mut out = vec![0.0_f64; prepared.n_rows() * 3];
        let mut c_j = vec![0.0_f64; p];
        let mut alpha = vec![0.0_f64; p];
        for row_idx in 0..prepared.n_rows() {
            let g = decode_test_row(prepared, row_idx, scan_sample_idx, gm);
            let z = factor.solve_vec(&g).unwrap();
            let spy = g.iter().zip(py_vec.iter()).map(|(a, b)| a * b).sum::<f64>();
            let s_v_s = g.iter().zip(z.iter()).map(|(a, b)| a * b).sum::<f64>();
            xt_vec_row_major(x_design, n, p, &z, &mut c_j);
            cholesky_solve_into(xt_v_inv_x_chol, p, &c_j, &mut alpha);
            let x_quad = c_j
                .iter()
                .zip(alpha.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let denom = (s_v_s - x_quad).max(0.0_f64);
            let out_row = &mut out[row_idx * 3..(row_idx + 1) * 3];
            if denom.is_finite() && denom > SPLMM_TINY {
                out_row[0] = spy / denom;
                out_row[1] = (sigma2 / denom).sqrt();
                out_row[2] = chi2_sf_df1((spy * spy) / (sigma2 * denom));
            } else {
                out_row[0] = f64::NAN;
                out_row[1] = f64::NAN;
                out_row[2] = 1.0_f64;
            }
        }
        out
    }

    #[test]
    fn row_major_snp_block_f32_to_col_major_f64_is_widening_copy() {
        let block = vec![1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32, 5.0_f32, 6.0_f32];
        let mut out = vec![0.0_f64; block.len()];
        row_major_snp_block_f32_to_col_major_f64(&block, 2, 3, &mut out, None);
        assert_eq!(
            out,
            vec![1.0_f64, 2.0_f64, 3.0_f64, 4.0_f64, 5.0_f64, 6.0_f64]
        );
    }

    #[test]
    fn intercept_only_rhs_dot_preserves_small_terms_across_cancellation() {
        let cols = 2_000usize;
        let block = vec![1.0_f32; cols];
        let mut rhs = vec![1.0_f32; cols * 2];
        for c in 0..cols {
            rhs[c * 2] = 1.0_f32;
            rhs[c * 2 + 1] = 1.0_f32;
        }
        rhs[0] = 100_000_000.0_f32;
        rhs[8] = -100_000_000.0_f32;

        let mut out = vec![0.0_f32; 2];
        crate::he::row_major_block_mul_mat_f32_small_rhs(&block, 1, cols, &rhs, 2, &mut out, None);

        // The exact dot is 1e8 + 3 + (-1e8) + 1,995 = 1,998.
        assert_eq!(out, vec![1_998.0_f32, 2_000.0_f32]);
    }

    #[test]
    fn pairwise_block_dot_f32_f64_matches_reference() {
        let lhs = vec![
            1.0_f32, 2.0_f32, 3.0_f32, //
            4.0_f32, 5.0_f32, 6.0_f32,
        ];
        let rhs = vec![
            0.5_f64, 1.0_f64, 1.5_f64, //
            2.0_f64, 2.5_f64, 3.0_f64,
        ];
        let mut out = vec![0.0_f64; 2];
        pairwise_block_dot_f32_f64(&lhs, &rhs, 2, 3, &mut out, None);
        assert_eq!(out, vec![7.0_f64, 38.5_f64]);
    }

    #[test]
    fn fused_block_sv_xtz_scalar_p1_matches_reference() {
        let g = vec![
            1.0_f32, 2.0_f32, 3.0_f32, //
            4.0_f32, 5.0_f32, 6.0_f32,
        ];
        let z = vec![
            0.5_f64, 1.0_f64, 1.5_f64, //
            2.0_f64, 2.5_f64, 3.0_f64,
        ];
        let x0 = vec![10.0_f64, 20.0_f64, 30.0_f64];
        let mut sv = vec![0.0_f64; 2];
        let mut xtz = vec![0.0_f64; 2];
        fused_block_sv_xtz_scalar_p1(&g, &z, &x0, 2, 3, &mut sv, &mut xtz, None);
        assert_eq!(sv, vec![7.0_f64, 38.5_f64]);
        assert_eq!(xtz, vec![70.0_f64, 160.0_f64]);
    }

    #[test]
    fn xt_mat_rhs_block_large_matches_naive_reference() {
        let n = 3usize;
        let p = 2usize;
        let rows_here = 2usize;
        let x_design = vec![
            1.0_f64, 2.0_f64, //
            3.0_f64, 4.0_f64, //
            5.0_f64, 6.0_f64,
        ];
        let z_col_major = vec![
            10.0_f64, 11.0_f64, 12.0_f64, //
            20.0_f64, 21.0_f64, 22.0_f64,
        ];
        let mut got = vec![0.0_f64; rows_here * p];
        let x_col = row_major_to_col_major_f64(&x_design, n, p).unwrap();
        xt_mat_rhs_block(
            &x_design,
            Some(&x_col),
            &z_col_major,
            n,
            p,
            rows_here,
            &mut got,
            None,
        );
        let expected = vec![
            103.0_f64, 136.0_f64, //
            193.0_f64, 256.0_f64,
        ];
        assert_eq!(got, expected);
    }

    #[test]
    fn xt_mat_rhs_block_matches_naive_reference() {
        let n = 128usize;
        let p = 3usize;
        let rows_here = 40usize;
        let mut x_design = vec![0.0_f64; n * p];
        for i in 0..n {
            for j in 0..p {
                x_design[i * p + j] = ((i + 1 + 3 * j) as f64) / ((j + 2) as f64);
            }
        }
        let mut z_col_major = vec![0.0_f64; n * rows_here];
        for col in 0..rows_here {
            for row in 0..n {
                z_col_major[col * n + row] = ((row + 2 * col + 1) as f64) / 17.0_f64;
            }
        }
        let mut expected = vec![0.0_f64; rows_here * p];
        for j in 0..rows_here {
            let c_j = &mut expected[j * p..(j + 1) * p];
            for i in 0..n {
                let xi = &x_design[i * p..(i + 1) * p];
                let z_ji = z_col_major[j * n + i];
                for k in 0..p {
                    c_j[k] += xi[k] * z_ji;
                }
            }
        }
        let x_col = row_major_to_col_major_f64(&x_design, n, p).unwrap();
        let mut got = vec![0.0_f64; rows_here * p];
        xt_mat_rhs_block(
            &x_design,
            Some(&x_col),
            &z_col_major,
            n,
            p,
            rows_here,
            &mut got,
            None,
        );
        for (lhs, rhs) in got.iter().zip(expected.iter()) {
            assert!((lhs - rhs).abs() <= 1.0e-10_f64);
        }
    }

    #[test]
    fn grammar_scan_core_matches_wrapper_and_manual_reference() {
        let (prepared, scan_sample_idx) = make_test_scan_prepared();
        let x_design = make_test_design();
        let py_vec = vec![0.4_f64, -1.0_f64, 0.8_f64];
        let xtx_chol = xtx_chol_from_design(&x_design, py_vec.len(), 2).unwrap();
        let r_hat = 1.7_f64;

        let wrapper = scan_with_py_and_rhat(
            &prepared,
            &x_design,
            &py_vec,
            &xtx_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            r_hat,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            None,
        )
        .unwrap();

        let mut input = unified_input_from_splmm_prepared(&prepared, None).unwrap();
        let mut core = vec![0.0_f64; prepared.n_rows() * 3];
        let mut sink = |row_start: usize, rows_here: usize, block: &[f64]| {
            core[row_start * 3..][..rows_here * 3].copy_from_slice(block);
            Ok(())
        };
        grammar_scan_blocks_core(
            &mut input,
            &x_design,
            &py_vec,
            1.0_f64,
            &xtx_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            r_hat,
            1.0_f64,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            &mut sink,
        )
        .unwrap();

        let manual = manual_grammar_scan(
            &prepared,
            &x_design,
            &py_vec,
            &xtx_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            r_hat,
        );

        assert_close(&core, &wrapper, 1e-8_f64);
        assert_close(&core, &manual, 1e-5_f64);
    }

    #[test]
    fn grammar_scan_core_p1_matches_manual_reference() {
        let (prepared, scan_sample_idx) = make_test_scan_prepared();
        let x_design = vec![1.0_f64, 1.0_f64, 1.0_f64];
        let py_vec = vec![0.4_f64, -1.0_f64, 0.8_f64];
        let xtx_chol = xtx_chol_from_design(&x_design, py_vec.len(), 1).unwrap();
        let r_hat = 1.7_f64;

        let wrapper = scan_with_py_and_rhat(
            &prepared,
            &x_design,
            &py_vec,
            &xtx_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            r_hat,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            None,
        )
        .unwrap();

        let mut input = unified_input_from_splmm_prepared(&prepared, None).unwrap();
        let mut core = vec![0.0_f64; prepared.n_rows() * 3];
        let mut sink = |row_start: usize, rows_here: usize, block: &[f64]| {
            core[row_start * 3..][..rows_here * 3].copy_from_slice(block);
            Ok(())
        };
        grammar_scan_blocks_core(
            &mut input,
            &x_design,
            &py_vec,
            1.0_f64,
            &xtx_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            r_hat,
            1.0_f64,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            &mut sink,
        )
        .unwrap();

        let manual = manual_grammar_scan(
            &prepared,
            &x_design,
            &py_vec,
            &xtx_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            r_hat,
        );

        assert_close(&core, &wrapper, 1e-8_f64);
        assert_close(&core, &manual, 1e-5_f64);
    }

    #[test]
    fn exact_scan_core_matches_manual_reference() {
        let (prepared, scan_sample_idx) = make_test_scan_prepared();
        let x_design = make_test_design();
        let py_vec = vec![0.3_f64, -0.8_f64, 0.6_f64];
        let factor = make_diag_factor(&[2.0_f64, 3.0_f64, 4.0_f64]);
        let xt_v_inv_x_chol = compute_xt_v_inv_x_chol(&factor, &x_design, py_vec.len(), 2);
        let x_col = row_major_to_col_major_f64(&x_design, py_vec.len(), 2).unwrap();
        let ypy = 1.0_f64;
        let df = 1.0_f64;

        let mut workspace_core = factor.make_solve_workspace(2).unwrap();
        let mut core = vec![0.0_f64; prepared.n_rows() * 3];
        let mut sink = |row_start: usize, rows_here: usize, block: &[f64]| {
            core[row_start * 3..][..rows_here * 3].copy_from_slice(block);
            Ok(())
        };
        let mut input = unified_input_from_splmm_prepared(&prepared, None).unwrap();
        exact_scan_blocks_core(
            &factor,
            &mut input,
            &x_design,
            &x_col,
            &py_vec,
            ypy,
            df,
            &xt_v_inv_x_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            &mut workspace_core,
            &mut sink,
        )
        .unwrap();

        let manual = manual_exact_scan(
            &factor,
            &prepared,
            &x_design,
            &py_vec,
            ypy,
            df,
            &xt_v_inv_x_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
        );

        assert_close(&core, &manual, 1e-5_f64);
    }

    #[test]
    fn exact_scan_rejects_constant_heterozygous_marker() {
        let score = 2.0e-3_f64;
        let cancellation_denom = 8.9e-15_f64;
        let sigma2 = 110.8_f64;

        assert!(
            splmm_wald_from_score_denom(score, cancellation_denom, sigma2).is_none(),
            "a zero-variance marker's floating-point cancellation denominator must not be tested"
        );
    }

    #[test]
    fn residualized_approx_scan_matches_legacy_p0_scan_when_a_is_mx_residualized() {
        let (prepared, scan_sample_idx) = make_test_scan_prepared();
        let x_design = make_test_design();
        let n = scan_sample_idx.len();
        let p = x_design.len() / n;
        let xtx_chol = xtx_chol_from_design(&x_design, n, p).unwrap();
        let a_vec = vec![0.25_f64, -0.5_f64, 0.25_f64];
        let gamma = 0.4_f64;
        let legacy = scan_with_py_and_rhat(
            &prepared,
            &x_design,
            &a_vec,
            &xtx_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            gamma,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            None,
        )
        .unwrap();

        let model = ResidualizedApproxScanModel::from_a_vec(&x_design, &a_vec, gamma).unwrap();
        let mut got = vec![0.0_f64; prepared.n_rows() * 3];
        for row_idx in 0..prepared.n_rows() {
            let g = decode_test_row(
                &prepared,
                row_idx,
                &scan_sample_idx,
                PackedGeneticModel::Add,
            );
            let (beta, se, pwald) = model.assoc_from_marker(&g).unwrap();
            got[row_idx * 3] = beta;
            got[row_idx * 3 + 1] = se;
            got[row_idx * 3 + 2] = pwald;
        }

        assert_close(&got, &legacy, 1e-10_f64);
    }

    #[test]
    fn p0_exact_scan_matches_full_p_scan() {
        let (prepared, scan_sample_idx) = make_test_scan_prepared();
        let x_design = make_test_design();
        let py_vec = vec![0.3_f64, -0.8_f64, 0.6_f64];
        let factor = make_diag_factor(&[2.0_f64, 3.0_f64, 4.0_f64]);
        let xt_v_inv_x_chol = compute_xt_v_inv_x_chol(&factor, &x_design, py_vec.len(), 2);
        let x_col = row_major_to_col_major_f64(&x_design, py_vec.len(), 2).unwrap();
        let sigma2 = 2.75_f64;
        let df = 1.0_f64;
        let ypy = sigma2 * df;

        let mut workspace_full = factor.make_solve_workspace(2).unwrap();
        let mut full = vec![0.0_f64; prepared.n_rows() * 3];
        let mut full_sink = |row_start: usize, rows_here: usize, block: &[f64]| {
            full[row_start * 3..][..rows_here * 3].copy_from_slice(block);
            Ok(())
        };
        let mut input = unified_input_from_splmm_prepared(&prepared, None).unwrap();
        exact_scan_blocks_core(
            &factor,
            &mut input,
            &x_design,
            &x_col,
            &py_vec,
            ypy,
            df,
            &xt_v_inv_x_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            &mut workspace_full,
            &mut full_sink,
        )
        .unwrap();

        let mut workspace_p0 = factor.make_solve_workspace(2).unwrap();
        let p0 = scan_with_py_and_exact_p_sparse(
            &factor,
            &prepared,
            &x_design,
            &x_col,
            &py_vec,
            ypy,
            df,
            &xt_v_inv_x_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            None,
            &mut workspace_p0,
        )
        .unwrap();

        assert_close(&full, &p0, 1e-10_f64);
    }

    #[test]
    fn exact_scan_uses_null_sigma2_instead_of_per_snp_sigma2() {
        let (prepared, scan_sample_idx) = make_test_scan_prepared();
        let x_design = make_test_design();
        let py_vec = vec![0.3_f64, -0.8_f64, 0.6_f64];
        let factor = make_diag_factor(&[2.0_f64, 3.0_f64, 4.0_f64]);
        let xt_v_inv_x_chol = compute_xt_v_inv_x_chol(&factor, &x_design, py_vec.len(), 2);
        let x_col = row_major_to_col_major_f64(&x_design, py_vec.len(), 2).unwrap();
        let sigma2_null = 2.75_f64;
        let df = 1.0_f64;
        let ypy = sigma2_null * df;

        let mut workspace = factor.make_solve_workspace(2).unwrap();
        let out = scan_with_py_and_exact_p_sparse(
            &factor,
            &prepared,
            &x_design,
            &x_col,
            &py_vec,
            ypy,
            df,
            &xt_v_inv_x_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            None,
            &mut workspace,
        )
        .unwrap();

        let g = decode_test_row(&prepared, 0, &scan_sample_idx, PackedGeneticModel::Add);
        let z = factor.solve_vec(&g).unwrap();
        let spy = g.iter().zip(py_vec.iter()).map(|(a, b)| a * b).sum::<f64>();
        let s_v_s = g.iter().zip(z.iter()).map(|(a, b)| a * b).sum::<f64>();
        let mut c_j = vec![0.0_f64; 2];
        let mut alpha = vec![0.0_f64; 2];
        xt_vec_row_major(&x_design, py_vec.len(), 2, &z, &mut c_j);
        cholesky_solve_into(&xt_v_inv_x_chol, 2, &c_j, &mut alpha);
        let x_quad = c_j
            .iter()
            .zip(alpha.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>();
        let denom = (s_v_s - x_quad).max(0.0_f64);
        let sigma2_alt = (ypy - (spy * spy) / denom).max(0.0_f64) / df;
        let se_null = (sigma2_null / denom).sqrt();
        let se_alt = (sigma2_alt / denom).sqrt();

        assert!((out[1] - se_null).abs() <= 1e-10_f64);
        assert!((out[1] - se_alt).abs() > 1e-6_f64);
    }

    #[test]
    fn build_sparse_splmm_null_state_matches_manual_reference() {
        let x_design = make_test_design();
        let y_vec = vec![0.5_f64, -1.0_f64, 1.25_f64];
        let factor = make_diag_factor(&[2.0_f64, 3.0_f64, 4.0_f64]);
        let n = y_vec.len();
        let p = x_design.len() / n;

        let mut workspace = factor.make_solve_workspace(p.max(1)).unwrap();
        let built = build_sparse_splmm_null_state(&factor, &x_design, &y_vec, &mut workspace, None)
            .unwrap();

        let x_col = row_major_to_col_major_f64(&x_design, n, p).unwrap();
        let mut workspace_manual = factor.make_solve_workspace(p.max(1)).unwrap();
        let y_vinv =
            sparse_solve_rhs_with_workspace(&factor, &y_vec, 1, &mut workspace_manual).unwrap();
        let x_vinv =
            sparse_solve_rhs_with_workspace(&factor, &x_col, p, &mut workspace_manual).unwrap();
        let mut xt_v_inv_y = vec![0.0_f64; p];
        xt_vec_row_major(&x_design, n, p, &y_vinv, &mut xt_v_inv_y);
        let xt_v_inv_x_chol = compute_xt_v_inv_x_chol(&factor, &x_design, n, p);
        let mut beta_hat = vec![0.0_f64; p];
        cholesky_solve_into(&xt_v_inv_x_chol, p, &xt_v_inv_y, &mut beta_hat);
        let mut py_manual = y_vinv.clone();
        for (cov_idx, beta) in beta_hat.iter().copied().enumerate() {
            if beta == 0.0_f64 {
                continue;
            }
            let vinvx_col = &x_vinv[cov_idx * n..(cov_idx + 1) * n];
            for i in 0..n {
                py_manual[i] -= vinvx_col[i] * beta;
            }
        }
        let ypy_manual = y_vec
            .iter()
            .zip(py_manual.iter())
            .map(|(y, py_i)| y * py_i)
            .sum::<f64>();
        let sigma2_manual = ypy_manual / ((n - p) as f64);

        assert_close(&built.x_design_col_major, &x_col, 1e-12_f64);
        assert_close(&built.beta_hat, &beta_hat, 1e-12_f64);
        assert_close(&built.py, &py_manual, 1e-12_f64);
        assert_close(&built.null_model.py, &py_manual, 1e-12_f64);
        assert!((built.null_model.ypy - ypy_manual).abs() <= 1e-12_f64);
        assert!((built.null_model.sigma2 - sigma2_manual).abs() <= 1e-12_f64);
    }

    #[test]
    fn exact_scan_is_invariant_to_global_v_scale_when_lambda_matches() {
        let (prepared, scan_sample_idx) = make_test_scan_prepared();
        let x_design = make_test_design();
        let y_vec = vec![0.5_f64, -1.0_f64, 1.25_f64];
        let analysis = make_diag_analysis(&[1.0_f64, 2.0_f64, 4.0_f64]);
        let lambda = 0.75_f64;
        let sigma2_scale = 2.0_f64;
        let factor_lambda = analysis.factorize_k_plus_lambda_i(lambda).unwrap();
        let factor_scaled = analysis
            .factorize_sigma_g2_k_plus_sigma_e2_i(sigma2_scale, lambda * sigma2_scale)
            .unwrap();
        let n = y_vec.len();
        let p = x_design.len() / n;

        let mut workspace_lambda = factor_lambda.make_solve_workspace(p.max(1)).unwrap();
        let built_lambda = build_sparse_splmm_null_state(
            &factor_lambda,
            &x_design,
            &y_vec,
            &mut workspace_lambda,
            None,
        )
        .unwrap();
        let mut workspace_scaled = factor_scaled.make_solve_workspace(p.max(1)).unwrap();
        let built_scaled = build_sparse_splmm_null_state(
            &factor_scaled,
            &x_design,
            &y_vec,
            &mut workspace_scaled,
            None,
        )
        .unwrap();

        let mut scan_workspace_lambda = factor_lambda.make_solve_workspace(2).unwrap();
        let out_lambda = scan_with_py_and_exact_p_sparse(
            &factor_lambda,
            &prepared,
            &x_design,
            &built_lambda.x_design_col_major,
            &built_lambda.null_model.py,
            built_lambda.null_model.ypy,
            built_lambda.null_model.df,
            &built_lambda.null_model.xt_w_x_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            None,
            &mut scan_workspace_lambda,
        )
        .unwrap();

        let mut scan_workspace_scaled = factor_scaled.make_solve_workspace(2).unwrap();
        let out_scaled = scan_with_py_and_exact_p_sparse(
            &factor_scaled,
            &prepared,
            &x_design,
            &built_scaled.x_design_col_major,
            &built_scaled.null_model.py,
            built_scaled.null_model.ypy,
            built_scaled.null_model.df,
            &built_scaled.null_model.xt_w_x_chol,
            &scan_sample_idx,
            PackedGeneticModel::Add,
            1,
            0,
            None,
            2,
            9,
            0,
            0,
            None,
            &mut scan_workspace_scaled,
        )
        .unwrap();

        // The BED decode and sparse solve use f32 intermediates, so the
        // scale-invariance check needs to allow their rounding error.
        assert_close(&out_lambda, &out_scaled, 1e-7_f64);
    }

    #[test]
    fn estimate_rhat_and_scan_sparse_exact_mode_supports_block_rows_zero() {
        let (prepared, scan_sample_idx) = make_test_scan_prepared();
        let x_design = make_test_design();
        let y_vec = vec![0.5_f64, -1.0_f64, 1.25_f64];
        let factor = make_diag_factor(&[2.0_f64, 3.0_f64, 4.0_f64]);

        let (r_hat, out, null_info, rhat_info, factor_nnz) = estimate_rhat_and_scan_sparse(
            factor,
            prepared,
            x_design,
            y_vec,
            scan_sample_idx,
            PackedGeneticModel::Add,
            1.0_f64,
            1,
            0,
            2,
            20260604_u64,
            None,
            None,
            0,
            SplmmScanMode::Exact,
            None,
        )
        .unwrap();
        assert!(factor_nnz > 0);

        assert!(r_hat.is_nan());
        assert_eq!(out.len(), 9);
        assert!(out.iter().all(|v| v.is_finite() || v.is_nan()));
        assert!(null_info.v_inv_y.converged);
        assert!(null_info.v_inv_x.converged_all);
        assert_eq!(rhat_info.n_markers_requested, 0);
        assert_eq!(rhat_info.n_markers_used, 0);
    }

    #[test]
    fn splmm_scan_hint_keeps_decode_block_size_independent_of_progress_step() {
        let (scan_block_hint, progress_step) =
            splmm_scan_block_hint_and_progress_step(764_773, 4_096);
        assert_eq!(scan_block_hint, 764_773);
        assert_eq!(progress_step, 4_096);

        let (scan_block_hint_zero, progress_step_zero) =
            splmm_scan_block_hint_and_progress_step(0, 0);
        assert_eq!(scan_block_hint_zero, 512);
        assert_eq!(progress_step_zero, 512);
    }

    #[test]
    fn exact_scan_memory_target_can_exceed_the_old_fixed_block_limit() {
        let rows = adaptive_exact_block_rows_for_target(100_000, 1493, 8192.0);
        assert_eq!(rows, 100_000);
    }

    #[test]
    fn fused_scan_memory_plan_scales_paths_with_independent_blocks() {
        for exact in [false, true] {
            let small = splmm_fused_block_plan(Some(128.0), 4096, 12_000_000, 1493, 1493, 8, exact)
                .unwrap();
            let large =
                splmm_fused_block_plan(Some(8192.0), 4096, 12_000_000, 1493, 1493, 8, exact)
                    .unwrap();
            assert!(large.read_rows > small.read_rows);
            assert!(large.compute_rows >= small.compute_rows);
            assert!(large.estimated_bytes <= 8192 * 1024 * 1024);
            if exact {
                assert!(large.compute_rows > small.compute_rows * 3);
                assert!(large.compute_rows <= 8192);
            }
            let tiny = splmm_fused_block_plan(Some(0.001), 4096, 10, 1493, 1493, 8, exact).unwrap();
            assert_eq!(tiny.read_rows, 1);
            assert_eq!(tiny.compute_rows, 1);
            assert_eq!(tiny.write_rows, 1);
        }
        for target in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(splmm_fused_block_plan(Some(target), 4096, 10, 4, 4, 1, true).is_err());
        }
    }

    #[test]
    fn splmm_approx_gpu_packed_helper_matches_cpu_single_buffer() {
        let codes = [
            [0b00, 0b10, 0b11, 0b00, 0b01, 0b10],
            [0b10, 0b10, 0b00, 0b11, 0b00, 0b11],
            [0b01, 0b01, 0b11, 0b00, 0b01, 0b01],
            [0b00, 0b11, 0b10, 0b00, 0b10, 0b00],
            [0b00, 0b00, 0b00, 0b00, 0b00, 0b00],
        ];
        let packed_rows = codes.map(|row| pack_plink_codes(&row));
        let packed_flat = packed_rows.concat();
        let n_samples_full = 6usize;
        let bytes_per_snp = n_samples_full.div_ceil(4);

        let cases: Vec<(Vec<usize>, bool, Vec<f64>)> = vec![
            (
                vec![0, 1, 2, 3, 4, 5],
                true,
                vec![0.6, -0.4, 0.1, -0.3, 0.25, -0.25],
            ),
            (vec![0, 2, 3, 5], false, vec![0.7, -0.5, 0.2, -0.4]),
        ];

        for (sample_indices, sample_identity, a_vec) in cases {
            let n = sample_indices.len();
            let excluded = if sample_identity {
                None
            } else {
                precompute_excluded_sample_indices(n_samples_full, &sample_indices)
            };
            let x_design = vec![1.0_f64; n];
            let model =
                ResidualizedApproxScanModel::from_fastgwa_a_vec(&x_design, &a_vec, 0.87).unwrap();
            let score_f32 = cast_f64_slice_to_f32(model.score_vec()).unwrap();
            let decode_plan =
                AdditiveDecodePlan::from_sample_indices(n_samples_full, &sample_indices);

            let cpu_block = splmm_raw_process_assoc_block_single_buffer(
                &packed_flat,
                10,
                codes.len(),
                n_samples_full,
                &sample_indices,
                sample_identity,
                excluded.as_deref(),
                n,
                0.05,
                0.4,
                1.0,
                false,
                &[],
                None,
                &model,
                &score_f32,
                None,
                &packed_byte_lut().code4,
                &decode_plan,
                None,
                &mut SplmmPackedScanTiming::default(),
                false,
            )
            .unwrap();

            let mut chunk = SplmmApproxGpuChunk::with_capacity(codes.len(), bytes_per_snp);
            splmm_raw_qc_and_pack_for_gpu(
                &packed_flat,
                10,
                codes.len(),
                n_samples_full,
                &sample_indices,
                sample_identity,
                excluded.as_deref(),
                n,
                0.05,
                0.4,
                1.0,
                false,
                &[],
                None,
                None,
                false,
                &mut chunk,
            )
            .unwrap();

            assert_eq!(chunk.source_rows, cpu_block.source_rows);
            assert_eq!(chunk.alt_freq, cpu_block.alt_freq);
            assert_eq!(chunk.missing_rate, cpu_block.missing_rate);

            let kept_rows = chunk.source_rows.len();
            // Reference 2-bit LUT dot product matching Bed2BitGpuContext::gemm_fwd_f32
            let mut dots = vec![0.0_f32; kept_rows];
            for row in 0..kept_rows {
                let local_row = chunk.kept_local_rows[row] as usize;
                let row_bytes =
                    &packed_flat[local_row * bytes_per_snp..(local_row + 1) * bytes_per_snp];
                let lut = &chunk.lut4[row * 4..(row + 1) * 4];
                let mut acc = 0.0_f32;
                for (sel_i, &full_i) in sample_indices.iter().enumerate() {
                    let code = ((row_bytes[full_i >> 2] >> ((full_i & 3) << 1)) & 3) as usize;
                    acc += lut[code] * score_f32[sel_i];
                }
                dots[row] = acc;
            }
            let gpu_sim_results = splmm_raw_assoc_from_gpu_dots(
                &dots,
                &chunk.centered_ss,
                &chunk.raw_ss,
                model.gamma(),
                None,
            );
            for (got, expected) in gpu_sim_results.iter().zip(cpu_block.results.iter()) {
                assert!(
                    (got - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                    "gpu-sim mismatch: got={got}, expected={expected}"
                );
            }

            let fallback_results = splmm_raw_assoc_cpu_fallback_from_packed_source(
                &packed_flat,
                &chunk.kept_local_rows,
                &chunk.alt_freq,
                n_samples_full,
                &sample_indices,
                sample_identity,
                &model,
                &score_f32,
                &packed_byte_lut().code4,
                &decode_plan,
                None,
            );
            for (got, expected) in fallback_results.iter().zip(cpu_block.results.iter()) {
                assert!(
                    (got - expected).abs() <= 1e-12,
                    "fallback mismatch: got={got}, expected={expected}"
                );
            }

            if let Ok(gpu_ctx) = crate::bed2bit_gpu::Bed2BitGpuContext::global() {
                let gpu_rhs = gpu_ctx
                    .prepare_rhs_with_sample_idx_f32(
                        &score_f32,
                        n_samples_full,
                        1,
                        sample_identity,
                        &sample_indices,
                    )
                    .unwrap();
                let mut live_dots = Vec::new();
                let mut timing = SplmmPackedScanTiming::default();
                let mut ok_chunks = 0u64;
                let mut fb_chunks = 0u64;
                let mut fb_warned = false;
                let live_results = splmm_raw_eval_approx_gpu_chunk(
                    &gpu_ctx,
                    &gpu_rhs,
                    &packed_flat,
                    &chunk,
                    n_samples_full,
                    bytes_per_snp,
                    &sample_indices,
                    sample_identity,
                    &model,
                    &score_f32,
                    &packed_byte_lut().code4,
                    &decode_plan,
                    None,
                    &mut live_dots,
                    &mut timing,
                    false,
                    &mut ok_chunks,
                    &mut fb_chunks,
                    &mut fb_warned,
                );
                assert_eq!(ok_chunks, 1);
                assert_eq!(fb_chunks, 0);
                for (got, expected) in live_results.iter().zip(cpu_block.results.iter()) {
                    assert!(
                        (got - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                        "live-gpu mismatch: got={got}, expected={expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn splmm_raw_exact_gpu_fused_matches_cpu_exact_scan() {
        let n_samples_full = 12usize;
        let n_snps = 10usize;
        let bytes_per_snp = n_samples_full.div_ceil(4);
        let mut packed_flat = vec![0u8; n_snps * bytes_per_snp];
        for r in 0..n_snps {
            for s in 0..n_samples_full {
                let code: u8 = if r == 2 {
                    0b00 // monomorphic, filtered by MAF
                } else {
                    match (r * 7 + s * 5) % 11 {
                        0 => 0b01, // missing
                        1..=3 => 0b00,
                        4..=7 => 0b10,
                        _ => 0b11,
                    }
                };
                packed_flat[r * bytes_per_snp + (s / 4)] |= code << ((s % 4) * 2);
            }
        }

        for sample_identity in [true, false] {
            let sample_indices: Vec<usize> = if sample_identity {
                (0..n_samples_full).collect()
            } else {
                vec![11, 2, 7, 0, 9, 4, 1, 6, 8, 3]
            };
            let n = sample_indices.len();
            let p_cov = 2usize;
            let p = p_cov + 1;
            let mut x_cov = vec![0.0_f64; n * p_cov];
            let mut y = vec![0.0_f64; n];
            for i in 0..n {
                let f = (i as f64) + 1.0;
                x_cov[i * p_cov] = (f * 0.37).sin();
                x_cov[i * p_cov + 1] = (f * 0.61).cos();
                y[i] = 1.5 + 0.4 * x_cov[i * p_cov] - 0.3 * x_cov[i * p_cov + 1] + (f * 0.91).sin();
            }
            let x_design = build_design_with_intercept(Some(&x_cov), n, p_cov);
            // Build a non-diagonal SPD sparse GRM.
            let mut col_ptr = Vec::with_capacity(n + 1);
            let mut row_indices = Vec::new();
            let mut values = Vec::new();
            col_ptr.push(0u64);
            for col in 0..n {
                row_indices.push(col as u32);
                values.push(1.2 + 0.05 * (col as f64));
                if col + 1 < n {
                    row_indices.push((col + 1) as u32);
                    values.push(0.25 * if col % 2 == 0 { 1.0 } else { -0.5 });
                }
                col_ptr.push(row_indices.len() as u64);
            }
            let csc = crate::spgrm::SparseGrmCsc {
                n_samples: n,
                nnz: row_indices.len(),
                col_ptr,
                row_indices,
                values,
            };
            let factor = crate::cholesky::sparse_cholesky_from_jxgrm_csc(&csc, 0.5).unwrap();
            let mut solve_ws = factor.make_solve_workspace(p.max(1)).unwrap();
            let null_state =
                build_sparse_splmm_null_state(&factor, &x_design, &y, &mut solve_ws, None).unwrap();
            let score_f32 = cast_f64_slice_to_f32(&null_state.null_model.py).unwrap();
            let sigma2 = null_state.null_model.ypy / null_state.null_model.df;
            let excluded = if sample_identity {
                None
            } else {
                precompute_excluded_sample_indices(n_samples_full, &sample_indices)
            };
            let decode_plan = AdditiveDecodePlan::from_sample_indices(n_samples_full, &sample_indices);

            let mut cpu_ws = ExactScanBlockWorkspace::new(
                &factor,
                n,
                p,
                n_snps,
                1,
                &null_state.null_model.xt_w_x_chol,
            )
            .unwrap();
            let mut cpu_payloads = Vec::<SplmmRawTsvBlockPayload>::new();
            let mut cpu_timing = SplmmPackedScanTiming::default();
            let mut cpu_sink = |payload: SplmmRawTsvBlockPayload| -> Result<(), String> {
                cpu_payloads.push(payload);
                Ok(())
            };
            splmm_raw_scan_exact_block_single_buffer(
                &factor,
                &mut cpu_ws,
                &mut solve_ws,
                &x_design,
                &null_state.x_design_col_major,
                &null_state.null_model.py,
                &score_f32,
                null_state.null_model.ypy,
                null_state.null_model.df,
                &null_state.null_model.xt_w_x_chol,
                &packed_flat,
                0,
                n_snps,
                n_samples_full,
                &sample_indices,
                sample_identity,
                excluded.as_deref(),
                0.01,
                0.5,
                0.0,
                false,
                &[],
                None,
                &decode_plan,
                1,
                None,
                &mut cpu_timing,
                false,
                &mut cpu_sink,
            )
            .unwrap();
            assert_eq!(cpu_payloads.len(), 1);
            let cpu_block = &cpu_payloads[0];
            assert!(!cpu_block.source_rows.is_empty());

            let mut chunk = SplmmApproxGpuChunk::with_capacity(n_snps, bytes_per_snp);
            splmm_raw_qc_and_pack_for_gpu(
                &packed_flat,
                0,
                n_snps,
                n_samples_full,
                &sample_indices,
                sample_identity,
                excluded.as_deref(),
                n,
                0.01,
                0.5,
                0.0,
                false,
                &[],
                None,
                None,
                false,
                &mut chunk,
            )
            .unwrap();
            assert_eq!(chunk.source_rows, cpu_block.source_rows);

            let w_inv_f32 = factor.dense_inv_sqrt_row_major_f32(None, 1).unwrap();
            let proj_cols = 1 + p;
            let mut proj_sub = vec![0.0_f32; n * proj_cols];
            for i in 0..n {
                proj_sub[i * proj_cols] = score_f32[i];
                for j in 0..p {
                    proj_sub[i * proj_cols + 1 + j] = null_state.x_vinv_col[j * n + i] as f32;
                }
            }
            let kept = chunk.source_rows.len();
            let mut sim_d = vec![0.0_f64; kept];
            let mut sim_proj = vec![0.0_f32; kept * proj_cols];
            for r in 0..kept {
                let local_row = chunk.kept_local_rows[r] as usize;
                let lut = &chunk.lut4[r * 4..(r + 1) * 4];
                let mut g = vec![0.0_f32; n];
                for (out_j, &sid) in sample_indices.iter().enumerate() {
                    let b = packed_flat[local_row * bytes_per_snp + (sid / 4)];
                    let code = ((b >> ((sid % 4) * 2)) & 0x03) as usize;
                    g[out_j] = lut[code];
                }
                let mut d_acc = 0.0_f64;
                for c in 0..n {
                    let mut dot = 0.0_f32;
                    for i in 0..n {
                        dot += g[i] * w_inv_f32[i * n + c];
                    }
                    let df = dot as f64;
                    d_acc += df * df;
                }
                sim_d[r] = d_acc;
                for k in 0..proj_cols {
                    let mut dot = 0.0_f32;
                    for i in 0..n {
                        dot += g[i] * proj_sub[i * proj_cols + k];
                    }
                    sim_proj[r * proj_cols + k] = dot;
                }
            }
            let sim_results = splmm_raw_assoc_from_exact_gpu_fused(
                &sim_d,
                &sim_proj,
                p,
                sigma2,
                &null_state.null_model.xt_w_x_chol,
                None,
            );
            for (got, expected) in sim_results.iter().zip(cpu_block.results.iter()) {
                assert!(
                    (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                    "exact gpu-sim mismatch (identity={sample_identity}): got={got}, expected={expected}"
                );
            }

            if let Ok(gpu_ctx) = crate::bed2bit_gpu::Bed2BitGpuContext::global() {
                let rhs_u_sqrtw = gpu_ctx
                    .prepare_rhs_with_sample_idx_f32(
                        &w_inv_f32,
                        n_samples_full,
                        n,
                        sample_identity,
                        &sample_indices,
                    )
                    .unwrap();
                let rhs_proj = gpu_ctx
                    .prepare_rhs_with_sample_idx_f32(
                        &proj_sub,
                        n_samples_full,
                        proj_cols,
                        sample_identity,
                        &sample_indices,
                    )
                    .unwrap();
                let mut live_d = Vec::new();
                let mut live_proj = Vec::new();
                let mut live_ws: Option<ExactScanBlockWorkspace> = None;
                let mut timing = SplmmPackedScanTiming::default();
                let mut ok_chunks = 0u64;
                let mut fb_chunks = 0u64;
                let mut fb_warned = false;
                let live_results = splmm_raw_eval_exact_gpu_chunk(
                    &gpu_ctx,
                    &rhs_u_sqrtw,
                    &rhs_proj,
                    &packed_flat,
                    &chunk,
                    n_samples_full,
                    bytes_per_snp,
                    &sample_indices,
                    sample_identity,
                    &factor,
                    &mut live_ws,
                    n_snps,
                    &mut solve_ws,
                    &x_design,
                    &null_state.x_design_col_major,
                    &score_f32,
                    sigma2,
                    &null_state.null_model.xt_w_x_chol,
                    p,
                    &decode_plan,
                    1,
                    None,
                    &mut live_d,
                    &mut live_proj,
                    &mut timing,
                    false,
                    &mut ok_chunks,
                    &mut fb_chunks,
                    &mut fb_warned,
                )
                .unwrap();
                assert_eq!(ok_chunks, 1);
                assert_eq!(fb_chunks, 0);
                assert!(live_ws.is_none());
                for (got, expected) in live_results.iter().zip(cpu_block.results.iter()) {
                    assert!(
                        (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                        "exact live-gpu mismatch (identity={sample_identity}): got={got}, expected={expected}"
                    );
                }
            }
        }
    }
}
