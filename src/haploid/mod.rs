//! Isolated whole-chromosome PBWT IBD segmentation & multi-parent ancestry
//! painting module (`--only-ibd`).
//!
//! Deliberately isolated from `src/imp` so imputation memory/runtime
//! optimizations remain untouched. Produces compact Rust-native sparse binary
//! archives (`JHIBD01` and compact `JHIBD02`) designed for downstream `src/hgwas` computation.

pub mod ancestry;
pub mod ibd;
pub mod mott;
pub mod naohmm;
pub mod oop;
pub mod pbwt;
pub mod phasing;
pub mod post;
pub mod sparse_io;
pub mod types;

use crate::imp::types::{PhaseSetId, VariantRow};
use crate::imp_reader::ImpReader;
use ancestry::{
    paint_chromosome_ancestry_fb_cancellable, paint_chromosome_ancestry_with_divergent_cancellable,
    paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable,
    ChromosomeAncestryBinsSparse,
};
use flate2::write::GzEncoder;
use flate2::Compression;
use ibd::{build_sparse_ibd_kinship_csr, detect_chromosome_ibd_cancellable};
use mott::{
    paint_chromosome_mott_cancellable, select_even_marker_indices, MottCoreConfig,
    MottPosteriorMatrix, MottSegmentDiagnostic,
};
use naohmm::{
    paint_chromosome_naohmm_cancellable, NaohmmCoreConfig, NaohmmSampleDiagnosticAcc,
    NaohmmStepPosteriorRecord,
};
use oop::{discover_chromosome_oop_panel, OopTrackWindowRecord};
use phasing::{phase_unphased_diploids_one_pass, DisjointPhaseBlock, SampleHaplotypeLayout};
use rayon::prelude::*;
use sparse_io::{
    write_segments_tsv_gz_parallel, write_sparse_archive_v2_with_threads,
    write_sparse_archive_v3_with_threads, write_sparse_archive_v5_with_threads,
    write_sparse_archive_with_threads, HaploidSparseArchive, HaploidSparsePayload,
};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use types::{
    AncestryModel, AncestrySegment, BitHaplotypeMatrix, DivergentSegment, GeneticMap,
    HaploidIbdConfig, HaploidIbdMode, HaploidIbdProgress, HaploidIbdSummary, IbdSegment,
    PloidyMode,
};

#[inline]
fn is_cancelled(cancelled: Option<&AtomicBool>) -> bool {
    cancelled
        .map(|flag| flag.load(Ordering::Relaxed))
        .unwrap_or(false)
}

/// Main entry point for `jx ibd` without a progress callback.
pub fn run_haploid_ibd(config: HaploidIbdConfig) -> Result<HaploidIbdSummary, String> {
    run_haploid_ibd_with_progress(config, |_| Ok(()))
}

/// Main entry point for `jx ibd` with stage-level progress callbacks.
pub fn run_haploid_ibd_with_progress<F>(
    config: HaploidIbdConfig,
    on_progress: F,
) -> Result<HaploidIbdSummary, String>
where
    F: FnMut(&HaploidIbdProgress) -> Result<(), String>,
{
    run_haploid_ibd_with_progress_and_cancel(config, on_progress, None)
}

/// Main entry point for `jx ibd` with stage-level progress callbacks and
/// cooperative cancellation (`AtomicBool`) checked inside long-running loops:
/// streams one chromosome at a time, filters to biallelic markers,
/// auto-classifies inbred/DH vs diploid samples, runs 1-pass PBWT phasing on
/// unphased diploids (and across disjoint VCF PS phase blocks), and dispatches
/// to either all-vs-all pairwise IBD (no `--ref`) or multi-parent ancestry
/// painting (with `--ref`).
pub fn run_haploid_ibd_with_progress_and_cancel<F>(
    config: HaploidIbdConfig,
    mut on_progress: F,
    cancelled: Option<&AtomicBool>,
) -> Result<HaploidIbdSummary, String>
where
    F: FnMut(&HaploidIbdProgress) -> Result<(), String>,
{
    let started = Instant::now();
    if config.target.as_os_str().is_empty() {
        return Err("--only-ibd requires a target genotype input".to_owned());
    }
    if config.output.as_os_str().is_empty() {
        return Err("jx ibd requires an output path (--out)".to_owned());
    }
    if config.ancestry_top_donors == 0 || config.ancestry_top_donors >= u32::MAX as usize {
        return Err(format!(
            "ancestry_top_donors must be in 1..{}, got {}",
            u32::MAX,
            config.ancestry_top_donors
        ));
    }
    if !config.max_mismatch_rate.is_finite()
        || config.max_mismatch_rate < 0.0
        || config.max_mismatch_rate >= 0.5
    {
        return Err(format!(
            "max_mismatch_rate must be in [0, 0.5), got {}",
            config.max_mismatch_rate
        ));
    }
    let threads = config.threads.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|err| format!("build haploid thread pool ({threads} threads): {err}"))?;

    let map = match &config.map {
        Some(path) => GeneticMap::from_plink_file(path, config.cm_per_mb)?,
        None => GeneticMap::constant(config.cm_per_mb),
    };

    let mut target_reader = ImpReader::open(&config.target)?;
    target_reader.set_vcf_parse_threads(threads)?;
    let target_sample_ids = target_reader.sample_ids().to_vec();
    if target_sample_ids.is_empty() {
        return Err("target genotype file contains no samples".to_owned());
    }

    let mode = if config.reference.is_some() {
        HaploidIbdMode::MultiParentAncestry
    } else {
        HaploidIbdMode::PairwiseIbd
    };
    if mode == HaploidIbdMode::MultiParentAncestry && config.ancestry_model == AncestryModel::Mott {
        MottCoreConfig::from_ibd_config(&config)?;
        if config.mott_write_posterior && target_sample_ids.len() != 1 {
            return Err(format!(
                "--mott-write-posterior requires exactly 1 target sample, got {}",
                target_sample_ids.len()
            ));
        }
    }
    if mode == HaploidIbdMode::MultiParentAncestry && config.ancestry_model == AncestryModel::Naohmm
    {
        NaohmmCoreConfig::from_ibd_config(&config)?;
    }
    if config.viterbi_emit_posterior {
        if mode != HaploidIbdMode::MultiParentAncestry {
            return Err(
                "--viterbi-emit-posterior requires multi-parent ancestry mode (-ref/--reference)"
                    .to_owned(),
            );
        }
        if config.ancestry_model != AncestryModel::Viterbi {
            return Err(
                "--viterbi-emit-posterior is only supported with --ancestry-model viterbi"
                    .to_owned(),
            );
        }
    }
    if config.discover_oop {
        if mode != HaploidIbdMode::MultiParentAncestry {
            return Err(
                "--discover-oop requires multi-parent ancestry mode (-ref/--reference)".to_owned(),
            );
        }
        if config.ancestry_model != AncestryModel::Viterbi {
            return Err(
                "--discover-oop is currently only supported with --ancestry-model viterbi"
                    .to_owned(),
            );
        }
        if config.oop_window_bp < 100_000 {
            return Err(format!(
                "oop_window_bp must be >= 100000, got {}",
                config.oop_window_bp
            ));
        }
        if config.oop_max_tracks == 0 {
            return Err("oop_max_tracks must be >= 1".to_owned());
        }
        if config.oop_min_cluster_size < 2 {
            return Err(format!(
                "oop_min_cluster_size must be >= 2, got {}",
                config.oop_min_cluster_size
            ));
        }
        if !config.oop_max_mismatch_rate.is_finite()
            || config.oop_max_mismatch_rate <= 0.0
            || config.oop_max_mismatch_rate >= 0.5
        {
            return Err(format!(
                "oop_max_mismatch_rate must be in (0, 0.5), got {}",
                config.oop_max_mismatch_rate
            ));
        }
        if !config.oop_merge_mismatch_rate.is_finite()
            || config.oop_merge_mismatch_rate <= 0.0
            || config.oop_merge_mismatch_rate >= 0.5
        {
            return Err(format!(
                "oop_merge_mismatch_rate must be in (0, 0.5), got {}",
                config.oop_merge_mismatch_rate
            ));
        }
        if !config.oop_min_founder_dist.is_finite()
            || config.oop_min_founder_dist <= 0.0
            || config.oop_min_founder_dist >= 0.5
        {
            return Err(format!(
                "oop_min_founder_dist must be in (0, 0.5), got {}",
                config.oop_min_founder_dist
            ));
        }
        if !config.oop_min_jaccard.is_finite() || !(0.0..=1.0).contains(&config.oop_min_jaccard) {
            return Err(format!(
                "oop_min_jaccard must be in [0, 1], got {}",
                config.oop_min_jaccard
            ));
        }
    }

    let mut ref_reader_opt = if let Some(ref_path) = &config.reference {
        let mut r = ImpReader::open(ref_path)?;
        r.set_vcf_parse_threads(threads)?;
        Some(r)
    } else {
        None
    };
    let mut reference_sample_ids = ref_reader_opt
        .as_ref()
        .map(|r| r.sample_ids().to_vec())
        .unwrap_or_default();

    // Binary PLINK (BED/PGEN) encodings only represent biallelic calls, so they
    // can safely use `next_biallelic_reference_row()` (O(1) shape validation).
    // Text formats (VCF/HapMap) must use `next_row()` so out-of-range alleles
    // such as `0|2` on a biallelic site still fail validation.
    let target_fast_binary_read = is_binary_plink_input(&config.target);
    let mut target_pending: Option<VariantRow> = pool.install(|| {
        if target_fast_binary_read {
            target_reader.next_biallelic_reference_row()
        } else {
            target_reader.next_row()
        }
    })?;
    let ref_fast_binary_read = config
        .reference
        .as_deref()
        .map(is_binary_plink_input)
        .unwrap_or(false);
    let mut ref_pending: Option<VariantRow> = match ref_reader_opt.as_mut() {
        Some(r) => pool.install(|| {
            if ref_fast_binary_read {
                r.next_biallelic_reference_row()
            } else {
                r.next_row()
            }
        })?,
        None => None,
    };
    // Bounded-memory disk-backed reference chromosome spool: zero I/O when
    // chromosomes match order, and strictly O(1 chromosome) RAM when target
    // and reference chromosome orders differ or target has missing chroms.
    let mut ref_chrom_spool = RefChromSpool::new();

    let mut chrom_names: Vec<String> = Vec::new();
    let mut raw_target_markers_scanned: u64 = 0;
    let mut markers_processed: u64 = 0;
    let mut aligned_exact_markers: u64 = 0;
    let mut aligned_swapped_markers: u64 = 0;
    let mut aligned_incompatible_markers: u64 = 0;
    let mut mott_informative_markers: u64 = 0;
    let mut mott_selected_markers: u64 = 0;
    let mut total_genome_cm: f64 = 0.0;
    let mut last_inbred_count: usize = 0;
    let mut last_diploid_count: usize = 0;
    let mut target_is_inbred_any = vec![true; target_sample_ids.len()];

    let mut all_ibd_segments: Vec<IbdSegment> = Vec::new();
    let mut all_ancestry_segments: Vec<AncestrySegment> = Vec::new();
    let mut all_divergent_segments: Vec<DivergentSegment> = Vec::new();
    let mut all_soft_chrom_bins: Vec<ChromosomeAncestryBinsSparse> = Vec::new();
    let mut max_oop_tracks: usize = 0;
    let mut all_oop_records: Vec<OopTrackWindowRecord> = Vec::new();
    let mut total_sparse_bins: u64 = 0;
    let mut total_sparse_nnz: u64 = 0;
    let mut all_mott_posteriors: Vec<MottPosteriorMatrix> = Vec::new();
    let mut all_mott_diagnostics: Vec<MottSegmentDiagnostic> = Vec::new();
    let mut all_naohmm_diagnostics: Vec<NaohmmSampleDiagnosticAcc> =
        vec![NaohmmSampleDiagnosticAcc::default(); target_sample_ids.len()];
    let mut step_post_writer: Option<NaohmmStepPosteriorStreamWriter> = if mode
        == HaploidIbdMode::MultiParentAncestry
        && config.ancestry_model == AncestryModel::Naohmm
        && config.naohmm_write_step_posteriors
    {
        let sp_path = naohmm_step_posteriors_tsv_output_path(&config.output);
        Some(NaohmmStepPosteriorStreamWriter::create(sp_path)?)
    } else {
        None
    };

    let mut emit_progress = |stage: &str,
                             chrom: &str,
                             chrom_index: u64,
                             chrom_markers: u64,
                             raw_target_markers_done: u64,
                             markers_done: u64,
                             segments_found: u64| {
        if is_cancelled(cancelled) {
            return Err("Interrupted".to_owned());
        }
        on_progress(&HaploidIbdProgress {
            stage: stage.to_owned(),
            chrom: chrom.to_owned(),
            chrom_index,
            chrom_markers,
            raw_target_markers_done,
            markers_done,
            segments_found,
        })
    };

    emit_progress("prepare", "", 0, 0, 0, 0, 0)?;

    while let Some(first_row) = target_pending.take() {
        if is_cancelled(cancelled) {
            return Err("Interrupted".to_owned());
        }
        let chrom = first_row.meta.chrom.clone();
        let next_chrom_index = chrom_names.len() as u64 + 1;
        let cur_segs = match mode {
            HaploidIbdMode::PairwiseIbd => all_ibd_segments.len() as u64,
            HaploidIbdMode::MultiParentAncestry => all_ancestry_segments.len() as u64,
        };
        emit_progress(
            "load",
            &chrom,
            next_chrom_index,
            0,
            raw_target_markers_scanned,
            markers_processed,
            cur_segs,
        )?;

        let mut target_rows = Vec::new();
        let mut chrom_raw_target_rows: u64 = 1;
        if first_row.meta.alt_alleles.len() == 1 {
            target_rows.push(first_row);
        }
        pool.install(|| -> Result<(), String> {
            while let Some(next_row) = if target_fast_binary_read {
                target_reader.next_biallelic_reference_row()?
            } else {
                target_reader.next_row()?
            } {
                if (chrom_raw_target_rows & 4095) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_owned());
                }
                if next_row.meta.chrom == chrom {
                    chrom_raw_target_rows += 1;
                    if next_row.meta.alt_alleles.len() == 1 {
                        target_rows.push(next_row);
                    }
                } else {
                    target_pending = Some(next_row);
                    break;
                }
            }
            Ok(())
        })?;
        if target_rows.is_empty() {
            raw_target_markers_scanned += chrom_raw_target_rows;
            continue;
        }

        match mode {
            HaploidIbdMode::PairwiseIbd => {
                let chrom_idx = chrom_names.len() as u16;
                let chrom_index = chrom_idx as u64 + 1;
                let chrom_markers = target_rows.len() as u64;
                chrom_names.push(chrom.clone());

                emit_progress(
                    "encode",
                    &chrom,
                    chrom_index,
                    chrom_markers,
                    raw_target_markers_scanned,
                    markers_processed,
                    all_ibd_segments.len() as u64,
                )?;
                let (is_inbred, unphased_hets, disjoint_ps_blocks) = pool.install(|| {
                    classify_and_collect_hets(
                        &target_rows,
                        target_sample_ids.len(),
                        config.ploidy_mode,
                        config.inbred_het_threshold,
                    )
                });
                last_inbred_count = is_inbred.iter().filter(|&&b| b).count();
                last_diploid_count = target_sample_ids.len().saturating_sub(last_inbred_count);
                let layout = SampleHaplotypeLayout::from_inbred_flags(is_inbred);
                let (mut matrix, positions_bp, cm_positions) =
                    pool.install(|| encode_rows_to_matrix(&target_rows, &layout, &map));
                drop(target_rows);

                if cm_positions.len() >= 2 {
                    total_genome_cm +=
                        (cm_positions[cm_positions.len() - 1] - cm_positions[0]).max(0.0);
                }

                if unphased_hets.iter().any(|v| !v.is_empty())
                    || disjoint_ps_blocks
                        .iter()
                        .any(|b| b.iter().any(|x| !x.all_phased_markers.is_empty()))
                {
                    emit_progress(
                        "phase",
                        &chrom,
                        chrom_index,
                        chrom_markers,
                        raw_target_markers_scanned,
                        markers_processed,
                        all_ibd_segments.len() as u64,
                    )?;
                    phase_unphased_diploids_one_pass(
                        &mut matrix,
                        &layout,
                        &unphased_hets,
                        &disjoint_ps_blocks,
                    );
                }

                emit_progress(
                    "ibd",
                    &chrom,
                    chrom_index,
                    chrom_markers,
                    raw_target_markers_scanned,
                    markers_processed,
                    all_ibd_segments.len() as u64,
                )?;
                let segs = pool.install(|| {
                    detect_chromosome_ibd_cancellable(
                        &matrix,
                        &layout,
                        chrom_idx,
                        &positions_bp,
                        &cm_positions,
                        &config,
                        cancelled,
                    )
                })?;
                all_ibd_segments.extend(segs);
                raw_target_markers_scanned += chrom_raw_target_rows;
                markers_processed += matrix.n_markers as u64;
                emit_progress(
                    "chrom_done",
                    &chrom,
                    chrom_index,
                    chrom_markers,
                    raw_target_markers_scanned,
                    markers_processed,
                    all_ibd_segments.len() as u64,
                )?;
            }
            HaploidIbdMode::MultiParentAncestry => {
                let ref_reader = ref_reader_opt
                    .as_mut()
                    .expect("reference reader present in ancestry mode");
                let ref_rows = pool.install(|| {
                    take_reference_chromosome_rows(
                        &chrom,
                        ref_reader,
                        &mut ref_pending,
                        &mut ref_chrom_spool,
                        ref_fast_binary_read,
                        cancelled,
                    )
                })?;
                if ref_rows.is_empty() {
                    raw_target_markers_scanned += chrom_raw_target_rows;
                    continue;
                }

                let (mut aligned_pairs, align_stats) =
                    pool.install(|| align_chromosome_row_indices(&ref_rows, &target_rows, true));
                aligned_exact_markers += align_stats.exact;
                aligned_swapped_markers += align_stats.swapped;
                aligned_incompatible_markers += align_stats.incompatible;
                if aligned_pairs.is_empty() {
                    drop(ref_rows);
                    drop(target_rows);
                    raw_target_markers_scanned += chrom_raw_target_rows;
                    continue;
                }

                if config.ancestry_model == AncestryModel::Mott {
                    let (selected_pairs, chrom_informative) = pool.install(|| {
                        select_mott_aligned_pairs(
                            &ref_rows,
                            &aligned_pairs,
                            reference_sample_ids.len(),
                            config.mott_max_markers_per_chrom,
                            cancelled,
                        )
                    })?;
                    mott_informative_markers += chrom_informative;
                    aligned_pairs = selected_pairs;
                    if aligned_pairs.is_empty() {
                        drop(ref_rows);
                        drop(target_rows);
                        raw_target_markers_scanned += chrom_raw_target_rows;
                        continue;
                    }
                }

                let chrom_idx = chrom_names.len() as u16;
                let chrom_index = chrom_idx as u64 + 1;
                let chrom_markers = aligned_pairs.len() as u64;
                chrom_names.push(chrom.clone());

                emit_progress(
                    "encode",
                    &chrom,
                    chrom_index,
                    chrom_markers,
                    raw_target_markers_scanned,
                    markers_processed,
                    all_ancestry_segments.len() as u64,
                )?;
                let (ref_inbred, ref_unphased_hets, ref_ps_blocks) = pool.install(|| {
                    classify_and_collect_hets_with(
                        aligned_pairs.len(),
                        reference_sample_ids.len(),
                        config.ploidy_mode,
                        config.inbred_het_threshold,
                        |m| &ref_rows[aligned_pairs[m].ref_idx],
                    )
                });
                let (tgt_inbred, tgt_unphased_hets, tgt_ps_blocks) = pool.install(|| {
                    classify_and_collect_hets_with(
                        aligned_pairs.len(),
                        target_sample_ids.len(),
                        config.ploidy_mode,
                        config.inbred_het_threshold,
                        |m| &target_rows[aligned_pairs[m].target_idx],
                    )
                });
                for (dst, &flag) in target_is_inbred_any.iter_mut().zip(tgt_inbred.iter()) {
                    if !flag {
                        *dst = false;
                    }
                }
                last_inbred_count = tgt_inbred.iter().filter(|&&b| b).count();
                last_diploid_count = target_sample_ids.len().saturating_sub(last_inbred_count);

                let ref_layout = SampleHaplotypeLayout::from_inbred_flags(ref_inbred);
                let tgt_layout = SampleHaplotypeLayout::from_inbred_flags(tgt_inbred);
                let mut joint_inbred = ref_layout.is_inbred.clone();
                joint_inbred.extend_from_slice(&tgt_layout.is_inbred);
                let joint_layout = SampleHaplotypeLayout::from_inbred_flags(joint_inbred);

                let mut joint_unphased_hets = ref_unphased_hets;
                joint_unphased_hets.extend(tgt_unphased_hets);
                let mut joint_ps_blocks = ref_ps_blocks;
                joint_ps_blocks.extend(tgt_ps_blocks);

                let (mut joint_matrix, positions_bp, cm_positions) = pool.install(|| {
                    encode_joint_rows_to_matrix_indexed(
                        &ref_rows,
                        &target_rows,
                        &aligned_pairs,
                        &ref_layout,
                        &tgt_layout,
                        &map,
                    )
                });
                drop(ref_rows);
                drop(target_rows);

                if cm_positions.len() >= 2 {
                    total_genome_cm +=
                        (cm_positions[cm_positions.len() - 1] - cm_positions[0]).max(0.0);
                }

                if joint_unphased_hets.iter().any(|v| !v.is_empty())
                    || joint_ps_blocks
                        .iter()
                        .any(|b| b.iter().any(|x| !x.all_phased_markers.is_empty()))
                {
                    emit_progress(
                        "phase",
                        &chrom,
                        chrom_index,
                        chrom_markers,
                        raw_target_markers_scanned,
                        markers_processed,
                        all_ancestry_segments.len() as u64,
                    )?;
                    phase_unphased_diploids_one_pass(
                        &mut joint_matrix,
                        &joint_layout,
                        &joint_unphased_hets,
                        &joint_ps_blocks,
                    );
                }

                emit_progress(
                    "ancestry",
                    &chrom,
                    chrom_index,
                    chrom_markers,
                    raw_target_markers_scanned,
                    markers_processed,
                    all_ancestry_segments.len() as u64,
                )?;
                let analyzed_chrom_markers = match config.ancestry_model {
                    AncestryModel::Viterbi => {
                        let pass1_emit_posterior =
                            config.viterbi_emit_posterior && !config.discover_oop;
                        let (pass1_segs, pass1_divs, pass1_bins) = pool.install(|| {
                            if pass1_emit_posterior {
                                paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable(
                                    &joint_matrix,
                                    &ref_layout,
                                    &tgt_layout,
                                    chrom_idx,
                                    &positions_bp,
                                    &cm_positions,
                                    &config,
                                    cancelled,
                                    None,
                                    true,
                                )
                            } else {
                                paint_chromosome_ancestry_with_divergent_cancellable(
                                    &joint_matrix,
                                    &ref_layout,
                                    &tgt_layout,
                                    chrom_idx,
                                    &positions_bp,
                                    &cm_positions,
                                    &config,
                                    cancelled,
                                )
                            }
                        })?;
                        let (segs, divs, bins) = if config.discover_oop {
                            emit_progress(
                                "oop_discover",
                                &chrom,
                                chrom_index,
                                chrom_markers,
                                raw_target_markers_scanned,
                                markers_processed,
                                all_ancestry_segments.len() as u64,
                            )?;
                            if let Some(oop_panel) = pool.install(|| {
                                discover_chromosome_oop_panel(
                                    &joint_matrix,
                                    &ref_layout,
                                    &tgt_layout,
                                    &chrom,
                                    &positions_bp,
                                    &pass1_divs,
                                    &config,
                                    cancelled,
                                )
                            })? {
                                max_oop_tracks = max_oop_tracks.max(oop_panel.n_oop_tracks);
                                all_oop_records.extend(oop_panel.records);
                                emit_progress(
                                    "oop_pass2",
                                    &chrom,
                                    chrom_index,
                                    chrom_markers,
                                    raw_target_markers_scanned,
                                    markers_processed,
                                    all_ancestry_segments.len() as u64,
                                )?;
                                drop(pass1_segs);
                                drop(pass1_divs);
                                drop(pass1_bins);
                                pool.install(|| {
                                    paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable(
                                        &oop_panel.augmented_matrix,
                                        &oop_panel.augmented_ref_layout,
                                        &tgt_layout,
                                        chrom_idx,
                                        &positions_bp,
                                        &cm_positions,
                                        &config,
                                        cancelled,
                                        Some(&oop_panel.scope),
                                        config.viterbi_emit_posterior,
                                    )
                                })?
                            } else if config.viterbi_emit_posterior {
                                // No OOP tracks discovered on this chromosome: compute soft
                                // posteriors on the final ordinary Viterbi decoding.
                                drop(pass1_segs);
                                drop(pass1_divs);
                                drop(pass1_bins);
                                pool.install(|| {
                                    paint_chromosome_ancestry_with_divergent_scoped_posterior_cancellable(
                                        &joint_matrix,
                                        &ref_layout,
                                        &tgt_layout,
                                        chrom_idx,
                                        &positions_bp,
                                        &cm_positions,
                                        &config,
                                        cancelled,
                                        None,
                                        true,
                                    )
                                })?
                            } else {
                                (pass1_segs, pass1_divs, pass1_bins)
                            }
                        } else {
                            (pass1_segs, pass1_divs, pass1_bins)
                        };
                        all_ancestry_segments.extend(segs);
                        all_divergent_segments.extend(divs);
                        total_sparse_bins += bins.bin_starts_bp.len() as u64;
                        total_sparse_nnz += bins.dosage.len() as u64;
                        if config.viterbi_emit_posterior {
                            all_soft_chrom_bins.push(bins);
                        } else {
                            drop(bins);
                        }
                        joint_matrix.n_markers as u64
                    }
                    AncestryModel::Mott => {
                        let mott_out = pool.install(|| {
                            paint_chromosome_mott_cancellable(
                                &joint_matrix,
                                &ref_layout,
                                &tgt_layout,
                                chrom_idx,
                                &positions_bp,
                                &cm_positions,
                                &config,
                                cancelled,
                            )
                        })?;
                        all_ancestry_segments.extend(mott_out.segments);
                        total_sparse_bins += mott_out.bins.bin_starts_bp.len() as u64;
                        total_sparse_nnz += mott_out.bins.dosage.len() as u64;
                        drop(mott_out.bins);
                        all_mott_diagnostics.extend(mott_out.diagnostics);
                        if let Some(post) = mott_out.posterior {
                            all_mott_posteriors.push(post);
                        }
                        mott_selected_markers += mott_out.selected_markers as u64;
                        mott_out.selected_markers as u64
                    }
                    AncestryModel::Naohmm => {
                        let naohmm_out = pool.install(|| {
                            paint_chromosome_naohmm_cancellable(
                                &joint_matrix,
                                &ref_layout,
                                &tgt_layout,
                                chrom_idx,
                                &positions_bp,
                                &cm_positions,
                                &config,
                                cancelled,
                            )
                        })?;
                        all_ancestry_segments.extend(naohmm_out.segments);
                        all_divergent_segments.extend(naohmm_out.divergent_segments);
                        total_sparse_bins += naohmm_out.bins.bin_starts_bp.len() as u64;
                        total_sparse_nnz += naohmm_out.bins.dosage.len() as u64;
                        drop(naohmm_out.bins);
                        for (dst, src) in all_naohmm_diagnostics
                            .iter_mut()
                            .zip(naohmm_out.sample_diagnostics.iter())
                        {
                            dst.add_assign(src);
                        }
                        if let Some(writer) = step_post_writer.as_mut() {
                            writer.write_records(
                                &naohmm_out.step_posteriors,
                                &target_sample_ids,
                                &reference_sample_ids,
                                &chrom,
                                cancelled,
                            )?;
                        }
                        joint_matrix.n_markers as u64
                    }
                    AncestryModel::Fb => {
                        let (segs, divs, bins) = pool.install(|| {
                            paint_chromosome_ancestry_fb_cancellable(
                                &joint_matrix,
                                &ref_layout,
                                &tgt_layout,
                                chrom_idx,
                                &positions_bp,
                                &cm_positions,
                                &config,
                                Some((&map, chrom.as_str())),
                                cancelled,
                            )
                        })?;
                        all_ancestry_segments.extend(segs);
                        all_divergent_segments.extend(divs);
                        total_sparse_bins += bins.bin_starts_bp.len() as u64;
                        total_sparse_nnz += bins.dosage.len() as u64;
                        all_soft_chrom_bins.push(bins);
                        joint_matrix.n_markers as u64
                    }
                };
                raw_target_markers_scanned += chrom_raw_target_rows;
                markers_processed += analyzed_chrom_markers;
                emit_progress(
                    "chrom_done",
                    &chrom,
                    chrom_index,
                    chrom_markers,
                    raw_target_markers_scanned,
                    markers_processed,
                    all_ancestry_segments.len() as u64,
                )?;
            }
        }
    }

    if mode == HaploidIbdMode::MultiParentAncestry && markers_processed == 0 {
        return Err(
            "no overlapping biallelic markers found between target and reference panel".to_owned(),
        );
    }

    let (segments_written, sparse_bins_written, sparse_nnz, payload) = match mode {
        HaploidIbdMode::PairwiseIbd => {
            emit_progress(
                "kinship",
                "",
                chrom_names.len() as u64,
                0,
                raw_target_markers_scanned,
                markers_processed,
                all_ibd_segments.len() as u64,
            )?;
            let kinship_csr = pool.install(|| {
                build_sparse_ibd_kinship_csr(
                    target_sample_ids.len(),
                    total_genome_cm,
                    &all_ibd_segments,
                )
            });
            let segs_n = all_ibd_segments.len() as u64;
            let nnz = kinship_csr.col_idx.len() as u64;
            (
                segs_n,
                0u64,
                nnz,
                HaploidSparsePayload::PairwiseIbd {
                    segments: all_ibd_segments,
                    kinship_csr,
                },
            )
        }
        HaploidIbdMode::MultiParentAncestry => {
            let segs_n = all_ancestry_segments.len() as u64;
            (
                segs_n,
                total_sparse_bins,
                total_sparse_nnz,
                HaploidSparsePayload::MultiParentAncestry {
                    segments: all_ancestry_segments,
                    chrom_bins: all_soft_chrom_bins,
                },
            )
        }
    };

    let n_known_reference_samples = reference_sample_ids.len();
    if max_oop_tracks > 0 {
        for k in 1..=max_oop_tracks {
            reference_sample_ids.push(format!("OOP_{k}"));
        }
    }
    let write_v5_ancestry = mode == HaploidIbdMode::MultiParentAncestry
        && (config.ancestry_model == AncestryModel::Fb
            || (config.ancestry_model == AncestryModel::Viterbi && config.viterbi_emit_posterior));
    let mut payload = payload;
    if write_v5_ancestry {
        if let HaploidSparsePayload::MultiParentAncestry { chrom_bins, .. } = &mut payload {
            let total_parents = reference_sample_ids.len();
            for cb in chrom_bins.iter_mut() {
                cb.n_parents = total_parents;
            }
        }
    }
    let write_v3_ancestry = mode == HaploidIbdMode::MultiParentAncestry
        && !write_v5_ancestry
        && matches!(
            config.ancestry_model,
            AncestryModel::Viterbi | AncestryModel::Naohmm
        );
    let archive = HaploidSparseArchive {
        version: if write_v5_ancestry {
            5
        } else if write_v3_ancestry {
            3
        } else {
            2
        },
        mode,
        target_sample_ids: target_sample_ids.clone(),
        reference_sample_ids: reference_sample_ids.clone(),
        chrom_names: chrom_names.clone(),
        payload,
        divergent_segments: if write_v5_ancestry || write_v3_ancestry {
            Some(all_divergent_segments)
        } else {
            None
        },
    };

    emit_progress(
        "write",
        "",
        chrom_names.len() as u64,
        0,
        raw_target_markers_scanned,
        markers_processed,
        segments_written,
    )?;
    let output_path = normalize_jhibd_output_path(&config.output);
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    pool.install(|| match mode {
        HaploidIbdMode::MultiParentAncestry if write_v5_ancestry => {
            write_sparse_archive_v5_with_threads(
                &output_path,
                &archive,
                archive.divergent_segments.as_deref().unwrap_or(&[]),
                &target_is_inbred_any,
                sparse_bins_written,
                config.fb_dosage_encoding,
                threads,
            )
        }
        HaploidIbdMode::MultiParentAncestry if write_v3_ancestry => {
            write_sparse_archive_v3_with_threads(
                &output_path,
                &archive,
                archive.divergent_segments.as_deref().unwrap_or(&[]),
                &target_is_inbred_any,
                sparse_bins_written,
                threads,
            )
        }
        HaploidIbdMode::MultiParentAncestry => write_sparse_archive_v2_with_threads(
            &output_path,
            &archive,
            &target_is_inbred_any,
            sparse_bins_written,
            threads,
        ),
        HaploidIbdMode::PairwiseIbd => {
            write_sparse_archive_with_threads(&output_path, &archive, threads)
        }
    })?;

    let tsv_path = if config.write_tsv {
        let mut p = output_path.clone();
        let file_name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("haploid_ibd");
        p.set_file_name(format!("{file_name}.tsv.gz"));
        pool.install(|| write_segments_tsv_gz_parallel(&p, &archive, threads, cancelled))?;
        Some(p.to_string_lossy().into_owned())
    } else {
        None
    };

    let posterior_path = if mode == HaploidIbdMode::MultiParentAncestry
        && config.ancestry_model == AncestryModel::Mott
        && config.mott_write_posterior
    {
        let post_path = posterior_tsv_output_path(&config.output);
        write_mott_posterior_tsv_atomic(&post_path, &all_mott_posteriors, cancelled)?;
        Some(post_path.to_string_lossy().into_owned())
    } else {
        None
    };

    let mott_diagnostics_path = if mode == HaploidIbdMode::MultiParentAncestry
        && config.ancestry_model == AncestryModel::Mott
        && config.mott_write_diagnostics
    {
        let diagnostics_path = mott_diagnostics_tsv_output_path(&config.output);
        write_mott_diagnostics_tsv_atomic(&diagnostics_path, &all_mott_diagnostics, cancelled)?;
        Some(diagnostics_path.to_string_lossy().into_owned())
    } else {
        None
    };

    let naohmm_diagnostics_path = if mode == HaploidIbdMode::MultiParentAncestry
        && config.ancestry_model == AncestryModel::Naohmm
        && config.naohmm_write_diagnostics
    {
        let diagnostics_path = naohmm_diagnostics_tsv_output_path(&config.output);
        write_naohmm_diagnostics_tsv_atomic(
            &diagnostics_path,
            &target_sample_ids,
            &all_naohmm_diagnostics,
            cancelled,
        )?;
        Some(diagnostics_path.to_string_lossy().into_owned())
    } else {
        None
    };

    let naohmm_step_posteriors_path = match step_post_writer {
        Some(writer) => Some(writer.finish()?.to_string_lossy().into_owned()),
        None => None,
    };

    let oop_tracks_path = if mode == HaploidIbdMode::MultiParentAncestry && config.discover_oop {
        let tracks_path = oop_tracks_tsv_output_path(&config.output);
        write_oop_tracks_tsv_atomic(
            &tracks_path,
            &all_oop_records,
            &reference_sample_ids[..n_known_reference_samples],
            cancelled,
        )?;
        Some(tracks_path.to_string_lossy().into_owned())
    } else {
        None
    };

    emit_progress(
        "complete",
        "",
        chrom_names.len() as u64,
        0,
        raw_target_markers_scanned,
        markers_processed,
        segments_written,
    )?;

    Ok(HaploidIbdSummary {
        mode,
        chromosomes: chrom_names.len(),
        markers_processed,
        target_samples: target_sample_ids.len(),
        reference_samples: reference_sample_ids.len(),
        inbred_samples: last_inbred_count,
        diploid_samples: last_diploid_count,
        segments_written,
        sparse_bins_written,
        sparse_nnz,
        output_path: output_path.to_string_lossy().into_owned(),
        tsv_path,
        posterior_path,
        mott_diagnostics_path,
        naohmm_diagnostics_path,
        naohmm_step_posteriors_path,
        oop_tracks_discovered: max_oop_tracks,
        oop_tracks_path,
        aligned_exact_markers,
        aligned_swapped_markers,
        aligned_incompatible_markers,
        mott_informative_markers,
        mott_selected_markers,
        elapsed_s: started.elapsed().as_secs_f64(),
    })
}

static SPOOL_COUNTER: AtomicU64 = AtomicU64::new(0);
static MOTT_POSTERIOR_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static MOTT_DIAGNOSTICS_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static NAOHMM_DIAGNOSTICS_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static NAOHMM_STEP_POST_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static OOP_TRACKS_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Disk-backed per-chromosome reference spool that keeps peak RAM strictly
/// bounded to a single chromosome even when target and reference files have
/// different chromosome orders or target contains chromosomes absent from ref.
///
/// Uses explicit `Option<VariantRow>` framing (`None` end-of-stream sentinel)
/// plus an expected row count so truncated or corrupted spool files always fail
/// with an explicit error rather than silently returning partial rows.
struct RefChromSpool {
    files: HashMap<String, (PathBuf, u64)>,
}

impl RefChromSpool {
    fn new() -> Self {
        Self {
            files: HashMap::new(),
        }
    }

    fn take(&mut self, chrom: &str) -> Result<Option<Vec<VariantRow>>, String> {
        let Some((path, expected_count)) = self.files.remove(chrom) else {
            return Ok(None);
        };
        let file = File::open(&path)
            .map_err(|err| format!("open reference spool {}: {err}", path.display()))?;
        let mut decoder = zstd::stream::Decoder::new(BufReader::new(file))
            .map_err(|err| format!("init reference spool decoder {}: {err}", path.display()))?;
        let mut rows = Vec::with_capacity(expected_count as usize);
        loop {
            match bincode::deserialize_from::<_, Option<VariantRow>>(&mut decoder) {
                Ok(Some(row)) => rows.push(row),
                Ok(None) => break,
                Err(err) => {
                    let _ = std::fs::remove_file(&path);
                    return Err(format!(
                        "truncated or corrupted reference spool {}: {err}",
                        path.display()
                    ));
                }
            }
        }
        let _ = std::fs::remove_file(&path);
        if rows.len() as u64 != expected_count {
            return Err(format!(
                "reference spool {} row count mismatch: expected {expected_count}, read {}",
                path.display(),
                rows.len()
            ));
        }
        Ok(Some(rows))
    }

    fn create_writer(
        &mut self,
        chrom: &str,
    ) -> Result<(PathBuf, zstd::stream::Encoder<'static, BufWriter<File>>), String> {
        let id = SPOOL_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "janusx_haploid_ref_spool_{}_{}.zst",
            std::process::id(),
            id
        ));
        let file = File::create(&path)
            .map_err(|err| format!("create reference spool {}: {err}", path.display()))?;
        let encoder = zstd::stream::Encoder::new(BufWriter::new(file), 1)
            .map_err(|err| format!("init reference spool encoder {}: {err}", path.display()))?;
        self.files.insert(chrom.to_owned(), (path.clone(), 0));
        Ok((path, encoder))
    }

    fn record_count(&mut self, chrom: &str, count: u64) {
        if let Some(entry) = self.files.get_mut(chrom) {
            entry.1 = count;
        }
    }
}

impl Drop for RefChromSpool {
    fn drop(&mut self) {
        for (path, _) in self.files.values() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Fetch all biallelic reference rows for `target_chrom` without assuming
/// lexicographical chromosome ordering between target and reference files.
/// Non-matching chromosomes are streamed directly to a compressed temp spool
/// row-by-row so peak RAM never exceeds a single chromosome.
fn take_reference_chromosome_rows(
    target_chrom: &str,
    ref_reader: &mut ImpReader,
    ref_pending: &mut Option<VariantRow>,
    spool: &mut RefChromSpool,
    fast_binary_read: bool,
    cancelled: Option<&AtomicBool>,
) -> Result<Vec<VariantRow>, String> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    if let Some(rows) = spool.take(target_chrom)? {
        return Ok(rows);
    }
    while let Some(first_row) = ref_pending.take() {
        if is_cancelled(cancelled) {
            return Err("Interrupted".to_owned());
        }
        let cur_chrom = first_row.meta.chrom.clone();
        if cur_chrom == target_chrom {
            let mut rows = Vec::new();
            let mut seen = 1u64;
            if first_row.meta.alt_alleles.len() == 1 {
                rows.push(first_row);
            }
            while let Some(next_row) = if fast_binary_read {
                ref_reader.next_biallelic_reference_row()?
            } else {
                ref_reader.next_row()?
            } {
                seen += 1;
                if (seen & 4095) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_owned());
                }
                if next_row.meta.chrom == cur_chrom {
                    if next_row.meta.alt_alleles.len() == 1 {
                        rows.push(next_row);
                    }
                } else {
                    *ref_pending = Some(next_row);
                    break;
                }
            }
            return Ok(rows);
        }
        let (path, mut encoder) = spool.create_writer(&cur_chrom)?;
        let mut count = 0u64;
        let mut seen = 1u64;
        if first_row.meta.alt_alleles.len() == 1 {
            bincode::serialize_into(&mut encoder, &Some(&first_row))
                .map_err(|err| format!("write reference spool {}: {err}", path.display()))?;
            count += 1;
        }
        drop(first_row);
        while let Some(next_row) = if fast_binary_read {
            ref_reader.next_biallelic_reference_row()?
        } else {
            ref_reader.next_row()?
        } {
            seen += 1;
            if (seen & 4095) == 0 && is_cancelled(cancelled) {
                return Err("Interrupted".to_owned());
            }
            if next_row.meta.chrom == cur_chrom {
                if next_row.meta.alt_alleles.len() == 1 {
                    bincode::serialize_into(&mut encoder, &Some(&next_row)).map_err(|err| {
                        format!("write reference spool {}: {err}", path.display())
                    })?;
                    count += 1;
                }
            } else {
                *ref_pending = Some(next_row);
                break;
            }
        }
        bincode::serialize_into(&mut encoder, &None::<VariantRow>)
            .map_err(|err| format!("write reference spool sentinel {}: {err}", path.display()))?;
        let mut writer = encoder
            .finish()
            .map_err(|err| format!("finish reference spool {}: {err}", path.display()))?;
        writer
            .flush()
            .map_err(|err| format!("flush reference spool {}: {err}", path.display()))?;
        spool.record_count(&cur_chrom, count);
    }
    Ok(Vec::new())
}

fn is_binary_plink_input(path: &std::path::Path) -> bool {
    let path_str = path.to_string_lossy();
    let lower = path_str.to_ascii_lowercase();
    if lower.ends_with(".vcf")
        || lower.ends_with(".vcf.gz")
        || lower.ends_with(".hmp")
        || lower.ends_with(".hmp.gz")
        || lower.ends_with(".hmp.txt")
        || lower.ends_with(".hmp.txt.gz")
    {
        return false;
    }
    crate::pgen::path_uses_pgen(&path_str)
        || lower.ends_with(".bed")
        || lower.ends_with(".bim")
        || lower.ends_with(".fam")
}

fn normalize_jhibd_output_path(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if s.ends_with(".jhibd") {
        path.to_path_buf()
    } else {
        PathBuf::from(format!("{s}.jhibd"))
    }
}

fn posterior_tsv_output_path(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    let stem = s.strip_suffix(".jhibd").unwrap_or(&s);
    PathBuf::from(format!("{stem}.posterior.tsv"))
}

fn mott_diagnostics_tsv_output_path(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    let stem = s.strip_suffix(".jhibd").unwrap_or(&s);
    PathBuf::from(format!("{stem}.mott_diagnostics.tsv.gz"))
}

fn naohmm_diagnostics_tsv_output_path(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    let stem = s.strip_suffix(".jhibd").unwrap_or(&s);
    PathBuf::from(format!("{stem}.naohmm_diagnostics.tsv"))
}

fn naohmm_step_posteriors_tsv_output_path(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    let stem = s.strip_suffix(".jhibd").unwrap_or(&s);
    PathBuf::from(format!("{stem}.naohmm_step_posteriors.tsv.gz"))
}

fn oop_tracks_tsv_output_path(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    let stem = s.strip_suffix(".jhibd").unwrap_or(&s);
    PathBuf::from(format!("{stem}.oop_tracks.tsv"))
}

fn write_oop_tracks_tsv_atomic(
    path: &Path,
    records: &[OopTrackWindowRecord],
    known_founder_ids: &[String],
    cancelled: Option<&AtomicBool>,
) -> Result<(), String> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create directory {}: {err}", parent.display()))?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("oop_tracks.tsv");
    let tmp_id = OOP_TRACKS_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}.{tmp_id}", std::process::id()));
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path)
            .map_err(|err| format!("create temp oop tracks {}: {err}", tmp_path.display()))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(
                b"chrom\ttrack_id\tstart_bp\tend_bp\tn_members\tmin_founder_dist\tnearest_founder_id\n",
            )
            .map_err(|err| format!("write oop tracks header {}: {err}", path.display()))?;
        for (idx, rec) in records.iter().enumerate() {
            if (idx & 1023) == 0 && is_cancelled(cancelled) {
                return Err("Interrupted".to_owned());
            }
            let nearest_id = rec
                .nearest_founder_sample
                .and_then(|s| known_founder_ids.get(s as usize))
                .map(String::as_str)
                .unwrap_or("NA");
            writeln!(
                writer,
                "{}\tOOP_{}\t{}\t{}\t{}\t{:.6}\t{nearest_id}",
                rec.chrom,
                rec.track_idx + 1,
                rec.start_bp,
                rec.end_bp,
                rec.n_members,
                rec.min_founder_dist
            )
            .map_err(|err| format!("write oop tracks {}: {err}", path.display()))?;
        }
        writer
            .flush()
            .map_err(|err| format!("flush oop tracks {}: {err}", path.display()))?;
        Ok(())
    })();
    if is_cancelled(cancelled) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err("Interrupted".to_owned());
    }
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "rename temp oop tracks {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })
}

struct NaohmmStepPosteriorStreamWriter {
    final_path: PathBuf,
    tmp_path: PathBuf,
    writer: Option<BufWriter<GzEncoder<File>>>,
}

impl NaohmmStepPosteriorStreamWriter {
    fn create(final_path: PathBuf) -> Result<Self, String> {
        if let Some(parent) = final_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|err| format!("create directory {}: {err}", parent.display()))?;
            }
        }
        let file_name = final_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("naohmm_step_posteriors.tsv.gz");
        let tmp_id = NAOHMM_STEP_POST_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path =
            final_path.with_file_name(format!(".{file_name}.tmp.{}.{tmp_id}", std::process::id()));
        let file = File::create(&tmp_path).map_err(|err| {
            format!(
                "create temp naohmm step posteriors {}: {err}",
                tmp_path.display()
            )
        })?;
        let gz = GzEncoder::new(file, Compression::fast());
        let mut writer = BufWriter::new(gz);
        writer
            .write_all(
                b"sample_id\thap\tchrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tn_obs\traw_state\tmap_parent_id\tmap_posterior\tsecond_posterior\tp_unknown\n",
            )
            .map_err(|err| {
                let _ = std::fs::remove_file(&tmp_path);
                format!(
                    "write naohmm step posteriors header {}: {err}",
                    final_path.display()
                )
            })?;
        Ok(Self {
            final_path,
            tmp_path,
            writer: Some(writer),
        })
    }

    fn write_records(
        &mut self,
        records: &[NaohmmStepPosteriorRecord],
        target_sample_ids: &[String],
        reference_sample_ids: &[String],
        chrom: &str,
        cancelled: Option<&AtomicBool>,
    ) -> Result<(), String> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| "step posterior writer already finalized".to_owned())?;
        for (idx, rec) in records.iter().enumerate() {
            if (idx & 4095) == 0 && is_cancelled(cancelled) {
                return Err("Interrupted".to_owned());
            }
            let sid = target_sample_ids
                .get(rec.target_sample as usize)
                .map(String::as_str)
                .unwrap_or("NA");
            let state_str = match rec.raw_state {
                0 => "KNOWN",
                1 => "OUT_OF_PANEL",
                2 => "AMBIGUOUS",
                _ => "MISSING",
            };
            let parent_str = if rec.map_parent_sample == u32::MAX {
                "NA"
            } else {
                reference_sample_ids
                    .get(rec.map_parent_sample as usize)
                    .map(String::as_str)
                    .unwrap_or("NA")
            };
            writeln!(
                writer,
                "{sid}\t{}\t{chrom}\t{}\t{}\t{:.6}\t{:.6}\t{}\t{state_str}\t{parent_str}\t{:.6}\t{:.6}\t{:.6}",
                rec.hap,
                rec.start_bp,
                rec.end_bp,
                rec.start_cm,
                rec.end_cm,
                rec.n_obs,
                rec.map_posterior,
                rec.second_posterior,
                rec.unknown_posterior
            )
            .map_err(|err| {
                format!(
                    "write naohmm step posteriors {}: {err}",
                    self.final_path.display()
                )
            })?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<PathBuf, String> {
        if let Some(mut writer) = self.writer.take() {
            writer.flush().map_err(|err| {
                format!(
                    "flush naohmm step posteriors {}: {err}",
                    self.final_path.display()
                )
            })?;
            let gz = writer.into_inner().map_err(|err| {
                format!(
                    "finish buffer naohmm step posteriors {}: {err}",
                    self.final_path.display()
                )
            })?;
            gz.finish().map_err(|err| {
                format!(
                    "finish gzip naohmm step posteriors {}: {err}",
                    self.final_path.display()
                )
            })?;
            std::fs::rename(&self.tmp_path, &self.final_path).map_err(|err| {
                format!(
                    "rename {} -> {}: {err}",
                    self.tmp_path.display(),
                    self.final_path.display()
                )
            })?;
        }
        Ok(self.final_path.clone())
    }
}

impl Drop for NaohmmStepPosteriorStreamWriter {
    fn drop(&mut self) {
        if self.writer.is_some() {
            self.writer.take();
            let _ = std::fs::remove_file(&self.tmp_path);
        }
    }
}

fn write_naohmm_diagnostics_tsv_atomic(
    path: &Path,
    sample_ids: &[String],
    diagnostics: &[NaohmmSampleDiagnosticAcc],
    cancelled: Option<&AtomicBool>,
) -> Result<(), String> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create directory {}: {err}", parent.display()))?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("naohmm_diagnostics.tsv");
    let tmp_id = NAOHMM_DIAGNOSTICS_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}.{tmp_id}", std::process::id()));
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path).map_err(|err| {
            format!(
                "create temp naohmm diagnostics {}: {err}",
                tmp_path.display()
            )
        })?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(
                b"sample_id\tknown_frac\tout_of_panel_frac\tambiguous_frac\tmissing_frac\tmean_known_confidence\tmean_unknown_posterior\tmean_hap_err_rate\n",
            )
            .map_err(|err| format!("write naohmm diagnostics header {}: {err}", path.display()))?;
        for (idx, (sid, acc)) in sample_ids.iter().zip(diagnostics.iter()).enumerate() {
            if (idx & 1023) == 0 && is_cancelled(cancelled) {
                return Err("Interrupted".to_owned());
            }
            let total = acc.total_bp;
            let (known_f, oop_f, amb_f, miss_f) = if total > 0.0 {
                (
                    acc.known_bp / total,
                    acc.out_of_panel_bp / total,
                    acc.ambiguous_bp / total,
                    acc.missing_bp / total,
                )
            } else {
                (0.0, 0.0, 0.0, 1.0)
            };
            let mean_conf = if acc.known_bp > 0.0 {
                acc.weighted_known_conf / acc.known_bp
            } else {
                0.0
            };
            let mean_unk = if acc.observed_bp > 0.0 {
                acc.weighted_unknown_post / acc.observed_bp
            } else {
                0.0
            };
            let mean_err = if acc.n_tracks > 0 {
                acc.hap_err_rate_sum / acc.n_tracks as f64
            } else {
                0.0
            };
            writeln!(
                writer,
                "{sid}\t{known_f:.6}\t{oop_f:.6}\t{amb_f:.6}\t{miss_f:.6}\t{mean_conf:.6}\t{mean_unk:.6}\t{mean_err:.6}"
            )
            .map_err(|err| format!("write na diagnostics {}: {err}", path.display()))?;
        }
        writer
            .flush()
            .map_err(|err| format!("flush na diagnostics {}: {err}", path.display()))?;
        Ok(())
    })();
    if is_cancelled(cancelled) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err("Interrupted".to_owned());
    }
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "rename temp na diagnostics {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })
}

fn write_mott_diagnostics_tsv_atomic(
    path: &Path,
    diagnostics: &[MottSegmentDiagnostic],
    cancelled: Option<&AtomicBool>,
) -> Result<(), String> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create directory {}: {err}", parent.display()))?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mott_diagnostics.tsv.gz");
    let tmp_id = MOTT_DIAGNOSTICS_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        tmp_id
    ));
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path)
            .map_err(|err| format!("create temp diagnostics {}: {err}", tmp_path.display()))?;
        let mut encoder =
            GzEncoder::new(BufWriter::with_capacity(1 << 20, file), Compression::fast());
        encoder
            .write_all(
                b"target\tchrom\tstart_bp\tend_bp\tcalled_parent\tconfidence\tsecond_parent\tsecond_posterior\tposterior_margin\tambiguous_parents\n",
            )
            .map_err(|err| format!("write diagnostics header {}: {err}", path.display()))?;
        for (idx, row) in diagnostics.iter().enumerate() {
            if (idx & 4095) == 0 && is_cancelled(cancelled) {
                return Err("Interrupted".to_owned());
            }
            for value in [row.confidence, row.second_posterior, row.posterior_margin] {
                if !value.is_finite() {
                    return Err(format!(
                        "non-finite diagnostic value at row {idx} for target {}",
                        row.target_sample
                    ));
                }
            }
            writeln!(
                encoder,
                "{}\t{}\t{}\t{}\t{}\t{:.8}\t{}\t{:.8}\t{:.8}\t{}",
                row.target_sample,
                row.chrom_idx,
                row.start_bp,
                row.end_bp,
                row.called_parent,
                row.confidence,
                row.second_parent,
                row.second_posterior,
                row.posterior_margin,
                row.ambiguous_parents
            )
            .map_err(|err| format!("write diagnostics {}: {err}", path.display()))?;
        }
        let mut writer = encoder
            .finish()
            .map_err(|err| format!("finish diagnostics gzip {}: {err}", path.display()))?;
        writer
            .flush()
            .map_err(|err| format!("flush diagnostics {}: {err}", path.display()))?;
        Ok(())
    })();
    if is_cancelled(cancelled) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err("Interrupted".to_owned());
    }
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "rename temp diagnostics {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })
}

fn write_mott_posterior_tsv_atomic(
    path: &Path,
    chrom_posteriors: &[MottPosteriorMatrix],
    cancelled: Option<&AtomicBool>,
) -> Result<(), String> {
    if is_cancelled(cancelled) {
        return Err("Interrupted".to_owned());
    }
    for mat in chrom_posteriors {
        let k = mat.n_states;
        if k == 0 {
            if !mat.values.is_empty() {
                return Err(format!(
                    "posterior matrix length ({}) is not divisible by n_states (0)",
                    mat.values.len()
                ));
            }
            continue;
        }
        if mat.values.len() % k != 0 {
            return Err(format!(
                "posterior matrix length ({}) is not divisible by n_states ({k})",
                mat.values.len()
            ));
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("create directory {}: {err}", parent.display()))?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("posterior.tsv");
    let tmp_id = MOTT_POSTERIOR_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}.{tmp_id}", std::process::id()));
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path)
            .map_err(|err| format!("create temp posterior {}: {err}", tmp_path.display()))?;
        let mut writer = BufWriter::new(file);
        let mut rows_written = 0usize;
        for mat in chrom_posteriors {
            let k = mat.n_states;
            if k == 0 {
                continue;
            }
            for row in mat.values.chunks_exact(k) {
                if (rows_written & 1023) == 0 && is_cancelled(cancelled) {
                    return Err("Interrupted".to_owned());
                }
                for (j, &val) in row.iter().enumerate() {
                    if j > 0 {
                        writer
                            .write_all(b"\t")
                            .map_err(|err| format!("write posterior {}: {err}", path.display()))?;
                    }
                    write!(writer, "{val}")
                        .map_err(|err| format!("write posterior {}: {err}", path.display()))?;
                }
                writer
                    .write_all(b"\n")
                    .map_err(|err| format!("write posterior {}: {err}", path.display()))?;
                rows_written += 1;
            }
        }
        writer
            .flush()
            .map_err(|err| format!("flush posterior {}: {err}", path.display()))?;
        if is_cancelled(cancelled) {
            return Err("Interrupted".to_owned());
        }
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "rename temp posterior {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )
    })
}

/// Classify samples as inbred/DH vs diploid and collect diploid heterozygotes
/// that need 1-pass PBWT orientation:
/// - only biallelic calls (`0` or `1`) are counted (alleles `> 1` are ignored);
/// - unphased heterozygotes (`call.phased == false`) are queued individually;
/// - phased calls belonging to a subsequent VCF `PS` phase block (including both
///   complete heterozygotes and partial-missing phased calls like `0|.`) are
///   grouped by `PS` ID into `DisjointPhaseBlock`s so the entire block flips
///   atomically around its first complete heterozygote (preserving intra-block phase).
fn classify_and_collect_hets(
    rows: &[VariantRow],
    n_samples: usize,
    ploidy_mode: PloidyMode,
    inbred_het_threshold: f64,
) -> (Vec<bool>, Vec<Vec<u32>>, Vec<Vec<DisjointPhaseBlock>>) {
    classify_and_collect_hets_with(
        rows.len(),
        n_samples,
        ploidy_mode,
        inbred_het_threshold,
        |m| &rows[m],
    )
}

fn classify_and_collect_hets_with<'a, F>(
    n_markers: usize,
    n_samples: usize,
    ploidy_mode: PloidyMode,
    inbred_het_threshold: f64,
    row_at: F,
) -> (Vec<bool>, Vec<Vec<u32>>, Vec<Vec<DisjointPhaseBlock>>)
where
    F: Fn(usize) -> &'a VariantRow + Sync,
{
    const CHUNK_MARKERS: usize = 2048;
    let n_chunks = n_markers.div_ceil(CHUNK_MARKERS).max(1);
    let chunk_results: Vec<(
        Vec<u64>,
        Vec<u64>,
        Vec<Vec<u32>>,
        Vec<Vec<(u32, PhaseSetId, bool)>>,
    )> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let m_start = chunk_idx * CHUNK_MARKERS;
            let m_end = (m_start + CHUNK_MARKERS).min(n_markers);
            let mut local_called = vec![0u64; n_samples];
            let mut local_het = vec![0u64; n_samples];
            let mut local_unphased = vec![Vec::<u32>::new(); n_samples];
            let mut local_ps_events = vec![Vec::<(u32, PhaseSetId, bool)>::new(); n_samples];

            for marker in m_start..m_end {
                let row = row_at(marker);
                let has_ps = row.calls.has_phase_set_track();
                let marker_u32 = marker as u32;
                for s in 0..n_samples {
                    if let Some(call) = row.calls.get(s) {
                        let is_complete_biallelic = matches!(
                            call.alleles,
                            [Some(a0), Some(a1)] if a0 <= 1 && a1 <= 1
                        );
                        let is_complete_het = matches!(
                            call.alleles,
                            [Some(a0), Some(a1)] if a0 <= 1 && a1 <= 1 && a0 != a1
                        );
                        if is_complete_biallelic {
                            local_called[s] += 1;
                            if is_complete_het {
                                local_het[s] += 1;
                                if !call.phased {
                                    local_unphased[s].push(marker_u32);
                                }
                            }
                        }
                        if has_ps && call.phased {
                            let is_partial_phased = matches!(
                                call.alleles,
                                [Some(a), None] | [None, Some(a)] if a <= 1
                            );
                            if is_complete_het || is_partial_phased {
                                if let Some(ps_id) = row.calls.phase_set(s) {
                                    local_ps_events[s].push((marker_u32, ps_id, is_complete_het));
                                }
                            }
                        }
                    }
                }
            }
            (local_called, local_het, local_unphased, local_ps_events)
        })
        .collect();

    let mut called = vec![0u64; n_samples];
    let mut het = vec![0u64; n_samples];
    let mut unphased_hets = vec![Vec::new(); n_samples];
    // (optional first complete het anchor, all phased markers in block)
    let mut raw_ps_blocks: Vec<Vec<(Option<u32>, Vec<u32>)>> = vec![Vec::new(); n_samples];
    let mut first_ps: Vec<Option<PhaseSetId>> = vec![None; n_samples];
    let mut ps_block_map: Vec<HashMap<PhaseSetId, usize>> = vec![HashMap::new(); n_samples];

    for (local_called, local_het, local_unphased, local_ps_events) in chunk_results {
        for s in 0..n_samples {
            called[s] += local_called[s];
            het[s] += local_het[s];
            if !local_unphased[s].is_empty() {
                unphased_hets[s].extend_from_slice(&local_unphased[s]);
            }
            for &(marker_u32, ps_id, is_complete_het) in &local_ps_events[s] {
                match first_ps[s] {
                    None => {
                        first_ps[s] = Some(ps_id);
                    }
                    Some(first) if first == ps_id => {}
                    Some(_) => {
                        let block_idx = *ps_block_map[s].entry(ps_id).or_insert_with(|| {
                            let idx = raw_ps_blocks[s].len();
                            raw_ps_blocks[s].push((None, Vec::new()));
                            idx
                        });
                        let entry = &mut raw_ps_blocks[s][block_idx];
                        if is_complete_het && entry.0.is_none() {
                            entry.0 = Some(marker_u32);
                        }
                        entry.1.push(marker_u32);
                    }
                }
            }
        }
    }

    let is_inbred: Vec<bool> = (0..n_samples)
        .map(|s| match ploidy_mode {
            PloidyMode::Inbred => true,
            PloidyMode::Diploid => false,
            PloidyMode::Auto => {
                if called[s] == 0 {
                    true
                } else {
                    (het[s] as f64 / called[s] as f64) <= inbred_het_threshold
                }
            }
        })
        .collect();

    let mut disjoint_ps_blocks: Vec<Vec<DisjointPhaseBlock>> = raw_ps_blocks
        .into_iter()
        .map(|blocks| {
            let mut out: Vec<DisjointPhaseBlock> = blocks
                .into_iter()
                .filter_map(|(first_het_marker, markers)| {
                    // Always anchor on the earliest phased marker in the block so
                    // PBWT never advances past any block marker before the block
                    // orientation decision is applied.
                    let anchor_marker = markers.first().copied()?;
                    Some(DisjointPhaseBlock {
                        anchor_marker,
                        first_het_marker,
                        all_phased_markers: markers,
                    })
                })
                .collect();
            out.sort_by_key(|b| b.anchor_marker);
            out
        })
        .collect();

    for (s, &inbred) in is_inbred.iter().enumerate() {
        if inbred {
            unphased_hets[s].clear();
            disjoint_ps_blocks[s].clear();
        }
    }
    (is_inbred, unphased_hets, disjoint_ps_blocks)
}

#[inline]
fn biallelic_code(allele: Option<u16>) -> Option<u8> {
    match allele {
        Some(0) => Some(0),
        Some(1) => Some(1),
        _ => None,
    }
}

#[inline]
fn set_bit_in_row(allele_row: &mut [u64], missing_row: &mut [u64], hap: usize, val: Option<u8>) {
    let word = hap >> 6;
    let mask = 1u64 << (hap & 63);
    match val {
        Some(0) => {}
        Some(_) => allele_row[word] |= mask,
        None => missing_row[word] |= mask,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AlignedVariantPair {
    ref_idx: usize,
    target_idx: usize,
    swap_alleles: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AlignChromStats {
    exact: u64,
    swapped: u64,
    incompatible: u64,
}

#[inline]
fn flipped_biallelic_code(allele: Option<u16>, swap: bool) -> Option<u8> {
    let code = biallelic_code(allele)?;
    Some(if swap { 1 - code } else { code })
}

fn encode_rows_to_matrix(
    rows: &[VariantRow],
    layout: &SampleHaplotypeLayout,
    map: &GeneticMap,
) -> (BitHaplotypeMatrix, Vec<u64>, Vec<f64>) {
    let n_markers = rows.len();
    let mut matrix = BitHaplotypeMatrix::new(layout.total_haps, n_markers);
    let positions_bp: Vec<u64> = rows.par_iter().map(|row| row.meta.pos).collect();
    let cm_positions: Vec<f64> = rows
        .par_iter()
        .map(|row| map.interpolate_cm(&row.meta.chrom, row.meta.pos))
        .collect();
    let stride = matrix.words_per_marker;
    if stride > 0 {
        matrix
            .allele_bits
            .par_chunks_mut(stride)
            .zip(matrix.missing_bits.par_chunks_mut(stride))
            .zip(rows.par_iter())
            .for_each(|((allele_row, missing_row), row)| {
                for s in 0..layout.n_samples {
                    let off = layout.hap_offset[s];
                    let call = row.calls.get(s);
                    if layout.is_inbred[s] {
                        let val = call.and_then(|c| match c.alleles {
                            [Some(a0), Some(a1)] if a0 == a1 && a0 <= 1 => Some(a0 as u8),
                            _ => None,
                        });
                        set_bit_in_row(allele_row, missing_row, off, val);
                    } else {
                        match call {
                            Some(c) => {
                                set_bit_in_row(
                                    allele_row,
                                    missing_row,
                                    off,
                                    biallelic_code(c.alleles[0]),
                                );
                                set_bit_in_row(
                                    allele_row,
                                    missing_row,
                                    off + 1,
                                    biallelic_code(c.alleles[1]),
                                );
                            }
                            None => {
                                set_bit_in_row(allele_row, missing_row, off, None);
                                set_bit_in_row(allele_row, missing_row, off + 1, None);
                            }
                        }
                    }
                }
            });
    }
    (matrix, positions_bp, cm_positions)
}

fn encode_joint_rows_to_matrix_indexed(
    ref_rows: &[VariantRow],
    tgt_rows: &[VariantRow],
    aligned_pairs: &[AlignedVariantPair],
    ref_layout: &SampleHaplotypeLayout,
    tgt_layout: &SampleHaplotypeLayout,
    map: &GeneticMap,
) -> (BitHaplotypeMatrix, Vec<u64>, Vec<f64>) {
    let total_haps = ref_layout.total_haps + tgt_layout.total_haps;
    let n_markers = aligned_pairs.len();
    let mut matrix = BitHaplotypeMatrix::new(total_haps, n_markers);
    let positions_bp: Vec<u64> = aligned_pairs
        .par_iter()
        .map(|pair| tgt_rows[pair.target_idx].meta.pos)
        .collect();
    let cm_positions: Vec<f64> = aligned_pairs
        .par_iter()
        .map(|pair| {
            let row = &tgt_rows[pair.target_idx];
            map.interpolate_cm(&row.meta.chrom, row.meta.pos)
        })
        .collect();
    let stride = matrix.words_per_marker;
    let base = ref_layout.total_haps;
    if stride > 0 {
        matrix
            .allele_bits
            .par_chunks_mut(stride)
            .zip(matrix.missing_bits.par_chunks_mut(stride))
            .zip(aligned_pairs.par_iter())
            .for_each(|((allele_row, missing_row), pair)| {
                let rrow = &ref_rows[pair.ref_idx];
                let trow = &tgt_rows[pair.target_idx];
                for s in 0..ref_layout.n_samples {
                    let off = ref_layout.hap_offset[s];
                    let call = rrow.calls.get(s);
                    if ref_layout.is_inbred[s] {
                        let val = call.and_then(|c| match c.alleles {
                            [Some(a0), Some(a1)] if a0 == a1 && a0 <= 1 => Some(a0 as u8),
                            _ => None,
                        });
                        set_bit_in_row(allele_row, missing_row, off, val);
                    } else {
                        match call {
                            Some(c) => {
                                set_bit_in_row(
                                    allele_row,
                                    missing_row,
                                    off,
                                    biallelic_code(c.alleles[0]),
                                );
                                set_bit_in_row(
                                    allele_row,
                                    missing_row,
                                    off + 1,
                                    biallelic_code(c.alleles[1]),
                                );
                            }
                            None => {
                                set_bit_in_row(allele_row, missing_row, off, None);
                                set_bit_in_row(allele_row, missing_row, off + 1, None);
                            }
                        }
                    }
                }
                for s in 0..tgt_layout.n_samples {
                    let off = base + tgt_layout.hap_offset[s];
                    let call = trow.calls.get(s);
                    if tgt_layout.is_inbred[s] {
                        let val = call.and_then(|c| match c.alleles {
                            [Some(a0), Some(a1)] if a0 == a1 && a0 <= 1 => {
                                Some(if pair.swap_alleles {
                                    1 - a0 as u8
                                } else {
                                    a0 as u8
                                })
                            }
                            _ => None,
                        });
                        set_bit_in_row(allele_row, missing_row, off, val);
                    } else {
                        match call {
                            Some(c) => {
                                set_bit_in_row(
                                    allele_row,
                                    missing_row,
                                    off,
                                    flipped_biallelic_code(c.alleles[0], pair.swap_alleles),
                                );
                                set_bit_in_row(
                                    allele_row,
                                    missing_row,
                                    off + 1,
                                    flipped_biallelic_code(c.alleles[1], pair.swap_alleles),
                                );
                            }
                            None => {
                                set_bit_in_row(allele_row, missing_row, off, None);
                                set_bit_in_row(allele_row, missing_row, off + 1, None);
                            }
                        }
                    }
                }
            });
    }
    (matrix, positions_bp, cm_positions)
}

fn select_mott_aligned_pairs(
    ref_rows: &[VariantRow],
    aligned_pairs: &[AlignedVariantPair],
    n_ref_samples: usize,
    cap: usize,
    cancelled: Option<&AtomicBool>,
) -> Result<(Vec<AlignedVariantPair>, u64), String> {
    if aligned_pairs.is_empty() {
        return Ok((Vec::new(), 0));
    }
    const SCAN_CHUNK: usize = 32_768;
    let mut informative = Vec::with_capacity(aligned_pairs.len());
    for start in (0..aligned_pairs.len()).step_by(SCAN_CHUNK) {
        if is_cancelled(cancelled) {
            return Err("Interrupted".to_owned());
        }
        let end = (start + SCAN_CHUNK).min(aligned_pairs.len());
        let chunk: Vec<bool> = aligned_pairs[start..end]
            .par_iter()
            .map(|pair| {
                let row = &ref_rows[pair.ref_idx];
                let mut seen0 = false;
                let mut seen1 = false;
                for s in 0..n_ref_samples {
                    let Some(call) = row.calls.get(s) else {
                        continue;
                    };
                    match call.alleles {
                        [Some(0), Some(0)] => seen0 = true,
                        [Some(1), Some(1)] => seen1 = true,
                        _ => {}
                    }
                    if seen0 && seen1 {
                        return true;
                    }
                }
                false
            })
            .collect();
        informative.extend(chunk);
    }
    let informative_count = informative.iter().filter(|&&b| b).count() as u64;
    if cap == 0 {
        return Ok((aligned_pairs.to_vec(), informative_count));
    }
    let selected = select_even_marker_indices(&informative, cap)
        .into_iter()
        .map(|idx| aligned_pairs[idx])
        .collect();
    Ok((selected, informative_count))
}

fn align_chromosome_row_indices(
    ref_rows: &[VariantRow],
    tgt_rows: &[VariantRow],
    allow_swapped_alleles: bool,
) -> (Vec<AlignedVariantPair>, AlignChromStats) {
    if ref_rows.is_empty() || tgt_rows.is_empty() {
        return (Vec::new(), AlignChromStats::default());
    }
    let match_orientation = |ref_row: &VariantRow, target_row: &VariantRow| -> Option<bool> {
        let [ref_alt] = ref_row.meta.alt_alleles.as_slice() else {
            return None;
        };
        let [target_alt] = target_row.meta.alt_alleles.as_slice() else {
            return None;
        };
        if ref_row.meta.ref_allele == target_row.meta.ref_allele && ref_alt == target_alt {
            Some(false)
        } else if allow_swapped_alleles
            && ref_row.meta.ref_allele.as_str() == target_alt.as_str()
            && ref_alt.as_str() == target_row.meta.ref_allele.as_str()
        {
            Some(true)
        } else {
            None
        }
    };
    let ref_sorted = ref_rows
        .par_windows(2)
        .all(|w| w[0].meta.pos <= w[1].meta.pos);
    let tgt_sorted = tgt_rows
        .par_windows(2)
        .all(|w| w[0].meta.pos <= w[1].meta.pos);
    if ref_sorted && tgt_sorted {
        let mut aligned = Vec::with_capacity(ref_rows.len().min(tgt_rows.len()));
        let mut stats = AlignChromStats::default();
        let mut ri = 0usize;
        let mut ti = 0usize;
        while ri < ref_rows.len() && ti < tgt_rows.len() {
            let rpos = ref_rows[ri].meta.pos;
            let tpos = tgt_rows[ti].meta.pos;
            if rpos < tpos {
                ri += 1;
            } else if rpos > tpos {
                ti += 1;
            } else {
                let mut r_end = ri + 1;
                while r_end < ref_rows.len() && ref_rows[r_end].meta.pos == rpos {
                    r_end += 1;
                }
                let mut t_end = ti + 1;
                while t_end < tgt_rows.len() && tgt_rows[t_end].meta.pos == tpos {
                    t_end += 1;
                }
                if r_end == ri + 1 && t_end == ti + 1 {
                    let rrow = &ref_rows[ri];
                    let trow = &tgt_rows[ti];
                    match match_orientation(rrow, trow) {
                        Some(swap_alleles) => {
                            if swap_alleles {
                                stats.swapped += 1;
                            } else {
                                stats.exact += 1;
                            }
                            aligned.push(AlignedVariantPair {
                                ref_idx: ri,
                                target_idx: ti,
                                swap_alleles,
                            });
                        }
                        None => {
                            stats.incompatible += 1;
                        }
                    }
                } else if (r_end - ri).saturating_mul(t_end - ti) > 64 {
                    let mut local_ref: HashMap<(&str, &str), usize> =
                        HashMap::with_capacity(r_end - ri);
                    for ridx in ri..r_end {
                        let rrow = &ref_rows[ridx];
                        let r_alt0 = rrow
                            .meta
                            .alt_alleles
                            .first()
                            .map(String::as_str)
                            .unwrap_or("");
                        local_ref.insert((rrow.meta.ref_allele.as_str(), r_alt0), ridx);
                    }
                    for tidx in ti..t_end {
                        let trow = &tgt_rows[tidx];
                        let t_alt0 = trow
                            .meta
                            .alt_alleles
                            .first()
                            .map(String::as_str)
                            .unwrap_or("");
                        if let Some(&ridx) = local_ref.get(&(trow.meta.ref_allele.as_str(), t_alt0))
                        {
                            stats.exact += 1;
                            aligned.push(AlignedVariantPair {
                                ref_idx: ridx,
                                target_idx: tidx,
                                swap_alleles: false,
                            });
                        } else {
                            let mut matched = false;
                            if allow_swapped_alleles {
                                for ridx in (ri..r_end).rev() {
                                    let rrow = &ref_rows[ridx];
                                    if match_orientation(rrow, trow) == Some(true) {
                                        stats.swapped += 1;
                                        aligned.push(AlignedVariantPair {
                                            ref_idx: ridx,
                                            target_idx: tidx,
                                            swap_alleles: true,
                                        });
                                        matched = true;
                                        break;
                                    }
                                }
                            }
                            if !matched {
                                stats.incompatible += 1;
                            }
                        }
                    }
                } else {
                    for tidx in ti..t_end {
                        let trow = &tgt_rows[tidx];
                        let mut matched = false;
                        // Match HashMap::insert semantics: last matching reference row wins.
                        for ridx in (ri..r_end).rev() {
                            let rrow = &ref_rows[ridx];
                            if let Some(swap_alleles) = match_orientation(rrow, trow) {
                                if swap_alleles {
                                    stats.swapped += 1;
                                } else {
                                    stats.exact += 1;
                                }
                                aligned.push(AlignedVariantPair {
                                    ref_idx: ridx,
                                    target_idx: tidx,
                                    swap_alleles,
                                });
                                matched = true;
                                break;
                            }
                        }
                        if !matched {
                            stats.incompatible += 1;
                        }
                    }
                }
                ri = r_end;
                ti = t_end;
            }
        }
        return (aligned, stats);
    }

    let mut ref_index: HashMap<(u64, &str, &str), usize> = HashMap::with_capacity(ref_rows.len());
    let mut ref_positions: HashSet<u64> = HashSet::with_capacity(ref_rows.len());
    for (idx, row) in ref_rows.iter().enumerate() {
        let alt0 = row
            .meta
            .alt_alleles
            .first()
            .map(String::as_str)
            .unwrap_or("");
        ref_index.insert((row.meta.pos, row.meta.ref_allele.as_str(), alt0), idx);
        ref_positions.insert(row.meta.pos);
    }
    enum UnsortedMatch {
        Aligned(AlignedVariantPair),
        Incompatible,
    }
    let matches: Vec<UnsortedMatch> = tgt_rows
        .par_iter()
        .enumerate()
        .filter_map(|(tidx, trow)| {
            let alt0 = trow
                .meta
                .alt_alleles
                .first()
                .map(String::as_str)
                .unwrap_or("");
            if let Some(&ridx) =
                ref_index.get(&(trow.meta.pos, trow.meta.ref_allele.as_str(), alt0))
            {
                return Some(UnsortedMatch::Aligned(AlignedVariantPair {
                    ref_idx: ridx,
                    target_idx: tidx,
                    swap_alleles: false,
                }));
            }
            if allow_swapped_alleles {
                if let Some(&ridx) =
                    ref_index.get(&(trow.meta.pos, alt0, trow.meta.ref_allele.as_str()))
                {
                    return Some(UnsortedMatch::Aligned(AlignedVariantPair {
                        ref_idx: ridx,
                        target_idx: tidx,
                        swap_alleles: true,
                    }));
                }
            }
            if ref_positions.contains(&trow.meta.pos) {
                Some(UnsortedMatch::Incompatible)
            } else {
                None
            }
        })
        .collect();
    let mut aligned = Vec::with_capacity(matches.len());
    let mut stats = AlignChromStats::default();
    for item in matches {
        match item {
            UnsortedMatch::Aligned(pair) => {
                if pair.swap_alleles {
                    stats.swapped += 1;
                } else {
                    stats.exact += 1;
                }
                aligned.push(pair);
            }
            UnsortedMatch::Incompatible => {
                stats.incompatible += 1;
            }
        }
    }
    (aligned, stats)
}

#[cfg(test)]
mod tests {
    use super::{
        align_chromosome_row_indices, classify_and_collect_hets,
        encode_joint_rows_to_matrix_indexed, write_mott_posterior_tsv_atomic, DisjointPhaseBlock,
        GeneticMap, MottPosteriorMatrix, PloidyMode, RefChromSpool, SampleHaplotypeLayout,
    };
    use crate::imp::types::{DiploidCall, DiploidCalls, PhaseSetId, VariantMeta, VariantRow};
    use std::io::Write;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn mott_alignment_accepts_swapped_biallelic_and_encodes_flipped_target() {
        let ref_row = VariantRow {
            meta: VariantMeta {
                chrom: "1".to_owned(),
                pos: 100,
                id: "v1".to_owned(),
                ref_allele: "A".to_owned(),
                alt_alleles: vec!["G".to_owned()],
            },
            calls: DiploidCalls::from_calls(vec![DiploidCall {
                alleles: [Some(0), Some(0)],
                phased: true,
            }]),
        };
        let target_row = VariantRow {
            meta: VariantMeta {
                chrom: "1".to_owned(),
                pos: 100,
                id: "v1".to_owned(),
                ref_allele: "G".to_owned(),
                alt_alleles: vec!["A".to_owned()],
            },
            calls: DiploidCalls::from_calls(vec![DiploidCall {
                alleles: [Some(1), Some(1)],
                phased: true,
            }]),
        };
        let ref_rows = vec![ref_row];
        let target_rows = vec![target_row];
        let (aligned, stats) = align_chromosome_row_indices(&ref_rows, &target_rows, true);
        assert_eq!(aligned.len(), 1);
        assert!(aligned[0].swap_alleles);
        assert_eq!(stats.exact, 0);
        assert_eq!(stats.swapped, 1);
        assert_eq!(stats.incompatible, 0);

        let ref_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let target_layout = SampleHaplotypeLayout::from_inbred_flags(vec![true]);
        let map = GeneticMap::constant(1.0);
        let (joint, _, _) = encode_joint_rows_to_matrix_indexed(
            &ref_rows,
            &target_rows,
            &aligned,
            &ref_layout,
            &target_layout,
            &map,
        );
        assert_eq!(joint.allele(0, 0), Some(0));
        assert_eq!(joint.allele(0, 1), Some(0));
    }

    #[test]
    fn mott_posterior_writer_rejects_ragged_rows() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "janusx_mott_ragged_{}_{}.tsv",
            std::process::id(),
            unique
        ));
        let matrices = vec![MottPosteriorMatrix {
            n_states: 2,
            values: vec![0.5, 0.5, 0.5],
        }];
        let cancelled = AtomicBool::new(false);
        let err = write_mott_posterior_tsv_atomic(&path, &matrices, Some(&cancelled))
            .expect_err("ragged posterior rows must be rejected");
        assert!(err.contains("divisible"));
        assert!(!path.exists());
    }

    #[test]
    fn multiallelic_1_2_is_ignored_and_ps_blocks_include_partial_missing_phased_calls() {
        let meta = VariantMeta {
            chrom: "chr1".to_owned(),
            pos: 100,
            id: "v1".to_owned(),
            ref_allele: "A".to_owned(),
            alt_alleles: vec!["G".to_owned()],
        };
        let mut calls0 = DiploidCalls::from_calls(vec![DiploidCall {
            alleles: [Some(0), Some(1)],
            phased: true,
        }]);
        calls0.set_phase_set(0, Some(PhaseSetId::new(1))).unwrap();

        let mut calls1 = DiploidCalls::from_calls(vec![DiploidCall {
            alleles: [Some(0), None],
            phased: true,
        }]);
        calls1.set_phase_set(0, Some(PhaseSetId::new(2))).unwrap();

        let mut calls2 = DiploidCalls::from_calls(vec![DiploidCall {
            alleles: [Some(0), Some(1)],
            phased: true,
        }]);
        calls2.set_phase_set(0, Some(PhaseSetId::new(2))).unwrap();

        let calls3 = DiploidCalls::from_calls(vec![DiploidCall {
            alleles: [Some(1), Some(2)],
            phased: false,
        }]);

        let rows = vec![
            VariantRow {
                meta: meta.clone(),
                calls: calls0,
            },
            VariantRow {
                meta: meta.clone(),
                calls: calls1,
            },
            VariantRow {
                meta: meta.clone(),
                calls: calls2,
            },
            VariantRow {
                meta,
                calls: calls3,
            },
        ];

        let (is_inbred, unphased, ps_blocks) =
            classify_and_collect_hets(&rows, 1, PloidyMode::Diploid, 0.02);
        assert_eq!(is_inbred, vec![false]);
        assert!(unphased[0].is_empty());
        // PS=2 anchors on earliest phased marker 1 (with first_het_marker=Some(2))
        // so PBWT never advances past marker 1 before the block orientation is decided.
        assert_eq!(
            ps_blocks[0],
            vec![DisjointPhaseBlock {
                anchor_marker: 1,
                first_het_marker: Some(2),
                all_phased_markers: vec![1, 2],
            }]
        );
    }

    #[test]
    fn truncated_reference_spool_returns_error() {
        let mut spool = RefChromSpool::new();
        let (path, mut encoder) = spool.create_writer("chr2").unwrap();
        for i in 0..100u64 {
            let row = VariantRow {
                meta: VariantMeta {
                    chrom: "chr2".to_owned(),
                    pos: (i + 1) * 100,
                    id: format!("v{i}"),
                    ref_allele: "A".to_owned(),
                    alt_alleles: vec!["G".to_owned()],
                },
                calls: DiploidCalls::from_calls(vec![DiploidCall {
                    alleles: [Some(0), Some(1)],
                    phased: true,
                }]),
            };
            bincode::serialize_into(&mut encoder, &Some(&row)).unwrap();
        }
        bincode::serialize_into(&mut encoder, &None::<VariantRow>).unwrap();
        let mut writer = encoder.finish().unwrap();
        writer.flush().unwrap();
        spool.record_count("chr2", 100);

        // Truncate the compressed spool file and verify `take` returns an explicit Err.
        let orig_len = std::fs::metadata(&path).unwrap().len();
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(orig_len.saturating_sub(20)).unwrap();
        drop(f);

        let res = spool.take("chr2");
        assert!(
            res.is_err(),
            "truncated reference spool must fail instead of returning partial rows"
        );
    }

    #[test]
    fn vcf_out_of_range_allele_on_biallelic_site_returns_error() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir();
        let vcf_path = dir.join(format!(
            "janusx_haploid_bad_gt_{}_{unique}.vcf",
            std::process::id()
        ));
        let out_path = dir.join(format!(
            "janusx_haploid_bad_gt_{}_{unique}",
            std::process::id()
        ));
        std::fs::write(
            &vcf_path,
            concat!(
                "##fileformat=VCFv4.2\n",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\n",
                "1\t100\tv1\tA\tG\t.\tPASS\t.\tGT\t0|2\t0|0\n"
            ),
        )
        .unwrap();

        for ploidy_mode in [PloidyMode::Inbred, PloidyMode::Diploid] {
            let cfg = super::HaploidIbdConfig {
                target: vcf_path.clone(),
                output: out_path.clone(),
                ploidy_mode,
                ..super::HaploidIbdConfig::default()
            };
            let res = super::run_haploid_ibd(cfg);
            assert!(
                res.is_err(),
                "biallelic VCF site with GT=0|2 must error in {ploidy_mode:?} mode"
            );
        }
        let _ = std::fs::remove_file(&vcf_path);
        let _ = std::fs::remove_file(format!("{}.jhibd", out_path.display()));
    }

    #[test]
    fn ref_vcf_out_of_range_allele_on_biallelic_site_returns_error() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir();
        let tgt_path = dir.join(format!(
            "janusx_haploid_tgt_ok_{}_{unique}.vcf",
            std::process::id()
        ));
        let ref_path = dir.join(format!(
            "janusx_haploid_ref_bad_{}_{unique}.vcf",
            std::process::id()
        ));
        let out_path = dir.join(format!(
            "janusx_haploid_ref_bad_{}_{unique}",
            std::process::id()
        ));
        std::fs::write(
            &tgt_path,
            concat!(
                "##fileformat=VCFv4.2\n",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tt1\n",
                "1\t100\tv1\tA\tG\t.\tPASS\t.\tGT\t0|0\n"
            ),
        )
        .unwrap();
        std::fs::write(
            &ref_path,
            concat!(
                "##fileformat=VCFv4.2\n",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tr1\tr2\n",
                "1\t100\tv1\tA\tG\t.\tPASS\t.\tGT\t0|2\t0|0\n"
            ),
        )
        .unwrap();

        for ploidy_mode in [PloidyMode::Inbred, PloidyMode::Diploid] {
            let cfg = super::HaploidIbdConfig {
                target: tgt_path.clone(),
                reference: Some(ref_path.clone()),
                output: out_path.clone(),
                ploidy_mode,
                ..super::HaploidIbdConfig::default()
            };
            let res = super::run_haploid_ibd(cfg);
            assert!(
                res.is_err(),
                "biallelic reference VCF site with GT=0|2 must error in {ploidy_mode:?} mode"
            );
        }
        let _ = std::fs::remove_file(&tgt_path);
        let _ = std::fs::remove_file(&ref_path);
        let _ = std::fs::remove_file(format!("{}.jhibd", out_path.display()));
    }

    #[test]
    fn viterbi_ancestry_flips_and_uses_swapped_ref_alt_markers() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir();
        let tgt_path = dir.join(format!(
            "janusx_haploid_vit_swap_tgt_{}_{unique}.vcf",
            std::process::id()
        ));
        let ref_path = dir.join(format!(
            "janusx_haploid_vit_swap_ref_{}_{unique}.vcf",
            std::process::id()
        ));
        let out_path = dir.join(format!(
            "janusx_haploid_vit_swap_out_{}_{unique}",
            std::process::id()
        ));

        let mut ref_vcf = String::from(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tr1\tr2\n",
        );
        let mut tgt_vcf = String::from(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tt1\n",
        );
        for m in 0..20usize {
            let pos = (m + 1) * 10_000;
            let r1 = m % 2;
            let r2 = 1 - r1;
            // Target encodes swapped REF/ALT (G/A vs ref A/G), so target allele matching r1 is 1 - r1.
            let t1_swapped = 1 - r1;
            ref_vcf.push_str(&format!(
                "1\t{pos}\tv{m}\tA\tG\t.\tPASS\t.\tGT\t{r1}|{r1}\t{r2}|{r2}\n"
            ));
            tgt_vcf.push_str(&format!(
                "1\t{pos}\tv{m}\tG\tA\t.\tPASS\t.\tGT\t{t1_swapped}|{t1_swapped}\n"
            ));
        }
        std::fs::write(&ref_path, ref_vcf).unwrap();
        std::fs::write(&tgt_path, tgt_vcf).unwrap();

        let cfg = super::HaploidIbdConfig {
            target: tgt_path.clone(),
            reference: Some(ref_path.clone()),
            output: out_path.clone(),
            ploidy_mode: PloidyMode::Inbred,
            ancestry_model: super::types::AncestryModel::Viterbi,
            write_tsv: true,
            ..super::HaploidIbdConfig::default()
        };
        let summary =
            super::run_haploid_ibd(cfg).expect("Viterbi must align swapped REF/ALT sites");
        assert_eq!(summary.aligned_exact_markers, 0);
        assert_eq!(summary.aligned_swapped_markers, 20);
        assert_eq!(summary.aligned_incompatible_markers, 0);
        assert_eq!(summary.markers_processed, 20);
        assert_eq!(summary.segments_written, 1);

        let tsv_path = summary.tsv_path.expect("tsv_path present");
        let gz_file = std::fs::File::open(&tsv_path).unwrap();
        let mut dec = flate2::read::GzDecoder::new(gz_file);
        let mut tsv_text = String::new();
        std::io::Read::read_to_string(&mut dec, &mut tsv_text).unwrap();
        let data_line = tsv_text.lines().nth(1).expect("segment row present");
        let cols: Vec<&str> = data_line.split('\t').collect();
        assert_eq!(cols[0], "t1");
        assert_eq!(cols[7], "r1");
        assert_eq!(cols[11], "20");

        let _ = std::fs::remove_file(&tgt_path);
        let _ = std::fs::remove_file(&ref_path);
        let _ = std::fs::remove_file(format!("{}.jhibd", out_path.display()));
        let _ = std::fs::remove_file(&tsv_path);
    }

    #[test]
    fn viterbi_emit_posterior_jhibd05_roundtrip_and_byte_exact_hard_payload() {
        use super::sparse_io::read_ancestry_segments_archive;
        use super::types::{AncestryModel, DosageEncoding};

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir();
        let ref_path = dir.join(format!(
            "janusx_vit_post_ref_{}_{unique}.vcf",
            std::process::id()
        ));
        let tgt_path = dir.join(format!(
            "janusx_vit_post_tgt_{}_{unique}.vcf",
            std::process::id()
        ));
        let out_hard = dir.join(format!(
            "janusx_vit_post_hard_{}_{unique}",
            std::process::id()
        ));
        let out_f32 = dir.join(format!(
            "janusx_vit_post_f32_{}_{unique}",
            std::process::id()
        ));
        let out_u8 = dir.join(format!(
            "janusx_vit_post_u8_{}_{unique}",
            std::process::id()
        ));

        let hash_bit = |m: usize, seed: usize| -> u8 {
            let mut x = (m as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (seed as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            (x & 1) as u8
        };

        // 8 known founders, 8 targets across 2 chromosomes:
        //   - chr1 (120 SNPs, 2.4 Mb): targets t0..t5 share an out-of-panel tract in [40..100) so
        //     `--discover-oop` discovers OOP_1 on chr1; t6 is pure F0; t7 has an unshared OOP tract.
        //   - chr2 (80 SNPs, 1.6 Mb): all targets match known founders (zero OOP tracks on chr2),
        //     testing the no-OOP chromosome fallback when `--discover-oop --viterbi-emit-posterior`.
        let n_ref = 8usize;
        let n_tgt = 8usize;
        let mut ref_vcf = String::from(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
        );
        for p in 0..n_ref {
            ref_vcf.push_str(&format!("\tf{p}"));
        }
        ref_vcf.push('\n');
        let mut tgt_vcf = String::from(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
        );
        for t in 0..n_tgt {
            tgt_vcf.push_str(&format!("\tt{t}"));
        }
        tgt_vcf.push('\n');

        for m in 0..120usize {
            let pos = (m + 1) * 20_000;
            let mut f_alleles = [0u8; 8];
            ref_vcf.push_str(&format!("1\t{pos}\tc1_{m}\tA\tG\t.\tPASS\t.\tGT"));
            for p in 0..n_ref {
                let a = hash_bit(m, p + 1);
                f_alleles[p] = a;
                ref_vcf.push_str(&format!("\t{a}|{a}"));
            }
            ref_vcf.push('\n');
            let oop_shared = hash_bit(m, 101);
            let oop_solo = hash_bit(m, 202);
            tgt_vcf.push_str(&format!("1\t{pos}\tc1_{m}\tA\tG\t.\tPASS\t.\tGT"));
            for t in 0..n_tgt {
                let a = if t < 6 && (40..100).contains(&m) {
                    oop_shared
                } else if t == 7 && (40..100).contains(&m) {
                    oop_solo
                } else {
                    f_alleles[t % n_ref]
                };
                tgt_vcf.push_str(&format!("\t{a}|{a}"));
            }
            tgt_vcf.push('\n');
        }
        for m in 0..80usize {
            let pos = (m + 1) * 20_000;
            let mut f_alleles = [0u8; 8];
            ref_vcf.push_str(&format!("2\t{pos}\tc2_{m}\tA\tG\t.\tPASS\t.\tGT"));
            for p in 0..n_ref {
                // Make f0 and f1 identical on [0..30) of chr2 to create an IBS tie.
                let a = if p == 1 && m < 30 {
                    f_alleles[0]
                } else {
                    hash_bit(m + 500, p + 1)
                };
                f_alleles[p] = a;
                ref_vcf.push_str(&format!("\t{a}|{a}"));
            }
            ref_vcf.push('\n');
            tgt_vcf.push_str(&format!("2\t{pos}\tc2_{m}\tA\tG\t.\tPASS\t.\tGT"));
            for t in 0..n_tgt {
                let a = f_alleles[t % n_ref];
                tgt_vcf.push_str(&format!("\t{a}|{a}"));
            }
            tgt_vcf.push('\n');
        }
        std::fs::write(&ref_path, ref_vcf).unwrap();
        std::fs::write(&tgt_path, tgt_vcf).unwrap();

        let base_cfg = super::HaploidIbdConfig {
            target: tgt_path.clone(),
            reference: Some(ref_path.clone()),
            output: out_hard.clone(),
            ploidy_mode: PloidyMode::Inbred,
            ancestry_model: AncestryModel::Viterbi,
            discover_oop: true,
            oop_window_bp: 600_000,
            oop_min_cluster_size: 4,
            ancestry_step_cm: 0.1,
            ..super::HaploidIbdConfig::default()
        };
        let sum_hard = super::run_haploid_ibd(base_cfg.clone()).expect("hard Viterbi-OOP run");
        assert!(
            sum_hard.oop_tracks_discovered >= 1,
            "chr1 must discover >= 1 OOP track"
        );

        let mut cfg_f32 = base_cfg.clone();
        cfg_f32.output = out_f32.clone();
        cfg_f32.viterbi_emit_posterior = true;
        cfg_f32.fb_dosage_encoding = DosageEncoding::F32;
        let sum_f32 = super::run_haploid_ibd(cfg_f32).expect("soft F32 Viterbi-OOP run");

        let mut cfg_u8 = base_cfg.clone();
        cfg_u8.output = out_u8.clone();
        cfg_u8.viterbi_emit_posterior = true;
        cfg_u8.fb_dosage_encoding = DosageEncoding::U8;
        let sum_u8 = super::run_haploid_ibd(cfg_u8).expect("soft U8 Viterbi-OOP run");

        let anc_hard = read_ancestry_segments_archive(std::path::Path::new(&sum_hard.output_path))
            .expect("read JHIBD03");
        let anc_f32 = read_ancestry_segments_archive(std::path::Path::new(&sum_f32.output_path))
            .expect("read JHIBD05 F32");
        let anc_u8 = read_ancestry_segments_archive(std::path::Path::new(&sum_u8.output_path))
            .expect("read JHIBD05 U8");

        assert_eq!(anc_hard.version, 3);
        assert_eq!(anc_f32.version, 5);
        assert_eq!(anc_u8.version, 5);
        assert_eq!(anc_hard.reference_sample_ids, anc_f32.reference_sample_ids);
        assert_eq!(anc_hard.reference_sample_ids, anc_u8.reference_sample_ids);

        // Byte-for-byte identity of decoded hard segments and divergent_segments payloads.
        assert_eq!(
            bincode::serialize(&anc_hard.segments).unwrap(),
            bincode::serialize(&anc_f32.segments).unwrap(),
            "JHIBD05 F32 hard segments must match JHIBD03 byte-for-byte"
        );
        assert_eq!(
            bincode::serialize(&anc_hard.divergent_segments).unwrap(),
            bincode::serialize(&anc_f32.divergent_segments).unwrap(),
            "JHIBD05 F32 divergent_segments must match JHIBD03 byte-for-byte"
        );
        assert_eq!(
            bincode::serialize(&anc_hard.segments).unwrap(),
            bincode::serialize(&anc_u8.segments).unwrap(),
            "JHIBD05 U8 hard segments must match JHIBD03 byte-for-byte"
        );
        assert_eq!(
            bincode::serialize(&anc_hard.divergent_segments).unwrap(),
            bincode::serialize(&anc_u8.divergent_segments).unwrap(),
            "JHIBD05 U8 divergent_segments must match JHIBD03 byte-for-byte"
        );

        // Both chromosomes (chr1 with OOP Pass-2, chr2 with no-OOP fallback) must carry
        // JHIBD05 soft bins with consistent n_parents and exact 4-way mass conservation.
        for (label, anc, tol) in [("F32", &anc_f32, 2e-4_f32), ("U8", &anc_u8, 2e-3_f32)] {
            assert_eq!(
                anc.fallback_chrom_bins.len(),
                2,
                "{label}: expected soft bins for both chr1 and chr2"
            );
            for cb in &anc.fallback_chrom_bins {
                assert_eq!(cb.n_parents, anc.reference_sample_ids.len());
                assert!(cb.has_mass_conservation());
                let err = cb.verify_mass_conservation(tol).unwrap_or_else(|e| {
                    panic!(
                        "{label} chrom={} mass conservation failed: {e}",
                        cb.chrom_idx
                    )
                });
                assert!(err <= tol, "{label} chrom={} err={err}", cb.chrom_idx);
            }
        }

        // Verify zero-modification hgwas consumption of JHIBD05 Viterbi-OOP archive.
        let compact = crate::hgwas::CompactHgwasArchive::from_segments_archive(anc_f32)
            .expect("CompactHgwasArchive must load Viterbi-OOP JHIBD05 directly");
        assert!(compact.total_bins > 0);

        // Reject invalid combination with non-Viterbi model.
        let mut bad_cfg = base_cfg;
        bad_cfg.ancestry_model = AncestryModel::Fb;
        bad_cfg.discover_oop = false;
        bad_cfg.viterbi_emit_posterior = true;
        assert!(super::run_haploid_ibd(bad_cfg).is_err());

        for p in [
            ref_path,
            tgt_path,
            std::path::PathBuf::from(&sum_hard.output_path),
            std::path::PathBuf::from(&sum_f32.output_path),
            std::path::PathBuf::from(&sum_u8.output_path),
        ] {
            let _ = std::fs::remove_file(&p);
        }
        for tracks in [
            sum_hard.oop_tracks_path,
            sum_f32.oop_tracks_path,
            sum_u8.oop_tracks_path,
        ]
        .into_iter()
        .flatten()
        {
            let _ = std::fs::remove_file(&tracks);
        }
    }
}
