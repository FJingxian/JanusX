use super::max6_gene_stream::{
    prepare_max6_interval_streamed_ld_with_callback, Max6GeneOutputSpool,
};
use super::*;

pub(super) const MAX6_WINDOW_STREAM_UNSUPPORTED_ORDER: &str =
    "__MAX6_WINDOW_STREAM_UNSUPPORTED_ORDER__";

pub(super) struct Max6WindowStreamPrep {
    pub(super) global_site_keep: Vec<bool>,
    pub(super) packed_source_rows: Vec<usize>,
    pub(super) logic_bits: GarfieldLogicBits,
    pub(super) units: Vec<GarfieldLogicUnit>,
    pub(super) source_unit_indices: Vec<usize>,
}

pub(super) struct Max6StreamWindowRow {
    pub(super) qc_index: usize,
    pub(super) source_row: usize,
    pub(super) logic_site: GarfieldLogicSite,
    pub(super) snp_name_missing: bool,
    pub(super) snp_hash: u64,
    pub(super) pos: i32,
    pub(super) logic_words: Option<Vec<u64>>,
    pub(super) logic_hash: u64,
    pub(super) support: Option<u32>,
    pub(super) block_support: Option<Vec<u16>>,
}

thread_local! {
    static STREAM_SNP_NAME_SLOTS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    static STREAM_EXACT_DEDUP_SLOTS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn intern_stream_allele(pool: &mut HashSet<Arc<str>>, text: &str) -> Arc<str> {
    if text.len() <= 1 && text.is_ascii() {
        intern_logic_site_text_owned(pool, text)
    } else {
        Arc::<str>::from(text)
    }
}

pub(super) fn build_stream_window_logic_site(
    site: &SiteInfo,
    row_flip: bool,
    raw_chrom_pool: &mut HashSet<Arc<str>>,
    allele_pool: &mut HashSet<Arc<str>>,
) -> (GarfieldLogicSite, bool, u64) {
    let chrom = intern_logic_site_text_owned(raw_chrom_pool, site.chrom.as_str());
    let trimmed_snp = site.snp.trim();
    let snp_name_missing = garfield_snp_name_missing(trimmed_snp);
    let snp_hash = hash_str_fast(trimmed_snp);
    let snp_name = Arc::<str>::from(trimmed_snp);
    let (ref_text, alt_text) = if row_flip {
        (site.alt_allele.as_str(), site.ref_allele.as_str())
    } else {
        (site.ref_allele.as_str(), site.alt_allele.as_str())
    };
    let ref_allele = intern_stream_allele(allele_pool, ref_text);
    let alt_allele = intern_stream_allele(allele_pool, alt_text);
    (
        GarfieldLogicSite::owned(
            chrom,
            site.pos,
            snp_name,
            ref_allele,
            alt_allele,
            GarfieldLogicSiteMode::Bin,
        ),
        snp_name_missing,
        snp_hash,
    )
}

fn stream_window_uses_inherited_snp_names(rows: &[Arc<Max6StreamWindowRow>]) -> bool {
    if rows.is_empty() {
        return false;
    }
    if rows.iter().any(|row| row.snp_name_missing) {
        return false;
    }
    if rows.len() == 1 {
        return true;
    }
    if rows.len() > u32::MAX as usize {
        let mut seen = HashSet::<&str>::with_capacity(rows.len());
        return rows.iter().all(|row| seen.insert(row.logic_site.snp()));
    }
    let cap = rows.len().saturating_mul(2).next_power_of_two().max(16);
    let mask = cap - 1;
    STREAM_SNP_NAME_SLOTS.with(|cell| {
        let mut table = cell.borrow_mut();
        if table.len() < cap {
            table.resize(cap, u32::MAX);
        }
        let slots = &mut table[..cap];
        slots.fill(u32::MAX);
        for (idx, row) in rows.iter().enumerate() {
            let hash = row.snp_hash;
            let mut slot = (hash as usize) & mask;
            loop {
                let existing = slots[slot];
                if existing == u32::MAX {
                    slots[slot] = idx as u32;
                    break;
                }
                let other = &rows[existing as usize];
                if other.snp_hash == hash && other.logic_site.snp() == row.logic_site.snp() {
                    return false;
                }
                slot = (slot + 1) & mask;
            }
        }
        true
    })
}

pub(super) fn dedup_stream_window_rows_exact(
    rows: &[Arc<Max6StreamWindowRow>],
    row_words: usize,
    n_samples: usize,
    unit_desc: &str,
) -> Result<Vec<usize>, String> {
    let n_rows = rows.len();
    if n_rows == 0 {
        return Ok(Vec::new());
    }
    let cap = n_rows.saturating_mul(2).next_power_of_two().max(16);
    let mask = cap - 1;
    let interrupt_interval = garfield_ld_interrupt_check_interval();
    STREAM_EXACT_DEDUP_SLOTS.with(|cell| {
        let mut table = cell.borrow_mut();
        if table.len() < cap {
            table.resize(cap, u32::MAX);
        }
        let slots = &mut table[..cap];
        slots.fill(u32::MAX);
        let mut selected = Vec::with_capacity(n_rows);
        for (idx, row) in rows.iter().enumerate() {
            check_garfield_ld_interrupt(idx, interrupt_interval)?;
            let words = row.logic_words.as_ref().ok_or_else(|| {
                format!(
                    "streamed Max6 {} includes unpacked source row {}",
                    unit_desc, row.source_row
                )
            })?;
            if words.len() != row_words {
                return Err(format!(
                    "streamed Max6 {} contains inconsistent packed row width",
                    unit_desc
                ));
            }
            let support = match row.support {
                Some(s) => s as usize,
                None => words.iter().map(|w| w.count_ones() as usize).sum::<usize>(),
            };
            if support == 0 || support == n_samples {
                continue;
            }
            let hash = row.logic_hash;
            let mut slot = (hash as usize) & mask;
            let mut duplicate = false;
            loop {
                let existing = slots[slot];
                if existing == u32::MAX {
                    slots[slot] = idx as u32;
                    break;
                }
                let other = &rows[existing as usize];
                if other.logic_hash == hash
                    && other.logic_words.as_deref() == Some(words.as_slice())
                {
                    duplicate = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if !duplicate {
                selected.push(idx);
            }
        }
        Ok(selected)
    })
}

fn resolve_stream_window_selected_logic_sites(
    rows: &[Arc<Max6StreamWindowRow>],
    selected_indices: &[usize],
) -> Vec<GarfieldLogicSite> {
    if stream_window_uses_inherited_snp_names(rows) {
        return selected_indices
            .iter()
            .map(|&idx| rows[idx].logic_site.clone())
            .collect();
    }
    let mut snp_pool = HashSet::<Arc<str>>::new();
    selected_indices
        .iter()
        .map(|&idx| {
            let mut site = rows[idx].logic_site.clone();
            let GarfieldLogicSiteBacking::Owned { chrom, snp, .. } = &mut site.backing else {
                unreachable!("streamed Max6 rows always use owned logic-site backing")
            };
            let fallback = format!("{}_{}", chrom, site.pos);
            *snp = intern_logic_site_text_owned(&mut snp_pool, fallback.as_str());
            site
        })
        .collect()
}

pub(super) fn resolve_stream_window_logic_sites(
    rows: &[Arc<Max6StreamWindowRow>],
) -> Vec<GarfieldLogicSite> {
    if stream_window_uses_inherited_snp_names(rows) {
        return rows.iter().map(|row| row.logic_site.clone()).collect();
    }
    let mut snp_pool = HashSet::<Arc<str>>::new();
    rows.iter()
        .map(|row| {
            let mut site = row.logic_site.clone();
            let GarfieldLogicSiteBacking::Owned { chrom, snp, .. } = &mut site.backing else {
                unreachable!("streamed Max6 rows always use owned logic-site backing")
            };
            let fallback = format!("{}_{}", chrom, site.pos);
            *snp = intern_logic_site_text_owned(&mut snp_pool, fallback.as_str());
            site
        })
        .collect()
}

pub(super) struct Max6StreamWindowState {
    pub(super) chrom: String,
    pub(super) min_bp: i32,
    pub(super) last_bp: i32,
    pub(super) next_center: i64,
    pub(super) rows: VecDeque<Arc<Max6StreamWindowRow>>,
    pub(super) previous_signature: Option<(usize, usize, usize)>,
    pub(super) done: bool,
}

pub(super) struct Max6StreamWindowTask {
    pub(super) original_unit_index: usize,
    pub(super) unit_kind: String,
    pub(super) ld_tags_preselected: bool,
    pub(super) unit: GarfieldLogicUnit,
    /// Window, gene, and geneset tasks share active stream rows until LD
    /// selection materializes the task's compact candidate matrix.
    pub(super) shared_rows: Vec<Arc<Max6StreamWindowRow>>,
}

pub(super) struct Max6WindowStreamLdPrep {
    pub(super) global_site_keep: Vec<bool>,
    pub(super) units: Vec<Max6PreparedUnitMetadata>,
    pub(super) screen_units: Vec<Max6GrmMax6LdPreparedUnit>,
    pub(super) original_unit_indices: Vec<usize>,
    pub(super) active_source_rows: Vec<usize>,
    pub(super) source_marker_count: usize,
    pub(super) window_pair_count: usize,
    pub(super) qc_row_count: usize,
    pub(super) distinct_window_count: usize,
    pub(super) selected_window_count: usize,
    pub(super) max_active_rows: usize,
    pub(super) max_task_batch_bytes: usize,
    pub(super) upstream_timing: Max6StreamUpstreamTiming,
}

pub(super) struct Max6WindowPairUniverseAccumulator {
    pub(super) current_chrom: Option<String>,
    pub(super) units: Vec<Max6GrmMax6LdPreparedUnit>,
    pub(super) active_rows: Vec<usize>,
    pub(super) window_pair_count: usize,
    pub(super) total_pair_count: usize,
    pub(super) total_active_rows: usize,
    pub(super) total_window_pair_count: usize,
}

impl Default for Max6WindowPairUniverseAccumulator {
    fn default() -> Self {
        Self {
            current_chrom: None,
            units: Vec::new(),
            active_rows: Vec::new(),
            window_pair_count: 0,
            total_pair_count: 0,
            total_active_rows: 0,
            total_window_pair_count: 0,
        }
    }
}

impl Max6WindowPairUniverseAccumulator {
    pub(super) fn push_window(
        &mut self,
        chrom: &str,
        unit: &Max6GrmMax6LdPreparedUnit,
    ) -> Result<(), String> {
        if self
            .current_chrom
            .as_deref()
            .is_some_and(|current| current != chrom)
        {
            self.finish_chromosome()?;
        }
        if self.current_chrom.is_none() {
            self.current_chrom = Some(chrom.to_string());
        }
        let rows = unit.selected_global_rows.as_slice();
        self.window_pair_count = self
            .window_pair_count
            .checked_add(max6_stream_pair_occurrences(unit))
            .ok_or_else(|| "Max6 chromosome pair-occurrence count overflow".to_string())?;
        if !rows.is_empty() {
            self.active_rows.extend_from_slice(rows);
            self.units.push(Max6GrmMax6LdPreparedUnit {
                selected_global_rows: rows.to_vec(),
                pair_groups: unit.pair_groups.clone(),
                ld_compression: Vec::new(),
            });
        }
        Ok(())
    }

    pub(super) fn finish_chromosome(&mut self) -> Result<(), String> {
        if !self.active_rows.is_empty() {
            self.active_rows.sort_unstable();
            self.active_rows.dedup();
            let n_global_rows = self
                .active_rows
                .last()
                .copied()
                .and_then(|last| last.checked_add(1))
                .ok_or_else(|| "Max6 chromosome active-row bound overflow".to_string())?;
            let ownership = Max6ScreenPairOwnership::build(
                self.units.as_slice(),
                self.active_rows.as_slice(),
                n_global_rows,
            )?;
            let pair_count = count_max6_pairs_by_membership(
                self.active_rows.as_slice(),
                self.window_pair_count,
                &ownership,
            )?;
            self.total_pair_count = self
                .total_pair_count
                .checked_add(pair_count)
                .ok_or_else(|| "Max6 genome-wide unique-pair count overflow".to_string())?;
            self.total_active_rows = self
                .total_active_rows
                .checked_add(self.active_rows.len())
                .ok_or_else(|| "Max6 genome-wide active-marker count overflow".to_string())?;
            self.total_window_pair_count = self
                .total_window_pair_count
                .checked_add(self.window_pair_count)
                .ok_or_else(|| "Max6 genome-wide pair-occurrence count overflow".to_string())?;
        }
        self.current_chrom = None;
        self.units.clear();
        self.active_rows.clear();
        self.window_pair_count = 0;
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<(usize, usize, usize), String> {
        self.finish_chromosome()?;
        Ok((
            self.total_pair_count,
            self.total_active_rows,
            self.total_window_pair_count,
        ))
    }
}

pub(super) struct Max6StreamWindowSelection {
    pub(super) metadata: Max6PreparedUnitMetadata,
    pub(super) unit: GarfieldLogicUnit,
    /// `None` means `prepared_source.selected_global_rows` is already compact
    /// and can also serve as the candidate-to-source mapping.
    pub(super) candidate_source_rows: Option<Vec<usize>>,
    pub(super) bits: GarfieldLogicBits,
    pub(super) prepared_local: Max6GrmMax6LdPreparedUnit,
    pub(super) prepared_source: Max6GrmMax6LdPreparedUnit,
}

pub(super) fn max6_stream_window_task_materialized_bytes(
    task: &Max6StreamWindowTask,
    row_words: usize,
) -> usize {
    task.shared_rows.iter().fold(0usize, |total, row| {
        total
            .saturating_add(row_words.saturating_mul(std::mem::size_of::<u64>()))
            .saturating_add(if row.block_support.is_some() {
                std::mem::size_of::<u32>()
            } else {
                0
            })
            .saturating_add(row.block_support.as_ref().map_or(0, |support| {
                support.len().saturating_mul(std::mem::size_of::<u16>())
            }))
    })
}

fn max6_stream_pair_occurrences(unit: &Max6GrmMax6LdPreparedUnit) -> usize {
    let n_rows = unit.selected_global_rows.len();
    let total = n_rows.saturating_mul(n_rows.saturating_sub(1)) / 2;
    let excluded = unit
        .pair_groups
        .as_ref()
        .map(|groups| {
            let mut counts = HashMap::<usize, usize>::new();
            for &group in groups {
                *counts.entry(group).or_default() += 1;
            }
            counts
                .values()
                .map(|&count| count.saturating_mul(count.saturating_sub(1)) / 2)
                .sum::<usize>()
        })
        .unwrap_or(0);
    total.saturating_sub(excluded)
}

pub(super) fn select_max6_stream_window_task(
    task: Max6StreamWindowTask,
    sample_indices: &[usize],
    row_words: usize,
    n_samples: usize,
    ld_tag_r2: f64,
) -> Result<Max6StreamWindowSelection, String> {
    let Max6StreamWindowTask {
        original_unit_index,
        unit_kind,
        ld_tags_preselected,
        unit,
        shared_rows,
    } = task;
    let compact_selected_rows = !ld_tags_preselected;
    let n_rows = shared_rows.len();
    if !ld_tags_preselected
        && ld_tag_r2 == 1.0
        && !(unit_kind == "geneset" && unit.spans.len() > 1)
        && sample_indices_are_full_identity(sample_indices, n_samples)
        && n_rows <= u32::MAX as usize
    {
        let unit_desc = format!("{} '{}'", unit_kind, unit.label);
        let selected_local = dedup_stream_window_rows_exact(
            shared_rows.as_slice(),
            row_words,
            n_samples,
            unit_desc.as_str(),
        )?;
        let kept_n = selected_local.len();
        let mut selected_source_rows = Vec::with_capacity(kept_n);
        let mut selected_bits = Vec::with_capacity(kept_n.saturating_mul(row_words));
        for &idx in selected_local.iter() {
            let row = &shared_rows[idx];
            selected_source_rows.push(row.source_row);
            let words = row
                .logic_words
                .as_deref()
                .expect("validated packed logic words in exact dedup");
            selected_bits.extend_from_slice(words);
        }
        let selected_sites = resolve_stream_window_selected_logic_sites(
            shared_rows.as_slice(),
            selected_local.as_slice(),
        );
        drop(shared_rows);
        let logic_bits = GarfieldLogicBits {
            bits_flat: selected_bits,
            bits_mmap: None,
            bits_mmap_words: 0,
            bits_mmap_owner: None,
            bits_hi_flat: None,
            row_words,
            sample_ids: Vec::new(),
            sites: selected_sites,
            group_ids: build_logic_mode_group_ids(kept_n, GarfieldBinMode::Bin),
            n_samples,
        };
        let prepared_local = Max6GrmMax6LdPreparedUnit {
            selected_global_rows: (0..kept_n).collect(),
            pair_groups: None,
            ld_compression: Vec::new(),
        };
        let prepared_source = Max6GrmMax6LdPreparedUnit {
            selected_global_rows: selected_source_rows,
            pair_groups: None,
            ld_compression: Vec::new(),
        };
        let unit_label = unit.label;
        let unit_spans = unit.spans;
        let unit = GarfieldLogicUnit {
            label: unit_label.clone(),
            indices: (0..kept_n).collect(),
            spans: unit_spans.clone(),
        };
        let metadata = Max6PreparedUnitMetadata {
            original_unit_index,
            label: unit_label,
            spans: unit_spans,
        };
        return Ok(Max6StreamWindowSelection {
            metadata,
            unit,
            candidate_source_rows: None,
            bits: logic_bits,
            prepared_local,
            prepared_source,
        });
    }
    let support_cache_required = ld_tag_r2 < 1.0 && !ld_tags_preselected;
    let block_words = garfield_ld_block_words();
    let block_count = row_words.div_ceil(block_words);
    let mut source_rows = Vec::with_capacity(n_rows);
    let mut logic_words = Vec::with_capacity(n_rows.saturating_mul(row_words));
    let mut support = Vec::with_capacity(if support_cache_required { n_rows } else { 0 });
    let mut block_support = Vec::with_capacity(if support_cache_required {
        n_rows.saturating_mul(block_count)
    } else {
        0
    });
    for row in shared_rows.iter() {
        let words = row.logic_words.as_ref().ok_or_else(|| {
            format!(
                "streamed Max6 {} '{}' includes unpacked source row {}",
                unit_kind, unit.label, row.source_row
            )
        })?;
        if words.len() != row_words {
            return Err(format!(
                "streamed Max6 {} '{}' contains inconsistent packed row width",
                unit_kind, unit.label
            ));
        }
        source_rows.push(row.source_row);
        logic_words.extend_from_slice(words);
        if support_cache_required {
            if let Some(value) = row.support {
                support.push(value);
            }
            if let Some(values) = row.block_support.as_ref() {
                block_support.extend_from_slice(values);
            }
        }
    }
    let logic_sites = resolve_stream_window_logic_sites(shared_rows.as_slice());
    drop(shared_rows);
    if logic_words.len() != n_rows.saturating_mul(row_words) || logic_sites.len() != n_rows {
        return Err(format!(
            "streamed Max6 window '{}' has inconsistent genotype or metadata rows ({} words, {} source rows, {} sites, {} words per row)",
            unit.label,
            logic_words.len(),
            n_rows,
            logic_sites.len(),
            row_words,
        ));
    }
    let mut logic_bits = GarfieldLogicBits {
        bits_flat: logic_words,
        bits_mmap: None,
        bits_mmap_words: 0,
        bits_mmap_owner: None,
        bits_hi_flat: None,
        row_words,
        sample_ids: Vec::new(),
        sites: logic_sites,
        group_ids: build_logic_mode_group_ids(n_rows, GarfieldBinMode::Bin),
        n_samples,
    };
    let support_cache = if support_cache_required {
        if support.len() != n_rows || block_support.len() != n_rows.saturating_mul(block_count) {
            return Err(format!(
                "streamed Max6 window '{}' has an incomplete LD support cache",
                unit.label
            ));
        }
        Some(GarfieldLdSupportCache {
            n_rows,
            row_words,
            block_words,
            block_count,
            support,
            block_support,
            sparse_global_to_local: None,
        })
    } else {
        None
    };
    let candidates = (0..n_rows).collect::<Vec<_>>();
    let unit = GarfieldLogicUnit {
        label: unit.label.clone(),
        indices: candidates,
        spans: unit.spans.clone(),
    };
    let selected = if ld_tags_preselected {
        let selected_global_rows = (0..n_rows).collect::<Vec<_>>();
        let pair_groups = build_unit_window_group_ids(
            &unit,
            selected_global_rows.as_slice(),
            logic_bits.sites.as_slice(),
            unit_kind.as_str(),
        );
        Max6GrmMax6LdPreparedUnit {
            selected_global_rows,
            pair_groups,
            ld_compression: Vec::new(),
        }
    } else {
        prepare_max6_grmmax6_ld_unit_with_support_cache(
            &unit,
            unit_kind.as_str(),
            &logic_bits,
            sample_indices,
            support_cache.as_ref(),
            ld_tag_r2,
        )?
    };
    let map_row = |row: usize| {
        source_rows
            .get(row)
            .copied()
            .ok_or_else(|| format!("streamed Max6 LD row {row} is outside its window"))
    };
    let selected_local_rows = selected.selected_global_rows;
    let selected_pair_groups = selected.pair_groups;
    let selected_source_rows = selected_local_rows
        .iter()
        .map(|&row| map_row(row))
        .collect::<Result<Vec<_>, _>>()?;
    let prepared_source = Max6GrmMax6LdPreparedUnit {
        selected_global_rows: selected_source_rows,
        pair_groups: selected_pair_groups.clone(),
        ld_compression: selected
            .ld_compression
            .iter()
            .map(|record| {
                Ok(GarfieldLdCompressionRecord {
                    kept_global_row: map_row(record.kept_global_row)?,
                    dropped_global_row: map_row(record.dropped_global_row)?,
                    r2: record.r2,
                })
            })
            .collect::<Result<Vec<_>, String>>()?,
    };
    let (prepared_local, candidate_source_rows) = if compact_selected_rows {
        let identity_selection = selected_local_rows.len() == n_rows
            && selected_local_rows
                .iter()
                .enumerate()
                .all(|(idx, &row)| idx == row);
        if !identity_selection {
            let mut selected_bits =
                Vec::with_capacity(selected_local_rows.len().saturating_mul(row_words));
            let mut selected_sites = Vec::with_capacity(selected_local_rows.len());
            for &candidate_row in selected_local_rows.iter() {
                let start = candidate_row.saturating_mul(row_words);
                let end = start.saturating_add(row_words);
                let row = logic_bits.bits().get(start..end).ok_or_else(|| {
                    format!(
                        "streamed Max6 {} '{}' selected row {candidate_row} is outside its candidate matrix",
                        unit_kind, unit.label
                    )
                })?;
                selected_bits.extend_from_slice(row);
                let site = logic_bits.sites.get(candidate_row).ok_or_else(|| {
                    format!(
                        "streamed Max6 {} '{}' selected row {candidate_row} is outside its candidate metadata",
                        unit_kind, unit.label
                    )
                })?;
                selected_sites.push(site.clone());
            }
            logic_bits.bits_flat = selected_bits;
            logic_bits.sites = selected_sites;
            logic_bits.group_ids =
                build_logic_mode_group_ids(selected_local_rows.len(), GarfieldBinMode::Bin);
        }
        (
            Max6GrmMax6LdPreparedUnit {
                selected_global_rows: (0..selected_local_rows.len()).collect(),
                pair_groups: selected_pair_groups.clone(),
                ld_compression: Vec::new(),
            },
            None,
        )
    } else {
        (
            Max6GrmMax6LdPreparedUnit {
                selected_global_rows: selected_local_rows,
                pair_groups: selected_pair_groups,
                ld_compression: Vec::new(),
            },
            Some(source_rows),
        )
    };
    let unit_indices = if compact_selected_rows {
        (0..prepared_local.selected_global_rows.len()).collect()
    } else {
        (0..n_rows).collect()
    };
    let unit_label = unit.label.clone();
    let unit_spans = unit.spans;
    let unit = GarfieldLogicUnit {
        label: unit_label,
        indices: unit_indices,
        spans: unit_spans,
    };
    let metadata = Max6PreparedUnitMetadata {
        original_unit_index,
        label: unit.label.clone(),
        spans: unit.spans.clone(),
    };
    Ok(Max6StreamWindowSelection {
        metadata,
        unit,
        candidate_source_rows,
        bits: logic_bits,
        prepared_local,
        prepared_source,
    })
}

pub(super) fn process_max6_stream_window_batch(
    tasks: &mut Vec<Max6StreamWindowTask>,
    sample_indices: &[usize],
    row_words: usize,
    n_samples: usize,
    ld_tag_r2: f64,
    pool: Option<&rayon::ThreadPool>,
    units: &mut Vec<Max6PreparedUnitMetadata>,
    screen_units: &mut Vec<Max6GrmMax6LdPreparedUnit>,
    original_unit_indices: &mut Vec<usize>,
    active_source_rows: &mut Vec<usize>,
    window_pair_count: &mut usize,
    any_eligible_unit: &mut bool,
    retain_prepared_metadata: bool,
) -> Result<Vec<Max6StreamWindowSelection>, String> {
    if tasks.is_empty() {
        return Ok(Vec::new());
    }
    let batch = std::mem::take(tasks);
    let results = if let Some(pool) = pool {
        pool.install(|| {
            batch
                .into_par_iter()
                .map(|task| {
                    select_max6_stream_window_task(
                        task,
                        sample_indices,
                        row_words,
                        n_samples,
                        ld_tag_r2,
                    )
                })
                .collect::<Result<Vec<_>, String>>()
        })?
    } else {
        batch
            .into_iter()
            .map(|task| {
                select_max6_stream_window_task(
                    task,
                    sample_indices,
                    row_words,
                    n_samples,
                    ld_tag_r2,
                )
            })
            .collect::<Result<Vec<_>, String>>()?
    };
    for selection in results.iter() {
        let selected_rows = &selection.prepared_source.selected_global_rows;
        *any_eligible_unit |= selected_rows.len() >= 2;
        *window_pair_count = window_pair_count
            .saturating_add(max6_stream_pair_occurrences(&selection.prepared_source));
        if retain_prepared_metadata {
            active_source_rows.extend(selected_rows.iter().copied());
            original_unit_indices.push(selection.metadata.original_unit_index);
            units.push(selection.metadata.clone());
            screen_units.push(selection.prepared_source.clone());
        }
    }
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_max6_stream_windows(
    state: &mut Max6StreamWindowState,
    max_bp: i32,
    at_chromosome_end: bool,
    extension: usize,
    step: usize,
    scan_bimranges: &[GarfieldScanBimRange],
    next_original_unit_index: &mut usize,
    distinct_window_count: &mut usize,
    selected_window_count: &mut usize,
    tasks: &mut Vec<Max6StreamWindowTask>,
    task_batch_bytes: &mut usize,
    max_task_batch_bytes: &mut usize,
) -> Result<(), String> {
    if state.done {
        return Ok(());
    }
    let extension_i64 = extension.max(1) as i64;
    let step_i64 = step.max(1) as i64;
    loop {
        let right_unclipped = state.next_center.saturating_add(extension_i64);
        if !at_chromosome_end && i64::from(max_bp) <= right_unclipped {
            break;
        }
        let left = state
            .next_center
            .saturating_sub(extension_i64)
            .max(i64::from(state.min_bp));
        let right = if at_chromosome_end {
            right_unclipped.min(i64::from(max_bp))
        } else {
            right_unclipped
        };
        let mut rows = Vec::<Arc<Max6StreamWindowRow>>::new();
        for row in state.rows.iter() {
            let pos = i64::from(row.pos);
            if pos < left {
                continue;
            }
            if pos > right {
                break;
            }
            rows.push(Arc::clone(row));
        }
        if let (Some(first), Some(last)) = (rows.first(), rows.last()) {
            let signature = (first.qc_index, last.qc_index, rows.len());
            if state.previous_signature != Some(signature) {
                let bp_start = clamp_i64_to_i32(left);
                let bp_end = clamp_i64_to_i32(right);
                let unit = GarfieldLogicUnit {
                    label: format!("{}:{}-{}", state.chrom, bp_start, bp_end),
                    indices: Vec::new(),
                    spans: vec![GarfieldUnitSpan {
                        chrom: state.chrom.clone(),
                        bp_start,
                        bp_end,
                    }],
                };
                *distinct_window_count = distinct_window_count.saturating_add(1);
                if scan_bimranges.is_empty() || unit_overlaps_scan_bimranges(&unit, scan_bimranges)
                {
                    let row_words = rows
                        .first()
                        .and_then(|row| row.logic_words.as_ref())
                        .map_or(0, Vec::len);
                    if row_words == 0 {
                        return Err(format!(
                            "selected streamed window '{}' has no packed genotype rows",
                            unit.label
                        ));
                    }
                    let task = Max6StreamWindowTask {
                        original_unit_index: *next_original_unit_index,
                        unit_kind: "window".to_string(),
                        ld_tags_preselected: false,
                        unit,
                        shared_rows: rows,
                    };
                    let task_bytes = max6_stream_window_task_materialized_bytes(&task, row_words);
                    *task_batch_bytes = task_batch_bytes.saturating_add(task_bytes);
                    *max_task_batch_bytes = (*max_task_batch_bytes).max(*task_batch_bytes);
                    tasks.push(task);
                    *selected_window_count = selected_window_count.saturating_add(1);
                }
                *next_original_unit_index = next_original_unit_index.saturating_add(1);
                state.previous_signature = Some(signature);
            }
        }

        if at_chromosome_end && i64::from(max_bp) <= state.next_center {
            state.done = true;
            break;
        }
        let next_center = state.next_center.saturating_add(step_i64);
        if next_center > i64::from(i32::MAX) {
            state.done = true;
            break;
        }
        state.next_center = next_center;
        let keep_from = state
            .next_center
            .saturating_sub(extension_i64)
            .max(i64::from(state.min_bp));
        while state
            .rows
            .front()
            .is_some_and(|row| i64::from(row.pos) < keep_from)
        {
            state.rows.pop_front();
        }
    }
    if at_chromosome_end {
        state.rows.clear();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_max6_stream_chromosome(
    state: &mut Max6StreamWindowState,
    restrict_genotypes_to_scope: bool,
    tail_scope_complete: bool,
    scan_bimranges: &[GarfieldScanBimRange],
    extension: usize,
    step: usize,
    next_original_unit_index: &mut usize,
    distinct_window_count: &mut usize,
    selected_window_count: &mut usize,
    tasks: &mut Vec<Max6StreamWindowTask>,
    task_batch_bytes: &mut usize,
    max_task_batch_bytes: &mut usize,
) -> Result<(), String> {
    let (max_bp, at_chromosome_end) = if !restrict_genotypes_to_scope || tail_scope_complete {
        (state.last_bp, true)
    } else if let Some(scope_end) = max6_window_stream_scope_finish_bp(
        state.chrom.as_str(),
        scan_bimranges,
        (extension.max(1) as i64).saturating_mul(2),
    ) {
        (scope_end, false)
    } else {
        (state.last_bp, true)
    };
    emit_max6_stream_windows(
        state,
        max_bp,
        at_chromosome_end,
        extension,
        step,
        scan_bimranges,
        next_original_unit_index,
        distinct_window_count,
        selected_window_count,
        tasks,
        task_batch_bytes,
        max_task_batch_bytes,
    )?;
    if !at_chromosome_end {
        state.done = true;
        state.rows.clear();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_max6_window_streamed_ld(
    prefix: &str,
    sample_ids: &[String],
    sample_indices: &[usize],
    extension: usize,
    step: Option<usize>,
    scan_bimranges: &[GarfieldScanBimRange],
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    threads: usize,
    ld_tag_r2: f64,
    mem_tracker: Option<&GarfieldStageMemoryTracker>,
) -> Result<Max6WindowStreamLdPrep, String> {
    prepare_max6_window_streamed_ld_with_callback(
        prefix,
        sample_ids,
        sample_indices,
        extension,
        step,
        scan_bimranges,
        maf_threshold,
        max_missing_rate,
        het_threshold,
        snps_only,
        threads,
        0,
        ld_tag_r2,
        mem_tracker,
        false,
        None,
        None,
    )
}

pub(super) type Max6WindowFusedBatchCallback<'a> = dyn FnMut(Vec<Max6StreamWindowSelection>, Option<&rayon::ThreadPool>) -> Result<(), String>
    + 'a;
pub(super) type Max6WindowStreamProgressCallback<'a> =
    dyn FnMut(usize, usize) -> Result<(), String> + 'a;

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_max6_window_streamed_ld_with_callback(
    prefix: &str,
    sample_ids: &[String],
    sample_indices: &[usize],
    extension: usize,
    step: Option<usize>,
    scan_bimranges: &[GarfieldScanBimRange],
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    threads: usize,
    logic_mem_budget_bytes: u64,
    ld_tag_r2: f64,
    mem_tracker: Option<&GarfieldStageMemoryTracker>,
    restrict_to_bimrange_scope: bool,
    mut on_batch: Option<&mut Max6WindowFusedBatchCallback<'_>>,
    mut on_progress: Option<&mut Max6WindowStreamProgressCallback<'_>>,
) -> Result<Max6WindowStreamLdPrep, String> {
    if !(0.0..=0.5).contains(&maf_threshold) {
        return Err("maf_threshold must be within [0, 0.5]".to_string());
    }
    if !(0.0..=1.0).contains(&max_missing_rate) {
        return Err("max_missing_rate must be within [0, 1.0]".to_string());
    }
    if !(0.0..=1.0).contains(&het_threshold) {
        return Err("het_threshold must be within [0, 1.0]".to_string());
    }
    if sample_ids.is_empty() || sample_ids.len() != sample_indices.len() {
        return Err(format!(
            "Max6 window stream requires matching nonempty sample IDs/indices; got {}/{}",
            sample_ids.len(),
            sample_indices.len()
        ));
    }
    validate_max6_ld_tag_r2(ld_tag_r2)?;

    let restrict_genotypes_to_scope =
        restrict_to_bimrange_scope && on_batch.is_some() && !scan_bimranges.is_empty();
    let anchor_ready_chroms = Arc::new(Mutex::new(HashSet::<String>::new()));
    let tail_scope_complete_chroms = Arc::new(Mutex::new(HashSet::<String>::new()));
    let anchor_ready_for_consumer = Arc::clone(&anchor_ready_chroms);
    let tail_scope_complete_for_consumer = Arc::clone(&tail_scope_complete_chroms);
    let mut source = Max6WindowRangeSource::new(
        prefix,
        scan_bimranges,
        extension,
        restrict_genotypes_to_scope,
        anchor_ready_chroms,
        tail_scope_complete_chroms,
    )?;
    let source_marker_count = source.n_source_rows();
    if let Some(callback) = on_progress.as_deref_mut() {
        callback(0, source_marker_count)?;
    }
    let n_samples_total = source.n_samples();
    if sample_indices.iter().any(|&index| index >= n_samples_total) {
        return Err("selected sample index out of range for Max6 window stream".to_string());
    }
    let n_samples = sample_indices.len();
    let row_words = words_for_samples(n_samples);
    let bytes_per_variant = source.bytes_per_snp();
    let default_chunk_rows = source.max_chunk_rows().max(1);
    let (chunk_rows, task_batch_byte_limit) = if logic_mem_budget_bytes == 0 {
        (default_chunk_rows, 64usize * 1024 * 1024)
    } else {
        let budget = usize::try_from(logic_mem_budget_bytes).unwrap_or(usize::MAX);
        let estimated_row_bytes = bytes_per_variant
            .saturating_add(row_words.saturating_mul(std::mem::size_of::<u64>()))
            .saturating_add(std::mem::size_of::<Max6FusedRowQc>())
            .saturating_add(std::mem::size_of::<SiteInfo>())
            .saturating_add(std::mem::size_of::<usize>());
        // Reserve roughly half of the requested budget for the two decode/QC
        // buffers and one quarter for pending window tasks. The remaining
        // quarter covers worker scratch, the current window state, and output
        // buffers. A single oversized window remains an unavoidable floor.
        let chunk_rows = (budget / 4 / estimated_row_bytes.max(1))
            .max(1)
            .min(default_chunk_rows);
        let task_limit = (budget / 4).min(64 * 1024 * 1024).max(1);
        (chunk_rows, task_limit)
    };
    source.set_max_chunk_rows(chunk_rows);
    let selected_rows_seen = source.selected_rows_seen();
    let qc_plan = Max6QcSamplePlan::new(sample_indices, n_samples_total);
    let prep_threads = effective_threads_local(threads).max(1);
    let pool = if prep_threads > 1 {
        crate::stats_common::get_cached_pool(prep_threads).map_err(|error| error.to_string())?
    } else {
        None
    };

    let mut global_site_keep = if on_batch.is_some() {
        Vec::new()
    } else {
        vec![false; source_marker_count]
    };
    let retain_prepared_metadata = on_batch.is_none();
    let mut fail_missing = 0usize;
    let mut fail_het = 0usize;
    let mut fail_no_non_missing = 0usize;
    let mut fail_maf = 0usize;
    let mut fail_non_simple_snp = 0usize;
    let mut het_sites = 0usize;
    let mut raw_missing_sites = 0usize;
    let mut qc_row_count = 0usize;
    let mut distinct_window_count = 0usize;
    let mut selected_window_count = 0usize;
    let mut max_active_rows = 0usize;
    let mut max_task_batch_bytes = 0usize;
    let extension_bp = (extension.max(1) as i64).saturating_mul(2);
    let in_pack_scope =
        |site: &SiteInfo| max6_window_site_in_pack_scope(site, scan_bimranges, extension_bp);
    let extension_eff = extension.max(1);
    let step_eff = step.unwrap_or((extension_eff / 2).max(1)).max(1);
    let worker_count = pool
        .as_ref()
        .map_or(1, |pool| pool.current_num_threads())
        .max(1);
    // Keep enough adjacent windows together for the Max6 batch scanner to
    // merge overlapping pair work. The independent byte cap below remains the
    // memory bound when dense windows exceed this count-based target.
    let task_batch_limit = worker_count.saturating_mul(8).max(1);
    let support_cache_required = ld_tag_r2 < 1.0;
    let support_block_words = garfield_ld_block_words();
    let support_block_count = row_words.div_ceil(support_block_words);
    let mut tasks = Vec::<Max6StreamWindowTask>::new();
    let mut task_batch_bytes = 0usize;
    let train_indices = (0..n_samples).collect::<Vec<_>>();
    let mut units = Vec::<Max6PreparedUnitMetadata>::new();
    let mut screen_units = Vec::<Max6GrmMax6LdPreparedUnit>::new();
    let mut original_unit_indices = Vec::<usize>::new();
    let mut active_source_rows = Vec::<usize>::new();
    let mut window_pair_count = 0usize;
    let mut any_eligible_unit = false;
    let mut next_original_unit_index = 0usize;
    let mut next_qc_index = 0usize;
    let mut window_state: Option<Max6StreamWindowState> = None;
    let mut seen_qc_chromosomes = HashSet::<String>::new();
    let mut anchor_ready_marked = HashSet::<String>::new();
    let mut chrom_pool = HashMap::<String, Arc<str>>::new();
    let mut raw_chrom_pool = HashSet::<Arc<str>>::new();
    let mut allele_pool = HashSet::<Arc<str>>::new();
    let mut unsupported_order = false;
    let metadata_io_ns = AtomicU64::new(0);
    let genotype_io_ns = AtomicU64::new(0);
    let chunks_read = AtomicUsize::new(0);
    let mut qc_pack_wall_seconds = 0.0_f64;
    let mut window_emit_wall_seconds = 0.0_f64;
    let mut ld_select_wall_seconds = 0.0_f64;
    let pipeline_depth = if logic_mem_budget_bytes == 0 { 6 } else { 4 };

    let (mut metadata_source, mut genotype_source) = source.into_sources();
    crate::pipeline::run_three_stage(
        pipeline_depth,
        || Max6WindowStreamChunk::new(chunk_rows, bytes_per_variant, row_words),
        || {
            let started = Instant::now();
            let run = metadata_source.next_run();
            metadata_io_ns.fetch_add(
                started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
            run
        },
        |run, chunk| {
            let started = Instant::now();
            let filled = genotype_source.fill_chunk(run, chunk);
            genotype_io_ns.fetch_add(
                started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                Ordering::Relaxed,
            );
            if matches!(filled, Ok(true)) {
                chunks_read.fetch_add(1, Ordering::Relaxed);
            }
            filled
        },
        |chunk| {
            if let Some(error) = chunk.error.take() {
                return Err(error);
            }
            let rows = chunk.sites.len();
            if rows == 0 {
                return Ok(());
            }
            let qc_started = Instant::now();
            let required_words = rows
                .checked_mul(row_words)
                .ok_or_else(|| "Max6 window logic chunk size overflow".to_string())?;
            if chunk.logic_bits.len() < required_words {
                chunk.logic_bits.resize(required_words, 0);
            }
            if chunk.qc.len() < rows {
                chunk.qc.resize(rows, Max6FusedRowQc::default());
            }
            let qc_batch = &mut chunk.qc[..rows];
            let row_bits = &mut chunk.logic_bits[..required_words];
            let sites = &chunk.sites;
            let packed_genotypes = &chunk.packed_genotypes;
            let mut process_rows = || {
                row_bits
                    .par_chunks_mut(row_words)
                    .zip(qc_batch.par_iter_mut())
                    .enumerate()
                    .for_each(|(offset, (dst_words, qc_dst))| {
                        let site = &sites[offset];
                        let row_start = offset * bytes_per_variant;
                        let row = &packed_genotypes[row_start..row_start + bytes_per_variant];
                        let simple_snp_alleles = !snps_only
                            || (is_simple_snp_allele(&site.ref_allele)
                                && is_simple_snp_allele(&site.alt_allele));
                        let pack_logic = in_pack_scope(site);
                        *qc_dst = scan_max6_row_qc_and_pack_logic_fast(
                            row,
                            &qc_plan,
                            maf_threshold,
                            max_missing_rate,
                            het_threshold,
                            simple_snp_alleles,
                            pack_logic,
                            dst_words,
                        );
                    });
            };
            if let Some(pool) = pool.as_ref() {
                pool.install(process_rows);
            } else {
                process_rows();
            }
            qc_pack_wall_seconds += qc_started.elapsed().as_secs_f64();
            check_ctrlc()?;

            let mut emit_started = Instant::now();
            for offset in 0..rows {
                let qc = chunk.qc[offset];
                let source_row = chunk.source_rows[offset];
                if qc.keep {
                    if !global_site_keep.is_empty() {
                        global_site_keep[source_row] = true;
                    }
                    let site = &chunk.sites[offset];
                    if restrict_genotypes_to_scope {
                        let anchor_chrom =
                            chrom_base_view(site.chrom.as_str()).to_ascii_lowercase();
                        if anchor_ready_marked.insert(anchor_chrom.clone()) {
                            anchor_ready_for_consumer
                                .lock()
                                .map_err(|_| {
                                    "Max6 window range anchor state was poisoned".to_string()
                                })?
                                .insert(anchor_chrom);
                        }
                    }
                    let chrom_key = normalize_chrom(site.chrom.as_str());
                    let chrom = chrom_pool
                        .entry(chrom_key.clone())
                        .or_insert_with(|| Arc::<str>::from(chrom_key.as_str()))
                        .clone();
                    let is_in_scope = in_pack_scope(site);
                    let source_words =
                        &chunk.logic_bits[offset * row_words..(offset + 1) * row_words];
                    let (logic_words, support, block_support) = if is_in_scope {
                        let words = source_words.to_vec();
                        if support_cache_required {
                            let mut blocks = vec![0u16; support_block_count];
                            let support = fill_ld_block_supports(
                                words.as_slice(),
                                support_block_words,
                                blocks.as_mut_slice(),
                            );
                            (
                                Some(words),
                                Some(u32::try_from(support).unwrap_or(u32::MAX)),
                                Some(blocks),
                            )
                        } else {
                            (Some(words), Some(qc.logic_support), None)
                        }
                    } else {
                        (None, None, None)
                    };
                    let (logic_site, snp_name_missing, snp_hash) = build_stream_window_logic_site(
                        site,
                        qc.row_flip,
                        &mut raw_chrom_pool,
                        &mut allele_pool,
                    );
                    let row = Arc::new(Max6StreamWindowRow {
                        qc_index: next_qc_index,
                        source_row,
                        logic_site,
                        snp_name_missing,
                        snp_hash,
                        pos: site.pos,
                        logic_words,
                        logic_hash: if is_in_scope { qc.logic_hash } else { 0 },
                        support,
                        block_support,
                    });
                    next_qc_index = next_qc_index.saturating_add(1);
                    qc_row_count = qc_row_count.saturating_add(1);
                    match window_state.as_mut() {
                        Some(state) if state.chrom == chrom.as_ref() => {
                            if site.pos < state.last_bp {
                                unsupported_order = true;
                                return Err(MAX6_WINDOW_STREAM_UNSUPPORTED_ORDER.to_string());
                            }
                            state.last_bp = site.pos;
                            state.rows.push_back(row);
                        }
                        Some(state) => {
                            if seen_qc_chromosomes.contains(chrom.as_ref()) {
                                unsupported_order = true;
                                return Err(MAX6_WINDOW_STREAM_UNSUPPORTED_ORDER.to_string());
                            }
                            let tail_scope_complete = tail_scope_complete_for_consumer
                                .lock()
                                .map_err(|_| {
                                    "Max6 window range tail state was poisoned".to_string()
                                })?
                                .contains(state.chrom.as_str());
                            finish_max6_stream_chromosome(
                                state,
                                restrict_genotypes_to_scope,
                                tail_scope_complete,
                                scan_bimranges,
                                extension_eff,
                                step_eff,
                                &mut next_original_unit_index,
                                &mut distinct_window_count,
                                &mut selected_window_count,
                                &mut tasks,
                                &mut task_batch_bytes,
                                &mut max_task_batch_bytes,
                            )?;
                            seen_qc_chromosomes.insert(state.chrom.clone());
                            window_state = Some(Max6StreamWindowState {
                                chrom: chrom.to_string(),
                                min_bp: site.pos,
                                last_bp: site.pos,
                                next_center: i64::from(site.pos),
                                rows: VecDeque::new(),
                                previous_signature: None,
                                done: false,
                            });
                            window_state
                                .as_mut()
                                .expect("new Max6 window state was inserted")
                                .rows
                                .push_back(row);
                        }
                        None => {
                            if seen_qc_chromosomes.contains(chrom.as_ref()) {
                                unsupported_order = true;
                                return Err(MAX6_WINDOW_STREAM_UNSUPPORTED_ORDER.to_string());
                            }
                            window_state = Some(Max6StreamWindowState {
                                chrom: chrom.to_string(),
                                min_bp: site.pos,
                                last_bp: site.pos,
                                next_center: i64::from(site.pos),
                                rows: VecDeque::new(),
                                previous_signature: None,
                                done: false,
                            });
                            window_state
                                .as_mut()
                                .expect("new Max6 window state was inserted")
                                .rows
                                .push_back(row);
                        }
                    }
                    if let Some(state) = window_state.as_mut() {
                        max_active_rows = max_active_rows.max(state.rows.len());
                        emit_max6_stream_windows(
                            state,
                            site.pos,
                            false,
                            extension_eff,
                            step_eff,
                            scan_bimranges,
                            &mut next_original_unit_index,
                            &mut distinct_window_count,
                            &mut selected_window_count,
                            &mut tasks,
                            &mut task_batch_bytes,
                            &mut max_task_batch_bytes,
                        )?;
                    }
                    let should_flush = tasks.len() >= task_batch_limit
                        || task_batch_bytes >= task_batch_byte_limit;
                    if should_flush {
                        window_emit_wall_seconds += emit_started.elapsed().as_secs_f64();
                        let ld_started = Instant::now();
                        let selections = process_max6_stream_window_batch(
                            &mut tasks,
                            train_indices.as_slice(),
                            row_words,
                            n_samples,
                            ld_tag_r2,
                            pool.as_deref(),
                            &mut units,
                            &mut screen_units,
                            &mut original_unit_indices,
                            &mut active_source_rows,
                            &mut window_pair_count,
                            &mut any_eligible_unit,
                            retain_prepared_metadata,
                        )?;
                        ld_select_wall_seconds += ld_started.elapsed().as_secs_f64();
                        if let Some(callback) = on_batch.as_deref_mut() {
                            callback(selections, pool.as_deref())?;
                        }
                        task_batch_bytes = 0;
                        emit_started = Instant::now();
                    }
                } else {
                    match qc.reason {
                        MAX6_FUSED_QC_FAIL_MISSING => fail_missing += 1,
                        MAX6_FUSED_QC_FAIL_HET => fail_het += 1,
                        MAX6_FUSED_QC_FAIL_NO_HOMOZYGOUS => fail_no_non_missing += 1,
                        MAX6_FUSED_QC_FAIL_MAF => fail_maf += 1,
                        MAX6_FUSED_QC_FAIL_NON_SIMPLE_SNP => fail_non_simple_snp += 1,
                        _ => {}
                    }
                }
                if qc.has_het {
                    het_sites += 1;
                }
                if qc.has_raw_missing {
                    raw_missing_sites += 1;
                }
            }
            window_emit_wall_seconds += emit_started.elapsed().as_secs_f64();
            if let Some(tracker) = mem_tracker {
                tracker.sample_now();
            }
            if let Some(callback) = on_progress.as_deref_mut() {
                let done = chunk
                    .source_rows
                    .last()
                    .map_or(0, |source_row| source_row.saturating_add(1));
                let progress_total = source_marker_count.max(1);
                let progress_done = if progress_total > 1 {
                    done.min(progress_total - 1)
                } else {
                    0
                };
                callback(progress_done, progress_total)?;
            }
            Ok(())
        },
    )
    .map_err(|error| {
        if unsupported_order {
            MAX6_WINDOW_STREAM_UNSUPPORTED_ORDER.to_string()
        } else {
            error
        }
    })?;

    let finish_emit_started = Instant::now();
    if let Some(state) = window_state.as_mut() {
        let tail_scope_complete = tail_scope_complete_for_consumer
            .lock()
            .map_err(|_| "Max6 window range tail state was poisoned".to_string())?
            .contains(state.chrom.as_str());
        finish_max6_stream_chromosome(
            state,
            restrict_genotypes_to_scope,
            tail_scope_complete,
            scan_bimranges,
            extension_eff,
            step_eff,
            &mut next_original_unit_index,
            &mut distinct_window_count,
            &mut selected_window_count,
            &mut tasks,
            &mut task_batch_bytes,
            &mut max_task_batch_bytes,
        )?;
    }
    window_emit_wall_seconds += finish_emit_started.elapsed().as_secs_f64();
    let final_ld_started = Instant::now();
    let selections = process_max6_stream_window_batch(
        &mut tasks,
        train_indices.as_slice(),
        row_words,
        n_samples,
        ld_tag_r2,
        pool.as_deref(),
        &mut units,
        &mut screen_units,
        &mut original_unit_indices,
        &mut active_source_rows,
        &mut window_pair_count,
        &mut any_eligible_unit,
        retain_prepared_metadata,
    )?;
    ld_select_wall_seconds += final_ld_started.elapsed().as_secs_f64();
    if let Some(callback) = on_batch.as_deref_mut() {
        callback(selections, pool.as_deref())?;
    }

    if qc_row_count == 0 {
        if !scan_bimranges.is_empty() && !selected_rows_seen.load(Ordering::Relaxed) {
            return Err("--bimrange matched no BIM/PVAR chromosomes".to_string());
        }
        return Err(format_zero_sites_pure_line_error(
            n_samples,
            n_samples_total,
            source_marker_count,
            maf_threshold,
            max_missing_rate,
            het_threshold,
            snps_only,
            fail_missing,
            fail_het,
            fail_no_non_missing,
            fail_maf,
            fail_non_simple_snp,
            het_sites,
            raw_missing_sites,
        ));
    }
    if selected_window_count == 0 {
        return Err(if scan_bimranges.is_empty() {
            "no scan units were built from the globally QC-passing markers".to_string()
        } else {
            "--bimrange matched no Max6 scan units".to_string()
        });
    }
    if !any_eligible_unit {
        return Err("Max6 scan found no eligible LD-tag unit with at least two markers".into());
    }
    if retain_prepared_metadata {
        active_source_rows.sort_unstable();
        active_source_rows.dedup();
        if active_source_rows.len() < 2 {
            return Err("Max6 streamed LD selection produced fewer than two active markers".into());
        }
        if units.len() != screen_units.len() || units.len() != original_unit_indices.len() {
            return Err("streamed Max6 window unit metadata lengths disagree".to_string());
        }
    }
    let upstream_timing = Max6StreamUpstreamTiming {
        metadata_io_wall_seconds: metadata_io_ns.load(Ordering::Relaxed) as f64 * 1e-9,
        genotype_io_wall_seconds: genotype_io_ns.load(Ordering::Relaxed) as f64 * 1e-9,
        qc_pack_wall_seconds,
        window_emit_wall_seconds,
        ld_select_wall_seconds,
        chunks_read: chunks_read.load(Ordering::Relaxed),
    };
    Ok(Max6WindowStreamLdPrep {
        global_site_keep,
        units,
        screen_units,
        original_unit_indices,
        active_source_rows,
        source_marker_count,
        window_pair_count,
        qc_row_count,
        distinct_window_count,
        selected_window_count,
        max_active_rows,
        max_task_batch_bytes,
        upstream_timing,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_max6_fused_grm_int_scan(
    unit_kind: &str,
    gene_groups: Option<&[Vec<(String, i32, i32)>]>,
    gene_group_names: Option<&[String]>,
    prefix: &str,
    sample_ids: &[String],
    sample_indices: &[usize],
    extension: usize,
    step: Option<usize>,
    scan_bimranges: &[GarfieldScanBimRange],
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    threads: usize,
    logic_mem_budget_bytes: u64,
    ld_tag_r2: f64,
    y: &[f64],
    train_fit: Arc<GarfieldResidualResult>,
    p_c: Option<&[f64]>,
    no_grm_projector: Option<&NoGrmCovariateProjector>,
    train_idx_local: &[usize],
    test_idx_local: &[usize],
    response: ResponseKind,
    engine: Option<MlEngine>,
    importance: ImportanceKind,
    perm_cfg: PermutationConfig,
    ml_top_k: usize,
    ml_top_frac: f64,
    tree_cfg: ExtraTreesConfig,
    beam_params: &BeamSearchParams,
    final_top_k: usize,
    min_cell: usize,
    min_cell_fraction: f64,
    seed: u64,
    out_prefix: Option<&str>,
    progress_callback: Option<&Py<PyAny>>,
    write_provenance: bool,
) -> Result<GarfieldLogicPipelineResult, String> {
    let interval_unit_mode = matches!(unit_kind, "gene" | "geneset");
    if interval_unit_mode && (gene_groups.is_none() || gene_group_names.is_none()) {
        return Err(format!(
            "fused Max6 {unit_kind} scan requires intervals and labels"
        ));
    }
    let total_wall_t0 = Instant::now();
    let n_samples = sample_ids.len();
    if n_samples == 0 || n_samples != sample_indices.len() || y.len() != n_samples {
        return Err(format!(
            "fused Max6 {unit_kind} scan sample lengths disagree: ids={}, indices={}, y={}",
            n_samples,
            sample_indices.len(),
            y.len()
        ));
    }
    let min_cell = min_cell::resolve_min_cell(min_cell, min_cell_fraction, n_samples)?;
    let score_scale = if train_fit.no_grm_boundary {
        if !(train_fit.sigma_e2.is_finite() && train_fit.sigma_e2 > 0.0) {
            return Err(format!(
                "Max6 -> GRM-INT no-GRM boundary requires positive finite sigma_e2, got {}",
                train_fit.sigma_e2
            ));
        }
        1.0 / train_fit.sigma_e2
    } else {
        if !(train_fit.sigma_g2.is_finite() && train_fit.sigma_g2 > 0.0) {
            return Err(format!(
                "Max6 -> GRM-INT requires positive finite sigma_g2, got {}",
                train_fit.sigma_g2
            ));
        }
        1.0 / train_fit.sigma_g2
    };
    let projected_y = if let Some(p_c) = p_c {
        validate_grm_int_dense_projection(n_samples, p_c)?;
        project_phenotype_for_candidate_rerank(p_c, n_samples, y)
    } else if let Some(projector) = no_grm_projector {
        if projector.n_samples() != n_samples {
            return Err(format!(
                "fused Max6 no-GRM projector sample count {} != {n_samples}",
                projector.n_samples()
            ));
        }
        projector.project(y)?
    } else {
        return Err("fused Max6 scan requires P_C or a no-GRM projector".to_string());
    };
    let scaled_total_quadratic = score_scale
        * y.iter()
            .zip(projected_y.iter())
            .map(|(&value, &projected)| value * projected)
            .sum::<f64>();
    if !score_scale.is_finite()
        || score_scale <= 0.0
        || !scaled_total_quadratic.is_finite()
        || scaled_total_quadratic <= 0.0
    {
        return Err(format!(
            "fused Max6 score scale/quadratic is invalid: scale={score_scale}, quadratic={scaled_total_quadratic}"
        ));
    }
    let shared_y_lookup = PackedYSumLookup::build(train_fit.residualized_y.as_slice(), n_samples)?;
    let scan_started = Instant::now();

    let pair_path = out_prefix.map(max6_grmmax6_pairs_output_path);
    let pair_tmp_path = if let Some(path) = pair_path.as_ref() {
        Some(reserve_stream_temp_path(path)?)
    } else {
        None
    };
    let _pair_tmp_owner = pair_tmp_path
        .as_ref()
        .map(|path| Max6BitsTempFileOwner { path: path.clone() });
    let mut pair_writer = if let Some(path) = pair_tmp_path.as_ref() {
        let header = format!("{MAX6_GRM_INT_PAIRS_HEADER}\n");
        Some(crate::stats_common::AsyncTsvWriter::with_config(
            path.to_string_lossy().as_ref(),
            header.as_bytes(),
            8 * 1024 * 1024,
            2,
        )?)
    } else {
        None
    };
    let provenance_path = if let Some(prefix) = out_prefix {
        if write_provenance {
            Some(max6_grm_int_provenance_output_path(prefix))
        } else {
            remove_stale_max6_grm_int_provenance(prefix, false)?;
            None
        }
    } else {
        None
    };
    let provenance_tmp_path = if let Some(path) = provenance_path.as_ref() {
        Some(reserve_stream_temp_path(path)?)
    } else {
        None
    };
    let _provenance_tmp_owner = provenance_tmp_path
        .as_ref()
        .map(|path| Max6BitsTempFileOwner { path: path.clone() });
    let mut provenance_writer = if let Some(path) = provenance_tmp_path.as_ref() {
        Some(crate::stats_common::AsyncTsvWriter::with_config(
            path.to_string_lossy().as_ref(),
            b"output_row_index\tunit_index_zero_based\tunit_label\n",
            8 * 1024 * 1024,
            2,
        )?)
    } else {
        None
    };
    let mut gene_output_spool = if interval_unit_mode && pair_writer.is_some() {
        Some(Max6GeneOutputSpool::new(
            gene_groups.map_or(0, |groups| groups.len()),
        )?)
    } else {
        None
    };

    let mut output_count = 0usize;
    let mut output_row_index = 0usize;
    let mut screen_candidate_count = 0usize;
    let mut final_screen_subset_audit_pairs_checked = 0usize;
    let mut observed_scan_timing = Max6ObservedScanTiming::default();
    let mut pair_universe_accumulator = Max6WindowPairUniverseAccumulator::default();
    let mut skipped_messages = Vec::<String>::new();
    let shared_grm_int_score_pairs = parse_env_usize("JX_GARFIELD_GRM_INT_SCORE_PAIRS")
        .unwrap_or(if cfg!(windows) { 32 } else { 64 });
    let stage_threads = effective_threads_local(threads).max(1);
    let stage_pool = if stage_threads > 1 {
        crate::stats_common::get_cached_pool(stage_threads).map_err(|error| error.to_string())?
    } else {
        None
    };
    let grm_int_dense_ctx = p_c
        .map(|matrix| {
            grm_max6::GrmIntDenseContext::new(
                matrix,
                projected_y.as_slice(),
                n_samples,
                stage_pool.as_deref(),
            )
        })
        .transpose()?;

    struct FusedScreenedBatch {
        selections: Vec<Max6StreamWindowSelection>,
        scans: Vec<Option<Max6GrmMax6UnitScan>>,
        scan_unit_indices: Vec<usize>,
        batch_source_rows_len: usize,
        batch_bits: Vec<u64>,
        row_words: usize,
        batch_screen: Option<logic_residual_screen::ResidualScreenBatchResult>,
        pair_plan: Option<Max6SharedCandidatePairPlan>,
        screen_kernel_seconds: f64,
        screen_batch_prepare_wall_seconds: f64,
    }

    let progress_stage = match unit_kind {
        "gene" => "garfield_gene_fused_scan",
        "geneset" => "garfield_geneset_fused_scan",
        _ => "garfield_window_fused_scan",
    };
    let progress_label = match unit_kind {
        "gene" => "Gscan",
        "geneset" => "Gset scan",
        _ => "Wscan",
    };
    garfield_stage_progress_notify(
        progress_callback,
        progress_stage,
        0,
        1,
        Some(&format!("starting {progress_label}")),
    )
    .map_err(|error| error.to_string())?;
    let mut notify_stream_progress = |done: usize, total: usize| {
        garfield_stage_progress_notify(progress_callback, progress_stage, done, total, None)
            .map_err(|error| error.to_string())
    };
    let on_stream_progress = if progress_callback.is_some() {
        Some(&mut notify_stream_progress as &mut Max6WindowStreamProgressCallback<'_>)
    } else {
        None
    };

    let stream = std::thread::scope(|scope| -> Result<Max6WindowStreamLdPrep, String> {
        let (tx_screen, rx_screen) =
            std::sync::mpsc::sync_channel::<Vec<Max6StreamWindowSelection>>(1);
        let (tx_grm, rx_grm) = std::sync::mpsc::sync_channel::<FusedScreenedBatch>(1);

        let stage_pool_ref = stage_pool.as_deref();
        let train_residualized_y = train_fit.residualized_y.as_slice();
        let shared_y_lookup_ref = &shared_y_lookup;
        let screen_handle = scope.spawn(move || -> Result<(), String> {
            while let Ok(selections) = rx_screen.recv() {
                if selections.is_empty() {
                    continue;
                }
                let batch_scan_started = Instant::now();
                let row_words = selections[0].bits.row_words;
                if selections
                    .iter()
                    .any(|selection| selection.bits.row_words != row_words)
                {
                    return Err(format!(
                        "fused Max6 {unit_kind} batch has inconsistent row widths"
                    ));
                }

                // Keep only LD-selected rows for the current bounded window batch.
                // Sorting by source row gives every unit a sorted compact membership
                // list, while repeated markers across overlapping windows share one
                // packed row and one GRM-INT score.
                let total_sel_rows: usize = selections
                    .iter()
                    .map(|s| s.prepared_local.selected_global_rows.len())
                    .sum();
                let mut origin_entries = Vec::<(usize, u32, u32)>::with_capacity(total_sel_rows);
                let mut unit_source_rows = Vec::<Vec<usize>>::with_capacity(selections.len());
                for (selection_index, selection) in selections.iter().enumerate() {
                    let candidate_source_rows = selection
                        .candidate_source_rows
                        .as_deref()
                        .unwrap_or(selection.prepared_source.selected_global_rows.as_slice());
                    let mut rows =
                        Vec::with_capacity(selection.prepared_local.selected_global_rows.len());
                    for &local_row in selection.prepared_local.selected_global_rows.iter() {
                        let source_row = *candidate_source_rows.get(local_row).ok_or_else(|| {
                            format!(
                                "fused Max6 selected row {local_row} is outside candidate metadata for '{}'",
                                selection.unit.label
                            )
                        })?;
                        origin_entries.push((source_row, selection_index as u32, local_row as u32));
                        rows.push(source_row);
                    }
                    unit_source_rows.push(rows);
                }
                origin_entries.sort_unstable_by_key(|entry| entry.0);
                origin_entries.dedup_by_key(|entry| entry.0);
                let batch_source_rows = origin_entries
                    .iter()
                    .map(|entry| entry.0)
                    .collect::<Vec<_>>();
                let mut batch_bits = vec![0u64; batch_source_rows.len().saturating_mul(row_words)];
                let copy_row = |(batch_idx, dst): (usize, &mut [u64])| -> Result<(), String> {
                    let (_, sel_idx_u32, local_row_u32) = origin_entries[batch_idx];
                    let selection = &selections[sel_idx_u32 as usize];
                    let local_row = local_row_u32 as usize;
                    let start = local_row.saturating_mul(row_words);
                    let end = start.saturating_add(row_words);
                    let row = selection.bits.bits().get(start..end).ok_or_else(|| {
                        format!(
                            "fused Max6 packed row {local_row} is outside window '{}'",
                            selection.unit.label
                        )
                    })?;
                    dst.copy_from_slice(row);
                    Ok(())
                };
                if let (Some(pool), true) = (stage_pool_ref, batch_source_rows.len() >= 256) {
                    pool.install(|| {
                        batch_bits
                            .par_chunks_exact_mut(row_words)
                            .enumerate()
                            .try_for_each(copy_row)
                    })?;
                } else {
                    for (batch_idx, dst) in batch_bits.chunks_exact_mut(row_words).enumerate() {
                        copy_row((batch_idx, dst))?;
                    }
                }
                let unit_selected_rows = if let (Some(&min_sr), Some(&max_sr)) =
                    (batch_source_rows.first(), batch_source_rows.last())
                {
                    let span = max_sr.saturating_sub(min_sr);
                    if span <= 2_000_000 {
                        let mut dense_map = vec![u32::MAX; span + 1];
                        for (idx, &sr) in batch_source_rows.iter().enumerate() {
                            dense_map[sr - min_sr] = idx as u32;
                        }
                        unit_source_rows
                            .iter()
                            .map(|source_rows| {
                                source_rows
                                    .iter()
                                    .map(|&sr| {
                                        let mapped = dense_map[sr - min_sr];
                                        if mapped == u32::MAX {
                                            Err(format!(
                                                "fused Max6 source row {sr} has no batch index"
                                            ))
                                        } else {
                                            Ok(mapped as usize)
                                        }
                                    })
                                    .collect::<Result<Vec<_>, String>>()
                            })
                            .collect::<Result<Vec<_>, String>>()?
                    } else {
                        unit_source_rows
                            .iter()
                            .map(|source_rows| {
                                source_rows
                                    .iter()
                                    .map(|sr| {
                                        batch_source_rows.binary_search(sr).map_err(|_| {
                                            format!(
                                                "fused Max6 source row {sr} has no batch index"
                                            )
                                        })
                                    })
                                    .collect::<Result<Vec<_>, String>>()
                            })
                            .collect::<Result<Vec<_>, String>>()?
                    }
                } else {
                    vec![Vec::new(); unit_source_rows.len()]
                };
                let scan_unit_indices = unit_selected_rows
                    .iter()
                    .enumerate()
                    .filter_map(|(index, rows)| (rows.len() >= 2).then_some(index))
                    .collect::<Vec<_>>();
                let scans = (0..selections.len())
                    .map(|index| {
                        if unit_selected_rows[index].len() >= 2 {
                            None
                        } else {
                            Some(Max6GrmMax6UnitScan {
                                outputs: Vec::new(),
                                permutation_pool: None,
                                deferred_screen: None,
                                screen_pairs_passed: 0,
                                final_screen_subset_audit_pairs_checked: 0,
                                candidate_pair_keys: Vec::new(),
                                candidate_score_observations: Vec::new(),
                                window_unique_candidate_endpoints: 0,
                                timing: Max6ObservedUnitTiming::default(),
                                skipped_message: Some(format!(
                                    "unit '{}' has fewer than two SNPs after Max6 marker selection",
                                    selections[index].unit.label
                                )),
                            })
                        }
                    })
                    .collect::<Vec<_>>();

                let (batch_screen, pair_plan, screen_kernel_seconds, screen_prepare_seconds) =
                    if !scan_unit_indices.is_empty() {
                        let batch_units = scan_unit_indices
                            .iter()
                            .map(|&index| logic_residual_screen::ResidualScreenBatchUnit {
                                selected_global_rows: unit_selected_rows[index].as_slice(),
                                pair_groups: selections[index]
                                    .prepared_local
                                    .pair_groups
                                    .as_deref(),
                            })
                            .collect::<Vec<_>>();
                        let all_batch_rows = (0..batch_source_rows.len()).collect::<Vec<_>>();
                        let batch_margins = OneCellMarginTable::build_for_rows_with_pool(
                            batch_bits.as_slice(),
                            row_words,
                            all_batch_rows.as_slice(),
                            train_residualized_y,
                            n_samples,
                            shared_y_lookup_ref,
                            stage_pool_ref,
                        )?;
                        let screen_started = Instant::now();
                        let prepare_secs = screen_started
                            .duration_since(batch_scan_started)
                            .as_secs_f64();
                        let run_batch_screen = || {
                            logic_residual_screen::scan_residual_pairs_packed_max6_batch(
                                batch_bits.as_slice(),
                                row_words,
                                batch_units.as_slice(),
                                train_residualized_y,
                                n_samples,
                                max6_grmmax6_screen_top_k(true, final_top_k),
                                min_cell,
                                shared_y_lookup_ref,
                                &batch_margins,
                                stage_pool_ref.is_some(),
                            )
                        };
                        let batch_screen = if let Some(pool) = stage_pool_ref {
                            pool.install(run_batch_screen)?
                        } else {
                            run_batch_screen()?
                        };
                        let kernel_secs = screen_started.elapsed().as_secs_f64();
                        if batch_screen.units.len() != scan_unit_indices.len() {
                            return Err(format!(
                                "fused Max6 batch scanner returned {} unit screens for {} requested units",
                                batch_screen.units.len(),
                                scan_unit_indices.len()
                            ));
                        }
                        let selected_rows_by_unit = scan_unit_indices
                            .iter()
                            .map(|&index| unit_selected_rows[index].as_slice())
                            .collect::<Vec<_>>();
                        let local_pairs_by_unit = batch_screen
                            .units
                            .iter()
                            .map(|screen| {
                                screen
                                    .candidates
                                    .iter()
                                    .map(|candidate| (candidate.first, candidate.second))
                                    .collect::<Vec<_>>()
                            })
                            .collect::<Vec<_>>();
                        let pair_plan = max6_shared_candidate_pair_plan(
                            selected_rows_by_unit.as_slice(),
                            local_pairs_by_unit.as_slice(),
                        )?;
                        (Some(batch_screen), Some(pair_plan), kernel_secs, prepare_secs)
                    } else {
                        (None, None, 0.0, 0.0)
                    };

                let msg = FusedScreenedBatch {
                    selections,
                    scans,
                    scan_unit_indices,
                    batch_source_rows_len: batch_source_rows.len(),
                    batch_bits,
                    row_words,
                    batch_screen,
                    pair_plan,
                    screen_kernel_seconds,
                    screen_batch_prepare_wall_seconds: screen_prepare_seconds,
                };
                if tx_grm.send(msg).is_err() {
                    break;
                }
            }
            drop(tx_grm);
            Ok(())
        });

        let dense_ctx_ref = grm_int_dense_ctx.as_ref();
        let projected_y_slice = projected_y.as_slice();
        let beam_params_ref = beam_params;
        let pair_writer_ref = &mut pair_writer;
        let provenance_writer_ref = &mut provenance_writer;
        let gene_output_spool_ref = &mut gene_output_spool;
        let observed_scan_timing_ref = &mut observed_scan_timing;
        let pair_universe_accumulator_ref = &mut pair_universe_accumulator;
        let skipped_messages_ref = &mut skipped_messages;
        let output_count_ref = &mut output_count;
        let output_row_index_ref = &mut output_row_index;
        let screen_candidate_count_ref = &mut screen_candidate_count;
        let final_screen_subset_audit_ref = &mut final_screen_subset_audit_pairs_checked;

        let grm_handle = scope.spawn(move || -> Result<(), String> {
            let compact_batch_grm_bits = |screened: &mut FusedScreenedBatch| -> usize {
                let Some(plan) = screened.pair_plan.as_mut() else {
                    screened.batch_bits.clear();
                    screened.batch_bits.shrink_to_fit();
                    screened.batch_source_rows_len = 0;
                    return 0;
                };
                if plan.global_pairs.is_empty() {
                    screened.batch_bits.clear();
                    screened.batch_bits.shrink_to_fit();
                    screened.batch_source_rows_len = 0;
                    return 0;
                }
                let row_words = screened.row_words;
                let mut remap = vec![usize::MAX; screened.batch_source_rows_len];
                let mut used_rows = Vec::with_capacity(plan.global_pairs.len().saturating_mul(2));
                for &(left, right) in plan.global_pairs.iter() {
                    if remap[left] == usize::MAX {
                        remap[left] = used_rows.len();
                        used_rows.push(left);
                    }
                    if remap[right] == usize::MAX {
                        remap[right] = used_rows.len();
                        used_rows.push(right);
                    }
                }
                let mut compact_bits = Vec::with_capacity(used_rows.len().saturating_mul(row_words));
                for &old_row in used_rows.iter() {
                    let start = old_row.saturating_mul(row_words);
                    compact_bits
                        .extend_from_slice(&screened.batch_bits[start..start + row_words]);
                }
                for pair in plan.global_pairs.iter_mut() {
                    pair.0 = remap[pair.0];
                    pair.1 = remap[pair.1];
                }
                screened.batch_bits = compact_bits;
                screened.batch_source_rows_len = used_rows.len();
                used_rows.len()
            };

            let mut finalize_batch = |screened: FusedScreenedBatch,
                                      precomputed_grm: Option<grm_max6::GrmIntScoreBatch>,
                                      precomputed_wall_secs: f64|
             -> Result<(), String> {
                let FusedScreenedBatch {
                    selections,
                    mut scans,
                    scan_unit_indices,
                    batch_source_rows_len,
                    batch_bits,
                    row_words,
                    batch_screen,
                    pair_plan,
                    screen_kernel_seconds,
                    screen_batch_prepare_wall_seconds,
                } = screened;

                if let (Some(batch_screen), Some(pair_plan)) = (batch_screen, pair_plan) {
                    let batch_timing = batch_screen.timing;
                    observed_scan_timing_ref.screen_batch_count = observed_scan_timing_ref
                        .screen_batch_count
                        .saturating_add(1);
                    observed_scan_timing_ref.screen_batch_prepare_wall_seconds +=
                        screen_batch_prepare_wall_seconds;
                    observed_scan_timing_ref.screen_membership_prepare_wall_seconds +=
                        batch_timing.prepare_wall_seconds;
                    observed_scan_timing_ref.screen_pair_scan_merge_wall_seconds +=
                        batch_timing.scan_merge_wall_seconds;
                    observed_scan_timing_ref.screen_heap_merge_task_seconds +=
                        batch_timing.merge_task_seconds;
                    observed_scan_timing_ref.screen_finalist_wall_seconds +=
                        batch_timing.finalize_wall_seconds;
                    observed_scan_timing_ref
                        .gpu_batch_timing
                        .accumulate(batch_timing.gpu_batch);
                    observed_scan_timing_ref.screen_parallel_batches = observed_scan_timing_ref
                        .screen_parallel_batches
                        .saturating_add(usize::from(batch_timing.parallel));
                    observed_scan_timing_ref.screen_serial_batches = observed_scan_timing_ref
                        .screen_serial_batches
                        .saturating_add(usize::from(!batch_timing.parallel));
                    observed_scan_timing_ref.screen_source_rows_sum = observed_scan_timing_ref
                        .screen_source_rows_sum
                        .saturating_add(batch_timing.source_rows);
                    observed_scan_timing_ref.screen_source_rows_max = observed_scan_timing_ref
                        .screen_source_rows_max
                        .max(batch_timing.source_rows);
                    observed_scan_timing_ref.screen_memberships_sum = observed_scan_timing_ref
                        .screen_memberships_sum
                        .saturating_add(batch_timing.memberships);
                    observed_scan_timing_ref
                        .screen_batch_profiles
                        .push(Max6BatchScanProfile {
                            scan_merge_wall_seconds: batch_timing.scan_merge_wall_seconds,
                            fold_task_count: batch_timing.fold_task_count,
                            fold_task_wall_sum_seconds: batch_timing.fold_task_wall_sum_seconds,
                            fold_task_wall_max_seconds: batch_timing.fold_task_wall_max_seconds,
                            fold_anchor_count_min: batch_timing.fold_anchor_count_min,
                            fold_anchor_count_max: batch_timing.fold_anchor_count_max,
                            fold_active_workers: batch_timing.fold_active_workers,
                            worker_task_wall_min_seconds: batch_timing.worker_task_wall_min_seconds,
                            worker_task_wall_median_seconds: batch_timing
                                .worker_task_wall_median_seconds,
                            worker_task_wall_max_seconds: batch_timing.worker_task_wall_max_seconds,
                            worker_finish_skew_seconds: batch_timing.worker_finish_skew_seconds,
                            post_last_fold_tail_seconds: batch_timing.post_last_fold_tail_seconds,
                            topk_merge_task_seconds: batch_timing.topk_merge_task_seconds,
                            topk_merge_max_task_seconds: batch_timing.topk_merge_max_task_seconds,
                            topk_merge_task_count: batch_timing.topk_merge_task_count,
                            topk_merge_critical_path_seconds: batch_timing
                                .topk_merge_critical_path_seconds,
                            scan_reduce_critical_path_seconds: batch_timing
                                .scan_reduce_critical_path_seconds,
                            pair_profile_sampled_anchors: batch_timing
                                .pair_scan_profile
                                .sampled_anchors,
                            pair_profile_sampled_pairs: batch_timing
                                .pair_scan_profile
                                .sampled_pairs,
                            pair_profile_sampled_scored_pairs: batch_timing
                                .pair_scan_profile
                                .sampled_scored_pairs,
                            pair_profile_sampled_score_offers: batch_timing
                                .pair_scan_profile
                                .sampled_score_offers,
                            pair_profile_cursor_merge_seconds: batch_timing
                                .pair_scan_profile
                                .cursor_merge_seconds,
                            pair_profile_min_cell_gate_seconds: batch_timing
                                .pair_scan_profile
                                .min_cell_gate_seconds,
                            pair_profile_sufficient_stats_seconds: batch_timing
                                .pair_scan_profile
                                .sufficient_stats_seconds,
                            pair_profile_topk_offer_seconds: batch_timing
                                .pair_scan_profile
                                .topk_offer_seconds,
                        });
                    if batch_screen.used_direct_fallback {
                        observed_scan_timing_ref.screen_batch_direct_fallbacks =
                            observed_scan_timing_ref
                                .screen_batch_direct_fallbacks
                                .saturating_add(1);
                    } else {
                        observed_scan_timing_ref.screen_batch_pairs_scored_unique =
                            observed_scan_timing_ref
                                .screen_batch_pairs_scored_unique
                                .saturating_add(batch_screen.pairs_scored_unique);
                        observed_scan_timing_ref.screen_batch_score_offers =
                            observed_scan_timing_ref
                                .screen_batch_score_offers
                                .saturating_add(batch_screen.score_offers);
                    }
                    observed_scan_timing_ref.grm_int_batch_unique_pairs_sum =
                        observed_scan_timing_ref
                            .grm_int_batch_unique_pairs_sum
                            .saturating_add(pair_plan.global_pairs.len());

                    let grm_int_started = precomputed_grm.is_none().then(Instant::now);
                    let shared_grm_int_by_unit = if pair_plan.global_pairs.is_empty() {
                        vec![None; scan_unit_indices.len()]
                    } else {
                        let batch = if let Some(precomputed) = precomputed_grm {
                            precomputed
                        } else if p_c.is_some() {
                            grm_max6::grm_int_interaction_scores_packed_with_context(
                                batch_bits.as_slice(),
                                row_words,
                                n_samples,
                                batch_source_rows_len,
                                pair_plan.global_pairs.as_slice(),
                                p_c,
                                no_grm_projector,
                                projected_y_slice,
                                score_scale,
                                dense_ctx_ref,
                                stage_pool_ref,
                            )?
                        } else {
                            let score_chunk = |candidate_pairs: &[(usize, usize)]| {
                                grm_max6::grm_int_interaction_scores_packed(
                                    batch_bits.as_slice(),
                                    row_words,
                                    n_samples,
                                    batch_source_rows_len,
                                    candidate_pairs,
                                    p_c,
                                    no_grm_projector,
                                    projected_y_slice,
                                    score_scale,
                                )
                            };
                            let scored_chunks = if let Some(pool) = stage_pool_ref {
                                pool.install(|| {
                                    pair_plan
                                        .global_pairs
                                        .par_chunks(shared_grm_int_score_pairs.max(1))
                                        .map(score_chunk)
                                        .collect::<Result<Vec<_>, String>>()
                                })?
                            } else {
                                pair_plan
                                    .global_pairs
                                    .chunks(shared_grm_int_score_pairs.max(1))
                                    .map(score_chunk)
                                    .collect::<Result<Vec<_>, String>>()?
                            };
                            let mut merged = grm_max6::GrmIntScoreBatch {
                                chisq: Vec::with_capacity(pair_plan.global_pairs.len()),
                                invalid: Vec::with_capacity(pair_plan.global_pairs.len()),
                                diagnostics: grm_max6::GrmIntScoreDiagnostics::default(),
                            };
                            for chunk in scored_chunks {
                                if chunk.chisq.len() != chunk.invalid.len() {
                                    return Err(
                                        "fused Max6 shared scores/statuses have different lengths"
                                            .to_string(),
                                    );
                                }
                                merged.chisq.extend(chunk.chisq);
                                merged.invalid.extend(chunk.invalid);
                                merged.diagnostics.batches = merged
                                    .diagnostics
                                    .batches
                                    .saturating_add(chunk.diagnostics.batches);
                                merged.diagnostics.max_workspace_bytes = merged
                                    .diagnostics
                                    .max_workspace_bytes
                                    .max(chunk.diagnostics.max_workspace_bytes);
                                merged.diagnostics.elapsed_seconds +=
                                    chunk.diagnostics.elapsed_seconds;
                            }
                            merged
                        };
                        if batch.chisq.len() != pair_plan.global_pairs.len()
                            || batch.invalid.len() != pair_plan.global_pairs.len()
                        {
                            return Err(format!(
                                "fused Max6 scorer returned {} scores / {} statuses for {} unique pairs",
                                batch.chisq.len(),
                                batch.invalid.len(),
                                pair_plan.global_pairs.len()
                            ));
                        }
                        let unique_chisq = batch.chisq;
                        let unique_invalid = batch.invalid;
                        let shared_diagnostics = batch.diagnostics;
                        let diagnostic_recipient =
                            max6_shared_grm_int_diagnostic_recipient(&pair_plan.unit_pair_indices);
                        pair_plan
                            .unit_pair_indices
                            .iter()
                            .enumerate()
                            .map(|(unit_index, pair_indices)| {
                                let mut chisq = Vec::with_capacity(pair_indices.len());
                                let mut invalid = Vec::with_capacity(pair_indices.len());
                                let mut diagnostics = grm_max6::GrmIntScoreDiagnostics::default();
                                for &pair_index in pair_indices {
                                    chisq.push(*unique_chisq.get(pair_index).ok_or_else(|| {
                                        format!(
                                            "fused Max6 pair score index {pair_index} is out of range"
                                        )
                                    })?);
                                    let status = *unique_invalid.get(pair_index).ok_or_else(|| {
                                        format!(
                                            "fused Max6 pair status index {pair_index} is out of range"
                                        )
                                    })?;
                                    invalid.push(status);
                                    match status {
                                        Some(
                                            grm_max6::GrmIntInvalidScore::SingularEndpointDesign,
                                        ) => {
                                            diagnostics.singular_endpoint_design = diagnostics
                                                .singular_endpoint_design
                                                .saturating_add(1);
                                        }
                                        Some(
                                            grm_max6::GrmIntInvalidScore::NegligibleInteractionInformation,
                                        ) => {
                                            diagnostics
                                                .negligible_residual_interaction_information =
                                                diagnostics
                                                    .negligible_residual_interaction_information
                                                    .saturating_add(1);
                                        }
                                        Some(grm_max6::GrmIntInvalidScore::Nonfinite) => {
                                            diagnostics.nonfinite =
                                                diagnostics.nonfinite.saturating_add(1);
                                        }
                                        None => {}
                                    }
                                }
                                if diagnostic_recipient == Some(unit_index) {
                                    diagnostics.batches = shared_diagnostics.batches;
                                    diagnostics.max_workspace_bytes =
                                        shared_diagnostics.max_workspace_bytes;
                                    diagnostics.elapsed_seconds =
                                        shared_diagnostics.elapsed_seconds;
                                }
                                Ok(Some(grm_max6::GrmIntScoreBatch {
                                    chisq,
                                    invalid,
                                    diagnostics,
                                }))
                            })
                            .collect::<Result<Vec<_>, String>>()?
                    };
                    if let Some(started) = grm_int_started {
                        observed_scan_timing_ref.grm_int_batch_wall_seconds +=
                            started.elapsed().as_secs_f64();
                    } else {
                        observed_scan_timing_ref.grm_int_batch_wall_seconds +=
                            precomputed_wall_secs;
                    }

                    let result_drain_started = Instant::now();
                    let per_unit_kernel_seconds =
                        screen_kernel_seconds / scan_unit_indices.len().max(1) as f64;
                    let run_unit_scan = |(batch_index, &selection_index): (usize, &usize)| {
                        let selection = &selections[selection_index];
                        let precomputed = Max6PrecomputedScreen {
                            screen: batch_screen.units[batch_index].clone(),
                            kernel_seconds: per_unit_kernel_seconds,
                            shared_grm_int: shared_grm_int_by_unit[batch_index].clone(),
                        };
                        let mut unit_beam_params = beam_params_ref.clone();
                        unit_beam_params.allow_parallel = false;
                        let unit_result = scan_max6_grmmax6_unit(
                            &selection.unit,
                            selection.metadata.original_unit_index,
                            unit_kind,
                            response,
                            engine,
                            importance,
                            perm_cfg,
                            ml_top_k,
                            ml_top_frac,
                            tree_cfg,
                            &selection.bits,
                            train_idx_local,
                            test_idx_local,
                            train_residualized_y,
                            shared_y_lookup_ref,
                            None,
                            p_c,
                            no_grm_projector,
                            projected_y_slice,
                            y,
                            score_scale,
                            scaled_total_quadratic,
                            &unit_beam_params,
                            final_top_k,
                            min_cell,
                            true,
                            false,
                            true,
                            Some(&selection.prepared_local),
                            None,
                            false,
                            false,
                            None,
                            false,
                            Some(precomputed),
                            None,
                        )?;
                        Ok::<(usize, Max6GrmMax6UnitScan), String>((selection_index, unit_result))
                    };
                    let unit_scans = if let (Some(pool), true) =
                        (stage_pool_ref, scan_unit_indices.len() >= 4)
                    {
                        pool.install(|| {
                            scan_unit_indices
                                .par_iter()
                                .enumerate()
                                .map(run_unit_scan)
                                .collect::<Result<Vec<_>, String>>()
                        })?
                    } else {
                        scan_unit_indices
                            .iter()
                            .enumerate()
                            .map(run_unit_scan)
                            .collect::<Result<Vec<_>, String>>()?
                    };
                    for (selection_index, unit_result) in unit_scans {
                        scans[selection_index] = Some(unit_result);
                    }
                    observed_scan_timing_ref.scan_result_drain_wall_seconds +=
                        result_drain_started.elapsed().as_secs_f64();
                }

                let scans = scans
                    .into_iter()
                    .map(|scan| {
                        scan.ok_or_else(|| "fused Max6 batch lost a scan result".to_string())
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                if scans.len() != selections.len() {
                    return Err("fused Max6 window batch result count mismatch".to_string());
                }
                let format_drain_started = Instant::now();
                let write_pairs = pair_writer_ref.is_some();
                let write_prov = provenance_writer_ref.is_some() && !interval_unit_mode;
                let mut prov_starts = Vec::<usize>::with_capacity(selections.len());
                let mut total_output_rows = 0usize;
                for (selection, unit_result) in selections.iter().zip(scans.iter()) {
                    let chrom = selection
                        .metadata
                        .spans
                        .first()
                        .map(|span| span.chrom.as_str())
                        .ok_or_else(|| {
                            format!(
                                "fused Max6 window '{}' has no chromosome span",
                                selection.unit.label
                            )
                        })?;
                    let pair_universe_chrom = if unit_kind == "geneset" {
                        "__max6_geneset_global__"
                    } else {
                        chrom
                    };
                    pair_universe_accumulator_ref
                        .push_window(pair_universe_chrom, &selection.prepared_source)?;
                    observed_scan_timing_ref.accumulate_unit(unit_result.timing);
                    *screen_candidate_count_ref = screen_candidate_count_ref
                        .saturating_add(unit_result.screen_pairs_passed);
                    *final_screen_subset_audit_ref = final_screen_subset_audit_ref
                        .saturating_add(unit_result.final_screen_subset_audit_pairs_checked);
                    if let Some(ref message) = unit_result.skipped_message {
                        skipped_messages_ref.push(message.clone());
                    }
                    let unit_rows = unit_result.outputs.len();
                    total_output_rows = total_output_rows.saturating_add(unit_rows);
                    *output_count_ref = output_count_ref.saturating_add(unit_rows);
                    prov_starts.push(*output_row_index_ref);
                    if write_prov {
                        *output_row_index_ref = output_row_index_ref.saturating_add(unit_rows);
                    }
                }

                let format_unit = |idx: usize| -> Result<(String, String), String> {
                    let selection = &selections[idx];
                    let unit_result = &scans[idx];
                    let unit_rows = unit_result.outputs.len();
                    let mut unit_pair = if write_pairs && unit_rows > 0 {
                        String::with_capacity(unit_rows.saturating_mul(140))
                    } else {
                        String::new()
                    };
                    let mut unit_prov = if write_prov && unit_rows > 0 {
                        String::with_capacity(unit_rows.saturating_mul(32))
                    } else {
                        String::new()
                    };
                    let mut prov_row = prov_starts[idx];
                    use std::fmt::Write as _;
                    for record in unit_result.outputs.iter() {
                        if write_pairs {
                            let first_site = selection
                                .bits
                                .sites
                                .get(record.first_global_row)
                                .ok_or_else(|| {
                                    format!(
                                        "fused Max6 first site index out of range: {}",
                                        record.first_global_row
                                    )
                                })?;
                            let second_site = selection
                                .bits
                                .sites
                                .get(record.second_global_row)
                                .ok_or_else(|| {
                                    format!(
                                        "fused Max6 second site index out of range: {}",
                                        record.second_global_row
                                    )
                                })?;
                            let four_cell_counts = match record.four_cell_counts {
                                Some(counts) => counts,
                                None => max6_pair_four_cell_counts(
                                    &selection.bits,
                                    record.first_global_row,
                                    record.second_global_row,
                                    train_idx_local,
                                )?,
                            };
                            let min_count = four_cell_counts.iter().min().copied().unwrap_or(0);
                            if garfield_snp_name_missing(first_site.snp()) {
                                write!(
                                    &mut unit_pair,
                                    "{}_{}",
                                    first_site.chrom(),
                                    first_site.pos
                                )
                                .map_err(|error| error.to_string())?;
                            } else {
                                unit_pair.push_str(first_site.snp().trim());
                            }
                            unit_pair.push('\t');
                            if garfield_snp_name_missing(second_site.snp()) {
                                write!(
                                    &mut unit_pair,
                                    "{}_{}",
                                    second_site.chrom(),
                                    second_site.pos
                                )
                                .map_err(|error| error.to_string())?;
                            } else {
                                unit_pair.push_str(second_site.snp().trim());
                            }
                            write!(
                                &mut unit_pair,
                                "\t{}\t{}\t{}\t{}\t{}\t",
                                first_site.chrom(),
                                first_site.pos,
                                second_site.chrom(),
                                second_site.pos,
                                record.candidate_rank,
                            )
                            .map_err(|error| error.to_string())?;
                            write_max6_score_value(&mut unit_pair, record.max6);
                            unit_pair.push('\t');
                            write_max6_channel_and_four_cell(
                                &mut unit_pair,
                                record.best_channel,
                                four_cell_counts,
                                first_site,
                                second_site,
                            );
                            write!(&mut unit_pair, "\t{}\t", min_count)
                                .map_err(|error| error.to_string())?;
                            write_max6_score_value(&mut unit_pair, record.dosage);
                            unit_pair.push('\t');
                            write_max6_pvalue(
                                &mut unit_pair,
                                max6_chi2_reference_pvalue(record.dosage),
                            );
                            unit_pair.push('\n');
                        }
                        if write_prov {
                            prov_row = prov_row.saturating_add(1);
                            writeln!(
                                &mut unit_prov,
                                "{}\t{}\t{}",
                                prov_row, record.unit_index, selection.unit.label
                            )
                            .map_err(|error| error.to_string())?;
                        }
                    }
                    Ok((unit_pair, unit_prov))
                };

                let formatted_units: Vec<(String, String)> = if write_pairs || write_prov {
                    if let (Some(pool), true) =
                        (stage_pool_ref, selections.len() >= 4 && total_output_rows >= 64)
                    {
                        pool.install(|| {
                            (0..selections.len())
                                .into_par_iter()
                                .map(format_unit)
                                .collect::<Result<Vec<_>, String>>()
                        })?
                    } else {
                        (0..selections.len())
                            .map(format_unit)
                            .collect::<Result<Vec<_>, String>>()?
                    }
                } else {
                    Vec::new()
                };

                if interval_unit_mode {
                    if let Some(spool) = gene_output_spool_ref.as_mut() {
                        for (idx, selection) in selections.iter().enumerate() {
                            let unit_text = formatted_units
                                .get(idx)
                                .map(|(p, _)| p.as_str())
                                .unwrap_or("");
                            spool.append(
                                selection.metadata.original_unit_index,
                                selection.unit.label.as_str(),
                                unit_text,
                                scans[idx].outputs.len(),
                            )?;
                        }
                    }
                } else {
                    if let Some(writer) = pair_writer_ref.as_ref() {
                        let total_pair_bytes: usize =
                            formatted_units.iter().map(|(p, _)| p.len()).sum();
                        let mut pair_text = String::with_capacity(total_pair_bytes);
                        for (p, _) in formatted_units.iter() {
                            pair_text.push_str(p);
                        }
                        writer.send_text(&mut pair_text)?;
                    }
                    if let Some(writer) = provenance_writer_ref.as_ref() {
                        let total_prov_bytes: usize =
                            formatted_units.iter().map(|(_, pv)| pv.len()).sum();
                        let mut provenance_text = String::with_capacity(total_prov_bytes);
                        for (_, pv) in formatted_units.iter() {
                            provenance_text.push_str(pv);
                        }
                        writer.send_text(&mut provenance_text)?;
                    }
                }
                observed_scan_timing_ref.scan_result_drain_wall_seconds +=
                    format_drain_started.elapsed().as_secs_f64();
                Ok(())
            };

            let flush_pending = |pending: &mut Vec<FusedScreenedBatch>,
                                 finalize_batch: &mut dyn FnMut(
                FusedScreenedBatch,
                Option<grm_max6::GrmIntScoreBatch>,
                f64,
            ) -> Result<(), String>|
             -> Result<(), String> {
                if pending.is_empty() {
                    return Ok(());
                }
                if pending.len() == 1 {
                    let single = pending.pop().expect("pending has one batch");
                    return finalize_batch(single, None, 0.0);
                }
                let mut merged_row_words = 0usize;
                let mut total_rows = 0usize;
                let mut total_pairs = 0usize;
                for batch in pending.iter() {
                    if let Some(plan) = batch.pair_plan.as_ref() {
                        if !plan.global_pairs.is_empty() {
                            if merged_row_words == 0 {
                                merged_row_words = batch.row_words;
                            } else if merged_row_words != batch.row_words {
                                return Err(
                                    "fused Max6 coalesced batches have inconsistent row widths"
                                        .to_string(),
                                );
                            }
                            total_rows = total_rows.saturating_add(batch.batch_source_rows_len);
                            total_pairs = total_pairs.saturating_add(plan.global_pairs.len());
                        }
                    }
                }
                if total_pairs == 0 {
                    for batch in pending.drain(..) {
                        finalize_batch(batch, None, 0.0)?;
                    }
                    return Ok(());
                }
                let mut merged_bits =
                    Vec::with_capacity(total_rows.saturating_mul(merged_row_words));
                let mut merged_pairs = Vec::with_capacity(total_pairs);
                let mut pair_ranges = Vec::with_capacity(pending.len());
                let mut row_offset = 0usize;
                for batch in pending.iter() {
                    let start_pair = merged_pairs.len();
                    if let Some(plan) = batch.pair_plan.as_ref() {
                        if !plan.global_pairs.is_empty() {
                            merged_bits.extend_from_slice(batch.batch_bits.as_slice());
                            for &(left, right) in plan.global_pairs.iter() {
                                merged_pairs.push((left + row_offset, right + row_offset));
                            }
                            row_offset = row_offset.saturating_add(batch.batch_source_rows_len);
                        }
                    }
                    pair_ranges.push((start_pair, merged_pairs.len()));
                }
                let grm_int_started = Instant::now();
                let merged_scores = grm_max6::grm_int_interaction_scores_packed_with_context(
                    merged_bits.as_slice(),
                    merged_row_words,
                    n_samples,
                    row_offset,
                    merged_pairs.as_slice(),
                    p_c,
                    no_grm_projector,
                    projected_y_slice,
                    score_scale,
                    dense_ctx_ref,
                    stage_pool_ref,
                )?;
                let merged_wall_secs = grm_int_started.elapsed().as_secs_f64();
                if merged_scores.chisq.len() != merged_pairs.len()
                    || merged_scores.invalid.len() != merged_pairs.len()
                {
                    return Err(format!(
                        "fused Max6 coalesced scorer returned {} scores / {} statuses for {} pairs",
                        merged_scores.chisq.len(),
                        merged_scores.invalid.len(),
                        merged_pairs.len()
                    ));
                }
                let mut diagnostics_attached = false;
                for (batch, (p_start, p_end)) in pending.drain(..).zip(pair_ranges) {
                    if p_start == p_end {
                        finalize_batch(batch, None, 0.0)?;
                    } else {
                        let (diagnostics, wall_secs) = if !diagnostics_attached {
                            diagnostics_attached = true;
                            (merged_scores.diagnostics, merged_wall_secs)
                        } else {
                            (grm_max6::GrmIntScoreDiagnostics::default(), 0.0)
                        };
                        let sliced = grm_max6::GrmIntScoreBatch {
                            chisq: merged_scores.chisq[p_start..p_end].to_vec(),
                            invalid: merged_scores.invalid[p_start..p_end].to_vec(),
                            diagnostics,
                        };
                        finalize_batch(batch, Some(sliced), wall_secs)?;
                    }
                }
                Ok(())
            };

            const GRM_INT_COALESCE_TARGET_BYTES: usize = 48 * 1024 * 1024;
            const MAX_COALESCED_BATCHES: usize = 16;
            let bytes_per_endpoint = n_samples
                .saturating_mul(2)
                .saturating_mul(std::mem::size_of::<f64>())
                .max(1);
            let target_endpoints =
                (GRM_INT_COALESCE_TARGET_BYTES / bytes_per_endpoint).clamp(256, 1024);
            let mut pending = Vec::<FusedScreenedBatch>::with_capacity(MAX_COALESCED_BATCHES);
            let mut pending_endpoints = 0usize;

            while let Ok(mut screened) = rx_grm.recv() {
                if p_c.is_some() {
                    let raw_pairs = screened
                        .pair_plan
                        .as_ref()
                        .map_or(0, |plan| plan.global_pairs.len());
                    if pending.is_empty() && raw_pairs >= target_endpoints {
                        finalize_batch(screened, None, 0.0)?;
                    } else {
                        let ep_count = compact_batch_grm_bits(&mut screened);
                        pending.push(screened);
                        pending_endpoints = pending_endpoints.saturating_add(ep_count);
                        if pending_endpoints >= target_endpoints
                            || pending.len() >= MAX_COALESCED_BATCHES
                        {
                            flush_pending(&mut pending, &mut finalize_batch)?;
                            pending_endpoints = 0;
                        }
                    }
                } else {
                    finalize_batch(screened, None, 0.0)?;
                }
            }
            flush_pending(&mut pending, &mut finalize_batch)?;
            Ok(())
        });

        let mut on_batch = |selections: Vec<Max6StreamWindowSelection>,
                            _pool: Option<&rayon::ThreadPool>|
         -> Result<(), String> {
            if selections.is_empty() {
                return Ok(());
            }
            tx_screen
                .send(selections)
                .map_err(|_| "fused Max6 async screen worker stopped early".to_string())
        };

        let stream_res = if interval_unit_mode {
            prepare_max6_interval_streamed_ld_with_callback(
                unit_kind,
                prefix,
                sample_ids,
                sample_indices,
                gene_groups.expect("gene groups were validated"),
                gene_group_names.expect("gene labels were validated"),
                scan_bimranges,
                maf_threshold,
                max_missing_rate,
                het_threshold,
                snps_only,
                threads,
                logic_mem_budget_bytes,
                ld_tag_r2,
                None,
                Some(&mut on_batch),
                on_stream_progress,
            )
        } else {
            prepare_max6_window_streamed_ld_with_callback(
                prefix,
                sample_ids,
                sample_indices,
                extension,
                step,
                scan_bimranges,
                maf_threshold,
                max_missing_rate,
                het_threshold,
                snps_only,
                threads,
                logic_mem_budget_bytes,
                ld_tag_r2,
                None,
                !write_provenance,
                Some(&mut on_batch),
                on_stream_progress,
            )
        };
        drop(tx_screen);

        let screen_res = screen_handle
            .join()
            .map_err(|_| "fused Max6 async screen worker panicked".to_string())?;
        let grm_res = grm_handle
            .join()
            .map_err(|_| "fused Max6 async GRM-INT worker panicked".to_string())?;
        grm_res?;
        screen_res?;
        stream_res
    })?;
    if let Some(spool) = gene_output_spool.take() {
        spool.replay(pair_writer.as_ref(), provenance_writer.as_ref())?;
    }
    if let Some(writer) = pair_writer {
        writer.finish()?;
    }
    if let Some(writer) = provenance_writer {
        writer.finish()?;
    }

    let (pair_universe_size, active_tag_count, pair_occurrence_count) =
        pair_universe_accumulator.finish()?;
    if pair_occurrence_count != stream.window_pair_count {
        return Err(format!(
            "fused Max6 streamed pair occurrence count mismatch: chromosome accumulator={pair_occurrence_count}, scan={}",
            stream.window_pair_count
        ));
    }
    let (bonferroni_q_cut, bonferroni_p_cut) = max6_bonferroni_cutoff(pair_universe_size)?;
    if let (Some(tmp_path), Some(final_path)) = (pair_tmp_path.as_ref(), pair_path.as_ref()) {
        fs::rename(tmp_path, final_path).map_err(|error| {
            format!(
                "publish fused Max6 pair output '{}' from '{}': {error}",
                final_path,
                tmp_path.display()
            )
        })?;
    }
    if let (Some(tmp_path), Some(final_path)) =
        (provenance_tmp_path.as_ref(), provenance_path.as_ref())
    {
        fs::rename(tmp_path, final_path).map_err(|error| {
            format!(
                "publish fused Max6 provenance output '{}' from '{}': {error}",
                final_path,
                tmp_path.display()
            )
        })?;
    }
    let scan_wall_seconds = scan_started.elapsed().as_secs_f64();
    let total_wall_seconds = total_wall_t0.elapsed().as_secs_f64();
    let mut result = GarfieldLogicPipelineResult::default();
    result.n_samples = n_samples;
    result.logic_bits_backend = "streamed".to_string();
    result.logic_bits_bytes = stream.max_task_batch_bytes;
    result.units_total = stream.distinct_window_count;
    result.units_scanned = stream.selected_window_count;
    result.timing_total_wall_s = total_wall_seconds;
    observed_scan_timing.upstream_timing = stream.upstream_timing;
    maybe_print_max6_gpu_batch_profile(&observed_scan_timing);
    result.timing_scan_wall_s = scan_wall_seconds;
    result.max6_observed_scan_timing = observed_scan_timing;
    result.skipped_messages = skipped_messages;
    result.train_fit = train_fit;
    result.max6_pairs_tsv = pair_path;
    result.max6_pairs_provenance_tsv = provenance_path;
    result.max6_pair_universe_size = pair_universe_size;
    result.max6_bonferroni_q_cut = Some(bonferroni_q_cut);
    result.max6_bonferroni_p_cut = Some(bonferroni_p_cut);
    result.max6_screen_pair_universe_size = pair_universe_size;
    result.max6_screen_window_pair_occurrences = stream.window_pair_count;
    result.max6_screen_candidate_count = screen_candidate_count;
    result.max6_final_screen_subset_audit_passed = Some(true);
    result.max6_final_screen_subset_audit_pairs_checked = final_screen_subset_audit_pairs_checked;
    result.max6_score_scale = Some(score_scale);
    result.max6_pair_count = output_count;
    garfield_stage_progress_notify(
        progress_callback,
        progress_stage,
        stream.source_marker_count,
        stream.source_marker_count.max(1),
        Some(&format!(
            "{} {}; {} LD tags; {} pair results",
            stream.selected_window_count,
            match unit_kind {
                "gene" => "genes",
                "geneset" => "gene sets",
                _ => "windows",
            },
            active_tag_count,
            output_count
        )),
    )
    .map_err(|error| error.to_string())?;
    let _ = seed;
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_max6_window_stream(
    prefix: &str,
    sample_ids: &[String],
    sample_indices: &[usize],
    extension: usize,
    step: Option<usize>,
    scan_bimranges: &[GarfieldScanBimRange],
    maf_threshold: f32,
    max_missing_rate: f32,
    het_threshold: f32,
    snps_only: bool,
    threads: usize,
    mem_tracker: Option<&GarfieldStageMemoryTracker>,
) -> Result<Max6WindowStreamPrep, String> {
    if !(0.0..=0.5).contains(&maf_threshold) {
        return Err("maf_threshold must be within [0, 0.5]".to_string());
    }
    if !(0.0..=1.0).contains(&max_missing_rate) {
        return Err("max_missing_rate must be within [0, 1.0]".to_string());
    }
    if !(0.0..=1.0).contains(&het_threshold) {
        return Err("het_threshold must be within [0, 1.0]".to_string());
    }
    if sample_ids.is_empty() || sample_ids.len() != sample_indices.len() {
        return Err(format!(
            "Max6 window stream requires matching nonempty sample IDs/indices; got {}/{}",
            sample_ids.len(),
            sample_indices.len()
        ));
    }

    let source = Max6WindowRangeSource::new(
        prefix,
        scan_bimranges,
        extension,
        false,
        Arc::new(Mutex::new(HashSet::new())),
        Arc::new(Mutex::new(HashSet::new())),
    )?;
    let source_marker_count = source.n_source_rows();
    let n_samples_total = source.n_samples();
    if sample_indices.iter().any(|&index| index >= n_samples_total) {
        return Err("selected sample index out of range for Max6 window stream".to_string());
    }
    let n_samples = sample_indices.len();
    let row_words = words_for_samples(n_samples);
    let bytes_per_variant = source.bytes_per_snp();
    let selected_rows_seen = source.selected_rows_seen();
    let qc_plan = Max6QcSamplePlan::new(sample_indices, n_samples_total);
    let prep_threads = effective_threads_local(threads).max(1);
    let pool = if prep_threads > 1 {
        crate::stats_common::get_cached_pool(prep_threads).map_err(|error| error.to_string())?
    } else {
        None
    };

    let mut global_site_keep = vec![false; source_marker_count];
    let mut window_sites = Vec::<Max6WindowPositionSite>::new();
    let mut qc_to_packed = Vec::<usize>::new();
    let mut packed_source_rows = Vec::<usize>::new();
    let mut row_flip_keep = Vec::<bool>::new();
    let mut chrom_pool = HashMap::<String, Arc<str>>::new();
    let mut fail_missing = 0usize;
    let mut fail_het = 0usize;
    let mut fail_no_non_missing = 0usize;
    let mut fail_maf = 0usize;
    let mut fail_non_simple_snp = 0usize;
    let mut het_sites = 0usize;
    let mut raw_missing_sites = 0usize;

    let extension_bp = (extension.max(1) as i64).saturating_mul(2);
    let in_pack_scope = |site: &SiteInfo| {
        scan_bimranges.is_empty()
            || scan_bimranges.iter().any(|range| {
                if !same_normalized_chrom(site.chrom.as_str(), range.chrom.as_str()) {
                    return false;
                }
                let start = i64::from(range.bp_start)
                    .saturating_sub(extension_bp)
                    .max(0);
                let end = i64::from(range.bp_end)
                    .saturating_add(extension_bp)
                    .min(i64::from(i32::MAX));
                (i64::from(site.pos) >= start) && (i64::from(site.pos) <= end)
            })
    };

    let max_writer_block_rows = 8192usize;
    let mut bits_writer = Max6StreamingLogicBitsAccumulator::new(row_words, max_writer_block_rows)?;
    let (mut metadata_source, mut genotype_source) = source.into_sources();
    crate::pipeline::run_three_stage(
        2,
        || Max6WindowStreamChunk::new(MAX6_WINDOW_STREAM_CHUNK_ROWS, bytes_per_variant, row_words),
        || metadata_source.next_run(),
        |run, chunk| genotype_source.fill_chunk(run, chunk),
        |chunk| {
            if let Some(error) = chunk.error.take() {
                return Err(error);
            }
            let rows = chunk.sites.len();
            if rows == 0 {
                return Ok(());
            }
            let required_words = rows
                .checked_mul(row_words)
                .ok_or_else(|| "Max6 window logic chunk size overflow".to_string())?;
            if chunk.logic_bits.len() < required_words {
                chunk.logic_bits.resize(required_words, 0);
            }
            if chunk.qc.len() < rows {
                chunk.qc.resize(rows, Max6FusedRowQc::default());
            }
            let qc_batch = &mut chunk.qc[..rows];
            let row_bits = &mut chunk.logic_bits[..required_words];
            let sites = &chunk.sites;
            let packed_genotypes = &chunk.packed_genotypes;
            let mut process_rows = || {
                row_bits
                    .par_chunks_mut(row_words)
                    .zip(qc_batch.par_iter_mut())
                    .enumerate()
                    .for_each(|(offset, (dst_words, qc_dst))| {
                        let site = &sites[offset];
                        let row_start = offset * bytes_per_variant;
                        let row = &packed_genotypes[row_start..row_start + bytes_per_variant];
                        let simple_snp_alleles = !snps_only
                            || (is_simple_snp_allele(&site.ref_allele)
                                && is_simple_snp_allele(&site.alt_allele));
                        let pack_logic = in_pack_scope(site);
                        *qc_dst = scan_max6_row_qc_and_pack_logic_fast(
                            row,
                            &qc_plan,
                            maf_threshold,
                            max_missing_rate,
                            het_threshold,
                            simple_snp_alleles,
                            pack_logic,
                            dst_words,
                        );
                    });
            };
            if let Some(pool) = pool.as_ref() {
                pool.install(process_rows);
            } else {
                process_rows();
            }
            check_ctrlc()?;

            let mut packed_rows_in_chunk = 0usize;
            for offset in 0..rows {
                let qc = chunk.qc[offset];
                let source_row = chunk.source_rows[offset];
                if qc.keep {
                    global_site_keep[source_row] = true;
                    let site = &chunk.sites[offset];
                    let chrom_key = normalize_chrom(site.chrom.as_str());
                    let chrom = chrom_pool
                        .entry(chrom_key.clone())
                        .or_insert_with(|| Arc::<str>::from(chrom_key.as_str()))
                        .clone();
                    window_sites.push(Max6WindowPositionSite {
                        chrom,
                        pos: site.pos,
                    });
                    if in_pack_scope(site) {
                        let src_start = offset * row_words;
                        let dst_start = packed_rows_in_chunk * row_words;
                        if src_start != dst_start {
                            chunk
                                .logic_bits
                                .copy_within(src_start..src_start + row_words, dst_start);
                        }
                        qc_to_packed.push(packed_source_rows.len());
                        packed_source_rows.push(source_row);
                        row_flip_keep.push(qc.row_flip);
                        packed_rows_in_chunk += 1;
                    } else {
                        qc_to_packed.push(usize::MAX);
                    }
                } else {
                    match qc.reason {
                        MAX6_FUSED_QC_FAIL_MISSING => fail_missing += 1,
                        MAX6_FUSED_QC_FAIL_HET => fail_het += 1,
                        MAX6_FUSED_QC_FAIL_NO_HOMOZYGOUS => fail_no_non_missing += 1,
                        MAX6_FUSED_QC_FAIL_MAF => fail_maf += 1,
                        MAX6_FUSED_QC_FAIL_NON_SIMPLE_SNP => fail_non_simple_snp += 1,
                        _ => {}
                    }
                }
                if qc.has_het {
                    het_sites += 1;
                }
                if qc.has_raw_missing {
                    raw_missing_sites += 1;
                }
            }
            chunk.logic_bits.truncate(packed_rows_in_chunk * row_words);
            bits_writer.append_rows(chunk.logic_bits.as_slice())?;
            if let Some(tracker) = mem_tracker {
                tracker.sample_now();
            }
            Ok(())
        },
    )?;

    if window_sites.is_empty() {
        if !scan_bimranges.is_empty() && !selected_rows_seen.load(Ordering::Relaxed) {
            return Err("--bimrange matched no BIM/PVAR chromosomes".to_string());
        }
        return Err(format_zero_sites_pure_line_error(
            n_samples,
            n_samples_total,
            source_marker_count,
            maf_threshold,
            max_missing_rate,
            het_threshold,
            snps_only,
            fail_missing,
            fail_het,
            fail_no_non_missing,
            fail_maf,
            fail_non_simple_snp,
            het_sites,
            raw_missing_sites,
        ));
    }
    if packed_source_rows.is_empty() {
        return Err("--bimrange matched no QC-passing markers in the selected window span".into());
    }

    let (units, source_unit_indices) = if scan_bimranges.is_empty() {
        let units = build_logic_units(
            window_sites.as_slice(),
            "window",
            None,
            None,
            extension,
            step,
        )?;
        let source_indices = (0..units.len()).collect();
        (units, source_indices)
    } else {
        let step_eff = step.unwrap_or((extension.max(1) / 2).max(1)).max(1);
        let (mut units, source_indices) = build_window_units_overlapping_bimranges(
            window_sites.as_slice(),
            extension,
            step_eff,
            scan_bimranges,
        )?;
        for unit in units.iter_mut() {
            for row in unit.indices.iter_mut() {
                let Some(&packed_row) = qc_to_packed.get(*row) else {
                    return Err(format!(
                        "selected window row {} is outside the range QC map",
                        *row
                    ));
                };
                if packed_row == usize::MAX {
                    return Err(format!(
                        "selected window row {} was not packed inside the range span",
                        *row
                    ));
                }
                *row = packed_row;
            }
        }
        (units, source_indices)
    };
    if units.is_empty() {
        return Err(if scan_bimranges.is_empty() {
            "no scan units were built from the globally QC-passing markers".to_string()
        } else {
            "--bimrange matched no Max6 scan units".to_string()
        });
    }

    let (bits_flat, bits_mmap, bits_mmap_words, bits_mmap_owner) = bits_writer.finish()?;
    let empty_text: Arc<str> = Arc::from("");
    let logic_sites = window_sites
        .iter()
        .zip(qc_to_packed.iter())
        .filter_map(|(site, &packed_row)| {
            (packed_row != usize::MAX).then(|| {
                GarfieldLogicSite::owned(
                    site.chrom.clone(),
                    site.pos,
                    empty_text.clone(),
                    empty_text.clone(),
                    empty_text.clone(),
                    GarfieldLogicSiteMode::Bin,
                )
            })
        })
        .collect::<Vec<_>>();
    if logic_sites.len() != packed_source_rows.len() {
        return Err(format!(
            "streamed Max6 logic metadata mismatch: sites={}, rows={}",
            logic_sites.len(),
            packed_source_rows.len()
        ));
    }
    let logic_bits = GarfieldLogicBits {
        bits_flat,
        bits_mmap,
        bits_mmap_words,
        bits_mmap_owner: Some(bits_mmap_owner),
        bits_hi_flat: None,
        row_words,
        sample_ids: sample_ids.to_vec(),
        sites: logic_sites,
        group_ids: build_logic_mode_group_ids(packed_source_rows.len(), GarfieldBinMode::Bin),
        n_samples,
    };
    Ok(Max6WindowStreamPrep {
        global_site_keep,
        packed_source_rows,
        logic_bits,
        units,
        source_unit_indices,
    })
}
