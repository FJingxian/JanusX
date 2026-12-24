//! Lossless, bounded-RAM handoff from sample HMM jobs to marker output tiles.

use rayon::prelude::*;
use rayon::ThreadPool;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_STORE: AtomicU64 = AtomicU64::new(0);
const DEFAULT_POSTERIOR_MEM_BUDGET_MB: usize = 1536;

enum PosteriorBacking {
    Memory { tiles: Vec<Vec<f32>> },
    Disk { file: Option<File>, path: PathBuf },
}

pub(crate) struct PosteriorStore {
    backing: PosteriorBacking,
    markers: usize,
    haplotypes: usize,
    expected_haplotypes: usize,
    tile_width: usize,
}

fn posterior_mem_budget_bytes() -> usize {
    if let Some(mb) = std::env::var("JX_IMP_POSTERIOR_MEM_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return mb.min(16384).saturating_mul(1024 * 1024);
    }
    let default_bytes = DEFAULT_POSTERIOR_MEM_BUDGET_MB.saturating_mul(1024 * 1024);
    if let Some(ram_limit) = std::env::var("JX_RAM_LIMIT_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return default_bytes.min(ram_limit / 3);
    }
    default_bytes
}

impl PosteriorStore {
    pub(crate) fn new(
        markers: usize,
        tile_width: usize,
        expected_haplotypes: usize,
    ) -> Result<Self, String> {
        if markers == 0 || tile_width == 0 || expected_haplotypes == 0 {
            return Err("posterior store requires positive marker count".to_owned());
        }
        let expected_bytes = markers
            .checked_mul(expected_haplotypes)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()));
        let mem_budget = posterior_mem_budget_bytes();
        if let Some(bytes) = expected_bytes {
            if bytes <= mem_budget {
                let n_tiles = markers.div_ceil(tile_width);
                let mut tiles = Vec::with_capacity(n_tiles);
                for tile_idx in 0..n_tiles {
                    let start = tile_idx * tile_width;
                    let width = (start + tile_width).min(markers) - start;
                    tiles.push(Vec::with_capacity(expected_haplotypes * width));
                }
                return Ok(Self {
                    backing: PosteriorBacking::Memory { tiles },
                    markers,
                    haplotypes: 0,
                    expected_haplotypes,
                    tile_width,
                });
            }
        }

        let root = std::env::var_os("JANUSX_RUNTIME_CACHE_DIR")
            .or_else(|| std::env::var_os("JANUSX_CACHE_DIR"))
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&root)
            .map_err(|e| format!("create IMP posterior cache {}: {e}", root.display()))?;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| format!("name IMP posterior cache: {e}"))?
            .as_nanos();
        for _ in 0..100 {
            let id = NEXT_STORE.fetch_add(1, Ordering::Relaxed);
            let path = root.join(format!(
                "jx-imp-posterior-{}-{nonce}-{id}.bin",
                std::process::id()
            ));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => {
                    return Ok(Self {
                        backing: PosteriorBacking::Disk {
                            file: Some(file),
                            path,
                        },
                        markers,
                        haplotypes: 0,
                        expected_haplotypes,
                        tile_width,
                    })
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(format!(
                        "create IMP posterior cache {}: {e}",
                        path.display()
                    ))
                }
            }
        }
        Err("cannot allocate a unique IMP posterior cache".to_owned())
    }

    pub(crate) fn append_parallel(
        &mut self,
        values: &[f32],
        pool: &ThreadPool,
    ) -> Result<(), String> {
        if values.len() % self.markers != 0 {
            return Err("posterior cache batch dimensions are invalid".to_owned());
        }
        let haps = values.len() / self.markers;
        let total = self
            .haplotypes
            .checked_add(haps)
            .ok_or_else(|| "posterior haplotype count overflow".to_owned())?;
        if total > self.expected_haplotypes {
            return Err("posterior cache has too many haplotypes".to_owned());
        }
        let markers = self.markers;
        let tile_width = self.tile_width;
        match &mut self.backing {
            PosteriorBacking::Memory { tiles } => {
                pool.install(|| {
                    tiles.par_iter_mut().enumerate().for_each(|(tile_idx, dst)| {
                        let start = tile_idx * tile_width;
                        let end = (start + tile_width).min(markers);
                        for row in values.chunks_exact(markers) {
                            dst.extend_from_slice(&row[start..end]);
                        }
                    });
                });
                self.haplotypes = total;
                Ok(())
            }
            PosteriorBacking::Disk { .. } => self.append_disk(values, total),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn append(&mut self, values: &[f32]) -> Result<(), String> {
        if values.len() % self.markers != 0 {
            return Err("posterior cache batch dimensions are invalid".to_owned());
        }
        let haps = values.len() / self.markers;
        let total = self
            .haplotypes
            .checked_add(haps)
            .ok_or_else(|| "posterior haplotype count overflow".to_owned())?;
        if total > self.expected_haplotypes {
            return Err("posterior cache has too many haplotypes".to_owned());
        }
        let markers = self.markers;
        let tile_width = self.tile_width;
        match &mut self.backing {
            PosteriorBacking::Memory { tiles } => {
                for (tile_idx, dst) in tiles.iter_mut().enumerate() {
                    let start = tile_idx * tile_width;
                    let end = (start + tile_width).min(markers);
                    for row in values.chunks_exact(markers) {
                        dst.extend_from_slice(&row[start..end]);
                    }
                }
                self.haplotypes = total;
                Ok(())
            }
            PosteriorBacking::Disk { .. } => self.append_disk(values, total),
        }
    }

    fn append_disk(&mut self, values: &[f32], total: usize) -> Result<(), String> {
        let PosteriorBacking::Disk { file, path } = &mut self.backing else {
            unreachable!();
        };
        let mut tile = Vec::<f32>::new();
        for start in (0..self.markers).step_by(self.tile_width) {
            let end = (start + self.tile_width).min(self.markers);
            tile.clear();
            for row in values.chunks_exact(self.markers) {
                tile.extend_from_slice(&row[start..end]);
            }
            let file = file.as_mut().unwrap();
            // Reserve the full tile layout up front by address. Each batch
            // writes only its own haplotypes, making the final tile contiguous.
            let offset = start
                .checked_mul(self.expected_haplotypes)
                .and_then(|v| {
                    self.haplotypes
                        .checked_mul(end - start)
                        .and_then(|n| v.checked_add(n))
                })
                .and_then(|v| v.checked_mul(4))
                .and_then(|v| u64::try_from(v).ok())
                .ok_or_else(|| "posterior cache offset overflow".to_owned())?;
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seek IMP posterior cache {}: {e}", path.display()))?;
            // SAFETY: initialized native f32 storage is copied losslessly.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    tile.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(tile.as_slice()),
                )
            };
            file.write_all(bytes)
                .map_err(|e| format!("write IMP posterior cache {}: {e}", path.display()))?;
        }
        self.haplotypes = total;
        Ok(())
    }

    pub(crate) fn read_tile(&mut self, start: usize, end: usize) -> Result<Vec<f32>, String> {
        if start >= end || end > self.markers {
            return Err("posterior tile is outside its window".to_owned());
        }
        if self.haplotypes != self.expected_haplotypes {
            return Err("posterior cache is incomplete".to_owned());
        }
        let width = end - start;
        let tile_index = start / self.tile_width;
        let tile_start = tile_index * self.tile_width;
        let tile_end = (tile_start + self.tile_width).min(self.markers);
        if end > tile_end {
            return Err("posterior read crosses a storage tile".to_owned());
        }
        let stored_width = tile_end - tile_start;

        match &mut self.backing {
            PosteriorBacking::Memory { tiles } => {
                let expected_len = self
                    .haplotypes
                    .checked_mul(stored_width)
                    .ok_or_else(|| "posterior tile size overflow".to_owned())?;
                if tiles[tile_index].len() != expected_len {
                    return Err(
                        "posterior memory tile was already consumed or is incomplete".to_owned(),
                    );
                }
                if width == stored_width {
                    return Ok(std::mem::take(&mut tiles[tile_index]));
                }
                let batch = &tiles[tile_index];
                let mut values = Vec::with_capacity(self.haplotypes * width);
                for row in batch.chunks_exact(stored_width) {
                    values.extend_from_slice(&row[start - tile_start..end - tile_start]);
                }
                Ok(values)
            }
            PosteriorBacking::Disk { file, path } => {
                let count = self
                    .haplotypes
                    .checked_mul(stored_width)
                    .ok_or_else(|| "posterior tile size overflow".to_owned())?;
                let mut batch = vec![0.0f32; count];
                let offset = tile_start
                    .checked_mul(self.expected_haplotypes)
                    .and_then(|v| v.checked_mul(4))
                    .and_then(|v| u64::try_from(v).ok())
                    .ok_or_else(|| "posterior cache offset overflow".to_owned())?;
                file.as_mut()
                    .unwrap()
                    .seek(SeekFrom::Start(offset))
                    .map_err(|e| format!("seek IMP posterior cache {}: {e}", path.display()))?;
                // SAFETY: all f32 bit patterns are valid. read_exact fills the
                // initialized buffer only with the native f32 bytes written above.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        batch.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of_val(batch.as_slice()),
                    )
                };
                file.as_mut()
                    .unwrap()
                    .read_exact(bytes)
                    .map_err(|e| format!("read IMP posterior cache {}: {e}", path.display()))?;
                if width == stored_width {
                    return Ok(batch);
                }
                let mut values = Vec::with_capacity(self.haplotypes * width);
                for row in batch.chunks_exact(stored_width) {
                    values.extend_from_slice(&row[start - tile_start..end - tile_start]);
                }
                Ok(values)
            }
        }
    }
}

impl Drop for PosteriorStore {
    fn drop(&mut self) {
        if let PosteriorBacking::Disk { file, path } = &mut self.backing {
            // Windows cannot unlink an open file.
            drop(file.take());
            let _ = std::fs::remove_file(path);
        }
    }
}
