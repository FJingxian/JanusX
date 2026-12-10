use numpy::ndarray::Array2;
use numpy::{PyArray2, PyReadonlyArray2, PyReadwriteArray1};
use pyo3::exceptions::*;
use pyo3::prelude::*;
use pyo3::BoundObject;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::gfreader::SiteInfo;

const FOUNDERS_PER_SUBPOP: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MafDist {
    Uniform,
    Sfs,
    Beta,
}

impl MafDist {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "uniform" | "unif" => Ok(Self::Uniform),
            "sfs" | "log_uniform" | "log-uniform" | "neutral" => Ok(Self::Sfs),
            "beta" | "rare" => Ok(Self::Beta),
            other => Err(format!(
                "unsupported maf_dist '{other}' (expected one of: sfs, uniform, beta)"
            )),
        }
    }
}

/// Fast deterministic PRNG for per-individual recombination & missingness skips.
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15_u64);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9_u64);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB_u64);
    z ^ (z >> 31)
}

#[inline]
fn splitmix64_f64(state: &mut u64) -> f64 {
    // 53-bit uniform float in (0, 1)
    let bits = splitmix64_next(state) >> 11;
    ((bits as f64) + 0.5_f64) * (1.0_f64 / ((1u64 << 53) as f64))
}

#[inline]
fn geometric_skip_sm(rate: f64, state: &mut u64) -> usize {
    if rate <= 0.0 {
        return usize::MAX;
    }
    if rate >= 1.0 {
        return 0;
    }
    let u = splitmix64_f64(state).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
    let log_q = (1.0_f64 - rate).ln();
    if !log_q.is_finite() || log_q >= 0.0 {
        return 0;
    }
    let d = (u.ln() / log_q).floor();
    if d >= (usize::MAX as f64) {
        usize::MAX
    } else {
        d.max(0.0) as usize
    }
}

#[inline]
fn rand_normal_f64(rng: &mut StdRng) -> f64 {
    let u1 = rng
        .random::<f64>()
        .clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
    let u2 = rng.random::<f64>();
    (-2.0_f64 * u1.ln()).sqrt() * (2.0_f64 * std::f64::consts::PI * u2).cos()
}

/// Marsaglia-Tsang Gamma(alpha, 1) sampler supporting all alpha > 0.
fn sample_gamma_f64(alpha: f64, rng: &mut StdRng) -> f64 {
    let a = alpha.max(1e-6);
    if a < 1.0 {
        let u = rng
            .random::<f64>()
            .clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        return sample_gamma_f64(a + 1.0, rng) * u.powf(1.0 / a);
    }
    let d = a - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rand_normal_f64(rng);
        let v_base = 1.0 + c * x;
        if v_base <= 0.0 {
            continue;
        }
        let v = v_base * v_base * v_base;
        let u = rng
            .random::<f64>()
            .clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

#[inline]
fn sample_beta_f64(alpha: f64, beta: f64, rng: &mut StdRng) -> f64 {
    let x = sample_gamma_f64(alpha, rng);
    let y = sample_gamma_f64(beta, rng);
    let s = x + y;
    if s > 0.0 && s.is_finite() {
        (x / s).clamp(1e-6, 1.0 - 1e-6)
    } else {
        0.5
    }
}

/// Peter Acklam's inverse standard normal CDF approximation (max error < 1.15e-9).
#[inline]
fn inv_norm_cdf(p_raw: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let p = p_raw.clamp(1e-12, 1.0 - 1e-12);
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[inline]
fn sample_maf(dist: MafDist, maf_low: f32, maf_high: f32, rng: &mut StdRng) -> f32 {
    match dist {
        MafDist::Uniform => maf_low + (maf_high - maf_low) * rng.random::<f32>(),
        MafDist::Sfs => {
            let u = rng.random::<f64>();
            let p = (maf_low as f64) * ((maf_high as f64) / (maf_low as f64)).powf(u);
            (p as f32).clamp(maf_low, maf_high)
        }
        MafDist::Beta => {
            let b = sample_beta_f64(0.4, 1.8, rng) as f32;
            (maf_low + (maf_high - maf_low) * b).clamp(maf_low, maf_high)
        }
    }
}

#[inline]
fn sample_subpop_maf(p: f32, fst: f32, rng: &mut StdRng) -> f32 {
    if fst <= 0.0 {
        return p;
    }
    let p64 = (p as f64).clamp(1e-5, 1.0 - 1e-5);
    let c = (1.0 - fst as f64) / (fst as f64);
    let alpha = (p64 * c).max(1e-3);
    let beta = ((1.0 - p64) * c).max(1e-3);
    (sample_beta_f64(alpha, beta, rng) as f32).clamp(1e-5, 1.0 - 1e-5)
}

#[inline]
fn sim_draw_hwe(maf: f32, rng: &mut StdRng) -> i8 {
    let p0 = (1.0_f32 - maf) * (1.0_f32 - maf);
    let p1 = p0 + 2.0_f32 * maf * (1.0_f32 - maf);
    let u = rng.random::<f32>();
    if u < p0 {
        0
    } else if u < p1 {
        1
    } else {
        2
    }
}

#[inline]
fn sim_draw_homo(maf: f32, rng: &mut StdRng) -> i8 {
    if rng.random::<f32>() < maf {
        2
    } else {
        0
    }
}

#[inline]
fn sim_row_seed(base_seed: u64, row_idx: usize) -> u64 {
    let mut x = base_seed ^ (row_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9_u64);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB_u64);
    x ^ (x >> 31)
}

#[inline]
fn sim_generate_beta(beta_rng: &mut StdRng, beta_sd: f32, m: usize) -> Vec<f32> {
    let mut beta = vec![0.0_f32; m];
    if beta_sd <= 0.0 || m == 0 {
        return beta;
    }

    let mut i = 0usize;
    while i + 1 < m {
        let u1 = beta_rng
            .random::<f32>()
            .clamp(f32::MIN_POSITIVE, 1.0 - f32::EPSILON);
        let u2 = beta_rng.random::<f32>();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = 2.0_f32 * std::f32::consts::PI * u2;
        beta[i] = beta_sd * r * theta.cos();
        beta[i + 1] = beta_sd * r * theta.sin();
        i += 2;
    }
    if i < m {
        let u1 = beta_rng
            .random::<f32>()
            .clamp(f32::MIN_POSITIVE, 1.0 - f32::EPSILON);
        let u2 = beta_rng.random::<f32>();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = 2.0_f32 * std::f32::consts::PI * u2;
        beta[i] = beta_sd * r * theta.cos();
    }
    beta
}

#[inline]
fn sim_apply_trait_to_y(y_slice: &mut [f32], g_data: &[i8], beta: &[f32], n: usize) {
    if beta.is_empty() || y_slice.is_empty() {
        return;
    }
    y_slice.par_iter_mut().enumerate().for_each(|(j, yj)| {
        let mut acc = 0.0_f32;
        let mut off = j;
        for &b in beta.iter() {
            let v = g_data[off];
            if v > 0 {
                acc += (v as f32) * b;
            }
            off += n;
        }
        *yj += acc;
    });
}

fn build_sites(
    base_row_idx: usize,
    m: usize,
    n_chrom: usize,
    snps_per_chrom: usize,
    bp_step: usize,
) -> Vec<SiteInfo> {
    if n_chrom == 1 && bp_step == 1 {
        return (0..m)
            .map(|i| {
                let pos = (base_row_idx + i) as i32;
                SiteInfo {
                    chrom: "1".to_string(),
                    pos,
                    snp: format!("1_{pos}"),
                    ref_allele: "A".to_string(),
                    alt_allele: "T".to_string(),
                }
            })
            .collect();
    }
    (0..m)
        .map(|i| {
            let global_r = base_row_idx + i;
            let chr = (global_r / snps_per_chrom).min(n_chrom - 1) + 1;
            let local = global_r % snps_per_chrom;
            let pos =
                ((local as u64 + 1).saturating_mul(bp_step as u64)).min(i32::MAX as u64) as i32;
            SiteInfo {
                chrom: chr.to_string(),
                pos,
                snp: format!("{chr}_{pos}"),
                ref_allele: "A".to_string(),
                alt_allele: "T".to_string(),
            }
        })
        .collect()
}

fn inject_missingness(
    data: &mut [i8],
    nidv: usize,
    base_row_idx: usize,
    missing_rate: f32,
    seed: u64,
) {
    if missing_rate <= 0.0 || nidv == 0 {
        return;
    }
    let rate = missing_rate as f64;
    data.par_chunks_mut(nidv).enumerate().for_each(|(r, row)| {
        let mut st = sim_row_seed(seed ^ 0x51A7_9E03_C412_8877_u64, base_row_idx + r);
        let mut j = geometric_skip_sm(rate, &mut st);
        while j < nidv {
            row[j] = -1;
            let step = geometric_skip_sm(rate, &mut st);
            j = j.saturating_add(1).saturating_add(step);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn sim_generate_chunk_iid(
    mafs: &[f32],
    base_row_idx: usize,
    nidv: usize,
    n_families: usize,
    n_unrelated: usize,
    sire_idx: &[usize],
    dam_idx: &[usize],
    child_groups: &[Vec<usize>],
    unrelated_idx: &[usize],
    subpop_of: &[u16],
    n_subpop: usize,
    fst: f32,
    homo: bool,
    missing_rate: f32,
    n_chrom: usize,
    snps_per_chrom: usize,
    bp_step: usize,
    row_seed_base: u64,
) -> Result<(Vec<i8>, Vec<SiteInfo>), String> {
    let m = mafs.len();
    let mut data = vec![0_i8; m * nidv];
    data.par_chunks_mut(nidv).enumerate().for_each(|(r, row)| {
        let base_maf = mafs[r];
        let mut rr = StdRng::seed_from_u64(sim_row_seed(row_seed_base, base_row_idx + r));

        let mut sp_mafs = [base_maf; 16];
        let sp_mafs_vec: Vec<f32>;
        let sp_slice: &[f32] = if n_subpop <= 1 || fst <= 0.0 {
            &sp_mafs[..1]
        } else if n_subpop <= 16 {
            for k in 0..n_subpop {
                sp_mafs[k] = sample_subpop_maf(base_maf, fst, &mut rr);
            }
            &sp_mafs[..n_subpop]
        } else {
            sp_mafs_vec = (0..n_subpop)
                .map(|_| sample_subpop_maf(base_maf, fst, &mut rr))
                .collect();
            &sp_mafs_vec
        };

        if n_families > 0 {
            for fi in 0..n_families {
                let s_idx = sire_idx[fi];
                let maf = if sp_slice.len() == 1 {
                    sp_slice[0]
                } else {
                    sp_slice[subpop_of[s_idx] as usize]
                };
                let sire = if homo {
                    sim_draw_homo(maf, &mut rr)
                } else {
                    sim_draw_hwe(maf, &mut rr)
                };
                let dam = if homo {
                    sim_draw_homo(maf, &mut rr)
                } else {
                    sim_draw_hwe(maf, &mut rr)
                };
                row[s_idx] = sire;
                row[dam_idx[fi]] = dam;

                for grp in child_groups.iter() {
                    let child = if homo {
                        if rr.random::<f32>() < 0.5_f32 {
                            sire
                        } else {
                            dam
                        }
                    } else {
                        let pat = (rr.random::<f32>() * 2.0_f32) < (sire as f32);
                        let mat = (rr.random::<f32>() * 2.0_f32) < (dam as f32);
                        (pat as i8) + (mat as i8)
                    };
                    row[grp[fi]] = child;
                }
            }
        }

        if n_unrelated > 0 {
            for &idx in unrelated_idx.iter() {
                let maf = if sp_slice.len() == 1 {
                    sp_slice[0]
                } else {
                    sp_slice[subpop_of[idx] as usize]
                };
                row[idx] = if homo {
                    sim_draw_homo(maf, &mut rr)
                } else {
                    sim_draw_hwe(maf, &mut rr)
                };
            }
        }
    });

    inject_missingness(&mut data, nidv, base_row_idx, missing_rate, row_seed_base);
    let sites = build_sites(base_row_idx, m, n_chrom, snps_per_chrom, bp_step);
    Ok((data, sites))
}

/// Wrapper allowing disjoint-column writes from parallel Rayon tasks.
/// Safety invariant: caller must guarantee every task writes only to indices in
/// its own mutually-disjoint sample subset.
#[derive(Clone, Copy)]
struct SyncMutI8Ptr(*mut i8);
unsafe impl Send for SyncMutI8Ptr {}
unsafe impl Sync for SyncMutI8Ptr {}

impl SyncMutI8Ptr {
    #[inline]
    unsafe fn write_at(self, idx: usize, val: i8) {
        *self.0.add(idx) = val;
    }
}

struct LdMosaicState {
    founder_z: Vec<f32>,
    founder_rng: StdRng,
    // For each unrelated individual (indexed by position in unrelated_idx):
    unrel_hap0: Vec<u16>,
    unrel_hap1: Vec<u16>,
    unrel_rec0: Vec<usize>,
    unrel_rec1: Vec<usize>,
    unrel_rng: Vec<u64>,
    // For each family (indexed by fi in 0..n_families):
    fam_sire_h0: Vec<u16>,
    fam_sire_h1: Vec<u16>,
    fam_sire_rec0: Vec<usize>,
    fam_sire_rec1: Vec<usize>,
    fam_dam_h0: Vec<u16>,
    fam_dam_h1: Vec<u16>,
    fam_dam_rec0: Vec<usize>,
    fam_dam_rec1: Vec<usize>,
    // Flattened [fi * n_children + ci]:
    fam_child_pat: Vec<u8>,
    fam_child_mat: Vec<u8>,
    fam_child_rec_pat: Vec<usize>,
    fam_child_rec_mat: Vec<usize>,
    fam_rng: Vec<u64>,
}

impl LdMosaicState {
    fn new(
        n_subpop: usize,
        n_families: usize,
        n_children: usize,
        n_unrelated: usize,
        ld_decay: f32,
        seed: u64,
    ) -> Self {
        let total_founders = n_subpop * FOUNDERS_PER_SUBPOP;
        let founder_rng = StdRng::seed_from_u64(seed ^ 0x4C44_464F_554E_4431_u64);
        let p_rec = (1.0_f64 / (5.0_f64 * (ld_decay as f64).max(1.0))).clamp(1e-6, 0.5);

        let mut unrel_hap0 = vec![0u16; n_unrelated];
        let mut unrel_hap1 = vec![0u16; n_unrelated];
        let mut unrel_rec0 = vec![0usize; n_unrelated];
        let mut unrel_rec1 = vec![0usize; n_unrelated];
        let mut unrel_rng = vec![0u64; n_unrelated];
        for i in 0..n_unrelated {
            let mut st = sim_row_seed(seed ^ 0x554E_5245_4C41_5431_u64, i);
            unrel_hap0[i] = (splitmix64_next(&mut st) as usize % FOUNDERS_PER_SUBPOP) as u16;
            unrel_hap1[i] = (splitmix64_next(&mut st) as usize % FOUNDERS_PER_SUBPOP) as u16;
            unrel_rec0[i] = geometric_skip_sm(p_rec, &mut st);
            unrel_rec1[i] = geometric_skip_sm(p_rec, &mut st);
            unrel_rng[i] = st;
        }

        let mut fam_sire_h0 = vec![0u16; n_families];
        let mut fam_sire_h1 = vec![0u16; n_families];
        let mut fam_sire_rec0 = vec![0usize; n_families];
        let mut fam_sire_rec1 = vec![0usize; n_families];
        let mut fam_dam_h0 = vec![0u16; n_families];
        let mut fam_dam_h1 = vec![0u16; n_families];
        let mut fam_dam_rec0 = vec![0usize; n_families];
        let mut fam_dam_rec1 = vec![0usize; n_families];
        let total_kids = n_families * n_children;
        let mut fam_child_pat = vec![0u8; total_kids];
        let mut fam_child_mat = vec![0u8; total_kids];
        let mut fam_child_rec_pat = vec![0usize; total_kids];
        let mut fam_child_rec_mat = vec![0usize; total_kids];
        let mut fam_rng = vec![0u64; n_families];

        for fi in 0..n_families {
            let mut st = sim_row_seed(seed ^ 0x4641_4D49_4C59_4C44_u64, fi);
            fam_sire_h0[fi] = (splitmix64_next(&mut st) as usize % FOUNDERS_PER_SUBPOP) as u16;
            fam_sire_h1[fi] = (splitmix64_next(&mut st) as usize % FOUNDERS_PER_SUBPOP) as u16;
            fam_sire_rec0[fi] = geometric_skip_sm(p_rec, &mut st);
            fam_sire_rec1[fi] = geometric_skip_sm(p_rec, &mut st);
            fam_dam_h0[fi] = (splitmix64_next(&mut st) as usize % FOUNDERS_PER_SUBPOP) as u16;
            fam_dam_h1[fi] = (splitmix64_next(&mut st) as usize % FOUNDERS_PER_SUBPOP) as u16;
            fam_dam_rec0[fi] = geometric_skip_sm(p_rec, &mut st);
            fam_dam_rec1[fi] = geometric_skip_sm(p_rec, &mut st);
            for ci in 0..n_children {
                let off = fi * n_children + ci;
                fam_child_pat[off] = (splitmix64_next(&mut st) & 1) as u8;
                fam_child_mat[off] = (splitmix64_next(&mut st) & 1) as u8;
                fam_child_rec_pat[off] = geometric_skip_sm(p_rec, &mut st);
                fam_child_rec_mat[off] = geometric_skip_sm(p_rec, &mut st);
            }
            fam_rng[fi] = st;
        }

        Self {
            founder_z: vec![0.0_f32; total_founders],
            founder_rng,
            unrel_hap0,
            unrel_hap1,
            unrel_rec0,
            unrel_rec1,
            unrel_rng,
            fam_sire_h0,
            fam_sire_h1,
            fam_sire_rec0,
            fam_sire_rec1,
            fam_dam_h0,
            fam_dam_h1,
            fam_dam_rec0,
            fam_dam_rec1,
            fam_child_pat,
            fam_child_mat,
            fam_child_rec_pat,
            fam_child_rec_mat,
            fam_rng,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_chunk(
        &mut self,
        mafs: &[f32],
        base_row_idx: usize,
        nidv: usize,
        n_families: usize,
        n_unrelated: usize,
        sire_idx: &[usize],
        dam_idx: &[usize],
        child_groups: &[Vec<usize>],
        unrelated_idx: &[usize],
        subpop_of: &[u16],
        n_subpop: usize,
        fst: f32,
        ld_decay: f32,
        homo: bool,
        missing_rate: f32,
        n_chrom: usize,
        snps_per_chrom: usize,
        bp_step: usize,
        row_seed_base: u64,
    ) -> Result<(Vec<i8>, Vec<SiteInfo>), String> {
        let m = mafs.len();
        let total_founders = n_subpop * FOUNDERS_PER_SUBPOP;
        let mut founder_bits = vec![0u8; m * total_founders];
        let mut subpop_mafs = vec![0.0_f32; m * n_subpop];
        let mut is_rare_direct = vec![0u8; m * n_subpop];
        let mut chrom_starts = vec![0u8; m];

        let rho = (-1.0_f64 / (ld_decay as f64).max(1e-6)).exp() as f32;
        let innov = (1.0_f32 - rho * rho).max(0.0).sqrt();
        let p_rec = (1.0_f64 / (5.0_f64 * (ld_decay as f64).max(1.0))).clamp(1e-6, 0.5);

        // Step 1: Evolve AR(1) Gaussian-copula founder haplotypes across the chunk.
        for r in 0..m {
            let global_r = base_row_idx + r;
            let new_chrom = global_r == 0 || (n_chrom > 1 && global_r % snps_per_chrom == 0);
            if new_chrom {
                chrom_starts[r] = 1;
                for z in self.founder_z.iter_mut() {
                    *z = rand_normal_f64(&mut self.founder_rng) as f32;
                }
            } else {
                for z in self.founder_z.iter_mut() {
                    let eps = rand_normal_f64(&mut self.founder_rng) as f32;
                    *z = rho * (*z) + innov * eps;
                }
            }

            let base_maf = mafs[r];
            for k in 0..n_subpop {
                let p_k = if n_subpop <= 1 || fst <= 0.0 {
                    base_maf
                } else {
                    sample_subpop_maf(base_maf, fst, &mut self.founder_rng)
                };
                subpop_mafs[r * n_subpop + k] = p_k;
                if p_k * (FOUNDERS_PER_SUBPOP as f32) < 1.5_f32 {
                    is_rare_direct[r * n_subpop + k] = 1;
                } else {
                    let thr = inv_norm_cdf(1.0_f64 - (p_k as f64)) as f32;
                    let z_slice =
                        &self.founder_z[k * FOUNDERS_PER_SUBPOP..(k + 1) * FOUNDERS_PER_SUBPOP];
                    let f_dst = &mut founder_bits[(r * n_subpop + k) * FOUNDERS_PER_SUBPOP
                        ..(r * n_subpop + k + 1) * FOUNDERS_PER_SUBPOP];
                    for h in 0..FOUNDERS_PER_SUBPOP {
                        f_dst[h] = u8::from(z_slice[h] > thr);
                    }
                }
            }
        }

        let mut data = vec![0_i8; m * nidv];
        let data_ptr = SyncMutI8Ptr(data.as_mut_ptr());

        // Step 2a: Fill unrelated individuals in parallel across disjoint sample blocks.
        if n_unrelated > 0 {
            const BLOCK: usize = 256;
            self.unrel_hap0
                .par_chunks_mut(BLOCK)
                .zip(self.unrel_hap1.par_chunks_mut(BLOCK))
                .zip(self.unrel_rec0.par_chunks_mut(BLOCK))
                .zip(self.unrel_rec1.par_chunks_mut(BLOCK))
                .zip(self.unrel_rng.par_chunks_mut(BLOCK))
                .enumerate()
                .for_each(|(bi, ((((h0_blk, h1_blk), r0_blk), r1_blk), rng_blk))| {
                    let start = bi * BLOCK;
                    let len = h0_blk.len();
                    for local_i in 0..len {
                        let ui = start + local_i;
                        let sample_j = unrelated_idx[ui];
                        let k = subpop_of[sample_j] as usize;
                        let mut h0 = h0_blk[local_i] as usize;
                        let mut h1 = h1_blk[local_i] as usize;
                        let mut rec0 = r0_blk[local_i];
                        let mut rec1 = r1_blk[local_i];
                        let mut st = rng_blk[local_i];

                        for r in 0..m {
                            let global_r = base_row_idx + r;
                            if chrom_starts[r] != 0 && global_r > 0 {
                                h0 = (splitmix64_next(&mut st) as usize) % FOUNDERS_PER_SUBPOP;
                                rec0 = global_r
                                    .saturating_add(1)
                                    .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                if !homo {
                                    h1 = (splitmix64_next(&mut st) as usize) % FOUNDERS_PER_SUBPOP;
                                    rec1 = global_r
                                        .saturating_add(1)
                                        .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                }
                            } else {
                                if global_r >= rec0 {
                                    h0 = (splitmix64_next(&mut st) as usize) % FOUNDERS_PER_SUBPOP;
                                    rec0 = global_r
                                        .saturating_add(1)
                                        .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                }
                                if !homo && global_r >= rec1 {
                                    h1 = (splitmix64_next(&mut st) as usize) % FOUNDERS_PER_SUBPOP;
                                    rec1 = global_r
                                        .saturating_add(1)
                                        .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                }
                            }

                            if is_rare_direct[r * n_subpop + k] == 0 {
                                let f_base = (r * n_subpop + k) * FOUNDERS_PER_SUBPOP;
                                let val = if homo {
                                    (founder_bits[f_base + h0] as i8) * 2
                                } else {
                                    (founder_bits[f_base + h0] as i8)
                                        + (founder_bits[f_base + h1] as i8)
                                };
                                unsafe {
                                    data_ptr.write_at(r * nidv + sample_j, val);
                                }
                            }
                        }

                        h0_blk[local_i] = h0 as u16;
                        h1_blk[local_i] = h1 as u16;
                        r0_blk[local_i] = rec0;
                        r1_blk[local_i] = rec1;
                        rng_blk[local_i] = st;
                    }
                });
        }

        // Step 2b: Fill nuclear families in parallel across disjoint family blocks
        // (with true Mendelian chromosomal linkage between parents and offspring).
        let n_children = child_groups.len();
        if n_families > 0 {
            const FAM_BLOCK: usize = 64;
            let kid_chunk = FAM_BLOCK * n_children.max(1);
            if n_children > 0 {
                self.fam_sire_h0
                    .par_chunks_mut(FAM_BLOCK)
                    .zip(self.fam_sire_h1.par_chunks_mut(FAM_BLOCK))
                    .zip(self.fam_sire_rec0.par_chunks_mut(FAM_BLOCK))
                    .zip(self.fam_sire_rec1.par_chunks_mut(FAM_BLOCK))
                    .zip(self.fam_dam_h0.par_chunks_mut(FAM_BLOCK))
                    .zip(self.fam_dam_h1.par_chunks_mut(FAM_BLOCK))
                    .zip(self.fam_dam_rec0.par_chunks_mut(FAM_BLOCK))
                    .zip(self.fam_dam_rec1.par_chunks_mut(FAM_BLOCK))
                    .zip(self.fam_child_pat.par_chunks_mut(kid_chunk))
                    .zip(self.fam_child_mat.par_chunks_mut(kid_chunk))
                    .zip(self.fam_child_rec_pat.par_chunks_mut(kid_chunk))
                    .zip(self.fam_child_rec_mat.par_chunks_mut(kid_chunk))
                    .zip(self.fam_rng.par_chunks_mut(FAM_BLOCK))
                    .enumerate()
                    .for_each(
                        |(
                            bi,
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    ((((((sh0, sh1), sr0), sr1), dh0), dh1), dr0),
                                                    dr1,
                                                ),
                                                c_pat,
                                            ),
                                            c_mat,
                                        ),
                                        c_rpat,
                                    ),
                                    c_rmat,
                                ),
                                rng_blk,
                            ),
                        )| {
                            let f_start = bi * FAM_BLOCK;
                            let len = sh0.len();
                            for lf in 0..len {
                                let fi = f_start + lf;
                                let s_j = sire_idx[fi];
                                let d_j = dam_idx[fi];
                                let k = subpop_of[s_j] as usize;
                                let mut s0 = sh0[lf] as usize;
                                let mut s1 = sh1[lf] as usize;
                                let mut sr_0 = sr0[lf];
                                let mut sr_1 = sr1[lf];
                                let mut d0 = dh0[lf] as usize;
                                let mut d1 = dh1[lf] as usize;
                                let mut dr_0 = dr0[lf];
                                let mut dr_1 = dr1[lf];
                                let mut st = rng_blk[lf];
                                let kid_base = lf * n_children;

                                for r in 0..m {
                                    let global_r = base_row_idx + r;
                                    if chrom_starts[r] != 0 && global_r > 0 {
                                        s0 = (splitmix64_next(&mut st) as usize)
                                            % FOUNDERS_PER_SUBPOP;
                                        sr_0 = global_r
                                            .saturating_add(1)
                                            .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                        d0 = (splitmix64_next(&mut st) as usize)
                                            % FOUNDERS_PER_SUBPOP;
                                        dr_0 = global_r
                                            .saturating_add(1)
                                            .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                        if !homo {
                                            s1 = (splitmix64_next(&mut st) as usize)
                                                % FOUNDERS_PER_SUBPOP;
                                            sr_1 = global_r
                                                .saturating_add(1)
                                                .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                            d1 = (splitmix64_next(&mut st) as usize)
                                                % FOUNDERS_PER_SUBPOP;
                                            dr_1 = global_r
                                                .saturating_add(1)
                                                .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                        }
                                        for ci in 0..n_children {
                                            c_pat[kid_base + ci] =
                                                (splitmix64_next(&mut st) & 1) as u8;
                                            c_rpat[kid_base + ci] = global_r
                                                .saturating_add(1)
                                                .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                            c_mat[kid_base + ci] =
                                                (splitmix64_next(&mut st) & 1) as u8;
                                            c_rmat[kid_base + ci] = global_r
                                                .saturating_add(1)
                                                .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                        }
                                    } else {
                                        if global_r >= sr_0 {
                                            s0 = (splitmix64_next(&mut st) as usize)
                                                % FOUNDERS_PER_SUBPOP;
                                            sr_0 = global_r
                                                .saturating_add(1)
                                                .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                        }
                                        if global_r >= dr_0 {
                                            d0 = (splitmix64_next(&mut st) as usize)
                                                % FOUNDERS_PER_SUBPOP;
                                            dr_0 = global_r
                                                .saturating_add(1)
                                                .saturating_add(geometric_skip_sm(p_rec, &mut st));
                                        }
                                        if !homo {
                                            if global_r >= sr_1 {
                                                s1 = (splitmix64_next(&mut st) as usize)
                                                    % FOUNDERS_PER_SUBPOP;
                                                sr_1 = global_r.saturating_add(1).saturating_add(
                                                    geometric_skip_sm(p_rec, &mut st),
                                                );
                                            }
                                            if global_r >= dr_1 {
                                                d1 = (splitmix64_next(&mut st) as usize)
                                                    % FOUNDERS_PER_SUBPOP;
                                                dr_1 = global_r.saturating_add(1).saturating_add(
                                                    geometric_skip_sm(p_rec, &mut st),
                                                );
                                            }
                                        }
                                        for ci in 0..n_children {
                                            if global_r >= c_rpat[kid_base + ci] {
                                                c_pat[kid_base + ci] ^= 1;
                                                c_rpat[kid_base + ci] =
                                                    global_r.saturating_add(1).saturating_add(
                                                        geometric_skip_sm(p_rec, &mut st),
                                                    );
                                            }
                                            if !homo && global_r >= c_rmat[kid_base + ci] {
                                                c_mat[kid_base + ci] ^= 1;
                                                c_rmat[kid_base + ci] =
                                                    global_r.saturating_add(1).saturating_add(
                                                        geometric_skip_sm(p_rec, &mut st),
                                                    );
                                            }
                                        }
                                    }

                                    if is_rare_direct[r * n_subpop + k] == 0 {
                                        let f_base = (r * n_subpop + k) * FOUNDERS_PER_SUBPOP;
                                        let row_off = r * nidv;
                                        if homo {
                                            let sa = (founder_bits[f_base + s0] as i8) * 2;
                                            let da = (founder_bits[f_base + d0] as i8) * 2;
                                            unsafe {
                                                data_ptr.write_at(row_off + s_j, sa);
                                                data_ptr.write_at(row_off + d_j, da);
                                                for ci in 0..n_children {
                                                    let cj = child_groups[ci][fi];
                                                    let cv = if c_pat[kid_base + ci] == 0 {
                                                        sa
                                                    } else {
                                                        da
                                                    };
                                                    data_ptr.write_at(row_off + cj, cv);
                                                }
                                            }
                                        } else {
                                            let sa0 = founder_bits[f_base + s0] as i8;
                                            let sa1 = founder_bits[f_base + s1] as i8;
                                            let da0 = founder_bits[f_base + d0] as i8;
                                            let da1 = founder_bits[f_base + d1] as i8;
                                            unsafe {
                                                data_ptr.write_at(row_off + s_j, sa0 + sa1);
                                                data_ptr.write_at(row_off + d_j, da0 + da1);
                                                for ci in 0..n_children {
                                                    let cj = child_groups[ci][fi];
                                                    let pa = if c_pat[kid_base + ci] == 0 {
                                                        sa0
                                                    } else {
                                                        sa1
                                                    };
                                                    let ma = if c_mat[kid_base + ci] == 0 {
                                                        da0
                                                    } else {
                                                        da1
                                                    };
                                                    data_ptr.write_at(row_off + cj, pa + ma);
                                                }
                                            }
                                        }
                                    }
                                }

                                sh0[lf] = s0 as u16;
                                sh1[lf] = s1 as u16;
                                sr0[lf] = sr_0;
                                sr1[lf] = sr_1;
                                dh0[lf] = d0 as u16;
                                dh1[lf] = d1 as u16;
                                dr0[lf] = dr_0;
                                dr1[lf] = dr_1;
                                rng_blk[lf] = st;
                            }
                        },
                    );
            }
        }

        // Step 3: Fill ultra-rare rows (where p_k * FOUNDERS_PER_SUBPOP < 1.5) via exact
        // sparse/Bernoulli sampling so ultra-rare MAF down to 1e-4 is never quantized to 0.
        let has_any_rare = is_rare_direct.iter().any(|&v| v != 0);
        if has_any_rare {
            data.par_chunks_mut(nidv).enumerate().for_each(|(r, row)| {
                let row_rare = &is_rare_direct[r * n_subpop..(r + 1) * n_subpop];
                if !row_rare.iter().any(|&v| v != 0) {
                    return;
                }
                let mut rr = StdRng::seed_from_u64(sim_row_seed(
                    row_seed_base ^ 0x5241_5245_534E_5031_u64,
                    base_row_idx + r,
                ));
                if n_families > 0 {
                    for fi in 0..n_families {
                        let s_j = sire_idx[fi];
                        let k = subpop_of[s_j] as usize;
                        if row_rare[k] == 0 {
                            continue;
                        }
                        let maf = subpop_mafs[r * n_subpop + k];
                        let sire = if homo {
                            sim_draw_homo(maf, &mut rr)
                        } else {
                            sim_draw_hwe(maf, &mut rr)
                        };
                        let dam = if homo {
                            sim_draw_homo(maf, &mut rr)
                        } else {
                            sim_draw_hwe(maf, &mut rr)
                        };
                        row[s_j] = sire;
                        row[dam_idx[fi]] = dam;
                        for grp in child_groups.iter() {
                            let child = if homo {
                                if rr.random::<f32>() < 0.5 {
                                    sire
                                } else {
                                    dam
                                }
                            } else {
                                let pat = (rr.random::<f32>() * 2.0) < (sire as f32);
                                let mat = (rr.random::<f32>() * 2.0) < (dam as f32);
                                (pat as i8) + (mat as i8)
                            };
                            row[grp[fi]] = child;
                        }
                    }
                }
                if n_unrelated > 0 {
                    // Geometric-skip over unrelated individuals when single subpop, or per-subpop check.
                    if n_subpop == 1 {
                        let p = subpop_mafs[r] as f64;
                        let mut st = sim_row_seed(
                            row_seed_base ^ 0x5241_5245_554E_5231_u64,
                            base_row_idx + r,
                        );
                        if homo {
                            let mut ui = geometric_skip_sm(p, &mut st);
                            while ui < n_unrelated {
                                row[unrelated_idx[ui]] = 2;
                                ui = ui
                                    .saturating_add(1)
                                    .saturating_add(geometric_skip_sm(p, &mut st));
                            }
                        } else {
                            // Two independent allele draws with prob p each.
                            for _ in 0..2 {
                                let mut ui = geometric_skip_sm(p, &mut st);
                                while ui < n_unrelated {
                                    row[unrelated_idx[ui]] += 1;
                                    ui = ui
                                        .saturating_add(1)
                                        .saturating_add(geometric_skip_sm(p, &mut st));
                                }
                            }
                        }
                    } else {
                        for &idx in unrelated_idx.iter() {
                            let k = subpop_of[idx] as usize;
                            if row_rare[k] == 0 {
                                continue;
                            }
                            let maf = subpop_mafs[r * n_subpop + k];
                            row[idx] = if homo {
                                sim_draw_homo(maf, &mut rr)
                            } else {
                                sim_draw_hwe(maf, &mut rr)
                            };
                        }
                    }
                }
            });
        }

        inject_missingness(&mut data, nidv, base_row_idx, missing_rate, row_seed_base);
        let sites = build_sites(base_row_idx, m, n_chrom, snps_per_chrom, bp_step);
        Ok((data, sites))
    }
}

#[pyclass]
pub struct SimChunkGenerator {
    nsnp: usize,
    nidv: usize,
    chunk_size: usize,
    maf_low: f32,
    maf_high: f32,
    maf_dist: MafDist,
    ld_decay: f32,
    n_chrom: usize,
    snps_per_chrom: usize,
    bp_step: usize,
    n_subpop: usize,
    fst: f32,
    missing_rate: f32,
    homo: bool,
    n_done: usize,
    mafs_rng: StdRng,
    row_seed_base: u64,
    n_families: usize,
    n_unrelated: usize,
    sire_idx: Vec<usize>,
    dam_idx: Vec<usize>,
    child_groups: Vec<Vec<usize>>,
    unrelated_idx: Vec<usize>,
    subpop_of: Vec<u16>,
    ld_state: Option<LdMosaicState>,
}

#[pyclass]
pub struct SimTraitAccumulator {
    beta_rng: StdRng,
    beta_sd: f32,
}

#[pyclass]
pub struct SimEngine {
    chunk: SimChunkGenerator,
    trait_acc: SimTraitAccumulator,
}

impl SimChunkGenerator {
    fn next_chunk_inner(&mut self) -> Result<Option<(Vec<i8>, Vec<SiteInfo>, usize)>, String> {
        if self.n_done >= self.nsnp {
            return Ok(None);
        }
        let m = std::cmp::min(self.chunk_size, self.nsnp - self.n_done);
        let mut mafs = vec![0.0_f32; m];
        for maf in mafs.iter_mut() {
            *maf = sample_maf(
                self.maf_dist,
                self.maf_low,
                self.maf_high,
                &mut self.mafs_rng,
            );
        }
        let base_row_idx = self.n_done;

        let (data, sites) = if let Some(ld_state) = self.ld_state.as_mut() {
            ld_state.generate_chunk(
                &mafs,
                base_row_idx,
                self.nidv,
                self.n_families,
                self.n_unrelated,
                &self.sire_idx,
                &self.dam_idx,
                &self.child_groups,
                &self.unrelated_idx,
                &self.subpop_of,
                self.n_subpop,
                self.fst,
                self.ld_decay,
                self.homo,
                self.missing_rate,
                self.n_chrom,
                self.snps_per_chrom,
                self.bp_step,
                self.row_seed_base,
            )?
        } else {
            sim_generate_chunk_iid(
                &mafs,
                base_row_idx,
                self.nidv,
                self.n_families,
                self.n_unrelated,
                &self.sire_idx,
                &self.dam_idx,
                &self.child_groups,
                &self.unrelated_idx,
                &self.subpop_of,
                self.n_subpop,
                self.fst,
                self.homo,
                self.missing_rate,
                self.n_chrom,
                self.snps_per_chrom,
                self.bp_step,
                self.row_seed_base,
            )?
        };

        self.n_done += m;
        Ok(Some((data, sites, m)))
    }
}

#[pymethods]
impl SimChunkGenerator {
    #[new]
    #[pyo3(signature = (
        nsnp,
        nidv,
        chunk_size=50_000,
        maf_low=0.02_f32,
        maf_high=0.45_f32,
        seed=1_u64,
        homo=false,
        sire_idx=Vec::new(),
        dam_idx=Vec::new(),
        child_groups=Vec::new(),
        unrelated_idx=Vec::new(),
        maf_dist="uniform",
        ld_decay=0.0_f32,
        n_chrom=1,
        bp_step=1,
        n_subpop=1,
        fst=0.0_f32,
        missing_rate=0.0_f32
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        nsnp: usize,
        nidv: usize,
        chunk_size: usize,
        maf_low: f32,
        maf_high: f32,
        seed: u64,
        homo: bool,
        sire_idx: Vec<usize>,
        dam_idx: Vec<usize>,
        child_groups: Vec<Vec<usize>>,
        unrelated_idx: Vec<usize>,
        maf_dist: &str,
        ld_decay: f32,
        n_chrom: usize,
        bp_step: usize,
        n_subpop: usize,
        fst: f32,
        missing_rate: f32,
    ) -> PyResult<Self> {
        if nsnp == 0 || nidv == 0 {
            return Err(PyValueError::new_err("nsnp and nidv must be > 0"));
        }
        if chunk_size == 0 {
            return Err(PyValueError::new_err("chunk_size must be > 0"));
        }
        if !(maf_low > 0.0_f32 && maf_low < maf_high && maf_high <= 0.5_f32) {
            return Err(PyValueError::new_err(
                "maf bounds must satisfy 0 < maf_low < maf_high <= 0.5",
            ));
        }
        let maf_dist_parsed = MafDist::parse(maf_dist).map_err(PyValueError::new_err)?;
        if !ld_decay.is_finite() || ld_decay < 0.0 {
            return Err(PyValueError::new_err("ld_decay must be finite and >= 0"));
        }
        if n_chrom == 0 {
            return Err(PyValueError::new_err("n_chrom must be >= 1"));
        }
        if bp_step == 0 {
            return Err(PyValueError::new_err("bp_step must be >= 1"));
        }
        if n_subpop == 0 || n_subpop > 1024 {
            return Err(PyValueError::new_err("n_subpop must be in 1..=1024"));
        }
        if !fst.is_finite() || !(0.0_f32..0.99_f32).contains(&fst) {
            return Err(PyValueError::new_err("fst must be in [0, 0.99)"));
        }
        if !missing_rate.is_finite() || !(0.0_f32..0.95_f32).contains(&missing_rate) {
            return Err(PyValueError::new_err("missing_rate must be in [0, 0.95)"));
        }
        if sire_idx.len() != dam_idx.len() {
            return Err(PyValueError::new_err(
                "sire_idx and dam_idx length mismatch",
            ));
        }

        let n_families = sire_idx.len();
        let n_family_samples = if n_families == 0 {
            0
        } else {
            2 * n_families + child_groups.len() * n_families
        };

        let mut seen = vec![false; nidv];
        let mut mark_seen = |idx: usize, label: &str| -> PyResult<()> {
            if idx >= nidv {
                return Err(PyValueError::new_err(format!(
                    "{label} index out of range: {idx} >= {nidv}"
                )));
            }
            if seen[idx] {
                return Err(PyValueError::new_err(format!(
                    "duplicate sample index {idx} in {label}"
                )));
            }
            seen[idx] = true;
            Ok(())
        };

        for &idx in sire_idx.iter() {
            mark_seen(idx, "sire")?;
        }
        for &idx in dam_idx.iter() {
            mark_seen(idx, "dam")?;
        }
        for (gi, grp) in child_groups.iter().enumerate() {
            if grp.len() != n_families {
                return Err(PyValueError::new_err(format!(
                    "child_groups[{gi}] length mismatch: got {}, expected {}",
                    grp.len(),
                    n_families
                )));
            }
            for &idx in grp.iter() {
                mark_seen(idx, "child")?;
            }
        }

        let unrelated_idx_use = if unrelated_idx.is_empty() {
            (n_family_samples..nidv).collect::<Vec<usize>>()
        } else {
            unrelated_idx
        };
        for &idx in unrelated_idx_use.iter() {
            mark_seen(idx, "unrelated")?;
        }
        let n_unrelated = unrelated_idx_use.len();

        let mut subpop_of = vec![0u16; nidv];
        if n_subpop > 1 {
            if n_families > 0 {
                for fi in 0..n_families {
                    let k = ((fi * n_subpop) / n_families).min(n_subpop - 1) as u16;
                    subpop_of[sire_idx[fi]] = k;
                    subpop_of[dam_idx[fi]] = k;
                    for grp in child_groups.iter() {
                        subpop_of[grp[fi]] = k;
                    }
                }
            }
            if n_unrelated > 0 {
                for (ui, &idx) in unrelated_idx_use.iter().enumerate() {
                    let k = ((ui * n_subpop) / n_unrelated).min(n_subpop - 1) as u16;
                    subpop_of[idx] = k;
                }
            }
        }

        let snps_per_chrom = nsnp.div_ceil(n_chrom).max(1);
        let ld_state = if ld_decay > 0.0 {
            Some(LdMosaicState::new(
                n_subpop,
                n_families,
                child_groups.len(),
                n_unrelated,
                ld_decay,
                seed,
            ))
        } else {
            None
        };

        Ok(Self {
            nsnp,
            nidv,
            chunk_size,
            maf_low,
            maf_high,
            maf_dist: maf_dist_parsed,
            ld_decay,
            n_chrom,
            snps_per_chrom,
            bp_step,
            n_subpop,
            fst,
            missing_rate,
            homo,
            n_done: 0,
            mafs_rng: StdRng::seed_from_u64(seed),
            row_seed_base: seed ^ 0xA5A5_5A5A_D3C1_BA7E_u64,
            n_families,
            n_unrelated,
            sire_idx,
            dam_idx,
            child_groups,
            unrelated_idx: unrelated_idx_use,
            subpop_of,
            ld_state,
        })
    }

    #[getter]
    fn n_samples(&self) -> usize {
        self.nidv
    }

    #[getter]
    fn n_snps(&self) -> usize {
        self.nsnp
    }

    #[getter]
    fn generated_snps(&self) -> usize {
        self.n_done
    }

    fn next_chunk<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyArray2<i8>>, Vec<SiteInfo>)>> {
        let nidv = self.nidv;
        let res = py
            .detach(|| self.next_chunk_inner())
            .map_err(PyRuntimeError::new_err)?;
        let Some((data, sites, m)) = res else {
            return Ok(None);
        };
        let arr = Array2::from_shape_vec((m, nidv), data)
            .map_err(|e| PyRuntimeError::new_err(format!("sim chunk shape error: {e}")))?;
        let out = PyArray2::from_owned_array(py, arr).into_bound();
        Ok(Some((out, sites)))
    }
}

#[pymethods]
impl SimTraitAccumulator {
    #[new]
    #[pyo3(signature = (seed=1_u64, beta_sd=0.0_f32))]
    fn new(seed: u64, beta_sd: f32) -> PyResult<Self> {
        if !beta_sd.is_finite() || beta_sd < 0.0 {
            return Err(PyValueError::new_err("beta_sd must be finite and >= 0"));
        }
        Ok(Self {
            beta_rng: StdRng::seed_from_u64(seed),
            beta_sd,
        })
    }

    #[getter]
    fn beta_sd(&self) -> f32 {
        self.beta_sd
    }

    fn set_beta_sd(&mut self, beta_sd: f32) -> PyResult<()> {
        if !beta_sd.is_finite() || beta_sd < 0.0 {
            return Err(PyValueError::new_err("beta_sd must be finite and >= 0"));
        }
        self.beta_sd = beta_sd;
        Ok(())
    }

    fn reset_seed(&mut self, seed: u64) {
        self.beta_rng = StdRng::seed_from_u64(seed);
    }

    fn accumulate_chunk<'py>(
        &mut self,
        py: Python<'py>,
        mut y: PyReadwriteArray1<'py, f32>,
        g: PyReadonlyArray2<'py, i8>,
    ) -> PyResult<()> {
        let y_slice = y
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("y must be contiguous float32 1D"))?;
        let g_view = g.as_array();
        if g_view.ndim() != 2 {
            return Err(PyValueError::new_err("g must be a 2D int8 array"));
        }
        let m = g_view.shape()[0];
        let n = g_view.shape()[1];
        if y_slice.len() != n {
            return Err(PyValueError::new_err(format!(
                "y length mismatch: got {}, expected {}",
                y_slice.len(),
                n
            )));
        }
        if m == 0 || n == 0 || self.beta_sd <= 0.0 {
            return Ok(());
        }

        let beta = sim_generate_beta(&mut self.beta_rng, self.beta_sd, m);

        let g_owned;
        let g_data: &[i8] = if g_view.is_standard_layout() {
            g_view
                .as_slice()
                .ok_or_else(|| PyValueError::new_err("g must be C-contiguous or castable"))?
        } else {
            g_owned = crate::stats_common::copy_array_standard_layout(&g_view);
            &g_owned
        };

        py.detach(|| sim_apply_trait_to_y(y_slice, g_data, &beta, n));
        Ok(())
    }
}

#[pymethods]
impl SimEngine {
    #[new]
    #[pyo3(signature = (
        nsnp,
        nidv,
        chunk_size=50_000,
        maf_low=0.02_f32,
        maf_high=0.45_f32,
        seed=1_u64,
        homo=false,
        sire_idx=Vec::new(),
        dam_idx=Vec::new(),
        child_groups=Vec::new(),
        unrelated_idx=Vec::new(),
        beta_seed=1_u64,
        beta_sd=0.0_f32,
        maf_dist="uniform",
        ld_decay=0.0_f32,
        n_chrom=1,
        bp_step=1,
        n_subpop=1,
        fst=0.0_f32,
        missing_rate=0.0_f32
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        nsnp: usize,
        nidv: usize,
        chunk_size: usize,
        maf_low: f32,
        maf_high: f32,
        seed: u64,
        homo: bool,
        sire_idx: Vec<usize>,
        dam_idx: Vec<usize>,
        child_groups: Vec<Vec<usize>>,
        unrelated_idx: Vec<usize>,
        beta_seed: u64,
        beta_sd: f32,
        maf_dist: &str,
        ld_decay: f32,
        n_chrom: usize,
        bp_step: usize,
        n_subpop: usize,
        fst: f32,
        missing_rate: f32,
    ) -> PyResult<Self> {
        let chunk = SimChunkGenerator::new(
            nsnp,
            nidv,
            chunk_size,
            maf_low,
            maf_high,
            seed,
            homo,
            sire_idx,
            dam_idx,
            child_groups,
            unrelated_idx,
            maf_dist,
            ld_decay,
            n_chrom,
            bp_step,
            n_subpop,
            fst,
            missing_rate,
        )?;
        let trait_acc = SimTraitAccumulator::new(beta_seed, beta_sd)?;
        Ok(Self { chunk, trait_acc })
    }

    #[getter]
    fn n_samples(&self) -> usize {
        self.chunk.nidv
    }

    #[getter]
    fn n_snps(&self) -> usize {
        self.chunk.nsnp
    }

    #[getter]
    fn generated_snps(&self) -> usize {
        self.chunk.n_done
    }

    fn set_beta_sd(&mut self, beta_sd: f32) -> PyResult<()> {
        self.trait_acc.set_beta_sd(beta_sd)
    }

    fn reset_beta_seed(&mut self, seed: u64) {
        self.trait_acc.reset_seed(seed);
    }

    fn next_chunk<'py>(
        &mut self,
        py: Python<'py>,
        mut y: PyReadwriteArray1<'py, f32>,
    ) -> PyResult<Option<(Bound<'py, PyArray2<i8>>, Vec<SiteInfo>)>> {
        if self.chunk.n_done >= self.chunk.nsnp {
            return Ok(None);
        }
        let y_slice = y
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("y must be contiguous float32 1D"))?;
        if y_slice.len() != self.chunk.nidv {
            return Err(PyValueError::new_err(format!(
                "y length mismatch: got {}, expected {}",
                y_slice.len(),
                self.chunk.nidv
            )));
        }

        let nidv = self.chunk.nidv;
        let chunk_ref = &mut self.chunk;
        let beta_rng = &mut self.trait_acc.beta_rng;
        let beta_sd = self.trait_acc.beta_sd;

        let res = py
            .detach(
                || -> Result<Option<(Vec<i8>, Vec<SiteInfo>, usize)>, String> {
                    let Some((data, sites, m)) = chunk_ref.next_chunk_inner()? else {
                        return Ok(None);
                    };
                    let beta = sim_generate_beta(beta_rng, beta_sd, m);
                    sim_apply_trait_to_y(y_slice, &data, &beta, nidv);
                    Ok(Some((data, sites, m)))
                },
            )
            .map_err(PyRuntimeError::new_err)?;
        let Some((data, sites, m)) = res else {
            return Ok(None);
        };
        let arr = Array2::from_shape_vec((m, nidv), data)
            .map_err(|e| PyRuntimeError::new_err(format!("sim chunk shape error: {e}")))?;
        let out = PyArray2::from_owned_array(py, arr).into_bound();
        Ok(Some((out, sites)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pearson_r2(a: &[i8], b: &[i8]) -> f64 {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        let mut n = 0.0;
        for (&x, &y) in a.iter().zip(b.iter()) {
            if x < 0 || y < 0 {
                continue;
            }
            let xf = x as f64;
            let yf = y as f64;
            sx += xf;
            sy += yf;
            sxx += xf * xf;
            syy += yf * yf;
            sxy += xf * yf;
            n += 1.0;
        }
        if n < 3.0 {
            return 0.0;
        }
        let vx = sxx - sx * sx / n;
        let vy = syy - sy * sy / n;
        if vx <= 1e-12 || vy <= 1e-12 {
            return 0.0;
        }
        let cov = sxy - sx * sy / n;
        (cov * cov) / (vx * vy)
    }

    #[test]
    fn inv_norm_cdf_matches_known_quantiles() {
        assert!((inv_norm_cdf(0.5)).abs() < 1e-9);
        assert!((inv_norm_cdf(0.975) - 1.95996398454).abs() < 1e-6);
        assert!((inv_norm_cdf(0.025) + 1.95996398454).abs() < 1e-6);
        assert!((inv_norm_cdf(0.999) - 3.09023230617).abs() < 1e-6);
    }

    #[test]
    fn ld_mosaic_produces_strong_local_ld_and_decay() {
        let mut gen = SimChunkGenerator::new(
            200,
            400,
            200,
            0.25,
            0.35,
            42,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            "uniform",
            40.0,
            2,
            1000,
            1,
            0.0,
            0.0,
        )
        .unwrap();
        let (data, sites, m) = gen.next_chunk_inner().unwrap().unwrap();
        assert_eq!(m, 200);
        assert_eq!(sites[0].chrom, "1");
        assert_eq!(sites[100].chrom, "2");

        let mut adj_r2 = 0.0;
        let mut adj_cnt = 0;
        let mut cross_chr_r2 = 0.0;
        for r in 0..99 {
            let a = &data[r * 400..(r + 1) * 400];
            let b = &data[(r + 1) * 400..(r + 2) * 400];
            adj_r2 += pearson_r2(a, b);
            adj_cnt += 1;
        }
        for r in 0..50 {
            let a = &data[r * 400..(r + 1) * 400];
            let b = &data[(100 + r) * 400..(101 + r) * 400];
            cross_chr_r2 += pearson_r2(a, b);
        }
        let mean_adj = adj_r2 / (adj_cnt as f64);
        let mean_cross = cross_chr_r2 / 50.0;
        assert!(
            mean_adj > 0.5,
            "expected strong adjacent LD r2, got {mean_adj}"
        );
        assert!(
            mean_cross < 0.05,
            "expected near-zero cross-chrom r2, got {mean_cross}"
        );
    }

    #[test]
    fn sfs_and_missingness_and_subpop_work() {
        let mut gen = SimChunkGenerator::new(
            400,
            300,
            150,
            0.005,
            0.5,
            7,
            true,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            "sfs",
            20.0,
            4,
            500,
            3,
            0.15,
            0.05,
        )
        .unwrap();
        let mut total_rows = 0usize;
        let mut n_miss = 0usize;
        let mut n_het = 0usize;
        while let Some((data, _sites, m)) = gen.next_chunk_inner().unwrap() {
            total_rows += m;
            for &v in data.iter() {
                if v < 0 {
                    n_miss += 1;
                } else if v == 1 {
                    n_het += 1;
                }
            }
        }
        assert_eq!(total_rows, 400);
        assert_eq!(n_het, 0, "homo mode should never emit heterozygotes");
        let miss_frac = (n_miss as f64) / ((400 * 300) as f64);
        assert!(
            (miss_frac - 0.05).abs() < 0.015,
            "missingness {miss_frac} too far from 0.05"
        );
    }
}
