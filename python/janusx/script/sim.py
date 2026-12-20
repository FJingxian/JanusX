import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np

from ._common.config_render import emit_cli_config_and_log
from ._common.log import get_log_path, setup_logging
from ._common.reporting import (
    Column,
    RunReporter,
    build_rss_stats,
    get_process_rss_bytes,
)
from janusx.gfreader import SiteInfo
from janusx.gfreader.gfreader import (
    HmpStreamWriter,
    PgenStreamWriter,
    PlinkStreamWriter,
    VcfStreamWriter,
    _infer_format_from_out,
    _to_i8_snp_major,
)
try:
    from janusx import janusx as _jxrs
except Exception:
    _jxrs = None

DEFAULT_MAF_LOW = 0.005
DEFAULT_MAF_HIGH = 0.50
AUTO_CHUNK_MEM_MB = 512
AUTO_FAMILY_FRAC = 0.80
AUTO_FAMILY_SIZE = 4
PY_FOUNDERS_PER_SUBPOP = 256

SIM_PRESETS: Dict[str, Dict[str, object]] = {
    "custom": {
        "maf_dist": "sfs",
        "maf_low": 0.005,
        "maf_high": 0.50,
        "ld_decay": 25.0,
        "n_chrom": 10,
        "bp_step": 1000,
        "n_subpop": 1,
        "fst": 0.0,
        "missing_rate": 0.0,
        "homo": False,
        "fmt": "plink",
    },
    "maize": {
        "maf_dist": "sfs",
        "maf_low": 0.001,
        "maf_high": 0.50,
        "ld_decay": 40.0,
        "n_chrom": 10,
        "bp_step": 100,
        "n_subpop": 3,
        "fst": 0.12,
        "missing_rate": 0.02,
        "homo": True,
        "fmt": "plink",
    },
    "biobank": {
        "maf_dist": "sfs",
        "maf_low": 0.005,
        "maf_high": 0.50,
        "ld_decay": 30.0,
        "n_chrom": 22,
        "bp_step": 5000,
        "n_subpop": 3,
        "fst": 0.05,
        "missing_rate": 0.01,
        "homo": False,
        "fmt": "plink",
    },
    "wgs": {
        "maf_dist": "sfs",
        "maf_low": 0.001,
        "maf_high": 0.50,
        "ld_decay": 50.0,
        "n_chrom": 22,
        "bp_step": 100,
        "n_subpop": 1,
        "fst": 0.0,
        "missing_rate": 0.01,
        "homo": False,
        "fmt": "plink",
    },
    "iid": {
        "maf_dist": "uniform",
        "maf_low": 0.02,
        "maf_high": 0.45,
        "ld_decay": 0.0,
        "n_chrom": 1,
        "bp_step": 1,
        "n_subpop": 1,
        "fst": 0.0,
        "missing_rate": 0.0,
        "homo": False,
        "fmt": "plink",
    },
}


@dataclass
class FamilyLayout:
    structure: str
    family_size: int
    n_families: int
    n_family_samples: int
    n_unrelated: int
    sire_idx: np.ndarray
    dam_idx: np.ndarray
    child_groups: List[np.ndarray]
    unrelated_idx: np.ndarray


def _auto_chunk_size(n_individuals: int) -> int:
    """
    Infer a safer chunk size from sample size.

    Approximation uses ~10 bytes per genotype entry to account for transient arrays.
    """
    if n_individuals <= 0:
        raise ValueError("n_individuals must be positive.")
    per_entry_bytes = 10
    budget = int(AUTO_CHUNK_MEM_MB) * 1024 * 1024
    guess = max(256, budget // max(1, n_individuals * per_entry_bytes))
    return int(max(256, min(50_000, guess)))


def _normalize_maf_dist(maf_dist: str) -> str:
    norm = str(maf_dist).strip().lower()
    if norm in {"uniform", "unif"}:
        return "uniform"
    if norm in {"sfs", "log_uniform", "log-uniform", "neutral"}:
        return "sfs"
    if norm in {"beta", "rare"}:
        return "beta"
    raise ValueError(f"maf_dist must be one of: sfs, uniform, beta (got {maf_dist!r})")


def _expected_genotype_variance(
    maf_dist: str,
    maf_low: float,
    maf_high: float,
    homo: bool,
    missing_rate: float = 0.0,
) -> float:
    """
    Analytical E[Var(g)] per SNP for calibrating polygenic effect beta_sd to target PVE.
    """
    a = float(maf_low)
    b = float(maf_high)
    dist = _normalize_maf_dist(maf_dist)
    if dist == "uniform":
        ep = 0.5 * (a + b)
        ep2 = (a * a + a * b + b * b) / 3.0
    elif dist == "sfs":
        ln_ratio = math.log(b / a)
        ep = (b - a) / ln_ratio
        ep2 = (b * b - a * a) / (2.0 * ln_ratio)
    else:
        # Beta(0.4, 1.8) mapped linearly to [a, b]
        alpha, beta = 0.4, 1.8
        s = alpha + beta
        eb = alpha / s
        vb = (alpha * beta) / (s * s * (s + 1.0))
        ep = a + (b - a) * eb
        vp = ((b - a) ** 2) * vb
        ep2 = vp + ep * ep
    ep1mp = max(1e-6, ep - ep2)
    scale = 4.0 if bool(homo) else 2.0
    obs_frac = max(0.05, 1.0 - float(missing_rate))
    return scale * ep1mp * obs_frac


def _inv_norm_cdf_np(p: np.ndarray) -> np.ndarray:
    """Vectorized Acklam inverse standard normal CDF (no SciPy required)."""
    a = np.array([
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ], dtype=np.float64)
    b = np.array([
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ], dtype=np.float64)
    c = np.array([
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ], dtype=np.float64)
    d = np.array([
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ], dtype=np.float64)

    p_clamped = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    out = np.empty_like(p_clamped)
    p_low = 0.02425
    p_high = 1.0 - p_low

    m_low = p_clamped < p_low
    if np.any(m_low):
        q = np.sqrt(-2.0 * np.log(p_clamped[m_low]))
        out[m_low] = (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )

    m_mid = (~m_low) & (p_clamped <= p_high)
    if np.any(m_mid):
        q = p_clamped[m_mid] - 0.5
        r = q * q
        out[m_mid] = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )

    m_high = p_clamped > p_high
    if np.any(m_high):
        q = np.sqrt(-2.0 * np.log(1.0 - p_clamped[m_high]))
        out[m_high] = -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    return out


def _sample_mafs_np(
    m: int,
    maf_dist: str,
    maf_low: float,
    maf_high: float,
    rng: np.random.Generator,
) -> np.ndarray:
    dist = _normalize_maf_dist(maf_dist)
    if dist == "uniform":
        return rng.uniform(maf_low, maf_high, size=m).astype(np.float32)
    if dist == "sfs":
        u = rng.random(m, dtype=np.float64)
        p = maf_low * np.power(maf_high / maf_low, u)
        return np.clip(p, maf_low, maf_high).astype(np.float32)
    b = rng.beta(0.4, 1.8, size=m)
    p = maf_low + (maf_high - maf_low) * b
    return np.clip(p, maf_low, maf_high).astype(np.float32)


def _sample_subpop_mafs_np(
    mafs: np.ndarray,
    n_subpop: int,
    fst: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return (m, n_subpop) float32 subpopulation allele frequencies via Balding-Nichols."""
    m = int(mafs.shape[0])
    if n_subpop <= 1 or fst <= 0.0:
        return np.repeat(mafs[:, None], max(1, n_subpop), axis=1).astype(np.float32, copy=False)
    p64 = np.clip(mafs.astype(np.float64), 1e-5, 1.0 - 1e-5)[:, None]
    c = (1.0 - float(fst)) / float(fst)
    alpha = np.maximum(1e-3, p64 * c)
    beta = np.maximum(1e-3, (1.0 - p64) * c)
    sp = rng.beta(np.broadcast_to(alpha, (m, n_subpop)), np.broadcast_to(beta, (m, n_subpop)))
    return np.clip(sp, 1e-5, 1.0 - 1e-5).astype(np.float32)


def _build_sites_py(
    base_row_idx: int,
    m: int,
    n_chrom: int,
    snps_per_chrom: int,
    bp_step: int,
) -> list[SiteInfo]:
    if n_chrom == 1 and bp_step == 1:
        return [SiteInfo("1", int(i), "A", "T") for i in range(base_row_idx, base_row_idx + m)]
    sites: list[SiteInfo] = []
    for i in range(m):
        global_r = base_row_idx + i
        chrom = min(global_r // snps_per_chrom, n_chrom - 1) + 1
        local = global_r % snps_per_chrom
        pos = min((local + 1) * bp_step, 2_147_483_647)
        sites.append(SiteInfo(str(chrom), int(pos), "A", "T"))
    return sites


def _assign_subpop_py(nidv: int, layout: FamilyLayout, n_subpop: int) -> np.ndarray:
    subpop_of = np.zeros(nidv, dtype=np.int32)
    if n_subpop <= 1:
        return subpop_of
    if layout.n_families > 0:
        for fi in range(layout.n_families):
            k = min((fi * n_subpop) // layout.n_families, n_subpop - 1)
            subpop_of[layout.sire_idx[fi]] = k
            subpop_of[layout.dam_idx[fi]] = k
            for cg in layout.child_groups:
                subpop_of[cg[fi]] = k
    if layout.n_unrelated > 0:
        for ui, idx in enumerate(layout.unrelated_idx.tolist()):
            subpop_of[idx] = min((ui * n_subpop) // layout.n_unrelated, n_subpop - 1)
    return subpop_of


def _draw_hwe_genotypes(mafs: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """
    Draw unrelated diploid genotypes under HWE.
    Returns matrix of shape (m_snps, n_samples), dtype int8 in {0,1,2}.
    """
    m = int(mafs.shape[0])
    if n_samples <= 0:
        return np.empty((m, 0), dtype=np.int8)

    u = rng.random((m, n_samples), dtype=np.float32)
    p0 = (1.0 - mafs) ** 2
    p1 = p0 + 2.0 * mafs * (1.0 - mafs)

    g = np.empty((m, n_samples), dtype=np.int8)
    g[u < p0[:, None]] = 0
    mid = (u >= p0[:, None]) & (u < p1[:, None])
    g[mid] = 1
    g[u >= p1[:, None]] = 2
    return g


def _draw_homo_genotypes(mafs: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """
    Draw diploid genotypes constrained to pure homozygotes only.
    Returns matrix of shape (m_snps, n_samples), dtype int8 in {0,2}.
    """
    m = int(mafs.shape[0])
    if n_samples <= 0:
        return np.empty((m, 0), dtype=np.int8)

    u = rng.random((m, n_samples), dtype=np.float32)
    g = np.zeros((m, n_samples), dtype=np.int8)
    g[u < mafs[:, None]] = 2
    return g


def _build_family_layout(
    n_individuals: int,
    structure: str,
    family_frac: float,
    family_size: int,
) -> FamilyLayout:
    structure_norm = str(structure).strip().lower()
    if structure_norm not in {"unrelated", "family", "mixed"}:
        raise ValueError("structure must be one of: unrelated, family, mixed")
    if family_size < 3:
        raise ValueError("family_size must be >= 3 (two parents + >=1 offspring).")

    if structure_norm == "unrelated":
        n_family_samples = 0
    elif structure_norm == "family":
        n_family_samples = n_individuals
    else:
        ff = max(0.0, min(1.0, float(family_frac)))
        n_family_samples = int(round(n_individuals * ff))

    n_family_samples = (n_family_samples // family_size) * family_size
    n_families = n_family_samples // family_size
    n_unrelated = n_individuals - n_family_samples

    if n_families > 0:
        fam = np.arange(n_family_samples, dtype=np.int32).reshape(n_families, family_size)
        sire_idx = fam[:, 0]
        dam_idx = fam[:, 1]
        child_groups = [fam[:, i] for i in range(2, family_size)]
    else:
        sire_idx = np.empty((0,), dtype=np.int32)
        dam_idx = np.empty((0,), dtype=np.int32)
        child_groups = []

    unrelated_idx = np.arange(n_family_samples, n_individuals, dtype=np.int32)
    return FamilyLayout(
        structure=structure_norm,
        family_size=int(family_size),
        n_families=int(n_families),
        n_family_samples=int(n_family_samples),
        n_unrelated=int(n_unrelated),
        sire_idx=sire_idx,
        dam_idx=dam_idx,
        child_groups=child_groups,
        unrelated_idx=unrelated_idx,
    )


def _simulate_chunks_python(
    nsnp: int,
    nidv: int,
    chunk_size: int = 50_000,
    maf_low: float = DEFAULT_MAF_LOW,
    maf_high: float = DEFAULT_MAF_HIGH,
    seed: int = 1,
    layout: Optional[FamilyLayout] = None,
    homo: bool = False,
    maf_dist: str = "uniform",
    ld_decay: float = 0.0,
    n_chrom: int = 1,
    bp_step: int = 1,
    n_subpop: int = 1,
    fst: float = 0.0,
    missing_rate: float = 0.0,
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    rng = np.random.default_rng(seed)
    n_done = 0
    layout = layout or _build_family_layout(nidv, "unrelated", 0.0, 4)
    draw_genotypes = _draw_homo_genotypes if bool(homo) else _draw_hwe_genotypes
    n_chrom = max(1, int(n_chrom))
    bp_step = max(1, int(bp_step))
    snps_per_chrom = max(1, (nsnp + n_chrom - 1) // n_chrom)
    n_subpop = max(1, int(n_subpop))
    fst = float(fst)
    ld_decay = float(ld_decay)
    missing_rate = float(missing_rate)
    subpop_of = _assign_subpop_py(nidv, layout, n_subpop)

    # Persistent LD mosaic state across chunks when ld_decay > 0.
    use_ld = ld_decay > 0.0
    if use_ld:
        rho = math.exp(-1.0 / max(1e-6, ld_decay))
        innov = math.sqrt(max(0.0, 1.0 - rho * rho))
        p_rec = min(0.5, max(1e-6, 1.0 / (5.0 * max(1.0, ld_decay))))
        founder_z = np.zeros((n_subpop, PY_FOUNDERS_PER_SUBPOP), dtype=np.float32)
        unrel_h0 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_unrelated, dtype=np.int32)
        unrel_h1 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_unrelated, dtype=np.int32)
        unrel_sp = subpop_of[layout.unrelated_idx] if layout.n_unrelated > 0 else np.empty((0,), dtype=np.int32)
        sire_h0 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_families, dtype=np.int32)
        sire_h1 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_families, dtype=np.int32)
        dam_h0 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_families, dtype=np.int32)
        dam_h1 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_families, dtype=np.int32)
        fam_sp = subpop_of[layout.sire_idx] if layout.n_families > 0 else np.empty((0,), dtype=np.int32)
        n_children = len(layout.child_groups)
        child_pat = [rng.integers(0, 2, size=layout.n_families, dtype=np.int8) for _ in range(n_children)]
        child_mat = [rng.integers(0, 2, size=layout.n_families, dtype=np.int8) for _ in range(n_children)]

    while n_done < nsnp:
        m = min(chunk_size, nsnp - n_done)
        mafs = _sample_mafs_np(m, maf_dist, maf_low, maf_high, rng)
        sp_mafs = _sample_subpop_mafs_np(mafs, n_subpop, fst, rng)
        g = np.zeros((m, nidv), dtype=np.int8)

        if not use_ld:
            for k in range(n_subpop):
                p_k = sp_mafs[:, k]
                if layout.n_families > 0:
                    f_mask = subpop_of[layout.sire_idx] == k
                    if np.any(f_mask):
                        nf = int(np.sum(f_mask))
                        founders = draw_genotypes(p_k, nf * 2, rng)
                        sires = founders[:, 0::2]
                        dams = founders[:, 1::2]
                        g[:, layout.sire_idx[f_mask]] = sires
                        g[:, layout.dam_idx[f_mask]] = dams
                        for child_idx in layout.child_groups:
                            if bool(homo):
                                pick_sire = rng.random((m, nf), dtype=np.float32) < 0.5
                                g[:, child_idx[f_mask]] = np.where(pick_sire, sires, dams).astype(np.int8, copy=False)
                            else:
                                pat = (rng.random((m, nf), dtype=np.float32) * 2.0) < sires
                                mat = (rng.random((m, nf), dtype=np.float32) * 2.0) < dams
                                g[:, child_idx[f_mask]] = pat.astype(np.int8) + mat.astype(np.int8)
                if layout.n_unrelated > 0:
                    u_mask = subpop_of[layout.unrelated_idx] == k
                    if np.any(u_mask):
                        nu = int(np.sum(u_mask))
                        g[:, layout.unrelated_idx[u_mask]] = draw_genotypes(p_k, nu, rng)
        else:
            # Evolve AR(1) founder haplotypes row-by-row within chunk.
            thr_mat = _inv_norm_cdf_np(1.0 - sp_mafs).astype(np.float32)
            rare_mask = (sp_mafs * float(PY_FOUNDERS_PER_SUBPOP)) < 1.5
            for r in range(m):
                global_r = n_done + r
                new_chrom = (global_r == 0) or (n_chrom > 1 and (global_r % snps_per_chrom == 0))
                if new_chrom:
                    founder_z = rng.standard_normal((n_subpop, PY_FOUNDERS_PER_SUBPOP)).astype(np.float32)
                    if global_r > 0:
                        if layout.n_unrelated > 0:
                            unrel_h0 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_unrelated, dtype=np.int32)
                            if not homo:
                                unrel_h1 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_unrelated, dtype=np.int32)
                        if layout.n_families > 0:
                            sire_h0 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_families, dtype=np.int32)
                            dam_h0 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_families, dtype=np.int32)
                            if not homo:
                                sire_h1 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_families, dtype=np.int32)
                                dam_h1 = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=layout.n_families, dtype=np.int32)
                            for ci in range(len(layout.child_groups)):
                                child_pat[ci] = rng.integers(0, 2, size=layout.n_families, dtype=np.int8)
                                child_mat[ci] = rng.integers(0, 2, size=layout.n_families, dtype=np.int8)
                else:
                    eps = rng.standard_normal((n_subpop, PY_FOUNDERS_PER_SUBPOP)).astype(np.float32)
                    founder_z = np.float32(rho) * founder_z + np.float32(innov) * eps
                    if layout.n_unrelated > 0:
                        sw0 = rng.random(layout.n_unrelated, dtype=np.float32) < p_rec
                        if np.any(sw0):
                            unrel_h0[sw0] = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=int(np.sum(sw0)), dtype=np.int32)
                        if not homo:
                            sw1 = rng.random(layout.n_unrelated, dtype=np.float32) < p_rec
                            if np.any(sw1):
                                unrel_h1[sw1] = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=int(np.sum(sw1)), dtype=np.int32)
                    if layout.n_families > 0:
                        for arr in ([sire_h0, dam_h0] if homo else [sire_h0, sire_h1, dam_h0, dam_h1]):
                            sw = rng.random(layout.n_families, dtype=np.float32) < p_rec
                            if np.any(sw):
                                arr[sw] = rng.integers(0, PY_FOUNDERS_PER_SUBPOP, size=int(np.sum(sw)), dtype=np.int32)
                        for ci in range(len(layout.child_groups)):
                            swp = rng.random(layout.n_families, dtype=np.float32) < p_rec
                            if np.any(swp):
                                child_pat[ci][swp] ^= 1
                            if not homo:
                                swm = rng.random(layout.n_families, dtype=np.float32) < p_rec
                                if np.any(swm):
                                    child_mat[ci][swm] ^= 1

                fbits = (founder_z > thr_mat[r, :, None]).astype(np.int8)
                row_rare = rare_mask[r]

                if layout.n_unrelated > 0:
                    if homo:
                        vals = fbits[unrel_sp, unrel_h0] * np.int8(2)
                    else:
                        vals = fbits[unrel_sp, unrel_h0] + fbits[unrel_sp, unrel_h1]
                    if np.any(row_rare):
                        for k in np.flatnonzero(row_rare):
                            uk = unrel_sp == k
                            if np.any(uk):
                                vals[uk] = draw_genotypes(sp_mafs[r:r + 1, k], int(np.sum(uk)), rng)[0]
                    g[r, layout.unrelated_idx] = vals

                if layout.n_families > 0:
                    if homo:
                        s_v = fbits[fam_sp, sire_h0] * np.int8(2)
                        d_v = fbits[fam_sp, dam_h0] * np.int8(2)
                        g[r, layout.sire_idx] = s_v
                        g[r, layout.dam_idx] = d_v
                        for ci, cg in enumerate(layout.child_groups):
                            g[r, cg] = np.where(child_pat[ci] == 0, s_v, d_v)
                    else:
                        s0 = fbits[fam_sp, sire_h0]
                        s1 = fbits[fam_sp, sire_h1]
                        d0 = fbits[fam_sp, dam_h0]
                        d1 = fbits[fam_sp, dam_h1]
                        g[r, layout.sire_idx] = s0 + s1
                        g[r, layout.dam_idx] = d0 + d1
                        for ci, cg in enumerate(layout.child_groups):
                            pa = np.where(child_pat[ci] == 0, s0, s1)
                            ma = np.where(child_mat[ci] == 0, d0, d1)
                            g[r, cg] = pa + ma
                    if np.any(row_rare):
                        for k in np.flatnonzero(row_rare):
                            fk = fam_sp == k
                            if np.any(fk):
                                nf = int(np.sum(fk))
                                founders = draw_genotypes(sp_mafs[r:r + 1, k], nf * 2, rng)[0]
                                sires = founders[0::2]
                                dams = founders[1::2]
                                g[r, layout.sire_idx[fk]] = sires
                                g[r, layout.dam_idx[fk]] = dams
                                for cg in layout.child_groups:
                                    if homo:
                                        pick = rng.random(nf, dtype=np.float32) < 0.5
                                        g[r, cg[fk]] = np.where(pick, sires, dams)
                                    else:
                                        pat = (rng.random(nf, dtype=np.float32) * 2.0) < sires
                                        mat = (rng.random(nf, dtype=np.float32) * 2.0) < dams
                                        g[r, cg[fk]] = pat.astype(np.int8) + mat.astype(np.int8)

        if missing_rate > 0.0:
            miss = rng.random((m, nidv), dtype=np.float32) < missing_rate
            g[miss] = -1

        sites = _build_sites_py(n_done, m, n_chrom, snps_per_chrom, bp_step)
        yield g, sites
        n_done += m


def _simulate_chunks_rust(
    nsnp: int,
    nidv: int,
    chunk_size: int = 50_000,
    maf_low: float = DEFAULT_MAF_LOW,
    maf_high: float = DEFAULT_MAF_HIGH,
    seed: int = 1,
    layout: Optional[FamilyLayout] = None,
    homo: bool = False,
    maf_dist: str = "uniform",
    ld_decay: float = 0.0,
    n_chrom: int = 1,
    bp_step: int = 1,
    n_subpop: int = 1,
    fst: float = 0.0,
    missing_rate: float = 0.0,
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    if _jxrs is None or not hasattr(_jxrs, "SimChunkGenerator"):
        raise AttributeError("SimChunkGenerator is unavailable")
    layout = layout or _build_family_layout(nidv, "unrelated", 0.0, 4)
    gen = _jxrs.SimChunkGenerator(
        nsnp=int(nsnp),
        nidv=int(nidv),
        chunk_size=int(chunk_size),
        maf_low=float(maf_low),
        maf_high=float(maf_high),
        seed=int(seed),
        homo=bool(homo),
        sire_idx=np.asarray(layout.sire_idx, dtype=np.int64).tolist(),
        dam_idx=np.asarray(layout.dam_idx, dtype=np.int64).tolist(),
        child_groups=[np.asarray(g, dtype=np.int64).tolist() for g in layout.child_groups],
        unrelated_idx=np.asarray(layout.unrelated_idx, dtype=np.int64).tolist(),
        maf_dist=str(maf_dist),
        ld_decay=float(ld_decay),
        n_chrom=int(n_chrom),
        bp_step=int(bp_step),
        n_subpop=int(n_subpop),
        fst=float(fst),
        missing_rate=float(missing_rate),
    )
    while True:
        out = gen.next_chunk()
        if out is None:
            break
        g, sites = out
        yield np.asarray(g, dtype=np.int8), sites


def simulate_chunks(
    nsnp: int,
    nidv: int,
    chunk_size: int = 50_000,
    maf_low: float = DEFAULT_MAF_LOW,
    maf_high: float = DEFAULT_MAF_HIGH,
    seed: int = 1,
    layout: Optional[FamilyLayout] = None,
    homo: bool = False,
    maf_dist: str = "uniform",
    ld_decay: float = 0.0,
    n_chrom: int = 1,
    bp_step: int = 1,
    n_subpop: int = 1,
    fst: float = 0.0,
    missing_rate: float = 0.0,
) -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
    layout = layout or _build_family_layout(nidv, "unrelated", 0.0, 4)
    if _jxrs is not None and hasattr(_jxrs, "SimChunkGenerator"):
        try:
            yield from _simulate_chunks_rust(
                nsnp=nsnp,
                nidv=nidv,
                chunk_size=chunk_size,
                maf_low=maf_low,
                maf_high=maf_high,
                seed=seed,
                layout=layout,
                homo=homo,
                maf_dist=maf_dist,
                ld_decay=ld_decay,
                n_chrom=n_chrom,
                bp_step=bp_step,
                n_subpop=n_subpop,
                fst=fst,
                missing_rate=missing_rate,
            )
            return
        except TypeError:
            # ABI mismatch with older wheels: fall back to Python path.
            pass
    yield from _simulate_chunks_python(
        nsnp=nsnp,
        nidv=nidv,
        chunk_size=chunk_size,
        maf_low=maf_low,
        maf_high=maf_high,
        seed=seed,
        layout=layout,
        homo=homo,
        maf_dist=maf_dist,
        ld_decay=ld_decay,
        n_chrom=n_chrom,
        bp_step=bp_step,
        n_subpop=n_subpop,
        fst=fst,
        missing_rate=missing_rate,
    )


def _simulate_trait(
    chunks: Iterable[tuple[np.ndarray, list[SiteInfo]]],
    nsnp: int,
    nidv: int,
    pve: float,
    ve: float,
    seed: int,
    trait_mean: float = 100.0,
    expected_var_g: float = 1.0,
) -> np.ndarray:
    y, rng, beta_sd = _init_trait_state(
        nsnp=nsnp,
        nidv=nidv,
        pve=pve,
        ve=ve,
        seed=seed,
        trait_mean=trait_mean,
        expected_var_g=expected_var_g,
    )
    trait_state, _ = _make_trait_accumulator(
        nsnp=nsnp,
        pve=pve,
        ve=ve,
        seed=seed,
        expected_var_g=expected_var_g,
    )
    for g, _ in chunks:
        _accumulate_trait_chunk(y, g, rng, beta_sd, trait_state=trait_state)
    return y[:, None]


def _init_trait_state(
    nsnp: int,
    nidv: int,
    pve: float,
    ve: float,
    seed: int,
    trait_mean: float = 100.0,
    expected_var_g: float = 1.0,
) -> tuple[np.ndarray, np.random.Generator, float]:
    """
    Initialize phenotype state for streaming one-pass simulation.

    Returns
    -------
    y : (nidv,) float32
        Current phenotype vector initialized with environmental component.
    rng : np.random.Generator
        RNG used for per-chunk marker effects.
    beta_sd : float
        Standard deviation for chunk-wise marker effects.
        Zero means no genetic contribution (pve == 0).
    """
    if not (0.0 <= pve < 1.0):
        raise ValueError("pve must satisfy 0 <= pve < 1.")
    if ve <= 0.0:
        raise ValueError("ve must be > 0.")
    rng = np.random.default_rng(seed + 100_003)
    y = rng.normal(loc=trait_mean, scale=np.sqrt(ve), size=(nidv,)).astype(np.float32)
    if pve == 0.0:
        return y, rng, 0.0
    vg = pve * ve / (1.0 - pve)
    denom = max(1e-12, float(max(1, int(nsnp))) * max(1e-6, float(expected_var_g)))
    beta_sd = float(np.sqrt(vg / denom))
    return y, rng, beta_sd


def _make_trait_accumulator(
    nsnp: int,
    pve: float,
    ve: float,
    seed: int,
    expected_var_g: float = 1.0,
) -> tuple[Optional[object], float]:
    if not (0.0 <= pve < 1.0):
        raise ValueError("pve must satisfy 0 <= pve < 1.")
    if ve <= 0.0:
        raise ValueError("ve must be > 0.")
    vg = pve * ve / (1.0 - pve) if pve > 0.0 else 0.0
    denom = max(1e-12, float(max(1, int(nsnp))) * max(1e-6, float(expected_var_g)))
    beta_sd = float(np.sqrt(vg / denom)) if pve > 0.0 else 0.0
    if _jxrs is not None and hasattr(_jxrs, "SimTraitAccumulator"):
        return _jxrs.SimTraitAccumulator(seed=int(seed) + 100_003, beta_sd=beta_sd), beta_sd
    return None, beta_sd


def _make_sim_engine(
    nsnp: int,
    nidv: int,
    chunk_size: int,
    maf_low: float,
    maf_high: float,
    seed: int,
    layout: FamilyLayout,
    homo: bool,
    beta_sd: float,
    maf_dist: str = "uniform",
    ld_decay: float = 0.0,
    n_chrom: int = 1,
    bp_step: int = 1,
    n_subpop: int = 1,
    fst: float = 0.0,
    missing_rate: float = 0.0,
) -> Optional[object]:
    if _jxrs is None or not hasattr(_jxrs, "SimEngine"):
        return None
    try:
        return _jxrs.SimEngine(
            nsnp=int(nsnp),
            nidv=int(nidv),
            chunk_size=int(chunk_size),
            maf_low=float(maf_low),
            maf_high=float(maf_high),
            seed=int(seed),
            homo=bool(homo),
            sire_idx=np.asarray(layout.sire_idx, dtype=np.int64).tolist(),
            dam_idx=np.asarray(layout.dam_idx, dtype=np.int64).tolist(),
            child_groups=[np.asarray(g, dtype=np.int64).tolist() for g in layout.child_groups],
            unrelated_idx=np.asarray(layout.unrelated_idx, dtype=np.int64).tolist(),
            beta_seed=int(seed) + 100_003,
            beta_sd=float(beta_sd),
            maf_dist=str(maf_dist),
            ld_decay=float(ld_decay),
            n_chrom=int(n_chrom),
            bp_step=int(bp_step),
            n_subpop=int(n_subpop),
            fst=float(fst),
            missing_rate=float(missing_rate),
        )
    except TypeError:
        # ABI mismatch with older wheels.
        return None


def _accumulate_trait_chunk(
    y: np.ndarray,
    g: np.ndarray,
    rng: np.random.Generator,
    beta_sd: float,
    trait_state: Optional[object] = None,
) -> None:
    """
    In-place phenotype accumulation from one SNP-major genotype chunk.
    Missing genotypes (< 0) are treated as 0 contribution.
    """
    if beta_sd <= 0.0:
        return
    g_i8 = np.asarray(g, dtype=np.int8, order="C")
    if g_i8.ndim != 2:
        raise ValueError("g must be a 2D genotype chunk.")

    if trait_state is not None and hasattr(trait_state, "accumulate_chunk"):
        # Only delegate to Rust accumulator if there are no missing entries or wheel is rebuilt;
        # note: missing entries are negative, so masking to >=0 before Rust call is safe even on older wheels.
        g_clean = np.maximum(g_i8, np.int8(0)) if np.any(g_i8 < 0) else g_i8
        try:
            trait_state.accumulate_chunk(y, g_clean)
            return
        except TypeError:
            pass
    beta = rng.normal(0.0, beta_sd, size=(g_i8.shape[0],)).astype(np.float32)
    g_clean = np.maximum(g_i8, np.int8(0))
    y += g_clean.T.astype(np.float32, copy=False) @ beta


def _write_phenotypes(
    outprefix: str,
    sample_ids: np.ndarray,
    y: np.ndarray,
    trait_name: str = "test",
    na_rate: float = 0.10,
    seed: int = 1,
) -> None:
    sample_ids = np.asarray(sample_ids, dtype=str)
    yv = y.reshape(-1).astype(np.float32)

    pheno3 = np.empty((sample_ids.size, 3), dtype=object)
    pheno3[:, 0] = sample_ids
    pheno3[:, 1] = sample_ids
    pheno3[:, 2] = yv
    np.savetxt(
        f"{outprefix}.pheno",
        pheno3,
        delimiter="\t",
        fmt=["%s", "%s", "%.6f"],
    )

    pheno2 = np.column_stack([sample_ids, yv.astype(object)])
    np.savetxt(
        f"{outprefix}.pheno.txt",
        pheno2,
        delimiter="\t",
        fmt=["%s", "%.6f"],
        header=f"IID\t{trait_name}",
        comments="",
    )

    rng = np.random.default_rng(seed + 777)
    pheno2_na = np.empty((sample_ids.size, 2), dtype=object)
    pheno2_na[:, 0] = sample_ids
    pheno2_na[:, 1] = [f"{v:.6f}" for v in yv.tolist()]
    k = int(round(sample_ids.size * max(0.0, min(1.0, float(na_rate)))))
    if k > 0:
        idx = rng.choice(sample_ids.size, size=k, replace=False)
        pheno2_na[idx, 1] = "NA"
    np.savetxt(
        f"{outprefix}.pheno.NA.txt",
        pheno2_na,
        delimiter="\t",
        fmt=["%s", "%s"],
        header=f"IID\t{trait_name}",
        comments="",
    )


def _write_family_map(outprefix: str, sample_ids: np.ndarray, layout: FamilyLayout) -> None:
    if layout.n_families == 0:
        return

    path = f"{outprefix}.family.tsv"
    sample_ids = np.asarray(sample_ids, dtype=str)
    with open(path, "w", encoding="utf-8") as f:
        f.write("IID\tFAMILY\tROLE\tSIRE\tDAM\n")
        for fi in range(layout.n_families):
            fam = f"F{fi + 1:06d}"
            sire = sample_ids[layout.sire_idx[fi]]
            dam = sample_ids[layout.dam_idx[fi]]
            f.write(f"{sire}\t{fam}\tsire\t0\t0\n")
            f.write(f"{dam}\t{fam}\tdam\t0\t0\n")
            for cg in layout.child_groups:
                kid = sample_ids[cg[fi]]
                f.write(f"{kid}\t{fam}\toffspring\t{sire}\t{dam}\n")
        for i, idx in enumerate(layout.unrelated_idx, start=1):
            iid = sample_ids[idx]
            f.write(f"{iid}\tU{i:06d}\tunrelated\t0\t0\n")


def _resolve_params(args: argparse.Namespace) -> Dict[str, object]:
    preset_name = str(args.preset).strip().lower()
    if preset_name not in SIM_PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; choose from {sorted(SIM_PRESETS)}")
    cfg = dict(SIM_PRESETS[preset_name])
    for key in (
        "maf_dist",
        "maf_low",
        "maf_high",
        "ld_decay",
        "n_chrom",
        "bp_step",
        "n_subpop",
        "fst",
        "missing_rate",
        "homo",
        "fmt",
    ):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    cfg["preset"] = preset_name
    cfg["maf_dist"] = _normalize_maf_dist(str(cfg["maf_dist"]))
    cfg["maf_low"] = float(cfg["maf_low"])
    cfg["maf_high"] = float(cfg["maf_high"])
    cfg["ld_decay"] = float(cfg["ld_decay"])
    cfg["n_chrom"] = int(cfg["n_chrom"])
    cfg["bp_step"] = int(cfg["bp_step"])
    cfg["n_subpop"] = int(cfg["n_subpop"])
    cfg["fst"] = float(cfg["fst"])
    cfg["missing_rate"] = float(cfg["missing_rate"])
    cfg["homo"] = bool(cfg["homo"])
    cfg["fmt"] = str(cfg["fmt"]).strip().lower()
    return cfg


def build_parser() -> argparse.ArgumentParser:
    from ._common.cli_core import CliArgumentParser

    parser = CliArgumentParser(
        prog="jx sim",
        description="Realistic streaming genotype + phenotype simulator for benchmark workflows.",
    )
    parser.add_argument("nsnp_k", type=int, help="SNP count in thousands (e.g., 500 -> 500k SNPs).")
    parser.add_argument("n_individuals", type=int, help="Number of individuals.")
    parser.add_argument("outprefix", type=str, help="Output prefix for genotype and .pheno files.")

    parser.add_argument(
        "-preset", "--preset",
        type=str,
        default="custom",
        choices=["custom", "maize", "biobank", "wgs", "iid"],
        help=(
            "Simulation preset: 'custom' (realistic SFS + LD default), "
            "'maize' (inbred homo, 10 chr, SFS down to 0.001, LD=40, 3 subpops Fst=0.12, 2%% missing), "
            "'biobank' (diploid 22 chr, SFS, LD=30, 3 subpops Fst=0.05, 1%% missing), "
            "'wgs' (high-density diploid WGS, LD=50), "
            "'iid' (legacy independent uniform SNPs). Explicit flags override preset values."
        ),
    )
    parser.add_argument(
        "-fmt", "--fmt", "-format", "--format",
        dest="fmt",
        type=str,
        default=None,
        choices=["plink", "pgen", "vcf", "hmp"],
        help="Output genotype format (default: plink; use 'pgen' for compressed PLINK2 .pgen/.pvar/.psam).",
    )
    parser.add_argument(
        "-chunksize", "--chunksize",
        dest="chunk_size",
        type=int,
        default=None,
        help=(
            "SNP chunk size for streaming generation. If unset, it is auto-tuned "
            f"from sample size using an internal memory budget (~{AUTO_CHUNK_MEM_MB} MB)."
        ),
    )
    parser.add_argument("--chunk-size", dest="chunk_size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("-seed", "--seed", type=int, default=1, help="Random seed.")

    parser.add_argument(
        "-maf-dist", "--maf-dist",
        dest="maf_dist",
        type=str,
        default=None,
        choices=["sfs", "uniform", "beta"],
        help="MAF spectrum distribution: 'sfs' (1/f neutral log-uniform), 'uniform', or 'beta' (rare-enriched).",
    )
    parser.add_argument(
        "-maf-low", "--maf-low",
        dest="maf_low",
        type=float,
        default=None,
        help=f"Lower MAF bound (default: {DEFAULT_MAF_LOW}, or preset value).",
    )
    parser.add_argument(
        "-maf-high", "--maf-high",
        dest="maf_high",
        type=float,
        default=None,
        help=f"Upper MAF bound (default: {DEFAULT_MAF_HIGH}, or preset value).",
    )
    parser.add_argument(
        "-ld-decay", "--ld-decay",
        dest="ld_decay",
        type=float,
        default=None,
        help="Local LD decay length in SNPs (0 disables LD and uses independent SNPs).",
    )
    parser.add_argument(
        "-n-chrom", "--n-chrom",
        dest="n_chrom",
        type=int,
        default=None,
        help="Number of chromosomes for site coordinates and LD resets.",
    )
    parser.add_argument(
        "-bp-step", "--bp-step",
        dest="bp_step",
        type=int,
        default=None,
        help="Base-pair spacing between adjacent SNPs within a chromosome.",
    )
    parser.add_argument(
        "-n-subpop", "--n-subpop",
        dest="n_subpop",
        type=int,
        default=None,
        help="Number of subpopulations for Balding-Nichols population structure.",
    )
    parser.add_argument(
        "-fst", "--fst",
        dest="fst",
        type=float,
        default=None,
        help="Wright's Fst between subpopulations (0 <= fst < 0.99; active when n_subpop > 1).",
    )
    parser.add_argument(
        "-missing-rate", "--missing-rate",
        dest="missing_rate",
        type=float,
        default=None,
        help="Genotype missingness rate in [0, 0.95).",
    )

    parser.add_argument(
        "-structure", "--structure",
        type=str,
        default="unrelated",
        choices=["unrelated", "family", "mixed"],
        help="Sample pedigree structure mode.",
    )
    parser.add_argument("-pve", "--pve", type=float, default=0.5, help="Genetic proportion of variance for phenotype simulation.")
    parser.add_argument("-ve", "--ve", type=float, default=1.0, help="Environmental variance for phenotype simulation.")
    parser.add_argument("-trait-name", "--trait-name", type=str, default="test", help="Trait column name in .pheno.txt outputs.")
    parser.add_argument("-na-rate", "--na-rate", type=float, default=0.10, help="Missing-value rate in .pheno.NA.txt.")
    parser.add_argument(
        "-homo", "--homo",
        dest="homo",
        action="store_true",
        default=None,
        help="Use pure homozygous genotype simulation (0/2 only, e.g. inbred lines).",
    )
    parser.add_argument(
        "-no-homo", "--no-homo",
        dest="homo",
        action="store_false",
        default=None,
        help="Force diploid 0/1/2 genotypes (overrides presets like 'maize').",
    )
    parser.add_argument(
        "--progress",
        choices=["auto", "live", "plain", "off"],
        default="auto",
        help="Progress rendering mode: auto, live, plain, or off (default: %(default)s).",
    )
    return parser


def _save_genotype_streaming_reported(
    out: str,
    sample_ids: Sequence[str],
    chunks,
    *,
    fmt: str = "auto",
    flush_every_chunks: int = 20,
    total_snps: Optional[int] = None,
    task=None,
    stage: str = "Simulating",
) -> int:
    if fmt not in ("auto", "vcf", "hmp", "plink", "pgen"):
        raise ValueError("fmt must be one of: auto, vcf, hmp, plink, pgen")
    sids = [str(s) for s in sample_ids]
    if not sids:
        raise ValueError("sample_ids is empty")
    eff_fmt = _infer_format_from_out(out) if fmt == "auto" else fmt
    if eff_fmt == "plink":
        writer = PlinkStreamWriter(str(out), sids, None)
    elif eff_fmt == "pgen":
        writer = PgenStreamWriter(str(out), sids)
    elif eff_fmt == "hmp":
        writer = HmpStreamWriter(str(out), sids)
    else:
        writer = VcfStreamWriter(str(out), sids)

    written = 0
    chunk_idx = 0
    if task is not None:
        if total_snps is not None and int(total_snps) > 0:
            task.progress(0, int(total_snps), stage=stage, kind="determinate")
        else:
            task.begin_stage(stage)
    try:
        for geno_chunk, sites in chunks:
            gi8 = _to_i8_snp_major(geno_chunk)
            sites_list = list(sites)
            writer.write_chunk(gi8, sites_list)
            written += len(sites_list)
            if task is not None and total_snps is not None and int(total_snps) > 0:
                task.progress(
                    min(written, int(total_snps)),
                    int(total_snps),
                    stage=stage,
                    kind="determinate",
                )
            chunk_idx += 1
            if flush_every_chunks > 0 and (chunk_idx % flush_every_chunks == 0):
                writer.flush()
    finally:
        writer.close()
    return written


def main(argv: Optional[list[str]] = None) -> int:
    t_wall_start = time.monotonic()
    args = build_parser().parse_args(argv)
    cfg = _resolve_params(args)

    outprefix = str(args.outprefix)
    outdir = os.path.dirname(outprefix) or "."
    os.makedirs(outdir, exist_ok=True, mode=0o777)
    log_path = f"{outprefix}.sim.log"
    logger = setup_logging(log_path)
    log_path = get_log_path(logger) or log_path

    nsnp = int(1e3 * int(args.nsnp_k))
    nidv = int(args.n_individuals)
    maf_low = float(cfg["maf_low"])
    maf_high = float(cfg["maf_high"])
    maf_dist = str(cfg["maf_dist"])
    ld_decay = float(cfg["ld_decay"])
    n_chrom = int(cfg["n_chrom"])
    bp_step = int(cfg["bp_step"])
    n_subpop = int(cfg["n_subpop"])
    fst = float(cfg["fst"])
    missing_rate = float(cfg["missing_rate"])
    homo = bool(cfg["homo"])
    fmt = str(cfg["fmt"])

    emit_cli_config_and_log(
        logger,
        module_name="sim",
        config_title="SIM CONFIG",
        args=args,
        sections=[
            (
                "Simulation",
                [
                    ("Preset", cfg["preset"]),
                    ("Format", fmt),
                    ("SNPs", nsnp),
                    ("Individuals", nidv),
                    ("MAF", f"{maf_dist}[{maf_low:g},{maf_high:g}]"),
                    ("LD decay", ld_decay),
                    ("Chromosomes", f"{n_chrom} (step={bp_step}bp)"),
                    ("Subpopulations", f"{n_subpop} (Fst={fst:g})"),
                    ("Missing rate", f"{missing_rate:.1%}"),
                    ("Genotype mode", "homo_0_2" if homo else "hwe_0_1_2"),
                    ("Structure", args.structure),
                    ("PVE / VE", f"{args.pve} / {args.ve}"),
                    ("Trait name", args.trait_name),
                    ("NA rate", args.na_rate),
                    ("Seed", args.seed),
                ],
            ),
        ],
        output_prefix=outprefix,
        default_prog="jx sim",
        line_max_chars=60,
    )

    columns = [
        Column("task", "Task", align="left", min_width=14, max_width=24),
        Column("samples", "Samples", align="right", fmt="int", min_width=8, optional=True),
        Column("snps", "SNPs", align="right", fmt="int", min_width=8, optional=True),
        Column("time_s", "Time", unit="s", align="left", fmt=".1f", min_width=7, agg="sum"),
        Column("rss_bytes", "Mem", unit="GiB", align="left", fmt="gib", min_width=8, optional=False, agg="max"),
    ]
    reporter = RunReporter(
        module="sim",
        logger=logger,
        columns=columns,
        total_tasks=2,
        output_dir=outdir,
        output_prefix=outprefix,
        log_path=log_path,
        task_unit="step",
        suppress_legacy_file_info=True,
        run_start_ts=t_wall_start,
        progress_mode=getattr(args, "progress", None),
    )

    peak_rss_bytes: Optional[int] = None

    def _sample_rss_bytes() -> Optional[int]:
        nonlocal peak_rss_bytes
        cur, _peak = get_process_rss_bytes()
        if cur is not None:
            peak_rss_bytes = cur if peak_rss_bytes is None else max(peak_rss_bytes, cur)
        return cur

    run_status = "SUCCESS"
    run_error: Optional[str] = None
    exit_code = 0

    try:
        reporter.prep_stage("Validating simulation parameters")
        if nsnp <= 0 or nidv <= 0:
            raise ValueError("nsnp_k and n_individuals must be positive integers.")
        if not (0.0 < maf_low < maf_high <= 0.5):
            raise ValueError(f"MAF bounds must satisfy 0 < maf_low < maf_high <= 0.5 (got {maf_low}, {maf_high}).")
        if ld_decay < 0.0:
            raise ValueError("ld_decay must be >= 0.")
        if n_chrom < 1 or bp_step < 1:
            raise ValueError("n_chrom and bp_step must be >= 1.")
        if not (1 <= n_subpop <= 1024):
            raise ValueError("n_subpop must be in [1, 1024].")
        if not (0.0 <= fst < 0.99):
            raise ValueError("fst must be in [0, 0.99).")
        if not (0.0 <= missing_rate < 0.95):
            raise ValueError("missing_rate must be in [0, 0.95).")

        chunk_size = (
            int(args.chunk_size)
            if (args.chunk_size is not None and int(args.chunk_size) > 0)
            else _auto_chunk_size(nidv)
        )
        layout = _build_family_layout(
            n_individuals=nidv,
            structure=args.structure,
            family_frac=float(AUTO_FAMILY_FRAC),
            family_size=int(AUTO_FAMILY_SIZE),
        )
        sample_ids = np.arange(1, 1 + nidv).astype(str)
        realized_family_frac = 0.0 if nidv == 0 else layout.n_family_samples / float(nidv)

        reporter.prep(f"Preset: {cfg['preset']} (fmt={fmt})")
        reporter.prep(f"Dimensions: {nsnp:,} SNPs x {nidv:,} samples (chunk={chunk_size:,})")
        reporter.prep(
            f"Structure: {layout.structure} (families={layout.n_families:,} [{realized_family_frac:.1%}], unrelated={layout.n_unrelated:,})"
        )
        reporter.begin_tasks()

        expected_var_g = _expected_genotype_variance(
            maf_dist=maf_dist,
            maf_low=maf_low,
            maf_high=maf_high,
            homo=homo,
            missing_rate=missing_rate,
        )
        y, trait_rng, trait_beta_sd = _init_trait_state(
            nsnp=nsnp,
            nidv=nidv,
            pve=float(args.pve),
            ve=float(args.ve),
            seed=int(args.seed),
            expected_var_g=expected_var_g,
        )
        sim_engine = _make_sim_engine(
            nsnp=nsnp,
            nidv=nidv,
            chunk_size=chunk_size,
            maf_low=maf_low,
            maf_high=maf_high,
            seed=int(args.seed),
            layout=layout,
            homo=homo,
            beta_sd=trait_beta_sd,
            maf_dist=maf_dist,
            ld_decay=ld_decay,
            n_chrom=n_chrom,
            bp_step=bp_step,
            n_subpop=n_subpop,
            fst=fst,
            missing_rate=missing_rate,
        )

        if sim_engine is not None:
            def _iter_chunks_with_trait() -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
                while True:
                    out = sim_engine.next_chunk(y)
                    if out is None:
                        break
                    g, sites = out
                    yield np.asarray(g, dtype=np.int8), sites
        else:
            trait_state, _trait_beta_sd_rust = _make_trait_accumulator(
                nsnp=nsnp,
                pve=float(args.pve),
                ve=float(args.ve),
                seed=int(args.seed),
                expected_var_g=expected_var_g,
            )

            def _iter_chunks_with_trait() -> Iterator[tuple[np.ndarray, list[SiteInfo]]]:
                chunks = simulate_chunks(
                    nsnp,
                    nidv,
                    chunk_size=chunk_size,
                    maf_low=maf_low,
                    maf_high=maf_high,
                    seed=int(args.seed),
                    layout=layout,
                    homo=homo,
                    maf_dist=maf_dist,
                    ld_decay=ld_decay,
                    n_chrom=n_chrom,
                    bp_step=bp_step,
                    n_subpop=n_subpop,
                    fst=fst,
                    missing_rate=missing_rate,
                )
                for g, sites in chunks:
                    _accumulate_trait_chunk(y, g, trait_rng, trait_beta_sd, trait_state=trait_state)
                    yield g, sites

        with reporter.task("Simulate genotypes") as task:
            t0 = time.monotonic()
            written_snps = _save_genotype_streaming_reported(
                outprefix,
                sample_ids.tolist(),
                _iter_chunks_with_trait(),
                total_snps=nsnp,
                fmt=fmt,
                task=task,
                stage="Simulating",
            )
            rss = _sample_rss_bytes()
            elapsed = max(time.monotonic() - t0, 0.0)
            if fmt == "plink":
                geno_paths = [f"{outprefix}.bed", f"{outprefix}.bim", f"{outprefix}.fam"]
            elif fmt == "pgen":
                geno_paths = [f"{outprefix}.pgen", f"{outprefix}.pvar", f"{outprefix}.psam"]
            elif fmt == "vcf":
                geno_paths = [outprefix, f"{outprefix}.vcf.gz", f"{outprefix}.vcf"]
            else:
                geno_paths = [outprefix, f"{outprefix}.hmp.gz", f"{outprefix}.hmp"]
            for p in geno_paths:
                if os.path.exists(p):
                    task.artifact(p, kind="genotype")
            task.result(
                status="SUCCESS",
                task="Simulate genotypes",
                samples=nidv,
                snps=written_snps,
                time_s=elapsed,
                rss_bytes=rss,
            )

        with reporter.task("Write phenotypes") as task:
            t0 = time.monotonic()
            task.begin_stage("Writing phenotypes")
            _write_phenotypes(
                outprefix,
                sample_ids,
                y,
                trait_name=str(args.trait_name),
                na_rate=float(args.na_rate),
                seed=int(args.seed),
            )
            family_tsv_written = False
            if layout.n_families > 0:
                _write_family_map(outprefix, sample_ids, layout)
                family_tsv_written = True
            rss = _sample_rss_bytes()
            elapsed = max(time.monotonic() - t0, 0.0)
            pheno_paths = [
                f"{outprefix}.pheno",
                f"{outprefix}.pheno.txt",
                f"{outprefix}.pheno.NA.txt",
            ]
            if family_tsv_written:
                pheno_paths.append(f"{outprefix}.family.tsv")
            for p in pheno_paths:
                if os.path.exists(p):
                    task.artifact(p, kind="phenotype")
            task.result(
                status="SUCCESS",
                task="Write phenotypes",
                samples=nidv,
                snps=None,
                time_s=elapsed,
                rss_bytes=rss,
            )
    except KeyboardInterrupt:
        run_status = "CANCELLED"
        run_error = "Interrupted by user (Ctrl+C)."
        exit_code = 130
    except Exception as exc:
        run_status = "FAILED"
        run_error = str(exc)
        exit_code = 1
    finally:
        reporter.finish(
            status=run_status,
            error=run_error,
            extra_stats=build_rss_stats(task_sampled_peak_bytes=peak_rss_bytes),
        )

    return exit_code


if __name__ == "__main__":
    from janusx.script._common.interrupt import force_exit, install_interrupt_handlers
    install_interrupt_handlers()
    try:
        rc = main(sys.argv[1:])
    except BrokenPipeError:
        raise SystemExit(1)
    except KeyboardInterrupt:
        force_exit(130, "Interrupted by user (Ctrl+C).")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    raise SystemExit(rc)
